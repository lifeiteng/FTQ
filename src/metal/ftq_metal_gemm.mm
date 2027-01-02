// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Dense GEMV / GEMM entry points: synchronous M=1 GEMV (F32 / F16), async encoders for M=1 GEMV (F16 / F32) and
// batched GEMM (batch8 / simdgroup MMA / Metal 4 tensor ops), and the synchronous GEMV benchmark.
#include "ftq_metal_internal.hpp"

using namespace ftq_metal_internal;

// Only the measured dense dual-rotation shapes reach these optional Metal 4 pipelines.
// Each entry is the number of independent K planes for one 64-row band of M.
struct SplitKPlan {
    Pipeline pipeline = nil;
    uint32_t tile_m = 64;
    uint32_t slices = 1;
};

static SplitKPlan split_k_plan(const ftq_metal_ctx *c, const ftq_metal_tensor *w, uint32_t m, uint32_t n) {
    if (m < 16 || m > 512 || w->fmt.flags != FTQ_FLAG_ROT_BOTH_128 ||
        (w->fmt.lut_kind != FTQ_LUT_INT8_1024 && w->fmt.lut_kind != FTQ_LUT_FP16_1024 &&
         w->fmt.lut_kind != FTQ_LUT_E2M1_1024)) return {};
    const uint32_t k = w->fmt.cols;
    const uint32_t band = (m - 1) / 64;
    uint32_t tm = m == 16 ? 16 : m <= 32 ? 32 : 64;
    uint32_t slices = 1;
    if (!c || c->gpuCores >= 64u) {
        if (k == 2560 && n == 4096) {
            constexpr uint32_t q[] = {5, 4, 2, 2, 3, 1, 2, 2};
            slices = m == 16 ? 8 : m <= 32 ? 6 : q[band];
            if (m > 64 && m <= 96) { tm = 96; slices = 5; }
        } else if (k == 2560 && n == 1024) {
            constexpr uint32_t kv[] = {16, 12, 8, 6, 4, 4, 4, 3};
            slices = kv[band];
            if (m > 16 && m <= 32) { tm = 16; slices = 12; }
        } else if (k == 2560 && n == 9728 && m <= 128) {
            slices = 3;
            if (m > 64 && m <= 96) { tm = 96; slices = 2; }
        } else if (n == 2560 && (k == 4096 || k == 9728)) {
            constexpr uint32_t out[]  = {10, 5, 8, 6, 5, 4, 3, 3};
            constexpr uint32_t down[] = {12, 12, 8, 6, 5, 4, 3, 3};
            slices = k == 4096 ? out[band] : down[band];
            if (m > 64 && m <= 96) { tm = 32; slices = 8; }
        } else if (m <= 64 && k >= 2048 && n >= 1024 && (k % 128u) == 0u && (n % 128u) == 0u) {
            /* Generalized occupancy Split-K for small prefill batches (M=16..64) when unsplit TGs < 160 (< 2 TGs/core on M5 Ultra). */
            const uint32_t base_tgs = ((n + 63u) / 64u) * ((m + tm - 1u) / tm);
            const uint32_t max_k_splits = std::max<uint32_t>(1u, (k / 32u) / 4u);
            if (base_tgs > 0u && base_tgs < 160u && max_k_splits >= 2u) {
                slices = std::min<uint32_t>({16u, max_k_splits, (320u + base_tgs - 1u) / base_tgs});
            }
        }
    } else if (m <= 64u && k >= 2048u && n >= 512u && (k % 128u) == 0u && (n % 128u) == 0u) {
        const uint32_t cores = c->gpuCores ? c->gpuCores : 10u;
        const uint32_t target_tgs = 4u * cores;
        const uint32_t base_tgs = ((n + 63u) / 64u) * ((m + tm - 1u) / tm);
        const uint32_t max_k_splits = std::max<uint32_t>(1u, (k / 32u) / 4u);
        if (base_tgs > 0u && max_k_splits >= 2u) {
            if (m <= 32u) {
                const uint32_t want = std::max<uint32_t>(2u, (target_tgs + base_tgs - 1u) / base_tgs);
                slices = std::min<uint32_t>({8u, max_k_splits, want});
            } else if (base_tgs < 2u * cores) {
                slices = std::min<uint32_t>({8u, max_k_splits, (target_tgs + base_tgs - 1u) / base_tgs});
            }
        }
    }
    if (slices <= 1) return {};
    Pipeline p = w->gemm_f16_split_k[tm == 16 ? 0 : tm == 32 ? 1 : tm == 64 ? 2 : 3];
    return p ? SplitKPlan{p, tm, slices} : SplitKPlan{};
}

static PtDenseCfg make_pt_gemm_cfg(const ftq_metal_tensor *w, uint32_t batch, uint32_t pad_k, uint32_t aux) {
    PtDenseCfg cfg{};
    cfg.rows = w->fmt.rows;
    cfg.cols = w->fmt.cols;
    cfg.pad_k = pad_k;
    cfg.batch = batch;
    cfg.pt_kind = w->pt.pt_kind;
    cfg.scale_kind = w->pt.scale_kind;
    cfg.eff_br = w->pt.eff_br;
    cfg.eff_bc = w->pt.eff_bc;
    cfg.scale_rows = w->pt.scale_rows;
    cfg.scale_cols = w->pt.scale_cols;
    cfg.global_scale = w->pt.global_scale;
    cfg.aux = aux;
    return cfg;
}

static ftq_status encode_pt_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                     Buffer bx, size_t off_x, Buffer by, size_t off_y,
                                     uint32_t prec_flags) {
    MetalPtExecPlan plan{};
    ftq_status pst = metal_pt_resolve_plan(prec_flags, false, false, w->pt.pt_fp16_safe, false,
                                           w->pt.pt_exact_i8, w->pt.pt_approx_w8a8, false, false, &plan);
    if (pst != FTQ_OK) return pst;
    size_t x_bytes = 0u, y_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(w->fmt.cols), sizeof(uint16_t), &x_bytes) ||
        !ftq_internal::safe_mul_size(size_t(w->fmt.rows), sizeof(uint16_t), &y_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    @autoreleasepool {
        if (cmd.device != c->device || bx.device != c->device || by.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_x & 1u) != 0u || (off_y & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_bytes, 2u) ||
            !check_mtl_span(by, c->device, off_y, y_bytes, 2u)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        const bool overlap = (bx == by) && ftq_internal::byte_ranges_overlap(off_x, x_bytes, off_y, y_bytes);
        Buffer y_tmp = overlap ? checkout_scratch(c, cmd, y_bytes) : nil;
        if (overlap && !y_tmp) return FTQ_ERROR_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        PtDenseCfg cfg = make_pt_gemm_cfg(w, 1u, w->fmt.cols, 0u);
        [e setComputePipelineState:c->ptGemvF16Io];
        [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
        [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
        [e setBuffer:bx offset:off_x atIndex:2];
        [e setBuffer:(y_tmp ? y_tmp : by) offset:(y_tmp ? 0u : off_y) atIndex:3];
        [e setBytes:&cfg length:sizeof(cfg) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(w->fmt.rows) + 3ull) / 4ull), 1u, 1u)
          threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        if (overlap) {
            stage_barrier(e, enc_conc, y_tmp);
            const uint32_t n_elems = w->fmt.rows;
            [e setComputePipelineState:c->f16Copy1d];
            [e setBuffer:y_tmp offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(n_elems) + 255ull) / 256ull), 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

static ftq_status encode_pt_gemm_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                     uint32_t batch, Buffer bx, size_t off_x, ptrdiff_t x_row_stride_bytes,
                                     Buffer by, size_t off_y, ptrdiff_t y_row_stride_bytes,
                                     uint32_t prec_flags) {
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_ERROR_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_ERROR_INVALID_ARG;
    if (batch == 0u) return FTQ_OK;
    if (batch > UINT32_MAX - 63u) return FTQ_ERROR_BAD_SHAPE;

    uint32_t pad_k_f16 = 0u, pad_k_i8 = 0u;
    const bool f16_dims_ok = metal_pt_align_up_checked(w->fmt.cols, 32u, &pad_k_f16) &&
                             pad_k_f16 <= uint32_t(INT32_MAX) && w->fmt.rows <= uint32_t(INT32_MAX);
    const bool w8a8_k_ok = metal_pt_align_up_checked(w->fmt.cols, 64u, &pad_k_i8) &&
                           pad_k_i8 <= kMaxMetalW8A8K && w->fmt.rows <= uint32_t(INT32_MAX);
    const bool is_nvfp4 = (w->pt.pt_kind == FTQ_PT_E2M1_NVFP4_MUL || w->pt.pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
    const bool fp16_pipe_ok = c->hasTensor && f16_dims_ok &&
                              (is_nvfp4 ? (c->ptGemmF16TensorNvfp4K16 != nil)
                                        : (c->ptGemmF16TensorK32 != nil));
    const bool w8a8_pipe_ok = c->hasTensor && (c->f32StridedPadFwhtScaleI8Batch != nil) &&
                              ((w->pt.pt_kind == FTQ_PT_E2M1_MXFP4) ? (c->ptGemmW8A8Mxfp4Tensor != nil)
                                                                    : (c->ptGemmW8A8Nvfp4Tensor != nil));

    MetalPtExecPlan plan{};
    ftq_status pst = metal_pt_resolve_plan(
        prec_flags, (batch >= 16u), (batch > 8u),
        w->pt.pt_fp16_safe, fp16_pipe_ok,
        w->pt.pt_exact_i8, w->pt.pt_approx_w8a8,
        w8a8_pipe_ok, w8a8_k_ok, &plan);
    if (pst != FTQ_OK) return pst;

    @autoreleasepool {
        if (cmd.device != c->device || !bx || !by || bx.device != c->device || by.device != c->device) {
            return FTQ_ERROR_INVALID_ARG;
        }
        size_t x_span = 0u, y_span = 0u;
        if (!compute_2d_span(batch, w->fmt.cols, sizeof(float), ptrdiff_t(ld_x) * ptrdiff_t(sizeof(float)), &x_span) ||
            !compute_2d_span(batch, w->fmt.rows, sizeof(float), ptrdiff_t(ld_y) * ptrdiff_t(sizeof(float)), &y_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if ((off_x & 3u) != 0u || (off_y & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_span, 4u) ||
            !check_mtl_span(by, c->device, off_y, y_span, 4u)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        const bool overlap = (bx == by) && ftq_internal::byte_ranges_overlap(off_x, x_span, off_y, y_span);
        Buffer yf = nil;
        if (overlap) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->fmt.rows), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            yf = checkout_scratch(c, cmd, yb);
            if (!yf) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        const uint64_t out_ld_y = overlap ? uint64_t(w->fmt.rows) : uint64_t(ld_y);

        if (plan.kind == MetalPtExecKind::W8A8Exact || plan.kind == MetalPtExecKind::W8A8Approx) {
            size_t xe = 0u, xb = 0u, xsb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(pad_k_i8), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(int8_t), &xb) ||
                !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xsb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            Buffer x_i8 = checkout_scratch(c, cmd, xb);
            Buffer x_sc = checkout_scratch(c, cmd, xsb);
            if (!x_i8 || !x_sc) return FTQ_ERROR_OUT_OF_MEMORY;

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            const bool prep_norot = (pad_k_i8 <= 4096u) && (c->f32StridedPadScaleI8Batch != nil);
            uint32_t xcfg[4] = {w->fmt.cols, pad_k_i8, batch, 0u};
            uint64_t ld_x_u64 = uint64_t(ld_x);
            [e setComputePipelineState:(prep_norot ? c->f32StridedPadScaleI8Batch : c->f32StridedPadFwhtScaleI8Batch)];
            [e setBuffer:bx offset:off_x atIndex:0];
            [e setBuffer:x_i8 offset:0 atIndex:1];
            [e setBuffer:x_sc offset:0 atIndex:2];
            [e setBuffer:bx offset:off_x atIndex:3];
            [e setBytes:xcfg length:sizeof(xcfg) atIndex:4];
            [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            stage_barrier(e, enc_conc, x_i8, x_sc);

            PtDenseCfg cfg = make_pt_gemm_cfg(w, batch, pad_k_i8, 0u);
            Pipeline pso = (plan.kind == MetalPtExecKind::W8A8Exact) ? c->ptGemmW8A8Mxfp4Tensor : c->ptGemmW8A8Nvfp4Tensor;
            [e setComputePipelineState:pso];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->pt.pt_sidecar_codes offset:0 atIndex:1];
            [e setBuffer:w->pt.pt_sidecar_row_scales offset:0 atIndex:2];
            [e setBuffer:x_i8 offset:0 atIndex:3];
            [e setBuffer:x_sc offset:0 atIndex:4];
            [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:5];
            [e setBytes:&cfg length:sizeof(cfg) atIndex:6];
            [e setBytes:&out_ld_y length:sizeof(out_ld_y) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((w->fmt.rows + 63u) / 64u, (batch + 63u) / 64u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (overlap) {
                stage_barrier(e, enc_conc, yf);
                uint32_t dims[2] = {w->fmt.rows, batch};
                uint64_t strides[2] = {uint64_t(w->fmt.rows), uint64_t(ld_y)};
                [e setComputePipelineState:c->f32Copy2d];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBytes:dims length:sizeof(dims) atIndex:2];
                [e setBytes:strides length:sizeof(strides) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->fmt.rows + 15u) / 16u, (batch + 15u) / 16u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        if (plan.kind == MetalPtExecKind::Fp16Mma) {
            size_t xe = 0u, xb = 0u, xsb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(pad_k_f16), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(uint16_t), &xb) ||
                !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xsb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            Buffer x_f16 = checkout_scratch(c, cmd, xb);
            Buffer x_sc  = checkout_scratch(c, cmd, xsb);
            if (!x_f16 || !x_sc) return FTQ_ERROR_OUT_OF_MEMORY;

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            const bool prep_norot = (pad_k_f16 <= 4096u) && (c->f32StridedPadScaleF16Batch != nil);
            uint32_t xcfg[4] = {w->fmt.cols, pad_k_f16, batch, 0u};
            uint64_t ld_x_u64 = uint64_t(ld_x);
            [e setComputePipelineState:(prep_norot ? c->f32StridedPadScaleF16Batch : c->f32StridedPadFwhtScaleF16Batch)];
            [e setBuffer:bx offset:off_x atIndex:0];
            [e setBuffer:x_f16 offset:0 atIndex:1];
            [e setBuffer:x_sc offset:0 atIndex:2];
            [e setBuffer:bx offset:off_x atIndex:3];
            [e setBytes:xcfg length:sizeof(xcfg) atIndex:4];
            [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            stage_barrier(e, enc_conc, x_f16, x_sc);

            const uint32_t n_k32 = pad_k_f16 / 32u;
            const uint32_t steps_per_flush = (w->pt.block_cols == 0u) ? n_k32 : std::max<uint32_t>(1u, w->pt.eff_bc / 32u);
            PtDenseCfg cfg = make_pt_gemm_cfg(w, batch, pad_k_f16, steps_per_flush);
            Pipeline pso = c->ptGemmF16TensorK32;
            if (is_nvfp4) {
                pso = c->ptGemmF16TensorNvfp4K16;
            } else if (w->pt.pt_kind == FTQ_PT_E2M1_MXFP4 && c->ptGemmF16TensorMxfp4F1) {
                pso = c->ptGemmF16TensorMxfp4F1;
            } else if (w->pt.pt_kind == FTQ_PT_E4M3_FP8) {
                if (steps_per_flush == 4u && c->ptGemmF16TensorFp8F4) pso = c->ptGemmF16TensorFp8F4;
                else if (steps_per_flush == 1u && c->ptGemmF16TensorFp8F1) pso = c->ptGemmF16TensorFp8F1;
            }
            [e setComputePipelineState:pso];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
            [e setBuffer:x_f16 offset:0 atIndex:2];
            [e setBuffer:x_sc offset:0 atIndex:3];
            [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:4];
            [e setBytes:&cfg length:sizeof(cfg) atIndex:5];
            [e setBytes:&out_ld_y length:sizeof(out_ld_y) atIndex:6];
            /* TM=32 x TN=64 chosen from Stage 1 M5 Ultra TG-mem prototype (<= 16 KB TG mem). */
            [e dispatchThreadgroups:MTLSizeMake((w->fmt.rows + 63u) / 64u, (batch + 31u) / 32u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (overlap) {
                stage_barrier(e, enc_conc, yf);
                uint32_t dims[2] = {w->fmt.rows, batch};
                uint64_t strides[2] = {uint64_t(w->fmt.rows), uint64_t(ld_y)};
                [e setComputePipelineState:c->f32Copy2d];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBytes:dims length:sizeof(dims) atIndex:2];
                [e setBytes:strides length:sizeof(strides) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->fmt.rows + 15u) / 16u, (batch + 15u) / 16u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        /* Exact Layer-4 F32 path (M=1 GEMV or M>=2 batched FP32 kernel including batch > 8). */
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        PtDenseCfg cfg = make_pt_gemm_cfg(w, batch, w->fmt.cols, 0u);
        if (batch == 1u) {
            [e setComputePipelineState:c->ptGemvF32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
            [e setBuffer:bx offset:off_x atIndex:2];
            [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:3];
            [e setBytes:&cfg length:sizeof(cfg) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(w->fmt.rows) + 3ull) / 4ull), 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            uint64_t strides[2] = {uint64_t(ld_x), out_ld_y};
            [e setComputePipelineState:c->ptGemmF32Batched];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
            [e setBuffer:bx offset:off_x atIndex:2];
            [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:3];
            [e setBytes:&cfg length:sizeof(cfg) atIndex:4];
            [e setBytes:strides length:sizeof(strides) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(w->fmt.rows) + 3ull) / 4ull),
                                                NSUInteger((uint64_t(batch) + 7ull) / 8ull), 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        if (overlap) {
            stage_barrier(e, enc_conc, yf);
            uint32_t dims[2] = {w->fmt.rows, batch};
            uint64_t strides[2] = {uint64_t(w->fmt.rows), uint64_t(ld_y)};
            [e setComputePipelineState:c->f32Copy2d];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBytes:dims length:sizeof(dims) atIndex:2];
            [e setBytes:strides length:sizeof(strides) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(w->fmt.rows) + 15ull) / 16ull),
                                                NSUInteger((uint64_t(batch) + 15ull) / 16ull), 1u)
              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

static ftq_status encode_gemv_f16_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       Command cmd,
                                       Buffer bx, size_t off_x,
                                       Buffer by, size_t off_y,
                                       uint32_t prec_flags) {
    if (!c || !w || w->owner != c || !cmd || !bx || !by)
        return FTQ_ERROR_INVALID_ARG;
    if (w->pt.is_pt) {
        return encode_pt_gemv_f16(c, w, cmd, bx, off_x, by, off_y, prec_flags);
    }
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(prec_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return prec_st;
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const bool allow_fp16 = (prec_flags & FTQ_PREC_ALLOW_FP16) != 0u;
    size_t x_bytes = 0, y_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)w->fmt.cols, sizeof(uint16_t), &x_bytes) ||
        !ftq_internal::safe_mul_size((size_t)w->fmt.rows, sizeof(uint16_t), &y_bytes))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        if (cmd.device != c->device || bx.device != c->device || by.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_x & 1u) != 0u || (off_y & 1u) != 0u)
            return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_bytes, 2u) ||
            !check_mtl_span(by, c->device, off_y, y_bytes, 2u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        bool overlap = (bx == by) &&
                       ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_bytes,
                                                         (uint64_t)off_y, (uint64_t)y_bytes);
        if (allow_fp16 && w->gemv_f16_fast != nil && !w->inSigns && !w->outSigns && !overlap &&
            w->pc == w->fmt.cols && w->pr == w->fmt.rows &&
            (off_x & 7u) == 0u &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * 2u, 8u) &&
            check_mtl_span(by, c->device, off_y, size_t(w->pr) * 2u, 2u)) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            [e setComputePipelineState:w->gemv_f16_fast];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:(w->bind_e2m1 ? w->lutE2M1 : w->lutHalf2) offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:by offset:off_y atIndex:5];
            dispatch_end(e, enc_owned, w->pr / 16, 1, 512);
            return FTQ_OK;
        }
        uint32_t cfg[2] = {w->pc / 16u, w->outSigns ? w->pr : w->fmt.rows};
        if (!w->inSigns && !overlap && w->pc == w->fmt.cols && (off_x & 7u) == 0u &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * 2u, 8u)) {
            if (!w->outSigns) {
                bool enc_owned = true, enc_conc = false;
                Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
                if (!e) return FTQ_ERROR_BACKEND;
                [e setComputePipelineState:w->gemv_f32_precise_f16_io];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bx offset:off_x atIndex:4];
                [e setBuffer:by offset:off_y atIndex:5];
                [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                [e setBuffer:w->lut32 offset:0 atIndex:7];
                dispatch_end(e, enc_owned, w->pr / 16, 1, 256);
                return FTQ_OK;
            }
            Buffer yf = checkout_scratch(c, cmd, size_t(w->pr) * 4u);
            if (!yf) return FTQ_ERROR_OUT_OF_MEMORY;
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            [e setComputePipelineState:w->gemv_f32_precise_f16_to_f32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:yf offset:0 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32ToF16];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            dispatch_end(e, enc_owned, (w->pr / 128u + 7u) / 8u, 1u, 256u);
            return FTQ_OK;
        }
        Buffer xf = checkout_scratch(c, cmd, size_t(w->pc) * 4u);
        if (!xf) return FTQ_ERROR_OUT_OF_MEMORY;
        Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * 4u) : nil;
        if (w->outSigns && !yf) return FTQ_ERROR_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        {
            uint32_t xcfg[2] = {w->fmt.cols, w->pc};
            if (w->inSigns) {
                [e setComputePipelineState:c->f16ToF32PadFwht];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pc / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else {
                [e setComputePipelineState:c->f16ToF32Pad];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((w->pc + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        stage_barrier(e, enc_conc, xf);
        {
            [e setComputePipelineState:(w->outSigns ? w->gemv_f32_precise : w->gemv_f32_precise_f32_to_f16)];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0 : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (w->outSigns) {
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32ToF16];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

static void encode_dense_mma_prep(Encoder e, const ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                  uint32_t batch, Buffer bx, size_t off_x, uint64_t ld_x_u64,
                                  Buffer x_act, Buffer x_scales, bool w8a8) {
    uint32_t xcfg[4] = {w->fmt.cols, w->pc, batch, w->inSigns ? 1u : 0u};
    if (w8a8) {
        const bool prep_norot = !w->inSigns && w->pc <= 4096u && c->f32StridedPadScaleI8Batch;
        [e setComputePipelineState:(prep_norot ? c->f32StridedPadScaleI8Batch : c->f32StridedPadFwhtScaleI8Batch)];
    } else {
        const bool prep_norot = !w->inSigns && w->pc <= 4096u && c->f32StridedPadScaleF16Batch;
        [e setComputePipelineState:(prep_norot ? c->f32StridedPadScaleF16Batch : c->f32StridedPadFwhtScaleF16Batch)];
    }
    [e setBuffer:bx offset:off_x atIndex:0];
    [e setBuffer:x_act offset:0 atIndex:1];
    [e setBuffer:x_scales offset:0 atIndex:2];
    [e setBuffer:(w->inSigns ? w->inSigns : bx) offset:(w->inSigns ? w->inSignsOffset : off_x) atIndex:3];
    [e setBytes:xcfg length:sizeof(xcfg) atIndex:4];
    [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
}

static uint32_t gemv_opt_variant(const ftq_metal_tensor *w, uint32_t k_tiles, uint32_t groups, uint32_t target_sgs) {
    const double tgs = double(std::max(groups, 1u));
    uint32_t best = 0u;
    double best_fit = 0.0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t sgs = 4u << i;
        Pipeline p = w->gemv_f32_opt[i];
        if (i > 0u && (k_tiles / 4u < sgs || !p || p.maxTotalThreadsPerThreadgroup < 32u * sgs)) continue;
        const double total = tgs * double(sgs);
        const double fit = std::min(total, double(target_sgs)) / std::max(total, double(target_sgs));
        if (fit > best_fit) {
            best_fit = fit;
            best = i;
        }
    }
    return best;
}

// The single-token and verification paths must partition K identically.
static void dispatch_rot_gemv(Encoder e, const ftq_metal_tensor *w, uint32_t groups, uint32_t target_sgs) {
    const unsigned threads = w->rot_threads ? w->rot_threads :
        split_k_threads(w->gemv_f32_opt_rot_in, w->pc / 16u, groups, target_sgs, 4u);
    [e setThreadgroupMemoryLength:(threads / 32u) * 128u * sizeof(float) atIndex:0];
    // Match gemv_f32_opt_rot_in_body: two Q tiles per group, then one K or V tile.
    const bool packed_qkv = w->rot_tile_rows == 2 && w->fmt.rows == 6144 && w->pc == 2560;
    const uint32_t grid = packed_qkv ? 4096u / 32u + 2048u / 16u : groups / w->rot_tile_rows;
    [e dispatchThreadgroups:MTLSizeMake(grid, 1u, 1u)
      threadsPerThreadgroup:MTLSizeMake(threads, 1u, 1u)];
}

// Row-tile linear: decode-and-accumulate without materializing the matrix, in batch chunks of 8/4/2/1.
// The caller has validated buffers, alignment, strides and spans.
static ftq_status encode_row_tile_linear_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd, uint32_t batch,
                                             Buffer bx, size_t off_x, size_t ld_x,
                                             Buffer by, size_t off_y, size_t ld_y, bool overlap) {
    if (!w->gemm_row128[0]) return FTQ_ERROR_UNSUPPORTED;
    if ((w->payload_offset_bytes & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    const bool stage_x = w->inSigns != nil || w->pc != w->fmt.cols || (batch > 1u && (ld_x & 1u) != 0u);
    size_t xf_bytes = 0u, yf_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc) * sizeof(float), &xf_bytes) ||
        !ftq_internal::safe_mul_size(size_t(batch), size_t(w->fmt.rows) * sizeof(float), &yf_bytes))
        return FTQ_ERROR_BAD_SHAPE;
    Buffer xf = stage_x ? checkout_scratch(c, cmd, xf_bytes) : bx;
    Buffer yf = overlap ? checkout_scratch(c, cmd, yf_bytes) : by;
    if (!xf || !yf) return FTQ_ERROR_OUT_OF_MEMORY;
    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
    if (!e) return FTQ_ERROR_BACKEND;
    if (stage_x) {
        const uint32_t xcfg[2] = {w->fmt.cols, w->pc};
        [e setComputePipelineState:(w->inSigns ? c->f32PadFwht : c->f32Pad)];
        [e setBytes:xcfg length:sizeof(xcfg) atIndex:(w->inSigns ? 3u : 2u)];
        if (w->inSigns) [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
        for (uint32_t m = 0u; m < batch; ++m) {
            [e setBuffer:bx offset:off_x + size_t(m) * ld_x * sizeof(float) atIndex:0];
            [e setBuffer:xf offset:size_t(m) * w->pc * sizeof(float) atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(w->inSigns ? (w->pc / 128u + 7u) / 8u : (size_t(w->pc) + 255u) / 256u, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        stage_barrier(e, enc_conc, xf);
        off_x = 0u;
        ld_x = w->pc;
    }
    const size_t off_out = overlap ? 0u : off_y, ld_out = overlap ? size_t(w->fmt.rows) : ld_y;
    const Row128LinearCfg cfg{w->fmt.rows, w->pc / FTQ_ROW_TILE_COLS, w->row_tile_bytes / 2u, w->row_tile_delta,
                              uint64_t(ld_x / 2u), uint64_t(ld_out)};
    const size_t groups = (size_t(w->fmt.rows) + kRow128RowsPerGroup - 1u) / kRow128RowsPerGroup;
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->lutHalf2 offset:0 atIndex:1];
    [e setBuffer:w->scales offset:0 atIndex:2];
    [e setBytes:&cfg length:sizeof(cfg) atIndex:5];
    for (uint32_t m = 0u; m < batch;) {
        unsigned i = 3u;
        while ((1u << i) > batch - m) --i;
        [e setComputePipelineState:w->gemm_row128[i]];
        [e setBuffer:xf offset:off_x + size_t(m) * ld_x * sizeof(float) atIndex:3];
        [e setBuffer:yf offset:off_out + size_t(m) * ld_out * sizeof(float) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(groups, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        m += 1u << i;
    }
    if (overlap) {
        stage_barrier(e, enc_conc, yf);
        const uint32_t dims[2] = {w->fmt.rows, batch};
        const uint64_t strides[2] = {uint64_t(w->fmt.rows), uint64_t(ld_y)};
        [e setComputePipelineState:c->f32Copy2d];
        [e setBuffer:yf offset:0 atIndex:0];
        [e setBuffer:by offset:off_y atIndex:1];
        [e setBytes:dims length:sizeof(dims) atIndex:2];
        [e setBytes:strides length:sizeof(strides) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((size_t(w->fmt.rows) + 15u) / 16u, (size_t(batch) + 15u) / 16u, 1u)
          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }
    if (enc_owned) [e endEncoding];
    return FTQ_OK;
}

static ftq_status encode_gemv_f32_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_x, size_t off_x,
                                       void *mtl_buf_y, size_t off_y,
                                       bool raw_out) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_x || !mtl_buf_y)
        return FTQ_ERROR_INVALID_ARG;
    const uint32_t out_cols_target = (raw_out && w->outSigns) ? w->pr : w->fmt.rows;
    size_t x_bytes = 0, y_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)w->fmt.cols, sizeof(float), &x_bytes) ||
        !ftq_internal::safe_mul_size((size_t)out_cols_target, sizeof(float), &y_bytes))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (cmd.device != c->device || bx.device != c->device || by.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_x & 3u) != 0u || (off_y & 3u) != 0u)
            return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_bytes, 4u) ||
            !check_mtl_span(by, c->device, off_y, y_bytes, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        const bool overlap = (bx == by) &&
                             ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_bytes,
                                                               (uint64_t)off_y, (uint64_t)y_bytes);
        if (w->is_row_tile)
            return encode_row_tile_linear_f32(c, w, cmd, 1u, bx, off_x, w->pc, by, off_y, w->fmt.rows, overlap);
        const bool aligned_x16 = (off_x & 15u) == 0u;
        const bool do_post_fwht = !raw_out && (w->outSigns != nil);
        const uint32_t out_rows_lim = w->outSigns ? w->pr : w->fmt.rows;
        const uint32_t cfg[2] = {w->pc / 16u, out_rows_lim};
        const uint32_t gemv_groups = uint32_t((uint64_t(out_rows_lim) + 15u) / 16u);
        const uint32_t target_sgs = metal_target_gemv_sgs(c);
        Buffer lut_buf = w->bind_e2m1 ? w->lutE2M1 : w->lutHalf2;

        // Fast direct path: consume bx directly without extra padding/rotation when 16B aligned and non-overlapping.
        if (!w->inSigns && !overlap && w->pc == w->fmt.cols && aligned_x16 &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * sizeof(float), 16u)) {
            Buffer yf = do_post_fwht ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
            if (do_post_fwht && !yf) return FTQ_ERROR_OUT_OF_MEMORY;
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            const uint32_t vi = gemv_opt_variant(w, cfg[0], gemv_groups, target_sgs);
            [e setComputePipelineState:w->gemv_f32_opt[vi]];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:lut_buf offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:(do_post_fwht ? yf : by) offset:(do_post_fwht ? 0u : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(32u * (4u << vi), 1u, 1u)];
            if (do_post_fwht) {
                stage_barrier(e, enc_conc, yf);
                uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                [e setComputePipelineState:c->fwht128F32Crop];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        // Fused FWHT128_in + GEMV fast path when input/output do not alias (no intermediate xf scratch or barrier).
        if (w->inSigns && !overlap && w->gemv_f32_opt_rot_in) {
            Buffer yf = do_post_fwht ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
            if (do_post_fwht && !yf) return FTQ_ERROR_OUT_OF_MEMORY;
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            const uint32_t rcfg[4] = {w->pc / 16u, out_rows_lim, w->fmt.cols, w->pc};
            [e setComputePipelineState:w->gemv_f32_opt_rot_in];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:lut_buf offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:5];
            [e setBuffer:(do_post_fwht ? yf : by) offset:(do_post_fwht ? 0u : off_y) atIndex:6];
            [e setBytes:rcfg length:sizeof(rcfg) atIndex:7];
            dispatch_rot_gemv(e, w, gemv_groups, target_sgs);
            if (do_post_fwht) {
                stage_barrier(e, enc_conc, yf);
                uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                [e setComputePipelineState:c->fwht128F32Crop];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        // Stage/rotate x into 16B-aligned scratch when padding, input rotation, or x/y aliasing is present.
        Buffer xf = checkout_scratch(c, cmd, size_t(w->pc) * sizeof(float));
        if (!xf) return FTQ_ERROR_OUT_OF_MEMORY;
        Buffer yf = do_post_fwht ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
        if (do_post_fwht && !yf) return FTQ_ERROR_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        {
            uint32_t xcfg[2] = {w->fmt.cols, w->pc};
            if (w->inSigns) {
                [e setComputePipelineState:c->f32PadFwht];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pc / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else {
                [e setComputePipelineState:c->f32Pad];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((w->pc + 255u) / 256u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }
        stage_barrier(e, enc_conc, xf);
        {
            const uint32_t vi = gemv_opt_variant(w, cfg[0], gemv_groups, target_sgs);
            [e setComputePipelineState:w->gemv_f32_opt[vi]];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:lut_buf offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:(do_post_fwht ? yf : by) offset:(do_post_fwht ? 0u : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(32u * (4u << vi), 1u, 1u)];
        }
        if (do_post_fwht) {
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32Crop];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

static ftq_status encode_gemm_f32_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf, uint32_t batch,
                                       void *mtl_buf_x, size_t off_x,
                                       ptrdiff_t x_row_stride_bytes,
                                       void *mtl_buf_y, size_t off_y,
                                       ptrdiff_t y_row_stride_bytes,
                                       uint32_t gemm_flags, bool raw_out,
                                       const ftq_metal_bridge::DenseRawPrep *shared_prep) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf)
        return FTQ_ERROR_INVALID_ARG;
    if (w->pt.is_pt) {
        return encode_pt_gemm_f32(c, w, (__bridge id<MTLCommandBuffer>)mtl_cmd_buf, batch,
                                  (__bridge id<MTLBuffer>)mtl_buf_x, off_x, x_row_stride_bytes,
                                  (__bridge id<MTLBuffer>)mtl_buf_y, off_y, y_row_stride_bytes,
                                  gemm_flags);
    }
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(gemm_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return prec_st;
    if ((gemm_flags & FTQ_PREC_STRICT_I8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t exec_mode = FTQ_EXEC_MODE(gemm_flags);
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0)
        return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0)
        return FTQ_ERROR_BAD_ALIGNMENT;
    const uint32_t out_cols_target = (raw_out && w->outSigns) ? w->pr : w->fmt.rows;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(out_cols_target)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(out_cols_target))
        return FTQ_ERROR_INVALID_ARG;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        if (cmd.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if (batch == 0u)
            return FTQ_OK;
        if (batch > UINT32_MAX - 63u)
            return FTQ_ERROR_BAD_SHAPE;
        if (!mtl_buf_x || !mtl_buf_y)
            return FTQ_ERROR_INVALID_ARG;

        size_t x_span = 0u, y_span = 0u;
        if (!compute_2d_span(batch, w->fmt.cols, sizeof(float), ptrdiff_t(ld_x) * ptrdiff_t(sizeof(float)), &x_span) ||
            !compute_2d_span(batch, out_cols_target, sizeof(float), ptrdiff_t(ld_y) * ptrdiff_t(sizeof(float)), &y_span))
            return FTQ_ERROR_BAD_SHAPE;

        id<MTLBuffer> bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (bx.device != c->device || by.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_x & 3u) != 0u || (off_y & 3u) != 0u)
            return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_span, 4u) ||
            !check_mtl_span(by, c->device, off_y, y_span, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;

        if (batch == 1u && exec_mode != FTQ_EXEC_PREFILL) {
            return encode_gemv_f32_impl(c, w, mtl_cmd_buf, mtl_buf_x, off_x, mtl_buf_y, off_y, raw_out);
        }

        const bool overlap = (bx == by) &&
                             ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_span,
                                                               (uint64_t)off_y, (uint64_t)y_span);
        if (w->is_row_tile)
            return encode_row_tile_linear_f32(c, w, cmd, batch, bx, off_x, size_t(ld_x), by, off_y, size_t(ld_y), overlap);
        const bool do_post_fwht = !raw_out && (w->outSigns != nil);
        Buffer lut_buf = w->bind_e2m1 ? w->lutE2M1 : w->lutHalf2;
        Buffer lut_gemm_buf = w->bind_e2m1_gemm ? w->lutE2M1 : w->lutHalf2;

        const bool auto_multi_gemv =
            (exec_mode == FTQ_EXEC_AUTO) && (batch <= 4u) && (w->pc >= 2048u) &&
            ((w->fmt.flags & FTQ_FLAG_VAR_RATE) == 0u);

        if (exec_mode == FTQ_EXEC_DECODE || auto_multi_gemv) {
            /* Deterministic M=1-exact decode loop (and M=2..4 K>=2048 multi-GEMV fast path):
             * when batch > 1 and do_post_fwht, stage [batch, pr] so all M GEMVs overlap concurrently across M5 cores! */
            Buffer yf_2d = nil;
            if (overlap) {
                size_t ye = 0u, yb = 0u;
                if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)out_cols_target, &ye) ||
                    !ftq_internal::safe_mul_size(ye, sizeof(float), &yb))
                    return FTQ_ERROR_BAD_SHAPE;
                yf_2d = checkout_scratch(c, cmd, yb);
                if (!yf_2d) return FTQ_ERROR_OUT_OF_MEMORY;
            }
            const bool fused_rot_in = (w->inSigns != nil) && (w->gemv_f32_opt_rot_in != nil);
            const size_t x_stride_b = (size_t)ld_x * sizeof(float);
            bool any_needs_xf = false;
            if (w->inSigns != nil) {
                any_needs_xf = !fused_rot_in;
            } else {
                for (uint32_t m = 0u; m < batch; ++m) {
                    const size_t off_xm = off_x + (size_t)m * x_stride_b;
                    const bool direct_m = (w->pc == w->fmt.cols) && ((off_xm & 15u) == 0u) &&
                                          check_mtl_span(bx, c->device, off_xm, (size_t)w->pc * sizeof(float), 16u);
                    if (!direct_m) {
                        any_needs_xf = true;
                        break;
                    }
                }
            }
            Buffer xf_1 = any_needs_xf ? checkout_scratch(c, cmd, (size_t)w->pc * sizeof(float)) : nil;
            if (any_needs_xf && !xf_1) return FTQ_ERROR_OUT_OF_MEMORY;
            const bool batch_post_fwht = do_post_fwht && (batch > 1u) && (c->fwht128BatchF32CropStrided != nil);
            size_t yf_rot_bytes = 0u;
            if (do_post_fwht) {
                size_t yr_elems = 0u;
                const size_t yr_rows = batch_post_fwht ? (size_t)batch : 1u;
                if (!ftq_internal::safe_mul_size(yr_rows, (size_t)w->pr, &yr_elems) ||
                    !ftq_internal::safe_mul_size(yr_elems, sizeof(float), &yf_rot_bytes))
                    return FTQ_ERROR_BAD_SHAPE;
            }
            Buffer yf_rot_1 = do_post_fwht ? checkout_scratch(c, cmd, yf_rot_bytes) : nil;
            if (do_post_fwht && !yf_rot_1) return FTQ_ERROR_OUT_OF_MEMORY;

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;

            const uint32_t out_rows_lim = w->outSigns ? w->pr : w->fmt.rows;
            const uint32_t cfg[2] = {w->pc / 16u, out_rows_lim};
            const uint32_t gemv_groups = uint32_t((uint64_t(out_rows_lim) + 15u) / 16u);
            const uint32_t base_target_sgs = metal_target_gemv_sgs(c);
            const uint32_t target_sgs_per_m =
                (auto_multi_gemv && enc_conc && batch >= 2u) ? (base_target_sgs / std::min<uint32_t>(batch, 2u)) : base_target_sgs;
            const uint32_t vi = gemv_opt_variant(w, cfg[0], gemv_groups, target_sgs_per_m);
            bool prev_used_xf = false;

            for (uint32_t m = 0u; m < batch; ++m) {
                if (m > 0u && (prev_used_xf || (do_post_fwht && !batch_post_fwht))) {
                    stage_barrier(e, enc_conc, prev_used_xf ? xf_1 : nil, (!batch_post_fwht && do_post_fwht) ? yf_rot_1 : nil);
                }
                const size_t off_xm = off_x + (size_t)m * x_stride_b;
                Buffer dst_y = overlap ? yf_2d : by;
                const size_t off_ym = overlap
                    ? ((size_t)m * (size_t)out_cols_target * sizeof(float))
                    : (off_y + (size_t)m * (size_t)ld_y * sizeof(float));
                const size_t off_yrot = batch_post_fwht ? ((size_t)m * (size_t)w->pr * sizeof(float)) : 0u;

                if (!w->inSigns && w->pc == w->fmt.cols && ((off_xm & 15u) == 0u) &&
                    check_mtl_span(bx, c->device, off_xm, (size_t)w->pc * sizeof(float), 16u)) {
                    prev_used_xf = false;
                    [e setComputePipelineState:w->gemv_f32_opt[vi]];
                    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                    [e setBuffer:lut_buf offset:0 atIndex:2];
                    [e setBuffer:w->scales offset:0 atIndex:3];
                    [e setBuffer:bx offset:off_xm atIndex:4];
                    [e setBuffer:(do_post_fwht ? yf_rot_1 : dst_y) offset:(do_post_fwht ? off_yrot : off_ym) atIndex:5];
                    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(32u * (4u << vi), 1u, 1u)];
                } else if (fused_rot_in) {
                    prev_used_xf = false;
                    const uint32_t rcfg[4] = {w->pc / 16u, out_rows_lim, w->fmt.cols, w->pc};
                    [e setComputePipelineState:w->gemv_f32_opt_rot_in];
                    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                    [e setBuffer:lut_buf offset:0 atIndex:2];
                    [e setBuffer:w->scales offset:0 atIndex:3];
                    [e setBuffer:bx offset:off_xm atIndex:4];
                    [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:5];
                    [e setBuffer:(do_post_fwht ? yf_rot_1 : dst_y) offset:(do_post_fwht ? off_yrot : off_ym) atIndex:6];
                    [e setBytes:rcfg length:sizeof(rcfg) atIndex:7];
                    dispatch_rot_gemv(e, w, gemv_groups, target_sgs_per_m);
                } else {
                    prev_used_xf = true;
                    const uint32_t xcfg[2] = {w->fmt.cols, w->pc};
                    if (w->inSigns) {
                        [e setComputePipelineState:c->f32PadFwht];
                        [e setBuffer:bx offset:off_xm atIndex:0];
                        [e setBuffer:xf_1 offset:0 atIndex:1];
                        [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                        [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake((w->pc / 128u + 7u) / 8u, 1u, 1u)
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    } else {
                        [e setComputePipelineState:c->f32Pad];
                        [e setBuffer:bx offset:off_xm atIndex:0];
                        [e setBuffer:xf_1 offset:0 atIndex:1];
                        [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake((w->pc + 255u) / 256u, 1u, 1u)
                          threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    }
                    stage_barrier(e, enc_conc, xf_1);
                    [e setComputePipelineState:w->gemv_f32_opt[vi]];
                    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                    [e setBuffer:lut_buf offset:0 atIndex:2];
                    [e setBuffer:w->scales offset:0 atIndex:3];
                    [e setBuffer:xf_1 offset:0 atIndex:4];
                    [e setBuffer:(do_post_fwht ? yf_rot_1 : dst_y) offset:(do_post_fwht ? off_yrot : off_ym) atIndex:5];
                    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(32u * (4u << vi), 1u, 1u)];
                }
                if (do_post_fwht && !batch_post_fwht) {
                    stage_barrier(e, enc_conc, yf_rot_1);
                    const uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                    [e setComputePipelineState:c->fwht128F32Crop];
                    [e setBuffer:yf_rot_1 offset:0 atIndex:0];
                    [e setBuffer:dst_y offset:off_ym atIndex:1];
                    [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                    [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            }
            if (batch_post_fwht) {
                stage_barrier(e, enc_conc, yf_rot_1);
                uint32_t ocfg[4] = {w->fmt.rows, w->pr, batch, 0u};
                uint64_t ld_y_dst = overlap ? (uint64_t)out_cols_target : (uint64_t)ld_y;
                [e setComputePipelineState:c->fwht128BatchF32CropStrided];
                [e setBuffer:yf_rot_1 offset:0 atIndex:0];
                [e setBuffer:(overlap ? yf_2d : by) offset:(overlap ? 0u : off_y) atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                [e setBytes:&ld_y_dst length:sizeof(ld_y_dst) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(w->pr / 128u, size_t((uint64_t(batch) + 7u) / 8u), 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (overlap) {
                stage_barrier(e, enc_conc, yf_2d);
                uint32_t dims[2] = {out_cols_target, batch};
                uint64_t strides[2] = {(uint64_t)out_cols_target, (uint64_t)ld_y};
                [e setComputePipelineState:c->f32Copy2d];
                [e setBuffer:yf_2d offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBytes:dims length:sizeof(dims) atIndex:2];
                [e setBytes:strides length:sizeof(strides) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((out_cols_target + 15u) / 16u,
                                                   size_t((uint64_t(batch) + 15u) / 16u), 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        const bool need_y_scratch = do_post_fwht || overlap;
        const bool w8_batch_ok = (exec_mode == FTQ_EXEC_PREFILL) ? (batch >= 1u) : (batch >= 16u);
        const bool f16_batch_ok = (exec_mode == FTQ_EXEC_PREFILL) ? (batch >= 1u) : (batch > 8u);
        const bool use_w8a8 = w8_batch_ok && ((gemm_flags & FTQ_PREC_ALLOW_W8A8) != 0u) && c->hasTensor &&
                              (w->gemm_w8a8_tensor != nil) && w->w8a8_eligible && (w->pc <= kMaxMetalW8A8K) &&
                              (c->f32StridedPadFwhtScaleI8Batch != nil);
        const bool use_fp16_mma =
            (!use_w8a8) && f16_batch_ok && ((gemm_flags & FTQ_PREC_ALLOW_FP16) != 0u) && w->fp16_mma_safe;
        const bool use_mma = use_w8a8 || use_fp16_mma;
        const uint32_t yf_row_stride = w->outSigns ? w->pr : w->fmt.rows;
        Buffer yf = nil;
        size_t yf_bytes = 0;
        if (need_y_scratch) {
            size_t yf_elems = 0u;
            if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)yf_row_stride, &yf_elems) ||
                !ftq_internal::safe_mul_size(yf_elems, sizeof(float), &yf_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (!use_mma) {
                yf = checkout_scratch(c, cmd, yf_bytes);
                if (!yf) return FTQ_ERROR_OUT_OF_MEMORY;
            }
        }

        if (use_mma) {
            Buffer shared_x = (shared_prep != nullptr) ? (use_w8a8 ? shared_prep->x_i8 : shared_prep->x_f16) : nil;
            const bool has_shared = (shared_x != nil && shared_prep->x_scales != nil);
            Buffer x_act = has_shared ? shared_x : nil;
            Buffer x_scales = has_shared ? shared_prep->x_scales : nil;
            if (!has_shared) {
                size_t xf_elems = 0u, xf_bytes = 0u, xs_bytes = 0u;
                const size_t elem_sz = use_w8a8 ? sizeof(int8_t) : sizeof(uint16_t);
                if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->pc, &xf_elems) ||
                    !ftq_internal::safe_mul_size(xf_elems, elem_sz, &xf_bytes) ||
                    !ftq_internal::safe_mul_size((size_t)batch, sizeof(float), &xs_bytes))
                    return FTQ_ERROR_BAD_SHAPE;
                x_act = checkout_scratch(c, cmd, xf_bytes);
                x_scales = checkout_scratch(c, cmd, xs_bytes);
                if (!x_act || !x_scales) return FTQ_ERROR_OUT_OF_MEMORY;
            }

            // Reserve activation buffers before optional partials. A missing pipeline or
            // allocation failure must restore both the unsplit grid and its epilogue.
            struct Projection {
                uint32_t row;
                uint32_t rows;
                size_t offset;
                SplitKPlan plan;
            };
            const Projection whole{0, yf_row_stride, 0, {}};
            Projection projections[2] = {whole, {}};
            unsigned count = 1;
            if (use_fp16_mma && do_post_fwht && !overlap && !shared_prep &&
                ld_x == w->fmt.cols && ld_y == w->fmt.rows) {
                // K and V have identical schedules. Keep Q independent even when Q
                // uses a single plane and KV uses Split-K (e.g. batch 384).
                size_t bytes = 0;
                if (w->rot_tile_rows == 2 && w->fmt.cols == 2560 && w->fmt.rows == 6144 &&
                    batch >= 16 && batch <= 512) {
                    const auto q = split_k_plan(c, w, batch, 4096);
                    const auto kv = split_k_plan(c, w, batch, 1024);
                    if (q.pipeline || kv.pipeline) {
                        // One checkout avoids aliasing between concurrent dispatches.
                        // Each region is bounded by the standalone 16 MiB plane budget.
                        const size_t q_bytes = size_t(batch) * 4096 * sizeof(float) * q.slices;
                        const size_t kv_bytes = size_t(batch) * 2048 * sizeof(float) * kv.slices;
                        if (q_bytes <= (16u << 20) && kv_bytes <= (16u << 20)) {
                            projections[0] = {0, 4096, 0, q};
                            projections[1] = {4096, 2048, q_bytes, kv};
                            count = 2;
                            bytes = q_bytes + kv_bytes;
                        }
                    }
                } else {
                    const auto plan = split_k_plan(c, w, batch, w->fmt.rows);
                    size_t required = 0;
                    if (plan.pipeline && ftq_internal::safe_mul_size(yf_bytes, size_t(plan.slices), &required) &&
                        required <= (16u << 20)) {
                        projections[0].plan = plan;
                        bytes = required;
                    }
                }
                if (bytes) {
                    yf = checkout_split_planes(c, cmd, bytes);
                    if (!yf) {
                        projections[0] = whole;
                        count = 1;
                    }
                }
            }
            if (need_y_scratch && !yf) {
                yf = checkout_scratch(c, cmd, yf_bytes);
                if (!yf) return FTQ_ERROR_OUT_OF_MEMORY;
            }
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            if (!has_shared) {
                encode_dense_mma_prep(e, c, w, batch, bx, off_x, (uint64_t)ld_x, x_act, x_scales, use_w8a8);
            }
            stage_barrier(e, enc_conc, x_act, x_scales);
            for (unsigned index = 0; index < count; ++index) {
                const auto &part = projections[index];
                const auto &split = part.plan;
                const uint32_t splits = split.slices;
                const uint32_t out_rows_lim = part.rows;
                uint32_t cfg[4] = {w->pc / 16u, out_rows_lim, batch, splits > 1u ? splits : 0u};
                uint32_t dims_pad[2] = {w->pc, w->pr};
                uint64_t ld_y_u64 = need_y_scratch ? (uint64_t)part.rows : (uint64_t)ld_y;
                const bool use_fp4_tensor =
                    (!use_w8a8) && (splits <= 1u) && ((w->pc & 31u) == 0u) && (w->gemm_fp4_tensor != nil);
                const bool allow_f16_tensor =
                    (w->gemm_f16_tensor != nil) && (c->isApple10 || splits > 1u || batch > 32u);
                const bool use_tensor = use_w8a8 || use_fp4_tensor || allow_f16_tensor;
                const uint32_t tile_m = use_tensor ? split.tile_m : 32u;
                Pipeline mma_pso = use_w8a8
                                       ? w->gemm_w8a8_tensor
                                       : (use_fp4_tensor ? w->gemm_fp4_tensor
                                                         : (use_tensor ? w->gemm_f16_tensor : w->gemm_f16_mma));
                [e setComputePipelineState:(split.pipeline ? split.pipeline : mma_pso)];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:(part.row / 16u) * sizeof(TileRowRate) atIndex:1];
                [e setBuffer:(use_w8a8 ? w->lutI8 : (use_fp4_tensor ? w->lutE2M1 : lut_gemm_buf)) offset:0 atIndex:2];
                [e setBuffer:w->scales offset:part.row * sizeof(float) atIndex:3];
                [e setBuffer:x_act offset:0 atIndex:4];
                [e setBuffer:x_scales offset:0 atIndex:5];
                [e setBuffer:(yf ? yf : by) offset:(yf ? part.offset : off_y) atIndex:6];
                [e setBytes:cfg length:sizeof(cfg) atIndex:7];
                [e setBytes:dims_pad length:sizeof(dims_pad) atIndex:8];
                [e setBytes:&ld_y_u64 length:sizeof(ld_y_u64) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows_lim) + 63u) / 64u),
                                                   size_t((uint64_t(batch) + tile_m - 1u) / tile_m), splits)
                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            if (do_post_fwht) {
                stage_barrier(e, enc_conc, yf);
                for (unsigned index = 0; index < count; ++index) {
                    const auto &part = projections[index];
                    const uint32_t splits = part.plan.slices;
                    const uint32_t valid = std::min(part.rows, w->fmt.rows - part.row);
                    uint32_t ocfg[4] = {valid, part.rows, batch, splits > 1u ? splits : 0u};
                    uint64_t ld_y_u64 = (uint64_t)ld_y;
                    if (splits > 1u) {
                        [e setComputePipelineState:c->fwht128SplitK];
                        [e setBuffer:w->scales offset:part.row * sizeof(float) atIndex:5];
                        [e setBuffer:x_scales offset:0 atIndex:6];
                    } else {
                        [e setComputePipelineState:c->fwht128BatchF32CropStrided];
                    }
                    [e setBuffer:yf offset:part.offset atIndex:0];
                    [e setBuffer:by offset:off_y + part.row * sizeof(float) atIndex:1];
                    [e setBuffer:w->outSigns offset:w->outSignsOffset + part.row / 8u atIndex:2];
                    [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                    [e setBytes:&ld_y_u64 length:sizeof(ld_y_u64) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(part.rows / 128u, size_t((uint64_t(batch) + 7u) / 8u), 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            } else if (overlap) {
                stage_barrier(e, enc_conc, yf);
                uint32_t dims[2] = {out_cols_target, batch};
                uint64_t strides[2] = {(uint64_t)yf_row_stride, (uint64_t)ld_y};
                [e setComputePipelineState:c->f32Copy2d];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBytes:dims length:sizeof(dims) atIndex:2];
                [e setBytes:strides length:sizeof(strides) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((out_cols_target + 15u) / 16u,
                                                   size_t((uint64_t(batch) + 15u) / 16u), 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        Buffer xf = nil;
        if (w->inSigns) {
            size_t xf_elems = 0u, xf_bytes = 0u;
            if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->pc, &xf_elems) ||
                !ftq_internal::safe_mul_size(xf_elems, sizeof(float), &xf_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            xf = checkout_scratch(c, cmd, xf_bytes);
            if (!xf) return FTQ_ERROR_OUT_OF_MEMORY;
        }

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        if (w->inSigns) {
            uint32_t xcfg[4] = {w->fmt.cols, w->pc, batch, 0u};
            uint64_t ld_x_u64 = (uint64_t)ld_x;
            [e setComputePipelineState:c->f32StridedPadFwhtBatch];
            [e setBuffer:bx offset:off_x atIndex:0];
            [e setBuffer:xf offset:0 atIndex:1];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
            [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
            [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(w->pc / 128u, size_t((uint64_t(batch) + 7u) / 8u), 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            stage_barrier(e, enc_conc, xf);
        }
        {
            uint32_t cfg[4] = {
                w->pc / 16u,
                w->inSigns ? w->pc : w->fmt.cols,
                w->outSigns ? w->pr : w->fmt.rows,
                batch,
            };
            uint64_t strides[2] = {
                w->inSigns ? (uint64_t)w->pc : (uint64_t)ld_x,
                need_y_scratch ? (uint64_t)yf_row_stride : (uint64_t)ld_y,
            };
            [e setComputePipelineState:w->gemm_f32_batch8];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(xf ? xf : bx) offset:(xf ? 0u : off_x) atIndex:3];
            [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:4];
            [e setBuffer:w->lut32 offset:0 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBytes:strides length:sizeof(strides) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 16u, size_t((uint64_t(batch) + 7u) / 8u), 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        if (do_post_fwht) {
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[4] = {w->fmt.rows, w->pr, batch, 0u};
            uint64_t ld_y_u64 = (uint64_t)ld_y;
            [e setComputePipelineState:c->fwht128BatchF32CropStrided];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            [e setBytes:&ld_y_u64 length:sizeof(ld_y_u64) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 128u, size_t((uint64_t(batch) + 7u) / 8u), 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (overlap) {
            stage_barrier(e, enc_conc, yf);
            uint32_t dims[2] = {out_cols_target, batch};
            uint64_t strides[2] = {(uint64_t)yf_row_stride, (uint64_t)ld_y};
            [e setComputePipelineState:c->f32Copy2d];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBytes:dims length:sizeof(dims) atIndex:2];
            [e setBytes:strides length:sizeof(strides) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((out_cols_target + 15u) / 16u,
                                               size_t((uint64_t(batch) + 15u) / 16u), 1u)
              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

namespace ftq_metal_internal {

ftq_status metal_encode_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                 Buffer bx, size_t off_x, Buffer by, size_t off_y,
                                 uint32_t prec_flags) {
    return encode_gemv_f16_impl(c, w, cmd, bx, off_x, by, off_y, prec_flags);
}

ftq_status metal_encode_gemm_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                 uint32_t batch, Buffer bx, size_t off_x, ptrdiff_t x_row_stride_bytes,
                                 Buffer by, size_t off_y, ptrdiff_t y_row_stride_bytes,
                                 uint32_t prec_flags) {
    return encode_gemm_f32_impl(c, w, (__bridge void *)cmd, batch,
                                (__bridge void *)bx, off_x, x_row_stride_bytes,
                                (__bridge void *)by, off_y, y_row_stride_bytes,
                                prec_flags, false, nullptr);
}

} // namespace ftq_metal_internal

namespace ftq_metal_bridge {

ftq_status prepare_dense_mma_input(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                   id<MTLCommandBuffer> cmd, uint32_t batch, id<MTLBuffer> bx,
                                   size_t off_x, ptrdiff_t x_row_stride_bytes,
                                   bool w8a8, DenseRawPrep *out_prep) {
    if (!c || !w || w->owner != c || !cmd || cmd.device != c->device || !bx || bx.device != c->device || !out_prep)
        return FTQ_ERROR_INVALID_ARG;
    *out_prep = DenseRawPrep{};
    if (batch == 0u) return FTQ_OK;
    if (x_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (off_x & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols)) return FTQ_ERROR_INVALID_ARG;
    size_t x_span = 0u;
    if (!compute_2d_span(batch, w->fmt.cols, sizeof(float), ptrdiff_t(ld_x) * ptrdiff_t(sizeof(float)), &x_span))
        return FTQ_ERROR_BAD_SHAPE;
    if (!check_mtl_span(bx, c->device, off_x, x_span, 4u)) return FTQ_ERROR_BUFFER_TOO_SMALL;
    size_t xf_elems = 0u, xf_bytes = 0u, xs_bytes = 0u;
    const size_t elem_sz = w8a8 ? sizeof(int8_t) : sizeof(uint16_t);
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->pc, &xf_elems) ||
        !ftq_internal::safe_mul_size(xf_elems, elem_sz, &xf_bytes) ||
        !ftq_internal::safe_mul_size((size_t)batch, sizeof(float), &xs_bytes))
        return FTQ_ERROR_BAD_SHAPE;
    Buffer x_act = checkout_scratch(c, cmd, xf_bytes);
    Buffer x_scales = checkout_scratch(c, cmd, xs_bytes);
    if (!x_act || !x_scales) return FTQ_ERROR_OUT_OF_MEMORY;
    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
    if (!e) return FTQ_ERROR_BACKEND;
    encode_dense_mma_prep(e, c, w, batch, bx, off_x, (uint64_t)ld_x, x_act, x_scales, w8a8);
    if (enc_owned) [e endEncoding];
    if (w8a8) out_prep->x_i8 = x_act;
    else out_prep->x_f16 = x_act;
    out_prep->x_scales = x_scales;
    return FTQ_OK;
}

ftq_status encode_dense_gemm_raw_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                     id<MTLCommandBuffer> cmd, uint32_t batch, id<MTLBuffer> bx,
                                     size_t off_x, ptrdiff_t x_row_stride_bytes,
                                     id<MTLBuffer> y_rot, size_t off_y_rot,
                                     ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags,
                                     const DenseRawPrep *shared_prep) {
    return encode_gemm_f32_impl(c, w, (__bridge void *)cmd, batch,
                                (__bridge void *)bx, off_x, x_row_stride_bytes,
                                (__bridge void *)y_rot, off_y_rot, y_row_stride_bytes,
                                gemm_flags, true, shared_prep);
}

} // namespace ftq_metal_bridge
