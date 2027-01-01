// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// MoE GEMM entry point: routing (hist / scan / scatter or fused route map), split-K decode GEMV, and grouped
// prefill (simdgroup MMA / Metal 4 tensor ops) with FWHT pre / post passes.
#include "ftq_metal_internal.hpp"

using namespace ftq_metal_internal;

namespace {
// MoE decode GEMV: each TG is one (pair, tile-row); about 4096 SGs, >= 1 tile per half-SG.
unsigned moe_gemv_split_threads(Pipeline p, uint32_t k_tiles, uint32_t groups) {
    return split_k_threads(p, k_tiles, groups, 4096u, 2u);
}
} // namespace

static ftq_status encode_pt_moe_gemm_f32_impl(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, Command cmd,
    const MetalMoeDesc *desc,
    Buffer bids, size_t off_ids, Buffer be2s, size_t off_expert_to_slot,
    Buffer bx, size_t off_x, Buffer by, size_t off_y) {
    if (!c || !tbl || tbl->owner != c || !cmd || !desc) return FTQ_ERROR_INVALID_ARG;
    const uint32_t flags = desc->flags;
    const uint32_t prec_flags = desc->prec_flags;
    if ((flags & ~FTQ_MOE_SKIP_MISSING) != 0u) return FTQ_ERROR_UNSUPPORTED;

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical_experts = desc->n_logical_experts;
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!bids || !bx || !by) return FTQ_ERROR_INVALID_ARG;

    const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
    const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
    if (ids_tok_b < ids_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
    if (x_slot_b < x_slot_min_b) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
    if (x_tok_b < x_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t y_slot_min_b = uint64_t(tbl->rows) * sizeof(float);
    const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : y_slot_min_b;
    if (y_slot_b < y_slot_min_b) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
    const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : y_tok_min_b;
    if (y_tok_b < y_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) ||
        n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint32_t n_pairs = uint32_t(n_pairs_sz);

    uint32_t pad_k_f16 = 0u, pad_k_i8 = 0u;
    const bool f16_dims_ok = metal_pt_align_up_checked(tbl->cols, 32u, &pad_k_f16) &&
                             pad_k_f16 <= uint32_t(INT32_MAX) && tbl->rows <= uint32_t(INT32_MAX);
    const bool w8a8_k_ok = metal_pt_align_up_checked(tbl->cols, 64u, &pad_k_i8) &&
                           pad_k_i8 <= kMaxMetalW8A8K && tbl->rows <= uint32_t(INT32_MAX);
    const bool is_nvfp4 = (tbl->pt_kind == FTQ_PT_E2M1_NVFP4_MUL || tbl->pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
    const bool fp16_pipe_ok = c->hasTensor && f16_dims_ok &&
                              (is_nvfp4 ? (c->ptMoeGroupedF16TensorNvfp4K16 != nil)
                                        : (c->ptMoeGroupedF16TensorK32 != nil));
    const bool w8a8_pipe_ok = c->hasTensor && (c->ptMoePrepSortedI8 != nil) &&
                              ((tbl->pt_kind == FTQ_PT_E2M1_MXFP4) ? (c->ptMoeGroupedW8A8Mxfp4Tensor != nil)
                                                                   : (c->ptMoeGroupedW8A8Nvfp4Tensor != nil));
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    const bool grouped_batch = (exec_mode == FTQ_EXEC_DECODE) ? false
                             : ((exec_mode == FTQ_EXEC_PREFILL) ? (n_pairs >= 1u)
                             : metal_moe_auto_grouped_batch(c, tbl->max_slots, n_tokens, n_pairs));

    MetalPtExecPlan plan{};
    ftq_status pst = metal_pt_resolve_plan(
        prec_flags, grouped_batch, grouped_batch,
        tbl->all_fp16_mma_safe.load(std::memory_order_acquire), fp16_pipe_ok,
        tbl->pt_all_exact_i8, tbl->pt_all_approx_w8a8,
        w8a8_pipe_ok, w8a8_k_ok, &plan);
    if (pst != FTQ_OK) return pst;

    @autoreleasepool {
        if (cmd.device != c->device || bids.device != c->device || bx.device != c->device || by.device != c->device ||
            (be2s && be2s.device != c->device)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
        const uint64_t tail_x_b   = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
        const uint64_t tail_y_b   = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
        const uint64_t span_ids_b = uint64_t(n_tokens - 1u) * ids_tok_b + tail_ids_b;
        const uint64_t span_x_b   = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
        const uint64_t span_y_b   = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
        if (!check_mtl_span(bids, c->device, off_ids, size_t(span_ids_b), 4u) ||
            !check_mtl_span(bx, c->device, off_x, size_t(span_x_b), 4u) ||
            !check_mtl_span(by, c->device, off_y, size_t(span_y_b), 4u)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        size_t e2s_bytes = 0u;
        if (be2s) {
            if (!ftq_internal::safe_mul_size(size_t(n_logical_experts), sizeof(int32_t), &e2s_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (!check_mtl_span(be2s, c->device, off_expert_to_slot, e2s_bytes, 4u))
                return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        const bool y_aliases_routing =
            ((by == bids) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_ids, span_ids_b)) ||
            (be2s && (by == be2s) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_expert_to_slot, e2s_bytes));
        if (y_aliases_routing) return FTQ_ERROR_INVALID_ARG;
        const bool overlap = (bx == by) && ftq_internal::byte_ranges_overlap(off_x, span_x_b, off_y, span_y_b);

        Buffer e2s_bind = be2s ? be2s : bids;
        const size_t e2s_off = be2s ? off_expert_to_slot : off_ids;

        MetalMoeArgs ma{};
        ma.n_pairs = n_pairs;
        ma.top_k = top_k;
        ma.n_x_slots = n_x_slots;
        ma.n_slots = tbl->max_slots;
        ma.n_logical_experts = n_logical_experts;
        ma.valid_rows = tbl->rows;
        ma.valid_cols = tbl->cols;
        ma.flags = (flags & FTQ_MOE_SKIP_MISSING) ? 2u : 0u;
        ma.ids_slot_s = ids_slot_b;
        ma.ids_tok_s = ids_tok_b;
        ma.x_slot_s = x_slot_b;
        ma.x_tok_s = x_tok_b;
        ma.y_slot_s = y_slot_b;
        ma.y_tok_s = y_tok_b;
        ma.pr_max = tbl->rows;

        /* Stage overlapping input X into scratch so ALL resolved paths (W8A8/FP16/F32) write directly to Y
         * preserving STRICT_I8, y_token_stride_bytes, y_slot_stride_bytes, and SKIP_MISSING (Codex H3 / Carbon H2). */
        Buffer x_tmp = nil;
        uint32_t x_stage_rows = 0u;
        if (overlap) {
            size_t xr = 0u, xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(n_x_slots), &xr) ||
                xr > UINT32_MAX ||
                !ftq_internal::safe_mul_size(xr, size_t(tbl->cols), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            x_stage_rows = uint32_t(xr);
            x_tmp = checkout_scratch(c, cmd, xb);
            if (!x_tmp) return FTQ_ERROR_OUT_OF_MEMORY;
        }

        auto stage_overlapping_x = [&](Encoder e, bool enc_conc, __strong Buffer *x_use, size_t &off_x_use, MetalMoeArgs &ma_io) {
            if (!overlap) return;
            MetalMoeArgs xcopy_ma = ma_io;
            xcopy_ma.n_pairs = x_stage_rows;
            [e setComputePipelineState:c->f32CopyMoeX];
            [e setBuffer:bx offset:off_x atIndex:0];
            [e setBuffer:x_tmp offset:0 atIndex:1];
            [e setBytes:&xcopy_ma length:sizeof(xcopy_ma) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(tbl->cols) + 15ull) / 16ull),
                                                NSUInteger((uint64_t(x_stage_rows) + 15ull) / 16ull), 1u)
              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            stage_barrier(e, enc_conc, x_tmp);
            *x_use = x_tmp;
            off_x_use = 0u;
            ma_io.x_slot_s = uint64_t(tbl->cols) * sizeof(float);
            ma_io.x_tok_s = uint64_t(n_x_slots) * ma_io.x_slot_s;
        };

        if (plan.kind == MetalPtExecKind::W8A8Exact || plan.kind == MetalPtExecKind::W8A8Approx ||
            plan.kind == MetalPtExecKind::Fp16Mma) {
            const bool use_w8a8 = (plan.kind == MetalPtExecKind::W8A8Exact || plan.kind == MetalPtExecKind::W8A8Approx);
            const uint32_t pad_k = use_w8a8 ? pad_k_i8 : pad_k_f16;
            const uint32_t tile_m = use_w8a8 ? 64u : 32u;
            const uint32_t max_m_tiles =
                std::min<uint32_t>(n_pairs, (n_pairs / tile_m) + std::min<uint32_t>(n_pairs, tbl->max_slots));
            ma.pc_max = pad_k;
            ma.max_m_tiles = max_m_tiles;
            ma.tile_m = tile_m;

            auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
            const size_t off_slot_count = 0u;
            const size_t off_slot_off   = align256(off_slot_count + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_slot_cur   = align256(off_slot_off + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_totals     = align256(off_slot_cur + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_sorted     = align256(off_totals + 16u);
            const size_t off_mtiles     = align256(off_sorted + size_t(n_pairs) * sizeof(uint32_t));
            const size_t off_xscales    = align256(off_mtiles + size_t(max_m_tiles) * sizeof(MetalMoeTile));
            const size_t work_bytes     = align256(off_xscales + size_t(n_pairs) * sizeof(float));

            size_t xe = 0u, xb = 0u;
            const size_t x_elem_sz = use_w8a8 ? sizeof(int8_t) : sizeof(uint16_t);
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(pad_k), &xe) ||
                !ftq_internal::safe_mul_size(xe, x_elem_sz, &xb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            Buffer work = checkout_scratch(c, cmd, work_bytes);
            Buffer x_sorted = checkout_scratch(c, cmd, xb);
            if (!work || !x_sorted) return FTQ_ERROR_OUT_OF_MEMORY;

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;

            Buffer x_use = bx;
            size_t off_x_use = off_x;
            stage_overlapping_x(e, enc_conc, &x_use, off_x_use, ma);

            if (tbl->max_slots <= 256u && n_pairs <= 65536u) {
                [e setComputePipelineState:c->ptMoeRouteMapTiles];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slot_valid_buf offset:0 atIndex:2];
                [e setBuffer:work offset:off_sorted atIndex:3];
                [e setBuffer:work offset:off_mtiles atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e setBytes:&ma length:sizeof(ma) atIndex:6];
                const unsigned route_threads = std::clamp<unsigned>(
                    unsigned(c->ptMoeRouteMapTiles.maxTotalThreadsPerThreadgroup) & ~31u, 256u, 1024u);
                [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(route_threads, 1u, 1u)];
                stage_barrier(e, enc_conc, work);
            } else {
                [e setComputePipelineState:c->moeZeroU32];
                [e setBuffer:work offset:off_slot_count atIndex:0];
                [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake((tbl->max_slots + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);

                [e setComputePipelineState:c->ptMoeHistPairs];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slot_valid_buf offset:0 atIndex:2];
                [e setBuffer:work offset:off_slot_count atIndex:3];
                [e setBytes:&ma length:sizeof(ma) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);

                [e setComputePipelineState:c->moeScanEmitTiles];
                [e setBuffer:work offset:off_slot_count atIndex:0];
                [e setBuffer:work offset:off_slot_off atIndex:1];
                [e setBuffer:work offset:off_slot_cur atIndex:2];
                [e setBuffer:work offset:off_mtiles atIndex:3];
                [e setBuffer:work offset:off_totals atIndex:4];
                [e setBytes:&ma length:sizeof(ma) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);

                [e setComputePipelineState:c->ptMoeScatterPairs];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slot_valid_buf offset:0 atIndex:2];
                [e setBuffer:work offset:off_slot_off atIndex:3];
                [e setBuffer:work offset:off_slot_cur atIndex:4];
                [e setBuffer:work offset:off_sorted atIndex:5];
                [e setBytes:&ma length:sizeof(ma) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);
            }

            [e setComputePipelineState:(use_w8a8 ? c->ptMoePrepSortedI8 : c->ptMoePrepSortedF16)];
            [e setBuffer:work offset:off_sorted atIndex:0];
            [e setBuffer:work offset:off_totals atIndex:1];
            [e setBuffer:x_use offset:off_x_use atIndex:2];
            [e setBuffer:x_sorted offset:0 atIndex:3];
            [e setBuffer:work offset:off_xscales atIndex:4];
            [e setBytes:&ma length:sizeof(ma) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(n_pairs, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            stage_barrier(e, enc_conc, work, x_sorted);

            if ((flags & FTQ_MOE_SKIP_MISSING) == 0u) {
                [e setComputePipelineState:c->ptMoeZeroMissingF32];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slot_valid_buf offset:0 atIndex:2];
                [e setBuffer:by offset:off_y atIndex:3];
                [e setBytes:&ma length:sizeof(ma) atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(std::min<uint32_t>(n_pairs, 256u), 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, by);
            }

            if (use_w8a8) {
                Pipeline pso = (plan.kind == MetalPtExecKind::W8A8Exact)
                                   ? c->ptMoeGroupedW8A8Mxfp4Tensor
                                   : c->ptMoeGroupedW8A8Nvfp4Tensor;
                [e setComputePipelineState:pso];
                [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
                [e setBuffer:tbl->pt_sidecar_pool offset:0 atIndex:1];
                [e setBuffer:tbl->pt_sidecar_row_scales_pool offset:0 atIndex:2];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:3];
                [e setBuffer:work offset:off_mtiles atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e setBuffer:work offset:off_sorted atIndex:6];
                [e setBuffer:x_sorted offset:0 atIndex:7];
                [e setBuffer:work offset:off_xscales atIndex:8];
                [e setBuffer:by offset:off_y atIndex:9];
                [e setBytes:&ma length:sizeof(ma) atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake((tbl->rows + 63u) / 64u, max_m_tiles, 1u)
                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                Pipeline pso = is_nvfp4 ? c->ptMoeGroupedF16TensorNvfp4K16 : c->ptMoeGroupedF16TensorK32;
                [e setComputePipelineState:pso];
                [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:1];
                [e setBuffer:work offset:off_mtiles atIndex:2];
                [e setBuffer:work offset:off_totals atIndex:3];
                [e setBuffer:work offset:off_sorted atIndex:4];
                [e setBuffer:x_sorted offset:0 atIndex:5];
                [e setBuffer:work offset:off_xscales atIndex:6];
                [e setBuffer:by offset:off_y atIndex:7];
                [e setBytes:&ma length:sizeof(ma) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake((tbl->rows + 63u) / 64u, max_m_tiles, 1u)
                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        /* Exact Layer-4 F32 routed GEMV (writes directly to Y using staged x_tmp on overlap). */
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        Buffer x_use = bx;
        size_t off_x_use = off_x;
        stage_overlapping_x(e, enc_conc, &x_use, off_x_use, ma);
        [e setComputePipelineState:c->ptMoeGemvF32];
        [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
        [e setBuffer:tbl->slots_buf offset:0 atIndex:1];
        [e setBuffer:bids offset:off_ids atIndex:2];
        [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
        [e setBuffer:x_use offset:off_x_use atIndex:4];
        [e setBuffer:by offset:off_y atIndex:5];
        [e setBytes:&ma length:sizeof(ma) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(tbl->rows) + 3ull) / 4ull), n_pairs, 1u)
          threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

static ftq_status encode_moe_gemm_f32_impl(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, void *mtl_cmd_buf,
    const MetalMoeDesc *desc,
    void *mtl_buf_ids, size_t off_ids,
    void *mtl_buf_expert_to_slot, size_t off_expert_to_slot,
    void *mtl_buf_x, size_t off_x,
    void *mtl_buf_y, size_t off_y,
    bool raw_out, const ftq_metal_bridge::MoeRawPrep *shared_prep,
    ftq_metal_bridge::MoeRawPrep *out_prep) {
    if (out_prep) *out_prep = ftq_metal_bridge::MoeRawPrep{};
    if (!desc) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(MetalMoeDesc) || desc->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    const uint8_t *raw_desc = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = sizeof(MetalMoeDesc); i < desc->struct_size; ++i) {
        if (raw_desc[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    if (!c || !tbl || tbl->owner != c || !mtl_cmd_buf) return FTQ_ERROR_INVALID_ARG;
    if ((mtl_buf_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if (!mtl_buf_expert_to_slot && off_expert_to_slot != 0u) return FTQ_ERROR_INVALID_ARG;
    if ((desc->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    if (tbl->is_pt) {
        return encode_pt_moe_gemm_f32_impl(
            c, tbl, (__bridge id<MTLCommandBuffer>)mtl_cmd_buf, desc,
            (__bridge id<MTLBuffer>)mtl_buf_ids, off_ids,
            mtl_buf_expert_to_slot ? (__bridge id<MTLBuffer>)mtl_buf_expert_to_slot : nil, off_expert_to_slot,
            (__bridge id<MTLBuffer>)mtl_buf_x, off_x,
            (__bridge id<MTLBuffer>)mtl_buf_y, off_y);
    }
    const uint32_t flags = desc->flags;
    const uint32_t prec_flags = desc->prec_flags;
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(prec_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return prec_st;
    if ((flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT)) != 0u ||
        (prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    const bool keep_rot_out = (flags & FTQ_MOE_KEEP_ROT_OUT) != 0u;
    if (keep_rot_out && (raw_out || !tbl->shared_rot_out)) return FTQ_ERROR_UNSUPPORTED;

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical_experts = desc->n_logical_experts;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        if (cmd.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
        if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
        if (!mtl_buf_ids || !mtl_buf_x || !mtl_buf_y) return FTQ_ERROR_INVALID_ARG;

        const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
        if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
        const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
        if (ids_tok_b < ids_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
        const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
        if (x_slot_b < x_slot_min_b) return FTQ_ERROR_INVALID_ARG;
        if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
        const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
        if (x_tok_b < x_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t y_slot_min_b = uint64_t((raw_out || keep_rot_out) ? tbl->pr_max : tbl->rows) * sizeof(float);
        const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : y_slot_min_b;
        if (y_slot_b < y_slot_min_b) return FTQ_ERROR_INVALID_ARG;
        if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
        const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : y_tok_min_b;
        if (y_tok_b < y_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
        const uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
        const uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
        if (n_tokens > 1u &&
            (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint64_t span_ids_b = uint64_t(n_tokens - 1u) * ids_tok_b + tail_ids_b;
        const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
        const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
        if (span_ids_b > SIZE_MAX || span_x_b > SIZE_MAX || span_y_b > SIZE_MAX) {
            return FTQ_ERROR_BAD_SHAPE;
        }

        size_t n_pairs_sz = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) ||
            n_pairs_sz > (UINT32_MAX - 256u)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint32_t n_pairs = uint32_t(n_pairs_sz);

        id<MTLBuffer> bids = (__bridge id<MTLBuffer>)mtl_buf_ids;
        id<MTLBuffer> be2s = mtl_buf_expert_to_slot ? (__bridge id<MTLBuffer>)mtl_buf_expert_to_slot : nil;
        id<MTLBuffer> bx   = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by   = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (bids.device != c->device || bx.device != c->device || by.device != c->device ||
            (be2s && be2s.device != c->device)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if ((off_ids & 3u) != 0u || (off_x & 3u) != 0u || (off_y & 3u) != 0u ||
            (be2s && (off_expert_to_slot & 3u) != 0u)) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        if (!check_mtl_span(bids, c->device, off_ids, size_t(span_ids_b), 4u) ||
            !check_mtl_span(bx, c->device, off_x, size_t(span_x_b), 4u) ||
            !check_mtl_span(by, c->device, off_y, size_t(span_y_b), 4u)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        size_t e2s_bytes = 0u;
        if (be2s) {
            if (!ftq_internal::safe_mul_size(size_t(n_logical_experts), sizeof(int32_t), &e2s_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (!check_mtl_span(be2s, c->device, off_expert_to_slot, e2s_bytes, 4u))
                return FTQ_ERROR_BUFFER_TOO_SMALL;
        }

        const bool overlap = (bx == by) &&
                             ftq_internal::byte_ranges_overlap((uint64_t)off_x, span_x_b,
                                                               (uint64_t)off_y, span_y_b);
        const bool y_aliases_routing =
            ((by == bids) && ftq_internal::byte_ranges_overlap((uint64_t)off_y, span_y_b, (uint64_t)off_ids, span_ids_b)) ||
            (be2s && (by == be2s) && ftq_internal::byte_ranges_overlap((uint64_t)off_y, span_y_b, (uint64_t)off_expert_to_slot, (uint64_t)e2s_bytes));
        if (y_aliases_routing) return FTQ_ERROR_INVALID_ARG;
        const bool need_y_buf = !raw_out && ((tbl->has_rot_out && !keep_rot_out) || overlap);

        const ftq_metal_bridge::MoeGroupedPlan plan =
            ftq_metal_bridge::resolve_moe_grouped_plan(c, tbl, prec_flags, n_tokens, n_pairs);
        const bool use_w8a8 = plan.use_w8a8;
        const bool use_grouped_mma = plan.grouped;
        const size_t n_unique_x = size_t(n_tokens) * size_t(n_x_slots);
        const bool use_shared_rot_gemv =
            !use_grouped_mma && tbl->shared_rot_in && (n_pairs > n_unique_x) && (c->moeFwhtPreUniqueF32 != nil);
        const bool fuse_moe_rot_in = (!use_grouped_mma && tbl->has_rot_in && !overlap && !use_shared_rot_gemv);
        const bool pre_rot_pairs_gemv = (!use_grouped_mma && tbl->has_rot_in && !fuse_moe_rot_in && !use_shared_rot_gemv);
        Pipeline grouped_pipe = plan.grouped_pipe;
        const bool use_tensor_grouped = plan.use_tensor_grouped;
        const bool has_shared_routing =
            use_grouped_mma && (shared_prep != nullptr && shared_prep->grouped && shared_prep->work != nil);
        uint32_t tile_m = has_shared_routing ? shared_prep->tile_m : plan.tile_m;
        if (!has_shared_routing && shared_prep != nullptr && shared_prep->force_tile_m > 0u) {
            tile_m = std::min(tile_m, shared_prep->force_tile_m);
        }
        const uint32_t max_m_tiles = has_shared_routing
            ? shared_prep->max_m_tiles
            : (use_grouped_mma
                   ? std::min<uint32_t>(n_pairs, (n_pairs / tile_m) + std::min<uint32_t>(n_pairs, tbl->max_slots))
                   : 0u);

        MetalMoeArgs ma{};
        ma.n_pairs = n_pairs;
        ma.top_k = top_k;
        ma.n_x_slots = n_x_slots;
        ma.n_slots = tbl->max_slots;
        ma.n_logical_experts = n_logical_experts;
        ma.valid_rows = keep_rot_out ? tbl->pr_max : tbl->rows;
        ma.valid_cols = tbl->cols;
        ma.flags = ((flags & FTQ_MOE_SKIP_MISSING) ? 2u : 0u) |
                   ((flags & FTQ_MOE_KEEP_ROT_OUT) ? 16u : 0u);
        ma.ids_slot_s = ids_slot_b;
        ma.ids_tok_s = ids_tok_b;
        ma.x_slot_s = x_slot_b;
        ma.x_tok_s = x_tok_b;
        ma.y_slot_s = y_slot_b;
        ma.y_tok_s = y_tok_b;
        ma.x_is_rot_buf = pre_rot_pairs_gemv ? 1u : 0u;
        ma.y_is_rot_buf = (raw_out || need_y_buf) ? 1u : 0u;
        ma.pc_max = tbl->pc_max;
        ma.pr_max = tbl->pr_max;
        ma.max_m_tiles = max_m_tiles;
        ma.tile_m = tile_m;

        id<MTLBuffer> e2s_bind = be2s ? be2s : bids;
        const size_t  e2s_off  = be2s ? off_expert_to_slot : off_ids;

        if (use_grouped_mma) {
            auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
            const size_t off_slot_count = 0u;
            const size_t off_slot_off   = align256(off_slot_count + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_slot_cur   = align256(off_slot_off + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_totals     = align256(off_slot_cur + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_sorted     = align256(off_totals + 16u);
            const size_t off_mtiles     = align256(off_sorted + size_t(n_pairs) * sizeof(uint32_t));
            const size_t off_xscales    = align256(off_mtiles + size_t(max_m_tiles) * sizeof(MetalMoeTile));
            const size_t work_bytes     = align256(off_xscales + size_t(n_pairs) * sizeof(float));

            size_t xf_elems = 0u, xf_bytes = 0u;
            const size_t x_elem_sz = use_w8a8 ? sizeof(int8_t) : sizeof(uint16_t);
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xf_elems) ||
                !ftq_internal::safe_mul_size(xf_elems, x_elem_sz, &xf_bytes))
                return FTQ_ERROR_BAD_SHAPE;

            Buffer shared_x =
                has_shared_routing ? (use_w8a8 ? shared_prep->x_sorted_i8 : shared_prep->x_sorted_f16) : nil;
            const bool can_reuse_x = has_shared_routing && shared_prep->allow_x_reuse && (shared_x != nil);
            const bool use_work_xscales = !has_shared_routing || can_reuse_x;
            Buffer work = has_shared_routing ? shared_prep->work : checkout_scratch(c, cmd, work_bytes);
            Buffer x_sorted = can_reuse_x ? shared_x : checkout_scratch(c, cmd, xf_bytes);
            Buffer x_scales_buf =
                use_work_xscales ? work : checkout_scratch(c, cmd, size_t(n_pairs) * sizeof(float));
            const size_t bind_off_totals = has_shared_routing ? shared_prep->off_totals : off_totals;
            const size_t bind_off_sorted = has_shared_routing ? shared_prep->off_sorted : off_sorted;
            const size_t bind_off_mtiles = has_shared_routing ? shared_prep->off_mtiles : off_mtiles;
            const size_t bind_off_xscales =
                use_work_xscales ? (has_shared_routing ? shared_prep->off_xscales : off_xscales) : 0u;
            if (!work || !x_sorted || !x_scales_buf) return FTQ_ERROR_OUT_OF_MEMORY;

            const bool use_shared_rot_pre =
                !can_reuse_x && tbl->shared_rot_in && (n_pairs > n_unique_x) && (tbl->pc_max <= 4096u) &&
                (c->moeFwhtPreUniqueF32 != nil) &&
                ((use_w8a8 ? c->moePrepSortedI8Norot : c->moePrepSortedF16Norot) != nil);
            Buffer x_unique_rot = nil;
            if (use_shared_rot_pre) {
                size_t ue = 0u, ub = 0u;
                if (!ftq_internal::safe_mul_size(n_unique_x, size_t(tbl->pc_max), &ue) ||
                    !ftq_internal::safe_mul_size(ue, sizeof(float), &ub))
                    return FTQ_ERROR_BAD_SHAPE;
                x_unique_rot = checkout_scratch(c, cmd, ub);
                if (!x_unique_rot) return FTQ_ERROR_OUT_OF_MEMORY;
            }

            Buffer y_rot = nil;
            if (need_y_buf) {
                size_t ye = 0u, yb = 0u;
                if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                    !ftq_internal::safe_mul_size(ye, sizeof(float), &yb))
                    return FTQ_ERROR_BAD_SHAPE;
                y_rot = checkout_scratch(c, cmd, yb);
                if (!y_rot) return FTQ_ERROR_OUT_OF_MEMORY;
            }

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;

            if (!has_shared_routing) {
                if (tbl->max_slots <= 256u && n_pairs <= 65536u) {
                    // Single-TG fused routing (zero + histogram + scan + tile emit + scatter), 1024 threads when allowed.
                    [e setComputePipelineState:c->moeRouteMapTiles];
                    [e setBuffer:bids offset:off_ids atIndex:0];
                    [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                    [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                    [e setBuffer:work offset:off_sorted atIndex:3];
                    [e setBuffer:work offset:off_mtiles atIndex:4];
                    [e setBuffer:work offset:off_totals atIndex:5];
                    [e setBytes:&ma length:sizeof(ma) atIndex:6];
                    const unsigned route_threads = std::clamp<unsigned>(
                        unsigned(c->moeRouteMapTiles.maxTotalThreadsPerThreadgroup) & ~31u, 256u, 1024u);
                    [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(route_threads, 1u, 1u)];
                    stage_barrier(e, enc_conc, work);
                } else {
                    [e setComputePipelineState:c->moeZeroU32];
                    [e setBuffer:work offset:off_slot_count atIndex:0];
                    [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:1];
                    [e dispatchThreadgroups:MTLSizeMake((tbl->max_slots + 255u) / 256u, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    stage_barrier(e, enc_conc, work);

                    [e setComputePipelineState:c->moeHistPairs];
                    [e setBuffer:bids offset:off_ids atIndex:0];
                    [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                    [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                    [e setBuffer:work offset:off_slot_count atIndex:3];
                    [e setBytes:&ma length:sizeof(ma) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    stage_barrier(e, enc_conc, work);

                    [e setComputePipelineState:c->moeScanEmitTiles];
                    [e setBuffer:work offset:off_slot_count atIndex:0];
                    [e setBuffer:work offset:off_slot_off atIndex:1];
                    [e setBuffer:work offset:off_slot_cur atIndex:2];
                    [e setBuffer:work offset:off_mtiles atIndex:3];
                    [e setBuffer:work offset:off_totals atIndex:4];
                    [e setBytes:&ma length:sizeof(ma) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    stage_barrier(e, enc_conc, work);

                    [e setComputePipelineState:c->moeScatterPairs];
                    [e setBuffer:bids offset:off_ids atIndex:0];
                    [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                    [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                    [e setBuffer:work offset:off_slot_off atIndex:3];
                    [e setBuffer:work offset:off_slot_cur atIndex:4];
                    [e setBuffer:work offset:off_sorted atIndex:5];
                    [e setBytes:&ma length:sizeof(ma) atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    stage_barrier(e, enc_conc, work);
                }
            }
            if (!can_reuse_x) {
                if (use_shared_rot_pre) {
                    const uint32_t nt_u32 = n_tokens;
                    [e setComputePipelineState:c->moeFwhtPreUniqueF32];
                    [e setBuffer:tbl->blob_buf offset:size_t(tbl->shared_signs_in_off) atIndex:0];
                    [e setBuffer:bx offset:off_x atIndex:1];
                    [e setBuffer:x_unique_rot offset:0 atIndex:2];
                    [e setBytes:&ma length:sizeof(ma) atIndex:3];
                    [e setBytes:&nt_u32 length:sizeof(nt_u32) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(tbl->pc_max / 128u, uint32_t((n_unique_x + 7u) / 8u), 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    stage_barrier(e, enc_conc, x_unique_rot);

                    MetalMoeArgs ma_prep = ma;
                    ma_prep.valid_cols = tbl->pc_max;
                    ma_prep.x_slot_s = uint64_t(tbl->pc_max) * sizeof(float);
                    ma_prep.x_tok_s = uint64_t(n_x_slots) * ma_prep.x_slot_s;
                    Pipeline prep_pipe = use_w8a8 ? c->moePrepSortedI8Norot : c->moePrepSortedF16Norot;
                    [e setComputePipelineState:prep_pipe];
                    [e setBuffer:work offset:bind_off_sorted atIndex:0];
                    [e setBuffer:work offset:bind_off_totals atIndex:1];
                    [e setBuffer:bids offset:off_ids atIndex:2];
                    [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
                    [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
                    [e setBuffer:tbl->blob_buf offset:0 atIndex:5];
                    [e setBuffer:x_unique_rot offset:0 atIndex:6];
                    [e setBuffer:x_sorted offset:0 atIndex:7];
                    [e setBuffer:x_scales_buf offset:bind_off_xscales atIndex:8];
                    [e setBytes:&ma_prep length:sizeof(ma_prep) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(n_pairs, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else {
                    Pipeline prep_pipe = nil;
                    if (use_w8a8) {
                        const bool prep_norot = !tbl->has_rot_in && tbl->pc_max <= 4096u && c->moePrepSortedI8Norot;
                        prep_pipe = prep_norot ? c->moePrepSortedI8Norot : c->moePrepSortedI8;
                    } else {
                        const bool prep_norot = !tbl->has_rot_in && tbl->pc_max <= 4096u && c->moePrepSortedF16Norot;
                        prep_pipe = prep_norot ? c->moePrepSortedF16Norot : c->moePrepSortedF16;
                    }
                    [e setComputePipelineState:prep_pipe];
                    [e setBuffer:work offset:bind_off_sorted atIndex:0];
                    [e setBuffer:work offset:bind_off_totals atIndex:1];
                    [e setBuffer:bids offset:off_ids atIndex:2];
                    [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
                    [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
                    [e setBuffer:tbl->blob_buf offset:0 atIndex:5];
                    [e setBuffer:bx offset:off_x atIndex:6];
                    [e setBuffer:x_sorted offset:0 atIndex:7];
                    [e setBuffer:x_scales_buf offset:bind_off_xscales atIndex:8];
                    [e setBytes:&ma length:sizeof(ma) atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(n_pairs, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }
            }
            if (use_work_xscales) {
                stage_barrier(e, enc_conc, work, x_sorted);
            } else {
                stage_barrier(e, enc_conc, x_sorted, x_scales_buf);
            }

            if ((flags & FTQ_MOE_SKIP_MISSING) == 0u) {
                [e setComputePipelineState:c->moeZeroMissingF32];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                [e setBuffer:by offset:off_y atIndex:3];
                [e setBytes:&ma length:sizeof(ma) atIndex:4];
                [e setBuffer:work offset:bind_off_totals atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(std::min<uint32_t>(n_pairs, 256u), 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                if (!need_y_buf) stage_barrier(e, enc_conc, by);
            }

            const bool is_fp4_grouped =
                (!use_w8a8) && (grouped_pipe == tbl->moe_grouped_fp4_tensor_uniform);
            const bool bind_e2m1_grouped =
                (!use_w8a8) && (is_fp4_grouped || (tbl->uniform_rate && tbl->bind_e2m1_grouped && (tbl->lut_e2m1_pool != nil)));
            [e setComputePipelineState:grouped_pipe];
            if (use_tensor_grouped) {
                const NSUInteger tg_len =
                    (tile_m == 64u) ? 16384u : (is_fp4_grouped ? 8192u : 12288u);
                [e setThreadgroupMemoryLength:tg_len atIndex:0];
            }
            [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
            [e setBuffer:tbl->row_rates_pool offset:0 atIndex:1];
            [e setBuffer:tbl->scales_pool offset:0 atIndex:2];
            [e setBuffer:(use_w8a8 ? tbl->lut_i8_pool : (bind_e2m1_grouped ? tbl->lut_e2m1_pool : tbl->lut_half2_pool))
                  offset:0 atIndex:3];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
            [e setBuffer:work offset:bind_off_mtiles atIndex:5];
            [e setBuffer:work offset:bind_off_totals atIndex:6];
            [e setBuffer:work offset:bind_off_sorted atIndex:7];
            [e setBuffer:x_sorted offset:0 atIndex:8];
            [e setBuffer:x_scales_buf offset:bind_off_xscales atIndex:9];
            [e setBuffer:(y_rot ? y_rot : by) offset:(y_rot ? 0u : off_y) atIndex:10];
            [e setBytes:&ma length:sizeof(ma) atIndex:11];
            [e dispatchThreadgroups:MTLSizeMake((tbl->pr_max + 63u) / 64u, max_m_tiles, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            if (need_y_buf) {
                stage_barrier(e, enc_conc, y_rot, ((flags & FTQ_MOE_SKIP_MISSING) == 0u) ? by : nil);
                const uint32_t post_blocks =
                    (tbl->has_rot_out || keep_rot_out) ? (tbl->pr_max / 128u) : ((tbl->rows + 127u) / 128u);
                [e setComputePipelineState:c->moeFwhtPostSortedF32];
                [e setBuffer:work offset:bind_off_sorted atIndex:0];
                [e setBuffer:work offset:bind_off_totals atIndex:1];
                [e setBuffer:bids offset:off_ids atIndex:2];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
                [e setBuffer:tbl->blob_buf offset:0 atIndex:5];
                [e setBuffer:y_rot offset:0 atIndex:6];
                [e setBuffer:by offset:off_y atIndex:7];
                [e setBytes:&ma length:sizeof(ma) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(post_blocks, (n_pairs + 7u) / 8u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (out_prep) {
                out_prep->work = work;
                out_prep->x_sorted_f16 = use_w8a8 ? nil : x_sorted;
                out_prep->x_sorted_i8 = use_w8a8 ? x_sorted : nil;
                out_prep->off_totals = bind_off_totals;
                out_prep->off_sorted = bind_off_sorted;
                out_prep->off_mtiles = bind_off_mtiles;
                out_prep->off_xscales = bind_off_xscales;
                out_prep->max_m_tiles = max_m_tiles;
                out_prep->tile_m = tile_m;
                out_prep->grouped = true;
                out_prep->allow_x_reuse = true;
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        Buffer x_rot = nil, y_rot = nil;
        if (use_shared_rot_gemv) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(n_unique_x, size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb))
                return FTQ_ERROR_BAD_SHAPE;
            x_rot = checkout_scratch(c, cmd, xb);
            if (!x_rot) return FTQ_ERROR_OUT_OF_MEMORY;
        } else if (pre_rot_pairs_gemv) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb))
                return FTQ_ERROR_BAD_SHAPE;
            x_rot = checkout_scratch(c, cmd, xb);
            if (!x_rot) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        if (need_y_buf) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb))
                return FTQ_ERROR_BAD_SHAPE;
            y_rot = checkout_scratch(c, cmd, yb);
            if (!y_rot) return FTQ_ERROR_OUT_OF_MEMORY;
        }

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;

        if (use_shared_rot_gemv) {
            const uint32_t nt_u32 = n_tokens;
            [e setComputePipelineState:c->moeFwhtPreUniqueF32];
            [e setBuffer:tbl->blob_buf offset:size_t(tbl->shared_signs_in_off) atIndex:0];
            [e setBuffer:bx offset:off_x atIndex:1];
            [e setBuffer:x_rot offset:0 atIndex:2];
            [e setBytes:&ma length:sizeof(ma) atIndex:3];
            [e setBytes:&nt_u32 length:sizeof(nt_u32) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(tbl->pc_max / 128u, uint32_t((n_unique_x + 7u) / 8u), 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            stage_barrier(e, enc_conc, x_rot);
        } else if (pre_rot_pairs_gemv) {
            [e setComputePipelineState:c->moeFwhtPrePairsF32];
            [e setBuffer:bids offset:off_ids atIndex:0];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:x_rot offset:0 atIndex:5];
            [e setBytes:&ma length:sizeof(ma) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(tbl->pc_max / 128u, (n_pairs + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            stage_barrier(e, enc_conc, x_rot);
        }

        {
            MetalMoeArgs ma_gemv = ma;
            if (use_shared_rot_gemv) {
                ma_gemv.valid_cols = tbl->pc_max;
                ma_gemv.x_slot_s = uint64_t(tbl->pc_max) * sizeof(float);
                ma_gemv.x_tok_s = uint64_t(n_x_slots) * ma_gemv.x_slot_s;
                ma_gemv.x_is_rot_buf = 0u;
            }
            uint32_t gemv_x = (tbl->pr_max + 15u) / 16u;
            Pipeline gemv_pipe = fuse_moe_rot_in
                                     ? (tbl->uniform_rate ? tbl->moe_gemv_uniform : c->moeGemmF32Pairs)
                                     : (tbl->uniform_rate ? tbl->moe_gemv_uniform_norot : c->moeGemmF32PairsNorot);
            const uint32_t pairs_for_split = (exec_mode == FTQ_EXEC_DECODE) ? top_k : n_pairs;
            unsigned gemv_threads = moe_gemv_split_threads(gemv_pipe, tbl->pc_max / 16u, gemv_x * pairs_for_split);
            if (!fuse_moe_rot_in && tbl->uniform_rate && gemv_x >= 16u && pairs_for_split >= 4u) {
                const uint32_t r4_x = (gemv_x + 3u) / 4u;
                const uint32_t r4_groups = r4_x * pairs_for_split;
                const uint32_t k_tiles = tbl->pc_max / 16u;
                if (tbl->moe_gemv_uniform_norot_r4_s8 && r4_groups * 4u <= 1024u && k_tiles >= 8u) {
                    gemv_pipe = tbl->moe_gemv_uniform_norot_r4_s8;
                    gemv_x = r4_x;
                    gemv_threads = 256u;
                } else if (tbl->moe_gemv_uniform_norot_r4_s4 && r4_groups * 4u >= 512u) {
                    gemv_pipe = tbl->moe_gemv_uniform_norot_r4_s4;
                    gemv_x = r4_x;
                    gemv_threads = 128u;
                }
            }
            const bool bind_e2m1_gemv =
                tbl->uniform_rate && tbl->bind_e2m1_gemv && (tbl->lut_e2m1_pool != nil);
            [e setComputePipelineState:gemv_pipe];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
            [e setBuffer:tbl->row_rates_pool offset:0 atIndex:1];
            [e setBuffer:tbl->scales_pool offset:0 atIndex:2];
            [e setBuffer:(bind_e2m1_gemv ? tbl->lut_e2m1_pool : tbl->lut_half2_pool) offset:0 atIndex:3];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
            [e setBuffer:bids offset:off_ids atIndex:5];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:6];
            [e setBuffer:(x_rot ? x_rot : bx) offset:(x_rot ? 0u : off_x) atIndex:7];
            [e setBuffer:(y_rot ? y_rot : by) offset:(y_rot ? 0u : off_y) atIndex:8];
            [e setBytes:&ma_gemv length:sizeof(ma_gemv) atIndex:9];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:10];
            if (fuse_moe_rot_in) [e setThreadgroupMemoryLength:(gemv_threads / 32u) * 128u * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(gemv_x, n_pairs, 1u)
              threadsPerThreadgroup:MTLSizeMake(gemv_threads, 1u, 1u)];
        }

        if (need_y_buf) {
            stage_barrier(e, enc_conc, y_rot);
            const uint32_t post_blocks =
                (tbl->has_rot_out || keep_rot_out) ? (tbl->pr_max / 128u) : ((tbl->rows + 127u) / 128u);
            [e setComputePipelineState:c->moeFwhtPostPairsF32];
            [e setBuffer:bids offset:off_ids atIndex:0];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:3];
            [e setBuffer:y_rot offset:0 atIndex:4];
            [e setBuffer:by offset:off_y atIndex:5];
            [e setBytes:&ma length:sizeof(ma) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(post_blocks, (n_pairs + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

namespace ftq_metal_internal {

ftq_status metal_encode_moe_gemm_f32(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, Command cmd,
    const MetalMoeDesc *desc,
    Buffer bids, size_t off_ids,
    Buffer be2s, size_t off_expert_to_slot,
    Buffer bx, size_t off_x,
    Buffer by, size_t off_y) {
    return encode_moe_gemm_f32_impl(
        c, tbl, (__bridge void *)cmd, desc,
        (__bridge void *)bids, off_ids,
        (__bridge void *)be2s, off_expert_to_slot,
        (__bridge void *)bx, off_x,
        (__bridge void *)by, off_y,
        false, nullptr, nullptr);
}

} // namespace ftq_metal_internal

namespace ftq_metal_bridge {

ftq_status encode_moe_gemm_raw_f32(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, id<MTLCommandBuffer> cmd, const MetalMoeDesc *desc,
    id<MTLBuffer> bids, size_t off_ids, id<MTLBuffer> be2s, size_t off_expert_to_slot, id<MTLBuffer> bx, size_t off_x,
    id<MTLBuffer> y_rot, size_t off_y_rot, const MoeRawPrep *shared_prep, MoeRawPrep *out_prep) {
    return encode_moe_gemm_f32_impl(c, tbl, (__bridge void *)cmd, desc,
                                    (__bridge void *)bids, off_ids,
                                    (__bridge void *)be2s, off_expert_to_slot,
                                    (__bridge void *)bx, off_x,
                                    (__bridge void *)y_rot, off_y_rot,
                                    true, shared_prep, out_prep);
}

ftq_status encode_pt_moe_weighted_reduce(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, id<MTLCommandBuffer> cmd,
    const ftq_metal_internal::MetalMoeDesc *desc, id<MTLBuffer> bids, size_t off_ids, id<MTLBuffer> be2s,
    size_t off_e2s, id<MTLBuffer> bx, size_t off_x, id<MTLBuffer> bprobs, size_t off_probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes, id<MTLBuffer> bres, size_t off_res,
    uint64_t residual_row_stride_bytes, id<MTLBuffer> by, size_t off_y, uint64_t y_row_stride_bytes) {
    if (!c || !tbl || !tbl->is_pt || tbl->owner != c || !cmd || !desc) return FTQ_ERROR_INVALID_ARG;
    if ((be2s != nil) != (desc->n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if (!be2s && off_e2s != 0u) return FTQ_ERROR_INVALID_ARG;
    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t out_rows = tbl->rows;
    if (n_tokens == 0u || out_rows == 0u) return FTQ_OK;

    const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    const uint64_t ids_tok_b  = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : (uint64_t(top_k) * ids_slot_b);
    const uint64_t x_slot_b   = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : (uint64_t(tbl->cols) * sizeof(float));
    const uint64_t x_tok_b    = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : (uint64_t(desc->n_x_slots) * x_slot_b);
    const uint64_t p_slot_b   = probs_slot_stride_bytes ? probs_slot_stride_bytes : uint64_t(sizeof(float));
    const uint64_t p_tok_b    = probs_token_stride_bytes ? probs_token_stride_bytes : (uint64_t(top_k) * p_slot_b);
    const uint64_t y_row_b    = y_row_stride_bytes ? y_row_stride_bytes : (uint64_t(out_rows) * sizeof(float));
    const uint64_t res_row_b  = bres ? (residual_row_stride_bytes ? residual_row_stride_bytes : (uint64_t(out_rows) * sizeof(float))) : 0ull;

    MetalMoeArgs ma{};
    ma.n_pairs = n_tokens * top_k;
    ma.top_k = top_k;
    ma.n_x_slots = desc->n_x_slots;
    ma.n_slots = tbl->max_slots;
    ma.n_logical_experts = desc->n_logical_experts;
    ma.valid_rows = tbl->rows;
    ma.valid_cols = tbl->cols;
    ma.ids_slot_s = ids_slot_b;
    ma.ids_tok_s = ids_tok_b;
    ma.x_slot_s = x_slot_b;
    ma.x_tok_s = x_tok_b;

    struct PtMoeReduceArgsHost {
        uint32_t out_rows;
        uint32_t has_residual;
        uint64_t probs_slot_s;
        uint64_t probs_tok_s;
        uint64_t res_row_s;
        uint64_t y_row_s;
    };
    PtMoeReduceArgsHost ra{};
    ra.out_rows = out_rows;
    ra.has_residual = bres ? 1u : 0u;
    ra.probs_slot_s = p_slot_b;
    ra.probs_tok_s = p_tok_b;
    ra.res_row_s = res_row_b / sizeof(float);
    ra.y_row_s = y_row_b / sizeof(float);

    Buffer e2s_bind = be2s ? be2s : bids;
    const size_t e2s_off = be2s ? off_e2s : off_ids;
    bool owned = true, conc = false;
    Encoder e = acquire_encoder(c, cmd, &owned, &conc);
    if (!e) return FTQ_ERROR_BACKEND;
    [e setComputePipelineState:c->ptMoeWeightedReduceF32];
    [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
    [e setBuffer:tbl->slots_buf offset:0 atIndex:1];
    [e setBuffer:bids offset:off_ids atIndex:2];
    [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
    [e setBuffer:bx offset:off_x atIndex:4];
    [e setBuffer:bprobs offset:off_probs atIndex:5];
    [e setBuffer:(bres ? bres : by) offset:(bres ? off_res : off_y) atIndex:6];
    [e setBuffer:by offset:off_y atIndex:7];
    [e setBytes:&ma length:sizeof(ma) atIndex:8];
    [e setBytes:&ra length:sizeof(ra) atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(out_rows) + 3ull) / 4ull), n_tokens, 1u)
      threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    if (owned) [e endEncoding];
    return FTQ_OK;
}

} // namespace ftq_metal_bridge
