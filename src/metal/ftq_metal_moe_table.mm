// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// MoE tables over zero-copy expert blobs, and the uniform-rate MoE pipeline cache (function-constant
// specialized decode GEMV / grouped MMA / grouped tensor kernels).
#include "ftq_metal_internal.hpp"

using namespace ftq_metal_internal;

namespace {
ftq_status specialize_moe(ftq_metal_ctx *c, uint16_t nc, uint16_t fb, uint32_t lutEntries, bool use_clut,
                          bool gemv_is_e2m1, bool grouped_is_e2m1, bool use_fp4_t,
                          Pipeline *out_gemv, Pipeline *out_gemv_norot,
                          Pipeline *out_gemv_norot_r4_s4, Pipeline *out_gemv_norot_r4_s8,
                          Pipeline *out_mma, Pipeline *out_tensor,
                          Pipeline *out_fp4_tensor, Pipeline *out_w8a8_tensor) {
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t shift = lutEntries == 1024u ? 21u : 22u, mask = lutEntries - 1u;
    bool var = false;
    uint32_t tiles = 0u;
    NSNumber *key = @((uint64_t(grouped_is_e2m1 ? 1u : 0u) << 31) | (uint64_t(use_fp4_t ? 1u : 0u) << 30) |
                      (uint64_t(gemv_is_e2m1 ? 1u : 0u) << 29) | (uint64_t(use_clut ? 1u : 0u) << 28) |
                      (uint64_t(lutEntries) << 12) | (uint64_t(nc) << 4) | fb);
    NSArray *pipelines = c->moeCache[key];
    auto make_moe_consts = [&](bool is_e2m1_flag) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
        [v setConstantValue:&is_e2m1_flag type:MTLDataTypeBool atIndex:6];
        return v;
    };
    if (!pipelines) {
        MTLFunctionConstantValues *v_gemv = make_moe_consts(gemv_is_e2m1);
        MTLFunctionConstantValues *v_grp  = (grouped_is_e2m1 == gemv_is_e2m1) ? v_gemv : make_moe_consts(grouped_is_e2m1);
        MTLFunctionConstantValues *v_fp4  = gemv_is_e2m1 ? v_gemv : make_moe_consts(true);
        Pipeline moe_gemv_uniform =
            pipeline(c, c->libraryFast, use_clut ? @"moe_gemv_f32_uniform_clut" : @"moe_gemv_f32_uniform", v_gemv);
        Pipeline moe_gemv_uniform_norot = pipeline(
            c, c->libraryFast, use_clut ? @"moe_gemv_f32_uniform_norot_clut" : @"moe_gemv_f32_uniform_norot", v_gemv);
        Pipeline moe_gemv_norot_r4_s4 = pipeline(
            c, c->libraryFast, use_clut ? @"moe_gemv_f32_uniform_norot_r4_clut_s4" : @"moe_gemv_f32_uniform_norot_r4_s4", v_gemv);
        Pipeline moe_gemv_norot_r4_s8 = pipeline(
            c, c->libraryFast, use_clut ? @"moe_gemv_f32_uniform_norot_r4_clut_s8" : @"moe_gemv_f32_uniform_norot_r4_s8", v_gemv);
        if (moe_gemv_norot_r4_s4 && moe_gemv_norot_r4_s4.maxTotalThreadsPerThreadgroup < 128)
            moe_gemv_norot_r4_s4 = nil;
        if (moe_gemv_norot_r4_s8 && moe_gemv_norot_r4_s8.maxTotalThreadsPerThreadgroup < 256)
            moe_gemv_norot_r4_s8 = nil;
        Pipeline moe_mma_uniform  = pipeline(c, c->libraryFast, @"moe_grouped_f16_mma_uniform", v_grp);
        Pipeline moe_tensor_uniform = (c->hasTensor && c->libraryTensor)
                                          ? pipeline(c, c->libraryTensor, @"moe_grouped_f16_tensor_uniform", v_grp)
                                          : nil;
        if (moe_tensor_uniform && (moe_tensor_uniform.threadExecutionWidth != 32 || moe_tensor_uniform.maxTotalThreadsPerThreadgroup < 128))
            moe_tensor_uniform = nil;
        Pipeline moe_fp4_tensor_uniform = (use_fp4_t && fb == 0u && c->hasFp4Tensor && c->libraryTensorFp4)
                                              ? pipeline(c, c->libraryTensorFp4, @"moe_grouped_fp4_tensor_uniform", v_fp4)
                                              : nil;
        if (moe_fp4_tensor_uniform && (moe_fp4_tensor_uniform.threadExecutionWidth != 32 || moe_fp4_tensor_uniform.maxTotalThreadsPerThreadgroup < 128))
            moe_fp4_tensor_uniform = nil;
        Pipeline moe_w8a8_tensor_uniform = (c->isApple10 && c->hasTensor && c->libraryTensor)
                                               ? pipeline(c, c->libraryTensor, @"moe_grouped_w8a8_tensor_uniform", v_grp)
                                               : nil;
        if (moe_w8a8_tensor_uniform && (moe_w8a8_tensor_uniform.threadExecutionWidth != 32 || moe_w8a8_tensor_uniform.maxTotalThreadsPerThreadgroup < 128))
            moe_w8a8_tensor_uniform = nil;
        if (!moe_gemv_uniform || !moe_gemv_uniform_norot || !moe_mma_uniform) return FTQ_ERROR_BACKEND;
        if (moe_gemv_uniform.threadExecutionWidth != 32 || moe_gemv_uniform.maxTotalThreadsPerThreadgroup < 128 ||
            moe_gemv_uniform_norot.threadExecutionWidth != 32 || moe_gemv_uniform_norot.maxTotalThreadsPerThreadgroup < 128 ||
            moe_mma_uniform.threadExecutionWidth != 32 || moe_mma_uniform.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_ERROR_UNSUPPORTED;
        pipelines = @[ moe_gemv_uniform, moe_mma_uniform, (moe_tensor_uniform ? (id)moe_tensor_uniform : (id)[NSNull null]),
                       moe_gemv_uniform_norot, (moe_w8a8_tensor_uniform ? (id)moe_w8a8_tensor_uniform : (id)[NSNull null]),
                       (moe_gemv_norot_r4_s4 ? (id)moe_gemv_norot_r4_s4 : (id)[NSNull null]),
                       (moe_gemv_norot_r4_s8 ? (id)moe_gemv_norot_r4_s8 : (id)[NSNull null]),
                       (moe_fp4_tensor_uniform ? (id)moe_fp4_tensor_uniform : (id)[NSNull null]) ];
        c->moeCache[key] = pipelines;
        ftq_metal_bridge::ctx_flush_archives(c);
    }
    *out_gemv = pipelines[0];
    *out_mma  = pipelines[1];
    *out_tensor = (pipelines[2] != [NSNull null]) ? pipelines[2] : nil;
    *out_gemv_norot = pipelines[3];
    *out_w8a8_tensor = (pipelines[4] != [NSNull null]) ? pipelines[4] : nil;
    *out_gemv_norot_r4_s4 = (pipelines[5] != [NSNull null]) ? pipelines[5] : nil;
    *out_gemv_norot_r4_s8 = (pipelines[6] != [NSNull null]) ? pipelines[6] : nil;
    *out_fp4_tensor = (pipelines[7] != [NSNull null]) ? pipelines[7] : nil;
    return FTQ_OK;
}
} // namespace

static bool pt_format_matches_class(const ftq_format &fmt, const ftq_moe_class_desc &cls) {
    return fmt.rows == cls.rows && fmt.cols == cls.cols && fmt.flags == cls.flags &&
           fmt.rate_q3 == cls.rate_q3 && fmt.lut_kind == cls.lut_kind &&
           fmt.scale_kind == cls.scale_kind && fmt.lut_id == cls.lut_id &&
           fmt.lut_version == cls.lut_version;
}

static ftq_status build_static_pt_moe_part(
    ftq_metal_ctx *c, uint32_t n_slots, const uint8_t *host_headers64,
    id<MTLBuffer> buf, size_t base_byte_offset, uint64_t max_part_len,
    uint64_t blob_stride_bytes, const ftq_moe_class_desc *expected_cls,
    std::unique_ptr<ftq_metal_moe_part> *out_table) {
    const uint8_t *base_ptr = static_cast<const uint8_t *>(buf.contents);

    std::unique_ptr<ftq_metal_moe_part> tbl(new (std::nothrow) ftq_metal_moe_part{});
    if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
    tbl->owner = c;
    tbl->max_slots = n_slots;
    tbl->blob_buf = buf;
    tbl->is_pt = true;

    /* Validate minimum header footprint for all n_slots BEFORE allocating host vectors (Codex R3-H2). */
    if (n_slots == 0u || max_part_len < 64ull) return FTQ_ERROR_BUFFER_TOO_SMALL;
    {
        uint64_t min_hdr_bytes = 0ull;
        if (blob_stride_bytes > 0ull) {
            uint64_t last_off = 0ull;
            if (!ftq_internal::safe_mul_u64(uint64_t(n_slots - 1u), blob_stride_bytes, &last_off) ||
                !ftq_internal::safe_add_u64(last_off, 64ull, &min_hdr_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        } else {
            if (!ftq_internal::safe_mul_u64(uint64_t(n_slots), 64ull, &min_hdr_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
        if (min_hdr_bytes > max_part_len) return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    try {
    std::vector<MetalMoePtSlot> h_slots(n_slots);
    std::vector<uint8_t> h_valid(n_slots, 1u);
    ftq_moe_class_desc locked_cls{};
    bool has_locked_cls = false;
    if (expected_cls && expected_cls->rows != 0u) {
        ftq_status vst = ftq_pt_class_validate(expected_cls->rows, expected_cls->cols, expected_cls->flags,
                                               expected_cls->rate_q3, expected_cls->lut_kind, expected_cls->scale_kind,
                                               expected_cls->lut_id, expected_cls->lut_version);
        if (vst != FTQ_OK) return vst;
        locked_cls = *expected_cls;
        has_locked_cls = true;
    }

    uint64_t running_off = 0ull;
    bool all_fp16_safe = true;
    bool try_exact_i8 = false;
    bool try_approx_w8a8 = false;
    std::vector<uint8_t> h_sidecar_pool;
    std::vector<float> h_sidecar_rscales;
    uint32_t sidecar_bytes_per_slot = 0u;

    for (uint32_t e = 0u; e < n_slots; ++e) {
        uint64_t header_rel = 0ull;
        if (blob_stride_bytes > 0ull) {
            if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
            header_rel = uint64_t(e) * blob_stride_bytes;
        } else {
            header_rel = running_off;
        }
        if (header_rel > max_part_len || 64ull > max_part_len - header_rel) return FTQ_ERROR_BUFFER_TOO_SMALL;
        const uint64_t h_off = base_byte_offset + header_rel;
        const uint64_t rem_bytes = max_part_len - header_rel;
        const uint64_t hdr_bound = (blob_stride_bytes > 0ull)
            ? std::min<uint64_t>(blob_stride_bytes, rem_bytes)
            : rem_bytes;
        const uint8_t *hdr_ptr = (host_headers64 != nullptr)
            ? (host_headers64 + size_t(e) * 64u)
            : (base_ptr + size_t(h_off));
        ftq_blob_layout lay{};
        ftq_status st = ftq_internal::parse_blob_header_bounded(hdr_ptr, hdr_bound, &lay, /*allow_passthrough=*/true);
        if (st != FTQ_OK) return st;
        if (!ftq_format_is_passthrough(&lay.fmt)) return FTQ_ERROR_CLASS_MISMATCH;

        if (!has_locked_cls) {
            /* PT-only wildcard slot-0 full-class lock */
            ftq_moe_class_desc_init_passthrough(&locked_cls, lay.fmt.rows, lay.fmt.cols,
                                                lay.fmt.lut_kind, lay.fmt.scale_kind,
                                                lay.fmt.lut_id, lay.fmt.lut_version);
            has_locked_cls = true;
        } else if (!pt_format_matches_class(lay.fmt, locked_cls)) {
            return FTQ_ERROR_CLASS_MISMATCH;
        }

        uint64_t rel_off = 0ull;
        if (blob_stride_bytes > 0ull) {
            rel_off = uint64_t(e) * blob_stride_bytes;
        } else {
            rel_off = running_off;
            if (lay.blob_bytes > UINT64_MAX - running_off) return FTQ_ERROR_BAD_SHAPE;
            running_off += lay.blob_bytes;
        }
        if (rel_off > max_part_len || lay.blob_bytes > max_part_len - rel_off) return FTQ_ERROR_BUFFER_TOO_SMALL;
        const size_t blob_off = size_t(base_byte_offset + rel_off);
        if ((blob_off & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

        const uint8_t *bp = base_ptr + blob_off;
        ftq_section_spans sp{};
        sp.payload = bp + lay.payload_offset;
        sp.payload_bytes = lay.payload_bytes;
        sp.scales = bp + lay.scales_offset;
        sp.scales_bytes = lay.scales_bytes;
        ftq_tensor tv{};
        st = ftq_tensor_from_sections(&lay.fmt, &sp, &tv);
        if (st != FTQ_OK) return st;

        if (e == 0u) {
            if (tv.fmt.cols > kMaxMetalPtCols) return FTQ_ERROR_BAD_SHAPE;
            /* Verify logical_bound can hold all n_slots blobs BEFORE allocating any sidecar pools (Codex R2-H4). */
            uint64_t min_part_bytes = 0ull;
            if (blob_stride_bytes > 0ull) {
                uint64_t last_off = 0ull;
                if (!ftq_internal::safe_mul_u64(uint64_t(n_slots - 1u), blob_stride_bytes, &last_off) ||
                    !ftq_internal::safe_add_u64(last_off, lay.blob_bytes, &min_part_bytes)) {
                    return FTQ_ERROR_BAD_SHAPE;
                }
            } else {
                if (!ftq_internal::safe_mul_u64(uint64_t(n_slots), lay.blob_bytes, &min_part_bytes)) {
                    return FTQ_ERROR_BAD_SHAPE;
                }
            }
            if (min_part_bytes > max_part_len) return FTQ_ERROR_BUFFER_TOO_SMALL;

            tbl->rows = tv.fmt.rows;
            tbl->cols = tv.fmt.cols;
            tbl->pr_max = tv.fmt.rows;
            tbl->pc_max = tv.fmt.cols;
            tbl->pt_kind = ftq_format_pt_kind(&tv.fmt);
            tbl->pt_scale_kind = tv.fmt.scale_kind;
            tbl->pt_block_rows = ftq_format_pt_block_rows(&tv.fmt);
            tbl->pt_block_cols = ftq_format_pt_block_cols(&tv.fmt);
            tbl->weight_class = locked_cls;
            if (c->hasTensor && c->isApple10) {
                if (tbl->pt_kind == FTQ_PT_E2M1_MXFP4) {
                    if (metal_pt_sidecar_bytes_per_slot(tbl->rows, tbl->cols, tbl->pt_kind, &sidecar_bytes_per_slot)) {
                        try_exact_i8 = true;
                    }
                } else if ((tbl->pt_kind == FTQ_PT_E2M1_NVFP4_MUL || tbl->pt_kind == FTQ_PT_E2M1_NVFP4_DIV) &&
                           kMetalPtEnableNvfp4ApproxW8A8) {
                    if (metal_pt_sidecar_bytes_per_slot(tbl->rows, tbl->cols, tbl->pt_kind, &sidecar_bytes_per_slot)) {
                        try_approx_w8a8 = true;
                    }
                }
            }
            if (try_exact_i8 || try_approx_w8a8) {
                size_t pool_bytes = 0u, rsc_elems = 0u;
                if (!ftq_internal::safe_mul_size(size_t(n_slots), size_t(sidecar_bytes_per_slot), &pool_bytes) ||
                    !ftq_internal::safe_mul_size(size_t(n_slots), size_t(tbl->rows), &rsc_elems)) {
                    try_exact_i8 = false;
                    try_approx_w8a8 = false;
                    sidecar_bytes_per_slot = 0u;
                } else {
                    try {
                        h_sidecar_pool.resize(pool_bytes, 0u);
                        h_sidecar_rscales.resize(rsc_elems, 0.0f);
                    } catch (const std::bad_alloc &) {
                        return FTQ_ERROR_OUT_OF_MEMORY;
                    }
                }
            }
        }

        if (!metal_pt_compute_fp16_safe(tv.fmt, tv.scales)) {
            all_fp16_safe = false;
        }

        uint32_t slot_w8 = 0u;
        if (try_exact_i8) {
            std::vector<uint8_t> sh;
            std::vector<float> rs;
            if (metal_pt_build_mxfp4_sidecar(tv.fmt, tv.payload, static_cast<const uint8_t *>(tv.scales), &sh, &rs) &&
                sh.size() <= size_t(sidecar_bytes_per_slot) && rs.size() == size_t(tbl->rows)) {
                std::memcpy(h_sidecar_pool.data() + size_t(e) * size_t(sidecar_bytes_per_slot), sh.data(), sh.size());
                std::memcpy(h_sidecar_rscales.data() + size_t(e) * size_t(tbl->rows), rs.data(), rs.size() * sizeof(float));
                slot_w8 = 1u;
            } else {
                try_exact_i8 = false;
                h_sidecar_pool.clear();
                h_sidecar_rscales.clear();
            }
        } else if (try_approx_w8a8) {
            std::vector<uint8_t> mb;
            std::vector<float> rs;
            if (metal_pt_build_nvfp4_sidecar(tv.fmt, tv.payload, static_cast<const uint8_t *>(tv.scales), &mb, &rs) &&
                mb.size() <= size_t(sidecar_bytes_per_slot) && rs.size() == size_t(tbl->rows)) {
                std::memcpy(h_sidecar_pool.data() + size_t(e) * size_t(sidecar_bytes_per_slot), mb.data(), mb.size());
                std::memcpy(h_sidecar_rscales.data() + size_t(e) * size_t(tbl->rows), rs.data(), rs.size() * sizeof(float));
                slot_w8 = 1u;
            } else {
                try_approx_w8a8 = false;
                h_sidecar_pool.clear();
                h_sidecar_rscales.clear();
            }
        }

        MetalMoePtSlot sl{};
        sl.payload_off_bytes = uint64_t(blob_off + size_t(lay.payload_offset));
        sl.scales_off_bytes = uint64_t(blob_off + size_t(lay.scales_offset));
        sl.sidecar_off_bytes = uint64_t(e) * uint64_t(sidecar_bytes_per_slot);
        sl.sidecar_row_scales_off_elems = uint64_t(e) * uint64_t(tbl->rows);
        sl.global_scale = ftq_format_pt_global_scale(&tv.fmt);
        sl.rows = tv.fmt.rows;
        sl.cols = tv.fmt.cols;
        sl.scale_rows = metal_pt_scale_rows(tv.fmt);
        sl.scale_cols = metal_pt_scale_cols(tv.fmt);
        sl.pt_kind = tbl->pt_kind;
        sl.scale_kind = tbl->pt_scale_kind;
        sl.block_rows = tbl->pt_block_rows;
        sl.block_cols = tbl->pt_block_cols;
        sl.valid = 1u;
        sl.w8a8_eligible = slot_w8;
        sl.pad0 = 0u;
        h_slots[e] = sl;
    }

    if (!try_exact_i8 && !try_approx_w8a8) {
        for (auto &sl : h_slots) sl.w8a8_eligible = 0u;
    }

    tbl->all_fp16_mma_safe = all_fp16_safe;
    tbl->pt_all_exact_i8 = try_exact_i8;
    tbl->pt_all_approx_w8a8 = try_approx_w8a8;
    tbl->all_w8a8_eligible = try_exact_i8 || (try_approx_w8a8 && kMetalPtEnableNvfp4ApproxW8A8);
    tbl->pt_sidecar_bytes_per_slot = sidecar_bytes_per_slot;

    tbl->slots_buf = allocate(c, h_slots.size() * sizeof(MetalMoePtSlot), h_slots.data());
    tbl->slot_valid_buf = allocate(c, h_valid.size(), h_valid.data());
    if (!tbl->slots_buf || !tbl->slot_valid_buf) return FTQ_ERROR_OUT_OF_MEMORY;
    if (try_exact_i8 || try_approx_w8a8) {
        tbl->pt_sidecar_pool = allocate(c, h_sidecar_pool.size(), h_sidecar_pool.data());
        tbl->pt_sidecar_row_scales_pool = allocate(c, h_sidecar_rscales.size() * sizeof(float), h_sidecar_rscales.data());
        if (!tbl->pt_sidecar_pool || !tbl->pt_sidecar_row_scales_pool) return FTQ_ERROR_OUT_OF_MEMORY;
    }

    if (ftq_status status = ensure_pt_pipelines(c); status != FTQ_OK) return status;
    *out_table = std::move(tbl);
    return FTQ_OK;
    } catch (const std::bad_alloc &) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
}

static ftq_status build_static_moe_part(
    ftq_metal_ctx *c, uint32_t n_slots, const uint8_t *host_headers64,
    void *mtl_buf, size_t base_byte_offset, uint64_t logical_bound_bytes,
    uint64_t blob_stride_bytes, const ftq_moe_class_desc *expected_cls,
    std::unique_ptr<ftq_metal_moe_part> *out_table) {
    if (!out_table) return FTQ_ERROR_INVALID_ARG;
    *out_table = nullptr;
    if (!c || n_slots == 0u || !mtl_buf) return FTQ_ERROR_INVALID_ARG;
    if ((base_byte_offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_ERROR_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (buf.storageMode != MTLStorageModeShared) return FTQ_ERROR_UNSUPPORTED;
        const uint8_t *base_ptr = static_cast<const uint8_t *>(buf.contents);
        if (!base_ptr) return FTQ_ERROR_UNSUPPORTED;
        if (base_byte_offset > buf.length) return FTQ_ERROR_BUFFER_TOO_SMALL;
        const uint64_t max_part_len = std::min<uint64_t>(uint64_t(buf.length - base_byte_offset), logical_bound_bytes);

        /* Early dispatch to PT static MoE part if expected_cls or slot 0 is pass-through. */
        if (expected_cls && expected_cls->rows != 0u && (expected_cls->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
            return build_static_pt_moe_part(c, n_slots, host_headers64, buf, base_byte_offset, max_part_len,
                                            blob_stride_bytes, expected_cls, out_table);
        }
        if (max_part_len >= 64ull) {
            const uint8_t *hdr0 = host_headers64 ? host_headers64 : (base_ptr + base_byte_offset);
            const uint64_t b0 = (blob_stride_bytes > 0ull) ? std::min<uint64_t>(blob_stride_bytes, max_part_len) : max_part_len;
            ftq_blob_layout lay0{};
            if (ftq_internal::parse_blob_header_bounded(hdr0, b0, &lay0, /*allow_passthrough=*/true) == FTQ_OK &&
                ftq_format_is_passthrough(&lay0.fmt)) {
                if (expected_cls && expected_cls->rows != 0u) return FTQ_ERROR_CLASS_MISMATCH;
                return build_static_pt_moe_part(c, n_slots, host_headers64, buf, base_byte_offset, max_part_len,
                                                blob_stride_bytes, nullptr, out_table);
            }
        }

        std::unique_ptr<ftq_metal_moe_part> tbl(new (std::nothrow) ftq_metal_moe_part{});
        if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
        tbl->owner = c;
        tbl->max_slots = n_slots;
        tbl->blob_buf = buf;

        std::vector<MetalMoeSlot> h_slots(n_slots);
        std::vector<TileRowRate> h_rates;
        std::vector<float> h_scales;
        std::vector<float> h_luts;
        std::vector<uint32_t> h_luts_h2;
        std::vector<uint8_t> h_luts_e2m1;
        std::vector<uint16_t> h_luts_i8;
        struct BuiltinLutKey {
            uint8_t kind;
            uint16_t id;
            uint16_t version;
            uint64_t off_elems;
            uint64_t i8_off_elems;
        };
        struct UniqueLutKey {
            uint8_t kind;
            const void *raw_ptr;
            size_t raw_bytes;
            uint64_t off_elems;
            uint64_t i8_off_elems;
        };
        std::vector<BuiltinLutKey> builtin_luts;
        std::vector<UniqueLutKey> unique_luts;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        struct OvfProbeSlot {
            uint32_t slot;
            uint32_t ovf_rows;
            uint32_t ovf_cols;
        };
        std::vector<OvfProbeSlot> ovf_slots;
#endif
        uint64_t running_off = 0ull;
        bool uniform_rate = true;
        bool has_custom_lut = false;
        bool all_e2m1 = (n_slots > 0u);
        bool all_fp16_mma_safe = true;
        bool all_w8a8_eligible = true;
        bool shared_rot_in = (n_slots > 0u);
        bool shared_rot_out = (n_slots > 0u);
        uint64_t shared_sin_off = 0ull;
        uint64_t shared_sout_off = 0ull;
        uint64_t shared_sin_bytes = 0ull;
        uint64_t shared_sout_bytes = 0ull;
        uint16_t u_nc = 0u, u_fb = 0u;
        uint32_t u_lut_entries = 0u;

        for (uint32_t e = 0u; e < n_slots; ++e) {
            uint64_t header_rel = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
                header_rel = uint64_t(e) * blob_stride_bytes;
            } else {
                header_rel = running_off;
            }
            if (header_rel > max_part_len || 64ull > max_part_len - header_rel) return FTQ_ERROR_BUFFER_TOO_SMALL;
            const uint64_t h_off = base_byte_offset + header_rel;
            const uint64_t rem_bytes = max_part_len - header_rel;
            const uint64_t hdr_bound = (blob_stride_bytes > 0ull)
                ? std::min<uint64_t>(blob_stride_bytes, rem_bytes)
                : rem_bytes;
            const uint8_t *hdr_ptr = (host_headers64 != nullptr)
                ? (host_headers64 + size_t(e) * 64u)
                : (base_ptr + size_t(h_off));
            ftq_blob_layout lay{};
            ftq_status st = ftq_internal::parse_blob_header_bounded(hdr_ptr, hdr_bound, &lay, /*allow_passthrough=*/true);
            if (st != FTQ_OK) return st;
            if (ftq_format_is_passthrough(&lay.fmt)) return FTQ_ERROR_CLASS_MISMATCH;
            if (expected_cls && expected_cls->rows != 0u) {
                if (lay.fmt.rows != expected_cls->rows || lay.fmt.cols != expected_cls->cols ||
                    lay.fmt.flags != expected_cls->flags || lay.fmt.rate_q3 != expected_cls->rate_q3 ||
                    lay.fmt.lut_kind != expected_cls->lut_kind || lay.fmt.scale_kind != expected_cls->scale_kind ||
                    lay.fmt.lut_id != expected_cls->lut_id || lay.fmt.lut_version != expected_cls->lut_version) {
                    return FTQ_ERROR_UNSUPPORTED;
                }
            }

            uint64_t rel_off = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
                rel_off = uint64_t(e) * blob_stride_bytes;
            } else {
                rel_off = running_off;
                if (lay.blob_bytes > UINT64_MAX - running_off) return FTQ_ERROR_BAD_SHAPE;
                running_off += lay.blob_bytes;
            }
            if (rel_off > max_part_len || lay.blob_bytes > max_part_len - rel_off) {
                return FTQ_ERROR_BUFFER_TOO_SMALL;
            }
            const size_t blob_off = size_t(base_byte_offset + rel_off);
            if ((blob_off & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

            const uint8_t *bp = base_ptr + blob_off;
            ftq_section_spans sp{};
            sp.payload = bp + lay.payload_offset;
            sp.payload_bytes = lay.payload_bytes;
            sp.scales = bp + lay.scales_offset;
            sp.scales_bytes = lay.scales_bytes;
            if (lay.lut_bytes) { sp.lut = bp + lay.lut_offset; sp.lut_bytes = lay.lut_bytes; }
            if (lay.signs_in_bytes) { sp.signs_in = bp + lay.signs_in_offset; sp.signs_in_bytes = lay.signs_in_bytes; }
            if (lay.signs_out_bytes) { sp.signs_out = bp + lay.signs_out_offset; sp.signs_out_bytes = lay.signs_out_bytes; }
            if (lay.row_meta_bytes) { sp.row_meta = bp + lay.row_meta_offset; sp.row_meta_bytes = lay.row_meta_bytes; }
            ftq_tensor tv{};
            st = ftq_tensor_from_sections(&lay.fmt, &sp, &tv);
            if (st != FTQ_OK) return st;
            if ((tv.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;

            if (e == 0u) {
                tbl->rows = tv.fmt.rows;
                tbl->cols = tv.fmt.cols;
            } else if (tv.fmt.rows != tbl->rows || tv.fmt.cols != tbl->cols) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            const uint32_t pr = ftq_internal::padded_rows_for(tv.fmt);
            const uint32_t pc = ftq_internal::padded_cols_for(tv.fmt);
            if (pr < tv.fmt.rows || pc < tv.fmt.cols) return FTQ_ERROR_BAD_SHAPE;
            tbl->pr_max = std::max(tbl->pr_max, pr);
            tbl->pc_max = std::max(tbl->pc_max, pc);
            if (tv.fmt.flags & FTQ_FLAG_ROT_IN_128) tbl->has_rot_in = true;
            if (tv.fmt.flags & FTQ_FLAG_ROT_OUT_128) tbl->has_rot_out = true;
            if (lay.signs_in_bytes == 0ull || (tv.fmt.flags & FTQ_FLAG_ROT_IN_128) == 0u) {
                shared_rot_in = false;
            } else if (e == 0u) {
                shared_sin_off = uint64_t(blob_off + size_t(lay.signs_in_offset));
                shared_sin_bytes = lay.signs_in_bytes;
            } else if (shared_rot_in) {
                if (lay.signs_in_bytes != shared_sin_bytes ||
                    std::memcmp(bp + lay.signs_in_offset, base_ptr + shared_sin_off, size_t(shared_sin_bytes)) != 0) {
                    shared_rot_in = false;
                }
            }
            if (lay.signs_out_bytes == 0ull || (tv.fmt.flags & FTQ_FLAG_ROT_OUT_128) == 0u) {
                shared_rot_out = false;
            } else if (e == 0u) {
                shared_sout_off = uint64_t(blob_off + size_t(lay.signs_out_offset));
                shared_sout_bytes = lay.signs_out_bytes;
            } else if (shared_rot_out) {
                if (lay.signs_out_bytes != shared_sout_bytes ||
                    std::memcmp(bp + lay.signs_out_offset, base_ptr + shared_sout_off, size_t(shared_sout_bytes)) != 0) {
                    shared_rot_out = false;
                }
            }

            const size_t scales_off_elems = h_scales.size();
            h_scales.resize(scales_off_elems + size_t(pr));
            for (uint32_t r = 0u; r < pr; ++r) {
                float sv = ftq_internal::load_row_scale(&tv, r);
                if (!std::isfinite(sv) || sv < 0.0f) return FTQ_ERROR_CORRUPT;
                h_scales[scales_off_elems + r] = sv;
            }

            const bool var = (tv.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
            const size_t row_rates_off_elems = h_rates.size();
            const uint32_t nr = pr / 16u;
            h_rates.resize(row_rates_off_elems + size_t(nr));
            ftq_rate_spec spec{};
            if (!var) ftq_rate_info(tv.fmt.rate_q3, &spec);
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
                tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut);
            bool slot_may_ovf = false;
#endif
            if (!ftq_internal::is_lut_e2m1(tv.fmt.lut_kind)) all_e2m1 = false;
            bool slot_w8a8_eligible = ftq_internal::is_lut_dyadic_i8_grid(tv.fmt.lut_kind);
            uint64_t packed_payload = 0ull;
            for (uint32_t i = 0u; i < nr; ++i) {
                ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
                float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
                if (!std::isfinite(delta) || delta < 0.0f) return FTQ_ERROR_CORRUPT;
                float eff_delta = delta > 0.0f ? delta : spec.default_delta;
                if (slot_w8a8_eligible) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                    auto cls = ftq_internal::classify_tile_row_i8_grid(
                        tv.fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
                    if (cls == ftq_internal::I8GridClass::off_grid) {
                        slot_w8a8_eligible = false;
                    } else if (cls == ftq_internal::I8GridClass::grid_may_overflow) {
                        slot_may_ovf = true;
                    }
#else
                    if (!ftq_internal::is_tile_row_i8_grid_eligible(
                            tv.fmt.lut_kind, spec.fine_bits, eff_delta)) {
                        slot_w8a8_eligible = false;
                    }
#endif
                }
                h_rates[row_rates_off_elems + i] = {packed_payload / 4ull, eff_delta, spec.nc, spec.fine_bits};
                packed_payload += uint64_t(pc / 16u) * spec.tile_bytes;
            }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            if (slot_w8a8_eligible && slot_may_ovf) {
                ovf_slots.push_back({e, lay.signs_out_bytes ? pr : lay.fmt.rows, lay.signs_in_bytes ? pc : lay.fmt.cols});
            }
#endif

            uint64_t lut_off_elems = 0ull;
            uint64_t lut_i8_off_elems = 0ull;
            ftq_internal::PairLutF32 lut{};
            ftq_internal::resolve_lut_f32(&tv, lut);
            if (!check_fp16_mma_safe(lut, &h_rates[row_rates_off_elems], nr)) {
                all_fp16_mma_safe = false;
            }
            const bool custom_lut = (tv.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
            if (custom_lut) has_custom_lut = true;
            const void *slot_raw_lut = custom_lut
                ? tv.lut
                : ftq_builtin_lut_resolve(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version);
            const size_t slot_raw_bytes = ftq_lut_byte_size(tv.fmt.lut_kind);
            if (!slot_raw_lut || slot_raw_bytes == 0u) return FTQ_ERROR_UNSUPPORTED;

            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
            uint32_t lut_h2_entries = 0u;
            ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, custom_lut ? tv.lut : nullptr, lut_h2,
                                                &lut_h2_entries, tv.fmt.lut_id, tv.fmt.lut_version);
            if (!custom_lut) {
                bool seen_bk = false;
                for (const BuiltinLutKey &bk : builtin_luts) {
                    if (bk.kind == tv.fmt.lut_kind && bk.id == tv.fmt.lut_id && bk.version == tv.fmt.lut_version) {
                        seen_bk = true;
                        break;
                    }
                }
                if (!seen_bk) {
                    builtin_luts.push_back({tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, 0ull, 0ull});
                }
            }
            bool found_unique = false;
            for (const UniqueLutKey &uk : unique_luts) {
                if (uk.kind == tv.fmt.lut_kind && uk.raw_bytes == slot_raw_bytes &&
                    (uk.raw_ptr == slot_raw_lut || std::memcmp(uk.raw_ptr, slot_raw_lut, slot_raw_bytes) == 0)) {
                    lut_off_elems = uk.off_elems;
                    lut_i8_off_elems = uk.i8_off_elems;
                    found_unique = true;
                    break;
                }
            }
            if (!found_unique) {
                lut_off_elems = uint64_t(h_luts.size() / 2u);
                if (ftq_internal::is_lut_dyadic_i8_grid(tv.fmt.lut_kind)) {
                    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
                    uint32_t lut_i8_entries = 0u;
                    if (!resolve_lut_i8_u16(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version,
                                            custom_lut ? tv.lut : nullptr, lut_i8, &lut_i8_entries)) {
                        return FTQ_ERROR_UNSUPPORTED;
                    }
                    lut_i8_off_elems = uint64_t(h_luts_i8.size());
                    h_luts_i8.insert(h_luts_i8.end(), lut_i8, lut_i8 + lut_i8_entries);
                }
                unique_luts.push_back({tv.fmt.lut_kind, slot_raw_lut, slot_raw_bytes, lut_off_elems, lut_i8_off_elems});
                const size_t old_sz = h_luts.size();
                h_luts.resize(old_sz + size_t(lut.entries) * 2u);
                for (uint32_t i = 0u; i < lut.entries; ++i) {
                    h_luts[old_sz + 2u * i] = lut.a[i];
                    h_luts[old_sz + 2u * i + 1u] = lut.b[i];
                }
                const size_t old_h2 = h_luts_h2.size();
                h_luts_h2.resize(old_h2 + size_t(lut_h2_entries));
                for (uint32_t i = 0u; i < lut_h2_entries; ++i) {
                    h_luts_h2[old_h2 + i] = lut_h2[i];
                }
                if (ftq_internal::is_lut_e2m1(tv.fmt.lut_kind)) {
                    const auto *e2m1_src = static_cast<const uint8_t *>(slot_raw_lut);
                    h_luts_e2m1.insert(h_luts_e2m1.end(), e2m1_src, e2m1_src + slot_raw_bytes);
                }
            }
            all_w8a8_eligible = all_w8a8_eligible && slot_w8a8_eligible;

            if (var) {
                uniform_rate = false;
            } else if (e == 0u) {
                u_nc = spec.nc;
                u_fb = spec.fine_bits;
                u_lut_entries = lut.entries;
            } else if (spec.nc != u_nc || spec.fine_bits != u_fb || lut.entries != u_lut_entries) {
                uniform_rate = false;
            }

            MetalMoeSlot sl{};
            sl.payload_off_words = uint64_t(blob_off + size_t(lay.payload_offset)) / 4ull;
            sl.scales_off_elems = uint64_t(scales_off_elems);
            sl.row_rates_off_elems = uint64_t(row_rates_off_elems);
            sl.lut_off_elems = lut_off_elems;
            sl.lut_half2_off_elems = lut_off_elems;
            sl.lut_i8_off_elems = lut_i8_off_elems;
            sl.signs_in_off_bytes = lay.signs_in_bytes ? uint64_t(blob_off + size_t(lay.signs_in_offset)) : 0ull;
            sl.signs_out_off_bytes = lay.signs_out_bytes ? uint64_t(blob_off + size_t(lay.signs_out_offset)) : 0ull;
            sl.pr = pr;
            sl.pc = pc;
            sl.flags = tv.fmt.flags & FTQ_FLAG_ROT_BOTH_128;
            sl.lut_shift = (lut.entries == 1024u) ? 21u : 22u;
            sl.lut_mask = lut.entries - 1u;
            sl.nc = var ? 0u : spec.nc;
            sl.fine_bits = var ? 0u : spec.fine_bits;
            sl.is_var = var ? 1u : 0u;
            sl.valid = 1u;
            h_slots[e] = sl;
        }

        tbl->uniform_rate = uniform_rate;
        tbl->all_e2m1 = all_e2m1;
        tbl->n_unique_luts = uint32_t(unique_luts.size());
        tbl->single_unique_lut = (unique_luts.size() == 1u);
        tbl->e2m1_clut_override = metal_env_e2m1_clut_override();
        tbl->use_fp4_tensor = all_e2m1 && metal_use_fp4_tensor();
        tbl->lut_hash = tbl->single_unique_lut
                            ? metal_hash_bytes_fnv1a(h_luts_h2.data(), h_luts_h2.size() * sizeof(uint32_t))
                            : 0ull;
        if (!has_custom_lut && builtin_luts.size() == 1u) {
            tbl->single_builtin_lut = true;
            tbl->builtin_lut_kind = builtin_luts[0].kind;
            tbl->builtin_lut_id = builtin_luts[0].id;
            tbl->builtin_lut_version = builtin_luts[0].version;
        }
        tbl->all_fp16_mma_safe = all_fp16_mma_safe;
        tbl->shared_rot_in = shared_rot_in;
        tbl->shared_rot_out = shared_rot_out;
        tbl->shared_signs_in_off = shared_rot_in ? shared_sin_off : 0ull;
        tbl->shared_signs_out_off = shared_rot_out ? shared_sout_off : 0ull;
        if (all_e2m1) {
            tbl->lut_e2m1_pool = allocate(c, h_luts_e2m1.size(), h_luts_e2m1.data());
            if (!tbl->lut_e2m1_pool) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        if (uniform_rate) {
            tbl->u_nc = u_nc;
            tbl->u_fb = u_fb;
            tbl->u_lut_entries = u_lut_entries;
            const size_t h2_bytes = h_luts_h2.size() * sizeof(uint32_t);
            const size_t e2m1_bytes = h_luts_e2m1.size();
            const bool clut_rate_ok = (u_nc < 32u || u_fb <= 4u);
            /* Smart LutMode: single-expert/TG MoE GEMV (slots) always runs faster or equal with 4 KB half2
             * (constant for <= 16 unique LUTs, 1-expert 4 KB TG preload for > 16 unique LUTs, 0 SWAR ops),
             * while multi-expert/TG weighted_reduce in ftq_metal_epilogue.mm switches to 1 KB Packed E2M1 constant SWAR
             * for 17..64 unique custom LUTs where half2 (68..256 KB) spills 64 KB and TG preload cannot cover top_k LUTs! */
            const bool gemv_is_e2m1 =
                all_e2m1 && (tbl->lut_e2m1_pool != nil) && (e2m1_bytes <= 65536u) && clut_rate_ok &&
                (tbl->e2m1_clut_override == 1);
            const bool grouped_is_e2m1 = all_e2m1 && (tbl->lut_e2m1_pool != nil) && (tbl->e2m1_clut_override == 1);
            const bool use_clut = gemv_is_e2m1 || (c->isApple10 && clut_rate_ok && h2_bytes <= 65536u);
            tbl->bind_e2m1_gemv = gemv_is_e2m1;
            tbl->bind_e2m1_grouped = grouped_is_e2m1;
            Pipeline gemv_u = nil, gemv_u_norot = nil, gemv_u_norot_r4_s4 = nil, gemv_u_norot_r4_s8 = nil,
                     mma_u = nil, tensor_u = nil, fp4_tensor_u = nil, w8a8_tensor_u = nil;
            ftq_status sp_st = specialize_moe(c, u_nc, u_fb, u_lut_entries, use_clut, gemv_is_e2m1, grouped_is_e2m1,
                                              tbl->use_fp4_tensor,
                                              &gemv_u, &gemv_u_norot, &gemv_u_norot_r4_s4, &gemv_u_norot_r4_s8,
                                              &mma_u, &tensor_u, &fp4_tensor_u, &w8a8_tensor_u);
            if (sp_st != FTQ_OK) return sp_st;
            tbl->moe_gemv_uniform = gemv_u;
            tbl->moe_gemv_uniform_norot = gemv_u_norot;
            tbl->moe_gemv_uniform_norot_r4_s4 = gemv_u_norot_r4_s4;
            tbl->moe_gemv_uniform_norot_r4_s8 = gemv_u_norot_r4_s8;
            tbl->moe_grouped_mma_uniform = mma_u;
            tbl->moe_grouped_tensor_uniform = tensor_u;
            tbl->moe_grouped_fp4_tensor_uniform = fp4_tensor_u;
            tbl->moe_grouped_w8a8_tensor_uniform = w8a8_tensor_u;
        }

        tbl->slots_buf = allocate(c, h_slots.size() * sizeof(MetalMoeSlot), h_slots.data());
        std::vector<uint8_t> h_valid(n_slots, 1u);
        tbl->slot_valid_buf = allocate(c, h_valid.size(), h_valid.data());
        tbl->row_rates_pool = allocate(c, h_rates.size() * sizeof(TileRowRate), h_rates.data());
        tbl->scales_pool = allocate(c, h_scales.size() * sizeof(float), h_scales.data());
        tbl->lut_pool = allocate(c, h_luts.size() * sizeof(float), h_luts.data());
        tbl->lut_half2_pool = allocate(c, h_luts_h2.size() * sizeof(uint32_t), h_luts_h2.data());
        if (!h_luts_i8.empty()) {
            tbl->lut_i8_pool = allocate(c, h_luts_i8.size() * sizeof(uint16_t), h_luts_i8.data());
            if (!tbl->lut_i8_pool) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        tbl->all_w8a8_eligible = all_w8a8_eligible && (tbl->lut_i8_pool != nil);
        if (!tbl->slots_buf || !tbl->slot_valid_buf || !tbl->row_rates_pool || !tbl->scales_pool ||
            !tbl->lut_pool || !tbl->lut_half2_pool) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        if (tbl->all_w8a8_eligible && !ovf_slots.empty()) {
            Buffer ovf_buf = allocate(c, ovf_slots.size() * sizeof(uint32_t));
            if (!ovf_buf) return FTQ_ERROR_OUT_OF_MEMORY;
            std::memset(ovf_buf.contents, 0, ovf_slots.size() * sizeof(uint32_t));
            Command cmd = [c->queue commandBuffer];
            Encoder enc = [cmd computeCommandEncoder];
            if (!cmd || !enc) return FTQ_ERROR_BACKEND;
            [enc setComputePipelineState:c->checkI8ActualOverflow];
            bool any_dispatched = false;
            for (size_t k = 0u; k < ovf_slots.size(); ++k) {
                const OvfProbeSlot &ps = ovf_slots[k];
                const MetalMoeSlot &sl = h_slots[ps.slot];
                const uint32_t ovf_tr = (ps.ovf_rows + 15u) / 16u;
                if (ovf_tr == 0u || ps.ovf_cols == 0u) continue;
                const uint32_t cfg[4] = {ps.ovf_rows, ps.ovf_cols, sl.lut_shift, sl.lut_mask};
                [enc setBuffer:tbl->blob_buf offset:size_t(sl.payload_off_words) * 4u atIndex:0];
                [enc setBuffer:tbl->row_rates_pool offset:size_t(sl.row_rates_off_elems) * sizeof(TileRowRate) atIndex:1];
                [enc setBuffer:tbl->lut_i8_pool offset:size_t(sl.lut_i8_off_elems) * sizeof(uint16_t) atIndex:2];
                [enc setBuffer:ovf_buf offset:k * sizeof(uint32_t) atIndex:3];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ovf_tr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                any_dispatched = true;
            }
            [enc endEncoding];
            if (any_dispatched) {
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
                const auto *flags = static_cast<const uint32_t *>(ovf_buf.contents);
                for (size_t k = 0u; k < ovf_slots.size(); ++k) {
                    if (flags[k] != 0u) {
                        tbl->all_w8a8_eligible = false;
                        break;
                    }
                }
            }
        }
#endif

        *out_table = std::move(tbl);
        return FTQ_OK;
    }
}

static ftq_status build_dynamic_pt_moe_part(
    ftq_metal_ctx *c, const ftq_moe_class_desc *weight_class,
    uint32_t max_slots, bool opt_pt_w8a8, void *mtl_buf,
    std::unique_ptr<ftq_metal_moe_part> *out_table) {
    ftq_status st = ftq_pt_class_validate(weight_class->rows, weight_class->cols, weight_class->flags,
                                          weight_class->rate_q3, weight_class->lut_kind, weight_class->scale_kind,
                                          weight_class->lut_id, weight_class->lut_version);
    if (st != FTQ_OK) return st;
    if (weight_class->cols > kMaxMetalPtCols) return FTQ_ERROR_BAD_SHAPE;

    const uint8_t pt_kind = weight_class->lut_kind;
    uint32_t sidecar_bytes_per_slot = 0u;
    if (opt_pt_w8a8) {
        if (!c->hasTensor || !c->isApple10) return FTQ_ERROR_UNSUPPORTED;
        /* Dynamic FTQ_MOE_TABLE_OPT_PT_W8A8 supports exact MXFP4 only; NVFP4 stays FP16/F32 on dynamic tables
         * so outlier dynamic experts are never unexpectedly quarantined by the Policy C adaptive weight gate. */
        if (pt_kind != FTQ_PT_E2M1_MXFP4) return FTQ_ERROR_UNSUPPORTED;
        if (!metal_pt_sidecar_bytes_per_slot(weight_class->rows, weight_class->cols, pt_kind, &sidecar_bytes_per_slot)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    size_t total_slots_bytes = 0u, total_sidecar_bytes = 0u, total_rscales_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(max_slots), sizeof(MetalMoePtSlot), &total_slots_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (opt_pt_w8a8) {
        size_t r_elems = 0u;
        if (!ftq_internal::safe_mul_size(size_t(max_slots), size_t(sidecar_bytes_per_slot), &total_sidecar_bytes) ||
            !ftq_internal::safe_mul_size(size_t(max_slots), size_t(weight_class->rows), &r_elems) ||
            !ftq_internal::safe_mul_size(r_elems, sizeof(float), &total_rscales_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (buf.storageMode != MTLStorageModeShared || !buf.contents) return FTQ_ERROR_UNSUPPORTED;

        std::unique_ptr<ftq_metal_moe_part> tbl(new (std::nothrow) ftq_metal_moe_part{});
        if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
        tbl->owner = c;
        tbl->max_slots = max_slots;
        tbl->rows = weight_class->rows;
        tbl->cols = weight_class->cols;
        tbl->pr_max = weight_class->rows;
        tbl->pc_max = weight_class->cols;
        tbl->is_dynamic = true;
        tbl->is_pt = true;
        tbl->opt_pt_w8a8 = opt_pt_w8a8;
        tbl->pt_kind = pt_kind;
        tbl->pt_scale_kind = weight_class->scale_kind;
        tbl->pt_block_rows = weight_class->lut_id;
        tbl->pt_block_cols = weight_class->lut_version;
        tbl->pt_sidecar_bytes_per_slot = sidecar_bytes_per_slot;
        tbl->weight_class = *weight_class;
        tbl->weight_class.struct_size = (uint32_t)sizeof(ftq_moe_class_desc);
        tbl->blob_buf = buf;
        tbl->pt_slot_fp16_safe.assign(max_slots, 1u);
        tbl->pt_slot_valid_host.assign(max_slots, 0u);
        tbl->all_fp16_mma_safe.store(true, std::memory_order_release);
        tbl->pt_all_exact_i8 = opt_pt_w8a8 && (pt_kind == FTQ_PT_E2M1_MXFP4);
        tbl->pt_all_approx_w8a8 = false;
        tbl->all_w8a8_eligible = tbl->pt_all_exact_i8;

        tbl->slots_buf = allocate(c, total_slots_bytes);
        tbl->slot_valid_buf = allocate(c, max_slots);
        if (!tbl->slots_buf || !tbl->slots_buf.contents || !tbl->slot_valid_buf || !tbl->slot_valid_buf.contents) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        std::memset(tbl->slot_valid_buf.contents, 0, max_slots);

        ftq_format dummy_fmt{};
        dummy_fmt.rows = tbl->rows;
        dummy_fmt.cols = tbl->cols;
        dummy_fmt.flags = FTQ_FLAG_PASSTHROUGH;
        dummy_fmt.rate_q3 = weight_class->rate_q3;
        dummy_fmt.lut_kind = pt_kind;
        dummy_fmt.scale_kind = tbl->pt_scale_kind;
        dummy_fmt.lut_id = tbl->pt_block_rows;
        dummy_fmt.lut_version = tbl->pt_block_cols;
        const uint32_t sr = metal_pt_scale_rows(dummy_fmt);
        const uint32_t sc = metal_pt_scale_cols(dummy_fmt);

        auto *slots_dst = static_cast<MetalMoePtSlot *>(tbl->slots_buf.contents);
        for (uint32_t s = 0u; s < max_slots; ++s) {
            MetalMoePtSlot &sl = slots_dst[s];
            sl = MetalMoePtSlot{};
            sl.sidecar_off_bytes = uint64_t(s) * uint64_t(sidecar_bytes_per_slot);
            sl.sidecar_row_scales_off_elems = uint64_t(s) * uint64_t(tbl->rows);
            sl.rows = tbl->rows;
            sl.cols = tbl->cols;
            sl.scale_rows = sr;
            sl.scale_cols = sc;
            sl.pt_kind = pt_kind;
            sl.scale_kind = tbl->pt_scale_kind;
            sl.block_rows = tbl->pt_block_rows;
            sl.block_cols = tbl->pt_block_cols;
            sl.valid = 0u;
            sl.w8a8_eligible = 0u;
            sl.pad0 = 0u;
        }

        if (opt_pt_w8a8) {
            tbl->pt_sidecar_pool = allocate(c, total_sidecar_bytes);
            tbl->pt_sidecar_row_scales_pool = allocate(c, total_rscales_bytes);
            if (!tbl->pt_sidecar_pool || !tbl->pt_sidecar_pool.contents ||
                !tbl->pt_sidecar_row_scales_pool || !tbl->pt_sidecar_row_scales_pool.contents) {
                return FTQ_ERROR_OUT_OF_MEMORY;
            }
            std::memset(tbl->pt_sidecar_pool.contents, 0, total_sidecar_bytes);
            std::memset(tbl->pt_sidecar_row_scales_pool.contents, 0, total_rscales_bytes);
        }

        if (ftq_status status = ensure_pt_pipelines(c); status != FTQ_OK) return status;
        *out_table = std::move(tbl);
        return FTQ_OK;
    }
}

static ftq_status build_dynamic_moe_part(
    ftq_metal_ctx *c, const ftq_moe_class_desc *weight_class,
    uint32_t max_slots, bool opt_pt_w8a8, void *mtl_buf, std::unique_ptr<ftq_metal_moe_part> *out_table) {
    if (!out_table) return FTQ_ERROR_INVALID_ARG;
    *out_table = nullptr;
    if (!c || !weight_class || max_slots == 0u || !mtl_buf) return FTQ_ERROR_INVALID_ARG;
    if (weight_class->struct_size != sizeof(ftq_moe_class_desc)) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (weight_class->reserved[0] != 0u || weight_class->reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (weight_class->rows == 0u || weight_class->cols == 0u) return FTQ_ERROR_BAD_SHAPE;
    if ((weight_class->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return build_dynamic_pt_moe_part(c, weight_class, max_slots, opt_pt_w8a8, mtl_buf, out_table);
    }
    if (weight_class->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (weight_class->scale_kind != FTQ_SCALE_FP16 && weight_class->scale_kind != FTQ_SCALE_FP32) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const void *raw_lut = ftq_builtin_lut_resolve(weight_class->lut_kind, weight_class->lut_id, weight_class->lut_version);
    if (!raw_lut) return FTQ_ERROR_UNSUPPORTED;
    ftq_rate_spec spec{};
    ftq_status st = ftq_rate_info(weight_class->rate_q3, &spec);
    if (st != FTQ_OK) return st;

    ftq_format fmt{};
    ftq_format_init(&fmt, weight_class->rows, weight_class->cols, weight_class->rate_q3);
    fmt.flags = 0u;
    fmt.lut_kind = weight_class->lut_kind;
    fmt.scale_kind = weight_class->scale_kind;
    fmt.lut_id = weight_class->lut_id;
    fmt.lut_version = weight_class->lut_version;
    const uint32_t pr = ftq_internal::padded_rows_for(fmt);
    const uint32_t pc = ftq_internal::padded_cols_for(fmt);
    if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t nr = pr / 16u;

    size_t total_scales_elems = 0u, total_rates_elems = 0u, total_slots_elems = 0u;
    if (!ftq_internal::safe_mul_size(size_t(max_slots), size_t(pr), &total_scales_elems) ||
        !ftq_internal::safe_mul_size(size_t(max_slots), size_t(nr), &total_rates_elems) ||
        !ftq_internal::safe_mul_size(size_t(max_slots), sizeof(MetalMoeSlot), &total_slots_elems)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (buf.storageMode != MTLStorageModeShared || !buf.contents) return FTQ_ERROR_UNSUPPORTED;

        std::unique_ptr<ftq_metal_moe_part> tbl(new (std::nothrow) ftq_metal_moe_part{});
        if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
        tbl->owner = c;
        tbl->max_slots = max_slots;
        tbl->rows = weight_class->rows;
        tbl->cols = weight_class->cols;
        tbl->pr_max = pr;
        tbl->pc_max = pc;
        tbl->has_rot_in = false;
        tbl->has_rot_out = false;
        tbl->shared_rot_in = false;
        tbl->shared_rot_out = false;
        tbl->uniform_rate = true;
        tbl->single_builtin_lut = true;
        tbl->single_unique_lut = true;
        tbl->n_unique_luts = 1u;
        tbl->all_e2m1 = ftq_internal::is_lut_e2m1(weight_class->lut_kind);
        tbl->e2m1_clut_override = metal_env_e2m1_clut_override();
        tbl->use_fp4_tensor = tbl->all_e2m1 && metal_use_fp4_tensor();
        tbl->is_dynamic = true;
        tbl->builtin_lut_kind = weight_class->lut_kind;
        tbl->builtin_lut_id = weight_class->lut_id;
        tbl->builtin_lut_version = weight_class->lut_version;
        tbl->u_nc = spec.nc;
        tbl->u_fb = spec.fine_bits;
        tbl->n_row_rates_per_slot = nr;
        tbl->weight_class = *weight_class;
        tbl->weight_class.struct_size = (uint32_t)sizeof(ftq_moe_class_desc);
        tbl->blob_buf = buf;

        ftq_internal::PairLutF32 lut{};
        ftq_internal::resolve_lut_f32_from_raw(weight_class->lut_kind, raw_lut, lut,
                                               weight_class->lut_id, weight_class->lut_version);
        tbl->u_lut_entries = lut.entries;

        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        uint32_t lut_h2_entries = 0u;
        ftq_internal::resolve_lut_half2_u32(weight_class->lut_kind, raw_lut, lut_h2, &lut_h2_entries,
                                            weight_class->lut_id, weight_class->lut_version);
        tbl->lut_hash = metal_hash_bytes_fnv1a(lut_h2, size_t(lut_h2_entries) * sizeof(uint32_t));

        size_t total_rates_bytes = 0u, total_scales_bytes = 0u;
        if (!ftq_internal::safe_mul_size(total_rates_elems, sizeof(TileRowRate), &total_rates_bytes) ||
            !ftq_internal::safe_mul_size(total_scales_elems, sizeof(float), &total_scales_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }

        const uint32_t lut_shift = (lut.entries == 1024u) ? 21u : 22u;
        const uint32_t lut_mask = lut.entries - 1u;

        tbl->slots_buf = allocate(c, total_slots_elems);
        tbl->slot_valid_buf = allocate(c, max_slots);
        tbl->row_rates_pool = allocate(c, total_rates_bytes);
        tbl->scales_pool = allocate(c, total_scales_bytes);
        tbl->lut_pool = allocate(c, size_t(lut.entries) * 2u * sizeof(float), lut.ab);
        tbl->lut_half2_pool = allocate(c, size_t(lut_h2_entries) * sizeof(uint32_t), lut_h2);
        if (tbl->all_e2m1) {
            tbl->lut_e2m1_pool = allocate(c, FTQ_LUT_FIB1024, raw_lut);
            if (!tbl->lut_e2m1_pool) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        if (!tbl->slots_buf || !tbl->slots_buf.contents ||
            !tbl->slot_valid_buf || !tbl->slot_valid_buf.contents ||
            !tbl->row_rates_pool || !tbl->row_rates_pool.contents ||
            !tbl->scales_pool || !tbl->scales_pool.contents ||
            !tbl->lut_pool || !tbl->lut_half2_pool) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        std::memset(tbl->slot_valid_buf.contents, 0, max_slots);
        std::memset(tbl->scales_pool.contents, 0, total_scales_bytes);

        auto *rates_dst = static_cast<TileRowRate *>(tbl->row_rates_pool.contents);
        uint64_t packed_payload = 0ull;
        for (uint32_t i = 0u; i < nr; ++i) {
            rates_dst[i] = {packed_payload / 4ull, spec.default_delta, spec.nc, spec.fine_bits};
            packed_payload += uint64_t(pc / 16u) * spec.tile_bytes;
        }
        for (uint32_t s = 1u; s < max_slots; ++s) {
            std::memcpy(rates_dst + size_t(s) * nr, rates_dst, size_t(nr) * sizeof(TileRowRate));
        }

        tbl->all_fp16_mma_safe = check_fp16_mma_safe(lut, rates_dst, nr);
        tbl->all_w8a8_eligible = (spec.fine_bits == 0u) && ftq_internal::is_lut_dyadic_i8_grid(weight_class->lut_kind);

        auto *slots_dst = static_cast<MetalMoeSlot *>(tbl->slots_buf.contents);
        for (uint32_t s = 0u; s < max_slots; ++s) {
            MetalMoeSlot &sl = slots_dst[s];
            sl = MetalMoeSlot{};
            sl.scales_off_elems = uint64_t(s) * uint64_t(pr);
            sl.row_rates_off_elems = uint64_t(s) * uint64_t(nr);
            sl.pr = pr;
            sl.pc = pc;
            sl.lut_shift = lut_shift;
            sl.lut_mask = lut_mask;
            sl.nc = spec.nc;
            sl.fine_bits = spec.fine_bits;
        }

        const size_t h2_bytes = size_t(lut_h2_entries) * sizeof(uint32_t);
        const bool clut_rate_ok = (spec.nc < 32u || spec.fine_bits <= 4u);
        const bool gemv_is_e2m1 =
            tbl->all_e2m1 && (tbl->lut_e2m1_pool != nil) && clut_rate_ok && (tbl->e2m1_clut_override == 1);
        const bool grouped_is_e2m1 = tbl->all_e2m1 && (tbl->lut_e2m1_pool != nil) && (tbl->e2m1_clut_override == 1);
        const bool use_clut = gemv_is_e2m1 || (c->isApple10 && clut_rate_ok && h2_bytes <= 65536u);
        tbl->bind_e2m1_gemv = gemv_is_e2m1;
        tbl->bind_e2m1_grouped = grouped_is_e2m1;
        Pipeline gemv_u = nil, gemv_u_norot = nil, gemv_u_norot_r4_s4 = nil, gemv_u_norot_r4_s8 = nil,
                 mma_u = nil, tensor_u = nil, fp4_tensor_u = nil, w8a8_tensor_u = nil;
        st = specialize_moe(c, spec.nc, spec.fine_bits, lut.entries, use_clut, gemv_is_e2m1, grouped_is_e2m1,
                            tbl->use_fp4_tensor,
                            &gemv_u, &gemv_u_norot, &gemv_u_norot_r4_s4, &gemv_u_norot_r4_s8, &mma_u,
                            &tensor_u, &fp4_tensor_u, &w8a8_tensor_u);
        if (st != FTQ_OK) return st;
        tbl->moe_gemv_uniform = gemv_u;
        tbl->moe_gemv_uniform_norot = gemv_u_norot;
        tbl->moe_gemv_uniform_norot_r4_s4 = gemv_u_norot_r4_s4;
        tbl->moe_gemv_uniform_norot_r4_s8 = gemv_u_norot_r4_s8;
        tbl->moe_grouped_mma_uniform = mma_u;
        tbl->moe_grouped_tensor_uniform = tensor_u;
        tbl->moe_grouped_fp4_tensor_uniform = fp4_tensor_u;
        tbl->moe_grouped_w8a8_tensor_uniform = w8a8_tensor_u;

        if (ftq_internal::is_lut_dyadic_i8_grid(weight_class->lut_kind)) {
            uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
            uint32_t lut_i8_entries = 0u;
            if (!resolve_lut_i8_u16(weight_class->lut_kind, weight_class->lut_id, weight_class->lut_version,
                                    raw_lut, lut_i8, &lut_i8_entries)) {
                return FTQ_ERROR_UNSUPPORTED;
            }
            tbl->lut_i8_pool = allocate(c, size_t(lut_i8_entries) * sizeof(uint16_t), lut_i8);
            if (!tbl->lut_i8_pool) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        tbl->all_w8a8_eligible = tbl->all_w8a8_eligible && (tbl->lut_i8_pool != nil);

        *out_table = std::move(tbl);
        return FTQ_OK;
    }
}

namespace {

struct ValidatedPartSlot {
    ftq_blob_layout lay{};
    size_t byte_offset = 0u;
    float resolved_delta = 0.0f;
    std::vector<float> scales;
    bool pt_fp16_safe = true;
    bool pt_w8a8_ready = false;
    std::vector<uint8_t> pt_sidecar;
    std::vector<float> pt_sidecar_rscales;
};

static void recompute_pt_dynamic_fp16_safe_locked(ftq_metal_moe_part *part) {
    if (!part || !part->is_pt || !part->is_dynamic) return;
    bool safe = true;
    for (uint32_t s = 0u; s < part->max_slots; ++s) {
        if (part->pt_slot_valid_host[s] && !part->pt_slot_fp16_safe[s]) {
            safe = false;
            break;
        }
    }
    part->all_fp16_mma_safe.store(safe, std::memory_order_release);
}

static void invalidate_part_slot(ftq_metal_moe_part *part, uint32_t slot) {
    if (!part || slot >= part->max_slots) return;
    if (part->slot_valid_buf && part->slot_valid_buf.contents) {
        static_cast<uint8_t *>(part->slot_valid_buf.contents)[slot] = 0u;
    }
    if (part->is_pt) {
        auto *slots = static_cast<MetalMoePtSlot *>(part->slots_buf.contents);
        if (slots) slots[slot].valid = 0u;
        std::lock_guard<std::mutex> g(part->pt_fp16_mu);
        if (slot < part->pt_slot_valid_host.size()) part->pt_slot_valid_host[slot] = 0u;
        if (slot < part->pt_slot_fp16_safe.size()) part->pt_slot_fp16_safe[slot] = 1u;
        recompute_pt_dynamic_fp16_safe_locked(part);
    } else {
        auto *slots = static_cast<MetalMoeSlot *>(part->slots_buf.contents);
        if (slots) slots[slot].valid = 0u;
    }
}

ftq_status validate_dynamic_part_slot(
    ftq_metal_moe_part *part, uint32_t slot,
    const ftq_buf &chunk, const ftq_slot_part_span &span,
    ValidatedPartSlot *out_val) {
    if (!part || !part->is_dynamic || slot >= part->max_slots) return FTQ_ERROR_INVALID_ARG;
    const size_t base_off = size_t(chunk.offset);
    if (span.byte_offset > uint64_t(SIZE_MAX) - base_off) return FTQ_ERROR_BAD_SHAPE;
    const size_t byte_offset = base_off + size_t(span.byte_offset);
    if ((byte_offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    const size_t chunk_end = (chunk.size != 0u && chunk.size <= uint64_t(part->blob_buf.length - base_off))
                                 ? (base_off + size_t(chunk.size))
                                 : part->blob_buf.length;
    if (byte_offset > chunk_end) return FTQ_ERROR_BUFFER_TOO_SMALL;
    const uint64_t avail = uint64_t(chunk_end - byte_offset);
    const uint64_t bound = (span.max_blob_bytes == 0ull) ? avail : std::min<uint64_t>(avail, span.max_blob_bytes);

    const auto *base_ptr = static_cast<const uint8_t *>(part->blob_buf.contents);
    if (!base_ptr) return FTQ_ERROR_BACKEND;
    const uint8_t *hdr_ptr = span.hdr64;
    if (!hdr_ptr) {
        if (bound < 64ull) return FTQ_ERROR_BUFFER_TOO_SMALL;
        hdr_ptr = base_ptr + byte_offset;
    }

    ftq_blob_layout lay{};
    ftq_status st = ftq_internal::parse_blob_header_bounded(hdr_ptr, bound, &lay, /*allow_passthrough=*/true);
    if (st != FTQ_OK) return st;

    const ftq_moe_class_desc &wc = part->weight_class;
    if (part->is_pt) {
        if (!ftq_format_is_passthrough(&lay.fmt) || !pt_format_matches_class(lay.fmt, wc)) {
            return FTQ_ERROR_CLASS_MISMATCH;
        }
        const uint8_t *bp = base_ptr + byte_offset;
        const uint8_t *payload_ptr = bp + size_t(lay.payload_offset);
        const uint8_t *scales_ptr = bp + size_t(lay.scales_offset);
        st = metal_pt_validate_scales(lay.fmt, scales_ptr, lay.scales_bytes);
        if (st != FTQ_OK) return st;

        out_val->pt_fp16_safe = metal_pt_compute_fp16_safe(lay.fmt, scales_ptr);
        out_val->pt_w8a8_ready = false;
        if (part->opt_pt_w8a8) {
            if (part->pt_kind == FTQ_PT_E2M1_MXFP4) {
                if (!metal_pt_build_mxfp4_sidecar(lay.fmt, payload_ptr, scales_ptr,
                                                  &out_val->pt_sidecar, &out_val->pt_sidecar_rscales) ||
                    out_val->pt_sidecar.size() > size_t(part->pt_sidecar_bytes_per_slot) ||
                    out_val->pt_sidecar_rscales.size() != size_t(part->rows)) {
                    return FTQ_ERROR_UNSUPPORTED;
                }
                out_val->pt_w8a8_ready = true;
            } else {
                return FTQ_ERROR_UNSUPPORTED;
            }
        }
        out_val->lay = lay;
        out_val->byte_offset = byte_offset;
        out_val->resolved_delta = ftq_format_pt_global_scale(&lay.fmt);
        return FTQ_OK;
    }

    if (ftq_format_is_passthrough(&lay.fmt)) return FTQ_ERROR_CLASS_MISMATCH;
    if (lay.fmt.rows != wc.rows || lay.fmt.cols != wc.cols || lay.fmt.flags != wc.flags ||
        lay.fmt.rate_q3 != wc.rate_q3 || lay.fmt.lut_kind != wc.lut_kind ||
        lay.fmt.scale_kind != wc.scale_kind || lay.fmt.lut_id != wc.lut_id ||
        lay.fmt.lut_version != wc.lut_version) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    ftq_rate_spec spec{};
    ftq_rate_info(wc.rate_q3, &spec);
    const float eff_delta = (lay.fmt.fine_delta > 0.0f) ? lay.fmt.fine_delta : 0.0f;
    const float resolved_delta = (eff_delta > 0.0f) ? eff_delta : spec.default_delta;
    if (part->all_fp16_mma_safe && spec.fine_bits > 0u && resolved_delta != spec.default_delta) {
        const void *raw_lut = ftq_builtin_lut_resolve(wc.lut_kind, wc.lut_id, wc.lut_version);
        ftq_internal::PairLutF32 lut{};
        ftq_internal::resolve_lut_f32_from_raw(wc.lut_kind, raw_lut, lut);
        TileRowRate chk{0ull, resolved_delta, spec.nc, spec.fine_bits};
        if (!check_fp16_mma_safe(lut, &chk, 1u)) return FTQ_ERROR_UNSUPPORTED;
    }

    const uint32_t pr = part->pr_max;
    const uint8_t *scales_src = base_ptr + byte_offset + size_t(lay.scales_offset);
    out_val->scales.resize(pr);
    if (wc.scale_kind == FTQ_SCALE_FP32) {
        for (uint32_t r = 0u; r < pr; ++r) {
            float sv = 0.0f;
            std::memcpy(&sv, scales_src + size_t(r) * sizeof(float), sizeof(float));
            if (!std::isfinite(sv) || sv < 0.0f) return FTQ_ERROR_CORRUPT;
            out_val->scales[r] = sv;
        }
    } else {
        for (uint32_t r = 0u; r < pr; ++r) {
            uint16_t hv = 0u;
            std::memcpy(&hv, scales_src + size_t(r) * sizeof(uint16_t), sizeof(uint16_t));
            float sv = ftq_internal::fp16_to_fp32(hv);
            if (!std::isfinite(sv) || sv < 0.0f) return FTQ_ERROR_CORRUPT;
            out_val->scales[r] = sv;
        }
    }

    out_val->lay = lay;
    out_val->byte_offset = byte_offset;
    out_val->resolved_delta = resolved_delta;
    return FTQ_OK;
}

void commit_dynamic_part_slot(ftq_metal_moe_part *part, uint32_t slot, const ValidatedPartSlot &val) {
    auto *valid_dst = static_cast<uint8_t *>(part->slot_valid_buf.contents);
    if (part->is_pt) {
        auto *slots = static_cast<MetalMoePtSlot *>(part->slots_buf.contents);
        slots[slot].valid = 0u;
        if (valid_dst) valid_dst[slot] = 0u;

        if (part->opt_pt_w8a8 && val.pt_w8a8_ready) {
            auto *sc_dst = static_cast<uint8_t *>(part->pt_sidecar_pool.contents) +
                           size_t(slot) * size_t(part->pt_sidecar_bytes_per_slot);
            auto *rs_dst = static_cast<float *>(part->pt_sidecar_row_scales_pool.contents) +
                           size_t(slot) * size_t(part->rows);
            if (!val.pt_sidecar.empty()) std::memcpy(sc_dst, val.pt_sidecar.data(), val.pt_sidecar.size());
            if (!val.pt_sidecar_rscales.empty()) {
                std::memcpy(rs_dst, val.pt_sidecar_rscales.data(), val.pt_sidecar_rscales.size() * sizeof(float));
            }
        }
        slots[slot].payload_off_bytes = uint64_t(val.byte_offset + size_t(val.lay.payload_offset));
        slots[slot].scales_off_bytes = uint64_t(val.byte_offset + size_t(val.lay.scales_offset));
        slots[slot].global_scale = val.resolved_delta;
        slots[slot].w8a8_eligible = val.pt_w8a8_ready ? 1u : 0u;
        {
            std::lock_guard<std::mutex> g(part->pt_fp16_mu);
            part->pt_slot_fp16_safe[slot] = val.pt_fp16_safe ? 1u : 0u;
            part->pt_slot_valid_host[slot] = 1u;
            recompute_pt_dynamic_fp16_safe_locked(part);
        }
        std::atomic_thread_fence(std::memory_order_release);
        slots[slot].valid = 1u;
        if (valid_dst) valid_dst[slot] = 1u;
        return;
    }

    auto *slots = static_cast<MetalMoeSlot *>(part->slots_buf.contents);
    const uint32_t pr = part->pr_max;
    const uint32_t nr = part->n_row_rates_per_slot;

    slots[slot].valid = 0u;
    if (valid_dst) valid_dst[slot] = 0u;

    float *scales_dst = static_cast<float *>(part->scales_pool.contents) + size_t(slot) * size_t(pr);
    if (pr > 0u) {
        std::memcpy(scales_dst, val.scales.data(), size_t(pr) * sizeof(float));
    }

    TileRowRate *rates_dst = static_cast<TileRowRate *>(part->row_rates_pool.contents) + size_t(slot) * size_t(nr);
    if (rates_dst[0].fine_delta != val.resolved_delta) {
        for (uint32_t i = 0u; i < nr; ++i) rates_dst[i].fine_delta = val.resolved_delta;
    }

    slots[slot].payload_off_words = uint64_t(val.byte_offset + size_t(val.lay.payload_offset)) / 4ull;
    std::atomic_thread_fence(std::memory_order_release);
    slots[slot].valid = 1u;
    if (valid_dst) valid_dst[slot] = 1u;
}

void fill_part_info(const ftq_metal_moe_table *b, uint32_t part_idx, ftq_moe_table_info *out_info) {
    const ftq_metal_moe_part *p = b->parts[part_idx].get();
    ftq_moe_table_info_init(out_info);
    out_info->n_slots = b->max_slots;
    out_info->n_parts = b->n_parts;
    out_info->is_dynamic = b->is_dynamic ? 1u : 0u;
    uint32_t caps = 0u;
    if (p->all_w8a8_eligible) caps |= FTQ_MOE_CAP_W8A8_ELIGIBLE;
    if (p->shared_rot_in)     caps |= FTQ_MOE_CAP_SHARED_ROT_IN;
    if (p->shared_rot_out)    caps |= FTQ_MOE_CAP_SHARED_ROT_OUT;
    if ((p->is_pt || p->uniform_rate) && !p->has_rot_in && !p->has_rot_out) caps |= FTQ_MOE_CAP_WEIGHTED_REDUCE;
    if (b->is_dynamic)        caps |= FTQ_MOE_CAP_DYNAMIC;
    if (p->all_fp16_mma_safe.load(std::memory_order_acquire) && !p->has_rot_out && (p->rows & 1u) == 0u && p->rows >= 2u) {
        caps |= FTQ_MOE_CAP_PACKED_GLU_PREFILL;
    }
    out_info->caps = caps;
    out_info->rows = p->rows;
    out_info->cols = p->cols;
    out_info->generation = b->generation.load(std::memory_order_acquire);
    if (p->shared_rot_in && p->blob_buf) {
        out_info->shared_signs_in = ftq_buf_mtl((__bridge void *)p->blob_buf, p->shared_signs_in_off,
                                                uint64_t(p->pc_max / 8u));
    }
    if (p->shared_rot_out && p->blob_buf) {
        out_info->shared_signs_out = ftq_buf_mtl((__bridge void *)p->blob_buf, p->shared_signs_out_off,
                                                 uint64_t(p->pr_max / 8u));
    }
}

} // namespace

namespace ftq_metal_internal {

ftq_status metal_moe_table_create_impl(void *ctx_impl, const ftq_moe_table_desc *desc,
                                       void **out_tbl_impl, ftq_moe_table_info *out_info) {
    auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
    if (!c || !desc || !out_tbl_impl || !out_info) return FTQ_ERROR_INVALID_ARG;
    *out_tbl_impl = nullptr;

    if ((desc->flags & ~FTQ_MOE_TABLE_OPT_PT_W8A8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const bool opt_pt_w8a8 = (desc->flags & FTQ_MOE_TABLE_OPT_PT_W8A8) != 0u;

    std::unique_ptr<ftq_metal_moe_table> bundle(new (std::nothrow) ftq_metal_moe_table{});
    if (!bundle) return FTQ_ERROR_OUT_OF_MEMORY;
    bundle->owner = c;
    bundle->max_slots = desc->n_slots;
    bundle->n_parts = desc->n_parts;
    bundle->is_dynamic = (desc->mode == FTQ_MOE_TABLE_DYNAMIC);
    bundle->generation.store(desc->generation, std::memory_order_relaxed);
    bundle->parts.resize(desc->n_parts);

    if (bundle->is_dynamic) {
        id<MTLBuffer> buf0 = (__bridge id<MTLBuffer>)(void *)(uintptr_t)desc->chunks[0].handle;
        if (!buf0 || buf0.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (buf0.storageMode != MTLStorageModeShared || !buf0.contents) return FTQ_ERROR_UNSUPPORTED;
        bundle->dyn_chunks.assign(desc->chunks, desc->chunks + desc->n_chunks);
        for (uint32_t k = 0u; k < desc->n_chunks; ++k) {
            const ftq_buf &ck = bundle->dyn_chunks[k];
            id<MTLBuffer> bk = (__bridge id<MTLBuffer>)(void *)(uintptr_t)ck.handle;
            if (!bk || bk != buf0) return FTQ_ERROR_UNSUPPORTED;
            if (ck.offset > buf0.length || ck.size > buf0.length - ck.offset) return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        bundle->slot_quarantined.reset(new (std::nothrow) std::atomic<uint8_t>[desc->n_slots]);
        if (!bundle->slot_quarantined) return FTQ_ERROR_OUT_OF_MEMORY;
        for (uint32_t s = 0u; s < desc->n_slots; ++s) {
            bundle->slot_quarantined[s].store(0u, std::memory_order_relaxed);
        }
        for (uint32_t p = 0u; p < desc->n_parts; ++p) {
            const ftq_moe_part_desc &pd = desc->parts[p];
            if (pd.base.handle != 0u || pd.offset != 0u || pd.stride_bytes != 0u) return FTQ_ERROR_INVALID_ARG;
            if (pd.cls.struct_size != (uint32_t)sizeof(ftq_moe_class_desc)) return FTQ_ERROR_ABI_MISMATCH;
            if (pd.cls.reserved[0] != 0u || pd.cls.reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
            /* Claude M4: reject FTQ_MOE_TABLE_OPT_PT_W8A8 if any dynamic part is trellis (not PT). */
            if (opt_pt_w8a8 && (pd.cls.flags & FTQ_FLAG_PASSTHROUGH) == 0u) return FTQ_ERROR_UNSUPPORTED;
            ftq_status st = build_dynamic_moe_part(c, &pd.cls, desc->n_slots, opt_pt_w8a8, (__bridge void *)buf0,
                                                   &bundle->parts[p]);
            if (st != FTQ_OK) return st;
        }
    } else {
        if (opt_pt_w8a8) return FTQ_ERROR_UNSUPPORTED;
        for (uint32_t p = 0u; p < desc->n_parts; ++p) {
            const ftq_moe_part_desc &pd = desc->parts[p];
            if (pd.base.handle == 0u || pd.base.size == 0u) return FTQ_ERROR_INVALID_ARG;
            id<MTLBuffer> bpart = (__bridge id<MTLBuffer>)(void *)(uintptr_t)pd.base.handle;
            if (pd.base.size != FTQ_BUF_UNSIZED && pd.offset > pd.base.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
            const uint64_t logical_bound = (pd.base.size == FTQ_BUF_UNSIZED) ? UINT64_MAX : (pd.base.size - pd.offset);
            if (pd.base.offset > UINT64_MAX - pd.offset) return FTQ_ERROR_BAD_SHAPE;
            const uint64_t eff_off = pd.base.offset + pd.offset;
            if (eff_off > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
            const uint8_t *hdrs = desc->host_headers64
                                      ? (desc->host_headers64 + (size_t(p) * size_t(desc->n_slots)) * 64u)
                                      : nullptr;
            const ftq_moe_class_desc *exp_cls = nullptr;
            if (pd.cls.struct_size != (uint32_t)sizeof(ftq_moe_class_desc)) return FTQ_ERROR_ABI_MISMATCH;
            if (pd.cls.reserved[0] != 0u || pd.cls.reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
            const bool is_wildcard = (pd.cls.rows == 0u && pd.cls.cols == 0u && pd.cls.flags == 0u);
            if (!is_wildcard) {
                if (pd.cls.rows == 0u || pd.cls.cols == 0u) return FTQ_ERROR_BAD_SHAPE;
                exp_cls = &pd.cls;
            }
            ftq_status st = build_static_moe_part(c, desc->n_slots, hdrs, (__bridge void *)bpart,
                                                  size_t(eff_off), logical_bound, pd.stride_bytes, exp_cls,
                                                  &bundle->parts[p]);
            if (st != FTQ_OK) return st;
        }
    }

    fill_part_info(bundle.get(), 0u, out_info);
    *out_tbl_impl = bundle.release();
    return FTQ_OK;
}

ftq_status metal_moe_table_update_slot_impl(void *ctx_impl, void *tbl_impl, uint32_t slot,
                                            uint64_t generation, const ftq_slot_part_span *parts,
                                            uint32_t n_parts, ftq_slot_update_report *out_report,
                                            ftq_moe_table_info *inout_info) {
    (void)inout_info;
    @autoreleasepool {
    auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
    auto *b = static_cast<ftq_metal_moe_table *>(tbl_impl);
    if (!c || !b || b->owner != c || !b->is_dynamic || slot >= b->max_slots || !parts || n_parts != b->n_parts) {
        return FTQ_ERROR_INVALID_ARG;
    }

    std::vector<ValidatedPartSlot> validated(n_parts);
    ftq_status first_err = FTQ_OK;
    uint32_t first_fail_part = UINT32_MAX;

    for (uint32_t p = 0u; p < n_parts; ++p) {
        ftq_status ps = ftq_internal::validate_ext_struct(
            &parts[p], parts[p].struct_size, (uint32_t)sizeof(ftq_slot_part_span), 4096u);
        if (ps != FTQ_OK) {
            /* Record per-part ABI failure and trigger slot quarantine below */
        } else if (parts[p].chunk_index >= b->dyn_chunks.size()) {
            ps = FTQ_ERROR_INVALID_ARG;
        } else {
            ps = validate_dynamic_part_slot(b->parts[p].get(), slot, b->dyn_chunks[parts[p].chunk_index],
                                            parts[p], &validated[p]);
        }
        if (out_report) out_report->part_status[p] = ps;
        if (ps != FTQ_OK && first_err == FTQ_OK) {
            first_err = ps;
            first_fail_part = p;
        }
    }

    if (first_err != FTQ_OK) {
        for (uint32_t p = 0u; p < n_parts; ++p) {
            invalidate_part_slot(b->parts[p].get(), slot);
        }
        b->slot_quarantined[slot].store(1u, std::memory_order_release);
        if (out_report) {
            out_report->failed_part_index = first_fail_part;
            out_report->slot_quarantined = 1u;
        }
        return first_err;
    }

    for (uint32_t p = 0u; p < n_parts; ++p) {
        commit_dynamic_part_slot(b->parts[p].get(), slot, validated[p]);
    }
    b->slot_quarantined[slot].store(0u, std::memory_order_release);
    b->generation.store(generation, std::memory_order_release);
    if (out_report) {
        out_report->failed_part_index = UINT32_MAX;
        out_report->slot_quarantined = 0u;
    }
    return FTQ_OK;
    }
}

ftq_status metal_moe_table_evict_slot_impl(void *ctx_impl, void *tbl_impl, uint32_t slot,
                                           uint64_t generation, ftq_slot_update_report *out_report,
                                           ftq_moe_table_info *inout_info) {
    (void)inout_info;
    @autoreleasepool {
    auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
    auto *b = static_cast<ftq_metal_moe_table *>(tbl_impl);
    if (!c || !b || b->owner != c || !b->is_dynamic || slot >= b->max_slots) {
        return FTQ_ERROR_INVALID_ARG;
    }
    for (uint32_t p = 0u; p < b->n_parts; ++p) {
        invalidate_part_slot(b->parts[p].get(), slot);
        if (out_report) out_report->part_status[p] = FTQ_OK;
    }
    b->slot_quarantined[slot].store(0u, std::memory_order_release);
    b->generation.store(generation, std::memory_order_release);
    if (out_report) {
        out_report->failed_part_index = UINT32_MAX;
        out_report->slot_quarantined = 0u;
    }
    return FTQ_OK;
    }
}

ftq_status metal_moe_table_get_info_impl(const void *ctx_impl, const void *tbl_impl,
                                         uint32_t part, ftq_moe_table_info *out_info) {
    const auto *c = static_cast<const ftq_metal_ctx *>(ctx_impl);
    const auto *b = static_cast<const ftq_metal_moe_table *>(tbl_impl);
    if (!c || !b || b->owner != c || !out_info || part >= b->n_parts) {
        return FTQ_ERROR_INVALID_ARG;
    }
    fill_part_info(b, part, out_info);
    return FTQ_OK;
}

void metal_moe_table_destroy_impl(void *ctx_impl, void *tbl_impl) {
    (void)ctx_impl;
    delete static_cast<ftq_metal_moe_table *>(tbl_impl);
}

} // namespace ftq_metal_internal
