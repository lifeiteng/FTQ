// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ftq_webgpu_internal;

namespace {

struct UniformConvertCfg {
    uint32_t rows;
    uint32_t cols;
    uint32_t src_stride_elems;
    uint32_t dst_stride_elems;
    uint32_t src_elem_shift;
    uint32_t dst_elem_shift;
    uint32_t total_u32_words;
    uint32_t pad0;
};
static_assert(sizeof(UniformConvertCfg) == 32u, "UniformConvertCfg must be 32 bytes");

bool check_tensor_overlap(const ftq_webgpu_tensor *w, WGPUBuffer buf) {
    return buf == w->payload || buf == w->scales || buf == w->lut_h2 ||
           (w->signs_in && buf == w->signs_in) || (w->signs_out && buf == w->signs_out) ||
           (w->row_rates && buf == w->row_rates);
}

ftq_status encode_pack_f32_to_f16_strided(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer src, uint64_t src_off, uint64_t src_span, uint32_t src_stride_elems,
    WGPUBuffer dst, uint64_t dst_off, uint64_t dst_span, uint32_t dst_stride_elems,
    uint32_t rows, uint32_t cols) {
    AlignedBinding ab_src{}, ab_dst{};
    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    if (!make_aligned_binding(src_off, src_span, wgpuBufferGetSize(src), align, 4u, max_bind, &ab_src) ||
        !make_aligned_binding(dst_off, dst_span, wgpuBufferGetSize(dst), align, 2u, max_bind, &ab_dst)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    const uint64_t total_words_64 = ab_dst.size / 4ull;
    if (total_words_64 > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t total_words = uint32_t(total_words_64);
    UniformConvertCfg ucfg{};
    ucfg.rows = rows;
    ucfg.cols = cols;
    ucfg.src_stride_elems = src_stride_elems;
    ucfg.dst_stride_elems = dst_stride_elems;
    ucfg.src_elem_shift = ab_src.elem_shift;
    ucfg.dst_elem_shift = ab_dst.elem_shift;
    ucfg.total_u32_words = total_words;

    CachedPipeline cp{};
    ftq_status st = get_pipeline(ctx, PipelineKey{kPipePackF32ToF16Pairs, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK) return st;
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;

    uint32_t gx = 0u, gy = 1u;
    if (!plan_grid_1d((uint64_t(total_words) + 255ull) / 256ull,
                      ctx->limits.maxComputeWorkgroupsPerDimension, &gx, &gy)) {
        wgpuBufferRelease(ubuf);
        return FTQ_ERROR_BAD_SHAPE;
    }
    WGPUBuffer bufs[3] = {src, dst, ubuf};
    uint64_t offs[3] = {ab_src.offset, ab_dst.offset, 0ull};
    uint64_t szs[3] = {ab_src.size, ab_dst.size, sizeof(ucfg)};
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 3u, gx, gy, 1u);
    wgpuBufferRelease(ubuf);
    return st;
}

ftq_status encode_fwht_impl(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign,
    size_t elem_size) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    if (padded_width == 0u || (padded_width & 127u) != 0u) return FTQ_ERROR_BAD_SHAPE;
    if (batch == 0u) return FTQ_OK;
    if (!buf_data || !has_storage_usage(buf_data)) return FTQ_ERROR_INVALID_ARG;
    if (!buf_signs && off_signs != 0u) return FTQ_ERROR_INVALID_ARG;
    if (buf_signs && !has_storage_usage(buf_signs)) return FTQ_ERROR_INVALID_ARG;
    if ((off_data & (elem_size - 1u)) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    size_t data_bytes = 0u, row_bytes = 0u;
    if (!ftq_internal::safe_mul_size(padded_width, elem_size, &row_bytes) ||
        !ftq_internal::safe_mul_size(batch, row_bytes, &data_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint64_t data_buf_sz = wgpuBufferGetSize(buf_data);
    if (off_data > data_buf_sz || data_bytes > data_buf_sz - off_data) return FTQ_ERROR_BUFFER_TOO_SMALL;

    const uint64_t signs_bytes = uint64_t(padded_width / 8u);
    if (buf_signs) {
        if ((off_signs & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        const uint64_t signs_buf_sz = wgpuBufferGetSize(buf_signs);
        if (off_signs > signs_buf_sz || signs_bytes > signs_buf_sz - off_signs) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (buf_signs == buf_data &&
            ftq_internal::byte_ranges_overlap(off_data, data_bytes, off_signs, signs_bytes)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }

    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;

    // For F16 with 2-byte-only offset (off_data % 4 == 2), stage into 4B-aligned F32 scratch, run F32 FWHT, and pack back race-free!
    if (elem_size == 2u && (off_data & 3u) != 0u) {
        const uint64_t f32_bytes = uint64_t(batch) * uint64_t(padded_width) * sizeof(float);
        if (f32_bytes > max_bind) return FTQ_ERROR_BUFFER_TOO_SMALL;
        WGPUBuffer tmp = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                       f32_bytes, nullptr);
        if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
        ftq_status st = encode_f16_to_f32_pad(ctx, enc, buf_data, off_data, padded_width,
                                              tmp, batch, padded_width, padded_width);
        if (st == FTQ_OK) {
            st = encode_fwht_impl(ctx, enc, tmp, 0u, batch, padded_width, buf_signs, off_signs, pre_sign, 4u);
        }
        if (st == FTQ_OK) {
            st = encode_pack_f32_to_f16_strided(
                ctx, enc, tmp, 0u, f32_bytes, padded_width,
                buf_data, off_data, data_bytes, padded_width, batch, padded_width);
        }
        wgpuBufferRelease(tmp);
        return st;
    }

    AlignedBinding ab_data{};
    if (!make_aligned_binding(off_data, data_bytes, data_buf_sz, align, 4u, max_bind, &ab_data)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    // Same-WGPUBuffer non-overlapping signs + data would bind one buffer as both RO and RW; stage signs to scratch.
    WGPUBuffer signs_scratch = nullptr;
    WGPUBuffer signs_bind = buf_signs ? buf_signs : ctx->dummy_u32;
    AlignedBinding ab_signs{0ull, 16ull, 0u};
    if (buf_signs) {
        if (buf_signs == buf_data) {
            const uint64_t sb_aligned = (signs_bytes + 3ull) & ~3ull;
            if (sb_aligned > max_bind) return FTQ_ERROR_BUFFER_TOO_SMALL;
            signs_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, sb_aligned, nullptr);
            if (!signs_scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            if ((wgpuBufferGetUsage(buf_signs) & WGPUBufferUsage_CopySrc) != 0u) {
                wgpuCommandEncoderCopyBufferToBuffer(enc, buf_signs, off_signs, signs_scratch, 0u, sb_aligned);
            } else {
                const uint32_t u32_cnt = uint32_t(sb_aligned / 4ull);
                const ftq_status cp_st = encode_f32_strided_pad(
                    ctx, enc, buf_signs, off_signs, u32_cnt,
                    signs_scratch, 0u, u32_cnt, 1u, u32_cnt, u32_cnt);
                if (cp_st != FTQ_OK) {
                    wgpuBufferRelease(signs_scratch);
                    return cp_st;
                }
            }
            signs_bind = signs_scratch;
            ab_signs = AlignedBinding{0ull, sb_aligned, 0u};
        } else {
            if (!make_aligned_binding(off_signs, signs_bytes, wgpuBufferGetSize(buf_signs), align, 4u, max_bind, &ab_signs)) {
                return FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }
    }

    const uint32_t blocks_per_line = padded_width / 128u;
    const uint64_t total_blocks = uint64_t(batch) * uint64_t(blocks_per_line);
    if (total_blocks > uint64_t(UINT32_MAX)) {
        if (signs_scratch) wgpuBufferRelease(signs_scratch);
        return FTQ_ERROR_BAD_SHAPE;
    }

    UniformFwhtCfg ucfg{};
    ucfg.batch = batch;
    ucfg.padded_width = padded_width;
    ucfg.blocks_per_line = blocks_per_line;
    ucfg.line_stride_elems = padded_width;
    ucfg.pre_sign = pre_sign ? 1u : 0u;
    ucfg.has_signs = buf_signs ? 1u : 0u;
    ucfg.data_word_shift = ab_data.elem_shift;
    ucfg.signs_word_shift = ab_signs.elem_shift;

    CachedPipeline cp{};
    const bool use_sg = decode_use_subgroups(ctx);
    const uint32_t non_sg_kind = (elem_size == 4u) ? kPipeFwhtBatchF32 : kPipeFwhtBatchF16;
    const uint32_t sg_kind = (elem_size == 4u) ? kPipeFwhtBatchF32Sg : kPipeFwhtBatchF16Sg;
    ftq_status st = get_pipeline(ctx, PipelineKey{use_sg ? sg_kind : non_sg_kind, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK && use_sg) {
        ctx->subgroup_32_safe.store(false, std::memory_order_release);
        st = get_pipeline(ctx, PipelineKey{non_sg_kind, 0, 0, 0, 0, 0, 0}, &cp);
    }
    if (st != FTQ_OK) {
        if (signs_scratch) wgpuBufferRelease(signs_scratch);
        return st;
    }
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) {
        if (signs_scratch) wgpuBufferRelease(signs_scratch);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    uint32_t gx = 0u, gy = 1u;
    if (!plan_grid_1d((total_blocks + 3ull) / 4ull, ctx->limits.maxComputeWorkgroupsPerDimension, &gx, &gy)) {
        wgpuBufferRelease(ubuf);
        if (signs_scratch) wgpuBufferRelease(signs_scratch);
        return FTQ_ERROR_BAD_SHAPE;
    }

    WGPUBuffer bufs[3] = {buf_data, signs_bind, ubuf};
    uint64_t offs[3] = {ab_data.offset, ab_signs.offset, 0ull};
    uint64_t szs[3] = {ab_data.size, ab_signs.size, sizeof(ucfg)};
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 3u, gx, gy, 1u);
    wgpuBufferRelease(ubuf);
    if (signs_scratch) wgpuBufferRelease(signs_scratch);
    return st;
}

ftq_status encode_decode_to_f32_internal(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_dst, size_t off_dst, uint32_t dst_stride_elems,
    uint32_t out_rows, uint32_t out_cols, bool keep_rot) {
    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    size_t dst_span = 0u;
    if (!compute_2d_span(out_rows, out_cols, sizeof(float), ptrdiff_t(dst_stride_elems) * 4, &dst_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    AlignedBinding ab_dst{};
    if (!make_aligned_binding(off_dst, dst_span, wgpuBufferGetSize(buf_dst), align, 4u, max_bind, &ab_dst)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    UniformDecodeCfg ucfg{};
    ucfg.tiles_per_row = w->is_row_tile ? (w->pc / FTQ_ROW_TILE_COLS) : (w->pc / 16u);
    ucfg.valid_rows = out_rows;
    ucfg.valid_cols = out_cols;
    ucfg.pr = w->pr;
    ucfg.pc = w->pc;
    ucfg.out_stride_elems = dst_stride_elems;
    ucfg.out_elem_shift = ab_dst.elem_shift;
    ucfg.keep_rotated = keep_rot ? 1u : 0u;
    ucfg.lut_shift = lut_shift_for(w->lut_entries);
    ucfg.lut_mask = w->lut_entries - 1u;
    ucfg.nc = w->static_nc;
    ucfg.fb = w->static_fb;
    ucfg.tile_bytes = w->row_tile_bytes;
    ucfg.fine_delta = w->row_tile_delta;
    ucfg.rot_in = (!keep_rot && w->signs_in) ? 1u : 0u;

    const uint32_t kind = w->is_row_tile
        ? kPipeDecodeRowTileF32
        : ((!keep_rot && w->signs_in) ? kPipeDecodeF32RotIn : kPipeDecodeF32Stored);

    CachedPipeline cp{};
    ftq_status st = get_pipeline(ctx, PipelineKey{kind, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK) return st;
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;

    WGPUBuffer bufs[7] = {
        w->payload,
        w->row_rates ? w->row_rates : ctx->dummy_u32,
        w->lut_h2,
        w->scales,
        w->signs_in ? w->signs_in : ctx->dummy_u32,
        buf_dst,
        ubuf,
    };
    uint64_t offs[7] = {0ull, 0ull, 0ull, 0ull, 0ull, ab_dst.offset, 0ull};
    uint64_t szs[7] = {
        w->payload_bytes,
        w->row_rates ? w->row_rates_bytes : 16ull,
        w->lut_bytes,
        w->scales_bytes,
        w->signs_in ? ((w->signs_in_bytes + 3ull) & ~3ull) : 16ull,
        ab_dst.size,
        sizeof(ucfg),
    };

    uint32_t gx = 1u, gy_total = 1u;
    if (w->is_row_tile) {
        gx = w->pc / FTQ_ROW_TILE_COLS;
        gy_total = (out_rows + 3u) / 4u;
    } else if (!keep_rot && w->signs_in) {
        gx = w->pc / 128u;
        gy_total = w->pr / 16u;
    } else {
        gx = (ucfg.tiles_per_row + 7u) / 8u;
        gy_total = w->pr / 16u;
    }
    uint32_t gy = 1u, gz = 1u;
    if (!plan_grid_1d(gy_total, ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
        wgpuBufferRelease(ubuf);
        return FTQ_ERROR_BAD_SHAPE;
    }

    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 7u, gx, gy, gz);
    wgpuBufferRelease(ubuf);
    return st;
}

} // namespace

namespace ftq_webgpu_internal {

ftq_status encode_pack_f32_to_f16_pub(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer src, uint64_t src_off, uint64_t src_span, uint32_t src_stride_elems,
    WGPUBuffer dst, uint64_t dst_off, uint64_t dst_span, uint32_t dst_stride_elems,
    uint32_t rows, uint32_t cols) {
    return encode_pack_f32_to_f16_strided(
        ctx, enc, src, src_off, src_span, src_stride_elems,
        dst, dst_off, dst_span, dst_stride_elems, rows, cols);
}

ftq_status encode_f32_strided_pad(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
    WGPUBuffer buf_dst, uint64_t off_dst, uint32_t ld_dst_elems,
    uint32_t rows, uint32_t valid_cols, uint32_t dst_cols_lim) {
    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    size_t src_span = 0u, dst_span = 0u;
    if (!compute_2d_span(rows, valid_cols, sizeof(float), ptrdiff_t(ld_src_elems) * 4, &src_span) ||
        !compute_2d_span(rows, dst_cols_lim, sizeof(float), ptrdiff_t(ld_dst_elems) * 4, &dst_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    AlignedBinding ab_src{}, ab_dst{};
    if (!make_aligned_binding(off_src, src_span, wgpuBufferGetSize(buf_src), align, 4u, max_bind, &ab_src) ||
        !make_aligned_binding(off_dst, dst_span, wgpuBufferGetSize(buf_dst), align, 4u, max_bind, &ab_dst)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    UniformConvertCfg ucfg{};
    ucfg.rows = rows;
    ucfg.cols = valid_cols;
    ucfg.src_stride_elems = ld_src_elems;
    ucfg.dst_stride_elems = ld_dst_elems;
    ucfg.src_elem_shift = ab_src.elem_shift;
    ucfg.dst_elem_shift = ab_dst.elem_shift;
    ucfg.total_u32_words = dst_cols_lim;

    CachedPipeline cp{};
    ftq_status st = get_pipeline(ctx, PipelineKey{kPipeF32StridedPad, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK) return st;
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;

    uint32_t gy = 1u, gz = 1u;
    if (!plan_grid_1d((uint64_t(rows) + 3ull) / 4ull, ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
        wgpuBufferRelease(ubuf);
        return FTQ_ERROR_BAD_SHAPE;
    }
    WGPUBuffer bufs[3] = {buf_src, buf_dst, ubuf};
    uint64_t offs[3] = {ab_src.offset, ab_dst.offset, 0ull};
    uint64_t szs[3] = {ab_src.size, ab_dst.size, sizeof(ucfg)};
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 3u,
                          (dst_cols_lim + 63u) / 64u, gy, gz);
    wgpuBufferRelease(ubuf);
    return st;
}

ftq_status encode_fwht128_cols_f32(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                  WGPUBuffer buf_mat, uint64_t mat_off, uint64_t mat_bytes,
                                  WGPUBuffer buf_signs, uint32_t pr, uint32_t pc) {
    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    AlignedBinding ab_mat{};
    if (!make_aligned_binding(mat_off, mat_bytes, wgpuBufferGetSize(buf_mat), align, 4u, max_bind, &ab_mat)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    UniformFwhtCfg ucfg{};
    ucfg.batch = pr;
    ucfg.padded_width = pc;
    ucfg.blocks_per_line = pr / 128u;
    ucfg.line_stride_elems = pc;
    ucfg.pre_sign = 0u;
    ucfg.has_signs = buf_signs ? 1u : 0u;
    ucfg.data_word_shift = ab_mat.elem_shift;
    ucfg.signs_word_shift = 0u;

    CachedPipeline cp{};
    ftq_status st = get_pipeline(ctx, PipelineKey{kPipeFwhtColsF32, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK) return st;
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;

    uint32_t gy = 1u, gz = 1u;
    if (!plan_grid_1d(pr / 128u, ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
        wgpuBufferRelease(ubuf);
        return FTQ_ERROR_BAD_SHAPE;
    }
    WGPUBuffer bufs[3] = {buf_mat, buf_signs ? buf_signs : ctx->dummy_u32, ubuf};
    uint64_t offs[3] = {ab_mat.offset, 0ull, 0ull};
    uint64_t szs[3] = {ab_mat.size, buf_signs ? wgpuBufferGetSize(buf_signs) : 16ull, sizeof(ucfg)};
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 3u, (pc + 15u) / 16u, gy, gz);
    wgpuBufferRelease(ubuf);
    return st;
}

ftq_status encode_f16_to_f32_pad(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                 WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
                                 WGPUBuffer buf_dst, uint32_t batch, uint32_t valid_cols, uint32_t pc) {
    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    size_t src_span = 0u;
    if (!compute_2d_span(batch, valid_cols, 2u, ptrdiff_t(ld_src_elems) * 2, &src_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    AlignedBinding ab_src{};
    if (!make_aligned_binding(off_src, src_span, wgpuBufferGetSize(buf_src), align, 2u, max_bind, &ab_src)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    const uint64_t dst_bytes = uint64_t(batch) * uint64_t(pc) * sizeof(float);
    if (dst_bytes > max_bind) return FTQ_ERROR_BUFFER_TOO_SMALL;
    UniformConvertCfg ucfg{};
    ucfg.rows = batch;
    ucfg.cols = valid_cols;
    ucfg.src_stride_elems = ld_src_elems;
    ucfg.dst_stride_elems = pc;
    ucfg.src_elem_shift = ab_src.elem_shift;
    ucfg.dst_elem_shift = 0u;

    CachedPipeline cp{};
    ftq_status st = get_pipeline(ctx, PipelineKey{kPipeF16ToF32Pad, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK) return st;
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;

    uint32_t gy = 1u, gz = 1u;
    if (!plan_grid_1d((uint64_t(batch) + 3ull) / 4ull, ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
        wgpuBufferRelease(ubuf);
        return FTQ_ERROR_BAD_SHAPE;
    }
    WGPUBuffer bufs[3] = {buf_src, buf_dst, ubuf};
    uint64_t offs[3] = {ab_src.offset, 0ull, 0ull};
    uint64_t szs[3] = {ab_src.size, dst_bytes, sizeof(ucfg)};
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 3u, (pc + 63u) / 64u, gy, gz);
    wgpuBufferRelease(ubuf);
    return st;
}

ftq_status encode_webgpu_decode_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes,
    uint32_t decode_flags) {
    if (!ctx || !w || w->owner != ctx || !enc || !buf_dst) return FTQ_ERROR_INVALID_ARG;
    if (!has_storage_usage(buf_dst)) return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile && padded) return FTQ_ERROR_UNSUPPORTED;
    if ((off_dst & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (check_tensor_overlap(w, buf_dst)) return FTQ_ERROR_INVALID_ARG;

    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const ptrdiff_t eff_stride = (dst_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(out_cols) * sizeof(float))
        : dst_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(sizeof(float)));
    if (stride_elems_64 > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t stride_elems = uint32_t(stride_elems_64);

    size_t dst_span = 0u;
    if (!compute_2d_span(out_rows, out_cols, sizeof(float), eff_stride, &dst_span)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t buf_sz = wgpuBufferGetSize(buf_dst);
    if (off_dst > buf_sz || dst_span > buf_sz - off_dst) return FTQ_ERROR_BUFFER_TOO_SMALL;

    if (!keep_rot && w->signs_out) {
        // Decode full [pr, pc] into scratch, run column-wise inverse FWHT-128, then copy [out_rows, out_cols].
        const uint64_t tmp_bytes = uint64_t(w->pr) * uint64_t(w->pc) * sizeof(float);
        if (tmp_bytes > std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        WGPUBuffer tmp = create_buffer(ctx, WGPUBufferUsage_Storage, tmp_bytes, nullptr);
        if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
        st = encode_decode_to_f32_internal(ctx, w, enc, tmp, 0u, w->pc, w->pr, w->pc, false);
        if (st == FTQ_OK) {
            st = encode_fwht128_cols_f32(ctx, enc, tmp, 0u, tmp_bytes, w->signs_out, w->pr, w->pc);
        }
        if (st == FTQ_OK) {
            st = encode_f32_strided_pad(ctx, enc, tmp, 0u, w->pc, buf_dst, off_dst, stride_elems,
                                        out_rows, out_cols, out_cols);
        }
        wgpuBufferRelease(tmp);
        return st;
    }

    return encode_decode_to_f32_internal(ctx, w, enc, buf_dst, off_dst, stride_elems, out_rows, out_cols, keep_rot);
}

ftq_status encode_webgpu_decode_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes,
    uint32_t decode_flags) {
    if (!ctx || !w || w->owner != ctx || !enc || !buf_dst) return FTQ_ERROR_INVALID_ARG;
    if (!has_storage_usage(buf_dst)) return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile && padded) return FTQ_ERROR_UNSUPPORTED;
    if ((off_dst & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (check_tensor_overlap(w, buf_dst)) return FTQ_ERROR_INVALID_ARG;

    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const ptrdiff_t eff_stride = (dst_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(out_cols) * sizeof(uint16_t))
        : dst_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(uint16_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(sizeof(uint16_t)));
    if (stride_elems_64 > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t stride_elems = uint32_t(stride_elems_64);

    size_t dst_span = 0u;
    if (!compute_2d_span(out_rows, out_cols, sizeof(uint16_t), eff_stride, &dst_span)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t buf_sz = wgpuBufferGetSize(buf_dst);
    if (off_dst > buf_sz || dst_span > buf_sz - off_dst) return FTQ_ERROR_BUFFER_TOO_SMALL;

    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    // Direct race-free stored F16 path when unrotated (or KEEP_ROTATED), 16x16, 4B-aligned offset, and even stride/cols.
    const bool direct_f16 = !w->is_row_tile && (keep_rot || (!w->signs_in && !w->signs_out)) &&
                            ((off_dst & 3u) == 0u) && ((stride_elems & 1u) == 0u) && ((out_cols & 1u) == 0u);
    if (direct_f16) {
        const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
        AlignedBinding ab_dst{};
        if (!make_aligned_binding(off_dst, dst_span, buf_sz, align, 2u, max_bind, &ab_dst)) return FTQ_ERROR_BUFFER_TOO_SMALL;
        UniformDecodeCfg ucfg{};
        ucfg.tiles_per_row = w->pc / 16u;
        ucfg.valid_rows = out_rows;
        ucfg.valid_cols = out_cols;
        ucfg.pr = w->pr;
        ucfg.pc = w->pc;
        ucfg.out_stride_elems = stride_elems;
        ucfg.out_elem_shift = ab_dst.elem_shift;
        ucfg.keep_rotated = 1u;
        ucfg.lut_shift = lut_shift_for(w->lut_entries);
        ucfg.lut_mask = w->lut_entries - 1u;
        CachedPipeline cp{};
        st = get_pipeline(ctx, PipelineKey{kPipeDecodeF16Stored, 0, 0, 0, 0, 0, 0}, &cp);
        if (st != FTQ_OK) return st;
        WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
        if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;
        uint32_t gy = 1u, gz = 1u;
        if (!plan_grid_1d(w->pr / 16u, ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
            wgpuBufferRelease(ubuf);
            return FTQ_ERROR_BAD_SHAPE;
        }
        WGPUBuffer bufs[7] = {w->payload, w->row_rates, w->lut_h2, w->scales, ctx->dummy_u32, buf_dst, ubuf};
        uint64_t offs[7] = {0ull, 0ull, 0ull, 0ull, 0ull, ab_dst.offset, 0ull};
        uint64_t szs[7] = {w->payload_bytes, w->row_rates_bytes, w->lut_bytes, w->scales_bytes, 16ull, ab_dst.size, sizeof(ucfg)};
        st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 7u,
                              (ucfg.tiles_per_row + 7u) / 8u, gy, gz);
        wgpuBufferRelease(ubuf);
        return st;
    }

    // General path: decode full F32 into scratch (with ROT_IN/ROT_OUT if requested), then race-free pack to F16.
    const uint32_t dec_rows = (!keep_rot && w->signs_out) ? w->pr : out_rows;
    const uint32_t dec_cols = (!keep_rot && w->signs_out) ? w->pc : out_cols;
    const uint64_t tmp_bytes = uint64_t(dec_rows) * uint64_t(dec_cols) * sizeof(float);
    if (tmp_bytes > std::min(ctx->limits.maxBufferSize, max_bind)) return FTQ_ERROR_BUFFER_TOO_SMALL;
    WGPUBuffer tmp = create_buffer(ctx, WGPUBufferUsage_Storage, tmp_bytes, nullptr);
    if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
    st = encode_decode_to_f32_internal(ctx, w, enc, tmp, 0u, dec_cols, dec_rows, dec_cols, keep_rot);
    if (st == FTQ_OK && !keep_rot && w->signs_out) {
        st = encode_fwht128_cols_f32(ctx, enc, tmp, 0u, tmp_bytes, w->signs_out, w->pr, w->pc);
    }
    if (st == FTQ_OK) {
        st = encode_pack_f32_to_f16_strided(
            ctx, enc, tmp, 0u, tmp_bytes, dec_cols,
            buf_dst, off_dst, dst_span, stride_elems, out_rows, out_cols);
    }
    wgpuBufferRelease(tmp);
    return st;
}

ftq_status encode_webgpu_fwht128_batch_f32(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign) {
    return encode_fwht_impl(ctx, enc, buf_data, off_data, batch, padded_width,
                            buf_signs, off_signs, pre_sign, sizeof(float));
}

ftq_status encode_webgpu_fwht128_batch_f16(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign) {
    return encode_fwht_impl(ctx, enc, buf_data, off_data, batch, padded_width,
                            buf_signs, off_signs, pre_sign, sizeof(uint16_t));
}

ftq_status encode_webgpu_get_rows_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_row_ids, size_t off_row_ids, uint32_t n_rows,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes) {
    if (!ctx || !w || w->owner != ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    if (!w->is_row_tile && w->signs_out) return FTQ_ERROR_UNSUPPORTED;
    if (n_rows == 0u) return FTQ_OK;
    if (!buf_row_ids || !buf_dst || !has_storage_usage(buf_row_ids) || !has_storage_usage(buf_dst)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((off_row_ids & 3u) != 0u || (off_dst & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (check_tensor_overlap(w, buf_dst)) return FTQ_ERROR_INVALID_ARG;

    const ptrdiff_t eff_stride = (dst_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
        : dst_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), w->fmt.cols, n_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(sizeof(float)));
    if (stride_elems_64 > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t dst_stride_elems = uint32_t(stride_elems_64);

    size_t ids_span = 0u, dst_span = 0u;
    if (!ftq_internal::safe_mul_size(n_rows, sizeof(int32_t), &ids_span) ||
        !compute_2d_span(n_rows, w->fmt.cols, sizeof(float), eff_stride, &dst_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint64_t ids_buf_sz = wgpuBufferGetSize(buf_row_ids);
    const uint64_t dst_buf_sz = wgpuBufferGetSize(buf_dst);
    if (off_row_ids > ids_buf_sz || ids_span > ids_buf_sz - off_row_ids ||
        off_dst > dst_buf_sz || dst_span > dst_buf_sz - off_dst) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    if (buf_row_ids == buf_dst &&
        ftq_internal::byte_ranges_overlap(off_row_ids, ids_span, off_dst, dst_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    AlignedBinding ab_ids{}, ab_dst{};
    if (!make_aligned_binding(off_dst, dst_span, dst_buf_sz, align, 4u, max_bind, &ab_dst)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    WGPUBuffer ids_scratch = nullptr;
    WGPUBuffer ids_bind = buf_row_ids;
    if (buf_row_ids == buf_dst) {
        if (ids_span > std::min(ctx->limits.maxBufferSize, max_bind)) return FTQ_ERROR_BUFFER_TOO_SMALL;
        ids_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, ids_span, nullptr);
        if (!ids_scratch) return FTQ_ERROR_OUT_OF_MEMORY;
        if ((wgpuBufferGetUsage(buf_row_ids) & WGPUBufferUsage_CopySrc) != 0u) {
            wgpuCommandEncoderCopyBufferToBuffer(enc, buf_row_ids, off_row_ids, ids_scratch, 0u, ids_span);
        } else {
            const ftq_status cp_st = encode_f32_strided_pad(
                ctx, enc, buf_row_ids, off_row_ids, n_rows, ids_scratch, 0u, n_rows, 1u, n_rows, n_rows);
            if (cp_st != FTQ_OK) {
                wgpuBufferRelease(ids_scratch);
                return cp_st;
            }
        }
        ids_bind = ids_scratch;
        ab_ids = AlignedBinding{0ull, ids_span, 0u};
    } else {
        if (!make_aligned_binding(off_row_ids, ids_span, ids_buf_sz, align, 4u, max_bind, &ab_ids)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
    }

    const uint32_t gx_tiles = w->is_row_tile ? (w->pc / FTQ_ROW_TILE_COLS) : ((w->pc + 127u) / 128u);
    const uint64_t gy_rows = (uint64_t(n_rows) + 3ull) / 4ull;
    const uint64_t total_wg = uint64_t(gx_tiles) * gy_rows;
    if (gx_tiles == 0u || total_wg > uint64_t(UINT32_MAX)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    UniformGetRowsCfg ucfg{};
    ucfg.rows = w->fmt.rows;
    ucfg.cols = w->fmt.cols;
    ucfg.pc = w->pc;
    ucfg.nc = w->static_nc;
    ucfg.fb = w->static_fb;
    ucfg.tile_bytes = w->row_tile_bytes;
    ucfg.fine_delta = w->row_tile_delta;
    ucfg.lut_shift = lut_shift_for(w->lut_entries);
    ucfg.lut_mask = w->lut_entries - 1u;
    ucfg.rot_in = w->signs_in ? 1u : 0u;
    ucfg.dst_stride_elems = dst_stride_elems;
    ucfg.n_rows_gather = n_rows;
    ucfg.ids_word_shift = ab_ids.elem_shift;
    ucfg.dst_word_shift = ab_dst.elem_shift;
    ucfg.gx_tiles = gx_tiles;
    ucfg.total_wg = uint32_t(total_wg);

    const bool use_sg = w->is_row_tile && decode_use_subgroups(ctx);
    const uint32_t non_sg_kind = w->is_row_tile ? kPipeGetRowsRowTileF32 : kPipeGetRowsTile16F32;
    const uint32_t kind = use_sg ? kPipeGetRowsRowTileF32Sg : non_sg_kind;
    CachedPipeline cp{};
    st = get_pipeline(ctx, PipelineKey{kind, 0, 0, 0, 0, 0, 0}, &cp);
    if (st != FTQ_OK && use_sg) {
        ctx->subgroup_32_safe.store(false, std::memory_order_release);
        st = get_pipeline(ctx, PipelineKey{non_sg_kind, 0, 0, 0, 0, 0, 0}, &cp);
    }
    if (st != FTQ_OK) {
        if (ids_scratch) wgpuBufferRelease(ids_scratch);
        return st;
    }
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) {
        if (ids_scratch) wgpuBufferRelease(ids_scratch);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    uint32_t dx = 1u, dy = 1u;
    if (!plan_grid_1d(total_wg, ctx->limits.maxComputeWorkgroupsPerDimension, &dx, &dy)) {
        wgpuBufferRelease(ubuf);
        if (ids_scratch) wgpuBufferRelease(ids_scratch);
        return FTQ_ERROR_BAD_SHAPE;
    }

    WGPUBuffer bufs[8] = {
        w->payload,
        w->row_rates ? w->row_rates : ctx->dummy_u32,
        w->lut_h2,
        w->scales,
        w->signs_in ? w->signs_in : ctx->dummy_u32,
        ids_bind,
        buf_dst,
        ubuf,
    };
    uint64_t offs[8] = {0ull, 0ull, 0ull, 0ull, 0ull, ab_ids.offset, ab_dst.offset, 0ull};
    uint64_t szs[8] = {
        w->payload_bytes,
        w->row_rates ? w->row_rates_bytes : 16ull,
        w->lut_bytes,
        w->scales_bytes,
        w->signs_in ? ((w->signs_in_bytes + 3ull) & ~3ull) : 16ull,
        ab_ids.size,
        ab_dst.size,
        sizeof(ucfg),
    };
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 8u, dx, dy, 1u);
    wgpuBufferRelease(ubuf);
    if (ids_scratch) wgpuBufferRelease(ids_scratch);
    return st;
}

ftq_status webgpu_get_rows_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_get_rows_op *op, ftq_op_requirements *out_req, bool execute) {
    if (!ctx || !w || w->owner != ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_WEBGPU_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_get_rows_op)), 4096u));
    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->dst_dtype != FTQ_DTYPE_F32) return reject(FTQ_ERROR_UNSUPPORTED);
    if (!w->is_row_tile && w->signs_out) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->flags & FTQ_GET_ROWS_STRICT_OOB) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->status.handle != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->status.offset != 0u || op->status.size != 0u) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) return reject(FTQ_ERROR_BAD_SHAPE);
    if (op->row_ids.handle == 0u && (op->row_ids.offset != 0u || op->row_ids.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->dst.handle == 0u && (op->dst.offset != 0u || op->dst.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    if (op->n_rows > 0u) {
        const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
            ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
            : ptrdiff_t(op->dst_row_stride_bytes);
        ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), w->fmt.cols, op->n_rows);
        if (st != FTQ_OK) return reject(st);
        const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(sizeof(float)));
        if (stride_elems_64 > uint64_t(UINT32_MAX)) return reject(FTQ_ERROR_BAD_SHAPE);
        size_t ids_span = 0u, dst_span = 0u;
        if (!ftq_internal::safe_mul_size(size_t(op->n_rows), sizeof(int32_t), &ids_span) ||
            !compute_2d_span(op->n_rows, w->fmt.cols, sizeof(float), eff_stride, &dst_span)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        WGPUBuffer b_ids = op->row_ids.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->row_ids.handle)) : nullptr;
        WGPUBuffer b_dst = op->dst.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->dst.handle)) : nullptr;
        if (b_ids) {
            if (!has_storage_usage(b_ids)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((op->row_ids.offset & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            const uint64_t sz = wgpuBufferGetSize(b_ids);
            if (op->row_ids.offset > sz || ids_span > sz - op->row_ids.offset || op->row_ids.size < ids_span) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
        if (b_dst) {
            if (!has_storage_usage(b_dst)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((op->dst.offset & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            if (check_tensor_overlap(w, b_dst)) return reject(FTQ_ERROR_INVALID_ARG);
            const uint64_t sz = wgpuBufferGetSize(b_dst);
            if (op->dst.offset > sz || dst_span > sz - op->dst.offset || op->dst.size < dst_span) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
        out_req->scratch_bytes = 0u;
        out_req->scratch_align = ctx->limits.minStorageBufferOffsetAlignment;
    }

    if (!execute) return FTQ_OK;
    if (op->n_rows == 0u) return FTQ_OK;
    WGPUBuffer b_ids = reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->row_ids.handle));
    WGPUBuffer b_dst = reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->dst.handle));
    return encode_webgpu_get_rows_f32(
        ctx, w, enc,
        b_ids, static_cast<size_t>(op->row_ids.offset), op->n_rows,
        b_dst, static_cast<size_t>(op->dst.offset),
        static_cast<ptrdiff_t>(op->dst_row_stride_bytes));
}

ftq_status webgpu_decode_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_decode_op *op, ftq_op_requirements *out_req, bool execute) {
    if (!ctx || !w || w->owner != ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_WEBGPU_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_decode_op)), 4096u));
    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->domain != FTQ_DOMAIN_LOGICAL && op->domain != FTQ_DOMAIN_STORED) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if ((op->flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->tile_row_end != 0u && op->tile_row_begin > op->tile_row_end) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    const uint32_t expected_tr = w->is_row_tile ? w->fmt.rows : (w->pr / 16u);
    if (op->tile_row_begin != 0u || (op->tile_row_end != 0u && op->tile_row_end != expected_tr)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->dst_scales.handle != 0u || op->dst_scales.offset != 0u || op->dst_scales.size != 0u) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->dst.handle == 0u && (op->dst.offset != 0u || op->dst.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }

    const bool keep_rot = (op->domain == FTQ_DOMAIN_STORED) || ((op->flags & FTQ_DECODE_KEEP_ROTATED) != 0u);
    const bool padded   = (op->flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return reject(FTQ_ERROR_INVALID_ARG);
    if (w->is_row_tile && padded) return reject(FTQ_ERROR_UNSUPPORTED);

    const bool is_f16 = (op->dst_dtype == FTQ_DTYPE_F16);
    const size_t elem_sz = is_f16 ? sizeof(uint16_t) : sizeof(float);
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(out_cols) * elem_sz)
        : ptrdiff_t(op->dst_row_stride_bytes);
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, elem_sz, out_cols, out_rows);
    if (st != FTQ_OK) return reject(st);
    const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(elem_sz));
    if (stride_elems_64 > uint64_t(UINT32_MAX)) return reject(FTQ_ERROR_BAD_SHAPE);
    size_t dst_span = 0u;
    if (!compute_2d_span(out_rows, out_cols, elem_sz, eff_stride, &dst_span)) return reject(FTQ_ERROR_BAD_SHAPE);

    if (op->dst.handle != 0u) {
        WGPUBuffer b_dst = reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->dst.handle));
        if (!has_storage_usage(b_dst)) return reject(FTQ_ERROR_INVALID_ARG);
        if ((op->dst.offset & (elem_sz - 1u)) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
        if (check_tensor_overlap(w, b_dst)) return reject(FTQ_ERROR_INVALID_ARG);
        const uint64_t buf_sz = wgpuBufferGetSize(b_dst);
        if (op->dst.offset > buf_sz || dst_span > buf_sz - op->dst.offset || op->dst.size < dst_span) {
            return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
        }
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
        out_req->scratch_bytes = 0u;
        out_req->scratch_align = ctx->limits.minStorageBufferOffsetAlignment;
    }

    if (!execute) return FTQ_OK;
    if (op->dst.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    WGPUBuffer b_dst = reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->dst.handle));
    const uint32_t decode_flags = (keep_rot ? FTQ_DECODE_KEEP_ROTATED : 0u) | (padded ? FTQ_DECODE_PADDED : 0u);
    if (is_f16) {
        return encode_webgpu_decode_f16(
            ctx, w, enc, b_dst, static_cast<size_t>(op->dst.offset),
            static_cast<ptrdiff_t>(op->dst_row_stride_bytes), decode_flags);
    }
    return encode_webgpu_decode_f32(
        ctx, w, enc, b_dst, static_cast<size_t>(op->dst.offset),
        static_cast<ptrdiff_t>(op->dst_row_stride_bytes), decode_flags);
}

ftq_status webgpu_fwht128_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    const ftq_fwht128_op *op, ftq_op_requirements *out_req, bool execute) {
    if (!ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_WEBGPU_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_fwht128_op)), 4096u));
    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->reserved != 0u) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->padded_width == 0u || (op->padded_width & 127u) != 0u) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }
    if (op->data.handle == 0u && (op->data.offset != 0u || op->data.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->signs.handle == 0u && (op->signs.offset != 0u || op->signs.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    const bool is_f16 = (op->dtype == FTQ_DTYPE_F16);
    const size_t elem_bytes = is_f16 ? sizeof(uint16_t) : sizeof(float);
    if (op->batch > 0u) {
        const uint64_t total_elems = uint64_t(op->batch) * uint64_t(op->padded_width);
        if (total_elems > UINT64_MAX / elem_bytes) return reject(FTQ_ERROR_BAD_SHAPE);
        const uint64_t data_bytes = total_elems * elem_bytes;
        const uint64_t signs_bytes = uint64_t(op->padded_width / 8u);
        WGPUBuffer b_data = op->data.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->data.handle)) : nullptr;
        WGPUBuffer b_signs = op->signs.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->signs.handle)) : nullptr;
        if (b_data) {
            if (!has_storage_usage(b_data)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((op->data.offset & (elem_bytes - 1u)) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            const uint64_t sz = wgpuBufferGetSize(b_data);
            if (op->data.offset > sz || data_bytes > sz - op->data.offset || op->data.size < data_bytes) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
        if (b_signs) {
            if (!has_storage_usage(b_signs)) return reject(FTQ_ERROR_INVALID_ARG);
            const uint64_t sz = wgpuBufferGetSize(b_signs);
            if (op->signs.offset > sz || signs_bytes > sz - op->signs.offset || op->signs.size < signs_bytes) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = FTQ_PATH_F32;
        out_req->scratch_bytes = 0u;
        out_req->scratch_align = ctx->limits.minStorageBufferOffsetAlignment;
    }

    if (!execute) return FTQ_OK;
    if (op->batch > 0u && op->data.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    WGPUBuffer b_data = op->data.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->data.handle)) : nullptr;
    WGPUBuffer b_signs = op->signs.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->signs.handle)) : nullptr;
    if (is_f16) {
        return encode_webgpu_fwht128_batch_f16(
            ctx, enc, b_data, static_cast<size_t>(op->data.offset),
            op->batch, op->padded_width,
            b_signs, static_cast<size_t>(op->signs.offset), op->pre_sign);
    }
    return encode_webgpu_fwht128_batch_f32(
        ctx, enc, b_data, static_cast<size_t>(op->data.offset),
        op->batch, op->padded_width,
        b_signs, static_cast<size_t>(op->signs.offset), op->pre_sign);
}

} // namespace ftq_webgpu_internal
