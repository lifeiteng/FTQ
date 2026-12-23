// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Decode / dequant / FWHT entry points: async i8 dequant (cached per-row params), F16 decode, batched FWHT-128
// (F32 / F16), and the synchronous F32 decode and i8 dequant.
#include "ftq_metal_internal.hpp"

using namespace ftq_metal_internal;

namespace {
struct InflightClaimToken {
    std::shared_ptr<I8RowParamsCache> cache;
    Buffer buf = nil;
    InflightClaimToken() = default;
    InflightClaimToken(const InflightClaimToken &) = delete;
    InflightClaimToken &operator=(const InflightClaimToken &) = delete;
    ~InflightClaimToken() {
        if (cache) {
            std::lock_guard<std::mutex> lk(cache->mu);
            if (!cache->ready.load(std::memory_order_relaxed) && cache->buf == buf) {
                cache->inflight = false;
                cache->buf = nil;
            }
        }
    }
};

static bool encode_stored_matrix_decode_f32(const ftq_metal_ctx *c, Command cmd, const ftq_metal_tensor *w, Buffer out) {
    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16u;
    [e setComputePipelineState:w->decode_f32_stored];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:out offset:0 atIndex:4];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:5];
    dispatch_end(e, enc_owned, (tiles + 7u) / 8u, w->pr / 16u, 128u);
    return true;
}

static bool encode_rot_in_matrix_decode_f32(const ftq_metal_ctx *c, Command cmd, const ftq_metal_tensor *w, Buffer out) {
    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16u;
    [e setComputePipelineState:w->decode_f32_rot_in];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
    [e setBuffer:out offset:0 atIndex:5];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:6];
    dispatch_end(e, enc_owned, w->pc / 128u, w->pr / 16u, 128u);
    return true;
}
} // namespace

static Buffer prepare_i8_row_params_async(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                         bool padded, ftq_status *out_err,
                                         bool *out_ran_gpu_precompute = nullptr) {
    if (out_ran_gpu_precompute) *out_ran_gpu_precompute = false;
    const std::shared_ptr<I8RowParamsCache> &cache = w->i8_params[padded ? 1 : 0];
    if (cache->ready.load(std::memory_order_acquire))
        return cache->buf;

    const size_t param_bytes = size_t(w->pr) * sizeof(I8RowParam);
    if (!param_bytes || param_bytes > c->device.maxBufferLength) {
        *out_err = FTQ_ERROR_OUT_OF_MEMORY;
        return nil;
    }
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t probed_rows = w->outSigns ? w->pr : w->fmt.rows;
    const uint32_t probed_cols = w->inSigns ? w->pc : w->fmt.cols;
    const bool unscanned_padded_ovf =
        padded && w->may_have_i8_grid_overflow && (out_rows > probed_rows || out_cols > probed_cols);
#else
    const bool unscanned_padded_ovf = false;
#endif

    /* Fast path: when every tile row is guaranteed overflow-safe INT8 grid (or verified overflow-free),
     * populate on CPU (~2 us, zero GPU wait). */
    if (w->i8_grid_mode == i8_grid_all_eligible && !w->has_actual_i8_overflow && !unscanned_padded_ovf) {
        std::lock_guard<std::mutex> guard(cache->mu);
        if (cache->ready.load(std::memory_order_relaxed))
            return cache->buf;
        Buffer pbuf = [c->device newBufferWithLength:param_bytes options:MTLResourceStorageModeShared];
        if (!pbuf) {
            *out_err = FTQ_ERROR_OUT_OF_MEMORY;
            return nil;
        }
        const auto *rscales = static_cast<const float *>(w->scales.contents);
        auto *dst = static_cast<I8RowParam *>(pbuf.contents);
        for (uint32_t r = 0; r < out_rows; ++r) {
            const float rs = rscales[r];
            dst[r] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        }
        cache->buf = pbuf;
        cache->ready.store(true, std::memory_order_release);
        return cache->buf;
    }

    /* Otherwise encode precompute pass directly into caller's MTLCommandBuffer (zero commit/wait blocking). */
    Buffer target = nil;
    std::shared_ptr<InflightClaimToken> claim;
    {
        std::lock_guard<std::mutex> guard(cache->mu);
        if (cache->ready.load(std::memory_order_relaxed))
            return cache->buf;
        if (!cache->inflight) {
            Buffer pbuf = [c->device newBufferWithLength:param_bytes options:MTLResourceStorageModePrivate];
            if (!pbuf) {
                *out_err = FTQ_ERROR_OUT_OF_MEMORY;
                return nil;
            }
            try {
                claim = std::shared_ptr<InflightClaimToken>(new (std::nothrow) InflightClaimToken());
            } catch (...) {
                claim.reset();
            }
            if (!claim) {
                *out_err = FTQ_ERROR_OUT_OF_MEMORY;
                return nil;
            }
            claim->cache = cache;
            claim->buf = pbuf;
            cache->buf = pbuf;
            cache->inflight = true;
            target = pbuf;
        }
    }
    if (!target) {
        target = checkout_scratch(c, cmd, param_bytes);
        if (!target) {
            *out_err = FTQ_ERROR_OUT_OF_MEMORY;
            return nil;
        }
    }

    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
    if (!e) {
        *out_err = FTQ_ERROR_BACKEND;
        return nil;
    }
    const bool check_ovf = (w->i8_grid_mode == i8_grid_mixed)
                               ? w->may_have_i8_grid_overflow
                               : (w->has_actual_i8_overflow || unscanned_padded_ovf);
    uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, 0u};
    uint32_t flags[2] = {uint32_t(w->i8_grid_mode), check_ovf ? 1u : 0u};
    [e setComputePipelineState:w->precompute_i8_row_params];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:w->tile_row_i8_grid_eligible offset:0 atIndex:4];
    [e setBuffer:target offset:0 atIndex:5];
    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
    [e setBytes:flags length:sizeof(flags) atIndex:7];
    dispatch_end(e, enc_owned, w->pr / 16u, 1u, 256u);
    if (out_ran_gpu_precompute) *out_ran_gpu_precompute = true;

    if (claim) {
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            std::lock_guard<std::mutex> lk(claim->cache->mu);
            if (claim->cache->buf == claim->buf) {
                if (cb.status == MTLCommandBufferStatusCompleted) {
                    claim->cache->ready.store(true, std::memory_order_release);
                } else {
                    claim->cache->buf = nil;
                }
                claim->cache->inflight = false;
            }
        }];
    }
    return target;
}

static ftq_status encode_dequant_i8_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                          Command cmd,
                                          void *mtl_buf_q8, size_t off_q8,
                                          ptrdiff_t dst_row_stride_bytes,
                                          void *mtl_buf_scales, size_t off_scales,
                                          uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !cmd || !mtl_buf_q8 || !mtl_buf_scales)
        return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    if ((uint64_t)dst_row_stride_bytes > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    size_t q8_span = 0, sc_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(int8_t), dst_row_stride_bytes, &q8_span) ||
        !ftq_internal::safe_mul_size((size_t)out_rows, sizeof(float), &sc_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)mtl_buf_q8;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)mtl_buf_scales;
        if (cmd.device != c->device || bq.device != c->device || bs.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_scales & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bq, c->device, off_q8, q8_span, 1u) ||
            !check_mtl_span(bs, c->device, off_scales, sc_span, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (bq == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_q8, (uint64_t)q8_span,
                                                          (uint64_t)off_scales, (uint64_t)sc_span))
            return FTQ_ERROR_INVALID_ARG;
        ftq_status err = FTQ_OK;
        bool ran_gpu_precompute = false;
        Buffer params = prepare_i8_row_params_async(c, w, cmd, padded, &err, &ran_gpu_precompute);
        if (!params) return err;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        if (ran_gpu_precompute) stage_barrier(e, enc_conc, params);
        uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, (uint32_t)dst_row_stride_bytes};
        [e setComputePipelineState:w->decode_i8_with_params];
        [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
        [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
        [e setBuffer:w->lut32 offset:0 atIndex:2];
        [e setBuffer:params offset:0 atIndex:3];
        [e setBuffer:bq offset:off_q8 atIndex:4];
        [e setBuffer:bs offset:off_scales atIndex:5];
        [e setBytes:cfg length:sizeof(cfg) atIndex:6];
        dispatch_end(e, enc_owned, (w->pc / 16u + 7u) / 8u, w->pr / 16u, 128u);
        return FTQ_OK;
    }
}

static ftq_status encode_decode_f16_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                           Command cmd,
                                           void *mtl_buf_f16, size_t off_f16,
                                           ptrdiff_t dst_row_stride_bytes,
                                           uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !cmd || !mtl_buf_f16)
        return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = (uint64_t)(dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t));
    if (stride_elems_64 > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t stride_elems = (uint32_t)stride_elems_64;
    size_t f16_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(uint16_t), dst_row_stride_bytes, &f16_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        id<MTLBuffer> bf = (__bridge id<MTLBuffer>)mtl_buf_f16;
        if (cmd.device != c->device || bf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if ((off_f16 & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bf, c->device, off_f16, f16_span, 2u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (w->is_row_tile) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            RowTileCfg rcfg{};
            rcfg.rows = out_rows;
            rcfg.cols = out_cols;
            rcfg.pc = w->pc;
            rcfg.nc = w->row_tile_nc;
            rcfg.fb = w->row_tile_fb;
            rcfg.tile_bytes = w->row_tile_bytes;
            rcfg.fine_delta = w->row_tile_delta;
            rcfg.lut_shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u;
            rcfg.lut_mask = w->lutEntries - 1u;
            rcfg.rot_in = (!keep_rot && w->inSigns) ? 1u : 0u;
            rcfg.dst_stride_elems = stride_elems;
            [e setComputePipelineState:c->decodeRow128F16];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->lut32 offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:3];
            [e setBuffer:bf offset:off_f16 atIndex:4];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:5];
            dispatch_end(e, enc_owned, w->pc / FTQ_ROW_TILE_COLS, (out_rows + 7u) / 8u, 256u);
            return FTQ_OK;
        }
        if (keep_rot || (!w->inSigns && !w->outSigns)) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            uint32_t tiles = w->pc / 16u;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_stored];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bf offset:off_f16 atIndex:4];
            [e setBytes:cfg length:sizeof(cfg) atIndex:5];
            dispatch_end(e, enc_owned, (tiles + 7u) / 8u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        if (w->inSigns && !w->outSigns) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            uint32_t tiles = w->pc / 16u;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_rot_in];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
            [e setBuffer:bf offset:off_f16 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            dispatch_end(e, enc_owned, w->pc / 128u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        size_t elements = size_t(w->pr) * w->pc;
        Buffer a_T = (elements <= c->device.maxBufferLength / 4u)
                         ? checkout_scratch(c, cmd, elements * 4u)
                         : nil;
        if (!a_T) return FTQ_ERROR_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        {
            uint32_t dims[2] = {w->pc / 16u, w->pr};
            if (w->inSigns) {
                [e setComputePipelineState:w->decode_f32_rot_in_T];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
                [e setBuffer:a_T offset:0 atIndex:5];
                [e setBytes:dims length:sizeof(dims) atIndex:6];
            } else {
                [e setComputePipelineState:w->decode_f32_stored_T];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:a_T offset:0 atIndex:4];
                [e setBytes:dims length:sizeof(dims) atIndex:5];
            }
            [e dispatchThreadgroups:MTLSizeMake((dims[0] + 7u) / 8u, w->pr / 16u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        stage_barrier(e, enc_conc, a_T);
        uint32_t cfg[4] = {w->pc, out_rows, out_cols, stride_elems};
        uint32_t pr = w->pr;
        [e setComputePipelineState:c->fwhtColsFromTToF16];
        [e setBuffer:a_T offset:0 atIndex:0];
        [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
        [e setBuffer:bf offset:off_f16 atIndex:2];
        [e setBytes:cfg length:sizeof(cfg) atIndex:3];
        [e setBytes:&pr length:sizeof(pr) atIndex:4];
        dispatch_end(e, enc_owned, w->pr / 128u, (w->pc + 31u) / 32u, 128u);
        return FTQ_OK;
    }
}

static ftq_status encode_fwht128_batch_impl(ftq_metal_ctx *c, Command cmd,
                                           void *mtl_buf_data, size_t off_data,
                                           uint32_t batch, uint32_t padded_width,
                                           void *mtl_buf_signs, size_t off_signs,
                                           int pre_sign, size_t elem_bytes, Pipeline pipe) {
    if (!c || !cmd || !mtl_buf_data)
        return FTQ_ERROR_INVALID_ARG;
    if (batch == 0u || padded_width == 0u || (padded_width & 127u) != 0u)
        return FTQ_ERROR_BAD_SHAPE;
    if (!mtl_buf_signs && off_signs != 0u)
        return FTQ_ERROR_INVALID_ARG;
    size_t total_elems = 0u, data_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)padded_width, &total_elems) ||
        !ftq_internal::safe_mul_size(total_elems, elem_bytes, &data_bytes))
        return FTQ_ERROR_BAD_SHAPE;
    if ((off_data & (elem_bytes - 1u)) != 0u)
        return FTQ_ERROR_BAD_ALIGNMENT;
    @autoreleasepool {
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_data;
        id<MTLBuffer> bs = mtl_buf_signs ? (__bridge id<MTLBuffer>)mtl_buf_signs : nil;
        if (cmd.device != c->device || bd.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if (!check_mtl_span(bd, c->device, off_data, data_bytes, elem_bytes))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        const size_t sign_bytes = (size_t)(padded_width / 8u);
        if (bs) {
            if (bs.device != c->device)
                return FTQ_ERROR_INVALID_ARG;
            if (!check_mtl_span(bs, c->device, off_signs, sign_bytes, 1u))
                return FTQ_ERROR_BUFFER_TOO_SMALL;
            if (bd == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_data, (uint64_t)data_bytes,
                                                              (uint64_t)off_signs, (uint64_t)sign_bytes))
                return FTQ_ERROR_INVALID_ARG;
        }
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e)
            return FTQ_ERROR_BACKEND;
        uint32_t blocks_per_line = padded_width / 128u;
        uint32_t flags = (pre_sign ? 1u : 0u) | (bs ? 2u : 0u);
        uint32_t cfg[4] = {1u, padded_width, flags, batch};
        [e setComputePipelineState:pipe];
        [e setBuffer:bd offset:off_data atIndex:0];
        [e setBuffer:(bs ? bs : bd) offset:(bs ? off_signs : off_data) atIndex:1];
        [e setBytes:cfg length:sizeof(cfg) atIndex:2];
        [e setBytes:&blocks_per_line length:sizeof(blocks_per_line) atIndex:3];
        if (batch == 1u) {
            dispatch_end(e, enc_owned, (blocks_per_line + 7u) / 8u, 1u, 256u);
        } else {
            dispatch_end(e, enc_owned, blocks_per_line, size_t((uint64_t(batch) + 7u) / 8u), 256u);
        }
        return FTQ_OK;
    }
}

static ftq_status encode_decode_f32_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                           Command cmd,
                                           void *mtl_buf_f32, size_t off_f32,
                                           ptrdiff_t dst_row_stride_bytes,
                                           uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !cmd || !mtl_buf_f32)
        return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded   = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    const uint32_t out_rows = padded ? (w->is_row_tile ? w->fmt.rows : w->pr) : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(float), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = (uint64_t)(dst_row_stride_bytes / (ptrdiff_t)sizeof(float));
    if (stride_elems_64 > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t stride_elems = (uint32_t)stride_elems_64;
    size_t f32_span = 0u;
    if (!compute_2d_span(out_rows, out_cols, sizeof(float), dst_row_stride_bytes, &f32_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_f32;
        if (cmd.device != c->device || bd.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if ((off_f32 & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bd, c->device, off_f32, f32_span, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if ((bd == w->payload && ftq_internal::byte_ranges_overlap((uint64_t)off_f32, (uint64_t)f32_span,
                                                                   (uint64_t)w->payload_offset_bytes,
                                                                   (uint64_t)w->packed_payload_bytes)) ||
            (bd == w->scales && ftq_internal::byte_ranges_overlap((uint64_t)off_f32, (uint64_t)f32_span,
                                                                  0ull, (uint64_t)w->scales.length)) ||
            (w->inSigns && bd == w->inSigns && ftq_internal::byte_ranges_overlap(
                (uint64_t)off_f32, (uint64_t)f32_span, (uint64_t)w->inSignsOffset, (uint64_t)(w->pc / 8u))) ||
            (w->outSigns && bd == w->outSigns && ftq_internal::byte_ranges_overlap(
                (uint64_t)off_f32, (uint64_t)f32_span, (uint64_t)w->outSignsOffset, (uint64_t)(w->pr / 8u)))) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (w->is_row_tile) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            RowTileCfg rcfg{};
            rcfg.rows = out_rows;
            rcfg.cols = out_cols;
            rcfg.pc = w->pc;
            rcfg.nc = w->row_tile_nc;
            rcfg.fb = w->row_tile_fb;
            rcfg.tile_bytes = w->row_tile_bytes;
            rcfg.fine_delta = w->row_tile_delta;
            rcfg.lut_shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u;
            rcfg.lut_mask = w->lutEntries - 1u;
            rcfg.rot_in = (!keep_rot && w->inSigns) ? 1u : 0u;
            rcfg.dst_stride_elems = stride_elems;
            [e setComputePipelineState:c->decodeRow128F32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->lut32 offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:3];
            [e setBuffer:bd offset:off_f32 atIndex:4];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:5];
            dispatch_end(e, enc_owned, w->pc / FTQ_ROW_TILE_COLS, (out_rows + 7u) / 8u, 256u);
            return FTQ_OK;
        }

        size_t elements = 0u, scratch_bytes = 0u;
        if (!ftq_internal::safe_mul_size((size_t)w->pr, (size_t)w->pc, &elements) ||
            !ftq_internal::safe_mul_size(elements, sizeof(float), &scratch_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        Buffer a = (scratch_bytes <= c->device.maxBufferLength) ? checkout_scratch(c, cmd, scratch_bytes) : nil;
        if (!a) return FTQ_ERROR_OUT_OF_MEMORY;
        bool ok = (!keep_rot && w->inSigns) ? encode_rot_in_matrix_decode_f32(c, cmd, w, a)
                                            : encode_stored_matrix_decode_f32(c, cmd, w, a);
        if (!ok) return FTQ_ERROR_BACKEND;

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        stage_barrier(e, enc_conc, a);
        if (!keep_rot && w->outSigns) {
            uint32_t pc = w->pc;
            [e setComputePipelineState:c->fwhtColsF32];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
            [e setBytes:&pc length:sizeof(pc) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 128u, (w->pc + 31u) / 32u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            stage_barrier(e, enc_conc, a);
        }
        uint32_t dims[2] = {out_cols, out_rows};
        uint64_t strides[2] = {(uint64_t)w->pc, (uint64_t)stride_elems};
        [e setComputePipelineState:c->f32Copy2d];
        [e setBuffer:a offset:0 atIndex:0];
        [e setBuffer:bd offset:off_f32 atIndex:1];
        [e setBytes:dims length:sizeof(dims) atIndex:2];
        [e setBytes:strides length:sizeof(strides) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((out_cols + 15u) / 16u, (out_rows + 15u) / 16u, 1u)
          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

static ftq_status encode_get_rows_f32_impl(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                           Command cmd,
                                           void *mtl_buf_row_ids, size_t off_row_ids,
                                           uint32_t n_rows,
                                           void *mtl_buf_dst, size_t off_dst,
                                           ptrdiff_t dst_row_stride_bytes) {
    if (!c || !w || w->owner != c || !cmd) return FTQ_ERROR_INVALID_ARG;
    if (!w->is_row_tile && w->outSigns) return FTQ_ERROR_UNSUPPORTED;
    if (n_rows == 0u) return FTQ_OK;
    if (!mtl_buf_row_ids || !mtl_buf_dst) return FTQ_ERROR_INVALID_ARG;
    const ptrdiff_t eff_stride = (dst_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
        : dst_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), w->fmt.cols, n_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(sizeof(float)));
    if (stride_elems_64 > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    size_t ids_span = 0u, dst_span = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_rows), sizeof(int32_t), &ids_span) ||
        !compute_2d_span(n_rows, w->fmt.cols, sizeof(float), eff_stride, &dst_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)mtl_buf_row_ids;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_dst;
        if (cmd.device != c->device || bi.device != c->device || bd.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_row_ids & 3u) != 0u || (off_dst & 3u) != 0u)
            return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bi, c->device, off_row_ids, ids_span, 4u) ||
            !check_mtl_span(bd, c->device, off_dst, dst_span, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (bi == bd && ftq_internal::byte_ranges_overlap((uint64_t)off_row_ids, (uint64_t)ids_span,
                                                          (uint64_t)off_dst, (uint64_t)dst_span))
            return FTQ_ERROR_INVALID_ARG;
        if ((bd == w->payload && ftq_internal::byte_ranges_overlap((uint64_t)off_dst, (uint64_t)dst_span,
                                                                   (uint64_t)w->payload_offset_bytes,
                                                                   (uint64_t)w->packed_payload_bytes)) ||
            (bd == w->scales && ftq_internal::byte_ranges_overlap((uint64_t)off_dst, (uint64_t)dst_span,
                                                                  0ull, (uint64_t)w->scales.length)) ||
            (w->inSigns && bd == w->inSigns && ftq_internal::byte_ranges_overlap(
                (uint64_t)off_dst, (uint64_t)dst_span, (uint64_t)w->inSignsOffset, (uint64_t)(w->pc / 8u)))) {
            return FTQ_ERROR_INVALID_ARG;
        }

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;

        RowTileCfg rcfg{};
        rcfg.rows = w->fmt.rows;
        rcfg.cols = w->fmt.cols;
        rcfg.pc = w->pc;
        rcfg.nc = w->row_tile_nc;
        rcfg.fb = w->row_tile_fb;
        rcfg.tile_bytes = w->row_tile_bytes;
        rcfg.fine_delta = w->row_tile_delta;
        rcfg.lut_shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u;
        rcfg.lut_mask = w->lutEntries - 1u;
        rcfg.rot_in = w->inSigns ? 1u : 0u;
        rcfg.dst_stride_elems = uint32_t(stride_elems_64);
        rcfg.n_rows_gather = n_rows;

        const size_t y_groups = (size_t(n_rows) + 7u) / 8u;
        if (w->is_row_tile) {
            [e setComputePipelineState:c->getRowsRow128F32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->lut32 offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:3];
            [e setBuffer:bi offset:off_row_ids atIndex:4];
            [e setBuffer:bd offset:off_dst atIndex:5];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:6];
            dispatch_end(e, enc_owned, w->pc / FTQ_ROW_TILE_COLS, y_groups, 256u);
        } else {
            [e setComputePipelineState:c->getRowsTile16F32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:4];
            [e setBuffer:bi offset:off_row_ids atIndex:5];
            [e setBuffer:bd offset:off_dst atIndex:6];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:7];
            dispatch_end(e, enc_owned, (w->pc + 127u) / 128u, y_groups, 256u);
        }
        return FTQ_OK;
    }
}

namespace ftq_metal_internal {

static PtDenseCfg make_pt_dense_cfg(const ftq_metal_tensor *w, uint32_t batch, uint32_t pad_k, uint32_t aux) {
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

static inline bool pt_dst_overlaps_weight(const ftq_metal_tensor *w, Buffer bd, size_t off, size_t span) {
    if (!w || !bd) return false;
    if (bd == w->payload &&
        ftq_internal::byte_ranges_overlap(off, span, w->payload_offset_bytes, w->packed_payload_bytes)) {
        return true;
    }
    if (bd == w->pt.raw_scales &&
        ftq_internal::byte_ranges_overlap(off, span, w->pt.scales_offset_bytes, w->pt.scales_bytes)) {
        return true;
    }
    return false;
}

ftq_status metal_pt_validate_decode_desc(const ftq_metal_tensor *w, const ftq_decode_op *op,
                                         ptrdiff_t *out_eff_stride, uint32_t *out_stride_elems,
                                         size_t *out_dst_span, size_t *out_sc_span) {
    if (!w || !w->pt.is_pt || !op) return FTQ_ERROR_INVALID_ARG;
    if (op->domain != FTQ_DOMAIN_LOGICAL && op->domain != FTQ_DOMAIN_STORED) return FTQ_ERROR_INVALID_ARG;
    if (op->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->tile_row_end != 0u && op->tile_row_begin > op->tile_row_end) return FTQ_ERROR_INVALID_ARG;
    if (op->tile_row_begin != 0u || (op->tile_row_end != 0u && op->tile_row_end != w->fmt.rows)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t out_rows = w->fmt.rows;
    const uint32_t out_cols = w->fmt.cols;

    if (op->dst_dtype == FTQ_DTYPE_I8) {
        if (op->domain != FTQ_DOMAIN_STORED || !metal_pt_is_decode_i8_safe(w)) return FTQ_ERROR_UNSUPPORTED;
        const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
            ? ptrdiff_t(size_t(out_cols) * sizeof(int8_t))
            : ptrdiff_t(op->dst_row_stride_bytes);
        ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(int8_t), out_cols, out_rows);
        if (st != FTQ_OK) return st;
        if (uint64_t(eff_stride) > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
        size_t dst_span = 0u, sc_span = 0u;
        if (!compute_2d_span(out_rows, out_cols, sizeof(int8_t), eff_stride, &dst_span) ||
            !ftq_internal::safe_mul_size(size_t(out_rows), sizeof(float), &sc_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (out_eff_stride) *out_eff_stride = eff_stride;
        if (out_stride_elems) *out_stride_elems = uint32_t(eff_stride);
        if (out_dst_span) *out_dst_span = dst_span;
        if (out_sc_span) *out_sc_span = sc_span;
        return FTQ_OK;
    }

    if (op->dst_scales.handle != 0u || op->dst_scales.offset != 0u || op->dst_scales.size != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F32) ? sizeof(float) : sizeof(uint16_t);
    const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(out_cols) * elem_sz)
        : ptrdiff_t(op->dst_row_stride_bytes);
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, elem_sz, out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems = uint64_t(eff_stride) / elem_sz;
    if (stride_elems > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    size_t dst_span = 0u;
    if (!compute_2d_span(out_rows, out_cols, elem_sz, eff_stride, &dst_span)) return FTQ_ERROR_BAD_SHAPE;
    if (out_eff_stride) *out_eff_stride = eff_stride;
    if (out_stride_elems) *out_stride_elems = uint32_t(stride_elems);
    if (out_dst_span) *out_dst_span = dst_span;
    if (out_sc_span) *out_sc_span = 0u;
    return FTQ_OK;
}

static ftq_status encode_pt_decode_exec(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                        const ftq_decode_op *op) {
    ptrdiff_t eff_stride = 0;
    uint32_t stride_elems = 0u;
    size_t dst_span = 0u, sc_span = 0u;
    ftq_status st = metal_pt_validate_decode_desc(w, op, &eff_stride, &stride_elems, &dst_span, &sc_span);
    if (st != FTQ_OK) return st;
    const uint32_t out_rows = w->fmt.rows;
    const uint32_t out_cols = w->fmt.cols;

    @autoreleasepool {
        if (op->dst_dtype == FTQ_DTYPE_I8) {
            st = check_mtl_ftq_buf(op->dst, c->device, dst_span, 1u);
            if (st != FTQ_OK) return st;
            st = check_mtl_ftq_buf(op->dst_scales, c->device, sc_span, 4u);
            if (st != FTQ_OK) return st;
            Buffer bq = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->dst.handle;
            Buffer bs = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->dst_scales.handle;
            if (bq == bs && ftq_internal::byte_ranges_overlap(op->dst.offset, dst_span, op->dst_scales.offset, sc_span)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (pt_dst_overlaps_weight(w, bq, size_t(op->dst.offset), dst_span) ||
                pt_dst_overlaps_weight(w, bs, size_t(op->dst_scales.offset), sc_span)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            PtDenseCfg cfg = make_pt_dense_cfg(w, 0u, out_cols, stride_elems);
            [e setComputePipelineState:c->ptDecodeI8];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
            [e setBuffer:bq offset:size_t(op->dst.offset) atIndex:2];
            [e setBuffer:bs offset:size_t(op->dst_scales.offset) atIndex:3];
            [e setBytes:&cfg length:sizeof(cfg) atIndex:4];
            dispatch_end(e, enc_owned, out_rows, 1u, 256u);
            return FTQ_OK;
        }

        const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F32) ? sizeof(float) : sizeof(uint16_t);
        st = check_mtl_ftq_buf(op->dst, c->device, dst_span, elem_sz);
        if (st != FTQ_OK) return st;
        Buffer bd = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->dst.handle;
        if (pt_dst_overlaps_weight(w, bd, size_t(op->dst.offset), dst_span)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        PtDenseCfg cfg = make_pt_dense_cfg(w, 0u, out_cols, stride_elems);
        [e setComputePipelineState:(op->dst_dtype == FTQ_DTYPE_F32 ? c->ptDecodeF32 : c->ptDecodeF16)];
        [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
        [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
        [e setBuffer:bd offset:size_t(op->dst.offset) atIndex:2];
        [e setBytes:&cfg length:sizeof(cfg) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(out_cols) + 15ull) / 16ull),
                                            NSUInteger((uint64_t(out_rows) + 15ull) / 16ull), 1u)
          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

ftq_status metal_get_rows_exec(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                               const ftq_get_rows_op *op) {
    if (!c || !w || w->owner != c || !cmd || !op) return FTQ_ERROR_INVALID_ARG;
    if (op->dst_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
    if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((op->flags & FTQ_GET_ROWS_STRICT_OOB) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->status.handle != 0u || op->status.offset != 0u || op->status.size != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    if (op->n_rows == 0u) return FTQ_OK;
    const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
        : ptrdiff_t(op->dst_row_stride_bytes);
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), w->fmt.cols, op->n_rows);
    if (st != FTQ_OK) return st;
    size_t ids_span = 0u, dst_span = 0u;
    if (!ftq_internal::safe_mul_size(size_t(op->n_rows), sizeof(int32_t), &ids_span) ||
        !compute_2d_span(op->n_rows, w->fmt.cols, sizeof(float), eff_stride, &dst_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    st = check_mtl_ftq_buf(op->row_ids, c->device, ids_span, 4u);
    if (st != FTQ_OK) return st;
    st = check_mtl_ftq_buf(op->dst, c->device, dst_span, 4u);
    if (st != FTQ_OK) return st;
    if (w->pt.is_pt) {
        @autoreleasepool {
            const uint64_t stride_elems = uint64_t(eff_stride) / sizeof(float);
            if (stride_elems > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
            Buffer bi = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->row_ids.handle;
            Buffer bd = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->dst.handle;
            if (bi == bd && ftq_internal::byte_ranges_overlap(op->row_ids.offset, ids_span, op->dst.offset, dst_span)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (pt_dst_overlaps_weight(w, bd, size_t(op->dst.offset), dst_span)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            PtDenseCfg cfg = make_pt_dense_cfg(w, op->n_rows, w->fmt.cols, uint32_t(stride_elems));
            [e setComputePipelineState:c->ptGetRowsF32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->pt.raw_scales offset:w->pt.scales_offset_bytes atIndex:1];
            [e setBuffer:bi offset:size_t(op->row_ids.offset) atIndex:2];
            [e setBuffer:bd offset:size_t(op->dst.offset) atIndex:3];
            [e setBytes:&cfg length:sizeof(cfg) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(NSUInteger((uint64_t(w->fmt.cols) + 15ull) / 16ull),
                                                NSUInteger((uint64_t(op->n_rows) + 15ull) / 16ull), 1u)
              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }
    }
    return encode_get_rows_f32_impl(
        c, w, cmd,
        (void *)(uintptr_t)op->row_ids.handle, (size_t)op->row_ids.offset,
        op->n_rows,
        (void *)(uintptr_t)op->dst.handle, (size_t)op->dst.offset,
        (ptrdiff_t)op->dst_row_stride_bytes);
}

ftq_status metal_decode_exec(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                             const ftq_decode_op *op) {
    if (!c || !w || w->owner != c || !cmd || !op) return FTQ_ERROR_INVALID_ARG;
    if (w->pt.is_pt) return encode_pt_decode_exec(c, w, cmd, op);
    if (op->domain != FTQ_DOMAIN_LOGICAL && op->domain != FTQ_DOMAIN_STORED) return FTQ_ERROR_INVALID_ARG;
    if ((op->flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->tile_row_end != 0u && op->tile_row_begin > op->tile_row_end) return FTQ_ERROR_INVALID_ARG;
    const uint32_t expected_tile_rows = w->is_row_tile ? w->fmt.rows : (w->pr / 16u);
    if (op->tile_row_begin != 0u || (op->tile_row_end != 0u && op->tile_row_end != expected_tile_rows)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;

    const bool keep_rot = (op->domain == FTQ_DOMAIN_STORED) || ((op->flags & FTQ_DECODE_KEEP_ROTATED) != 0u);
    const bool padded   = (op->flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const uint32_t decode_flags = (keep_rot ? FTQ_DECODE_KEEP_ROTATED : 0u) | (padded ? FTQ_DECODE_PADDED : 0u);

    if (op->dst_dtype == FTQ_DTYPE_I8) {
        if (op->domain != FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;
        const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
            ? ptrdiff_t(size_t(out_cols) * sizeof(int8_t))
            : ptrdiff_t(op->dst_row_stride_bytes);
        ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(int8_t), out_cols, out_rows);
        if (st != FTQ_OK) return st;
        size_t dst_span = 0u, sc_span = 0u;
        if (!compute_2d_span(out_rows, out_cols, sizeof(int8_t), eff_stride, &dst_span) ||
            !ftq_internal::safe_mul_size(size_t(out_rows), sizeof(float), &sc_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        st = check_mtl_ftq_buf(op->dst, c->device, dst_span, 1u);
        if (st != FTQ_OK) return st;
        st = check_mtl_ftq_buf(op->dst_scales, c->device, sc_span, 4u);
        if (st != FTQ_OK) return st;
        return encode_dequant_i8_impl(
            c, w, cmd,
            (void *)(uintptr_t)op->dst.handle, (size_t)op->dst.offset, eff_stride,
            (void *)(uintptr_t)op->dst_scales.handle, (size_t)op->dst_scales.offset,
            decode_flags);
    }

    if (op->dst_scales.handle != 0u || op->dst_scales.offset != 0u || op->dst_scales.size != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (op->dst_dtype == FTQ_DTYPE_F16) {
        const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
            ? ptrdiff_t(size_t(out_cols) * sizeof(uint16_t))
            : ptrdiff_t(op->dst_row_stride_bytes);
        ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(uint16_t), out_cols, out_rows);
        if (st != FTQ_OK) return st;
        size_t dst_span = 0u;
        if (!compute_2d_span(out_rows, out_cols, sizeof(uint16_t), eff_stride, &dst_span)) return FTQ_ERROR_BAD_SHAPE;
        st = check_mtl_ftq_buf(op->dst, c->device, dst_span, 2u);
        if (st != FTQ_OK) return st;
        return encode_decode_f16_impl(
            c, w, cmd,
            (void *)(uintptr_t)op->dst.handle, (size_t)op->dst.offset, eff_stride, decode_flags);
    }
    if (op->dst_dtype == FTQ_DTYPE_F32) {
        const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
            ? ptrdiff_t(size_t(out_cols) * sizeof(float))
            : ptrdiff_t(op->dst_row_stride_bytes);
        ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), out_cols, out_rows);
        if (st != FTQ_OK) return st;
        size_t dst_span = 0u;
        if (!compute_2d_span(out_rows, out_cols, sizeof(float), eff_stride, &dst_span)) return FTQ_ERROR_BAD_SHAPE;
        st = check_mtl_ftq_buf(op->dst, c->device, dst_span, 4u);
        if (st != FTQ_OK) return st;
        return encode_decode_f32_impl(
            c, w, cmd,
            (void *)(uintptr_t)op->dst.handle, (size_t)op->dst.offset, eff_stride, decode_flags);
    }
    return FTQ_ERROR_UNSUPPORTED;
}

ftq_status metal_fwht128_exec(ftq_metal_ctx *c, Command cmd, const ftq_fwht128_op *op) {
    if (!c || !cmd || !op) return FTQ_ERROR_INVALID_ARG;
    if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (op->batch == 0u) return FTQ_OK;
    const size_t elem_bytes = (op->dtype == FTQ_DTYPE_F32) ? sizeof(float) : sizeof(uint16_t);
    size_t n_elems = 0u, data_span = 0u;
    if (!ftq_internal::safe_mul_size(size_t(op->batch), size_t(op->padded_width), &n_elems) ||
        !ftq_internal::safe_mul_size(n_elems, elem_bytes, &data_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    ftq_status st = check_mtl_ftq_buf(op->data, c->device, data_span, elem_bytes);
    if (st != FTQ_OK) return st;
    st = check_mtl_ftq_buf(op->signs, c->device, size_t(op->padded_width / 8u), 1u, true);
    if (st != FTQ_OK) return st;
    Pipeline pipe = (op->dtype == FTQ_DTYPE_F32) ? c->fwht : c->fwht16;
    return encode_fwht128_batch_impl(
        c, cmd,
        (void *)(uintptr_t)op->data.handle, (size_t)op->data.offset,
        op->batch, op->padded_width,
        (void *)(uintptr_t)op->signs.handle, (size_t)op->signs.offset,
        op->pre_sign, elem_bytes, pipe);
}

} // namespace ftq_metal_internal
