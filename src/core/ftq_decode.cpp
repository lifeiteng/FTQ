// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include "ftq_batch.hpp"
#include "ftq_passthrough.hpp"
#include "ftq_backend_vtable.h"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64))
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace ftq_internal {

/* ---------- Bit-Exact Scalar Reference Tile Decoder ---------- */
void decode_tile_f32_scalar(const uint8_t *tile_bytes, uint32_t nc, uint32_t fb,
                            float fine_delta, const PairLutF32 &lut,
                            const float row_scales[16], float *dst, ptrdiff_t dst_stride_floats,
                            uint32_t valid_rows, uint32_t valid_cols) {
    const uint32_t coarse_words_n = nc >> 1;
    uint32_t cw[32];
    for (uint32_t w = 0; w < coarse_words_n; w++) cw[w] = load_le32(tile_bytes + 4u * w);

    const uint8_t *fine_base = tile_bytes + 4u * coarse_words_n;
    const float fhalf = fb ? (float)((1u << fb) - 1u) * 0.5f : 0.0f;

    for (uint32_t r = 0; r < valid_rows; r++) {
        const float sc = row_scales[r];
        uint8_t u[16];
        if (fb) ftq_unpack_fine_row16(fine_base, r, fb, u);
        float *out_row = dst + (ptrdiff_t)r * dst_stride_floats;

        if (nc == 32u) {
            /* Tail-biting fast path for nc == 32 (2, 3, 4, 5, 6, 7, 8 bpw): zero branch, 1 word/row! */
            uint32_t prev_lo = cw[(r - 1u) & 15u] & 0xFFFFu;
            uint64_t bits = ((uint64_t)prev_lo << 32) | (uint64_t)cw[r];
            for (uint32_t i = 0; i < 8u; i++) {
                uint16_t s = (uint16_t)((bits >> (28u - 4u * i)) & 0xFFFFu);
                float v0, v1;
                ftq_emit_pair_f32(lut, s, v0, v1);
                if (fb) {
                    v0 += fine_delta * ((float)u[2u * i]      - fhalf);
                    v1 += fine_delta * ((float)u[2u * i + 1u] - fhalf);
                }
                uint32_t c0 = 2u * i;
                if (c0 < valid_cols) out_row[c0] = v0 * sc;
                if (c0 + 1u < valid_cols) out_row[c0 + 1u] = v1 * sc;
            }
        } else {
            for (uint32_t i = 0; i < 8u; i++) {
                uint32_t j = r * 8u + i;
                uint16_t s = ftq_extract_state_tb(cw, ftq_pair_end_bit(j, nc), nc);
                float v0, v1;
                ftq_emit_pair_f32(lut, s, v0, v1);
                if (fb) {
                    v0 += fine_delta * ((float)u[2u * i]      - fhalf);
                    v1 += fine_delta * ((float)u[2u * i + 1u] - fhalf);
                }
                uint32_t c0 = 2u * i;
                if (c0 < valid_cols) out_row[c0] = v0 * sc;
                if (c0 + 1u < valid_cols) out_row[c0 + 1u] = v1 * sc;
            }
        }
    }
}

/* ---------- Scalar Fused GEMV for One 16-Row Tile-Row (Algebraic Split-Dot!) ---------- */
void gemv_tile_row_f32_scalar(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                              uint32_t nc, uint32_t fb, float fine_delta,
                              const PairLutF32 &lut, const float row_scales[16],
                              const float *x, float y_out[16], uint32_t valid_rows) {
    const uint32_t coarse_words_n = nc >> 1;
    const uint32_t tile_bytes = 4u * (coarse_words_n + 8u * fb);
    const float fhalf = fb ? (float)((1u << fb) - 1u) * 0.5f : 0.0f;

    float acc_c[16] = {0};
    float acc_f[16] = {0};

    for (uint32_t tc = 0; tc < tiles_per_row; tc++) {
        const uint8_t *tb = tile_row_bytes + (size_t)tc * tile_bytes;
        const float *xp = x + (size_t)tc * 16u;
        uint32_t cw[32];
        for (uint32_t w = 0; w < coarse_words_n; w++) cw[w] = load_le32(tb + 4u * w);
        const uint8_t *fine_base = tb + 4u * coarse_words_n;

        for (uint32_t r = 0; r < valid_rows; r++) {
            float sc = 0.0f;
            if (nc == 32u) {
                uint32_t prev_lo = cw[(r - 1u) & 15u] & 0xFFFFu;
                uint64_t bits = ((uint64_t)prev_lo << 32) | (uint64_t)cw[r];
                for (uint32_t i = 0; i < 8u; i++) {
                    uint16_t s = (uint16_t)((bits >> (28u - 4u * i)) & 0xFFFFu);
                    float v0, v1;
                    ftq_emit_pair_f32(lut, s, v0, v1);
                    sc += v0 * xp[2u * i] + v1 * xp[2u * i + 1u];
                }
            } else {
                for (uint32_t i = 0; i < 8u; i++) {
                    uint16_t s = ftq_extract_state_tb(cw, ftq_pair_end_bit(r * 8u + i, nc), nc);
                    float v0, v1;
                    ftq_emit_pair_f32(lut, s, v0, v1);
                    sc += v0 * xp[2u * i] + v1 * xp[2u * i + 1u];
                }
            }
            acc_c[r] += sc;

            if (fb) {
                uint8_t u[16];
                ftq_unpack_fine_row16(fine_base, r, fb, u);
                float sf = 0.0f;
                for (uint32_t c = 0; c < 16u; c++) sf += ((float)u[c] - fhalf) * xp[c];
                acc_f[r] += sf;
            }
        }
    }

    for (uint32_t r = 0; r < valid_rows; r++) {
        float tot = acc_c[r];
        if (fb) tot += fine_delta * acc_f[r];
        y_out[r] = tot * row_scales[r];
    }
}

/* ---------- Runtime CPU ISA Dispatch ---------- */
static uint32_t detect_x86_features() {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t feats = FTQ_CPU_SCALAR;
    uint32_t ecx = 0;
#  if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 1);
    ecx = (uint32_t)info[2];
#  else
    uint32_t eax = 0, ebx = 0, edx = 0;
    __cpuid(1, eax, ebx, ecx, edx);
#  endif
    bool osxsave = (ecx & (1u << 27)) != 0u;
    bool avx     = (ecx & (1u << 28)) != 0u;
    bool fma     = (ecx & (1u << 12)) != 0u;
    bool f16c    = (ecx & (1u << 29)) != 0u;
    if (f16c) feats |= FTQ_CPU_F16C;
    if (osxsave && avx) {
        uint64_t xcr0 = 0;
#  if defined(_MSC_VER)
        xcr0 = _xgetbv(0);
#  else
        uint32_t xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        xcr0 = ((uint64_t)xhi << 32) | xlo;
#  endif
        bool os_ymm = (xcr0 & 0x6u) == 0x6u;
        bool os_zmm = (xcr0 & 0xE6u) == 0xE6u;
        if (os_ymm) {
            uint32_t e7b = 0;
#  if defined(_MSC_VER)
            int info7[4];
            __cpuidex(info7, 7, 0);
            e7b = (uint32_t)info7[1];
#  else
            uint32_t e7a = 0, e7c = 0, e7d = 0;
            __cpuid_count(7, 0, e7a, e7b, e7c, e7d);
#  endif
            if ((e7b & (1u << 5)) && (e7b & (1u << 8)) && fma) feats |= FTQ_CPU_AVX2;
            if (os_zmm && (e7b & (1u << 16)) && (e7b & (1u << 17)) && (e7b & (1u << 30)) && (e7b & (1u << 31))) {
                feats |= FTQ_CPU_AVX512;
            }
        }
    }
    return feats;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return FTQ_CPU_SCALAR | FTQ_CPU_NEON;
#else
    return FTQ_CPU_SCALAR;
#endif
}

static KernelTable init_kernel_table() {
    KernelTable kt{};
    kt.isa_bits         = FTQ_CPU_SCALAR;
    kt.decode_tile_f32  = decode_tile_f32_scalar;
    kt.gemm_panel = batch_panel;
    kt.gemv_tile_row_f32 = gemv_tile_row_f32_scalar;
    kt.fwht128_f32      = fwht128_f32_scalar;

    uint32_t hw = detect_x86_features();
#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(FTQ_HAVE_NEON)
    if (hw & FTQ_CPU_NEON) register_neon_kernels(kt);
#  endif
#elif defined(__x86_64__) || defined(_M_X64)
#  if defined(FTQ_HAVE_AVX2)
    if (hw & FTQ_CPU_AVX2) register_avx2_kernels(kt);
#  endif
#  if defined(FTQ_HAVE_AVX512)
    if (hw & FTQ_CPU_AVX512) register_avx512_kernels(kt);
#  endif
#endif
    (void)hw;
    return kt;
}

const KernelTable &get_kernels() {
    static const KernelTable table = init_kernel_table();
    return table;
}

#if defined(FTQ_HAVE_NEON)
void gemm_tile_row_f32_neon(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                            float delta, const PairLutF32 &lut, const float *scales,
                            uint32_t n_batch, const float *const *x_ptrs,
                            float *const *y_ptrs, uint32_t rows);
#endif

} // namespace ftq_internal

/* ========================================================================= */
/* Public Decode / Dequant / GEMV / GEMM C APIs                              */
/* ========================================================================= */

namespace {

inline void run_pfor(const ftq_exec *ex, ftq_task_fn fn, void *ctx, uint32_t n_items) {
    if (n_items == 0u) return;
    if (ex && ex->pfor && n_items > 1u) {
        ex->pfor(ex->pfor_ctx, fn, ctx, n_items);
    } else {
        fn(ctx, 0u, n_items, 0u);
    }
}

struct TileRowInfo {
    uint64_t byte_offset;
    uint8_t  nc;
    uint8_t  fine_bits;
    uint32_t tile_bytes;
    float    fine_delta;
};

TileRowInfo get_tile_row_info(const ftq_tensor *t, uint32_t tr, uint32_t tiles_per_row) {
    TileRowInfo info{};
    ftq_rate_spec rs{};
    if (t->fmt.flags & FTQ_FLAG_VAR_RATE) {
        const ftq_row_meta &rm = t->row_meta[tr];
        ftq_rate_info(rm.rate_q3, &rs);
        info.byte_offset = rm.byte_offset;
        info.fine_delta  = (rm.fine_delta > 0.0f) ? rm.fine_delta : rs.default_delta;
        info.tile_bytes  = rs.tile_bytes;
    } else {
        ftq_rate_info(t->fmt.rate_q3, &rs);
        const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
        info.tile_bytes  = row_tile ? (2u * uint32_t(t->fmt.rate_q3)) : rs.tile_bytes;
        info.byte_offset = (uint64_t)tr * (uint64_t)tiles_per_row * info.tile_bytes;
        info.fine_delta  = (t->fmt.fine_delta > 0.0f) ? t->fmt.fine_delta : rs.default_delta;
    }
    info.nc = rs.nc;
    info.fine_bits = rs.fine_bits;
    return info;
}

static inline void decode_row128_tile_f32(const uint8_t *tile_bytes, uint32_t nc, uint32_t fb, float fine_delta,
                                          const ftq_internal::PairLutF32 &lut, float row_scale,
                                          float *dst, uint32_t valid_cols) {
    const float fcenter = fb ? (0.5f * (float)((1u << fb) - 1u)) : 0.0f;
    const uint8_t *fine_base = tile_bytes + nc;
    uint8_t urow[16];
    for (uint32_t g = 0; g < 8u; g++) {
        uint32_t c0 = g * 16u;
        if (c0 >= valid_cols) break;
        if (fb) ftq_internal::ftq_unpack_fine_group16<8u>(fine_base, g, fb, urow);
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t col = c0 + 2u * i;
            if (col >= valid_cols) break;
            uint32_t j = g * 8u + i;
            uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
            uint16_t state = ftq_internal::ftq_extract_state_row128(tile_bytes, end_b, nc);
            float w0, w1;
            ftq_internal::ftq_emit_pair_f32(lut, state, w0, w1);
            if (fb) {
                w0 += fine_delta * ((float)urow[2u * i + 0u] - fcenter);
                w1 += fine_delta * ((float)urow[2u * i + 1u] - fcenter);
            }
            dst[col] = w0 * row_scale;
            if (col + 1u < valid_cols) dst[col + 1u] = w1 * row_scale;
        }
    }
}

struct DecodeCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    uint32_t tr_begin;
    uint32_t pr, pc, tiles_per_row;
    float *dst;
    ptrdiff_t dst_stride_floats;
    bool unrotate_in;
    bool decode_full_padded;
    bool row_tile;
};

void decode_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<DecodeCtx *>(vctx);
    if (c->row_tile) {
        const uint32_t decode_cols = c->decode_full_padded ? c->pc : c->t->fmt.cols;
        for (uint32_t idx = begin; idx < end; idx++) {
            uint32_t row = c->tr_begin + idx;
            TileRowInfo ri = get_tile_row_info(c->t, row, c->tiles_per_row);
            float scale = ftq_internal::load_row_scale(c->t, row);
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            float *row_dst = c->dst + (ptrdiff_t)(row - c->tr_begin) * c->dst_stride_floats;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * FTQ_ROW_TILE_COLS;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_ROW_TILE_COLS <= decode_cols) ? FTQ_ROW_TILE_COLS : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                decode_row128_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes, ri.nc, ri.fine_bits,
                                       ri.fine_delta, *c->lut, scale, row_dst + col0, vcols);
            }
            if (c->unrotate_in) {
                c->kt->fwht128_f32(row_dst, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        }
        return;
    }
    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t valid_rows = (row0 + 16u <= c->t->fmt.rows) ? 16u
                            : (row0 < c->t->fmt.rows ? (c->t->fmt.rows - row0) : 0u);
        uint32_t decode_rows = c->decode_full_padded ? 16u : valid_rows;
        if (decode_rows == 0u) continue;

        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);

        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
        float *row_dst = c->dst + (ptrdiff_t)(tr - c->tr_begin) * 16 * c->dst_stride_floats;

        for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
            uint32_t col0 = tc * FTQ_TILE_DIM;
            uint32_t vcols = c->decode_full_padded ? 16u
                           : ((col0 + 16u <= c->t->fmt.cols) ? 16u
                              : (col0 < c->t->fmt.cols ? (c->t->fmt.cols - col0) : 0u));
            if (vcols == 0u) continue;
            c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                   ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                   row_dst + col0, c->dst_stride_floats, decode_rows, vcols);
        }
        if (c->unrotate_in) {
            /* Inverse of R_in = H_128 diag(s_in): apply H_128 then diag(s_in) -> pre_sign = 0! */
            for (uint32_t r = 0; r < decode_rows; r++) {
                c->kt->fwht128_f32(row_dst + (ptrdiff_t)r * c->dst_stride_floats,
                                   c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        }
    }
}

struct DecodeRotOutBlkCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    uint32_t tr_begin;
    uint32_t n_cb;
    uint32_t tiles_per_row;
    uint32_t out_rows;
    uint32_t out_cols;
    bool unrotate_in;
    float *dst_f32;
    ptrdiff_t dst_stride_floats;
    uint16_t *dst_u16;
    ptrdiff_t dst_stride_u16;
    float *worker_scratch;
    uint32_t n_workers;
};

void decode_rot_out_blk_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<DecodeRotOutBlkCtx *>(vctx);
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;
    float *blk_buf = c->worker_scratch + (size_t)wid * (FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK);

    for (uint32_t item = begin; item < end; item++) {
        const uint32_t rb = item / c->n_cb;
        const uint32_t cb = item % c->n_cb;
        const uint32_t tr_blk = c->tr_begin + rb * 8u;
        const uint32_t tc_blk = cb * 8u;
        const uint32_t n_tc = (c->tiles_per_row - tc_blk < 8u) ? (c->tiles_per_row - tc_blk) : 8u;
        const uint32_t blk_cols = n_tc * FTQ_TILE_DIM;

        for (uint32_t lt = 0; lt < 8u; lt++) {
            const uint32_t tr = tr_blk + lt;
            const uint32_t row0 = tr * FTQ_TILE_DIM;
            const TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
            float scales[16];
            for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);

            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            float *dst_tr = blk_buf + (size_t)lt * FTQ_TILE_DIM * blk_cols;
            for (uint32_t tc = 0; tc < n_tc; tc++) {
                c->kt->decode_tile_f32(tr_ptr + (size_t)(tc_blk + tc) * ri.tile_bytes,
                                       ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                       dst_tr + (size_t)tc * FTQ_TILE_DIM, (ptrdiff_t)blk_cols, 16u, 16u);
            }
            if (c->unrotate_in) {
                const uint8_t *s_in = c->t->signs_in ? (c->t->signs_in + (tc_blk * FTQ_TILE_DIM) / 8u) : nullptr;
                for (uint32_t r = 0; r < 16u; r++) {
                    c->kt->fwht128_f32(dst_tr + (size_t)r * blk_cols, 1u, s_in, 0);
                }
            }
        }

        const uint8_t *s_out = c->t->signs_out ? (c->t->signs_out + (tr_blk * FTQ_TILE_DIM) / 8u) : nullptr;
        if (c->kt->fwht128_cols_f32) {
            c->kt->fwht128_cols_f32(blk_buf, 1u, 0u, blk_cols, blk_cols, s_out, 0);
        } else {
            float col[FTQ_FWHT_BLOCK];
            for (uint32_t col_idx = 0; col_idx < blk_cols; col_idx++) {
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) col[i] = blk_buf[(size_t)i * blk_cols + col_idx];
                c->kt->fwht128_f32(col, 1u, s_out, 0);
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) blk_buf[(size_t)i * blk_cols + col_idx] = col[i];
            }
        }

        const uint32_t out_row_base = (tr_blk - c->tr_begin) * FTQ_TILE_DIM;
        const uint32_t col0 = tc_blk * FTQ_TILE_DIM;
        if (out_row_base >= c->out_rows || col0 >= c->out_cols) continue;
        const uint32_t max_r = (c->out_rows - out_row_base < FTQ_FWHT_BLOCK) ? (c->out_rows - out_row_base) : FTQ_FWHT_BLOCK;
        const uint32_t vcols = (c->out_cols - col0 < blk_cols) ? (c->out_cols - col0) : blk_cols;
        if (c->dst_f32) {
            const size_t row_bytes = (size_t)vcols * sizeof(float);
            for (uint32_t r = 0; r < max_r; r++) {
                std::memcpy(c->dst_f32 + (ptrdiff_t)(out_row_base + r) * c->dst_stride_floats + col0,
                            blk_buf + (size_t)r * blk_cols, row_bytes);
            }
        } else {
            for (uint32_t r = 0; r < max_r; r++) {
                const float *src_r = blk_buf + (size_t)r * blk_cols;
                uint16_t *out_r = c->dst_u16 + (ptrdiff_t)(out_row_base + r) * c->dst_stride_u16 + col0;
                if (c->kt->f32_to_f16_row) {
                    c->kt->f32_to_f16_row(src_r, out_r, vcols);
                } else {
                    for (uint32_t col = 0; col < vcols; col++) out_r[col] = ftq_internal::fp32_to_fp16(src_r[col]);
                }
            }
        }
    }
}

static ftq_status run_decode_rot_out_fused(const ftq_tensor *t, const ftq_internal::PairLutF32 *pre_lut,
                                           const ftq_internal::KernelTable &kt,
                                           uint32_t tile_row_begin, uint32_t tile_row_end,
                                           uint32_t pc, uint32_t out_rows, uint32_t out_cols,
                                           bool unrotate_in, float *dst_f32, ptrdiff_t dst_stride_floats,
                                           uint16_t *dst_u16, ptrdiff_t dst_stride_u16,
                                           const ftq_exec *exec) {
    if ((tile_row_begin % 8u) != 0u || (tile_row_end % 8u) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (out_rows == 0u || out_cols == 0u) return FTQ_OK;

    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
    constexpr size_t kBlkElems = (size_t)FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK;
    size_t tot_elems = 0, need_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)nw, kBlkElems, &tot_elems) ||
        !ftq_internal::safe_mul_size(tot_elems, sizeof(float), &need_bytes))
        return FTQ_ERROR_BAD_SHAPE;

    float *scratch = nullptr;
    bool own_scratch = false;
    if (exec && exec->ws && exec->ws_bytes >= need_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
        scratch = static_cast<float *>(exec->ws);
    } else {
        scratch = static_cast<float *>(std::malloc(need_bytes));
        if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
        own_scratch = true;
    }

    ftq_internal::PairLutF32 local_lut{};
    DecodeRotOutBlkCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    if (pre_lut) {
        ctx.lut = pre_lut;
    } else {
        ftq_internal::resolve_lut_f32(t, local_lut);
        ctx.lut = &local_lut;
    }
    ctx.tr_begin = tile_row_begin;
    ctx.tiles_per_row = pc / FTQ_TILE_DIM;
    ctx.n_cb = (ctx.tiles_per_row + 7u) / 8u;
    ctx.out_rows = out_rows;
    ctx.out_cols = out_cols;
    ctx.unrotate_in = unrotate_in;
    ctx.dst_f32 = dst_f32;
    ctx.dst_stride_floats = dst_stride_floats;
    ctx.dst_u16 = dst_u16;
    ctx.dst_stride_u16 = dst_stride_u16;
    ctx.worker_scratch = scratch;
    ctx.n_workers = nw;

    const uint32_t n_rb = (tile_row_end - tile_row_begin) / 8u;
    run_pfor(exec, decode_rot_out_blk_task, &ctx, n_rb * ctx.n_cb);
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

struct CopyF32RowsCtx {
    const float *src;
    float *dst;
    uint32_t src_stride;
    ptrdiff_t dst_stride;
    uint32_t nrows;
    uint32_t ncols;
    uint32_t rows_per_item;
};

void copy_f32_rows_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<CopyF32RowsCtx *>(vctx);
    uint32_t r0 = begin * c->rows_per_item;
    uint32_t r1 = end * c->rows_per_item;
    if (r0 >= c->nrows) return;
    if (r1 > c->nrows) r1 = c->nrows;
    size_t row_bytes = (size_t)c->ncols * sizeof(float);
    for (uint32_t r = r0; r < r1; r++) {
        std::memcpy(c->dst + (ptrdiff_t)r * c->dst_stride, c->src + (size_t)r * c->src_stride, row_bytes);
    }
}

struct DecodeF16DirectCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    uint32_t tr_begin;
    uint32_t pc, tiles_per_row;
    uint32_t out_rows, out_cols;
    uint16_t *dst;
    ptrdiff_t dst_stride_u16;
    bool unrotate_in;
    bool decode_full_cols;
    bool row_tile;
    float *worker_scratch;
    uint32_t n_workers;
};

void decode_f16_direct_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<DecodeF16DirectCtx *>(vctx);
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;
    float *tr_buf = c->worker_scratch + (size_t)wid * (c->row_tile ? 1u : FTQ_TILE_DIM) * c->pc;
    const uint32_t total_out = c->out_rows;
    const uint32_t row_origin = c->tr_begin * (c->row_tile ? 1u : FTQ_TILE_DIM);

    if (c->row_tile) {
        const uint32_t decode_cols = c->decode_full_cols ? c->pc : c->out_cols;
        for (uint32_t idx = begin; idx < end; idx++) {
            uint32_t row = c->tr_begin + idx;
            if (row >= row_origin + total_out) continue;
            uint32_t out_r = row - row_origin;
            TileRowInfo ri = get_tile_row_info(c->t, row, c->tiles_per_row);
            float scale = ftq_internal::load_row_scale(c->t, row);
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * FTQ_ROW_TILE_COLS;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_ROW_TILE_COLS <= decode_cols) ? FTQ_ROW_TILE_COLS : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                decode_row128_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes, ri.nc, ri.fine_bits,
                                       ri.fine_delta, *c->lut, scale, tr_buf + col0, vcols);
            }
            if (c->unrotate_in) {
                c->kt->fwht128_f32(tr_buf, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
            uint16_t *out_r_ptr = c->dst + (ptrdiff_t)out_r * c->dst_stride_u16;
            if (c->kt->f32_to_f16_row) {
                c->kt->f32_to_f16_row(tr_buf, out_r_ptr, c->out_cols);
            } else {
                for (uint32_t col = 0; col < c->out_cols; col++) out_r_ptr[col] = ftq_internal::fp32_to_fp16(tr_buf[col]);
            }
        }
        return;
    }

    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        if (row0 >= row_origin + total_out) continue;
        uint32_t out_r0 = row0 - row_origin;
        uint32_t valid_rows = (total_out - out_r0 < FTQ_TILE_DIM) ? (total_out - out_r0) : FTQ_TILE_DIM;
        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < valid_rows; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
        for (uint32_t r = valid_rows; r < 16u; r++) scales[r] = 0.0f;

        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
        for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
            uint32_t col0 = tc * FTQ_TILE_DIM;
            uint32_t vcols = c->decode_full_cols
                                 ? 16u
                                 : ((col0 + 16u <= c->out_cols) ? 16u
                                                                : (col0 < c->out_cols ? (c->out_cols - col0) : 0u));
            if (vcols == 0u) continue;
            c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                   ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                   tr_buf + col0, (ptrdiff_t)c->pc, valid_rows, vcols);
        }
        if (c->unrotate_in) {
            for (uint32_t r = 0; r < valid_rows; r++) {
                c->kt->fwht128_f32(tr_buf + (size_t)r * c->pc, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        }
        for (uint32_t r = 0; r < valid_rows; r++) {
            uint16_t *out_r = c->dst + (ptrdiff_t)(out_r0 + r) * c->dst_stride_u16;
            const float *src_r = tr_buf + (size_t)r * c->pc;
            if (c->kt->f32_to_f16_row) {
                c->kt->f32_to_f16_row(src_r, out_r, c->out_cols);
            } else {
                for (uint32_t col = 0; col < c->out_cols; col++) out_r[col] = ftq_internal::fp32_to_fp16(src_r[col]);
            }
        }
    }
}

struct GemmCtx {
    const ftq_tensor *t;
    const ftq_internal::PairLutF32 *lut;
    const float *x;
    float *y;
    ptrdiff_t xs, ys;
    uint32_t first_tile, batch;
};

// Decode each 16x16 tile once. A transposed 16x128 panel fits in L1 and is shared by all inputs.
void gemm_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t) {
    const auto &c = *static_cast<const GemmCtx *>(vctx);
    const auto &kt = ftq_internal::get_kernels();
    const uint32_t tiles = c.t->fmt.cols / 16;
    alignas(64) float panel[128 * 16], tile[16 * 16];
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t tr = c.first_tile + i;
        const auto ri = get_tile_row_info(c.t, tr, tiles);
        const auto *data = c.t->payload + ri.byte_offset;
        float scales[16];
        for (unsigned r = 0; r < 16; ++r) scales[r] = ftq_internal::load_row_scale(c.t, tr * 16 + r);
        for (uint32_t tc = 0; tc < tiles; tc += 8) {
            const unsigned count = tiles - tc < 8 ? tiles - tc : 8;
            for (unsigned j = 0; j < count; ++j) {
                kt.decode_tile_f32(data + size_t(tc + j) * ri.tile_bytes, ri.nc, ri.fine_bits,
                                   ri.fine_delta, *c.lut, scales, tile, 16, 16, 16);
                for (unsigned k = 0; k < 16; ++k)
                    for (unsigned r = 0; r < 16; ++r) panel[(j * 16 + k) * 16 + r] = tile[r * 16 + k];
            }
            kt.gemm_panel(panel, count * 16, c.x + tc * 16, c.xs, c.y + i * 16, c.ys,
                          tc == 0, c.batch);
        }
    }
}

struct GemvCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    uint32_t tr_begin;
    uint32_t row_begin;
    uint32_t row_end;
    uint32_t pr, pc, tiles_per_row;
    const float *x_rot;
    float *y_out_slice;
    bool keep_padded_rows;
};

void gemv_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<GemvCtx *>(vctx);
    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t r_start = 0u;
        uint32_t vrows = 16u;
        if (!c->keep_padded_rows) {
            if (row0 + 16u <= c->row_begin || row0 >= c->row_end) continue;
            r_start = (row0 < c->row_begin) ? (c->row_begin - row0) : 0u;
            uint32_t lim = (row0 + 16u <= c->row_end) ? 16u : (c->row_end - row0);
            if (lim <= r_start) continue;
            vrows = lim;
        }
        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
        float y16[16] = {0};
        c->kt->gemv_tile_row_f32(c->t->payload + ri.byte_offset, c->tiles_per_row,
                                 ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                 c->x_rot, y16, vrows);
        if (c->keep_padded_rows) {
            float *dst = c->y_out_slice + (size_t)idx * FTQ_TILE_DIM;
            for (uint32_t r = 0; r < 16u; r++) dst[r] = y16[r];
        } else {
            for (uint32_t r = r_start; r < vrows; r++) {
                c->y_out_slice[(row0 + r) - c->row_begin] = y16[r];
            }
        }
    }
}

} // namespace

extern "C" {

FTQ_API uint32_t ftq_cpu_features(void) {
    return ftq_internal::get_kernels().isa_bits;
}

FTQ_API ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt_in,
                                      const ftq_encode_opts *opts, uint32_t n_workers,
                                      size_t *out_bytes, size_t *out_align) {
    if (!fmt_in) return FTQ_ERROR_INVALID_ARG;
    ftq_format eff_fmt = *fmt_in;
    if (op == FTQ_OP_ENCODE &&
        eff_fmt.struct_size == FTQ1_WIRE_FORMAT_SIZE &&
        eff_fmt.abi_version == FTQ_ABI_VERSION) {
        ftq_format_resolve_lut(&eff_fmt);
    }
    const ftq_format *fmt = &eff_fmt;
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;
    if (!out_bytes || !out_align) return FTQ_ERROR_INVALID_ARG;
    if (n_workers == 0u) n_workers = 1u;

    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    *out_align = 64u;

    if (ftq_format_is_passthrough(fmt)) {
        if (op == FTQ_OP_ENCODE) return FTQ_ERROR_UNSUPPORTED;
        if (op == FTQ_OP_DECODE) {
            size_t need = 0u;
            if (!ftq_internal::safe_mul_size((size_t)fmt->cols, sizeof(float), &need)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            *out_bytes = need;
            return FTQ_OK;
        }
        if (op == FTQ_OP_LINEAR) {
            size_t rc = 0u, bytes = 0u, need = 0u;
            if (!ftq_internal::safe_add_size((size_t)fmt->cols, (size_t)fmt->rows, &rc) ||
                !ftq_internal::safe_mul_size(rc, sizeof(float), &bytes) ||
                !ftq_internal::safe_add_size(bytes, 128u, &need)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            *out_bytes = need;
            return FTQ_OK;
        }
        return FTQ_ERROR_INVALID_ARG;
    }

    if (op == FTQ_OP_DECODE) {
        /* Fused ROT_OUT uses n_workers * 128*128; decode_f16 direct uses n_workers * 16*pc;
         * unaligned padded ROT_IN decode_f32 uses pr * pc. */
        size_t need = 0, w_elems = 0, direct_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)n_workers, (size_t)FTQ_TILE_DIM * pc, &w_elems) ||
            !ftq_internal::safe_mul_size(w_elems, sizeof(float), &direct_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        need = direct_bytes;
        if (fmt->flags & FTQ_FLAG_ROT_OUT_128) {
            size_t rot_elems = 0, rot_bytes = 0;
            if (!ftq_internal::safe_mul_size((size_t)n_workers, (size_t)FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK, &rot_elems) ||
                !ftq_internal::safe_mul_size(rot_elems, sizeof(float), &rot_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (rot_bytes > need) need = rot_bytes;
        } else if ((fmt->flags & FTQ_FLAG_ROT_IN_128) && (pc > fmt->cols || pr > fmt->rows)) {
            size_t elems = 0, tmp_bytes = 0;
            if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &elems) ||
                !ftq_internal::safe_mul_size(elems, sizeof(float), &tmp_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (tmp_bytes > need) need = tmp_bytes;
        }
        *out_bytes = need;
        return FTQ_OK;
    }
    if (op == FTQ_OP_LINEAR) {
        if (fmt->flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
        size_t rc = 0, rc4 = 0, bytes = 0, need = 0;
        if (!ftq_internal::safe_add_size((size_t)pc, (size_t)pr, &rc) ||
            !ftq_internal::safe_mul_size(rc, 4u, &rc4) ||
            !ftq_internal::safe_mul_size(rc4, sizeof(float), &bytes) ||
            !ftq_internal::safe_add_size(bytes, 4u * 2u * sizeof(float *) + 128u, &need))
            return FTQ_ERROR_BAD_SHAPE;
        *out_bytes = need;
        return FTQ_OK;
    }
    if (op == FTQ_OP_ENCODE) {
        uint32_t qual = opts ? opts->quality : FTQ_QUALITY_EXACT;
        bool has_ldlq = opts && (opts->weight_kind == FTQ_WEIGHT_LDLQ);
        size_t per_worker = 0;
        if (qual == FTQ_QUALITY_EXACT || ftq_internal::closure_budget(qual)) {
            per_worker = ftq_internal::exact_worker_bytes(qual);
        } else if (qual > FTQ_QUALITY_FAST) {
            return FTQ_ERROR_INVALID_ARG;
        } else {
            size_t beam = (qual == FTQ_QUALITY_FAST) ? 512u : 2048u;
            per_worker = beam * (2u * sizeof(uint16_t) + 2u * sizeof(float) + 128u * sizeof(uint32_t) + 64u * 8u) + 4096u;
        }
        if (has_ldlq) {
            size_t ldlq_b = 0;
            if (!ftq_internal::safe_mul_size((size_t)16u * sizeof(float), (size_t)pc, &ldlq_b) ||
                !ftq_internal::safe_add_size(per_worker, ldlq_b + 64u, &per_worker))
                return FTQ_ERROR_BAD_SHAPE;
        }
        per_worker = (per_worker + 63u) & ~63ull;
        size_t elems = 0, w_bytes = 0, workers_bytes = 0, tmp = 0, total = 0;
        if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(float), &w_bytes) ||
            !ftq_internal::safe_mul_size((size_t)n_workers, per_worker, &workers_bytes) ||
            !ftq_internal::safe_add_size(w_bytes, workers_bytes, &tmp) ||
            !ftq_internal::safe_add_size(tmp, 4096u, &total))
            return FTQ_ERROR_BAD_SHAPE;
        *out_bytes = total;
        return FTQ_OK;
    }
    return FTQ_ERROR_INVALID_ARG;
}

} // extern "C"

namespace {

static ftq_status decode_f32_impl(const ftq_tensor *t, const ftq_internal::PairLutF32 *pre_lut,
                                  uint32_t tile_row_begin, uint32_t tile_row_end,
                                  float *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec,
                                  bool validate_tensor) {
    ftq_status st = validate_tensor ? ftq_tensor_validate(t) : (t ? FTQ_OK : FTQ_ERROR_INVALID_ARG);
    if (st != FTQ_OK) return st;
    if (!dst) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) return FTQ_ERROR_INVALID_ARG;

    bool keep_rot   = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    bool padded_out = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded_out && !keep_rot) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t tr_step = row_tile ? 1u : FTQ_TILE_DIM;
    uint32_t total_tr = pr / tr_step;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    uint32_t row0 = tile_row_begin * tr_step;
    uint32_t row1 = tile_row_end * tr_step;
    uint32_t out_rows = padded_out ? (row1 - row0)
                                   : ((row0 < t->fmt.rows) ? ((row1 < t->fmt.rows ? row1 : t->fmt.rows) - row0) : 0u);
    uint32_t out_cols = padded_out ? pc : t->fmt.cols;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(float), out_cols,
                                                 out_rows ? out_rows : 1u);
    if (st != FTQ_OK) return st;

    bool need_rot_in  = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u);
    bool need_rot_out = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u);

    const auto &kt = ftq_internal::get_kernels();
    if (need_rot_out) {
        return run_decode_rot_out_fused(t, pre_lut, kt, tile_row_begin, tile_row_end, pc, out_rows, out_cols,
                                        need_rot_in, dst, dst_row_stride_bytes / (ptrdiff_t)sizeof(float),
                                        nullptr, 0, exec);
    }

    ftq_internal::PairLutF32 local_lut{};
    DecodeCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    if (pre_lut) {
        ctx.lut = pre_lut;
    } else {
        ftq_internal::resolve_lut_f32(t, local_lut);
        ctx.lut = &local_lut;
    }
    ctx.tr_begin = tile_row_begin;
    ctx.pr = pr;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / (row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM);
    ctx.row_tile = row_tile;

    /* If padded_cols > cols (or padded_rows > rows) with input rotation, decode full tiles into temp buffer first */
    bool need_tmp = need_rot_in && (pc > t->fmt.cols || pr > t->fmt.rows);
    float *tmp_buf = nullptr;
    bool own_tmp = false;

    if (need_tmp) {
        uint32_t sub_rows = (tile_row_end - tile_row_begin) * tr_step;
        size_t sub_elems = 0, need_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)sub_rows, (size_t)pc, &sub_elems) ||
            !ftq_internal::safe_mul_size(sub_elems, sizeof(float), &need_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        if (exec && exec->ws && exec->ws_bytes >= need_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            tmp_buf = static_cast<float *>(exec->ws);
        } else {
            tmp_buf = static_cast<float *>(std::malloc(need_bytes));
            if (!tmp_buf) return FTQ_ERROR_OUT_OF_MEMORY;
            own_tmp = true;
        }
        ctx.dst = tmp_buf;
        ctx.dst_stride_floats = (ptrdiff_t)pc;
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_padded = true;
        run_pfor(exec, decode_tile_row_task, &ctx, tile_row_end - tile_row_begin);

        if (out_rows > 0u) {
            CopyF32RowsCtx cp{};
            cp.src = tmp_buf;
            cp.dst = dst;
            cp.src_stride = pc;
            cp.dst_stride = dst_row_stride_bytes / (ptrdiff_t)sizeof(float);
            cp.nrows = out_rows;
            cp.ncols = t->fmt.cols;
            cp.rows_per_item = 16u;
            run_pfor(exec, copy_f32_rows_task, &cp, (out_rows + cp.rows_per_item - 1u) / cp.rows_per_item);
        }
        if (own_tmp) std::free(tmp_buf);
    } else {
        ctx.dst = dst;
        ctx.dst_stride_floats = dst_row_stride_bytes / (ptrdiff_t)sizeof(float);
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_padded = need_rot_in || padded_out;
        run_pfor(exec, decode_tile_row_task, &ctx, tile_row_end - tile_row_begin);
    }
    return FTQ_OK;
}

static ftq_status decode_f16_impl(const ftq_tensor *t, const ftq_internal::PairLutF32 *pre_lut,
                                  uint32_t tile_row_begin, uint32_t tile_row_end,
                                  uint16_t *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec,
                                  bool validate_tensor) {
    ftq_status st = validate_tensor ? ftq_tensor_validate(t) : (t ? FTQ_OK : FTQ_ERROR_INVALID_ARG);
    if (st != FTQ_OK) return st;
    if (!dst) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) return FTQ_ERROR_INVALID_ARG;

    bool keep_rot   = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    bool padded_out = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded_out && !keep_rot) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t tr_step = row_tile ? 1u : FTQ_TILE_DIM;
    uint32_t total_tr = pr / tr_step;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    uint32_t row0 = tile_row_begin * tr_step;
    uint32_t row1 = tile_row_end * tr_step;
    uint32_t nrows = padded_out ? (row1 - row0)
                                : ((row0 < t->fmt.rows) ? ((row1 < t->fmt.rows ? row1 : t->fmt.rows) - row0) : 0u);
    uint32_t ncols = padded_out ? pc : t->fmt.cols;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), ncols,
                                                 nrows ? nrows : 1u);
    if (st != FTQ_OK) return st;
    if (nrows == 0u) return FTQ_OK;

    const bool need_rot_in  = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u);
    const bool need_rot_out = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u);
    const auto &kt = ftq_internal::get_kernels();
    const ptrdiff_t dstride_u16 = dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t);

    if (!need_rot_out) {
        const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
        size_t per_worker_elems = 0, tot_elems = 0, need_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)tr_step, (size_t)pc, &per_worker_elems) ||
            !ftq_internal::safe_mul_size((size_t)nw, per_worker_elems, &tot_elems) ||
            !ftq_internal::safe_mul_size(tot_elems, sizeof(float), &need_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        float *scratch = nullptr;
        bool own_scratch = false;
        if (exec && exec->ws && exec->ws_bytes >= need_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            scratch = static_cast<float *>(exec->ws);
        } else {
            scratch = static_cast<float *>(std::malloc(need_bytes));
            if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            own_scratch = true;
        }

        ftq_internal::PairLutF32 local_lut{};
        DecodeF16DirectCtx ctx{};
        ctx.t = t;
        ctx.kt = &kt;
        if (pre_lut) {
            ctx.lut = pre_lut;
        } else {
            ftq_internal::resolve_lut_f32(t, local_lut);
            ctx.lut = &local_lut;
        }
        ctx.tr_begin = tile_row_begin;
        ctx.pc = pc;
        ctx.tiles_per_row = pc / (row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM);
        ctx.out_rows = nrows;
        ctx.out_cols = ncols;
        ctx.dst = dst;
        ctx.dst_stride_u16 = dstride_u16;
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_cols = need_rot_in || padded_out;
        ctx.row_tile = row_tile;
        ctx.worker_scratch = scratch;
        ctx.n_workers = nw;

        run_pfor(exec, decode_f16_direct_tile_row_task, &ctx, tile_row_end - tile_row_begin);
        if (own_scratch) std::free(scratch);
        return FTQ_OK;
    }

    return run_decode_rot_out_fused(t, pre_lut, kt, tile_row_begin, tile_row_end, pc, nrows, ncols,
                                    need_rot_in, nullptr, 0, dst, dstride_u16, exec);
}

namespace {
struct DequantI8Ctx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut_f32;
    const int8_t *lut_a_i8;
    const int8_t *lut_b_i8;
    const uint8_t *e2m1_packed;
    uint32_t i8_shift;
    uint32_t i8_mask;
    uint32_t tr_begin;
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t pc;
    uint32_t tiles_per_row;
    int8_t *dst_q8;
    ptrdiff_t dst_row_stride_bytes;
    float *dst_row_scales;
    float *worker_scratch;       /* Pre-allocated [n_workers * 16 * out_cols] floats when absmax fallback needed */
    size_t worker_stride_floats; /* 16 * out_cols */
    uint32_t n_workers;
};

static void dequant_i8_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<DequantI8Ctx *>(vctx);
    const uint32_t cols = c->out_cols;
    const uint32_t rows = c->out_rows;
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;

    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        if (row0 >= rows) continue;
        uint32_t valid_rows = (rows - row0 < 16u) ? (rows - row0) : 16u;
        uint32_t out_row0 = idx * FTQ_TILE_DIM;
        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;

        int half_step = 0;
        bool tile_row_i8_grid_eligible = ftq_internal::is_tile_row_i8_grid_eligible(
            c->t->fmt.lut_kind, ri.fine_bits, ri.fine_delta, &half_step);
        uint16_t row_absmax_mask = tile_row_i8_grid_eligible ? 0u : (uint16_t)((1u << valid_rows) - 1u);

        if (tile_row_i8_grid_eligible) {
            for (uint32_t r = 0; r < valid_rows; r++) {
                c->dst_row_scales[out_row0 + r] = ftq_internal::load_row_scale(c->t, row0 + r) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
            }
            if (c->kt->dequant_i8_tile_row_grid) {
                c->kt->dequant_i8_tile_row_grid(
                    tr_ptr, c->tiles_per_row, ri.nc, ri.fine_bits, half_step,
                    c->lut_a_i8, c->lut_b_i8, c->i8_shift, c->i8_mask,
                    c->dst_q8 + (ptrdiff_t)out_row0 * c->dst_row_stride_bytes,
                    c->dst_row_stride_bytes, valid_rows, cols, &row_absmax_mask,
                    c->e2m1_packed);
            } else {
                const uint32_t coarse_words_n = ri.nc >> 1;
                const int Lf_m1 = (1 << ri.fine_bits) - 1;
                for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                    uint32_t col0 = tc * 16u;
                    if (col0 >= cols) break;
                    uint32_t valid_cols = (cols - col0 < 16u) ? (cols - col0) : 16u;
                    const uint8_t *tb = tr_ptr + (size_t)tc * ri.tile_bytes;
                    uint32_t cw[32];
                    for (uint32_t w = 0; w < coarse_words_n; w++) cw[w] = ftq_internal::load_le32(tb + 4u * w);
                    const uint8_t *fine_base = tb + 4u * coarse_words_n;
                    for (uint32_t r = 0; r < valid_rows; r++) {
                        uint8_t u[16];
                        if (ri.fine_bits) ftq_internal::ftq_unpack_fine_row16(fine_base, r, ri.fine_bits, u);
                        int8_t *out_r = c->dst_q8 + (ptrdiff_t)(out_row0 + r) * c->dst_row_stride_bytes + col0;
                        for (uint32_t i = 0; i < 8u; i++) {
                            uint16_t s = (ri.nc == 32u)
                                ? (uint16_t)(((((uint64_t)(cw[(r - 1u) & 15u] & 0xFFFFu) << 32) | (uint64_t)cw[r]) >> (28u - 4u * i)) & 0xFFFFu)
                                : ftq_internal::ftq_extract_state_tb(cw, ftq_internal::ftq_pair_end_bit(r * 8u + i, ri.nc), ri.nc);
                            uint32_t h = (uint32_t)s * FTQ_FIB_HASH;
                            uint32_t m = (h >> c->i8_shift) & c->i8_mask;
                            int64_t q0 = (h & 0x00008000u) ? -(int64_t)c->lut_a_i8[m] : (int64_t)c->lut_a_i8[m];
                            int64_t q1 = (h & 0x80000000u) ? -(int64_t)c->lut_b_i8[m] : (int64_t)c->lut_b_i8[m];
                            if (ri.fine_bits) {
                                q0 += (int64_t)(2 * (int)u[2u * i] - Lf_m1) * (int64_t)half_step;
                                q1 += (int64_t)(2 * (int)u[2u * i + 1u] - Lf_m1) * (int64_t)half_step;
                            }
                            if (2u * i < valid_cols) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                                if (q0 < -127 || q0 > 127) {
                                    row_absmax_mask |= (uint16_t)(1u << r);
                                    q0 = (q0 < -127) ? -127 : 127;
                                }
#else
                                if (q0 < -127) q0 = -127;
                                else if (q0 > 127) q0 = 127;
#endif
                                out_r[2u * i] = (int8_t)q0;
                            }
                            if (2u * i + 1u < valid_cols) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                                if (q1 < -127 || q1 > 127) {
                                    row_absmax_mask |= (uint16_t)(1u << r);
                                    q1 = (q1 < -127) ? -127 : 127;
                                }
#else
                                if (q1 < -127) q1 = -127;
                                else if (q1 > 127) q1 = 127;
#endif
                                out_r[2u * i + 1u] = (int8_t)q1;
                            }
                        }
                    }
                }
            }
#if !defined(FTQ_VERIFY_I8_OVERFLOW)
            /* Without runtime overflow verification, SIMD kernels may still flag out-of-range
             * codes, but scratch is not allocated for eligible tile-rows; keep clamped grid codes. */
            row_absmax_mask = 0u;
#endif
        }
        if (row_absmax_mask != 0u) {
            /* Per-row absmax requantization fallback (off-grid tile rows, or rows whose
             * coarse+fine grid sum exceeded [-127, 127]). */
            float scales[16];
            for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
            float *row_buf = c->worker_scratch + (size_t)wid * c->worker_stride_floats;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * 16u;
                if (col0 >= cols) break;
                uint32_t valid_cols = (cols - col0 < 16u) ? (cols - col0) : 16u;
                c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                       ri.nc, ri.fine_bits, ri.fine_delta, *c->lut_f32, scales,
                                       row_buf + col0, (ptrdiff_t)cols, valid_rows, valid_cols);
            }
            for (uint32_t r = 0; r < valid_rows; r++) {
                if ((row_absmax_mask & (uint16_t)(1u << r)) == 0u) continue;
                const float *row = row_buf + (size_t)r * cols;
                int8_t *out_r = c->dst_q8 + (ptrdiff_t)(out_row0 + r) * c->dst_row_stride_bytes;
                if (c->kt->quantize_row_absmax_i8) {
                    c->kt->quantize_row_absmax_i8(row, out_r, cols, &c->dst_row_scales[out_row0 + r]);
                } else {
                    float mx = 0.0f;
                    for (uint32_t col = 0; col < cols; col++) {
                        float a = std::fabs(row[col]);
                        if (a > mx) mx = a;
                    }
                    ftq_internal::quantize_row_absmax_i8_from_absmax_scalar(
                        row, out_r, cols, mx, &c->dst_row_scales[out_row0 + r]);
                }
            }
        }
    }
}
} // namespace

static ftq_status dequant_i8_impl(const ftq_tensor *t, const ftq_internal::PairLutF32 *pre_lut,
                                  uint32_t tile_row_begin, uint32_t tile_row_end,
                                  int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                  float *dst_row_scales, uint32_t decode_flags,
                                  const ftq_exec *exec, bool validate_tensor,
                                  const ftq_internal::ResolvedI8Lut *pre_i8_lut = nullptr) {
    ftq_status st = validate_tensor ? ftq_tensor_validate(t) : (t ? FTQ_OK : FTQ_ERROR_INVALID_ARG);
    if (st != FTQ_OK) return st;
    if (t->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (!dst_q8 || !dst_row_scales) return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t total_tr = pr / FTQ_TILE_DIM;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? pr : t->fmt.rows;
    const uint32_t out_cols = padded ? pc : t->fmt.cols;
    uint32_t row0 = tile_row_begin * FTQ_TILE_DIM;
    uint32_t row1 = tile_row_end * FTQ_TILE_DIM;
    uint32_t nrows = (row0 < out_rows) ? ((row1 < out_rows ? row1 : out_rows) - row0) : 0u;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), out_cols,
                                                 nrows ? nrows : 1u);
    if (st != FTQ_OK) return st;
    if (nrows == 0u) return FTQ_OK;

    const uint32_t tiles_per_row = pc / FTQ_TILE_DIM;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t max_lut_abs_i8 = (pre_i8_lut && pre_i8_lut->valid)
        ? pre_i8_lut->max_abs
        : ftq_internal::max_lut_abs_i8_from_raw(
              t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
#endif
    bool need_row_absmax_scratch = false;
    for (uint32_t tr = tile_row_begin; tr < tile_row_end; tr++) {
        TileRowInfo ri = get_tile_row_info(t, tr, tiles_per_row);
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        /* Preallocate scratch workspace only when a tile-row is not grid_safe (off_grid or potential [-127, 127] overflow). */
        if (ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, ri.fine_bits, ri.fine_delta, max_lut_abs_i8) !=
            ftq_internal::I8GridClass::grid_safe) {
            need_row_absmax_scratch = true;
            break;
        }
#else
        if (!ftq_internal::is_tile_row_i8_grid_eligible(
                t->fmt.lut_kind, ri.fine_bits, ri.fine_delta)) {
            need_row_absmax_scratch = true;
            break;
        }
#endif
    }

    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
    float *scratch = nullptr;
    bool own_scratch = false;
    size_t per_worker_floats = (size_t)FTQ_TILE_DIM * (size_t)out_cols;
    if (need_row_absmax_scratch) {
        size_t tot_floats = 0, tot_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)nw, per_worker_floats, &tot_floats) ||
            !ftq_internal::safe_mul_size(tot_floats, sizeof(float), &tot_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (exec && exec->ws && exec->ws_bytes >= tot_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            scratch = static_cast<float *>(exec->ws);
        } else {
            scratch = static_cast<float *>(std::malloc(tot_bytes));
            if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            own_scratch = true;
        }
    }

    int8_t local_lut_a[FTQ_LUT_MAX_ENTRIES];
    int8_t local_lut_b[FTQ_LUT_MAX_ENTRIES];
    ftq_internal::PairLutF32 local_lut_f32{};
    DequantI8Ctx ctx{};
    ctx.t = t;
    ctx.kt = &ftq_internal::get_kernels();
    if (ftq_internal::is_lut_e2m1(t->fmt.lut_kind)) {
        ctx.e2m1_packed = static_cast<const uint8_t *>(
            (t->fmt.flags & FTQ_FLAG_CUSTOM_LUT)
                ? t->lut
                : ftq_builtin_lut_resolve(t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version));
    }
    if (ftq_internal::is_lut_dyadic_i8_grid(t->fmt.lut_kind)) {
        if (pre_i8_lut && pre_i8_lut->valid) {
            ctx.lut_a_i8 = pre_i8_lut->a;
            ctx.lut_b_i8 = pre_i8_lut->b;
            ctx.i8_shift = pre_i8_lut->shift;
            ctx.i8_mask  = pre_i8_lut->mask;
        } else {
            ftq_internal::resolve_lut_i8(t, local_lut_a, local_lut_b, &ctx.i8_shift, &ctx.i8_mask);
            ctx.lut_a_i8 = local_lut_a;
            ctx.lut_b_i8 = local_lut_b;
        }
    }
    if (pre_lut) {
        ctx.lut_f32 = pre_lut;
    } else if (need_row_absmax_scratch) {
        ftq_internal::resolve_lut_f32(t, local_lut_f32);
        ctx.lut_f32 = &local_lut_f32;
    }
    ctx.tr_begin = tile_row_begin;
    ctx.out_rows = out_rows;
    ctx.out_cols = out_cols;
    ctx.pc = pc;
    ctx.tiles_per_row = tiles_per_row;
    ctx.dst_q8 = dst_q8;
    ctx.dst_row_stride_bytes = dst_row_stride_bytes;
    ctx.dst_row_scales = dst_row_scales;
    ctx.worker_scratch = scratch;
    ctx.worker_stride_floats = per_worker_floats;
    ctx.n_workers = nw;

    run_pfor(exec, dequant_i8_tile_row_task, &ctx, tile_row_end - tile_row_begin);
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

static ftq_status gemv_f32_range_validated(const ftq_tensor *t, const ftq_internal::PairLutF32 &lut,
                                            const float *x, float *y_slice,
                                            uint32_t row_begin, uint32_t row_end,
                                            bool x_already_rot_in, const ftq_exec *exec) {
    if (!x || !y_slice) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (t->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (row_begin >= row_end || row_end > t->fmt.rows) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const auto &kt = ftq_internal::get_kernels();
    const uint32_t n_slice = row_end - row_begin;

    const bool rot_in = ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u) && !x_already_rot_in;
    const bool rot_out = (t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    const uint32_t x_in_elems = x_already_rot_in ? pc : t->fmt.cols;
    const bool aliases = ftq_internal::ranges_overlap(
        x, (uint64_t)x_in_elems * sizeof(float),
        y_slice, (uint64_t)n_slice * sizeof(float));

    const uint32_t rb_begin = rot_out ? (row_begin / FTQ_FWHT_BLOCK) : 0u;
    const uint32_t rb_end   = rot_out ? ((row_end + FTQ_FWHT_BLOCK - 1u) / FTQ_FWHT_BLOCK) : 0u;
    const uint32_t tr_begin = rot_out ? (rb_begin * 8u) : (row_begin / FTQ_TILE_DIM);
    const uint32_t tr_end   = rot_out ? (rb_end * 8u) : ((row_end + FTQ_TILE_DIM - 1u) / FTQ_TILE_DIM);
    const uint32_t sub_pr   = rot_out ? ((rb_end - rb_begin) * FTQ_FWHT_BLOCK) : 0u;

    const bool pad_x = rot_in || (pc > x_in_elems) || aliases;
    const bool pad_y = rot_out;

    size_t need = (pad_x ? (size_t)pc : 0u) * sizeof(float)
                + (pad_y ? (size_t)sub_pr : 0u) * sizeof(float);
    uint8_t *scratch = nullptr;
    bool own_scratch = false;
    if (need > 0u) {
        if (exec && exec->ws && exec->ws_bytes >= need && (((uintptr_t)exec->ws & 3u) == 0u)) {
            scratch = static_cast<uint8_t *>(exec->ws);
        } else {
            scratch = static_cast<uint8_t *>(std::malloc(need));
            if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            own_scratch = true;
        }
    }

    const float *x_use = x;
    float *y_use = y_slice;
    size_t off = 0u;
    if (pad_x) {
        float *xb = reinterpret_cast<float *>(scratch + off);
        off += (size_t)pc * sizeof(float);
        std::memcpy(xb, x, (size_t)x_in_elems * sizeof(float));
        if (pc > x_in_elems) std::memset(xb + x_in_elems, 0, (size_t)(pc - x_in_elems) * sizeof(float));
        if (rot_in) kt.fwht128_f32(xb, pc / FTQ_FWHT_BLOCK, t->signs_in, 1);
        x_use = xb;
    }
    if (pad_y) {
        y_use = reinterpret_cast<float *>(scratch + off);
        std::memset(y_use, 0, (size_t)sub_pr * sizeof(float));
    }

    GemvCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ctx.lut = &lut;
    ctx.tr_begin = tr_begin;
    ctx.row_begin = row_begin;
    ctx.row_end = row_end;
    ctx.pr = pr;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / FTQ_TILE_DIM;
    ctx.x_rot = x_use;
    ctx.y_out_slice = y_use;
    ctx.keep_padded_rows = rot_out;

    run_pfor(exec, gemv_tile_row_task, &ctx, tr_end - tr_begin);

    if (rot_out) {
        const uint8_t *sout = t->signs_out ? (t->signs_out + (size_t)rb_begin * 16u) : nullptr;
        kt.fwht128_f32(y_use, rb_end - rb_begin, sout, 0);
        const uint32_t sub_off = row_begin - rb_begin * FTQ_FWHT_BLOCK;
        std::memcpy(y_slice, y_use + sub_off, (size_t)n_slice * sizeof(float));
    }
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

ftq_status gemv_f32_validated(const ftq_tensor *t, const ftq_internal::PairLutF32 &lut,
                              const float *x, float *y, const ftq_exec *exec) {
    return gemv_f32_range_validated(t, lut, x, y, 0u, t->fmt.rows, false, exec);
}

struct GemmBatchCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    uint32_t batch;
    uint32_t tiles_per_row;
    const float *const *x_rows;
    float *const *y_rows;
    bool keep_padded_rows;
};

static void gemm_batch_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<GemmBatchCtx *>(vctx);
    const uint32_t rows = c->t->fmt.rows;
    const uint32_t batch = c->batch;
    for (uint32_t tr = begin; tr < end; tr++) {
        const uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t vrows = 16u;
        if (!c->keep_padded_rows) {
            if (row0 >= rows) continue;
            vrows = (row0 + 16u <= rows) ? 16u : (rows - row0);
        }
        const TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;

#if defined(FTQ_HAVE_NEON)
        const bool use_neon_batch = ((c->kt->isa_bits & FTQ_CPU_NEON) != 0u);
#else
        const bool use_neon_batch = false;
#endif
        uint32_t b = 0u;
        if (use_neon_batch) {
#if defined(FTQ_HAVE_NEON)
            for (; batch - b >= 4u; b += 4u) {
                float y4_buf[4][16] = {};
                float *y4_ptrs[4];
                const bool direct = (c->keep_padded_rows || vrows == 16u);
                for (uint32_t k = 0; k < 4u; ++k) {
                    y4_ptrs[k] = direct ? (c->y_rows[b + k] + row0) : y4_buf[k];
                }
                ftq_internal::gemm_tile_row_f32_neon(
                    tr_ptr, c->tiles_per_row, ri.nc, ri.fine_bits, ri.fine_delta,
                    *c->lut, scales, 4u, c->x_rows + b, y4_ptrs, vrows);
                if (!direct) {
                    for (uint32_t k = 0; k < 4u; ++k) {
                        std::memcpy(c->y_rows[b + k] + row0, y4_buf[k], (size_t)vrows * sizeof(float));
                    }
                }
            }
            for (; batch - b >= 2u; b += 2u) {
                float y2_buf[2][16] = {};
                float *y2_ptrs[2];
                const bool direct = (c->keep_padded_rows || vrows == 16u);
                for (uint32_t k = 0; k < 2u; ++k) {
                    y2_ptrs[k] = direct ? (c->y_rows[b + k] + row0) : y2_buf[k];
                }
                ftq_internal::gemm_tile_row_f32_neon(
                    tr_ptr, c->tiles_per_row, ri.nc, ri.fine_bits, ri.fine_delta,
                    *c->lut, scales, 2u, c->x_rows + b, y2_ptrs, vrows);
                if (!direct) {
                    for (uint32_t k = 0; k < 2u; ++k) {
                        std::memcpy(c->y_rows[b + k] + row0, y2_buf[k], (size_t)vrows * sizeof(float));
                    }
                }
            }
#endif
        }
        for (; b < batch; ++b) {
            float y16[16] = {0};
            c->kt->gemv_tile_row_f32(tr_ptr, c->tiles_per_row, ri.nc, ri.fine_bits, ri.fine_delta,
                                     *c->lut, scales, c->x_rows[b], y16, vrows);
            const uint32_t copy_r = c->keep_padded_rows ? 16u : vrows;
            std::memcpy(c->y_rows[b] + row0, y16, (size_t)copy_r * sizeof(float));
        }
    }
}

static ftq_status gemm_f32_validated(const ftq_tensor *t, const ftq_internal::PairLutF32 &lut,
                                     uint32_t batch, const float *x, ptrdiff_t x_row_stride_bytes,
                                     float *y, ptrdiff_t y_row_stride_bytes,
                                     const ftq_exec *exec) {
    if (t->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_internal::validate_row_stride_bytes(x_row_stride_bytes, sizeof(float), t->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(y_row_stride_bytes, sizeof(float), t->fmt.rows, batch);
    if (st != FTQ_OK) return st;

    if (batch == 1u) {
        return gemv_f32_validated(t, lut, x, y, exec);
    }

    const uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    const uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const auto &kt = ftq_internal::get_kernels();
    const bool rot_in = (t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    const bool rot_out = (t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u;

    const uint64_t span_x_b = (uint64_t)(batch - 1u) * (uint64_t)x_row_stride_bytes + (uint64_t)t->fmt.cols * sizeof(float);
    const uint64_t span_y_b = (uint64_t)(batch - 1u) * (uint64_t)y_row_stride_bytes + (uint64_t)t->fmt.rows * sizeof(float);
    const bool xy_overlap = ftq_internal::byte_ranges_overlap(
        (uint64_t)(uintptr_t)x, span_x_b, (uint64_t)(uintptr_t)y, span_y_b);

    const bool pad_x = rot_in || (pc > t->fmt.cols) || xy_overlap;
    const bool pad_y = rot_out || xy_overlap;

    size_t x_elems = 0u, y_elems = 0u, x_bytes = 0u, y_bytes = 0u, ptrs_bytes = 0u, total_bytes = 0u;
    if (pad_x) {
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)pc, &x_elems) ||
            !ftq_internal::safe_mul_size(x_elems, sizeof(float), &x_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (pad_y) {
        const uint32_t y_stride_e = rot_out ? pr : t->fmt.rows;
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)y_stride_e, &y_elems) ||
            !ftq_internal::safe_mul_size(y_elems, sizeof(float), &y_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (!ftq_internal::safe_mul_size((size_t)batch, 2u * sizeof(float *), &ptrs_bytes) ||
        !ftq_internal::safe_add_size(x_bytes, y_bytes, &total_bytes) ||
        !ftq_internal::safe_add_size(total_bytes, ptrs_bytes + 64u, &total_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    uint8_t *mem = nullptr;
    bool own_mem = false;
    if (exec && exec->ws && exec->ws_bytes >= total_bytes && (((uintptr_t)exec->ws & 7u) == 0u)) {
        mem = static_cast<uint8_t *>(exec->ws);
    } else {
        mem = static_cast<uint8_t *>(std::malloc(total_bytes));
        if (!mem) return FTQ_ERROR_OUT_OF_MEMORY;
        own_mem = true;
    }

    const float **x_rows = reinterpret_cast<const float **>(mem);
    float **y_rows = reinterpret_cast<float **>(mem + (size_t)batch * sizeof(const float *));
    uintptr_t data_addr = reinterpret_cast<uintptr_t>(mem + (size_t)batch * 2u * sizeof(float *));
    data_addr = (data_addr + 15u) & ~uintptr_t(15u);
    float *x_buf = reinterpret_cast<float *>(data_addr);
    float *y_buf = x_buf + x_elems;
    const uint32_t y_buf_stride = rot_out ? pr : t->fmt.rows;

    for (uint32_t b = 0; b < batch; b++) {
        const float *xb_in = reinterpret_cast<const float *>(
            reinterpret_cast<const uint8_t *>(x) + (ptrdiff_t)b * x_row_stride_bytes);
        if (pad_x) {
            float *xb = x_buf + (size_t)b * pc;
            std::memcpy(xb, xb_in, (size_t)t->fmt.cols * sizeof(float));
            if (pc > t->fmt.cols) {
                std::memset(xb + t->fmt.cols, 0, (size_t)(pc - t->fmt.cols) * sizeof(float));
            }
            if (rot_in) kt.fwht128_f32(xb, pc / FTQ_FWHT_BLOCK, t->signs_in, 1);
            x_rows[b] = xb;
        } else {
            x_rows[b] = xb_in;
        }
        if (pad_y) {
            float *yb = y_buf + (size_t)b * y_buf_stride;
            if (rot_out) std::memset(yb, 0, (size_t)pr * sizeof(float));
            y_rows[b] = yb;
        } else {
            y_rows[b] = reinterpret_cast<float *>(
                reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
        }
    }

    GemmBatchCtx gctx{};
    gctx.t = t;
    gctx.kt = &kt;
    gctx.lut = &lut;
    gctx.batch = batch;
    gctx.tiles_per_row = pc / FTQ_TILE_DIM;
    gctx.x_rows = x_rows;
    gctx.y_rows = y_rows;
    gctx.keep_padded_rows = rot_out;

    run_pfor(exec, gemm_batch_tile_row_task, &gctx, pr / FTQ_TILE_DIM);

    if (pad_y) {
        const size_t row_bytes = (size_t)t->fmt.rows * sizeof(float);
        for (uint32_t b = 0; b < batch; b++) {
            float *yb = y_buf + (size_t)b * y_buf_stride;
            if (rot_out) kt.fwht128_f32(yb, pr / FTQ_FWHT_BLOCK, t->signs_out, 0);
            float *dst_b = reinterpret_cast<float *>(
                reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
            std::memcpy(dst_b, yb, row_bytes);
        }
    }

    if (own_mem) std::free(mem);
    return FTQ_OK;
}

static inline ftq_status validate_dense_bias_cpu(
    uint32_t kind, const void *ptr, uint64_t row_stride, uint64_t tok_stride,
    uint32_t out_rows, uint64_t *out_eff_stride) {
    *out_eff_stride = 0ull;
    if (kind == FTQ_BIAS_NONE) {
        if (ptr != nullptr || row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (ptr == nullptr || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    uint64_t min_b = (uint64_t)out_rows * sizeof(float);
    uint64_t eff = (row_stride == 0ull) ? min_b : row_stride;
    if (eff < min_b) return FTQ_ERROR_INVALID_ARG;
    if (eff > (uint64_t)PTRDIFF_MAX) return FTQ_ERROR_BAD_SHAPE;
    *out_eff_stride = eff;
    return FTQ_OK;
}

static inline ftq_status dense_bias_span_cpu(
    uint32_t kind, uint64_t eff_stride, uint32_t out_rows, uint32_t batch, uint64_t *out_span) {
    *out_span = 0ull;
    if (kind == FTQ_BIAS_NONE) return FTQ_OK;
    uint64_t min_b = (uint64_t)out_rows * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        *out_span = min_b;
        return FTQ_OK;
    }
    if (batch > 1u && (uint64_t)(batch - 1u) > (UINT64_MAX - min_b) / eff_stride) return FTQ_ERROR_BAD_SHAPE;
    uint64_t span = (batch > 1u ? (uint64_t)(batch - 1u) * eff_stride : 0ull) + min_b;
    if (span > (uint64_t)PTRDIFF_MAX) return FTQ_ERROR_BAD_SHAPE;
    *out_span = span;
    return FTQ_OK;
}

static inline float load_dense_bias_elem(
    const void *bias_ptr, uint32_t kind, uint64_t eff_stride, uint32_t b, uint32_t r) {
    if (kind == FTQ_BIAS_NONE) return 0.0f;
    const uint8_t *base = static_cast<const uint8_t *>(bias_ptr);
    if (kind == FTQ_BIAS_BCAST) {
        return reinterpret_cast<const float *>(base)[r];
    }
    const float *row = reinterpret_cast<const float *>(base + (size_t)b * (size_t)eff_stride);
    return row[r];
}

static inline float apply_glu_f32_cpu(uint32_t glu_op, uint32_t epi_flags, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + std::exp(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g * (1.0f + std::tanh(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + std::erf(g * 0.70710678118654752440f)) * u;
        case FTQ_GLU_SWIGLU_OAI: {
            float a = (epi_flags & FTQ_EPI_CUSTOM_ALPHA) ? alpha : 1.702f;
            float lim = (epi_flags & FTQ_EPI_CUSTOM_LIMIT) ? limit : 7.0f;
            g = std::fmin(g, lim);
            u = std::fmax(std::fmin(u, lim), -lim);
            return (g / (1.0f + std::exp(-g * a))) * (1.0f + u);
        }
        case FTQ_GLU_SWIGLU_CLAMP: {
            float lim = (epi_flags & FTQ_EPI_CUSTOM_LIMIT) ? limit : 7.0f;
            g = std::fmin(g, lim);
            u = std::fmax(std::fmin(u, lim), -lim);
            return (g / (1.0f + std::exp(-g))) * u;
        }
        case FTQ_GLU_SITU: {
            float act = (alpha * std::tanh(g * (1.0f / alpha))) * (1.0f / (1.0f + std::exp(-g)));
            float lin = (limit > 0.0f) ? (limit * std::tanh(u * (1.0f / limit))) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

static ftq_status gemm_f32_with_epilogue_impl(
    const ftq_tensor *w, const ftq_internal::PairLutF32 &w_lut,
    const ftq_tensor *w_gate, const ftq_internal::PairLutF32 *w_gate_lut,
    uint32_t batch, const float *x, ptrdiff_t x_row_stride_bytes,
    const void *bias, const void *gate_bias,
    const ftq_epilogue *epilogue,
    float *y, ptrdiff_t y_row_stride_bytes,
    const ftq_exec *exec) {
    if (epilogue == nullptr) {
        if (w_gate != nullptr || bias != nullptr || gate_bias != nullptr) return FTQ_ERROR_INVALID_ARG;
        return gemm_f32_validated(w, w_lut, batch, x, x_row_stride_bytes, y, y_row_stride_bytes, exec);
    }

    if (w->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;

    ftq_status st = ftq_internal::validate_ext_struct(epilogue, epilogue->struct_size,
                                                      (uint32_t)sizeof(ftq_epilogue), 4096u);
    if (st != FTQ_OK) return st;
    const uint32_t known_flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED |
                                 FTQ_EPI_EXT_UP | FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
    if ((epilogue->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((epilogue->flags & FTQ_EPI_PACKED_SWAPPED) && !(epilogue->flags & FTQ_EPI_PACKED_GATE_UP)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (epilogue->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
    if (epilogue->glu_op == FTQ_GLU_SITU) {
        if ((epilogue->flags & (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) !=
            (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (!(std::isfinite(epilogue->glu_alpha) && epilogue->glu_alpha > 0.0f &&
              std::isfinite(epilogue->glu_limit) && epilogue->glu_limit >= 0.0f)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (epilogue->bias_dtype != 0u && epilogue->bias_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
    if (epilogue->bias_kind > FTQ_BIAS_EXPERT || epilogue->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
    if (epilogue->bias_kind == FTQ_BIAS_EXPERT || epilogue->gate_bias_kind == FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;

    const bool is_packed = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
    const bool external_up = (epilogue->flags & FTQ_EPI_EXT_UP) != 0u;
    if (external_up && (is_packed || epilogue->glu_op == FTQ_GLU_NONE ||
                        epilogue->bias_kind != FTQ_BIAS_NONE || epilogue->gate_bias_kind != FTQ_BIAS_NONE)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    uint32_t out_rows = w->fmt.rows;
    if (epilogue->glu_op == FTQ_GLU_NONE || external_up) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE || gate_bias != nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (is_packed) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = w->fmt.rows / 2u;
    } else {
        if (w_gate == nullptr) return FTQ_ERROR_INVALID_ARG;
        if (w_gate->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }

    const void *ext_up_ptr = nullptr;
    uint64_t eff_bias_stride = 0ull, eff_gbias_stride = 0ull, eff_ext_up_stride = 0ull;
    if (external_up) {
        if (epilogue->external_up.handle == 0u || epilogue->external_up.size == 0u) return FTQ_ERROR_INVALID_ARG;
        ext_up_ptr = reinterpret_cast<const uint8_t *>((uintptr_t)epilogue->external_up.handle) +
                     epilogue->external_up.offset;
        st = validate_dense_bias_cpu(FTQ_BIAS_FULL, ext_up_ptr, epilogue->external_up_row_stride_bytes,
                                     0ull, out_rows, &eff_ext_up_stride);
        if (st != FTQ_OK) return st;
    } else {
        st = validate_dense_bias_cpu(epilogue->bias_kind, bias, epilogue->bias_row_stride_bytes,
                                     epilogue->bias_token_stride_bytes, out_rows, &eff_bias_stride);
        if (st != FTQ_OK) return st;
    }
    st = validate_dense_bias_cpu(epilogue->gate_bias_kind, gate_bias, epilogue->gate_bias_row_stride_bytes,
                                 epilogue->gate_bias_token_stride_bytes, out_rows, &eff_gbias_stride);
    if (st != FTQ_OK) return st;

    if (batch > UINT32_MAX - 15u) return FTQ_ERROR_BAD_SHAPE;
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;
    st = ftq_internal::validate_row_stride_bytes(x_row_stride_bytes, sizeof(float), w->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(y_row_stride_bytes, sizeof(float), out_rows, batch);
    if (st != FTQ_OK) return st;

    const uint64_t span_x_b = (uint64_t)(batch - 1u) * (uint64_t)x_row_stride_bytes + (uint64_t)w->fmt.cols * sizeof(float);
    const uint64_t span_y_b = (uint64_t)(batch - 1u) * (uint64_t)y_row_stride_bytes + (uint64_t)out_rows * sizeof(float);
    uint64_t span_bias_b = 0ull, span_gbias_b = 0ull, span_ext_b = 0ull;
    if (external_up) {
        st = dense_bias_span_cpu(FTQ_BIAS_FULL, eff_ext_up_stride, out_rows, batch, &span_ext_b);
        if (st != FTQ_OK) return st;
        if (ftq_internal::ranges_overlap(ext_up_ptr, span_ext_b, y, span_y_b)) {
            const bool exact_inplace = (ext_up_ptr == static_cast<const void *>(y)) &&
                                       (eff_ext_up_stride == (uint64_t)y_row_stride_bytes);
            if (!exact_inplace) return FTQ_ERROR_INVALID_ARG;
        }
    } else {
        st = dense_bias_span_cpu(epilogue->bias_kind, eff_bias_stride, out_rows, batch, &span_bias_b);
        if (st != FTQ_OK) return st;
        if (bias != nullptr && ftq_internal::ranges_overlap(bias, span_bias_b, y, span_y_b)) {
            const bool exact_inplace = (bias == static_cast<const void *>(y)) &&
                                       (epilogue->bias_kind == FTQ_BIAS_FULL) &&
                                       (epilogue->glu_op == FTQ_GLU_NONE) &&
                                       (eff_bias_stride == (uint64_t)y_row_stride_bytes);
            if (!exact_inplace) return FTQ_ERROR_INVALID_ARG;
        }
    }
    st = dense_bias_span_cpu(epilogue->gate_bias_kind, eff_gbias_stride, out_rows, batch, &span_gbias_b);
    if (st != FTQ_OK) return st;
    if (gate_bias != nullptr && ftq_internal::ranges_overlap(gate_bias, span_gbias_b, y, span_y_b)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    const bool xy_overlap = ftq_internal::ranges_overlap(x, span_x_b, y, span_y_b);
    if (epilogue->glu_op == FTQ_GLU_NONE || external_up) {
        const auto combine = [&](float value, uint32_t b, uint32_t r) {
            if (external_up) {
                float u = load_dense_bias_elem(ext_up_ptr, FTQ_BIAS_FULL, eff_ext_up_stride, b, r);
                return apply_glu_f32_cpu(epilogue->glu_op, epilogue->flags, value, u,
                                         epilogue->glu_alpha, epilogue->glu_limit);
            }
            float u = load_dense_bias_elem(bias, epilogue->bias_kind, eff_bias_stride, b, r);
            return value + u;
        };
        const bool inplace_alias = external_up
            ? (ext_up_ptr == static_cast<const void *>(y))
            : (epilogue->bias_kind == FTQ_BIAS_FULL && bias == static_cast<const void *>(y));
        if (!xy_overlap && !inplace_alias) {
            st = gemm_f32_validated(w, w_lut, batch, x, x_row_stride_bytes, y, y_row_stride_bytes, exec);
            if (st != FTQ_OK) return st;
            if (external_up || epilogue->bias_kind != FTQ_BIAS_NONE) {
                for (uint32_t b = 0u; b < batch; ++b) {
                    float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
                    for (uint32_t r = 0u; r < out_rows; ++r) {
                        yb[r] = combine(yb[r], b, r);
                    }
                }
            }
            return FTQ_OK;
        }
        size_t tmp_elems = 0u, tmp_bytes = 0u;
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)out_rows, &tmp_elems) ||
            !ftq_internal::safe_mul_size(tmp_elems, sizeof(float), &tmp_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        float *tmp_y = static_cast<float *>(std::malloc(tmp_bytes));
        if (!tmp_y) return FTQ_ERROR_OUT_OF_MEMORY;
        st = gemm_f32_validated(w, w_lut, batch, x, x_row_stride_bytes, tmp_y, (ptrdiff_t)((size_t)out_rows * sizeof(float)), exec);
        if (st == FTQ_OK) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const float *src_b = tmp_y + (size_t)b * out_rows;
                float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
                for (uint32_t r = 0u; r < out_rows; ++r) {
                    yb[r] = combine(src_b[r], b, r);
                }
            }
        }
        std::free(tmp_y);
        return st;
    }

    size_t wu_elems = 0u, wu_bytes = 0u, wg_elems = 0u, wg_bytes = 0u, total_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->fmt.rows, &wu_elems) ||
        !ftq_internal::safe_mul_size(wu_elems, sizeof(float), &wu_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (!is_packed) {
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)out_rows, &wg_elems) ||
            !ftq_internal::safe_mul_size(wg_elems, sizeof(float), &wg_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (!ftq_internal::safe_add_size(wu_bytes, wg_bytes, &total_bytes)) return FTQ_ERROR_BAD_SHAPE;
    float *tmp_wu = nullptr;
    bool own_wu = false;
    ftq_exec sub_exec_storage{};
    const ftq_exec *sub_exec = exec;
    if (exec && exec->ws && exec->ws_bytes >= total_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
        tmp_wu = static_cast<float *>(exec->ws);
        size_t used_aligned = (total_bytes + 15u) & ~size_t(15u);
        sub_exec_storage = *exec;
        if (exec->ws_bytes > used_aligned) {
            sub_exec_storage.ws = static_cast<uint8_t *>(exec->ws) + used_aligned;
            sub_exec_storage.ws_bytes = exec->ws_bytes - used_aligned;
        } else {
            sub_exec_storage.ws = nullptr;
            sub_exec_storage.ws_bytes = 0u;
        }
        sub_exec = &sub_exec_storage;
    } else {
        tmp_wu = static_cast<float *>(std::malloc(total_bytes));
        if (!tmp_wu) return FTQ_ERROR_OUT_OF_MEMORY;
        own_wu = true;
    }
    float *tmp_wg = is_packed ? nullptr : (tmp_wu + wu_elems);

    st = gemm_f32_validated(w, w_lut, batch, x, x_row_stride_bytes, tmp_wu, (ptrdiff_t)((size_t)w->fmt.rows * sizeof(float)), sub_exec);
    if (st == FTQ_OK && !is_packed) {
        ftq_internal::PairLutF32 local_gate_lut{};
        if (!w_gate_lut) {
            ftq_internal::resolve_lut_f32(w_gate, local_gate_lut);
            w_gate_lut = &local_gate_lut;
        }
        st = gemm_f32_validated(w_gate, *w_gate_lut, batch, x, x_row_stride_bytes, tmp_wg, (ptrdiff_t)((size_t)out_rows * sizeof(float)), sub_exec);
    }
    if (st == FTQ_OK) {
        const uint32_t g_off = is_packed ? (is_swapped ? out_rows : 0u) : 0u;
        const uint32_t u_off = is_packed ? (is_swapped ? 0u : out_rows) : 0u;
        for (uint32_t b = 0u; b < batch; ++b) {
            const float *wu_b = tmp_wu + (size_t)b * w->fmt.rows;
            const float *wg_b = is_packed ? wu_b : (tmp_wg + (size_t)b * out_rows);
            float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
            for (uint32_t r = 0u; r < out_rows; ++r) {
                float g = wg_b[g_off + r] + load_dense_bias_elem(gate_bias, epilogue->gate_bias_kind, eff_gbias_stride, b, r);
                float u = wu_b[u_off + r] + load_dense_bias_elem(bias, epilogue->bias_kind, eff_bias_stride, b, r);
                yb[r] = apply_glu_f32_cpu(epilogue->glu_op, epilogue->flags, g, u, epilogue->glu_alpha, epilogue->glu_limit);
            }
        }
    }
    if (own_wu) std::free(tmp_wu);
    return st;
}
struct GetRowsCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    const int32_t *row_ids;
    float *dst_f32;
    uint16_t *dst_u16;
    ptrdiff_t dst_stride_elems;
    uint32_t pc;
    uint32_t tiles_per_row;
    bool row_tile;
    bool need_rot_in;
    bool need_rot_out;
    float *worker_scratch;
    size_t per_worker_floats;
    uint32_t n_workers;
};

static void get_rows_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<GetRowsCtx *>(vctx);
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;
    float *wbuf = c->worker_scratch + (size_t)wid * c->per_worker_floats;
    const uint32_t valid_cols = c->t->fmt.cols;
    const uint32_t decode_cols = c->need_rot_in ? c->pc : valid_cols;

    for (uint32_t idx = begin; idx < end; ++idx) {
        const int32_t raw_row = c->row_ids[idx];
        if (raw_row < 0 || (uint32_t)raw_row >= c->t->fmt.rows) {
            if (c->dst_f32) {
                float *out_row = c->dst_f32 + (ptrdiff_t)idx * c->dst_stride_elems;
                std::memset(out_row, 0, (size_t)valid_cols * sizeof(float));
            } else {
                uint16_t *out_row = c->dst_u16 + (ptrdiff_t)idx * c->dst_stride_elems;
                std::memset(out_row, 0, (size_t)valid_cols * sizeof(uint16_t));
            }
            continue;
        }
        const uint32_t row = (uint32_t)raw_row;
        const float *src_row = wbuf;
        if (c->row_tile) {
            TileRowInfo ri = get_tile_row_info(c->t, row, c->tiles_per_row);
            float scale = ftq_internal::load_row_scale(c->t, row);
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            for (uint32_t tc = 0; tc < c->tiles_per_row; ++tc) {
                uint32_t col0 = tc * FTQ_ROW_TILE_COLS;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_ROW_TILE_COLS <= decode_cols) ? FTQ_ROW_TILE_COLS : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                decode_row128_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes, ri.nc, ri.fine_bits,
                                       ri.fine_delta, *c->lut, scale, wbuf + col0, vcols);
            }
            if (c->need_rot_in) {
                c->kt->fwht128_f32(wbuf, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        } else if (!c->need_rot_out) {
            const uint32_t tr = row / FTQ_TILE_DIM;
            const uint32_t r_in_tile = row % FTQ_TILE_DIM;
            const uint32_t row0 = tr * FTQ_TILE_DIM;
            TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
            float scales[16];
            for (uint32_t r = 0; r <= r_in_tile; ++r) {
                scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
            }
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            for (uint32_t tc = 0; tc < c->tiles_per_row; ++tc) {
                uint32_t col0 = tc * FTQ_TILE_DIM;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_TILE_DIM <= decode_cols) ? FTQ_TILE_DIM : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                       ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                       wbuf + col0, (ptrdiff_t)c->pc, r_in_tile + 1u, vcols);
            }
            float *target_row = wbuf + (size_t)r_in_tile * c->pc;
            if (c->need_rot_in) {
                c->kt->fwht128_f32(target_row, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
            src_row = target_row;
        } else {
            float *row_out = wbuf;
            float *blk_buf = wbuf + c->pc;
            const uint32_t rb = row / FTQ_FWHT_BLOCK;
            const uint32_t r_in_blk = row % FTQ_FWHT_BLOCK;
            const uint32_t tr_blk = rb * 8u;
            const uint32_t n_cb = (c->tiles_per_row + 7u) / 8u;
            float col_tmp[FTQ_FWHT_BLOCK];
            for (uint32_t cb = 0; cb < n_cb; ++cb) {
                const uint32_t tc_blk = cb * 8u;
                const uint32_t n_tc = (c->tiles_per_row - tc_blk < 8u) ? (c->tiles_per_row - tc_blk) : 8u;
                const uint32_t blk_cols = n_tc * FTQ_TILE_DIM;
                for (uint32_t lt = 0; lt < 8u; ++lt) {
                    const uint32_t tr = tr_blk + lt;
                    const uint32_t row0 = tr * FTQ_TILE_DIM;
                    const TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
                    float scales[16];
                    for (uint32_t r = 0; r < 16u; ++r) {
                        scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
                    }
                    const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
                    float *dst_tr = blk_buf + (size_t)lt * FTQ_TILE_DIM * blk_cols;
                    for (uint32_t tc = 0; tc < n_tc; ++tc) {
                        c->kt->decode_tile_f32(tr_ptr + (size_t)(tc_blk + tc) * ri.tile_bytes,
                                               ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                               dst_tr + (size_t)tc * FTQ_TILE_DIM, (ptrdiff_t)blk_cols, 16u, 16u);
                    }
                }
                const uint8_t *s_out = c->t->signs_out ? (c->t->signs_out + rb * 16u) : nullptr;
                for (uint32_t col = 0; col < blk_cols; ++col) {
                    for (uint32_t r = 0; r < FTQ_FWHT_BLOCK; ++r) {
                        col_tmp[r] = blk_buf[(size_t)r * blk_cols + col];
                    }
                    c->kt->fwht128_f32(col_tmp, 1u, s_out, 0);
                    row_out[tc_blk * FTQ_TILE_DIM + col] = col_tmp[r_in_blk];
                }
            }
            if (c->need_rot_in) {
                c->kt->fwht128_f32(row_out, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
            src_row = row_out;
        }

        if (c->dst_f32) {
            float *out_row = c->dst_f32 + (ptrdiff_t)idx * c->dst_stride_elems;
            std::memcpy(out_row, src_row, (size_t)valid_cols * sizeof(float));
        } else {
            uint16_t *out_row = c->dst_u16 + (ptrdiff_t)idx * c->dst_stride_elems;
            if (c->kt->f32_to_f16_row) {
                c->kt->f32_to_f16_row(src_row, out_row, valid_cols);
            } else {
                for (uint32_t col = 0; col < valid_cols; ++col) {
                    out_row[col] = ftq_internal::fp32_to_fp16(src_row[col]);
                }
            }
        }
    }
}

static ftq_status get_rows_impl(const ftq_tensor *t, const ftq_internal::PairLutF32 *pre_lut,
                                const int32_t *row_ids, uint32_t n_rows,
                                float *dst_f32, uint16_t *dst_u16, ptrdiff_t dst_row_stride_bytes,
                                uint32_t flags, const ftq_exec *exec, bool validate_tensor) {
    ftq_status st = validate_tensor ? ftq_internal::validate_gather_tensor(t, row_ids, n_rows) : (t ? FTQ_OK : FTQ_ERROR_INVALID_ARG);
    if (st != FTQ_OK) return st;
    if ((flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (n_rows == 0u) return FTQ_OK;
    if (!row_ids || (!dst_f32 && !dst_u16)) return FTQ_ERROR_INVALID_ARG;

    const size_t elem_sz = dst_u16 ? sizeof(uint16_t) : sizeof(float);
    const ptrdiff_t stride_b = (dst_row_stride_bytes == 0)
        ? (ptrdiff_t)((size_t)t->fmt.cols * elem_sz)
        : dst_row_stride_bytes;
    st = ftq_internal::validate_row_stride_bytes(stride_b, elem_sz, t->fmt.cols, n_rows);
    if (st != FTQ_OK) return st;

    void *dst_ptr = dst_f32 ? static_cast<void *>(dst_f32) : static_cast<void *>(dst_u16);
    const size_t ids_bytes = (size_t)n_rows * sizeof(int32_t);
    size_t span_dst_elems = 0u, dst_bytes = 0u;
    const size_t stride_elems_sz = (size_t)(stride_b / (ptrdiff_t)elem_sz);
    if (!ftq_internal::safe_mul_size((size_t)(n_rows - 1u), stride_elems_sz, &span_dst_elems) ||
        !ftq_internal::safe_add_size(span_dst_elems, (size_t)t->fmt.cols, &span_dst_elems) ||
        !ftq_internal::safe_mul_size(span_dst_elems, elem_sz, &dst_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (ftq_internal::ranges_overlap(row_ids, ids_bytes, dst_ptr, dst_bytes) ||
        ftq_internal::ranges_overlap(t->payload, (size_t)t->payload_bytes, dst_ptr, dst_bytes) ||
        ftq_internal::ranges_overlap(t->scales, (size_t)t->scales_bytes, dst_ptr, dst_bytes) ||
        (t->signs_in && ftq_internal::ranges_overlap(t->signs_in, (size_t)ftq_internal::padded_cols_for(t->fmt) / 8u, dst_ptr, dst_bytes)) ||
        (t->signs_out && ftq_internal::ranges_overlap(t->signs_out, (size_t)ftq_internal::padded_rows_for(t->fmt) / 8u, dst_ptr, dst_bytes))) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if ((flags & FTQ_GET_ROWS_STRICT_OOB) != 0u) {
        for (uint32_t i = 0; i < n_rows; ++i) {
            if (row_ids[i] < 0 || (uint32_t)row_ids[i] >= t->fmt.rows) return FTQ_ERROR_INVALID_ARG;
        }
    }

    const uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const bool need_rot_in = (t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    const bool need_rot_out = !row_tile && ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u);
    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;

    size_t per_worker_floats = 0u;
    if (row_tile) {
        per_worker_floats = (size_t)pc;
    } else if (!need_rot_out) {
        if (!ftq_internal::safe_mul_size((size_t)FTQ_TILE_DIM, (size_t)pc, &per_worker_floats)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    } else {
        if (!ftq_internal::safe_add_size((size_t)pc, (size_t)FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK, &per_worker_floats)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    size_t tot_floats = 0u, scratch_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)nw, per_worker_floats, &tot_floats) ||
        !ftq_internal::safe_mul_size(tot_floats, sizeof(float), &scratch_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    float *scratch = nullptr;
    bool own_scratch = false;
    if (exec && exec->ws && exec->ws_bytes >= scratch_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
        scratch = static_cast<float *>(exec->ws);
    } else {
        scratch = static_cast<float *>(std::malloc(scratch_bytes));
        if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
        own_scratch = true;
    }

    const auto &kt = ftq_internal::get_kernels();
    ftq_internal::PairLutF32 local_lut{};
    GetRowsCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    if (pre_lut) {
        ctx.lut = pre_lut;
    } else {
        ftq_internal::resolve_lut_f32(t, local_lut);
        ctx.lut = &local_lut;
    }
    ctx.row_ids = row_ids;
    ctx.dst_f32 = dst_f32;
    ctx.dst_u16 = dst_u16;
    ctx.dst_stride_elems = stride_b / (ptrdiff_t)elem_sz;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / (row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM);
    ctx.row_tile = row_tile;
    ctx.need_rot_in = need_rot_in;
    ctx.need_rot_out = need_rot_out;
    ctx.worker_scratch = scratch;
    ctx.per_worker_floats = per_worker_floats;
    ctx.n_workers = nw;

    run_pfor(exec, get_rows_task, &ctx, n_rows);
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

struct LinearResolved {
    uint32_t out_rows;
    uint32_t row_begin;
    uint32_t row_end;
    uint32_t n_slice;
    bool     has_epi;
    bool     is_packed;
    bool     is_swapped;
    bool     external_up;
    bool     x_stored_i8;
    const void *bias_ptr;
    const void *gate_bias_ptr;
    const void *ext_up_ptr;
    uint64_t eff_bias_stride;
    uint64_t eff_gbias_stride;
    uint64_t eff_ext_up_stride;
    uint64_t bias_span_b;
    uint64_t gbias_span_b;
    uint64_t ext_up_span_b;
    uint64_t x_span_b;
    ptrdiff_t x_stride_bytes;
    ptrdiff_t y_stride_bytes;
    uint32_t x_domain;
};

static ftq_status validate_linear_params(
    const ftq_tensor *w, const ftq_tensor *w_gate, const ftq_linear_op *op,
    bool validate_tensors, bool check_data_ptrs, LinearResolved *out) {
    if (!w || !op || !out) return FTQ_ERROR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    ftq_status st = validate_tensors ? ftq_tensor_validate(w) : FTQ_OK;
    if (st != FTQ_OK) return st;
    if (w->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;

    st = ftq_internal::validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_linear_op), 4096u);
    if (st != FTQ_OK) return st;

    const bool w_is_pt = ftq_format_is_passthrough(&w->fmt) != 0;
    const bool wg_is_pt = (w_gate != nullptr) && (ftq_format_is_passthrough(&w_gate->fmt) != 0);
    st = ftq_internal::validate_exec_and_prec_flags(op->prec_flags, op->x_dtype == FTQ_DTYPE_I8);
    if (st != FTQ_OK) return st;
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (w_is_pt || wg_is_pt) {
        ftq_internal::PtExecPath path = ftq_internal::PtExecPath::F32;
        st = ftq_internal::pt_resolve_prec(op->prec_flags, /*is_cpu=*/true,
                                           /*fp16_safe=*/true, /*exact_i8=*/false, &path);
        if (st != FTQ_OK) return st;
    }
    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 &&
        op->x_dtype != FTQ_DTYPE_I8 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (!std::isfinite(op->beta)) return FTQ_ERROR_INVALID_ARG;

    if (op->is_scattered > 1u) return FTQ_ERROR_INVALID_ARG;
    if (op->is_scattered != 0u) {
        if (op->x_dtype != FTQ_DTYPE_F32 || op->y_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
        if (op->x.handle != 0u || op->y.handle != 0u ||
            op->x.offset != 0u || op->x.size != 0u ||
            op->y.offset != 0u || op->y.size != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (check_data_ptrs && op->batch > 0u && (!op->x_ptrs || !op->y_ptrs)) return FTQ_ERROR_INVALID_ARG;
    } else if (op->x_ptrs != nullptr || op->y_ptrs != nullptr) {
        return FTQ_ERROR_INVALID_ARG;
    }

    const ftq_epilogue *epi = op->epilogue;
    if (epi != nullptr) {
        st = ftq_internal::validate_ext_struct(epi, epi->struct_size, (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (st != FTQ_OK) return st;
        const uint32_t known_flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED |
                                     FTQ_EPI_EXT_UP | FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        if ((epi->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if ((epi->flags & FTQ_EPI_PACKED_SWAPPED) && !(epi->flags & FTQ_EPI_PACKED_GATE_UP)) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (epi->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
        if (epi->glu_op == FTQ_GLU_SITU) {
            if ((epi->flags & (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) !=
                (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (!(std::isfinite(epi->glu_alpha) && epi->glu_alpha > 0.0f &&
                  std::isfinite(epi->glu_limit) && epi->glu_limit >= 0.0f)) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
        if (epi->bias_dtype != 0u && epi->bias_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
        if (epi->bias_kind > FTQ_BIAS_EXPERT || epi->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
        if (epi->bias_kind == FTQ_BIAS_EXPERT || epi->gate_bias_kind == FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
        if (epi->gate_proj.table != nullptr) return FTQ_ERROR_INVALID_ARG;
        out->has_epi = true;
        out->is_packed = (epi->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
        out->is_swapped = (epi->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
        out->external_up = (epi->flags & FTQ_EPI_EXT_UP) != 0u;
        if (out->external_up && (out->is_packed || epi->glu_op == FTQ_GLU_NONE ||
                                 epi->bias_kind != FTQ_BIAS_NONE || epi->gate_bias_kind != FTQ_BIAS_NONE)) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    }

    uint32_t out_rows = w->fmt.rows;
    if (!out->has_epi || epi->glu_op == FTQ_GLU_NONE || out->external_up) {
        if (out->is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate != nullptr || (out->has_epi && (epi->gate_bias_kind != FTQ_BIAS_NONE || epi->gate_bias.handle != 0u))) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (out->is_packed) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = w->fmt.rows / 2u;
    } else {
        if (w_gate == nullptr) return FTQ_ERROR_INVALID_ARG;
        if (validate_tensors) {
            st = ftq_tensor_validate(w_gate);
            if (st != FTQ_OK) return st;
        }
        if (w_gate->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }

    out->out_rows = out_rows;
    if (op->row_begin == 0u && op->row_end == 0u) {
        out->row_begin = 0u;
        out->row_end = out_rows;
    } else {
        if (op->row_begin >= op->row_end || op->row_end > out_rows) return FTQ_ERROR_BAD_SHAPE;
        out->row_begin = op->row_begin;
        out->row_end = op->row_end;
    }
    out->n_slice = out->row_end - out->row_begin;

    if (op->x_domain > FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;
    if (op->x_dtype != FTQ_DTYPE_I8 && op->x_domain != FTQ_DOMAIN_LOGICAL) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t pc = ftq_internal::padded_cols_for(w->fmt);
    uint32_t x_in_cols = w->fmt.cols;
    uint64_t x_elem_sz = (op->x_dtype == FTQ_DTYPE_F32) ? 4ull :
                         (op->x_dtype == FTQ_DTYPE_F16) ? 2ull : 1ull;
    uint64_t min_x_row_bytes = (uint64_t)x_in_cols * x_elem_sz;

    if (op->x_dtype == FTQ_DTYPE_I8) {
        if (!op->act_i8) return FTQ_ERROR_INVALID_ARG;
        st = ftq_internal::validate_ext_struct(op->act_i8, op->act_i8->struct_size,
                                               (uint32_t)sizeof(ftq_act_i8_desc), 4096u);
        if (st != FTQ_OK) return st;
        if (op->act_i8->domain > FTQ_DOMAIN_STORED ||
            op->act_i8->group_size != 0u ||
            op->act_i8->scale_kind != FTQ_SCALE_FP32) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (op->x_domain != FTQ_DOMAIN_LOGICAL && op->x_domain != op->act_i8->domain) {
            return FTQ_ERROR_INVALID_ARG;
        }
        out->x_domain = (op->act_i8->domain != FTQ_DOMAIN_LOGICAL) ? op->act_i8->domain : op->x_domain;
        if (out->x_domain == FTQ_DOMAIN_STORED && w_gate != nullptr &&
            (((w->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u) != ((w_gate->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u))) {
            return FTQ_ERROR_INVALID_ARG;
        }
        out->x_stored_i8 = (out->x_domain == FTQ_DOMAIN_STORED) && ((w->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u);
        if (out->x_stored_i8 && w_gate != nullptr) {
            if (((w_gate->fmt.flags & FTQ_FLAG_ROT_IN_128) == 0u) ||
                !w->signs_in || !w_gate->signs_in ||
                std::memcmp(w->signs_in, w_gate->signs_in, (size_t)(pc / 8u)) != 0) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
        if (out->x_domain == FTQ_DOMAIN_STORED && (w->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u) {
            x_in_cols = pc;
        }
        uint64_t q_stride = op->act_i8->q_row_stride_bytes ? op->act_i8->q_row_stride_bytes :
                            (op->x_row_stride_bytes ? op->x_row_stride_bytes : (uint64_t)x_in_cols);
        if (q_stride < (uint64_t)x_in_cols || q_stride > (uint64_t)PTRDIFF_MAX) return FTQ_ERROR_INVALID_ARG;
        min_x_row_bytes = q_stride;
        out->x_stride_bytes = (ptrdiff_t)q_stride;
        if (check_data_ptrs && op->batch > 0u) {
            if (op->x_scales.handle == 0u) return FTQ_ERROR_INVALID_ARG;
            uint64_t sc_stride = op->act_i8->scale_row_stride_bytes ? op->act_i8->scale_row_stride_bytes : sizeof(float);
            if (sc_stride < sizeof(float) || (sc_stride & 3ull) != 0ull) return FTQ_ERROR_INVALID_ARG;
            uint64_t sc_tail = 0u, sc_need = 0u;
            if (!ftq_internal::safe_mul_u64((uint64_t)(op->batch - 1u), sc_stride, &sc_tail) ||
                !ftq_internal::safe_add_u64(sc_tail, (uint64_t)sizeof(float), &sc_need)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            const void *sc_ptr = nullptr;
            st = ftq_internal::resolve_cpu_buf_const(op->x_scales, sc_need, &sc_ptr);
            if (st != FTQ_OK) return st;
        }
    } else if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        const ftq_act_block_i8_desc *b = op->act_block_i8;
        if (!b) return FTQ_ERROR_INVALID_ARG;
        st = ftq_internal::validate_ext_struct(b, b->struct_size, (uint32_t)sizeof(ftq_act_block_i8_desc), 4096u);
        if (st != FTQ_OK) return st;
        if (b->block_elems == 0u || (w->fmt.cols % b->block_elems) != 0u) return FTQ_ERROR_BAD_SHAPE;
        if (b->scale_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
        uint64_t min_blk_bytes = 0u, scale_end = 0u, data_end = 0u;
        if (!ftq_internal::safe_add_u64((uint64_t)b->block_elems, 2ull, &min_blk_bytes) ||
            !ftq_internal::safe_add_u64((uint64_t)b->scale_offset, 2ull, &scale_end) ||
            !ftq_internal::safe_add_u64((uint64_t)b->data_offset, (uint64_t)b->block_elems, &data_end) ||
            (uint64_t)b->block_bytes < min_blk_bytes ||
            scale_end > (uint64_t)b->block_bytes ||
            data_end > (uint64_t)b->block_bytes ||
            ftq_internal::byte_ranges_overlap(b->scale_offset, 2u, b->data_offset, b->block_elems)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        uint64_t n_blk = (uint64_t)(w->fmt.cols / b->block_elems);
        if (!ftq_internal::safe_mul_u64(n_blk, (uint64_t)b->block_bytes, &min_x_row_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        uint64_t eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : min_x_row_bytes;
        if (eff_xs < min_x_row_bytes || eff_xs > (uint64_t)PTRDIFF_MAX) return FTQ_ERROR_INVALID_ARG;
        if (op->batch > 1u) {
            uint64_t x_tail = 0u, x_span_check = 0u;
            if (!ftq_internal::safe_mul_u64((uint64_t)(op->batch - 1u), eff_xs, &x_tail) ||
                !ftq_internal::safe_add_u64(x_tail, min_x_row_bytes, &x_span_check) ||
                x_span_check > (uint64_t)PTRDIFF_MAX) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
        out->x_stride_bytes = (ptrdiff_t)eff_xs;
    } else {
        uint64_t eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : min_x_row_bytes;
        st = ftq_internal::validate_row_stride_bytes((ptrdiff_t)eff_xs, (size_t)x_elem_sz, x_in_cols,
                                                     op->batch ? op->batch : 1u);
        if (st != FTQ_OK) return st;
        out->x_stride_bytes = (ptrdiff_t)eff_xs;
    }

    const size_t y_elem_sz = (op->y_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    uint64_t min_y_bytes = (uint64_t)out->n_slice * y_elem_sz;
    uint64_t eff_ys = op->y_row_stride_bytes ? op->y_row_stride_bytes : min_y_bytes;
    st = ftq_internal::validate_row_stride_bytes((ptrdiff_t)eff_ys, y_elem_sz, out->n_slice,
                                                 op->batch ? op->batch : 1u);
    if (st != FTQ_OK) return st;
    out->y_stride_bytes = (ptrdiff_t)eff_ys;

    if (out->has_epi) {
        if (out->external_up) {
            uint64_t ext_span = 0u;
            st = validate_dense_bias_cpu(FTQ_BIAS_FULL, reinterpret_cast<const void *>(1),
                                         epi->external_up_row_stride_bytes, 0u, out->n_slice, &out->eff_ext_up_stride);
            if (st != FTQ_OK) return st;
            st = dense_bias_span_cpu(FTQ_BIAS_FULL, out->eff_ext_up_stride, out->n_slice,
                                     op->batch ? op->batch : 1u, &ext_span);
            if (st != FTQ_OK) return st;
            out->ext_up_span_b = ext_span;
            if (check_data_ptrs || epi->external_up.handle != 0u) {
                if (epi->external_up.handle == 0u) return FTQ_ERROR_INVALID_ARG;
                st = ftq_internal::resolve_cpu_buf_const(epi->external_up, ext_span, &out->ext_up_ptr);
                if (st != FTQ_OK) return st;
            }
        } else if (epi->bias_kind != FTQ_BIAS_NONE) {
            uint64_t b_span = 0u;
            st = validate_dense_bias_cpu(epi->bias_kind, reinterpret_cast<const void *>(1),
                                         epi->bias_row_stride_bytes, epi->bias_token_stride_bytes,
                                         out->n_slice, &out->eff_bias_stride);
            if (st != FTQ_OK) return st;
            st = dense_bias_span_cpu(epi->bias_kind, out->eff_bias_stride, out->n_slice,
                                     op->batch ? op->batch : 1u, &b_span);
            if (st != FTQ_OK) return st;
            out->bias_span_b = b_span;
            if (check_data_ptrs || epi->bias.handle != 0u) {
                if (epi->bias.handle == 0u) return FTQ_ERROR_INVALID_ARG;
                st = ftq_internal::resolve_cpu_buf_const(epi->bias, b_span, &out->bias_ptr);
                if (st != FTQ_OK) return st;
            }
        }
        if (epi->gate_bias_kind != FTQ_BIAS_NONE) {
            uint64_t gb_span = 0u;
            st = validate_dense_bias_cpu(epi->gate_bias_kind, reinterpret_cast<const void *>(1),
                                         epi->gate_bias_row_stride_bytes, epi->gate_bias_token_stride_bytes,
                                         out->n_slice, &out->eff_gbias_stride);
            if (st != FTQ_OK) return st;
            st = dense_bias_span_cpu(epi->gate_bias_kind, out->eff_gbias_stride, out->n_slice,
                                     op->batch ? op->batch : 1u, &gb_span);
            if (st != FTQ_OK) return st;
            out->gbias_span_b = gb_span;
            if (check_data_ptrs || epi->gate_bias.handle != 0u) {
                if (epi->gate_bias.handle == 0u) return FTQ_ERROR_INVALID_ARG;
                st = ftq_internal::resolve_cpu_buf_const(epi->gate_bias, gb_span, &out->gate_bias_ptr);
                if (st != FTQ_OK) return st;
            }
        }
    }

    if (op->batch > 0u && op->is_scattered == 0u) {
        uint64_t xt = 0u, xs = 0u;
        if (!ftq_internal::safe_mul_u64((uint64_t)(op->batch - 1u), (uint64_t)out->x_stride_bytes, &xt) ||
            !ftq_internal::safe_add_u64(xt, min_x_row_bytes, &xs)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->x_span_b = xs;
    }
    if (check_data_ptrs && op->batch > 0u && op->is_scattered == 0u) {
        uint64_t yt = 0u, y_need = 0u;
        if (!ftq_internal::safe_mul_u64((uint64_t)(op->batch - 1u), (uint64_t)out->y_stride_bytes, &yt) ||
            !ftq_internal::safe_add_u64(yt, min_y_bytes, &y_need)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        uint64_t x_need = out->x_span_b;
        const void *xp = nullptr;
        void *yp = nullptr;
        st = ftq_internal::resolve_cpu_buf_const(op->x, x_need, &xp);
        if (st != FTQ_OK) return st;
        if (!xp) return FTQ_ERROR_INVALID_ARG;
        st = ftq_internal::resolve_cpu_buf(op->y, y_need, &yp);
        if (st != FTQ_OK) return st;
        if (!yp) return FTQ_ERROR_INVALID_ARG;
    } else if (check_data_ptrs && op->batch > 0u && op->is_scattered != 0u) {
        for (uint32_t b = 0u; b < op->batch; ++b) {
            if (!op->x_ptrs[b] || !op->y_ptrs[b]) return FTQ_ERROR_INVALID_ARG;
        }
    }

    return FTQ_OK;
}

static void convert_x_row_to_f32(const ftq_linear_op *op, uint32_t b, uint32_t cols, uint32_t pc,
                                 const LinearResolved &res, const void *x_base,
                                 const void *x_scales_base, float *dst_f32) {
    if (op->x_dtype == FTQ_DTYPE_F32) {
        const float *row = (op->is_scattered != 0u)
            ? op->x_ptrs[b]
            : reinterpret_cast<const float *>(static_cast<const uint8_t *>(x_base) + (size_t)b * (size_t)res.x_stride_bytes);
        std::memcpy(dst_f32, row, (size_t)cols * sizeof(float));
        return;
    }
    if (op->x_dtype == FTQ_DTYPE_F16) {
        const uint16_t *row = reinterpret_cast<const uint16_t *>(
            static_cast<const uint8_t *>(x_base) + (size_t)b * (size_t)res.x_stride_bytes);
        for (uint32_t c = 0u; c < cols; ++c) dst_f32[c] = ftq_internal::fp16_to_fp32(row[c]);
        return;
    }
    if (op->x_dtype == FTQ_DTYPE_I8) {
        const uint32_t x_len = res.x_stored_i8 ? pc : cols;
        const int8_t *qrow = reinterpret_cast<const int8_t *>(
            static_cast<const uint8_t *>(x_base) + (size_t)b * (size_t)res.x_stride_bytes);
        uint64_t sc_stride = op->act_i8->scale_row_stride_bytes ? op->act_i8->scale_row_stride_bytes : sizeof(float);
        float sc = 0.0f;
        std::memcpy(&sc, static_cast<const uint8_t *>(x_scales_base) + (size_t)b * (size_t)sc_stride, sizeof(float));
        for (uint32_t c = 0u; c < x_len; ++c) dst_f32[c] = (float)qrow[c] * sc;
        return;
    }
    /* FTQ_DTYPE_BLOCK_I8 */
    const ftq_act_block_i8_desc *bd = op->act_block_i8;
    const uint8_t *row = static_cast<const uint8_t *>(x_base) + (size_t)b * (size_t)res.x_stride_bytes;
    const uint32_t n_blk = cols / bd->block_elems;
    for (uint32_t j = 0u; j < n_blk; ++j) {
        const uint8_t *blk = row + (size_t)j * bd->block_bytes;
        uint16_t sh = 0u;
        std::memcpy(&sh, blk + bd->scale_offset, sizeof(uint16_t));
        const float sc = ftq_internal::fp16_to_fp32(sh);
        const int8_t *qs = reinterpret_cast<const int8_t *>(blk + bd->data_offset);
        for (uint32_t k = 0u; k < bd->block_elems; ++k) {
            dst_f32[j * bd->block_elems + k] = sc * (float)qs[k];
        }
    }
}

static void store_y_row_from_f32(const ftq_linear_op *op, uint32_t b, uint32_t n_slice,
                                 const LinearResolved &res, const float *src_f32,
                                 void *y_base, const ftq_internal::KernelTable &kt) {
    if (op->y_dtype == FTQ_DTYPE_F32) {
        float *dst = (op->is_scattered != 0u)
            ? op->y_ptrs[b]
            : reinterpret_cast<float *>(static_cast<uint8_t *>(y_base) + (size_t)b * (size_t)res.y_stride_bytes);
        if (op->beta == 0.0f) {
            std::memcpy(dst, src_f32, (size_t)n_slice * sizeof(float));
        } else {
            const float beta = op->beta;
            for (uint32_t r = 0u; r < n_slice; ++r) dst[r] = src_f32[r] + beta * dst[r];
        }
        return;
    }
    uint16_t *dst_u16 = reinterpret_cast<uint16_t *>(
        static_cast<uint8_t *>(y_base) + (size_t)b * (size_t)res.y_stride_bytes);
    if (op->beta == 0.0f) {
        if (kt.f32_to_f16_row) {
            kt.f32_to_f16_row(src_f32, dst_u16, n_slice);
        } else {
            for (uint32_t r = 0u; r < n_slice; ++r) dst_u16[r] = ftq_internal::fp32_to_fp16(src_f32[r]);
        }
    } else {
        const float beta = op->beta;
        for (uint32_t r = 0u; r < n_slice; ++r) {
            float old_v = ftq_internal::fp16_to_fp32(dst_u16[r]);
            dst_u16[r] = ftq_internal::fp32_to_fp16(src_f32[r] + beta * old_v);
        }
    }
}

} // namespace

namespace ftq_internal {

ftq_status cpu_linear_impl(const ftq_tensor *w, const PairLutF32 *w_lut,
                           const ftq_tensor *w_gate, const PairLutF32 *w_gate_lut,
                           const ftq_linear_op *op, const ftq_cmd *cmd,
                           bool validate_tensors,
                           const ResolvedI8Lut *w_i8_lut,
                           const ResolvedI8Lut *w_gate_i8_lut) {
    (void)w_i8_lut;
    (void)w_gate_i8_lut;
    LinearResolved res{};
    ftq_status st = validate_linear_params(w, w_gate, op, validate_tensors, true, &res);
    if (st != FTQ_OK) return st;
    if (op->batch == 0u) return FTQ_OK;

    ftq_exec exec{};
    st = exec_from_cmd(cmd, &exec);
    if (st != FTQ_OK) return st;

    const bool w_is_pt = ftq_format_is_passthrough(&w->fmt) != 0;
    const bool wg_is_pt = (w_gate != nullptr) && (ftq_format_is_passthrough(&w_gate->fmt) != 0);

    PairLutF32 local_w_lut{};
    if (!w_is_pt && !w_lut) {
        resolve_lut_f32(w, local_w_lut);
        w_lut = &local_w_lut;
    }

    // Keep the GEMV path for deterministic decode, small batches, rotations, edge tiles and aliased views.
    if (!w_is_pt && !w_gate && !op->epilogue && !op->is_scattered && op->batch >= 16 &&
        FTQ_EXEC_MODE(op->prec_flags) != FTQ_EXEC_DECODE &&
        op->x_dtype == FTQ_DTYPE_F32 && op->y_dtype == FTQ_DTYPE_F32 && op->beta == 0.0f &&
        !(w->fmt.flags & (FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_ROW_TILE)) &&
        (w->fmt.cols | res.row_begin | res.row_end) % 16 == 0) {
        const void *xp = nullptr;
        void *yp = nullptr;
        resolve_cpu_buf_const(op->x, 0u, &xp);
        resolve_cpu_buf(op->y, 0u, &yp);
        const uint64_t y_span = uint64_t(op->batch - 1) * res.y_stride_bytes + uint64_t(res.n_slice) * sizeof(float);
        if (!ranges_overlap(xp, res.x_span_b, yp, y_span)) {
            GemmCtx c{w, w_lut, static_cast<const float *>(xp), static_cast<float *>(yp),
                      res.x_stride_bytes / 4, res.y_stride_bytes / 4, res.row_begin / 16, op->batch};
            run_pfor(&exec, gemm_tile_row_task, &c, res.n_slice / 16);
            return FTQ_OK;
        }
    }

    /* Direct fast path: contiguous F32 in/out, beta==0, full matrix, no scattered ptrs, trellis only */
    if (!w_is_pt && !wg_is_pt &&
        op->is_scattered == 0u && op->x_dtype == FTQ_DTYPE_F32 && op->y_dtype == FTQ_DTYPE_F32 &&
        op->beta == 0.0f && res.row_begin == 0u && res.row_end == res.out_rows) {
        const void *xp = nullptr;
        void *yp = nullptr;
        resolve_cpu_buf_const(op->x, 0u, &xp);
        resolve_cpu_buf(op->y, 0u, &yp);
        return gemm_f32_with_epilogue_impl(
            w, *w_lut, w_gate, w_gate_lut,
            op->batch, static_cast<const float *>(xp), res.x_stride_bytes,
            res.bias_ptr, res.gate_bias_ptr, op->epilogue,
            static_cast<float *>(yp), res.y_stride_bytes, &exec);
    }

    const void *x_base = nullptr;
    const void *x_scales_base = nullptr;
    void *y_base = nullptr;
    if (op->is_scattered == 0u) {
        resolve_cpu_buf_const(op->x, 0u, &x_base);
        resolve_cpu_buf(op->y, 0u, &y_base);
        if (op->x_dtype == FTQ_DTYPE_I8) resolve_cpu_buf_const(op->x_scales, 0u, &x_scales_base);
    }

    /* Validate dense overlap rules against output y */
    const size_t y_elem_sz = (op->y_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const uint64_t span_y_b = (uint64_t)(op->batch - 1u) * (uint64_t)res.y_stride_bytes + (uint64_t)res.n_slice * y_elem_sz;
    if (op->is_scattered == 0u && y_base != nullptr && res.has_epi) {
        if (res.external_up && res.ext_up_ptr && ranges_overlap(res.ext_up_ptr, res.ext_up_span_b, y_base, span_y_b)) {
            if (op->y_dtype == FTQ_DTYPE_F32 &&
                (res.ext_up_ptr != y_base || res.eff_ext_up_stride != (uint64_t)res.y_stride_bytes)) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
        if (!res.external_up && res.bias_ptr && ranges_overlap(res.bias_ptr, res.bias_span_b, y_base, span_y_b)) {
            const bool ok_inplace = (op->y_dtype == FTQ_DTYPE_F32) &&
                                    (res.bias_ptr == y_base) &&
                                    (op->epilogue->bias_kind == FTQ_BIAS_FULL) &&
                                    (op->epilogue->glu_op == FTQ_GLU_NONE) &&
                                    (res.eff_bias_stride == (uint64_t)res.y_stride_bytes);
            if (!ok_inplace) return FTQ_ERROR_INVALID_ARG;
        }
        if (res.gate_bias_ptr && ranges_overlap(res.gate_bias_ptr, res.gbias_span_b, y_base, span_y_b)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }

    PairLutF32 local_gate_lut{};
    if (w_gate != nullptr && !wg_is_pt && !w_gate_lut) {
        resolve_lut_f32(w_gate, local_gate_lut);
        w_gate_lut = &local_gate_lut;
    }

    const uint32_t pc = padded_cols_for(w->fmt);
    const uint32_t x_buf_elems = res.x_stored_i8 ? pc : w->fmt.cols;
    const bool need_glu = res.has_epi && op->epilogue->glu_op != FTQ_GLU_NONE;
    const bool packed_full_fast = need_glu && res.is_packed && (res.row_begin == 0u) && (res.row_end == res.out_rows);
    const uint32_t u_elems = packed_full_fast ? w->fmt.rows : res.n_slice;
    const uint32_t g_elems = (need_glu && !res.external_up && !packed_full_fast) ? res.n_slice : 0u;

    /* Scratch layout: [x_tmp (batch or 1 row)] + [wu_buf] + [wg_buf] + [sub_gemv_ws] */
    const bool direct_x_f32 = (op->x_dtype == FTQ_DTYPE_F32) && (op->is_scattered == 0u) &&
                              (!y_base || !ranges_overlap(x_base, res.x_span_b, y_base, span_y_b));
    size_t x_tmp_elems = direct_x_f32 ? 0u : (size_t)x_buf_elems;
    size_t per_tok_y_elems = (size_t)u_elems + (size_t)g_elems;
    size_t total_wu_elems = 0u, alloc_elems = 0u, alloc_bytes = 0u;
    if (!safe_mul_size((size_t)op->batch, per_tok_y_elems, &total_wu_elems) ||
        !safe_add_size(x_tmp_elems, total_wu_elems, &alloc_elems) ||
        !safe_mul_size(alloc_elems, sizeof(float), &alloc_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    float *tmp_mem = nullptr;
    bool own_mem = false;
    ftq_exec sub_exec = exec;
    if (alloc_bytes > 0u) {
        if (exec.ws && exec.ws_bytes >= alloc_bytes && (((uintptr_t)exec.ws & 3u) == 0u)) {
            tmp_mem = static_cast<float *>(exec.ws);
            size_t used_aligned = (alloc_bytes + 63u) & ~size_t(63u);
            if (exec.ws_bytes > used_aligned) {
                sub_exec.ws = static_cast<uint8_t *>(exec.ws) + used_aligned;
                sub_exec.ws_bytes = exec.ws_bytes - used_aligned;
            } else {
                sub_exec.ws = nullptr;
                sub_exec.ws_bytes = 0u;
            }
        } else {
            tmp_mem = static_cast<float *>(std::malloc(alloc_bytes));
            if (!tmp_mem) return FTQ_ERROR_OUT_OF_MEMORY;
            own_mem = true;
        }
    }

    float *x_tmp = direct_x_f32 ? nullptr : tmp_mem;
    float *wu_all = tmp_mem + x_tmp_elems;
    float *wg_all = wu_all + (size_t)op->batch * u_elems;

    for (uint32_t b = 0u; b < op->batch; ++b) {
        const float *xb = nullptr;
        if (op->x_dtype == FTQ_DTYPE_F32 && x_tmp == nullptr) {
            xb = reinterpret_cast<const float *>(
                static_cast<const uint8_t *>(x_base) + (size_t)b * (size_t)res.x_stride_bytes);
        } else {
            convert_x_row_to_f32(op, b, w->fmt.cols, pc, res, x_base, x_scales_base, x_tmp);
            xb = x_tmp;
        }
        float *wu_b = wu_all + (size_t)b * u_elems;
        if (!need_glu || res.external_up) {
            st = w_is_pt
                ? pt_gemv_f32_range(w, xb, wu_b, res.row_begin, res.row_end, &sub_exec)
                : gemv_f32_range_validated(w, *w_lut, xb, wu_b, res.row_begin, res.row_end, res.x_stored_i8, &sub_exec);
            if (st != FTQ_OK) { if (own_mem) std::free(tmp_mem); return st; }
        } else if (packed_full_fast) {
            st = w_is_pt
                ? pt_gemv_f32_range(w, xb, wu_b, 0u, w->fmt.rows, &sub_exec)
                : gemv_f32_range_validated(w, *w_lut, xb, wu_b, 0u, w->fmt.rows, res.x_stored_i8, &sub_exec);
            if (st != FTQ_OK) { if (own_mem) std::free(tmp_mem); return st; }
        } else if (res.is_packed) {
            const uint32_t g_b = res.is_swapped ? (res.out_rows + res.row_begin) : res.row_begin;
            const uint32_t u_b = res.is_swapped ? res.row_begin : (res.out_rows + res.row_begin);
            float *wg_b = wg_all + (size_t)b * g_elems;
            st = w_is_pt
                ? pt_gemv_f32_range(w, xb, wu_b, u_b, u_b + res.n_slice, &sub_exec)
                : gemv_f32_range_validated(w, *w_lut, xb, wu_b, u_b, u_b + res.n_slice, res.x_stored_i8, &sub_exec);
            if (st != FTQ_OK) { if (own_mem) std::free(tmp_mem); return st; }
            st = w_is_pt
                ? pt_gemv_f32_range(w, xb, wg_b, g_b, g_b + res.n_slice, &sub_exec)
                : gemv_f32_range_validated(w, *w_lut, xb, wg_b, g_b, g_b + res.n_slice, res.x_stored_i8, &sub_exec);
            if (st != FTQ_OK) { if (own_mem) std::free(tmp_mem); return st; }
        } else {
            float *wg_b = wg_all + (size_t)b * g_elems;
            st = w_is_pt
                ? pt_gemv_f32_range(w, xb, wu_b, res.row_begin, res.row_end, &sub_exec)
                : gemv_f32_range_validated(w, *w_lut, xb, wu_b, res.row_begin, res.row_end, res.x_stored_i8, &sub_exec);
            if (st != FTQ_OK) { if (own_mem) std::free(tmp_mem); return st; }
            st = wg_is_pt
                ? pt_gemv_f32_range(w_gate, xb, wg_b, res.row_begin, res.row_end, &sub_exec)
                : gemv_f32_range_validated(w_gate, *w_gate_lut, xb, wg_b, res.row_begin, res.row_end, res.x_stored_i8, &sub_exec);
            if (st != FTQ_OK) { if (own_mem) std::free(tmp_mem); return st; }
        }
    }

    const auto &kt = get_kernels();
    const uint32_t n_slice = res.n_slice;
    for (uint32_t b = 0u; b < op->batch; ++b) {
        float *wu_b = wu_all + (size_t)b * u_elems;
        if (!res.has_epi) {
            store_y_row_from_f32(op, b, n_slice, res, wu_b, y_base, kt);
            continue;
        }
        const ftq_epilogue *epi = op->epilogue;
        if (epi->glu_op == FTQ_GLU_NONE || res.external_up) {
            for (uint32_t r = 0u; r < n_slice; ++r) {
                if (res.external_up) {
                    float ext_u = load_dense_bias_elem(res.ext_up_ptr, FTQ_BIAS_FULL, res.eff_ext_up_stride, b, r);
                    wu_b[r] = apply_glu_f32_cpu(epi->glu_op, epi->flags, wu_b[r], ext_u, epi->glu_alpha, epi->glu_limit);
                } else {
                    float bv = load_dense_bias_elem(res.bias_ptr, epi->bias_kind, res.eff_bias_stride, b, r);
                    wu_b[r] += bv;
                }
            }
            store_y_row_from_f32(op, b, n_slice, res, wu_b, y_base, kt);
        } else {
            const float *u_src = packed_full_fast ? (wu_b + (res.is_swapped ? 0u : res.out_rows)) : wu_b;
            const float *g_src = packed_full_fast ? (wu_b + (res.is_swapped ? res.out_rows : 0u)) : (wg_all + (size_t)b * g_elems);
            for (uint32_t r = 0u; r < n_slice; ++r) {
                float g = g_src[r] + load_dense_bias_elem(res.gate_bias_ptr, epi->gate_bias_kind, res.eff_gbias_stride, b, r);
                float u = u_src[r] + load_dense_bias_elem(res.bias_ptr, epi->bias_kind, res.eff_bias_stride, b, r);
                wu_b[r] = apply_glu_f32_cpu(epi->glu_op, epi->flags, g, u, epi->glu_alpha, epi->glu_limit);
            }
            store_y_row_from_f32(op, b, n_slice, res, wu_b, y_base, kt);
        }
    }

    if (own_mem) std::free(tmp_mem);
    return FTQ_OK;
}

ftq_status cpu_get_rows_impl(const ftq_tensor *w, const PairLutF32 *w_lut,
                             const ftq_get_rows_op *op, const ftq_cmd *cmd,
                             bool validate_tensor) {
    if (!w || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_get_rows_op), 4096u);
    if (st != FTQ_OK) return st;
    if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;

    ftq_exec exec{};
    st = exec_from_cmd(cmd, &exec);
    if (st != FTQ_OK) return st;
    if (ftq_format_is_passthrough(&w->fmt)) {
        return pt_get_rows_cpu(w, op, &exec, validate_tensor);
    }
    if (op->n_rows == 0u) {
        return validate_tensor ? validate_gather_tensor(w, nullptr, 0) : FTQ_OK;
    }

    const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    uint64_t min_row_b = (uint64_t)w->fmt.cols * elem_sz;
    uint64_t eff_stride = op->dst_row_stride_bytes ? op->dst_row_stride_bytes : min_row_b;
    uint64_t dst_need = 0;
    if (eff_stride > PTRDIFF_MAX || !safe_mul_u64(op->n_rows - 1u, eff_stride, &dst_need) ||
        !safe_add_u64(dst_need, min_row_b, &dst_need)) return FTQ_ERROR_BAD_SHAPE;
    const void *ids_ptr = nullptr;
    void *dst_ptr = nullptr;
    st = resolve_cpu_buf_const_aligned(op->row_ids, (uint64_t)op->n_rows * sizeof(int32_t), alignof(int32_t), &ids_ptr);
    if (st != FTQ_OK) return st;
    st = resolve_cpu_buf_aligned(op->dst, dst_need, elem_sz, &dst_ptr);
    if (st != FTQ_OK) return st;
    if (!ids_ptr || !dst_ptr) return FTQ_ERROR_INVALID_ARG;

    return get_rows_impl(w, w_lut, static_cast<const int32_t *>(ids_ptr), op->n_rows,
                         (op->dst_dtype == FTQ_DTYPE_F32) ? static_cast<float *>(dst_ptr) : nullptr,
                         (op->dst_dtype == FTQ_DTYPE_F16) ? static_cast<uint16_t *>(dst_ptr) : nullptr,
                         (ptrdiff_t)op->dst_row_stride_bytes, op->flags, &exec, validate_tensor);
}

ftq_status cpu_decode_impl(const ftq_tensor *w, const PairLutF32 *w_lut,
                           const ftq_decode_op *op, const ftq_cmd *cmd,
                           bool validate_tensor,
                           const ResolvedI8Lut *w_i8_lut) {
    if (!w || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_decode_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16 && op->dst_dtype != FTQ_DTYPE_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->domain > FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;
    if ((op->flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_dtype == FTQ_DTYPE_I8 && op->domain != FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;

    ftq_exec exec{};
    st = exec_from_cmd(cmd, &exec);
    if (st != FTQ_OK) return st;
    if (ftq_format_is_passthrough(&w->fmt)) {
        return pt_decode_cpu(w, op, &exec, validate_tensor);
    }

    uint32_t dflags = op->flags;
    if (op->domain == FTQ_DOMAIN_STORED) {
        dflags |= FTQ_DECODE_KEEP_ROTATED;
    }
    if ((dflags & FTQ_DECODE_PADDED) && !(dflags & FTQ_DECODE_KEEP_ROTATED)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (validate_tensor) {
        st = ftq_tensor_validate(w);
        if (st != FTQ_OK) return st;
    }
    const bool row_tile = (w->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t pr = padded_rows_for(w->fmt);
    const uint32_t pc = padded_cols_for(w->fmt);
    const uint32_t tr_step = row_tile ? 1u : FTQ_TILE_DIM;
    const uint32_t total_tr = pr / tr_step;
    const uint32_t tr_end = (op->tile_row_end == 0u) ? total_tr : op->tile_row_end;
    if (op->tile_row_begin >= tr_end || tr_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    const bool padded_out = (dflags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t r0 = op->tile_row_begin * tr_step;
    const uint32_t r1 = tr_end * tr_step;
    const uint32_t out_rows = padded_out ? (r1 - r0)
                                         : ((r0 < w->fmt.rows) ? ((r1 < w->fmt.rows ? r1 : w->fmt.rows) - r0) : 0u);
    const uint32_t out_cols = padded_out ? pc : w->fmt.cols;
    const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F32) ? 4u : ((op->dst_dtype == FTQ_DTYPE_F16) ? 2u : 1u);
    const uint64_t min_row_b = (uint64_t)out_cols * elem_sz;
    const uint64_t eff_stride = op->dst_row_stride_bytes ? op->dst_row_stride_bytes : min_row_b;
    uint64_t dst_need = 0;
    if (eff_stride > PTRDIFF_MAX || !safe_mul_u64(out_rows ? out_rows - 1u : 0u, eff_stride, &dst_need) ||
        !safe_add_u64(dst_need, min_row_b, &dst_need)) return FTQ_ERROR_BAD_SHAPE;
    void *dst_ptr = nullptr;
    st = resolve_cpu_buf_aligned(op->dst, dst_need, elem_sz, &dst_ptr);
    if (st != FTQ_OK) return st;
    if (!dst_ptr) return FTQ_ERROR_INVALID_ARG;

    const ptrdiff_t stride_arg = (ptrdiff_t)eff_stride;
    if (op->dst_dtype == FTQ_DTYPE_F32) {
        return decode_f32_impl(w, w_lut, op->tile_row_begin, op->tile_row_end,
                               static_cast<float *>(dst_ptr), stride_arg, dflags, &exec, false);
    }
    if (op->dst_dtype == FTQ_DTYPE_F16) {
        return decode_f16_impl(w, w_lut, op->tile_row_begin, op->tile_row_end,
                               static_cast<uint16_t *>(dst_ptr), stride_arg, dflags, &exec, false);
    }
    void *scales_ptr = nullptr;
    uint64_t sc_need = (uint64_t)out_rows * sizeof(float);
    st = resolve_cpu_buf_aligned(op->dst_scales, sc_need, alignof(float), &scales_ptr);
    if (st != FTQ_OK) return st;
    if (!scales_ptr) return FTQ_ERROR_INVALID_ARG;
    return dequant_i8_impl(w, w_lut, op->tile_row_begin, op->tile_row_end,
                           static_cast<int8_t *>(dst_ptr), stride_arg,
                           static_cast<float *>(scales_ptr), dflags, &exec, false, w_i8_lut);
}

ftq_status cpu_fwht128_impl(const ftq_fwht128_op *op) {
    if (!op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_fwht128_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) return FTQ_ERROR_BAD_SHAPE;
    if (op->batch == 0u) return FTQ_OK;

    const uint64_t elem_sz = (op->dtype == FTQ_DTYPE_F16) ? 2ull : 4ull;
    uint64_t tot_elems = 0u, data_need = 0u;
    if (!safe_mul_u64((uint64_t)op->batch, (uint64_t)op->padded_width, &tot_elems) ||
        !safe_mul_u64(tot_elems, elem_sz, &data_need)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    void *data_ptr = nullptr;
    const void *signs_ptr = nullptr;
    st = resolve_cpu_buf(op->data, data_need, &data_ptr);
    if (st != FTQ_OK) return st;
    if (!data_ptr) return FTQ_ERROR_INVALID_ARG;
    if (op->signs.handle != 0u) {
        st = resolve_cpu_buf_const(op->signs, (uint64_t)(op->padded_width / 8u), &signs_ptr);
        if (st != FTQ_OK) return st;
    }

    const auto &kt = get_kernels();
    const size_t n_blk_row = (size_t)(op->padded_width / FTQ_FWHT_BLOCK);
    const uint8_t *ps = static_cast<const uint8_t *>(signs_ptr);
    if (op->dtype == FTQ_DTYPE_F32) {
        float *f = static_cast<float *>(data_ptr);
        for (uint32_t b = 0u; b < op->batch; ++b) {
            kt.fwht128_f32(f + (size_t)b * op->padded_width, n_blk_row, ps, op->pre_sign);
        }
        return FTQ_OK;
    }

    float *tmp = static_cast<float *>(std::malloc((size_t)op->padded_width * sizeof(float)));
    if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
    uint16_t *h = static_cast<uint16_t *>(data_ptr);
    for (uint32_t b = 0u; b < op->batch; ++b) {
        uint16_t *row = h + (size_t)b * op->padded_width;
        for (uint32_t c = 0u; c < op->padded_width; ++c) tmp[c] = fp16_to_fp32(row[c]);
        kt.fwht128_f32(tmp, n_blk_row, ps, op->pre_sign);
        if (kt.f32_to_f16_row) {
            kt.f32_to_f16_row(tmp, row, op->padded_width);
        } else {
            for (uint32_t c = 0u; c < op->padded_width; ++c) row[c] = fp32_to_fp16(tmp[c]);
        }
    }
    std::free(tmp);
    return FTQ_OK;
}

ftq_status cpu_quantize_act_impl(const ftq_quantize_act_op *op) {
    if (!op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_quantize_act_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;

    bool has_rot_in = false;
    uint32_t rot_cols = op->cols;
    const uint8_t *signs_in = nullptr;
    if (op->w_rot_ref != nullptr) {
        if (op->w_rot_ref->magic != FTQ_WEIGHT_MAGIC ||
            op->w_rot_ref->backend != FTQ_BACKEND_CPU ||
            op->w_rot_ref->impl == nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }
        const auto *wd = static_cast<const CpuWeightData *>(op->w_rot_ref->impl);
        if (op->cols != wd->tensor.fmt.cols) return FTQ_ERROR_BAD_SHAPE;
        has_rot_in = (wd->tensor.fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
        rot_cols = has_rot_in ? wd->padded_cols : op->cols;
        signs_in = wd->tensor.signs_in;
    }

    if (op->out_act_desc != nullptr) {
        if (op->out_act_desc->struct_size < (uint32_t)sizeof(ftq_act_i8_desc) ||
            op->out_act_desc->struct_size > 4096u) {
            return FTQ_ERROR_ABI_MISMATCH;
        }
        ftq_act_i8_desc_init(op->out_act_desc);
        op->out_act_desc->domain = has_rot_in ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
        op->out_act_desc->group_size = 0u;
        op->out_act_desc->scale_kind = FTQ_SCALE_FP32;
        op->out_act_desc->q_row_stride_bytes = rot_cols;
        op->out_act_desc->scale_row_stride_bytes = sizeof(float);
    }
    if (op->batch == 0u || op->cols == 0u) return FTQ_OK;

    const size_t x_elem_sz = (op->x_dtype == FTQ_DTYPE_F16) ? 2u : 4u;
    uint64_t eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : ((uint64_t)op->cols * x_elem_sz);
    st = validate_row_stride_bytes((ptrdiff_t)eff_xs, x_elem_sz, op->cols, op->batch);
    if (st != FTQ_OK) return st;

    uint64_t x_need = (uint64_t)(op->batch - 1u) * eff_xs + (uint64_t)op->cols * x_elem_sz;
    uint64_t q_need = 0u, sc_need = 0u;
    if (!safe_mul_u64((uint64_t)op->batch, (uint64_t)rot_cols, &q_need) ||
        !safe_mul_u64((uint64_t)op->batch, sizeof(float), &sc_need)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const void *x_ptr = nullptr;
    void *q_ptr = nullptr;
    void *sc_ptr = nullptr;
    st = resolve_cpu_buf_const(op->x, x_need, &x_ptr);
    if (st != FTQ_OK) return st;
    st = resolve_cpu_buf(op->out_qx, q_need, &q_ptr);
    if (st != FTQ_OK) return st;
    st = resolve_cpu_buf(op->out_scales, sc_need, &sc_ptr);
    if (st != FTQ_OK) return st;
    if (!x_ptr || !q_ptr || !sc_ptr) return FTQ_ERROR_INVALID_ARG;

    float *tmp = static_cast<float *>(std::malloc((size_t)rot_cols * sizeof(float)));
    if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
    const auto &kt = get_kernels();
    for (uint32_t b = 0u; b < op->batch; ++b) {
        const uint8_t *src_b = static_cast<const uint8_t *>(x_ptr) + (size_t)b * (size_t)eff_xs;
        if (op->x_dtype == FTQ_DTYPE_F32) {
            std::memcpy(tmp, src_b, (size_t)op->cols * sizeof(float));
        } else {
            const uint16_t *hs = reinterpret_cast<const uint16_t *>(src_b);
            for (uint32_t c = 0u; c < op->cols; ++c) tmp[c] = fp16_to_fp32(hs[c]);
        }
        if (rot_cols > op->cols) std::memset(tmp + op->cols, 0, (size_t)(rot_cols - op->cols) * sizeof(float));
        if (has_rot_in) kt.fwht128_f32(tmp, rot_cols / FTQ_FWHT_BLOCK, signs_in, 1);

        int8_t *dst_q = static_cast<int8_t *>(q_ptr) + (size_t)b * rot_cols;
        float *dst_sc = static_cast<float *>(sc_ptr) + b;
        if (kt.quantize_row_absmax_i8) {
            kt.quantize_row_absmax_i8(tmp, dst_q, rot_cols, dst_sc);
        } else {
            float mx = 0.0f;
            for (uint32_t c = 0u; c < rot_cols; ++c) {
                float a = std::fabs(tmp[c]);
                if (a > mx) mx = a;
            }
            quantize_row_absmax_i8_from_absmax_scalar(tmp, dst_q, rot_cols, mx, dst_sc);
        }
    }
    std::free(tmp);
    return FTQ_OK;
}

ftq_status cpu_op_check_impl(const ftq_op_check_arg *arg, ftq_op_requirements *out_req) {
    if (!arg || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(arg, arg->struct_size, (uint32_t)sizeof(ftq_op_check_arg), 4096u);
    if (st != FTQ_OK) return st;
    if (out_req->struct_size < sizeof(ftq_op_requirements) || out_req->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    ftq_op_requirements_init(out_req);
    out_req->scratch_align = 64u;

    auto reject = [&](ftq_status r) -> ftq_status {
        out_req->supported = 0u;
        out_req->reject_reason = r;
        return FTQ_OK;
    };

    switch (arg->op_kind) {
        case FTQ_OP_LINEAR: {
            if (!arg->weight || arg->weight->magic != FTQ_WEIGHT_MAGIC ||
                arg->weight->backend != FTQ_BACKEND_CPU || !arg->weight->impl || !arg->op_desc) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            const auto *wd = static_cast<const CpuWeightData *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_linear_op *>(arg->op_desc);
            st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_linear_op), 4096u);
            if (st != FTQ_OK) return reject(st);
            const ftq_tensor *wg = nullptr;
            if (op->epilogue != nullptr) {
                st = validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                         (uint32_t)sizeof(ftq_epilogue), 4096u);
                if (st != FTQ_OK) return reject(st);
                if (op->epilogue->w_gate != nullptr) {
                    if (op->epilogue->w_gate->magic != FTQ_WEIGHT_MAGIC ||
                        op->epilogue->w_gate->backend != FTQ_BACKEND_CPU ||
                        !op->epilogue->w_gate->impl) {
                        return reject(FTQ_ERROR_INVALID_ARG);
                    }
                    wg = &static_cast<const CpuWeightData *>(op->epilogue->w_gate->impl)->tensor;
                }
            }
            LinearResolved res{};
            st = validate_linear_params(&wd->tensor, wg, op, false, false, &res);
            if (st != FTQ_OK) return reject(st);
            const bool any_pt = ftq_format_is_passthrough(&wd->tensor.fmt) ||
                                (wg != nullptr && ftq_format_is_passthrough(&wg->fmt));
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = (res.has_epi && res.is_packed)
                ? FTQ_PATH_PACKED_GLU
                : (any_pt ? FTQ_PATH_PASSTHROUGH_F32 : FTQ_PATH_F32);
            size_t ws_b = 0u, ws_a = 64u;
            if (ftq_workspace_size(FTQ_OP_LINEAR, &wd->tensor.fmt, nullptr, 1u, &ws_b, &ws_a) == FTQ_OK) {
                out_req->scratch_bytes = (uint64_t)ws_b;
                out_req->scratch_align = (uint64_t)ws_a;
            }
            return FTQ_OK;
        }
        case FTQ_OP_GET_ROWS: {
            if (!arg->weight || arg->weight->magic != FTQ_WEIGHT_MAGIC ||
                arg->weight->backend != FTQ_BACKEND_CPU || !arg->weight->impl || !arg->op_desc) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            const auto *wd = static_cast<const CpuWeightData *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_get_rows_op *>(arg->op_desc);
            st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_get_rows_op), 4096u);
            if (st != FTQ_OK) return reject(st);
            if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
            if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16) return reject(FTQ_ERROR_UNSUPPORTED);
            const bool is_pt = ftq_format_is_passthrough(&wd->tensor.fmt) != 0;
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = is_pt
                ? FTQ_PATH_PASSTHROUGH_F32
                : ((wd->tensor.fmt.flags & FTQ_FLAG_ROW_TILE) ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32);
            out_req->scratch_bytes = is_pt ? 0ull
                : ((uint64_t)wd->padded_cols * sizeof(float) +
                   ((wd->tensor.fmt.flags & FTQ_FLAG_ROT_OUT_128) ? (128ull * 128ull * sizeof(float))
                                                                  : (15ull * wd->padded_cols * sizeof(float))));
            return FTQ_OK;
        }
        case FTQ_OP_DECODE: {
            if (!arg->weight || arg->weight->magic != FTQ_WEIGHT_MAGIC ||
                arg->weight->backend != FTQ_BACKEND_CPU || !arg->weight->impl || !arg->op_desc) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            const auto *wd = static_cast<const CpuWeightData *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_decode_op *>(arg->op_desc);
            st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_decode_op), 4096u);
            if (st != FTQ_OK) return reject(st);
            if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16 && op->dst_dtype != FTQ_DTYPE_I8) {
                return reject(FTQ_ERROR_UNSUPPORTED);
            }
            if (op->domain > FTQ_DOMAIN_STORED) return reject(FTQ_ERROR_UNSUPPORTED);
            if (ftq_format_is_passthrough(&wd->tensor.fmt)) {
                uint32_t r0 = 0u, r1 = 0u;
                st = pt_validate_decode_op(&wd->tensor, op, &r0, &r1);
                if (st != FTQ_OK) return reject(st);
                out_req->supported = 1u;
                out_req->reject_reason = FTQ_OK;
                out_req->selected_path = FTQ_PATH_PASSTHROUGH_F32;
                out_req->scratch_bytes = (uint64_t)wd->tensor.fmt.cols * sizeof(float);
                out_req->scratch_align = 64u;
                return FTQ_OK;
            }
            if (op->dst_dtype == FTQ_DTYPE_I8 &&
                (op->domain != FTQ_DOMAIN_STORED || (wd->tensor.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u)) {
                return reject(FTQ_ERROR_UNSUPPORTED);
            }
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = (wd->tensor.fmt.flags & FTQ_FLAG_ROW_TILE) ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
            size_t ws_b = 0u, ws_a = 64u;
            if (ftq_workspace_size(FTQ_OP_DECODE, &wd->tensor.fmt, nullptr, 1u, &ws_b, &ws_a) == FTQ_OK) {
                out_req->scratch_bytes = (uint64_t)ws_b;
                out_req->scratch_align = (uint64_t)ws_a;
            }
            return FTQ_OK;
        }
        case FTQ_OP_FWHT128: {
            if (!arg->op_desc) return reject(FTQ_ERROR_INVALID_ARG);
            const auto *op = static_cast<const ftq_fwht128_op *>(arg->op_desc);
            st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_fwht128_op), 4096u);
            if (st != FTQ_OK) return reject(st);
            if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) return reject(FTQ_ERROR_UNSUPPORTED);
            if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) return reject(FTQ_ERROR_BAD_SHAPE);
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = FTQ_PATH_F32;
            return FTQ_OK;
        }
        case FTQ_OP_QUANTIZE_ACT: {
            if (!arg->op_desc) return reject(FTQ_ERROR_INVALID_ARG);
            const auto *op = static_cast<const ftq_quantize_act_op *>(arg->op_desc);
            st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_quantize_act_op), 4096u);
            if (st != FTQ_OK) return reject(st);
            if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16) return reject(FTQ_ERROR_UNSUPPORTED);
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = FTQ_PATH_F32;
            return FTQ_OK;
        }
        case FTQ_OP_ENCODE:
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = FTQ_PATH_F32;
            return FTQ_OK;
        default:
            return reject(FTQ_ERROR_UNSUPPORTED);
    }
}

} // namespace ftq_internal
