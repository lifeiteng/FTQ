// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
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
void gemv_tilerow_f32_scalar(const uint8_t *tilerow_bytes, uint32_t tiles_per_row,
                             uint32_t nc, uint32_t fb, float fine_delta,
                             const PairLutF32 &lut, const float row_scales[16],
                             const float *x, float y_out[16], uint32_t valid_rows) {
    const uint32_t coarse_words_n = nc >> 1;
    const uint32_t tile_bytes = 4u * (coarse_words_n + 8u * fb);
    const float fhalf = fb ? (float)((1u << fb) - 1u) * 0.5f : 0.0f;

    float acc_c[16] = {0};
    float acc_f[16] = {0};

    for (uint32_t tc = 0; tc < tiles_per_row; tc++) {
        const uint8_t *tb = tilerow_bytes + (size_t)tc * tile_bytes;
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
    kt.gemv_tilerow_f32 = gemv_tilerow_f32_scalar;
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
    uint8_t  fb;
    uint32_t tile_bytes;
    float    fine_delta;
};

TileRowInfo get_tilerow_info(const ftq_tensor *t, uint32_t tr, uint32_t tiles_per_row) {
    TileRowInfo info{};
    ftq_rate_spec rs{};
    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        const ftq_row_meta &rm = t->row_meta[tr];
        ftq_rate_info(rm.rate_q3, &rs);
        info.byte_offset = rm.byte_offset;
        info.fine_delta  = (rm.fine_delta > 0.0f) ? rm.fine_delta : rs.default_delta;
    } else {
        ftq_rate_info(t->fmt.rate_q3, &rs);
        info.byte_offset = (uint64_t)tr * (uint64_t)tiles_per_row * rs.tile_bytes;
        info.fine_delta  = (t->fmt.fine_delta > 0.0f) ? t->fmt.fine_delta : rs.default_delta;
    }
    info.nc = rs.nc;
    info.fb = rs.fine_bits;
    info.tile_bytes = rs.tile_bytes;
    return info;
}

struct DecodeCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut;
    uint32_t tr_begin;
    uint32_t pr, pc, tiles_per_row;
    float *dst;
    ptrdiff_t dst_stride_floats;
    bool unrotate_in;
    bool decode_full_padded;
};

void decode_tilerow_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<DecodeCtx *>(vctx);
    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t valid_rows = (row0 + 16u <= c->t->fmt.rows) ? 16u
                            : (row0 < c->t->fmt.rows ? (c->t->fmt.rows - row0) : 0u);
        uint32_t decode_rows = c->decode_full_padded ? 16u : valid_rows;
        if (decode_rows == 0u) continue;

        TileRowInfo ri = get_tilerow_info(c->t, tr, c->tiles_per_row);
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
                                   ri.nc, ri.fb, ri.fine_delta, c->lut, scales,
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

struct GemvCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut;
    uint32_t pr, pc, tiles_per_row;
    const float *x_rot;
    float *y_rot;
    bool keep_padded_rows;
};

void gemv_tilerow_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<GemvCtx *>(vctx);
    for (uint32_t tr = begin; tr < end; tr++) {
        uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t vrows = c->keep_padded_rows ? 16u
                       : ((row0 + 16u <= c->t->fmt.rows) ? 16u
                          : (row0 < c->t->fmt.rows ? (c->t->fmt.rows - row0) : 0u));
        if (vrows == 0u) continue;
        TileRowInfo ri = get_tilerow_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
        float y16[16] = {0};
        c->kt->gemv_tilerow_f32(c->t->payload + ri.byte_offset, c->tiles_per_row,
                                ri.nc, ri.fb, ri.fine_delta, c->lut, scales,
                                c->x_rot, y16, vrows);
        for (uint32_t r = 0; r < vrows; r++) c->y_rot[row0 + r] = y16[r];
    }
}

} // namespace

extern "C" {

FTQ_API uint32_t ftq_cpu_features(void) {
    return ftq_internal::get_kernels().isa_bits;
}

FTQ_API ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt,
                                      const ftq_encode_opts *opts, uint32_t n_workers,
                                      size_t *out_bytes, size_t *out_align) {
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;
    if (!out_bytes || !out_align) return FTQ_E_INVALID_ARG;
    if (n_workers == 0u) n_workers = 1u;

    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    *out_align = 64u;

    if (op == FTQ_OP_DECODE) {
        /* Needed only if unrotating ROT_OUT_128 or ROT_IN_128 with non-multiple shape */
        size_t need = 0;
        if (fmt->flags & FTQ_F_ROT_BOTH_128) {
            size_t elems = 0;
            if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &elems) ||
                !ftq_internal::safe_mul_size(elems, sizeof(float), &need))
                return FTQ_E_BAD_SHAPE;
        }
        *out_bytes = need;
        return FTQ_OK;
    }
    if (op == FTQ_OP_GEMV) {
        size_t rc = 0, bytes = 0, need = 0;
        if (!ftq_internal::safe_add_size((size_t)pc, (size_t)pr, &rc) ||
            !ftq_internal::safe_mul_size(rc, sizeof(float), &bytes) ||
            !ftq_internal::safe_add_size(bytes, 128u, &need))
            return FTQ_E_BAD_SHAPE;
        *out_bytes = need;
        return FTQ_OK;
    }
    if (op == FTQ_OP_ENCODE) {
        uint32_t qual = opts ? opts->quality : FTQ_QUALITY_EXACT;
        bool has_ldlq = opts && (opts->weight_kind == FTQ_WEIGHT_LDLQ);
        size_t per_worker = 0;
        if (qual == FTQ_QUALITY_EXACT) {
            per_worker = (size_t)(65536u * (3u * sizeof(float) + 129u * sizeof(uint8_t)) + 4096u);
        } else {
            size_t beam = (qual == FTQ_QUALITY_FAST) ? 512u : 2048u;
            per_worker = beam * (2u * sizeof(uint16_t) + 2u * sizeof(float) + 128u * sizeof(uint32_t) + 64u * 8u) + 4096u;
        }
        if (has_ldlq) {
            size_t ldlq_b = 0;
            if (!ftq_internal::safe_mul_size((size_t)16u * sizeof(float), (size_t)pc, &ldlq_b) ||
                !ftq_internal::safe_add_size(per_worker, ldlq_b + 64u, &per_worker))
                return FTQ_E_BAD_SHAPE;
        }
        per_worker = (per_worker + 63u) & ~63ull;
        size_t elems = 0, w_bytes = 0, workers_bytes = 0, tmp = 0, total = 0;
        if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(float), &w_bytes) ||
            !ftq_internal::safe_mul_size((size_t)n_workers, per_worker, &workers_bytes) ||
            !ftq_internal::safe_add_size(w_bytes, workers_bytes, &tmp) ||
            !ftq_internal::safe_add_size(tmp, 4096u, &total))
            return FTQ_E_BAD_SHAPE;
        *out_bytes = total;
        return FTQ_OK;
    }
    return FTQ_E_INVALID_ARG;
}

FTQ_API ftq_status ftq_decode_f32(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                  float *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!dst) return FTQ_E_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_E_INVALID_ARG;
    if (decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) return FTQ_E_INVALID_ARG;

    bool keep_rot   = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    bool padded_out = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded_out && !keep_rot) return FTQ_E_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t total_tr = pr / FTQ_TILE_DIM;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_E_INVALID_ARG;

    uint32_t row0 = tile_row_begin * FTQ_TILE_DIM;
    uint32_t row1 = tile_row_end * FTQ_TILE_DIM;
    uint32_t out_rows = padded_out ? (row1 - row0)
                                   : ((row0 < t->fmt.rows) ? ((row1 < t->fmt.rows ? row1 : t->fmt.rows) - row0) : 0u);
    uint32_t out_cols = padded_out ? pc : t->fmt.cols;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(float), out_cols,
                                                 out_rows ? out_rows : 1u);
    if (st != FTQ_OK) return st;

    bool need_rot_in  = (!keep_rot) && ((t->fmt.flags & FTQ_F_ROT_IN_128) != 0u);
    bool need_rot_out = (!keep_rot) && ((t->fmt.flags & FTQ_F_ROT_OUT_128) != 0u);

    const auto &kt = ftq_internal::get_kernels();
    DecodeCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ftq_internal::resolve_lut_f32(t, ctx.lut);
    ctx.tr_begin = tile_row_begin;
    ctx.pr = pr;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / FTQ_TILE_DIM;

    /* If output rotation is active or padded_cols > cols with input rotation, decode into temp buffer first */
    bool need_tmp = need_rot_out || (need_rot_in && (pc > t->fmt.cols || pr > t->fmt.rows));
    float *tmp_buf = nullptr;
    bool own_tmp = false;

    if (need_tmp) {
        if (need_rot_out && (tile_row_begin != 0u || tile_row_end != total_tr)) {
            /* Output FWHT-128 couples 128 rows (8 tile rows); require aligned 8-tile-row range */
            if ((tile_row_begin % 8u) != 0u || (tile_row_end % 8u) != 0u) return FTQ_E_INVALID_ARG;
        }
        uint32_t sub_rows = (tile_row_end - tile_row_begin) * FTQ_TILE_DIM;
        size_t sub_elems = 0, need_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)sub_rows, (size_t)pc, &sub_elems) ||
            !ftq_internal::safe_mul_size(sub_elems, sizeof(float), &need_bytes))
            return FTQ_E_BAD_SHAPE;
        if (exec && exec->ws && exec->ws_bytes >= need_bytes) {
            tmp_buf = static_cast<float *>(exec->ws);
        } else {
            tmp_buf = static_cast<float *>(std::malloc(need_bytes));
            if (!tmp_buf) return FTQ_E_OUT_OF_MEMORY;
            own_tmp = true;
        }
        ctx.dst = tmp_buf;
        ctx.dst_stride_floats = (ptrdiff_t)pc;
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_padded = true;
        run_pfor(exec, decode_tilerow_task, &ctx, tile_row_end - tile_row_begin);

        if (need_rot_out) {
            /* Inverse of R_out = H_128 diag(s_out) on columns of W: apply H_128 then diag(s_out) along rows */
            uint32_t sub_blocks = sub_rows / FTQ_FWHT_BLOCK;
            float col[FTQ_FWHT_BLOCK];
            for (uint32_t rb = 0; rb < sub_blocks; rb++) {
                uint32_t base_r = rb * FTQ_FWHT_BLOCK;
                const uint8_t *s_ptr = t->signs_out + (tile_row_begin * FTQ_TILE_DIM + base_r) / 8u;
                for (uint32_t c = 0; c < pc; c++) {
                    for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) col[i] = tmp_buf[(size_t)(base_r + i) * pc + c];
                    kt.fwht128_f32(col, 1u, s_ptr, 0);
                    for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) tmp_buf[(size_t)(base_r + i) * pc + c] = col[i];
                }
            }
        }
        ptrdiff_t dstride = dst_row_stride_bytes / (ptrdiff_t)sizeof(float);
        uint32_t out_r0 = tile_row_begin * FTQ_TILE_DIM;
        for (uint32_t i = 0; i < sub_rows; i++) {
            if (out_r0 + i >= t->fmt.rows) break;
            std::memcpy(dst + (ptrdiff_t)i * dstride, tmp_buf + (size_t)i * pc, (size_t)t->fmt.cols * sizeof(float));
        }
        if (own_tmp) std::free(tmp_buf);
    } else {
        ctx.dst = dst;
        ctx.dst_stride_floats = dst_row_stride_bytes / (ptrdiff_t)sizeof(float);
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_padded = need_rot_in || padded_out;
        run_pfor(exec, decode_tilerow_task, &ctx, tile_row_end - tile_row_begin);
    }
    return FTQ_OK;
}

FTQ_API ftq_status ftq_decode_f16(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                  uint16_t *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!dst) return FTQ_E_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_E_INVALID_ARG;
    if (decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) return FTQ_E_INVALID_ARG;

    bool keep_rot   = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    bool padded_out = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded_out && !keep_rot) return FTQ_E_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t total_tr = pr / FTQ_TILE_DIM;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_E_INVALID_ARG;

    uint32_t row0 = tile_row_begin * FTQ_TILE_DIM;
    uint32_t row1 = tile_row_end * FTQ_TILE_DIM;
    uint32_t nrows = padded_out ? (row1 - row0)
                                : ((row0 < t->fmt.rows) ? ((row1 < t->fmt.rows ? row1 : t->fmt.rows) - row0) : 0u);
    uint32_t ncols = padded_out ? pc : t->fmt.cols;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), ncols,
                                                 nrows ? nrows : 1u);
    if (st != FTQ_OK) return st;
    if (nrows == 0u) return FTQ_OK;
    size_t elems = 0, tmp_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)nrows, (size_t)ncols, &elems) ||
        !ftq_internal::safe_mul_size(elems, sizeof(float), &tmp_bytes))
        return FTQ_E_BAD_SHAPE;
    float *tmp = static_cast<float *>(std::malloc(tmp_bytes));
    if (!tmp) return FTQ_E_OUT_OF_MEMORY;

    st = ftq_decode_f32(t, tile_row_begin, tile_row_end, tmp,
                        (ptrdiff_t)ncols * (ptrdiff_t)sizeof(float), decode_flags, exec);
    if (st == FTQ_OK) {
        ptrdiff_t dstride = dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t);
        for (uint32_t r = 0; r < nrows; r++) {
            uint16_t *out_r = dst + (ptrdiff_t)r * dstride;
            const float *src_r = tmp + (size_t)r * ncols;
            for (uint32_t c = 0; c < ncols; c++) out_r[c] = ftq_internal::fp32_to_fp16(src_r[c]);
        }
    }
    std::free(tmp);
    return st;
}

namespace {
struct DequantI8Ctx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut_f32;
    int8_t lut_a_i8[FTQ_LUT_MAX_ENTRIES];
    int8_t lut_b_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_shift;
    uint32_t i8_mask;
    uint32_t tr_begin;
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t pc;
    uint32_t tiles_per_row;
    int8_t *dst_q8;
    ptrdiff_t dst_stride;
    float *dst_scales;
    float *worker_scratch;       /* Pre-allocated [n_workers * 16 * out_cols] floats when fallback needed */
    size_t worker_stride_floats; /* 16 * out_cols */
    uint32_t n_workers;
};

static void dequant_i8_tilerow_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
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
        TileRowInfo ri = get_tilerow_info(c->t, tr, c->tiles_per_row);
        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;

        int half_step = 0;
        bool direct_i8 = ftq_internal::is_row_exact_int8_grid(c->t->fmt.lut_kind, ri.fb, ri.fine_delta, &half_step);
        uint16_t fallback_mask = direct_i8 ? 0u : (uint16_t)((1u << valid_rows) - 1u);

        if (direct_i8) {
            const uint32_t coarse_words_n = ri.nc >> 1;
            const int Lf_m1 = (1 << ri.fb) - 1;
            for (uint32_t r = 0; r < valid_rows; r++) {
                c->dst_scales[out_row0 + r] = ftq_internal::load_row_scale(c->t, row0 + r) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
            }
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
                    if (ri.fb) ftq_internal::ftq_unpack_fine_row16(fine_base, r, ri.fb, u);
                    int8_t *out_r = c->dst_q8 + (ptrdiff_t)(out_row0 + r) * c->dst_stride + col0;
                    for (uint32_t i = 0; i < 8u; i++) {
                        uint16_t s = (ri.nc == 32u)
                            ? (uint16_t)(((((uint64_t)(cw[(r - 1u) & 15u] & 0xFFFFu) << 32) | (uint64_t)cw[r]) >> (28u - 4u * i)) & 0xFFFFu)
                            : ftq_internal::ftq_extract_state_tb(cw, ftq_internal::ftq_pair_end_bit(r * 8u + i, ri.nc), ri.nc);
                        uint32_t h = (uint32_t)s * FTQ_FIB_HASH;
                        uint32_t m = (h >> c->i8_shift) & c->i8_mask;
                        int64_t q0 = (h & 0x00008000u) ? -(int64_t)c->lut_a_i8[m] : (int64_t)c->lut_a_i8[m];
                        int64_t q1 = (h & 0x80000000u) ? -(int64_t)c->lut_b_i8[m] : (int64_t)c->lut_b_i8[m];
                        if (ri.fb) {
                            q0 += (int64_t)(2 * (int)u[2u * i] - Lf_m1) * (int64_t)half_step;
                            q1 += (int64_t)(2 * (int)u[2u * i + 1u] - Lf_m1) * (int64_t)half_step;
                        }
                        if (2u * i < valid_cols) {
                            if (q0 < -127 || q0 > 127) {
                                fallback_mask |= (uint16_t)(1u << r);
                                q0 = (q0 < -127) ? -127 : 127;
                            }
                            out_r[2u * i] = (int8_t)q0;
                        }
                        if (2u * i + 1u < valid_cols) {
                            if (q1 < -127 || q1 > 127) {
                                fallback_mask |= (uint16_t)(1u << r);
                                q1 = (q1 < -127) ? -127 : 127;
                            }
                            out_r[2u * i + 1u] = (int8_t)q1;
                        }
                    }
                }
            }
        }
        if (fallback_mask != 0u) {
            /* Two-pass FP32 -> per-row absmax -> INT8 fallback (off-grid rows, or rare rows whose
             * unclipped coarse+fine exceeded [-127, 127] so exact-grid scaling would have clipped). */
            float scales[16];
            for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
            float *row_buf = c->worker_scratch + (size_t)wid * c->worker_stride_floats;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * 16u;
                if (col0 >= cols) break;
                uint32_t valid_cols = (cols - col0 < 16u) ? (cols - col0) : 16u;
                c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                       ri.nc, ri.fb, ri.fine_delta, c->lut_f32, scales,
                                       row_buf + col0, (ptrdiff_t)cols, valid_rows, valid_cols);
            }
            for (uint32_t r = 0; r < valid_rows; r++) {
                if ((fallback_mask & (uint16_t)(1u << r)) == 0u) continue;
                const float *row = row_buf + (size_t)r * cols;
                float mx = 0.0f;
                for (uint32_t col = 0; col < cols; col++) {
                    float a = std::fabs(row[col]);
                    if (a > mx) mx = a;
                }
                float sc = mx > 0.0f ? (mx / 127.0f) : 0.0f;
                float inv_sc = sc > 0.0f ? (127.0f / mx) : 0.0f;
                c->dst_scales[out_row0 + r] = sc;
                int8_t *out_r = c->dst_q8 + (ptrdiff_t)(out_row0 + r) * c->dst_stride;
                for (uint32_t col = 0; col < cols; col++) {
                    int q = (int)std::lrintf(row[col] * inv_sc);
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    out_r[col] = (int8_t)q;
                }
            }
        }
    }
}
} // namespace

FTQ_API ftq_status ftq_dequant_i8_ex(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                     int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                     float *dst_row_scales, uint32_t dequant_flags,
                                     const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!dst_q8 || !dst_row_scales) return FTQ_E_INVALID_ARG;
    if ((dequant_flags & ~FTQ_DEQUANT_PADDED) != 0u) return FTQ_E_UNSUPPORTED;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_E_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t total_tr = pr / FTQ_TILE_DIM;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_E_INVALID_ARG;

    const bool padded = (dequant_flags & FTQ_DEQUANT_PADDED) != 0u;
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
    bool need_fallback_scratch = false;
    for (uint32_t tr = tile_row_begin; tr < tile_row_end; tr++) {
        TileRowInfo ri = get_tilerow_info(t, tr, tiles_per_row);
        /* Also pre-allocate per-worker scratch when fb > 0 so any row whose unclipped coarse+fine
         * exceeds [-127, 127] can safely fall back to per-row absmax without allocation in worker. */
        if (ri.fb > 0u || !ftq_internal::is_row_exact_int8_grid(t->fmt.lut_kind, ri.fb, ri.fine_delta)) {
            need_fallback_scratch = true;
            break;
        }
    }

    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
    float *scratch = nullptr;
    bool own_scratch = false;
    size_t per_worker_floats = (size_t)FTQ_TILE_DIM * (size_t)out_cols;
    if (need_fallback_scratch) {
        size_t tot_floats = 0, tot_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)nw, per_worker_floats, &tot_floats) ||
            !ftq_internal::safe_mul_size(tot_floats, sizeof(float), &tot_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }
        if (exec && exec->ws && exec->ws_bytes >= tot_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            scratch = static_cast<float *>(exec->ws);
        } else {
            scratch = static_cast<float *>(std::malloc(tot_bytes));
            if (!scratch) return FTQ_E_OUT_OF_MEMORY;
            own_scratch = true;
        }
    }

    DequantI8Ctx ctx{};
    ctx.t = t;
    ctx.kt = &ftq_internal::get_kernels();
    if (ftq_internal::is_lut_int8(t->fmt.lut_kind)) {
        ftq_internal::resolve_lut_i8(t, ctx.lut_a_i8, ctx.lut_b_i8, &ctx.i8_shift, &ctx.i8_mask);
    }
    ftq_internal::resolve_lut_f32(t, ctx.lut_f32);
    ctx.tr_begin = tile_row_begin;
    ctx.out_rows = out_rows;
    ctx.out_cols = out_cols;
    ctx.pc = pc;
    ctx.tiles_per_row = tiles_per_row;
    ctx.dst_q8 = dst_q8;
    ctx.dst_stride = dst_row_stride_bytes;
    ctx.dst_scales = dst_row_scales;
    ctx.worker_scratch = scratch;
    ctx.worker_stride_floats = per_worker_floats;
    ctx.n_workers = nw;

    run_pfor(exec, dequant_i8_tilerow_task, &ctx, tile_row_end - tile_row_begin);
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

FTQ_API ftq_status ftq_dequant_i8(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                  int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                  float *dst_row_scales, const ftq_exec *exec) {
    return ftq_dequant_i8_ex(t, tile_row_begin, tile_row_end, dst_q8, dst_row_stride_bytes,
                             dst_row_scales, FTQ_DEQUANT_LOGICAL, exec);
}

FTQ_API ftq_status ftq_gemv_f32(const ftq_tensor *t, const float *x, float *y, const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!x || !y) return FTQ_E_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_E_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const auto &kt = ftq_internal::get_kernels();

    bool rot_in  = (t->fmt.flags & FTQ_F_ROT_IN_128) != 0u;
    bool rot_out = (t->fmt.flags & FTQ_F_ROT_OUT_128) != 0u;
    uintptr_t x0 = reinterpret_cast<uintptr_t>(x);
    uintptr_t x1 = x0 + (size_t)t->fmt.cols * sizeof(float);
    uintptr_t y0 = reinterpret_cast<uintptr_t>(y);
    uintptr_t y1 = y0 + (size_t)t->fmt.rows * sizeof(float);
    bool aliases = (x0 < y1 && y0 < x1);
    bool pad_x   = rot_in || (pc > t->fmt.cols) || aliases;
    bool pad_y   = rot_out || (pr > t->fmt.rows);

    size_t need = (pad_x ? (size_t)pc : 0u) * sizeof(float)
                + (pad_y ? (size_t)pr : 0u) * sizeof(float);
    uint8_t *scratch = nullptr;
    bool own_scratch = false;
    if (need > 0u) {
        if (exec && exec->ws && exec->ws_bytes >= need) {
            scratch = static_cast<uint8_t *>(exec->ws);
        } else {
            scratch = static_cast<uint8_t *>(std::malloc(need));
            if (!scratch) return FTQ_E_OUT_OF_MEMORY;
            own_scratch = true;
        }
    }

    const float *x_use = x;
    float *y_use = y;
    size_t off = 0;
    if (pad_x) {
        float *xb = reinterpret_cast<float *>(scratch + off);
        off += (size_t)pc * sizeof(float);
        std::memcpy(xb, x, (size_t)t->fmt.cols * sizeof(float));
        if (pc > t->fmt.cols) std::memset(xb + t->fmt.cols, 0, (size_t)(pc - t->fmt.cols) * sizeof(float));
        if (rot_in) kt.fwht128_f32(xb, pc / FTQ_FWHT_BLOCK, t->signs_in, 1);
        x_use = xb;
    }
    if (pad_y) {
        y_use = reinterpret_cast<float *>(scratch + off);
        std::memset(y_use, 0, (size_t)pr * sizeof(float));
    }

    GemvCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ftq_internal::resolve_lut_f32(t, ctx.lut);
    ctx.pr = pr;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / FTQ_TILE_DIM;
    ctx.x_rot = x_use;
    ctx.y_rot = y_use;
    ctx.keep_padded_rows = rot_out;

    run_pfor(exec, gemv_tilerow_task, &ctx, pr / FTQ_TILE_DIM);

    if (rot_out) {
        kt.fwht128_f32(y_use, pr / FTQ_FWHT_BLOCK, t->signs_out, 0);
    }
    if (pad_y) {
        std::memcpy(y, y_use, (size_t)t->fmt.rows * sizeof(float));
    }
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

FTQ_API ftq_status ftq_gemm_f32(const ftq_tensor *t, uint32_t batch,
                                const float *x, ptrdiff_t x_row_stride_bytes,
                                float *y, ptrdiff_t y_row_stride_bytes,
                                const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_E_INVALID_ARG;
    st = ftq_internal::validate_row_stride_bytes(x_row_stride_bytes, sizeof(float), t->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(y_row_stride_bytes, sizeof(float), t->fmt.rows, batch);
    if (st != FTQ_OK) return st;
    for (uint32_t b = 0; b < batch; b++) {
        const float *xb = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(x) + (ptrdiff_t)b * x_row_stride_bytes);
        float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
        st = ftq_gemv_f32(t, xb, yb, exec);
        if (st != FTQ_OK) return st;
    }
    return FTQ_OK;
}

} // extern "C"
