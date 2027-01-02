// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_INTERNAL_HPP
#define FTQ_INTERNAL_HPP

#include "ftq/ftq.h"
#ifdef FTQ_TEST_COUNTERS
#include "../internal/ftq_test_counters.hpp"
#endif
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ftq_internal {

static inline uint32_t closure_budget(uint32_t quality) {
    return quality >= ftq_quality_adaptive(2u) && quality <= FTQ_QUALITY_ADAPTIVE_32
        ? quality - 0x10000u : 0u;
}

static inline size_t exact_worker_bytes(uint32_t quality) {
    // Three cost vectors, group argmins, 128 traceback rows and optional open costs.
    return 65536u * ((3u + (closure_budget(quality) != 0u)) * sizeof(float) + 129u) + 4096u;
}

/* Extensible struct validator */
static inline ftq_status validate_ext_struct(const void *p, uint32_t struct_size,
                                             uint32_t min_size, uint32_t max_size) {
    if (!p) return FTQ_ERROR_INVALID_ARG;
    if (struct_size < min_size || struct_size > max_size) return FTQ_ERROR_ABI_MISMATCH;
    if (struct_size > min_size) {
        const uint8_t *raw = static_cast<const uint8_t *>(p);
        for (uint32_t i = min_size; i < struct_size; ++i) {
            if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
        }
    }
    return FTQ_OK;
}

static inline ftq_status validate_exec_and_prec_flags(uint32_t prec_flags, bool x_is_i8) {
    constexpr uint32_t kKnown = FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 |
                                FTQ_PREC_STRICT_I8 | FTQ_EXEC_MODE_MASK;
    if ((prec_flags & ~kKnown) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t emode = FTQ_EXEC_MODE(prec_flags);
    if (emode == FTQ_EXEC_MODE_MASK) return FTQ_ERROR_UNSUPPORTED;
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        if ((prec_flags & FTQ_PREC_ALLOW_W8A8) == 0u) return FTQ_ERROR_INVALID_ARG;
        if (emode == FTQ_EXEC_DECODE && !x_is_i8) return FTQ_ERROR_INVALID_ARG;
    }
    return FTQ_OK;
}

static inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool safe_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline uint64_t ceil_div_u64(uint64_t a, uint64_t b) {
    if (b == 0u || a == 0u) return 0u;
    return 1u + (a - 1u) / b;
}

static inline uint64_t scale_elem_bytes(uint8_t scale_kind) {
    switch (scale_kind) {
        case FTQ_SCALE_FP16:     return 2u;
        case FTQ_SCALE_FP32:     return 4u;
        case FTQ_SCALE_E8M0:     return 1u;
        case FTQ_SCALE_FP8_E4M3: return 1u;
        default:                 return 0u;
    }
}

/* ---------- Alignment & Padding Helpers ---------- */
static inline bool safe_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (size_t)-1 / a) return false;
    *out = a * b;
    return true;
}

static inline bool safe_add_size(size_t a, size_t b, size_t *out) {
    if (b > (size_t)-1 - a) return false;
    *out = a + b;
    return true;
}

static inline ftq_status validate_row_stride_bytes(ptrdiff_t stride_bytes, size_t elem_size,
                                                   uint32_t min_elems, uint32_t nrows) {
    if (stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((stride_bytes % (ptrdiff_t)elem_size) != 0) return FTQ_ERROR_BAD_ALIGNMENT;
    size_t min_bytes = 0;
    if (!safe_mul_size((size_t)min_elems, elem_size, &min_bytes)) return FTQ_ERROR_BAD_SHAPE;
    if ((size_t)stride_bytes < min_bytes) return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (nrows > 1u) {
        size_t span = 0;
        if (!safe_mul_size((size_t)(nrows - 1u), (size_t)stride_bytes, &span)) return FTQ_ERROR_BAD_SHAPE;
        if (span > (size_t)PTRDIFF_MAX - min_bytes) return FTQ_ERROR_BAD_SHAPE;
    }
    return FTQ_OK;
}

static inline bool ranges_overlap(const void *a, uint64_t a_bytes, const void *b, uint64_t b_bytes) {
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) return false;
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    if (a0 == b0) return true;
    if (a0 < b0) return (uint64_t)(b0 - a0) < a_bytes;
    return (uint64_t)(a0 - b0) < b_bytes;
}

/* Integer-offset interval overlap check (safe when either offset is 0, e.g. GPU buffer offsets). */
static inline bool byte_ranges_overlap(uint64_t a_off, uint64_t a_len, uint64_t b_off, uint64_t b_len) {
    if (a_len == 0u || b_len == 0u) return false;
    if (a_off == b_off) return true;
    if (a_off < b_off) return (b_off - a_off) < a_len;
    return (a_off - b_off) < b_len;
}

static inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    if (a == 0u || v > UINT32_MAX - (a - 1u)) return 0u;
    return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t padded_rows_for(const ftq_format &fmt) {
    if (fmt.flags & (FTQ_FLAG_ROW_TILE | FTQ_FLAG_PASSTHROUGH)) return fmt.rows;
    uint32_t mult = (fmt.flags & FTQ_FLAG_ROT_OUT_128) ? FTQ_FWHT_BLOCK : FTQ_TILE_DIM;
    return align_up_u32(fmt.rows, mult);
}

static inline uint32_t padded_cols_for(const ftq_format &fmt) {
    if (fmt.flags & FTQ_FLAG_PASSTHROUGH) return fmt.cols;
    uint32_t mult = (fmt.flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROW_TILE)) ? FTQ_FWHT_BLOCK : FTQ_TILE_DIM;
    return align_up_u32(fmt.cols, mult);
}

/* Unified overflow-checked section sizing (single source of truth for trellis and pass-through). */
static inline ftq_status compute_section_sizes(const ftq_format &fmt, const uint16_t *row_rates_q3,
                                               ftq_buffer_sizes *out_sizes) {
    if (!out_sizes) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_format_validate(&fmt);
    if (st != FTQ_OK) return st;

    const uint64_t se = scale_elem_bytes(fmt.scale_kind);
    if (se == 0u) return FTQ_ERROR_UNSUPPORTED;

    if ((fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        const uint64_t row_bytes = (fmt.lut_kind == FTQ_PT_E4M3_FP8)
            ? (uint64_t)fmt.cols
            : (uint64_t)(fmt.cols / 2u);
        uint64_t payload_bytes = 0u;
        if (!safe_mul_u64((uint64_t)fmt.rows, row_bytes, &payload_bytes)) return FTQ_ERROR_BAD_SHAPE;
        if (payload_bytes > (uint64_t)SIZE_MAX || row_bytes > (uint64_t)PTRDIFF_MAX) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint64_t eff_br = (fmt.lut_id == 0u) ? (uint64_t)fmt.rows : (uint64_t)fmt.lut_id;
        const uint64_t eff_bc = (fmt.lut_version == 0u) ? (uint64_t)fmt.cols : (uint64_t)fmt.lut_version;
        const uint64_t scale_rows = ceil_div_u64((uint64_t)fmt.rows, eff_br);
        const uint64_t scale_cols = ceil_div_u64((uint64_t)fmt.cols, eff_bc);
        uint64_t n_scales = 0u, scales_bytes = 0u, scale_row_bytes = 0u;
        if (!safe_mul_u64(scale_rows, scale_cols, &n_scales) ||
            !safe_mul_u64(n_scales, se, &scales_bytes) ||
            !safe_mul_u64(scale_cols, se, &scale_row_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (scales_bytes > (uint64_t)SIZE_MAX || scale_row_bytes > (uint64_t)PTRDIFF_MAX) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out_sizes->payload_bytes = payload_bytes;
        out_sizes->scales_bytes = scales_bytes;
        out_sizes->lut_bytes = 0u;
        out_sizes->signs_in_bytes = 0u;
        out_sizes->signs_out_bytes = 0u;
        out_sizes->row_meta_entries = 0u;
        out_sizes->padded_rows = fmt.rows;
        out_sizes->padded_cols = fmt.cols;
        return FTQ_OK;
    }

    const uint32_t pr = padded_rows_for(fmt);
    const uint32_t pc = padded_cols_for(fmt);
    const bool row_tile = (fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t tile_rows = row_tile ? pr : (pr / FTQ_TILE_DIM);
    const uint32_t tiles_per_row = row_tile ? (pc / FTQ_ROW_TILE_COLS) : (pc / FTQ_TILE_DIM);

    uint64_t payload_bytes = 0u;
    if (fmt.flags & FTQ_FLAG_VAR_RATE) {
        for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
            const uint16_t rq = row_rates_q3 ? row_rates_q3[tr] : fmt.rate_q3;
            if (rq < FTQ_RATE_Q3_MIN || rq > FTQ_RATE_Q3_MAX) return FTQ_ERROR_BAD_RATE;
            uint64_t row_pl = 0u;
            if (!safe_mul_u64((uint64_t)tiles_per_row, 4ull * (uint64_t)rq, &row_pl) ||
                row_pl > (uint64_t)PTRDIFF_MAX ||
                !safe_add_u64(payload_bytes, row_pl, &payload_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
    } else {
        const uint64_t tile_bytes = row_tile ? (2ull * (uint64_t)fmt.rate_q3) : (4ull * (uint64_t)fmt.rate_q3);
        uint64_t row_pl = 0u;
        if (!safe_mul_u64((uint64_t)tiles_per_row, tile_bytes, &row_pl) ||
            row_pl > (uint64_t)PTRDIFF_MAX ||
            !safe_mul_u64((uint64_t)tile_rows, row_pl, &payload_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    uint64_t scales_bytes = 0u;
    if (!safe_mul_u64((uint64_t)pr, se, &scales_bytes)) return FTQ_ERROR_BAD_SHAPE;
    if (payload_bytes > (uint64_t)SIZE_MAX || scales_bytes > (uint64_t)SIZE_MAX) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    out_sizes->payload_bytes = payload_bytes;
    out_sizes->scales_bytes = scales_bytes;
    out_sizes->lut_bytes = ftq_lut_byte_size(fmt.lut_kind);
    out_sizes->signs_in_bytes = (fmt.flags & FTQ_FLAG_ROT_IN_128) ? ((uint64_t)pc / 8u) : 0u;
    out_sizes->signs_out_bytes = (fmt.flags & FTQ_FLAG_ROT_OUT_128) ? ((uint64_t)pr / 8u) : 0u;
    out_sizes->row_meta_entries = (fmt.flags & FTQ_FLAG_VAR_RATE) ? (uint64_t)tile_rows : 0u;
    out_sizes->padded_rows = pr;
    out_sizes->padded_cols = pc;
    return FTQ_OK;
}

/* Shared across CPU, CUDA, and Metal: true iff a tile-row using a 1/64 dyadic-grid LUT
 * (INT8 or Packed E2M1 at 0.25*E2M1 = [0..96]/64) has fine_bits == 0 or an effective fine_delta
 * aligned to an even 2^-6 grid step (bounds fine_delta <= 256.0f so integer products cannot overflow). */
static inline bool is_tile_row_i8_grid_eligible(uint8_t lut_kind, uint8_t fine_bits,
                                                float fine_delta, int *out_half_step = nullptr) {
    if (lut_kind != FTQ_LUT_INT8_1024 && lut_kind != FTQ_LUT_INT8_512 &&
        lut_kind != FTQ_LUT_E2M1_1024) return false;
    if (fine_bits == 0u) {
        if (out_half_step) *out_half_step = 0;
        return true;
    }
    if (!std::isfinite(fine_delta) || fine_delta < 0.0f || fine_delta > 256.0f) return false;
    float d_i8 = fine_delta * 64.0f;
    long hs_l = std::lrintf(d_i8 * 0.5f);
    if (hs_l >= 0l && hs_l <= 8192l && std::fabs(d_i8 - (float)(2l * hs_l)) <= 1e-4f) {
        if (out_half_step) *out_half_step = (int)hs_l;
        return true;
    }
    return false;
}

/* ---------- Exact IEEE-754 binary16 <-> float32 conversion (bit-exact, all platforms) ---------- */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t bits;
    if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else if (exp != 0u) {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    } else if (mant == 0u) {
        bits = sign;
    } else {
        exp = 113u;
        while ((mant & 1024u) == 0u) {
            mant <<= 1;
            exp--;
        }
        bits = sign | (exp << 23) | ((mant & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t round_mask = (1u << shift) - 1u;
        uint32_t rem = mant & round_mask;
        uint32_t res = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t rem = mant & 0x1FFFu;
    uint32_t res = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res++;
        if (res == 1024u) {
            res = 0u;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | res);
}

/* ---------- Little-endian u16 / u32 / u64 helpers ---------- */
static inline uint16_t load_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t load_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t load_le64(const uint8_t *p) {
    return (uint64_t)load_le32(p) | ((uint64_t)load_le32(p + 4) << 32);
}
static inline void store_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}
static inline void store_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}
static inline void store_le64(uint8_t *p, uint64_t v) {
    store_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    store_le32(p + 4, (uint32_t)(v >> 32));
}

/* ---------- Core Tail-Biting Trellis Bit Window & Single-Load Pair Emitter ---------- */
static inline uint32_t ftq_pair_end_bit(uint32_t j, uint32_t nc) {
    return ((j + 1u) * nc) >> 3;
}

/* Extract 16-bit MSB-first state ending at `end_bit` (1-based) in a tail-biting ring of
 * B_c = 16 * nc bits stored across W_c = nc / 2 uint32 words (MSB = bit 31). */
static inline uint16_t ftq_extract_state_tb(const uint32_t *coarse_words, uint32_t end_bit, uint32_t nc) {
    const uint32_t total_bits = 16u * nc;
    const uint32_t nwords = nc >> 1;
    const uint32_t start = (end_bit >= 16u) ? (end_bit - 16u) : (total_bits + end_bit - 16u);
    const uint32_t wi = start >> 5;
    const uint32_t bi = start & 31u;
    const uint32_t w0 = coarse_words[wi];
    if (bi <= 16u) return (uint16_t)((w0 >> (16u - bi)) & 0xFFFFu);
    const uint32_t wi_next = (wi + 1u == nwords) ? 0u : (wi + 1u);
    const uint32_t w1 = coarse_words[wi_next];
    return (uint16_t)(((w0 << (bi - 16u)) | (w1 >> (48u - bi))) & 0xFFFFu);
}

/* Resolved pair LUT for CPU/SIMD execution (non-negative magnitudes in a[], b[], interleaved ab[]). */
struct PairLutF32 {
    float    a[FTQ_LUT_MAX_ENTRIES];
    float    b[FTQ_LUT_MAX_ENTRIES];
    alignas(16) float ab[FTQ_LUT_MAX_ENTRIES * 2];
    alignas(16) uint8_t e2m1_packed[FTQ_LUT_MAX_ENTRIES];
    uint32_t shift;    /* 21 for 1024 entries, 22 for 512 entries */
    uint32_t mask;     /* 1023 or 511 */
    uint32_t entries;  /* 1024 or 512 */
    uint32_t is_e2m1;  /* 1 when e2m1_packed holds 1024 packed E2M1 pairs */
};

/* Extract 16-bit MSB-first state ending at `end_bit` (1-based) in a tail-biting ring of
 * B_c = 8 * nc bits stored across nc bytes (MSB = bit 7 of byte 0). */
static inline uint16_t ftq_extract_state_row128(const uint8_t *coarse_bytes, uint32_t end_bit, uint32_t nc) {
    const uint32_t total_bits = 8u * nc;
    const uint32_t start = (end_bit >= 16u) ? (end_bit - 16u) : (total_bits + end_bit - 16u);
    const uint32_t i0 = start >> 3;
    const uint32_t bi = start & 7u;
    const uint32_t i1 = (i0 + 1u == nc) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 + 1u == nc) ? 0u : (i1 + 1u);
    const uint32_t w24 = (uint32_t(coarse_bytes[i0]) << 16) |
                         (uint32_t(coarse_bytes[i1]) << 8) |
                         uint32_t(coarse_bytes[i2]);
    return (uint16_t)((w24 >> (8u - bi)) & 0xFFFFu);
}

static inline void ftq_emit_pair_f32(const PairLutF32 &lut, uint16_t state, float &w0, float &w1) {
    uint32_t h = (uint32_t)state * FTQ_FIB_HASH;
    uint32_t idx = (h >> lut.shift) & lut.mask;
    float a = lut.a[idx];
    float b = lut.b[idx];
    w0 = (h & 0x00008000u) ? -a : a;
    w1 = (h & 0x80000000u) ? -b : b;
}

/* Plane-major coalesced fine sub-plane decode/encode for one 16-weight row r in [0..15].
 * Total fine bytes per 16x16 tile = 32 * fb bytes (8 * fb uint32 words):
 *   fb == 1: [u16 b1[16]]                                  (32 B)
 *   fb == 2: [u32 b2[16]]                                  (64 B)
 *   fb == 3: [u32 b2[16]][u16 b1[16]]                      (96 B)
 *   fb == 4: [u32 b4_lo[16]][u32 b4_hi[16]]                (128 B)
 *   fb == 5: [u32 b4_lo[16]][u32 b4_hi[16]][u16 b1[16]]    (160 B)
 *   fb == 6: [u32 b4_lo[16]][u32 b4_hi[16]][u32 b2[16]]    (192 B)
 * Every sub-plane is unit-stride across the 16 rows -> 100% coalesced GPU loads!
 */
template <uint32_t N_GROUPS>
static inline void ftq_unpack_fine_group16(const uint8_t *fine_base, uint32_t grp, uint32_t fb, uint8_t out_u[16]) {
    if (fb == 0u) {
        std::memset(out_u, 0, 16);
        return;
    }
    constexpr uint32_t u32_plane_bytes = 4u * N_GROUPS;
    if (fb == 1u) {
        uint16_t b1 = load_le16(fine_base + 2u * grp);
        for (int c = 0; c < 16; c++) out_u[c] = (uint8_t)((b1 >> c) & 1u);
    } else if (fb == 2u) {
        uint32_t b2 = load_le32(fine_base + 4u * grp);
        for (int c = 0; c < 16; c++) out_u[c] = (uint8_t)((b2 >> (2 * c)) & 3u);
    } else if (fb == 3u) {
        uint32_t b2 = load_le32(fine_base + 4u * grp);
        uint16_t b1 = load_le16(fine_base + u32_plane_bytes + 2u * grp);
        for (int c = 0; c < 16; c++)
            out_u[c] = (uint8_t)(((b2 >> (2 * c)) & 3u) | (((b1 >> c) & 1u) << 2));
    } else if (fb == 4u) {
        uint32_t lo = load_le32(fine_base + 4u * grp);
        uint32_t hi = load_le32(fine_base + u32_plane_bytes + 4u * grp);
        for (int c = 0; c < 8; c++) out_u[c] = (uint8_t)((lo >> (4 * c)) & 15u);
        for (int c = 0; c < 8; c++) out_u[c + 8] = (uint8_t)((hi >> (4 * c)) & 15u);
    } else if (fb == 5u) {
        uint32_t lo = load_le32(fine_base + 4u * grp);
        uint32_t hi = load_le32(fine_base + u32_plane_bytes + 4u * grp);
        uint16_t b1 = load_le16(fine_base + 2u * u32_plane_bytes + 2u * grp);
        for (int c = 0; c < 8; c++) out_u[c] = (uint8_t)(((lo >> (4 * c)) & 15u) | (((b1 >> c) & 1u) << 4));
        for (int c = 0; c < 8; c++) out_u[c + 8] = (uint8_t)(((hi >> (4 * c)) & 15u) | (((b1 >> (c + 8)) & 1u) << 4));
    } else { /* fb == 6 */
        uint32_t lo = load_le32(fine_base + 4u * grp);
        uint32_t hi = load_le32(fine_base + u32_plane_bytes + 4u * grp);
        uint32_t b2 = load_le32(fine_base + 2u * u32_plane_bytes + 4u * grp);
        for (int c = 0; c < 8; c++) out_u[c] = (uint8_t)(((lo >> (4 * c)) & 15u) | (((b2 >> (2 * c)) & 3u) << 4));
        for (int c = 0; c < 8; c++) out_u[c + 8] = (uint8_t)(((hi >> (4 * c)) & 15u) | (((b2 >> (2 * (c + 8))) & 3u) << 4));
    }
}

template <uint32_t N_GROUPS>
static inline void ftq_pack_fine_group16(const uint8_t in_u[16], uint32_t grp, uint32_t fb, uint8_t *fine_base) {
    if (fb == 0u) return;
    constexpr uint32_t u32_plane_bytes = 4u * N_GROUPS;
    if (fb == 1u) {
        uint16_t b1 = 0;
        for (int c = 0; c < 16; c++) b1 |= (uint16_t)((in_u[c] & 1u) << c);
        store_le16(fine_base + 2u * grp, b1);
    } else if (fb == 2u) {
        uint32_t b2 = 0;
        for (int c = 0; c < 16; c++) b2 |= (uint32_t)(in_u[c] & 3u) << (2 * c);
        store_le32(fine_base + 4u * grp, b2);
    } else if (fb == 3u) {
        uint32_t b2 = 0; uint16_t b1 = 0;
        for (int c = 0; c < 16; c++) {
            b2 |= (uint32_t)(in_u[c] & 3u) << (2 * c);
            b1 |= (uint16_t)(((in_u[c] >> 2) & 1u) << c);
        }
        store_le32(fine_base + 4u * grp, b2);
        store_le16(fine_base + u32_plane_bytes + 2u * grp, b1);
    } else if (fb == 4u) {
        uint32_t lo = 0, hi = 0;
        for (int c = 0; c < 8; c++) lo |= (uint32_t)(in_u[c] & 15u) << (4 * c);
        for (int c = 0; c < 8; c++) hi |= (uint32_t)(in_u[c + 8] & 15u) << (4 * c);
        store_le32(fine_base + 4u * grp, lo);
        store_le32(fine_base + u32_plane_bytes + 4u * grp, hi);
    } else if (fb == 5u) {
        uint32_t lo = 0, hi = 0; uint16_t b1 = 0;
        for (int c = 0; c < 8; c++) lo |= (uint32_t)(in_u[c] & 15u) << (4 * c);
        for (int c = 0; c < 8; c++) hi |= (uint32_t)(in_u[c + 8] & 15u) << (4 * c);
        for (int c = 0; c < 16; c++) b1 |= (uint16_t)(((in_u[c] >> 4) & 1u) << c);
        store_le32(fine_base + 4u * grp, lo);
        store_le32(fine_base + u32_plane_bytes + 4u * grp, hi);
        store_le16(fine_base + 2u * u32_plane_bytes + 2u * grp, b1);
    } else { /* fb == 6 */
        uint32_t lo = 0, hi = 0, b2 = 0;
        for (int c = 0; c < 8; c++) lo |= (uint32_t)(in_u[c] & 15u) << (4 * c);
        for (int c = 0; c < 8; c++) hi |= (uint32_t)(in_u[c + 8] & 15u) << (4 * c);
        for (int c = 0; c < 16; c++) b2 |= (uint32_t)((in_u[c] >> 4) & 3u) << (2 * c);
        store_le32(fine_base + 4u * grp, lo);
        store_le32(fine_base + u32_plane_bytes + 4u * grp, hi);
        store_le32(fine_base + 2u * u32_plane_bytes + 4u * grp, b2);
    }
}

static inline void ftq_unpack_fine_row16(const uint8_t *fine_base, uint32_t row, uint32_t fb, uint8_t out_u[16]) {
    ftq_unpack_fine_group16<16u>(fine_base, row, fb, out_u);
}

static inline void ftq_pack_fine_row16(const uint8_t in_u[16], uint32_t row, uint32_t fb, uint8_t *fine_base) {
    ftq_pack_fine_group16<16u>(in_u, row, fb, fine_base);
}

/* Exact dyadic scaling constant for INT8 LUT modes: q_i8 * (1/64) is 100% lossless in IEEE FP16. */
static constexpr float FTQ_INT8_DYADIC_SCALE = 1.0f / 64.0f;

static constexpr float    kE2M1DyadicLevelsF32[8] = {0.0f, 0.125f, 0.25f, 0.375f, 0.5f, 0.75f, 1.0f, 1.5f};
static constexpr uint16_t kE2M1DyadicLevelsF16[8] = {0x0000u, 0x3000u, 0x3400u, 0x3600u, 0x3800u, 0x3A00u, 0x3C00u, 0x3E00u};
static constexpr int8_t   kE2M1DyadicLevelsI8[8]  = {0, 8, 16, 24, 32, 48, 64, 96};

static inline uint8_t snap_to_e2m1_dyadic_code(float x) {
    if (!(x > 0.0625f)) return 0u;
    if (x < 0.1875f) return 1u;
    if (x < 0.3125f) return 2u;
    if (x < 0.4375f) return 3u;
    if (x < 0.6250f) return 4u;
    if (x < 0.8750f) return 5u;
    if (x < 1.2500f) return 6u;
    return 7u;
}

static inline bool is_lut_int8(uint8_t lut_kind) {
    return lut_kind == FTQ_LUT_INT8_1024 || lut_kind == FTQ_LUT_INT8_512;
}

static inline bool is_lut_e2m1(uint8_t lut_kind) {
    return lut_kind == FTQ_LUT_E2M1_1024;
}

static inline bool is_lut_1byte_aligned(uint8_t lut_kind) {
    return is_lut_int8(lut_kind) || is_lut_e2m1(lut_kind);
}

static inline bool is_lut_dyadic_i8_grid(uint8_t lut_kind) {
    return is_lut_int8(lut_kind) || is_lut_e2m1(lut_kind);
}

static inline uint32_t lut_entry_count(uint8_t lut_kind) {
    if (lut_kind == FTQ_LUT_INT8_1024 || lut_kind == FTQ_LUT_FP16_1024 || lut_kind == FTQ_LUT_E2M1_1024)
        return FTQ_LUT_FIB1024;
    if (lut_kind == FTQ_LUT_INT8_512  || lut_kind == FTQ_LUT_FP16_512)
        return FTQ_LUT_FIB512;
    return 0u;
}

enum class I8GridClass : uint8_t {
    off_grid = 0u,
    grid_safe = 1u,
    grid_may_overflow = 2u,
};

/* Return max absolute magnitude on the 1/64 INT8 dyadic grid; conservatively returns 127 if off-grid or unresolvable. */
static inline uint32_t max_lut_abs_i8_from_raw(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                                               const void *custom_lut) {
    if (!is_lut_dyadic_i8_grid(lut_kind)) return 127u;
    const uint32_t M = lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, (uint16_t)lut_id, (uint16_t)lut_version);
    if (!src || M == 0u) return 127u;
    if (is_lut_e2m1(lut_kind)) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        uint32_t mx = 0u;
        for (uint32_t m = 0; m < M; m++) {
            uint32_t v0 = (uint32_t)kE2M1DyadicLevelsI8[p[m] & 7u];
            uint32_t v1 = (uint32_t)kE2M1DyadicLevelsI8[(p[m] >> 4u) & 7u];
            if (v0 > mx) mx = v0;
            if (v1 > mx) mx = v1;
        }
        return mx;
    }
    const int8_t *p = static_cast<const int8_t *>(src);
    uint32_t mx = 0u;
    for (uint32_t i = 0; i < 2u * M; i++) {
        int v = p[i];
        if (v < 0) v = -v;
        if (v > 127) v = 127;
        if ((uint32_t)v > mx) mx = (uint32_t)v;
    }
    return mx;
}

/* Classify INT8 grid overflow risk per tile-row: overflow checks can be skipped only when max_lut_abs_i8 + max_fine <= 127
 * (or unconditionally when FTQ_VERIFY_I8_OVERFLOW is disabled). */
static inline I8GridClass classify_tile_row_i8_grid(uint8_t lut_kind, uint8_t fine_bits,
                                                    float fine_delta, uint32_t max_lut_abs_i8) {
    int half_step = 0;
    if (!is_tile_row_i8_grid_eligible(lut_kind, fine_bits, fine_delta, &half_step)) {
        return I8GridClass::off_grid;
    }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    if (fine_bits == 0u || half_step == 0) {
        return (max_lut_abs_i8 <= 127u) ? I8GridClass::grid_safe : I8GridClass::grid_may_overflow;
    }
    uint64_t max_fine = ((uint64_t(1) << fine_bits) - 1ull) * uint64_t(half_step);
    return (uint64_t(max_lut_abs_i8) + max_fine <= 127ull) ? I8GridClass::grid_safe
                                                            : I8GridClass::grid_may_overflow;
#else
    (void)max_lut_abs_i8;
    return I8GridClass::grid_safe;
#endif
}

static inline void populate_lut_ab(PairLutF32 &lut) {
    for (uint32_t m = 0; m < lut.entries; m++) {
        lut.ab[2u * m + 0u] = lut.a[m];
        lut.ab[2u * m + 1u] = lut.b[m];
    }
}

/* Resolve PairLutF32 (CPU/SIMD/GPU), exact INT8 LUT (single-pass dequant_i8), or packed half2 (Metal/CUDA).
 * Implemented inline using public ftq_builtin_lut_resolve() so GPU backends link cleanly against libftq shared. */
static inline void resolve_lut_f32_from_raw(uint8_t lut_kind, const void *lut_ptr, PairLutF32 &out,
                                            uint16_t lut_id = FTQ_LUT_ID_GAUSS_FIB,
                                            uint16_t lut_version = FTQ_LUT_VER_V1) {
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_LUT, 1);
#endif
    std::memset(&out, 0, sizeof(out));
    const uint32_t M = lut_entry_count(lut_kind);
    out.entries = M;
    out.shift   = (M == FTQ_LUT_FIB1024) ? 21u : 22u;
    out.mask    = (M > 0u) ? (M - 1u) : 0u;
    const void *src = lut_ptr ? lut_ptr : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u) return;
    if (is_lut_e2m1(lut_kind)) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        std::memcpy(out.e2m1_packed, p, M);
        out.is_e2m1 = 1u;
        for (uint32_t m = 0; m < M; m++) {
            out.a[m] = kE2M1DyadicLevelsF32[p[m] & 7u];
            out.b[m] = kE2M1DyadicLevelsF32[(p[m] >> 4u) & 7u];
        }
        populate_lut_ab(out);
        return;
    }
    if (is_lut_int8(lut_kind)) {
        const int8_t *p = static_cast<const int8_t *>(src);
        for (uint32_t m = 0; m < M; m++) {
            int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
            int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
            out.a[m] = (float)qa * FTQ_INT8_DYADIC_SCALE;
            out.b[m] = (float)qb * FTQ_INT8_DYADIC_SCALE;
        }
        populate_lut_ab(out);
        return;
    }
    const uint8_t *raw = static_cast<const uint8_t *>(src);
    for (uint32_t m = 0; m < M; m++) {
        out.a[m] = std::fabs(fp16_to_fp32(load_le16(raw + 4u * m + 0u)));
        out.b[m] = std::fabs(fp16_to_fp32(load_le16(raw + 4u * m + 2u)));
    }
    populate_lut_ab(out);
}

// Built-in v1 tables are immutable across contexts and experts.
inline const PairLutF32 *builtin_pair_lut(uint8_t kind, uint16_t lut_id = FTQ_LUT_ID_GAUSS_FIB,
                                          uint16_t lut_version = FTQ_LUT_VER_V1) {
    struct Tables {
        PairLutF32 gauss[FTQ_LUT_E2M1_1024 + 1u];
        PairLutF32 e2m1_s150;
        PairLutF32 e2m1_r165;
        PairLutF32 e2m1_p1_rot;
        PairLutF32 e2m1_p1_unrot;
        PairLutF32 e2m1_p1_rot_lo;
        Tables() {
            for (uint8_t k = 0; k <= FTQ_LUT_E2M1_1024; ++k)
                resolve_lut_f32_from_raw(k, nullptr, gauss[k], FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1);
            resolve_lut_f32_from_raw(FTQ_LUT_E2M1_1024, nullptr, e2m1_s150, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_VER_V1);
            resolve_lut_f32_from_raw(FTQ_LUT_E2M1_1024, nullptr, e2m1_r165, FTQ_LUT_ID_E2M1_R165, FTQ_LUT_VER_V1);
            resolve_lut_f32_from_raw(FTQ_LUT_E2M1_1024, nullptr, e2m1_p1_rot, FTQ_LUT_ID_E2M1_P1_ROT, FTQ_LUT_VER_V1);
            resolve_lut_f32_from_raw(FTQ_LUT_E2M1_1024, nullptr, e2m1_p1_unrot, FTQ_LUT_ID_E2M1_P1_UNROT, FTQ_LUT_VER_V1);
            resolve_lut_f32_from_raw(FTQ_LUT_E2M1_1024, nullptr, e2m1_p1_rot_lo, FTQ_LUT_ID_E2M1_P1_ROT_LO, FTQ_LUT_VER_V1);
        }
    };
    static const Tables tables;
    if (lut_version != FTQ_LUT_VER_V1) return nullptr;
    if (lut_id == FTQ_LUT_ID_GAUSS_FIB) {
        return kind <= FTQ_LUT_E2M1_1024 ? &tables.gauss[kind] : nullptr;
    }
    if (kind == FTQ_LUT_E2M1_1024) {
        if (lut_id == FTQ_LUT_ID_E2M1_S150) return &tables.e2m1_s150;
        if (lut_id == FTQ_LUT_ID_E2M1_R165) return &tables.e2m1_r165;
        if (lut_id == FTQ_LUT_ID_E2M1_P1_ROT) return &tables.e2m1_p1_rot;
        if (lut_id == FTQ_LUT_ID_E2M1_P1_UNROT) return &tables.e2m1_p1_unrot;
        if (lut_id == FTQ_LUT_ID_E2M1_P1_ROT_LO) return &tables.e2m1_p1_rot_lo;
    }
    return nullptr;
}

static inline void resolve_lut_f32(const ftq_tensor *t, PairLutF32 &out_lut) {
    // Validation checks byte equality even for bindings with a private LUT copy.
    if (!(t->fmt.flags & FTQ_FLAG_CUSTOM_LUT)) {
        if (const auto *lut = builtin_pair_lut(t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version)) {
            out_lut = *lut;
            return;
        }
    }
    resolve_lut_f32_from_raw(t->fmt.lut_kind, t->lut, out_lut, t->fmt.lut_id, t->fmt.lut_version);
}

struct ResolvedI8Lut {
    int8_t   a[FTQ_LUT_MAX_ENTRIES];
    int8_t   b[FTQ_LUT_MAX_ENTRIES];
    uint32_t shift;
    uint32_t mask;
    uint32_t max_abs;
    uint32_t valid;
};

void resolve_lut_i8(const ftq_tensor *t, int8_t out_a[FTQ_LUT_MAX_ENTRIES],
                    int8_t out_b[FTQ_LUT_MAX_ENTRIES], uint32_t *out_shift, uint32_t *out_mask);

static inline void resolve_lut_half2_u32(uint8_t lut_kind, const void *lut_ptr,
                                         uint32_t out_h2[FTQ_LUT_MAX_ENTRIES], uint32_t *out_entries,
                                         uint16_t lut_id = FTQ_LUT_ID_GAUSS_FIB,
                                         uint16_t lut_version = FTQ_LUT_VER_V1) {
    const uint32_t M = lut_entry_count(lut_kind);
    const void *src = lut_ptr ? lut_ptr : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u) {
        if (out_entries) *out_entries = 0u;
        return;
    }
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_LUT, 1);
#endif
    if (is_lut_e2m1(lut_kind)) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        for (uint32_t m = 0; m < M; m++) {
            uint16_t ha = kE2M1DyadicLevelsF16[p[m] & 7u];
            uint16_t hb = kE2M1DyadicLevelsF16[(p[m] >> 4u) & 7u];
            out_h2[m] = (uint32_t)ha | ((uint32_t)hb << 16);
        }
        if (out_entries) *out_entries = M;
        return;
    }
    if (is_lut_int8(lut_kind)) {
        const int8_t *p = static_cast<const int8_t *>(src);
        for (uint32_t m = 0; m < M; m++) {
            int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
            int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
            uint16_t ha = fp32_to_fp16((float)qa * FTQ_INT8_DYADIC_SCALE) & 0x7FFFu;
            uint16_t hb = fp32_to_fp16((float)qb * FTQ_INT8_DYADIC_SCALE) & 0x7FFFu;
            out_h2[m] = (uint32_t)ha | ((uint32_t)hb << 16);
        }
        if (out_entries) *out_entries = M;
        return;
    }
    const uint8_t *raw = static_cast<const uint8_t *>(src);
    for (uint32_t m = 0; m < M; m++) {
        uint16_t ha = load_le16(raw + 4u * m + 0u) & 0x7FFFu;
        uint16_t hb = load_le16(raw + 4u * m + 2u) & 0x7FFFu;
        out_h2[m] = (uint32_t)ha | ((uint32_t)hb << 16);
    }
    if (out_entries) *out_entries = M;
}

/* Load per-row scale as float32 (alignment-safe via memcpy; trellis FP16/FP32 only) */
static inline float load_row_scale(const ftq_tensor *t, uint32_t row) {
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_ROW_LOAD, 1);
#endif
    const uint8_t *base = static_cast<const uint8_t *>(t->scales);
    if (t->fmt.scale_kind == FTQ_SCALE_FP32) {
        float v;
        std::memcpy(&v, base + (size_t)row * sizeof(float), sizeof(float));
        return v;
    }
    if (t->fmt.scale_kind == FTQ_SCALE_FP16) {
        uint16_t h;
        std::memcpy(&h, base + (size_t)row * sizeof(uint16_t), sizeof(uint16_t));
        return fp16_to_fp32(h);
    }
    return 0.0f;
}

/* CRC32 (IEEE 802.3 / zlib compatible) */
inline uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    struct Crc32Table {
        uint32_t entries[256];
        Crc32Table() {
            for (uint32_t i = 0; i < 256u; i++) {
                uint32_t c = i;
                for (int k = 0; k < 8; k++) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                entries[i] = c;
            }
        }
    };
    static const Crc32Table table;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) crc = table.entries[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

/* Parse a 64-byte FTQ1 header and derive its exact serialized byte length in out->blob_bytes.
 * If max_blob_bytes > 0, rejects headers whose total size exceeds max_blob_bytes. */
static inline void deserialize_format_le(const uint8_t src[32], ftq_format &fmt) {
    fmt.struct_size = load_le32(src + 0);
    fmt.abi_version = load_le32(src + 4);
    fmt.rows        = load_le32(src + 8);
    fmt.cols        = load_le32(src + 12);
    fmt.flags       = load_le32(src + 16);
    fmt.rate_q3     = load_le16(src + 20);
    fmt.lut_kind    = src[22];
    fmt.scale_kind  = src[23];
    uint32_t fd_bits = load_le32(src + 24);
    std::memcpy(&fmt.fine_delta, &fd_bits, sizeof(fmt.fine_delta));
    fmt.lut_id      = load_le16(src + 28);
    fmt.lut_version = load_le16(src + 30);
}

static inline bool advance_section_u64(uint64_t &off, uint64_t len, uint64_t limit) {
    if (off > limit || len > limit - off) return false;
    uint64_t end = off + len;
    if (end > UINT64_MAX - 15ull) return false;
    uint64_t aligned = (end + 15ull) & ~15ull;
    if (aligned > limit) return false;
    off = aligned;
    return true;
}

static inline ftq_status parse_blob_header_bounded(const uint8_t hdr64[64], uint64_t max_blob_bytes,
                                                   ftq_blob_layout *out, bool allow_passthrough = false) {
    if (!hdr64 || !out) return FTQ_ERROR_INVALID_ARG;
    if (max_blob_bytes < FTQ1_WIRE_HEADER_SIZE) return FTQ_ERROR_BUFFER_TOO_SMALL;
    const uint64_t limit = max_blob_bytes;
    if (load_le32(hdr64 + 0) != FTQ_MAGIC_U32) return FTQ_ERROR_CORRUPT;
    if (load_le32(hdr64 + 4) != FTQ_FORMAT_VERSION) return FTQ_ERROR_ABI_MISMATCH;

    uint32_t has_lut_raw = load_le32(hdr64 + 60);
    if ((has_lut_raw & ~1u) != 0u) return FTQ_ERROR_CORRUPT;
    uint32_t has_lut = has_lut_raw & 1u;

    std::memset(out, 0, sizeof(*out));
    deserialize_format_le(hdr64 + 8, out->fmt);
    if (out->fmt.struct_size != FTQ1_WIRE_FORMAT_SIZE ||
        out->fmt.abi_version != FTQ_ABI_VERSION) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if ((out->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        if (!allow_passthrough) return FTQ_ERROR_UNSUPPORTED;
        if (has_lut_raw != 0u) return FTQ_ERROR_CORRUPT;
        ftq_status st = ftq_format_validate(&out->fmt);
        if (st != FTQ_OK) return st;
        ftq_buffer_sizes sz{};
        st = compute_section_sizes(out->fmt, nullptr, &sz);
        if (st != FTQ_OK) return st;
        uint64_t payload_bytes = load_le64(hdr64 + 40);
        uint64_t scales_bytes  = load_le64(hdr64 + 48);
        if (payload_bytes != sz.payload_bytes || scales_bytes != sz.scales_bytes) return FTQ_ERROR_CORRUPT;
        uint64_t off = 64u;
        out->crc32 = load_le32(hdr64 + 56);
        out->flags_ext = 0u;
        out->payload_offset = off;
        out->payload_bytes = payload_bytes;
        if (!advance_section_u64(off, payload_bytes, limit)) return FTQ_ERROR_CORRUPT;
        out->scales_offset = off;
        out->scales_bytes = scales_bytes;
        if (!advance_section_u64(off, scales_bytes, limit)) return FTQ_ERROR_CORRUPT;
        out->blob_bytes = off;
        return FTQ_OK;
    }
    ftq_status st = ftq_format_validate(&out->fmt);
    if (st != FTQ_OK) return st;
    if (((out->fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u) != (has_lut != 0u)) return FTQ_ERROR_CORRUPT;

    uint64_t payload_bytes = load_le64(hdr64 + 40);
    uint64_t scales_bytes  = load_le64(hdr64 + 48);

    uint32_t pr = padded_rows_for(out->fmt);
    uint32_t pc = padded_cols_for(out->fmt);
    const uint64_t se = scale_elem_bytes(out->fmt.scale_kind);
    if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
    uint64_t need_scales = 0u;
    if (!safe_mul_u64((uint64_t)pr, se, &need_scales) || scales_bytes != need_scales) return FTQ_ERROR_CORRUPT;

    if (!(out->fmt.flags & FTQ_FLAG_VAR_RATE)) {
        uint64_t need_pl = (out->fmt.flags & FTQ_FLAG_ROW_TILE)
            ? (uint64_t)pr * (uint64_t)(pc / FTQ_ROW_TILE_COLS) * 2u * (uint64_t)out->fmt.rate_q3
            : (uint64_t)(pr / FTQ_TILE_DIM) * (uint64_t)(pc / FTQ_TILE_DIM) * 4u * (uint64_t)out->fmt.rate_q3;
        if (payload_bytes != need_pl) return FTQ_ERROR_CORRUPT;
    }

    uint64_t off = 64u;
    out->crc32 = load_le32(hdr64 + 56);
    out->flags_ext = has_lut_raw;

    out->payload_offset = off;
    out->payload_bytes = payload_bytes;
    if (!advance_section_u64(off, payload_bytes, limit)) return FTQ_ERROR_CORRUPT;

    out->scales_offset = off;
    out->scales_bytes = scales_bytes;
    if (!advance_section_u64(off, scales_bytes, limit)) return FTQ_ERROR_CORRUPT;

    if (has_lut) {
        size_t lb = ftq_lut_byte_size(out->fmt.lut_kind);
        out->lut_offset = off;
        out->lut_bytes = lb;
        if (!advance_section_u64(off, lb, limit)) return FTQ_ERROR_CORRUPT;
    }
    if (out->fmt.flags & FTQ_FLAG_ROT_IN_128) {
        uint64_t sin_b = pc / 8u;
        out->signs_in_offset = off;
        out->signs_in_bytes = sin_b;
        if (!advance_section_u64(off, sin_b, limit)) return FTQ_ERROR_CORRUPT;
    }
    if (out->fmt.flags & FTQ_FLAG_ROT_OUT_128) {
        uint64_t sout_b = pr / 8u;
        out->signs_out_offset = off;
        out->signs_out_bytes = sout_b;
        if (!advance_section_u64(off, sout_b, limit)) return FTQ_ERROR_CORRUPT;
    }
    if (out->fmt.flags & FTQ_FLAG_VAR_RATE) {
        uint64_t rb = (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta);
        out->row_meta_offset = off;
        out->row_meta_bytes = rb;
        if (!advance_section_u64(off, rb, limit)) return FTQ_ERROR_CORRUPT;
    }
    out->blob_bytes = off;
    return FTQ_OK;
}

/* ---------- Runtime ISA Dispatch Kernel Table ---------- */
struct KernelTable {
    uint32_t isa_bits;
    void (*decode_tile_f32)(const uint8_t *tile_bytes, uint32_t nc, uint32_t fb,
                            float fine_delta, const PairLutF32 &lut,
                            const float row_scales[16], float *dst, ptrdiff_t dst_stride_floats,
                            uint32_t valid_rows, uint32_t valid_cols);
    void (*gemm_panel)(const float *, unsigned, const float *, ptrdiff_t, float *, ptrdiff_t, bool, uint32_t);
    void (*gemv_tile_row_f32)(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                              uint32_t nc, uint32_t fb, float fine_delta,
                              const PairLutF32 &lut, const float row_scales[16],
                              const float *x, float y_out[16], uint32_t valid_rows);
    void (*fwht128_f32)(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign);
    /* Optional SIMD fast paths (null-safe fallback to scalar when unset on x86/generic targets). */
    void (*f32_to_f16_row)(const float *src, uint16_t *dst, uint32_t count);
    void (*dequant_i8_tile_row_grid)(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                                     uint32_t nc, uint32_t fb, int half_step,
                                     const int8_t lut_a[FTQ_LUT_MAX_ENTRIES],
                                     const int8_t lut_b[FTQ_LUT_MAX_ENTRIES],
                                     uint32_t i8_shift, uint32_t i8_mask,
                                     int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                     uint32_t valid_rows, uint32_t valid_cols,
                                     uint16_t *out_absmax_mask,
                                     const uint8_t *e2m1_packed);
    void (*quantize_row_absmax_i8)(const float *src, int8_t *dst, uint32_t cols, float *out_scale);
    void (*fwht128_cols_f32)(float *data, uint32_t n_row_blocks, uint32_t col_begin, uint32_t col_end,
                             size_t row_stride_floats, const uint8_t *packed_signs, int pre_sign);
};

static inline void quantize_row_absmax_i8_from_absmax_scalar(
    const float *src, int8_t *dst, uint32_t cols, float mx, float *out_scale) {
    if (!(mx > 0.0f)) {
        *out_scale = 0.0f;
        if (cols > 0u) std::memset(dst, 0, cols);
        return;
    }
    const float inv_sc_f = 127.0f / mx;
    if (mx < 0x1.0p-116f || !std::isfinite(inv_sc_f)) {
        *out_scale = (float)((double)mx / 127.0);
        const double inv_sc = 127.0 / (double)mx;
        for (uint32_t col = 0; col < cols; col++) {
            long q = std::lrint((double)src[col] * inv_sc);
            if (q < -127L) q = -127L;
            else if (q > 127L) q = 127L;
            dst[col] = (int8_t)q;
        }
        return;
    }
    *out_scale = mx / 127.0f;
    for (uint32_t col = 0; col < cols; col++) {
        long q = std::lrintf(src[col] * inv_sc_f);
        if (q < -127L) q = -127L;
        else if (q > 127L) q = 127L;
        dst[col] = (int8_t)q;
    }
}

const KernelTable &get_kernels();

void decode_tile_f32_scalar(const uint8_t *tile_bytes, uint32_t nc, uint32_t fb,
                            float fine_delta, const PairLutF32 &lut,
                            const float row_scales[16], float *dst, ptrdiff_t dst_stride_floats,
                            uint32_t valid_rows, uint32_t valid_cols);
void gemv_tile_row_f32_scalar(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                             uint32_t nc, uint32_t fb, float fine_delta,
                             const PairLutF32 &lut, const float row_scales[16],
                             const float *x, float y_out[16], uint32_t valid_rows);
void fwht128_f32_scalar(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign);

#if defined(FTQ_HAVE_NEON)
void register_neon_kernels(KernelTable &kt);
#endif
#if defined(FTQ_HAVE_AVX2)
void register_avx2_kernels(KernelTable &kt);
#endif
#if defined(FTQ_HAVE_AVX512)
void register_avx512_kernels(KernelTable &kt);
#endif

static inline void run_parallel_for(const ftq_exec *exec, ftq_task_fn fn, void *ctx, uint32_t n_items) {
    if (n_items == 0u) return;
    if (exec && exec->pfor && exec->n_workers > 1u && n_items > 1u) {
        exec->pfor(exec->pfor_ctx, fn, ctx, n_items);
    } else {
        fn(ctx, 0u, n_items, 0u);
    }
}

static inline ftq_status resolve_cpu_buf(const ftq_buf &b, uint64_t min_bytes, void **out_ptr) {
    if (!out_ptr) return FTQ_ERROR_INVALID_ARG;
    *out_ptr = nullptr;
    if (b.handle == 0u) {
        if (b.offset != 0u || b.size != 0u) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (b.size == 0u) return FTQ_ERROR_INVALID_ARG;
    if (b.size != FTQ_BUF_UNSIZED && b.size < min_bytes) return FTQ_ERROR_BUFFER_TOO_SMALL;
    uintptr_t base = (uintptr_t)b.handle;
    if (b.offset > (uint64_t)(UINTPTR_MAX - base)) return FTQ_ERROR_BAD_SHAPE;
    uintptr_t addr = base + (uintptr_t)b.offset;
    if (min_bytes > (uint64_t)(UINTPTR_MAX - addr)) return FTQ_ERROR_BAD_SHAPE;
    *out_ptr = reinterpret_cast<void *>(addr);
    return FTQ_OK;
}

static inline ftq_status resolve_cpu_buf_const(const ftq_buf &b, uint64_t min_bytes, const void **out_ptr) {
    void *p = nullptr;
    ftq_status st = resolve_cpu_buf(b, min_bytes, &p);
    if (st == FTQ_OK && out_ptr) *out_ptr = p;
    return st;
}

static inline ftq_status resolve_cpu_buf_aligned(const ftq_buf &b, uint64_t min_bytes, size_t align_bytes,
                                                 void **out_ptr) {
    ftq_status st = resolve_cpu_buf(b, min_bytes, out_ptr);
    if (st != FTQ_OK || !*out_ptr) return st;
    if (align_bytes > 1u && ((reinterpret_cast<uintptr_t>(*out_ptr) & (align_bytes - 1u)) != 0u)) {
        *out_ptr = nullptr;
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    return FTQ_OK;
}

static inline ftq_status resolve_cpu_buf_const_aligned(const ftq_buf &b, uint64_t min_bytes, size_t align_bytes,
                                                       const void **out_ptr) {
    void *p = nullptr;
    ftq_status st = resolve_cpu_buf_aligned(b, min_bytes, align_bytes, &p);
    if (st == FTQ_OK && out_ptr) *out_ptr = p;
    return st;
}

static inline ftq_status exec_from_cmd(const ftq_cmd *cmd, ftq_exec *out) {
    if (!out) return FTQ_ERROR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    out->n_workers = 1u;
    if (!cmd) return FTQ_OK;
    ftq_status st = validate_ext_struct(cmd, cmd->struct_size, (uint32_t)sizeof(ftq_cmd), 4096u);
    if (st != FTQ_OK) return st;
    if (cmd->backend != 0u && cmd->backend != FTQ_BACKEND_CPU) return FTQ_ERROR_INVALID_ARG;
    if (cmd->stream != 0u || cmd->encoder != 0u) return FTQ_ERROR_INVALID_ARG;
    if (cmd->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    void *ws_ptr = nullptr;
    st = resolve_cpu_buf(cmd->scratch, 0u, &ws_ptr);
    if (st != FTQ_OK) return st;
    out->ws = ws_ptr;
    if (ws_ptr != nullptr) {
        out->ws_bytes = (cmd->scratch.size == FTQ_BUF_UNSIZED || cmd->scratch.size > (uint64_t)SIZE_MAX)
            ? (size_t)SIZE_MAX
            : (size_t)cmd->scratch.size;
    }
    out->pfor = cmd->pfor;
    out->pfor_ctx = cmd->pfor_ctx;
    out->n_workers = (cmd->n_workers == 0u) ? 1u : cmd->n_workers;
    return FTQ_OK;
}

struct CpuWeightData {
    ftq_tensor      tensor;
    const PairLutF32 *lut;
    ResolvedI8Lut   i8_lut;
    uint32_t        padded_rows;
    uint32_t        padded_cols;
    uint32_t        caps;
    uint8_t        *owned_blob; /* non-NULL only when FTQ_BIND_COPY was used */
    uint64_t        owned_blob_bytes;
};

ftq_status validate_gather_tensor(const ftq_tensor *t, const int32_t *ids, uint32_t count);

/* Pre-validated internal CPU execution entrypoints (skip O(rows) scale rescan). */
ftq_status cpu_linear_impl(const ftq_tensor *w, const PairLutF32 *w_lut,
                           const ftq_tensor *w_gate, const PairLutF32 *w_gate_lut,
                           const ftq_linear_op *op, const ftq_cmd *cmd,
                           bool validate_tensors,
                           const ResolvedI8Lut *w_i8_lut = nullptr,
                           const ResolvedI8Lut *w_gate_i8_lut = nullptr);
ftq_status cpu_get_rows_impl(const ftq_tensor *w, const PairLutF32 *w_lut,
                             const ftq_get_rows_op *op, const ftq_cmd *cmd,
                             bool validate_tensor);
ftq_status cpu_decode_impl(const ftq_tensor *w, const PairLutF32 *w_lut,
                           const ftq_decode_op *op, const ftq_cmd *cmd,
                           bool validate_tensor,
                           const ResolvedI8Lut *w_i8_lut = nullptr);
ftq_status cpu_fwht128_impl(const ftq_fwht128_op *op);
ftq_status cpu_quantize_act_impl(const ftq_quantize_act_op *op);
ftq_status cpu_op_check_impl(const ftq_op_check_arg *arg, ftq_op_requirements *out_req);

/* Zero-scan blob view for CPU grouped MoE hot path (pre-validated caller-trusted blobs). */
ftq_status blob_view_nocrc_noscan(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out);

/* Pass-through validation hooks implemented in src/core/ftq_passthrough.cpp. */
ftq_status pt_validate_scales(const ftq_format &fmt, const void *scales, uint64_t scales_bytes);
ftq_status pt_validate_fp8_payload_nan(const ftq_format &fmt, const uint8_t *payload, uint64_t payload_bytes);

} // namespace ftq_internal

#endif /* FTQ_INTERNAL_HPP */
