// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_INTERNAL_HPP
#define FTQ_INTERNAL_HPP

#include "ftq/ftq.h"
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ftq_internal {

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
    if (stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((stride_bytes % (ptrdiff_t)elem_size) != 0) return FTQ_E_BAD_ALIGNMENT;
    size_t min_bytes = 0;
    if (!safe_mul_size((size_t)min_elems, elem_size, &min_bytes)) return FTQ_E_BAD_SHAPE;
    if ((size_t)stride_bytes < min_bytes) return FTQ_E_BUFFER_TOO_SMALL;
    if (nrows > 1u) {
        size_t span = 0;
        if (!safe_mul_size((size_t)(nrows - 1u), (size_t)stride_bytes, &span)) return FTQ_E_BAD_SHAPE;
        if (span > (size_t)PTRDIFF_MAX - min_bytes) return FTQ_E_BAD_SHAPE;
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
    uint32_t mult = (fmt.flags & FTQ_F_ROT_OUT_128) ? FTQ_FWHT_BLOCK : FTQ_TILE_DIM;
    return align_up_u32(fmt.rows, mult);
}

static inline uint32_t padded_cols_for(const ftq_format &fmt) {
    uint32_t mult = (fmt.flags & FTQ_F_ROT_IN_128) ? FTQ_FWHT_BLOCK : FTQ_TILE_DIM;
    return align_up_u32(fmt.cols, mult);
}

/* Shared across CPU, CUDA, and Metal: true iff a tile-row using an INT8 LUT has
 * fine_bits == 0 or an effective fine_delta aligned to an even 2^-6 grid step
 * (bounds fine_delta <= 256.0f so integer products cannot overflow). An eligible
 * tile-row can still trigger per-row absmax requantization if any code exceeds [-127, 127]. */
static inline bool is_tile_row_i8_grid_eligible(uint8_t lut_kind, uint8_t fine_bits,
                                                float fine_delta, int *out_half_step = nullptr) {
    if (lut_kind != FTQ_LUT_INT8_1024 && lut_kind != FTQ_LUT_INT8_512) return false;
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

/* Resolved pair LUT for CPU/SIMD execution (non-negative magnitudes in a[], b[]). */
struct PairLutF32 {
    float    a[FTQ_LUT_MAX_ENTRIES];
    float    b[FTQ_LUT_MAX_ENTRIES];
    uint32_t shift;    /* 21 for 1024 entries, 22 for 512 entries */
    uint32_t mask;     /* 1023 or 511 */
    uint32_t entries;  /* 1024 or 512 */
};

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
static inline void ftq_unpack_fine_row16(const uint8_t *fine_base, uint32_t row, uint32_t fb, uint8_t out_u[16]) {
    if (fb == 0u) {
        std::memset(out_u, 0, 16);
        return;
    }
    if (fb == 1u) {
        uint16_t b1 = load_le16(fine_base + 2u * row);
        for (int c = 0; c < 16; c++) out_u[c] = (uint8_t)((b1 >> c) & 1u);
    } else if (fb == 2u) {
        uint32_t b2 = load_le32(fine_base + 4u * row);
        for (int c = 0; c < 16; c++) out_u[c] = (uint8_t)((b2 >> (2 * c)) & 3u);
    } else if (fb == 3u) {
        uint32_t b2 = load_le32(fine_base + 4u * row);
        uint16_t b1 = load_le16(fine_base + 64u + 2u * row);
        for (int c = 0; c < 16; c++)
            out_u[c] = (uint8_t)(((b2 >> (2 * c)) & 3u) | (((b1 >> c) & 1u) << 2));
    } else if (fb == 4u) {
        uint32_t lo = load_le32(fine_base + 4u * row);
        uint32_t hi = load_le32(fine_base + 64u + 4u * row);
        for (int c = 0; c < 8; c++) out_u[c] = (uint8_t)((lo >> (4 * c)) & 15u);
        for (int c = 0; c < 8; c++) out_u[c + 8] = (uint8_t)((hi >> (4 * c)) & 15u);
    } else if (fb == 5u) {
        uint32_t lo = load_le32(fine_base + 4u * row);
        uint32_t hi = load_le32(fine_base + 64u + 4u * row);
        uint16_t b1 = load_le16(fine_base + 128u + 2u * row);
        for (int c = 0; c < 8; c++) out_u[c] = (uint8_t)(((lo >> (4 * c)) & 15u) | (((b1 >> c) & 1u) << 4));
        for (int c = 0; c < 8; c++) out_u[c + 8] = (uint8_t)(((hi >> (4 * c)) & 15u) | (((b1 >> (c + 8)) & 1u) << 4));
    } else { /* fb == 6 */
        uint32_t lo = load_le32(fine_base + 4u * row);
        uint32_t hi = load_le32(fine_base + 64u + 4u * row);
        uint32_t b2 = load_le32(fine_base + 128u + 4u * row);
        for (int c = 0; c < 8; c++) out_u[c] = (uint8_t)(((lo >> (4 * c)) & 15u) | (((b2 >> (2 * c)) & 3u) << 4));
        for (int c = 0; c < 8; c++) out_u[c + 8] = (uint8_t)(((hi >> (4 * c)) & 15u) | (((b2 >> (2 * (c + 8))) & 3u) << 4));
    }
}

static inline void ftq_pack_fine_row16(const uint8_t in_u[16], uint32_t row, uint32_t fb, uint8_t *fine_base) {
    if (fb == 0u) return;
    if (fb == 1u) {
        uint16_t b1 = 0;
        for (int c = 0; c < 16; c++) b1 |= (uint16_t)((in_u[c] & 1u) << c);
        store_le16(fine_base + 2u * row, b1);
    } else if (fb == 2u) {
        uint32_t b2 = 0;
        for (int c = 0; c < 16; c++) b2 |= (uint32_t)(in_u[c] & 3u) << (2 * c);
        store_le32(fine_base + 4u * row, b2);
    } else if (fb == 3u) {
        uint32_t b2 = 0; uint16_t b1 = 0;
        for (int c = 0; c < 16; c++) {
            b2 |= (uint32_t)(in_u[c] & 3u) << (2 * c);
            b1 |= (uint16_t)(((in_u[c] >> 2) & 1u) << c);
        }
        store_le32(fine_base + 4u * row, b2);
        store_le16(fine_base + 64u + 2u * row, b1);
    } else if (fb == 4u) {
        uint32_t lo = 0, hi = 0;
        for (int c = 0; c < 8; c++) lo |= (uint32_t)(in_u[c] & 15u) << (4 * c);
        for (int c = 0; c < 8; c++) hi |= (uint32_t)(in_u[c + 8] & 15u) << (4 * c);
        store_le32(fine_base + 4u * row, lo);
        store_le32(fine_base + 64u + 4u * row, hi);
    } else if (fb == 5u) {
        uint32_t lo = 0, hi = 0; uint16_t b1 = 0;
        for (int c = 0; c < 8; c++) lo |= (uint32_t)(in_u[c] & 15u) << (4 * c);
        for (int c = 0; c < 8; c++) hi |= (uint32_t)(in_u[c + 8] & 15u) << (4 * c);
        for (int c = 0; c < 16; c++) b1 |= (uint16_t)(((in_u[c] >> 4) & 1u) << c);
        store_le32(fine_base + 4u * row, lo);
        store_le32(fine_base + 64u + 4u * row, hi);
        store_le16(fine_base + 128u + 2u * row, b1);
    } else { /* fb == 6 */
        uint32_t lo = 0, hi = 0, b2 = 0;
        for (int c = 0; c < 8; c++) lo |= (uint32_t)(in_u[c] & 15u) << (4 * c);
        for (int c = 0; c < 8; c++) hi |= (uint32_t)(in_u[c + 8] & 15u) << (4 * c);
        for (int c = 0; c < 16; c++) b2 |= (uint32_t)((in_u[c] >> 4) & 3u) << (2 * c);
        store_le32(fine_base + 4u * row, lo);
        store_le32(fine_base + 64u + 4u * row, hi);
        store_le32(fine_base + 128u + 4u * row, b2);
    }
}

/* Exact dyadic scaling constant for INT8 LUT modes: q_i8 * (1/64) is 100% lossless in IEEE FP16. */
static constexpr float FTQ_INT8_DYADIC_SCALE = 1.0f / 64.0f;

static inline bool is_lut_int8(uint8_t lut_kind) {
    return lut_kind == FTQ_LUT_INT8_1024 || lut_kind == FTQ_LUT_INT8_512;
}

static inline uint32_t lut_entry_count(uint8_t lut_kind) {
    if (lut_kind == FTQ_LUT_INT8_1024 || lut_kind == FTQ_LUT_FP16_1024) return FTQ_LUT_FIB1024;
    if (lut_kind == FTQ_LUT_INT8_512  || lut_kind == FTQ_LUT_FP16_512)  return FTQ_LUT_FIB512;
    return 0u;
}

enum class I8GridClass : uint8_t {
    off_grid = 0u,
    grid_safe = 1u,
    grid_may_overflow = 2u,
};

/* 返回 INT8 LUT 中绝对值最大的码字；非 INT8 LUT 或无法解析时保守返回 127。 */
static inline uint32_t max_lut_abs_i8_from_raw(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                                               const void *custom_lut) {
    if (!is_lut_int8(lut_kind)) return 127u;
    const uint32_t M = lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u) return 127u;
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

/* 判定某 tile-row 在 INT8 网格路径下的溢出风险：仅当 max_lut_abs_i8 + max_fine <= 127 时可省去溢出检查。 */
static inline I8GridClass classify_tile_row_i8_grid(uint8_t lut_kind, uint8_t fine_bits,
                                                    float fine_delta, uint32_t max_lut_abs_i8) {
    int half_step = 0;
    if (!is_tile_row_i8_grid_eligible(lut_kind, fine_bits, fine_delta, &half_step)) {
        return I8GridClass::off_grid;
    }
    if (fine_bits == 0u || half_step == 0) {
        return (max_lut_abs_i8 <= 127u) ? I8GridClass::grid_safe : I8GridClass::grid_may_overflow;
    }
    uint64_t max_fine = ((uint64_t(1) << fine_bits) - 1ull) * uint64_t(half_step);
    return (uint64_t(max_lut_abs_i8) + max_fine <= 127ull) ? I8GridClass::grid_safe
                                                            : I8GridClass::grid_may_overflow;
}

/* Resolve PairLutF32 (CPU/SIMD/GPU), exact INT8 LUT (single-pass dequant_i8), or packed half2 (Metal/CUDA).
 * Implemented inline using public ftq_builtin_lut_resolve() so GPU backends link cleanly against libftq shared. */
static inline void resolve_lut_f32_from_raw(uint8_t lut_kind, const void *lut_ptr, PairLutF32 &out) {
    const uint32_t M = lut_entry_count(lut_kind);
    out.entries = M;
    out.shift   = (M == FTQ_LUT_FIB1024) ? 21u : 22u;
    out.mask    = (M > 0u) ? (M - 1u) : 0u;
    const void *src = lut_ptr ? lut_ptr : ftq_builtin_lut_resolve(lut_kind, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1);
    if (!src || M == 0u) return;
    if (is_lut_int8(lut_kind)) {
        const int8_t *p = static_cast<const int8_t *>(src);
        for (uint32_t m = 0; m < M; m++) {
            int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
            int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
            out.a[m] = (float)qa * FTQ_INT8_DYADIC_SCALE;
            out.b[m] = (float)qb * FTQ_INT8_DYADIC_SCALE;
        }
        return;
    }
    const uint8_t *raw = static_cast<const uint8_t *>(src);
    for (uint32_t m = 0; m < M; m++) {
        out.a[m] = std::fabs(fp16_to_fp32(load_le16(raw + 4u * m + 0u)));
        out.b[m] = std::fabs(fp16_to_fp32(load_le16(raw + 4u * m + 2u)));
    }
}

static inline void resolve_lut_f32(const ftq_tensor *t, PairLutF32 &out_lut) {
    resolve_lut_f32_from_raw(t->fmt.lut_kind, t->lut, out_lut);
}

void resolve_lut_i8(const ftq_tensor *t, int8_t out_a[FTQ_LUT_MAX_ENTRIES],
                    int8_t out_b[FTQ_LUT_MAX_ENTRIES], uint32_t *out_shift, uint32_t *out_mask);

static inline void resolve_lut_half2_u32(uint8_t lut_kind, const void *lut_ptr,
                                         uint32_t out_h2[FTQ_LUT_MAX_ENTRIES], uint32_t *out_entries) {
    const uint32_t M = lut_entry_count(lut_kind);
    const void *src = lut_ptr ? lut_ptr : ftq_builtin_lut_resolve(lut_kind, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1);
    if (!src || M == 0u) {
        if (out_entries) *out_entries = 0u;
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

/* Load per-row scale as float32 (alignment-safe via memcpy) */
static inline float load_row_scale(const ftq_tensor *t, uint32_t row) {
    const uint8_t *base = static_cast<const uint8_t *>(t->scales);
    if (t->fmt.scale_kind == FTQ_SCALE_FP32) {
        float v;
        std::memcpy(&v, base + (size_t)row * sizeof(float), sizeof(float));
        return v;
    }
    uint16_t h;
    std::memcpy(&h, base + (size_t)row * sizeof(uint16_t), sizeof(uint16_t));
    return fp16_to_fp32(h);
}

/* CRC32 (IEEE 802.3 / zlib compatible) */
uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len);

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
                                                   ftq_blob_layout *out) {
    uint64_t limit = (max_blob_bytes == 0u) ? UINT64_MAX : max_blob_bytes;
    if (!hdr64 || !out || limit < 64u) return FTQ_E_CORRUPT;
    if (load_le32(hdr64 + 0) != FTQ_MAGIC_U32) return FTQ_E_CORRUPT;
    if (load_le32(hdr64 + 4) != FTQ_FORMAT_VERSION) return FTQ_E_ABI_MISMATCH;

    uint32_t has_lut_raw = load_le32(hdr64 + 60);
    if ((has_lut_raw & ~1u) != 0u) return FTQ_E_CORRUPT;
    uint32_t has_lut = has_lut_raw & 1u;

    std::memset(out, 0, sizeof(*out));
    deserialize_format_le(hdr64 + 8, out->fmt);
    ftq_status st = ftq_format_validate(&out->fmt);
    if (st != FTQ_OK) return st;
    if (((out->fmt.flags & FTQ_F_CUSTOM_LUT) != 0u) != (has_lut != 0u)) return FTQ_E_CORRUPT;

    uint64_t payload_bytes = load_le64(hdr64 + 40);
    uint64_t scales_bytes  = load_le64(hdr64 + 48);

    uint32_t pr = padded_rows_for(out->fmt);
    uint32_t pc = padded_cols_for(out->fmt);
    uint64_t need_scales = (uint64_t)pr * (out->fmt.scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (scales_bytes != need_scales) return FTQ_E_CORRUPT;

    if (!(out->fmt.flags & FTQ_F_VAR_RATE)) {
        uint64_t need_pl = (uint64_t)(pr / FTQ_TILE_DIM) * (uint64_t)(pc / FTQ_TILE_DIM) *
                           4u * (uint64_t)out->fmt.rate_q3;
        if (payload_bytes != need_pl) return FTQ_E_CORRUPT;
    }

    uint64_t off = 64u;
    out->crc32 = load_le32(hdr64 + 56);
    out->flags_ext = has_lut_raw;

    out->payload_offset = off;
    out->payload_bytes = payload_bytes;
    if (!advance_section_u64(off, payload_bytes, limit)) return FTQ_E_CORRUPT;

    out->scales_offset = off;
    out->scales_bytes = scales_bytes;
    if (!advance_section_u64(off, scales_bytes, limit)) return FTQ_E_CORRUPT;

    if (has_lut) {
        size_t lb = ftq_lut_byte_size(out->fmt.lut_kind);
        out->lut_offset = off;
        out->lut_bytes = lb;
        if (!advance_section_u64(off, lb, limit)) return FTQ_E_CORRUPT;
    }
    if (out->fmt.flags & FTQ_F_ROT_IN_128) {
        uint64_t sin_b = pc / 8u;
        out->signs_in_offset = off;
        out->signs_in_bytes = sin_b;
        if (!advance_section_u64(off, sin_b, limit)) return FTQ_E_CORRUPT;
    }
    if (out->fmt.flags & FTQ_F_ROT_OUT_128) {
        uint64_t sout_b = pr / 8u;
        out->signs_out_offset = off;
        out->signs_out_bytes = sout_b;
        if (!advance_section_u64(off, sout_b, limit)) return FTQ_E_CORRUPT;
    }
    if (out->fmt.flags & FTQ_F_VAR_RATE) {
        uint64_t rb = (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta);
        out->row_meta_offset = off;
        out->row_meta_bytes = rb;
        if (!advance_section_u64(off, rb, limit)) return FTQ_E_CORRUPT;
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
    void (*gemv_tile_row_f32)(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                              uint32_t nc, uint32_t fb, float fine_delta,
                              const PairLutF32 &lut, const float row_scales[16],
                              const float *x, float y_out[16], uint32_t valid_rows);
    void (*fwht128_f32)(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign);
};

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

} // namespace ftq_internal

#endif /* FTQ_INTERNAL_HPP */
