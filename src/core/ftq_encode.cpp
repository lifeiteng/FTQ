// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>

namespace {

static uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static void generate_packed_signs(uint64_t seed, uint32_t count, uint8_t *out_bytes) {
    uint32_t nbytes = count / 8u;
    std::memset(out_bytes, 0, nbytes);
    uint64_t st = seed;
    for (uint32_t i = 0; i < count; i++) {
        if ((splitmix64(st) >> 63) & 1u) out_bytes[i >> 3] |= (uint8_t)(1u << (i & 7u));
    }
}

/* Precomputed 65,536-state pair table + compact emitter indices for exact & beam Viterbi */
struct StateTable {
    float    v0[65536];
    float    v1[65536];
    uint16_t signed_pair_index[65536];
    uint8_t  signed_code[65536];
    alignas(64) uint16_t blocked_pidx[5][65536];
    alignas(64) uint8_t  blocked_code[5][65536];
    float    lut_a[FTQ_LUT_MAX_ENTRIES];
    float    lut_b[FTQ_LUT_MAX_ENTRIES];
    int8_t   lut_a_i8[FTQ_LUT_MAX_ENTRIES];
    int8_t   lut_b_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t lut_entries;
    bool     use_i8_lut;
    bool     is_e2m1;
    int      coarse_i8_gcd;
    float    rms;
    float    max_abs;
};

static void build_state_table(const ftq_internal::PairLutF32 &lut, bool use_i8_lut, StateTable &st) {
    auto gcd_u32 = [](uint32_t a, uint32_t b) {
        while (b != 0u) {
            uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    };
    double ss = 0.0;
    float mx = 0.0f;
    uint32_t g_i8 = 0u;
    st.lut_entries = lut.entries;
    st.use_i8_lut = use_i8_lut;
    st.is_e2m1 = (lut.is_e2m1 != 0u && lut.entries == FTQ_LUT_FIB1024);
    for (uint32_t i = 0; i < lut.entries; i++) {
        st.lut_a[i] = lut.a[i];
        st.lut_b[i] = lut.b[i];
        int qa = (int)std::lrintf(lut.a[i] * 64.0f);
        int qb = (int)std::lrintf(lut.b[i] * 64.0f);
        if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
        if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
        st.lut_a_i8[i] = (int8_t)qa;
        st.lut_b_i8[i] = (int8_t)qb;
        if (use_i8_lut) {
            g_i8 = gcd_u32(g_i8, (uint32_t)qa);
            g_i8 = gcd_u32(g_i8, (uint32_t)qb);
        }
        if (lut.a[i] > mx) mx = lut.a[i];
        if (lut.b[i] > mx) mx = lut.b[i];
    }
    for (uint32_t s = 0; s < 65536u; s++) {
        uint32_t h = (uint32_t)s * FTQ_FIB_HASH;
        uint32_t m = (h >> lut.shift) & lut.mask;
        uint32_t s0 = (h >> 15) & 1u;
        uint32_t s1 = (h >> 31) & 1u;
        float a = s0 ? -lut.a[m] : lut.a[m];
        float b = s1 ? -lut.b[m] : lut.b[m];
        st.v0[s] = a;
        st.v1[s] = b;
        st.signed_pair_index[s] = (uint16_t)((m << 2) | (s0 << 1) | s1);
        if (st.is_e2m1) {
            uint8_t packed = lut.e2m1_packed[m];
            uint8_t ca_s = (uint8_t)((packed & 7u) | (s0 << 3u));
            uint8_t cb_s = (uint8_t)(((packed >> 4u) & 7u) | (s1 << 3u));
            st.signed_code[s] = (uint8_t)(ca_s | (cb_s << 4u));
        } else {
            st.signed_code[s] = 0u;
        }
        ss += (double)a * a + (double)b * b;
    }
    for (uint32_t f = 2u; f <= 6u; ++f) {
        const uint32_t G = 1u << (16u - f);
        const uint32_t H = 1u << f;
        const uint32_t shift_top = 16u - f;
        uint16_t *blk_p = st.blocked_pidx[f - 2u];
        uint8_t  *blk_c = st.blocked_code[f - 2u];
        size_t pos = 0u;
        for (uint32_t g0 = 0; g0 < G; g0 += 8u) {
            for (uint32_t hh = 0; hh < H; ++hh) {
                const uint32_t s_base = g0 | (hh << shift_top);
                for (uint32_t dg = 0; dg < 8u; ++dg) {
                    const uint32_t s = s_base + dg;
                    blk_p[pos] = st.signed_pair_index[s];
                    blk_c[pos] = st.signed_code[s];
                    ++pos;
                }
            }
        }
    }
    st.coarse_i8_gcd = (use_i8_lut && g_i8 > 0u) ? (int)g_i8 : 1;
    st.rms = (float)std::sqrt(ss / 131072.0);
    st.max_abs = mx > 0.0f ? mx : (use_i8_lut ? (127.0f * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 3.2f);
}

static const StateTable *builtin_state_table(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version) {
    if (lut_version != FTQ_LUT_VER_V1) return nullptr;
    int slot = -1;
    if (lut_id == FTQ_LUT_ID_GAUSS_FIB && lut_kind <= FTQ_LUT_E2M1_1024) {
        slot = (int)lut_kind;
    } else if (lut_kind == FTQ_LUT_E2M1_1024 &&
               lut_id >= FTQ_LUT_ID_E2M1_S150 && lut_id <= FTQ_LUT_ID_E2M1_P1_ROT_LO) {
        slot = 5 + (int)(lut_id - FTQ_LUT_ID_E2M1_S150);
    }
    if (slot < 0 || slot >= 10) return nullptr;
    static std::once_flag flags[10];
    static std::unique_ptr<StateTable> tables[10];
    std::call_once(flags[slot], [slot, lut_kind, lut_id, lut_version]() {
        const auto *plut = ftq_internal::builtin_pair_lut(lut_kind, lut_id, lut_version);
        if (!plut) return;
        std::unique_ptr<StateTable> ptr(new (std::nothrow) StateTable{});
        if (!ptr) return;
        build_state_table(*plut, ftq_internal::is_lut_dyadic_i8_grid(lut_kind), *ptr);
        tables[slot] = std::move(ptr);
    });
    return tables[slot].get();
}

/* Snap step size to grid; fine code range clamping is handled in quant_fine_one. */
static inline float snap_int8_fine_delta(float d_dyadic) {
    float d_i8 = d_dyadic * 64.0f;
    int half_step = (int)std::lrintf(d_i8 * 0.5f);
    if (half_step < 1) half_step = 1;
    if (half_step > 63) half_step = 63;
    return (float)(2 * half_step) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
}

/* Power-of-2 bitmask for non-aliasing half_step on sparse dyadic coarse grids (e.g. E2M1 gcd=8).
 * Fine offsets (2*u - (2^fb - 1)) * hs always multiply hs by an odd factor:
 *   - For fb >= 2 (or p2 == 2), hs must be odd so fine levels do not collapse onto a coarser sublattice.
 *   - For fb == 1 and p2 >= 4, hs must not be divisible by p2/2 (avoids midpoint/coarse collisions). */
static inline int non_aliasing_hs_mask(uint32_t fb, int coarse_i8_gcd) {
    if (fb == 0u || coarse_i8_gcd <= 1) return 0;
    const int p2 = coarse_i8_gcd & -coarse_i8_gcd;
    if (p2 <= 1) return 0;
    if (fb >= 2u || p2 == 2) return 1;
    return (p2 >> 1) - 1;
}

static inline bool half_step_is_non_aliasing(int hs, uint32_t fb, int coarse_i8_gcd) {
    const int mask = non_aliasing_hs_mask(fb, coarse_i8_gcd);
    return mask == 0 || (hs & mask) != 0;
}

static inline float snap_int8_fine_delta_for(float d_dyadic, uint32_t fb, int coarse_i8_gcd) {
    const int mask = non_aliasing_hs_mask(fb, coarse_i8_gcd);
    if (mask == 0) return snap_int8_fine_delta(d_dyadic);
    const float d_half = d_dyadic * 32.0f;
    int hs = (int)std::lrintf(d_half);
    if (hs < 1) hs = 1;
    if (hs > 63) hs = 63;
    if ((hs & mask) == 0) {
        int hs_lo = hs - 1;
        while (hs_lo >= 1 && (hs_lo & mask) == 0) --hs_lo;
        int hs_hi = hs + 1;
        while (hs_hi <= 63 && (hs_hi & mask) == 0) ++hs_hi;
        if (hs_lo < 1) {
            hs = hs_hi;
        } else if (hs_hi > 63) {
            hs = hs_lo;
        } else {
            const float d_lo = std::fabs(d_half - (float)hs_lo);
            const float d_hi = std::fabs((float)hs_hi - d_half);
            hs = (d_hi <= d_lo) ? hs_hi : hs_lo;
        }
    }
    return (float)(2 * hs) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
}

/* Quantize one fine residual with NaN-safe clamping and exact INT8 [-127, 127] range guarantee. */
static inline float quant_fine_one(float c, float yv, uint32_t fb, float fine_delta,
                                   float inv_d, float fhalf, float max_f,
                                   bool use_i8_lut, int q_c, int half_step, uint8_t *u_out) {
    if (fb == 0u || fine_delta <= 0.0f) {
        if (u_out) *u_out = 0u;
        return c;
    }
    float fi = std::rintf((yv - c) * inv_d + fhalf);
    int u = !(fi >= 0.0f) ? 0 : (fi >= max_f ? (int)max_f : (int)fi);
    if (use_i8_lut) {
        const int Lf_m1 = (1 << fb) - 1;
        int q = q_c + (2 * u - Lf_m1) * half_step;
        while (q > 127 && u > 0) {
            u--;
            q = q_c + (2 * u - Lf_m1) * half_step;
        }
        while (q < -127 && u < Lf_m1) {
            u++;
            q = q_c + (2 * u - Lf_m1) * half_step;
        }
        if (u_out) *u_out = (uint8_t)u;
        return (float)q * ftq_internal::FTQ_INT8_DYADIC_SCALE;
    }
    if (u_out) *u_out = (uint8_t)u;
    return c + ((float)u - fhalf) * fine_delta;
}

/* Fit custom per-tensor empirical positive-quadrant pair LUT across all 4 LUT kinds.
 * For INT8 kinds, maps [0, max_quantile] directly onto [0, 127] (zero clipping, exact INT8 grid). */
static bool fit_custom_quantile_lut(const float *stored_weights, uint32_t rows_valid, uint32_t cols_valid,
                                    uint32_t pr, uint32_t pc, const float *row_scales,
                                    uint8_t lut_kind, void *lut_out, ftq_internal::PairLutF32 &out_lut) {
    const size_t total = (size_t)rows_valid * (size_t)cols_valid;
    const size_t max_samples = 262144u;
    const size_t stride = (total > max_samples) ? (total / max_samples) : 1u;
    size_t cap = (total < max_samples ? total : max_samples) + 16u;
    float *samp = static_cast<float *>(std::malloc(cap * sizeof(float)));
    if (!samp) return false;
    size_t ns = 0;
    for (size_t idx = 0; idx < total && ns < cap; idx += stride) {
        uint32_t r = (uint32_t)(idx / cols_valid);
        uint32_t c = (uint32_t)(idx % cols_valid);
        float sc = row_scales[r];
        if (sc > 0.0f) samp[ns++] = std::fabs(stored_weights[(size_t)r * pc + c] / sc);
    }
    (void)pr;
    if (ns == 0u) {
        std::free(samp);
        ftq_internal::resolve_lut_f32_from_raw(lut_kind, nullptr, out_lut);
        if (lut_out) {
            if (lut_kind == FTQ_LUT_INT8_1024)
                std::memcpy(lut_out, ftq_builtin_lut_int8_1024(), ftq_lut_byte_size(lut_kind));
            else if (lut_kind == FTQ_LUT_INT8_512)
                std::memcpy(lut_out, ftq_builtin_lut_int8_512(), ftq_lut_byte_size(lut_kind));
            else if (lut_kind == FTQ_LUT_FP16_512)
                std::memcpy(lut_out, ftq_builtin_lut_fp16_512(), ftq_lut_byte_size(lut_kind));
            else if (lut_kind == FTQ_LUT_E2M1_1024)
                std::memcpy(lut_out, ftq_builtin_lut_e2m1_1024(), ftq_lut_byte_size(lut_kind));
            else
                std::memcpy(lut_out, ftq_builtin_lut_fp16_1024(), ftq_lut_byte_size(lut_kind));
        }
        return true;
    }
    std::sort(samp, samp + ns);
    auto q_at = [&](double u) -> float {
        if (u < 0.0) u = 0.0; else if (u > 1.0) u = 1.0;
        double pos = u * (double)(ns - 1u);
        size_t i0 = (size_t)pos;
        size_t i1 = (i0 + 1u < ns) ? (i0 + 1u) : (ns - 1u);
        double f = pos - (double)i0;
        return (float)((double)samp[i0] * (1.0 - f) + (double)samp[i1] * f);
    };

    const uint32_t M = ftq_internal::lut_entry_count(lut_kind);
    const double phi = 0.61803398874989484820458683436564;
    out_lut.entries = M;
    out_lut.shift   = (M == FTQ_LUT_FIB1024) ? 21u : 22u;
    out_lut.mask    = M - 1u;

    if (ftq_internal::is_lut_e2m1(lut_kind)) {
        float raw_a[FTQ_LUT_MAX_ENTRIES], raw_b[FTQ_LUT_MAX_ENTRIES];
        float mx = 0.0f;
        double ss = 0.0;
        for (uint32_t m = 0; m < M; m++) {
            raw_a[m] = q_at(((double)m + 0.5) / (double)M);
            raw_b[m] = q_at(std::fmod((double)m * phi + 0.5 / (double)M, 1.0));
            if (raw_a[m] > mx) mx = raw_a[m];
            if (raw_b[m] > mx) mx = raw_b[m];
            ss += (double)raw_a[m] * raw_a[m] + (double)raw_b[m] * raw_b[m];
        }
        constexpr float kGaussE2M1Scale = 0.25f * 2.053386f;
        const float raw_rms = (M > 0u && ss > 0.0) ? (float)std::sqrt(ss / (double)(2u * M)) : 1.0f;
        const float inv_q = mx > 0.0f ? std::max(1.5f / mx, kGaussE2M1Scale / raw_rms) : 0.0f;
        uint8_t *p = static_cast<uint8_t *>(lut_out);
        out_lut.is_e2m1 = 1u;
        for (uint32_t m = 0; m < M; m++) {
            uint8_t ca = ftq_internal::snap_to_e2m1_dyadic_code(raw_a[m] * inv_q);
            uint8_t cb = ftq_internal::snap_to_e2m1_dyadic_code(raw_b[m] * inv_q);
            uint8_t packed = (uint8_t)(ca | (cb << 4u));
            if (p) p[m] = packed;
            out_lut.e2m1_packed[m] = packed;
            out_lut.a[m] = ftq_internal::kE2M1DyadicLevelsF32[ca];
            out_lut.b[m] = ftq_internal::kE2M1DyadicLevelsF32[cb];
        }
    } else if (ftq_internal::is_lut_int8(lut_kind)) {
        float raw_a[FTQ_LUT_MAX_ENTRIES], raw_b[FTQ_LUT_MAX_ENTRIES];
        float mx = 0.0f;
        for (uint32_t m = 0; m < M; m++) {
            raw_a[m] = q_at(((double)m + 0.5) / (double)M);
            raw_b[m] = q_at(std::fmod((double)m * phi + 0.5 / (double)M, 1.0));
            if (raw_a[m] > mx) mx = raw_a[m];
            if (raw_b[m] > mx) mx = raw_b[m];
        }
        float inv_q = mx > 0.0f ? (127.0f / mx) : 0.0f;
        int8_t *p = static_cast<int8_t *>(lut_out);
        for (uint32_t m = 0; m < M; m++) {
            int qa = (int)std::lrintf(raw_a[m] * inv_q);
            int qb = (int)std::lrintf(raw_b[m] * inv_q);
            if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
            if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
            if (p) { p[2u * m] = (int8_t)qa; p[2u * m + 1u] = (int8_t)qb; }
            out_lut.a[m] = (float)qa * ftq_internal::FTQ_INT8_DYADIC_SCALE;
            out_lut.b[m] = (float)qb * ftq_internal::FTQ_INT8_DYADIC_SCALE;
        }
    } else {
        uint8_t *raw = static_cast<uint8_t *>(lut_out);
        for (uint32_t m = 0; m < M; m++) {
            float a = q_at(((double)m + 0.5) / (double)M);
            float b = q_at(std::fmod((double)m * phi + 0.5 / (double)M, 1.0));
            uint16_t ha = ftq_internal::fp32_to_fp16(a) & 0x7FFFu;
            uint16_t hb = ftq_internal::fp32_to_fp16(b) & 0x7FFFu;
            if (raw) {
                ftq_internal::store_le16(raw + 4u * m + 0u, ha);
                ftq_internal::store_le16(raw + 4u * m + 2u, hb);
            }
            out_lut.a[m] = ftq_internal::fp16_to_fp32(ha);
            out_lut.b[m] = ftq_internal::fp16_to_fp32(hb);
        }
    }
    ftq_internal::populate_lut_ab(out_lut);
    std::free(samp);
    return true;
}

/* Pack 128 trellis steps (MSB-first stream) into nc/2 uint32 words */
static void pack_coarse_stream(const uint16_t states[128], uint32_t nc, uint8_t *out_tile_bytes) {
    const uint32_t coarse_words = nc >> 1;
    uint32_t cw[32];
    std::memset(cw, 0, sizeof(cw));
    uint32_t bit_pos = 0;
    uint32_t prev_end = 0;
    for (uint32_t j = 0; j < 128u; j++) {
        uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
        uint32_t f = end_b - prev_end;
        prev_end = end_b;
        uint32_t fresh = (uint32_t)(states[j] & ((1u << f) - 1u));
        for (int b = (int)f - 1; b >= 0; b--, bit_pos++) {
            if ((fresh >> b) & 1u) {
                cw[bit_pos >> 5] |= 1u << (31u - (bit_pos & 31u));
            }
        }
    }
    for (uint32_t w = 0; w < coarse_words; w++) ftq_internal::store_le32(out_tile_bytes + 4u * w, cw[w]);
}

/* Pack 64 trellis steps (MSB-first byte stream) into nc bytes */
static void pack_coarse_stream_row128(const uint16_t states[64], uint32_t nc, uint8_t *out_tile_bytes) {
    std::memset(out_tile_bytes, 0, nc);
    uint32_t bit_pos = 0;
    uint32_t prev_end = 0;
    for (uint32_t j = 0; j < 64u; j++) {
        uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
        uint32_t f = end_b - prev_end;
        prev_end = end_b;
        uint32_t fresh = (uint32_t)(states[j] & ((1u << f) - 1u));
        for (int b = (int)f - 1; b >= 0; b--, bit_pos++) {
            if ((fresh >> b) & 1u) {
                out_tile_bytes[bit_pos >> 3] |= (uint8_t)(1u << (7u - (bit_pos & 7u)));
            }
        }
    }
}

/* Pre-allocated per-worker scratch (zero dynamic allocations inside worker threads!) */
struct WorkerScratch {
    float    *open_cost; /* adaptive only, saved before the fixed-boundary pass */
    float    *cost;    /* 65536 (EXACT) */
    float    *ncost;   /* 65536 (EXACT) */
    float    *gmin;    /* 65536 (EXACT) */
    uint8_t  *garg;    /* 65536 (EXACT) */
    uint8_t  *bp;      /* 128 * 65536 (EXACT) */
    uint16_t *cur_st;  /* beam (BEAM) */
    uint16_t *nxt_st;  /* beam (BEAM) */
    float    *cur_co;  /* beam (BEAM) */
    float    *nxt_co;  /* beam (BEAM) */
    uint32_t *hist;    /* 128 * beam (BEAM) */
    uint64_t *cands;   /* 64 * beam (BEAM): (cost_u32 << 32) | ((parent_idx << 8) | fresh) */
    float    *w_work;  /* 16 * pc (LDLQ) */
    uint16_t *beam_best_b; /* 16384 group-dedup table (pre-initialized to 0xFFFF) */
};

static inline uint64_t make_beam_key(float cost, uint32_t meta) {
    uint32_t bits = 0x7F800000u;
    if (cost <= 0.0f) {
        bits = 0u;
    } else if (cost < std::numeric_limits<float>::infinity()) {
        std::memcpy(&bits, &cost, sizeof(bits));
    }
    return (uint64_t(bits) << 32) | uint64_t(meta);
}

static inline float beam_key_cost(uint64_t key) {
    uint32_t bits = (uint32_t)(key >> 32);
    float c = 0.0f;
    std::memcpy(&c, &bits, sizeof(c));
    return c;
}

static inline void compute_pair_cost_e2m1(float y0, float y1, float w0, float w1,
                                          uint32_t fb, float fine_delta,
                                          float inv_d, float fhalf, float max_f, int half_step,
                                          float *__restrict pair_cost) {
    alignas(16) float ea[16];
    alignas(16) float eb[16];
    if (fb == 0u) {
        for (uint32_t k = 0; k < 8u; ++k) {
            const float lv = ftq_internal::kE2M1DyadicLevelsF32[k];
            const float d0p = lv - y0, d0n = -lv - y0;
            const float d1p = lv - y1, d1n = -lv - y1;
            ea[k]      = w0 * d0p * d0p;
            ea[k + 8u] = w0 * d0n * d0n;
            eb[k]      = w1 * d1p * d1p;
            eb[k + 8u] = w1 * d1n * d1n;
        }
    } else {
        for (uint32_t k = 0; k < 8u; ++k) {
            const float lv = ftq_internal::kE2M1DyadicLevelsF32[k];
            const int ql = (int)ftq_internal::kE2M1DyadicLevelsI8[k];
            const float r0p = quant_fine_one( lv, y0, fb, fine_delta, inv_d, fhalf, max_f, true,  ql, half_step, nullptr);
            const float r0n = quant_fine_one(-lv, y0, fb, fine_delta, inv_d, fhalf, max_f, true, -ql, half_step, nullptr);
            const float r1p = quant_fine_one( lv, y1, fb, fine_delta, inv_d, fhalf, max_f, true,  ql, half_step, nullptr);
            const float r1n = quant_fine_one(-lv, y1, fb, fine_delta, inv_d, fhalf, max_f, true, -ql, half_step, nullptr);
            const float d0p = r0p - y0, d0n = r0n - y0;
            const float d1p = r1p - y1, d1n = r1n - y1;
            ea[k]      = w0 * d0p * d0p;
            ea[k + 8u] = w0 * d0n * d0n;
            eb[k]      = w1 * d1p * d1p;
            eb[k + 8u] = w1 * d1n * d1n;
        }
    }
#if defined(__ARM_NEON)
    const float32x4_t ea0 = vld1q_f32(ea + 0);
    const float32x4_t ea1 = vld1q_f32(ea + 4);
    const float32x4_t ea2 = vld1q_f32(ea + 8);
    const float32x4_t ea3 = vld1q_f32(ea + 12);
    for (uint32_t b = 0; b < 16u; ++b) {
        const float32x4_t veb = vdupq_n_f32(eb[b]);
        float *dst = pair_cost + (b << 4u);
        vst1q_f32(dst + 0,  vaddq_f32(ea0, veb));
        vst1q_f32(dst + 4,  vaddq_f32(ea1, veb));
        vst1q_f32(dst + 8,  vaddq_f32(ea2, veb));
        vst1q_f32(dst + 12, vaddq_f32(ea3, veb));
    }
#else
    for (uint32_t b = 0; b < 16u; ++b) {
        const float ebb = eb[b];
        float *dst = pair_cost + (b << 4u);
        for (uint32_t a = 0; a < 16u; ++a) dst[a] = ea[a] + ebb;
    }
#endif
}

static inline void compute_step_err_general(const StateTable &st,
                                            float y0, float y1, float w0, float w1,
                                            uint32_t fb, float fine_delta,
                                            float inv_d, float fhalf, float max_f, int half_step,
                                            float *__restrict step_err) {
    const uint32_t M = st.lut_entries;
    if (fb == 0u) {
        for (uint32_t m = 0; m < M; m++) {
            const float a = st.lut_a[m], b = st.lut_b[m];
            const float d0p = a - y0, d0n = -a - y0;
            const float d1p = b - y1, d1n = -b - y1;
            const float e0p = w0 * d0p * d0p, e0n = w0 * d0n * d0n;
            const float e1p = w1 * d1p * d1p, e1n = w1 * d1n * d1n;
            step_err[4u * m + 0u] = e0p + e1p;
            step_err[4u * m + 1u] = e0p + e1n;
            step_err[4u * m + 2u] = e0n + e1p;
            step_err[4u * m + 3u] = e0n + e1n;
        }
    } else {
        for (uint32_t m = 0; m < M; m++) {
            const float a = st.lut_a[m], b = st.lut_b[m];
            const int qa = st.lut_a_i8[m], qb = st.lut_b_i8[m];
            const float r0p = quant_fine_one( a, y0, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut,  qa, half_step, nullptr);
            const float r0n = quant_fine_one(-a, y0, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut, -qa, half_step, nullptr);
            const float r1p = quant_fine_one( b, y1, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut,  qb, half_step, nullptr);
            const float r1n = quant_fine_one(-b, y1, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut, -qb, half_step, nullptr);
            const float d0p = r0p - y0, d0n = r0n - y0;
            const float d1p = r1p - y1, d1n = r1n - y1;
            const float e0p = w0 * d0p * d0p, e0n = w0 * d0n * d0n;
            const float e1p = w1 * d1p * d1p, e1n = w1 * d1n * d1n;
            step_err[4u * m + 0u] = e0p + e1p;
            step_err[4u * m + 1u] = e0p + e1n;
            step_err[4u * m + 2u] = e0n + e1p;
            step_err[4u * m + 3u] = e0n + e1n;
        }
    }
}

template <uint32_t N_PAIRS, bool IS_E2M1>
static uint32_t viterbi_exact_pass_spec(const StateTable &st,
                                        const float *y, const float *w_imp,
                                        uint32_t nc, uint32_t fb, float fine_delta,
                                        int32_t start_state, bool record_bp,
                                        bool save_open_cost,
                                        WorkerScratch &ws) {
    uint32_t fresh[N_PAIRS];
    uint32_t prev_end = 0u;
    for (uint32_t j = 0; j < N_PAIRS; ++j) {
        const uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
        fresh[j] = end_b - prev_end;
        prev_end = end_b;
    }

    constexpr float INF_COST = std::numeric_limits<float>::infinity();
    float *cur_gmin = ws.cost;
    float *nxt_gmin = ws.ncost;

    const int Lf = 1 << fb;
    const float fhalf = fb ? (float)(Lf - 1) * 0.5f : 0.0f;
    const float max_f = (float)(Lf - 1);
    const float inv_d = (fb && fine_delta > 0.0f) ? (1.0f / fine_delta) : 0.0f;
    const int half_step = (st.use_i8_lut && fb) ? (int)std::lrintf(fine_delta * 32.0f) : 0;

    alignas(64) float pair_cost[256];
    alignas(64) float step_err[IS_E2M1 ? 1u : (4u * FTQ_LUT_MAX_ENTRIES)];

    auto build_step = [&](uint32_t j_step) {
        const float y0 = y[2u * j_step], y1 = y[2u * j_step + 1u];
        const float w0 = w_imp[2u * j_step], w1 = w_imp[2u * j_step + 1u];
        if constexpr (IS_E2M1) {
            compute_pair_cost_e2m1(y0, y1, w0, w1, fb, fine_delta, inv_d, fhalf, max_f, half_step, pair_cost);
        } else {
            compute_step_err_general(st, y0, y1, w0, w1, fb, fine_delta, inv_d, fhalf, max_f, half_step, step_err);
        }
    };

    const uint32_t f0 = fresh[0];
    const uint32_t G0 = 1u << (16u - f0);
    if (start_state < 0) {
        std::fill_n(cur_gmin, G0, 0.0f);
    } else {
        std::fill_n(cur_gmin, G0, INF_COST);
        const uint32_t s0 = (uint32_t)start_state;
        const uint32_t g_s = s0 & (G0 - 1u);
        const uint32_t h_s = s0 >> (16u - f0);
        cur_gmin[g_s] = 0.0f;
        if (record_bp) {
            std::memset(ws.bp, 0, G0);
            ws.bp[g_s] = (uint8_t)h_s;
        }
    }

    build_step(0u);
    const size_t bp_stride = (nc >= 24u) ? 8192u : 16384u;

    // An open-path winner only accounts for the suffix at the seam. Extend
    // through two groups of the prefix, then trace back to the actual seam.
    // The fixed-boundary pass still scores each pair exactly once.
    constexpr uint32_t lookahead = 16u;
    static_assert(N_PAIRS % 8u == 0 && lookahead % 8u == 0);
    const uint32_t steps = N_PAIRS + (start_state < 0 ? lookahead : 0u);
    for (uint32_t step = 1u; step < steps; ++step) {
        const uint32_t j = step % N_PAIRS;
        const uint32_t f_prev = fresh[(step - 1u) % N_PAIRS];
        if (step == N_PAIRS && save_open_cost) {
            // Adaptive closure requires the original, unextended open costs.
            for (uint32_t s = 0; s < 65536u; ++s) {
                const float err = IS_E2M1 ? pair_cost[st.signed_code[s]]
                                          : step_err[st.signed_pair_index[s]];
                ws.open_cost[s] = cur_gmin[s >> f_prev] + err;
            }
        }
        const uint32_t f_cur  = fresh[j];
        const uint32_t G_cur  = 1u << (16u - f_cur);
        const uint32_t H_cur  = 1u << f_cur;
        const uint32_t shift_top = 16u - f_cur;
        uint8_t *__restrict bp_row = (record_bp || step >= N_PAIRS) ? (ws.bp + (size_t)j * bp_stride) : nullptr;
        const float *__restrict se = IS_E2M1 ? pair_cost : step_err;
        const auto *__restrict p_ptr = [&]() {
            if constexpr (IS_E2M1) return st.blocked_code[f_cur - 2u];
            else return st.blocked_pidx[f_cur - 2u];
        }();

#if defined(__ARM_NEON)
        const float32x4_t vINF = vdupq_n_f32(INF_COST);
        if (f_prev >= 3u) {
            for (uint32_t g0 = 0; g0 < G_cur; g0 += 8u) {
                float32x4_t m_lo = vINF, m_hi = vINF;
                uint32x4_t a_lo = vdupq_n_u32(0u), a_hi = vdupq_n_u32(0u);
                for (uint32_t h = 0; h < H_cur; ++h) {
                    const uint32_t gp = (g0 | (h << shift_top)) >> f_prev;
                    const float32x4_t c_v = vdupq_n_f32(cur_gmin[gp]);
                    alignas(16) const float e8[8] = {
                        se[p_ptr[0]], se[p_ptr[1]], se[p_ptr[2]], se[p_ptr[3]],
                        se[p_ptr[4]], se[p_ptr[5]], se[p_ptr[6]], se[p_ptr[7]]
                    };
                    p_ptr += 8;
                    const float32x4_t v_lo = vaddq_f32(c_v, vld1q_f32(e8));
                    const float32x4_t v_hi = vaddq_f32(c_v, vld1q_f32(e8 + 4));
                    if (bp_row) {
                        const uint32x4_t vh = vdupq_n_u32(h);
                        const uint32x4_t cl = vcltq_f32(v_lo, m_lo);
                        const uint32x4_t ch = vcltq_f32(v_hi, m_hi);
                        a_lo = vbslq_u32(cl, vh, a_lo);
                        a_hi = vbslq_u32(ch, vh, a_hi);
                    }
                    m_lo = vminq_f32(v_lo, m_lo);
                    m_hi = vminq_f32(v_hi, m_hi);
                }
                vst1q_f32(nxt_gmin + g0, m_lo);
                vst1q_f32(nxt_gmin + g0 + 4u, m_hi);
                if (bp_row) {
                    const uint16x8_t a16 = vcombine_u16(vmovn_u32(a_lo), vmovn_u32(a_hi));
                    vst1_u8(bp_row + g0, vmovn_u16(a16));
                }
            }
        } else {
            for (uint32_t g0 = 0; g0 < G_cur; g0 += 8u) {
                float32x4_t m_lo = vINF, m_hi = vINF;
                uint32x4_t a_lo = vdupq_n_u32(0u), a_hi = vdupq_n_u32(0u);
                for (uint32_t h = 0; h < H_cur; ++h) {
                    const uint32_t gp0 = (g0 | (h << shift_top)) >> 2u;
                    const float32x4_t c_lo = vdupq_n_f32(cur_gmin[gp0]);
                    const float32x4_t c_hi = vdupq_n_f32(cur_gmin[gp0 + 1u]);
                    alignas(16) const float e8[8] = {
                        se[p_ptr[0]], se[p_ptr[1]], se[p_ptr[2]], se[p_ptr[3]],
                        se[p_ptr[4]], se[p_ptr[5]], se[p_ptr[6]], se[p_ptr[7]]
                    };
                    p_ptr += 8;
                    const float32x4_t v_lo = vaddq_f32(c_lo, vld1q_f32(e8));
                    const float32x4_t v_hi = vaddq_f32(c_hi, vld1q_f32(e8 + 4));
                    if (bp_row) {
                        const uint32x4_t vh = vdupq_n_u32(h);
                        const uint32x4_t cl = vcltq_f32(v_lo, m_lo);
                        const uint32x4_t ch = vcltq_f32(v_hi, m_hi);
                        a_lo = vbslq_u32(cl, vh, a_lo);
                        a_hi = vbslq_u32(ch, vh, a_hi);
                    }
                    m_lo = vminq_f32(v_lo, m_lo);
                    m_hi = vminq_f32(v_hi, m_hi);
                }
                vst1q_f32(nxt_gmin + g0, m_lo);
                vst1q_f32(nxt_gmin + g0 + 4u, m_hi);
                if (bp_row) {
                    const uint16x8_t a16 = vcombine_u16(vmovn_u32(a_lo), vmovn_u32(a_hi));
                    vst1_u8(bp_row + g0, vmovn_u16(a16));
                }
            }
        }
#else
        for (uint32_t g0 = 0; g0 < G_cur; g0 += 8u) {
            float m8[8] = {INF_COST, INF_COST, INF_COST, INF_COST, INF_COST, INF_COST, INF_COST, INF_COST};
            uint8_t a8[8] = {};
            for (uint32_t h = 0; h < H_cur; ++h) {
                const uint32_t s_base = g0 | (h << shift_top);
                for (uint32_t dg = 0; dg < 8u; ++dg) {
                    const float c = cur_gmin[(s_base + dg) >> f_prev] + se[p_ptr[dg]];
                    if (c < m8[dg]) { m8[dg] = c; a8[dg] = (uint8_t)h; }
                }
                p_ptr += 8;
            }
            std::memcpy(nxt_gmin + g0, m8, sizeof(m8));
            if (bp_row) std::memcpy(bp_row + g0, a8, sizeof(a8));
        }
#endif
        std::swap(cur_gmin, nxt_gmin);
        build_step(j);
    }

    if (start_state >= 0) return (uint32_t)start_state;

    const uint32_t f_last = fresh[N_PAIRS - 1u];
    const float *__restrict se_last = IS_E2M1 ? pair_cost : step_err;
    uint32_t best_s = 0u;
    float best_c = FLT_MAX;
#if defined(__ARM_NEON)
    float32x4_t bc_lo = vdupq_n_f32(FLT_MAX), bc_hi = vdupq_n_f32(FLT_MAX);
    uint32x4_t bs_lo = {0u, 1u, 2u, 3u}, bs_hi = {4u, 5u, 6u, 7u};
    uint32x4_t cur_idx_lo = {0u, 1u, 2u, 3u}, cur_idx_hi = {4u, 5u, 6u, 7u};
    const uint32x4_t step8 = vdupq_n_u32(8u);
    for (uint32_t s0 = 0; s0 < 65536u; s0 += 8u) {
        float32x4_t g_lo, g_hi;
        if (f_last >= 3u) {
            g_lo = g_hi = vdupq_n_f32(cur_gmin[s0 >> f_last]);
        } else {
            g_lo = vdupq_n_f32(cur_gmin[s0 >> 2u]);
            g_hi = vdupq_n_f32(cur_gmin[(s0 >> 2u) + 1u]);
        }
        alignas(16) float e8[8];
        if constexpr (IS_E2M1) {
            const uint8_t *cp = st.signed_code + s0;
            for (int k = 0; k < 8; ++k) e8[k] = se_last[cp[k]];
        } else {
            const uint16_t *pp = st.signed_pair_index + s0;
            for (int k = 0; k < 8; ++k) e8[k] = se_last[pp[k]];
        }
        const float32x4_t c_lo = vaddq_f32(g_lo, vld1q_f32(e8));
        const float32x4_t c_hi = vaddq_f32(g_hi, vld1q_f32(e8 + 4));
        const uint32x4_t ml = vcltq_f32(c_lo, bc_lo);
        const uint32x4_t mh = vcltq_f32(c_hi, bc_hi);
        bc_lo = vminq_f32(c_lo, bc_lo);
        bc_hi = vminq_f32(c_hi, bc_hi);
        bs_lo = vbslq_u32(ml, cur_idx_lo, bs_lo);
        bs_hi = vbslq_u32(mh, cur_idx_hi, bs_hi);
        cur_idx_lo = vaddq_u32(cur_idx_lo, step8);
        cur_idx_hi = vaddq_u32(cur_idx_hi, step8);
    }
    alignas(16) float fin_c[8];
    alignas(16) uint32_t fin_s[8];
    vst1q_f32(fin_c, bc_lo);
    vst1q_f32(fin_c + 4, bc_hi);
    vst1q_u32(fin_s, bs_lo);
    vst1q_u32(fin_s + 4, bs_hi);
    for (int k = 0; k < 8; ++k) {
        if (fin_c[k] < best_c || (fin_c[k] == best_c && fin_s[k] < best_s)) {
            best_c = fin_c[k];
            best_s = fin_s[k];
        }
    }
#else
    for (uint32_t s = 0; s < 65536u; ++s) {
        const float c = cur_gmin[s >> f_last] +
            (IS_E2M1 ? se_last[st.signed_code[s]] : se_last[st.signed_pair_index[s]]);
        if (c < best_c) { best_c = c; best_s = s; }
    }
#endif
    for (uint32_t j = lookahead; j-- > 0;) {
        const uint32_t g = best_s >> fresh[j];
        const uint32_t top = ws.bp[(size_t)j * bp_stride + g];
        best_s = g | (top << (16u - fresh[j]));
    }
    return best_s;
}

template <uint32_t N_PAIRS>
static uint32_t viterbi_exact_pass(const StateTable &st,
                                   const float *y, const float *w_imp,
                                   uint32_t nc, uint32_t fb, float fine_delta,
                                   int32_t start_state, bool record_bp,
                                   bool save_open_cost,
                                   WorkerScratch &ws) {
    if (st.is_e2m1) {
        return viterbi_exact_pass_spec<N_PAIRS, true>(st, y, w_imp, nc, fb, fine_delta,
                                                      start_state, record_bp, save_open_cost, ws);
    }
    return viterbi_exact_pass_spec<N_PAIRS, false>(st, y, w_imp, nc, fb, fine_delta,
                                                   start_state, record_bp, save_open_cost, ws);
}

template <uint32_t N_PAIRS>
static double pack_and_recon_tile_impl(const StateTable &st, const uint16_t states[N_PAIRS],
                                       const float *y, const float *w_imp,
                                       uint32_t nc, uint32_t fb, float fine_delta,
                                       uint8_t *out_tile_bytes, float *recon_out,
                                       double *delta_num_out, double *delta_den_out) {
    constexpr uint32_t N_GROUPS = (N_PAIRS == 64u) ? 8u : 16u;
    const uint32_t coarse_bytes = (N_PAIRS == 64u) ? nc : (2u * nc);
    if (out_tile_bytes) {
        if constexpr (N_PAIRS == 64u) pack_coarse_stream_row128(states, nc, out_tile_bytes);
        else pack_coarse_stream(states, nc, out_tile_bytes);
    }
    const int Lf = 1 << fb;
    const float fhalf = fb ? (float)(Lf - 1) * 0.5f : 0.0f;
    const float max_f = (float)(Lf - 1);
    const float inv_d = (fb && fine_delta > 0.0f) ? (1.0f / fine_delta) : 0.0f;
    const int half_step = (st.use_i8_lut && fb) ? (int)std::lrintf(fine_delta * 32.0f) : 0;

    double se = 0.0, dnum = 0.0, dden = 0.0;
    uint8_t *fine_base = out_tile_bytes ? (out_tile_bytes + coarse_bytes) : nullptr;
    for (uint32_t r = 0; r < N_GROUPS; r++) {
        uint8_t urow[16];
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t j = r * 8u + i;
            uint16_t s = states[j];
            uint16_t pair_index = st.signed_pair_index[s];
            uint32_t m = pair_index >> 2;
            int qc[2] = {
                (pair_index & 2u) ? -st.lut_a_i8[m] : st.lut_a_i8[m],
                (pair_index & 1u) ? -st.lut_b_i8[m] : st.lut_b_i8[m]
            };
            float cpair[2] = { st.v0[s], st.v1[s] };
            for (uint32_t p = 0; p < 2u; p++) {
                uint32_t idx = r * 16u + 2u * i + p;
                uint8_t u_code = 0u;
                float rec = quant_fine_one(cpair[p], y[idx], fb, fine_delta, inv_d, fhalf, max_f,
                                           st.use_i8_lut, qc[p], half_step, &u_code);
                urow[2u * i + p] = u_code;
                if (fb) {
                    float t = (float)u_code - fhalf;
                    dnum += (double)w_imp[idx] * (double)t * (double)(y[idx] - cpair[p]);
                    dden += (double)w_imp[idx] * (double)t * (double)t;
                }
                if (recon_out) recon_out[idx] = rec;
                double d = (double)rec - (double)y[idx];
                se += (double)w_imp[idx] * d * d;
            }
        }
        if (fine_base && fb) ftq_internal::ftq_pack_fine_group16<N_GROUPS>(urow, r, fb, fine_base);
    }
    if (delta_num_out) *delta_num_out += dnum;
    if (delta_den_out) *delta_den_out += dden;
    return se;
}

template <uint32_t N_PAIRS>
static void decode_unit_tile_recon_impl(const StateTable &st, const uint8_t *tile_bytes,
                                        uint32_t nc, uint32_t fb, float fine_delta,
                                        float *recon_out) {
    constexpr uint32_t N_GROUPS = (N_PAIRS == 64u) ? 8u : 16u;
    const uint32_t coarse_bytes = (N_PAIRS == 64u) ? nc : (2u * nc);
    uint32_t cw[32] = {};
    if constexpr (N_PAIRS != 64u) {
        const uint32_t nwords = nc >> 1;
        for (uint32_t w = 0u; w < nwords; ++w) cw[w] = ftq_internal::load_le32(tile_bytes + 4u * w);
    }
    const uint8_t *fine_base = tile_bytes + coarse_bytes;
    const float fhalf = fb ? (float)((1u << fb) - 1u) * 0.5f : 0.0f;
    for (uint32_t grp = 0u; grp < N_GROUPS; ++grp) {
        uint8_t urow[16] = {};
        if (fb) ftq_internal::ftq_unpack_fine_group16<N_GROUPS>(fine_base, grp, fb, urow);
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t j = grp * 8u + i;
            uint16_t s = 0u;
            if constexpr (N_PAIRS == 64u) {
                s = ftq_internal::ftq_extract_state_row128(tile_bytes, ftq_internal::ftq_pair_end_bit(j, nc), nc);
            } else {
                s = ftq_internal::ftq_extract_state_tb(cw, ftq_internal::ftq_pair_end_bit(j, nc), nc);
            }
            float v0 = st.v0[s];
            float v1 = st.v1[s];
            if (fb) {
                v0 += fine_delta * ((float)urow[2u * i + 0u] - fhalf);
                v1 += fine_delta * ((float)urow[2u * i + 1u] - fhalf);
            }
            recon_out[grp * 16u + 2u * i + 0u] = v0;
            recon_out[grp * 16u + 2u * i + 1u] = v1;
        }
    }
}

// The original traceback has already been consumed when the search starts.
// Each pair emits at least two bits, so at most 16384 predecessor groups
// need an argmin. This leaves room for all integer costs in the old bp area.
struct ClosureScratch {
    static constexpr uint32_t S = 65536, G = S / 4, K = 4 * FTQ_LUT_MAX_ENTRIES;
    int64_t error[128][K], potential[S], a[S], b[S];
    uint8_t arg[128][G];
};
static_assert(sizeof(ClosureScratch) <= 128u * 65536u, "closure exceeds traceback storage");

struct ClosureTarget {
    uint32_t budget, stride, cols;
    const float *src, *scales, *col_imp;
};

template <uint32_t N>
static void adaptive_closure(const StateTable &st, const float *y, const float *weight,
                             uint32_t nc, uint32_t fb, float delta, WorkerScratch &ws,
                             const ClosureTarget &target, uint16_t *states) {
    using Cost = int64_t;
    constexpr Cost unit = Cost(1) << 40, inf = Cost(1) << 60;
    constexpr uint32_t S = ClosureScratch::S;
    constexpr uint32_t width = N == 64 ? 128 : 16;
    auto &work = *::new (static_cast<void *>(ws.bp)) ClosureScratch;
    Cost *p = work.potential, *cost = work.a, *next = work.b;
    const float max_f = float((1u << fb) - 1u);
    const float inv = fb && delta > 0 ? 1.f / delta : 0.f;
    const int half_step = st.use_i8_lut && fb ? (int)std::lrintf(delta * 32.f) : 0;
    uint32_t bits[N], prev = 0;
    Cost upper = 0;
    for (uint32_t j = 0; j < N; ++j) {
        const uint32_t end = ftq_internal::ftq_pair_end_bit(j, nc);
        bits[j] = end - prev;
        prev = end;
        auto error = [&](float c, int q, uint32_t i) {
            const float rec = quant_fine_one(c, y[i], fb, delta, inv, max_f * .5f, max_f,
                                             st.use_i8_lut, q, half_step, nullptr);
            const double diff = double(rec) - y[i];
            return weight[i] * diff * diff;
        };
        for (uint32_t m = 0; m < st.lut_entries; ++m) {
            const float a = st.lut_a[m], b = st.lut_b[m];
            const int qa = st.lut_a_i8[m], qb = st.lut_b_i8[m];
            const double ea[] = {error(a, qa, 2*j), error(-a, -qa, 2*j)};
            const double eb[] = {error(b, qb, 2*j+1), error(-b, -qb, 2*j+1)};
            for (unsigned sign = 0; sign < 4; ++sign) {
                const double v = ea[sign >> 1] + eb[sign & 1];
                // Keep the baseline for extreme inputs. Even 128 steps then sum
                // to less than 2^59, leaving headroom for potentials and inf.
                if (!(v >= 0 && v < 4096)) return;
                work.error[j][4*m+sign] = Cost(v * unit);
            }
        }
        upper += work.error[j][st.signed_pair_index[states[j]]];
    }
    if (!upper) return;
    std::fill_n(cost, S, Cost(0));
    for (uint32_t j = N; j-- > 0;) {
        const uint32_t H = 1u << bits[j], G = S / H;
        for (uint32_t g = 0; g < G; ++g) {
            Cost best = inf;
            for (uint32_t k = g*H; k < (g+1)*H; ++k)
                best = std::min(best, cost[k] + work.error[j][st.signed_pair_index[k]]);
            for (uint32_t h = 0; h < H; ++h) next[g+h*G] = best;
        }
        std::swap(cost, next);
    }
    uint32_t seed = 0;
    Cost seed_cost = inf;
    for (uint32_t s = 0; s < S; ++s) {
        const float open = ws.open_cost[s];
        if (!(open >= 0 && open < 524288)) return;
        const Cost forward = Cost(double(open) * unit);
        if (forward + cost[s] < seed_cost) {
            seed = s;
            seed_cost = forward + cost[s];
        }
        p[s] = (forward - cost[s]) / 2;
    }

    // Compare the actual scaled reconstructions. Row scales can differ inside
    // a 16x16 tile. Exclude unrotated padding from the acceptance criterion.
    auto loss = [&](const uint16_t *path) {
        float rec[2*N];
        pack_and_recon_tile_impl<N>(st, path, y, weight, nc, fb, delta, nullptr, rec, nullptr, nullptr);
        double sum = 0;
        for (uint32_t i = 0; i < 2*N; ++i) {
            const uint32_t r = i / width, c = i % width;
            if (c >= target.cols || !weight[i]) continue;
            const float decoded = target.scales[r] * rec[i];
            const double diff = double(decoded) - target.src[(size_t)r * target.stride + c];
            const double cw = target.col_imp ? double(target.col_imp[c]) : 1.0;
            sum += cw * diff * diff;
        }
        return sum;
    };
    double best_loss = loss(states);
    const uint32_t original = states[N-1];
    // A node permits endpoints with (state & mask) == value. Minimizing
    // p(start) + path_cost - p(end) over independent endpoints lower-bounds
    // every closed path in the node, since its potentials cancel.
    struct Node { Cost bound; uint32_t mask, value; };
    Node pending[34] = {};
    uint32_t count = 1;
    bool retry = false;
    for (uint32_t pass = 1; pass < target.budget && count; ++pass) {
        Node node{};
        if (retry) {
            node = {0, S-1, seed};
            retry = false;
        } else {
            uint32_t pick = 0;
            for (uint32_t i = 1; i < count; ++i) {
                const auto &a = pending[i], &b = pending[pick];
                if (a.bound < b.bound || (a.bound == b.bound &&
                    (a.mask < b.mask || (a.mask == b.mask && a.value < b.value)))) pick = i;
            }
            node = pending[pick];
            pending[pick] = pending[--count];
            if (node.bound >= upper) break;
        }
        for (uint32_t s = 0; s < S; ++s)
            cost[s] = (s & node.mask) == node.value ? p[s] : inf;
        for (uint32_t j = 0; j < N; ++j) {
            const uint32_t H = 1u << bits[j], G = S / H;
            for (uint32_t g = 0; g < G; ++g) {
                Cost best = cost[g];
                uint8_t arg = 0;
                for (uint32_t h = 1; h < H; ++h) {
                    const Cost v = cost[g+h*G];
                    if (v < best) { best = v; arg = (uint8_t)h; }
                }
                work.arg[j][g] = arg;
                for (uint32_t k = g*H; k < (g+1)*H; ++k)
                    next[k] = best + work.error[j][st.signed_pair_index[k]];
            }
            std::swap(cost, next);
        }
        uint32_t end = 0;
        Cost lb = inf;
        for (uint32_t s = 0; s < S; ++s) {
            if ((s & node.mask) == node.value && cost[s] - p[s] < lb) {
                lb = cost[s] - p[s];
                end = s;
            }
        }
        if (lb >= upper) continue;
        uint16_t path[N];
        uint32_t cur = end;
        for (uint32_t j = N; j-- > 0;) {
            path[j] = (uint16_t)cur;
            const uint32_t g = cur >> bits[j];
            cur = g | (uint32_t(work.arg[j][g]) << (16u - bits[j]));
        }
        if (cur == end) {
            upper = lb;
            const double candidate = loss(path);
            if (candidate < best_loss) {
                best_loss = candidate;
                std::copy_n(path, N, states);
            }
        } else {
            // Split on a differing bit. The children partition this subset.
            // At most one net new pending node per pass, with a cap of 32.
            const uint32_t diff = cur ^ end, bit = diff & (0u - diff);
            pending[count++] = {lb, node.mask | bit, node.value};
            pending[count++] = {lb, node.mask | bit, node.value | bit};
            retry = !node.mask && seed != original;
        }
    }
}

template <uint32_t N_PAIRS>
static double viterbi_exact_tile_impl(const StateTable &st,
                                      const float *y, const float *w_imp,
                                      uint32_t nc, uint32_t fb, float fine_delta,
                                      WorkerScratch &ws,
                                      uint8_t *out_tile_bytes, float *recon_out,
                                      double *delta_num_out, double *delta_den_out,
                                      const ClosureTarget *target = nullptr) {
    uint32_t ring_s = viterbi_exact_pass<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, -1, false,
                                                  target != nullptr, ws);
    viterbi_exact_pass<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, (int32_t)ring_s, true,
                                false, ws);

    uint16_t states[N_PAIRS];
    uint32_t cur = ring_s;
    const size_t bp_stride = (nc >= 24u) ? 8192u : 16384u;
    for (int j = (int)N_PAIRS - 1; j >= 0; j--) {
        states[j] = (uint16_t)cur;
        uint32_t end_b = ftq_internal::ftq_pair_end_bit((uint32_t)j, nc);
        uint32_t prev_b = j ? ftq_internal::ftq_pair_end_bit((uint32_t)(j - 1), nc) : 0u;
        uint32_t f = end_b - prev_b;
        uint32_t g = cur >> f;
        uint32_t top = ws.bp[(size_t)j * bp_stride + g];
        cur = g | (top << (16u - f));
    }
    if (target) adaptive_closure<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, ws, *target, states);
    return pack_and_recon_tile_impl<N_PAIRS>(st, states, y, w_imp, nc, fb, fine_delta,
                                             out_tile_bytes, recon_out, delta_num_out, delta_den_out);
}

template <uint32_t N_PAIRS>
static uint16_t viterbi_beam_pass(const StateTable &st,
                                  const float *y, const float *w_imp,
                                  uint32_t nc, uint32_t fb, float fine_delta,
                                  uint32_t beam, uint16_t ring_s, bool force_close,
                                  WorkerScratch &ws, uint16_t *states_out) {
    const int Lf = 1 << fb;
    const float fhalf = fb ? (float)(Lf - 1) * 0.5f : 0.0f;
    const float max_f = (float)(Lf - 1);
    const float inv_d = (fb && fine_delta > 0.0f) ? (1.0f / fine_delta) : 0.0f;
    const int half_step = (st.use_i8_lut && fb) ? (int)std::lrintf(fine_delta * 32.0f) : 0;
    const uint32_t total_bits = (N_PAIRS == 64u) ? (8u * nc) : (16u * nc);
    const bool is_e2m1 = st.is_e2m1;

    uint16_t *cur_st = ws.cur_st;
    uint16_t *nxt_st = ws.nxt_st;
    float    *cur_co = ws.cur_co;
    float    *nxt_co = ws.nxt_co;
    uint32_t *hist   = ws.hist;
    uint64_t *cands  = ws.cands;
    uint16_t *best_b = ws.beam_best_b;

    alignas(64) float pair_cost[256];
    alignas(64) float step_err[4u * FTQ_LUT_MAX_ENTRIES];
    uint16_t uniq_g[2048];

    uint32_t nb = 1u;
    cur_st[0] = ring_s;
    cur_co[0] = 0.0f;

    uint32_t prev_end = 0;
    constexpr uint32_t lookahead = 16u;
    static_assert(lookahead < N_PAIRS);
    const uint32_t steps = N_PAIRS + (force_close ? 0u : lookahead);
    // Only the prefix history is needed to recover the winning seam.
    // Save the beam at the seam in the next unused history row.
    uint32_t *seam = hist + (size_t)lookahead * beam;
    for (uint32_t step = 0; step < steps; ++step) {
        const uint32_t j = step % N_PAIRS;
        if (step == N_PAIRS) {
            std::copy_n(cur_st, nb, seam);
            prev_end = 0;
        }
        uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
        uint32_t f = end_b - prev_end;
        uint32_t start_b = prev_end;
        prev_end = end_b;

        uint32_t fmask = 0u, fval = 0u;
        if (force_close && end_b > total_bits - 16u) {
            for (uint32_t bit = 0; bit < f; bit++) {
                uint32_t bpos = start_b + bit;
                if (bpos >= total_bits - 16u) {
                    uint32_t ridx = total_bits - 1u - bpos;
                    uint32_t shift_in_f = f - 1u - bit;
                    fmask |= 1u << shift_in_f;
                    fval  |= ((uint32_t)(ring_s >> ridx) & 1u) << shift_in_f;
                }
            }
        }
        uint32_t free_m = ((1u << f) - 1u) & ~fmask;

        const float y0 = y[2u * j], y1 = y[2u * j + 1u];
        const float w0 = w_imp[2u * j], w1 = w_imp[2u * j + 1u];
        if (is_e2m1) {
            compute_pair_cost_e2m1(y0, y1, w0, w1, fb, fine_delta, inv_d, fhalf, max_f, half_step, pair_cost);
        } else {
            compute_step_err_general(st, y0, y1, w0, w1, fb, fine_delta, inv_d, fhalf, max_f, half_step, step_err);
        }

        auto clz32_nz = [](uint32_t v) -> uint32_t {
#if defined(__GNUC__) || defined(__clang__)
            return (uint32_t)__builtin_clz(v);
#else
            uint32_t n = 0u;
            if ((v & 0xFFFF0000u) == 0u) { n += 16u; v <<= 16; }
            if ((v & 0xFF000000u) == 0u) { n += 8u;  v <<= 8;  }
            if ((v & 0xF0000000u) == 0u) { n += 4u;  v <<= 4;  }
            if ((v & 0xC0000000u) == 0u) { n += 2u;  v <<= 2;  }
            if ((v & 0x80000000u) == 0u) { n += 1u; }
            return n;
#endif
        };

        size_t ncands = 0u;
        uint32_t min_hi = 0xFFFFFFFFu, max_hi = 0u;
        float ub_cost = std::numeric_limits<float>::infinity();
        const size_t prune_step = (size_t)((beam > 1u) ? beam : 1u);
        size_t next_prune = (size_t)beam + prune_step;

        auto push_cand = [&](float c, uint32_t meta) {
            if (c > ub_cost) return;
            const uint64_t kv = make_beam_key(c, meta);
            const uint32_t hi = (uint32_t)(kv >> 32);
            if (hi < min_hi) min_hi = hi;
            if (hi > max_hi) max_hi = hi;
            cands[ncands++] = kv;
        };

        auto maybe_tighten_ub = [&]() {
            if (ncands < next_prune) return;
            if (max_hi <= min_hi) {
                next_prune = ncands + prune_step;
                return;
            }
            const uint32_t sp = max_hi - min_hi;
            const uint32_t s8 = sp >> 8;
            const uint32_t sh = s8 ? (32u - clz32_nz(s8)) : 0u;
            const uint32_t nbk = (sp >> sh) + 1u;
            uint32_t hb[256] = {};
            for (size_t i = 0; i < ncands; ++i) {
                hb[((uint32_t)(cands[i] >> 32) - min_hi) >> sh]++;
            }
            uint32_t acc = 0u, cb = 0u;
            while (cb + 1u < nbk && acc + hb[cb] < beam) {
                acc += hb[cb];
                ++cb;
            }
            const uint64_t new_ub_hi64 = (uint64_t)min_hi + (((uint64_t)(cb + 1u) << sh) - 1ull);
            if (new_ub_hi64 < (uint64_t)max_hi) {
                const uint32_t new_ub_hi = (uint32_t)new_ub_hi64;
                const float cand_ub = beam_key_cost(uint64_t(new_ub_hi) << 32);
                if (cand_ub < ub_cost) ub_cost = cand_ub;
                size_t dst = 0u;
                uint32_t new_max = min_hi;
                for (size_t i = 0; i < ncands; ++i) {
                    const uint64_t kv = cands[i];
                    const uint32_t hi = (uint32_t)(kv >> 32);
                    if (hi <= new_ub_hi) {
                        cands[dst++] = kv;
                        if (hi > new_max) new_max = hi;
                    }
                }
                ncands = dst;
                max_hi = new_max;
            }
            next_prune = ncands + prune_step;
        };

        const uint32_t full_m = (1u << f) - 1u;
        const bool open_step = (free_m == full_m);
        const uint32_t H_step = 1u << f;

        if (best_b && nb > 1u && nb <= 2048u) {
            const uint32_t g_mask = (1u << (16u - f)) - 1u;
            uint32_t n_uniq = 0u;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t g = (uint32_t)cur_st[b] & g_mask;
                const uint16_t prev = best_b[g];
                if (prev == 0xFFFFu) {
                    best_b[g] = (uint16_t)b;
                    uniq_g[n_uniq++] = (uint16_t)g;
                } else if (cur_co[b] < cur_co[prev]) {
                    best_b[g] = (uint16_t)b;
                }
            }
            if (is_e2m1) {
                const uint8_t *sc256 = st.signed_code;
                for (uint32_t ui = 0; ui < n_uniq; ++ui) {
                    const uint32_t g = uniq_g[ui];
                    const uint32_t b = best_b[g];
                    best_b[g] = 0xFFFFu;
                    const float bc = cur_co[b];
                    if (bc > ub_cost) continue;
                    const uint32_t base = g << f;
                    const uint32_t b_sh = b << 8;
                    if (open_step) {
                        const uint8_t *scp = sc256 + base;
                        for (uint32_t h = 0u; h < H_step; ++h) {
                            push_cand(bc + pair_cost[scp[h]], b_sh | h);
                        }
                    } else {
                        uint32_t sub = 0u;
                        do {
                            const uint32_t h = fval | sub;
                            push_cand(bc + pair_cost[sc256[base | h]], b_sh | h);
                            sub = (sub - free_m) & free_m;
                        } while (sub != 0u);
                    }
                    maybe_tighten_ub();
                }
            } else {
                const uint16_t *spidx = st.signed_pair_index;
                for (uint32_t ui = 0; ui < n_uniq; ++ui) {
                    const uint32_t g = uniq_g[ui];
                    const uint32_t b = best_b[g];
                    best_b[g] = 0xFFFFu;
                    const float bc = cur_co[b];
                    if (bc > ub_cost) continue;
                    const uint32_t base = g << f;
                    const uint32_t b_sh = b << 8;
                    if (open_step) {
                        const uint16_t *spp = spidx + base;
                        for (uint32_t h = 0u; h < H_step; ++h) {
                            push_cand(bc + step_err[spp[h]], b_sh | h);
                        }
                    } else {
                        uint32_t sub = 0u;
                        do {
                            const uint32_t h = fval | sub;
                            push_cand(bc + step_err[spidx[base | h]], b_sh | h);
                            sub = (sub - free_m) & free_m;
                        } while (sub != 0u);
                    }
                    maybe_tighten_ub();
                }
            }
        } else {
            for (uint32_t b = 0; b < nb; b++) {
                float bc = cur_co[b];
                if (bc > ub_cost) continue;
                uint32_t base = ((uint32_t)cur_st[b] << f) & 0xFFFFu;
                uint32_t sub = 0u;
                do {
                    uint32_t h = fval | sub;
                    uint32_t s = base | h;
                    float emit = is_e2m1 ? pair_cost[st.signed_code[s]] : step_err[st.signed_pair_index[s]];
                    push_cand(bc + emit, (b << 8) | h);
                    sub = (sub - free_m) & free_m;
                } while (sub != 0u);
                maybe_tighten_ub();
            }
        }
        uint32_t keep = (uint32_t)(ncands < beam ? ncands : beam);
        uint32_t *hist_row = hist + (size_t)j * beam;
        if (ncands <= keep) {
            for (uint32_t i = 0; i < keep; i++) {
                const uint64_t kv = cands[i];
                const uint32_t meta = (uint32_t)(kv & 0xFFFFFFFFull);
                nxt_st[i] = (uint16_t)(((cur_st[meta >> 8] << f) | (meta & 0xFFu)) & 0xFFFFu);
                nxt_co[i] = beam_key_cost(kv);
                hist_row[i] = meta;
            }
        } else {
            const uint32_t span = max_hi - min_hi;
            if (span == 0u) {
                for (uint32_t i = 0; i < keep; i++) {
                    const uint64_t kv = cands[i];
                    const uint32_t meta = (uint32_t)(kv & 0xFFFFFFFFull);
                    nxt_st[i] = (uint16_t)(((cur_st[meta >> 8] << f) | (meta & 0xFFu)) & 0xFFFFu);
                    nxt_co[i] = beam_key_cost(kv);
                    hist_row[i] = meta;
                }
            } else {
                const uint32_t s11 = span >> 11;
                const uint32_t shift = s11 ? (32u - clz32_nz(s11)) : 0u;
                const uint32_t nbkts = (span >> shift) + 1u;
                uint32_t hist_bkt[2048];
                std::memset(hist_bkt, 0, nbkts * sizeof(uint32_t));
                for (size_t i = 0; i < ncands; ++i) {
                    const uint32_t bkt = ((uint32_t)(cands[i] >> 32) - min_hi) >> shift;
                    hist_bkt[bkt]++;
                }
                uint32_t acc = 0u, cut_b = 0u;
                while (cut_b + 1u < nbkts && acc + hist_bkt[cut_b] <= keep) {
                    acc += hist_bkt[cut_b];
                    ++cut_b;
                }
                uint32_t out_k = 0u;
                size_t n_tie = 0u;
                for (size_t i = 0; i < ncands; ++i) {
                    const uint64_t kv = cands[i];
                    const uint32_t bkt = ((uint32_t)(kv >> 32) - min_hi) >> shift;
                    if (bkt < cut_b) {
                        const uint32_t meta = (uint32_t)(kv & 0xFFFFFFFFull);
                        nxt_st[out_k] = (uint16_t)(((cur_st[meta >> 8] << f) | (meta & 0xFFu)) & 0xFFFFu);
                        nxt_co[out_k] = beam_key_cost(kv);
                        hist_row[out_k] = meta;
                        ++out_k;
                    } else if (bkt == cut_b) {
                        cands[n_tie++] = kv;
                    }
                }
                const uint32_t rem = keep - out_k;
                if (rem > 0u) {
                    if (n_tie > rem && shift > 0u) {
                        std::nth_element(cands, cands + rem, cands + n_tie);
                    }
                    for (uint32_t t = 0u; t < rem; ++t) {
                        const uint64_t kv = cands[t];
                        const uint32_t meta = (uint32_t)(kv & 0xFFFFFFFFull);
                        nxt_st[out_k] = (uint16_t)(((cur_st[meta >> 8] << f) | (meta & 0xFFu)) & 0xFFFFu);
                        nxt_co[out_k] = beam_key_cost(kv);
                        hist_row[out_k] = meta;
                        ++out_k;
                    }
                }
            }
        }
        nb = keep;
        std::swap(cur_st, nxt_st);
        std::swap(cur_co, nxt_co);
    }

    uint32_t bi = 0;
    for (uint32_t i = 1u; i < nb; i++) if (cur_co[i] < cur_co[bi]) bi = i;
    if (!force_close) {
        for (uint32_t j = lookahead; j-- > 0;)
            bi = hist[(size_t)j * beam + bi] >> 8;
        return (uint16_t)seam[bi];
    }
    uint16_t end_st = cur_st[bi];

    if (states_out) {
        uint8_t fresh_bits[N_PAIRS];
        uint32_t cur = bi;
        for (int j = (int)N_PAIRS - 1; j >= 0; j--) {
            uint32_t m = hist[(size_t)j * beam + cur];
            fresh_bits[j] = (uint8_t)(m & 0xFFu);
            cur = m >> 8;
        }
        uint16_t s = ring_s;
        prev_end = 0;
        for (uint32_t j = 0; j < N_PAIRS; j++) {
            uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
            uint32_t f = end_b - prev_end;
            prev_end = end_b;
            s = (uint16_t)(((s << f) | fresh_bits[j]) & 0xFFFFu);
            states_out[j] = s;
        }
    }
    return end_st;
}

template <uint32_t N_PAIRS>
static double viterbi_beam_tile_impl(const StateTable &st,
                                     const float *y, const float *w_imp,
                                     uint32_t nc, uint32_t fb, float fine_delta,
                                     uint32_t beam, WorkerScratch &ws, uint8_t *out_tile_bytes,
                                     float *recon_out, double *delta_num_out, double *delta_den_out) {
    uint16_t ring_s = viterbi_beam_pass<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, beam, 0x5A5Au, false, ws, nullptr);
    uint16_t states[N_PAIRS];
    viterbi_beam_pass<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, beam, ring_s, true, ws, states);
    return pack_and_recon_tile_impl<N_PAIRS>(st, states, y, w_imp, nc, fb, fine_delta,
                                             out_tile_bytes, recon_out, delta_num_out, delta_den_out);
}

/* Reverse-index Cholesky / LDL factorization of damped Hessian H [pc x pc] for left-to-right LDLQ:
 * Factor P H P = L_rev D_rev L_rev^T, where P reverses column order (k <-> pc - 1 - k).
 * Mapping back yields H = U D U^T (U unit upper-triangular):
 *   e^T H e = sum_k D[k] * (e_k + sum_{j < k} U[j, k] * e_j)^2
 * So quantizing left-to-right updates future target col k > j by:
 *   W_work[k] += (W_orig[j] - W_hat[j]) * U[j, k]. */
static bool factor_ldlq(const float *H_in, uint32_t pc, uint32_t tile_cols,
                        float *D_out, float *U_out, uint32_t *tile_col_order_out) {
    size_t n2 = 0;
    if (!ftq_internal::safe_mul_size((size_t)pc, (size_t)pc, &n2)) return false;
    uint32_t num_tile_cols = pc / tile_cols;
    double *L = static_cast<double *>(std::calloc(n2, sizeof(double)));
    double *D = static_cast<double *>(std::calloc(pc, sizeof(double)));
    double *tile_col_trace = static_cast<double *>(std::calloc(num_tile_cols > 0u ? num_tile_cols : 1u, sizeof(double)));
    uint32_t *col_perm = static_cast<uint32_t *>(std::malloc((size_t)pc * sizeof(uint32_t)));
    if (!L || !D || !tile_col_trace || !col_perm) {
        std::free(L); std::free(D); std::free(tile_col_trace); std::free(col_perm);
        return false;
    }

    double diag_mean = 0.0;
    for (uint32_t i = 0; i < pc; i++) diag_mean += (double)H_in[(size_t)i * pc + i];
    diag_mean = (pc > 0u && diag_mean > 0.0) ? (diag_mean / pc) : 1.0;
    const double damp = 1e-2 * diag_mean;

    /* Sort tile columns in descending diagonal trace order before reverse Cholesky */
    for (uint32_t tc = 0; tc < num_tile_cols; tc++) {
        tile_col_order_out[tc] = tc;
        double tr = 0.0;
        for (uint32_t j = 0; j < tile_cols; j++) {
            uint32_t idx = tc * tile_cols + j;
            tr += (double)H_in[(size_t)idx * pc + idx];
        }
        tile_col_trace[tc] = tr;
    }
    std::stable_sort(tile_col_order_out, tile_col_order_out + num_tile_cols, [&](uint32_t a, uint32_t b) {
        return tile_col_trace[a] > tile_col_trace[b];
    });
    for (uint32_t pos = 0; pos < num_tile_cols; pos++) {
        uint32_t tc = tile_col_order_out[pos];
        for (uint32_t j = 0; j < tile_cols; j++) col_perm[pos * tile_cols + j] = tc * tile_cols + j;
    }

    /* Copy reversed damped ordered Hessian P (H_ord + damp*I) P into lower triangle of L */
    for (uint32_t ri = 0; ri < pc; ri++) {
        uint32_t oi = pc - 1u - ri;
        uint32_t ci = col_perm[oi];
        for (uint32_t rj = 0; rj <= ri; rj++) {
            uint32_t oj = pc - 1u - rj;
            uint32_t cj = col_perm[oj];
            double v = 0.5 * ((double)H_in[(size_t)ci * pc + cj] + (double)H_in[(size_t)cj * pc + ci]);
            if (ri == rj) v += damp;
            L[(size_t)ri * pc + rj] = v;
        }
    }

    std::memset(U_out, 0, n2 * sizeof(float));
    for (uint32_t rj = 0; rj < pc; rj++) {
        double sum = L[(size_t)rj * pc + rj];
        for (uint32_t rk = 0; rk < rj; rk++) {
            double ljk = L[(size_t)rj * pc + rk];
            sum -= ljk * ljk * D[rk];
        }
        if (sum <= 1e-12 * diag_mean) sum = 1e-12 * diag_mean;
        D[rj] = sum;
        uint32_t oj = pc - 1u - rj;
        uint32_t cj = col_perm[oj];
        D_out[cj] = (float)sum;
        U_out[(size_t)cj * pc + cj] = 1.0f;
        for (uint32_t ri = rj + 1u; ri < pc; ri++) {
            double s = L[(size_t)ri * pc + rj];
            for (uint32_t rk = 0; rk < rj; rk++) {
                s -= L[(size_t)ri * pc + rk] * L[(size_t)rj * pc + rk] * D[rk];
            }
            double lij = s / sum;
            L[(size_t)ri * pc + rj] = lij;
            /* ri > rj => oi = pc-1-ri < oj = pc-1-rj; U_out[ci, cj] = L_rev[ri, rj] */
            uint32_t oi = pc - 1u - ri;
            uint32_t ci = col_perm[oi];
            U_out[(size_t)ci * pc + cj] = (float)lij;
        }
    }
    std::free(L);
    std::free(D);
    std::free(tile_col_trace);
    std::free(col_perm);
    return true;
}

struct EncodeCtx {
    const ftq_format *fmt;
    const ftq_encode_opts *opts;
    const StateTable *st;
    const float *stored_weights;
    const float *col_imp;
    const float *U_ldlq; /* NULL unless FTQ_WEIGHT_LDLQ */
    const uint32_t *tile_col_order; /* NULL unless FTQ_WEIGHT_LDLQ */
    uint32_t pr, pc, tile_rows, tiles_per_row;
    const uint16_t *tile_row_rates_q3;
    const uint64_t *tile_row_byte_offsets;
    float *row_scales;
    float *tile_row_fine_deltas;
    uint8_t *payload;
    uint8_t *worker_ws_base;
    uint8_t *worker_pl_scratch; /* [n_workers * 2 * max_row_pl_bytes] for incumbent & fixed-point check */
    uint16_t *worker_beam_seen; /* [n_workers * 16384] pre-filled 0xFFFF for beam group dedup */
    size_t max_row_pl_bytes;
    size_t per_worker_bytes;
    uint32_t n_workers;
    uint32_t beam;
    bool keep_initial_scales;
    bool skip_closure;
    bool unrotated_rows;
    bool row_tile;
};

static size_t compute_worker_scratch_bytes(uint32_t quality, uint32_t pc, bool has_ldlq) {
    size_t bytes = 0;
    if (quality == FTQ_QUALITY_EXACT || ftq_internal::closure_budget(quality)) {
        bytes = ftq_internal::exact_worker_bytes(quality);
    } else {
        uint32_t beam = (quality == FTQ_QUALITY_FAST) ? 512u : 2048u;
        bytes = (size_t)beam * (2u * sizeof(uint16_t) + 2u * sizeof(float) +
                                128u * sizeof(uint32_t) + 64u * sizeof(uint64_t)) + 4096u;
    }
    if (has_ldlq) bytes += (size_t)16u * pc * sizeof(float) + 64u;
    return (bytes + 63u) & ~63ull;
}

static WorkerScratch bind_worker_scratch(uint8_t *base, uint32_t quality, uint32_t beam,
                                         uint32_t pc, bool has_ldlq) {
    (void)pc;
    WorkerScratch ws{};
    uint8_t *p = base;
    auto align64 = [&]() {
        uintptr_t u = (uintptr_t)p;
        u = (u + 63u) & ~(uintptr_t)63u;
        p = reinterpret_cast<uint8_t *>(u);
    };
    if (quality == FTQ_QUALITY_EXACT || ftq_internal::closure_budget(quality)) {
        if (ftq_internal::closure_budget(quality)) {
            align64(); ws.open_cost = reinterpret_cast<float *>(p); p += 65536u * sizeof(float);
        }
        align64(); ws.cost  = reinterpret_cast<float *>(p); p += 65536u * sizeof(float);
        align64(); ws.ncost = reinterpret_cast<float *>(p); p += 65536u * sizeof(float);
        align64(); ws.gmin  = reinterpret_cast<float *>(p); p += 65536u * sizeof(float);
        align64(); ws.garg  = p;                            p += 65536u;
        align64(); ws.bp    = p;                            p += (size_t)128u * 65536u;
    } else {
        align64(); ws.cur_st = reinterpret_cast<uint16_t *>(p); p += (size_t)beam * sizeof(uint16_t);
        align64(); ws.nxt_st = reinterpret_cast<uint16_t *>(p); p += (size_t)beam * sizeof(uint16_t);
        align64(); ws.cur_co = reinterpret_cast<float *>(p);    p += (size_t)beam * sizeof(float);
        align64(); ws.nxt_co = reinterpret_cast<float *>(p);    p += (size_t)beam * sizeof(float);
        align64(); ws.hist   = reinterpret_cast<uint32_t *>(p); p += (size_t)128u * beam * sizeof(uint32_t);
        align64(); ws.cands  = reinterpret_cast<uint64_t *>(p); p += (size_t)64u * beam * sizeof(uint64_t);
    }
    if (has_ldlq) {
        align64(); ws.w_work = reinterpret_cast<float *>(p);
    }
    return ws;
}

/* For nc >= 24 (>= 1.5 bpw), f >= 3 on every step so G_cur <= 8192 and state-reduced
 * 65,536-state NEON exact Viterbi needs only 128 KiB + 1024 KiB = 1.125 MiB, fitting
 * cleanly inside FTQ_QUALITY_BALANCED's 2.02 MiB beam buffer while solving the exact DP. */
static WorkerScratch promote_balanced_to_exact_nc24(const WorkerScratch &ws, uint32_t beam, uint32_t nc) {
    if (ws.cost || beam < 2048u || nc < 24u || !ws.cur_st) return ws;
    WorkerScratch ews{};
    uintptr_t u = (reinterpret_cast<uintptr_t>(ws.cur_st) + 63u) & ~uintptr_t(63u);
    uint8_t *p = reinterpret_cast<uint8_t *>(u);
    ews.cost  = reinterpret_cast<float *>(p); p += 16384u * sizeof(float);
    ews.ncost = reinterpret_cast<float *>(p); p += 16384u * sizeof(float);
    ews.bp    = p;                            /* 128 * 8192 = 1,048,576 B */
    ews.w_work = ws.w_work;
    return ews;
}

static WorkerScratch make_probe_beam_scratch(const WorkerScratch &ws, uint32_t probe_beam) {
    if (ws.cost) return ws;
    (void)probe_beam;
    return ws;
}

static inline float effective_default_fine_delta(const ftq_rate_spec &rs, const StateTable &st) {
    if (rs.fine_bits == 0u) return 0.0f;
    const float scaled = (st.rms > 0.0f) ? (rs.default_delta * st.rms) : rs.default_delta;
    return st.use_i8_lut ? snap_int8_fine_delta_for(scaled, rs.fine_bits, st.coarse_i8_gcd) : scaled;
}

static inline float quantize_row_scale_for_fmt(float sc, uint8_t scale_kind) {
    if (!(sc > 0.0f) || !std::isfinite(sc)) return 0.0f;
    if (scale_kind == FTQ_SCALE_FP16) {
        if (sc > 65504.0f) sc = 65504.0f;
        return ftq_internal::fp16_to_fp32(ftq_internal::fp32_to_fp16(sc));
    }
    return sc;
}

static inline float snap_fp16_neighbor_scale(float cur_sc, double row_num, double row_den) {
    if (!(row_den > 1e-18) || !(row_num > 0.0)) return cur_sc;
    const double a_star = row_num / row_den;
    if (!std::isfinite(a_star) || !(a_star > 0.0)) return cur_sc;
    const float f_clamped = (a_star > 65504.0) ? 65504.0f : (float)a_star;
    const uint16_t h_mid = (uint16_t)(ftq_internal::fp32_to_fp16(f_clamped) & 0x7FFFu);
    const uint16_t cands[3] = {
        (h_mid > 0u) ? (uint16_t)(h_mid - 1u) : (uint16_t)0u,
        h_mid,
        (h_mid < 0x7BFFu) ? (uint16_t)(h_mid + 1u) : (uint16_t)0x7BFFu
    };
    float best_a = cur_sc;
    double best_d2 = ((double)cur_sc - a_star) * ((double)cur_sc - a_star);
    for (int k = 0; k < 3; ++k) {
        if (cands[k] == 0u) continue;
        const float a = ftq_internal::fp16_to_fp32(cands[k]);
        const double d = (double)a - a_star;
        const double d2 = d * d;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_a = a;
        }
    }
    return best_a;
}

static float search_discrete_dyadic_fine_delta(
    const ftq_format &fmt, const StateTable &st, const float *stored_weights,
    const float *col_imp, uint32_t pc, uint32_t tile_rows, uint32_t tiles_per_row,
    const ftq_rate_spec &rs, float def_delta, bool unrotated_rows,
    WorkerScratch &ws, uint32_t probe_beam)
{
    const uint32_t total_tiles = tile_rows * tiles_per_row;
    if (total_tiles == 0u || rs.fine_bits == 0u) return def_delta;

    const int hs_def = std::max(1, std::min(63, (int)std::lrintf(def_delta * 32.0f)));
    int cand_hs[18];
    int n_cands = 0;
    auto push_hs = [&](int hs) {
        if (hs < 1) hs = 1;
        if (hs > 63) hs = 63;
        if (!half_step_is_non_aliasing(hs, rs.fine_bits, st.coarse_i8_gcd)) return;
        for (int i = 0; i < n_cands; ++i) if (cand_hs[i] == hs) return;
        cand_hs[n_cands++] = hs;
    };
    push_hs(hs_def);
    if (rs.fine_bits == 1u) {
        const int offs[] = {-4, -2, -1, 1, 2, 4, 6, 10};
        for (int o : offs) push_hs(hs_def + o);
        const int fixed_hs[] = {12, 14, 16, 18, 20, 22, 24, 28}; /* h = 2*hs in {24..56} */
        for (int fh : fixed_hs) push_hs(fh);
    } else {
        const int offs[] = {-2, -1, 1, 2};
        for (int o : offs) push_hs(hs_def + o);
    }
    if (n_cands <= 1) return def_delta;

    constexpr uint32_t kMaxSamples = 24u;
    const uint32_t n_samp = (total_tiles < kMaxSamples) ? total_tiles : kMaxSamples;
    WorkerScratch pws = promote_balanced_to_exact_nc24(ws, probe_beam, rs.nc);
    const uint32_t eff_probe_beam = (probe_beam > 512u) ? 512u : probe_beam;
    uint32_t samp_tr[kMaxSamples];
    uint32_t samp_tc[kMaxSamples];
    float samp_base_sc[kMaxSamples][16];

    for (uint32_t s = 0; s < n_samp; ++s) {
        const uint32_t tidx = (uint32_t)(((uint64_t)s * total_tiles) / n_samp);
        const uint32_t tr = tidx / tiles_per_row;
        const uint32_t tc = tidx % tiles_per_row;
        samp_tr[s] = tr;
        samp_tc[s] = tc;
        const uint32_t row0 = tr * FTQ_TILE_DIM;
        for (uint32_t r = 0; r < 16u; ++r) {
            if (unrotated_rows && (row0 + r >= fmt.rows)) {
                samp_base_sc[s][r] = 0.0f;
                continue;
            }
            const float *wr = stored_weights + (size_t)(row0 + r) * pc;
            double s2 = 0.0, wsum = 0.0;
            for (uint32_t col = 0; col < pc; ++col) {
                const float w = col_imp ? col_imp[col] : 1.0f;
                if (w == 0.0f) continue;
                s2 += (double)w * (double)wr[col] * (double)wr[col];
                wsum += (double)w;
            }
            const float rms = (wsum > 0.0) ? (float)std::sqrt(s2 / wsum) : 0.0f;
            const float sc = (st.rms > 0.0f) ? (rms / st.rms) : rms;
            samp_base_sc[s][r] = quantize_row_scale_for_fmt(sc, fmt.scale_kind);
        }
    }

    int best_hs = hs_def;
    double best_sse = std::numeric_limits<double>::infinity();
    float y[256], wimp[256], recon[256];

    for (int ci = 0; ci < n_cands; ++ci) {
        const float cand_delta = (float)(2 * cand_hs[ci]) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
        double tot_sse = 0.0;
        for (uint32_t s = 0; s < n_samp; ++s) {
            const uint32_t tr = samp_tr[s];
            const uint32_t tc = samp_tc[s];
            const uint32_t row0 = tr * FTQ_TILE_DIM;
            float sc[16];
            std::memcpy(sc, samp_base_sc[s], sizeof(sc));

            for (int pass = 0; pass < 2; ++pass) {
                float a_max = 0.0f;
                for (uint32_t r = 0; r < 16u; ++r) {
                    if (!(unrotated_rows && (row0 + r >= fmt.rows)) && sc[r] > a_max) a_max = sc[r];
                }
                for (uint32_t r = 0; r < 16u; ++r) {
                    const bool row_pad = unrotated_rows && (row0 + r >= fmt.rows);
                    const float inv_sc = (!row_pad && sc[r] > 0.0f) ? (1.0f / sc[r]) : 0.0f;
                    const double ratio = (!row_pad && a_max > 0.0f) ? ((double)sc[r] / (double)a_max) : 0.0;
                    const float rw = row_pad ? 0.0f
                                   : ((a_max > 0.0f) ? std::max((float)(ratio * ratio), (sc[r] > 0.0f ? 1e-12f : 0.0f)) : 1.0f);
                    const float *src_r = stored_weights + (size_t)(row0 + r) * pc;
                    for (uint32_t col = 0; col < 16u; ++col) {
                        const uint32_t gc = tc * 16u + col;
                        y[r * 16u + col] = row_pad ? 0.0f : (src_r[gc] * inv_sc);
                        wimp[r * 16u + col] = row_pad ? 0.0f : ((col_imp ? col_imp[gc] : 1.0f) * rw);
                    }
                }
                if (pws.cost) {
                    viterbi_exact_tile_impl<128u>(st, y, wimp, rs.nc, rs.fine_bits, cand_delta,
                                                  pws, nullptr, recon, nullptr, nullptr, nullptr);
                } else {
                    viterbi_beam_tile_impl<128u>(st, y, wimp, rs.nc, rs.fine_bits, cand_delta,
                                                 eff_probe_beam, pws, nullptr, recon, nullptr, nullptr);
                }
                for (uint32_t r = 0; r < 16u; ++r) {
                    if (unrotated_rows && (row0 + r >= fmt.rows)) continue;
                    const float *src_r = stored_weights + (size_t)(row0 + r) * pc;
                    double rn = 0.0, rd = 0.0;
                    for (uint32_t col = 0; col < 16u; ++col) {
                        const uint32_t gc = tc * 16u + col;
                        const double wi = col_imp ? (double)col_imp[gc] : 1.0;
                        if (wi == 0.0) continue;
                        const double q = (double)recon[r * 16u + col];
                        rn += wi * q * (double)src_r[gc];
                        rd += wi * q * q;
                    }
                    if (rd > 1e-18 && rn > 0.0) {
                        sc[r] = quantize_row_scale_for_fmt((float)(rn / rd), fmt.scale_kind);
                    }
                    if (pass == 1) {
                        for (uint32_t col = 0; col < 16u; ++col) {
                            const uint32_t gc = tc * 16u + col;
                            const double wi = col_imp ? (double)col_imp[gc] : 1.0;
                            if (wi == 0.0) continue;
                            const double diff = (double)src_r[gc] - (double)sc[r] * (double)recon[r * 16u + col];
                            tot_sse += wi * diff * diff;
                        }
                    }
                }
            }
        }
        if (tot_sse < best_sse) {
            best_sse = tot_sse;
            best_hs = cand_hs[ci];
        }
    }
    return (float)(2 * best_hs) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
}

static void encode_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<EncodeCtx *>(vctx);
    uint32_t wid = (worker_id < c->n_workers) ? worker_id : (worker_id % c->n_workers);
    WorkerScratch ws = bind_worker_scratch(c->worker_ws_base + (size_t)wid * c->per_worker_bytes,
                                           c->opts->quality, c->beam, c->pc, c->U_ldlq != nullptr);
    ws.beam_best_b = c->worker_beam_seen ? (c->worker_beam_seen + (size_t)wid * 16384u) : nullptr;
    uint8_t *cand_pl = c->worker_pl_scratch + (size_t)wid * 2u * c->max_row_pl_bytes;
    uint8_t *prev_pl = cand_pl + c->max_row_pl_bytes;

    const uint32_t iters = c->opts->refine_iters ? c->opts->refine_iters : FTQ_DEFAULT_REFINE_ITERS;
    const uint32_t tile_rows_block = c->row_tile ? 1u : FTQ_TILE_DIM;
    const uint32_t tile_cols_block = c->row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM;
    const uint32_t probe_beam = (c->beam > 512u) ? 512u : c->beam;

    for (uint32_t tr = begin; tr < end; tr++) {
        uint32_t row0 = tr * tile_rows_block;
        uint16_t rq = c->tile_row_rates_q3 ? c->tile_row_rates_q3[tr] : c->fmt->rate_q3;
        ftq_rate_spec rs{};
        ftq_rate_info(rq, &rs);
        WorkerScratch row_ws = promote_balanced_to_exact_nc24(ws, c->beam, rs.nc);
        const uint64_t tile_bytes = c->row_tile ? (2ull * uint64_t(rq)) : uint64_t(rs.tile_bytes);
        const size_t row_pl_bytes = (size_t)(c->tiles_per_row * tile_bytes);

        const float def_delta = effective_default_fine_delta(rs, *c->st);
        const float init_delta = (c->fmt->fine_delta > 0.0f)
                    ? (c->st->use_i8_lut && rs.fine_bits > 0u ? snap_int8_fine_delta(c->fmt->fine_delta) : c->fmt->fine_delta)
                    : def_delta;
        uint8_t *tr_payload = c->payload + c->tile_row_byte_offsets[tr];

        struct RowLoss {
            double sum, largest;
            float peak;
        };
        auto run_pass = [&](WorkerScratch &pass_ws, const float cur_sc[16], float cur_delta,
                            uint32_t pass_beam, uint8_t *out_pl, double row_num[16],
                            double row_den[16], double &dnum, double &dden,
                            uint32_t tile_stride = 1u, RowLoss *loss = nullptr) -> double {
            if (c->U_ldlq) {
                std::memcpy(pass_ws.w_work, c->stored_weights + (size_t)row0 * c->pc,
                            (size_t)tile_rows_block * c->pc * sizeof(float));
                tile_stride = 1u;
            }
            if (out_pl) tile_stride = 1u;
            std::memset(row_num, 0, sizeof(double) * 16u);
            std::memset(row_den, 0, sizeof(double) * 16u);
            dnum = 0.0;
            dden = 0.0;
            double pass_sse = 0.0;

            float a_max = 0.0f;
            if (!c->row_tile) {
                for (uint32_t r = 0; r < tile_rows_block; r++) {
                    if (!(c->unrotated_rows && (row0 + r >= c->fmt->rows)) && cur_sc[r] > a_max) {
                        a_max = cur_sc[r];
                    }
                }
            }

            float row_w_scale[16];
            for (uint32_t r = 0; r < tile_rows_block; r++) {
                bool row_pad = c->unrotated_rows && (row0 + r >= c->fmt->rows);
                if (row_pad) {
                    row_w_scale[r] = 0.0f;
                } else if (c->row_tile || !(a_max > 0.0f)) {
                    row_w_scale[r] = 1.0f;
                } else {
                    double ratio = (double)cur_sc[r] / (double)a_max;
                    row_w_scale[r] = std::max((float)(ratio * ratio), (cur_sc[r] > 0.0f ? 1e-12f : 0.0f));
                }
            }

            for (uint32_t pos = 0; pos < c->tiles_per_row; pos += tile_stride) {
                uint32_t tc = c->tile_col_order ? c->tile_col_order[pos] : pos;
                float y[256], wimp[256], recon[256];
                for (uint32_t r = 0; r < tile_rows_block; r++) {
                    bool row_pad = c->unrotated_rows && (row0 + r >= c->fmt->rows);
                    float sc = cur_sc[r];
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    float rw = row_w_scale[r];
                    const float *src_r = c->U_ldlq ? (pass_ws.w_work + (size_t)r * c->pc)
                                                   : (c->stored_weights + (size_t)(row0 + r) * c->pc);
                    for (uint32_t col = 0; col < tile_cols_block; col++) {
                        uint32_t gc = tc * tile_cols_block + col;
                        y[r * tile_cols_block + col] = row_pad ? 0.0f : (src_r[gc] * inv_sc);
                        wimp[r * tile_cols_block + col] = row_pad ? 0.0f : ((c->col_imp ? c->col_imp[gc] : 1.0f) * rw);
                    }
                }
                uint8_t *tile_out = out_pl ? (out_pl + (size_t)tc * tile_bytes) : nullptr;
                if (c->row_tile) {
                    if (pass_ws.cost) {
                        viterbi_exact_tile_impl<64u>(*c->st, y, wimp, rs.nc, rs.fine_bits, cur_delta,
                                                     pass_ws, tile_out, recon, &dnum, &dden, nullptr);
                    } else {
                        viterbi_beam_tile_impl<64u>(*c->st, y, wimp, rs.nc, rs.fine_bits, cur_delta,
                                                    pass_beam, pass_ws, tile_out, recon, &dnum, &dden);
                    }
                } else {
                    if (pass_ws.cost) {
                        viterbi_exact_tile_impl<128u>(*c->st, y, wimp, rs.nc, rs.fine_bits, cur_delta,
                                                      pass_ws, tile_out, recon, &dnum, &dden, nullptr);
                    } else {
                        viterbi_beam_tile_impl<128u>(*c->st, y, wimp, rs.nc, rs.fine_bits, cur_delta,
                                                     pass_beam, pass_ws, tile_out, recon, &dnum, &dden);
                    }
                }

                if (c->U_ldlq && pos + 1u < c->tiles_per_row) {
                    for (uint32_t r = 0; r < tile_rows_block; r++) {
                        float sc = cur_sc[r];
                        const float *orig_r = c->stored_weights + (size_t)(row0 + r) * c->pc;
                        float *wr = pass_ws.w_work + (size_t)r * c->pc;
                        for (uint32_t j = 0; j < tile_cols_block; j++) {
                            uint32_t gj = tc * tile_cols_block + j;
                            float err = orig_r[gj] - sc * recon[r * tile_cols_block + j];
                            const float *uj = c->U_ldlq + (size_t)gj * c->pc;
                            for (uint32_t fpos = pos + 1u; fpos < c->tiles_per_row; fpos++) {
                                uint32_t ftc = c->tile_col_order ? c->tile_col_order[fpos] : fpos;
                                uint32_t fc0 = ftc * tile_cols_block;
                                for (uint32_t k = 0; k < tile_cols_block; k++) wr[fc0 + k] += err * uj[fc0 + k];
                            }
                        }
                    }
                }

                for (uint32_t r = 0; r < tile_rows_block; r++) {
                    if (c->unrotated_rows && (row0 + r >= c->fmt->rows)) continue;
                    const float *orig_r = c->U_ldlq ? (pass_ws.w_work + (size_t)r * c->pc)
                                                    : (c->stored_weights + (size_t)(row0 + r) * c->pc);
                    const double sc_d = (double)cur_sc[r];
                    for (uint32_t col = 0; col < tile_cols_block; col++) {
                        uint32_t gc = tc * tile_cols_block + col;
                        double wi = c->col_imp ? (double)c->col_imp[gc] : 1.0;
                        if (wi == 0.0) continue;
                        double orig_v = (double)orig_r[gc];
                        double q = (double)recon[r * tile_cols_block + col];
                        row_num[r] += wi * q * orig_v;
                        row_den[r] += wi * q * q;
                        double diff = orig_v - sc_d * q;
                        const double err = wi * diff * diff;
                        pass_sse += err;
                        if (loss) {
                            loss[r].sum += err;
                            loss[r].largest = std::max(loss[r].largest, err);
                            loss[r].peak = std::max(loss[r].peak, std::fabs(orig_r[gc]));
                        }
                    }
                }
            }
            return pass_sse;
        };

        auto step_update = [&](float sc[16], float &dlt, const double row_num[16],
                               const double row_den[16], double dnum, double dden,
                               bool *out_changed = nullptr) -> float {
            float max_rel = 0.0f;
            bool changed = false;
            for (uint32_t r = 0; r < tile_rows_block; r++) {
                if (row_den[r] > 1e-18 && row_num[r] > 0.0) {
                    float nsc = quantize_row_scale_for_fmt((float)(row_num[r] / row_den[r]), c->fmt->scale_kind);
                    if (nsc > 0.0f && std::isfinite(nsc)) {
                        if (nsc != sc[r]) changed = true;
                        float rel = std::fabs(nsc - sc[r]) / (std::fabs(sc[r]) + 1e-30f);
                        if (rel > max_rel) max_rel = rel;
                        sc[r] = nsc;
                    }
                }
            }
            if (rs.fine_bits > 0u && c->fmt->fine_delta == 0.0f && dden > 1e-12 && dnum > 0.0) {
                float new_d = (float)(dnum / dden);
                float lo_d = 0.50f * def_delta;
                float hi_d = 2.00f * def_delta;
                if (new_d < lo_d) new_d = lo_d;
                if (new_d > hi_d) new_d = hi_d;
                float snapped_d = c->st->use_i8_lut
                    ? snap_int8_fine_delta_for(new_d, rs.fine_bits, c->st->coarse_i8_gcd)
                    : new_d;
                if (snapped_d != dlt) changed = true;
                dlt = snapped_d;
            }
            if (out_changed) *out_changed = changed;
            return max_rel;
        };

        double best_sse = std::numeric_limits<double>::infinity();
        float best_scales[16] = {};
        double best_rnum[16] = {}, best_rden[16] = {};
        float best_delta = init_delta;
        bool has_best = false;

        auto consider_incumbent = [&](double sse, const float sc[16], float dlt,
                                      const uint8_t *pl, const double rn[16], const double rd[16]) {
            if (!has_best || sse < best_sse) {
                best_sse = sse;
                best_delta = dlt;
                has_best = true;
                std::memcpy(best_scales, sc, tile_rows_block * sizeof(float));
                std::memcpy(best_rnum, rn, tile_rows_block * sizeof(double));
                std::memcpy(best_rden, rd, tile_rows_block * sizeof(double));
                std::memcpy(tr_payload, pl, row_pl_bytes);
            }
        };

        float pure_rms_sc[16] = {};
        float default_init_sc[16] = {};
        float row_amax[16] = {};
        const float max_span = c->st->max_abs + (rs.fine_bits ? 0.5f * (float)((1u << rs.fine_bits) - 1u) * init_delta : 0.0f);
        if (c->keep_initial_scales) {
            std::memcpy(default_init_sc, c->row_scales + row0, tile_rows_block * sizeof(float));
            std::memcpy(pure_rms_sc, c->row_scales + row0, tile_rows_block * sizeof(float));
        } else {
            bool unrotated = (c->fmt->flags & FTQ_FLAG_ROT_BOTH_128) == 0u;
            for (uint32_t r = 0; r < tile_rows_block; r++) {
                if (c->unrotated_rows && (row0 + r >= c->fmt->rows)) {
                    pure_rms_sc[r] = 0.0f;
                    default_init_sc[r] = 0.0f;
                    row_amax[r] = 0.0f;
                    continue;
                }
                const float *wr = c->stored_weights + (size_t)(row0 + r) * c->pc;
                double s2 = 0.0, wsum = 0.0;
                float amax = 0.0f;
                for (uint32_t col = 0; col < c->pc; col++) {
                    float w = c->col_imp ? c->col_imp[col] : 1.0f;
                    if (w == 0.0f) continue;
                    s2 += (double)w * (double)wr[col] * (double)wr[col];
                    wsum += (double)w;
                    float a = std::fabs(wr[col]);
                    if (a > amax) amax = a;
                }
                row_amax[r] = amax;
                float rms = (wsum > 0.0) ? (float)std::sqrt(s2 / wsum) : 0.0f;
                float base_sc = (c->st->rms > 0.0f) ? (rms / c->st->rms) : rms;
                pure_rms_sc[r] = quantize_row_scale_for_fmt(base_sc, c->fmt->scale_kind);
                float out_sc = base_sc;
                if (unrotated && amax > 2.0f * max_span * out_sc && max_span > 0.0f) {
                    out_sc = amax / (1.5f * max_span);
                }
                default_init_sc[r] = quantize_row_scale_for_fmt(out_sc, c->fmt->scale_kind);
            }
        }

        float cur_sc[16] = {};
        float cur_delta = init_delta;
        uint32_t rem_iters = iters;
        bool have_prev_pl = false;

        const bool wide_fast_fit = (!c->U_ldlq && !c->row_tile && c->tiles_per_row > 16u);
        const uint32_t seed_stride = (c->tiles_per_row > 32u) ? (c->tiles_per_row / 32u) : 1u;
        const uint32_t seed_beam = (probe_beam > 256u) ? 256u : probe_beam;

        if (!c->keep_initial_scales && iters >= 4u && !c->row_tile &&
            !(c->opts->quality == FTQ_QUALITY_FAST && iters <= FTQ_DEFAULT_REFINE_ITERS)) {
            WorkerScratch pws = make_probe_beam_scratch(row_ws, seed_beam);
            const bool full_exact_seeds =
                (c->opts->quality == FTQ_QUALITY_EXACT || ftq_internal::closure_budget(c->opts->quality) > 0u);
            float seed_list[7][16] = {};
            uint32_t n_seeds = 0u;
            if (full_exact_seeds) {
                constexpr float kExactMults[5] = {0.50f, 0.70710678f, 0.88f, 1.00f, 1.18920712f};
                for (float m : kExactMults) {
                    for (uint32_t r = 0; r < tile_rows_block; ++r) {
                        seed_list[n_seeds][r] = quantize_row_scale_for_fmt(m * pure_rms_sc[r], c->fmt->scale_kind);
                    }
                    ++n_seeds;
                }
                if (max_span > 0.0f) {
                    for (uint32_t r = 0; r < tile_rows_block; ++r) {
                        const float peak_sc = (row_amax[r] > 0.0f) ? (row_amax[r] / max_span) : pure_rms_sc[r];
                        seed_list[n_seeds][r] = quantize_row_scale_for_fmt(peak_sc, c->fmt->scale_kind);
                    }
                    ++n_seeds;
                }
                for (uint32_t r = 0; r < tile_rows_block; ++r) {
                    seed_list[n_seeds][r] = default_init_sc[r];
                }
                ++n_seeds;
            } else {
                for (uint32_t r = 0; r < tile_rows_block; ++r) {
                    seed_list[0][r] = quantize_row_scale_for_fmt(0.88f * pure_rms_sc[r], c->fmt->scale_kind);
                    seed_list[1][r] = quantize_row_scale_for_fmt(std::max(1.04f * pure_rms_sc[r], default_init_sc[r]),
                                                                c->fmt->scale_kind);
                }
                n_seeds = 2u;
            }

            double best_seed_sse = std::numeric_limits<double>::infinity();
            // On sparse grids the snapped least-squares update can stay on
            // one odd half-step for every scale seed. Variable-rate bands
            // have no tensor-wide discrete search, so probe the next finer
            // non-aliasing step as well.
            const bool sparse_band = (c->fmt->flags & FTQ_FLAG_VAR_RATE) &&
                c->fmt->fine_delta == 0.0f && c->st->use_i8_lut && rs.fine_bits >= 2u &&
                non_aliasing_hs_mask(rs.fine_bits, c->st->coarse_i8_gcd) && init_delta > 2.f / 32.f;
            const uint32_t trials = sparse_band ? 2u * n_seeds : n_seeds;
            for (uint32_t si = 0u; si < trials; ++si) {
                float sci[16];
                std::memcpy(sci, seed_list[si % n_seeds], tile_rows_block * sizeof(float));
                float di = si < n_seeds ? init_delta : init_delta - 2.f / 32.f;
                double rnum[16], rden[16], dnum = 0.0, dden = 0.0;
                double ssei = run_pass(pws, sci, di, seed_beam, nullptr, rnum, rden, dnum, dden, seed_stride);
                step_update(sci, di, rnum, rden, dnum, dden);
                ssei = run_pass(pws, sci, di, seed_beam, nullptr, rnum, rden, dnum, dden, seed_stride);
                step_update(sci, di, rnum, rden, dnum, dden);
                if (ssei < best_seed_sse) {
                    best_seed_sse = ssei;
                    std::memcpy(cur_sc, sci, tile_rows_block * sizeof(float));
                    cur_delta = di;
                }
            }
            have_prev_pl = false;
            rem_iters = iters - 2u;
        } else {
            std::memcpy(cur_sc, default_init_sc, tile_rows_block * sizeof(float));
            cur_delta = init_delta;
            rem_iters = iters;
        }

        if (wide_fast_fit && rem_iters > 2u) {
            WorkerScratch pws = make_probe_beam_scratch(row_ws, seed_beam);
            const uint32_t pre_iters = rem_iters - 2u;
            const uint32_t fit_stride = (c->tiles_per_row > 64u) ? (c->tiles_per_row / 64u) : 1u;
            for (uint32_t pit = 0; pit < pre_iters; ++pit) {
                double rnum[16], rden[16], dnum = 0.0, dden = 0.0;
                run_pass(pws, cur_sc, cur_delta, seed_beam, nullptr, rnum, rden, dnum, dden, fit_stride);
                bool changed = false;
                const float max_rel = step_update(cur_sc, cur_delta, rnum, rden, dnum, dden, &changed);
                if (!changed || max_rel < 1.2e-3f) break;
            }
            rem_iters = 2u;
        }

        const bool check_peaks = wide_fast_fit && iters > 2u && !c->skip_closure && row_ws.cost;
        RowLoss best_loss[16]{};
        for (uint32_t it = 0; it < rem_iters; it++) {
            double rnum[16], rden[16], dnum = 0.0, dden = 0.0;
            RowLoss loss[16]{};
            double sse = run_pass(row_ws, cur_sc, cur_delta, c->beam, cand_pl, rnum, rden, dnum, dden,
                                  1u, check_peaks ? loss : nullptr);
            if (check_peaks && (!has_best || sse < best_sse)) std::copy_n(loss, tile_rows_block, best_loss);
            consider_incumbent(sse, cur_sc, cur_delta, cand_pl, rnum, rden);
            if (it + 1u >= rem_iters) break;

            const float prev_delta = cur_delta;
            bool params_changed = false;
            const float max_rel_da = step_update(cur_sc, cur_delta, rnum, rden, dnum, dden, &params_changed);
            if (!params_changed) {
                break;
            }
            if (have_prev_pl && max_rel_da < 1e-4f &&
                std::fabs(cur_delta - prev_delta) <= 1e-6f &&
                std::memcmp(cand_pl, prev_pl, row_pl_bytes) == 0) {
                break;
            }
            std::memcpy(prev_pl, cand_pl, row_pl_bytes);
            have_prev_pl = true;
        }

        // Strided probes can miss isolated peaks. A least-squares update on
        // thousands of weights barely moves a clipped scale. Try one wider
        // range only when one value accounts for over a quarter of row loss.
        if (check_peaks) {
            const float span = c->st->max_abs + 0.5f * ((1u << rs.fine_bits) - 1u) * best_delta;
            bool retry = false;
            for (uint32_t r = 0; r < tile_rows_block; ++r) {
                cur_sc[r] = best_scales[r];
                const auto &loss = best_loss[r];
                if (loss.largest <= 0.25 * loss.sum || !(span > 0)) continue;
                const float sc = quantize_row_scale_for_fmt(1.125f * loss.peak / span, c->fmt->scale_kind);
                if (sc > cur_sc[r] && std::isfinite(sc)) {
                    cur_sc[r] = sc;
                    retry = true;
                }
            }
            if (retry) {
                double rnum[16], rden[16], dnum = 0.0, dden = 0.0;
                const double sse = run_pass(row_ws, cur_sc, best_delta, c->beam, cand_pl, rnum, rden, dnum, dden);
                consider_incumbent(sse, cur_sc, best_delta, cand_pl, rnum, rden);
            }
        }

        if (!c->U_ldlq) {
            for (uint32_t r = 0; r < tile_rows_block; r++) {
                if (c->unrotated_rows && (row0 + r >= c->fmt->rows)) continue;
                if (c->fmt->scale_kind == FTQ_SCALE_FP16) {
                    best_scales[r] = snap_fp16_neighbor_scale(best_scales[r], best_rnum[r], best_rden[r]);
                } else if (best_rden[r] > 1e-18 && best_rnum[r] > 0.0) {
                    const float ls_sc = (float)(best_rnum[r] / best_rden[r]);
                    if (ls_sc > 0.0f && std::isfinite(ls_sc)) best_scales[r] = ls_sc;
                }
            }
        }
        std::memcpy(c->row_scales + row0, best_scales, tile_rows_block * sizeof(float));
        c->tile_row_fine_deltas[tr] = rs.fine_bits ? best_delta : 0.0f;

        /* Spend adaptive closure budget once on the finalized scales & fine_delta. */
        if (ws.open_cost && !c->skip_closure) {
            const uint32_t budget = ftq_internal::closure_budget(c->opts->quality);
            if (budget > 0u) {
                if (c->U_ldlq) {
                    std::memcpy(ws.w_work, c->stored_weights + (size_t)row0 * c->pc,
                                (size_t)tile_rows_block * c->pc * sizeof(float));
                }
                float a_max = 0.0f;
                if (!c->row_tile) {
                    for (uint32_t r = 0; r < tile_rows_block; r++) {
                        if (!(c->unrotated_rows && (row0 + r >= c->fmt->rows)) && best_scales[r] > a_max) {
                            a_max = best_scales[r];
                        }
                    }
                }
                for (uint32_t pos = 0; pos < c->tiles_per_row; pos++) {
                    uint32_t tc = c->tile_col_order ? c->tile_col_order[pos] : pos;
                    float y[256], wimp[256], recon[256], base_recon[256], inc_recon[256];
                    for (uint32_t r = 0; r < tile_rows_block; r++) {
                        bool row_pad = c->unrotated_rows && (row0 + r >= c->fmt->rows);
                        float sc = best_scales[r];
                        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                        float rw = row_pad ? 0.0f
                                 : ((c->row_tile || !(a_max > 0.0f)) ? 1.0f
                                    : std::max((float)(((double)sc / (double)a_max) * ((double)sc / (double)a_max)),
                                               (sc > 0.0f ? 1e-12f : 0.0f)));
                        const float *src_r = c->U_ldlq ? (ws.w_work + (size_t)r * c->pc)
                                                       : (c->stored_weights + (size_t)(row0 + r) * c->pc);
                        for (uint32_t col = 0; col < tile_cols_block; col++) {
                            uint32_t gc = tc * tile_cols_block + col;
                            y[r * tile_cols_block + col] = row_pad ? 0.0f : (src_r[gc] * inv_sc);
                            wimp[r * tile_cols_block + col] = row_pad ? 0.0f : ((c->col_imp ? c->col_imp[gc] : 1.0f) * rw);
                        }
                    }
                    const uint32_t col0 = tc * tile_cols_block;
                    const uint32_t valid_cols_total = (c->fmt->flags & FTQ_FLAG_ROT_IN_128) ? c->pc : c->fmt->cols;
                    ClosureTarget target{};
                    target.budget = budget;
                    target.stride = c->pc;
                    target.cols = (valid_cols_total > col0) ? std::min(tile_cols_block, valid_cols_total - col0) : 0u;
                    target.src = (c->U_ldlq ? ws.w_work : c->stored_weights + (size_t)row0 * c->pc) + col0;
                    target.scales = c->row_scales + row0;
                    target.col_imp = c->col_imp ? (c->col_imp + col0) : nullptr;
                    const ClosureTarget *search = target.cols ? &target : nullptr;
                    uint8_t *tile_out = tr_payload + (size_t)tc * tile_bytes;
                    uint8_t base_tile[384] = {}, cand_tile[384] = {};
                    if (c->row_tile) {
                        if (!c->U_ldlq) decode_unit_tile_recon_impl<64u>(*c->st, tile_out, rs.nc, rs.fine_bits, best_delta, inc_recon);
                        viterbi_exact_tile_impl<64u>(*c->st, y, wimp, rs.nc, rs.fine_bits, best_delta,
                                                     ws, base_tile, base_recon, nullptr, nullptr, nullptr);
                        viterbi_exact_tile_impl<64u>(*c->st, y, wimp, rs.nc, rs.fine_bits, best_delta,
                                                     ws, cand_tile, recon, nullptr, nullptr, search);
                    } else {
                        if (!c->U_ldlq) decode_unit_tile_recon_impl<128u>(*c->st, tile_out, rs.nc, rs.fine_bits, best_delta, inc_recon);
                        viterbi_exact_tile_impl<128u>(*c->st, y, wimp, rs.nc, rs.fine_bits, best_delta,
                                                      ws, base_tile, base_recon, nullptr, nullptr, nullptr);
                        viterbi_exact_tile_impl<128u>(*c->st, y, wimp, rs.nc, rs.fine_bits, best_delta,
                                                      ws, cand_tile, recon, nullptr, nullptr, search);
                    }
                    auto tile_phys_loss = [&](const float *rec_t) -> double {
                        double s = 0.0;
                        for (uint32_t r = 0; r < tile_rows_block; ++r) {
                            if (c->unrotated_rows && (row0 + r >= c->fmt->rows)) continue;
                            const float sc = best_scales[r];
                            const float *src_r = target.src + (size_t)r * target.stride;
                            for (uint32_t col = 0; col < target.cols; ++col) {
                                const double d = (double)(sc * rec_t[r * tile_cols_block + col]) - (double)src_r[col];
                                const double cw = target.col_imp ? (double)target.col_imp[col] : 1.0;
                                s += cw * d * d;
                            }
                        }
                        return s;
                    };
                    const double cand_loss = tile_phys_loss(recon);
                    const double base_loss = tile_phys_loss(base_recon);
                    const uint8_t *best_new_tile = (cand_loss <= base_loss) ? cand_tile : base_tile;
                    const float *best_new_rec = (cand_loss <= base_loss) ? recon : base_recon;
                    const double best_new_loss = (cand_loss <= base_loss) ? cand_loss : base_loss;
                    if (c->U_ldlq != nullptr || best_new_loss < tile_phys_loss(inc_recon)) {
                        std::memcpy(tile_out, best_new_tile, (size_t)tile_bytes);
                        if (best_new_rec != recon) {
                            std::memcpy(recon, best_new_rec, (size_t)(tile_rows_block * tile_cols_block) * sizeof(float));
                        }
                    } else {
                        std::memcpy(recon, inc_recon, (size_t)(tile_rows_block * tile_cols_block) * sizeof(float));
                    }
                    if (c->U_ldlq && pos + 1u < c->tiles_per_row) {
                        for (uint32_t r = 0; r < tile_rows_block; r++) {
                            float sc = best_scales[r];
                            const float *orig_r = c->stored_weights + (size_t)(row0 + r) * c->pc;
                            float *wr = ws.w_work + (size_t)r * c->pc;
                            for (uint32_t j = 0; j < tile_cols_block; j++) {
                                uint32_t gj = tc * tile_cols_block + j;
                                float err = orig_r[gj] - sc * recon[r * tile_cols_block + j];
                                const float *uj = c->U_ldlq + (size_t)gj * c->pc;
                                for (uint32_t fpos = pos + 1u; fpos < c->tiles_per_row; fpos++) {
                                    uint32_t ftc = c->tile_col_order ? c->tile_col_order[fpos] : fpos;
                                    uint32_t fc0 = ftc * tile_cols_block;
                                    for (uint32_t k = 0; k < tile_cols_block; k++) wr[fc0 + k] += err * uj[fc0 + k];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

extern "C" {

FTQ_API ftq_status ftq_encode_f32(const ftq_format *fmt_in, const ftq_encode_opts *opts_in,
                                  const float *src, ptrdiff_t src_row_stride_bytes,
                                  ftq_encode_out *out, const ftq_exec *exec) {
    if (!fmt_in) return FTQ_ERROR_INVALID_ARG;
    ftq_format eff_fmt = *fmt_in;
    if (eff_fmt.struct_size == FTQ1_WIRE_FORMAT_SIZE &&
        eff_fmt.abi_version == FTQ_ABI_VERSION) {
        if ((eff_fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) return FTQ_ERROR_UNSUPPORTED;
        ftq_format_resolve_lut(&eff_fmt);
    }
    const ftq_format *fmt = &eff_fmt;
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;
    if (!src || !out || !out->payload || !out->scales) return FTQ_ERROR_INVALID_ARG;
    st = ftq_internal::validate_row_stride_bytes(src_row_stride_bytes, sizeof(float), fmt->cols, fmt->rows);
    if (st != FTQ_OK) return st;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;

    ftq_encode_opts opts{};
    if (opts_in) {
        if (opts_in->struct_size != sizeof(ftq_encode_opts)) return FTQ_ERROR_ABI_MISMATCH;
        if (opts_in->reserved != 0u) return FTQ_ERROR_INVALID_ARG;
        opts = *opts_in;
    } else {
        ftq_encode_opts_init(&opts);
    }
    if ((opts.quality > FTQ_QUALITY_FAST && !ftq_internal::closure_budget(opts.quality)) || opts.weight_kind > FTQ_WEIGHT_LDLQ) return FTQ_ERROR_INVALID_ARG;

    ftq_buffer_sizes sz{};
    st = ftq_encode_sizes(fmt, opts.row_rates_q3, &sz);
    if (st != FTQ_OK) return st;
    if (out->payload_cap < sz.payload_bytes || out->scales_cap < sz.scales_bytes)
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (sz.signs_in_bytes && (!out->signs_in || out->signs_in_cap < sz.signs_in_bytes))
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (sz.signs_out_bytes && (!out->signs_out || out->signs_out_cap < sz.signs_out_bytes))
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (sz.row_meta_entries && (!out->row_meta || out->row_meta_cap < sz.row_meta_entries))
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (opts.fit_custom_lut && (!out->lut_out || out->lut_cap < sz.lut_bytes))
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (!opts.fit_custom_lut && (fmt->flags & FTQ_FLAG_CUSTOM_LUT)) {
        if (!out->lut_out || out->lut_cap < sz.lut_bytes) return FTQ_ERROR_BUFFER_TOO_SMALL;
        uint32_t M = ftq_internal::lut_entry_count(fmt->lut_kind);
        if (ftq_internal::is_lut_e2m1(fmt->lut_kind)) {
            const uint8_t *p = static_cast<const uint8_t *>(out->lut_out);
            for (uint32_t i = 0; i < M; i++) if ((p[i] & 0x88u) != 0u) return FTQ_ERROR_INVALID_ARG;
        } else if (ftq_internal::is_lut_int8(fmt->lut_kind)) {
            const int8_t *p = static_cast<const int8_t *>(out->lut_out);
            for (uint32_t i = 0; i < 2u * M; i++) if (p[i] < 0) return FTQ_ERROR_INVALID_ARG;
        } else {
            const uint8_t *raw = static_cast<const uint8_t *>(out->lut_out);
            for (uint32_t i = 0; i < 2u * M; i++) {
                if (!std::isfinite(ftq_internal::fp16_to_fp32(ftq_internal::load_le16(raw + 2u * i))))
                    return FTQ_ERROR_INVALID_ARG;
            }
        }
    }

    const uint32_t pr = sz.padded_rows;
    const uint32_t pc = sz.padded_cols;
    const bool row_tile = (fmt->flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t tile_rows = row_tile ? pr : (pr / FTQ_TILE_DIM);
    const uint32_t tiles_per_row = row_tile ? (pc / FTQ_ROW_TILE_COLS) : (pc / FTQ_TILE_DIM);
    const uint32_t n_workers = (exec && exec->n_workers > 0u) ? exec->n_workers : 1u;
    const bool has_ldlq = (opts.weight_kind == FTQ_WEIGHT_LDLQ && opts.weights_imp != nullptr);

    /* Validate finite input weights before touching workspace or output buffers */
    const ptrdiff_t sstride = src_row_stride_bytes / (ptrdiff_t)sizeof(float);
    for (uint32_t r = 0; r < fmt->rows; r++) {
        const float *sr = src + (ptrdiff_t)r * sstride;
        for (uint32_t c = 0; c < fmt->cols; c++) {
            if (!std::isfinite(sr[c])) return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (opts.weight_kind == FTQ_WEIGHT_DIAG && opts.weights_imp) {
        for (uint32_t c = 0; c < fmt->cols; c++) {
            if (!std::isfinite(opts.weights_imp[c]) || opts.weights_imp[c] < 0.0f) return FTQ_ERROR_INVALID_ARG;
        }
    } else if (has_ldlq) {
        size_t h_elems = 0;
        if (!ftq_internal::safe_mul_size((size_t)fmt->cols, (size_t)fmt->cols, &h_elems)) return FTQ_ERROR_BAD_SHAPE;
        for (uint32_t c = 0; c < fmt->cols; ++c) {
            if (opts.weights_imp[(size_t)c * fmt->cols + c] < 0.f) return FTQ_ERROR_INVALID_ARG;
        }
        for (size_t i = 0; i < h_elems; i++) {
            if (!std::isfinite(opts.weights_imp[i])) return FTQ_ERROR_INVALID_ARG;
        }
    }

    /* Workspace layout: [stored_weights: pr*pc floats][worker_ws: n_workers * per_worker_bytes] */
    size_t w_elems = 0, w_bytes = 0, w_aligned = 0, workers_bytes = 0, need_ws = 0;
    const size_t per_worker = compute_worker_scratch_bytes(opts.quality, pc, has_ldlq);
    if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &w_elems) ||
        !ftq_internal::safe_mul_size(w_elems, sizeof(float), &w_bytes) ||
        !ftq_internal::safe_add_size(w_bytes, 63u, &w_aligned) ||
        !ftq_internal::safe_mul_size((size_t)n_workers, per_worker, &workers_bytes) ||
        !ftq_internal::safe_add_size(w_aligned & ~63ull, workers_bytes, &need_ws))
        return FTQ_ERROR_BAD_SHAPE;

    uint8_t *ws_raw = nullptr;
    bool own_ws = false;
    if (exec && exec->ws && exec->ws_bytes >= need_ws && (((uintptr_t)exec->ws & 63u) == 0u)) {
        ws_raw = static_cast<uint8_t *>(exec->ws);
    } else {
        ws_raw = static_cast<uint8_t *>(std::malloc(need_ws + 64u));
        if (!ws_raw) return FTQ_ERROR_OUT_OF_MEMORY;
        own_ws = true;
    }
    uint8_t *ws_aligned = reinterpret_cast<uint8_t *>(((uintptr_t)ws_raw + 63u) & ~(uintptr_t)63u);
    float *stored_weights = reinterpret_cast<float *>(ws_aligned);
    uint8_t *worker_ws_base = ws_aligned + ((w_bytes + 63u) & ~63ull);
    std::memset(stored_weights, 0, w_bytes);

    for (uint32_t r = 0; r < fmt->rows; r++) {
        std::memcpy(stored_weights + (size_t)r * pc, src + (ptrdiff_t)r * sstride, (size_t)fmt->cols * sizeof(float));
    }

    /* Optional Hadamard rotations: stored_weights = R_out * W * R_in^T, where R = H_128 diag(s) */
    const auto &kt = ftq_internal::get_kernels();
    if (fmt->flags & FTQ_FLAG_ROT_IN_128) {
        generate_packed_signs(opts.sign_seed ^ 0xA5A5A5A5A5A5A5A5ull, pc, out->signs_in);
        for (uint32_t r = 0; r < fmt->rows; r++) {
            kt.fwht128_f32(stored_weights + (size_t)r * pc, pc / FTQ_FWHT_BLOCK, out->signs_in, 1);
        }
    }
    if (fmt->flags & FTQ_FLAG_ROT_OUT_128) {
        generate_packed_signs(opts.sign_seed ^ 0x5A5A5A5A5A5A5A5Aull, pr, out->signs_out);
        float col[FTQ_FWHT_BLOCK];
        for (uint32_t rb = 0; rb < pr / FTQ_FWHT_BLOCK; rb++) {
            uint32_t base_r = rb * FTQ_FWHT_BLOCK;
            const uint8_t *s_ptr = out->signs_out + base_r / 8u;
            for (uint32_t c = 0; c < pc; c++) {
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) col[i] = stored_weights[(size_t)(base_r + i) * pc + c];
                kt.fwht128_f32(col, 1u, s_ptr, 1);
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) stored_weights[(size_t)(base_r + i) * pc + c] = col[i];
            }
        }
    }

    float *col_imp = nullptr;
    float *U_ldlq = nullptr;
    uint32_t *tile_col_order = nullptr;
    float *row_scales = nullptr;
    uint64_t *tile_row_byte_offsets = nullptr;
    float *tile_row_fine_deltas = nullptr;
    uint8_t *worker_pl_scratch = nullptr;
    uint16_t *worker_beam_seen = nullptr;
    std::unique_ptr<StateTable> st_tab_owned;
    const StateTable *st_tab = nullptr;
    ftq_status ret = FTQ_OK;

    auto cleanup = [&]() {
        std::free(col_imp);
        std::free(U_ldlq);
        std::free(tile_col_order);
        std::free(row_scales);
        std::free(tile_row_byte_offsets);
        std::free(tile_row_fine_deltas);
        std::free(worker_pl_scratch);
        std::free(worker_beam_seen);
        st_tab_owned.reset();
        if (own_ws) std::free(ws_raw);
    };

    /* Prepare importance / LDLQ curvature weights (with zero-weight unrotated padding) */
    const bool rot_in = (fmt->flags & FTQ_FLAG_ROT_IN_128) != 0u;
    const bool rot_out = (fmt->flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    const bool has_col_pad = (!rot_in) && (pc > fmt->cols);

    // Normalize importance before applying floors, rotating or factoring.
    // A common power of two preserves relative weights without rounding normal values.
    auto shift_for = [](float peak) {
        return peak > 0.f ? -std::ilogb(peak) : 0;
    };
    if (has_ldlq) {
        size_t pc2 = 0;
        if (!ftq_internal::safe_mul_size((size_t)pc, (size_t)pc, &pc2)) { cleanup(); return FTQ_ERROR_BAD_SHAPE; }
        float *H_use = static_cast<float *>(std::calloc(pc2, sizeof(float)));
        col_imp = static_cast<float *>(std::malloc((size_t)pc * sizeof(float)));
        U_ldlq  = static_cast<float *>(std::malloc(pc2 * sizeof(float)));
        tile_col_order = static_cast<uint32_t *>(std::malloc((size_t)tiles_per_row * sizeof(uint32_t)));
        if (!H_use || !col_imp || !U_ldlq || !tile_col_order) { std::free(H_use); cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }
        for (uint32_t r = 0; r < fmt->cols; r++) {
            std::memcpy(H_use + (size_t)r * pc, opts.weights_imp + (size_t)r * fmt->cols,
                        (size_t)fmt->cols * sizeof(float));
        }
        float peak = 0.f;
        for (uint32_t c = 0; c < fmt->cols; ++c) peak = std::max(peak, H_use[(size_t)c * pc + c]);
        if (const int shift = shift_for(peak)) {
            for (size_t i = 0; i < pc2; ++i) H_use[i] = std::scalbn(H_use[i], shift);
        }
        if (rot_in) {
            for (uint32_t r = 0; r < pc; r++)
                kt.fwht128_f32(H_use + (size_t)r * pc, pc / FTQ_FWHT_BLOCK, out->signs_in, 1);
            float col[FTQ_FWHT_BLOCK];
            for (uint32_t rb = 0; rb < pc / FTQ_FWHT_BLOCK; rb++) {
                uint32_t br = rb * FTQ_FWHT_BLOCK;
                const uint8_t *sp = out->signs_in + br / 8u;
                for (uint32_t c = 0; c < pc; c++) {
                    for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) col[i] = H_use[(size_t)(br + i) * pc + c];
                    kt.fwht128_f32(col, 1u, sp, 1);
                    for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) H_use[(size_t)(br + i) * pc + c] = col[i];
                }
            }
        }
        bool ok = factor_ldlq(H_use, pc, row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM, col_imp, U_ldlq, tile_col_order);
        std::free(H_use);
        if (!ok) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }
        if (has_col_pad) {
            for (uint32_t c = fmt->cols; c < pc; c++) col_imp[c] = 0.0f;
        }
    } else if ((opts.weight_kind == FTQ_WEIGHT_DIAG && opts.weights_imp) || has_col_pad) {
        col_imp = static_cast<float *>(std::malloc((size_t)pc * sizeof(float)));
        if (!col_imp) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }
        if (opts.weight_kind == FTQ_WEIGHT_DIAG && opts.weights_imp) {
            const int shift = shift_for(*std::max_element(opts.weights_imp, opts.weights_imp + fmt->cols));
            for (uint32_t c = 0; c < pc; c++) {
                if (c < fmt->cols) {
                    const float d = opts.weights_imp[c];
                    const float scaled = shift ? std::scalbn(d, shift) : d;
                    // Keep positive entries distinct from zero-weight padding even after underflow.
                    col_imp[c] = d > 0.f ? std::max(scaled, std::numeric_limits<float>::min()) : 1e-6f;
                } else col_imp[c] = rot_in ? 1e-6f : 0.0f;
            }
            /* Under ROT_IN_128, diag(R * diag(d) * R^T) equals the per-128-block mean of d */
            if (rot_in) {
                for (uint32_t b = 0; b < pc; b += FTQ_FWHT_BLOCK) {
                    double mean = 0.0;
                    for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) mean += (double)col_imp[b + i];
                    float bm = (float)(mean / (double)FTQ_FWHT_BLOCK);
                    for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) col_imp[b + i] = bm;
                }
            }
        } else {
            for (uint32_t c = 0; c < pc; c++) col_imp[c] = (c < fmt->cols) ? 1.0f : 0.0f;
        }
    }

    row_scales  = static_cast<float *>(std::calloc(pr, sizeof(float)));
    tile_row_byte_offsets = static_cast<uint64_t *>(std::calloc(tile_rows, sizeof(uint64_t)));
    tile_row_fine_deltas  = static_cast<float *>(std::calloc(tile_rows, sizeof(float)));
    if (!row_scales || !tile_row_byte_offsets || !tile_row_fine_deltas) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }

    const uint32_t valid_r = rot_out ? pr : fmt->rows;
    const uint32_t valid_c = rot_in  ? pc : fmt->cols;
    for (uint32_t r = 0; r < valid_r; r++) {
        double s2 = 0.0;
        const float *wr = stored_weights + (size_t)r * pc;
        for (uint32_t c = 0; c < valid_c; c++) s2 += (double)wr[c] * wr[c];
        row_scales[r] = (float)std::sqrt(s2 / (double)valid_c);
    }

    const bool use_i8_lut = ftq_internal::is_lut_dyadic_i8_grid(fmt->lut_kind);
    if (!opts.fit_custom_lut && !(fmt->flags & FTQ_FLAG_CUSTOM_LUT)) {
        st_tab = builtin_state_table(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
    }
    if (!st_tab) {
        ftq_internal::PairLutF32 lut_f32{};
        if (opts.fit_custom_lut) {
            if (!fit_custom_quantile_lut(stored_weights, valid_r, valid_c, pr, pc, row_scales,
                                         fmt->lut_kind, out->lut_out, lut_f32)) {
                cleanup();
                return FTQ_ERROR_OUT_OF_MEMORY;
            }
        } else if ((fmt->flags & FTQ_FLAG_CUSTOM_LUT) && out->lut_out) {
            ftq_internal::resolve_lut_f32_from_raw(fmt->lut_kind, out->lut_out, lut_f32);
        } else {
            const void *builtin_lut = ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
            if (!builtin_lut) { cleanup(); return FTQ_ERROR_UNSUPPORTED; }
            ftq_internal::resolve_lut_f32_from_raw(fmt->lut_kind, builtin_lut, lut_f32);
        }
        st_tab_owned.reset(new (std::nothrow) StateTable{});
        if (!st_tab_owned) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }
        build_state_table(lut_f32, use_i8_lut, *st_tab_owned);
        st_tab = st_tab_owned.get();
    }

    uint64_t acc_off = 0;
    size_t max_row_pl_bytes = 0u;
    for (uint32_t tr = 0; tr < tile_rows; tr++) {
        tile_row_byte_offsets[tr] = acc_off;
        uint16_t rq = (fmt->flags & FTQ_FLAG_VAR_RATE) ? (opts.row_rates_q3 ? opts.row_rates_q3[tr] : fmt->rate_q3) : fmt->rate_q3;
        const uint64_t row_pl = (uint64_t)tiles_per_row * (row_tile ? 2ull : 4ull) * (uint64_t)rq;
        if ((size_t)row_pl > max_row_pl_bytes) max_row_pl_bytes = (size_t)row_pl;
        acc_off += row_pl;
    }
    if (max_row_pl_bytes == 0u) max_row_pl_bytes = 64u;

    size_t pl_scratch_total = 0u;
    if (!ftq_internal::safe_mul_size((size_t)n_workers * 2u, max_row_pl_bytes, &pl_scratch_total)) {
        cleanup();
        return FTQ_ERROR_BAD_SHAPE;
    }
    worker_pl_scratch = static_cast<uint8_t *>(std::malloc(pl_scratch_total));
    if (!worker_pl_scratch) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }

    const bool is_beam_mode = !(opts.quality == FTQ_QUALITY_EXACT || ftq_internal::closure_budget(opts.quality));
    if (is_beam_mode) {
        size_t seen_elems = 0u, seen_bytes = 0u;
        if (!ftq_internal::safe_mul_size((size_t)n_workers, 16384u, &seen_elems) ||
            !ftq_internal::safe_mul_size(seen_elems, sizeof(uint16_t), &seen_bytes)) {
            cleanup();
            return FTQ_ERROR_BAD_SHAPE;
        }
        worker_beam_seen = static_cast<uint16_t *>(std::malloc(seen_bytes));
        if (!worker_beam_seen) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }
        std::memset(worker_beam_seen, 0xFF, seen_bytes);
    }

    ftq_rate_spec rs_nom{};
    ftq_rate_info(fmt->rate_q3, &rs_nom);
    const uint32_t eff_iters = opts.refine_iters ? opts.refine_iters : FTQ_DEFAULT_REFINE_ITERS;
    const uint32_t beam_width = (opts.quality == FTQ_QUALITY_FAST) ? 512u : 2048u;
    const bool unrotated_rows = !rot_out && !row_tile;

    float final_delta = (fmt->fine_delta > 0.0f)
                      ? (use_i8_lut && rs_nom.fine_bits > 0u ? snap_int8_fine_delta(fmt->fine_delta) : fmt->fine_delta)
                      : effective_default_fine_delta(rs_nom, *st_tab);

    ftq_format fmt_prelocked = *fmt;
    bool prelocked_delta = false;
    if (!(fmt->flags & FTQ_FLAG_VAR_RATE) && rs_nom.fine_bits > 0u && fmt->fine_delta == 0.0f &&
        use_i8_lut && !row_tile && !has_ldlq && eff_iters >= 2u) {
        WorkerScratch ws0 = bind_worker_scratch(worker_ws_base, opts.quality, beam_width, pc, false);
        ws0.beam_best_b = worker_beam_seen;
        final_delta = search_discrete_dyadic_fine_delta(
            *fmt, *st_tab, stored_weights, col_imp, pc, tile_rows, tiles_per_row,
            rs_nom, final_delta, unrotated_rows, ws0, beam_width);
        fmt_prelocked.fine_delta = final_delta;
        prelocked_delta = true;
    }

    const bool need_second_pass = !(fmt->flags & FTQ_FLAG_VAR_RATE) && rs_nom.fine_bits > 0u &&
                                  fmt->fine_delta == 0.0f && !prelocked_delta;

    EncodeCtx ectx{};
    ectx.fmt = prelocked_delta ? &fmt_prelocked : fmt;
    ectx.opts = &opts;
    ectx.st = st_tab;
    ectx.stored_weights = stored_weights;
    ectx.col_imp = col_imp;
    ectx.U_ldlq = U_ldlq;
    ectx.tile_col_order = tile_col_order;
    ectx.pr = pr;
    ectx.pc = pc;
    ectx.tile_rows = tile_rows;
    ectx.tiles_per_row = tiles_per_row;
    ectx.tile_row_rates_q3 = (fmt->flags & FTQ_FLAG_VAR_RATE) ? opts.row_rates_q3 : nullptr;
    ectx.tile_row_byte_offsets = tile_row_byte_offsets;
    ectx.row_scales = row_scales;
    ectx.tile_row_fine_deltas = tile_row_fine_deltas;
    ectx.payload = out->payload;
    ectx.worker_ws_base = worker_ws_base;
    ectx.worker_pl_scratch = worker_pl_scratch;
    ectx.worker_beam_seen = worker_beam_seen;
    ectx.max_row_pl_bytes = max_row_pl_bytes;
    ectx.per_worker_bytes = per_worker;
    ectx.n_workers = n_workers;
    ectx.beam = beam_width;
    ectx.keep_initial_scales = false;
    ectx.skip_closure = need_second_pass;
    ectx.unrotated_rows = unrotated_rows;
    ectx.row_tile = row_tile;

    if (exec && exec->pfor && tile_rows > 1u) {
        exec->pfor(exec->pfor_ctx, encode_tile_row_task, &ectx, tile_rows);
    } else {
        encode_tile_row_task(&ectx, 0u, tile_rows, 0u);
    }

    /* For static rate with fine_bits > 0 (when not pre-locked via discrete dyadic search),
     * reconcile one consistent tensor fine_delta and run 3 post-lock LS scale refit + fine snap passes. */
    if (need_second_pass) {
        double dsum = 0.0;
        for (uint32_t tr = 0; tr < tile_rows; tr++) dsum += tile_row_fine_deltas[tr];
        final_delta = (float)(dsum / (double)tile_rows);
        if (use_i8_lut) final_delta = snap_int8_fine_delta_for(final_delta, rs_nom.fine_bits, st_tab->coarse_i8_gcd);
        ftq_format fmt_locked = *fmt;
        fmt_locked.fine_delta = final_delta;
        ftq_encode_opts opts_final = opts;
        opts_final.refine_iters = (eff_iters > 1u) ? 3u : 1u;
        ectx.fmt = &fmt_locked;
        ectx.opts = &opts_final;
        ectx.keep_initial_scales = true;
        ectx.skip_closure = false;
        if (exec && exec->pfor && tile_rows > 1u) {
            exec->pfor(exec->pfor_ctx, encode_tile_row_task, &ectx, tile_rows);
        } else {
            encode_tile_row_task(&ectx, 0u, tile_rows, 0u);
        }
    }

    if (fmt->scale_kind == FTQ_SCALE_FP32) {
        std::memcpy(out->scales, row_scales, (size_t)pr * sizeof(float));
    } else {
        uint8_t *sp = static_cast<uint8_t *>(out->scales);
        for (uint32_t r = 0; r < pr; r++) {
            float sc = row_scales[r];
            if (sc > 65504.0f) sc = 65504.0f;
            ftq_internal::store_le16(sp + 2u * r, ftq_internal::fp32_to_fp16(sc));
        }
    }

    if (fmt->flags & FTQ_FLAG_VAR_RATE) {
        for (uint32_t tr = 0; tr < tile_rows; tr++) {
            out->row_meta[tr].byte_offset = tile_row_byte_offsets[tr];
            out->row_meta[tr].fine_delta  = tile_row_fine_deltas[tr];
            out->row_meta[tr].rate_q3     = opts.row_rates_q3 ? opts.row_rates_q3[tr] : fmt->rate_q3;
            out->row_meta[tr].reserved[0] = 0u;
            out->row_meta[tr].reserved[1] = 0u;
        }
    }

    out->payload_bytes = sz.payload_bytes;
    out->scales_bytes  = sz.scales_bytes;
    out->fitted_fine_delta = rs_nom.fine_bits ? final_delta : 0.0f;

    cleanup();
    return ret;
}

} // extern "C"
