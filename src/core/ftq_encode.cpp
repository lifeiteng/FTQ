// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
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

/* Precomputed 65,536-state pair table + compact 4096-entry emitter index for exact Viterbi */
struct StateTable {
    float    v0[65536];
    float    v1[65536];
    uint16_t signed_pair_index[65536];
    float    lut_a[FTQ_LUT_MAX_ENTRIES];
    float    lut_b[FTQ_LUT_MAX_ENTRIES];
    int8_t   lut_a_i8[FTQ_LUT_MAX_ENTRIES];
    int8_t   lut_b_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t lut_entries;
    bool     use_i8_lut;
    float    rms;
    float    max_abs;
};

static void build_state_table(const ftq_internal::PairLutF32 &lut, bool use_i8_lut, StateTable &st) {
    double ss = 0.0;
    float mx = 0.0f;
    st.lut_entries = lut.entries;
    st.use_i8_lut = use_i8_lut;
    for (uint32_t i = 0; i < lut.entries; i++) {
        st.lut_a[i] = lut.a[i];
        st.lut_b[i] = lut.b[i];
        int qa = (int)std::lrintf(lut.a[i] * 64.0f);
        int qb = (int)std::lrintf(lut.b[i] * 64.0f);
        if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
        if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
        st.lut_a_i8[i] = (int8_t)qa;
        st.lut_b_i8[i] = (int8_t)qb;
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
        ss += (double)a * a + (double)b * b;
    }
    st.rms = (float)std::sqrt(ss / 131072.0);
    st.max_abs = mx > 0.0f ? mx : (use_i8_lut ? (127.0f * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 3.2f);
}

/* Snap step size to grid; fine code range clamping is handled in quant_fine_one. */
static inline float snap_int8_fine_delta(float d_dyadic) {
    float d_i8 = d_dyadic * 64.0f;
    int half_step = (int)std::lrintf(d_i8 * 0.5f);
    if (half_step < 1) half_step = 1;
    if (half_step > 63) half_step = 63;
    return (float)(2 * half_step) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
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
        for (uint32_t m = 0; m < M; m++) {
            raw_a[m] = q_at(((double)m + 0.5) / (double)M);
            raw_b[m] = q_at(std::fmod((double)m * phi + 0.5 / (double)M, 1.0));
            if (raw_a[m] > mx) mx = raw_a[m];
            if (raw_b[m] > mx) mx = raw_b[m];
        }
        float inv_q = mx > 0.0f ? (1.5f / mx) : 0.0f;
        uint8_t *p = static_cast<uint8_t *>(lut_out);
        for (uint32_t m = 0; m < M; m++) {
            uint8_t ca = ftq_internal::snap_to_e2m1_dyadic_code(raw_a[m] * inv_q);
            uint8_t cb = ftq_internal::snap_to_e2m1_dyadic_code(raw_b[m] * inv_q);
            if (p) p[m] = (uint8_t)(ca | (cb << 4u));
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
struct BeamCand {
    float cost;
    uint32_t meta; /* (parent_idx << 8) | fresh */
};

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
    BeamCand *cands;   /* 64 * beam (BEAM) */
    float    *w_work;  /* 16 * pc (LDLQ) */
};

template <uint32_t N_PAIRS>
static uint32_t viterbi_exact_pass(const StateTable &st,
                                   const float *y, const float *w_imp,
                                   uint32_t nc, uint32_t fb, float fine_delta,
                                   int32_t start_state, bool record_bp,
                                   WorkerScratch &ws) {
    float *cost  = ws.cost;
    float *ncost = ws.ncost;
    float *gmin  = ws.gmin;
    uint8_t *garg = ws.garg;
    uint8_t *bp   = ws.bp;

    constexpr float INF_COST = std::numeric_limits<float>::infinity();
    if (start_state < 0) {
        for (uint32_t s = 0; s < 65536u; s++) cost[s] = 0.0f;
    } else {
        for (uint32_t s = 0; s < 65536u; s++) cost[s] = INF_COST;
        cost[(uint32_t)start_state] = 0.0f;
    }

    const int Lf = 1 << fb;
    const float fhalf = fb ? (float)(Lf - 1) * 0.5f : 0.0f;
    const float max_f = (float)(Lf - 1);
    const float inv_d = (fb && fine_delta > 0.0f) ? (1.0f / fine_delta) : 0.0f;
    const int half_step = (st.use_i8_lut && fb) ? (int)std::lrintf(fine_delta * 32.0f) : 0;
    const uint32_t M = st.lut_entries;
    const uint16_t *signed_pair_index = st.signed_pair_index;
    float step_err[4u * FTQ_LUT_MAX_ENTRIES];

    uint32_t prev_end = 0;
    for (uint32_t j = 0; j < N_PAIRS; j++) {
        const uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
        const uint32_t f = end_b - prev_end;
        prev_end = end_b;
        const uint32_t G = 1u << (16u - f);
        const uint32_t H = 1u << f;

        for (uint32_t g = 0; g < G; g++) {
            float m = INF_COST;
            uint32_t a = 0;
            for (uint32_t h = 0; h < H; h++) {
                float c = cost[g | (h << (16u - f))];
                if (c < m) { m = c; a = h; }
            }
            gmin[g] = m;
            garg[g] = (uint8_t)a;
        }

        const float y0 = y[2u * j], y1 = y[2u * j + 1u];
        const float w0 = w_imp[2u * j], w1 = w_imp[2u * j + 1u];
        uint8_t *bstep = record_bp ? (bp + (size_t)j * 65536u) : nullptr;

        if (fb == 0u) {
            for (uint32_t m = 0; m < M; m++) {
                float a = st.lut_a[m], b = st.lut_b[m];
                float d0p = a - y0, d0n = -a - y0;
                float d1p = b - y1, d1n = -b - y1;
                float e0p = w0 * d0p * d0p, e0n = w0 * d0n * d0n;
                float e1p = w1 * d1p * d1p, e1n = w1 * d1n * d1n;
                step_err[4u * m + 0u] = e0p + e1p;
                step_err[4u * m + 1u] = e0p + e1n;
                step_err[4u * m + 2u] = e0n + e1p;
                step_err[4u * m + 3u] = e0n + e1n;
            }
        } else {
            for (uint32_t m = 0; m < M; m++) {
                float a = st.lut_a[m], b = st.lut_b[m];
                int qa = st.lut_a_i8[m], qb = st.lut_b_i8[m];
                float r0p = quant_fine_one( a, y0, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut,  qa, half_step, nullptr);
                float r0n = quant_fine_one(-a, y0, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut, -qa, half_step, nullptr);
                float r1p = quant_fine_one( b, y1, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut,  qb, half_step, nullptr);
                float r1n = quant_fine_one(-b, y1, fb, fine_delta, inv_d, fhalf, max_f, st.use_i8_lut, -qb, half_step, nullptr);
                float d0p = r0p - y0, d0n = r0n - y0;
                float d1p = r1p - y1, d1n = r1n - y1;
                float e0p = w0 * d0p * d0p, e0n = w0 * d0n * d0n;
                float e1p = w1 * d1p * d1p, e1n = w1 * d1n * d1n;
                step_err[4u * m + 0u] = e0p + e1p;
                step_err[4u * m + 1u] = e0p + e1n;
                step_err[4u * m + 2u] = e0n + e1p;
                step_err[4u * m + 3u] = e0n + e1n;
            }
        }

        if (bstep) {
            for (uint32_t g = 0; g < G; g++) {
                float m = gmin[g];
                uint8_t a = garg[g];
                uint32_t base = g << f;
                for (uint32_t k = 0; k < H; k++) {
                    uint32_t s = base + k;
                    ncost[s] = m + step_err[signed_pair_index[s]];
                    bstep[s] = a;
                }
            }
        } else {
            for (uint32_t g = 0; g < G; g++) {
                float m = gmin[g];
                uint32_t base = g << f;
                for (uint32_t k = 0; k < H; k++) {
                    uint32_t s = base + k;
                    ncost[s] = m + step_err[signed_pair_index[s]];
                }
            }
        }
        std::swap(cost, ncost);
    }

    if (start_state >= 0) return (uint32_t)start_state;
    uint32_t best_s = 0;
    float best_c = FLT_MAX;
    for (uint32_t s = 0; s < 65536u; s++) {
        if (cost[s] < best_c) { best_c = cost[s]; best_s = s; }
    }
    return best_s;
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
    const float *src, *scales;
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
            sum += weight[i] * diff * diff;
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
    uint32_t ring_s = viterbi_exact_pass<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, -1, false, ws);
    if (target) std::copy_n(ws.cost, 65536u, ws.open_cost);
    viterbi_exact_pass<N_PAIRS>(st, y, w_imp, nc, fb, fine_delta, (int32_t)ring_s, true, ws);

    uint16_t states[N_PAIRS];
    uint32_t cur = ring_s;
    for (int j = (int)N_PAIRS - 1; j >= 0; j--) {
        states[j] = (uint16_t)cur;
        uint32_t end_b = ftq_internal::ftq_pair_end_bit((uint32_t)j, nc);
        uint32_t prev_b = j ? ftq_internal::ftq_pair_end_bit((uint32_t)(j - 1), nc) : 0u;
        uint32_t f = end_b - prev_b;
        uint32_t top = ws.bp[(size_t)j * 65536u + cur];
        cur = (cur >> f) | (top << (16u - f));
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

    uint16_t *cur_st = ws.cur_st;
    uint16_t *nxt_st = ws.nxt_st;
    float    *cur_co = ws.cur_co;
    float    *nxt_co = ws.nxt_co;
    uint32_t *hist   = ws.hist;
    BeamCand *cands  = ws.cands;

    uint32_t nb = 1u;
    cur_st[0] = ring_s;
    cur_co[0] = 0.0f;

    uint32_t prev_end = 0;
    for (uint32_t j = 0; j < N_PAIRS; j++) {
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

        size_t ncands = 0u;
        for (uint32_t b = 0; b < nb; b++) {
            uint32_t base = ((uint32_t)cur_st[b] << f) & 0xFFFFu;
            float bc = cur_co[b];
            uint32_t sub = 0u;
            do {
                uint32_t h = fval | sub;
                uint32_t s = base | h;
                uint16_t pair_index = st.signed_pair_index[s];
                uint32_t m = pair_index >> 2;
                int q0 = (pair_index & 2u) ? -st.lut_a_i8[m] : st.lut_a_i8[m];
                int q1 = (pair_index & 1u) ? -st.lut_b_i8[m] : st.lut_b_i8[m];
                float r0 = quant_fine_one(st.v0[s], y0, fb, fine_delta, inv_d, fhalf, max_f,
                                          st.use_i8_lut, q0, half_step, nullptr);
                float r1 = quant_fine_one(st.v1[s], y1, fb, fine_delta, inv_d, fhalf, max_f,
                                          st.use_i8_lut, q1, half_step, nullptr);
                float d0 = r0 - y0, d1 = r1 - y1;
                cands[ncands++] = { bc + w0 * d0 * d0 + w1 * d1 * d1, (b << 8) | h };
                sub = (sub - free_m) & free_m;
            } while (sub != 0u);
        }
        uint32_t keep = (uint32_t)(ncands < beam ? ncands : beam);
        if (ncands > keep) {
            std::nth_element(cands, cands + keep, cands + ncands,
                             [](const BeamCand &a, const BeamCand &b) { return a.cost < b.cost; });
        }
        for (uint32_t i = 0; i < keep; i++) {
            uint32_t p = cands[i].meta >> 8;
            uint32_t h = cands[i].meta & 0xFFu;
            nxt_st[i] = (uint16_t)(((cur_st[p] << f) | h) & 0xFFFFu);
            nxt_co[i] = cands[i].cost;
            hist[(size_t)j * beam + i] = cands[i].meta;
        }
        nb = keep;
        std::swap(cur_st, nxt_st);
        std::swap(cur_co, nxt_co);
    }

    uint32_t bi = 0;
    for (uint32_t i = 1u; i < nb; i++) if (cur_co[i] < cur_co[bi]) bi = i;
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
    size_t per_worker_bytes;
    uint32_t n_workers;
    uint32_t beam;
    bool keep_initial_scales;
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
                                128u * sizeof(uint32_t) + 64u * sizeof(BeamCand)) + 4096u;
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
        align64(); ws.cands  = reinterpret_cast<BeamCand *>(p); p += (size_t)64u * beam * sizeof(BeamCand);
    }
    if (has_ldlq) {
        align64(); ws.w_work = reinterpret_cast<float *>(p);
    }
    return ws;
}

static void encode_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<EncodeCtx *>(vctx);
    uint32_t wid = (worker_id < c->n_workers) ? worker_id : (worker_id % c->n_workers);
    WorkerScratch ws = bind_worker_scratch(c->worker_ws_base + (size_t)wid * c->per_worker_bytes,
                                           c->opts->quality, c->beam, c->pc, c->U_ldlq != nullptr);
    const uint32_t iters = c->opts->refine_iters ? c->opts->refine_iters : FTQ_DEFAULT_REFINE_ITERS;
    const uint32_t tile_rows_block = c->row_tile ? 1u : FTQ_TILE_DIM;
    const uint32_t tile_cols_block = c->row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM;

    for (uint32_t tr = begin; tr < end; tr++) {
        uint32_t row0 = tr * tile_rows_block;
        uint16_t rq = c->tile_row_rates_q3 ? c->tile_row_rates_q3[tr] : c->fmt->rate_q3;
        ftq_rate_spec rs{};
        ftq_rate_info(rq, &rs);
        const uint64_t tile_bytes = c->row_tile ? (2ull * uint64_t(rq)) : uint64_t(rs.tile_bytes);

        float def_delta = rs.default_delta;
        if (c->st->use_i8_lut && rs.fine_bits > 0u) {
            def_delta = snap_int8_fine_delta(rs.default_delta * c->st->rms);
        }
        float delta = (c->fmt->fine_delta > 0.0f)
                    ? (c->st->use_i8_lut && rs.fine_bits > 0u ? snap_int8_fine_delta(c->fmt->fine_delta) : c->fmt->fine_delta)
                    : def_delta;
        uint8_t *tr_payload = c->payload + c->tile_row_byte_offsets[tr];

        if (!c->keep_initial_scales) {
            bool unrotated = (c->fmt->flags & FTQ_FLAG_ROT_BOTH_128) == 0u;
            float max_span = c->st->max_abs + (rs.fine_bits ? 0.5f * (float)((1u << rs.fine_bits) - 1u) * delta : 0.0f);
            for (uint32_t r = 0; r < tile_rows_block; r++) {
                if (c->unrotated_rows && (row0 + r >= c->fmt->rows)) {
                    c->row_scales[row0 + r] = 0.0f;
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
                float rms = (wsum > 0.0) ? (float)std::sqrt(s2 / wsum) : 0.0f;
                float sc = (c->st->rms > 0.0f) ? (rms / c->st->rms) : rms;
                if (unrotated && amax > 2.0f * max_span * sc && max_span > 0.0f) {
                    sc = amax / (1.5f * max_span);
                }
                if (c->fmt->scale_kind == FTQ_SCALE_FP16) {
                    if (sc > 65504.0f) sc = 65504.0f;
                    sc = ftq_internal::fp16_to_fp32(ftq_internal::fp32_to_fp16(sc));
                }
                c->row_scales[row0 + r] = sc;
            }
        }

        for (uint32_t it = 0; it < iters; it++) {
            if (c->U_ldlq) {
                std::memcpy(ws.w_work, c->stored_weights + (size_t)row0 * c->pc, (size_t)tile_rows_block * c->pc * sizeof(float));
            }
            double row_num[16] = {0}, row_den[16] = {0};
            double dnum = 0.0, dden = 0.0;

            for (uint32_t pos = 0; pos < c->tiles_per_row; pos++) {
                uint32_t tc = c->tile_col_order ? c->tile_col_order[pos] : pos;
                float y[256], wimp[256], recon[256];
                for (uint32_t r = 0; r < tile_rows_block; r++) {
                    bool row_pad = c->unrotated_rows && (row0 + r >= c->fmt->rows);
                    float sc = c->row_scales[row0 + r];
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    const float *src_r = c->U_ldlq ? (ws.w_work + (size_t)r * c->pc)
                                                   : (c->stored_weights + (size_t)(row0 + r) * c->pc);
                    for (uint32_t col = 0; col < tile_cols_block; col++) {
                        uint32_t gc = tc * tile_cols_block + col;
                        y[r * tile_cols_block + col] = row_pad ? 0.0f : (src_r[gc] * inv_sc);
                        wimp[r * tile_cols_block + col] = row_pad ? 0.0f : (c->col_imp ? c->col_imp[gc] : 1.0f);
                    }
                }
                uint8_t *tile_out = (it + 1u == iters) ? (tr_payload + (size_t)tc * tile_bytes) : nullptr;
                // Auto-fit static fine deltas trigger a separate locked encode.
                // Spend the budget only once, on the pass retained by the caller.
                const bool refit = !(c->fmt->flags & FTQ_FLAG_VAR_RATE) && rs.fine_bits && !c->fmt->fine_delta;
                ClosureTarget target{};
                if (ws.open_cost && tile_out && !refit) {
                    target.budget = ftq_internal::closure_budget(c->opts->quality);
                    target.stride = c->pc;
                    const uint32_t col = tc * tile_cols_block;
                    const uint32_t cols = c->fmt->flags & FTQ_FLAG_ROT_IN_128 ? c->pc : c->fmt->cols;
                    target.cols = cols > col ? std::min(tile_cols_block, cols - col) : 0u;
                    target.src = (c->U_ldlq ? ws.w_work : c->stored_weights + (size_t)row0 * c->pc) + col;
                    target.scales = c->row_scales + row0;
                }
                const ClosureTarget *search = target.budget && target.cols ? &target : nullptr;
                if (c->row_tile) {
                    if (ws.cost) {
                        viterbi_exact_tile_impl<64u>(*c->st, y, wimp, rs.nc, rs.fine_bits, delta,
                                                     ws, tile_out, recon, &dnum, &dden, search);
                    } else {
                        viterbi_beam_tile_impl<64u>(*c->st, y, wimp, rs.nc, rs.fine_bits, delta,
                                                    c->beam, ws, tile_out, recon, &dnum, &dden);
                    }
                } else {
                    if (ws.cost) {
                        viterbi_exact_tile_impl<128u>(*c->st, y, wimp, rs.nc, rs.fine_bits, delta,
                                                      ws, tile_out, recon, &dnum, &dden, search);
                    } else {
                        viterbi_beam_tile_impl<128u>(*c->st, y, wimp, rs.nc, rs.fine_bits, delta,
                                                     c->beam, ws, tile_out, recon, &dnum, &dden);
                    }
                }

                /* Block-LDLQ error feedback to future tile columns in tile_col_order using RAW error (W_orig - W_hat) * U[j, k] */
                if (c->U_ldlq && pos + 1u < c->tiles_per_row) {
                    for (uint32_t r = 0; r < tile_rows_block; r++) {
                        float sc = c->row_scales[row0 + r];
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

                for (uint32_t r = 0; r < tile_rows_block; r++) {
                    if (c->unrotated_rows && (row0 + r >= c->fmt->rows)) continue;
                    const float *orig_r = c->U_ldlq ? (ws.w_work + (size_t)r * c->pc)
                                                    : (c->stored_weights + (size_t)(row0 + r) * c->pc);
                    for (uint32_t col = 0; col < tile_cols_block; col++) {
                        uint32_t gc = tc * tile_cols_block + col;
                        double wi = c->col_imp ? (double)c->col_imp[gc] : 1.0;
                        if (wi == 0.0) continue;
                        double q = (double)recon[r * tile_cols_block + col];
                        row_num[r] += wi * q * (double)orig_r[gc];
                        row_den[r] += wi * q * q;
                    }
                }
            }

            if (it + 1u < iters) {
                for (uint32_t r = 0; r < tile_rows_block; r++) {
                    if (row_den[r] > 1e-18 && row_num[r] > 0.0) {
                        float sc = (float)(row_num[r] / row_den[r]);
                        if (c->fmt->scale_kind == FTQ_SCALE_FP16) {
                            if (sc > 65504.0f) sc = 65504.0f;
                            sc = ftq_internal::fp16_to_fp32(ftq_internal::fp32_to_fp16(sc));
                        }
                        if (sc > 0.0f && std::isfinite(sc)) c->row_scales[row0 + r] = sc;
                    }
                }
                if (rs.fine_bits > 0u && c->fmt->fine_delta == 0.0f && dden > 1e-12 && dnum > 0.0) {
                    float new_d = (float)(dnum / dden);
                    float lo_d = 0.50f * def_delta;
                    float hi_d = 2.00f * def_delta;
                    if (new_d < lo_d) new_d = lo_d;
                    if (new_d > hi_d) new_d = hi_d;
                    delta = c->st->use_i8_lut ? snap_int8_fine_delta(new_d) : new_d;
                }
            }
        }
        c->tile_row_fine_deltas[tr] = rs.fine_bits ? delta : 0.0f;
    }
}

} // namespace

extern "C" {

FTQ_API ftq_status ftq_encode_f32(const ftq_format *fmt, const ftq_encode_opts *opts_in,
                                  const float *src, ptrdiff_t src_row_stride_bytes,
                                  ftq_encode_out *out, const ftq_exec *exec) {
    if (fmt && (fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u) return FTQ_ERROR_UNSUPPORTED;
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
    StateTable *st_tab = nullptr;
    ftq_status ret = FTQ_OK;

    auto cleanup = [&]() {
        std::free(col_imp);
        std::free(U_ldlq);
        std::free(tile_col_order);
        std::free(row_scales);
        std::free(tile_row_byte_offsets);
        std::free(tile_row_fine_deltas);
        std::free(st_tab);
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
    st_tab      = static_cast<StateTable *>(std::malloc(sizeof(StateTable)));
    if (!row_scales || !tile_row_byte_offsets || !tile_row_fine_deltas || !st_tab) { cleanup(); return FTQ_ERROR_OUT_OF_MEMORY; }

    const uint32_t valid_r = rot_out ? pr : fmt->rows;
    const uint32_t valid_c = rot_in  ? pc : fmt->cols;
    for (uint32_t r = 0; r < valid_r; r++) {
        double s2 = 0.0;
        const float *wr = stored_weights + (size_t)r * pc;
        for (uint32_t c = 0; c < valid_c; c++) s2 += (double)wr[c] * wr[c];
        row_scales[r] = (float)std::sqrt(s2 / (double)valid_c);
    }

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

    const bool use_i8_lut = ftq_internal::is_lut_dyadic_i8_grid(fmt->lut_kind);
    build_state_table(lut_f32, use_i8_lut, *st_tab);

    uint64_t acc_off = 0;
    for (uint32_t tr = 0; tr < tile_rows; tr++) {
        tile_row_byte_offsets[tr] = acc_off;
        uint16_t rq = (fmt->flags & FTQ_FLAG_VAR_RATE) ? (opts.row_rates_q3 ? opts.row_rates_q3[tr] : fmt->rate_q3) : fmt->rate_q3;
        acc_off += (uint64_t)tiles_per_row * (row_tile ? 2ull : 4ull) * (uint64_t)rq;
    }

    EncodeCtx ectx{};
    ectx.fmt = fmt;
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
    ectx.per_worker_bytes = per_worker;
    ectx.n_workers = n_workers;
    ectx.beam = (opts.quality == FTQ_QUALITY_FAST) ? 512u : 2048u;
    ectx.keep_initial_scales = false;
    ectx.unrotated_rows = !rot_out && !row_tile;
    ectx.row_tile = row_tile;

    if (exec && exec->pfor && tile_rows > 1u) {
        exec->pfor(exec->pfor_ctx, encode_tile_row_task, &ectx, tile_rows);
    } else {
        encode_tile_row_task(&ectx, 0u, tile_rows, 0u);
    }

    /* For static rate with fine_bits > 0, reconcile one consistent tensor fine_delta */
    ftq_rate_spec rs_nom{};
    ftq_rate_info(fmt->rate_q3, &rs_nom);
    float final_delta = (fmt->fine_delta > 0.0f)
                      ? (use_i8_lut && rs_nom.fine_bits > 0u ? snap_int8_fine_delta(fmt->fine_delta) : fmt->fine_delta)
                      : (use_i8_lut && rs_nom.fine_bits > 0u ? snap_int8_fine_delta(rs_nom.default_delta * st_tab->rms) : rs_nom.default_delta);
    if (!(fmt->flags & FTQ_FLAG_VAR_RATE) && rs_nom.fine_bits > 0u && fmt->fine_delta == 0.0f) {
        double dsum = 0.0;
        for (uint32_t tr = 0; tr < tile_rows; tr++) dsum += tile_row_fine_deltas[tr];
        final_delta = (float)(dsum / (double)tile_rows);
        if (use_i8_lut) final_delta = snap_int8_fine_delta(final_delta);
        ftq_format fmt_locked = *fmt;
        fmt_locked.fine_delta = final_delta;
        ftq_encode_opts opts_final = opts;
        opts_final.refine_iters = 1u;
        ectx.fmt = &fmt_locked;
        ectx.opts = &opts_final;
        ectx.keep_initial_scales = true;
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
