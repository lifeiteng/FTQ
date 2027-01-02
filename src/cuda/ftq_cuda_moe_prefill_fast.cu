// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_moe_prefill_fast.cuh"
#include "ftq_cuda_gemv_rates.cuh"

namespace ftq_cuda_internal {
namespace {

using PfTile = MoePrefillFastTile;

/* ---------- cp.async primitives (synchronous 16-byte copies below sm_80) ---------- */

__device__ __forceinline__ bool pf_aligned16(const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ void pf_copy16(void *smem_dst, const void *gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(gmem_src);
#endif
}

__device__ __forceinline__ void pf_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pf_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pf_zero16(void *smem_dst) {
    *reinterpret_cast<uint4 *>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
}

/* ---------- Epilogue helpers (bit-identical to the unfused GEMM + MoE epilogue route) ---------- */

struct PfGluDev {
    uint32_t glu_op;
    float alpha, limit;
    uint32_t bias_kind, gate_bias_kind;
    const float *bias;
    const float *gate_bias;
    ptrdiff_t bias_row_s, gate_bias_row_s;
    const int32_t *d_ids;
    ptrdiff_t ids_slot_s, ids_tok_s;
    unsigned out_tr;
    bool swapped;
};

__device__ __forceinline__ float pf_apply_glu(uint32_t glu_op, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g * (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f)) * u;
        case FTQ_GLU_SWIGLU_OAI: {
            float a = (alpha != 0.0f) ? alpha : 1.702f;
            float lim = (limit != 0.0f) ? limit : 7.0f;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return (g / (1.0f + expf(-g * a))) * (1.0f + u);
        }
        case FTQ_GLU_SWIGLU_CLAMP: {
            float lim = (limit != 0.0f) ? limit : 7.0f;
            g = fminf(g, lim);
            u = fmaxf(fminf(u, lim), -lim);
            return (g / (1.0f + expf(-g))) * u;
        }
        case FTQ_GLU_SITU: {
            float act = (alpha * tanhf(g * (1.0f / alpha))) * (1.0f / (1.0f + expf(-g)));
            float lin = (limit > 0.0f) ? (limit * tanhf(u * (1.0f / limit))) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

__device__ __forceinline__ float pf_bias(uint32_t kind, const float *b, ptrdiff_t row_s, int32_t raw_id, unsigned row) {
    if (kind == FTQ_BIAS_BCAST) return b[row];
    if (kind == FTQ_BIAS_EXPERT) return b[ptrdiff_t(raw_id) * row_s + ptrdiff_t(row)];
    return 0.0f;
}

/* acc * (1/64) * ws * xs + bias with explicit non-FTZ rounding: matches "GEMM store, then epilogue add". */
__device__ __forceinline__ float pf_glu_out(const PfGluDev &glu, float acc_g, float ws_g, float acc_u, float ws_u,
                                            float xs, int32_t raw_id, unsigned row) {
    const float g = add_ieee(scale_w8a8_acc(acc_g, ws_g, xs),
                             pf_bias(glu.gate_bias_kind, glu.gate_bias, glu.gate_bias_row_s, raw_id, row));
    const float u = add_ieee(scale_w8a8_acc(acc_u, ws_u, xs),
                             pf_bias(glu.bias_kind, glu.bias, glu.bias_row_s, raw_id, row));
    return pf_apply_glu(glu.glu_op, g, u, glu.alpha, glu.limit);
}

__device__ __forceinline__ size_t pf_x_row(uint32_t pos, uint32_t p, uint32_t top_k, uint32_t n_x_slots, bool sorted) {
    if (sorted) return size_t(pos);
    const uint32_t t = p / top_k;
    const uint32_t s = p - t * top_k;
    return size_t(t) * n_x_slots + size_t(s % n_x_slots);
}

/* Per-pair metadata shared by both kernels: y destination, routing raw id (EXPERT bias). */
__device__ __forceinline__ void pf_pair_meta(uint32_t p, uint32_t top_k, const PfGluDev &glu, float *d_y,
                                             ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *&y_ptr, int32_t &raw_id) {
    const uint32_t t = p / top_k;
    const uint32_t s = p - t * top_k;
    y_ptr = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
    raw_id = glu.d_ids ? glu.d_ids[ptrdiff_t(t) * glu.ids_tok_s + ptrdiff_t(s) * glu.ids_slot_s] : 0;
}

/* ---------- Register-only W8A8 fine-bit decode ---------- */

/* Wide-signed addition of coarse int8x4 and FB=1/2 fine residuals, clamped to [-127, 127]. */
struct PfRowW8 {
    const uint32_t *words;
    unsigned nc, n_coarse, fb, tw;
    int fine_base, fine_step;
    uint32_t f_neg1_4, f_xor1_4, f_neg2_4, f_xor2_4;
    bool fine_i8_ok;
};

template<int FB>
__device__ __forceinline__ uint32_t pf_add_fine_sat127(
    uint32_t c_i8x4, FineRowWords fr, unsigned t, const PfRowW8 &rd, const uint32_t *sm_fine4 = nullptr) {
    static_assert(FB == 1 || FB == 2, "register fine-bit arithmetic covers FB 1 and 2");
    const unsigned bits = (FB == 1) ? ((fr.one >> (4u * t)) & 15u) : ((fr.two >> (8u * t)) & 0xFFu);
    if (rd.fine_i8_ok) {
        uint32_t fine;
        if constexpr (FB == 1) {
            const uint32_t m = ((bits * 0x00204081u) & 0x01010101u) * 255u;
            fine = rd.f_neg1_4 ^ (m & rd.f_xor1_4);
        } else if (sm_fine4 != nullptr) {
            fine = sm_fine4[bits];
        } else {
            const uint32_t m0 = (((bits & 0x55u) * 0x00041041u) & 0x01010101u) * 255u;
            const uint32_t m1 = ((((bits >> 1) & 0x55u) * 0x00041041u) & 0x01010101u) * 255u;
            const uint32_t f0 = rd.f_neg1_4 ^ (m0 & rd.f_xor1_4);
            const uint32_t f1 = rd.f_neg2_4 ^ (m1 & rd.f_xor2_4);
            fine = __vaddss4(f1, f0);
        }
        return __vmaxs4(__vaddss4(c_i8x4, fine), 0x81818181u);
    }
    const unsigned mask = (FB == 1) ? 1u : 3u;
    const unsigned shift = unsigned(FB);
    int a0 = max(-127, min(127, int(int8_t(c_i8x4 & 0xFFu))         + rd.fine_base + int((bits >> (0u * shift)) & mask) * rd.fine_step));
    int a1 = max(-127, min(127, int(int8_t((c_i8x4 >> 8) & 0xFFu))  + rd.fine_base + int((bits >> (1u * shift)) & mask) * rd.fine_step));
    int a2 = max(-127, min(127, int(int8_t((c_i8x4 >> 16) & 0xFFu)) + rd.fine_base + int((bits >> (2u * shift)) & mask) * rd.fine_step));
    int a3 = max(-127, min(127, int(int8_t(c_i8x4 >> 24))           + rd.fine_base + int((bits >> (3u * shift)) & mask) * rd.fine_step));
    return uint32_t(uint8_t(int8_t(a0))) |
           (uint32_t(uint8_t(int8_t(a1))) << 8) |
           (uint32_t(uint8_t(int8_t(a2))) << 16) |
           (uint32_t(uint8_t(int8_t(a3))) << 24);
}

template<int NC, int FB>
__device__ __forceinline__ PfRowW8 pf_make_row_w8(const Weights &w, unsigned tr) {
    PfRowW8 r{};
    size_t off = 0u;
    float delta = 0.0f;
    if constexpr (NC > 0 && FB >= 0) {
        r.nc = unsigned(NC);
        r.fb = unsigned(FB);
        r.tw = unsigned(NC / 2 + 8 * FB);
        off = size_t(tr) * w.tile_row_pitch_bytes;
        delta = w.fixed.fine_delta;
    } else {
        const TileRowRate rate = tile_row_rate(w, tr);
        r.nc = rate.nc;
        r.fb = (FB >= 0) ? unsigned(FB) : rate.fine_bits;
        r.tw = rate.tile_bytes / 4u;
        off = rate.byte_offset;
        delta = rate.fine_delta;
    }
    r.n_coarse = r.nc >> 1;
    const int hs = r.fb ? __float2int_rn(delta * 32.0f) : 0;
    const int lf_m1 = r.fb ? int((1u << r.fb) - 1u) : 0;
    r.fine_base = -lf_m1 * hs;
    r.fine_step = 2 * hs;
    const int abs_hs = (hs >= 0) ? hs : -hs;
    r.fine_i8_ok = (r.fb == 1u || r.fb == 2u) && (abs_hs * lf_m1 <= 127);
    if (r.fine_i8_ok) {
        auto splat4 = [](int v) -> uint32_t {
            return uint32_t(uint8_t(int8_t(v))) * 0x01010101u;
        };
        const uint32_t p1 = splat4(hs), n1 = splat4(-hs);
        r.f_neg1_4 = n1;
        r.f_xor1_4 = p1 ^ n1;
        if (r.fb == 2u) {
            const uint32_t p2 = splat4(2 * hs), n2 = splat4(-2 * hs);
            r.f_neg2_4 = n2;
            r.f_xor2_4 = p2 ^ n2;
        }
    }
    r.words = reinterpret_cast<const uint32_t *>(w.payload + off);
    return r;
}

/* Rows gid / gid + 8, columns 4t..4t+3 of one tile -> two packed int8x4 MMA A registers. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_rows(uint32_t w_lane, const PfRowW8 &rd, FineRowWords fr0, FineRowWords fr1,
                                           const uint16_t *lut, unsigned lut_shift, unsigned lut_mask,
                                           unsigned gid, unsigned t, uint32_t &o0, uint32_t &o1,
                                           const uint32_t *sm_fine4 = nullptr) {
    unsigned s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
    extract_state_pair_warp_t<NC>(w_lane, rd.nc, rd.n_coarse, 8u * gid + 2u * t, s0_lo, s0_hi);
    extract_state_pair_warp_t<NC>(w_lane, rd.nc, rd.n_coarse, 8u * (gid + 8u) + 2u * t, s1_lo, s1_hi);
    if constexpr (FB >= 0 && FB <= 2) {
        auto lk = [&](unsigned s) -> uint32_t {
            const uint32_t h = s * 0x61C88647u;
            const unsigned idx = (h >> lut_shift) & lut_mask;
            const unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
            return uint32_t(lut[(idx << 2) | sg]);
        };
        const uint32_t c0 = lk(s0_lo) | (lk(s0_hi) << 16);
        const uint32_t c1 = lk(s1_lo) | (lk(s1_hi) << 16);
        if constexpr (FB == 0) {
            (void)fr0; (void)fr1; (void)sm_fine4;
            o0 = c0;
            o1 = c1;
        } else {
            o0 = pf_add_fine_sat127<FB>(c0, fr0, t, rd, sm_fine4);
            o1 = pf_add_fine_sat127<FB>(c1, fr1, t, rd, sm_fine4);
        }
    } else {
        /* FB 3..6 and dynamic FB: already register-only in the shared helper. */
        const uint16_t p0_lo = decode_mma_i8_pair_fast_u16<FB>(lut, s0_lo, fr0, rd.fb, 2u * t,      lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        const uint16_t p0_hi = decode_mma_i8_pair_fast_u16<FB>(lut, s0_hi, fr0, rd.fb, 2u * t + 1u, lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        const uint16_t p1_lo = decode_mma_i8_pair_fast_u16<FB>(lut, s1_lo, fr1, rd.fb, 2u * t,      lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        const uint16_t p1_hi = decode_mma_i8_pair_fast_u16<FB>(lut, s1_hi, fr1, rd.fb, 2u * t + 1u, lut_shift, lut_mask, rd.fine_base, rd.fine_step);
        o0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
        o1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);
    }
}

/* Coalesced 2-tile sweep (tc2, tc2 + 1) for static (NC, FB) whose tile pair fits 3 warp loads. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_pair_2x(const uint32_t *w0, const PfRowW8 &rd, const uint16_t *lut,
                                              unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                              unsigned t, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
                                              const uint32_t *sm_fine4 = nullptr) {
    constexpr unsigned N_C = unsigned(NC >> 1);
    constexpr unsigned TW = N_C + 8u * unsigned(FB);
    constexpr unsigned TW2 = TW * 2u;
    static_assert(TW2 <= 96u, "tile pair exceeds the 3-load register sweep");
    const uint32_t v0 = (TW2 >= 32u || lane < TW2) ? w0[lane] : 0u;
    uint32_t v1 = 0u, v2 = 0u;
    if constexpr (TW2 > 32u) v1 = (TW2 >= 64u || (32u + lane) < TW2) ? w0[32u + lane] : 0u;
    if constexpr (TW2 > 64u) v2 = ((64u + lane) < TW2) ? w0[64u + lane] : 0u;
    auto fetch_span = [&](auto lo_tag, auto hi_tag, unsigned idx) -> uint32_t {
        constexpr unsigned LO = decltype(lo_tag)::value;
        constexpr unsigned HI = decltype(hi_tag)::value;
        constexpr unsigned B0 = LO >> 5;
        constexpr unsigned B1 = (HI - 1u) >> 5;
        if constexpr (B0 == B1) {
            if constexpr (B0 == 0u) return __shfl_sync(full, v0, idx & 31u);
            else if constexpr (B0 == 1u) return __shfl_sync(full, v1, idx & 31u);
            else return __shfl_sync(full, v2, idx & 31u);
        } else if constexpr (B0 == 0u && B1 == 1u) {
            const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
            const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
            return (idx < 32u) ? r0 : r1;
        } else if constexpr (B0 == 1u && B1 == 2u) {
            const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
            const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
            return (idx < 64u) ? r1 : r2;
        } else {
            const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
            const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
            const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
            return (idx < 32u) ? r0 : ((idx < 64u) ? r1 : r2);
        }
    };
    auto tile = [&](auto f_base_tag, uint32_t w_lane, uint32_t &o0, uint32_t &o1) {
        constexpr unsigned F_BASE = decltype(f_base_tag)::value;
        constexpr unsigned F2_BASE = F_BASE + ((FB & 4) ? 32u : 0u);
        [[maybe_unused]] constexpr unsigned F1_BASE = F2_BASE + ((FB & 2) ? 16u : 0u);
        FineRowWords fr0{}, fr1{};
        if constexpr (FB != 0) {
            if constexpr ((FB & 4) != 0) {
                const unsigned hi = (t >= 2u) ? 16u : 0u;
                fr0.lh_lo = fetch_span(
                    std::integral_constant<unsigned, F_BASE>{},
                    std::integral_constant<unsigned, F_BASE + 24u>{}, F_BASE + hi + gid);
                fr1.lh_lo = fetch_span(
                    std::integral_constant<unsigned, F_BASE + 8u>{},
                    std::integral_constant<unsigned, F_BASE + 32u>{}, F_BASE + hi + 8u + gid);
            }
            if constexpr ((FB & 2) != 0) {
                fr0.two = fetch_span(
                    std::integral_constant<unsigned, F2_BASE>{},
                    std::integral_constant<unsigned, F2_BASE + 8u>{}, F2_BASE + gid);
                fr1.two = fetch_span(
                    std::integral_constant<unsigned, F2_BASE + 8u>{},
                    std::integral_constant<unsigned, F2_BASE + 16u>{}, F2_BASE + 8u + gid);
            }
            if constexpr ((FB & 1) != 0) {
                const unsigned sh = (gid & 1u) * 16u;
                fr0.one = (fetch_span(
                    std::integral_constant<unsigned, F1_BASE>{},
                    std::integral_constant<unsigned, F1_BASE + 4u>{}, F1_BASE + (gid >> 1)) >> sh) & 0xffffu;
                fr1.one = (fetch_span(
                    std::integral_constant<unsigned, F1_BASE + 4u>{},
                    std::integral_constant<unsigned, F1_BASE + 8u>{}, F1_BASE + ((gid + 8u) >> 1)) >> sh) & 0xffffu;
            }
        }
        pf_w8_rows<NC, FB>(w_lane, rd, fr0, fr1, lut, lut_shift, lut_mask, gid, t, o0, o1, sm_fine4);
    };
    tile(std::integral_constant<unsigned, N_C>{}, v0, a0, a1);
    const uint32_t w_lane1 = (TW == 32u && N_C <= 32u) ? v1 : fetch_span(
        std::integral_constant<unsigned, TW>{}, std::integral_constant<unsigned, TW + N_C>{}, min(TW + lane, TW + N_C - 1u));
    tile(std::integral_constant<unsigned, TW + N_C>{}, w_lane1, a2, a3);
}

/* Single-tile decode (odd tail tile, wide static rates, and dynamic rates). */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_tile(const uint32_t *words, const PfRowW8 &rd, const uint16_t *lut,
                                           unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                           unsigned t, uint32_t &o0, uint32_t &o1, const uint32_t *sm_fine4 = nullptr) {
    const uint32_t w_lane = load_coarse_word_warp_t<NC>(words, rd.n_coarse, lane);
    FineRowWords fr0{}, fr1{};
    if constexpr (FB != 0) {
        if (rd.fb != 0u) {
            const FineWarpWords fw = load_fine_warp_t<FB>(words + rd.n_coarse, rd.fb, lane);
            fr0 = load_fine_row_warp_t<FB, false>(fw, rd.fb, gid, t >= 2u);
            fr1 = load_fine_row_warp_t<FB, false>(fw, rd.fb, gid + 8u, t >= 2u);
        }
    }
    pf_w8_rows<NC, FB>(w_lane, rd, fr0, fr1, lut, lut_shift, lut_mask, gid, t, o0, o1, sm_fine4);
}

/* One m16n8k32 A fragment = FTQ tiles (tc2, tc2 + 1) of a 16-row tile row. */
template<int NC, int FB>
__device__ __forceinline__ void pf_w8_k32(const PfRowW8 &rd, unsigned tc2, unsigned tiles, const uint16_t *lut,
                                          unsigned lut_shift, unsigned lut_mask, unsigned lane, unsigned gid,
                                          unsigned t, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3,
                                          const uint32_t *sm_fine4 = nullptr) {
    const uint32_t *w0 = rd.words + size_t(tc2) * rd.tw;
    const bool two = (tc2 + 1u < tiles);
    if constexpr (NC > 0 && FB >= 0 && (2 * (NC / 2 + 8 * FB)) <= 96) {
        if (two) {
            if constexpr (NC == 32 && FB == 0) {
                decode_w8_tile_pair_2x_nc32_fb0(w0, lut, lut_shift, lut_mask, lane, gid, t, a0, a1, a2, a3);
            } else {
                pf_w8_pair_2x<NC, FB>(w0, rd, lut, lut_shift, lut_mask, lane, gid, t, a0, a1, a2, a3, sm_fine4);
            }
            return;
        }
    }
    pf_w8_tile<NC, FB>(w0, rd, lut, lut_shift, lut_mask, lane, gid, t, a0, a1, sm_fine4);
    if (two) {
        pf_w8_tile<NC, FB>(w0 + rd.tw, rd, lut, lut_shift, lut_mask, lane, gid, t, a2, a3, sm_fine4);
    } else {
        a2 = 0u;
        a3 = 0u;
    }
}

/* ---------- Kernel: grouped W8A8 MMA (plain or packed gate/up + GLU) ---------- */

/*
 * grid = (tiles of bucket 0, ceil(tile_rows / 8)); 8 warps, one 16-row tile row per warp.
 * PackedGlu: tile_rows = out_tr = (rows / 2) / 16; each warp accumulates gate row tr_g and up row tr_u
 * against the same activation tile and applies bias + GLU in registers.
 * sm_b holds K_STEP = 64 int8 per activation row = 4 x 16-byte chunks; chunk q of row m is stored at
 * chunk q ^ ((m >> 1) & 3): two 64-byte rows share the 32 banks, so this XOR keeps both the 16-byte
 * cp.async stores and the per-lane MMA fragment reads conflict-free.
 */
template<int NC, int FB, int M_TILE, bool PackedGlu>
__global__ void __launch_bounds__(256, 2) moe_grouped_w8a8_mma_fast_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr,
    const PfTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned rows, PfGluDev glu) {
    static_assert(M_TILE == 32 || M_TILE == 64 || (M_TILE == 128 && !PackedGlu));
    constexpr int N_CHUNKS = M_TILE / 8;
    alignas(16) __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    alignas(16) __shared__ uint32_t sm_fine4[(NC > 0 && FB == 2) ? 256 : 1];
    alignas(16) __shared__ uint32_t sm_b[2][M_TILE][16];
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];
    __shared__ int32_t sm_raw_ids[PackedGlu ? M_TILE : 1];

    if (blockIdx.x >= d_bucket_count[0]) return;
    const PfTile td = d_tiles[d_bucket_begin[0] + blockIdx.x];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned ny = PackedGlu ? glu.out_tr * 16u : (d_y_rot ? d_expert_pr[td.slot] : rows);
    const unsigned total_yc = PackedGlu
        ? (glu.out_tr / WARPS + ((glu.out_tr % WARPS) != 0u ? 1u : 0u))
        : (ny / 128u + ((ny % 128u) != 0u ? 1u : 0u));
    if (blockIdx.y >= total_yc) return;
    const Weights w = d_experts[td.slot];

    // A second 64-row stripe reuses the same decoded weight fragments.
    // Resolve the sorted routing indices once, outside the K loop.
    constexpr unsigned stripes = (M_TILE + 63) / 64;
    const unsigned b_q = tid & 3u;
    const int8_t *sources[stripes]{};
    #pragma unroll
    for (unsigned j = 0; j < stripes; ++j) {
        const unsigned row = (tid >> 2) + 64u * j;
        if (row < td.count) {
            const uint32_t pos = td.pair_begin + row;
            sources[j] = q_x + pf_x_row(pos, d_pair_ids[pos], top_k, n_x_slots, x_is_sorted) * k_pad32 + b_q * 16u;
        }
    }
    auto load_b = [&](unsigned stage, unsigned k0) {
        #pragma unroll
        for (unsigned j = 0; j < stripes; ++j) {
            const unsigned b_row = (tid >> 2) + 64u * j;
            if (b_row >= unsigned(M_TILE)) continue;
            const bool b_live = sources[j] != nullptr;
            uint32_t *dst = &sm_b[stage][b_row][(b_q ^ ((b_row >> 1) & 3u)) * 4u];
            const int8_t *src = b_live ? sources[j] + k0 : nullptr;
            const bool in_k = (k0 + b_q * 16u + 16u <= k_pad32);
            if (b_live && in_k && pf_aligned16(src)) {
                pf_copy16(dst, src);
            } else if (b_live && in_k) {
                uint32_t v[4];
                #pragma unroll
                for (unsigned q = 0u; q < 4u; ++q) {
                    v[q] = uint32_t(uint8_t(src[4u * q])) | (uint32_t(uint8_t(src[4u * q + 1u])) << 8) |
                           (uint32_t(uint8_t(src[4u * q + 2u])) << 16) | (uint32_t(uint8_t(src[4u * q + 3u])) << 24);
                }
                *reinterpret_cast<uint4 *>(dst) = make_uint4(v[0], v[1], v[2], v[3]);
            } else {
                pf_zero16(dst);
            }
        }
    };
    load_b(0u, 0u);
    pf_commit();

    {
        const unsigned entries = w.lut_mask + 1u;
        for (unsigned m = tid; m < entries; m += gemv_threads) {
            const uint16_t raw = w.lut_i8[m];
            const int qa = int(raw & 0xFFu);
            const int qb = int(raw >> 8);
            lut_signed[(m << 2) | 0u] = pack_i8x2(qa, qb);
            lut_signed[(m << 2) | 1u] = pack_i8x2(-qa, qb);
            lut_signed[(m << 2) | 2u] = pack_i8x2(qa, -qb);
            lut_signed[(m << 2) | 3u] = pack_i8x2(-qa, -qb);
        }
    }
    if constexpr (NC > 0 && FB == 2) {
        const int hs = __float2int_rn(w.fixed.fine_delta * 32.0f);
        const int f0 = (-3 + 2 * int(tid & 3u)) * hs;
        const int f1 = (-3 + 2 * int((tid >> 2) & 3u)) * hs;
        const int f2 = (-3 + 2 * int((tid >> 4) & 3u)) * hs;
        const int f3 = (-3 + 2 * int((tid >> 6) & 3u)) * hs;
        sm_fine4[tid] = uint32_t(uint8_t(int8_t(f0))) |
                        (uint32_t(uint8_t(int8_t(f1))) << 8) |
                        (uint32_t(uint8_t(int8_t(f2))) << 16) |
                        (uint32_t(uint8_t(int8_t(f3))) << 24);
    }
    if (tid < td.count) {
        const uint32_t pos = td.pair_begin + tid;
        const uint32_t p = d_pair_ids[pos];
        sm_x_scales[tid] = x_scales[pf_x_row(pos, p, top_k, n_x_slots, x_is_sorted)];
        if constexpr (PackedGlu) {
            pf_pair_meta(p, top_k, glu, d_y, y_slot_stride, y_token_stride, sm_y_ptrs[tid], sm_raw_ids[tid]);
        } else if (d_y_rot) {
            sm_y_ptrs[tid] = d_y_rot + size_t(pos) * pr_max;
        } else {
            const uint32_t t_idx = p / top_k;
            const uint32_t s_idx = p - t_idx * top_k;
            sm_y_ptrs[tid] = d_y + ptrdiff_t(t_idx) * y_token_stride + ptrdiff_t(s_idx) * y_slot_stride;
        }
    }
    pf_wait_all();
    __syncthreads();

    const unsigned tiles = w.pc / 16u;
    const unsigned active_chunks = (td.count + 7u) >> 3;
    const unsigned b_sw = (gid >> 1) & 3u; /* == (m >> 1) & 3 for m = ch * 8 + gid */
    for (unsigned yc = blockIdx.y; yc < total_yc; yc += gridDim.y) {
        if (yc != blockIdx.y) {
            __syncthreads();
            load_b(0u, 0u);
            pf_commit();
            pf_wait_all();
            __syncthreads();
        }
        const unsigned tr = yc * WARPS + warp;
        const bool active_n = PackedGlu ? (tr < glu.out_tr) : (tr * 16u < ny);
        const unsigned tr_g = (PackedGlu && glu.swapped) ? (tr + glu.out_tr) : tr;
        const unsigned tr_u = (PackedGlu && !glu.swapped) ? (tr + glu.out_tr) : tr;
        PfRowW8 rg{}, ru{};
        if (active_n) {
            rg = pf_make_row_w8<NC, FB>(w, tr_g);
            if constexpr (PackedGlu) ru = pf_make_row_w8<NC, FB>(w, tr_u);
        }

        int32_t cg[N_CHUNKS][4];
        int32_t cu[PackedGlu ? N_CHUNKS : 1][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            cg[ch][0] = 0; cg[ch][1] = 0; cg[ch][2] = 0; cg[ch][3] = 0;
            if constexpr (PackedGlu) { cu[ch][0] = 0; cu[ch][1] = 0; cu[ch][2] = 0; cu[ch][3] = 0; }
        }
        if constexpr (!PackedGlu) { cu[0][0] = 0; cu[0][1] = 0; cu[0][2] = 0; cu[0][3] = 0; }

        unsigned cur = 0u;
        for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
            const bool has_next = (k0 + 64u < w.pc);
            if (has_next) {
                load_b(cur ^ 1u, k0 + 64u);
                pf_commit();
            }
            if (active_n) {
                const unsigned tc_beg = k0 >> 4;
                const unsigned tc_end = min(tiles, tc_beg + 4u);
                const uint32_t *f4_ptr = (NC > 0 && FB == 2) ? sm_fine4 : nullptr;
                for (unsigned tc2 = tc_beg; tc2 < tc_end; tc2 += 2u) {
                    uint32_t g0, g1, g2, g3;
                    pf_w8_k32<NC, FB>(rg, tc2, tiles, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, g0, g1, g2, g3, f4_ptr);
                    uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                    if constexpr (PackedGlu) {
                        pf_w8_k32<NC, FB>(ru, tc2, tiles, lut_signed, w.lut_shift, w.lut_mask, lane, gid, t, u0, u1, u2, u3, f4_ptr);
                    }
                    const unsigned ck = tc2 - tc_beg; /* 0 or 2: chunk holding k 0..15 of this k32 step */
                    const unsigned c0 = ((ck ^ b_sw) << 2) + t;
                    const unsigned c1 = (((ck + 1u) ^ b_sw) << 2) + t;
                    #pragma unroll
                    for (int ch = 0; ch < N_CHUNKS; ++ch) {
                        if (unsigned(ch) >= active_chunks) break;
                        const unsigned m = unsigned(ch) * 8u + gid;
                        const uint32_t b0 = sm_b[cur][m][c0];
                        const uint32_t b1 = sm_b[cur][m][c1];
                        mma_m16n8k32_s8_s32(cg[ch][0], cg[ch][1], cg[ch][2], cg[ch][3], g0, g1, g2, g3, b0, b1);
                        if constexpr (PackedGlu) {
                            mma_m16n8k32_s8_s32(cu[ch][0], cu[ch][1], cu[ch][2], cu[ch][3], u0, u1, u2, u3, b0, b1);
                        }
                    }
                }
            }
            if (has_next) {
                pf_wait_all();
                __syncthreads();
                cur ^= 1u;
            }
        }
        if (active_n) {
            const unsigned row0 = tr * 16u + gid;
            const unsigned row1 = row0 + 8u;
            if constexpr (!PackedGlu) {
                const float ws0 = (row0 < ny) ? w.scales[row0] : 0.0f;
                const float ws1 = (row1 < ny) ? w.scales[row1] : 0.0f;
                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    if (unsigned(ch) >= active_chunks) break;
                    const unsigned m_even = unsigned(ch) * 8u + 2u * t;
                    const unsigned m_odd = m_even + 1u;
                    if (m_even < td.count) {
                        const float xs = sm_x_scales[m_even];
                        float *yp = sm_y_ptrs[m_even];
                        if (row0 < ny) yp[row0] = scale_w8a8_acc(float(cg[ch][0]), ws0, xs);
                        if (row1 < ny) yp[row1] = scale_w8a8_acc(float(cg[ch][2]), ws1, xs);
                    }
                    if (m_odd < td.count) {
                        const float xs = sm_x_scales[m_odd];
                        float *yp = sm_y_ptrs[m_odd];
                        if (row0 < ny) yp[row0] = scale_w8a8_acc(float(cg[ch][1]), ws0, xs);
                        if (row1 < ny) yp[row1] = scale_w8a8_acc(float(cg[ch][3]), ws1, xs);
                    }
                }
            } else {
                /* out_rows % 16 == 0, so every row of an active tile row is in range. */
                const float wg0 = w.scales[tr_g * 16u + gid];
                const float wg1 = w.scales[tr_g * 16u + gid + 8u];
                const float wu0 = w.scales[tr_u * 16u + gid];
                const float wu1 = w.scales[tr_u * 16u + gid + 8u];
                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    if (unsigned(ch) >= active_chunks) break;
                    const unsigned m_even = unsigned(ch) * 8u + 2u * t;
                    const unsigned m_odd = m_even + 1u;
                    if (m_even < td.count) {
                        const float xs = sm_x_scales[m_even];
                        float *yp = sm_y_ptrs[m_even];
                        const int32_t rid = sm_raw_ids[m_even];
                        yp[row0] = pf_glu_out(glu, float(cg[ch][0]), wg0, float(cu[ch][0]), wu0, xs, rid, row0);
                        yp[row1] = pf_glu_out(glu, float(cg[ch][2]), wg1, float(cu[ch][2]), wu1, xs, rid, row1);
                    }
                    if (m_odd < td.count) {
                        const float xs = sm_x_scales[m_odd];
                        float *yp = sm_y_ptrs[m_odd];
                        const int32_t rid = sm_raw_ids[m_odd];
                        yp[row0] = pf_glu_out(glu, float(cg[ch][1]), wg0, float(cu[ch][1]), wu0, xs, rid, row0);
                        yp[row1] = pf_glu_out(glu, float(cg[ch][3]), wg1, float(cu[ch][3]), wu1, xs, rid, row1);
                    }
                }
            }
        }
    }
}

/* ---------- Zero unrouted pairs (out_rows wide; never touches strided padding) ---------- */

__global__ void moe_prefill_fast_zero_missing_kernel(
    const uint32_t *d_num_valid, uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, unsigned out_rows) {
    if (*d_num_valid == n_pairs) return;
    for (uint64_t p = blockIdx.x; p < uint64_t(n_pairs); p += gridDim.x) {
        const uint32_t t = uint32_t(p / top_k);
        const uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        const int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s],
                                              d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) continue;
        float *y_slot = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
        for (unsigned r = threadIdx.x; r < out_rows; r += blockDim.x) y_slot[r] = 0.0f;
    }
}

/* ---------- Host dispatch ---------- */

struct PfW8Launch {
    const Weights *d_experts;
    const unsigned *d_expert_pr;
    const PfTile *d_tiles;
    const uint32_t *d_bucket_begin;
    const uint32_t *d_bucket_count;
    const uint32_t *d_pair_ids;
    uint32_t top_k, n_x_slots;
    bool x_is_sorted;
    const int8_t *d_qx;
    unsigned k_pad32;
    const float *d_xsc;
    float *d_y_rot;
    unsigned pr_max;
    float *d_y;
    ptrdiff_t y_slot_s, y_tok_s;
    unsigned rows;
};

template<int NC, int FB, int M_TILE, bool PackedGlu>
void pf_launch_w8_one(const PfW8Launch &a, const PfGluDev &glu, dim3 g, cudaStream_t stream) {
    moe_grouped_w8a8_mma_fast_kernel<NC, FB, M_TILE, PackedGlu><<<g, gemv_threads, 0, stream>>>(
        a.d_experts, a.d_expert_pr, a.d_tiles, a.d_bucket_begin, a.d_bucket_count,
        a.d_pair_ids, a.top_k, a.n_x_slots, a.x_is_sorted, a.d_qx, a.k_pad32, a.d_xsc,
        a.d_y_rot, a.pr_max, a.d_y, a.y_slot_s, a.y_tok_s, a.rows, glu);
}

template<int M_TILE, bool PackedGlu>
void pf_launch_w8(const ::ftq_cuda_moe_table *tbl, const PfW8Launch &a, const PfGluDev &glu, dim3 g,
                  cudaStream_t stream) {
    if (!tbl->uniform_fixed) {
        pf_launch_w8_one<0, -1, M_TILE, PackedGlu>(a, glu, g, stream);
        return;
    }
    const bool matched = dispatch_rate<HalfGemvRates>(tbl->uniform_nc, tbl->uniform_fb, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        pf_launch_w8_one<NC, FB, M_TILE, PackedGlu>(a, glu, g, stream);
    });
    if (!matched) {
        if (tbl->uniform_fb == 0u) pf_launch_w8_one<0, 0, M_TILE, PackedGlu>(a, glu, g, stream);
        else pf_launch_w8_one<0, -1, M_TILE, PackedGlu>(a, glu, g, stream);
    }
}

inline bool pf_bias_kind_ok(uint32_t k) {
    return k == FTQ_BIAS_NONE || k == FTQ_BIAS_BCAST || k == FTQ_BIAS_EXPERT;
}

} // namespace

ftq_status launch_moe_grouped_w8a8_fast(
    const ::ftq_cuda_moe_table *tbl, uint32_t mma_tile_m, dim3 g_tiles,
    const MoePrefillFastTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *d_qx, unsigned k_pad32, const float *d_xsc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned eff_rows, cudaStream_t stream) {
    if (!tbl || !d_tiles || !d_bucket_begin || !d_bucket_count || !d_pair_ids || !d_qx || !d_xsc) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (!d_y_rot && !d_y) return FTQ_ERROR_INVALID_ARG;
    if (g_tiles.x == 0u || g_tiles.y == 0u) return FTQ_OK;
    const PfW8Launch a{tbl->d_experts.p, tbl->d_expert_pr.p, d_tiles, d_bucket_begin, d_bucket_count,
                       d_pair_ids, top_k, n_x_slots, x_is_sorted, d_qx, k_pad32, d_xsc,
                       d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, eff_rows};
    const PfGluDev glu{};
    if (mma_tile_m == 128u) {
        if (!tbl->uniform_fixed || tbl->uniform_fb != 2) return FTQ_ERROR_UNSUPPORTED;
        if (tbl->uniform_nc == 32) pf_launch_w8_one<32, 2, 128, false>(a, glu, g_tiles, stream);
        else if (tbl->uniform_nc == 34) pf_launch_w8_one<34, 2, 128, false>(a, glu, g_tiles, stream);
        else return FTQ_ERROR_UNSUPPORTED;
    } else if (mma_tile_m <= 32u) pf_launch_w8<32, false>(tbl, a, glu, g_tiles, stream);
    else pf_launch_w8<64, false>(tbl, a, glu, g_tiles, stream);
    return status(cudaGetLastError());
}

bool moe_packed_glu_prefill_supported(
    const ::ftq_cuda_moe_table *tbl, bool want_w8a8, bool need_f16_mma, bool need_simt,
    uint32_t glu_op, uint32_t bias_kind, uint32_t gate_bias_kind) {
    if (!moe_table_is_packed_glu_prefill_eligible(tbl)) return false;
    if (glu_op == FTQ_GLU_NONE || glu_op > FTQ_GLU_SITU) return false;
    /* FP16 packed GLU hits 193 regs/1-CTA-per-SM vs the unfused moe_grouped_f16_mma_kernel, so keep packed GLU W8A8-only. */
    if (need_simt || need_f16_mma || !want_w8a8) return false;
    return pf_bias_kind_ok(bias_kind) && pf_bias_kind_ok(gate_bias_kind);
}

ftq_status launch_moe_grouped_packed_glu_prefill(
    const ::ftq_cuda_moe_table *tbl, const MoePrefillFastPlan &plan, const MoePrefillFastActs &acts,
    const MoePrefillFastGlu &glu, bool *handled, cudaStream_t stream) {
    if (!handled) return FTQ_ERROR_INVALID_ARG;
    *handled = false;
    if (!moe_packed_glu_prefill_supported(tbl, plan.want_w8a8, plan.need_f16_mma, plan.need_simt,
                                          glu.glu_op, glu.bias_kind, glu.gate_bias_kind)) {
        return FTQ_OK;
    }
    if (!plan.d_tiles || !plan.d_bucket_begin || !plan.d_bucket_count || !plan.d_pair_ids || !glu.d_y) return FTQ_OK;
    if (plan.top_k == 0u || plan.n_x_slots == 0u) return FTQ_OK;
    if ((glu.bias_kind != FTQ_BIAS_NONE && !glu.d_bias) || (glu.gate_bias_kind != FTQ_BIAS_NONE && !glu.d_gate_bias)) {
        return FTQ_OK;
    }
    const bool any_expert_bias = (glu.bias_kind == FTQ_BIAS_EXPERT) || (glu.gate_bias_kind == FTQ_BIAS_EXPERT);
    if ((any_expert_bias || !glu.skip_missing) && !glu.d_ids) return FTQ_OK;
    if (!glu.skip_missing && !plan.d_num_valid) return FTQ_OK;
    if (!acts.d_qx || !acts.d_xsc) return FTQ_OK;

    const unsigned out_rows = tbl->rows / 2u;
    const unsigned out_tr = out_rows / 16u;
    const uint32_t y_chunks = std::max<uint32_t>(1u, std::min<uint32_t>(65535u, (out_tr + WARPS - 1u) / WARPS));
    const dim3 g(std::max<uint32_t>(1u, plan.max_tiles), y_chunks);
    PfGluDev dev{};
    dev.glu_op = glu.glu_op;
    dev.alpha = glu.glu_alpha;
    dev.limit = glu.glu_limit;
    dev.bias_kind = glu.bias_kind;
    dev.gate_bias_kind = glu.gate_bias_kind;
    dev.bias = glu.d_bias;
    dev.gate_bias = glu.d_gate_bias;
    dev.bias_row_s = glu.bias_row_s;
    dev.gate_bias_row_s = glu.gate_bias_row_s;
    dev.d_ids = glu.d_ids;
    dev.ids_slot_s = glu.ids_slot_s;
    dev.ids_tok_s = glu.ids_tok_s;
    dev.out_tr = out_tr;
    dev.swapped = glu.packed_swapped;

    *handled = true;
    const bool m32 = (plan.mma_tile_m <= 32u);
    const PfW8Launch a{tbl->d_experts.p, tbl->d_expert_pr.p, plan.d_tiles, plan.d_bucket_begin,
                       plan.d_bucket_count, plan.d_pair_ids, plan.top_k, plan.n_x_slots, plan.x_is_sorted,
                       acts.d_qx, acts.k_pad32, acts.d_xsc, nullptr, tbl->pr_max,
                       glu.d_y, glu.y_slot_s, glu.y_tok_s, tbl->rows};
    if (m32) pf_launch_w8<32, true>(tbl, a, dev, g, stream);
    else pf_launch_w8<64, true>(tbl, a, dev, g, stream);
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    if (!glu.skip_missing) {
        const unsigned sm = (tbl->owner_ctx && tbl->owner_ctx->sm_count) ? tbl->owner_ctx->sm_count : 64u;
        const unsigned z_blocks = std::max<unsigned>(1u, std::min<unsigned>(plan.n_pairs, sm * 2u));
        moe_prefill_fast_zero_missing_kernel<<<z_blocks, threads, 0, stream>>>(
            plan.d_num_valid, plan.n_pairs, plan.top_k, tbl->max_slots, glu.n_logical_experts,
            glu.d_ids, glu.ids_slot_s, glu.ids_tok_s, glu.d_expert_to_slot, tbl->d_slot_valid.p,
            glu.d_y, glu.y_slot_s, glu.y_tok_s, out_rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

} // namespace ftq_cuda_internal
