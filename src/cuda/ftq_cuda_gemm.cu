// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

template<int NC, int FB, int LutBits, bool FullTile, class X, class Y>
__global__ void __launch_bounds__(256) gemv(Weights w, const X *x, unsigned nx, Y *y, unsigned ny) {
    constexpr bool half = std::is_same<X, uint16_t>::value;
    using Entry = typename std::conditional<half, uint32_t, float2>::type;
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(Entry) / sizeof(uint4)];
    const Entry *lut = reinterpret_cast<const Entry *>(lut_vectors);
    __shared__ FineTables ft;
    __shared__ float partials[WARPS][16];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane & 15;
    TileRowRate rate;
    if constexpr (FullTile) {
        rate = w.fixed;
        rate.byte_offset = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
        if constexpr (LutBits > 0) {
            w.lut_shift = 31 - LutBits;
            w.lut_mask = (1u << LutBits) - 1;
        }
    } else {
        rate = tile_row_rate(w, blockIdx.x);
    }
    unsigned fb = (FB < 0) ? rate.fine_bits : unsigned(FB);
    unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
    unsigned tw = (FB < 0 || NC == 0) ? (rate.tile_bytes / 4u) : unsigned(NC / 2 + 8 * FB);
    const uint4 *src = half ? reinterpret_cast<const uint4 *>(w.lut_h2)
                            : reinterpret_cast<const uint4 *>(w.precise);
    unsigned vectors = (w.lut_mask + 1) * sizeof(Entry) / sizeof(uint4);
    for (unsigned i = tid; i < vectors; i += gemv_threads) lut_vectors[i] = src[i];
    if (half && (fb == 1u || fb == 5u) && tid < 16u) {
        ft.f1_sm4[tid].x = pack_pair(float(tid & 1) - .5f, float((tid >> 1) & 1) - .5f);
        ft.f1_sm4[tid].y = pack_pair(float((tid >> 2) & 1) - .5f, float(tid >> 3) - .5f);
    }
    if (half && (fb == 2u || fb == 6u) && tid < 16u)
        ft.f2_sm[tid] = pack_pair(float(tid & 3) - 1.5f, float(tid >> 2) - 1.5f);
    if (half && fb == 3u && tid < 64u)
        ft.f3_sm[tid] = pack_pair(
            float((tid & 3u) | ((tid >> 2) & 4u)) - 3.5f,
            float(((tid >> 2) & 3u) | ((tid >> 3) & 4u)) - 3.5f);
    if (half && fb >= 4u)
        ft.f4_sm[tid] = pack_pair(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
    __syncthreads();

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16;
    float coarse = 0, low = 0, high = 0;
    for (unsigned first = warp * 2; first < tiles; first += WARPS * 2) {
        unsigned tc = first + (lane >> 4);
        const uint32_t *tile = base + size_t(tc) * tw;
        if constexpr (FullTile) {
            unsigned states[8];
            Planes planes;
#if __CUDA_ARCH__ == 890
            if constexpr (NC == 32 && half && FB == 4) {
                const uint32_t *pair = base + size_t(first) * tw + lane;
                uint32_t a = pair[0], b = pair[32], c = pair[64];
                uint32_t curr = lane < 16 ? a : b;
                planes.lo = __shfl_xor_sync(0xFFFFFFFFu, lane < 16 ? c : a, 16);
                planes.hi = lane < 16 ? b : c;
                unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
                uint32_t prev = __shfl_sync(0xFFFFFFFFu, curr, prev_lane);
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i)
                    states[i] = __funnelshift_r(curr, prev, 28 - 4 * i) & 0xffff;
            } else
#endif
            {
                planes = load_planes(tile + nc / 2, fb, r);
                load_states_halfwarp<NC, true>(base, tw, first, tiles, r, nc, states);
            }
            dot_tile<true>(x + tc * 16, 16, lut, ft, states, planes, fb, w,
                           coarse, low, high, rate.fine_delta);
        } else {
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2, fb, r);
            load_states_halfwarp<NC, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16 < nx) {
                dot_tile<false>(x + tc * 16, nx - tc * 16, lut, ft, states, planes, fb, w,
                                coarse, low, high, rate.fine_delta);
            }
        }
    }
    if (half && fb) coarse += rate.fine_delta * (low + (fb >= 4 ? 16.f : 4.f) * high);
    coarse += __shfl_xor_sync(0xFFFFFFFFu, coarse, 16);
    if (lane < 16) partials[warp][r] = coarse;
    __syncthreads();
    unsigned row = blockIdx.x * 16 + r;
    if (tid < 16 && row < ny) {
        float sum = 0;
        #pragma unroll
        for (unsigned k = 0; k < WARPS; ++k) sum += partials[k][r];
        write_value(y + row, sum * w.scales[row]);
    }
}

template<int NC, int FB, bool FullTile, int BM, class Y>
__global__ void __launch_bounds__(256) gemm_f16_fused(
    Weights w, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    Y *y, ptrdiff_t ld_y, unsigned ny, const float *x_scales) {
    static_assert(BM >= 1 && BM <= 16, "BM * 16 must fit within 256 threads");
    union SharedGemm {
        struct {
            uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
            FineTables ft;
        } tbl;
        float partials[WARPS][BM][16];
    };
    __shared__ SharedGemm sh;
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(sh.tbl.lut_vectors);
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    TileRowRate rate;
    if constexpr (FullTile) {
        rate = w.fixed;
        rate.byte_offset = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
    } else {
        rate = tile_row_rate(w, blockIdx.x);
    }
    unsigned fb = (FB < 0) ? rate.fine_bits : unsigned(FB);
    unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
    unsigned tw = (FB < 0 || NC == 0) ? (rate.tile_bytes / 4u) : unsigned(NC / 2 + 8 * FB);

    const uint4 *src = reinterpret_cast<const uint4 *>(w.lut_h2);
    unsigned vectors = (w.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
    for (unsigned i = tid; i < vectors; i += gemv_threads) sh.tbl.lut_vectors[i] = src[i];
    if ((fb == 1u || fb == 5u) && tid < 16u) {
        sh.tbl.ft.f1_sm4[tid].x = pack_pair(float(tid & 1u) - 0.5f, float((tid >> 1) & 1u) - 0.5f);
        sh.tbl.ft.f1_sm4[tid].y = pack_pair(float((tid >> 2) & 1u) - 0.5f, float(tid >> 3) - 0.5f);
    }
    if ((fb == 2u || fb == 6u) && tid < 16u)
        sh.tbl.ft.f2_sm[tid] = pack_pair(float(tid & 3u) - 1.5f, float(tid >> 2) - 1.5f);
    if (fb == 3u && tid < 64u)
        sh.tbl.ft.f3_sm[tid] = pack_pair(
            float((tid & 3u) | ((tid >> 2) & 4u)) - 3.5f,
            float(((tid >> 2) & 3u) | ((tid >> 3) & 4u)) - 3.5f);
    if (fb >= 4u)
        sh.tbl.ft.f4_sm[tid] = pack_pair(float(tid & 15u) - 7.5f, float(tid >> 4) - 7.5f);
    __syncthreads();

    unsigned m0 = blockIdx.y * unsigned(BM);
    unsigned m_valid = (batch > m0) ? min(unsigned(BM), batch - m0) : 0u;

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16u;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
        unsigned tc = first + (lane >> 4);
        const uint32_t *tile = base + size_t(tc) * tw;
        unsigned states[8];
        Planes planes{};
#if __CUDA_ARCH__ == 890
        if constexpr (FullTile && NC == 32 && FB == 4) {
            const uint32_t *pair = base + size_t(first) * tw + lane;
            uint32_t a = pair[0], b = pair[32], c = pair[64];
            uint32_t curr = (lane < 16u) ? a : b;
            planes.lo = __shfl_xor_sync(0xFFFFFFFFu, (lane < 16u) ? c : a, 16);
            planes.hi = (lane < 16u) ? b : c;
            unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
            uint32_t prev = __shfl_sync(0xFFFFFFFFu, curr, prev_lane);
            #pragma unroll
            for (unsigned i = 0; i < 8u; ++i)
                states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        } else
#endif
        {
            if (FullTile || tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<NC, FullTile>(base, tw, first, tiles, r, nc, states);
        }
        if (FullTile || (tc < tiles && tc * 16u < nx)) {
            float2 w2[8];
            decode_weight_tile_f32(lut, sh.tbl.ft, states, planes, fb, w, rate.fine_delta, w2);
            unsigned valid = FullTile ? 16u : min(16u, nx - tc * 16u);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (unsigned(m) < m_valid) {
                    const uint16_t *xm = x + ptrdiff_t(m0 + unsigned(m)) * ld_x + ptrdiff_t(tc * 16u);
                    if (FullTile || (valid >= 16u && (reinterpret_cast<uintptr_t>(xm) & 15u) == 0u)) {
                        const uint4 *xv = reinterpret_cast<const uint4 *>(xm);
                        uint4 a = xv[0], b = xv[1];
                        float2 x0 = __half22float2(as_half2(a.x));
                        float2 x1 = __half22float2(as_half2(a.y));
                        float2 x2 = __half22float2(as_half2(a.z));
                        float2 x3 = __half22float2(as_half2(a.w));
                        float2 x4 = __half22float2(as_half2(b.x));
                        float2 x5 = __half22float2(as_half2(b.y));
                        float2 x6 = __half22float2(as_half2(b.z));
                        float2 x7 = __half22float2(as_half2(b.w));
                        acc[m] = fmaf(w2[0].x, x0.x, fmaf(w2[0].y, x0.y, acc[m]));
                        acc[m] = fmaf(w2[1].x, x1.x, fmaf(w2[1].y, x1.y, acc[m]));
                        acc[m] = fmaf(w2[2].x, x2.x, fmaf(w2[2].y, x2.y, acc[m]));
                        acc[m] = fmaf(w2[3].x, x3.x, fmaf(w2[3].y, x3.y, acc[m]));
                        acc[m] = fmaf(w2[4].x, x4.x, fmaf(w2[4].y, x4.y, acc[m]));
                        acc[m] = fmaf(w2[5].x, x5.x, fmaf(w2[5].y, x5.y, acc[m]));
                        acc[m] = fmaf(w2[6].x, x6.x, fmaf(w2[6].y, x6.y, acc[m]));
                        acc[m] = fmaf(w2[7].x, x7.x, fmaf(w2[7].y, x7.y, acc[m]));
                    } else {
                        #pragma unroll
                        for (unsigned i = 0u; i < 8u; ++i) {
                            __half2 h = __halves2half2(
                                __ushort_as_half(2u * i < valid ? xm[2u * i] : 0u),
                                __ushort_as_half(2u * i + 1u < valid ? xm[2u * i + 1u] : 0u));
                            float2 xf = __half22float2(h);
                            acc[m] = fmaf(w2[i].x, xf.x, fmaf(w2[i].y, xf.y, acc[m]));
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 16);
    __syncthreads();
    if (lane < 16u) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) sh.partials[warp][m][r] = acc[m];
    }
    __syncthreads();
    if (tid < unsigned(BM) * 16u) {
        unsigned m = tid >> 4;
        unsigned r_out = tid & 15u;
        unsigned row = blockIdx.x * 16u + r_out;
        if (m < m_valid && row < ny) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned k = 0; k < WARPS; ++k) sum += sh.partials[k][m][r_out];
            write_value(y + ptrdiff_t(m0 + m) * ld_y + row,
                        sum * w.scales[row] * (x_scales ? x_scales[m0 + m] : 1.0f));
        }
    }
}

template<int NC_STATIC, int FB_STATIC, bool FullTile, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256) gemm_f16_mma(
    Weights w, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    Y *y, ptrdiff_t ld_y, unsigned ny, const float *x_scales) {
    static_assert(N_CHUNKS == 1 || N_CHUNKS == 2 || N_CHUNKS == 4, "N_CHUNKS must be 1, 2, or 4");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    constexpr unsigned PARTIAL_M = (BM < 16u) ? BM : 16u;
    constexpr unsigned CH_STEP = (N_CHUNKS < 2) ? unsigned(N_CHUNKS) : 2u;
    constexpr unsigned PASSES = unsigned(N_CHUNKS) / CH_STEP;
    union SharedMma {
        uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
        float partials[WARPS][16][PARTIAL_M];
    };
    __shared__ SharedMma sh;
    load_lut_h2_smem<gemv_threads>(sh.lut_sm, w);

    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    TileRowRate rate{};
    unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
    size_t row_off = 0u;
    unsigned tile_bytes = 0u;
    float fine_delta = 0.0f;
    if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
        row_off = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
        tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
        fine_delta = w.fixed.fine_delta;
    } else {
        rate = tile_row_rate(w, blockIdx.x);
        nc_dyn = rate.nc;
        fb_dyn = rate.fine_bits;
        n_coarse = rate.nc >> 1;
        row_off = rate.byte_offset;
        tile_bytes = rate.tile_bytes;
        fine_delta = rate.fine_delta;
    }
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    const float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;

    unsigned m0 = blockIdx.y * BM;
    unsigned tiles = w.pc / 16u;
    float c[N_CHUNKS][4];
    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
    }

    for (unsigned tc = warp; tc < tiles; tc += WARPS) {
        const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
        uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
        FineWarpWords fw{};
        if constexpr (FB_STATIC != 0) {
            if (fb) fw = load_fine_warp_t<FB_STATIC>(
                words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
        }
        unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * gid + t);
        unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * (gid + 8u) + t);
        unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * gid + (t + 4u));
        unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * (gid + 8u) + (t + 4u));

        uint32_t a0 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s0, fw, fb, gid,      t,      w.lut_shift, w.lut_mask, fine_delta, half_range);
        uint32_t a1 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s1, fw, fb, gid + 8u, t,      w.lut_shift, w.lut_mask, fine_delta, half_range);
        uint32_t a2 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s2, fw, fb, gid,      t + 4u, w.lut_shift, w.lut_mask, fine_delta, half_range);
        uint32_t a3 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s3, fw, fb, gid + 8u, t + 4u, w.lut_shift, w.lut_mask, fine_delta, half_range);

        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            unsigned m_tok = m0 + unsigned(ch) * 8u + gid;
            uint32_t b0 = 0u, b1 = 0u;
            if (m_tok < batch) {
                const uint16_t *xm = x + ptrdiff_t(m_tok) * ld_x;
                if constexpr (FullTile) {
                    b0 = *reinterpret_cast<const uint32_t *>(xm + tc * 16u + 2u * t);
                    b1 = *reinterpret_cast<const uint32_t *>(xm + tc * 16u + 2u * t + 8u);
                } else {
                    b0 = load_h2_guarded(xm, tc * 16u + 2u * t, nx);
                    b1 = load_h2_guarded(xm, tc * 16u + 2u * t + 8u, nx);
                }
            }
            mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
        }
    }

    #pragma unroll
    for (unsigned pass = 0u; pass < PASSES; ++pass) {
        __syncthreads();
        #pragma unroll
        for (unsigned sub = 0u; sub < CH_STEP; ++sub) {
            unsigned ch = pass * CH_STEP + sub;
            unsigned m_off = sub * 8u;
            sh.partials[warp][gid][m_off + 2u * t]          = c[ch][0];
            sh.partials[warp][gid][m_off + 2u * t + 1u]     = c[ch][1];
            sh.partials[warp][gid + 8u][m_off + 2u * t]     = c[ch][2];
            sh.partials[warp][gid + 8u][m_off + 2u * t + 1u]= c[ch][3];
        }
        __syncthreads();
        if (tid < 16u * PARTIAL_M) {
            unsigned r_loc = tid / PARTIAL_M;
            unsigned m_loc = tid % PARTIAL_M;
            unsigned row = blockIdx.x * 16u + r_loc;
            unsigned m_glob = m0 + pass * 16u + m_loc;
            if (m_glob < batch && row < ny) {
                float sum = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < WARPS; ++k) sum += sh.partials[k][r_loc][m_loc];
                write_value(y + ptrdiff_t(m_glob) * ld_y + row,
                            sum * w.scales[row] * (x_scales ? x_scales[m_glob] : 1.0f));
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC, bool FullTile, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256) gemm_w8a8_mma(
    Weights w, uint32_t batch, const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    Y *y, ptrdiff_t ld_y, unsigned ny) {
    static_assert(N_CHUNKS == 1 || N_CHUNKS == 2 || N_CHUNKS == 4 || N_CHUNKS == 8,
                  "N_CHUNKS must be 1, 2, 4, or 8");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    constexpr unsigned PARTIAL_M = (BM < 16u) ? BM : 16u;
    constexpr unsigned CH_STEP = (N_CHUNKS < 2) ? unsigned(N_CHUNKS) : 2u;
    constexpr unsigned PASSES = unsigned(N_CHUNKS) / CH_STEP;
    union SharedW8A8Mma {
        uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
        int32_t partials[WARPS][16][PARTIAL_M];
    };
    __shared__ SharedW8A8Mma sh;
    load_lut_i8_signed_smem<gemv_threads>(sh.lut_signed, w);

    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    TileRowRate rate{};
    unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
    size_t row_off = 0u;
    unsigned tile_bytes = 0u;
    float fine_delta = 0.0f;
    if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
        row_off = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
        tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
        fine_delta = w.fixed.fine_delta;
    } else {
        rate = tile_row_rate(w, blockIdx.x);
        nc_dyn = rate.nc;
        fb_dyn = rate.fine_bits;
        n_coarse = rate.nc >> 1;
        row_off = rate.byte_offset;
        tile_bytes = rate.tile_bytes;
        fine_delta = rate.fine_delta;
    }
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    const int half_step = fb ? __float2int_rn(fine_delta * 32.0f) : 0;
    const int lf_m1 = fb ? int((1u << fb) - 1u) : 0;

    unsigned m0 = blockIdx.y * BM;
    unsigned tiles = w.pc / 16u;
    int32_t c[N_CHUNKS][4];
    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0;
    }

    for (unsigned tc2 = warp * 2u; tc2 < tiles; tc2 += WARPS * 2u) {
        const uint32_t *words0 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc2) * tile_bytes);
        uint32_t w_lane0 = load_coarse_word_warp_t<NC_STATIC>(words0, n_coarse, lane);
        FineWarpWords fw0{};
        if constexpr (FB_STATIC != 0) {
            if (fb) fw0 = load_fine_warp_t<FB_STATIC>(
                words0 + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
        }
        unsigned s0_lo = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * gid + 2u * t);
        unsigned s0_hi = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * gid + 2u * t + 1u);
        unsigned s1_lo = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t);
        unsigned s1_hi = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

        uint16_t p0_lo = decode_mma_i8_pair_u16<FB_STATIC>(
            sh.lut_signed, s0_lo, fw0, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
        uint16_t p0_hi = decode_mma_i8_pair_u16<FB_STATIC>(
            sh.lut_signed, s0_hi, fw0, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
        uint16_t p1_lo = decode_mma_i8_pair_u16<FB_STATIC>(
            sh.lut_signed, s1_lo, fw0, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
        uint16_t p1_hi = decode_mma_i8_pair_u16<FB_STATIC>(
            sh.lut_signed, s1_hi, fw0, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
        uint32_t a0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
        uint32_t a1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);

        uint32_t a2 = 0u, a3 = 0u;
        if (FullTile || (tc2 + 1u < tiles)) {
            const uint32_t *words1 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc2 + 1u) * tile_bytes);
            uint32_t w_lane1 = load_coarse_word_warp_t<NC_STATIC>(words1, n_coarse, lane);
            FineWarpWords fw1{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw1 = load_fine_warp_t<FB_STATIC>(
                    words1 + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            unsigned s2_lo = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * gid + 2u * t);
            unsigned s2_hi = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * gid + 2u * t + 1u);
            unsigned s3_lo = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t);
            unsigned s3_hi = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

            uint16_t p2_lo = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s2_lo, fw1, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p2_hi = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s2_hi, fw1, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p3_lo = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s3_lo, fw1, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p3_hi = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s3_hi, fw1, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            a2 = uint32_t(p2_lo) | (uint32_t(p2_hi) << 16);
            a3 = uint32_t(p3_lo) | (uint32_t(p3_hi) << 16);
        }

        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            unsigned m_tok = m0 + unsigned(ch) * 8u + gid;
            uint32_t b0 = 0u, b1 = 0u;
            if (m_tok < batch) {
                const int8_t *qm = q_x + size_t(m_tok) * k_pad32 + tc2 * 16u + 4u * t;
                b0 = *reinterpret_cast<const uint32_t *>(qm);
                b1 = *reinterpret_cast<const uint32_t *>(qm + 16u);
            }
            mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
        }
    }

    #pragma unroll
    for (unsigned pass = 0u; pass < PASSES; ++pass) {
        __syncthreads();
        #pragma unroll
        for (unsigned sub = 0u; sub < CH_STEP; ++sub) {
            unsigned ch = pass * CH_STEP + sub;
            unsigned m_off = sub * 8u;
            sh.partials[warp][gid][m_off + 2u * t]           = c[ch][0];
            sh.partials[warp][gid][m_off + 2u * t + 1u]      = c[ch][1];
            sh.partials[warp][gid + 8u][m_off + 2u * t]      = c[ch][2];
            sh.partials[warp][gid + 8u][m_off + 2u * t + 1u] = c[ch][3];
        }
        __syncthreads();
        if (tid < 16u * PARTIAL_M) {
            unsigned r_loc = tid / PARTIAL_M;
            unsigned m_loc = tid % PARTIAL_M;
            unsigned row = blockIdx.x * 16u + r_loc;
            unsigned m_glob = m0 + pass * 16u + m_loc;
            if (m_glob < batch && row < ny) {
                float sum = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < WARPS; ++k) sum += float(sh.partials[k][r_loc][m_loc]);
                float row_scale = w.scales[row] * ftq_internal::FTQ_INT8_DYADIC_SCALE;
                write_value(y + ptrdiff_t(m_glob) * ld_y + row, sum * row_scale * x_scales[m_glob]);
            }
        }
    }
}

// Explicit IEEE operations keep scalar decode independent of --use_fast_math

__global__ void __launch_bounds__(256) gemm_f32_simt_kernel(
    Weights w, uint32_t batch, const float *d_x, ptrdiff_t ld_x, unsigned nx,
    float *d_y, ptrdiff_t ld_y, unsigned ny) {
    constexpr unsigned BM = 16u;
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][BM][16];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    unsigned tr = blockIdx.x;
    if (tr * 16u >= ny) return;

    unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
    const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
    uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
    for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
    __syncthreads();

    TileRowRate rate = tile_row_rate(w, tr);
    unsigned fb = rate.fine_bits;
    unsigned nc = rate.nc;
    unsigned tw = rate.tile_bytes / 4u;
    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16u;
    float center = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;

    for (uint64_t m_base = uint64_t(blockIdx.y) * BM; m_base < uint64_t(batch); m_base += uint64_t(gridDim.y) * BM) {
        uint32_t cnt = min(BM, uint32_t(uint64_t(batch) - m_base));
        float acc[BM];
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] = 0.0f;

        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<0, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16u < nx) {
                unsigned valid = min(16u, nx - tc * 16u);
                float2 w2[8];
                #pragma unroll
                for (unsigned i = 0u; i < 8u; ++i) {
                    w2[i] = emit(lut_sm, states[i], w.lut_shift, w.lut_mask);
                    if (fb) {
                        w2[i].x += rate.fine_delta * (float(fine_code(planes, fb, 2u * i)) - center);
                        w2[i].y += rate.fine_delta * (float(fine_code(planes, fb, 2u * i + 1u)) - center);
                    }
                }
                #pragma unroll
                for (unsigned m = 0u; m < BM; ++m) {
                    if (m < cnt) {
                        const float *xm = d_x + size_t(m_base + m) * size_t(ld_x) + tc * 16u;
                        #pragma unroll
                        for (unsigned i = 0u; i < 8u; ++i) {
                            if (2u * i < valid) acc[m] = fmaf(w2[i].x, xm[2u * i], acc[m]);
                            if (2u * i + 1u < valid) acc[m] = fmaf(w2[i].y, xm[2u * i + 1u], acc[m]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] += __shfl_xor_sync(full, acc[m], 16);
        __syncthreads();
        if (lane < 16u) {
            #pragma unroll
            for (unsigned m = 0u; m < BM; ++m) partials[warp][m][r] = acc[m];
        }
        __syncthreads();
        if (tid < BM * 16u) {
            unsigned m = tid >> 4;
            unsigned r_out = tid & 15u;
            unsigned row = tr * 16u + r_out;
            if (m < cnt && row < ny) {
                float sum = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][m][r_out];
                d_y[size_t(m_base + m) * size_t(ld_y) + row] = sum * w.scales[row];
            }
        }
        __syncthreads();
    }
}

template<class X, class Y>
ftq_status launch_gemv(Weights v, unsigned pr, const X *x, unsigned nx,
                       Y *y, unsigned ny, cudaStream_t stream) {
    // Two half-warps share a full-mask shuffle. Odd tile counts, partial
    // activations and unaligned device pointers use the guarded kernel.
    const bool full_aligned = !v.rates && nx == v.pc && (v.pc % 32 == 0) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    if (!full_aligned) {
        gemv<0, -1, 0, false><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
    } else if (v.fixed.nc == 32) {
        #define GEMV_CASE_32(F) case F: \
            if (v.lut_mask == 511) gemv<32, F, 9, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny); \
            else gemv<32, F, 10, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny); \
            break
        switch (v.fixed.fine_bits) {
            GEMV_CASE_32(0); GEMV_CASE_32(1); GEMV_CASE_32(2); GEMV_CASE_32(3);
            GEMV_CASE_32(4); GEMV_CASE_32(5); GEMV_CASE_32(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef GEMV_CASE_32
    } else if (v.fixed.nc == 40) {
        #define GEMV_CASE_40(F) case F: \
            if (v.lut_mask == 511) gemv<40, F, 9, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny); \
            else gemv<40, F, 10, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny); \
            break
        switch (v.fixed.fine_bits) {
            GEMV_CASE_40(0); GEMV_CASE_40(1); GEMV_CASE_40(2);
            GEMV_CASE_40(3); GEMV_CASE_40(4); GEMV_CASE_40(5);
            default: gemv<0, -1, 0, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny); break;
        }
        #undef GEMV_CASE_40
    } else if (v.fixed.nc == 44 && v.fixed.fine_bits == 0) {
        if (v.lut_mask == 511) gemv<44, 0, 9, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
        else gemv<44, 0, 10, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
    } else if (v.fixed.fine_bits == 0) {
        gemv<0, 0, 0, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
    } else {
        gemv<0, -1, 0, true><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
    }
    return status(cudaGetLastError());
}

template<int BM, class Y>
ftq_status launch_gemm_f16_bm(Weights v, unsigned pr, uint32_t batch,
                              const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                              Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                              const float *x_scales = nullptr) {
    uint64_t gy = (uint64_t(batch) + uint64_t(BM) - 1u) / uint64_t(BM);
    if (gy > 65535u) return FTQ_E_BAD_SHAPE;
    const dim3 g(pr / 16u, unsigned(gy));
    const bool full_aligned = !v.rates && nx == v.pc && (v.pc % 32u == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                              ((ld_x & 7) == 0);
    if (!full_aligned) {
        gemm_f16_fused<0, -1, false, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    } else if (v.fixed.nc == 32u) {
        #define GEMM_CASE_32(F) case F: gemm_f16_fused<32, F, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales); break
        switch (v.fixed.fine_bits) {
            GEMM_CASE_32(0); GEMM_CASE_32(1); GEMM_CASE_32(2); GEMM_CASE_32(3);
            GEMM_CASE_32(4); GEMM_CASE_32(5); GEMM_CASE_32(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef GEMM_CASE_32
    } else if (v.fixed.nc == 40u) {
        #define GEMM_CASE_40(F) case F: gemm_f16_fused<40, F, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales); break
        switch (v.fixed.fine_bits) {
            GEMM_CASE_40(0); GEMM_CASE_40(1); GEMM_CASE_40(2); GEMM_CASE_40(3);
            GEMM_CASE_40(4);
            default: gemm_f16_fused<0, -1, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales); break;
        }
        #undef GEMM_CASE_40
    } else if (v.fixed.nc == 44u && v.fixed.fine_bits == 0u) {
        gemm_f16_fused<44, 0, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    } else if (v.fixed.fine_bits == 0u) {
        gemm_f16_fused<0, 0, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    } else {
        gemm_f16_fused<0, -1, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    }
    return status(cudaGetLastError());
}

template<int N_CHUNKS, class Y>
ftq_status launch_gemm_f16_mma(Weights v, unsigned pr, uint32_t batch,
                               const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                               Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                               const float *x_scales = nullptr) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    uint64_t gy = (uint64_t(batch) + uint64_t(BM) - 1u) / uint64_t(BM);
    if (gy > 65535u) return FTQ_E_BAD_SHAPE;
    const dim3 g(pr / 16u, unsigned(gy));
    const bool full_aligned = !v.rates && nx == v.pc &&
                              ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) &&
                              ((ld_x & 1) == 0);
    if (!full_aligned) {
        gemm_f16_mma<0, -1, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    } else if (v.fixed.nc == 32u) {
        #define MMA_CASE_32(F) case F: gemm_f16_mma<32, F, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales); break
        switch (v.fixed.fine_bits) {
            MMA_CASE_32(0); MMA_CASE_32(1); MMA_CASE_32(2); MMA_CASE_32(3);
            MMA_CASE_32(4); MMA_CASE_32(5); MMA_CASE_32(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef MMA_CASE_32
    } else if (v.fixed.nc == 40u) {
        #define MMA_CASE_40(F) case F: gemm_f16_mma<40, F, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales); break
        switch (v.fixed.fine_bits) {
            MMA_CASE_40(0); MMA_CASE_40(1); MMA_CASE_40(2); MMA_CASE_40(3);
            MMA_CASE_40(4); MMA_CASE_40(5);
            default: gemm_f16_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales); break;
        }
        #undef MMA_CASE_40
    } else if (v.fixed.nc == 44u && v.fixed.fine_bits == 0u) {
        gemm_f16_mma<44, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    } else if (v.fixed.fine_bits == 0u) {
        gemm_f16_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    } else {
        gemm_f16_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales);
    }
    return status(cudaGetLastError());
}

template<class Y>
ftq_status launch_gemm_f16(Weights v, unsigned pr, uint32_t batch,
                           const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                           Y *y, ptrdiff_t ld_y, unsigned ny, bool allow_mma, cudaStream_t stream,
                           const float *x_scales = nullptr) {
    if (!allow_mma) {
        return launch_gemm_f16_bm<2>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales);
    }
    if constexpr (std::is_same<Y, uint16_t>::value) {
        if (batch <= 2u) return launch_gemm_f16_bm<2>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales);
    }
    if (batch <= 8u)  return launch_gemm_f16_mma<1>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales);
    if (batch <= 16u) return launch_gemm_f16_mma<2>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales);
    return launch_gemm_f16_mma<4>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales);
}

template<int N_CHUNKS, class Y>
ftq_status launch_gemm_w8a8_mma(Weights v, unsigned pr, uint32_t batch,
                                const int8_t *q_x, unsigned k_pad32, const float *x_scales,
                                Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    uint64_t gy = (uint64_t(batch) + uint64_t(BM) - 1u) / uint64_t(BM);
    if (gy > 65535u) return FTQ_E_BAD_SHAPE;
    const dim3 g(pr / 16u, unsigned(gy));
    const bool full_tile = !v.rates && ((v.pc % 32u) == 0u);
    if (!full_tile) {
        if (v.rates) {
            gemm_w8a8_mma<0, -1, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(
                v, batch, q_x, k_pad32, x_scales, y, ld_y, ny);
        } else if (v.fixed.fine_bits == 0u) {
            gemm_w8a8_mma<0, 0, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(
                v, batch, q_x, k_pad32, x_scales, y, ld_y, ny);
        } else {
            gemm_w8a8_mma<0, -1, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(
                v, batch, q_x, k_pad32, x_scales, y, ld_y, ny);
        }
    } else if (v.fixed.nc == 32u) {
        #define W8_CASE_32(F) case F: gemm_w8a8_mma<32, F, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, k_pad32, x_scales, y, ld_y, ny); break
        switch (v.fixed.fine_bits) {
            W8_CASE_32(0); W8_CASE_32(1); W8_CASE_32(2); W8_CASE_32(3);
            W8_CASE_32(4); W8_CASE_32(5); W8_CASE_32(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef W8_CASE_32
    } else if (v.fixed.nc == 40u) {
        #define W8_CASE_40(F) case F: gemm_w8a8_mma<40, F, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, k_pad32, x_scales, y, ld_y, ny); break
        switch (v.fixed.fine_bits) {
            W8_CASE_40(0); W8_CASE_40(1); W8_CASE_40(2); W8_CASE_40(3);
            W8_CASE_40(4); W8_CASE_40(5);
            default: gemm_w8a8_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, k_pad32, x_scales, y, ld_y, ny); break;
        }
        #undef W8_CASE_40
    } else if (v.fixed.nc == 44u && v.fixed.fine_bits == 0u) {
        gemm_w8a8_mma<44, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, k_pad32, x_scales, y, ld_y, ny);
    } else if (v.fixed.fine_bits == 0u) {
        gemm_w8a8_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, k_pad32, x_scales, y, ld_y, ny);
    } else {
        gemm_w8a8_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, k_pad32, x_scales, y, ld_y, ny);
    }
    return status(cudaGetLastError());
}

template<class Y>
ftq_status launch_gemm_w8a8(Weights v, unsigned pr, uint32_t batch,
                            const int8_t *q_x, unsigned k_pad32, const float *x_scales,
                            Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream) {
    if (batch <= 8u)  return launch_gemm_w8a8_mma<1>(v, pr, batch, q_x, k_pad32, x_scales, y, ld_y, ny, stream);
    if (batch <= 16u) return launch_gemm_w8a8_mma<2>(v, pr, batch, q_x, k_pad32, x_scales, y, ld_y, ny, stream);
    if (batch <= 32u) return launch_gemm_w8a8_mma<4>(v, pr, batch, q_x, k_pad32, x_scales, y, ld_y, ny, stream);
    return launch_gemm_w8a8_mma<8>(v, pr, batch, q_x, k_pad32, x_scales, y, ld_y, ny, stream);
}

} // namespace

extern "C" {

ftq_status ftq_cuda_gemv_f32(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                             const float *x, float *y) {
    if (!x || !y) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    Buffer<float> dx, dy;
    FTQ_RETURN_IF_ERROR(dx.alloc(w->pc));
    FTQ_RETURN_IF_ERROR(dy.alloc(w->pr));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(dx.p, x, size_t(w->fmt.cols) * sizeof(float), cudaMemcpyHostToDevice));
    if (w->pc != w->fmt.cols)
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(dx.p + w->fmt.cols, 0, size_t(w->pc - w->fmt.cols) * sizeof(float)));
    if (w->signs_in_ptr)
        FTQ_RETURN_IF_ERROR(transform_rows(dx.p, w->pc / 128, 1, w->pc / 128, w->signs_in_ptr, true, nullptr));
    FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, dx.p, w->pc, dy.p, w->pr, nullptr));
    if (w->signs_out_ptr)
        FTQ_RETURN_IF_ERROR(transform_rows(dy.p, w->pr / 128, 1, w->pr / 128, w->signs_out_ptr, false, nullptr));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(y, dy.p, size_t(w->fmt.rows) * sizeof(float), cudaMemcpyDeviceToHost));
    FTQ_RETURN_IF_ERROR(dx.release());
    return dy.release();
}

ftq_status ftq_cuda_gemv_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    const uint16_t *x, uint16_t *y, void *cuda_stream) {
    if (!x || !y) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    bool overlap = ftq_internal::ranges_overlap(x, (uint64_t)w->fmt.cols * sizeof(uint16_t),
                                                y, (uint64_t)w->fmt.rows * sizeof(uint16_t));
    if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap)
        return launch_gemv(w->view(), w->pr, x, w->fmt.cols, y, w->fmt.rows, stream);

    // 仅 signs_in（常见于 MLP down/o_proj 或仅输入旋转）且无重叠时，融合 2 次 launch 且无需中间 FP32 缓冲。
    if (w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        uint16_t *packed = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, reinterpret_cast<void **>(&packed), size_t(w->pc) * sizeof(uint16_t), stream));
        auto enqueue_in = [&]() -> ftq_status {
            size_t in_blocks = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre(
                x, w->fmt.cols, packed, in_blocks, in_blocks, w->signs_in_ptr, stream));
            return launch_gemv(w->view(), w->pr, packed, w->pc, y, w->fmt.rows, stream);
        };
        ftq_status result = enqueue_in();
        ftq_status cleanup = free_scratch_async(ctx, packed, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    // 其余情形（signs_out 或 x/y 重叠）：单次 stream-ordered 分配 + 融合 pre/post FWHT。
    void *tmp_raw = nullptr;
    size_t out_bytes = size_t(w->pr) * sizeof(float);
    size_t packed_bytes = w->signs_in_ptr ? size_t(w->pc) * sizeof(uint16_t) : 0u;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, out_bytes + packed_bytes, stream));
    float *out = static_cast<float *>(tmp_raw);
    auto enqueue = [&]() -> ftq_status {
        const uint16_t *input = x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            uint16_t *packed = reinterpret_cast<uint16_t *>(out + w->pr);
            size_t in_blocks = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre(
                x, nx, packed, in_blocks, in_blocks, w->signs_in_ptr, stream));
            input = packed;
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, input, nx, out, w->pr, stream));
        if (w->signs_out_ptr) {
            size_t out_blocks = size_t(w->pr / 128u);
            return launch_fwht_f32_to_f16_post(
                out, y, w->fmt.rows, out_blocks, out_blocks, w->signs_out_ptr, stream);
        }
        return launch_convert_f32_to_f16_1d(out, w->fmt.rows, y, w->fmt.rows, stream);
    };
    ftq_status result = enqueue();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_gemm_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    uint32_t batch,
                                    const uint16_t *d_x, ptrdiff_t x_row_stride_bytes,
                                    uint16_t *d_y, ptrdiff_t y_row_stride_bytes,
                                    uint32_t gemm_flags, void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_E_UNSUPPORTED;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((x_row_stride_bytes & 1) != 0 || (y_row_stride_bytes & 1) != 0) return FTQ_E_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(uint16_t)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(uint16_t)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;
    if (batch == 0u) return FTQ_OK;
    if (batch > UINT32_MAX - 15u) return FTQ_E_BAD_SHAPE;
    if (!d_x || !d_y) return FTQ_E_INVALID_ARG;
    if (batch == 1u) return ftq_cuda_gemv_f16_device(ctx, w, d_x, d_y, cuda_stream);

    size_t span_x_elems = 0, span_y_elems = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_x), &span_x_elems) ||
        span_x_elems > SIZE_MAX - size_t(w->fmt.cols) ||
        !ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_y), &span_y_elems) ||
        span_y_elems > SIZE_MAX - size_t(w->fmt.rows)) {
        return FTQ_E_BAD_SHAPE;
    }
    span_x_elems += size_t(w->fmt.cols);
    span_y_elems += size_t(w->fmt.rows);
    if (span_x_elems > UINT64_MAX / sizeof(uint16_t) || span_y_elems > UINT64_MAX / sizeof(uint16_t)) {
        return FTQ_E_BAD_SHAPE;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const bool overlap = ftq_internal::ranges_overlap(d_x, uint64_t(span_x_elems) * sizeof(uint16_t),
                                                      d_y, uint64_t(span_y_elems) * sizeof(uint16_t));
    const unsigned k_pad32 = (w->pc + 31u) & ~31u;
    if (k_pad32 < w->pc) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((gemm_flags & FTQ_GEMM_ALLOW_W8A8) != 0u) &&
                           ftq_cuda_tensor_is_w8a8_eligible(w) && (k_pad32 <= 1048576u);

    if (want_w8a8) {
        size_t qx_elems = 0, qx_aligned = 0;
        size_t xsc_bytes = 0, xsc_aligned = 0;
        size_t packed_elems = 0, packed_bytes = 0, packed_aligned = 0;
        size_t out_elems = 0, out_bytes = 0, out_aligned = 0;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(k_pad32), &qx_elems) ||
            !align256_size(qx_elems, &qx_aligned) ||
            !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xsc_bytes) ||
            !align256_size(xsc_bytes, &xsc_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
        if (w->signs_in_ptr) {
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) ||
                !ftq_internal::safe_mul_size(packed_elems, sizeof(float), &packed_bytes) ||
                !align256_size(packed_bytes, &packed_aligned)) {
                return FTQ_E_BAD_SHAPE;
            }
        }
        const bool need_f32_out = (w->signs_out_ptr != nullptr) || overlap;
        if (need_f32_out) {
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
                !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
                !align256_size(out_bytes, &out_aligned)) {
                return FTQ_E_BAD_SHAPE;
            }
        }
        size_t total_bytes = 0;
        if (!ftq_internal::safe_add_size(qx_aligned, xsc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, packed_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, out_aligned, &total_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }

        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        uint8_t *cursor = static_cast<uint8_t *>(tmp_raw);
        int8_t *q_x = reinterpret_cast<int8_t *>(cursor); cursor += qx_aligned;
        float *x_scales = reinterpret_cast<float *>(cursor); cursor += xsc_aligned;
        float *packed_f32 = packed_aligned ? reinterpret_cast<float *>(cursor) : nullptr; cursor += packed_aligned;
        float *out = out_aligned ? reinterpret_cast<float *>(cursor) : nullptr;

        auto enqueue = [&]() -> ftq_status {
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f16_to_f32_pre_batch(
                    d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, stream));
                FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                    packed_f32, ptrdiff_t(w->pc), w->pc, k_pad32, batch, q_x, x_scales, stream));
            } else {
                FTQ_RETURN_IF_ERROR(launch_quantize_f16_to_i8_rows(
                    d_x, ld_x, w->fmt.cols, k_pad32, batch, q_x, x_scales, stream));
            }

            if (!need_f32_out) {
                return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                        d_y, ld_y, w->fmt.rows, stream);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                                 out, ptrdiff_t(w->pr), w->pr, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f16_post_batch(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
            }
            return launch_convert_2d_f32_to_f16(
                out, w->pr, d_y, ld_y, batch, w->fmt.rows, stream);
        };
        ftq_status result = enqueue();
        ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    const bool allow_mma = (ctx->prop.major >= 8 && w->fp16_mma_safe);
    if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        return launch_gemm_f16(w->view(), w->pr, batch, d_x, ld_x, w->fmt.cols, d_y, ld_y, w->fmt.rows, allow_mma, stream);
    }

    size_t packed_elems = 0, packed_bytes = 0;
    if (w->signs_in_ptr) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) ||
            !ftq_internal::safe_mul_size(packed_elems, sizeof(uint16_t), &packed_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }
    }

    if (w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        uint16_t *packed = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, reinterpret_cast<void **>(&packed), packed_bytes, stream));
        auto enqueue_in = [&]() -> ftq_status {
            size_t in_bpr = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre_batch(
                d_x, ld_x, w->fmt.cols, packed, batch, in_bpr, w->signs_in_ptr, stream));
            return launch_gemm_f16(w->view(), w->pr, batch, packed, ptrdiff_t(w->pc), w->pc,
                                   d_y, ld_y, w->fmt.rows, allow_mma, stream);
        };
        ftq_status result = enqueue_in();
        ftq_status cleanup = free_scratch_async(ctx, packed, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    size_t out_elems = 0, out_bytes = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
        !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
        out_bytes > SIZE_MAX - packed_bytes) {
        return FTQ_E_BAD_SHAPE;
    }

    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, out_bytes + packed_bytes, stream));
    float *out = static_cast<float *>(tmp_raw);
    auto enqueue = [&]() -> ftq_status {
        const uint16_t *input = d_x;
        ptrdiff_t in_ld = ld_x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            uint16_t *packed = reinterpret_cast<uint16_t *>(out + out_elems);
            size_t in_bpr = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre_batch(
                d_x, ld_x, nx, packed, batch, in_bpr, w->signs_in_ptr, stream));
            input = packed;
            in_ld = ptrdiff_t(w->pc);
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, input, in_ld, nx,
                                            out, ptrdiff_t(w->pr), w->pr, allow_mma, stream));
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            return launch_fwht_f32_to_f16_post_batch(
                out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
        }
        return launch_convert_2d_f32_to_f16(
            out, w->pr, d_y, ld_y, batch, w->fmt.rows, stream);
    };
    ftq_status result = enqueue();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_gemm_f32_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    uint32_t batch,
                                    const float *d_x, ptrdiff_t x_row_stride_bytes,
                                    float *d_y, ptrdiff_t y_row_stride_bytes,
                                    uint32_t gemm_flags, void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_E_UNSUPPORTED;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_E_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;
    if (batch == 0u) return FTQ_OK;
    if (batch > UINT32_MAX - 15u) return FTQ_E_BAD_SHAPE;
    if (!d_x || !d_y) return FTQ_E_INVALID_ARG;

    size_t span_x_elems = 0, span_y_elems = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_x), &span_x_elems) ||
        span_x_elems > SIZE_MAX - size_t(w->fmt.cols) ||
        !ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_y), &span_y_elems) ||
        span_y_elems > SIZE_MAX - size_t(w->fmt.rows)) {
        return FTQ_E_BAD_SHAPE;
    }
    span_x_elems += size_t(w->fmt.cols);
    span_y_elems += size_t(w->fmt.rows);
    if (span_x_elems > UINT64_MAX / sizeof(float) || span_y_elems > UINT64_MAX / sizeof(float)) {
        return FTQ_E_BAD_SHAPE;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const bool overlap = ftq_internal::ranges_overlap(d_x, uint64_t(span_x_elems) * sizeof(float),
                                                      d_y, uint64_t(span_y_elems) * sizeof(float));

    if (batch == 1u) {
        if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
            return launch_gemv(w->view(), w->pr, d_x, w->fmt.cols, d_y, w->fmt.rows, stream);
        }
        const bool need_out = (w->signs_out_ptr != nullptr) || overlap;
        size_t out_aligned = 0u, packed_aligned = 0u;
        if (need_out && !align256_size(size_t(w->pr) * sizeof(float), &out_aligned)) return FTQ_E_BAD_SHAPE;
        if (w->signs_in_ptr && !align256_size(size_t(w->pc) * sizeof(float), &packed_aligned)) return FTQ_E_BAD_SHAPE;
        size_t total_bytes = 0u;
        if (!ftq_internal::safe_add_size(out_aligned, packed_aligned, &total_bytes)) return FTQ_E_BAD_SHAPE;
        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        float *out = out_aligned ? static_cast<float *>(tmp_raw) : nullptr;
        float *packed = packed_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + out_aligned) : nullptr;
        auto enqueue_b1 = [&]() -> ftq_status {
            const float *in_p = d_x;
            unsigned nx = w->fmt.cols;
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                    d_x, ld_x, w->fmt.cols, packed, 1u, in_bpr, w->signs_in_ptr, nullptr, stream));
                in_p = packed;
                nx = w->pc;
            }
            FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, in_p, nx,
                                            need_out ? out : d_y,
                                            need_out ? w->pr : w->fmt.rows, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f32_post_batch(
                    out, d_y, ld_y, w->fmt.rows, 1u, out_bpr, w->signs_out_ptr, stream);
            } else if (overlap) {
                return launch_copy_2d_f32(
                    out, ptrdiff_t(w->pr), d_y, ld_y, 1u, w->fmt.rows, stream);
            }
            return FTQ_OK;
        };
        ftq_status res = enqueue_b1();
        ftq_status cl = free_scratch_async(ctx, tmp_raw, stream);
        return res == FTQ_OK ? cl : res;
    }

    const unsigned k_pad32 = (w->pc + 31u) & ~31u;
    if (k_pad32 < w->pc) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((gemm_flags & FTQ_GEMM_ALLOW_W8A8) != 0u) &&
                           ftq_cuda_tensor_is_w8a8_eligible(w) && (k_pad32 <= 1048576u);
    const bool allow_f16_mma = (!want_w8a8) && ((gemm_flags & FTQ_GEMM_ALLOW_FP16) != 0u) &&
                               (ctx->prop.major >= 8) && w->fp16_mma_safe;
    const bool need_f32_out = (w->signs_out_ptr != nullptr) || overlap;

    if (want_w8a8) {
        size_t qx_elems = 0, qx_aligned = 0, xsc_bytes = 0, xsc_aligned = 0;
        size_t packed_elems = 0, packed_bytes = 0, packed_aligned = 0;
        size_t out_elems = 0, out_bytes = 0, out_aligned = 0;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(k_pad32), &qx_elems) ||
            !align256_size(qx_elems, &qx_aligned) ||
            !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xsc_bytes) ||
            !align256_size(xsc_bytes, &xsc_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
        if (w->signs_in_ptr) {
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) ||
                !ftq_internal::safe_mul_size(packed_elems, sizeof(float), &packed_bytes) ||
                !align256_size(packed_bytes, &packed_aligned)) {
                return FTQ_E_BAD_SHAPE;
            }
        }
        if (need_f32_out) {
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
                !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
                !align256_size(out_bytes, &out_aligned)) {
                return FTQ_E_BAD_SHAPE;
            }
        }
        size_t total_bytes = 0;
        if (!ftq_internal::safe_add_size(qx_aligned, xsc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, packed_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, out_aligned, &total_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }

        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        uint8_t *cursor = static_cast<uint8_t *>(tmp_raw);
        int8_t *q_x = reinterpret_cast<int8_t *>(cursor); cursor += qx_aligned;
        float *x_scales = reinterpret_cast<float *>(cursor); cursor += xsc_aligned;
        float *packed_f32 = packed_aligned ? reinterpret_cast<float *>(cursor) : nullptr; cursor += packed_aligned;
        float *out = out_aligned ? reinterpret_cast<float *>(cursor) : nullptr;

        auto enqueue = [&]() -> ftq_status {
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                    d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, nullptr, stream));
                FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                    packed_f32, ptrdiff_t(w->pc), w->pc, k_pad32, batch, q_x, x_scales, stream));
            } else {
                FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                    d_x, ld_x, w->fmt.cols, k_pad32, batch, q_x, x_scales, stream));
            }

            if (!need_f32_out) {
                return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                        d_y, ld_y, w->fmt.rows, stream);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                                 out, ptrdiff_t(w->pr), w->pr, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f32_post_batch(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
            }
            return launch_copy_2d_f32(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows, stream);
        };
        ftq_status result = enqueue();
        ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    if (allow_f16_mma) {
        const unsigned in_cols = w->signs_in_ptr ? w->pc : w->fmt.cols;
        size_t x16_elems = 0, x16_bytes = 0, x16_aligned = 0;
        size_t f16_sc_bytes = 0, f16_sc_aligned = 0, f16_inv_aligned = 0;
        size_t out_elems = 0, out_bytes = 0, out_aligned = 0;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(in_cols), &x16_elems) ||
            !ftq_internal::safe_mul_size(x16_elems, sizeof(uint16_t), &x16_bytes) ||
            !align256_size(x16_bytes, &x16_aligned) ||
            !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &f16_sc_bytes) ||
            !align256_size(f16_sc_bytes, &f16_sc_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
        f16_inv_aligned = f16_sc_aligned;
        if (need_f32_out) {
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
                !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
                !align256_size(out_bytes, &out_aligned)) {
                return FTQ_E_BAD_SHAPE;
            }
        }
        size_t total_bytes = 0;
        if (!ftq_internal::safe_add_size(x16_aligned, f16_sc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, f16_inv_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, out_aligned, &total_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }

        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        uint8_t *cur16 = static_cast<uint8_t *>(tmp_raw);
        uint16_t *x16 = reinterpret_cast<uint16_t *>(cur16); cur16 += x16_aligned;
        float *f16_scales = reinterpret_cast<float *>(cur16); cur16 += f16_sc_aligned;
        float *f16_inv_scales = reinterpret_cast<float *>(cur16); cur16 += f16_inv_aligned;
        float *out = out_aligned ? reinterpret_cast<float *>(cur16) : nullptr;

        auto enqueue_f16 = [&]() -> ftq_status {
            const float safe_limit = w->signs_in_ptr ? 5789.0f : 65504.0f;
            FTQ_RETURN_IF_ERROR(launch_compute_fp16_row_scales_f32(
                d_x, ld_x, w->fmt.cols, batch, safe_limit, f16_scales, f16_inv_scales, stream));
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f16(
                    d_x, ld_x, w->fmt.cols, x16, batch, in_bpr, w->signs_in_ptr, f16_inv_scales, stream));
            } else {
                FTQ_RETURN_IF_ERROR(launch_convert_2d_f32_to_f16_in(
                    d_x, ld_x, x16, batch, in_cols, f16_inv_scales, stream));
            }

            if (!need_f32_out) {
                return launch_gemm_f16(w->view(), w->pr, batch, x16, ptrdiff_t(in_cols), in_cols,
                                       d_y, ld_y, w->fmt.rows, true, stream, f16_scales);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, x16, ptrdiff_t(in_cols), in_cols,
                                                out, ptrdiff_t(w->pr), w->pr, true, stream, f16_scales));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f32_post_batch(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
            }
            return launch_copy_2d_f32(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows, stream);
        };
        ftq_status result = enqueue_f16();
        ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    /* Strict pure-F32 path (flags == 0 or fallback when ALLOW_FP16 is unset) */
    const unsigned gy_simt = std::min<unsigned>(65535u, (batch + 15u) / 16u);
    const unsigned ny_out = need_f32_out ? w->pr : w->fmt.rows;
    const dim3 g_simt((ny_out + 15u) / 16u, gy_simt);

    if (!w->signs_in_ptr && !need_f32_out) {
        gemm_f32_simt_kernel<<<g_simt, gemv_threads, 0, stream>>>(
            w->view(), batch, d_x, ld_x, w->fmt.cols, d_y, ld_y, w->fmt.rows);
        return status(cudaGetLastError());
    }

    size_t packed_elems = 0, packed_bytes = 0, packed_aligned = 0;
    size_t out_elems = 0, out_bytes = 0, out_aligned = 0;
    if (w->signs_in_ptr) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) ||
            !ftq_internal::safe_mul_size(packed_elems, sizeof(float), &packed_bytes) ||
            !align256_size(packed_bytes, &packed_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    }
    if (need_f32_out) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
            !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
            !align256_size(out_bytes, &out_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    }
    size_t total_bytes = 0;
    if (!ftq_internal::safe_add_size(packed_aligned, out_aligned, &total_bytes)) return FTQ_E_BAD_SHAPE;
    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
    float *packed_f32 = packed_aligned ? static_cast<float *>(tmp_raw) : nullptr;
    float *out = out_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + packed_aligned) : nullptr;

    auto enqueue_simt = [&]() -> ftq_status {
        const float *in_p = d_x;
        ptrdiff_t in_ld = ld_x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            size_t in_bpr = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, nullptr, stream));
            in_p = packed_f32;
            in_ld = ptrdiff_t(w->pc);
            nx = w->pc;
        }
        gemm_f32_simt_kernel<<<g_simt, gemv_threads, 0, stream>>>(
            w->view(), batch, in_p, in_ld, nx,
            need_f32_out ? out : d_y,
            need_f32_out ? ptrdiff_t(w->pr) : ld_y,
            ny_out);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            return launch_fwht_f32_to_f32_post_batch(
                out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
        } else if (overlap) {
            return launch_copy_2d_f32(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows, stream);
        }
        return FTQ_OK;
    };
    ftq_status result = enqueue_simt();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_bench_gemv(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                               uint32_t iters, double *best_us, double *out_payload_gbytes_per_sec) {
    if (!iters || !best_us || !out_payload_gbytes_per_sec) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    size_t target = std::max(size_t(512) << 20, size_t(ctx->prop.l2CacheSize) * 2);
    size_t copies = std::max<size_t>(2, 1 + (target - 1) / w->packed_payload_bytes);
    // Visit one copy per 256-byte region before visiting a neighbor.
    // Otherwise a tiny tensor can share an L2 line with the previous sample.
    size_t lanes = 1 + 255 / w->packed_payload_bytes;
    copies = ((copies + lanes - 1) / lanes) * lanes;
    if (copies > SIZE_MAX / w->payload_storage_bytes) return FTQ_E_OUT_OF_MEMORY;
    Buffer<uint8_t> pool;
    Buffer<uint16_t> x, y;
    FTQ_RETURN_IF_ERROR(pool.alloc(copies * w->payload_storage_bytes));
    if (!w->rates.p && w->tile_row_pitch_bytes > w->tile_row_width_bytes) {
        /* Copy only valid bytes per tile-row so borrowed pitched buffers never over-read the last row. */
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(pool.p, 0, w->payload_storage_bytes));
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy2D(pool.p, w->tile_row_pitch_bytes, w->payload_ptr, w->tile_row_pitch_bytes,
                                              w->tile_row_width_bytes, w->pr / 16, cudaMemcpyDeviceToDevice));
    } else {
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(pool.p, w->payload_ptr, w->readable_payload_bytes, cudaMemcpyDeviceToDevice));
    }
    // Double initialized copies on each pass, even for very small tensors.
    for (size_t used = 1; used < copies;) {
        size_t take = std::min(used, copies - used);
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(
            pool.p + used * w->payload_storage_bytes, pool.p,
            take * w->payload_storage_bytes, cudaMemcpyDeviceToDevice));
        used += take;
    }
    std::unique_ptr<uint16_t[]> ones(new (std::nothrow) uint16_t[w->pc]);
    if (!ones) return FTQ_E_OUT_OF_MEMORY;
    std::fill_n(ones.get(), w->pc, uint16_t(0x3c00));
    FTQ_RETURN_IF_ERROR(x.upload(ones.get(), w->pc));
    FTQ_RETURN_IF_ERROR(y.alloc(w->pr));
    struct Event {
        cudaEvent_t e = nullptr;
        ftq_status release() {
            cudaEvent_t owned = e;
            e = nullptr;
            return owned ? status(cudaEventDestroy(owned)) : FTQ_OK;
        }
        ~Event() { (void)release(); }
    } start, stop;
    FTQ_CUDA_RETURN_IF_ERROR(cudaEventCreate(&start.e));
    FTQ_CUDA_RETURN_IF_ERROR(cudaEventCreate(&stop.e));
    Weights v = w->view();
    double best = std::numeric_limits<double>::infinity();
    const size_t regions = copies / lanes;
    // For tiny matrices, keep walking the cold pool across batches instead of
    // submitting millions of launches around a single pair of events.
    const size_t batchCopies = std::min<size_t>(copies, 1024);
    size_t slot = 0;
    for (uint64_t batch = 0; batch < uint64_t(iters) + 2; ++batch) {
        if (batch >= 2) FTQ_CUDA_RETURN_IF_ERROR(cudaEventRecord(start.e));
        for (size_t i = 0; i < batchCopies; ++i) {
            size_t copy = (slot % regions) * lanes + slot / regions;
            v.payload = pool.p + copy * w->payload_storage_bytes;
            if (++slot == copies) slot = 0;
            FTQ_RETURN_IF_ERROR(launch_gemv(v, w->pr, x.p, w->pc, y.p, w->pr, nullptr));
        }
        if (batch < 2) continue;
        FTQ_CUDA_RETURN_IF_ERROR(cudaEventRecord(stop.e));
        FTQ_CUDA_RETURN_IF_ERROR(cudaEventSynchronize(stop.e));
        float ms;
        FTQ_CUDA_RETURN_IF_ERROR(cudaEventElapsedTime(&ms, start.e, stop.e));
        if (ms > 0) best = std::min(best, double(ms) * 1000 / batchCopies);
    }
    if (!std::isfinite(best)) return FTQ_E_BACKEND;
    FTQ_RETURN_IF_ERROR(stop.release());
    FTQ_RETURN_IF_ERROR(start.release());
    FTQ_RETURN_IF_ERROR(y.release());
    FTQ_RETURN_IF_ERROR(x.release());
    FTQ_RETURN_IF_ERROR(pool.release());
    *best_us = best;
    *out_payload_gbytes_per_sec = double(w->packed_payload_bytes) / (best * 1000);
    return FTQ_OK;
}

} // extern "C"
