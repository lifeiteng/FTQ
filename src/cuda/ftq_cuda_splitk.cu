// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_splitk.cuh"

namespace ftq_cuda_internal {
namespace {

constexpr unsigned N = splitk_n;
constexpr unsigned K = splitk_k;

// A warp owns 16 output columns and BM token rows in one independent K slice.
// Store MMA fragments intact so every warp writes consecutive float4s.
template<int FB, int Splits, int BM, int Warps>
__global__ void splitk_q_mma(Weights w, unsigned batch, const uint16_t *x, float4 *partials) {
    static_assert(K % (Splits * 16) == 0 && BM % 8 == 0 && N % (16 * Warps) == 0);
    constexpr unsigned chunks = BM / 8;
    constexpr unsigned count = K / (16 * Splits);
    constexpr unsigned tile_words = 16 + 8 * FB;
    __shared__ __align__(16) uint32_t lut[1024];
    __shared__ FineStorageH2<FB> fs;
    init_fine_tables_h2(fs.ft, FB, threadIdx.x, w.fixed.fine_delta);
    load_lut_h2_smem<Warps * 32>(lut, w);
    const unsigned lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const unsigned tr = blockIdx.x * Warps + threadIdx.x / 32;
    const unsigned m0 = blockIdx.y * BM;
    const auto *row = reinterpret_cast<const uint32_t *>(w.payload + tr * w.tile_row_pitch_bytes);
    float c[chunks][4] = {};
    #pragma unroll (BM == 64 ? 5 : 8)
    for (unsigned i = 0; i < count; ++i) {
        const unsigned tc = blockIdx.z * count + i;
        const auto *p = row + tc * tile_words;
        const uint32_t coarse = load_coarse_word_warp_t<32>(p, 0, lane);
        const auto fine = load_fine_warp_t<FB>(p + 16, FB, lane);
        uint32_t a[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned r = g + (j & 1) * 8, col = t + (j / 2) * 4;
            const unsigned state = extract_state_warp_t<32>(coarse, 0, 0, 8 * r + col);
            const auto fr = load_fine_row_warp_t<FB, true>(fine, FB, r);
            a[j] = decode_mma_a_pair_h2_lut<FB>(lut, fs, state, fr, FB, col, 21, 1023,
                                                __float2half2_rn(0), __float2half2_rn(0));
        }
        #pragma unroll
        for (unsigned ch = 0; ch < chunks; ++ch) {
            // Replicate the last input for unused lanes. Stores and reduction mask the tail.
            const unsigned m = min(m0 + ch * 8 + g, batch - 1u);
            const auto b = reinterpret_cast<const uint2 *>(x)[(tc * batch + m) * 4 + t];
            mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3],
                                 a[0], a[1], a[2], a[3], b.x, b.y);
        }
    }
    const unsigned groups = (batch + 7) / 8;
    #pragma unroll
    for (unsigned ch = 0; ch < chunks; ++ch) {
        const unsigned group = m0 / 8 + ch;
        if (group < groups) {
            const unsigned slot = ((blockIdx.z * groups + group) * (N / 16) + tr) * 32 + lane;
            partials[slot] = make_float4(c[ch][0], c[ch][1], c[ch][2], c[ch][3]);
        }
    }
}

// Eight warps transpose one 8 x 128 panel. Each output warp then owns one
// token's complete FWHT, including the partial last panel.
template<int Splits>
__global__ void splitk_q_reduce(const float4 *partials, unsigned batch, const float *ws,
                                const float *xs, const uint8_t *signs, uint16_t *y) {
    __shared__ float panel[8][132];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned r = warp * 16 + lane / 4, t = 2 * (lane % 4);
    const unsigned stride = gridDim.y * N * 2;
    const unsigned offset = blockIdx.y * N * 2 + blockIdx.x * 256 + threadIdx.x;
    float4 sum = partials[offset];
    #pragma unroll
    for (int s = 1; s < Splits; ++s) {
        float4 v = partials[s * stride + offset];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    panel[t][r] = sum.x;
    panel[t + 1][r] = sum.y;
    panel[t][r + 8] = sum.z;
    panel[t + 1][r + 8] = sum.w;
    __syncthreads();
    const unsigned m = blockIdx.y * 8 + warp;
    if (m >= batch) return;
    const unsigned n = blockIdx.x * 128 + lane;
    float a[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = panel[warp][lane + 32 * j] * ws[n + 32 * j] * xs[m];
    #pragma unroll
    for (int d = 1; d <= 16; d *= 2) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = __shfl_xor_sync(full, a[j], d);
            a[j] = lane & d ? v - a[j] : a[j] + v;
        }
    }
    butterfly(a[0], a[1]);
    butterfly(a[2], a[3]);
    butterfly(a[0], a[2]);
    butterfly(a[1], a[3]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned col = n + j * 32;
        const bool neg = (signs[col / 8] >> (col % 8)) & 1u;
        write_value(y + m * N + col, a[j] * (neg ? -0.08838834764831844f : 0.08838834764831844f));
    }
}

} // namespace

ftq_status launch_dual_fwht_splitk(Weights w, unsigned batch,
                                   const uint16_t *x, const float *scales, float *partials,
                                   const uint8_t *signs, uint16_t *y, cudaStream_t stream) {
    auto *p = reinterpret_cast<float4 *>(partials);
    auto launch = [&](auto tile) -> ftq_status {
        constexpr int S = splitk_count, BM = decltype(tile)::value, W = 8;
        const dim3 grid(N / (16 * W), (batch + BM - 1) / BM, S);
        if (w.fixed.fine_bits == 1)
            splitk_q_mma<1, S, BM, W><<<grid, W * 32, 0, stream>>>(w, batch, x, p);
        else
            splitk_q_mma<2, S, BM, W><<<grid, W * 32, 0, stream>>>(w, batch, x, p);
        FTQ_RETURN_IF_ERROR(status(cudaGetLastError()));
        splitk_q_reduce<S><<<dim3(N / 128, (batch + 7) / 8), 256, 0, stream>>>(
            p, batch, w.scales, scales, signs, y);
        return status(cudaGetLastError());
    };
    // Two 48-row tiles avoid computing a full second 64-row tile just above M=64.
    if (batch > 64 && batch <= 96) return launch(std::integral_constant<int, 48>{});
    return launch(std::integral_constant<int, 64>{});
}

} // namespace ftq_cuda_internal
