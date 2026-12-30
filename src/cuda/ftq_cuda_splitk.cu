// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_splitk.cuh"

namespace ftq_cuda_internal {
namespace {

// A warp owns 16 output columns and BM token rows in one independent K slice.
// Store MMA fragments intact so every warp writes consecutive float4s.
template<int FB, int StaticCount, int BM, int Warps, int Step>
__global__ void splitk_mma(Weights w, unsigned batch, const uint16_t *x, float4 *partials, unsigned slice_tiles) {
    const unsigned count = StaticCount ? StaticCount : slice_tiles;
    const unsigned N = gridDim.x * (16 * Warps);
    constexpr unsigned chunks = BM / 8;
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
    // A second pair pays off only on mid-sized 4-bit tiles on SM89.
    constexpr bool unroll_pairs = FB == 2 && (BM == 32 || BM == 48 || (BM == 64 && Warps == 4));
    constexpr int loop_unroll = Step == 2 ? (unroll_pairs ? 2 : 1) :
                                BM >= 96 ? 4 : (BM == 64 && StaticCount % 5 == 0 ? 5 : 8);
    #pragma unroll loop_unroll
    for (unsigned i = 0; i < count; i += Step) {
        const unsigned base = blockIdx.z * count + i;
        uint32_t a[Step][4];
        #pragma unroll
        for (unsigned k = 0; k < Step; ++k) {
            const unsigned tc = base + k;
            const auto *p = row + tc * tile_words;
            const uint32_t coarse = load_coarse_word_warp_t<32>(p, 0, lane);
            const auto fine = load_fine_warp_t<FB>(p + 16, FB, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned r = g + (j & 1) * 8, col = t + (j / 2) * 4;
                const unsigned state = extract_state_warp_t<32>(coarse, 0, 0, 8 * r + col);
                const auto fr = load_fine_row_warp_t<FB, true>(fine, FB, r);
                a[k][j] = decode_mma_a_pair_h2_lut<FB>(lut, fs, state, fr, FB, col, 21, 1023,
                                                       __float2half2_rn(0), __float2half2_rn(0));
            }
        }
        #pragma unroll
        for (unsigned ch = 0; ch < chunks; ++ch) {
            // Replicate the last input for unused lanes. Stores and reduction mask the tail.
            const unsigned m = min(m0 + ch * 8 + g, batch - 1u);
            const unsigned slot = (base / Step * batch + m) * 4 + t;
            if constexpr (Step == 2) {
                const auto b = reinterpret_cast<const uint4 *>(x)[slot];
                mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3],
                                     a[0][0], a[0][1], a[0][2], a[0][3], b.x, b.y);
                mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3],
                                     a[1][0], a[1][1], a[1][2], a[1][3], b.z, b.w);
            } else {
                const auto b = reinterpret_cast<const uint2 *>(x)[slot];
                mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3],
                                     a[0][0], a[0][1], a[0][2], a[0][3], b.x, b.y);
            }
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
__global__ void splitk_reduce(const float4 *partials, unsigned batch, const float *ws,
                              const float *xs, const uint8_t *signs, uint16_t *y) {
    __shared__ float panel[8][132];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned r = warp * 16 + lane / 4, t = 2 * (lane % 4);
    const unsigned N = gridDim.x * 128;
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

ftq_status launch_dual_fwht_splitk(Weights w, unsigned batch, unsigned rows,
                                   const uint16_t *x, const float *scales, float *partials,
                                   const uint8_t *signs, uint16_t *y, cudaStream_t stream) {
    auto *p = reinterpret_cast<float4 *>(partials);
    return visit_fwht_tile(rows, w.pc, batch, [&](auto layout) -> ftq_status {
        if constexpr (std::is_same_v<decltype(layout), std::nullptr_t>) {
            return FTQ_ERROR_BAD_SHAPE;
        } else {
            constexpr int S = layout.splits, BM = layout.tile, W = layout.warps;
            // Reuse the large-tile kernel across K lengths. A runtime trip count
            // also keeps the compiler from expanding the entire inner loop.
            constexpr int step = splitk_pairs_k(16 * S * layout.count) ? 2 : 1;
            static_assert(layout.count % step == 0);
            constexpr int C = step == 2 || BM >= 96 ? 0 : layout.count;
            const dim3 grid(rows / (16 * W), (batch + BM - 1) / BM, S);
            if (w.fixed.fine_bits == 1)
                splitk_mma<1, C, BM, W, step><<<grid, W * 32, 0, stream>>>(w, batch, x, p, layout.count);
            else
                splitk_mma<2, C, BM, W, step><<<grid, W * 32, 0, stream>>>(w, batch, x, p, layout.count);
            FTQ_RETURN_IF_ERROR(status(cudaGetLastError()));
            splitk_reduce<S><<<dim3(rows / 128, (batch + 7) / 8), 256, 0, stream>>>(
                p, batch, w.scales, scales, signs, y);
            return status(cudaGetLastError());
        }
    });
}

} // namespace ftq_cuda_internal
