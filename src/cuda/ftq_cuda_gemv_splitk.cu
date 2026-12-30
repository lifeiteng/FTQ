// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_gemv_splitk.cuh"

namespace ftq_cuda_internal {
namespace {

// Each warp rotates 128 input values. Contiguous groups of four elements
// keep the two lowest butterfly stages in registers. Preserve the FP32
// intermediate range even for inputs close to the largest finite half.
__device__ __forceinline__ float4 rotate_input(const uint16_t *x, const uint8_t *signs, unsigned lane) {
    const unsigned mask = signs[lane / 2] >> (4 * (lane % 2));
    const uint2 v = reinterpret_cast<const uint2 *>(x)[lane];
    const float2 lo = __half22float2(as_half2(v.x)), hi = __half22float2(as_half2(v.y));
    float a[4] = {lo.x, lo.y, hi.x, hi.y};
    #pragma unroll
    for (int i = 0; i < 4; i++) if ((mask >> i) & 1) a[i] = -a[i];
    butterfly(a[0], a[1]);
    butterfly(a[2], a[3]);
    butterfly(a[0], a[2]);
    butterfly(a[1], a[3]);
    #pragma unroll
    for (int d = 1; d <= 16; d *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float b = __shfl_xor_sync(full, a[i], d);
            a[i] = (lane & d) ? b - a[i] : a[i] + b;
        }
    }
    constexpr float scale = 0.08838834764831844f;
    return make_float4(a[0] * scale, a[1] * scale, a[2] * scale, a[3] * scale);
}

// A CTA shares the LUT and rotated input across two adjacent 16-row tiles.
// The K stride follows the original GEMV warp order, so the second kernel
// can reduce the FP32 planes in that same order without global atomics.
template<int FB, unsigned PlanesK, unsigned Iterations>
__global__ void __launch_bounds__(256) gemv_partials(
    Weights w, const uint16_t *x, const uint8_t *signs, float *out, unsigned rows) {
    constexpr unsigned warps = 4;
    const unsigned tid = threadIdx.x, lane = tid % 32, r = lane % 16;
    const unsigned tr = blockIdx.x * 2 + tid / 128;
    const unsigned warp = (tid / 32) % warps;
    const unsigned plane = blockIdx.y * warps + warp;
    const auto *row = reinterpret_cast<const uint32_t *>(w.payload + tr * w.tile_row_pitch_bytes);
    // Issue the first payload reads before rotating the input. Keep one
    // pair in flight during each dot product without staging the entire row.
    auto load = [&](unsigned i, unsigned &state, unsigned &codes) {
        const unsigned tc = 2 * (plane + i * PlanesK) + lane / 16;
        const auto *tile = row + tc * (16 + FB * 8);
        state = tile[r];
        if constexpr (FB == 1) codes = reinterpret_cast<const uint16_t *>(tile + 16)[r];
        else codes = tile[16 + r];
    };
    unsigned current, codes;
    load(0, current, codes);
    __shared__ uint4 lut[256];
    __shared__ float2 fine[16];
    __shared__ float4 input[Iterations][32];
    lut[tid] = reinterpret_cast<const uint4 *>(w.lut_h2)[tid];
    if constexpr (FB == 2) {
        if (tid < 16) fine[tid] = make_float2(4.f + float(tid % 4), 4.f + float(tid / 4));
    }
    #pragma unroll
    for (unsigned i = tid / 32; i < Iterations; i += 8) {
        const unsigned offset = blockIdx.y * 128 + i * PlanesK * 32;
        input[i][lane] = rotate_input(x + offset, signs + offset / 8, lane);
    }
    __syncthreads();

    float coarse = 0, low = 0, high = 0;
    w.lut_shift = 21;
    w.lut_mask = 1023;
    #pragma unroll 1
    for (unsigned i = 0; i < Iterations; i++) {
        const unsigned curr = current, word = codes;
        if (i + 1 < Iterations) load(i + 1, current, codes);
        const unsigned prev = __shfl_sync(full, curr, (lane & 16) | ((r - 1) & 15));
        unsigned states[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) states[j] = __funnelshift_r(curr, prev, 28 - 4 * j) & 65535;
        const float4 *v = &input[i][warp * 8 + (lane / 16) * 4];
        const auto *table = reinterpret_cast<const uint32_t *>(lut);
        Planes bits{};
        if constexpr (FB == 1) {
            bits.one = word;
            dot_tile_f32_fast<1, true>(reinterpret_cast<const float *>(v), 16, table, states, bits, 1,
                                       w, coarse, low, high);
        } else {
            // Decode two biased 2-bit fields with one shared load. Keep the
            // same multiply-add order and bias correction as dot_tile_x2_fast.
            float2 pairs[8];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                pairs[2 * j] = {v[j].x, v[j].y};
                pairs[2 * j + 1] = {v[j].z, v[j].w};
            }
            dot_tile_x2_fast<0>(pairs, table, states, bits, 0, 21, 1023, coarse, low, high);
            float a = 0, b = 0;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 f = fine[(word >> (4 * j)) & 15];
                a = fmaf(f.x, pairs[j].x, a);
                b = fmaf(f.y, pairs[j].y, b);
            }
            low += fmaf(-11.f, tile_sum_x2(pairs), 2.f * (a + b));
        }
    }
    coarse += 0.5f * w.fixed.fine_delta * low;
    coarse += __shfl_xor_sync(full, coarse, 16);
    if (lane < 16) out[plane * rows + tr * 16 + r] = coarse;
}

template<unsigned PlanesK>
__global__ void gemv_output(const float *out, unsigned rows, const float *scales,
                            const uint8_t *signs, uint16_t *y) {
    const unsigned t = threadIdx.x, row = blockIdx.x * 128 + t;
    float a = 0;
    #pragma unroll
    for (unsigned j = 0; j < PlanesK; j++) a += out[j * rows + row];
    a *= scales[row];
    #pragma unroll
    for (int d = 1; d <= 16; d *= 2) {
        const float b = __shfl_xor_sync(full, a, d);
        a = (t & d) ? b - a : a + b;
    }
    // Finish both cross-warp stages from one immutable shared snapshot.
    __shared__ float vals[128];
    vals[t] = a;
    __syncthreads();
    const float b = vals[t ^ 32], c = vals[t ^ 64], d = vals[t ^ 96];
    a = (t & 32) ? b - a : a + b;
    const float other = (t & 32) ? d - c : c + d;
    a = (t & 64) ? other - a : a + other;
    const bool neg = ((signs[row / 8] >> (t & 7)) & 1) != 0;
    write_value(y + row, a * (neg ? -0.08838834764831844f : 0.08838834764831844f));
}

template<unsigned PlanesK, unsigned K>
ftq_status run_gemv(const ftq_cuda_tensor *w, const uint16_t *x, uint16_t *y,
                    float *partials, cudaStream_t stream) {
    static_assert(K % (32 * PlanesK) == 0 && PlanesK % 4 == 0);
    const dim3 grid(w->pr / 32, PlanesK / 4);
    auto launch = [&](auto fb) {
        gemv_partials<decltype(fb)::value, PlanesK, K / (32 * PlanesK)><<<grid, 256, 0, stream>>>(
            w->view(), x, w->signs_in_ptr, partials, w->pr);
    };
    if (w->fixed.fine_bits == 1) launch(std::integral_constant<int, 1>{});
    else launch(std::integral_constant<int, 2>{});
    FTQ_RETURN_IF_ERROR(status(cudaGetLastError()));
    gemv_output<PlanesK><<<w->pr / 128, 128, 0, stream>>>(
        partials, w->pr, w->scales_ptr, w->signs_out_ptr, y);
    return status(cudaGetLastError());
}

} // namespace

ftq_status launch_gemv_splitk(const ftq_cuda_tensor *w, const uint16_t *x, uint16_t *y,
                             float *partials, cudaStream_t stream) {
    if (w->pc == 4096) return run_gemv<16, 4096>(w, x, y, partials, stream);
    if (w->pc == 9728) return run_gemv<16, 9728>(w, x, y, partials, stream);
    if (w->pr == 9728) return run_gemv<8, 2560>(w, x, y, partials, stream);
    return run_gemv<16, 2560>(w, x, y, partials, stream);
}

} // namespace ftq_cuda_internal
