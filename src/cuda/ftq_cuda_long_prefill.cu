// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_long_prefill.cuh"

namespace ftq_cuda_internal {
// Eight warps share one 64 x 32 weight slab. Each computes 32 output
// channels by BM/4 tokens, accumulating directly in Tensor Core registers.
template <int BM, int FB, int K = 0>
__global__ void __launch_bounds__(256, 2)
    long_prefill_mma(Weights w, const int8_t *x, const float *xs, uint16_t *y, ptrdiff_t ld) {
#if __CUDA_ARCH__ >= 800
    const unsigned width = K ? K : w.pc;
    constexpr int CH = BM / 32;
    __shared__ uint16_t lut[4096];
    __shared__ uint32_t fine[256], high[16];
    __shared__ uint2 W[2][8][32];
    __shared__ uint4 X[2][BM * 2];
    const int tid = threadIdx.x, l = tid % 32, warp = tid / 32, g = l / 4, t = l % 4;
    const unsigned m = blockIdx.y * BM, n = blockIdx.x * 64;
    // XOR swizzle within each 128-byte group for conflict-free ldmatrix.
    auto load = [&](int k) {
#pragma unroll
        for (int i = tid; i < BM * 2; i += 256) {
            unsigned dst = __cvta_generic_to_shared(&X[k % 2][i ^ (i / 8 % 8)]);
            const int8_t *ptr = x + size_t(m + i / 2) * width + k * 32 + (i % 2) * 16;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(dst), "l"(ptr) : "memory");
        }
        asm volatile("cp.async.commit_group;");
    };
    load(0);
    // The biased coarse LUT and seven-bit additions are carry-free:
    // 127 + 2*h*(2^FB-1) <= 253. Restore sign bits by XOR mod 256.
    constexpr int levels = (1 << FB) - 1;
    const int h = FB ? __float2int_rn(w.fixed.fine_delta * 32.f) : 0;
    if constexpr (FB & 2) {
        unsigned val = 0;
        for (int j = 0; j < 4; ++j)
            val |= unsigned(2 * h * ((tid >> (2 * j)) & 3)) << (8 * j);
        fine[tid] = val;
    }
    if constexpr (FB & 1) {
        if (tid < 16) {
            unsigned val = 0;
            for (int j = 0; j < 4; ++j)
                val |= unsigned((h << FB) * ((tid >> j) & 1)) << (8 * j);
            high[tid] = val;
        }
    }
    for (int i = tid; i < 1024; i += 256) {
        int q = w.lut_i8[i], a = q & 255, b = q >> 8;
        for (int j = 0; j < 4; j++)
            lut[4 * i + j] = pack_i8x2((j & 1 ? -a : a) - levels * h, (j & 2 ? -b : b) - levels * h);
    }
    __syncthreads();
    const unsigned nc = w.fixed.nc, TW = nc / 2 + 8 * FB;
    const uint32_t *base =
        (const uint32_t *)(w.payload + size_t(n / 16 + warp / 2) * w.tile_row_pitch_bytes) + (warp % 2) * TW;
    // Each warp decodes one 16x16 tile, two adjacent warps per tile row.
    struct Packed {
        unsigned u, f0, f1, hi0, hi1;
    };
    auto fetch = [&](int k) {
        auto p = base + k * (2 * TW);
        Packed v{};
        v.u = (FB >= 2 || l < nc / 2) ? p[l] : 0;
        const auto *planes = p + nc / 2;
        if constexpr (FB & 2) {
            v.f0 = planes[g];
            v.f1 = planes[g + 8];
            planes += 16;
        }
        if constexpr (FB & 1) {
            v.hi0 = planes[g / 2] >> ((g & 1) * 16);
            v.hi1 = planes[g / 2 + 4] >> ((g & 1) * 16);
        }
        return v;
    };
    auto decode = [&](int k, Packed v) {
        unsigned u = v.u;
        auto lookup = [&](unsigned a) {
            unsigned hash = a * 0x61C88647u;
            return unsigned(lut[(((hash >> w.lut_shift) & 1023) * 4) | ((hash >> 15) & 1) | ((hash >> 30) & 2)]);
        };
        auto row = [&](int r) {
            unsigned a, b;
            extract_state_pair_warp_t<0>(u, nc, nc / 2, 8 * r + 2 * t, a, b);
            unsigned u0 = lookup(a) | (lookup(b) << 16);
            unsigned delta = 0;
            if constexpr (FB & 2)
                delta = fine[((r < 8 ? v.f0 : v.f1) >> (8 * t)) & 255];
            if constexpr (FB & 1)
                delta += high[((r < 8 ? v.hi0 : v.hi1) >> (4 * t)) & 15];
            return ((u0 & 0x7f7f7f7fu) + delta) ^ (u0 & 0x80808080u);
        };
        W[k % 2][warp][l] = make_uint2(row(g), row(g + 8));
    };
    Packed v = fetch(0);
    int c[2][CH][4] = {};

#pragma unroll 2
    for (unsigned k = 0; k < width / 32; k++) {
        Packed next{};
        if (k + 1 < width / 32)
            next = fetch(k + 1);
        decode(k, v);
        v = next;
        // Wait for X[k] and W[k] and for all readers of X[k-1] before
        // reusing that slot. Stream X[k+1] during the current MMA group.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k + 1 < width / 32)
            load(k + 1);
        uint2 a[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            a[i] = W[k % 2][(warp / 4) * 4 + i][l];
        uint32_t b[CH][2];
#pragma unroll
        for (int j = 0; j < CH; j += 2) {
            int r = (warp % 4) * CH * 8 + j * 8 + (l % 8) + (l / 16) * 8;
            int i = r * 2 + (l / 8) % 2;
            unsigned src = __cvta_generic_to_shared(&X[k % 2][i ^ (i / 8 % 8)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                         : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j + 1][0]), "=r"(b[j + 1][1])
                         : "r"(src)
                         : "memory");
        }

#pragma unroll
        for (int i = 0; i < 2; i++) {
#pragma unroll
            for (int j = 0; j < CH; j++) {
                auto &z = c[i][j];
                mma_m16n8k32_s8_s32(z[0], z[1], z[2], z[3], a[i * 2].x, a[i * 2].y, a[i * 2 + 1].x, a[i * 2 + 1].y,
                                    b[j][0], b[j][1]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < CH; j++) {
        for (int i = 0; i < 2; i++) {
            unsigned r = n + warp / 4 * 32 + i * 16 + g;
            int b = m + (warp % 4) * CH * 8 + j * 8 + 2 * t;
            for (int u = 0; u < 4; u++) {
                unsigned rr = r + 8 * (u / 2);
                int mm = b + (u % 2);
                write_value(y + mm * ld + rr, scale_w8a8_acc(float(c[i][j][u]), w.scales[rr], xs[mm]));
            }
        }
    }
#endif
}

bool use_long_prefill(const cudaDeviceProp &prop, Weights w, unsigned rows, unsigned k,
                      unsigned batch, const int8_t *x) {
    const bool supported = (prop.major == 8 && prop.minor == 9) || (prop.major == 12 && prop.minor == 0);
    if (!supported || w.rates || w.lut_mask != 1023 || w.fixed.fine_bits > 3 ||
        k < 1024 || k > 8192 || k % 32 || w.pc != k || !rows || rows % 64 || batch < 128 ||
        batch % 128 || batch / 128 > 65535 || (reinterpret_cast<uintptr_t>(x) & 15u)) return false;
    // Keep short batches on the original dispatch. Only enable measured
    // Blackwell shapes where the fused path amortizes the wider tile.
    const unsigned fb = w.fixed.fine_bits;
    if (fb >= 2 && w.fixed.nc < 32) return false;
    if (batch < 512 && !(prop.major == 8 && k == 2048 && fb == 2)) return false;
    if (prop.major == 12 && !(k == 1024 && (rows == 4096 || rows == 8192) &&
                              batch == 512 && fb == 2 && w.fixed.nc <= 34)) return false;
    const unsigned levels = (1u << w.fixed.fine_bits) - 1;
    return w.fixed.nc >= 16 && w.fixed.nc <= 46 &&
           (!levels || (w.fixed.fine_delta >= 0 && w.fixed.fine_delta * levels <= 63.f / 32));
}

ftq_status launch_long_prefill(Weights w, unsigned rows, unsigned batch, const int8_t *x, const float *xs,
                               uint16_t *y, ptrdiff_t ld, cudaStream_t stream) {
    auto launch = [&](auto bits) {
        constexpr int fb = decltype(bits)::value;
        if (batch >= 512 && batch % 256 == 0) {
            long_prefill_mma<256, fb><<<dim3(rows / 64, batch / 256), 256, 0, stream>>>(w, x, xs, y, ld);
        } else {
            long_prefill_mma<128, fb><<<dim3(rows / 64, batch / 128), 256, 0, stream>>>(w, x, xs, y, ld);
        }
    };
    switch (w.fixed.fine_bits) {
        case 0: launch(std::integral_constant<int, 0>{}); break;
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2:
            // Preserve the original constant-stride specialization for Qwen projections.
            if (w.pc != 2048) {
                launch(std::integral_constant<int, 2>{});
            } else if (batch >= 512 && batch % 256 == 0) {
                long_prefill_mma<256, 2, 2048><<<dim3(rows / 64, batch / 256), 256, 0, stream>>>(w, x, xs, y, ld);
            } else {
                long_prefill_mma<128, 2, 2048><<<dim3(rows / 64, batch / 128), 256, 0, stream>>>(w, x, xs, y, ld);
            }
            break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        default: return FTQ_ERROR_UNSUPPORTED;
    }
    return status(cudaGetLastError());
}
} // namespace ftq_cuda_internal
