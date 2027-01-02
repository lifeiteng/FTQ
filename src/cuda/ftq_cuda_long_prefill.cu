// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_long_prefill.cuh"

namespace ftq_cuda_internal {
// Eight warps share one 64 x 32 weight slab. Each computes 32 output
// channels by BM/4 tokens, accumulating directly in Tensor Core registers.
template <int BM>
__global__ void __launch_bounds__(256, 2)
    long_prefill_mma(Weights w, const int8_t *x, const float *xs, uint16_t *y, ptrdiff_t ld) {
#if __CUDA_ARCH__ >= 800
    constexpr int CH = BM / 32;
    __shared__ uint16_t lut[4096];
    __shared__ uint32_t fine[256];
    __shared__ uint2 W[2][8][32];
    __shared__ uint4 X[2][BM * 2];
    const int tid = threadIdx.x, l = tid % 32, warp = tid / 32, g = l / 4, t = l % 4;
    const unsigned m = blockIdx.y * BM, n = blockIdx.x * 64;
    // XOR swizzle within each 128-byte group for conflict-free ldmatrix.
    auto load = [&](int k) {
#pragma unroll
        for (int i = tid; i < BM * 2; i += 256) {
            unsigned dst = __cvta_generic_to_shared(&X[k % 2][i ^ (i / 8 % 8)]);
            const int8_t *ptr = x + size_t(m + i / 2) * 2048 + k * 32 + (i % 2) * 16;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(dst), "l"(ptr) : "memory");
        }
        asm volatile("cp.async.commit_group;");
    };
    load(0);
    // Bias both coarse components by -3h once. Each fine byte adds
    // 0..6h <= 126 to seven low bits, so no carry can cross byte
    // boundaries. Restore the old sign bits by XOR (addition mod 256).
    int h = __float2int_rn(w.fixed.fine_delta * 32.f);
    uint32_t val = 0;
    for (int j = 0; j < 4; j++)
        val |= (2 * h * ((tid >> (2 * j)) & 3)) << (8 * j);
    fine[tid] = val;
    for (int i = tid; i < 1024; i += 256) {
        int q = w.lut_i8[i], a = q & 255, b = q >> 8;
        for (int j = 0; j < 4; j++)
            lut[4 * i + j] = pack_i8x2((j & 1 ? -a : a) - 3 * h, (j & 2 ? -b : b) - 3 * h);
    }
    __syncthreads();
    const unsigned nc = w.fixed.nc, TW = nc / 2 + 16;
    const uint32_t *base =
        (const uint32_t *)(w.payload + (n / 16 + warp / 2) * w.tile_row_pitch_bytes) + (warp % 2) * TW;
    // Each warp decodes one 16x16 tile, two adjacent warps per tile row.
    struct Packed {
        unsigned u, f0, f1;
    };
    auto fetch = [&](int k) {
        auto p = base + k * (2 * TW);
        return Packed{p[l], p[nc / 2 + g], p[nc / 2 + g + 8]};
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
            unsigned f = r < 8 ? v.f0 : v.f1;
            unsigned u0 = lookup(a) | (lookup(b) << 16);
            return ((u0 & 0x7f7f7f7fu) + fine[(f >> (8 * t)) & 255]) ^ (u0 & 0x80808080u);
        };
        W[k % 2][warp][l] = make_uint2(row(g), row(g + 8));
    };
    Packed v = fetch(0);
    int c[2][CH][4] = {};

#pragma unroll 2
    for (int k = 0; k < 64; k++) {
        Packed next{};
        if (k < 63)
            next = fetch(k + 1);
        decode(k, v);
        v = next;
        // Wait for X[k] and W[k] and for all readers of X[k-1] before
        // reusing that slot. Stream X[k+1] during the current MMA group.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k < 63)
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

ftq_status launch_long_prefill(Weights w, unsigned rows, unsigned batch, const int8_t *x, const float *xs,
                               uint16_t *y, ptrdiff_t ld, cudaStream_t stream) {
    if (batch >= 512 && batch % 256 == 0) {
        long_prefill_mma<256><<<dim3(rows / 64, batch / 256), 256, 0, stream>>>(w, x, xs, y, ld);
    } else {
        long_prefill_mma<128><<<dim3(rows / 64, batch / 128), 256, 0, stream>>>(w, x, xs, y, ld);
    }
    return status(cudaGetLastError());
}
} // namespace ftq_cuda_internal
