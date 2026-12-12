// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ v1.0 NVIDIA CUDA backend.
#include "ftq/ftq_cuda.h"
#include "../core/ftq_internal.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace {
constexpr unsigned threads = 128;
constexpr unsigned full = 0xffffffffu;

ftq_status status(cudaError_t e) {
    if (e == cudaSuccess) return FTQ_OK;
    return e == cudaErrorMemoryAllocation ? FTQ_E_OUT_OF_MEMORY : FTQ_E_BACKEND;
}
#define FTQ_RETURN_IF_ERROR(expr) do { ftq_status result_ = (expr); if (result_ != FTQ_OK) return result_; } while (0)
#define FTQ_CUDA_RETURN_IF_ERROR(expr) FTQ_RETURN_IF_ERROR(status(expr))

// Every allocation has one owner, including partially constructed tensors.
template<class T> struct Buffer {
    T *p = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ftq_status alloc(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) return FTQ_E_OUT_OF_MEMORY;
        return status(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
    }
    ftq_status upload(const T *src, size_t n) {
        FTQ_RETURN_IF_ERROR(alloc(n));
        return status(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ftq_status release() {
        T *owned = p;
        p = nullptr;
        return owned ? status(cudaFree(owned)) : FTQ_OK;
    }
    // A failed operation keeps its first error. The public destroy API is void.
    ~Buffer() { (void)release(); }
};

struct TileRowRate {
    size_t byte_offset;
    unsigned nc, fine_bits, tile_bytes;
    float fine_delta;
};

struct Weights {
    const uint8_t *payload;
    const TileRowRate *rates;
    TileRowRate fixed;
    const float2 *precise;
    const float *scales;
    const uint32_t *lut_h2;
    unsigned lut_shift, lut_mask;
    unsigned pc;
    size_t tile_row_pitch_bytes;
};
__device__ __forceinline__ TileRowRate tile_row_rate(Weights w, unsigned tr) {
    if (w.rates) return w.rates[tr];
    TileRowRate r = w.fixed;
    r.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
    return r;
}

__device__ __forceinline__ unsigned state_at(const uint32_t *words, unsigned nc, unsigned j) {
    unsigned end = ((j + 1) * nc) >> 3;
    unsigned wi = (end - 1) >> 5;
    unsigned prev = wi ? wi - 1 : (nc >> 1) - 1;
    return __funnelshift_r(words[wi], words[prev], (32 - end) & 31) & 0xffffu;
}

// Each sub-plane contains the same word (or halfword) for all 16 rows.
struct Planes {
    uint32_t lo, hi, two, one;
};
__device__ __forceinline__ Planes load_planes(const uint32_t *p, unsigned fb, unsigned r) {
    Planes v{};
    if (fb & 4) { v.lo = p[r]; v.hi = p[16 + r]; p += 32; }
    if (fb & 2) { v.two = p[r]; p += 16; }
    if (fb & 1) v.one = reinterpret_cast<const uint16_t *>(p)[r];
    return v;
}
__device__ __forceinline__ unsigned fine_code(Planes v, unsigned fb, unsigned c) {
    unsigned code = fb & 4 ? ((c < 8 ? v.lo : v.hi) >> (4 * (c & 7))) & 15 : 0;
    if (fb & 2) code |= ((v.two >> (2 * c)) & 3) << (fb & 4);
    if (fb & 1) code |= ((v.one >> c) & 1) << (fb & 6);
    return code;
}
__device__ __forceinline__ float2 emit(const float2 *lut, unsigned s, unsigned shift, unsigned mask) {
    uint32_t h = s * 0x61C88647u;
    float2 v = lut[(h >> shift) & mask];
    if (h & 0x8000u) v.x = -v.x;
    if (h & 0x80000000u) v.y = -v.y;
    return v;
}
__device__ __forceinline__ __half2 as_half2(uint32_t v) {
    return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16)));
}
__device__ __forceinline__ __half2 emit(const uint32_t *lut2_sm, unsigned s,
                                         unsigned lut_shift, unsigned lut_mask) {
    uint32_t h = s * 0x61C88647u;
    uint32_t v = lut2_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
    return as_half2(v);
}
__device__ __forceinline__ float read_value(float v) { return v; }
__device__ __forceinline__ float read_value(uint16_t v) {
    return __half2float(__ushort_as_half(v));
}
__device__ __forceinline__ void write_value(float *p, float v) { *p = v; }
__device__ __forceinline__ void write_value(uint16_t *p, float v) {
    *p = __half_as_ushort(__float2half_rn(v));
}

constexpr unsigned WARPS = 8;
constexpr unsigned gemv_threads = WARPS * 32;

struct FineTables {
    uint2 f1_sm4[16];
    uint32_t f2_sm[16];
    uint32_t f4_sm[256];
};
__device__ __forceinline__ uint32_t pack_pair(float a, float b) {
    return uint32_t(__half_as_ushort(__float2half_rn(a))) |
           (uint32_t(__half_as_ushort(__float2half_rn(b))) << 16);
}

template<bool FullTile>
__device__ __forceinline__ void dot_tile(
    const uint16_t *x, unsigned valid, const uint32_t *lut, const FineTables &ft,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float &coarse, float &low, float &high, float /*delta*/) {
    float2 x2[8];
    if (FullTile || (valid >= 16 && (reinterpret_cast<uintptr_t>(x) & 15) == 0)) {
        const uint4 *v = reinterpret_cast<const uint4 *>(x);
        uint4 a = v[0], b = v[1];
        x2[0] = __half22float2(as_half2(a.x)); x2[1] = __half22float2(as_half2(a.y));
        x2[2] = __half22float2(as_half2(a.z)); x2[3] = __half22float2(as_half2(a.w));
        x2[4] = __half22float2(as_half2(b.x)); x2[5] = __half22float2(as_half2(b.y));
        x2[6] = __half22float2(as_half2(b.z)); x2[7] = __half22float2(as_half2(b.w));
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            __half2 h = __halves2half2(__ushort_as_half(2*i < valid ? x[2*i] : 0),
                                       __ushort_as_half(2*i+1 < valid ? x[2*i+1] : 0));
            x2[i] = __half22float2(h);
        }
    }
    /* Accumulate in FP32 to prevent intermediate half overflow when |w*x| > 65504 before row scaling. */
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 v = __half22float2(emit(lut, states[i], w.lut_shift, w.lut_mask));
        coarse = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, coarse));
    }
    if (fb & 4) {
        float f4 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = __half22float2(as_half2(ft.f4_sm[(planes.lo >> (8*i)) & 255]));
            f4 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f4));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = __half22float2(as_half2(ft.f4_sm[(planes.hi >> (8*i)) & 255]));
            f4 = fmaf(v.x, x2[i+4].x, fmaf(v.y, x2[i+4].y, f4));
        }
        low += f4;
    }
    if (fb & 2) {
        float f2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 v = __half22float2(as_half2(ft.f2_sm[(planes.two >> (4*i)) & 15]));
            f2 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f2));
        }
        if (fb >= 4) high += f2;
        else low += f2;
    }
    if (fb & 1) {
        float f1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint2 q = ft.f1_sm4[(planes.one >> (4 * i)) & 15];
            float2 v0 = __half22float2(as_half2(q.x));
            float2 v1 = __half22float2(as_half2(q.y));
            f1 = fmaf(v0.x, x2[2*i].x, fmaf(v0.y, x2[2*i].y, f1));
            f1 = fmaf(v1.x, x2[2*i+1].x, fmaf(v1.y, x2[2*i+1].y, f1));
        }
        if (fb == 1) low += f1;
        else high += f1;
    }
}

template<bool FullTile>
__device__ __forceinline__ void dot_tile(
    const float *x, unsigned valid, const float2 *lut, const FineTables &,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float &coarse, float &, float &, float delta) {
    float center = 0.5f * ((1u << fb) - 1);
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        float2 v = emit(lut, states[i], w.lut_shift, w.lut_mask);
        if (fb) {
            v.x += delta * (float(fine_code(planes, fb, 2*i)) - center);
            v.y += delta * (float(fine_code(planes, fb, 2*i+1)) - center);
        }
        if (2*i < valid) coarse = fmaf(v.x, x[2*i], coarse);
        if (2*i+1 < valid) coarse = fmaf(v.y, x[2*i+1], coarse);
    }
}

// Each half-warp reads one K tile, with consecutive lanes handling consecutive rows.
template<int FB, int LutBits, class X, class Y>
__global__ void __launch_bounds__(256) gemv(Weights w, const X *x, unsigned nx, Y *y, unsigned ny) {
    constexpr bool half = std::is_same<X, uint16_t>::value;
    using Entry = typename std::conditional<half, uint32_t, float2>::type;
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(Entry) / sizeof(uint4)];
    const Entry *lut = reinterpret_cast<const Entry *>(lut_vectors);
    __shared__ FineTables ft;
    __shared__ float partials[WARPS][16];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane & 15;
    unsigned prev_lane = (lane & 16) | ((r - 1) & 15);
    constexpr bool fullTile = FB >= 0;
    TileRowRate rate;
    if constexpr (fullTile) {
        rate = w.fixed;
        rate.byte_offset = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
        w.lut_shift = 31 - LutBits;
        w.lut_mask = (1u << LutBits) - 1;
    } else {
        rate = tile_row_rate(w, blockIdx.x);
    }
    unsigned fb = FB < 0 ? rate.fine_bits : unsigned(FB);
    unsigned nc = FB < 0 ? rate.nc : 32;
    unsigned tw = FB < 0 ? rate.tile_bytes / 4 : 16 + 8 * FB;
    const uint4 *src = half ? reinterpret_cast<const uint4 *>(w.lut_h2)
                            : reinterpret_cast<const uint4 *>(w.precise);
    unsigned vectors = (w.lut_mask + 1) * sizeof(Entry) / sizeof(uint4);
    for (unsigned i = tid; i < vectors; i += gemv_threads) lut_vectors[i] = src[i];
    if (half && (fb & 1) && tid < 16) {
        ft.f1_sm4[tid].x = pack_pair(float(tid & 1) - .5f, float((tid >> 1) & 1) - .5f);
        ft.f1_sm4[tid].y = pack_pair(float((tid >> 2) & 1) - .5f, float(tid >> 3) - .5f);
    }
    if (half && (fb & 2) && tid < 16)
        ft.f2_sm[tid] = pack_pair(float(tid & 3) - 1.5f, float(tid >> 2) - 1.5f);
    if (half && (fb & 4))
        ft.f4_sm[tid] = pack_pair(float(tid & 15) - 7.5f, float(tid >> 4) - 7.5f);
    __syncthreads();

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    float coarse = 0, low = 0, high = 0;
    unsigned tiles = w.pc / 16;
    for (unsigned first = warp * 2; first < tiles; first += WARPS * 2) {
        unsigned tc = first + (lane >> 4);
        // On an odd tail both half-warps participate in the full-mask shuffle.
        const uint32_t *tile = base + size_t(tc) * tw;
        unsigned states[8];
        uint32_t curr = 0;
        Planes planes{};
#if __CUDA_ARCH__ == 890
        if constexpr (fullTile && half && FB == 4) {
            // Two adjacent 192-byte tiles span three aligned warp loads.
            // Layout in half-warps: coarse0, lo0, hi0, coarse1, lo1, hi1.
            const uint32_t *pair = base + size_t(first) * tw + lane;
            uint32_t a = pair[0], b = pair[32], c = pair[64];
            curr = lane < 16 ? a : b;
            planes.lo = __shfl_xor_sync(full, lane < 16 ? c : a, 16);
            planes.hi = lane < 16 ? b : c;
        } else
#endif
        if (tc < tiles || fullTile) {
            if (nc == 32) curr = tile[r];
            planes = load_planes(tile + nc / 2, fb, r);
        }
        if (nc == 32) {
            uint32_t prev = __shfl_sync(0xFFFFFFFFu, curr, prev_lane);
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                states[i] = __funnelshift_r(curr, prev, 28 - 4*i) & 0xffff;
        } else if (tc < tiles) {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) states[i] = state_at(tile, nc, 8*r+i);
        }
        if (fullTile || (tc < tiles && tc * 16 < nx)) {
            dot_tile<fullTile>(x + tc * 16, fullTile ? 16 : nx - tc * 16, lut, ft, states, planes, fb, w,
                     coarse, low, high, rate.fine_delta);
        }
    }
    if (half && fb) coarse += rate.fine_delta * (low + (fb >= 4 ? 16.f : 4.f) * high);
    coarse += __shfl_xor_sync(full, coarse, 16);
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

// Explicit IEEE operations keep scalar decode independent of --use_fast_math
// (including FTZ and implicit FMA contraction).
__device__ __forceinline__ float mul_ieee(float a, float b) {
    float v;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}
__device__ __forceinline__ float add_ieee(float a, float b) {
    float v;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}
__device__ __forceinline__ float apply_fine_delta(float coarse, float delta, float code, bool fused) {
    if (!fused) return add_ieee(coarse, mul_ieee(delta, code));
    float v;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(v) : "f"(delta), "f"(code), "f"(coarse));
    return v;
}

__global__ void decode_f32_stored(Weights w, size_t tiles, float *dst, bool fused) {
    unsigned r = threadIdx.x & 15, i = threadIdx.x >> 4;
    for (size_t t = blockIdx.x; t < tiles; t += gridDim.x) {
        unsigned tr = unsigned(t / (w.pc / 16)), tc = unsigned(t % (w.pc / 16));
        TileRowRate rate = tile_row_rate(w, tr);
        const uint8_t *tile = w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes;
        const uint32_t *words = reinterpret_cast<const uint32_t *>(tile);
        unsigned s;
        if (rate.nc == 32) {
            uint32_t curr = words[r];
            unsigned prev_lane = (threadIdx.x & 16) | ((r - 1) & 15);
            uint32_t prev = __shfl_sync(0xFFFFFFFFu, curr, prev_lane);
            s = __funnelshift_r(curr, prev, 28 - 4*i) & 0xffff;
        } else {
            s = state_at(words, rate.nc, 8*r+i);
        }
        float2 v = emit(w.precise, s, w.lut_shift, w.lut_mask);
        float a = v.x, b = v.y;
        if (rate.fine_bits) {
            Planes planes = load_planes(words + rate.nc / 2, rate.fine_bits, r);
            float half_range = 0.5f * ((1u << rate.fine_bits) - 1);
            a = apply_fine_delta(a, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2*i)) - half_range, fused);
            b = apply_fine_delta(b, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2*i+1)) - half_range, fused);
        }
        unsigned row = tr * 16 + r;
        size_t k = size_t(row) * w.pc + tc * 16 + i * 2;
        dst[k] = mul_ieee(a, w.scales[row]);
        dst[k + 1] = mul_ieee(b, w.scales[row]);
    }
}

unsigned grid(size_t n) { return unsigned(std::min<size_t>(n, 65535)); }

__device__ __forceinline__ void butterfly(float &a, float &b) {
    float u = a;
    a = u + b;
    b = u - b;
}
// One warp per transform. In column mode the block index ranges over
// (128-row band, column); in row mode sign blocks repeat for every row.
template<bool Column>
__global__ void fwht(float *data, size_t blocks, size_t pitch, size_t sign_blocks,
                     const uint8_t *signs, bool pre) {
    unsigned lane = threadIdx.x & 31;
    for (size_t b = size_t(blockIdx.x) * 4 + threadIdx.x / 32; b < blocks;
         b += size_t(gridDim.x) * 4) {
        size_t step = Column ? pitch : 1;
        size_t sb = Column ? b / pitch : b % sign_blocks;
        size_t base = Column ? sb * 128 * pitch + b % pitch : b * 128;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32 * k;
            a[k] = data[base + i * step];
            if (pre && signs && ((signs[sb * 16 + i / 8] >> (i & 7)) & 1)) a[k] = -a[k];
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32 * k;
            bool neg = !pre && signs && ((signs[sb * 16 + i / 8] >> (i & 7)) & 1);
            data[base + i * step] = a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
        }
    }
}

template<bool Column = false>
ftq_status transform(float *p, size_t blocks, size_t pitch, size_t sign_blocks,
                     const uint8_t *signs, bool pre, cudaStream_t stream) {
    fwht<Column><<<grid((blocks + 3) / 4), threads, 0, stream>>>
        (p, blocks, pitch, sign_blocks, signs, pre);
    return status(cudaGetLastError());
}

template<class X, class Y>
__global__ void convert(const X *x, unsigned valid, Y *y, unsigned n) {
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < n;
         i += size_t(gridDim.x) * threads)
        write_value(y + i, i < valid ? read_value(x[i]) : 0.0f);
}

// One warp per output row. The second pass uses the same nearest-even
// conversion and zero-scale convention as CPU ftq_dequant_i8.
// When tile_row_i8_grid_eligible != nullptr (mixed var-rate), skips tile-rows handled by decode_i8_grid_codes.
__global__ void quantize_f32_rows_absmax_i8(const float *matrix, unsigned pc, unsigned cols, unsigned rows,
                                            int8_t *out, ptrdiff_t out_stride, float *dst_row_scales,
                                            const uint8_t *tile_row_i8_grid_eligible) {
    unsigned lane = threadIdx.x & 31;
    for (size_t r = size_t(blockIdx.x) * 4 + threadIdx.x / 32; r < rows;
         r += size_t(gridDim.x) * 4) {
        if (tile_row_i8_grid_eligible && tile_row_i8_grid_eligible[r >> 4]) continue;
        const float *row = matrix + r * pc;
        float mx = 0;
        for (size_t c = lane; c < cols; c += 32) mx = fmaxf(mx, fabsf(row[c]));
        #pragma unroll
        for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
        float scale = __fdiv_rn(mx, 127.0f);
        float inv = scale > 0 ? __fdiv_rn(127.0f, mx) : 0;
        if (!lane) dst_row_scales[r] = scale;
        int8_t *dst_r = out + ptrdiff_t(r) * out_stride;
        for (size_t c = lane; c < cols; c += 32) {
            int q = __float2int_rn(mul_ieee(row[c], inv));
            dst_r[c] = int8_t(max(-127, min(127, q)));
        }
    }
}

// Stored-domain INT8 grid decode path:
// ALL 16 row lanes execute load + __shfl_sync (row 0 needs row 15 even on partial last tile!),
// and only the final stores are guarded by (row < rows && col < cols).
// When tile_row_i8_grid_eligible != nullptr (mixed var-rate), skips off-grid tile-rows uniformly per CTA.
// When row_i8_grid_overflow != nullptr, flags any row whose unclipped coarse+fine code exceeded [-127, 127].
__global__ void decode_i8_grid_codes(Weights w, size_t tiles, unsigned rows, unsigned cols,
                                     int8_t *dst, ptrdiff_t dst_stride, bool fused,
                                     const uint8_t *tile_row_i8_grid_eligible,
                                     uint8_t *row_i8_grid_overflow) {
    unsigned r = threadIdx.x & 15, i = threadIdx.x >> 4;
    for (size_t t = blockIdx.x; t < tiles; t += gridDim.x) {
        unsigned tr = unsigned(t / (w.pc / 16)), tc = unsigned(t % (w.pc / 16));
        if (tile_row_i8_grid_eligible && !tile_row_i8_grid_eligible[tr]) continue;
        unsigned row = tr * 16 + r;
        TileRowRate rate = tile_row_rate(w, tr);
        const uint8_t *tile = w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes;
        const uint32_t *words = reinterpret_cast<const uint32_t *>(tile);
        unsigned s;
        if (rate.nc == 32) {
            uint32_t curr = words[r];
            unsigned prev_lane = (threadIdx.x & 16) | ((r - 1) & 15);
            uint32_t prev = __shfl_sync(0xFFFFFFFFu, curr, prev_lane);
            s = __funnelshift_r(curr, prev, 28 - 4*i) & 0xffff;
        } else {
            s = state_at(words, rate.nc, 8*r+i);
        }
        if (row >= rows) continue;
        float2 v = emit(w.precise, s, w.lut_shift, w.lut_mask);
        float a = v.x, b = v.y;
        if (rate.fine_bits) {
            Planes planes = load_planes(words + rate.nc / 2, rate.fine_bits, r);
            float half_range = 0.5f * ((1u << rate.fine_bits) - 1);
            a = apply_fine_delta(a, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2*i)) - half_range, fused);
            b = apply_fine_delta(b, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2*i+1)) - half_range, fused);
        }
        unsigned col0 = tc * 16 + i * 2;
        int8_t *dst_r = dst + ptrdiff_t(row) * dst_stride;
        if (col0 < cols) {
            int qa = __float2int_rn(mul_ieee(a, 64.0f));
            if (row_i8_grid_overflow && (qa < -127 || qa > 127)) row_i8_grid_overflow[row] = 1u;
            dst_r[col0] = int8_t(max(-127, min(127, qa)));
        }
        if (col0 + 1 < cols) {
            int qb = __float2int_rn(mul_ieee(b, 64.0f));
            if (row_i8_grid_overflow && (qb < -127 || qb > 127)) row_i8_grid_overflow[row] = 1u;
            dst_r[col0 + 1] = int8_t(max(-127, min(127, qb)));
        }
    }
}
__global__ void write_i8_grid_row_scales(const float *stored_row_scales, unsigned rows, float *dst_row_scales,
                                         const uint8_t *tile_row_i8_grid_eligible) {
    for (size_t r = size_t(blockIdx.x) * threads + threadIdx.x; r < rows;
         r += size_t(gridDim.x) * threads) {
        if (tile_row_i8_grid_eligible && !tile_row_i8_grid_eligible[r >> 4]) continue;
        dst_row_scales[r] = mul_ieee(stored_row_scales[r], ftq_internal::FTQ_INT8_DYADIC_SCALE);
    }
}

// Conditional per-row absmax requantization ONLY for rows flagged by decode_i8_grid_codes
// as exceeding [-127, 127] (re-decodes FTQ payload directly without allocating FP32 scratch).
__global__ void requantize_i8_overflow_rows_absmax(Weights w, unsigned rows, unsigned cols,
                                                   int8_t *dst, ptrdiff_t dst_stride, float *dst_row_scales,
                                                   const uint8_t *row_i8_grid_overflow, bool fused) {
    unsigned lane = threadIdx.x & 31;
    unsigned tpr = w.pc / 16;
    for (size_t r = size_t(blockIdx.x) * 4 + threadIdx.x / 32; r < rows;
         r += size_t(gridDim.x) * 4) {
        if (!row_i8_grid_overflow[r]) continue;
        unsigned tr = unsigned(r >> 4), rr = unsigned(r & 15);
        TileRowRate rate = tile_row_rate(w, tr);
        float rscale = w.scales[r];
        float half_range = rate.fine_bits ? 0.5f * ((1u << rate.fine_bits) - 1) : 0.0f;
        float mx = 0.0f;
        for (unsigned tc = lane; tc < tpr; tc += 32) {
            unsigned col_base = tc * 16;
            if (col_base >= cols) break;
            const uint8_t *tile = w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes;
            const uint32_t *words = reinterpret_cast<const uint32_t *>(tile);
            uint32_t curr = (rate.nc == 32) ? words[rr] : 0u;
            uint32_t prev = (rate.nc == 32) ? words[(rr - 1u) & 15u] : 0u;
            Planes planes = rate.fine_bits ? load_planes(words + rate.nc / 2, rate.fine_bits, rr) : Planes{};
            for (unsigned i = 0; i < 8; ++i) {
                unsigned s = (rate.nc == 32)
                    ? (__funnelshift_r(curr, prev, 28 - 4 * i) & 0xffffu)
                    : state_at(words, rate.nc, 8 * rr + i);
                float2 v = emit(w.precise, s, w.lut_shift, w.lut_mask);
                float a = v.x, b = v.y;
                if (rate.fine_bits) {
                    a = apply_fine_delta(a, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2 * i)) - half_range, fused);
                    b = apply_fine_delta(b, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2 * i + 1)) - half_range, fused);
                }
                unsigned col0 = col_base + 2 * i;
                if (col0 < cols) mx = fmaxf(mx, fabsf(mul_ieee(a, rscale)));
                if (col0 + 1 < cols) mx = fmaxf(mx, fabsf(mul_ieee(b, rscale)));
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
        float scale = __fdiv_rn(mx, 127.0f);
        float inv = scale > 0.0f ? __fdiv_rn(127.0f, mx) : 0.0f;
        if (!lane) dst_row_scales[r] = scale;
        int8_t *dst_r = dst + ptrdiff_t(r) * dst_stride;
        for (unsigned tc = lane; tc < tpr; tc += 32) {
            unsigned col_base = tc * 16;
            if (col_base >= cols) break;
            const uint8_t *tile = w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes;
            const uint32_t *words = reinterpret_cast<const uint32_t *>(tile);
            uint32_t curr = (rate.nc == 32) ? words[rr] : 0u;
            uint32_t prev = (rate.nc == 32) ? words[(rr - 1u) & 15u] : 0u;
            Planes planes = rate.fine_bits ? load_planes(words + rate.nc / 2, rate.fine_bits, rr) : Planes{};
            for (unsigned i = 0; i < 8; ++i) {
                unsigned s = (rate.nc == 32)
                    ? (__funnelshift_r(curr, prev, 28 - 4 * i) & 0xffffu)
                    : state_at(words, rate.nc, 8 * rr + i);
                float2 v = emit(w.precise, s, w.lut_shift, w.lut_mask);
                float a = v.x, b = v.y;
                if (rate.fine_bits) {
                    a = apply_fine_delta(a, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2 * i)) - half_range, fused);
                    b = apply_fine_delta(b, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2 * i + 1)) - half_range, fused);
                }
                unsigned col0 = col_base + 2 * i;
                if (col0 < cols) {
                    int qa = __float2int_rn(mul_ieee(mul_ieee(a, rscale), inv));
                    dst_r[col0] = int8_t(max(-127, min(127, qa)));
                }
                if (col0 + 1 < cols) {
                    int qb = __float2int_rn(mul_ieee(mul_ieee(b, rscale), inv));
                    dst_r[col0 + 1] = int8_t(max(-127, min(127, qb)));
                }
            }
        }
    }
}

// Direct stored-domain decode to FP16 [rows, cols] with caller row stride.
__global__ void decode_f16_stored(Weights w, size_t tiles, unsigned rows, unsigned cols,
                                  uint16_t *dst, ptrdiff_t dst_stride_elems, bool fused) {
    unsigned r = threadIdx.x & 15, i = threadIdx.x >> 4;
    for (size_t t = blockIdx.x; t < tiles; t += gridDim.x) {
        unsigned tr = unsigned(t / (w.pc / 16)), tc = unsigned(t % (w.pc / 16));
        unsigned row = tr * 16 + r;
        TileRowRate rate = tile_row_rate(w, tr);
        const uint8_t *tile = w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes;
        const uint32_t *words = reinterpret_cast<const uint32_t *>(tile);
        unsigned s;
        if (rate.nc == 32) {
            uint32_t curr = words[r];
            unsigned prev_lane = (threadIdx.x & 16) | ((r - 1) & 15);
            uint32_t prev = __shfl_sync(0xFFFFFFFFu, curr, prev_lane);
            s = __funnelshift_r(curr, prev, 28 - 4*i) & 0xffff;
        } else {
            s = state_at(words, rate.nc, 8*r+i);
        }
        if (row >= rows) continue;
        float2 v = emit(w.precise, s, w.lut_shift, w.lut_mask);
        float a = v.x, b = v.y;
        if (rate.fine_bits) {
            Planes planes = load_planes(words + rate.nc / 2, rate.fine_bits, r);
            float half_range = 0.5f * ((1u << rate.fine_bits) - 1);
            a = apply_fine_delta(a, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2*i)) - half_range, fused);
            b = apply_fine_delta(b, rate.fine_delta, float(fine_code(planes, rate.fine_bits, 2*i+1)) - half_range, fused);
        }
        float sc = w.scales[row];
        unsigned col0 = tc * 16 + i * 2;
        uint16_t *dst_r = dst + ptrdiff_t(row) * dst_stride_elems;
        if (col0 < cols)     write_value(dst_r + col0,     mul_ieee(a, sc));
        if (col0 + 1 < cols) write_value(dst_r + col0 + 1, mul_ieee(b, sc));
    }
}

__global__ void f32_to_f16_2d(const float *src, unsigned pc, unsigned rows, unsigned cols,
                                uint16_t *dst, ptrdiff_t dst_stride_elems) {
    size_t total = size_t(rows) * cols;
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t r = idx / cols, c = idx % cols;
        write_value(dst + ptrdiff_t(r) * dst_stride_elems + c, src[r * pc + c]);
    }
}

// Batched FP16 row-wise FWHT-128 (FP32 butterfly accumulation, feature signs reused per row).
__global__ void fwht_f16_rows(uint16_t *data, size_t blocks, size_t sign_blocks,
                              const uint8_t *signs, bool pre) {
    unsigned lane = threadIdx.x & 31;
    for (size_t b = size_t(blockIdx.x) * 4 + threadIdx.x / 32; b < blocks;
         b += size_t(gridDim.x) * 4) {
        size_t sb = b % sign_blocks;
        size_t base = b * 128;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32 * k;
            a[k] = read_value(data[base + i]);
            if (pre && signs && ((signs[sb * 16 + i / 8] >> (i & 7)) & 1)) a[k] = -a[k];
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32 * k;
            bool neg = !pre && signs && ((signs[sb * 16 + i / 8] >> (i & 7)) & 1);
            write_value(data + base + i, a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f));
        }
    }
}
} // namespace

namespace {
enum I8GridMode : uint8_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible = 1u,
    i8_grid_mixed = 2u,
};
} // namespace

struct ftq_cuda_ctx { int device; cudaDeviceProp prop; };
struct ftq_cuda_tensor {
    int device;
    ftq_format fmt;
    unsigned pr, pc;
    size_t packed_payload_bytes, readable_payload_bytes, payload_storage_bytes;
    size_t tile_row_pitch_bytes, tile_row_width_bytes;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    TileRowRate fixed{};
    Buffer<TileRowRate> rates;
    Buffer<uint8_t> tile_row_i8_grid_eligible;
    Buffer<uint8_t> payload, signs_in, signs_out;
    Buffer<float> scales;
    Buffer<float2> precise;
    Buffer<uint32_t> lut_h2;
    /* Effective device pointers (either owned Buffer::p or caller-borrowed device pointers). */
    const uint8_t *payload_ptr;
    const uint8_t *signs_in_ptr;
    const uint8_t *signs_out_ptr;
    const float   *scales_ptr;
    unsigned lut_shift, lut_mask;
    Weights view() const {
        return {payload_ptr, rates.p, fixed, precise.p, scales_ptr, lut_h2.p, lut_shift, lut_mask, pc, tile_row_pitch_bytes};
    }
};

namespace {
struct DeviceGuard {
    int prev = -1;
    bool switched = false;
    ftq_status enter(int dev) {
        /* Clear any stale thread-local CUDA error left by an unrelated caller call before launching. */
        (void)cudaGetLastError();
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess) prev = cur;
        if (prev != dev) {
            cudaError_t err = cudaSetDevice(dev);
            if (err != cudaSuccess) return status(err);
            switched = (prev >= 0);
        }
        return FTQ_OK;
    }
    ~DeviceGuard() {
        if (switched && prev >= 0) (void)cudaSetDevice(prev);
    }
};

ftq_status bind(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w, DeviceGuard &guard) {
    if (!ctx || !w || ctx->device != w->device) return FTQ_E_INVALID_ARG;
    return guard.enter(ctx->device);
}
ftq_status make_tile_row_rate(uint16_t q, float delta, size_t offset, TileRowRate &r) {
    ftq_rate_spec spec;
    FTQ_RETURN_IF_ERROR(ftq_rate_info(q, &spec));
    r = {offset, spec.nc, spec.fine_bits, spec.tile_bytes, delta > 0 ? delta : spec.default_delta};
    return FTQ_OK;
}

template<class X, class Y>
ftq_status launch_gemv(Weights v, unsigned pr, const X *x, unsigned nx,
                       Y *y, unsigned ny, cudaStream_t stream) {
    // Two half-warps share a full-mask shuffle. Odd tile counts, partial
    // activations and unaligned device pointers use the guarded kernel.
    if (v.rates || v.fixed.nc != 32 || nx != v.pc || v.pc % 32 ||
        (reinterpret_cast<uintptr_t>(x) & 15)) {
        gemv<-1, 0><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
    } else {
        #define GEMV_CASE(F) case F: \
            if (v.lut_mask == 511) gemv<F, 9><<<pr / 16, gemv_threads, 0, stream>>>(v,x,nx,y,ny); \
            else gemv<F, 10><<<pr / 16, gemv_threads, 0, stream>>>(v,x,nx,y,ny); \
            break
        switch (v.fixed.fine_bits) {
            GEMV_CASE(0); GEMV_CASE(1); GEMV_CASE(2); GEMV_CASE(3);
            GEMV_CASE(4); GEMV_CASE(5); GEMV_CASE(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef GEMV_CASE
    }
    return status(cudaGetLastError());
}

static bool probe_cpu_decode_uses_fma() {
    static const bool fused = [] {
        ftq_format fmt{};
        ftq_format_init(&fmt, 16u, 16u, 32u); /* nc=32, fb=2 */
        fmt.flags = FTQ_F_CUSTOM_LUT;
        fmt.lut_kind = FTQ_LUT_FP16_1024;
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        fmt.scale_kind = FTQ_SCALE_FP32;
        fmt.fine_delta = 1.f + std::numeric_limits<float>::epsilon();
        alignas(4) uint8_t tile[128]{};
        uint16_t lut[FTQ_LUT_FIB1024 * 2]{};
        lut[0] = 0x3E00u; /* 1.5 in IEEE FP16 */
        float scales[16];
        for (float &s : scales) s = 1.0f;
        ftq_tensor t{};
        t.fmt = fmt;
        t.payload = tile;
        t.payload_bytes = sizeof(tile);
        t.scales = scales;
        t.scales_bytes = sizeof(scales);
        t.lut = lut;
        float out[256]{};
        if (ftq_decode_f32(&t, 0u, 1u, out, 16 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) != FTQ_OK)
            return false;
        return out[0] == -1.5f * std::numeric_limits<float>::epsilon();
    }();
    return fused;
}

ftq_status decode_stored_matrix_f32(const ftq_cuda_tensor &w, Buffer<float> &m) {
    size_t count = size_t(w.pr) * w.pc;
    FTQ_RETURN_IF_ERROR(m.alloc(count));
    decode_f32_stored<<<grid(count / 256), threads>>>(w.view(), count / 256, m.p, probe_cpu_decode_uses_fma());
    return status(cudaGetLastError());
}
} // namespace

extern "C" {
ftq_status ftq_cuda_create(int device_id, ftq_cuda_ctx **out_ctx) {
    if (!out_ctx) return FTQ_E_INVALID_ARG;
    *out_ctx = nullptr;
    if (device_id < 0) return FTQ_E_INVALID_ARG;
    std::unique_ptr<ftq_cuda_ctx> ctx(new(std::nothrow) ftq_cuda_ctx{});
    if (!ctx) return FTQ_E_OUT_OF_MEMORY;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(device_id));
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetDeviceProperties(&ctx->prop, device_id));
    ctx->device = device_id;
    *out_ctx = ctx.release();
    return FTQ_OK;
}
void ftq_cuda_destroy(ftq_cuda_ctx *ctx) { delete ctx; }
const char *ftq_cuda_device_name(const ftq_cuda_ctx *ctx) {
    return ctx ? ctx->prop.name : nullptr;
}
ftq_status ftq_cuda_tensor_create(ftq_cuda_ctx *ctx, const ftq_tensor *t, ftq_cuda_tensor **out) {
    if (!out) return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !t) return FTQ_E_INVALID_ARG;
    FTQ_RETURN_IF_ERROR(ftq_tensor_validate(t));
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    std::unique_ptr<ftq_cuda_tensor> w(new(std::nothrow) ftq_cuda_tensor{});
    if (!w) return FTQ_E_OUT_OF_MEMORY;
    w->fmt = t->fmt;
    w->device = ctx->device;
    w->pr = ftq_internal::padded_rows_for(t->fmt);
    w->pc = ftq_internal::padded_cols_for(t->fmt);
    if (!w->pr || !w->pc) return FTQ_E_BAD_SHAPE;
    unsigned nr = w->pr / 16;
    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        std::unique_ptr<TileRowRate[]> rows(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = t->row_meta[r];
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, rows[r]));
            host_tile_row_i8_grid_eligible[r] = ftq_internal::is_tile_row_i8_grid_eligible(
                t->fmt.lut_kind, (uint8_t)rows[r].fine_bits, rows[r].fine_delta) ? 1u : 0u;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr) ? i8_grid_all_eligible
                        : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        if (w->i8_grid_mode == i8_grid_mixed) {
            FTQ_RETURN_IF_ERROR(w->tile_row_i8_grid_eligible.upload(host_tile_row_i8_grid_eligible.get(), nr));
        }
        w->packed_payload_bytes = rows[nr - 1].byte_offset + size_t(w->pc / 16) * rows[nr - 1].tile_bytes;
        FTQ_RETURN_IF_ERROR(w->rates.upload(rows.get(), nr));
    } else {
        FTQ_RETURN_IF_ERROR(make_tile_row_rate(t->fmt.rate_q3, t->fmt.fine_delta, 0, w->fixed));
        w->i8_grid_mode = ftq_internal::is_tile_row_i8_grid_eligible(
            t->fmt.lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta)
            ? i8_grid_all_eligible : i8_grid_none_eligible;
        w->packed_payload_bytes = size_t(nr) * (w->pc / 16) * w->fixed.tile_bytes;
    }
    w->readable_payload_bytes = w->packed_payload_bytes;
    w->payload_storage_bytes = w->packed_payload_bytes;
    if (!w->rates.p) {
        w->tile_row_width_bytes = w->packed_payload_bytes / nr;
        w->tile_row_pitch_bytes = w->tile_row_width_bytes;
    }
    if (ctx->prop.major == 8 && ctx->prop.minor == 9 && !w->rates.p && w->fixed.fine_bits == 4 &&
        w->fixed.nc == 32 && w->tile_row_pitch_bytes % 4096 == 0 &&
        w->tile_row_pitch_bytes <= ctx->prop.memPitch - 128) {
        // Offset successive tile rows within a page on Ada. The 192-byte
        // tile otherwise starts every CTA at the same page-relative offset.
        size_t width = w->tile_row_pitch_bytes;
        w->tile_row_pitch_bytes += 128;
        if (w->tile_row_pitch_bytes > SIZE_MAX / nr) return FTQ_E_OUT_OF_MEMORY;
        w->payload_storage_bytes = size_t(nr) * w->tile_row_pitch_bytes;
        w->readable_payload_bytes = w->payload_storage_bytes;
        FTQ_RETURN_IF_ERROR(w->payload.alloc(w->payload_storage_bytes));
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy2D(w->payload.p, w->tile_row_pitch_bytes, t->payload, width,
                                              width, nr, cudaMemcpyHostToDevice));
    } else {
        FTQ_RETURN_IF_ERROR(w->payload.upload(t->payload, w->packed_payload_bytes));
    }
    std::unique_ptr<float[]> scales(new(std::nothrow) float[w->pr]);
    if (!scales) return FTQ_E_OUT_OF_MEMORY;
    for (unsigned r = 0; r < w->pr; ++r) scales[r] = ftq_internal::load_row_scale(t, r);
    FTQ_RETURN_IF_ERROR(w->scales.upload(scales.get(), w->pr));
    ftq_internal::PairLutF32 precise;
    ftq_internal::resolve_lut_f32(t, precise);
    float2 pairs[FTQ_LUT_MAX_ENTRIES];
    for (unsigned i = 0; i < precise.entries; ++i) pairs[i] = {precise.a[i], precise.b[i]};
    FTQ_RETURN_IF_ERROR(w->precise.upload(pairs, precise.entries));
    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], entries;
    ftq_internal::resolve_lut_half2_u32(t->fmt.lut_kind, t->lut, lut_h2, &entries);
    FTQ_RETURN_IF_ERROR(w->lut_h2.upload(lut_h2, entries));
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;
    if (t->fmt.flags & FTQ_F_ROT_IN_128) FTQ_RETURN_IF_ERROR(w->signs_in.upload(t->signs_in, w->pc / 8));
    if (t->fmt.flags & FTQ_F_ROT_OUT_128) FTQ_RETURN_IF_ERROR(w->signs_out.upload(t->signs_out, w->pr / 8));
    w->payload_ptr = w->payload.p;
    w->scales_ptr = w->scales.p;
    w->signs_in_ptr = w->signs_in.p;
    w->signs_out_ptr = w->signs_out.p;
    // Publish only after pageable host uploads are visible to nonblocking streams.
    FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
    *out = w.release();
    return FTQ_OK;
}

ftq_status ftq_cuda_tensor_from_device_ptrs(ftq_cuda_ctx *ctx, const ftq_format *fmt,
                                            const ftq_cuda_device_spans *sp,
                                            ftq_cuda_tensor **out) {
    if (!out) return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !fmt || !sp || !sp->d_payload || !sp->d_scales) return FTQ_E_INVALID_ARG;
    FTQ_RETURN_IF_ERROR(ftq_format_validate(fmt));
    if ((reinterpret_cast<uintptr_t>(sp->d_payload) & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    const uintptr_t sc_align = (fmt->scale_kind == FTQ_SCALE_FP32) ? 3u : 1u;
    if ((reinterpret_cast<uintptr_t>(sp->d_scales) & sc_align) != 0u) return FTQ_E_BAD_ALIGNMENT;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));

    std::unique_ptr<ftq_cuda_tensor> w(new(std::nothrow) ftq_cuda_tensor{});
    if (!w) return FTQ_E_OUT_OF_MEMORY;
    w->fmt = *fmt;
    w->device = ctx->device;
    w->pr = ftq_internal::padded_rows_for(*fmt);
    w->pc = ftq_internal::padded_cols_for(*fmt);
    if (!w->pr || !w->pc) return FTQ_E_BAD_SHAPE;
    unsigned nr = w->pr / 16;

    const uint64_t need_scales = uint64_t(w->pr) * (fmt->scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (sp->scales_bytes != need_scales) return FTQ_E_CORRUPT;

    if (fmt->flags & FTQ_F_VAR_RATE) {
        if (sp->tile_row_pitch_bytes != 0u) return FTQ_E_INVALID_ARG;
        uint64_t need_rm = uint64_t(nr) * sizeof(ftq_row_meta);
        if (!sp->d_row_meta || sp->row_meta_bytes != need_rm) return FTQ_E_CORRUPT;
        std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
        std::unique_ptr<TileRowRate[]> rows(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_rm || !rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), sp->d_row_meta, size_t(need_rm), cudaMemcpyDeviceToHost));
        uint64_t expect_off = 0;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = h_rm[r];
            if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                return FTQ_E_CORRUPT;
            if (m.byte_offset != expect_off) return FTQ_E_CORRUPT;
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, rows[r]));
            host_tile_row_i8_grid_eligible[r] = ftq_internal::is_tile_row_i8_grid_eligible(
                fmt->lut_kind, (uint8_t)rows[r].fine_bits, rows[r].fine_delta) ? 1u : 0u;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
            uint64_t row_b = uint64_t(w->pc / 16) * rows[r].tile_bytes;
            if (row_b > UINT64_MAX - expect_off) return FTQ_E_BAD_SHAPE;
            expect_off += row_b;
        }
        if (expect_off > SIZE_MAX || sp->payload_bytes < expect_off) return FTQ_E_CORRUPT;
        w->i8_grid_mode = (num_eligible_tile_rows == nr) ? i8_grid_all_eligible
                        : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        if (w->i8_grid_mode == i8_grid_mixed) {
            FTQ_RETURN_IF_ERROR(w->tile_row_i8_grid_eligible.upload(host_tile_row_i8_grid_eligible.get(), nr));
        }
        w->packed_payload_bytes = size_t(expect_off);
        w->readable_payload_bytes = w->packed_payload_bytes;
        w->payload_storage_bytes = w->packed_payload_bytes;
        FTQ_RETURN_IF_ERROR(w->rates.upload(rows.get(), nr));
    } else {
        FTQ_RETURN_IF_ERROR(make_tile_row_rate(fmt->rate_q3, fmt->fine_delta, 0, w->fixed));
        w->i8_grid_mode = ftq_internal::is_tile_row_i8_grid_eligible(
            fmt->lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta)
            ? i8_grid_all_eligible : i8_grid_none_eligible;
        size_t row_w = 0, tight_bytes = 0, span_prev = 0, min_bytes = 0, stor_bytes = 0;
        if (!ftq_internal::safe_mul_size(size_t(w->pc / 16), size_t(w->fixed.tile_bytes), &row_w) ||
            !ftq_internal::safe_mul_size(size_t(nr), row_w, &tight_bytes))
            return FTQ_E_BAD_SHAPE;
        if (sp->tile_row_pitch_bytes > SIZE_MAX) return FTQ_E_BAD_SHAPE;
        size_t pitch = sp->tile_row_pitch_bytes ? size_t(sp->tile_row_pitch_bytes) : row_w;
        if (pitch < row_w || (pitch & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;
        if (!ftq_internal::safe_mul_size(size_t(nr - 1), pitch, &span_prev) ||
            !ftq_internal::safe_add_size(span_prev, row_w, &min_bytes) ||
            !ftq_internal::safe_mul_size(size_t(nr), pitch, &stor_bytes))
            return FTQ_E_BAD_SHAPE;
        if (sp->payload_bytes < min_bytes) return FTQ_E_CORRUPT;
        w->tile_row_width_bytes = row_w;
        w->tile_row_pitch_bytes = pitch;
        w->packed_payload_bytes = tight_bytes;
        w->readable_payload_bytes = min_bytes;
        w->payload_storage_bytes = stor_bytes;
    }
    /* Borrow caller's device payload zero-copy (never repack or free). */
    w->payload_ptr = sp->d_payload;

    /* Scales: borrow directly if FP32, or convert tiny FP16 scales into FP32 sidecar. */
    if (fmt->scale_kind == FTQ_SCALE_FP32) {
        w->scales_ptr = reinterpret_cast<const float *>(sp->d_scales);
    } else {
        std::unique_ptr<uint16_t[]> h_sc16(new(std::nothrow) uint16_t[w->pr]);
        std::unique_ptr<float[]> h_sc32(new(std::nothrow) float[w->pr]);
        if (!h_sc16 || !h_sc32) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_sc16.get(), sp->d_scales, size_t(need_scales), cudaMemcpyDeviceToHost));
        for (unsigned r = 0; r < w->pr; ++r) {
            float sc = ftq_internal::fp16_to_fp32(h_sc16[r]);
            if (!std::isfinite(sc) || sc < 0.0f) return FTQ_E_CORRUPT;
            h_sc32[r] = sc;
        }
        FTQ_RETURN_IF_ERROR(w->scales.upload(h_sc32.get(), w->pr));
        w->scales_ptr = w->scales.p;
    }

    /* LUT sidecars (tiny: <= 8 KB): resolve built-in or copy custom LUT from device. */
    const void *h_lut_ptr = nullptr;
    std::unique_ptr<uint8_t[]> h_lut_buf;
    if (fmt->flags & FTQ_F_CUSTOM_LUT) {
        size_t lb = ftq_lut_byte_size(fmt->lut_kind);
        if (!sp->d_lut || sp->lut_bytes != lb) return FTQ_E_CORRUPT;
        h_lut_buf.reset(new(std::nothrow) uint8_t[lb]);
        if (!h_lut_buf) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_lut_buf.get(), sp->d_lut, lb, cudaMemcpyDeviceToHost));
        if (ftq_internal::is_lut_int8(fmt->lut_kind)) {
            const int8_t *p = reinterpret_cast<const int8_t *>(h_lut_buf.get());
            for (size_t i = 0; i < lb; ++i) if (p[i] < 0) return FTQ_E_CORRUPT;
        } else {
            for (size_t i = 0; i < lb; i += 2) {
                float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(h_lut_buf.get() + i));
                if (!std::isfinite(v)) return FTQ_E_CORRUPT;
            }
        }
        h_lut_ptr = h_lut_buf.get();
    } else {
        h_lut_ptr = ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
        if (!h_lut_ptr) return FTQ_E_UNSUPPORTED;
    }
    ftq_internal::PairLutF32 precise;
    ftq_internal::resolve_lut_f32_from_raw(fmt->lut_kind, h_lut_ptr, precise);
    float2 pairs[FTQ_LUT_MAX_ENTRIES];
    for (unsigned i = 0; i < precise.entries; ++i) pairs[i] = {precise.a[i], precise.b[i]};
    FTQ_RETURN_IF_ERROR(w->precise.upload(pairs, precise.entries));
    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], entries;
    ftq_internal::resolve_lut_half2_u32(fmt->lut_kind, h_lut_ptr, lut_h2, &entries);
    FTQ_RETURN_IF_ERROR(w->lut_h2.upload(lut_h2, entries));
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;

    /* Borrow signs_in / signs_out directly on device (zero copy). */
    if (fmt->flags & FTQ_F_ROT_IN_128) {
        if (!sp->d_signs_in || sp->signs_in_bytes != uint64_t(w->pc / 8)) return FTQ_E_CORRUPT;
        w->signs_in_ptr = sp->d_signs_in;
    }
    if (fmt->flags & FTQ_F_ROT_OUT_128) {
        if (!sp->d_signs_out || sp->signs_out_bytes != uint64_t(w->pr / 8)) return FTQ_E_CORRUPT;
        w->signs_out_ptr = sp->d_signs_out;
    }
    FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
    *out = w.release();
    return FTQ_OK;
}

ftq_status ftq_cuda_tensor_from_device_blob(ftq_cuda_ctx *ctx, const uint8_t hdr64[64],
                                            const uint8_t *d_blob, uint64_t blob_bytes,
                                            ftq_cuda_tensor **out) {
    if (!out) return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !hdr64 || !d_blob) return FTQ_E_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_blob) & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    ftq_blob_layout lay{};
    FTQ_RETURN_IF_ERROR(ftq_blob_parse_header(hdr64, blob_bytes, &lay));
    ftq_cuda_device_spans sp{};
    sp.d_payload = d_blob + lay.payload_offset;
    sp.payload_bytes = lay.payload_bytes;
    sp.d_scales = d_blob + lay.scales_offset;
    sp.scales_bytes = lay.scales_bytes;
    if (lay.lut_bytes) {
        sp.d_lut = d_blob + lay.lut_offset;
        sp.lut_bytes = lay.lut_bytes;
    }
    if (lay.signs_in_bytes) {
        sp.d_signs_in = d_blob + lay.signs_in_offset;
        sp.signs_in_bytes = lay.signs_in_bytes;
    }
    if (lay.signs_out_bytes) {
        sp.d_signs_out = d_blob + lay.signs_out_offset;
        sp.signs_out_bytes = lay.signs_out_bytes;
    }
    if (lay.row_meta_bytes) {
        sp.d_row_meta = d_blob + lay.row_meta_offset;
        sp.row_meta_bytes = lay.row_meta_bytes;
    }
    return ftq_cuda_tensor_from_device_ptrs(ctx, &lay.fmt, &sp, out);
}

void ftq_cuda_tensor_destroy(ftq_cuda_tensor *w) {
    if (w) {
        DeviceGuard guard;
        (void)guard.enter(w->device);
        delete w;
    }
}

ftq_status ftq_cuda_fwht128_batch_f32_device(float *data, uint32_t batch, uint32_t padded_width,
                                             const uint8_t *signs, int pre, void *stream) {
    if (!batch || !padded_width) return FTQ_OK;
    if (!data || (padded_width % 128u) != 0u) return FTQ_E_INVALID_ARG;
    size_t sb = size_t(padded_width / 128u);
    size_t total_blocks = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch), sb, &total_blocks) ||
        total_blocks > SIZE_MAX / (128u * sizeof(float)))
        return FTQ_E_BAD_SHAPE;
    (void)cudaGetLastError();
    return transform(data, total_blocks, 1, sb, signs, pre != 0, static_cast<cudaStream_t>(stream));
}

ftq_status ftq_cuda_fwht128_batch_f16_device(uint16_t *data, uint32_t batch, uint32_t padded_width,
                                             const uint8_t *signs, int pre, void *stream) {
    if (!batch || !padded_width) return FTQ_OK;
    if (!data || (padded_width % 128u) != 0u) return FTQ_E_INVALID_ARG;
    size_t sb = size_t(padded_width / 128u);
    size_t total_blocks = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch), sb, &total_blocks) ||
        total_blocks > SIZE_MAX / (128u * sizeof(uint16_t)))
        return FTQ_E_BAD_SHAPE;
    (void)cudaGetLastError();
    fwht_f16_rows<<<grid((total_blocks + 3) / 4), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        data, total_blocks, sb, signs, pre != 0);
    return status(cudaGetLastError());
}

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
        FTQ_RETURN_IF_ERROR(transform(dx.p, w->pc / 128, 1, w->pc / 128, w->signs_in_ptr, true, nullptr));
    FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, dx.p, w->pc, dy.p, w->pr, nullptr));
    if (w->signs_out_ptr)
        FTQ_RETURN_IF_ERROR(transform(dy.p, w->pr / 128, 1, w->pr / 128, w->signs_out_ptr, false, nullptr));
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

    // A stream-ordered allocation avoids races across concurrent callers
    // and keeps the logical-size FP16 API asynchronous even with padding.
    float *tmp = nullptr;
    size_t scratch = w->signs_in_ptr ? size_t(w->pc) * (sizeof(float) + sizeof(uint16_t)) : 0;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMallocAsync(reinterpret_cast<void **>(&tmp), scratch + size_t(w->pr) * sizeof(float), stream));
    float *out = tmp;
    auto enqueue = [&]() -> ftq_status {
        const uint16_t *input = x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            float *rotated = tmp + w->pr;
            uint16_t *packed = reinterpret_cast<uint16_t *>(rotated + w->pc);
            unsigned blocks = grid((size_t(w->pc) + threads - 1) / threads);
            convert<<<blocks, threads, 0, stream>>>(x, nx, rotated, w->pc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            FTQ_RETURN_IF_ERROR(transform(rotated, w->pc / 128, 1, w->pc / 128, w->signs_in_ptr, true, stream));
            convert<<<blocks, threads, 0, stream>>>(rotated, w->pc, packed, w->pc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            input = packed;
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, input, nx, out, w->pr, stream));
        if (w->signs_out_ptr)
            FTQ_RETURN_IF_ERROR(transform(out, w->pr / 128, 1, w->pr / 128, w->signs_out_ptr, false, stream));
        convert<<<grid((size_t(w->fmt.rows) + threads - 1) / threads), threads, 0, stream>>>
            (out, w->fmt.rows, y, w->fmt.rows);
        return status(cudaGetLastError());
    };
    ftq_status result = enqueue();
    ftq_status cleanup = status(cudaFreeAsync(tmp, stream));
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_decode_f32(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                               float *dst, uint32_t flags) {
    if (!dst) return FTQ_E_INVALID_ARG;
    if ((flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_E_UNSUPPORTED;
    const bool keep_rot = (flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded   = (flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    Buffer<float> m;
    FTQ_RETURN_IF_ERROR(decode_stored_matrix_f32(*w, m));
    size_t blocks = size_t(w->pr) * w->pc / 128;
    if (!keep_rot) {
        if (w->signs_in_ptr)
            FTQ_RETURN_IF_ERROR(transform(m.p, blocks, 1, w->pc / 128, w->signs_in_ptr, false, nullptr));
        if (w->signs_out_ptr)
            FTQ_RETURN_IF_ERROR(transform<true>(m.p, blocks, w->pc, 1, w->signs_out_ptr, false, nullptr));
    }
    const unsigned out_rows = padded ? w->pr : w->fmt.rows;
    const unsigned out_cols = padded ? w->pc : w->fmt.cols;
    size_t width = size_t(out_cols) * sizeof(float);
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy2D(dst, width, m.p, size_t(w->pc) * sizeof(float),
                                          width, out_rows, cudaMemcpyDeviceToHost));
    return m.release();
}

ftq_status ftq_cuda_dequant_i8_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                      int8_t *d_q8, ptrdiff_t dst_row_stride_bytes,
                                      float *d_row_scales, uint32_t decode_flags, void *cuda_stream) {
    if (!d_q8 || !d_row_scales) return FTQ_E_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_E_UNSUPPORTED;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const unsigned rows = padded ? w->pr : w->fmt.rows;
    const unsigned cols = padded ? w->pc : w->fmt.cols;
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), cols, rows));
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    const uint8_t *tile_row_i8_grid_eligible =
        (w->i8_grid_mode == i8_grid_mixed) ? w->tile_row_i8_grid_eligible.p : nullptr;
    if (w->i8_grid_mode == i8_grid_all_eligible || w->i8_grid_mode == i8_grid_mixed) {
        const bool may_have_i8_grid_overflow = (w->rates.p != nullptr) || (w->fixed.fine_bits > 0u);
        uint8_t *d_row_i8_grid_overflow = nullptr;
        if (may_have_i8_grid_overflow) {
            FTQ_CUDA_RETURN_IF_ERROR(cudaMallocAsync(
                reinterpret_cast<void **>(&d_row_i8_grid_overflow), size_t(rows), stream));
        }
        auto enqueue_i8_grid_path = [&]() -> ftq_status {
            if (d_row_i8_grid_overflow) {
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_row_i8_grid_overflow, 0, size_t(rows), stream));
            }
            size_t tiles = size_t(w->pr / 16) * (w->pc / 16);
            decode_i8_grid_codes<<<grid(tiles), threads, 0, stream>>>(
                w->view(), tiles, rows, cols, d_q8, dst_row_stride_bytes,
                probe_cpu_decode_uses_fma(), tile_row_i8_grid_eligible, d_row_i8_grid_overflow);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            write_i8_grid_row_scales<<<grid((size_t(rows) + threads - 1) / threads), threads, 0, stream>>>(
                w->scales_ptr, rows, d_row_scales, tile_row_i8_grid_eligible);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            if (d_row_i8_grid_overflow) {
                requantize_i8_overflow_rows_absmax<<<grid((size_t(rows) + 3) / 4), threads, 0, stream>>>(
                    w->view(), rows, cols, d_q8, dst_row_stride_bytes, d_row_scales,
                    d_row_i8_grid_overflow, probe_cpu_decode_uses_fma());
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            return FTQ_OK;
        };
        ftq_status ex_res = enqueue_i8_grid_path();
        ftq_status ex_cl = d_row_i8_grid_overflow ? status(cudaFreeAsync(d_row_i8_grid_overflow, stream)) : FTQ_OK;
        if (ex_res != FTQ_OK) return ex_res;
        if (ex_cl != FTQ_OK) return ex_cl;
        if (w->i8_grid_mode == i8_grid_all_eligible) return FTQ_OK;
    }
    float *tmp = nullptr;
    size_t count = 0, tmp_bytes = 0;
    if (!ftq_internal::safe_mul_size(size_t(w->pr), size_t(w->pc), &count) ||
        !ftq_internal::safe_mul_size(count, sizeof(float), &tmp_bytes))
        return FTQ_E_BAD_SHAPE;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMallocAsync(reinterpret_cast<void **>(&tmp), tmp_bytes, stream));
    auto enqueue = [&]() -> ftq_status {
        decode_f32_stored<<<grid(count / 256), threads, 0, stream>>>(
            w->view(), count / 256, tmp, probe_cpu_decode_uses_fma());
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        quantize_f32_rows_absmax_i8<<<grid((size_t(rows) + 3) / 4), threads, 0, stream>>>(
            tmp, w->pc, cols, rows, d_q8, dst_row_stride_bytes, d_row_scales, tile_row_i8_grid_eligible);
        return status(cudaGetLastError());
    };
    ftq_status res = enqueue();
    ftq_status cl = status(cudaFreeAsync(tmp, stream));
    return res == FTQ_OK ? cl : res;
}

ftq_status ftq_cuda_decode_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                      uint16_t *d_f16, ptrdiff_t dst_row_stride_bytes,
                                      uint32_t decode_flags, void *cuda_stream) {
    if (!d_f16) return FTQ_E_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_E_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    const unsigned rows = padded ? w->pr : w->fmt.rows;
    const unsigned cols = padded ? w->pc : w->fmt.cols;
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), cols, rows));
    const ptrdiff_t stride_elems = dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t);
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    if (keep_rot || (!w->signs_in_ptr && !w->signs_out_ptr)) {
        size_t tiles = size_t(w->pr / 16) * (w->pc / 16);
        decode_f16_stored<<<grid(tiles), threads, 0, stream>>>(
            w->view(), tiles, rows, cols, d_f16, stride_elems, probe_cpu_decode_uses_fma());
        return status(cudaGetLastError());
    }
    float *tmp = nullptr;
    size_t count = 0, tmp_bytes = 0;
    if (!ftq_internal::safe_mul_size(size_t(w->pr), size_t(w->pc), &count) ||
        !ftq_internal::safe_mul_size(count, sizeof(float), &tmp_bytes))
        return FTQ_E_BAD_SHAPE;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMallocAsync(reinterpret_cast<void **>(&tmp), tmp_bytes, stream));
    auto enqueue = [&]() -> ftq_status {
        decode_f32_stored<<<grid(count / 256), threads, 0, stream>>>(
            w->view(), count / 256, tmp, probe_cpu_decode_uses_fma());
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        size_t blocks = count / 128;
        if (w->signs_in_ptr)
            FTQ_RETURN_IF_ERROR(transform(tmp, blocks, 1, w->pc / 128, w->signs_in_ptr, false, stream));
        if (w->signs_out_ptr)
            FTQ_RETURN_IF_ERROR(transform<true>(tmp, blocks, w->pc, 1, w->signs_out_ptr, false, stream));
        f32_to_f16_2d<<<grid((size_t(rows) * cols + threads - 1) / threads), threads, 0, stream>>>(
            tmp, w->pc, rows, cols, d_f16, stride_elems);
        return status(cudaGetLastError());
    };
    ftq_status res = enqueue();
    ftq_status cl = status(cudaFreeAsync(tmp, stream));
    return res == FTQ_OK ? cl : res;
}

ftq_status ftq_cuda_dequant_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                       uint16_t *d_f16, ptrdiff_t dst_row_stride_bytes,
                                       uint32_t decode_flags, void *cuda_stream) {
    return ftq_cuda_decode_f16_device(ctx, w, d_f16, dst_row_stride_bytes, decode_flags, cuda_stream);
}

ftq_status ftq_cuda_dequant_i8(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                               int8_t *dst, float *scales) {
    if (!dst || !scales) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    const unsigned rows = w->fmt.rows;
    const unsigned cols = w->fmt.cols;
    const size_t logical_count = size_t(rows) * cols;
    Buffer<int8_t> dq;
    Buffer<float> ds;
    FTQ_RETURN_IF_ERROR(dq.alloc(logical_count));
    FTQ_RETURN_IF_ERROR(ds.alloc(rows));
    FTQ_RETURN_IF_ERROR(ftq_cuda_dequant_i8_device(ctx, w, dq.p, ptrdiff_t(cols), ds.p, FTQ_DECODE_DEFAULT, nullptr));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(dst, dq.p, logical_count, cudaMemcpyDeviceToHost));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(scales, ds.p, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost));
    FTQ_RETURN_IF_ERROR(ds.release());
    return dq.release();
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
