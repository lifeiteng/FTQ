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
    const uint16_t *lut_i8;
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

// 1-warp-per-tile 合并访存与解包辅助函数（要求同 warp 全 32 通道均到达 shuffle）。
__device__ __forceinline__ uint32_t load_coarse_word_warp(const uint32_t *words, unsigned n_coarse, unsigned lane) {
    return (lane < n_coarse) ? words[lane] : 0u;
}
__device__ __forceinline__ unsigned extract_state_warp(uint32_t w_lane, unsigned nc, unsigned n_coarse, unsigned j) {
    if (nc == 32u) {
        unsigned r = j >> 3;
        unsigned i = j & 7u;
        uint32_t curr = __shfl_sync(0xFFFFFFFFu, w_lane, r);
        uint32_t prev = __shfl_sync(0xFFFFFFFFu, w_lane, (r - 1u) & 15u);
        return __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
    }
    unsigned end = ((j + 1u) * nc) >> 3;
    unsigned wi = (end - 1u) >> 5;
    unsigned prev_wi = wi ? (wi - 1u) : (n_coarse - 1u);
    uint32_t hi_w = __shfl_sync(0xFFFFFFFFu, w_lane, wi);
    uint32_t lo_w = __shfl_sync(0xFFFFFFFFu, w_lane, prev_wi);
    return __funnelshift_r(hi_w, lo_w, (32u - end) & 31u) & 0xffffu;
}
struct FineWarpWords {
    uint32_t lh, two, one;
};
__device__ __forceinline__ FineWarpWords load_fine_warp(const uint32_t *p, unsigned fb, unsigned lane) {
    FineWarpWords fw{};
    if (fb & 4u) {
        fw.lh = p[lane];
        p += 32;
    }
    if (fb & 2u) {
        fw.two = (lane < 16u) ? p[lane] : 0u;
        p += 16;
    }
    if (fb & 1u) {
        const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
        fw.one = (lane < 16u) ? uint32_t(p16[lane]) : 0u;
    }
    return fw;
}
__device__ __forceinline__ void unpack_fine_pair_warp(
    FineWarpWords fw, unsigned fb, unsigned r, unsigned i, unsigned &ca, unsigned &cb) {
    ca = 0u;
    cb = 0u;
    if (fb & 4u) {
        uint32_t lh_r = __shfl_sync(0xFFFFFFFFu, fw.lh, (i < 4u) ? r : (16u + r));
        unsigned sh = 8u * (i & 3u);
        ca = (lh_r >> sh) & 15u;
        cb = (lh_r >> (sh + 4u)) & 15u;
    }
    if (fb & 2u) {
        uint32_t two_r = __shfl_sync(0xFFFFFFFFu, fw.two, r);
        ca |= ((two_r >> (4u * i)) & 3u) << (fb & 4u);
        cb |= ((two_r >> (4u * i + 2u)) & 3u) << (fb & 4u);
    }
    if (fb & 1u) {
        uint32_t one_r = __shfl_sync(0xFFFFFFFFu, fw.one, r);
        ca |= ((one_r >> (2u * i)) & 1u) << (fb & 6u);
        cb |= ((one_r >> (2u * i + 1u)) & 1u) << (fb & 6u);
    }
}
__device__ __forceinline__ void write_i8x2(int8_t *p, int8_t a, int8_t b) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        *reinterpret_cast<uint16_t *>(p) = uint16_t(uint8_t(a)) | (uint16_t(uint8_t(b)) << 8);
    } else {
        p[0] = a;
        p[1] = b;
    }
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
__device__ __forceinline__ float2 emit_smem_f32(const uint32_t *lut2_sm, unsigned s,
                                                 unsigned lut_shift, unsigned lut_mask) {
    return __half22float2(emit(lut2_sm, s, lut_shift, lut_mask));
}
template<int BlockThreads>
__device__ __forceinline__ void load_lut_h2_smem(uint32_t *lut_sm, const Weights &w) {
    const uint4 *src = reinterpret_cast<const uint4 *>(w.lut_h2);
    uint4 *dst = reinterpret_cast<uint4 *>(lut_sm);
    const unsigned n_vec = (w.lut_mask + 1u) >> 2;
    for (unsigned i = threadIdx.x; i < n_vec; i += BlockThreads) {
        dst[i] = src[i];
    }
    __syncthreads();
}

// 编译期特化 1-warp-per-tile 解包与向量写回辅助函数（全 warp 32 lane 必须同步进入 shuffle）。
template<int NC_STATIC>
__device__ __forceinline__ uint32_t load_coarse_word_warp_t(const uint32_t *words, unsigned n_coarse, unsigned lane) {
    const unsigned n = (NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse;
    return (lane < n) ? words[lane] : 0u;
}
template<int NC_STATIC>
__device__ __forceinline__ unsigned extract_state_warp_t(uint32_t w_lane, unsigned nc_dyn, unsigned n_coarse, unsigned j) {
    if constexpr (NC_STATIC == 32) {
        unsigned r = j >> 3;
        unsigned i = j & 7u;
        uint32_t curr = __shfl_sync(full, w_lane, r);
        uint32_t prev = __shfl_sync(full, w_lane, (r - 1u) & 15u);
        return __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
    } else {
        const unsigned nc = (NC_STATIC > 0) ? unsigned(NC_STATIC) : nc_dyn;
        const unsigned nw = (NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse;
        if constexpr (NC_STATIC == 0) {
            if (nc == 32u) {
                unsigned r = j >> 3;
                unsigned i = j & 7u;
                uint32_t curr = __shfl_sync(full, w_lane, r);
                uint32_t prev = __shfl_sync(full, w_lane, (r - 1u) & 15u);
                return __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
            }
        }
        unsigned end = ((j + 1u) * nc) >> 3;
        unsigned wi = (end - 1u) >> 5;
        unsigned prev_wi = wi ? (wi - 1u) : (nw - 1u);
        uint32_t hi_w = __shfl_sync(full, w_lane, wi);
        uint32_t lo_w = __shfl_sync(full, w_lane, prev_wi);
        return __funnelshift_r(hi_w, lo_w, (32u - end) & 31u) & 0xffffu;
    }
}
template<int FB_STATIC>
__device__ __forceinline__ FineWarpWords load_fine_warp_t(const uint32_t *p, unsigned fb_dyn, unsigned lane) {
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    FineWarpWords fw{};
    if (fb & 4u) {
        fw.lh = p[lane];
        p += 32;
    }
    if (fb & 2u) {
        fw.two = (lane < 16u) ? p[lane] : 0u;
        p += 16;
    }
    if (fb & 1u) {
        const uint16_t *p16 = reinterpret_cast<const uint16_t *>(p);
        fw.one = (lane < 16u) ? uint32_t(p16[lane]) : 0u;
    }
    return fw;
}
template<int FB_STATIC>
__device__ __forceinline__ void unpack_fine_pair_warp_t(
    FineWarpWords fw, unsigned fb_dyn, unsigned r, unsigned i, unsigned &ca, unsigned &cb) {
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    ca = 0u;
    cb = 0u;
    if (fb & 4u) {
        uint32_t lh_r = __shfl_sync(full, fw.lh, (i < 4u) ? r : (16u + r));
        unsigned sh = 8u * (i & 3u);
        ca = (lh_r >> sh) & 15u;
        cb = (lh_r >> (sh + 4u)) & 15u;
    }
    if (fb & 2u) {
        uint32_t two_r = __shfl_sync(full, fw.two, r);
        ca |= ((two_r >> (4u * i)) & 3u) << (fb & 4u);
        cb |= ((two_r >> (4u * i + 2u)) & 3u) << (fb & 4u);
    }
    if (fb & 1u) {
        uint32_t one_r = __shfl_sync(full, fw.one, r);
        ca |= ((one_r >> (2u * i)) & 1u) << (fb & 6u);
        cb |= ((one_r >> (2u * i + 1u)) & 1u) << (fb & 6u);
    }
}
// 合并 4 字节对齐 INT8 写入（lane ^ 1 交换相邻两对后由偶数 i 发射 STG.U32）。
__device__ __forceinline__ void write_i8x4_warp(
    int8_t *dst_r, unsigned col0, unsigned cols, unsigned i, int8_t ca8, int8_t cb8, bool active_row) {
    uint32_t pair16 = uint32_t(uint8_t(ca8)) | (uint32_t(uint8_t(cb8)) << 8);
    uint32_t partner16 = __shfl_xor_sync(full, pair16, 1u);
    if (!active_row) return;
    unsigned quad_col0 = col0 & ~3u;
    bool can_u32 = (quad_col0 + 3u < cols) && ((reinterpret_cast<uintptr_t>(dst_r) & 3u) == 0u);
    if (can_u32) {
        if ((i & 1u) == 0u) {
            *reinterpret_cast<uint32_t *>(dst_r + col0) = pair16 | (partner16 << 16);
        }
    } else if (col0 + 1u < cols) {
        write_i8x2(dst_r + col0, ca8, cb8);
    } else if (col0 < cols) {
        dst_r[col0] = ca8;
    }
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
    uint32_t f3_sm[64];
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
    if (fb == 3u) {
        float f3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned idx = ((planes.two >> (4 * i)) & 15u) | (((planes.one >> (2 * i)) & 3u) << 4);
            float2 v = __half22float2(as_half2(ft.f3_sm[idx]));
            f3 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f3));
        }
        low += f3;
        return;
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

// 半 warp (16 线程) 合并加载并使用 4 字循环窗口 + __funnelshift_r 一次提取全部 8 个粗码状态；
// 对奇数 tail tile，越界半 warp 加载 0 但仍全掩码参与 shuffle。
template<int NC_STATIC, bool FullTile>
__device__ __forceinline__ void load_states_halfwarp(
    const uint32_t *base, unsigned tw, unsigned first, unsigned tiles,
    unsigned r, unsigned nc_dyn, unsigned (&states)[8]) {
    unsigned lane = threadIdx.x & 31u;
    unsigned tc = first + (lane >> 4);
    const bool valid_tc = FullTile || (tc < tiles);
    unsigned nc = (NC_STATIC > 0) ? unsigned(NC_STATIC) : nc_dyn;
    unsigned N = nc >> 1;
    const uint32_t *tile = base + size_t(tc) * tw;
    uint32_t w_lo = (valid_tc && r < N) ? tile[r] : 0u;
    if constexpr (NC_STATIC == 0 || NC_STATIC == 32) {
        if (nc == 32u) {
            unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
            uint32_t prev = __shfl_sync(0xFFFFFFFFu, w_lo, prev_lane);
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                states[i] = __funnelshift_r(w_lo, prev, 28 - 4 * i) & 0xffff;
            return;
        }
    }
    uint32_t w_hi = 0u;
    if constexpr (NC_STATIC == 0 || NC_STATIC > 32) {
        w_hi = (valid_tc && (r + 16u) < N) ? tile[r + 16u] : 0u;
    }
    unsigned half_base = lane & 16u;
    unsigned end0 = ((8u * r + 1u) * nc) >> 3;
    unsigned wi_min = (end0 - 1u) >> 5;
    unsigned idx0 = wi_min ? (wi_min - 1u) : (N - 1u);
    unsigned idx1 = wi_min;
    unsigned idx2 = (wi_min + 1u < N) ? (wi_min + 1u) : 0u;
    unsigned idx3 = (idx2 + 1u < N) ? (idx2 + 1u) : 0u;
    auto fetch = [&](unsigned idx) -> uint32_t {
        uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_lo, half_base | (idx & 15u));
        if constexpr (NC_STATIC == 0 || NC_STATIC > 32) {
            uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_hi, half_base | (idx & 15u));
            return (idx < 16u) ? lo : hi;
        }
        return lo;
    };
    uint32_t w0 = fetch(idx0);
    uint32_t w1 = fetch(idx1);
    uint32_t w2 = fetch(idx2);
    if constexpr (NC_STATIC == 40 || (NC_STATIC > 0 && NC_STATIC <= 36)) {
        // nc <= 36 与 nc == 40 时单行跨度 <= 1 个字跳变 (d 只可能为 0 或 1)，省去 w3。
        #pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            unsigned end_i = ((8u * r + i + 1u) * nc) >> 3;
            unsigned wi = (end_i - 1u) >> 5;
            bool step = (wi != wi_min);
            uint32_t curr = step ? w2 : w1;
            uint32_t prev = step ? w1 : w0;
            states[i] = __funnelshift_r(curr, prev, (32u - end_i) & 31u) & 0xffffu;
        }
    } else {
        uint32_t w3 = fetch(idx3);
        #pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            unsigned end_i = ((8u * r + i + 1u) * nc) >> 3;
            unsigned wi = (end_i - 1u) >> 5;
            unsigned d = wi - wi_min;
            uint32_t curr = (d == 0u) ? w1 : ((d == 1u) ? w2 : w3);
            uint32_t prev = (d == 0u) ? w0 : ((d == 1u) ? w1 : w2);
            states[i] = __funnelshift_r(curr, prev, (32u - end_i) & 31u) & 0xffffu;
        }
    }
}

// Each half-warp reads one K tile, with consecutive lanes handling consecutive rows.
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

// 一次解码并重建整条 16-col tile 权重 (FP32)，供多 token 小 batch 融合 GEMM 复用 LUT 与位解包开销。
__device__ __forceinline__ void decode_weight_tile_f32(
    const uint32_t *lut, const FineTables &ft,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float delta, float2 (&w2)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w2[i] = __half22float2(emit(lut, states[i], w.lut_shift, w.lut_mask));
    }
    if (fb == 0u) return;
    if (fb == 3u) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned idx = ((planes.two >> (4 * i)) & 15u) | (((planes.one >> (2 * i)) & 3u) << 4);
            float2 fv = __half22float2(as_half2(ft.f3_sm[idx]));
            w2[i].x = fmaf(delta, fv.x, w2[i].x);
            w2[i].y = fmaf(delta, fv.y, w2[i].y);
        }
        return;
    }
    if (fb & 4u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = __half22float2(as_half2(ft.f4_sm[(planes.lo >> (8 * i)) & 255u]));
            w2[i].x = fmaf(delta, fv.x, w2[i].x);
            w2[i].y = fmaf(delta, fv.y, w2[i].y);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = __half22float2(as_half2(ft.f4_sm[(planes.hi >> (8 * i)) & 255u]));
            w2[i + 4].x = fmaf(delta, fv.x, w2[i + 4].x);
            w2[i + 4].y = fmaf(delta, fv.y, w2[i + 4].y);
        }
    }
    if (fb & 2u) {
        float sc = (fb >= 4u) ? (16.0f * delta) : delta;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 fv = __half22float2(as_half2(ft.f2_sm[(planes.two >> (4 * i)) & 15u]));
            w2[i].x = fmaf(sc, fv.x, w2[i].x);
            w2[i].y = fmaf(sc, fv.y, w2[i].y);
        }
    }
    if (fb & 1u) {
        float sc = (fb == 1u) ? delta : ((fb >= 4u) ? (16.0f * delta) : (4.0f * delta));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint2 q = ft.f1_sm4[(planes.one >> (4 * i)) & 15u];
            float2 v0 = __half22float2(as_half2(q.x));
            float2 v1 = __half22float2(as_half2(q.y));
            w2[2 * i].x = fmaf(sc, v0.x, w2[2 * i].x);
            w2[2 * i].y = fmaf(sc, v0.y, w2[2 * i].y);
            w2[2 * i + 1].x = fmaf(sc, v1.x, w2[2 * i + 1].x);
            w2[2 * i + 1].y = fmaf(sc, v1.y, w2[2 * i + 1].y);
        }
    }
}

// 融合小 batch FP16 GEMM (M = 2..16+): 权重只读并解码一次，分摊到同一 CTA 内的 BM 个 token 上。
template<int NC, int FB, bool FullTile, int BM, class Y>
__global__ void __launch_bounds__(256) gemm_f16_fused(
    Weights w, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    Y *y, ptrdiff_t ld_y, unsigned ny) {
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
            write_value(y + ptrdiff_t(m0 + m) * ld_y + row, sum * w.scales[row]);
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template<int FB_STATIC>
__device__ __forceinline__ uint32_t decode_mma_a_pair_h2(
    const uint32_t *lut_sm, unsigned s, FineWarpWords fw, unsigned fb,
    unsigned r, unsigned i, unsigned lut_shift, unsigned lut_mask,
    float fine_delta, float half_range) {
    if constexpr (FB_STATIC == 0) {
        uint32_t h = s * 0x61C88647u;
        return lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
    } else {
        if (fb == 0u) {
            uint32_t h = s * 0x61C88647u;
            return lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        }
        float2 v = emit_smem_f32(lut_sm, s, lut_shift, lut_mask);
        unsigned ca = 0u, cb = 0u;
        unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
        return pack_pair(fmaf(fine_delta, float(ca) - half_range, v.x),
                         fmaf(fine_delta, float(cb) - half_range, v.y));
    }
}

__device__ __forceinline__ uint32_t load_h2_guarded(const uint16_t *xm, unsigned col, unsigned nx) {
    const uint16_t *p = xm + col;
    if ((col + 1u < nx) && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    uint16_t a0 = (col < nx) ? p[0] : 0u;
    uint16_t a1 = (col + 1u < nx) ? p[1] : 0u;
    return uint32_t(a0) | (uint32_t(a1) << 16);
}

// Tensor Core (mma.sync.m16n8k16.f16.f32) 融合小 batch GEMM：每条 warp 一次解包 tile 权重 A 并向 N_CHUNKS 个 8-token B 片段复用。
template<int NC_STATIC, int FB_STATIC, bool FullTile, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256) gemm_f16_mma(
    Weights w, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    Y *y, ptrdiff_t ld_y, unsigned ny) {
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
                write_value(y + ptrdiff_t(m_glob) * ld_y + row, sum * w.scales[row]);
            }
        }
    }
}

__device__ __forceinline__ uint16_t pack_i8x2(int a, int b) {
    return uint16_t(uint8_t(int8_t(a))) | (uint16_t(uint8_t(int8_t(b))) << 8);
}

__device__ __forceinline__ void mma_m16n8k32_s8_s32(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template<unsigned BLOCK_THREADS>
__device__ __forceinline__ void load_lut_i8_signed_smem(uint16_t *lut_signed_sm, Weights w) {
    unsigned entries = w.lut_mask + 1u;
    for (unsigned m = threadIdx.x; m < entries; m += BLOCK_THREADS) {
        uint16_t raw = w.lut_i8[m];
        int qa = int(raw & 0xFFu);
        int qb = int(raw >> 8);
        lut_signed_sm[(m << 2) | 0u] = pack_i8x2(qa, qb);
        lut_signed_sm[(m << 2) | 1u] = pack_i8x2(-qa, qb);
        lut_signed_sm[(m << 2) | 2u] = pack_i8x2(qa, -qb);
        lut_signed_sm[(m << 2) | 3u] = pack_i8x2(-qa, -qb);
    }
    __syncthreads();
}

template<int FB_STATIC>
__device__ __forceinline__ uint16_t decode_mma_i8_pair_u16(
    const uint16_t *lut_signed_sm, unsigned s, FineWarpWords fw, unsigned fb,
    unsigned r, unsigned i, unsigned lut_shift, unsigned lut_mask,
    int half_step, int lf_m1) {
    uint32_t h = s * 0x61C88647u;
    unsigned idx = (h >> lut_shift) & lut_mask;
    unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
    uint16_t p = lut_signed_sm[(idx << 2) | sg];
    if constexpr (FB_STATIC == 0) {
        return p;
    } else {
        if (fb == 0u) return p;
        unsigned ca = 0u, cb = 0u;
        unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
        int a = int(int8_t(p & 0xFFu)) + (2 * int(ca) - lf_m1) * half_step;
        int b = int(int8_t(p >> 8)) + (2 * int(cb) - lf_m1) * half_step;
        a = max(-127, min(127, a));
        b = max(-127, min(127, b));
        return pack_i8x2(a, b);
    }
}

// 在线 per-token 对称 INT8 激活量化（k_pad32 须为 32 的倍数，尾部严格填零）。
__global__ void quantize_f16_to_i8_rows(
    const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols, unsigned k_pad32,
    uint32_t batch, int8_t *q_x, float *x_scales) {
    unsigned m = blockIdx.x;
    if (m >= batch) return;
    unsigned tid = threadIdx.x;
    unsigned warp = tid >> 5, lane = tid & 31u;
    const uint16_t *x_row = x + ptrdiff_t(m) * ld_x;

    float local_mx = 0.0f;
    for (unsigned c = tid; c < valid_cols; c += gemv_threads) {
        local_mx = fmaxf(local_mx, fabsf(read_value(x_row[c])));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
    }
    __shared__ float sm_warp_mx[WARPS];
    __shared__ float sm_inv;
    if (lane == 0u) sm_warp_mx[warp] = local_mx;
    __syncthreads();

    if (tid < 32u) {
        float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
        }
        if (tid == 0u) {
            float scale = __fdiv_rn(mx, 127.0f);
            x_scales[m] = scale;
            sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = sm_inv;
    int8_t *q_row = q_x + size_t(m) * k_pad32;
    for (unsigned c4 = tid * 4u; c4 < k_pad32; c4 += gemv_threads * 4u) {
        uint32_t packed = 0u;
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
            unsigned col = c4 + k;
            int q = 0;
            if (col < valid_cols) {
                q = __float2int_rn(read_value(x_row[col]) * inv);
                q = max(-127, min(127, q));
            }
            packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
        }
        *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
    }
}

// Tensor Core (mma.sync.m16n8k32.s32.s8.s8.s32) 融合 W8A8 GEMM：寄存器内解包 INT8 权重并复用 N_CHUNKS 个 8-token 片段。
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

__device__ __forceinline__ void write_f16x2(uint16_t *p, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        *reinterpret_cast<uint32_t *>(p) = pack_pair(a, b);
    } else {
        write_value(p, a);
        write_value(p + 1, b);
    }
}
// 合并 8 字节对齐 FP16 写入（lane ^ 1 交换相邻对后由偶数 i 发射 STG.E.64）。
__device__ __forceinline__ void write_f16x4_warp(
    uint16_t *dst_r, unsigned col0, unsigned cols, unsigned i, float va, float vb, bool active_row) {
    uint32_t pair32 = pack_pair(va, vb);
    uint32_t partner32 = __shfl_xor_sync(full, pair32, 1u);
    if (!active_row) return;
    unsigned quad_col0 = col0 & ~3u;
    bool can_u64 = (quad_col0 + 3u < cols) && ((reinterpret_cast<uintptr_t>(dst_r) & 7u) == 0u);
    if (can_u64) {
        if ((i & 1u) == 0u) {
            *reinterpret_cast<uint64_t *>(dst_r + col0) = uint64_t(pair32) | (uint64_t(partner32) << 32);
        }
    } else if (col0 + 1u < cols) {
        write_f16x2(dst_r + col0, va, vb);
    } else if (col0 < cols) {
        write_value(dst_r + col0, va);
    }
}

// 1-warp-per-tile 合并访存 + 2D (tc, tr) 无除法网格步进（保留全 padded w.pr*w.pc 输出供 FWHT 使用）。
__global__ void decode_f32_stored(Weights w, unsigned total_tr, unsigned tpr, float *dst, bool fused) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<threads>(lut_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.y; tr < total_tr; tr += gridDim.y) {
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned n_coarse = rate.nc >> 1;
        float half_range = rate.fine_bits ? 0.5f * ((1u << rate.fine_bits) - 1u) : 0.0f;
        float sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            sc_k[k] = w.scales[tr * 16u + r0 + 4u * k];
        }
        for (unsigned tc = blockIdx.x * 4u + warp_id; tc < tpr; tc += gridDim.x * 4u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp(words, n_coarse, lane);
            FineWarpWords fw = rate.fine_bits ? load_fine_warp(words + n_coarse, rate.fine_bits, lane) : FineWarpWords{};
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp(w_lane, rate.nc, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if (rate.fine_bits) unpack_fine_pair_warp(fw, rate.fine_bits, r, i, ca, cb);
                float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                float a = v.x, b = v.y;
                if (rate.fine_bits) {
                    a = apply_fine_delta(a, rate.fine_delta, float(ca) - half_range, fused);
                    b = apply_fine_delta(b, rate.fine_delta, float(cb) - half_range, fused);
                }
                unsigned row = tr * 16u + r;
                float va = mul_ieee(a, sc_k[k]);
                float vb = mul_ieee(b, sc_k[k]);
                float *dst_p = dst + size_t(row) * w.pc + tc * 16u + 2u * i;
                if ((reinterpret_cast<uintptr_t>(dst_p) & 7u) == 0u) {
                    *reinterpret_cast<float2 *>(dst_p) = make_float2(va, vb);
                } else {
                    dst_p[0] = va;
                    dst_p[1] = vb;
                }
            }
        }
    }
}

unsigned grid(size_t n) { return unsigned(std::min<size_t>(n, 65535)); }
dim3 grid2d_tiles(unsigned tpr_or_valid, unsigned total_tr) {
    return dim3(unsigned(std::min<unsigned>((tpr_or_valid + 3u) / 4u, 65535u)),
                unsigned(std::min<unsigned>(total_tr, 65535u)));
}
// 持久 2D 网格（约 8 CTA/SM），优先消去外层 tr 尾波。
dim3 grid2d_persistent(unsigned tpr_valid, unsigned total_tr, unsigned sm_count) {
    unsigned gx_full = std::max(1u, (tpr_valid + 3u) / 4u);
    unsigned tr_safe = std::max(1u, total_tr);
    unsigned target_ctas = std::max(1u, sm_count * 8u);
    unsigned gx = std::min(gx_full, std::max(1u, (target_ctas + tr_safe - 1u) / tr_safe));
    unsigned gy = (tr_safe <= target_ctas) ? tr_safe : std::min(tr_safe, std::max(1u, target_ctas / gx));
    return dim3(unsigned(std::min<unsigned>(gx, 65535u)),
                unsigned(std::min<unsigned>(gy, 65535u)));
}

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

constexpr unsigned row_owned_threads = 256u;

// 在 tensor 创建阶段一次性预计算 INT8 反量化行级 scale 与 inv（inv < 0 表示命中无溢出 INT8 网格）。
__global__ void __launch_bounds__(256) precompute_i8_row_params(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    float *out_scales, float *out_inv, bool fused, uint8_t i8_grid_mode,
    const uint8_t *tile_row_i8_grid_eligible) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<256>(lut_sm, w);
    __shared__ unsigned smem_ovf_mask;
    __shared__ unsigned smem_row_mx_bits[16];
    __shared__ float smem_row_rscale[16];
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.x; tr < total_tr; tr += gridDim.x) {
        __syncthreads();
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned n_coarse = rate.nc >> 1;
        float half_range = rate.fine_bits ? 0.5f * ((1u << rate.fine_bits) - 1u) : 0.0f;
        bool row_eligible = (i8_grid_mode == 1u) || (i8_grid_mode == 2u && tile_row_i8_grid_eligible[tr] != 0u);
        if (threadIdx.x == 0u) smem_ovf_mask = 0u;
        if (threadIdx.x < 16u) {
            smem_row_mx_bits[threadIdx.x] = 0u;
            unsigned row = tr * 16u + threadIdx.x;
            smem_row_rscale[threadIdx.x] = (row < rows) ? w.scales[row] : 0.0f;
        }
        __syncthreads();

        unsigned local_ovf = 0u;
        float local_mx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp(words, n_coarse, lane);
            FineWarpWords fw = rate.fine_bits ? load_fine_warp(words + n_coarse, rate.fine_bits, lane) : FineWarpWords{};
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp(w_lane, rate.nc, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if (rate.fine_bits) unpack_fine_pair_warp(fw, rate.fine_bits, r, i, ca, cb);
                unsigned row = tr * 16u + r;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if (rate.fine_bits) {
                        a = apply_fine_delta(a, rate.fine_delta, float(ca) - half_range, fused);
                        b = apply_fine_delta(b, rate.fine_delta, float(cb) - half_range, fused);
                    }
                    float rscale = smem_row_rscale[r];
                    unsigned col0 = tc * 16u + 2u * i;
                    if (row_eligible) {
                        int qa = __float2int_rn(mul_ieee(a, 64.0f));
                        int qb = __float2int_rn(mul_ieee(b, 64.0f));
                        if (col0 < cols && (qa < -127 || qa > 127)) local_ovf |= (1u << r);
                        if (col0 + 1u < cols && (qb < -127 || qb > 127)) local_ovf |= (1u << r);
                    }
                    if (col0 < cols) local_mx[k] = fmaxf(local_mx[k], fabsf(mul_ieee(a, rscale)));
                    if (col0 + 1u < cols) local_mx[k] = fmaxf(local_mx[k], fabsf(mul_ieee(b, rscale)));
                }
            }
        }
        if (row_eligible) {
            #pragma unroll
            for (int d = 16; d; d >>= 1) local_ovf |= __shfl_xor_sync(full, local_ovf, d);
            if (lane == 0u && local_ovf) atomicOr(&smem_ovf_mask, local_ovf);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float mx = local_mx[k];
            #pragma unroll
            for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            unsigned r = r0 + 4u * k;
            if (i == 0u && (tr * 16u + r) < rows) atomicMax(&smem_row_mx_bits[r], __float_as_uint(mx));
        }
        __syncthreads();

        if (threadIdx.x < 16u) {
            unsigned r = threadIdx.x;
            unsigned row = tr * 16u + r;
            if (row < rows) {
                bool use_grid = row_eligible && (((smem_ovf_mask >> r) & 1u) == 0u);
                if (use_grid) {
                    out_scales[row] = mul_ieee(smem_row_rscale[r], ftq_internal::FTQ_INT8_DYADIC_SCALE);
                    out_inv[row] = -1.0f;
                } else {
                    float mx = __uint_as_float(smem_row_mx_bits[r]);
                    float scale = __fdiv_rn(mx, 127.0f);
                    out_scales[row] = scale;
                    out_inv[row] = (scale > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
                }
            }
        }
    }
}

// 基于静态预计算参数（scales / inv）的单遍 2D 持久 SMEM-LUT INT8 反量化内核：
// inv < 0 走无溢出 1/64 网格路径，inv >= 0 走逐位一致 absmax 量化，彻底消除两遍读取与行属主波次瓶颈。
template<int NC_STATIC, int FB_STATIC>
__global__ void decode_i8_cached_t(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    int8_t *dst, ptrdiff_t dst_stride, float *dst_row_scales,
    const float *cached_scales, const float *cached_inv, bool fused) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<threads>(lut_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.y; tr < total_tr; tr += gridDim.y) {
        TileRowRate rate{};
        unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
        size_t row_off = 0u;
        unsigned tile_bytes = 0u;
        float fine_delta = 0.0f;
        if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
            row_off = size_t(tr) * w.tile_row_pitch_bytes;
            tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
            fine_delta = w.fixed.fine_delta;
        } else {
            rate = tile_row_rate(w, tr);
            nc_dyn = rate.nc;
            fb_dyn = rate.fine_bits;
            n_coarse = rate.nc >> 1;
            row_off = rate.byte_offset;
            tile_bytes = rate.tile_bytes;
            fine_delta = rate.fine_delta;
        }
        const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
        float half_range = fb ? 0.5f * ((1u << fb) - 1u) : 0.0f;
        float sc_k[4], inv_k[4], out_sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            unsigned row = tr * 16u + r0 + 4u * k;
            if (row < rows) {
                sc_k[k] = w.scales[row];
                inv_k[k] = cached_inv[row];
                out_sc_k[k] = cached_scales[row];
            } else {
                sc_k[k] = 0.0f;
                inv_k[k] = 0.0f;
                out_sc_k[k] = 0.0f;
            }
        }
        for (unsigned tc = blockIdx.x * 4u + warp_id; tc < tpr_valid; tc += gridDim.x * 4u) {
            if (tc == 0u && i == 0u) {
                #pragma unroll
                for (unsigned k = 0; k < 4u; ++k) {
                    unsigned row = tr * 16u + r0 + 4u * k;
                    if (row < rows) dst_row_scales[row] = out_sc_k[k];
                }
            }
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                int8_t ca8 = 0, cb8 = 0;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    float inv = inv_k[k];
                    float qa_f = (inv < 0.0f) ? mul_ieee(a, 64.0f) : mul_ieee(mul_ieee(a, sc_k[k]), inv);
                    float qb_f = (inv < 0.0f) ? mul_ieee(b, 64.0f) : mul_ieee(mul_ieee(b, sc_k[k]), inv);
                    ca8 = int8_t(max(-127, min(127, __float2int_rn(qa_f))));
                    cb8 = int8_t(max(-127, min(127, __float2int_rn(qb_f))));
                }
                write_i8x4_warp(dst + ptrdiff_t(row) * dst_stride, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
    }
}

// 零溢出风险 INT8 网格解码路径（grid_safe）：SMEM LUT + 模板特化 + 持久 2D 无除法网格 + STG.U32。
template<int NC_STATIC, int FB_STATIC>
__global__ void decode_i8_grid_codes_t(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    int8_t *dst, ptrdiff_t dst_stride, float *dst_row_scales,
    bool fused, const uint8_t *tile_row_i8_grid_eligible) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<threads>(lut_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.y; tr < total_tr; tr += gridDim.y) {
        if (tile_row_i8_grid_eligible && !tile_row_i8_grid_eligible[tr]) continue;
        TileRowRate rate{};
        unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
        size_t row_off = 0u;
        unsigned tile_bytes = 0u;
        float fine_delta = 0.0f;
        if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
            row_off = size_t(tr) * w.tile_row_pitch_bytes;
            tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
            fine_delta = w.fixed.fine_delta;
        } else {
            rate = tile_row_rate(w, tr);
            nc_dyn = rate.nc;
            fb_dyn = rate.fine_bits;
            n_coarse = rate.nc >> 1;
            row_off = rate.byte_offset;
            tile_bytes = rate.tile_bytes;
            fine_delta = rate.fine_delta;
        }
        const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
        float half_range = fb ? 0.5f * ((1u << fb) - 1u) : 0.0f;
        float out_sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            unsigned row = tr * 16u + r0 + 4u * k;
            out_sc_k[k] = (row < rows) ? mul_ieee(w.scales[row], ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
        }
        for (unsigned tc = blockIdx.x * 4u + warp_id; tc < tpr_valid; tc += gridDim.x * 4u) {
            if (tc == 0u && i == 0u) {
                #pragma unroll
                for (unsigned k = 0; k < 4u; ++k) {
                    unsigned row = tr * 16u + r0 + 4u * k;
                    if (row < rows) dst_row_scales[row] = out_sc_k[k];
                }
            }
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                int8_t ca8 = 0, cb8 = 0;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    ca8 = int8_t(max(-127, min(127, __float2int_rn(mul_ieee(a, 64.0f)))));
                    cb8 = int8_t(max(-127, min(127, __float2int_rn(mul_ieee(b, 64.0f)))));
                }
                write_i8x4_warp(dst + ptrdiff_t(row) * dst_stride, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
    }
}

// 借用设备指针（from_device_ptrs / from_device_blob）无预计算缓存时的动态行属主 INT8 网格解码内核。
template<int NC_STATIC, int FB_STATIC>
__global__ void __launch_bounds__(256) decode_i8_grid_row_owned_t(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    int8_t *dst, ptrdiff_t dst_stride, float *dst_row_scales, bool fused,
    const uint8_t *tile_row_i8_grid_eligible) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<256>(lut_sm, w);
    __shared__ unsigned smem_ovf_mask;
    __shared__ unsigned smem_row_mx_bits[16];
    __shared__ float smem_row_rscale[16];
    __shared__ float smem_row_inv[16];
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.x; tr < total_tr; tr += gridDim.x) {
        if (tile_row_i8_grid_eligible && !tile_row_i8_grid_eligible[tr]) continue;
        __syncthreads();
        TileRowRate rate{};
        unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
        size_t row_off = 0u;
        unsigned tile_bytes = 0u;
        float fine_delta = 0.0f;
        if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
            row_off = size_t(tr) * w.tile_row_pitch_bytes;
            tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
            fine_delta = w.fixed.fine_delta;
        } else {
            rate = tile_row_rate(w, tr);
            nc_dyn = rate.nc;
            fb_dyn = rate.fine_bits;
            n_coarse = rate.nc >> 1;
            row_off = rate.byte_offset;
            tile_bytes = rate.tile_bytes;
            fine_delta = rate.fine_delta;
        }
        const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
        float half_range = fb ? 0.5f * ((1u << fb) - 1u) : 0.0f;
        if (threadIdx.x == 0u) smem_ovf_mask = 0u;
        if (threadIdx.x < 16u) {
            smem_row_mx_bits[threadIdx.x] = 0u;
            unsigned row = tr * 16u + threadIdx.x;
            float rsc = (row < rows) ? w.scales[row] : 0.0f;
            smem_row_rscale[threadIdx.x] = rsc;
            if (row < rows) dst_row_scales[row] = mul_ieee(rsc, ftq_internal::FTQ_INT8_DYADIC_SCALE);
        }
        __syncthreads();
        float sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) sc_k[k] = smem_row_rscale[r0 + 4u * k];

        unsigned local_ovf = 0u;
        float local_mx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                int8_t ca8 = 0, cb8 = 0;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    int qa = __float2int_rn(mul_ieee(a, 64.0f));
                    int qb = __float2int_rn(mul_ieee(b, 64.0f));
                    unsigned col0 = tc * 16u + 2u * i;
                    if (col0 < cols) {
                        if (qa < -127 || qa > 127) local_ovf |= (1u << r);
                        local_mx[k] = fmaxf(local_mx[k], fabsf(mul_ieee(a, sc_k[k])));
                    }
                    if (col0 + 1u < cols) {
                        if (qb < -127 || qb > 127) local_ovf |= (1u << r);
                        local_mx[k] = fmaxf(local_mx[k], fabsf(mul_ieee(b, sc_k[k])));
                    }
                    ca8 = int8_t(max(-127, min(127, qa)));
                    cb8 = int8_t(max(-127, min(127, qb)));
                }
                write_i8x4_warp(dst + ptrdiff_t(row) * dst_stride, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) local_ovf |= __shfl_xor_sync(full, local_ovf, d);
        if (lane == 0u && local_ovf) atomicOr(&smem_ovf_mask, local_ovf);
        __syncthreads();

        unsigned ovf_mask = smem_ovf_mask;
        if (ovf_mask == 0u) continue;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float mx = local_mx[k];
            #pragma unroll
            for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            unsigned r = r0 + 4u * k;
            if (i == 0u && ((ovf_mask >> r) & 1u)) atomicMax(&smem_row_mx_bits[r], __float_as_uint(mx));
        }
        __syncthreads();

        if (threadIdx.x < 16u) {
            unsigned r = threadIdx.x;
            if ((ovf_mask >> r) & 1u) {
                unsigned row = tr * 16u + r;
                float mx = __uint_as_float(smem_row_mx_bits[r]);
                float scale = __fdiv_rn(mx, 127.0f);
                float inv = (scale > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
                smem_row_inv[r] = inv;
                if (row < rows) dst_row_scales[row] = scale;
            }
        }
        __syncthreads();
        float inv_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) inv_k[k] = smem_row_inv[r0 + 4u * k];

        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                bool active = ((ovf_mask >> r) & 1u) && (row < rows);
                int8_t ca8 = 0, cb8 = 0;
                if (active) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    int qa = __float2int_rn(mul_ieee(mul_ieee(a, sc_k[k]), inv_k[k]));
                    int qb = __float2int_rn(mul_ieee(mul_ieee(b, sc_k[k]), inv_k[k]));
                    ca8 = int8_t(max(-127, min(127, qa)));
                    cb8 = int8_t(max(-127, min(127, qb)));
                }
                write_i8x4_warp(dst + ptrdiff_t(row) * dst_stride, tc * 16u + 2u * i, cols, i, ca8, cb8, active);
            }
        }
    }
}

// 借用设备指针（from_device_ptrs / from_device_blob）无预计算缓存时的动态行属主 absmax 回退内核。
template<int NC_STATIC, int FB_STATIC>
__global__ void __launch_bounds__(256) decode_i8_absmax_row_owned_t(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    int8_t *dst, ptrdiff_t dst_stride, float *dst_row_scales, bool fused,
    const uint8_t *skip_tile_rows) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<256>(lut_sm, w);
    __shared__ unsigned smem_row_mx_bits[16];
    __shared__ float smem_row_rscale[16];
    __shared__ float smem_row_inv[16];
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.x; tr < total_tr; tr += gridDim.x) {
        if (skip_tile_rows && skip_tile_rows[tr]) continue;
        __syncthreads();
        TileRowRate rate{};
        unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
        size_t row_off = 0u;
        unsigned tile_bytes = 0u;
        float fine_delta = 0.0f;
        if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
            row_off = size_t(tr) * w.tile_row_pitch_bytes;
            tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
            fine_delta = w.fixed.fine_delta;
        } else {
            rate = tile_row_rate(w, tr);
            nc_dyn = rate.nc;
            fb_dyn = rate.fine_bits;
            n_coarse = rate.nc >> 1;
            row_off = rate.byte_offset;
            tile_bytes = rate.tile_bytes;
            fine_delta = rate.fine_delta;
        }
        const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
        float half_range = fb ? 0.5f * ((1u << fb) - 1u) : 0.0f;
        if (threadIdx.x < 16u) {
            smem_row_mx_bits[threadIdx.x] = 0u;
            unsigned row = tr * 16u + threadIdx.x;
            smem_row_rscale[threadIdx.x] = (row < rows) ? w.scales[row] : 0.0f;
        }
        __syncthreads();
        float sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) sc_k[k] = smem_row_rscale[r0 + 4u * k];

        float local_mx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    // 利用 rscale >= 0 时 IEEE RN 乘法的单调性，在寄存器先归约 |a|, |b|，循环外只乘一次 rscale。
                    unsigned col0 = tc * 16u + 2u * i;
                    if (col0 < cols) local_mx[k] = fmaxf(local_mx[k], fabsf(a));
                    if (col0 + 1u < cols) local_mx[k] = fmaxf(local_mx[k], fabsf(b));
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float mx = local_mx[k];
            #pragma unroll
            for (int d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            unsigned r = r0 + 4u * k;
            if (i == 0u && (tr * 16u + r) < rows) {
                float row_mx = fabsf(mul_ieee(mx, sc_k[k]));
                atomicMax(&smem_row_mx_bits[r], __float_as_uint(row_mx));
            }
        }
        __syncthreads();

        if (threadIdx.x < 16u) {
            unsigned r = threadIdx.x;
            unsigned row = tr * 16u + r;
            if (row < rows) {
                float mx = __uint_as_float(smem_row_mx_bits[r]);
                float scale = __fdiv_rn(mx, 127.0f);
                float inv = (scale > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
                smem_row_inv[r] = inv;
                dst_row_scales[row] = scale;
            }
        }
        __syncthreads();
        float inv_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) inv_k[k] = smem_row_inv[r0 + 4u * k];

        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                int8_t ca8 = 0, cb8 = 0;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    int qa = __float2int_rn(mul_ieee(mul_ieee(a, sc_k[k]), inv_k[k]));
                    int qb = __float2int_rn(mul_ieee(mul_ieee(b, sc_k[k]), inv_k[k]));
                    ca8 = int8_t(max(-127, min(127, qa)));
                    cb8 = int8_t(max(-127, min(127, qb)));
                }
                write_i8x4_warp(dst + ptrdiff_t(row) * dst_stride, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
    }
}

// 直接存储域解码至 FP16 [rows, cols]：SMEM LUT + 模板特化 + 持久 2D 无除法网格 + STG.E.64 向量写回。
template<int NC_STATIC, int FB_STATIC>
__global__ void decode_f16_stored_t(Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows,
                                    unsigned cols, uint16_t *dst, ptrdiff_t dst_stride_elems, bool fused) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<threads>(lut_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    for (unsigned tr = blockIdx.y; tr < total_tr; tr += gridDim.y) {
        TileRowRate rate{};
        unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
        size_t row_off = 0u;
        unsigned tile_bytes = 0u;
        float fine_delta = 0.0f;
        if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
            row_off = size_t(tr) * w.tile_row_pitch_bytes;
            tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
            fine_delta = w.fixed.fine_delta;
        } else {
            rate = tile_row_rate(w, tr);
            nc_dyn = rate.nc;
            fb_dyn = rate.fine_bits;
            n_coarse = rate.nc >> 1;
            row_off = rate.byte_offset;
            tile_bytes = rate.tile_bytes;
            fine_delta = rate.fine_delta;
        }
        const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
        float half_range = fb ? 0.5f * ((1u << fb) - 1u) : 0.0f;
        float sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            unsigned row = tr * 16u + r0 + 4u * k;
            sc_k[k] = (row < rows) ? w.scales[row] : 0.0f;
        }
        for (unsigned tc = blockIdx.x * 4u + warp_id; tc < tpr_valid; tc += gridDim.x * 4u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            #pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if constexpr (FB_STATIC != 0) {
                    if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
                }
                unsigned row = tr * 16u + r;
                float va = 0.0f, vb = 0.0f;
                if (row < rows) {
                    float2 v = emit_smem_f32(lut_sm, s, w.lut_shift, w.lut_mask);
                    float a = v.x, b = v.y;
                    if constexpr (FB_STATIC != 0) {
                        if (fb) {
                            a = apply_fine_delta(a, fine_delta, float(ca) - half_range, fused);
                            b = apply_fine_delta(b, fine_delta, float(cb) - half_range, fused);
                        }
                    }
                    va = mul_ieee(a, sc_k[k]);
                    vb = mul_ieee(b, sc_k[k]);
                }
                write_f16x4_warp(dst + ptrdiff_t(row) * dst_stride_elems, tc * 16u + 2u * i, cols, i, va, vb, row < rows);
            }
        }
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

// 融合零填充 + pre-sign + FWHT-128 + FP16 打包，消除旋转 GEMV 前向的三次 kernel 启动与中间 FP32 缓冲。
__global__ void fwht_f16_pad_copy_pre(const uint16_t *x, unsigned valid_cols, uint16_t *dst_f16,
                                      size_t blocks, size_t sign_blocks, const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t sb = b % sign_blocks;
        size_t base = b * 128u;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t idx = base + i;
            a[k] = (idx < valid_cols) ? read_value(x[idx]) : 0.0f;
            if (signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) a[k] = -a[k];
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
            unsigned i = lane + 32u * k;
            write_value(dst_f16 + base + i, a[k] * 0.08838834764831844f);
        }
    }
}

// 融合 post-sign + FWHT-128 + 逻辑行裁剪写回 FP16，消除旋转 GEMV 后向的两次 kernel 启动。
__global__ void fwht_f32_to_f16_post(const float *out_f32, uint16_t *y_f16, unsigned valid_rows,
                                     size_t blocks, size_t sign_blocks, const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t sb = b % sign_blocks;
        size_t base = b * 128u;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            a[k] = out_f32[base + i];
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
            unsigned i = lane + 32u * k;
            size_t idx = base + i;
            if (idx < valid_rows) {
                bool neg = signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u);
                write_value(y_f16 + idx, a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f));
            }
        }
    }
}

// 批量旋转 GEMM 的前向 / 后向辅助核：支持任意步长 ld_x / ld_y 并消除 padding/slice 额外启动。
__global__ void fwht_f16_pad_copy_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                            uint16_t *dst_f16, unsigned batch, size_t blocks_per_row,
                                            const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t col_base = sb * 128u;
        const uint16_t *x_row = x + ptrdiff_t(m) * ld_x;
        uint16_t *dst_blk = dst_f16 + b * 128u;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = (col < valid_cols) ? read_value(x_row[col]) : 0.0f;
            if (signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) a[k] = -a[k];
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
            unsigned i = lane + 32u * k;
            write_value(dst_blk + i, a[k] * 0.08838834764831844f);
        }
    }
}

__global__ void fwht_f32_to_f16_post_batch(const float *out_f32, uint16_t *y_f16, ptrdiff_t ld_y,
                                           unsigned valid_rows, unsigned batch, size_t blocks_per_row,
                                           const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t row_base = sb * 128u;
        const float *in_blk = out_f32 + b * 128u;
        uint16_t *y_row = y_f16 + ptrdiff_t(m) * ld_y;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            a[k] = in_blk[i];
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
            unsigned i = lane + 32u * k;
            size_t row = row_base + i;
            if (row < valid_rows) {
                bool neg = signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u);
                write_value(y_row + row, a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f));
            }
        }
    }
}

__global__ void convert_2d_f32_to_f16(const float *out_f32, unsigned pr, uint16_t *y_f16, ptrdiff_t ld_y,
                                        unsigned batch, unsigned valid_rows) {
    size_t total = size_t(batch) * valid_rows;
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t m = idx / valid_rows;
        size_t r = idx - m * valid_rows;
        write_value(y_f16 + ptrdiff_t(m) * ld_y + r, out_f32[m * size_t(pr) + r]);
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

struct ftq_cuda_ctx {
    int device;
    unsigned sm_count;
    cudaDeviceProp prop;
    cudaMemPool_t scratch_pool = nullptr;
};
struct ftq_cuda_tensor {
    int device;
    ftq_format fmt;
    unsigned pr, pc;
    size_t packed_payload_bytes, readable_payload_bytes, payload_storage_bytes;
    size_t tile_row_pitch_bytes, tile_row_width_bytes;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow;
    bool has_i8_cache;
    TileRowRate fixed{};
    Buffer<TileRowRate> rates;
    Buffer<uint8_t> tile_row_i8_grid_eligible;
    Buffer<uint8_t> payload, signs_in, signs_out;
    Buffer<float> scales;
    Buffer<float2> precise;
    Buffer<uint32_t> lut_h2;
    Buffer<uint16_t> lut_i8_u16;
    Buffer<float> i8_logical_scales, i8_logical_inv;
    Buffer<float> i8_padded_scales, i8_padded_inv;
    /* Effective device pointers (either owned Buffer::p or caller-borrowed device pointers). */
    const uint8_t *payload_ptr;
    const uint8_t *signs_in_ptr;
    const uint8_t *signs_out_ptr;
    const float   *scales_ptr;
    unsigned lut_shift, lut_mask;
    Weights view() const {
        return {payload_ptr, rates.p, fixed, precise.p, scales_ptr, lut_h2.p, lut_i8_u16.p, lut_shift, lut_mask, pc, tile_row_pitch_bytes};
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
                              Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream) {
    const dim3 g(pr / 16u, (batch + unsigned(BM) - 1u) / unsigned(BM));
    const bool full_aligned = !v.rates && nx == v.pc && (v.pc % 32u == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                              ((ld_x & 7) == 0);
    if (!full_aligned) {
        gemm_f16_fused<0, -1, false, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    } else if (v.fixed.nc == 32u) {
        #define GEMM_CASE_32(F) case F: gemm_f16_fused<32, F, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny); break
        switch (v.fixed.fine_bits) {
            GEMM_CASE_32(0); GEMM_CASE_32(1); GEMM_CASE_32(2); GEMM_CASE_32(3);
            GEMM_CASE_32(4); GEMM_CASE_32(5); GEMM_CASE_32(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef GEMM_CASE_32
    } else if (v.fixed.nc == 40u) {
        #define GEMM_CASE_40(F) case F: gemm_f16_fused<40, F, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny); break
        switch (v.fixed.fine_bits) {
            GEMM_CASE_40(0); GEMM_CASE_40(1); GEMM_CASE_40(2); GEMM_CASE_40(3);
            GEMM_CASE_40(4);
            default: gemm_f16_fused<0, -1, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny); break;
        }
        #undef GEMM_CASE_40
    } else if (v.fixed.nc == 44u && v.fixed.fine_bits == 0u) {
        gemm_f16_fused<44, 0, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    } else if (v.fixed.fine_bits == 0u) {
        gemm_f16_fused<0, 0, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    } else {
        gemm_f16_fused<0, -1, true, BM><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    }
    return status(cudaGetLastError());
}

template<int N_CHUNKS, class Y>
ftq_status launch_gemm_f16_mma(Weights v, unsigned pr, uint32_t batch,
                               const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                               Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    const dim3 g(pr / 16u, (batch + BM - 1u) / BM);
    const bool full_aligned = !v.rates && nx == v.pc &&
                              ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) &&
                              ((ld_x & 1) == 0);
    if (!full_aligned) {
        gemm_f16_mma<0, -1, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    } else if (v.fixed.nc == 32u) {
        #define MMA_CASE_32(F) case F: gemm_f16_mma<32, F, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny); break
        switch (v.fixed.fine_bits) {
            MMA_CASE_32(0); MMA_CASE_32(1); MMA_CASE_32(2); MMA_CASE_32(3);
            MMA_CASE_32(4); MMA_CASE_32(5); MMA_CASE_32(6);
            default: return FTQ_E_UNSUPPORTED;
        }
        #undef MMA_CASE_32
    } else if (v.fixed.nc == 40u) {
        #define MMA_CASE_40(F) case F: gemm_f16_mma<40, F, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny); break
        switch (v.fixed.fine_bits) {
            MMA_CASE_40(0); MMA_CASE_40(1); MMA_CASE_40(2); MMA_CASE_40(3);
            MMA_CASE_40(4); MMA_CASE_40(5);
            default: gemm_f16_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny); break;
        }
        #undef MMA_CASE_40
    } else if (v.fixed.nc == 44u && v.fixed.fine_bits == 0u) {
        gemm_f16_mma<44, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    } else if (v.fixed.fine_bits == 0u) {
        gemm_f16_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    } else {
        gemm_f16_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny);
    }
    return status(cudaGetLastError());
}

template<class Y>
ftq_status launch_gemm_f16(Weights v, unsigned pr, uint32_t batch,
                           const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                           Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream) {
    if constexpr (std::is_same<Y, uint16_t>::value) {
        if (batch <= 2u) return launch_gemm_f16_bm<2>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream);
    }
    if (batch <= 8u)  return launch_gemm_f16_mma<1>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream);
    if (batch <= 16u) return launch_gemm_f16_mma<2>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream);
    return launch_gemm_f16_mma<4>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream);
}

template<int N_CHUNKS, class Y>
ftq_status launch_gemm_w8a8_mma(Weights v, unsigned pr, uint32_t batch,
                                const int8_t *q_x, unsigned k_pad32, const float *x_scales,
                                Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    const dim3 g(pr / 16u, (batch + BM - 1u) / BM);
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

ftq_status resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                              const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                              uint32_t *out_entries) {
    if (!ftq_internal::is_lut_int8(lut_kind)) {
        if (out_entries) *out_entries = 0u;
        return FTQ_OK;
    }
    const uint32_t M = ftq_internal::lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u || M > FTQ_LUT_MAX_ENTRIES) return FTQ_E_UNSUPPORTED;
    const int8_t *p = static_cast<const int8_t *>(src);
    for (uint32_t m = 0u; m < M; ++m) {
        int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
        int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
        out[m] = uint16_t(uint8_t(qa)) | (uint16_t(uint8_t(qb)) << 8);
    }
    if (out_entries) *out_entries = M;
    return FTQ_OK;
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
    unsigned total_tr = w.pr / 16u, tpr = w.pc / 16u;
    decode_f32_stored<<<grid2d_tiles(tpr, total_tr), threads>>>(
        w.view(), total_tr, tpr, m.p, probe_cpu_decode_uses_fma());
    return status(cudaGetLastError());
}

ftq_status alloc_scratch_async(ftq_cuda_ctx *ctx, void **ptr, size_t bytes, cudaStream_t stream) {
    if (ctx && ctx->scratch_pool) {
        return status(cudaMallocFromPoolAsync(ptr, bytes, ctx->scratch_pool, stream));
    }
    return status(cudaMallocAsync(ptr, bytes, stream));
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
    ctx->sm_count = (ctx->prop.multiProcessorCount > 0) ? unsigned(ctx->prop.multiProcessorCount) : 1u;
    int mempool_supported = 0;
    if (cudaDeviceGetAttribute(&mempool_supported, cudaDevAttrMemoryPoolsSupported, device_id) == cudaSuccess &&
        mempool_supported) {
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device_id;
        if (cudaMemPoolCreate(&ctx->scratch_pool, &props) == cudaSuccess && ctx->scratch_pool) {
            uint64_t threshold = 256ULL << 20;
            (void)cudaMemPoolSetAttribute(ctx->scratch_pool, cudaMemPoolAttrReleaseThreshold, &threshold);
        } else {
            ctx->scratch_pool = nullptr;
            (void)cudaGetLastError();
        }
    }
    *out_ctx = ctx.release();
    return FTQ_OK;
}
void ftq_cuda_destroy(ftq_cuda_ctx *ctx) {
    if (ctx && ctx->scratch_pool) {
        DeviceGuard guard;
        if (guard.enter(ctx->device) == FTQ_OK) {
            (void)cudaMemPoolDestroy(ctx->scratch_pool);
        }
        ctx->scratch_pool = nullptr;
    }
    delete ctx;
}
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
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
    w->may_have_i8_grid_overflow = false;
    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        std::unique_ptr<TileRowRate[]> rows(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = t->row_meta[r];
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, rows[r]));
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, (uint8_t)rows[r].fine_bits, rows[r].fine_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[r] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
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
        auto cls = ftq_internal::classify_tile_row_i8_grid(
            t->fmt.lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta, max_lut_abs_i8);
        w->i8_grid_mode = (cls != ftq_internal::I8GridClass::off_grid) ? i8_grid_all_eligible : i8_grid_none_eligible;
        w->may_have_i8_grid_overflow = (cls == ftq_internal::I8GridClass::grid_may_overflow);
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
    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_entries = 0u;
    FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut, lut_i8, &i8_entries));
    if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(w->lut_i8_u16.upload(lut_i8, i8_entries));
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;
    if (t->fmt.flags & FTQ_F_ROT_IN_128) FTQ_RETURN_IF_ERROR(w->signs_in.upload(t->signs_in, w->pc / 8));
    if (t->fmt.flags & FTQ_F_ROT_OUT_128) FTQ_RETURN_IF_ERROR(w->signs_out.upload(t->signs_out, w->pr / 8));
    w->payload_ptr = w->payload.p;
    w->scales_ptr = w->scales.p;
    w->signs_in_ptr = w->signs_in.p;
    w->signs_out_ptr = w->signs_out.p;
    if (w->i8_grid_mode != i8_grid_all_eligible || w->may_have_i8_grid_overflow) {
        const unsigned total_tr = w->pr / 16u;
        const unsigned tpr_log = (w->fmt.cols + 15u) / 16u;
        const bool fused = probe_cpu_decode_uses_fma();
        const uint8_t *eligible_ptr = (w->i8_grid_mode == i8_grid_mixed) ? w->tile_row_i8_grid_eligible.p : nullptr;
        FTQ_RETURN_IF_ERROR(w->i8_logical_scales.alloc(w->fmt.rows));
        FTQ_RETURN_IF_ERROR(w->i8_logical_inv.alloc(w->fmt.rows));
        precompute_i8_row_params<<<grid(total_tr), row_owned_threads>>>(
            w->view(), total_tr, tpr_log, w->fmt.rows, w->fmt.cols,
            w->i8_logical_scales.p, w->i8_logical_inv.p, fused, w->i8_grid_mode, eligible_ptr);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (w->pr != w->fmt.rows || w->pc != w->fmt.cols) {
            FTQ_RETURN_IF_ERROR(w->i8_padded_scales.alloc(w->pr));
            FTQ_RETURN_IF_ERROR(w->i8_padded_inv.alloc(w->pr));
            precompute_i8_row_params<<<grid(total_tr), row_owned_threads>>>(
                w->view(), total_tr, w->pc / 16u, w->pr, w->pc,
                w->i8_padded_scales.p, w->i8_padded_inv.p, fused, w->i8_grid_mode, eligible_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        w->has_i8_cache = true;
    }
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

    std::unique_ptr<TileRowRate[]> h_var_rows;
    w->may_have_i8_grid_overflow = false;
    if (fmt->flags & FTQ_F_VAR_RATE) {
        if (sp->tile_row_pitch_bytes != 0u) return FTQ_E_INVALID_ARG;
        uint64_t need_rm = uint64_t(nr) * sizeof(ftq_row_meta);
        if (!sp->d_row_meta || sp->row_meta_bytes != need_rm) return FTQ_E_CORRUPT;
        std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
        h_var_rows.reset(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_rm || !h_var_rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), sp->d_row_meta, size_t(need_rm), cudaMemcpyDeviceToHost));
        uint64_t expect_off = 0;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = h_rm[r];
            if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                return FTQ_E_CORRUPT;
            if (m.byte_offset != expect_off) return FTQ_E_CORRUPT;
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var_rows[r]));
            host_tile_row_i8_grid_eligible[r] = ftq_internal::is_tile_row_i8_grid_eligible(
                fmt->lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta) ? 1u : 0u;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
            uint64_t row_b = uint64_t(w->pc / 16) * h_var_rows[r].tile_bytes;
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
        FTQ_RETURN_IF_ERROR(w->rates.upload(h_var_rows.get(), nr));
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
    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_entries = 0u;
    FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(fmt->lut_kind, fmt->lut_id, fmt->lut_version, h_lut_ptr, lut_i8, &i8_entries));
    if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(w->lut_i8_u16.upload(lut_i8, i8_entries));
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;
    if (w->i8_grid_mode != i8_grid_none_eligible) {
        const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
            fmt->lut_kind, fmt->lut_id, fmt->lut_version, h_lut_ptr);
        if (h_var_rows) {
            for (unsigned r = 0; r < nr; ++r) {
                if (ftq_internal::classify_tile_row_i8_grid(
                        fmt->lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta, max_lut_abs_i8) ==
                    ftq_internal::I8GridClass::grid_may_overflow) {
                    w->may_have_i8_grid_overflow = true;
                    break;
                }
            }
        } else {
            w->may_have_i8_grid_overflow = (ftq_internal::classify_tile_row_i8_grid(
                fmt->lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta, max_lut_abs_i8) ==
                ftq_internal::I8GridClass::grid_may_overflow);
        }
    }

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

    // 仅 signs_in（常见于 MLP down/o_proj 或仅输入旋转）且无重叠时，融合 2 次 launch 且无需中间 FP32 缓冲。
    if (w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        uint16_t *packed = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, reinterpret_cast<void **>(&packed), size_t(w->pc) * sizeof(uint16_t), stream));
        auto enqueue_in = [&]() -> ftq_status {
            size_t in_blocks = size_t(w->pc / 128u);
            fwht_f16_pad_copy_pre<<<grid((in_blocks + 3u) / 4u), threads, 0, stream>>>(
                x, w->fmt.cols, packed, in_blocks, in_blocks, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            return launch_gemv(w->view(), w->pr, packed, w->pc, y, w->fmt.rows, stream);
        };
        ftq_status result = enqueue_in();
        ftq_status cleanup = status(cudaFreeAsync(packed, stream));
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
            fwht_f16_pad_copy_pre<<<grid((in_blocks + 3u) / 4u), threads, 0, stream>>>(
                x, nx, packed, in_blocks, in_blocks, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            input = packed;
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, input, nx, out, w->pr, stream));
        if (w->signs_out_ptr) {
            size_t out_blocks = size_t(w->pr / 128u);
            fwht_f32_to_f16_post<<<grid((out_blocks + 3u) / 4u), threads, 0, stream>>>(
                out, y, w->fmt.rows, out_blocks, out_blocks, w->signs_out_ptr);
        } else {
            convert<<<grid((size_t(w->fmt.rows) + threads - 1) / threads), threads, 0, stream>>>
                (out, w->fmt.rows, y, w->fmt.rows);
        }
        return status(cudaGetLastError());
    };
    ftq_status result = enqueue();
    ftq_status cleanup = status(cudaFreeAsync(tmp_raw, stream));
    return result == FTQ_OK ? cleanup : result;
}

int ftq_cuda_tensor_is_w8a8_eligible(const ftq_cuda_tensor *w);

ftq_status ftq_cuda_gemm_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    uint32_t batch,
                                    const uint16_t *x, ptrdiff_t ld_x_elems,
                                    uint16_t *y, ptrdiff_t ld_y_elems,
                                    void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_E_INVALID_ARG;
    const ptrdiff_t ld_x = (ld_x_elems == 0) ? ptrdiff_t(w->fmt.cols) : ld_x_elems;
    const ptrdiff_t ld_y = (ld_y_elems == 0) ? ptrdiff_t(w->fmt.rows) : ld_y_elems;
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;
    if (batch == 1u) return ftq_cuda_gemv_f16_device(ctx, w, x, y, cuda_stream);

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
    const bool overlap = ftq_internal::ranges_overlap(x, uint64_t(span_x_elems) * sizeof(uint16_t),
                                                      y, uint64_t(span_y_elems) * sizeof(uint16_t));
    if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        return launch_gemm_f16(w->view(), w->pr, batch, x, ld_x, w->fmt.cols, y, ld_y, w->fmt.rows, stream);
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
            size_t total_blocks = size_t(batch) * in_bpr;
            fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                x, ld_x, w->fmt.cols, packed, batch, in_bpr, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            return launch_gemm_f16(w->view(), w->pr, batch, packed, ptrdiff_t(w->pc), w->pc,
                                   y, ld_y, w->fmt.rows, stream);
        };
        ftq_status result = enqueue_in();
        ftq_status cleanup = status(cudaFreeAsync(packed, stream));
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
        const uint16_t *input = x;
        ptrdiff_t in_ld = ld_x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            uint16_t *packed = reinterpret_cast<uint16_t *>(out + out_elems);
            size_t in_bpr = size_t(w->pc / 128u);
            size_t total_blocks = size_t(batch) * in_bpr;
            fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                x, ld_x, nx, packed, batch, in_bpr, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            input = packed;
            in_ld = ptrdiff_t(w->pc);
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, input, in_ld, nx,
                                            out, ptrdiff_t(w->pr), w->pr, stream));
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            size_t total_blocks = size_t(batch) * out_bpr;
            fwht_f32_to_f16_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                out, y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
        } else {
            size_t total_out = size_t(batch) * size_t(w->fmt.rows);
            convert_2d_f32_to_f16<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                out, w->pr, y, ld_y, batch, w->fmt.rows);
        }
        return status(cudaGetLastError());
    };
    ftq_status result = enqueue();
    ftq_status cleanup = status(cudaFreeAsync(tmp_raw, stream));
    return result == FTQ_OK ? cleanup : result;
}

int ftq_cuda_tensor_is_w8a8_eligible(const ftq_cuda_tensor *w) {
    return (w && w->i8_grid_mode == i8_grid_all_eligible && w->lut_i8_u16.p != nullptr) ? 1 : 0;
}

ftq_status ftq_cuda_gemm_w8a8_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                          uint32_t batch,
                                          const uint16_t *x, ptrdiff_t ld_x_elems,
                                          uint16_t *y, ptrdiff_t ld_y_elems,
                                          void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_E_INVALID_ARG;
    const ptrdiff_t ld_x = (ld_x_elems == 0) ? ptrdiff_t(w->fmt.cols) : ld_x_elems;
    const ptrdiff_t ld_y = (ld_y_elems == 0) ? ptrdiff_t(w->fmt.rows) : ld_y_elems;
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;
    if (batch == 1u || !ftq_cuda_tensor_is_w8a8_eligible(w)) {
        return ftq_cuda_gemm_f16_device(ctx, w, batch, x, ld_x_elems, y, ld_y_elems, cuda_stream);
    }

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
    const bool overlap = ftq_internal::ranges_overlap(x, uint64_t(span_x_elems) * sizeof(uint16_t),
                                                      y, uint64_t(span_y_elems) * sizeof(uint16_t));
    const unsigned k_pad32 = (w->pc + 31u) & ~31u;
    if (k_pad32 < w->pc) return FTQ_E_BAD_SHAPE;

    auto align256 = [](size_t n, size_t *out) -> bool {
        if (n > SIZE_MAX - 255u) return false;
        *out = (n + 255u) & ~size_t(255u);
        return true;
    };

    size_t qx_elems = 0, qx_aligned = 0;
    size_t xsc_bytes = 0, xsc_aligned = 0;
    size_t packed_elems = 0, packed_bytes = 0, packed_aligned = 0;
    size_t out_elems = 0, out_bytes = 0, out_aligned = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch), size_t(k_pad32), &qx_elems) ||
        !align256(qx_elems, &qx_aligned) ||
        !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xsc_bytes) ||
        !align256(xsc_bytes, &xsc_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    if (w->signs_in_ptr) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) ||
            !ftq_internal::safe_mul_size(packed_elems, sizeof(uint16_t), &packed_bytes) ||
            !align256(packed_bytes, &packed_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    }
    const bool need_f32_out = (w->signs_out_ptr != nullptr) || overlap;
    if (need_f32_out) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
            !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
            !align256(out_bytes, &out_aligned)) {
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
    uint16_t *packed = packed_aligned ? reinterpret_cast<uint16_t *>(cursor) : nullptr; cursor += packed_aligned;
    float *out = out_aligned ? reinterpret_cast<float *>(cursor) : nullptr;

    auto enqueue = [&]() -> ftq_status {
        const uint16_t *q_src = x;
        ptrdiff_t q_ld = ld_x;
        unsigned q_cols = w->fmt.cols;
        if (w->signs_in_ptr) {
            size_t in_bpr = size_t(w->pc / 128u);
            size_t total_blocks = size_t(batch) * in_bpr;
            fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                x, ld_x, w->fmt.cols, packed, batch, in_bpr, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            q_src = packed;
            q_ld = ptrdiff_t(w->pc);
            q_cols = w->pc;
        }
        quantize_f16_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
            q_src, q_ld, q_cols, k_pad32, batch, q_x, x_scales);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

        if (!need_f32_out) {
            return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                    y, ld_y, w->fmt.rows, stream);
        }
        FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                             out, ptrdiff_t(w->pr), w->pr, stream));
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            size_t total_blocks = size_t(batch) * out_bpr;
            fwht_f32_to_f16_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                out, y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
        } else {
            size_t total_out = size_t(batch) * size_t(w->fmt.rows);
            convert_2d_f32_to_f16<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                out, w->pr, y, ld_y, batch, w->fmt.rows);
        }
        return status(cudaGetLastError());
    };
    ftq_status result = enqueue();
    ftq_status cleanup = status(cudaFreeAsync(tmp_raw, stream));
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

// 统一 (NC, FB) 模板分派宏（覆盖主流 nc=32 全部 fine_bits 与 nc=40 全部 fine_bits，其余/变码率走通用路径）。
#define FTQ_DISPATCH_DECODE_KERNEL(KERNEL, GRID, BLOCK, STREAM, W_TENSOR, ...)                                 \
    do {                                                                                                       \
        if ((W_TENSOR)->rates.p) {                                                                             \
            KERNEL<0, -1><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__);                                      \
        } else if ((W_TENSOR)->fixed.nc == 32u) {                                                              \
            switch ((W_TENSOR)->fixed.fine_bits) {                                                             \
                case 0u: KERNEL<32, 0><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 1u: KERNEL<32, 1><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 2u: KERNEL<32, 2><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 3u: KERNEL<32, 3><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 4u: KERNEL<32, 4><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 5u: KERNEL<32, 5><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 6u: KERNEL<32, 6><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                default: return FTQ_E_UNSUPPORTED;                                                               \
            }                                                                                                  \
        } else if ((W_TENSOR)->fixed.nc == 40u) {                                                              \
            switch ((W_TENSOR)->fixed.fine_bits) {                                                             \
                case 0u: KERNEL<40, 0><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 1u: KERNEL<40, 1><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 2u: KERNEL<40, 2><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 3u: KERNEL<40, 3><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 4u: KERNEL<40, 4><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                case 5u: KERNEL<40, 5><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
                default: KERNEL<0, -1><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__); break;                  \
            }                                                                                                  \
        } else if ((W_TENSOR)->fixed.nc == 44u && (W_TENSOR)->fixed.fine_bits == 0u) {                         \
            KERNEL<44, 0><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__);                                      \
        } else {                                                                                               \
            KERNEL<0, -1><<<(GRID), (BLOCK), 0, (STREAM)>>>(__VA_ARGS__);                                      \
        }                                                                                                      \
    } while (0)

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

    const unsigned tpr_valid = (cols + 15u) / 16u;
    const unsigned total_tr = w->pr / 16u;
    const bool fused = probe_cpu_decode_uses_fma();
    const dim3 pgrid = grid2d_persistent(tpr_valid, total_tr, ctx->sm_count);

    if (w->has_i8_cache) {
        const bool use_pad_cache = padded && w->i8_padded_scales.p;
        const float *cs = use_pad_cache ? w->i8_padded_scales.p : w->i8_logical_scales.p;
        const float *ci = use_pad_cache ? w->i8_padded_inv.p : w->i8_logical_inv.p;
        FTQ_DISPATCH_DECODE_KERNEL(
            decode_i8_cached_t, pgrid, threads, stream, w,
            w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
            d_row_scales, cs, ci, fused);
        return status(cudaGetLastError());
    }

    const uint8_t *tile_row_i8_grid_eligible =
        (w->i8_grid_mode == i8_grid_mixed) ? w->tile_row_i8_grid_eligible.p : nullptr;
    if (w->i8_grid_mode == i8_grid_all_eligible || w->i8_grid_mode == i8_grid_mixed) {
        if (w->may_have_i8_grid_overflow) {
            FTQ_DISPATCH_DECODE_KERNEL(
                decode_i8_grid_row_owned_t, grid(total_tr), row_owned_threads, stream, w,
                w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
                d_row_scales, fused, tile_row_i8_grid_eligible);
        } else {
            FTQ_DISPATCH_DECODE_KERNEL(
                decode_i8_grid_codes_t, pgrid, threads, stream, w,
                w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
                d_row_scales, fused, tile_row_i8_grid_eligible);
        }
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (w->i8_grid_mode == i8_grid_all_eligible) return FTQ_OK;
    }
    FTQ_DISPATCH_DECODE_KERNEL(
        decode_i8_absmax_row_owned_t, grid(total_tr), row_owned_threads, stream, w,
        w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
        d_row_scales, fused, tile_row_i8_grid_eligible);
    return status(cudaGetLastError());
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
    const unsigned total_tr = w->pr / 16u;
    const unsigned tpr = w->pc / 16u;
    const bool fused = probe_cpu_decode_uses_fma();

    if (keep_rot || (!w->signs_in_ptr && !w->signs_out_ptr)) {
        const unsigned tpr_valid = (cols + 15u) / 16u;
        const dim3 pgrid = grid2d_persistent(tpr_valid, total_tr, ctx->sm_count);
        FTQ_DISPATCH_DECODE_KERNEL(
            decode_f16_stored_t, pgrid, threads, stream, w,
            w->view(), total_tr, tpr_valid, rows, cols, d_f16, stride_elems, fused);
        return status(cudaGetLastError());
    }
    float *tmp = nullptr;
    size_t count = 0, tmp_bytes = 0;
    if (!ftq_internal::safe_mul_size(size_t(w->pr), size_t(w->pc), &count) ||
        !ftq_internal::safe_mul_size(count, sizeof(float), &tmp_bytes))
        return FTQ_E_BAD_SHAPE;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, reinterpret_cast<void **>(&tmp), tmp_bytes, stream));
    auto enqueue = [&]() -> ftq_status {
        decode_f32_stored<<<grid2d_tiles(tpr, total_tr), threads, 0, stream>>>(
            w->view(), total_tr, tpr, tmp, fused);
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
