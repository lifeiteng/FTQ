// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_CUDA_INTERNAL_CUH
#define FTQ_CUDA_INTERNAL_CUH

#include "ftq/ftq_cuda.h"
#include "../core/ftq_internal.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>


#define FTQ_RETURN_IF_ERROR(expr) do { ftq_status result_ = (expr); if (result_ != FTQ_OK) return result_; } while (0)
#define FTQ_CUDA_RETURN_IF_ERROR(expr) FTQ_RETURN_IF_ERROR(status(expr))


#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility push(hidden)
#endif

namespace ftq_cuda_internal {

constexpr unsigned threads = 128;
constexpr unsigned full = 0xffffffffu;

inline ftq_status status(cudaError_t e) {
    if (e == cudaSuccess) return FTQ_OK;
    return e == cudaErrorMemoryAllocation ? FTQ_E_OUT_OF_MEMORY : FTQ_E_BACKEND;
}

// Every allocation has one owner, including partially constructed tensors.
template<class T> struct Buffer {
    T *p = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    Buffer(Buffer &&o) noexcept : p(o.p) { o.p = nullptr; }
    Buffer &operator=(Buffer &&o) noexcept {
        if (this != &o) {
            (void)release();
            p = o.p;
            o.p = nullptr;
        }
        return *this;
    }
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
static __device__ __forceinline__ TileRowRate tile_row_rate(Weights w, unsigned tr) {
    if (w.rates) return w.rates[tr];
    TileRowRate r = w.fixed;
    r.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
    return r;
}

// Each sub-plane contains the same word (or halfword) for all 16 rows.
struct Planes {
    uint32_t lo, hi, two, one;
};
static __device__ __forceinline__ Planes load_planes(const uint32_t *p, unsigned fb, unsigned r) {
    Planes v{};
    if (fb & 4) { v.lo = p[r]; v.hi = p[16 + r]; p += 32; }
    if (fb & 2) { v.two = p[r]; p += 16; }
    if (fb & 1) v.one = reinterpret_cast<const uint16_t *>(p)[r];
    return v;
}
static __device__ __forceinline__ unsigned fine_code(Planes v, unsigned fb, unsigned c) {
    unsigned code = fb & 4 ? ((c < 8 ? v.lo : v.hi) >> (4 * (c & 7))) & 15 : 0;
    if (fb & 2) code |= ((v.two >> (2 * c)) & 3) << (fb & 4);
    if (fb & 1) code |= ((v.one >> c) & 1) << (fb & 6);
    return code;
}

// 1-warp-per-tile 合并访存与解包辅助函数（要求同 warp 全 32 通道均到达 shuffle）。
static __device__ __forceinline__ uint32_t load_coarse_word_warp(const uint32_t *words, unsigned n_coarse, unsigned lane) {
    return (lane < n_coarse) ? words[lane] : 0u;
}
static __device__ __forceinline__ unsigned extract_state_warp(uint32_t w_lane, unsigned nc, unsigned n_coarse, unsigned j) {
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
static __device__ __forceinline__ FineWarpWords load_fine_warp(const uint32_t *p, unsigned fb, unsigned lane) {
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
static __device__ __forceinline__ void unpack_fine_pair_warp(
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
static __device__ __forceinline__ void write_i8x2(int8_t *p, int8_t a, int8_t b) {
    if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
        *reinterpret_cast<uint16_t *>(p) = uint16_t(uint8_t(a)) | (uint16_t(uint8_t(b)) << 8);
    } else {
        p[0] = a;
        p[1] = b;
    }
}
static __device__ __forceinline__ float2 emit(const float2 *lut, unsigned s, unsigned shift, unsigned mask) {
    uint32_t h = s * 0x61C88647u;
    float2 v = lut[(h >> shift) & mask];
    if (h & 0x8000u) v.x = -v.x;
    if (h & 0x80000000u) v.y = -v.y;
    return v;
}
static __device__ __forceinline__ __half2 as_half2(uint32_t v) {
    return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16)));
}
static __device__ __forceinline__ __half2 emit(const uint32_t *lut2_sm, unsigned s,
                                         unsigned lut_shift, unsigned lut_mask) {
    uint32_t h = s * 0x61C88647u;
    uint32_t v = lut2_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
    return as_half2(v);
}
static __device__ __forceinline__ float2 emit_smem_f32(const uint32_t *lut2_sm, unsigned s,
                                                 unsigned lut_shift, unsigned lut_mask) {
    return __half22float2(emit(lut2_sm, s, lut_shift, lut_mask));
}
template<int BlockThreads>
static __device__ __forceinline__ void load_lut_h2_smem(uint32_t *lut_sm, const Weights &w) {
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
static __device__ __forceinline__ uint32_t load_coarse_word_warp_t(const uint32_t *words, unsigned n_coarse, unsigned lane) {
    const unsigned n = (NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse;
    return (lane < n) ? words[lane] : 0u;
}
template<int NC_STATIC>
static __device__ __forceinline__ unsigned extract_state_warp_t(uint32_t w_lane, unsigned nc_dyn, unsigned n_coarse, unsigned j) {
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
static __device__ __forceinline__ FineWarpWords load_fine_warp_t(const uint32_t *p, unsigned fb_dyn, unsigned lane) {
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
static __device__ __forceinline__ void unpack_fine_pair_warp_t(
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
static __device__ __forceinline__ void write_i8x4_warp(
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
static __device__ __forceinline__ float read_value(float v) { return v; }
static __device__ __forceinline__ float read_value(uint16_t v) {
    return __half2float(__ushort_as_half(v));
}
static __device__ __forceinline__ void write_value(float *p, float v) { *p = v; }
static __device__ __forceinline__ void write_value(uint16_t *p, float v) {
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
static __device__ __forceinline__ uint32_t pack_pair(float a, float b) {
    return uint32_t(__half_as_ushort(__float2half_rn(a))) |
           (uint32_t(__half_as_ushort(__float2half_rn(b))) << 16);
}

template<bool FullTile>
static __device__ __forceinline__ void dot_tile(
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
static __device__ __forceinline__ void dot_tile(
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
static __device__ __forceinline__ void load_states_halfwarp(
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


// 一次解码并重建整条 16-col tile 权重 (FP32)，供多 token 小 batch 融合 GEMM 复用 LUT 与位解包开销。
static __device__ __forceinline__ void decode_weight_tile_f32(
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


static __device__ __forceinline__ void mma_m16n8k16_f16_f32(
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
    __trap();
#endif
}

template<int FB_STATIC>
static __device__ __forceinline__ uint32_t decode_mma_a_pair_h2(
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

static __device__ __forceinline__ uint32_t load_h2_guarded(const uint16_t *xm, unsigned col, unsigned nx) {
    const uint16_t *p = xm + col;
    if ((col + 1u < nx) && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    uint16_t a0 = (col < nx) ? p[0] : 0u;
    uint16_t a1 = (col + 1u < nx) ? p[1] : 0u;
    return uint32_t(a0) | (uint32_t(a1) << 16);
}

static __device__ __forceinline__ uint16_t pack_i8x2(int a, int b) {
    return uint16_t(uint8_t(int8_t(a))) | (uint16_t(uint8_t(int8_t(b))) << 8);
}

static __device__ __forceinline__ void mma_m16n8k32_s8_s32(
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
    __trap();
#endif
}

template<unsigned BLOCK_THREADS>
static __device__ __forceinline__ void load_lut_i8_signed_smem(uint16_t *lut_signed_sm, Weights w) {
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
static __device__ __forceinline__ uint16_t decode_mma_i8_pair_u16(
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

static __device__ __forceinline__ float mul_ieee(float a, float b) {
    float v;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}
static __device__ __forceinline__ float add_ieee(float a, float b) {
    float v;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(a), "f"(b));
    return v;
}
static __device__ __forceinline__ float apply_fine_delta(float coarse, float delta, float code, bool fused) {
    if (!fused) return add_ieee(coarse, mul_ieee(delta, code));
    float v;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(v) : "f"(delta), "f"(code), "f"(coarse));
    return v;
}

static __device__ __forceinline__ void write_f16x2(uint16_t *p, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        *reinterpret_cast<uint32_t *>(p) = pack_pair(a, b);
    } else {
        write_value(p, a);
        write_value(p + 1, b);
    }
}
// 合并 8 字节对齐 FP16 写入（lane ^ 1 交换相邻对后由偶数 i 发射 STG.E.64）。
static __device__ __forceinline__ void write_f16x4_warp(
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


inline unsigned grid(size_t n) { return unsigned(std::min<size_t>(n, 65535)); }
inline dim3 grid2d_tiles(unsigned tpr_or_valid, unsigned total_tr) {
    return dim3(unsigned(std::min<unsigned>((tpr_or_valid + 3u) / 4u, 65535u)),
                unsigned(std::min<unsigned>(total_tr, 65535u)));
}
// 持久 2D 网格（约 8 CTA/SM），优先消去外层 tr 尾波。
inline dim3 grid2d_persistent(unsigned tpr_valid, unsigned total_tr, unsigned sm_count) {
    unsigned gx_full = std::max(1u, (tpr_valid + 3u) / 4u);
    unsigned tr_safe = std::max(1u, total_tr);
    unsigned target_ctas = std::max(1u, sm_count * 8u);
    unsigned gx = std::min(gx_full, std::max(1u, (target_ctas + tr_safe - 1u) / tr_safe));
    unsigned gy = (tr_safe <= target_ctas) ? tr_safe : std::min(tr_safe, std::max(1u, target_ctas / gx));
    return dim3(unsigned(std::min<unsigned>(gx, 65535u)),
                unsigned(std::min<unsigned>(gy, 65535u)));
}

static __device__ __forceinline__ void butterfly(float &a, float &b) {
    float u = a;
    a = u + b;
    b = u - b;
}

constexpr unsigned row_owned_threads = 256u;

static __device__ __forceinline__ void fp16_row_scale_from_amax(
    float amax, float safe_limit, float &scale_out, float &inv_out) {
    if (!isfinite(amax) || amax <= safe_limit) {
        scale_out = 1.0f;
        inv_out = 1.0f;
        return;
    }
    int e = 0;
    (void)frexpf(amax / 4096.0f, &e);
    if (e < 1) e = 1;
    if (e > 126) e = 126;
    scale_out = ldexpf(1.0f, e);
    inv_out = ldexpf(1.0f, -e);
}

struct BuiltinLutCacheEntry {
    uint8_t lut_kind = 0u;
    uint16_t lut_id = 0u;
    uint16_t lut_version = 0u;
    unsigned lut_shift = 0u, lut_mask = 0u;
    uint32_t entries = 0u;
    uint32_t max_lut_abs_i8 = 0u;
    float max_lut_f32 = 0.0f;
    Buffer<float2> precise;
    Buffer<uint32_t> lut_h2;
    Buffer<uint16_t> lut_i8_u16;
};

enum I8GridMode : uint8_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible = 1u,
    i8_grid_mixed = 2u,
};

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

inline ftq_status make_tile_row_rate(uint16_t q, float delta, size_t offset, TileRowRate &r) {
    ftq_rate_spec spec;
    FTQ_RETURN_IF_ERROR(ftq_rate_info(q, &spec));
    r = {offset, spec.nc, spec.fine_bits, spec.tile_bytes, delta > 0 ? delta : spec.default_delta};
    return FTQ_OK;
}

static inline bool align256_size(size_t n, size_t *out) {
    if (n > SIZE_MAX - 255u) return false;
    *out = (n + 255u) & ~size_t(255u);
    return true;
}

} // namespace ftq_cuda_internal


struct ftq_cuda_ctx {
    int device;
    unsigned sm_count;
    bool mempool_supported = false;
    cudaDeviceProp prop;
    cudaMemPool_t scratch_pool = nullptr;
    std::mutex lut_cache_mtx;
    std::vector<std::unique_ptr<ftq_cuda_internal::BuiltinLutCacheEntry>> builtin_luts;
};
struct ftq_cuda_tensor {
    int device;
    int sm_major = 0;
    ftq_format fmt;
    unsigned pr, pc;
    size_t packed_payload_bytes, readable_payload_bytes, payload_storage_bytes;
    size_t tile_row_pitch_bytes, tile_row_width_bytes;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow = false;
    bool has_actual_i8_overflow = false;
    bool fp16_mma_safe = true;
    bool has_i8_cache = false;
    ftq_cuda_internal::TileRowRate fixed{};
    ftq_cuda_internal::Buffer<ftq_cuda_internal::TileRowRate> rates;
    ftq_cuda_internal::Buffer<uint8_t> tile_row_i8_grid_eligible;
    ftq_cuda_internal::Buffer<uint8_t> payload, signs_in, signs_out;
    ftq_cuda_internal::Buffer<float> scales;
    ftq_cuda_internal::Buffer<float2> precise;
    ftq_cuda_internal::Buffer<uint32_t> lut_h2;
    ftq_cuda_internal::Buffer<uint16_t> lut_i8_u16;
    ftq_cuda_internal::Buffer<float> i8_logical_scales, i8_logical_inv;
    ftq_cuda_internal::Buffer<float> i8_padded_scales, i8_padded_inv;
    /* Effective device pointers (either owned Buffer::p or caller-borrowed device pointers). */
    const uint8_t *payload_ptr;
    const uint8_t *signs_in_ptr;
    const uint8_t *signs_out_ptr;
    const float   *scales_ptr;
    unsigned lut_shift, lut_mask;
    ftq_cuda_internal::Weights view() const {
        return {payload_ptr, rates.p, fixed, precise.p, scales_ptr, lut_h2.p, lut_i8_u16.p, lut_shift, lut_mask, pc, tile_row_pitch_bytes};
    }
};

struct ftq_cuda_moe_table {
    const ftq_cuda_ctx *owner_ctx = nullptr;
    int device = 0;
    int sm_major = 0;
    uint32_t max_slots = 0u;
    unsigned rows = 0u, cols = 0u, pr_max = 0u, pc_max = 0u;
    bool has_rot_in = false;
    bool has_rot_out = false;
    bool all_fp16_mma_safe = false;
    bool any_fp16_mma_safe = false;
    bool all_w8a8_eligible = false;
    bool any_w8a8_eligible = false;

    ftq_cuda_internal::Buffer<ftq_cuda_internal::Weights> d_experts;
    ftq_cuda_internal::Buffer<unsigned> d_expert_pr;
    ftq_cuda_internal::Buffer<const uint8_t *> d_signs_in;
    ftq_cuda_internal::Buffer<const uint8_t *> d_signs_out;
    ftq_cuda_internal::Buffer<uint8_t> d_slot_valid;
    ftq_cuda_internal::Buffer<uint8_t> d_slot_w8a8_ok;
    ftq_cuda_internal::Buffer<uint8_t> d_slot_fp16_mma_ok;
    ftq_cuda_internal::Buffer<float> d_all_scales;

    std::vector<ftq_cuda_internal::Buffer<ftq_cuda_internal::TileRowRate>> var_rates_bufs;
    std::vector<ftq_cuda_internal::Buffer<float2>> custom_precise_bufs;
    std::vector<ftq_cuda_internal::Buffer<uint32_t>> custom_lut_h2_bufs;
    std::vector<ftq_cuda_internal::Buffer<uint16_t>> custom_lut_i8_bufs;
};

namespace ftq_cuda_internal {

inline ftq_status bind(::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w, DeviceGuard &guard) {
    if (!ctx || !w || ctx->device != w->device) return FTQ_E_INVALID_ARG;
    return guard.enter(ctx->device);
}

inline ftq_status bind_moe(::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, DeviceGuard &guard) {
    if (!ctx || !tbl || ctx != tbl->owner_ctx || ctx->device != tbl->device) return FTQ_E_INVALID_ARG;
    return guard.enter(ctx->device);
}

// Cross-TU internal helpers implemented in ftq_cuda_context.cu
ftq_status resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                              const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                              uint32_t *out_entries);
bool probe_cpu_decode_uses_fma();
ftq_status alloc_scratch_async(::ftq_cuda_ctx *ctx, void **ptr, size_t bytes, cudaStream_t stream);
ftq_status free_scratch_async(::ftq_cuda_ctx *ctx, void *ptr, cudaStream_t stream);
bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &precise, const TileRowRate *rates,
                         unsigned nr, const TileRowRate &fixed);
ftq_status probe_actual_i8_overflow(const ::ftq_cuda_tensor &w, bool *out_ovf);
ftq_status get_builtin_lut_entry(::ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id,
                                 uint16_t lut_version, const BuiltinLutCacheEntry **out_entry);

// Cross-TU internal kernel launchers implemented in ftq_cuda_fwht.cu
ftq_status transform_rows(float *p, size_t blocks, size_t pitch, size_t sign_blocks,
                          const uint8_t *signs, bool pre, cudaStream_t stream);
ftq_status transform_cols(float *p, size_t blocks, size_t pitch, size_t sign_blocks,
                          const uint8_t *signs, bool pre, cudaStream_t stream);
ftq_status launch_convert_f32_to_f16_1d(const float *x, unsigned valid, uint16_t *y,
                                        unsigned n, cudaStream_t stream);
ftq_status launch_quantize_f16_to_i8_rows(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                          unsigned k_pad32, uint32_t batch, int8_t *q_x,
                                          float *x_scales, cudaStream_t stream);
ftq_status launch_quantize_f32_to_i8_rows(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                          unsigned k_pad32, uint32_t batch, int8_t *q_x,
                                          float *x_scales, cudaStream_t stream);
ftq_status launch_f32_to_f16_2d(const float *src, unsigned pc, unsigned rows, unsigned cols,
                                uint16_t *dst, ptrdiff_t dst_stride_elems, cudaStream_t stream);
ftq_status launch_fwht_f16_pad_copy_pre(const uint16_t *x, unsigned valid_cols, uint16_t *dst_f16,
                                        size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                        cudaStream_t stream);
ftq_status launch_fwht_f32_to_f16_post(const float *out_f32, uint16_t *y_f16, unsigned valid_rows,
                                       size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                       cudaStream_t stream);
ftq_status launch_fwht_f16_pad_copy_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint16_t *dst_f16, unsigned batch, size_t blocks_per_row,
                                              const uint8_t *signs, cudaStream_t stream);
ftq_status launch_fwht_f16_to_f32_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                            float *dst_f32, unsigned batch, size_t blocks_per_row,
                                            const uint8_t *signs, cudaStream_t stream);
ftq_status launch_fwht_f32_to_f16_post_batch(const float *out_f32, uint16_t *y_f16, ptrdiff_t ld_y,
                                             unsigned valid_rows, unsigned batch, size_t blocks_per_row,
                                             const uint8_t *signs, cudaStream_t stream);
ftq_status launch_convert_2d_f32_to_f16(const float *out_f32, unsigned pr, uint16_t *y_f16,
                                          ptrdiff_t ld_y, unsigned batch, unsigned valid_rows,
                                          cudaStream_t stream);
ftq_status launch_compute_fp16_row_scales_f32(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint32_t batch, float safe_limit, float *scales,
                                              float *inv_scales, cudaStream_t stream);
ftq_status launch_convert_2d_f32_to_f16_in(const float *x_f32, ptrdiff_t ld_x, uint16_t *x_f16,
                                             unsigned batch, unsigned valid_cols, const float *inv_scales,
                                             cudaStream_t stream);
ftq_status launch_copy_2d_f32(const float *src_f32, ptrdiff_t ld_src, float *dst_f32, ptrdiff_t ld_dst,
                              unsigned batch, unsigned valid_elems, cudaStream_t stream);
ftq_status launch_fwht_f32_pre_batch_f32(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                         float *dst, unsigned batch, size_t blocks_per_row,
                                         const uint8_t *signs, const float *inv_scales,
                                         cudaStream_t stream);
ftq_status launch_fwht_f32_pre_batch_f16(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                         uint16_t *dst, unsigned batch, size_t blocks_per_row,
                                         const uint8_t *signs, const float *inv_scales,
                                         cudaStream_t stream);
ftq_status launch_fwht_f32_to_f32_post_batch(const float *out_f32, float *y_f32, ptrdiff_t ld_y,
                                             unsigned valid_rows, unsigned batch, size_t blocks_per_row,
                                             const uint8_t *signs, cudaStream_t stream);

// Cross-TU internal kernel launcher implemented in ftq_cuda_decode.cu
ftq_status launch_precompute_i8_row_params(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    float *out_scales, float *out_inv, bool fused, uint8_t i8_grid_mode,
    const uint8_t *tile_row_i8_grid_eligible);

} // namespace ftq_cuda_internal

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility pop
#endif

#endif /* FTQ_CUDA_INTERNAL_CUH */
