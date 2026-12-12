// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ v1.0 NVIDIA CUDA backend.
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
    __trap();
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
    __trap();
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

// 在线 per-token 对称 INT8 激活量化（k_pad32 须为 32 的倍数，尾部严格填零；传播行内 NaN 到 x_scales）。
template<class X>
__device__ __forceinline__ void quantize_rows_to_i8_impl(
    const X *x, ptrdiff_t ld_x, unsigned valid_cols, unsigned k_pad32,
    uint32_t batch, int8_t *q_x, float *x_scales) {
    unsigned m = blockIdx.x;
    if (m >= batch) return;
    unsigned tid = threadIdx.x;
    unsigned warp = tid >> 5, lane = tid & 31u;
    const X *x_row = x + ptrdiff_t(m) * ld_x;

    auto read_x = [](X v) -> float {
        if constexpr (std::is_same<X, uint16_t>::value) return read_value(v);
        else return v;
    };

    float local_mx = 0.0f;
    bool local_nan = false;
    for (size_t c = tid; c < size_t(valid_cols); c += gemv_threads) {
        float v = read_x(x_row[c]);
        if (isnan(v)) local_nan = true;
        else local_mx = fmaxf(local_mx, fabsf(v));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
    }
    int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_inv;
    __shared__ int sm_has_nan;
    if (lane == 0u) {
        sm_warp_mx[warp] = local_mx;
        sm_warp_nan[warp] = warp_nan;
    }
    __syncthreads();

    if (tid < 32u) {
        float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
        int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            any_nan |= __shfl_xor_sync(full, any_nan, d);
        }
        if (tid == 0u) {
            sm_has_nan = any_nan;
            if (any_nan) {
                x_scales[m] = __uint_as_float(0x7fc00000u);
                sm_inv = 0.0f;
            } else {
                float scale = __fdiv_rn(mx, 127.0f);
                x_scales[m] = scale;
                sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
            }
        }
    }
    __syncthreads();

    const float inv = sm_has_nan ? 0.0f : sm_inv;
    int8_t *q_row = q_x + size_t(m) * k_pad32;
    for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
        uint32_t packed = 0u;
        if (!sm_has_nan) {
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                size_t col = c4 + k;
                int q = 0;
                if (col < size_t(valid_cols)) {
                    q = __float2int_rn(read_x(x_row[col]) * inv);
                    q = max(-127, min(127, q));
                }
                packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
            }
        }
        *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
    }
}

__global__ void quantize_f16_to_i8_rows(
    const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols, unsigned k_pad32,
    uint32_t batch, int8_t *q_x, float *x_scales) {
    quantize_rows_to_i8_impl<uint16_t>(x, ld_x, valid_cols, k_pad32, batch, q_x, x_scales);
}

__global__ void quantize_f32_to_i8_rows(
    const float *x, ptrdiff_t ld_x, unsigned valid_cols, unsigned k_pad32,
    uint32_t batch, int8_t *q_x, float *x_scales) {
    quantize_rows_to_i8_impl<float>(x, ld_x, valid_cols, k_pad32, batch, q_x, x_scales);
}

// 在张量构造期扫描有效域是否实际存在 q_c + fine_i8 超出 [-127, 127] 的码元（绝不误伤正常编码产出）。
__global__ void __launch_bounds__(256) check_i8_actual_overflow_kernel(
    Weights w, unsigned total_tr, unsigned rows, unsigned cols, int *d_ovf) {
    __shared__ uint16_t lut_signed_sm[FTQ_LUT_MAX_ENTRIES * 4u];
    load_lut_i8_signed_smem<256>(lut_signed_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    unsigned tpr_valid = (cols + 15u) / 16u;
    for (unsigned tr = blockIdx.x; tr < total_tr; tr += gridDim.x) {
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned n_coarse = rate.nc >> 1;
        int half_step = rate.fine_bits ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
        int lf_m1 = rate.fine_bits ? int((1u << rate.fine_bits) - 1u) : 0;
        bool local_ovf = false;
        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp(words, n_coarse, lane);
            FineWarpWords fw = rate.fine_bits ? load_fine_warp(words + n_coarse, rate.fine_bits, lane) : FineWarpWords{};
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned row = tr * 16u + r;
                unsigned s = extract_state_warp(w_lane, rate.nc, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if (rate.fine_bits) unpack_fine_pair_warp(fw, rate.fine_bits, r, i, ca, cb);
                if (row < rows) {
                    uint32_t h = s * 0x61C88647u;
                    unsigned idx = (h >> w.lut_shift) & w.lut_mask;
                    unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
                    uint16_t p = lut_signed_sm[(idx << 2) | sg];
                    int a = int(int8_t(p & 0xFFu));
                    int b = int(int8_t(p >> 8));
                    if (rate.fine_bits) {
                        a += (2 * int(ca) - lf_m1) * half_step;
                        b += (2 * int(cb) - lf_m1) * half_step;
                    }
                    unsigned col0 = tc * 16u + 2u * i;
                    if (col0 < cols && (a < -127 || a > 127)) local_ovf = true;
                    if (col0 + 1u < cols && (b < -127 || b > 127)) local_ovf = true;
                }
            }
        }
        if (__any_sync(full, local_ovf) && lane == 0u) {
            atomicOr(d_ovf, 1);
        }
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

__global__ void fwht_f16_to_f32_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                          float *dst_f32, unsigned batch, size_t blocks_per_row,
                                          const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t col_base = sb * 128u;
        const uint16_t *x_row = x + ptrdiff_t(m) * ld_x;
        float *dst_blk = dst_f32 + b * 128u;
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
            dst_blk[i] = a[k] * 0.08838834764831844f;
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

__device__ __forceinline__ void fp16_row_scale_from_amax(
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

__global__ void __launch_bounds__(256) compute_fp16_row_scales_f32_kernel(
    const float *x, ptrdiff_t ld_x, unsigned valid_cols, uint32_t batch,
    float safe_limit, float *scales, float *inv_scales) {
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const float *x_row = x + ptrdiff_t(m) * ld_x;
        float local_mx = 0.0f;
        bool local_nf = false;
        for (size_t c = tid; c < size_t(valid_cols); c += gemv_threads) {
            float v = x_row[c];
            if (!isfinite(v)) local_nf = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        }
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(mx, safe_limit, sc, inv);
                scales[m] = sc;
                inv_scales[m] = inv;
            }
        }
        __syncthreads();
    }
}

__global__ void convert_2d_f32_to_f16_in(const float *x_f32, ptrdiff_t ld_x, uint16_t *x_f16,
                                           unsigned batch, unsigned valid_cols, const float *inv_scales) {
    size_t total = size_t(batch) * valid_cols;
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t m = idx / valid_cols;
        size_t c = idx - m * valid_cols;
        float v = x_f32[ptrdiff_t(m) * ld_x + c];
        if (inv_scales) v *= inv_scales[m];
        write_value(x_f16 + m * size_t(valid_cols) + c, v);
    }
}

__global__ void copy_2d_f32(const float *src_f32, ptrdiff_t ld_src, float *dst_f32, ptrdiff_t ld_dst,
                            unsigned batch, unsigned valid_elems) {
    size_t total = size_t(batch) * valid_elems;
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t m = idx / valid_elems;
        size_t i = idx - m * valid_elems;
        dst_f32[ptrdiff_t(m) * ld_dst + i] = src_f32[ptrdiff_t(m) * ld_src + i];
    }
}

template<class Y>
__global__ void fwht_f32_pre_batch_t(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                     Y *dst, unsigned batch, size_t blocks_per_row,
                                     const uint8_t *signs, const float *inv_scales) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t col_base = sb * 128u;
        const float *x_row = x + ptrdiff_t(m) * ld_x;
        Y *dst_blk = dst + b * 128u;
        const float inv_sc = inv_scales ? inv_scales[m] : 1.0f;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = ((col < valid_cols) ? x_row[col] : 0.0f) * inv_sc;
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

__global__ void fwht_f32_to_f32_post_batch(const float *out_f32, float *y_f32, ptrdiff_t ld_y,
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
        float *y_row = y_f32 + ptrdiff_t(m) * ld_y;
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
                y_row[row] = a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
            }
        }
    }
}
} // namespace

namespace {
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
    bool mempool_supported = false;
    cudaDeviceProp prop;
    cudaMemPool_t scratch_pool = nullptr;
    std::mutex lut_cache_mtx;
    std::vector<std::unique_ptr<BuiltinLutCacheEntry>> builtin_luts;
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
    if (ctx && ctx->mempool_supported) {
        return status(cudaMallocAsync(ptr, bytes, stream));
    }
    return status(cudaMalloc(ptr, bytes));
}

ftq_status free_scratch_async(ftq_cuda_ctx *ctx, void *ptr, cudaStream_t stream) {
    if (!ptr) return FTQ_OK;
    if (ctx && (ctx->scratch_pool || ctx->mempool_supported)) {
        return status(cudaFreeAsync(ptr, stream));
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    cudaError_t free_err = cudaFree(ptr);
    return status(sync_err != cudaSuccess ? sync_err : free_err);
}

bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &precise, const TileRowRate *rates, unsigned nr,
                         const TileRowRate &fixed) {
    float max_lut = 0.0f;
    for (unsigned i = 0; i < precise.entries; ++i) {
        if (!std::isfinite(precise.a[i]) || !std::isfinite(precise.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(precise.a[i]), std::fabs(precise.b[i])));
    }
    auto row_safe = [&](const TileRowRate &r) -> bool {
        if (r.fine_bits == 0u || r.fine_delta == 0.0f) return max_lut <= 65504.0f;
        if (!std::isfinite(r.fine_delta) || r.fine_delta < 6.103515625e-5f) return false;
        float half_range = 0.5f * float((1u << r.fine_bits) - 1u);
        float max_w = max_lut + half_range * r.fine_delta;
        return std::isfinite(max_w) && max_w <= 65504.0f;
    };
    if (rates) {
        for (unsigned r = 0; r < nr; ++r) {
            if (!row_safe(rates[r])) return false;
        }
        return true;
    }
    return row_safe(fixed);
}

ftq_status probe_actual_i8_overflow(const ftq_cuda_tensor &w, bool *out_ovf) {
    *out_ovf = false;
    if (w.i8_grid_mode != i8_grid_all_eligible || !w.lut_i8_u16.p || !w.may_have_i8_grid_overflow) {
        return FTQ_OK;
    }
    Buffer<int> d_ovf;
    FTQ_RETURN_IF_ERROR(d_ovf.alloc(1));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_ovf.p, 0, sizeof(int)));
    const unsigned ovf_rows = w.signs_out_ptr ? w.pr : w.fmt.rows;
    const unsigned ovf_cols = w.signs_in_ptr ? w.pc : w.fmt.cols;
    const unsigned total_tr = (ovf_rows + 15u) / 16u;
    const unsigned blocks = std::max(1u, std::min(total_tr, 1024u));
    check_i8_actual_overflow_kernel<<<blocks, 256>>>(w.view(), total_tr, ovf_rows, ovf_cols, d_ovf.p);
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    int h_ovf = 0;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(&h_ovf, d_ovf.p, sizeof(int), cudaMemcpyDeviceToHost));
    *out_ovf = (h_ovf != 0);
    return FTQ_OK;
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
        ctx->mempool_supported = true;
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
    if (!ctx) return;
    DeviceGuard guard;
    (void)guard.enter(ctx->device);
    if (ctx->scratch_pool) {
        (void)cudaMemPoolDestroy(ctx->scratch_pool);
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
    w->sm_major = ctx->prop.major;
    w->pr = ftq_internal::padded_rows_for(t->fmt);
    w->pc = ftq_internal::padded_cols_for(t->fmt);
    if (!w->pr || !w->pc) return FTQ_E_BAD_SHAPE;
    unsigned nr = w->pr / 16;
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
    w->may_have_i8_grid_overflow = false;
    std::unique_ptr<TileRowRate[]> h_var_rows;
    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        h_var_rows.reset(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_var_rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = t->row_meta[r];
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var_rows[r]));
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[r] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr) ? i8_grid_all_eligible
                        : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        if (w->i8_grid_mode == i8_grid_mixed) {
            FTQ_RETURN_IF_ERROR(w->tile_row_i8_grid_eligible.upload(host_tile_row_i8_grid_eligible.get(), nr));
        }
        w->packed_payload_bytes = h_var_rows[nr - 1].byte_offset + size_t(w->pc / 16) * h_var_rows[nr - 1].tile_bytes;
        FTQ_RETURN_IF_ERROR(w->rates.upload(h_var_rows.get(), nr));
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
    w->fp16_mma_safe = check_fp16_mma_safe(precise, h_var_rows.get(), nr, w->fixed);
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
    FTQ_RETURN_IF_ERROR(probe_actual_i8_overflow(*w, &w->has_actual_i8_overflow));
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
    w->sm_major = ctx->prop.major;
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
    w->fp16_mma_safe = check_fp16_mma_safe(precise, h_var_rows.get(), nr, w->fixed);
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
    FTQ_RETURN_IF_ERROR(probe_actual_i8_overflow(*w, &w->has_actual_i8_overflow));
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
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

static inline bool align256_size(size_t n, size_t *out) {
    if (n > SIZE_MAX - 255u) return false;
    *out = (n + 255u) & ~size_t(255u);
    return true;
}

int ftq_cuda_tensor_is_w8a8_eligible(const ftq_cuda_tensor *w);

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
                size_t total_blocks = size_t(batch) * in_bpr;
                fwht_f16_to_f32_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
                quantize_f32_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
                    packed_f32, ptrdiff_t(w->pc), w->pc, k_pad32, batch, q_x, x_scales);
            } else {
                quantize_f16_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
                    d_x, ld_x, w->fmt.cols, k_pad32, batch, q_x, x_scales);
            }
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

            if (!need_f32_out) {
                return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                        d_y, ld_y, w->fmt.rows, stream);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                                 out, ptrdiff_t(w->pr), w->pr, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                size_t total_blocks = size_t(batch) * out_bpr;
                fwht_f32_to_f16_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
            } else {
                size_t total_out = size_t(batch) * size_t(w->fmt.rows);
                convert_2d_f32_to_f16<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                    out, w->pr, d_y, ld_y, batch, w->fmt.rows);
            }
            return status(cudaGetLastError());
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
            size_t total_blocks = size_t(batch) * in_bpr;
            fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                d_x, ld_x, w->fmt.cols, packed, batch, in_bpr, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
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
            size_t total_blocks = size_t(batch) * in_bpr;
            fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                d_x, ld_x, nx, packed, batch, in_bpr, w->signs_in_ptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            input = packed;
            in_ld = ptrdiff_t(w->pc);
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, input, in_ld, nx,
                                            out, ptrdiff_t(w->pr), w->pr, allow_mma, stream));
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            size_t total_blocks = size_t(batch) * out_bpr;
            fwht_f32_to_f16_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
        } else {
            size_t total_out = size_t(batch) * size_t(w->fmt.rows);
            convert_2d_f32_to_f16<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                out, w->pr, d_y, ld_y, batch, w->fmt.rows);
        }
        return status(cudaGetLastError());
    };
    ftq_status result = enqueue();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

int ftq_cuda_tensor_is_w8a8_eligible(const ftq_cuda_tensor *w) {
    return (w && w->sm_major >= 8 && w->i8_grid_mode == i8_grid_all_eligible &&
            w->lut_i8_u16.p != nullptr && !w->has_actual_i8_overflow) ? 1 : 0;
}

static ftq_status ensure_builtin_lut_cache(ftq_cuda_ctx *ctx) {
    if (!ctx) return FTQ_E_INVALID_ARG;
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    if (ctx->builtin_luts.empty()) {
        static constexpr uint8_t kKinds[4] = {
            FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512
        };
        std::vector<std::unique_ptr<BuiltinLutCacheEntry>> created;
        created.reserve(4);
        for (uint32_t k = 0; k < 4u; ++k) {
            uint8_t lk = kKinds[k];
            const void *raw = ftq_builtin_lut_resolve(lk, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1);
            if (!raw) return FTQ_E_UNSUPPORTED;
            std::unique_ptr<BuiltinLutCacheEntry> e(new(std::nothrow) BuiltinLutCacheEntry{});
            if (!e) return FTQ_E_OUT_OF_MEMORY;
            e->lut_kind = lk;
            e->lut_id = FTQ_LUT_ID_GAUSS_FIB;
            e->lut_version = FTQ_LUT_VER_V1;
            ftq_internal::PairLutF32 pr{};
            ftq_internal::resolve_lut_f32_from_raw(lk, raw, pr);
            e->entries = pr.entries;
            e->lut_shift = pr.shift;
            e->lut_mask = pr.mask;
            e->max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(lk, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1, raw);
            float mx = 0.0f;
            float2 pairs[FTQ_LUT_MAX_ENTRIES];
            for (uint32_t i = 0; i < pr.entries; ++i) {
                pairs[i] = {pr.a[i], pr.b[i]};
                mx = std::max(mx, std::max(std::fabs(pr.a[i]), std::fabs(pr.b[i])));
            }
            e->max_lut_f32 = mx;
            FTQ_RETURN_IF_ERROR(e->precise.upload(pairs, pr.entries));
            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], h2_entries = 0u;
            ftq_internal::resolve_lut_half2_u32(lk, raw, lut_h2, &h2_entries);
            FTQ_RETURN_IF_ERROR(e->lut_h2.upload(lut_h2, h2_entries));
            uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
            uint32_t i8_entries = 0u;
            FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(lk, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1, raw, lut_i8, &i8_entries));
            if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(e->lut_i8_u16.upload(lut_i8, i8_entries));
            created.push_back(std::move(e));
        }
        ctx->builtin_luts = std::move(created);
    }
    return FTQ_OK;
}

static ftq_status get_builtin_lut_entry(ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version,
                                        const BuiltinLutCacheEntry **out_entry) {
    *out_entry = nullptr;
    if (lut_id != FTQ_LUT_ID_GAUSS_FIB || lut_version != FTQ_LUT_VER_V1 || lut_kind > 3u) return FTQ_OK;
    FTQ_RETURN_IF_ERROR(ensure_builtin_lut_cache(ctx));
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    *out_entry = ctx->builtin_luts[lut_kind].get();
    return FTQ_OK;
}

namespace {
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
} // namespace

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
                fwht_f32_pre_batch_t<float><<<grid((in_bpr + 3u) / 4u), threads, 0, stream>>>(
                    d_x, ld_x, w->fmt.cols, packed, 1u, in_bpr, w->signs_in_ptr, nullptr);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
                in_p = packed;
                nx = w->pc;
            }
            FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, in_p, nx,
                                            need_out ? out : d_y,
                                            need_out ? w->pr : w->fmt.rows, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                fwht_f32_to_f32_post_batch<<<grid((out_bpr + 3u) / 4u), threads, 0, stream>>>(
                    out, d_y, ld_y, w->fmt.rows, 1u, out_bpr, w->signs_out_ptr);
            } else if (overlap) {
                copy_2d_f32<<<grid((size_t(w->fmt.rows) + threads - 1u) / threads), threads, 0, stream>>>(
                    out, ptrdiff_t(w->pr), d_y, ld_y, 1u, w->fmt.rows);
            }
            return status(cudaGetLastError());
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
                size_t total_blocks = size_t(batch) * in_bpr;
                fwht_f32_pre_batch_t<float><<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, nullptr);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
                quantize_f32_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
                    packed_f32, ptrdiff_t(w->pc), w->pc, k_pad32, batch, q_x, x_scales);
            } else {
                quantize_f32_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
                    d_x, ld_x, w->fmt.cols, k_pad32, batch, q_x, x_scales);
            }
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

            if (!need_f32_out) {
                return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                        d_y, ld_y, w->fmt.rows, stream);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                                 out, ptrdiff_t(w->pr), w->pr, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                size_t total_blocks = size_t(batch) * out_bpr;
                fwht_f32_to_f32_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
            } else {
                size_t total_out = size_t(batch) * size_t(w->fmt.rows);
                copy_2d_f32<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                    out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows);
            }
            return status(cudaGetLastError());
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
            compute_fp16_row_scales_f32_kernel<<<grid(batch), gemv_threads, 0, stream>>>(
                d_x, ld_x, w->fmt.cols, batch, safe_limit, f16_scales, f16_inv_scales);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                size_t total_blocks = size_t(batch) * in_bpr;
                fwht_f32_pre_batch_t<uint16_t><<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    d_x, ld_x, w->fmt.cols, x16, batch, in_bpr, w->signs_in_ptr, f16_inv_scales);
            } else {
                convert_2d_f32_to_f16_in<<<grid((x16_elems + threads - 1u) / threads), threads, 0, stream>>>(
                    d_x, ld_x, x16, batch, in_cols, f16_inv_scales);
            }
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

            if (!need_f32_out) {
                return launch_gemm_f16(w->view(), w->pr, batch, x16, ptrdiff_t(in_cols), in_cols,
                                       d_y, ld_y, w->fmt.rows, true, stream, f16_scales);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, x16, ptrdiff_t(in_cols), in_cols,
                                                out, ptrdiff_t(w->pr), w->pr, true, stream, f16_scales));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                size_t total_blocks = size_t(batch) * out_bpr;
                fwht_f32_to_f32_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
            } else {
                size_t total_out = size_t(batch) * size_t(w->fmt.rows);
                copy_2d_f32<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                    out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows);
            }
            return status(cudaGetLastError());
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
            size_t total_blocks = size_t(batch) * in_bpr;
            fwht_f32_pre_batch_t<float><<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, nullptr);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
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
            size_t total_blocks = size_t(batch) * out_bpr;
            fwht_f32_to_f32_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr);
        } else if (overlap) {
            size_t total_out = size_t(batch) * size_t(w->fmt.rows);
            copy_2d_f32<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows);
        }
        return status(cudaGetLastError());
    };
    ftq_status result = enqueue_simt();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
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
    ftq_status cl = free_scratch_async(ctx, tmp, stream);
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

/* ========================================================================= */
/* Native Zero-Host-Sync Mixture-of-Experts (MoE) Backend                    */
/* ========================================================================= */

namespace {

struct MoeTileDesc {
    uint32_t slot;
    uint32_t pair_begin;
    uint32_t count;
    uint32_t pad;
};

__device__ __forceinline__ int32_t resolve_moe_slot(
    int32_t raw_id, const int32_t *d_expert_to_slot, uint32_t n_logical_experts,
    uint32_t max_slots, const uint8_t *d_slot_valid) {
    if (raw_id < 0) return -1;
    int32_t s = raw_id;
    if (d_expert_to_slot) {
        if (uint32_t(raw_id) >= n_logical_experts) return -1;
        s = d_expert_to_slot[raw_id];
        if (s < 0) return -1;
    }
    if (uint32_t(s) >= max_slots || !d_slot_valid[s]) return -1;
    return s;
}

__global__ void convert_moe_fp16_scales_kernel(
    uint32_t count, const uint16_t * const *d_src_ptrs, const unsigned *d_src_pr,
    const size_t *d_dst_offs, float *d_all_scales, int *d_corrupt) {
    uint32_t idx = blockIdx.x;
    if (idx >= count) return;
    const uint16_t *src = d_src_ptrs[idx];
    const unsigned pr = d_src_pr[idx];
    float *dst = d_all_scales + d_dst_offs[idx];
    bool bad = false;
    for (unsigned r = threadIdx.x; r < pr; r += blockDim.x) {
        float v = read_value(src[r]);
        if (!isfinite(v) || v < 0.0f) bad = true;
        else dst[r] = v;
    }
    if (__any_sync(full, bad) && (threadIdx.x & 31u) == 0u) atomicOr(d_corrupt, 1);
}

__global__ void __launch_bounds__(256) check_moe_i8_actual_overflow_kernel(
    uint32_t n_checks, const uint32_t *d_slots, const Weights *d_experts,
    const unsigned *d_ovf_rows, const unsigned *d_ovf_cols, int *d_any_ovf, uint8_t *d_slot_w8a8_ok) {
    uint32_t idx = blockIdx.x;
    if (idx >= n_checks) return;
    uint32_t slot = d_slots[idx];
    Weights w = d_experts[slot];
    unsigned rows = d_ovf_rows[idx];
    unsigned cols = d_ovf_cols[idx];
    unsigned total_tr = (rows + 15u) / 16u;
    unsigned tpr_valid = (cols + 15u) / 16u;

    __shared__ uint16_t lut_signed_sm[FTQ_LUT_MAX_ENTRIES * 4u];
    load_lut_i8_signed_smem<256>(lut_signed_sm, w);
    __shared__ int sm_ovf;
    if (threadIdx.x == 0u) sm_ovf = 0;
    __syncthreads();

    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    bool local_ovf = false;
    for (unsigned tr = 0u; tr < total_tr; ++tr) {
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned n_coarse = rate.nc >> 1;
        int half_step = rate.fine_bits ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
        int lf_m1 = rate.fine_bits ? int((1u << rate.fine_bits) - 1u) : 0;
        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp(words, n_coarse, lane);
            FineWarpWords fw = rate.fine_bits ? load_fine_warp(words + n_coarse, rate.fine_bits, lane) : FineWarpWords{};
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned row = tr * 16u + r;
                unsigned s = extract_state_warp(w_lane, rate.nc, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if (rate.fine_bits) unpack_fine_pair_warp(fw, rate.fine_bits, r, i, ca, cb);
                if (row < rows) {
                    uint32_t h = s * 0x61C88647u;
                    unsigned lidx = (h >> w.lut_shift) & w.lut_mask;
                    unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
                    uint16_t p = lut_signed_sm[(lidx << 2) | sg];
                    int a = int(int8_t(p & 0xFFu));
                    int b = int(int8_t(p >> 8));
                    if (rate.fine_bits) {
                        a += (2 * int(ca) - lf_m1) * half_step;
                        b += (2 * int(cb) - lf_m1) * half_step;
                    }
                    unsigned col0 = tc * 16u + 2u * i;
                    if (col0 < cols && (a < -127 || a > 127)) local_ovf = true;
                    if (col0 + 1u < cols && (b < -127 || b > 127)) local_ovf = true;
                }
            }
        }
    }
    if (__any_sync(full, local_ovf) && lane == 0u) atomicOr(&sm_ovf, 1);
    __syncthreads();
    if (threadIdx.x == 0u && sm_ovf != 0) {
        if (d_any_ovf) atomicOr(d_any_ovf, 1);
        if (d_slot_w8a8_ok) d_slot_w8a8_ok[slot] = 0u;
    }
}

/* ---------- MoE Decode Path (n_tokens <= 4) ---------- */

__global__ void moe_fwht_pre_pairs_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t n_x_slots,
    uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max, float *d_x_rot) {
    size_t bpr = size_t(pc_max / 128u);
    size_t total_blocks = size_t(n_pairs) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pair = uint32_t(b / bpr);
        size_t sb = b - size_t(pair) * bpr;
        uint32_t t = pair / top_k;
        uint32_t s = pair - t * top_k;
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) continue;
        const uint8_t *signs = d_signs_in[slot];
        unsigned target_pc = signs ? d_experts[slot].pc : ((cols + 15u) & ~15u);
        size_t col_base = sb * 128u;
        if (col_base >= target_pc) continue;
        uint32_t sx = s % n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        float *dst = d_x_rot + size_t(pair) * pc_max + col_base;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * k;
                size_t col = col_base + i;
                if (col < target_pc) dst[i] = (col < cols) ? x_row[col] : 0.0f;
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = (col < cols) ? x_row[col] : 0.0f;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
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
            dst[i] = a[k] * 0.08838834764831844f;
        }
    }
}

__global__ void __launch_bounds__(256) moe_gemv_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t n_x_slots,
    uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    const float *d_x_rot, unsigned pc_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    float *d_y_rot, unsigned pr_max,
    unsigned rows, unsigned cols, bool skip_missing) {
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][16];
    const FineTables dummy_ft{};
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    unsigned tr = blockIdx.x;

    for (uint64_t pair = blockIdx.y; pair < uint64_t(n_pairs); pair += gridDim.y) {
        uint32_t t = uint32_t(pair / top_k);
        uint32_t s = uint32_t(pair - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) {
            if (!skip_missing && !d_y_rot && tid < 16u) {
                unsigned row = tr * 16u + tid;
                if (row < rows) d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = 0.0f;
            }
            continue;
        }
        unsigned ny = d_y_rot ? d_expert_pr[slot] : rows;
        if (tr * 16u >= ny) continue;

        Weights w = d_experts[slot];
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
        const float *x_ptr = d_x_rot
            ? (d_x_rot + size_t(pair) * pc_max)
            : (d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(s % n_x_slots) * x_slot_stride);
        unsigned nx = (d_x_rot && d_signs_in[slot]) ? w.pc : cols;

        float coarse = 0.0f, dummy_lo = 0.0f, dummy_hi = 0.0f;
        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<0, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16u < nx) {
                dot_tile<false>(x_ptr + tc * 16u, nx - tc * 16u, lut_sm, dummy_ft,
                                states, planes, fb, w, coarse, dummy_lo, dummy_hi, rate.fine_delta);
            }
        }
        coarse += __shfl_xor_sync(full, coarse, 16);
        if (lane < 16u) partials[warp][r] = coarse;
        __syncthreads();
        unsigned row = tr * 16u + r;
        if (tid < 16u && row < ny) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][r];
            float out_v = sum * w.scales[row];
            if (d_y_rot) {
                d_y_rot[size_t(pair) * pr_max + row] = out_v;
            } else {
                d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = out_v;
            }
        }
        __syncthreads();
    }
}

__global__ void moe_fwht_post_pairs_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t * const *d_signs_out,
    const float *d_y_rot, unsigned pr_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned rows, bool skip_missing) {
    size_t bpr = size_t(pr_max / 128u);
    size_t total_blocks = size_t(n_pairs) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pair = uint32_t(b / bpr);
        size_t sb = b - size_t(pair) * bpr;
        size_t row_base = sb * 128u;
        if (row_base >= rows && (!d_signs_out || row_base >= pr_max)) continue;
        uint32_t t = pair / top_k;
        uint32_t s = pair - t * top_k;
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        float *y_slot = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        if (slot < 0) {
            if (!skip_missing) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    size_t row = row_base + lane + 32u * k;
                    if (row < rows) y_slot[row] = 0.0f;
                }
            }
            continue;
        }
        const float *in_blk = d_y_rot + size_t(pair) * pr_max + row_base;
        const uint8_t *signs = d_signs_out[slot];
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                size_t row = row_base + lane + 32u * k;
                if (row < rows) y_slot[row] = in_blk[lane + 32u * k];
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = in_blk[lane + 32u * k];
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
            if (row < rows) {
                bool neg = (signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u;
                y_slot[row] = a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
            }
        }
    }
}

/* ---------- MoE Prefill Grouped Planner & Kernels ---------- */

__device__ __forceinline__ uint8_t select_slot_bucket(
    uint32_t slot, uint32_t count, bool want_w8a8, bool allow_f16_mma,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok) {
    if (want_w8a8 && d_slot_w8a8_ok[slot] && count >= 16u) return 0u;
    if (allow_f16_mma && d_slot_fp16_mma_ok[slot] && count >= 5u) return 1u;
    return 2u;
}

__device__ __forceinline__ uint32_t bucket_tile_m(uint8_t b) {
    return (b == 0u) ? 64u : ((b == 1u) ? 32u : 16u);
}

/* Fast single-CTA histogram + exclusive scan + pair scatter + tile emission for max_slots <= 1024. */
__global__ void __launch_bounds__(256) moe_plan_tiles_small_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma,
    uint32_t *d_pair_ids, uint32_t *d_pair_slots,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    __shared__ uint32_t sm_counts[1024];
    __shared__ uint32_t sm_offs[1024];
    __shared__ uint32_t sm_tile_offs[1024];
    __shared__ uint8_t sm_bucket[1024];
    __shared__ uint32_t sm_b_beg[3];
    unsigned tid = threadIdx.x;

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        sm_counts[e] = 0u;
    }
    __syncthreads();

    for (uint64_t p = tid; p < uint64_t(n_pairs); p += 256u) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) atomicAdd(&sm_counts[slot], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t p_acc = 0u;
        uint32_t bt[3] = {0u, 0u, 0u};
        for (uint32_t e = 0u; e < max_slots; ++e) {
            uint32_t c = sm_counts[e];
            sm_offs[e] = p_acc;
            p_acc += c;
            uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, d_slot_w8a8_ok, d_slot_fp16_mma_ok);
            sm_bucket[e] = b;
            uint32_t tm = bucket_tile_m(b);
            uint32_t nt = c ? ((c + tm - 1u) / tm) : 0u;
            sm_tile_offs[e] = bt[b];
            bt[b] += nt;
        }
        *d_num_valid = p_acc;
        sm_b_beg[0] = 0u;
        sm_b_beg[1] = bt[0];
        sm_b_beg[2] = bt[0] + bt[1];
        for (int b = 0; b < 3; ++b) {
            d_bucket_begin[b] = sm_b_beg[b];
            d_bucket_count[b] = bt[b];
        }
    }
    __syncthreads();

    /* Temporarily reuse sm_offs as atomic scatter cursors, keeping sm_counts intact! */
    for (uint64_t p = tid; p < uint64_t(n_pairs); p += 256u) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&sm_offs[slot], 1u);
            d_pair_ids[pos] = uint32_t(p);
            d_pair_slots[pos] = uint32_t(slot);
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        uint32_t c = sm_counts[e];
        if (!c) continue;
        uint8_t b = sm_bucket[e];
        uint32_t tm = bucket_tile_m(b);
        uint32_t nt = (c + tm - 1u) / tm;
        uint32_t p_base = sm_offs[e] - c;
        uint32_t t_base = sm_b_beg[b] + sm_tile_offs[e];
        for (uint32_t k = 0u; k < nt; ++k) {
            uint32_t cnt = min(tm, c - k * tm);
            d_tiles[t_base + k] = {e, p_base + k * tm, cnt, 0u};
        }
    }
}

/* General multi-CTA fallback planner for max_slots > 1024 */
__global__ void moe_hist_large_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid, uint32_t *d_counts) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < uint64_t(n_pairs);
         p += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) atomicAdd(&d_counts[slot], 1u);
    }
}

__global__ void moe_scan_emit_large_kernel(
    uint32_t max_slots, const uint32_t *d_counts,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma,
    uint32_t *d_offs, uint32_t *d_cursors,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t bt[3] = {0u, 0u, 0u};
    uint32_t p_acc = 0u;
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        d_offs[e] = p_acc;
        d_cursors[e] = p_acc;
        p_acc += c;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        uint32_t tm = bucket_tile_m(b);
        bt[b] += c ? ((c + tm - 1u) / tm) : 0u;
    }
    *d_num_valid = p_acc;
    uint32_t b_beg[3] = {0u, bt[0], bt[0] + bt[1]};
    uint32_t b_cur[3] = {b_beg[0], b_beg[1], b_beg[2]};
    for (int b = 0; b < 3; ++b) {
        d_bucket_begin[b] = b_beg[b];
        d_bucket_count[b] = bt[b];
    }
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        if (!c) continue;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        uint32_t tm = bucket_tile_m(b);
        uint32_t nt = (c + tm - 1u) / tm;
        uint32_t p_base = d_offs[e];
        for (uint32_t k = 0u; k < nt; ++k) {
            uint32_t cnt = min(tm, c - k * tm);
            d_tiles[b_cur[b]++] = {e, p_base + k * tm, cnt, 0u};
        }
    }
}

__global__ void moe_scatter_large_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    uint32_t *d_cursors, uint32_t *d_pair_ids, uint32_t *d_pair_slots) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < uint64_t(n_pairs);
         p += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&d_cursors[slot], 1u);
            d_pair_ids[pos] = uint32_t(p);
            d_pair_slots[pos] = uint32_t(slot);
        }
    }
}

__global__ void moe_zero_skipped_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    for (uint64_t p = blockIdx.x; p < uint64_t(n_pairs); p += gridDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) continue;
        float *y_slot = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) y_slot[r] = 0.0f;
    }
}

/* Activation preparation kernels (unique unrotated OR sorted rotated-in) */
__global__ void __launch_bounds__(256) moe_compute_fp16_scales_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, float safe_limit,
    float *d_scales, float *d_inv_scales) {
    if (d_bucket_count[1] == 0u) return;
    uint64_t n_rows = uint64_t(n_tokens) * uint64_t(n_x_slots);
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    for (uint64_t row_id = blockIdx.x; row_id < n_rows; row_id += gridDim.x) {
        uint64_t t = row_id / n_x_slots;
        uint64_t sx = row_id - t * n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        float local_mx = 0.0f;
        bool local_nf = false;
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            float v = x_row[c];
            if (!isfinite(v)) local_nf = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(mx, safe_limit, sc, inv);
                d_scales[row_id] = sc;
                d_inv_scales[row_id] = inv;
            }
        }
        __syncthreads();
    }
}

__global__ void moe_prep_unique_f16_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, const float *d_inv_scales, uint16_t *d_x16) {
    if (d_bucket_count[1] == 0u) return;
    size_t total = size_t(n_tokens) * n_x_slots * cols;
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t row_id = idx / cols;
        size_t c = idx - row_id * cols;
        uint32_t t = uint32_t(row_id / n_x_slots);
        uint32_t sx = uint32_t(row_id - size_t(t) * n_x_slots);
        float v = d_x[ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride + c];
        if (d_inv_scales) v *= d_inv_scales[row_id];
        write_value(d_x16 + idx, v);
    }
}

__global__ void __launch_bounds__(256) moe_prep_unique_i8_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned k_pad32, int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t row_id = blockIdx.x;
    uint32_t n_rows = n_tokens * n_x_slots;
    if (row_id >= n_rows) return;
    uint32_t t = row_id / n_x_slots;
    uint32_t sx = row_id - t * n_x_slots;
    const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    float local_mx = 0.0f;
    bool local_nan = false;
    for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
        float v = x_row[c];
        if (isnan(v)) local_nan = true;
        else local_mx = fmaxf(local_mx, fabsf(v));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
    int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_inv;
    __shared__ int sm_has_nan;
    if (lane == 0u) {
        sm_warp_mx[warp] = local_mx;
        sm_warp_nan[warp] = warp_nan;
    }
    __syncthreads();
    if (tid < 32u) {
        float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
        int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            any_nan |= __shfl_xor_sync(full, any_nan, d);
        }
        if (tid == 0u) {
            sm_has_nan = any_nan;
            if (any_nan) {
                x_scales[row_id] = __uint_as_float(0x7fc00000u);
                sm_inv = 0.0f;
            } else {
                float scale = __fdiv_rn(mx, 127.0f);
                x_scales[row_id] = scale;
                sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
            }
        }
    }
    __syncthreads();
    const float inv = sm_has_nan ? 0.0f : sm_inv;
    int8_t *q_row = q_x + size_t(row_id) * k_pad32;
    for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
        uint32_t packed = 0u;
        if (!sm_has_nan) {
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                size_t col = c4 + k;
                int q = 0;
                if (col < size_t(cols)) {
                    q = __float2int_rn(x_row[col] * inv);
                    q = max(-127, min(127, q));
                }
                packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
            }
        }
        *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
    }
}

__global__ void moe_prep_sorted_rot_in_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, uint32_t top_k, uint32_t n_x_slots,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max,
    const float *d_f16_scales, const float *d_f16_inv_scales, float *d_x_rot_f32, uint16_t *d_x_rot_f16) {
    uint32_t n_valid = *d_num_valid;
    const bool write_f32 = (d_x_rot_f32 != nullptr) && ((d_bucket_count[0] | d_bucket_count[2]) != 0u);
    const bool write_f16 = (d_x_rot_f16 != nullptr) && (d_bucket_count[1] != 0u);
    if (!write_f32 && !write_f16) return;
    size_t bpr = size_t(pc_max / 128u);
    size_t total_blocks = size_t(n_valid) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pos = uint32_t(b / bpr);
        size_t sb = b - size_t(pos) * bpr;
        size_t col_base = sb * 128u;
        uint32_t slot = d_pair_slots[pos];
        const uint8_t *signs = d_signs_in[slot];
        unsigned target_pc = signs ? d_experts[slot].pc : ((cols + 15u) & ~15u);
        if (col_base >= target_pc) continue;

        uint32_t p = d_pair_ids[pos];
        uint32_t t = p / top_k;
        uint32_t s = p - t * top_k;
        uint32_t sx = s % n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        const bool pre_scale = write_f16 && (d_f16_inv_scales != nullptr);
        const size_t xr_in = size_t(t) * n_x_slots + size_t(sx);
        const float f16_inv = pre_scale ? d_f16_inv_scales[xr_in] : 1.0f;
        const float f16_sc = pre_scale ? d_f16_scales[xr_in] : 1.0f;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * k;
                size_t col = col_base + i;
                if (col < target_pc) {
                    float v = (col < cols) ? x_row[col] : 0.0f;
                    if (write_f32) d_x_rot_f32[size_t(pos) * pc_max + col] = v;
                    if (write_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col, v * f16_inv);
                }
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = ((col < cols) ? x_row[col] : 0.0f) * f16_inv;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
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
            float val = a[k] * 0.08838834764831844f;
            if (write_f32) d_x_rot_f32[size_t(pos) * pc_max + col_base + i] = val * f16_sc;
            if (write_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col_base + i, val);
        }
    }
}

__global__ void __launch_bounds__(256) moe_quantize_sorted_i8_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x_rot_f32, unsigned pc_max, unsigned cols, unsigned k_pad32,
    int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t n_valid = *d_num_valid;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint64_t pos = blockIdx.x; pos < uint64_t(n_valid); pos += gridDim.x) {
        uint32_t slot = d_pair_slots[pos];
        unsigned vcols = d_signs_in[slot] ? d_experts[slot].pc : cols;
        const float *x_row = d_x_rot_f32 + size_t(pos) * pc_max;
        float local_mx = 0.0f;
        bool local_nan = false;
        for (size_t c = tid; c < size_t(vcols); c += gemv_threads) {
            float v = x_row[c];
            if (isnan(v)) local_nan = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        __shared__ float sm_warp_mx[WARPS];
        __shared__ int sm_warp_nan[WARPS];
        __shared__ float sm_inv;
        __shared__ int sm_has_nan;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[pos] = __uint_as_float(0x7fc00000u);
                    sm_inv = 0.0f;
                } else {
                    float scale = __fdiv_rn(mx, 127.0f);
                    x_scales[pos] = scale;
                    sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
                }
            }
        }
        __syncthreads();
        const float inv = sm_has_nan ? 0.0f : sm_inv;
        int8_t *q_row = q_x + size_t(pos) * k_pad32;
        for (unsigned c4 = tid * 4u; c4 < k_pad32; c4 += gemv_threads * 4u) {
            uint32_t packed = 0u;
            if (!sm_has_nan) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    unsigned col = c4 + k;
                    int q = 0;
                    if (col < vcols) {
                        q = __float2int_rn(x_row[col] * inv);
                        q = max(-127, min(127, q));
                    }
                    packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
                }
            }
            *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ size_t moe_x_row_index(
    uint32_t pos, uint32_t p, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted) {
    if (x_is_sorted) return size_t(pos);
    uint32_t t = p / top_k;
    uint32_t s = p - t * top_k;
    return size_t(t) * n_x_slots + size_t(s % n_x_slots);
}

__device__ __forceinline__ void moe_write_y_f32(
    uint32_t pos, uint32_t p, uint32_t top_k,
    unsigned row, unsigned pr_max, float val,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride) {
    if (d_y_rot) {
        d_y_rot[size_t(pos) * pr_max + row] = val;
        return;
    }
    uint32_t t = p / top_k;
    uint32_t s = p - t * top_k;
    d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = val;
}

__global__ void __launch_bounds__(256) moe_grouped_f16_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, unsigned cols, const float *d_x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr int N_CHUNKS = 4; /* BM = 32 */
    constexpr unsigned PARTIAL_M = 16u;
    constexpr unsigned CH_STEP = 2u;
    constexpr unsigned PASSES = 2u;
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][16][PARTIAL_M];
    __shared__ uint32_t sm_pids[32];

    uint32_t num_tiles = d_bucket_count[1];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[1];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            load_lut_h2_smem<gemv_threads>(lut_sm, w);
            prev_slot = td.slot;
        }
        if (tid < td.count) sm_pids[tid] = d_pair_ids[td.pair_begin + tid];
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned n_coarse = nc >> 1;
        float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
        unsigned tiles = w.pc / 16u;
        unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;

        float c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
        }

        for (unsigned tc = warp; tc < tiles; tc += WARPS) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<0>(words, n_coarse, lane);
            FineWarpWords fw = fb ? load_fine_warp_t<-1>(words + n_coarse, fb, lane) : FineWarpWords{};
            unsigned s0 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * gid + t);
            unsigned s1 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * (gid + 8u) + t);
            unsigned s2 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * gid + (t + 4u));
            unsigned s3 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * (gid + 8u) + (t + 4u));

            uint32_t a0 = decode_mma_a_pair_h2<-1>(lut_sm, s0, fw, fb, gid, t, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);
            uint32_t a1 = decode_mma_a_pair_h2<-1>(lut_sm, s1, fw, fb, gid + 8u, t, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);
            uint32_t a2 = decode_mma_a_pair_h2<-1>(lut_sm, s2, fw, fb, gid, t + 4u, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);
            uint32_t a3 = decode_mma_a_pair_h2<-1>(lut_sm, s3, fw, fb, gid + 8u, t + 4u, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                unsigned m_loc = unsigned(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_loc < td.count) {
                    size_t xr = moe_x_row_index(td.pair_begin + m_loc, sm_pids[m_loc], top_k, n_x_slots, x_is_sorted);
                    const uint16_t *xm = d_x16 + xr * x16_stride;
                    b0 = load_h2_guarded(xm, tc * 16u + 2u * t, nx_row);
                    b1 = load_h2_guarded(xm, tc * 16u + 2u * t + 8u, nx_row);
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
                partials[warp][gid][m_off + 2u * t] = c[ch][0];
                partials[warp][gid][m_off + 2u * t + 1u] = c[ch][1];
                partials[warp][gid + 8u][m_off + 2u * t] = c[ch][2];
                partials[warp][gid + 8u][m_off + 2u * t + 1u] = c[ch][3];
            }
            __syncthreads();
            if (tid < 16u * PARTIAL_M) {
                unsigned r_loc = tid / PARTIAL_M;
                unsigned m_loc = tid % PARTIAL_M;
                unsigned m_glob = pass * 16u + m_loc;
                unsigned row = blockIdx.x * 16u + r_loc;
                if (m_glob < td.count && row < ny) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][r_loc][m_loc];
                    uint32_t p = sm_pids[m_glob];
                    uint32_t t_idx = p / top_k;
                    uint32_t s_idx = p - t_idx * top_k;
                    size_t xr_in = size_t(t_idx) * n_x_slots + size_t(s_idx % n_x_slots);
                    float xs = d_x_scales ? d_x_scales[xr_in] : 1.0f;
                    moe_write_y_f32(td.pair_begin + m_glob, p, top_k,
                                    row, pr_max, sum * w.scales[row] * xs, d_y_rot, d_y, y_slot_stride, y_token_stride);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) moe_grouped_w8a8_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr int N_CHUNKS = 8; /* BM = 64 */
    constexpr unsigned PARTIAL_M = 16u;
    constexpr unsigned CH_STEP = 2u;
    constexpr unsigned PASSES = 4u;
    __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    __shared__ int32_t partials[WARPS][16][PARTIAL_M];
    __shared__ uint32_t sm_pids[64];

    uint32_t num_tiles = d_bucket_count[0];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[0];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            load_lut_i8_signed_smem<gemv_threads>(lut_signed, w);
            prev_slot = td.slot;
        }
        if (tid < td.count) sm_pids[tid] = d_pair_ids[td.pair_begin + tid];
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned n_coarse = nc >> 1;
        int half_step = fb ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
        int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
        unsigned tiles = w.pc / 16u;

        int32_t c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0;
        }

        for (unsigned tc2 = warp * 2u; tc2 < tiles; tc2 += WARPS * 2u) {
            const uint32_t *words0 = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc2) * rate.tile_bytes);
            uint32_t w_lane0 = load_coarse_word_warp_t<0>(words0, n_coarse, lane);
            FineWarpWords fw0 = fb ? load_fine_warp_t<-1>(words0 + n_coarse, fb, lane) : FineWarpWords{};
            unsigned s0_lo = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * gid + 2u * t);
            unsigned s0_hi = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * gid + 2u * t + 1u);
            unsigned s1_lo = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * (gid + 8u) + 2u * t);
            unsigned s1_hi = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

            uint16_t p0_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s0_lo, fw0, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p0_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s0_hi, fw0, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p1_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s1_lo, fw0, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p1_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s1_hi, fw0, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint32_t a0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
            uint32_t a1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);

            uint32_t a2 = 0u, a3 = 0u;
            if (tc2 + 1u < tiles) {
                const uint32_t *words1 = reinterpret_cast<const uint32_t *>(
                    w.payload + rate.byte_offset + size_t(tc2 + 1u) * rate.tile_bytes);
                uint32_t w_lane1 = load_coarse_word_warp_t<0>(words1, n_coarse, lane);
                FineWarpWords fw1 = fb ? load_fine_warp_t<-1>(words1 + n_coarse, fb, lane) : FineWarpWords{};
                unsigned s2_lo = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * gid + 2u * t);
                unsigned s2_hi = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * gid + 2u * t + 1u);
                unsigned s3_lo = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * (gid + 8u) + 2u * t);
                unsigned s3_hi = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

                uint16_t p2_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s2_lo, fw1, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p2_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s2_hi, fw1, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p3_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s3_lo, fw1, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p3_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s3_hi, fw1, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
                a2 = uint32_t(p2_lo) | (uint32_t(p2_hi) << 16);
                a3 = uint32_t(p3_lo) | (uint32_t(p3_hi) << 16);
            }

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                unsigned m_loc = unsigned(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_loc < td.count) {
                    size_t xr = moe_x_row_index(td.pair_begin + m_loc, sm_pids[m_loc], top_k, n_x_slots, x_is_sorted);
                    const int8_t *qm = q_x + xr * k_pad32 + tc2 * 16u + 4u * t;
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
                partials[warp][gid][m_off + 2u * t] = c[ch][0];
                partials[warp][gid][m_off + 2u * t + 1u] = c[ch][1];
                partials[warp][gid + 8u][m_off + 2u * t] = c[ch][2];
                partials[warp][gid + 8u][m_off + 2u * t + 1u] = c[ch][3];
            }
            __syncthreads();
            if (tid < 16u * PARTIAL_M) {
                unsigned r_loc = tid / PARTIAL_M;
                unsigned m_loc = tid % PARTIAL_M;
                unsigned m_glob = pass * 16u + m_loc;
                unsigned row = blockIdx.x * 16u + r_loc;
                if (m_glob < td.count && row < ny) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += float(partials[k][r_loc][m_loc]);
                    size_t xr = moe_x_row_index(td.pair_begin + m_glob, sm_pids[m_glob], top_k, n_x_slots, x_is_sorted);
                    float row_scale = w.scales[row] * ftq_internal::FTQ_INT8_DYADIC_SCALE;
                    moe_write_y_f32(td.pair_begin + m_glob, sm_pids[m_glob], top_k,
                                    row, pr_max, sum * row_scale * x_scales[xr],
                                    d_y_rot, d_y, y_slot_stride, y_token_stride);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) moe_grouped_simt_f32_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride, unsigned cols,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr unsigned BM = 16u;
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][BM][16];
    __shared__ uint32_t sm_pids[BM];
    __shared__ size_t sm_x_offs[BM];

    uint32_t num_tiles = d_bucket_count[2];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[2];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
            const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
            uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
            for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
            prev_slot = td.slot;
        }
        if (tid < td.count) {
            uint32_t p = d_pair_ids[td.pair_begin + tid];
            sm_pids[tid] = p;
            if (x_is_sorted) {
                sm_x_offs[tid] = size_t(td.pair_begin + tid) * size_t(x_token_stride);
            } else {
                uint32_t t = p / top_k;
                uint32_t s = p - t * top_k;
                uint32_t sx = s % n_x_slots;
                sm_x_offs[tid] = size_t(ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride);
            }
        }
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned tw = rate.tile_bytes / 4u;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
        unsigned tiles = w.pc / 16u;
        unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;
        float center = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;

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
            if (tc < tiles && tc * 16u < nx_row) {
                unsigned valid = min(16u, nx_row - tc * 16u);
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
                    if (m < td.count) {
                        const float *xm = d_x + sm_x_offs[m] + tc * 16u;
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
            unsigned row = blockIdx.x * 16u + r_out;
            if (m < td.count && row < ny) {
                float sum = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][m][r_out];
                moe_write_y_f32(td.pair_begin + m, sm_pids[m], top_k,
                                row, pr_max, sum * w.scales[row],
                                d_y_rot, d_y, y_slot_stride, y_token_stride);
            }
        }
    }
}

__global__ void moe_fwht_post_sorted_f32_kernel(
    const uint32_t *d_num_valid, uint32_t top_k,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_out,
    const float *d_y_rot, unsigned pr_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    uint32_t n_valid = *d_num_valid;
    size_t bpr = (size_t(pr_max) + 127u) / 128u;
    size_t total_blocks = size_t(n_valid) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pos = uint32_t(b / bpr);
        size_t sb = b - size_t(pos) * bpr;
        size_t row_base = sb * 128u;
        uint32_t slot = d_pair_slots[pos];
        const uint8_t *signs = d_signs_out[slot];
        if (row_base >= rows && !signs) continue;
        uint32_t p = d_pair_ids[pos];
        float *y_slot = d_y + ptrdiff_t(p / top_k) * y_token_stride + ptrdiff_t(p % top_k) * y_slot_stride;
        const float *in_blk = d_y_rot + size_t(pos) * pr_max + row_base;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                size_t row = row_base + lane + 32u * k;
                if (row < rows) y_slot[row] = in_blk[lane + 32u * k];
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = in_blk[lane + 32u * k];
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
            if (row < rows) {
                bool neg = (signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u;
                y_slot[row] = a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
            }
        }
    }
}

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32, cudaStream_t stream);

} // namespace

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

    Buffer<Weights> d_experts;
    Buffer<unsigned> d_expert_pr;
    Buffer<const uint8_t *> d_signs_in;
    Buffer<const uint8_t *> d_signs_out;
    Buffer<uint8_t> d_slot_valid;
    Buffer<uint8_t> d_slot_w8a8_ok;
    Buffer<uint8_t> d_slot_fp16_mma_ok;
    Buffer<float> d_all_scales;

    std::vector<Buffer<TileRowRate>> var_rates_bufs;
    std::vector<Buffer<float2>> custom_precise_bufs;
    std::vector<Buffer<uint32_t>> custom_lut_h2_bufs;
    std::vector<Buffer<uint16_t>> custom_lut_i8_bufs;
};

namespace {

static_assert(sizeof(ftq_moe_gemm_desc) == 72u, "ftq_moe_gemm_desc v1 layout must remain 72 bytes");

ftq_status bind_moe(ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl, DeviceGuard &guard) {
    if (!ctx || !tbl || ctx != tbl->owner_ctx || ctx->device != tbl->device) return FTQ_E_INVALID_ARG;
    return guard.enter(ctx->device);
}

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32, cudaStream_t stream) {
    float *d_x_rot_f32 = x_pre_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += x_pre_aligned;
    int8_t *d_qx = qx_aligned ? reinterpret_cast<int8_t *>(work_cursor) : nullptr; work_cursor += qx_aligned;
    float *d_xsc = xsc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += xsc_aligned;
    uint16_t *d_x16 = x16_aligned ? reinterpret_cast<uint16_t *>(work_cursor) : nullptr; work_cursor += x16_aligned;
    float *d_f16_sc = f16_sc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_sc_aligned;
    float *d_f16_inv = f16_inv_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_inv_aligned;
    float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr;

    const bool write_rot_out = (tbl->has_rot_out || overlap);
    const bool x_is_sorted = tbl->has_rot_in;

    if (need_f16_mma) {
        size_t n_x_rows = size_t(n_tokens) * size_t(n_x_slots);
        const float safe_limit = tbl->has_rot_in ? 5789.0f : 65504.0f;
        moe_compute_fp16_scales_kernel<<<grid(n_x_rows), gemv_threads, 0, stream>>>(
            d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride,
            tbl->cols, safe_limit, d_f16_sc, d_f16_inv);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (tbl->has_rot_in) {
        size_t total_blks = size_t(n_max_active) * size_t(tbl->pc_max / 128u);
        moe_prep_sorted_rot_in_kernel<<<grid((total_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, d_bucket_count, top_k, n_x_slots,
            d_pair_ids, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
            d_x, x_slot_stride, x_token_stride, tbl->cols, tbl->pc_max,
            d_f16_sc, d_f16_inv, d_x_rot_f32, d_x16);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (want_w8a8) {
            unsigned qblocks = std::min<unsigned>(n_max_active, 65535u);
            moe_quantize_sorted_i8_kernel<<<qblocks, gemv_threads, 0, stream>>>(
                d_num_valid, d_bucket_count, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
                d_x_rot_f32, tbl->pc_max, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    } else {
        uint32_t n_u = n_tokens * n_x_slots;
        if (want_w8a8) {
            moe_prep_unique_i8_kernel<<<dim3(n_u), gemv_threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        if (need_f16_mma) {
            size_t elems = size_t(n_u) * tbl->cols;
            moe_prep_unique_f16_kernel<<<grid((elems + threads - 1u) / threads), threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, tbl->cols, d_f16_inv, d_x16);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    }

    const unsigned tr_out = (write_rot_out ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
    const unsigned gy_cap = std::max<unsigned>(1u, uint32_t(ctx->sm_count) * 4u);
    const unsigned gy_tiles = std::max(1u, std::min<unsigned>(max_tiles_bound, std::min<unsigned>(gy_cap, 65535u)));
    const dim3 g_tiles(tr_out, gy_tiles);

    if (want_w8a8) {
        moe_grouped_w8a8_mma_kernel<<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_qx, k_pad32, d_xsc,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_f16_mma) {
        moe_grouped_f16_mma_kernel<<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_x16, x_is_sorted ? tbl->pc_max : tbl->cols, tbl->cols, d_f16_sc,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_simt) {
        const float *simt_x = x_is_sorted ? d_x_rot_f32 : d_x;
        ptrdiff_t simt_x_slot_s = x_is_sorted ? ptrdiff_t(tbl->pc_max) : x_slot_stride;
        ptrdiff_t simt_x_tok_s = x_is_sorted ? ptrdiff_t(tbl->pc_max) : x_token_stride;
        moe_grouped_simt_f32_kernel<<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            simt_x, simt_x_slot_s, simt_x_tok_s, tbl->cols,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (write_rot_out) {
        size_t total_out_blks = size_t(n_max_active) * ((size_t(tbl->pr_max) + 127u) / 128u);
        moe_fwht_post_sorted_f32_kernel<<<grid((total_out_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, top_k,
            d_pair_ids, d_pair_slots, tbl->d_signs_out.p,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

} // namespace

extern "C" {

ftq_status ftq_cuda_moe_table_from_device_blobs(
    ftq_cuda_ctx *ctx, uint32_t n_slots, const uint8_t *host_headers64,
    const uint8_t *d_blobs_base, uint64_t blob_stride_bytes,
    ftq_cuda_moe_table **out_table) {
    if (!out_table) return FTQ_E_INVALID_ARG;
    *out_table = nullptr;
    if (!ctx || n_slots == 0u || !host_headers64 || !d_blobs_base) return FTQ_E_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_blobs_base) & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_E_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_E_BAD_ALIGNMENT;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    try {
        std::unique_ptr<ftq_cuda_moe_table> tbl(new(std::nothrow) ftq_cuda_moe_table{});
        if (!tbl) return FTQ_E_OUT_OF_MEMORY;
        tbl->owner_ctx = ctx;
        tbl->device = ctx->device;
        tbl->sm_major = ctx->prop.major;
        tbl->max_slots = n_slots;

        std::vector<Weights> h_experts(n_slots);
        std::vector<unsigned> h_pr(n_slots);
        std::vector<const uint8_t *> h_sin(n_slots, nullptr), h_sout(n_slots, nullptr);
        std::vector<uint8_t> h_valid(n_slots, 1u), h_w8_ok(n_slots, 0u), h_f16_ok(n_slots, 0u);
        std::vector<const uint16_t *> fp16_sc_ptrs;
        std::vector<unsigned> fp16_sc_pr;
        std::vector<size_t> fp16_sc_dst_offs;
        std::vector<uint32_t> fp16_sc_slots;
        std::vector<uint32_t> ovf_slots;
        std::vector<unsigned> ovf_rows_v, ovf_cols_v;
        size_t total_fp16_scales = 0u;
        uint64_t running_off_u64 = 0ull;

        for (uint32_t e = 0u; e < n_slots; ++e) {
            ftq_blob_layout lay{};
            FTQ_RETURN_IF_ERROR(ftq_internal::parse_blob_header_bounded(
                host_headers64 + size_t(e) * 64u, blob_stride_bytes, &lay));
            uint64_t blob_off_u64 = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_E_BAD_SHAPE;
                blob_off_u64 = uint64_t(e) * blob_stride_bytes;
            } else {
                blob_off_u64 = running_off_u64;
                if (lay.blob_bytes > UINT64_MAX - running_off_u64) return FTQ_E_BAD_SHAPE;
                running_off_u64 += lay.blob_bytes;
            }
            if (blob_off_u64 > size_t(-1)) return FTQ_E_BAD_SHAPE;
            const uint8_t *d_blob = d_blobs_base + size_t(blob_off_u64);
            if ((reinterpret_cast<uintptr_t>(d_blob) & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;

            if (e == 0u) {
                tbl->rows = lay.fmt.rows;
                tbl->cols = lay.fmt.cols;
            } else if (lay.fmt.rows != tbl->rows || lay.fmt.cols != tbl->cols) {
                return FTQ_E_BAD_SHAPE;
            }
            unsigned pr = ftq_internal::padded_rows_for(lay.fmt);
            unsigned pc = ftq_internal::padded_cols_for(lay.fmt);
            if (!pr || !pc) return FTQ_E_BAD_SHAPE;
            h_pr[e] = pr;
            tbl->pr_max = std::max(tbl->pr_max, pr);
            tbl->pc_max = std::max(tbl->pc_max, pc);
            if (lay.signs_in_bytes > 0u) {
                tbl->has_rot_in = true;
                h_sin[e] = d_blob + lay.signs_in_offset;
            }
            if (lay.signs_out_bytes > 0u) {
                tbl->has_rot_out = true;
                h_sout[e] = d_blob + lay.signs_out_offset;
            }

            Weights &w = h_experts[e];
            w.payload = d_blob + lay.payload_offset;
            w.pc = pc;
            unsigned nr = pr / 16u;
            std::unique_ptr<TileRowRate[]> h_var;
            uint8_t grid_mode = i8_grid_none_eligible;
            if (lay.fmt.flags & FTQ_F_VAR_RATE) {
                if (lay.row_meta_bytes != uint64_t(nr) * sizeof(ftq_row_meta)) return FTQ_E_CORRUPT;
                std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
                h_var.reset(new(std::nothrow) TileRowRate[nr]);
                if (!h_rm || !h_var) return FTQ_E_OUT_OF_MEMORY;
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), d_blob + lay.row_meta_offset,
                                                    size_t(lay.row_meta_bytes), cudaMemcpyDeviceToHost));
                uint64_t expect_off = 0u;
                unsigned n_elig = 0u;
                for (unsigned r = 0u; r < nr; ++r) {
                    const auto &m = h_rm[r];
                    if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                        return FTQ_E_CORRUPT;
                    if (m.byte_offset != expect_off) return FTQ_E_CORRUPT;
                    FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var[r]));
                    if (ftq_internal::is_tile_row_i8_grid_eligible(lay.fmt.lut_kind, uint8_t(h_var[r].fine_bits), h_var[r].fine_delta))
                        ++n_elig;
                    expect_off += uint64_t(pc / 16u) * h_var[r].tile_bytes;
                }
                if (lay.payload_bytes < expect_off) return FTQ_E_CORRUPT;
                grid_mode = (n_elig == nr) ? i8_grid_all_eligible : i8_grid_none_eligible;
                Buffer<TileRowRate> dbuf;
                FTQ_RETURN_IF_ERROR(dbuf.upload(h_var.get(), nr));
                w.rates = dbuf.p;
                tbl->var_rates_bufs.push_back(std::move(dbuf));
            } else {
                FTQ_RETURN_IF_ERROR(make_tile_row_rate(lay.fmt.rate_q3, lay.fmt.fine_delta, 0u, w.fixed));
                grid_mode = ftq_internal::is_tile_row_i8_grid_eligible(
                    lay.fmt.lut_kind, uint8_t(w.fixed.fine_bits), w.fixed.fine_delta)
                    ? i8_grid_all_eligible : i8_grid_none_eligible;
                size_t row_w = 0u;
                if (!ftq_internal::safe_mul_size(size_t(pc / 16u), size_t(w.fixed.tile_bytes), &row_w)) return FTQ_E_BAD_SHAPE;
                w.tile_row_pitch_bytes = row_w;
            }

            const void *h_custom_ptr = nullptr;
            std::unique_ptr<uint8_t[]> h_custom_buf;
            ftq_internal::PairLutF32 pr_lut{};
            if (lay.fmt.flags & FTQ_F_CUSTOM_LUT) {
                size_t lb = ftq_lut_byte_size(lay.fmt.lut_kind);
                if (!lb || lay.lut_bytes != lb) return FTQ_E_CORRUPT;
                h_custom_buf.reset(new(std::nothrow) uint8_t[lb]);
                if (!h_custom_buf) return FTQ_E_OUT_OF_MEMORY;
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_custom_buf.get(), d_blob + lay.lut_offset, lb, cudaMemcpyDeviceToHost));
                if (ftq_internal::is_lut_int8(lay.fmt.lut_kind)) {
                    const int8_t *p = reinterpret_cast<const int8_t *>(h_custom_buf.get());
                    for (size_t i = 0; i < lb; ++i) if (p[i] < 0) return FTQ_E_CORRUPT;
                } else {
                    for (size_t i = 0; i < lb; i += 2) {
                        float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(h_custom_buf.get() + i));
                        if (!std::isfinite(v)) return FTQ_E_CORRUPT;
                    }
                }
                h_custom_ptr = h_custom_buf.get();
                ftq_internal::resolve_lut_f32_from_raw(lay.fmt.lut_kind, h_custom_ptr, pr_lut);
                float2 pairs[FTQ_LUT_MAX_ENTRIES];
                for (unsigned i = 0; i < pr_lut.entries; ++i) pairs[i] = {pr_lut.a[i], pr_lut.b[i]};
                Buffer<float2> pbuf; FTQ_RETURN_IF_ERROR(pbuf.upload(pairs, pr_lut.entries));
                w.precise = pbuf.p; tbl->custom_precise_bufs.push_back(std::move(pbuf));
                uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], h2_e = 0u;
                ftq_internal::resolve_lut_half2_u32(lay.fmt.lut_kind, h_custom_ptr, lut_h2, &h2_e);
                Buffer<uint32_t> hbuf; FTQ_RETURN_IF_ERROR(hbuf.upload(lut_h2, h2_e));
                w.lut_h2 = hbuf.p; tbl->custom_lut_h2_bufs.push_back(std::move(hbuf));
                uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES]; uint32_t i8_e = 0u;
                FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, h_custom_ptr, lut_i8, &i8_e));
                if (i8_e > 0u) {
                    Buffer<uint16_t> ibuf; FTQ_RETURN_IF_ERROR(ibuf.upload(lut_i8, i8_e));
                    w.lut_i8 = ibuf.p; tbl->custom_lut_i8_bufs.push_back(std::move(ibuf));
                }
                w.lut_shift = pr_lut.shift;
                w.lut_mask = pr_lut.mask;
            } else {
                const BuiltinLutCacheEntry *be = nullptr;
                FTQ_RETURN_IF_ERROR(get_builtin_lut_entry(ctx, lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, &be));
                if (!be) return FTQ_E_UNSUPPORTED;
                w.precise = be->precise.p;
                w.lut_h2 = be->lut_h2.p;
                w.lut_i8 = be->lut_i8_u16.p;
                w.lut_shift = be->lut_shift;
                w.lut_mask = be->lut_mask;
                ftq_internal::resolve_lut_f32_from_raw(lay.fmt.lut_kind, nullptr, pr_lut);
            }

            h_f16_ok[e] = (ctx->prop.major >= 8 && check_fp16_mma_safe(pr_lut, h_var.get(), nr, w.fixed)) ? 1u : 0u;
            bool i8_elig = (ctx->prop.major >= 8 && grid_mode == i8_grid_all_eligible && w.lut_i8 != nullptr);
            h_w8_ok[e] = i8_elig ? 1u : 0u;
            if (i8_elig) {
                const uint32_t max_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
                    lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, h_custom_ptr);
                bool may_ovf = false;
                if (h_var) {
                    for (unsigned r = 0u; r < nr; ++r) {
                        if (ftq_internal::classify_tile_row_i8_grid(
                                lay.fmt.lut_kind, uint8_t(h_var[r].fine_bits), h_var[r].fine_delta, max_abs_i8) ==
                            ftq_internal::I8GridClass::grid_may_overflow) {
                            may_ovf = true; break;
                        }
                    }
                } else {
                    may_ovf = (ftq_internal::classify_tile_row_i8_grid(
                        lay.fmt.lut_kind, uint8_t(w.fixed.fine_bits), w.fixed.fine_delta, max_abs_i8) ==
                        ftq_internal::I8GridClass::grid_may_overflow);
                }
                if (may_ovf) {
                    ovf_slots.push_back(e);
                    ovf_rows_v.push_back(h_sout[e] ? pr : lay.fmt.rows);
                    ovf_cols_v.push_back(h_sin[e] ? pc : lay.fmt.cols);
                }
            }

            if (lay.fmt.scale_kind == FTQ_SCALE_FP32) {
                w.scales = reinterpret_cast<const float *>(d_blob + lay.scales_offset);
            } else {
                fp16_sc_ptrs.push_back(reinterpret_cast<const uint16_t *>(d_blob + lay.scales_offset));
                fp16_sc_pr.push_back(pr);
                fp16_sc_dst_offs.push_back(total_fp16_scales);
                fp16_sc_slots.push_back(e);
                total_fp16_scales += size_t(pr);
            }
        }

        if (total_fp16_scales > 0u) {
            FTQ_RETURN_IF_ERROR(tbl->d_all_scales.alloc(total_fp16_scales));
            for (size_t i = 0; i < fp16_sc_slots.size(); ++i) {
                h_experts[fp16_sc_slots[i]].scales = tbl->d_all_scales.p + fp16_sc_dst_offs[i];
            }
            Buffer<const uint16_t *> d_ptrs;
            Buffer<unsigned> d_prs;
            Buffer<size_t> d_offs;
            Buffer<int> d_bad;
            FTQ_RETURN_IF_ERROR(d_ptrs.upload(fp16_sc_ptrs.data(), fp16_sc_ptrs.size()));
            FTQ_RETURN_IF_ERROR(d_prs.upload(fp16_sc_pr.data(), fp16_sc_pr.size()));
            FTQ_RETURN_IF_ERROR(d_offs.upload(fp16_sc_dst_offs.data(), fp16_sc_dst_offs.size()));
            FTQ_RETURN_IF_ERROR(d_bad.alloc(1));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_bad.p, 0, sizeof(int)));
            convert_moe_fp16_scales_kernel<<<uint32_t(fp16_sc_slots.size()), 256u>>>(
                uint32_t(fp16_sc_slots.size()), d_ptrs.p, d_prs.p, d_offs.p, tbl->d_all_scales.p, d_bad.p);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            int h_bad = 0;
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(&h_bad, d_bad.p, sizeof(int), cudaMemcpyDeviceToHost));
            if (h_bad != 0) return FTQ_E_CORRUPT;
        }

        FTQ_RETURN_IF_ERROR(tbl->d_experts.upload(h_experts.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_expert_pr.upload(h_pr.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_signs_in.upload(h_sin.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_signs_out.upload(h_sout.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_valid.upload(h_valid.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_fp16_mma_ok.upload(h_f16_ok.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_w8a8_ok.upload(h_w8_ok.data(), n_slots));

        if (!ovf_slots.empty()) {
            Buffer<uint32_t> d_ovf_slots;
            Buffer<unsigned> d_ovf_r, d_ovf_c;
            Buffer<int> d_any_ovf;
            FTQ_RETURN_IF_ERROR(d_ovf_slots.upload(ovf_slots.data(), ovf_slots.size()));
            FTQ_RETURN_IF_ERROR(d_ovf_r.upload(ovf_rows_v.data(), ovf_rows_v.size()));
            FTQ_RETURN_IF_ERROR(d_ovf_c.upload(ovf_cols_v.data(), ovf_cols_v.size()));
            FTQ_RETURN_IF_ERROR(d_any_ovf.alloc(1));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_any_ovf.p, 0, sizeof(int)));
            check_moe_i8_actual_overflow_kernel<<<uint32_t(ovf_slots.size()), 256u>>>(
                uint32_t(ovf_slots.size()), d_ovf_slots.p, tbl->d_experts.p,
                d_ovf_r.p, d_ovf_c.p, d_any_ovf.p, tbl->d_slot_w8a8_ok.p);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_w8_ok.data(), tbl->d_slot_w8a8_ok.p, n_slots, cudaMemcpyDeviceToHost));
        }

        bool all_f16 = true, any_f16 = false, all_w8 = true, any_w8 = false;
        for (uint32_t e = 0u; e < n_slots; ++e) {
            all_f16 = all_f16 && (h_f16_ok[e] != 0u);
            any_f16 = any_f16 || (h_f16_ok[e] != 0u);
            all_w8  = all_w8  && (h_w8_ok[e]  != 0u);
            any_w8  = any_w8  || (h_w8_ok[e]  != 0u);
        }
        tbl->all_fp16_mma_safe = all_f16;
        tbl->any_fp16_mma_safe = any_f16;
        tbl->all_w8a8_eligible = all_w8;
        tbl->any_w8a8_eligible = any_w8;
        FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
        *out_table = tbl.release();
        return FTQ_OK;
    } catch (const std::bad_alloc &) {
        return FTQ_E_OUT_OF_MEMORY;
    }
}

void ftq_cuda_moe_table_destroy(ftq_cuda_moe_table *tbl) {
    if (!tbl) return;
    DeviceGuard guard;
    (void)guard.enter(tbl->device);
    delete tbl;
}

ftq_status ftq_cuda_moe_gemm_f32_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    const int32_t *d_ids, const int32_t *d_expert_to_slot,
    const float *d_x, float *d_y, void *cuda_stream) {
    if (!desc) return FTQ_E_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_E_ABI_MISMATCH;
    }
    const uint8_t *raw_desc = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = sizeof(ftq_moe_gemm_desc); i < desc->struct_size; ++i) {
        if (raw_desc[i] != 0u) return FTQ_E_UNSUPPORTED;
    }
    const uint32_t flags = desc->flags;
    if ((flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_MOE_SKIP_MISSING | FTQ_GEMM_ALLOW_FP16)) != 0u) {
        return FTQ_E_UNSUPPORTED;
    }
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, tbl, guard));

    if ((d_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_E_INVALID_ARG;
    if ((desc->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_E_BAD_ALIGNMENT;
    }

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical_experts = desc->n_logical_experts;
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_E_INVALID_ARG;
    if (!d_ids || !d_x || !d_y) return FTQ_E_INVALID_ARG;

    const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
    const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
    if (ids_tok_b < ids_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
    if (x_slot_b < x_slot_min_b) return FTQ_E_INVALID_ARG;
    if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
    if (x_tok_b < x_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t y_slot_min_b = uint64_t(tbl->rows) * sizeof(float);
    const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : y_slot_min_b;
    if (y_slot_b < y_slot_min_b) return FTQ_E_INVALID_ARG;
    if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
    const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : y_tok_min_b;
    if (y_tok_b < y_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t ids_slot_e = ids_slot_b / sizeof(int32_t);
    const uint64_t ids_tok_e = ids_tok_b / sizeof(int32_t);
    const uint64_t x_slot_e = x_slot_b / sizeof(float);
    const uint64_t x_tok_e = x_tok_b / sizeof(float);
    const uint64_t y_slot_e = y_slot_b / sizeof(float);
    const uint64_t y_tok_e = y_tok_b / sizeof(float);
    if (ids_slot_e > uint64_t(PTRDIFF_MAX) || ids_tok_e > uint64_t(PTRDIFF_MAX) ||
        x_slot_e > uint64_t(PTRDIFF_MAX) || x_tok_e > uint64_t(PTRDIFF_MAX) ||
        y_slot_e > uint64_t(PTRDIFF_MAX) || y_tok_e > uint64_t(PTRDIFF_MAX)) {
        return FTQ_E_BAD_SHAPE;
    }

    uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
    uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
    uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
    if ((n_tokens > 1u &&
         (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b))) {
        return FTQ_E_BAD_SHAPE;
    }
    const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
    const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
    if ((uint64_t(n_tokens - 1u) * ids_tok_e + uint64_t(top_k - 1u) * ids_slot_e) > uint64_t(PTRDIFF_MAX) ||
        (span_x_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_y_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) {
        return FTQ_E_BAD_SHAPE;
    }

    const ptrdiff_t ids_slot_s = ptrdiff_t(ids_slot_e);
    const ptrdiff_t ids_tok_s = ptrdiff_t(ids_tok_e);
    const ptrdiff_t x_slot_s = ptrdiff_t(x_slot_e);
    const ptrdiff_t x_tok_s = ptrdiff_t(x_tok_e);
    const ptrdiff_t y_slot_s = ptrdiff_t(y_slot_e);
    const ptrdiff_t y_tok_s = ptrdiff_t(y_tok_e);

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) || n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_E_BAD_SHAPE;
    }
    const uint32_t n_pairs = uint32_t(n_pairs_sz);
    const bool overlap = ftq_internal::ranges_overlap(d_x, span_x_b, d_y, span_y_b);
    const bool skip_missing = (flags & FTQ_MOE_SKIP_MISSING) != 0u;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    /* Fast Decode Path (n_tokens <= 4, n_pairs <= 64, non-overlapping): pure-F32 direct fused GEMV. */
    if (n_tokens <= 4u && n_pairs <= 64u && !overlap) {
        size_t x_rot_aligned = 0u, y_rot_aligned = 0u;
        if (tbl->has_rot_in) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb) ||
                !align256_size(xb, &x_rot_aligned)) return FTQ_E_BAD_SHAPE;
        }
        if (tbl->has_rot_out) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb) ||
                !align256_size(yb, &y_rot_aligned)) return FTQ_E_BAD_SHAPE;
        }
        size_t total_b = 0u;
        if (!ftq_internal::safe_add_size(x_rot_aligned, y_rot_aligned, &total_b)) return FTQ_E_BAD_SHAPE;
        void *tmp_raw = nullptr;
        if (total_b > 0u) FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_b, stream));
        float *d_x_rot = x_rot_aligned ? static_cast<float *>(tmp_raw) : nullptr;
        float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + x_rot_aligned) : nullptr;

        auto enqueue_dec = [&]() -> ftq_status {
            if (tbl->has_rot_in) {
                size_t in_blks = size_t(n_pairs) * size_t(tbl->pc_max / 128u);
                moe_fwht_pre_pairs_f32_kernel<<<grid((in_blks + 3u) / 4u), threads, 0, stream>>>(
                    n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                    tbl->d_signs_in.p, tbl->d_experts.p,
                    d_x, x_slot_s, x_tok_s, tbl->cols, tbl->pc_max, d_x_rot);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            unsigned tr_dec = (tbl->has_rot_out ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
            moe_gemv_f32_kernel<<<dim3(tr_dec, n_pairs), gemv_threads, 0, stream>>>(
                n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
                d_x, x_slot_s, x_tok_s, d_x_rot, tbl->pc_max,
                d_y, y_slot_s, y_tok_s, d_y_rot, tbl->pr_max,
                tbl->rows, tbl->cols, skip_missing);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            if (tbl->has_rot_out) {
                size_t out_blks = size_t(n_pairs) * size_t(tbl->pr_max / 128u);
                moe_fwht_post_pairs_f32_kernel<<<grid((out_blks + 3u) / 4u), threads, 0, stream>>>(
                    n_pairs, top_k, tbl->max_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_signs_out.p,
                    d_y_rot, tbl->pr_max, d_y, y_slot_s, y_tok_s, tbl->rows, skip_missing);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            return FTQ_OK;
        };
        ftq_status res = enqueue_dec();
        ftq_status cl = tmp_raw ? free_scratch_async(ctx, tmp_raw, stream) : FTQ_OK;
        return res == FTQ_OK ? cl : res;
    }

    /* Prefill Grouped Path (zero host sync): 3-tier W8A8 -> FP16 MMA -> F32 SIMT per slot */
    const unsigned k_pad32 = (tbl->pc_max + 31u) & ~31u;
    if (k_pad32 < tbl->pc_max) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((flags & FTQ_GEMM_ALLOW_W8A8) != 0u) && (tbl->sm_major >= 8) &&
                           (k_pad32 <= 1048576u) && tbl->any_w8a8_eligible && (n_pairs >= 16u);
    const bool allow_f16_mma = ((flags & FTQ_GEMM_ALLOW_FP16) != 0u) && (tbl->sm_major >= 8) &&
                               tbl->any_fp16_mma_safe && (n_pairs >= 5u);
    const bool need_f16_mma = allow_f16_mma;
    const bool need_simt = true;
    const bool large_slots = (tbl->max_slots > 1024u);
    const uint64_t max_tiles_u64 = std::min<uint64_t>(
        uint64_t(n_pairs),
        uint64_t(n_pairs / 16u) + uint64_t(std::min<uint32_t>(tbl->max_slots, n_pairs)));
    const uint32_t max_tiles = uint32_t(std::max<uint64_t>(1ull, max_tiles_u64));

    size_t meta_aligned = 0u, pids_aligned = 0u, pslots_aligned = 0u, tiles_aligned = 0u, lg_aux_aligned = 0u;
    size_t x_pre_aligned = 0u, qx_aligned = 0u, xsc_aligned = 0u, x16_aligned = 0u;
    size_t f16_sc_aligned = 0u, f16_inv_aligned = 0u, y_rot_aligned = 0u;
    if (!align256_size(8u * sizeof(uint32_t), &meta_aligned) ||
        !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pids_aligned) ||
        !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pslots_aligned) ||
        !align256_size(size_t(max_tiles) * sizeof(MoeTileDesc), &tiles_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    if (large_slots && !align256_size(size_t(tbl->max_slots) * 3u * sizeof(uint32_t), &lg_aux_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    const size_t x_rows_cap = tbl->has_rot_in ? size_t(n_pairs) : (size_t(n_tokens) * size_t(n_x_slots));
    const unsigned x16_stride = tbl->has_rot_in ? tbl->pc_max : tbl->cols;
    if (tbl->has_rot_in && (want_w8a8 || need_simt)) {
        size_t xb = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(tbl->pc_max) * sizeof(float), &xb) ||
            !align256_size(xb, &x_pre_aligned)) return FTQ_E_BAD_SHAPE;
    }
    if (want_w8a8) {
        size_t qxe = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(k_pad32), &qxe) ||
            !align256_size(qxe, &qx_aligned) ||
            !align256_size(x_rows_cap * sizeof(float), &xsc_aligned)) return FTQ_E_BAD_SHAPE;
    }
    if (need_f16_mma) {
        size_t x16e = 0u, f16_sc_b = 0u;
        const size_t n_x_rows_u = size_t(n_tokens) * size_t(n_x_slots);
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(x16_stride) * sizeof(uint16_t), &x16e) ||
            !align256_size(x16e, &x16_aligned) ||
            !ftq_internal::safe_mul_size(n_x_rows_u, sizeof(float), &f16_sc_b) ||
            !align256_size(f16_sc_b, &f16_sc_aligned)) return FTQ_E_BAD_SHAPE;
        f16_inv_aligned = f16_sc_aligned;
    }
    if (tbl->has_rot_out || overlap) {
        size_t yrb = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max) * sizeof(float), &yrb) ||
            !align256_size(yrb, &y_rot_aligned)) return FTQ_E_BAD_SHAPE;
    }

    size_t total_b = 0u;
    size_t parts[] = {meta_aligned, pids_aligned, pslots_aligned, tiles_aligned, lg_aux_aligned,
                      x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned, y_rot_aligned};
    for (size_t sz : parts) {
        if (!ftq_internal::safe_add_size(total_b, sz, &total_b)) return FTQ_E_BAD_SHAPE;
    }
    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_b, stream));
    uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
    uint32_t *d_meta = reinterpret_cast<uint32_t *>(cur); cur += meta_aligned;
    uint32_t *d_bucket_begin = d_meta;
    uint32_t *d_bucket_count = d_meta + 3;
    uint32_t *d_num_valid = d_meta + 6;
    uint32_t *d_pair_ids = reinterpret_cast<uint32_t *>(cur); cur += pids_aligned;
    uint32_t *d_pair_slots = reinterpret_cast<uint32_t *>(cur); cur += pslots_aligned;
    MoeTileDesc *d_tiles = reinterpret_cast<MoeTileDesc *>(cur); cur += tiles_aligned;
    uint32_t *d_lg_aux = lg_aux_aligned ? reinterpret_cast<uint32_t *>(cur) : nullptr; cur += lg_aux_aligned;

    auto enqueue_grp = [&]() -> ftq_status {
        if (!large_slots) {
            moe_plan_tiles_small_kernel<<<1u, 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
                want_w8a8, allow_f16_mma,
                d_pair_ids, d_pair_slots, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
        } else {
            uint32_t *d_cnt = d_lg_aux;
            uint32_t *d_offs = d_lg_aux + tbl->max_slots;
            uint32_t *d_curs = d_lg_aux + size_t(tbl->max_slots) * 2u;
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_cnt, 0, size_t(tbl->max_slots) * sizeof(uint32_t), stream));
            moe_hist_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_cnt);
            moe_scan_emit_large_kernel<<<1u, 1u, 0, stream>>>(
                tbl->max_slots, d_cnt, tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
                want_w8a8, allow_f16_mma, d_offs, d_curs, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
            moe_scatter_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_curs, d_pair_ids, d_pair_slots);
        }
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

        FTQ_RETURN_IF_ERROR(run_moe_grouped_dispatch(
            ctx, tbl, n_pairs, max_tiles, top_k, n_x_slots, n_tokens, overlap,
            d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s,
            want_w8a8, need_f16_mma, need_simt, d_tiles, d_bucket_begin, d_bucket_count,
            d_num_valid, d_pair_ids, d_pair_slots,
            cur, x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned,
            y_rot_aligned, k_pad32, stream));

        if (!skip_missing) {
            moe_zero_skipped_f32_kernel<<<grid(n_pairs), threads, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                d_y, y_slot_s, y_tok_s, tbl->rows);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        return FTQ_OK;
    };
    ftq_status res = enqueue_grp();
    ftq_status cl = free_scratch_async(ctx, tmp_raw, stream);
    return res == FTQ_OK ? cl : res;
}

} // extern "C"
