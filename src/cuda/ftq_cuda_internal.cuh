// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_CUDA_INTERNAL_CUH
#define FTQ_CUDA_INTERNAL_CUH

#include "ftq/ftq_cuda.h"
#include "../core/ftq_internal.hpp"
#include "../internal/ftq_backend_vtable.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>


#define FTQ_RETURN_IF_ERROR(expr) do { ftq_status result_ = (expr); if (result_ != FTQ_OK) return result_; } while (0)
#define FTQ_CUDA_RETURN_IF_ERROR(expr) FTQ_RETURN_IF_ERROR(status(expr))


#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility push(hidden)
#endif

namespace ftq_cuda_internal {

struct BuiltinLutCacheEntry;
struct SplitKPool;

constexpr unsigned threads = 128;
constexpr unsigned full = 0xffffffffu;
/* Single-warp INT32 accumulator safety bound: floor(INT32_MAX / (127 * 127)) & ~31 = 133120. */
constexpr unsigned kMaxMoEW8A8KPad32 = 133120u;

inline ftq_status status(cudaError_t e) {
    if (e == cudaSuccess) return FTQ_OK;
    return e == cudaErrorMemoryAllocation ? FTQ_ERROR_OUT_OF_MEMORY : FTQ_ERROR_BACKEND;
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
        if (n > SIZE_MAX / sizeof(T)) return FTQ_ERROR_OUT_OF_MEMORY;
        return status(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
    }
    ftq_status upload(const T *src, size_t n) {
        FTQ_RETURN_IF_ERROR(alloc(n));
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, n * sizeof(T));
#endif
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

// Coalesced 1-warp-per-tile load and unpack helpers (all 32 warp lanes must reach warp shuffles uniformly).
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

// Compile-time specialized 1-warp-per-tile unpack and vectorized store helpers (all 32 warp lanes must enter shuffles uniformly).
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
template<int NC_STATIC>
static __device__ __forceinline__ void extract_state_pair_warp_t(
    uint32_t w_lane, unsigned nc_dyn, unsigned n_coarse, unsigned j,
    unsigned &s_lo, unsigned &s_hi) {
    if constexpr (NC_STATIC == 32) {
        unsigned r = j >> 3;
        unsigned i = j & 7u;
        uint32_t curr = __shfl_sync(full, w_lane, r);
        uint32_t prev = __shfl_sync(full, w_lane, (r - 1u) & 15u);
        s_lo = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        s_hi = __funnelshift_r(curr, prev, 24u - 4u * i) & 0xffffu;
    } else {
        const unsigned nc = (NC_STATIC > 0) ? unsigned(NC_STATIC) : nc_dyn;
        const unsigned nw = (NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse;
        if constexpr (NC_STATIC == 0) {
            if (nc == 32u) {
                unsigned r = j >> 3;
                unsigned i = j & 7u;
                uint32_t curr = __shfl_sync(full, w_lane, r);
                uint32_t prev = __shfl_sync(full, w_lane, (r - 1u) & 15u);
                s_lo = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
                s_hi = __funnelshift_r(curr, prev, 24u - 4u * i) & 0xffffu;
                return;
            }
        }
        const unsigned end_lo = ((j + 1u) * nc) >> 3;
        const unsigned end_hi = ((j + 2u) * nc) >> 3;
        const unsigned delta = end_hi - end_lo;
        const unsigned wi = (end_hi - 1u) >> 5;
        const unsigned prev_wi = wi ? (wi - 1u) : (nw - 1u);
        const uint32_t hi_w = __shfl_sync(full, w_lane, wi);
        const uint32_t lo_w = __shfl_sync(full, w_lane, prev_wi);
        const unsigned r_hi = (32u - end_hi) & 31u;
        s_hi = __funnelshift_r(hi_w, lo_w, r_hi) & 0xffffu;
        const unsigned r_lo_sum = r_hi + delta;
        s_lo = (r_lo_sum < 32u) ? (__funnelshift_r(hi_w, lo_w, r_lo_sum) & 0xffffu)
                                : ((lo_w >> (r_lo_sum - 32u)) & 0xffffu);
    }
}
struct FineRowWords {
    uint32_t lh_lo;
    uint32_t lh_hi;
    uint32_t two;
    uint32_t one;
};
template<int FB_STATIC, bool BothHalves>
static __device__ __forceinline__ FineRowWords load_fine_row_warp_t(
    FineWarpWords fw, unsigned fb_dyn, unsigned r, bool hi_half = false) {
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    FineRowWords fr{};
    if (fb & 4u) {
        if constexpr (BothHalves) {
            fr.lh_lo = __shfl_sync(full, fw.lh, r);
            fr.lh_hi = __shfl_sync(full, fw.lh, 16u + r);
        } else {
            fr.lh_lo = __shfl_sync(full, fw.lh, hi_half ? (16u + r) : r);
        }
    }
    if (fb & 2u) fr.two = __shfl_sync(full, fw.two, r);
    if (fb & 1u) fr.one = __shfl_sync(full, fw.one, r);
    return fr;
}
template<int FB_STATIC, bool BothHalves>
static __device__ __forceinline__ void unpack_fine_pair_from_row_t(
    FineRowWords fr, unsigned fb_dyn, unsigned i, unsigned &ca, unsigned &cb) {
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    ca = 0u;
    cb = 0u;
    if (fb & 4u) {
        uint32_t lh_r = BothHalves ? ((i < 4u) ? fr.lh_lo : fr.lh_hi) : fr.lh_lo;
        unsigned sh = 8u * (i & 3u);
        ca = (lh_r >> sh) & 15u;
        cb = (lh_r >> (sh + 4u)) & 15u;
    }
    if (fb & 2u) {
        ca |= ((fr.two >> (4u * i)) & 3u) << (fb & 4u);
        cb |= ((fr.two >> (4u * i + 2u)) & 3u) << (fb & 4u);
    }
    if (fb & 1u) {
        ca |= ((fr.one >> (2u * i)) & 1u) << (fb & 6u);
        cb |= ((fr.one >> (2u * i + 1u)) & 1u) << (fb & 6u);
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
// Coalesced 4B-aligned INT8 stores (exchange adjacent pairs across lane ^ 1, emit STG.U32 on even i).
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
static __device__ __forceinline__ void write_value(double *p, double v) { *p = v; }

constexpr double FTQ_INV_SQRT128_F64 = 0x1.6a09e667f3bcdp-4;

/* Non-FTZ IEEE binary32 <-> binary64 conversions (immune to --use_fast_math FTZ). */
static __device__ __forceinline__ double f32_to_f64_ieee(float x) {
    double d;
    asm("cvt.f64.f32 %0, %1;" : "=d"(d) : "f"(x));
    return d;
}
static __device__ __forceinline__ float f64_to_f32_ieee(double d) {
    float f;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(f) : "d"(d));
    return f;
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
static __device__ __forceinline__ unsigned abs_f32_bits(float v) {
    return __float_as_uint(v) & 0x7fffffffu;
}
/* Non-FTZ sign-bit set for tiny-amax sentinel (prevents --use_fast_math cicc folding to abs.ftz/neg.ftz). */
static __device__ __forceinline__ float make_neg_bits_ieee(unsigned abs_bits) {
    unsigned u;
    asm("or.b32 %0, %1, 0x80000000;" : "=r"(u) : "r"(abs_bits));
    float v;
    asm("mov.b32 %0, %1;" : "=f"(v) : "r"(u));
    return v;
}
/* Non-FTZ sign-bit clear (prevents --use_fast_math cicc folding __uint_as_float(u & 0x7fffffffu) to abs.ftz.f32). */
static __device__ __forceinline__ float make_abs_bits_ieee(unsigned u) {
    unsigned a;
    asm("and.b32 %0, %1, 0x7fffffff;" : "=r"(a) : "r"(u));
    float v;
    asm("mov.b32 %0, %1;" : "=f"(v) : "r"(a));
    return v;
}
/* Non-FTZ bitwise max for non-negative finite IEEE-754 floats (preserves subnormals down to 2^-149). */
static __device__ __forceinline__ unsigned max_f32_abs_bits(unsigned cur_bits, float v) {
    unsigned ub = __float_as_uint(v) & 0x7fffffffu;
    return (cur_bits > ub) ? cur_bits : ub;
}
static __device__ __forceinline__ unsigned max_u32_bits(unsigned a, unsigned b) {
    return (a > b) ? a : b;
}
/* Online symmetric INT8 quantization: avoids 127.0f / amax overflow and --use_fast_math FTZ for tiny amax. */
static __device__ __forceinline__ float sym_i8_scale_from_amax(float amax) {
    if ((__float_as_uint(amax) & 0x7fffffffu) < 0x05800000u) {
        return f64_to_f32_ieee(__ddiv_rn(f32_to_f64_ieee(amax), 127.0));
    }
    return __fdiv_rn(amax, 127.0f);
}
static __device__ __forceinline__ int8_t quantize_sym_i8(float v, float amax) {
    const unsigned uamax = __float_as_uint(amax) & 0x7fffffffu;
    if (uamax == 0u) return 0;
    int q;
    if (uamax < 0x05800000u) {
        q = __double2int_rn(__dmul_rn(f32_to_f64_ieee(v), __ddiv_rn(127.0, f32_to_f64_ieee(amax))));
    } else {
        float inv = __fdiv_rn(127.0f, amax);
        q = __float2int_rn(mul_ieee(v, inv));
    }
    return int8_t(max(-127, min(127, q)));
}
template<class Y>
static __device__ __forceinline__ void write_epilogue_value(Y *p, double val_d) {
    if constexpr (std::is_same<Y, double>::value) {
        *p = val_d;
    } else {
        write_value(p, f64_to_f32_ieee(val_d));
    }
}
static __device__ __forceinline__ double shfl_xor_f64(double v, int delta) {
    int lo = __double2loint(v);
    int hi = __double2hiint(v);
    lo = __shfl_xor_sync(full, lo, delta);
    hi = __shfl_xor_sync(full, hi, delta);
    return __hiloint2double(hi, lo);
}
static __device__ __forceinline__ void butterfly_f64(double &a, double &b) {
    double sum = __dadd_rn(a, b);
    double dif = __dsub_rn(a, b);
    a = sum;
    b = dif;
}
static __device__ __forceinline__ void fwht128_warp_unnorm_f64(double a[4], unsigned lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d *= 2) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            double v = shfl_xor_f64(a[k], d);
            a[k] = (lane & unsigned(d)) ? __dsub_rn(v, a[k]) : __dadd_rn(a[k], v);
        }
    }
    butterfly_f64(a[0], a[1]);
    butterfly_f64(a[2], a[3]);
    butterfly_f64(a[0], a[2]);
    butterfly_f64(a[1], a[3]);
}

constexpr unsigned WARPS = 8;
constexpr unsigned gemv_threads = WARPS * 32;

struct FineTables {
    float4 f1_sm4[16];
    float2 f2_sm[16];
    float2 f3_sm[64];
    float2 f4_sm[256];
};
static __device__ __forceinline__ uint32_t pack_pair(float a, float b) {
    return uint32_t(__half_as_ushort(__float2half_rn(a))) |
           (uint32_t(__half_as_ushort(__float2half_rn(b))) << 16);
}
static __device__ __forceinline__ void init_fine_tables(FineTables &ft, unsigned fb, unsigned tid) {
    if ((fb == 1u || fb == 5u) && tid < 16u) {
        ft.f1_sm4[tid] = {
            float(tid & 1u) - 0.5f, float((tid >> 1) & 1u) - 0.5f,
            float((tid >> 2) & 1u) - 0.5f, float(tid >> 3) - 0.5f
        };
    }
    if ((fb == 2u || fb == 6u) && tid < 16u) {
        ft.f2_sm[tid] = {float(tid & 3u) - 1.5f, float(tid >> 2) - 1.5f};
    }
    if (fb == 3u && tid < 64u) {
        ft.f3_sm[tid] = {
            float((tid & 3u) | ((tid >> 2) & 4u)) - 3.5f,
            float(((tid >> 2) & 3u) | ((tid >> 3) & 4u)) - 3.5f
        };
    }
    if (fb >= 4u) {
        ft.f4_sm[tid] = {float(tid & 15u) - 7.5f, float(tid >> 4) - 7.5f};
    }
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
            float2 v = ft.f3_sm[idx];
            f3 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f3));
        }
        low += f3;
        return;
    }
    if (fb & 4) {
        float f4 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = ft.f4_sm[(planes.lo >> (8*i)) & 255];
            f4 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f4));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = ft.f4_sm[(planes.hi >> (8*i)) & 255];
            f4 = fmaf(v.x, x2[i+4].x, fmaf(v.y, x2[i+4].y, f4));
        }
        low += f4;
    }
    if (fb & 2) {
        float f2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 v = ft.f2_sm[(planes.two >> (4*i)) & 15];
            f2 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f2));
        }
        if (fb >= 4) high += f2;
        else low += f2;
    }
    if (fb & 1) {
        float f1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 q = ft.f1_sm4[(planes.one >> (4 * i)) & 15];
            f1 = fmaf(q.x, x2[2*i].x, fmaf(q.y, x2[2*i].y, f1));
            f1 = fmaf(q.z, x2[2*i+1].x, fmaf(q.w, x2[2*i+1].y, f1));
        }
        if (fb == 1) low += f1;
        else high += f1;
    }
}

template<bool FullTile>
static __device__ __forceinline__ void dot_tile(
    const float *x, unsigned valid, const uint32_t *lut, const FineTables &ft,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float &coarse, float &low, float &high, float /*delta*/) {
    float2 x2[8];
    if ((FullTile || valid >= 16u) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4 *v = reinterpret_cast<const float4 *>(x);
        float4 a = v[0], b = v[1], c = v[2], d = v[3];
        x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
        x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
        x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
        x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
    } else {
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            x2[i] = {
                (2u * i < valid) ? x[2u * i] : 0.0f,
                (2u * i + 1u < valid) ? x[2u * i + 1u] : 0.0f
            };
        }
    }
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
            float2 v = ft.f3_sm[idx];
            f3 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f3));
        }
        low += f3;
        return;
    }
    if (fb & 4u) {
        float f4 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = ft.f4_sm[(planes.lo >> (8 * i)) & 255u];
            f4 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f4));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 v = ft.f4_sm[(planes.hi >> (8 * i)) & 255u];
            f4 = fmaf(v.x, x2[i + 4].x, fmaf(v.y, x2[i + 4].y, f4));
        }
        low += f4;
    }
    if (fb & 2u) {
        float f2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 v = ft.f2_sm[(planes.two >> (4 * i)) & 15u];
            f2 = fmaf(v.x, x2[i].x, fmaf(v.y, x2[i].y, f2));
        }
        if (fb >= 4u) high += f2;
        else low += f2;
    }
    if (fb & 1u) {
        float f1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 q = ft.f1_sm4[(planes.one >> (4 * i)) & 15u];
            f1 = fmaf(q.x, x2[2 * i].x, fmaf(q.y, x2[2 * i].y, f1));
            f1 = fmaf(q.z, x2[2 * i + 1].x, fmaf(q.w, x2[2 * i + 1].y, f1));
        }
        if (fb == 1u) low += f1;
        else high += f1;
    }
}

template<int FB_STATIC>
struct FineStorage {
    FineTables ft;
};
template<>
struct FineStorage<0> {
    uint32_t dummy;
};

template<int FB_STATIC, bool FullTile, class X>
static __device__ __forceinline__ void dot_tile_f32lut(
    const X *x, unsigned valid, const float2 *lut_f2, const FineStorage<FB_STATIC> &fs,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float &coarse, float &low, float &high) {
    float2 x2[8];
    if constexpr (std::is_same<X, float>::value) {
        if ((FullTile || valid >= 16u) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const float4 *v = reinterpret_cast<const float4 *>(x);
            float4 a = v[0], b = v[1], c = v[2], d = v[3];
            x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
            x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
            x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
            x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
        } else {
            #pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) {
                x2[i] = {
                    (2u * i < valid) ? x[2u * i] : 0.0f,
                    (2u * i + 1u < valid) ? x[2u * i + 1u] : 0.0f
                };
            }
        }
    } else {
        if (FullTile || (valid >= 16u && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u)) {
            const uint4 *v = reinterpret_cast<const uint4 *>(x);
            uint4 a = v[0], b = v[1];
            x2[0] = __half22float2(as_half2(a.x)); x2[1] = __half22float2(as_half2(a.y));
            x2[2] = __half22float2(as_half2(a.z)); x2[3] = __half22float2(as_half2(a.w));
            x2[4] = __half22float2(as_half2(b.x)); x2[5] = __half22float2(as_half2(b.y));
            x2[6] = __half22float2(as_half2(b.z)); x2[7] = __half22float2(as_half2(b.w));
        } else {
            #pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) {
                __half2 h = __halves2half2(__ushort_as_half(2u * i < valid ? x[2u * i] : 0),
                                           __ushort_as_half(2u * i + 1u < valid ? x[2u * i + 1u] : 0));
                x2[i] = __half22float2(h);
            }
        }
    }
    float c0 = 0.0f, c1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        uint32_t h0 = states[i] * 0x61C88647u;
        float2 v0 = lut_f2[(h0 >> w.lut_shift) & w.lut_mask];
        float v0x = __uint_as_float(__float_as_uint(v0.x) ^ ((h0 & 0x8000u) << 16));
        float v0y = __uint_as_float(__float_as_uint(v0.y) ^ (h0 & 0x80000000u));
        c0 = fmaf(v0x, x2[i].x, fmaf(v0y, x2[i].y, c0));

        uint32_t h1 = states[i + 1] * 0x61C88647u;
        float2 v1 = lut_f2[(h1 >> w.lut_shift) & w.lut_mask];
        float v1x = __uint_as_float(__float_as_uint(v1.x) ^ ((h1 & 0x8000u) << 16));
        float v1y = __uint_as_float(__float_as_uint(v1.y) ^ (h1 & 0x80000000u));
        c1 = fmaf(v1x, x2[i + 1].x, fmaf(v1y, x2[i + 1].y, c1));
    }
    coarse += c0 + c1;
    if constexpr (FB_STATIC != 0) {
        const FineTables &ft = fs.ft;
        if (fb == 3u) {
            float f3a = 0.0f, f3b = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                unsigned idx0 = ((planes.two >> (4 * i)) & 15u) | (((planes.one >> (2 * i)) & 3u) << 4);
                float2 v0 = ft.f3_sm[idx0];
                f3a = fmaf(v0.x, x2[i].x, fmaf(v0.y, x2[i].y, f3a));
                unsigned idx1 = ((planes.two >> (4 * (i + 1))) & 15u) | (((planes.one >> (2 * (i + 1))) & 3u) << 4);
                float2 v1 = ft.f3_sm[idx1];
                f3b = fmaf(v1.x, x2[i + 1].x, fmaf(v1.y, x2[i + 1].y, f3b));
            }
            low += f3a + f3b;
            return;
        }
        if (fb & 4u) {
            float f4a = 0.0f, f4b = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 v0 = ft.f4_sm[(planes.lo >> (8 * i)) & 255u];
                f4a = fmaf(v0.x, x2[i].x, fmaf(v0.y, x2[i].y, f4a));
                float2 v1 = ft.f4_sm[(planes.hi >> (8 * i)) & 255u];
                f4b = fmaf(v1.x, x2[i + 4].x, fmaf(v1.y, x2[i + 4].y, f4b));
            }
            low += f4a + f4b;
        }
        if (fb & 2u) {
            float f2a = 0.0f, f2b = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                float2 v0 = ft.f2_sm[(planes.two >> (4 * i)) & 15u];
                f2a = fmaf(v0.x, x2[i].x, fmaf(v0.y, x2[i].y, f2a));
                float2 v1 = ft.f2_sm[(planes.two >> (4 * (i + 1))) & 15u];
                f2b = fmaf(v1.x, x2[i + 1].x, fmaf(v1.y, x2[i + 1].y, f2b));
            }
            if (fb >= 4u) high += f2a + f2b;
            else low += f2a + f2b;
        }
        if (fb & 1u) {
            float f1a = 0.0f, f1b = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; i += 2) {
                float4 q0 = ft.f1_sm4[(planes.one >> (4 * i)) & 15u];
                f1a = fmaf(q0.x, x2[2 * i].x, fmaf(q0.y, x2[2 * i].y, f1a));
                f1a = fmaf(q0.z, x2[2 * i + 1].x, fmaf(q0.w, x2[2 * i + 1].y, f1a));
                float4 q1 = ft.f1_sm4[(planes.one >> (4 * (i + 1))) & 15u];
                f1b = fmaf(q1.x, x2[2 * i + 2].x, fmaf(q1.y, x2[2 * i + 2].y, f1b));
                f1b = fmaf(q1.z, x2[2 * i + 3].x, fmaf(q1.w, x2[2 * i + 3].y, f1b));
            }
            if (fb == 1u) low += f1a + f1b;
            else high += f1a + f1b;
        }
    }
}

struct FineTablesH2 {
    uint32_t f1_h2[4];
    uint32_t f2_h2[16];
    uint32_t f3_h2[64];
    uint32_t f4_h2[256];
};
template<int FB_STATIC>
struct FineStorageH2 {
    FineTablesH2 ft;
};
template<>
struct FineStorageH2<0> {
    uint32_t dummy;
};

static __device__ __forceinline__ void init_fine_tables_h2(
    FineTablesH2 &ft, unsigned fb, unsigned tid, float scale = 1.0f) {
    if ((fb & 1u) && fb != 3u) {
        for (unsigned i = tid; i < 4u; i += blockDim.x) {
            ft.f1_h2[i] = pack_pair((float(i & 1u) - 0.5f) * scale, (float(i >> 1) - 0.5f) * scale);
        }
    }
    if ((fb & 2u) && fb != 3u) {
        for (unsigned i = tid; i < 16u; i += blockDim.x) {
            ft.f2_h2[i] = pack_pair((float(i & 3u) - 1.5f) * scale, (float(i >> 2) - 1.5f) * scale);
        }
    }
    if (fb == 3u) {
        for (unsigned i = tid; i < 64u; i += blockDim.x) {
            ft.f3_h2[i] = pack_pair(
                (float((i & 3u) | ((i >> 2) & 4u)) - 3.5f) * scale,
                (float(((i >> 2) & 3u) | ((i >> 3) & 4u)) - 3.5f) * scale);
        }
    }
    if (fb & 4u) {
        for (unsigned i = tid; i < 256u; i += blockDim.x) {
            ft.f4_h2[i] = pack_pair((float(i & 15u) - 7.5f) * scale, (float(i >> 4) - 7.5f) * scale);
        }
    }
}

template<int BitPos>
static __device__ __forceinline__ float extract_u4_16(uint32_t w) {
    if constexpr (BitPos <= 19) {
        return __uint_as_float(0x41800000u | ((w << (19 - BitPos)) & 0x00780000u));
    } else {
        return __uint_as_float(0x41800000u | ((w >> (BitPos - 19)) & 0x00780000u));
    }
}

template<int BitPos>
static __device__ __forceinline__ float extract_u2_4(uint32_t w) {
    if constexpr (BitPos <= 21) {
        return __uint_as_float(0x40800000u | ((w << (21 - BitPos)) & 0x00600000u));
    } else {
        return __uint_as_float(0x40800000u | ((w >> (BitPos - 21)) & 0x00600000u));
    }
}

template<int BitPos>
static __device__ __forceinline__ float x_sign_bit(float xv, uint32_t inv_bits) {
    return __uint_as_float(__float_as_uint(xv) ^ ((inv_bits << (31 - BitPos)) & 0x80000000u));
}

template<int... Is>
static __device__ __forceinline__ void accumulate_f4_pairs(
    uint32_t word, const float2 *x2, float &f4a, float &f4b, std::integer_sequence<int, Is...>) {
    ((f4a = fmaf(extract_u4_16<8 * Is>(word), x2[Is].x, f4a),
      f4b = fmaf(extract_u4_16<8 * Is + 4>(word), x2[Is].y, f4b)), ...);
}

template<int... Is>
static __device__ __forceinline__ void accumulate_f2_pairs(
    uint32_t word, const float2 (&x2)[8], float &f2a, float &f2b, std::integer_sequence<int, Is...>) {
    ((f2a = fmaf(extract_u2_4<4 * Is>(word), x2[Is].x, f2a),
      f2b = fmaf(extract_u2_4<4 * Is + 2>(word), x2[Is].y, f2b)), ...);
}

template<int... Is>
static __device__ __forceinline__ void accumulate_f1_pairs(
    uint32_t inv_bits, const float2 (&x2)[8], float &f1a, float &f1b, std::integer_sequence<int, Is...>) {
    ((f1a += x_sign_bit<2 * Is>(x2[Is].x, inv_bits),
      f1b += x_sign_bit<2 * Is + 1>(x2[Is].y, inv_bits)), ...);
}

static __device__ __forceinline__ float tile_sum_x2(const float2 (&x2)[8]) {
    return ((x2[0].x + x2[0].y) + (x2[1].x + x2[1].y)) +
           ((x2[2].x + x2[2].y) + (x2[3].x + x2[3].y)) +
           ((x2[4].x + x2[4].y) + (x2[5].x + x2[5].y)) +
           ((x2[6].x + x2[6].y) + (x2[7].x + x2[7].y));
}

template<int FB_STATIC>
static __device__ __forceinline__ void dot_tile_x2_fast(
    const float2 (&x2)[8], const uint32_t *lut_h2,
    const unsigned (&states)[8], Planes planes, unsigned fb,
    unsigned lut_shift, unsigned lut_mask,
    float &coarse, float &low, float &high,
    bool has_pre_sumx = false, float pre_sumx = 0.0f) {
    float c0 = 0.0f, c1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        uint32_t h0 = states[i] * 0x61C88647u;
        float2 w0 = __half22float2(as_half2(lut_h2[(h0 >> lut_shift) & lut_mask] ^ (h0 & 0x80008000u)));
        c0 = fmaf(w0.x, x2[i].x, fmaf(w0.y, x2[i].y, c0));
        uint32_t h1 = states[i + 1] * 0x61C88647u;
        float2 w1 = __half22float2(as_half2(lut_h2[(h1 >> lut_shift) & lut_mask] ^ (h1 & 0x80008000u)));
        c1 = fmaf(w1.x, x2[i + 1].x, fmaf(w1.y, x2[i + 1].y, c1));
    }
    coarse += c0 + c1;
    if constexpr (FB_STATIC != 0) {
        if (fb == 0u) return;
        const float sum_x = (fb >= 2u) ? (has_pre_sumx ? pre_sumx : tile_sum_x2(x2)) : 0.0f;
        if (fb == 6u) {
            auto u6_64 = [](unsigned u) -> float {
                return __uint_as_float(0x42800000u | (u << 17));
            };
            float f6a = 0.0f, f6b = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned v4a = (planes.lo >> (8 * i)) & 255u;
                const unsigned v2a = (planes.two >> (4 * i)) & 15u;
                const unsigned c6a0 = (v4a & 15u) | ((v2a & 3u) << 4);
                const unsigned c6a1 = (v4a >> 4) | ((v2a & 12u) << 2);
                f6a = fmaf(u6_64(c6a0), x2[i].x, fmaf(u6_64(c6a1), x2[i].y, f6a));
                const unsigned v4b = (planes.hi >> (8 * i)) & 255u;
                const unsigned v2b = (planes.two >> (4 * (i + 4))) & 15u;
                const unsigned c6b0 = (v4b & 15u) | ((v2b & 3u) << 4);
                const unsigned c6b1 = (v4b >> 4) | ((v2b & 12u) << 2);
                f6b = fmaf(u6_64(c6b0), x2[i + 4].x, fmaf(u6_64(c6b1), x2[i + 4].y, f6b));
            }
            low += fmaf(-191.0f, sum_x, 2.0f * (f6a + f6b));
            return;
        }
        if (fb == 3u) {
            auto u3_8 = [](unsigned u) -> float {
                return __uint_as_float(0x41000000u | (u << 20));
            };
            float f3a = 0.0f, f3b = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const unsigned c0a = ((planes.two >> (4 * i)) & 3u) | (((planes.one >> (2 * i)) & 1u) << 2);
                const unsigned c0b = ((planes.two >> (4 * i + 2)) & 3u) | (((planes.one >> (2 * i + 1)) & 1u) << 2);
                f3a = fmaf(u3_8(c0a), x2[i].x, fmaf(u3_8(c0b), x2[i].y, f3a));
                const unsigned c1a = ((planes.two >> (4 * (i + 1))) & 3u) | (((planes.one >> (2 * (i + 1))) & 1u) << 2);
                const unsigned c1b = ((planes.two >> (4 * (i + 1) + 2)) & 3u) | (((planes.one >> (2 * (i + 1) + 1)) & 1u) << 2);
                f3b = fmaf(u3_8(c1a), x2[i + 1].x, fmaf(u3_8(c1b), x2[i + 1].y, f3b));
            }
            low += fmaf(-23.0f, sum_x, 2.0f * (f3a + f3b));
            return;
        }
        if (fb & 4u) {
            float f4a = 0.0f, f4b = 0.0f;
            accumulate_f4_pairs(planes.lo, &x2[0], f4a, f4b, std::integer_sequence<int, 0, 1, 2, 3>{});
            accumulate_f4_pairs(planes.hi, &x2[4], f4a, f4b, std::integer_sequence<int, 0, 1, 2, 3>{});
            low += fmaf(-47.0f, sum_x, 2.0f * (f4a + f4b));
        }
        if (fb & 2u) {
            float f2a = 0.0f, f2b = 0.0f;
            accumulate_f2_pairs(planes.two, x2, f2a, f2b, std::integer_sequence<int, 0, 1, 2, 3, 4, 5, 6, 7>{});
            const float d2 = fmaf(-11.0f, sum_x, 2.0f * (f2a + f2b));
            if (fb >= 4u) high += d2;
            else low += d2;
        }
        if (fb & 1u) {
            float f1a = 0.0f, f1b = 0.0f;
            accumulate_f1_pairs(~planes.one, x2, f1a, f1b, std::integer_sequence<int, 0, 1, 2, 3, 4, 5, 6, 7>{});
            if (fb == 1u) low += f1a + f1b;
            else high += f1a + f1b;
        }
    }
}

template<int FB_STATIC, bool FullTile>
static __device__ __forceinline__ void dot_tile_f32_fast(
    const float *x, unsigned valid, const uint32_t *lut_h2,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float &coarse, float &low, float &high) {
    float2 x2[8];
    if constexpr (FullTile) {
        const float4 *v = reinterpret_cast<const float4 *>(x);
        float4 a = v[0], b = v[1], c = v[2], d = v[3];
        x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
        x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
        x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
        x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
    } else if (valid >= 16u && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4 *v = reinterpret_cast<const float4 *>(x);
        float4 a = v[0], b = v[1], c = v[2], d = v[3];
        x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
        x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
        x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
        x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
    } else {
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            x2[i] = {
                (2u * i < valid) ? x[2u * i] : 0.0f,
                (2u * i + 1u < valid) ? x[2u * i + 1u] : 0.0f
            };
        }
    }
    dot_tile_x2_fast<FB_STATIC>(x2, lut_h2, states, planes, fb, w.lut_shift, w.lut_mask, coarse, low, high);
}

template<int FB_STATIC, bool FullTile, class X>
static __device__ __forceinline__ void dot_tile_h2(
    const X *x, unsigned valid, const uint32_t *lut_h2, const FineStorageH2<FB_STATIC> &fs,
    const unsigned (&states)[8], Planes planes, unsigned fb, Weights w,
    float &coarse, float &low, float &high) {
    float2 x2[8];
    if constexpr (std::is_same<X, float>::value) {
        if ((FullTile || valid >= 16u) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const float4 *v = reinterpret_cast<const float4 *>(x);
            float4 a = v[0], b = v[1], c = v[2], d = v[3];
            x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
            x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
            x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
            x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
        } else {
            #pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) {
                x2[i] = {
                    (2u * i < valid) ? x[2u * i] : 0.0f,
                    (2u * i + 1u < valid) ? x[2u * i + 1u] : 0.0f
                };
            }
        }
    } else {
        if ((FullTile || valid >= 16u) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
            const uint4 *v = reinterpret_cast<const uint4 *>(x);
            uint4 a = v[0], b = v[1];
            x2[0] = __half22float2(as_half2(a.x)); x2[1] = __half22float2(as_half2(a.y));
            x2[2] = __half22float2(as_half2(a.z)); x2[3] = __half22float2(as_half2(a.w));
            x2[4] = __half22float2(as_half2(b.x)); x2[5] = __half22float2(as_half2(b.y));
            x2[6] = __half22float2(as_half2(b.z)); x2[7] = __half22float2(as_half2(b.w));
        } else {
            #pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) {
                __half2 h = __halves2half2(__ushort_as_half(2u * i < valid ? x[2u * i] : 0),
                                           __ushort_as_half(2u * i + 1u < valid ? x[2u * i + 1u] : 0));
                x2[i] = __half22float2(h);
            }
        }
    }
    /* Accumulate in FP32 to avoid intermediate half rounding/overflow before row scaling. */
    float c_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t h = states[i] * 0x61C88647u;
        float2 w2 = __half22float2(as_half2(lut_h2[(h >> w.lut_shift) & w.lut_mask] ^ (h & 0x80008000u)));
        c_sum = fmaf(w2.x, x2[i].x, fmaf(w2.y, x2[i].y, c_sum));
    }
    coarse += c_sum;
    if constexpr (FB_STATIC != 0) {
        if (fb == 3u) {
            float f3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned idx = ((planes.two >> (4 * i)) & 15u) | (((planes.one >> (2 * i)) & 3u) << 4);
                float2 fv = __half22float2(as_half2(fs.ft.f3_h2[idx]));
                f3 = fmaf(fv.x, x2[i].x, fmaf(fv.y, x2[i].y, f3));
            }
            low += f3;
            return;
        }
        if (fb & 4u) {
            float f4 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 va = __half22float2(as_half2(fs.ft.f4_h2[(planes.lo >> (8 * i)) & 255u]));
                float2 vb = __half22float2(as_half2(fs.ft.f4_h2[(planes.hi >> (8 * i)) & 255u]));
                f4 = fmaf(va.x, x2[i].x, fmaf(va.y, x2[i].y, f4));
                f4 = fmaf(vb.x, x2[i + 4].x, fmaf(vb.y, x2[i + 4].y, f4));
            }
            low += f4;
        }
        if (fb & 2u) {
            float f2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 fv = __half22float2(as_half2(fs.ft.f2_h2[(planes.two >> (4 * i)) & 15u]));
                f2 = fmaf(fv.x, x2[i].x, fmaf(fv.y, x2[i].y, f2));
            }
            if (fb >= 4u) high += f2;
            else low += f2;
        }
        if (fb & 1u) {
            float f1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 fv = __half22float2(as_half2(fs.ft.f1_h2[(planes.one >> (2 * i)) & 3u]));
                f1 = fmaf(fv.x, x2[i].x, fmaf(fv.y, x2[i].y, f1));
            }
            if (fb == 1u) low += f1;
            else high += f1;
        }
    }
}

// Half-warp (16-thread) coalesced load using a 4-word sliding window + __funnelshift_r to extract all 8 coarse states;
// for an odd tail tile, the out-of-bounds half-warp loads 0 while still participating in full-mask shuffles.
template<int NC_STATIC, bool FullTile, bool FixedWindow = false>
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
    auto fetch = [&](unsigned idx) -> uint32_t {
        uint32_t lo = __shfl_sync(0xFFFFFFFFu, w_lo, half_base | (idx & 15u));
        if constexpr (NC_STATIC == 0 || NC_STATIC > 32) {
            uint32_t hi = __shfl_sync(0xFFFFFFFFu, w_hi, half_base | (idx & 15u));
            return (idx < 16u) ? lo : hi;
        }
        return lo;
    };
    if constexpr (NC_STATIC == 16 || NC_STATIC == 18 || NC_STATIC == 20 || NC_STATIC == 24) {
        int base_wi_s = (int(end0) - 16) >> 5;
        unsigned idx0 = (base_wi_s < 0) ? (N - 1u) : unsigned(base_wi_s);
        unsigned idx1 = (idx0 + 1u < N) ? (idx0 + 1u) : 0u;
        uint32_t w0 = fetch(idx0);
        uint32_t w1 = fetch(idx1);
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            unsigned end_i = ((8u * r + i + 1u) * nc) >> 3;
            int wi = int((end_i - 1u) >> 5);
            bool step = (wi != base_wi_s);
            uint32_t curr = step ? w1 : w0;
            states[i] = __funnelshift_r(curr, w0, (32u - end_i) & 31u) & 0xffffu;
        }
    } else if constexpr (NC_STATIC == 40 || NC_STATIC == 48 ||
                         (NC_STATIC > 0 && NC_STATIC <= 36 && !(FixedWindow && NC_STATIC == 34))) {
        unsigned wi_min = (end0 - 1u) >> 5;
        unsigned idx0 = wi_min ? (wi_min - 1u) : (N - 1u);
        unsigned idx1 = wi_min;
        unsigned idx2 = (wi_min + 1u < N) ? (wi_min + 1u) : 0u;
        uint32_t w0 = fetch(idx0);
        uint32_t w1 = fetch(idx1);
        uint32_t w2 = fetch(idx2);
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            unsigned end_i = ((8u * r + i + 1u) * nc) >> 3;
            unsigned wi = (end_i - 1u) >> 5;
            bool step = (wi != wi_min);
            uint32_t curr = step ? w2 : w1;
            uint32_t prev = step ? w1 : w0;
            states[i] = __funnelshift_r(curr, prev, (32u - end_i) & 31u) & 0xffffu;
        }
    } else {
        int base_wi_s = (int(end0) - 16) >> 5;
        unsigned idx0 = (base_wi_s < 0) ? (N - 1u) : unsigned(base_wi_s);
        unsigned idx1 = (idx0 + 1u < N) ? (idx0 + 1u) : 0u;
        unsigned idx2 = (idx1 + 1u < N) ? (idx1 + 1u) : 0u;
        uint32_t w0 = fetch(idx0);
        uint32_t w1 = fetch(idx1);
        uint32_t w2 = fetch(idx2);
        if constexpr (FixedWindow && NC_STATIC > 0) {
            // The eight 16-bit states span at most 57 bits. Align their
            // first bit once so every extraction uses a constant shift.
            static_assert(NC_STATIC <= 46);
            const unsigned start = (end0 - 16u) & 31u;
            const uint32_t a = __funnelshift_l(w1, w0, start);
            const uint32_t b = __funnelshift_l(w2, w1, start);
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned end = 16u + (i + 1u) * NC_STATIC / 8u - NC_STATIC / 8u;
                states[i] = (end <= 32u ? a >> (32u - end) : __funnelshift_r(b, a, 64u - end)) & 0xffffu;
            }
        } else {
            #pragma unroll
            for (unsigned i = 0u; i < 8u; ++i) {
                unsigned end_i = ((8u * r + i + 1u) * nc) >> 3;
                int wi = int((end_i - 1u) >> 5);
                unsigned d = unsigned(wi - base_wi_s);
                uint32_t curr = (d == 0u) ? w0 : ((d == 1u) ? w1 : w2);
                uint32_t prev = (d <= 1u) ? w0 : w1;
                states[i] = __funnelshift_r(curr, prev, (32u - end_i) & 31u) & 0xffffu;
            }
        }
    }
}

template<int H2_WARPS, bool UseSm>
struct TileSmStorage {
    __device__ __forceinline__ uint32_t *row(unsigned) { return nullptr; }
};
template<int H2_WARPS>
struct TileSmStorage<H2_WARPS, true> {
    uint32_t buf[H2_WARPS][128];
    __device__ __forceinline__ uint32_t *row(unsigned warp) { return buf[warp]; }
};

template<unsigned LO, unsigned HI>
static __device__ __forceinline__ uint32_t select_bank_val_u32(
    unsigned idx, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    constexpr unsigned B0 = LO >> 5;
    constexpr unsigned B1 = (HI - 1u) >> 5;
    static_assert(B1 - B0 <= 1u, "Interval spans more than 2 32-word banks");
    if constexpr (B0 == B1) {
        if constexpr (B0 == 0u) return s0;
        else if constexpr (B0 == 1u) return s1;
        else if constexpr (B0 == 2u) return s2;
        else return s3;
    } else if constexpr (B0 == 0u) {
        return (idx < 32u) ? s0 : s1;
    } else if constexpr (B0 == 1u) {
        return (idx < 64u) ? s1 : s2;
    } else {
        return (idx < 96u) ? s2 : s3;
    }
}

template<int NC_STATIC, unsigned... Is>
static __device__ __forceinline__ void extract_states_win64_impl(
    uint32_t win_hi, uint32_t win_lo, unsigned (&states)[8], std::integer_sequence<unsigned, Is...>) {
    constexpr unsigned end0_off = unsigned(NC_STATIC) >> 3;
    auto one = [&](auto idx_tag) {
        constexpr unsigned i = decltype(idx_tag)::value;
        constexpr unsigned rel_end = 16u + (((i + 1u) * unsigned(NC_STATIC)) >> 3) - end0_off;
        if constexpr (rel_end == 16u) {
            states[i] = win_hi >> 16;
        } else if constexpr (rel_end < 32u) {
            states[i] = (win_hi >> (32u - rel_end)) & 0xffffu;
        } else if constexpr (rel_end == 32u) {
            states[i] = win_hi & 0xffffu;
        } else {
            states[i] = __funnelshift_r(win_lo, win_hi, 64u - rel_end) & 0xffffu;
        }
    };
    (one(std::integral_constant<unsigned, Is>{}), ...);
}

template<int NC_STATIC>
static __device__ __forceinline__ void extract_states_win64(
    uint32_t w0, uint32_t w1, uint32_t w2, unsigned off, unsigned (&states)[8]) {
    const uint32_t win_hi = __funnelshift_l(w1, w0, off);
    const uint32_t win_lo = __funnelshift_l(w2, w1, off);
    extract_states_win64_impl<NC_STATIC>(win_hi, win_lo, states, std::make_integer_sequence<unsigned, 8u>{});
}

// Single warp-coalesced sweep across two consecutive FullTile tiles via warp-private staging SMEM (or register-only shuffle).
template<int NC_STATIC, int FB_STATIC>
static __device__ __forceinline__ void load_tile_pair_coalesced(
    const uint32_t *base, unsigned first, unsigned lane, unsigned r,
    uint32_t *sm_warp, unsigned (&states)[8], Planes &planes) {
    (void)sm_warp;
    if constexpr (NC_STATIC == 32 && FB_STATIC == 0) {
        planes = Planes{};
        uint32_t curr = (base + size_t(first) * 16u)[lane];
        uint32_t prev = __shfl_sync(full, curr, (lane & 16u) | ((r - 1u) & 15u));
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
        return;
    }
#if __CUDA_ARCH__ == 860
    // Ampere can issue a separate sector-aligned load for each half warp.
    // Fetch the fine plane directly, keeping just the predecessor shuffle.
    if constexpr (NC_STATIC == 32 && (FB_STATIC == 1 || FB_STATIC == 2)) {
        constexpr unsigned words = 16u + 8u * FB_STATIC;
        const uint32_t *tile = base + size_t(first + (lane >> 4)) * words;
        const uint32_t curr = tile[r];
        planes = Planes{};
        if constexpr (FB_STATIC == 1) {
            planes.one = (tile[16u + (r >> 1)] >> ((r & 1u) * 16u)) & 0xffffu;
        } else {
            planes.two = tile[16u + r];
        }
        const uint32_t prev = __shfl_sync(full, curr, (lane & 16u) | ((r - 1u) & 15u));
        #pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
        return;
    }
#endif
    if constexpr (NC_STATIC == 32 && FB_STATIC == 1) {
        const uint32_t *pair_w = base + size_t(first) * 24u;
        const uint32_t v0 = pair_w[lane];
        const uint32_t v1 = (lane < 16u) ? pair_w[32u + lane] : 0u;
        const uint32_t sh_t1_lo = __shfl_sync(full, v0, 24u + (r & 7u));
        const uint32_t sh_t1_hi = __shfl_sync(full, v1, r & 7u);
        const uint32_t curr = (lane < 16u) ? v0 : ((r < 8u) ? sh_t1_lo : sh_t1_hi);
        const uint32_t prev = __shfl_sync(full, curr, (lane & 16u) | ((r - 1u) & 15u));
        const uint32_t ow0 = __shfl_sync(full, v0, 16u + (r >> 1));
        const uint32_t ow1 = __shfl_sync(full, v1, 8u + (r >> 1));
        const uint32_t ow = (lane < 16u) ? ow0 : ow1;
        planes = Planes{};
        planes.one = (r & 1u) ? (ow >> 16) : (ow & 0xffffu);
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
        return;
    }
    if constexpr (NC_STATIC == 32 && FB_STATIC == 2) {
        const uint32_t *pair_w = base + size_t(first) * 32u;
        const uint32_t v0 = pair_w[lane];
        const uint32_t v1 = pair_w[32u + lane];
        const uint32_t v1_lo = __shfl_sync(full, v1, r);
        const uint32_t curr = (lane < 16u) ? v0 : v1_lo;
        const uint32_t prev = __shfl_sync(full, curr, (lane & 16u) | ((r - 1u) & 15u));
        const uint32_t t0_f2 = __shfl_xor_sync(full, v0, 16);
        planes = Planes{};
        planes.two = (lane < 16u) ? t0_f2 : v1;
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
        return;
    }
    if constexpr (NC_STATIC == 32 && FB_STATIC == 4) {
        const uint32_t *pair_w = base + size_t(first) * 48u + lane;
        const uint32_t a = pair_w[0], b = pair_w[32], c = pair_w[64];
        const uint32_t curr = (lane < 16u) ? a : b;
        planes = Planes{};
        planes.lo = __shfl_xor_sync(full, (lane < 16u) ? c : a, 16);
        planes.hi = (lane < 16u) ? b : c;
        const unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
        const uint32_t prev = __shfl_sync(full, curr, prev_lane);
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
        return;
    }
    if constexpr (NC_STATIC == 32 && FB_STATIC == 6) {
        const uint32_t *pair_w = base + size_t(first) * 64u + lane;
        const uint32_t v0 = pair_w[0], v1 = pair_w[32], v2 = pair_w[64], v3 = pair_w[96];
        const uint32_t x02 = __shfl_xor_sync(full, (lane < 16u) ? v2 : v0, 16);
        const uint32_t x13 = __shfl_xor_sync(full, (lane < 16u) ? v3 : v1, 16);
        const uint32_t curr = (lane < 16u) ? v0 : x02;
        planes = Planes{};
        planes.lo  = (lane < 16u) ? x02 : v2;
        planes.hi  = (lane < 16u) ? v1  : x13;
        planes.two = (lane < 16u) ? x13 : v3;
        const uint32_t prev = __shfl_sync(full, curr, (lane & 16u) | ((r - 1u) & 15u));
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
        return;
    }
    if constexpr ((NC_STATIC == 36 || NC_STATIC == 40) && FB_STATIC == 2) {
        constexpr unsigned N = unsigned(NC_STATIC >> 1);
        constexpr unsigned TW = N + 16u;
        const uint32_t *pair_base = base + size_t(first) * TW;
        const uint32_t v0 = pair_base[lane];
        const uint32_t v1 = pair_base[32u + lane];
        const uint32_t v2 = (lane < (2u * TW - 64u)) ? pair_base[64u + lane] : 0u;
        const unsigned f0_lo_lane = (lane < 16u) ? (N + r) : 0u;
        const unsigned f0_hi_lane = (lane < 16u) ? (N + r - 32u) : (TW + N + r - 32u);
        const unsigned f1_hi_lane = TW + N + r - 64u;
        const uint32_t f_v0 = __shfl_sync(full, v0, f0_lo_lane & 31u);
        const uint32_t f_v1 = __shfl_sync(full, v1, f0_hi_lane & 31u);
        const uint32_t f_v2 = __shfl_sync(full, v2, f1_hi_lane & 31u);
        planes = Planes{};
        planes.two = (lane < 16u) ? ((N + r < 32u) ? f_v0 : f_v1) : ((TW + N + r < 64u) ? f_v1 : f_v2);

        constexpr unsigned end0_off = unsigned(NC_STATIC) >> 3;
        const int start0 = int(r * unsigned(NC_STATIC) + end0_off) - 16;
        const int base_wi_s = start0 >> 5;
        const unsigned off = unsigned(start0) & 31u;
        const unsigned idx0 = (base_wi_s < 0) ? (N - 1u) : unsigned(base_wi_s);
        const unsigned idx1 = (idx0 + 1u < N) ? (idx0 + 1u) : 0u;
        const unsigned idx2 = (idx1 + 1u < N) ? (idx1 + 1u) : 0u;
        // t0 coarse [0..N-1] lies in v0; t1 coarse [TW..TW+N-1] lies wholly in v1 (offsets TW-32 .. TW-32+N-1 < 32).
        const unsigned c1_off = TW - 32u;
        auto shf_c = [&](unsigned idx) -> uint32_t {
            const uint32_t c0 = __shfl_sync(full, v0, idx);
            const uint32_t c1 = __shfl_sync(full, v1, c1_off + idx);
            return (lane < 16u) ? c0 : c1;
        };
        extract_states_win64<NC_STATIC>(shf_c(idx0), shf_c(idx1), shf_c(idx2), off, states);
        return;
    }
    constexpr unsigned N = unsigned(NC_STATIC >> 1);
    constexpr unsigned TW = N + 8u * unsigned(FB_STATIC);
    constexpr unsigned TW2 = TW * 2u;
    static_assert(TW2 <= 128u, "Tile pair exceeds register 4-load capacity");
    const uint32_t *pair_base = base + size_t(first) * TW;
    const uint32_t v0 = (TW2 >= 32u || lane < TW2) ? pair_base[lane] : 0u;
    uint32_t v1 = 0u, v2 = 0u, v3 = 0u;
    if constexpr (TW2 > 32u) v1 = (TW2 >= 64u || (32u + lane) < TW2) ? pair_base[32u + lane] : 0u;
    if constexpr (TW2 > 64u) v2 = (TW2 >= 96u || (64u + lane) < TW2) ? pair_base[64u + lane] : 0u;
    if constexpr (TW2 > 96u) v3 = (TW2 >= 128u || (96u + lane) < TW2) ? pair_base[96u + lane] : 0u;

    const bool is_t1 = (lane >= 16u);
    auto fetch_pair = [&](auto t0_lo_tag, auto t0_hi_tag, auto t1_lo_tag, auto t1_hi_tag,
                          unsigned idx0, unsigned idx1) -> uint32_t {
        constexpr unsigned T0_LO = decltype(t0_lo_tag)::value;
        constexpr unsigned T0_HI = decltype(t0_hi_tag)::value;
        constexpr unsigned T1_LO = decltype(t1_lo_tag)::value;
        constexpr unsigned T1_HI = decltype(t1_hi_tag)::value;
        constexpr bool u0_0 = (T0_LO < 32u) && (T0_HI > 0u);
        constexpr bool u0_1 = (T0_LO < 64u) && (T0_HI > 32u);
        constexpr bool u0_2 = (T0_LO < 96u) && (T0_HI > 64u);
        constexpr bool u0_3 = (T0_HI > 96u);
        constexpr bool u1_0 = (T1_LO < 32u) && (T1_HI > 0u);
        constexpr bool u1_1 = (T1_LO < 64u) && (T1_HI > 32u);
        constexpr bool u1_2 = (T1_LO < 96u) && (T1_HI > 64u);
        constexpr bool u1_3 = (T1_HI > 96u);
        uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        if constexpr (u0_0 || u1_0) {
            const unsigned sl = (u0_0 && u1_0) ? ((is_t1 ? idx1 : idx0) & 31u)
                                               : ((u0_0 ? idx0 : idx1) & 31u);
            s0 = __shfl_sync(full, v0, sl);
        }
        if constexpr (TW2 > 32u && (u0_1 || u1_1)) {
            const unsigned sl = (u0_1 && u1_1) ? ((is_t1 ? idx1 : idx0) & 31u)
                                               : ((u0_1 ? idx0 : idx1) & 31u);
            s1 = __shfl_sync(full, v1, sl);
        }
        if constexpr (TW2 > 64u && (u0_2 || u1_2)) {
            const unsigned sl = (u0_2 && u1_2) ? ((is_t1 ? idx1 : idx0) & 31u)
                                               : ((u0_2 ? idx0 : idx1) & 31u);
            s2 = __shfl_sync(full, v2, sl);
        }
        if constexpr (TW2 > 96u && (u0_3 || u1_3)) {
            const unsigned sl = (u0_3 && u1_3) ? ((is_t1 ? idx1 : idx0) & 31u)
                                               : ((u0_3 ? idx0 : idx1) & 31u);
            s3 = __shfl_sync(full, v3, sl);
        }
        const uint32_t r0 = select_bank_val_u32<T0_LO, T0_HI>(idx0, s0, s1, s2, s3);
        const uint32_t r1 = select_bank_val_u32<T1_LO, T1_HI>(idx1, s0, s1, s2, s3);
        return is_t1 ? r1 : r0;
    };
    auto fetch_t1 = [&](auto t1_lo_tag, auto t1_hi_tag, unsigned idx1) -> uint32_t {
        constexpr unsigned T1_LO = decltype(t1_lo_tag)::value;
        constexpr unsigned T1_HI = decltype(t1_hi_tag)::value;
        constexpr unsigned B0 = T1_LO >> 5;
        constexpr unsigned B1 = (T1_HI - 1u) >> 5;
        static_assert(B1 - B0 <= 1u, "T1 interval spans more than 2 banks");
        auto bank_v = [&](unsigned b) -> uint32_t {
            if (b == 0u) return __shfl_sync(full, v0, idx1 & 31u);
            if (b == 1u) return __shfl_sync(full, v1, idx1 & 31u);
            if (b == 2u) return __shfl_sync(full, v2, idx1 & 31u);
            return __shfl_sync(full, v3, idx1 & 31u);
        };
        if constexpr (B0 == B1) {
            return bank_v(B0);
        } else {
            const uint32_t a = bank_v(B0);
            const uint32_t b = bank_v(B1);
            return (idx1 < 32u * (B0 + 1u)) ? a : b;
        }
    };

    planes = Planes{};
    if constexpr (FB_STATIC != 0) {
        constexpr unsigned F4_0 = N;
        constexpr unsigned F4_1 = TW + N;
        if constexpr ((FB_STATIC & 4) != 0) {
            planes.lo = fetch_pair(
                std::integral_constant<unsigned, F4_0>{}, std::integral_constant<unsigned, F4_0 + 16u>{},
                std::integral_constant<unsigned, F4_1>{}, std::integral_constant<unsigned, F4_1 + 16u>{},
                F4_0 + r, F4_1 + r);
            planes.hi = fetch_pair(
                std::integral_constant<unsigned, F4_0 + 16u>{}, std::integral_constant<unsigned, F4_0 + 32u>{},
                std::integral_constant<unsigned, F4_1 + 16u>{}, std::integral_constant<unsigned, F4_1 + 32u>{},
                F4_0 + 16u + r, F4_1 + 16u + r);
        }
        constexpr unsigned F2_0 = F4_0 + ((FB_STATIC & 4) ? 32u : 0u);
        constexpr unsigned F2_1 = F4_1 + ((FB_STATIC & 4) ? 32u : 0u);
        if constexpr ((FB_STATIC & 2) != 0) {
            planes.two = fetch_pair(
                std::integral_constant<unsigned, F2_0>{}, std::integral_constant<unsigned, F2_0 + 16u>{},
                std::integral_constant<unsigned, F2_1>{}, std::integral_constant<unsigned, F2_1 + 16u>{},
                F2_0 + r, F2_1 + r);
        }
        constexpr unsigned F1_0 = F2_0 + ((FB_STATIC & 2) ? 16u : 0u);
        constexpr unsigned F1_1 = F2_1 + ((FB_STATIC & 2) ? 16u : 0u);
        if constexpr ((FB_STATIC & 1) != 0) {
            const uint32_t ow = fetch_pair(
                std::integral_constant<unsigned, F1_0>{}, std::integral_constant<unsigned, F1_0 + 8u>{},
                std::integral_constant<unsigned, F1_1>{}, std::integral_constant<unsigned, F1_1 + 8u>{},
                F1_0 + (r >> 1), F1_1 + (r >> 1));
            planes.one = (r & 1u) ? (ow >> 16) : (ow & 0xffffu);
        }
    }
    if constexpr (NC_STATIC == 32) {
        const uint32_t c1 = fetch_t1(
            std::integral_constant<unsigned, TW>{}, std::integral_constant<unsigned, TW + 16u>{},
            TW + r);
        const uint32_t curr = is_t1 ? c1 : v0;
        const uint32_t prev = __shfl_sync(full, curr, (lane & 16u) | ((r - 1u) & 15u));
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
        }
    } else {
        constexpr unsigned end0_off = unsigned(NC_STATIC) >> 3;
        const int start0 = int(r * unsigned(NC_STATIC) + end0_off) - 16;
        const int base_wi_s = start0 >> 5;
        const unsigned off = unsigned(start0) & 31u;
        const unsigned idx0 = (base_wi_s < 0) ? (N - 1u) : unsigned(base_wi_s);
        const unsigned idx1 = (idx0 + 1u < N) ? (idx0 + 1u) : 0u;
        auto fp_c = [&](unsigned c_idx) -> uint32_t {
            return fetch_pair(
                std::integral_constant<unsigned, 0u>{}, std::integral_constant<unsigned, N>{},
                std::integral_constant<unsigned, TW>{}, std::integral_constant<unsigned, TW + N>{},
                c_idx, TW + c_idx);
        };
        const uint32_t w0 = fp_c(idx0);
        const uint32_t w1 = fp_c(idx1);
        uint32_t w2 = 0u;
        if constexpr (NC_STATIC != 16 && NC_STATIC != 18 && NC_STATIC != 24) {
            const unsigned idx2 = (idx1 + 1u < N) ? (idx1 + 1u) : 0u;
            w2 = fp_c(idx2);
        }
        extract_states_win64<NC_STATIC>(w0, w1, w2, off, states);
    }
}

// Decode and reconstruct a full 16-col weight tile (FP32) once to amortize LUT/bit-unpack overhead across multi-token fused GEMM.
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
            float2 fv = ft.f3_sm[idx];
            w2[i].x = fmaf(delta, fv.x, w2[i].x);
            w2[i].y = fmaf(delta, fv.y, w2[i].y);
        }
        return;
    }
    if (fb & 4u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = ft.f4_sm[(planes.lo >> (8 * i)) & 255u];
            w2[i].x = fmaf(delta, fv.x, w2[i].x);
            w2[i].y = fmaf(delta, fv.y, w2[i].y);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = ft.f4_sm[(planes.hi >> (8 * i)) & 255u];
            w2[i + 4].x = fmaf(delta, fv.x, w2[i + 4].x);
            w2[i + 4].y = fmaf(delta, fv.y, w2[i + 4].y);
        }
    }
    if (fb & 2u) {
        float sc = (fb >= 4u) ? (16.0f * delta) : delta;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 fv = ft.f2_sm[(planes.two >> (4 * i)) & 15u];
            w2[i].x = fmaf(sc, fv.x, w2[i].x);
            w2[i].y = fmaf(sc, fv.y, w2[i].y);
        }
    }
    if (fb & 1u) {
        float sc = (fb == 1u) ? delta : ((fb >= 4u) ? (16.0f * delta) : (4.0f * delta));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 q = ft.f1_sm4[(planes.one >> (4 * i)) & 15u];
            w2[2 * i].x = fmaf(sc, q.x, w2[2 * i].x);
            w2[2 * i].y = fmaf(sc, q.y, w2[2 * i].y);
            w2[2 * i + 1].x = fmaf(sc, q.z, w2[2 * i + 1].x);
            w2[2 * i + 1].y = fmaf(sc, q.w, w2[2 * i + 1].y);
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

static __device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t &d0, uint32_t &d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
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

template<int FB_STATIC>
static __device__ __forceinline__ uint32_t decode_mma_a_pair_h2_fast(
    const uint32_t *lut_sm, unsigned s, FineRowWords fr, unsigned fb,
    unsigned i, unsigned lut_shift, unsigned lut_mask,
    __half2 delta_h2, __half2 bias_h2) {
    uint32_t h = s * 0x61C88647u;
    uint32_t raw = lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
    if constexpr (FB_STATIC == 0) {
        return raw;
    } else {
        if (fb == 0u) return raw;
        unsigned ca = 0u, cb = 0u;
        unpack_fine_pair_from_row_t<FB_STATIC, true>(fr, fb, i, ca, cb);
        __half2 c_h2 = __hsub2(as_half2(0x64006400u | ca | (cb << 16)), as_half2(0x64006400u));
        __half2 out = __hfma2(c_h2, delta_h2, __hadd2(as_half2(raw), bias_h2));
        return *reinterpret_cast<const uint32_t *>(&out);
    }
}

template<int FB_STATIC>
static __device__ __forceinline__ uint32_t decode_mma_a_pair_h2_lut(
    const uint32_t *lut_sm, const FineStorageH2<FB_STATIC> &fs_h2,
    unsigned s, FineRowWords fr, unsigned fb, unsigned i,
    unsigned lut_shift, unsigned lut_mask,
    __half2 delta_h2, __half2 bias_h2) {
    if constexpr (FB_STATIC == 0) {
        uint32_t h = s * 0x61C88647u;
        return lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
    } else if constexpr (FB_STATIC == 1) {
        uint32_t h = s * 0x61C88647u;
        uint32_t raw = lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        uint32_t fine = fs_h2.ft.f1_h2[(fr.one >> (2u * i)) & 3u];
        __half2 out = __hadd2(as_half2(raw), as_half2(fine));
        return *reinterpret_cast<const uint32_t *>(&out);
    } else if constexpr (FB_STATIC == 2) {
        uint32_t h = s * 0x61C88647u;
        uint32_t raw = lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        uint32_t fine = fs_h2.ft.f2_h2[(fr.two >> (4u * i)) & 15u];
        __half2 out = __hadd2(as_half2(raw), as_half2(fine));
        return *reinterpret_cast<const uint32_t *>(&out);
    } else if constexpr (FB_STATIC == 3) {
        uint32_t h = s * 0x61C88647u;
        uint32_t raw = lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        unsigned idx = ((fr.two >> (4u * i)) & 15u) | (((fr.one >> (2u * i)) & 3u) << 4);
        uint32_t fine = fs_h2.ft.f3_h2[idx];
        __half2 out = __hadd2(as_half2(raw), as_half2(fine));
        return *reinterpret_cast<const uint32_t *>(&out);
    } else if constexpr (FB_STATIC == 4) {
        uint32_t h = s * 0x61C88647u;
        uint32_t raw = lut_sm[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        uint32_t word = (i < 4u) ? fr.lh_lo : fr.lh_hi;
        uint32_t fine = fs_h2.ft.f4_h2[(word >> (8u * (i & 3u))) & 255u];
        __half2 out = __hadd2(as_half2(raw), as_half2(fine));
        return *reinterpret_cast<const uint32_t *>(&out);
    } else {
        return decode_mma_a_pair_h2_fast<FB_STATIC>(
            lut_sm, s, fr, fb, i, lut_shift, lut_mask, delta_h2, bias_h2);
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

template<int FB_STATIC>
static __device__ __forceinline__ uint16_t decode_mma_i8_pair_fast_u16(
    const uint16_t *lut_signed_sm, unsigned s, FineRowWords fr, unsigned fb,
    unsigned i, unsigned lut_shift, unsigned lut_mask,
    int fine_base, int fine_step) {
    uint32_t h = s * 0x61C88647u;
    unsigned idx = (h >> lut_shift) & lut_mask;
    unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
    uint16_t p = lut_signed_sm[(idx << 2) | sg];
    if constexpr (FB_STATIC == 0) {
        return p;
    } else {
        if (fb == 0u) return p;
        unsigned ca = 0u, cb = 0u;
        unpack_fine_pair_from_row_t<FB_STATIC, false>(fr, fb, i, ca, cb);
        int a = int(int8_t(p & 0xFFu)) + fine_base + int(ca) * fine_step;
        int b = int(int8_t(p >> 8)) + fine_base + int(cb) * fine_step;
        a = max(-127, min(127, a));
        b = max(-127, min(127, b));
        return pack_i8x2(a, b);
    }
}

static __device__ __forceinline__ uint32_t pack_i16x2(int a, int b) {
    return uint32_t(uint16_t(int16_t(a))) | (uint32_t(uint16_t(int16_t(b))) << 16);
}

// Element-wise packed int8x4 + two packed int16x2 additions saturated to [-127, 127].
static __device__ __forceinline__ uint32_t add_i8x4_i16x2_sat127(
    uint32_t c_i8x4, uint32_t f_lo_i16x2, uint32_t f_hi_i16x2) {
    int a0 = max(-127, min(127, int(int8_t(c_i8x4 & 0xFFu)) + int(int16_t(f_lo_i16x2 & 0xFFFFu))));
    int a1 = max(-127, min(127, int(int8_t((c_i8x4 >> 8) & 0xFFu)) + int(int16_t(f_lo_i16x2 >> 16))));
    int a2 = max(-127, min(127, int(int8_t((c_i8x4 >> 16) & 0xFFu)) + int(int16_t(f_hi_i16x2 & 0xFFFFu))));
    int a3 = max(-127, min(127, int(int8_t(c_i8x4 >> 24)) + int(int16_t(f_hi_i16x2 >> 16))));
    return uint32_t(uint8_t(int8_t(a0))) |
           (uint32_t(uint8_t(int8_t(a1))) << 8) |
           (uint32_t(uint8_t(int8_t(a2))) << 16) |
           (uint32_t(uint8_t(int8_t(a3))) << 24);
}

template<int FB> struct FineI8Storage { uint32_t unused; };
template<> struct FineI8Storage<1> { uint32_t f1[4]; };
template<> struct FineI8Storage<2> { uint32_t f2[16]; };
template<> struct FineI8Storage<-1> { uint32_t f1[4]; uint32_t f2[16]; };

template<int FB>
static __device__ __forceinline__ void init_fine_i8_lut(
    FineI8Storage<FB> &fi, unsigned fb, int fine_base, int fine_step) {
    if constexpr (FB == 1 || FB < 0) {
        if (fb == 1u) {
            for (unsigned i = threadIdx.x; i < 4u; i += blockDim.x) {
                fi.f1[i] = pack_i16x2(fine_base + int(i & 1u) * fine_step,
                                      fine_base + int(i >> 1) * fine_step);
            }
        }
    }
    if constexpr (FB == 2 || FB < 0) {
        if (fb == 2u) {
            for (unsigned i = threadIdx.x; i < 16u; i += blockDim.x) {
                fi.f2[i] = pack_i16x2(fine_base + int(i & 3u) * fine_step,
                                      fine_base + int(i >> 2) * fine_step);
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC>
static __device__ __forceinline__ void decode_w8_tile_pairs_fast(
    const uint32_t *words, const uint16_t *lut_signed, const FineI8Storage<FB_STATIC> &fi,
    unsigned fb, unsigned lut_shift, unsigned lut_mask, int fine_base, int fine_step,
    unsigned lane, unsigned gid, unsigned t, uint32_t &out0, uint32_t &out1) {
    uint32_t w_lane = 0u;
    FineRowWords fr0{}, fr1{};
    constexpr unsigned N_C = (NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : 0u;
    constexpr unsigned TW = (NC_STATIC > 0 && FB_STATIC >= 0) ? (N_C + 8u * unsigned(FB_STATIC)) : 0u;
    if constexpr (NC_STATIC > 0 && FB_STATIC == 1 && TW <= 32u) {
        uint32_t v0 = (lane < TW) ? words[lane] : 0u;
        w_lane = v0;
        uint32_t f0_w = __shfl_sync(full, v0, N_C + (gid >> 1));
        uint32_t f1_w = __shfl_sync(full, v0, N_C + ((gid + 8u) >> 1));
        const unsigned sh = (gid & 1u) * 16u;
        fr0.one = (f0_w >> sh) & 0xffffu;
        fr1.one = (f1_w >> sh) & 0xffffu;
    } else if constexpr (NC_STATIC > 0 && FB_STATIC == 2 && TW <= 32u) {
        uint32_t v0 = words[lane];
        w_lane = v0;
        fr0.two = __shfl_sync(full, v0, N_C + gid);
        fr1.two = __shfl_sync(full, v0, N_C + 8u + gid);
    } else if constexpr (NC_STATIC > 0 && FB_STATIC == 2 && TW > 32u && TW <= 48u) {
        uint32_t v0 = words[lane];
        uint32_t v1 = (lane < (TW - 32u)) ? words[32u + lane] : 0u;
        w_lane = v0;
        fr0.two = __shfl_sync(full, v0, N_C + gid);
        const unsigned idx1 = N_C + 8u + gid;
        uint32_t a1 = __shfl_sync(full, v0, idx1 & 31u);
        uint32_t b1 = __shfl_sync(full, v1, idx1 & 31u);
        fr1.two = (idx1 < 32u) ? a1 : b1;
    } else {
        w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
        if constexpr (FB_STATIC != 0) {
            FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
            fr0 = load_fine_row_warp_t<FB_STATIC, false>(fw, fb, gid, t >= 2u);
            fr1 = load_fine_row_warp_t<FB_STATIC, false>(fw, fb, gid + 8u, t >= 2u);
        }
    }
    unsigned s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
    extract_state_pair_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + 2u * t, s0_lo, s0_hi);
    extract_state_pair_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + 2u * t, s1_lo, s1_hi);
    if constexpr (FB_STATIC == 1 || FB_STATIC == 2) {
        auto lookup_c = [&](unsigned s) -> uint32_t {
            uint32_t h = s * 0x61C88647u;
            unsigned idx = (h >> lut_shift) & lut_mask;
            unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
            return uint32_t(lut_signed[(idx << 2) | sg]);
        };
        uint32_t c0 = lookup_c(s0_lo) | (lookup_c(s0_hi) << 16);
        uint32_t c1 = lookup_c(s1_lo) | (lookup_c(s1_hi) << 16);
        if constexpr (FB_STATIC == 1) {
            out0 = add_i8x4_i16x2_sat127(c0, fi.f1[(fr0.one >> (4u * t)) & 3u],
                                         fi.f1[(fr0.one >> (4u * t + 2u)) & 3u]);
            out1 = add_i8x4_i16x2_sat127(c1, fi.f1[(fr1.one >> (4u * t)) & 3u],
                                         fi.f1[(fr1.one >> (4u * t + 2u)) & 3u]);
        } else {
            out0 = add_i8x4_i16x2_sat127(c0, fi.f2[(fr0.two >> (8u * t)) & 15u],
                                         fi.f2[(fr0.two >> (8u * t + 4u)) & 15u]);
            out1 = add_i8x4_i16x2_sat127(c1, fi.f2[(fr1.two >> (8u * t)) & 15u],
                                         fi.f2[(fr1.two >> (8u * t + 4u)) & 15u]);
        }
    } else {
        uint16_t p0_lo = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s0_lo, fr0, fb, 2u * t,      lut_shift, lut_mask, fine_base, fine_step);
        uint16_t p0_hi = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s0_hi, fr0, fb, 2u * t + 1u, lut_shift, lut_mask, fine_base, fine_step);
        uint16_t p1_lo = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s1_lo, fr1, fb, 2u * t,      lut_shift, lut_mask, fine_base, fine_step);
        uint16_t p1_hi = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s1_hi, fr1, fb, 2u * t + 1u, lut_shift, lut_mask, fine_base, fine_step);
        out0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
        out1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);
    }
}

// Single 128B warp coalesced load covering two consecutive tiles (tc2, tc2+1) for NC=32, FB=0.
static __device__ __forceinline__ void decode_w8_tile_pair_2x_nc32_fb0(
    const uint32_t *words0, const uint16_t *lut_signed,
    unsigned lut_shift, unsigned lut_mask,
    unsigned lane, unsigned gid, unsigned t,
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
    const uint32_t w_both = words0[lane];
    auto lookup_p = [&](unsigned s) -> uint32_t {
        uint32_t h = s * 0x61C88647u;
        unsigned idx = (h >> lut_shift) & lut_mask;
        unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
        return uint32_t(lut_signed[(idx << 2) | sg]);
    };
    const unsigned sh_lo = 28u - 8u * t;
    const unsigned sh_hi = 24u - 8u * t;
    const unsigned r_prev0 = (gid - 1u) & 15u;
    const uint32_t c0a = __shfl_sync(full, w_both, gid);
    const uint32_t p0a = __shfl_sync(full, w_both, r_prev0);
    const uint32_t c0b = __shfl_sync(full, w_both, gid + 8u);
    const uint32_t p0b = __shfl_sync(full, w_both, gid + 7u);
    a0 = lookup_p(__funnelshift_r(c0a, p0a, sh_lo) & 0xffffu) |
         (lookup_p(__funnelshift_r(c0a, p0a, sh_hi) & 0xffffu) << 16);
    a1 = lookup_p(__funnelshift_r(c0b, p0b, sh_lo) & 0xffffu) |
         (lookup_p(__funnelshift_r(c0b, p0b, sh_hi) & 0xffffu) << 16);

    const uint32_t c1a = __shfl_sync(full, w_both, 16u + gid);
    const uint32_t p1a = __shfl_sync(full, w_both, 16u + r_prev0);
    const uint32_t c1b = __shfl_sync(full, w_both, 24u + gid);
    const uint32_t p1b = __shfl_sync(full, w_both, 23u + gid);
    a2 = lookup_p(__funnelshift_r(c1a, p1a, sh_lo) & 0xffffu) |
         (lookup_p(__funnelshift_r(c1a, p1a, sh_hi) & 0xffffu) << 16);
    a3 = lookup_p(__funnelshift_r(c1b, p1b, sh_lo) & 0xffffu) |
         (lookup_p(__funnelshift_r(c1b, p1b, sh_hi) & 0xffffu) << 16);
}

// Single coalesced warp sweep covering two consecutive tiles (tc2, tc2+1) for any static (NC, FB).
template<int NC_STATIC, int FB_STATIC>
static __device__ __forceinline__ void decode_w8_tile_pair_2x(
    const uint32_t *words0, const uint16_t *lut_signed, const FineI8Storage<FB_STATIC> &fi,
    unsigned fb, unsigned lut_shift, unsigned lut_mask, int fine_base, int fine_step,
    unsigned lane, unsigned gid, unsigned t,
    uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
    if constexpr (NC_STATIC == 32 && FB_STATIC == 0) {
        (void)fi; (void)fb; (void)fine_base; (void)fine_step;
        decode_w8_tile_pair_2x_nc32_fb0(words0, lut_signed, lut_shift, lut_mask, lane, gid, t, a0, a1, a2, a3);
        return;
    } else if constexpr (NC_STATIC > 0 && FB_STATIC >= 0 && FB_STATIC <= 2) {
        constexpr unsigned N_C = unsigned(NC_STATIC >> 1);
        constexpr unsigned TW = N_C + 8u * unsigned(FB_STATIC);
        constexpr unsigned TW2 = TW * 2u;
        static_assert(TW2 <= 96u, "Tile pair exceeds register 3-load capacity");
        const uint32_t v0 = (TW2 >= 32u || lane < TW2) ? words0[lane] : 0u;
        uint32_t v1 = 0u, v2 = 0u;
        if constexpr (TW2 > 32u) {
            v1 = (TW2 >= 64u || (32u + lane) < TW2) ? words0[32u + lane] : 0u;
        }
        if constexpr (TW2 > 64u) {
            v2 = ((64u + lane) < TW2) ? words0[64u + lane] : 0u;
        }
        auto fetch_2x = [&](unsigned idx) -> uint32_t {
            if constexpr (TW2 <= 32u) {
                return __shfl_sync(full, v0, idx & 31u);
            } else if constexpr (TW2 <= 64u) {
                const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                return (idx < 32u) ? r0 : r1;
            } else {
                const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                return (idx < 32u) ? r0 : ((idx < 64u) ? r1 : r2);
            }
        };
        auto lookup_c = [&](unsigned s) -> uint32_t {
            uint32_t h = s * 0x61C88647u;
            unsigned idx = (h >> lut_shift) & lut_mask;
            unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
            return uint32_t(lut_signed[(idx << 2) | sg]);
        };
        auto finish_tile = [&](uint32_t w_lane, unsigned f_base, uint32_t &out0, uint32_t &out1) {
            unsigned s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
            extract_state_pair_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + 2u * t, s0_lo, s0_hi);
            extract_state_pair_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + 2u * t, s1_lo, s1_hi);
            const uint32_t c0 = lookup_c(s0_lo) | (lookup_c(s0_hi) << 16);
            const uint32_t c1 = lookup_c(s1_lo) | (lookup_c(s1_hi) << 16);
            if constexpr (FB_STATIC == 0) {
                (void)f_base;
                out0 = c0;
                out1 = c1;
            } else if constexpr (FB_STATIC == 1) {
                const uint32_t fw0 = fetch_2x(f_base + (gid >> 1));
                const uint32_t fw1 = fetch_2x(f_base + ((gid + 8u) >> 1));
                const unsigned sh = (gid & 1u) * 16u;
                const unsigned fr0_one = (fw0 >> sh) & 0xffffu;
                const unsigned fr1_one = (fw1 >> sh) & 0xffffu;
                out0 = add_i8x4_i16x2_sat127(c0, fi.f1[(fr0_one >> (4u * t)) & 3u],
                                             fi.f1[(fr0_one >> (4u * t + 2u)) & 3u]);
                out1 = add_i8x4_i16x2_sat127(c1, fi.f1[(fr1_one >> (4u * t)) & 3u],
                                             fi.f1[(fr1_one >> (4u * t + 2u)) & 3u]);
            } else {
                const uint32_t fr0_two = fetch_2x(f_base + gid);
                const uint32_t fr1_two = fetch_2x(f_base + 8u + gid);
                out0 = add_i8x4_i16x2_sat127(c0, fi.f2[(fr0_two >> (8u * t)) & 15u],
                                             fi.f2[(fr0_two >> (8u * t + 4u)) & 15u]);
                out1 = add_i8x4_i16x2_sat127(c1, fi.f2[(fr1_two >> (8u * t)) & 15u],
                                             fi.f2[(fr1_two >> (8u * t + 4u)) & 15u]);
            }
        };
        finish_tile(v0, N_C, a0, a1);
        const uint32_t w_lane1 = fetch_2x(min(TW + lane, TW2 - 1u));
        finish_tile(w_lane1, TW + N_C, a2, a3);
    } else {
        constexpr unsigned TW = unsigned((NC_STATIC / 2) + 8 * FB_STATIC);
        decode_w8_tile_pairs_fast<NC_STATIC, FB_STATIC>(words0, lut_signed, fi, fb, lut_shift, lut_mask, fine_base, fine_step, lane, gid, t, a0, a1);
        decode_w8_tile_pairs_fast<NC_STATIC, FB_STATIC>(words0 + TW, lut_signed, fi, fb, lut_shift, lut_mask, fine_base, fine_step, lane, gid, t, a2, a3);
    }
}

/* Non-FTZ, overflow/subnormal-safe W8A8 output scaling: handles extreme or mixed scales in binary64. */
static __device__ __forceinline__ float scale_w8a8_acc(float acc_i32, float ws_raw, float sx) {
    const unsigned uw = __float_as_uint(ws_raw) & 0x7fffffffu;
    const unsigned ux = __float_as_uint(sx) & 0x7fffffffu;
    if ((uw != 0u && uw < 0x05800000u) || (ux != 0u && ux < 0x05800000u) ||
        uw > 0x79800000u || ux > 0x79800000u) {
        double p_scale = __dmul_rn(f32_to_f64_ieee(ws_raw), f32_to_f64_ieee(sx));
        double v_d = __dmul_rn(f32_to_f64_ieee(acc_i32), 0.015625);
        return f64_to_f32_ieee(__dmul_rn(v_d, p_scale));
    }
    const float v = mul_ieee(acc_i32, ftq_internal::FTQ_INT8_DYADIC_SCALE);
    const float aw = fabsf(ws_raw), ax = fabsf(sx);
    if ((aw > 1.0f && ax < 1.0f) || (aw < 1.0f && ax > 1.0f)) {
        return mul_ieee(v, mul_ieee(ws_raw, sx));
    }
    return (aw < 1.0f && ax < 1.0f)
        ? ((aw > ax) ? mul_ieee(mul_ieee(v, ws_raw), sx) : mul_ieee(mul_ieee(v, sx), ws_raw))
        : ((aw > ax) ? mul_ieee(mul_ieee(v, sx), ws_raw) : mul_ieee(mul_ieee(v, ws_raw), sx));
}
static __device__ __forceinline__ float scale_w8a8_acc(float acc_i32, float ws_raw, float sx, float x_post) {
    const unsigned uw = __float_as_uint(ws_raw) & 0x7fffffffu;
    const unsigned ux = __float_as_uint(sx) & 0x7fffffffu;
    const unsigned up = __float_as_uint(x_post) & 0x7fffffffu;
    const bool extreme_one = (uw != 0u && uw < 0x05800000u) || (ux != 0u && ux < 0x05800000u) ||
                             (up != 0u && up < 0x05800000u) ||
                             uw > 0x79800000u || ux > 0x79800000u || up > 0x79800000u;
    bool extreme_prod = false;
    if (ux != 0u && up != 0u) {
        const int prod_exp = int((ux >> 23) & 0xffu) + int((up >> 23) & 0xffu) - 254;
        extreme_prod = (prod_exp < -115 || prod_exp > 115);
    }
    if (extreme_one || extreme_prod) {
        double p_scale = __dmul_rn(f32_to_f64_ieee(ws_raw), __dmul_rn(f32_to_f64_ieee(sx), f32_to_f64_ieee(x_post)));
        double v_d = __dmul_rn(f32_to_f64_ieee(acc_i32), 0.015625);
        return f64_to_f32_ieee(__dmul_rn(v_d, p_scale));
    }
    return scale_w8a8_acc(acc_i32, ws_raw, mul_ieee(sx, x_post));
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
// Coalesced 8B-aligned FP16 stores (exchange adjacent pairs across lane ^ 1, emit STG.E.64 on even i).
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
// Persistent 2D grid (~8 CTAs/SM) to trim outer tile-row tail waves.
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
    (void)frexpf(amax / fminf(safe_limit, 4096.0f), &e);
    if (e < 1) e = 1;
    if (e > 126) e = 126;
    scale_out = ldexpf(1.0f, e);
    inv_out = ldexpf(1.0f, -e);
}

constexpr int builtin_lut_cache_index(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version) {
    if (lut_version != FTQ_LUT_VER_V1) return -1;
    if (lut_kind <= FTQ_LUT_FP16_512) {
        return (lut_id == FTQ_LUT_ID_GAUSS_FIB) ? int(lut_kind) : -1;
    }
    if (lut_kind == FTQ_LUT_E2M1_1024 &&
        lut_id >= FTQ_LUT_ID_GAUSS_FIB && lut_id <= FTQ_LUT_ID_E2M1_P1_ROT_LO) {
        return 4 + int(lut_id - FTQ_LUT_ID_GAUSS_FIB);
    }
    return -1;
}

inline ftq_status validate_custom_lut_host(uint8_t lut_kind, const uint8_t *raw, size_t lb) {
    const size_t expected_lb = ftq_lut_byte_size(lut_kind);
    if (!raw || expected_lb == 0u || lb != expected_lb) return FTQ_ERROR_CORRUPT;
    if (ftq_internal::is_lut_e2m1(lut_kind)) {
        for (size_t i = 0u; i < lb; ++i) {
            if ((raw[i] & 0x88u) != 0u) return FTQ_ERROR_CORRUPT;
        }
        return FTQ_OK;
    }
    if (ftq_internal::is_lut_int8(lut_kind)) {
        const int8_t *p = reinterpret_cast<const int8_t *>(raw);
        for (size_t i = 0u; i < lb; ++i) {
            if (p[i] < 0) return FTQ_ERROR_CORRUPT;
        }
        return FTQ_OK;
    }
    for (size_t i = 0u; i < lb; i += 2u) {
        float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(raw + i));
        if (!std::isfinite(v)) return FTQ_ERROR_CORRUPT;
    }
    return FTQ_OK;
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

static __device__ __forceinline__ int32_t resolve_moe_slot(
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

template<int NC, int FB>
struct RateTag {
    static constexpr int nc = NC;
    static constexpr int fb = FB;
};

template<class... Tags>
struct RateList {};

template<class A, class B>
struct RateListConcat;

template<class... As, class... Bs>
struct RateListConcat<RateList<As...>, RateList<Bs...>> {
    using type = RateList<As..., Bs...>;
};

using Rate14 = RateList<
    RateTag<32, 0>, RateTag<32, 1>, RateTag<32, 2>, RateTag<32, 3>, RateTag<32, 4>, RateTag<32, 5>, RateTag<32, 6>,
    RateTag<40, 0>, RateTag<40, 1>, RateTag<40, 2>, RateTag<40, 3>, RateTag<40, 4>, RateTag<40, 5>, RateTag<44, 0>>;

using Rate6Extra = RateList<
    RateTag<24, 0>, RateTag<28, 0>, RateTag<36, 0>, RateTag<36, 2>, RateTag<38, 1>, RateTag<42, 0>>;

using Rate20 = typename RateListConcat<Rate14, Rate6Extra>::type;

template<class... Tags, class F>
inline bool dispatch_rate_impl(RateList<Tags...>, unsigned nc, unsigned fb, F &&fn) {
    return ((nc == static_cast<unsigned>(Tags::nc) && fb == static_cast<unsigned>(Tags::fb)
                 ? (std::forward<F>(fn)(Tags{}), true)
                 : false) || ...);
}

template<class List, class F>
inline bool dispatch_rate(unsigned nc, unsigned fb, F &&fn) {
    return dispatch_rate_impl(List{}, nc, fb, std::forward<F>(fn));
}

template<class F>
inline void dispatch_lut_bits(bool is_512, F &&fn) {
    if (is_512) {
        std::forward<F>(fn)(std::integral_constant<int, 9>{});
    } else {
        std::forward<F>(fn)(std::integral_constant<int, 10>{});
    }
}

template<class List, class F>
inline bool dispatch_rate_lut(unsigned nc, unsigned fb, bool is_512, F &&fn) {
    return dispatch_rate<List>(nc, fb, [&](auto rate) {
        dispatch_lut_bits(is_512, [&](auto lb) {
            std::forward<F>(fn)(rate, lb);
        });
    });
}

} // namespace ftq_cuda_internal


struct ftq_cuda_ctx {
    int device;
    unsigned sm_count;
    bool mempool_supported = false;
    cudaDeviceProp prop;
    cudaMemPool_t scratch_pool = nullptr;
    std::shared_ptr<ftq_cuda_internal::SplitKPool> splitk_pool;
    std::mutex lut_cache_mtx;
    std::vector<std::shared_ptr<ftq_cuda_internal::BuiltinLutCacheEntry>> builtin_luts;
};

struct ftq_cuda_tensor {
    const ftq_cuda_ctx *owner_ctx = nullptr;
    int device;
    int sm_major = 0;
    ftq_format fmt;
    unsigned pr, pc;
    size_t packed_payload_bytes, readable_payload_bytes, payload_storage_bytes;
    size_t tile_row_pitch_bytes, tile_row_width_bytes;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow = false;
    bool has_actual_i8_overflow = false;
    bool fp16_mma_safe = false;
    float max_abs_w = INFINITY;
    bool has_i8_cache = false;
    ftq_cuda_internal::TileRowRate fixed{};
    ftq_cuda_internal::Buffer<ftq_cuda_internal::TileRowRate> rates;
    ftq_cuda_internal::Buffer<uint8_t> tile_row_i8_grid_eligible;
    ftq_cuda_internal::Buffer<uint8_t> payload, signs_in, signs_out;
    ftq_cuda_internal::Buffer<uint8_t> owned_blob, owned_row_meta;
    std::vector<uint8_t> h_signs_in;
    ftq_cuda_internal::Buffer<float> scales;
    ftq_cuda_internal::Buffer<uint8_t> packed_metadata;
    ftq_cuda_internal::Buffer<float> i8_logical_scales, i8_logical_inv;
    ftq_cuda_internal::Buffer<float> i8_padded_scales, i8_padded_inv;
    /* Effective device pointers (either owned Buffer::p or caller-borrowed device pointers). */
    const uint8_t *payload_ptr;
    const uint8_t *signs_in_ptr;
    const uint8_t *signs_out_ptr;
    const float   *scales_ptr;
    const float2   *precise_ptr = nullptr;
    const uint32_t *lut_h2_ptr = nullptr;
    const uint16_t *lut_i8_u16_ptr = nullptr;
    std::shared_ptr<const ftq_cuda_internal::BuiltinLutCacheEntry> builtin_lut;
    unsigned lut_shift, lut_mask;
    ftq_cuda_internal::Weights view() const {
        return {payload_ptr, rates.p, fixed, precise_ptr, scales_ptr, lut_h2_ptr, lut_i8_u16_ptr, lut_shift, lut_mask, pc, tile_row_pitch_bytes};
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
    bool shared_rot_in = false;
    bool shared_rot_out = false;
    const uint8_t *shared_signs_in = nullptr;
    const uint8_t *shared_signs_out = nullptr;
    bool all_fp16_mma_safe = false;
    bool all_f16_acc_safe = false;
    bool any_fp16_mma_safe = false;
    bool all_w8a8_eligible = false;
    bool any_w8a8_eligible = false;
    bool uniform_fixed = false;
    bool uniform_all_rot_in = false;
    uint8_t uniform_nc = 0u;
    uint8_t uniform_fb = 0u;
    uint8_t uniform_lut_bits = 0u;
    const uint32_t *uniform_lut_h2 = nullptr;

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

struct ftq_cuda_moe_bundle {
    const ftq_cuda_ctx *owner_ctx = nullptr;
    uint32_t mode = FTQ_MOE_TABLE_STATIC;
    uint32_t n_slots = 0u;
    uint32_t n_parts = 0u;
    uint64_t generation = 0u;
    uint64_t cls[FTQ_MAX_BUNDLE_PARTS]{};
    std::unique_ptr<ftq_cuda_moe_table> parts[FTQ_MAX_BUNDLE_PARTS];
};

namespace ftq_cuda_internal {

struct CudaDeviceSpans {
    const uint8_t *host_scales = nullptr;
    const uint8_t *host_lut = nullptr;
    const uint8_t *host_signs_in = nullptr;
    const void *payload = nullptr;
    size_t payload_bytes = 0;
    size_t tile_row_pitch_bytes = 0;
    const void *scales = nullptr;
    size_t scales_bytes = 0;
    const void *row_meta = nullptr;
    size_t row_meta_bytes = 0;
    const void *custom_lut = nullptr;
    size_t custom_lut_bytes = 0;
    const void *signs_in = nullptr;
    size_t signs_in_bytes = 0;
    const void *signs_out = nullptr;
    size_t signs_out_bytes = 0;
};

template<class T>
inline T *cuda_buf_ptr(ftq_buf b) {
    if (b.handle == 0u) return nullptr;
    return reinterpret_cast<T *>(static_cast<uintptr_t>(b.handle) + static_cast<size_t>(b.offset));
}

inline ftq_status check_buf_bytes(ftq_buf b, size_t need_bytes, size_t align = 1u) {
    if (need_bytes == 0u) return FTQ_OK;
    if (b.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    const uintptr_t addr = static_cast<uintptr_t>(b.handle) + static_cast<size_t>(b.offset);
    if (align > 1u && (addr & (align - 1u)) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (b.size != FTQ_BUF_UNSIZED && b.size < need_bytes) return FTQ_ERROR_INVALID_ARG;
    return FTQ_OK;
}

inline ftq_status validate_cuda_cmd(const ::ftq_cuda_ctx *ctx, const ftq_cmd *cmd,
                                    cudaStream_t *out_stream, bool *out_dbg_graph) {
    if (!ctx || !cmd || !out_stream || !out_dbg_graph) return FTQ_ERROR_INVALID_ARG;
    if ((cmd->flags & ~FTQ_CMD_DEBUG_ASSERT_GRAPH) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (cmd->encoder != 0u) return FTQ_ERROR_INVALID_ARG;
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(cmd->stream);
    const bool dbg_graph = (cmd->flags & FTQ_CMD_DEBUG_ASSERT_GRAPH) != 0u;
    (void)ctx;
    if (dbg_graph) {
        if (stream == nullptr) return FTQ_ERROR_CAPTURE_UNSAFE;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap_st);
        if (ce != cudaSuccess) return status(ce);
        if (cap_st == cudaStreamCaptureStatusInvalidated) return FTQ_ERROR_CAPTURE_UNSAFE;
    }
    *out_stream = stream;
    *out_dbg_graph = dbg_graph;
    return FTQ_OK;
}

inline ftq_status resolve_moe_part(const ::ftq_cuda_ctx *ctx, ftq_projection proj,
                                   const ::ftq_cuda_moe_table **out_tbl) {
    if (!ctx || !out_tbl || !proj.table || !proj.table->impl) return FTQ_ERROR_INVALID_ARG;
    const auto *bundle = static_cast<const ::ftq_cuda_moe_bundle *>(proj.table->impl);
    if (bundle->owner_ctx != ctx || proj.part >= bundle->n_parts || !bundle->parts[proj.part]) {
        return FTQ_ERROR_INVALID_ARG;
    }
    *out_tbl = bundle->parts[proj.part].get();
    return FTQ_OK;
}

inline bool tensor_is_w8a8_eligible(const ::ftq_cuda_tensor *w) {
    return (w && w->sm_major >= 8 && w->i8_grid_mode == i8_grid_all_eligible &&
            w->lut_i8_u16_ptr != nullptr && !w->has_actual_i8_overflow);
}

inline ftq_status bind(::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w, DeviceGuard &guard) {
    if (!ctx || !w || w->owner_ctx != ctx || ctx->device != w->device) return FTQ_ERROR_INVALID_ARG;
    return guard.enter(ctx->device);
}

inline ftq_status bind_moe(::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, DeviceGuard &guard) {
    if (!ctx || !tbl || ctx != tbl->owner_ctx || ctx->device != tbl->device) return FTQ_ERROR_INVALID_ARG;
    return guard.enter(ctx->device);
}

inline bool moe_table_is_packed_glu_prefill_eligible(const ::ftq_cuda_moe_table *tbl) {
    if (!tbl || tbl->max_slots == 0u || tbl->pc_max == 0u) return false;
    const unsigned k_pad32 = (tbl->pc_max + 31u) & ~31u;
    return tbl->sm_major >= 8 && !tbl->has_rot_out && tbl->all_w8a8_eligible &&
           tbl->rows >= 32u && (tbl->rows % 32u) == 0u &&
           k_pad32 >= tbl->pc_max && k_pad32 <= kMaxMoEW8A8KPad32;
}

inline bool prefer_fused_rot128_to_i8(unsigned pc, uint32_t batch, unsigned sm_count) {
    // 1-CTA-per-row fused FWHT+INT8 avoids packed_f32 DRAM traffic, but under-utilizes
    // wide GPUs when batch << sm_count and pc >= 8192.
    const unsigned min_wide_batch = (sm_count > 256u) ? sm_count : 256u;
    return (pc <= 5120u && batch >= 64u) || (batch >= min_wide_batch);
}

/* Device-scope acq_rel atomic increment for Split-K partial-sum rendezvous across CTAs. */
static __device__ __forceinline__ unsigned atomic_inc_acq_rel_gpu(uint32_t *addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(addr) : "memory");
    return old;
#else
    __threadfence();
    unsigned old = atomicAdd(addr, 1u);
    __threadfence();
    return old;
#endif
}

// Cross-TU internal helpers implemented in ftq_cuda_context.cu
ftq_status resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                              const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                              uint32_t *out_entries);
bool probe_cpu_decode_uses_fma();
struct SplitKScratch {
    float *partials = nullptr;
    uint32_t *counters = nullptr;
};
ftq_status alloc_scratch_async(::ftq_cuda_ctx *ctx, void **ptr, size_t bytes, cudaStream_t stream);
ftq_status free_scratch_async(::ftq_cuda_ctx *ctx, void *ptr, cudaStream_t stream);
// Returns FTQ_OK with *out_acquired = true when a persistent exclusive slot is ready,
// FTQ_OK with *out_acquired = false when caller should fall back to scratch-free / non-Split-K
// (e.g. active CUDA Graph capture, stream cache limit reached, CUDA < 12 per-thread stream, or OOM),
// or an error status on invalid arguments / invalidated stream capture.
ftq_status try_acquire_splitk_slot(::ftq_cuda_ctx *ctx, unsigned tr_count, unsigned split_k,
                                   unsigned partials_per_tr_sk, SplitKScratch *out,
                                   bool *out_acquired, cudaStream_t stream);
bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &precise, const TileRowRate *rates,
                         unsigned nr, const TileRowRate &fixed,
                         float *out_max_abs_w = nullptr);
#if defined(FTQ_VERIFY_I8_OVERFLOW)
ftq_status probe_actual_i8_overflow(const ::ftq_cuda_tensor &w, bool *out_ovf);
#endif
ftq_status get_builtin_lut_entry(::ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id,
                                 uint16_t lut_version, const BuiltinLutCacheEntry **out_entry);
ftq_status get_builtin_lut_entry_nocapture(::ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id,
                                           uint16_t lut_version, cudaStream_t stream,
                                           const BuiltinLutCacheEntry **out_entry);
ftq_status get_builtin_lut_entry_shared(::ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id,
                                        uint16_t lut_version,
                                        std::shared_ptr<const BuiltinLutCacheEntry> *out_entry);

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
ftq_status launch_fwht_f32_to_i8_rows(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                      unsigned pc, unsigned k_pad32, uint32_t batch,
                                      const uint8_t *signs, int8_t *q_x, float *x_scales,
                                      cudaStream_t stream);
ftq_status launch_fwht_f16_to_i8_rows(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                      unsigned pc, unsigned k_pad32, uint32_t batch,
                                      const uint8_t *signs, int8_t *q_x, float *x_scales,
                                      cudaStream_t stream);
ftq_status launch_f32_to_f16_2d(const float *src, unsigned pc, unsigned rows, unsigned cols,
                                uint16_t *dst, ptrdiff_t dst_stride_elems, cudaStream_t stream);
ftq_status launch_fwht_f16_to_f32_pre(const uint16_t *x, unsigned valid_cols, float *dst_f32,
                                        size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                        cudaStream_t stream);
ftq_status launch_fwht_f32_to_f16_post(const float *out_f32, uint16_t *y_f16, unsigned valid_rows,
                                       size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                       cudaStream_t stream);
ftq_status launch_fwht_f16_pad_copy_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint16_t *dst_f16, unsigned batch, size_t blocks_per_row,
                                              const uint8_t *signs, const float *inv_scales, cudaStream_t stream);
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
ftq_status launch_compute_fp16_row_scales_f16(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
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
ftq_status launch_fwht_f64_to_f32_post_batch(const double *out_f64, float *y_f32, ptrdiff_t ld_y,
                                             unsigned valid_rows, uint32_t batch, size_t blocks_per_row,
                                             const uint8_t *signs, cudaStream_t stream);
ftq_status launch_prep_f32_to_f16_rows(const float *x_f32, ptrdiff_t ld_x, unsigned valid_cols,
                                       uint32_t batch, float safe_limit, uint16_t *x_f16,
                                       float *scales, cudaStream_t stream);
ftq_status launch_convert_f16_to_f32_2d(const uint16_t *src, ptrdiff_t ld_src, unsigned rows,
                                        unsigned cols, float *dst, ptrdiff_t ld_dst,
                                        cudaStream_t stream);
ftq_status launch_convert_f32_to_f16_2d(const float *src, ptrdiff_t ld_src, unsigned rows,
                                        unsigned cols, uint16_t *dst, ptrdiff_t ld_dst,
                                        cudaStream_t stream);
ftq_status launch_beta_add_f32_2d(const float *src, ptrdiff_t ld_src, unsigned rows,
                                  unsigned cols, float beta, float *dst, ptrdiff_t ld_dst,
                                  cudaStream_t stream);
ftq_status launch_beta_add_f16_2d(const float *src, ptrdiff_t ld_src, unsigned rows,
                                  unsigned cols, float beta, uint16_t *dst, ptrdiff_t ld_dst,
                                  cudaStream_t stream);
ftq_status launch_dequant_block_i8_to_f32_2d(const uint8_t *src_bytes, size_t src_row_stride_bytes,
                                             uint32_t block_elems, uint32_t block_bytes,
                                             uint32_t scale_offset, uint32_t data_offset,
                                             unsigned batch, unsigned cols,
                                             float *dst, ptrdiff_t ld_dst, cudaStream_t stream);
ftq_status cuda_fwht128_check(const ::ftq_cuda_ctx *ctx, const ftq_fwht128_op *op,
                             ftq_op_requirements *out_req);
ftq_status cuda_fwht128_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ftq_fwht128_op *op);

// Internal tensor / vtable helpers implemented across CUDA TUs
ftq_status cuda_tensor_create(::ftq_cuda_ctx *ctx, const ftq_tensor *t, ::ftq_cuda_tensor **out);
ftq_status cuda_tensor_from_device_ptrs(::ftq_cuda_ctx *ctx, ftq_format fmt,
                                        const CudaDeviceSpans *spans, bool copy_to_owned,
                                        ::ftq_cuda_tensor **out);
ftq_status cuda_tensor_from_device_blob(::ftq_cuda_ctx *ctx, const void *d_blob, size_t blob_bytes,
                                        const void *host_hdr64, bool verify_crc, bool copy_to_owned, bool mirror,
                                        ::ftq_cuda_tensor **out);
void cuda_tensor_destroy(::ftq_cuda_tensor *w);
void fill_weight_info_cuda(const ::ftq_cuda_tensor *w, uint64_t generation, ftq_weight_info *out);

// Decode & get_rows (ftq_cuda_decode.cu)
ftq_status cuda_decode_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                             const ftq_decode_op *op, ftq_op_requirements *out_req);
ftq_status cuda_decode_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w,
                            const ftq_decode_op *op);
ftq_status cuda_get_rows_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                               const ftq_get_rows_op *op, ftq_op_requirements *out_req);
ftq_status cuda_get_rows_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w,
                              const ftq_get_rows_op *op);

struct CudaScratchArena;

// Quantize act & W8A8 GEMM (ftq_cuda_gemm_i8.cu)
ftq_status cuda_quantize_x_i8_device(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w, uint32_t batch, uint32_t cols,
    const void *d_x, uint32_t x_dtype, ptrdiff_t x_row_stride_bytes,
    int8_t *d_qx, float *d_x_scales, ftq_act_i8_desc *out_act_desc,
    cudaStream_t stream);
ftq_status cuda_gemm_i8_device(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w, uint32_t batch,
    const int8_t *d_qx, const float *d_x_scales, const ftq_act_i8_desc *act,
    float *d_y, ptrdiff_t y_row_stride_bytes, uint32_t prec_flags,
    cudaStream_t stream, CudaScratchArena *arena = nullptr);
ftq_status cuda_quantize_act_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w_rot_ref,
                                   const ftq_quantize_act_op *op, ftq_op_requirements *out_req);
ftq_status cuda_quantize_act_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w_rot_ref,
                                  const ftq_quantize_act_op *op);

// Dense GEMV / GEMM (ftq_cuda_gemm.cu)
ftq_status cuda_gemv_f16_device(::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                                const uint16_t *d_x, uint16_t *d_y, cudaStream_t stream,
                                uint32_t prec_flags = FTQ_PREC_ALLOW_FP16,
                                CudaScratchArena *arena = nullptr);
ftq_status cuda_gemm_f16_device(::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                                uint32_t batch, const uint16_t *d_x, ptrdiff_t x_row_stride_bytes,
                                uint16_t *d_y, ptrdiff_t y_row_stride_bytes,
                                uint32_t prec_flags, cudaStream_t stream,
                                CudaScratchArena *arena = nullptr);
ftq_status cuda_gemm_f32_device(::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                                uint32_t batch, const float *d_x, ptrdiff_t x_row_stride_bytes,
                                float *d_y, ptrdiff_t y_row_stride_bytes,
                                uint32_t prec_flags, cudaStream_t stream,
                                CudaScratchArena *arena = nullptr);

// Fused Epilogue & Linear vtable dispatch (ftq_cuda_gemm_fused.cu)
ftq_status cuda_gemm_f32_device_with_epilogue(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w_up, const ::ftq_cuda_tensor *w_gate,
    uint32_t batch, const float *d_x, ptrdiff_t x_row_stride_bytes,
    float *d_y, ptrdiff_t y_row_stride_bytes, uint32_t prec_flags,
    const ftq_epilogue *epilogue, cudaStream_t stream, CudaScratchArena *arena = nullptr);
ftq_status cuda_moe_gemm_f32_device(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    uint32_t prec_flags, uint32_t moe_flags,
    const int32_t *d_ids, uint64_t ids_slot_stride_bytes, uint64_t ids_token_stride_bytes,
    const int32_t *d_expert_to_slot,
    const float *d_x, uint64_t x_slot_stride_bytes, uint64_t x_token_stride_bytes,
    float *d_y, uint64_t y_slot_stride_bytes, uint64_t y_token_stride_bytes,
    cudaStream_t stream, CudaScratchArena *arena = nullptr);
ftq_status cuda_moe_gemm_f32_device_with_epilogue(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, const ::ftq_cuda_moe_table *tbl_gate,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    uint32_t prec_flags, uint32_t moe_flags,
    const int32_t *d_ids, uint64_t ids_slot_stride_bytes, uint64_t ids_token_stride_bytes,
    const int32_t *d_expert_to_slot,
    const float *d_x, uint64_t x_slot_stride_bytes, uint64_t x_token_stride_bytes,
    float *d_y, uint64_t y_slot_stride_bytes, uint64_t y_token_stride_bytes,
    const ftq_epilogue *epilogue, cudaStream_t stream, CudaScratchArena *arena = nullptr);
ftq_status cuda_moe_gemm_f32_weighted_reduce(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    uint32_t prec_flags, uint32_t moe_flags,
    const int32_t *d_ids, uint64_t ids_slot_stride_bytes, uint64_t ids_token_stride_bytes,
    const int32_t *d_expert_to_slot,
    const float *d_x, uint64_t x_slot_stride_bytes, uint64_t x_token_stride_bytes,
    const float *d_probs, uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    const float *d_residual, uint64_t residual_row_stride_bytes,
    float *d_y, uint64_t y_token_stride_bytes,
    cudaStream_t stream, CudaScratchArena *arena = nullptr);
ftq_status cuda_linear_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                             const ftq_linear_op *op, ftq_op_requirements *out_req);
ftq_status cuda_linear_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w,
                            const ftq_linear_op *op);

// MoE table & MoE dispatch (ftq_cuda_moe_table.cu, ftq_cuda_moe_gemm.cu, ftq_cuda_moe_grouped.cu)
ftq_status cuda_moe_table_create(::ftq_cuda_ctx *ctx, const ftq_moe_table_desc *desc,
                                 ::ftq_cuda_moe_bundle **out_bundle, ftq_moe_table_info *out_info);
ftq_status cuda_moe_table_get_info(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_bundle *bundle,
                                   uint32_t part, ftq_moe_table_info *out_info);
void cuda_moe_table_destroy(::ftq_cuda_ctx *ctx, ::ftq_cuda_moe_bundle *bundle);
ftq_status cuda_moe_routed_check(const ::ftq_cuda_ctx *ctx, ftq_projection proj,
                                 const ftq_moe_routed_op *op, ftq_op_requirements *out_req);
ftq_status cuda_moe_routed_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, ftq_projection proj,
                                const ftq_moe_routed_op *op);
ftq_status cuda_moe_grouped_check(const ::ftq_cuda_ctx *ctx, const ftq_moe_grouped_op *op,
                                  ftq_op_requirements *out_req);
ftq_status cuda_moe_grouped_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ftq_moe_grouped_op *op);

struct CudaScratchArena {
    ::ftq_cuda_ctx *ctx = nullptr;
    cudaStream_t stream = nullptr;
    uint8_t *caller_base = nullptr;
    size_t caller_size = 0u;
    size_t caller_off = 0u;
    bool has_caller = false;
    bool caller_unsized = false;
    std::vector<void *> owned_chunks;

    CudaScratchArena(::ftq_cuda_ctx *c, const ftq_cmd *cmd, cudaStream_t s)
        : ctx(c), stream(s) {
        if (cmd && cmd->scratch.handle != 0u) {
            has_caller = true;
            caller_base = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(cmd->scratch.handle)) +
                          static_cast<size_t>(cmd->scratch.offset);
            caller_unsized = (cmd->scratch.size == FTQ_BUF_UNSIZED);
            caller_size = static_cast<size_t>(cmd->scratch.size);
        }
    }

    ~CudaScratchArena() {
        (void)release();
    }

    ftq_status alloc(size_t bytes, void **out_ptr, size_t align = 256u) {
        if (!out_ptr) return FTQ_ERROR_INVALID_ARG;
        *out_ptr = nullptr;
        if (bytes == 0u) return FTQ_OK;
        if (has_caller) {
            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(caller_base);
            const uintptr_t cur_addr = base_addr + caller_off;
            const uintptr_t mask = align > 1u ? (align - 1u) : 0u;
            const uintptr_t aligned_addr = (cur_addr + mask) & ~mask;
            const size_t aligned_off = static_cast<size_t>(aligned_addr - base_addr);
            size_t next_off = 0u;
            if (!ftq_internal::safe_add_size(aligned_off, bytes, &next_off)) return FTQ_ERROR_SCRATCH_TOO_SMALL;
            if (!caller_unsized && next_off > caller_size) return FTQ_ERROR_SCRATCH_TOO_SMALL;
            caller_off = next_off;
            *out_ptr = reinterpret_cast<void *>(aligned_addr);
            return FTQ_OK;
        }
        void *p = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &p, bytes, stream));
        try {
            owned_chunks.push_back(p);
        } catch (const std::bad_alloc &) {
            (void)free_scratch_async(ctx, p, stream);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        *out_ptr = p;
        return FTQ_OK;
    }

    template<class T>
    ftq_status alloc_typed(size_t count, T **out_ptr, size_t align = 256u) {
        *out_ptr = nullptr;
        if (count == 0u) return FTQ_OK;
        size_t bytes = 0u;
        if (!ftq_internal::safe_mul_size(count, sizeof(T), &bytes)) return FTQ_ERROR_BAD_SHAPE;
        void *p = nullptr;
        FTQ_RETURN_IF_ERROR(alloc(bytes, &p, align));
        *out_ptr = static_cast<T *>(p);
        return FTQ_OK;
    }

    ftq_status release() {
        ftq_status first_err = FTQ_OK;
        for (size_t i = owned_chunks.size(); i > 0u; --i) {
            ftq_status st = free_scratch_async(ctx, owned_chunks[i - 1u], stream);
            if (first_err == FTQ_OK && st != FTQ_OK) first_err = st;
        }
        owned_chunks.clear();
        return first_err;
    }
};

// Cross-TU internal kernel launchers implemented in ftq_cuda_gemm_i8.cu
bool try_launch_gemm_w8a8_bn64_bm64(
    Weights v, unsigned pr, uint32_t batch,
    const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    float *y, ptrdiff_t ld_y, unsigned ny,
    cudaStream_t stream, ftq_status *out_status);

// Cross-TU internal kernel launchers implemented in ftq_cuda_gemm.cu
ftq_status launch_gemm_w8a8_strided(
    Weights v, unsigned pr, uint32_t batch,
    const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    void *y, ptrdiff_t ld_y, unsigned ny, bool y_is_f64, cudaStream_t stream,
    bool force_m1_tile = false);
ftq_status launch_gemm_f16_strided(
    Weights v, unsigned pr, uint32_t batch,
    const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    void *y, ptrdiff_t ld_y, unsigned ny, bool allow_mma, cudaStream_t stream,
    const float *x_scales, size_t x_scale_stride_elems, bool ieee_f64_epilogue, bool y_is_f64,
    bool force_m1_tile = false);
ftq_status launch_gemm_f32_simt_strided(
    Weights v, unsigned pr, uint32_t batch,
    const void *d_x, ptrdiff_t ld_x, unsigned nx, int x_kind, /* 0=f32, 1=i8, 2=f64 */
    void *d_y, ptrdiff_t ld_y, unsigned ny,
    const float *x_scales, size_t x_scale_stride_elems,
    bool acc_f64, bool y_is_f64, cudaStream_t stream);

// Cross-TU internal kernel launchers implemented in ftq_cuda_decode.cu
ftq_status launch_precompute_i8_row_params(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    float *out_scales, float *out_inv, bool fused, uint8_t i8_grid_mode,
    const uint8_t *tile_row_i8_grid_eligible);
ftq_status launch_gemv(Weights v, unsigned pr, const float *x, unsigned nx,
                       float *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count = 0u);
ftq_status launch_gemv(Weights v, unsigned pr, const float *x, unsigned nx,
                       uint16_t *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count = 0u);
ftq_status launch_gemv(Weights v, unsigned pr, const uint16_t *x, unsigned nx,
                       uint16_t *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count = 0u);
ftq_status launch_gemv(Weights v, unsigned pr, const uint16_t *x, unsigned nx,
                       float *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count = 0u);
ftq_status launch_gemm_f16_bm2_strided(
    Weights v, unsigned pr, uint32_t batch,
    const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    void *y, ptrdiff_t ld_y, unsigned ny, int y_kind, cudaStream_t stream,
    const float *x_scales, size_t x_scale_stride_elems, bool ieee_f64_epilogue);

// Cross-TU internal kernel launchers implemented in ftq_cuda_moe_table.cu
void launch_moe_gemv_f32(
    const ::ftq_cuda_moe_table *tbl, unsigned tr_dec, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_x_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *d_y_rot,
    unsigned eff_rows, unsigned eff_cols,
    bool skip_missing, cudaStream_t stream);
void launch_moe_gemv_h2(
    const ::ftq_cuda_moe_table *tbl, unsigned tr_dec, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_x_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *d_y_rot,
    unsigned eff_rows, unsigned eff_cols,
    bool skip_missing, unsigned sm_count, cudaStream_t stream,
    uint32_t pairs_for_occ = 0u);
void launch_moe_fwht_pre_pairs_f32(
    const ::ftq_cuda_moe_table *tbl, uint32_t n_pairs, uint32_t top_k,
    uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, float *d_x_rot,
    cudaStream_t stream);
void launch_moe_fwht_pre_unique_f32(
    const ::ftq_cuda_moe_table *tbl, uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, float *d_x_unique_rot,
    cudaStream_t stream);
void launch_moe_fwht_post_pairs_f32(
    const ::ftq_cuda_moe_table *tbl, uint32_t n_pairs, uint32_t top_k,
    uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const float *d_y_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    bool skip_missing, cudaStream_t stream);

} // namespace ftq_cuda_internal

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility pop
#endif

#endif /* FTQ_CUDA_INTERNAL_CUH */
