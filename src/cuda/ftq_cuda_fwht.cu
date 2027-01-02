// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_splitk.cuh"

using namespace ftq_cuda_internal;

namespace {

// Online per-token symmetric INT8 activation quantization (k_pad32 must be a multiple of 32 with zeroed tail; propagates intra-row NaN to x_scales).
template<class X>
__device__ __forceinline__ void quantize_rows_to_i8_impl(
    const X *x, ptrdiff_t ld_x, unsigned valid_cols, unsigned k_pad32,
    uint32_t batch, int8_t *q_x, float *x_scales) {
    unsigned tid = threadIdx.x;
    unsigned warp = tid >> 5, lane = tid & 31u;
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_mx;
    __shared__ int sm_has_nan;

    auto read_x = [](X v) -> float {
        if constexpr (std::is_same<X, uint16_t>::value) return read_value(v);
        else return v;
    };

    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const X *x_row = x + ptrdiff_t(m) * ld_x;
        unsigned local_mx_bits = 0u;
        bool local_nan = false;
        for (size_t c = tid; c < size_t(valid_cols); c += gemv_threads) {
            float v = read_x(x_row[c]);
            if (isnan(v)) local_nan = true;
            else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        }
        int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();

        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                float mx = __uint_as_float(mx_bits);
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[m] = __uint_as_float(0x7fc00000u);
                    sm_mx = 0.0f;
                } else {
                    float scale = sym_i8_scale_from_amax(mx);
                    x_scales[m] = scale;
                    sm_mx = mx;
                }
            }
        }
        __syncthreads();

        const float amax = sm_has_nan ? 0.0f : sm_mx;
        int8_t *q_row = q_x + size_t(m) * k_pad32;
        for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
            uint32_t packed = 0u;
            if (!sm_has_nan) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    size_t col = c4 + k;
                    int q = 0;
                    if (col < size_t(valid_cols)) {
                        q = int(quantize_sym_i8(read_x(x_row[col]), amax));
                    }
                    packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
                }
            }
            *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
        }
        __syncthreads();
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

// Single-pass fused zero-pad + pre-sign + FWHT-128 + per-row symmetric INT8 quantization.
// UseSmem=true caches rotated FP32 values in dynamic shared memory (pc <= 8192);
// UseSmem=false recomputes the warp-shuffle FWHT from L2 on Pass 2 to avoid DRAM round-trips.
template<class X, bool UseSmem>
__global__ void __launch_bounds__(256) fwht_rot128_to_i8_rows_kernel(
    const X *x, ptrdiff_t ld_x, unsigned valid_cols, unsigned pc, unsigned k_pad32,
    uint32_t batch, const uint8_t *signs, int8_t *q_x, float *x_scales) {
    extern __shared__ float sm_rot[];
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_mx;
    __shared__ int sm_has_nan;
    alignas(4) __shared__ int8_t sm_q[WARPS][128];

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const size_t blocks_per_row = size_t(pc / 128u);

    auto read_x = [](X v) -> float {
        if constexpr (std::is_same<X, uint16_t>::value) return read_value(v);
        else return v;
    };

    auto run_fwht_block = [&](const X *x_row, size_t sb, float (&a)[4]) {
        const size_t col_base = sb * 128u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned i = lane + 32u * unsigned(k);
            const size_t col = col_base + i;
            float v = (col < size_t(valid_cols)) ? read_x(x_row[col]) : 0.0f;
            if (signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) v = -v;
            a[k] = v;
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & unsigned(d)) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            a[k] *= 0.08838834764831844f;
        }
    };

    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const X *x_row = x + ptrdiff_t(m) * ld_x;
        unsigned local_mx_bits = 0u;
        bool local_nan = false;

        for (size_t sb = warp; sb < blocks_per_row; sb += WARPS) {
            float a[4];
            run_fwht_block(x_row, sb, a);
            const size_t col_base = sb * 128u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v = a[k];
                if (isnan(v)) local_nan = true;
                else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
                if constexpr (UseSmem) {
                    sm_rot[col_base + lane + 32u * unsigned(k)] = v;
                }
            }
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        }
        const int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();

        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[m] = __uint_as_float(0x7fc00000u);
                    sm_mx = 0.0f;
                } else {
                    const float mx = __uint_as_float(mx_bits);
                    x_scales[m] = sym_i8_scale_from_amax(mx);
                    sm_mx = mx;
                }
            }
        }
        __syncthreads();

        const int has_nan = sm_has_nan;
        const float amax = has_nan ? 0.0f : sm_mx;
        int8_t *q_row = q_x + size_t(m) * size_t(k_pad32);

        for (size_t sb = warp; sb < blocks_per_row; sb += WARPS) {
            const size_t col_base = sb * 128u;
            if (!has_nan) {
                float a[4];
                if constexpr (UseSmem) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        a[k] = sm_rot[col_base + lane + 32u * unsigned(k)];
                    }
                } else {
                    run_fwht_block(x_row, sb, a);
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sm_q[warp][lane + 32u * unsigned(k)] = quantize_sym_i8(a[k], amax);
                }
                __syncwarp();
                const uint32_t *q_words = reinterpret_cast<const uint32_t *>(sm_q[warp]);
                *reinterpret_cast<uint32_t *>(q_row + col_base + lane * 4u) = q_words[lane];
            } else {
                *reinterpret_cast<uint32_t *>(q_row + col_base + lane * 4u) = 0u;
            }
        }
        for (size_t c4 = size_t(pc) + size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
            *reinterpret_cast<uint32_t *>(q_row + c4) = 0u;
        }
        __syncthreads();
    }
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

// Fused zero-pad + pre-sign + FWHT-128 with a float output to preserve the full rotated input range.
__global__ void fwht_f16_to_f32_pre(const uint16_t *x, unsigned valid_cols, float *dst_f32,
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
            dst_f32[base + i] = a[k] * 0.08838834764831844f;
        }
    }
}

// Fused post-sign + FWHT-128 + logical row crop to FP16, eliminating two kernel launches for rotated GEMV backward.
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

// Magnitudes of binary16 numbers have the same ordering as their unsigned
// bits. A non-finite value outranks all finite values and selects unit scale.
template<unsigned Threads>
__global__ void packed_row_scales(const uint4 *x, unsigned vectors, float limit,
                                  float *scales, float *inv_scales) {
    __shared__ unsigned warp_max[Threads / 32];
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned p = 0;
    for (unsigned i = tid; i < vectors; i += Threads) {
        const uint4 v = x[blockIdx.x * vectors + i];
        constexpr unsigned mask = 0x7fff7fffu;
        const unsigned lo = __vmaxu2(v.x & mask, v.y & mask);
        const unsigned hi = __vmaxu2(v.z & mask, v.w & mask);
        p = __vmaxu2(p, __vmaxu2(lo, hi));
    }
    unsigned peak = max(p & 0xffffu, p >> 16);
    #pragma unroll
    for (int d = 16; d; d >>= 1) peak = max(peak, __shfl_xor_sync(full, peak, d));
    if (!lane) warp_max[warp] = peak;
    __syncthreads();
    if (!warp) {
        peak = lane < Threads / 32 ? warp_max[lane] : 0;
        #pragma unroll
        for (int d = Threads / 64; d; d >>= 1) peak = max(peak, __shfl_xor_sync(full, peak, d));
        if (!lane) {
            const float amax = __half2float(__ushort_as_half(static_cast<unsigned short>(peak)));
            fp16_row_scale_from_amax(amax, limit, scales[blockIdx.x], inv_scales[blockIdx.x]);
        }
    }
}

// Four adjacent input elements per lane. After the first two butterflies,
// exchange half2 pairs across eight columns for the MMA B registers.
__device__ __forceinline__ void rotate_pack_pair(float (&a)[4], uint16_t *dst, unsigned batch,
                                                  unsigned m, unsigned sb, const uint8_t *signs, float inv) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned mask = signs[sb * 16 + lane / 2] >> (4 * (lane & 1));
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] *= (mask >> i) & 1u ? -inv : inv;
    butterfly(a[0], a[1]);
    butterfly(a[2], a[3]);
    butterfly(a[0], a[2]);
    butterfly(a[1], a[3]);
    #pragma unroll
    for (int d = 1; d <= 16; d *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = __shfl_xor_sync(full, a[i], d);
            a[i] = lane & d ? v - a[i] : a[i] + v;
        }
    }
    constexpr float scale = 0.08838834764831844f;
    const auto lo = pack_pair(a[0] * scale, a[1] * scale);
    const auto hi = pack_pair(a[2] * scale, a[3] * scale);
    const auto other = __shfl_xor_sync(full, lane & 2 ? lo : hi, 2);
    const unsigned pair = sb * 4 + lane / 8;
    const unsigned t = (lane & 1) * 2 + ((lane >> 1) & 1);
    reinterpret_cast<uint2 *>(dst)[(pair * batch + m) * 8 + t * 2 + ((lane >> 2) & 1)] =
        lane & 2 ? make_uint2(other, hi) : make_uint2(lo, other);
}

__global__ void pack_two_k_tiles(const uint16_t *x, uint16_t *dst, unsigned batch,
                                 const uint8_t *signs, const float *inv_scales) {
    const unsigned m = blockIdx.y, sb = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const auto *src = x + (m * gridDim.x * 4 + sb) * 128 + lane * 4;
    const float inv = inv_scales[m];
    float a[4];
    if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0) {
        const auto v = *reinterpret_cast<const uint2 *>(src);
        const auto lo = __half22float2(as_half2(v.x)), hi = __half22float2(as_half2(v.y));
        a[0] = lo.x; a[1] = lo.y; a[2] = hi.x; a[3] = hi.y;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = read_value(src[i]);
    }
    rotate_pack_pair(a, dst, batch, m, sb, signs, inv);
}

// Keep one row in registers across the absmax reduction and rotation.
// Every warp computes the same reciprocal so only the output scale needs
// to survive the kernel. A partial last iteration contains whole warps.
template<unsigned K, unsigned Threads>
__global__ void scale_and_pack_pairs(const uint2 *x, uint16_t *dst, unsigned batch,
                                     const uint8_t *signs, float limit, float *scales) {
    static_assert(K % 128 == 0 && Threads % 32 == 0 && Threads <= 1024);
    constexpr unsigned vectors = K / 4;
    constexpr unsigned items = (vectors + Threads - 1) / Threads;
    const unsigned m = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    __shared__ unsigned warp_max[Threads / 32];
    uint2 input[items];
    unsigned p = 0;
    #pragma unroll
    for (unsigned i = 0; i < items; ++i) {
        const unsigned pos = tid + i * Threads;
        const uint2 v = pos < vectors ? x[m * vectors + pos] : make_uint2(0, 0);
        input[i] = v;
        p = __vmaxu2(p, __vmaxu2(v.x & 0x7fff7fffu, v.y & 0x7fff7fffu));
    }
    unsigned peak = max(p & 0xffffu, p >> 16);
    #pragma unroll
    for (int d = 16; d; d >>= 1) peak = max(peak, __shfl_xor_sync(full, peak, d));
    if (!lane) warp_max[warp] = peak;
    __syncthreads();
    peak = lane < Threads / 32 ? warp_max[lane] : 0;
    #pragma unroll
    for (int d = 16; d; d >>= 1) peak = max(peak, __shfl_xor_sync(full, peak, d));
    float scale, inv;
    fp16_row_scale_from_amax(__half2float(__ushort_as_half(static_cast<unsigned short>(peak))), limit, scale, inv);
    if (!tid) scales[m] = scale;
    #pragma unroll
    for (unsigned i = 0; i < items; ++i) {
        const unsigned sb = warp + i * (Threads / 32);
        if (sb >= K / 128) break;
        const auto lo = __half22float2(as_half2(input[i].x));
        const auto hi = __half22float2(as_half2(input[i].y));
        float a[4] = {lo.x, lo.y, hi.x, hi.y};
        rotate_pack_pair(a, dst, batch, m, sb, signs, inv);
    }
}

// Batched rotated GEMM forward/backward helpers supporting arbitrary ld_x / ld_y strides without extra padding/slice launches.
template<bool PackMMA = false, bool Residual = false>
__global__ void fwht_f16_pad_copy_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                            uint16_t *dst_f16, unsigned batch, size_t blocks_per_row,
                                            const uint8_t *signs, const float *inv_scales) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t col_base = sb * 128u;
        const uint16_t *x_row = x + ptrdiff_t(m) * ld_x;
        uint16_t *dst_blk = dst_f16 + b * 128u;
        const float inv = inv_scales[m];
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = (col < valid_cols) ? read_value(x_row[col]) * inv : 0.0f;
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
            uint16_t *out = dst_blk + i;
            if constexpr (PackMMA) {
                // Consecutive lanes of an m16n8k16 warp load both B registers as one uint2.
                const size_t tile = (col_base + i) / 16u;
                const unsigned pos = (i & 6u) * 2u + ((i & 8u) >> 2) + (i & 1u);
                out = dst_f16 + (tile * batch + m) * 16u + pos;
            }
            const float v = a[k] * 0.08838834764831844f;
            write_value(out, v);
            if constexpr (Residual) {
                write_value(out + total_blocks * 128, v - __half2float(__float2half_rn(v)));
            }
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

template<class X>
__global__ void __launch_bounds__(256) compute_fp16_row_scales_kernel(
    const X *x, ptrdiff_t ld_x, unsigned valid_cols, uint32_t batch,
    float safe_limit, float *scales, float *inv_scales) {
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const X *x_row = x + ptrdiff_t(m) * ld_x;
        unsigned local_mx_bits = 0u;
        bool local_nf = false;
        for (size_t c = tid; c < size_t(valid_cols); c += gemv_threads) {
            float v = read_value(x_row[c]);
            if (!isfinite(v)) local_nf = true;
            else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        }
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nan[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nf = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(__uint_as_float(mx_bits), safe_limit, sc, inv);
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

__global__ void __launch_bounds__(256) prep_f32_to_f16_rows_kernel(
    const float *x_f32, ptrdiff_t ld_x, unsigned valid_cols, uint32_t batch,
    float safe_limit, uint16_t *x_f16, float *scales) {
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    __shared__ float sm_inv;
    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const float *x_row = x_f32 + ptrdiff_t(m) * ld_x;
        const bool vec4 = ((valid_cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);
        unsigned local_mx_bits = 0u;
        bool local_nf = false;
        if (vec4) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
            const size_t n4 = valid_cols >> 2;
            for (size_t i = tid; i < n4; i += gemv_threads) {
                float4 v = x4[i];
                if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) local_nf = true;
                else {
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.x);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.y);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.z);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.w);
                }
            }
        } else {
            for (size_t c = tid; c < size_t(valid_cols); c += gemv_threads) {
                float v = x_row[c];
                if (!isfinite(v)) local_nf = true;
                else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        }
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(__uint_as_float(mx_bits), safe_limit, sc, inv);
                scales[m] = sc;
                sm_inv = inv;
            }
        }
        __syncthreads();
        const float inv = sm_inv;
        uint16_t *dst_row = x_f16 + size_t(m) * valid_cols;
        if (vec4 && ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u)) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
            uint2 *dst4 = reinterpret_cast<uint2 *>(dst_row);
            const size_t n4 = valid_cols >> 2;
            for (size_t i = tid; i < n4; i += gemv_threads) {
                float4 v = x4[i];
                dst4[i] = make_uint2(pack_pair(v.x * inv, v.y * inv), pack_pair(v.z * inv, v.w * inv));
            }
        } else {
            for (size_t c = tid; c < size_t(valid_cols); c += gemv_threads) {
                write_value(dst_row + c, x_row[c] * inv);
            }
        }
        if (m + gridDim.x < uint64_t(batch)) __syncthreads();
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

__global__ void fwht_f64_to_f32_post_batch(const double *out_f64, float *y_f32, ptrdiff_t ld_y,
                                           unsigned valid_rows, uint32_t batch, size_t blocks_per_row,
                                           const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t row_base = sb * 128u;
        const double *in_blk = out_f64 + b * 128u;
        float *y_row = y_f32 + ptrdiff_t(m) * ld_y;
        double a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            a[k] = in_blk[i];
        }
        fwht128_warp_unnorm_f64(a, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t row = row_base + i;
            if (row < valid_rows) {
                double val = __dmul_rn(a[k], FTQ_INV_SQRT128_F64);
                bool neg = signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u);
                if (neg) val = -val;
                y_row[row] = f64_to_f32_ieee(val);
            }
        }
    }
}

} // namespace

namespace ftq_cuda_internal {

ftq_status transform_rows(float *p, size_t blocks, size_t pitch, size_t sign_blocks,
                          const uint8_t *signs, bool pre, cudaStream_t stream) {
    return transform<false>(p, blocks, pitch, sign_blocks, signs, pre, stream);
}

ftq_status transform_cols(float *p, size_t blocks, size_t pitch, size_t sign_blocks,
                          const uint8_t *signs, bool pre, cudaStream_t stream) {
    return transform<true>(p, blocks, pitch, sign_blocks, signs, pre, stream);
}

ftq_status launch_convert_f32_to_f16_1d(const float *x, unsigned valid, uint16_t *y,
                                        unsigned n, cudaStream_t stream) {
    convert<<<grid((size_t(n) + threads - 1u) / threads), threads, 0, stream>>>(x, valid, y, n);
    return status(cudaGetLastError());
}

ftq_status launch_quantize_f16_to_i8_rows(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                          unsigned k_pad32, uint32_t batch, int8_t *q_x,
                                          float *x_scales, cudaStream_t stream) {
    quantize_f16_to_i8_rows<<<grid(batch), gemv_threads, 0, stream>>>(
        x, ld_x, valid_cols, k_pad32, batch, q_x, x_scales);
    return status(cudaGetLastError());
}

ftq_status launch_quantize_f32_to_i8_rows(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                          unsigned k_pad32, uint32_t batch, int8_t *q_x,
                                          float *x_scales, cudaStream_t stream) {
    quantize_f32_to_i8_rows<<<grid(batch), gemv_threads, 0, stream>>>(
        x, ld_x, valid_cols, k_pad32, batch, q_x, x_scales);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_to_i8_rows(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                      unsigned pc, unsigned k_pad32, uint32_t batch,
                                      const uint8_t *signs, int8_t *q_x, float *x_scales,
                                      cudaStream_t stream) {
    if (pc <= 8192u) {
        fwht_rot128_to_i8_rows_kernel<float, true><<<grid(batch), gemv_threads, size_t(pc) * sizeof(float), stream>>>(
            x, ld_x, valid_cols, pc, k_pad32, batch, signs, q_x, x_scales);
    } else {
        fwht_rot128_to_i8_rows_kernel<float, false><<<grid(batch), gemv_threads, 0u, stream>>>(
            x, ld_x, valid_cols, pc, k_pad32, batch, signs, q_x, x_scales);
    }
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_to_i8_rows(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                      unsigned pc, unsigned k_pad32, uint32_t batch,
                                      const uint8_t *signs, int8_t *q_x, float *x_scales,
                                      cudaStream_t stream) {
    if (pc <= 8192u) {
        fwht_rot128_to_i8_rows_kernel<uint16_t, true><<<grid(batch), gemv_threads, size_t(pc) * sizeof(float), stream>>>(
            x, ld_x, valid_cols, pc, k_pad32, batch, signs, q_x, x_scales);
    } else {
        fwht_rot128_to_i8_rows_kernel<uint16_t, false><<<grid(batch), gemv_threads, 0u, stream>>>(
            x, ld_x, valid_cols, pc, k_pad32, batch, signs, q_x, x_scales);
    }
    return status(cudaGetLastError());
}

ftq_status launch_f32_to_f16_2d(const float *src, unsigned pc, unsigned rows, unsigned cols,
                                uint16_t *dst, ptrdiff_t dst_stride_elems, cudaStream_t stream) {
    f32_to_f16_2d<<<grid((size_t(rows) * cols + threads - 1u) / threads), threads, 0, stream>>>(
        src, pc, rows, cols, dst, dst_stride_elems);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_to_f32_pre(const uint16_t *x, unsigned valid_cols, float *dst_f32,
                                        size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                        cudaStream_t stream) {
    fwht_f16_to_f32_pre<<<grid((blocks + 3u) / 4u), threads, 0, stream>>>(
        x, valid_cols, dst_f32, blocks, sign_blocks, signs);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_to_f16_post(const float *out_f32, uint16_t *y_f16, unsigned valid_rows,
                                       size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                       cudaStream_t stream) {
    fwht_f32_to_f16_post<<<grid((blocks + 3u) / 4u), threads, 0, stream>>>(
        out_f32, y_f16, valid_rows, blocks, sign_blocks, signs);
    return status(cudaGetLastError());
}

ftq_status launch_splitk_pre(const uint16_t *x, uint16_t *dst, unsigned batch, unsigned cols,
                            const uint8_t *signs, float limit, float *scales, cudaStream_t stream) {
    if ((reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        const auto *vectors = reinterpret_cast<const uint2 *>(x);
        if (cols == 4096) {
            if (batch <= 64)
                scale_and_pack_pairs<4096, 1024><<<batch, 1024, 0, stream>>>(vectors, dst, batch, signs, limit, scales);
            else
                scale_and_pack_pairs<4096, 512><<<batch, 512, 0, stream>>>(vectors, dst, batch, signs, limit, scales);
            return status(cudaGetLastError());
        }
        if (cols == 9728 && batch >= 64 && batch <= 128) {
            scale_and_pack_pairs<9728, 1024><<<batch, 1024, 0, stream>>>(vectors, dst, batch, signs, limit, scales);
            return status(cudaGetLastError());
        }
    }
    float *inv_scales = scales + batch;
    if (splitk_pairs_k(cols) && (reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
        packed_row_scales<256><<<batch, 256, 0, stream>>>(
            reinterpret_cast<const uint4 *>(x), cols / 8, limit, scales, inv_scales);
        FTQ_RETURN_IF_ERROR(status(cudaGetLastError()));
    } else {
        FTQ_RETURN_IF_ERROR(launch_compute_fp16_row_scales_f16(
            x, cols, cols, batch, limit, scales, inv_scales, stream));
    }
    const unsigned blocks = cols / 128;
    if (splitk_pairs_k(cols)) {
        pack_two_k_tiles<<<dim3(blocks / 4, batch), 128, 0, stream>>>(x, dst, batch, signs, inv_scales);
    } else {
        fwht_f16_pad_copy_pre_batch<true><<<batch * blocks / 4, threads, 0, stream>>>(
            x, cols, cols, dst, batch, blocks, signs, inv_scales);
    }
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_residual(const uint16_t *x, ptrdiff_t ld_x, unsigned cols,
                                    uint16_t *dst, unsigned batch, size_t blocks,
                                    const uint8_t *signs, const float *inv, cudaStream_t stream) {
    fwht_f16_pad_copy_pre_batch<false, true><<<grid((batch * blocks + 3) / 4), threads, 0, stream>>>(
        x, ld_x, cols, dst, batch, blocks, signs, inv);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_pad_copy_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint16_t *dst_f16, unsigned batch, size_t blocks_per_row,
                                              const uint8_t *signs, const float *inv_scales, cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        x, ld_x, valid_cols, dst_f16, batch, blocks_per_row, signs, inv_scales);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_to_f32_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                            float *dst_f32, unsigned batch, size_t blocks_per_row,
                                            const uint8_t *signs, cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f16_to_f32_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        x, ld_x, valid_cols, dst_f32, batch, blocks_per_row, signs);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_to_f16_post_batch(const float *out_f32, uint16_t *y_f16, ptrdiff_t ld_y,
                                             unsigned valid_rows, unsigned batch, size_t blocks_per_row,
                                             const uint8_t *signs, cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f32_to_f16_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        out_f32, y_f16, ld_y, valid_rows, batch, blocks_per_row, signs);
    return status(cudaGetLastError());
}

ftq_status launch_convert_2d_f32_to_f16(const float *out_f32, unsigned pr, uint16_t *y_f16,
                                          ptrdiff_t ld_y, unsigned batch, unsigned valid_rows,
                                          cudaStream_t stream) {
    size_t total_out = size_t(batch) * size_t(valid_rows);
    convert_2d_f32_to_f16<<<grid((total_out + threads - 1u) / threads), threads, 0, stream>>>(
        out_f32, pr, y_f16, ld_y, batch, valid_rows);
    return status(cudaGetLastError());
}

ftq_status launch_compute_fp16_row_scales_f32(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint32_t batch, float safe_limit, float *scales,
                                              float *inv_scales, cudaStream_t stream) {
    compute_fp16_row_scales_kernel<<<grid(batch), gemv_threads, 0, stream>>>(
        x, ld_x, valid_cols, batch, safe_limit, scales, inv_scales);
    return status(cudaGetLastError());
}

ftq_status launch_compute_fp16_row_scales_f16(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint32_t batch, float safe_limit, float *scales,
                                              float *inv_scales, cudaStream_t stream) {
    compute_fp16_row_scales_kernel<<<grid(batch), gemv_threads, 0, stream>>>(
        x, ld_x, valid_cols, batch, safe_limit, scales, inv_scales);
    return status(cudaGetLastError());
}

ftq_status launch_convert_2d_f32_to_f16_in(const float *x_f32, ptrdiff_t ld_x, uint16_t *x_f16,
                                             unsigned batch, unsigned valid_cols, const float *inv_scales,
                                             cudaStream_t stream) {
    size_t total = size_t(batch) * size_t(valid_cols);
    convert_2d_f32_to_f16_in<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        x_f32, ld_x, x_f16, batch, valid_cols, inv_scales);
    return status(cudaGetLastError());
}

ftq_status launch_copy_2d_f32(const float *src_f32, ptrdiff_t ld_src, float *dst_f32, ptrdiff_t ld_dst,
                              unsigned batch, unsigned valid_elems, cudaStream_t stream) {
    size_t total = size_t(batch) * size_t(valid_elems);
    copy_2d_f32<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        src_f32, ld_src, dst_f32, ld_dst, batch, valid_elems);
    return status(cudaGetLastError());
}

ftq_status launch_prep_f32_to_f16_rows(const float *x_f32, ptrdiff_t ld_x, unsigned valid_cols,
                                       uint32_t batch, float safe_limit, uint16_t *x_f16,
                                       float *scales, cudaStream_t stream) {
    prep_f32_to_f16_rows_kernel<<<grid(batch), gemv_threads, 0, stream>>>(
        x_f32, ld_x, valid_cols, batch, safe_limit, x_f16, scales);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_pre_batch_f32(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                         float *dst, unsigned batch, size_t blocks_per_row,
                                         const uint8_t *signs, const float *inv_scales,
                                         cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f32_pre_batch_t<float><<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        x, ld_x, valid_cols, dst, batch, blocks_per_row, signs, inv_scales);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_pre_batch_f16(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                         uint16_t *dst, unsigned batch, size_t blocks_per_row,
                                         const uint8_t *signs, const float *inv_scales,
                                         cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f32_pre_batch_t<uint16_t><<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        x, ld_x, valid_cols, dst, batch, blocks_per_row, signs, inv_scales);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_to_f32_post_batch(const float *out_f32, float *y_f32, ptrdiff_t ld_y,
                                             unsigned valid_rows, unsigned batch, size_t blocks_per_row,
                                             const uint8_t *signs, cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f32_to_f32_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        out_f32, y_f32, ld_y, valid_rows, batch, blocks_per_row, signs);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f64_to_f32_post_batch(const double *out_f64, float *y_f32, ptrdiff_t ld_y,
                                             unsigned valid_rows, uint32_t batch, size_t blocks_per_row,
                                             const uint8_t *signs, cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f64_to_f32_post_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        out_f64, y_f32, ld_y, valid_rows, batch, blocks_per_row, signs);
    return status(cudaGetLastError());
}

} // namespace ftq_cuda_internal

namespace {

__global__ void convert_f16_to_f32_2d_kernel(
    const uint16_t *src, ptrdiff_t ld_src, unsigned rows, unsigned cols,
    float *dst, ptrdiff_t ld_dst) {
    size_t total = size_t(rows) * size_t(cols);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        unsigned r = unsigned(idx / cols);
        unsigned c = unsigned(idx % cols);
        dst[ptrdiff_t(r) * ld_dst + ptrdiff_t(c)] = read_value(src[ptrdiff_t(r) * ld_src + ptrdiff_t(c)]);
    }
}

__global__ void convert_f32_to_f16_2d_kernel(
    const float *src, ptrdiff_t ld_src, unsigned rows, unsigned cols,
    uint16_t *dst, ptrdiff_t ld_dst) {
    size_t total = size_t(rows) * size_t(cols);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        unsigned r = unsigned(idx / cols);
        unsigned c = unsigned(idx % cols);
        write_value(dst + ptrdiff_t(r) * ld_dst + ptrdiff_t(c), src[ptrdiff_t(r) * ld_src + ptrdiff_t(c)]);
    }
}

__global__ void beta_add_f32_2d_kernel(
    const float *src, ptrdiff_t ld_src, unsigned rows, unsigned cols,
    float beta, float *dst, ptrdiff_t ld_dst) {
    size_t total = size_t(rows) * size_t(cols);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        unsigned r = unsigned(idx / cols);
        unsigned c = unsigned(idx % cols);
        float v = src[ptrdiff_t(r) * ld_src + ptrdiff_t(c)];
        float *dp = dst + ptrdiff_t(r) * ld_dst + ptrdiff_t(c);
        *dp = (beta != 0.0f) ? (v + beta * (*dp)) : v;
    }
}

__global__ void beta_add_f16_2d_kernel(
    const float *src, ptrdiff_t ld_src, unsigned rows, unsigned cols,
    float beta, uint16_t *dst, ptrdiff_t ld_dst) {
    size_t total = size_t(rows) * size_t(cols);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        unsigned r = unsigned(idx / cols);
        unsigned c = unsigned(idx % cols);
        float v = src[ptrdiff_t(r) * ld_src + ptrdiff_t(c)];
        uint16_t *dp = dst + ptrdiff_t(r) * ld_dst + ptrdiff_t(c);
        float out_v = (beta != 0.0f) ? (v + beta * read_value(*dp)) : v;
        write_value(dp, out_v);
    }
}

__global__ void dequant_block_i8_to_f32_2d_kernel(
    const uint8_t *src_bytes, size_t src_row_stride_bytes,
    uint32_t block_elems, uint32_t block_bytes, uint32_t scale_offset, uint32_t data_offset,
    unsigned batch, unsigned cols, float *dst, ptrdiff_t ld_dst) {
    size_t total = size_t(batch) * size_t(cols);
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * blockDim.x) {
        unsigned b = unsigned(idx / cols);
        unsigned c = unsigned(idx % cols);
        unsigned blk_idx = c / block_elems;
        unsigned blk_off = c % block_elems;
        const uint8_t *blk = src_bytes + size_t(b) * src_row_stride_bytes + size_t(blk_idx) * size_t(block_bytes);
        uint16_t sh = uint16_t(blk[scale_offset]) | (uint16_t(blk[scale_offset + 1u]) << 8);
        float sc = read_value(sh);
        int8_t q = reinterpret_cast<const int8_t *>(blk + data_offset)[blk_off];
        dst[ptrdiff_t(b) * ld_dst + ptrdiff_t(c)] = sc * float(q);
    }
}

} // namespace

namespace ftq_cuda_internal {

ftq_status launch_convert_f16_to_f32_2d(const uint16_t *src, ptrdiff_t ld_src, unsigned rows,
                                        unsigned cols, float *dst, ptrdiff_t ld_dst,
                                        cudaStream_t stream) {
    size_t total = size_t(rows) * size_t(cols);
    if (total == 0u) return FTQ_OK;
    convert_f16_to_f32_2d_kernel<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        src, ld_src, rows, cols, dst, ld_dst);
    return status(cudaGetLastError());
}

ftq_status launch_convert_f32_to_f16_2d(const float *src, ptrdiff_t ld_src, unsigned rows,
                                        unsigned cols, uint16_t *dst, ptrdiff_t ld_dst,
                                        cudaStream_t stream) {
    size_t total = size_t(rows) * size_t(cols);
    if (total == 0u) return FTQ_OK;
    convert_f32_to_f16_2d_kernel<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        src, ld_src, rows, cols, dst, ld_dst);
    return status(cudaGetLastError());
}

ftq_status launch_beta_add_f32_2d(const float *src, ptrdiff_t ld_src, unsigned rows,
                                  unsigned cols, float beta, float *dst, ptrdiff_t ld_dst,
                                  cudaStream_t stream) {
    size_t total = size_t(rows) * size_t(cols);
    if (total == 0u) return FTQ_OK;
    beta_add_f32_2d_kernel<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        src, ld_src, rows, cols, beta, dst, ld_dst);
    return status(cudaGetLastError());
}

ftq_status launch_beta_add_f16_2d(const float *src, ptrdiff_t ld_src, unsigned rows,
                                  unsigned cols, float beta, uint16_t *dst, ptrdiff_t ld_dst,
                                  cudaStream_t stream) {
    size_t total = size_t(rows) * size_t(cols);
    if (total == 0u) return FTQ_OK;
    beta_add_f16_2d_kernel<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        src, ld_src, rows, cols, beta, dst, ld_dst);
    return status(cudaGetLastError());
}

ftq_status launch_dequant_block_i8_to_f32_2d(const uint8_t *src_bytes, size_t src_row_stride_bytes,
                                             uint32_t block_elems, uint32_t block_bytes,
                                             uint32_t scale_offset, uint32_t data_offset,
                                             unsigned batch, unsigned cols,
                                             float *dst, ptrdiff_t ld_dst, cudaStream_t stream) {
    size_t total = size_t(batch) * size_t(cols);
    if (total == 0u) return FTQ_OK;
    dequant_block_i8_to_f32_2d_kernel<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
        src_bytes, src_row_stride_bytes, block_elems, block_bytes, scale_offset, data_offset,
        batch, cols, dst, ld_dst);
    return status(cudaGetLastError());
}

ftq_status cuda_fwht128_check(const ::ftq_cuda_ctx *ctx, const ftq_fwht128_op *op,
                             ftq_op_requirements *out_req) {
    if (!ctx || !op || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    auto reject = [&](ftq_status err) -> ftq_status {
        out_req->supported = 0u;
        out_req->reject_reason = err;
        return FTQ_OK;
    };
    if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) return reject(FTQ_ERROR_BAD_SHAPE);
    const size_t elem_sz = (op->dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    size_t tot_elems = 0u, tot_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(op->batch), size_t(op->padded_width), &tot_elems) ||
        !ftq_internal::safe_mul_size(tot_elems, elem_sz, &tot_bytes)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }
    out_req->supported = 1u;
    out_req->reject_reason = FTQ_OK;
    out_req->selected_path = FTQ_PATH_F32;
    out_req->capturable = 1u;
    return FTQ_OK;
}

ftq_status cuda_fwht128_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ftq_fwht128_op *op) {
    cudaStream_t stream = nullptr;
    bool dbg_graph = false;
    FTQ_RETURN_IF_ERROR(validate_cuda_cmd(ctx, cmd, &stream, &dbg_graph));
    if (!op) return FTQ_ERROR_INVALID_ARG;
    if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) return FTQ_ERROR_BAD_SHAPE;
    if (op->batch == 0u) return FTQ_OK;

    const size_t sb = size_t(op->padded_width / FTQ_FWHT_BLOCK);
    size_t total_blocks = 0u, tot_elems = 0u, data_bytes = 0u;
    const size_t elem_sz = (op->dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    if (!ftq_internal::safe_mul_size(size_t(op->batch), sb, &total_blocks) ||
        !ftq_internal::safe_mul_size(size_t(op->batch), size_t(op->padded_width), &tot_elems) ||
        !ftq_internal::safe_mul_size(tot_elems, elem_sz, &data_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->data, data_bytes, elem_sz));
    const size_t signs_bytes = size_t(op->padded_width / 8u);
    const uint8_t *signs = nullptr;
    if (op->signs.handle != 0u) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(op->signs, signs_bytes, 1u));
        signs = cuda_buf_ptr<const uint8_t>(op->signs);
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    (void)cudaGetLastError();
    if (op->dtype == FTQ_DTYPE_F32) {
        float *data = cuda_buf_ptr<float>(op->data);
        return transform(data, total_blocks, 1, sb, signs, op->pre_sign != 0, stream);
    }
    uint16_t *data = cuda_buf_ptr<uint16_t>(op->data);
    fwht_f16_rows<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        data, total_blocks, sb, signs, op->pre_sign != 0);
    return status(cudaGetLastError());
}

} // namespace ftq_cuda_internal
