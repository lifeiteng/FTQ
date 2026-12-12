// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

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
    quantize_f16_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
        x, ld_x, valid_cols, k_pad32, batch, q_x, x_scales);
    return status(cudaGetLastError());
}

ftq_status launch_quantize_f32_to_i8_rows(const float *x, ptrdiff_t ld_x, unsigned valid_cols,
                                          unsigned k_pad32, uint32_t batch, int8_t *q_x,
                                          float *x_scales, cudaStream_t stream) {
    quantize_f32_to_i8_rows<<<dim3(batch), gemv_threads, 0, stream>>>(
        x, ld_x, valid_cols, k_pad32, batch, q_x, x_scales);
    return status(cudaGetLastError());
}

ftq_status launch_f32_to_f16_2d(const float *src, unsigned pc, unsigned rows, unsigned cols,
                                uint16_t *dst, ptrdiff_t dst_stride_elems, cudaStream_t stream) {
    f32_to_f16_2d<<<grid((size_t(rows) * cols + threads - 1u) / threads), threads, 0, stream>>>(
        src, pc, rows, cols, dst, dst_stride_elems);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_pad_copy_pre(const uint16_t *x, unsigned valid_cols, uint16_t *dst_f16,
                                        size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                        cudaStream_t stream) {
    fwht_f16_pad_copy_pre<<<grid((blocks + 3u) / 4u), threads, 0, stream>>>(
        x, valid_cols, dst_f16, blocks, sign_blocks, signs);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f32_to_f16_post(const float *out_f32, uint16_t *y_f16, unsigned valid_rows,
                                       size_t blocks, size_t sign_blocks, const uint8_t *signs,
                                       cudaStream_t stream) {
    fwht_f32_to_f16_post<<<grid((blocks + 3u) / 4u), threads, 0, stream>>>(
        out_f32, y_f16, valid_rows, blocks, sign_blocks, signs);
    return status(cudaGetLastError());
}

ftq_status launch_fwht_f16_pad_copy_pre_batch(const uint16_t *x, ptrdiff_t ld_x, unsigned valid_cols,
                                              uint16_t *dst_f16, unsigned batch, size_t blocks_per_row,
                                              const uint8_t *signs, cudaStream_t stream) {
    size_t total_blocks = size_t(batch) * blocks_per_row;
    fwht_f16_pad_copy_pre_batch<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
        x, ld_x, valid_cols, dst_f16, batch, blocks_per_row, signs);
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
    compute_fp16_row_scales_f32_kernel<<<grid(batch), gemv_threads, 0, stream>>>(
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

} // namespace ftq_cuda_internal

extern "C" {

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

} // extern "C"
