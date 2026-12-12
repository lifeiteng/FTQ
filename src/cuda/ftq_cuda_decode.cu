// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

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

ftq_status decode_stored_matrix_f32(const ftq_cuda_tensor &w, Buffer<float> &m) {
    size_t count = size_t(w.pr) * w.pc;
    FTQ_RETURN_IF_ERROR(m.alloc(count));
    unsigned total_tr = w.pr / 16u, tpr = w.pc / 16u;
    decode_f32_stored<<<grid2d_tiles(tpr, total_tr), threads>>>(
        w.view(), total_tr, tpr, m.p, probe_cpu_decode_uses_fma());
    return status(cudaGetLastError());
}

} // namespace

namespace ftq_cuda_internal {

ftq_status launch_precompute_i8_row_params(
    Weights w, unsigned total_tr, unsigned tpr_valid, unsigned rows, unsigned cols,
    float *out_scales, float *out_inv, bool fused, uint8_t i8_grid_mode,
    const uint8_t *tile_row_i8_grid_eligible) {
    precompute_i8_row_params<<<grid(total_tr), row_owned_threads>>>(
        w, total_tr, tpr_valid, rows, cols, out_scales, out_inv,
        fused, i8_grid_mode, tile_row_i8_grid_eligible);
    return status(cudaGetLastError());
}

} // namespace ftq_cuda_internal

extern "C" {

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
            FTQ_RETURN_IF_ERROR(transform_rows(m.p, blocks, 1, w->pc / 128, w->signs_in_ptr, false, nullptr));
        if (w->signs_out_ptr)
            FTQ_RETURN_IF_ERROR(transform_cols(m.p, blocks, w->pc, 1, w->signs_out_ptr, false, nullptr));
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
            FTQ_RETURN_IF_ERROR(transform_rows(tmp, blocks, 1, w->pc / 128, w->signs_in_ptr, false, stream));
        if (w->signs_out_ptr)
            FTQ_RETURN_IF_ERROR(transform_cols(tmp, blocks, w->pc, 1, w->signs_out_ptr, false, stream));
        return launch_f32_to_f16_2d(tmp, w->pc, rows, cols, d_f16, stride_elems, stream);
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

} // extern "C"
