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

// One-shot INT8 dequantization row scale/inv precomputation during tensor creation (inv < 0 marks overflow-free INT8-grid rows).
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
#if !defined(FTQ_VERIFY_I8_OVERFLOW)
        if (row_eligible) {
            if (threadIdx.x < 16u) {
                unsigned row = tr * 16u + threadIdx.x;
                if (row < rows) {
                    out_scales[row] = mul_ieee(w.scales[row], ftq_internal::FTQ_INT8_DYADIC_SCALE);
                    out_inv[row] = -1.0f;
                }
            }
            continue;
        }
#endif
        if (threadIdx.x == 0u) smem_ovf_mask = 0u;
        if (threadIdx.x < 16u) {
            smem_row_mx_bits[threadIdx.x] = 0u;
            unsigned row = tr * 16u + threadIdx.x;
            smem_row_rscale[threadIdx.x] = (row < rows) ? w.scales[row] : 0.0f;
        }
        __syncthreads();

        unsigned local_ovf = 0u;
        unsigned local_mx_bits[4] = {0u, 0u, 0u, 0u};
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
                    if (col0 < cols) local_mx_bits[k] = max_f32_abs_bits(local_mx_bits[k], mul_ieee(a, rscale));
                    if (col0 + 1u < cols) local_mx_bits[k] = max_f32_abs_bits(local_mx_bits[k], mul_ieee(b, rscale));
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
            unsigned mx_bits = local_mx_bits[k];
            #pragma unroll
            for (int d = 4; d; d >>= 1) mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
            unsigned r = r0 + 4u * k;
            if (i == 0u && (tr * 16u + r) < rows) atomicMax(&smem_row_mx_bits[r], mx_bits);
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
                    unsigned umx = smem_row_mx_bits[r];
                    float mx = __uint_as_float(umx);
                    float scale = sym_i8_scale_from_amax(mx);
                    out_scales[row] = scale;
                    /* Non-FTZ sentinel: tiny amax < 2^-116 stores -mx (detected via sign+nonzero bits). */
                    out_inv[row] = (umx == 0u) ? 0.0f : ((umx < 0x05800000u) ? make_neg_bits_ieee(umx) : __fdiv_rn(127.0f, mx));
                }
            }
        }
    }
}

// Single-pass 2D persistent SMEM-LUT INT8 dequantization kernel using precomputed static (scales / inv):
// inv < 0 takes the overflow-free 1/64 grid path; inv >= 0 takes bit-exact absmax quantization, avoiding two-pass reads and row-owner waves.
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
                    unsigned uinv = __float_as_uint(inv);
                    if (uinv == 0xbf800000u) {
                        ca8 = int8_t(max(-127, min(127, __float2int_rn(mul_ieee(a, 64.0f)))));
                        cb8 = int8_t(max(-127, min(127, __float2int_rn(mul_ieee(b, 64.0f)))));
                    } else if ((uinv & 0x80000000u) != 0u && (uinv & 0x7fffffffu) != 0u) {
                        float mx_pos = make_abs_bits_ieee(uinv);
                        ca8 = quantize_sym_i8(mul_ieee(a, sc_k[k]), mx_pos);
                        cb8 = quantize_sym_i8(mul_ieee(b, sc_k[k]), mx_pos);
                    } else {
                        ca8 = int8_t(max(-127, min(127, __float2int_rn(mul_ieee(mul_ieee(a, sc_k[k]), inv)))));
                        cb8 = int8_t(max(-127, min(127, __float2int_rn(mul_ieee(mul_ieee(b, sc_k[k]), inv)))));
                    }
                }
                int8_t *dst_r = (row < rows) ? (dst + ptrdiff_t(row) * dst_stride) : dst;
                write_i8x4_warp(dst_r, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
    }
}

// Overflow-free INT8 grid decode path (grid_safe): SMEM LUT + template specialization + persistent 2D div-free grid + STG.U32.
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
                int8_t *dst_r = (row < rows) ? (dst + ptrdiff_t(row) * dst_stride) : dst;
                write_i8x4_warp(dst_r, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
    }
}

// Dynamic row-owned INT8 grid decode kernel for borrowed device pointers (from_device_ptrs / from_device_blob) without precomputed cache.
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
            smem_row_inv[threadIdx.x] = 0.0f;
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
        unsigned local_mx_bits[4] = {0u, 0u, 0u, 0u};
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
                        local_mx_bits[k] = max_f32_abs_bits(local_mx_bits[k], mul_ieee(a, sc_k[k]));
                    }
                    if (col0 + 1u < cols) {
                        if (qb < -127 || qb > 127) local_ovf |= (1u << r);
                        local_mx_bits[k] = max_f32_abs_bits(local_mx_bits[k], mul_ieee(b, sc_k[k]));
                    }
                    ca8 = int8_t(max(-127, min(127, qa)));
                    cb8 = int8_t(max(-127, min(127, qb)));
                }
                int8_t *dst_r = (row < rows) ? (dst + ptrdiff_t(row) * dst_stride) : dst;
                write_i8x4_warp(dst_r, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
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
            unsigned mx_bits = local_mx_bits[k];
            #pragma unroll
            for (int d = 4; d; d >>= 1) mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
            unsigned r = r0 + 4u * k;
            if (i == 0u && ((ovf_mask >> r) & 1u)) atomicMax(&smem_row_mx_bits[r], mx_bits);
        }
        __syncthreads();

        if (threadIdx.x < 16u) {
            unsigned r = threadIdx.x;
            if ((ovf_mask >> r) & 1u) {
                unsigned row = tr * 16u + r;
                unsigned umx = smem_row_mx_bits[r];
                float mx = __uint_as_float(umx);
                float scale = sym_i8_scale_from_amax(mx);
                float inv = (umx == 0u) ? 0.0f : ((umx < 0x05800000u) ? make_neg_bits_ieee(umx) : __fdiv_rn(127.0f, mx));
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
                    float inv = inv_k[k];
                    unsigned uinv = __float_as_uint(inv);
                    if ((uinv & 0x80000000u) != 0u && (uinv & 0x7fffffffu) != 0u) {
                        float mx_pos = make_abs_bits_ieee(uinv);
                        ca8 = quantize_sym_i8(mul_ieee(a, sc_k[k]), mx_pos);
                        cb8 = quantize_sym_i8(mul_ieee(b, sc_k[k]), mx_pos);
                    } else {
                        int qa = __float2int_rn(mul_ieee(mul_ieee(a, sc_k[k]), inv));
                        int qb = __float2int_rn(mul_ieee(mul_ieee(b, sc_k[k]), inv));
                        ca8 = int8_t(max(-127, min(127, qa)));
                        cb8 = int8_t(max(-127, min(127, qb)));
                    }
                }
                int8_t *dst_r = active ? (dst + ptrdiff_t(row) * dst_stride) : dst;
                write_i8x4_warp(dst_r, tc * 16u + 2u * i, cols, i, ca8, cb8, active);
            }
        }
    }
}

// Dynamic row-owned absmax fallback kernel for borrowed device pointers (from_device_ptrs / from_device_blob) without precomputed cache.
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
            smem_row_inv[threadIdx.x] = 0.0f;
            unsigned row = tr * 16u + threadIdx.x;
            smem_row_rscale[threadIdx.x] = (row < rows) ? w.scales[row] : 0.0f;
        }
        __syncthreads();
        float sc_k[4];
        #pragma unroll
        for (unsigned k = 0; k < 4u; ++k) sc_k[k] = smem_row_rscale[r0 + 4u * k];

        unsigned local_mx_bits[4] = {0u, 0u, 0u, 0u};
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
                    unsigned col0 = tc * 16u + 2u * i;
                    if (col0 < cols) local_mx_bits[k] = max_f32_abs_bits(local_mx_bits[k], a);
                    if (col0 + 1u < cols) local_mx_bits[k] = max_f32_abs_bits(local_mx_bits[k], b);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned mx_bits = local_mx_bits[k];
            #pragma unroll
            for (int d = 4; d; d >>= 1) mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
            unsigned r = r0 + 4u * k;
            if (i == 0u && (tr * 16u + r) < rows) {
                float row_mx = mul_ieee(__uint_as_float(mx_bits), sc_k[k]);
                atomicMax(&smem_row_mx_bits[r], abs_f32_bits(row_mx));
            }
        }
        __syncthreads();

        if (threadIdx.x < 16u) {
            unsigned r = threadIdx.x;
            unsigned row = tr * 16u + r;
            if (row < rows) {
                unsigned umx = smem_row_mx_bits[r];
                float mx = __uint_as_float(umx);
                float scale = sym_i8_scale_from_amax(mx);
                float inv = (umx == 0u) ? 0.0f : ((umx < 0x05800000u) ? make_neg_bits_ieee(umx) : __fdiv_rn(127.0f, mx));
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
                    float inv = inv_k[k];
                    unsigned uinv = __float_as_uint(inv);
                    if ((uinv & 0x80000000u) != 0u && (uinv & 0x7fffffffu) != 0u) {
                        float mx_pos = make_abs_bits_ieee(uinv);
                        ca8 = quantize_sym_i8(mul_ieee(a, sc_k[k]), mx_pos);
                        cb8 = quantize_sym_i8(mul_ieee(b, sc_k[k]), mx_pos);
                    } else {
                        int qa = __float2int_rn(mul_ieee(mul_ieee(a, sc_k[k]), inv));
                        int qb = __float2int_rn(mul_ieee(mul_ieee(b, sc_k[k]), inv));
                        ca8 = int8_t(max(-127, min(127, qa)));
                        cb8 = int8_t(max(-127, min(127, qb)));
                    }
                }
                int8_t *dst_r = (row < rows) ? (dst + ptrdiff_t(row) * dst_stride) : dst;
                write_i8x4_warp(dst_r, tc * 16u + 2u * i, cols, i, ca8, cb8, row < rows);
            }
        }
    }
}

// Direct stored-domain decode to FP16 [rows, cols]: SMEM LUT + template specialization + persistent 2D div-free grid + STG.E.64 vectorized stores.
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
                uint16_t *dst_r = (row < rows) ? (dst + ptrdiff_t(row) * dst_stride_elems) : dst;
                write_f16x4_warp(dst_r, tc * 16u + 2u * i, cols, i, va, vb, row < rows);
            }
        }
    }
}

ftq_status decode_stored_matrix_f32_into(const ftq_cuda_tensor &w, float *dst, cudaStream_t stream) {
    unsigned total_tr = w.pr / 16u, tpr = w.pc / 16u;
    decode_f32_stored<<<grid2d_tiles(tpr, total_tr), threads, 0, stream>>>(
        w.view(), total_tr, tpr, dst, probe_cpu_decode_uses_fma());
    return status(cudaGetLastError());
}

ftq_status decode_stored_matrix_f32(const ftq_cuda_tensor &w, Buffer<float> &m) {
    size_t count = size_t(w.pr) * w.pc;
    FTQ_RETURN_IF_ERROR(m.alloc(count));
    return decode_stored_matrix_f32_into(w, m.p, nullptr);
}

template<int NC, int FB, bool FullTile, int BM, class Y>
__global__ void __launch_bounds__(256) gemm_f16_fused(
    Weights w, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    Y *y, ptrdiff_t ld_y, unsigned ny, const float *x_scales,
    size_t x_scale_stride_elems, bool ieee_f64_epilogue) {
    static_assert(BM >= 1 && BM <= 16, "BM * 16 must fit within 256 threads");
    struct SharedGemm {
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
    init_fine_tables(sh.tbl.ft, fb, tid);
    __syncthreads();

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16u;

    for (uint64_t m0 = uint64_t(blockIdx.y) * unsigned(BM); m0 < uint64_t(batch);
         m0 += uint64_t(gridDim.y) * unsigned(BM)) {
        uint32_t m_valid = uint32_t(min(uint64_t(BM), uint64_t(batch) - m0));
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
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
                        const uint16_t *xm = x + ptrdiff_t(m0 + uint64_t(m)) * ld_x + ptrdiff_t(tc * 16u);
                        if (FullTile || (valid >= 16u && (reinterpret_cast<uintptr_t>(xm) & 15u) == 0u)) {
                            const uint4 *xv = reinterpret_cast<const uint4 *>(xm);
                            uint4 v[2] = {xv[0], xv[1]};
                            const uint32_t *w32 = reinterpret_cast<const uint32_t *>(v);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float2 xf = __half22float2(as_half2(w32[i]));
                                acc[m] = fmaf(w2[i].x, xf.x, fmaf(w2[i].y, xf.y, acc[m]));
                            }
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
                for (unsigned k = 0u; k < WARPS; ++k) sum += sh.partials[k][m][r_out];
                uint64_t m_glob = m0 + uint64_t(m);
                if constexpr (std::is_same<Y, double>::value) {
                    double v_d = __dmul_rn(f32_to_f64_ieee(sum), f32_to_f64_ieee(w.scales[row]));
                    if (x_scales) v_d = __dmul_rn(v_d, f32_to_f64_ieee(x_scales[size_t(m_glob) * x_scale_stride_elems]));
                    y[ptrdiff_t(m_glob) * ld_y + row] = v_d;
                } else if (ieee_f64_epilogue) {
                    double v_d = __dmul_rn(f32_to_f64_ieee(sum), f32_to_f64_ieee(w.scales[row]));
                    if (x_scales) v_d = __dmul_rn(v_d, f32_to_f64_ieee(x_scales[size_t(m_glob) * x_scale_stride_elems]));
                    write_value(y + ptrdiff_t(m_glob) * ld_y + row, f64_to_f32_ieee(v_d));
                } else {
                    float sx = x_scales ? x_scales[size_t(m_glob) * x_scale_stride_elems] : 1.0f;
                    write_value(y + ptrdiff_t(m_glob) * ld_y + row, sum * w.scales[row] * sx);
                }
            }
        }
        __syncthreads();
    }
}

template<int BM, class Y>
ftq_status launch_gemm_f16_bm(Weights v, unsigned pr, uint32_t batch,
                              const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                              Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                              const float *x_scales = nullptr,
                              size_t x_scale_stride_elems = 1u,
                              bool ieee_f64_epilogue = false) {
    uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + uint64_t(BM) - 1u) / uint64_t(BM));
    const dim3 g(pr / 16u, unsigned(gy));
    const bool full_aligned = !v.rates && nx == v.pc && (v.pc % 32u == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                              ((ld_x & 7) == 0);
    if (!full_aligned) {
        gemm_f16_fused<0, -1, false, BM><<<g, gemv_threads, 0, stream>>>(
            v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    } else {
        if (v.fixed.nc == 32u && v.fixed.fine_bits > 6u) return FTQ_ERROR_UNSUPPORTED;
        auto launch = [&](auto rate) {
            constexpr int NC = decltype(rate)::nc;
            constexpr int FB = decltype(rate)::fb;
            gemm_f16_fused<NC, FB, true, BM><<<g, gemv_threads, 0, stream>>>(
                v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
        };
        if (!dispatch_rate<Rate14>(v.fixed.nc, v.fixed.fine_bits, launch)) {
            if (v.fixed.fine_bits == 0u) launch(RateTag<0, 0>{});
            else launch(RateTag<0, -1>{});
        }
    }
    return status(cudaGetLastError());
}

template<int NC, int FB, int LutBits, bool FullTile, bool SplitK = false, class X, class Y>
__global__ void __launch_bounds__(256) gemv(Weights w, const X *x, unsigned nx, Y *y, unsigned ny) {
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(float2) / sizeof(uint4)];
    const float2 *lut = reinterpret_cast<const float2 *>(lut_vectors);
    __shared__ FineStorage<FB> fs;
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
    const uint4 *src = reinterpret_cast<const uint4 *>(w.precise);
    unsigned vectors = (w.lut_mask + 1) * sizeof(float2) / sizeof(uint4);
    for (unsigned i = tid; i < vectors; i += gemv_threads) lut_vectors[i] = src[i];
    if constexpr (FB != 0) {
        init_fine_tables(fs.ft, fb, tid);
    }
    __syncthreads();

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16;
    unsigned first_beg = warp * 2u;
    unsigned first_end = tiles;
    if constexpr (SplitK) {
        const unsigned pairs = tiles >> 1u;
        const unsigned pair_beg = (pairs * blockIdx.y) / gridDim.y;
        const unsigned pair_end = (pairs * (blockIdx.y + 1u)) / gridDim.y;
        first_beg = (pair_beg << 1u) + warp * 2u;
        first_end = pair_end << 1u;
    }
    float coarse = 0, low = 0, high = 0;
    for (unsigned first = first_beg; first < first_end; first += WARPS * 2u) {
        unsigned tc = first + (lane >> 4);
        const uint32_t *tile = base + size_t(tc) * tw;
        if constexpr (FullTile) {
            unsigned states[8];
            Planes planes;
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
            if constexpr (NC == 32 && FB == 4) {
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
            dot_tile_f32lut<FB, true>(x + tc * 16, 16, lut, fs, states, planes, fb, w, coarse, low, high);
        } else {
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2, fb, r);
            load_states_halfwarp<NC, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16 < nx) {
                dot_tile_f32lut<FB, false>(x + tc * 16, nx - tc * 16, lut, fs, states, planes, fb, w,
                                           coarse, low, high);
            }
        }
    }
    if (fb) coarse += rate.fine_delta * (low + (fb >= 4 ? 16.f : 4.f) * high);
    coarse += __shfl_xor_sync(0xFFFFFFFFu, coarse, 16);
    if (lane < 16) partials[warp][r] = coarse;
    __syncthreads();
    unsigned row = blockIdx.x * 16 + r;
    if (tid < 16 && row < ny) {
        float sum = 0;
        #pragma unroll
        for (unsigned k = 0; k < WARPS; ++k) sum += partials[k][r];
        float val = sum * w.scales[row];
        if constexpr (SplitK) {
            if constexpr (std::is_same<Y, float>::value) {
                atomicAdd(reinterpret_cast<float *>(y + row), val);
            }
        } else {
            write_value(y + row, val);
        }
    }
}

template<bool SplitK, class X, class Y>
ftq_status dispatch_gemv_rate(Weights v, dim3 g, const X *x, unsigned nx,
                              Y *y, unsigned ny, cudaStream_t stream) {
    if (v.fixed.nc == 32u && v.fixed.fine_bits > 6u) return FTQ_ERROR_UNSUPPORTED;
    auto launch = [&](auto rate, auto lb) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        constexpr int LB = decltype(lb)::value;
        gemv<NC, FB, LB, true, SplitK><<<g, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
    };
    const bool matched = dispatch_rate<Rate20>(v.fixed.nc, v.fixed.fine_bits, [&](auto rate) {
        dispatch_lut_bits(v.lut_mask == 511u, [&](auto lb) { launch(rate, lb); });
    });
    if (!matched) {
        if (v.fixed.fine_bits == 0u) launch(RateTag<0, 0>{}, std::integral_constant<int, 0>{});
        else launch(RateTag<0, -1>{}, std::integral_constant<int, 0>{});
    }
    return status(cudaGetLastError());
}

template<class X, class Y>
ftq_status launch_gemv_impl(Weights v, unsigned pr, const X *x, unsigned nx,
                            Y *y, unsigned ny, cudaStream_t stream,
                            unsigned sm_count) {
    const bool full_aligned = !v.rates && nx == v.pc && (v.pc % 32 == 0) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    if (!full_aligned) {
        gemv<0, -1, 0, false, false><<<pr / 16, gemv_threads, 0, stream>>>(v, x, nx, y, ny);
        return status(cudaGetLastError());
    }
    if constexpr (std::is_same<Y, float>::value) {
        if (sm_count > 0u) {
            const unsigned tr_count = pr / 16u;
            const unsigned pairs = v.pc / 32u;
            const bool want_splitk = std::is_same<X, float>::value
                ? ((tr_count <= sm_count && pairs >= 32u) ||
                   (tr_count <= (sm_count * 3u) / 2u && pairs >= 64u && tr_count * pairs >= 8192u))
                : (tr_count < sm_count * 3u && pairs >= 16u && tr_count * pairs >= 2048u);
            if (want_splitk) {
                const unsigned want = std::is_same<X, float>::value
                    ? ((sm_count * 2u + tr_count - 1u) / tr_count)
                    : ((sm_count * 4u + tr_count - 1u) / tr_count);
                const unsigned split_k = std::is_same<X, float>::value
                    ? std::min<unsigned>({want, pairs / 8u, 4u})
                    : std::min<unsigned>({want, pairs / 8u, 8u});
                if (split_k >= 2u) {
                    FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(y, 0, size_t(ny) * sizeof(float), stream));
                    return dispatch_gemv_rate<true>(v, dim3(tr_count, split_k), x, nx, y, ny, stream);
                }
            }
        }
    }
    return dispatch_gemv_rate<false>(v, dim3(pr / 16u), x, nx, y, ny, stream);
}

static __device__ __forceinline__ uint16_t row128_u16(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

static __device__ __forceinline__ uint32_t row128_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static __device__ __forceinline__ unsigned row128_unpack_fine(const uint8_t *fine_base, unsigned g, unsigned c16, unsigned fb) {
    if (fb == 1u) return (row128_u16(fine_base + 2u * g) >> c16) & 1u;
    if (fb == 2u) return (row128_u32(fine_base + 4u * g) >> (2u * c16)) & 3u;
    if (fb == 3u) {
        unsigned lo2 = (row128_u32(fine_base + 4u * g) >> (2u * c16)) & 3u;
        unsigned b1 = (row128_u16(fine_base + 32u + 2u * g) >> c16) & 1u;
        return lo2 | (b1 << 2u);
    }
    unsigned f4 = (row128_u32(fine_base + (c16 < 8u ? 0u : 32u) + 4u * g) >> (4u * (c16 & 7u))) & 15u;
    if (fb == 4u) return f4;
    if (fb == 5u) return f4 | (((row128_u16(fine_base + 64u + 2u * g) >> c16) & 1u) << 4u);
    return f4 | (((row128_u32(fine_base + 64u + 4u * g) >> (2u * c16)) & 3u) << 4u);
}

static __device__ __forceinline__ unsigned tile16_unpack_fine_elem(const uint32_t *plane, unsigned r_in, unsigned c16, unsigned fb) {
    if (fb == 1u) return (reinterpret_cast<const uint16_t *>(plane)[r_in] >> c16) & 1u;
    if (fb == 2u) return (plane[r_in] >> (2u * c16)) & 3u;
    if (fb == 3u) {
        unsigned lo2 = (plane[r_in] >> (2u * c16)) & 3u;
        unsigned b1 = (reinterpret_cast<const uint16_t *>(plane + 16u)[r_in] >> c16) & 1u;
        return lo2 | (b1 << 2u);
    }
    unsigned f4 = (plane[(c16 < 8u ? 0u : 16u) + r_in] >> (4u * (c16 & 7u))) & 15u;
    if (fb == 4u) return f4;
    if (fb == 5u) return f4 | (((reinterpret_cast<const uint16_t *>(plane + 32u)[r_in] >> c16) & 1u) << 4u);
    return f4 | (((plane[32u + r_in] >> (2u * c16)) & 3u) << 4u);
}

static __device__ __forceinline__ void row128_decode_block_f32(
    const uint8_t *tile_ptr, float rscale, const float2 *lut, const uint8_t *signs_in,
    unsigned nc, unsigned fb, float fine_delta, unsigned lut_shift, unsigned lut_mask,
    unsigned tc, unsigned lane, bool fused, float v[4]) {
    unsigned side = lane & 1u;
    unsigned grp_in_half = lane >> 4u;
    unsigned pair_in_grp = (lane >> 1u) & 7u;
    unsigned col_in_grp = lane & 15u;
    float fcenter = fb ? (0.5f * float((1u << fb) - 1u)) : 0.0f;
    const uint8_t *fine_base = tile_ptr + nc;
    unsigned total_bits = 8u * nc;
    #pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
        unsigned g = 2u * k + grp_in_half;
        unsigned j = g * 8u + pair_in_grp;
        unsigned end_b = ((j + 1u) * nc) >> 3u;
        unsigned start = (end_b >= 16u) ? (end_b - 16u) : (total_bits + end_b - 16u);
        unsigned i0 = start >> 3u;
        unsigned bi = start & 7u;
        unsigned i1 = (i0 + 1u == nc) ? 0u : (i0 + 1u);
        unsigned i2 = (i1 + 1u == nc) ? 0u : (i1 + 1u);
        unsigned w24 = (uint32_t(tile_ptr[i0]) << 16) | (uint32_t(tile_ptr[i1]) << 8) | uint32_t(tile_ptr[i2]);
        unsigned state = (w24 >> (8u - bi)) & 0xFFFFu;
        unsigned h = state * 0x61C88647u;
        float2 lp = lut[(h >> lut_shift) & lut_mask];
        float w = (side == 0u) ? lp.x : lp.y;
        if ((h & ((side == 0u) ? 0x00008000u : 0x80000000u)) != 0u) w = -w;
        if (fb) {
            unsigned u = row128_unpack_fine(fine_base, g, col_in_grp, fb);
            w = apply_fine_delta(w, fine_delta, float(u) - fcenter, fused);
        }
        v[k] = mul_ieee(w, rscale);
    }
    if (signs_in) {
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = __shfl_xor_sync(full, v[k], d);
                v[k] = (lane & unsigned(d)) ? (s - v[k]) : (v[k] + s);
            }
        }
        butterfly(v[0], v[1]);
        butterfly(v[2], v[3]);
        butterfly(v[0], v[2]);
        butterfly(v[1], v[3]);
        const size_t sb = size_t(tc) * 16u;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * unsigned(k);
            bool neg = ((signs_in[sb + (i >> 3)] >> (i & 7u)) & 1u) != 0u;
            v[k] = mul_ieee(v[k], neg ? -0.08838834764831844f : 0.08838834764831844f);
        }
    }
}

__global__ void decode_row128_f32_kernel(
    Weights w, unsigned rows, unsigned cols, size_t row_pitch_bytes,
    const uint8_t *signs_in, float *dst, ptrdiff_t dst_stride, bool fused) {
    unsigned warp = threadIdx.x >> 5;
    unsigned lane = threadIdx.x & 31u;
    unsigned tc = blockIdx.x;
    unsigned tpr = w.pc >> 7u;
    if (tc >= tpr) return;
    unsigned col0 = tc * 128u;
    for (size_t row = size_t(blockIdx.y) * 4u + warp; row < size_t(rows); row += size_t(gridDim.y) * 4u) {
        const uint8_t *tile_ptr = w.payload + row * row_pitch_bytes + size_t(tc) * w.fixed.tile_bytes;
        float v[4];
        row128_decode_block_f32(tile_ptr, w.scales[row], w.precise, signs_in,
                                w.fixed.nc, w.fixed.fine_bits, w.fixed.fine_delta,
                                w.lut_shift, w.lut_mask, tc, lane, fused, v);
        float *drow = dst + ptrdiff_t(row) * dst_stride;
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
            unsigned col = col0 + lane + 32u * k;
            if (col < cols) drow[col] = v[k];
        }
    }
}

__global__ void decode_row128_f16_kernel(
    Weights w, unsigned rows, unsigned cols, size_t row_pitch_bytes,
    const uint8_t *signs_in, uint16_t *dst, ptrdiff_t dst_stride, bool fused) {
    unsigned warp = threadIdx.x >> 5;
    unsigned lane = threadIdx.x & 31u;
    unsigned tc = blockIdx.x;
    unsigned tpr = w.pc >> 7u;
    if (tc >= tpr) return;
    unsigned col0 = tc * 128u;
    for (size_t row = size_t(blockIdx.y) * 4u + warp; row < size_t(rows); row += size_t(gridDim.y) * 4u) {
        const uint8_t *tile_ptr = w.payload + row * row_pitch_bytes + size_t(tc) * w.fixed.tile_bytes;
        float v[4];
        row128_decode_block_f32(tile_ptr, w.scales[row], w.precise, signs_in,
                                w.fixed.nc, w.fixed.fine_bits, w.fixed.fine_delta,
                                w.lut_shift, w.lut_mask, tc, lane, fused, v);
        uint16_t *drow = dst + ptrdiff_t(row) * dst_stride;
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
            unsigned col = col0 + lane + 32u * k;
            if (col < cols) write_value(drow + col, v[k]);
        }
    }
}

__global__ void get_rows_row128_f32_kernel(
    Weights w, unsigned rows, unsigned cols, size_t row_pitch_bytes,
    const uint8_t *signs_in, const int32_t *row_ids, uint32_t n_rows,
    float *dst, ptrdiff_t dst_stride, bool fused, uint32_t *d_status) {
    unsigned warp = threadIdx.x >> 5;
    unsigned lane = threadIdx.x & 31u;
    unsigned tc = blockIdx.x;
    unsigned tpr = w.pc >> 7u;
    if (tc >= tpr) return;
    unsigned col0 = tc * 128u;
    for (size_t out_idx = size_t(blockIdx.y) * 4u + warp; out_idx < size_t(n_rows);
         out_idx += size_t(gridDim.y) * 4u) {
        int32_t rid = row_ids[out_idx];
        float *drow = dst + ptrdiff_t(out_idx) * dst_stride;
        if (rid < 0 || unsigned(rid) >= rows) {
            if (d_status && lane == 0u && tc == 0u) atomicOr(d_status, FTQ_MOE_STATUS_OOB_INDEX);
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                unsigned col = col0 + lane + 32u * k;
                if (col < cols) drow[col] = 0.0f;
            }
            continue;
        }
        unsigned row = unsigned(rid);
        const uint8_t *tile_ptr = w.payload + size_t(row) * row_pitch_bytes + size_t(tc) * w.fixed.tile_bytes;
        float v[4];
        row128_decode_block_f32(tile_ptr, w.scales[row], w.precise, signs_in,
                                w.fixed.nc, w.fixed.fine_bits, w.fixed.fine_delta,
                                w.lut_shift, w.lut_mask, tc, lane, fused, v);
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
            unsigned col = col0 + lane + 32u * k;
            if (col < cols) drow[col] = v[k];
        }
    }
}

__global__ void get_rows_tile16_f32_kernel(
    Weights w, unsigned rows, unsigned cols,
    const uint8_t *signs_in, const int32_t *row_ids, uint32_t n_rows,
    float *dst, ptrdiff_t dst_stride, bool fused, uint32_t *d_status) {
    unsigned warp = threadIdx.x >> 5;
    unsigned lane = threadIdx.x & 31u;
    unsigned blk = blockIdx.x;
    unsigned col_base = blk * 128u;
    unsigned n_tiles_row = w.pc >> 4u;
    if (blk * 8u >= n_tiles_row) return;
    for (size_t out_idx = size_t(blockIdx.y) * 4u + warp; out_idx < size_t(n_rows);
         out_idx += size_t(gridDim.y) * 4u) {
        int32_t rid = row_ids[out_idx];
        float *drow = dst + ptrdiff_t(out_idx) * dst_stride;
        if (rid < 0 || unsigned(rid) >= rows) {
            if (d_status && lane == 0u && blk == 0u) atomicOr(d_status, FTQ_MOE_STATUS_OOB_INDEX);
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                unsigned col = col_base + lane + 32u * k;
                if (col < cols) drow[col] = 0.0f;
            }
            continue;
        }
        unsigned row = unsigned(rid);
        unsigned tr = row >> 4u;
        unsigned r_in = row & 15u;
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned nc = rate.nc;
        unsigned fb = rate.fine_bits;
        unsigned nwords = nc >> 1u;
        unsigned total_bits = 16u * nc;
        float rscale = w.scales[row];
        float fcenter = fb ? (0.5f * float((1u << fb) - 1u)) : 0.0f;
        unsigned c16 = lane & 15u;
        unsigned side = lane & 1u;
        unsigned j = r_in * 8u + (c16 >> 1u);
        unsigned end_b = ((j + 1u) * nc) >> 3u;
        unsigned start = (end_b >= 16u) ? (end_b - 16u) : (total_bits + end_b - 16u);
        unsigned wi = start >> 5u;
        unsigned bi = start & 31u;
        unsigned wi_next = (wi + 1u == nwords) ? 0u : (wi + 1u);
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
            unsigned c128 = lane + 32u * k;
            unsigned tc = blk * 8u + (c128 >> 4u);
            unsigned col = col_base + c128;
            if (tc < n_tiles_row && (signs_in != nullptr || col < cols)) {
                const uint32_t *tile = reinterpret_cast<const uint32_t *>(
                    w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
                uint32_t w0 = tile[wi];
                uint32_t state = (bi <= 16u)
                    ? ((w0 >> (16u - bi)) & 0xFFFFu)
                    : (((w0 << (bi - 16u)) | (tile[wi_next] >> (48u - bi))) & 0xFFFFu);
                unsigned h = state * 0x61C88647u;
                float2 lp = w.precise[(h >> w.lut_shift) & w.lut_mask];
                float val = (side == 0u) ? lp.x : lp.y;
                if ((h & ((side == 0u) ? 0x00008000u : 0x80000000u)) != 0u) val = -val;
                if (fb) {
                    unsigned u = tile16_unpack_fine_elem(tile + nwords, r_in, c16, fb);
                    val = apply_fine_delta(val, rate.fine_delta, float(u) - fcenter, fused);
                }
                v[k] = mul_ieee(val, rscale);
            }
        }
        if (signs_in) {
            #pragma unroll
            for (int d = 1; d <= 16; d *= 2) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s = __shfl_xor_sync(full, v[k], d);
                    v[k] = (lane & unsigned(d)) ? (s - v[k]) : (v[k] + s);
                }
            }
            butterfly(v[0], v[1]);
            butterfly(v[2], v[3]);
            butterfly(v[0], v[2]);
            butterfly(v[1], v[3]);
            const size_t sb = size_t(blk) * 16u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * unsigned(k);
                bool neg = ((signs_in[sb + (i >> 3)] >> (i & 7u)) & 1u) != 0u;
                v[k] = v[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
            }
        }
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
            unsigned col = col_base + lane + 32u * k;
            if (col < cols) drow[col] = v[k];
        }
    }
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

ftq_status launch_gemv(Weights v, unsigned pr, const float *x, unsigned nx,
                       float *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count) {
    return launch_gemv_impl(v, pr, x, nx, y, ny, stream, sm_count);
}

ftq_status launch_gemv(Weights v, unsigned pr, const float *x, unsigned nx,
                       uint16_t *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count) {
    return launch_gemv_impl(v, pr, x, nx, y, ny, stream, sm_count);
}

ftq_status launch_gemv(Weights v, unsigned pr, const uint16_t *x, unsigned nx,
                       uint16_t *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count) {
    return launch_gemv_impl(v, pr, x, nx, y, ny, stream, sm_count);
}

ftq_status launch_gemv(Weights v, unsigned pr, const uint16_t *x, unsigned nx,
                       float *y, unsigned ny, cudaStream_t stream,
                       unsigned sm_count) {
    return launch_gemv_impl(v, pr, x, nx, y, ny, stream, sm_count);
}

ftq_status launch_gemm_f16_bm2_strided(
    Weights v, unsigned pr, uint32_t batch,
    const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    void *y, ptrdiff_t ld_y, unsigned ny, int y_kind, cudaStream_t stream,
    const float *x_scales, size_t x_scale_stride_elems, bool ieee_f64_epilogue) {
    if (y_kind == 0) {
        return launch_gemm_f16_bm<2>(v, pr, batch, x, ld_x, nx, static_cast<float *>(y),
                                     ld_y, ny, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    }
    if (y_kind == 1) {
        return launch_gemm_f16_bm<2>(v, pr, batch, x, ld_x, nx, static_cast<uint16_t *>(y),
                                     ld_y, ny, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    }
    if (y_kind == 2) {
        return launch_gemm_f16_bm<2>(v, pr, batch, x, ld_x, nx, static_cast<double *>(y),
                                     ld_y, ny, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    }
    return FTQ_ERROR_INVALID_ARG;
}

// Unified (NC, FB) template dispatch helper covering all nc=32 and nc=40 fine_bits variants (Rate14), with a generic fallback for others/var-rate.
template<class Launch>
static ftq_status dispatch_decode_rate(const ftq_cuda_tensor *w, Launch &&launch) {
    if (w->rates.p) {
        launch(RateTag<0, -1>{});
        return FTQ_OK;
    }
    if (w->fixed.nc == 32u && w->fixed.fine_bits > 6u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (!dispatch_rate<Rate20>(w->fixed.nc, w->fixed.fine_bits, launch)) {
        launch(RateTag<0, -1>{});
    }
    return FTQ_OK;
}

struct DecodeResolved {
    bool row_tile = false;
    bool keep_rot = false;
    bool padded = false;
    bool sliced = false;
    uint32_t dflags = 0u;
    uint32_t total_tr = 0u;
    uint32_t tr_end = 0u;
    uint32_t r0 = 0u;
    uint32_t out_rows = 0u;
    uint32_t out_cols = 0u;
    size_t elem_sz = 0u;
    ptrdiff_t eff_stride = 0;
    size_t dst_bytes = 0u;
    size_t scratch_bytes = 0u;
    uint32_t extra_launches = 0u;
};

static ftq_status validate_decode_op(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                                     const ftq_decode_op *op, DecodeResolved *out) {
    if (!ctx || !w || !op || !out) return FTQ_ERROR_INVALID_ARG;
    *out = DecodeResolved{};
    if (w->owner_ctx != ctx || ctx->device != w->device) return FTQ_ERROR_INVALID_ARG;
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16 && op->dst_dtype != FTQ_DTYPE_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->domain > FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;
    if ((op->flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_dtype == FTQ_DTYPE_I8 && op->domain != FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;

    const bool row_tile = (w->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    if (op->dst_dtype == FTQ_DTYPE_I8 && row_tile) return FTQ_ERROR_UNSUPPORTED;

    const uint32_t dflags = op->flags | ((op->domain == FTQ_DOMAIN_STORED) ? FTQ_DECODE_KEEP_ROTATED : 0u);
    const bool keep_rot = (dflags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (dflags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;

    const uint32_t tr_step = row_tile ? 1u : FTQ_TILE_DIM;
    const uint32_t total_tr = w->pr / tr_step;
    const uint32_t tr_end = (op->tile_row_end == 0u) ? total_tr : op->tile_row_end;
    if (op->tile_row_begin >= tr_end || tr_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    const uint32_t r0 = op->tile_row_begin * tr_step;
    const uint32_t r1 = tr_end * tr_step;
    const uint32_t out_rows = padded ? (r1 - r0)
                                     : ((r0 < w->fmt.rows) ? (std::min(r1, w->fmt.rows) - r0) : 0u);
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F32) ? sizeof(float)
                         : ((op->dst_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(int8_t));

    if (op->dst_row_stride_bytes > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(out_cols) * elem_sz)
        : ptrdiff_t(op->dst_row_stride_bytes);
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(
        eff_stride, elem_sz, out_cols, out_rows ? out_rows : 1u));

    size_t dst_elems = 0u, dst_bytes = 0u;
    if (out_rows > 0u) {
        size_t span_rows = 0u;
        const size_t stride_elems = size_t(eff_stride) / elem_sz;
        if (!ftq_internal::safe_mul_size(size_t(out_rows - 1u), stride_elems, &span_rows) ||
            !ftq_internal::safe_add_size(span_rows, size_t(out_cols), &dst_elems) ||
            !ftq_internal::safe_mul_size(dst_elems, elem_sz, &dst_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    const bool sliced = (op->tile_row_begin != 0u || tr_end != total_tr);
    size_t scratch_bytes = 0u;
    uint32_t extra_launches = 0u;
    if (op->dst_dtype == FTQ_DTYPE_F32) {
        if (!row_tile || sliced) {
            size_t count = 0u, f32_bytes = 0u;
            if (!ftq_internal::safe_mul_size(size_t(w->pr), size_t(w->pc), &count) ||
                !ftq_internal::safe_mul_size(count, sizeof(float), &f32_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            scratch_bytes = (f32_bytes + 255u) & ~size_t(255u);
            extra_launches = sliced ? 1u : ((w->signs_in_ptr && !keep_rot ? 1u : 0u) +
                                            (w->signs_out_ptr && !keep_rot ? 1u : 0u) + 1u);
        }
    } else if (op->dst_dtype == FTQ_DTYPE_F16) {
        const bool need_tmp = sliced || (!row_tile && !keep_rot && (w->signs_in_ptr != nullptr || w->signs_out_ptr != nullptr));
        if (need_tmp) {
            size_t count = 0u, f32_bytes = 0u;
            if (!ftq_internal::safe_mul_size(size_t(w->pr), size_t(w->pc), &count) ||
                !ftq_internal::safe_mul_size(count, sizeof(float), &f32_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            scratch_bytes = (f32_bytes + 255u) & ~size_t(255u);
            extra_launches = 1u + ((!row_tile && !keep_rot && w->signs_in_ptr) ? 1u : 0u) +
                             ((!row_tile && !keep_rot && w->signs_out_ptr) ? 1u : 0u);
        }
    } else {
        if (sliced) {
            const uint32_t full_rows = padded ? w->pr : w->fmt.rows;
            size_t q_bytes = 0u, sc_bytes = 0u;
            if (!ftq_internal::safe_mul_size(size_t(full_rows), size_t(out_cols), &q_bytes) ||
                !ftq_internal::safe_mul_size(size_t(full_rows), sizeof(float), &sc_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            const size_t q_aligned = (q_bytes + 255u) & ~size_t(255u);
            if (!ftq_internal::safe_add_size(q_aligned, (sc_bytes + 255u) & ~size_t(255u), &scratch_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            extra_launches = 2u;
        }
    }

    out->row_tile = row_tile;
    out->keep_rot = keep_rot;
    out->padded = padded;
    out->sliced = sliced;
    out->dflags = dflags;
    out->total_tr = total_tr;
    out->tr_end = tr_end;
    out->r0 = r0;
    out->out_rows = out_rows;
    out->out_cols = out_cols;
    out->elem_sz = elem_sz;
    out->eff_stride = eff_stride;
    out->dst_bytes = dst_bytes;
    out->scratch_bytes = scratch_bytes;
    out->extra_launches = extra_launches;
    return FTQ_OK;
}

static ftq_status run_dequant_i8_device(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
    int8_t *d_q8, ptrdiff_t dst_row_stride_bytes,
    float *d_row_scales, bool padded, cudaStream_t stream) {
    const unsigned rows = padded ? w->pr : w->fmt.rows;
    const unsigned cols = padded ? w->pc : w->fmt.cols;
    const unsigned tpr_valid = (cols + 15u) / 16u;
    const unsigned total_tr = w->pr / 16u;
    const bool fused = probe_cpu_decode_uses_fma();
    const dim3 pgrid = grid2d_persistent(tpr_valid, total_tr, ctx->sm_count);

    if (w->has_i8_cache) {
        const bool use_pad_cache = padded && w->i8_padded_scales.p;
        const float *cs = use_pad_cache ? w->i8_padded_scales.p : w->i8_logical_scales.p;
        const float *ci = use_pad_cache ? w->i8_padded_inv.p : w->i8_logical_inv.p;
        FTQ_RETURN_IF_ERROR(dispatch_decode_rate(w, [&](auto rate) {
            constexpr int NC = decltype(rate)::nc;
            constexpr int FB = decltype(rate)::fb;
            decode_i8_cached_t<NC, FB><<<pgrid, threads, 0, stream>>>(
                w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
                d_row_scales, cs, ci, fused);
        }));
        return status(cudaGetLastError());
    }

    const uint8_t *tile_row_i8_grid_eligible =
        (w->i8_grid_mode == i8_grid_mixed) ? w->tile_row_i8_grid_eligible.p : nullptr;
    if (w->i8_grid_mode == i8_grid_all_eligible || w->i8_grid_mode == i8_grid_mixed) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        const unsigned probed_rows = w->signs_out_ptr ? w->pr : w->fmt.rows;
        const unsigned probed_cols = w->signs_in_ptr ? w->pc : w->fmt.cols;
        const bool need_row_owned_check = w->has_actual_i8_overflow ||
            (padded && w->may_have_i8_grid_overflow && (rows > probed_rows || cols > probed_cols));
#else
        const bool need_row_owned_check = false;
#endif
        if (need_row_owned_check) {
            FTQ_RETURN_IF_ERROR(dispatch_decode_rate(w, [&](auto rate) {
                constexpr int NC = decltype(rate)::nc;
                constexpr int FB = decltype(rate)::fb;
                decode_i8_grid_row_owned_t<NC, FB><<<grid(total_tr), row_owned_threads, 0, stream>>>(
                    w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
                    d_row_scales, fused, tile_row_i8_grid_eligible);
            }));
        } else {
            FTQ_RETURN_IF_ERROR(dispatch_decode_rate(w, [&](auto rate) {
                constexpr int NC = decltype(rate)::nc;
                constexpr int FB = decltype(rate)::fb;
                decode_i8_grid_codes_t<NC, FB><<<pgrid, threads, 0, stream>>>(
                    w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
                    d_row_scales, fused, tile_row_i8_grid_eligible);
            }));
        }
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (w->i8_grid_mode == i8_grid_all_eligible) return FTQ_OK;
    }
    FTQ_RETURN_IF_ERROR(dispatch_decode_rate(w, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        decode_i8_absmax_row_owned_t<NC, FB><<<grid(total_tr), row_owned_threads, 0, stream>>>(
            w->view(), total_tr, tpr_valid, rows, cols, d_q8, dst_row_stride_bytes,
            d_row_scales, fused, tile_row_i8_grid_eligible);
    }));
    return status(cudaGetLastError());
}

ftq_status cuda_decode_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                             const ftq_decode_op *op, ftq_op_requirements *out_req) {
    if (!ctx || !w || !op || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    DecodeResolved res{};
    ftq_status st = validate_decode_op(ctx, w, op, &res);
    if (st != FTQ_OK) {
        out_req->supported = 0u;
        out_req->reject_reason = st;
        return FTQ_OK;
    }
    out_req->supported = 1u;
    out_req->reject_reason = FTQ_OK;
    out_req->selected_path = res.row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
    out_req->capturable = (ctx->mempool_supported || res.scratch_bytes == 0u) ? 1u : 0u;
    out_req->extra_launches = res.extra_launches;
    out_req->scratch_bytes = uint64_t(res.scratch_bytes);
    out_req->scratch_align = 256u;
    out_req->internal_scratch_bytes = ctx->mempool_supported ? uint64_t(res.scratch_bytes) : 0ull;
    return FTQ_OK;
}

ftq_status cuda_decode_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w,
                            const ftq_decode_op *op) {
    cudaStream_t stream = nullptr;
    bool dbg_graph = false;
    FTQ_RETURN_IF_ERROR(validate_cuda_cmd(ctx, cmd, &stream, &dbg_graph));

    DecodeResolved res{};
    FTQ_RETURN_IF_ERROR(validate_decode_op(ctx, w, op, &res));
    if (res.out_rows == 0u) return FTQ_OK;

    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->dst, res.dst_bytes, res.elem_sz));
    if (op->dst_dtype == FTQ_DTYPE_I8) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(op->dst_scales, size_t(res.out_rows) * sizeof(float), sizeof(float)));
    }
    if (dbg_graph && res.scratch_bytes > 0u && cmd->scratch.handle == 0u && !ctx->mempool_supported) {
        return FTQ_ERROR_CAPTURE_UNSAFE;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    CudaScratchArena arena(ctx, cmd, stream);
    const bool fused = probe_cpu_decode_uses_fma();

    if (op->dst_dtype == FTQ_DTYPE_F32) {
        float *d_dst = cuda_buf_ptr<float>(op->dst);
        const ptrdiff_t stride_elems = res.eff_stride / ptrdiff_t(sizeof(float));
        if (res.row_tile && !res.sliced) {
            const unsigned tpr = w->pc / FTQ_ROW_TILE_COLS;
            const unsigned gy = std::max(1u, std::min<unsigned>(65535u, (res.out_rows + 3u) / 4u));
            decode_row128_f32_kernel<<<dim3(tpr, gy), 128u, 0, stream>>>(
                w->view(), res.out_rows, res.out_cols, w->tile_row_pitch_bytes,
                res.keep_rot ? nullptr : w->signs_in_ptr, d_dst, stride_elems, fused);
            return status(cudaGetLastError());
        }
        float *tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(w->pr) * size_t(w->pc), &tmp));
        ftq_status st = FTQ_OK;
        if (res.row_tile) {
            const unsigned tpr = w->pc / FTQ_ROW_TILE_COLS;
            const unsigned full_rows = res.padded ? w->pr : w->fmt.rows;
            const unsigned gy = std::max(1u, std::min<unsigned>(65535u, (full_rows + 3u) / 4u));
            decode_row128_f32_kernel<<<dim3(tpr, gy), 128u, 0, stream>>>(
                w->view(), full_rows, res.out_cols, w->tile_row_pitch_bytes,
                res.keep_rot ? nullptr : w->signs_in_ptr, tmp, ptrdiff_t(w->pc), fused);
            st = status(cudaGetLastError());
        } else {
            st = decode_stored_matrix_f32_into(*w, tmp, stream);
            if (st == FTQ_OK && !res.keep_rot) {
                const size_t blocks = size_t(w->pr) * size_t(w->pc) / 128u;
                if (w->signs_in_ptr) st = transform_rows(tmp, blocks, 1u, w->pc / 128u, w->signs_in_ptr, false, stream);
                if (st == FTQ_OK && w->signs_out_ptr) st = transform_cols(tmp, blocks, w->pc, 1u, w->signs_out_ptr, false, stream);
            }
        }
        if (st == FTQ_OK) {
            const size_t width = size_t(res.out_cols) * sizeof(float);
            st = status(cudaMemcpy2DAsync(
                d_dst, size_t(res.eff_stride),
                tmp + size_t(res.r0) * size_t(w->pc), size_t(w->pc) * sizeof(float),
                width, res.out_rows, cudaMemcpyDeviceToDevice, stream));
        }
        ftq_status fst = arena.release();
        return (st != FTQ_OK) ? st : fst;
    }

    if (op->dst_dtype == FTQ_DTYPE_F16) {
        uint16_t *d_f16 = cuda_buf_ptr<uint16_t>(op->dst);
        const ptrdiff_t stride_elems = res.eff_stride / ptrdiff_t(sizeof(uint16_t));
        if (!res.sliced) {
            if (res.row_tile) {
                const unsigned tpr = w->pc / FTQ_ROW_TILE_COLS;
                const unsigned gy = std::max(1u, std::min<unsigned>(65535u, (res.out_rows + 3u) / 4u));
                decode_row128_f16_kernel<<<dim3(tpr, gy), 128u, 0, stream>>>(
                    w->view(), res.out_rows, res.out_cols, w->tile_row_pitch_bytes,
                    res.keep_rot ? nullptr : w->signs_in_ptr, d_f16, stride_elems, fused);
                return status(cudaGetLastError());
            }
            if (res.keep_rot || (!w->signs_in_ptr && !w->signs_out_ptr)) {
                const unsigned total_tr = w->pr / 16u;
                const unsigned tpr_valid = (res.out_cols + 15u) / 16u;
                const dim3 pgrid = grid2d_persistent(tpr_valid, total_tr, ctx->sm_count);
                FTQ_RETURN_IF_ERROR(dispatch_decode_rate(w, [&](auto rate) {
                    constexpr int NC = decltype(rate)::nc;
                    constexpr int FB = decltype(rate)::fb;
                    decode_f16_stored_t<NC, FB><<<pgrid, threads, 0, stream>>>(
                        w->view(), total_tr, tpr_valid, res.out_rows, res.out_cols, d_f16, stride_elems, fused);
                }));
                return status(cudaGetLastError());
            }
        }

        float *tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(w->pr) * size_t(w->pc), &tmp));
        ftq_status st = FTQ_OK;
        if (res.row_tile) {
            const unsigned tpr = w->pc / FTQ_ROW_TILE_COLS;
            const unsigned full_rows = res.padded ? w->pr : w->fmt.rows;
            const unsigned gy = std::max(1u, std::min<unsigned>(65535u, (full_rows + 3u) / 4u));
            decode_row128_f32_kernel<<<dim3(tpr, gy), 128u, 0, stream>>>(
                w->view(), full_rows, res.out_cols, w->tile_row_pitch_bytes,
                res.keep_rot ? nullptr : w->signs_in_ptr, tmp, ptrdiff_t(w->pc), fused);
            st = status(cudaGetLastError());
        } else {
            st = decode_stored_matrix_f32_into(*w, tmp, stream);
            if (st == FTQ_OK && !res.keep_rot) {
                const size_t blocks = size_t(w->pr) * size_t(w->pc) / 128u;
                if (w->signs_in_ptr) st = transform_rows(tmp, blocks, 1u, w->pc / 128u, w->signs_in_ptr, false, stream);
                if (st == FTQ_OK && w->signs_out_ptr) st = transform_cols(tmp, blocks, w->pc, 1u, w->signs_out_ptr, false, stream);
            }
        }
        if (st == FTQ_OK) {
            st = launch_f32_to_f16_2d(
                tmp + size_t(res.r0) * size_t(w->pc), w->pc, res.out_rows, res.out_cols,
                d_f16, stride_elems, stream);
        }
        ftq_status fst = arena.release();
        return (st != FTQ_OK) ? st : fst;
    }

    int8_t *d_q8 = cuda_buf_ptr<int8_t>(op->dst);
    float *d_sc = cuda_buf_ptr<float>(op->dst_scales);
    if (!res.sliced) {
        return run_dequant_i8_device(ctx, w, d_q8, res.eff_stride, d_sc, res.padded, stream);
    }

    const uint32_t full_rows = res.padded ? w->pr : w->fmt.rows;
    int8_t *tmp_q8 = nullptr;
    float *tmp_sc = nullptr;
    FTQ_RETURN_IF_ERROR(arena.alloc_typed<int8_t>(size_t(full_rows) * size_t(res.out_cols), &tmp_q8));
    FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(full_rows), &tmp_sc));
    ftq_status st = run_dequant_i8_device(ctx, w, tmp_q8, ptrdiff_t(res.out_cols), tmp_sc, res.padded, stream);
    if (st == FTQ_OK) {
        st = status(cudaMemcpy2DAsync(
            d_q8, size_t(res.eff_stride),
            tmp_q8 + size_t(res.r0) * size_t(res.out_cols), size_t(res.out_cols),
            size_t(res.out_cols), res.out_rows, cudaMemcpyDeviceToDevice, stream));
    }
    if (st == FTQ_OK) {
        st = status(cudaMemcpyAsync(
            d_sc, tmp_sc + res.r0, size_t(res.out_rows) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    ftq_status fst = arena.release();
    return (st != FTQ_OK) ? st : fst;
}

struct GetRowsResolved {
    bool row_tile = false;
    size_t elem_sz = sizeof(float);
    ptrdiff_t eff_stride = 0;
    size_t ids_bytes = 0u;
    size_t dst_bytes = 0u;
    size_t scratch_bytes = 0u;
};

static ftq_status validate_get_rows_op(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                                       const ftq_get_rows_op *op, GetRowsResolved *out) {
    if (!ctx || !w || !op || !out) return FTQ_ERROR_INVALID_ARG;
    *out = GetRowsResolved{};
    if (w->owner_ctx != ctx || ctx->device != w->device) return FTQ_ERROR_INVALID_ARG;
    if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    const bool row_tile = (w->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    if (!row_tile && w->signs_out_ptr) return FTQ_ERROR_UNSUPPORTED;
    if ((op->flags & FTQ_GET_ROWS_STRICT_OOB) != 0u && op->status.handle == 0u) return FTQ_ERROR_INVALID_ARG;

    if (op->status.handle != 0u) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(op->status, sizeof(uint32_t), sizeof(uint32_t)));
    }
    out->row_tile = row_tile;
    out->elem_sz = (op->dst_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    if (op->n_rows == 0u) return FTQ_OK;

    if (op->dst_row_stride_bytes > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    const ptrdiff_t eff_stride = (op->dst_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(w->fmt.cols) * out->elem_sz)
        : ptrdiff_t(op->dst_row_stride_bytes);
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(
        eff_stride, out->elem_sz, w->fmt.cols, op->n_rows));

    size_t ids_bytes = 0u, span_elems = 0u, dst_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(op->n_rows), sizeof(int32_t), &ids_bytes)) return FTQ_ERROR_BAD_SHAPE;
    const ptrdiff_t stride_elems = eff_stride / ptrdiff_t(out->elem_sz);
    if (!ftq_internal::safe_mul_size(size_t(op->n_rows - 1u), size_t(stride_elems), &span_elems) ||
        span_elems > SIZE_MAX - size_t(w->fmt.cols) ||
        !ftq_internal::safe_mul_size(span_elems + size_t(w->fmt.cols), out->elem_sz, &dst_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    out->eff_stride = eff_stride;
    out->ids_bytes = ids_bytes;
    out->dst_bytes = dst_bytes;
    if (op->dst_dtype == FTQ_DTYPE_F16) {
        size_t tmp_elems = 0u, tmp_bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(op->n_rows), size_t(w->fmt.cols), &tmp_elems) ||
            !ftq_internal::safe_mul_size(tmp_elems, sizeof(float), &tmp_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->scratch_bytes = (tmp_bytes + 255u) & ~size_t(255u);
    }
    return FTQ_OK;
}

ftq_status cuda_get_rows_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                               const ftq_get_rows_op *op, ftq_op_requirements *out_req) {
    if (!ctx || !w || !op || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    GetRowsResolved res{};
    ftq_status st = validate_get_rows_op(ctx, w, op, &res);
    if (st != FTQ_OK) {
        out_req->supported = 0u;
        out_req->reject_reason = st;
        return FTQ_OK;
    }
    out_req->supported = 1u;
    out_req->reject_reason = FTQ_OK;
    out_req->selected_path = res.row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
    out_req->capturable = (ctx->mempool_supported || res.scratch_bytes == 0u) ? 1u : 0u;
    out_req->extra_launches = (op->dst_dtype == FTQ_DTYPE_F16 && op->n_rows > 0u) ? 1u : 0u;
    out_req->scratch_bytes = uint64_t(res.scratch_bytes);
    out_req->scratch_align = 256u;
    out_req->internal_scratch_bytes = ctx->mempool_supported ? uint64_t(res.scratch_bytes) : 0ull;
    return FTQ_OK;
}

ftq_status cuda_get_rows_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w,
                              const ftq_get_rows_op *op) {
    cudaStream_t stream = nullptr;
    bool dbg_graph = false;
    FTQ_RETURN_IF_ERROR(validate_cuda_cmd(ctx, cmd, &stream, &dbg_graph));

    GetRowsResolved res{};
    FTQ_RETURN_IF_ERROR(validate_get_rows_op(ctx, w, op, &res));
    if (op->n_rows == 0u) return FTQ_OK;

    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->row_ids, res.ids_bytes, sizeof(int32_t)));
    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->dst, res.dst_bytes, res.elem_sz));
    const int32_t *d_row_ids = cuda_buf_ptr<const int32_t>(op->row_ids);
    void *d_dst_raw = cuda_buf_ptr<void>(op->dst);
    uint32_t *d_status = (op->status.handle != 0u) ? cuda_buf_ptr<uint32_t>(op->status) : nullptr;

    if (ftq_internal::ranges_overlap(d_row_ids, res.ids_bytes, d_dst_raw, res.dst_bytes) ||
        ftq_internal::ranges_overlap(w->payload_ptr, w->readable_payload_bytes, d_dst_raw, res.dst_bytes) ||
        ftq_internal::ranges_overlap(w->scales_ptr, size_t(w->pr) * sizeof(float), d_dst_raw, res.dst_bytes) ||
        (w->signs_in_ptr && ftq_internal::ranges_overlap(w->signs_in_ptr, size_t(w->pc / 8u), d_dst_raw, res.dst_bytes))) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (dbg_graph && res.scratch_bytes > 0u && cmd->scratch.handle == 0u && !ctx->mempool_supported) {
        return FTQ_ERROR_CAPTURE_UNSAFE;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    CudaScratchArena arena(ctx, cmd, stream);
    const bool fused = probe_cpu_decode_uses_fma();
    const unsigned gy = unsigned(std::max<uint64_t>(1ull, std::min<uint64_t>(65535ull, (uint64_t(op->n_rows) + 3ull) / 4ull)));

    float *d_f32_out = static_cast<float *>(d_dst_raw);
    ptrdiff_t f32_stride_elems = res.eff_stride / ptrdiff_t(sizeof(float));
    if (op->dst_dtype == FTQ_DTYPE_F16) {
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(op->n_rows) * size_t(w->fmt.cols), &d_f32_out));
        f32_stride_elems = ptrdiff_t(w->fmt.cols);
    }

    if (res.row_tile) {
        const unsigned tpr = w->pc / FTQ_ROW_TILE_COLS;
        get_rows_row128_f32_kernel<<<dim3(tpr, gy), 128u, 0, stream>>>(
            w->view(), w->fmt.rows, w->fmt.cols, w->tile_row_pitch_bytes,
            w->signs_in_ptr, d_row_ids, op->n_rows, d_f32_out, f32_stride_elems, fused, d_status);
    } else {
        const unsigned nblk = (w->pc + 127u) / 128u;
        get_rows_tile16_f32_kernel<<<dim3(nblk, gy), 128u, 0, stream>>>(
            w->view(), w->fmt.rows, w->fmt.cols,
            w->signs_in_ptr, d_row_ids, op->n_rows, d_f32_out, f32_stride_elems, fused, d_status);
    }
    ftq_status st = status(cudaGetLastError());
    if (st == FTQ_OK && op->dst_dtype == FTQ_DTYPE_F16) {
        st = launch_convert_f32_to_f16_2d(
            d_f32_out, f32_stride_elems, op->n_rows, w->fmt.cols,
            static_cast<uint16_t *>(d_dst_raw), res.eff_stride / ptrdiff_t(sizeof(uint16_t)), stream);
    }
    ftq_status fst = arena.release();
    return (st != FTQ_OK) ? st : fst;
}

} // namespace ftq_cuda_internal
