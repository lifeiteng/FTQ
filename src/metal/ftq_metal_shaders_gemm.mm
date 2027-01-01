// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ Apple Metal backend shader sources, part 2: the dense GEMM (batch8 / simdgroup MMA) and MoE kernels
// (decode GEMV, routing hist / scan / scatter, activation prep / post, grouped simdgroup MMA) that continue
// kShaderCore, plus the Metal 4 matmul2d library (dense + MoE grouped) compiled as kShaderCommon + "\n" +
// kShaderTensor.
#include "ftq_metal_internal.hpp"

namespace ftq_metal_internal {

const char kShaderGemmMoe[] = R"FTQ(
template<uint M_CAP>
inline void gemm_f32_batch_impl(device const uint *tile_base, device const float *stored_row_scales,
                                device const float *x, device float *y, device const float2 *lut32,
                                constant uint4 &cfg, constant ulong2 &strides,
                                uint r, uint half_base, uint nc, uint fb, uint stride_words,
                                uint prev_lane, thread const RingRowPlan &rp, float row_delta,
                                uint m_base, uint m_cnt, uint sg, uint lane, uint2 group,
                                threadgroup float2 *lut_tg, threadgroup float (*partial)[8][16]) {
    (void)lut32;
    const uint lim = (M_CAP > 0u) ? M_CAP : m_cnt;
    float acc[M_CAP > 0u ? M_CAP : 8u];
    for (uint m = 0u; m < lim; ++m) acc[m] = 0.0f;
    ulong ld_x = strides.x, ld_y = strides.y;

    for (uint k = 2u * sg + (lane >> 4); k < cfg.x; k += 16u) {
        device const uint *tile = tile_base + ulong(k) * stride_words;
        uint st[8];
        load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(lut_tg, st, tile + nc / 2u, r, fb, row_delta, pairs);

        uint c_idx = k * 16u + r;
        float xm[M_CAP > 0u ? M_CAP : 8u];
        for (uint m = 0u; m < lim; ++m) {
            xm[m] = (c_idx < cfg.y) ? x[ulong(m_base + m) * ld_x + c_idx] : 0.0f;
        }
        for (uint m = 0u; m < lim; ++m) {
            float s = 0.0f;
            float xv = xm[m];
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                float x0 = simd_shuffle(xv, half_base | (2u * p));
                float x1 = simd_shuffle(xv, half_base | (2u * p + 1u));
                s += x0 * pairs[p].x + x1 * pairs[p].y;
            }
            acc[m] += s;
        }
    }
    for (uint m = 0u; m < lim; ++m) {
        acc[m] += simd_shuffle_xor(acc[m], 16u);
        if (lane < 16u) partial[sg][m][r] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        uint outRow = 16u * group.x + r;
        if (outRow < cfg.z) {
            float rs = stored_row_scales[outRow];
            for (uint m = 0u; m < lim; ++m) {
                float sum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) sum += partial[i][m][r];
                y[ulong(m_base + m) * ld_y + outRow] = sum * rs;
            }
        }
    }
}

// Fused pure-FP32 batched dense GEMM kernel (16 output rows x up to 8 batch vectors per TG).
kernel void gemm_f32_batch8(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                            device const float *stored_row_scales [[buffer(2)]],
                            device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                            device const float2 *lut32 [[buffer(5)]],
                            constant uint4 &cfg [[buffer(6)]], constant ulong2 &strides [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {tiles, valid_cols, out_rows_limit, batch}; strides = {ld_x_elems, ld_y_elems}
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][8][16];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 256u) lut_tg[i] = lut32[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = lane & 15u;
    uint half_base = lane & 16u;
    TileRowRate row = tile_row_rates[group.x];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc / 2u + 8u * fb;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    uint m_base = group.y * 8u;
    uint m_cnt  = min(8u, cfg.w - m_base);
    device const uint *tile_base = payload + row.word_offset;
    if (m_cnt == 8u) {
        gemm_f32_batch_impl<8u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, 8u, sg, lane, group, lut_tg, partial);
    } else if (m_cnt == 4u) {
        gemm_f32_batch_impl<4u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, 4u, sg, lane, group, lut_tg, partial);
    } else if (m_cnt == 2u) {
        gemm_f32_batch_impl<2u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, 2u, sg, lane, group, lut_tg, partial);
    } else {
        gemm_f32_batch_impl<0u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, m_cnt, sg, lane, group, lut_tg, partial);
    }
}

inline uint max_magnitude_f32x4(float4 x) {
    uint4 v = as_type<uint4>(x) & 0x7FFFFFFFu;
    return max(max(v.x, v.y), max(v.z, v.w));
}

inline float2 f16_row_scaling(uint rmax) {
    if (rmax == 0u || rmax >= 0x7F800000u) return float2(1.0f, 0.0f);
    // Keep the reciprocal finite and handle subnormal inputs with an exact exponent shift.
    if (rmax < as_type<uint>(0x1p-118f)) return float2(0x1p-126f, 0x1p126f);
    float amax = as_type<float>(rmax);
    return float2(amax / 256.0f, 256.0f / amax);
}

inline float scale_input_f16(float x, float inv) {
    return inv == 0x1p126f ? ldexp_pow2_f32(x, 126) : x * inv;
}

inline float4 scale_input_f16(float4 x, float inv) {
    if (inv != 0x1p126f) return x * inv;
    return float4(ldexp_pow2_f32(x.x, 126), ldexp_pow2_f32(x.y, 126),
                  ldexp_pow2_f32(x.z, 126), ldexp_pow2_f32(x.w, 126));
}

// Unrotated variant of prep_scaled_f16_row for pc <= 4096: a single DRAM pass keeps the row (<= 8 float4 per
// thread) in registers between the max-abs reduction and the scaled half4 store, with no threadgroup row buffer.
inline void prep_scaled_f16_row_norot(device const float *srow, device half *drow, device float *dst_scale,
                                      uint valid_cols, uint pc, uint sg, uint lane, threadgroup uint *sg_max) {
    uint tid = 32u * sg + lane;
    uint lmax = 0u;
    float4 vals[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint c0 = 4u * (tid + 128u * j);
        float4 v(0.0f);
        if (c0 < pc) {
            v = float4((c0 + 0u < valid_cols) ? srow[c0 + 0u] : 0.0f,
                       (c0 + 1u < valid_cols) ? srow[c0 + 1u] : 0.0f,
                       (c0 + 2u < valid_cols) ? srow[c0 + 2u] : 0.0f,
                       (c0 + 3u < valid_cols) ? srow[c0 + 3u] : 0.0f);
        }
        vals[j] = v;
        lmax = max(lmax, max_magnitude_f32x4(v));
    }
    uint sm = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float2 scaling = f16_row_scaling(rmax);
    if (tid == 0u) *dst_scale = scaling.x;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint c0 = 4u * (tid + 128u * j);
        if (c0 < pc) *(device half4 *)(drow + c0) = half4(scale_input_f16(vals[j], scaling.y));
    }
}

// Convert strided [batch, valid_cols] float (with optional FWHT128_in) to scaled half [batch, pc] + float x_scale[batch].
inline void prep_scaled_f16_row(device const float *srow, device half *drow, device float *dst_scale,
                                device const uchar *signs, uint valid_cols, uint pc, bool rot_in,
                                uint sg, uint lane, threadgroup float *row_buf, threadgroup uint *sg_max) {
    uint tid = 32u * sg + lane;
    uint n_blocks = pc >> 7;
    uint lmax = 0u;

    if (pc <= 4096u) {
        if (rot_in) {
            for (uint bx = sg; bx < n_blocks; bx += 4u) {
                uint blk_off = bx * 128u;
                uint index = blk_off + lane;
                float4 v;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint i = index + 32u * j;
                    v[j] = (i < valid_cols) ? srow[i] : 0.0f;
                }
                v = fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane);
                lmax = max(lmax, max_magnitude_f32x4(v));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    row_buf[index + 32u * j] = v[j];
                }
            }
        } else {
            for (uint i = tid; i < pc; i += 128u) {
                float val = (i < valid_cols) ? srow[i] : 0.0f;
                lmax = max(lmax, as_type<uint>(val) & 0x7FFFFFFFu);
                row_buf[i] = val;
            }
        }
        uint sm = simd_max(lmax);
        if (lane == 0u) sg_max[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
        float2 scaling = f16_row_scaling(rmax);
        if (tid == 0u) *dst_scale = scaling.x;
        for (uint idx = tid; idx < (pc >> 2); idx += 128u) {
            uint c0 = 4u * idx;
            float4 vf(row_buf[c0], row_buf[c0 + 1u], row_buf[c0 + 2u], row_buf[c0 + 3u]);
            *(device half4 *)(drow + c0) = half4(scale_input_f16(vf, scaling.y));
        }
        return;
    }

    if (rot_in) {
        for (uint bx = sg; bx < n_blocks; bx += 4u) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < valid_cols) ? srow[i] : 0.0f;
            }
            v = fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane);
            lmax = max(lmax, max_magnitude_f32x4(v));
        }
    } else {
        for (uint i = tid; i < pc; i += 128u) {
            float val = (i < valid_cols) ? srow[i] : 0.0f;
            lmax = max(lmax, as_type<uint>(val) & 0x7FFFFFFFu);
        }
    }
    uint sm = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float2 scaling = f16_row_scaling(rmax);
    if (tid == 0u) *dst_scale = scaling.x;
    if (rot_in) {
        for (uint bx = sg; bx < n_blocks; bx += 4u) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < valid_cols) ? srow[i] : 0.0f;
            }
            v = scale_input_f16(fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane), scaling.y);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                drow[index + 32u * j] = half(v[j]);
            }
        }
    } else {
        for (uint i = tid; i < pc; i += 128u) {
            float val = (i < valid_cols) ? srow[i] : 0.0f;
            drow[i] = half(scale_input_f16(val, scaling.y));
        }
    }
}

// Convert strided [batch, valid_cols] float (with optional FWHT128_in) to scaled half [batch, pc] + float x_scale[batch].
// Dispatched with 1 TG (128 threads) per batch row.
kernel void f32_strided_pad_fwht_scale_f16_batch(device const float *src [[buffer(0)]],
                                                 device half *dst_f16 [[buffer(1)]],
                                                 device float *dst_scales [[buffer(2)]],
                                                 device const uchar *signs [[buffer(3)]],
                                                 constant uint4 &cfg [[buffer(4)]],
                                                 constant ulong &ld_src [[buffer(5)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint sg [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_cols, pc, batch, rot_in_flag}
    uint b = group;
    if (b >= cfg.z) return;
    threadgroup float row_buf[4096];
    threadgroup uint sg_max[4];
    prep_scaled_f16_row(src + ulong(b) * ld_src, dst_f16 + ulong(b) * cfg.y, &dst_scales[b],
                        signs, cfg.x, cfg.y, cfg.w != 0u, sg, lane, row_buf, sg_max);
}

// Unrotated pc <= 4096 variant of f32_strided_pad_fwht_scale_f16_batch (1 TG of 128 threads per batch row).
kernel void f32_strided_pad_scale_f16_batch(device const float *src [[buffer(0)]],
                                            device half *dst_f16 [[buffer(1)]],
                                            device float *dst_scales [[buffer(2)]],
                                            constant uint4 &cfg [[buffer(4)]],
                                            constant ulong &ld_src [[buffer(5)]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_cols, pc, batch, unused}
    uint b = group;
    if (b >= cfg.z) return;
    threadgroup uint sg_max[4];
    prep_scaled_f16_row_norot(src + ulong(b) * ld_src, dst_f16 + ulong(b) * cfg.y, &dst_scales[b],
                              cfg.x, cfg.y, sg, lane, sg_max);
}

inline uchar quant_i8_byte(float v, bool tiny, float inv, uint mode) {
    if (mode == 1u) return 0u;
    if (mode == 2u) return uchar(char(isinf(v) ? (v > 0.0f ? 127 : -127) : 0));
    if (inv <= 0.0f || !isfinite(v)) return 0u;
    float vb = tiny ? ldexp_pow2_f32(v, 64) : v;
    int q = clamp(int(rint(vb * inv)), -127, 127);
    return uchar(char(q));
}

inline uint quant_i8_pack4(float4 v, bool tiny, float inv, uint mode) {
    return uint(quant_i8_byte(v.x, tiny, inv, mode))
         | (uint(quant_i8_byte(v.y, tiny, inv, mode)) << 8u)
         | (uint(quant_i8_byte(v.z, tiny, inv, mode)) << 16u)
         | (uint(quant_i8_byte(v.w, tiny, inv, mode)) << 24u);
}

inline void accum_i8_elem(float x, thread uint &umax, thread bool &local_nan, thread bool &local_inf) {
    uint ax = as_type<uint>(x) & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) local_nan = true;
    else if (ax == 0x7F800000u) local_inf = true;
    else umax = max(umax, ax);
}

inline void accum_i8_vec4(float4 v, thread uint &umax, thread bool &local_nan, thread bool &local_inf) {
    accum_i8_elem(v.x, umax, local_nan, local_inf);
    accum_i8_elem(v.y, umax, local_nan, local_inf);
    accum_i8_elem(v.z, umax, local_nan, local_inf);
    accum_i8_elem(v.w, umax, local_nan, local_inf);
}

inline void i8_quant_params(uint rmax_u, uint rflags,
                            thread float &out_scale, thread bool &out_tiny,
                            thread float &out_inv, thread uint &out_mode) {
    if ((rflags & 1u) != 0u) {
        out_scale = NAN;
        out_tiny = false;
        out_inv = 0.0f;
        out_mode = 1u;
    } else if ((rflags & 2u) != 0u) {
        out_scale = INFINITY;
        out_tiny = false;
        out_inv = 0.0f;
        out_mode = 2u;
    } else if (rmax_u > 0u && rmax_u < 0x7F800000u) {
        float rmax = as_type<float>(rmax_u);
        bool tiny = (rmax_u < 0x05800000u); /* < 2^-116 */
        float rmax_boost = tiny ? ldexp_pow2_f32(rmax, 64) : rmax;
        float sc_boost = rmax_boost / 127.0f;
        out_tiny = tiny;
        out_scale = tiny ? ldexp_pow2_f32(sc_boost, -64) : sc_boost;
        out_inv = 127.0f / rmax_boost;
        out_mode = 0u;
    } else {
        out_scale = 0.0f;
        out_tiny = false;
        out_inv = 0.0f;
        out_mode = 0u;
    }
}

inline void prep_scaled_i8_row_norot(device const float *srow, device int8_t *drow, device float *dst_scale,
                                     uint valid_cols, uint pc, uint sg, uint lane,
                                     threadgroup uint *sg_umax, threadgroup uint *sg_flags) {
    uint tid = 32u * sg + lane;
    uint umax = 0u;
    bool local_nan = false;
    bool local_inf = false;
    float4 vals[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint c0 = 4u * (tid + 128u * j);
        float4 v(0.0f);
        if (c0 < pc) {
            v = float4((c0 + 0u < valid_cols) ? srow[c0 + 0u] : 0.0f,
                       (c0 + 1u < valid_cols) ? srow[c0 + 1u] : 0.0f,
                       (c0 + 2u < valid_cols) ? srow[c0 + 2u] : 0.0f,
                       (c0 + 3u < valid_cols) ? srow[c0 + 3u] : 0.0f);
            accum_i8_vec4(v, umax, local_nan, local_inf);
        }
        vals[j] = v;
    }
    uint sm = simd_max(umax);
    uint sf = (simd_any(local_nan) ? 1u : 0u) | (simd_any(local_inf) ? 2u : 0u);
    if (lane == 0u) {
        sg_umax[sg] = sm;
        sg_flags[sg] = sf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rmax_u = max(max(sg_umax[0], sg_umax[1]), max(sg_umax[2], sg_umax[3]));
    uint rflags = sg_flags[0] | sg_flags[1] | sg_flags[2] | sg_flags[3];
    float scale, inv;
    bool tiny;
    uint mode;
    i8_quant_params(rmax_u, rflags, scale, tiny, inv, mode);
    if (tid == 0u) *dst_scale = scale;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint c0 = 4u * (tid + 128u * j);
        if (c0 < pc) *(device uint *)(drow + c0) = quant_i8_pack4(vals[j], tiny, inv, mode);
    }
}

inline void prep_scaled_i8_row(device const float *srow, device int8_t *drow, device float *dst_scale,
                               device const uchar *signs, uint valid_cols, uint pc, bool rot_in,
                               uint sg, uint lane, threadgroup float *row_buf,
                               threadgroup uint *sg_umax, threadgroup uint *sg_flags) {
    uint tid = 32u * sg + lane;
    uint n_blocks = pc >> 7;
    uint umax = 0u;
    bool local_nan = false;
    bool local_inf = false;

    if (pc <= 4096u) {
        if (rot_in) {
            for (uint bx = sg; bx < n_blocks; bx += 4u) {
                uint blk_off = bx * 128u;
                uint index = blk_off + lane;
                float4 v;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint i = index + 32u * j;
                    v[j] = (i < valid_cols) ? srow[i] : 0.0f;
                }
                v = fwht128_step_f32(apply_fwht128_signs(v, signs, blk_off, lane), lane);
                accum_i8_vec4(v, umax, local_nan, local_inf);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    row_buf[index + 32u * j] = v[j];
                }
            }
        } else {
            for (uint i = tid; i < pc; i += 128u) {
                float val = (i < valid_cols) ? srow[i] : 0.0f;
                accum_i8_elem(val, umax, local_nan, local_inf);
                row_buf[i] = val;
            }
        }
        uint sm = simd_max(umax);
        uint sf = (simd_any(local_nan) ? 1u : 0u) | (simd_any(local_inf) ? 2u : 0u);
        if (lane == 0u) {
            sg_umax[sg] = sm;
            sg_flags[sg] = sf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rmax_u = max(max(sg_umax[0], sg_umax[1]), max(sg_umax[2], sg_umax[3]));
        uint rflags = sg_flags[0] | sg_flags[1] | sg_flags[2] | sg_flags[3];
        float scale, inv;
        bool tiny;
        uint mode;
        i8_quant_params(rmax_u, rflags, scale, tiny, inv, mode);
        if (tid == 0u) *dst_scale = scale;
        for (uint idx = tid; idx < (pc >> 2); idx += 128u) {
            uint c0 = 4u * idx;
            if (mode == 1u) {
                *(device uint *)(drow + c0) = 0u;
            } else {
                float4 vf(row_buf[c0], row_buf[c0 + 1u], row_buf[c0 + 2u], row_buf[c0 + 3u]);
                *(device uint *)(drow + c0) = quant_i8_pack4(vf, tiny, inv, mode);
            }
        }
        return;
    }

    if (rot_in) {
        for (uint bx = sg; bx < n_blocks; bx += 4u) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < valid_cols) ? srow[i] : 0.0f;
            }
            v = fwht128_step_f32(apply_fwht128_signs(v, signs, blk_off, lane), lane);
            accum_i8_vec4(v, umax, local_nan, local_inf);
        }
    } else {
        for (uint i = tid; i < pc; i += 128u) {
            float val = (i < valid_cols) ? srow[i] : 0.0f;
            accum_i8_elem(val, umax, local_nan, local_inf);
        }
    }
    uint sm = simd_max(umax);
    uint sf = (simd_any(local_nan) ? 1u : 0u) | (simd_any(local_inf) ? 2u : 0u);
    if (lane == 0u) {
        sg_umax[sg] = sm;
        sg_flags[sg] = sf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rmax_u = max(max(sg_umax[0], sg_umax[1]), max(sg_umax[2], sg_umax[3]));
    uint rflags = sg_flags[0] | sg_flags[1] | sg_flags[2] | sg_flags[3];
    float scale, inv;
    bool tiny;
    uint mode;
    i8_quant_params(rmax_u, rflags, scale, tiny, inv, mode);
    if (tid == 0u) *dst_scale = scale;
    if (mode == 1u) {
        for (uint idx = tid; idx < (pc >> 2); idx += 128u) {
            *(device uint *)(drow + 4u * idx) = 0u;
        }
        return;
    }
    if (rot_in) {
        for (uint bx = sg; bx < n_blocks; bx += 4u) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < valid_cols) ? srow[i] : 0.0f;
            }
            v = fwht128_step_f32(apply_fwht128_signs(v, signs, blk_off, lane), lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                drow[index + 32u * j] = int8_t(quant_i8_byte(v[j], tiny, inv, mode));
            }
        }
    } else {
        for (uint idx = tid; idx < (pc >> 2); idx += 128u) {
            uint c0 = 4u * idx;
            float4 vf((c0 + 0u < valid_cols) ? srow[c0 + 0u] : 0.0f,
                      (c0 + 1u < valid_cols) ? srow[c0 + 1u] : 0.0f,
                      (c0 + 2u < valid_cols) ? srow[c0 + 2u] : 0.0f,
                      (c0 + 3u < valid_cols) ? srow[c0 + 3u] : 0.0f);
            *(device uint *)(drow + c0) = quant_i8_pack4(vf, tiny, inv, mode);
        }
    }
}

kernel void f32_strided_pad_fwht_scale_i8_batch(device const float *src [[buffer(0)]],
                                                device int8_t *dst_i8 [[buffer(1)]],
                                                device float *dst_scales [[buffer(2)]],
                                                device const uchar *signs [[buffer(3)]],
                                                constant uint4 &cfg [[buffer(4)]],
                                                constant ulong &ld_src [[buffer(5)]],
                                                uint group [[threadgroup_position_in_grid]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    uint b = group;
    if (b >= cfg.z) return;
    threadgroup float row_buf[4096];
    threadgroup uint sg_umax[4];
    threadgroup uint sg_flags[4];
    prep_scaled_i8_row(src + ulong(b) * ld_src, dst_i8 + ulong(b) * cfg.y, &dst_scales[b],
                       signs, cfg.x, cfg.y, cfg.w != 0u, sg, lane, row_buf, sg_umax, sg_flags);
}

kernel void f32_strided_pad_scale_i8_batch(device const float *src [[buffer(0)]],
                                           device int8_t *dst_i8 [[buffer(1)]],
                                           device float *dst_scales [[buffer(2)]],
                                           constant uint4 &cfg [[buffer(4)]],
                                           constant ulong &ld_src [[buffer(5)]],
                                           uint group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    uint b = group;
    if (b >= cfg.z) return;
    threadgroup uint sg_umax[4];
    threadgroup uint sg_flags[4];
    prep_scaled_i8_row_norot(src + ulong(b) * ld_src, dst_i8 + ulong(b) * cfg.y, &dst_scales[b],
                             cfg.x, cfg.y, sg, lane, sg_umax, sg_flags);
}

// Simdgroup MMA dense GEMM kernel: 128 threads (4 SGs), TM=32 x TN=64 x TK=32.
kernel void gemm_f16_mma(device const uint *payload [[buffer(0)]],
                         device const TileRowRate *tile_row_rates [[buffer(1)]],
                         device const uint4 *lut_half2 [[buffer(2)]],
                         device const float *stored_row_scales [[buffer(3)]],
                         device const half *x_f16 [[buffer(4)]],
                         device const float *x_scales [[buffer(5)]],
                         device float *y [[buffer(6)]],
                         constant uint4 &cfg [[buffer(7)]],
                         constant uint2 &dims_pad [[buffer(8)]],
                         constant ulong &ld_y [[buffer(9)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {k_tiles, pr_valid_rows_for_write, batch, unused}, dims_pad = {pc, pr}
    threadgroup uchar smem[12288];
    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm = (threadgroup half *)(smem + 4096u);
    threadgroup half *X_sm = (threadgroup half *)(smem + 4096u + 5120u);

    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 4u; i += 128u) {
        lut_tg4[i] = load_lut_h2x4_dev(lut_half2, i);
    }

    uint m_base = group.y * 32u;
    uint n_base = group.x * 64u;
    uint active_nr = (dims_pad.y + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = tile_row_rates[tr];
        nc = variable_rate ? row.nc : static_nc;
        fb = variable_rate ? row.fine_bits : static_fine_bits;
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint pc = dims_pad.x;
    uint k_tiles = cfg.x;
    device const uint *tile_base = payload + (valid_tr ? row.word_offset : 0ull);
    threadgroup uint *w_tg_u32 = (threadgroup uint *)(W_sm + (16u * sg + r) * 40u + half_id * 16u);

    for (uint k0 = 0u; k0 < k_tiles; k0 += 2u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint k = k0 + half_id;
        if (valid_tr && k < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(k) * stride_words, r, half_base, prev_lane,
                                   nc, fb, row.fine_delta, rp, lut_tg, lut_shift, lut_mask, w_tg_u32);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg_u32[p] = 0u;
        }

        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            uint idx = tid + it * 128u;
            uint xm = idx >> 3u;
            uint xk = (idx & 7u) * 4u;
            uint mg = m_base + xm;
            uint kg = k0 * 16u + xk;
            half4 hv = (mg < cfg.z && kg < pc)
                           ? *(device const half4 *)(x_f16 + ulong(mg) * pc + kg)
                           : half4(0.0h);
            *(threadgroup half4 *)(X_sm + xm * 40u + xk) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], b[4];
            simdgroup_load(a[0], X_sm + (16u * sg_m + 0u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(a[1], X_sm + (16u * sg_m + 8u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(b[0], W_sm + (32u * sg_n + 0u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_sm + (32u * sg_n + 8u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[2], W_sm + (32u * sg_n + 16u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[3], W_sm + (32u * sg_n + 24u) * 40u + kk, 40u, ulong2(0, 0), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni],
                            C_sm + (16u * sg_m + 8u * mi) * 64u + (32u * sg_n + 8u * ni),
                            64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint mg = m_base + m;
        uint ng = n_base + n;
        if (mg < cfg.z && ng < cfg.y) {
            y[ulong(mg) * ld_y + ng] = scale_dot(C_sm[idx], stored_row_scales[ng], x_scales[mg]);
        }
    }
}

inline int moe_resolve_slot(int32_t raw_id, device const int32_t *expert_to_slot,
                            constant MetalMoeArgs &ma, device const MetalMoeSlot *slots) {
    int32_t slot = raw_id;
    if (ma.n_logical_experts > 0u) {
        if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) return -1;
        slot = expert_to_slot[raw_id];
    }
    if (slot < 0 || uint(slot) >= ma.n_slots) return -1;
    if (slots[slot].valid == 0u) return -1;
    return slot;
}

kernel void moe_fwht_pre_pairs_f32(device const int32_t *ids [[buffer(0)]],
                                   device const int32_t *expert_to_slot [[buffer(1)]],
                                   device const MetalMoeSlot *slots [[buffer(2)]],
                                   device const uchar *signs_base [[buffer(3)]],
                                   device const float *x [[buffer(4)]],
                                   device float *x_rot [[buffer(5)]],
                                   constant MetalMoeArgs &ma [[buffer(6)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint p  = group.y * 8u + sg;
    uint bx = group.x;
    if (p >= ma.n_pairs) return;
    uint t  = p / ma.top_k;
    uint s  = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    if (slot < 0) return;

    MetalMoeSlot sl = slots[slot];
    uint blk_off = bx * 128u;
    if (blk_off >= sl.pc) return;
    uint index = blk_off + lane;
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device float *drow = x_rot + ulong(p) * ma.pc_max;
    float4 v;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < ma.valid_cols) ? srow[i] : 0.0f;
    }
    if ((sl.flags & 1u) != 0u) {
        device const uchar *sin = signs_base + sl.signs_in_off_bytes;
        float4 sign = load_fwht128_signs(sin, blk_off, lane);
        v = fwht128_step_f32(v * sign, lane);
    }
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) drow[index + 32u * j] = v[j];
}

// Rotate each unique [n_tokens, n_x_slots, valid_cols] input once into tight [n_tokens * n_x_slots, pc_max].
kernel void moe_fwht_pre_unique_f32(device const uchar *signs [[buffer(0)]],
                                    device const float *x [[buffer(1)]],
                                    device float *x_rot [[buffer(2)]],
                                    constant MetalMoeArgs &ma [[buffer(3)]],
                                    constant uint &n_tokens [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint u = group.y * 8u + sg;
    uint bx = group.x;
    uint n_unique = n_tokens * ma.n_x_slots;
    if (u >= n_unique) return;
    uint blk_off = bx * 128u;
    if (blk_off >= ma.pc_max) return;
    uint t = u / ma.n_x_slots;
    uint sx = u % ma.n_x_slots;
    uint index = blk_off + lane;
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device float *drow = x_rot + ulong(u) * ma.pc_max;
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < ma.valid_cols) ? srow[i] : 0.0f;
    }
    v = fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) drow[index + 32u * j] = v[j];
}

// Split-K MoE GEMV body: 1 tile-row/TG, NSG = 4..16 SGs per TG (host-sized). allow_rot enables the fused
// FWHT128_in branch, which stages NSG rotated 128-col blocks in x_sm (NSG * 512 B, host-sized).
template <bool HasF2Tg, typename LutPtr>
inline void moe_gemv_kloop(device const uint *slot_payload, device const uchar *signs_base,
                           device const float *x_src, thread const TileRowRate &row,
                           thread const MetalMoeSlot &sl, constant MetalMoeArgs &ma, LutPtr lut2,
                           threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                           threadgroup float *x_sm,
                           uint r, uint half_base, uint prev_lane,
                           uint nc, uint fb, thread const RingRowPlan &rp, uint lshift, uint lmask,
                           uint sg, uint lane, uint nsg, bool allow_rot, bool uniform, uint k_tiles,
                           uint x_limit, bool aligned_x16, thread GemvRowAcc &ra) {
    if (allow_rot && !ma.x_is_rot_buf && ((sl.flags & 1u) != 0u)) {
        device const uchar *sin = signs_base + sl.signs_in_off_bytes;
        for (uint b0 = 0u, n_blocks = sl.pc >> 7; b0 < n_blocks; b0 += nsg) {
            uint bx = b0 + sg;
            if (bx < n_blocks) {
                uint blk_off = bx * 128u;
                uint index = blk_off + lane;
                float4 v;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint i = index + 32u * j;
                    v[j] = (i < ma.valid_cols) ? x_src[i] : 0.0f;
                }
                v = fwht128_step_f32(v * load_fwht128_signs(sin, blk_off, lane), lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    x_sm[sg * 128u + lane + 32u * j] = v[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint k_base = b0 * 8u;
            uint k_end = min(k_base + 8u * nsg, k_tiles);
            for (uint k = k_base + 2u * sg + (lane >> 4); k < k_end; k += 2u * nsg) {
                device const uint *tile = slot_payload + row.word_offset + ulong(k) * (nc / 2u + 8u * fb);
                eval_tile_row_xptr_acc_tg<HasF2Tg>(tile, lut2, r, half_base, prev_lane, nc, fb, uniform, row.fine_delta,
                                                   rp, lshift, lmask, f2_tg, f3_tg,
                                                   (threadgroup const float4 *)(x_sm + (k - k_base) * 16u), ra);
            }
            if (b0 + nsg < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint stride_words = nc / 2u + 8u * fb;
        uint k_step = 2u * nsg;
        uint k = 2u * sg + (lane >> 4);
        if (k < k_tiles) {
            device const uint *row_payload = slot_payload + row.word_offset;
            device const uint *tile_cur = row_payload + ulong(k) * stride_words;
            RawTileWords cur{};
            load_tile_raw(tile_cur, r, nc, fb, rp, cur);
            for (; k < k_tiles; ) {
                uint kn = k + k_step;
                device const uint *tile_nxt = row_payload + ulong(kn) * stride_words;
                RawTileWords nxt{};
                if (kn < k_tiles) load_tile_raw(tile_nxt, r, nc, fb, rp, nxt);
                uint c0 = k * 16u;
                float4 xv[4];
                if (aligned_x16 && c0 + 16u <= x_limit) {
                    device const float4 *xp = (device const float4 *)(x_src + c0);
                    xv[0] = xp[0];
                    xv[1] = xp[1];
                    xv[2] = xp[2];
                    xv[3] = xp[3];
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        uint base = c0 + 4u * j;
                        xv[j] = float4((base + 0u < x_limit) ? x_src[base + 0u] : 0.0f,
                                       (base + 1u < x_limit) ? x_src[base + 1u] : 0.0f,
                                       (base + 2u < x_limit) ? x_src[base + 2u] : 0.0f,
                                       (base + 3u < x_limit) ? x_src[base + 3u] : 0.0f);
                    }
                }
                eval_tile_raw_acc_f32<HasF2Tg>(tile_cur, cur, lut2, r, half_base, prev_lane, nc, fb, uniform,
                                               row.fine_delta, rp, lshift, lmask, f2_tg, f3_tg, xv, ra);
                tile_cur = tile_nxt;
                cur = nxt;
                k = kn;
            }
        }
    }
}

inline void moe_gemv_run_lut(constant const uint *lut_pool_base, ulong lut_off_elems,
                             threadgroup uint4 *, threadgroup half2 *,
                             threadgroup half2 *, uint, uint, uint,
                             device const uint *slot_payload, device const uchar *signs_base,
                             device const float *x_src, thread const TileRowRate &row,
                             thread const MetalMoeSlot &sl, constant MetalMoeArgs &ma,
                             threadgroup float *x_sm, uint r, uint half_base, uint prev_lane,
                             uint nc, uint fb, thread const RingRowPlan &rp, uint lshift, uint lmask,
                             uint sg, uint lane, uint nsg, bool allow_rot, bool uniform, uint k_tiles,
                             uint x_limit, bool aligned_x16, thread GemvRowAcc &ra) {
    if (lut_is_e2m1) {
        constant const uchar *slot_u8 = (constant const uchar *)advance_lut_pool_const(lut_pool_base, lut_off_elems);
        if (uniform && fb <= 1u) {
            moe_gemv_kloop<false>(slot_payload, signs_base, x_src, row, sl, ma, PackedE2M1SubConstLut{slot_u8},
                                  nullptr, nullptr, x_sm, r, half_base, prev_lane, nc, fb, rp, lshift, lmask,
                                  sg, lane, nsg, allow_rot, uniform, k_tiles, x_limit, aligned_x16, ra);
            ra.c *= 4096.0f;
        } else {
            moe_gemv_kloop<false>(slot_payload, signs_base, x_src, row, sl, ma, PackedE2M1NormConstLut{slot_u8},
                                  nullptr, nullptr, x_sm, r, half_base, prev_lane, nc, fb, rp, lshift, lmask,
                                  sg, lane, nsg, allow_rot, uniform, k_tiles, x_limit, aligned_x16, ra);
        }
    } else {
        moe_gemv_kloop<false>(slot_payload, signs_base, x_src, row, sl, ma, lut_pool_base + lut_off_elems, nullptr, nullptr,
                              x_sm, r, half_base, prev_lane, nc, fb, rp, lshift, lmask, sg, lane, nsg,
                              allow_rot, uniform, k_tiles, x_limit, aligned_x16, ra);
    }
}

inline void moe_gemv_fill_lut(constant const uint *, ulong, threadgroup uint4 *, threadgroup half2 *,
                              uint, uint, uint, bool, uint) {}

inline void moe_gemv_fill_lut(device const uint *lut_pool_base, ulong lut_off_elems, threadgroup uint4 *table,
                              threadgroup half2 *fine_tg, uint tid, uint nthr, uint lmask,
                              bool uniform, uint fb) {
    device const void *slot_lut = advance_lut_pool_dev(lut_pool_base, lut_off_elems);
    for (uint i = tid; i <= lmask / 4u; i += nthr) table[i] = load_lut_h2x4_dev(slot_lut, i);
    if (uniform) {
        if (fb == 3u) {
            for (uint i = tid; i < 64u; i += nthr) {
                uint u0 = (i & 3u) | ((i >> 2u) & 4u);
                uint u1 = ((i >> 2u) & 3u) | ((i >> 3u) & 4u);
                fine_tg[i] = half2(u0, u1) - 3.5h;
            }
        }
        if ((fb == 2u || fb == 6u) && tid < 16u) {
            fine_tg[tid] = half2(uint2(tid, tid >> 2u) & 3u) - 1.5h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void moe_gemv_run_lut(device const uint *lut_pool_base, ulong lut_off_elems, threadgroup uint4 *table,
                             threadgroup half2 *f2_tg, threadgroup half2 *f3_tg,
                             uint tid, uint nsg, uint lmask,
                             device const uint *slot_payload, device const uchar *signs_base,
                             device const float *x_src, thread const TileRowRate &row,
                             thread const MetalMoeSlot &sl, constant MetalMoeArgs &ma,
                             threadgroup float *x_sm, uint r, uint half_base, uint prev_lane,
                             uint nc, uint fb, thread const RingRowPlan &rp, uint lshift, uint lmask2,
                             uint sg, uint lane, uint nsg2, bool allow_rot, bool uniform, uint k_tiles,
                             uint x_limit, bool aligned_x16, thread GemvRowAcc &ra) {
    (void)nsg2;
    moe_gemv_fill_lut(lut_pool_base, lut_off_elems, table, f3_tg, tid, 32u * nsg, lmask, uniform, fb);
    moe_gemv_kloop<true>(slot_payload, signs_base, x_src, row, sl, ma, (threadgroup const uint *)table,
                         f2_tg, f3_tg, x_sm, r, half_base, prev_lane, nc, fb, rp, lshift, lmask2,
                         sg, lane, nsg, allow_rot, uniform, k_tiles, x_limit, aligned_x16, ra);
}

template <bool CLUT, typename LutPoolPtr>
inline void moe_gemv_eval_impl(device const uint *payload_words,
                               device const TileRowRate *row_rates_pool,
                               device const float *scales_pool,
                               LutPoolPtr lut_half2_pool,
                               device const MetalMoeSlot *slots,
                               device const int32_t *ids,
                               device const int32_t *expert_to_slot,
                               device const float *x,
                               device float *y,
                               device const uchar *signs_base,
                               constant MetalMoeArgs &ma,
                               threadgroup uint4 *table,
                               threadgroup half2 *f2_tg,
                               threadgroup half2 *f3_tg,
                               threadgroup float *x_sm,
                               threadgroup float (*partial)[16],
                               uint2 group, uint sg, uint lane, uint nsg, bool allow_rot,
                               bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    (void)CLUT;
    uint p = group.y;
    if (p >= ma.n_pairs) return;
    uint t  = p / ma.top_k;
    uint s  = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);

    uint r = lane & 15u;
    uint outRow = 16u * group.x + r;
    device float *y_dst = ma.y_is_rot_buf
                              ? (y + ulong(p) * ma.pr_max)
                              : (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    if (slot < 0) {
        if (!ma.y_is_rot_buf && ((ma.flags & 2u) == 0u) && sg == 0u && lane < 16u && outRow < ma.valid_rows) {
            y_dst[outRow] = 0.0f;
        }
        return;
    }

    MetalMoeSlot sl = slots[slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    if (16u * group.x >= active_rows) return;

    uint tid = 32u * sg + lane;
    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;

    TileRowRate row = row_rates_pool[sl.row_rates_off_elems + group.x];
    uint nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
    uint fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const float *x_src = ma.x_is_rot_buf
                                    ? (x + ulong(p) * ma.pc_max)
                                    : (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    uint k_tiles = sl.pc / 16u;
    uint x_limit = ma.x_is_rot_buf ? sl.pc : ma.valid_cols;
    bool aligned_x16 = (ulong(x_src) & 15ull) == 0ull;
    GemvRowAcc ra = gemv_row_acc_zero();
    moe_gemv_run_lut(lut_half2_pool, sl.lut_half2_off_elems, table, f2_tg, f3_tg,
                     tid, nsg, lmask, slot_payload, signs_base, x_src, row, sl, ma, x_sm, r, half_base, prev_lane,
                     nc, fb, rp, lshift, lmask, sg, lane, nsg, allow_rot, uniform,
                     k_tiles, x_limit, aligned_x16, ra);
    float acc = gemv_row_acc_finish(ra, fb, uniform, row.fine_delta);
    acc += simd_shuffle_xor(acc, 16u);
    if (lane < 16u) partial[sg][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u && outRow < active_rows) {
        float sum = 0.0f;
        for (uint i = 0u; i < nsg; ++i) sum += partial[i][r];
        y_dst[outRow] = sum * scales_pool[sl.scales_off_elems + outRow];
    }
}

// NSG == 4 (the common case once the grid already holds >= 4096 SGs) is inlined with a literal so the
// split-K stride, LUT copy and reduction compile to constants as in the fixed 4-SG kernel.
#define FTQ_MOE_GEMV_CALL(CLUT, TAB, F2, F3, X_SM, ALLOW_ROT, UNIFORM, NC, FB, LS, LM)                               \
    if (nsg == 4u) {                                                                                                 \
        moe_gemv_eval_impl<CLUT>(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids,             \
                                 expert_to_slot, x, y, signs_base, ma, TAB, F2, F3, X_SM, partial, group, sg,        \
                                 lane, 4u, ALLOW_ROT, UNIFORM, NC, FB, LS, LM);                                      \
    } else {                                                                                                         \
        moe_gemv_eval_impl<CLUT>(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids,             \
                                 expert_to_slot, x, y, signs_base, ma, TAB, F2, F3, X_SM, partial, group, sg,        \
                                 lane, nsg, ALLOW_ROT, UNIFORM, NC, FB, LS, LM);                                     \
    }

#define FTQ_MOE_GEMV_ARGS(LUT_TYPE)                                                                         \
    device const uint *payload_words [[buffer(0)]], device const TileRowRate *row_rates_pool [[buffer(1)]], \
    device const float *scales_pool [[buffer(2)]], LUT_TYPE lut_half2_pool [[buffer(3)]],                   \
    device const MetalMoeSlot *slots [[buffer(4)]], device const int32_t *ids [[buffer(5)]],                \
    device const int32_t *expert_to_slot [[buffer(6)]], device const float *x [[buffer(7)]],                \
    device float *y [[buffer(8)]], constant MetalMoeArgs &ma [[buffer(9)]],                                 \
    device const uchar *signs_base [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],            \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                    \
    uint nsg [[simdgroups_per_threadgroup]]

// Rotation-capable kernels: x_sm4 holds NSG rotated 128-col blocks (host sets NSG * 512 B at threadgroup(0)).
kernel void moe_gemm_f32_pairs(FTQ_MOE_GEMV_ARGS(device const uint *), threadgroup float4 *x_sm4 [[threadgroup(0)]]) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(false, table, nullptr, nullptr, (threadgroup float *)x_sm4, true, false, 0u, 0u, 0u, 0u)
}

kernel void moe_gemv_f32_uniform(FTQ_MOE_GEMV_ARGS(device const uint *), threadgroup float4 *x_sm4 [[threadgroup(0)]]) {
    threadgroup uint4 table[256];
    threadgroup half2 fine_tg[64];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(false, table, fine_tg, fine_tg, (threadgroup float *)x_sm4, true, true, static_nc, static_fine_bits, lut_shift, lut_mask)
}

kernel void moe_gemv_f32_uniform_clut(FTQ_MOE_GEMV_ARGS(constant uint *), threadgroup float4 *x_sm4 [[threadgroup(0)]]) {
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(true, nullptr, nullptr, nullptr, (threadgroup float *)x_sm4, true, true, static_nc, static_fine_bits, lut_shift, lut_mask)
}

// No-rotation kernels (valid whenever the input FWHT is not fused): no x_sm staging buffer.
kernel void moe_gemm_f32_pairs_norot(FTQ_MOE_GEMV_ARGS(device const uint *)) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(false, table, nullptr, nullptr, nullptr, false, false, 0u, 0u, 0u, 0u)
}

kernel void moe_gemv_f32_uniform_norot(FTQ_MOE_GEMV_ARGS(device const uint *)) {
    threadgroup uint4 table[256];
    threadgroup half2 fine_tg[64];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(false, table, fine_tg, fine_tg, nullptr, false, true, static_nc, static_fine_bits, lut_shift, lut_mask)
}

kernel void moe_gemv_f32_uniform_norot_clut(FTQ_MOE_GEMV_ARGS(constant uint *)) {
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(true, nullptr, nullptr, nullptr, nullptr, false, true, static_nc, static_fine_bits, lut_shift, lut_mask)
}

template <bool HasF2Tg, typename Lut2Type>
inline void moe_gemv_r4_kloop_pair(device const uint *slot_payload, device const float *x_src,
                                   bool valid_tr0, thread const TileRowRate &row0,
                                   bool valid_tr1, thread const TileRowRate &row1,
                                   Lut2Type lut2, threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                                   uint r, uint half_base, uint prev_lane, thread const RingRowPlan &rp,
                                   uint sg, uint nsg, uint k_tiles, uint x_limit, bool aligned_x16,
                                   thread GemvRowAcc &ra0, thread GemvRowAcc &ra1) {
    const uint stride_words = static_nc / 2u + 8u * static_fine_bits;
    device const uint *base0 = slot_payload + (valid_tr0 ? row0.word_offset : 0ull);
    device const uint *base1 = slot_payload + (valid_tr1 ? row1.word_offset : 0ull);
    for (uint k = sg; k < k_tiles; k += nsg) {
        uint c0 = k * 16u;
        float4 xv[4];
        if (aligned_x16 && c0 + 16u <= x_limit) {
            device const float4 *xp = (device const float4 *)(x_src + c0);
            xv[0] = xp[0];
            xv[1] = xp[1];
            xv[2] = xp[2];
            xv[3] = xp[3];
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint base = c0 + 4u * j;
                xv[j] = float4((base + 0u < x_limit) ? x_src[base + 0u] : 0.0f,
                               (base + 1u < x_limit) ? x_src[base + 1u] : 0.0f,
                               (base + 2u < x_limit) ? x_src[base + 2u] : 0.0f,
                               (base + 3u < x_limit) ? x_src[base + 3u] : 0.0f);
            }
        }
        if (valid_tr0) {
            device const uint *t0 = base0 + ulong(k) * stride_words;
            RawTileWords cur0{};
            load_tile_raw(t0, r, static_nc, static_fine_bits, rp, cur0);
            eval_tile_raw_acc_f32<HasF2Tg>(t0, cur0, lut2, r, half_base, prev_lane, static_nc, static_fine_bits, true,
                                           row0.fine_delta, rp, lut_shift, lut_mask, f2_tg, f3_tg, xv, ra0);
        }
        if (valid_tr1) {
            device const uint *t1 = base1 + ulong(k) * stride_words;
            RawTileWords cur1{};
            load_tile_raw(t1, r, static_nc, static_fine_bits, rp, cur1);
            eval_tile_raw_acc_f32<HasF2Tg>(t1, cur1, lut2, r, half_base, prev_lane, static_nc, static_fine_bits, true,
                                           row1.fine_delta, rp, lut_shift, lut_mask, f2_tg, f3_tg, xv, ra1);
        }
    }
}

inline void moe_gemv_r4_run_pair(constant const uint *lut_pool_base, ulong lut_off_elems,
                                 threadgroup const uint *, threadgroup const half2 *,
                                 device const uint *slot_payload, device const float *x_src,
                                 bool valid_tr0, thread const TileRowRate &row0,
                                 bool valid_tr1, thread const TileRowRate &row1,
                                 uint r, uint half_base, uint prev_lane, thread const RingRowPlan &rp,
                                 uint sg, uint nsg, uint k_tiles, uint x_limit, bool aligned_x16,
                                 thread GemvRowAcc &ra0, thread GemvRowAcc &ra1) {
    if (lut_is_e2m1) {
        constant const uchar *slot_u8 = (constant const uchar *)advance_lut_pool_const(lut_pool_base, lut_off_elems);
        if (static_fine_bits <= 1u) {
            moe_gemv_r4_kloop_pair<false>(slot_payload, x_src, valid_tr0, row0, valid_tr1, row1,
                                          PackedE2M1SubConstLut{slot_u8}, nullptr, nullptr,
                                          r, half_base, prev_lane, rp, sg, nsg, k_tiles, x_limit, aligned_x16,
                                          ra0, ra1);
            ra0.c *= 4096.0f;
            ra1.c *= 4096.0f;
        } else {
            moe_gemv_r4_kloop_pair<false>(slot_payload, x_src, valid_tr0, row0, valid_tr1, row1,
                                          PackedE2M1NormConstLut{slot_u8}, nullptr, nullptr,
                                          r, half_base, prev_lane, rp, sg, nsg, k_tiles, x_limit, aligned_x16,
                                          ra0, ra1);
        }
    } else {
        moe_gemv_r4_kloop_pair<false>(slot_payload, x_src, valid_tr0, row0, valid_tr1, row1,
                                      lut_pool_base + lut_off_elems, nullptr, nullptr,
                                      r, half_base, prev_lane, rp, sg, nsg, k_tiles, x_limit, aligned_x16,
                                      ra0, ra1);
    }
}

inline void moe_gemv_r4_run_pair(device const uint *, ulong,
                                 threadgroup const uint *table_u32, threadgroup const half2 *fine_tg,
                                 device const uint *slot_payload, device const float *x_src,
                                 bool valid_tr0, thread const TileRowRate &row0,
                                 bool valid_tr1, thread const TileRowRate &row1,
                                 uint r, uint half_base, uint prev_lane, thread const RingRowPlan &rp,
                                 uint sg, uint nsg, uint k_tiles, uint x_limit, bool aligned_x16,
                                 thread GemvRowAcc &ra0, thread GemvRowAcc &ra1) {
    moe_gemv_r4_kloop_pair<true>(slot_payload, x_src, valid_tr0, row0, valid_tr1, row1,
                                 table_u32, fine_tg, fine_tg,
                                 r, half_base, prev_lane, rp, sg, nsg, k_tiles, x_limit, aligned_x16,
                                 ra0, ra1);
}

// Multi-tile-row unrotated MoE decode: 4 tile-rows (64 rows) per TG with 4x intra-simdgroup x-register reuse
// (uniform 32-lane x broadcast across both half-simdgroups and 2 tile-rows per lane) and uniform barriers.
template <uint NSG, bool CLUT, typename LutPoolPtr>
inline void moe_gemv_norot_r4_body(device const uint *payload_words, device const TileRowRate *row_rates_pool,
                                   device const float *scales_pool, LutPoolPtr lut_half2_pool,
                                   device const MetalMoeSlot *slots, device const int32_t *ids,
                                   device const int32_t *expert_to_slot, device const float *x, device float *y,
                                   device const uchar *signs_base, constant MetalMoeArgs &ma,
                                   threadgroup uint4 *table, threadgroup half2 *fine_tg,
                                   threadgroup float *part_flat,
                                   uint2 group, uint sg, uint lane) {
    (void)signs_base;
    uint p = group.y;
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);

    const uint nthr = 32u * NSG;
    const uint tid = 32u * sg + lane;
    const uint tr_base = 4u * group.x;
    device float *y_dst = ma.y_is_rot_buf
                              ? (y + ulong(p) * ma.pr_max)
                              : (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    if (slot < 0) {
        if (!ma.y_is_rot_buf && ((ma.flags & 2u) == 0u)) {
            for (uint idx = tid; idx < 64u; idx += nthr) {
                uint outRow = 16u * tr_base + idx;
                if (outRow < ma.valid_rows) y_dst[outRow] = 0.0f;
            }
        }
        return;
    }

    MetalMoeSlot sl = slots[slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    if (16u * tr_base >= active_rows) return;

    if (!CLUT) {
        moe_gemv_fill_lut(lut_half2_pool, sl.lut_half2_off_elems, table, fine_tg, tid, nthr,
                          lut_mask, true, static_fine_bits);
    }

    const uint h_id = lane >> 4;
    const uint r = lane & 15u;
    const uint half_base = lane & 16u;
    const uint prev_lane = half_base | ((r - 1u) & 15u);
    const uint tr0 = tr_base + h_id;
    const uint tr1 = tr_base + 2u + h_id;
    const bool valid_tr0 = (16u * tr0 < active_rows);
    const bool valid_tr1 = (16u * tr1 < active_rows);
    TileRowRate row0 = valid_tr0 ? row_rates_pool[sl.row_rates_off_elems + tr0] : TileRowRate{};
    TileRowRate row1 = valid_tr1 ? row_rates_pool[sl.row_rates_off_elems + tr1] : TileRowRate{};
    RingRowPlan rp{};
    if (static_nc != 32u && static_nc <= 48u) rp = make_ring_row_plan(r, static_nc);

    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const float *x_src = ma.x_is_rot_buf
                                    ? (x + ulong(p) * ma.pc_max)
                                    : (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    uint k_tiles = sl.pc / 16u;
    uint x_limit = ma.x_is_rot_buf ? sl.pc : ma.valid_cols;
    bool aligned_x16 = (ulong(x_src) & 15ull) == 0ull;
    GemvRowAcc ra0 = gemv_row_acc_zero();
    GemvRowAcc ra1 = gemv_row_acc_zero();
    moe_gemv_r4_run_pair(lut_half2_pool, sl.lut_half2_off_elems, (threadgroup const uint *)table, fine_tg,
                         slot_payload, x_src, valid_tr0, row0, valid_tr1, row1,
                         r, half_base, prev_lane, rp, sg, NSG, k_tiles, x_limit, aligned_x16, ra0, ra1);
    float acc0 = valid_tr0 ? gemv_row_acc_finish(ra0, static_fine_bits, true, row0.fine_delta) : 0.0f;
    float acc1 = valid_tr1 ? gemv_row_acc_finish(ra1, static_fine_bits, true, row1.fine_delta) : 0.0f;
    part_flat[sg * 64u + h_id * 16u + r] = acc0;
    part_flat[sg * 64u + (2u + h_id) * 16u + r] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u; idx += nthr) {
        uint outRow = 16u * tr_base + idx;
        if (outRow < active_rows) {
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < NSG; ++i) sum += part_flat[i * 64u + idx];
            y_dst[outRow] = sum * scales_pool[sl.scales_off_elems + outRow];
        }
    }
}

kernel void moe_gemv_f32_uniform_norot_r4_s4(FTQ_MOE_GEMV_ARGS(device const uint *)) {
    threadgroup uint4 table[256];
    threadgroup half2 fine_tg[64];
    threadgroup float partial[4u][64u];
    (void)nsg;
    moe_gemv_norot_r4_body<4u, false>(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids,
                                      expert_to_slot, x, y, signs_base, ma, table, fine_tg, &partial[0][0], group, sg, lane);
}

kernel void moe_gemv_f32_uniform_norot_r4_s8(FTQ_MOE_GEMV_ARGS(device const uint *)) {
    threadgroup uint4 table[256];
    threadgroup half2 fine_tg[64];
    threadgroup float partial[8u][64u];
    (void)nsg;
    moe_gemv_norot_r4_body<8u, false>(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids,
                                      expert_to_slot, x, y, signs_base, ma, table, fine_tg, &partial[0][0],
                                      group, sg, lane);
}

kernel void moe_gemv_f32_uniform_norot_r4_clut_s4(FTQ_MOE_GEMV_ARGS(constant uint *)) {
    threadgroup float partial[4u][64u];
    (void)nsg;
    moe_gemv_norot_r4_body<4u, true>(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids,
                                     expert_to_slot, x, y, signs_base, ma, nullptr, nullptr, &partial[0][0], group, sg, lane);
}

kernel void moe_gemv_f32_uniform_norot_r4_clut_s8(FTQ_MOE_GEMV_ARGS(constant uint *)) {
    threadgroup float partial[8u][64u];
    (void)nsg;
    moe_gemv_norot_r4_body<8u, true>(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids,
                                     expert_to_slot, x, y, signs_base, ma, nullptr, nullptr, &partial[0][0],
                                     group, sg, lane);
}
#undef FTQ_MOE_GEMV_ARGS
#undef FTQ_MOE_GEMV_CALL

kernel void moe_zero_u32(device uint *buf [[buffer(0)]],
                         constant uint &n [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n) buf[gid] = 0u;
}

kernel void moe_hist_pairs(device const int32_t *ids [[buffer(0)]],
                           device const int32_t *expert_to_slot [[buffer(1)]],
                           device const MetalMoeSlot *slots [[buffer(2)]],
                           device atomic_uint *slot_count [[buffer(3)]],
                           constant MetalMoeArgs &ma [[buffer(4)]],
                           uint p [[thread_position_in_grid]]) {
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    if (slot >= 0) {
        atomic_fetch_add_explicit(&slot_count[slot], 1u, memory_order_relaxed);
    }
}

// 1 TG of 256 threads computes exclusive prefix sum, resets cursors, and emits 32-token MetalMoeTiles.
kernel void moe_scan_emit_tiles(device const uint *slot_count [[buffer(0)]],
                                device uint *slot_off [[buffer(1)]],
                                device uint *slot_cursor [[buffer(2)]],
                                device MetalMoeTile *m_tiles [[buffer(3)]],
                                device uint *totals [[buffer(4)]],
                                constant MetalMoeArgs &ma [[buffer(5)]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_pos[8];
    threadgroup uint sg_til[8];
    uint tid = 32u * sg + lane;
    uint run_pos = 0u;
    uint run_til = 0u;
    uint tm = ma.tile_m ? ma.tile_m : 32u;
    for (uint base = 0u; base < ma.n_slots; base += 256u) {
        uint e = base + tid;
        uint c = (e < ma.n_slots) ? slot_count[e] : 0u;
        uint nt = (c > 0u) ? ((c + tm - 1u) / tm) : 0u;
        uint ep = simd_prefix_exclusive_sum(c);
        uint et = simd_prefix_exclusive_sum(nt);
        if (lane == 31u) {
            sg_pos[sg] = ep + c;
            sg_til[sg] = et + nt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off_pos = 0u, sg_off_til = 0u, chunk_pos = 0u, chunk_til = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (i < sg) {
                sg_off_pos += sg_pos[i];
                sg_off_til += sg_til[i];
            }
            chunk_pos += sg_pos[i];
            chunk_til += sg_til[i];
        }
        uint pos0 = run_pos + sg_off_pos + ep;
        uint til0 = run_til + sg_off_til + et;
        if (e < ma.n_slots) {
            slot_off[e] = pos0;
            slot_cursor[e] = 0u;
            for (uint k = 0u; k < nt; ++k) {
                uint rem = c - tm * k;
                m_tiles[til0 + k] = {e, pos0 + tm * k, min(tm, rem), 0u};
            }
        }
        run_pos += chunk_pos;
        run_til += chunk_til;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        totals[0] = run_til;
        totals[1] = run_pos;
    }
}

kernel void moe_scatter_pairs(device const int32_t *ids [[buffer(0)]],
                              device const int32_t *expert_to_slot [[buffer(1)]],
                              device const MetalMoeSlot *slots [[buffer(2)]],
                              device const uint *slot_off [[buffer(3)]],
                              device atomic_uint *slot_cursor [[buffer(4)]],
                              device uint *sorted_pair [[buffer(5)]],
                              constant MetalMoeArgs &ma [[buffer(6)]],
                              uint p [[thread_position_in_grid]]) {
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    if (slot >= 0) {
        uint idx = slot_off[slot] + atomic_fetch_add_explicit(&slot_cursor[slot], 1u, memory_order_relaxed);
        sorted_pair[idx] = p;
    }
}

// Fused single-TG routing for n_slots <= 256 (256..1024 threads, multiple of 32): zero + histogram + exclusive scan
// + 32-token tile emit + scatter in one dispatch. Matches moe_zero_u32 + moe_hist_pairs + moe_scan_emit_tiles + moe_scatter_pairs,
// including slot-ordered m_tiles and totals = {n_tiles, n_valid}; missing pairs (slot < 0) are skipped.
kernel void moe_route_map_tiles(device const int32_t *ids [[buffer(0)]],
                                device const int32_t *expert_to_slot [[buffer(1)]],
                                device const MetalMoeSlot *slots [[buffer(2)]],
                                device uint *sorted_pair [[buffer(3)]],
                                device MetalMoeTile *m_tiles [[buffer(4)]],
                                device uint *totals [[buffer(5)]],
                                constant MetalMoeArgs &ma [[buffer(6)]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint n_threads [[threads_per_threadgroup]]) {
    threadgroup atomic_uint tg_count[256];
    threadgroup atomic_uint tg_cursor[256];
    threadgroup uint tg_off[256];
    threadgroup uint sg_pos[8];
    threadgroup uint sg_til[8];
    uint tid = 32u * sg + lane;
    if (tid < 256u) {
        atomic_store_explicit(&tg_count[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cursor[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < ma.n_pairs; p += n_threads) {
        uint t = p / ma.top_k;
        uint s = p - t * ma.top_k;
        int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
        int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
        if (slot >= 0) atomic_fetch_add_explicit(&tg_count[slot], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive scan over the 256 slot counters by the first 8 SGs.
    uint tm = ma.tile_m ? ma.tile_m : 32u;
    uint c = (tid < ma.n_slots) ? atomic_load_explicit(&tg_count[tid], memory_order_relaxed) : 0u;
    uint nt = (c > 0u) ? ((c + tm - 1u) / tm) : 0u;
    uint ep = simd_prefix_exclusive_sum(c);
    uint et = simd_prefix_exclusive_sum(nt);
    if (sg < 8u && lane == 31u) {
        sg_pos[sg] = ep + c;
        sg_til[sg] = et + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        uint pos0 = ep, til0 = et, n_valid = 0u, n_tiles = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (i < sg) {
                pos0 += sg_pos[i];
                til0 += sg_til[i];
            }
            n_valid += sg_pos[i];
            n_tiles += sg_til[i];
        }
        tg_off[tid] = pos0;
        for (uint k = 0u; k < nt; ++k) {
            m_tiles[til0 + k] = {tid, pos0 + tm * k, min(tm, c - tm * k), 0u};
        }
        if (tid == 0u) {
            totals[0] = n_tiles;
            totals[1] = n_valid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < ma.n_pairs; p += n_threads) {
        uint t = p / ma.top_k;
        uint s = p - t * ma.top_k;
        int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
        int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
        if (slot >= 0) {
            sorted_pair[tg_off[slot] + atomic_fetch_add_explicit(&tg_cursor[slot], 1u, memory_order_relaxed)] = p;
        }
    }
}

// 1 TG (128 threads) per sorted pair pos in [0, n_valid).
kernel void moe_prep_sorted_f16(device const uint *sorted_pair [[buffer(0)]],
                                device const uint *totals [[buffer(1)]],
                                device const int32_t *ids [[buffer(2)]],
                                device const int32_t *expert_to_slot [[buffer(3)]],
                                device const MetalMoeSlot *slots [[buffer(4)]],
                                device const uchar *signs_base [[buffer(5)]],
                                device const float *x [[buffer(6)]],
                                device half *x_sorted_f16 [[buffer(7)]],
                                device float *x_scales [[buffer(8)]],
                                constant MetalMoeArgs &ma [[buffer(9)]],
                                uint pos [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint n_valid = totals[1];
    if (pos >= n_valid) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    MetalMoeSlot sl = slots[slot];
    bool rot_in = (sl.flags & 1u) != 0u;
    device const uchar *sin = signs_base + sl.signs_in_off_bytes;
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device half *drow = x_sorted_f16 + ulong(pos) * ma.pc_max;
    threadgroup float row_buf[4096];
    threadgroup uint sg_max[4];
    prep_scaled_f16_row(srow, drow, &x_scales[pos], sin, ma.valid_cols, sl.pc, rot_in,
                        sg, lane, row_buf, sg_max);
}

// Unrotated pc_max <= 4096 variant of moe_prep_sorted_f16 (1 TG of 128 threads per sorted pair pos).
kernel void moe_prep_sorted_f16_norot(device const uint *sorted_pair [[buffer(0)]],
                                      device const uint *totals [[buffer(1)]],
                                      device const int32_t *ids [[buffer(2)]],
                                      device const int32_t *expert_to_slot [[buffer(3)]],
                                      device const MetalMoeSlot *slots [[buffer(4)]],
                                      device const float *x [[buffer(6)]],
                                      device half *x_sorted_f16 [[buffer(7)]],
                                      device float *x_scales [[buffer(8)]],
                                      constant MetalMoeArgs &ma [[buffer(9)]],
                                      uint pos [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint n_valid = totals[1];
    if (pos >= n_valid) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    threadgroup uint sg_max[4];
    prep_scaled_f16_row_norot(srow, x_sorted_f16 + ulong(pos) * ma.pc_max, &x_scales[pos], ma.valid_cols,
                              slots[slot].pc, sg, lane, sg_max);
}

kernel void moe_prep_sorted_i8(device const uint *sorted_pair [[buffer(0)]],
                               device const uint *totals [[buffer(1)]],
                               device const int32_t *ids [[buffer(2)]],
                               device const int32_t *expert_to_slot [[buffer(3)]],
                               device const MetalMoeSlot *slots [[buffer(4)]],
                               device const uchar *signs_base [[buffer(5)]],
                               device const float *x [[buffer(6)]],
                               device int8_t *x_sorted_i8 [[buffer(7)]],
                               device float *x_scales [[buffer(8)]],
                               constant MetalMoeArgs &ma [[buffer(9)]],
                               uint pos [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint n_valid = totals[1];
    if (pos >= n_valid) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    MetalMoeSlot sl = slots[slot];
    bool rot_in = (sl.flags & 1u) != 0u;
    device const uchar *sin = signs_base + sl.signs_in_off_bytes;
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device int8_t *drow = x_sorted_i8 + ulong(pos) * ma.pc_max;
    threadgroup float row_buf[4096];
    threadgroup uint sg_umax[4];
    threadgroup uint sg_flags[4];
    prep_scaled_i8_row(srow, drow, &x_scales[pos], sin, ma.valid_cols, sl.pc, rot_in,
                       sg, lane, row_buf, sg_umax, sg_flags);
}

kernel void moe_prep_sorted_i8_norot(device const uint *sorted_pair [[buffer(0)]],
                                     device const uint *totals [[buffer(1)]],
                                     device const int32_t *ids [[buffer(2)]],
                                     device const int32_t *expert_to_slot [[buffer(3)]],
                                     device const MetalMoeSlot *slots [[buffer(4)]],
                                     device const float *x [[buffer(6)]],
                                     device int8_t *x_sorted_i8 [[buffer(7)]],
                                     device float *x_scales [[buffer(8)]],
                                     constant MetalMoeArgs &ma [[buffer(9)]],
                                     uint pos [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint n_valid = totals[1];
    if (pos >= n_valid) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    threadgroup uint sg_umax[4];
    threadgroup uint sg_flags[4];
    prep_scaled_i8_row_norot(srow, x_sorted_i8 + ulong(pos) * ma.pc_max, &x_scales[pos], ma.valid_cols,
                             slots[slot].pc, sg, lane, sg_umax, sg_flags);
}

kernel void moe_zero_missing_f32(device const int32_t *ids [[buffer(0)]],
                                 device const int32_t *expert_to_slot [[buffer(1)]],
                                 device const MetalMoeSlot *slots [[buffer(2)]],
                                 device float *y [[buffer(3)]],
                                 constant MetalMoeArgs &ma [[buffer(4)]],
                                 device const uint *totals [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint n_tgs [[threadgroups_per_grid]],
                                 uint n_thr [[threads_per_threadgroup]]) {
    if (totals[1] == ma.n_pairs) return;
    for (uint p = tg; p < ma.n_pairs; p += n_tgs) {
        uint t = p / ma.top_k;
        uint s = p % ma.top_k;
        int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
        if (moe_resolve_slot(raw_id, expert_to_slot, ma, slots) < 0) {
            device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
            for (uint row = tid; row < ma.valid_rows; row += n_thr) drow[row] = 0.0f;
        }
    }
}

inline void moe_grouped_f16_mma_impl(device const uint *payload_words,
                                     device const TileRowRate *row_rates_pool,
                                     device const float *scales_pool,
                                     device const uint *lut_half2_pool,
                                     device const MetalMoeSlot *slots,
                                     device const MetalMoeTile *m_tiles,
                                     device const uint *totals,
                                     device const uint *sorted_pair,
                                     device const half *x_sorted_f16,
                                     device const float *x_scales,
                                     device float *y,
                                     constant MetalMoeArgs &ma,
                                     threadgroup uchar *smem,
                                     uint2 group, uint sg, uint lane,
                                     bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    MetalMoeSlot sl = slots[mt.slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    uint n_base = group.x * 64u;
    if (n_base >= active_rows) return;

    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm = (threadgroup half *)(smem + 4096u);
    threadgroup half *X_sm = (threadgroup half *)(smem + 4096u + 5120u);

    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;
    uint tid = 32u * sg + lane;
    device const void *slot_lut = advance_lut_pool_dev(lut_half2_pool, sl.lut_half2_off_elems);
    for (uint i = tid; i <= lmask / 4u; i += 128u) {
        lut_tg4[i] = load_lut_h2x4_dev(slot_lut, i);
    }

    uint active_nr = (active_rows + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);
    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = row_rates_pool[sl.row_rates_off_elems + tr];
        nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
        fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint k_tiles = sl.pc / 16u;
    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const uint *tile_base = slot_payload + (valid_tr ? row.word_offset : 0ull);
    threadgroup uint *w_tg_u32 = (threadgroup uint *)(W_sm + (16u * sg + r) * 40u + half_id * 16u);

    for (uint k0 = 0u; k0 < k_tiles; k0 += 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k = k0 + half_id;
        if (valid_tr && k < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(k) * stride_words, r, half_base, prev_lane,
                                   nc, fb, row.fine_delta, rp, lut_tg, lshift, lmask, w_tg_u32);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg_u32[p] = 0u;
        }

        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            uint idx = tid + it * 128u;
            uint xm = idx >> 3u;
            uint xk = (idx & 7u) * 4u;
            uint kg = k0 * 16u + xk;
            half4 hv = (xm < mt.m_len && kg < sl.pc)
                           ? *(device const half4 *)(x_sorted_f16 + ulong(mt.pos_start + xm) * ma.pc_max + kg)
                           : half4(0.0h);
            *(threadgroup half4 *)(X_sm + xm * 40u + xk) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], b[4];
            simdgroup_load(a[0], X_sm + (16u * sg_m + 0u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(a[1], X_sm + (16u * sg_m + 8u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(b[0], W_sm + (32u * sg_n + 0u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_sm + (32u * sg_n + 8u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[2], W_sm + (32u * sg_n + 16u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[3], W_sm + (32u * sg_n + 24u) * 40u + kk, 40u, ulong2(0, 0), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    threadgroup uint *tg_pairs = (threadgroup uint *)(smem + 8192u);
    threadgroup float *tg_xsc = (threadgroup float *)(smem + 8192u + 128u);
    if (tid < mt.m_len) {
        if (!ma.y_is_rot_buf) tg_pairs[tid] = sorted_pair[mt.pos_start + tid];
        tg_xsc[tid] = x_scales[mt.pos_start + tid];
    }
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni],
                            C_sm + (16u * sg_m + 8u * mi) * 64u + (32u * sg_n + 8u * ni),
                            64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (m < mt.m_len && ng < active_rows) {
            float val = scale_dot(C_sm[idx], scales_pool[sl.scales_off_elems + ng], tg_xsc[m]);
            if (ma.y_is_rot_buf) {
                y[ulong(mt.pos_start + m) * ma.pr_max + ng] = val;
            } else {
                uint p = tg_pairs[m];
                uint t = p / ma.top_k;
                uint s = p % ma.top_k;
                device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
                drow[ng] = val;
            }
        }
    }
}

kernel void moe_grouped_f16_mma(device const uint *payload_words [[buffer(0)]],
                                device const TileRowRate *row_rates_pool [[buffer(1)]],
                                device const float *scales_pool [[buffer(2)]],
                                device const uint *lut_half2_pool [[buffer(3)]],
                                device const MetalMoeSlot *slots [[buffer(4)]],
                                device const MetalMoeTile *m_tiles [[buffer(5)]],
                                device const uint *totals [[buffer(6)]],
                                device const uint *sorted_pair [[buffer(7)]],
                                device const half *x_sorted_f16 [[buffer(8)]],
                                device const float *x_scales [[buffer(9)]],
                                device float *y [[buffer(10)]],
                                constant MetalMoeArgs &ma [[buffer(11)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[12288];
    moe_grouped_f16_mma_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                             m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                             group, sg, lane, false, 0u, 0u, 0u, 0u);
}

kernel void moe_grouped_f16_mma_uniform(device const uint *payload_words [[buffer(0)]],
                                        device const TileRowRate *row_rates_pool [[buffer(1)]],
                                        device const float *scales_pool [[buffer(2)]],
                                        device const uint *lut_half2_pool [[buffer(3)]],
                                        device const MetalMoeSlot *slots [[buffer(4)]],
                                        device const MetalMoeTile *m_tiles [[buffer(5)]],
                                        device const uint *totals [[buffer(6)]],
                                        device const uint *sorted_pair [[buffer(7)]],
                                        device const half *x_sorted_f16 [[buffer(8)]],
                                        device const float *x_scales [[buffer(9)]],
                                        device float *y [[buffer(10)]],
                                        constant MetalMoeArgs &ma [[buffer(11)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[12288];
    moe_grouped_f16_mma_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                             m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                             group, sg, lane, true, static_nc, static_fine_bits, lut_shift, lut_mask);
}

kernel void moe_fwht_post_sorted_f32(device const uint *sorted_pair [[buffer(0)]],
                                     device const uint *totals [[buffer(1)]],
                                     device const int32_t *ids [[buffer(2)]],
                                     device const int32_t *expert_to_slot [[buffer(3)]],
                                     device const MetalMoeSlot *slots [[buffer(4)]],
                                     device const uchar *signs_base [[buffer(5)]],
                                     device const float *y_rot [[buffer(6)]],
                                     device float *y [[buffer(7)]],
                                     constant MetalMoeArgs &ma [[buffer(8)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint pos = group.y * 8u + sg;
    uint bx  = group.x;
    if (pos >= totals[1]) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    MetalMoeSlot sl = slots[slot];
    device const float *srow = y_rot + ulong(pos) * ma.pr_max;
    device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;
    if ((sl.flags & 2u) != 0u && (ma.flags & 16u) == 0u) {
        if (blk_off >= sl.pr) return;
        float4 v(srow[index], srow[index + 32u], srow[index + 64u], srow[index + 96u]);
        float4 sign = load_fwht128_signs(signs_base + sl.signs_out_off_bytes, blk_off, lane);
        v = fwht128_step_f32(v, lane) * sign;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = v[j];
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = srow[i];
        }
    }
}

kernel void moe_fwht_post_pairs_f32(device const int32_t *ids [[buffer(0)]],
                                    device const int32_t *expert_to_slot [[buffer(1)]],
                                    device const MetalMoeSlot *slots [[buffer(2)]],
                                    device const uchar *signs_base [[buffer(3)]],
                                    device const float *y_rot [[buffer(4)]],
                                    device float *y [[buffer(5)]],
                                    constant MetalMoeArgs &ma [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint p  = group.y * 8u + sg;
    uint bx = group.x;
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;

    if (slot < 0) {
        if ((ma.flags & 2u) == 0u) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint i = index + 32u * j;
                if (i < ma.valid_rows) drow[i] = 0.0f;
            }
        }
        return;
    }

    MetalMoeSlot sl = slots[slot];
    device const float *srow = y_rot + ulong(p) * ma.pr_max;
    if ((sl.flags & 2u) != 0u && (ma.flags & 16u) == 0u) {
        if (blk_off >= sl.pr) return;
        float4 v(srow[index], srow[index + 32u], srow[index + 64u], srow[index + 96u]);
        device const uchar *sout = signs_base + sl.signs_out_off_bytes;
        float4 sign = load_fwht128_signs(sout, blk_off, lane);
        v = fwht128_step_f32(v, lane) * sign;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = v[j];
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = srow[i];
        }
    }
}

// ============================================================================
// Native FP4 / FP8 Pass-Through Kernels (Decode, GetRows, F32 GEMV/GEMM, MoE)
// ============================================================================

kernel void pt_decode_f32(device const uchar *payload [[buffer(0)]],
                          device const uchar *scales [[buffer(1)]],
                          device uint *dst_u32 [[buffer(2)]],
                          constant PtDenseCfg &cfg [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cfg.cols || r >= cfg.rows) return;
    uint bits = pt_decode_elem_f32_bits(payload, scales, r, c, cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                        cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
    dst_u32[ulong(r) * cfg.aux + c] = bits;
}

kernel void pt_decode_f16(device const uchar *payload [[buffer(0)]],
                          device const uchar *scales [[buffer(1)]],
                          device ushort *dst_u16 [[buffer(2)]],
                          constant PtDenseCfg &cfg [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cfg.cols || r >= cfg.rows) return;
    uint bits = pt_decode_elem_f32_bits(payload, scales, r, c, cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                        cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
    dst_u16[ulong(r) * cfg.aux + c] = pt_f32_bits_to_f16_bits(bits);
}

// Layer-6 decode(I8) for pass-through (1 TG of 256 threads per row).
// Uses uint stores for dst_scales to preserve subnormals (0x00040000u for MXFP4 e_max==0, 0x00000001u for tiny-amax).
kernel void pt_decode_i8(device const uchar *payload [[buffer(0)]],
                         device const uchar *scales [[buffer(1)]],
                         device int8_t *dst_q8 [[buffer(2)]],
                         device uint *dst_scales_u32 [[buffer(3)]],
                         constant PtDenseCfg &cfg [[buffer(4)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint r = group;
    if (r >= cfg.rows) return;
    uint tid = 32u * sg + lane;
    ulong dst_off = ulong(r) * cfg.aux;

    threadgroup int  tg_int[8];
    threadgroup uint tg_u32[8];
    threadgroup uint tg_amax[8]; /* Separate TG array avoids WAR race when MXFP4 falls through to absmax */

    if (cfg.pt_kind == 0x10u) { /* MXFP4 exact-I8 path up to e_max <= 254 */
        uint n_sblocks = cfg.scale_cols;
        uint row_bytes = cfg.cols >> 1u;
        device const uchar *rp = payload + ulong(r) * row_bytes;
        device const uchar *rs = scales + ulong(r) * n_sblocks;

        int local_emax = -1;
        for (uint b = tid; b < n_sblocks; b += 256u) {
            uint c0 = b * 32u;
            uint c1 = c0 + min(32u, cfg.cols - c0);
            uchar e = rs[b];
            float sc_f = pt_decode_e8m0_f32(e);
            bool nz = false;
            bool nonfinite = false;
            for (uint c = c0; c < c1; ++c) {
                uchar byte = rp[c >> 1u];
                uchar code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                if ((code & 7u) != 0u) {
                    nz = true;
                    if (e == 0xFFu || !isfinite(kPtE2M1F32[code] * sc_f)) { nonfinite = true; break; }
                }
            }
            if (nonfinite) {
                local_emax = 300;
            } else if (nz) {
                local_emax = max(local_emax, int(e));
            }
        }
        int sm = simd_max(local_emax);
        if (lane == 0u) tg_int[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int e_max = tg_int[0];
        for (uint i = 1u; i < 8u; ++i) e_max = max(e_max, tg_int[i]);

        if (e_max < 0) {
            if (tid == 0u) dst_scales_u32[r] = 0u;
            for (ulong c = tid; c < ulong(cfg.cols); c += 256ull) dst_q8[dst_off + c] = 0;
            return;
        }
        if (e_max <= 254) {
            uint local_ok = 1u;
            for (uint b = tid; b < n_sblocks; b += 256u) {
                uint c0 = b * 32u;
                uint c1 = c0 + min(32u, cfg.cols - c0);
                bool nz = false;
                for (uint c = c0; c < c1; ++c) {
                    uchar byte = rp[c >> 1u];
                    uchar code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                    if ((code & 7u) != 0u) { nz = true; break; }
                }
                if (nz) {
                    uint d = uint(e_max - int(rs[b]));
                    if (d > 6u) {
                        local_ok = 0u;
                    } else {
                        uint mask = (1u << d) - 1u;
                        for (uint c = c0; c < c1; ++c) {
                            uchar byte = rp[c >> 1u];
                            uchar code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                            if (((uint(kPtE2M1MagX2[code & 7u]) << 3u) & mask) != 0u) {
                                local_ok = 0u;
                                break;
                            }
                        }
                    }
                }
            }
            uint sg_ok = simd_min(local_ok);
            if (lane == 0u) tg_u32[sg] = sg_ok;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint all_ok = tg_u32[0] & tg_u32[1] & tg_u32[2] & tg_u32[3] &
                          tg_u32[4] & tg_u32[5] & tg_u32[6] & tg_u32[7];
            if (all_ok != 0u) {
                if (tid == 0u) {
                    dst_scales_u32[r] = (e_max < 5) ? (1u << uint(18 + e_max)) : (uint(e_max - 4) << 23u);
                }
                for (ulong c = tid; c < ulong(cfg.cols); c += 256ull) {
                    uchar byte = rp[c >> 1u];
                    uchar code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                    if ((code & 7u) == 0u) {
                        dst_q8[dst_off + c] = 0;
                    } else {
                        uint d = uint(e_max - int(rs[c >> 5u]));
                        uint mag = (uint(kPtE2M1MagX2[code & 7u]) << 3u) >> d;
                        dst_q8[dst_off + c] = (code & 8u) ? int8_t(-int(mag)) : int8_t(mag);
                    }
                }
                return;
            }
        }
    }

    /* Absmax fallback (pt_sym_i8_row_scale_and_quant) */
    uint local_amax = 0u;
    for (ulong c = tid; c < ulong(cfg.cols); c += 256ull) {
        uint wb = pt_decode_elem_f32_bits(payload, scales, r, uint(c), cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                          cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
        local_amax = max(local_amax, wb & 0x7FFFFFFFu);
    }
    uint sg_am = simd_max(local_amax);
    if (lane == 0u) tg_amax[sg] = sg_am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint amax_u = tg_amax[0];
    for (uint i = 1u; i < 8u; ++i) amax_u = max(amax_u, tg_amax[i]);

    if (amax_u == 0u) {
        if (tid == 0u) dst_scales_u32[r] = 0u;
        for (ulong c = tid; c < ulong(cfg.cols); c += 256ull) dst_q8[dst_off + c] = 0;
        return;
    }
    if (amax_u <= 63u) { /* Tiny-amax underflow guard: amax > 0 && float(amax / 127.0) == 0.0f */
        if (tid == 0u) dst_scales_u32[r] = 0x00000001u;
        for (ulong c = tid; c < ulong(cfg.cols); c += 256ull) {
            uint wb = pt_decode_elem_f32_bits(payload, scales, r, uint(c), cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                              cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
            int mag = int(wb & 0x7FFFFFFFu);
            if (mag > 127) mag = 127;
            dst_q8[dst_off + c] = (wb & 0x80000000u) ? int8_t(-mag) : int8_t(mag);
        }
        return;
    }

    int shift = (amax_u < 0x04000000u) ? 64 : 0;
    float amax_b = ldexp_pow2_f32(as_type<float>(amax_u), shift);
    if (tid == 0u) {
        float q_hi = amax_b / 127.0f;
        float rem = fma(-q_hi, 127.0f, amax_b);
        float sc_b = q_hi + rem / 127.0f;
        dst_scales_u32[r] = as_type<uint>(ldexp_pow2_f32(sc_b, -shift));
    }
    for (ulong c = tid; c < ulong(cfg.cols); c += 256ull) {
        uint wb = pt_decode_elem_f32_bits(payload, scales, r, uint(c), cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                          cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
        float w_b = ldexp_pow2_f32(as_type<float>(wb), shift);
        int q = clamp(int(quant_i8_exact_ratio(w_b, amax_b)), -127, 127);
        dst_q8[dst_off + c] = int8_t(q);
    }
}

kernel void pt_get_rows_f32(device const uchar *payload [[buffer(0)]],
                            device const uchar *scales [[buffer(1)]],
                            device const int *row_ids [[buffer(2)]],
                            device uint *dst_u32 [[buffer(3)]],
                            constant PtDenseCfg &cfg [[buffer(4)]],
                            uint2 gid [[thread_position_in_grid]]) {
    // cfg.batch = n_rows_gather, cfg.aux = dst_stride_elems
    uint c = gid.x;
    uint out_r = gid.y;
    if (c >= cfg.cols || out_r >= cfg.batch) return;
    int rid = row_ids[out_r];
    uint bits = 0u;
    if (rid >= 0 && uint(rid) < cfg.rows) {
        bits = pt_decode_elem_f32_bits(payload, scales, uint(rid), c, cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                       cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
    }
    dst_u32[ulong(out_r) * cfg.aux + c] = bits;
}

// In-encoder F16 1D copy (for borrowed compute encoders on F16 GEMV overlap).
kernel void f16_copy_1d(device const ushort *src [[buffer(0)]],
                        device ushort *dst [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}

// In-encoder MoE input X staging copy (preserves x_tok_s / x_slot_s when staging overlapping X into scratch).
kernel void f32_copy_moe_x(device const uchar *src_x [[buffer(0)]],
                           device float *dst_x [[buffer(1)]],
                           constant MetalMoeArgs &ma [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint c = gid.x;
    uint row_idx = gid.y; // 0 .. n_tokens * n_x_slots - 1
    if (c >= ma.valid_cols || row_idx >= ma.n_pairs) return;
    uint t = row_idx / ma.n_x_slots;
    uint xs = row_idx - t * ma.n_x_slots;
    device const float *srow = (device const float *)(src_x + ulong(t) * ma.x_tok_s + ulong(xs) * ma.x_slot_s);
    dst_x[ulong(row_idx) * ulong(ma.valid_cols) + c] = srow[c];
}

// Dense M=1 F32 GEMV: 4 SGs (128 threads), 1 SG per output row (4 rows per TG).
kernel void pt_gemv_f32(device const uchar *payload [[buffer(0)]],
                        device const uchar *scales [[buffer(1)]],
                        device const float *x [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        constant PtDenseCfg &cfg [[buffer(4)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint r = group * 4u + sg;
    if (r >= cfg.rows) return;
    float acc = 0.0f;
    for (ulong c = lane; c < ulong(cfg.cols); c += 32ull) {
        float w = pt_decode_elem_f32(payload, scales, r, uint(c), cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                     cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
        acc = fma(w, x[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[r] = acc;
}

// Dense M=1 F16->F16 GEMV (exact Layer-2 F32 accumulation -> F16 output).
kernel void pt_gemv_f16_io(device const uchar *payload [[buffer(0)]],
                           device const uchar *scales [[buffer(1)]],
                           device const half *x [[buffer(2)]],
                           device half *y [[buffer(3)]],
                           constant PtDenseCfg &cfg [[buffer(4)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint r = group * 4u + sg;
    if (r >= cfg.rows) return;
    float acc = 0.0f;
    for (ulong c = lane; c < ulong(cfg.cols); c += 32ull) {
        float w = pt_decode_elem_f32(payload, scales, r, uint(c), cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                     cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
        acc = fma(w, float(x[c]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) y[r] = half(acc);
}

// Dense batched F32 GEMM (handles all batch >= 2 including batch > 8 under FTQ_PREC_F32).
// Grid: ((rows + 3)/4, (batch + 7)/8, 1), TG: 128 threads (4 SGs, each SG owns 1 row x up to 8 batch items).
kernel void pt_gemm_f32_batched(device const uchar *payload [[buffer(0)]],
                                device const uchar *scales [[buffer(1)]],
                                device const float *x [[buffer(2)]],
                                device float *y [[buffer(3)]],
                                constant PtDenseCfg &cfg [[buffer(4)]],
                                constant ulong2 &strides [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint r = group.x * 4u + sg;
    uint m0 = group.y * 8u;
    if (r >= cfg.rows || m0 >= cfg.batch) return;
    uint bm = min(8u, cfg.batch - m0);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (ulong c = lane; c < ulong(cfg.cols); c += 32ull) {
        float w = pt_decode_elem_f32(payload, scales, r, uint(c), cfg.cols, cfg.pt_kind, cfg.scale_kind,
                                     cfg.eff_br, cfg.eff_bc, cfg.scale_cols, cfg.global_scale);
        #pragma unroll
        for (uint b = 0u; b < 8u; ++b) {
            if (b < bm) acc[b] = fma(w, x[ulong(m0 + b) * strides.x + c], acc[b]);
        }
    }
    #pragma unroll
    for (uint b = 0u; b < 8u; ++b) {
        if (b < bm) {
            float s = simd_sum(acc[b]);
            if (lane == 0u) y[ulong(m0 + b) * strides.y + r] = s;
        }
    }
}

// ---------- Layout-Agnostic MoE Routing / Prep Helpers (consume uint8_t slot_valid[n_slots]) ----------

inline int pt_moe_resolve_slot(int raw_id, device const int *e2s, device const uchar *slot_valid,
                               constant MetalMoeArgs &ma) {
    int slot = raw_id;
    if (ma.n_logical_experts != 0u) {
        if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) return -1;
        slot = e2s[raw_id];
    }
    if (slot < 0 || uint(slot) >= ma.n_slots) return -1;
    if (slot_valid[slot] == 0u) return -1;
    return slot;
}

kernel void pt_moe_route_map_tiles(device const int *ids [[buffer(0)]],
                                   device const int *e2s [[buffer(1)]],
                                   device const uchar *slot_valid [[buffer(2)]],
                                   device uint *sorted_pair [[buffer(3)]],
                                   device MetalMoeTile *m_tiles [[buffer(4)]],
                                   device uint *totals [[buffer(5)]],
                                   constant MetalMoeArgs &ma [[buffer(6)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint nthreads [[threads_per_threadgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint offs[256];
    threadgroup atomic_uint cur[256];
    for (uint s = tid; s < ma.n_slots; s += nthreads) {
        atomic_store_explicit(&counts[s], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < ma.n_pairs; p += nthreads) {
        uint t = p / ma.top_k;
        uint k = p - t * ma.top_k;
        int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
        int sl = pt_moe_resolve_slot(raw_id, e2s, slot_valid, ma);
        if (sl >= 0) atomic_fetch_add_explicit(&counts[uint(sl)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint pair_off = 0u;
        uint n_tiles = 0u;
        for (uint s = 0u; s < ma.n_slots; ++s) {
            uint cnt = atomic_load_explicit(&counts[s], memory_order_relaxed);
            offs[s] = pair_off;
            atomic_store_explicit(&cur[s], 0u, memory_order_relaxed);
            uint pos = pair_off;
            uint rem = cnt;
            while (rem > 0u) {
                uint mlen = min(rem, ma.tile_m);
                m_tiles[n_tiles++] = MetalMoeTile{s, pos, mlen, 0u};
                pos += mlen;
                rem -= mlen;
            }
            pair_off += cnt;
        }
        totals[0] = n_tiles;
        totals[1] = pair_off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < ma.n_pairs; p += nthreads) {
        uint t = p / ma.top_k;
        uint k = p - t * ma.top_k;
        int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
        int sl = pt_moe_resolve_slot(raw_id, e2s, slot_valid, ma);
        if (sl >= 0) {
            uint local = atomic_fetch_add_explicit(&cur[uint(sl)], 1u, memory_order_relaxed);
            sorted_pair[offs[uint(sl)] + local] = p;
        }
    }
}

kernel void pt_moe_hist_pairs(device const int *ids [[buffer(0)]],
                              device const int *e2s [[buffer(1)]],
                              device const uchar *slot_valid [[buffer(2)]],
                              device atomic_uint *slot_count [[buffer(3)]],
                              constant MetalMoeArgs &ma [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= ma.n_pairs) return;
    uint t = gid / ma.top_k;
    uint k = gid - t * ma.top_k;
    int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
    int sl = pt_moe_resolve_slot(raw_id, e2s, slot_valid, ma);
    if (sl >= 0) atomic_fetch_add_explicit(&slot_count[uint(sl)], 1u, memory_order_relaxed);
}

kernel void pt_moe_scatter_pairs(device const int *ids [[buffer(0)]],
                                 device const int *e2s [[buffer(1)]],
                                 device const uchar *slot_valid [[buffer(2)]],
                                 device const uint *slot_off [[buffer(3)]],
                                 device atomic_uint *slot_cur [[buffer(4)]],
                                 device uint *sorted_pair [[buffer(5)]],
                                 constant MetalMoeArgs &ma [[buffer(6)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= ma.n_pairs) return;
    uint t = gid / ma.top_k;
    uint k = gid - t * ma.top_k;
    int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
    int sl = pt_moe_resolve_slot(raw_id, e2s, slot_valid, ma);
    if (sl >= 0) {
        uint local = atomic_fetch_add_explicit(&slot_cur[uint(sl)], 1u, memory_order_relaxed);
        sorted_pair[slot_off[uint(sl)] + local] = gid;
    }
}

kernel void pt_moe_zero_missing_f32(device const int *ids [[buffer(0)]],
                                    device const int *e2s [[buffer(1)]],
                                    device const uchar *slot_valid [[buffer(2)]],
                                    device float *y [[buffer(3)]],
                                    constant MetalMoeArgs &ma [[buffer(4)]],
                                    device const uint *totals [[buffer(5)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint ngroups [[threadgroups_per_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    if (totals[1] == ma.n_pairs) return;
    for (uint p = group; p < ma.n_pairs; p += ngroups) {
        uint t = p / ma.top_k;
        uint k = p - t * ma.top_k;
        int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
        if (pt_moe_resolve_slot(raw_id, e2s, slot_valid, ma) < 0) {
            device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(k) * ma.y_slot_s);
            for (uint r = tid; r < ma.valid_rows; r += 256u) drow[r] = 0.0f;
        }
    }
}

kernel void pt_moe_prep_sorted_f16(device const uint *sorted_pair [[buffer(0)]],
                                   device const uint *totals [[buffer(1)]],
                                   device const float *x [[buffer(2)]],
                                   device half *x_sorted_f16 [[buffer(3)]],
                                   device float *x_scales [[buffer(4)]],
                                   constant MetalMoeArgs &ma [[buffer(5)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (group >= totals[1]) return;
    uint p = sorted_pair[group];
    uint t = p / ma.top_k;
    uint k = p - t * ma.top_k;
    uint xs = (ma.n_x_slots == 1u) ? 0u : (k % ma.n_x_slots);
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(xs) * ma.x_slot_s);
    threadgroup float row_buf[4096];
    threadgroup uint sg_max[4];
    prep_scaled_f16_row(srow, x_sorted_f16 + ulong(group) * ma.pc_max, &x_scales[group],
                        nullptr, ma.valid_cols, ma.pc_max, false, sg, lane, row_buf, sg_max);
}

kernel void pt_moe_prep_sorted_i8(device const uint *sorted_pair [[buffer(0)]],
                                  device const uint *totals [[buffer(1)]],
                                  device const float *x [[buffer(2)]],
                                  device int8_t *x_sorted_i8 [[buffer(3)]],
                                  device float *x_scales [[buffer(4)]],
                                  constant MetalMoeArgs &ma [[buffer(5)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (group >= totals[1]) return;
    uint p = sorted_pair[group];
    uint t = p / ma.top_k;
    uint k = p - t * ma.top_k;
    uint xs = (ma.n_x_slots == 1u) ? 0u : (k % ma.n_x_slots);
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(xs) * ma.x_slot_s);
    threadgroup float row_buf[4096];
    threadgroup uint sg_umax[4];
    threadgroup uint sg_flags[4];
    prep_scaled_i8_row(srow, x_sorted_i8 + ulong(group) * ma.pc_max, &x_scales[group],
                       nullptr, ma.valid_cols, ma.pc_max, false, sg, lane, row_buf, sg_umax, sg_flags);
}

// Pass-through MoE routed F32 GEMV (handles decode & FTQ_PREC_F32 fallback).
// Grid: ((rows + 3)/4, n_pairs, 1), TG: 128 threads (4 SGs, 1 row/SG).
kernel void pt_moe_gemv_f32(device const uchar *blob_bytes [[buffer(0)]],
                            device const MetalMoePtSlot *slots [[buffer(1)]],
                            device const int *ids [[buffer(2)]],
                            device const int *e2s [[buffer(3)]],
                            device const float *x [[buffer(4)]],
                            device float *y [[buffer(5)]],
                            constant MetalMoeArgs &ma [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint r = group.x * 4u + sg;
    uint p = group.y;
    if (r >= ma.valid_rows || p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint k = p - t * ma.top_k;
    int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
    int slot = raw_id;
    if (ma.n_logical_experts != 0u) {
        if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) slot = -1;
        else slot = e2s[raw_id];
    }
    device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(k) * ma.y_slot_s);
    if (slot < 0 || uint(slot) >= ma.n_slots || slots[slot].valid == 0u) {
        if ((ma.flags & 2u) == 0u && lane == 0u) drow[r] = 0.0f;
        return;
    }
    MetalMoePtSlot sl = slots[slot];
    uint xs = (ma.n_x_slots == 1u) ? 0u : (k % ma.n_x_slots);
    device const float *xrow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(xs) * ma.x_slot_s);
    device const uchar *payload = blob_bytes + sl.payload_off_bytes;
    device const uchar *scales = blob_bytes + sl.scales_off_bytes;
    uint eff_br = (sl.block_rows == 0u) ? sl.rows : sl.block_rows;
    uint eff_bc = (sl.block_cols == 0u) ? sl.cols : sl.block_cols;

    float acc = 0.0f;
    for (ulong c = lane; c < ulong(sl.cols); c += 32ull) {
        float w = pt_decode_elem_f32(payload, scales, r, uint(c), sl.cols, sl.pt_kind, sl.scale_kind,
                                     eff_br, eff_bc, sl.scale_cols, sl.global_scale);
        acc = fma(w, xrow[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) drow[r] = acc;
}

struct PtMoeReduceArgs {
    uint  out_rows;
    uint  has_residual;
    ulong probs_slot_s;
    ulong probs_tok_s;
    ulong res_row_s;
    ulong y_row_s;
};

// Pass-through MoE WEIGHTED_REDUCE (F32, optional residual, no epilogue, no SKIP_MISSING).
// Grid: ((rows + 3)/4, n_tokens, 1), TG: 128 threads (4 SGs, 1 row/SG).
kernel void pt_moe_weighted_reduce_f32(device const uchar *blob_bytes [[buffer(0)]],
                                       device const MetalMoePtSlot *slots [[buffer(1)]],
                                       device const int *ids [[buffer(2)]],
                                       device const int *e2s [[buffer(3)]],
                                       device const float *x [[buffer(4)]],
                                       device const float *probs [[buffer(5)]],
                                       device const float *residual [[buffer(6)]],
                                       device float *y [[buffer(7)]],
                                       constant MetalMoeArgs &ma [[buffer(8)]],
                                       constant PtMoeReduceArgs &ra [[buffer(9)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint r = group.x * 4u + sg;
    uint t = group.y;
    if (r >= ra.out_rows) return;
    float total = (ra.has_residual != 0u) ? residual[ulong(t) * ra.res_row_s + r] : 0.0f;
    for (uint k = 0u; k < ma.top_k; ++k) {
        int raw_id = *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(k) * ma.ids_slot_s);
        int slot = raw_id;
        if (ma.n_logical_experts != 0u) {
            if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) slot = -1;
            else slot = e2s[raw_id];
        }
        if (slot < 0 || uint(slot) >= ma.n_slots || slots[slot].valid == 0u) continue;
        MetalMoePtSlot sl = slots[slot];
        uint xs = (ma.n_x_slots == 1u) ? 0u : (k % ma.n_x_slots);
        device const float *xrow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(xs) * ma.x_slot_s);
        device const uchar *payload = blob_bytes + sl.payload_off_bytes;
        device const uchar *scales = blob_bytes + sl.scales_off_bytes;
        uint eff_br = (sl.block_rows == 0u) ? sl.rows : sl.block_rows;
        uint eff_bc = (sl.block_cols == 0u) ? sl.cols : sl.block_cols;

        float acc = 0.0f;
        for (ulong c = lane; c < ulong(sl.cols); c += 32ull) {
            float w = pt_decode_elem_f32(payload, scales, r, uint(c), sl.cols, sl.pt_kind, sl.scale_kind,
                                         eff_br, eff_bc, sl.scale_cols, sl.global_scale);
            acc = fma(w, xrow[c], acc);
        }
        float dot = simd_sum(acc);
        if (lane == 0u) {
            float prob = *(device const float *)((device const uchar *)probs + ulong(t) * ra.probs_tok_s + ulong(k) * ra.probs_slot_s);
            total = fma(dot, prob, total);
        }
    }
    if (lane == 0u) y[ulong(t) * ra.y_row_s + r] = total;
}
)FTQ";

const char kShaderTensor[] = R"FTQ(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <int TK_DESC, int TM = 64>
inline void gemm_f16_tensor_kloop(device const uint *tile_base, uint stride_words, bool valid_tr, float fine_delta,
                                  uint nc, uint fb, thread const RingRowPlan &rp, threadgroup const uint *lut_tg,
                                  uint lut_shift, uint lut_mask, threadgroup half *W_sm0, threadgroup half *W_sm1,
                                  device half *x_ptr, uint pc, uint valid_m, uint k_tiles,
                                  uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                                  threadgroup float *C_sm) {
    matmul2d<
        matmul2d_descriptor(
            TM, 64, TK_DESC, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), int(valid_m)), array<int, 2>({1, int(pc)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        threadgroup uint *w_tg0 = (threadgroup uint *)(W_sm0 + (16u * sg + r) * 32u + half_id * 16u);
        if (valid_tr && half_id < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(half_id) * stride_words, r, half_base, prev_lane,
                                   nc, fb, fine_delta, rp, lut_tg, lut_shift, lut_mask, w_tg0);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg0[p] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup half *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        threadgroup half *w_next = (buf == 0u) ? W_sm1 : W_sm0;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) {
            uint k_next = next_k0 + half_id;
            threadgroup uint *w_tg_next = (threadgroup uint *)(w_next + (16u * sg + r) * 32u + half_id * 16u);
            if (valid_tr && k_next < k_tiles) {
                decode_tile_to_half_sm(tile_base + ulong(k_next) * stride_words, r, half_base, prev_lane,
                                       nc, fb, fine_delta, rp, lut_tg, lut_shift, lut_mask, w_tg_next);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 8u; ++p) w_tg_next[p] = 0u;
            }
        }

        uint k_rem = (TK_DESC == 32) ? 32u : min(32u, pc - k0 * 16u);
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(int(k_rem), int(valid_m)), array<int, 2>({1, int(pc)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(int(k_rem), 64), array<int, 2>({1, 32}));
        mm.run(tX, tW, cT);

        if (next_k0 < k_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Metal 4 tensor matmul2d dense GEMM: 128 threads (4 SGs), TM=64 x TN=64 x TK=32.
kernel void gemm_f16_tensor(device const uint *payload [[buffer(0)]],
                            device const TileRowRate *tile_row_rates [[buffer(1)]],
                            device const uint4 *lut_half2 [[buffer(2)]],
                            device const float *stored_row_scales [[buffer(3)]],
                            device const half *x_f16 [[buffer(4)]],
                            device const float *x_scales [[buffer(5)]],
                            device float *y [[buffer(6)]],
                            constant uint4 &cfg [[buffer(7)]],
                            constant uint2 &dims_pad [[buffer(8)]],
                            constant ulong &ld_y [[buffer(9)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {k_tiles, pr_valid_rows_for_write, batch, unused}, dims_pad = {pc, pr}
    threadgroup uchar smem[16384];
    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm0 = (threadgroup half *)(smem + 4096u);
    threadgroup half *W_sm1 = (threadgroup half *)(smem + 8192u);

    uint m_base = group.y * 64u;
    if (m_base >= cfg.z) return;

    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 4u; i += 128u) {
        lut_tg4[i] = load_lut_h2x4_dev(lut_half2, i);
    }

    uint valid_m = min(64u, cfg.z - m_base);
    uint n_base = group.x * 64u;
    uint active_nr = (dims_pad.y + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    // Keep static rates constant across the tail-row guard so the compiler can specialize the unpack loop.
    uint nc = variable_rate ? 0u : static_nc, fb = variable_rate ? 0u : static_fine_bits, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = tile_row_rates[tr];
        nc = variable_rate ? row.nc : static_nc;
        fb = variable_rate ? row.fine_bits : static_fine_bits;
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = dims_pad.x;
    uint k_tiles = cfg.x;
    device const uint *tile_base = payload + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * pc);
    threadgroup float *C_sm = (threadgroup float *)smem;
    if ((k_tiles & 1u) == 0u) {
        gemm_f16_tensor_kloop<32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg,
                                  lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, pc, valid_m, k_tiles,
                                  sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        gemm_f16_tensor_kloop<static_cast<int>(dynamic_extent)>(
            tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg,
            lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, pc, valid_m, k_tiles,
            sg, r, half_id, half_base, prev_lane, C_sm);
    }

    uint total_out = valid_m * 64u;
    for (uint idx = tid; idx < total_out; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (ng < cfg.y) {
            y[ulong(m_base + m) * ld_y + ng] = scale_dot(C_sm[idx], stored_row_scales[ng], x_scales[m_base + m]);
        }
    }
}

// One TM x 64 FP32 partial per threadgroup. This pipeline is specialized only
// for full K steps, full N tiles, nc=32 and a 1024-entry half2 table.
template <int TM>
kernel void gemm_f16_split_k(device const uint *payload [[buffer(0)]],
                             device const TileRowRate *rates [[buffer(1)]],
                             device const uint4 *lut [[buffer(2)]],
                             device const half *x [[buffer(4)]],
                             device float *partials [[buffer(6)]],
                             constant uint4 &cfg [[buffer(7)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {total K tiles, N, M, splits}. Each plane is a contiguous M x N matrix.
    // Reuse the LUT and two weight tiles as the FP32 output tile after the K loop.
    threadgroup uint4 storage[TM > 64 ? TM * 16 : 1024];
    const uint tid = 32u * sg + lane;
    storage[tid] = load_lut_h2x4_dev(lut, tid);
    storage[tid + 128u] = load_lut_h2x4_dev(lut, tid + 128u);
    const uint m0 = group.y * uint(TM);
    const uint valid = min(uint(TM), cfg.z - m0);
    // Partition whole 32-element MMA steps, including the remainder of uneven splits.
    const uint steps = cfg.x / 2u;
    const uint start = 2u * ((steps * group.z) / cfg.w);
    const uint count = 2u * ((steps * (group.z + 1u)) / cfg.w) - start;
    const uint stride = uint(static_nc >> 1u) + 8u * static_fine_bits;
    const uint pc = cfg.x * 16u;
    TileRowRate row = rates[group.x * 4u + sg];
    const uint r = lane & 15u, base = lane & 16u;
    RingRowPlan rp{};
    if (static_nc != 32u && static_nc <= 48u) rp = make_ring_row_plan(r, static_nc);
    threadgroup float *acc = (threadgroup float *)storage;
    gemm_f16_tensor_kloop<32, TM>(
        payload + row.word_offset + ulong(start) * stride, stride, true, row.fine_delta,
        uint(static_nc), static_fine_bits, rp, (threadgroup const uint *)storage, 21u, 1023u,
        (threadgroup half *)(storage + 256), (threadgroup half *)(storage + 512),
        (device half *)(x + ulong(m0) * pc + ulong(start) * 16u), pc, valid, count,
        sg, r, lane >> 4, base, base | ((r - 1u) & 15u), acc);
    for (uint i = tid; i < valid * 64u; i += 128u) {
        const uint m = group.z * cfg.z + m0 + (i >> 6);
        partials[m * cfg.y + group.x * 64u + (i & 63u)] = acc[i];
    }
}

typedef decltype(gemm_f16_split_k<64>) split_k_fn_t;
template [[host_name("gemm_f16_split_k16")]] kernel split_k_fn_t gemm_f16_split_k<16>;
template [[host_name("gemm_f16_split_k32")]] kernel split_k_fn_t gemm_f16_split_k<32>;
template [[host_name("gemm_f16_split_k64")]] kernel split_k_fn_t gemm_f16_split_k<64>;
template [[host_name("gemm_f16_split_k96")]] kernel split_k_fn_t gemm_f16_split_k<96>;

// Grouped MoE main loop for one TM x 64 output tile (TM = 16 or 32 token rows, 4 SGs, K step 32) with
// double-buffered FP16 weight decode; leaves the FP32 accumulator in C_sm (row stride 64).
template <int TM, int TK_DESC>
inline void moe_grouped_tensor_tile(device const uint *tile_base, uint stride_words, bool valid_tr, float fine_delta,
                                    uint nc, uint fb, thread const RingRowPlan &rp,
                                    threadgroup const uint *lut_tg, uint lshift, uint lmask,
                                    threadgroup half *W_sm0, threadgroup half *W_sm1,
                                    device half *x_ptr, uint pc, uint pc_max, uint m_len, uint k_tiles,
                                    uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                                    threadgroup float *C_sm) {
    matmul2d<
        matmul2d_descriptor(
            TM, 64, TK_DESC, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), int(m_len)), array<int, 2>({1, int(pc_max)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        threadgroup uint *w_tg0 = (threadgroup uint *)(W_sm0 + (16u * sg + r) * 32u + half_id * 16u);
        if (valid_tr && half_id < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(half_id) * stride_words, r, half_base, prev_lane,
                                   nc, fb, fine_delta, rp, lut_tg, lshift, lmask, w_tg0);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg0[p] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup half *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        threadgroup half *w_next = (buf == 0u) ? W_sm1 : W_sm0;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) {
            uint k_next = next_k0 + half_id;
            threadgroup uint *w_tg_next = (threadgroup uint *)(w_next + (16u * sg + r) * 32u + half_id * 16u);
            if (valid_tr && k_next < k_tiles) {
                decode_tile_to_half_sm(tile_base + ulong(k_next) * stride_words, r, half_base, prev_lane,
                                       nc, fb, fine_delta, rp, lut_tg, lshift, lmask, w_tg_next);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 8u; ++p) w_tg_next[p] = 0u;
            }
        }

        uint k_rem = (TK_DESC == 32) ? 32u : min(32u, pc - k0 * 16u);
        auto tW = tensor(w_cur, dextents<int32_t, 2>(int(k_rem), 64), array<int, 2>({1, 32}));
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(int(k_rem), int(m_len)), array<int, 2>({1, int(pc_max)}));
        mm.run(tX, tW, cT);

        if (next_k0 < k_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(m_len)), array<int, 2>({1, 64}));
    cT.store(tC);
}

inline void moe_grouped_f16_tensor_impl(device const uint *payload_words,
                                        device const TileRowRate *row_rates_pool,
                                        device const float *scales_pool,
                                        device const uint *lut_half2_pool,
                                        device const MetalMoeSlot *slots,
                                        device const MetalMoeTile *m_tiles,
                                        device const uint *totals,
                                        device const uint *sorted_pair,
                                        device const half *x_sorted_f16,
                                        device const float *x_scales,
                                        device float *y,
                                        constant MetalMoeArgs &ma,
                                        threadgroup uchar *smem,
                                        uint2 group, uint sg, uint lane,
                                        bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    MetalMoeSlot sl = slots[mt.slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    uint n_base = group.x * 64u;
    if (n_base >= active_rows || mt.m_len == 0u) return;

    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm0 = (threadgroup half *)(smem + 4096u);
    threadgroup half *W_sm1 = (threadgroup half *)(smem + 8192u);

    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;
    uint tid = 32u * sg + lane;
    device const void *slot_lut = advance_lut_pool_dev(lut_half2_pool, sl.lut_half2_off_elems);
    for (uint i = tid; i <= lmask / 4u; i += 128u) {
        lut_tg4[i] = load_lut_h2x4_dev(slot_lut, i);
    }

    uint active_nr = (active_rows + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);
    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    // Keep static rates constant across the tail-row guard so the compiler can specialize the unpack loop.
    uint nc = uniform ? u_nc : 0u, fb = uniform ? u_fb : 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = row_rates_pool[sl.row_rates_off_elems + tr];
        nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
        fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint k_tiles = sl.pc / 16u;
    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const uint *tile_base = slot_payload + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    threadgroup float *C_sm = (threadgroup float *)smem;

    // One 64 x 64 (m_len > 32), 32 x 64 (m_len > 16), or 16 x 64 matmul per K step (TG-uniform branch).
    if ((k_tiles & 1u) == 0u) {
        if (mt.m_len > 32u) {
            moe_grouped_tensor_tile<64, 32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                            W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                            sg, r, half_id, half_base, prev_lane, C_sm);
        } else if (mt.m_len > 16u) {
            moe_grouped_tensor_tile<32, 32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                            W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                            sg, r, half_id, half_base, prev_lane, C_sm);
        } else {
            moe_grouped_tensor_tile<16, 32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                            W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                            sg, r, half_id, half_base, prev_lane, C_sm);
        }
    } else {
        constexpr int DYN = static_cast<int>(dynamic_extent);
        if (mt.m_len > 32u) {
            moe_grouped_tensor_tile<64, DYN>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                             W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                             sg, r, half_id, half_base, prev_lane, C_sm);
        } else if (mt.m_len > 16u) {
            moe_grouped_tensor_tile<32, DYN>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                             W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                             sg, r, half_id, half_base, prev_lane, C_sm);
        } else {
            moe_grouped_tensor_tile<16, DYN>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                             W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                             sg, r, half_id, half_base, prev_lane, C_sm);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ng = n_base + (tid & 63u);
    if (ng < active_rows) {
        float wsc = scales_pool[sl.scales_off_elems + ng];
        uint total_out = mt.m_len * 64u;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            uint m = idx >> 6u;
            uint pos = mt.pos_start + m;
            ulong yoff;
            if (ma.y_is_rot_buf) {
                yoff = ulong(pos) * ma.pr_max * sizeof(float);
            } else {
                uint p = sorted_pair[pos];
                uint t = p / ma.top_k;
                uint s = p - t * ma.top_k;
                yoff = ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s;
            }
            device float *drow = (device float *)((device uchar *)y + yoff);
            drow[ng] = scale_dot(C_sm[idx], wsc, x_scales[pos]);
        }
    }
}

kernel void moe_grouped_f16_tensor(device const uint *payload_words [[buffer(0)]],
                                   device const TileRowRate *row_rates_pool [[buffer(1)]],
                                   device const float *scales_pool [[buffer(2)]],
                                   device const uint *lut_half2_pool [[buffer(3)]],
                                   device const MetalMoeSlot *slots [[buffer(4)]],
                                   device const MetalMoeTile *m_tiles [[buffer(5)]],
                                   device const uint *totals [[buffer(6)]],
                                   device const uint *sorted_pair [[buffer(7)]],
                                   device const half *x_sorted_f16 [[buffer(8)]],
                                   device const float *x_scales [[buffer(9)]],
                                   device float *y [[buffer(10)]],
                                   constant MetalMoeArgs &ma [[buffer(11)]],
                                   threadgroup uchar *smem [[threadgroup(0)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    moe_grouped_f16_tensor_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                                m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                                group, sg, lane, false, 0u, 0u, 0u, 0u);
}

kernel void moe_grouped_f16_tensor_uniform(device const uint *payload_words [[buffer(0)]],
                                           device const TileRowRate *row_rates_pool [[buffer(1)]],
                                           device const float *scales_pool [[buffer(2)]],
                                           device const uint *lut_half2_pool [[buffer(3)]],
                                           device const MetalMoeSlot *slots [[buffer(4)]],
                                           device const MetalMoeTile *m_tiles [[buffer(5)]],
                                           device const uint *totals [[buffer(6)]],
                                           device const uint *sorted_pair [[buffer(7)]],
                                           device const half *x_sorted_f16 [[buffer(8)]],
                                           device const float *x_scales [[buffer(9)]],
                                           device float *y [[buffer(10)]],
                                           constant MetalMoeArgs &ma [[buffer(11)]],
                                           threadgroup uchar *smem [[threadgroup(0)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    moe_grouped_f16_tensor_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                                m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                                group, sg, lane, true, static_nc, static_fine_bits, lut_shift, lut_mask);
}

inline void decode_stage_i8(device const uint *tile_base, uint stride_words, bool valid_tr,
                            float fine_delta, uint nc, uint fb, thread const RingRowPlan &rp,
                            threadgroup const ushort *lut_tg, uint lshift, uint lmask,
                            uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                            uint k0, uint k_tiles, threadgroup int8_t *w_buf) {
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint k = k0 + half_id + 2u * sub;
        threadgroup uint *w_tg =
            (threadgroup uint *)(w_buf + (16u * sg + r) * 64u + (half_id + 2u * sub) * 16u);
        if (valid_tr && k < k_tiles) {
            decode_tile_to_i8_sm(tile_base + ulong(k) * stride_words, r, half_base, prev_lane,
                                 nc, fb, fine_delta, rp, lut_tg, lshift, lmask, w_tg);
        } else {
            *((threadgroup uint4 *)w_tg) = uint4(0u);
        }
    }
}

template <int TM, int TK_DESC>
inline void w8a8_tensor_matmul_run(device const uint *tile_base, uint stride_words, bool valid_tr,
                                   float fine_delta, uint nc, uint fb, thread const RingRowPlan &rp,
                                   threadgroup const ushort *lut_tg, uint lshift, uint lmask,
                                   threadgroup int8_t *W_sm0, threadgroup int8_t *W_sm1,
                                   device int8_t *x_ptr, uint pc, uint pc_stride, uint m_len, uint k_tiles,
                                   uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                                   threadgroup int32_t *C_sm) {
    matmul2d<
        matmul2d_descriptor(
            TM, 64, TK_DESC, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), int(m_len)), array<int, 2>({1, int(pc_stride)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), int32_t>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        decode_stage_i8(tile_base, stride_words, valid_tr, fine_delta, nc, fb, rp, lut_tg,
                        lshift, lmask, sg, r, half_id, half_base, prev_lane, 0u, k_tiles, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 4u, buf ^= 1u) {
        threadgroup int8_t *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        threadgroup int8_t *w_next = (buf == 0u) ? W_sm1 : W_sm0;
        uint next_k0 = k0 + 4u;
        if (next_k0 < k_tiles) {
            decode_stage_i8(tile_base, stride_words, valid_tr, fine_delta, nc, fb, rp, lut_tg,
                            lshift, lmask, sg, r, half_id, half_base, prev_lane, next_k0, k_tiles, w_next);
        }

        int k_rem = (TK_DESC > 0) ? TK_DESC : int(min(64u, pc - k0 * 16u));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(k_rem, 64), array<int, 2>({1, 64}));
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(k_rem, int(m_len)), array<int, 2>({1, int(pc_stride)}));
        mm.run(tX, tW, cT);

        if (next_k0 < k_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(m_len)), array<int, 2>({1, 64}));
    cT.store(tC);
}

// Metal 4 INT8 matmul2d dense GEMM: 128 threads (4 SGs), TM=64 x TN=64 x TK=64 (int8_t x int8_t -> int32_t).
kernel void gemm_w8a8_tensor(device const uint *payload [[buffer(0)]],
                             device const TileRowRate *tile_row_rates [[buffer(1)]],
                             device const uint4 *lut_i8 [[buffer(2)]],
                             device const float *stored_row_scales [[buffer(3)]],
                             device const int8_t *x_i8 [[buffer(4)]],
                             device const float *x_scales [[buffer(5)]],
                             device float *y [[buffer(6)]],
                             constant uint4 &cfg [[buffer(7)]],
                             constant uint2 &dims_pad [[buffer(8)]],
                             constant ulong &ld_y [[buffer(9)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {k_tiles, pr_valid_rows_for_write, batch, unused}, dims_pad = {pc, pr}
    threadgroup uchar smem[16384];
    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const ushort *lut_tg = (threadgroup const ushort *)smem;
    threadgroup int8_t *W_sm0 = (threadgroup int8_t *)(smem + 2048u);
    threadgroup int8_t *W_sm1 = (threadgroup int8_t *)(smem + 6144u);

    uint m_base = group.y * 64u;
    if (m_base >= cfg.z) return;

    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 8u; i += 128u) {
        lut_tg4[i] = lut_i8[i];
    }

    uint valid_m = min(64u, cfg.z - m_base);
    uint n_base = group.x * 64u;
    uint active_nr = (dims_pad.y + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = tile_row_rates[tr];
        nc = variable_rate ? row.nc : static_nc;
        fb = variable_rate ? row.fine_bits : static_fine_bits;
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = dims_pad.x;
    uint k_tiles = cfg.x;
    device const uint *tile_base = payload + (valid_tr ? row.word_offset : 0ull);
    device int8_t *x_ptr = (device int8_t *)(x_i8 + ulong(m_base) * pc);
    threadgroup int32_t *C_sm = (threadgroup int32_t *)smem;

    if ((k_tiles & 3u) == 0u) {
        w8a8_tensor_matmul_run<64, 64>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp,
                                       lut_tg, lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, pc, pc,
                                       valid_m, k_tiles, sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        w8a8_tensor_matmul_run<64, static_cast<int>(dynamic_extent)>(
            tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp,
            lut_tg, lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, pc, pc,
            valid_m, k_tiles, sg, r, half_id, half_base, prev_lane, C_sm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_out = valid_m * 64u;
    for (uint idx = tid; idx < total_out; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (ng < cfg.y) {
            y[ulong(m_base + m) * ld_y + ng] =
                scale_w8a8_dot(C_sm[idx], stored_row_scales[ng], x_scales[m_base + m]);
        }
    }
}

template <int TM>
inline void moe_grouped_w8a8_tensor_tile(device const uint *tile_base, uint stride_words, bool valid_tr, float fine_delta,
                                         uint nc, uint fb, thread const RingRowPlan &rp,
                                         threadgroup const ushort *lut_tg, uint lshift, uint lmask,
                                         threadgroup int8_t *W_sm0, threadgroup int8_t *W_sm1,
                                         device int8_t *x_ptr, uint pc, uint pc_max, uint m_len, uint k_tiles,
                                         uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                                         threadgroup int32_t *C_sm) {
    if ((k_tiles & 3u) == 0u) {
        w8a8_tensor_matmul_run<TM, 64>(tile_base, stride_words, valid_tr, fine_delta, nc, fb, rp,
                                       lut_tg, lshift, lmask, W_sm0, W_sm1, x_ptr, pc, pc_max,
                                       m_len, k_tiles, sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        w8a8_tensor_matmul_run<TM, static_cast<int>(dynamic_extent)>(
            tile_base, stride_words, valid_tr, fine_delta, nc, fb, rp,
            lut_tg, lshift, lmask, W_sm0, W_sm1, x_ptr, pc, pc_max,
            m_len, k_tiles, sg, r, half_id, half_base, prev_lane, C_sm);
    }
}

inline void moe_grouped_w8a8_tensor_impl(device const uint *payload_words,
                                          device const TileRowRate *row_rates_pool,
                                          device const float *scales_pool,
                                          device const ushort *lut_i8_pool,
                                          device const MetalMoeSlot *slots,
                                          device const MetalMoeTile *m_tiles,
                                          device const uint *totals,
                                          device const uint *sorted_pair,
                                          device const int8_t *x_sorted_i8,
                                          device const float *x_scales,
                                          device float *y,
                                          constant MetalMoeArgs &ma,
                                          threadgroup uchar *smem,
                                          uint2 group, uint sg, uint lane,
                                          bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    MetalMoeSlot sl = slots[mt.slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    uint n_base = group.x * 64u;
    if (n_base >= active_rows || mt.m_len == 0u) return;

    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const ushort *lut_tg = (threadgroup const ushort *)smem;
    threadgroup int8_t *W_sm0 = (threadgroup int8_t *)(smem + 2048u);
    threadgroup int8_t *W_sm1 = (threadgroup int8_t *)(smem + 6144u);

    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;
    uint tid = 32u * sg + lane;
    device const uint4 *slot_lut4 = (device const uint4 *)(lut_i8_pool + sl.lut_i8_off_elems);
    for (uint i = tid; i <= lmask / 8u; i += 128u) {
        lut_tg4[i] = slot_lut4[i];
    }

    uint active_nr = (active_rows + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);
    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = row_rates_pool[sl.row_rates_off_elems + tr];
        nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
        fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint k_tiles = sl.pc / 16u;
    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const uint *tile_base = slot_payload + (valid_tr ? row.word_offset : 0ull);
    device int8_t *x_ptr = (device int8_t *)(x_sorted_i8 + ulong(mt.pos_start) * ma.pc_max);
    threadgroup int32_t *C_sm = (threadgroup int32_t *)smem;

    if (mt.m_len > 32u) {
        moe_grouped_w8a8_tensor_tile<64>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                         W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                         sg, r, half_id, half_base, prev_lane, C_sm);
    } else if (mt.m_len > 16u) {
        moe_grouped_w8a8_tensor_tile<32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                         W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                         sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        moe_grouped_w8a8_tensor_tile<16>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                         W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                         sg, r, half_id, half_base, prev_lane, C_sm);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ng = n_base + (tid & 63u);
    if (ng < active_rows) {
        float wsc = scales_pool[sl.scales_off_elems + ng];
        uint total_out = mt.m_len * 64u;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            uint m = idx >> 6u;
            uint pos = mt.pos_start + m;
            ulong yoff;
            if (ma.y_is_rot_buf) {
                yoff = ulong(pos) * ma.pr_max * sizeof(float);
            } else {
                uint p = sorted_pair[pos];
                uint t = p / ma.top_k;
                uint s = p - t * ma.top_k;
                yoff = ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s;
            }
            device float *drow = (device float *)((device uchar *)y + yoff);
            drow[ng] = scale_w8a8_dot(C_sm[idx], wsc, x_scales[pos]);
        }
    }
}

kernel void moe_grouped_w8a8_tensor(device const uint *payload_words [[buffer(0)]],
                                    device const TileRowRate *row_rates_pool [[buffer(1)]],
                                    device const float *scales_pool [[buffer(2)]],
                                    device const ushort *lut_i8_pool [[buffer(3)]],
                                    device const MetalMoeSlot *slots [[buffer(4)]],
                                    device const MetalMoeTile *m_tiles [[buffer(5)]],
                                    device const uint *totals [[buffer(6)]],
                                    device const uint *sorted_pair [[buffer(7)]],
                                    device const int8_t *x_sorted_i8 [[buffer(8)]],
                                    device const float *x_scales [[buffer(9)]],
                                    device float *y [[buffer(10)]],
                                    constant MetalMoeArgs &ma [[buffer(11)]],
                                    threadgroup uchar *smem [[threadgroup(0)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    moe_grouped_w8a8_tensor_impl(payload_words, row_rates_pool, scales_pool, lut_i8_pool, slots,
                                 m_tiles, totals, sorted_pair, x_sorted_i8, x_scales, y, ma, smem,
                                 group, sg, lane, false, 0u, 0u, 0u, 0u);
}

kernel void moe_grouped_w8a8_tensor_uniform(device const uint *payload_words [[buffer(0)]],
                                            device const TileRowRate *row_rates_pool [[buffer(1)]],
                                            device const float *scales_pool [[buffer(2)]],
                                            device const ushort *lut_i8_pool [[buffer(3)]],
                                            device const MetalMoeSlot *slots [[buffer(4)]],
                                            device const MetalMoeTile *m_tiles [[buffer(5)]],
                                            device const uint *totals [[buffer(6)]],
                                            device const uint *sorted_pair [[buffer(7)]],
                                            device const int8_t *x_sorted_i8 [[buffer(8)]],
                                            device const float *x_scales [[buffer(9)]],
                                            device float *y [[buffer(10)]],
                                            constant MetalMoeArgs &ma [[buffer(11)]],
                                            threadgroup uchar *smem [[threadgroup(0)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    moe_grouped_w8a8_tensor_impl(payload_words, row_rates_pool, scales_pool, lut_i8_pool, slots,
                                 m_tiles, totals, sorted_pair, x_sorted_i8, x_scales, y, ma, smem,
                                 group, sg, lane, true, static_nc, static_fine_bits, lut_shift, lut_mask);
}

// ============================================================================
// Native FP4 / FP8 Pass-Through Metal 4 matmul2d Kernels (Dense & Grouped MoE)
// Chosen by Stage 1 M5 Ultra benchmark: TM=32 x TN=64 (<= 16 KB TG mem, 16 FP32 regs/thread)
// for per-block FP16 scale_dot flush; TM=64 x TN=64 x TK=64 (16 KB TG mem) for W8A8.
// ============================================================================

inline void pt_decode_tile_f16_k32(device const uchar *payload, uint rows, uint cols, uint pt_kind,
                                   uint n_base, uint k0, uint tid, threadgroup half *W_sm) {
    uint row_local = tid >> 1u;     // 0..63
    uint half_k = (tid & 1u) * 16u; // 0 or 16
    uint r_abs = n_base + row_local;
    uint k_start = k0 + half_k;
    threadgroup half *dst = W_sm + row_local * 32u + half_k;
    if (r_abs >= rows || k_start >= cols) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) dst[i] = half(0.0h);
        return;
    }
    if (pt_kind == 0x20u) { /* FP8 E4M3 */
        device const uchar *src = payload + ulong(r_abs) * cols + k_start;
        if (k_start + 16u <= cols) {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) dst[i] = pt_e4m3_to_half(src[i]);
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                dst[i] = (k_start + i < cols) ? pt_e4m3_to_half(src[i]) : half(0.0h);
            }
        }
    } else { /* MXFP4 E2M1 */
        uint row_bytes = cols >> 1u;
        device const uchar *src = payload + ulong(r_abs) * row_bytes + (k_start >> 1u);
        if (k_start + 16u <= cols) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                uchar b = src[i];
                dst[2u * i] = kPtE2M1Half[b & 0x0Fu];
                dst[2u * i + 1u] = kPtE2M1Half[b >> 4u];
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                uint c = k_start + 2u * i;
                if (c < cols) {
                    uchar b = src[i];
                    dst[2u * i] = kPtE2M1Half[b & 0x0Fu];
                    dst[2u * i + 1u] = (c + 1u < cols) ? kPtE2M1Half[b >> 4u] : half(0.0h);
                } else {
                    dst[2u * i] = half(0.0h);
                    dst[2u * i + 1u] = half(0.0h);
                }
            }
        }
    }
}

inline void pt_decode_tile_nvfp4_k16(device const uchar *payload, uint rows, uint cols,
                                     uint n_base, uint k0, uint tid, threadgroup half *W_sm) {
    uint row_local = tid >> 1u;    // 0..63
    uint half_k = (tid & 1u) * 8u; // 0 or 8
    uint r_abs = n_base + row_local;
    uint k_start = k0 + half_k;
    threadgroup half *dst = W_sm + row_local * 16u + half_k;
    if (r_abs >= rows || k_start >= cols) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) dst[i] = half(0.0h);
        return;
    }
    uint row_bytes = cols >> 1u;
    device const uchar *src = payload + ulong(r_abs) * row_bytes + (k_start >> 1u);
    if (k_start + 8u <= cols) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uchar b = src[i];
            dst[2u * i] = kPtE2M1Half[b & 0x0Fu];
            dst[2u * i + 1u] = kPtE2M1Half[b >> 4u];
        }
    } else {
        for (uint i = 0u; i < 4u; ++i) {
            uint c = k_start + 2u * i;
            if (c < cols) {
                uchar b = src[i];
                dst[2u * i] = kPtE2M1Half[b & 0x0Fu];
                dst[2u * i + 1u] = (c + 1u < cols) ? kPtE2M1Half[b >> 4u] : half(0.0h);
            } else {
                dst[2u * i] = half(0.0h);
                dst[2u * i + 1u] = half(0.0h);
            }
        }
    }
}

inline void pt_decode_tile_mxfp4_i8_k64(device const uchar *payload, device const uchar *shifts,
                                        uint rows, uint cols, uint n_base, uint k0, uint tid,
                                        threadgroup int8_t *W_sm) {
    uint row_local = tid >> 1u;
    uint half_k = (tid & 1u) * 32u;
    uint r_abs = n_base + row_local;
    uint k_start = k0 + half_k;
    threadgroup int8_t *dst = W_sm + row_local * 64u + half_k;
    if (r_abs >= rows || k_start >= cols) {
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) dst[i] = 0;
        return;
    }
    uint n_sblocks = (cols + 31u) / 32u;
    uint sh_row_bytes = (n_sblocks + 1u) >> 1u;
    uint blk = k_start >> 5u;
    uchar sh_byte = shifts[ulong(r_abs) * sh_row_bytes + (blk >> 1u)];
    uint d_b = (blk & 1u) ? (uint(sh_byte) >> 4u) : (uint(sh_byte) & 0x0Fu);
    if (d_b == 7u) {
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) dst[i] = 0;
        return;
    }
    uint row_bytes = cols >> 1u;
    device const uchar *src = payload + ulong(r_abs) * row_bytes + (k_start >> 1u);
    if (k_start + 32u <= cols) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uchar b = src[i];
            uint c0 = b & 0x0Fu, c1 = b >> 4u;
            uint m0 = (uint(kPtE2M1MagX2[c0 & 7u]) << 3u) >> d_b;
            uint m1 = (uint(kPtE2M1MagX2[c1 & 7u]) << 3u) >> d_b;
            dst[2u * i] = (c0 & 8u) ? int8_t(-int(m0)) : int8_t(m0);
            dst[2u * i + 1u] = (c1 & 8u) ? int8_t(-int(m1)) : int8_t(m1);
        }
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            uint c = k_start + 2u * i;
            if (c < cols) {
                uchar b = src[i];
                uint c0 = b & 0x0Fu, c1 = b >> 4u;
                uint m0 = (uint(kPtE2M1MagX2[c0 & 7u]) << 3u) >> d_b;
                dst[2u * i] = (c0 & 8u) ? int8_t(-int(m0)) : int8_t(m0);
                if (c + 1u < cols) {
                    uint m1 = (uint(kPtE2M1MagX2[c1 & 7u]) << 3u) >> d_b;
                    dst[2u * i + 1u] = (c1 & 8u) ? int8_t(-int(m1)) : int8_t(m1);
                } else {
                    dst[2u * i + 1u] = 0;
                }
            } else {
                dst[2u * i] = 0;
                dst[2u * i + 1u] = 0;
            }
        }
    }
}

inline void pt_decode_tile_nvfp4_i8_k64(device const uchar *payload, device const uchar *m_b_buf,
                                        uint rows, uint cols, uint n_base, uint k0, uint tid,
                                        threadgroup int8_t *W_sm) {
    uint row_local = tid >> 1u;
    uint half_k = (tid & 1u) * 32u;
    uint r_abs = n_base + row_local;
    uint k_start = k0 + half_k;
    threadgroup int8_t *dst = W_sm + row_local * 64u + half_k;
    if (r_abs >= rows || k_start >= cols) {
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) dst[i] = 0;
        return;
    }
    uint m_row_elems = (cols + 15u) / 16u;
    uint blk0 = k_start >> 4u;
    uint m0_b = m_b_buf[ulong(r_abs) * m_row_elems + blk0];
    uint m1_b = (blk0 + 1u < m_row_elems) ? m_b_buf[ulong(r_abs) * m_row_elems + blk0 + 1u] : 0u;
    uint row_bytes = cols >> 1u;
    device const uchar *src = payload + ulong(r_abs) * row_bytes + (k_start >> 1u);
    for (uint i = 0u; i < 16u; ++i) {
        uint c = k_start + 2u * i;
        uint mb = (i < 8u) ? m0_b : m1_b;
        if (c < cols) {
            uchar b = src[i];
            uint c0 = b & 0x0Fu, c1 = b >> 4u;
            uint q0 = min((uint(kPtE2M1MagX2[c0 & 7u]) * mb + 8u) >> 4u, 127u);
            dst[2u * i] = (c0 & 8u) ? int8_t(-int(q0)) : int8_t(q0);
            if (c + 1u < cols) {
                uint q1 = min((uint(kPtE2M1MagX2[c1 & 7u]) * mb + 8u) >> 4u, 127u);
                dst[2u * i + 1u] = (c1 & 8u) ? int8_t(-int(q1)) : int8_t(q1);
            } else {
                dst[2u * i + 1u] = 0;
            }
        } else {
            dst[2u * i] = 0;
            dst[2u * i + 1u] = 0;
        }
    }
}

// Templated dense FP16 matmul2d (TM=32 x TN=64 x TK=32, exact 16 KB TG mem, 16 FP32 regs/thread)
// for FP8 & MXFP4. Compile-time specialization eliminates register spilling & dead branches on M5.
template <int PT_MODE, uint FLUSH_MODE>
inline void pt_gemm_f16_tensor_k32_impl(device const uchar *payload,
                                        device const uchar *scales,
                                        device const half *x_f16,
                                        device const float *x_scales,
                                        device float *y,
                                        constant PtDenseCfg &cfg,
                                        ulong ld_y,
                                        threadgroup half *W_sm0,
                                        threadgroup half *W_sm1,
                                        threadgroup float *C_blk_sm,
                                        uint2 group, uint sg, uint lane) {
    uint m_base = group.y * 32u;
    if (m_base >= cfg.batch) return;
    uint valid_m = min(32u, cfg.batch - m_base);
    uint n_base = group.x * 64u;
    uint tid = 32u * sg + lane;

    float C_acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) C_acc[i] = 0.0f;

    uint n_col = tid & 63u;
    uint m_off = tid >> 6u; // 0 or 1
    uint r_abs = n_base + n_col;
    ulong s_row_off = (r_abs < cfg.rows) ? ulong(r_abs / cfg.eff_br) * ulong(cfg.scale_cols) : 0ull;

    matmul2d<matmul2d_descriptor(32, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_mul;
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * cfg.pad_k);
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(32, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm_mul.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    auto decode_tile = [&](uint k0, threadgroup half *dst_sm) {
        if constexpr (PT_MODE == 1) {
            pt_decode_tile_f16_k32(payload, cfg.rows, cfg.cols, 0x20u, n_base, k0, tid, dst_sm);
        } else if constexpr (PT_MODE == 2) {
            pt_decode_tile_f16_k32(payload, cfg.rows, cfg.cols, 0x10u, n_base, k0, tid, dst_sm);
        } else {
            pt_decode_tile_f16_k32(payload, cfg.rows, cfg.cols, cfg.pt_kind, n_base, k0, tid, dst_sm);
        }
    };

    uint n_steps = cfg.pad_k / 32u;
    if (n_steps > 0u) {
        decode_tile(0u, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (FLUSH_MODE == 1u) {
        for (uint step = 0u; step < n_steps; ++step) {
            threadgroup half *w_cur = (step & 1u) ? W_sm1 : W_sm0;
            threadgroup half *w_nxt = (step & 1u) ? W_sm0 : W_sm1;
            uint next_step = step + 1u;
            if (next_step < n_steps) decode_tile(next_step * 32u, w_nxt);

            auto tX = tensor(x_ptr + step * 32u, dextents<int32_t, 2>(32, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
            auto tW = tensor(w_cur, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
            mm_mul.run(tX, tW, cT);

            auto tC = tensor(C_blk_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
            cT.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float bs = 0.0f;
            if (r_abs < cfg.rows) {
                if constexpr (PT_MODE == 2) bs = pt_decode_e8m0_f32(scales[ulong(s_row_off) + step]);
                else bs = pt_load_scale_f32(scales, ulong(s_row_off) + step, cfg.scale_kind);
            }
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint m = m_off + 2u * i;
                if (m < valid_m) C_acc[i] += scale_dot(C_blk_sm[m * 64u + n_col], bs, x_scales[m_base + m]);
            }
            if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        matmul2d<matmul2d_descriptor(32, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
                 execution_simdgroups<4>> mm_acc;
        uint steps_per_flush = (FLUSH_MODE > 0u) ? FLUSH_MODE : cfg.aux;
        uint sub = 0u;
        uint k_blk = 0u;
        for (uint step = 0u; step < n_steps; ++step) {
            threadgroup half *w_cur = (step & 1u) ? W_sm1 : W_sm0;
            threadgroup half *w_nxt = (step & 1u) ? W_sm0 : W_sm1;
            uint next_step = step + 1u;
            if (next_step < n_steps) decode_tile(next_step * 32u, w_nxt);

            auto tX = tensor(x_ptr + step * 32u, dextents<int32_t, 2>(32, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
            auto tW = tensor(w_cur, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
            if (sub == 0u) mm_mul.run(tX, tW, cT);
            else mm_acc.run(tX, tW, cT);

            bool is_flush = (sub + 1u == steps_per_flush) || (next_step == n_steps);
            if (is_flush) {
                auto tC = tensor(C_blk_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
                cT.store(tC);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float bs = (r_abs < cfg.rows) ? pt_load_scale_f32(scales, ulong(s_row_off) + k_blk, cfg.scale_kind) : 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    uint m = m_off + 2u * i;
                    if (m < valid_m) C_acc[i] += scale_dot(C_blk_sm[m * 64u + n_col], bs, x_scales[m_base + m]);
                }
                sub = 0u;
                ++k_blk;
                if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                ++sub;
                if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (r_abs < cfg.rows) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint m = m_off + 2u * i;
            if (m < valid_m) y[ulong(m_base + m) * ld_y + r_abs] = C_acc[i];
        }
    }
}

kernel void pt_gemm_f16_tensor_k32(device const uchar *payload [[buffer(0)]],
                                   device const uchar *scales [[buffer(1)]],
                                   device const half *x_f16 [[buffer(2)]],
                                   device const float *x_scales [[buffer(3)]],
                                   device float *y [[buffer(4)]],
                                   constant PtDenseCfg &cfg [[buffer(5)]],
                                   constant ulong &ld_y [[buffer(6)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 32];
    threadgroup half W_sm1[64 * 32];
    threadgroup float C_blk_sm[32 * 64]; // 16384 B exact
    pt_gemm_f16_tensor_k32_impl<0, 0u>(payload, scales, x_f16, x_scales, y, cfg, ld_y, W_sm0, W_sm1, C_blk_sm, group, sg, lane);
}

kernel void pt_gemm_f16_tensor_fp8_f1(device const uchar *payload [[buffer(0)]],
                                      device const uchar *scales [[buffer(1)]],
                                      device const half *x_f16 [[buffer(2)]],
                                      device const float *x_scales [[buffer(3)]],
                                      device float *y [[buffer(4)]],
                                      constant PtDenseCfg &cfg [[buffer(5)]],
                                      constant ulong &ld_y [[buffer(6)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 32];
    threadgroup half W_sm1[64 * 32];
    threadgroup float C_blk_sm[32 * 64];
    pt_gemm_f16_tensor_k32_impl<1, 1u>(payload, scales, x_f16, x_scales, y, cfg, ld_y, W_sm0, W_sm1, C_blk_sm, group, sg, lane);
}

kernel void pt_gemm_f16_tensor_fp8_f4(device const uchar *payload [[buffer(0)]],
                                      device const uchar *scales [[buffer(1)]],
                                      device const half *x_f16 [[buffer(2)]],
                                      device const float *x_scales [[buffer(3)]],
                                      device float *y [[buffer(4)]],
                                      constant PtDenseCfg &cfg [[buffer(5)]],
                                      constant ulong &ld_y [[buffer(6)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 32];
    threadgroup half W_sm1[64 * 32];
    threadgroup float C_blk_sm[32 * 64];
    pt_gemm_f16_tensor_k32_impl<1, 4u>(payload, scales, x_f16, x_scales, y, cfg, ld_y, W_sm0, W_sm1, C_blk_sm, group, sg, lane);
}

kernel void pt_gemm_f16_tensor_mxfp4_f1(device const uchar *payload [[buffer(0)]],
                                        device const uchar *scales [[buffer(1)]],
                                        device const half *x_f16 [[buffer(2)]],
                                        device const float *x_scales [[buffer(3)]],
                                        device float *y [[buffer(4)]],
                                        constant PtDenseCfg &cfg [[buffer(5)]],
                                        constant ulong &ld_y [[buffer(6)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 32];
    threadgroup half W_sm1[64 * 32];
    threadgroup float C_blk_sm[32 * 64];
    pt_gemm_f16_tensor_k32_impl<2, 1u>(payload, scales, x_f16, x_scales, y, cfg, ld_y, W_sm0, W_sm1, C_blk_sm, group, sg, lane);
}

// Dense FP16 matmul2d (TM=32 x TN=64 x TK=16, 12 KB TG mem) for NVFP4_MUL / NVFP4_DIV (TK=32 kept disabled).
kernel void pt_gemm_f16_tensor_nvfp4_k16(device const uchar *payload [[buffer(0)]],
                                         device const uchar *scales [[buffer(1)]],
                                         device const half *x_f16 [[buffer(2)]],
                                         device const float *x_scales [[buffer(3)]],
                                         device float *y [[buffer(4)]],
                                         constant PtDenseCfg &cfg [[buffer(5)]],
                                         constant ulong &ld_y [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 16];
    threadgroup half W_sm1[64 * 16];
    threadgroup float C_blk_sm[32 * 64]; // Total TG mem = 2048 + 2048 + 8192 = 12288 B

    uint m_base = group.y * 32u;
    if (m_base >= cfg.batch) return;
    uint valid_m = min(32u, cfg.batch - m_base);
    uint n_base = group.x * 64u;
    uint tid = 32u * sg + lane;

    float C_acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) C_acc[i] = 0.0f;

    uint n_col = tid & 63u;
    uint m_off = tid >> 6u;
    uint r_abs = n_base + n_col;
    ulong s_row_off = (r_abs < cfg.rows) ? ulong(r_abs) * cfg.scale_cols : 0ull;
    bool is_div = (cfg.pt_kind == 0x12u);

    matmul2d<matmul2d_descriptor(32, 64, 16, false, true, true, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_mul;
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * cfg.pad_k);
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(16, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(16, 64), array<int, 2>({1, 16}));
    auto cT = mm_mul.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    uint n_steps = (cfg.cols + 15u) / 16u;
    if (n_steps > 0u) {
        pt_decode_tile_nvfp4_k16(payload, cfg.rows, cfg.cols, n_base, 0u, tid, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint step = 0u; step < n_steps; ++step) {
        threadgroup half *w_cur = (step & 1u) ? W_sm1 : W_sm0;
        threadgroup half *w_nxt = (step & 1u) ? W_sm0 : W_sm1;
        uint next_step = step + 1u;
        if (next_step < n_steps) {
            pt_decode_tile_nvfp4_k16(payload, cfg.rows, cfg.cols, n_base, next_step * 16u, tid, w_nxt);
        }

        auto tX = tensor(x_ptr + step * 16u, dextents<int32_t, 2>(16, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(16, 64), array<int, 2>({1, 16}));
        mm_mul.run(tX, tW, cT);

        auto tC = tensor(C_blk_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bs = (r_abs < cfg.rows) ? pt_fold_nvfp4_scale_f32(scales[s_row_off + step], cfg.global_scale, is_div) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint m = m_off + 2u * i;
            if (m < valid_m) {
                C_acc[i] += scale_dot(C_blk_sm[m * 64u + n_col], bs, x_scales[m_base + m]);
            }
        }
        if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_abs < cfg.rows) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint m = m_off + 2u * i;
            if (m < valid_m) y[ulong(m_base + m) * ld_y + r_abs] = C_acc[i];
        }
    }
}

template <bool IS_NVFP4>
inline void pt_gemm_w8a8_dense_impl(device const uchar *payload, device const uchar *sidecar,
                                    device const float *row_scales, device const int8_t *x_i8,
                                    device const float *x_scales, device float *y,
                                    constant PtDenseCfg &cfg, ulong ld_y,
                                    threadgroup uchar *smem, uint2 group, uint sg, uint lane) {
    threadgroup int8_t *W_sm0 = (threadgroup int8_t *)smem;
    threadgroup int8_t *W_sm1 = (threadgroup int8_t *)(smem + 4096u);
    threadgroup int32_t *C_sm = (threadgroup int32_t *)smem;

    uint m_base = group.y * 64u;
    if (m_base >= cfg.batch) return;
    uint valid_m = min(64u, cfg.batch - m_base);
    uint n_base = group.x * 64u;
    uint tid = 32u * sg + lane;

    matmul2d<matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    device int8_t *x_ptr = (device int8_t *)(x_i8 + ulong(m_base) * cfg.pad_k);
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), int32_t>();

    uint n_steps = cfg.pad_k / 64u;
    if (n_steps > 0u) {
        if constexpr (IS_NVFP4) pt_decode_tile_nvfp4_i8_k64(payload, sidecar, cfg.rows, cfg.cols, n_base, 0u, tid, W_sm0);
        else pt_decode_tile_mxfp4_i8_k64(payload, sidecar, cfg.rows, cfg.cols, n_base, 0u, tid, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint s = 0u; s < n_steps; ++s) {
        threadgroup int8_t *w_cur = (s & 1u) ? W_sm1 : W_sm0;
        threadgroup int8_t *w_nxt = (s & 1u) ? W_sm0 : W_sm1;
        if (s + 1u < n_steps) {
            if constexpr (IS_NVFP4) pt_decode_tile_nvfp4_i8_k64(payload, sidecar, cfg.rows, cfg.cols, n_base, (s + 1u) * 64u, tid, w_nxt);
            else pt_decode_tile_mxfp4_i8_k64(payload, sidecar, cfg.rows, cfg.cols, n_base, (s + 1u) * 64u, tid, w_nxt);
        }
        auto tX = tensor(x_ptr + s * 64u, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, int(cfg.pad_k)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
        mm.run(tX, tW, cT);
        if (s + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = valid_m * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (ng < cfg.rows) {
            y[ulong(m_base + m) * ld_y + ng] = scale_w8a8_dot(C_sm[idx], row_scales[ng], x_scales[m_base + m]);
        }
    }
}

kernel void pt_gemm_w8a8_mxfp4_tensor(device const uchar *payload [[buffer(0)]],
                                      device const uchar *shifts [[buffer(1)]],
                                      device const float *row_scales [[buffer(2)]],
                                      device const int8_t *x_i8 [[buffer(3)]],
                                      device const float *x_scales [[buffer(4)]],
                                      device float *y [[buffer(5)]],
                                      constant PtDenseCfg &cfg [[buffer(6)]],
                                      constant ulong &ld_y [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    pt_gemm_w8a8_dense_impl<false>(payload, shifts, row_scales, x_i8, x_scales, y, cfg, ld_y, smem, group, sg, lane);
}

kernel void pt_gemm_w8a8_nvfp4_tensor(device const uchar *payload [[buffer(0)]],
                                      device const uchar *m_b [[buffer(1)]],
                                      device const float *row_scales [[buffer(2)]],
                                      device const int8_t *x_i8 [[buffer(3)]],
                                      device const float *x_scales [[buffer(4)]],
                                      device float *y [[buffer(5)]],
                                      constant PtDenseCfg &cfg [[buffer(6)]],
                                      constant ulong &ld_y [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    pt_gemm_w8a8_dense_impl<true>(payload, m_b, row_scales, x_i8, x_scales, y, cfg, ld_y, smem, group, sg, lane);
}

// Grouped MoE FP16 matmul2d (TM=32 x TN=64 x TK=32, exact 16 KB TG mem) for FP8 & MXFP4.
kernel void pt_moe_grouped_f16_tensor_k32(device const uchar *blob_bytes [[buffer(0)]],
                                          device const MetalMoePtSlot *slots [[buffer(1)]],
                                          device const MetalMoeTile *m_tiles [[buffer(2)]],
                                          device const uint *totals [[buffer(3)]],
                                          device const uint *sorted_pair [[buffer(4)]],
                                          device const half *x_sorted_f16 [[buffer(5)]],
                                          device const float *x_scales [[buffer(6)]],
                                          device float *y [[buffer(7)]],
                                          constant MetalMoeArgs &ma [[buffer(8)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 32];
    threadgroup half W_sm1[64 * 32];
    threadgroup float C_blk_sm[32 * 64]; // 16384 B exact

    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    if (mt.m_len == 0u) return;
    MetalMoePtSlot sl = slots[mt.slot];
    uint n_base = group.x * 64u;
    if (n_base >= sl.rows) return;
    uint tid = 32u * sg + lane;

    float C_acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) C_acc[i] = 0.0f;

    uint n_col = tid & 63u;
    uint m_off = tid >> 6u;
    uint r_abs = n_base + n_col;
    uint eff_br = (sl.block_rows == 0u) ? sl.rows : sl.block_rows;
    uint eff_bc = (sl.block_cols == 0u) ? sl.cols : sl.block_cols;
    ulong s_row_off = (r_abs < sl.rows) ? ulong(r_abs / eff_br) * sl.scale_cols : 0ull;
    device const uchar *payload = blob_bytes + sl.payload_off_bytes;
    device const uchar *scales = blob_bytes + sl.scales_off_bytes;

    matmul2d<matmul2d_descriptor(32, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_mul;
    matmul2d<matmul2d_descriptor(32, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm_acc;

    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(32, int(mt.m_len)), array<int, 2>({1, int(ma.pc_max)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm_acc.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    uint n_steps = ma.pc_max / 32u;
    uint steps_per_flush = (sl.block_cols == 0u) ? n_steps : max(1u, eff_bc / 32u);
    if (n_steps > 0u) {
        pt_decode_tile_f16_k32(payload, sl.rows, sl.cols, sl.pt_kind, n_base, 0u, tid, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sub = 0u;
    uint k_blk = 0u;
    for (uint step = 0u; step < n_steps; ++step) {
        threadgroup half *w_cur = (step & 1u) ? W_sm1 : W_sm0;
        threadgroup half *w_nxt = (step & 1u) ? W_sm0 : W_sm1;
        uint next_step = step + 1u;
        if (next_step < n_steps) {
            pt_decode_tile_f16_k32(payload, sl.rows, sl.cols, sl.pt_kind, n_base, next_step * 32u, tid, w_nxt);
        }
        auto tX = tensor(x_ptr + step * 32u, dextents<int32_t, 2>(32, int(mt.m_len)), array<int, 2>({1, int(ma.pc_max)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
        if (sub == 0u) mm_mul.run(tX, tW, cT);
        else mm_acc.run(tX, tW, cT);

        bool is_flush = (sub + 1u == steps_per_flush) || (next_step == n_steps);
        if (is_flush) {
            auto tC = tensor(C_blk_sm, dextents<int32_t, 2>(64, int(mt.m_len)), array<int, 2>({1, 64}));
            cT.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float bs = (r_abs < sl.rows) ? pt_load_scale_f32(scales, s_row_off + k_blk, sl.scale_kind) : 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint m = m_off + 2u * i;
                if (m < mt.m_len) {
                    C_acc[i] += scale_dot(C_blk_sm[m * 64u + n_col], bs, x_scales[mt.pos_start + m]);
                }
            }
            sub = 0u;
            ++k_blk;
            if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            ++sub;
            if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (r_abs < sl.rows) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint m = m_off + 2u * i;
            if (m < mt.m_len) {
                uint p = sorted_pair[mt.pos_start + m];
                uint t = p / ma.top_k;
                uint s = p - t * ma.top_k;
                device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
                drow[r_abs] = C_acc[i];
            }
        }
    }
}

// Grouped MoE FP16 matmul2d (TM=32 x TN=64 x TK=16, 12 KB TG mem) for NVFP4_MUL / NVFP4_DIV.
kernel void pt_moe_grouped_f16_tensor_nvfp4_k16(device const uchar *blob_bytes [[buffer(0)]],
                                                device const MetalMoePtSlot *slots [[buffer(1)]],
                                                device const MetalMoeTile *m_tiles [[buffer(2)]],
                                                device const uint *totals [[buffer(3)]],
                                                device const uint *sorted_pair [[buffer(4)]],
                                                device const half *x_sorted_f16 [[buffer(5)]],
                                                device const float *x_scales [[buffer(6)]],
                                                device float *y [[buffer(7)]],
                                                constant MetalMoeArgs &ma [[buffer(8)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half W_sm0[64 * 16];
    threadgroup half W_sm1[64 * 16];
    threadgroup float C_blk_sm[32 * 64]; // 12288 B

    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    if (mt.m_len == 0u) return;
    MetalMoePtSlot sl = slots[mt.slot];
    uint n_base = group.x * 64u;
    if (n_base >= sl.rows) return;
    uint tid = 32u * sg + lane;

    float C_acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) C_acc[i] = 0.0f;

    uint n_col = tid & 63u;
    uint m_off = tid >> 6u;
    uint r_abs = n_base + n_col;
    ulong s_row_off = (r_abs < sl.rows) ? ulong(r_abs) * sl.scale_cols : 0ull;
    bool is_div = (sl.pt_kind == 0x12u);
    device const uchar *payload = blob_bytes + sl.payload_off_bytes;
    device const uchar *scales = blob_bytes + sl.scales_off_bytes;

    matmul2d<matmul2d_descriptor(32, 64, 16, false, true, true, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<4>> mm_mul;
    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(16, int(mt.m_len)), array<int, 2>({1, int(ma.pc_max)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(16, 64), array<int, 2>({1, 16}));
    auto cT = mm_mul.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    uint n_steps = (sl.cols + 15u) / 16u;
    if (n_steps > 0u) {
        pt_decode_tile_nvfp4_k16(payload, sl.rows, sl.cols, n_base, 0u, tid, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint step = 0u; step < n_steps; ++step) {
        threadgroup half *w_cur = (step & 1u) ? W_sm1 : W_sm0;
        threadgroup half *w_nxt = (step & 1u) ? W_sm0 : W_sm1;
        uint next_step = step + 1u;
        if (next_step < n_steps) {
            pt_decode_tile_nvfp4_k16(payload, sl.rows, sl.cols, n_base, next_step * 16u, tid, w_nxt);
        }
        auto tX = tensor(x_ptr + step * 16u, dextents<int32_t, 2>(16, int(mt.m_len)), array<int, 2>({1, int(ma.pc_max)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(16, 64), array<int, 2>({1, 16}));
        mm_mul.run(tX, tW, cT);

        auto tC = tensor(C_blk_sm, dextents<int32_t, 2>(64, int(mt.m_len)), array<int, 2>({1, 64}));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bs = (r_abs < sl.rows) ? pt_fold_nvfp4_scale_f32(scales[s_row_off + step], sl.global_scale, is_div) : 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint m = m_off + 2u * i;
            if (m < mt.m_len) {
                C_acc[i] += scale_dot(C_blk_sm[m * 64u + n_col], bs, x_scales[mt.pos_start + m]);
            }
        }
        if (next_step < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r_abs < sl.rows) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint m = m_off + 2u * i;
            if (m < mt.m_len) {
                uint p = sorted_pair[mt.pos_start + m];
                uint t = p / ma.top_k;
                uint s = p - t * ma.top_k;
                device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
                drow[r_abs] = C_acc[i];
            }
        }
    }
}

template <bool IS_NVFP4>
inline void pt_moe_grouped_w8a8_impl(device const uchar *blob_bytes,
                                     device const uchar *sidecar_pool,
                                     device const float *row_scales_pool,
                                     device const MetalMoePtSlot *slots,
                                     device const MetalMoeTile *m_tiles,
                                     device const uint *totals,
                                     device const uint *sorted_pair,
                                     device const int8_t *x_sorted_i8,
                                     device const float *x_scales,
                                     device float *y,
                                     constant MetalMoeArgs &ma,
                                     threadgroup uchar *smem,
                                     uint2 group, uint sg, uint lane) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    if (mt.m_len == 0u) return;
    MetalMoePtSlot sl = slots[mt.slot];
    uint n_base = group.x * 64u;
    if (n_base >= sl.rows) return;
    uint tid = 32u * sg + lane;

    threadgroup int8_t *W_sm0 = (threadgroup int8_t *)smem;
    threadgroup int8_t *W_sm1 = (threadgroup int8_t *)(smem + 4096u);
    threadgroup int32_t *C_sm = (threadgroup int32_t *)smem;

    device const uchar *payload = blob_bytes + sl.payload_off_bytes;
    device const uchar *sidecar = sidecar_pool + sl.sidecar_off_bytes;
    device const float *rscales = row_scales_pool + sl.sidecar_row_scales_off_elems;

    matmul2d<matmul2d_descriptor(64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    device int8_t *x_ptr = (device int8_t *)(x_sorted_i8 + ulong(mt.pos_start) * ma.pc_max);
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(64, int(mt.m_len)), array<int, 2>({1, int(ma.pc_max)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), int32_t>();

    uint n_steps = ma.pc_max / 64u;
    if (n_steps > 0u) {
        if constexpr (IS_NVFP4) pt_decode_tile_nvfp4_i8_k64(payload, sidecar, sl.rows, sl.cols, n_base, 0u, tid, W_sm0);
        else pt_decode_tile_mxfp4_i8_k64(payload, sidecar, sl.rows, sl.cols, n_base, 0u, tid, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint s = 0u; s < n_steps; ++s) {
        threadgroup int8_t *w_cur = (s & 1u) ? W_sm1 : W_sm0;
        threadgroup int8_t *w_nxt = (s & 1u) ? W_sm0 : W_sm1;
        if (s + 1u < n_steps) {
            if constexpr (IS_NVFP4) pt_decode_tile_nvfp4_i8_k64(payload, sidecar, sl.rows, sl.cols, n_base, (s + 1u) * 64u, tid, w_nxt);
            else pt_decode_tile_mxfp4_i8_k64(payload, sidecar, sl.rows, sl.cols, n_base, (s + 1u) * 64u, tid, w_nxt);
        }
        auto tX = tensor(x_ptr + s * 64u, dextents<int32_t, 2>(64, int(mt.m_len)), array<int, 2>({1, int(ma.pc_max)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
        mm.run(tX, tW, cT);
        if (s + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(mt.m_len)), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = mt.m_len * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (ng < sl.rows) {
            uint p = sorted_pair[mt.pos_start + m];
            uint t = p / ma.top_k;
            uint s = p - t * ma.top_k;
            device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
            drow[ng] = scale_w8a8_dot(C_sm[idx], rscales[ng], x_scales[mt.pos_start + m]);
        }
    }
}

kernel void pt_moe_grouped_w8a8_mxfp4_tensor(device const uchar *blob_bytes [[buffer(0)]],
                                             device const uchar *sidecar_pool [[buffer(1)]],
                                             device const float *row_scales_pool [[buffer(2)]],
                                             device const MetalMoePtSlot *slots [[buffer(3)]],
                                             device const MetalMoeTile *m_tiles [[buffer(4)]],
                                             device const uint *totals [[buffer(5)]],
                                             device const uint *sorted_pair [[buffer(6)]],
                                             device const int8_t *x_sorted_i8 [[buffer(7)]],
                                             device const float *x_scales [[buffer(8)]],
                                             device float *y [[buffer(9)]],
                                             constant MetalMoeArgs &ma [[buffer(10)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    pt_moe_grouped_w8a8_impl<false>(blob_bytes, sidecar_pool, row_scales_pool, slots, m_tiles, totals,
                                    sorted_pair, x_sorted_i8, x_scales, y, ma, smem, group, sg, lane);
}

kernel void pt_moe_grouped_w8a8_nvfp4_tensor(device const uchar *blob_bytes [[buffer(0)]],
                                             device const uchar *sidecar_pool [[buffer(1)]],
                                             device const float *row_scales_pool [[buffer(2)]],
                                             device const MetalMoePtSlot *slots [[buffer(3)]],
                                             device const MetalMoeTile *m_tiles [[buffer(4)]],
                                             device const uint *totals [[buffer(5)]],
                                             device const uint *sorted_pair [[buffer(6)]],
                                             device const int8_t *x_sorted_i8 [[buffer(7)]],
                                             device const float *x_scales [[buffer(8)]],
                                             device float *y [[buffer(9)]],
                                             constant MetalMoeArgs &ma [[buffer(10)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint sg [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    pt_moe_grouped_w8a8_impl<true>(blob_bytes, sidecar_pool, row_scales_pool, slots, m_tiles, totals,
                                   sorted_pair, x_sorted_i8, x_scales, y, ma, smem, group, sg, lane);
}
)FTQ";

const char kShaderTensorFp4[] = R"FTQ(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <int TM>
inline void fp4_tensor_kloop32(device const uint *tile_base, uint stride_words, bool valid_tr,
                               uint nc, thread const RingRowPlan &rp,
                               threadgroup const uchar *lut_rep4, uint c_quad,
                               uint lshift, uint lmask,
                               threadgroup uchar *W_sm0, threadgroup uchar *W_sm1,
                               device half *x_ptr, uint pc, uint ld_x, uint valid_m, uint k_tiles,
                               uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                               threadgroup float *C_sm) {
    using E2 = dextents<int32_t, 2>;
    matmul2d<
        matmul2d_descriptor(
            TM, 64, 32, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, E2(int(pc), int(valid_m)), array<int, 2>({1, int(ld_x)}));
    auto tW_desc = tensor<threadgroup metal_fp4_e2m1_format, E2, tensor_inline>(W_sm0, E2(32, 64));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        threadgroup uint2 *w_tg0 = (threadgroup uint2 *)(W_sm0 + (16u * sg + r) * 16u + half_id * 8u);
        if (valid_tr && half_id < k_tiles) {
            decode_tile_to_fp4_sm(tile_base + ulong(half_id) * stride_words, r, half_base, prev_lane,
                                  nc, rp, lut_rep4, c_quad, lshift, lmask, w_tg0);
        } else {
            *w_tg0 = uint2(0u, 0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup uchar *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        threadgroup uchar *w_next = (buf == 0u) ? W_sm1 : W_sm0;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) {
            uint k_next = next_k0 + half_id;
            threadgroup uint2 *w_tg_next = (threadgroup uint2 *)(w_next + (16u * sg + r) * 16u + half_id * 8u);
            if (valid_tr && k_next < k_tiles) {
                decode_tile_to_fp4_sm(tile_base + ulong(k_next) * stride_words, r, half_base, prev_lane,
                                      nc, rp, lut_rep4, c_quad, lshift, lmask, w_tg_next);
            } else {
                *w_tg_next = uint2(0u, 0u);
            }
        }

        auto tX = tensor(x_ptr + k0 * 16u, E2(32, int(valid_m)), array<int, 2>({1, int(ld_x)}));
        auto tW = tensor<threadgroup metal_fp4_e2m1_format, E2, tensor_inline>(w_cur, E2(32, 64));
        mm.run(tX, tW, cT);

        if (next_k0 < k_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, E2(64, int(valid_m)), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Metal 4.1 native metal_fp4_e2m1_format dense GEMM (fb == 0, pc % 32 == 0):
// 4-way bank-partitioned 1 KB LUT in 4 KB TG + double-buffered 1 KB FP4 weight tiles; 16 KB TG SRAM total.
kernel void gemm_fp4_tensor(device const uint *payload [[buffer(0)]],
                            device const TileRowRate *tile_row_rates [[buffer(1)]],
                            device const uchar *lut_e2m1 [[buffer(2)]],
                            device const float *stored_row_scales [[buffer(3)]],
                            device const half *x_f16 [[buffer(4)]],
                            device const float *x_scales [[buffer(5)]],
                            device float *y [[buffer(6)]],
                            constant uint4 &cfg [[buffer(7)]],
                            constant uint2 &dims_pad [[buffer(8)]],
                            constant ulong &ld_y [[buffer(9)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    threadgroup uchar *lut_rep4 = smem;
    threadgroup uchar *W_sm0 = smem + 4096u;
    threadgroup uchar *W_sm1 = smem + 5120u;

    uint m_base = group.y * 64u;
    if (m_base >= cfg.z) return;

    uint tid = 32u * sg + lane;
    fill_lut_rep4_tg(lut_e2m1, lut_rep4, tid);

    uint valid_m = min(64u, cfg.z - m_base);
    uint n_base = group.x * 64u;
    uint active_nr = (dims_pad.y + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint c_quad = (lane & 24u) << 2u;

    TileRowRate row{};
    uint nc = static_nc;
    uint stride_words = nc >> 1u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = tile_row_rates[tr];
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = dims_pad.x;
    uint k_tiles = cfg.x;
    device const uint *tile_base = payload + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * pc);
    threadgroup float *C_sm = (threadgroup float *)smem;
    fp4_tensor_kloop32<64>(tile_base, stride_words, valid_tr, nc, rp, lut_rep4, c_quad,
                           lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, pc, pc, valid_m, k_tiles,
                           sg, r, half_id, half_base, prev_lane, C_sm);

    uint ng = n_base + (tid & 63u);
    if (ng < cfg.y) {
        float wsc = stored_row_scales[ng];
        uint total_out = valid_m * 64u;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            uint m = idx >> 6u;
            y[ulong(m_base + m) * ld_y + ng] = scale_dot(C_sm[idx] * 0.25f, wsc, x_scales[m_base + m]);
        }
    }
}

// Metal 4.1 native metal_fp4_e2m1_format grouped MoE prefill (uniform fb == 0, pc % 32 == 0):
// Requires only 8,192 B TG SRAM for tile_m <= 32 (4 TGs/core on M5 Ultra!) and 16,384 B for tile_m == 64 (2 TGs/core!).
kernel void moe_grouped_fp4_tensor_uniform(device const uint *payload_words [[buffer(0)]],
                                           device const TileRowRate *row_rates_pool [[buffer(1)]],
                                           device const float *scales_pool [[buffer(2)]],
                                           device const uchar *lut_e2m1_pool [[buffer(3)]],
                                           device const MetalMoeSlot *slots [[buffer(4)]],
                                           device const MetalMoeTile *m_tiles [[buffer(5)]],
                                           device const uint *totals [[buffer(6)]],
                                           device const uint *sorted_pair [[buffer(7)]],
                                           device const half *x_sorted_f16 [[buffer(8)]],
                                           device const float *x_scales [[buffer(9)]],
                                           device float *y [[buffer(10)]],
                                           constant MetalMoeArgs &ma [[buffer(11)]],
                                           threadgroup uchar *smem [[threadgroup(0)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    MetalMoeSlot sl = slots[mt.slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    uint n_base = group.x * 64u;
    if (n_base >= active_rows || mt.m_len == 0u) return;

    threadgroup uchar *lut_rep4 = smem;
    threadgroup uchar *W_sm0 = smem + 4096u;
    threadgroup uchar *W_sm1 = smem + 5120u;

    uint tid = 32u * sg + lane;
    fill_lut_rep4_tg(lut_e2m1_pool + sl.lut_half2_off_elems, lut_rep4, tid);

    uint active_nr = (active_rows + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);
    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint c_quad = (lane & 24u) << 2u;

    TileRowRate row{};
    uint nc = static_nc;
    uint stride_words = nc >> 1u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = row_rates_pool[sl.row_rates_off_elems + tr];
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint k_tiles = sl.pc / 16u;
    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const uint *tile_base = slot_payload + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    threadgroup float *C_sm = (threadgroup float *)smem;

    if (mt.m_len > 32u) {
        fp4_tensor_kloop32<64>(tile_base, stride_words, valid_tr, nc, rp, lut_rep4, c_quad,
                               lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                               sg, r, half_id, half_base, prev_lane, C_sm);
    } else if (mt.m_len > 16u) {
        fp4_tensor_kloop32<32>(tile_base, stride_words, valid_tr, nc, rp, lut_rep4, c_quad,
                               lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                               sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        fp4_tensor_kloop32<16>(tile_base, stride_words, valid_tr, nc, rp, lut_rep4, c_quad,
                               lut_shift, lut_mask, W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                               sg, r, half_id, half_base, prev_lane, C_sm);
    }

    uint ng = n_base + (tid & 63u);
    if (ng < active_rows) {
        float wsc = scales_pool[sl.scales_off_elems + ng];
        uint total_out = mt.m_len * 64u;
        for (uint idx = tid; idx < total_out; idx += 128u) {
            uint m = idx >> 6u;
            uint pos = mt.pos_start + m;
            ulong yoff;
            if (ma.y_is_rot_buf) {
                yoff = ulong(pos) * ma.pr_max * sizeof(float);
            } else {
                uint p = sorted_pair[pos];
                uint t = p / ma.top_k;
                uint s = p - t * ma.top_k;
                yoff = ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s;
            }
            device float *drow = (device float *)((device uchar *)y + yoff);
            drow[ng] = scale_dot(C_sm[idx] * 0.25f, wsc, x_scales[pos]);
        }
    }
}
)FTQ";

} // namespace ftq_metal_internal
