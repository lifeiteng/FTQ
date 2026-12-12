// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ Apple Metal backend. The shader is embedded so clients need no bundle resources.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq_metal.h"
#include "ftq_internal.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <new>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;

// Mirrors TileRowRate in MSL. Offsets are in 32-bit words, including for variable-rate tile rows.
struct TileRowRate {
    uint64_t word_offset;
    float fine_delta;
    uint16_t nc, fine_bits;
};
static_assert(sizeof(TileRowRate) == 16);

constexpr char shader[] = R"FTQ(
#include <metal_stdlib>
using namespace metal;
constant ushort static_nc [[function_constant(0)]];
constant ushort static_fine_bits [[function_constant(1)]];
constant bool variable_rate [[function_constant(2)]];
struct TileRowRate { ulong word_offset; float fine_delta; ushort nc, fine_bits; };
constant uint lut_shift [[function_constant(3)]];
constant uint lut_mask [[function_constant(4)]];
constant uint tiles_per_row [[function_constant(5)]];


inline uint state32(uint curr, uint prev, uint p) {
    uint shift = 28 - 4*p;
    return ushort(p < 3 ? (prev << (4 + 4*p)) | (curr >> shift) : curr >> shift);
}

inline uint ring_state(device const uint *tile, uint r, uint p, uint nc) {
    uint last = (((8*r+p+1)*nc) >> 3) - 1;
    uint wi = last >> 5, shift = 31 - (last & 31);
    uint v = tile[wi] >> shift;
    if (shift > 16) v |= tile[wi ? wi-1 : nc/2-1] << (32-shift);
    return ushort(v);
}

// Extract two adjacent centered fine codes from each plane, low-order planes first.
inline float2 unpack_centered_fine_code_pair(device const uint *a, uint r, uint p, uint fb) {
    uint2 u(0);
    if (fb & 4) {
        uint v = a[16*(p/4)+r] >> (8*(p%4));
        u = uint2(v, v >> 4) & 15u;
        a += 32;
    }
    if (fb & 2) {
        uint v = a[r] >> (4*p);
        u |= (uint2(v, v >> 2) & 3u) << (fb & 4);
        a += 16;
    }
    if (fb & 1) {
        uint v = ((device const ushort *)a)[r] >> (2*p);
        u |= (uint2(v, v >> 1) & 1u) << (fb & 6);
    }
    return float2(u) - float((1u << fb)-1)*0.5f;
}

inline float2 decode_pair(device const float2 *lut, uint state, device const uint *plane,
                          uint r, uint p, uint fb, float delta) {
    #pragma clang fp contract(off)
    uint h = state * 0x61C88647u;
    uint2 signs = uint2(h << 16, h) & 0x80000000u;
    float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
    return fb ? v + unpack_centered_fine_code_pair(plane,r,p,fb) * float2(delta) : v;
}

inline float2 fine_1b_f2(uint m, half4 xv0, half4 xv1, half4 xv2, half4 xv3,
                         threadgroup const half4 *f1_tg4) {
    float4 acc = fma(float4(f1_tg4[m & 15u]), float4(xv0), float4(0.0f));
    acc = fma(float4(f1_tg4[(m >> 4) & 15u]), float4(xv1), acc);
    acc = fma(float4(f1_tg4[(m >> 8) & 15u]), float4(xv2), acc);
    acc = fma(float4(f1_tg4[(m >> 12) & 15u]), float4(xv3), acc);
    return acc.xy + acc.zw;
}

inline float2 fine_2b_f2(uint w, thread const half2 xh[8], threadgroup const half2 *f2_tg) {
    float2 acc = float2(0.0f);
    for (uint p = 0; p < 8u; p++) {
        acc = fma(float2(f2_tg[(w >> (4u * p)) & 15u]), float2(xh[p]), acc);
    }
    return acc;
}

inline float2 fine_4b_f2(uint lo, uint hi, thread const half2 xh[8], threadgroup const half2 *f4_tg) {
    float2 acc = float2(0.0f);
    for (uint p = 0; p < 4u; p++) acc = fma(float2(f4_tg[(lo >> (8u * p)) & 255u]), float2(xh[p]), acc);
    for (uint p = 0; p < 4u; p++) acc = fma(float2(f4_tg[(hi >> (8u * p)) & 255u]), float2(xh[4u + p]), acc);
    return acc;
}

// Each half SIMD-group owns one tile, with one lane per row.
// Accumulates in FP32 to prevent pre-scale half overflow on high-magnitude inputs.
template<typename X, typename Y>
inline void fast_gemv(device const uint *payload, device const TileRowRate *tile_row_rates, device const uint4 *lut_buf,
                      device const float *stored_row_scales, device const X *x, device Y *y,
                      uint group, uint sg, uint lane, threadgroup uint4 *table, threadgroup half4 *f1_tg4,
                      threadgroup half2 *f2_tg, threadgroup half2 *f4_tg, threadgroup float partial[16][16]) {
    uint tid = 32*sg + lane, r = lane & 15;
    device const uint *base = payload + ulong(group)*tiles_per_row*(16 + 8*static_fine_bits);
    uint fb = static_fine_bits;
    if (tid <= lut_mask/4) table[tid] = lut_buf[tid];
    if ((fb & 1) && tid < 16)
        f1_tg4[tid] = half4(uint4(tid, tid>>1, tid>>2, tid>>3) & 1u) - 0.5h;
    if ((fb & 2) && tid < 16)
        f2_tg[tid] = half2(uint2(tid, tid>>2) & 3u) - 1.5h;
    if ((fb & 4) && tid < 256)
        f4_tg[tid] = half2(uint2(tid, tid>>4) & 15u) - 7.5h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uint *lut2 = (threadgroup const uint *)table;
    uint prev_lane = (lane & 16) | ((r-1) & 15);
    float coarse = 0, lo = 0, hi = 0;
    for (uint k = 2*sg + lane/16; k < tiles_per_row; k += 32) {
        device const uint *tile = base + ulong(k)*(16 + 8*fb);
        device const uint *plane = tile + 16;
        uint curr = tile[r], prev = simd_shuffle(curr, prev_lane);
        device const X *xp = x + 4*k;
        half4 a = half4(xp[0]), b = half4(xp[1]), c = half4(xp[2]), d = half4(xp[3]);
        half2 xh[8] = {a.xy,a.zw,b.xy,b.zw,c.xy,c.zw,d.xy,d.zw};
        uint st[8] = {
            ushort((prev << 4) | (curr >> 28)), ushort((prev << 8) | (curr >> 24)),
            ushort((prev << 12) | (curr >> 20)), ushort(curr >> 16),
            ushort(curr >> 12), ushort(curr >> 8), ushort(curr >> 4), ushort(curr)
        };
        float2 hc(0);
        #pragma unroll
        for (uint p = 0; p < 8; ++p) {
            uint h = st[p] * 0x61C88647u;
            uint v = lut2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
            hc = fma(float2(as_type<half2>(v)), float2(xh[p]), hc);
        }
        coarse += hc.x + hc.y;
        if (fb & 4) {
            float2 v = fine_4b_f2(plane[r], plane[16+r], xh, f4_tg);
            lo += v.x + v.y;
            plane += 32;
        }
        if (fb & 2) {
            float2 v = fine_2b_f2(plane[r], xh, f2_tg);
            if (fb == 6) hi += v.x + v.y;
            else lo += v.x + v.y;
            plane += 16;
        }
        if (fb & 1) {
            uint m = ((device const ushort *)plane)[r];
            float2 v = fine_1b_f2(m,a,b,c,d,f1_tg4);
            if (fb == 1) lo += v.x + v.y;
            else hi += v.x + v.y;
        }
    }
    float total = coarse;
    if (fb) total += tile_row_rates[group].fine_delta * (lo + (fb == 3 ? 4.f : 16.f)*hi);
    total += simd_shuffle_xor(total, 16);
    if (lane < 16) partial[sg][r] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 16) {
        float sum = 0;
        for (uint i = 0; i < 16; ++i) sum += partial[i][r];
        y[16*group+r] = Y(sum*stored_row_scales[16*group+r]);
    }
}

kernel void gemv_f32_fast(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                          device const uint4 *lut_buf [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                          device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 table[256];
    threadgroup half4 f1_tg4[16];
    threadgroup half2 f2_tg[16], f4_tg[256];
    threadgroup float partial[16][16];
    fast_gemv(payload, tile_row_rates, lut_buf, stored_row_scales, x, y, group, sg, lane, table, f1_tg4, f2_tg, f4_tg, partial);
}

kernel void gemv_f16_fast(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                          device const uint4 *lut_buf [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                          device const half4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 table[256];
    threadgroup half4 f1_tg4[16];
    threadgroup half2 f2_tg[16], f4_tg[256];
    threadgroup float partial[16][16];
    fast_gemv(payload, tile_row_rates, lut_buf, stored_row_scales, x, y, group, sg, lane, table, f1_tg4, f2_tg, f4_tg, partial);
}

kernel void gemv_f32_precise(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                             device const float *stored_row_scales [[buffer(3)]],
                             device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                             constant uint &tiles [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[16][16];
    uint r = lane & 15;
    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint prev_lane = (lane & 16) | ((r-1) & 15);
    float total = 0;
    for (uint k = 2*sg + lane/16; k < tiles; k += 32) {
        device const uint *tile = payload + row.word_offset + ulong(k)*(nc/2 + 8*fb);
        device const uint *plane = tile + nc/2;
        uint curr = 0, prev = 0;
        if (nc == 32) {
            curr = tile[r];
            prev = simd_shuffle(curr, prev_lane);
        }
        device const float4 *xp = x + 4*k;
        device const float2 *pairs = (device const float2 *)xp;
        for (uint p = 0; p < 8; ++p) {
            uint s = nc == 32 ? state32(curr,prev,p) : ring_state(tile,r,p,nc);
            total += dot(pairs[p], decode_pair(lut32,s,plane,r,p,fb,row.fine_delta));
        }
    }
    total += simd_shuffle_xor(total, 16);
    if (lane < 16) partial[sg][r] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 16) {
        float sum = 0;
        for (uint i = 0; i < 16; ++i) sum += partial[i][r];
        y[16*group+r] = sum*stored_row_scales[16*group+r];
    }
}

kernel void decode_f32_stored(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device float2 *out [[buffer(4)]], constant uint &tiles [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint tid = sg * 32 + lane;
    uint r = lane & 15, p = tid / 16;
    device const uint *tile = payload + row.word_offset + ulong(group.x)*(nc/2 + 8*fb);
    uint state;
    if (nc == 32) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, (lane & 16) | ((r-1) & 15));
        state = state32(curr,prev,p);
    } else {
        state = ring_state(tile,r,p,nc);
    }
    float2 v = decode_pair(lut,state,tile+nc/2,r,p,fb,row.fine_delta);
    uint outRow = group.y*16+r;
    out[(ulong(outRow)*tiles + group.x)*8+p] = v*stored_row_scales[outRow];
}

// group.x selects a block along the transformed dimension; group.y selects a line.
// Strides allow the same butterflies to operate along either axis without a transpose.
// cfg = {step, lineStride, preSign, hasSigns}
kernel void fwht128_f32(device float *data [[buffer(0)]], device const uchar *signs [[buffer(1)]],
                       constant uint4 &cfg [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint index = group.x*128 + lane;
    device float *a = data + ulong(group.y)*cfg.y + ulong(index)*cfg.x;
    float4 v, sign = float4(1.0f);
    for (uint j=0; j<4; ++j) {
        uint i = index+32*j;
        if (cfg.w) sign[j] = ((signs[i/8] >> (i&7)) & 1) ? -1.0f : 1.0f;
        v[j] = a[ulong(j)*32*cfg.x];
    }
    if (cfg.w && cfg.z) v *= sign;
    for (ushort h=1; h<32; h<<=1) {
        float4 other = simd_shuffle_xor(v,h);
        v = (lane & h) ? other-v : v+other;
    }
    v = float4(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
    v = float4(v.xy+v.zw,v.xy-v.zw);
    v *= 0.08838834764831844f;
    if (cfg.w && !cfg.z) v *= sign;
    for (uint j=0; j<4; ++j) a[ulong(j)*32*cfg.x] = v[j];
}

kernel void fwht128_f16(device half *data [[buffer(0)]], device const uchar *signs [[buffer(1)]],
                       constant uint4 &cfg [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint index = group.x*128 + lane;
    device half *a = data + ulong(group.y)*cfg.y + ulong(index)*cfg.x;
    float4 v, sign = float4(1.0f);
    for (uint j=0; j<4; ++j) {
        uint i = index+32*j;
        if (cfg.w) sign[j] = ((signs[i/8] >> (i&7)) & 1) ? -1.0f : 1.0f;
        v[j] = float(a[ulong(j)*32*cfg.x]);
    }
    if (cfg.w && cfg.z) v *= sign;
    for (ushort h=1; h<32; h<<=1) {
        float4 other = simd_shuffle_xor(v,h);
        v = (lane & h) ? other-v : v+other;
    }
    v = float4(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
    v = float4(v.xy+v.zw,v.xy-v.zw);
    v *= 0.08838834764831844f;
    if (cfg.w && !cfg.z) v *= sign;
    for (uint j=0; j<4; ++j) a[ulong(j)*32*cfg.x] = half(v[j]);
}

kernel void quantize_f32_rows_absmax_i8(device const float *w [[buffer(0)]], device char *q [[buffer(1)]],
                                       device float *dst_row_scales [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                       device const uchar *tile_row_i8_grid_eligible [[buffer(4)]],
                                       constant uint &use_tile_row_i8_grid_mask [[buffer(5)]],
                                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {pc, out_cols, out_rows, out_stride_bytes}
    if (row >= cfg.z) return;
    if (use_tile_row_i8_grid_mask && tile_row_i8_grid_eligible[row >> 4]) return;
    ulong src_base = ulong(row) * cfg.x;
    ulong dst_base = ulong(row) * cfg.w;
    uint cols = cfg.y;
    float mx = 0;
    for (uint c=lane; c<cols; c+=32) mx = max(mx,abs(w[src_base+c]));
    mx = simd_max(mx);
    float sc = mx/127.0f, inv = sc > 0 ? 127.0f/mx : 0;
    if (!lane) dst_row_scales[row] = sc;
    for (uint c=lane; c<cols; c+=32) q[dst_base+c] = char(clamp(rint(w[src_base+c]*inv),-127.0f,127.0f));
}

// Single-pass INT8 grid decode for eligible tile rows (ALL 16 lanes participate in simd_shuffle!).
// Flags row_i8_grid_overflow[outRow] = 1 whenever an unclipped value exceeds [-127, 127].
kernel void decode_i8_grid_codes(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                 device const float2 *lut [[buffer(2)]], device char *out [[buffer(3)]],
                                 constant uint4 &cfg [[buffer(4)]], device const uchar *tile_row_i8_grid_eligible [[buffer(5)]],
                                 constant uint &i8_grid_flags [[buffer(6)]], device uchar *row_i8_grid_overflow [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_bytes}; i8_grid_flags: bit 0 = use_mask, bit 1 = check_overflow.
    const bool use_tile_row_i8_grid_mask = (i8_grid_flags & 1u) != 0u;
    const bool check_overflow = (i8_grid_flags & 2u) != 0u;
    if (use_tile_row_i8_grid_mask && !tile_row_i8_grid_eligible[group.y]) return;
    uint r = lane & 15, p = 2*sg + (lane >> 4);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    device const uint *tile = payload + row.word_offset + ulong(group.x)*(nc/2 + 8*fb);
    uint state;
    if (nc == 32) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, (lane & 16) | ((r-1) & 15));
        state = state32(curr,prev,p);
    } else {
        state = ring_state(tile,r,p,nc);
    }
    uint outRow = group.y*16 + r;
    if (outRow >= cfg.y) return;
    float2 v = decode_pair(lut,state,tile+nc/2,r,p,fb,row.fine_delta);
    uint col0 = group.x*16 + 2*p;
    ulong base = ulong(outRow) * cfg.w;
    if (col0 < cfg.z) {
        float qx = rint(v.x * 64.0f);
        if (check_overflow && (qx < -127.0f || qx > 127.0f)) row_i8_grid_overflow[outRow] = 1;
        out[base + col0] = char(clamp(qx, -127.0f, 127.0f));
    }
    if (col0 + 1 < cfg.z) {
        float qy = rint(v.y * 64.0f);
        if (check_overflow && (qy < -127.0f || qy > 127.0f)) row_i8_grid_overflow[outRow] = 1;
        out[base + col0 + 1] = char(clamp(qy, -127.0f, 127.0f));
    }
}

// Conditional per-row absmax fallback ONLY for rows flagged by decode_i8_grid_codes as exceeding [-127, 127].
kernel void requantize_i8_overflow_rows_absmax(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                               device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                               device char *out [[buffer(4)]], device float *dst_row_scales [[buffer(5)]],
                                               device const uchar *row_i8_grid_overflow [[buffer(6)]], constant uint4 &cfg [[buffer(7)]],
                                               uint outRow [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_bytes}
    if (outRow >= cfg.y || !row_i8_grid_overflow[outRow]) return;
    uint tr = outRow >> 4, rr = outRow & 15;
    TileRowRate row = tile_row_rates[tr];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    float rscale = stored_row_scales[outRow];
    float mx = 0.0f;
    for (uint tc = lane; tc < cfg.x; tc += 32) {
        uint col_base = tc * 16;
        if (col_base >= cfg.z) break;
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint curr = (nc == 32) ? tile[rr] : 0u;
        uint prev = (nc == 32) ? tile[(rr - 1u) & 15u] : 0u;
        for (uint p = 0; p < 8; ++p) {
            uint state = (nc == 32) ? state32(curr, prev, p) : ring_state(tile, rr, p, nc);
            float2 v = decode_pair(lut, state, tile + nc/2, rr, p, fb, row.fine_delta) * rscale;
            uint col0 = col_base + 2*p;
            if (col0 < cfg.z)     mx = max(mx, abs(v.x));
            if (col0 + 1 < cfg.z) mx = max(mx, abs(v.y));
        }
    }
    mx = simd_max(mx);
    float sc = mx / 127.0f, inv = sc > 0.0f ? 127.0f / mx : 0.0f;
    if (!lane) dst_row_scales[outRow] = sc;
    ulong base = ulong(outRow) * cfg.w;
    for (uint tc = lane; tc < cfg.x; tc += 32) {
        uint col_base = tc * 16;
        if (col_base >= cfg.z) break;
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint curr = (nc == 32) ? tile[rr] : 0u;
        uint prev = (nc == 32) ? tile[(rr - 1u) & 15u] : 0u;
        for (uint p = 0; p < 8; ++p) {
            uint state = (nc == 32) ? state32(curr, prev, p) : ring_state(tile, rr, p, nc);
            float2 v = decode_pair(lut, state, tile + nc/2, rr, p, fb, row.fine_delta) * rscale;
            uint col0 = col_base + 2*p;
            if (col0 < cfg.z)     out[base + col0]     = char(clamp(rint(v.x * inv), -127.0f, 127.0f));
            if (col0 + 1 < cfg.z) out[base + col0 + 1] = char(clamp(rint(v.y * inv), -127.0f, 127.0f));
        }
    }
}

kernel void write_i8_grid_row_scales(device const float *stored_row_scales [[buffer(0)]], device float *dst_row_scales [[buffer(1)]],
                                     constant uint2 &cfg [[buffer(2)]], device const uchar *tile_row_i8_grid_eligible [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]]) {
    // cfg = {out_rows, use_tile_row_i8_grid_mask}
    if (gid >= cfg.x) return;
    if (cfg.y && !tile_row_i8_grid_eligible[gid >> 4]) return;
    dst_row_scales[gid] = stored_row_scales[gid] * 0.015625f;
}

// Single-pass stored-domain decode directly to FP16 [out_rows, out_cols] with arbitrary row stride.
kernel void decode_f16_stored(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device half *out [[buffer(4)]], constant uint4 &cfg [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_elems}
    uint r = lane & 15, p = 2*sg + (lane >> 4);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    device const uint *tile = payload + row.word_offset + ulong(group.x)*(nc/2 + 8*fb);
    uint state;
    if (nc == 32) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, (lane & 16) | ((r-1) & 15));
        state = state32(curr,prev,p);
    } else {
        state = ring_state(tile,r,p,nc);
    }
    uint outRow = group.y*16 + r;
    if (outRow >= cfg.y) return;
    float2 v = decode_pair(lut,state,tile+nc/2,r,p,fb,row.fine_delta) * stored_row_scales[outRow];
    uint col0 = group.x*16 + 2*p;
    ulong base = ulong(outRow) * cfg.w;
    if (col0 < cfg.z)     out[base + col0]     = half(v.x);
    if (col0 + 1 < cfg.z) out[base + col0 + 1] = half(v.y);
}

kernel void f32_to_f16_2d(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                          constant uint4 &cfg [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    // cfg = {pc, out_rows, out_cols, dst_stride_elems}; 2D grid avoids 32-bit element-index overflow.
    uint c = gid.x, r = gid.y;
    if (r >= cfg.y || c >= cfg.z) return;
    dst[ulong(r) * cfg.w + c] = half(src[ulong(r) * cfg.x + c]);
}

kernel void f16_to_f32_pad(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                           constant uint2 &cfg [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    // cfg = {valid_n, padded_n}
    if (gid < cfg.y) dst[gid] = gid < cfg.x ? float(src[gid]) : 0.0f;
}

kernel void f32_to_f16_vec(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                           constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = half(src[gid]);
}
)FTQ";
} // namespace

enum I8GridMode : uint8_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible = 1u,
    i8_grid_mixed = 2u,
};

struct ftq_metal_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> librarySafe, libraryFast;
    NSString *name;
    Pipeline fwht, fwht16, quantize_f32_rows_absmax_i8, write_i8_grid_row_scales, f32_to_f16_2d, f16ToF32Pad, f32ToF16Vec;
    NSMutableDictionary<NSNumber *, NSArray *> *cache;
    std::mutex lock;
};

struct ftq_metal_tensor {
    const ftq_metal_ctx *owner;
    ftq_format fmt;
    uint32_t pr, pc;
    size_t packed_payload_bytes;
    size_t payload_offset_bytes, inSignsOffset, outSignsOffset;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow;
    Buffer payload, tile_row_rates, tile_row_i8_grid_eligible, scales, lut32, lutHalf2, inSigns, outSigns;
    float maxLut;
    uint32_t lutEntries;
    Pipeline gemv_f32_default, gemv_f16_fast, gemv_f32_precise, decode_f32_stored, decode_i8_grid_codes,
             requantize_i8_overflow_rows_absmax, decode_f16_stored;
};

namespace {
Pipeline pipeline(ftq_metal_ctx *c, id<MTLLibrary> library, NSString *name, MTLFunctionConstantValues *constants = nil) {
    NSError *error = nil;
    id<MTLFunction> fn = constants
                             ? [library newFunctionWithName:name constantValues:constants error:&error]
                             : [library newFunctionWithName:name];
    Pipeline p = fn ? [c->device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!p)
        NSLog(@"FTQ Metal pipeline %@: %@", name, error);
    return p;
}

ftq_status specialize(ftq_metal_ctx *c, ftq_metal_tensor *w, uint16_t nc, uint16_t fb, bool var) {
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t shift = w->lutEntries == 1024 ? 21 : 22, mask = w->lutEntries - 1;
    uint32_t tiles = w->pc / 16;
    NSNumber *key = @((uint64_t(!var && nc == 32 ? tiles : 0) << 32) | (w->lutEntries << 10) | (nc << 4) | (fb << 1) | var);
    NSArray *pipelines = c->cache[key];
    if (!pipelines) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
        Pipeline gemv_f32_precise = pipeline(c, c->librarySafe, @"gemv_f32_precise", v);
        Pipeline decode_f32_stored = pipeline(c, c->librarySafe, @"decode_f32_stored", v);
        Pipeline decode_i8_grid_codes = pipeline(c, c->librarySafe, @"decode_i8_grid_codes", v);
        Pipeline requantize_i8_overflow_rows_absmax = pipeline(c, c->librarySafe, @"requantize_i8_overflow_rows_absmax", v);
        Pipeline decode_f16_stored = pipeline(c, c->librarySafe, @"decode_f16_stored", v);
        Pipeline gemv_f32_default = gemv_f32_precise, gemv_f16_fast = nil;
        if (!var && nc == 32) {
            gemv_f32_default = pipeline(c, c->libraryFast, @"gemv_f32_fast", v);
            gemv_f16_fast = pipeline(c, c->libraryFast, @"gemv_f16_fast", v);
            if (!gemv_f16_fast) return FTQ_E_BACKEND;
            if (gemv_f16_fast.threadExecutionWidth != 32 || gemv_f16_fast.maxTotalThreadsPerThreadgroup < 512)
                return FTQ_E_UNSUPPORTED;
        }
        if (!gemv_f32_default || !gemv_f32_precise || !decode_f32_stored ||
            !decode_i8_grid_codes || !requantize_i8_overflow_rows_absmax || !decode_f16_stored)
            return FTQ_E_BACKEND;
        if (gemv_f32_default.threadExecutionWidth != 32 || gemv_f32_default.maxTotalThreadsPerThreadgroup < 512 ||
            gemv_f32_precise.threadExecutionWidth != 32 || gemv_f32_precise.maxTotalThreadsPerThreadgroup < 512 ||
            decode_f32_stored.threadExecutionWidth != 32 || decode_f32_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_i8_grid_codes.threadExecutionWidth != 32 || decode_i8_grid_codes.maxTotalThreadsPerThreadgroup < 128 ||
            requantize_i8_overflow_rows_absmax.threadExecutionWidth != 32 ||
            requantize_i8_overflow_rows_absmax.maxTotalThreadsPerThreadgroup < 32 ||
            decode_f16_stored.threadExecutionWidth != 32 || decode_f16_stored.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_E_UNSUPPORTED;
        pipelines = gemv_f16_fast
                        ? @[ gemv_f32_default, gemv_f32_precise, decode_f32_stored, decode_i8_grid_codes,
                             requantize_i8_overflow_rows_absmax, decode_f16_stored, gemv_f16_fast ]
                        : @[ gemv_f32_default, gemv_f32_precise, decode_f32_stored, decode_i8_grid_codes,
                             requantize_i8_overflow_rows_absmax, decode_f16_stored ];
        c->cache[key] = pipelines;
    }
    w->gemv_f32_default = pipelines[0];
    w->gemv_f32_precise = pipelines[1];
    w->decode_f32_stored = pipelines[2];
    w->decode_i8_grid_codes = pipelines[3];
    w->requantize_i8_overflow_rows_absmax = pipelines[4];
    w->decode_f16_stored = pipelines[5];
    w->gemv_f16_fast = pipelines.count == 7 ? pipelines[6] : nil;
    return FTQ_OK;
}

Buffer allocate(ftq_metal_ctx *c, size_t bytes, const void *source = nullptr) {
    if (!bytes || bytes > c->device.maxBufferLength)
        return nil;
    return source ? [c->device newBufferWithBytes:source length:bytes options:MTLResourceStorageModeShared]
                  : [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

ftq_status finish(Command cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? FTQ_OK : FTQ_E_BACKEND;
}

void dispatch(Encoder e, size_t x, size_t y, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [e endEncoding];
}

bool rotate(ftq_metal_ctx *c, Command cmd, Buffer data, Buffer signs, size_t signsOffset, uint32_t length, uint32_t lines,
            uint32_t step, uint32_t lineStride, bool preSign) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t cfg[4] = {step, lineStride, preSign ? 1u : 0u, signs ? 1u : 0u};
    [e setComputePipelineState:c->fwht];
    [e setBuffer:data offset:0 atIndex:0];
    [e setBuffer:(signs ? signs : data) offset:(signs ? signsOffset : 0) atIndex:1];
    [e setBytes:cfg length:sizeof(cfg) atIndex:2];
    dispatch(e, length / 128, lines, 32);
    return true;
}

bool encode_stored_matrix_decode_f32(Command cmd, const ftq_metal_tensor *w, Buffer out) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16;
    [e setComputePipelineState:w->decode_f32_stored];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:out offset:0 atIndex:4];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:5];
    dispatch(e, tiles, w->pr / 16, 128);
    return true;
}

struct GemvWork {
    Buffer input, x, y;
    bool halfSafe;
};

bool prepare(ftq_metal_ctx *c, const ftq_metal_tensor *w, GemvWork &b, const float *input) {
    b.x = allocate(c, size_t(w->pc) * 4);
    b.y = allocate(c, size_t(w->pr) * 4);
    b.input = w->inSigns ? allocate(c, b.x.length) : b.x;
    if (!b.input || !b.x || !b.y)
        return false;
    auto *padded = static_cast<float *>(b.input.contents);
    std::fill(padded + w->fmt.cols, padded + w->pc, 0.0f);
    if (input)
        memcpy(b.input.contents, input, size_t(w->fmt.cols) * 4);
    else
        std::fill_n(static_cast<float *>(b.input.contents), w->fmt.cols, 1.0f);
    // Bound the eight local half FMAs, including possible FWHT amplification.
    float peak = 0;
    for (uint32_t i = 0; i < w->fmt.cols; ++i) peak = std::max(peak, std::fabs(padded[i]));
    float limit = 65000.f / (8.f * std::max(7.5f, w->maxLut));
    b.halfSafe = peak >= 0x1p-14f && peak <= limit / (w->inSigns ? 11.314f : 1.f);
    return true;
}

bool gemv(ftq_metal_ctx *c, Command cmd, const ftq_metal_tensor *w, const GemvWork &b, Buffer payload,
          size_t offset, bool preciseOnly) {
    if (w->inSigns) {
        id<MTLBlitCommandEncoder> copy = [cmd blitCommandEncoder];
        if (!copy)
            return false;
        [copy copyFromBuffer:b.input sourceOffset:0 toBuffer:b.x destinationOffset:0 size:b.x.length];
        [copy endEncoding];
        if (!rotate(c, cmd, b.x, w->inSigns, w->inSignsOffset, w->pc, 1, 1, 0, true))
            return false;
    }
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16;
    id<MTLComputePipelineState> pso = (!preciseOnly && b.halfSafe) ? w->gemv_f32_default : w->gemv_f32_precise;
    [e setComputePipelineState:pso];
    [e setBuffer:payload offset:offset atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:b.x offset:0 atIndex:4];
    [e setBuffer:b.y offset:0 atIndex:5];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:6];
    [e setBuffer:w->lut32 offset:0 atIndex:7];
    dispatch(e, w->pr / 16, 1, 512);
    return !w->outSigns || rotate(c, cmd, b.y, w->outSigns, w->outSignsOffset, w->pr, 1, 1, 0, false);
}

Buffer matrix(ftq_metal_ctx *c, const ftq_metal_tensor *w) {
    size_t elements = size_t(w->pr) * w->pc;
    return elements <= c->device.maxBufferLength / 4 ? allocate(c, elements * 4) : nil;
}
} // namespace

static ftq_status create_ctx_for_device(id<MTLDevice> dev, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!dev)
        return FTQ_E_UNSUPPORTED;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_ctx> c(new (std::nothrow) ftq_metal_ctx{});
        if (!c)
            return FTQ_E_OUT_OF_MEMORY;
        c->device = dev;
        c->name = c->device.name;
        c->queue = [c->device newCommandQueue];
        c->cache = [NSMutableDictionary new];
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError *error = nil;
        c->librarySafe = [c->device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                             options:options
                                               error:&error];
        if (!c->librarySafe) {
            NSLog(@"FTQ Metal shader compilation: %@", error);
            return FTQ_E_BACKEND;
        }
        c->libraryFast = [c->device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                 options:[MTLCompileOptions new] error:&error];
        if (!c->libraryFast) {
            NSLog(@"FTQ Metal fast shader compilation: %@", error);
            return FTQ_E_BACKEND;
        }
        c->fwht = pipeline(c.get(), c->librarySafe, @"fwht128_f32");
        c->fwht16 = pipeline(c.get(), c->librarySafe, @"fwht128_f16");
        c->quantize_f32_rows_absmax_i8 = pipeline(c.get(), c->librarySafe, @"quantize_f32_rows_absmax_i8");
        c->write_i8_grid_row_scales = pipeline(c.get(), c->librarySafe, @"write_i8_grid_row_scales");
        c->f32_to_f16_2d = pipeline(c.get(), c->librarySafe, @"f32_to_f16_2d");
        c->f16ToF32Pad = pipeline(c.get(), c->librarySafe, @"f16_to_f32_pad");
        c->f32ToF16Vec = pipeline(c.get(), c->librarySafe, @"f32_to_f16_vec");
        if (!c->queue || !c->fwht || !c->fwht16 || !c->quantize_f32_rows_absmax_i8 ||
            !c->write_i8_grid_row_scales || !c->f32_to_f16_2d ||
            !c->f16ToF32Pad || !c->f32ToF16Vec)
            return FTQ_E_BACKEND;
        if (c->fwht.threadExecutionWidth != 32 ||
            c->fwht16.threadExecutionWidth != 32 ||
            c->quantize_f32_rows_absmax_i8.threadExecutionWidth != 32)
            return FTQ_E_UNSUPPORTED;
        *out = c.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_create(ftq_metal_ctx **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    @autoreleasepool {
        return create_ctx_for_device(MTLCreateSystemDefaultDevice(), out);
    }
}

ftq_status ftq_metal_create_with_device(void *mtl_device, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!mtl_device)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        id<NSObject> obj = (__bridge id<NSObject>)mtl_device;
        if (![obj conformsToProtocol:@protocol(MTLDevice)])
            return FTQ_E_INVALID_ARG;
        return create_ctx_for_device((id<MTLDevice>)obj, out);
    }
}

void ftq_metal_destroy(ftq_metal_ctx *c) { delete c; }
const char *ftq_metal_device_name(const ftq_metal_ctx *c) { return c ? c->name.UTF8String : nullptr; }
void *ftq_metal_device(const ftq_metal_ctx *c) { return c ? (__bridge void *)c->device : nullptr; }
void ftq_metal_tensor_destroy(ftq_metal_tensor *w) { delete w; }

ftq_status ftq_metal_tensor_create(ftq_metal_ctx *c, const ftq_tensor *t, ftq_metal_tensor **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!c || !t)
        return FTQ_E_INVALID_ARG;
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt), pc = ftq_internal::padded_cols_for(t->fmt);
    if (pr < t->fmt.rows || pc < t->fmt.cols)
        return FTQ_E_BAD_SHAPE;
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK)
        return st;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_E_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = t->fmt;
        w->pr = pr;
        w->pc = pc;
        w->tile_row_rates = allocate(c, size_t(pr / 16) * sizeof(TileRowRate));
        w->tile_row_i8_grid_eligible = allocate(c, size_t(pr / 16));
        w->scales = allocate(c, size_t(pr) * 4);
        if (!w->tile_row_rates || !w->tile_row_i8_grid_eligible || !w->scales)
            return FTQ_E_OUT_OF_MEMORY;
        bool var = (t->fmt.flags & FTQ_F_VAR_RATE) != 0;
        const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
            t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
        w->may_have_i8_grid_overflow = false;
        uint32_t nr = pr / 16, num_eligible_tile_rows = 0;
        auto *tile_row_rates = static_cast<TileRowRate *>(w->tile_row_rates.contents);
        auto *host_tile_row_i8_grid_eligible = static_cast<uint8_t *>(w->tile_row_i8_grid_eligible.contents);
        ftq_rate_spec spec{};
        for (uint32_t i = 0; i < nr; ++i) {
            ftq_rate_info(var ? t->row_meta[i].rate_q3 : t->fmt.rate_q3, &spec);
            float delta = var ? t->row_meta[i].fine_delta : t->fmt.fine_delta;
            float eff_delta = delta > 0 ? delta : spec.default_delta;
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[i] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[i];
            tile_row_rates[i] = {w->packed_payload_bytes / 4, eff_delta, spec.nc, spec.fine_bits};
            w->packed_payload_bytes += size_t(pc / 16) * spec.tile_bytes;
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr)
                              ? i8_grid_all_eligible
                              : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        w->payload = allocate(c, w->packed_payload_bytes, t->payload);
        for (uint32_t i = 0; i < pr; ++i)
            static_cast<float *>(w->scales.contents)[i] = ftq_internal::load_row_scale(t, i);
        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        ftq_internal::resolve_lut_half2_u32(t->fmt.lut_kind, t->lut, lut_h2, &w->lutEntries);
        w->lutHalf2 = allocate(c, w->lutEntries * sizeof(uint32_t), lut_h2);
        ftq_internal::PairLutF32 lut;
        ftq_internal::resolve_lut_f32(t, lut);
        w->lut32 = allocate(c, lut.entries * 2 * sizeof(float));
        if (!w->lut32)
            return FTQ_E_OUT_OF_MEMORY;
        auto *pairs = static_cast<float *>(w->lut32.contents);
        for (uint32_t i = 0; i < lut.entries; ++i) {
            pairs[2*i] = lut.a[i];
            pairs[2*i+1] = lut.b[i];
            w->maxLut = std::max(w->maxLut, std::max(lut.a[i], lut.b[i]));
        }
        if (t->fmt.flags & FTQ_F_ROT_IN_128)
            w->inSigns = allocate(c, pc / 8, t->signs_in);
        if (t->fmt.flags & FTQ_F_ROT_OUT_128)
            w->outSigns = allocate(c, pr / 8, t->signs_out);
        if (!w->payload || !w->lut32 || !w->lutHalf2 || ((t->fmt.flags & FTQ_F_ROT_IN_128) && !w->inSigns) ||
            ((t->fmt.flags & FTQ_F_ROT_OUT_128) && !w->outSigns))
            return FTQ_E_OUT_OF_MEMORY;
        st = specialize(c, w.get(), var ? 0 : spec.nc, var ? 0 : spec.fine_bits, var);
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_tensor_from_blob_buffer(ftq_metal_ctx *c, const uint8_t hdr64[64],
                                             void *mtl_buf, size_t byte_offset,
                                             uint64_t blob_bytes,
                                             ftq_metal_tensor **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!c || !hdr64 || !mtl_buf)
        return FTQ_E_INVALID_ARG;
    if ((byte_offset & 7u) != 0u)
        return FTQ_E_BAD_ALIGNMENT;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device)
            return FTQ_E_INVALID_ARG;
        if (blob_bytes > buf.length || byte_offset > buf.length - blob_bytes)
            return FTQ_E_CORRUPT;
        if (buf.storageMode != MTLStorageModeShared)
            return FTQ_E_UNSUPPORTED; /* Requires shared/unified storage for CPU metadata parse */
        const uint8_t *base = static_cast<const uint8_t *>(buf.contents);
        if (!base)
            return FTQ_E_UNSUPPORTED;
        ftq_blob_layout lay{};
        ftq_status st = ftq_blob_parse_header(hdr64, blob_bytes, &lay);
        if (st != FTQ_OK)
            return st;

        /* Build borrowed host view to reuse full validation (scales, custom LUT, var-rate offsets) */
        const uint8_t *bp = base + byte_offset;
        ftq_section_spans sp{};
        sp.payload = bp + lay.payload_offset;
        sp.payload_bytes = lay.payload_bytes;
        sp.scales = bp + lay.scales_offset;
        sp.scales_bytes = lay.scales_bytes;
        if (lay.lut_bytes) { sp.lut = bp + lay.lut_offset; sp.lut_bytes = lay.lut_bytes; }
        if (lay.signs_in_bytes) { sp.signs_in = bp + lay.signs_in_offset; sp.signs_in_bytes = lay.signs_in_bytes; }
        if (lay.signs_out_bytes) { sp.signs_out = bp + lay.signs_out_offset; sp.signs_out_bytes = lay.signs_out_bytes; }
        if (lay.row_meta_bytes) { sp.row_meta = bp + lay.row_meta_offset; sp.row_meta_bytes = lay.row_meta_bytes; }
        ftq_tensor tv{};
        st = ftq_tensor_from_sections(&lay.fmt, &sp, &tv);
        if (st != FTQ_OK)
            return st;

        uint32_t pr = ftq_internal::padded_rows_for(tv.fmt), pc = ftq_internal::padded_cols_for(tv.fmt);
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_E_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = tv.fmt;
        w->pr = pr;
        w->pc = pc;
        w->tile_row_rates = allocate(c, size_t(pr / 16) * sizeof(TileRowRate));
        w->tile_row_i8_grid_eligible = allocate(c, size_t(pr / 16));
        w->scales = allocate(c, size_t(pr) * 4);
        if (!w->tile_row_rates || !w->tile_row_i8_grid_eligible || !w->scales)
            return FTQ_E_OUT_OF_MEMORY;
        bool var = (tv.fmt.flags & FTQ_F_VAR_RATE) != 0;
        const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
            tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut);
        w->may_have_i8_grid_overflow = false;
        uint32_t nr = pr / 16, num_eligible_tile_rows = 0;
        auto *tile_row_rates = static_cast<TileRowRate *>(w->tile_row_rates.contents);
        auto *host_tile_row_i8_grid_eligible = static_cast<uint8_t *>(w->tile_row_i8_grid_eligible.contents);
        ftq_rate_spec spec{};
        for (uint32_t i = 0; i < nr; ++i) {
            ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
            float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
            float eff_delta = delta > 0 ? delta : spec.default_delta;
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                tv.fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[i] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[i];
            tile_row_rates[i] = {w->packed_payload_bytes / 4, eff_delta, spec.nc, spec.fine_bits};
            w->packed_payload_bytes += size_t(pc / 16) * spec.tile_bytes;
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr)
                              ? i8_grid_all_eligible
                              : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        /* Zero-copy retain of caller's MTLBuffer for payload & rotation signs! */
        w->payload = buf;
        w->payload_offset_bytes = byte_offset + size_t(lay.payload_offset);
        if (lay.signs_in_bytes) {
            w->inSigns = buf;
            w->inSignsOffset = byte_offset + size_t(lay.signs_in_offset);
        }
        if (lay.signs_out_bytes) {
            w->outSigns = buf;
            w->outSignsOffset = byte_offset + size_t(lay.signs_out_offset);
        }
        for (uint32_t i = 0; i < pr; ++i)
            static_cast<float *>(w->scales.contents)[i] = ftq_internal::load_row_scale(&tv, i);
        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, tv.lut, lut_h2, &w->lutEntries);
        w->lutHalf2 = allocate(c, w->lutEntries * sizeof(uint32_t), lut_h2);
        ftq_internal::PairLutF32 lut;
        ftq_internal::resolve_lut_f32(&tv, lut);
        w->lut32 = allocate(c, lut.entries * 2 * sizeof(float));
        if (!w->lut32 || !w->lutHalf2)
            return FTQ_E_OUT_OF_MEMORY;
        auto *pairs = static_cast<float *>(w->lut32.contents);
        for (uint32_t i = 0; i < lut.entries; ++i) {
            pairs[2*i] = lut.a[i];
            pairs[2*i+1] = lut.b[i];
            w->maxLut = std::max(w->maxLut, std::max(lut.a[i], lut.b[i]));
        }
        st = specialize(c, w.get(), var ? 0 : spec.nc, var ? 0 : spec.fine_bits, var);
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_gemv_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, const float *x, float *y) {
    if (!c || !w || w->owner != c || !x || !y)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        GemvWork b{};
        if (!prepare(c, w, b, x))
            return FTQ_E_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        /* Always use true FP32 accumulation on the FP32 API to avoid half4 cancellation loss. */
        if (!gemv(c, cmd, w, b, w->payload, w->payload_offset_bytes, true))
            return FTQ_E_BACKEND;
        ftq_status st = finish(cmd);
        if (st == FTQ_OK)
            memcpy(y, b.y.contents, size_t(w->fmt.rows) * 4);
        return st;
    }
}

static bool check_mtl_span(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off, size_t len, size_t align) {
    if (!buf || buf.device != dev) return false;
    if (align > 1u && (off % align) != 0u) return false;
    if (len > buf.length || off > buf.length - len) return false;
    return true;
}

static bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes,
                            ptrdiff_t stride_bytes, size_t *out_span) {
    if (nrows == 0u || ncols == 0u) { *out_span = 0u; return true; }
    size_t row_bytes = 0, prev_span = 0;
    if (!ftq_internal::safe_mul_size((size_t)ncols, elem_bytes, &row_bytes)) return false;
    if (nrows > 1u) {
        if (!ftq_internal::safe_mul_size((size_t)(nrows - 1u), (size_t)stride_bytes, &prev_span)) return false;
    }
    return ftq_internal::safe_add_size(prev_span, row_bytes, out_span);
}

ftq_status ftq_metal_encode_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                     void *mtl_cmd_buf,
                                     void *mtl_buf_x, size_t off_x,
                                     void *mtl_buf_y, size_t off_y) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_x || !mtl_buf_y)
        return FTQ_E_INVALID_ARG;
    size_t x_bytes = 0, y_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)w->fmt.cols, sizeof(uint16_t), &x_bytes) ||
        !ftq_internal::safe_mul_size((size_t)w->fmt.rows, sizeof(uint16_t), &y_bytes))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (cmd.device != c->device || bx.device != c->device || by.device != c->device)
            return FTQ_E_INVALID_ARG;
        if ((off_x & 1u) != 0u || (off_y & 1u) != 0u)
            return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_bytes, 2u) ||
            !check_mtl_span(by, c->device, off_y, y_bytes, 2u))
            return FTQ_E_BUFFER_TOO_SMALL;
        bool overlap = (bx == by) &&
                       ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_bytes,
                                                         (uint64_t)off_y, (uint64_t)y_bytes);
        if (w->gemv_f16_fast != nil && !w->inSigns && !w->outSigns && !overlap &&
            w->pc == w->fmt.cols && w->pr == w->fmt.rows &&
            (off_x & 7u) == 0u &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * 2u, 8u) &&
            check_mtl_span(by, c->device, off_y, size_t(w->pr) * 2u, 2u)) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:w->gemv_f16_fast];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:by offset:off_y atIndex:5];
            dispatch(e, w->pr / 16, 1, 512);
            return FTQ_OK;
        }
        Buffer xf = allocate(c, size_t(w->pc) * 4);
        Buffer yf = allocate(c, size_t(w->pr) * 4);
        if (!xf || !yf) return FTQ_E_OUT_OF_MEMORY;
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t cfg[2] = {w->fmt.cols, w->pc};
            [e setComputePipelineState:c->f16ToF32Pad];
            [e setBuffer:bx offset:off_x atIndex:0];
            [e setBuffer:xf offset:0 atIndex:1];
            [e setBytes:cfg length:sizeof(cfg) atIndex:2];
            dispatch(e, (w->pc + 255) / 256, 1, 256);
        }
        if (w->inSigns && !rotate(c, cmd, xf, w->inSigns, w->inSignsOffset, w->pc, 1, 1, 0, true))
            return FTQ_E_BACKEND;
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t tiles = w->pc / 16;
            [e setComputePipelineState:w->gemv_f32_precise];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:yf offset:0 atIndex:5];
            [e setBytes:&tiles length:sizeof(tiles) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            dispatch(e, w->pr / 16, 1, 512);
        }
        if (w->outSigns && !rotate(c, cmd, yf, w->outSigns, w->outSignsOffset, w->pr, 1, 1, 0, false))
            return FTQ_E_BACKEND;
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t n = w->fmt.rows;
            [e setComputePipelineState:c->f32ToF16Vec];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBytes:&n length:sizeof(n) atIndex:2];
            dispatch(e, (n + 255) / 256, 1, 256);
        }
        return FTQ_OK;
    }
}

ftq_status ftq_metal_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w, const uint16_t *x, uint16_t *y) {
    if (!c || !w || w->owner != c || !x || !y)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        Buffer bx = allocate(c, size_t(w->pc) * sizeof(uint16_t));
        Buffer by = allocate(c, size_t(w->pr) * sizeof(uint16_t));
        if (!bx || !by)
            return FTQ_E_OUT_OF_MEMORY;
        auto *xp = static_cast<uint16_t *>(bx.contents);
        memcpy(xp, x, size_t(w->fmt.cols) * sizeof(uint16_t));
        if (w->pc > w->fmt.cols)
            std::fill(xp + w->fmt.cols, xp + w->pc, uint16_t(0));
        Command cmd = [c->queue commandBuffer];
        ftq_status st = ftq_metal_encode_gemv_f16(c, w, (__bridge void *)cmd,
                                                  (__bridge void *)bx, 0,
                                                  (__bridge void *)by, 0);
        if (st != FTQ_OK) return st;
        st = finish(cmd);
        if (st == FTQ_OK)
            memcpy(y, by.contents, size_t(w->fmt.rows) * sizeof(uint16_t));
        return st;
    }
}

ftq_status ftq_metal_encode_dequant_i8(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_q8, size_t off_q8,
                                       ptrdiff_t dst_row_stride_bytes,
                                       void *mtl_buf_scales, size_t off_scales,
                                       uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_q8 || !mtl_buf_scales)
        return FTQ_E_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_E_UNSUPPORTED;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    if ((uint64_t)dst_row_stride_bytes > UINT32_MAX) return FTQ_E_BAD_SHAPE;
    size_t q8_span = 0, sc_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(int8_t), dst_row_stride_bytes, &q8_span) ||
        !ftq_internal::safe_mul_size((size_t)out_rows, sizeof(float), &sc_span))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)mtl_buf_q8;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)mtl_buf_scales;
        if (cmd.device != c->device || bq.device != c->device || bs.device != c->device)
            return FTQ_E_INVALID_ARG;
        if ((off_scales & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bq, c->device, off_q8, q8_span, 1u) ||
            !check_mtl_span(bs, c->device, off_scales, sc_span, 4u))
            return FTQ_E_BUFFER_TOO_SMALL;
        if (bq == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_q8, (uint64_t)q8_span,
                                                          (uint64_t)off_scales, (uint64_t)sc_span))
            return FTQ_E_INVALID_ARG;
        const uint32_t use_tile_row_i8_grid_mask = (w->i8_grid_mode == i8_grid_mixed) ? 1u : 0u;
        const uint32_t i8_grid_flags = use_tile_row_i8_grid_mask | (w->may_have_i8_grid_overflow ? 2u : 0u);
        /* Allocate all required temporary buffers BEFORE encoding any pass so OOM never leaves a partial command buffer. */
        Buffer row_i8_grid_overflow = nil;
        if (w->i8_grid_mode == i8_grid_all_eligible || w->i8_grid_mode == i8_grid_mixed) {
            row_i8_grid_overflow = allocate(c, w->may_have_i8_grid_overflow ? size_t(out_rows) : size_t(4));
            if (!row_i8_grid_overflow) return FTQ_E_OUT_OF_MEMORY;
            if (w->may_have_i8_grid_overflow) memset(row_i8_grid_overflow.contents, 0, size_t(out_rows));
        }
        Buffer a = nil;
        if (w->i8_grid_mode == i8_grid_none_eligible || w->i8_grid_mode == i8_grid_mixed) {
            a = matrix(c, w);
            if (!a) return FTQ_E_OUT_OF_MEMORY;
        }
        if (w->i8_grid_mode == i8_grid_all_eligible || w->i8_grid_mode == i8_grid_mixed) {
            uint32_t tiles = w->pc / 16;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, (uint32_t)dst_row_stride_bytes};
            {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->decode_i8_grid_codes];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:bq offset:off_q8 atIndex:3];
                [e setBytes:cfg length:sizeof(cfg) atIndex:4];
                [e setBuffer:w->tile_row_i8_grid_eligible offset:0 atIndex:5];
                [e setBytes:&i8_grid_flags length:sizeof(i8_grid_flags) atIndex:6];
                [e setBuffer:row_i8_grid_overflow offset:0 atIndex:7];
                dispatch(e, tiles, w->pr / 16, 128);
            }
            {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                uint32_t scfg[2] = {out_rows, use_tile_row_i8_grid_mask};
                [e setComputePipelineState:c->write_i8_grid_row_scales];
                [e setBuffer:w->scales offset:0 atIndex:0];
                [e setBuffer:bs offset:off_scales atIndex:1];
                [e setBytes:scfg length:sizeof(scfg) atIndex:2];
                [e setBuffer:w->tile_row_i8_grid_eligible offset:0 atIndex:3];
                dispatch(e, (out_rows + 255) / 256, 1, 256);
            }
            if (w->may_have_i8_grid_overflow) {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->requantize_i8_overflow_rows_absmax];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bq offset:off_q8 atIndex:4];
                [e setBuffer:bs offset:off_scales atIndex:5];
                [e setBuffer:row_i8_grid_overflow offset:0 atIndex:6];
                [e setBytes:cfg length:sizeof(cfg) atIndex:7];
                dispatch(e, out_rows, 1, 32);
            }
            if (w->i8_grid_mode == i8_grid_all_eligible) return FTQ_OK;
        }
        if (!encode_stored_matrix_decode_f32(cmd, w, a)) return FTQ_E_BACKEND;
        Encoder e = [cmd computeCommandEncoder];
        if (!e) return FTQ_E_BACKEND;
        uint32_t cfg[4] = {w->pc, out_cols, out_rows, (uint32_t)dst_row_stride_bytes};
        [e setComputePipelineState:c->quantize_f32_rows_absmax_i8];
        [e setBuffer:a offset:0 atIndex:0];
        [e setBuffer:bq offset:off_q8 atIndex:1];
        [e setBuffer:bs offset:off_scales atIndex:2];
        [e setBytes:cfg length:sizeof(cfg) atIndex:3];
        [e setBuffer:w->tile_row_i8_grid_eligible offset:0 atIndex:4];
        [e setBytes:&use_tile_row_i8_grid_mask length:sizeof(use_tile_row_i8_grid_mask) atIndex:5];
        dispatch(e, out_rows, 1, 32);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_decode_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_f16, size_t off_f16,
                                       ptrdiff_t dst_row_stride_bytes,
                                       uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_f16)
        return FTQ_E_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_E_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_E_INVALID_ARG;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = (uint64_t)(dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t));
    if (stride_elems_64 > UINT32_MAX) return FTQ_E_BAD_SHAPE;
    const uint32_t stride_elems = (uint32_t)stride_elems_64;
    size_t f16_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(uint16_t), dst_row_stride_bytes, &f16_span))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bf = (__bridge id<MTLBuffer>)mtl_buf_f16;
        if (cmd.device != c->device || bf.device != c->device) return FTQ_E_INVALID_ARG;
        if ((off_f16 & 1u) != 0u) return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bf, c->device, off_f16, f16_span, 2u))
            return FTQ_E_BUFFER_TOO_SMALL;
        if (keep_rot || (!w->inSigns && !w->outSigns)) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t tiles = w->pc / 16;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_stored];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bf offset:off_f16 atIndex:4];
            [e setBytes:cfg length:sizeof(cfg) atIndex:5];
            dispatch(e, tiles, w->pr / 16, 128);
            return FTQ_OK;
        }
        Buffer a = matrix(c, w);
        if (!a) return FTQ_E_OUT_OF_MEMORY;
        if (!encode_stored_matrix_decode_f32(cmd, w, a)) return FTQ_E_BACKEND;
        if (w->inSigns && !rotate(c, cmd, a, w->inSigns, w->inSignsOffset, w->pc, w->pr, 1, w->pc, false))
            return FTQ_E_BACKEND;
        if (w->outSigns && !rotate(c, cmd, a, w->outSigns, w->outSignsOffset, w->pr, w->pc, w->pc, 1, false))
            return FTQ_E_BACKEND;
        Encoder e = [cmd computeCommandEncoder];
        if (!e) return FTQ_E_BACKEND;
        uint32_t cfg[4] = {w->pc, out_rows, out_cols, stride_elems};
        [e setComputePipelineState:c->f32_to_f16_2d];
        [e setBuffer:a offset:0 atIndex:0];
        [e setBuffer:bf offset:off_f16 atIndex:1];
        [e setBytes:cfg length:sizeof(cfg) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((out_cols + 15u) / 16u, (out_rows + 15u) / 16u, 1u)
          threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        [e endEncoding];
        return FTQ_OK;
    }
}

static ftq_status encode_fwht128_batch_impl(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                           void *mtl_buf_data, size_t off_data,
                                           uint32_t batch, uint32_t padded_width,
                                           void *mtl_buf_signs, size_t off_signs,
                                           int pre_sign, size_t elem_bytes, Pipeline pipe) {
    if (!c || !mtl_cmd_buf || !mtl_buf_data)
        return FTQ_E_INVALID_ARG;
    if (batch == 0u || padded_width == 0u || (padded_width & 127u) != 0u)
        return FTQ_E_BAD_SHAPE;
    if (!mtl_buf_signs && off_signs != 0u)
        return FTQ_E_INVALID_ARG;
    size_t total_elems = 0u, data_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)padded_width, &total_elems) ||
        !ftq_internal::safe_mul_size(total_elems, elem_bytes, &data_bytes))
        return FTQ_E_BAD_SHAPE;
    if ((off_data & (elem_bytes - 1u)) != 0u)
        return FTQ_E_BAD_ALIGNMENT;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_data;
        id<MTLBuffer> bs = mtl_buf_signs ? (__bridge id<MTLBuffer>)mtl_buf_signs : nil;
        if (cmd.device != c->device || bd.device != c->device)
            return FTQ_E_INVALID_ARG;
        if (!check_mtl_span(bd, c->device, off_data, data_bytes, elem_bytes))
            return FTQ_E_BUFFER_TOO_SMALL;
        const size_t sign_bytes = (size_t)(padded_width / 8u);
        if (bs) {
            if (bs.device != c->device)
                return FTQ_E_INVALID_ARG;
            if (!check_mtl_span(bs, c->device, off_signs, sign_bytes, 1u))
                return FTQ_E_BUFFER_TOO_SMALL;
            if (bd == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_data, (uint64_t)data_bytes,
                                                              (uint64_t)off_signs, (uint64_t)sign_bytes))
                return FTQ_E_INVALID_ARG;
        }
        Encoder e = [cmd computeCommandEncoder];
        if (!e)
            return FTQ_E_BACKEND;
        uint32_t cfg[4] = {1u, padded_width, pre_sign ? 1u : 0u, bs ? 1u : 0u};
        [e setComputePipelineState:pipe];
        [e setBuffer:bd offset:off_data atIndex:0];
        [e setBuffer:(bs ? bs : bd) offset:(bs ? off_signs : off_data) atIndex:1];
        [e setBytes:cfg length:sizeof(cfg) atIndex:2];
        dispatch(e, padded_width / 128u, batch, 32u);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_fwht128_batch_f32(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                              void *mtl_buf_data, size_t off_data,
                                              uint32_t batch, uint32_t padded_width,
                                              void *mtl_buf_signs, size_t off_signs,
                                              int pre_sign) {
    if (!c) return FTQ_E_INVALID_ARG;
    return encode_fwht128_batch_impl(c, mtl_cmd_buf, mtl_buf_data, off_data, batch, padded_width,
                                     mtl_buf_signs, off_signs, pre_sign, sizeof(float), c->fwht);
}

ftq_status ftq_metal_encode_fwht128_batch_f16(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                              void *mtl_buf_data, size_t off_data,
                                              uint32_t batch, uint32_t padded_width,
                                              void *mtl_buf_signs, size_t off_signs,
                                              int pre_sign) {
    if (!c) return FTQ_E_INVALID_ARG;
    return encode_fwht128_batch_impl(c, mtl_cmd_buf, mtl_buf_data, off_data, batch, padded_width,
                                     mtl_buf_signs, off_signs, pre_sign, sizeof(uint16_t), c->fwht16);
}

ftq_status ftq_metal_decode_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, float *dst, uint32_t flags) {
    if (!c || !w || w->owner != c || !dst)
        return FTQ_E_INVALID_ARG;
    if ((flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_E_UNSUPPORTED;
    const bool keep_rot = (flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded   = (flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        Buffer a = matrix(c, w);
        if (!a)
            return FTQ_E_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        if (!encode_stored_matrix_decode_f32(cmd, w, a))
            return FTQ_E_BACKEND;
        if (!keep_rot) {
            if (w->inSigns && !rotate(c, cmd, a, w->inSigns, w->inSignsOffset, w->pc, w->pr, 1, w->pc, false))
                return FTQ_E_BACKEND;
            if (w->outSigns && !rotate(c, cmd, a, w->outSigns, w->outSignsOffset, w->pr, w->pc, w->pc, 1, false))
                return FTQ_E_BACKEND;
        }
        ftq_status st = finish(cmd);
        if (st != FTQ_OK)
            return st;
        auto *src = static_cast<const float *>(a.contents);
        const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
        const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
        for (uint32_t r = 0; r < out_rows; ++r)
            memcpy(dst + size_t(r) * out_cols, src + size_t(r) * w->pc, size_t(out_cols) * 4);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_dequant_i8(ftq_metal_ctx *c, const ftq_metal_tensor *w, int8_t *dst, float *scales) {
    if (!c || !w || w->owner != c || !dst || !scales)
        return FTQ_E_INVALID_ARG;
    const uint32_t out_rows = w->fmt.rows;
    const uint32_t out_cols = w->fmt.cols;
    @autoreleasepool {
        Buffer q = allocate(c, size_t(out_rows) * out_cols);
        Buffer sc = allocate(c, size_t(out_rows) * sizeof(float));
        if (!q || !sc) return FTQ_E_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        ftq_status st = ftq_metal_encode_dequant_i8(c, w, (__bridge void *)cmd,
                                                    (__bridge void *)q, 0, ptrdiff_t(out_cols),
                                                    (__bridge void *)sc, 0, FTQ_DECODE_DEFAULT);
        if (st != FTQ_OK) return st;
        st = finish(cmd);
        if (st == FTQ_OK) {
            memcpy(dst, q.contents, size_t(out_rows) * out_cols);
            memcpy(scales, sc.contents, size_t(out_rows) * sizeof(float));
        }
        return st;
    }
}

ftq_status ftq_metal_bench_gemv(ftq_metal_ctx *c, const ftq_metal_tensor *w, uint32_t iters, double *out_us,
                                double *out_payload_gbytes_per_sec) {
    if (!c || !w || w->owner != c || !iters || !out_us || !out_payload_gbytes_per_sec)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        const size_t bytes = w->packed_payload_bytes;
        const size_t coldBytes = 768ull << 20;
        const size_t count = std::max<size_t>(2, (coldBytes + bytes - 1) / bytes);
        // Pack small copies together to keep the number of Metal resources bounded.
        size_t perSlab =
            std::max<size_t>(1, std::min<size_t>(64ull << 20, c->device.maxBufferLength) / bytes);
        NSMutableArray<id<MTLBuffer>> *slabs = [NSMutableArray new];
        for (size_t i = 0; i < count; i += perSlab) {
            size_t n = std::min(perSlab, count - i);
            Buffer slab = allocate(c, n * bytes);
            if (!slab)
                return FTQ_E_OUT_OF_MEMORY;
            char *p = static_cast<char *>(slab.contents);
            memcpy(p, static_cast<const char *>(w->payload.contents) + w->payload_offset_bytes, bytes);
            for (size_t filled = 1; filled < n; filled *= 2)
                memcpy(p + filled * bytes, p, std::min(filled, n - filled) * bytes);
            [slabs addObject:slab];
        }
        // Measure the fused GEMV kernel directly in the stored (rotated) weight domain.
        const bool half = w->gemv_f16_fast != nil;
        const size_t elementBytes = half ? sizeof(uint16_t) : sizeof(float);
        Buffer x = allocate(c, w->pc * elementBytes), y = allocate(c, w->pr * elementBytes);
        if (!x || !y) return FTQ_E_OUT_OF_MEMORY;
        if (half) std::fill_n(static_cast<uint16_t *>(x.contents), w->fmt.cols, uint16_t(0x3c00));
        else std::fill_n(static_cast<float *>(x.contents), w->fmt.cols, 1.f);
        double best = std::numeric_limits<double>::infinity();
        uint32_t tiles = w->pc / 16;
        uint32_t batches = std::max(4u, std::min(iters, 16u));
        // Four cold sweeps give a sustained layer workload in a single command
        // buffer. Cap its encoding size for tiny tensors and continue from the
        // next slot across batches. Reuse always follows a full pool traversal.
        const size_t batchCopies = 4 * std::min<size_t>(count, 1024);
        size_t slot = 0;
        for (uint32_t batch = 0; batch < batches + 2; ++batch) {
            @autoreleasepool {
                Command cmd = [c->queue commandBuffer];
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:(half ? w->gemv_f16_fast : w->gemv_f32_default)];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:x offset:0 atIndex:4];
                [e setBuffer:y offset:0 atIndex:5];
                if (!half) {
                    [e setBytes:&tiles length:sizeof(tiles) atIndex:6];
                    [e setBuffer:w->lut32 offset:0 atIndex:7];
                }
                for (size_t i = 0; i < batchCopies; ++i) {
                    [e setBuffer:slabs[slot / perSlab] offset:(slot % perSlab)*bytes atIndex:0];
                    if (++slot == count) slot = 0;
                    [e dispatchThreadgroups:MTLSizeMake(w->pr / 16, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                }
                [e endEncoding];
                ftq_status st = finish(cmd);
                if (st != FTQ_OK) return st;
                if (batch >= 2) {
                    double us = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / batchCopies;
                    if (!(us > 0) || !std::isfinite(us)) return FTQ_E_BACKEND;
                    best = std::min(best, us);
                }
            }
        }
        *out_us = best;
        *out_payload_gbytes_per_sec = double(bytes) / (best * 1000.0);
        return FTQ_OK;
    }
}
