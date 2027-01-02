// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ Apple Metal backend: fused post-GEMM epilogue (bias / residual add and dual / packed GLU).
// Contract mirrors ftq_gemm_f32_with_epilogue (CPU reference) and the CUDA *_with_epilogue entry points. Fused kernels read
// x once for both GLU branches and write only out_rows to y (no intermediate gate/up DRAM buffers);
// rotated-output weights, x/y aliasing and incompatible gate tables use a validated general path
// (nested public GEMM calls into scratch followed by one epilogue kernel).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "ftq/ftq_metal.h"
#include "ftq_internal.hpp"
#include "ftq_metal_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

/* M=1 GEMV entry points are instantiated per split-K SG count: index 0 / 1 / 2 = 4 / 8 / 16 SGs. */
struct FTQEpPipes {
    id<MTLComputePipelineState> denseM1[3], denseM1Glu[3], denseM8, gemmMma, gemmTensor, gemmFp4Tensor, gemmW8A8Tensor,
        moeGemv[3], moeGemvGlu[3], moeGemvDev[3], moeGemvGluDev[3], moeReduce[2], moeReduceDev[2],
        moeGroupedMma, moeGroupedTensor, moeGroupedFp4Tensor, moeGroupedW8A8Tensor;
};

__attribute__((visibility("hidden")))
@interface FTQEpilogueState : NSObject {
@public
    std::mutex mu;
    std::once_flag denseFallbackOnce, moeOnce;
    bool tried;
    bool ok;
    bool mmaTgMemOk;
    bool isApple10;
    bool forceSimdgroupMma;
    id<MTLLibrary> lib;
    id<MTLLibrary> libFast;
    id<MTLLibrary> libTensor;
    id<MTLLibrary> libTensorFp4;
    id archive;
    id archiveFast;
    id archiveTensor;
    id archiveTensorFp4;
    id<MTLComputePipelineState> applyDense, applyMoe, applyFwhtDense, applyFwhtMoeSorted, applyFwhtMoePairs,
        moeIntersectDualSlots, moeIntersectDualValid, moeWeightedSumSlots;
    std::unordered_map<uint64_t, FTQEpPipes> pipeMap; /* rate key -> specialised fused pipelines */
}
@end
@implementation FTQEpilogueState
- (void)dealloc {
    ftq_metal_bridge::archive_flush(archive);
    ftq_metal_bridge::archive_flush(archiveFast);
    ftq_metal_bridge::archive_flush(archiveTensor);
    ftq_metal_bridge::archive_flush(archiveTensorFp4);
}
@end

namespace {

namespace br = ftq_metal_bridge;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;

/* ---------- Host mirrors of the MSL argument structs ---------- */

struct EpDenseArgs {
    uint32_t mode;       /* 0 = single weight (+bias), 1 = GLU (A = up, B = gate) */
    uint32_t glu_op;
    float glu_alpha;     /* resolved defaults */
    float glu_limit;
    uint32_t bias_kind;
    uint32_t gbias_kind;
    uint32_t out_rows;
    uint32_t batch;
    uint32_t xa_limit;
    uint32_t xb_limit;
    uint32_t x_shared;
    uint32_t b_lut_same;
    uint32_t a_k_tiles;
    uint32_t a_lshift;
    uint32_t a_lmask;
    uint32_t a_tr_off;
    uint32_t b_k_tiles;
    uint32_t b_lshift;
    uint32_t b_lmask;
    uint32_t b_tr_off;
    uint32_t pc;
    uint32_t pad0, pad1, pad2;
    uint64_t ld_xa;
    uint64_t ld_xb;
    uint64_t ld_y;
    uint64_t bias_row_s;  /* elements */
    uint64_t gbias_row_s; /* elements */
    uint64_t pad3;
};
static_assert(sizeof(EpDenseArgs) == 144, "EpDenseArgs layout");

struct EpMoeArgs {
    uint32_t mode;
    uint32_t glu_op;
    float glu_alpha;
    float glu_limit;
    uint32_t bias_kind;
    uint32_t gbias_kind;
    uint32_t out_rows;
    uint32_t a_tr_off;
    uint32_t b_tr_off;
    uint32_t b_lut_same;
    uint32_t pad0, pad1;
    uint64_t bias_row_s; /* elements */
    uint64_t bias_tok_s;
    uint64_t gbias_row_s;
    uint64_t gbias_tok_s;
};
static_assert(sizeof(EpMoeArgs) == 80, "EpMoeArgs layout");

struct EpMoeReduceArgs {
    uint32_t out_rows;
    uint32_t has_residual;
    uint64_t probs_slot_s; /* bytes */
    uint64_t probs_tok_s;  /* bytes */
    uint64_t res_row_s;    /* elements */
    uint64_t y_row_s;      /* elements */
};
static_assert(sizeof(EpMoeReduceArgs) == 40u, "EpMoeReduceArgs layout");

struct EpApplyArgs {
    uint32_t glu_op;
    float glu_alpha;
    float glu_limit;
    uint32_t bias_kind;
    uint32_t gbias_kind;
    uint32_t out_rows;
    uint32_t n_rows;      /* dense batch or MoE n_pairs */
    uint32_t u_off;
    uint32_t g_off;
    uint32_t has_g;
    uint32_t skip_missing;
    uint32_t u_from_y;    /* MoE: up/residual source is y itself (addressed by token/slot strides) */
    uint64_t ld_u;
    uint64_t ld_g;
    uint64_t ld_y;        /* dense only (elements) */
    uint64_t bias_row_s;
    uint64_t bias_tok_s;
    uint64_t gbias_row_s;
    uint64_t gbias_tok_s;
    uint64_t pad0;
};
static_assert(sizeof(EpApplyArgs) == 112, "EpApplyArgs layout");

struct EpFwhtApplyArgs {
    uint32_t glu_op;
    float glu_alpha;
    float glu_limit;
    uint32_t bias_kind;
    uint32_t gbias_kind;
    uint32_t out_rows;
    uint32_t n_rows;
    uint32_t u_off;
    uint32_t g_off;
    uint32_t has_g;
    uint32_t rot_u;
    uint32_t rot_g;
    uint32_t dual;
    uint32_t skip_missing;
    uint32_t pad0, pad1;
    uint64_t ld_u;
    uint64_t ld_g;
    uint64_t ld_y;
    uint64_t bias_row_s;
    uint64_t bias_tok_s;
    uint64_t gbias_row_s;
    uint64_t gbias_tok_s;
    uint64_t pad2;
};
static_assert(sizeof(EpFwhtApplyArgs) == 128, "EpFwhtApplyArgs layout");

struct MoeSlotMirror {
    uint64_t payload_off_words;
    uint64_t scales_off_elems;
    uint64_t row_rates_off_elems;
    uint64_t lut_off_elems;
    uint64_t lut_half2_off_elems;
    uint64_t lut_i8_off_elems;
    uint64_t signs_in_off_bytes;
    uint64_t signs_out_off_bytes;
    uint32_t pr, pc, flags, lut_shift, lut_mask;
    uint16_t nc, fine_bits;
    uint8_t is_var, valid;
    uint16_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(MoeSlotMirror) == 96, "MoeSlotMirror must match MetalMoeSlot");

/* Third mirror of 80-byte MetalMoePtSlot (v3 Section 4.3.A). */
struct MoePtSlotMirror {
    uint64_t payload_off_bytes;
    uint64_t scales_off_bytes;
    uint64_t sidecar_off_bytes;
    uint64_t sidecar_row_scales_off_elems;
    float    global_scale;
    uint32_t rows;
    uint32_t cols;
    uint32_t scale_rows;
    uint32_t scale_cols;
    uint32_t pt_kind;
    uint32_t scale_kind;
    uint32_t block_rows;
    uint32_t block_cols;
    uint32_t valid;
    uint32_t w8a8_eligible;
    uint32_t pad0;
};
static_assert(sizeof(MoePtSlotMirror) == 80, "MoePtSlotMirror must match MetalMoePtSlot");
static_assert(alignof(MoePtSlotMirror) == 8, "MoePtSlotMirror align must be 8");
static_assert(offsetof(MoePtSlotMirror, payload_off_bytes) == 0, "payload_off_bytes");
static_assert(offsetof(MoePtSlotMirror, scales_off_bytes) == 8, "scales_off_bytes");
static_assert(offsetof(MoePtSlotMirror, sidecar_off_bytes) == 16, "sidecar_off_bytes");
static_assert(offsetof(MoePtSlotMirror, sidecar_row_scales_off_elems) == 24, "sidecar_row_scales_off_elems");
static_assert(offsetof(MoePtSlotMirror, global_scale) == 32, "global_scale");
static_assert(offsetof(MoePtSlotMirror, valid) == 68, "valid");
static_assert(offsetof(MoePtSlotMirror, w8a8_eligible) == 72, "w8a8_eligible");
static_assert(offsetof(MoePtSlotMirror, pad0) == 76, "pad0");

/* Mirrors MetalMoeArgs in ftq_metal_internal.hpp / kShaderCommon (consumed by the shared routing kernels). */
struct MoeArgsMirror {
    uint32_t n_pairs;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_slots;
    uint32_t n_logical_experts;
    uint32_t valid_rows;
    uint32_t valid_cols;
    uint32_t flags;
    uint64_t ids_slot_s;
    uint64_t ids_tok_s;
    uint64_t x_slot_s;
    uint64_t x_tok_s;
    uint64_t y_slot_s;
    uint64_t y_tok_s;
    uint32_t x_is_rot_buf;
    uint32_t y_is_rot_buf;
    uint32_t pc_max;
    uint32_t pr_max;
    uint32_t max_m_tiles;
    uint32_t tile_m;
};
static_assert(sizeof(MoeArgsMirror) == 104, "MoeArgsMirror must match MetalMoeArgs");

struct MoeTileMirror {
    uint32_t slot, pos_start, m_len, pad;
};
static_assert(sizeof(MoeTileMirror) == 16, "MoeTileMirror must match MetalMoeTile");

/* ---------- MSL sources (appended after the core shader_common prelude) ---------- */

constexpr char ep_shader_common[] = R"FTQ(
struct EpDenseArgs {
    uint  mode;
    uint  glu_op;
    float glu_alpha;
    float glu_limit;
    uint  bias_kind;
    uint  gbias_kind;
    uint  out_rows;
    uint  batch;
    uint  xa_limit;
    uint  xb_limit;
    uint  x_shared;
    uint  b_lut_same;
    uint  a_k_tiles;
    uint  a_lshift;
    uint  a_lmask;
    uint  a_tr_off;
    uint  b_k_tiles;
    uint  b_lshift;
    uint  b_lmask;
    uint  b_tr_off;
    uint  pc;
    uint  pad0, pad1, pad2;
    ulong ld_xa;
    ulong ld_xb;
    ulong ld_y;
    ulong bias_row_s;
    ulong gbias_row_s;
    ulong pad3;
};

struct EpMoeArgs {
    uint  mode;
    uint  glu_op;
    float glu_alpha;
    float glu_limit;
    uint  bias_kind;
    uint  gbias_kind;
    uint  out_rows;
    uint  a_tr_off;
    uint  b_tr_off;
    uint  b_lut_same;
    uint  pad0, pad1;
    ulong bias_row_s;
    ulong bias_tok_s;
    ulong gbias_row_s;
    ulong gbias_tok_s;
};

struct EpMoeReduceArgs {
    uint  out_rows;
    uint  has_residual;
    ulong probs_slot_s;
    ulong probs_tok_s;
    ulong res_row_s;
    ulong y_row_s;
};

struct EpApplyArgs {
    uint  glu_op;
    float glu_alpha;
    float glu_limit;
    uint  bias_kind;
    uint  gbias_kind;
    uint  out_rows;
    uint  n_rows;
    uint  u_off;
    uint  g_off;
    uint  has_g;
    uint  skip_missing;
    uint  u_from_y;
    ulong ld_u;
    ulong ld_g;
    ulong ld_y;
    ulong bias_row_s;
    ulong bias_tok_s;
    ulong gbias_row_s;
    ulong gbias_tok_s;
    ulong pad0;
};

struct EpFwhtApplyArgs {
    uint  glu_op;
    float glu_alpha;
    float glu_limit;
    uint  bias_kind;
    uint  gbias_kind;
    uint  out_rows;
    uint  n_rows;
    uint  u_off;
    uint  g_off;
    uint  has_g;
    uint  rot_u;
    uint  rot_g;
    uint  dual;
    uint  skip_missing;
    uint  pad0, pad1;
    ulong ld_u;
    ulong ld_g;
    ulong ld_y;
    ulong bias_row_s;
    ulong bias_tok_s;
    ulong gbias_row_s;
    ulong gbias_tok_s;
    ulong pad2;
};

// Rate / LUT parameters: function constants when the pipeline is specialised for one shared
// (nc, fine_bits, LUT entries) key; runtime values from tile rows / slots / args otherwise.
// Arguments must remain side-effect-free loads so pipeline specialisation folds away unused paths.
inline uint ep_nc(uint rt) { return variable_rate ? rt : uint(static_nc); }
inline uint ep_fb(uint rt) { return variable_rate ? rt : uint(static_fine_bits); }
inline uint ep_lshift(uint rt) { return variable_rate ? rt : lut_shift; }
inline uint ep_lmask(uint rt) { return variable_rate ? rt : lut_mask; }

// Abramowitz & Stegun 7.1.26 (|err| <= 1.5e-7); MSL has no erf builtin.
inline float ep_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / fma(0.3275911f, ax, 1.0f);
    float poly = t * fma(t, fma(t, fma(t, fma(t, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f),
                         0.254829592f);
    float r = 1.0f - poly * precise::exp(-ax * ax);
    return copysign(r, x);
}

inline float ep_glu(uint op, float g, float u, float alpha, float limit) {
    switch (op) {
        case 1u:
            return (g / (1.0f + precise::exp(-g))) * u;
        case 2u:
            return 0.5f * g * (1.0f + precise::tanh(0.79788456080286535588f * g * (1.0f + 0.044715f * g * g))) * u;
        case 3u:
            return 0.5f * g * (1.0f + ep_erf(g * 0.70710678118654752440f)) * u;
        case 4u:
            g = fmin(g, limit);
            u = fmax(fmin(u, limit), -limit);
            return (g / (1.0f + precise::exp(-g * alpha))) * (1.0f + u);
        case 5u:
            g = fmin(g, limit);
            u = fmax(fmin(u, limit), -limit);
            return (g / (1.0f + precise::exp(-g))) * u;
        case 6u: {
            float act = (alpha * precise::tanh(g * (1.0f / alpha))) * (1.0f / (1.0f + precise::exp(-g)));
            float lin = (limit > 0.0f) ? (limit * precise::tanh(u * (1.0f / limit))) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

inline float ep_bias_dense(device const float *b, uint kind, ulong row_s, uint m, uint r) {
    if (kind == 0u) return 0.0f;
    if (kind == 1u) return b[r];
    return b[ulong(m) * row_s + r];
}

inline float ep_dense_single_out(float a_val, float b_val, uint mode, uint glu_op, float alpha, float limit) {
    return (mode == 2u) ? ep_glu(glu_op, a_val, b_val, alpha, limit) : (a_val + b_val);
}

inline float ep_bias_moe(device const float *b, uint kind, ulong row_s, ulong tok_s,
                         uint t, uint s, int raw_id, uint r) {
    if (kind == 0u) return 0.0f;
    if (kind == 1u) return b[r];
    if (kind == 3u) return b[ulong(uint(raw_id)) * row_s + r];
    return b[ulong(t) * tok_s + ulong(s) * row_s + r];
}

inline int ep_load_raw_id(device const int *ids, constant MetalMoeArgs &ma, uint t, uint s) {
    return *(device const int *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
}

inline int ep_resolve_slot(int raw_id, device const int *e2s, constant MetalMoeArgs &ma,
                           device const MetalMoeSlot *slots_a, device const MetalMoeSlot *slots_b, bool dual) {
    int slot = raw_id;
    if (ma.n_logical_experts > 0u) {
        if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) return -1;
        slot = e2s[raw_id];
    }
    if (slot < 0 || uint(slot) >= ma.n_slots) return -1;
    if (slots_a[slot].valid == 0u) return -1;
    if (dual && slots_b[slot].valid == 0u) return -1;
    return slot;
}

inline device float *ep_moe_y_row(device float *y, constant MetalMoeArgs &ma, uint t, uint s) {
    return (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
}
)FTQ";

constexpr char ep_shader_main[] = R"FTQ(
#include <metal_simdgroup_matrix>

// Decode the 16 weights of tile row r (columns 0..15 as 8 float pairs) with runtime rate parameters.
template <typename LutPtr>
inline void ep_decode_row16(device const uint *tile, LutPtr lut2, uint r, uint half_base,
                            uint prev_lane, uint nc, uint fb, float delta, thread const RingRowPlan &rp,
                            uint lshift, uint lmask, thread float2 *w, int weight_shift = 0) {
    uint st[8];
    load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    if (fb) {
        device const uint *plane = tile + (nc >> 1);
        if (fb & 4u) {
            f4_lo = plane[r];
            f4_hi = plane[16u + r];
            plane += 32;
        }
        if (fb & 2u) {
            f2_w = plane[r];
            plane += 16;
        }
        if (fb & 1u) {
            f1_m = ((device const ushort *)plane)[r];
        }
    }
    float bias = fb ? float((1u << fb) - 1u) * 0.5f : 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        float2 v = float2(as_type<half2>(lut2[(h >> lshift) & lmask] ^ (h & 0x80008000u)));
        if (weight_shift != 0)
            v = float2(ldexp_pow2_f32(v.x, weight_shift), ldexp_pow2_f32(v.y, weight_shift));
        if (fb) {
            uint2 u(0u);
            if (fb & 4u) {
                uint w4 = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w4, w4 >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w2 = f2_w >> (4u * p);
                u |= (uint2(w2, w2 >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w1 = f1_m >> (2u * p);
                u |= (uint2(w1, w1 >> 1u) & 1u) << (fb & 6u);
            }
            v = fma(float2(u) - bias, delta, v);
        }
        w[p] = v;
    }
}

// Compile-time fine_bits (FBC) of the M=1 decode loops. kEpFbAny reads the specialised / per-row value at runtime
// and handles every rate. Static 3-bit keys (and 6-bit dense keys) get their own loop instantiations: the shared
// loop's codegen depends on every rate's path even after function-constant specialisation, and these measured
// 7-25% faster as compile-time copies on M5 Ultra (other rates showed no gain). At kEpFbFactored bits the fine
// plane accumulates sum(u * x) apart from the coarse dot; delta * (. - bias * sum(x)) is applied once after the
// K loop. MoE decode keeps 6-bit keys on the shared loop: there the copy ran 15% faster with warm caches but
// 2-12% slower with experts streaming from DRAM, which is the real decode case.
constant constexpr uint kEpFbAny = 0xFFu;
constant constexpr uint kEpFbFactored1 = 1u;
constant constexpr uint kEpFbFactored = 6u;
// Static keys read the half2 LUT from constant address space (CLUT) with register-ALU fine unpack:
// - Dense M=1: all NSG for nc < 32, fb <= 1, or fb == 4; s4 only for fb == 2..3 (s8/s16 keep TG LUT to avoid
//   constant-cache saturation under concurrent dispatch); fb >= 5 keeps TG LUT.
// - MoE M=1: all NSG for nc < 32 or fb <= 4; fb >= 5 keeps TG LUT + kEpFbAny.
constant bool ep_e2m1_clut_fc [[function_constant(7)]];
constant bool ep_e2m1_clut = is_function_constant_defined(ep_e2m1_clut_fc) ? ep_e2m1_clut_fc : false;
constant bool ep_allow_clut_fc [[function_constant(8)]];
constant bool ep_allow_clut = is_function_constant_defined(ep_allow_clut_fc) ? ep_allow_clut_fc : true;

inline bool ep_dense_clut_key(uint nsg) {
    if (!ep_allow_clut) return false;
    if (lut_is_e2m1 && !ep_e2m1_clut) return false;
    return !variable_rate &&
           (static_nc < 32u || static_fine_bits <= 1u || static_fine_bits == 4u ||
            ((nsg <= 4u || lut_is_e2m1) && static_fine_bits <= 3u));
}
inline bool ep_moe_clut_key() {
    if (lut_is_e2m1 && !ep_e2m1_clut) return false;
    return !variable_rate && (static_nc < 32u || static_fine_bits <= 4u);
}

// MoE weighted-reduce runs at NSG=8/16 (256-512 thr/TG); use CLUT for nc < 32, fb <= 1, or fb == 4, and
// shared TG LUT (single_unique_lut copied once per TG across all experts) otherwise.
inline bool ep_moe_reduce_clut_key() {
    if (lut_is_e2m1) return ep_e2m1_clut;
    return !variable_rate && (static_nc < 32u || static_fine_bits <= 1u || static_fine_bits == 4u);
}

constant constexpr half2 kEpF2Lut[16] = {
    half2(-1.5h, -1.5h), half2(-0.5h, -1.5h), half2( 0.5h, -1.5h), half2( 1.5h, -1.5h),
    half2(-1.5h, -0.5h), half2(-0.5h, -0.5h), half2( 0.5h, -0.5h), half2( 1.5h, -0.5h),
    half2(-1.5h,  0.5h), half2(-0.5h,  0.5h), half2( 0.5h,  0.5h), half2( 1.5h,  0.5h),
    half2(-1.5h,  1.5h), half2(-0.5h,  1.5h), half2( 0.5h,  1.5h), half2( 1.5h,  1.5h),
};

inline float2 ep_signed_bit_pair(uint m, float2 xp) {
    return select(-xp, xp, bool2((m & 1u) != 0u, (m & 2u) != 0u));
}

inline float2 ep_fine2_centered_f2(uint w2) {
    uint h2 = 0x64006400u | (w2 & 3u) | ((w2 & 12u) << 14u);
    return float2(as_type<half2>(h2)) - 1025.5f;
}

inline float2 ep_fine4_centered_f2(uint b) {
    uint h4 = 0x64006400u | (b & 15u) | ((b & 240u) << 12u);
    return float2(as_type<half2>(h4)) - 1031.5f;
}

struct EpRawTileWords {
    uint w0, w1, w2;
    uint f2_w, f1_m;
};

inline void ep_load_tile_raw(device const uint *tile, uint r, uint nc, uint fb,
                             thread const RingRowPlan &rp, thread EpRawTileWords &raw) {
    if (nc == 32u) {
        raw.w0 = tile[r];
    } else if (nc <= 48u) {
        raw.w0 = tile[rp.w0_idx];
        raw.w1 = tile[rp.w1_idx];
        raw.w2 = tile[rp.w2_idx];
    }
    if (fb && !(fb & 4u)) {
        device const uint *plane = tile + (nc >> 1);
        if (fb & 2u) {
            raw.f2_w = plane[r];
            plane += 16;
        }
        if (fb & 1u) {
            raw.f1_m = ((device const ushort *)plane)[r];
        }
    }
}

inline void ep_states_from_raw(device const uint *tile, thread const EpRawTileWords &raw, uint r,
                               uint half_base, uint prev_lane, uint nc,
                               thread const RingRowPlan &rp, thread uint st[8]) {
    if (nc == 32u) {
        uint prev = simd_shuffle(raw.w0, prev_lane);
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) st[p] = state32(raw.w0, prev, p);
    } else if (nc <= 48u) {
        ring_window_states(raw.w0, raw.w1, raw.w2, rp.shift, nc, st);
    } else {
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) st[p] = ring_state(tile, r, p, nc);
    }
}

// Decode tile row r from preloaded EpRawTileWords and accumulate its 16 weights against xv pair by pair into hc
// across tiles; factored 1-bit plane accumulates +/-1 sums into hf with fine_delta folded after K-loop.
template <uint FBC, bool HasF2Tg, typename LutPtr>
inline void ep_eval_tile_raw(device const uint *tile, thread const EpRawTileWords &raw, LutPtr lut2,
                             threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                             uint r, uint half_base,
                             uint prev_lane, uint nc, uint fb_rt, float delta, thread const RingRowPlan &rp, uint lshift,
                             uint lmask, thread const float4 *xv, thread float2 &hc, thread float2 &hf) {
    const uint fb = (FBC == kEpFbAny) ? fb_rt
                  : ((FBC == kEpFbFactored1) ? 1u : (variable_rate ? fb_rt : uint(static_fine_bits)));
    uint f4_lo = 0u, f4_hi = 0u, f2_w = raw.f2_w, f1_m = raw.f1_m;
    if (fb & 4u) {
        device const uint *plane = tile + (nc >> 1);
        f4_lo = plane[r];
        f4_hi = plane[16u + r];
        plane += 32;
        if (fb & 2u) {
            f2_w = plane[r];
            plane += 16;
        }
        if (fb & 1u) {
            f1_m = ((device const ushort *)plane)[r];
        }
    }
    RingStateWin swin = prepare_tile_states(raw.w0, raw.w1, raw.w2, half_base, prev_lane, nc, rp);
    const bool factored = (FBC == kEpFbFactored1);
    float bias = fb ? float((1u << fb) - 1u) * 0.5f : 0.0f;
    const float lo_off = -bias * delta;
    const float hi_off = (float(1u << ((fb - 1u) & 31u)) - bias) * delta;
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = eval_state_p(tile, swin, r, nc, p) * 0x61C88647u;
        float2 v = float2(as_type<half2>(lut2[(h >> lshift) & lmask] ^ (h & 0x80008000u)));
        float2 xp = (p & 1u) ? xv[p >> 1].zw : xv[p >> 1].xy;
        if (FBC == kEpFbFactored1) {
            hf += select(-xp, xp, bool2((f1_m & (1u << (2u * p))) != 0u, (f1_m & (2u << (2u * p))) != 0u));
        } else if (FBC == kEpFbFactored) {
            float2 vf;
            if (fb & 4u) {
                uint b = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                vf = ep_fine4_centered_f2(b);
                if (fb == 5u) vf += select(float2(-8.0f), float2(8.0f),
                                           bool2(((f1_m >> (2u * p)) & 1u) != 0u, ((f1_m >> (2u * p)) & 2u) != 0u));
                if (fb == 6u) {
                    float2 v2 = HasF2Tg ? float2(f2_tg[(f2_w >> (4u * p)) & 15u])
                                        : ep_fine2_centered_f2(f2_w >> (4u * p));
                    vf = fma(16.0f, v2, vf);
                }
            } else if (fb == 3u) {
                if (HasF2Tg) {
                    uint idx3 = ((f2_w >> (4u * p)) & 15u) | (((f1_m >> (2u * p)) & 3u) << 4u);
                    vf = float2(f3_tg[idx3]);
                } else {
                    vf = ep_fine2_centered_f2(f2_w >> (4u * p)) +
                         select(float2(-2.0f), float2(2.0f),
                                bool2(((f1_m >> (2u * p)) & 1u) != 0u, ((f1_m >> (2u * p)) & 2u) != 0u));
                }
            } else {
                vf = HasF2Tg ? float2(f2_tg[(f2_w >> (4u * p)) & 15u])
                             : ep_fine2_centered_f2(f2_w >> (4u * p));
            }
            v = fma(delta, vf, v);
        } else if (fb && !factored) {
            uint2 u(0u);
            if (fb & 4u) {
                uint w4 = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w4, w4 >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w2 = f2_w >> (4u * p);
                u |= (uint2(w2, w2 >> 2u) & 3u) << (fb & 4u);
            }
            if (variable_rate) {
                if (fb & 1u) {
                    uint w1 = f1_m >> (2u * p);
                    u |= (uint2(w1, w1 >> 1u) & 1u) << (fb & 6u);
                }
                v = fma(float2(u) - bias, delta, v);
            } else {
                float2 off(lo_off);
                if (fb & 1u) {
                    bool2 bit = bool2((f1_m & (1u << (2u * p))) != 0u, (f1_m & (2u << (2u * p))) != 0u);
                    off = select(float2(lo_off), float2(hi_off), bit);
                }
                v = (fb == 1u) ? v + off : fma(float2(u), delta, v + off);
            }
        }
        hc = fma(v, xp, hc);
    }
}

template <uint FBC, bool HasF2Tg, typename LutPtr>
inline void ep_fma_row16(device const uint *tile, LutPtr lut2,
                         threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                         uint r, uint half_base,
                         uint prev_lane, uint nc, uint fb_rt, float delta, thread const RingRowPlan &rp, uint lshift,
                         uint lmask, thread const float4 *xv, thread float2 &hc, thread float2 &hf) {
    const uint fb = (FBC == kEpFbAny) ? fb_rt
                  : ((FBC == kEpFbFactored1) ? 1u : (variable_rate ? fb_rt : uint(static_fine_bits)));
    EpRawTileWords raw{};
    ep_load_tile_raw(tile, r, nc, fb, rp, raw);
    ep_eval_tile_raw<FBC, HasF2Tg>(tile, raw, lut2, f2_tg, f3_tg, r, half_base, prev_lane, nc, fb_rt, delta, rp,
                                   lshift, lmask, xv, hc, hf);
}

// Per-lane factored fine term: fb==1 stores +/-1 sums (scaled by 0.5*delta); fb>=2 already stores centered fine dots.
inline float ep_factored_fine(float2 hf, uint fb, float delta) {
    return ((fb == 1u) ? 0.5f : 1.0f) * delta * (hf.x + hf.y);
}

inline void ep_load_x16(device const float *xrow, uint c0, uint limit, thread float4 *xv) {
    if (c0 + 16u <= limit && (ulong(xrow + c0) & 15ull) == 0ull) {
        device const float4 *p4 = (device const float4 *)(xrow + c0);
        xv[0] = p4[0];
        xv[1] = p4[1];
        xv[2] = p4[2];
        xv[3] = p4[3];
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                uint c = c0 + 4u * j + e;
                xv[j][e] = (c < limit) ? xrow[c] : 0.0f;
            }
        }
    }
}

inline float ep_dot16(thread const float2 *w, thread const float4 *xv) {
    float2 hc(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        hc = fma(w[2u * j], xv[j].xy, hc);
        hc = fma(w[2u * j + 1u], xv[j].zw, hc);
    }
    return hc.x + hc.y;
}

// M=1 dense K loop: per-lane dots of the up (A) and gate (B, GLU only) tile rows of one TG row; tiles k0,
// k0 + k_step, ... Dual-branch GLU overlaps A and B DRAM loads; single-branch overlaps cur/nxt tiles (UF=2).
template <uint FBC, bool HasF2Tg, bool GLU, bool SubnormCoarse = false, typename LutPtr>
inline void ep_dense_m1_dot(LutPtr l2a, LutPtr l2b, threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                            device const uint *ta, device const uint *tb,
                            thread const TileRowRate &ra, thread const TileRowRate &rb, uint nca, uint ncb,
                            uint fba, uint fbb, thread const RingRowPlan &rpa, thread const RingRowPlan &rpb,
                            device const float *xra, device const float *xrb, constant EpDenseArgs &ea,
                            uint r, uint half_base, uint prev_lane, uint k0, uint k_step,
                            thread float &acc_a, thread float &acc_b) {
    const uint swa = nca / 2u + 8u * fba, swb = ncb / 2u + 8u * fbb;
    const bool fac_any = (FBC == kEpFbFactored1);
    float2 ha(0.0f), hb(0.0f), fa(0.0f), fbs(0.0f);
    if (GLU) {
        if (k0 < ea.a_k_tiles) {
            uint k = k0;
            device const uint *tak = ta + ulong(k) * swa;
            device const uint *tbk = tb + ulong(k) * swb;
            EpRawTileWords rawa{}, rawb{};
            ep_load_tile_raw(tak, r, nca, fba, rpa, rawa);
            ep_load_tile_raw(tbk, r, ncb, fbb, rpb, rawb);
            for (; k < ea.a_k_tiles; ) {
                uint kn = k + k_step;
                device const uint *tak_n = ta + ulong(kn) * swa;
                device const uint *tbk_n = tb + ulong(kn) * swb;
                uint c0 = k * 16u;
                float4 xv[4];
                ep_load_x16(xra, c0, ea.xa_limit, xv);
                ep_eval_tile_raw<FBC, HasF2Tg>(tak, rawa, l2a, f2_tg, f3_tg, r, half_base, prev_lane, nca, fba,
                                               ra.fine_delta, rpa, ep_lshift(ea.a_lshift), ep_lmask(ea.a_lmask), xv,
                                               ha, fa);
                if (kn < ea.a_k_tiles) ep_load_tile_raw(tak_n, r, nca, fba, rpa, rawa);
                if (ea.x_shared == 0u) ep_load_x16(xrb, c0, ea.xb_limit, xv);
                ep_eval_tile_raw<FBC, HasF2Tg>(tbk, rawb, l2b, f2_tg, f3_tg, r, half_base, prev_lane, ncb, fbb,
                                               rb.fine_delta, rpb, ep_lshift(ea.b_lshift), ep_lmask(ea.b_lmask),
                                               xv, hb, fbs);
                if (kn < ea.a_k_tiles) ep_load_tile_raw(tbk_n, r, ncb, fbb, rpb, rawb);
                tak = tak_n;
                tbk = tbk_n;
                k = kn;
            }
        }
    } else if (k0 < ea.a_k_tiles) {
        uint k = k0;
        device const uint *tile_cur = ta + ulong(k) * swa;
        EpRawTileWords cur{};
        ep_load_tile_raw(tile_cur, r, nca, fba, rpa, cur);
        for (; k < ea.a_k_tiles; ) {
            uint kn = k + k_step;
            device const uint *tile_nxt = ta + ulong(kn) * swa;
            EpRawTileWords nxt{};
            if (kn < ea.a_k_tiles) ep_load_tile_raw(tile_nxt, r, nca, fba, rpa, nxt);
            float4 xv[4];
            ep_load_x16(xra, k * 16u, ea.xa_limit, xv);
            ep_eval_tile_raw<FBC, HasF2Tg>(tile_cur, cur, l2a, f2_tg, f3_tg, r, half_base, prev_lane, nca, fba,
                                           ra.fine_delta, rpa, ep_lshift(ea.a_lshift), ep_lmask(ea.a_lmask), xv, ha,
                                           fa);
            tile_cur = tile_nxt;
            cur = nxt;
            k = kn;
        }
    }
    acc_a = (ha.x + ha.y) * (SubnormCoarse ? 4096.0f : 1.0f);
    acc_b = (hb.x + hb.y) * (SubnormCoarse ? 4096.0f : 1.0f);
    if (fac_any) {
        acc_a += ep_factored_fine(fa, fba, ra.fine_delta);
        if (GLU) acc_b += ep_factored_fine(fbs, fbb, rb.fine_delta);
    }
}

// Fused F32 dense GEMV/GEMM + epilogue: 16 output rows x MB batch rows per TG, NSG SGs split K (tile pairs).
// GLU mode decodes the up (A) and gate (B) tile rows for the same output rows and reads x once.
template <uint MB, uint NSG, uint FBC, bool CLUT, bool GLU>
inline void ep_dense_f32_impl(device const uint *pay_a, device const TileRowRate *rr_a,
                              constant uint4 *lut_a, device const float *sc_a,
                              device const uint *pay_b, device const TileRowRate *rr_b,
                              constant uint4 *lut_b, device const float *sc_b,
                              device const float *xa, device const float *xb,
                              device const float *bias, device const float *gbias,
                              device float *y, constant EpDenseArgs &ea,
                              threadgroup uint4 *tgm, threadgroup half2 *f2_tg, threadgroup half2 *f3_tg,
                              uint2 group, uint sg, uint lane) {
    const bool glu = (MB == 1u) ? GLU : (ea.mode == 1u);
    const bool own_b = glu && (ea.b_lut_same == 0u);
    const uint nthr = 32u * NSG;
    uint tid = 32u * sg + lane;
    threadgroup uint4 *tab_a = tgm;
    threadgroup uint4 *tab_b = tgm + 256u;
    threadgroup float *part_a = CLUT ? (threadgroup float *)tgm : (threadgroup float *)(tgm + (own_b ? 512u : 256u));
    threadgroup float *part_b = part_a + NSG * MB * 16u;
    if (!CLUT) {
        for (uint i = tid; i <= ep_lmask(ea.a_lmask) / 4u; i += nthr) tab_a[i] = load_lut_h2x4_const(lut_a, i);
        if (own_b) {
            for (uint i = tid; i <= ep_lmask(ea.b_lmask) / 4u; i += nthr) tab_b[i] = load_lut_h2x4_const(lut_b, i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup const uint *l2a = (threadgroup const uint *)tab_a;
    threadgroup const uint *l2b = own_b ? (threadgroup const uint *)tab_b : l2a;

    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint m_base = group.y * MB;
    uint m_cnt = min(MB, ea.batch - m_base);
    uint tr = group.x;

    TileRowRate ra = rr_a[ea.a_tr_off + tr];
    uint nca = ep_nc(ra.nc), fba = (FBC == kEpFbFactored1) ? 1u : ep_fb(ra.fine_bits), swa = nca / 2u + 8u * fba;
    RingRowPlan rpa{};
    if (nca != 32u && nca <= 48u) rpa = make_ring_row_plan(r, nca);
    TileRowRate rb{};
    uint ncb = 0u, fbb = 0u, swb = 0u;
    RingRowPlan rpb = rpa;  // shared unless the gate rows use another coarse rate
    if (glu) {
        rb = rr_b[ea.b_tr_off + tr];
        ncb = ep_nc(rb.nc);
        fbb = (FBC == kEpFbFactored1) ? 1u : ep_fb(rb.fine_bits);
        swb = ncb / 2u + 8u * fbb;
        if (ncb != nca && ncb != 32u && ncb <= 48u) rpb = make_ring_row_plan(r, ncb);
    }
    device const uint *ta = pay_a + ra.word_offset;
    device const uint *tb = pay_b + rb.word_offset;

    float acc_a[MB], acc_b[MB];
    #pragma unroll
    for (uint m = 0u; m < MB; ++m) {
        acc_a[m] = 0.0f;
        acc_b[m] = 0.0f;
    }
    const uint k_step = 2u * NSG;
    if (MB == 1u) {
        // Decode streams straight into the dot products (no per-row weight array live across branches).
        device const float *xra = xa + ulong(m_base) * ea.ld_xa;
        device const float *xrb = xb + ulong(m_base) * ea.ld_xb;
        if (CLUT) {
            if (lut_is_e2m1) {
                constant const uchar *ua = (constant const uchar *)lut_a;
                constant const uchar *ub = own_b ? (constant const uchar *)lut_b : ua;
                if (!variable_rate && static_fine_bits <= 1u) {
                    ep_dense_m1_dot<FBC, false, GLU, true>(
                        PackedE2M1SubConstLut{ua}, PackedE2M1SubConstLut{ub}, nullptr, nullptr,
                        ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb, xra, xrb, ea, r, half_base,
                        prev_lane, 2u * sg + (lane >> 4), k_step, acc_a[0], acc_b[0]);
                } else {
                    ep_dense_m1_dot<FBC, false, GLU, false>(
                        PackedE2M1NormConstLut{ua}, PackedE2M1NormConstLut{ub}, nullptr, nullptr,
                        ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb, xra, xrb, ea, r, half_base,
                        prev_lane, 2u * sg + (lane >> 4), k_step, acc_a[0], acc_b[0]);
                }
            } else {
                constant const uint *c2a = (constant const uint *)lut_a;
                ep_dense_m1_dot<FBC, false, GLU>(c2a, own_b ? (constant const uint *)lut_b : c2a, nullptr, nullptr,
                                                 ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb, xra, xrb, ea, r, half_base,
                                                 prev_lane, 2u * sg + (lane >> 4), k_step, acc_a[0], acc_b[0]);
            }
        } else {
            ep_dense_m1_dot<FBC, false, GLU>(l2a, l2b, nullptr, nullptr, ta, tb, ra, rb, nca, ncb,
                                             fba, fbb, rpa, rpb, xra, xrb, ea, r, half_base,
                                             prev_lane, 2u * sg + (lane >> 4), k_step, acc_a[0], acc_b[0]);
        }
    } else {
        for (uint k = 2u * sg + (lane >> 4); k < ea.a_k_tiles; k += k_step) {
            // Keep only one decoded tile row live at a time (register pressure dominates the dual-branch decode).
            uint c0 = k * 16u;
            float2 w[8];
            ep_decode_row16(ta + ulong(k) * swa, l2a, r, half_base, prev_lane, nca, fba, ra.fine_delta, rpa,
                            ep_lshift(ea.a_lshift), ep_lmask(ea.a_lmask), w);
            #pragma unroll
            for (uint m = 0u; m < MB; ++m) {
                if (m < m_cnt) {
                    float4 xv[4];
                    ep_load_x16(xa + ulong(m_base + m) * ea.ld_xa, c0, ea.xa_limit, xv);
                    acc_a[m] += ep_dot16(w, xv);
                }
            }
            if (glu) {
                ep_decode_row16(tb + ulong(k) * swb, l2b, r, half_base, prev_lane, ncb, fbb, rb.fine_delta, rpb,
                                ep_lshift(ea.b_lshift), ep_lmask(ea.b_lmask), w);
                device const float *xbase = (ea.x_shared != 0u) ? xa : xb;
                const ulong ldb = (ea.x_shared != 0u) ? ea.ld_xa : ea.ld_xb;
                const uint limb = (ea.x_shared != 0u) ? ea.xa_limit : ea.xb_limit;
                #pragma unroll
                for (uint m = 0u; m < MB; ++m) {
                    if (m < m_cnt) {
                        float4 xv[4];
                        ep_load_x16(xbase + ulong(m_base + m) * ldb, c0, limb, xv);
                        acc_b[m] += ep_dot16(w, xv);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0u; m < MB; ++m) {
        acc_a[m] += simd_shuffle_xor(acc_a[m], 16u);
        if (glu) acc_b[m] += simd_shuffle_xor(acc_b[m], 16u);
        if (lane < 16u) {
            part_a[(sg * MB + m) * 16u + r] = acc_a[m];
            if (glu) part_b[(sg * MB + m) * 16u + r] = acc_b[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < MB * 16u; idx += nthr) {
        uint m = idx >> 4;
        uint rr = idx & 15u;
        uint o = 16u * tr + rr;
        if (m >= m_cnt || o >= ea.out_rows) continue;
        uint mg = m_base + m;
        float sa = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSG; ++i) sa += part_a[(i * MB + m) * 16u + rr];
        float a_val = sa * sc_a[16u * ea.a_tr_off + o];
        float b_val = ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
        float val = glu ? (a_val + b_val)
                        : ep_dense_single_out(a_val, b_val, ea.mode, ea.glu_op, ea.glu_alpha, ea.glu_limit);
        if (glu) {
            float sb = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < NSG; ++i) sb += part_b[(i * MB + m) * 16u + rr];
            float g = sb * sc_b[16u * ea.b_tr_off + o] + ep_bias_dense(gbias, ea.gbias_kind, ea.gbias_row_s, mg, o);
            val = ep_glu(ea.glu_op, g, val, ea.glu_alpha, ea.glu_limit);
        }
        y[ulong(mg) * ea.ld_y + o] = val;
    }
}

// Host-sized threadgroup memory: tab_a[256] | tab_b[256] (own_b only) | part_a[NSG*MB*16] | part_b (GLU only).
// Dispatched with exactly 32 * NSG threads; a compile-time SG count keeps the K loop and reduction static.
template <uint MB, uint NSG, bool GLU>
kernel void ep_dense_f32_kernel(device const uint *pay_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                                constant uint4 *lut_a [[buffer(2)]], device const float *sc_a [[buffer(3)]],
                                device const uint *pay_b [[buffer(4)]], device const TileRowRate *rr_b [[buffer(5)]],
                                constant uint4 *lut_b [[buffer(6)]], device const float *sc_b [[buffer(7)]],
                                device const float *xa [[buffer(8)]], device const float *xb [[buffer(9)]],
                                device const float *bias [[buffer(10)]], device const float *gbias [[buffer(11)]],
                                device float *y [[buffer(12)]], constant EpDenseArgs &ea [[buffer(13)]],
                                threadgroup uint4 *tgm [[threadgroup(0)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (MB == 1u && ep_dense_clut_key(NSG)) {
        if (static_fine_bits == 1u) {
            ep_dense_f32_impl<MB, NSG, kEpFbFactored1, true, GLU>(pay_a, rr_a, lut_a, sc_a, pay_b, rr_b, lut_b, sc_b,
                                                                  xa, xb, bias, gbias, y, ea, tgm, nullptr, nullptr,
                                                                  group, sg, lane);
        } else if (static_fine_bits >= 2u) {
            ep_dense_f32_impl<MB, NSG, kEpFbFactored, true, GLU>(pay_a, rr_a, lut_a, sc_a, pay_b, rr_b, lut_b, sc_b,
                                                                 xa, xb, bias, gbias, y, ea, tgm, nullptr, nullptr,
                                                                 group, sg, lane);
        } else {
            ep_dense_f32_impl<MB, NSG, kEpFbAny, true, GLU>(pay_a, rr_a, lut_a, sc_a, pay_b, rr_b, lut_b, sc_b, xa, xb,
                                                            bias, gbias, y, ea, tgm, nullptr, nullptr, group, sg, lane);
        }
    } else if (MB == 1u && !variable_rate && static_fine_bits == 1u) {
        ep_dense_f32_impl<MB, NSG, kEpFbFactored1, false, GLU>(pay_a, rr_a, lut_a, sc_a, pay_b, rr_b, lut_b, sc_b,
                                                               xa, xb, bias, gbias, y, ea, tgm, nullptr, nullptr,
                                                               group, sg, lane);
    } else if (MB == 1u && !variable_rate && static_fine_bits >= 2u) {
        ep_dense_f32_impl<MB, NSG, kEpFbFactored, false, GLU>(pay_a, rr_a, lut_a, sc_a, pay_b, rr_b, lut_b, sc_b,
                                                              xa, xb, bias, gbias, y, ea, tgm, nullptr, nullptr,
                                                              group, sg, lane);
    } else {
        ep_dense_f32_impl<MB, NSG, kEpFbAny, false, GLU>(pay_a, rr_a, lut_a, sc_a, pay_b, rr_b, lut_b, sc_b, xa, xb,
                                                         bias, gbias, y, ea, tgm, nullptr, nullptr, group, sg, lane);
    }
}

typedef decltype(ep_dense_f32_kernel<1u, 4u, false>) ep_dense_f32_fn_t;
template [[host_name("ep_dense_f32_m1_s4")]] kernel ep_dense_f32_fn_t ep_dense_f32_kernel<1u, 4u, false>;
template [[host_name("ep_dense_f32_m1_s8")]] kernel ep_dense_f32_fn_t ep_dense_f32_kernel<1u, 8u, false>;
template [[host_name("ep_dense_f32_m1_s16")]] kernel ep_dense_f32_fn_t ep_dense_f32_kernel<1u, 16u, false>;
typedef decltype(ep_dense_f32_kernel<1u, 4u, true>) ep_dense_f32_glu_fn_t;
template [[host_name("ep_dense_f32_m1_glu_s4")]] kernel ep_dense_f32_glu_fn_t ep_dense_f32_kernel<1u, 4u, true>;
template [[host_name("ep_dense_f32_m1_glu_s8")]] kernel ep_dense_f32_glu_fn_t ep_dense_f32_kernel<1u, 8u, true>;
template [[host_name("ep_dense_f32_m1_glu_s16")]] kernel ep_dense_f32_glu_fn_t ep_dense_f32_kernel<1u, 16u, true>;
template [[host_name("ep_dense_f32_m8")]] kernel ep_dense_f32_fn_t ep_dense_f32_kernel<8u, 4u, false>;

// Simdgroup MMA dense GEMM + epilogue: TM=32 x TN=64 x TK=32, 128 threads (4 SGs).
// Single mode: 64 output rows of A per TG. GLU mode: SG0-1 decode 32 up rows, SG2-3 the matching gate rows.
kernel void ep_gemm_mma(device const uint *pay_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                        device const uint4 *lut_a [[buffer(2)]], device const float *sc_a [[buffer(3)]],
                        device const uint *pay_b [[buffer(4)]], device const TileRowRate *rr_b [[buffer(5)]],
                        device const uint4 *lut_b [[buffer(6)]], device const float *sc_b [[buffer(7)]],
                        device const half *x_f16 [[buffer(8)]], device const float *x_scales [[buffer(9)]],
                        device const float *bias [[buffer(10)]], device const float *gbias [[buffer(11)]],
                        device float *y [[buffer(12)]], constant EpDenseArgs &ea [[buffer(13)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    threadgroup uint4 *tab_a = (threadgroup uint4 *)smem;
    threadgroup uint4 *tab_b = (threadgroup uint4 *)(smem + 4096u);
    threadgroup half *W_sm = (threadgroup half *)(smem + 8192u);
    threadgroup half *X_sm = (threadgroup half *)(smem + 8192u + 5120u);

    const bool glu = ea.mode == 1u;
    const bool own_b = glu && (ea.b_lut_same == 0u);
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= ep_lmask(ea.a_lmask) / 4u; i += 128u) tab_a[i] = load_lut_h2x4_dev(lut_a, i);
    if (own_b) {
        for (uint i = tid; i <= ep_lmask(ea.b_lmask) / 4u; i += 128u) tab_b[i] = load_lut_h2x4_dev(lut_b, i);
    }

    uint m_base = group.y * 32u;
    const bool use_b = glu && (sg >= 2u);
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ea.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ea.b_tr_off : ea.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *pay = use_b ? pay_b : pay_a;
    threadgroup const uint *lut_tg = (threadgroup const uint *)((use_b && own_b) ? tab_b : tab_a);
    uint lshift = ep_lshift(use_b ? ea.b_lshift : ea.a_lshift);
    uint lmask = ep_lmask(use_b ? ea.b_lmask : ea.a_lmask);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = rr[tr];
        nc = ep_nc(row.nc);
        fb = ep_fb(row.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint pc = ea.pc;
    uint k_tiles = ea.a_k_tiles;
    device const uint *tile_base = pay + (valid_tr ? row.word_offset : 0ull);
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
            uint mg = m_base + xm;
            uint kg = k0 * 16u + xk;
            half4 hv = (mg < ea.batch && kg < pc) ? *(device const half4 *)(x_f16 + ulong(mg) * pc + kg)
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
                for (uint ni = 0u; ni < 4u; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], C_sm + (16u * sg_m + 8u * mi) * 64u + (32u * sg_n + 8u * ni),
                            64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!glu) {
        for (uint idx = tid; idx < 2048u; idx += 128u) {
            uint m = idx >> 6u;
            uint o = group.x * 64u + (idx & 63u);
            uint mg = m_base + m;
            if (mg < ea.batch && o < ea.out_rows) {
                float a_val = scale_dot(C_sm[idx], sc_a[16u * ea.a_tr_off + o], x_scales[mg]);
                float b_val = ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                y[ulong(mg) * ea.ld_y + o] = ep_dense_single_out(a_val, b_val, ea.mode, ea.glu_op, ea.glu_alpha,
                                                                 ea.glu_limit);
            }
        }
    } else {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint m = idx >> 5u;
            uint j = idx & 31u;
            uint o = group.x * 32u + j;
            uint mg = m_base + m;
            if (mg < ea.batch && o < ea.out_rows) {
                float xs = x_scales[mg];
                float u = scale_dot(C_sm[m * 64u + j], sc_a[16u * ea.a_tr_off + o], xs) +
                          ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                float g = scale_dot(C_sm[m * 64u + 32u + j], sc_b[16u * ea.b_tr_off + o], xs) +
                          ep_bias_dense(gbias, ea.gbias_kind, ea.gbias_row_s, mg, o);
                y[ulong(mg) * ea.ld_y + o] = ep_glu(ea.glu_op, g, u, ea.glu_alpha, ea.glu_limit);
            }
        }
    }
}

// MoE decode K loop: per-lane dots of the A and B (GLU only) tile rows of one routed pair over tiles k0, k0 + k_step.
// MoE decode K loop: dual-branch GLU overlaps A and B DRAM loads; single-branch pipelines cur/nxt tiles (UF=2).
template <uint FBC, bool HasF2Tg, bool GLU, bool SubnormCoarse = false, typename LutPtr>
inline void ep_moe_dot(LutPtr l2a, LutPtr l2b, threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                       device const uint *ta, device const uint *tb,
                       thread const TileRowRate &ra, thread const TileRowRate &rb, uint nca, uint ncb, uint fba,
                       uint fbb, thread const RingRowPlan &rpa, thread const RingRowPlan &rpb, uint lsa, uint lma,
                       uint lsb, uint lmb, device const float *x_src, uint valid_cols, uint k_tiles, uint r,
                       uint half_base, uint prev_lane, uint k0, uint k_step, thread float &acc_a, thread float &acc_b) {
    const uint swa = nca / 2u + 8u * fba, swb = ncb / 2u + 8u * fbb;
    const bool fac_any = (FBC == kEpFbFactored1);
    float2 ha(0.0f), hb(0.0f), fa(0.0f), fbs(0.0f);
    if (GLU) {
        if (k0 < k_tiles) {
            uint k = k0;
            device const uint *tak = ta + ulong(k) * swa;
            device const uint *tbk = tb + ulong(k) * swb;
            EpRawTileWords rawa{}, rawb{};
            ep_load_tile_raw(tak, r, nca, fba, rpa, rawa);
            ep_load_tile_raw(tbk, r, ncb, fbb, rpb, rawb);
            for (; k < k_tiles; ) {
                uint kn = k + k_step;
                device const uint *tak_n = ta + ulong(kn) * swa;
                device const uint *tbk_n = tb + ulong(kn) * swb;
                float4 xv[4];
                ep_load_x16(x_src, k * 16u, valid_cols, xv);
                ep_eval_tile_raw<FBC, HasF2Tg>(tak, rawa, l2a, f2_tg, f3_tg, r, half_base, prev_lane, nca, fba,
                                               ra.fine_delta, rpa, lsa, lma, xv, ha, fa);
                if (kn < k_tiles) ep_load_tile_raw(tak_n, r, nca, fba, rpa, rawa);
                ep_eval_tile_raw<FBC, HasF2Tg>(tbk, rawb, l2b, f2_tg, f3_tg, r, half_base, prev_lane, ncb, fbb,
                                               rb.fine_delta, rpb, lsb, lmb, xv, hb, fbs);
                if (kn < k_tiles) ep_load_tile_raw(tbk_n, r, ncb, fbb, rpb, rawb);
                tak = tak_n;
                tbk = tbk_n;
                k = kn;
            }
        }
    } else if (k0 < k_tiles) {
        uint k = k0;
        device const uint *tile_cur = ta + ulong(k) * swa;
        EpRawTileWords cur{};
        ep_load_tile_raw(tile_cur, r, nca, fba, rpa, cur);
        for (; k < k_tiles; ) {
            uint kn = k + k_step;
            device const uint *tile_nxt = ta + ulong(kn) * swa;
            EpRawTileWords nxt{};
            if (kn < k_tiles) ep_load_tile_raw(tile_nxt, r, nca, fba, rpa, nxt);
            float4 xv[4];
            ep_load_x16(x_src, k * 16u, valid_cols, xv);
            ep_eval_tile_raw<FBC, HasF2Tg>(tile_cur, cur, l2a, f2_tg, f3_tg, r, half_base, prev_lane, nca, fba,
                                           ra.fine_delta, rpa, lsa, lma, xv, ha, fa);
            tile_cur = tile_nxt;
            cur = nxt;
            k = kn;
        }
    }
    acc_a = (ha.x + ha.y) * (SubnormCoarse ? 4096.0f : 1.0f);
    acc_b = (hb.x + hb.y) * (SubnormCoarse ? 4096.0f : 1.0f);
    if (fac_any) {
        acc_a += ep_factored_fine(fa, fba, ra.fine_delta);
        if (GLU) acc_b += ep_factored_fine(fbs, fbb, rb.fine_delta);
    }
}

// Fused MoE decode GEMV + epilogue (unrotated tables): 16 output rows per TG, one routed pair per TG row,
// NSG (4 / 8 / 16) SGs split K by tile pairs (dispatched with exactly 32 * NSG threads).
inline void ep_moe_fill_tg_lut(constant const uint *lut_a, ulong off_a, threadgroup uint4 *tab_a, uint mask_a,
                               bool own_b, constant const uint *lut_b, ulong off_b, threadgroup uint4 *tab_b, uint mask_b,
                               uint tid, uint nthr) {
    constant const void *la_raw = advance_lut_pool_const(lut_a, off_a);
    for (uint i = tid; i <= mask_a / 4u; i += nthr) tab_a[i] = load_lut_h2x4_const(la_raw, i);
    if (own_b) {
        constant const void *lb_raw = advance_lut_pool_const(lut_b, off_b);
        for (uint i = tid; i <= mask_b / 4u; i += nthr) tab_b[i] = load_lut_h2x4_const(lb_raw, i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void ep_moe_fill_tg_lut(device const uint *lut_a, ulong off_a, threadgroup uint4 *tab_a, uint mask_a,
                               bool own_b, device const uint *lut_b, ulong off_b, threadgroup uint4 *tab_b, uint mask_b,
                               uint tid, uint nthr) {
    device const void *la_raw = advance_lut_pool_dev(lut_a, off_a);
    for (uint i = tid; i <= mask_a / 4u; i += nthr) tab_a[i] = load_lut_h2x4_dev(la_raw, i);
    if (own_b) {
        device const void *lb_raw = advance_lut_pool_dev(lut_b, off_b);
        for (uint i = tid; i <= mask_b / 4u; i += nthr) tab_b[i] = load_lut_h2x4_dev(lb_raw, i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint FBC, bool GLU>
inline void ep_moe_eval_clut(constant const uint *lut_a, ulong off_a,
                             constant const uint *lut_b, ulong off_b, bool own_b,
                             device const uint *ta, device const uint *tb,
                             thread const TileRowRate &ra, thread const TileRowRate &rb,
                             uint nca, uint ncb, uint fba, uint fbb,
                             thread const RingRowPlan &rpa, thread const RingRowPlan &rpb,
                             uint lsa, uint lma, uint lsb, uint lmb,
                             device const float *x_src, uint valid_cols, uint k_tiles,
                             uint r, uint half_base, uint prev_lane, uint k0, uint k_step,
                             thread float &acc_a, thread float &acc_b) {
    constant const void *la_raw = advance_lut_pool_const(lut_a, off_a);
    constant const void *lb_raw = own_b ? advance_lut_pool_const(lut_b, off_b) : la_raw;
    if (lut_is_e2m1) {
        constant const uchar *ua = (constant const uchar *)la_raw;
        constant const uchar *ub = (constant const uchar *)lb_raw;
        if (!variable_rate && static_fine_bits <= 1u) {
            ep_moe_dot<FBC, false, GLU, true>(
                PackedE2M1SubConstLut{ua}, PackedE2M1SubConstLut{ub}, nullptr, nullptr,
                ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb, lsa, lma, lsb, lmb,
                x_src, valid_cols, k_tiles, r, half_base, prev_lane, k0, k_step, acc_a, acc_b);
        } else {
            ep_moe_dot<FBC, false, GLU, false>(
                PackedE2M1NormConstLut{ua}, PackedE2M1NormConstLut{ub}, nullptr, nullptr,
                ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb, lsa, lma, lsb, lmb,
                x_src, valid_cols, k_tiles, r, half_base, prev_lane, k0, k_step, acc_a, acc_b);
        }
    } else {
        constant const uint *la = (constant const uint *)la_raw;
        constant const uint *lb = (constant const uint *)lb_raw;
        ep_moe_dot<FBC, false, GLU>(la, lb, nullptr, nullptr, ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb,
                                    lsa, lma, lsb, lmb, x_src, valid_cols, k_tiles, r, half_base, prev_lane,
                                    k0, k_step, acc_a, acc_b);
    }
}

template <uint FBC, bool GLU>
inline void ep_moe_eval_clut(device const uint *, ulong, device const uint *, ulong, bool,
                             device const uint *, device const uint *,
                             thread const TileRowRate &, thread const TileRowRate &,
                             uint, uint, uint, uint,
                             thread const RingRowPlan &, thread const RingRowPlan &,
                             uint, uint, uint, uint,
                             device const float *, uint, uint,
                             uint, uint, uint, uint, uint,
                             thread float &, thread float &) {}

template <uint NSG, uint FBC, bool CLUT, bool GLU, typename LutPoolPtr>
inline void ep_moe_gemv_impl(device const uint *blob_a, device const TileRowRate *rr_a, device const float *sc_a,
                             LutPoolPtr lut_a, device const MetalMoeSlot *slots_a,
                             device const uint *blob_b, device const TileRowRate *rr_b, device const float *sc_b,
                             LutPoolPtr lut_b, device const MetalMoeSlot *slots_b,
                             device const int *ids, device const int *e2s, device const float *x,
                             device const float *bias, device const float *gbias, device float *y,
                             constant MetalMoeArgs &ma, constant EpMoeArgs &ep, threadgroup uint4 *tgm,
                             threadgroup half2 *f2_tg, threadgroup half2 *f3_tg,
                             uint2 group, uint sg, uint lane) {
    const uint nsg = NSG;
    // Host-sized threadgroup memory: tab_a[256] | tab_b[256] (own_b only) | part_a[nsg][16] | part_b (GLU only).
    uint p = group.y;
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int raw_id = ep_load_raw_id(ids, ma, t, s);
    int slot = ep_resolve_slot(raw_id, e2s, ma, slots_a, slots_b, GLU);
    uint r = lane & 15u;
    uint o = 16u * group.x + r;
    device float *y_dst = ep_moe_y_row(y, ma, t, s);
    if (slot < 0) {
        if (((ma.flags & 2u) == 0u) && sg == 0u && lane < 16u && o < ep.out_rows) y_dst[o] = 0.0f;
        return;
    }

    const bool glu = GLU;
    const bool own_b = glu && (ep.b_lut_same == 0u);
    threadgroup uint4 *tab_a = tgm;
    threadgroup uint4 *tab_b = tgm + 256u;
    threadgroup float *part_a = CLUT ? (threadgroup float *)tgm : (threadgroup float *)(tgm + (own_b ? 512u : 256u));
    threadgroup float *part_b = part_a + nsg * 16u;
    MetalMoeSlot sa = slots_a[slot];
    MetalMoeSlot sb = glu ? slots_b[slot] : sa;
    uint tid = 32u * sg + lane;
    const uint nthr = 32u * nsg;
    (void)f2_tg;
    (void)f3_tg;
    if (!CLUT) {
        ep_moe_fill_tg_lut(lut_a, sa.lut_half2_off_elems, tab_a, ep_lmask(sa.lut_mask),
                           own_b, lut_b, sb.lut_half2_off_elems, tab_b, ep_lmask(sb.lut_mask),
                           tid, nthr);
    }
    threadgroup const uint *l2a = (threadgroup const uint *)tab_a;
    threadgroup const uint *l2b = own_b ? (threadgroup const uint *)tab_b : l2a;

    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint tra = ep.a_tr_off + group.x;
    TileRowRate ra = rr_a[sa.row_rates_off_elems + tra];
    uint nca = ep_nc(sa.is_var ? ra.nc : sa.nc);
    uint fba = (FBC == kEpFbFactored1) ? 1u : ep_fb(sa.is_var ? ra.fine_bits : sa.fine_bits);
    RingRowPlan rpa{};
    if (nca != 32u && nca <= 48u) rpa = make_ring_row_plan(r, nca);
    TileRowRate rb{};
    uint ncb = 0u, fbb = 0u;
    RingRowPlan rpb = rpa;  // shared unless the gate rows use another coarse rate
    uint trb = ep.b_tr_off + group.x;
    if (glu) {
        rb = rr_b[sb.row_rates_off_elems + trb];
        ncb = ep_nc(sb.is_var ? rb.nc : sb.nc);
        fbb = (FBC == kEpFbFactored1) ? 1u : ep_fb(sb.is_var ? rb.fine_bits : sb.fine_bits);
        if (ncb != nca && ncb != 32u && ncb <= 48u) rpb = make_ring_row_plan(r, ncb);
    }
    device const uint *ta = blob_a + sa.payload_off_words + ra.word_offset;
    device const uint *tb = blob_b + sb.payload_off_words + rb.word_offset;
    device const float *x_src =
        (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    uint k_tiles = sa.pc / 16u;
    float acc_a = 0.0f, acc_b = 0.0f;
    const uint lsa = ep_lshift(sa.lut_shift), lma = ep_lmask(sa.lut_mask);
    const uint lsb = ep_lshift(sb.lut_shift), lmb = ep_lmask(sb.lut_mask);
    if (CLUT) {
        ep_moe_eval_clut<FBC, GLU>(lut_a, sa.lut_half2_off_elems, lut_b, sb.lut_half2_off_elems, own_b,
                                   ta, tb, ra, rb, nca, ncb, fba, fbb, rpa, rpb, lsa, lma, lsb, lmb,
                                   x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane,
                                   2u * sg + (lane >> 4), 2u * nsg, acc_a, acc_b);
    } else {
        ep_moe_dot<FBC, false, GLU>(l2a, l2b, nullptr, nullptr, ta, tb, ra, rb, nca, ncb, fba, fbb,
                                    rpa, rpb, lsa, lma, lsb, lmb, x_src, ma.valid_cols, k_tiles, r,
                                    half_base, prev_lane, 2u * sg + (lane >> 4), 2u * nsg, acc_a, acc_b);
    }
    acc_a += simd_shuffle_xor(acc_a, 16u);
    if (glu) acc_b += simd_shuffle_xor(acc_b, 16u);
    if (lane < 16u) {
        part_a[sg * 16u + r] = acc_a;
        if (glu) part_b[sg * 16u + r] = acc_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u && o < ep.out_rows) {
        float suma = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < nsg; ++i) suma += part_a[i * 16u + r];
        float u = suma * sc_a[sa.scales_off_elems + 16u * ep.a_tr_off + o] +
                  ep_bias_moe(bias, ep.bias_kind, ep.bias_row_s, ep.bias_tok_s, t, s, raw_id, o);
        float val = u;
        if (glu) {
            float sumb = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < nsg; ++i) sumb += part_b[i * 16u + r];
            float g = sumb * sc_b[sb.scales_off_elems + 16u * ep.b_tr_off + o] +
                      ep_bias_moe(gbias, ep.gbias_kind, ep.gbias_row_s, ep.gbias_tok_s, t, s, raw_id, o);
            val = ep_glu(ep.glu_op, g, u, ep.glu_alpha, ep.glu_limit);
        }
        y_dst[o] = val;
    }
}

// Keep 6-bit MoE keys on the shared kEpFbAny loop (the specialised copy was 2-12% slower under DRAM streaming).
template <uint NSG, bool GLU>
kernel void ep_moe_gemv_kernel(device const uint *blob_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                               device const float *sc_a [[buffer(2)]], constant uint *lut_a [[buffer(3)]],
                               device const MetalMoeSlot *slots_a [[buffer(4)]],
                               device const uint *blob_b [[buffer(5)]], device const TileRowRate *rr_b [[buffer(6)]],
                               device const float *sc_b [[buffer(7)]], constant uint *lut_b [[buffer(8)]],
                               device const MetalMoeSlot *slots_b [[buffer(9)]],
                               device const int *ids [[buffer(10)]], device const int *e2s [[buffer(11)]],
                               device const float *x [[buffer(12)]],
                               device const float *bias [[buffer(13)]], device const float *gbias [[buffer(14)]],
                               device float *y [[buffer(15)]],
                               constant MetalMoeArgs &ma [[buffer(16)]], constant EpMoeArgs &ep [[buffer(17)]],
                               threadgroup uint4 *tgm [[threadgroup(0)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (ep_moe_clut_key()) {
        if (static_fine_bits == 1u) {
            ep_moe_gemv_impl<NSG, kEpFbFactored1, true, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                             slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                             nullptr, nullptr, group, sg, lane);
        } else if (static_fine_bits >= 2u) {
            ep_moe_gemv_impl<NSG, kEpFbFactored, true, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                            slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                            nullptr, nullptr, group, sg, lane);
        } else {
            ep_moe_gemv_impl<NSG, kEpFbAny, true, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                       slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                       nullptr, nullptr, group, sg, lane);
        }
    } else if (!variable_rate && static_fine_bits == 1u) {
        ep_moe_gemv_impl<NSG, kEpFbFactored1, false, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                          slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                          nullptr, nullptr, group, sg, lane);
    } else {
        ep_moe_gemv_impl<NSG, kEpFbAny, false, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                    slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                    nullptr, nullptr, group, sg, lane);
    }
}

typedef decltype(ep_moe_gemv_kernel<4u, false>) ep_moe_gemv_fn_t;
template [[host_name("ep_moe_gemv_s4")]] kernel ep_moe_gemv_fn_t ep_moe_gemv_kernel<4u, false>;
template [[host_name("ep_moe_gemv_s8")]] kernel ep_moe_gemv_fn_t ep_moe_gemv_kernel<8u, false>;
template [[host_name("ep_moe_gemv_s16")]] kernel ep_moe_gemv_fn_t ep_moe_gemv_kernel<16u, false>;
typedef decltype(ep_moe_gemv_kernel<4u, true>) ep_moe_gemv_glu_fn_t;
template [[host_name("ep_moe_gemv_glu_s4")]] kernel ep_moe_gemv_glu_fn_t ep_moe_gemv_kernel<4u, true>;
template [[host_name("ep_moe_gemv_glu_s8")]] kernel ep_moe_gemv_glu_fn_t ep_moe_gemv_kernel<8u, true>;
template [[host_name("ep_moe_gemv_glu_s16")]] kernel ep_moe_gemv_glu_fn_t ep_moe_gemv_kernel<16u, true>;

template <uint NSG, bool GLU>
kernel void ep_moe_gemv_dev_kernel(device const uint *blob_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                                   device const float *sc_a [[buffer(2)]], device const uint *lut_a [[buffer(3)]],
                                   device const MetalMoeSlot *slots_a [[buffer(4)]],
                                   device const uint *blob_b [[buffer(5)]], device const TileRowRate *rr_b [[buffer(6)]],
                                   device const float *sc_b [[buffer(7)]], device const uint *lut_b [[buffer(8)]],
                                   device const MetalMoeSlot *slots_b [[buffer(9)]],
                                   device const int *ids [[buffer(10)]], device const int *e2s [[buffer(11)]],
                                   device const float *x [[buffer(12)]],
                                   device const float *bias [[buffer(13)]], device const float *gbias [[buffer(14)]],
                                   device float *y [[buffer(15)]],
                                   constant MetalMoeArgs &ma [[buffer(16)]], constant EpMoeArgs &ep [[buffer(17)]],
                                   threadgroup uint4 *tgm [[threadgroup(0)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (!variable_rate && static_fine_bits == 1u) {
        ep_moe_gemv_impl<NSG, kEpFbFactored1, false, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                          slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                          nullptr, nullptr, group, sg, lane);
    } else {
        ep_moe_gemv_impl<NSG, kEpFbAny, false, GLU>(blob_a, rr_a, sc_a, lut_a, slots_a, blob_b, rr_b, sc_b, lut_b,
                                                    slots_b, ids, e2s, x, bias, gbias, y, ma, ep, tgm,
                                                    nullptr, nullptr, group, sg, lane);
    }
}

typedef decltype(ep_moe_gemv_dev_kernel<4u, false>) ep_moe_gemv_dev_fn_t;
template [[host_name("ep_moe_gemv_dev_s4")]] kernel ep_moe_gemv_dev_fn_t ep_moe_gemv_dev_kernel<4u, false>;
template [[host_name("ep_moe_gemv_dev_s8")]] kernel ep_moe_gemv_dev_fn_t ep_moe_gemv_dev_kernel<8u, false>;
template [[host_name("ep_moe_gemv_dev_s16")]] kernel ep_moe_gemv_dev_fn_t ep_moe_gemv_dev_kernel<16u, false>;
typedef decltype(ep_moe_gemv_dev_kernel<4u, true>) ep_moe_gemv_glu_dev_fn_t;
template [[host_name("ep_moe_gemv_glu_dev_s4")]] kernel ep_moe_gemv_glu_dev_fn_t ep_moe_gemv_dev_kernel<4u, true>;
template [[host_name("ep_moe_gemv_glu_dev_s8")]] kernel ep_moe_gemv_glu_dev_fn_t ep_moe_gemv_dev_kernel<8u, true>;
template [[host_name("ep_moe_gemv_glu_dev_s16")]] kernel ep_moe_gemv_glu_dev_fn_t ep_moe_gemv_dev_kernel<16u, true>;

template <uint FBC, bool CLUT>
inline float ep_moe_reduce_dot(device const uint *blob_a, device const TileRowRate *rr_a,
                               constant uint *lut_a, threadgroup const uint *l2_tg,
                               MetalMoeSlot sa, device const float *x, constant MetalMoeArgs &ma,
                               uint tr, uint t, uint s, uint ks, uint n_ks, uint r, uint half_base,
                               uint prev_lane, uint lane) {
    TileRowRate rr = rr_a[sa.row_rates_off_elems + tr];
    uint nc = ep_nc(sa.is_var ? rr.nc : sa.nc);
    uint fb = (FBC == kEpFbFactored1) ? 1u : ep_fb(sa.is_var ? rr.fine_bits : sa.fine_bits);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    uint sx = s % ma.n_x_slots;
    device const float *x_src =
        (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device const uint *ta_ptr = blob_a + sa.payload_off_words + rr.word_offset;
    uint k_tiles = sa.pc / 16u;
    const uint ls = ep_lshift(sa.lut_shift), lm = ep_lmask(sa.lut_mask);
    float acc_a = 0.0f, acc_b = 0.0f;
    if (CLUT) {
        constant const void *lc_raw = advance_lut_pool_const(lut_a, sa.lut_half2_off_elems);
        if (lut_is_e2m1) {
            constant const uchar *uc = (constant const uchar *)lc_raw;
            if (!variable_rate && static_fine_bits <= 1u) {
                ep_moe_dot<FBC, false, false, true>(
                    PackedE2M1SubConstLut{uc}, PackedE2M1SubConstLut{uc}, nullptr, nullptr,
                    ta_ptr, ta_ptr, rr, rr, nc, nc, fb, fb, rp, rp, ls, lm, ls, lm,
                    x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane, 2u * ks + (lane >> 4), 2u * n_ks,
                    acc_a, acc_b);
            } else {
                ep_moe_dot<FBC, false, false, false>(
                    PackedE2M1NormConstLut{uc}, PackedE2M1NormConstLut{uc}, nullptr, nullptr,
                    ta_ptr, ta_ptr, rr, rr, nc, nc, fb, fb, rp, rp, ls, lm, ls, lm,
                    x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane, 2u * ks + (lane >> 4), 2u * n_ks,
                    acc_a, acc_b);
            }
        } else {
            constant const uint *lc = (constant const uint *)lc_raw;
            ep_moe_dot<FBC, false, false>(lc, lc, nullptr, nullptr, ta_ptr, ta_ptr, rr, rr, nc, nc, fb, fb, rp, rp,
                                          ls, lm, ls, lm, x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane,
                                          2u * ks + (lane >> 4), 2u * n_ks, acc_a, acc_b);
        }
    } else {
        ep_moe_dot<FBC, false, false>(l2_tg, l2_tg, nullptr, nullptr, ta_ptr, ta_ptr, rr, rr, nc, nc, fb, fb, rp, rp,
                                      ls, lm, ls, lm, x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane,
                                      2u * ks + (lane >> 4), 2u * n_ks, acc_a, acc_b);
    }
    return acc_a + simd_shuffle_xor(acc_a, 16u);
}

inline float ep_moe_reduce_prob(device const float *probs, constant EpMoeReduceArgs &args, uint t, uint s) {
    return *(device const float *)((device const uchar *)probs + ulong(t) * args.probs_tok_s + ulong(s) * args.probs_slot_s);
}

// Hold a normalized mantissa and a separate exponent for the rare overflow retry.
struct EpWideFloat {
    float mantissa;
    int exponent;
};

inline EpWideFloat ep_wide_normalize(float x, int offset = 0) {
    uint magnitude = as_type<uint>(x) & 0x7FFFFFFFu;
    if (magnitude == 0u || magnitude >= 0x7F800000u) return {x, 0};
    int exponent = binary_exponent_f32(magnitude);
    return {ldexp_pow2_f32(x, -exponent), exponent + offset};
}

inline EpWideFloat ep_wide_add(EpWideFloat a, EpWideFloat b) {
    if (!isfinite(a.mantissa) || !isfinite(b.mantissa)) return {a.mantissa + b.mantissa, 0};
    if (a.mantissa == 0.0f) return b;
    if (b.mantissa == 0.0f) return a;
    int exponent = max(a.exponent, b.exponent);
    return ep_wide_normalize(ldexp_pow2_f32(a.mantissa, a.exponent - exponent) +
                             ldexp_pow2_f32(b.mantissa, b.exponent - exponent), exponent);
}

inline EpWideFloat ep_wide_mul(EpWideFloat a, EpWideFloat b) {
    return ep_wide_normalize(a.mantissa * b.mantissa, a.exponent + b.exponent);
}

inline void ep_wide_accumulate(thread EpWideFloat &sum, thread EpWideFloat &error, EpWideFloat x) {
    EpWideFloat next = ep_wide_add(sum, x);
    if (isfinite(next.mantissa)) {
        const bool sum_larger = sum.mantissa != 0.0f && (x.mantissa == 0.0f || sum.exponent > x.exponent ||
            (sum.exponent == x.exponent && fabs(sum.mantissa) >= fabs(x.mantissa)));
        EpWideFloat big = sum_larger ? sum : x;
        EpWideFloat small = sum_larger ? x : sum;
        EpWideFloat recovered = ep_wide_add(next, {-big.mantissa, big.exponent});
        error = ep_wide_add(error, ep_wide_add(small, {-recovered.mantissa, recovered.exponent}));
    }
    sum = next;
}

template <typename LutPtr>
inline EpWideFloat ep_moe_reduce_wide_dot(device const uint *blob, device const TileRowRate *rates, LutPtr lut,
                                          MetalMoeSlot sa, device const float *x, constant MetalMoeArgs &ma,
                                          uint tr, uint t, uint s, uint r, uint half_base, uint prev_lane) {
    TileRowRate rr = rates[sa.row_rates_off_elems + tr];
    uint nc = ep_nc(sa.is_var ? rr.nc : sa.nc);
    uint fb = ep_fb(sa.is_var ? rr.fine_bits : sa.fine_bits);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    uint stride = nc / 2u + 8u * fb;
    device const uint *tiles = blob + sa.payload_off_words + rr.word_offset;
    device const float *xrow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s +
                                                     ulong(s % ma.n_x_slots) * ma.x_slot_s);
    int weight_shift = fabs(rr.fine_delta) > 0x1p110f ? -16 : 0;
    float delta = ldexp_pow2_f32(rr.fine_delta, weight_shift);
    EpWideFloat dot{}, error{};
    for (uint k = 0u; k < sa.pc / 16u; ++k) {
        float2 weights[8];
        ep_decode_row16(tiles + ulong(k) * stride, lut, r, half_base, prev_lane, nc, fb, delta, rp,
                        ep_lshift(sa.lut_shift), ep_lmask(sa.lut_mask), weights, weight_shift);
        float4 xv[4];
        ep_load_x16(xrow, 16u * k, ma.valid_cols, xv);
        for (uint i = 0u; i < 16u; ++i) {
            EpWideFloat w = ep_wide_normalize(weights[i >> 1][i & 1u], -weight_shift);
            EpWideFloat a = ep_wide_normalize(xv[i >> 2][i & 3u]);
            ep_wide_accumulate(dot, error, ep_wide_mul(w, a));
        }
    }
    return ep_wide_add(dot, error);
}

template <bool CLUT>
inline float ep_moe_reduce_retry(device const uint *blob, device const TileRowRate *rates, device const float *scales,
                                 constant uint *lut, threadgroup const uint *lut_tg,
                                 device const MetalMoeSlot *slots, device const int *ids, device const int *e2s,
                                 device const float *x, device const float *probs, float residual,
                                 constant MetalMoeArgs &ma, constant EpMoeReduceArgs &args,
                                 uint tr, uint t, uint r, uint half_base, uint prev_lane, uint o) {
    EpWideFloat sum{}, error{};
    for (uint s = 0u; s < ma.top_k; ++s) {
        int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots, slots, false);
        if (slot < 0) continue;
        float prob = ep_moe_reduce_prob(probs, args, t, s);
        if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
        MetalMoeSlot sa = slots[slot];
        EpWideFloat dot = CLUT
            ? (lut_is_e2m1
                   ? ep_moe_reduce_wide_dot(
                         blob, rates,
                         PackedE2M1NormConstLut{(constant const uchar *)advance_lut_pool_const(lut, sa.lut_half2_off_elems)},
                         sa, x, ma, tr, t, s, r, half_base, prev_lane)
                   : ep_moe_reduce_wide_dot(blob, rates, lut + sa.lut_half2_off_elems, sa, x, ma, tr, t, s, r,
                                            half_base, prev_lane))
            : ep_moe_reduce_wide_dot(blob, rates, lut_tg, sa, x, ma, tr, t, s, r, half_base, prev_lane);
        float scale = o < args.out_rows ? scales[sa.scales_off_elems + o] : 0.0f;
        EpWideFloat weight = ep_wide_mul(ep_wide_normalize(scale), ep_wide_normalize(prob));
        ep_wide_accumulate(sum, error, ep_wide_mul(dot, weight));
    }
    ep_wide_accumulate(sum, error, ep_wide_normalize(residual));
    EpWideFloat total = ep_wide_add(sum, error);
    return ldexp_pow2_f32(total.mantissa, total.exponent);
}

template <uint NSG, uint FBC, bool CLUT>
inline void ep_moe_reduce_gemv_impl(device const uint *blob_a, device const TileRowRate *rr_a, device const float *sc_a,
                                    constant uint *lut_a, device const MetalMoeSlot *slots_a,
                                    device const int *ids, device const int *e2s, device const float *x,
                                    device const float *probs, device const float *residual, device float *y,
                                    constant MetalMoeArgs &ma, constant EpMoeReduceArgs &ra_args,
                                    threadgroup uint4 *tgm, uint2 group, uint sg, uint lane) {
    uint t = group.y;
    if (ulong(t) * ma.top_k >= ma.n_pairs) return;
    threadgroup uint4 *tab = tgm;
    threadgroup float *part = CLUT ? (threadgroup float *)tgm : (threadgroup float *)(tgm + 256u);
    uint tid = 32u * sg + lane;
    const uint nthr = 32u * NSG;
    if (!CLUT) {
        for (uint i = tid; i <= ep_lmask(0u) / 4u; i += nthr) tab[i] = load_lut_h2x4_const(lut_a, i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup const uint *l2_tg = (threadgroup const uint *)tab;
    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint o = 16u * group.x + r;
    float sg_sum = 0.0f;
    const bool split_k = ma.top_k < NSG;
    if (split_k) {
        uint s = sg % ma.top_k;
        uint ks = sg / ma.top_k;
        uint n_ks = (NSG - 1u - s) / ma.top_k + 1u;
        int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
        if (slot >= 0 && (as_type<uint>(ep_moe_reduce_prob(probs, ra_args, t, s)) & 0x7FFFFFFFu) != 0u) {
            sg_sum = ep_moe_reduce_dot<FBC, CLUT>(blob_a, rr_a, lut_a, l2_tg, slots_a[slot], x, ma,
                                                 group.x, t, s, ks, n_ks, r, half_base, prev_lane, lane);
        }
    } else {
        for (uint s = sg; s < ma.top_k; s += NSG) {
            int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
            if (slot < 0) continue;
            float prob = ep_moe_reduce_prob(probs, ra_args, t, s);
            if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
            MetalMoeSlot sa = slots_a[slot];
            float dot = ep_moe_reduce_dot<FBC, CLUT>(blob_a, rr_a, lut_a, l2_tg, sa, x, ma,
                                                    group.x, t, s, 0u, 1u, r, half_base, prev_lane, lane);
            if (lane < 16u && o < ra_args.out_rows)
                sg_sum += scale_dot(dot, sc_a[sa.scales_off_elems + o], prob);
        }
    }
    if (lane < 16u) part[sg * 16u + r] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const bool write = lane < 16u && o < ra_args.out_rows;
        float res = (write && (ra_args.has_residual & 1u) != 0u) ? residual[ulong(t) * ra_args.res_row_s + o] : 0.0f;
        float sum = 0.0f;
        if (write) {
            if (split_k) {
                for (uint s = 0u; s < ma.top_k; ++s) {
                    int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
                    if (slot < 0) continue;
                    float prob = ep_moe_reduce_prob(probs, ra_args, t, s);
                    if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
                    float dot = 0.0f;
                    for (uint i = s; i < NSG; i += ma.top_k) dot += part[i * 16u + r];
                    sum += scale_dot(dot, sc_a[slots_a[slot].scales_off_elems + o], prob);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < NSG; ++i) sum += part[i * 16u + r];
            }
        }
        // Preserve a small residual when large finite expert terms cancel.
        sum += res;
        const bool retry = write && !isfinite(sum);
        if (simd_any(retry)) {
            // All lanes participate in the tile decoder's SIMD shuffles, including padding lanes.
            float wide = ep_moe_reduce_retry<CLUT>(blob_a, rr_a, sc_a, lut_a, l2_tg, slots_a, ids, e2s, x, probs,
                                                   res, ma, ra_args, group.x, t, r, half_base, prev_lane, o);
            if (retry) sum = wide;
        }
        if (write) y[ulong(t) * ra_args.y_row_s + o] = sum;
    }
}

template <uint NSG>
kernel void ep_moe_reduce_gemv_kernel(device const uint *blob_a [[buffer(0)]],
                                      device const TileRowRate *rr_a [[buffer(1)]],
                                      device const float *sc_a [[buffer(2)]],
                                      constant uint *lut_a [[buffer(3)]],
                                      device const MetalMoeSlot *slots_a [[buffer(4)]],
                                      device const int *ids [[buffer(5)]],
                                      device const int *e2s [[buffer(6)]],
                                      device const float *x [[buffer(7)]],
                                      device const float *probs [[buffer(8)]],
                                      device const float *residual [[buffer(9)]],
                                      device float *y [[buffer(10)]],
                                      constant MetalMoeArgs &ma [[buffer(11)]],
                                      constant EpMoeReduceArgs &ra_args [[buffer(12)]],
                                      threadgroup uint4 *tgm [[threadgroup(0)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (ep_moe_reduce_clut_key()) {
        if (static_fine_bits == 1u) {
            ep_moe_reduce_gemv_impl<NSG, kEpFbFactored1, true>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                               residual, y, ma, ra_args, tgm, group, sg, lane);
        } else if (static_fine_bits >= 2u) {
            ep_moe_reduce_gemv_impl<NSG, kEpFbFactored, true>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                              residual, y, ma, ra_args, tgm, group, sg, lane);
        } else {
            ep_moe_reduce_gemv_impl<NSG, kEpFbAny, true>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                         residual, y, ma, ra_args, tgm, group, sg, lane);
        }
    } else if (!variable_rate && static_fine_bits == 1u) {
        ep_moe_reduce_gemv_impl<NSG, kEpFbFactored1, false>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                            residual, y, ma, ra_args, tgm, group, sg, lane);
    } else if (!variable_rate && (static_fine_bits == 2u || static_fine_bits == 3u)) {
        ep_moe_reduce_gemv_impl<NSG, kEpFbFactored, false>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                           residual, y, ma, ra_args, tgm, group, sg, lane);
    } else {
        ep_moe_reduce_gemv_impl<NSG, kEpFbAny, false>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                      residual, y, ma, ra_args, tgm, group, sg, lane);
    }
}

typedef decltype(ep_moe_reduce_gemv_kernel<8u>) ep_moe_reduce_fn_t;
template [[host_name("ep_moe_reduce_s8")]] kernel ep_moe_reduce_fn_t ep_moe_reduce_gemv_kernel<8u>;
template [[host_name("ep_moe_reduce_s16")]] kernel ep_moe_reduce_fn_t ep_moe_reduce_gemv_kernel<16u>;

template <uint FBC>
inline float ep_moe_reduce_dot_dev(device const uint *blob_a, device const TileRowRate *rr_a,
                                   device const uint *lut_a, threadgroup const uint *l2_tg, bool use_tg,
                                   MetalMoeSlot sa, device const float *x, constant MetalMoeArgs &ma,
                                   uint tr, uint t, uint s, uint ks, uint n_ks, uint r, uint half_base,
                                   uint prev_lane, uint lane) {
    TileRowRate rr = rr_a[sa.row_rates_off_elems + tr];
    uint nc = ep_nc(sa.is_var ? rr.nc : sa.nc);
    uint fb = (FBC == kEpFbFactored1) ? 1u : ep_fb(sa.is_var ? rr.fine_bits : sa.fine_bits);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    uint sx = s % ma.n_x_slots;
    device const float *x_src =
        (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device const uint *ta_ptr = blob_a + sa.payload_off_words + rr.word_offset;
    uint k_tiles = sa.pc / 16u;
    const uint ls = ep_lshift(sa.lut_shift), lm = ep_lmask(sa.lut_mask);
    float acc_a = 0.0f, acc_b = 0.0f;
    if (use_tg) {
        ep_moe_dot<FBC, false, false>(l2_tg, l2_tg, nullptr, nullptr, ta_ptr, ta_ptr, rr, rr, nc, nc, fb, fb, rp, rp,
                                      ls, lm, ls, lm, x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane,
                                      2u * ks + (lane >> 4), 2u * n_ks, acc_a, acc_b);
    } else {
        device const uint *ld = lut_a + sa.lut_half2_off_elems;
        ep_moe_dot<FBC, false, false>(ld, ld, nullptr, nullptr, ta_ptr, ta_ptr, rr, rr, nc, nc, fb, fb, rp, rp,
                                      ls, lm, ls, lm, x_src, ma.valid_cols, k_tiles, r, half_base, prev_lane,
                                      2u * ks + (lane >> 4), 2u * n_ks, acc_a, acc_b);
    }
    return acc_a + simd_shuffle_xor(acc_a, 16u);
}

inline float ep_moe_reduce_retry_dev(device const uint *blob, device const TileRowRate *rates, device const float *scales,
                                     device const uint *lut, threadgroup const uint *lut_tg, bool use_tg,
                                     device const MetalMoeSlot *slots, device const int *ids, device const int *e2s,
                                     device const float *x, device const float *probs, float residual,
                                     constant MetalMoeArgs &ma, constant EpMoeReduceArgs &args,
                                     uint tr, uint t, uint r, uint half_base, uint prev_lane, uint o) {
    EpWideFloat sum{}, error{};
    for (uint s = 0u; s < ma.top_k; ++s) {
        int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots, slots, false);
        if (slot < 0) continue;
        float prob = ep_moe_reduce_prob(probs, args, t, s);
        if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
        MetalMoeSlot sa = slots[slot];
        EpWideFloat dot = use_tg
            ? ep_moe_reduce_wide_dot(blob, rates, lut_tg, sa, x, ma, tr, t, s, r, half_base, prev_lane)
            : ep_moe_reduce_wide_dot(blob, rates, lut + sa.lut_half2_off_elems, sa, x, ma, tr, t, s, r, half_base, prev_lane);
        float scale = o < args.out_rows ? scales[sa.scales_off_elems + o] : 0.0f;
        EpWideFloat weight = ep_wide_mul(ep_wide_normalize(scale), ep_wide_normalize(prob));
        ep_wide_accumulate(sum, error, ep_wide_mul(dot, weight));
    }
    ep_wide_accumulate(sum, error, ep_wide_normalize(residual));
    EpWideFloat total = ep_wide_add(sum, error);
    return ldexp_pow2_f32(total.mantissa, total.exponent);
}

template <uint NSG, uint FBC>
inline void ep_moe_reduce_dev_impl(device const uint *blob_a, device const TileRowRate *rr_a, device const float *sc_a,
                                   device const uint *lut_a, device const MetalMoeSlot *slots_a,
                                   device const int *ids, device const int *e2s, device const float *x,
                                   device const float *probs, device const float *residual, device float *y,
                                   constant MetalMoeArgs &ma, constant EpMoeReduceArgs &ra_args,
                                   threadgroup uint4 *tgm, uint2 group, uint sg, uint lane) {
    uint t = group.y;
    if (ulong(t) * ma.top_k >= ma.n_pairs) return;
    const bool use_tg = (ra_args.has_residual & 2u) != 0u;
    threadgroup uint4 *tab = tgm;
    threadgroup float *part = use_tg ? (threadgroup float *)(tgm + 256u) : (threadgroup float *)tgm;
    uint tid = 32u * sg + lane;
    const uint nthr = 32u * NSG;
    if (use_tg) {
        for (uint i = tid; i <= ep_lmask(1023u) / 4u; i += nthr) tab[i] = load_lut_h2x4_dev(lut_a, i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup const uint *l2_tg = (threadgroup const uint *)tab;
    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint o = 16u * group.x + r;
    float sg_sum = 0.0f;
    const bool split_k = ma.top_k < NSG;
    if (split_k) {
        uint s = sg % ma.top_k;
        uint ks = sg / ma.top_k;
        uint n_ks = (NSG - 1u - s) / ma.top_k + 1u;
        int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
        if (slot >= 0 && (as_type<uint>(ep_moe_reduce_prob(probs, ra_args, t, s)) & 0x7FFFFFFFu) != 0u) {
            sg_sum = ep_moe_reduce_dot_dev<FBC>(blob_a, rr_a, lut_a, l2_tg, use_tg, slots_a[slot], x, ma,
                                                group.x, t, s, ks, n_ks, r, half_base, prev_lane, lane);
        }
    } else {
        for (uint s = sg; s < ma.top_k; s += NSG) {
            int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
            if (slot < 0) continue;
            float prob = ep_moe_reduce_prob(probs, ra_args, t, s);
            if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
            MetalMoeSlot sa = slots_a[slot];
            float dot = ep_moe_reduce_dot_dev<FBC>(blob_a, rr_a, lut_a, l2_tg, use_tg, sa, x, ma,
                                                   group.x, t, s, 0u, 1u, r, half_base, prev_lane, lane);
            if (lane < 16u && o < ra_args.out_rows)
                sg_sum += scale_dot(dot, sc_a[sa.scales_off_elems + o], prob);
        }
    }
    if (lane < 16u) part[sg * 16u + r] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const bool write = lane < 16u && o < ra_args.out_rows;
        float res = (write && (ra_args.has_residual & 1u) != 0u) ? residual[ulong(t) * ra_args.res_row_s + o] : 0.0f;
        float sum = 0.0f;
        if (write) {
            if (split_k) {
                for (uint s = 0u; s < ma.top_k; ++s) {
                    int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
                    if (slot < 0) continue;
                    float prob = ep_moe_reduce_prob(probs, ra_args, t, s);
                    if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
                    float dot = 0.0f;
                    for (uint i = s; i < NSG; i += ma.top_k) dot += part[i * 16u + r];
                    sum += scale_dot(dot, sc_a[slots_a[slot].scales_off_elems + o], prob);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < NSG; ++i) sum += part[i * 16u + r];
            }
        }
        sum += res;
        const bool retry = write && !isfinite(sum);
        if (simd_any(retry)) {
            float wide = ep_moe_reduce_retry_dev(blob_a, rr_a, sc_a, lut_a, l2_tg, use_tg, slots_a, ids, e2s, x, probs,
                                                 res, ma, ra_args, group.x, t, r, half_base, prev_lane, o);
            if (retry) sum = wide;
        }
        if (write) y[ulong(t) * ra_args.y_row_s + o] = sum;
    }
}

template <uint NSG>
kernel void ep_moe_reduce_dev_kernel(device const uint *blob_a [[buffer(0)]],
                                     device const TileRowRate *rr_a [[buffer(1)]],
                                     device const float *sc_a [[buffer(2)]],
                                     device const uint *lut_a [[buffer(3)]],
                                     device const MetalMoeSlot *slots_a [[buffer(4)]],
                                     device const int *ids [[buffer(5)]],
                                     device const int *e2s [[buffer(6)]],
                                     device const float *x [[buffer(7)]],
                                     device const float *probs [[buffer(8)]],
                                     device const float *residual [[buffer(9)]],
                                     device float *y [[buffer(10)]],
                                     constant MetalMoeArgs &ma [[buffer(11)]],
                                     constant EpMoeReduceArgs &ra_args [[buffer(12)]],
                                     threadgroup uint4 *tgm [[threadgroup(0)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (!variable_rate && static_fine_bits == 1u) {
        ep_moe_reduce_dev_impl<NSG, kEpFbFactored1>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                    residual, y, ma, ra_args, tgm, group, sg, lane);
    } else if (!variable_rate && (static_fine_bits == 2u || static_fine_bits == 3u)) {
        ep_moe_reduce_dev_impl<NSG, kEpFbFactored>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                                   residual, y, ma, ra_args, tgm, group, sg, lane);
    } else {
        ep_moe_reduce_dev_impl<NSG, kEpFbAny>(blob_a, rr_a, sc_a, lut_a, slots_a, ids, e2s, x, probs,
                                              residual, y, ma, ra_args, tgm, group, sg, lane);
    }
}

typedef decltype(ep_moe_reduce_dev_kernel<8u>) ep_moe_reduce_dev_fn_t;
template [[host_name("ep_moe_reduce_dev_s8")]] kernel ep_moe_reduce_dev_fn_t ep_moe_reduce_dev_kernel<8u>;
template [[host_name("ep_moe_reduce_dev_s16")]] kernel ep_moe_reduce_dev_fn_t ep_moe_reduce_dev_kernel<16u>;

// Lightweight weighted-sum + residual reduction over prefill Grouped Tensor MoE slot outputs [n_pairs, out_rows],
// with residual added last and automatic SIMD wide-float retry if any intermediate slot product overflowed FP32.
kernel void ep_moe_weighted_sum_slots(device const float *y_slots [[buffer(0)]],
                                      device const int *ids [[buffer(1)]],
                                      device const int *e2s [[buffer(2)]],
                                      device const float *probs [[buffer(3)]],
                                      device const float *residual [[buffer(4)]],
                                      device float *y [[buffer(5)]],
                                      constant MetalMoeArgs &ma [[buffer(6)]],
                                      constant EpMoeReduceArgs &ra [[buffer(7)]],
                                      device const uint *blob_a [[buffer(8)]],
                                      device const TileRowRate *rr_a [[buffer(9)]],
                                      device const float *sc_a [[buffer(10)]],
                                      device const uint *lut_a [[buffer(11)]],
                                      device const MetalMoeSlot *slots_a [[buffer(12)]],
                                      device const float *x [[buffer(13)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint t = 8u * group.y + sg;
    const bool valid_tok = (ulong(t) * ma.top_k < ma.n_pairs);
    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint o = 16u * group.x + r;
    const bool write = valid_tok && (lane < 16u) && (o < ra.out_rows);
    float res = (write && (ra.has_residual & 1u) != 0u) ? residual[ulong(t) * ra.res_row_s + o] : 0.0f;
    float sum = 0.0f;
    if (write) {
        ulong p_base = ulong(t) * ma.top_k;
        for (uint s = 0u; s < ma.top_k; ++s) {
            int slot = ep_resolve_slot(ep_load_raw_id(ids, ma, t, s), e2s, ma, slots_a, slots_a, false);
            if (slot < 0) continue;
            float prob = ep_moe_reduce_prob(probs, ra, t, s);
            if ((as_type<uint>(prob) & 0x7FFFFFFFu) == 0u) continue;
            sum = fma(y_slots[(p_base + s) * ulong(ra.out_rows) + o], prob, sum);
        }
        sum += res;
    }
    const bool retry = write && !isfinite(sum);
    if (simd_any(retry)) {
        float wide = ep_moe_reduce_retry_dev(blob_a, rr_a, sc_a, lut_a, nullptr, false,
                                             slots_a, ids, e2s, x, probs, res, ma, ra,
                                             group.x, t, r, half_base, prev_lane, o);
        if (retry) sum = wide;
    }
    if (write) y[ulong(t) * ra.y_row_s + o] = sum;
}

// Grouped MoE simdgroup MMA + epilogue over sorted 32-pair tiles (shared routing and x_sorted_f16).
kernel void ep_moe_grouped_mma(device const uint *blob_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                               device const float *sc_a [[buffer(2)]], device const uint *lut_a [[buffer(3)]],
                               device const MetalMoeSlot *slots_a [[buffer(4)]],
                               device const uint *blob_b [[buffer(5)]], device const TileRowRate *rr_b [[buffer(6)]],
                               device const float *sc_b [[buffer(7)]], device const uint *lut_b [[buffer(8)]],
                               device const MetalMoeSlot *slots_b [[buffer(9)]],
                               device const MetalMoeTile *m_tiles [[buffer(10)]], device const uint *totals [[buffer(11)]],
                               device const uint *sorted_pair [[buffer(12)]], device const half *x_sorted_f16 [[buffer(13)]],
                               device const float *x_scales [[buffer(14)]], device const int *ids [[buffer(15)]],
                               device const float *bias [[buffer(16)]], device const float *gbias [[buffer(17)]],
                               device float *y [[buffer(18)]],
                               constant MetalMoeArgs &ma [[buffer(19)]], constant EpMoeArgs &ep [[buffer(20)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    const bool glu = ep.mode != 0u;
    const bool own_b = glu && (ep.b_lut_same == 0u);
    MetalMoeSlot sa = slots_a[mt.slot];
    MetalMoeSlot sb = glu ? slots_b[mt.slot] : sa;
    uint rows_per_tg = glu ? 32u : 64u;
    if (group.x * rows_per_tg >= ep.out_rows || mt.m_len == 0u) return;

    threadgroup uint4 *tab_a = (threadgroup uint4 *)smem;
    threadgroup uint4 *tab_b = (threadgroup uint4 *)(smem + 4096u);
    threadgroup half *W_sm = (threadgroup half *)(smem + 8192u);
    threadgroup half *X_sm = (threadgroup half *)(smem + 8192u + 5120u);
    uint tid = 32u * sg + lane;
    device const void *la_raw = advance_lut_pool_dev(lut_a, sa.lut_half2_off_elems);
    for (uint i = tid; i <= ep_lmask(sa.lut_mask) / 4u; i += 128u) tab_a[i] = load_lut_h2x4_dev(la_raw, i);
    if (own_b) {
        device const void *lb_raw = advance_lut_pool_dev(lut_b, sb.lut_half2_off_elems);
        for (uint i = tid; i <= ep_lmask(sb.lut_mask) / 4u; i += 128u) tab_b[i] = load_lut_h2x4_dev(lb_raw, i);
    }

    const bool use_b = glu && (sg >= 2u);
    MetalMoeSlot sl = use_b ? sb : sa;
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ep.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ep.b_tr_off : ep.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *blob = use_b ? blob_b : blob_a;
    threadgroup const uint *lut_tg = (threadgroup const uint *)((use_b && own_b) ? tab_b : tab_a);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = rr[sl.row_rates_off_elems + tr];
        nc = ep_nc(sl.is_var ? row.nc : sl.nc);
        fb = ep_fb(sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint pc = sa.pc;
    uint k_tiles = pc / 16u;
    device const uint *tile_base = blob + sl.payload_off_words + (valid_tr ? row.word_offset : 0ull);
    threadgroup uint *w_tg_u32 = (threadgroup uint *)(W_sm + (16u * sg + r) * 40u + half_id * 16u);

    for (uint k0 = 0u; k0 < k_tiles; k0 += 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k = k0 + half_id;
        if (valid_tr && k < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(k) * stride_words, r, half_base, prev_lane,
                                   nc, fb, row.fine_delta, rp, lut_tg, ep_lshift(sl.lut_shift), ep_lmask(sl.lut_mask), w_tg_u32);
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
            half4 hv = (xm < mt.m_len && kg < pc)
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
                for (uint ni = 0u; ni < 4u; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    threadgroup uint *tg_pairs = (threadgroup uint *)(smem + 8192u);
    threadgroup float *tg_xsc = (threadgroup float *)(smem + 8192u + 128u);
    threadgroup int *tg_raw = (threadgroup int *)(smem + 8192u + 256u);
    if (tid < mt.m_len) {
        uint pp = sorted_pair[mt.pos_start + tid];
        tg_pairs[tid] = pp;
        tg_xsc[tid] = x_scales[mt.pos_start + tid];
        tg_raw[tid] = ep_load_raw_id(ids, ma, pp / ma.top_k, pp % ma.top_k);
    }
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], C_sm + (16u * sg_m + 8u * mi) * 64u + (32u * sg_n + 8u * ni),
                            64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cols_out = glu ? 32u : 64u;
    uint total = mt.m_len * cols_out;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint m = idx / cols_out;
        uint j = idx - m * cols_out;
        uint o = group.x * cols_out + j;
        if (o >= ep.out_rows) continue;
        uint pp = tg_pairs[m];
        uint t = pp / ma.top_k;
        uint s = pp % ma.top_k;
        int raw_id = tg_raw[m];
        float xs = tg_xsc[m];
        float u = scale_dot(C_sm[m * 64u + j], sc_a[sa.scales_off_elems + 16u * ep.a_tr_off + o], xs) +
                  ep_bias_moe(bias, ep.bias_kind, ep.bias_row_s, ep.bias_tok_s, t, s, raw_id, o);
        float val = u;
        if (glu) {
            float g = scale_dot(C_sm[m * 64u + 32u + j], sc_b[sb.scales_off_elems + 16u * ep.b_tr_off + o], xs) +
                      ep_bias_moe(gbias, ep.gbias_kind, ep.gbias_row_s, ep.gbias_tok_s, t, s, raw_id, o);
            val = ep_glu(ep.glu_op, g, u, ep.glu_alpha, ep.glu_limit);
        }
        ep_moe_y_row(y, ma, t, s)[o] = val;
    }
}

// General-path dense epilogue: y[m, r] = glu(g + gate_bias, u + bias) or u + bias.
kernel void ep_apply_dense(device const float *src_u [[buffer(0)]], device const float *src_g [[buffer(1)]],
                           device const float *bias [[buffer(2)]], device const float *gbias [[buffer(3)]],
                           device float *y [[buffer(4)]], constant EpApplyArgs &aa [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint r = gid.x;
    uint m = gid.y;
    if (r >= aa.out_rows || m >= aa.n_rows) return;
    float src_val = src_u[ulong(m) * aa.ld_u + aa.u_off + r];
    float b_val = ep_bias_dense(bias, aa.bias_kind, aa.bias_row_s, m, r);
    float val = (aa.has_g == 2u) ? ep_glu(aa.glu_op, src_val, b_val, aa.glu_alpha, aa.glu_limit) : (src_val + b_val);
    if (aa.has_g == 1u) {
        float g = src_g[ulong(m) * aa.ld_g + aa.g_off + r] + ep_bias_dense(gbias, aa.gbias_kind, aa.gbias_row_s, m, r);
        val = ep_glu(aa.glu_op, g, val, aa.glu_alpha, aa.glu_limit);
    }
    y[ulong(m) * aa.ld_y + r] = val;
}

// General-path MoE epilogue over routed pairs (layout-agnostic uint8_t slot_valid[n_slots]:
// works identically for trellis-trellis, PT-PT, and mixed trellis+PT dual-GLU).
kernel void ep_apply_moe(device const float *src_u [[buffer(0)]], device const float *src_g [[buffer(1)]],
                         device const float *bias [[buffer(2)]], device const float *gbias [[buffer(3)]],
                         device float *y [[buffer(4)]], constant EpApplyArgs &aa [[buffer(5)]],
                         device const int *ids [[buffer(6)]], device const int *e2s [[buffer(7)]],
                         device const uchar *slot_valid [[buffer(8)]], constant MetalMoeArgs &ma [[buffer(9)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint r = gid.x;
    uint p = gid.y;
    if (r >= aa.out_rows || p >= aa.n_rows) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int raw_id = ep_load_raw_id(ids, ma, t, s);
    int slot = raw_id;
    if (ma.n_logical_experts != 0u) {
        if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) slot = -1;
        else slot = e2s[raw_id];
    }
    if (slot < 0 || uint(slot) >= ma.n_slots || slot_valid[slot] == 0u) slot = -1;
    device float *y_dst = ep_moe_y_row(y, ma, t, s);
    if (slot < 0) {
        if (aa.skip_missing == 0u) y_dst[r] = 0.0f;
        return;
    }
    float u_base = (aa.u_from_y != 0u) ? y_dst[r] : src_u[ulong(p) * aa.ld_u + aa.u_off + r];
    float u = u_base + ep_bias_moe(bias, aa.bias_kind, aa.bias_row_s, aa.bias_tok_s, t, s, raw_id, r);
    float val = u;
    if (aa.has_g != 0u) {
        float g = src_g[ulong(p) * aa.ld_g + aa.g_off + r] +
                  ep_bias_moe(gbias, aa.gbias_kind, aa.gbias_row_s, aa.gbias_tok_s, t, s, raw_id, r);
        val = ep_glu(aa.glu_op, g, u, aa.glu_alpha, aa.glu_limit);
    }
    y_dst[r] = val;
}

inline float4 ep_fwht_load_vec(device const float *src, device const uchar *signs, uint blk_off, uint signs_off,
                               uint out_rows, uint lane, bool do_rot) {
    uint index = blk_off + lane;
    if (do_rot) {
        float4 v(src[index], src[index + 32u], src[index + 64u], src[index + 96u]);
        return fwht128_step_f32(v, lane) * load_fwht128_signs(signs, signs_off + blk_off, lane);
    }
    float4 v(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint r = index + 32u * j;
        if (r < out_rows) v[j] = src[r];
    }
    return v;
}

// Fused FWHT128_out + epilogue for dense layers (supports residual/bias add and dual or 128-aligned packed GLU).
kernel void ep_fwht_post_apply_dense(device const float *y_rot_u [[buffer(0)]],
                                     device const float *y_rot_g [[buffer(1)]],
                                     device const uchar *signs_u [[buffer(2)]],
                                     device const uchar *signs_g [[buffer(3)]],
                                     device const float *bias    [[buffer(4)]],
                                     device const float *gbias   [[buffer(5)]],
                                     device float *y             [[buffer(6)]],
                                     constant EpFwhtApplyArgs &aa [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint m = group.y * 8u + sg;
    if (m >= aa.n_rows) return;
    uint blk_off = group.x * 128u;
    uint index = blk_off + lane;
    float4 u = ep_fwht_load_vec(y_rot_u + ulong(m) * aa.ld_u + aa.u_off, signs_u, blk_off, aa.u_off,
                                aa.out_rows, lane, aa.rot_u != 0u);
    float4 g(0.0f);
    if (aa.has_g == 1u) {
        g = ep_fwht_load_vec(y_rot_g + ulong(m) * aa.ld_g + aa.g_off, signs_g, blk_off, aa.g_off,
                             aa.out_rows, lane, aa.rot_g != 0u);
    }
    device float *y_dst = y + ulong(m) * aa.ld_y;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint r = index + 32u * j;
        if (r < aa.out_rows) {
            float b_val = ep_bias_dense(bias, aa.bias_kind, aa.bias_row_s, m, r);
            float val = (aa.has_g == 2u) ? ep_glu(aa.glu_op, u[j], b_val, aa.glu_alpha, aa.glu_limit)
                                         : (u[j] + b_val);
            if (aa.has_g == 1u) {
                float gv = g[j] + ep_bias_dense(gbias, aa.gbias_kind, aa.gbias_row_s, m, r);
                val = ep_glu(aa.glu_op, gv, val, aa.glu_alpha, aa.glu_limit);
            }
            y_dst[r] = val;
        }
    }
}

inline void ep_fwht_post_apply_moe_impl(bool is_sorted,
                                        device const float *y_rot_u, device const float *y_rot_g,
                                        device const uchar *signs_a_base, device const uchar *signs_b_base,
                                        device const MetalMoeSlot *slots_a, device const MetalMoeSlot *slots_b,
                                        device const int *ids, device const int *e2s,
                                        device const uint *sorted_pair, device const uint *totals,
                                        device const float *bias, device const float *gbias,
                                        device float *y, constant EpFwhtApplyArgs &aa, constant MetalMoeArgs &ma,
                                        uint2 group, uint sg, uint lane) {
    uint row_idx = group.y * 8u + sg;
    uint p = 0u;
    if (is_sorted) {
        if (row_idx >= totals[1]) return;
        p = sorted_pair[row_idx];
    } else {
        if (row_idx >= ma.n_pairs) return;
        p = row_idx;
    }
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int raw_id = ep_load_raw_id(ids, ma, t, s);
    int slot = ep_resolve_slot(raw_id, e2s, ma, slots_a, slots_b, aa.dual != 0u);
    uint blk_off = group.x * 128u;
    uint index = blk_off + lane;
    device float *y_dst = ep_moe_y_row(y, ma, t, s);
    if (slot < 0) {
        if (!is_sorted && aa.skip_missing == 0u) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint r = index + 32u * j;
                if (r < aa.out_rows) y_dst[r] = 0.0f;
            }
        }
        return;
    }
    MetalMoeSlot sla = slots_a[slot];
    float4 u = ep_fwht_load_vec(y_rot_u + ulong(row_idx) * aa.ld_u + aa.u_off,
                                signs_a_base + sla.signs_out_off_bytes, blk_off, aa.u_off,
                                aa.out_rows, lane, (sla.flags & 2u) != 0u);
    float4 g(0.0f);
    if (aa.has_g != 0u) {
        MetalMoeSlot slb = (aa.dual != 0u) ? slots_b[slot] : sla;
        device const uchar *sb_base = (aa.dual != 0u) ? signs_b_base : signs_a_base;
        g = ep_fwht_load_vec(y_rot_g + ulong(row_idx) * aa.ld_g + aa.g_off,
                             sb_base + slb.signs_out_off_bytes, blk_off, aa.g_off,
                             aa.out_rows, lane, (slb.flags & 2u) != 0u);
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint r = index + 32u * j;
        if (r < aa.out_rows) {
            float uv = u[j] + ep_bias_moe(bias, aa.bias_kind, aa.bias_row_s, aa.bias_tok_s, t, s, raw_id, r);
            float val = uv;
            if (aa.has_g != 0u) {
                float gv = g[j] + ep_bias_moe(gbias, aa.gbias_kind, aa.gbias_row_s, aa.gbias_tok_s, t, s, raw_id, r);
                val = ep_glu(aa.glu_op, gv, uv, aa.glu_alpha, aa.glu_limit);
            }
            y_dst[r] = val;
        }
    }
}

kernel void ep_moe_intersect_dual_slots(device const MetalMoeSlot *slots_a [[buffer(0)]],
                                          device const MetalMoeSlot *slots_b [[buffer(1)]],
                                          device MetalMoeSlot *slots_out [[buffer(2)]],
                                          constant uint &n_slots [[buffer(3)]],
                                          uint gid [[thread_position_in_grid]]) {
    if (gid >= n_slots) return;
    MetalMoeSlot sl = slots_a[gid];
    if (slots_b[gid].valid == 0u) sl.valid = 0u;
    slots_out[gid] = sl;
}

// Layout-agnostic dual-slot validity intersection (works for trellis-trellis, PT-PT, and mixed trellis+PT).
kernel void ep_moe_intersect_dual_valid(device const uchar *valid_a [[buffer(0)]],
                                        device const uchar *valid_b [[buffer(1)]],
                                        device uchar *valid_out [[buffer(2)]],
                                        constant uint &n_slots [[buffer(3)]],
                                        uint gid [[thread_position_in_grid]]) {
    if (gid >= n_slots) return;
    valid_out[gid] = (valid_a[gid] != 0u && valid_b[gid] != 0u) ? 1u : 0u;
}

kernel void ep_fwht_post_apply_moe_sorted(device const float *y_rot_u [[buffer(0)]],
                                          device const float *y_rot_g [[buffer(1)]],
                                          device const uchar *signs_a_base [[buffer(2)]],
                                          device const uchar *signs_b_base [[buffer(3)]],
                                          device const MetalMoeSlot *slots_a [[buffer(4)]],
                                          device const MetalMoeSlot *slots_b [[buffer(5)]],
                                          device const int *ids [[buffer(6)]],
                                          device const int *e2s [[buffer(7)]],
                                          device const uint *sorted_pair [[buffer(8)]],
                                          device const uint *totals [[buffer(9)]],
                                          device const float *bias [[buffer(10)]],
                                          device const float *gbias [[buffer(11)]],
                                          device float *y [[buffer(12)]],
                                          constant EpFwhtApplyArgs &aa [[buffer(13)]],
                                          constant MetalMoeArgs &ma [[buffer(14)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    ep_fwht_post_apply_moe_impl(true, y_rot_u, y_rot_g, signs_a_base, signs_b_base, slots_a, slots_b,
                                ids, e2s, sorted_pair, totals, bias, gbias, y, aa, ma, group, sg, lane);
}

kernel void ep_fwht_post_apply_moe_pairs(device const float *y_rot_u [[buffer(0)]],
                                         device const float *y_rot_g [[buffer(1)]],
                                         device const uchar *signs_a_base [[buffer(2)]],
                                         device const uchar *signs_b_base [[buffer(3)]],
                                         device const MetalMoeSlot *slots_a [[buffer(4)]],
                                         device const MetalMoeSlot *slots_b [[buffer(5)]],
                                         device const int *ids [[buffer(6)]],
                                         device const int *e2s [[buffer(7)]],
                                         device const uint *sorted_pair [[buffer(8)]],
                                         device const uint *totals [[buffer(9)]],
                                         device const float *bias [[buffer(10)]],
                                         device const float *gbias [[buffer(11)]],
                                         device float *y [[buffer(12)]],
                                         constant EpFwhtApplyArgs &aa [[buffer(13)]],
                                         constant MetalMoeArgs &ma [[buffer(14)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    ep_fwht_post_apply_moe_impl(false, y_rot_u, y_rot_g, signs_a_base, signs_b_base, slots_a, slots_b,
                                ids, e2s, sorted_pair, totals, bias, gbias, y, aa, ma, group, sg, lane);
}
)FTQ";

constexpr char ep_shader_tensor[] = R"FTQ(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <int TK_DESC>
inline void ep_dense_tensor_run(device const uint *tile_base, uint stride_words, bool valid_tr, float delta,
                                uint nc, uint fb, thread const RingRowPlan &rp, threadgroup const uint *lut_tg,
                                uint lshift, uint lmask, threadgroup half *W_sm0, threadgroup half *W_sm1,
                                device half *x_ptr, uint pc, uint valid_m, uint k_tiles,
                                uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                                threadgroup float *C_sm) {
    matmul2d<matmul2d_descriptor(64, 64, TK_DESC, false, true, true,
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
                                   nc, fb, delta, rp, lut_tg, lshift, lmask, w_tg0);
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
                                       nc, fb, delta, rp, lut_tg, lshift, lmask, w_tg_next);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 8u; ++p) w_tg_next[p] = 0u;
            }
        }
        uint k_rem = (TK_DESC == 32) ? 32u : min(32u, pc - k0 * 16u);
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(int(k_rem), int(valid_m)), array<int, 2>({1, int(pc)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(int(k_rem), 64), array<int, 2>({1, 32}));
        mm.run(tX, tW, cT);
        if (next_k0 < k_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Metal 4 matmul2d dense GEMM + epilogue: TM=64 x TN=64 x TK=32, 128 threads (4 SGs).
// GLU mode splits the 64 W rows into 32 up rows (SG0-1) and the matching 32 gate rows (SG2-3).
kernel void ep_gemm_tensor(device const uint *pay_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                           device const uint4 *lut_a [[buffer(2)]], device const float *sc_a [[buffer(3)]],
                           device const uint *pay_b [[buffer(4)]], device const TileRowRate *rr_b [[buffer(5)]],
                           device const uint4 *lut_b [[buffer(6)]], device const float *sc_b [[buffer(7)]],
                           device const half *x_f16 [[buffer(8)]], device const float *x_scales [[buffer(9)]],
                           device const float *bias [[buffer(10)]], device const float *gbias [[buffer(11)]],
                           device float *y [[buffer(12)]], constant EpDenseArgs &ea [[buffer(13)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    threadgroup uint4 *tab_a = (threadgroup uint4 *)smem;
    threadgroup uint4 *tab_b = (threadgroup uint4 *)(smem + 4096u);
    threadgroup half *W_sm0 = (threadgroup half *)(smem + 8192u);
    threadgroup half *W_sm1 = (threadgroup half *)(smem + 12288u);

    uint m_base = group.y * 64u;
    if (m_base >= ea.batch) return;
    const bool glu = ea.mode == 1u;
    const bool own_b = glu && (ea.b_lut_same == 0u);
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= ep_lmask(ea.a_lmask) / 4u; i += 128u) tab_a[i] = load_lut_h2x4_dev(lut_a, i);
    if (own_b) {
        for (uint i = tid; i <= ep_lmask(ea.b_lmask) / 4u; i += 128u) tab_b[i] = load_lut_h2x4_dev(lut_b, i);
    }

    uint valid_m = min(64u, ea.batch - m_base);
    const bool use_b = glu && (sg >= 2u);
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ea.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ea.b_tr_off : ea.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *pay = use_b ? pay_b : pay_a;
    threadgroup const uint *lut_tg = (threadgroup const uint *)((use_b && own_b) ? tab_b : tab_a);
    uint lshift = ep_lshift(use_b ? ea.b_lshift : ea.a_lshift);
    uint lmask = ep_lmask(use_b ? ea.b_lmask : ea.a_lmask);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row{};
    // Keep static rates constant across the tail-row guard so the compiler can specialize the unpack loop.
    uint nc = ep_nc(0u), fb = ep_fb(0u), stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = rr[tr];
        nc = ep_nc(row.nc);
        fb = ep_fb(row.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = ea.pc;
    uint k_tiles = ea.a_k_tiles;
    device const uint *tile_base = pay + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * pc);
    threadgroup float *C_sm = (threadgroup float *)smem;
    if ((k_tiles & 1u) == 0u) {
        ep_dense_tensor_run<32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                W_sm0, W_sm1, x_ptr, pc, valid_m, k_tiles, sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        ep_dense_tensor_run<static_cast<int>(dynamic_extent)>(
            tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
            W_sm0, W_sm1, x_ptr, pc, valid_m, k_tiles, sg, r, half_id, half_base, prev_lane, C_sm);
    }

    if (!glu) {
        uint total = valid_m * 64u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint m = idx >> 6u;
            uint o = group.x * 64u + (idx & 63u);
            uint mg = m_base + m;
            if (o < ea.out_rows) {
                float a_val = scale_dot(C_sm[idx], sc_a[16u * ea.a_tr_off + o], x_scales[mg]);
                float b_val = ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                y[ulong(mg) * ea.ld_y + o] = ep_dense_single_out(a_val, b_val, ea.mode, ea.glu_op, ea.glu_alpha,
                                                                 ea.glu_limit);
            }
        }
    } else {
        uint total = valid_m * 32u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint m = idx >> 5u;
            uint j = idx & 31u;
            uint o = group.x * 32u + j;
            uint mg = m_base + m;
            if (o < ea.out_rows) {
                float xs = x_scales[mg];
                float u = scale_dot(C_sm[m * 64u + j], sc_a[16u * ea.a_tr_off + o], xs) +
                          ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                float g = scale_dot(C_sm[m * 64u + 32u + j], sc_b[16u * ea.b_tr_off + o], xs) +
                          ep_bias_dense(gbias, ea.gbias_kind, ea.gbias_row_s, mg, o);
                y[ulong(mg) * ea.ld_y + o] = ep_glu(ea.glu_op, g, u, ea.glu_alpha, ea.glu_limit);
            }
        }
    }
}

// Per-SG tile-row decode state for the double-buffered matmul2d main loop (16 W rows per SG, 2 tiles per K step).
struct EpTileDecoder {
    device const uint *tile_base;
    uint stride_words, r, half_base, prev_lane, nc, fb, lshift, lmask, half_id, sg;
    float delta;
    RingRowPlan rp;
    threadgroup const uint *lut_tg;
    bool valid_tr;
};

inline void ep_decode_stage(thread const EpTileDecoder &d, uint k, uint k_tiles, threadgroup half *w_buf) {
    threadgroup uint *w_tg = (threadgroup uint *)(w_buf + (16u * d.sg + d.r) * 32u + d.half_id * 16u);
    if (d.valid_tr && k < k_tiles) {
        decode_tile_to_half_sm(d.tile_base + ulong(k) * d.stride_words, d.r, d.half_base, d.prev_lane, d.nc, d.fb,
                               d.delta, d.rp, d.lut_tg, d.lshift, d.lmask, w_tg);
    } else {
        #pragma unroll
        for (uint p = 0u; p < 8u; ++p) w_tg[p] = 0u;
    }
}

// Grouped MoE main loop: C[m_len, 64] = X[m_len, pc] * W[64, pc]^T with a TM-row matmul2d (TM = 16 or 32) and
// double-buffered W decode; stores C to C_sm (row stride 64). The caller must barrier before reading C_sm.
template <int TM, int TK_DESC>
inline void ep_moe_tensor_run(thread const EpTileDecoder &d, device half *x_ptr, uint ld_x, int m_len, uint pc,
                              uint k_tiles, threadgroup half *W_sm0, threadgroup half *W_sm1,
                              threadgroup float *C_sm) {
    matmul2d<matmul2d_descriptor(TM, 64, TK_DESC, false, true, true,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), m_len), array<int, 2>({1, int(ld_x)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        ep_decode_stage(d, d.half_id, k_tiles, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup half *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) ep_decode_stage(d, next_k0 + d.half_id, k_tiles, (buf == 0u) ? W_sm1 : W_sm0);
        uint k_rem = (TK_DESC == 32) ? 32u : min(32u, pc - k0 * 16u);
        auto tW = tensor(w_cur, dextents<int32_t, 2>(int(k_rem), 64), array<int, 2>({1, 32}));
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(int(k_rem), m_len), array<int, 2>({1, int(ld_x)}));
        mm.run(tX, tW, cT);
        if (next_k0 < k_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, m_len), array<int, 2>({1, 64}));
    cT.store(tC);
}

// Grouped MoE matmul2d + epilogue over sorted 32-pair tiles: one 16 x 64 (m_len <= 16) or 32 x 64 matmul2d
// per K step.
kernel void ep_moe_grouped_tensor(device const uint *blob_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                                  device const float *sc_a [[buffer(2)]], device const uint *lut_a [[buffer(3)]],
                                  device const MetalMoeSlot *slots_a [[buffer(4)]],
                                  device const uint *blob_b [[buffer(5)]], device const TileRowRate *rr_b [[buffer(6)]],
                                  device const float *sc_b [[buffer(7)]], device const uint *lut_b [[buffer(8)]],
                                  device const MetalMoeSlot *slots_b [[buffer(9)]],
                                  device const MetalMoeTile *m_tiles [[buffer(10)]], device const uint *totals [[buffer(11)]],
                                  device const uint *sorted_pair [[buffer(12)]], device const half *x_sorted_f16 [[buffer(13)]],
                                  device const float *x_scales [[buffer(14)]], device const int *ids [[buffer(15)]],
                                  device const float *bias [[buffer(16)]], device const float *gbias [[buffer(17)]],
                                  device float *y [[buffer(18)]],
                                  constant MetalMoeArgs &ma [[buffer(19)]], constant EpMoeArgs &ep [[buffer(20)]],
                                  threadgroup uchar *smem [[threadgroup(0)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // Host-sized threadgroup memory: tab_a (4 KB) | tab_b (4 KB, own_b only) | W_sm0 | W_sm1 (4 KB each);
    // the epilogue reuses bytes [0, 8192) for C_sm and [8192, 8704) for the per-pair tables.
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    const bool glu = ep.mode != 0u;
    const bool own_b = glu && (ep.b_lut_same == 0u);
    MetalMoeSlot sa = slots_a[mt.slot];
    MetalMoeSlot sb = glu ? slots_b[mt.slot] : sa;
    uint rows_per_tg = glu ? 32u : 64u;
    if (group.x * rows_per_tg >= ep.out_rows || mt.m_len == 0u) return;

    threadgroup uint4 *tab_a = (threadgroup uint4 *)smem;
    threadgroup uint4 *tab_b = (threadgroup uint4 *)(smem + 4096u);
    threadgroup half *W_sm0 = (threadgroup half *)(smem + (own_b ? 8192u : 4096u));
    threadgroup half *W_sm1 = W_sm0 + 2048u;
    uint tid = 32u * sg + lane;
    device const void *la_raw = advance_lut_pool_dev(lut_a, sa.lut_half2_off_elems);
    for (uint i = tid; i <= ep_lmask(sa.lut_mask) / 4u; i += 128u) tab_a[i] = load_lut_h2x4_dev(la_raw, i);
    if (own_b) {
        device const void *lb_raw = advance_lut_pool_dev(lut_b, sb.lut_half2_off_elems);
        for (uint i = tid; i <= ep_lmask(sb.lut_mask) / 4u; i += 128u) tab_b[i] = load_lut_h2x4_dev(lb_raw, i);
    }

    const bool use_b = glu && (sg >= 2u);
    MetalMoeSlot sl = use_b ? sb : sa;
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ep.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ep.b_tr_off : ep.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *blob = use_b ? blob_b : blob_a;
    threadgroup const uint *lut_tg = (threadgroup const uint *)((use_b && own_b) ? tab_b : tab_a);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row{};
    // Keep static rates constant across the tail-row guard so the compiler can specialize the unpack loop.
    uint nc = ep_nc(0u), fb = ep_fb(0u), stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = rr[sl.row_rates_off_elems + tr];
        nc = ep_nc(sl.is_var ? row.nc : sl.nc);
        fb = ep_fb(sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = sa.pc;
    uint k_tiles = pc / 16u;
    device const uint *tile_base = blob + sl.payload_off_words + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    EpTileDecoder dec;
    dec.tile_base = tile_base;
    dec.stride_words = stride_words;
    dec.r = r;
    dec.half_base = half_base;
    dec.prev_lane = prev_lane;
    dec.nc = nc;
    dec.fb = fb;
    dec.lshift = ep_lshift(sl.lut_shift);
    dec.lmask = ep_lmask(sl.lut_mask);
    dec.half_id = half_id;
    dec.sg = sg;
    dec.delta = row.fine_delta;
    dec.rp = rp;
    dec.lut_tg = lut_tg;
    dec.valid_tr = valid_tr;
    threadgroup float *C_sm = (threadgroup float *)smem;
    if ((k_tiles & 1u) == 0u) {
        if (mt.m_len > 32u) {
            ep_moe_tensor_run<64, 32>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
        } else if (mt.m_len > 16u) {
            ep_moe_tensor_run<32, 32>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
        } else {
            ep_moe_tensor_run<16, 32>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
        }
    } else {
        constexpr int DYN = static_cast<int>(dynamic_extent);
        if (mt.m_len > 32u) {
            ep_moe_tensor_run<64, DYN>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
        } else if (mt.m_len > 16u) {
            ep_moe_tensor_run<32, DYN>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
        } else {
            ep_moe_tensor_run<16, DYN>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cshift = glu ? 5u : 6u; /* cols_out = 32 (GLU) or 64 */
    const uint cols_out = 1u << cshift;
    uint total = mt.m_len << cshift;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint m = idx >> cshift;
        uint j = idx & (cols_out - 1u);
        uint o = group.x * cols_out + j;
        if (o >= ep.out_rows) continue;
        uint pos = mt.pos_start + m;
        uint pp = sorted_pair[pos];
        uint t = pp / ma.top_k;
        uint s = pp - t * ma.top_k;
        int raw_id = ep_load_raw_id(ids, ma, t, s);
        float xs = x_scales[pos];
        float u = scale_dot(C_sm[m * 64u + j], sc_a[sa.scales_off_elems + 16u * ep.a_tr_off + o], xs) +
                  ep_bias_moe(bias, ep.bias_kind, ep.bias_row_s, ep.bias_tok_s, t, s, raw_id, o);
        float val = u;
        if (glu) {
            float g = scale_dot(C_sm[m * 64u + 32u + j], sc_b[sb.scales_off_elems + 16u * ep.b_tr_off + o], xs) +
                      ep_bias_moe(gbias, ep.gbias_kind, ep.gbias_row_s, ep.gbias_tok_s, t, s, raw_id, o);
            val = ep_glu(ep.glu_op, g, u, ep.glu_alpha, ep.glu_limit);
        }
        ep_moe_y_row(y, ma, t, s)[o] = val;
    }
}

struct EpTileDecoderI8 {
    device const uint *tile_base;
    uint stride_words, r, half_base, prev_lane, nc, fb, lshift, lmask, half_id, sg;
    float delta;
    RingRowPlan rp;
    threadgroup const ushort *lut_tg;
    bool valid_tr;
};

inline void ep_decode_stage_i8(thread const EpTileDecoderI8 &d, uint k0, uint k_tiles, threadgroup int8_t *w_buf) {
    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint k = k0 + d.half_id + 2u * sub;
        threadgroup uint *w_tg =
            (threadgroup uint *)(w_buf + (16u * d.sg + d.r) * 64u + (d.half_id + 2u * sub) * 16u);
        if (d.valid_tr && k < k_tiles) {
            decode_tile_to_i8_sm(d.tile_base + ulong(k) * d.stride_words, d.r, d.half_base, d.prev_lane,
                                 d.nc, d.fb, d.delta, d.rp, d.lut_tg, d.lshift, d.lmask, w_tg);
        } else {
            *((threadgroup uint4 *)w_tg) = uint4(0u);
        }
    }
}

template <int TM, int TK_DESC>
inline void ep_w8a8_tensor_run_tk(thread const EpTileDecoderI8 &d, device int8_t *x_ptr, uint ld_x, int m_len, uint pc,
                                  uint k_tiles, threadgroup int8_t *W_sm0, threadgroup int8_t *W_sm1,
                                  threadgroup int32_t *C_sm) {
    matmul2d<matmul2d_descriptor(TM, 64, TK_DESC, false, true, true,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), m_len), array<int, 2>({1, int(ld_x)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), int32_t>();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        ep_decode_stage_i8(d, 0u, k_tiles, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 4u, buf ^= 1u) {
        threadgroup int8_t *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        uint next_k0 = k0 + 4u;
        if (next_k0 < k_tiles) ep_decode_stage_i8(d, next_k0, k_tiles, (buf == 0u) ? W_sm1 : W_sm0);
        int k_rem = (TK_DESC > 0) ? TK_DESC : int(min(64u, pc - k0 * 16u));
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(k_rem, m_len), array<int, 2>({1, int(ld_x)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(k_rem, 64), array<int, 2>({1, 64}));
        mm.run(tX, tW, cT);
        if (next_k0 < k_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, m_len), array<int, 2>({1, 64}));
    cT.store(tC);
}

// Metal 4 INT8 matmul2d dense GEMM + epilogue: TM=64 x TN=64 x TK=64, 128 threads (4 SGs).
kernel void ep_gemm_w8a8_tensor(device const uint *pay_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                                device const uint4 *lut_a [[buffer(2)]], device const float *sc_a [[buffer(3)]],
                                device const uint *pay_b [[buffer(4)]], device const TileRowRate *rr_b [[buffer(5)]],
                                device const uint4 *lut_b [[buffer(6)]], device const float *sc_b [[buffer(7)]],
                                device const int8_t *x_i8 [[buffer(8)]], device const float *x_scales [[buffer(9)]],
                                device const float *bias [[buffer(10)]], device const float *gbias [[buffer(11)]],
                                device float *y [[buffer(12)]], constant EpDenseArgs &ea [[buffer(13)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    threadgroup uint4 *tab_a = (threadgroup uint4 *)smem;
    threadgroup uint4 *tab_b = (threadgroup uint4 *)(smem + 2048u);
    threadgroup int8_t *W_sm0 = (threadgroup int8_t *)(smem + 4096u);
    threadgroup int8_t *W_sm1 = (threadgroup int8_t *)(smem + 8192u);

    uint m_base = group.y * 64u;
    if (m_base >= ea.batch) return;
    const bool glu = ea.mode == 1u;
    const bool own_b = glu && (ea.b_lut_same == 0u);
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= ep_lmask(ea.a_lmask) / 8u; i += 128u) tab_a[i] = lut_a[i];
    if (own_b) {
        for (uint i = tid; i <= ep_lmask(ea.b_lmask) / 8u; i += 128u) tab_b[i] = lut_b[i];
    }

    uint valid_m = min(64u, ea.batch - m_base);
    const bool use_b = glu && (sg >= 2u);
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ea.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ea.b_tr_off : ea.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *pay = use_b ? pay_b : pay_a;
    threadgroup const ushort *lut_tg = (threadgroup const ushort *)((use_b && own_b) ? tab_b : tab_a);
    uint lshift = ep_lshift(use_b ? ea.b_lshift : ea.a_lshift);
    uint lmask = ep_lmask(use_b ? ea.b_lmask : ea.a_lmask);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = rr[tr];
        nc = ep_nc(row.nc);
        fb = ep_fb(row.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = ea.pc;
    uint k_tiles = ea.a_k_tiles;
    device const uint *tile_base = pay + (valid_tr ? row.word_offset : 0ull);
    device int8_t *x_ptr = (device int8_t *)(x_i8 + ulong(m_base) * pc);
    EpTileDecoderI8 dec{tile_base, stride_words, r, half_base, prev_lane, nc, fb, lshift, lmask, half_id, sg,
                        row.fine_delta, rp, lut_tg, valid_tr};

    threadgroup int32_t *C_sm = (threadgroup int32_t *)smem;
    if ((k_tiles & 3u) == 0u) {
        ep_w8a8_tensor_run_tk<64, 64>(dec, x_ptr, pc, int(valid_m), pc, k_tiles, W_sm0, W_sm1, C_sm);
    } else {
        ep_w8a8_tensor_run_tk<64, static_cast<int>(dynamic_extent)>(
            dec, x_ptr, pc, int(valid_m), pc, k_tiles, W_sm0, W_sm1, C_sm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!glu) {
        uint total = valid_m * 64u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint m = idx >> 6u;
            uint o = group.x * 64u + (idx & 63u);
            uint mg = m_base + m;
            if (o < ea.out_rows) {
                float b = ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                float val = scale_w8a8_dot(C_sm[idx], sc_a[16u * ea.a_tr_off + o], x_scales[mg]);
                y[ulong(mg) * ea.ld_y + o] = (ea.mode == 2u)
                                                 ? ep_glu(ea.glu_op, val, b, ea.glu_alpha, ea.glu_limit)
                                                 : ((b != 0.0f) ? (val + b) : val);
            }
        }
    } else {
        uint total = valid_m * 32u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint m = idx >> 5u;
            uint j = idx & 31u;
            uint o = group.x * 32u + j;
            uint mg = m_base + m;
            if (o < ea.out_rows) {
                float xs = x_scales[mg];
                float bu = ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                float bg = ep_bias_dense(gbias, ea.gbias_kind, ea.gbias_row_s, mg, o);
                float u = scale_w8a8_dot(C_sm[m * 64u + j], sc_a[16u * ea.a_tr_off + o], xs);
                float g = scale_w8a8_dot(C_sm[m * 64u + 32u + j], sc_b[16u * ea.b_tr_off + o], xs);
                if (bu != 0.0f) u += bu;
                if (bg != 0.0f) g += bg;
                y[ulong(mg) * ea.ld_y + o] = ep_glu(ea.glu_op, g, u, ea.glu_alpha, ea.glu_limit);
            }
        }
    }
}

template <int TM>
inline void ep_moe_w8a8_tensor_run(thread const EpTileDecoderI8 &d, device int8_t *x_ptr, uint ld_x, int m_len, uint pc,
                                   uint k_tiles, threadgroup int8_t *W_sm0, threadgroup int8_t *W_sm1,
                                   threadgroup int32_t *C_sm) {
    if ((k_tiles & 3u) == 0u) {
        ep_w8a8_tensor_run_tk<TM, 64>(d, x_ptr, ld_x, m_len, pc, k_tiles, W_sm0, W_sm1, C_sm);
    } else {
        ep_w8a8_tensor_run_tk<TM, static_cast<int>(dynamic_extent)>(
            d, x_ptr, ld_x, m_len, pc, k_tiles, W_sm0, W_sm1, C_sm);
    }
}

kernel void ep_moe_grouped_w8a8_tensor(device const uint *blob_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                                        device const float *sc_a [[buffer(2)]], device const ushort *lut_a [[buffer(3)]],
                                        device const MetalMoeSlot *slots_a [[buffer(4)]],
                                        device const uint *blob_b [[buffer(5)]], device const TileRowRate *rr_b [[buffer(6)]],
                                        device const float *sc_b [[buffer(7)]], device const ushort *lut_b [[buffer(8)]],
                                        device const MetalMoeSlot *slots_b [[buffer(9)]],
                                        device const MetalMoeTile *m_tiles [[buffer(10)]], device const uint *totals [[buffer(11)]],
                                        device const uint *sorted_pair [[buffer(12)]], device const int8_t *x_sorted_i8 [[buffer(13)]],
                                        device const float *x_scales [[buffer(14)]], device const int *ids [[buffer(15)]],
                                        device const float *bias [[buffer(16)]], device const float *gbias [[buffer(17)]],
                                        device float *y [[buffer(18)]],
                                        constant MetalMoeArgs &ma [[buffer(19)]], constant EpMoeArgs &ep [[buffer(20)]],
                                        threadgroup uchar *smem [[threadgroup(0)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    const bool glu = ep.mode != 0u;
    const bool own_b = glu && (ep.b_lut_same == 0u);
    MetalMoeSlot sa = slots_a[mt.slot];
    MetalMoeSlot sb = glu ? slots_b[mt.slot] : sa;
    uint rows_per_tg = glu ? 32u : 64u;
    if (group.x * rows_per_tg >= ep.out_rows || mt.m_len == 0u) return;

    threadgroup uint4 *tab_a = (threadgroup uint4 *)smem;
    threadgroup uint4 *tab_b = (threadgroup uint4 *)(smem + 2048u);
    threadgroup int8_t *W_sm0 = (threadgroup int8_t *)(smem + 4096u);
    threadgroup int8_t *W_sm1 = (threadgroup int8_t *)(smem + 8192u);
    uint tid = 32u * sg + lane;
    device const uint4 *la4 = (device const uint4 *)(lut_a + sa.lut_i8_off_elems);
    for (uint i = tid; i <= ep_lmask(sa.lut_mask) / 8u; i += 128u) tab_a[i] = la4[i];
    if (own_b) {
        device const uint4 *lb4 = (device const uint4 *)(lut_b + sb.lut_i8_off_elems);
        for (uint i = tid; i <= ep_lmask(sb.lut_mask) / 8u; i += 128u) tab_b[i] = lb4[i];
    }

    const bool use_b = glu && (sg >= 2u);
    MetalMoeSlot sl = use_b ? sb : sa;
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ep.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ep.b_tr_off : ep.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *blob = use_b ? blob_b : blob_a;
    threadgroup const ushort *lut_tg = (threadgroup const ushort *)((use_b && own_b) ? tab_b : tab_a);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = rr[sl.row_rates_off_elems + tr];
        nc = ep_nc(sl.is_var ? row.nc : sl.nc);
        fb = ep_fb(sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = sa.pc;
    uint k_tiles = pc / 16u;
    device const uint *tile_base = blob + sl.payload_off_words + (valid_tr ? row.word_offset : 0ull);
    device int8_t *x_ptr = (device int8_t *)(x_sorted_i8 + ulong(mt.pos_start) * ma.pc_max);
    EpTileDecoderI8 dec{tile_base, stride_words, r, half_base, prev_lane, nc, fb, ep_lshift(sl.lut_shift),
                        ep_lmask(sl.lut_mask), half_id, sg, row.fine_delta, rp, lut_tg, valid_tr};
    threadgroup int32_t *C_sm = (threadgroup int32_t *)smem;
    if (mt.m_len > 32u) {
        ep_moe_w8a8_tensor_run<64>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
    } else if (mt.m_len > 16u) {
        ep_moe_w8a8_tensor_run<32>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
    } else {
        ep_moe_w8a8_tensor_run<16>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cshift = glu ? 5u : 6u;
    const uint cols_out = 1u << cshift;
    uint total = mt.m_len << cshift;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint m = idx >> cshift;
        uint j = idx & (cols_out - 1u);
        uint o = group.x * cols_out + j;
        if (o >= ep.out_rows) continue;
        uint pos = mt.pos_start + m;
        uint pp = sorted_pair[pos];
        uint t = pp / ma.top_k;
        uint s = pp - t * ma.top_k;
        int raw_id = ep_load_raw_id(ids, ma, t, s);
        float xs = x_scales[pos];
        float bu = ep_bias_moe(bias, ep.bias_kind, ep.bias_row_s, ep.bias_tok_s, t, s, raw_id, o);
        float u = scale_w8a8_dot(C_sm[m * 64u + j], sc_a[sa.scales_off_elems + 16u * ep.a_tr_off + o], xs);
        if (bu != 0.0f) u += bu;
        float val = u;
        if (glu) {
            float bg = ep_bias_moe(gbias, ep.gbias_kind, ep.gbias_row_s, ep.gbias_tok_s, t, s, raw_id, o);
            float g = scale_w8a8_dot(C_sm[m * 64u + 32u + j], sc_b[sb.scales_off_elems + 16u * ep.b_tr_off + o], xs);
            if (bg != 0.0f) g += bg;
            val = ep_glu(ep.glu_op, g, u, ep.glu_alpha, ep.glu_limit);
        }
        ep_moe_y_row(y, ma, t, s)[o] = val;
    }
}
)FTQ";

constexpr char ep_shader_tensor_fp4[] = R"FTQ(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct EpTileDecoderFp4 {
    device const uint *tile_base;
    uint stride_words, r, half_base, prev_lane, nc, lshift, lmask, half_id, sg, c_quad;
    RingRowPlan rp;
    threadgroup const uchar *lut_rep4;
    bool valid_tr;
};

inline void ep_decode_stage_fp4(thread const EpTileDecoderFp4 &d, uint k, uint k_tiles, threadgroup uchar *w_buf) {
    threadgroup uint2 *w_tg = (threadgroup uint2 *)(w_buf + (16u * d.sg + d.r) * 16u + d.half_id * 8u);
    if (d.valid_tr && k < k_tiles) {
        decode_tile_to_fp4_sm(d.tile_base + ulong(k) * d.stride_words, d.r, d.half_base, d.prev_lane,
                              d.nc, d.rp, d.lut_rep4, d.c_quad, d.lshift, d.lmask, w_tg);
    } else {
        *w_tg = uint2(0u, 0u);
    }
}

template <int TM>
inline void ep_fp4_tensor_run32(thread const EpTileDecoderFp4 &d, device half *x_ptr, uint ld_x, int m_len, uint pc,
                                uint k_tiles, threadgroup uchar *W_sm0, threadgroup uchar *W_sm1,
                                threadgroup float *C_sm) {
    using E2 = dextents<int32_t, 2>;
    matmul2d<matmul2d_descriptor(TM, 64, 32, false, true, true,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, E2(int(pc), m_len), array<int, 2>({1, int(ld_x)}));
    auto tW_desc = tensor<threadgroup metal_fp4_e2m1_format, E2, tensor_inline>(W_sm0, E2(32, 64));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        ep_decode_stage_fp4(d, d.half_id, k_tiles, W_sm0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup uchar *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) ep_decode_stage_fp4(d, next_k0 + d.half_id, k_tiles, (buf == 0u) ? W_sm1 : W_sm0);
        auto tX = tensor(x_ptr + k0 * 16u, E2(32, m_len), array<int, 2>({1, int(ld_x)}));
        auto tW = tensor<threadgroup metal_fp4_e2m1_format, E2, tensor_inline>(w_cur, E2(32, 64));
        mm.run(tX, tW, cT);
        if (next_k0 < k_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, E2(64, m_len), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void ep_gemm_fp4_tensor(device const uint *pay_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                               device const uchar *lut_a [[buffer(2)]], device const float *sc_a [[buffer(3)]],
                               device const uint *pay_b [[buffer(4)]], device const TileRowRate *rr_b [[buffer(5)]],
                               device const uchar *lut_b [[buffer(6)]], device const float *sc_b [[buffer(7)]],
                               device const half *x_f16 [[buffer(8)]], device const float *x_scales [[buffer(9)]],
                               device const float *bias [[buffer(10)]], device const float *gbias [[buffer(11)]],
                               device float *y [[buffer(12)]], constant EpDenseArgs &ea [[buffer(13)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[16384];
    uint m_base = group.y * 64u;
    if (m_base >= ea.batch) return;
    const bool glu = ea.mode == 1u;
    const bool own_b = glu && (ea.b_lut_same == 0u);
    threadgroup uchar *tab_a = smem;
    threadgroup uchar *tab_b = smem + 4096u;
    threadgroup uchar *W_sm0 = smem + (own_b ? 8192u : 4096u);
    threadgroup uchar *W_sm1 = W_sm0 + 1024u;

    uint tid = 32u * sg + lane;
    fill_lut_rep4_tg(lut_a, tab_a, tid);
    if (own_b) fill_lut_rep4_tg(lut_b, tab_b, tid);

    uint valid_m = min(64u, ea.batch - m_base);
    const bool use_b = glu && (sg >= 2u);
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ea.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ea.b_tr_off : ea.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *pay = use_b ? pay_b : pay_a;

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
        row = rr[tr];
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = ea.pc;
    uint k_tiles = ea.a_k_tiles;
    device const uint *tile_base = pay + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * pc);
    EpTileDecoderFp4 dec{tile_base, stride_words, r, half_base, prev_lane, nc, lut_shift, lut_mask,
                         half_id, sg, c_quad, rp, (use_b && own_b) ? tab_b : tab_a, valid_tr};
    threadgroup float *C_sm = (threadgroup float *)smem;
    ep_fp4_tensor_run32<64>(dec, x_ptr, pc, int(valid_m), pc, k_tiles, W_sm0, W_sm1, C_sm);

    if (!glu) {
        uint total = valid_m * 64u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint m = idx >> 6u;
            uint o = group.x * 64u + (idx & 63u);
            uint mg = m_base + m;
            if (o < ea.out_rows) {
                float a_val = scale_dot(C_sm[idx] * 0.25f, sc_a[16u * ea.a_tr_off + o], x_scales[mg]);
                float b_val = ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                y[ulong(mg) * ea.ld_y + o] = ep_dense_single_out(a_val, b_val, ea.mode, ea.glu_op, ea.glu_alpha,
                                                                 ea.glu_limit);
            }
        }
    } else {
        uint total = valid_m * 32u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint m = idx >> 5u;
            uint j = idx & 31u;
            uint o = group.x * 32u + j;
            uint mg = m_base + m;
            if (o < ea.out_rows) {
                float xs = x_scales[mg];
                float u = scale_dot(C_sm[m * 64u + j] * 0.25f, sc_a[16u * ea.a_tr_off + o], xs) +
                          ep_bias_dense(bias, ea.bias_kind, ea.bias_row_s, mg, o);
                float g = scale_dot(C_sm[m * 64u + 32u + j] * 0.25f, sc_b[16u * ea.b_tr_off + o], xs) +
                          ep_bias_dense(gbias, ea.gbias_kind, ea.gbias_row_s, mg, o);
                y[ulong(mg) * ea.ld_y + o] = ep_glu(ea.glu_op, g, u, ea.glu_alpha, ea.glu_limit);
            }
        }
    }
}

kernel void ep_moe_grouped_fp4_tensor(device const uint *blob_a [[buffer(0)]], device const TileRowRate *rr_a [[buffer(1)]],
                                      device const float *sc_a [[buffer(2)]], device const uchar *lut_a [[buffer(3)]],
                                      device const MetalMoeSlot *slots_a [[buffer(4)]],
                                      device const uint *blob_b [[buffer(5)]], device const TileRowRate *rr_b [[buffer(6)]],
                                      device const float *sc_b [[buffer(7)]], device const uchar *lut_b [[buffer(8)]],
                                      device const MetalMoeSlot *slots_b [[buffer(9)]],
                                      device const MetalMoeTile *m_tiles [[buffer(10)]], device const uint *totals [[buffer(11)]],
                                      device const uint *sorted_pair [[buffer(12)]], device const half *x_sorted_f16 [[buffer(13)]],
                                      device const float *x_scales [[buffer(14)]], device const int *ids [[buffer(15)]],
                                      device const float *bias [[buffer(16)]], device const float *gbias [[buffer(17)]],
                                      device float *y [[buffer(18)]],
                                      constant MetalMoeArgs &ma [[buffer(19)]], constant EpMoeArgs &ep [[buffer(20)]],
                                      threadgroup uchar *smem [[threadgroup(0)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    const bool glu = ep.mode != 0u;
    const bool own_b = glu && (ep.b_lut_same == 0u);
    MetalMoeSlot sa = slots_a[mt.slot];
    MetalMoeSlot sb = glu ? slots_b[mt.slot] : sa;
    uint rows_per_tg = glu ? 32u : 64u;
    if (group.x * rows_per_tg >= ep.out_rows || mt.m_len == 0u) return;

    threadgroup uchar *tab_a = smem;
    threadgroup uchar *tab_b = smem + 4096u;
    threadgroup uchar *W_sm0 = smem + (own_b ? 8192u : 4096u);
    threadgroup uchar *W_sm1 = W_sm0 + 1024u;
    uint tid = 32u * sg + lane;
    fill_lut_rep4_tg(lut_a + sa.lut_half2_off_elems, tab_a, tid);
    if (own_b) fill_lut_rep4_tg(lut_b + sb.lut_half2_off_elems, tab_b, tid);

    const bool use_b = glu && (sg >= 2u);
    MetalMoeSlot sl = use_b ? sb : sa;
    uint tr_local = glu ? (group.x * 2u + (sg & 1u)) : (group.x * 4u + sg);
    bool valid_tr = tr_local < ((ep.out_rows + 15u) / 16u);
    uint tr = tr_local + (use_b ? ep.b_tr_off : ep.a_tr_off);
    device const TileRowRate *rr = use_b ? rr_b : rr_a;
    device const uint *blob = use_b ? blob_b : blob_a;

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
        row = rr[sl.row_rates_off_elems + tr];
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = sa.pc;
    uint k_tiles = pc / 16u;
    device const uint *tile_base = blob + sl.payload_off_words + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    EpTileDecoderFp4 dec{tile_base, stride_words, r, half_base, prev_lane, nc, lut_shift, lut_mask,
                         half_id, sg, c_quad, rp, (use_b && own_b) ? tab_b : tab_a, valid_tr};
    threadgroup float *C_sm = (threadgroup float *)smem;
    if (mt.m_len > 32u) {
        ep_fp4_tensor_run32<64>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
    } else if (mt.m_len > 16u) {
        ep_fp4_tensor_run32<32>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
    } else {
        ep_fp4_tensor_run32<16>(dec, x_ptr, ma.pc_max, int(mt.m_len), pc, k_tiles, W_sm0, W_sm1, C_sm);
    }

    const uint cshift = glu ? 5u : 6u;
    const uint cols_out = 1u << cshift;
    uint total = mt.m_len << cshift;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint m = idx >> cshift;
        uint j = idx & (cols_out - 1u);
        uint o = group.x * cols_out + j;
        if (o >= ep.out_rows) continue;
        uint pos = mt.pos_start + m;
        uint pp = sorted_pair[pos];
        uint t = pp / ma.top_k;
        uint s = pp - t * ma.top_k;
        int raw_id = ep_load_raw_id(ids, ma, t, s);
        float xs = x_scales[pos];
        float u = scale_dot(C_sm[m * 64u + j] * 0.25f, sc_a[sa.scales_off_elems + 16u * ep.a_tr_off + o], xs) +
                  ep_bias_moe(bias, ep.bias_kind, ep.bias_row_s, ep.bias_tok_s, t, s, raw_id, o);
        float val = u;
        if (glu) {
            float g = scale_dot(C_sm[m * 64u + 32u + j] * 0.25f, sc_b[sb.scales_off_elems + 16u * ep.b_tr_off + o], xs) +
                      ep_bias_moe(gbias, ep.gbias_kind, ep.gbias_row_s, ep.gbias_tok_s, t, s, raw_id, o);
            val = ep_glu(ep.glu_op, g, u, ep.glu_alpha, ep.glu_limit);
        }
        ep_moe_y_row(y, ma, t, s)[o] = val;
    }
}
)FTQ";

/* ---------- Lazy per-context epilogue state ---------- */

char kEpilogueStateKey = 0;
std::mutex g_state_attach_mu;

void apply_safe_math(MTLCompileOptions *opts) {
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
}

static id ep_archive_for_lib(FTQEpilogueState *st, id<MTLLibrary> lib) {
    if (!st || !lib) return nil;
    if (lib == st->lib) return st->archive;
    if (lib == st->libFast) return st->archiveFast;
    if (lib == st->libTensor) return st->archiveTensor;
    if (lib == st->libTensorFp4) return st->archiveTensorFp4;
    return nil;
}

static void ep_flush_archives(FTQEpilogueState *st) {
    if (!st) return;
    br::archive_flush(st->archive);
    br::archive_flush(st->archiveFast);
    br::archive_flush(st->archiveTensor);
    br::archive_flush(st->archiveTensorFp4);
}

Pipeline make_pipeline(FTQEpilogueState *st, id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, NSUInteger min_threads = 128u) {
    return br::archive_pipeline(ep_archive_for_lib(st, lib), dev, lib, name, nil, min_threads);
}

FTQEpilogueState *epilogue_state(const ftq_metal_ctx *c) {
    if (id cached = br::ctx_get_epilogue_state(c)) {
        FTQEpilogueState *st = (FTQEpilogueState *)cached;
        return st->ok ? st : nil;
    }
    id anchor = br::ctx_lifetime_anchor(c);
    id<MTLDevice> dev = br::ctx_device(c);
    if (!anchor || !dev) return nil;
    FTQEpilogueState *st = nil;
    {
        std::lock_guard<std::mutex> g(g_state_attach_mu);
        st = (FTQEpilogueState *)objc_getAssociatedObject(anchor, &kEpilogueStateKey);
        if (!st) {
            st = [FTQEpilogueState new];
            objc_setAssociatedObject(anchor, &kEpilogueStateKey, st, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
    }
    std::lock_guard<std::mutex> g(st->mu);
    if (st->tried) {
        if (st->ok) {
            br::ctx_set_epilogue_state(c, st);
            return st;
        }
        return nil;
    }
    st->tried = true;

    const char *common = br::shader_source(br::ShaderPart::common);
    if (!common) return nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    apply_safe_math(opts);
    NSString *src = [NSString stringWithFormat:@"%s\n%s\n%s", common, ep_shader_common, ep_shader_main];
    if (!br::compile_pair(dev, src, opts, st->lib, st->libFast, "epilogue")) return nil;
    st->archive = br::archive_open(dev, "ep", src, "safe");
    st->archiveFast = br::archive_open(dev, "ep", src, "fast");
    st->mmaTgMemOk = dev.maxThreadgroupMemoryLength >= 16384u;
    st->isApple10 = br::ctx_is_apple10(c);
    const char *fm = std::getenv("FTQ_METAL_EPILOGUE_FORCE_MMA");
    st->forceSimdgroupMma = (fm != nullptr && fm[0] != '\0' && fm[0] != '0');

    if (br::ctx_has_tensor_ops(c) && st->mmaTgMemOk) {
        NSString *tsrc = [NSString stringWithFormat:@"%s\n%s\n%s", common, ep_shader_common, ep_shader_tensor];
        MTLCompileOptions *topts = [MTLCompileOptions new];
        topts.languageVersion = (MTLLanguageVersion)(4u << 16);
        apply_safe_math(topts);
        NSError *terr = nil;
        const char *topts_tag = "t40s";
        st->libTensor = br::load_library(dev, "ep_tensor_safe", tsrc, topts, &terr);
        if (!st->libTensor) {
            NSLog(@"FTQ Metal epilogue tensor shader compilation with Safe math failed (%@), retrying with default math options", terr);
            MTLCompileOptions *fallback_opts = [MTLCompileOptions new];
            fallback_opts.languageVersion = (MTLLanguageVersion)(4u << 16);
            terr = nil;
            topts_tag = "t40f";
            st->libTensor = [dev newLibraryWithSource:tsrc options:fallback_opts error:&terr];
        }
        if (st->libTensor) {
            st->archiveTensor = br::archive_open(dev, "ep_tensor", tsrc, topts_tag);
        } else if (terr) {
            NSLog(@"FTQ Metal epilogue tensor shader compilation: %@", terr);
        }

        if (br::ctx_has_fp4_tensor_ops(c)) {
            NSString *fp4src = [NSString stringWithFormat:@"%s\n%s\n%s", common, ep_shader_common, ep_shader_tensor_fp4];
            MTLCompileOptions *fp4opts = [MTLCompileOptions new];
            fp4opts.languageVersion = (MTLLanguageVersion)((4u << 16) | 1u);
            apply_safe_math(fp4opts);
            NSError *fp4err = nil;
            const char *fp4opts_tag = "t41s";
            st->libTensorFp4 = br::load_library(dev, "ep_fp4_safe", fp4src, fp4opts, &fp4err);
            if (!st->libTensorFp4) {
                MTLCompileOptions *fp4fallback = [MTLCompileOptions new];
                fp4fallback.languageVersion = (MTLLanguageVersion)((4u << 16) | 1u);
                fp4err = nil;
                fp4opts_tag = "t41f";
                st->libTensorFp4 = [dev newLibraryWithSource:fp4src options:fp4fallback error:&fp4err];
            }
            if (st->libTensorFp4) {
                st->archiveTensorFp4 = br::archive_open(dev, "ep_tensor_fp4", fp4src, fp4opts_tag);
            }
        }
    }
    ep_flush_archives(st);
    st->ok = true;
    br::ctx_set_epilogue_state(c, st);
    return st;
}

// Keep the shared libraries, but only pay for routing and reduction on MoE use.
bool ensure_moe_pipelines(FTQEpilogueState *st, id<MTLDevice> dev) {
    std::call_once(st->moeOnce, [&] {
        std::lock_guard<std::mutex> g(st->mu);
        st->applyMoe = make_pipeline(st, dev, st->libFast, @"ep_apply_moe", 256u);
        st->applyFwhtMoeSorted = make_pipeline(st, dev, st->lib, @"ep_fwht_post_apply_moe_sorted", 256u);
        st->applyFwhtMoePairs = make_pipeline(st, dev, st->lib, @"ep_fwht_post_apply_moe_pairs", 256u);
        st->moeIntersectDualSlots = make_pipeline(st, dev, st->libFast, @"ep_moe_intersect_dual_slots", 128u);
        st->moeIntersectDualValid = make_pipeline(st, dev, st->libFast, @"ep_moe_intersect_dual_valid", 128u);
        {
            ushort zero_us = 0u;
            uint32_t zero_u32 = 0u;
            bool var_true = true, flag_false = false;
            MTLFunctionConstantValues *wsum_fc = [MTLFunctionConstantValues new];
            [wsum_fc setConstantValue:&zero_us type:MTLDataTypeUShort atIndex:0];
            [wsum_fc setConstantValue:&zero_us type:MTLDataTypeUShort atIndex:1];
            [wsum_fc setConstantValue:&var_true type:MTLDataTypeBool atIndex:2];
            [wsum_fc setConstantValue:&zero_u32 type:MTLDataTypeUInt atIndex:3];
            [wsum_fc setConstantValue:&zero_u32 type:MTLDataTypeUInt atIndex:4];
            [wsum_fc setConstantValue:&zero_u32 type:MTLDataTypeUInt atIndex:5];
            [wsum_fc setConstantValue:&flag_false type:MTLDataTypeBool atIndex:6];
            [wsum_fc setConstantValue:&flag_false type:MTLDataTypeBool atIndex:7];
            Pipeline wp = br::archive_pipeline(st->archive, dev, st->lib, @"ep_moe_weighted_sum_slots", wsum_fc, 256u);
            st->moeWeightedSumSlots = wp;
        }
        ep_flush_archives(st);
    });
    return st->applyMoe && st->applyFwhtMoeSorted && st->applyFwhtMoePairs &&
           st->moeIntersectDualSlots && st->moeIntersectDualValid && st->moeWeightedSumSlots;
}

enum class EpKind : uint64_t { Gemv, Glu, Batch8, Matrix, W8A8, Moe, Reduce };

/* Function-constant specialisation key shared by both GLU branches (generic = runtime rate parameters). */
struct SpecKey {
    bool generic = true;
    bool gemv_is_e2m1 = false;
    bool gemm_is_e2m1 = false;
    bool e2m1_clut = false;
    bool allow_clut = true;
    bool clut_fits_64k = true;
    bool use_fp4_tensor = false;
    uint16_t nc = 0u, fine_bits = 0u;
    uint32_t lut_entries = 0u;
};

using EpPipes = FTQEpPipes;

Pipeline make_specialized(FTQEpilogueState *st, id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, MTLFunctionConstantValues *v) {
    return br::archive_pipeline(ep_archive_for_lib(st, lib), dev, lib, name, v, 128u);
}

bool get_pipes(FTQEpilogueState *st, id<MTLDevice> dev, EpKind kind, const SpecKey &k, const EpPipes **out) {
    std::lock_guard<std::mutex> g(st->mu);
    const uint64_t rate = k.generic
                             ? 0ull
                             : ((1ull << 48) | (uint64_t(k.gemv_is_e2m1 ? 1u : 0u) << 47) |
                                (uint64_t(k.e2m1_clut ? 1u : 0u) << 46) |
                                (uint64_t(k.use_fp4_tensor ? 1u : 0u) << 45) |
                                (uint64_t(k.gemm_is_e2m1 ? 1u : 0u) << 44) |
                                (uint64_t(k.allow_clut ? 1u : 0u) << 43) |
                                (uint64_t(k.lut_entries) << 16) | (uint64_t(k.nc) << 4) | k.fine_bits);
    // Generic rates also need distinct, immutable entries for each operation.
    const uint64_t key = (uint64_t(kind) << 56) | rate;
    auto it = st->pipeMap.find(key);
    if (it == st->pipeMap.end()) {
        ushort nc = k.generic ? 0u : k.nc, fb = k.generic ? 0u : k.fine_bits;
        bool var = k.generic;
        bool gemv_e2m1 = !k.generic && k.gemv_is_e2m1;
        bool gemm_e2m1 = !k.generic && k.gemm_is_e2m1;
        bool e2m1_clut = !k.generic && k.e2m1_clut;
        bool allow_clut = !k.generic && k.allow_clut;
        uint32_t shift = k.generic ? 0u : (k.lut_entries == 1024u ? 21u : 22u);
        uint32_t mask = k.generic ? 0u : (k.lut_entries - 1u);
        uint32_t tiles = 0u;
        auto make_v = [&](bool is_e2m1_flag, bool clut_flag, bool allow_clut_flag) {
            MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
            [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
            [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
            [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
            [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
            [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
            [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
            [v setConstantValue:&is_e2m1_flag type:MTLDataTypeBool atIndex:6];
            [v setConstantValue:&clut_flag type:MTLDataTypeBool atIndex:7];
            [v setConstantValue:&allow_clut_flag type:MTLDataTypeBool atIndex:8];
            return v;
        };
        MTLFunctionConstantValues *v_gemv   = make_v(gemv_e2m1, e2m1_clut, allow_clut);
        MTLFunctionConstantValues *v_gemm   = make_v(gemm_e2m1, false, true);
        MTLFunctionConstantValues *v_fp4    = make_v(true, false, true);
        EpPipes ep{};
        if (kind == EpKind::Gemv) {
            ep.denseM1[0] = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m1_s4", v_gemv);
            ep.denseM1[1] = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m1_s8", v_gemv);
            ep.denseM1[2] = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m1_s16", v_gemv);
            if (!ep.denseM1[0]) return false;
        } else if (kind == EpKind::Glu) {
            ep.denseM1Glu[0] = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m1_glu_s4", v_gemv);
            ep.denseM1Glu[1] = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m1_glu_s8", v_gemv);
            ep.denseM1Glu[2] = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m1_glu_s16", v_gemv);
            if (!ep.denseM1Glu[0]) return false;
        } else if (kind == EpKind::Batch8) {
            ep.denseM8 = make_specialized(st, dev, st->libFast, @"ep_dense_f32_m8", v_gemm);
            if (!ep.denseM8) return false;
        } else if (kind == EpKind::Matrix) {
            ep.gemmMma = st->mmaTgMemOk ? make_specialized(st, dev, st->libFast, @"ep_gemm_mma", v_gemm) : nil;
            ep.gemmTensor = make_specialized(st, dev, st->libTensor, @"ep_gemm_tensor", v_gemm);
            ep.gemmFp4Tensor =
                (!k.generic && k.use_fp4_tensor && fb == 0u) ? make_specialized(st, dev, st->libTensorFp4, @"ep_gemm_fp4_tensor", v_fp4) : nil;
        } else if (kind == EpKind::W8A8) {
            ep.gemmW8A8Tensor = st->isApple10 ? make_specialized(st, dev, st->libTensor, @"ep_gemm_w8a8_tensor", v_gemm) : nil;
        } else if (kind == EpKind::Moe) {
            ep.moeGemv[0] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_s4", v_gemv);
            ep.moeGemv[1] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_s8", v_gemv);
            ep.moeGemv[2] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_s16", v_gemv);
            ep.moeGemvGlu[0] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_glu_s4", v_gemv);
            ep.moeGemvGlu[1] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_glu_s8", v_gemv);
            ep.moeGemvGlu[2] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_glu_s16", v_gemv);
            ep.moeGemvDev[0] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_dev_s4", v_gemm);
            ep.moeGemvDev[1] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_dev_s8", v_gemm);
            ep.moeGemvDev[2] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_dev_s16", v_gemm);
            ep.moeGemvGluDev[0] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_glu_dev_s4", v_gemm);
            ep.moeGemvGluDev[1] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_glu_dev_s8", v_gemm);
            ep.moeGemvGluDev[2] = make_specialized(st, dev, st->libFast, @"ep_moe_gemv_glu_dev_s16", v_gemm);
            ep.moeGroupedMma = st->mmaTgMemOk ? make_specialized(st, dev, st->libFast, @"ep_moe_grouped_mma", v_gemm) : nil;
            ep.moeGroupedTensor = make_specialized(st, dev, st->libTensor, @"ep_moe_grouped_tensor", v_gemm);
            ep.moeGroupedFp4Tensor =
                (!k.generic && k.use_fp4_tensor && fb == 0u) ? make_specialized(st, dev, st->libTensorFp4, @"ep_moe_grouped_fp4_tensor", v_fp4) : nil;
            ep.moeGroupedW8A8Tensor = st->isApple10 ? make_specialized(st, dev, st->libTensor, @"ep_moe_grouped_w8a8_tensor", v_gemm) : nil;
            if (!ep.moeGemv[0] || !ep.moeGemvGlu[0] || !ep.moeGemvDev[0] || !ep.moeGemvGluDev[0]) return false;
        } else {
            MTLFunctionConstantValues *v_h2_dev = gemm_e2m1 ? make_v(false, false, true) : v_gemm;
            ep.moeReduce[0] = make_specialized(st, dev, st->libFast, @"ep_moe_reduce_s8", v_gemv);
            ep.moeReduce[1] = make_specialized(st, dev, st->libFast, @"ep_moe_reduce_s16", v_gemv);
            ep.moeReduceDev[0] = make_specialized(st, dev, st->libFast, @"ep_moe_reduce_dev_s8", v_h2_dev);
            ep.moeReduceDev[1] = make_specialized(st, dev, st->libFast, @"ep_moe_reduce_dev_s16", v_h2_dev);
            if (!ep.moeReduceDev[0]) return false;
        }
        ep_flush_archives(st);
        it = st->pipeMap.emplace(key, std::move(ep)).first;
    }
    *out = &it->second;
    return true;
}

SpecKey dense_spec_key(bool is_apple10, const br::TensorView &a, const br::TensorView *b, bool glu) {
    SpecKey k;
    if ((a.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u) return k;
    const bool a_e2m1 = a.is_e2m1 && (a.lut_e2m1 != nil);
    ftq_rate_spec sa{};
    if (ftq_rate_info(a.fmt.rate_q3, &sa) != FTQ_OK) return k;
    if (b) {
        ftq_rate_spec sb{};
        const bool b_e2m1 = b->is_e2m1 && (b->lut_e2m1 != nil);
        if ((b->fmt.flags & FTQ_FLAG_VAR_RATE) != 0u || ftq_rate_info(b->fmt.rate_q3, &sb) != FTQ_OK) return k;
        if (sb.nc != sa.nc || sb.fine_bits != sa.fine_bits || b->lut_entries != a.lut_entries || b_e2m1 != a_e2m1)
            return k;
    }
    k.generic = false;
    const bool want_gemv_e2m1 = a_e2m1 && (a.e2m1_clut_override == 1 ||
                                           (is_apple10 && !glu && a.e2m1_clut_override < 0 && sa.fine_bits == 0u));
    k.gemv_is_e2m1 = want_gemv_e2m1;
    k.gemm_is_e2m1 = a_e2m1 && (a.e2m1_clut_override == 1);
    k.e2m1_clut = want_gemv_e2m1;
    k.allow_clut = is_apple10 || want_gemv_e2m1;
    k.clut_fits_64k = true;
    k.use_fp4_tensor = a_e2m1 && a.use_fp4_tensor && (!b || b->use_fp4_tensor);
    k.nc = sa.nc;
    k.fine_bits = sa.fine_bits;
    k.lut_entries = a.lut_entries;
    return k;
}

SpecKey moe_spec_key(bool is_apple10, const br::MoeTableView &a, const br::MoeTableView *b, bool is_weighted_reduce = false) {
    SpecKey k;
    if (!a.uniform_rate) return k;
    const bool a_e2m1 = a.all_e2m1 && (a.lut_e2m1_pool != nil);
    bool b_e2m1 = a_e2m1;
    if (b) {
        b_e2m1 = b->all_e2m1 && (b->lut_e2m1_pool != nil);
        if (!b->uniform_rate ||
            b->u_nc != a.u_nc || b->u_fine_bits != a.u_fine_bits ||
            b->u_lut_entries != a.u_lut_entries)
            return k;
    }
    const bool both_e2m1 = a_e2m1 && b_e2m1;
    const bool h2_fits_64k =
        (a.lut_half2_pool != nil && a.lut_half2_pool.length <= 65536u) &&
        (!b || (b->lut_half2_pool != nil && b->lut_half2_pool.length <= 65536u));
    const bool e2m1_fits_64k =
        both_e2m1 && (a.lut_e2m1_pool.length <= 65536u) &&
        (!b || b->lut_e2m1_pool.length <= 65536u);
    const bool clut_rate_ok = (a.u_nc < 32u || a.u_fine_bits <= 4u);
    const bool want_gemv_e2m1 =
        e2m1_fits_64k && clut_rate_ok &&
        (a.e2m1_clut_override == 1 ||
         (is_weighted_reduce && a.e2m1_clut_override < 0 &&
          (!h2_fits_64k || (!is_apple10 && !a.single_unique_lut))));
    k.generic = false;
    k.gemv_is_e2m1 = want_gemv_e2m1;
    k.gemm_is_e2m1 = both_e2m1 && (a.e2m1_clut_override == 1);
    k.e2m1_clut = want_gemv_e2m1;
    k.allow_clut = is_apple10 || want_gemv_e2m1;
    k.clut_fits_64k = want_gemv_e2m1 ? e2m1_fits_64k : h2_fits_64k;
    k.use_fp4_tensor = both_e2m1 && a.use_fp4_tensor && (!b || b->use_fp4_tensor);
    k.nc = a.u_nc;
    k.fine_bits = a.u_fine_bits;
    k.lut_entries = a.u_lut_entries;
    return k;
}

/* ---------- Host helpers ---------- */

/* Dynamic threadgroup bytes of the F32 GEMV kernels: LUT copies (omitted in CLUT mode) + K-split partials. */
NSUInteger gemv_tg_bytes(bool glu, bool own_b, bool clut, uint32_t nsg, uint32_t mb) {
    const uint32_t lut_bytes = clut ? 0u : (own_b ? 8192u : 4096u);
    return NSUInteger(lut_bytes + (glu ? 2u : 1u) * nsg * mb * 16u * sizeof(float));
}

/* Split-K variant for the M=1 GEMV kernels (index into EpPipes::denseM1 / moeGemv; SG count = 4 << index).
 * Picks the SG count whose dispatch total is closest by ratio to ~2048 SGs (about one resident wave on M5 Ultra;
 * MoE decode with 512 TGs regresses at 8 SGs, while 144 dense TGs run 3-5% faster at 16 SGs than at 8), keeps at
 * least two tile pairs per SG, and skips variants that failed to build or exceed the pipeline's thread limit. */
uint32_t splitk_variant(const Pipeline (&pipes)[3], uint32_t n_tg, uint32_t k_tiles) {
    constexpr double kTargetSgs = 2048.0;
    const double tgs = double(std::max(n_tg, 1u));
    uint32_t best = 0u;
    double best_fit = 0.0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const uint32_t sgs = 4u << i;
        if (i > 0u && (k_tiles / 4u < sgs || !pipes[i] || pipes[i].maxTotalThreadsPerThreadgroup < 32u * sgs)) continue;
        const double total = tgs * double(sgs);
        const double fit = std::min(total, kTargetSgs) / std::max(total, kTargetSgs);
        if (fit > best_fit) {
            best_fit = fit;
            best = i;
        }
    }
    return best;
}

using ftq_metal_internal::stage_barrier;

bool span_ok(Buffer buf, size_t off, uint64_t len) {
    if (len > buf.length) return false;
    return off <= buf.length - size_t(len);
}

uint32_t lut_shift_for(uint32_t lut_entries) {
    return lut_entries == 1024u ? 21u : 22u;
}

float resolved_alpha(const ftq_epilogue *ep) {
    if ((ep->flags & FTQ_EPI_CUSTOM_ALPHA) != 0u) return ep->glu_alpha;
    return 1.702f;
}

float resolved_limit(const ftq_epilogue *ep) {
    if ((ep->flags & FTQ_EPI_CUSTOM_LIMIT) != 0u) return ep->glu_limit;
    return 7.0f;
}

struct ResolvedBias {
    uint32_t kind = FTQ_BIAS_NONE;
    uint64_t row_b = 0u;  /* effective row (Dense FULL / MoE FULL slot / MoE EXPERT) stride in bytes */
    uint64_t tok_b = 0u;  /* effective MoE FULL token stride in bytes */
    uint64_t span_b = 0u;
};

ftq_status validate_epilogue_header(const ftq_epilogue *ep, bool is_moe) {
    if (ep->struct_size < sizeof(ftq_epilogue) || ep->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const uint8_t *raw = reinterpret_cast<const uint8_t *>(ep);
    for (uint32_t i = uint32_t(sizeof(ftq_epilogue)); i < ep->struct_size; ++i) {
        if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t known_flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED |
                                 FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT |
                                 (is_moe ? 0u : FTQ_EPI_EXT_UP);
    if ((ep->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((ep->flags & FTQ_EPI_PACKED_SWAPPED) && !(ep->flags & FTQ_EPI_PACKED_GATE_UP)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((ep->flags & FTQ_EPI_CUSTOM_ALPHA) && !std::isfinite(ep->glu_alpha)) return FTQ_ERROR_INVALID_ARG;
    if ((ep->flags & FTQ_EPI_CUSTOM_LIMIT) && !std::isfinite(ep->glu_limit)) return FTQ_ERROR_INVALID_ARG;
    if ((ep->flags & FTQ_EPI_EXT_UP) != 0u) {
        if ((ep->flags & (FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED)) != 0u ||
            ep->glu_op == FTQ_GLU_NONE || ep->bias_kind != FTQ_BIAS_NONE ||
            ep->gate_bias_kind != FTQ_BIAS_NONE ||
            ep->bias.handle != 0u || ep->bias.offset != 0u || ep->bias.size != 0u ||
            ep->gate_bias.handle != 0u || ep->gate_bias.offset != 0u || ep->gate_bias.size != 0u ||
            ep->bias_row_stride_bytes != 0ull || ep->bias_token_stride_bytes != 0ull ||
            ep->gate_bias_row_stride_bytes != 0ull || ep->gate_bias_token_stride_bytes != 0ull ||
            ep->external_up.handle == 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (ep->external_up.handle != 0u || ep->external_up.offset != 0u || ep->external_up.size != 0u ||
               ep->external_up_row_stride_bytes != 0ull) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (ep->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
    if (ep->glu_op == FTQ_GLU_SITU) {
        if ((ep->flags & (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) !=
            (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (!(std::isfinite(ep->glu_alpha) && ep->glu_alpha > 0.0f &&
              std::isfinite(ep->glu_limit) && ep->glu_limit >= 0.0f)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (ep->bias_dtype != 0u && ep->bias_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
    if (ep->bias_kind > FTQ_BIAS_EXPERT || ep->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
    if (!is_moe && (ep->bias_kind == FTQ_BIAS_EXPERT || ep->gate_bias_kind == FTQ_BIAS_EXPERT)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

ftq_status validate_bias_spec(uint32_t kind, bool has_ptr, uint64_t row_stride, uint64_t tok_stride,
                              uint32_t out_rows, uint32_t n_tokens, uint32_t top_k, uint32_t n_expert_entries,
                              bool is_moe, ResolvedBias *out) {
    *out = ResolvedBias{};
    out->kind = kind;
    if (kind == FTQ_BIAS_NONE) {
        if (has_ptr || row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (!has_ptr) return FTQ_ERROR_INVALID_ARG;
    const uint64_t min_row_b = uint64_t(out_rows) * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->span_b = min_row_b;
        return FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull || (tok_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t eff_row_b = (row_stride == 0ull) ? min_row_b : row_stride;
    if (eff_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_row_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->row_b = eff_row_b;

    if (kind == FTQ_BIAS_EXPERT) {
        if (!is_moe) return FTQ_ERROR_UNSUPPORTED;
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        if (n_expert_entries > 1u && uint64_t(n_expert_entries - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_b = (n_expert_entries > 1u ? uint64_t(n_expert_entries - 1u) * eff_row_b : 0ull) + min_row_b;
        return ((out->span_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
    }

    /* FTQ_BIAS_FULL */
    if (!is_moe) {
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_b = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * eff_row_b : 0ull) + min_row_b;
        return ((out->span_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
    }
    if (uint64_t(top_k) > UINT64_MAX / eff_row_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t min_tok_b = uint64_t(top_k) * eff_row_b;
    const uint64_t eff_tok_b = (tok_stride == 0ull) ? min_tok_b : tok_stride;
    if (eff_tok_b < min_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_tok_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->tok_b = eff_tok_b;
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    const uint64_t tail_b = uint64_t(top_k - 1u) * eff_row_b + min_row_b;
    if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_b) / eff_tok_b) return FTQ_ERROR_BAD_SHAPE;
    out->span_b = uint64_t(n_tokens - 1u) * eff_tok_b + tail_b;
    return ((out->span_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
}

/* Bias buffer device/alignment/span checks (kind NONE requires a NULL buffer with offset 0). */
ftq_status check_bias_buffer(id<MTLDevice> dev, Buffer b, size_t off, const ResolvedBias &rb) {
    if (!b) return (off != 0u) ? FTQ_ERROR_INVALID_ARG : FTQ_OK;
    if (b.device != dev) return FTQ_ERROR_INVALID_ARG;
    if ((off & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (!span_ok(b, off, rb.span_b)) return FTQ_ERROR_BUFFER_TOO_SMALL;
    return FTQ_OK;
}

ftq_status check_bias_y_aliasing(const ResolvedBias &rb, Buffer bb, size_t off_b,
                                 const ResolvedBias &rgb, Buffer bgb, size_t off_gb, uint32_t glu_op,
                                 Buffer by, size_t off_y, uint64_t span_y_b,
                                 uint64_t y_row_b, uint64_t y_tok_b, bool is_moe) {
    if (bb && bb == by && ftq_internal::byte_ranges_overlap(off_b, rb.span_b, off_y, span_y_b)) {
        const bool stride_ok = is_moe ? (rb.row_b == y_row_b && rb.tok_b == y_tok_b) : (rb.row_b == y_row_b);
        if (!(off_b == off_y && rb.kind == FTQ_BIAS_FULL && glu_op == FTQ_GLU_NONE && stride_ok)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (bgb && bgb == by && ftq_internal::byte_ranges_overlap(off_gb, rgb.span_b, off_y, span_y_b)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    return FTQ_OK;
}

/* True when two dense weights apply the identical FWHT-128 input rotation (or none). */
bool same_in_rotation(const br::TensorView &a, const br::TensorView &b) {
    if (!a.in_signs && !b.in_signs) return a.pc == b.pc;
    if (!a.in_signs || !b.in_signs || a.pc != b.pc) return false;
    if (a.in_signs == b.in_signs && a.in_signs_offset == b.in_signs_offset) return true;
    const size_t n = size_t(a.pc) / 8u;
    if (a.in_signs.storageMode != MTLStorageModeShared || b.in_signs.storageMode != MTLStorageModeShared) return false;
    if (!span_ok(a.in_signs, a.in_signs_offset, n) || !span_ok(b.in_signs, b.in_signs_offset, n)) return false;
    return std::memcmp((const uint8_t *)a.in_signs.contents + a.in_signs_offset,
                       (const uint8_t *)b.in_signs.contents + b.in_signs_offset, n) == 0;
}

/* True when two MoE tables apply the identical FWHT-128 input rotation per slot (or neither rotates input). */
bool same_moe_in_rotation(const br::MoeTableView &a, const br::MoeTableView &b) {
    if (a.has_rot_in != b.has_rot_in || a.pc_max != b.pc_max || a.max_slots != b.max_slots) return false;
    if (!a.has_rot_in) return true;
    if (a.blob == b.blob && a.slots == b.slots) return true;
    if (!a.slots || !b.slots || !a.blob || !b.blob) return false;
    if (a.slots.storageMode != MTLStorageModeShared || b.slots.storageMode != MTLStorageModeShared ||
        a.blob.storageMode != MTLStorageModeShared || b.blob.storageMode != MTLStorageModeShared) {
        return false;
    }
    const size_t slots_b = size_t(a.max_slots) * sizeof(MoeSlotMirror);
    if (!span_ok(a.slots, 0u, slots_b) || !span_ok(b.slots, 0u, slots_b)) return false;
    const auto *sa = reinterpret_cast<const MoeSlotMirror *>(a.slots.contents);
    const auto *sb = reinterpret_cast<const MoeSlotMirror *>(b.slots.contents);
    const auto *ba = reinterpret_cast<const uint8_t *>(a.blob.contents);
    const auto *bb = reinterpret_cast<const uint8_t *>(b.blob.contents);
    for (uint32_t i = 0u; i < a.max_slots; ++i) {
        if (sa[i].valid != sb[i].valid) return false;
        if (!sa[i].valid) continue;
        if (((sa[i].flags ^ sb[i].flags) & 1u) != 0u || sa[i].pc != sb[i].pc) return false;
        if ((sa[i].flags & 1u) != 0u) {
            const size_t n = size_t(sa[i].pc) / 8u;
            if (!span_ok(a.blob, sa[i].signs_in_off_bytes, n) ||
                !span_ok(b.blob, sb[i].signs_in_off_bytes, n)) {
                return false;
            }
            if (std::memcmp(ba + sa[i].signs_in_off_bytes, bb + sb[i].signs_in_off_bytes, n) != 0) return false;
        }
    }
    return true;
}

/* True when both half2 LUTs are identical (same buffer, or equal shared-storage contents), so one
 * threadgroup copy serves both GLU branches (halves LUT threadgroup memory and raises occupancy). */
bool same_lut_contents(Buffer a, size_t off_a, Buffer b, size_t off_b, size_t bytes) {
    if (a == b && off_a == off_b) return true;
    if (!a || !b || a.storageMode != MTLStorageModeShared || b.storageMode != MTLStorageModeShared) return false;
    if (!span_ok(a, off_a, bytes) || !span_ok(b, off_b, bytes)) return false;
    return std::memcmp((const uint8_t *)a.contents + off_a, (const uint8_t *)b.contents + off_b, bytes) == 0;
}

void bind_dense_weight(Encoder e, const br::TensorView &w, NSUInteger base, bool w8a8 = false, bool bind_e2m1 = false) {
    [e setBuffer:w.payload offset:w.payload_offset_bytes atIndex:base + 0u];
    [e setBuffer:w.tile_row_rates offset:0 atIndex:base + 1u];
    [e setBuffer:(w8a8 ? w.lut_i8 : (bind_e2m1 ? w.lut_e2m1 : w.lut_half2)) offset:0 atIndex:base + 2u];
    [e setBuffer:w.scales offset:0 atIndex:base + 3u];
}

void bind_moe_table(Encoder e, const br::MoeTableView &t, NSUInteger base, bool w8a8 = false, bool bind_e2m1 = false) {
    [e setBuffer:t.blob offset:0 atIndex:base + 0u];
    [e setBuffer:t.row_rates_pool offset:0 atIndex:base + 1u];
    [e setBuffer:t.scales_pool offset:0 atIndex:base + 2u];
    [e setBuffer:(w8a8 ? t.lut_i8_pool : (bind_e2m1 ? t.lut_e2m1_pool : t.lut_half2_pool)) offset:0 atIndex:base + 3u];
    [e setBuffer:t.slots offset:0 atIndex:base + 4u];
}

/* Dense apply kernel (general path) after nested GEMMs; inserts a barrier for borrowed concurrent encoders. */
ftq_status encode_dense_apply(const ftq_metal_ctx *c, FTQEpilogueState *st, Command cmd,
                              Buffer src_u, size_t off_u, Buffer src_g, Buffer bias, size_t off_bias,
                              Buffer gbias, size_t off_gbias, Buffer by, size_t off_y, const EpApplyArgs &aa) {
    bool owned = true, conc = false;
    Encoder e = br::acquire_encoder(c, cmd, &owned, &conc);
    if (!e) return FTQ_ERROR_BACKEND;
    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    stage_barrier(e, conc, src_u, src_g, by);
    [e setComputePipelineState:st->applyDense];
    [e setBuffer:src_u offset:off_u atIndex:0];
    [e setBuffer:(src_g ? src_g : src_u) offset:(src_g ? 0u : off_u) atIndex:1];
    [e setBuffer:(bias ? bias : by) offset:(bias ? off_bias : off_y) atIndex:2];
    [e setBuffer:(gbias ? gbias : by) offset:(gbias ? off_gbias : off_y) atIndex:3];
    [e setBuffer:by offset:off_y atIndex:4];
    [e setBytes:&aa length:sizeof(aa) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(aa.out_rows) + 63u) / 64u), size_t((uint64_t(aa.n_rows) + 3u) / 4u), 1u)
      threadsPerThreadgroup:MTLSizeMake(64u, 4u, 1u)];
    if (owned) [e endEncoding];
    return FTQ_OK;
}

} // namespace

namespace ftq_metal_internal {

ftq_status metal_validate_epilogue_header(const ftq_epilogue *ep, bool is_moe) {
    if (!ep) return FTQ_OK;
    return validate_epilogue_header(ep, is_moe);
}

ftq_status metal_encode_gemm_f32_with_epilogue(
    ftq_metal_ctx *ctx, const ftq_metal_tensor *w, const ftq_metal_tensor *w_gate,
    Command cmd_obj, uint32_t batch,
    Buffer bx_obj, size_t off_x, ptrdiff_t x_row_stride_bytes,
    Buffer by_obj, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags,
    const ftq_epilogue *epilogue) {
    void *mtl_cmd_buf = (__bridge void *)cmd_obj;
    void *mtl_buf_x = (__bridge void *)bx_obj;
    void *mtl_buf_y = (__bridge void *)by_obj;
    if (epilogue == nullptr) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        return metal_encode_gemm_f32(ctx, w, cmd_obj, batch, bx_obj, off_x, x_row_stride_bytes,
                                     by_obj, off_y, y_row_stride_bytes, gemm_flags);
    }
    br::TensorView wa{}, wg{};
    if (!ctx || !mtl_cmd_buf || !br::tensor_view(ctx, w, &wa)) return FTQ_ERROR_INVALID_ARG;
    if ((wa.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;
    ftq_status vs = validate_epilogue_header(epilogue, false);
    if (vs != FTQ_OK) return vs;

    const uint32_t glu_op = epilogue->glu_op;
    const bool is_packed = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
    const bool is_ext_up = (epilogue->flags & FTQ_EPI_EXT_UP) != 0u;
    const bool glu = (glu_op != FTQ_GLU_NONE) && !is_ext_up;
    const bool dual = glu && !is_packed;
    uint32_t out_rows = wa.fmt.rows;
    if (!glu) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE || epilogue->gate_bias.handle != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (is_packed) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((wa.fmt.rows & 1u) != 0u || wa.fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = wa.fmt.rows / 2u;
    } else {
        if (!br::tensor_view(ctx, w_gate, &wg)) return FTQ_ERROR_INVALID_ARG;
        if ((wg.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if (wg.fmt.rows != wa.fmt.rows || wg.fmt.cols != wa.fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(gemm_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return prec_st;
    if ((gemm_flags & FTQ_PREC_STRICT_I8) != 0u && (!wa.is_pt || (dual && !wg.is_pt))) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t exec_mode = FTQ_EXEC_MODE(gemm_flags);

    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint32_t cols = wa.fmt.cols;
    const uint64_t ld_x = (x_row_stride_bytes == 0) ? uint64_t(cols) : uint64_t(x_row_stride_bytes) / sizeof(float);
    const uint64_t ld_y = (y_row_stride_bytes == 0) ? uint64_t(out_rows) : uint64_t(y_row_stride_bytes) / sizeof(float);
    if (ld_x < cols || ld_y < out_rows) return FTQ_ERROR_INVALID_ARG;
    if (batch > UINT32_MAX - 63u) return FTQ_ERROR_BAD_SHAPE;

    void *mtl_buf_bias = is_ext_up ? (void *)(uintptr_t)epilogue->external_up.handle
                                   : (void *)(uintptr_t)epilogue->bias.handle;
    size_t off_bias = is_ext_up ? (size_t)epilogue->external_up.offset
                                : (size_t)epilogue->bias.offset;
    void *mtl_buf_gate_bias = (void *)(uintptr_t)epilogue->gate_bias.handle;
    size_t off_gate_bias = (size_t)epilogue->gate_bias.offset;
    if (!mtl_buf_bias && off_bias != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!mtl_buf_gate_bias && off_gate_bias != 0u) return FTQ_ERROR_INVALID_ARG;
    ResolvedBias rb{}, rgb{};
    const uint32_t eff_bias_kind = is_ext_up ? FTQ_BIAS_FULL : epilogue->bias_kind;
    const uint64_t eff_bias_row_stride = is_ext_up ? epilogue->external_up_row_stride_bytes
                                                   : epilogue->bias_row_stride_bytes;
    const uint64_t eff_bias_tok_stride = is_ext_up ? 0ull : epilogue->bias_token_stride_bytes;
    vs = validate_bias_spec(eff_bias_kind, mtl_buf_bias != nullptr, eff_bias_row_stride,
                            eff_bias_tok_stride, out_rows, batch, 1u, 0u, false, &rb);
    if (vs != FTQ_OK) return vs;
    vs = validate_bias_spec(epilogue->gate_bias_kind, mtl_buf_gate_bias != nullptr,
                            epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
                            out_rows, batch, 1u, 0u, false, &rgb);
    if (vs != FTQ_OK) return vs;

    @autoreleasepool {
        Command cmd = cmd_obj;
        id<MTLDevice> dev = br::ctx_device(ctx);
        if (cmd.device != dev) return FTQ_ERROR_INVALID_ARG;
        if (batch == 0u) return FTQ_OK;
        if (!mtl_buf_x || !mtl_buf_y) return FTQ_ERROR_INVALID_ARG;

        size_t span_x = 0u, span_y = 0u;
        {
            size_t px = 0u, py = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_x) * sizeof(float), &px) ||
                !ftq_internal::safe_add_size(px, size_t(cols) * sizeof(float), &span_x) ||
                !ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_y) * sizeof(float), &py) ||
                !ftq_internal::safe_add_size(py, size_t(out_rows) * sizeof(float), &span_y))
                return FTQ_ERROR_BAD_SHAPE;
        }
        Buffer bx = bx_obj;
        Buffer by = by_obj;
        Buffer bb = mtl_buf_bias ? (__bridge id<MTLBuffer>)mtl_buf_bias : nil;
        Buffer bgb = mtl_buf_gate_bias ? (__bridge id<MTLBuffer>)mtl_buf_gate_bias : nil;
        if (bx.device != dev || by.device != dev) return FTQ_ERROR_INVALID_ARG;
        if ((off_x & 3u) != 0u || (off_y & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!span_ok(bx, off_x, span_x) || !span_ok(by, off_y, span_y)) return FTQ_ERROR_BUFFER_TOO_SMALL;
        vs = check_bias_buffer(dev, bb, off_bias, rb);
        if (vs != FTQ_OK) return vs;
        vs = check_bias_buffer(dev, bgb, off_gate_bias, rgb);
        if (vs != FTQ_OK) return vs;
        vs = check_bias_y_aliasing(rb, bb, off_bias, rgb, bgb, off_gate_bias,
                                   is_ext_up ? FTQ_GLU_NONE : glu_op, by, off_y, span_y,
                                   ld_y * sizeof(float), 0u, false);
        if (vs != FTQ_OK) return vs;

        if (!glu && !is_ext_up && rb.kind == FTQ_BIAS_NONE) {
            return metal_encode_gemm_f32(ctx, w, cmd_obj, batch, bx_obj, off_x, x_row_stride_bytes,
                                         by_obj, off_y, y_row_stride_bytes, gemm_flags);
        }
        FTQEpilogueState *st = epilogue_state(ctx);
        if (!st) return FTQ_ERROR_BACKEND;

        const bool any_pt = wa.is_pt || (dual && wg.is_pt);
        const bool xy_overlap = (bx == by) && ftq_internal::byte_ranges_overlap(off_x, span_x, off_y, span_y);
        const bool rot_out = (wa.out_signs != nil) || (dual && wg.out_signs != nil);
        const bool packed_ok = !is_packed || (out_rows % 16u) == 0u;
        const bool pc_ok = !dual || (wa.pc == wg.pc);
        const bool fusable = !any_pt && !xy_overlap && !rot_out && packed_ok && pc_ok;
        const bool fp16_safe = wa.fp16_mma_safe && (!dual || wg.fp16_mma_safe);
        const bool w8_batch_ok = (exec_mode == FTQ_EXEC_DECODE) ? false
                               : ((exec_mode == FTQ_EXEC_PREFILL) ? (batch >= 1u) : (batch >= 16u));
        const bool f16_batch_ok = (exec_mode == FTQ_EXEC_DECODE) ? false
                                : ((exec_mode == FTQ_EXEC_PREFILL) ? (batch >= 1u) : (batch > 8u));
        const bool is_apple10 = st->isApple10;
        const bool w8_cand = ((gemm_flags & FTQ_PREC_ALLOW_W8A8) != 0u) && w8_batch_ok &&
                             is_apple10 && br::ctx_has_tensor_ops(ctx) && wa.w8a8_eligible && (!dual || wg.w8a8_eligible) &&
                             (wa.pc <= br::kMaxW8A8K);
        const bool same_rot = !any_pt && (!dual || same_in_rotation(wa, wg));
        const SpecKey dkey = any_pt ? SpecKey{} : dense_spec_key(is_apple10, wa, dual ? &wg : nullptr, glu);
        const EpPipes *pp = nullptr;
        if (fusable && w8_cand && br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_fwht_scale_i8_batch) &&
            !get_pipes(st, dev, EpKind::W8A8, dkey, &pp)) return FTQ_ERROR_BACKEND;
        const bool use_w8a8 = pp && pp->gemmW8A8Tensor;
        const bool use_fp16_mma =
            (!use_w8a8) && f16_batch_ok && ((gemm_flags & FTQ_PREC_ALLOW_FP16) != 0u) && fp16_safe;
        const bool use_mma = use_w8a8 || use_fp16_mma;
        const bool single = batch == 1u || exec_mode == FTQ_EXEC_DECODE;
        if (fusable && !use_w8a8) {
            const EpKind kind = use_fp16_mma ? EpKind::Matrix
                              : !single      ? EpKind::Batch8
                              : glu          ? EpKind::Glu
                                             : EpKind::Gemv;
            if (!get_pipes(st, dev, kind, dkey, &pp)) return FTQ_ERROR_BACKEND;
        }
        const bool bind_e2m1_dense_gemv = !dkey.generic && dkey.gemv_is_e2m1;
        const bool bind_e2m1_dense_gemm = !dkey.generic && dkey.gemm_is_e2m1;
        const bool force_mma = use_mma && [&]() {
            if (st->forceSimdgroupMma) return true;
            const char *fm = std::getenv("FTQ_METAL_EPILOGUE_FORCE_MMA");
            return (fm != nullptr && fm[0] != '\0' && fm[0] != '0');
        }();
        const bool use_fp4_dense =
            (!use_w8a8) && !dkey.generic && dkey.use_fp4_tensor && ((wa.pc & 31u) == 0u) && pp &&
            (pp->gemmFp4Tensor != nil) && !force_mma;
        const bool allow_ep_tensor = (pp && (pp->gemmTensor != nil) && !force_mma) && (is_apple10 || batch > 32u);
        const bool want_tensor = use_w8a8 || use_fp4_dense || allow_ep_tensor;
        const bool mma_avail = use_w8a8 || want_tensor || (pp && (pp->gemmMma != nil));

        EpDenseArgs ea{};
        ea.mode = is_ext_up ? 2u : (glu ? 1u : 0u);
        ea.glu_op = glu_op;
        ea.glu_alpha = resolved_alpha(epilogue);
        ea.glu_limit = resolved_limit(epilogue);
        ea.bias_kind = rb.kind;
        ea.gbias_kind = rgb.kind;
        ea.out_rows = out_rows;
        ea.batch = batch;
        ea.ld_y = ld_y;
        ea.bias_row_s = rb.row_b / sizeof(float);
        ea.gbias_row_s = rgb.row_b / sizeof(float);
        const br::TensorView &wb = dual ? wg : wa;
        ea.a_k_tiles = wa.pc / 16u;
        ea.a_lshift = lut_shift_for(wa.lut_entries);
        ea.a_lmask = wa.lut_entries - 1u;
        ea.b_k_tiles = wb.pc / 16u;
        ea.b_lshift = lut_shift_for(wb.lut_entries);
        ea.b_lmask = wb.lut_entries - 1u;
        const bool builtin_same =
            ((wa.fmt.flags & FTQ_FLAG_CUSTOM_LUT) == 0u) && ((wb.fmt.flags & FTQ_FLAG_CUSTOM_LUT) == 0u) &&
            wa.fmt.lut_kind == wb.fmt.lut_kind && wa.fmt.lut_id == wb.fmt.lut_id &&
            wa.fmt.lut_version == wb.fmt.lut_version;
        const bool bind_e2m1_active = use_mma ? (use_fp4_dense || bind_e2m1_dense_gemm)
                                              : ((batch == 1u || exec_mode == FTQ_EXEC_DECODE) ? bind_e2m1_dense_gemv
                                                                                               : bind_e2m1_dense_gemm);
        ea.b_lut_same = (!any_pt && wb.lut_entries == wa.lut_entries &&
                         (builtin_same ||
                          (wa.lut_hash == wb.lut_hash &&
                           (use_w8a8
                                ? same_lut_contents(wa.lut_i8, 0u, wb.lut_i8, 0u, size_t(wa.lut_entries) * sizeof(uint16_t))
                                : (bind_e2m1_active
                                       ? same_lut_contents(wa.lut_e2m1, 0u, wb.lut_e2m1, 0u, FTQ_LUT_FIB1024)
                                       : same_lut_contents(wa.lut_half2, 0u, wb.lut_half2, 0u,
                                                           size_t(wa.lut_entries) * sizeof(uint32_t)))))))
                            ? 1u : 0u;
        ea.a_tr_off = (is_packed && !is_swapped) ? out_rows / 16u : 0u;
        ea.b_tr_off = (is_packed && is_swapped) ? out_rows / 16u : 0u;
        ea.pc = wa.pc;

        if (fusable && use_mma && same_rot && mma_avail) {
            /* Fused MMA / matmul2d path: one shared INT8 or FP16 x prep (with A's input rotation) for both branches. */
            size_t xe = 0u, xb_bytes = 0u, xs_bytes = 0u;
            const size_t x_elem_sz = use_w8a8 ? sizeof(int8_t) : sizeof(uint16_t);
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(wa.pc), &xe) ||
                !ftq_internal::safe_mul_size(xe, x_elem_sz, &xb_bytes) ||
                !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xs_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            Buffer x_act = br::checkout_scratch(ctx, cmd, xb_bytes);
            Buffer x_scales = br::checkout_scratch(ctx, cmd, xs_bytes);
            const bool prep_norot = !wa.in_signs && wa.pc <= 4096u;
            Pipeline prep = nil;
            if (use_w8a8) {
                if (prep_norot) prep = br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_scale_i8_batch);
                if (!prep) prep = br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_fwht_scale_i8_batch);
            } else {
                if (prep_norot) prep = br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_scale_f16_batch);
                if (!prep) prep = br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_fwht_scale_f16_batch);
            }
            if (!x_act || !x_scales) return FTQ_ERROR_OUT_OF_MEMORY;
            if (!prep) return FTQ_ERROR_BACKEND;
            bool owned = true, conc = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
            if (!e) return FTQ_ERROR_BACKEND;
            {
                uint32_t xcfg[4] = {cols, wa.pc, batch, wa.in_signs ? 1u : 0u};
                uint64_t ld_x_u64 = ld_x;
                [e setComputePipelineState:prep];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:x_act offset:0 atIndex:1];
                [e setBuffer:x_scales offset:0 atIndex:2];
                [e setBuffer:(wa.in_signs ? wa.in_signs : bx) offset:(wa.in_signs ? wa.in_signs_offset : off_x) atIndex:3];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:4];
                [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            stage_barrier(e, conc, x_act, x_scales);
            const uint32_t tile_m = want_tensor ? 64u : 32u;
            const uint32_t rows_per_tg = glu ? 32u : 64u;
            Pipeline gemm_pso = use_w8a8
                                    ? pp->gemmW8A8Tensor
                                    : (use_fp4_dense ? pp->gemmFp4Tensor : (want_tensor ? pp->gemmTensor : pp->gemmMma));
            [e setComputePipelineState:gemm_pso];
            bind_dense_weight(e, wa, 0u, use_w8a8, use_fp4_dense || bind_e2m1_dense_gemm);
            bind_dense_weight(e, wb, 4u, use_w8a8, use_fp4_dense || bind_e2m1_dense_gemm);
            [e setBuffer:x_act offset:0 atIndex:8];
            [e setBuffer:x_scales offset:0 atIndex:9];
            [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:10];
            [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:11];
            [e setBuffer:by offset:off_y atIndex:12];
            [e setBytes:&ea length:sizeof(ea) atIndex:13];
            [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows) + rows_per_tg - 1u) / rows_per_tg),
                                               size_t((uint64_t(batch) + tile_m - 1u) / tile_m), 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        if (fusable && !use_mma && ea.a_k_tiles == ea.b_k_tiles) {
            /* Fused F32 path (decode and small/strict-F32 batches): x read once per tile for both branches. */
            Buffer xfa = nil, xfb = nil;
            size_t xf_bytes = 0u;
            {
                size_t xe = 0u;
                if (!ftq_internal::safe_mul_size(size_t(batch), size_t(wa.pc), &xe) ||
                    !ftq_internal::safe_mul_size(xe, sizeof(float), &xf_bytes))
                    return FTQ_ERROR_BAD_SHAPE;
            }
            if (wa.in_signs) {
                xfa = br::checkout_scratch(ctx, cmd, xf_bytes);
                if (!xfa) return FTQ_ERROR_OUT_OF_MEMORY;
            }
            const bool b_shares_a = !dual || same_in_rotation(wa, wg);
            if (dual && wg.in_signs && !b_shares_a) {
                xfb = br::checkout_scratch(ctx, cmd, xf_bytes);
                if (!xfb) return FTQ_ERROR_OUT_OF_MEMORY;
            }
            Pipeline rot = br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_fwht_batch);
            if ((xfa || xfb) && !rot) return FTQ_ERROR_BACKEND;
            bool owned = true, conc = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
            if (!e) return FTQ_ERROR_BACKEND;
            auto encode_rot = [&](Buffer dst, const br::TensorView &tv) {
                uint32_t xcfg[4] = {cols, tv.pc, batch, 0u};
                uint64_t ld_x_u64 = ld_x;
                [e setComputePipelineState:rot];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:dst offset:0 atIndex:1];
                [e setBuffer:tv.in_signs offset:tv.in_signs_offset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tv.pc / 128u, size_t((uint64_t(batch) + 7u) / 8u), 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            };
            if (xfa) encode_rot(xfa, wa);
            if (xfb) encode_rot(xfb, wg);
            if (xfa || xfb) stage_barrier(e, conc, xfa, xfb);

            Buffer xa_buf = xfa ? xfa : bx;
            size_t xa_off = xfa ? 0u : off_x;
            ea.ld_xa = xfa ? uint64_t(wa.pc) : ld_x;
            ea.xa_limit = xfa ? wa.pc : cols;
            Buffer xb_buf = xa_buf;
            size_t xb_off = xa_off;
            ea.ld_xb = ea.ld_xa;
            ea.xb_limit = ea.xa_limit;
            if (dual && !b_shares_a) {
                xb_buf = xfb ? xfb : bx;
                xb_off = xfb ? 0u : off_x;
                ea.ld_xb = xfb ? uint64_t(wg.pc) : ld_x;
                ea.xb_limit = xfb ? wg.pc : cols;
            }
            ea.x_shared = (xb_buf == xa_buf && xb_off == xa_off && ea.ld_xb == ea.ld_xa && ea.xb_limit == ea.xa_limit) ? 1u : 0u;
            const uint32_t mb = single ? 1u : 8u;
            const uint32_t n_tr = uint32_t((uint64_t(out_rows) + 15u) / 16u);
            const auto &m1_pipes = glu ? pp->denseM1Glu : pp->denseM1;
            const uint32_t vi = (mb == 1u) ? splitk_variant(m1_pipes, n_tr, ea.a_k_tiles) : 0u;
            const uint32_t nsg = 4u << vi;
            [e setComputePipelineState:(mb == 1u ? m1_pipes[vi] : pp->denseM8)];
            const bool bind_e2m1_f32 = (mb == 1u) ? bind_e2m1_dense_gemv : bind_e2m1_dense_gemm;
            bind_dense_weight(e, wa, 0u, false, bind_e2m1_f32);
            bind_dense_weight(e, wb, 4u, false, bind_e2m1_f32);
            [e setBuffer:xa_buf offset:xa_off atIndex:8];
            [e setBuffer:xb_buf offset:xb_off atIndex:9];
            [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:10];
            [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:11];
            [e setBuffer:by offset:off_y atIndex:12];
            [e setBytes:&ea length:sizeof(ea) atIndex:13];
            const bool clut = (mb == 1u) && !dkey.generic && dkey.allow_clut && (!dkey.gemv_is_e2m1 || dkey.e2m1_clut) &&
                              (dkey.nc < 32u || dkey.fine_bits <= 1u || dkey.fine_bits == 4u ||
                               ((nsg <= 4u || dkey.gemv_is_e2m1) && dkey.fine_bits <= 3u));
            [e setThreadgroupMemoryLength:gemv_tg_bytes(glu, glu && ea.b_lut_same == 0u, clut, nsg, mb) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(n_tr, size_t((uint64_t(batch) + mb - 1u) / mb), 1u)
              threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        // Match the standalone GEMV reduction tree and the group count selected at bind time.
        if (batch == 1 && exec_mode != FTQ_EXEC_PREFILL && dual && glu_op == FTQ_GLU_SWIGLU &&
            !any_pt && !xy_overlap && rb.kind == FTQ_BIAS_NONE && rgb.kind == FTQ_BIAS_NONE &&
            w->rot_swiglu[same_rot] && w_gate->rot_swiglu[same_rot] &&
            w->fmt.rate_q3 == w_gate->fmt.rate_q3 && w->lut_hash == w_gate->lut_hash) {
            const auto *u = w;
            const auto *g = w_gate;
            auto p = w->rot_swiglu[same_rot];
            const uint32_t groups = w->rot_swiglu_groups[same_rot];
            bool owned = false;
            bool concurrent = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &concurrent);
            if (!e) return FTQ_ERROR_BACKEND;
            [e setComputePipelineState:p];
            [e setBuffer:u->payload offset:u->payload_offset_bytes atIndex:0];
            [e setBuffer:u->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:u->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:u->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:u->inSigns offset:u->inSignsOffset atIndex:5];
            [e setBuffer:u->outSigns offset:u->outSignsOffset atIndex:6];
            [e setBuffer:g->payload offset:g->payload_offset_bytes atIndex:7];
            [e setBuffer:g->tile_row_rates offset:0 atIndex:8];
            [e setBuffer:g->scales offset:0 atIndex:9];
            [e setBuffer:g->inSigns offset:g->inSignsOffset atIndex:10];
            [e setBuffer:g->outSigns offset:g->outSignsOffset atIndex:11];
            [e setBuffer:by offset:off_y atIndex:12];
            [e setThreadgroupMemoryLength:cols * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(out_rows / 128u, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(32u * groups, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        // Both remaining paths apply the epilogue after a separate GEMM.
        std::call_once(st->denseFallbackOnce, [&] {
            std::lock_guard<std::mutex> g(st->mu);
            st->applyDense = make_pipeline(st, dev, st->libFast, @"ep_apply_dense", 256u);
            st->applyFwhtDense = make_pipeline(st, dev, st->lib, @"ep_fwht_post_apply_dense", 256u);
            ep_flush_archives(st);
        });
        if (!st->applyDense || !st->applyFwhtDense) return FTQ_ERROR_BACKEND;

        /* Fused post-FWHT + epilogue path for rot_out dense ops (skips intermediate fwht128 crop + apply). */
        if (!any_pt && rot_out && packed_ok && pc_ok && (!is_packed || (out_rows % 128u) == 0u)) {
            const uint32_t ld_ru = wa.out_signs ? wa.pr : wa.fmt.rows;
            const uint32_t ld_rg = dual ? (wg.out_signs ? wg.pr : out_rows) : wa.pr;
            size_t ue = 0u, ub = 0u, ge = 0u, gb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(ld_ru), &ue) ||
                !ftq_internal::safe_mul_size(ue, sizeof(float), &ub) ||
                !ftq_internal::safe_mul_size(size_t(batch), size_t(ld_rg), &ge) ||
                !ftq_internal::safe_mul_size(ge, sizeof(float), &gb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            Buffer y_rot_u = br::checkout_scratch(ctx, cmd, ub);
            Buffer y_rot_g = dual ? br::checkout_scratch(ctx, cmd, gb) : y_rot_u;
            if (!y_rot_u || !y_rot_g) return FTQ_ERROR_OUT_OF_MEMORY;

            br::DenseRawPrep shared_prep{};
            const br::DenseRawPrep *prep_ptr = nullptr;
            if (dual && same_rot && exec_mode != FTQ_EXEC_DECODE) {
                auto dense_mode = [&](const br::TensorView &tv) -> int {
                    if ((gemm_flags & FTQ_PREC_ALLOW_W8A8) != 0u && w8_batch_ok && is_apple10 && br::ctx_has_tensor_ops(ctx) &&
                        tv.w8a8_eligible && tv.pc <= br::kMaxW8A8K &&
                        br::ctx_pipeline(ctx, br::CtxPipe::f32_strided_pad_fwht_scale_i8_batch) != nil)
                        return 2; /* w8a8 */
                    if ((gemm_flags & FTQ_PREC_ALLOW_FP16) != 0u && f16_batch_ok && tv.fp16_mma_safe)
                        return 1; /* fp16 */
                    return 0;     /* f32 */
                };
                const int ma_mode = dense_mode(wa);
                const int mg_mode = dense_mode(wg);
                if (ma_mode != 0 && ma_mode == mg_mode) {
                    ftq_status ps = br::prepare_dense_mma_input(ctx, w, cmd, batch, bx, off_x, x_row_stride_bytes,
                                                                ma_mode == 2, &shared_prep);
                    if (ps != FTQ_OK) return ps;
                    prep_ptr = &shared_prep;
                }
            }
            ftq_status s2 = br::encode_dense_gemm_raw_f32(ctx, w, cmd, batch, bx, off_x, x_row_stride_bytes, y_rot_u, 0u,
                                                          ptrdiff_t(size_t(ld_ru) * sizeof(float)), gemm_flags, prep_ptr);
            if (s2 != FTQ_OK) return s2;
            if (dual) {
                s2 = br::encode_dense_gemm_raw_f32(ctx, w_gate, cmd, batch, bx, off_x, x_row_stride_bytes, y_rot_g,
                                                   0u, ptrdiff_t(size_t(ld_rg) * sizeof(float)), gemm_flags, prep_ptr);
                if (s2 != FTQ_OK) return s2;
            }

            EpFwhtApplyArgs fa{};
            fa.glu_op = glu_op;
            fa.glu_alpha = ea.glu_alpha;
            fa.glu_limit = ea.glu_limit;
            fa.bias_kind = rb.kind;
            fa.gbias_kind = rgb.kind;
            fa.out_rows = out_rows;
            fa.n_rows = batch;
            fa.u_off = (is_packed && !is_swapped) ? out_rows : 0u;
            fa.g_off = (is_packed && is_swapped) ? out_rows : 0u;
            fa.has_g = is_ext_up ? 2u : (glu ? 1u : 0u);
            fa.rot_u = wa.out_signs ? 1u : 0u;
            fa.rot_g = dual ? (wg.out_signs ? 1u : 0u) : fa.rot_u;
            fa.dual = dual ? 1u : 0u;
            fa.ld_u = ld_ru;
            fa.ld_g = ld_rg;
            fa.ld_y = ld_y;
            fa.bias_row_s = rb.row_b / sizeof(float);
            fa.gbias_row_s = rgb.row_b / sizeof(float);

            bool owned = true, conc = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
            if (!e) return FTQ_ERROR_BACKEND;
            stage_barrier(e, conc, y_rot_u, (y_rot_g != y_rot_u) ? y_rot_g : nil);
            [e setComputePipelineState:st->applyFwhtDense];
            [e setBuffer:y_rot_u offset:0u atIndex:0];
            [e setBuffer:y_rot_g offset:0u atIndex:1];
            [e setBuffer:(wa.out_signs ? wa.out_signs : by) offset:(wa.out_signs ? wa.out_signs_offset : off_y) atIndex:2];
            [e setBuffer:(wb.out_signs ? wb.out_signs : by) offset:(wb.out_signs ? wb.out_signs_offset : off_y) atIndex:3];
            [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:4];
            [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:5];
            [e setBuffer:by offset:off_y atIndex:6];
            [e setBytes:&fa length:sizeof(fa) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows) + 127u) / 128u), size_t((uint64_t(batch) + 7u) / 8u), 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        /* General path: nested public GEMMs into scratch (rotation / aliasing handled there) + one apply kernel. */
        EpApplyArgs aa{};
        aa.glu_op = glu_op;
        aa.glu_alpha = ea.glu_alpha;
        aa.glu_limit = ea.glu_limit;
        aa.bias_kind = rb.kind;
        aa.gbias_kind = rgb.kind;
        aa.out_rows = out_rows;
        aa.n_rows = batch;
        aa.ld_y = ld_y;
        aa.bias_row_s = rb.row_b / sizeof(float);
        aa.gbias_row_s = rgb.row_b / sizeof(float);
        if (!glu) {
            aa.has_g = is_ext_up ? 2u : 0u;
            const bool inplace = (rb.kind == FTQ_BIAS_FULL && bb == by && off_bias == off_y);
            if (!inplace) {
                ftq_status s2 = metal_encode_gemm_f32(ctx, w, cmd_obj, batch, bx_obj, off_x, x_row_stride_bytes,
                                                      by_obj, off_y, y_row_stride_bytes, gemm_flags);
                if (s2 != FTQ_OK) return s2;
                aa.ld_u = ld_y;
                return encode_dense_apply(ctx, st, cmd, by, off_y, nil, bb, off_bias, bgb, off_gate_bias, by, off_y, aa);
            }
            size_t te = 0u, tb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(out_rows), &te) ||
                !ftq_internal::safe_mul_size(te, sizeof(float), &tb))
                return FTQ_ERROR_BAD_SHAPE;
            Buffer tmp = br::checkout_scratch(ctx, cmd, tb);
            if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
            ftq_status s2 = metal_encode_gemm_f32(ctx, w, cmd_obj, batch, bx_obj, off_x, x_row_stride_bytes,
                                                  tmp, 0u, ptrdiff_t(size_t(out_rows) * sizeof(float)),
                                                  gemm_flags);
            if (s2 != FTQ_OK) return s2;
            aa.ld_u = out_rows;
            return encode_dense_apply(ctx, st, cmd, tmp, 0u, nil, bb, off_bias, bgb, off_gate_bias, by, off_y, aa);
        }
        size_t ue = 0u, ub = 0u, ge = 0u, gb = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(wa.fmt.rows), &ue) ||
            !ftq_internal::safe_mul_size(ue, sizeof(float), &ub) ||
            !ftq_internal::safe_mul_size(size_t(batch), size_t(out_rows), &ge) ||
            !ftq_internal::safe_mul_size(ge, sizeof(float), &gb))
            return FTQ_ERROR_BAD_SHAPE;
        Buffer tmp_u = br::checkout_scratch(ctx, cmd, ub);
        Buffer tmp_g = dual ? br::checkout_scratch(ctx, cmd, gb) : nil;
        if (!tmp_u || (dual && !tmp_g)) return FTQ_ERROR_OUT_OF_MEMORY;
        ftq_status s2 = metal_encode_gemm_f32(ctx, w, cmd_obj, batch, bx_obj, off_x, x_row_stride_bytes,
                                              tmp_u, 0u,
                                              ptrdiff_t(size_t(wa.fmt.rows) * sizeof(float)), gemm_flags);
        if (s2 != FTQ_OK) return s2;
        if (dual) {
            s2 = metal_encode_gemm_f32(ctx, w_gate, cmd_obj, batch, bx_obj, off_x, x_row_stride_bytes,
                                       tmp_g, 0u, ptrdiff_t(size_t(out_rows) * sizeof(float)),
                                       gemm_flags);
            if (s2 != FTQ_OK) return s2;
        }
        aa.has_g = 1u;
        aa.ld_u = wa.fmt.rows;
        aa.ld_g = dual ? out_rows : wa.fmt.rows;
        aa.u_off = (is_packed && !is_swapped) ? out_rows : 0u;
        aa.g_off = (is_packed && is_swapped) ? out_rows : 0u;
        return encode_dense_apply(ctx, st, cmd, tmp_u, 0u, dual ? tmp_g : tmp_u, bb, off_bias, bgb, off_gate_bias,
                                  by, off_y, aa);
    }
}

ftq_status metal_encode_moe_gemm_f32_with_epilogue(
    ftq_metal_ctx *ctx, const ftq_metal_moe_part *tbl, const ftq_metal_moe_part *tbl_gate,
    Command cmd_obj, const MetalMoeDesc *desc,
    Buffer bids_obj, size_t off_ids,
    Buffer be2s_obj, size_t off_expert_to_slot,
    Buffer bx_obj, size_t off_x,
    Buffer by_obj, size_t off_y,
    const ftq_epilogue *epilogue) {
    if (epilogue == nullptr) {
        if (tbl_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        return metal_encode_moe_gemm_f32(ctx, tbl, cmd_obj, desc, bids_obj, off_ids,
                                         be2s_obj, off_expert_to_slot, bx_obj, off_x,
                                         by_obj, off_y);
    }
    if (!desc) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(MetalMoeDesc) || desc->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const uint8_t *raw_desc = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = sizeof(MetalMoeDesc); i < desc->struct_size; ++i) {
        if (raw_desc[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t flags = desc->flags;
    const uint32_t prec_flags = desc->prec_flags;
    br::MoeTableView ta{}, tg{};
    if (!ctx || !cmd_obj || !br::moe_table_view(ctx, tbl, &ta)) return FTQ_ERROR_INVALID_ARG;
    if ((flags & ~FTQ_MOE_SKIP_MISSING) != 0u) return FTQ_ERROR_UNSUPPORTED;
    ftq_status vs = validate_epilogue_header(epilogue, true);
    if (vs != FTQ_OK) return vs;

    void *mtl_buf_ids = (__bridge void *)bids_obj;
    void *mtl_buf_expert_to_slot = (__bridge void *)be2s_obj;
    void *mtl_buf_x = (__bridge void *)bx_obj;
    void *mtl_buf_y = (__bridge void *)by_obj;
    void *mtl_buf_bias = (void *)(uintptr_t)epilogue->bias.handle;
    size_t off_bias = (size_t)epilogue->bias.offset;
    void *mtl_buf_gate_bias = (void *)(uintptr_t)epilogue->gate_bias.handle;
    size_t off_gate_bias = (size_t)epilogue->gate_bias.offset;

    if ((mtl_buf_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if (!mtl_buf_expert_to_slot && off_expert_to_slot != 0u) return FTQ_ERROR_INVALID_ARG;
    if ((desc->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const uint32_t glu_op = epilogue->glu_op;
    const bool is_packed = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
    const bool glu = glu_op != FTQ_GLU_NONE;
    const bool dual = glu && !is_packed;
    uint32_t out_rows = ta.rows;
    if (!glu) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (tbl_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE || mtl_buf_gate_bias != nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (is_packed) {
        if (tbl_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((ta.rows & 1u) != 0u || ta.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = ta.rows / 2u;
    } else {
        if (!br::moe_table_view(ctx, tbl_gate, &tg)) return FTQ_ERROR_INVALID_ARG;
        if (tg.max_slots != ta.max_slots || tg.rows != ta.rows || tg.cols != ta.cols) return FTQ_ERROR_BAD_SHAPE;
    }
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(prec_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return prec_st;
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u && (!ta.is_pt || (dual && !tg.is_pt))) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical = desc->n_logical_experts;
    const uint32_t n_exp_entries = (n_logical > 0u) ? n_logical : ta.max_slots;

    if (!mtl_buf_bias && off_bias != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!mtl_buf_gate_bias && off_gate_bias != 0u) return FTQ_ERROR_INVALID_ARG;
    ResolvedBias rb{}, rgb{};
    vs = validate_bias_spec(epilogue->bias_kind, mtl_buf_bias != nullptr, epilogue->bias_row_stride_bytes,
                            epilogue->bias_token_stride_bytes, out_rows, n_tokens, top_k, n_exp_entries, true, &rb);
    if (vs != FTQ_OK) return vs;
    vs = validate_bias_spec(epilogue->gate_bias_kind, mtl_buf_gate_bias != nullptr,
                            epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
                            out_rows, n_tokens, top_k, n_exp_entries, true, &rgb);
    if (vs != FTQ_OK) return vs;

    @autoreleasepool {
        Command cmd = cmd_obj;
        id<MTLDevice> dev = br::ctx_device(ctx);
        if (cmd.device != dev) return FTQ_ERROR_INVALID_ARG;
        if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
        if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
        if (!mtl_buf_ids || !mtl_buf_x || !mtl_buf_y) return FTQ_ERROR_INVALID_ARG;

        const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
        if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
        const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
        if (ids_tok_b < ids_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t x_slot_min_b = uint64_t(ta.cols) * sizeof(float);
        const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
        if (x_slot_b < x_slot_min_b) return FTQ_ERROR_INVALID_ARG;
        if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
        const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
        if (x_tok_b < x_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t y_slot_min_b = uint64_t(out_rows) * sizeof(float);
        const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : y_slot_min_b;
        if (y_slot_b < y_slot_min_b) return FTQ_ERROR_INVALID_ARG;
        if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
        const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : y_tok_min_b;
        if (y_tok_b < y_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
        const uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
        const uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
        if (n_tokens > 1u &&
            (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint64_t span_ids_b = uint64_t(n_tokens - 1u) * ids_tok_b + tail_ids_b;
        const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
        const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
        if (span_ids_b > SIZE_MAX || span_x_b > SIZE_MAX || span_y_b > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        size_t n_pairs_sz = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) ||
            n_pairs_sz > (UINT32_MAX - 256u)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint32_t n_pairs = uint32_t(n_pairs_sz);

        Buffer bids = (__bridge id<MTLBuffer>)mtl_buf_ids;
        Buffer be2s = mtl_buf_expert_to_slot ? (__bridge id<MTLBuffer>)mtl_buf_expert_to_slot : nil;
        Buffer bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        Buffer by = (__bridge id<MTLBuffer>)mtl_buf_y;
        Buffer bb = mtl_buf_bias ? (__bridge id<MTLBuffer>)mtl_buf_bias : nil;
        Buffer bgb = mtl_buf_gate_bias ? (__bridge id<MTLBuffer>)mtl_buf_gate_bias : nil;
        if (bids.device != dev || bx.device != dev || by.device != dev || (be2s && be2s.device != dev)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if ((off_ids & 3u) != 0u || (off_x & 3u) != 0u || (off_y & 3u) != 0u ||
            (be2s && (off_expert_to_slot & 3u) != 0u)) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        if (!span_ok(bids, off_ids, span_ids_b) || !span_ok(bx, off_x, span_x_b) || !span_ok(by, off_y, span_y_b)) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        size_t e2s_bytes = 0u;
        if (be2s) {
            if (!ftq_internal::safe_mul_size(size_t(n_logical), sizeof(int32_t), &e2s_bytes)) return FTQ_ERROR_BAD_SHAPE;
            if (!span_ok(be2s, off_expert_to_slot, e2s_bytes)) return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        vs = check_bias_buffer(dev, bb, off_bias, rb);
        if (vs != FTQ_OK) return vs;
        vs = check_bias_buffer(dev, bgb, off_gate_bias, rgb);
        if (vs != FTQ_OK) return vs;
        const bool y_aliases_routing =
            ((by == bids) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_ids, span_ids_b)) ||
            (be2s && (by == be2s) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_expert_to_slot, e2s_bytes));
        if (y_aliases_routing) return FTQ_ERROR_INVALID_ARG;
        vs = check_bias_y_aliasing(rb, bb, off_bias, rgb, bgb, off_gate_bias, glu_op, by, off_y, span_y_b,
                                   y_slot_b, y_tok_b, true);
        if (vs != FTQ_OK) return vs;

        if (!glu && rb.kind == FTQ_BIAS_NONE) {
            return metal_encode_moe_gemm_f32(ctx, tbl, cmd_obj, desc, bids_obj, off_ids,
                                             be2s_obj, off_expert_to_slot, bx_obj, off_x,
                                             by_obj, off_y);
        }
        FTQEpilogueState *st = epilogue_state(ctx);
        if (!st || !ensure_moe_pipelines(st, dev)) return FTQ_ERROR_BACKEND;

        MoeArgsMirror ma{};
        ma.n_pairs = n_pairs;
        ma.top_k = top_k;
        ma.n_x_slots = n_x_slots;
        ma.n_slots = ta.max_slots;
        ma.n_logical_experts = n_logical;
        ma.valid_rows = ta.rows;
        ma.valid_cols = ta.cols;
        ma.flags = (flags & FTQ_MOE_SKIP_MISSING) ? 2u : 0u;
        ma.ids_slot_s = ids_slot_b;
        ma.ids_tok_s = ids_tok_b;
        ma.x_slot_s = x_slot_b;
        ma.x_tok_s = x_tok_b;
        ma.y_slot_s = y_slot_b;
        ma.y_tok_s = y_tok_b;
        ma.pc_max = ta.pc_max;
        ma.pr_max = ta.pr_max;
        Buffer e2s_bind = be2s ? be2s : bids;
        const size_t e2s_off = be2s ? off_expert_to_slot : off_ids;
        const bool skip_missing = (flags & FTQ_MOE_SKIP_MISSING) != 0u;

        const bool any_pt = ta.is_pt || (dual && tg.is_pt);
        const bool overlap = (bx == by) && ftq_internal::byte_ranges_overlap(off_x, span_x_b, off_y, span_y_b);
        const bool any_rot_in = ta.has_rot_in || (dual && tg.has_rot_in);
        const bool any_rot_out = ta.has_rot_out || (dual && tg.has_rot_out);
        const bool same_moe_rot = !any_pt && (!dual || same_moe_in_rotation(ta, tg));
        const bool packed_ok = !is_packed || (out_rows % 16u) == 0u;
        const bool pc_ok = !dual || (tg.pc_max == ta.pc_max);
        const bool is_apple10 = st->isApple10;
        const bool allow_grouped_count = (exec_mode == FTQ_EXEC_DECODE) ? false
                                       : ((exec_mode == FTQ_EXEC_PREFILL) ? (n_pairs >= 1u)
                                       : br::moe_auto_grouped_batch(ctx, ta.max_slots, n_tokens, n_pairs));
        const bool can_w8a8 = !any_pt && ((prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u) && allow_grouped_count &&
                              is_apple10 && br::ctx_has_tensor_ops(ctx) && ta.all_w8a8_eligible && (!dual || tg.all_w8a8_eligible) &&
                              (ta.pc_max <= br::kMaxW8A8K);
        const bool can_fp16 = !any_pt && ((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u) && allow_grouped_count &&
                              ta.all_fp16_mma_safe && (!dual || tg.all_fp16_mma_safe);
        const bool gemv_fusable = !any_pt && !overlap && !any_rot_in && !any_rot_out && packed_ok && pc_ok;
        /* Grouped MoE prefill prep (moe_prep_sorted_f16 / _i8) handles input rotation directly. */
        const bool grouped_fusable = !any_pt && !overlap && !any_rot_out && same_moe_rot && packed_ok && pc_ok;
        const SpecKey mkey = any_pt ? SpecKey{} : moe_spec_key(is_apple10, ta, dual ? &tg : nullptr);
        const EpPipes *pp = nullptr;
        const bool try_grouped = can_w8a8 || can_fp16;
        if (!any_pt && (try_grouped ? grouped_fusable : gemv_fusable) && !get_pipes(st, dev, EpKind::Moe, mkey, &pp)) return FTQ_ERROR_BACKEND;
        const bool use_w8a8_grouped = can_w8a8 && pp && (pp->moeGroupedW8A8Tensor != nil) &&
                                      (br::ctx_pipeline(ctx, br::CtxPipe::moe_prep_sorted_i8) != nil);
        const bool use_fp16_grouped = (!use_w8a8_grouped) && can_fp16;
        const bool use_grouped = use_w8a8_grouped || use_fp16_grouped;
        const bool bind_e2m1_moe_gemv = !mkey.generic && mkey.gemv_is_e2m1;
        const bool bind_e2m1_moe_gemm = !mkey.generic && mkey.gemm_is_e2m1;
        const bool force_mma = use_grouped && [&]() {
            if (st->forceSimdgroupMma) return true;
            const char *fm = std::getenv("FTQ_METAL_EPILOGUE_FORCE_MMA");
            return (fm != nullptr && fm[0] != '\0' && fm[0] != '0');
        }();
        const bool use_fp4_moe_grouped =
            (!use_w8a8_grouped) && !mkey.generic && mkey.use_fp4_tensor && ((ta.pc_max & 31u) == 0u) && pp &&
            (pp->moeGroupedFp4Tensor != nil) && !force_mma;
        const bool want_tensor =
            use_w8a8_grouped || use_fp4_moe_grouped ||
            (pp && (pp->moeGroupedTensor != nil) && !force_mma);
        const bool grouped_avail = use_w8a8_grouped || want_tensor || (pp && (pp->moeGroupedMma != nil));

        const br::MoeTableView &tb = dual ? tg : ta;
        EpMoeArgs ep{};
        ep.mode = glu ? 1u : 0u;
        ep.glu_op = glu_op;
        ep.glu_alpha = resolved_alpha(epilogue);
        ep.glu_limit = resolved_limit(epilogue);
        ep.bias_kind = rb.kind;
        ep.gbias_kind = rgb.kind;
        ep.out_rows = out_rows;
        ep.a_tr_off = (is_packed && !is_swapped) ? out_rows / 16u : 0u;
        ep.b_tr_off = (is_packed && is_swapped) ? out_rows / 16u : 0u;
        const bool moe_same_lut =
            !dual ||
            (ta.single_builtin_lut && tg.single_builtin_lut &&
             ta.builtin_lut_kind == tg.builtin_lut_kind &&
             ta.builtin_lut_id == tg.builtin_lut_id &&
             ta.builtin_lut_version == tg.builtin_lut_version) ||
            (ta.single_unique_lut && tg.single_unique_lut && ta.uniform_rate && tg.uniform_rate &&
             ta.u_lut_entries == tg.u_lut_entries && ta.lut_hash == tg.lut_hash &&
             same_lut_contents(ta.lut_half2_pool, 0u, tg.lut_half2_pool, 0u,
                               size_t(ta.u_lut_entries) * sizeof(uint32_t)));
        ep.b_lut_same = moe_same_lut ? 1u : 0u;
        ep.bias_row_s = rb.row_b / sizeof(float);
        ep.bias_tok_s = rb.tok_b / sizeof(float);
        ep.gbias_row_s = rgb.row_b / sizeof(float);
        ep.gbias_tok_s = rgb.tok_b / sizeof(float);

        if (gemv_fusable && !use_grouped) {
            /* Fused MoE decode: one pass over routed pairs, x read once for both branches. */
            bool owned = true, conc = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
            if (!e) return FTQ_ERROR_BACKEND;
            const uint32_t n_tr = uint32_t((uint64_t(out_rows) + 15u) / 16u);
            const bool clut = !mkey.generic && (is_apple10 || mkey.e2m1_clut) && mkey.clut_fits_64k &&
                              (!mkey.gemv_is_e2m1 || mkey.e2m1_clut) &&
                              (mkey.nc < 32u || mkey.fine_bits <= 4u);
            const auto &moe_pipes = clut ? (glu ? pp->moeGemvGlu : pp->moeGemv)
                                         : (glu ? pp->moeGemvGluDev : pp->moeGemvDev);
            const uint32_t pairs_for_split = (exec_mode == FTQ_EXEC_DECODE) ? top_k : n_pairs;
            const uint32_t vi = splitk_variant(moe_pipes, n_tr * pairs_for_split, ta.pc_max / 16u);
            const uint32_t nsg = 4u << vi;
            const bool bind_e2m1_cur = clut ? bind_e2m1_moe_gemv : bind_e2m1_moe_gemm;
            [e setComputePipelineState:moe_pipes[vi]];
            bind_moe_table(e, ta, 0u, false, bind_e2m1_cur);
            bind_moe_table(e, tb, 5u, false, bind_e2m1_cur);
            [e setBuffer:bids offset:off_ids atIndex:10];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:11];
            [e setBuffer:bx offset:off_x atIndex:12];
            [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:13];
            [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:14];
            [e setBuffer:by offset:off_y atIndex:15];
            [e setBytes:&ma length:sizeof(ma) atIndex:16];
            [e setBytes:&ep length:sizeof(ep) atIndex:17];
            [e setThreadgroupMemoryLength:gemv_tg_bytes(glu, glu && ep.b_lut_same == 0u, clut, nsg, 1u) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(n_tr, n_pairs, 1u)
              threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        if (grouped_fusable && use_grouped && grouped_avail) {
            /* Fused grouped MoE: one shared routing pass and x_sorted_f16 prep for both branches. */
            const bool fused_route = (ta.max_slots <= 256u && n_pairs <= 65536u);
            Pipeline p_route = fused_route ? br::ctx_pipeline(ctx, br::CtxPipe::moe_route_map_tiles) : nil;
            Pipeline p_zero = p_route ? nil : br::ctx_pipeline(ctx, br::CtxPipe::moe_zero_u32);
            Pipeline p_hist = p_route ? nil : br::ctx_pipeline(ctx, br::CtxPipe::moe_hist_pairs);
            Pipeline p_scan = p_route ? nil : br::ctx_pipeline(ctx, br::CtxPipe::moe_scan_emit_tiles);
            Pipeline p_scatter = p_route ? nil : br::ctx_pipeline(ctx, br::CtxPipe::moe_scatter_pairs);
            const size_t n_unique_x = size_t(n_tokens) * size_t(n_x_slots);
            Pipeline p_pre_u = br::ctx_pipeline(ctx, br::CtxPipe::moe_fwht_pre_unique_f32);
            Pipeline p_prep_norot = br::ctx_pipeline(
                ctx, use_w8a8_grouped ? br::CtxPipe::moe_prep_sorted_i8_norot
                                      : br::CtxPipe::moe_prep_sorted_f16_norot);
            const bool use_shared_rot_pre =
                ta.shared_rot_in && (n_pairs > n_unique_x) && (ta.pc_max <= 4096u) &&
                (p_pre_u != nil) && (p_prep_norot != nil);
            const bool prep_norot = !ta.has_rot_in && ta.pc_max <= 4096u;
            Pipeline p_prep = use_shared_rot_pre ? p_prep_norot : nil;
            if (!p_prep) {
                if (use_w8a8_grouped) {
                    if (prep_norot) p_prep = p_prep_norot;
                    if (!p_prep) p_prep = br::ctx_pipeline(ctx, br::CtxPipe::moe_prep_sorted_i8);
                } else {
                    if (prep_norot) p_prep = p_prep_norot;
                    if (!p_prep) p_prep = br::ctx_pipeline(ctx, br::CtxPipe::moe_prep_sorted_f16);
                }
            }
            Pipeline p_zero_missing = br::ctx_pipeline(ctx, br::CtxPipe::moe_zero_missing_f32);
            if ((!p_route && (!p_zero || !p_hist || !p_scan || !p_scatter)) || !p_prep || !p_zero_missing) {
                return FTQ_ERROR_BACKEND;
            }

            const uint32_t tile_m =
                (want_tensor && dev.maxThreadgroupMemoryLength >= 16384u && n_pairs > 22u * ta.max_slots) ? 64u : 32u;
            const uint32_t max_m_tiles =
                std::min<uint32_t>(n_pairs, (n_pairs / tile_m) + std::min<uint32_t>(n_pairs, ta.max_slots));
            ma.max_m_tiles = max_m_tiles;
            ma.tile_m = tile_m;
            auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
            const size_t off_slot_count = 0u;
            const size_t off_slot_off = align256(off_slot_count + size_t(ta.max_slots) * sizeof(uint32_t));
            const size_t off_slot_cur = align256(off_slot_off + size_t(ta.max_slots) * sizeof(uint32_t));
            const size_t off_totals = align256(off_slot_cur + size_t(ta.max_slots) * sizeof(uint32_t));
            const size_t off_sorted = align256(off_totals + 16u);
            const size_t off_mtiles = align256(off_sorted + size_t(n_pairs) * sizeof(uint32_t));
            const size_t off_xscales = align256(off_mtiles + size_t(max_m_tiles) * sizeof(MoeTileMirror));
            const size_t work_bytes = align256(off_xscales + size_t(n_pairs) * sizeof(float));
            size_t xe = 0u, xb_bytes = 0u;
            const size_t x_elem_sz = use_w8a8_grouped ? sizeof(int8_t) : sizeof(uint16_t);
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(ta.pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, x_elem_sz, &xb_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            Buffer work = br::checkout_scratch(ctx, cmd, work_bytes);
            Buffer x_sorted = br::checkout_scratch(ctx, cmd, xb_bytes);
            if (!work || !x_sorted) return FTQ_ERROR_OUT_OF_MEMORY;
            Buffer x_unique_rot = nil;
            if (use_shared_rot_pre) {
                size_t ue = 0u, ub = 0u;
                if (!ftq_internal::safe_mul_size(n_unique_x, size_t(ta.pc_max), &ue) ||
                    !ftq_internal::safe_mul_size(ue, sizeof(float), &ub))
                    return FTQ_ERROR_BAD_SHAPE;
                x_unique_rot = br::checkout_scratch(ctx, cmd, ub);
                if (!x_unique_rot) return FTQ_ERROR_OUT_OF_MEMORY;
            }

            bool owned = true, conc = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
            if (!e) return FTQ_ERROR_BACKEND;
            Buffer slots_eff = ta.slots;
            if (dual) {
                Buffer merged_slots = br::checkout_scratch(ctx, cmd, size_t(ta.max_slots) * sizeof(MoeSlotMirror));
                if (!merged_slots) {
                    if (owned) [e endEncoding];
                    return FTQ_ERROR_OUT_OF_MEMORY;
                }
                [e setComputePipelineState:st->moeIntersectDualSlots];
                [e setBuffer:ta.slots offset:0 atIndex:0];
                [e setBuffer:tb.slots offset:0 atIndex:1];
                [e setBuffer:merged_slots offset:0 atIndex:2];
                [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((ta.max_slots + 127u) / 128u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                stage_barrier(e, conc, merged_slots);
                slots_eff = merged_slots;
            }
            if (p_route) {
                [e setComputePipelineState:p_route];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:slots_eff offset:0 atIndex:2];
                [e setBuffer:work offset:off_sorted atIndex:3];
                [e setBuffer:work offset:off_mtiles atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e setBytes:&ma length:sizeof(ma) atIndex:6];
                const unsigned route_threads =
                    std::clamp<unsigned>(unsigned(p_route.maxTotalThreadsPerThreadgroup) & ~31u, 256u, 1024u);
                [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(route_threads, 1u, 1u)];
                stage_barrier(e, conc, work);
            } else {
                [e setComputePipelineState:p_zero];
                [e setBuffer:work offset:off_slot_count atIndex:0];
                [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake((ta.max_slots + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, conc, work);

                [e setComputePipelineState:p_hist];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:slots_eff offset:0 atIndex:2];
                [e setBuffer:work offset:off_slot_count atIndex:3];
                [e setBytes:&ma length:sizeof(ma) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, conc, work);

                [e setComputePipelineState:p_scan];
                [e setBuffer:work offset:off_slot_count atIndex:0];
                [e setBuffer:work offset:off_slot_off atIndex:1];
                [e setBuffer:work offset:off_slot_cur atIndex:2];
                [e setBuffer:work offset:off_mtiles atIndex:3];
                [e setBuffer:work offset:off_totals atIndex:4];
                [e setBytes:&ma length:sizeof(ma) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, conc, work);

                [e setComputePipelineState:p_scatter];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:slots_eff offset:0 atIndex:2];
                [e setBuffer:work offset:off_slot_off atIndex:3];
                [e setBuffer:work offset:off_slot_cur atIndex:4];
                [e setBuffer:work offset:off_sorted atIndex:5];
                [e setBytes:&ma length:sizeof(ma) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, conc, work);
            }

            if (use_shared_rot_pre) {
                const uint32_t nt_u32 = n_tokens;
                [e setComputePipelineState:p_pre_u];
                [e setBuffer:ta.blob offset:size_t(ta.shared_signs_in_off) atIndex:0];
                [e setBuffer:bx offset:off_x atIndex:1];
                [e setBuffer:x_unique_rot offset:0 atIndex:2];
                [e setBytes:&ma length:sizeof(ma) atIndex:3];
                [e setBytes:&nt_u32 length:sizeof(nt_u32) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(ta.pc_max / 128u, uint32_t((n_unique_x + 7u) / 8u), 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, conc, x_unique_rot);

                MoeArgsMirror ma_prep = ma;
                ma_prep.valid_cols = ta.pc_max;
                ma_prep.x_slot_s = uint64_t(ta.pc_max) * sizeof(float);
                ma_prep.x_tok_s = uint64_t(n_x_slots) * ma_prep.x_slot_s;
                [e setComputePipelineState:p_prep];
                [e setBuffer:work offset:off_sorted atIndex:0];
                [e setBuffer:work offset:off_totals atIndex:1];
                [e setBuffer:bids offset:off_ids atIndex:2];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
                [e setBuffer:slots_eff offset:0 atIndex:4];
                [e setBuffer:ta.blob offset:0 atIndex:5];
                [e setBuffer:x_unique_rot offset:0 atIndex:6];
                [e setBuffer:x_sorted offset:0 atIndex:7];
                [e setBuffer:work offset:off_xscales atIndex:8];
                [e setBytes:&ma_prep length:sizeof(ma_prep) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(n_pairs, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                stage_barrier(e, conc, work, x_sorted);
            } else {
                [e setComputePipelineState:p_prep];
                [e setBuffer:work offset:off_sorted atIndex:0];
                [e setBuffer:work offset:off_totals atIndex:1];
                [e setBuffer:bids offset:off_ids atIndex:2];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
                [e setBuffer:slots_eff offset:0 atIndex:4];
                [e setBuffer:ta.blob offset:0 atIndex:5];
                [e setBuffer:bx offset:off_x atIndex:6];
                [e setBuffer:x_sorted offset:0 atIndex:7];
                [e setBuffer:work offset:off_xscales atIndex:8];
                [e setBytes:&ma length:sizeof(ma) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(n_pairs, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                stage_barrier(e, conc, work, x_sorted);
            }

            if (!skip_missing) {
                MoeArgsMirror mz = ma;
                mz.valid_rows = out_rows; /* zero only the out_rows epilogue outputs per missing pair */
                [e setComputePipelineState:p_zero_missing];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:slots_eff offset:0 atIndex:2];
                [e setBuffer:by offset:off_y atIndex:3];
                [e setBytes:&mz length:sizeof(mz) atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(std::min<uint32_t>(n_pairs, 256u), 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, conc, by);
            }

            Pipeline grouped_pso =
                use_w8a8_grouped
                    ? pp->moeGroupedW8A8Tensor
                    : (use_fp4_moe_grouped ? pp->moeGroupedFp4Tensor
                                           : (want_tensor ? pp->moeGroupedTensor : pp->moeGroupedMma));
            [e setComputePipelineState:grouped_pso];
            if (want_tensor) {
                const bool own_b_lut = (!use_w8a8_grouped && glu && ep.b_lut_same == 0u);
                const NSUInteger tg_base = use_fp4_moe_grouped ? (own_b_lut ? 10240u : 8192u)
                                                               : (own_b_lut ? 16384u : 12288u);
                [e setThreadgroupMemoryLength:std::max<NSUInteger>(tg_base, tile_m == 64u ? 16384u : tg_base)
                                      atIndex:0];
            }
            bind_moe_table(e, ta, 0u, use_w8a8_grouped, use_fp4_moe_grouped || bind_e2m1_moe_gemm);
            if (dual) [e setBuffer:slots_eff offset:0 atIndex:4];
            bind_moe_table(e, tb, 5u, use_w8a8_grouped, use_fp4_moe_grouped || bind_e2m1_moe_gemm);
            [e setBuffer:work offset:off_mtiles atIndex:10];
            [e setBuffer:work offset:off_totals atIndex:11];
            [e setBuffer:work offset:off_sorted atIndex:12];
            [e setBuffer:x_sorted offset:0 atIndex:13];
            [e setBuffer:work offset:off_xscales atIndex:14];
            [e setBuffer:bids offset:off_ids atIndex:15];
            [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:16];
            [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:17];
            [e setBuffer:by offset:off_y atIndex:18];
            [e setBytes:&ma length:sizeof(ma) atIndex:19];
            [e setBytes:&ep length:sizeof(ep) atIndex:20];
            const uint32_t rows_per_tg = glu ? 32u : 64u;
            [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows) + rows_per_tg - 1u) / rows_per_tg), max_m_tiles, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        /* Fused post-FWHT + epilogue for rot_out MoE ops (eliminates moeFwhtPost* + src_u/src_g + ep_apply_moe). */
        if (!any_pt && any_rot_out && packed_ok && pc_ok && (!is_packed || (out_rows % 128u) == 0u)) {
            size_t ue = 0u, ub = 0u, ge = 0u, gb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(ta.pr_max), &ue) ||
                !ftq_internal::safe_mul_size(ue, sizeof(float), &ub) ||
                !ftq_internal::safe_mul_size(size_t(n_pairs), size_t(dual ? tg.pr_max : ta.pr_max), &ge) ||
                !ftq_internal::safe_mul_size(ge, sizeof(float), &gb)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            Buffer y_rot_u = br::checkout_scratch(ctx, cmd, ub);
            Buffer y_rot_g = dual ? br::checkout_scratch(ctx, cmd, gb) : y_rot_u;
            if (!y_rot_u || !y_rot_g) return FTQ_ERROR_OUT_OF_MEMORY;

            MetalMoeDesc sub_raw = *desc;
            sub_raw.struct_size = sizeof(MetalMoeDesc);
            sub_raw.flags = desc->flags | FTQ_MOE_SKIP_MISSING;
            sub_raw.prec_flags = desc->prec_flags;
            sub_raw.y_slot_stride_bytes = uint64_t(ta.pr_max) * sizeof(float);
            sub_raw.y_token_stride_bytes = uint64_t(top_k) * sub_raw.y_slot_stride_bytes;
            br::MoeRawPrep init_prep_a{};
            if (dual) {
                br::DualMoePlan dp = br::harmonize_dual_moe_prec(
                    ctx, tbl, tbl_gate, sub_raw.prec_flags, n_tokens, n_pairs);
                sub_raw.prec_flags = dp.harmonized_prec_flags;
                init_prep_a.force_tile_m = dp.force_tile_m;
            }

            br::MoeRawPrep prep_a{}, prep_g{};
            ftq_status s2 = br::encode_moe_gemm_raw_f32(
                ctx, tbl, cmd, &sub_raw, bids, off_ids, be2s, off_expert_to_slot, bx, off_x, y_rot_u, 0u,
                (init_prep_a.force_tile_m > 0u) ? &init_prep_a : nullptr, &prep_a);
            if (s2 != FTQ_OK) return s2;
            if (dual) {
                MetalMoeDesc sub_raw_g = sub_raw;
                sub_raw_g.y_slot_stride_bytes = uint64_t(tg.pr_max) * sizeof(float);
                sub_raw_g.y_token_stride_bytes = uint64_t(top_k) * sub_raw_g.y_slot_stride_bytes;
                prep_a.allow_x_reuse = same_moe_rot;
                const br::MoeRawPrep *shared = prep_a.grouped ? &prep_a : nullptr;
                s2 = br::encode_moe_gemm_raw_f32(ctx, tbl_gate, cmd, &sub_raw_g, bids, off_ids, be2s,
                                                 off_expert_to_slot, bx, off_x, y_rot_g, 0u, shared, &prep_g);
                if (s2 != FTQ_OK) return s2;
            }

            EpFwhtApplyArgs fa{};
            fa.glu_op = glu_op;
            fa.glu_alpha = ep.glu_alpha;
            fa.glu_limit = ep.glu_limit;
            fa.bias_kind = rb.kind;
            fa.gbias_kind = rgb.kind;
            fa.out_rows = out_rows;
            fa.n_rows = n_pairs;
            fa.u_off = (is_packed && !is_swapped) ? out_rows : 0u;
            fa.g_off = (is_packed && is_swapped) ? out_rows : 0u;
            fa.has_g = glu ? 1u : 0u;
            fa.rot_u = ta.has_rot_out ? 1u : 0u;
            fa.rot_g = dual ? (tg.has_rot_out ? 1u : 0u) : fa.rot_u;
            fa.dual = dual ? 1u : 0u;
            fa.skip_missing = skip_missing ? 1u : 0u;
            fa.ld_u = ta.pr_max;
            fa.ld_g = dual ? tg.pr_max : ta.pr_max;
            fa.bias_row_s = ep.bias_row_s;
            fa.bias_tok_s = ep.bias_tok_s;
            fa.gbias_row_s = ep.gbias_row_s;
            fa.gbias_tok_s = ep.gbias_tok_s;

            bool owned = true, conc = false;
            Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
            if (!e) return FTQ_ERROR_BACKEND;
            if (prep_a.grouped && !skip_missing) {
                Buffer slots_zero = ta.slots;
                if (dual) {
                    slots_zero = br::checkout_scratch(ctx, cmd, size_t(ta.max_slots) * sizeof(MoeSlotMirror));
                    if (!slots_zero) {
                        if (owned) [e endEncoding];
                        return FTQ_ERROR_OUT_OF_MEMORY;
                    }
                    [e setComputePipelineState:st->moeIntersectDualSlots];
                    [e setBuffer:ta.slots offset:0 atIndex:0];
                    [e setBuffer:tb.slots offset:0 atIndex:1];
                    [e setBuffer:slots_zero offset:0 atIndex:2];
                    [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((ta.max_slots + 127u) / 128u, 1u, 1u)
                      threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    stage_barrier(e, conc, slots_zero);
                }
                Pipeline p_zero_missing = br::ctx_pipeline(ctx, br::CtxPipe::moe_zero_missing_f32);
                if (!p_zero_missing) {
                    if (owned) [e endEncoding];
                    return FTQ_ERROR_BACKEND;
                }
                MoeArgsMirror ma_zero = ma;
                ma_zero.valid_rows = out_rows;
                [e setComputePipelineState:p_zero_missing];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:slots_zero offset:0 atIndex:2];
                [e setBuffer:by offset:off_y atIndex:3];
                [e setBytes:&ma_zero length:sizeof(ma_zero) atIndex:4];
                [e setBuffer:prep_a.work offset:prep_a.off_totals atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(std::min<uint32_t>(n_pairs, 256u), 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            stage_barrier(e, conc, y_rot_u, (y_rot_g != y_rot_u) ? y_rot_g : nil,
                          (prep_a.grouped && !skip_missing) ? by : nil);
            [e setComputePipelineState:(prep_a.grouped ? st->applyFwhtMoeSorted : st->applyFwhtMoePairs)];
            [e setBuffer:y_rot_u offset:0u atIndex:0];
            [e setBuffer:y_rot_g offset:0u atIndex:1];
            [e setBuffer:ta.blob offset:0u atIndex:2];
            [e setBuffer:(dual ? tg.blob : ta.blob) offset:0u atIndex:3];
            [e setBuffer:ta.slots offset:0u atIndex:4];
            [e setBuffer:(dual ? tg.slots : ta.slots) offset:0u atIndex:5];
            [e setBuffer:bids offset:off_ids atIndex:6];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:7];
            [e setBuffer:(prep_a.grouped ? prep_a.work : y_rot_u) offset:(prep_a.grouped ? prep_a.off_sorted : 0u) atIndex:8];
            [e setBuffer:(prep_a.grouped ? prep_a.work : y_rot_u) offset:(prep_a.grouped ? prep_a.off_totals : 0u) atIndex:9];
            [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:10];
            [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:11];
            [e setBuffer:by offset:off_y atIndex:12];
            [e setBytes:&fa length:sizeof(fa) atIndex:13];
            [e setBytes:&ma length:sizeof(ma) atIndex:14];
            [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows) + 127u) / 128u), size_t((uint64_t(n_pairs) + 7u) / 8u), 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (owned) [e endEncoding];
            return FTQ_OK;
        }

        /* General path: nested public MoE GEMMs into tight scratch + one routed apply kernel. */
        EpApplyArgs aa{};
        aa.glu_op = glu_op;
        aa.glu_alpha = ep.glu_alpha;
        aa.glu_limit = ep.glu_limit;
        aa.bias_kind = rb.kind;
        aa.gbias_kind = rgb.kind;
        aa.out_rows = out_rows;
        aa.n_rows = n_pairs;
        aa.skip_missing = skip_missing ? 1u : 0u;
        aa.bias_row_s = ep.bias_row_s;
        aa.bias_tok_s = ep.bias_tok_s;
        aa.gbias_row_s = ep.gbias_row_s;
        aa.gbias_tok_s = ep.gbias_tok_s;
        MetalMoeDesc sub = *desc;
        sub.struct_size = sizeof(MetalMoeDesc);
        sub.y_slot_stride_bytes = 0u;
        sub.y_token_stride_bytes = 0u;
        if (dual && !any_pt) {
            sub.prec_flags = br::harmonize_dual_moe_prec(
                ctx, tbl, tbl_gate, desc->prec_flags, n_tokens, n_pairs).harmonized_prec_flags;
        }

        Buffer src_u = nil, src_g = nil;
        if (!glu) {
            const bool inplace = (rb.kind == FTQ_BIAS_FULL && bb == by && off_bias == off_y);
            if (!inplace) {
                ftq_status s2 = metal_encode_moe_gemm_f32(ctx, tbl, cmd_obj, desc, bids_obj, off_ids,
                                                          be2s_obj, off_expert_to_slot,
                                                          bx_obj, off_x, by_obj, off_y);
                if (s2 != FTQ_OK) return s2;
                aa.u_from_y = 1u;
            } else {
                size_t te = 0u, tbytes = 0u;
                if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(out_rows), &te) ||
                    !ftq_internal::safe_mul_size(te, sizeof(float), &tbytes))
                    return FTQ_ERROR_BAD_SHAPE;
                src_u = br::checkout_scratch(ctx, cmd, tbytes);
                if (!src_u) return FTQ_ERROR_OUT_OF_MEMORY;
                ftq_status s2 = metal_encode_moe_gemm_f32(ctx, tbl, cmd_obj, &sub, bids_obj, off_ids,
                                                          be2s_obj, off_expert_to_slot,
                                                          bx_obj, off_x, src_u, 0u);
                if (s2 != FTQ_OK) return s2;
                aa.ld_u = out_rows;
            }
        } else {
            size_t ue = 0u, ub = 0u, ge = 0u, gb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(ta.rows), &ue) ||
                !ftq_internal::safe_mul_size(ue, sizeof(float), &ub) ||
                !ftq_internal::safe_mul_size(size_t(n_pairs), size_t(out_rows), &ge) ||
                !ftq_internal::safe_mul_size(ge, sizeof(float), &gb))
                return FTQ_ERROR_BAD_SHAPE;
            src_u = br::checkout_scratch(ctx, cmd, ub);
            src_g = dual ? br::checkout_scratch(ctx, cmd, gb) : src_u;
            if (!src_u || !src_g) return FTQ_ERROR_OUT_OF_MEMORY;
            ftq_status s2 = metal_encode_moe_gemm_f32(ctx, tbl, cmd_obj, &sub, bids_obj, off_ids,
                                                      be2s_obj, off_expert_to_slot,
                                                      bx_obj, off_x, src_u, 0u);
            if (s2 != FTQ_OK) return s2;
            if (dual) {
                s2 = metal_encode_moe_gemm_f32(ctx, tbl_gate, cmd_obj, &sub, bids_obj, off_ids,
                                               be2s_obj, off_expert_to_slot,
                                               bx_obj, off_x, src_g, 0u);
                if (s2 != FTQ_OK) return s2;
            }
            aa.has_g = 1u;
            aa.ld_u = ta.rows;
            aa.ld_g = dual ? out_rows : ta.rows;
            aa.u_off = (is_packed && !is_swapped) ? out_rows : 0u;
            aa.g_off = (is_packed && is_swapped) ? out_rows : 0u;
        }

        bool owned = true, conc = false;
        Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
        if (!e) return FTQ_ERROR_BACKEND;
        Buffer valid_apply = ta.slot_valid;
        if (dual) {
            valid_apply = br::checkout_scratch(ctx, cmd, size_t(ta.max_slots));
            if (!valid_apply) {
                if (owned) [e endEncoding];
                return FTQ_ERROR_OUT_OF_MEMORY;
            }
            [e setComputePipelineState:st->moeIntersectDualValid];
            [e setBuffer:ta.slot_valid offset:0 atIndex:0];
            [e setBuffer:tg.slot_valid offset:0 atIndex:1];
            [e setBuffer:valid_apply offset:0 atIndex:2];
            [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((ta.max_slots + 127u) / 128u, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            stage_barrier(e, conc, valid_apply);
        }
        /* Explicit concurrent-encoder buffer barrier before layout-agnostic ep_apply_moe (v3 Section 4.3.E). */
        if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        stage_barrier(e, conc, src_u, (src_g != src_u) ? src_g : nil, by);
        [e setComputePipelineState:st->applyMoe];
        [e setBuffer:(src_u ? src_u : by) offset:(src_u ? 0u : off_y) atIndex:0];
        [e setBuffer:(src_g ? src_g : by) offset:(src_g ? 0u : off_y) atIndex:1];
        [e setBuffer:(bb ? bb : by) offset:(bb ? off_bias : off_y) atIndex:2];
        [e setBuffer:(bgb ? bgb : by) offset:(bgb ? off_gate_bias : off_y) atIndex:3];
        [e setBuffer:by offset:off_y atIndex:4];
        [e setBytes:&aa length:sizeof(aa) atIndex:5];
        [e setBuffer:bids offset:off_ids atIndex:6];
        [e setBuffer:e2s_bind offset:e2s_off atIndex:7];
        [e setBuffer:valid_apply offset:0 atIndex:8];
        [e setBytes:&ma length:sizeof(ma) atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows) + 63u) / 64u), size_t((uint64_t(n_pairs) + 3u) / 4u), 1u)
          threadsPerThreadgroup:MTLSizeMake(64u, 4u, 1u)];
        if (owned) [e endEncoding];
        return FTQ_OK;
    }
}

ftq_status metal_encode_moe_gemm_f32_weighted_reduce(
    ftq_metal_ctx *ctx, const ftq_metal_moe_part *tbl, Command cmd_obj, const MetalMoeDesc *desc,
    Buffer bids_obj, size_t off_ids, Buffer be2s_obj, size_t off_expert_to_slot,
    Buffer bx_obj, size_t off_x, Buffer bprobs_obj, size_t off_probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    Buffer bres_obj, size_t off_residual, uint64_t residual_row_stride_bytes,
    Buffer by_obj, size_t off_y, uint64_t y_row_stride_bytes) {
    if (!desc || !cmd_obj) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(MetalMoeDesc) || desc->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const uint8_t *raw_desc = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = sizeof(MetalMoeDesc); i < desc->struct_size; ++i) {
        if (raw_desc[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t flags = desc->flags;
    const uint32_t prec_flags = desc->prec_flags;
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(prec_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return prec_st;
    if (flags != 0u || (prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    if (desc->y_slot_stride_bytes != 0ull || desc->y_token_stride_bytes != 0ull) return FTQ_ERROR_INVALID_ARG;
    br::MoeTableView ta{};
    if (!ctx || !br::moe_table_view(ctx, tbl, &ta)) return FTQ_ERROR_INVALID_ARG;
    void *mtl_buf_ids = (__bridge void *)bids_obj;
    void *mtl_buf_expert_to_slot = (__bridge void *)be2s_obj;
    void *mtl_buf_x = (__bridge void *)bx_obj;
    void *mtl_buf_probs = (__bridge void *)bprobs_obj;
    void *mtl_buf_residual = (__bridge void *)bres_obj;
    void *mtl_buf_y = (__bridge void *)by_obj;
    if ((mtl_buf_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if (!mtl_buf_expert_to_slot && off_expert_to_slot != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!mtl_buf_residual && (off_residual != 0u || residual_row_stride_bytes != 0ull)) return FTQ_ERROR_INVALID_ARG;
    if ((desc->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (probs_slot_stride_bytes % sizeof(float)) != 0ull ||
        (probs_token_stride_bytes % sizeof(float)) != 0ull ||
        (residual_row_stride_bytes % sizeof(float)) != 0ull ||
        (y_row_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical = desc->n_logical_experts;
    const uint32_t out_rows = ta.rows;

    @autoreleasepool {
        Command cmd = cmd_obj;
        id<MTLDevice> dev = br::ctx_device(ctx);
        if (cmd.device != dev) return FTQ_ERROR_INVALID_ARG;
        if (n_tokens == 0u || out_rows == 0u) return FTQ_OK;
        if (top_k == 0u || n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
        if (!mtl_buf_ids || !mtl_buf_x || !mtl_buf_probs || !mtl_buf_y) return FTQ_ERROR_INVALID_ARG;
        if ((!ta.is_pt && !ta.uniform_rate) || ta.has_rot_in || ta.has_rot_out) return FTQ_ERROR_UNSUPPORTED;

        const bool is_apple10 = br::ctx_is_apple10(ctx);
        const SpecKey mkey = ta.is_pt ? SpecKey{} : moe_spec_key(is_apple10, ta, nullptr, /*is_weighted_reduce=*/true);
        const bool force_reduce_tg_lut =
            !is_apple10 && (ta.e2m1_clut_override != 1) && ta.single_unique_lut && (ta.u_lut_entries <= 1024u);
        const bool clut = !ta.is_pt && !force_reduce_tg_lut && !mkey.generic && mkey.clut_fits_64k &&
                          (mkey.gemv_is_e2m1 ? mkey.e2m1_clut
                                             : (mkey.nc < 32u || mkey.fine_bits <= 1u || mkey.fine_bits == 4u));
        const bool bind_e2m1_reduce = !ta.is_pt && clut && mkey.gemv_is_e2m1;

        const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
        if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
        const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
        if (ids_tok_b < ids_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t x_slot_min_b = uint64_t(ta.cols) * sizeof(float);
        const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
        if (x_slot_b < x_slot_min_b) return FTQ_ERROR_INVALID_ARG;
        if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
        const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
        if (x_tok_b < x_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t p_slot_b = probs_slot_stride_bytes ? probs_slot_stride_bytes : uint64_t(sizeof(float));
        if (uint64_t(top_k) > UINT64_MAX / p_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t p_tok_min_b = uint64_t(top_k) * p_slot_b;
        const uint64_t p_tok_b = probs_token_stride_bytes ? probs_token_stride_bytes : p_tok_min_b;
        if (p_tok_b < p_tok_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t y_row_min_b = uint64_t(out_rows) * sizeof(float);
        const uint64_t res_row_b = mtl_buf_residual
                                       ? (residual_row_stride_bytes ? residual_row_stride_bytes : y_row_min_b)
                                       : 0ull;
        if (mtl_buf_residual && res_row_b < y_row_min_b) return FTQ_ERROR_INVALID_ARG;
        const uint64_t y_row_b = y_row_stride_bytes ? y_row_stride_bytes : y_row_min_b;
        if (y_row_b < y_row_min_b) return FTQ_ERROR_INVALID_ARG;

        const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
        const uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
        const uint64_t tail_p_b = uint64_t(top_k - 1u) * p_slot_b + sizeof(float);
        if (n_tokens > 1u &&
            (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_p_b) / p_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - y_row_min_b) / y_row_b ||
             (mtl_buf_residual && uint64_t(n_tokens - 1u) > (UINT64_MAX - y_row_min_b) / res_row_b))) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint64_t span_ids_b = uint64_t(n_tokens - 1u) * ids_tok_b + tail_ids_b;
        const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
        const uint64_t span_p_b = uint64_t(n_tokens - 1u) * p_tok_b + tail_p_b;
        const uint64_t span_res_b = mtl_buf_residual ? (uint64_t(n_tokens - 1u) * res_row_b + y_row_min_b) : 0ull;
        const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_row_b + y_row_min_b;
        if (span_ids_b > SIZE_MAX || span_x_b > SIZE_MAX || span_p_b > SIZE_MAX ||
            span_res_b > SIZE_MAX || span_y_b > SIZE_MAX) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        size_t n_pairs_sz = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) ||
            n_pairs_sz > (UINT32_MAX - 256u)) {
            return FTQ_ERROR_BAD_SHAPE;
        }

        Buffer bids = (__bridge id<MTLBuffer>)mtl_buf_ids;
        Buffer be2s = mtl_buf_expert_to_slot ? (__bridge id<MTLBuffer>)mtl_buf_expert_to_slot : nil;
        Buffer bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        Buffer bp = (__bridge id<MTLBuffer>)mtl_buf_probs;
        Buffer bres = mtl_buf_residual ? (__bridge id<MTLBuffer>)mtl_buf_residual : nil;
        Buffer by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (bids.device != dev || bx.device != dev || bp.device != dev || by.device != dev ||
            (be2s && be2s.device != dev) || (bres && bres.device != dev)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if ((off_ids & 3u) != 0u || (off_x & 3u) != 0u || (off_probs & 3u) != 0u || (off_y & 3u) != 0u ||
            (be2s && (off_expert_to_slot & 3u) != 0u) || (bres && (off_residual & 3u) != 0u)) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        if (!span_ok(bids, off_ids, span_ids_b) || !span_ok(bx, off_x, span_x_b) ||
            !span_ok(bp, off_probs, span_p_b) || !span_ok(by, off_y, span_y_b) ||
            (bres && !span_ok(bres, off_residual, span_res_b))) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        size_t e2s_bytes = 0u;
        if (be2s) {
            if (!ftq_internal::safe_mul_size(size_t(n_logical), sizeof(int32_t), &e2s_bytes)) return FTQ_ERROR_BAD_SHAPE;
            if (!span_ok(be2s, off_expert_to_slot, e2s_bytes)) return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        const bool y_aliases_inputs =
            ((by == bids) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_ids, span_ids_b)) ||
            (be2s && (by == be2s) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_expert_to_slot, e2s_bytes)) ||
            ((by == bx) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_x, span_x_b)) ||
            ((by == bp) && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_probs, span_p_b));
        if (y_aliases_inputs) return FTQ_ERROR_INVALID_ARG;
        if (bres && by == bres && ftq_internal::byte_ranges_overlap(off_y, span_y_b, off_residual, span_res_b)) {
            if (!(off_y == off_residual && (n_tokens <= 1u || y_row_b == res_row_b))) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }

        if (ta.is_pt) {
            return br::encode_pt_moe_weighted_reduce(
                ctx, tbl, cmd, desc, bids, off_ids, be2s, off_expert_to_slot,
                bx, off_x, bp, off_probs, probs_slot_stride_bytes, probs_token_stride_bytes,
                bres, off_residual, residual_row_stride_bytes, by, off_y, y_row_stride_bytes);
        }

        FTQEpilogueState *st = epilogue_state(ctx);
        if (!st || !ensure_moe_pipelines(st, dev)) return FTQ_ERROR_BACKEND;

        /* Fast Grouped Tensor weighted-reduce path for prefill batches (T >= 16 or EXEC_PREFILL):
         * computes expert-grouped matmul2d into scratch [n_pairs, pr_max] + 1 lightweight weighted-sum reduce kernel
         * (~5-6x faster than streaming expert weights per token at T >= 32-256!). */
        if ((desc->prec_flags & (FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8)) != 0u) {
            br::MoeGroupedPlan gp = br::resolve_moe_grouped_plan(
                ctx, tbl, desc->prec_flags, n_tokens, uint32_t(n_pairs_sz));
            size_t ys_elems = 0u, ys_bytes = 0u;
            if (gp.grouped &&
                ftq_internal::safe_mul_size(n_pairs_sz, size_t(out_rows), &ys_elems) &&
                ftq_internal::safe_mul_size(ys_elems, sizeof(float), &ys_bytes) &&
                ys_bytes <= (128ull << 20)) {
                Buffer y_slots = br::checkout_scratch(ctx, cmd, ys_bytes);
                if (y_slots) {
                    ftq_metal_internal::MetalMoeDesc sub_desc = *desc;
                    sub_desc.flags = desc->flags | FTQ_MOE_SKIP_MISSING;
                    sub_desc.y_slot_stride_bytes = uint64_t(out_rows) * sizeof(float);
                    sub_desc.y_token_stride_bytes = uint64_t(top_k) * sub_desc.y_slot_stride_bytes;
                    ftq_status gst = metal_encode_moe_gemm_f32(
                        ctx, tbl, cmd, &sub_desc, bids, off_ids, be2s, off_expert_to_slot,
                        bx, off_x, y_slots, 0u);
                    if (gst != FTQ_OK) return gst;

                    MoeArgsMirror ma_s{};
                    ma_s.n_pairs = uint32_t(n_pairs_sz);
                    ma_s.top_k = top_k;
                    ma_s.n_x_slots = n_x_slots;
                    ma_s.n_slots = ta.max_slots;
                    ma_s.n_logical_experts = n_logical;
                    ma_s.valid_rows = ta.rows;
                    ma_s.valid_cols = ta.cols;
                    ma_s.ids_slot_s = ids_slot_b;
                    ma_s.ids_tok_s = ids_tok_b;
                    ma_s.x_slot_s = x_slot_b;
                    ma_s.x_tok_s = x_tok_b;
                    ma_s.pc_max = ta.pc_max;
                    ma_s.pr_max = ta.pr_max;

                    EpMoeReduceArgs ra_s{};
                    ra_s.out_rows = out_rows;
                    ra_s.has_residual = bres ? 1u : 0u;
                    ra_s.probs_slot_s = p_slot_b;
                    ra_s.probs_tok_s = p_tok_b;
                    ra_s.res_row_s = res_row_b / sizeof(float);
                    ra_s.y_row_s = y_row_b / sizeof(float);

                    Buffer e2s_bind = be2s ? be2s : bids;
                    const size_t e2s_off = be2s ? off_expert_to_slot : off_ids;
                    bool owned = true, conc = false;
                    Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
                    if (!e) return FTQ_ERROR_BACKEND;
                    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    stage_barrier(e, conc, y_slots, by);
                    [e setComputePipelineState:st->moeWeightedSumSlots];
                    [e setBuffer:y_slots offset:0 atIndex:0];
                    [e setBuffer:bids offset:off_ids atIndex:1];
                    [e setBuffer:e2s_bind offset:e2s_off atIndex:2];
                    [e setBuffer:bp offset:off_probs atIndex:3];
                    [e setBuffer:(bres ? bres : by) offset:(bres ? off_residual : off_y) atIndex:4];
                    [e setBuffer:by offset:off_y atIndex:5];
                    [e setBytes:&ma_s length:sizeof(ma_s) atIndex:6];
                    [e setBytes:&ra_s length:sizeof(ra_s) atIndex:7];
                    [e setBuffer:ta.blob offset:0 atIndex:8];
                    [e setBuffer:ta.row_rates_pool offset:0 atIndex:9];
                    [e setBuffer:ta.scales_pool offset:0 atIndex:10];
                    [e setBuffer:ta.lut_half2_pool offset:0 atIndex:11];
                    [e setBuffer:ta.slots offset:0 atIndex:12];
                    [e setBuffer:bx offset:off_x atIndex:13];
                    [e dispatchThreadgroups:MTLSizeMake(size_t((uint64_t(out_rows) + 15u) / 16u),
                                                       size_t((uint64_t(n_tokens) + 7u) / 8u), 1u)
                      threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    if (owned) [e endEncoding];
                    return FTQ_OK;
                }
            }
        }

        const EpPipes *pp = nullptr;
        if (!get_pipes(st, dev, EpKind::Reduce, mkey, &pp)) return FTQ_ERROR_BACKEND;

        const uint32_t n_tr = uint32_t((uint64_t(out_rows) + 15u) / 16u);
        const uint32_t tokens_for_split = (exec_mode == FTQ_EXEC_DECODE) ? 1u : n_tokens;
        const auto &red_pipes = clut ? pp->moeReduce : pp->moeReduceDev;
        uint32_t vi = 0u;
        if (uint64_t(n_tr) * uint64_t(tokens_for_split) * 8ull < 2048ull && red_pipes[1] &&
            red_pipes[1].maxTotalThreadsPerThreadgroup >= 512u) {
            vi = 1u;
        }
        Pipeline p_reduce = red_pipes[vi];
        const uint32_t nsg = 8u << vi;
        if (!p_reduce || p_reduce.maxTotalThreadsPerThreadgroup < 32u * nsg) return FTQ_ERROR_BACKEND;

        MoeArgsMirror ma{};
        ma.n_pairs = uint32_t(n_pairs_sz);
        ma.top_k = top_k;
        ma.n_x_slots = n_x_slots;
        ma.n_slots = ta.max_slots;
        ma.n_logical_experts = n_logical;
        ma.valid_rows = ta.rows;
        ma.valid_cols = ta.cols;
        ma.flags = 0u;
        ma.ids_slot_s = ids_slot_b;
        ma.ids_tok_s = ids_tok_b;
        ma.x_slot_s = x_slot_b;
        ma.x_tok_s = x_tok_b;
        ma.pc_max = ta.pc_max;
        ma.pr_max = ta.pr_max;

        const bool use_tg_lut = (!clut && ta.single_unique_lut && ta.u_lut_entries <= 1024u);
        EpMoeReduceArgs ra_args{};
        ra_args.out_rows = out_rows;
        ra_args.has_residual = (bres ? 1u : 0u) | (use_tg_lut ? 2u : 0u);
        ra_args.probs_slot_s = p_slot_b;
        ra_args.probs_tok_s = p_tok_b;
        ra_args.res_row_s = res_row_b / sizeof(float);
        ra_args.y_row_s = y_row_b / sizeof(float);

        Buffer e2s_bind = be2s ? be2s : bids;
        const size_t e2s_off = be2s ? off_expert_to_slot : off_ids;
        bool owned = true, conc = false;
        Encoder e = br::acquire_encoder(ctx, cmd, &owned, &conc);
        if (!e) return FTQ_ERROR_BACKEND;
        [e setComputePipelineState:p_reduce];
        bind_moe_table(e, ta, 0u, false, bind_e2m1_reduce);
        [e setBuffer:bids offset:off_ids atIndex:5];
        [e setBuffer:e2s_bind offset:e2s_off atIndex:6];
        [e setBuffer:bx offset:off_x atIndex:7];
        [e setBuffer:bp offset:off_probs atIndex:8];
        [e setBuffer:(bres ? bres : by) offset:(bres ? off_residual : off_y) atIndex:9];
        [e setBuffer:by offset:off_y atIndex:10];
        [e setBytes:&ma length:sizeof(ma) atIndex:11];
        [e setBytes:&ra_args length:sizeof(ra_args) atIndex:12];
        [e setThreadgroupMemoryLength:NSUInteger((use_tg_lut ? 4096u : 0u) + nsg * 16u * sizeof(float)) atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(n_tr, n_tokens, 1u) threadsPerThreadgroup:MTLSizeMake(32u * nsg, 1u, 1u)];
        if (owned) [e endEncoding];
        return FTQ_OK;
    }
}

} // namespace ftq_metal_internal
