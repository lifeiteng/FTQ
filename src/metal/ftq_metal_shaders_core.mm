// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ Apple Metal backend shader sources, part 1: the common MSL prelude (argument mirrors, function constants,
// ring trellis state helpers) and the core library (dense GEMV, stored / rotated decode, i8 dequant, FWHT).
// The shaders are embedded so clients need no bundle resources. ftq_metal_context.mm compiles
// kShaderCommon + "\n" + kShaderCore + kShaderGemmMoe; kShaderCore and kShaderGemmMoe are one contiguous
// MSL source split across two translation units, so keep them byte-adjacent (no separator).
#include "ftq_metal_internal.hpp"

namespace ftq_metal_internal {

const char kShaderCommon[] = R"FTQ(
#include <metal_stdlib>
using namespace metal;
constant ushort static_nc [[function_constant(0)]];
constant ushort static_fine_bits [[function_constant(1)]];
constant bool variable_rate [[function_constant(2)]];
struct TileRowRate { ulong word_offset; float fine_delta; ushort nc, fine_bits; };
struct RowTileCfg {
    uint  rows;
    uint  cols;
    uint  pc;
    uint  nc;
    uint  fb;
    uint  tile_bytes;
    float fine_delta;
    uint  lut_shift;
    uint  lut_mask;
    uint  rot_in;
    uint  dst_stride_elems;
    uint  n_rows_gather;
};
struct I8RowParam { float dst_scale; float rscale; float inv; uint is_grid; };
struct MetalMoeSlot {
    ulong payload_off_words;
    ulong scales_off_elems;
    ulong row_rates_off_elems;
    ulong lut_off_elems;
    ulong lut_half2_off_elems;
    ulong lut_i8_off_elems;
    ulong signs_in_off_bytes;
    ulong signs_out_off_bytes;
    uint  pr;
    uint  pc;
    uint  flags;
    uint  lut_shift;
    uint  lut_mask;
    ushort nc;
    ushort fine_bits;
    uchar is_var;
    uchar valid;
    ushort pad0;
    uint  pad1;
};
struct MetalMoePtSlot {
    ulong payload_off_bytes;
    ulong scales_off_bytes;
    ulong sidecar_off_bytes;
    ulong sidecar_row_scales_off_elems;
    float global_scale;
    uint  rows;
    uint  cols;
    uint  scale_rows;
    uint  scale_cols;
    uint  pt_kind;
    uint  scale_kind;
    uint  block_rows;
    uint  block_cols;
    uint  valid;
    uint  w8a8_eligible;
    uint  pad0;
};
static_assert(sizeof(MetalMoePtSlot) == 80, "MetalMoePtSlot size must be 80");
static_assert(alignof(MetalMoePtSlot) == 8, "MetalMoePtSlot align must be 8");
static_assert(__builtin_offsetof(MetalMoePtSlot, payload_off_bytes) == 0, "payload_off_bytes");
static_assert(__builtin_offsetof(MetalMoePtSlot, scales_off_bytes) == 8, "scales_off_bytes");
static_assert(__builtin_offsetof(MetalMoePtSlot, sidecar_off_bytes) == 16, "sidecar_off_bytes");
static_assert(__builtin_offsetof(MetalMoePtSlot, sidecar_row_scales_off_elems) == 24, "sidecar_row_scales_off_elems");
static_assert(__builtin_offsetof(MetalMoePtSlot, global_scale) == 32, "global_scale");
static_assert(__builtin_offsetof(MetalMoePtSlot, valid) == 68, "valid");
static_assert(__builtin_offsetof(MetalMoePtSlot, w8a8_eligible) == 72, "w8a8_eligible");
static_assert(__builtin_offsetof(MetalMoePtSlot, pad0) == 76, "pad0");

struct PtDenseCfg {
    uint  rows;
    uint  cols;
    uint  pad_k;
    uint  batch;
    uint  pt_kind;
    uint  scale_kind;
    uint  eff_br;
    uint  eff_bc;
    uint  scale_rows;
    uint  scale_cols;
    float global_scale;
    uint  aux;
};
static_assert(sizeof(PtDenseCfg) == 48, "PtDenseCfg size must be 48");
struct MetalMoeTile {
    uint slot;
    uint pos_start;
    uint m_len;
    uint pad;
};
struct MetalMoeArgs {
    uint  n_pairs;
    uint  top_k;
    uint  n_x_slots;
    uint  n_slots;
    uint  n_logical_experts;
    uint  valid_rows;
    uint  valid_cols;
    uint  flags;
    ulong ids_slot_s;
    ulong ids_tok_s;
    ulong x_slot_s;
    ulong x_tok_s;
    ulong y_slot_s;
    ulong y_tok_s;
    uint  x_is_rot_buf;
    uint  y_is_rot_buf;
    uint  pc_max;
    uint  pr_max;
    uint  max_m_tiles;
    uint  tile_m;
};
constant uint lut_shift [[function_constant(3)]];
constant uint lut_mask [[function_constant(4)]];
constant uint tiles_per_row [[function_constant(5)]];
constant bool lut_is_e2m1_fc [[function_constant(6)]];
constant bool lut_is_e2m1 = is_function_constant_defined(lut_is_e2m1_fc) ? lut_is_e2m1_fc : false;

// 0-ULP branchless normal-only SWAR: packed byte b -> unsigned half2(0.25 * E2M1(b & 7), 0.25 * E2M1(b >> 4)).
inline uint unpack_e2m1_norm_h2_bits(uchar b) {
    constexpr uint kNib = 0xFEDCBA80u;
    uint ub = uint(b);
    uint n0 = (kNib >> ((ub & 7u) << 2u)) & 0xFu;
    uint n1 = (kNib >> ((ub >> 2u) & 0x1Cu)) & 0xFu;
    uint pair = (n0 << 9u) | (n1 << 25u);
    return pair | ((pair & 0x10001000u) << 1u);
}

// 3-op subnormal SWAR: packed byte b -> unsigned half2(E2M1(b & 7) * 2^-14, E2M1(b >> 4) * 2^-14);
// exact 0.25 * E2M1(code) after multiplying the row coarse accumulator once by 4096.0f.
inline uint unpack_e2m1_sub_h2_bits(uchar b) {
    uint ub = uint(b);
    return ((ub & 0x70u) << 21u) | ((ub & 0x07u) << 9u);
}

inline uint4 unpack_e2m1_u32_to_h2x4(uint b4) {
    return uint4(unpack_e2m1_norm_h2_bits(uchar(b4 & 0xFFu)),
                 unpack_e2m1_norm_h2_bits(uchar((b4 >> 8u) & 0xFFu)),
                 unpack_e2m1_norm_h2_bits(uchar((b4 >> 16u) & 0xFFu)),
                 unpack_e2m1_norm_h2_bits(uchar(b4 >> 24u)));
}

inline uint4 load_lut_h2x4_dev(device const void *lut_raw, uint i4) {
    return lut_is_e2m1 ? unpack_e2m1_u32_to_h2x4(((device const uint *)lut_raw)[i4])
                       : ((device const uint4 *)lut_raw)[i4];
}

inline uint4 load_lut_h2x4_const(constant const void *lut_raw, uint i4) {
    return lut_is_e2m1 ? unpack_e2m1_u32_to_h2x4(((constant const uint *)lut_raw)[i4])
                       : ((constant const uint4 *)lut_raw)[i4];
}

inline device const void *advance_lut_pool_dev(device const void *pool, ulong off_elems) {
    return lut_is_e2m1 ? (device const void *)(((device const uchar *)pool) + off_elems)
                       : (device const void *)(((device const uint *)pool) + off_elems);
}

inline constant const void *advance_lut_pool_const(constant const void *pool, ulong off_elems) {
    return lut_is_e2m1 ? (constant const void *)(((constant const uchar *)pool) + off_elems)
                       : (constant const void *)(((constant const uint *)pool) + off_elems);
}

struct PackedE2M1NormConstLut {
    constant const uchar *p;
    inline uint operator[](uint idx) const { return unpack_e2m1_norm_h2_bits(p[idx]); }
};

struct PackedE2M1SubConstLut {
    constant const uchar *p;
    inline uint operator[](uint idx) const { return unpack_e2m1_sub_h2_bits(p[idx]); }
};

// Replicate 1024-byte packed E2M1 LUT into 4096-byte 4-way bank-partitioned threadgroup layout:
// copy c in 0..3 (assigned by quad (lane >> 3) & 3) owns TG banks [8*c, 8*c + 7].
inline void fill_lut_rep4_tg(device const uchar *lut_e2m1, threadgroup uchar *lut_rep4, uint tid) {
    if (tid < 64u) {
        uint4 v = ((device const uint4 *)lut_e2m1)[tid];
        uint stripe = tid >> 1u;
        uint half16 = tid & 1u;
        threadgroup uint4 *dst = (threadgroup uint4 *)(lut_rep4 + (stripe << 7u)) + half16;
        dst[0] = v;
        dst[2] = v;
        dst[4] = v;
        dst[6] = v;
    }
}

inline float ldexp_pow2_f32(float x, int delta_exp) {
    uint u = as_type<uint>(x);
    uint sign = u & 0x80000000u;
    int exp = int((u >> 23u) & 0xFFu);
    uint mant = u & 0x007FFFFFu;
    if (exp == 255 || (exp == 0 && mant == 0u)) return x;
    if (exp == 0) {
        int lz = clz(mant) - 8;
        mant = (mant << uint(lz)) & 0x007FFFFFu;
        exp = 1 - lz;
    }
    int new_exp = exp + delta_exp;
    if (new_exp >= 255) return as_type<float>(sign | 0x7F800000u);
    if (new_exp > 0) return as_type<float>(sign | (uint(new_exp) << 23u) | mant);
    int shift = 1 - new_exp;
    if (shift > 25) return as_type<float>(sign);
    uint full_mant = 0x00800000u | mant;
    uint half_bit = 1u << (shift - 1);
    uint rem_mask = (1u << shift) - 1u;
    uint rounded = (full_mant >> shift) + (((full_mant & rem_mask) > half_bit ||
                    ((full_mant & rem_mask) == half_bit && ((full_mant >> shift) & 1u) != 0u)) ? 1u : 0u);
    return as_type<float>(sign | rounded);
}

inline int binary_exponent_f32(uint magnitude) {
    int exp = int(magnitude >> 23u);
    return exp != 0 ? exp - 127 : -118 - int(clz(magnitude));
}

// Apply both scale factors without overflowing or losing a representable product in the first multiply.
inline float scale_dot(float dot, float wa, float xa) {
    uint db = as_type<uint>(dot);
    uint wb = as_type<uint>(wa);
    uint xb = as_type<uint>(xa);
    uint du = db & 0x7FFFFFFFu;
    uint wu = wb & 0x7FFFFFFFu;
    uint xu = xb & 0x7FFFFFFFu;
    uint lo = min(du, min(wu, xu));
    uint hi = max(du, max(wu, xu));
    if ((lo >= 0x2B800000u && hi < 0x54000000u) || hi >= 0x7F800000u)
        return (dot * wa) * xa;
    if (lo == 0u) return as_type<float>((db ^ wb ^ xb) & 0x80000000u);
    int de = binary_exponent_f32(du);
    int we = binary_exponent_f32(wu);
    int xe = binary_exponent_f32(xu);
    float mant = ldexp_pow2_f32(dot, -de) * ldexp_pow2_f32(wa, -we) * ldexp_pow2_f32(xa, -xe);
    return ldexp_pow2_f32(mant, de + we + xe);
}

inline float scale_w8a8_dot(int dot_i32, float ws, float xs) {
    float v = float(dot_i32) * 0.015625f;
    int shift = 0;
    uint wu = as_type<uint>(ws) & 0x7FFFFFFFu;
    uint xu = as_type<uint>(xs) & 0x7FFFFFFFu;
    if (wu > 0u && wu < 0x21800000u) {
        ws = ldexp_pow2_f32(ws, 64);
        shift -= 64;
    } else if (wu > 0x5D800000u && wu < 0x7F800000u) {
        ws = ldexp_pow2_f32(ws, -64);
        shift += 64;
    }
    if (xu > 0u && xu < 0x21800000u) {
        xs = ldexp_pow2_f32(xs, 64);
        shift -= 64;
    } else if (xu > 0x5D800000u && xu < 0x7F800000u) {
        xs = ldexp_pow2_f32(xs, -64);
        shift += 64;
    }
    float res = (fabs(ws) > fabs(xs)) ? ((v * xs) * ws) : ((v * ws) * xs);
    return (shift != 0) ? ldexp_pow2_f32(res, shift) : res;
}

// Dekker fma double-single ratio round((x * 127.0) / m) matching Core double arithmetic even on exact 0.5 ties.
inline float quant_i8_exact_ratio(float x, float m) {
    float p_hi = x * 127.0f;
    float p_lo = fma(x, 127.0f, -p_hi);
    float q_hi = p_hi / m;
    float rem = fma(-q_hi, m, p_hi) + p_lo;
    float q_lo = rem / m;
    float q_int = rint(q_hi);
    float diff = q_hi - q_int;
    if (fabs(diff) == 0.5f) {
        if (diff > 0.0f && q_lo > 0.0f) return q_int + 1.0f;
        if (diff < 0.0f && q_lo < 0.0f) return q_int - 1.0f;
        return q_int;
    }
    float frac = diff + q_lo;
    if (frac > 0.5f) return q_int + 1.0f;
    if (frac < -0.5f) return q_int - 1.0f;
    if (frac == 0.5f || frac == -0.5f) {
        long qi = long(q_int);
        if ((qi & 1L) != 0L) return q_int + (frac > 0.0f ? 1.0f : -1.0f);
    }
    return q_int;
}

// ---------- Native FP4/FP8 Pass-Through Tables & Bit-Exact Decoders ----------
// 512-byte constant FP8 E4M3FN -> binary16 bit table (0-ULP exact for all 254 finite values; 0x7F/0xFF -> +0.0h).
constant ushort kE4M3ToHalfBits[256] = {
    0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
    0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, 0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
    0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, 0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x0000u,
    0x8000u, 0x9800u, 0x9C00u, 0x9E00u, 0xA000u, 0xA100u, 0xA200u, 0xA300u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
    0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
    0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
    0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
    0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
    0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0xCF80u,
    0xD000u, 0xD080u, 0xD100u, 0xD180u, 0xD200u, 0xD280u, 0xD300u, 0xD380u, 0xD400u, 0xD480u, 0xD500u, 0xD580u, 0xD600u, 0xD680u, 0xD700u, 0xD780u,
    0xD800u, 0xD880u, 0xD900u, 0xD980u, 0xDA00u, 0xDA80u, 0xDB00u, 0xDB80u, 0xDC00u, 0xDC80u, 0xDD00u, 0xDD80u, 0xDE00u, 0xDE80u, 0xDF00u, 0x0000u,
};

constant half  kPtE2M1Half[16]  = { 0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
                                   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h };
constant float kPtE2M1F32[16]   = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };
constant uchar kPtE2M1MagX2[8]  = { 0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u };

inline half pt_e4m3_to_half(uchar b) {
    return as_type<half>(kE4M3ToHalfBits[b]);
}

inline float pt_e4m3_to_f32(uchar b) {
    return float(as_type<half>(kE4M3ToHalfBits[b]));
}

inline uint pt_decode_e8m0_bits(uchar e) {
    if (e == 0u) return 0x00400000u;
    if (e == 0xFFu) return 0u;
    return uint(e) << 23u;
}

inline float pt_decode_e8m0_f32(uchar e) {
    return as_type<float>(pt_decode_e8m0_bits(e));
}

inline uint pt_f16_bits_to_f32_bits(ushort h) {
    uint sign = (uint(h) & 0x8000u) << 16u;
    uint exp  = (uint(h) >> 10u) & 0x1Fu;
    uint mant = uint(h) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return sign;
        int lz = int(clz(mant)) - 21;
        uint f_exp = uint(113 - lz);
        uint f_mant = ((mant << uint(lz)) & 0x03FFu) << 13u;
        return sign | (f_exp << 23u) | f_mant;
    }
    if (exp == 31u) {
        return sign | 0x7F800000u | (mant << 13u);
    }
    return sign | ((exp + 112u) << 23u) | (mant << 13u);
}

inline uint pt_load_scale_f32_bits(device const uchar *scales, ulong idx, uint scale_kind) {
    if (scale_kind == 2u) { /* FTQ_SCALE_E8M0 */
        return pt_decode_e8m0_bits(scales[idx]);
    } else if (scale_kind == 3u) { /* FTQ_SCALE_FP8_E4M3 */
        return as_type<uint>(pt_e4m3_to_f32(scales[idx]));
    } else if (scale_kind == 0u) { /* FTQ_SCALE_FP16 */
        device const ushort *sp16 = (device const ushort *)scales;
        return pt_f16_bits_to_f32_bits(sp16[idx]);
    } else { /* FTQ_SCALE_FP32 */
        device const uint *sp32 = (device const uint *)scales;
        return sp32[idx];
    }
}

inline float pt_load_scale_f32(device const uchar *scales, ulong idx, uint scale_kind) {
    return as_type<float>(pt_load_scale_f32_bits(scales, idx, scale_kind));
}

// FTZ-safe single-RNE IEEE F32 multiply/divide preserving subnormal inputs and exact subnormal outputs
// without double rounding (extended 64-bit integer significand + guard/round/sticky).
inline uint pt_f32_mul_ieee_bits(uint ab, uint bb) {
    uint au = ab & 0x7FFFFFFFu;
    uint bu = bb & 0x7FFFFFFFu;
    uint sgn = (ab ^ bb) & 0x80000000u;
    if (au >= 0x7F800000u || bu >= 0x7F800000u) return as_type<uint>(as_type<float>(ab) * as_type<float>(bb));
    if (au == 0u || bu == 0u) return sgn;
    uint ea_raw = au >> 23u, eb_raw = bu >> 23u;
    if (ea_raw >= 32u && eb_raw >= 32u && (ea_raw + eb_raw) >= 159u && (ea_raw + eb_raw) <= 350u) {
        return as_type<uint>(as_type<float>(ab) * as_type<float>(bb));
    }
    int ea, eb;
    uint ma, mb;
    if (ea_raw == 0u) {
        int lz = int(clz(au)) - 8;
        ma = au << uint(lz);
        ea = -126 - lz;
    } else {
        ma = (au & 0x7FFFFFu) | 0x800000u;
        ea = int(ea_raw) - 127;
    }
    if (eb_raw == 0u) {
        int lz = int(clz(bu)) - 8;
        mb = bu << uint(lz);
        eb = -126 - lz;
    } else {
        mb = (bu & 0x7FFFFFu) | 0x800000u;
        eb = int(eb_raw) - 127;
    }
    ulong prod = ulong(ma) * ulong(mb); // 47 or 48 bits
    int exp_res = ea + eb;
    if ((prod & (1ull << 47u)) != 0ull) {
        ++exp_res;
    } else {
        prod <<= 1ull; // normalize MSB to bit 47
    }
    if (exp_res > 127) return sgn | 0x7F800000u;
    if (exp_res >= -126) {
        uint q = uint(prod >> 24u);
        ulong rem = prod & ((1ull << 24u) - 1ull);
        ulong half_bit = 1ull << 23u;
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            ++q;
            if (q == 0x01000000u) {
                q >>= 1u;
                ++exp_res;
                if (exp_res > 127) return sgn | 0x7F800000u;
            }
        }
        return sgn | (uint(exp_res + 127) << 23u) | (q & 0x7FFFFFu);
    }
    int sh_i = 24 + (-126 - exp_res);
    if (sh_i > 48) return sgn;
    uint sh = uint(sh_i);
    uint q = (sh == 48u) ? 0u : uint(prod >> sh);
    ulong rem = (sh == 48u) ? prod : (prod & ((1ull << sh) - 1ull));
    ulong half_bit = 1ull << (sh - 1u);
    if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
        ++q;
    }
    return sgn | q;
}

inline uint pt_f32_div_ieee_bits(uint ab, uint bb) {
    uint au = ab & 0x7FFFFFFFu;
    uint bu = bb & 0x7FFFFFFFu;
    uint sgn = (ab ^ bb) & 0x80000000u;
    if (au >= 0x7F800000u || bu >= 0x7F800000u || bu == 0u) return as_type<uint>(as_type<float>(ab) / as_type<float>(bb));
    if (au == 0u) return sgn;
    uint ea_raw = au >> 23u, eb_raw = bu >> 23u;
    if (ea_raw >= 32u && eb_raw >= 32u && (int(ea_raw) - int(eb_raw)) >= -95 && (int(ea_raw) - int(eb_raw)) <= 95) {
        return as_type<uint>(as_type<float>(ab) / as_type<float>(bb));
    }
    int ea, eb;
    uint ma, mb;
    if (ea_raw == 0u) {
        int lz = int(clz(au)) - 8;
        ma = au << uint(lz);
        ea = -126 - lz;
    } else {
        ma = (au & 0x7FFFFFu) | 0x800000u;
        ea = int(ea_raw) - 127;
    }
    if (eb_raw == 0u) {
        int lz = int(clz(bu)) - 8;
        mb = bu << uint(lz);
        eb = -126 - lz;
    } else {
        mb = (bu & 0x7FFFFFu) | 0x800000u;
        eb = int(eb_raw) - 127;
    }
    int exp_res = ea - eb;
    if (ma < mb) {
        ma <<= 1u;
        --exp_res;
    }
    if (exp_res > 127) return sgn | 0x7F800000u;
    if (exp_res >= -126) {
        ulong num = ulong(ma) << 24u;
        ulong q25 = num / ulong(mb);
        ulong rem = num % ulong(mb);
        uint q = uint(q25 >> 1u);
        if ((q25 & 1ull) != 0ull && (rem != 0ull || (q & 1u) != 0u)) {
            ++q;
            if (q == 0x01000000u) {
                q >>= 1u;
                ++exp_res;
                if (exp_res > 127) return sgn | 0x7F800000u;
            }
        }
        return sgn | (uint(exp_res + 127) << 23u) | (q & 0x7FFFFFu);
    }
    int shift = exp_res + 150; // number of quotient+guard bits minus 1
    if (shift < 0) return sgn;
    if (shift == 0) {
        return (ma > mb) ? (sgn | 1u) : sgn;
    }
    ulong num = ulong(ma) << uint(shift);
    ulong q_ext = num / ulong(mb);
    ulong rem = num % ulong(mb);
    uint q = uint(q_ext >> 1u);
    if ((q_ext & 1ull) != 0ull && (rem != 0ull || (q & 1u) != 0u)) {
        ++q;
    }
    return sgn | q;
}

inline float pt_fold_nvfp4_scale_f32(uchar s_e4m3, float global_scale, bool is_div) {
    uint sb = as_type<uint>(pt_e4m3_to_f32(s_e4m3));
    uint gb = as_type<uint>(global_scale);
    uint rb = is_div ? pt_f32_div_ieee_bits(sb, gb) : pt_f32_mul_ieee_bits(sb, gb);
    return as_type<float>(rb);
}

// Normative Layer-2 F32 decode returning exact IEEE F32 bits (FTZ-safe for subnormals & strict left-to-right NVFP4).
inline uint pt_decode_elem_f32_bits(device const uchar *payload, device const uchar *scales,
                                    uint r, uint c, uint cols, uint pt_kind, uint scale_kind,
                                    uint eff_br, uint eff_bc, uint scale_cols, float global_scale) {
    if (pt_kind == 0x20u) { /* FTQ_PT_E4M3_FP8 */
        uchar pb = payload[ulong(r) * cols + c];
        uint wb = as_type<uint>(pt_e4m3_to_f32(pb));
        ulong sidx = ulong(r / eff_br) * scale_cols + (c / eff_bc);
        uint sb = pt_load_scale_f32_bits(scales, sidx, scale_kind);
        return pt_f32_mul_ieee_bits(wb, sb);
    }
    uint row_bytes = cols >> 1u;
    uchar byte = payload[ulong(r) * row_bytes + (c >> 1u)];
    uchar code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
    uint wb = as_type<uint>(kPtE2M1F32[code]);
    if (pt_kind == 0x10u) { /* FTQ_PT_E2M1_MXFP4 */
        uint sb = pt_decode_e8m0_bits(scales[ulong(r) * scale_cols + (c >> 5u)]);
        return pt_f32_mul_ieee_bits(wb, sb);
    }
    /* FTQ_PT_E2M1_NVFP4_MUL (0x11) / FTQ_PT_E2M1_NVFP4_DIV (0x12) */
    uint sb = as_type<uint>(pt_e4m3_to_f32(scales[ulong(r) * scale_cols + (c >> 4u)]));
    uint scaled = pt_f32_mul_ieee_bits(wb, sb);
    uint gb = as_type<uint>(global_scale);
    return (pt_kind == 0x12u) ? pt_f32_div_ieee_bits(scaled, gb) : pt_f32_mul_ieee_bits(scaled, gb);
}

inline float pt_decode_elem_f32(device const uchar *payload, device const uchar *scales,
                                uint r, uint c, uint cols, uint pt_kind, uint scale_kind,
                                uint eff_br, uint eff_bc, uint scale_cols, float global_scale) {
    return as_type<float>(pt_decode_elem_f32_bits(payload, scales, r, c, cols, pt_kind, scale_kind,
                                                  eff_br, eff_bc, scale_cols, global_scale));
}

// Exact IEEE RNE float32 bits -> binary16 bits (matching CPU fp32_to_fp16 on subnormals and overflow).
inline ushort pt_f32_bits_to_f16_bits(uint u) {
    uint sign = (u >> 16u) & 0x8000u;
    uint exp = (u >> 23u) & 0xFFu;
    uint mant = u & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return ushort(sign | 0x7C00u);
        return ushort(sign | 0x7E00u | (mant >> 13u));
    }
    int h_exp = int(exp) - 112;
    if (h_exp >= 31) return ushort(sign | 0x7C00u);
    if (h_exp <= 0) {
        if (h_exp < -10) return ushort(sign);
        uint m = mant | 0x00800000u;
        uint shift = uint(14 - h_exp);
        uint rem_mask = (1u << shift) - 1u;
        uint half_bit = 1u << (shift - 1u);
        uint rounded = m >> shift;
        uint rem = m & rem_mask;
        if (rem > half_bit || (rem == half_bit && (rounded & 1u) != 0u)) ++rounded;
        return ushort(sign | rounded);
    }
    uint rounded = mant >> 13u;
    uint rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u) != 0u)) {
        ++rounded;
        if (rounded == 0x400u) {
            rounded = 0u;
            ++h_exp;
            if (h_exp >= 31) return ushort(sign | 0x7C00u);
        }
    }
    return ushort(sign | (uint(h_exp) << 10u) | rounded);
}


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

// Row r owns ring bits [r*nc, (r+1)*nc) of a 16*nc-bit tile ring. Since ((8r+p+1)*nc)>>3 == r*nc + (((p+1)*nc)>>3),
// all 8 states of a row live in one (16 + nc)-bit window starting at bit r*nc - 16, at lane-independent offsets.
struct RingRowPlan {
    uchar w0_idx, w1_idx, w2_idx, shift;
};

inline RingRowPlan make_ring_row_plan(uint r, uint nc) {
    RingRowPlan p{};
    uint words = nc >> 1;
    uint ring_bits = 16u * nc;
    uint start = r * nc + ring_bits - 16u;
    if (start >= ring_bits) start -= ring_bits;
    uint w0 = start >> 5;
    uint w1 = w0 + 1u; if (w1 >= words) w1 -= words;
    uint w2 = w1 + 1u; if (w2 >= words) w2 -= words;
    p.w0_idx = uchar(w0);
    p.w1_idx = uchar(w1);
    p.w2_idx = uchar(w2);
    p.shift = uchar(start & 31u);
    return p;
}

// Extract window bits [s, s + 16) counted from the MSB of hi:lo (s <= 48).
inline uint window_extract16(uint hi, uint lo, uint s) {
    if (s <= 16u) return (hi >> (16u - s)) & 0xFFFFu;
    if (s >= 32u) return (lo >> (48u - s)) & 0xFFFFu;
    return ((hi << (s - 16u)) | (lo >> (48u - s))) & 0xFFFFu;
}

inline uint funnel_hi32(uint w0, uint w1, uint b) {
    return uint(((ulong(w0) << 32) | ulong(w1)) >> (32u - b));
}

inline void ring_window_states(uint w0, uint w1, uint w2, uint b, uint nc, thread uint st[8]) {
    uint hi = funnel_hi32(w0, w1, b);
    uint lo = funnel_hi32(w1, w2, b);
    ulong w64 = (ulong(hi) << 32) | ulong(lo);
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) st[p] = uint(ushort(w64 >> (48u - (((p + 1u) * nc) >> 3))));
}

struct RingStateWin {
    uint a;
    uint b;
};

inline RingStateWin prepare_tile_states(uint w0_in, uint w1_in, uint w2_in,
                                        uint half_base, uint prev_lane, uint nc,
                                        thread const RingRowPlan &rp) {
    RingStateWin win{};
    if (nc == 32u) {
        win.a = w0_in;
        win.b = simd_shuffle(w0_in, prev_lane);
    } else if (nc <= 48u) {
        win.a = funnel_hi32(w0_in, w1_in, rp.shift);
        win.b = funnel_hi32(w1_in, w2_in, rp.shift);
    }
    return win;
}

inline uint eval_state_p(device const uint *tile, thread const RingStateWin &win, uint r, uint nc, uint p) {
    if (nc == 32u) return state32(win.a, win.b, p);
    if (nc <= 48u) return window_extract16(win.a, win.b, ((p + 1u) * nc) >> 3);
    return ring_state(tile, r, p, nc);
}

inline void load_tile_row_states_planned(device const uint *tile, uint r, uint half_base, uint prev_lane, uint nc,
                                         thread const RingRowPlan &rp, thread uint st[8]) {
    if (nc == 32u) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, prev_lane);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = state32(curr, prev, p);
    } else if (nc <= 48u) {
        uint w0 = tile[rp.w0_idx];
        uint w1 = tile[rp.w1_idx];
        uint w2 = tile[rp.w2_idx];
        ring_window_states(w0, w1, w2, rp.shift, nc, st);
    } else {
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = ring_state(tile, r, p, nc);
    }
}

inline void decode_tile_to_half_sm(device const uint *tile, uint r, uint half_base, uint prev_lane,
                                   uint nc, uint fb, float delta,
                                   thread const RingRowPlan &rp, threadgroup const uint *lut_tg,
                                   uint lshift, uint lmask, threadgroup uint *w_tg_u32) {
    uint st[8];
    load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    device const uint *plane = tile + nc / 2u;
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
    half2 h_bias = half2(half(float((1u << fb) - 1u) * 0.5f));
    half2 h_delta = half2(half(delta));
    uint outw[8];
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint v_packed = lut_tg[(h >> lshift) & lmask] ^ (h & 0x80008000u);
        if (fb) {
            uint2 u(0u);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            half2 d = half2(ushort2(u)) - h_bias;
            outw[p] = as_type<uint>(fma(d, h_delta, as_type<half2>(v_packed)));
        } else {
            outw[p] = v_packed;
        }
    }
    // Two 16 B stores per lane (w_tg_u32 is 16 B aligned) instead of eight 4 B stores at a 64 B row stride.
    threadgroup uint4 *w4 = (threadgroup uint4 *)w_tg_u32;
    w4[0] = uint4(outw[0], outw[1], outw[2], outw[3]);
    w4[1] = uint4(outw[4], outw[5], outw[6], outw[7]);
}

// Decode one 16-col tile row (fb == 0) directly into 8 packed signed E2M1 bytes (16 nibbles = 1 uint2 store).
inline void decode_tile_to_fp4_sm(device const uint *tile, uint r, uint half_base, uint prev_lane,
                                  uint nc, thread const RingRowPlan &rp,
                                  threadgroup const uchar *lut_rep4, uint c_quad,
                                  uint lshift, uint lmask, threadgroup uint2 *w_tg_u64) {
    uint st[8];
    load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
    uint w0 = 0u, w1 = 0u;
    #pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
        uint h0 = st[p] * 0x61C88647u;
        uint idx0 = (h0 >> lshift) & lmask;
        uint raw0 = uint(lut_rep4[((idx0 & 0x3E0u) << 2u) | c_quad | (idx0 & 0x1Fu)]);
        uint sgn0 = ((h0 >> 12u) & 0x08u) | ((h0 >> 24u) & 0x80u);
        w0 |= (raw0 ^ sgn0) << (8u * p);

        uint h1 = st[p + 4u] * 0x61C88647u;
        uint idx1 = (h1 >> lshift) & lmask;
        uint raw1 = uint(lut_rep4[((idx1 & 0x3E0u) << 2u) | c_quad | (idx1 & 0x1Fu)]);
        uint sgn1 = ((h1 >> 12u) & 0x08u) | ((h1 >> 24u) & 0x80u);
        w1 |= (raw1 ^ sgn1) << (8u * p);
    }
    *w_tg_u64 = uint2(w0, w1);
}

inline void decode_tile_i8_pairs(device const uint *tile, uint r, uint half_base, uint prev_lane,
                                 uint nc, uint fb, float delta,
                                 thread const RingRowPlan &rp, threadgroup const ushort *lut_tg,
                                 uint lshift, uint lmask, thread int out_q[16]) {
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
    int half_step = fb ? int(rint(delta * 32.0f)) : 0;
    int bias_2 = fb ? ((1 << fb) - 1) : 0;
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint lp = uint(lut_tg[(h >> lshift) & lmask]);
        int q0 = int(lp & 0xFFu);
        int q1 = int(lp >> 8u);
        if ((h & 0x00008000u) != 0u) q0 = -q0;
        if ((h & 0x80000000u) != 0u) q1 = -q1;
        if (fb) {
            uint2 u(0u);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            q0 += (2 * int(u.x) - bias_2) * half_step;
            q1 += (2 * int(u.y) - bias_2) * half_step;
        }
        out_q[2u * p] = q0;
        out_q[2u * p + 1u] = q1;
    }
}

inline void decode_tile_to_i8_sm(device const uint *tile, uint r, uint half_base, uint prev_lane,
                                 uint nc, uint fb, float delta,
                                 thread const RingRowPlan &rp, threadgroup const ushort *lut_tg,
                                 uint lshift, uint lmask, threadgroup uint *w_tg_u32) {
    int q[16];
    decode_tile_i8_pairs(tile, r, half_base, prev_lane, nc, fb, delta, rp, lut_tg, lshift, lmask, q);
    uint outw[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        int q0 = q[2u * p];
        int q1 = q[2u * p + 1u];
        if (fb > 0u) {
            q0 = clamp(q0, -127, 127);
            q1 = clamp(q1, -127, 127);
        }
        uint packed2 = uint(uchar(char(q0))) | (uint(uchar(char(q1))) << 8u);
        outw[p >> 1] |= packed2 << (16u * (p & 1u));
    }
    *((threadgroup uint4 *)w_tg_u32) = uint4(outw[0], outw[1], outw[2], outw[3]);
}

inline float4 fwht128_step_f32(float4 v, uint lane) {
    uint4 au = as_type<uint4>(v) & 0x7FFFFFFFu;
    uint umax = simd_max(max(max(au.x, au.y), max(au.z, au.w)));
    bool extreme = (umax > 0x78000000u && umax < 0x7F800000u);
    bool tiny = (umax > 0u && umax < 0x05800000u);
    if (extreme) {
        v *= 0.00390625f;
    } else if (tiny) {
        v = float4(ldexp_pow2_f32(v.x, 64), ldexp_pow2_f32(v.y, 64),
                   ldexp_pow2_f32(v.z, 64), ldexp_pow2_f32(v.w, 64));
    }
    for (ushort h = 1; h < 32; h <<= 1) {
        float4 other = simd_shuffle_xor(v, h);
        v = (lane & h) ? other - v : v + other;
    }
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    v *= (extreme ? (256.0f * 0.08838834764831844f) : 0.08838834764831844f);
    if (tiny) {
        v = float4(ldexp_pow2_f32(v.x, -64), ldexp_pow2_f32(v.y, -64),
                   ldexp_pow2_f32(v.z, -64), ldexp_pow2_f32(v.w, -64));
    }
    return v;
}

inline float4 load_fwht128_signs(device const uchar *signs, uint block_base, uint lane) {
    float4 sign(1.0f);
    uint index = block_base + lane;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        sign[j] = ((signs[i >> 3] >> (i & 7u)) & 1u) ? -1.0f : 1.0f;
    }
    return sign;
}

inline float4 apply_fwht128_signs(float4 v, device const uchar *signs, uint block_base, uint lane) {
    uint index = block_base + lane;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        uint sb = ((signs[i >> 3] >> (i & 7u)) & 1u) << 31u;
        v[j] = as_type<float>(as_type<uint>(v[j]) ^ sb);
    }
    return v;
}
)FTQ";

const char kShaderCore[] = R"FTQ(
#include <metal_simdgroup_matrix>

inline void load_tile_row_states(device const uint *tile, uint r, uint prev_lane, uint nc, thread uint st[8]) {
    if (nc == 32u) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, prev_lane);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = state32(curr, prev, p);
    } else if (nc <= 48u) {
        RingRowPlan rp = make_ring_row_plan(r, nc);
        load_tile_row_states_planned(tile, r, prev_lane & 16u, prev_lane, nc, rp, st);
    } else {
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = ring_state(tile, r, p, nc);
    }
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

inline void decode_row_pairs_from_words(device const float2 *lut, thread const uint st[8],
                                        device const uint *plane, uint r, uint fb, float delta,
                                        thread float2 pairs[8]) {
    #pragma clang fp contract(off)
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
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
    float bias = float((1u << fb) - 1u) * 0.5f;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint2 signs = uint2(h << 16, h) & 0x80000000u;
        float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
        if (fb) {
            uint2 u(0);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            v += (float2(u) - bias) * float2(delta);
        }
        pairs[p] = v;
    }
}

inline float2 decode_pair(device const float2 *lut, uint state, device const uint *plane,
                          uint r, uint p, uint fb, float delta) {
    #pragma clang fp contract(off)
    uint h = state * 0x61C88647u;
    uint2 signs = uint2(h << 16, h) & 0x80000000u;
    float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
    return fb ? v + unpack_centered_fine_code_pair(plane,r,p,fb) * float2(delta) : v;
}

inline float2 decode_pair_tg(threadgroup const float2 *lut, uint state, device const uint *plane,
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

inline float2 fine_4b_f2(uint lo, uint hi, thread const half2 xh[8]) {
    float2 acc = float2(0.0f);
    for (uint p = 0; p < 4u; ++p) {
        uint b = lo >> (8u * p);
        acc = fma(float2(uint2(b, b >> 4u) & 15u) - 7.5f, float2(xh[p]), acc);
    }
    for (uint p = 0; p < 4u; ++p) {
        uint b = hi >> (8u * p);
        acc = fma(float2(uint2(b, b >> 4u) & 15u) - 7.5f, float2(xh[4u + p]), acc);
    }
    return acc;
}

// Each half SIMD-group owns one tile, with one lane per row.
// Accumulates in FP32 to prevent pre-scale half overflow on high-magnitude inputs.
template<typename X, typename Y>
inline void fast_gemv(device const uint *payload, device const TileRowRate *tile_row_rates, device const uint4 *lut_buf,
                      device const float *stored_row_scales, device const X *x, device Y *y,
                      uint group, uint sg, uint lane, threadgroup uint4 *table, threadgroup half4 *f1_tg4,
                      threadgroup half2 *f2_tg, threadgroup float partial[16][16]) {
    uint tid = 32*sg + lane, r = lane & 15;
    uint fb = static_fine_bits, nc = static_nc;
    uint stride_words = nc/2 + 8*fb;
    device const uint *base = payload + ulong(group)*tiles_per_row*stride_words;
    if (tid <= lut_mask/4) table[tid] = load_lut_h2x4_dev(lut_buf, tid);
    if ((fb & 1) && tid < 16)
        f1_tg4[tid] = half4(uint4(tid, tid>>1, tid>>2, tid>>3) & 1u) - 0.5h;
    if ((fb & 2) && tid < 16)
        f2_tg[tid] = half2(uint2(tid, tid>>2) & 3u) - 1.5h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uint *lut2 = (threadgroup const uint *)table;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r-1) & 15);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    float coarse = 0, lo = 0, hi = 0;
    for (uint k = 2*sg + lane/16; k < tiles_per_row; k += 32) {
        device const uint *tile = base + ulong(k)*stride_words;
        device const uint *plane = tile + nc/2;
        uint st[8];
        load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
        device const X *xp = x + 4*k;
        half4 a = half4(xp[0]), b = half4(xp[1]), c = half4(xp[2]), d = half4(xp[3]);
        half2 xh[8] = {a.xy,a.zw,b.xy,b.zw,c.xy,c.zw,d.xy,d.zw};
        float2 hc(0);
        #pragma unroll
        for (uint p = 0; p < 8; ++p) {
            uint h = st[p] * 0x61C88647u;
            uint v = lut2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
            hc = fma(float2(as_type<half2>(v)), float2(xh[p]), hc);
        }
        coarse += hc.x + hc.y;
        if (fb & 4) {
            float2 v = fine_4b_f2(plane[r], plane[16+r], xh);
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

kernel void gemv_f16_fast(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                          device const uint4 *lut_buf [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                          device const half4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 table[256];
    threadgroup half4 f1_tg4[16];
    threadgroup half2 f2_tg[16];
    threadgroup float partial[16][16];
    fast_gemv(payload, tile_row_rates, lut_buf, stored_row_scales, x, y, group, sg, lane, table, f1_tg4, f2_tg, partial);
}

inline void decode_row_pairs_from_words_dyn_tg(threadgroup const float2 *lut,
                                                   uint shift, uint mask,
                                                   thread const uint st[8],
                                                   device const uint *plane, uint r, uint fb, float delta,
                                                   thread float2 pairs[8]) {
    #pragma clang fp contract(off)
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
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
    float bias = float((1u << fb) - 1u) * 0.5f;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint2 signs = uint2(h << 16, h) & 0x80000000u;
        float2 v = as_type<float2>(as_type<uint2>(lut[(h >> shift) & mask]) ^ signs);
        if (fb) {
            uint2 u(0);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            v += (float2(u) - bias) * float2(delta);
        }
        pairs[p] = v;
    }
}

inline void decode_row_pairs_from_words_tg(threadgroup const float2 *lut, thread const uint st[8],
                                           device const uint *plane, uint r, uint fb, float delta,
                                           thread float2 pairs[8]) {
    decode_row_pairs_from_words_dyn_tg(lut, lut_shift, lut_mask, st, plane, r, fb, delta, pairs);
}

inline void decode_row_pairs_from_words_tg(threadgroup const uint *lut_h2, thread const uint st[8],
                                           device const uint *plane, uint r, uint fb, float delta,
                                           thread float2 pairs[8]) {
    #pragma clang fp contract(off)
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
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
    float bias = float((1u << fb) - 1u) * 0.5f;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint vp = lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        float2 v = float2(as_type<half2>(vp));
        if (fb) {
            uint2 u(0);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            v += (float2(u) - bias) * float2(delta);
        }
        pairs[p] = v;
    }
}

template<typename X, typename Y>
inline void precise_gemv(device const uint *payload, device const TileRowRate *tile_row_rates,
                         device const float *stored_row_scales, device const X *x, device Y *y,
                         uint2 cfg, device const float2 *lut32,
                         uint group, uint sg, uint lane,
                         threadgroup float2 *lut_tg, threadgroup float partial[8][16]) {
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 256u) lut_tg[i] = lut32[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = lane & 15u;
    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    float total = 0.0f;
    for (uint k = 2u * sg + (lane >> 4); k < cfg.x; k += 16u) {
        device const uint *tile = payload + row.word_offset + ulong(k) * stride_words;
        uint st[8];
        load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(lut_tg, st, tile + nc/2, r, fb, row.fine_delta, pairs);
        device const X *xp = x + 4u * k;
        float4 a = float4(xp[0]), b = float4(xp[1]), c = float4(xp[2]), d = float4(xp[3]);
        total += dot(a.xy, pairs[0]) + dot(a.zw, pairs[1]) + dot(b.xy, pairs[2]) + dot(b.zw, pairs[3])
               + dot(c.xy, pairs[4]) + dot(c.zw, pairs[5]) + dot(d.xy, pairs[6]) + dot(d.zw, pairs[7]);
    }
    total += simd_shuffle_xor(total, 16);
    if (lane < 16u) partial[sg][r] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        uint outRow = 16u * group + r;
        if (outRow < cfg.y) {
            float sum = 0.0f;
            for (uint i = 0; i < 8u; ++i) sum += partial[i][r];
            y[outRow] = Y(sum * stored_row_scales[outRow]);
        }
    }
}

kernel void gemv_f32_precise(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                             device const float *stored_row_scales [[buffer(3)]],
                             device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                             constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

kernel void gemv_f32_precise_f32_to_f16(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                        device const float *stored_row_scales [[buffer(3)]],
                                        device const float4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                                        constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

kernel void gemv_f32_precise_f16_to_f32(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                        device const float *stored_row_scales [[buffer(3)]],
                                        device const half4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                                        constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

kernel void gemv_f32_precise_f16_io(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                    device const float *stored_row_scales [[buffer(3)]],
                                    device const half4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                                    constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

// M=1 GEMV row accumulators. Within a tile row, fine_delta and the code bias are constant, so
//   sum_k (coarse + fine_delta * (u - bias)) * x == sum_k coarse * x + fine_delta * sum_k (u * x - bias * x).
// Compile-time fb == 1 / fb == 3 use this factored form: the tile's coarse dot and raw fine-code dots carry no
// per-pair bias subtract, fine_delta multiply or multi-plane shift/OR assembly; the bias is folded once per tile
// (bounded cancellation, FP32 error stays ~1e-7) and fine_delta once per K chain in gemv_row_acc_finish. 1-bit
// planes accumulate the signed dot sum (2 * u1 - 1) * x, which needs no x sum. Other rates keep the fused per-pair
// FMA, which measured faster on M5 Ultra (factored fb 2 / 4 / 6 were 0.5-3% slower: no ALU win, more live state).
struct GemvRowAcc {
    float c;   // coarse dot (plus the fused fine term on non-factored rates)
    float f;   // factored centered fine-code dot (fine_delta not applied)
};

inline GemvRowAcc gemv_row_acc_zero() {
    GemvRowAcc a;
    a.c = 0.0f;
    a.f = 0.0f;
    return a;
}

inline bool gemv_fine_factored(uint fb, bool fb_static) {
    return fb_static && (fb == 1u);
}

inline float gemv_row_acc_finish(thread const GemvRowAcc &a, uint fb, bool fb_static, float fine_delta) {
    return gemv_fine_factored(fb, fb_static) ? fma(fine_delta, a.f, a.c) : a.c;
}

inline float2 signed_bit_pair(uint m, float2 xp) {
    return select(-xp, xp, bool2((m & 1u) != 0u, (m & 2u) != 0u));
}

constant constexpr half2 kF2Lut[16] = {
    half2(-1.5h, -1.5h), half2(-0.5h, -1.5h), half2( 0.5h, -1.5h), half2( 1.5h, -1.5h),
    half2(-1.5h, -0.5h), half2(-0.5h, -0.5h), half2( 0.5h, -0.5h), half2( 1.5h, -0.5h),
    half2(-1.5h,  0.5h), half2(-0.5h,  0.5h), half2( 0.5h,  0.5h), half2( 1.5h,  0.5h),
    half2(-1.5h,  1.5h), half2(-0.5h,  1.5h), half2( 0.5h,  1.5h), half2( 1.5h,  1.5h),
};

inline float2 fine2_centered_f2(uint w2) {
    uint h2 = 0x64006400u | (w2 & 3u) | ((w2 & 12u) << 14u);
    return float2(as_type<half2>(h2)) - 1025.5f;
}

inline float2 fine4_centered_f2(uint b) {
    uint h4 = 0x64006400u | (b & 15u) | ((b & 240u) << 12u);
    return float2(as_type<half2>(h4)) - 1031.5f;
}

struct RawTileWords {
    uint w0, w1, w2;
    uint f2_w, f1_m;
};

inline void load_tile_raw(device const uint *tile, uint r, uint nc, uint fb,
                          thread const RingRowPlan &rp, thread RawTileWords &raw) {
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

inline void states_from_raw(device const uint *tile, thread const RawTileWords &raw, uint r,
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

// Evaluates one 16-col tile from preloaded RawTileWords into a (xv = the tile's 16 x values).
template <bool HasF2Tg, typename LutPtr>
inline void eval_tile_raw_acc_f32(device const uint *tile, thread const RawTileWords &raw, LutPtr lut2,
                                  uint r, uint half_base, uint prev_lane,
                                  uint nc, uint fb, bool fb_static, float fine_delta,
                                  thread const RingRowPlan &rp,
                                  uint lshift, uint lmask,
                                  threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                                  thread const float4 *xv, thread GemvRowAcc &a) {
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
    bool factored1 = (fb_static && fb == 1u);
    float bias = fb ? float((1u << fb) - 1u) * 0.5f : 0.0f;
    float2 hc(0.0f), hf(0.0f);
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = eval_state_p(tile, swin, r, nc, p) * 0x61C88647u;
        float2 w = float2(as_type<half2>(lut2[(h >> lshift) & lmask] ^ (h & 0x80008000u)));
        float2 xp = (p & 1u) ? xv[p >> 1].zw : xv[p >> 1].xy;
        if (factored1) {
            hf += signed_bit_pair(f1_m >> (2u * p), xp);
        } else if (fb_static && fb >= 2u) {
            float2 vf;
            if (fb & 4u) {
                uint b = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                vf = fine4_centered_f2(b);
                if (fb == 5u) vf += select(float2(-8.0f), float2(8.0f),
                                           bool2(((f1_m >> (2u * p)) & 1u) != 0u, ((f1_m >> (2u * p)) & 2u) != 0u));
                if (fb == 6u) {
                    float2 v2 = HasF2Tg ? float2(f2_tg[(f2_w >> (4u * p)) & 15u])
                                        : fine2_centered_f2(f2_w >> (4u * p));
                    vf = fma(16.0f, v2, vf);
                }
            } else if (fb == 3u) {
                if (HasF2Tg) {
                    uint idx3 = ((f2_w >> (4u * p)) & 15u) | (((f1_m >> (2u * p)) & 3u) << 4u);
                    vf = float2(f3_tg[idx3]);
                } else {
                    vf = fine2_centered_f2(f2_w >> (4u * p)) +
                         select(float2(-2.0f), float2(2.0f),
                                bool2(((f1_m >> (2u * p)) & 1u) != 0u, ((f1_m >> (2u * p)) & 2u) != 0u));
                }
            } else {
                vf = HasF2Tg ? float2(f2_tg[(f2_w >> (4u * p)) & 15u])
                             : fine2_centered_f2(f2_w >> (4u * p));
            }
            w = fma(fine_delta, vf, w);
        } else if (fb) {
            uint2 u(0u);
            if (fb & 4u) {
                uint b = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(b, b >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w2 = f2_w >> (4u * p);
                u |= (uint2(w2, w2 >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint m = f1_m >> (2u * p);
                u |= (uint2(m, m >> 1u) & 1u) << (fb & 6u);
            }
            w = fma(float2(u) - bias, fine_delta, w);
        }
        hc = fma(w, xp, hc);
    }
    a.c += hc.x + hc.y;
    if (factored1) {
        a.f = fma(0.5f, hf.x + hf.y, a.f);
    }
}

// Accumulates one 16-col tile of row r into a (xv = the tile's 16 x values). fb_static marks a compile-time fine
// rate (variable-rate rows use the fused generic path).
template <bool HasF2Tg, typename LutPtr>
inline void eval_tile_row_acc_f32_impl(device const uint *tile, LutPtr lut2,
                                       uint r, uint half_base, uint prev_lane,
                                       uint nc, uint fb, bool fb_static, float fine_delta,
                                       thread const RingRowPlan &rp,
                                       uint lshift, uint lmask,
                                       threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                                       thread const float4 *xv, thread GemvRowAcc &a) {
    RawTileWords raw{};
    load_tile_raw(tile, r, nc, fb, rp, raw);
    eval_tile_raw_acc_f32<HasF2Tg>(tile, raw, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta,
                                   rp, lshift, lmask, f2_tg, f3_tg, xv, a);
}

template <typename LutPtr>
inline void eval_tile_row_acc_f32(device const uint *tile, LutPtr lut2,
                                  uint r, uint half_base, uint prev_lane,
                                  uint nc, uint fb, bool fb_static, float fine_delta,
                                  thread const RingRowPlan &rp,
                                  uint lshift, uint lmask,
                                  thread const float4 *xv, thread GemvRowAcc &a) {
    eval_tile_row_acc_f32_impl<false>(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta,
                                      rp, lshift, lmask, nullptr, nullptr, xv, a);
}

template <bool HasF2Tg, typename LutPtr, typename XPtr>
inline void eval_tile_row_xptr_acc_tg(device const uint *tile, LutPtr lut2,
                                      uint r, uint half_base, uint prev_lane,
                                      uint nc, uint fb, bool fb_static, float fine_delta,
                                      thread const RingRowPlan &rp,
                                      uint lshift, uint lmask,
                                      threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                                      XPtr xp, thread GemvRowAcc &a) {
    float4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
    eval_tile_row_acc_f32_impl<HasF2Tg>(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta,
                                        rp, lshift, lmask, f2_tg, f3_tg, xv, a);
}

template <typename LutPtr, typename XPtr>
inline void eval_tile_row_xptr_acc(device const uint *tile, LutPtr lut2,
                                   uint r, uint half_base, uint prev_lane,
                                   uint nc, uint fb, bool fb_static, float fine_delta,
                                   thread const RingRowPlan &rp,
                                   uint lshift, uint lmask,
                                   XPtr xp, thread GemvRowAcc &a) {
    eval_tile_row_xptr_acc_tg<false>(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta,
                                     rp, lshift, lmask, nullptr, nullptr, xp, a);
}

template <bool HasF2Tg, typename LutPtr>
inline void eval_tile_row_xvec_acc_tg(device const uint *tile, LutPtr lut2,
                                      uint r, uint half_base, uint prev_lane,
                                      uint nc, uint fb, bool fb_static, float fine_delta,
                                      thread const RingRowPlan &rp,
                                      uint lshift, uint lmask,
                                      threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                                      device const float *x_src, uint c0, uint x_limit, thread GemvRowAcc &a) {
    float4 xv[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint base = c0 + 4u * j;
        xv[j] = float4((base + 0u < x_limit) ? x_src[base + 0u] : 0.0f,
                       (base + 1u < x_limit) ? x_src[base + 1u] : 0.0f,
                       (base + 2u < x_limit) ? x_src[base + 2u] : 0.0f,
                       (base + 3u < x_limit) ? x_src[base + 3u] : 0.0f);
    }
    eval_tile_row_acc_f32_impl<HasF2Tg>(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta,
                                        rp, lshift, lmask, f2_tg, f3_tg, xv, a);
}

template <typename LutPtr>
inline void eval_tile_row_xvec_acc(device const uint *tile, LutPtr lut2,
                                   uint r, uint half_base, uint prev_lane,
                                   uint nc, uint fb, bool fb_static, float fine_delta,
                                   thread const RingRowPlan &rp,
                                   uint lshift, uint lmask,
                                   device const float *x_src, uint c0, uint x_limit, thread GemvRowAcc &a) {
    eval_tile_row_xvec_acc_tg<false>(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta,
                                     rp, lshift, lmask, nullptr, nullptr, x_src, c0, x_limit, a);
}

// Evaluate one tile-row `tr` from pre-populated threadgroup/constant LUT into raw accumulator + store.
template <uint NSG, bool HasF2Tg, bool SingleSgPerRow, bool SubnormCoarse = false, typename LutPtr>
inline void gemv_f32_opt_eval_row(device const uint *payload, device const TileRowRate *tile_row_rates, LutPtr lut2,
                                  threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                                  device const float *stored_row_scales, device const float4 *x, device float *y,
                                  constant uint2 &cfg, threadgroup float *part_row,
                                  uint tr, uint ks_id, uint sg, uint lane) {
    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row = tile_row_rates[tr];
    uint nc = variable_rate ? row.nc : static_nc;
    uint fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc / 2u + 8u * fb;
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    GemvRowAcc ra = gemv_row_acc_zero();
    const uint k_step = 2u * NSG;
    uint k = 2u * ks_id + (lane >> 4);
    if (k < cfg.x) {
        device const uint *row_payload = payload + row.word_offset;
        device const uint *tile_cur = row_payload + ulong(k) * stride_words;
        RawTileWords cur{};
        load_tile_raw(tile_cur, r, nc, fb, rp, cur);
        for (; k < cfg.x; ) {
            uint kn = k + k_step;
            device const uint *tile_nxt = row_payload + ulong(kn) * stride_words;
            RawTileWords nxt{};
            if (kn < cfg.x) load_tile_raw(tile_nxt, r, nc, fb, rp, nxt);
            device const float4 *xp = x + 4u * k;
            float4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
            eval_tile_raw_acc_f32<HasF2Tg>(tile_cur, cur, lut2, r, half_base, prev_lane, nc, fb, !variable_rate,
                                           row.fine_delta, rp, lut_shift, lut_mask, f2_tg, f3_tg, xv, ra);
            tile_cur = tile_nxt;
            cur = nxt;
            k = kn;
        }
    }
    if (SubnormCoarse) ra.c *= 4096.0f;
    float acc = gemv_row_acc_finish(ra, fb, !variable_rate, row.fine_delta);
    acc += simd_shuffle_xor(acc, 16u);
    if (SingleSgPerRow) {
        if (lane < 16u) {
            uint outRow = 16u * tr + r;
            if (outRow < cfg.y) y[outRow] = acc * stored_row_scales[outRow];
        }
        return;
    }
    (void)sg;
    if (lane < 16u) part_row[ks_id * 16u + r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks_id == 0u && lane < 16u) {
        uint outRow = 16u * tr + r;
        if (outRow < cfg.y) {
            float sum = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < NSG; ++i) sum += part_row[i * 16u + r];
            y[outRow] = sum * stored_row_scales[outRow];
        }
    }
}

// Fast overflow-safe F32 GEMV: 1 tile-row/TG, compile-time NSG (4/8/16) SGs split K, 2-stage raw-word pipelining.
template <uint NSG, bool HasF2Tg, bool SubnormCoarse = false, typename LutPtr>
inline void gemv_f32_opt_body(device const uint *payload, device const TileRowRate *tile_row_rates, LutPtr lut2,
                              threadgroup const half2 *f2_tg, threadgroup const half2 *f3_tg,
                              device const float *stored_row_scales, device const float4 *x, device float *y,
                              constant uint2 &cfg, threadgroup float (*partial)[16],
                              uint group, uint sg, uint lane) {
    uint total_nr = (cfg.y + 15u) / 16u;
    if (group >= total_nr) return;
    gemv_f32_opt_eval_row<NSG, HasF2Tg, false, SubnormCoarse>(payload, tile_row_rates, lut2, f2_tg, f3_tg,
                                                              stored_row_scales, x, y, cfg, &partial[0][0],
                                                              group, sg, sg, lane);
}

inline void gemv_fill_lut_and_fine_tg(device const uint4 *lut_half2,
                                      threadgroup uint4 *table, threadgroup half2 *fine_tg,
                                      uint sg, uint lane, uint nsg) {
    uint tid = 32u * sg + lane;
    uint nthr = 32u * nsg;
    for (uint i = tid; i <= lut_mask / 4u; i += nthr) table[i] = load_lut_h2x4_dev(lut_half2, i);
    if (!variable_rate) {
        if (static_fine_bits == 3u) {
            for (uint i = tid; i < 64u; i += nthr) {
                uint u0 = (i & 3u) | ((i >> 2u) & 4u);
                uint u1 = ((i >> 2u) & 3u) | ((i >> 3u) & 4u);
                fine_tg[i] = half2(u0, u1) - 3.5h;
            }
        }
        if ((static_fine_bits == 2u || static_fine_bits == 6u) && tid < 16u) {
            fine_tg[tid] = half2(uint2(tid, tid >> 2u) & 3u) - 1.5h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint NSG>
kernel void gemv_f32_opt_kernel(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const uint4 *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                                constant uint2 &cfg [[buffer(6)]],
                                uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 table[256];
    threadgroup half2 fine_tg[64];
    threadgroup float partial[NSG][16];
    gemv_fill_lut_and_fine_tg(lut_half2, table, fine_tg, sg, lane, NSG);
    gemv_f32_opt_body<NSG, true>(payload, tile_row_rates, (threadgroup const uint *)table, fine_tg, fine_tg,
                                 stored_row_scales, x, y, cfg, partial, group, sg, lane);
}

typedef decltype(gemv_f32_opt_kernel<4u>) gemv_f32_opt_fn_t;
template [[host_name("gemv_f32_opt_s4")]] kernel gemv_f32_opt_fn_t gemv_f32_opt_kernel<4u>;
template [[host_name("gemv_f32_opt_s8")]] kernel gemv_f32_opt_fn_t gemv_f32_opt_kernel<8u>;
template [[host_name("gemv_f32_opt_s16")]] kernel gemv_f32_opt_fn_t gemv_f32_opt_kernel<16u>;

// Same GEMV reading the half2 LUT through the constant address space (no 4 KB threadgroup copy or startup barrier).
// Host selects it for low-fine (fb <= 1) and 4-bit fine (fb == 4) static-rate tensors.
template <uint NSG>
kernel void gemv_f32_opt_const_lut_kernel(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                          constant uint *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                          device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                                          constant uint2 &cfg [[buffer(6)]],
                                          uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[NSG][16];
    if (lut_is_e2m1) {
        constant const uchar *lut_u8 = (constant const uchar *)lut_half2;
        if (!variable_rate && static_fine_bits <= 1u) {
            gemv_f32_opt_body<NSG, false, true>(payload, tile_row_rates, PackedE2M1SubConstLut{lut_u8}, nullptr, nullptr,
                                                stored_row_scales, x, y, cfg, partial, group, sg, lane);
        } else {
            gemv_f32_opt_body<NSG, false, false>(payload, tile_row_rates, PackedE2M1NormConstLut{lut_u8}, nullptr, nullptr,
                                                 stored_row_scales, x, y, cfg, partial, group, sg, lane);
        }
    } else {
        gemv_f32_opt_body<NSG, false, false>(payload, tile_row_rates, lut_half2, nullptr, nullptr,
                                             stored_row_scales, x, y, cfg, partial, group, sg, lane);
    }
}

typedef decltype(gemv_f32_opt_const_lut_kernel<4u>) gemv_f32_opt_const_lut_fn_t;
template [[host_name("gemv_f32_opt_const_lut_s4")]] kernel gemv_f32_opt_const_lut_fn_t gemv_f32_opt_const_lut_kernel<4u>;
template [[host_name("gemv_f32_opt_const_lut_s8")]] kernel gemv_f32_opt_const_lut_fn_t gemv_f32_opt_const_lut_kernel<8u>;
template [[host_name("gemv_f32_opt_const_lut_s16")]] kernel gemv_f32_opt_const_lut_fn_t gemv_f32_opt_const_lut_kernel<16u>;

// Coalesced stored-domain decode: 128 threads/TG process 16 rows x 128 cols (8 tiles).
kernel void decode_f32_stored(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device float *out [[buffer(4)]], constant uint &tiles [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = as_type<uint>(half2(lut[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < tiles) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
        uint outRow = group.y * 16u + r;
        float rs = stored_row_scales[outRow];
        uint cbase = 16u * t;
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) {
            tg[r][cbase + 2u * p]      = pairs[p].x * rs;
            tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc = tiles * 16u;
    uint col = group.x * 128u + tid;
    if (col < pc) {
        ulong base_col = ulong(group.y * 16u) * pc + col;
        for (uint rr = 0; rr < 16u; ++rr) {
            out[base_col + ulong(rr) * pc] = tg[rr][tid];
        }
    }
}

// Rotate one 128-column block per SIMD group. Neighboring tile rows share
// the same rotated input, with contiguous SIMD groups reducing K for each row.
template <bool HasF2Tg, bool SubnormCoarse, bool Wide = false, typename LutPtr>
inline void gemv_f32_opt_rot_in_body(device const uint *payload, device const TileRowRate *tile_row_rates,
                                     LutPtr lut2, threadgroup const half2 *fine_tg,
                                     device const float *stored_row_scales,
                                     device const float *x, device const uchar *in_signs,
                                     device float *y, constant uint4 &cfg,
                                     threadgroup float *x_sm, threadgroup float (*partial)[16],
                                     uint group, uint sg, uint lane, uint nsg, uint tile_rows = 1u) {
    // Packed K/V use the same one-tile reduction tree as standalone 1024-row projections.
    if (Wide && tile_rows == 2u && cfg.y == 6144u && cfg.w == 2560u && group >= 128u) {
        tile_rows = 1u;
        group += 128u;
    }
    const uint splits = nsg / tile_rows;
    const uint tr = Wide ? group * tile_rows + sg / splits : group;
    const uint ks = Wide ? sg % splits : sg;
    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row = tile_row_rates[tr];
    uint nc = variable_rate ? row.nc : static_nc;
    uint fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc / 2u + 8u * fb;
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    device const uint *tile_base = payload + row.word_offset;
    GemvRowAcc ra = gemv_row_acc_zero();
    for (uint b0 = 0u, n_blocks = Wide ? tiles_per_row / 8u : cfg.w >> 7; b0 < n_blocks; b0 += nsg) {
        uint k_base = b0 * 8u;
        uint k_end = min(k_base + 8u * nsg, Wide ? tiles_per_row : cfg.x);
        uint k_step = 2u * splits;
        uint k = k_base + 2u * ks + (lane >> 4);
        // Wide shapes have no padding and at most 608 tiles per row. Start
        // the first packed load before the transform, including Down's short tail.
        device const uint *tile_cur = tile_base;
        RawTileWords cur{};
        if (Wide && k < k_end) {
            tile_cur += k * stride_words;
            load_tile_raw(tile_cur, r, nc, fb, rp, cur);
        }

        uint bx = b0 + sg;
        if (bx < n_blocks) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (Wide || i < cfg.z) ? x[i] : 0.0f;
            }
            v = Wide ? apply_fwht128_signs(v, in_signs, blk_off, lane)
                     : v * load_fwht128_signs(in_signs, blk_off, lane);
            v = fwht128_step_f32(v, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                x_sm[sg * 128u + lane + 32u * j] = v[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k < k_end) {
            if (!Wide) {
                tile_cur += ulong(k) * stride_words;
                load_tile_raw(tile_cur, r, nc, fb, rp, cur);
            }
            for (; k < k_end; ) {
                uint kn = k + k_step;
                device const uint *tile_nxt = tile_base;
                RawTileWords nxt{};
                if (kn < k_end) {
                    tile_nxt += Wide ? ulong(kn * stride_words) : ulong(kn) * stride_words;
                    load_tile_raw(tile_nxt, r, nc, fb, rp, nxt);
                }
                threadgroup const float4 *xp = (threadgroup const float4 *)(x_sm + (k - k_base) * 16u);
                float4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
                eval_tile_raw_acc_f32<HasF2Tg>(tile_cur, cur, lut2, r, half_base, prev_lane, nc, fb, !variable_rate,
                                               row.fine_delta, rp, lut_shift, lut_mask, fine_tg, fine_tg, xv, ra);
                tile_cur = tile_nxt;
                cur = nxt;
                k = kn;
            }
        }
        if (b0 + nsg < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (SubnormCoarse) ra.c *= 4096.0f;
    float acc = gemv_row_acc_finish(ra, fb, !variable_rate, row.fine_delta);
    acc += simd_shuffle_xor(acc, 16u);
    if (lane < 16u) partial[sg][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u && lane < 16u) {
        uint outRow = 16u * tr + r;
        if (outRow < cfg.y) {
            float sum = 0.0f;
            for (uint i = sg; i < sg + splits; ++i) sum += partial[i][r];
            y[outRow] = sum * stored_row_scales[outRow];
        }
    }
}

constant uint rot_tile_rows [[function_constant(8)]];
constant uint rot_sgs [[function_constant(9)]];

kernel void gemv_f32_rot_wide(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              constant uint4 *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device const float *x [[buffer(4)]], device const uchar *in_signs [[buffer(5)]],
                              device float *y [[buffer(6)]], constant uint4 &cfg [[buffer(7)]],
                              threadgroup float4 *x_sm4 [[threadgroup(0)]],
                              uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32][16];
    // Both wide configurations have at least 256 threads. The first input
    // transform barrier also publishes all 1024 packed half2 entries.
    threadgroup uint4 table[256];
    const uint tid = sg * 32u + lane;
    if (tid < 256u) table[tid] = lut_half2[tid];
    gemv_f32_opt_rot_in_body<false, false, true>(payload, tile_row_rates, (threadgroup const uint *)table,
                                                nullptr, stored_row_scales, x, in_signs, y, cfg,
                                                (threadgroup float *)x_sm4, partial, group, sg, lane,
                                                rot_sgs, rot_tile_rows);
}

constant uint ffn_order [[function_constant(10)]];   // 1: load each chain's first tile at its start; 2: prefetch it in the previous chain
constant bool ffn_same_in [[function_constant(12)]]; // Gate and Up share input signs
constant uint ffn_sgs [[function_constant(13)]];     // 16 (M4), 20 or 32 (M5 Ultra)

// Same operations as ep_fwht_post_apply_dense, which the library compiles with safe math.
inline float4 exact_fwht128(float4 v, uint lane) {
#pragma METAL fp math_mode(safe)
    uint4 au = as_type<uint4>(v) & 0x7FFFFFFFu;
    uint umax = simd_max(max(max(au.x, au.y), max(au.z, au.w)));
    bool extreme = (umax > 0x78000000u && umax < 0x7F800000u);
    bool tiny = (umax > 0u && umax < 0x05800000u);
    if (extreme) {
        v *= 0.00390625f;
    } else if (tiny) {
        v = float4(ldexp_pow2_f32(v.x, 64), ldexp_pow2_f32(v.y, 64), ldexp_pow2_f32(v.z, 64), ldexp_pow2_f32(v.w, 64));
    }
    for (ushort h = 1; h < 32; h <<= 1) {
        float4 other = simd_shuffle_xor(v, h);
        v = (lane & h) ? other - v : v + other;
    }
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    v *= (extreme ? (256.0f * 0.08838834764831844f) : 0.08838834764831844f);
    if (tiny) {
        v = float4(ldexp_pow2_f32(v.x, -64), ldexp_pow2_f32(v.y, -64), ldexp_pow2_f32(v.z, -64), ldexp_pow2_f32(v.w, -64));
    }
    return v;
}

inline float4 exact_swiglu(float4 g, float4 u, float4 sign_g, float4 sign_u) {
#pragma METAL fp math_mode(safe)
    g = g * sign_g + 0.0f; // the reference adds a zero bias, which turns -0 into +0
    u = u * sign_u + 0.0f;
    float4 y;
    for (uint j = 0u; j < 4u; ++j) y[j] = (g[j] / (1.0f + precise::exp(-g[j]))) * u[j];
    return y;
}

inline void exact_load_x(device const float *x, device const uchar *signs, threadgroup float *x_sm, uint sg, uint lane) {
    if (sg >= tiles_per_row / 8u) return;
    uint off = sg * 128u, i = off + lane;
    float4 v(x[i], x[i + 32u], x[i + 64u], x[i + 96u]);
    v = fwht128_step_f32(apply_fwht128_signs(v, signs, off, lane), lane);
    for (uint q = 0u; q < 4u; ++q) x_sm[i + 32u * q] = v[q];
}

// One threadgroup owns 128 hidden rows: 16 tile rows (Up 0-7, Gate 8-15), each using the standalone K splits.
// The chains are spread over the SIMD groups and run in rounds. Chain contents and reduction order are unchanged.
kernel void gemv_swiglu_rot(device const uint *pay_u [[buffer(0)]], device const TileRowRate *rr_u [[buffer(1)]],
                      constant uint4 *lut [[buffer(2)]], device const float *sc_u [[buffer(3)]],
                      device const float *x [[buffer(4)]], device const uchar *sin_u [[buffer(5)]],
                      device const uchar *sout_u [[buffer(6)]], device const uint *pay_g [[buffer(7)]],
                      device const TileRowRate *rr_g [[buffer(8)]], device const float *sc_g [[buffer(9)]],
                      device const uchar *sin_g [[buffer(10)]], device const uchar *sout_g [[buffer(11)]],
                      device float *h [[buffer(12)]], threadgroup float4 *x_sm4 [[threadgroup(0)]],
                      uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[160][16];
    threadgroup uint4 table[256];
    threadgroup float act[256];
    threadgroup float *x_sm = (threadgroup float *)x_sm4;
    threadgroup const uint *lut_tg = (threadgroup const uint *)table;
    const uint tid = 32u * sg + lane;
    if (tid < 256u) table[tid] = lut[tid];

    const uint splits = ffn_sgs == 16u ? 4u : 10u;
    const uint rounds = 16u * splits / ffn_sgs, k_step = 2u * splits;
    const uint r = lane & 15u, half_base = lane & 16u, prev_lane = half_base | ((r - 1u) & 15u);
    const uint nc = static_nc, fb = static_fine_bits, stride = nc / 2u + 8u * fb;
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    uint job = sg, j = job / splits;
    TileRowRate row = rr_u[group * 8u + j]; // at most 32 SGs, so the first round only holds Up rows 0-3
    device const uint *base = pay_u + row.word_offset;
    uint k = 2u * (job % splits) + (lane >> 4);
    device const uint *cur_t = base + k * stride;
    RawTileWords cur{};
    load_tile_raw(cur_t, r, nc, fb, rp, cur);
    exact_load_x(x, sin_u, x_sm, sg, lane);
    // M4 needs a second pass for the last four of the 20 input blocks.
    if (ffn_sgs == 16u) exact_load_x(x, sin_u, x_sm, sg + 16u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < rounds; ++t) {
        if (!ffn_same_in && 2u * t == rounds) { // 20 SGs only: rounds 0-3 are Up, 4-7 are Gate
            threadgroup_barrier(mem_flags::mem_threadgroup);
            exact_load_x(x, sin_g, x_sm, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float delta = row.fine_delta;
        const uint njob = job + ffn_sgs;
        device const uint *nbase = base;
        uint nk = 0u;
        if (t + 1u < rounds) {
            j = njob / splits;
            row = j < 8u ? rr_u[group * 8u + j] : rr_g[group * 8u + j - 8u];
            nbase = (j < 8u ? pay_u : pay_g) + row.word_offset;
            nk = 2u * (njob % splits) + (lane >> 4);
        }
        GemvRowAcc ra = gemv_row_acc_zero();
        for (; k < tiles_per_row; ) {
            uint kn = k + k_step;
            device const uint *nxt_t = base;
            RawTileWords nxt{};
            if (kn < tiles_per_row) {
                nxt_t = base + kn * stride;
                load_tile_raw(nxt_t, r, nc, fb, rp, nxt);
            } else if (ffn_order == 2u && t + 1u < rounds) {
                nxt_t = nbase + nk * stride;
                load_tile_raw(nxt_t, r, nc, fb, rp, nxt);
            }
            threadgroup const float4 *xp = x_sm4 + 4u * k;
            float4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
            eval_tile_raw_acc_f32<false>(cur_t, cur, lut_tg, r, half_base, prev_lane, nc, fb, true, delta, rp,
                                         lut_shift, lut_mask, nullptr, nullptr, xv, ra);
            cur_t = nxt_t; cur = nxt; k = kn;
        }
        float acc = gemv_row_acc_finish(ra, fb, true, delta);
        acc += simd_shuffle_xor(acc, 16u);
        if (lane < 16u) partial[job][r] = acc;
        job = njob; base = nbase; k = nk;
        if (ffn_order != 2u && t + 1u < rounds) {
            cur_t = base + k * stride;
            load_tile_raw(cur_t, r, nc, fb, rp, cur);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 16u && lane < 16u) {
        float sum = 0.0f;
        for (uint i = sg * splits; i < sg * splits + splits; ++i) sum += partial[i][r];
        uint o = group * 128u + 16u * (sg & 7u) + r;
        act[16u * sg + r] = sum * (sg < 8u ? sc_u[o] : sc_g[o]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    float4 u(act[lane], act[lane + 32u], act[lane + 64u], act[lane + 96u]);
    float4 g(act[lane + 128u], act[lane + 160u], act[lane + 192u], act[lane + 224u]);
    u = exact_fwht128(u, lane);
    g = exact_fwht128(g, lane);
    float4 y = exact_swiglu(g, u, load_fwht128_signs(sout_g, group * 128u, lane),
                            load_fwht128_signs(sout_u, group * 128u, lane));
    for (uint q = 0u; q < 4u; ++q) h[group * 128u + lane + 32u * q] = y[q];
}


kernel void gemv_f32_opt_rot_in(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const uint4 *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device const float *x [[buffer(4)]], device const uchar *in_signs [[buffer(5)]],
                                device float *y [[buffer(6)]], constant uint4 &cfg [[buffer(7)]],
                                threadgroup float4 *x_sm4 [[threadgroup(0)]],
                                uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    // cfg = {k_tiles, out_rows_lim, valid_cols, pc}; x_sm4 holds NSG rotated 128-col blocks (host-sized).
    uint total_nr = (cfg.y + 15u) / 16u;
    if (group >= total_nr) return;

    threadgroup uint4 table[256];
    threadgroup half2 fine_tg[64];
    threadgroup float partial[16][16];
    gemv_fill_lut_and_fine_tg(lut_half2, table, fine_tg, sg, lane, nsg);
    gemv_f32_opt_rot_in_body<true, false>(payload, tile_row_rates, (threadgroup const uint *)table, fine_tg,
                                          stored_row_scales, x, in_signs, y, cfg, (threadgroup float *)x_sm4,
                                          partial, group, sg, lane, nsg);
}

kernel void gemv_f32_opt_rot_in_clut(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                     constant uint *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                     device const float *x [[buffer(4)]], device const uchar *in_signs [[buffer(5)]],
                                     device float *y [[buffer(6)]], constant uint4 &cfg [[buffer(7)]],
                                     threadgroup float4 *x_sm4 [[threadgroup(0)]],
                                     uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint total_nr = (cfg.y + 15u) / 16u;
    if (group >= total_nr) return;

    threadgroup float partial[16][16];
    threadgroup float *x_sm = (threadgroup float *)x_sm4;
    if (lut_is_e2m1) {
        constant const uchar *lut_u8 = (constant const uchar *)lut_half2;
        if (!variable_rate && static_fine_bits <= 1u) {
            gemv_f32_opt_rot_in_body<false, true>(payload, tile_row_rates, PackedE2M1SubConstLut{lut_u8}, nullptr,
                                                  stored_row_scales, x, in_signs, y, cfg, x_sm,
                                                  partial, group, sg, lane, nsg);
        } else {
            gemv_f32_opt_rot_in_body<false, false>(payload, tile_row_rates, PackedE2M1NormConstLut{lut_u8}, nullptr,
                                                   stored_row_scales, x, in_signs, y, cfg, x_sm,
                                                   partial, group, sg, lane, nsg);
        }
    } else {
        gemv_f32_opt_rot_in_body<false, false>(payload, tile_row_rates, lut_half2, nullptr,
                                               stored_row_scales, x, in_signs, y, cfg, x_sm,
                                               partial, group, sg, lane, nsg);
    }
}

// Fused decode + inSigns row-FWHT outputting FP16 [out_rows, out_cols].
kernel void decode_f16_rot_in(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device const uchar *in_signs [[buffer(4)]], device half *out [[buffer(5)]],
                              constant uint4 &cfg [[buffer(6)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_elems}
    threadgroup uint tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = as_type<uint>(half2(lut[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
    uint st[8];
    load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
    float2 pairs[8];
    decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
    float rs = stored_row_scales[group.y * 16u + r];
    uint cbase = 16u * t;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        tg[r][cbase + 2u * p]      = pairs[p].x * rs;
        tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_col = group.x * 128u;
    float4 sign = load_fwht128_signs(in_signs, blk_col, lane);
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint rr = 4u * sg + k;
        uint outRow = group.y * 16u + rr;
        if (outRow < cfg.y) {
            float4 v(tg[rr][lane], tg[rr][lane + 32u], tg[rr][lane + 64u], tg[rr][lane + 96u]);
            v = fwht128_step_f32(v, lane) * sign;
            ulong row_base = ulong(outRow) * cfg.w;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint col = blk_col + lane + 32u * j;
                if (col < cfg.z) out[row_base + col] = half(v[j]);
            }
        }
    }
}

// Fused decode + inSigns row-FWHT outputting transposed [pc, pr] FP32 for contiguous column-FWHT.
kernel void decode_f32_rot_in_T(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device const uchar *in_signs [[buffer(4)]], device float *out_T [[buffer(5)]],
                                constant uint2 &dims [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    // dims = {tiles, pr}
    threadgroup uint tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = as_type<uint>(half2(lut[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
    uint st[8];
    load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
    float2 pairs[8];
    decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
    float rs = stored_row_scales[group.y * 16u + r];
    uint cbase = 16u * t;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        tg[r][cbase + 2u * p]      = pairs[p].x * rs;
        tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_col = group.x * 128u;
    float4 sign = load_fwht128_signs(in_signs, blk_col, lane);
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint rr = 4u * sg + k;
        float4 v(tg[rr][lane], tg[rr][lane + 32u], tg[rr][lane + 64u], tg[rr][lane + 96u]);
        v = fwht128_step_f32(v, lane) * sign;
        tg[rr][lane] = v.x; tg[rr][lane + 32u] = v.y; tg[rr][lane + 64u] = v.z; tg[rr][lane + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pr = dims.y, row_base = group.y * 16u;
    uint c_local = tid >> 2, r4 = (tid & 3u) * 4u;
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
        uint c = pass * 32u + c_local;
        uint col = blk_col + c;
        ((device float4 *)(out_T + ulong(col) * pr + row_base + r4))[0] =
            float4(tg[r4][c], tg[r4 + 1u][c], tg[r4 + 2u][c], tg[r4 + 3u][c]);
    }
}

// Coalesced stored-domain decode outputting transposed [pc, pr] FP32 for contiguous column-FWHT.
kernel void decode_f32_stored_T(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device float *out_T [[buffer(4)]], constant uint2 &dims [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    // dims = {tiles, pr}
    threadgroup uint tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = as_type<uint>(half2(lut[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < dims.x) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
        float rs = stored_row_scales[group.y * 16u + r];
        uint cbase = 16u * t;
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) {
            tg[r][cbase + 2u * p]      = pairs[p].x * rs;
            tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc = dims.x * 16u, pr = dims.y;
    uint blk_col = group.x * 128u, row_base = group.y * 16u;
    uint c_local = tid >> 2, r4 = (tid & 3u) * 4u;
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
        uint c = pass * 32u + c_local;
        uint col = blk_col + c;
        if (col < pc) {
            ((device float4 *)(out_T + ulong(col) * pr + row_base + r4))[0] =
                float4(tg[r4][c], tg[r4 + 1u][c], tg[r4 + 2u][c], tg[r4 + 3u][c]);
        }
    }
}

// Contiguous-load FWHT128 over transposed [pc, pr] scratch -> fused coalesced FP16 output [out_rows, out_cols].
kernel void fwht128_batch_cols_from_T_to_f16(device const float *data_T [[buffer(0)]], device const uchar *out_signs [[buffer(1)]],
                                             device half *out [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                             constant uint &pr [[buffer(4)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {pc, out_rows, out_cols, dst_stride_elems}
    threadgroup half tg_h[128][34];
    uint row_base = group.x * 128u, col_base = group.y * 32u;
    float4 sign = load_fwht128_signs(out_signs, row_base, lane);
    for (uint k = 0; k < 8u; ++k) {
        uint c = 8u * sg + k;
        if (col_base + c < cfg.x) {
            device const float *src_c = data_T + ulong(col_base + c) * pr + row_base;
            float4 v(src_c[lane], src_c[lane + 32u], src_c[lane + 64u], src_c[lane + 96u]);
            v = fwht128_step_f32(v, lane) * sign;
            tg_h[lane][c]        = half(v.x);
            tg_h[lane + 32u][c]  = half(v.y);
            tg_h[lane + 64u][c]  = half(v.z);
            tg_h[lane + 96u][c]  = half(v.w);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = col_base + lane;
    if (col < cfg.z) {
        uint max_r = (cfg.y > row_base) ? min(128u, cfg.y - row_base) : 0u;
        for (uint r = sg; r < max_r; r += 4u)
            out[ulong(row_base + r) * cfg.w + col] = tg_h[r][lane];
    }
}

// Fused decode + inSigns row-FWHT outputting full [pr, pc] FP32 for subsequent outSigns column-FWHT or CPU memcpy.
kernel void decode_f32_rot_in(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device const uchar *in_signs [[buffer(4)]], device float *out [[buffer(5)]],
                              constant uint &tiles [[buffer(6)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = as_type<uint>(half2(lut[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
    uint st[8];
    load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
    float2 pairs[8];
    decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
    float rs = stored_row_scales[group.y * 16u + r];
    uint cbase = 16u * t;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        tg[r][cbase + 2u * p]      = pairs[p].x * rs;
        tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc = tiles * 16u;
    uint blk_col = group.x * 128u;
    float4 sign = load_fwht128_signs(in_signs, blk_col, lane);
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint rr = 4u * sg + k;
        uint outRow = group.y * 16u + rr;
        float4 v(tg[rr][lane], tg[rr][lane + 32u], tg[rr][lane + 64u], tg[rr][lane + 96u]);
        v = fwht128_step_f32(v, lane) * sign;
        ulong row_base = ulong(outRow) * pc + blk_col + lane;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) out[row_base + 32u * j] = v[j];
    }
}

// Coalesced column-wise FWHT128 over 128 rows x 32 contiguous columns per TG -> out [pr, pc] float.
kernel void fwht128_cols_f32(device float *data [[buffer(0)]], device const uchar *out_signs [[buffer(1)]],
                             constant uint &pc [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg[32][129];
    uint row_base = group.x * 128u, col_base = group.y * 32u;
    if (col_base + lane < pc) {
        for (uint r = sg; r < 128u; r += 4u)
            tg[lane][r] = data[ulong(row_base + r) * pc + col_base + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 sign = load_fwht128_signs(out_signs, row_base, lane);
    for (uint k = 0; k < 8u; ++k) {
        uint c = 8u * sg + k;
        if (col_base + c < pc) {
            float4 v(tg[c][lane], tg[c][lane + 32u], tg[c][lane + 64u], tg[c][lane + 96u]);
            v = fwht128_step_f32(v, lane) * sign;
            tg[c][lane] = v.x; tg[c][lane + 32u] = v.y; tg[c][lane + 64u] = v.z; tg[c][lane + 96u] = v.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col_base + lane < pc) {
        for (uint r = sg; r < 128u; r += 4u)
            data[ulong(row_base + r) * pc + col_base + lane] = tg[lane][r];
    }
}

// group.x selects a block along the transformed dimension (or batch/blocks with 8 simdgroups/TG).
// cfg = {step, lineStride, preSign_and_hasSigns_flags (bit0: preSign, bit1: hasSigns), lines}, blocks_per_line.
kernel void fwht128_f32(device float *data [[buffer(0)]], device const uchar *signs [[buffer(1)]],
                        constant uint4 &cfg [[buffer(2)]], constant uint &blocks_per_line [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint bx, by;
    if (cfg.w == 1u) {
        bx = group.x * 8u + sg; by = 0u;
        if (bx >= blocks_per_line) return;
    } else {
        bx = group.x; by = group.y * 8u + sg;
        if (by >= cfg.w) return;
    }
    uint index = bx * 128u + lane;
    device float *a = data + ulong(by) * cfg.y + ulong(index) * cfg.x;
    bool pre_sign = (cfg.z & 1u) != 0u, has_signs = (cfg.z & 2u) != 0u;
    float4 v, sign = float4(1.0f);
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (has_signs) sign[j] = ((signs[i >> 3] >> (i & 7u)) & 1u) ? -1.0f : 1.0f;
        v[j] = a[ulong(j) * 32u * cfg.x];
    }
    if (has_signs && pre_sign) v *= sign;
    v = fwht128_step_f32(v, lane);
    if (has_signs && !pre_sign) v *= sign;
    for (uint j = 0; j < 4u; ++j) a[ulong(j) * 32u * cfg.x] = v[j];
}

kernel void fwht128_f16(device half *data [[buffer(0)]], device const uchar *signs [[buffer(1)]],
                        constant uint4 &cfg [[buffer(2)]], constant uint &blocks_per_line [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint bx, by;
    if (cfg.w == 1u) {
        bx = group.x * 8u + sg; by = 0u;
        if (bx >= blocks_per_line) return;
    } else {
        bx = group.x; by = group.y * 8u + sg;
        if (by >= cfg.w) return;
    }
    uint index = bx * 128u + lane;
    device half *a = data + ulong(by) * cfg.y + ulong(index) * cfg.x;
    bool pre_sign = (cfg.z & 1u) != 0u, has_signs = (cfg.z & 2u) != 0u;
    float4 v, sign = float4(1.0f);
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (has_signs) sign[j] = ((signs[i >> 3] >> (i & 7u)) & 1u) ? -1.0f : 1.0f;
        v[j] = float(a[ulong(j) * 32u * cfg.x]);
    }
    if (has_signs && pre_sign) v *= sign;
    v = fwht128_step_f32(v, lane);
    if (has_signs && !pre_sign) v *= sign;
    for (uint j = 0; j < 4u; ++j) a[ulong(j) * 32u * cfg.x] = half(v[j]);
}

// Fused f16 input pad + preSign + FWHT128 for GEMV activation vector (batch=1).
kernel void f16_to_f32_pad_fwht(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v, sign = load_fwht128_signs(signs, bx * 128u, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < cfg.x) ? float(src[i]) : 0.0f;
    }
    v = fwht128_step_f32(v * sign, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) dst[index + 32u * j] = v[j];
}

// Fused postSign FWHT128 + crop + f32->f16 conversion for GEMV output vector (batch=1).
kernel void fwht128_f32_to_f16(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                               device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v(src[index], src[index + 32u], src[index + 64u], src[index + 96u]);
    float4 sign = load_fwht128_signs(signs, bx * 128u, lane);
    v = fwht128_step_f32(v, lane) * sign;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (i < cfg.x) dst[i] = half(v[j]);
    }
}

// Precompute per-row INT8 quantization params (run once per tensor per decode mode) so runtime dequant_i8 is 1-pass.
kernel void precompute_i8_row_params(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                     device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                     device const uchar *tile_row_i8_grid_eligible [[buffer(4)]],
                                     device I8RowParam *out_params [[buffer(5)]],
                                     constant uint4 &cfg [[buffer(6)]], constant uint2 &flags [[buffer(7)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {tiles, out_rows, out_cols, pad}; flags = {i8_grid_mode, may_have_overflow}
    threadgroup float2 tg_lut[1024];
    threadgroup uint mx_tg[16][16];
    threadgroup uint ovf_tg[16][16];
    uint tid = 32u * sg + lane, r = lane & 15u;
    uint outRow = group * 16u + r;
    bool eligible = (flags.x != 0u) && (flags.x == 1u || tile_row_i8_grid_eligible[group] != 0u);
    if (eligible && flags.y == 0u) {
        if (sg == 0u && lane < 16u && outRow < cfg.y) {
            float rs = stored_row_scales[outRow];
            out_params[outRow] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        }
        return;
    }
    for (uint i = tid; i <= lut_mask; i += 256u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint half_sg = 2u * sg + (lane >> 4), prev_lane = (lane & 16u) | ((r - 1u) & 15u);
    uint valid_tiles = (cfg.z + 15u) / 16u;
    float rs = (outRow < cfg.y) ? stored_row_scales[outRow] : 0.0f;
    uint mx_bits = 0u;
    uint ovf = 0u;
    for (uint tc = half_sg; tc < valid_tiles; tc += 16u) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, prev_lane, nc, st);
        if (outRow < cfg.y) {
            float2 pairs[8];
            decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
            uint col_base = tc * 16u;
            #pragma unroll
            for (uint p = 0; p < 8u; ++p) {
                uint col0 = col_base + 2u * p;
                if (col0 < cfg.z) {
                    if (eligible) {
                        float qx = rint(pairs[p].x * 64.0f);
                        if (qx < -127.0f || qx > 127.0f) ovf = 1u;
                    }
                    mx_bits = max(mx_bits, as_type<uint>(pairs[p].x) & 0x7FFFFFFFu);
                }
                if (col0 + 1u < cfg.z) {
                    if (eligible) {
                        float qy = rint(pairs[p].y * 64.0f);
                        if (qy < -127.0f || qy > 127.0f) ovf = 1u;
                    }
                    mx_bits = max(mx_bits, as_type<uint>(pairs[p].y) & 0x7FFFFFFFu);
                }
            }
        }
    }
    mx_tg[half_sg][r] = mx_bits;
    ovf_tg[half_sg][r] = ovf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u && outRow < cfg.y) {
        uint m_raw_u = 0u;
        uint o = 0u;
        for (uint i = 0; i < 16u; ++i) {
            m_raw_u = max(m_raw_u, mx_tg[i][r]);
            o |= ovf_tg[i][r];
        }
        uint rs_u = as_type<uint>(rs) & 0x7FFFFFFFu;
        if (eligible && o == 0u) {
            out_params[outRow] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        } else if (m_raw_u == 0u || rs_u == 0u) {
            out_params[outRow] = I8RowParam{0.0f, rs, 0.0f, 0u};
        } else {
            float m_raw = as_type<float>(m_raw_u);
            int exp_sum = int((rs_u >> 23u) & 0xFFu) + int((m_raw_u >> 23u) & 0xFFu) - 254;
            bool tiny_candidate = (rs_u < 0x05800000u) || (m_raw_u < 0x05800000u) || (exp_sum < -115);
            if (tiny_candidate) {
                float rs_b = rs, m_raw_b = m_raw;
                int shift = 0;
                uint mode = 0u;
                if (rs_u < 0x21800000u) {
                    rs_b = ldexp_pow2_f32(rs, 64);
                    shift += 64;
                    mode = 2u;
                }
                if (m_raw_u < 0x21800000u) {
                    m_raw_b = ldexp_pow2_f32(m_raw, 64);
                    shift += 64;
                    mode = 3u;
                }
                if (shift == 0) {
                    rs_b = ldexp_pow2_f32(rs, 64);
                    shift = 64;
                    mode = 2u;
                }
                if (exp_sum < -115) {
                    float m_b = m_raw_b * rs_b;
                    if (m_b <= 0.0f) {
                        out_params[outRow] = I8RowParam{0.0f, rs, 0.0f, 0u};
                    } else {
                        float sc = ldexp_pow2_f32(m_b / 127.0f, -shift);
                        out_params[outRow] = I8RowParam{sc, rs_b, m_b, mode};
                    }
                } else {
                    float rs_s = rs_b, m_s = m_raw_b;
                    int net_shift = shift;
                    if (m_raw_u >= 0x5D800000u) {
                        m_s = ldexp_pow2_f32(m_raw_b, -64);
                        net_shift -= 64;
                    }
                    if (rs_u >= 0x5D800000u) {
                        rs_s = ldexp_pow2_f32(rs_b, -64);
                        net_shift -= 64;
                    }
                    float m = ldexp_pow2_f32(m_s * rs_s, -net_shift);
                    float sc = m / 127.0f, inv = 127.0f / m;
                    out_params[outRow] = I8RowParam{sc, rs, inv, 0u};
                }
            } else {
                float m = m_raw * rs;
                float sc = m / 127.0f, inv = 127.0f / m;
                out_params[outRow] = I8RowParam{sc, rs, inv, 0u};
            }
        }
    }
}

// Single-pass coalesced INT8 dequant using precomputed per-row params (zero temp buffers, writes q8 + dst_row_scales).
kernel void decode_i8_with_params(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                  device const float2 *lut [[buffer(2)]], device const I8RowParam *params [[buffer(3)]],
                                  device char *out_q [[buffer(4)]], device float *dst_row_scales [[buffer(5)]],
                                  constant uint4 &cfg [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_bytes}
    threadgroup float2 tg_lut[1024];
    threadgroup char tg_q[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < cfg.x) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        uint outRow = group.y * 16u + r;
        if (outRow < cfg.y) {
            float2 pairs[8];
            decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
            I8RowParam prm = params[outRow];
            if (group.x == 0u && t == 0u) dst_row_scales[outRow] = prm.dst_scale;
            uint cbase = 16u * t;
            #pragma unroll
            for (uint p = 0; p < 8u; ++p) {
                float qx, qy;
                if (prm.is_grid == 1u) {
                    qx = rint(pairs[p].x * 64.0f);
                    qy = rint(pairs[p].y * 64.0f);
                } else if (prm.is_grid == 2u) {
                    qx = quant_i8_exact_ratio(pairs[p].x * prm.rscale, prm.inv);
                    qy = quant_i8_exact_ratio(pairs[p].y * prm.rscale, prm.inv);
                } else if (prm.is_grid == 3u) {
                    qx = quant_i8_exact_ratio(ldexp_pow2_f32(pairs[p].x, 64) * prm.rscale, prm.inv);
                    qy = quant_i8_exact_ratio(ldexp_pow2_f32(pairs[p].y, 64) * prm.rscale, prm.inv);
                } else {
                    qx = rint((pairs[p].x * prm.rscale) * prm.inv);
                    qy = rint((pairs[p].y * prm.rscale) * prm.inv);
                }
                tg_q[r][cbase + 2u * p]      = char(clamp(qx, -127.0f, 127.0f));
                tg_q[r][cbase + 2u * p + 1u] = char(clamp(qy, -127.0f, 127.0f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = group.x * 128u + tid;
    if (col < cfg.z) {
        uint max_r = (cfg.y > group.y * 16u) ? min(16u, cfg.y - group.y * 16u) : 0u;
        ulong base_col = ulong(group.y * 16u) * cfg.w + col;
        for (uint rr = 0; rr < max_r; ++rr) {
            out_q[base_col + ulong(rr) * cfg.w] = tg_q[rr][tid];
        }
    }
}

// Coalesced single-pass stored-domain decode directly to FP16 [out_rows, out_cols] (8 tiles = 128 cols x 16 rows per TG).
kernel void decode_f16_stored(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device half *out [[buffer(4)]], constant uint4 &cfg [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_elems}
    threadgroup float2 tg_lut[1024];
    threadgroup half tg_h[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < cfg.x) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        uint outRow = group.y * 16u + r;
        if (outRow < cfg.y) {
            float2 pairs[8];
            decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
            float rs = stored_row_scales[outRow];
            uint cbase = 16u * t;
            #pragma unroll
            for (uint p = 0; p < 8u; ++p) {
                tg_h[r][cbase + 2u * p]      = half(pairs[p].x * rs);
                tg_h[r][cbase + 2u * p + 1u] = half(pairs[p].y * rs);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = group.x * 128u + tid;
    if (col < cfg.z) {
        uint max_r = (cfg.y > group.y * 16u) ? min(16u, cfg.y - group.y * 16u) : 0u;
        ulong base_col = ulong(group.y * 16u) * cfg.w + col;
        for (uint rr = 0; rr < max_r; ++rr) {
            out[base_col + ulong(rr) * cfg.w] = tg_h[rr][tid];
        }
    }
}

kernel void f16_to_f32_pad(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                           constant uint2 &cfg [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    // cfg = {valid_n, padded_n}
    if (gid < cfg.y) dst[gid] = gid < cfg.x ? float(src[gid]) : 0.0f;
}

// Fused f32 input pad + optional preSign + FWHT128 for GEMV activation vector (batch=1).
kernel void f32_pad_fwht(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                         device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v, sign = load_fwht128_signs(signs, bx * 128u, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < cfg.x) ? src[i] : 0.0f;
    }
    v = fwht128_step_f32(v * sign, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) dst[index + 32u * j] = v[j];
}

kernel void f32_pad(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                    constant uint2 &cfg [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    // cfg = {valid_n, padded_n}
    if (gid < cfg.y) dst[gid] = gid < cfg.x ? src[gid] : 0.0f;
}

// Fused postSign FWHT128 + crop for FP32 GEMV output vector (batch=1).
kernel void fwht128_f32_crop(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                             device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v(src[index], src[index + 32u], src[index + 64u], src[index + 96u]);
    float4 sign = load_fwht128_signs(signs, bx * 128u, lane);
    v = fwht128_step_f32(v, lane) * sign;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (i < cfg.x) dst[i] = v[j];
    }
}

// Batched strided input pad + preSign + FWHT128 for GEMM_F32 (batch >= 2).
kernel void f32_strided_pad_fwht_batch(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                       device const uchar *signs [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                       constant ulong &ld_src [[buffer(4)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_cols, pc, batch, pad}
    uint bx = group.x;
    uint b  = group.y * 8u + sg;
    if (bx >= (cfg.y >> 7) || b >= cfg.z) return;
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;
    device const float *srow = src + ulong(b) * ld_src;
    device float *drow = dst + ulong(b) * cfg.y;
    float4 v, sign = load_fwht128_signs(signs, blk_off, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < cfg.x) ? srow[i] : 0.0f;
    }
    v = fwht128_step_f32(v * sign, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) drow[index + 32u * j] = v[j];
}

// Batched postSign FWHT128 + crop to strided FP32 output for GEMM_F32.
kernel void fwht128_batch_f32_crop_strided(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                           device const uchar *signs [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                           constant ulong &ld_dst [[buffer(4)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_rows, pr, batch, pad}
    uint bx = group.x;
    uint b  = group.y * 8u + sg;
    if (bx >= (cfg.y >> 7) || b >= cfg.z) return;
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;
    device const float *srow = src + ulong(b) * cfg.y;
    device float *drow = dst + ulong(b) * ld_dst;
    float4 v(srow[index], srow[index + 32u], srow[index + 64u], srow[index + 96u]);
    float4 sign = load_fwht128_signs(signs, blk_off, lane);
    v = fwht128_step_f32(v, lane) * sign;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (i < cfg.x) drow[i] = v[j];
    }
}

// Each SIMD group owns a complete 128-column transform. Sum unscaled
// partials first so cancellation precedes even very large row scales.
kernel void fwht128_split_k(device const float *partials [[buffer(0)]], device float *dst [[buffer(1)]],
                            device const uchar *signs [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                            constant ulong &ld_dst [[buffer(4)]], device const float *ws [[buffer(5)]],
                            device const float *xs [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint m = group.y * 8u + sg;
    if (m >= cfg.z) return;
    const uint block = group.x * 128u;
    const uint col = block + lane;
    device const float *p = partials + m * cfg.y + col;
    float4 v(p[0], p[32], p[64], p[96]);
    for (uint k = 1; k < cfg.w; ++k) {
        p += cfg.z * cfg.y;
        v += float4(p[0], p[32], p[64], p[96]);
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) v[j] = scale_dot(v[j], ws[col + 32u * j], xs[m]);
    v = fwht128_step_f32(v, lane) * load_fwht128_signs(signs, block, lane);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) dst[ulong(m) * ld_dst + col + 32u * j] = v[j];
}

// 2D strided FP32 copy helper for overlapping src/dst in GEMM_F32.
kernel void f32_copy_2d(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                        constant uint2 &dims [[buffer(2)]], constant ulong2 &strides [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    // dims = {cols, rows}, strides = {ld_src, ld_dst}
    if (gid.x < dims.x && gid.y < dims.y) {
        dst[ulong(gid.y) * strides.y + gid.x] = src[ulong(gid.y) * strides.x + gid.x];
    }
}

inline ushort row128_u16(device const uchar *p) {
    return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint row128_u32(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline uint row128_unpack_fine(device const uchar *fine_base, uint g, uint c16, uint fb) {
    if (fb == 1u) return (row128_u16(fine_base + 2u * g) >> c16) & 1u;
    if (fb == 2u) return (row128_u32(fine_base + 4u * g) >> (2u * c16)) & 3u;
    if (fb == 3u) {
        uint lo2 = (row128_u32(fine_base + 4u * g) >> (2u * c16)) & 3u;
        uint b1 = (row128_u16(fine_base + 32u + 2u * g) >> c16) & 1u;
        return lo2 | (b1 << 2u);
    }
    uint f4 = (row128_u32(fine_base + (c16 < 8u ? 0u : 32u) + 4u * g) >> (4u * (c16 & 7u))) & 15u;
    if (fb == 4u) return f4;
    if (fb == 5u) return f4 | (((row128_u16(fine_base + 64u + 2u * g) >> c16) & 1u) << 4u);
    return f4 | (((row128_u32(fine_base + 64u + 4u * g) >> (2u * c16)) & 3u) << 4u);
}

inline float4 row128_decode_block_f32(device const uchar *tile_bytes_ptr, float row_scale,
                                      device const float2 *lut, device const uchar *in_signs,
                                      constant RowTileCfg &cfg, uint tc, uint lane) {
    #pragma clang fp contract(off)
    uint side = lane & 1u;
    uint grp_in_half = lane >> 4u;
    uint pair_in_grp = (lane >> 1u) & 7u;
    uint col_in_grp = lane & 15u;
    float fcenter = cfg.fb ? (0.5f * float((1u << cfg.fb) - 1u)) : 0.0f;
    device const uchar *fine_base = tile_bytes_ptr + cfg.nc;
    uint total_bits = 8u * cfg.nc;
    float4 v;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint g = 2u * k + grp_in_half;
        uint j = g * 8u + pair_in_grp;
        uint end_b = ((j + 1u) * cfg.nc) >> 3u;
        uint start = (end_b >= 16u) ? (end_b - 16u) : (total_bits + end_b - 16u);
        uint i0 = start >> 3u;
        uint bi = start & 7u;
        uint i1 = (i0 + 1u == cfg.nc) ? 0u : (i0 + 1u);
        uint i2 = (i1 + 1u == cfg.nc) ? 0u : (i1 + 1u);
        uint w24 = (uint(tile_bytes_ptr[i0]) << 16u) |
                   (uint(tile_bytes_ptr[i1]) << 8u) |
                   uint(tile_bytes_ptr[i2]);
        uint state = (w24 >> (8u - bi)) & 0xFFFFu;
        uint h = state * 0x61C88647u;
        float2 lp = lut[(h >> cfg.lut_shift) & cfg.lut_mask];
        float w = (side == 0u) ? lp.x : lp.y;
        if ((h & ((side == 0u) ? 0x00008000u : 0x80000000u)) != 0u) w = -w;
        if (cfg.fb) {
            uint u = row128_unpack_fine(fine_base, g, col_in_grp, cfg.fb);
            w += cfg.fine_delta * (float(u) - fcenter);
        }
        v[k] = w * row_scale;
    }
    if (cfg.rot_in != 0u) {
        v = fwht128_step_f32(v, lane) * load_fwht128_signs(in_signs, tc * 128u, lane);
    }
    return v;
}

kernel void decode_row128_f32(device const uchar *payload [[buffer(0)]],
                              device const float2 *lut [[buffer(1)]],
                              device const float *scales [[buffer(2)]],
                              device const uchar *in_signs [[buffer(3)]],
                              device float *out [[buffer(4)]],
                              constant RowTileCfg &cfg [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y * 8u + sg;
    uint tc = group.x;
    uint tpr = cfg.pc >> 7u;
    if (row >= cfg.rows || tc >= tpr) return;
    ulong row_pitch = ulong(tpr) * ulong(cfg.tile_bytes);
    device const uchar *tile_ptr = payload + ulong(row) * row_pitch + ulong(tc) * ulong(cfg.tile_bytes);
    float4 v = row128_decode_block_f32(tile_ptr, scales[row], lut, in_signs, cfg, tc, lane);
    uint col0 = tc * 128u;
    device float *drow = out + ulong(row) * cfg.dst_stride_elems;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint col = col0 + lane + 32u * k;
        if (col < cfg.cols) drow[col] = v[k];
    }
}

kernel void decode_row128_f16(device const uchar *payload [[buffer(0)]],
                              device const float2 *lut [[buffer(1)]],
                              device const float *scales [[buffer(2)]],
                              device const uchar *in_signs [[buffer(3)]],
                              device half *out [[buffer(4)]],
                              constant RowTileCfg &cfg [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y * 8u + sg;
    uint tc = group.x;
    uint tpr = cfg.pc >> 7u;
    if (row >= cfg.rows || tc >= tpr) return;
    ulong row_pitch = ulong(tpr) * ulong(cfg.tile_bytes);
    device const uchar *tile_ptr = payload + ulong(row) * row_pitch + ulong(tc) * ulong(cfg.tile_bytes);
    float4 v = row128_decode_block_f32(tile_ptr, scales[row], lut, in_signs, cfg, tc, lane);
    uint col0 = tc * 128u;
    device half *drow = out + ulong(row) * cfg.dst_stride_elems;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint col = col0 + lane + 32u * k;
        if (col < cfg.cols) drow[col] = half(v[k]);
    }
}

kernel void get_rows_row128_f32(device const uchar *payload [[buffer(0)]],
                                device const float2 *lut [[buffer(1)]],
                                device const float *scales [[buffer(2)]],
                                device const uchar *in_signs [[buffer(3)]],
                                device const int *row_ids [[buffer(4)]],
                                device float *out [[buffer(5)]],
                                constant RowTileCfg &cfg [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint out_idx = group.y * 8u + sg;
    uint tc = group.x;
    uint tpr = cfg.pc >> 7u;
    if (out_idx >= cfg.n_rows_gather || tc >= tpr) return;
    int rid = row_ids[out_idx];
    uint col0 = tc * 128u;
    device float *drow = out + ulong(out_idx) * cfg.dst_stride_elems;
    if (rid < 0 || uint(rid) >= cfg.rows) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint col = col0 + lane + 32u * k;
            if (col < cfg.cols) drow[col] = 0.0f;
        }
        return;
    }
    uint row = uint(rid);
    ulong row_pitch = ulong(tpr) * ulong(cfg.tile_bytes);
    device const uchar *tile_ptr = payload + ulong(row) * row_pitch + ulong(tc) * ulong(cfg.tile_bytes);
    float4 v = row128_decode_block_f32(tile_ptr, scales[row], lut, in_signs, cfg, tc, lane);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint col = col0 + lane + 32u * k;
        if (col < cfg.cols) drow[col] = v[k];
    }
}

// Dense F32 linear on 1x128 row tiles. A simdgroup owns whole rows and evaluates four tiles at a time; a lane owns one
// 16-column group (8 pairs), which is exactly the unit whose coarse bits and fine planes are contiguous in the payload.
// Tiles are only 2-byte aligned, so payload loads use 16-bit types. The rate and LUT size are function constants.
struct Row128LinearCfg {
    uint  rows;
    uint  tiles;
    uint  tile_u16;
    float fine_delta;
    ulong ld_x;
    ulong ld_y;
};

// Raw payload words of one group: up to five big-endian coarse words and the fine planes.
struct Row128Group {
    uint c0, c1, c2;
    uint f0, f1, f2;
};

constant uint kRow128RowsPerSg = 16u;

inline uint row128_be16(ushort v) { return uint(rotate(v, ushort(8))); }

inline Row128Group row128_load_group(device const ushort *tile, uint g, thread const uint *wi) {
    const uint nc = static_nc, fb = static_fine_bits;
    Row128Group r{};
    r.c0 = (row128_be16(tile[wi[0]]) << 16u) | row128_be16(tile[wi[1]]);
    r.c1 = row128_be16(tile[wi[2]]) << 16u;
    if (nc != 32u) r.c1 |= row128_be16(tile[wi[3]]);
    if (nc > 40u) r.c2 = row128_be16(tile[wi[4]]) << 16u;
    device const ushort *fine = tile + nc / 2u;
    if (fb == 1u) r.f0 = fine[g];
    if (fb >= 2u) r.f0 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(fine + 2u * g)));
    if (fb == 3u) r.f2 = fine[16u + g];
    if (fb >= 4u) r.f1 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(fine + 16u + 2u * g)));
    if (fb == 5u) r.f2 = fine[32u + g];
    if (fb == 6u) r.f2 = as_type<uint>(ushort2(*(device const packed_ushort2 *)(fine + 32u + 2u * g)));
    return r;
}

// 16-bit trellis state starting `o` bits into the coarse words.
inline uint row128_state(thread const Row128Group &r, uint o) {
    if (o <= 16u) return (r.c0 >> (16u - o)) & 0xFFFFu;
    if (o < 32u) return ((r.c0 << (o - 16u)) | (r.c1 >> (48u - o))) & 0xFFFFu;
    if (o <= 48u) return (r.c1 >> (48u - o)) & 0xFFFFu;
    return ((r.c1 << (o - 48u)) | (r.c2 >> (80u - o))) & 0xFFFFu;
}

inline uint2 row128_fine_pair(thread const Row128Group &r, uint p) {
    const uint fb = static_fine_bits;
    if (fb == 1u) return (uint2(r.f0) >> uint2(2u * p, 2u * p + 1u)) & 1u;
    uint2 lo;
    if (fb <= 3u) lo = (uint2(r.f0) >> uint2(4u * p, 4u * p + 2u)) & 3u;
    else lo = (uint2(p < 4u ? r.f0 : r.f1) >> uint2(8u * (p & 3u), 8u * (p & 3u) + 4u)) & 15u;
    if (fb == 3u) lo |= ((uint2(r.f2) >> uint2(2u * p, 2u * p + 1u)) & 1u) << 2u;
    if (fb == 5u) lo |= ((uint2(r.f2) >> uint2(2u * p, 2u * p + 1u)) & 1u) << 4u;
    if (fb == 6u) lo |= ((uint2(r.f2) >> uint2(4u * p, 4u * p + 2u)) & 3u) << 4u;
    return lo;
}

template <uint M>
kernel void gemm_row128_f32(device const ushort *payload [[buffer(0)]], constant uint *lut [[buffer(1)]],
                            device const float *scales [[buffer(2)]], device const packed_float2 *x [[buffer(3)]],
                            device float *y [[buffer(4)]], constant Row128LinearCfg &cfg [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint N = M < 4u ? 4u : 2u; // rows decoded side by side: fewer activation loads, bounded by registers
    const uint nc = static_nc;
    const uint first = (group * 8u + sg) * kRow128RowsPerSg;
    if (first >= cfg.rows) return;
    const uint count = min(kRow128RowsPerSg, cfg.rows - first);
    const uint pitch = cfg.tiles * cfg.tile_u16;
    const float fcenter = 0.5f * float((1u << static_fine_bits) - 1u);
    const uint g = lane & 7u;
    // The first window of group g starts 16 bits before its first pair ends; the ring wraps for g == 0.
    const uint start = g * nc + nc / 8u + 8u * nc - 16u, words = nc / 2u;
    const uint bit0 = (nc == 32u) ? 4u : (start & 15u);
    uint wi[5];
    #pragma unroll
    for (uint i = 0u; i < 5u; ++i) wi[i] = ((start >> 4u) + i) % words;
    for (uint r = 0u; r < count; r += N) {
        const uint row = first + r;
        device const ushort *tile[N];
        float coarse[N][M], fine[N][M];
        #pragma unroll
        for (uint n = 0u; n < N; ++n) {
            tile[n] = payload + ulong(first + min(r + n, count - 1u)) * pitch + (lane >> 3u) * cfg.tile_u16;
            #pragma unroll
            for (uint m = 0u; m < M; ++m) coarse[n][m] = fine[n][m] = 0.0f;
        }
        for (uint tc = lane >> 3u; tc < cfg.tiles; tc += 4u) {
            Row128Group raw[N];
            #pragma unroll
            for (uint n = 0u; n < N; ++n) {
                raw[n] = row128_load_group(tile[n], g, wi);
                tile[n] += 4u * cfg.tile_u16;
            }
            device const packed_float2 *xp = x + tc * 64u + g * 8u;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                const uint o = bit0 + (((p + 1u) * nc) >> 3u) - nc / 8u;
                float2 xv[M];
                #pragma unroll
                for (uint m = 0u; m < M; ++m) xv[m] = float2(xp[ulong(m) * cfg.ld_x + p]);
                #pragma unroll
                for (uint n = 0u; n < N; ++n) {
                    uint h = row128_state(raw[n], o) * 0x61C88647u;
                    float2 w = float2(as_type<half2>(lut[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u)));
                    float2 u = 0.0f;
                    if (static_fine_bits != 0u) u = float2(row128_fine_pair(raw[n], p)) - fcenter;
                    #pragma unroll
                    for (uint m = 0u; m < M; ++m) {
                        coarse[n][m] += dot(w, xv[m]);
                        if (static_fine_bits != 0u) fine[n][m] += dot(u, xv[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint n = 0u; n < N; ++n) {
            #pragma unroll
            for (uint m = 0u; m < M; ++m) {
                float acc = simd_sum(coarse[n][m] + cfg.fine_delta * fine[n][m]);
                if (lane == 0u && r + n < count) y[ulong(m) * cfg.ld_y + row + n] = acc * scales[row + n];
            }
        }
    }
}

typedef decltype(gemm_row128_f32<1u>) gemm_row128_f32_fn_t;
template [[host_name("gemm_row128_f32_m1")]] kernel gemm_row128_f32_fn_t gemm_row128_f32<1u>;
template [[host_name("gemm_row128_f32_m2")]] kernel gemm_row128_f32_fn_t gemm_row128_f32<2u>;
template [[host_name("gemm_row128_f32_m4")]] kernel gemm_row128_f32_fn_t gemm_row128_f32<4u>;
template [[host_name("gemm_row128_f32_m8")]] kernel gemm_row128_f32_fn_t gemm_row128_f32<8u>;

inline uint tile16_unpack_fine(device const uint *plane, uint r_in, uint c16, uint fb) {
    if (fb == 1u) return (((device const ushort *)plane)[r_in] >> c16) & 1u;
    if (fb == 2u) return (plane[r_in] >> (2u * c16)) & 3u;
    if (fb == 3u) {
        uint lo2 = (plane[r_in] >> (2u * c16)) & 3u;
        uint b1 = (((device const ushort *)(plane + 16u))[r_in] >> c16) & 1u;
        return lo2 | (b1 << 2u);
    }
    uint f4 = (plane[(c16 < 8u ? 0u : 16u) + r_in] >> (4u * (c16 & 7u))) & 15u;
    if (fb == 4u) return f4;
    if (fb == 5u) return f4 | (((((device const ushort *)(plane + 32u))[r_in] >> c16) & 1u) << 4u);
    return f4 | (((plane[32u + r_in] >> (2u * c16)) & 3u) << 4u);
}

kernel void get_rows_tile16_f32(device const uint *payload_words [[buffer(0)]],
                                device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const float2 *lut [[buffer(2)]],
                                device const float *scales [[buffer(3)]],
                                device const uchar *in_signs [[buffer(4)]],
                                device const int *row_ids [[buffer(5)]],
                                device float *out [[buffer(6)]],
                                constant RowTileCfg &cfg [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint out_idx = group.y * 8u + sg;
    if (out_idx >= cfg.n_rows_gather) return;
    uint blk = group.x;
    uint col_base = blk * 128u;
    uint n_tiles_row = cfg.pc >> 4u;
    if (blk * 8u >= n_tiles_row) return;
    int rid = row_ids[out_idx];
    device float *drow = out + ulong(out_idx) * cfg.dst_stride_elems;
    if (rid < 0 || uint(rid) >= cfg.rows) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint col = col_base + lane + 32u * k;
            if (col < cfg.cols) drow[col] = 0.0f;
        }
        return;
    }
    uint row = uint(rid);
    uint tr = row >> 4u;
    uint r_in = row & 15u;
    TileRowRate trr = tile_row_rates[tr];
    uint nc = uint(trr.nc);
    uint fb = uint(trr.fine_bits);
    uint nwords = nc >> 1u;
    uint stride_words = nwords + 8u * fb;
    uint total_bits = 16u * nc;
    float rscale = scales[row];
    float fcenter = fb ? (0.5f * float((1u << fb) - 1u)) : 0.0f;
    uint c16 = lane & 15u;
    uint side = lane & 1u;
    uint j = r_in * 8u + (c16 >> 1u);
    uint end_b = ((j + 1u) * nc) >> 3u;
    uint start = (end_b >= 16u) ? (end_b - 16u) : (total_bits + end_b - 16u);
    uint wi = start >> 5u;
    uint bi = start & 31u;
    uint wi_next = (wi + 1u == nwords) ? 0u : (wi + 1u);
    float4 v = float4(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint c128 = lane + 32u * k;
        uint tc = blk * 8u + (c128 >> 4u);
        uint col = col_base + c128;
        if (tc < n_tiles_row && (cfg.rot_in != 0u || col < cfg.cols)) {
            device const uint *tile = payload_words + trr.word_offset + ulong(tc) * stride_words;
            uint w0 = tile[wi];
            uint state = (bi <= 16u)
                ? ((w0 >> (16u - bi)) & 0xFFFFu)
                : (((w0 << (bi - 16u)) | (tile[wi_next] >> (48u - bi))) & 0xFFFFu);
            uint h = state * 0x61C88647u;
            float2 lp = lut[(h >> cfg.lut_shift) & cfg.lut_mask];
            float w = (side == 0u) ? lp.x : lp.y;
            if ((h & ((side == 0u) ? 0x00008000u : 0x80000000u)) != 0u) w = -w;
            if (fb) {
                uint u = tile16_unpack_fine(tile + nwords, r_in, c16, fb);
                w += trr.fine_delta * (float(u) - fcenter);
            }
            v[k] = w * rscale;
        }
    }
    if (cfg.rot_in != 0u) {
        v = fwht128_step_f32(v, lane) * load_fwht128_signs(in_signs, col_base, lane);
    }
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint col = col_base + lane + 32u * k;
        if (col < cfg.cols) drow[col] = v[k];
    }
}
)FTQ"
#if defined(FTQ_VERIFY_I8_OVERFLOW)
R"FTQ(
// Probe exact decoded INT8 grid values against [-127, 127] when max_lut + max_fine > 127.
kernel void check_i8_actual_overflow(device const uint *payload [[buffer(0)]],
                                     device const TileRowRate *tile_row_rates [[buffer(1)]],
                                     device const ushort *lut_i8 [[buffer(2)]],
                                     device atomic_uint *out_ovf [[buffer(3)]],
                                     constant uint4 &cfg [[buffer(4)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {ovf_rows, ovf_cols, lut_shift, lut_mask}
    threadgroup ushort tg_lut[1024];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= cfg.w; i += 256u) tg_lut[i] = lut_i8[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group];
    uint nc = row.nc, fb = row.fine_bits;
    uint stride_words = (nc >> 1) + 8u * fb;
    uint half_sg = 2u * sg + (lane >> 4), r = lane & 15u, half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp = make_ring_row_plan(r, nc);
    uint valid_tiles = (cfg.y + 15u) >> 4;
    bool row_valid = (group * 16u + r) < cfg.x;
    bool local_ovf = false;
    for (uint tc = half_sg; tc < valid_tiles; tc += 16u) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        int q[16];
        decode_tile_i8_pairs(tile, r, half_base, prev_lane, nc, fb, row.fine_delta,
                             rp, tg_lut, cfg.z, cfg.w, q);
        if (row_valid) {
            uint col_base = tc * 16u;
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                if (col_base + c < cfg.y && (q[c] < -127 || q[c] > 127)) local_ovf = true;
            }
        }
    }
    if (simd_any(local_ovf) && lane == 0u) {
        atomic_fetch_or_explicit(out_ovf, 1u, memory_order_relaxed);
    }
}
)FTQ"
#endif
;

} // namespace ftq_metal_internal
