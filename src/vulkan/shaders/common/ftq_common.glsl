// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_COMMON_GLSL
#define FTQ_COMMON_GLSL

#ifndef FTQ_NO_SUBGROUP
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_KHR_shader_subgroup_shuffle_relative : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#endif

// Format flags (mirror include/ftq/ftq.h)
const uint FTQ_FLAG_ROT_IN_128  = 1u;
const uint FTQ_FLAG_ROT_OUT_128 = 2u;
const uint FTQ_FLAG_VAR_RATE    = 4u;
const uint FTQ_FLAG_CUSTOM_LUT  = 8u;
const uint FTQ_FLAG_ROW_TILE    = 16u;

const uint FTQ_LUT_INT8_1024 = 0u;
const uint FTQ_LUT_INT8_512  = 1u;
const uint FTQ_LUT_FP16_1024 = 2u;
const uint FTQ_LUT_FP16_512  = 3u;
const uint FTQ_LUT_E2M1_1024 = 4u;

const uint FTQ_SCALE_FP16 = 0u;
const uint FTQ_SCALE_FP32 = 1u;

const uint FTQ_DECODE_KEEP_ROTATED = 1u;
const uint FTQ_DECODE_PADDED       = 2u;

const uint FTQ_FIB_HASH = 0x61C88647u;

// Helper to read a 32-bit unsigned word from a byte offset (requires byte_off % 4 == 0).
#define FTQ_READ_U32(arr, byte_off) ((arr)[(byte_off) >> 2u])

// Helper to read an unsigned 16-bit halfword from a 2-byte aligned byte offset in a u32 array.
uint read_u16_u32buf(uint word_lo, uint word_hi, uint byte_off) {
    uint rem = byte_off & 3u;
    if (rem == 0u) return word_lo & 0xFFFFu;
    if (rem == 2u) return word_lo >> 16u;
    if (rem == 1u) return (word_lo >> 8u) & 0xFFFFu;
    return ((word_lo >> 24u) | ((word_hi & 0xFFu) << 8u)) & 0xFFFFu;
}

// IEEE-754 binary16 -> float32 (pure integer, preserves FP16 subnormals under GPU FTZ).
float fp16_bits_to_f32(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exp  = (h >> 10u) & 0x1Fu;
    uint mant = h & 0x03FFu;
    uint bits;
    if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else if (exp != 0u) {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    } else if (mant == 0u) {
        bits = sign;
    } else {
        int msb = findMSB(mant);
        uint shift = uint(10 - msb);
        uint norm_mant = (mant << shift) & 0x03FFu;
        uint norm_exp = 113u - shift;
        bits = sign | (norm_exp << 23u) | (norm_mant << 13u);
    }
    return uintBitsToFloat(bits);
}

// Exact ldexp(x, delta_exp) in FP32 without overflow/underflow loss on intermediate products.
float ldexp_pow2_f32(float x, int delta_exp) {
    uint u = floatBitsToUint(x);
    uint sign = u & 0x80000000u;
    int exp = int((u >> 23u) & 0xFFu);
    uint mant = u & 0x007FFFFFu;
    if (exp == 255 || (exp == 0 && mant == 0u)) return x;
    if (exp == 0) {
        int lz = 31 - findMSB(mant) - 8;
        mant = (mant << uint(lz)) & 0x007FFFFFu;
        exp = 1 - lz;
    }
    int new_exp = exp + delta_exp;
    if (new_exp >= 255) return uintBitsToFloat(sign | 0x7F800000u);
    if (new_exp > 0) return uintBitsToFloat(sign | (uint(new_exp) << 23u) | mant);
    int shift = 1 - new_exp;
    if (shift > 25) return uintBitsToFloat(sign);
    uint full_mant = 0x00800000u | mant;
    uint half_bit = 1u << (shift - 1);
    uint rem_mask = (1u << shift) - 1u;
    uint rem = full_mant & rem_mask;
    uint res = full_mant >> shift;
    if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) {
        res += 1u;
    }
    return uintBitsToFloat(sign | res);
}

int binary_exponent_f32(uint magnitude) {
    int exp = int(magnitude >> 23u);
    if (exp != 0) return exp - 127;
    int msb = findMSB(magnitude);
    return -118 - (31 - msb);
}

// Overflow-safe (dot * wa) * xa matching Metal/CUDA scale_dot.
float scale_dot_f32(float dot_v, float wa, float xa) {
    uint db = floatBitsToUint(dot_v);
    uint wb = floatBitsToUint(wa);
    uint xb = floatBitsToUint(xa);
    uint du = db & 0x7FFFFFFFu;
    uint wu = wb & 0x7FFFFFFFu;
    uint xu = xb & 0x7FFFFFFFu;
    uint lo = min(du, min(wu, xu));
    uint hi = max(du, max(wu, xu));
    if ((lo >= 0x2B800000u && hi < 0x54000000u) || hi >= 0x7F800000u) {
        return (dot_v * wa) * xa;
    }
    if (lo == 0u) return uintBitsToFloat((db ^ wb ^ xb) & 0x80000000u);
    int de = binary_exponent_f32(du);
    int we = binary_exponent_f32(wu);
    int xe = binary_exponent_f32(xu);
    float mant = ldexp_pow2_f32(dot_v, -de) * ldexp_pow2_f32(wa, -we) * ldexp_pow2_f32(xa, -xe);
    return ldexp_pow2_f32(mant, de + we + xe);
}

// Round-to-nearest-even in FP32
float rint_f32(float x) {
    return roundEven(x);
}

// Two-step FMA residual refinement for FP32 division (reduces Vulkan's 2.5-ULP OpFDiv error without float64).
float ftq_div_rn_f32(float a, float b) {
    precise float q = a / b;
    precise float r1 = fma(-q, b, a);
    precise float q1 = q + (r1 / b);
    precise float r2 = fma(-q1, b, a);
    precise float res = q1 + (r2 / b);
    return res;
}

// Dekker FMA double-single ratio round((x * 127.0) / m) matching Core double arithmetic even on 0.5 ties.
float quant_i8_exact_ratio(float x, float m) {
    precise float p_hi = x * 127.0;
    precise float p_lo = fma(x, 127.0, -p_hi);
    precise float q_hi = ftq_div_rn_f32(p_hi, m);
    precise float rem = fma(-q_hi, m, p_hi) + p_lo;
    precise float q_lo = ftq_div_rn_f32(rem, m);
    float q_int = roundEven(q_hi);
    precise float diff = q_hi - q_int;
    if (abs(diff) == 0.5) {
        if (diff > 0.0 && q_lo > 0.0) return q_int + 1.0;
        if (diff < 0.0 && q_lo < 0.0) return q_int - 1.0;
        return q_int;
    }
    precise float frac = diff + q_lo;
    if (frac > 0.5) return q_int + 1.0;
    if (frac < -0.5) return q_int - 1.0;
    if (frac == 0.5 || frac == -0.5) {
        int qi = int(q_int);
        if ((qi & 1) != 0) return q_int + (frac > 0.0 ? 1.0 : -1.0);
    }
    return q_int;
}

// Pack two signed int8 bytes (in low bits of u32) -> packed half2 uint32 (val * 2^-6).
uint custom_i8_pair_to_half2_u32(uint raw_i8_pair) {
    int a = int(bitfieldExtract(int(raw_i8_pair), 0, 8));
    int b = int(bitfieldExtract(int(raw_i8_pair), 8, 8));
    return packHalf2x16(vec2(float(a), float(b)) * 0.015625);
}

// Bit-exact IEEE-754 binary16 bits for unsigned 3-bit E2M1 code c in [0..7] -> 0.25 * [0, 0.5, 1, 1.5, 2, 3, 4, 6].
uint e2m1_nibble_to_fp16_bits(uint c) {
    return (c == 0u) ? 0u : ((c == 1u) ? 0x3000u : (0x3000u + (c << 9u)));
}

// Unpack one packed E2M1 pair byte (lo = b & 7, hi = (b >> 4) & 7) -> packed half2 uint32.
uint custom_e2m1_byte_to_half2_u32(uint raw_byte) {
    uint lo = e2m1_nibble_to_fp16_bits(raw_byte & 7u);
    uint hi = e2m1_nibble_to_fp16_bits((raw_byte >> 4u) & 7u);
    return lo | (hi << 16u);
}

// Extract pair p in [0..7] for row r in [0..15] when nc == 32 from curr=cw[r], prev=cw[(r-1)&15].
uint state32(uint curr, uint prev, uint p) {
    uint shift = 28u - 4u * p;
    if (p < 3u) {
        return ((prev << (4u + 4u * p)) | (curr >> shift)) & 0xFFFFu;
    }
    return (curr >> shift) & 0xFFFFu;
}

// RingRowPlan for 16 < nc <= 48 (avoiding shift >= 32 UB in GLSL!)
struct RingRowPlan {
    uint w0_idx;
    uint w1_idx;
    uint w2_idx;
    uint shift;
};

RingRowPlan make_ring_row_plan(uint r, uint nc) {
    RingRowPlan rp;
    uint words = nc >> 1u;
    uint ring_bits = 16u * nc;
    uint start = r * nc + ring_bits - 16u;
    if (start >= ring_bits) start -= ring_bits;
    uint w0 = start >> 5u;
    uint w1 = w0 + 1u; if (w1 >= words) w1 -= words;
    uint w2 = w1 + 1u; if (w2 >= words) w2 -= words;
    rp.w0_idx = w0;
    rp.w1_idx = w1;
    rp.w2_idx = w2;
    rp.shift = start & 31u;
    return rp;
}

uint funnel_hi32(uint w0, uint w1, uint b) {
    if (b == 0u) return w0;
    return (w0 << b) | (w1 >> (32u - b));
}

// Extract window bits [s, s + 16) counted from MSB of hi:lo (s in [0..48], avoiding shift >= 32 UB).
uint window_extract16(uint hi, uint lo, uint s) {
    if (s <= 16u) return (hi >> (16u - s)) & 0xFFFFu;
    if (s >= 32u) return (lo >> (48u - s)) & 0xFFFFu;
    return ((hi << (s - 16u)) | (lo >> (48u - s))) & 0xFFFFu;
}

#ifndef FTQ_NO_SUBGROUP
// Warp-level 128-point orthonormal FWHT (32 lanes x 4 floats per lane).
// Caller MUST guarantee subgroupSize == 32 and all 32 lanes active (uniform control flow).
vec4 fwht128_step_subgroup32(vec4 v, uint lane) {
    uvec4 au = floatBitsToUint(v) & 0x7FFFFFFFu;
    uint umax = subgroupMax(max(max(au.x, au.y), max(au.z, au.w)));
    bool extreme = (umax > 0x78000000u && umax < 0x7F800000u);
    bool tiny = (umax > 0u && umax < 0x10000000u);
    if (extreme) {
        v *= 0.00390625;
    } else if (tiny) {
        v = vec4(ldexp_pow2_f32(v.x, 64), ldexp_pow2_f32(v.y, 64),
                 ldexp_pow2_f32(v.z, 64), ldexp_pow2_f32(v.w, 64));
    }
    for (uint h = 1u; h < 32u; h <<= 1u) {
        vec4 other = subgroupShuffleXor(v, h);
        v = ((lane & h) != 0u) ? (other - v) : (v + other);
    }
    v = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = vec4(v.xy + v.zw, v.xy - v.zw);
    v *= (extreme ? (256.0 * 0.08838834764831844) : 0.08838834764831844);
    if (tiny) {
        v = vec4(ldexp_pow2_f32(v.x, -64), ldexp_pow2_f32(v.y, -64),
                 ldexp_pow2_f32(v.z, -64), ldexp_pow2_f32(v.w, -64));
    }
    return v;
}
#endif

#endif // FTQ_COMMON_GLSL
