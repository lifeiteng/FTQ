// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_passthrough.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FTQ_PT_USE_NEON 1
#else
#define FTQ_PT_USE_NEON 0
#endif

namespace ftq_internal {

namespace {

static constexpr uint32_t e4m3fn_to_f32_bits_ce(uint8_t b) {
    const uint32_t sign = uint32_t(b & 0x80u) << 24;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return 0x00000000u; /* 0x7F / 0xFF -> +0.0f in total decode tables */
    }
    if (exp == 0u) {
        if (mant == 0u) return sign; /* preserve +-0.0f */
        uint32_t e = 121u;           /* 127 - 6 */
        while ((mant & 0x08u) == 0u) {
            mant <<= 1;
            e -= 1u;
        }
        return sign | (e << 23) | ((mant & 0x07u) << 20);
    }
    return sign | ((exp + 120u) << 23) | (mant << 20);
}

static constexpr uint16_t e4m3fn_to_f16_bits_ce(uint8_t b) {
    /* Every finite E4M3FN value [2^-9, 448.0] is normal in IEEE binary16 (0 ULP error). */
    const uint32_t sign = uint32_t(b & 0x80u) << 8;
    const uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return 0x0000u; /* 0x7F / 0xFF -> +0.0h in total decode tables */
    }
    if (exp == 0u) {
        if (mant == 0u) return (uint16_t)sign;
        uint32_t e = 9u; /* 15 - 6 */
        while ((mant & 0x08u) == 0u) {
            mant <<= 1;
            e -= 1u;
        }
        return (uint16_t)(sign | (e << 10) | ((mant & 0x07u) << 7));
    }
    return (uint16_t)(sign | ((exp + 8u) << 10) | (mant << 7));
}

static inline float bits_to_f32(uint32_t bits) {
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline uint32_t f32_to_bits(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline float load_fp_scale_elem(const uint8_t *base, uint8_t scale_kind, size_t idx) {
    if (scale_kind == FTQ_SCALE_E8M0) {
        return pt_decode_e8m0(base[idx]);
    }
    if (scale_kind == FTQ_SCALE_FP8_E4M3) {
        return pt_decode_nvfp4_scale(base[idx]);
    }
    if (scale_kind == FTQ_SCALE_FP32) {
        float v;
        std::memcpy(&v, base + idx * sizeof(float), sizeof(float));
        return v;
    }
    uint16_t h;
    std::memcpy(&h, base + idx * sizeof(uint16_t), sizeof(uint16_t));
    return fp16_to_fp32(h);
}

static inline uint32_t pt_row_bytes(const ftq_format &fmt) {
    return (fmt.lut_kind == FTQ_PT_E4M3_FP8) ? fmt.cols : (fmt.cols >> 1);
}

static inline bool pt_is_nvfp4(uint8_t pt_kind) {
    return pt_kind == FTQ_PT_E2M1_NVFP4_MUL || pt_kind == FTQ_PT_E2M1_NVFP4_DIV;
}

#if FTQ_PT_USE_NEON
static const int8_t kNeonE2M1X2Lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

/* Accumulate dot(W_f32[0..31], x[0..31]) in double with pre-scaled exact Layer-2 MXFP4 weights
 * (half_sc = 0.5f * 2^(e-127) is an exact power of 2 for e in [1..249]). */
static inline double neon_dot_mxfp4_f64_32(const uint8_t *p16, float half_sc, const float *x32) {
    const int8x16_t tbl = vld1q_s8(kNeonE2M1X2Lut);
    const uint8x16_t raw = vld1q_u8(p16);
    const uint8x16_t lo_n = vandq_u8(raw, vdupq_n_u8(0x0Fu));
    const uint8x16_t hi_n = vshrq_n_u8(raw, 4);
    const int8x16_t w_lo = vqtbl1q_s8(tbl, lo_n);
    const int8x16_t w_hi = vqtbl1q_s8(tbl, hi_n);
    const float32x4_t hs_v = vdupq_n_f32(half_sc);

    const int16x8_t lo0 = vmovl_s8(vget_low_s8(w_lo));
    const int16x8_t lo1 = vmovl_s8(vget_high_s8(w_lo));
    const int16x8_t hi0 = vmovl_s8(vget_low_s8(w_hi));
    const int16x8_t hi1 = vmovl_s8(vget_high_s8(w_hi));

    auto acc8 = [&](int16x8_t wl, int16x8_t wh, const float *xp) -> double {
        const float32x4x2_t x0 = vld2q_f32(xp + 0);
        const float32x4x2_t x1 = vld2q_f32(xp + 8);
        const float32x4_t wl0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wl))), hs_v);
        const float32x4_t wh0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wh))), hs_v);
        const float32x4_t wl1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wl))), hs_v);
        const float32x4_t wh1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wh))), hs_v);
#if defined(__aarch64__)
        float64x2_t a = vmulq_f64(vcvt_f64_f32(vget_low_f32(wl0)), vcvt_f64_f32(vget_low_f32(x0.val[0])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wl0)), vcvt_f64_f32(vget_high_f32(x0.val[0])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_low_f32(wh0)),  vcvt_f64_f32(vget_low_f32(x0.val[1])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wh0)), vcvt_f64_f32(vget_high_f32(x0.val[1])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_low_f32(wl1)),  vcvt_f64_f32(vget_low_f32(x1.val[0])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wl1)), vcvt_f64_f32(vget_high_f32(x1.val[0])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_low_f32(wh1)),  vcvt_f64_f32(vget_low_f32(x1.val[1])));
        a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wh1)), vcvt_f64_f32(vget_high_f32(x1.val[1])));
        return vaddvq_f64(a);
#else
        float alignas(16) buf[4][4];
        vst1q_f32(buf[0], wl0); vst1q_f32(buf[1], wh0);
        vst1q_f32(buf[2], wl1); vst1q_f32(buf[3], wh1);
        double s = 0.0;
        for (int i = 0; i < 4; ++i) {
            s += (double)buf[0][i] * (double)xp[2 * i + 0];
            s += (double)buf[1][i] * (double)xp[2 * i + 1];
            s += (double)buf[2][i] * (double)xp[2 * i + 8];
            s += (double)buf[3][i] * (double)xp[2 * i + 9];
        }
        return s;
#endif
    };
    return acc8(lo0, hi0, x32 + 0) + acc8(lo1, hi1, x32 + 16);
}

/* Accumulate dot(W_f32[0..15], x[0..15]) in double with strict left-to-right Layer-2 NVFP4 weights. */
static inline double neon_dot_nvfp4_f64_16(const uint8_t *p8, float bs, float g, bool is_div, const float *x16) {
#if defined(__aarch64__)
    const int8x16_t tbl = vld1q_s8(kNeonE2M1X2Lut);
    const uint8x8_t raw = vld1_u8(p8);
    const uint8x16_t raw_q = vcombine_u8(raw, vdup_n_u8(0u));
    const int8x16_t w_lo = vqtbl1q_s8(tbl, vandq_u8(raw_q, vdupq_n_u8(0x0Fu)));
    const int8x16_t w_hi = vqtbl1q_s8(tbl, vshrq_n_u8(raw_q, 4));
    const float32x4_t half_v = vdupq_n_f32(0.5f);
    const float32x4_t bs_v = vdupq_n_f32(bs);
    const float32x4_t g_v = vdupq_n_f32(g);

    const int16x8_t lo0 = vmovl_s8(vget_low_s8(w_lo));
    const int16x8_t hi0 = vmovl_s8(vget_low_s8(w_hi));

    auto deq = [&](int32x4_t wi) -> float32x4_t {
        const float32x4_t e2m1 = vmulq_f32(vcvtq_f32_s32(wi), half_v);
        const float32x4_t scaled = vmulq_f32(e2m1, bs_v);
        return is_div ? vdivq_f32(scaled, g_v) : vmulq_f32(scaled, g_v);
    };

    const float32x4_t wl0 = deq(vmovl_s16(vget_low_s16(lo0)));
    const float32x4_t wh0 = deq(vmovl_s16(vget_low_s16(hi0)));
    const float32x4_t wl1 = deq(vmovl_s16(vget_high_s16(lo0)));
    const float32x4_t wh1 = deq(vmovl_s16(vget_high_s16(hi0)));

    const float32x4x2_t x0 = vld2q_f32(x16 + 0);
    const float32x4x2_t x1 = vld2q_f32(x16 + 8);
    float64x2_t a = vmulq_f64(vcvt_f64_f32(vget_low_f32(wl0)), vcvt_f64_f32(vget_low_f32(x0.val[0])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wl0)), vcvt_f64_f32(vget_high_f32(x0.val[0])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_low_f32(wh0)),  vcvt_f64_f32(vget_low_f32(x0.val[1])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wh0)), vcvt_f64_f32(vget_high_f32(x0.val[1])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_low_f32(wl1)),  vcvt_f64_f32(vget_low_f32(x1.val[0])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wl1)), vcvt_f64_f32(vget_high_f32(x1.val[0])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_low_f32(wh1)),  vcvt_f64_f32(vget_low_f32(x1.val[1])));
    a = vfmaq_f64(a, vcvt_f64_f32(vget_high_f32(wh1)), vcvt_f64_f32(vget_high_f32(x1.val[1])));
    return vaddvq_f64(a);
#else
    double s = 0.0;
    for (uint32_t c = 0u; c < 16u; ++c) {
        const uint8_t byte = p8[c >> 1];
        const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
        const float scaled = kPtE2M1F32[nib] * bs;
        const float wv = is_div ? (scaled / g) : (scaled * g);
        s += (double)wv * (double)x16[c];
    }
    return s;
#endif
}

/* Decode 32 E2M1 weights (16 bytes) via vqtbl1q_s8 into scaled F32 outputs (preserves -0.0f sign bit). */
static inline void neon_decode_mxfp4_32(const uint8_t *p16, float scale, float *dst32) {
    const int8x16_t tbl = vld1q_s8(kNeonE2M1X2Lut);
    const uint8x16_t raw = vld1q_u8(p16);
    const uint8x16_t lo_n = vandq_u8(raw, vdupq_n_u8(0x0Fu));
    const uint8x16_t hi_n = vshrq_n_u8(raw, 4);
    const int8x16_t w_lo = vqtbl1q_s8(tbl, lo_n);
    const int8x16_t w_hi = vqtbl1q_s8(tbl, hi_n);
    const uint8x16_t lo_neg = vshrq_n_u8(lo_n, 3); /* 0 or 1 */
    const uint8x16_t hi_neg = vshrq_n_u8(hi_n, 3);
    const float32x4_t half_v = vdupq_n_f32(0.5f);
    const float32x4_t sc_v = vdupq_n_f32(scale);

    const int16x8_t lo0 = vmovl_s8(vget_low_s8(w_lo));
    const int16x8_t lo1 = vmovl_s8(vget_high_s8(w_lo));
    const int16x8_t hi0 = vmovl_s8(vget_low_s8(w_hi));
    const int16x8_t hi1 = vmovl_s8(vget_high_s8(w_hi));
    const uint16x8_t ln0 = vmovl_u8(vget_low_u8(lo_neg));
    const uint16x8_t ln1 = vmovl_u8(vget_high_u8(lo_neg));
    const uint16x8_t hn0 = vmovl_u8(vget_low_u8(hi_neg));
    const uint16x8_t hn1 = vmovl_u8(vget_high_u8(hi_neg));

    auto apply_sign = [](float32x4_t v, uint32x4_t neg01) -> float32x4_t {
        const uint32x4_t sbit = vshlq_n_u32(neg01, 31);
        return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(v), sbit));
    };
    auto store8 = [&](int16x8_t wl, int16x8_t wh, uint16x8_t nl, uint16x8_t nh, float *out) {
        float32x4x2_t p0, p1;
        p0.val[0] = vmulq_f32(vmulq_f32(apply_sign(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wl))), vmovl_u16(vget_low_u16(nl))), half_v), sc_v);
        p0.val[1] = vmulq_f32(vmulq_f32(apply_sign(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wh))), vmovl_u16(vget_low_u16(nh))), half_v), sc_v);
        p1.val[0] = vmulq_f32(vmulq_f32(apply_sign(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wl))), vmovl_u16(vget_high_u16(nl))), half_v), sc_v);
        p1.val[1] = vmulq_f32(vmulq_f32(apply_sign(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wh))), vmovl_u16(vget_high_u16(nh))), half_v), sc_v);
        vst2q_f32(out + 0, p0);
        vst2q_f32(out + 8, p1);
    };
    store8(lo0, hi0, ln0, hn0, dst32 + 0);
    store8(lo1, hi1, ln1, hn1, dst32 + 16);
}
#endif

static float pt_dot_row_f32(const ftq_tensor *t, uint32_t row, const float *x) {
    const uint32_t cols = t->fmt.cols;
    const uint8_t pt_kind = t->fmt.lut_kind;
    const uint32_t row_b = pt_row_bytes(t->fmt);
    const uint8_t *w_row = t->payload + (size_t)row * row_b;
    const uint8_t *sc_base = static_cast<const uint8_t *>(t->scales);

    if (pt_kind == FTQ_PT_E2M1_MXFP4) {
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 31u) / 32u);
        const uint8_t *rs = sc_base + (size_t)row * n_sb;
        double acc = 0.0;
        for (uint32_t b = 0u; b < n_sb; ++b) {
            const uint32_t c0 = b * 32u;
            const uint32_t c1 = pt_block_end(c0, 32u, cols);
            const uint8_t e = rs[b];
            const float sc = pt_decode_e8m0(e);
#if FTQ_PT_USE_NEON
            if (e > 0u && e < 250u && (c1 - c0) == 32u) {
                acc += neon_dot_mxfp4_f64_32(w_row + (c0 >> 1), 0.5f * sc, x + c0);
                continue;
            }
#endif
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t byte = w_row[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                acc += (double)(kPtE2M1F32[nib] * sc) * (double)x[c];
            }
        }
        return (float)acc;
    }

    if (pt_is_nvfp4(pt_kind)) {
        const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
        const float g = t->fmt.fine_delta;
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 15u) / 16u);
        const uint8_t *rs = sc_base + (size_t)row * n_sb;
        double acc = 0.0;
        for (uint32_t b = 0u; b < n_sb; ++b) {
            const uint32_t c0 = b * 16u;
            const uint32_t c1 = pt_block_end(c0, 16u, cols);
            const uint8_t sb = rs[b];
#if FTQ_PT_USE_NEON && defined(__aarch64__)
            if ((c1 - c0) == 16u) {
                const float bs = pt_decode_nvfp4_scale(sb);
                acc += neon_dot_nvfp4_f64_16(w_row + (c0 >> 1), bs, g, is_div, x + c0);
                continue;
            }
#endif
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t byte = w_row[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                const float wv = pt_nvfp4_dequant_elem(nib, sb, g, is_div);
                acc += (double)wv * (double)x[c];
            }
        }
        return (float)acc;
    }

    /* FTQ_PT_E4M3_FP8: pre-scale weights to Layer-2 F32 before accumulating in double. */
    uint32_t br = 0u, bc = 0u;
    pt_effective_block_dims(t->fmt, &br, &bc);
    const uint32_t n_sb = (uint32_t)(((uint64_t)cols + bc - 1u) / bc);
    const uint32_t s_row = row / br;
    const size_t s_row_off = (size_t)s_row * n_sb;
    double acc = 0.0;
    for (uint32_t b = 0u; b < n_sb; ++b) {
        const uint32_t c0 = b * bc;
        const uint32_t c1 = pt_block_end(c0, bc, cols);
        const float sc = load_fp_scale_elem(sc_base, t->fmt.scale_kind, s_row_off + b);
        uint32_t c = c0;
        for (; (c1 - c) >= 4u; c += 4u) {
            const float w0 = kPtE4M3ToF32[w_row[c + 0u]] * sc;
            const float w1 = kPtE4M3ToF32[w_row[c + 1u]] * sc;
            const float w2 = kPtE4M3ToF32[w_row[c + 2u]] * sc;
            const float w3 = kPtE4M3ToF32[w_row[c + 3u]] * sc;
            acc += (double)w0 * (double)x[c + 0u] +
                   (double)w1 * (double)x[c + 1u] +
                   (double)w2 * (double)x[c + 2u] +
                   (double)w3 * (double)x[c + 3u];
        }
        for (; c < c1; ++c) {
            const float wv = kPtE4M3ToF32[w_row[c]] * sc;
            acc += (double)wv * (double)x[c];
        }
    }
    return (float)acc;
}

struct PtGemvCtx {
    const ftq_tensor *t;
    const float      *x;
    float            *y;
    uint32_t          row_begin;
};

static void pt_gemv_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    const auto *ctx = static_cast<const PtGemvCtx *>(vctx);
    for (uint32_t i = begin; i < end; ++i) {
        ctx->y[i] = pt_dot_row_f32(ctx->t, ctx->row_begin + i, ctx->x);
    }
}

struct PtDecodeCtx {
    const ftq_tensor *t;
    uint32_t          r0;
    uint32_t          dst_dtype;
    void             *dst;
    ptrdiff_t         stride_bytes;
    float            *dst_scales;
    ftq_status        err;
};

static void pt_decode_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *ctx = static_cast<PtDecodeCtx *>(vctx);
    uint8_t *dst_base = static_cast<uint8_t *>(ctx->dst);
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t r = ctx->r0 + i;
        uint8_t *row_ptr = dst_base + (ptrdiff_t)i * ctx->stride_bytes;
        if (ctx->dst_dtype == FTQ_DTYPE_F32) {
            pt_decode_row_f32(ctx->t, r, reinterpret_cast<float *>(row_ptr));
        } else if (ctx->dst_dtype == FTQ_DTYPE_F16) {
            pt_decode_row_f16(ctx->t, r, reinterpret_cast<uint16_t *>(row_ptr));
        } else {
            ftq_status st = pt_decode_row_i8(ctx->t, r, reinterpret_cast<int8_t *>(row_ptr),
                                             ctx->dst_scales + i);
            if (st != FTQ_OK && ctx->err == FTQ_OK) {
                ctx->err = st;
            }
        }
    }
}

struct PtGetRowsCtx {
    const ftq_tensor *t;
    const int32_t    *row_ids;
    uint32_t          dst_dtype;
    void             *dst;
    ptrdiff_t         stride_bytes;
};

static void pt_get_rows_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    const auto *ctx = static_cast<const PtGetRowsCtx *>(vctx);
    uint8_t *dst_base = static_cast<uint8_t *>(ctx->dst);
    const size_t row_bytes = (size_t)ctx->t->fmt.cols *
                             ((ctx->dst_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float));
    for (uint32_t i = begin; i < end; ++i) {
        const int32_t rid = ctx->row_ids[i];
        uint8_t *row_ptr = dst_base + (ptrdiff_t)i * ctx->stride_bytes;
        if (rid < 0 || (uint32_t)rid >= ctx->t->fmt.rows) {
            std::memset(row_ptr, 0, row_bytes);
        } else if (ctx->dst_dtype == FTQ_DTYPE_F32) {
            pt_decode_row_f32(ctx->t, (uint32_t)rid, reinterpret_cast<float *>(row_ptr));
        } else {
            pt_decode_row_f16(ctx->t, (uint32_t)rid, reinterpret_cast<uint16_t *>(row_ptr));
        }
    }
}

} // namespace

/* ---------- Exported Internal Tables ---------- */

const float kPtE2M1F32[16] = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

const uint8_t kPtE2M1MagX2[8] = {
    0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u
};

alignas(64) const uint32_t kPtE4M3ToF32Bits[256] = {
    /* Generated bit-exact IEEE-754 float32 encodings for float8_e4m3fn (0x7F/0xFF -> +0.0f). */
    e4m3fn_to_f32_bits_ce(0x00), e4m3fn_to_f32_bits_ce(0x01), e4m3fn_to_f32_bits_ce(0x02), e4m3fn_to_f32_bits_ce(0x03),
    e4m3fn_to_f32_bits_ce(0x04), e4m3fn_to_f32_bits_ce(0x05), e4m3fn_to_f32_bits_ce(0x06), e4m3fn_to_f32_bits_ce(0x07),
    e4m3fn_to_f32_bits_ce(0x08), e4m3fn_to_f32_bits_ce(0x09), e4m3fn_to_f32_bits_ce(0x0A), e4m3fn_to_f32_bits_ce(0x0B),
    e4m3fn_to_f32_bits_ce(0x0C), e4m3fn_to_f32_bits_ce(0x0D), e4m3fn_to_f32_bits_ce(0x0E), e4m3fn_to_f32_bits_ce(0x0F),
    e4m3fn_to_f32_bits_ce(0x10), e4m3fn_to_f32_bits_ce(0x11), e4m3fn_to_f32_bits_ce(0x12), e4m3fn_to_f32_bits_ce(0x13),
    e4m3fn_to_f32_bits_ce(0x14), e4m3fn_to_f32_bits_ce(0x15), e4m3fn_to_f32_bits_ce(0x16), e4m3fn_to_f32_bits_ce(0x17),
    e4m3fn_to_f32_bits_ce(0x18), e4m3fn_to_f32_bits_ce(0x19), e4m3fn_to_f32_bits_ce(0x1A), e4m3fn_to_f32_bits_ce(0x1B),
    e4m3fn_to_f32_bits_ce(0x1C), e4m3fn_to_f32_bits_ce(0x1D), e4m3fn_to_f32_bits_ce(0x1E), e4m3fn_to_f32_bits_ce(0x1F),
    e4m3fn_to_f32_bits_ce(0x20), e4m3fn_to_f32_bits_ce(0x21), e4m3fn_to_f32_bits_ce(0x22), e4m3fn_to_f32_bits_ce(0x23),
    e4m3fn_to_f32_bits_ce(0x24), e4m3fn_to_f32_bits_ce(0x25), e4m3fn_to_f32_bits_ce(0x26), e4m3fn_to_f32_bits_ce(0x27),
    e4m3fn_to_f32_bits_ce(0x28), e4m3fn_to_f32_bits_ce(0x29), e4m3fn_to_f32_bits_ce(0x2A), e4m3fn_to_f32_bits_ce(0x2B),
    e4m3fn_to_f32_bits_ce(0x2C), e4m3fn_to_f32_bits_ce(0x2D), e4m3fn_to_f32_bits_ce(0x2E), e4m3fn_to_f32_bits_ce(0x2F),
    e4m3fn_to_f32_bits_ce(0x30), e4m3fn_to_f32_bits_ce(0x31), e4m3fn_to_f32_bits_ce(0x32), e4m3fn_to_f32_bits_ce(0x33),
    e4m3fn_to_f32_bits_ce(0x34), e4m3fn_to_f32_bits_ce(0x35), e4m3fn_to_f32_bits_ce(0x36), e4m3fn_to_f32_bits_ce(0x37),
    e4m3fn_to_f32_bits_ce(0x38), e4m3fn_to_f32_bits_ce(0x39), e4m3fn_to_f32_bits_ce(0x3A), e4m3fn_to_f32_bits_ce(0x3B),
    e4m3fn_to_f32_bits_ce(0x3C), e4m3fn_to_f32_bits_ce(0x3D), e4m3fn_to_f32_bits_ce(0x3E), e4m3fn_to_f32_bits_ce(0x3F),
    e4m3fn_to_f32_bits_ce(0x40), e4m3fn_to_f32_bits_ce(0x41), e4m3fn_to_f32_bits_ce(0x42), e4m3fn_to_f32_bits_ce(0x43),
    e4m3fn_to_f32_bits_ce(0x44), e4m3fn_to_f32_bits_ce(0x45), e4m3fn_to_f32_bits_ce(0x46), e4m3fn_to_f32_bits_ce(0x47),
    e4m3fn_to_f32_bits_ce(0x48), e4m3fn_to_f32_bits_ce(0x49), e4m3fn_to_f32_bits_ce(0x4A), e4m3fn_to_f32_bits_ce(0x4B),
    e4m3fn_to_f32_bits_ce(0x4C), e4m3fn_to_f32_bits_ce(0x4D), e4m3fn_to_f32_bits_ce(0x4E), e4m3fn_to_f32_bits_ce(0x4F),
    e4m3fn_to_f32_bits_ce(0x50), e4m3fn_to_f32_bits_ce(0x51), e4m3fn_to_f32_bits_ce(0x52), e4m3fn_to_f32_bits_ce(0x53),
    e4m3fn_to_f32_bits_ce(0x54), e4m3fn_to_f32_bits_ce(0x55), e4m3fn_to_f32_bits_ce(0x56), e4m3fn_to_f32_bits_ce(0x57),
    e4m3fn_to_f32_bits_ce(0x58), e4m3fn_to_f32_bits_ce(0x59), e4m3fn_to_f32_bits_ce(0x5A), e4m3fn_to_f32_bits_ce(0x5B),
    e4m3fn_to_f32_bits_ce(0x5C), e4m3fn_to_f32_bits_ce(0x5D), e4m3fn_to_f32_bits_ce(0x5E), e4m3fn_to_f32_bits_ce(0x5F),
    e4m3fn_to_f32_bits_ce(0x60), e4m3fn_to_f32_bits_ce(0x61), e4m3fn_to_f32_bits_ce(0x62), e4m3fn_to_f32_bits_ce(0x63),
    e4m3fn_to_f32_bits_ce(0x64), e4m3fn_to_f32_bits_ce(0x65), e4m3fn_to_f32_bits_ce(0x66), e4m3fn_to_f32_bits_ce(0x67),
    e4m3fn_to_f32_bits_ce(0x68), e4m3fn_to_f32_bits_ce(0x69), e4m3fn_to_f32_bits_ce(0x6A), e4m3fn_to_f32_bits_ce(0x6B),
    e4m3fn_to_f32_bits_ce(0x6C), e4m3fn_to_f32_bits_ce(0x6D), e4m3fn_to_f32_bits_ce(0x6E), e4m3fn_to_f32_bits_ce(0x6F),
    e4m3fn_to_f32_bits_ce(0x70), e4m3fn_to_f32_bits_ce(0x71), e4m3fn_to_f32_bits_ce(0x72), e4m3fn_to_f32_bits_ce(0x73),
    e4m3fn_to_f32_bits_ce(0x74), e4m3fn_to_f32_bits_ce(0x75), e4m3fn_to_f32_bits_ce(0x76), e4m3fn_to_f32_bits_ce(0x77),
    e4m3fn_to_f32_bits_ce(0x78), e4m3fn_to_f32_bits_ce(0x79), e4m3fn_to_f32_bits_ce(0x7A), e4m3fn_to_f32_bits_ce(0x7B),
    e4m3fn_to_f32_bits_ce(0x7C), e4m3fn_to_f32_bits_ce(0x7D), e4m3fn_to_f32_bits_ce(0x7E), e4m3fn_to_f32_bits_ce(0x7F),
    e4m3fn_to_f32_bits_ce(0x80), e4m3fn_to_f32_bits_ce(0x81), e4m3fn_to_f32_bits_ce(0x82), e4m3fn_to_f32_bits_ce(0x83),
    e4m3fn_to_f32_bits_ce(0x84), e4m3fn_to_f32_bits_ce(0x85), e4m3fn_to_f32_bits_ce(0x86), e4m3fn_to_f32_bits_ce(0x87),
    e4m3fn_to_f32_bits_ce(0x88), e4m3fn_to_f32_bits_ce(0x89), e4m3fn_to_f32_bits_ce(0x8A), e4m3fn_to_f32_bits_ce(0x8B),
    e4m3fn_to_f32_bits_ce(0x8C), e4m3fn_to_f32_bits_ce(0x8D), e4m3fn_to_f32_bits_ce(0x8E), e4m3fn_to_f32_bits_ce(0x8F),
    e4m3fn_to_f32_bits_ce(0x90), e4m3fn_to_f32_bits_ce(0x91), e4m3fn_to_f32_bits_ce(0x92), e4m3fn_to_f32_bits_ce(0x93),
    e4m3fn_to_f32_bits_ce(0x94), e4m3fn_to_f32_bits_ce(0x95), e4m3fn_to_f32_bits_ce(0x96), e4m3fn_to_f32_bits_ce(0x97),
    e4m3fn_to_f32_bits_ce(0x98), e4m3fn_to_f32_bits_ce(0x99), e4m3fn_to_f32_bits_ce(0x9A), e4m3fn_to_f32_bits_ce(0x9B),
    e4m3fn_to_f32_bits_ce(0x9C), e4m3fn_to_f32_bits_ce(0x9D), e4m3fn_to_f32_bits_ce(0x9E), e4m3fn_to_f32_bits_ce(0x9F),
    e4m3fn_to_f32_bits_ce(0xA0), e4m3fn_to_f32_bits_ce(0xA1), e4m3fn_to_f32_bits_ce(0xA2), e4m3fn_to_f32_bits_ce(0xA3),
    e4m3fn_to_f32_bits_ce(0xA4), e4m3fn_to_f32_bits_ce(0xA5), e4m3fn_to_f32_bits_ce(0xA6), e4m3fn_to_f32_bits_ce(0xA7),
    e4m3fn_to_f32_bits_ce(0xA8), e4m3fn_to_f32_bits_ce(0xA9), e4m3fn_to_f32_bits_ce(0xAA), e4m3fn_to_f32_bits_ce(0xAB),
    e4m3fn_to_f32_bits_ce(0xAC), e4m3fn_to_f32_bits_ce(0xAD), e4m3fn_to_f32_bits_ce(0xAE), e4m3fn_to_f32_bits_ce(0xAF),
    e4m3fn_to_f32_bits_ce(0xB0), e4m3fn_to_f32_bits_ce(0xB1), e4m3fn_to_f32_bits_ce(0xB2), e4m3fn_to_f32_bits_ce(0xB3),
    e4m3fn_to_f32_bits_ce(0xB4), e4m3fn_to_f32_bits_ce(0xB5), e4m3fn_to_f32_bits_ce(0xB6), e4m3fn_to_f32_bits_ce(0xB7),
    e4m3fn_to_f32_bits_ce(0xB8), e4m3fn_to_f32_bits_ce(0xB9), e4m3fn_to_f32_bits_ce(0xBA), e4m3fn_to_f32_bits_ce(0xBB),
    e4m3fn_to_f32_bits_ce(0xBC), e4m3fn_to_f32_bits_ce(0xBD), e4m3fn_to_f32_bits_ce(0xBE), e4m3fn_to_f32_bits_ce(0xBF),
    e4m3fn_to_f32_bits_ce(0xC0), e4m3fn_to_f32_bits_ce(0xC1), e4m3fn_to_f32_bits_ce(0xC2), e4m3fn_to_f32_bits_ce(0xC3),
    e4m3fn_to_f32_bits_ce(0xC4), e4m3fn_to_f32_bits_ce(0xC5), e4m3fn_to_f32_bits_ce(0xC6), e4m3fn_to_f32_bits_ce(0xC7),
    e4m3fn_to_f32_bits_ce(0xC8), e4m3fn_to_f32_bits_ce(0xC9), e4m3fn_to_f32_bits_ce(0xCA), e4m3fn_to_f32_bits_ce(0xCB),
    e4m3fn_to_f32_bits_ce(0xCC), e4m3fn_to_f32_bits_ce(0xCD), e4m3fn_to_f32_bits_ce(0xCE), e4m3fn_to_f32_bits_ce(0xCF),
    e4m3fn_to_f32_bits_ce(0xD0), e4m3fn_to_f32_bits_ce(0xD1), e4m3fn_to_f32_bits_ce(0xD2), e4m3fn_to_f32_bits_ce(0xD3),
    e4m3fn_to_f32_bits_ce(0xD4), e4m3fn_to_f32_bits_ce(0xD5), e4m3fn_to_f32_bits_ce(0xD6), e4m3fn_to_f32_bits_ce(0xD7),
    e4m3fn_to_f32_bits_ce(0xD8), e4m3fn_to_f32_bits_ce(0xD9), e4m3fn_to_f32_bits_ce(0xDA), e4m3fn_to_f32_bits_ce(0xDB),
    e4m3fn_to_f32_bits_ce(0xDC), e4m3fn_to_f32_bits_ce(0xDD), e4m3fn_to_f32_bits_ce(0xDE), e4m3fn_to_f32_bits_ce(0xDF),
    e4m3fn_to_f32_bits_ce(0xE0), e4m3fn_to_f32_bits_ce(0xE1), e4m3fn_to_f32_bits_ce(0xE2), e4m3fn_to_f32_bits_ce(0xE3),
    e4m3fn_to_f32_bits_ce(0xE4), e4m3fn_to_f32_bits_ce(0xE5), e4m3fn_to_f32_bits_ce(0xE6), e4m3fn_to_f32_bits_ce(0xE7),
    e4m3fn_to_f32_bits_ce(0xE8), e4m3fn_to_f32_bits_ce(0xE9), e4m3fn_to_f32_bits_ce(0xEA), e4m3fn_to_f32_bits_ce(0xEB),
    e4m3fn_to_f32_bits_ce(0xEC), e4m3fn_to_f32_bits_ce(0xED), e4m3fn_to_f32_bits_ce(0xEE), e4m3fn_to_f32_bits_ce(0xEF),
    e4m3fn_to_f32_bits_ce(0xF0), e4m3fn_to_f32_bits_ce(0xF1), e4m3fn_to_f32_bits_ce(0xF2), e4m3fn_to_f32_bits_ce(0xF3),
    e4m3fn_to_f32_bits_ce(0xF4), e4m3fn_to_f32_bits_ce(0xF5), e4m3fn_to_f32_bits_ce(0xF6), e4m3fn_to_f32_bits_ce(0xF7),
    e4m3fn_to_f32_bits_ce(0xF8), e4m3fn_to_f32_bits_ce(0xF9), e4m3fn_to_f32_bits_ce(0xFA), e4m3fn_to_f32_bits_ce(0xFB),
    e4m3fn_to_f32_bits_ce(0xFC), e4m3fn_to_f32_bits_ce(0xFD), e4m3fn_to_f32_bits_ce(0xFE), e4m3fn_to_f32_bits_ce(0xFF)
};

alignas(64) const uint16_t kPtE4M3ToF16Bits[256] = {
    e4m3fn_to_f16_bits_ce(0x00), e4m3fn_to_f16_bits_ce(0x01), e4m3fn_to_f16_bits_ce(0x02), e4m3fn_to_f16_bits_ce(0x03),
    e4m3fn_to_f16_bits_ce(0x04), e4m3fn_to_f16_bits_ce(0x05), e4m3fn_to_f16_bits_ce(0x06), e4m3fn_to_f16_bits_ce(0x07),
    e4m3fn_to_f16_bits_ce(0x08), e4m3fn_to_f16_bits_ce(0x09), e4m3fn_to_f16_bits_ce(0x0A), e4m3fn_to_f16_bits_ce(0x0B),
    e4m3fn_to_f16_bits_ce(0x0C), e4m3fn_to_f16_bits_ce(0x0D), e4m3fn_to_f16_bits_ce(0x0E), e4m3fn_to_f16_bits_ce(0x0F),
    e4m3fn_to_f16_bits_ce(0x10), e4m3fn_to_f16_bits_ce(0x11), e4m3fn_to_f16_bits_ce(0x12), e4m3fn_to_f16_bits_ce(0x13),
    e4m3fn_to_f16_bits_ce(0x14), e4m3fn_to_f16_bits_ce(0x15), e4m3fn_to_f16_bits_ce(0x16), e4m3fn_to_f16_bits_ce(0x17),
    e4m3fn_to_f16_bits_ce(0x18), e4m3fn_to_f16_bits_ce(0x19), e4m3fn_to_f16_bits_ce(0x1A), e4m3fn_to_f16_bits_ce(0x1B),
    e4m3fn_to_f16_bits_ce(0x1C), e4m3fn_to_f16_bits_ce(0x1D), e4m3fn_to_f16_bits_ce(0x1E), e4m3fn_to_f16_bits_ce(0x1F),
    e4m3fn_to_f16_bits_ce(0x20), e4m3fn_to_f16_bits_ce(0x21), e4m3fn_to_f16_bits_ce(0x22), e4m3fn_to_f16_bits_ce(0x23),
    e4m3fn_to_f16_bits_ce(0x24), e4m3fn_to_f16_bits_ce(0x25), e4m3fn_to_f16_bits_ce(0x26), e4m3fn_to_f16_bits_ce(0x27),
    e4m3fn_to_f16_bits_ce(0x28), e4m3fn_to_f16_bits_ce(0x29), e4m3fn_to_f16_bits_ce(0x2A), e4m3fn_to_f16_bits_ce(0x2B),
    e4m3fn_to_f16_bits_ce(0x2C), e4m3fn_to_f16_bits_ce(0x2D), e4m3fn_to_f16_bits_ce(0x2E), e4m3fn_to_f16_bits_ce(0x2F),
    e4m3fn_to_f16_bits_ce(0x30), e4m3fn_to_f16_bits_ce(0x31), e4m3fn_to_f16_bits_ce(0x32), e4m3fn_to_f16_bits_ce(0x33),
    e4m3fn_to_f16_bits_ce(0x34), e4m3fn_to_f16_bits_ce(0x35), e4m3fn_to_f16_bits_ce(0x36), e4m3fn_to_f16_bits_ce(0x37),
    e4m3fn_to_f16_bits_ce(0x38), e4m3fn_to_f16_bits_ce(0x39), e4m3fn_to_f16_bits_ce(0x3A), e4m3fn_to_f16_bits_ce(0x3B),
    e4m3fn_to_f16_bits_ce(0x3C), e4m3fn_to_f16_bits_ce(0x3D), e4m3fn_to_f16_bits_ce(0x3E), e4m3fn_to_f16_bits_ce(0x3F),
    e4m3fn_to_f16_bits_ce(0x40), e4m3fn_to_f16_bits_ce(0x41), e4m3fn_to_f16_bits_ce(0x42), e4m3fn_to_f16_bits_ce(0x43),
    e4m3fn_to_f16_bits_ce(0x44), e4m3fn_to_f16_bits_ce(0x45), e4m3fn_to_f16_bits_ce(0x46), e4m3fn_to_f16_bits_ce(0x47),
    e4m3fn_to_f16_bits_ce(0x48), e4m3fn_to_f16_bits_ce(0x49), e4m3fn_to_f16_bits_ce(0x4A), e4m3fn_to_f16_bits_ce(0x4B),
    e4m3fn_to_f16_bits_ce(0x4C), e4m3fn_to_f16_bits_ce(0x4D), e4m3fn_to_f16_bits_ce(0x4E), e4m3fn_to_f16_bits_ce(0x4F),
    e4m3fn_to_f16_bits_ce(0x50), e4m3fn_to_f16_bits_ce(0x51), e4m3fn_to_f16_bits_ce(0x52), e4m3fn_to_f16_bits_ce(0x53),
    e4m3fn_to_f16_bits_ce(0x54), e4m3fn_to_f16_bits_ce(0x55), e4m3fn_to_f16_bits_ce(0x56), e4m3fn_to_f16_bits_ce(0x57),
    e4m3fn_to_f16_bits_ce(0x58), e4m3fn_to_f16_bits_ce(0x59), e4m3fn_to_f16_bits_ce(0x5A), e4m3fn_to_f16_bits_ce(0x5B),
    e4m3fn_to_f16_bits_ce(0x5C), e4m3fn_to_f16_bits_ce(0x5D), e4m3fn_to_f16_bits_ce(0x5E), e4m3fn_to_f16_bits_ce(0x5F),
    e4m3fn_to_f16_bits_ce(0x60), e4m3fn_to_f16_bits_ce(0x61), e4m3fn_to_f16_bits_ce(0x62), e4m3fn_to_f16_bits_ce(0x63),
    e4m3fn_to_f16_bits_ce(0x64), e4m3fn_to_f16_bits_ce(0x65), e4m3fn_to_f16_bits_ce(0x66), e4m3fn_to_f16_bits_ce(0x67),
    e4m3fn_to_f16_bits_ce(0x68), e4m3fn_to_f16_bits_ce(0x69), e4m3fn_to_f16_bits_ce(0x6A), e4m3fn_to_f16_bits_ce(0x6B),
    e4m3fn_to_f16_bits_ce(0x6C), e4m3fn_to_f16_bits_ce(0x6D), e4m3fn_to_f16_bits_ce(0x6E), e4m3fn_to_f16_bits_ce(0x6F),
    e4m3fn_to_f16_bits_ce(0x70), e4m3fn_to_f16_bits_ce(0x71), e4m3fn_to_f16_bits_ce(0x72), e4m3fn_to_f16_bits_ce(0x73),
    e4m3fn_to_f16_bits_ce(0x74), e4m3fn_to_f16_bits_ce(0x75), e4m3fn_to_f16_bits_ce(0x76), e4m3fn_to_f16_bits_ce(0x77),
    e4m3fn_to_f16_bits_ce(0x78), e4m3fn_to_f16_bits_ce(0x79), e4m3fn_to_f16_bits_ce(0x7A), e4m3fn_to_f16_bits_ce(0x7B),
    e4m3fn_to_f16_bits_ce(0x7C), e4m3fn_to_f16_bits_ce(0x7D), e4m3fn_to_f16_bits_ce(0x7E), e4m3fn_to_f16_bits_ce(0x7F),
    e4m3fn_to_f16_bits_ce(0x80), e4m3fn_to_f16_bits_ce(0x81), e4m3fn_to_f16_bits_ce(0x82), e4m3fn_to_f16_bits_ce(0x83),
    e4m3fn_to_f16_bits_ce(0x84), e4m3fn_to_f16_bits_ce(0x85), e4m3fn_to_f16_bits_ce(0x86), e4m3fn_to_f16_bits_ce(0x87),
    e4m3fn_to_f16_bits_ce(0x88), e4m3fn_to_f16_bits_ce(0x89), e4m3fn_to_f16_bits_ce(0x8A), e4m3fn_to_f16_bits_ce(0x8B),
    e4m3fn_to_f16_bits_ce(0x8C), e4m3fn_to_f16_bits_ce(0x8D), e4m3fn_to_f16_bits_ce(0x8E), e4m3fn_to_f16_bits_ce(0x8F),
    e4m3fn_to_f16_bits_ce(0x90), e4m3fn_to_f16_bits_ce(0x91), e4m3fn_to_f16_bits_ce(0x92), e4m3fn_to_f16_bits_ce(0x93),
    e4m3fn_to_f16_bits_ce(0x94), e4m3fn_to_f16_bits_ce(0x95), e4m3fn_to_f16_bits_ce(0x96), e4m3fn_to_f16_bits_ce(0x97),
    e4m3fn_to_f16_bits_ce(0x98), e4m3fn_to_f16_bits_ce(0x99), e4m3fn_to_f16_bits_ce(0x9A), e4m3fn_to_f16_bits_ce(0x9B),
    e4m3fn_to_f16_bits_ce(0x9C), e4m3fn_to_f16_bits_ce(0x9D), e4m3fn_to_f16_bits_ce(0x9E), e4m3fn_to_f16_bits_ce(0x9F),
    e4m3fn_to_f16_bits_ce(0xA0), e4m3fn_to_f16_bits_ce(0xA1), e4m3fn_to_f16_bits_ce(0xA2), e4m3fn_to_f16_bits_ce(0xA3),
    e4m3fn_to_f16_bits_ce(0xA4), e4m3fn_to_f16_bits_ce(0xA5), e4m3fn_to_f16_bits_ce(0xA6), e4m3fn_to_f16_bits_ce(0xA7),
    e4m3fn_to_f16_bits_ce(0xA8), e4m3fn_to_f16_bits_ce(0xA9), e4m3fn_to_f16_bits_ce(0xAA), e4m3fn_to_f16_bits_ce(0xAB),
    e4m3fn_to_f16_bits_ce(0xAC), e4m3fn_to_f16_bits_ce(0xAD), e4m3fn_to_f16_bits_ce(0xAE), e4m3fn_to_f16_bits_ce(0xAF),
    e4m3fn_to_f16_bits_ce(0xB0), e4m3fn_to_f16_bits_ce(0xB1), e4m3fn_to_f16_bits_ce(0xB2), e4m3fn_to_f16_bits_ce(0xB3),
    e4m3fn_to_f16_bits_ce(0xB4), e4m3fn_to_f16_bits_ce(0xB5), e4m3fn_to_f16_bits_ce(0xB6), e4m3fn_to_f16_bits_ce(0xB7),
    e4m3fn_to_f16_bits_ce(0xB8), e4m3fn_to_f16_bits_ce(0xB9), e4m3fn_to_f16_bits_ce(0xBA), e4m3fn_to_f16_bits_ce(0xBB),
    e4m3fn_to_f16_bits_ce(0xBC), e4m3fn_to_f16_bits_ce(0xBD), e4m3fn_to_f16_bits_ce(0xBE), e4m3fn_to_f16_bits_ce(0xBF),
    e4m3fn_to_f16_bits_ce(0xC0), e4m3fn_to_f16_bits_ce(0xC1), e4m3fn_to_f16_bits_ce(0xC2), e4m3fn_to_f16_bits_ce(0xC3),
    e4m3fn_to_f16_bits_ce(0xC4), e4m3fn_to_f16_bits_ce(0xC5), e4m3fn_to_f16_bits_ce(0xC6), e4m3fn_to_f16_bits_ce(0xC7),
    e4m3fn_to_f16_bits_ce(0xC8), e4m3fn_to_f16_bits_ce(0xC9), e4m3fn_to_f16_bits_ce(0xCA), e4m3fn_to_f16_bits_ce(0xCB),
    e4m3fn_to_f16_bits_ce(0xCC), e4m3fn_to_f16_bits_ce(0xCD), e4m3fn_to_f16_bits_ce(0xCE), e4m3fn_to_f16_bits_ce(0xCF),
    e4m3fn_to_f16_bits_ce(0xD0), e4m3fn_to_f16_bits_ce(0xD1), e4m3fn_to_f16_bits_ce(0xD2), e4m3fn_to_f16_bits_ce(0xD3),
    e4m3fn_to_f16_bits_ce(0xD4), e4m3fn_to_f16_bits_ce(0xD5), e4m3fn_to_f16_bits_ce(0xD6), e4m3fn_to_f16_bits_ce(0xD7),
    e4m3fn_to_f16_bits_ce(0xD8), e4m3fn_to_f16_bits_ce(0xD9), e4m3fn_to_f16_bits_ce(0xDA), e4m3fn_to_f16_bits_ce(0xDB),
    e4m3fn_to_f16_bits_ce(0xDC), e4m3fn_to_f16_bits_ce(0xDD), e4m3fn_to_f16_bits_ce(0xDE), e4m3fn_to_f16_bits_ce(0xDF),
    e4m3fn_to_f16_bits_ce(0xE0), e4m3fn_to_f16_bits_ce(0xE1), e4m3fn_to_f16_bits_ce(0xE2), e4m3fn_to_f16_bits_ce(0xE3),
    e4m3fn_to_f16_bits_ce(0xE4), e4m3fn_to_f16_bits_ce(0xE5), e4m3fn_to_f16_bits_ce(0xE6), e4m3fn_to_f16_bits_ce(0xE7),
    e4m3fn_to_f16_bits_ce(0xE8), e4m3fn_to_f16_bits_ce(0xE9), e4m3fn_to_f16_bits_ce(0xEA), e4m3fn_to_f16_bits_ce(0xEB),
    e4m3fn_to_f16_bits_ce(0xEC), e4m3fn_to_f16_bits_ce(0xED), e4m3fn_to_f16_bits_ce(0xEE), e4m3fn_to_f16_bits_ce(0xEF),
    e4m3fn_to_f16_bits_ce(0xF0), e4m3fn_to_f16_bits_ce(0xF1), e4m3fn_to_f16_bits_ce(0xF2), e4m3fn_to_f16_bits_ce(0xF3),
    e4m3fn_to_f16_bits_ce(0xF4), e4m3fn_to_f16_bits_ce(0xF5), e4m3fn_to_f16_bits_ce(0xF6), e4m3fn_to_f16_bits_ce(0xF7),
    e4m3fn_to_f16_bits_ce(0xF8), e4m3fn_to_f16_bits_ce(0xF9), e4m3fn_to_f16_bits_ce(0xFA), e4m3fn_to_f16_bits_ce(0xFB),
    e4m3fn_to_f16_bits_ce(0xFC), e4m3fn_to_f16_bits_ce(0xFD), e4m3fn_to_f16_bits_ce(0xFE), e4m3fn_to_f16_bits_ce(0xFF)
};

alignas(64) const float kPtE4M3ToF32[256] = {
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x00)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x01)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x02)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x03)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x04)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x05)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x06)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x07)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x08)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x09)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x0A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x0B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x0C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x0D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x0E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x0F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x10)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x11)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x12)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x13)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x14)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x15)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x16)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x17)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x18)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x19)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x1A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x1B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x1C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x1D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x1E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x1F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x20)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x21)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x22)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x23)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x24)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x25)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x26)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x27)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x28)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x29)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x2A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x2B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x2C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x2D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x2E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x2F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x30)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x31)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x32)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x33)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x34)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x35)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x36)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x37)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x38)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x39)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x3A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x3B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x3C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x3D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x3E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x3F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x40)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x41)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x42)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x43)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x44)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x45)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x46)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x47)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x48)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x49)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x4A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x4B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x4C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x4D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x4E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x4F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x50)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x51)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x52)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x53)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x54)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x55)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x56)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x57)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x58)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x59)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x5A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x5B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x5C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x5D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x5E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x5F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x60)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x61)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x62)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x63)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x64)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x65)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x66)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x67)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x68)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x69)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x6A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x6B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x6C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x6D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x6E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x6F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x70)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x71)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x72)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x73)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x74)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x75)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x76)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x77)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x78)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x79)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x7A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x7B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x7C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x7D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x7E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x7F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x80)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x81)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x82)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x83)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x84)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x85)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x86)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x87)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x88)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x89)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x8A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x8B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x8C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x8D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x8E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x8F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x90)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x91)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x92)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x93)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x94)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x95)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x96)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x97)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x98)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x99)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x9A)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x9B)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x9C)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x9D)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0x9E)), bits_to_f32(e4m3fn_to_f32_bits_ce(0x9F)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xA0)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xA1)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xA2)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xA3)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xA4)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xA5)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xA6)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xA7)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xA8)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xA9)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xAA)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xAB)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xAC)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xAD)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xAE)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xAF)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xB0)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xB1)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xB2)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xB3)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xB4)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xB5)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xB6)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xB7)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xB8)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xB9)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xBA)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xBB)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xBC)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xBD)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xBE)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xBF)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xC0)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xC1)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xC2)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xC3)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xC4)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xC5)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xC6)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xC7)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xC8)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xC9)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xCA)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xCB)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xCC)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xCD)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xCE)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xCF)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xD0)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xD1)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xD2)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xD3)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xD4)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xD5)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xD6)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xD7)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xD8)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xD9)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xDA)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xDB)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xDC)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xDD)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xDE)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xDF)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xE0)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xE1)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xE2)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xE3)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xE4)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xE5)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xE6)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xE7)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xE8)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xE9)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xEA)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xEB)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xEC)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xED)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xEE)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xEF)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xF0)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xF1)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xF2)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xF3)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xF4)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xF5)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xF6)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xF7)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xF8)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xF9)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xFA)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xFB)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xFC)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xFD)),
    bits_to_f32(e4m3fn_to_f32_bits_ce(0xFE)), bits_to_f32(e4m3fn_to_f32_bits_ce(0xFF))
};

/* ---------- Tiered Validation & Safety Predicates ---------- */

ftq_status pt_validate_scales(const ftq_format &fmt, const void *scales, uint64_t scales_bytes) {
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_VALIDATE, 1);
#endif
    if (!scales) return FTQ_ERROR_INVALID_ARG;
    const uint32_t s_rows = pt_scale_rows(fmt);
    const uint32_t s_cols = pt_scale_cols(fmt);
    uint64_t n_elems = 0u;
    if (!safe_mul_u64((uint64_t)s_rows, (uint64_t)s_cols, &n_elems)) return FTQ_ERROR_BAD_SHAPE;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_SCALES, n_elems);
#endif
    const uint8_t *base = static_cast<const uint8_t *>(scales);
    const uint8_t sk = fmt.scale_kind;

    if (sk == FTQ_SCALE_E8M0) {
        if (scales_bytes < n_elems) return FTQ_ERROR_CORRUPT;
        for (uint64_t i = 0u; i < n_elems; ++i) {
            if (base[i] == 0xFFu) return FTQ_ERROR_CORRUPT;
        }
        return FTQ_OK;
    }
    if (sk == FTQ_SCALE_FP8_E4M3) {
        if (scales_bytes < n_elems) return FTQ_ERROR_CORRUPT;
        for (uint64_t i = 0u; i < n_elems; ++i) {
            if (base[i] >= 0x7Fu) return FTQ_ERROR_CORRUPT;
        }
        return FTQ_OK;
    }
    if (sk == FTQ_SCALE_FP16) {
        uint64_t need = 0u;
        if (!safe_mul_u64(n_elems, sizeof(uint16_t), &need) || scales_bytes < need) {
            return FTQ_ERROR_CORRUPT;
        }
        for (uint64_t i = 0u; i < n_elems; ++i) {
            uint16_t h;
            std::memcpy(&h, base + (size_t)i * sizeof(uint16_t), sizeof(uint16_t));
            const float v = fp16_to_fp32(h);
            if (!std::isfinite(v) || v < 0.0f) return FTQ_ERROR_CORRUPT;
        }
        return FTQ_OK;
    }
    if (sk == FTQ_SCALE_FP32) {
        uint64_t need = 0u;
        if (!safe_mul_u64(n_elems, sizeof(float), &need) || scales_bytes < need) {
            return FTQ_ERROR_CORRUPT;
        }
        for (uint64_t i = 0u; i < n_elems; ++i) {
            float v;
            std::memcpy(&v, base + (size_t)i * sizeof(float), sizeof(float));
            if (!std::isfinite(v) || v < 0.0f) return FTQ_ERROR_CORRUPT;
        }
        return FTQ_OK;
    }
    return FTQ_ERROR_INVALID_ARG;
}

ftq_status pt_validate_fp8_payload_nan(const ftq_format &fmt, const uint8_t *payload, uint64_t payload_bytes) {
    if (!payload) return FTQ_ERROR_INVALID_ARG;
    if (fmt.lut_kind != FTQ_PT_E4M3_FP8) return FTQ_OK;
    uint64_t n_bytes = 0u;
    if (!safe_mul_u64((uint64_t)fmt.rows, (uint64_t)fmt.cols, &n_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (payload_bytes < n_bytes) return FTQ_ERROR_CORRUPT;
    const uint8_t *p = payload;
    uint64_t i = 0u;
#if FTQ_PT_USE_NEON
    const uint8x16_t mask7f = vdupq_n_u8(0x7Fu);
    for (; i + 16u <= n_bytes; i += 16u) {
        const uint8x16_t v = vandq_u8(vld1q_u8(p + i), mask7f);
        const uint8x16_t eq = vceqq_u8(v, mask7f);
        if (vmaxvq_u8(eq) != 0u) return FTQ_ERROR_CORRUPT;
    }
#endif
    for (; i < n_bytes; ++i) {
        if ((p[i] & 0x7Fu) == 0x7Fu) return FTQ_ERROR_CORRUPT;
    }
    return FTQ_OK;
}

bool pt_fp16_safe(const ftq_tensor *t) {
    if (!t) return false;
    const uint8_t pt_kind = t->fmt.lut_kind;
    if (!pt_is_nvfp4(pt_kind)) return true; /* MXFP4 and validated FP8 */
    const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
    const double g = (double)t->fmt.fine_delta;
    if (!std::isfinite(g) || g <= 0.0) return false;
    const uint32_t s_rows = pt_scale_rows(t->fmt);
    const uint32_t s_cols = pt_scale_cols(t->fmt);
    const uint64_t n_elems = (uint64_t)s_rows * (uint64_t)s_cols;
    const uint8_t *base = static_cast<const uint8_t *>(t->scales);
    for (uint64_t i = 0u; i < n_elems; ++i) {
        const uint8_t sb = base[i];
        if (sb >= 0x7Fu) return false;
        const float bs = pt_decode_nvfp4_scale(sb);
        const float fs = is_div ? (float)((double)bs / g) : (float)((double)bs * g);
        if (!std::isfinite(fs)) return false;
        if (bs != 0.0f && !(fs > 0.0f)) return false;
    }
    return true;
}

bool pt_mxfp4_row_exact_i8(const uint8_t *row_payload, uint32_t cols,
                           const uint8_t *row_scales, uint32_t n_sblocks,
                           int *out_emax, bool *out_all_zero) {
    int e_max = -1;
    bool all_zero = true;
    for (uint32_t b = 0u; b < n_sblocks; ++b) {
        const uint32_t c0 = b * 32u;
        const uint32_t c1 = pt_block_end(c0, 32u, cols);
        bool blk_zero = true;
        for (uint32_t c = c0; c < c1; ++c) {
            const uint8_t byte = row_payload[c >> 1];
            const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            if ((nib & 7u) != 0u) {
                blk_zero = false;
                break;
            }
        }
        if (blk_zero) continue;
        all_zero = false;
        const uint8_t eb = row_scales[b];
        if (eb == 0xFFu) return false;
        if ((int)eb > e_max) e_max = (int)eb;
    }
    if (out_all_zero) *out_all_zero = all_zero;
    if (out_emax) *out_emax = all_zero ? 0 : e_max;
    if (all_zero) return true;
    if (e_max > 254) return false;

    for (uint32_t b = 0u; b < n_sblocks; ++b) {
        const uint32_t c0 = b * 32u;
        const uint32_t c1 = pt_block_end(c0, 32u, cols);
        bool blk_zero = true;
        for (uint32_t c = c0; c < c1; ++c) {
            const uint8_t byte = row_payload[c >> 1];
            const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            if ((nib & 7u) != 0u) {
                blk_zero = false;
                break;
            }
        }
        if (blk_zero) continue;
        const uint32_t d = (uint32_t)(e_max - (int)row_scales[b]);
        if (d > 6u) return false;
        const uint32_t mask = (1u << d) - 1u;
        const float sc = pt_decode_e8m0(row_scales[b]);
        for (uint32_t c = c0; c < c1; ++c) {
            const uint8_t byte = row_payload[c >> 1];
            const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            if ((nib & 7u) != 0u && !std::isfinite(kPtE2M1F32[nib] * sc)) {
                return false;
            }
            const uint32_t mag_s = (uint32_t)kPtE2M1MagX2[nib & 7u] << 3u;
            if ((mag_s & mask) != 0u) return false;
        }
    }
    return true;
}

bool pt_decode_i8_safe_range(const ftq_tensor *t, uint32_t row_begin, uint32_t row_end) {
    if (!t || row_begin >= row_end || row_end > t->fmt.rows) return false;
    const uint32_t cols = t->fmt.cols;
    const uint8_t pt_kind = t->fmt.lut_kind;
    if (pt_kind == FTQ_PT_E2M1_MXFP4) {
        const uint32_t row_b = cols >> 1;
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 31u) / 32u);
        const uint8_t *sc_base = static_cast<const uint8_t *>(t->scales);
        for (uint32_t r = row_begin; r < row_end; ++r) {
            const uint8_t *rp = t->payload + (size_t)r * row_b;
            const uint8_t *rs = sc_base + (size_t)r * n_sb;
            if (pt_mxfp4_row_exact_i8(rp, cols, rs, n_sb, nullptr, nullptr)) {
                continue;
            }
            for (uint32_t b = 0u; b < n_sb; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = pt_block_end(c0, 32u, cols);
                const float sc = pt_decode_e8m0(rs[b]);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t byte = rp[c >> 1];
                    const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                    if (!std::isfinite(kPtE2M1F32[nib] * sc)) return false;
                }
            }
        }
        return true;
    }
    if (pt_is_nvfp4(pt_kind)) {
        const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
        const float g = t->fmt.fine_delta;
        const uint32_t row_b = cols >> 1;
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 15u) / 16u);
        const uint8_t *sc_base = static_cast<const uint8_t *>(t->scales);
        for (uint32_t r = row_begin; r < row_end; ++r) {
            const uint8_t *rp = t->payload + (size_t)r * row_b;
            const uint8_t *rs = sc_base + (size_t)r * n_sb;
            for (uint32_t b = 0u; b < n_sb; ++b) {
                const uint32_t c0 = b * 16u;
                const uint32_t c1 = pt_block_end(c0, 16u, cols);
                const uint8_t sb = rs[b];
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t byte = rp[c >> 1];
                    const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                    if (!std::isfinite(pt_nvfp4_dequant_elem(nib, sb, g, is_div))) return false;
                }
            }
        }
        return true;
    }
    /* FTQ_PT_E4M3_FP8 */
    uint32_t br = 0u, bc = 0u;
    pt_effective_block_dims(t->fmt, &br, &bc);
    const uint32_t n_sb = (uint32_t)(((uint64_t)cols + bc - 1u) / bc);
    const uint8_t *sc_base = static_cast<const uint8_t *>(t->scales);
    for (uint32_t r = row_begin; r < row_end; ++r) {
        const uint8_t *rp = t->payload + (size_t)r * cols;
        const size_t s_row_off = (size_t)(r / br) * n_sb;
        for (uint32_t b = 0u; b < n_sb; ++b) {
            const uint32_t c0 = b * bc;
            const uint32_t c1 = pt_block_end(c0, bc, cols);
            const float sc = load_fp_scale_elem(sc_base, t->fmt.scale_kind, s_row_off + b);
            for (uint32_t c = c0; c < c1; ++c) {
                if (!std::isfinite(kPtE4M3ToF32[rp[c]] * sc)) return false;
            }
        }
    }
    return true;
}

bool pt_decode_i8_safe(const ftq_tensor *t) {
    return t ? pt_decode_i8_safe_range(t, 0u, t->fmt.rows) : false;
}

ftq_status pt_validate_decode_op(const ftq_tensor *t, const ftq_decode_op *op,
                                 uint32_t *out_r0, uint32_t *out_r1) {
    if (!t || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_decode_op), 4096u);
    if (st != FTQ_OK) return st;
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16 && op->dst_dtype != FTQ_DTYPE_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->domain > FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;
    /* Reject unknown flags as well as KEEP_ROTATED and PADDED for pass-through tensors. */
    if (op->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_dtype == FTQ_DTYPE_I8 && op->domain != FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;

    const uint32_t r0 = op->tile_row_begin;
    const uint32_t r1 = (op->tile_row_end == 0u) ? t->fmt.rows : op->tile_row_end;
    if (r0 >= r1 || r1 > t->fmt.rows) return FTQ_ERROR_INVALID_ARG;
    if (op->dst_dtype == FTQ_DTYPE_I8 && !pt_decode_i8_safe_range(t, r0, r1)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (out_r0) *out_r0 = r0;
    if (out_r1) *out_r1 = r1;
    return FTQ_OK;
}

ftq_status pt_sym_i8_row_scale_and_quant(const float *w_row, uint32_t cols,
                                         int8_t *dst_q8, float *out_scale) {
    if (!out_scale || (cols > 0u && (!w_row || !dst_q8))) return FTQ_ERROR_INVALID_ARG;
    double amax = 0.0;
    for (uint32_t c = 0u; c < cols; ++c) {
        const float w = w_row[c];
        if (!std::isfinite(w)) return FTQ_ERROR_UNSUPPORTED;
        const double a = std::fabs((double)w);
        if (a > amax) amax = a;
    }
    if (amax == 0.0) {
        *out_scale = 0.0f;
        if (cols > 0u) std::memset(dst_q8, 0, cols);
        return FTQ_OK;
    }
    const float sc_f32 = (float)(amax / 127.0);
    if (sc_f32 == 0.0f) {
        /* Tiny-amax underflow guard: scale = 2^-149 (0x00000001u), exact signed significand. */
        const uint32_t tiny_bits = 0x00000001u;
        std::memcpy(out_scale, &tiny_bits, sizeof(float));
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t bits = f32_to_bits(w_row[c]);
            int32_t mag = (int32_t)(bits & 0x7FFFFFFFu);
            if (mag > 127) mag = 127;
            dst_q8[c] = (bits & 0x80000000u) ? (int8_t)(-mag) : (int8_t)mag;
        }
        return FTQ_OK;
    }
    *out_scale = sc_f32;
    const double inv_sc = 127.0 / amax;
    for (uint32_t c = 0u; c < cols; ++c) {
        long q = std::lrint((double)w_row[c] * inv_sc);
        if (q < -127L) q = -127L;
        else if (q > 127L) q = 127L;
        dst_q8[c] = (int8_t)q;
    }
    return FTQ_OK;
}

ftq_status pt_resolve_prec(uint32_t prec_flags, bool is_cpu,
                           bool fp16_safe, bool exact_i8,
                           PtExecPath *out_path) {
    const uint32_t known = FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 |
                           FTQ_PREC_STRICT_I8 | FTQ_EXEC_MODE_MASK;
    if ((prec_flags & ~known) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t emode = FTQ_EXEC_MODE(prec_flags);
    if (emode == FTQ_EXEC_MODE_MASK) return FTQ_ERROR_UNSUPPORTED;
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        if ((prec_flags & FTQ_PREC_ALLOW_W8A8) == 0u) return FTQ_ERROR_INVALID_ARG;
        if (emode == FTQ_EXEC_DECODE) return FTQ_ERROR_INVALID_ARG;
        if (!is_cpu && exact_i8) {
            if (out_path) *out_path = PtExecPath::ExactI8;
            return FTQ_OK;
        }
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (emode == FTQ_EXEC_DECODE) {
        if (out_path) *out_path = PtExecPath::F32;
        return FTQ_OK;
    }
    if ((prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u) {
        if (!is_cpu && exact_i8) {
            if (out_path) *out_path = PtExecPath::ExactI8;
            return FTQ_OK;
        }
        if ((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u && fp16_safe) {
            if (out_path) *out_path = PtExecPath::Fp16;
            return FTQ_OK;
        }
        if (out_path) *out_path = PtExecPath::F32;
        return FTQ_OK;
    }
    if ((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u && fp16_safe) {
        if (out_path) *out_path = PtExecPath::Fp16;
        return FTQ_OK;
    }
    if (out_path) *out_path = PtExecPath::F32;
    return FTQ_OK;
}

uint32_t pt_compute_weight_caps(const ftq_tensor *t) {
    uint32_t caps = FTQ_WEIGHT_CAP_PASSTHROUGH;
    if (pt_fp16_safe(t)) caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
    return caps;
}

/* ---------- Row Decode Kernels ---------- */

void pt_decode_row_f32(const ftq_tensor *t, uint32_t row, float *dst) {
    const uint32_t cols = t->fmt.cols;
    const uint8_t pt_kind = t->fmt.lut_kind;
    const uint32_t row_b = pt_row_bytes(t->fmt);
    const uint8_t *rp = t->payload + (size_t)row * row_b;
    const uint8_t *sc_base = static_cast<const uint8_t *>(t->scales);

    if (pt_kind == FTQ_PT_E2M1_MXFP4) {
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 31u) / 32u);
        const uint8_t *rs = sc_base + (size_t)row * n_sb;
        for (uint32_t b = 0u; b < n_sb; ++b) {
            const uint32_t c0 = b * 32u;
            const uint32_t c1 = pt_block_end(c0, 32u, cols);
            const float sc = pt_decode_e8m0(rs[b]);
#if FTQ_PT_USE_NEON
            if ((c1 - c0) == 32u) {
                neon_decode_mxfp4_32(rp + (c0 >> 1), sc, dst + c0);
                continue;
            }
#endif
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t byte = rp[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                dst[c] = kPtE2M1F32[nib] * sc;
            }
        }
        return;
    }

    if (pt_is_nvfp4(pt_kind)) {
        const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
        const float g = t->fmt.fine_delta;
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 15u) / 16u);
        const uint8_t *rs = sc_base + (size_t)row * n_sb;
        for (uint32_t b = 0u; b < n_sb; ++b) {
            const uint32_t c0 = b * 16u;
            const uint32_t c1 = pt_block_end(c0, 16u, cols);
            const uint8_t sb = rs[b];
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t byte = rp[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                /* Strict left-to-right IEEE F32 per Layer-2 spec. */
                dst[c] = pt_nvfp4_dequant_elem(nib, sb, g, is_div);
            }
        }
        return;
    }

    /* FTQ_PT_E4M3_FP8 */
    uint32_t br = 0u, bc = 0u;
    pt_effective_block_dims(t->fmt, &br, &bc);
    const uint32_t n_sb = (uint32_t)(((uint64_t)cols + bc - 1u) / bc);
    const size_t s_row_off = (size_t)(row / br) * n_sb;
    for (uint32_t b = 0u; b < n_sb; ++b) {
        const uint32_t c0 = b * bc;
        const uint32_t c1 = pt_block_end(c0, bc, cols);
        const float sc = load_fp_scale_elem(sc_base, t->fmt.scale_kind, s_row_off + b);
        for (uint32_t c = c0; c < c1; ++c) {
            dst[c] = kPtE4M3ToF32[rp[c]] * sc;
        }
    }
}

void pt_decode_row_f16(const ftq_tensor *t, uint32_t row, uint16_t *dst) {
    const uint32_t cols = t->fmt.cols;
    float stack_buf[512];
    float *tmp = (cols <= 512u) ? stack_buf : static_cast<float *>(std::malloc((size_t)cols * sizeof(float)));
    if (!tmp) {
        /* Zero-alloc fallback on extreme OOM */
        const uint8_t pt_kind = t->fmt.lut_kind;
        const uint32_t row_b = pt_row_bytes(t->fmt);
        const uint8_t *rp = t->payload + (size_t)row * row_b;
        const uint8_t *sc_base = static_cast<const uint8_t *>(t->scales);
        if (pt_kind == FTQ_PT_E2M1_MXFP4) {
            const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 31u) / 32u);
            const uint8_t *rs = sc_base + (size_t)row * n_sb;
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint8_t byte = rp[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                dst[c] = fp32_to_fp16(kPtE2M1F32[nib] * pt_decode_e8m0(rs[c >> 5]));
            }
        } else if (pt_is_nvfp4(pt_kind)) {
            const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
            const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 15u) / 16u);
            const uint8_t *rs = sc_base + (size_t)row * n_sb;
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint8_t byte = rp[c >> 1];
                const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                dst[c] = fp32_to_fp16(pt_nvfp4_dequant_elem(nib, rs[c >> 4], t->fmt.fine_delta, is_div));
            }
        } else {
            uint32_t br = 0u, bc = 0u;
            pt_effective_block_dims(t->fmt, &br, &bc);
            const uint32_t n_sb = (uint32_t)(((uint64_t)cols + bc - 1u) / bc);
            const size_t s_row_off = (size_t)(row / br) * n_sb;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float sc = load_fp_scale_elem(sc_base, t->fmt.scale_kind, s_row_off + (c / bc));
                dst[c] = fp32_to_fp16(kPtE4M3ToF32[rp[c]] * sc);
            }
        }
        return;
    }
    pt_decode_row_f32(t, row, tmp);
    for (uint32_t c = 0u; c < cols; ++c) {
        dst[c] = fp32_to_fp16(tmp[c]);
    }
    if (tmp != stack_buf) std::free(tmp);
}

ftq_status pt_decode_row_i8(const ftq_tensor *t, uint32_t row,
                            int8_t *dst_q8, float *out_scale) {
    const uint32_t cols = t->fmt.cols;
    if (t->fmt.lut_kind == FTQ_PT_E2M1_MXFP4) {
        const uint32_t row_b = cols >> 1;
        const uint32_t n_sb = (uint32_t)(((uint64_t)cols + 31u) / 32u);
        const uint8_t *rp = t->payload + (size_t)row * row_b;
        const uint8_t *rs = static_cast<const uint8_t *>(t->scales) + (size_t)row * n_sb;
        int e_max = 0;
        bool all_zero = false;
        if (pt_mxfp4_row_exact_i8(rp, cols, rs, n_sb, &e_max, &all_zero)) {
            if (all_zero) {
                *out_scale = 0.0f;
                if (cols > 0u) std::memset(dst_q8, 0, cols);
                return FTQ_OK;
            }
            if (e_max == 0) {
                /* 2^(0 - 131) = 2^-131 exact IEEE F32 subnormal bits */
                const uint32_t sub_bits = 0x00040000u;
                std::memcpy(out_scale, &sub_bits, sizeof(float));
            } else {
                *out_scale = (float)std::ldexp(1.0, e_max - 131);
            }
            for (uint32_t b = 0u; b < n_sb; ++b) {
                const uint32_t c0 = b * 32u;
                const uint32_t c1 = pt_block_end(c0, 32u, cols);
                bool blk_zero = true;
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t byte = rp[c >> 1];
                    const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                    if ((nib & 7u) != 0u) {
                        blk_zero = false;
                        break;
                    }
                }
                if (blk_zero) {
                    std::memset(dst_q8 + c0, 0, (size_t)(c1 - c0));
                    continue;
                }
                const uint32_t d = (uint32_t)(e_max - (int)rs[b]);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t byte = rp[c >> 1];
                    const uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
                    const uint32_t mag = ((uint32_t)kPtE2M1MagX2[nib & 7u] << 3u) >> d;
                    dst_q8[c] = (nib & 8u) ? (int8_t)(-(int32_t)mag) : (int8_t)mag;
                }
            }
            return FTQ_OK;
        }
    }

    float stack_buf[512];
    float *tmp = (cols <= 512u) ? stack_buf : static_cast<float *>(std::malloc((size_t)cols * sizeof(float)));
    if (!tmp) return FTQ_ERROR_OUT_OF_MEMORY;
    pt_decode_row_f32(t, row, tmp);
    ftq_status st = pt_sym_i8_row_scale_and_quant(tmp, cols, dst_q8, out_scale);
    if (tmp != stack_buf) std::free(tmp);
    return st;
}

/* ---------- High-Level CPU Entrypoints ---------- */

ftq_status pt_gemv_f32_range(const ftq_tensor *t, const float *x, float *y_out,
                             uint32_t row_begin, uint32_t row_end,
                             const ftq_exec *exec) {
    if (!t || !x || !y_out) return FTQ_ERROR_INVALID_ARG;
    if (row_begin >= row_end || row_end > t->fmt.rows) return FTQ_ERROR_BAD_SHAPE;
    PtGemvCtx ctx{ t, x, y_out, row_begin };
    run_parallel_for(exec, pt_gemv_task, &ctx, row_end - row_begin);
    return FTQ_OK;
}

ftq_status pt_decode_cpu(const ftq_tensor *t, const ftq_decode_op *op,
                         const ftq_exec *exec, bool validate_tensor) {
    if (!t || !op) return FTQ_ERROR_INVALID_ARG;
    if (validate_tensor) {
        ftq_status vst = ftq_tensor_validate(t);
        if (vst != FTQ_OK) return vst;
    }
    uint32_t r0 = 0u, r1 = 0u;
    ftq_status st = pt_validate_decode_op(t, op, &r0, &r1);
    if (st != FTQ_OK) return st;
    const uint32_t out_rows = r1 - r0;
    const uint32_t out_cols = t->fmt.cols;
    const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F32) ? 4u : ((op->dst_dtype == FTQ_DTYPE_F16) ? 2u : 1u);
    uint64_t min_row_b = 0u;
    if (!safe_mul_u64((uint64_t)out_cols, (uint64_t)elem_sz, &min_row_b)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t eff_stride = op->dst_row_stride_bytes ? op->dst_row_stride_bytes : min_row_b;
    st = validate_row_stride_bytes((ptrdiff_t)eff_stride, elem_sz, out_cols, out_rows);
    if (st != FTQ_OK) return st;

    uint64_t dst_tail = 0u, dst_need = 0u;
    if (!safe_mul_u64((uint64_t)(out_rows - 1u), eff_stride, &dst_tail) ||
        !safe_add_u64(dst_tail, min_row_b, &dst_need)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    void *dst_ptr = nullptr;
    st = resolve_cpu_buf_aligned(op->dst, dst_need, elem_sz, &dst_ptr);
    if (st != FTQ_OK || !dst_ptr) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;

    float *scales_ptr = nullptr;
    if (op->dst_dtype == FTQ_DTYPE_I8) {
        uint64_t sc_need = 0u;
        if (!safe_mul_u64((uint64_t)out_rows, sizeof(float), &sc_need)) return FTQ_ERROR_BAD_SHAPE;
        void *sp = nullptr;
        st = resolve_cpu_buf_aligned(op->dst_scales, sc_need, sizeof(float), &sp);
        if (st != FTQ_OK || !sp) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
        scales_ptr = static_cast<float *>(sp);
    }

    if (ranges_overlap(t->payload, t->payload_bytes, dst_ptr, dst_need) ||
        ranges_overlap(t->scales, t->scales_bytes, dst_ptr, dst_need)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (scales_ptr) {
        const uint64_t sc_need = (uint64_t)out_rows * sizeof(float);
        if (ranges_overlap(t->payload, t->payload_bytes, scales_ptr, sc_need) ||
            ranges_overlap(t->scales, t->scales_bytes, scales_ptr, sc_need) ||
            ranges_overlap(dst_ptr, dst_need, scales_ptr, sc_need)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }

    PtDecodeCtx ctx{};
    ctx.t = t;
    ctx.r0 = r0;
    ctx.dst_dtype = op->dst_dtype;
    ctx.dst = dst_ptr;
    ctx.stride_bytes = (ptrdiff_t)eff_stride;
    ctx.dst_scales = scales_ptr;
    ctx.err = FTQ_OK;

    /* For I8 decode, check synchronously before/during execution so errors are deterministic. */
    if (op->dst_dtype == FTQ_DTYPE_I8) {
        for (uint32_t i = 0u; i < out_rows; ++i) {
            uint8_t *row_ptr = static_cast<uint8_t *>(dst_ptr) + (ptrdiff_t)i * (ptrdiff_t)eff_stride;
            st = pt_decode_row_i8(t, r0 + i, reinterpret_cast<int8_t *>(row_ptr), scales_ptr + i);
            if (st != FTQ_OK) return st;
        }
        return FTQ_OK;
    }

    run_parallel_for(exec, pt_decode_task, &ctx, out_rows);
    return ctx.err;
}

ftq_status pt_get_rows_cpu(const ftq_tensor *t, const ftq_get_rows_op *op,
                           const ftq_exec *exec, bool validate_tensor) {
    if (!t || !op) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = validate_ext_struct(op, op->struct_size, (uint32_t)sizeof(ftq_get_rows_op), 4096u);
    if (st != FTQ_OK) return st;
    if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;

    if (validate_tensor) {
        st = ftq_tensor_validate(t);
        if (st != FTQ_OK) return st;
    }
    if (op->n_rows == 0u) return FTQ_OK;

    const size_t elem_sz = (op->dst_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    uint64_t min_row_b = 0u;
    if (!safe_mul_u64((uint64_t)t->fmt.cols, (uint64_t)elem_sz, &min_row_b)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t eff_stride = op->dst_row_stride_bytes ? op->dst_row_stride_bytes : min_row_b;
    st = validate_row_stride_bytes((ptrdiff_t)eff_stride, elem_sz, t->fmt.cols, op->n_rows);
    if (st != FTQ_OK) return st;

    uint64_t ids_need = 0u, dst_tail = 0u, dst_need = 0u;
    if (!safe_mul_u64((uint64_t)op->n_rows, sizeof(int32_t), &ids_need) ||
        !safe_mul_u64((uint64_t)(op->n_rows - 1u), eff_stride, &dst_tail) ||
        !safe_add_u64(dst_tail, min_row_b, &dst_need)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    const void *ids_ptr = nullptr;
    void *dst_ptr = nullptr;
    st = resolve_cpu_buf_const_aligned(op->row_ids, ids_need, sizeof(int32_t), &ids_ptr);
    if (st != FTQ_OK || !ids_ptr) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;
    st = resolve_cpu_buf_aligned(op->dst, dst_need, elem_sz, &dst_ptr);
    if (st != FTQ_OK || !dst_ptr) return (st != FTQ_OK) ? st : FTQ_ERROR_INVALID_ARG;

    if (ranges_overlap(ids_ptr, ids_need, dst_ptr, dst_need) ||
        ranges_overlap(t->payload, t->payload_bytes, dst_ptr, dst_need) ||
        ranges_overlap(t->scales, t->scales_bytes, dst_ptr, dst_need)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    const int32_t *row_ids = static_cast<const int32_t *>(ids_ptr);
    if ((op->flags & FTQ_GET_ROWS_STRICT_OOB) != 0u) {
        for (uint32_t i = 0u; i < op->n_rows; ++i) {
            if (row_ids[i] < 0 || (uint32_t)row_ids[i] >= t->fmt.rows) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
    }

    PtGetRowsCtx ctx{ t, row_ids, op->dst_dtype, dst_ptr, (ptrdiff_t)eff_stride };
    run_parallel_for(exec, pt_get_rows_task, &ctx, op->n_rows);
    return FTQ_OK;
}

} // namespace ftq_internal
