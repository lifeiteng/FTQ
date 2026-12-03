// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include <cmath>
#include <cstring>

namespace {

/* Acklam's inverse normal CDF (|err| < 1.2e-9) for canonical N(0,1) positive-quadrant pair LUTs. */
double invphi(double p) {
    static const double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549671010422493e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    if (p < 1e-12) p = 1e-12;
    if (p > 1.0 - 1e-12) p = 1.0 - 1e-12;
    if (p < 0.02425) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p > 1.0 - 0.02425) return -invphi(1.0 - p);
    double q = p - 0.5, r = q * q;
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

/* Closed-form canonical positive-quadrant golden-ratio Gaussian pair codebooks:
 *   u_m = 0.5 + 0.5 * (m + 0.5) / M
 *   v_m = 0.5 + 0.5 * frac(m * phi + 0.5 / M)
 *   (a_m, b_m) = (Phi^-1(u_m), Phi^-1(v_m)) >= 0
 *
 * Four symmetric LUT kinds:
 *   - FTQ_LUT_INT8_1024 (default): 1024 x int8[2] in [0..127], scaled by exact 2^-6 in FP16/FP32
 *   - FTQ_LUT_INT8_512:             512 x int8[2] in [0..127], scaled by exact 2^-6 in FP16/FP32
 *   - FTQ_LUT_FP16_1024:           1024 x half2 in unit-RMS Gaussian coordinates
 *   - FTQ_LUT_FP16_512:             512 x half2 in unit-RMS Gaussian coordinates
 */
struct CanonicalTables {
    int8_t   fib1024_i8[FTQ_LUT_FIB1024 * 2u];
    int8_t   fib512_i8[FTQ_LUT_FIB512 * 2u];
    uint16_t fib1024_fp16[FTQ_LUT_FIB1024 * 2u];
    uint16_t fib512_fp16[FTQ_LUT_FIB512 * 2u];
    float    fib1024_i8_a[FTQ_LUT_FIB1024];
    float    fib1024_i8_b[FTQ_LUT_FIB1024];
    float    fib512_i8_a[FTQ_LUT_FIB512];
    float    fib512_i8_b[FTQ_LUT_FIB512];
    float    fib1024_a[FTQ_LUT_FIB1024];
    float    fib1024_b[FTQ_LUT_FIB1024];
    float    fib512_a[FTQ_LUT_FIB512];
    float    fib512_b[FTQ_LUT_FIB512];

    CanonicalTables() {
        const double phi = 0.61803398874989484820458683436564;
        const float dyadic = ftq_internal::FTQ_INT8_DYADIC_SCALE;

        double raw1024_a[FTQ_LUT_FIB1024], raw1024_b[FTQ_LUT_FIB1024];
        double mx1024 = 0.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB1024; m++) {
            double u = 0.5 + 0.5 * ((double)m + 0.5) / (double)FTQ_LUT_FIB1024;
            double v = 0.5 + 0.5 * std::fmod((double)m * phi + 0.5 / (double)FTQ_LUT_FIB1024, 1.0);
            raw1024_a[m] = invphi(u);
            raw1024_b[m] = invphi(v);
            if (raw1024_a[m] > mx1024) mx1024 = raw1024_a[m];
            if (raw1024_b[m] > mx1024) mx1024 = raw1024_b[m];
        }
        double sc1024 = mx1024 / 127.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB1024; m++) {
            uint16_t ha = ftq_internal::fp32_to_fp16((float)raw1024_a[m]) & 0x7FFFu;
            uint16_t hb = ftq_internal::fp32_to_fp16((float)raw1024_b[m]) & 0x7FFFu;
            fib1024_fp16[2u * m + 0u] = ha;
            fib1024_fp16[2u * m + 1u] = hb;
            fib1024_a[m] = ftq_internal::fp16_to_fp32(ha);
            fib1024_b[m] = ftq_internal::fp16_to_fp32(hb);

            int qa = (int)std::floor(raw1024_a[m] / sc1024 + 0.5);
            int qb = (int)std::floor(raw1024_b[m] / sc1024 + 0.5);
            if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
            if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
            fib1024_i8[2u * m + 0u] = (int8_t)qa;
            fib1024_i8[2u * m + 1u] = (int8_t)qb;
            fib1024_i8_a[m] = (float)qa * dyadic;
            fib1024_i8_b[m] = (float)qb * dyadic;
        }

        double raw512_a[FTQ_LUT_FIB512], raw512_b[FTQ_LUT_FIB512];
        double mx512 = 0.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB512; m++) {
            double u = 0.5 + 0.5 * ((double)m + 0.5) / (double)FTQ_LUT_FIB512;
            double v = 0.5 + 0.5 * std::fmod((double)m * phi + 0.5 / (double)FTQ_LUT_FIB512, 1.0);
            raw512_a[m] = invphi(u);
            raw512_b[m] = invphi(v);
            if (raw512_a[m] > mx512) mx512 = raw512_a[m];
            if (raw512_b[m] > mx512) mx512 = raw512_b[m];
        }
        double sc512 = mx512 / 127.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB512; m++) {
            uint16_t ha = ftq_internal::fp32_to_fp16((float)raw512_a[m]) & 0x7FFFu;
            uint16_t hb = ftq_internal::fp32_to_fp16((float)raw512_b[m]) & 0x7FFFu;
            fib512_fp16[2u * m + 0u] = ha;
            fib512_fp16[2u * m + 1u] = hb;
            fib512_a[m] = ftq_internal::fp16_to_fp32(ha);
            fib512_b[m] = ftq_internal::fp16_to_fp32(hb);

            int qa = (int)std::floor(raw512_a[m] / sc512 + 0.5);
            int qb = (int)std::floor(raw512_b[m] / sc512 + 0.5);
            if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
            if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
            fib512_i8[2u * m + 0u] = (int8_t)qa;
            fib512_i8[2u * m + 1u] = (int8_t)qb;
            fib512_i8_a[m] = (float)qa * dyadic;
            fib512_i8_b[m] = (float)qb * dyadic;
        }
    }
};

const CanonicalTables &canonical_tables() {
    static const CanonicalTables inst;
    return inst;
}

float default_fine_delta_for(uint8_t nc, uint8_t fb) {
    if (fb == 0u) return 0.0f;
    float S;
    if (nc <= 32u)      S = (fb == 1u) ? 1.90f : (fb == 2u) ? 1.85f : (fb == 3u) ? 2.25f : (fb == 4u) ? 2.65f : (fb == 5u) ? 3.00f : 3.30f;
    else if (nc <= 40u) S = (fb == 1u) ? 1.55f : (fb == 2u) ? 1.65f : (fb == 3u) ? 1.95f : (fb == 4u) ? 2.25f : (fb == 5u) ? 2.50f : 2.75f;
    else                S = (fb == 1u) ? 1.25f : (fb == 2u) ? 1.40f : (fb == 3u) ? 1.65f : (fb == 4u) ? 1.85f : (fb == 5u) ? 2.05f : 2.25f;
    return S / (float)(1u << fb);
}

/* Explicit field-by-field little-endian serialization for the 32-byte ftq_format header block */
void serialize_format_le(const ftq_format &fmt, uint8_t dst[32]) {
    uint32_t fd_bits = 0;
    std::memcpy(&fd_bits, &fmt.fine_delta, sizeof(fd_bits));
    ftq_internal::store_le32(dst + 0,  fmt.struct_size);
    ftq_internal::store_le32(dst + 4,  fmt.abi_version);
    ftq_internal::store_le32(dst + 8,  fmt.rows);
    ftq_internal::store_le32(dst + 12, fmt.cols);
    ftq_internal::store_le32(dst + 16, fmt.flags);
    ftq_internal::store_le16(dst + 20, fmt.rate_q3);
    dst[22] = fmt.lut_kind;
    dst[23] = fmt.scale_kind;
    ftq_internal::store_le32(dst + 24, fd_bits);
    ftq_internal::store_le16(dst + 28, fmt.lut_id);
    ftq_internal::store_le16(dst + 30, fmt.lut_version);
}

void deserialize_format_le(const uint8_t src[32], ftq_format &fmt) {
    fmt.struct_size = ftq_internal::load_le32(src + 0);
    fmt.abi_version = ftq_internal::load_le32(src + 4);
    fmt.rows        = ftq_internal::load_le32(src + 8);
    fmt.cols        = ftq_internal::load_le32(src + 12);
    fmt.flags       = ftq_internal::load_le32(src + 16);
    fmt.rate_q3     = ftq_internal::load_le16(src + 20);
    fmt.lut_kind    = src[22];
    fmt.scale_kind  = src[23];
    uint32_t fd_bits = ftq_internal::load_le32(src + 24);
    std::memcpy(&fmt.fine_delta, &fd_bits, sizeof(fmt.fine_delta));
    fmt.lut_id      = ftq_internal::load_le16(src + 28);
    fmt.lut_version = ftq_internal::load_le16(src + 30);
}

} // namespace

namespace ftq_internal {

struct Crc32Table {
    uint32_t entries[256];
    Crc32Table() {
        for (uint32_t i = 0; i < 256u; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            entries[i] = c;
        }
    }
};

uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    static const Crc32Table table;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) crc = table.entries[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

void resolve_lut_i8(const ftq_tensor *t, int8_t out_a[FTQ_LUT_MAX_ENTRIES],
                    int8_t out_b[FTQ_LUT_MAX_ENTRIES], uint32_t *out_shift, uint32_t *out_mask) {
    const auto &ct = canonical_tables();
    const uint32_t M = (t->fmt.lut_kind == FTQ_LUT_INT8_1024) ? FTQ_LUT_FIB1024 : FTQ_LUT_FIB512;
    const int8_t *p = t->lut ? static_cast<const int8_t *>(t->lut)
                             : ((M == FTQ_LUT_FIB1024) ? ct.fib1024_i8 : ct.fib512_i8);
    for (uint32_t m = 0; m < M; m++) {
        int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
        int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
        out_a[m] = (int8_t)qa;
        out_b[m] = (int8_t)qb;
    }
    if (out_shift) *out_shift = (M == FTQ_LUT_FIB1024) ? 21u : 22u;
    if (out_mask)  *out_mask  = M - 1u;
}

} // namespace ftq_internal

extern "C" {

FTQ_API uint32_t ftq_abi_version(void) { return FTQ_ABI_VERSION; }
FTQ_API const char *ftq_version_string(void) { return "1.0.0"; }

FTQ_API const char *ftq_strerror(ftq_status s) {
    switch (s) {
        case FTQ_OK:                 return "ok";
        case FTQ_E_INVALID_ARG:      return "invalid argument";
        case FTQ_E_ABI_MISMATCH:     return "ABI version or struct_size mismatch";
        case FTQ_E_BAD_RATE:         return "unsupported rate_q3 (must be 8..64)";
        case FTQ_E_BAD_SHAPE:        return "invalid tensor shape";
        case FTQ_E_BUFFER_TOO_SMALL: return "destination buffer too small";
        case FTQ_E_BAD_ALIGNMENT:    return "buffer alignment error";
        case FTQ_E_CORRUPT:          return "corrupt or inconsistent FTQ payload";
        case FTQ_E_UNSUPPORTED:      return "unsupported option or backend";
        case FTQ_E_OUT_OF_MEMORY:    return "out of memory";
        case FTQ_E_BACKEND:          return "GPU backend error";
        default:                     return "unknown error";
    }
}

FTQ_API const int8_t   *ftq_builtin_lut_int8_1024(void) { return canonical_tables().fib1024_i8; }
FTQ_API const int8_t   *ftq_builtin_lut_int8_512(void)  { return canonical_tables().fib512_i8; }
FTQ_API const uint16_t *ftq_builtin_lut_fp16_1024(void) { return canonical_tables().fib1024_fp16; }
FTQ_API const uint16_t *ftq_builtin_lut_fp16_512(void)  { return canonical_tables().fib512_fp16; }
FTQ_API float           ftq_builtin_lut_int8_scale(void){ return ftq_internal::FTQ_INT8_DYADIC_SCALE; }

FTQ_API const void *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version) {
    if (lut_id == FTQ_LUT_ID_GAUSS_FIB && lut_version == FTQ_LUT_VER_V1) {
        const auto &ct = canonical_tables();
        switch (lut_kind) {
            case FTQ_LUT_INT8_1024: return ct.fib1024_i8;
            case FTQ_LUT_INT8_512:  return ct.fib512_i8;
            case FTQ_LUT_FP16_1024: return ct.fib1024_fp16;
            case FTQ_LUT_FP16_512:  return ct.fib512_fp16;
            default:                return nullptr;
        }
    }
    return nullptr;
}

FTQ_API size_t ftq_lut_byte_size(uint8_t lut_kind) {
    switch (lut_kind) {
        case FTQ_LUT_INT8_1024: return FTQ_LUT_FIB1024 * 2u; /* 2048 B */
        case FTQ_LUT_INT8_512:  return FTQ_LUT_FIB512  * 2u; /* 1024 B */
        case FTQ_LUT_FP16_1024: return FTQ_LUT_FIB1024 * 4u; /* 4096 B */
        case FTQ_LUT_FP16_512:  return FTQ_LUT_FIB512  * 4u; /* 2048 B */
        default:                return 0u;
    }
}

FTQ_API void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3) {
    if (!fmt) return;
    std::memset(fmt, 0, sizeof(*fmt));
    fmt->struct_size = (uint32_t)sizeof(ftq_format);
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = 0u;
    fmt->rate_q3 = rate_q3;
    fmt->lut_kind = FTQ_LUT_INT8_1024;
    fmt->scale_kind = FTQ_SCALE_FP16;
    fmt->fine_delta = 0.0f;
    fmt->lut_id = FTQ_LUT_ID_GAUSS_FIB;
    fmt->lut_version = FTQ_LUT_VER_V1;
}

FTQ_API void ftq_encode_opts_init(ftq_encode_opts *opts) {
    if (!opts) return;
    std::memset(opts, 0, sizeof(*opts));
    opts->struct_size = (uint32_t)sizeof(ftq_encode_opts);
    opts->quality = FTQ_QUALITY_EXACT;
    opts->weight_kind = FTQ_WEIGHT_NONE;
    opts->fit_custom_lut = 0u;
    opts->sign_seed = 0x243F6A8885A308D3ull;
    opts->refine_iters = 2u;
}

FTQ_API ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec) {
    if (!out_spec) return FTQ_E_INVALID_ARG;
    if (rate_q3 < FTQ_RATE_Q3_MIN || rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_E_BAD_RATE;
    uint8_t fb = (rate_q3 < 24u) ? 0u : (uint8_t)((rate_q3 - 16u) / 8u);
    uint8_t nc = (uint8_t)((rate_q3 - 8u * fb) * 2u);
    out_spec->rate_q3 = rate_q3;
    out_spec->nc = nc;
    out_spec->fine_bits = fb;
    out_spec->coarse_words = (uint32_t)(nc >> 1);
    out_spec->fine_words = 8u * (uint32_t)fb;
    out_spec->tile_bytes = 4u * (uint32_t)rate_q3;
    out_spec->default_delta = default_fine_delta_for(nc, fb);
    return FTQ_OK;
}

FTQ_API ftq_status ftq_format_validate(const ftq_format *fmt) {
    if (!fmt) return FTQ_E_INVALID_ARG;
    if (fmt->struct_size != sizeof(ftq_format) || fmt->abi_version != FTQ_ABI_VERSION)
        return FTQ_E_ABI_MISMATCH;
    if (fmt->rows == 0u || fmt->cols == 0u) return FTQ_E_BAD_SHAPE;
    if ((fmt->flags & ~(FTQ_F_ROT_BOTH_128 | FTQ_F_VAR_RATE | FTQ_F_CUSTOM_LUT)) != 0u)
        return FTQ_E_UNSUPPORTED;
    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    if (pr == 0u || pc == 0u) return FTQ_E_BAD_SHAPE;
    if (ftq_lut_byte_size(fmt->lut_kind) == 0u) return FTQ_E_UNSUPPORTED;
    if (fmt->flags & FTQ_F_CUSTOM_LUT) {
        if (fmt->lut_id != FTQ_LUT_ID_CUSTOM || fmt->lut_version != FTQ_LUT_VER_CUSTOM)
            return FTQ_E_INVALID_ARG;
    } else {
        if (fmt->lut_id == FTQ_LUT_ID_CUSTOM || fmt->lut_version == 0u)
            return FTQ_E_INVALID_ARG;
        if (!ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version))
            return FTQ_E_UNSUPPORTED;
    }
    if (fmt->scale_kind != FTQ_SCALE_FP16 && fmt->scale_kind != FTQ_SCALE_FP32) return FTQ_E_UNSUPPORTED;
    if (!(fmt->flags & FTQ_F_VAR_RATE)) {
        if (fmt->rate_q3 < FTQ_RATE_Q3_MIN || fmt->rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_E_BAD_RATE;
    }
    if (!std::isfinite(fmt->fine_delta) || fmt->fine_delta < 0.0f) return FTQ_E_INVALID_ARG;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3,
                                    ftq_buffer_sizes *out_sizes) {
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;
    if (!out_sizes) return FTQ_E_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    uint32_t tile_rows = pr / FTQ_TILE_DIM;
    uint32_t tiles_per_row = pc / FTQ_TILE_DIM;

    uint64_t payload_bytes = 0;
    if (fmt->flags & FTQ_F_VAR_RATE) {
        for (uint32_t tr = 0; tr < tile_rows; tr++) {
            uint16_t rq = row_rates_q3 ? row_rates_q3[tr] : fmt->rate_q3;
            if (rq < FTQ_RATE_Q3_MIN || rq > FTQ_RATE_Q3_MAX) return FTQ_E_BAD_RATE;
            payload_bytes += (uint64_t)tiles_per_row * 4u * (uint64_t)rq;
        }
    } else {
        payload_bytes = (uint64_t)tile_rows * (uint64_t)tiles_per_row * 4u * (uint64_t)fmt->rate_q3;
    }

    out_sizes->payload_bytes = payload_bytes;
    out_sizes->scales_bytes = (uint64_t)pr * (fmt->scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    out_sizes->lut_bytes = ftq_lut_byte_size(fmt->lut_kind);
    out_sizes->signs_in_bytes = (fmt->flags & FTQ_F_ROT_IN_128) ? (pc / 8u) : 0u;
    out_sizes->signs_out_bytes = (fmt->flags & FTQ_F_ROT_OUT_128) ? (pr / 8u) : 0u;
    out_sizes->row_meta_entries = (fmt->flags & FTQ_F_VAR_RATE) ? tile_rows : 0u;
    out_sizes->padded_rows = pr;
    out_sizes->padded_cols = pc;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_tensor_validate(const ftq_tensor *t) {
    if (!t) return FTQ_E_INVALID_ARG;
    ftq_status st = ftq_format_validate(&t->fmt);
    if (st != FTQ_OK) return st;
    if (!t->payload || !t->scales) return FTQ_E_INVALID_ARG;
    if (((uintptr_t)t->payload & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;

    const uintptr_t scale_align = (t->fmt.scale_kind == FTQ_SCALE_FP32) ? 3u : 1u;
    if (((uintptr_t)t->scales & scale_align) != 0u) return FTQ_E_BAD_ALIGNMENT;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t tile_rows = pr / FTQ_TILE_DIM;
    uint32_t tiles_per_row = pc / FTQ_TILE_DIM;

    uint64_t min_scales = (uint64_t)pr * (t->fmt.scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (t->scales_bytes < min_scales) return FTQ_E_CORRUPT;
    for (uint32_t r = 0; r < pr; r++) {
        float sc = ftq_internal::load_row_scale(t, r);
        if (!std::isfinite(sc) || sc < 0.0f) return FTQ_E_CORRUPT;
    }
    if ((t->fmt.flags & FTQ_F_ROT_IN_128) && !t->signs_in) return FTQ_E_CORRUPT;
    if ((t->fmt.flags & FTQ_F_ROT_OUT_128) && !t->signs_out) return FTQ_E_CORRUPT;
    if (!t->lut) return FTQ_E_INVALID_ARG;

    if (t->fmt.flags & FTQ_F_CUSTOM_LUT) {
        if (!ftq_internal::is_lut_int8(t->fmt.lut_kind)) {
            if (((uintptr_t)t->lut & 1u) != 0u) return FTQ_E_BAD_ALIGNMENT;
            uint32_t M = ftq_internal::lut_entry_count(t->fmt.lut_kind);
            const uint8_t *raw = static_cast<const uint8_t *>(t->lut);
            for (uint32_t i = 0; i < 2u * M; i++) {
                float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(raw + 2u * i));
                if (!std::isfinite(v)) return FTQ_E_CORRUPT;
            }
        } else {
            uint32_t M = ftq_internal::lut_entry_count(t->fmt.lut_kind);
            const int8_t *p = static_cast<const int8_t *>(t->lut);
            for (uint32_t i = 0; i < 2u * M; i++) {
                if (p[i] < 0) return FTQ_E_CORRUPT; /* Positive-quadrant INT8 magnitudes must be in [0..127] */
            }
        }
    } else {
        const void *expected = ftq_builtin_lut_resolve(t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version);
        if (!expected) return FTQ_E_UNSUPPORTED;
        size_t lb = ftq_lut_byte_size(t->fmt.lut_kind);
        if (!ftq_internal::is_lut_int8(t->fmt.lut_kind) && (((uintptr_t)t->lut & 1u) != 0u))
            return FTQ_E_BAD_ALIGNMENT;
        if (t->lut != expected && std::memcmp(t->lut, expected, lb) != 0)
            return FTQ_E_CORRUPT;
    }

    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        if (!t->row_meta) return FTQ_E_CORRUPT;
        if (((uintptr_t)t->row_meta & (alignof(ftq_row_meta) - 1u)) != 0u) return FTQ_E_BAD_ALIGNMENT;
        uint64_t expect_off = 0;
        for (uint32_t tr = 0; tr < tile_rows; tr++) {
            ftq_row_meta rm{};
            std::memcpy(&rm, reinterpret_cast<const uint8_t *>(t->row_meta) + (size_t)tr * sizeof(ftq_row_meta),
                        sizeof(ftq_row_meta));
            if (rm.reserved[0] != 0u || rm.reserved[1] != 0u) return FTQ_E_CORRUPT;
            if (rm.rate_q3 < FTQ_RATE_Q3_MIN || rm.rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_E_CORRUPT;
            if (!std::isfinite(rm.fine_delta) || rm.fine_delta < 0.0f) return FTQ_E_CORRUPT;
            if (rm.byte_offset != expect_off) return FTQ_E_CORRUPT;
            expect_off += (uint64_t)tiles_per_row * 4u * (uint64_t)rm.rate_q3;
        }
        if (t->payload_bytes < expect_off) return FTQ_E_CORRUPT;
    } else {
        uint64_t need = (uint64_t)tile_rows * (uint64_t)tiles_per_row * 4u * (uint64_t)t->fmt.rate_q3;
        if (t->payload_bytes < need) return FTQ_E_CORRUPT;
    }
    return FTQ_OK;
}

static inline bool advance_section_u64(uint64_t &off, uint64_t len, uint64_t limit) {
    if (off > limit || len > limit - off) return false;
    uint64_t end = off + len;
    if (end > UINT64_MAX - 15ull) return false;
    uint64_t aligned = (end + 15ull) & ~15ull;
    if (aligned > limit) return false;
    off = aligned;
    return true;
}

static inline bool add_align16_u64(uint64_t &off, uint64_t len) {
    if (len > UINT64_MAX - off) return false;
    uint64_t end = off + len;
    if (end > UINT64_MAX - 15ull) return false;
    off = (end + 15ull) & ~15ull;
    return true;
}

static uint64_t exact_payload_bytes(const ftq_tensor *t) {
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t tile_rows = pr / FTQ_TILE_DIM;
    uint32_t tiles_per_row = pc / FTQ_TILE_DIM;
    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        uint64_t total = 0;
        for (uint32_t tr = 0; tr < tile_rows; tr++)
            total += (uint64_t)tiles_per_row * 4u * (uint64_t)t->row_meta[tr].rate_q3;
        return total;
    }
    return (uint64_t)tile_rows * (uint64_t)tiles_per_row * 4u * (uint64_t)t->fmt.rate_q3;
}

static uint64_t exact_scales_bytes(const ftq_tensor *t) {
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    return (uint64_t)pr * (t->fmt.scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
}

FTQ_API ftq_status ftq_blob_size(const ftq_tensor *t, uint64_t *out_bytes) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!out_bytes) return FTQ_E_INVALID_ARG;
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint64_t pb = exact_payload_bytes(t);
    uint64_t sb = exact_scales_bytes(t);
    uint64_t off = 64u;
    if (!add_align16_u64(off, pb)) return FTQ_E_BAD_SHAPE;
    if (!add_align16_u64(off, sb)) return FTQ_E_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_F_CUSTOM_LUT) && !add_align16_u64(off, ftq_lut_byte_size(t->fmt.lut_kind)))
        return FTQ_E_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_F_ROT_IN_128) && !add_align16_u64(off, pc / 8u)) return FTQ_E_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_F_ROT_OUT_128) && !add_align16_u64(off, pr / 8u)) return FTQ_E_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_F_VAR_RATE) && !add_align16_u64(off, (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta)))
        return FTQ_E_BAD_SHAPE;
    *out_bytes = off;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_blob_write(const ftq_tensor *t, uint8_t *dst, uint64_t dst_cap, uint64_t *out_bytes) {
    uint64_t need = 0;
    ftq_status st = ftq_blob_size(t, &need);
    if (st != FTQ_OK) return st;
    if (!dst || dst_cap < need) return FTQ_E_BUFFER_TOO_SMALL;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint64_t pb = exact_payload_bytes(t);
    uint64_t sb = exact_scales_bytes(t);
    const bool has_custom_lut = (t->fmt.flags & FTQ_F_CUSTOM_LUT) != 0u;
    size_t lb = has_custom_lut ? ftq_lut_byte_size(t->fmt.lut_kind) : 0u;
    uint64_t sin_b  = (t->fmt.flags & FTQ_F_ROT_IN_128)  ? (pc / 8u) : 0u;
    uint64_t sout_b = (t->fmt.flags & FTQ_F_ROT_OUT_128) ? (pr / 8u) : 0u;
    uint64_t rm_b   = (t->fmt.flags & FTQ_F_VAR_RATE)    ? (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta) : 0u;

    /* Reject destination aliasing with any source segment before zeroing dst */
    if (ftq_internal::ranges_overlap(dst, need, t->payload, pb) ||
        ftq_internal::ranges_overlap(dst, need, t->scales, sb) ||
        (lb && ftq_internal::ranges_overlap(dst, need, t->lut, lb)) ||
        (sin_b && ftq_internal::ranges_overlap(dst, need, t->signs_in, sin_b)) ||
        (sout_b && ftq_internal::ranges_overlap(dst, need, t->signs_out, sout_b)) ||
        (rm_b && ftq_internal::ranges_overlap(dst, need, t->row_meta, rm_b))) {
        return FTQ_E_INVALID_ARG;
    }

    std::memset(dst, 0, (size_t)need);

    /* Explicit little-endian 64-byte header (CRC at offset 56 zeroed while computing CRC) */
    ftq_internal::store_le32(dst + 0, FTQ_MAGIC_U32);
    ftq_internal::store_le32(dst + 4, FTQ_FORMAT_VERSION);
    serialize_format_le(t->fmt, dst + 8);
    ftq_internal::store_le64(dst + 40, pb);
    ftq_internal::store_le64(dst + 48, sb);
    ftq_internal::store_le32(dst + 56, 0u);
    ftq_internal::store_le32(dst + 60, has_custom_lut ? 1u : 0u);

    uint64_t off = 64u;
    std::memcpy(dst + off, t->payload, (size_t)pb);
    add_align16_u64(off, pb);
    std::memcpy(dst + off, t->scales, (size_t)sb);
    add_align16_u64(off, sb);
    if (lb) {
        std::memcpy(dst + off, t->lut, lb);
        add_align16_u64(off, lb);
    }
    if (sin_b) {
        std::memcpy(dst + off, t->signs_in, (size_t)sin_b);
        add_align16_u64(off, sin_b);
    }
    if (sout_b) {
        std::memcpy(dst + off, t->signs_out, (size_t)sout_b);
        add_align16_u64(off, sout_b);
    }
    if (rm_b) {
        std::memcpy(dst + off, t->row_meta, (size_t)rm_b);
        add_align16_u64(off, rm_b);
    }

    /* Full-blob CRC32 covering header [0..56) + zeroed CRC [56..60) + [60..need) */
    uint32_t crc = ftq_internal::crc32_update(0u, dst, (size_t)need);
    ftq_internal::store_le32(dst + 56, crc);

    if (out_bytes) *out_bytes = need;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_tensor_from_sections(const ftq_format *fmt,
                                            const ftq_section_spans *spans,
                                            ftq_tensor *out) {
    if (!fmt || !spans || !out) return FTQ_E_INVALID_ARG;
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;

    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    uint32_t tile_rows = pr / FTQ_TILE_DIM;
    uint64_t need_scales = (uint64_t)pr * (fmt->scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (!spans->payload || !spans->scales) return FTQ_E_INVALID_ARG;
    if (spans->scales_bytes != need_scales) return FTQ_E_CORRUPT;

    std::memset(out, 0, sizeof(*out));
    out->fmt = *fmt;
    out->payload = static_cast<const uint8_t *>(spans->payload);
    out->payload_bytes = spans->payload_bytes;
    out->scales = spans->scales;
    out->scales_bytes = spans->scales_bytes;

    if (fmt->flags & FTQ_F_CUSTOM_LUT) {
        size_t lb = ftq_lut_byte_size(fmt->lut_kind);
        if (!spans->lut || spans->lut_bytes != lb) return FTQ_E_CORRUPT;
        out->lut = spans->lut;
    } else {
        const void *builtin = ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
        if (!builtin) return FTQ_E_UNSUPPORTED;
        if (spans->lut || spans->lut_bytes != 0u) {
            size_t lb = ftq_lut_byte_size(fmt->lut_kind);
            if (!spans->lut || spans->lut_bytes != lb) return FTQ_E_CORRUPT;
            out->lut = spans->lut;
        } else {
            out->lut = builtin;
        }
    }

    if (fmt->flags & FTQ_F_ROT_IN_128) {
        if (!spans->signs_in || spans->signs_in_bytes != (uint64_t)(pc / 8u)) return FTQ_E_CORRUPT;
        out->signs_in = static_cast<const uint8_t *>(spans->signs_in);
    } else if (spans->signs_in || spans->signs_in_bytes != 0u) {
        return FTQ_E_INVALID_ARG;
    }

    if (fmt->flags & FTQ_F_ROT_OUT_128) {
        if (!spans->signs_out || spans->signs_out_bytes != (uint64_t)(pr / 8u)) return FTQ_E_CORRUPT;
        out->signs_out = static_cast<const uint8_t *>(spans->signs_out);
    } else if (spans->signs_out || spans->signs_out_bytes != 0u) {
        return FTQ_E_INVALID_ARG;
    }

    if (fmt->flags & FTQ_F_VAR_RATE) {
        uint64_t need_rm = (uint64_t)tile_rows * sizeof(ftq_row_meta);
        if (!spans->row_meta || spans->row_meta_bytes != need_rm) return FTQ_E_CORRUPT;
        out->row_meta = static_cast<const ftq_row_meta *>(spans->row_meta);
    } else if (spans->row_meta || spans->row_meta_bytes != 0u) {
        return FTQ_E_INVALID_ARG;
    }

    st = ftq_tensor_validate(out);
    if (st != FTQ_OK) {
        std::memset(out, 0, sizeof(*out));
        return st;
    }
    if (out->payload_bytes != exact_payload_bytes(out)) {
        std::memset(out, 0, sizeof(*out));
        return FTQ_E_CORRUPT;
    }
    return FTQ_OK;
}

FTQ_API ftq_status ftq_blob_parse_header(const uint8_t hdr64[64], uint64_t blob_bytes,
                                         ftq_blob_layout *out) {
    if (!hdr64 || !out || blob_bytes < 64u) return FTQ_E_CORRUPT;
    if (ftq_internal::load_le32(hdr64 + 0) != FTQ_MAGIC_U32) return FTQ_E_CORRUPT;
    if (ftq_internal::load_le32(hdr64 + 4) != FTQ_FORMAT_VERSION) return FTQ_E_ABI_MISMATCH;

    uint32_t has_lut_raw = ftq_internal::load_le32(hdr64 + 60);
    if ((has_lut_raw & ~1u) != 0u) return FTQ_E_CORRUPT;
    uint32_t has_lut = has_lut_raw & 1u;

    std::memset(out, 0, sizeof(*out));
    deserialize_format_le(hdr64 + 8, out->fmt);
    ftq_status st = ftq_format_validate(&out->fmt);
    if (st != FTQ_OK) return st;
    if (((out->fmt.flags & FTQ_F_CUSTOM_LUT) != 0u) != (has_lut != 0u)) return FTQ_E_CORRUPT;

    uint64_t payload_bytes = ftq_internal::load_le64(hdr64 + 40);
    uint64_t scales_bytes  = ftq_internal::load_le64(hdr64 + 48);

    uint32_t pr = ftq_internal::padded_rows_for(out->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(out->fmt);
    uint64_t need_scales = (uint64_t)pr * (out->fmt.scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (scales_bytes != need_scales) return FTQ_E_CORRUPT;

    if (!(out->fmt.flags & FTQ_F_VAR_RATE)) {
        uint64_t need_pl = (uint64_t)(pr / FTQ_TILE_DIM) * (uint64_t)(pc / FTQ_TILE_DIM) *
                           4u * (uint64_t)out->fmt.rate_q3;
        if (payload_bytes != need_pl) return FTQ_E_CORRUPT;
    }

    uint64_t off = 64u;
    out->blob_bytes = blob_bytes;
    out->crc32 = ftq_internal::load_le32(hdr64 + 56);
    out->flags_ext = has_lut_raw;

    out->payload_offset = off;
    out->payload_bytes = payload_bytes;
    if (!advance_section_u64(off, payload_bytes, blob_bytes)) return FTQ_E_CORRUPT;

    out->scales_offset = off;
    out->scales_bytes = scales_bytes;
    if (!advance_section_u64(off, scales_bytes, blob_bytes)) return FTQ_E_CORRUPT;

    if (has_lut) {
        size_t lb = ftq_lut_byte_size(out->fmt.lut_kind);
        out->lut_offset = off;
        out->lut_bytes = lb;
        if (!advance_section_u64(off, lb, blob_bytes)) return FTQ_E_CORRUPT;
    }
    if (out->fmt.flags & FTQ_F_ROT_IN_128) {
        uint64_t sin_b = pc / 8u;
        out->signs_in_offset = off;
        out->signs_in_bytes = sin_b;
        if (!advance_section_u64(off, sin_b, blob_bytes)) return FTQ_E_CORRUPT;
    }
    if (out->fmt.flags & FTQ_F_ROT_OUT_128) {
        uint64_t sout_b = pr / 8u;
        out->signs_out_offset = off;
        out->signs_out_bytes = sout_b;
        if (!advance_section_u64(off, sout_b, blob_bytes)) return FTQ_E_CORRUPT;
    }
    if (out->fmt.flags & FTQ_F_VAR_RATE) {
        uint64_t rb = (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta);
        out->row_meta_offset = off;
        out->row_meta_bytes = rb;
        if (!advance_section_u64(off, rb, blob_bytes)) return FTQ_E_CORRUPT;
    }
    if (off != blob_bytes) return FTQ_E_CORRUPT;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_blob_read(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out) {
    if (!blob || !out || blob_bytes < 64u) return FTQ_E_CORRUPT;
    if (((uintptr_t)blob & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;

    ftq_blob_layout lay{};
    ftq_status st = ftq_blob_parse_header(blob, blob_bytes, &lay);
    if (st != FTQ_OK) return st;

    /* Verify full-blob CRC32 covering header [0..56) + zeroed [56..60) + [60..blob_bytes) */
    static const uint8_t zero4[4] = {0, 0, 0, 0};
    uint32_t actual_crc = ftq_internal::crc32_update(0u, blob, 56u);
    actual_crc = ftq_internal::crc32_update(actual_crc, zero4, 4u);
    actual_crc = ftq_internal::crc32_update(actual_crc, blob + 60u, (size_t)(blob_bytes - 60u));
    if (lay.crc32 != actual_crc) return FTQ_E_CORRUPT;

    ftq_section_spans sp{};
    sp.payload = blob + lay.payload_offset;
    sp.payload_bytes = lay.payload_bytes;
    sp.scales = blob + lay.scales_offset;
    sp.scales_bytes = lay.scales_bytes;
    if (lay.lut_bytes) {
        sp.lut = blob + lay.lut_offset;
        sp.lut_bytes = lay.lut_bytes;
    }
    if (lay.signs_in_bytes) {
        sp.signs_in = blob + lay.signs_in_offset;
        sp.signs_in_bytes = lay.signs_in_bytes;
    }
    if (lay.signs_out_bytes) {
        sp.signs_out = blob + lay.signs_out_offset;
        sp.signs_out_bytes = lay.signs_out_bytes;
    }
    if (lay.row_meta_bytes) {
        sp.row_meta = blob + lay.row_meta_offset;
        sp.row_meta_bytes = lay.row_meta_bytes;
    }
    return ftq_tensor_from_sections(&lay.fmt, &sp, out);
}

} // extern "C"
