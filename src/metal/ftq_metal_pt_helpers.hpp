// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Header-only pass-through host helpers for the Apple Metal backend.
// Mirrors CPU normative Layer-2/Layer-6 semantics without depending on hidden core C++ symbols.
#ifndef FTQ_METAL_PT_HELPERS_HPP
#define FTQ_METAL_PT_HELPERS_HPP

#include "ftq/ftq.h"
#include "ftq/ftq_format.h"
#include "ftq_internal.hpp"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#pragma GCC visibility push(hidden)

namespace ftq_metal_internal {

/* Policy C data-adaptive bind-time weight-error gate for NVFP4-I8 W8A8 (dense & static MoE only;
 * dynamic FTQ_MOE_TABLE_OPT_PT_W8A8 remains disallowed for NVFP4 to avoid quarantining outlier experts). */
static constexpr bool   kMetalPtEnableNvfp4ApproxW8A8 = true;
static constexpr double kMetalPtNvfp4MaxTensorRelL2   = 0.012;
static constexpr double kMetalPtNvfp4MaxRowRelL2      = 0.025;
static constexpr uint32_t kMaxMetalPtCols             = UINT32_MAX - 63u;

static constexpr float kMetalPtE2M1F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static constexpr uint8_t kMetalPtE2M1MagX2[8] = {
    0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u,
};

static inline float metal_pt_decode_e8m0(uint8_t e) {
    uint32_t bits = 0u;
    if (e == 0u) {
        bits = 0x00400000u; /* 2^-127 IEEE F32 subnormal */
    } else if (e == 0xFFu) {
        bits = 0x00000000u; /* OCP NaN -> +0.0f in total decoder */
    } else {
        bits = uint32_t(e) << 23u;
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint32_t metal_pt_decode_e4m3_f32_bits(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 24u;
    const uint32_t exp = (uint32_t(b) >> 3u) & 0x0Fu;
    const uint32_t mant = uint32_t(b) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) return 0u; /* NaN -> +0.0f */
    if (exp == 0u) {
        if (mant == 0u) return sign;
        int e = -9;
        uint32_t m = mant;
        while ((m & 0x08u) == 0u) {
            m <<= 1u;
            --e;
        }
        const uint32_t f_exp = uint32_t(e + 127 + 3);
        const uint32_t f_mant = (m & 0x07u) << 20u;
        return sign | (f_exp << 23u) | f_mant;
    }
    const uint32_t f_exp = exp + 120u;
    const uint32_t f_mant = mant << 20u;
    return sign | (f_exp << 23u) | f_mant;
}

static inline float metal_pt_decode_e4m3(uint8_t b) {
    const uint32_t bits = metal_pt_decode_e4m3_f32_bits(b);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float metal_pt_nvfp4_dequant_elem(uint8_t code, uint8_t scale_e4m3,
                                                float global_scale, bool is_div) {
    const float w = kMetalPtE2M1F32[code & 0x0Fu];
    const float bs = metal_pt_decode_e4m3(scale_e4m3);
    const float scaled = w * bs;
    return is_div ? (scaled / global_scale) : (scaled * global_scale);
}

static inline void metal_pt_effective_block_dims(const ftq_format &fmt,
                                                 uint32_t *out_br, uint32_t *out_bc) {
    const uint32_t br = fmt.lut_id;
    const uint32_t bc = fmt.lut_version;
    if (out_br) *out_br = (br == 0u) ? fmt.rows : br;
    if (out_bc) *out_bc = (bc == 0u) ? fmt.cols : bc;
}

static inline uint32_t metal_pt_scale_rows(const ftq_format &fmt) {
    uint32_t br = 0u;
    metal_pt_effective_block_dims(fmt, &br, nullptr);
    return br ? uint32_t((uint64_t(fmt.rows) + br - 1u) / br) : 0u;
}

static inline uint32_t metal_pt_scale_cols(const ftq_format &fmt) {
    uint32_t bc = 0u;
    metal_pt_effective_block_dims(fmt, nullptr, &bc);
    return bc ? uint32_t((uint64_t(fmt.cols) + bc - 1u) / bc) : 0u;
}

static inline bool metal_pt_align_up_checked(uint32_t v, uint32_t a, uint32_t *out) {
    if (a == 0u || !out) return false;
    const uint64_t rounded = ((uint64_t(v) + uint64_t(a - 1u)) / uint64_t(a)) * uint64_t(a);
    if (rounded > uint64_t(UINT32_MAX)) return false;
    *out = uint32_t(rounded);
    return true;
}

static inline uint32_t metal_pt_align_up(uint32_t v, uint32_t a) {
    uint32_t out = 0u;
    return metal_pt_align_up_checked(v, a, &out) ? out : UINT32_MAX;
}

/* Shared checked 64-bit sidecar geometry for dense, static MoE, and dynamic MoE. */
static inline bool metal_pt_sidecar_bytes_per_slot(uint32_t rows, uint32_t cols, uint8_t pt_kind,
                                                   uint32_t *out_bytes) {
    if (!out_bytes || rows == 0u || cols == 0u || cols > kMaxMetalPtCols) return false;
    uint64_t row_sidecar = 0u;
    if (pt_kind == FTQ_PT_E2M1_MXFP4) {
        const uint64_t n_sb = (uint64_t(cols) + 31ull) / 32ull;
        row_sidecar = (n_sb + 1ull) >> 1u;
    } else if (pt_kind == FTQ_PT_E2M1_NVFP4_MUL || pt_kind == FTQ_PT_E2M1_NVFP4_DIV) {
        row_sidecar = (uint64_t(cols) + 15ull) / 16ull;
    } else {
        return false;
    }
    uint64_t total = 0u;
    if (!ftq_internal::safe_mul_u64(uint64_t(rows), row_sidecar, &total) || total > uint64_t(UINT32_MAX)) {
        return false;
    }
    *out_bytes = uint32_t(total);
    return true;
}

static inline float metal_pt_load_scale_f32(const void *scales, uint64_t idx, uint8_t scale_kind) {
    const auto *p = static_cast<const uint8_t *>(scales);
    switch (scale_kind) {
        case FTQ_SCALE_E8M0:
            return metal_pt_decode_e8m0(p[idx]);
        case FTQ_SCALE_FP8_E4M3:
            return metal_pt_decode_e4m3(p[idx]);
        case FTQ_SCALE_FP16: {
            uint16_t h = 0u;
            std::memcpy(&h, p + idx * 2u, sizeof(h));
            return ftq_internal::fp16_to_fp32(h);
        }
        case FTQ_SCALE_FP32: {
            float f = 0.0f;
            std::memcpy(&f, p + idx * 4u, sizeof(f));
            return f;
        }
        default:
            return 0.0f;
    }
}

static inline ftq_status metal_pt_validate_scales(const ftq_format &fmt, const void *scales,
                                                  uint64_t scales_bytes) {
    if (!scales) return FTQ_ERROR_INVALID_ARG;
    const uint64_t sr = metal_pt_scale_rows(fmt);
    const uint64_t sc = metal_pt_scale_cols(fmt);
    const uint64_t eb = ftq_internal::scale_elem_bytes(fmt.scale_kind);
    uint64_t n = 0u, need = 0u;
    if (!eb || !ftq_internal::safe_mul_u64(sr, sc, &n) || !ftq_internal::safe_mul_u64(n, eb, &need)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (scales_bytes < need) return FTQ_ERROR_BUFFER_TOO_SMALL;
    const auto *p = static_cast<const uint8_t *>(scales);
    switch (fmt.scale_kind) {
        case FTQ_SCALE_E8M0:
            for (uint64_t i = 0u; i < n; ++i) {
                if (p[i] == 0xFFu) return FTQ_ERROR_CORRUPT;
            }
            return FTQ_OK;
        case FTQ_SCALE_FP8_E4M3:
            for (uint64_t i = 0u; i < n; ++i) {
                if (p[i] >= 0x7Fu) return FTQ_ERROR_CORRUPT;
            }
            return FTQ_OK;
        case FTQ_SCALE_FP16:
            for (uint64_t i = 0u; i < n; ++i) {
                uint16_t h = 0u;
                std::memcpy(&h, p + i * 2u, sizeof(h));
                float v = ftq_internal::fp16_to_fp32(h);
                if (!std::isfinite(v) || v < 0.0f) return FTQ_ERROR_CORRUPT;
            }
            return FTQ_OK;
        case FTQ_SCALE_FP32:
            for (uint64_t i = 0u; i < n; ++i) {
                float v = 0.0f;
                std::memcpy(&v, p + i * 4u, sizeof(v));
                if (!std::isfinite(v) || v < 0.0f) return FTQ_ERROR_CORRUPT;
            }
            return FTQ_OK;
        default:
            return FTQ_ERROR_UNSUPPORTED;
    }
}

/* Bind-time O(scales) FP16 MMA safety predicate (v3 Section 4.3.D). */
static inline bool metal_pt_compute_fp16_safe(const ftq_format &fmt, const void *scales) {
    const uint8_t pt_kind = ftq_format_pt_kind(&fmt);
    if (pt_kind == FTQ_PT_E2M1_MXFP4 || pt_kind == FTQ_PT_E4M3_FP8) {
        return true;
    }
    if (pt_kind != FTQ_PT_E2M1_NVFP4_MUL && pt_kind != FTQ_PT_E2M1_NVFP4_DIV) {
        return false;
    }
    const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
    const double g = double(fmt.fine_delta);
    if (!std::isfinite(g) || g <= 0.0) return false;
    const uint64_t n = uint64_t(metal_pt_scale_rows(fmt)) * uint64_t(metal_pt_scale_cols(fmt));
    const auto *sp = static_cast<const uint8_t *>(scales);
    for (uint64_t i = 0u; i < n; ++i) {
        const float sb = metal_pt_decode_e4m3(sp[i]);
        const double folded_d = is_div ? (double(sb) / g) : (double(sb) * g);
        const float fs = float(folded_d);
        if (!std::isfinite(fs)) return false;
        if (sb != 0.0f && !(fs > 0.0f)) return false;
    }
    return true;
}

/* MXFP4 per-row exact-I8 check (max_emax=254 for Layer-6 decode(I8), max_emax=252 for Metal W8A8 sidecar). */
static inline bool metal_pt_mxfp4_row_exact_i8(const uint8_t *row_payload, uint32_t cols,
                                               const uint8_t *row_scales, uint32_t n_sblocks,
                                               int max_emax, int *out_emax, bool *out_all_zero,
                                               uint8_t *out_shifts_packed) {
    bool all_zero = true;
    int e_max = -1;
    std::vector<uint8_t> blk_nonzero(n_sblocks, 0u);

    for (uint32_t b = 0u; b < n_sblocks; ++b) {
        const uint32_t c0 = b * 32u;
        const uint32_t c1 = c0 + std::min<uint32_t>(32u, cols - c0);
        const uint8_t e = row_scales[b];
        const float sc_f = metal_pt_decode_e8m0(e);
        bool nz = false;
        for (uint32_t c = c0; c < c1; ++c) {
            const uint8_t byte = row_payload[c >> 1u];
            const uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
            if ((code & 7u) != 0u) {
                nz = true;
                /* Enforce Layer-2 F32 finiteness on every non-zero element (e.g. e=254, +-6 overflows to +-Inf). */
                if (e == 0xFFu || !std::isfinite(kMetalPtE2M1F32[code] * sc_f)) return false;
            }
        }
        if (nz) {
            blk_nonzero[b] = 1u;
            all_zero = false;
            if (int(e) > e_max) e_max = int(e);
        }
    }

    if (out_all_zero) *out_all_zero = all_zero;
    if (all_zero) {
        if (out_emax) *out_emax = 0;
        if (out_shifts_packed) {
            const uint32_t sh_bytes = uint32_t((uint64_t(n_sblocks) + 1ull) >> 1u);
            std::memset(out_shifts_packed, 0x77, sh_bytes);
        }
        return true;
    }
    if (e_max > max_emax) return false;
    if (out_emax) *out_emax = e_max;

    if (out_shifts_packed) {
        const uint32_t sh_bytes = uint32_t((uint64_t(n_sblocks) + 1ull) >> 1u);
        std::memset(out_shifts_packed, 0, sh_bytes);
    }

    for (uint32_t b = 0u; b < n_sblocks; ++b) {
        uint8_t d_val = 7u;
        if (blk_nonzero[b]) {
            const uint32_t d = uint32_t(e_max - int(row_scales[b]));
            if (d > 6u) return false;
            const uint32_t mask = (1u << d) - 1u;
            const uint32_t c0 = b * 32u;
            const uint32_t c1 = c0 + std::min<uint32_t>(32u, cols - c0);
            for (uint32_t c = c0; c < c1; ++c) {
                const uint8_t byte = row_payload[c >> 1u];
                const uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                const uint32_t mag8 = uint32_t(kMetalPtE2M1MagX2[code & 7u]) << 3u;
                if ((mag8 & mask) != 0u) return false;
            }
            d_val = uint8_t(d);
        }
        if (out_shifts_packed) {
            if ((b & 1u) == 0u) out_shifts_packed[b >> 1u] = d_val;
            else out_shifts_packed[b >> 1u] |= uint8_t(d_val << 4u);
        }
    }
    return true;
}

/* Fast O(scales) conservative Layer-6 decode(I8) safety proof:
 * returns  1 if provably finite for all possible payload codes (no payload scan needed),
 *         -1 if scales are extreme enough that a lazy payload scan is required on I8 check/decode. */
static inline int8_t metal_pt_compute_decode_i8_safe_fast(const ftq_format &fmt, const void *scales) {
    const uint8_t pt_kind = ftq_format_pt_kind(&fmt);
    const uint64_t n = uint64_t(metal_pt_scale_rows(fmt)) * uint64_t(metal_pt_scale_cols(fmt));
    if (pt_kind == FTQ_PT_E2M1_MXFP4) {
        const auto *sp = static_cast<const uint8_t *>(scales);
        for (uint64_t i = 0u; i < n; ++i) {
            if (sp[i] > 252u) return -1; /* 6 * 2^125 < FLT_MAX; e >= 253 may overflow depending on payload */
        }
        return 1;
    }
    if (pt_kind == FTQ_PT_E2M1_NVFP4_MUL || pt_kind == FTQ_PT_E2M1_NVFP4_DIV) {
        const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
        const auto *sp = static_cast<const uint8_t *>(scales);
        for (uint64_t i = 0u; i < n; ++i) {
            /* Worst-case E2M1 code is 0x7 (+6.0). Check left-to-right Layer-2 F32 finiteness. */
            if (!std::isfinite(metal_pt_nvfp4_dequant_elem(0x7u, sp[i], fmt.fine_delta, is_div))) {
                return -1;
            }
        }
        return 1;
    }
    if (pt_kind == FTQ_PT_E4M3_FP8) {
        constexpr double kMaxSafeFp8Scale = double(FLT_MAX) / 448.0;
        for (uint64_t i = 0u; i < n; ++i) {
            const float bs = metal_pt_load_scale_f32(scales, i, fmt.scale_kind);
            if (!std::isfinite(bs) || std::fabs(double(bs)) > kMaxSafeFp8Scale) {
                return -1;
            }
        }
        return 1;
    }
    return 0;
}

/* Bind-time Layer-6 decode(I8) safety predicate (v3 Section 3.3 Layer 6). */
static inline bool metal_pt_compute_decode_i8_safe(const ftq_format &fmt, const uint8_t *payload,
                                                   const void *scales) {
    const uint32_t rows = fmt.rows;
    const uint32_t cols = fmt.cols;
    const uint8_t pt_kind = ftq_format_pt_kind(&fmt);
    uint32_t eff_br = 0u, eff_bc = 0u;
    metal_pt_effective_block_dims(fmt, &eff_br, &eff_bc);
    const uint32_t sc = metal_pt_scale_cols(fmt);

    if (pt_kind == FTQ_PT_E2M1_MXFP4) {
        const uint32_t row_bytes = cols >> 1u;
        const auto *sp = static_cast<const uint8_t *>(scales);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint8_t *rp = payload + uint64_t(r) * row_bytes;
            const uint8_t *rs = sp + uint64_t(r) * sc;
            if (metal_pt_mxfp4_row_exact_i8(rp, cols, rs, sc, 254, nullptr, nullptr, nullptr)) {
                continue;
            }
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint8_t byte = rp[c >> 1u];
                const uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                const float v = kMetalPtE2M1F32[code] * metal_pt_decode_e8m0(rs[c >> 5u]);
                if (!std::isfinite(v)) return false;
            }
        }
        return true;
    }

    if (pt_kind == FTQ_PT_E2M1_NVFP4_MUL || pt_kind == FTQ_PT_E2M1_NVFP4_DIV) {
        const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
        const uint32_t row_bytes = cols >> 1u;
        const auto *sp = static_cast<const uint8_t *>(scales);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint8_t *rp = payload + uint64_t(r) * row_bytes;
            const uint8_t *rs = sp + uint64_t(r) * sc;
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint8_t byte = rp[c >> 1u];
                const uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                const float v = metal_pt_nvfp4_dequant_elem(code, rs[c >> 4u], fmt.fine_delta, is_div);
                if (!std::isfinite(v)) return false;
            }
        }
        return true;
    }

    if (pt_kind == FTQ_PT_E4M3_FP8) {
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint8_t *rp = payload + uint64_t(r) * cols;
            const uint32_t sr = r / eff_br;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float w = metal_pt_decode_e4m3(rp[c]);
                const float bs = metal_pt_load_scale_f32(scales, uint64_t(sr) * sc + (c / eff_bc), fmt.scale_kind);
                const float v = w * bs;
                if (!std::isfinite(v)) return false;
            }
        }
        return true;
    }

    return false;
}

/* Cold bind-time MXFP4-I8 sidecar builder (hasTensor only, zero payload copy, e_max <= 252). */
static inline bool metal_pt_build_mxfp4_sidecar(const ftq_format &fmt, const uint8_t *payload,
                                                const uint8_t *scales,
                                                std::vector<uint8_t> *out_shifts,
                                                std::vector<float> *out_row_scales) {
    if (ftq_format_pt_kind(&fmt) != FTQ_PT_E2M1_MXFP4) return false;
    const uint32_t rows = fmt.rows;
    const uint32_t cols = fmt.cols;
    uint32_t total_sidecar = 0u;
    if (!metal_pt_sidecar_bytes_per_slot(rows, cols, FTQ_PT_E2M1_MXFP4, &total_sidecar)) return false;
    const uint32_t n_sblocks = uint32_t((uint64_t(cols) + 31ull) / 32ull);
    const uint32_t sh_row_bytes = uint32_t((uint64_t(n_sblocks) + 1ull) >> 1u);
    const uint32_t row_bytes = cols >> 1u;

    try {
        out_shifts->assign(size_t(total_sidecar), 0u);
        out_row_scales->assign(rows, 0.0f);
    } catch (const std::bad_alloc &) {
        out_shifts->clear();
        out_row_scales->clear();
        return false;
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        int e_max = 0;
        bool all_zero = false;
        const uint8_t *rp = payload + uint64_t(r) * row_bytes;
        const uint8_t *rs = scales + uint64_t(r) * n_sblocks;
        uint8_t *dst_sh = out_shifts->data() + size_t(r) * size_t(sh_row_bytes);
        if (!metal_pt_mxfp4_row_exact_i8(rp, cols, rs, n_sblocks, 252, &e_max, &all_zero, dst_sh)) {
            out_shifts->clear();
            out_row_scales->clear();
            return false;
        }
        (*out_row_scales)[r] = all_zero ? 0.0f : float(std::ldexp(1.0, e_max - 125));
    }
    return true;
}

/* Cold bind-time NVFP4-I8 f64 refit sidecar builder with Policy C data-adaptive weight-error gate
 * (weight_rel_l2 <= 0.012 && max_row_w_rel <= 0.025, computed in the existing f64 pass at zero extra
 * memory traffic; hasTensor only, zero payload copy). */
static inline bool metal_pt_build_nvfp4_sidecar(const ftq_format &fmt, const uint8_t *payload,
                                                const uint8_t *scales,
                                                std::vector<uint8_t> *out_mb,
                                                std::vector<float> *out_row_scales) {
    const uint8_t pt_kind = ftq_format_pt_kind(&fmt);
    if (pt_kind != FTQ_PT_E2M1_NVFP4_MUL && pt_kind != FTQ_PT_E2M1_NVFP4_DIV) return false;
    const bool is_div = (pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
    const double g = double(fmt.fine_delta);
    const double g_eff = is_div ? (1.0 / g) : g;
    if (!std::isfinite(g_eff) || g_eff <= 0.0) return false;

    const uint32_t rows = fmt.rows;
    const uint32_t cols = fmt.cols;
    uint32_t total_sidecar = 0u;
    if (!metal_pt_sidecar_bytes_per_slot(rows, cols, pt_kind, &total_sidecar)) return false;
    const uint32_t n_sblocks = uint32_t((uint64_t(cols) + 15ull) / 16ull);
    const uint32_t row_bytes = cols >> 1u;

    std::vector<double> eff_bscale;
    std::vector<uint8_t> blk_nonzero;
    try {
        out_mb->assign(size_t(total_sidecar), 0u);
        out_row_scales->assign(rows, 0.0f);
        eff_bscale.assign(n_sblocks, 0.0);
        blk_nonzero.assign(n_sblocks, 0u);
    } catch (const std::bad_alloc &) {
        out_mb->clear();
        out_row_scales->clear();
        return false;
    }
    double total_w2 = 0.0;
    double total_mse = 0.0;
    const double max_row_rel2 = kMetalPtNvfp4MaxRowRelL2 * kMetalPtNvfp4MaxRowRelL2;
    const double max_tensor_rel2 = kMetalPtNvfp4MaxTensorRelL2 * kMetalPtNvfp4MaxTensorRelL2;

    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t *rp = payload + uint64_t(r) * row_bytes;
        const uint8_t *rs = scales + uint64_t(r) * n_sblocks;
        uint8_t *dst_mb = out_mb->data() + size_t(r) * size_t(n_sblocks);

        double row_amax = 0.0;
        double max_bscale = 0.0;
        double row_w2 = 0.0;
        for (uint32_t b = 0u; b < n_sblocks; ++b) {
            const float sb = metal_pt_decode_e4m3(rs[b]);
            const uint32_t c0 = b * 16u;
            const uint32_t c1 = c0 + std::min<uint32_t>(16u, cols - c0);
            bool nz = false;
            if (sb != 0.0f) {
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint8_t byte = rp[c >> 1u];
                    const uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
                    if ((code & 7u) != 0u) {
                        /* Layer-2 F32 reference weight (captures exact F32 rounding & subnormal collapse). */
                        const float wf = metal_pt_nvfp4_dequant_elem(code, rs[b], fmt.fine_delta, is_div);
                        if (!std::isfinite(wf)) {
                            out_mb->clear();
                            out_row_scales->clear();
                            return false;
                        }
                        const double w_ref = double(wf);
                        if (w_ref != 0.0) {
                            nz = true;
                            row_amax = std::fmax(row_amax, std::fabs(w_ref));
                            row_w2 += w_ref * w_ref;
                        }
                    }
                }
            }
            blk_nonzero[b] = nz ? 1u : 0u;
            if (nz) {
                const double ebs = double(sb) * g_eff;
                if (!std::isfinite(ebs)) {
                    out_mb->clear();
                    out_row_scales->clear();
                    return false;
                }
                eff_bscale[b] = ebs;
                max_bscale = std::fmax(max_bscale, ebs);
            } else {
                eff_bscale[b] = 0.0;
            }
        }

        if (row_amax == 0.0) {
            (*out_row_scales)[r] = 0.0f;
            std::memset(dst_mb, 0, n_sblocks);
            continue;
        }

        const double row_step = std::fmax(row_amax / 127.0, max_bscale * 8.0 / 255.0);
        if (!std::isfinite(row_step) || row_step <= 0.0) {
            out_mb->clear();
            out_row_scales->clear();
            return false;
        }

        for (uint32_t b = 0u; b < n_sblocks; ++b) {
            if (!blk_nonzero[b]) {
                dst_mb[b] = 0u;
            } else {
                long long m_ll = std::llround(8.0 * eff_bscale[b] / row_step);
                m_ll = std::clamp<long long>(m_ll, 0LL, 255LL);
                dst_mb[b] = uint8_t(m_ll);
            }
        }

        /* Deterministic ascending-k f64 least-squares refit against normative Layer-2 F32 weights */
        double num = 0.0, den = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t b = c >> 4u;
            if (!blk_nonzero[b]) continue;
            const uint8_t byte = rp[c >> 1u];
            const uint8_t code = (c & 1u) ? (byte >> 4u) : (byte & 0x0Fu);
            const uint32_t prod = uint32_t(kMetalPtE2M1MagX2[code & 7u]) * uint32_t(dst_mb[b]);
            const uint32_t qmag = std::min<uint32_t>((prod + 8u) >> 4u, 127u);
            const int32_t q_i8 = (code & 8u) ? -int32_t(qmag) : int32_t(qmag);
            const double w_ref = double(metal_pt_nvfp4_dequant_elem(code, rs[b], fmt.fine_delta, is_div));
            num += double(q_i8) * w_ref;
            den += double(q_i8) * double(q_i8);
        }
        if (!(den > 0.0)) {
            out_mb->clear();
            out_row_scales->clear();
            return false;
        }
        const double opt_step = num / den;
        const float stored_sc = float(opt_step * 64.0);
        if (!(opt_step > 0.0) || !std::isfinite(stored_sc) || !(stored_sc > 0.0f)) {
            out_mb->clear();
            out_row_scales->clear();
            return false;
        }
        /* Policy C per-row & tensor Frobenius weight-error gate (exact in f64 with zero extra memory pass). */
        const double eff_step = double(stored_sc) / 64.0;
        double row_mse = row_w2 - 2.0 * eff_step * num + eff_step * eff_step * den;
        if (row_mse < 0.0) row_mse = 0.0;
        if (!std::isfinite(row_w2) || !std::isfinite(row_mse) ||
            (row_w2 > 0.0 && row_mse > max_row_rel2 * row_w2)) {
            out_mb->clear();
            out_row_scales->clear();
            return false;
        }
        total_w2 += row_w2;
        total_mse += row_mse;
        (*out_row_scales)[r] = stored_sc;
    }
    if (!std::isfinite(total_w2) || !std::isfinite(total_mse) ||
        (total_w2 > 0.0 && total_mse > max_tensor_rel2 * total_w2)) {
        out_mb->clear();
        out_row_scales->clear();
        return false;
    }
    return true;
}

/* Single-predicate Section 3.4 precision dispatch shared by ftq_op_check and execution. */
enum class MetalPtExecKind : uint8_t {
    F32 = 0,
    Fp16Mma = 1,
    W8A8Exact = 2,
    W8A8Approx = 3,
};

struct MetalPtExecPlan {
    MetalPtExecKind kind = MetalPtExecKind::F32;
    uint32_t selected_path = FTQ_PATH_PASSTHROUGH_F32;
};

static inline ftq_status metal_pt_resolve_plan(uint32_t prec_flags,
                                               bool allow_w8a8_batch,
                                               bool allow_fp16_batch,
                                               bool pt_fp16_safe,
                                               bool fp16_pipe_ok,
                                               bool pt_exact_i8,
                                               bool pt_approx_w8a8,
                                               bool w8a8_pipe_ok,
                                               bool w8a8_k_ok,
                                               MetalPtExecPlan *out_plan) {
    if (!out_plan) return FTQ_ERROR_INVALID_ARG;
    *out_plan = MetalPtExecPlan{};
    ftq_status vst = ftq_internal::validate_exec_and_prec_flags(prec_flags, /*x_is_i8=*/false);
    if (vst != FTQ_OK) return vst;

    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    const bool allow_fp16 = (prec_flags & FTQ_PREC_ALLOW_FP16) != 0u;
    const bool allow_w8a8 = (prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u;
    const bool strict_i8  = (prec_flags & FTQ_PREC_STRICT_I8) != 0u;

    if (exec_mode == FTQ_EXEC_DECODE) {
        out_plan->kind = MetalPtExecKind::F32;
        out_plan->selected_path = FTQ_PATH_PASSTHROUGH_F32;
        return FTQ_OK;
    }

    if (strict_i8) {
        /* STRICT_I8 | ALLOW_W8A8: lossless native INT8 (MXFP4 PT_EXACT_I8) only. */
        if (pt_exact_i8 && w8a8_pipe_ok && w8a8_k_ok) {
            out_plan->kind = MetalPtExecKind::W8A8Exact;
            out_plan->selected_path = FTQ_PATH_PASSTHROUGH_W8A8_MMA;
            return FTQ_OK;
        }
        return FTQ_ERROR_UNSUPPORTED;
    }

    const bool eff_w8a8_batch = (exec_mode == FTQ_EXEC_PREFILL) ? true : allow_w8a8_batch;
    const bool eff_fp16_batch = (exec_mode == FTQ_EXEC_PREFILL) ? true : allow_fp16_batch;

    if (allow_w8a8 && eff_w8a8_batch && w8a8_pipe_ok && w8a8_k_ok) {
        if (pt_exact_i8) {
            out_plan->kind = MetalPtExecKind::W8A8Exact;
            out_plan->selected_path = FTQ_PATH_PASSTHROUGH_W8A8_MMA;
            return FTQ_OK;
        }
        if (pt_approx_w8a8 && kMetalPtEnableNvfp4ApproxW8A8) {
            out_plan->kind = MetalPtExecKind::W8A8Approx;
            out_plan->selected_path = FTQ_PATH_PASSTHROUGH_W8A8_MMA;
            return FTQ_OK;
        }
    }

    /* ALLOW_FP16 is an independent permission bit: ALLOW_W8A8 alone NEVER falls back to FP16. */
    if (allow_fp16 && eff_fp16_batch && pt_fp16_safe && fp16_pipe_ok) {
        out_plan->kind = MetalPtExecKind::Fp16Mma;
        out_plan->selected_path = FTQ_PATH_PASSTHROUGH_FP16_MMA;
        return FTQ_OK;
    }

    out_plan->kind = MetalPtExecKind::F32;
    out_plan->selected_path = FTQ_PATH_PASSTHROUGH_F32;
    return FTQ_OK;
}

} // namespace ftq_metal_internal

#pragma GCC visibility pop

#endif /* FTQ_METAL_PT_HELPERS_HPP */
