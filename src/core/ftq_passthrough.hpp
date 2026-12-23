// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_PASSTHROUGH_HPP
#define FTQ_PASSTHROUGH_HPP

#include "ftq_internal.hpp"
#include <cstdint>

namespace ftq_internal {

/* ---------- Lookup Tables (total: invalid codes map to +0.0f) ---------- */

extern const float    kPtE2M1F32[16];
extern const uint8_t  kPtE2M1MagX2[8];
extern const uint32_t kPtE4M3ToF32Bits[256];
extern const float    kPtE4M3ToF32[256];
extern const uint16_t kPtE4M3ToF16Bits[256];

/* ---------- Scalar Element Decoders ---------- */

static inline float pt_decode_e8m0(uint8_t e) {
    uint32_t bits;
    if (e == 0u) {
        bits = 0x00400000u; /* 2^-127 (IEEE F32 subnormal) */
    } else if (e == 0xFFu) {
        bits = 0x00000000u; /* OCP NaN -> +0.0f in total decoder */
    } else {
        bits = uint32_t(e) << 23; /* 2^(e - 127) */
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float pt_decode_e4m3(uint8_t b) {
    return kPtE4M3ToF32[b];
}

static inline uint16_t pt_decode_e4m3_f16_bits(uint8_t b) {
    return kPtE4M3ToF16Bits[b];
}

static inline float pt_decode_e2m1(uint8_t nibble) {
    return kPtE2M1F32[nibble & 0x0Fu];
}

/* Safe block-end calculation without 32-bit wraparound for any c0 < cols and block_size >= 1. */
static inline uint32_t pt_block_end(uint32_t c0, uint32_t block_size, uint32_t cols) {
    if (c0 >= cols) return cols;
    const uint32_t rem = cols - c0;
    return c0 + ((rem < block_size) ? rem : block_size);
}

/* Total NVFP4 E4M3FN block scale decoder: invalid codes (>= 0x7F) map deterministically to +0.0f. */
static inline float pt_decode_nvfp4_scale(uint8_t s) {
    return (s >= 0x7Fu) ? 0.0f : kPtE4M3ToF32[s];
}

/* Normative Layer-2 NVFP4 element decode: strict left-to-right IEEE F32. */
static inline float pt_nvfp4_dequant_elem(uint8_t code, uint8_t scale_e4m3,
                                          float global_scale, bool is_div) {
    const float w = kPtE2M1F32[code & 0x0Fu];
    const float bs = pt_decode_nvfp4_scale(scale_e4m3);
    const float scaled = w * bs;
    return is_div ? (scaled / global_scale) : (scaled * global_scale);
}

static inline void pt_effective_block_dims(const ftq_format &fmt,
                                           uint32_t *out_br, uint32_t *out_bc) {
    const uint32_t br = fmt.lut_id;      /* 0 -> full rows */
    const uint32_t bc = fmt.lut_version; /* 0 -> full cols */
    if (out_br) *out_br = (br == 0u) ? fmt.rows : br;
    if (out_bc) *out_bc = (bc == 0u) ? fmt.cols : bc;
}

static inline uint32_t pt_scale_cols(const ftq_format &fmt) {
    uint32_t bc = 0u;
    pt_effective_block_dims(fmt, nullptr, &bc);
    if (bc == 0u) return 0u;
    return (uint32_t)(((uint64_t)fmt.cols + bc - 1u) / bc);
}

static inline uint32_t pt_scale_rows(const ftq_format &fmt) {
    uint32_t br = 0u;
    pt_effective_block_dims(fmt, &br, nullptr);
    if (br == 0u) return 0u;
    return (uint32_t)(((uint64_t)fmt.rows + br - 1u) / br);
}

/* ---------- Tiered Validation & Safety Predicates ---------- */

/* O(scales) content validation: rejects E8M0 0xFF, NVFP4 >= 0x7F, non-finite/negative FP16/FP32. */
ftq_status pt_validate_scales(const ftq_format &fmt, const void *scales, uint64_t scales_bytes);

/* O(R * C) FP8 payload NaN scan: rejects 0x7F and 0xFF with FTQ_ERROR_CORRUPT. */
ftq_status pt_validate_fp8_payload_nan(const ftq_format &fmt, const uint8_t *payload, uint64_t payload_bytes);

/* Bind-time FP16 safety predicate (true for MXFP4 and validated FP8;
 * for NVFP4, checks every folded block scale is finite and non-zero for non-zero inputs). */
bool pt_fp16_safe(const ftq_tensor *t);

/* True iff Layer-6 ftq_decode(FTQ_DTYPE_I8) succeeds on [row_begin, row_end) without non-finite Layer-2 values. */
bool pt_decode_i8_safe_range(const ftq_tensor *t, uint32_t row_begin, uint32_t row_end);
bool pt_decode_i8_safe(const ftq_tensor *t);

/* Shared range-aware decode validator used by both ftq_op_check and pt_decode_cpu. */
ftq_status pt_validate_decode_op(const ftq_tensor *t, const ftq_decode_op *op,
                                 uint32_t *out_r0, uint32_t *out_r1);

/* Shared absmax INT8 row quantizer with tiny-amax (2^-149) exact significand extraction
 * and non-finite rejection (FTQ_ERROR_UNSUPPORTED). */
ftq_status pt_sym_i8_row_scale_and_quant(const float *w_row, uint32_t cols,
                                         int8_t *dst_q8, float *out_scale);

/* Single-predicate precision dispatch rule shared by ftq_op_check and execution. */
enum class PtExecPath : uint8_t {
    F32 = 0,
    Fp16 = 1,
    ExactI8 = 2,
};

ftq_status pt_resolve_prec(uint32_t prec_flags, bool is_cpu,
                           bool fp16_safe, bool exact_i8,
                           PtExecPath *out_path);

/* Check whether an MXFP4 row qualifies for exact-I8 Layer-6 decode (e_max <= 254, d <= 6). */
bool pt_mxfp4_row_exact_i8(const uint8_t *row_payload, uint32_t cols,
                           const uint8_t *row_scales, uint32_t n_sblocks,
                           int *out_emax, bool *out_all_zero);

/* Compute FTQ_WEIGHT_CAP_* bitmask for a validated CPU pass-through tensor. */
uint32_t pt_compute_weight_caps(const ftq_tensor *t);

/* ---------- Row & Tensor Compute Kernels (Scalar + NEON) ---------- */

void pt_decode_row_f32(const ftq_tensor *t, uint32_t row, float *dst);
void pt_decode_row_f16(const ftq_tensor *t, uint32_t row, uint16_t *dst);
ftq_status pt_decode_row_i8(const ftq_tensor *t, uint32_t row,
                            int8_t *dst_q8, float *out_scale);

ftq_status pt_gemv_f32_range(const ftq_tensor *t, const float *x, float *y_out,
                             uint32_t row_begin, uint32_t row_end,
                             const ftq_exec *exec);

ftq_status pt_decode_cpu(const ftq_tensor *t, const ftq_decode_op *op,
                         const ftq_exec *exec, bool validate_tensor);

ftq_status pt_get_rows_cpu(const ftq_tensor *t, const ftq_get_rows_op *op,
                           const ftq_exec *exec, bool validate_tensor);

} // namespace ftq_internal

#endif /* FTQ_PASSTHROUGH_HPP */
