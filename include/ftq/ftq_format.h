// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Flexible Trellis Quantization (C11 ABI / FTQ1 Wire Format)
 * Pure In-Process Format, Rate Ladder & Container Inspection Header
 *
 * Zero GPU SDK dependencies. On-disk "FTQ1" wire format constants keep
 * binary compatibility with `.ftq` blobs and GGUF models.
 */

#ifndef FTQ_FORMAT_H
#define FTQ_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_DLL)
#    define FTQ_API __declspec(dllexport)
#  elif defined(FTQ_USING_DLL)
#    define FTQ_API __declspec(dllimport)
#  else
#    define FTQ_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_API __attribute__((visibility("default")))
#  else
#    define FTQ_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Runtime ABI & FTQ1 Wire Constants                                         */
/* ========================================================================= */

#define FTQ_ABI_VERSION              1u
#define FTQ_FORMAT_VERSION           1u
#define FTQ_VERSION_MAJOR            0u
#define FTQ_VERSION_MINOR            1u
#define FTQ_VERSION_PATCH            0u

/* On-disk FTQ1 wire header constants */
#define FTQ1_WIRE_HEADER_SIZE        64u
#define FTQ1_WIRE_FORMAT_SIZE        32u

#define FTQ_TILE_DIM                 16u
#define FTQ_TILE_WEIGHTS             256u
#define FTQ_ROW_TILE_COLS            128u
#define FTQ_TRELLIS_L                16u
#define FTQ_TRELLIS_V                2u
#define FTQ_FIB_HASH                 0x61C88647u
#define FTQ_LUT_MAX_ENTRIES          1024u
#define FTQ_LUT_FIB1024              1024u
#define FTQ_LUT_FIB512               512u
#define FTQ_FWHT_BLOCK               128u

#define FTQ_RATE_Q3_MIN              8u    /* 1.000 bpw */
#define FTQ_RATE_Q3_MAX              64u   /* 8.000 bpw */
#define FTQ_FINE_BITS_MAX            6u

#define FTQ_MAGIC_BYTES              "FTQ1"
#define FTQ_MAGIC_U32                0x31515446u /* little-endian "FTQ1" */

/* ========================================================================= */
/* Status / Error Codes (append-only; existing codes immutable)              */
/* ========================================================================= */

typedef int32_t ftq_status;

#define FTQ_OK                       0
#define FTQ_ERROR_INVALID_ARG       -1
#define FTQ_ERROR_ABI_MISMATCH      -2
#define FTQ_ERROR_BAD_RATE          -3
#define FTQ_ERROR_BAD_SHAPE         -4
#define FTQ_ERROR_BUFFER_TOO_SMALL  -5
#define FTQ_ERROR_BAD_ALIGNMENT     -6
#define FTQ_ERROR_CORRUPT           -7
#define FTQ_ERROR_UNSUPPORTED       -8
#define FTQ_ERROR_OUT_OF_MEMORY     -9
#define FTQ_ERROR_BACKEND           -10
#define FTQ_ERROR_IO                -11
#define FTQ_ERROR_CAPTURE_UNSAFE    -12
#define FTQ_ERROR_SCRATCH_TOO_SMALL -13
#define FTQ_ERROR_STALE_GENERATION  -14
#define FTQ_ERROR_CLASS_MISMATCH    -15

/* ========================================================================= */
/* Wire Format Constants & Flags (fixed-width uint32_t / uint16_t / uint8_t) */
/* ========================================================================= */

#define FTQ_FLAG_ROT_IN_128     (1u << 0)  /* Input-side 128-pt FWHT + signs */
#define FTQ_FLAG_ROT_OUT_128    (1u << 1)  /* Output-side 128-pt FWHT + signs */
#define FTQ_FLAG_ROT_BOTH_128   (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)
#define FTQ_FLAG_VAR_RATE       (1u << 2)  /* Per-tile-row variable rate via row_meta */
#define FTQ_FLAG_CUSTOM_LUT     (1u << 3)  /* Tensor carries an embedded custom LUT */
#define FTQ_FLAG_ROW_TILE       (1u << 4)  /* 1x128 row-independent tiles (forbids ROT_OUT_128 and VAR_RATE) */
#define FTQ_FLAG_PASSTHROUGH    (1u << 5)  /* Native row-major FP4/FP8 pass-through (forbids bits 0..4) */

#define FTQ_HAS_ROW_TILE        1u
#define FTQ_HAS_PASSTHROUGH     1u
#define FTQ_HAS_PACKED_E2M1_LUT 1u

/* LUT storage dtype */
#define FTQ_LUT_INT8_1024       0u
#define FTQ_LUT_INT8_512        1u
#define FTQ_LUT_FP16_1024       2u
#define FTQ_LUT_FP16_512        3u
#define FTQ_LUT_E2M1_1024       4u  /* 1024B packed uint8_t ((b & 0x88)==0): lo=a, hi=b in 0.25*E2M1 [0..1.5] */

#define FTQ_LUT_DEFAULT                    0xFFu
#define FTQ_DEFAULT_REFINE_ITERS           32u
#define FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3   44u
/* Highest rate_q3 that defaults to FTQ_LUT_E2M1_1024 (0 disables the E2M1 default for that layout). */
#define FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3 19u  /* unrotated: 1.000..2.375 bpw */
#define FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3   0u   /* FTQ_FLAG_ROT_IN_128 / FTQ_FLAG_ROT_OUT_128: never */

/* Canonical default built-in LUT kind for (flags, rate_q3):
 * FP16_1024 at >= 5.5 bpw, E2M1_1024 at low rates on the layouts enabled above, else INT8_1024. */
static inline uint8_t ftq_default_lut_kind_for(uint32_t flags, uint16_t rate_q3) {
    if (rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3) return FTQ_LUT_FP16_1024;
    const uint16_t e2m1_max = ((flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) != 0u)
                                  ? (uint16_t)FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3
                                  : (uint16_t)FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3;
    return (rate_q3 >= FTQ_RATE_Q3_MIN && rate_q3 <= e2m1_max) ? FTQ_LUT_E2M1_1024 : FTQ_LUT_INT8_1024;
}

/* Default LUT kind for an unrotated tensor; prefer ftq_default_lut_kind_for() once flags are known. */
static inline uint8_t ftq_default_lut_kind(uint16_t rate_q3) {
    return ftq_default_lut_kind_for(0u, rate_q3);
}

#define FTQ_LUT_ID_CUSTOM          0u
#define FTQ_LUT_ID_GAUSS_FIB       1u
#define FTQ_LUT_ID_E2M1_S150       2u  /* Unrotated-optimized 1024B Packed E2M1 codebook (S150) */
#define FTQ_LUT_ID_E2M1_R165       3u  /* FWHT-128-optimized 1024B Packed E2M1 codebook (R165) */
#define FTQ_LUT_ID_E2M1_P1_ROT     4u  /* FWHT-128 2-opt Nash-polished 1024B Packed E2M1 codebook */
#define FTQ_LUT_ID_E2M1_P1_UNROT   5u  /* Unrotated 2-opt Nash-polished 1024B Packed E2M1 codebook */
#define FTQ_LUT_ID_E2M1_P1_ROT_LO  6u  /* FWHT-128 low-rate (<= 2.25 bpw) 2-opt Nash-polished 1024B Packed E2M1 codebook */
#define FTQ_LUT_VER_CUSTOM         0u
#define FTQ_LUT_VER_V1             1u

static inline uint16_t ftq_default_lut_id(uint8_t lut_kind, uint32_t flags, uint16_t rate_q3) {
    if ((flags & FTQ_FLAG_CUSTOM_LUT) != 0u) return FTQ_LUT_ID_CUSTOM;
    if (lut_kind == FTQ_LUT_E2M1_1024) {
        if ((flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) != 0u) {
            return (rate_q3 > 0u && rate_q3 <= 18u)
                       ? FTQ_LUT_ID_E2M1_P1_ROT_LO
                       : FTQ_LUT_ID_E2M1_P1_ROT;
        }
        return FTQ_LUT_ID_E2M1_P1_UNROT;
    }
    return FTQ_LUT_ID_GAUSS_FIB;
}

/* Scale storage dtype (append-only; trellis continues to allow only FP16/FP32) */
#define FTQ_SCALE_FP16          0u
#define FTQ_SCALE_FP32          1u
#define FTQ_SCALE_E8M0          2u  /* OCP MX v1.0 unsigned 8-bit exponent-only scale: 2^(e - 127), 0xFF = NaN */
#define FTQ_SCALE_FP8_E4M3      3u  /* float8_e4m3fn non-negative block scale [0x00..0x7E] */

/* Pass-through payload kinds (stored in ftq_format.lut_kind when FTQ_FLAG_PASSTHROUGH is set).
 * Disjoint from trellis LUT kinds 0..3; ftq_lut_byte_size() returns 0 for all FTQ_PT_* values. */
#define FTQ_PT_E2M1_MXFP4       0x10u  /* Packed E2M1 (2/B, lo=even), E8M0 scale, block=(1, 32) */
#define FTQ_PT_E2M1_NVFP4_MUL   0x11u  /* Packed E2M1 (2/B, lo=even), FP8_E4M3 scale, block=(1, 16), fine_delta = multiplier s */
#define FTQ_PT_E2M1_NVFP4_DIV   0x12u  /* Packed E2M1 (2/B, lo=even), FP8_E4M3 scale, block=(1, 16), fine_delta = divisor g */
#define FTQ_PT_E4M3_FP8         0x20u  /* float8_e4m3fn (1/B), scale_kind in {FP32, FP16, E8M0} */

/* Encoder quality preset */
#define FTQ_QUALITY_EXACT       0u
#define FTQ_QUALITY_BALANCED    1u
#define FTQ_QUALITY_FAST        2u
#define FTQ_QUALITY_ADAPTIVE_6  0x10006u
#define FTQ_QUALITY_ADAPTIVE_32 0x10020u

static inline uint32_t ftq_quality_adaptive(uint32_t budget) {
    if (budget == 0u) return FTQ_QUALITY_EXACT;
    return (budget >= 2u && budget <= 32u) ? 0x10000u + budget : UINT32_MAX;
}

/* Encoder importance / curvature weighting mode */
#define FTQ_WEIGHT_NONE         0u
#define FTQ_WEIGHT_DIAG         1u
#define FTQ_WEIGHT_LDLQ         2u

/* CPU SIMD feature bits */
#define FTQ_CPU_SCALAR          (1u << 0)
#define FTQ_CPU_NEON            (1u << 1)
#define FTQ_CPU_AVX2            (1u << 2)
#define FTQ_CPU_AVX512          (1u << 3)
#define FTQ_CPU_F16C            (1u << 4)

/* Named rate constants (rate_q3 = bpw * 8; fixed uint16_t #defines, never C enum) */
typedef uint16_t ftq_rate_q3;
#define FTQ_BPW_1_000 ((uint16_t)8u)
#define FTQ_BPW_1_125 ((uint16_t)9u)
#define FTQ_BPW_1_250 ((uint16_t)10u)
#define FTQ_BPW_1_375 ((uint16_t)11u)
#define FTQ_BPW_1_500 ((uint16_t)12u)
#define FTQ_BPW_1_625 ((uint16_t)13u)
#define FTQ_BPW_1_750 ((uint16_t)14u)
#define FTQ_BPW_1_875 ((uint16_t)15u)
#define FTQ_BPW_2_000 ((uint16_t)16u)
#define FTQ_BPW_2_125 ((uint16_t)17u)
#define FTQ_BPW_2_250 ((uint16_t)18u)
#define FTQ_BPW_2_375 ((uint16_t)19u)
#define FTQ_BPW_2_500 ((uint16_t)20u)
#define FTQ_BPW_2_625 ((uint16_t)21u)
#define FTQ_BPW_2_750 ((uint16_t)22u)
#define FTQ_BPW_2_875 ((uint16_t)23u)
#define FTQ_BPW_3_000 ((uint16_t)24u)
#define FTQ_BPW_3_125 ((uint16_t)25u)
#define FTQ_BPW_3_250 ((uint16_t)26u)
#define FTQ_BPW_3_375 ((uint16_t)27u)
#define FTQ_BPW_3_500 ((uint16_t)28u)
#define FTQ_BPW_3_625 ((uint16_t)29u)
#define FTQ_BPW_3_750 ((uint16_t)30u)
#define FTQ_BPW_3_875 ((uint16_t)31u)
#define FTQ_BPW_4_000 ((uint16_t)32u)
#define FTQ_BPW_4_125 ((uint16_t)33u)
#define FTQ_BPW_4_250 ((uint16_t)34u)
#define FTQ_BPW_4_375 ((uint16_t)35u)
#define FTQ_BPW_4_500 ((uint16_t)36u)
#define FTQ_BPW_4_625 ((uint16_t)37u)
#define FTQ_BPW_4_750 ((uint16_t)38u)
#define FTQ_BPW_4_875 ((uint16_t)39u)
#define FTQ_BPW_5_000 ((uint16_t)40u)
#define FTQ_BPW_5_125 ((uint16_t)41u)
#define FTQ_BPW_5_250 ((uint16_t)42u)
#define FTQ_BPW_5_375 ((uint16_t)43u)
#define FTQ_BPW_5_500 ((uint16_t)44u)
#define FTQ_BPW_5_625 ((uint16_t)45u)
#define FTQ_BPW_5_750 ((uint16_t)46u)
#define FTQ_BPW_5_875 ((uint16_t)47u)
#define FTQ_BPW_6_000 ((uint16_t)48u)
#define FTQ_BPW_6_125 ((uint16_t)49u)
#define FTQ_BPW_6_250 ((uint16_t)50u)
#define FTQ_BPW_6_375 ((uint16_t)51u)
#define FTQ_BPW_6_500 ((uint16_t)52u)
#define FTQ_BPW_6_625 ((uint16_t)53u)
#define FTQ_BPW_6_750 ((uint16_t)54u)
#define FTQ_BPW_6_875 ((uint16_t)55u)
#define FTQ_BPW_7_000 ((uint16_t)56u)
#define FTQ_BPW_7_125 ((uint16_t)57u)
#define FTQ_BPW_7_250 ((uint16_t)58u)
#define FTQ_BPW_7_375 ((uint16_t)59u)
#define FTQ_BPW_7_500 ((uint16_t)60u)
#define FTQ_BPW_7_625 ((uint16_t)61u)
#define FTQ_BPW_7_750 ((uint16_t)62u)
#define FTQ_BPW_7_875 ((uint16_t)63u)
#define FTQ_BPW_8_000 ((uint16_t)64u)

/* ========================================================================= */
/* Frozen Core Wire POD Structures                                           */
/* ========================================================================= */

typedef struct ftq_rate_spec {
    uint16_t rate_q3;
    uint8_t  nc;
    uint8_t  fine_bits;
    uint32_t coarse_words;
    uint32_t fine_words;
    uint32_t tile_bytes;
    float    default_delta;
} ftq_rate_spec;

/* Wire format descriptor (32 bytes, FTQ1 layout: struct_size=32, abi_version=1). */
typedef struct ftq_format {
    uint32_t struct_size;     /* FTQ1_WIRE_FORMAT_SIZE (32) */
    uint32_t abi_version;     /* FTQ_ABI_VERSION (1) */
    uint32_t rows;
    uint32_t cols;
    uint32_t flags;
    uint16_t rate_q3;
    uint8_t  lut_kind;
    uint8_t  scale_kind;
    float    fine_delta;
    uint16_t lut_id;
    uint16_t lut_version;
} ftq_format;

typedef struct ftq_row_meta {
    uint64_t byte_offset;
    float    fine_delta;
    uint16_t rate_q3;
    uint8_t  reserved[2];
} ftq_row_meta;

typedef struct ftq_buffer_sizes {
    uint64_t payload_bytes;
    uint64_t scales_bytes;
    uint64_t lut_bytes;
    uint64_t signs_in_bytes;
    uint64_t signs_out_bytes;
    uint64_t row_meta_entries;
    uint32_t padded_rows;
    uint32_t padded_cols;
} ftq_buffer_sizes;

typedef struct ftq_blob_layout {
    ftq_format fmt;
    uint64_t   blob_bytes;
    uint64_t   payload_offset;    uint64_t payload_bytes;
    uint64_t   scales_offset;     uint64_t scales_bytes;
    uint64_t   lut_offset;        uint64_t lut_bytes;
    uint64_t   signs_in_offset;   uint64_t signs_in_bytes;
    uint64_t   signs_out_offset;  uint64_t signs_out_bytes;
    uint64_t   row_meta_offset;   uint64_t row_meta_bytes;
    uint32_t   crc32;
    uint32_t   flags_ext;
} ftq_blob_layout;

/* Host-visible MoE class descriptor (32 bytes, fixed POD). */
typedef struct ftq_moe_class_desc {
    uint32_t struct_size;
    uint32_t rows;
    uint32_t cols;
    uint32_t flags;
    uint16_t rate_q3;
    uint8_t  lut_kind;
    uint8_t  scale_kind;
    uint16_t lut_id;
    uint16_t lut_version;
    uint32_t reserved[2];
} ftq_moe_class_desc;

static inline void ftq_moe_class_desc_init(ftq_moe_class_desc *desc) {
    if (!desc) return;
    desc->struct_size = (uint32_t)sizeof(ftq_moe_class_desc);
    desc->rows = 0u;
    desc->cols = 0u;
    desc->flags = 0u;
    desc->rate_q3 = FTQ_BPW_4_000;
    desc->lut_kind = ftq_default_lut_kind_for(desc->flags, desc->rate_q3);
    desc->scale_kind = FTQ_SCALE_FP16;
    desc->lut_id = ftq_default_lut_id(desc->lut_kind, desc->flags, desc->rate_q3);
    desc->lut_version = FTQ_LUT_VER_V1;
    desc->reserved[0] = 0u;
    desc->reserved[1] = 0u;
}

static inline void ftq_moe_class_desc_init_passthrough(ftq_moe_class_desc *desc,
                                                       uint32_t rows, uint32_t cols,
                                                       uint8_t pt_kind, uint8_t scale_kind,
                                                       uint16_t block_rows, uint16_t block_cols) {
    if (!desc) return;
    desc->struct_size = (uint32_t)sizeof(ftq_moe_class_desc);
    desc->rows = rows;
    desc->cols = cols;
    desc->flags = FTQ_FLAG_PASSTHROUGH;
    desc->rate_q3 = (pt_kind == FTQ_PT_E4M3_FP8) ? (uint16_t)64u : (uint16_t)32u;
    desc->lut_kind = pt_kind;
    desc->scale_kind = scale_kind;
    desc->lut_id = block_rows;
    desc->lut_version = block_cols;
    desc->reserved[0] = 0u;
    desc->reserved[1] = 0u;
}

static inline int ftq_format_is_passthrough(const ftq_format *fmt) {
    return (fmt && (fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u) ? 1 : 0;
}

static inline void ftq_format_resolve_lut(ftq_format *fmt) {
    if (!fmt || ftq_format_is_passthrough(fmt)) return;
    if ((fmt->flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
        fmt->lut_id = FTQ_LUT_ID_CUSTOM;
        fmt->lut_version = FTQ_LUT_VER_CUSTOM;
        return;
    }
    if (fmt->lut_id == FTQ_LUT_ID_CUSTOM) {
        fmt->lut_id = ftq_default_lut_id(fmt->lut_kind, fmt->flags, fmt->rate_q3);
    }
    if (fmt->lut_version == FTQ_LUT_VER_CUSTOM) {
        fmt->lut_version = FTQ_LUT_VER_V1;
    }
}

/* Call after setting fmt->flags and fmt->rate_q3 so ftq_default_lut_id sees final flags/rate. */
static inline void ftq_format_set_lut_kind(ftq_format *fmt, uint8_t lut_kind) {
    if (!fmt || ftq_format_is_passthrough(fmt)) return;
    fmt->lut_kind = lut_kind;
    if ((fmt->flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
        fmt->lut_id = FTQ_LUT_ID_CUSTOM;
        fmt->lut_version = FTQ_LUT_VER_CUSTOM;
    } else {
        fmt->lut_id = ftq_default_lut_id(lut_kind, fmt->flags, fmt->rate_q3);
        fmt->lut_version = FTQ_LUT_VER_V1;
    }
}

/* Replace fmt->flags. A format still on the default LUT (kind and id as ftq_format_init or a previous
 * ftq_format_set_flags left them) follows the default for the new flags; an explicitly chosen lut_kind /
 * lut_id is preserved. Pass-through formats and FTQ_FLAG_PASSTHROUGH are not handled here. */
static inline void ftq_format_set_flags(ftq_format *fmt, uint32_t flags) {
    if (!fmt || ftq_format_is_passthrough(fmt) || (flags & FTQ_FLAG_PASSTHROUGH) != 0u) return;
    const int on_default_kind = fmt->lut_kind == ftq_default_lut_kind_for(fmt->flags, fmt->rate_q3);
    const int on_default_id = fmt->lut_id == FTQ_LUT_ID_CUSTOM ||
                              fmt->lut_id == ftq_default_lut_id(fmt->lut_kind, fmt->flags, fmt->rate_q3);
    fmt->flags = flags;
    if (on_default_kind && on_default_id) fmt->lut_kind = ftq_default_lut_kind_for(flags, fmt->rate_q3);
    if ((flags & FTQ_FLAG_CUSTOM_LUT) != 0u) {
        fmt->lut_id = FTQ_LUT_ID_CUSTOM;
        fmt->lut_version = FTQ_LUT_VER_CUSTOM;
    } else if (on_default_id || (fmt->lut_kind != FTQ_LUT_E2M1_1024 && fmt->lut_id > FTQ_LUT_ID_GAUSS_FIB)) {
        fmt->lut_id = ftq_default_lut_id(fmt->lut_kind, flags, fmt->rate_q3);
        fmt->lut_version = FTQ_LUT_VER_V1;
    }
}

static inline uint8_t ftq_format_pt_kind(const ftq_format *fmt) {
    return ftq_format_is_passthrough(fmt) ? fmt->lut_kind : 0u;
}

static inline uint16_t ftq_format_pt_block_rows(const ftq_format *fmt) {
    return ftq_format_is_passthrough(fmt) ? fmt->lut_id : 0u;
}

static inline uint16_t ftq_format_pt_block_cols(const ftq_format *fmt) {
    return ftq_format_is_passthrough(fmt) ? fmt->lut_version : 0u;
}

static inline float ftq_format_pt_global_scale(const ftq_format *fmt) {
    return ftq_format_is_passthrough(fmt) ? fmt->fine_delta : 0.0f;
}

static inline void ftq_format_init_mxfp4(ftq_format *fmt, uint32_t rows, uint32_t cols) {
    if (!fmt) return;
    fmt->struct_size = FTQ1_WIRE_FORMAT_SIZE;
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = FTQ_FLAG_PASSTHROUGH;
    fmt->rate_q3 = 32u;
    fmt->lut_kind = FTQ_PT_E2M1_MXFP4;
    fmt->scale_kind = FTQ_SCALE_E8M0;
    fmt->fine_delta = 0.0f;
    fmt->lut_id = 1u;
    fmt->lut_version = 32u;
}

static inline void ftq_format_init_nvfp4_mul(ftq_format *fmt, uint32_t rows, uint32_t cols, float global_mul) {
    if (!fmt) return;
    fmt->struct_size = FTQ1_WIRE_FORMAT_SIZE;
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = FTQ_FLAG_PASSTHROUGH;
    fmt->rate_q3 = 32u;
    fmt->lut_kind = FTQ_PT_E2M1_NVFP4_MUL;
    fmt->scale_kind = FTQ_SCALE_FP8_E4M3;
    fmt->fine_delta = global_mul;
    fmt->lut_id = 1u;
    fmt->lut_version = 16u;
}

static inline void ftq_format_init_nvfp4_div(ftq_format *fmt, uint32_t rows, uint32_t cols, float global_div) {
    if (!fmt) return;
    fmt->struct_size = FTQ1_WIRE_FORMAT_SIZE;
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = FTQ_FLAG_PASSTHROUGH;
    fmt->rate_q3 = 32u;
    fmt->lut_kind = FTQ_PT_E2M1_NVFP4_DIV;
    fmt->scale_kind = FTQ_SCALE_FP8_E4M3;
    fmt->fine_delta = global_div;
    fmt->lut_id = 1u;
    fmt->lut_version = 16u;
}

static inline void ftq_format_init_mxfp8(ftq_format *fmt, uint32_t rows, uint32_t cols) {
    if (!fmt) return;
    fmt->struct_size = FTQ1_WIRE_FORMAT_SIZE;
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = FTQ_FLAG_PASSTHROUGH;
    fmt->rate_q3 = 64u;
    fmt->lut_kind = FTQ_PT_E4M3_FP8;
    fmt->scale_kind = FTQ_SCALE_E8M0;
    fmt->fine_delta = 0.0f;
    fmt->lut_id = 1u;
    fmt->lut_version = 32u;
}

static inline void ftq_format_init_fp8(ftq_format *fmt, uint32_t rows, uint32_t cols,
                                       uint8_t scale_kind, uint16_t block_rows, uint16_t block_cols) {
    if (!fmt) return;
    fmt->struct_size = FTQ1_WIRE_FORMAT_SIZE;
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = FTQ_FLAG_PASSTHROUGH;
    fmt->rate_q3 = 64u;
    fmt->lut_kind = FTQ_PT_E4M3_FP8;
    fmt->scale_kind = scale_kind;
    fmt->fine_delta = 0.0f;
    fmt->lut_id = block_rows;
    fmt->lut_version = block_cols;
}

static inline int ftq_moe_class_equal(const ftq_moe_class_desc *a, const ftq_moe_class_desc *b) {
    if (!a || !b) return 0;
    return (a->rows == b->rows && a->cols == b->cols && a->flags == b->flags &&
            a->rate_q3 == b->rate_q3 && a->lut_kind == b->lut_kind &&
            a->scale_kind == b->scale_kind && a->lut_id == b->lut_id &&
            a->lut_version == b->lut_version) ? 1 : 0;
}

/* ========================================================================= */
/* Container Reader & Span / Bundle Inspection                               */
/* ========================================================================= */

typedef ftq_status (*ftq_read_at_fn)(void *ctx, uint64_t offset, void *dst, uint64_t len);

/* Strict bounded container reader (byte_len == 0 means empty/0 bytes, never unlimited). */
typedef struct ftq_reader {
    uint32_t       struct_size; /* sizeof(ftq_reader) */
    uint32_t       reserved;    /* Must be 0 */
    const uint8_t *base;        /* Non-NULL for memory slice; else read_at is used */
    uint64_t       byte_len;    /* Strict upper limit (current tensor or shard span) */
    ftq_read_at_fn read_at;     /* Must read exact `len` bytes or return error */
    void          *read_ctx;
} ftq_reader;

static inline void ftq_reader_init_mem(ftq_reader *r, const void *base, uint64_t byte_len) {
    if (!r) return;
    r->struct_size = (uint32_t)sizeof(ftq_reader);
    r->reserved = 0u;
    r->base = (const uint8_t *)base;
    r->byte_len = byte_len;
    r->read_at = NULL;
    r->read_ctx = NULL;
}

static inline void ftq_reader_init_cb(ftq_reader *r, uint64_t byte_len,
                                      ftq_read_at_fn read_at, void *read_ctx) {
    if (!r) return;
    r->struct_size = (uint32_t)sizeof(ftq_reader);
    r->reserved = 0u;
    r->base = NULL;
    r->byte_len = byte_len;
    r->read_at = read_at;
    r->read_ctx = read_ctx;
}

#define FTQ_INSPECT_DEFAULT                0u
#define FTQ_INSPECT_VERIFY_CRC             (1u << 0)
#define FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE (1u << 1)
#define FTQ_INSPECT_REQUIRE_UNIFORM_CLASS  (1u << 2)

typedef struct ftq_span_info {
    uint32_t           struct_size;
    uint32_t           n_matrices;
    uint32_t           rows;
    uint32_t           cols;
    uint32_t           is_uniform_stride;
    uint32_t           is_uniform_class;
    uint64_t           uniform_stride;
    uint64_t           total_bytes;
    ftq_moe_class_desc common_class;
} ftq_span_info;

static inline void ftq_span_info_init(ftq_span_info *s) {
    if (!s) return;
    uint8_t *p = (uint8_t *)s;
    for (size_t i = 0; i < sizeof(*s); ++i) p[i] = 0u;
    s->struct_size = (uint32_t)sizeof(ftq_span_info);
    ftq_moe_class_desc_init(&s->common_class);
}

typedef struct ftq_part_shape {
    uint32_t rows; /* 0 = accept any valid header rows */
    uint32_t cols; /* 0 = accept any valid header cols */
} ftq_part_shape;

#define FTQ_MAX_BUNDLE_PARTS 8u

typedef struct ftq_bundle_info {
    uint32_t           struct_size;
    uint32_t           n_parts;
    uint32_t           uniform_class_mask;
    uint32_t           reserved;
    uint64_t           total_bytes;
    uint64_t           part_offsets[FTQ_MAX_BUNDLE_PARTS];
    ftq_blob_layout    part_layouts[FTQ_MAX_BUNDLE_PARTS];
    ftq_moe_class_desc part_classes[FTQ_MAX_BUNDLE_PARTS];
} ftq_bundle_info;

static inline void ftq_bundle_info_init(ftq_bundle_info *b) {
    if (!b) return;
    uint8_t *p = (uint8_t *)b;
    for (size_t i = 0; i < sizeof(*b); ++i) p[i] = 0u;
    b->struct_size = (uint32_t)sizeof(ftq_bundle_info);
}

#if defined(__cplusplus)
static_assert(sizeof(ftq_format) == 32u, "ftq_format must remain 32 bytes for FTQ1 wire compatibility");
static_assert(sizeof(ftq_row_meta) == 16u, "ftq_row_meta must be 16 bytes");
static_assert(sizeof(ftq_moe_class_desc) == 32u, "ftq_moe_class_desc must be 32 bytes");
static_assert(sizeof(ftq_reader) == 40u, "ftq_reader must be 40 bytes");
static_assert(sizeof(ftq_part_shape) == 8u, "ftq_part_shape must be 8 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ftq_format) == 32u, "ftq_format must remain 32 bytes for FTQ1 wire compatibility");
_Static_assert(sizeof(ftq_row_meta) == 16u, "ftq_row_meta must be 16 bytes");
_Static_assert(sizeof(ftq_moe_class_desc) == 32u, "ftq_moe_class_desc must be 32 bytes");
_Static_assert(sizeof(ftq_reader) == 40u, "ftq_reader must be 40 bytes");
_Static_assert(sizeof(ftq_part_shape) == 8u, "ftq_part_shape must be 8 bytes");
#endif

/* ========================================================================= */
/* Format, Rate, Validation & Inspection Entry Points                        */
/* ========================================================================= */

FTQ_API uint32_t    ftq_abi_version(void);
FTQ_API const char *ftq_version_string(void);
FTQ_API uint32_t    ftq_cpu_features(void);
FTQ_API const char *ftq_strerror(ftq_status status);

FTQ_API void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3);
FTQ_API ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec);
FTQ_API ftq_status ftq_pt_class_validate(uint32_t rows, uint32_t cols, uint32_t flags,
                                         uint16_t rate_q3, uint8_t pt_kind, uint8_t scale_kind,
                                         uint16_t block_rows, uint16_t block_cols);
FTQ_API ftq_status ftq_format_validate(const ftq_format *fmt);
FTQ_API ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3,
                                    ftq_buffer_sizes *out_sizes);

static inline ftq_status ftq_encode_sizes_upper_bound(const ftq_format *fmt, ftq_buffer_sizes *out_sizes) {
    ftq_status status = ftq_format_validate(fmt);
    if (status != FTQ_OK) return status;
    if (!out_sizes) return FTQ_ERROR_INVALID_ARG;
    if ((fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return ftq_encode_sizes(fmt, NULL, out_sizes);
    }
    ftq_format worst = *fmt;
    if (worst.flags & FTQ_FLAG_VAR_RATE) worst.rate_q3 = FTQ_RATE_Q3_MAX;
    return ftq_encode_sizes(&worst, NULL, out_sizes);
}

FTQ_API ftq_status ftq_blob_parse_header(const uint8_t hdr64[64], uint64_t blob_bytes,
                                         ftq_blob_layout *out);
FTQ_API ftq_status ftq_blob_parse_header_bounded(const void *hdr64, uint64_t max_bytes,
                                                 ftq_blob_layout *out);
FTQ_API ftq_status ftq_moe_class_desc_from_header(const uint8_t hdr64[64], ftq_moe_class_desc *out_desc);

/* Container-agnostic bounded blob, span, and bundle inspection */
FTQ_API ftq_status ftq_inspect_blob(
    const ftq_reader *reader, uint64_t base_offset, uint32_t inspect_flags,
    ftq_blob_layout *out_layout, uint8_t out_hdr64[64]);

FTQ_API ftq_status ftq_inspect_span(
    const ftq_reader *reader, uint64_t base_offset,
    uint32_t n_matrices, uint32_t expected_rows, uint32_t expected_cols,
    uint64_t fixed_stride_bytes, uint32_t inspect_flags,
    ftq_span_info *out_info,
    uint64_t *out_offsets, uint64_t offsets_cap_bytes,
    uint8_t *out_hdrs64, uint64_t hdrs_cap_bytes);

FTQ_API ftq_status ftq_inspect_bundle(
    const ftq_reader *reader, uint64_t base_offset,
    uint32_t n_parts, const ftq_part_shape *expected_shapes,
    uint32_t require_same_class_mask, uint32_t inspect_flags,
    ftq_bundle_info *out_info,
    uint8_t *out_hdrs64, uint64_t hdrs_cap_bytes);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_FORMAT_H */
