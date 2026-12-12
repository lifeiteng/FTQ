// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Flexible Trellis Quantization (v1.0)
 * Public C11 ABI Header
 *
 * Copyright (c) 2026 Feiteng Li
 * Dual-licensed under GNU AGPL-3.0-only (with NOTICE) or Commercial License.
 * See LICENSE, NOTICE, and LICENSING.md.
 *
 * Architecture summary:
 *   - 16x16 weight tiles (256 weights/tile), row-major tiles, row-major weights inside tile.
 *   - V = 2 weights/step (128 pairs/tile), L = 16-bit tail-biting ring (mod 16*nc) MSB-first trellis.
 *     Zero start-boundary penalty, branch-free GPU/SIMD decode (prev = tile[(r-1)&15] at nc==32).
 *   - Single-load 2D Fibonacci-Quadrant Folded Emitter (1 mul + 1 32-bit half2 load + 1 sign XOR):
 *       uint32_t h = (uint32_t)state * 0x61C88647u;
 *       uint32_t v = lut_half2[(h >> shift) & mask] ^ (h & 0x80008000u);
 *     Four symmetric built-in Gaussian pair codebooks (explicitly versioned by lut_id + lut_version):
 *       * FTQ_LUT_INT8_1024 (default < 5.500 bpw, 2 KB) / FTQ_LUT_INT8_512 (1 KB): exact INT8 grid [0..127] * 2^-6
 *       * FTQ_LUT_FP16_1024 (default >= 5.500 bpw, 4 KB) / FTQ_LUT_FP16_512 (2 KB): closed-form FP16 Gaussian quantile LUT
 *   - Unified split-trellis rate ladder covering 1.000 to 8.000 bpw in exact 0.125 bpw steps
 *     (rate_q3 = 8..64, where bpw = rate_q3 / 8.0):
 *       * 1.000..2.875 bpw: pure trellis (nc = 16..46, fine_bits = 0)
 *       * 3.000..8.000 bpw: coarse trellis (nc = 32..46) + f in 1..6 plane-major coalesced fine bits
 *     Every tile is exactly 4 * rate_q3 bytes (32-bit word aligned, zero padding).
 *   - Optional FWHT-128 Hadamard rotation (input, output, or both sides) with explicit sign bits.
 *   - Optional curvature / importance weighting (imatrix / Hessian diagonal / block-LDLQ) and
 *     custom per-tensor empirical quantile half2 LUTs for unrotated heavy-tail weights.
 *   - Static-rate and per-tile-row variable-rate modes.
 *   - Caller-owned workspace & pluggable parallel_for callback.
 */

#ifndef FTQ_H
#define FTQ_H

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
/* Constants & Version                                                       */
/* ========================================================================= */

#define FTQ_ABI_VERSION      1u
#define FTQ_FORMAT_VERSION   1u
#define FTQ_VERSION_MAJOR    1u
#define FTQ_VERSION_MINOR    0u
#define FTQ_VERSION_PATCH    0u

#define FTQ_TILE_DIM         16u
#define FTQ_TILE_WEIGHTS     256u
#define FTQ_TRELLIS_L        16u
#define FTQ_TRELLIS_V        2u
#define FTQ_FIB_HASH         0x61C88647u
#define FTQ_LUT_MAX_ENTRIES  1024u
#define FTQ_LUT_FIB1024      1024u
#define FTQ_LUT_FIB512       512u
#define FTQ_FWHT_BLOCK       128u

#define FTQ_RATE_Q3_MIN      8u    /* 1.000 bpw */
#define FTQ_RATE_Q3_MAX      64u   /* 8.000 bpw */
#define FTQ_FINE_BITS_MAX    6u

#define FTQ_MAGIC_BYTES      "FTQ1"
#define FTQ_MAGIC_U32        0x31515446u /* little-endian "FTQ1" */

/* ========================================================================= */
/* Status / Error Codes                                                      */
/* ========================================================================= */

typedef int32_t ftq_status;

#define FTQ_OK                   0
#define FTQ_E_INVALID_ARG       -1
#define FTQ_E_ABI_MISMATCH      -2
#define FTQ_E_BAD_RATE          -3
#define FTQ_E_BAD_SHAPE         -4
#define FTQ_E_BUFFER_TOO_SMALL  -5
#define FTQ_E_BAD_ALIGNMENT     -6
#define FTQ_E_CORRUPT           -7
#define FTQ_E_UNSUPPORTED       -8
#define FTQ_E_OUT_OF_MEMORY     -9
#define FTQ_E_BACKEND           -10

/* ========================================================================= */
/* Enumerations & Flags                                                      */
/* ========================================================================= */

/* Format flags (bitmask in ftq_format.flags) */
#define FTQ_F_ROT_IN_128     (1u << 0)  /* Input-side 128-pt FWHT + signs */
#define FTQ_F_ROT_OUT_128    (1u << 1)  /* Output-side 128-pt FWHT + signs */
#define FTQ_F_ROT_BOTH_128   (FTQ_F_ROT_IN_128 | FTQ_F_ROT_OUT_128)
#define FTQ_F_VAR_RATE       (1u << 2)  /* Per-tile-row variable rate via row_meta */
#define FTQ_F_CUSTOM_LUT     (1u << 3)  /* Tensor carries a custom LUT (size per ftq_lut_byte_size(lut_kind)) */

/* LUT storage dtype (positive-quadrant magnitude pairs, signs folded via hash XOR 0x80008000u).
 * INT8 kinds store exact integer magnitudes in [0, 127]; decoded values are q_i8 * (1/64) in
 * normalized coordinates so IEEE FP16 conversion is lossless and coarse-only dequant_i8 uses
 * exact integer LUT codes without per-row absmax requantization. */
#define FTQ_LUT_INT8_1024    0u  /* 1024 x int8[2] (2048 bytes) - default for < 5.5 bpw: exact INT8 grid for W8A8 Prefill + lossless half2 Decode */
#define FTQ_LUT_INT8_512     1u  /*  512 x int8[2] (1024 bytes) - compact 1 KB exact INT8 grid */
#define FTQ_LUT_FP16_1024    2u  /* 1024 x half2   (4096 bytes) - default for >= 5.5 bpw (rate_q3 >= 44): high-precision FP16 grid */
#define FTQ_LUT_FP16_512     3u  /*  512 x half2   (2048 bytes) - compact 2 KB FP16 grid */

#define FTQ_LUT_DEFAULT                    0xFFu /* sentinel for C++/Python/Rust wrappers -> ftq_default_lut_kind(rate_q3) */
#define FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 44u /* >= 5.500 bpw defaults to FTQ_LUT_FP16_1024 */

static inline uint8_t ftq_default_lut_kind(uint16_t rate_q3) {
    return (rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3) ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024;
}

/* Explicit codebook provenance (lut_id + lut_version in ftq_format and 64B .ftq header).
 * Built-in codebooks are always identified explicitly by (lut_kind, lut_id, lut_version) in the header
 * (zero blob table overhead) while ftq_tensor.lut always points to the resolved non-NULL table in memory.
 * Custom / empirical / learned codebooks use lut_id = FTQ_LUT_ID_CUSTOM, lut_version = 0, FTQ_F_CUSTOM_LUT,
 * and embed their table bytes in the .ftq [lut] section. */
#define FTQ_LUT_ID_CUSTOM    0u  /* Embedded custom / empirical / learned LUT (requires FTQ_F_CUSTOM_LUT) */
#define FTQ_LUT_ID_GAUSS_FIB 1u  /* Built-in closed-form Gaussian golden-ratio positive-quadrant pair codebook */

#define FTQ_LUT_VER_CUSTOM   0u  /* Required lut_version when lut_id == FTQ_LUT_ID_CUSTOM */
#define FTQ_LUT_VER_V1       1u  /* Revision 1 of FTQ_LUT_ID_GAUSS_FIB (immutable for backward compatibility) */

/* Scale storage dtype */
#define FTQ_SCALE_FP16       0u  /* 1 x IEEE binary16 per row (default) */
#define FTQ_SCALE_FP32       1u  /* 1 x float per row */

/* Encoder quality preset */
#define FTQ_QUALITY_EXACT    0u  /* 2-pass full-65,536-state tail-biting Viterbi (highest accuracy, default) */
#define FTQ_QUALITY_BALANCED 1u  /* 2-pass beam-2048 tail-biting Viterbi (~8x faster encode, ~0.02 dB delta) */
#define FTQ_QUALITY_FAST     2u  /* 2-pass beam-512 tail-biting Viterbi (~25x faster encode, ~0.06 dB delta) */

/* Encoder importance / curvature weighting mode */
#define FTQ_WEIGHT_NONE      0u  /* Uniform MSE */
#define FTQ_WEIGHT_DIAG      1u  /* Per-input-column importance / Hessian diagonal: float[cols] */
#define FTQ_WEIGHT_LDLQ      2u  /* Dense Hessian [cols x cols] row-major for block-LDLQ + LDL diag */

/* Workspace op selector */
#define FTQ_OP_ENCODE        0u
#define FTQ_OP_DECODE        1u
#define FTQ_OP_GEMV          2u

/* Decode / dequantization behavior flags */
#define FTQ_DECODE_DEFAULT       0u         /* Logical [rows, cols]; unrotated for f32/f16, stored/rotated domain for dequant_i8 */
#define FTQ_DECODE_KEEP_ROTATED  (1u << 0)  /* Skip inverse FWHT (stay in stored rotated domain; implicit for dequant_i8) */
#define FTQ_DECODE_PADDED        (1u << 1)  /* Output full [padded_rows, padded_cols] stored matrix (for rotated prefill GEMM) */

/* CPU SIMD feature bits */
#define FTQ_CPU_SCALAR       (1u << 0)
#define FTQ_CPU_NEON         (1u << 1)
#define FTQ_CPU_AVX2         (1u << 2)
#define FTQ_CPU_AVX512       (1u << 3)
#define FTQ_CPU_F16C         (1u << 4)

/* Named rate constants (rate_q3 = bpw * 8) */
typedef enum ftq_rate_q3 {
    FTQ_BPW_1_000 = 8,
    FTQ_BPW_1_125 = 9,
    FTQ_BPW_1_250 = 10,
    FTQ_BPW_1_375 = 11,
    FTQ_BPW_1_500 = 12,
    FTQ_BPW_1_625 = 13,
    FTQ_BPW_1_750 = 14,
    FTQ_BPW_1_875 = 15,
    FTQ_BPW_2_000 = 16,
    FTQ_BPW_2_125 = 17,
    FTQ_BPW_2_250 = 18,
    FTQ_BPW_2_375 = 19,
    FTQ_BPW_2_500 = 20,
    FTQ_BPW_2_625 = 21,
    FTQ_BPW_2_750 = 22,
    FTQ_BPW_2_875 = 23,
    FTQ_BPW_3_000 = 24,
    FTQ_BPW_3_125 = 25,
    FTQ_BPW_3_250 = 26,
    FTQ_BPW_3_375 = 27,
    FTQ_BPW_3_500 = 28,
    FTQ_BPW_3_625 = 29,
    FTQ_BPW_3_750 = 30,
    FTQ_BPW_3_875 = 31,
    FTQ_BPW_4_000 = 32,
    FTQ_BPW_4_125 = 33,
    FTQ_BPW_4_250 = 34,
    FTQ_BPW_4_375 = 35,
    FTQ_BPW_4_500 = 36,
    FTQ_BPW_4_625 = 37,
    FTQ_BPW_4_750 = 38,
    FTQ_BPW_4_875 = 39,
    FTQ_BPW_5_000 = 40,
    FTQ_BPW_5_125 = 41,
    FTQ_BPW_5_250 = 42,
    FTQ_BPW_5_375 = 43,
    FTQ_BPW_5_500 = 44,
    FTQ_BPW_5_625 = 45,
    FTQ_BPW_5_750 = 46,
    FTQ_BPW_5_875 = 47,
    FTQ_BPW_6_000 = 48,
    FTQ_BPW_6_125 = 49,
    FTQ_BPW_6_250 = 50,
    FTQ_BPW_6_375 = 51,
    FTQ_BPW_6_500 = 52,
    FTQ_BPW_6_625 = 53,
    FTQ_BPW_6_750 = 54,
    FTQ_BPW_6_875 = 55,
    FTQ_BPW_7_000 = 56,
    FTQ_BPW_7_125 = 57,
    FTQ_BPW_7_250 = 58,
    FTQ_BPW_7_375 = 59,
    FTQ_BPW_7_500 = 60,
    FTQ_BPW_7_625 = 61,
    FTQ_BPW_7_750 = 62,
    FTQ_BPW_7_875 = 63,
    FTQ_BPW_8_000 = 64
} ftq_rate_q3;

/* ========================================================================= */
/* Core POD Structures (Fixed C11 Layout for Zero-Overhead FFI)              */
/* ========================================================================= */

/* Rate decomposition returned by ftq_rate_info() */
typedef struct ftq_rate_spec {
    uint16_t rate_q3;         /* 8..64 (bpw = rate_q3 / 8.0) */
    uint8_t  nc;              /* Coarse trellis rate parameter: 16..46 even (coarse bpw = nc / 16.0) */
    uint8_t  fine_bits;       /* Uncoded fine bits per weight: 0..6 */
    uint32_t coarse_words;    /* Coarse uint32 words per 16x16 tile (= nc / 2) */
    uint32_t fine_words;      /* Fine uint32 words per 16x16 tile (= 8 * fine_bits) */
    uint32_t tile_bytes;      /* Total bytes per 16x16 tile (= 4 * rate_q3) */
    float    default_delta;   /* Default fine step in unit-RMS codebook coordinates */
} ftq_rate_spec;

/* Tensor format descriptor (32 bytes, fixed POD) */
typedef struct ftq_format {
    uint32_t struct_size;     /* Must equal sizeof(ftq_format) */
    uint32_t abi_version;     /* Must equal FTQ_ABI_VERSION */
    uint32_t rows;            /* Logical output features (N) */
    uint32_t cols;            /* Logical input features (K) */
    uint32_t flags;           /* FTQ_F_* bitmask */
    uint16_t rate_q3;         /* Static rate_q3 (8..64), or mean target if FTQ_F_VAR_RATE */
    uint8_t  lut_kind;        /* FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_FP16_1024, or FTQ_LUT_FP16_512 */
    uint8_t  scale_kind;      /* FTQ_SCALE_FP16 or FTQ_SCALE_FP32 */
    float    fine_delta;      /* Static fine step (0.0f = canonical default; ignored when FTQ_F_VAR_RATE uses row_meta[tr].fine_delta) */
    uint16_t lut_id;          /* Explicit codebook ID: FTQ_LUT_ID_GAUSS_FIB (1) or FTQ_LUT_ID_CUSTOM (0) */
    uint16_t lut_version;     /* Explicit codebook revision: FTQ_LUT_VER_V1 (1) for built-in, 0 for custom */
} ftq_format;

/* Per-tile-row metadata (16 bytes, fixed POD).
 * Required for FTQ_F_VAR_RATE (num_tile_rows entries); ignored when FTQ_F_VAR_RATE is unset. */
typedef struct ftq_row_meta {
    uint64_t byte_offset;     /* Byte offset into payload for this tile-row's tiles */
    float    fine_delta;      /* Fine step for this tile-row (0.0f = canonical default when fine_bits > 0, or 0.0f when fine_bits == 0) */
    uint16_t rate_q3;         /* Exact rate_q3 (8..64) for this tile-row */
    uint8_t  reserved[2];     /* Must be 0 */
} ftq_row_meta;

/* Borrowed read-only view of an encoded FTQ tensor (caller owns all memory). */
typedef struct ftq_tensor {
    ftq_format          fmt;
    const uint8_t      *payload;        /* Packed tile bytes (aligned >= 4 bytes) */
    uint64_t            payload_bytes;  /* Byte length of payload */
    const void         *scales;         /* padded_rows entries of FP16 or FP32 */
    uint64_t            scales_bytes;   /* Byte length of scales */
    const void         *lut;            /* Non-NULL active LUT: resolved built-in pointer (ftq_builtin_lut_resolve) or custom LUT buffer */
    const uint8_t      *signs_in;       /* Packed bit signs (padded_cols / 8 bytes), if ROT_IN_128 */
    const uint8_t      *signs_out;      /* Packed bit signs (padded_rows / 8 bytes), if ROT_OUT_128 */
    const ftq_row_meta *row_meta;       /* num_tile_rows entries when FTQ_F_VAR_RATE is set (ignored for static rate; may be NULL) */
} ftq_tensor;

/* ========================================================================= */
/* Execution Context & Caller-Controlled Threading                           */
/* ========================================================================= */

typedef void (*ftq_task_fn)(void *task_ctx, uint32_t begin, uint32_t end, uint32_t worker_id);
typedef void (*ftq_parallel_for_fn)(void *pfor_ctx, ftq_task_fn fn, void *task_ctx, uint32_t n_items);

typedef struct ftq_exec {
    void               *ws;          /* Caller-owned scratch buffer (may be NULL if ws_bytes == 0) */
    size_t              ws_bytes;    /* Size of ws in bytes */
    ftq_parallel_for_fn pfor;        /* NULL = serial on calling thread */
    void               *pfor_ctx;    /* Opaque context passed to pfor */
    uint32_t            n_workers;   /* Max worker_id + 1 that pfor may pass (>= 1) */
} ftq_exec;

typedef struct ftq_pool ftq_pool;

FTQ_API ftq_status ftq_pool_create(uint32_t n_threads, ftq_pool **out_pool);
FTQ_API void       ftq_pool_destroy(ftq_pool *pool);
FTQ_API void       ftq_pool_parallel_for(void *pool, ftq_task_fn fn, void *task_ctx, uint32_t n_items);

/* ========================================================================= */
/* Encoder Options & Output Buffers                                          */
/* ========================================================================= */

typedef struct ftq_encode_opts {
    uint32_t        struct_size;       /* Must equal sizeof(ftq_encode_opts) */
    uint32_t        quality;           /* FTQ_QUALITY_* */
    uint32_t        weight_kind;       /* FTQ_WEIGHT_* */
    uint32_t        fit_custom_lut;    /* Non-zero: fit per-tensor empirical quantile LUT (sets FTQ_F_CUSTOM_LUT) */
    const float    *weights_imp;       /* Importance / Hessian per weight_kind, or NULL */
    const uint16_t *row_rates_q3;      /* Optional per-tile-row rate_q3[num_tile_rows] for VAR_RATE */
    uint64_t        sign_seed;         /* Deterministic seed for FWHT sign generation (if signs not pre-supplied) */
    uint32_t        refine_iters;      /* Alternating scale/delta refinement passes (0 = auto: 2) */
    uint32_t        reserved;          /* Must be 0 */
} ftq_encode_opts;

typedef struct ftq_encode_out {
    uint8_t      *payload;             /* Caller-allocated output buffer */
    uint64_t      payload_cap;
    uint64_t      payload_bytes;       /* Out: bytes written */
    void         *scales;              /* Caller-allocated scales buffer */
    uint64_t      scales_cap;
    uint64_t      scales_bytes;        /* Out: bytes written */
    void         *lut_out;             /* Optional: buffer of ftq_lut_byte_size(fmt->lut_kind) bytes if fit_custom_lut != 0 */
    uint64_t      lut_cap;
    uint8_t      *signs_in;            /* Caller-allocated if FTQ_F_ROT_IN_128 */
    uint64_t      signs_in_cap;
    uint8_t      *signs_out;           /* Caller-allocated if FTQ_F_ROT_OUT_128 */
    uint64_t      signs_out_cap;
    ftq_row_meta *row_meta;            /* Caller-allocated if FTQ_F_VAR_RATE */
    uint64_t      row_meta_cap;        /* Capacity in number of ftq_row_meta entries */
    float         fitted_fine_delta;   /* Out: optimal tensor fine_delta (copy into fmt.fine_delta) */
} ftq_encode_out;

/* Required buffer sizes returned by ftq_encode_sizes() */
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

/* ========================================================================= */
/* Introspection, Validation & Helper Functions                              */
/* ========================================================================= */

FTQ_API uint32_t    ftq_abi_version(void);
FTQ_API const char *ftq_version_string(void);
FTQ_API uint32_t    ftq_cpu_features(void);
FTQ_API const char *ftq_strerror(ftq_status status);

/* Fill default ftq_format / ftq_encode_opts with struct_size and abi_version set. */
FTQ_API void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3);
FTQ_API void ftq_encode_opts_init(ftq_encode_opts *opts);

/* Decompose a rate_q3 (8..64) into (nc, fine_bits, tile_bytes, default_delta). */
FTQ_API ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec);

/* Validate format & untrusted tensor bounds before decoding. */
FTQ_API ftq_status ftq_format_validate(const ftq_format *fmt);
FTQ_API ftq_status ftq_tensor_validate(const ftq_tensor *tensor);

/* Query exact buffer sizes required for encoding / storing a tensor.
 * For FTQ_F_VAR_RATE, pass row_rates_q3[num_tile_rows] (or NULL for upper bound using fmt->rate_q3). */
FTQ_API ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3,
                                    ftq_buffer_sizes *out_sizes);

/* Query caller-owned scratch workspace bytes & alignment for op in FTQ_OP_*. */
FTQ_API ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt,
                                      const ftq_encode_opts *opts, uint32_t n_workers,
                                      size_t *out_bytes, size_t *out_align);

/* Access built-in canonical positive-quadrant pair LUTs:
 *   - ftq_builtin_lut_int8_1024(): 1024 x int8[2] (2048 bytes), exact INT8 Gaussian quantile [0..127]
 *   - ftq_builtin_lut_int8_512():   512 x int8[2] (1024 bytes), compact INT8 Gaussian quantile [0..127]
 *   - ftq_builtin_lut_fp16_1024(): 1024 x half2   (4096 bytes), closed-form FP16 Gaussian quantile
 *   - ftq_builtin_lut_fp16_512():   512 x half2   (2048 bytes), compact FP16 Gaussian quantile
 *   - ftq_builtin_lut_int8_scale(): dyadic scale factor 1/64 (0.015625f) mapping int8 codes to FP16/FP32
 */
FTQ_API const int8_t   *ftq_builtin_lut_int8_1024(void);
FTQ_API const int8_t   *ftq_builtin_lut_int8_512(void);
FTQ_API const uint16_t *ftq_builtin_lut_fp16_1024(void);
FTQ_API const uint16_t *ftq_builtin_lut_fp16_512(void);
FTQ_API const void     *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version);
FTQ_API float           ftq_builtin_lut_int8_scale(void); /* 1.0f / 64.0f (exact dyadic) */
FTQ_API size_t          ftq_lut_byte_size(uint8_t lut_kind);

/* ========================================================================= */
/* Encode / Decode / GEMV / Transform APIs                                   */
/* ========================================================================= */

/* Encode a 2D weight matrix W[rows, cols] (row_stride_bytes >= cols * sizeof(float)). */
FTQ_API ftq_status ftq_encode_f32(const ftq_format *fmt, const ftq_encode_opts *opts,
                                  const float *src, ptrdiff_t src_row_stride_bytes,
                                  ftq_encode_out *out, const ftq_exec *exec);

/* Decode tile rows [tile_row_begin, tile_row_end) to float32 [rows, cols].
 * Pass tile_row_begin=0, tile_row_end=0 to decode the full tensor.
 * Bit-exact across Scalar / NEON / AVX2 / AVX-512 / Metal / CUDA (for KEEP_ROTATED). */
FTQ_API ftq_status ftq_decode_f32(const ftq_tensor *tensor,
                                  uint32_t tile_row_begin, uint32_t tile_row_end,
                                  float *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec);

/* Decode to IEEE binary16 (uint16_t) in rotated or unrotated domain. */
FTQ_API ftq_status ftq_decode_f16(const ftq_tensor *tensor,
                                  uint32_t tile_row_begin, uint32_t tile_row_end,
                                  uint16_t *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec);

/* Dequantize tile rows [tile_row_begin, tile_row_end) to signed int8_t codes + per-row FP32 scales
 * in the stored (rotated) domain. Pass FTQ_DECODE_DEFAULT for logical [rows, cols], or
 * FTQ_DECODE_PADDED (optionally combined with FTQ_DECODE_KEEP_ROTATED) for full
 * [padded_rows, padded_cols] stored weights (for rotated prefill GEMM). */
FTQ_API ftq_status ftq_dequant_i8(const ftq_tensor *tensor,
                                  uint32_t tile_row_begin, uint32_t tile_row_end,
                                  int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                  float *dst_row_scales, uint32_t decode_flags,
                                  const ftq_exec *exec);

/* Fused matrix-vector product: y[rows] = W * x[cols] (m = 1).
 * Automatically applies input/output FWHT-128 in workspace when rotation flags are set. */
FTQ_API ftq_status ftq_gemv_f32(const ftq_tensor *tensor, const float *x, float *y,
                                const ftq_exec *exec);

/* Batched matrix-matrix product: Y[batch, rows] = X[batch, cols] * W^T. */
FTQ_API ftq_status ftq_gemm_f32(const ftq_tensor *tensor, uint32_t batch,
                                const float *x, ptrdiff_t x_row_stride_bytes,
                                float *y, ptrdiff_t y_row_stride_bytes,
                                const ftq_exec *exec);

/* GEMM precision & MoE routing flags (shared across CPU / CUDA / Metal).
 * flags == 0: F32 activations and F32 accumulation at every batch size (matches ftq_gemm_f32).
 * FTQ_GEMM_ALLOW_FP16:  allows FP16 activation conversion & FP16 Tensor Core MMA when safe.
 *                       In ftq_cuda_gemm_f32_device / ftq_cuda_moe_gemm_f32_device, rows whose input
 *                       (or post-FWHT bound under FTQ_F_ROT_IN_128) could exceed FP16 max (65504)
 *                       automatically apply an exact power-of-two per-row scale so arbitrary finite F32
 *                       inputs do not overflow. Omit only for strict unscaled FP32 rounding.
 * FTQ_GEMM_ALLOW_W8A8:  allows online per-token symmetric INT8 W8A8 MMA for eligible tensors/slots;
 *                       ineligible ones fall back to FP16 iff FTQ_GEMM_ALLOW_FP16 is set, else F32.
 * FTQ_MOE_SKIP_MISSING: MoE only; id < 0 / out-of-range leaves y untouched (default: zero). Dense rejects.
 * Unknown or inapplicable bits return FTQ_E_UNSUPPORTED. */
#define FTQ_GEMM_DEFAULT      0u
#define FTQ_GEMM_ALLOW_W8A8   (1u << 0)
#define FTQ_MOE_SKIP_MISSING  (1u << 1)
#define FTQ_GEMM_ALLOW_FP16   (1u << 2)

/* Routing-driven MoE GEMM layout: y[t, s, :] = W[slot(ids[t, s])] * x[t, s % n_x_slots, :].
 * Zero-initialize, then set struct_size = sizeof(ftq_moe_gemm_desc).
 * All strides are BYTE strides (0 = tight; non-zero values must be element-size aligned). */
typedef struct ftq_moe_gemm_desc {
    uint32_t struct_size;            /* < 72 -> FTQ_E_ABI_MISMATCH; unknown tail bytes must be zero */
    uint32_t flags;                  /* FTQ_GEMM_* / FTQ_MOE_* */
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_x_slots;              /* >= 1 and top_k % n_x_slots == 0 */
    uint32_t n_logical_experts;      /* length of d_expert_to_slot; 0 iff that pointer is NULL */
    uint64_t ids_slot_stride_bytes;  /* 0 -> sizeof(int32_t) */
    uint64_t ids_token_stride_bytes; /* 0 -> top_k * ids_slot_stride */
    uint64_t x_slot_stride_bytes;    /* 0 -> cols * sizeof(float) */
    uint64_t x_token_stride_bytes;   /* 0 -> n_x_slots * x_slot_stride */
    uint64_t y_slot_stride_bytes;    /* 0 -> rows * sizeof(float) */
    uint64_t y_token_stride_bytes;   /* 0 -> top_k * y_slot_stride */
} ftq_moe_gemm_desc;                 /* 72 bytes, no padding */

/* Orthonormal 128-point Fast Walsh-Hadamard Transform in-place over n_blocks consecutive blocks.
 * If packed_signs != NULL, multiplies element i by (bit_i ? -1 : +1) BEFORE FWHT if pre_sign != 0,
 * or AFTER FWHT if pre_sign == 0 (for exact inverse R^T = diag(s) H_128). */
FTQ_API void ftq_fwht128_f32(float *data, size_t n_blocks,
                             const uint8_t *packed_signs, int pre_sign);

/* ========================================================================= */
/* Self-Contained Binary Serialization & External Container Section Binding  */
/* ========================================================================= */

/* Length-checked external section spans (for Safetensors / GGUF / custom container adapters). */
typedef struct ftq_section_spans {
    const void *payload;          uint64_t payload_bytes;
    const void *scales;           uint64_t scales_bytes;
    const void *lut;              uint64_t lut_bytes;       /* Required iff FTQ_F_CUSTOM_LUT; else may be NULL/0 */
    const void *signs_in;         uint64_t signs_in_bytes;  /* Required iff FTQ_F_ROT_IN_128 */
    const void *signs_out;        uint64_t signs_out_bytes; /* Required iff FTQ_F_ROT_OUT_128 */
    const void *row_meta;         uint64_t row_meta_bytes;  /* Required iff FTQ_F_VAR_RATE */
} ftq_section_spans;

/* Parsed 64-byte .ftq blob header & exact section byte offsets (for zero-copy CPU/GPU wrapping). */
typedef struct ftq_blob_layout {
    ftq_format fmt;
    uint64_t   blob_bytes;
    uint64_t   payload_offset;    uint64_t payload_bytes;
    uint64_t   scales_offset;     uint64_t scales_bytes;
    uint64_t   lut_offset;        uint64_t lut_bytes;       /* 0 when using built-in LUT */
    uint64_t   signs_in_offset;   uint64_t signs_in_bytes;
    uint64_t   signs_out_offset;  uint64_t signs_out_bytes;
    uint64_t   row_meta_offset;   uint64_t row_meta_bytes;
    uint32_t   crc32;
    uint32_t   flags_ext;
} ftq_blob_layout;

/* Build a validated borrowed ftq_tensor from caller-owned external section spans (zero copy).
 * Resolves built-in non-NULL lut automatically from (lut_kind, lut_id, lut_version). */
FTQ_API ftq_status ftq_tensor_from_sections(const ftq_format *fmt,
                                            const ftq_section_spans *spans,
                                            ftq_tensor *out_tensor);

/* Parse ONLY the 64-byte .ftq header into exact section offsets without touching payload memory.
 * Enables zero-copy GPU wrapping of device-resident .ftq blobs (e.g. llama.cpp / custom runtimes). */
FTQ_API ftq_status ftq_blob_parse_header(const uint8_t hdr64[64], uint64_t blob_bytes,
                                         ftq_blob_layout *out_layout);

FTQ_API ftq_status ftq_blob_size(const ftq_tensor *tensor, uint64_t *out_bytes);
FTQ_API ftq_status ftq_blob_write(const ftq_tensor *tensor, uint8_t *dst, uint64_t dst_cap,
                                  uint64_t *out_bytes);
/* Zero-copy parse of a serialized .ftq blob into a borrowed ftq_tensor view (validates CRC32). */
FTQ_API ftq_status ftq_blob_read(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out_tensor);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_H */
