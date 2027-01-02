// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Flexible Trellis Quantization (Public C11 ABI)
 *
 * Deep-module unified inference & host-codec header (zero vendor GPU SDK headers).
 * Includes ftq_format.h. Include backend interop headers (ftq_metal.h, ftq_cuda.h,
 * ftq_vulkan.h, ftq_webgpu.h) only where creating contexts or wrapping native handles.
 */

#ifndef FTQ_H
#define FTQ_H

#include "ftq_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Backends, Dtypes, Domains & Precision Policy                              */
/* ========================================================================= */

#define FTQ_BACKEND_CPU     1u
#define FTQ_BACKEND_CUDA    2u
#define FTQ_BACKEND_METAL   3u
#define FTQ_BACKEND_VULKAN  4u
#define FTQ_BACKEND_WEBGPU  5u

/* Element / Activation dtypes (0 = NONE; explicit dtypes required in op descriptors) */
#define FTQ_DTYPE_NONE      0u
#define FTQ_DTYPE_F32       1u
#define FTQ_DTYPE_F16       2u
#define FTQ_DTYPE_I8        3u  /* Per-token int8 + FP32 scale */
#define FTQ_DTYPE_BLOCK_I8  4u  /* Block-quantized int8 (see ftq_act_block_i8_desc; e.g. 32-elem 36B blocks) */
#define FTQ_DTYPE_I32       5u
#define FTQ_DTYPE_U32       6u

/* Tensor / activation domain */
#define FTQ_DOMAIN_LOGICAL  0u
#define FTQ_DOMAIN_STORED   1u

/* Precision permission bitmask (0 == strict FP32 activations & accumulation!) */
#define FTQ_PREC_F32        0u
#define FTQ_PREC_ALLOW_FP16 (1u << 0)
#define FTQ_PREC_ALLOW_W8A8 (1u << 1)
#define FTQ_PREC_STRICT_I8  (1u << 2) /* Requires native W8A8; forbids fallback (must pair with ALLOW_W8A8) */

/* Execution phase contract encoded in prec_flags bits 4..5 (zero ABI break on FTQ_ABI_VERSION = 1).
 *   FTQ_EXEC_AUTO    (0): default batch-threshold heuristic dispatch.
 *   FTQ_EXEC_DECODE  (1 << 4): deterministic batch/routing-invariant decode & multi-token verification;
 *                              every token 0..M-1 produces bit-identical output to single-token M=1 decode.
 *   FTQ_EXEC_PREFILL (2 << 4): throughput-oriented batched MMA / W8A8 prefill regardless of small M. */
#define FTQ_EXEC_MODE_SHIFT 4u
#define FTQ_EXEC_MODE_MASK  (3u << FTQ_EXEC_MODE_SHIFT)
#define FTQ_EXEC_AUTO       (0u << FTQ_EXEC_MODE_SHIFT)
#define FTQ_EXEC_DECODE     (1u << FTQ_EXEC_MODE_SHIFT)
#define FTQ_EXEC_PREFILL    (2u << FTQ_EXEC_MODE_SHIFT)
#define FTQ_EXEC_MODE(pf)   ((uint32_t)(pf) & FTQ_EXEC_MODE_MASK)

/* Operation identifiers (for ftq_op_check and ftq_workspace_size) */
#define FTQ_OP_LINEAR       1u
#define FTQ_OP_MOE_ROUTED   2u
#define FTQ_OP_MOE_GROUPED  3u
#define FTQ_OP_GET_ROWS     4u
#define FTQ_OP_DECODE       5u
#define FTQ_OP_FWHT128      6u
#define FTQ_OP_QUANTIZE_ACT 7u
#define FTQ_OP_ENCODE       8u

/* ========================================================================= */
/* Unified Value Types: Buffer Slice & Stateless Command Target              */
/* ========================================================================= */

/* Sentinel for ftq_buf.size on trusted raw-pointer CPU/CUDA bindings when byte size is shape-attested.
 * Never pass size == 0 with a non-zero handle; size == 0 is reserved strictly for ftq_buf_null(). */
#define FTQ_BUF_UNSIZED     UINT64_MAX

typedef struct ftq_buf {
    uint64_t handle; /* CPU/CUDA: (uintptr_t)ptr; Metal: id<MTLBuffer>; Vk: VkBuffer; WGPU: WGPUBuffer */
    uint64_t offset; /* Byte offset from handle base */
    uint64_t size;   /* Accessible bytes starting at offset (or FTQ_BUF_UNSIZED on CPU/CUDA raw ptrs) */
} ftq_buf;

static inline ftq_buf ftq_buf_null(void) {
    ftq_buf b = { 0u, 0u, 0u };
    return b;
}

static inline ftq_buf ftq_buf_ptr(const void *p, uint64_t size_bytes) {
    if (!p) return ftq_buf_null();
    ftq_buf b = { (uint64_t)(uintptr_t)p, 0u, size_bytes };
    return b;
}

static inline ftq_buf ftq_buf_slice(uint64_t handle, uint64_t offset, uint64_t size_bytes) {
    if (!handle) return ftq_buf_null();
    ftq_buf b = { handle, offset, size_bytes };
    return b;
}

/* Caller-controlled CPU parallelism callbacks */
typedef void (*ftq_task_fn)(void *task_ctx, uint32_t begin, uint32_t end, uint32_t worker_id);
typedef void (*ftq_parallel_for_fn)(void *pfor_ctx, ftq_task_fn fn, void *task_ctx, uint32_t n_items);

/* Stateless per-call command context (72 bytes, fixed POD).
 * Eliminates stateful encoder setters. Async GPU backends require non-NULL cmd with matching backend. */
#define FTQ_CMD_DEFAULT            0u
#define FTQ_CMD_MTL_CONCURRENT     (1u << 0) /* Metal: borrowed encoder is MTLDispatchTypeConcurrent */
#define FTQ_CMD_DEBUG_ASSERT_GRAPH (1u << 1) /* Debug builds assert CUDA stream is capture-safe */

typedef struct ftq_cmd {
    uint32_t            struct_size;
    uint32_t            backend;     /* FTQ_BACKEND_* */
    uint32_t            flags;       /* FTQ_CMD_* */
    uint32_t            n_workers;   /* CPU: max worker_id + 1 (0 -> 1) */
    uint64_t            stream;      /* CUDA: cudaStream_t; Metal: id<MTLCommandBuffer>; Vk: ftq_vk_encoder*; WGPU: WGPUCommandEncoder */
    uint64_t            encoder;     /* Metal: optional borrowed id<MTLComputeCommandEncoder> */
    ftq_buf             scratch;     /* Caller-owned scratch slice (disjoint across concurrent encoders) */
    ftq_parallel_for_fn pfor;        /* CPU only (NULL = serial on calling thread) */
    void               *pfor_ctx;    /* CPU only */
} ftq_cmd;

static inline void ftq_cmd_init(ftq_cmd *cmd, uint32_t backend) {
    if (!cmd) return;
    uint8_t *p = (uint8_t *)cmd;
    for (size_t i = 0; i < sizeof(*cmd); ++i) p[i] = 0u;
    cmd->struct_size = (uint32_t)sizeof(ftq_cmd);
    cmd->backend = backend;
}

static inline ftq_cmd ftq_cmd_cpu(ftq_parallel_for_fn pfor, void *pfor_ctx, uint32_t n_workers, ftq_buf scratch) {
    ftq_cmd c;
    ftq_cmd_init(&c, FTQ_BACKEND_CPU);
    c.n_workers = (n_workers == 0u) ? 1u : n_workers;
    c.scratch = scratch;
    c.pfor = pfor;
    c.pfor_ctx = pfor_ctx;
    return c;
}

/* ========================================================================= */
/* Opaque Handles                                                            */
/* ========================================================================= */

typedef struct ftq_ctx       ftq_ctx;
typedef struct ftq_weight    ftq_weight;
typedef struct ftq_moe_table ftq_moe_table;
typedef struct ftq_pool      ftq_pool;

/* ========================================================================= */
/* Context Management & Warmup                                               */
/* ========================================================================= */

typedef struct ftq_cpu_cfg {
    uint32_t struct_size;
    uint32_t n_threads;   /* 0 = serial default; > 1 = create internal pool if cmd.pfor == NULL */
    uint32_t flags;       /* Reserved (0) */
    uint32_t reserved;
} ftq_cpu_cfg;

static inline void ftq_cpu_cfg_init(ftq_cpu_cfg *cfg) {
    if (!cfg) return;
    cfg->struct_size = (uint32_t)sizeof(ftq_cpu_cfg);
    cfg->n_threads = 0u;
    cfg->flags = 0u;
    cfg->reserved = 0u;
}

#define FTQ_CAP_W8A8               (1u << 0)
#define FTQ_CAP_FP16_MMA           (1u << 1)
#define FTQ_CAP_UMA                (1u << 2)
#define FTQ_CAP_MOE_DYNAMIC        (1u << 3)
#define FTQ_CAP_MOE_GROUPED        (1u << 4)
#define FTQ_CAP_MOE_WEIGHTED_REDUCE (1u << 5)
#define FTQ_CAP_EPILOGUE           (1u << 6)
#define FTQ_CAP_GRAPH_CAPTURE_SAFE (1u << 7)

typedef struct ftq_ctx_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t backend;
    uint32_t caps;
    uint32_t cpu_simd;
    uint32_t reserved;
    uint64_t min_buf_align;
    uint64_t max_buf_range;
    char     device_name[128];
} ftq_ctx_info;

static inline void ftq_ctx_info_init(ftq_ctx_info *info) {
    if (!info) return;
    uint8_t *p = (uint8_t *)info;
    for (size_t i = 0; i < sizeof(*info); ++i) p[i] = 0u;
    info->struct_size = (uint32_t)sizeof(ftq_ctx_info);
    info->abi_version = FTQ_ABI_VERSION;
}

FTQ_API ftq_status ftq_ctx_create_cpu(const ftq_cpu_cfg *cfg, ftq_ctx **out_ctx);
FTQ_API void       ftq_ctx_destroy(ftq_ctx *ctx);
FTQ_API ftq_status ftq_ctx_get_info(const ftq_ctx *ctx, ftq_ctx_info *out_info);
FTQ_API ftq_status ftq_ctx_warmup(ftq_ctx *ctx);

/* ========================================================================= */
/* Borrowed Host View & CPU Codec Types                                      */
/* ========================================================================= */

typedef struct ftq_tensor {
    ftq_format          fmt;
    const uint8_t      *payload;
    uint64_t            payload_bytes;
    const void         *scales;
    uint64_t            scales_bytes;
    const void         *lut;
    const uint8_t      *signs_in;
    const uint8_t      *signs_out;
    const ftq_row_meta *row_meta;
} ftq_tensor;

typedef struct ftq_section_spans {
    const void *payload;   uint64_t payload_bytes;
    const void *scales;    uint64_t scales_bytes;
    const void *lut;       uint64_t lut_bytes;
    const void *signs_in;  uint64_t signs_in_bytes;
    const void *signs_out; uint64_t signs_out_bytes;
    const void *row_meta;  uint64_t row_meta_bytes;
} ftq_section_spans;

typedef struct ftq_exec {
    void               *ws;
    size_t              ws_bytes;
    ftq_parallel_for_fn pfor;
    void               *pfor_ctx;
    uint32_t            n_workers;
} ftq_exec;

typedef struct ftq_encode_opts {
    uint32_t        struct_size;
    uint32_t        quality;
    uint32_t        weight_kind;
    uint32_t        fit_custom_lut;
    const float    *weights_imp;
    const uint16_t *row_rates_q3;
    uint64_t        sign_seed;
    uint32_t        refine_iters;
    uint32_t        reserved;
} ftq_encode_opts;

typedef struct ftq_encode_out {
    uint8_t      *payload;        uint64_t payload_cap;   uint64_t payload_bytes;
    void         *scales;         uint64_t scales_cap;    uint64_t scales_bytes;
    void         *lut_out;        uint64_t lut_cap;
    uint8_t      *signs_in;       uint64_t signs_in_cap;
    uint8_t      *signs_out;      uint64_t signs_out_cap;
    ftq_row_meta *row_meta;       uint64_t row_meta_cap;
    float         fitted_fine_delta;
} ftq_encode_out;

static inline void ftq_encode_opts_init(ftq_encode_opts *opts) {
    if (!opts) return;
    uint8_t *p = (uint8_t *)opts;
    for (size_t i = 0; i < sizeof(*opts); ++i) p[i] = 0u;
    opts->struct_size = (uint32_t)sizeof(ftq_encode_opts);
    opts->quality = FTQ_QUALITY_EXACT;
    opts->weight_kind = FTQ_WEIGHT_NONE;
    opts->sign_seed = 0x243F6A8885A308D3ull;
    opts->refine_iters = FTQ_DEFAULT_REFINE_ITERS;
}

/* ========================================================================= */
/* Weight Binding (Cold)                                                     */
/* ========================================================================= */

#define FTQ_BIND_DEFAULT          0u
#define FTQ_BIND_VERIFY_CRC       (1u << 0)
#define FTQ_BIND_COPY             (1u << 1)
#define FTQ_BIND_FROM_SECTIONS    (1u << 2)
#define FTQ_BIND_FROM_HOST_TENSOR (1u << 3)
/* CUDA fixed-rate blobs only, exclusive of other flags. host_hdr64 points to
 * a complete byte-identical host mirror of the sized device blob for the
 * duration of bind. The device blob remains borrowed. Its upload may be
 * pending on cudaStreamPerThread, which is synchronized on success. */
#define FTQ_BIND_CUDA_HOST_MIRROR (1u << 4)

typedef struct ftq_sections {
    uint32_t struct_size;
    uint32_t reserved;
    ftq_buf  payload;
    uint64_t tile_row_pitch_bytes; /* 0 = tight */
    ftq_buf  scales;
    ftq_buf  lut;
    ftq_buf  signs_in;
    ftq_buf  signs_out;
    ftq_buf  row_meta;
} ftq_sections;

static inline void ftq_sections_init(ftq_sections *s) {
    if (!s) return;
    uint8_t *p = (uint8_t *)s;
    for (size_t i = 0; i < sizeof(*s); ++i) p[i] = 0u;
    s->struct_size = (uint32_t)sizeof(ftq_sections);
}

typedef struct ftq_weight_bind_desc {
    uint32_t            struct_size;
    uint32_t            flags;        /* FTQ_BIND_* */
    ftq_buf             blob;
    const uint8_t      *host_hdr64;   /* Required for device-resident CUDA/Vulkan blobs; optional on CPU/shared Metal */
    const ftq_format   *fmt;          /* Required iff FTQ_BIND_FROM_SECTIONS */
    const ftq_sections *sections;     /* Required iff FTQ_BIND_FROM_SECTIONS */
    const ftq_tensor   *host_tensor;  /* Required iff FTQ_BIND_FROM_HOST_TENSOR */
    uint64_t            generation;
} ftq_weight_bind_desc;

static inline void ftq_weight_bind_desc_init(ftq_weight_bind_desc *d) {
    if (!d) return;
    uint8_t *p = (uint8_t *)d;
    for (size_t i = 0; i < sizeof(*d); ++i) p[i] = 0u;
    d->struct_size = (uint32_t)sizeof(ftq_weight_bind_desc);
}

#define FTQ_WEIGHT_CAP_W8A8_ELIGIBLE   (1u << 0)
#define FTQ_WEIGHT_CAP_FP16_SAFE       (1u << 1)
#define FTQ_WEIGHT_CAP_ROW_TILE        (1u << 2)
#define FTQ_WEIGHT_CAP_PASSTHROUGH     (1u << 3)
#define FTQ_WEIGHT_CAP_PT_EXACT_I8     (1u << 4) /* MXFP4 lossless 3-bit right-shift INT8 grid eligible */
#define FTQ_WEIGHT_CAP_PT_APPROX_W8A8  (1u << 5) /* NVFP4 u8-multiplier approximate INT8 sidecar ready */

typedef struct ftq_weight_info {
    uint32_t   struct_size;
    uint32_t   backend;
    uint32_t   padded_rows;
    uint32_t   padded_cols;
    uint32_t   caps;        /* FTQ_WEIGHT_CAP_* */
    uint32_t   reserved;
    uint64_t   generation;
    ftq_format fmt;
    ftq_buf    signs_in;
    ftq_buf    signs_out;
} ftq_weight_info;

static inline void ftq_weight_info_init(ftq_weight_info *i) {
    if (!i) return;
    uint8_t *p = (uint8_t *)i;
    for (size_t k = 0; k < sizeof(*i); ++k) p[k] = 0u;
    i->struct_size = (uint32_t)sizeof(ftq_weight_info);
}

FTQ_API ftq_status ftq_weight_bind(ftq_ctx *ctx, const ftq_weight_bind_desc *desc, ftq_weight **out_w);
FTQ_API ftq_status ftq_weight_get_info(const ftq_weight *w, ftq_weight_info *out_info);
FTQ_API void       ftq_weight_destroy(ftq_weight *w);

static inline ftq_status ftq_weight_bind_blob(ftq_ctx *ctx, ftq_buf blob, const uint8_t *host_hdr64,
                                              uint64_t generation, uint32_t flags, ftq_weight **out_w) {
    ftq_weight_bind_desc d;
    ftq_weight_bind_desc_init(&d);
    d.flags = flags;
    d.blob = blob;
    d.host_hdr64 = host_hdr64;
    d.generation = generation;
    return ftq_weight_bind(ctx, &d, out_w);
}

/* ========================================================================= */
/* MoE Tables (Static & Dynamic, Multi-Part, Multi-Chunk)                    */
/* ========================================================================= */

#define FTQ_MOE_TABLE_STATIC   0u
#define FTQ_MOE_TABLE_DYNAMIC  1u

/* Additive MoE table creation flag (flags == 0 preserves existing behavior; unknown bits -> UNSUPPORTED) */
#define FTQ_MOE_TABLE_OPT_PT_W8A8 (1u << 0) /* Opt-in: preallocate W8A8 sidecar pools for dynamic PT parts (quarantine non-conforming slots) */

#define FTQ_MOE_CAP_W8A8_ELIGIBLE       (1u << 0)
#define FTQ_MOE_CAP_PACKED_GLU_PREFILL  (1u << 1)
#define FTQ_MOE_CAP_SHARED_ROT_IN       (1u << 2)
#define FTQ_MOE_CAP_SHARED_ROT_OUT      (1u << 3)
#define FTQ_MOE_CAP_WEIGHTED_REDUCE     (1u << 4)
#define FTQ_MOE_CAP_DYNAMIC             (1u << 5)

typedef struct ftq_moe_part_desc {
    uint32_t           struct_size;
    uint32_t           reserved;
    ftq_buf            base;         /* Static: backing buffer containing this part's blobs */
    uint64_t           offset;       /* Static: initial byte offset inside `base` */
    uint64_t           stride_bytes; /* Static: 0 = tight sequential; >0 = fixed 8B-aligned stride */
    ftq_moe_class_desc cls;          /* Required for DYNAMIC; optional/validated for STATIC */
} ftq_moe_part_desc;

static inline void ftq_moe_part_desc_init(ftq_moe_part_desc *p) {
    if (!p) return;
    uint8_t *raw = (uint8_t *)p;
    for (size_t i = 0; i < sizeof(*p); ++i) raw[i] = 0u;
    p->struct_size = (uint32_t)sizeof(ftq_moe_part_desc);
    ftq_moe_class_desc_init(&p->cls);
}

typedef struct ftq_moe_table_desc {
    uint32_t                 struct_size;
    uint32_t                 mode;           /* FTQ_MOE_TABLE_STATIC or FTQ_MOE_TABLE_DYNAMIC */
    uint32_t                 n_slots;        /* Exact slot count (STATIC) or max_slots (DYNAMIC) */
    uint32_t                 n_parts;        /* 1..FTQ_MAX_BUNDLE_PARTS (e.g. 1 or 3) */
    uint32_t                 n_chunks;       /* DYNAMIC: >= 1 backing chunks; STATIC: 0 */
    uint32_t                 flags;          /* FTQ_MOE_TABLE_OPT_* (0 = default) */
    const ftq_moe_part_desc *parts;          /* Array [n_parts] */
    const uint8_t           *host_headers64; /* STATIC: n_parts * n_slots * 64B (part-major) or NULL on CPU/shared */
    const ftq_buf           *chunks;         /* DYNAMIC: [n_chunks] backing arena buffers */
    uint64_t                 generation;
} ftq_moe_table_desc;

static inline void ftq_moe_table_desc_init(ftq_moe_table_desc *d) {
    if (!d) return;
    uint8_t *raw = (uint8_t *)d;
    for (size_t i = 0; i < sizeof(*d); ++i) raw[i] = 0u;
    d->struct_size = (uint32_t)sizeof(ftq_moe_table_desc);
    d->n_parts = 1u;
}

typedef struct ftq_slot_part_span {
    uint32_t       struct_size;
    uint32_t       chunk_index;
    uint64_t       byte_offset;
    uint64_t       max_blob_bytes;
    const uint8_t *hdr64; /* Optional on shared UMA; required if chunk is not host-readable */
} ftq_slot_part_span;

static inline void ftq_slot_part_span_init(ftq_slot_part_span *s) {
    if (!s) return;
    uint8_t *raw = (uint8_t *)s;
    for (size_t i = 0; i < sizeof(*s); ++i) raw[i] = 0u;
    s->struct_size = (uint32_t)sizeof(ftq_slot_part_span);
}

typedef struct ftq_slot_update_report {
    uint32_t   struct_size;
    uint32_t   failed_part_index; /* UINT32_MAX if all succeeded */
    ftq_status part_status[FTQ_MAX_BUNDLE_PARTS];
    uint32_t   slot_quarantined;  /* 1 if slot was invalidated on failure */
    uint32_t   reserved;
} ftq_slot_update_report;

static inline void ftq_slot_update_report_init(ftq_slot_update_report *r) {
    if (!r) return;
    uint8_t *raw = (uint8_t *)r;
    for (size_t i = 0; i < sizeof(*r); ++i) raw[i] = 0u;
    r->struct_size = (uint32_t)sizeof(ftq_slot_update_report);
    r->failed_part_index = UINT32_MAX;
}

typedef struct ftq_moe_table_info {
    uint32_t struct_size;
    uint32_t n_slots;
    uint32_t n_parts;
    uint32_t is_dynamic;
    uint32_t caps;
    uint32_t rows;
    uint32_t cols;
    uint32_t reserved;
    uint64_t generation;
    ftq_buf  shared_signs_in;
    ftq_buf  shared_signs_out;
} ftq_moe_table_info;

static inline void ftq_moe_table_info_init(ftq_moe_table_info *i) {
    if (!i) return;
    uint8_t *raw = (uint8_t *)i;
    for (size_t k = 0; k < sizeof(*i); ++k) raw[k] = 0u;
    i->struct_size = (uint32_t)sizeof(ftq_moe_table_info);
}

/* Lightweight reference to one projection part of an MoE table */
typedef struct ftq_projection {
    const ftq_moe_table *table;
    uint32_t             part;
    uint32_t             reserved;
} ftq_projection;

static inline ftq_projection ftq_proj(const ftq_moe_table *table, uint32_t part) {
    ftq_projection p = { table, part, 0u };
    return p;
}

/* Dynamic table synchronization contract:
 *   Caller guarantees NO in-flight or unretired GPU work reads `slot` before calling update/evict.
 *   Updates to disjoint `slot` indices are thread-safe. If any part validation fails, the slot is
 *   quarantined (invalidated) and `out_report` details per-part status. */
FTQ_API ftq_status ftq_moe_table_create(ftq_ctx *ctx, const ftq_moe_table_desc *desc, ftq_moe_table **out_tbl);
FTQ_API ftq_status ftq_moe_table_update_slot(ftq_moe_table *tbl, uint32_t slot, uint64_t generation,
                                             const ftq_slot_part_span *parts, uint32_t n_parts,
                                             ftq_slot_update_report *out_report);
FTQ_API ftq_status ftq_moe_table_evict_slot(ftq_moe_table *tbl, uint32_t slot, uint64_t generation,
                                            ftq_slot_update_report *out_report);
FTQ_API ftq_status ftq_moe_table_get_info(const ftq_moe_table *tbl, uint32_t part, ftq_moe_table_info *out_info);
FTQ_API void       ftq_moe_table_destroy(ftq_moe_table *tbl);

/* ========================================================================= */
/* Activation, Epilogue & Operation Descriptors                              */
/* ========================================================================= */

/* Pre-quantized per-token INT8 activation descriptor (32 bytes POD) */
typedef struct ftq_act_i8_desc {
    uint32_t struct_size;
    uint32_t domain;                 /* FTQ_DOMAIN_LOGICAL or FTQ_DOMAIN_STORED */
    uint32_t group_size;             /* 0 = per-token */
    uint32_t scale_kind;             /* FTQ_SCALE_FP32 (=1) */
    uint64_t q_row_stride_bytes;
    uint64_t scale_row_stride_bytes;
} ftq_act_i8_desc;

static inline void ftq_act_i8_desc_init(ftq_act_i8_desc *d) {
    if (!d) return;
    d->struct_size = (uint32_t)sizeof(ftq_act_i8_desc);
    d->domain = FTQ_DOMAIN_LOGICAL;
    d->group_size = 0u;
    d->scale_kind = FTQ_SCALE_FP32;
    d->q_row_stride_bytes = 0u;
    d->scale_row_stride_bytes = 0u;
}

/* Generic block-quantized INT8 activation layout (e.g. 32 elems/block, 36B: FP16 scale@0, int8 qs[32]@4) */
typedef struct ftq_act_block_i8_desc {
    uint32_t struct_size;
    uint32_t block_elems;   /* e.g. 32 */
    uint32_t block_bytes;   /* e.g. 36 */
    uint32_t scale_offset;  /* Byte offset of per-block scale (e.g. 0) */
    uint32_t scale_dtype;   /* FTQ_DTYPE_F16 */
    uint32_t data_offset;   /* Byte offset of signed int8[block_elems] (e.g. 4) */
} ftq_act_block_i8_desc;

static inline void ftq_act_block_i8_desc_init_q8_1(ftq_act_block_i8_desc *d) {
    if (!d) return;
    d->struct_size = (uint32_t)sizeof(ftq_act_block_i8_desc);
    d->block_elems = 32u;
    d->block_bytes = 36u;
    d->scale_offset = 0u;
    d->scale_dtype = FTQ_DTYPE_F16;
    d->data_offset = 4u;
}

/* Epilogue constants */
#define FTQ_GLU_NONE                 0u
#define FTQ_GLU_SWIGLU               1u
#define FTQ_GLU_GEGLU                2u
#define FTQ_GLU_GEGLU_ERF            3u
#define FTQ_GLU_SWIGLU_OAI           4u
#define FTQ_GLU_SWIGLU_CLAMP         5u
#define FTQ_GLU_SITU                 6u

#define FTQ_EPI_DEFAULT              0u
#define FTQ_EPI_PACKED_GATE_UP       (1u << 0)
#define FTQ_EPI_PACKED_SWAPPED       (1u << 1)
#define FTQ_EPI_EXT_UP               (1u << 2) /* Dense single-matrix GLU: w computes gate, external_up supplies up */
#define FTQ_EPI_CUSTOM_ALPHA         (1u << 3) /* Explicit non-sentinel override for glu_alpha */
#define FTQ_EPI_CUSTOM_LIMIT         (1u << 4) /* Explicit non-sentinel override for glu_limit */

#define FTQ_BIAS_NONE                0u
#define FTQ_BIAS_BCAST               1u
#define FTQ_BIAS_FULL                2u
#define FTQ_BIAS_EXPERT              3u

/* Mathematical order frozen across all backends: Y = epilogue(W * X) + beta * Y_old.
 * When beta == 0.0f, Y_old is never read. */
typedef struct ftq_epilogue {
    uint32_t          struct_size;
    uint32_t          glu_op;
    uint32_t          flags;           /* FTQ_EPI_* */
    uint32_t          bias_kind;       /* FTQ_BIAS_* */
    uint32_t          gate_bias_kind;  /* FTQ_BIAS_* */
    uint32_t          bias_dtype;      /* FTQ_DTYPE_NONE (0->F32) or FTQ_DTYPE_F32 */
    float             glu_alpha;       /* Honored iff FTQ_EPI_CUSTOM_ALPHA (SITU requires CUSTOM_ALPHA & CUSTOM_LIMIT) */
    float             glu_limit;       /* Honored iff FTQ_EPI_CUSTOM_LIMIT */
    const ftq_weight *w_gate;          /* Dense dual GLU gate weight */
    ftq_projection    gate_proj;       /* MoE dual GLU gate projection (supports separate table OR part of same bundle) */
    ftq_buf           bias;            /* Primary / up / residual bias */
    ftq_buf           gate_bias;       /* Gate bias */
    ftq_buf           external_up;     /* Required iff FTQ_EPI_EXT_UP */
    uint64_t          bias_row_stride_bytes;
    uint64_t          bias_token_stride_bytes;
    uint64_t          gate_bias_row_stride_bytes;
    uint64_t          gate_bias_token_stride_bytes;
    uint64_t          external_up_row_stride_bytes;
} ftq_epilogue;

static inline void ftq_epilogue_init(ftq_epilogue *e) {
    if (!e) return;
    uint8_t *p = (uint8_t *)e;
    for (size_t i = 0; i < sizeof(*e); ++i) p[i] = 0u;
    e->struct_size = (uint32_t)sizeof(ftq_epilogue);
    e->bias_dtype = FTQ_DTYPE_F32;
}

/* Dense Linear Op */
typedef struct ftq_linear_op {
    uint32_t                     struct_size;
    uint32_t                     batch;
    uint32_t                     x_dtype;      /* FTQ_DTYPE_F32 | F16 | I8 | BLOCK_I8 */
    uint32_t                     y_dtype;      /* FTQ_DTYPE_F32 | F16 */
    uint32_t                     prec_flags;   /* 0 = strict F32; FTQ_PREC_ALLOW_* */
    uint32_t                     x_domain;     /* I8 only: FTQ_DOMAIN_* */
    uint32_t                     row_begin;    /* [row_begin, row_end) output row slice (0,0 = full) */
    uint32_t                     row_end;
    uint32_t                     is_scattered; /* CPU only: use x_ptrs / y_ptrs instead of contiguous x / y */
    float                        beta;
    ftq_buf                      x;
    ftq_buf                      x_scales;     /* I8 only */
    ftq_buf                      y;
    const ftq_act_i8_desc       *act_i8;       /* Required iff x_dtype == FTQ_DTYPE_I8 */
    const ftq_act_block_i8_desc *act_block_i8; /* Required iff x_dtype == FTQ_DTYPE_BLOCK_I8 */
    const float *const          *x_ptrs;       /* CPU scattered only */
    float *const                *y_ptrs;       /* CPU scattered only */
    uint64_t                     x_row_stride_bytes;
    uint64_t                     y_row_stride_bytes;
    const ftq_epilogue          *epilogue;
} ftq_linear_op;

static inline void ftq_linear_op_init(ftq_linear_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_linear_op);
    op->x_dtype = FTQ_DTYPE_F32;
    op->y_dtype = FTQ_DTYPE_F32;
}

/* Routed MoE Op */
#define FTQ_MOE_OUT_SLOTS           0u
#define FTQ_MOE_OUT_WEIGHTED_REDUCE 1u

#define FTQ_MOE_DEFAULT             0u
#define FTQ_MOE_SKIP_MISSING        (1u << 0)
#define FTQ_MOE_KEEP_ROT_OUT        (1u << 1)
#define FTQ_MOE_MISSING_IS_ERROR    (1u << 2) /* Sets FTQ_MOE_STATUS_MISSING_SLOT in op->status */

#define FTQ_MOE_STATUS_BAD_HEADER     (1u << 0)
#define FTQ_MOE_STATUS_CLASS_MISMATCH (1u << 1)
#define FTQ_MOE_STATUS_OOB_INDEX      (1u << 2)
#define FTQ_MOE_STATUS_MISSING_SLOT   (1u << 3)

typedef struct ftq_moe_routed_op {
    uint32_t                     struct_size;
    uint32_t                     n_tokens;
    uint32_t                     top_k;
    uint32_t                     n_x_slots;
    uint32_t                     n_logical_experts;
    uint32_t                     x_dtype;      /* FTQ_DTYPE_F32 | F16 | BLOCK_I8 */
    uint32_t                     y_dtype;      /* FTQ_DTYPE_F32 | F16 */
    uint32_t                     prec_flags;   /* 0 = strict F32; FTQ_PREC_ALLOW_* */
    uint32_t                     output_mode;  /* FTQ_MOE_OUT_SLOTS or FTQ_MOE_OUT_WEIGHTED_REDUCE */
    uint32_t                     flags;        /* FTQ_MOE_* */
    uint32_t                     row_begin;
    uint32_t                     row_end;
    float                        beta;
    uint32_t                     reserved;
    ftq_buf                      ids;
    ftq_buf                      expert_to_slot;
    ftq_buf                      x;
    ftq_buf                      y;
    ftq_buf                      probs;        /* Required iff output_mode == WEIGHTED_REDUCE */
    ftq_buf                      residual;     /* Optional when output_mode == WEIGHTED_REDUCE */
    ftq_buf                      status;       /* Optional sticky uint32_t[1] */
    const ftq_act_block_i8_desc *act_block_i8; /* Required iff x_dtype == FTQ_DTYPE_BLOCK_I8 */
    uint64_t                     ids_slot_stride_bytes;
    uint64_t                     ids_token_stride_bytes;
    uint64_t                     x_slot_stride_bytes;
    uint64_t                     x_token_stride_bytes;
    uint64_t                     y_slot_stride_bytes;
    uint64_t                     y_token_stride_bytes;
    uint64_t                     probs_slot_stride_bytes;
    uint64_t                     probs_token_stride_bytes;
    uint64_t                     residual_row_stride_bytes;
    const ftq_epilogue          *epilogue;
} ftq_moe_routed_op;

static inline void ftq_moe_routed_op_init(ftq_moe_routed_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_moe_routed_op);
    op->x_dtype = FTQ_DTYPE_F32;
    op->y_dtype = FTQ_DTYPE_F32;
    op->n_x_slots = 1u;
}

/* Pointer-Driven CSR Grouped MoE Op */
#define FTQ_ROUTE_DOMAIN_DEVICE_CSR 0u
#define FTQ_ROUTE_DOMAIN_HOST_CSR   1u

typedef struct ftq_moe_grouped_op {
    uint32_t                     struct_size;
    uint32_t                     max_groups;
    uint32_t                     max_entries;
    uint32_t                     grid_groups;
    uint32_t                     host_n_groups; /* 0 -> max_groups when d_n_groups is null */
    uint32_t                     x_rows;
    uint32_t                     y_rows;
    uint32_t                     x_dtype;         /* FTQ_DTYPE_F32 | F16 | BLOCK_I8 */
    uint32_t                     y_dtype;         /* FTQ_DTYPE_F32 | F16 */
    uint32_t                     prec_flags;      /* 0 = strict F32; FTQ_PREC_ALLOW_* */
    uint32_t                     flags;           /* FTQ_MOE_* */
    uint32_t                     route_mem_domain;/* FTQ_ROUTE_DOMAIN_* */
    uint32_t                     row_begin;
    uint32_t                     row_end;
    uint32_t                     is_scattered;
    float                        beta;
    ftq_moe_class_desc           weight_class;
    uint64_t                     blob_offset_bytes;
    uint64_t                     gate_blob_offset_bytes;
    ftq_buf                      group_ptrs;
    ftq_buf                      gate_group_ptrs;
    ftq_buf                      group_starts;
    ftq_buf                      d_n_groups;
    ftq_buf                      entry_tok;
    ftq_buf                      entry_dst;
    ftq_buf                      x;
    ftq_buf                      y;
    ftq_buf                      status;
    const ftq_act_block_i8_desc *act_block_i8;
    const float *const          *x_ptrs;
    float *const                *y_ptrs;
    uint64_t                     x_row_stride_bytes;
    uint64_t                     y_row_stride_bytes;
    const ftq_epilogue          *epilogue;
} ftq_moe_grouped_op;

static inline void ftq_moe_grouped_op_init(ftq_moe_grouped_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_moe_grouped_op);
    op->x_dtype = FTQ_DTYPE_F32;
    op->y_dtype = FTQ_DTYPE_F32;
    ftq_moe_class_desc_init(&op->weight_class);
}

/* Row Gather Op (Default OOB zero-fill across ALL backends) */
#define FTQ_GET_ROWS_DEFAULT    0u
#define FTQ_GET_ROWS_STRICT_OOB (1u << 0) /* CPU: returns INVALID_ARG; GPU: requires status buf */

typedef struct ftq_get_rows_op {
    uint32_t struct_size;
    uint32_t n_rows;
    uint32_t dst_dtype; /* FTQ_DTYPE_F32 | F16 */
    uint32_t flags;     /* FTQ_GET_ROWS_* */
    ftq_buf  row_ids;   /* int32[n_rows] */
    ftq_buf  dst;
    ftq_buf  status;    /* Optional on GPU; required for FTQ_GET_ROWS_STRICT_OOB on GPU */
    uint64_t dst_row_stride_bytes;
} ftq_get_rows_op;

static inline void ftq_get_rows_op_init(ftq_get_rows_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_get_rows_op);
    op->dst_dtype = FTQ_DTYPE_F32;
}

/* Decode / Dequant Op (Explicit domain required: FTQ_DOMAIN_LOGICAL or FTQ_DOMAIN_STORED) */
#define FTQ_DECODE_DEFAULT      0u
#define FTQ_DECODE_KEEP_ROTATED (1u << 0)
#define FTQ_DECODE_PADDED       (1u << 1)

typedef struct ftq_decode_op {
    uint32_t struct_size;
    uint32_t tile_row_begin;
    uint32_t tile_row_end;
    uint32_t dst_dtype; /* FTQ_DTYPE_F32 | F16 | I8 */
    uint32_t domain;    /* FTQ_DOMAIN_LOGICAL or FTQ_DOMAIN_STORED */
    uint32_t flags;     /* FTQ_DECODE_* */
    ftq_buf  dst;
    ftq_buf  dst_scales;/* Required iff dst_dtype == FTQ_DTYPE_I8 */
    uint64_t dst_row_stride_bytes;
} ftq_decode_op;

static inline void ftq_decode_op_init(ftq_decode_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_decode_op);
    op->dst_dtype = FTQ_DTYPE_F32;
    op->domain = FTQ_DOMAIN_LOGICAL;
}

/* FWHT-128 Batch Op */
typedef struct ftq_fwht128_op {
    uint32_t struct_size;
    uint32_t dtype;        /* FTQ_DTYPE_F32 | F16 */
    uint32_t batch;
    uint32_t padded_width; /* Multiple of 128 */
    int32_t  pre_sign;
    uint32_t reserved;
    ftq_buf  data;
    ftq_buf  signs;        /* Optional packed bits */
} ftq_fwht128_op;

static inline void ftq_fwht128_op_init(ftq_fwht128_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_fwht128_op);
    op->dtype = FTQ_DTYPE_F32;
}

/* Quantize Activation Op */
typedef struct ftq_quantize_act_op {
    uint32_t          struct_size;
    uint32_t          batch;
    uint32_t          cols;
    uint32_t          x_dtype;    /* FTQ_DTYPE_F32 | F16 */
    const ftq_weight *w_rot_ref;  /* Optional rotation reference */
    ftq_buf           x;
    ftq_buf           out_qx;
    ftq_buf           out_scales;
    uint64_t          x_row_stride_bytes;
    ftq_act_i8_desc  *out_act_desc;
} ftq_quantize_act_op;

static inline void ftq_quantize_act_op_init(ftq_quantize_act_op *op) {
    if (!op) return;
    uint8_t *p = (uint8_t *)op;
    for (size_t i = 0; i < sizeof(*op); ++i) p[i] = 0u;
    op->struct_size = (uint32_t)sizeof(ftq_quantize_act_op);
    op->x_dtype = FTQ_DTYPE_F32;
}

/* Cold Unified Operation Check (shares internal resolve_op() predicate with dispatch!) */
#define FTQ_PATH_F32                  1u
#define FTQ_PATH_FP16_MMA             2u
#define FTQ_PATH_W8A8_MMA             3u
#define FTQ_PATH_PACKED_GLU           4u
#define FTQ_PATH_WEIGHTED_REDUCE      5u
#define FTQ_PATH_GROUPED_CSR          6u
#define FTQ_PATH_ROW_TILE             7u
#define FTQ_PATH_PASSTHROUGH_F32      8u
#define FTQ_PATH_PASSTHROUGH_FP16_MMA 9u
#define FTQ_PATH_PASSTHROUGH_W8A8_MMA 10u
#define FTQ_PATH_PASSTHROUGH_NATIVE   11u /* Reserved for Phase 2 native FP4/FP8 MMA */

typedef struct ftq_op_check_arg {
    uint32_t           struct_size;
    uint32_t           op_kind;     /* FTQ_OP_* */
    const ftq_weight  *weight;      /* For LINEAR / GET_ROWS / DECODE */
    ftq_projection     moe_proj;    /* For MOE_ROUTED */
    const void        *op_desc;     /* Matching ftq_*_op */
    uint32_t           is_concurrent; /* Metal concurrent encoder sizing hint */
    uint32_t           reserved;
} ftq_op_check_arg;

static inline void ftq_op_check_arg_init(ftq_op_check_arg *a, uint32_t op_kind) {
    if (!a) return;
    uint8_t *p = (uint8_t *)a;
    for (size_t i = 0; i < sizeof(*a); ++i) p[i] = 0u;
    a->struct_size = (uint32_t)sizeof(ftq_op_check_arg);
    a->op_kind = op_kind;
}

typedef struct ftq_op_requirements {
    uint32_t   struct_size;
    uint32_t   supported;              /* 1 if supported, 0 if rejected */
    ftq_status reject_reason;          /* FTQ_OK or exact error code */
    uint32_t   selected_path;          /* FTQ_PATH_* */
    uint32_t   capturable;             /* 1 if CUDA Graph capture safe with caller scratch */
    uint32_t   extra_launches;         /* 0 if fused single launch; >0 if conversion/aux kernels used */
    uint64_t   scratch_bytes;          /* Required caller cmd->scratch bytes */
    uint64_t   scratch_align;          /* Required caller cmd->scratch alignment */
    uint64_t   internal_scratch_bytes; /* Any backend-internal workspace (0 on zero-alloc paths) */
} ftq_op_requirements;

static inline void ftq_op_requirements_init(ftq_op_requirements *r) {
    if (!r) return;
    uint8_t *p = (uint8_t *)r;
    for (size_t i = 0; i < sizeof(*r); ++i) p[i] = 0u;
    r->struct_size = (uint32_t)sizeof(ftq_op_requirements);
}

FTQ_API ftq_status ftq_op_check(const ftq_ctx *ctx, const ftq_op_check_arg *arg, ftq_op_requirements *out_req);

/* ========================================================================= */
/* 7 Unified Compute Verbs                                                   */
/* ========================================================================= */

FTQ_API ftq_status ftq_linear(ftq_ctx *ctx, const ftq_cmd *cmd,
                              const ftq_weight *w, const ftq_linear_op *op);

FTQ_API ftq_status ftq_moe_routed(ftq_ctx *ctx, const ftq_cmd *cmd,
                                  ftq_projection proj, const ftq_moe_routed_op *op);

FTQ_API ftq_status ftq_moe_grouped(ftq_ctx *ctx, const ftq_cmd *cmd,
                                   const ftq_moe_grouped_op *op);

FTQ_API ftq_status ftq_get_rows(ftq_ctx *ctx, const ftq_cmd *cmd,
                                const ftq_weight *w, const ftq_get_rows_op *op);

FTQ_API ftq_status ftq_decode(ftq_ctx *ctx, const ftq_cmd *cmd,
                              const ftq_weight *w, const ftq_decode_op *op);

FTQ_API ftq_status ftq_fwht128(ftq_ctx *ctx, const ftq_cmd *cmd,
                               const ftq_fwht128_op *op);

FTQ_API ftq_status ftq_quantize_act(ftq_ctx *ctx, const ftq_cmd *cmd,
                                    const ftq_quantize_act_op *op);

/* Synchronous CPU operations over borrowed, mutable tensor views. No binding
 * survives the call. ROW_TILE gather checks the layout and requested scales;
 * use ftq_tensor_validate for a full scan of untrusted storage. */
#define FTQ_HAS_CPU_CODEC_VIEW 1u
FTQ_API ftq_status ftq_cpu_get_rows_view(const ftq_tensor *w, const ftq_get_rows_op *op, const ftq_cmd *cmd);
FTQ_API ftq_status ftq_cpu_decode_view(const ftq_tensor *w, const ftq_decode_op *op, const ftq_cmd *cmd);

FTQ_API ftq_status ftq_cpu_linear_view(const ftq_tensor *w, const ftq_tensor *w_gate,
                                       const ftq_linear_op *op, const ftq_cmd *cmd);

/* ========================================================================= */
/* Host Codec, LUTs, Serialization & Thread Pool                             */
/* ========================================================================= */

FTQ_API ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt,
                                      const ftq_encode_opts *opts, uint32_t n_workers,
                                      size_t *out_bytes, size_t *out_align);

FTQ_API const int8_t   *ftq_builtin_lut_int8_1024(void);
FTQ_API const int8_t   *ftq_builtin_lut_int8_512(void);
FTQ_API const uint16_t *ftq_builtin_lut_fp16_1024(void);
FTQ_API const uint16_t *ftq_builtin_lut_fp16_512(void);
FTQ_API const uint8_t  *ftq_builtin_lut_e2m1_1024(void);
FTQ_API const void     *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version);
FTQ_API float           ftq_builtin_lut_int8_scale(void);
FTQ_API size_t          ftq_lut_byte_size(uint8_t lut_kind);

FTQ_API ftq_status ftq_tensor_validate(const ftq_tensor *tensor);
FTQ_API ftq_status ftq_tensor_from_sections(const ftq_format *fmt, const ftq_section_spans *spans,
                                            ftq_tensor *out_tensor);
FTQ_API ftq_status ftq_blob_size(const ftq_tensor *tensor, uint64_t *out_bytes);
FTQ_API ftq_status ftq_blob_write(const ftq_tensor *tensor, uint8_t *dst, uint64_t dst_cap, uint64_t *out_bytes);
FTQ_API ftq_status ftq_blob_read(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out_tensor);
FTQ_API ftq_status ftq_blob_read_nocrc(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out_tensor);

FTQ_API ftq_status ftq_encode_f32(const ftq_format *fmt, const ftq_encode_opts *opts,
                                  const float *src, ptrdiff_t src_row_stride_bytes,
                                  ftq_encode_out *out, const ftq_exec *exec);
FTQ_API void       ftq_fwht128_f32(float *data, size_t n_blocks,
                                   const uint8_t *packed_signs, int pre_sign);

FTQ_API ftq_status ftq_pool_create(uint32_t n_threads, ftq_pool **out_pool);
FTQ_API void       ftq_pool_destroy(ftq_pool *pool);
FTQ_API void       ftq_pool_parallel_for(void *pool, ftq_task_fn fn, void *task_ctx, uint32_t n_items);

#if defined(__cplusplus)
static_assert(sizeof(ftq_buf) == 24u, "ftq_buf must be 24 bytes");
static_assert(sizeof(void *) != 8u || sizeof(ftq_cmd) == 72u, "ftq_cmd must be 72 bytes on 64-bit targets");
static_assert(sizeof(ftq_act_i8_desc) == 32u, "ftq_act_i8_desc must be 32 bytes");
static_assert(sizeof(ftq_act_block_i8_desc) == 24u, "ftq_act_block_i8_desc must be 24 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ftq_buf) == 24u, "ftq_buf must be 24 bytes");
_Static_assert(sizeof(void *) != 8u || sizeof(ftq_cmd) == 72u, "ftq_cmd must be 72 bytes on 64-bit targets");
_Static_assert(sizeof(ftq_act_i8_desc) == 32u, "ftq_act_i8_desc must be 32 bytes");
_Static_assert(sizeof(ftq_act_block_i8_desc) == 24u, "ftq_act_block_i8_desc must be 24 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif /* FTQ_H */
