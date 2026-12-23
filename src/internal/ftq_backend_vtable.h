// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ Internal Backend Seam (Private to FTQ — NOT part of public include/ftq/).
 *
 * Pure C struct vtable + internal_abi + build_id handshake across DSO boundaries
 * (libftq <-> libftq_metal / libftq_cuda / libftq_vulkan / libftq_webgpu).
 * No C++ virtual classes or RTTI cross any shared-library boundary.
 */

#ifndef FTQ_INTERNAL_BACKEND_VTABLE_H
#define FTQ_INTERNAL_BACKEND_VTABLE_H

#include "ftq/ftq.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FTQ_INTERNAL_VTABLE_ABI 1u

#ifndef FTQ_BUILD_ID_U64
#  define FTQ_BUILD_ID_U64 0x4654513030313030ull
#endif

#define FTQ_CTX_MAGIC       0x46545143u /* "FTQC" */
#define FTQ_WEIGHT_MAGIC    0x46545157u /* "FTQW" */
#define FTQ_MOE_TABLE_MAGIC 0x4654514Du /* "FTQM" */

typedef struct ftq_backend_vtable ftq_backend_vtable;

struct ftq_ctx {
    uint32_t                  magic;
    uint32_t                  backend;
    const ftq_backend_vtable *vtbl;
    void                     *impl;
};

struct ftq_weight {
    uint32_t       magic;
    uint32_t       backend;
    const ftq_ctx *owner_ctx;
    void          *impl;
    ftq_weight_info info;
};

struct ftq_moe_table {
    uint32_t           magic;
    uint32_t           backend;
    const ftq_ctx     *owner_ctx;
    void              *impl;
    ftq_moe_table_info info;
};

struct ftq_backend_vtable {
    uint32_t struct_size;
    uint32_t internal_abi;
    uint64_t build_id;
    uint32_t backend;
    uint32_t supports_passthrough; /* 1u = backend supports FTQ_FLAG_PASSTHROUGH, 0u = unsupported */

    void       (*ctx_destroy)    (void *impl);
    ftq_status (*ctx_get_info)   (const void *impl, ftq_ctx_info *out_info);
    ftq_status (*ctx_warmup)     (void *impl);

    ftq_status (*weight_bind)    (void *ctx_impl, const ftq_weight_bind_desc *desc,
                                  void **out_w_impl, ftq_weight_info *out_info);
    void       (*weight_destroy) (void *ctx_impl, void *w_impl);

    ftq_status (*moe_table_create)      (void *ctx_impl, const ftq_moe_table_desc *desc,
                                         void **out_tbl_impl, ftq_moe_table_info *out_info);
    ftq_status (*moe_table_update_slot) (void *ctx_impl, void *tbl_impl, uint32_t slot,
                                         uint64_t generation, const ftq_slot_part_span *parts,
                                         uint32_t n_parts, ftq_slot_update_report *out_report,
                                         ftq_moe_table_info *inout_info);
    ftq_status (*moe_table_evict_slot)  (void *ctx_impl, void *tbl_impl, uint32_t slot,
                                         uint64_t generation, ftq_slot_update_report *out_report,
                                         ftq_moe_table_info *inout_info);
    ftq_status (*moe_table_get_info)    (const void *ctx_impl, const void *tbl_impl,
                                         uint32_t part, ftq_moe_table_info *out_info);
    void       (*moe_table_destroy)     (void *ctx_impl, void *tbl_impl);

    ftq_status (*op_check)       (const void *ctx_impl, const ftq_op_check_arg *arg,
                                  ftq_op_requirements *out_req);

    ftq_status (*linear)         (void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_weight *w, const ftq_linear_op *op);
    ftq_status (*moe_routed)     (void *ctx_impl, const ftq_cmd *cmd,
                                  ftq_projection proj, const ftq_moe_routed_op *op);
    ftq_status (*moe_grouped)    (void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_moe_grouped_op *op);
    ftq_status (*get_rows)       (void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_weight *w, const ftq_get_rows_op *op);
    ftq_status (*decode)         (void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_weight *w, const ftq_decode_op *op);
    ftq_status (*fwht128)        (void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_fwht128_op *op);
    ftq_status (*quantize_act)   (void *ctx_impl, const ftq_cmd *cmd,
                                  const ftq_quantize_act_op *op);
};

/* Handshake & registration exported by core libftq for backend DSOs */
FTQ_API ftq_status ftq_internal_wrap_ctx(uint32_t internal_abi,
                                         uint64_t build_id,
                                         const ftq_backend_vtable *vtbl,
                                         void *impl,
                                         ftq_ctx **out_ctx);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_INTERNAL_BACKEND_VTABLE_H */
