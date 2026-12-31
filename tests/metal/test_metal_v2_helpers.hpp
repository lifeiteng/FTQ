// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TEST_METAL_V2_HELPERS_HPP
#define FTQ_TEST_METAL_V2_HELPERS_HPP

#include "ftq/ftq.hpp"
#include "ftq/ftq_metal.h"
#include "../cpu/test_cpu_v2_helpers.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ftq_metal_test {

using ftq_metal_ctx = ftq_ctx;
using ftq_metal_tensor = ftq_weight;
using ftq_metal_moe_table = ftq_moe_table;
using ftq_epilogue_desc = ftq_epilogue;

#ifndef FTQ_GEMM_DEFAULT
#define FTQ_GEMM_DEFAULT 0u
#endif
#ifndef FTQ_GEMM_ALLOW_FP16
#define FTQ_GEMM_ALLOW_FP16 FTQ_PREC_ALLOW_FP16
#endif
#ifndef FTQ_GEMM_ALLOW_W8A8
#define FTQ_GEMM_ALLOW_W8A8 FTQ_PREC_ALLOW_W8A8
#endif
#ifndef FTQ_GEMM_STRICT_INT8
#define FTQ_GEMM_STRICT_INT8 (1u << 29)
#endif
#ifndef FTQ_EPILOGUE_EXT_UP
#define FTQ_EPILOGUE_EXT_UP FTQ_EPI_EXT_UP
#endif
#ifndef FTQ_EPILOGUE_PACKED_GATE_UP
#define FTQ_EPILOGUE_PACKED_GATE_UP FTQ_EPI_PACKED_GATE_UP
#endif
#ifndef FTQ_EPILOGUE_PACKED_SWAPPED
#define FTQ_EPILOGUE_PACKED_SWAPPED FTQ_EPI_PACKED_SWAPPED
#endif

struct ftq_moe_gemm_desc {
    uint32_t struct_size;
    uint32_t prec_flags;
    uint32_t moe_flags;
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_logical_experts;
    uint64_t ids_slot_stride_bytes;
    uint64_t ids_token_stride_bytes;
    uint64_t x_slot_stride_bytes;
    uint64_t x_token_stride_bytes;
    uint64_t y_slot_stride_bytes;
    uint64_t y_token_stride_bytes;
};

inline void ftq_moe_gemm_desc_init(ftq_moe_gemm_desc *d) {
    if (!d) return;
    std::memset(d, 0, sizeof(*d));
    d->struct_size = (uint32_t)sizeof(*d);
}

inline void ftq_epilogue_desc_init(ftq_epilogue *ep) {
    ftq_epilogue_init(ep);
}

inline ftq_buf mtl_buf_arg(const void *mtl_buf, size_t off) {
    if (mtl_buf != nullptr) {
        return ftq_buf_mtl(const_cast<void *>(mtl_buf), (uint64_t)off, FTQ_BUF_UNSIZED);
    }
    ftq_buf b{0u, (uint64_t)off, 0u};
    return b;
}

inline ftq_status validate_legacy_moe_desc(const ftq_moe_gemm_desc *desc) {
    if (!desc) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    const auto *raw = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = (uint32_t)sizeof(ftq_moe_gemm_desc); i < desc->struct_size; ++i) {
        if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

inline const ftq_epilogue *copy_epilogue_with_biases(const ftq_epilogue *ep, const ftq_weight *w_gate,
                                                     const void *bias_buf, size_t off_b,
                                                     const void *gbias_buf, size_t off_gb,
                                                     std::vector<uint8_t> &scratch,
                                                     ftq_epilogue &inline_ep) {
    if (!ep) return nullptr;
    ftq_epilogue *dst = nullptr;
    if (ep->struct_size <= sizeof(ftq_epilogue)) {
        std::memcpy(&inline_ep, ep, ep->struct_size);
        dst = &inline_ep;
    } else {
        scratch.resize(ep->struct_size);
        std::memcpy(scratch.data(), ep, ep->struct_size);
        dst = reinterpret_cast<ftq_epilogue *>(scratch.data());
    }
    if (w_gate) dst->w_gate = w_gate;
    if ((dst->flags & FTQ_EPI_EXT_UP) == 0u) {
        if (bias_buf != nullptr || off_b != 0u) dst->bias = mtl_buf_arg(bias_buf, off_b);
        if (gbias_buf != nullptr || off_gb != 0u) dst->gate_bias = mtl_buf_arg(gbias_buf, off_gb);
    }
    return dst;
}

inline ftq_status ftq_metal_tensor_create(ftq_ctx *ctx, const ftq_tensor *tv, ftq_weight **out) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    return ftq_weight_bind(ctx, &bd, out);
}

inline ftq_status ftq_metal_tensor_from_blob_buffer(ftq_ctx *ctx, const void *host_hdr64, void *mtl_buf,
                                                    size_t off, uint64_t sz, ftq_weight **out) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_DEFAULT;
    bd.host_hdr64 = static_cast<const uint8_t *>(host_hdr64);
    bd.blob = mtl_buf_arg(mtl_buf, off);
    bd.blob.size = sz;
    return ftq_weight_bind(ctx, &bd, out);
}

inline void ftq_metal_tensor_destroy(ftq_weight *w) {
    ftq_weight_destroy(w);
}

inline int ftq_metal_tensor_is_w8a8_eligible(const ftq_weight *w) {
    ftq_weight_info info{};
    ftq_weight_info_init(&info);
    if (ftq_weight_get_info(w, &info) != FTQ_OK) return 0;
    return (info.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u ? 1 : 0;
}

inline ftq_status ftq_metal_moe_table_from_blob_buffer(ftq_ctx *ctx, uint32_t n_slots,
                                                       const void *host_headers64, void *mtl_buf,
                                                       size_t off, uint64_t blob_stride_bytes,
                                                       ftq_moe_table **out) {
    ftq_moe_part_desc pd{};
    ftq_moe_part_desc_init(&pd);
    pd.base = mtl_buf_arg(mtl_buf, 0u);
    pd.offset = (uint64_t)off;
    pd.stride_bytes = blob_stride_bytes;

    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = n_slots;
    td.n_parts = 1u;
    td.parts = &pd;
    td.host_headers64 = static_cast<const uint8_t *>(host_headers64);
    return ftq_moe_table_create(ctx, &td, out);
}

inline void ftq_metal_moe_table_destroy(ftq_moe_table *t) {
    ftq_moe_table_destroy(t);
}

inline int ftq_metal_moe_table_is_w8a8_eligible(const ftq_moe_table *t) {
    ftq_moe_table_info info{};
    ftq_moe_table_info_init(&info);
    if (ftq_moe_table_get_info(t, 0u, &info) != FTQ_OK) return 0;
    return (info.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u ? 1 : 0;
}

inline int ftq_metal_moe_table_has_shared_rot_in(const ftq_moe_table *t) {
    ftq_moe_table_info info{};
    ftq_moe_table_info_init(&info);
    if (ftq_moe_table_get_info(t, 0u, &info) != FTQ_OK) return 0;
    return (info.caps & FTQ_MOE_CAP_SHARED_ROT_IN) != 0u ? 1 : 0;
}

inline int ftq_metal_moe_table_has_shared_rot_out(const ftq_moe_table *t) {
    ftq_moe_table_info info{};
    ftq_moe_table_info_init(&info);
    if (ftq_moe_table_get_info(t, 0u, &info) != FTQ_OK) return 0;
    return (info.caps & FTQ_MOE_CAP_SHARED_ROT_OUT) != 0u ? 1 : 0;
}

inline ftq_status ftq_metal_moe_table_shared_signs_in(const ftq_moe_table *t, void **out_buf, size_t *out_off) {
    ftq_moe_table_info info{};
    ftq_moe_table_info_init(&info);
    ftq_status st = ftq_moe_table_get_info(t, 0u, &info);
    if (st != FTQ_OK) return st;
    if (info.shared_signs_in.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    if (out_buf) *out_buf = (void *)(uintptr_t)info.shared_signs_in.handle;
    if (out_off) *out_off = (size_t)info.shared_signs_in.offset;
    return FTQ_OK;
}

inline ftq_status ftq_metal_moe_table_shared_signs_out(const ftq_moe_table *t, void **out_buf, size_t *out_off) {
    ftq_moe_table_info info{};
    ftq_moe_table_info_init(&info);
    ftq_status st = ftq_moe_table_get_info(t, 0u, &info);
    if (st != FTQ_OK) return st;
    if (info.shared_signs_out.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    if (out_buf) *out_buf = (void *)(uintptr_t)info.shared_signs_out.handle;
    if (out_off) *out_off = (size_t)info.shared_signs_out.offset;
    return FTQ_OK;
}

inline ftq_status ftq_metal_encode_gemv_f16(ftq_ctx *ctx, const ftq_weight *w, void *cmd_buf,
                                            const void *x_buf, size_t off_x, void *y_buf, size_t off_y) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F16;
    op.y_dtype = FTQ_DTYPE_F16;
    op.prec_flags = FTQ_PREC_ALLOW_FP16;
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_gemv_f32(ftq_ctx *ctx, const ftq_weight *w, void *cmd_buf,
                                            const void *x_buf, size_t off_x, void *y_buf, size_t off_y) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_gemm_f32(ftq_ctx *ctx, const ftq_weight *w, void *cmd_buf, uint32_t batch,
                                            const void *x_buf, size_t off_x, ptrdiff_t x_stride_bytes,
                                            void *y_buf, size_t off_y, ptrdiff_t y_stride_bytes, uint32_t gemm_flags) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = gemm_flags;
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    op.x_row_stride_bytes = (uint64_t)x_stride_bytes;
    op.y_row_stride_bytes = (uint64_t)y_stride_bytes;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_gemm_f32_with_epilogue(
    ftq_ctx *ctx, const ftq_weight *w, const ftq_weight *w_gate, void *cmd_buf, uint32_t batch,
    const void *x_buf, size_t off_x, ptrdiff_t x_stride_bytes,
    const void *bias_buf, size_t off_b, const void *gbias_buf, size_t off_gb,
    const ftq_epilogue *ep, void *y_buf, size_t off_y, ptrdiff_t y_stride_bytes, uint32_t gemm_flags) {
    ftq_epilogue inline_ep{};
    std::vector<uint8_t> scratch;
    const ftq_epilogue *ep_arg = copy_epilogue_with_biases(ep, w_gate, bias_buf, off_b, gbias_buf, off_gb, scratch, inline_ep);
    if (!ep_arg && (w_gate || bias_buf || off_b || gbias_buf || off_gb)) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = gemm_flags;
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    op.x_row_stride_bytes = (uint64_t)x_stride_bytes;
    op.y_row_stride_bytes = (uint64_t)y_stride_bytes;
    op.epilogue = ep_arg;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_moe_gemm_f32(
    ftq_ctx *ctx, const ftq_moe_table *tbl, void *cmd_buf, const ftq_moe_gemm_desc *desc,
    const void *ids_buf, size_t off_ids, const void *e2s_buf, size_t off_e2s,
    const void *x_buf, size_t off_x, void *y_buf, size_t off_y) {
    ftq_status dst = validate_legacy_moe_desc(desc);
    if (dst != FTQ_OK) return dst;
    ftq_moe_routed_op op{};
    ftq_moe_routed_op_init(&op);
    op.n_tokens = desc->n_tokens;
    op.top_k = desc->top_k;
    op.n_x_slots = desc->n_x_slots;
    op.n_logical_experts = desc->n_logical_experts;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = desc->prec_flags;
    op.output_mode = FTQ_MOE_OUT_SLOTS;
    op.flags = desc->moe_flags;
    op.ids = mtl_buf_arg(ids_buf, off_ids);
    op.expert_to_slot = mtl_buf_arg(e2s_buf, off_e2s);
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    op.ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op.ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op.x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op.x_token_stride_bytes = desc->x_token_stride_bytes;
    op.y_slot_stride_bytes = desc->y_slot_stride_bytes;
    op.y_token_stride_bytes = desc->y_token_stride_bytes;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &op);
}

inline ftq_status ftq_metal_encode_moe_gemm_f32_weighted_reduce(
    ftq_ctx *ctx, const ftq_moe_table *tbl, void *cmd_buf, const ftq_moe_gemm_desc *desc,
    const void *ids_buf, size_t off_ids, const void *e2s_buf, size_t off_e2s,
    const void *x_buf, size_t off_x, const void *probs_buf, size_t off_probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    const void *res_buf, size_t off_res, uint64_t res_row_stride_bytes,
    void *y_buf, size_t off_y, uint64_t y_row_stride_bytes) {
    ftq_status dst = validate_legacy_moe_desc(desc);
    if (dst != FTQ_OK) return dst;
    ftq_moe_routed_op op{};
    ftq_moe_routed_op_init(&op);
    op.n_tokens = desc->n_tokens;
    op.top_k = desc->top_k;
    op.n_x_slots = desc->n_x_slots;
    op.n_logical_experts = desc->n_logical_experts;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = desc->prec_flags;
    op.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
    op.flags = desc->moe_flags;
    op.ids = mtl_buf_arg(ids_buf, off_ids);
    op.expert_to_slot = mtl_buf_arg(e2s_buf, off_e2s);
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    op.probs = mtl_buf_arg(probs_buf, off_probs);
    op.residual = mtl_buf_arg(res_buf, off_res);
    op.ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op.ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op.x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op.x_token_stride_bytes = desc->x_token_stride_bytes;
    op.y_slot_stride_bytes = y_row_stride_bytes;
    op.probs_slot_stride_bytes = probs_slot_stride_bytes;
    op.probs_token_stride_bytes = probs_token_stride_bytes;
    op.residual_row_stride_bytes = res_row_stride_bytes;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 0u), &op);
}

inline ftq_status ftq_metal_encode_moe_gemm_f32_with_epilogue(
    ftq_ctx *ctx, const ftq_moe_table *tbl_up, const ftq_moe_table *tbl_gate, void *cmd_buf,
    const ftq_moe_gemm_desc *desc, const void *ids_buf, size_t off_ids,
    const void *e2s_buf, size_t off_e2s, const void *x_buf, size_t off_x,
    const void *bias_buf, size_t off_b, const void *gbias_buf, size_t off_gb,
    const ftq_epilogue *ep, void *y_buf, size_t off_y) {
    ftq_status dst = validate_legacy_moe_desc(desc);
    if (dst != FTQ_OK) return dst;
    ftq_epilogue inline_ep{};
    std::vector<uint8_t> scratch;
    const ftq_epilogue *ep_arg = copy_epilogue_with_biases(ep, nullptr, bias_buf, off_b, gbias_buf, off_gb, scratch, inline_ep);
    if (!ep_arg && (tbl_gate || bias_buf || off_b || gbias_buf || off_gb)) return FTQ_ERROR_INVALID_ARG;
    if (ep_arg && tbl_gate) {
        ftq_epilogue *mut = scratch.empty() ? &inline_ep : reinterpret_cast<ftq_epilogue *>(scratch.data());
        mut->gate_proj = ftq_proj(tbl_gate, 0u);
    }
    ftq_moe_routed_op op{};
    ftq_moe_routed_op_init(&op);
    op.n_tokens = desc->n_tokens;
    op.top_k = desc->top_k;
    op.n_x_slots = desc->n_x_slots;
    op.n_logical_experts = desc->n_logical_experts;
    op.x_dtype = FTQ_DTYPE_F32;
    op.y_dtype = FTQ_DTYPE_F32;
    op.prec_flags = desc->prec_flags;
    op.output_mode = FTQ_MOE_OUT_SLOTS;
    op.flags = desc->moe_flags;
    op.ids = mtl_buf_arg(ids_buf, off_ids);
    op.expert_to_slot = mtl_buf_arg(e2s_buf, off_e2s);
    op.x = mtl_buf_arg(x_buf, off_x);
    op.y = mtl_buf_arg(y_buf, off_y);
    op.ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op.ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op.x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op.x_token_stride_bytes = desc->x_token_stride_bytes;
    op.y_slot_stride_bytes = desc->y_slot_stride_bytes;
    op.y_token_stride_bytes = desc->y_token_stride_bytes;
    op.epilogue = ep_arg;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_moe_routed(ctx, &cmd, ftq_proj(tbl_up, 0u), &op);
}

inline ftq_status ftq_metal_encode_decode_f16(ftq_ctx *ctx, const ftq_weight *w, void *cmd_buf,
                                              void *dst_buf, size_t off_dst, ptrdiff_t stride_bytes,
                                              uint32_t dflags) {
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F16;
    op.domain = (dflags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = dflags;
    op.dst = mtl_buf_arg(dst_buf, off_dst);
    op.dst_row_stride_bytes = (uint64_t)stride_bytes;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_dequant_i8(ftq_ctx *ctx, const ftq_weight *w, void *cmd_buf,
                                               void *q8_buf, size_t off_q8, ptrdiff_t stride_bytes,
                                               void *sc_buf, size_t off_sc, uint32_t dflags) {
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_I8;
    op.domain = FTQ_DOMAIN_STORED;
    op.flags = dflags | FTQ_DECODE_KEEP_ROTATED;
    op.dst = mtl_buf_arg(q8_buf, off_q8);
    op.dst_scales = mtl_buf_arg(sc_buf, off_sc);
    op.dst_row_stride_bytes = (uint64_t)stride_bytes;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_get_rows_f32(ftq_ctx *ctx, const ftq_weight *w, void *cmd_buf,
                                                const void *ids_buf, size_t off_ids, uint32_t n_rows,
                                                void *dst_buf, size_t off_dst, ptrdiff_t stride_bytes) {
    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.n_rows = n_rows;
    op.dst_dtype = FTQ_DTYPE_F32;
    op.row_ids = mtl_buf_arg(ids_buf, off_ids);
    op.dst = mtl_buf_arg(dst_buf, off_dst);
    op.dst_row_stride_bytes = (uint64_t)stride_bytes;
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_get_rows(ctx, &cmd, w, &op);
}

inline ftq_status ftq_metal_encode_fwht128_batch_f32(ftq_ctx *ctx, void *cmd_buf,
                                                      void *buf, size_t off,
                                                      uint32_t batch, uint32_t padded_width,
                                                      const void *signs_buf, size_t signs_off, int pre_sign) {
    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F32;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = mtl_buf_arg(buf, off);
    op.signs = mtl_buf_arg(signs_buf, signs_off);
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_fwht128(ctx, &cmd, &op);
}

inline ftq_status ftq_metal_encode_fwht128_batch_f16(ftq_ctx *ctx, void *cmd_buf,
                                                      void *buf, size_t off,
                                                      uint32_t batch, uint32_t padded_width,
                                                      const void *signs_buf, size_t signs_off, int pre_sign) {
    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F16;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = mtl_buf_arg(buf, off);
    op.signs = mtl_buf_arg(signs_buf, signs_off);
    ftq_cmd cmd = ftq_cmd_metal(cmd_buf, nullptr, ftq_buf_null(), 0u);
    return ftq_fwht128(ctx, &cmd, &op);
}

ftq_status sync_decode_f32(ftq_ctx *ctx, const ftq_weight *w, float *dst, uint32_t dflags);
ftq_status sync_dequant_i8(ftq_ctx *ctx, const ftq_weight *w, int8_t *q8, float *sc);
ftq_status sync_gemv_f32(ftq_ctx *ctx, const ftq_weight *w, const float *x, float *y);
ftq_status sync_gemv_f16(ftq_ctx *ctx, const ftq_weight *w, const uint16_t *x, uint16_t *y, uint32_t prec_flags);
ftq_status alloc_shared_buf(ftq_ctx *ctx, size_t bytes, const void *init_data, ftq_buf *out_buf);
void       free_shared_buf(ftq_buf buf);
ftq_status sync_linear_f32(ftq_ctx *ctx, const ftq_weight *w, const ftq_weight *w_gate, uint32_t batch,
                           const float *x, float *y, uint32_t prec_flags, const ftq_epilogue *ep);
ftq_status sync_moe_routed_f32(ftq_ctx *ctx, ftq_projection proj, ftq_projection gate_proj,
                               uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
                               const int32_t *ids, const float *x, const float *probs, float *y,
                               uint32_t output_mode, uint32_t prec_flags, const ftq_epilogue *ep);

inline ftq_status ftq_metal_decode_f32(ftq_ctx *ctx, const ftq_weight *w, float *dst, uint32_t dflags) {
    return sync_decode_f32(ctx, w, dst, dflags);
}

inline ftq_status ftq_metal_dequant_i8(ftq_ctx *ctx, const ftq_weight *w, int8_t *q8, float *sc) {
    return sync_dequant_i8(ctx, w, q8, sc);
}

inline ftq_status ftq_metal_gemv_f32(ftq_ctx *ctx, const ftq_weight *w, const float *x, float *y) {
    return sync_gemv_f32(ctx, w, x, y);
}

inline ftq_status ftq_metal_gemv_f16(ftq_ctx *ctx, const ftq_weight *w, const uint16_t *x, uint16_t *y) {
    return sync_gemv_f16(ctx, w, x, y, FTQ_PREC_ALLOW_FP16);
}

} // namespace ftq_metal_test

using ftq_metal_test::ftq_metal_ctx;
using ftq_metal_test::ftq_metal_tensor;
using ftq_metal_test::ftq_metal_moe_table;
using ftq_metal_test::ftq_epilogue_desc;
using ftq_metal_test::ftq_moe_gemm_desc;
using ftq_metal_test::ftq_moe_gemm_desc_init;
using ftq_metal_test::ftq_epilogue_desc_init;
using ftq_metal_test::ftq_metal_tensor_create;
using ftq_metal_test::ftq_metal_tensor_from_blob_buffer;
using ftq_metal_test::ftq_metal_tensor_destroy;
using ftq_metal_test::ftq_metal_tensor_is_w8a8_eligible;
using ftq_metal_test::ftq_metal_moe_table_from_blob_buffer;
using ftq_metal_test::ftq_metal_moe_table_destroy;
using ftq_metal_test::ftq_metal_moe_table_is_w8a8_eligible;
using ftq_metal_test::ftq_metal_moe_table_has_shared_rot_in;
using ftq_metal_test::ftq_metal_moe_table_has_shared_rot_out;
using ftq_metal_test::ftq_metal_moe_table_shared_signs_in;
using ftq_metal_test::ftq_metal_moe_table_shared_signs_out;
using ftq_metal_test::ftq_metal_encode_gemv_f16;
using ftq_metal_test::ftq_metal_encode_gemv_f32;
using ftq_metal_test::ftq_metal_encode_gemm_f32;
using ftq_metal_test::ftq_metal_encode_gemm_f32_with_epilogue;
using ftq_metal_test::ftq_metal_encode_moe_gemm_f32;
using ftq_metal_test::ftq_metal_encode_moe_gemm_f32_weighted_reduce;
using ftq_metal_test::ftq_metal_encode_moe_gemm_f32_with_epilogue;
using ftq_metal_test::ftq_metal_encode_decode_f16;
using ftq_metal_test::ftq_metal_encode_dequant_i8;
using ftq_metal_test::ftq_metal_encode_get_rows_f32;
using ftq_metal_test::ftq_metal_encode_fwht128_batch_f32;
using ftq_metal_test::ftq_metal_encode_fwht128_batch_f16;
using ftq_metal_test::ftq_metal_decode_f32;
using ftq_metal_test::ftq_metal_dequant_i8;
using ftq_metal_test::ftq_metal_gemv_f32;
using ftq_metal_test::ftq_metal_gemv_f16;

#ifndef ftq_decode_f32
#define ftq_decode_f32 ftq_test::cpu_decode_f32
#endif
#ifndef ftq_decode_f16
#define ftq_decode_f16 ftq_test::cpu_decode_f16
#endif
#ifndef ftq_dequant_i8
#define ftq_dequant_i8 ftq_test::cpu_dequant_i8
#endif
#ifndef ftq_gemv_f32
#define ftq_gemv_f32 ftq_test::cpu_gemv_f32
#endif
#ifndef ftq_gemm_f32
#define ftq_gemm_f32 ftq_test::cpu_gemm_f32
#endif
#ifndef ftq_gemm_f32_with_epilogue
#define ftq_gemm_f32_with_epilogue ftq_test::cpu_gemm_f32_with_epilogue
#endif

#endif /* FTQ_TEST_METAL_V2_HELPERS_HPP */
