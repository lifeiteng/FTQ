// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TEST_CPU_V2_HELPERS_HPP
#define FTQ_TEST_CPU_V2_HELPERS_HPP

#include "ftq/ftq.hpp"
#include <cmath>
#include <cstring>
#include <vector>

namespace ftq_test {

inline ftq_cmd make_cpu_cmd(const ftq_exec *ex) {
    if (!ex) return ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
    ftq_buf ws = ex->ws ? ftq_buf_ptr(ex->ws, (uint64_t)ex->ws_bytes) : ftq_buf_null();
    return ftq_cmd_cpu(ex->pfor, ex->pfor_ctx, ex->n_workers, ws);
}

inline ftq_status cpu_decode_f32(const ftq_tensor *tv, uint32_t tr_b, uint32_t tr_e,
                                 float *dst, ptrdiff_t stride_b, uint32_t dflags,
                                 const ftq_exec *ex) {
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_ctx_create_cpu(nullptr, &ctx);
    if (st != FTQ_OK) return st;
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    ftq_weight *w = nullptr;
    st = ftq_weight_bind(ctx, &bd, &w);
    if (st == FTQ_OK) {
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.tile_row_begin = tr_b;
        op.tile_row_end = tr_e;
        op.dst_dtype = FTQ_DTYPE_F32;
        op.domain = (dflags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
        op.flags = dflags;
        op.dst = dst ? ftq_buf_ptr(dst, FTQ_BUF_UNSIZED) : ftq_buf_null();
        op.dst_row_stride_bytes = (uint64_t)stride_b;
        ftq_cmd cmd = make_cpu_cmd(ex);
        st = ftq_decode(ctx, &cmd, w, &op);
        ftq_weight_destroy(w);
    }
    ftq_ctx_destroy(ctx);
    return st;
}

inline ftq_status cpu_decode_f16(const ftq_tensor *tv, uint32_t tr_b, uint32_t tr_e,
                                 uint16_t *dst, ptrdiff_t stride_b, uint32_t dflags,
                                 const ftq_exec *ex) {
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_ctx_create_cpu(nullptr, &ctx);
    if (st != FTQ_OK) return st;
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    ftq_weight *w = nullptr;
    st = ftq_weight_bind(ctx, &bd, &w);
    if (st == FTQ_OK) {
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.tile_row_begin = tr_b;
        op.tile_row_end = tr_e;
        op.dst_dtype = FTQ_DTYPE_F16;
        op.domain = (dflags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
        op.flags = dflags;
        op.dst = dst ? ftq_buf_ptr(dst, FTQ_BUF_UNSIZED) : ftq_buf_null();
        op.dst_row_stride_bytes = (uint64_t)stride_b;
        ftq_cmd cmd = make_cpu_cmd(ex);
        st = ftq_decode(ctx, &cmd, w, &op);
        ftq_weight_destroy(w);
    }
    ftq_ctx_destroy(ctx);
    return st;
}

inline ftq_status cpu_dequant_i8(const ftq_tensor *tv, uint32_t tr_b, uint32_t tr_e,
                                 int8_t *dst_q8, ptrdiff_t stride_b, float *dst_sc,
                                 uint32_t dflags, const ftq_exec *ex) {
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_ctx_create_cpu(nullptr, &ctx);
    if (st != FTQ_OK) return st;
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    ftq_weight *w = nullptr;
    st = ftq_weight_bind(ctx, &bd, &w);
    if (st == FTQ_OK) {
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.tile_row_begin = tr_b;
        op.tile_row_end = tr_e;
        op.dst_dtype = FTQ_DTYPE_I8;
        op.domain = FTQ_DOMAIN_STORED;
        op.flags = dflags | FTQ_DECODE_KEEP_ROTATED;
        op.dst = dst_q8 ? ftq_buf_ptr(dst_q8, FTQ_BUF_UNSIZED) : ftq_buf_null();
        op.dst_scales = dst_sc ? ftq_buf_ptr(dst_sc, FTQ_BUF_UNSIZED) : ftq_buf_null();
        op.dst_row_stride_bytes = (uint64_t)stride_b;
        ftq_cmd cmd = make_cpu_cmd(ex);
        st = ftq_decode(ctx, &cmd, w, &op);
        ftq_weight_destroy(w);
    }
    ftq_ctx_destroy(ctx);
    return st;
}

inline ftq_status cpu_gemv_f32(const ftq_tensor *tv, const float *x, float *y, const ftq_exec *ex) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x = x ? ftq_buf_ptr(x, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.y = y ? ftq_buf_ptr(y, FTQ_BUF_UNSIZED) : ftq_buf_null();
    ftq_cmd cmd = make_cpu_cmd(ex);
    return ftq_cpu_linear_view(tv, nullptr, &op, &cmd);
}

inline ftq_status cpu_gemm_f32(const ftq_tensor *tv, uint32_t batch, const float *x, ptrdiff_t xs,
                               float *y, ptrdiff_t ys, const ftq_exec *ex) {
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.x = x ? ftq_buf_ptr(x, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.y = y ? ftq_buf_ptr(y, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.x_row_stride_bytes = (uint64_t)xs;
    op.y_row_stride_bytes = (uint64_t)ys;
    ftq_cmd cmd = make_cpu_cmd(ex);
    return ftq_cpu_linear_view(tv, nullptr, &op, &cmd);
}

inline ftq_status cpu_gemm_f32_with_epilogue(const ftq_tensor *w, const ftq_tensor *w_gate,
                                             uint32_t batch, const float *x, ptrdiff_t xs,
                                             const void *bias, const void *gate_bias,
                                             const ftq_epilogue *ep, float *y, ptrdiff_t ys,
                                             const ftq_exec *ex) {
    ftq_epilogue ep_copy{};
    std::vector<uint8_t> ext_buf;
    const ftq_epilogue *ep_arg = nullptr;
    if (ep) {
        if (ep->struct_size <= sizeof(ftq_epilogue)) {
            std::memcpy(&ep_copy, ep, ep->struct_size);
            if (bias) ep_copy.bias = ftq_buf_ptr(bias, FTQ_BUF_UNSIZED);
            if (gate_bias) ep_copy.gate_bias = ftq_buf_ptr(gate_bias, FTQ_BUF_UNSIZED);
            ep_arg = &ep_copy;
        } else {
            ext_buf.resize(ep->struct_size);
            std::memcpy(ext_buf.data(), ep, ep->struct_size);
            auto *ep_ext = reinterpret_cast<ftq_epilogue *>(ext_buf.data());
            if (bias) ep_ext->bias = ftq_buf_ptr(bias, FTQ_BUF_UNSIZED);
            if (gate_bias) ep_ext->gate_bias = ftq_buf_ptr(gate_bias, FTQ_BUF_UNSIZED);
            ep_arg = ep_ext;
        }
    }
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.x = x ? ftq_buf_ptr(x, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.y = y ? ftq_buf_ptr(y, FTQ_BUF_UNSIZED) : ftq_buf_null();
    op.x_row_stride_bytes = (uint64_t)xs;
    op.y_row_stride_bytes = (uint64_t)ys;
    op.epilogue = ep_arg;
    ftq_cmd cmd = make_cpu_cmd(ex);
    return ftq_cpu_linear_view(w, w_gate, &op, &cmd);
}

inline ftq_status cpu_get_rows_f32(const ftq_tensor *tv, const int32_t *ids, uint32_t n_rows,
                                   float *dst, ptrdiff_t stride_b, uint32_t flags, const ftq_exec *ex) {
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_ctx_create_cpu(nullptr, &ctx);
    if (st != FTQ_OK) return st;
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    ftq_weight *w = nullptr;
    st = ftq_weight_bind(ctx, &bd, &w);
    if (st == FTQ_OK) {
        ftq_get_rows_op op{};
        ftq_get_rows_op_init(&op);
        op.n_rows = n_rows;
        op.dst_dtype = FTQ_DTYPE_F32;
        op.flags = flags;
        op.row_ids = ids ? ftq_buf_ptr(ids, (uint64_t)n_rows * sizeof(int32_t)) : ftq_buf_null();
        op.dst = dst ? ftq_buf_ptr(dst, FTQ_BUF_UNSIZED) : ftq_buf_null();
        op.dst_row_stride_bytes = (uint64_t)stride_b;
        ftq_cmd cmd = make_cpu_cmd(ex);
        st = ftq_get_rows(ctx, &cmd, w, &op);
        ftq_weight_destroy(w);
    }
    ftq_ctx_destroy(ctx);
    return st;
}

inline ftq_status cpu_get_rows_f16(const ftq_tensor *tv, const int32_t *ids, uint32_t n_rows,
                                   uint16_t *dst, ptrdiff_t stride_b, uint32_t flags, const ftq_exec *ex) {
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_ctx_create_cpu(nullptr, &ctx);
    if (st != FTQ_OK) return st;
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = tv;
    ftq_weight *w = nullptr;
    st = ftq_weight_bind(ctx, &bd, &w);
    if (st == FTQ_OK) {
        ftq_get_rows_op op{};
        ftq_get_rows_op_init(&op);
        op.n_rows = n_rows;
        op.dst_dtype = FTQ_DTYPE_F16;
        op.flags = flags;
        op.row_ids = ids ? ftq_buf_ptr(ids, (uint64_t)n_rows * sizeof(int32_t)) : ftq_buf_null();
        op.dst = dst ? ftq_buf_ptr(dst, FTQ_BUF_UNSIZED) : ftq_buf_null();
        op.dst_row_stride_bytes = (uint64_t)stride_b;
        ftq_cmd cmd = make_cpu_cmd(ex);
        st = ftq_get_rows(ctx, &cmd, w, &op);
        ftq_weight_destroy(w);
    }
    ftq_ctx_destroy(ctx);
    return st;
}

} // namespace ftq_test

#endif /* FTQ_TEST_CPU_V2_HELPERS_HPP */
