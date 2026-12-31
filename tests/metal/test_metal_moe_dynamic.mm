// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_metal.h"
#include "../cpu/test_cpu_v2_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define MDCHECK(cond, msg)                                                                  \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace ftq_metal_test {

ftq_status sync_decode_f32(ftq_ctx *ctx, const ftq_weight *w, float *dst, uint32_t dflags) {
    if (!ctx || !w || !dst) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const uint32_t rows = (dflags & FTQ_DECODE_PADDED) ? wi.padded_rows : wi.fmt.rows;
    const uint32_t cols = (dflags & FTQ_DECODE_PADDED) ? wi.padded_cols : wi.fmt.cols;
    const size_t bytes = size_t(rows) * size_t(cols) * sizeof(float);
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bdst = [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.dst_dtype = FTQ_DTYPE_F32;
        op.domain = (dflags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
        op.flags = dflags;
        op.dst = ftq_buf_mtl((__bridge void *)bdst, 0u, bdst.length);
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, ftq_buf_null(), 0u);
        st = ftq_decode(ctx, &fcmd, w, &op);
        if (st != FTQ_OK) return st;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
        std::memcpy(dst, bdst.contents, bytes);
    }
    return FTQ_OK;
}

ftq_status sync_dequant_i8(ftq_ctx *ctx, const ftq_weight *w, int8_t *q8, float *sc) {
    if (!ctx || !w || !q8 || !sc) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const size_t qbytes = size_t(wi.fmt.rows) * size_t(wi.fmt.cols);
    const size_t sbytes = size_t(wi.fmt.rows) * sizeof(float);
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bq = [dev newBufferWithLength:std::max<size_t>(qbytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:std::max<size_t>(sbytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.dst_dtype = FTQ_DTYPE_I8;
        op.domain = FTQ_DOMAIN_STORED;
        op.flags = FTQ_DECODE_KEEP_ROTATED;
        op.dst = ftq_buf_mtl((__bridge void *)bq, 0u, bq.length);
        op.dst_scales = ftq_buf_mtl((__bridge void *)bs, 0u, bs.length);
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, ftq_buf_null(), 0u);
        st = ftq_decode(ctx, &fcmd, w, &op);
        if (st != FTQ_OK) return st;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
        std::memcpy(q8, bq.contents, qbytes);
        std::memcpy(sc, bs.contents, sbytes);
    }
    return FTQ_OK;
}

ftq_status sync_gemv_f32(ftq_ctx *ctx, const ftq_weight *w, const float *x, float *y) {
    if (!ctx || !w || !x || !y) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const size_t xbytes = size_t(wi.fmt.cols) * sizeof(float);
    const size_t ybytes = size_t(wi.fmt.rows) * sizeof(float);
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:xbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_linear_op op{};
        ftq_linear_op_init(&op);
        op.batch = 1u;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
        op.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, ftq_buf_null(), 0u);
        st = ftq_linear(ctx, &fcmd, w, &op);
        if (st != FTQ_OK) return st;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
        std::memcpy(y, by.contents, ybytes);
    }
    return FTQ_OK;
}

ftq_status sync_gemv_f16(ftq_ctx *ctx, const ftq_weight *w, const uint16_t *x, uint16_t *y, uint32_t prec_flags) {
    if (!ctx || !w || !x || !y) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const size_t xbytes = size_t(wi.fmt.cols) * sizeof(uint16_t);
    const size_t ybytes = size_t(wi.fmt.rows) * sizeof(uint16_t);
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:xbytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:ybytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_linear_op op{};
        ftq_linear_op_init(&op);
        op.batch = 1u;
        op.x_dtype = FTQ_DTYPE_F16;
        op.y_dtype = FTQ_DTYPE_F16;
        op.prec_flags = prec_flags;
        op.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
        op.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, ftq_buf_null(), 0u);
        st = ftq_linear(ctx, &fcmd, w, &op);
        if (st != FTQ_OK) return st;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
        std::memcpy(y, by.contents, ybytes);
    }
    return FTQ_OK;
}

ftq_status alloc_shared_buf(ftq_ctx *ctx, size_t bytes, const void *init_data, ftq_buf *out_buf) {
    if (!ctx || !out_buf) return FTQ_ERROR_INVALID_ARG;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        if (!dev) return FTQ_ERROR_BACKEND;
        const size_t alloc_len = std::max<size_t>(bytes, 16u);
        id<MTLBuffer> mb = [dev newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!mb) return FTQ_ERROR_BACKEND;
        if (init_data && bytes > 0u) std::memcpy(mb.contents, init_data, bytes);
        const void *retained = CFBridgingRetain(mb);
        *out_buf = ftq_buf_mtl(const_cast<void *>(retained), 0u, alloc_len);
    }
    return FTQ_OK;
}

void free_shared_buf(ftq_buf buf) {
    if (buf.handle != 0u) {
        id obj = CFBridgingRelease(reinterpret_cast<CFTypeRef>(static_cast<uintptr_t>(buf.handle)));
        (void)obj;
    }
}

ftq_status sync_linear_f32(ftq_ctx *ctx, const ftq_weight *w, const ftq_weight *w_gate, uint32_t batch,
                           const float *x, float *y, uint32_t prec_flags, const ftq_epilogue *ep) {
    if (!ctx || !w || !x || !y || batch == 0u) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const bool packed_glu = (ep && (ep->flags & FTQ_EPI_PACKED_GATE_UP) != 0u);
    const uint32_t out_rows = packed_glu ? (wi.fmt.rows / 2u) : wi.fmt.rows;
    const size_t xbytes = size_t(batch) * size_t(wi.fmt.cols) * sizeof(float);
    const size_t ybytes = size_t(batch) * size_t(out_rows) * sizeof(float);
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:std::max<size_t>(xbytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:std::max<size_t>(ybytes, 16u) options:MTLResourceStorageModeShared];
        ftq_epilogue ep_local{};
        if (ep) {
            ep_local = *ep;
            if (w_gate) ep_local.w_gate = w_gate;
        }
        ftq_linear_op op{};
        ftq_linear_op_init(&op);
        op.batch = batch;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.prec_flags = prec_flags;
        op.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
        op.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
        op.epilogue = ep ? &ep_local : nullptr;

        ftq_op_check_arg ca{};
        ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
        ca.weight = w;
        ca.op_desc = &op;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        st = ftq_op_check(ctx, &ca, &req);
        if (st != FTQ_OK) return st;
        id<MTLBuffer> bscr = (req.scratch_bytes > 0u)
            ? [dev newBufferWithLength:size_t(req.scratch_bytes) options:MTLResourceStorageModePrivate]
            : nil;
        ftq_buf scr = bscr ? ftq_buf_mtl((__bridge void *)bscr, 0u, bscr.length) : ftq_buf_null();

        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, scr, 0u);
        st = ftq_linear(ctx, &fcmd, w, &op);
        if (st != FTQ_OK) return st;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
        std::memcpy(y, by.contents, ybytes);
    }
    return FTQ_OK;
}

ftq_status sync_moe_routed_f32(ftq_ctx *ctx, ftq_projection proj, ftq_projection gate_proj,
                               uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
                               const int32_t *ids, const float *x, const float *probs, float *y,
                               uint32_t output_mode, uint32_t prec_flags, const ftq_epilogue *ep) {
    if (!ctx || !proj.table || !ids || !x || !y || n_tokens == 0u || top_k == 0u) return FTQ_ERROR_INVALID_ARG;
    ftq_moe_table_info ti{};
    ftq_moe_table_info_init(&ti);
    ftq_status st = ftq_moe_table_get_info(proj.table, proj.part, &ti);
    if (st != FTQ_OK) return st;
    const bool packed_glu = (ep && (ep->flags & FTQ_EPI_PACKED_GATE_UP) != 0u);
    const uint32_t out_rows = packed_glu ? (ti.rows / 2u) : ti.rows;
    const size_t ids_bytes = size_t(n_tokens) * size_t(top_k) * sizeof(int32_t);
    const size_t x_bytes = size_t(n_tokens) * size_t(n_x_slots) * size_t(ti.cols) * sizeof(float);
    const size_t y_elems = (output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE)
        ? (size_t(n_tokens) * size_t(out_rows))
        : (size_t(n_tokens) * size_t(top_k) * size_t(out_rows));
    const size_t y_bytes = y_elems * sizeof(float);
    const size_t p_bytes = size_t(n_tokens) * size_t(top_k) * sizeof(float);
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLBuffer> bids = [dev newBufferWithBytes:ids length:std::max<size_t>(ids_bytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:std::max<size_t>(x_bytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:std::max<size_t>(y_bytes, 16u) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bp = probs ? [dev newBufferWithBytes:probs length:std::max<size_t>(p_bytes, 16u) options:MTLResourceStorageModeShared] : nil;

        ftq_epilogue ep_local{};
        if (ep) {
            ep_local = *ep;
            if (gate_proj.table) ep_local.gate_proj = gate_proj;
        }
        ftq_moe_routed_op op{};
        ftq_moe_routed_op_init(&op);
        op.n_tokens = n_tokens;
        op.top_k = top_k;
        op.n_x_slots = n_x_slots;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.prec_flags = prec_flags;
        op.output_mode = output_mode;
        op.ids = ftq_buf_mtl((__bridge void *)bids, 0u, bids.length);
        op.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
        op.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
        if (bp) op.probs = ftq_buf_mtl((__bridge void *)bp, 0u, bp.length);
        op.epilogue = ep ? &ep_local : nullptr;

        ftq_op_check_arg ca{};
        ftq_op_check_arg_init(&ca, FTQ_OP_MOE_ROUTED);
        ca.moe_proj = proj;
        ca.op_desc = &op;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        st = ftq_op_check(ctx, &ca, &req);
        if (st != FTQ_OK) return st;
        id<MTLBuffer> bscr = (req.scratch_bytes > 0u)
            ? [dev newBufferWithLength:size_t(req.scratch_bytes) options:MTLResourceStorageModePrivate]
            : nil;
        ftq_buf scr = bscr ? ftq_buf_mtl((__bridge void *)bscr, 0u, bscr.length) : ftq_buf_null();

        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, scr, 0u);
        st = ftq_moe_routed(ctx, &fcmd, proj, &op);
        if (st != FTQ_OK) return st;
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
        std::memcpy(y, by.contents, y_bytes);
    }
    return FTQ_OK;
}

} // namespace ftq_metal_test

int ftq_test_metal_moe_dynamic(void) {
    @autoreleasepool {
        ftq_ctx *ctx = nullptr;
        ftq_status st = ftq_ctx_create_metal(nullptr, &ctx);
        if (st == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
            std::printf("[SKIP] Metal dynamic MoE test skipped (no Metal GPU)\n");
            return 0;
        }
        MDCHECK(st == FTQ_OK && ctx != nullptr, "ftq_ctx_create_metal");
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        MDCHECK(dev != nil && queue != nil, "MTLDevice / queue");

        ftq::ThreadPool pool(4);
        const uint32_t E = 6u, SLOTS = 4u, R = 64u, C = 128u, T = 4u, TOPK = 2u;
        const uint16_t rate = FTQ_BPW_2_125;

        auto make_blobs = [&](uint32_t seed_base, uint32_t rows, uint32_t cols,
                              std::vector<std::vector<uint8_t>> &blobs,
                              std::vector<ftq_tensor> &views, std::vector<ftq::OwnedTensor> &holders) {
            blobs.resize(E);
            views.resize(E);
            holders.clear();
            holders.reserve(E);
            for (uint32_t e = 0; e < E; ++e) {
                std::vector<float> W((size_t)rows * cols);
                for (size_t i = 0; i < W.size(); ++i) {
                    W[i] = 0.25f * std::sin((float)(i * 11u + (e + seed_base) * 97u + 3u));
                }
                holders.push_back(ftq::encode_f32(W.data(), rows, cols, rate, 0u, FTQ_QUALITY_FAST, &pool));
                auto tv = holders.back().view();
                uint64_t bsz = 0u;
                ftq_blob_size(&tv, &bsz);
                blobs[e].resize(bsz);
                ftq_blob_write(&tv, blobs[e].data(), bsz, &bsz);
                ftq_blob_read_nocrc(blobs[e].data(), bsz, &views[e]);
            }
        };

        std::vector<ftq::OwnedTensor> hold_g, hold_u, hold_d;
        std::vector<std::vector<uint8_t>> blobs_g, blobs_u, blobs_d;
        std::vector<ftq_tensor> views_g, views_u, views_d;
        make_blobs(10u, R, C, blobs_g, views_g, hold_g);
        make_blobs(100u, R, C, blobs_u, views_u, hold_u);
        make_blobs(200u, C, R, blobs_d, views_d, hold_d);

        const uint64_t blob_b_gu = blobs_g[0].size();
        const uint64_t blob_b_d = blobs_d[0].size();
        const uint64_t slot_stride = (blob_b_gu * 2ull + blob_b_d + 255ull) & ~255ull;
        id<MTLBuffer> arena = [dev newBufferWithLength:SLOTS * slot_stride options:MTLResourceStorageModeShared];
        MDCHECK(arena != nil, "arena MTLBuffer");

        ftq_moe_class_desc cls_gu{}, cls_dn{};
        MDCHECK(ftq_moe_class_desc_from_header(blobs_g[0].data(), &cls_gu) == FTQ_OK, "cls_gu");
        MDCHECK(ftq_moe_class_desc_from_header(blobs_d[0].data(), &cls_dn) == FTQ_OK, "cls_dn");

        /* Negative class validation */
        {
            ftq_moe_class_desc bad_cls = cls_gu;
            bad_cls.flags = FTQ_FLAG_ROT_IN_128;
            ftq_moe_part_desc bad_pd{};
            ftq_moe_part_desc_init(&bad_pd);
            bad_pd.cls = bad_cls;
            ftq_buf chunk = ftq_buf_mtl((__bridge void *)arena, 0u, arena.length);
            ftq_moe_table_desc bad_td{};
            ftq_moe_table_desc_init(&bad_td);
            bad_td.mode = FTQ_MOE_TABLE_DYNAMIC;
            bad_td.n_slots = SLOTS;
            bad_td.n_parts = 1u;
            bad_td.n_chunks = 1u;
            bad_td.parts = &bad_pd;
            bad_td.chunks = &chunk;
            ftq_moe_table *bad_tbl = nullptr;
            MDCHECK(ftq_moe_table_create(ctx, &bad_td, &bad_tbl) == FTQ_ERROR_UNSUPPORTED,
                    "reject rotated dynamic class");
        }

        /* 1. Unified 3-part dynamic bundle (part 0 = gate, part 1 = up, part 2 = down) */
        ftq_moe_part_desc parts_all[3]{};
        for (int p = 0; p < 3; ++p) ftq_moe_part_desc_init(&parts_all[p]);
        parts_all[0].cls = cls_gu;
        parts_all[1].cls = cls_gu;
        parts_all[2].cls = cls_dn;
        ftq_buf arena_chunk = ftq_buf_mtl((__bridge void *)arena, 0u, arena.length);
        ftq_moe_table_desc td_all{};
        ftq_moe_table_desc_init(&td_all);
        td_all.mode = FTQ_MOE_TABLE_DYNAMIC;
        td_all.n_slots = SLOTS;
        td_all.n_parts = 3u;
        td_all.n_chunks = 1u;
        td_all.parts = parts_all;
        td_all.chunks = &arena_chunk;
        td_all.generation = 1u;

        ftq_moe_table *tbl_all = nullptr;
        MDCHECK(ftq_moe_table_create(ctx, &td_all, &tbl_all) == FTQ_OK && tbl_all != nullptr, "dyn 3-part bundle");
        ftq_moe_table_info tinfo{};
        ftq_moe_table_info_init(&tinfo);
        MDCHECK(ftq_moe_table_get_info(tbl_all, 0u, &tinfo) == FTQ_OK &&
                (tinfo.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u &&
                tinfo.n_parts == 3u && tinfo.is_dynamic == 1u,
                "dyn 2.125 bpw 3-part w8a8 eligible");

        /* Reject rate mismatch in bundle update_slot & verify atomic quarantine report */
        {
            std::vector<float> Wbad((size_t)R * C, 0.1f);
            auto ebad = ftq::encode_f32(Wbad.data(), R, C, FTQ_BPW_4_000, 0u, FTQ_QUALITY_FAST, &pool);
            auto tv_bad = ebad.view();
            uint64_t bsz = 0u;
            ftq_blob_size(&tv_bad, &bsz);
            std::vector<uint8_t> bbad(bsz);
            ftq_blob_write(&tv_bad, bbad.data(), bsz, &bsz);

            ftq_slot_part_span ups[3]{};
            for (int p = 0; p < 3; ++p) ftq_slot_part_span_init(&ups[p]);
            ups[0].hdr64 = blobs_g[0].data(); ups[0].byte_offset = 0u; ups[0].max_blob_bytes = blob_b_gu;
            ups[1].hdr64 = bbad.data();     ups[1].byte_offset = blob_b_gu; ups[1].max_blob_bytes = bsz;
            ups[2].hdr64 = blobs_d[0].data(); ups[2].byte_offset = 2u * blob_b_gu; ups[2].max_blob_bytes = blob_b_d;
            ftq_slot_update_report rep{};
            ftq_slot_update_report_init(&rep);
            MDCHECK(ftq_moe_table_update_slot(tbl_all, 0u, 2u, ups, 3u, &rep) == FTQ_ERROR_UNSUPPORTED,
                    "reject rate mismatch on part 1 in bundle update_slot");
            MDCHECK(rep.failed_part_index == 1u && rep.slot_quarantined == 1u &&
                    rep.part_status[0] == FTQ_OK && rep.part_status[1] == FTQ_ERROR_UNSUPPORTED,
                    "bundle update_slot quarantines slot and reports failed_part_index==1");
        }

        /* Encode BEFORE populating slots (mirrors segmented arena pre-encoding) */
        std::vector<float> h_x((size_t)T * C);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.4f * std::cos((float)(i * 5u + 1u));
        std::vector<int32_t> h_ids = {0, 3, 2, 5, 1, 4, 3, 0}; /* [T, TOPK] */
        std::vector<float> h_probs = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f};
        std::vector<float> h_res((size_t)T * C, 0.125f);
        std::vector<int32_t> h_e2s = {0, -1, 1, 2, -1, 3};

        id<MTLBuffer> bx = [dev newBufferWithBytes:h_x.data() length:h_x.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bids = [dev newBufferWithBytes:h_ids.data() length:h_ids.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bprobs = [dev newBufferWithBytes:h_probs.data() length:h_probs.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bres = [dev newBufferWithBytes:h_res.data() length:h_res.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> be2s = [dev newBufferWithBytes:h_e2s.data() length:h_e2s.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bh = [dev newBufferWithLength:(size_t)T * TOPK * R * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)T * C * sizeof(float) options:MTLResourceStorageModeShared];

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        ep.gate_proj = ftq_proj(tbl_all, 0u);

        ftq_moe_routed_op gu_op{};
        ftq_moe_routed_op_init(&gu_op);
        gu_op.n_tokens = T;
        gu_op.top_k = TOPK;
        gu_op.n_x_slots = 1u;
        gu_op.n_logical_experts = E;
        gu_op.x_dtype = FTQ_DTYPE_F32;
        gu_op.y_dtype = FTQ_DTYPE_F32;
        gu_op.prec_flags = FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
        gu_op.output_mode = FTQ_MOE_OUT_SLOTS;
        gu_op.ids = ftq_buf_mtl((__bridge void *)bids, 0u, bids.length);
        gu_op.expert_to_slot = ftq_buf_mtl((__bridge void *)be2s, 0u, be2s.length);
        gu_op.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
        gu_op.y = ftq_buf_mtl((__bridge void *)bh, 0u, bh.length);
        gu_op.epilogue = &ep;

        ftq_moe_routed_op dn_op{};
        ftq_moe_routed_op_init(&dn_op);
        dn_op.n_tokens = T;
        dn_op.top_k = TOPK;
        dn_op.n_x_slots = TOPK;
        dn_op.n_logical_experts = E;
        dn_op.x_dtype = FTQ_DTYPE_F32;
        dn_op.y_dtype = FTQ_DTYPE_F32;
        dn_op.prec_flags = FTQ_PREC_ALLOW_FP16;
        dn_op.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
        dn_op.ids = gu_op.ids;
        dn_op.expert_to_slot = gu_op.expert_to_slot;
        dn_op.x = ftq_buf_mtl((__bridge void *)bh, 0u, bh.length);
        dn_op.probs = ftq_buf_mtl((__bridge void *)bprobs, 0u, bprobs.length);
        dn_op.residual = ftq_buf_mtl((__bridge void *)bres, 0u, bres.length);
        dn_op.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);

        /* Verify ftq_op_check on dynamic MoE bundle */
        ftq_op_check_arg chk{};
        ftq_op_check_arg_init(&chk, FTQ_OP_MOE_ROUTED);
        chk.moe_proj = ftq_proj(tbl_all, 1u);
        chk.op_desc = &gu_op;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        MDCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u,
                "ftq_op_check accepts 3-part dynamic bundle");

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        ftq_cmd fcmd = ftq_cmd_metal((__bridge void *)cmd, nullptr, ftq_buf_null(), 0u);
        MDCHECK(ftq_moe_routed(ctx, &fcmd, ftq_proj(tbl_all, 1u), &gu_op) == FTQ_OK,
                "encode 3-part dynamic dual-swiglu before populate");
        MDCHECK(ftq_moe_routed(ctx, &fcmd, ftq_proj(tbl_all, 2u), &dn_op) == FTQ_OK,
                "encode 3-part dynamic weighted_reduce before populate");

        /* Populate all 3 parts per slot concurrently from 2 threads after command buffer encoding */
        const uint32_t slot_exp[4] = {0u, 2u, 3u, 5u};
        std::atomic<int> update_err{0};
        auto populate_pair = [&](uint32_t s_begin, uint32_t s_end) {
            uint8_t *ap = static_cast<uint8_t *>(arena.contents);
            for (uint32_t s = s_begin; s < s_end; ++s) {
                uint32_t e = slot_exp[s];
                size_t off_g = size_t(s) * size_t(slot_stride);
                size_t off_u = off_g + size_t(blob_b_gu);
                size_t off_d = off_u + size_t(blob_b_gu);
                std::memcpy(ap + off_g, blobs_g[e].data(), blob_b_gu);
                std::memcpy(ap + off_u, blobs_u[e].data(), blob_b_gu);
                std::memcpy(ap + off_d, blobs_d[e].data(), blob_b_d);

                ftq_slot_part_span ups[3]{};
                for (int p = 0; p < 3; ++p) ftq_slot_part_span_init(&ups[p]);
                ups[0].hdr64 = blobs_g[e].data(); ups[0].byte_offset = off_g; ups[0].max_blob_bytes = blob_b_gu;
                ups[1].hdr64 = blobs_u[e].data(); ups[1].byte_offset = off_u; ups[1].max_blob_bytes = blob_b_gu;
                ups[2].hdr64 = blobs_d[e].data(); ups[2].byte_offset = off_d; ups[2].max_blob_bytes = blob_b_d;
                if (ftq_moe_table_update_slot(tbl_all, s, uint64_t(10u + s), ups, 3u, nullptr) != FTQ_OK) {
                    update_err.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        std::thread t0(populate_pair, 0u, 2u);
        std::thread t1(populate_pair, 2u, 4u);
        t0.join();
        t1.join();
        MDCHECK(update_err.load() == 0, "concurrent 3-part update_slot succeeded");

        [cmd commit];
        [cmd waitUntilCompleted];
        MDCHECK(cmd.status == MTLCommandBufferStatusCompleted, "dynamic MoE cmd completed");

        /* CPU reference */
        const float *gpu_y = static_cast<const float *>(by.contents);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> ref_row(h_res.begin() + (size_t)t * C, h_res.begin() + (size_t)(t + 1u) * C);
            for (uint32_t s = 0; s < TOPK; ++s) {
                int32_t eid = h_ids[(size_t)t * TOPK + s];
                if (h_e2s[eid] < 0) continue;
                std::vector<float> h_cpu(R), d_cpu(C);
                ftq_epilogue cpu_ep{};
                ftq_epilogue_init(&cpu_ep);
                cpu_ep.glu_op = FTQ_GLU_SWIGLU;
                MDCHECK(ftq_test::cpu_gemm_f32_with_epilogue(
                            &views_u[eid], &views_g[eid], 1u,
                            h_x.data() + (size_t)t * C, (ptrdiff_t)(C * sizeof(float)),
                            nullptr, nullptr, &cpu_ep, h_cpu.data(), (ptrdiff_t)(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ep");
                MDCHECK(ftq_test::cpu_gemm_f32(
                            &views_d[eid], 1u, h_cpu.data(), (ptrdiff_t)(R * sizeof(float)),
                            d_cpu.data(), (ptrdiff_t)(C * sizeof(float)), nullptr) == FTQ_OK, "cpu dn");
                float p = h_probs[(size_t)t * TOPK + s];
                for (uint32_t c = 0; c < C; ++c) ref_row[c] += p * d_cpu[c];
            }
            double err2 = 0.0, norm2 = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double d = double(gpu_y[(size_t)t * C + c]) - double(ref_row[c]);
                err2 += d * d;
                norm2 += double(ref_row[c]) * double(ref_row[c]);
            }
            double rel = std::sqrt(err2 / (norm2 + 1e-30));
            MDCHECK(rel < 1e-2, "dynamic 3-part Metal MoE matches CPU reference");
        }

        /* Atomic bundle evict_slot + refill */
        {
            ftq_slot_update_report ev_rep{};
            ftq_slot_update_report_init(&ev_rep);
            MDCHECK(ftq_moe_table_evict_slot(tbl_all, 0u, 20u, &ev_rep) == FTQ_OK &&
                    ev_rep.slot_quarantined == 0u && ev_rep.failed_part_index == UINT32_MAX,
                    "bundle evict_slot 0");
            uint8_t *ap = static_cast<uint8_t *>(arena.contents);
            std::memcpy(ap + 0u, blobs_g[1].data(), blob_b_gu);
            std::memcpy(ap + blob_b_gu, blobs_u[1].data(), blob_b_gu);
            std::memcpy(ap + 2u * blob_b_gu, blobs_d[1].data(), blob_b_d);
            ftq_slot_part_span ups[3]{};
            for (int p = 0; p < 3; ++p) ftq_slot_part_span_init(&ups[p]);
            ups[0].hdr64 = blobs_g[1].data(); ups[0].byte_offset = 0u; ups[0].max_blob_bytes = blob_b_gu;
            ups[1].hdr64 = blobs_u[1].data(); ups[1].byte_offset = blob_b_gu; ups[1].max_blob_bytes = blob_b_gu;
            ups[2].hdr64 = blobs_d[1].data(); ups[2].byte_offset = 2u * blob_b_gu; ups[2].max_blob_bytes = blob_b_d;
            MDCHECK(ftq_moe_table_update_slot(tbl_all, 0u, 21u, ups, 3u, nullptr) == FTQ_OK, "bundle refill slot 0");
            auto *e2s_ptr = static_cast<int32_t *>(be2s.contents);
            e2s_ptr[0] = -1;
            e2s_ptr[1] = 0;
            h_e2s[0] = -1;
            h_e2s[1] = 0;
        }
        id<MTLCommandBuffer> cmd2 = [queue commandBuffer];
        ftq_cmd fcmd2 = ftq_cmd_metal((__bridge void *)cmd2, nullptr, ftq_buf_null(), 0u);
        MDCHECK(ftq_moe_routed(ctx, &fcmd2, ftq_proj(tbl_all, 1u), &gu_op) == FTQ_OK, "encode round 2 ep");
        MDCHECK(ftq_moe_routed(ctx, &fcmd2, ftq_proj(tbl_all, 2u), &dn_op) == FTQ_OK, "encode round 2 red");
        [cmd2 commit];
        [cmd2 waitUntilCompleted];
        MDCHECK(cmd2.status == MTLCommandBufferStatusCompleted, "dynamic MoE cmd2 completed");
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> ref_row(h_res.begin() + (size_t)t * C, h_res.begin() + (size_t)(t + 1u) * C);
            for (uint32_t s = 0; s < TOPK; ++s) {
                int32_t eid = h_ids[(size_t)t * TOPK + s];
                if (h_e2s[eid] < 0) continue;
                std::vector<float> h_cpu(R), d_cpu(C);
                ftq_epilogue cpu_ep{};
                ftq_epilogue_init(&cpu_ep);
                cpu_ep.glu_op = FTQ_GLU_SWIGLU;
                ftq_test::cpu_gemm_f32_with_epilogue(
                    &views_u[eid], &views_g[eid], 1u,
                    h_x.data() + (size_t)t * C, (ptrdiff_t)(C * sizeof(float)),
                    nullptr, nullptr, &cpu_ep, h_cpu.data(), (ptrdiff_t)(R * sizeof(float)), nullptr);
                ftq_test::cpu_gemm_f32(&views_d[eid], 1u, h_cpu.data(), (ptrdiff_t)(R * sizeof(float)),
                                       d_cpu.data(), (ptrdiff_t)(C * sizeof(float)), nullptr);
                float p = h_probs[(size_t)t * TOPK + s];
                for (uint32_t c = 0; c < C; ++c) ref_row[c] += p * d_cpu[c];
            }
            double err2 = 0.0, norm2 = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double d = double(gpu_y[(size_t)t * C + c]) - double(ref_row[c]);
                err2 += d * d;
                norm2 += double(ref_row[c]) * double(ref_row[c]);
            }
            double rel = std::sqrt(err2 / (norm2 + 1e-30));
            MDCHECK(rel < 1e-2, "replaced dynamic Metal MoE matches CPU reference");
        }

        /* 2. Bundle quarantine on corrupt part 1 scale: slot stays quarantined until repaired */
        {
            ftq_blob_layout lay1{};
            MDCHECK(ftq_blob_parse_header_bounded(blobs_u[1].data(), blob_b_gu, &lay1) == FTQ_OK, "parse blob1");
            std::vector<uint8_t> corrupt_blob = blobs_u[1];
            uint16_t neg_fp16 = 0xbc00u; /* -1.0 in FP16 */
            std::memcpy(corrupt_blob.data() + lay1.scales_offset, &neg_fp16, sizeof(neg_fp16));
            uint8_t *ap = static_cast<uint8_t *>(arena.contents);
            std::memcpy(ap + blob_b_gu, corrupt_blob.data(), blob_b_gu);

            ftq_slot_part_span ups[3]{};
            for (int p = 0; p < 3; ++p) ftq_slot_part_span_init(&ups[p]);
            ups[0].hdr64 = blobs_g[0].data(); ups[0].byte_offset = 0u; ups[0].max_blob_bytes = blob_b_gu;
            ups[1].hdr64 = corrupt_blob.data(); ups[1].byte_offset = blob_b_gu; ups[1].max_blob_bytes = blob_b_gu;
            ups[2].hdr64 = blobs_d[0].data(); ups[2].byte_offset = 2u * blob_b_gu; ups[2].max_blob_bytes = blob_b_d;
            ftq_slot_update_report rep{};
            ftq_slot_update_report_init(&rep);
            MDCHECK(ftq_moe_table_update_slot(tbl_all, 0u, 30u, ups, 3u, &rep) == FTQ_ERROR_CORRUPT,
                    "corrupt scale on part 1 rejected");
            MDCHECK(rep.failed_part_index == 1u && rep.slot_quarantined == 1u,
                    "corrupt part 1 quarantines entire slot across all 3 parts");

            /* Quarantined slot 0 behaves as missing -> outputs zero on slot 0 */
            id<MTLBuffer> chk_id = [dev newBufferWithBytes:&h_e2s[1] length:sizeof(int32_t) options:MTLResourceStorageModeShared]; /* 0 */
            id<MTLBuffer> chk_y = [dev newBufferWithLength:(size_t)R * sizeof(float) options:MTLResourceStorageModeShared];
            std::fill_n(static_cast<float *>(chk_y.contents), R, 7.5f);
            ftq_moe_routed_op qop{};
            ftq_moe_routed_op_init(&qop);
            qop.n_tokens = 1u; qop.top_k = 1u; qop.n_x_slots = 1u;
            qop.x_dtype = FTQ_DTYPE_F32; qop.y_dtype = FTQ_DTYPE_F32;
            qop.ids = ftq_buf_mtl((__bridge void *)chk_id, 0u, chk_id.length);
            qop.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
            qop.y = ftq_buf_mtl((__bridge void *)chk_y, 0u, chk_y.length);
            id<MTLCommandBuffer> ccmd = [queue commandBuffer];
            ftq_cmd cfcmd = ftq_cmd_metal((__bridge void *)ccmd, nullptr, ftq_buf_null(), 0u);
            MDCHECK(ftq_moe_routed(ctx, &cfcmd, ftq_proj(tbl_all, 0u), &qop) == FTQ_OK, "quarantined slot gemm");
            [ccmd commit]; [ccmd waitUntilCompleted];
            const float *got_q = static_cast<const float *>(chk_y.contents);
            for (uint32_t r = 0; r < R; ++r) MDCHECK(got_q[r] == 0.0f, "quarantined part 0 outputs zero");
        }

        /* 3. Separate 1-part dynamic tables: one-sided eviction (decode T=4 + grouped prefill T=20 + SKIP_MISSING) */
        {
            ftq_moe_part_desc pd1{};
            ftq_moe_part_desc_init(&pd1);
            pd1.cls = cls_gu;
            ftq_moe_table_desc td1{};
            ftq_moe_table_desc_init(&td1);
            td1.mode = FTQ_MOE_TABLE_DYNAMIC;
            td1.n_slots = SLOTS;
            td1.n_parts = 1u;
            td1.n_chunks = 1u;
            td1.parts = &pd1;
            td1.chunks = &arena_chunk;

            ftq_moe_table *tbl_g = nullptr, *tbl_u = nullptr;
            MDCHECK(ftq_moe_table_create(ctx, &td1, &tbl_g) == FTQ_OK, "dyn tbl_g");
            MDCHECK(ftq_moe_table_create(ctx, &td1, &tbl_u) == FTQ_OK, "dyn tbl_u");

            for (uint32_t s = 0; s < SLOTS; ++s) {
                uint32_t e = slot_exp[s];
                size_t off_g = size_t(s) * size_t(slot_stride);
                size_t off_u = off_g + size_t(blob_b_gu);
                uint8_t *ap = static_cast<uint8_t *>(arena.contents);
                std::memcpy(ap + off_g, blobs_g[e].data(), blob_b_gu);
                std::memcpy(ap + off_u, blobs_u[e].data(), blob_b_gu);
                ftq_slot_part_span ug{}, uu{};
                ftq_slot_part_span_init(&ug); ftq_slot_part_span_init(&uu);
                ug.hdr64 = blobs_g[e].data(); ug.byte_offset = off_g; ug.max_blob_bytes = blob_b_gu;
                uu.hdr64 = blobs_u[e].data(); uu.byte_offset = off_u; uu.max_blob_bytes = blob_b_gu;
                MDCHECK(ftq_moe_table_update_slot(tbl_g, s, 1u, &ug, 1u, nullptr) == FTQ_OK, "init 1-part g");
                MDCHECK(ftq_moe_table_update_slot(tbl_u, s, 1u, &uu, 1u, nullptr) == FTQ_OK, "init 1-part u");
            }
            /* Restore e2s to initial mapping and evict ONLY tbl_g slot 0 while tbl_u[0] stays valid */
            auto *e2s_ptr = static_cast<int32_t *>(be2s.contents);
            e2s_ptr[0] = 0; e2s_ptr[1] = -1;
            MDCHECK(ftq_moe_table_evict_slot(tbl_g, 0u, 2u, nullptr) == FTQ_OK, "one-sided evict tbl_g slot 0");

            const uint32_t T_pre = 20u;
            std::vector<float> h_xp((size_t)T_pre * C);
            for (size_t i = 0; i < h_xp.size(); ++i) h_xp[i] = 0.3f * std::sin((float)(i * 7u + 3u));
            std::vector<int32_t> h_idp((size_t)T_pre * TOPK);
            for (uint32_t t = 0; t < T_pre; ++t) {
                h_idp[(size_t)t * TOPK] = (t % 2u == 0u) ? 0 : 3; /* expert 0 maps to slot 0 (one-sided evicted!) */
                h_idp[(size_t)t * TOPK + 1u] = 2;
            }
            id<MTLBuffer> bxp = [dev newBufferWithBytes:h_xp.data() length:h_xp.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bidp = [dev newBufferWithBytes:h_idp.data() length:h_idp.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bhp_zero = [dev newBufferWithLength:(size_t)T_pre * TOPK * R * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bhp_skip = [dev newBufferWithLength:(size_t)T_pre * TOPK * R * sizeof(float) options:MTLResourceStorageModeShared];
            auto fill_sent = [](id<MTLBuffer> b, size_t n, float v) {
                float *p = static_cast<float *>(b.contents);
                for (size_t i = 0; i < n; ++i) p[i] = v;
            };
            fill_sent(bh, (size_t)T * TOPK * R, 9.25f);
            fill_sent(bhp_zero, (size_t)T_pre * TOPK * R, 9.25f);
            fill_sent(bhp_skip, (size_t)T_pre * TOPK * R, 9.25f);

            ftq_epilogue ep_sep{};
            ftq_epilogue_init(&ep_sep);
            ep_sep.glu_op = FTQ_GLU_SWIGLU;
            ep_sep.gate_proj = ftq_proj(tbl_g, 0u);

            ftq_moe_routed_op dec_op = gu_op;
            dec_op.epilogue = &ep_sep;
            ftq_moe_routed_op grp_zero = dec_op;
            grp_zero.n_tokens = T_pre;
            grp_zero.ids = ftq_buf_mtl((__bridge void *)bidp, 0u, bidp.length);
            grp_zero.x = ftq_buf_mtl((__bridge void *)bxp, 0u, bxp.length);
            grp_zero.y = ftq_buf_mtl((__bridge void *)bhp_zero, 0u, bhp_zero.length);
            ftq_moe_routed_op grp_skip = grp_zero;
            grp_skip.flags = FTQ_MOE_SKIP_MISSING;
            grp_skip.y = ftq_buf_mtl((__bridge void *)bhp_skip, 0u, bhp_skip.length);

            id<MTLCommandBuffer> c3 = [queue commandBuffer];
            ftq_cmd fcmd3 = ftq_cmd_metal((__bridge void *)c3, nullptr, ftq_buf_null(), 0u);
            MDCHECK(ftq_moe_routed(ctx, &fcmd3, ftq_proj(tbl_u, 0u), &dec_op) == FTQ_OK, "decode one-sided evict");
            MDCHECK(ftq_moe_routed(ctx, &fcmd3, ftq_proj(tbl_u, 0u), &grp_zero) == FTQ_OK, "grouped one-sided evict zero");
            MDCHECK(ftq_moe_routed(ctx, &fcmd3, ftq_proj(tbl_u, 0u), &grp_skip) == FTQ_OK, "grouped one-sided evict skip");
            [c3 commit]; [c3 waitUntilCompleted];
            MDCHECK(c3.status == MTLCommandBufferStatusCompleted, "one-sided evict cmd completed");

            const float *hd = static_cast<const float *>(bh.contents);
            const float *hz = static_cast<const float *>(bhp_zero.contents);
            const float *hs = static_cast<const float *>(bhp_skip.contents);
            for (uint32_t p = 0; p < T * TOPK; ++p) {
                if (h_ids[p] == 0) {
                    for (uint32_t r = 0; r < R; ++r) MDCHECK(hd[(size_t)p * R + r] == 0.0f, "decode zeroed one-sided missing");
                }
            }
            for (uint32_t t = 0; t < T_pre; ++t) {
                uint32_t p0 = t * TOPK;
                if (h_idp[p0] == 0) {
                    for (uint32_t r = 0; r < R; ++r) {
                        MDCHECK(hz[(size_t)p0 * R + r] == 0.0f, "grouped zeroed one-sided missing");
                        MDCHECK(hs[(size_t)p0 * R + r] == 9.25f, "grouped SKIP_MISSING untouched on one-sided");
                    }
                }
            }
            ftq_moe_table_destroy(tbl_g);
            ftq_moe_table_destroy(tbl_u);
        }

        /* 4. Fine-bits rate (3.0 bpw -> custom fine_delta rewrite & FP16 rejection), 4.0 bpw, and FP32 scales */
        {
            const uint32_t R2 = 32u, C2 = 64u;
            struct DynSweep { uint16_t rate; uint8_t skind; float custom_fd; bool expect_fp16_reject; };
            const DynSweep sweeps[] = {
                {FTQ_BPW_3_000, FTQ_SCALE_FP16, 1.375f, false},
                {FTQ_BPW_3_000, FTQ_SCALE_FP16, 131072.0f, true},
                {FTQ_BPW_4_000, FTQ_SCALE_FP32, 0.0f, false},
            };
            std::vector<float> W((size_t)R2 * C2);
            for (size_t i = 0; i < W.size(); ++i) W[i] = 0.2f * std::sin((float)(i * 13u + 5u));
            std::vector<float> x2(C2);
            for (size_t i = 0; i < C2; ++i) x2[i] = 0.5f * std::cos((float)(i * 3u + 2u));
            id<MTLBuffer> bx2 = [dev newBufferWithBytes:x2.data() length:C2 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by2 = [dev newBufferWithLength:R2 * sizeof(float) options:MTLResourceStorageModeShared];
            int32_t id0 = 0;
            id<MTLBuffer> bid0 = [dev newBufferWithBytes:&id0 length:sizeof(int32_t) options:MTLResourceStorageModeShared];

            for (const DynSweep &sw : sweeps) {
                auto ow = ftq::encode_f32(W.data(), R2, C2, sw.rate, 0u, FTQ_QUALITY_FAST, &pool,
                                          nullptr, FTQ_LUT_DEFAULT, sw.skind);
                auto tv = ow.view();
                uint64_t bsz = 0u;
                ftq_blob_size(&tv, &bsz);
                std::vector<uint8_t> bbuf(bsz);
                ftq_blob_write(&tv, bbuf.data(), bsz, &bsz);
                if (sw.custom_fd > 0.0f) {
                    uint32_t fd_bits = 0u;
                    std::memcpy(&fd_bits, &sw.custom_fd, sizeof(fd_bits));
                    std::memcpy(bbuf.data() + 32u, &fd_bits, sizeof(fd_bits));
                }
                ftq_tensor tv_check{};
                MDCHECK(ftq_blob_read_nocrc(bbuf.data(), bsz, &tv_check) == FTQ_OK, "sweep blob read");
                ftq_moe_class_desc cls2{};
                MDCHECK(ftq_moe_class_desc_from_header(bbuf.data(), &cls2) == FTQ_OK, "sweep cls2");
                id<MTLBuffer> a2 = [dev newBufferWithBytes:bbuf.data() length:bsz options:MTLResourceStorageModeShared];
                ftq_moe_part_desc pd2{};
                ftq_moe_part_desc_init(&pd2);
                pd2.cls = cls2;
                ftq_buf ch2 = ftq_buf_mtl((__bridge void *)a2, 0u, a2.length);
                ftq_moe_table_desc td2{};
                ftq_moe_table_desc_init(&td2);
                td2.mode = FTQ_MOE_TABLE_DYNAMIC;
                td2.n_slots = 1u; td2.n_parts = 1u; td2.n_chunks = 1u;
                td2.parts = &pd2; td2.chunks = &ch2;
                ftq_moe_table *t2 = nullptr;
                MDCHECK(ftq_moe_table_create(ctx, &td2, &t2) == FTQ_OK, "sweep dyn tbl");

                ftq_slot_part_span up2{};
                ftq_slot_part_span_init(&up2);
                up2.hdr64 = bbuf.data(); up2.max_blob_bytes = bsz;
                ftq_status ust = ftq_moe_table_update_slot(t2, 0u, 1u, &up2, 1u, nullptr);
                if (sw.expect_fp16_reject) {
                    MDCHECK(ust == FTQ_ERROR_UNSUPPORTED, "reject FP16-unsafe fine_delta");
                    ftq_moe_table_destroy(t2);
                    continue;
                }
                MDCHECK(ust == FTQ_OK, "sweep update_slot");
                ftq_moe_routed_op r2{};
                ftq_moe_routed_op_init(&r2);
                r2.n_tokens = 1u; r2.top_k = 1u; r2.n_x_slots = 1u;
                r2.x_dtype = FTQ_DTYPE_F32; r2.y_dtype = FTQ_DTYPE_F32;
                r2.ids = ftq_buf_mtl((__bridge void *)bid0, 0u, bid0.length);
                r2.x = ftq_buf_mtl((__bridge void *)bx2, 0u, bx2.length);
                r2.y = ftq_buf_mtl((__bridge void *)by2, 0u, by2.length);
                id<MTLCommandBuffer> c2 = [queue commandBuffer];
                ftq_cmd f2 = ftq_cmd_metal((__bridge void *)c2, nullptr, ftq_buf_null(), 0u);
                MDCHECK(ftq_moe_routed(ctx, &f2, ftq_proj(t2, 0u), &r2) == FTQ_OK, "sweep gemm");
                [c2 commit]; [c2 waitUntilCompleted];
                std::vector<float> ref2(R2);
                MDCHECK(ftq_test::cpu_gemv_f32(&tv_check, x2.data(), ref2.data(), nullptr) == FTQ_OK, "sweep cpu ref");
                const float *got2 = static_cast<const float *>(by2.contents);
                for (uint32_t r = 0; r < R2; ++r) {
                    MDCHECK(std::fabs(got2[r] - ref2[r]) <= 1e-2f * (1.0f + std::fabs(ref2[r])), "sweep dyn parity");
                }
                ftq_moe_table_destroy(t2);
            }
        }

        ftq_moe_table_destroy(tbl_all);
        ftq_ctx_destroy(ctx);
        std::printf("[PASS] Metal dynamic MoE table (3-part bundle, quarantine, pre-encode, concurrent update, evict/replace, SwiGLU + weighted_reduce) verified\n");
        return 0;
    }
}
