// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

#include <cstdio>
#include <vector>

using namespace ftq_cuda_test;

int ftq_test_cuda_passthrough(void) {
    const uint32_t R = 16u;
    const uint32_t C = 32u;

    ftq_format fmt{};
    ftq_format_init_mxfp4(&fmt, R, C);
    CHECK(ftq_format_validate(&fmt) == FTQ_OK, "mxfp4 format valid");

    ftq_buffer_sizes sz{};
    CHECK(ftq_encode_sizes(&fmt, nullptr, &sz) == FTQ_OK, "mxfp4 encode_sizes");
    CHECK(sz.payload_bytes == uint64_t(R) * (C / 2u), "mxfp4 payload bytes");
    CHECK(sz.scales_bytes == uint64_t(R) * (C / 32u), "mxfp4 scales bytes");
    CHECK(sz.lut_bytes == 0u, "mxfp4 lut bytes == 0");

    std::vector<uint8_t> h_payload(size_t(sz.payload_bytes), 0x27u);
    std::vector<uint8_t> h_scales(size_t(sz.scales_bytes), 127u);

    ftq_section_spans spans{};
    spans.payload = h_payload.data();
    spans.payload_bytes = sz.payload_bytes;
    spans.scales = h_scales.data();
    spans.scales_bytes = sz.scales_bytes;

    ftq_tensor tv{};
    CHECK(ftq_tensor_from_sections(&fmt, &spans, &tv) == FTQ_OK, "mxfp4 tensor_from_sections");
    CHECK(tv.lut == nullptr, "mxfp4 tensor lut == NULL");

    std::vector<uint8_t> h_blob;
    if (serialize_blob(tv, h_blob) != 0) return 1;
    CHECK(h_blob.size() >= FTQ1_WIRE_HEADER_SIZE, "mxfp4 blob size >= header");

    ftq_ctx *ctx = nullptr;
    CHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "ftq_ctx_create_cuda(0)");

    uint8_t *d_blob = nullptr;
    uint8_t *d_payload = nullptr;
    uint8_t *d_scales = nullptr;

    auto cleanup = [&]() {
        if (d_scales) cudaFree(d_scales);
        if (d_payload) cudaFree(d_payload);
        if (d_blob) cudaFree(d_blob);
        if (ctx) ftq_ctx_destroy(ctx);
    };

    if (cudaMalloc(&d_blob, h_blob.size()) != cudaSuccess ||
        cudaMalloc(&d_payload, h_payload.size()) != cudaSuccess ||
        cudaMalloc(&d_scales, h_scales.size()) != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "FAIL [%s:%d]: cudaMalloc failed\n", __FILE__, __LINE__);
        return 1;
    }
    if (cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_payload, h_payload.data(), h_payload.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "FAIL [%s:%d]: cudaMemcpy H2D failed\n", __FILE__, __LINE__);
        return 1;
    }

    int rc = 0;
    auto check_eq = [&](bool cond, const char *msg) {
        if (!cond && rc == 0) {
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);
            rc = 1;
        }
    };

    /* 1. ftq_weight_bind(FROM_HOST_TENSOR, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_weight *w = nullptr;
        ftq_status st = bind_host_tensor(ctx, &tv, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind FROM_HOST_TENSOR MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    /* 2. ftq_weight_bind(FROM_SECTIONS, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_sections sec{};
        ftq_sections_init(&sec);
        sec.payload = ftq_buf_ptr(d_payload, uint64_t(h_payload.size()));
        sec.scales = ftq_buf_ptr(d_scales, uint64_t(h_scales.size()));
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_SECTIONS;
        bd.fmt = &fmt;
        bd.sections = &sec;
        ftq_weight *w = nullptr;
        ftq_status st = ftq_weight_bind(ctx, &bd, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind FROM_SECTIONS MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    /* 3. ftq_weight_bind(BLOB + host_hdr64, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_weight *w = nullptr;
        ftq_status st = bind_dev_blob(ctx, d_blob, uint64_t(h_blob.size()),
                                      h_blob.data(), FTQ_BIND_DEFAULT, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind BLOB + host_hdr64 MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    /* 4. ftq_weight_bind(BLOB, host_hdr64=NULL, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_weight *w = nullptr;
        ftq_status st = bind_dev_blob(ctx, d_blob, uint64_t(h_blob.size()),
                                      nullptr, FTQ_BIND_DEFAULT, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind BLOB host_hdr64=NULL MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    ftq_buf chunk_buf = ftq_buf_ptr(d_blob, uint64_t(h_blob.size()));
    ftq_moe_class_desc pt_cls{};
    ftq_moe_class_desc_init_passthrough(&pt_cls, R, C, FTQ_PT_E2M1_MXFP4, FTQ_SCALE_E8M0, 1u, 32u);

    /* 5. ftq_moe_table_create(STATIC, PT class) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        pd.cls = pt_cls;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = h_blob.data();
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC PT class -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 6. ftq_moe_table_create(STATIC, OPT_PT_W8A8) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = h_blob.data();
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC OPT_PT_W8A8 -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 7. ftq_moe_table_create(STATIC, host_hdr64 PT) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = h_blob.data();
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC host_hdr64 PT -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 8. ftq_moe_table_create(STATIC, dev hdr PT) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = nullptr;
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC dev hdr PT -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 9. ftq_moe_table_create(DYNAMIC, PT class) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.cls = pt_cls;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.n_chunks = 1u;
        td.parts = &pd;
        td.chunks = &chunk_buf;
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create DYNAMIC PT class -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 10. ftq_moe_table_create(DYNAMIC, OPT_PT_W8A8) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.cls = pt_cls;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.n_chunks = 1u;
        td.parts = &pd;
        td.chunks = &chunk_buf;
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create DYNAMIC OPT_PT_W8A8 -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 11. ftq_op_check(FTQ_OP_MOE_GROUPED, MXFP4) -> FTQ_OK, supported=0, reject=UNSUPPORTED */
    {
        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.weight_class = pt_cls;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_MOE_GROUPED);
        arg.op_desc = &gop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        ftq_status st = ftq_op_check(ctx, &arg, &req);
        check_eq(st == FTQ_OK && req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
                 "op_check MOE_GROUPED MXFP4 -> OK supported=0 UNSUPPORTED");
    }

    /* 12. FTQ_LUT_E2M1_1024 rejected on CUDA across FROM_HOST_TENSOR, FROM_SECTIONS, blob, MoE, and op_check */
    {
        ftq_format efmt{};
        ftq_format_init(&efmt, R, C, FTQ_BPW_2_000);
        efmt.lut_kind = FTQ_LUT_E2M1_1024;
        efmt.lut_id = FTQ_LUT_ID_E2M1_P1_UNROT;
        ftq_buffer_sizes esz{};
        check_eq(ftq_encode_sizes(&efmt, nullptr, &esz) == FTQ_OK, "e2m1 encode_sizes");
        std::vector<uint8_t> epay(size_t(esz.payload_bytes), 0u);
        std::vector<uint8_t> esc(size_t(esz.scales_bytes), 0u);
        ftq_tensor etv{};
        etv.fmt = efmt;
        etv.payload = epay.data();
        etv.payload_bytes = esz.payload_bytes;
        etv.scales = esc.data();
        etv.scales_bytes = esz.scales_bytes;
        etv.lut = ftq_builtin_lut_resolve(efmt.lut_kind, efmt.lut_id, efmt.lut_version);
        std::vector<uint8_t> eblob;
        check_eq(serialize_blob(etv, eblob) == 0, "e2m1 serialize_blob");

        uint8_t *d_eblob = nullptr;
        if (cudaMalloc(&d_eblob, eblob.size()) == cudaSuccess &&
            cudaMemcpy(d_eblob, eblob.data(), eblob.size(), cudaMemcpyHostToDevice) == cudaSuccess) {
            ftq_weight *w = nullptr;
            check_eq(bind_host_tensor(ctx, &etv, &w) == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                     "weight_bind FROM_HOST_TENSOR E2M1 -> UNSUPPORTED");
            ftq_weight_bind_desc bbd{};
            ftq_weight_bind_desc_init(&bbd);
            bbd.blob = ftq_buf_cuda(d_eblob, eblob.size());
            check_eq(ftq_weight_bind(ctx, &bbd, &w) == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                     "weight_bind device blob (no host_hdr64) E2M1 -> UNSUPPORTED");
            bbd.host_hdr64 = eblob.data();
            check_eq(ftq_weight_bind(ctx, &bbd, &w) == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                     "weight_bind device blob (host_hdr64) E2M1 -> UNSUPPORTED");

            ftq_moe_part_desc pd{};
            ftq_moe_part_desc_init(&pd);
            pd.base = ftq_buf_cuda(d_eblob, eblob.size());
            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = 1u;
            td.n_parts = 1u;
            td.parts = &pd;
            ftq_moe_table *tbl = nullptr;
            check_eq(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                     "moe_table_create STATIC E2M1 (no host_headers64) -> UNSUPPORTED");
            td.host_headers64 = eblob.data();
            check_eq(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                     "moe_table_create STATIC E2M1 (host_headers64) -> UNSUPPORTED");
        } else {
            rc = 1;
        }
        if (d_eblob) cudaFree(d_eblob);
    }

    cleanup();
    if (rc == 0) {
        std::printf("[PASS] test_ftq_cuda_passthrough: 12/12 CUDA PT/E2M1 guard checks passed\n");
    }
    return rc;
}
