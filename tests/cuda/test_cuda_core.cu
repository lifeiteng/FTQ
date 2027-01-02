// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif
#include "test_cuda_common.cuh"

#include <limits>

using namespace ftq_cuda_test;

static ftq_status cuda_decode_f32_host(ftq_ctx *ctx, const ftq_weight *w,
                                       uint32_t out_rows, uint32_t out_cols,
                                       float *h_dst, uint32_t domain, uint32_t dflags,
                                       cudaStream_t stream = nullptr,
                                       uint32_t tr_b = 0u, uint32_t tr_e = 0u) {
    const size_t n_elems = size_t(out_rows) * out_cols;
    float *d_dst = nullptr;
    if (n_elems > 0u) {
        if (cudaMalloc(&d_dst, n_elems * sizeof(float)) != cudaSuccess) return FTQ_ERROR_OUT_OF_MEMORY;
    }
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.tile_row_begin = tr_b;
    op.tile_row_end = tr_e;
    op.dst_dtype = FTQ_DTYPE_F32;
    op.domain = domain;
    op.flags = dflags;
    op.dst = d_dst ? ftq_buf_ptr(d_dst, uint64_t(n_elems * sizeof(float))) : ftq_buf_null();
    op.dst_row_stride_bytes = uint64_t(out_cols) * sizeof(float);
    ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
    ftq_status st = ftq_decode(ctx, &cmd, w, &op);
    if (st == FTQ_OK && n_elems > 0u) {
        if (cudaMemcpyAsync(h_dst, d_dst, n_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            st = FTQ_ERROR_BACKEND;
        }
    }
    if (d_dst) cudaFree(d_dst);
    return st;
}

static ftq_status cuda_dequant_i8_host(ftq_ctx *ctx, const ftq_weight *w,
                                       uint32_t out_rows, uint32_t out_cols,
                                       int8_t *h_q8, float *h_sc, uint32_t dflags,
                                       cudaStream_t stream = nullptr) {
    const size_t q_bytes = size_t(out_rows) * out_cols;
    int8_t *d_q8 = nullptr;
    float *d_sc = nullptr;
    if (cudaMalloc(&d_q8, q_bytes) != cudaSuccess) return FTQ_ERROR_OUT_OF_MEMORY;
    if (cudaMalloc(&d_sc, size_t(out_rows) * sizeof(float)) != cudaSuccess) {
        cudaFree(d_q8);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_I8;
    op.domain = FTQ_DOMAIN_STORED;
    op.flags = dflags | FTQ_DECODE_KEEP_ROTATED;
    op.dst = ftq_buf_ptr(d_q8, uint64_t(q_bytes));
    op.dst_scales = ftq_buf_ptr(d_sc, uint64_t(out_rows) * sizeof(float));
    op.dst_row_stride_bytes = uint64_t(out_cols);
    ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
    ftq_status st = ftq_decode(ctx, &cmd, w, &op);
    if (st == FTQ_OK) {
        if (cudaMemcpyAsync(h_q8, d_q8, q_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(h_sc, d_sc, size_t(out_rows) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            st = FTQ_ERROR_BACKEND;
        }
    }
    cudaFree(d_sc);
    cudaFree(d_q8);
    return st;
}

static ftq_status cuda_gemv_f32_host(ftq_ctx *ctx, const ftq_weight *w,
                                     uint32_t rows, uint32_t cols,
                                     const float *h_x, float *h_y,
                                     cudaStream_t stream = nullptr) {
    float *d_x = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_x, size_t(cols) * sizeof(float)) != cudaSuccess) return FTQ_ERROR_OUT_OF_MEMORY;
    if (cudaMalloc(&d_y, size_t(rows) * sizeof(float)) != cudaSuccess) {
        cudaFree(d_x);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    ftq_status st = FTQ_OK;
    if (cudaMemcpyAsync(d_x, h_x, size_t(cols) * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        st = FTQ_ERROR_BACKEND;
    } else {
        st = cuda_linear_device(ctx, stream, w, 1u, d_x, FTQ_DTYPE_F32, 0, d_y, FTQ_DTYPE_F32, 0, FTQ_PREC_F32);
    }
    if (st == FTQ_OK) {
        if (cudaMemcpyAsync(h_y, d_y, size_t(rows) * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            st = FTQ_ERROR_BACKEND;
        }
    }
    cudaFree(d_y);
    cudaFree(d_x);
    return st;
}

static int run_cuda_basic_and_zero_copy() {

    ftq_ctx *ctx = nullptr;
    CCHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "ftq_ctx_create_cuda(0)");
    ftq_ctx_info info{};
    ftq_ctx_info_init(&info);
    CCHECK(ftq_ctx_get_info(ctx, &info) == FTQ_OK, "ctx_get_info");
    CCHECK(info.backend == FTQ_BACKEND_CUDA, "info.backend == CUDA");
    int mempool_attr = 0;
    cudaError_t attr_err = cudaDeviceGetAttribute(&mempool_attr, cudaDevAttrMemoryPoolsSupported, 0);
    int cap_safe = (info.caps & FTQ_CAP_GRAPH_CAPTURE_SAFE) ? 1 : 0;
    if (attr_err == cudaSuccess) {
        CCHECK(cap_safe == (mempool_attr ? 1 : 0), "GRAPH_CAPTURE_SAFE matches cudaDevAttrMemoryPoolsSupported");
    }
    CCHECK(ftq_ctx_warmup(ctx) == FTQ_OK, "ctx_warmup");

    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");

    const uint32_t R = 17u, C = 19u, PR = 128u, PC = 128u, B = 4u;
    std::vector<float> W((size_t)R * C);
    for (size_t i = 0; i < W.size(); ++i)
        W[i] = 0.35f * std::sin((float)(i * 7 + 3)) + 0.15f * std::cos((float)(i * 13 + 1));

    ftq::ThreadPool pool(2);
    ftq_encode_opts eo = fast_test_encode_opts();
    eo.fit_custom_lut = 1u;
    auto enc = ftq::encode_f32(W.data(), R, C, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST,
                               &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
    auto tv = enc.view();

    uint64_t blob_bytes = 0;
    CCHECK(ftq_blob_size(&tv, &blob_bytes) == FTQ_OK, "blob_size");
    std::vector<uint8_t> blob(blob_bytes, 0);
    CCHECK(ftq_blob_write(&tv, blob.data(), blob_bytes, &blob_bytes) == FTQ_OK, "blob_write");

    ftq_blob_layout lay{};
    CCHECK(ftq_blob_parse_header(blob.data(), blob_bytes, &lay) == FTQ_OK, "blob_parse_header");

    /* 1. Upload .ftq blob at non-zero +256B offset in device memory (llama.cpp GGUF sub-allocation) */
    const size_t kBlobOff = 256u;
    uint8_t *d_blob_base = nullptr;
    CCHECK(cudaMalloc(&d_blob_base, kBlobOff + blob_bytes + 64u) == cudaSuccess, "cudaMalloc d_blob");
    CCHECK(cudaMemcpy(d_blob_base + kBlobOff, blob.data(), blob_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
           "cudaMemcpy blob");

    ftq_weight *ct_blob = nullptr;
    CCHECK(bind_dev_blob(ctx, d_blob_base + kBlobOff, blob_bytes, blob.data(),
                         FTQ_BIND_VERIFY_CRC, &ct_blob) == FTQ_OK,
           "ftq_weight_bind(FROM_BLOB + VERIFY_CRC)");

    // Full upload mirrors are opt-in. Never treat a header-only binding as a mirror.
    {
        const auto *dev = d_blob_base + kBlobOff;
        const uint32_t mirror = FTQ_BIND_CUDA_HOST_MIRROR;
        ftq_weight *view = nullptr;
        CCHECK(bind_dev_blob(ctx, dev, blob_bytes, nullptr, mirror, &view) == FTQ_ERROR_INVALID_ARG,
               "mirror requires a host blob");
        CCHECK(bind_dev_blob(ctx, dev, FTQ_BUF_UNSIZED, blob.data(), mirror, &view) == FTQ_ERROR_INVALID_ARG,
               "mirror requires a bounded device blob");
        CCHECK(bind_dev_blob(ctx, dev, blob_bytes, blob.data(), mirror | FTQ_BIND_COPY, &view) == FTQ_ERROR_INVALID_ARG,
               "mirror cannot be combined with copy");
#ifdef FTQ_TEST_COUNTERS
        const ftq_test_snapshot cold;
#endif
        CCHECK(bind_dev_blob(ctx, dev, blob_bytes, blob.data(), mirror, &view) == FTQ_OK, "mirror bind");
#ifdef FTQ_TEST_COUNTERS
        CCHECK(cold.delta(FTQ_TEST_DOWNLOAD) == 0 && cold.delta(FTQ_TEST_BIND) == 1, "no metadata readback");
#endif
        std::vector<float> ref(R * C), got(R * C);
        CCHECK(cuda_decode_f32_host(ctx, ct_blob, R, C, ref.data(), FTQ_DOMAIN_STORED, FTQ_DECODE_KEEP_ROTATED) == FTQ_OK,
               "decode reference");
        CCHECK(cuda_decode_f32_host(ctx, view, R, C, got.data(), FTQ_DOMAIN_STORED, FTQ_DECODE_KEEP_ROTATED) == FTQ_OK,
               "decode mirror");
        CCHECK(std::memcmp(ref.data(), got.data(), got.size() * sizeof(float)) == 0, "mirror decode parity");
        ftq_weight_destroy(view);
    }

    /* 1b. Test FROM_BLOB without host_hdr64 (device D2H 64B header fallback) and FTQ_BIND_COPY */
    {
        uint8_t *d_tmp_blob = nullptr;
        CCHECK(cudaMalloc(&d_tmp_blob, blob_bytes) == cudaSuccess, "cudaMalloc tmp blob");
        CCHECK(cudaMemcpy(d_tmp_blob, blob.data(), blob_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "copy tmp blob");
        ftq_weight *ct_nohdr = nullptr;
        CCHECK(bind_dev_blob(ctx, d_tmp_blob, blob_bytes, nullptr, FTQ_BIND_COPY | FTQ_BIND_VERIFY_CRC, &ct_nohdr) == FTQ_OK,
               "bind FROM_BLOB host_hdr64=NULL COPY|VERIFY_CRC");
        cudaFree(d_tmp_blob); /* FTQ_BIND_COPY must stay independent of source device buffer */
        std::vector<float> cpu_rot((size_t)R * C), gpu_rot((size_t)R * C);
        CCHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)(C * sizeof(float)),
                                        FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec copy");
        CCHECK(cuda_decode_f32_host(ctx, ct_nohdr, R, C, gpu_rot.data(), FTQ_DOMAIN_STORED, FTQ_DECODE_KEEP_ROTATED, stream) == FTQ_OK,
               "cuda dec copy");
        CCHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
               "CUDA FROM_BLOB(COPY, no host_hdr64) bit-identical");
        ftq_weight_destroy(ct_nohdr);
    }

    /* 2. Also test FTQ_BIND_FROM_SECTIONS directly (vLLM / PyTorch path) */
    {
        ftq_sections sec{};
        ftq_sections_init(&sec);
        const uint8_t *db = d_blob_base + kBlobOff;
        sec.payload = ftq_buf_ptr(db + lay.payload_offset, lay.payload_bytes);
        sec.scales = ftq_buf_ptr(db + lay.scales_offset, lay.scales_bytes);
        if (lay.lut_bytes) sec.lut = ftq_buf_ptr(db + lay.lut_offset, lay.lut_bytes);
        if (lay.signs_in_bytes) sec.signs_in = ftq_buf_ptr(db + lay.signs_in_offset, lay.signs_in_bytes);
        if (lay.signs_out_bytes) sec.signs_out = ftq_buf_ptr(db + lay.signs_out_offset, lay.signs_out_bytes);
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_SECTIONS;
        bd.fmt = &lay.fmt;
        bd.sections = &sec;
        ftq_weight *ct_ptrs = nullptr;
        CCHECK(ftq_weight_bind(ctx, &bd, &ct_ptrs) == FTQ_OK, "ftq_weight_bind(FROM_SECTIONS)");
        std::vector<float> cpu_rot((size_t)R * C), gpu_rot((size_t)R * C);
        CCHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)(C * sizeof(float)),
                                        FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec");
        CCHECK(cuda_decode_f32_host(ctx, ct_ptrs, R, C, gpu_rot.data(), FTQ_DOMAIN_STORED, FTQ_DECODE_KEEP_ROTATED, stream) == FTQ_OK, "cuda ptrs dec");
        CCHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
               "CUDA FROM_SECTIONS decode bit-identical to CPU");
        ftq_weight_destroy(ct_ptrs);
    }

    /* 3. Also test variable-rate zero-copy wrap (mixed exact q3=16 + off-grid q3=32 via fine_delta=0.1f, not rate_q3=32) */
    {
        std::vector<float> Wv(32u * 32u);
        for (size_t i = 0; i < Wv.size(); ++i) Wv[i] = 0.25f * std::sin((float)(i * 5 + 2));
        uint16_t tile_row_rates_q3[2] = {16u, 32u};
        ftq_encode_opts vo = fast_test_encode_opts();
        vo.row_rates_q3 = tile_row_rates_q3;
        auto enc_v = ftq::encode_f32(Wv.data(), 32u, 32u, 32u, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST,
                                     &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
        enc_v.row_meta[0].fine_delta = 0.0f; /* q3=16: exact INT8 grid */
        enc_v.row_meta[1].fine_delta = 0.1f; /* off-grid because fine_delta=0.1f (not rate_q3=32) */
        auto tvv = enc_v.view();
        uint64_t vb_sz = 0;
        CCHECK(ftq_blob_size(&tvv, &vb_sz) == FTQ_OK, "var blob_size");
        std::vector<uint8_t> vb(vb_sz);
        CCHECK(ftq_blob_write(&tvv, vb.data(), vb_sz, &vb_sz) == FTQ_OK, "var blob_write");
        uint8_t *d_vb = nullptr;
        CCHECK(cudaMalloc(&d_vb, vb_sz) == cudaSuccess, "cudaMalloc var blob");
        CCHECK(cudaMemcpy(d_vb, vb.data(), vb_sz, cudaMemcpyHostToDevice) == cudaSuccess, "cudaMemcpy var blob");
        ftq_weight *ct_v = nullptr;
        CCHECK(bind_dev_blob(ctx, d_vb, vb_sz, vb.data(), FTQ_BIND_DEFAULT, &ct_v) == FTQ_OK, "var from_device_blob");
        std::vector<int8_t> cq(32u * 32u), gq(32u * 32u);
        std::vector<float> cs(32u), gs(32u);
        CCHECK(ftq_test::cpu_dequant_i8(&tvv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq_i8");
        CCHECK(cuda_dequant_i8_host(ctx, ct_v, 32u, 32u, gq.data(), gs.data(), FTQ_DECODE_DEFAULT, stream) == FTQ_OK, "cuda var blob dq_i8");
        CCHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "CUDA var-rate blob dq_i8 bit-identical");

        /* Test sub-range [1, 2) tile_row decode & I8 DOMAIN_LOGICAL rejection */
        std::vector<float> csub(16u * 32u), gsub(16u * 32u);
        CCHECK(ftq_test::cpu_decode_f32(&tvv, 1u, 2u, csub.data(), 32 * (ptrdiff_t)sizeof(float),
                                        FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu subrange dec");
        CCHECK(cuda_decode_f32_host(ctx, ct_v, 16u, 32u, gsub.data(), FTQ_DOMAIN_STORED,
                                    FTQ_DECODE_KEEP_ROTATED, stream, 1u, 2u) == FTQ_OK, "cuda subrange dec");
        CCHECK(std::memcmp(csub.data(), gsub.data(), csub.size() * sizeof(float)) == 0,
               "CUDA sub-range [1, 2) decode bit-identical");

        ftq_decode_op bad_i8_op{};
        ftq_decode_op_init(&bad_i8_op);
        bad_i8_op.dst_dtype = FTQ_DTYPE_I8;
        bad_i8_op.domain = FTQ_DOMAIN_LOGICAL;
        ftq_op_check_arg chk{};
        ftq_op_check_arg_init(&chk, FTQ_OP_DECODE);
        chk.weight = ct_v;
        chk.op_desc = &bad_i8_op;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 0u &&
               req.reject_reason == FTQ_ERROR_UNSUPPORTED, "op_check rejects I8 DOMAIN_LOGICAL");
        ftq_cmd bad_cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
        CCHECK(ftq_decode(ctx, &bad_cmd, ct_v, &bad_i8_op) == FTQ_ERROR_UNSUPPORTED,
               "decode rejects I8 DOMAIN_LOGICAL");

        ftq_weight_destroy(ct_v);
        cudaFree(d_vb);
    }

    /* 4. Async stream execution: gemv_f16_device, dequant_i8_device(PADDED), decode_f16_device(DEFAULT & PADDED), fwht128_batch */
    std::vector<float> X((size_t)B * C);
    for (size_t i = 0; i < X.size(); ++i) X[i] = 0.4f * std::cos((float)(i * 11 + 5));
    std::vector<uint16_t> h_x16(C);
    for (uint32_t c = 0; c < C; ++c) h_x16[c] = f32_to_f16(X[c]);

    uint16_t *d_x16 = nullptr, *d_y16 = nullptr, *d_f16_unrot = nullptr, *d_f16_pad = nullptr;
    uint16_t *d_xrot_f16 = nullptr;
    int8_t *d_q8_pad = nullptr;
    float *d_sc_pad = nullptr, *d_xrot_f32 = nullptr, *d_xnosign_f32 = nullptr, *d_yrot_f32 = nullptr;

    CCHECK(cudaMalloc(&d_x16, C * sizeof(uint16_t)) == cudaSuccess, "alloc d_x16");
    CCHECK(cudaMalloc(&d_y16, R * sizeof(uint16_t)) == cudaSuccess, "alloc d_y16");
    CCHECK(cudaMalloc(&d_q8_pad, (size_t)PR * PC) == cudaSuccess, "alloc d_q8_pad");
    CCHECK(cudaMalloc(&d_sc_pad, (size_t)PR * sizeof(float)) == cudaSuccess, "alloc d_sc_pad");
    CCHECK(cudaMalloc(&d_f16_unrot, (size_t)R * C * sizeof(uint16_t)) == cudaSuccess, "alloc d_f16_unrot");
    CCHECK(cudaMalloc(&d_f16_pad, (size_t)PR * PC * sizeof(uint16_t)) == cudaSuccess, "alloc d_f16_pad");
    CCHECK(cudaMalloc(&d_xrot_f32, (size_t)B * PC * sizeof(float)) == cudaSuccess, "alloc d_xrot_f32");
    CCHECK(cudaMalloc(&d_xrot_f16, (size_t)B * PC * sizeof(uint16_t)) == cudaSuccess, "alloc d_xrot_f16");
    CCHECK(cudaMalloc(&d_xnosign_f32, (size_t)B * PC * sizeof(float)) == cudaSuccess, "alloc d_xnosign_f32");
    CCHECK(cudaMalloc(&d_yrot_f32, (size_t)B * PR * sizeof(float)) == cudaSuccess, "alloc d_yrot_f32");

    std::vector<float> h_xpad_f32((size_t)B * PC, 0.0f);
    std::vector<uint16_t> h_xpad_f16((size_t)B * PC, 0u);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t c = 0; c < C; ++c) {
            h_xpad_f32[(size_t)b * PC + c] = X[(size_t)b * C + c];
            h_xpad_f16[(size_t)b * PC + c] = f32_to_f16(X[(size_t)b * C + c]);
        }
    }

    CCHECK(cudaMemcpyAsync(d_x16, h_x16.data(), C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d x16");
    CCHECK(cudaMemcpyAsync(d_xrot_f32, h_xpad_f32.data(), h_xpad_f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d xrot32");
    CCHECK(cudaMemcpyAsync(d_xrot_f16, h_xpad_f16.data(), h_xpad_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d xrot16");
    CCHECK(cudaMemcpyAsync(d_xnosign_f32, h_xpad_f32.data(), h_xpad_f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d xnosign");

    const uint8_t *d_signs_in = d_blob_base + kBlobOff + lay.signs_in_offset;
    const uint8_t *d_signs_out = d_blob_base + kBlobOff + lay.signs_out_offset;

    ftq_cmd scmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
    CCHECK(cuda_linear_device(ctx, stream, ct_blob, 1u, d_x16, FTQ_DTYPE_F16, 0, d_y16, FTQ_DTYPE_F16, 0,
                              FTQ_PREC_ALLOW_FP16) == FTQ_OK, "cuda gemv_f16_device");
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED;
        dop.dst = ftq_buf_ptr(d_q8_pad, (uint64_t)PR * PC);
        dop.dst_scales = ftq_buf_ptr(d_sc_pad, (uint64_t)PR * sizeof(float));
        dop.dst_row_stride_bytes = uint64_t(PC);
        CCHECK(ftq_decode(ctx, &scmd, ct_blob, &dop) == FTQ_OK, "cuda dequant_i8_device PADDED");
    }
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F16;
        dop.domain = FTQ_DOMAIN_LOGICAL;
        dop.flags = FTQ_DECODE_DEFAULT;
        dop.dst = ftq_buf_ptr(d_f16_unrot, (uint64_t)R * C * sizeof(uint16_t));
        dop.dst_row_stride_bytes = uint64_t(C) * sizeof(uint16_t);
        CCHECK(ftq_decode(ctx, &scmd, ct_blob, &dop) == FTQ_OK, "cuda decode_f16_device DEFAULT");
    }
    {
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F16;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED;
        dop.dst = ftq_buf_ptr(d_f16_pad, (uint64_t)PR * PC * sizeof(uint16_t));
        dop.dst_row_stride_bytes = uint64_t(PC) * sizeof(uint16_t);
        CCHECK(ftq_decode(ctx, &scmd, ct_blob, &dop) == FTQ_OK, "cuda decode_f16_device KEEP_ROTATED|PADDED");
    }
    auto run_fwht = [&](void *d_buf, uint32_t dtype, uint32_t batch, uint32_t width,
                        const uint8_t *d_signs, size_t sign_bytes, int32_t pre_sign) {
        ftq_fwht128_op fop{};
        ftq_fwht128_op_init(&fop);
        fop.dtype = dtype;
        fop.batch = batch;
        fop.padded_width = width;
        fop.pre_sign = pre_sign;
        const size_t elem_sz = (dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
        fop.data = ftq_buf_ptr(d_buf, uint64_t(batch) * width * elem_sz);
        if (d_signs) fop.signs = ftq_buf_ptr(d_signs, uint64_t(sign_bytes));
        return ftq_fwht128(ctx, &scmd, &fop);
    };
    CCHECK(run_fwht(d_xrot_f32, FTQ_DTYPE_F32, B, PC, d_signs_in, lay.signs_in_bytes, 1) == FTQ_OK,
           "cuda fwht128_batch_f32_device signed");
    CCHECK(run_fwht(d_xrot_f16, FTQ_DTYPE_F16, B, PC, d_signs_in, lay.signs_in_bytes, 1) == FTQ_OK,
           "cuda fwht128_batch_f16_device signed");
    CCHECK(run_fwht(d_xnosign_f32, FTQ_DTYPE_F32, B, PC, nullptr, 0u, 1) == FTQ_OK,
           "cuda fwht128_batch_f32_device NULL signs");

    std::vector<uint16_t> h_y16(R), h_f16_unrot((size_t)R * C), h_f16_pad((size_t)PR * PC);
    std::vector<uint16_t> h_xrot16_out((size_t)B * PC);
    std::vector<int8_t> h_q8_pad((size_t)PR * PC);
    std::vector<float> h_sc_pad(PR), h_xrot32_out((size_t)B * PC), h_xnosign_out((size_t)B * PC);

    CCHECK(cudaMemcpyAsync(h_y16.data(), d_y16, R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h y16");
    CCHECK(cudaMemcpyAsync(h_q8_pad.data(), d_q8_pad, h_q8_pad.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h q8");
    CCHECK(cudaMemcpyAsync(h_sc_pad.data(), d_sc_pad, PR * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h sc");
    CCHECK(cudaMemcpyAsync(h_f16_unrot.data(), d_f16_unrot, h_f16_unrot.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16_unrot");
    CCHECK(cudaMemcpyAsync(h_f16_pad.data(), d_f16_pad, h_f16_pad.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16_pad");
    CCHECK(cudaMemcpyAsync(h_xrot32_out.data(), d_xrot_f32, h_xrot32_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h xrot32");
    CCHECK(cudaMemcpyAsync(h_xrot16_out.data(), d_xrot_f16, h_xrot16_out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h xrot16");
    CCHECK(cudaMemcpyAsync(h_xnosign_out.data(), d_xnosign_f32, h_xnosign_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h xnosign");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "cudaStreamSynchronize");

    /* Verify gemv_f16_device */
    std::vector<float> cpu_y(R);
    CCHECK(ftq_test::cpu_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
    double gerr = 0.0, gnorm = 0.0;
    for (uint32_t r = 0; r < R; ++r) {
        double d = f16_to_f32(h_y16[r]) - cpu_y[r];
        gerr += d * d;
        gnorm += (double)cpu_y[r] * cpu_y[r];
    }
    CCHECK(std::sqrt(gerr / (gnorm + 1e-30)) < 2e-3, "CUDA gemv_f16_device matches CPU GEMV");

    /* Verify dequant_i8_device(PADDED) */
    std::vector<int8_t> cpu_q8((size_t)PR * PC);
    std::vector<float> cpu_sc(PR);
    CCHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)PC, cpu_sc.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
           "cpu dq_i8 PADDED");
    CCHECK(std::memcmp(cpu_q8.data(), h_q8_pad.data(), cpu_q8.size()) == 0,
           "CUDA dequant_i8_device PADDED bit-identical to CPU");
    for (uint32_t r = 0; r < PR; ++r)
        CCHECK(std::fabs(cpu_sc[r] - h_sc_pad[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])),
               "CUDA dequant_i8_device PADDED scales match CPU");

    /* Verify decode_f16_device (DEFAULT + KEEP_ROTATED|PADDED) */
    std::vector<uint16_t> cpu_f16_unrot((size_t)R * C), cpu_f16_pad((size_t)PR * PC);
    CCHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, cpu_f16_unrot.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
           "cpu dec f16 default");
    CCHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, cpu_f16_pad.data(), (ptrdiff_t)(PC * sizeof(uint16_t)),
                                    FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
           "cpu dec f16 padded");
    for (size_t i = 0; i < cpu_f16_unrot.size(); ++i)
        CCHECK(std::fabs(f16_to_f32(cpu_f16_unrot[i]) - f16_to_f32(h_f16_unrot[i])) <= 2e-3f,
               "CUDA decode_f16_device DEFAULT matches CPU");
    CCHECK(std::memcmp(cpu_f16_pad.data(), h_f16_pad.data(), cpu_f16_pad.size() * sizeof(uint16_t)) == 0,
           "CUDA decode_f16_device KEEP_ROTATED|PADDED bit-identical to CPU");

    /* Verify batch FWHT-128 (f32, f16, unsigned) vs CPU */
    std::vector<float> cpu_xrot = h_xpad_f32, cpu_xnosign = h_xpad_f32;
    for (uint32_t b = 0; b < B; ++b) {
        ftq_fwht128_f32(cpu_xrot.data() + (size_t)b * PC, PC / 128u, tv.signs_in, 1);
        ftq_fwht128_f32(cpu_xnosign.data() + (size_t)b * PC, PC / 128u, nullptr, 1);
    }
    for (size_t i = 0; i < cpu_xrot.size(); ++i) {
        CCHECK(std::fabs(cpu_xrot[i] - h_xrot32_out[i]) < 1e-5f, "CUDA fwht128_batch_f32_device matches CPU");
        CCHECK(std::fabs(cpu_xrot[i] - f16_to_f32(h_xrot16_out[i])) < 3e-3f, "CUDA fwht128_batch_f16_device matches CPU");
        CCHECK(std::fabs(cpu_xnosign[i] - h_xnosign_out[i]) < 1e-5f, "CUDA fwht128_batch_f32_device NULL-signs matches CPU");
    }

    /* End-to-end rotated Prefill GEMM:
     *   X_rot (CUDA FWHT_in) * (Q8_pad * sc_pad)^T -> Y_rot -> CUDA iFWHT_out -> crop == CPU ftq_gemm_f32 */
    std::vector<float> h_yrot((size_t)B * PR);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t r = 0; r < PR; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < PC; ++c)
                acc += (double)h_xrot32_out[(size_t)b * PC + c] * (double)h_q8_pad[(size_t)r * PC + c];
            h_yrot[(size_t)b * PR + r] = (float)(acc * (double)h_sc_pad[r]);
        }
    }
    CCHECK(cudaMemcpyAsync(d_yrot_f32, h_yrot.data(), h_yrot.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d yrot");
    CCHECK(run_fwht(d_yrot_f32, FTQ_DTYPE_F32, B, PR, d_signs_out, lay.signs_out_bytes, 0) == FTQ_OK, "cuda iFWHT_out");
    CCHECK(cudaMemcpyAsync(h_yrot.data(), d_yrot_f32, h_yrot.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h yrot");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync yrot");

    std::vector<float> cpu_Y((size_t)B * R);
    CCHECK(ftq_test::cpu_gemm_f32(&tv, B, X.data(), (ptrdiff_t)(C * sizeof(float)),
                                  cpu_Y.data(), (ptrdiff_t)(R * sizeof(float)), nullptr) == FTQ_OK,
           "cpu gemm_f32");
    double perr = 0.0, pnorm = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t r = 0; r < R; ++r) {
            double d = h_yrot[(size_t)b * PR + r] - cpu_Y[(size_t)b * R + r];
            perr += d * d;
            pnorm += (double)cpu_Y[(size_t)b * R + r] * cpu_Y[(size_t)b * R + r];
        }
    }
    CCHECK(std::sqrt(perr / (pnorm + 1e-30)) < 1e-4, "CUDA end-to-end rotated Prefill GEMM matches CPU GEMM");

    cudaFree(d_yrot_f32);
    cudaFree(d_xnosign_f32);
    cudaFree(d_xrot_f16);
    cudaFree(d_xrot_f32);
    cudaFree(d_f16_pad);
    cudaFree(d_f16_unrot);
    cudaFree(d_sc_pad);
    cudaFree(d_q8_pad);
    cudaFree(d_y16);
    cudaFree(d_x16);
    ftq_weight_destroy(ct_blob);
    cudaFree(d_blob_base);

    {
        std::mt19937 rng_w(2026u);
        std::normal_distribution<float> nd_w(0.0f, 1.0f);
        /* 1) Normal encoded tensors with fb=1..3 (3.0/4.0/5.5 bpw) remain W8A8-eligible;
         *    real logical-col overflow (+159) in crafted blob disables W8A8 and avoids clipping. */
        {
            const uint32_t R = 16u, C = 32u;
            std::vector<float> W(R * C);
            for (uint32_t i = 0; i < R * C; ++i) W[i] = 0.25f * nd_w(rng_w);
            for (uint16_t rq3 : {uint16_t(24u), uint16_t(32u), uint16_t(44u)}) {
                auto enc_fb = ftq::encode_f32(W.data(), R, C, rq3, 0u, FTQ_QUALITY_FAST,
                                              &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                const ftq_tensor tv_fb = enc_fb.view();
                ftq_weight *ctf = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv_fb, &ctf) == FTQ_OK, "fb w8a8 create");
                ftq_weight_info wi{};
                ftq_weight_info_init(&wi);
                CCHECK(ftq_weight_get_info(ctf, &wi) == FTQ_OK, "fb w8a8 get_info");
                CCHECK((wi.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u, "encoded fb>=1 stays w8a8 eligible");
                ftq_weight_destroy(ctf);
            }

#if defined(FTQ_VERIFY_I8_OVERFLOW)
            ftq_format fmt{};
            ftq_format_init(&fmt, R, C, 28u); /* nc=40, fb=1 */
            fmt.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt.lut_kind = FTQ_LUT_INT8_1024;
            fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            fmt.scale_kind = FTQ_SCALE_FP32;
            fmt.fine_delta = 1.0f; /* half_step = 32 */
            ftq_buffer_sizes sz{};
            ftq_encode_sizes(&fmt, nullptr, &sz);
            ftq_rate_spec sp28{};
            CCHECK(ftq_rate_info(28u, &sp28) == FTQ_OK, "rate28");
            std::vector<uint8_t> payload(sz.payload_bytes, 0u);
            uint16_t log_bit = 0x0004u; /* logical col 2 -> +159 */
            std::memcpy(payload.data() + size_t(sp28.coarse_words) * 4u, &log_bit, 2);
            std::vector<int8_t> custom_lut(sz.lut_bytes, 127);
            std::vector<float> scales(R, 2.0f);
            ftq_tensor tv{};
            tv.fmt = fmt;
            tv.payload = payload.data();
            tv.payload_bytes = payload.size();
            tv.scales = scales.data();
            tv.scales_bytes = scales.size() * sizeof(float);
            tv.lut = custom_lut.data();

            ftq_weight *ct_ovf = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct_ovf) == FTQ_OK, "real-ovf cuda create");
            ftq_weight_info wi_ovf{};
            ftq_weight_info_init(&wi_ovf);
            CCHECK(ftq_weight_get_info(ct_ovf, &wi_ovf) == FTQ_OK, "real-ovf get_info");
            CCHECK((wi_ovf.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) == 0u, "real-ovf must disable w8a8");

            const uint32_t B = 4u;
            std::vector<uint16_t> hx((size_t)B * C, f32_to_f16(0.0f)), hy((size_t)B * R, 0u);
            for (uint32_t m = 0; m < B; ++m) hx[size_t(m) * C + 2u] = f32_to_f16(1.0f);
            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "ovf malloc dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "ovf malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "ovf h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct_ovf, B, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                      FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "ovf w8a8 fallback");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "ovf d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "ovf sync");
            /* Exact value for row 0 col 2: 159 * (2.0f / 64.0f) = 4.96875 (clipped 127 would give 3.96875) */
            for (uint32_t m = 0; m < B; ++m) {
                float got = f16_to_f32(hy[size_t(m) * R + 0u]);
                CCHECK(std::fabs(got - 4.96875f) < 1e-2f, "real-ovf output avoids clipping");
            }
            cudaFree(dx);
            cudaFree(dy);
            ftq_weight_destroy(ct_ovf);
#endif
        }

        /* 2) Edge activations in W8A8: zero row, NaN propagation, and high-magnitude ROT_IN (>65504 pre-FWHT) */
        {
            const uint32_t R = 16u, C = 128u, B = 4u;
            std::vector<float> W(R * C, 0.0f);
            for (uint32_t i = 0; i < R * C; ++i) W[i] = 1e-3f * nd_w(rng_w);
            auto enc = ftq::encode_f32(W.data(), R, C, 32u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST,
                                       &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            const ftq_tensor tv = enc.view();
            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, "edge w8a8 create");
            ftq_weight_info wi_edge{};
            ftq_weight_info_init(&wi_edge);
            CCHECK(ftq_weight_get_info(ct, &wi_edge) == FTQ_OK, "edge w8a8 get_info");
            CCHECK((wi_edge.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u, "rot_in enc eligible");

            std::vector<uint16_t> hx((size_t)B * C, f32_to_f16(0.0f)), hy((size_t)B * R, 0u);
            /* row 0: all zero -> must output 0; row 1: contains NaN -> must propagate NaN;
             * row 2: coherent +/- 6000 matching signs_in so post-FWHT hits ~67882 (>65504 FP16 max) */
            hx[1u * C + 5u] = 0x7E00u;
            for (uint32_t c = 0; c < C; ++c) {
                bool neg = (tv.signs_in[c / 8u] >> (c & 7u)) & 1u;
                hx[2u * C + c] = f32_to_f16(neg ? -6000.0f : 6000.0f);
                hx[3u * C + c] = f32_to_f16(0.5f * ((c & 1u) ? -1.0f : 1.0f));
            }
            std::vector<float> ref_m2(R, 0.0f), xm2(C);
            for (uint32_t c = 0; c < C; ++c) xm2[c] = f16_to_f32(hx[2u * C + c]);
            CCHECK(ftq_test::cpu_gemv_f32(&tv, xm2.data(), ref_m2.data(), nullptr) == FTQ_OK, "high-fwht ref");

            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "edge malloc dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "edge malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "edge h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct, B, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                      FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK, "edge w8a8");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "edge d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "edge sync");

            for (uint32_t r = 0; r < R; ++r) {
                CCHECK(f16_to_f32(hy[0u * R + r]) == 0.0f, "zero row must output 0");
                CCHECK(std::isnan(f16_to_f32(hy[1u * R + r])), "NaN row must propagate NaN");
                float g2 = f16_to_f32(hy[2u * R + r]);
                CCHECK(std::isfinite(g2), "high-magnitude FWHT >65504 must stay finite under W8A8");
            }
            cudaFree(dx);
            cudaFree(dy);
            ftq_weight_destroy(ct);
        }

        /* 3) Large fine_delta (>65504 normalized weight) must trigger fp16_mma_safe=false SIMT fallback */
        {
            const uint32_t R = 16u, C = 32u, B = 4u;
            ftq_format fmt{};
            ftq_format_init(&fmt, R, C, 28u); /* nc=40, fb=1 */
            fmt.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt.lut_kind = FTQ_LUT_FP16_1024;
            fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            fmt.scale_kind = FTQ_SCALE_FP32;
            fmt.fine_delta = 160000.0f;
            ftq_buffer_sizes sz{};
            ftq_encode_sizes(&fmt, nullptr, &sz);
            std::vector<uint8_t> payload(sz.payload_bytes, 0u);
            std::vector<uint8_t> custom_lut(sz.lut_bytes, 0u); /* 0.0 half2 */
            std::vector<float> scales(R, 1e-4f);
            ftq_tensor tv{};
            tv.fmt = fmt;
            tv.payload = payload.data();
            tv.payload_bytes = payload.size();
            tv.scales = scales.data();
            tv.scales_bytes = scales.size() * sizeof(float);
            tv.lut = custom_lut.data();

            ftq_weight *ct_fd = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct_fd) == FTQ_OK, "large delta create");
            ftq_weight_info wi_fd{};
            ftq_weight_info_init(&wi_fd);
            CCHECK(ftq_weight_get_info(ct_fd, &wi_fd) == FTQ_OK && (wi_fd.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u,
                   "large delta fp16_mma_safe == false");
            std::vector<uint16_t> hx((size_t)B * C, f32_to_f16(1.0f)), hy((size_t)B * R, 0u);
            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "ld malloc dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "ld malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "ld h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct_fd, B, dx, FTQ_DTYPE_F16, 0, dy, FTQ_DTYPE_F16, 0,
                                      FTQ_PREC_ALLOW_FP16) == FTQ_OK, "ld gemm_f16");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "ld d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "ld sync");
            /* All u=0 -> -80000 * 1e-4 = -8.0 per col * 32 cols = -256.0f */
            for (uint32_t m = 0; m < B; ++m) {
                float got = f16_to_f32(hy[size_t(m) * R + 0u]);
                CCHECK(std::isfinite(got) && std::fabs(got + 256.0f) < 1.0f, "large fine_delta fallback avoids Inf");
            }
            cudaFree(dx);
            cudaFree(dy);
            ftq_weight_destroy(ct_fd);
        }
    }

    cudaStreamDestroy(stream);
    ftq_ctx_destroy(ctx);
    std::printf("[PASS] 7b. CUDA zero-copy interop (from_device_blob@+256, from_device_ptrs, async stream gemv/dq_i8/dec_f16/fwht128_batch, rotated prefill GEMM) verified\n");
    return 0;
}


int ftq_test_cuda_core(void) {
    ftq::ThreadPool pool(4);
    const ftq_encode_opts fast_eo = fast_test_encode_opts();
    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    /* 7. CUDA GPU bit-exact decode, dequant_i8 & GEMV 5-LUT matrix (including 17x19 nc=32 & off-grid fallback) */
    {
        ftq_ctx *cctx = nullptr;
        CHECK(ftq_ctx_create_cuda(0, &cctx) == FTQ_OK, "ftq_ctx_create_cuda");
        ftq_ctx_info cinfo{};
        ftq_ctx_info_init(&cinfo);
        CHECK(ftq_ctx_get_info(cctx, &cinfo) == FTQ_OK, "ctx_get_info");
        printf("[INFO] CUDA GPU: %s\n", cinfo.device_name);
        const uint16_t crates[] = { 8, 16, 20, 24, 18, 32, 40, 48, 64, 28 };
        for (size_t ri_idx = 0; ri_idx < sizeof(crates) / sizeof(crates[0]); ++ri_idx) {
            uint16_t q3 = crates[ri_idx];
            uint8_t lk = uint8_t(ri_idx % 5u); /* cycles all 5 LUT kinds across unrotated + rotated */
            uint32_t flg = (q3 == 20u)
                               ? FTQ_FLAG_ROT_IN_128
                               : (q3 == 24u
                                      ? FTQ_FLAG_ROT_OUT_128
                                      : ((q3 == 8u || q3 == 16u || q3 == 18u || q3 == 32u)
                                             ? 0u
                                             : FTQ_FLAG_ROT_BOTH_128));
            uint32_t cR = (q3 == 8u) ? 50u : ((q3 == 16u || q3 == 18u || q3 == 32u) ? 17u : R);
            uint32_t cC = (q3 == 8u) ? 70u : ((q3 == 16u || q3 == 18u || q3 == 32u) ? 19u : C);
            auto enc = ftq::encode_f32(W.data(), cR, cC, q3, flg, FTQ_QUALITY_FAST, &pool, &fast_eo, lk);
            auto tv = enc.view();
            ftq_weight *ct = nullptr;
#ifdef FTQ_TEST_COUNTERS
            const ftq_test_snapshot cold;
#endif
            CHECK(bind_host_tensor(cctx, &tv, &ct) == FTQ_OK, "bind_host_tensor");
#ifdef FTQ_TEST_COUNTERS
            CHECK(cold.delta(FTQ_TEST_UPLOAD) > 0 && cold.delta(FTQ_TEST_BIND) == 1, "CUDA cold weight");
#endif

            std::vector<float> cpu_rot((size_t)cR * cC), gpu_rot((size_t)cR * cC);
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)cC * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec");
            CHECK(cuda_decode_f32_host(cctx, ct, cR, cC, gpu_rot.data(), FTQ_DOMAIN_STORED, FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "cuda dec");
            CHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
                  "CUDA KEEP_ROTATED decode bit-identical to CPU");

            std::vector<float> cpu_y(cR), gpu_y(cR);
            CHECK(ftq_test::cpu_gemv_f32(&tv, x.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
            CHECK(cuda_gemv_f32_host(cctx, ct, cR, cC, x.data(), gpu_y.data()) == FTQ_OK, "cuda gemv");
#ifdef FTQ_TEST_COUNTERS
            const ftq_test_snapshot warm;
            for (int rep = 0; rep < 100; ++rep) {
                CHECK(cuda_gemv_f32_host(cctx, ct, cR, cC, x.data(), gpu_y.data()) == FTQ_OK, "cuda gemv");
            }
            CHECK(warm.steady("CUDA"), "CUDA repeated work");
#endif
            double gerr = 0, gnorm = 0;
            for (uint32_t r = 0; r < cR; r++) {
                double d = cpu_y[r] - gpu_y[r];
                gerr += d * d; gnorm += (double)cpu_y[r] * cpu_y[r];
            }
            double rel = std::sqrt(gerr / (gnorm + 1e-30));
            CHECK(rel < 1e-4, "CUDA GEMV matches CPU GEMV");

            /* Verify logical-shape CUDA dequant_i8 matches CPU bit-for-bit (including 17x19 nc=32 & all 4 LUTs) */
            std::vector<int8_t> cpu_q8((size_t)cR * cC), gpu_q8((size_t)cR * cC);
            std::vector<float> cpu_sc(cR), gpu_sc(cR);
            CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)cC, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8");
            CHECK(cuda_dequant_i8_host(cctx, ct, cR, cC, gpu_q8.data(), gpu_sc.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "cuda dq_i8");
            CHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0, "CUDA dequant_i8 matches CPU bit-for-bit");
            for (uint32_t r = 0; r < cR; r++) CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])), "CUDA dequant_i8 scales match CPU");
            ftq_weight_destroy(ct);
        }
        /* Off-grid fine_delta=0.1f INT8 LUT fallback parity on CUDA */
        {
            auto enc = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, &fast_eo, FTQ_LUT_INT8_1024);
            enc.fmt.fine_delta = 0.1f;
            auto tv = enc.view();
            ftq_weight *ct = nullptr;
            CHECK(bind_host_tensor(cctx, &tv, &ct) == FTQ_OK, "cuda offgrid tensor");
            std::vector<int8_t> cq(17 * 19), gq(17 * 19);
            std::vector<float> cs(17), gs(17);
            CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq.data(), 19, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu offgrid dq_i8");
            CHECK(cuda_dequant_i8_host(cctx, ct, 17, 19, gq.data(), gs.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "cuda offgrid dq_i8");
            for (int r = 0; r < 17; r++) CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "CUDA off-grid INT8 fallback scales match CPU");
            ftq_weight_destroy(ct);
        }
        /* Mixed var-rate (tile-row 0 q3=16 eligible; tile-row 1 q3=32 off-grid via fine_delta=0.1f), fine_delta=4.0f grid overflow row absmax fallback, stale-error isolation & padded decode_f32 on CUDA */
        {
            uint16_t tile_row_rates_q3[2] = { 16u, 32u };
            ftq_encode_opts vo = fast_test_encode_opts();
            vo.row_rates_q3 = tile_row_rates_q3;
            auto enc = ftq::encode_f32(W.data(), 32, 32, 32, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST, &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc.row_meta[0].fine_delta = 0.0f; /* q3=16 exact INT8 grid */
            enc.row_meta[1].fine_delta = 0.1f; /* off-grid due to fine_delta=0.1f -> row absmax fallback on tile-row 1 */
            auto tv = enc.view();
            ftq_weight *ct = nullptr;
            CHECK(bind_host_tensor(cctx, &tv, &ct) == FTQ_OK, "cuda mixed var-rate tensor");
            std::vector<int8_t> cq(32 * 32), gq(32 * 32);
            std::vector<float> cs(32), gs(32);
            CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu mixed var dq_i8");
            CHECK(cuda_dequant_i8_host(cctx, ct, 32, 32, gq.data(), gs.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "cuda mixed var dq_i8");
            CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "CUDA mixed var-rate dequant_i8 bit-identical to CPU");
            for (int r = 0; r < 32; r++)
                CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "CUDA mixed var-rate scales match CPU");
            ftq_weight_destroy(ct);

            /* fine_delta=4.0f exact-grid overflow row absmax fallback parity (CPU vs CUDA) */
            auto enc_grid_overflow = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, &fast_eo, FTQ_LUT_INT8_1024);
            enc_grid_overflow.fmt.fine_delta = 4.0f;
            auto overflow_view = enc_grid_overflow.view();
            CHECK(bind_host_tensor(cctx, &overflow_view, &ct) == FTQ_OK, "cuda grid overflow tensor");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            std::vector<int8_t> ccq(17 * 19), gcq(17 * 19);
            std::vector<float> ccs(17), gcs(17), cref(17 * 19);
            CHECK(ftq_test::cpu_decode_f32(&overflow_view, 0, 0, cref.data(), 19 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu grid overflow ref");
            CHECK(ftq_test::cpu_dequant_i8(&overflow_view, 0, 0, ccq.data(), 19, ccs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu grid overflow dq_i8");
            CHECK(cuda_dequant_i8_host(cctx, ct, 17, 19, gcq.data(), gcs.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "cuda grid overflow dq_i8");
            CHECK(std::memcmp(ccq.data(), gcq.data(), ccq.size()) == 0, "CUDA fine_delta=4.0f grid overflow dequant_i8 matches CPU bit-for-bit");
            for (int r = 0; r < 17; r++) {
                CHECK(std::fabs(ccs[r] - gcs[r]) <= 1e-5f * (1.0f + std::fabs(ccs[r])), "CUDA fine_delta=4.0f scales match CPU");
                for (int c = 0; c < 19; c++) {
                    float approx = (float)gcq[r * 19 + c] * gcs[r];
                    CHECK(std::fabs(approx - cref[r * 19 + c]) <= gcs[r] * 0.55f + 1e-5f,
                          "CUDA fine_delta=4.0f row absmax fallback preserves full dynamic range");
                }
            }
#endif
            /* Stale host-thread CUDA error isolation: invalid device create must not poison subsequent valid ops */
            ftq_ctx *bad_ctx = nullptr;
            CHECK(ftq_ctx_create_cuda(9999, &bad_ctx) != FTQ_OK, "invalid cuda device rejected");
            std::vector<float> post_err(17 * 19);
            CHECK(cuda_decode_f32_host(cctx, ct, 17, 19, post_err.data(), FTQ_DOMAIN_STORED, FTQ_DECODE_KEEP_ROTATED) == FTQ_OK,
                  "CUDA decode succeeds despite prior stale CUDA error on calling thread");
            ftq_weight_destroy(ct);

            auto enc_p = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool, &fast_eo);
            auto tvp = enc_p.view();
            CHECK(bind_host_tensor(cctx, &tvp, &ct) == FTQ_OK, "cuda padded dec tensor");
            std::vector<float> cpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> gpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
            CHECK(ftq_test::cpu_decode_f32(&tvp, 0, 0, cpu_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu padded dec");
            CHECK(cuda_decode_f32_host(cctx, ct, 32, 32, gpu_pad.data(), FTQ_DOMAIN_STORED,
                                       FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "cuda padded dec");
            for (float v : gpu_pad) CHECK(std::isfinite(v), "cuda padded decode fills all 32x32 elements");
            CHECK(std::memcmp(cpu_pad.data(), gpu_pad.data(), cpu_pad.size() * sizeof(float)) == 0,
                  "CUDA FTQ_DECODE_PADDED bit-identical to CPU");
            ftq_weight_destroy(ct);
        }
        ftq_ctx_destroy(cctx);
        printf("[PASS] 7. CUDA GPU bit-exact decode (incl. PADDED), dequant_i8 (4-LUT + 17x19 + off-grid + mixed var-rate) & GEMV verified\n");
    }

    /* 7d. Single eligible tile-row mixed overflow vs non-overflow CUDA dequant_i8 parity */
    {
        ftq::ThreadPool pool(2);
        std::vector<float> Wmix(16u * 32u, 0.0f);
        for (uint32_t c = 0; c < 32u; c++) Wmix[0u * 32u + c] = (c & 1u) ? -0.25f : 0.25f;
        for (uint32_t c = 0; c < 31u; c++) Wmix[1u * 32u + c] = 0.05f;
        Wmix[1u * 32u + 31u] = 10.0f;
        for (uint32_t r = 3u; r < 16u; r++)
            for (uint32_t c = 0; c < 32u; c++) Wmix[r * 32u + c] = ((r + c) & 1u) ? 0.3f : -0.3f;

        ftq_encode_opts mix_opts{};
        ftq_encode_opts_init(&mix_opts);
        mix_opts.quality = FTQ_QUALITY_FAST;
        mix_opts.refine_iters = 1u;
        auto enc_mix = ftq::encode_f32(Wmix.data(), 16u, 32u, 24u, 0u, FTQ_QUALITY_FAST, &pool,
                                       &mix_opts, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
        ftq_ctx *mix_cctx = nullptr;
        CHECK(ftq_ctx_create_cuda(0, &mix_cctx) == FTQ_OK, "mix cuda_create");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        enc_mix.fmt.fine_delta = 1.5f;
        auto tv_mix = enc_mix.view();
        const ptrdiff_t stride_bytes = 40;
        std::vector<int8_t> q_mix((size_t)16u * stride_bytes, (int8_t)0x5A);
        std::vector<float> s_mix(16u, -1.0f);
        CHECK(ftq_test::cpu_dequant_i8(&tv_mix, 0, 0, q_mix.data(), stride_bytes, s_mix.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "mix cpu dq_i8");

        ftq_weight *mix_ct = nullptr;
        CHECK(bind_host_tensor(mix_cctx, &tv_mix, &mix_ct) == FTQ_OK, "mix cuda_tensor_create");
        std::vector<int8_t> gq_mix(16u * 32u, (int8_t)0x5A);
        std::vector<float> gs_mix(16u, -1.0f);
        CHECK(cuda_dequant_i8_host(mix_cctx, mix_ct, 16u, 32u, gq_mix.data(), gs_mix.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "mix cuda dq_i8");
        for (uint32_t r = 0; r < 16u; r++) {
            CHECK(std::fabs(s_mix[r] - gs_mix[r]) <= 1e-6f * (1.0f + std::fabs(s_mix[r])),
                  "CUDA single eligible tile-row mixed-overflow scales match CPU");
            CHECK(std::memcmp(q_mix.data() + (size_t)r * stride_bytes, gq_mix.data() + (size_t)r * 32u, 32u) == 0,
                  "CUDA single eligible tile-row mixed-overflow codes match CPU bit-for-bit");
        }
        ftq_weight_destroy(mix_ct);
#endif

        enc_mix.fmt.fine_delta = 0.1f;
        auto tv_off = enc_mix.view();
        ftq_weight *off_ct = nullptr;
        CHECK(bind_host_tensor(mix_cctx, &tv_off, &off_ct) == FTQ_OK, "off cuda_tensor_create");
        std::vector<int8_t> gq_off(16u * 32u, (int8_t)0x5A);
        std::vector<float> gs_off(16u, -1.0f);
        CHECK(cuda_dequant_i8_host(mix_cctx, off_ct, 16u, 32u, gq_off.data(), gs_off.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "off cuda dq_i8");
        CHECK(gs_off[2] == 0.0f, "CUDA off-grid zero row 2 scale == 0");
        for (uint32_t c = 0; c < 32u; c++)
            CHECK(gq_off[(size_t)2u * 32u + c] == 0, "CUDA off-grid zero row 2 codes == 0");
        ftq_weight_destroy(off_ct);
        ftq_ctx_destroy(mix_cctx);
    }

    /* 7e. Off-grid tiny/subnormal scale (2^-125 and 2^-135) dequant_i8 parity (cached + row-owned + device) */
    for (float rs_val : {std::ldexp(1.0f, -125), std::ldexp(1.0f, -135)}) {
        const uint32_t Rt = 17u, Ct = 32u;
        ftq_format fmt_t{};
        ftq_format_init(&fmt_t, Rt, Ct, 16u); /* nc=32, fb=0 */
        fmt_t.flags = FTQ_FLAG_CUSTOM_LUT;
        fmt_t.lut_kind = FTQ_LUT_FP16_1024;
        fmt_t.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt_t.lut_version = FTQ_LUT_VER_CUSTOM;
        fmt_t.scale_kind = FTQ_SCALE_FP32;

        ftq_buffer_sizes bsz{};
        CHECK(ftq_encode_sizes(&fmt_t, nullptr, &bsz) == FTQ_OK, "tiny dq_i8 sizes");
        std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
        std::vector<uint8_t> clut(bsz.lut_bytes, 0u);
        const uint16_t h1 = f32_to_f16(1.0f);
        const uint16_t h05 = f32_to_f16(0.5f);
        std::memcpy(clut.data(), &h1, 2u);
        std::memcpy(clut.data() + 2u, &h05, 2u);
        std::vector<float> sc(bsz.scales_bytes / sizeof(float), rs_val);

        ftq_tensor tv_t{};
        tv_t.fmt = fmt_t;
        tv_t.payload = pay.data();
        tv_t.payload_bytes = pay.size();
        tv_t.scales = sc.data();
        tv_t.scales_bytes = sc.size() * sizeof(float);
        tv_t.lut = clut.data();

        std::vector<int8_t> cq((size_t)Rt * Ct), gq((size_t)Rt * Ct);
        std::vector<float> cs(Rt), gs(Rt);
        CHECK(ftq_test::cpu_dequant_i8(&tv_t, 0, 0, cq.data(), (ptrdiff_t)Ct, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "tiny dq_i8 cpu ref");
        CHECK(cq[0] == 127 && cq[1] == 64, "tiny dq_i8 cpu ref [127, 64]");

        ftq_ctx *tctx = nullptr;
        CHECK(ftq_ctx_create_cuda(0, &tctx) == FTQ_OK, "tiny dq_i8 cuda_create");
        ftq_weight *ct_cached = nullptr;
        CHECK(bind_host_tensor(tctx, &tv_t, &ct_cached) == FTQ_OK, "tiny dq_i8 tensor_create");
        CHECK(cuda_dequant_i8_host(tctx, ct_cached, Rt, Ct, gq.data(), gs.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "tiny dq_i8 cached");
        CHECK(gq[0] == 127 && gq[1] == 64, "tiny dq_i8 cached produces [127, 64]");
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "tiny dq_i8 cached matches CPU bit-for-bit");
        CHECK(std::memcmp(cs.data(), gs.data(), cs.size() * sizeof(float)) == 0, "tiny dq_i8 cached scales match CPU");
        ftq_weight_destroy(ct_cached);

        /* Also exercise row-owned & device-output paths via FTQ_BIND_FROM_SECTIONS */
        uint8_t *d_pay = nullptr, *d_lut = nullptr;
        float *d_sc = nullptr, *d_out_sc = nullptr;
        int8_t *d_out_q = nullptr;
        CHECK(cudaMalloc(&d_pay, pay.size()) == cudaSuccess, "tiny dq_i8 d_pay");
        CHECK(cudaMalloc(&d_lut, clut.size()) == cudaSuccess, "tiny dq_i8 d_lut");
        CHECK(cudaMalloc(&d_sc, sc.size() * sizeof(float)) == cudaSuccess, "tiny dq_i8 d_sc");
        CHECK(cudaMalloc(&d_out_q, gq.size()) == cudaSuccess, "tiny dq_i8 d_out_q");
        CHECK(cudaMalloc(&d_out_sc, gs.size() * sizeof(float)) == cudaSuccess, "tiny dq_i8 d_out_sc");
        CHECK(cudaMemcpy(d_pay, pay.data(), pay.size(), cudaMemcpyHostToDevice) == cudaSuccess, "tiny dq_i8 h2d pay");
        CHECK(cudaMemcpy(d_lut, clut.data(), clut.size(), cudaMemcpyHostToDevice) == cudaSuccess, "tiny dq_i8 h2d lut");
        CHECK(cudaMemcpy(d_sc, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "tiny dq_i8 h2d sc");

        ftq_sections sec{};
        ftq_sections_init(&sec);
        sec.payload = ftq_buf_ptr(d_pay, pay.size());
        sec.scales = ftq_buf_ptr(d_sc, sc.size() * sizeof(float));
        sec.lut = ftq_buf_ptr(d_lut, clut.size());
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_SECTIONS;
        bd.fmt = &fmt_t;
        bd.sections = &sec;
        ftq_weight *ct_ptrs = nullptr;
        CHECK(ftq_weight_bind(tctx, &bd, &ct_ptrs) == FTQ_OK, "tiny dq_i8 FROM_SECTIONS");
        std::fill(gq.begin(), gq.end(), int8_t(0));
        std::fill(gs.begin(), gs.end(), 0.0f);
        CHECK(cuda_dequant_i8_host(tctx, ct_ptrs, Rt, Ct, gq.data(), gs.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "tiny dq_i8 row-owned");
        CHECK(gq[0] == 127 && gq[1] == 64, "tiny dq_i8 row-owned produces [127, 64]");
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "tiny dq_i8 row-owned matches CPU bit-for-bit");
        CHECK(std::memcmp(cs.data(), gs.data(), cs.size() * sizeof(float)) == 0, "tiny dq_i8 row-owned scales match CPU");

        cudaStream_t dq_stream = nullptr;
        CHECK(cudaStreamCreate(&dq_stream) == cudaSuccess, "tiny dq_i8 stream");
        CHECK(cudaMemset(d_out_q, 0, gq.size()) == cudaSuccess, "tiny dq_i8 memset q");
        CHECK(cudaMemset(d_out_sc, 0, gs.size() * sizeof(float)) == cudaSuccess, "tiny dq_i8 memset sc");
        {
            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst_dtype = FTQ_DTYPE_I8;
            dop.domain = FTQ_DOMAIN_STORED;
            dop.flags = FTQ_DECODE_KEEP_ROTATED;
            dop.dst = ftq_buf_ptr(d_out_q, gq.size());
            dop.dst_scales = ftq_buf_ptr(d_out_sc, gs.size() * sizeof(float));
            dop.dst_row_stride_bytes = uint64_t(Ct);
            ftq_cmd cmd = ftq_cmd_cuda(dq_stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
            CHECK(ftq_decode(tctx, &cmd, ct_ptrs, &dop) == FTQ_OK, "tiny dq_i8 device");
        }
        CHECK(cudaStreamSynchronize(dq_stream) == cudaSuccess, "tiny dq_i8 stream sync");
        CHECK(cudaMemcpy(gq.data(), d_out_q, gq.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "tiny dq_i8 d2h q");
        CHECK(cudaMemcpy(gs.data(), d_out_sc, gs.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "tiny dq_i8 d2h sc");
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "tiny dq_i8 device matches CPU bit-for-bit");
        CHECK(std::memcmp(cs.data(), gs.data(), cs.size() * sizeof(float)) == 0, "tiny dq_i8 device scales match CPU");
        cudaStreamDestroy(dq_stream);

        ftq_weight_destroy(ct_ptrs);
        cudaFree(d_out_sc);
        cudaFree(d_out_q);
        cudaFree(d_sc);
        cudaFree(d_lut);
        cudaFree(d_pay);
        ftq_ctx_destroy(tctx);
    }

    /* 7f. CUDA Row-Trellis (FTQ_FLAG_ROW_TILE) decode & ftq_get_rows */
    {
        ftq::ThreadPool pool(4);
        const ftq_encode_opts fast_eo = fast_test_encode_opts();
        ftq_ctx *rctx = nullptr;
        CHECK(ftq_ctx_create_cuda(0, &rctx) == FTQ_OK, "row_tile cuda_create");
        cudaStream_t rstream = nullptr;
        CHECK(cudaStreamCreate(&rstream) == cudaSuccess, "row_tile stream");

        const uint32_t Rr = 7u, Cr = 200u;
        std::vector<float> W((size_t)Rr * Cr);
        for (size_t i = 0; i < W.size(); ++i) W[i] = 0.35f * std::sin((float)(i * 17 + 5));

        for (uint32_t fl : {FTQ_FLAG_ROW_TILE, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128}) {
            for (uint16_t q3 : {(uint16_t)8u, (uint16_t)9u, (uint16_t)16u, (uint16_t)24u,
                                (uint16_t)32u, (uint16_t)40u, (uint16_t)48u, (uint16_t)56u, (uint16_t)64u}) {
                auto enc = ftq::encode_f32(W.data(), Rr, Cr, q3, fl, FTQ_QUALITY_FAST, &pool, &fast_eo);
                auto tv = enc.view();
                std::vector<float> cpu_dec((size_t)Rr * Cr);
                std::vector<uint16_t> cpu_dec16((size_t)Rr * Cr);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), (ptrdiff_t)(Cr * sizeof(float)), 0u, nullptr) == FTQ_OK, "row_tile cpu f32");
                CHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, cpu_dec16.data(), (ptrdiff_t)(Cr * sizeof(uint16_t)), 0u, nullptr) == FTQ_OK, "row_tile cpu f16");

                ftq_weight *ct = nullptr;
                CHECK(bind_host_tensor(rctx, &tv, &ct) == FTQ_OK, "row_tile cuda tensor create");
                std::vector<float> gpu_dec((size_t)Rr * Cr);
                CHECK(cuda_decode_f32_host(rctx, ct, Rr, Cr, gpu_dec.data(), FTQ_DOMAIN_LOGICAL, FTQ_DECODE_DEFAULT, rstream) == FTQ_OK,
                      "row_tile cuda decode_f32");
                CHECK(std::memcmp(cpu_dec.data(), gpu_dec.data(), cpu_dec.size() * sizeof(float)) == 0,
                      "row_tile cuda decode_f32 bit-exact");

                const int32_t rids[] = {5, 0, -1, 6, 7, 2};
                const uint32_t n_ids = 6u, dst_cols = Cr + 8u;
                int32_t *d_ids = nullptr;
                float *d_gr = nullptr;
                uint16_t *d_f16 = nullptr, *d_gr16 = nullptr;
                uint32_t *d_status = nullptr;
                CHECK(cudaMalloc(&d_ids, sizeof(rids)) == cudaSuccess, "row_tile d_ids");
                CHECK(cudaMalloc(&d_gr, (size_t)n_ids * dst_cols * sizeof(float)) == cudaSuccess, "row_tile d_gr");
                CHECK(cudaMalloc(&d_gr16, (size_t)n_ids * dst_cols * sizeof(uint16_t)) == cudaSuccess, "row_tile d_gr16");
                CHECK(cudaMalloc(&d_f16, (size_t)Rr * Cr * sizeof(uint16_t)) == cudaSuccess, "row_tile d_f16");
                CHECK(cudaMalloc(&d_status, sizeof(uint32_t)) == cudaSuccess, "row_tile d_status");
                CHECK(cudaMemcpy(d_ids, rids, sizeof(rids), cudaMemcpyHostToDevice) == cudaSuccess, "row_tile ids h2d");
                CHECK(cudaMemset(d_gr, 0x55, (size_t)n_ids * dst_cols * sizeof(float)) == cudaSuccess, "row_tile gr memset");
                CHECK(cudaMemset(d_status, 0, sizeof(uint32_t)) == cudaSuccess, "row_tile status memset");

                ftq_cmd rcmd = ftq_cmd_cuda(rstream, ftq_buf_null(), FTQ_CMD_DEFAULT);
                {
                    ftq_decode_op dop{};
                    ftq_decode_op_init(&dop);
                    dop.dst_dtype = FTQ_DTYPE_F16;
                    dop.domain = FTQ_DOMAIN_LOGICAL;
                    dop.dst = ftq_buf_ptr(d_f16, (uint64_t)Rr * Cr * sizeof(uint16_t));
                    dop.dst_row_stride_bytes = uint64_t(Cr) * sizeof(uint16_t);
                    CHECK(ftq_decode(rctx, &rcmd, ct, &dop) == FTQ_OK, "row_tile cuda decode_f16_device");
                }
                {
                    ftq_get_rows_op grop{};
                    ftq_get_rows_op_init(&grop);
                    grop.n_rows = n_ids;
                    grop.dst_dtype = FTQ_DTYPE_F32;
                    grop.flags = FTQ_GET_ROWS_STRICT_OOB;
                    grop.row_ids = ftq_buf_ptr(d_ids, sizeof(rids));
                    grop.dst = ftq_buf_ptr(d_gr, (uint64_t)n_ids * dst_cols * sizeof(float));
                    grop.dst_row_stride_bytes = uint64_t(dst_cols) * sizeof(float);
                    grop.status = ftq_buf_ptr(d_status, sizeof(uint32_t));
                    CHECK(ftq_get_rows(rctx, &rcmd, ct, &grop) == FTQ_OK, "row_tile cuda get_rows f32");

                    grop.dst_dtype = FTQ_DTYPE_F16;
                    grop.flags = FTQ_GET_ROWS_DEFAULT;
                    grop.status = ftq_buf_null();
                    grop.dst = ftq_buf_ptr(d_gr16, (uint64_t)n_ids * dst_cols * sizeof(uint16_t));
                    grop.dst_row_stride_bytes = uint64_t(dst_cols) * sizeof(uint16_t);
                    CHECK(ftq_get_rows(rctx, &rcmd, ct, &grop) == FTQ_OK, "row_tile cuda get_rows f16");
                }
                std::vector<uint16_t> h_f16((size_t)Rr * Cr), h_gr16((size_t)n_ids * dst_cols);
                std::vector<float> h_gr((size_t)n_ids * dst_cols);
                uint32_t h_status = 0u;
                CHECK(cudaMemcpyAsync(h_f16.data(), d_f16, h_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, rstream) == cudaSuccess, "row_tile d2h1");
                CHECK(cudaMemcpyAsync(h_gr.data(), d_gr, h_gr.size() * sizeof(float), cudaMemcpyDeviceToHost, rstream) == cudaSuccess, "row_tile d2h2");
                CHECK(cudaMemcpyAsync(h_gr16.data(), d_gr16, h_gr16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, rstream) == cudaSuccess, "row_tile d2h3");
                CHECK(cudaMemcpyAsync(&h_status, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost, rstream) == cudaSuccess, "row_tile d2h4");
                CHECK(cudaStreamSynchronize(rstream) == cudaSuccess, "row_tile sync");
                CHECK((h_status & FTQ_MOE_STATUS_OOB_INDEX) != 0u, "STRICT_OOB records FTQ_MOE_STATUS_OOB_INDEX");
                CHECK(std::memcmp(cpu_dec16.data(), h_f16.data(), cpu_dec16.size() * sizeof(uint16_t)) == 0,
                      "row_tile cuda decode_f16 matches CPU");
                for (uint32_t k = 0; k < n_ids; ++k) {
                    const float *rowp = h_gr.data() + (size_t)k * dst_cols;
                    const uint16_t *rowp16 = h_gr16.data() + (size_t)k * dst_cols;
                    if (rids[k] < 0 || rids[k] >= (int32_t)Rr) {
                        for (uint32_t c = 0; c < Cr; ++c) {
                            CHECK(rowp[c] == 0.0f, "cuda get_rows zeros OOB/negative id");
                            CHECK(rowp16[c] == 0u, "cuda get_rows f16 zeros OOB/negative id");
                        }
                    } else {
                        CHECK(std::memcmp(rowp, &cpu_dec[(size_t)rids[k] * Cr], Cr * sizeof(float)) == 0,
                              "cuda get_rows_f32 matches CPU decode");
                        CHECK(std::memcmp(rowp16, &cpu_dec16[(size_t)rids[k] * Cr], Cr * sizeof(uint16_t)) == 0,
                              "cuda get_rows_f16 matches CPU decode");
                    }
                }

                {
                    ftq_decode_op bad_i8{};
                    ftq_decode_op_init(&bad_i8);
                    bad_i8.dst_dtype = FTQ_DTYPE_I8;
                    bad_i8.domain = FTQ_DOMAIN_STORED;
                    bad_i8.dst = ftq_buf_ptr(d_gr, (uint64_t)Rr * Cr);
                    bad_i8.dst_scales = ftq_buf_ptr(d_f16, (uint64_t)Rr * sizeof(float));
                    CHECK(ftq_decode(rctx, &rcmd, ct, &bad_i8) == FTQ_ERROR_UNSUPPORTED,
                          "cuda dequant_i8 rejects ROW_TILE");
                }
                std::vector<float> hx(Cr, 1.0f), hy(Rr, 0.0f);
                CHECK(cuda_gemv_f32_host(rctx, ct, Rr, Cr, hx.data(), hy.data(), rstream) == FTQ_ERROR_UNSUPPORTED,
                      "cuda linear rejects ROW_TILE");

                cudaFree(d_status); cudaFree(d_f16); cudaFree(d_gr16); cudaFree(d_gr); cudaFree(d_ids);
                ftq_weight_destroy(ct);
            }
        }
        cudaStreamDestroy(rstream);
        ftq_ctx_destroy(rctx);
        std::printf("[PASS] 7f. CUDA row-trellis (FTQ_FLAG_ROW_TILE) & ftq_get_rows verified\n");
    }

    return run_cuda_basic_and_zero_copy();
}
