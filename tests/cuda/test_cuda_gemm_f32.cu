// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"
#include <condition_variable>
#include <mutex>
#include <thread>

using namespace ftq_cuda_test;

int ftq_test_cuda_gemm_f32(void) {
    ftq_ctx *ctx = nullptr;
    CCHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "s2 cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "s2 stream create");

    auto run_epi = [&](ftq_ctx *c, const ftq_weight *w, const ftq_weight *w_gate,
                       uint32_t batch, const void *dx, ptrdiff_t xs_b,
                       const void *db, const void *dgb, const ftq_epilogue *ep_in,
                       void *dy, ptrdiff_t ys_b, uint32_t prec_flags, cudaStream_t s,
                       uint32_t cmd_flags = FTQ_CMD_DEFAULT, ftq_buf scratch = ftq_buf_null()) -> ftq_status {
        ftq_epilogue ep_copy{};
        std::vector<uint8_t> ext_buf;
        const ftq_epilogue *ep_arg = nullptr;
        if (ep_in) {
            auto patch_ep = [&](ftq_epilogue *dst) {
                if (w_gate) dst->w_gate = w_gate;
                if (db) dst->bias = ftq_buf_ptr(db, FTQ_BUF_UNSIZED);
                if (dgb) dst->gate_bias = ftq_buf_ptr(dgb, FTQ_BUF_UNSIZED);
            };
            if (ep_in->struct_size <= sizeof(ftq_epilogue)) {
                std::memcpy(&ep_copy, ep_in, ep_in->struct_size);
                patch_ep(&ep_copy);
                ep_arg = &ep_copy;
            } else {
                ext_buf.resize(ep_in->struct_size);
                std::memcpy(ext_buf.data(), ep_in, ep_in->struct_size);
                patch_ep(reinterpret_cast<ftq_epilogue *>(ext_buf.data()));
                ep_arg = reinterpret_cast<const ftq_epilogue *>(ext_buf.data());
            }
        }
        return cuda_linear_device(c, s, w, batch, dx, FTQ_DTYPE_F32, xs_b,
                                  dy, FTQ_DTYPE_F32, ys_b, prec_flags, ep_arg, cmd_flags, scratch);
    };

    /* 9a. Dense ftq_cuda_gemm_f32_device: ABI/flag errors, >65504 pure-F32, 3-tier flags, strides */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo = fast_test_encode_opts();

        auto run_dense_f32 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t x_stride_b,
                                 ptrdiff_t y_stride_b, uint32_t flags, float x_scale,
                                 double tol, const char *tag) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = x_stride_b ? (x_stride_b / ptrdiff_t(sizeof(float))) : ptrdiff_t(C);
            const ptrdiff_t ld_y = y_stride_b ? (y_stride_b / ptrdiff_t(sizeof(float))) : ptrdiff_t(R);
            ftq_weight *ct = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, tag);

            const size_t x_elems = batch ? (size_t(batch - 1u) * size_t(ld_x) + C) : 1u;
            const size_t y_elems = batch ? (size_t(batch - 1u) * size_t(ld_y) + R) : 1u;
            std::vector<float> hx(x_elems, 0.0f), hy(y_elems, -777.0f), ref_y((size_t)batch * R, 0.0f);
            for (uint32_t m = 0; m < batch; ++m) {
                std::vector<float> xm(C);
                for (uint32_t c = 0; c < C; ++c) {
                    float v = x_scale * (0.6f * std::sin(float(c * 7u + m * 13u + 1u)) +
                                         0.4f * ((c & 1u) ? 1.0f : -1.0f));
                    hx[size_t(m) * size_t(ld_x) + c] = v;
                    xm[c] = v;
                }
                CCHECK(ftq_test::cpu_gemv_f32(&tv, xm.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, tag);
            }

            float *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, x_elems * sizeof(float)) == cudaSuccess, "d_f32 malloc dx");
            CCHECK(cudaMalloc(&dy, y_elems * sizeof(float)) == cudaSuccess, "d_f32 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "d_f32 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(float), stream) == cudaSuccess, "d_f32 zero dy");
            CCHECK(cuda_linear_device(ctx, stream, ct, batch, dx, FTQ_DTYPE_F32, x_stride_b,
                                      dy, FTQ_DTYPE_F32, y_stride_b, flags) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(hy.data(), dy, y_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d_f32 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "d_f32 sync");

            for (uint32_t m = 0; m < batch; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    float gv = hy[size_t(m) * size_t(ld_y) + r];
                    CCHECK(std::isfinite(gv), tag);
                    double rv = double(ref_y[size_t(m) * R + r]);
                    double d = double(gv) - rv;
                    err2 += d * d;
                    norm2 += rv * rv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_weight_destroy(ct);
            return 0;
        };

        /* Pure-F32 (>65504 |x| & |y| with FP32 scales) + contract error codes */
        {
            const uint32_t R = 96u, C = 128u;
            std::vector<float> W((size_t)R * C), W_rb((size_t)128u * 128u);
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] = 2.5f * std::sin(float(i * 11u + 3u)) + 0.5f * ((i & 1u) ? 1.0f : -1.0f);
            }
            for (size_t i = 0; i < W_rb.size(); ++i) {
                W_rb[i] = 2.5f * std::sin(float(i * 11u + 3u)) + 0.5f * ((i & 1u) ? 1.0f : -1.0f);
            }
            auto enc_u = ftq::encode_f32(W.data(), R, C, 32u, 0u, FTQ_QUALITY_FAST,
                                         &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc_rb = ftq::encode_f32(W_rb.data(), 128u, 128u, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                          &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc_fp16lut = ftq::encode_f32(W.data(), R, C, 44u, 0u, FTQ_QUALITY_FAST,
                                               &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);

            auto enc_rb_fp16 = ftq::encode_f32(W_rb.data(), 128u, 128u, 44u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                               &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);

            /* Error contract checks */
            {
                ftq_weight *ct_err = nullptr;
                ftq_tensor tv_err = enc_u.view();
                CCHECK(bind_host_tensor(ctx, &tv_err, &ct_err) == FTQ_OK, "err ct");
                float *dummy = nullptr;
                uint16_t *dummy16 = nullptr;
                CCHECK(cudaMalloc(&dummy, 256u * sizeof(float)) == cudaSuccess, "err malloc");
                dummy16 = reinterpret_cast<uint16_t *>(dummy);
                CCHECK(cuda_linear_device(ctx, stream, ct_err, 2u, dummy, FTQ_DTYPE_F32, 0, dummy, FTQ_DTYPE_F32, 0, (1u << 10)) == FTQ_ERROR_UNSUPPORTED, "f32 unknown flag -> UNSUPPORTED");
                CCHECK(cuda_linear_device(ctx, stream, ct_err, 2u, dummy16, FTQ_DTYPE_F16, 0, dummy16, FTQ_DTYPE_F16, 0, (1u << 10)) == FTQ_ERROR_UNSUPPORTED, "f16 unknown flag -> UNSUPPORTED");
                CCHECK(cuda_linear_device(ctx, stream, ct_err, 2u, dummy, FTQ_DTYPE_F32, 3, dummy, FTQ_DTYPE_F32, 0, FTQ_PREC_F32) == FTQ_ERROR_BAD_ALIGNMENT, "f32 unaligned stride -> BAD_ALIGNMENT");
                CCHECK(cuda_linear_device(ctx, stream, ct_err, 2u, dummy16, FTQ_DTYPE_F16, 1, dummy16, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_ERROR_BAD_ALIGNMENT, "f16 unaligned stride -> BAD_ALIGNMENT");
                {
                    ftq_linear_op neg_op{};
                    ftq_linear_op_init(&neg_op);
                    neg_op.batch = 2u;
                    neg_op.x = ftq_buf_ptr(dummy, FTQ_BUF_UNSIZED);
                    neg_op.y = ftq_buf_ptr(dummy, FTQ_BUF_UNSIZED);
                    neg_op.x_row_stride_bytes = uint64_t(int64_t(-4));
                    ftq_cmd ncmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
                    CCHECK(ftq_linear(ctx, &ncmd, ct_err, &neg_op) == FTQ_ERROR_BAD_SHAPE, "f32 negative stride -> BAD_SHAPE");
                }
                CCHECK(cuda_linear_device(ctx, stream, ct_err, 2u, dummy, FTQ_DTYPE_F32, ptrdiff_t((C - 1u) * sizeof(float)), dummy, FTQ_DTYPE_F32, 0, FTQ_PREC_F32) == FTQ_ERROR_BUFFER_TOO_SMALL, "f32 short stride -> BUFFER_TOO_SMALL");
                CCHECK(cuda_linear_device(ctx, stream, ct_err, UINT32_MAX, dummy, FTQ_DTYPE_F32, 0, dummy, FTQ_DTYPE_F32, 0, FTQ_PREC_F32) == FTQ_ERROR_BAD_SHAPE, "f32 max batch -> BAD_SHAPE");
                CCHECK(cuda_linear_device(ctx, stream, ct_err, UINT32_MAX - 14u, dummy, FTQ_DTYPE_F32, 0, dummy, FTQ_DTYPE_F32, 0, FTQ_PREC_F32) == FTQ_ERROR_BAD_SHAPE, "f32 wrap batch -> BAD_SHAPE");
                CCHECK(cuda_linear_device(ctx, stream, ct_err, UINT32_MAX - 14u, dummy16, FTQ_DTYPE_F16, 0, dummy16, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_FP16) == FTQ_ERROR_BAD_SHAPE, "f16 wrap batch -> BAD_SHAPE");
                cudaFree(dummy);
                ftq_weight_destroy(ct_err);
            }

            const ptrdiff_t xs_nt = ptrdiff_t((C + 3u) * sizeof(float));
            const ptrdiff_t ys_nt = ptrdiff_t((R + 5u) * sizeof(float));
            for (uint32_t B : {1u, 4u, 35u}) {
                if (run_dense_f32(enc_u.view(), B, xs_nt, ys_nt, FTQ_PREC_F32, 70000.0f, 1e-4, "dense f32 default >65504 unrot") != 0) return 1;
                if (run_dense_f32(enc_rb.view(), B, ptrdiff_t((128u + 3u) * sizeof(float)), ptrdiff_t((128u + 5u) * sizeof(float)),
                                  FTQ_PREC_F32, 70000.0f, 1e-4, "dense f32 default >65504 rot_both") != 0) return 1;
            }
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_PREC_ALLOW_FP16, 1.0f, 3e-3, "dense f32 allow_fp16") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_PREC_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 unrot 70000 allow_fp16") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_PREC_ALLOW_W8A8, 1.0f, 2e-2, "dense f32 allow_w8a8 int8") != 0) return 1;
            /* batch=1 |x| > 65504 runs the fast dp4a / half2 GEMV: per-tile activation scaling must stay finite */
            if (run_dense_f32(enc_u.view(), 1u, 0, 0, FTQ_PREC_ALLOW_W8A8, 70000.0f, 1.5e-2, "dense f32 b1 70000 allow_w8a8") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 1u, 0, 0, FTQ_PREC_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 b1 70000 allow_fp16") != 0) return 1;
            /* ALLOW_W8A8 WITHOUT ALLOW_FP16 on FP16-LUT tensor MUST fall back to pure-F32 (no Inf on >65504!) */
            if (run_dense_f32(enc_fp16lut.view(), 35u, xs_nt, ys_nt, FTQ_PREC_ALLOW_W8A8, 70000.0f, 1e-4, "dense f32 allow_w8a8->f32 fallback >65504") != 0) return 1;
            /* ALLOW_W8A8 | ALLOW_FP16 on FP16-LUT tensor falls back cleanly to FP16 MMA */
            if (run_dense_f32(enc_fp16lut.view(), 35u, xs_nt, ys_nt, FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, 1.0f, 3e-3, "dense f32 w8a8|fp16->fp16 fallback") != 0) return 1;
            /* ROT_IN domain check: sign-aligned +/-6000 reaches ~67882 (>65504 FP16 max) post-FWHT,
             * and large values (+/-70000) must all stay finite via automatic power-of-two scaling / F32 / W8A8. */
            auto run_coherent_f32 = [&](const ftq_tensor &tv, uint32_t flags, float amp, double tol, const char *tag) -> int {
                const uint32_t B = 35u, D = tv.fmt.cols, O = tv.fmt.rows;
                const ptrdiff_t xs_c = ptrdiff_t((D + 3u) * sizeof(float));
                const ptrdiff_t ys_c = ptrdiff_t((O + 5u) * sizeof(float));
                const size_t ld_x = size_t(xs_c) / sizeof(float), ld_y = size_t(ys_c) / sizeof(float);
                std::vector<float> hx((size_t)B * ld_x, 0.0f), hy((size_t)B * ld_y, -1.0f), ref((size_t)B * O, 0.0f);
                for (uint32_t m = 0; m < B; ++m) {
                    for (uint32_t c = 0; c < D; ++c) {
                        bool neg = tv.signs_in ? (((tv.signs_in[c / 8u] >> (c & 7u)) & 1u) != 0u) : ((c & 1u) != 0u);
                        float scale_m = (m == 0u) ? 0.25f : amp; /* mix small normal row + coherent extreme rows */
                        hx[(size_t)m * ld_x + c] = neg ? -scale_m : scale_m;
                    }
                    CCHECK(ftq_test::cpu_gemv_f32(&tv, &hx[(size_t)m * ld_x], &ref[(size_t)m * O], nullptr) == FTQ_OK, tag);
                }
                ftq_weight *ct = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv, &ct) == FTQ_OK, tag);
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cuda_linear_device(ctx, stream, ct, B, dx, FTQ_DTYPE_F32, xs_c, dy, FTQ_DTYPE_F32, ys_c, flags) == FTQ_OK, tag);
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);
                for (uint32_t m = 0; m < B; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < O; ++r) {
                        float gv = hy[(size_t)m * ld_y + r];
                        CCHECK(std::isfinite(gv), tag);
                        double rv = double(ref[(size_t)m * O + r]);
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
                }
                cudaFree(dy); cudaFree(dx);
                ftq_weight_destroy(ct);
                return 0;
            };
            if (run_coherent_f32(enc_rb.view(), FTQ_PREC_ALLOW_FP16, 6000.0f, 3e-3, "dense f32 rot_both coherent 6000 allow_fp16") != 0) return 1;
            if (run_coherent_f32(enc_rb.view(), FTQ_PREC_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 rot_both coherent 70000 allow_fp16") != 0) return 1;
            if (run_coherent_f32(enc_rb.view(), FTQ_PREC_ALLOW_W8A8, 6000.0f, 2e-2, "dense f32 rot_both coherent 6000 allow_w8a8") != 0) return 1;
            if (run_coherent_f32(enc_rb_fp16.view(), FTQ_PREC_ALLOW_W8A8, 6000.0f, 1e-4, "dense f32 rot_both fp16lut allow_w8a8->f32") != 0) return 1;
            if (run_coherent_f32(enc_rb_fp16.view(), FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, 6000.0f, 3e-3, "dense f32 rot_both fp16lut w8a8|fp16->fp16") != 0) return 1;
            /* Extreme +/-2^122 coherent input (unscaled butterfly sum 128 * 2^122 = Inf in F32) checked against double matmul */
            {
                std::vector<float> W_tiny(128u * 128u);
                for (size_t i = 0; i < W_tiny.size(); ++i) W_tiny[i] = 1e-4f * W_rb[i];
                auto enc_tiny = ftq::encode_f32(W_tiny.data(), 128u, 128u, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                                &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
                const ftq_tensor tv_t = enc_tiny.view();
                std::vector<float> wd(128u * 128u);
                CCHECK(ftq_test::cpu_decode_f32(&tv_t, 0, 0, wd.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode tiny");
                const uint32_t B_ex = 10u;
                std::vector<float> hx((size_t)B_ex * 128u), hy((size_t)B_ex * 128u, 0.0f);
                const float amp_ex = std::ldexp(1.0f, 122);
                for (uint32_t m = 0; m < B_ex; ++m) {
                    for (uint32_t c = 0; c < 128u; ++c) {
                        bool neg = (((tv_t.signs_in[c / 8u] >> (c & 7u)) & 1u) != 0u);
                        float amp = (m == 0u) ? 0.5f : amp_ex;
                        hx[(size_t)m * 128u + c] = neg ? -amp : amp;
                    }
                }
                ftq_weight *ct_ex = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv_t, &ct_ex) == FTQ_OK, "ct extreme");
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "dx extreme");
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "dy extreme");
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d extreme");
                CCHECK(cuda_linear_device(ctx, stream, ct_ex, B_ex, dx, FTQ_DTYPE_F32, 0, dy, FTQ_DTYPE_F32, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "dense 2^122 allow_fp16");
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h extreme");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync extreme");
                for (uint32_t m = 0; m < B_ex; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < 128u; ++r) {
                        double rv = 0.0;
                        for (uint32_t c = 0; c < 128u; ++c) rv += double(wd[(size_t)r * 128u + c]) * double(hx[(size_t)m * 128u + c]);
                        float gv = hy[(size_t)m * 128u + r];
                        CCHECK(std::isfinite(gv), "dense 2^122 finite");
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "dense 2^122 rel_err");
                }
                cudaFree(dy); cudaFree(dx);
                ftq_weight_destroy(ct_ex);
            }
        }
    }

    /* 9b. Fused epilogue: ftq_gemm_f32_with_epilogue (CPU) & ftq_cuda_gemm_f32_device_with_epilogue parity + ABI checks */
    {
        ftq::ThreadPool pool(4);
        ftq_encode_opts eo = fast_test_encode_opts();

        const uint32_t C = 1024u;
        const uint32_t R_small = 64u;   /* Hits SplitK for M=1 on multi-SM GPUs */
        const uint32_t R_large = 256u;  /* Large out_rows */
        const uint32_t R_odd   = 24u;   /* out_rows % 16 != 0 -> fallback for packed GLU */
        const uint32_t R_rot   = 128u;

        auto make_rand_w = [&](uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags, uint64_t seed) {
            std::vector<float> W((size_t)rows * cols);
            std::mt19937 rng(uint32_t(seed ^ 0x9E3779B9u));
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (float &v : W) v = nd(rng);
            return ftq::encode_f32(W.data(), rows, cols, rate_q3, flags, FTQ_QUALITY_FAST,
                                   &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
        };

        auto w_small      = make_rand_w(R_small, C, 32u, 0u, 11);
        auto w_small_g    = make_rand_w(R_small, C, 40u, 0u, 12); /* Different rate for mixed-rate dual */
        auto w_small_p    = make_rand_w(2u * R_small, C, 32u, 0u, 13);
        auto w_large      = make_rand_w(R_large, C, 32u, 0u, 14);
        auto w_large_p    = make_rand_w(2u * R_large, C, 32u, 0u, 15);
        auto w_odd_p      = make_rand_w(2u * R_odd, C, 32u, 0u, 16);
        auto w_rot        = make_rand_w(R_rot, R_rot, 32u, FTQ_FLAG_ROT_BOTH_128, 17);
        auto w_rot_p      = make_rand_w(2u * R_rot, R_rot, 32u, FTQ_FLAG_ROT_BOTH_128, 18);

        ftq_weight *cw_small = nullptr, *cw_small_g = nullptr, *cw_small_p = nullptr;
        ftq_weight *cw_large = nullptr, *cw_large_p = nullptr, *cw_odd_p = nullptr;
        ftq_weight *cw_rot = nullptr, *cw_rot_p = nullptr;
        auto create_ct = [&](const ftq::OwnedTensor &ot, ftq_weight **out) -> int {
            ftq_tensor tv = ot.view();
            CCHECK(bind_host_tensor(ctx, &tv, out) == FTQ_OK, "ex ct create");
            return 0;
        };
        if (create_ct(w_small, &cw_small) || create_ct(w_small_g, &cw_small_g) ||
            create_ct(w_small_p, &cw_small_p) || create_ct(w_large, &cw_large) ||
            create_ct(w_large_p, &cw_large_p) || create_ct(w_odd_p, &cw_odd_p) ||
            create_ct(w_rot, &cw_rot) || create_ct(w_rot_p, &cw_rot_p)) return 1;

        /* Negative ABI and validation checks on CPU and CUDA */
        {
            std::vector<float> hx(C, 0.5f), hy(R_small, 0.0f), hb(R_small, 0.1f);
            float *dx = nullptr, *dy = nullptr, *db = nullptr;
            CCHECK(cudaMalloc(&dx, 2u * C * sizeof(float)) == cudaSuccess, "ex neg malloc dx");
            CCHECK(cudaMalloc(&dy, 2u * R_small * sizeof(float)) == cudaSuccess, "ex neg malloc dy");
            CCHECK(cudaMalloc(&db, 2u * R_small * sizeof(float)) == cudaSuccess, "ex neg malloc db");
            const ftq_tensor tw = w_small.view();
            auto w_odd_shape = make_rand_w(15u, C, 32u, 0u, 99);
            const ftq_tensor tw_odd = w_odd_shape.view();
            ftq_weight *cw_bad_shape = nullptr;
            CCHECK(bind_host_tensor(ctx, &tw_odd, &cw_bad_shape) == FTQ_OK, "ex odd ct");

            /* struct_size ABI mismatch & dirty tail */
            struct { ftq_epilogue d; uint32_t extra; } ext{};
            ftq_epilogue_init(&ext.d);
            ext.d.struct_size = uint32_t(sizeof(ftq_epilogue)) - 1u;
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &ext.d, hy.data(), R_small * 4u, nullptr) == FTQ_ERROR_ABI_MISMATCH, "cpu small struct_size");
            CCHECK(run_epi(ctx, cw_small, nullptr, 1u, dx, 0, nullptr, nullptr, &ext.d, dy, 0, 0u, stream) == FTQ_ERROR_ABI_MISMATCH, "gpu small struct_size");
            ext.d.struct_size = 4097u;
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &ext.d, hy.data(), R_small * 4u, nullptr) == FTQ_ERROR_ABI_MISMATCH, "cpu big struct_size");
            CCHECK(run_epi(ctx, cw_small, nullptr, 1u, dx, 0, nullptr, nullptr, &ext.d, dy, 0, 0u, stream) == FTQ_ERROR_ABI_MISMATCH, "gpu big struct_size");
            ext.d.struct_size = sizeof(ext);
            ext.extra = 1u;
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &ext.d, hy.data(), R_small * 4u, nullptr) == FTQ_ERROR_UNSUPPORTED, "cpu dirty tail");
            CCHECK(run_epi(ctx, cw_small, nullptr, 1u, dx, 0, nullptr, nullptr, &ext.d, dy, 0, 0u, stream) == FTQ_ERROR_UNSUPPORTED, "gpu dirty tail");

            /* Unknown flags, swapped without packed, bad glu_op, bad dtype, EXPERT on dense */
            ftq_epilogue bad{};
            auto check_both = [&](ftq_status expect, const ftq_tensor *wg, const void *hb_p, const ftq_weight *cwg, const void *db_p, ptrdiff_t y_str_cpu, ptrdiff_t y_str_gpu, const char *msg) -> int {
                CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, wg, 1u, hx.data(), C * 4u, hb_p, nullptr, &bad, hy.data(), y_str_cpu, nullptr) == expect, msg);
                CCHECK(run_epi(ctx, cw_small, cwg, 1u, dx, 0, db_p, nullptr, &bad, dy, y_str_gpu, 0u, stream) == expect, msg);
                return 0;
            };
            ftq_epilogue_init(&bad); bad.flags = (1u << 5);
            if (check_both(FTQ_ERROR_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "unknown flag")) return 1;
            ftq_epilogue_init(&bad); bad.flags = FTQ_EPI_PACKED_SWAPPED;
            if (check_both(FTQ_ERROR_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "swapped without packed")) return 1;
            ftq_epilogue_init(&bad); bad.glu_op = 99u;
            if (check_both(FTQ_ERROR_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "bad glu_op")) return 1;
            ftq_epilogue_init(&bad); bad.bias_dtype = FTQ_DTYPE_F16;
            if (check_both(FTQ_ERROR_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "bad bias_dtype")) return 1;
            ftq_epilogue_init(&bad); bad.bias_kind = FTQ_BIAS_EXPERT;
            if (check_both(FTQ_ERROR_UNSUPPORTED, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "expert bias on dense")) return 1;
            ftq_epilogue_init(&bad); bad.flags = FTQ_EPI_PACKED_GATE_UP;
            if (check_both(FTQ_ERROR_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "packed with glu_none")) return 1;

            /* SITU requires CUSTOM_ALPHA | CUSTOM_LIMIT */
            ftq_epilogue_init(&bad); bad.glu_op = FTQ_GLU_SITU; bad.flags = FTQ_EPI_PACKED_GATE_UP;
            CCHECK(run_epi(ctx, cw_small_p, nullptr, 1u, dx, 0, nullptr, nullptr, &bad, dy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG,
                   "SITU without CUSTOM_ALPHA|LIMIT rejected");

            /* Invalid args & bad shapes */
            ftq_epilogue_init(&bad); bad.glu_op = FTQ_GLU_SWIGLU;
            if (check_both(FTQ_ERROR_INVALID_ARG, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "dual missing w_gate")) return 1;
            if (check_both(FTQ_ERROR_BAD_SHAPE, &tw_odd, nullptr, cw_bad_shape, nullptr, R_small * 4u, 0, "dual w_gate bad shape")) return 1;
            bad.flags = FTQ_EPI_PACKED_GATE_UP;
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw_odd, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &bad, hy.data(), 8u * 4u, nullptr) == FTQ_ERROR_BAD_SHAPE, "cpu packed odd rows");
            CCHECK(run_epi(ctx, cw_bad_shape, nullptr, 1u, dx, 0, nullptr, nullptr, &bad, dy, 0, 0u, stream) == FTQ_ERROR_BAD_SHAPE, "gpu packed odd rows");
            ftq_epilogue_init(&bad); bad.bias_kind = FTQ_BIAS_BCAST; bad.bias_row_stride_bytes = R_small * 4u;
            if (check_both(FTQ_ERROR_INVALID_ARG, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "bcast non-zero stride")) return 1;
            ftq_epilogue_init(&bad); bad.bias_kind = FTQ_BIAS_FULL; bad.bias_token_stride_bytes = R_small * 4u;
            if (check_both(FTQ_ERROR_INVALID_ARG, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "dense non-zero token stride")) return 1;
            ftq_epilogue_init(&bad); bad.bias_kind = FTQ_BIAS_FULL; bad.bias_row_stride_bytes = (R_small - 1u) * 4u;
            if (check_both(FTQ_ERROR_INVALID_ARG, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "dense short bias row stride")) return 1;

            /* bias == y aliasing rules */
            ftq_epilogue_init(&bad); bad.bias_kind = FTQ_BIAS_BCAST;
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, nullptr, 1u, hx.data(), C * 4u, hy.data(), nullptr, &bad, hy.data(), R_small * 4u, nullptr) == FTQ_ERROR_INVALID_ARG, "cpu bcast bias==y");
            CCHECK(run_epi(ctx, cw_small, nullptr, 1u, dx, 0, dy, nullptr, &bad, dy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "gpu bcast bias==y");
            ftq_epilogue_init(&bad); bad.bias_kind = FTQ_BIAS_FULL; bad.bias_row_stride_bytes = (R_small + 4u) * 4u;
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, nullptr, 1u, hx.data(), C * 4u, hy.data(), nullptr, &bad, hy.data(), R_small * 4u, nullptr) == FTQ_ERROR_INVALID_ARG, "cpu bias==y stride mismatch");
            CCHECK(run_epi(ctx, cw_small, nullptr, 1u, dx, 0, dy, nullptr, &bad, dy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "gpu bias==y stride mismatch");

            ftq_weight_destroy(cw_bad_shape);
            cudaFree(db); cudaFree(dy); cudaFree(dx);
        }

        auto run_epilogue_parity = [&](const ftq::OwnedTensor &w_ot, const ftq::OwnedTensor *wg_ot,
                                       ftq_weight *cw, ftq_weight *cwg,
                                       uint32_t M, uint32_t out_rows, const ftq_epilogue &ep,
                                       uint32_t gemm_flags, bool inplace_bias, bool alias_xy,
                                       double tol, const char *tag) -> int {
            const ftq_tensor tw = w_ot.view();
            const ftq_tensor twg = wg_ot ? wg_ot->view() : ftq_tensor{};
            const uint32_t in_cols = tw.fmt.cols;
            const size_t x_stride = size_t(in_cols) * sizeof(float);
            const size_t y_stride = size_t(out_rows) * sizeof(float);
            const size_t buf_elems = std::max(size_t(M) * in_cols, size_t(M) * out_rows);

            std::vector<float> hx(buf_elems), hy_cpu(buf_elems), hy_gpu(buf_elems, -999.0f);
            std::vector<float> h_bias(size_t(M) * out_rows), h_gbias(size_t(M) * out_rows);
            for (size_t i = 0; i < buf_elems; ++i) hx[i] = 0.35f * std::sin(float(i * 7u + 5u));
            for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = 0.2f * std::cos(float(i * 11u + 3u));
            for (size_t i = 0; i < h_gbias.size(); ++i) h_gbias[i] = -0.15f * std::sin(float(i * 13u + 1u));

            if (inplace_bias) {
                std::copy(h_bias.begin(), h_bias.end(), hy_cpu.begin());
            } else if (alias_xy) {
                std::copy(hx.begin(), hx.end(), hy_cpu.begin());
            }

            const void *cpu_b = (ep.bias_kind == FTQ_BIAS_NONE) ? nullptr
                              : (inplace_bias ? static_cast<const void *>(hy_cpu.data())
                                              : static_cast<const void *>(h_bias.data()));
            const void *cpu_gb = (ep.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr
                               : static_cast<const void *>(h_gbias.data());
            const float *cpu_x = alias_xy ? hy_cpu.data() : hx.data();
            CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tw, wg_ot ? &twg : nullptr, M, cpu_x, ptrdiff_t(x_stride),
                                                        cpu_b, cpu_gb, &ep, hy_cpu.data(), ptrdiff_t(y_stride), nullptr) == FTQ_OK, tag);

            float *dx = nullptr, *dy = nullptr, *db = nullptr, *dgb = nullptr;
            CCHECK(cudaMalloc(&dx, buf_elems * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&dy, buf_elems * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&db, h_bias.size() * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&dgb, h_gbias.size() * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMemcpyAsync(dx, hx.data(), buf_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            if (inplace_bias) {
                CCHECK(cudaMemcpyAsync(dy, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            } else if (alias_xy) {
                CCHECK(cudaMemcpyAsync(dy, hx.data(), buf_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            } else {
                CCHECK(cudaMemsetAsync(dy, 0, buf_elems * sizeof(float), stream) == cudaSuccess, tag);
            }
            CCHECK(cudaMemcpyAsync(db, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            CCHECK(cudaMemcpyAsync(dgb, h_gbias.data(), h_gbias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);

            const void *gpu_b = (ep.bias_kind == FTQ_BIAS_NONE) ? nullptr
                              : (inplace_bias ? static_cast<const void *>(dy)
                                              : static_cast<const void *>(db));
            const void *gpu_gb = (ep.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr
                               : static_cast<const void *>(dgb);
            const float *gpu_x = alias_xy ? dy : dx;
            CCHECK(run_epi(ctx, cw, cwg, M, gpu_x, 0, gpu_b, gpu_gb, &ep, dy, 0, gemm_flags, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(hy_gpu.data(), dy, size_t(M) * out_rows * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);

            for (uint32_t m = 0; m < M; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0; r < out_rows; ++r) {
                    float gv = hy_gpu[size_t(m) * out_rows + r];
                    float rv = hy_cpu[size_t(m) * out_rows + r];
                    CCHECK(std::isfinite(gv) && std::isfinite(rv), tag);
                    double d = double(gv) - double(rv);
                    err2 += d * d;
                    norm2 += double(rv) * double(rv);
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
            }

            cudaFree(dgb); cudaFree(db); cudaFree(dy); cudaFree(dx);
            return 0;
        };

        /* Bias-only tests: BCAST, FULL, inplace bias==y, x==y alias, M=1 (SplitK + large) & M=16, ROT_BOTH */
        {
            ftq_epilogue ep{};
            ftq_epilogue_init(&ep);
            ep.bias_kind = FTQ_BIAS_BCAST;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 small bcast") != 0) return 1;
            if (run_epilogue_parity(w_large, nullptr, cw_large, nullptr, 1u, R_large, ep, 0u, false, false, 1e-4, "ex M=1 large bcast") != 0) return 1;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 16u, R_small, ep, 0u, false, false, 1e-4, "ex M=16 small bcast f32") != 0) return 1;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 16u, R_small, ep, FTQ_PREC_ALLOW_FP16, false, true, 3e-3, "ex M=16 x==y bcast fp16") != 0) return 1;

            ep.bias_kind = FTQ_BIAS_FULL;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 small full") != 0) return 1;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, 0u, true, false, 1e-4, "ex M=1 small bias==y splitk") != 0) return 1;
            if (run_epilogue_parity(w_large, nullptr, cw_large, nullptr, 1u, R_large, ep, 0u, true, false, 1e-4, "ex M=1 large bias==y") != 0) return 1;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 16u, R_small, ep, FTQ_PREC_ALLOW_W8A8, true, false, 2.5e-2, "ex M=16 bias==y w8a8") != 0) return 1;
            if (run_epilogue_parity(w_rot, nullptr, cw_rot, nullptr, 16u, R_rot, ep, FTQ_PREC_ALLOW_FP16, true, false, 3e-3, "ex M=16 rot bias==y") != 0) return 1;
        }

        /* GLU tests: all 5 GLU ops, packed normal/swapped, dual same/mixed rate, odd out_rows, M=1 & M=16, ROT_BOTH, x==y */
        for (uint32_t glu : {FTQ_GLU_SWIGLU, FTQ_GLU_GEGLU, FTQ_GLU_GEGLU_ERF, FTQ_GLU_SWIGLU_OAI, FTQ_GLU_SWIGLU_CLAMP}) {
            ftq_epilogue ep{};
            ftq_epilogue_init(&ep);
            ep.glu_op = glu;
            ep.flags = FTQ_EPI_PACKED_GATE_UP;
            ep.bias_kind = FTQ_BIAS_BCAST;
            ep.gate_bias_kind = FTQ_BIAS_FULL;
            if (glu == FTQ_GLU_SWIGLU_OAI) { ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT; ep.glu_alpha = 1.5f; ep.glu_limit = 5.0f; }
            if (glu == FTQ_GLU_SWIGLU_CLAMP) { ep.flags |= FTQ_EPI_CUSTOM_LIMIT; ep.glu_limit = 4.0f; }
            if (run_epilogue_parity(w_small_p, nullptr, cw_small_p, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 packed glu") != 0) return 1;
            if (run_epilogue_parity(w_large_p, nullptr, cw_large_p, nullptr, 1u, R_large, ep, 0u, false, false, 1e-4, "ex M=1 large packed glu") != 0) return 1;
            if (run_epilogue_parity(w_small_p, nullptr, cw_small_p, nullptr, 16u, R_small, ep, FTQ_PREC_ALLOW_FP16, false, false, 5e-3, "ex M=16 packed glu fp16") != 0) return 1;
        }
        {
            ftq_epilogue ep{};
            ftq_epilogue_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED;
            ep.bias_kind = FTQ_BIAS_FULL;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;
            if (run_epilogue_parity(w_small_p, nullptr, cw_small_p, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 packed swapped") != 0) return 1;
            if (run_epilogue_parity(w_odd_p, nullptr, cw_odd_p, nullptr, 1u, R_odd, ep, 0u, false, true, 1e-4, "ex M=1 odd out_rows x==y") != 0) return 1;
            if (run_epilogue_parity(w_rot_p, nullptr, cw_rot_p, nullptr, 16u, R_rot, ep, FTQ_PREC_ALLOW_FP16, false, false, 5e-3, "ex M=16 rot packed swapped") != 0) return 1;

            /* Dual w_gate + w (mixed rates!) */
            ep.flags = FTQ_EPI_DEFAULT;
            if (run_epilogue_parity(w_small, &w_small_g, cw_small, cw_small_g, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 dual mixed rate") != 0) return 1;
            if (run_epilogue_parity(w_small, &w_small_g, cw_small, cw_small_g, 16u, R_small, ep, FTQ_PREC_ALLOW_W8A8, false, true, 3e-2, "ex M=16 dual mixed w8a8 x==y") != 0) return 1;
        }

        /* Fast batch=1 GEMV (dp4a INT8 under ALLOW_W8A8, half2 under ALLOW_FP16): plain, bias, in-place residual,
         * packed normal/swapped GLU and same-rate dual GLU across (nc, fb) = (32, 2), (32, 0), (44, 0). */
        {
            auto w_small_g2 = make_rand_w(R_small, C, 32u, 0u, 19);    /* Same rate as w_small: dual fast path */
            auto w_r16 = make_rand_w(R_large, C, 16u, 0u, 20);         /* (nc 32, fb 0) */
            auto w_r22_p = make_rand_w(2u * R_small, C, 22u, 0u, 21);  /* (nc 44, fb 0) packed */
            ftq_weight *cw_small_g2 = nullptr, *cw_r16 = nullptr, *cw_r22_p = nullptr;
            if (create_ct(w_small_g2, &cw_small_g2) || create_ct(w_r16, &cw_r16) || create_ct(w_r22_p, &cw_r22_p)) return 1;

            for (int wi = 0; wi < 2; ++wi) {
                const ftq::OwnedTensor &ot = wi ? w_r16 : w_small;
                ftq_weight *ct = wi ? cw_r16 : cw_small;
                const ftq_tensor tv = ot.view();
                const uint32_t R = tv.fmt.rows;
                std::vector<float> hx(C), y_cpu(R), y_def(R), y_w8(R), y_h2(R);
                for (uint32_t c = 0; c < C; ++c) hx[c] = 0.35f * std::sin(float(c * 7u + 5u));
                CCHECK(ftq_test::cpu_gemv_f32(&tv, hx.data(), y_cpu.data(), nullptr) == FTQ_OK, "fast b1 cpu ref");
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, C * sizeof(float)) == cudaSuccess, "fast b1 malloc dx");
                CCHECK(cudaMalloc(&dy, R * sizeof(float)) == cudaSuccess, "fast b1 malloc dy");
                CCHECK(cudaMemcpyAsync(dx, hx.data(), C * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "fast b1 h2d");
                const uint32_t fl[3] = {FTQ_PREC_F32, FTQ_PREC_ALLOW_W8A8, FTQ_PREC_ALLOW_FP16};
                float *outs[3] = {y_def.data(), y_w8.data(), y_h2.data()};
                for (int k = 0; k < 3; ++k) {
                    CCHECK(cuda_linear_device(ctx, stream, ct, 1u, dx, FTQ_DTYPE_F32, 0, dy, FTQ_DTYPE_F32, 0, fl[k]) == FTQ_OK, "fast b1 gemm");
                    CCHECK(cudaMemcpyAsync(outs[k], dy, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fast b1 d2h");
                }
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fast b1 sync");
                double dw2 = 0.0, dn2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    const double dw = double(y_w8[r]) - double(y_def[r]);
                    dw2 += dw * dw;
                    dn2 += double(y_def[r]) * double(y_def[r]);
                }
                CCHECK(std::sqrt(dw2 / (dn2 + 1e-12)) < 1e-6, "fast b1 W8-only matches DEFAULT F32");
                const double tols[3] = {1e-5, 1e-5, 3e-3};
                for (int k = 0; k < 3; ++k) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        CCHECK(std::isfinite(outs[k][r]), "fast b1 finite");
                        const double d = double(outs[k][r]) - double(y_cpu[r]);
                        err2 += d * d;
                        norm2 += double(y_cpu[r]) * double(y_cpu[r]);
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tols[k], "fast b1 rel err");
                }
                cudaFree(dy); cudaFree(dx);
            }

            ftq_epilogue ep{};
            ftq_epilogue_init(&ep);
            const uint32_t W8 = FTQ_PREC_ALLOW_W8A8, H2 = FTQ_PREC_ALLOW_FP16;
            ep.bias_kind = FTQ_BIAS_BCAST;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, W8, false, false, 1e-4, "fast M=1 bcast f32-fallback") != 0) return 1;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, H2, false, false, 3e-3, "fast M=1 bcast fp16") != 0) return 1;
            if (run_epilogue_parity(w_r16, nullptr, cw_r16, nullptr, 1u, R_large, ep, W8, false, false, 1e-4, "fast M=1 r16 bcast f32-fallback") != 0) return 1;
            if (run_epilogue_parity(w_r16, nullptr, cw_r16, nullptr, 1u, R_large, ep, H2, false, false, 3e-3, "fast M=1 r16 bcast fp16") != 0) return 1;
            ep.bias_kind = FTQ_BIAS_FULL;
            if (run_epilogue_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, W8, true, false, 1e-4, "fast M=1 bias==y f32-fallback") != 0) return 1;
            if (run_epilogue_parity(w_large, nullptr, cw_large, nullptr, 1u, R_large, ep, H2, true, false, 3e-3, "fast M=1 large bias==y fp16") != 0) return 1;
            if (run_epilogue_parity(w_large, nullptr, cw_large, nullptr, 1u, R_large, ep, W8 | H2, false, false, 3e-3, "fast M=1 large full w8a8|fp16") != 0) return 1;

            for (uint32_t glu : {FTQ_GLU_SWIGLU, FTQ_GLU_GEGLU, FTQ_GLU_SWIGLU_OAI}) {
                ftq_epilogue_init(&ep);
                ep.glu_op = glu;
                ep.flags = FTQ_EPI_PACKED_GATE_UP;
                if (glu == FTQ_GLU_SWIGLU_OAI) { ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT; ep.glu_alpha = 1.5f; ep.glu_limit = 5.0f; }
                ep.bias_kind = FTQ_BIAS_BCAST;
                ep.gate_bias_kind = FTQ_BIAS_FULL;
                if (run_epilogue_parity(w_small_p, nullptr, cw_small_p, nullptr, 1u, R_small, ep, W8, false, false, 1e-4, "fast M=1 packed glu f32-fallback") != 0) return 1;
                if (run_epilogue_parity(w_large_p, nullptr, cw_large_p, nullptr, 1u, R_large, ep, H2, false, false, 3e-3, "fast M=1 large packed glu fp16") != 0) return 1;
                if (run_epilogue_parity(w_r22_p, nullptr, cw_r22_p, nullptr, 1u, R_small, ep, H2, false, false, 3e-3, "fast M=1 r22 packed glu fp16") != 0) return 1;
                if (run_epilogue_parity(w_r22_p, nullptr, cw_r22_p, nullptr, 1u, R_small, ep, W8, false, false, 1e-4, "fast M=1 r22 packed glu f32-fallback") != 0) return 1;
                ep.flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED;
                if (glu == FTQ_GLU_SWIGLU_OAI) ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                ep.bias_kind = FTQ_BIAS_FULL;
                ep.gate_bias_kind = FTQ_BIAS_BCAST;
                if (run_epilogue_parity(w_small_p, nullptr, cw_small_p, nullptr, 1u, R_small, ep, H2, false, false, 3e-3, "fast M=1 packed swapped fp16") != 0) return 1;
                if (run_epilogue_parity(w_large_p, nullptr, cw_large_p, nullptr, 1u, R_large, ep, W8, false, false, 1e-4, "fast M=1 large packed swapped f32-fallback") != 0) return 1;
                ep.flags = (glu == FTQ_GLU_SWIGLU_OAI) ? (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT) : FTQ_EPI_DEFAULT;
                if (run_epilogue_parity(w_small, &w_small_g2, cw_small, cw_small_g2, 1u, R_small, ep, W8, false, false, 1e-4, "fast M=1 dual f32-fallback") != 0) return 1;
                if (run_epilogue_parity(w_small, &w_small_g2, cw_small, cw_small_g2, 1u, R_small, ep, H2, false, false, 3e-3, "fast M=1 dual fp16") != 0) return 1;
                /* Mixed-rate dual declines the fast kernel and falls back to the existing batch=1 GLU path */
                if (run_epilogue_parity(w_small, &w_small_g, cw_small, cw_small_g, 1u, R_small, ep, W8 | H2, false, false, 3e-3, "fast M=1 dual mixed fallback") != 0) return 1;
            }

            /* 8-stream concurrent Split-K stress test (verifies per-launch scratch isolation across streams) */
            {
                constexpr int NS = 8;
                const uint32_t SK_C = 2048u, SK_R = 256u;
                auto w_sk = make_rand_w(SK_R, SK_C, 16u, 0u, 31);
                auto w_skp = make_rand_w(2u * SK_R, SK_C, 16u, 0u, 32);
                const ftq_tensor tv_sk = w_sk.view(), tv_skp = w_skp.view();
                ftq_weight *cw_sk = nullptr, *cw_skp = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv_sk, &cw_sk) == FTQ_OK, "sk create");
                CCHECK(bind_host_tensor(ctx, &tv_skp, &cw_skp) == FTQ_OK, "skp create");
                cudaStream_t sts[NS]{};
                float *d_x[NS]{}, *d_y0[NS]{}, *d_y1[NS]{}, *d_y2[NS]{}, *d_b[NS]{}, *d_gb[NS]{};
                std::vector<float> hx_s[NS], hb_s[NS], hgb_s[NS], ref0_s[NS], ref1_s[NS], ref2_s[NS];
                ftq_epilogue ep_b{}, ep_g{};
                ftq_epilogue_init(&ep_b);
                ep_b.bias_kind = FTQ_BIAS_FULL;
                ftq_epilogue_init(&ep_g);
                ep_g.glu_op = FTQ_GLU_SWIGLU;
                ep_g.flags = FTQ_EPI_PACKED_GATE_UP;
                ep_g.bias_kind = FTQ_BIAS_FULL;
                ep_g.gate_bias_kind = FTQ_BIAS_BCAST;
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cudaStreamCreate(&sts[s]) == cudaSuccess, "sk stream create");
                    hx_s[s].resize(SK_C);
                    hb_s[s].resize(SK_R);
                    hgb_s[s].resize(SK_R);
                    ref0_s[s].resize(SK_R);
                    ref1_s[s].resize(SK_R);
                    ref2_s[s].resize(SK_R);
                    for (uint32_t i = 0; i < SK_C; ++i) hx_s[s][i] = 0.25f * std::sin(float(i * 3u + s + 1));
                    for (uint32_t i = 0; i < SK_R; ++i) {
                        hb_s[s][i] = 0.2f * std::cos(float(i * 5u + s + 2));
                        hgb_s[s][i] = -0.15f * std::sin(float(i * 7u + s + 3));
                        ref1_s[s][i] = hb_s[s][i];
                    }
                    CCHECK(ftq_test::cpu_gemv_f32(&tv_sk, hx_s[s].data(), ref0_s[s].data(), nullptr) == FTQ_OK, "sk ref0");
                    CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_sk, nullptr, 1u, hx_s[s].data(), SK_C * sizeof(float),
                                                                ref1_s[s].data(), nullptr, &ep_b, ref1_s[s].data(), SK_R * sizeof(float), nullptr) == FTQ_OK, "sk ref1");
                    CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_skp, nullptr, 1u, hx_s[s].data(), SK_C * sizeof(float),
                                                                hb_s[s].data(), hgb_s[s].data(), &ep_g, ref2_s[s].data(), SK_R * sizeof(float), nullptr) == FTQ_OK, "sk ref2");
                    CCHECK(cudaMalloc(&d_x[s], SK_C * sizeof(float)) == cudaSuccess, "sk malloc x");
                    CCHECK(cudaMalloc(&d_y0[s], SK_R * sizeof(float)) == cudaSuccess, "sk malloc y0");
                    CCHECK(cudaMalloc(&d_y1[s], SK_R * sizeof(float)) == cudaSuccess, "sk malloc y1");
                    CCHECK(cudaMalloc(&d_y2[s], SK_R * sizeof(float)) == cudaSuccess, "sk malloc y2");
                    CCHECK(cudaMalloc(&d_b[s], SK_R * sizeof(float)) == cudaSuccess, "sk malloc b");
                    CCHECK(cudaMalloc(&d_gb[s], SK_R * sizeof(float)) == cudaSuccess, "sk malloc gb");
                    CCHECK(cudaMemcpyAsync(d_x[s], hx_s[s].data(), SK_C * sizeof(float), cudaMemcpyHostToDevice, sts[s]) == cudaSuccess, "sk h2d x");
                    CCHECK(cudaMemcpyAsync(d_y1[s], hb_s[s].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[s]) == cudaSuccess, "sk h2d y1");
                    CCHECK(cudaMemcpyAsync(d_b[s], hb_s[s].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[s]) == cudaSuccess, "sk h2d b");
                    CCHECK(cudaMemcpyAsync(d_gb[s], hgb_s[s].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[s]) == cudaSuccess, "sk h2d gb");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cuda_linear_device(ctx, sts[s], cw_sk, 1u, d_x[s], FTQ_DTYPE_F32, 0, d_y0[s], FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "sk launch 0");
                    CCHECK(run_epi(ctx, cw_sk, nullptr, 1u, d_x[s], 0, d_y1[s], nullptr, &ep_b, d_y1[s], 0, H2, sts[s]) == FTQ_OK, "sk launch 1");
                    CCHECK(run_epi(ctx, cw_skp, nullptr, 1u, d_x[s], 0, d_b[s], d_gb[s], &ep_g, d_y2[s], 0, H2, sts[s]) == FTQ_OK, "sk launch 2");
                }
                std::vector<float> out(SK_R);
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cudaStreamSynchronize(sts[s]) == cudaSuccess, "sk sync");
                    const float *ds[3] = {d_y0[s], d_y1[s], d_y2[s]};
                    const std::vector<float> *refs[3] = {&ref0_s[s], &ref1_s[s], &ref2_s[s]};
                    for (int k = 0; k < 3; ++k) {
                        CCHECK(cudaMemcpy(out.data(), ds[k], SK_R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "sk d2h");
                        double e2 = 0.0, n2 = 0.0;
                        for (uint32_t i = 0; i < SK_R; ++i) {
                            const double diff = double(out[i]) - double((*refs[k])[i]);
                            e2 += diff * diff;
                            n2 += double((*refs[k])[i]) * double((*refs[k])[i]);
                        }
                        CCHECK(std::sqrt(e2 / (n2 + 1e-12)) < 3e-3, "sk multi-stream splitk err");
                    }
                }
                /* Also capture 8 overlapping independent CUDA graphs and replay all 8 concurrently with FTQ_CMD_DEBUG_ASSERT_GRAPH */
                cudaGraph_t graphs[NS]{};
                cudaGraphExec_t execs[NS]{};
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cudaMemsetAsync(d_y0[s], 0, SK_R * sizeof(float), sts[s]) == cudaSuccess, "sk graph zero y0");
                    CCHECK(cudaMemcpyAsync(d_y1[s], hb_s[s].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[s]) == cudaSuccess, "sk graph reset y1");
                    CCHECK(cudaMemsetAsync(d_y2[s], 0, SK_R * sizeof(float), sts[s]) == cudaSuccess, "sk graph zero y2");
                    CCHECK(cudaStreamSynchronize(sts[s]) == cudaSuccess, "sk graph pre-sync");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cudaStreamBeginCapture(sts[s], cudaStreamCaptureModeThreadLocal) == cudaSuccess, "sk graph begin");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cuda_linear_device(ctx, sts[s], cw_sk, 1u, d_x[s], FTQ_DTYPE_F32, 0, d_y0[s], FTQ_DTYPE_F32, 0,
                                              H2, nullptr, FTQ_CMD_DEBUG_ASSERT_GRAPH) == FTQ_OK, "sk gcap 0");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(run_epi(ctx, cw_sk, nullptr, 1u, d_x[s], 0, d_y1[s], nullptr, &ep_b, d_y1[s], 0,
                                   H2, sts[s], FTQ_CMD_DEBUG_ASSERT_GRAPH) == FTQ_OK, "sk gcap 1");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(run_epi(ctx, cw_skp, nullptr, 1u, d_x[s], 0, d_b[s], d_gb[s], &ep_g, d_y2[s], 0,
                                   H2, sts[s], FTQ_CMD_DEBUG_ASSERT_GRAPH) == FTQ_OK, "sk gcap 2");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cudaStreamEndCapture(sts[s], &graphs[s]) == cudaSuccess, "sk graph end");
                }
                for (int s = 0; s < NS; ++s) {
                    CCHECK(cudaGraphInstantiate(&execs[s], graphs[s], nullptr, nullptr, 0) == cudaSuccess, "sk graph inst");
                }
                for (int rep = 0; rep < 3; ++rep) {
                    for (int s = 0; s < NS; ++s) {
                        CCHECK(cudaMemcpyAsync(d_y1[s], hb_s[s].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[s]) == cudaSuccess, "sk greplay reset y1");
                    }
                    for (int s = 0; s < NS; ++s) {
                        CCHECK(cudaGraphLaunch(execs[s], sts[s]) == cudaSuccess, "sk greplay launch");
                    }
                    for (int s = 0; s < NS; ++s) {
                        CCHECK(cudaStreamSynchronize(sts[s]) == cudaSuccess, "sk greplay sync");
                        const float *ds[3] = {d_y0[s], d_y1[s], d_y2[s]};
                        const std::vector<float> *refs[3] = {&ref0_s[s], &ref1_s[s], &ref2_s[s]};
                        for (int k = 0; k < 3; ++k) {
                            CCHECK(cudaMemcpy(out.data(), ds[k], SK_R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "sk greplay d2h");
                            double e2 = 0.0, n2 = 0.0;
                            for (uint32_t i = 0; i < SK_R; ++i) {
                                const double diff = double(out[i]) - double((*refs[k])[i]);
                                e2 += diff * diff;
                                n2 += double((*refs[k])[i]) * double((*refs[k])[i]);
                            }
                            CCHECK(std::sqrt(e2 / (n2 + 1e-12)) < 3e-3, "sk multi-stream graph replay err");
                        }
                    }
                }
                for (int s = 0; s < NS; ++s) {
                    cudaGraphExecDestroy(execs[s]);
                    cudaGraphDestroy(graphs[s]);
                }

                /* Regression A: two host threads passing cudaStreamPerThread sharing one ftq_cuda_ctx */
                {
                    std::thread th[2];
                    int th_rc[2]{1, 1};
                    for (int t = 0; t < 2; ++t) {
                        th[t] = std::thread([&, t]() {
                            auto run_pt = [&]() -> int {
                                CCHECK(cudaSetDevice(0) == cudaSuccess, "perthread setDevice");
                                CCHECK(cudaMemsetAsync(d_y0[t], 0, SK_R * sizeof(float), cudaStreamPerThread) == cudaSuccess, "pt zero y0");
                                CCHECK(cudaMemcpyAsync(d_y1[t], hb_s[t].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread) == cudaSuccess, "pt h2d y1");
                                CCHECK(cudaMemsetAsync(d_y2[t], 0, SK_R * sizeof(float), cudaStreamPerThread) == cudaSuccess, "pt zero y2");
                                CCHECK(cuda_linear_device(ctx, cudaStreamPerThread, cw_sk, 1u, d_x[t], FTQ_DTYPE_F32, 0,
                                                          d_y0[t], FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "pt gemm 0");
                                CCHECK(run_epi(ctx, cw_sk, nullptr, 1u, d_x[t], 0, d_y1[t], nullptr, &ep_b, d_y1[t], 0, H2, cudaStreamPerThread) == FTQ_OK, "pt gemm 1");
                                CCHECK(run_epi(ctx, cw_skp, nullptr, 1u, d_x[t], 0, d_b[t], d_gb[t], &ep_g, d_y2[t], 0, H2, cudaStreamPerThread) == FTQ_OK, "pt gemm 2");
                                CCHECK(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "pt sync");
                                return 0;
                            };
                            th_rc[t] = run_pt();
                        });
                    }
                    th[0].join();
                    th[1].join();
                    CCHECK(th_rc[0] == 0 && th_rc[1] == 0, "cudaStreamPerThread worker failed");
                    for (int t = 0; t < 2; ++t) {
                        const float *ds[3] = {d_y0[t], d_y1[t], d_y2[t]};
                        const std::vector<float> *refs[3] = {&ref0_s[t], &ref1_s[t], &ref2_s[t]};
                        for (int k = 0; k < 3; ++k) {
                            CCHECK(cudaMemcpy(out.data(), ds[k], SK_R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "pt d2h");
                            double e2 = 0.0, n2 = 0.0;
                            for (uint32_t i = 0; i < SK_R; ++i) {
                                const double diff = double(out[i]) - double((*refs[k])[i]);
                                e2 += diff * diff;
                                n2 += double((*refs[k])[i]) * double((*refs[k])[i]);
                            }
                            CCHECK(std::sqrt(e2 / (n2 + 1e-12)) < 3e-3, "cudaStreamPerThread err");
                        }
                    }
                }

                /* Regression B: two cudaGraphExec_t instantiated from ONE captured cudaGraph_t, rebound via cudaGraphExecUpdate to distinct I/O, and launched concurrently */
                {
                    float *d_y1_in_a = nullptr, *d_y1_in_b = nullptr;
                    float *d_y1_out_a = nullptr, *d_y1_out_b = nullptr;
                    CCHECK(cudaMalloc(&d_y1_in_a, SK_R * sizeof(float)) == cudaSuccess, "dup malloc y1_in_a");
                    CCHECK(cudaMalloc(&d_y1_in_b, SK_R * sizeof(float)) == cudaSuccess, "dup malloc y1_in_b");
                    CCHECK(cudaMalloc(&d_y1_out_a, SK_R * sizeof(float)) == cudaSuccess, "dup malloc y1_out_a");
                    CCHECK(cudaMalloc(&d_y1_out_b, SK_R * sizeof(float)) == cudaSuccess, "dup malloc y1_out_b");
                    cudaGraph_t g_a = nullptr, g_b = nullptr;
                    cudaGraphExec_t ex_a = nullptr, ex_b = nullptr;
                    auto capture_one = [&](cudaStream_t st_cap, int idx, float *d_y1_in, float *d_y1_out, cudaGraph_t *out_g) -> int {
                        CCHECK(cudaStreamSynchronize(st_cap) == cudaSuccess, "dup presync");
                        CCHECK(cudaStreamBeginCapture(st_cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "dup begin");
                        CCHECK(cuda_linear_device(ctx, st_cap, cw_sk, 1u, d_x[idx], FTQ_DTYPE_F32, 0, d_y0[idx], FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "dup cap 0");
                        CCHECK(run_epi(ctx, cw_sk, nullptr, 1u, d_x[idx], 0, d_y1_in, nullptr, &ep_b, d_y1_in, 0, H2, st_cap) == FTQ_OK, "dup cap 1 inplace");
                        CCHECK(run_epi(ctx, cw_sk, nullptr, 1u, d_x[idx], 0, d_b[idx], nullptr, &ep_b, d_y1_out, 0, H2, st_cap) == FTQ_OK, "dup cap 1 oop");
                        CCHECK(run_epi(ctx, cw_skp, nullptr, 1u, d_x[idx], 0, d_b[idx], d_gb[idx], &ep_g, d_y2[idx], 0, H2, st_cap) == FTQ_OK, "dup cap 2");
                        CCHECK(cudaStreamEndCapture(st_cap, out_g) == cudaSuccess, "dup end");
                        return 0;
                    };
                    CCHECK(capture_one(sts[0], 0, d_y1_in_a, d_y1_out_a, &g_a) == 0, "dup cap a");
                    CCHECK(capture_one(sts[1], 1, d_y1_in_b, d_y1_out_b, &g_b) == 0, "dup cap b");
                    CCHECK(cudaGraphInstantiate(&ex_a, g_a, nullptr, nullptr, 0) == cudaSuccess, "dup inst a");
                    CCHECK(cudaGraphInstantiate(&ex_b, g_a, nullptr, nullptr, 0) == cudaSuccess, "dup inst b");
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
                    cudaGraphExecUpdateResultInfo up_info{};
                    CCHECK(cudaGraphExecUpdate(ex_b, g_b, &up_info) == cudaSuccess &&
                           up_info.result == cudaGraphExecUpdateSuccess, "dup exec update b");
#else
                    cudaGraphNode_t err_node = nullptr;
                    cudaGraphExecUpdateResult up_res = cudaGraphExecUpdateSuccess;
                    CCHECK(cudaGraphExecUpdate(ex_b, g_b, &err_node, &up_res) == cudaSuccess &&
                           up_res == cudaGraphExecUpdateSuccess, "dup exec update b");
#endif
                    for (int rep = 0; rep < 3; ++rep) {
                        CCHECK(cudaMemcpyAsync(d_y1_in_a, hb_s[0].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[0]) == cudaSuccess, "dup reset a");
                        CCHECK(cudaMemcpyAsync(d_y1_in_b, hb_s[1].data(), SK_R * sizeof(float), cudaMemcpyHostToDevice, sts[1]) == cudaSuccess, "dup reset b");
                        CCHECK(cudaGraphLaunch(ex_a, sts[0]) == cudaSuccess, "dup launch a");
                        CCHECK(cudaGraphLaunch(ex_b, sts[1]) == cudaSuccess, "dup launch b");
                        CCHECK(cudaStreamSynchronize(sts[0]) == cudaSuccess, "dup sync a");
                        CCHECK(cudaStreamSynchronize(sts[1]) == cudaSuccess, "dup sync b");
                        const float *ds_pair[2][4] = {
                            {d_y0[0], d_y1_in_a, d_y1_out_a, d_y2[0]},
                            {d_y0[1], d_y1_in_b, d_y1_out_b, d_y2[1]},
                        };
                        const std::vector<float> *refs_pair[2][4] = {
                            {&ref0_s[0], &ref1_s[0], &ref1_s[0], &ref2_s[0]},
                            {&ref0_s[1], &ref1_s[1], &ref1_s[1], &ref2_s[1]},
                        };
                        for (int idx = 0; idx < 2; ++idx) {
                            for (int k = 0; k < 4; ++k) {
                                CCHECK(cudaMemcpy(out.data(), ds_pair[idx][k], SK_R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "dup d2h");
                                double e2 = 0.0, n2 = 0.0;
                                for (uint32_t i = 0; i < SK_R; ++i) {
                                    const double diff = double(out[i]) - double((*refs_pair[idx][k])[i]);
                                    e2 += diff * diff;
                                    n2 += double((*refs_pair[idx][k])[i]) * double((*refs_pair[idx][k])[i]);
                                }
                                CCHECK(std::sqrt(e2 / (n2 + 1e-12)) < 3e-3, "dual graph exec clone err");
                            }
                        }
                    }
                    cudaGraphExecDestroy(ex_b);
                    cudaGraphExecDestroy(ex_a);
                    cudaGraphDestroy(g_b);
                    cudaGraphDestroy(g_a);
                    cudaFree(d_y1_out_b);
                    cudaFree(d_y1_out_a);
                    cudaFree(d_y1_in_b);
                    cudaFree(d_y1_in_a);
                }

                for (int s = 0; s < NS; ++s) {
                    cudaFree(d_gb[s]); cudaFree(d_b[s]); cudaFree(d_y2[s]); cudaFree(d_y1[s]); cudaFree(d_y0[s]); cudaFree(d_x[s]);
                    cudaStreamDestroy(sts[s]);
                }
                ftq_weight_destroy(cw_skp);
                ftq_weight_destroy(cw_sk);
            }

            /* Regression C & D: Global CUDA Graph capture vs concurrent cold stream, plus cancellation/overflow across capture and >16-stream pool exhaustion */
            {
                ftq_ctx *ctx_iso = nullptr;
                CCHECK(ftq_ctx_create_cuda(0, &ctx_iso) == FTQ_OK && ctx_iso != nullptr, "iso ctx create");

                const uint32_t R16 = 16u, C1024 = 1024u;
                std::vector<float> hw_ones(size_t(R16) * C1024, 1.0f);
                auto enc_base = ftq::encode_f32(hw_ones.data(), R16, C1024, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo);
                const ftq_tensor tv_b = enc_base.view();
                std::vector<uint8_t> can_payload(static_cast<const uint8_t *>(tv_b.payload),
                                                 static_cast<const uint8_t *>(tv_b.payload) + tv_b.payload_bytes);
                const size_t half_pb = can_payload.size() / 2u;
                std::memcpy(can_payload.data() + half_pb, can_payload.data(), half_pb);
                std::vector<float> can_scales(R16, 2.0f);
                ftq_format can_fmt = tv_b.fmt;
                can_fmt.scale_kind = FTQ_SCALE_FP32;
                ftq_section_spans sp_can{};
                sp_can.payload = can_payload.data();
                sp_can.payload_bytes = can_payload.size();
                sp_can.scales = can_scales.data();
                sp_can.scales_bytes = can_scales.size() * sizeof(float);
                ftq_tensor tv_can{};
                CCHECK(ftq_tensor_from_sections(&can_fmt, &sp_can, &tv_can) == FTQ_OK, "can sections");
                ftq_weight *cw_can = nullptr;
                CCHECK(bind_host_tensor(ctx_iso, &tv_can, &cw_can) == FTQ_OK, "can cuda create");

                std::vector<float> hx_ovf(C1024), hx_bias(C1024), hb_one(R16, 1.0f);
                for (uint32_t i = 0; i < 512u; ++i) {
                    hx_ovf[i] = 4.0e35f;
                    hx_ovf[512u + i] = -4.0e35f;
                    hx_bias[i] = 2.6e5f;
                    hx_bias[512u + i] = -2.6e5f;
                }
                float *d_xa = nullptr, *d_xo = nullptr, *d_xb = nullptr, *d_bone = nullptr, *d_ya = nullptr, *d_yo = nullptr, *d_yb = nullptr;
                CCHECK(cudaMalloc(&d_xa, C1024 * sizeof(float)) == cudaSuccess, "cd malloc xa");
                CCHECK(cudaMalloc(&d_xo, C1024 * sizeof(float)) == cudaSuccess, "cd malloc xo");
                CCHECK(cudaMalloc(&d_xb, C1024 * sizeof(float)) == cudaSuccess, "cd malloc xb");
                CCHECK(cudaMalloc(&d_bone, R16 * sizeof(float)) == cudaSuccess, "cd malloc bone");
                CCHECK(cudaMalloc(&d_ya, R16 * sizeof(float)) == cudaSuccess, "cd malloc ya");
                CCHECK(cudaMalloc(&d_yo, R16 * sizeof(float)) == cudaSuccess, "cd malloc yo");
                CCHECK(cudaMalloc(&d_yb, R16 * sizeof(float)) == cudaSuccess, "cd malloc yb");
                std::vector<float> hx_unit(C1024, 0.25f), ref_unit(R16, 0.0f);
                CCHECK(ftq_test::cpu_gemv_f32(&tv_can, hx_unit.data(), ref_unit.data(), nullptr) == FTQ_OK, "cd unit ref");
                CCHECK(cudaMemcpy(d_xa, hx_unit.data(), C1024 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cd h2d xa");
                CCHECK(cudaMemcpy(d_xo, hx_ovf.data(), C1024 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cd h2d xo");
                CCHECK(cudaMemcpy(d_xb, hx_bias.data(), C1024 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cd h2d xb");
                CCHECK(cudaMemcpy(d_bone, hb_one.data(), R16 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cd h2d bone");
                CCHECK(cudaDeviceSynchronize() == cudaSuccess, "cd h2d sync");

                cudaStream_t stA = nullptr, stB = nullptr;
                CCHECK(cudaStreamCreateWithFlags(&stA, cudaStreamNonBlocking) == cudaSuccess, "cd stA");
                CCHECK(cudaStreamCreateWithFlags(&stB, cudaStreamNonBlocking) == cudaSuccess, "cd stB");
                std::mutex mtx_g;
                std::condition_variable cv_g;
                int step_g = 0, worker_rc = 1;
                std::thread th_b([&]() {
                    struct NotifyOnExit {
                        std::mutex &m;
                        std::condition_variable &cv;
                        int &step;
                        ~NotifyOnExit() {
                            std::lock_guard<std::mutex> lk(m);
                            step = 2;
                            cv.notify_all();
                        }
                    };
                    auto run_b = [&]() -> int {
                        NotifyOnExit notify{mtx_g, cv_g, step_g};
                        {
                            std::unique_lock<std::mutex> lk(mtx_g);
                            cv_g.wait(lk, [&]() { return step_g != 0; });
                            if (step_g < 0) return 0;
                        }
                        CCHECK(cudaSetDevice(0) == cudaSuccess, "thB setDevice");
                        CCHECK(cuda_linear_device(ctx_iso, stB, cw_can, 1u, d_xa, FTQ_DTYPE_F32, 0,
                                                  d_ya, FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "thB cold gemv");
                        return 0;
                    };
                    worker_rc = run_b();
                });
                struct ThreadGuard {
                    std::thread &th;
                    std::mutex &m;
                    std::condition_variable &cv;
                    int &step;
                    ~ThreadGuard() {
                        if (th.joinable()) {
                            {
                                std::lock_guard<std::mutex> lk(m);
                                if (step == 0) step = -1;
                            }
                            cv.notify_all();
                            th.join();
                        }
                    }
                } th_guard{th_b, mtx_g, cv_g, step_g};
                CCHECK(cudaStreamBeginCapture(stA, cudaStreamCaptureModeGlobal) == cudaSuccess, "global cap begin");
                {
                    std::lock_guard<std::mutex> lk(mtx_g);
                    step_g = 1;
                }
                cv_g.notify_all();
                {
                    std::unique_lock<std::mutex> lk(mtx_g);
                    cv_g.wait(lk, [&]() { return step_g == 2; });
                }
                th_b.join();
                if (worker_rc != 0) {
                    cudaGraph_t g_abort = nullptr;
                    (void)cudaStreamEndCapture(stA, &g_abort);
                    if (g_abort) (void)cudaGraphDestroy(g_abort);
                    CCHECK(worker_rc == 0, "global cap concurrent cold stream failed");
                }
                CCHECK(cuda_linear_device(ctx_iso, stA, cw_can, 1u, d_xa, FTQ_DTYPE_F32, 0,
                                          d_yo, FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "global cap gemv");
                cudaGraph_t g_global = nullptr;
                cudaGraphExec_t ex_global = nullptr;
                CCHECK(cudaStreamEndCapture(stA, &g_global) == cudaSuccess && g_global != nullptr, "global cap end");
                CCHECK(cudaStreamSynchronize(stB) == cudaSuccess, "thB post-capture sync");
                CCHECK(cudaGraphInstantiate(&ex_global, g_global, nullptr, nullptr, 0) == cudaSuccess, "global cap inst");
                CCHECK(cudaGraphLaunch(ex_global, stA) == cudaSuccess, "global cap launch");
                CCHECK(cudaStreamSynchronize(stA) == cudaSuccess, "global cap sync");
                std::vector<float> h_chk(R16);
                for (const float *dp : {d_ya, d_yo}) {
                    CCHECK(cudaMemcpy(h_chk.data(), dp, R16 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "global d2h");
                    for (uint32_t i = 0; i < R16; ++i) {
                        CCHECK(std::fabs(h_chk[i] - ref_unit[i]) <= 1e-2f * (1.0f + std::fabs(ref_unit[i])), "global cap mismatch");
                    }
                }
                cudaGraphExecDestroy(ex_global);
                cudaGraphDestroy(g_global);

                const std::vector<float> h_sentinel(R16, 77.0f);
                ftq_epilogue ep_can{};
                ftq_epilogue_init(&ep_can);
                ep_can.bias_kind = FTQ_BIAS_BCAST;
                cudaGraph_t g_can = nullptr;
                cudaGraphExec_t ex_can = nullptr;
                CCHECK(cudaStreamBeginCapture(stA, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "can cap begin");
                CCHECK(cuda_linear_device(ctx_iso, stA, cw_can, 1u, d_xo, FTQ_DTYPE_F32, 0,
                                          d_yo, FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "can cap ovf");
                CCHECK(run_epi(ctx_iso, cw_can, nullptr, 1u, d_xb, 0, d_bone, nullptr, &ep_can, d_yb, 0, H2, stA) == FTQ_OK, "can cap bias");
                CCHECK(cudaStreamEndCapture(stA, &g_can) == cudaSuccess && g_can != nullptr, "can cap end");
                CCHECK(cudaGraphInstantiate(&ex_can, g_can, nullptr, nullptr, 0) == cudaSuccess, "can cap inst");
                CCHECK(cudaMemcpyAsync(d_yo, h_sentinel.data(), R16 * sizeof(float), cudaMemcpyHostToDevice, stA) == cudaSuccess, "can sentinel o");
                CCHECK(cudaMemcpyAsync(d_yb, h_sentinel.data(), R16 * sizeof(float), cudaMemcpyHostToDevice, stA) == cudaSuccess, "can sentinel b");
                CCHECK(cudaGraphLaunch(ex_can, stA) == cudaSuccess, "can cap launch");
                CCHECK(cudaStreamSynchronize(stA) == cudaSuccess, "can cap sync");
                CCHECK(cudaMemcpy(h_chk.data(), d_yo, R16 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "can cap d2h o");
                for (float v : h_chk) CCHECK(std::isfinite(v) && std::fabs(v) == 0.0f, "can cap ovf mismatch");
                CCHECK(cudaMemcpy(h_chk.data(), d_yb, R16 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "can cap d2h b");
                for (float v : h_chk) CCHECK(std::isfinite(v) && std::fabs(v - 1.0f) < 1e-4f, "can cap bias mismatch");
                cudaGraphExecDestroy(ex_can);
                cudaGraphDestroy(g_can);

                constexpr int N_OVERFLOW = 18;
                std::vector<cudaStream_t> st_pool(N_OVERFLOW, nullptr);
                for (int i = 0; i < N_OVERFLOW; ++i) {
                    CCHECK(cudaStreamCreateWithFlags(&st_pool[i], cudaStreamNonBlocking) == cudaSuccess, "pool overflow st");
                    CCHECK(cudaMemcpyAsync(d_yo, h_sentinel.data(), R16 * sizeof(float), cudaMemcpyHostToDevice, st_pool[i]) == cudaSuccess, "pool sentinel o");
                    CCHECK(cudaMemcpyAsync(d_yb, h_sentinel.data(), R16 * sizeof(float), cudaMemcpyHostToDevice, st_pool[i]) == cudaSuccess, "pool sentinel b");
                    CCHECK(cuda_linear_device(ctx_iso, st_pool[i], cw_can, 1u, d_xo, FTQ_DTYPE_F32, 0,
                                              d_yo, FTQ_DTYPE_F32, 0, H2) == FTQ_OK, "pool ovf launch");
                    CCHECK(run_epi(ctx_iso, cw_can, nullptr, 1u, d_xb, 0, d_bone, nullptr, &ep_can, d_yb, 0, H2, st_pool[i]) == FTQ_OK, "pool bias launch");
                    CCHECK(cudaStreamSynchronize(st_pool[i]) == cudaSuccess, "pool ovf sync");
                    CCHECK(cudaMemcpy(h_chk.data(), d_yo, R16 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "pool d2h o");
                    for (float v : h_chk) CCHECK(std::isfinite(v) && std::fabs(v) == 0.0f, "pool ovf mismatch");
                    CCHECK(cudaMemcpy(h_chk.data(), d_yb, R16 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "pool d2h b");
                    for (float v : h_chk) CCHECK(std::isfinite(v) && std::fabs(v - 1.0f) < 1e-4f, "pool bias mismatch");
                }
                for (cudaStream_t s : st_pool) cudaStreamDestroy(s);
                cudaStreamDestroy(stB);
                cudaStreamDestroy(stA);
                cudaFree(d_yb); cudaFree(d_yo); cudaFree(d_ya);
                cudaFree(d_bone); cudaFree(d_xb); cudaFree(d_xo); cudaFree(d_xa);
                ftq_weight_destroy(cw_can);
                ftq_ctx_destroy(ctx_iso);
            }

            ftq_weight_destroy(cw_r22_p);
            ftq_weight_destroy(cw_r16);
            ftq_weight_destroy(cw_small_g2);
        }

        ftq_weight_destroy(cw_rot_p);
        ftq_weight_destroy(cw_rot);
        ftq_weight_destroy(cw_odd_p);
        ftq_weight_destroy(cw_large_p);
        ftq_weight_destroy(cw_large);
        ftq_weight_destroy(cw_small_p);
        ftq_weight_destroy(cw_small_g);
        ftq_weight_destroy(cw_small);

        /* Regression E: sm_89 dense FP16 accumulation overflow guard (N=8192, K=256, B=64, max_abs_w=64, x=8) */
        {
            const uint32_t R_ovf = 8192u, C_ovf = 256u, B_ovf = 64u;
            ftq_format fmt{};
            ftq_format_init(&fmt, R_ovf, C_ovf, FTQ_BPW_2_000); /* nc=32, fb=0 */
            fmt.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt.lut_kind = FTQ_LUT_FP16_1024;
            fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            fmt.scale_kind = FTQ_SCALE_FP32;

            ftq_buffer_sizes sz{};
            ftq_encode_sizes(&fmt, nullptr, &sz);
            std::vector<uint8_t> payload(sz.payload_bytes, 0u);
            std::vector<uint8_t> custom_lut(sz.lut_bytes, 0u);
            const uint16_t h64 = f32_to_f16(64.0f);
            for (size_t off = 0; off + 2u <= custom_lut.size(); off += 2u) {
                std::memcpy(custom_lut.data() + off, &h64, 2u);
            }
            std::vector<float> scales(R_ovf);
            for (uint32_t r = 0u; r < R_ovf; ++r) scales[r] = 0.5f + 0.01f * float(r % 13u);

            ftq_tensor tv_ovf{};
            tv_ovf.fmt = fmt;
            tv_ovf.payload = payload.data();
            tv_ovf.payload_bytes = payload.size();
            tv_ovf.scales = scales.data();
            tv_ovf.scales_bytes = scales.size() * sizeof(float);
            tv_ovf.lut = custom_lut.data();

            ftq_weight *ct_ovf = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_ovf, &ct_ovf) == FTQ_OK, "fp16 accum ovf create");

            std::vector<float> hx(size_t(B_ovf) * C_ovf), hy(size_t(B_ovf) * R_ovf, 0.0f), ref_y(size_t(B_ovf) * R_ovf, 0.0f);
            for (uint32_t m = 0u; m < B_ovf; ++m) {
                const float xv = (m & 1u) ? 7.5f : 8.0f;
                for (uint32_t c = 0u; c < C_ovf; ++c) hx[size_t(m) * C_ovf + c] = xv;
            }
            CCHECK(ftq_test::cpu_gemm_f32(&tv_ovf, B_ovf, hx.data(), ptrdiff_t(C_ovf * sizeof(float)),
                                          ref_y.data(), ptrdiff_t(R_ovf * sizeof(float)), nullptr) == FTQ_OK, "fp16 accum ovf cpu ref");

            float *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "fp16 accum ovf dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "fp16 accum ovf dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "fp16 accum ovf h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct_ovf, B_ovf, dx, FTQ_DTYPE_F32, 0,
                                      dy, FTQ_DTYPE_F32, 0, FTQ_PREC_ALLOW_FP16) == FTQ_OK, "fp16 accum ovf gemm");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fp16 accum ovf d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fp16 accum ovf sync");

            for (uint32_t m = 0u; m < B_ovf; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0u; r < R_ovf; ++r) {
                    float gv = hy[size_t(m) * R_ovf + r];
                    CCHECK(std::isfinite(gv), "fp16 accum ovf output finite");
                    double rv = double(ref_y[size_t(m) * R_ovf + r]);
                    double d = double(gv) - rv;
                    err2 += d * d;
                    norm2 += rv * rv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "fp16 accum ovf matches CPU ref");
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_weight_destroy(ct_ovf);
        }

        /* Regression F: tiny normal W8A8 input (amax = ldexpf(1.0f, -123)) distinguishes amax vs amax/2 */
        {
            const uint32_t R_t = 32u, C_t = 128u, B_t = 4u;
            std::vector<float> W_t(size_t(R_t) * C_t);
            for (size_t i = 0; i < W_t.size(); ++i) W_t[i] = 0.75f + 0.25f * std::sin(float(i * 13u + 7u));
            auto enc_t = ftq::encode_f32(W_t.data(), R_t, C_t, FTQ_BPW_4_000, 0u, FTQ_QUALITY_FAST,
                                         &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            const ftq_tensor tv_t = enc_t.view();
            ftq_weight *ct_t = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_t, &ct_t) == FTQ_OK, "tiny w8a8 create");
            ftq_weight_info wi_t{};
            ftq_weight_info_init(&wi_t);
            CCHECK(ftq_weight_get_info(ct_t, &wi_t) == FTQ_OK && (wi_t.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u, "tiny w8a8 eligible");

            const float amax = ldexpf(1.0f, -123);
            std::vector<float> hx(size_t(B_t) * C_t, 0.0f), hy(size_t(B_t) * R_t, 0.0f), ref_y(size_t(B_t) * R_t, 0.0f);
            for (uint32_t c = 0u; c < C_t; ++c) {
                hx[0u * C_t + c] = amax;
                hx[1u * C_t + c] = amax * 0.5f;
                hx[2u * C_t + c] = (c < C_t / 2u) ? amax : (amax * 0.5f);
                hx[3u * C_t + c] = (c < C_t / 2u) ? amax : 0.0f;
            }
            CCHECK(ftq_test::cpu_gemm_f32(&tv_t, B_t, hx.data(), ptrdiff_t(C_t * sizeof(float)),
                                          ref_y.data(), ptrdiff_t(R_t * sizeof(float)), nullptr) == FTQ_OK, "tiny w8a8 cpu ref");

            float *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "tiny w8a8 dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "tiny w8a8 dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "tiny w8a8 h2d");
            CCHECK(cuda_linear_device(ctx, stream, ct_t, B_t, dx, FTQ_DTYPE_F32, 0,
                                      dy, FTQ_DTYPE_F32, 0, FTQ_PREC_ALLOW_W8A8) == FTQ_OK, "tiny w8a8 gemm");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "tiny w8a8 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "tiny w8a8 sync");

            for (uint32_t m = 0u; m < B_t; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0u; r < R_t; ++r) {
                    float gv = hy[size_t(m) * R_t + r];
                    CCHECK(std::isfinite(gv) && gv > 0.0f, "tiny w8a8 output finite and positive");
                    double rv = double(ref_y[size_t(m) * R_t + r]);
                    double d = double(gv) - rv;
                    err2 += d * d;
                    norm2 += rv * rv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-100)) < 2e-2, "tiny w8a8 matches CPU ref");
            }
            for (uint32_t r = 0u; r < R_t; ++r) {
                const float y0 = hy[0u * R_t + r];
                const float y1 = hy[1u * R_t + r];
                const float y2 = hy[2u * R_t + r];
                const float y3 = hy[3u * R_t + r];
                CCHECK(std::fabs(y0 - y1) > 0.25f * std::fabs(y0), "tiny w8a8 distinguishes amax row vs amax/2 row");
                CCHECK(std::fabs(y0 - y2) > 0.1f * std::fabs(y0), "tiny w8a8 distinguishes amax vs amax/2 within row");
                CCHECK(std::fabs(y0 - y3) > 0.25f * std::fabs(y0), "tiny w8a8 preserves zero vs amax");
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_weight_destroy(ct_t);
        }

        /* Regression G: FTQ_VERIFY_I8_OVERFLOW=OFF W8A8 coarse+fine (+127 + 1) saturates to +127 (no -128 wrap) */
        {
            for (uint16_t rq3 : {uint16_t(24u), uint16_t(32u)}) {
                for (uint32_t R_sat : {uint32_t(32u), uint32_t(4096u)}) {
                    const uint32_t C_sat = 64u;
                    const uint32_t B_sat = (R_sat > 32u) ? 128u : 16u;
                    ftq_format fmt_s{};
                    ftq_format_init(&fmt_s, R_sat, C_sat, rq3);
                    fmt_s.flags = FTQ_FLAG_CUSTOM_LUT;
                    fmt_s.lut_kind = FTQ_LUT_INT8_1024;
                    fmt_s.lut_id = FTQ_LUT_ID_CUSTOM;
                    fmt_s.lut_version = FTQ_LUT_VER_CUSTOM;
                    fmt_s.scale_kind = FTQ_SCALE_FP32;
                    fmt_s.fine_delta = 1.0f / 32.0f; /* half_step = 1 */
                    ftq_buffer_sizes bsz{};
                    CCHECK(ftq_encode_sizes(&fmt_s, nullptr, &bsz) == FTQ_OK, "sat127 enc sizes");
                    ftq_rate_spec spr{};
                    CCHECK(ftq_rate_info(rq3, &spr) == FTQ_OK, "sat127 rate info");
                    std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                    const size_t n_tiles = bsz.payload_bytes / spr.tile_bytes;
                    for (size_t ti = 0; ti < n_tiles; ++ti) {
                        std::memset(pay.data() + ti * spr.tile_bytes + size_t(spr.coarse_words) * 4u,
                                    0xFFu, size_t(spr.fine_words) * 4u); /* max fine code (+1 for FB=1, +3 for FB=2) */
                    }
                    std::vector<int8_t> clut(bsz.lut_bytes, 127);
                    std::vector<float> sc(R_sat, 64.0f);
                    ftq_tensor tv_s{};
                    tv_s.fmt = fmt_s;
                    tv_s.payload = pay.data();
                    tv_s.payload_bytes = pay.size();
                    tv_s.scales = sc.data();
                    tv_s.scales_bytes = sc.size() * sizeof(float);
                    tv_s.lut = clut.data();

                    ftq_weight *ct_s = nullptr;
                    CCHECK(bind_host_tensor(ctx, &tv_s, &ct_s) == FTQ_OK, "sat127 create");
                    std::vector<float> hx(size_t(B_sat) * C_sat, 1.0f), hy(size_t(B_sat) * R_sat, 0.0f);
                    float *dx = nullptr, *dy = nullptr;
                    CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "sat127 dx");
                    CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "sat127 dy");
                    CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sat127 h2d");
                    CCHECK(cuda_linear_device(ctx, stream, ct_s, B_sat, dx, FTQ_DTYPE_F32, 0,
                                              dy, FTQ_DTYPE_F32, 0, FTQ_PREC_ALLOW_W8A8) == FTQ_OK, "sat127 gemm");
                    CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "sat127 d2h");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sat127 sync");

                    ftq_weight_info wi_s{};
                    ftq_weight_info_init(&wi_s);
                    CCHECK(ftq_weight_get_info(ct_s, &wi_s) == FTQ_OK, "sat127 get_info");
#if !defined(FTQ_VERIFY_I8_OVERFLOW)
                    CCHECK((wi_s.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u, "sat127 eligible when verify=OFF");
                    const float expected = 127.0f * float(C_sat);
#else
                    CCHECK((wi_s.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) == 0u, "sat127 ineligible when verify=ON");
                    const float expected = float(127 + ((rq3 == 24u) ? 1 : 3)) * float(C_sat);
#endif
                    for (float v : hy) {
                        CCHECK(std::isfinite(v) && v > 0.0f, "sat127 positive non-wrapped output");
                        CCHECK(std::fabs(v - expected) <= 1e-2f * expected, "sat127 exact value");
                    }
                    cudaFree(dy);
                    cudaFree(dx);
                    ftq_weight_destroy(ct_s);
                }
            }
        }

        /* Regression H: W8A8 extreme w_scale FTZ (2^-124) & complementary scale (2^120 * 2^-100) */
        {
            for (uint32_t R_ex : {uint32_t(32u), uint32_t(4096u)}) {
                const uint32_t C_ex = 64u;
                const uint32_t B_ex = (R_ex > 32u) ? 128u : 16u;
                ftq_format fmt_ex{};
                ftq_format_init(&fmt_ex, R_ex, C_ex, 16u); /* nc=32, fb=0 */
                fmt_ex.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt_ex.lut_kind = FTQ_LUT_INT8_1024;
                fmt_ex.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt_ex.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt_ex.scale_kind = FTQ_SCALE_FP32;
                ftq_buffer_sizes bsz{};
                CCHECK(ftq_encode_sizes(&fmt_ex, nullptr, &bsz) == FTQ_OK, "w8a8 ex enc sizes");
                std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                std::vector<int8_t> clut(bsz.lut_bytes, 64); /* +64/64 = +1.0 per element */

                const struct { float w_sc; float x_v; const char *tag; } cases[2] = {
                    {std::ldexp(1.0f, -124), 1.0f, "w8a8 tiny w_scale 2^-124"},
                    {std::ldexp(1.0f, 120), std::ldexp(1.0f, -100), "w8a8 comp scales 2^120 * 2^-100"},
                };
                for (const auto &cs_ex : cases) {
                    std::vector<float> sc(R_ex, cs_ex.w_sc);
                    ftq_tensor tv_ex{};
                    tv_ex.fmt = fmt_ex;
                    tv_ex.payload = pay.data();
                    tv_ex.payload_bytes = pay.size();
                    tv_ex.scales = sc.data();
                    tv_ex.scales_bytes = sc.size() * sizeof(float);
                    tv_ex.lut = clut.data();

                    ftq_weight *ct_ex = nullptr;
                    CCHECK(bind_host_tensor(ctx, &tv_ex, &ct_ex) == FTQ_OK, cs_ex.tag);
                    ftq_weight_info wi_ex{};
                    ftq_weight_info_init(&wi_ex);
                    CCHECK(ftq_weight_get_info(ct_ex, &wi_ex) == FTQ_OK && (wi_ex.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u, cs_ex.tag);
                    std::vector<float> hx(size_t(B_ex) * C_ex, cs_ex.x_v), hy(size_t(B_ex) * R_ex, 0.0f);
                    float *dx = nullptr, *dy = nullptr;
                    CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, cs_ex.tag);
                    CCHECK(cuda_linear_device(ctx, stream, ct_ex, B_ex, dx, FTQ_DTYPE_F32, 0,
                                              dy, FTQ_DTYPE_F32, 0, FTQ_PREC_ALLOW_W8A8) == FTQ_OK, cs_ex.tag);
                    CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, cs_ex.tag);

                    const double expected = double(C_ex) * double(cs_ex.w_sc) * double(cs_ex.x_v);
                    for (float v : hy) {
                        CCHECK(std::isfinite(v) && v > 0.0f, cs_ex.tag);
                        CCHECK(std::fabs(double(v) - expected) <= 2e-2 * expected, cs_ex.tag);
                    }
                    cudaFree(dy);
                    cudaFree(dx);
                    ftq_weight_destroy(ct_ex);
                }
            }
        }

        /* 9a-ext_up: FTQ_EPI_EXT_UP single-matrix external-up GLU & validation */
        {
            const uint32_t R_eu = 64u, C_eu = 512u;
            std::vector<float> W_eu((size_t)R_eu * C_eu);
            std::mt19937 rng_eu(13579u);
            std::normal_distribution<float> nd_eu_w(0.0f, 0.25f);
            for (float &v : W_eu) v = nd_eu_w(rng_eu);
            auto enc_eu = ftq::encode_f32(W_eu.data(), R_eu, C_eu, 32u, 0u, FTQ_QUALITY_FAST,
                                          &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc_eu_rot = ftq::encode_f32(W_eu.data(), 128u, 128u, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                              &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            ftq_tensor tv_eu = enc_eu.view(), tv_eu_rot = enc_eu_rot.view();
            ftq_weight *ct_eu = nullptr, *ct_eu_rot = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_eu, &ct_eu) == FTQ_OK, "ext_up create");
            CCHECK(bind_host_tensor(ctx, &tv_eu_rot, &ct_eu_rot) == FTQ_OK, "ext_up rot create");

            auto cpu_glu = [](uint32_t op, float g, float u, float alpha, float limit) -> float {
                if (op == FTQ_GLU_SWIGLU) return (g / (1.0f + std::exp(-g))) * u;
                if (op == FTQ_GLU_GEGLU) {
                    return 0.5f * g * (1.0f + std::tanh(0.79788456080286535588f * g * (1.0f + 0.044715f * g * g))) * u;
                }
                if (op == FTQ_GLU_SWIGLU_OAI || op == FTQ_GLU_SWIGLU_CLAMP) {
                    const bool oai = op == FTQ_GLU_SWIGLU_OAI;
                    const float lim = limit == 0.f ? 7.f : limit;
                    const float slope = oai ? (alpha == 0.f ? 1.702f : alpha) : 1.f;
                    g = std::fmin(g, lim);
                    u = std::fmax(-lim, std::fmin(u, lim));
                    return g / (1.f + std::exp(-g * slope)) * (oai ? 1.f + u : u);
                }
                if (op == FTQ_GLU_SITU) {
                    float act = (alpha * std::tanh(g / alpha)) / (1.0f + std::exp(-g));
                    float lin = (limit > 0.0f) ? (limit * std::tanh(u / limit)) : u;
                    return act * lin;
                }
                return u;
            };

            float *d_dummy = nullptr;
            CCHECK(cudaMalloc(&d_dummy, 256u * sizeof(float)) == cudaSuccess, "ext_up dummy malloc");
            ftq_epilogue bad{};
            ftq_epilogue_init(&bad);
            bad.flags = FTQ_EPI_EXT_UP | FTQ_EPI_PACKED_GATE_UP;
            bad.glu_op = FTQ_GLU_SWIGLU;
            bad.external_up = ftq_buf_ptr(d_dummy, FTQ_BUF_UNSIZED);
            CCHECK(run_epi(ctx, ct_eu, nullptr, 1u, d_dummy, 0, nullptr, nullptr, &bad, d_dummy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "ext_up+packed");
            ftq_epilogue_init(&bad);
            bad.flags = FTQ_EPI_EXT_UP;
            bad.glu_op = FTQ_GLU_NONE;
            bad.external_up = ftq_buf_ptr(d_dummy, FTQ_BUF_UNSIZED);
            CCHECK(run_epi(ctx, ct_eu, nullptr, 1u, d_dummy, 0, nullptr, nullptr, &bad, d_dummy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "ext_up glu_none");
            ftq_epilogue_init(&bad);
            bad.flags = FTQ_EPI_EXT_UP;
            bad.glu_op = FTQ_GLU_SWIGLU;
            CCHECK(run_epi(ctx, ct_eu, nullptr, 1u, d_dummy, 0, nullptr, nullptr, &bad, d_dummy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "ext_up missing external_up");
            ftq_epilogue_init(&bad);
            bad.flags = FTQ_EPI_EXT_UP;
            bad.glu_op = FTQ_GLU_SWIGLU;
            bad.bias_kind = FTQ_BIAS_FULL;
            bad.external_up = ftq_buf_ptr(d_dummy, FTQ_BUF_UNSIZED);
            CCHECK(run_epi(ctx, ct_eu, nullptr, 1u, d_dummy, 0, d_dummy, nullptr, &bad, d_dummy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "ext_up with bias_kind!=NONE");
            ftq_epilogue_init(&bad);
            bad.flags = FTQ_EPI_EXT_UP;
            bad.glu_op = FTQ_GLU_SWIGLU;
            bad.gate_bias_kind = FTQ_BIAS_FULL;
            bad.external_up = ftq_buf_ptr(d_dummy, FTQ_BUF_UNSIZED);
            CCHECK(run_epi(ctx, ct_eu, nullptr, 1u, d_dummy, 0, nullptr, d_dummy, &bad, d_dummy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "ext_up with gbias");
            ftq_epilogue_init(&bad);
            bad.flags = FTQ_EPI_EXT_UP;
            bad.glu_op = FTQ_GLU_SWIGLU;
            bad.external_up = ftq_buf_ptr(d_dummy, FTQ_BUF_UNSIZED);
            CCHECK(run_epi(ctx, ct_eu, ct_eu, 1u, d_dummy, 0, nullptr, nullptr, &bad, d_dummy, 0, 0u, stream) == FTQ_ERROR_INVALID_ARG, "ext_up with w_gate");
            cudaFree(d_dummy);

            struct ExtUpCase {
                bool rotated; uint32_t batch; uint32_t glu_op;
                float alpha; float limit; bool custom_params; bool inplace; bool strided; uint32_t flags; double tol; const char *tag;
                unsigned x_offset = 0;
            };
            const ExtUpCase cases[] = {
                {false,  1u, FTQ_GLU_SWIGLU, 0.0f, 0.0f, false, false, false, FTQ_PREC_F32, 2e-3, "eu M=1 swiglu f32"},
                {false,  1u, FTQ_GLU_GEGLU,  0.0f, 0.0f, false, true,  false, FTQ_PREC_ALLOW_FP16, 5e-3, "eu M=1 inplace geglu"},
                {false,  1u, FTQ_GLU_SITU,   1.5f, 3.0f, true,  false, false, FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8, 5e-3, "eu M=1 situ"},
                {false, 64u, FTQ_GLU_SWIGLU, 0.0f, 0.0f, false, false, false, FTQ_PREC_ALLOW_FP16, 1.5e-2, "eu M=64 fp16"},
                {false, 64u, FTQ_GLU_SWIGLU, 0.0f, 0.0f, false, false, true,  FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, 3e-2, "eu M=64 strided w8a8"},
                {false, 64u, FTQ_GLU_SWIGLU, 0.0f, 0.0f, false, true,  true,  FTQ_PREC_F32, 2e-3, "eu M=64 inplace strided f32"},
                {true,  16u, FTQ_GLU_SWIGLU, 0.0f, 0.0f, false, true,  false, FTQ_PREC_ALLOW_FP16, 1.5e-2, "eu rot M=16 inplace"},
                {false, 1u, FTQ_GLU_SWIGLU_OAI, 0.f, 0.f, false, true, false, FTQ_PREC_F32, 2e-3, "eu OAI defaults split K"},
                {false, 1u, FTQ_GLU_SWIGLU_CLAMP, 0.f, 0.f, false, false, false, FTQ_PREC_F32, 2e-3, "eu clamp defaults offset", 1u},
                {false, 8u, FTQ_GLU_SWIGLU_OAI, 0.f, 0.f, false, false, true, FTQ_PREC_F32, 2e-3, "eu OAI defaults strided"},
            };
            for (const auto &c : cases) {
                const uint32_t R = c.rotated ? 128u : R_eu;
                const uint32_t C = c.rotated ? 128u : C_eu;
                const ftq_tensor &tv = c.rotated ? tv_eu_rot : tv_eu;
                ftq_weight *ct = c.rotated ? ct_eu_rot : ct_eu;
                const uint32_t ldu = c.strided ? (R + 4u) : R;
                const uint32_t ldy = c.strided ? (R + 4u) : R;
                std::vector<float> hx((size_t)c.batch * C), hy((size_t)c.batch * ldy, 0.0f);
                const size_t u_elems = (size_t)c.batch * ldu;
                std::vector<float> hu(u_elems), ref_g((size_t)c.batch * R);
                std::normal_distribution<float> nd_eu_act(0.0f, 0.5f);
                for (float &v : hx) v = nd_eu_act(rng_eu);
                for (float &v : hu) v = nd_eu_act(rng_eu);
                if (c.glu_op == FTQ_GLU_SWIGLU_OAI || c.glu_op == FTQ_GLU_SWIGLU_CLAMP)
                    for (float &v : hu) v *= 32.f;
                for (uint32_t m = 0; m < c.batch; ++m) {
                    CCHECK(ftq_test::cpu_gemv_f32(&tv, hx.data() + size_t(m) * C, ref_g.data() + size_t(m) * R, nullptr) == FTQ_OK, c.tag);
                }
                float *dx = nullptr, *du = nullptr, *dy = nullptr;
                float *dx_base = nullptr;
                CCHECK(cudaMalloc(&dx_base, (hx.size() + c.x_offset) * sizeof(float)) == cudaSuccess, c.tag);
                dx = dx_base + c.x_offset;
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, c.tag);
                if (c.inplace) {
                    CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, c.tag);
                    CCHECK(cudaMemcpyAsync(dy, hu.data(), hu.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, c.tag);
                    du = dy;
                } else {
                    CCHECK(cudaMalloc(&du, hu.size() * sizeof(float)) == cudaSuccess, c.tag);
                    CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, c.tag);
                    CCHECK(cudaMemcpyAsync(du, hu.data(), hu.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, c.tag);
                }
                ftq_epilogue ep{};
                ftq_epilogue_init(&ep);
                ep.flags = FTQ_EPI_EXT_UP | (c.custom_params ? (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT) : 0u);
                ep.glu_op = c.glu_op;
                ep.glu_alpha = c.alpha;
                ep.glu_limit = c.limit;
                ep.external_up = ftq_buf_ptr(du, u_elems * sizeof(float));
                ep.external_up_row_stride_bytes = (c.batch > 1u) ? (uint64_t(ldu) * sizeof(float)) : 0ull;
                const ptrdiff_t y_stride_b = (c.batch > 1u) ? ptrdiff_t(size_t(ldy) * sizeof(float)) : 0;
                CCHECK(run_epi(ctx, ct, nullptr, c.batch, dx, 0, nullptr, nullptr, &ep, dy, y_stride_b, c.flags, stream) == FTQ_OK, c.tag);
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, c.tag);
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, c.tag);

                double e2 = 0.0, n2 = 0.0;
                for (uint32_t m = 0; m < c.batch; ++m) {
                    for (uint32_t r = 0; r < R; ++r) {
                        const float u = hu[size_t(m) * ldu + r];
                        const float rv = cpu_glu(c.glu_op, ref_g[size_t(m) * R + r], u, c.alpha, c.limit);
                        const float gv = hy[size_t(m) * ldy + r];
                        CCHECK(std::isfinite(gv), c.tag);
                        double d = double(gv) - double(rv);
                        e2 += d * d;
                        n2 += double(rv) * double(rv);
                    }
                }
                CCHECK(std::sqrt(e2 / (n2 + 1e-12)) < c.tol, c.tag);
                cudaFree(dy);
                if (!c.inplace) cudaFree(du);
                cudaFree(dx_base);
            }

            /* v2: beta!=0 + row_begin..row_end slice + caller scratch from ftq_op_check + DEBUG_ASSERT_GRAPH */
            {
                const uint32_t B_v2 = 4u, r_beg = 16u, r_end = 48u, n_sl = r_end - r_beg;
                std::vector<float> hx_v2(size_t(B_v2) * C_eu, 0.25f);
                std::vector<float> hy_init(size_t(B_v2) * n_sl, 1.25f);
                std::vector<float> hy_gpu(hy_init), hy_cpu(hy_init);
                ftq_linear_op lop{};
                ftq_linear_op_init(&lop);
                lop.batch = B_v2;
                lop.row_begin = r_beg;
                lop.row_end = r_end;
                lop.beta = 0.5f;
                lop.x = ftq_buf_ptr(hx_v2.data(), hx_v2.size() * sizeof(float));
                lop.y = ftq_buf_ptr(hy_cpu.data(), hy_cpu.size() * sizeof(float));
                ftq_cmd cpu_cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
                CCHECK(ftq_cpu_linear_view(&tv_eu, nullptr, &lop, &cpu_cmd) == FTQ_OK, "v2 cpu beta+slice");

                float *dx_v2 = nullptr, *dy_v2 = nullptr;
                CCHECK(cudaMalloc(&dx_v2, hx_v2.size() * sizeof(float)) == cudaSuccess, "v2 dx");
                CCHECK(cudaMalloc(&dy_v2, hy_init.size() * sizeof(float)) == cudaSuccess, "v2 dy");
                CCHECK(cudaMemcpyAsync(dx_v2, hx_v2.data(), hx_v2.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "v2 h2d x");
                CCHECK(cudaMemcpyAsync(dy_v2, hy_init.data(), hy_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "v2 h2d y");
                lop.x = ftq_buf_ptr(dx_v2, hx_v2.size() * sizeof(float));
                lop.y = ftq_buf_ptr(dy_v2, hy_init.size() * sizeof(float));
                ftq_op_check_arg chk{};
                ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
                chk.weight = ct_eu;
                chk.op_desc = &lop;
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u, "v2 op_check slice+beta");
                void *d_scr = nullptr;
                if (req.scratch_bytes > 0u) {
                    CCHECK(cudaMalloc(&d_scr, size_t(req.scratch_bytes)) == cudaSuccess, "v2 scr");
                }
                ftq_buf scr_buf = d_scr ? ftq_buf_ptr(d_scr, req.scratch_bytes) : ftq_buf_null();
#if !defined(NDEBUG)
                ftq_cmd bad_gcmd = ftq_cmd_cuda(nullptr, scr_buf, FTQ_CMD_DEBUG_ASSERT_GRAPH);
                CCHECK(ftq_linear(ctx, &bad_gcmd, ct_eu, &lop) == FTQ_ERROR_CAPTURE_UNSAFE, "DEBUG_ASSERT_GRAPH rejects null stream");
#endif
                ftq_cmd gcmd = ftq_cmd_cuda(stream, scr_buf, FTQ_CMD_DEBUG_ASSERT_GRAPH);
                CCHECK(ftq_linear(ctx, &gcmd, ct_eu, &lop) == FTQ_OK, "v2 cuda slice+beta+scratch");
                CCHECK(cudaMemcpyAsync(hy_gpu.data(), dy_v2, hy_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "v2 d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "v2 sync");
                for (size_t i = 0; i < hy_gpu.size(); ++i) {
                    CCHECK(std::fabs(hy_gpu[i] - hy_cpu[i]) <= 1e-4f * (1.0f + std::fabs(hy_cpu[i])), "v2 slice+beta parity");
                }
                if (d_scr) cudaFree(d_scr);
                cudaFree(dy_v2);
                cudaFree(dx_v2);
            }

            ftq_weight_destroy(ct_eu_rot);
            ftq_weight_destroy(ct_eu);
        }

        /* 9b. Explicit execution_mode contract (FTQ_EXEC_DECODE 0-ULP invariance & FTQ_EXEC_PREFILL at M=1) */
        {
            const uint32_t R = 64u, C = 1024u, LDX = C + 1u;
            const uint32_t dec_pf = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
            const uint32_t dec_f32 = FTQ_EXEC_DECODE | FTQ_PREC_F32;

            std::vector<float> Wu((size_t)R * C), Wg((size_t)R * C), Wp((size_t)(2u * R) * C);
            for (size_t i = 0; i < Wu.size(); ++i) {
                Wu[i] = 0.25f * std::sin((float)(i * 7 + 3));
                Wg[i] = 0.22f * std::cos((float)(i * 11 + 5));
            }
            for (size_t i = 0; i < Wp.size(); ++i) Wp[i] = 0.20f * std::sin((float)(i * 13 + 9));

            auto enc_u = ftq::encode_f32(Wu.data(), R, C, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo);
            auto enc_g = ftq::encode_f32(Wg.data(), R, C, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo);
            auto enc_r = ftq::encode_f32(Wu.data(), R, C, FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo);
            auto enc_p = ftq::encode_f32(Wp.data(), 2u * R, C, FTQ_BPW_4_000, 0u, FTQ_QUALITY_FAST, &pool, &eo);
            ftq_tensor tv_u = enc_u.view(), tv_g = enc_g.view(), tv_r = enc_r.view(), tv_p = enc_p.view();

            ftq_weight *cw_u = nullptr, *cw_g = nullptr, *cw_r = nullptr, *cw_p = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv_u, &cw_u) == FTQ_OK &&
                   bind_host_tensor(ctx, &tv_g, &cw_g) == FTQ_OK &&
                   bind_host_tensor(ctx, &tv_r, &cw_r) == FTQ_OK &&
                   bind_host_tensor(ctx, &tv_p, &cw_p) == FTQ_OK, "9b bind weights");

            std::vector<float> hx16(16u * LDX), hbias(16u * R), hgbias(R);
            std::vector<uint16_t> hx16_h(16u * LDX);
            for (size_t i = 0; i < hx16.size(); ++i) {
                hx16[i] = 0.4f * std::sin((float)(i * 17 + 1));
                hx16_h[i] = f32_to_f16(hx16[i]);
            }
            for (size_t i = 0; i < hbias.size(); ++i) hbias[i] = 0.05f * std::cos((float)(i * 3 + 2));
            for (size_t i = 0; i < hgbias.size(); ++i) hgbias[i] = -0.03f * std::sin((float)(i + 4));

            float *dx = nullptr, *dy = nullptr, *db = nullptr, *dgb = nullptr, *dx1 = nullptr, *dy1 = nullptr;
            uint16_t *dxh = nullptr, *dyh = nullptr, *dxh1 = nullptr, *dyh1 = nullptr;
            CCHECK(cudaMalloc(&dx, hx16.size() * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&dy, 16u * R * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&db, hbias.size() * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&dgb, hgbias.size() * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&dx1, C * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&dy1, R * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&dxh, hx16_h.size() * sizeof(uint16_t)) == cudaSuccess &&
                   cudaMalloc(&dyh, 16u * R * sizeof(uint16_t)) == cudaSuccess &&
                   cudaMalloc(&dxh1, C * sizeof(uint16_t)) == cudaSuccess &&
                   cudaMalloc(&dyh1, R * sizeof(uint16_t)) == cudaSuccess, "9b malloc");
            CCHECK(cudaMemcpy(dx, hx16.data(), hx16.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(db, hbias.data(), hbias.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(dgb, hgbias.data(), hgbias.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(dxh, hx16_h.data(), hx16_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                   "9b h2d");

            ftq_cmd cmd_s = ftq_cmd_cuda(stream, ftq_buf_null(), 0u);

            /* Validation & FTQ_EXEC_PREFILL override at M=1 */
            {
                ftq_linear_op lop{};
                ftq_linear_op_init(&lop);
                lop.batch = 1u;
                lop.x = ftq_buf_ptr(dx1, C * sizeof(float));
                lop.y = ftq_buf_ptr(dy1, R * sizeof(float));
                ftq_op_check_arg ca{};
                ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                ca.weight = cw_u;
                ca.op_desc = &lop;
                ftq_op_requirements rq{};
                ftq_op_requirements_init(&rq);

                lop.prec_flags = FTQ_EXEC_MODE_MASK;
                CCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                       rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "9b op_check rejects mode 3");
                CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &lop) == FTQ_ERROR_UNSUPPORTED, "9b exec rejects mode 3");

                lop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                CCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                       rq.reject_reason == FTQ_ERROR_INVALID_ARG, "9b op_check rejects DECODE|STRICT_I8 on F32");
                CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &lop) == FTQ_ERROR_INVALID_ARG, "9b exec rejects DECODE|STRICT_I8 on F32");

                lop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                CCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                       rq.selected_path == FTQ_PATH_W8A8_MMA, "9b EXEC_PREFILL selects W8A8_MMA at M=1");
                CCHECK(cudaMemcpy(dx1, hx16.data(), C * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "9b x1");
                CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &lop) == FTQ_OK, "9b EXEC_PREFILL M=1 run");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9b EXEC_PREFILL M=1 sync");
            }

            /* Unfused F32 0-ULP bit-identity across M=1 vs M={2,5,8,16} (4B stride + 2D overlap + caller scratch + CUDA Graph) */
            for (const ftq_weight *wt : {cw_u, cw_r}) {
                for (uint32_t pf : {dec_pf, dec_f32}) {
                    std::vector<float> y_m1(16u * R, 0.0f), y_got(16u * R, 0.0f);
                    for (uint32_t m = 0u; m < 16u; ++m) {
                        CCHECK(cudaMemcpyAsync(dx1, hx16.data() + (size_t)m * LDX, C * sizeof(float),
                                               cudaMemcpyHostToDevice, stream) == cudaSuccess, "9b m1 h2d");
                        ftq_linear_op l1{};
                        ftq_linear_op_init(&l1);
                        l1.batch = 1u;
                        l1.prec_flags = pf;
                        l1.x = ftq_buf_ptr(dx1, C * sizeof(float));
                        l1.y = ftq_buf_ptr(dy1, R * sizeof(float));
                        CCHECK(ftq_linear(ctx, &cmd_s, wt, &l1) == FTQ_OK, "9b M=1 unfused");
                        CCHECK(cudaMemcpyAsync(y_m1.data() + (size_t)m * R, dy1, R * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9b m1 d2h");
                    }
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9b m1 sync");

                    for (uint32_t M : {2u, 5u, 8u, 16u}) {
                        ftq_linear_op lop{};
                        ftq_linear_op_init(&lop);
                        lop.batch = M;
                        lop.prec_flags = pf;
                        lop.x_row_stride_bytes = (uint64_t)LDX * sizeof(float);
                        lop.x = ftq_buf_ptr(dx, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                        lop.y = ftq_buf_ptr(dy, (size_t)M * R * sizeof(float));
                        ftq_op_check_arg ca{};
                        ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                        ca.weight = wt;
                        ca.op_desc = &lop;
                        ftq_op_requirements rq{};
                        ftq_op_requirements_init(&rq);
                        CCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u, "9b op_check decode");

                        void *d_scr = nullptr;
                        if (rq.scratch_bytes > 0u) {
                            CCHECK(cudaMalloc(&d_scr, size_t(rq.scratch_bytes)) == cudaSuccess, "9b scr");
                        }
                        ftq_cmd gcmd = ftq_cmd_cuda(stream,
                                                    d_scr ? ftq_buf_ptr(d_scr, rq.scratch_bytes) : ftq_buf_null(),
                                                    FTQ_CMD_DEBUG_ASSERT_GRAPH);

                        /* Eager + CUDA Graph capture at M=5 */
                        if (M == 5u) {
                            cudaGraph_t gr = nullptr;
                            cudaGraphExec_t gex = nullptr;
                            CCHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "9b cap beg");
                            CCHECK(ftq_linear(ctx, &gcmd, wt, &lop) == FTQ_OK, "9b cap linear");
                            CCHECK(cudaStreamEndCapture(stream, &gr) == cudaSuccess, "9b cap end");
                            CCHECK(cudaGraphInstantiate(&gex, gr, nullptr, nullptr, 0) == cudaSuccess, "9b cap inst");
                            CCHECK(cudaGraphLaunch(gex, stream) == cudaSuccess, "9b cap launch");
                            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9b cap sync");
                            cudaGraphExecDestroy(gex);
                            cudaGraphDestroy(gr);
                        } else {
                            CCHECK(ftq_linear(ctx, &gcmd, wt, &lop) == FTQ_OK, "9b eager linear");
                        }
                        CCHECK(cudaMemcpy(y_got.data(), dy, (size_t)M * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "9b d2h");
                        CCHECK(std::memcmp(y_got.data(), y_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                               "9b CUDA unfused EXEC_DECODE 0-ULP bit-exact vs M=1");
                        if (d_scr) cudaFree(d_scr);

                        /* 2D in-place overlap safety & 0-ULP parity */
                        const size_t ov_b = std::max<size_t>((size_t)M * LDX * sizeof(float), (size_t)M * R * sizeof(float));
                        void *d_xy = nullptr;
                        CCHECK(cudaMalloc(&d_xy, ov_b) == cudaSuccess, "9b ov malloc");
                        CCHECK(cudaMemcpy(d_xy, hx16.data(), (size_t)M * LDX * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "9b ov h2d");
                        lop.x = ftq_buf_ptr(d_xy, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                        lop.y = ftq_buf_ptr(d_xy, (size_t)M * R * sizeof(float));
                        CCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u, "9b ov op_check");
                        void *d_oscr = nullptr;
                        if (rq.scratch_bytes > 0u) CCHECK(cudaMalloc(&d_oscr, size_t(rq.scratch_bytes)) == cudaSuccess, "9b oscr");
                        ftq_cmd ocmd = ftq_cmd_cuda(stream, d_oscr ? ftq_buf_ptr(d_oscr, rq.scratch_bytes) : ftq_buf_null(), 0u);
                        CCHECK(ftq_linear(ctx, &ocmd, wt, &lop) == FTQ_OK, "9b ov linear");
                        CCHECK(cudaMemcpy(y_got.data(), d_xy, (size_t)M * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "9b ov d2h");
                        CCHECK(std::memcmp(y_got.data(), y_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                               "9b CUDA overlap EXEC_DECODE 0-ULP bit-exact vs M=1");
                        if (d_oscr) cudaFree(d_oscr);
                        cudaFree(d_xy);
                    }
                }
            }

            /* F16 in/out 0-ULP bit-identity across M=1 vs M={2,5,8,16} */
            {
                std::vector<uint16_t> yh_m1(16u * R, 0u), yh_got(16u * R, 0u);
                for (uint32_t m = 0u; m < 16u; ++m) {
                    CCHECK(cudaMemcpyAsync(dxh1, hx16_h.data() + (size_t)m * LDX, C * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, stream) == cudaSuccess, "9b f16 m1 h2d");
                    ftq_linear_op l1{};
                    ftq_linear_op_init(&l1);
                    l1.batch = 1u;
                    l1.x_dtype = FTQ_DTYPE_F16;
                    l1.y_dtype = FTQ_DTYPE_F16;
                    l1.prec_flags = dec_pf;
                    l1.x = ftq_buf_ptr(dxh1, C * sizeof(uint16_t));
                    l1.y = ftq_buf_ptr(dyh1, R * sizeof(uint16_t));
                    CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &l1) == FTQ_OK, "9b f16 m1");
                    CCHECK(cudaMemcpyAsync(yh_m1.data() + (size_t)m * R, dyh1, R * sizeof(uint16_t),
                                           cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9b f16 m1 d2h");
                }
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9b f16 sync");
                for (uint32_t M : {2u, 5u, 8u, 16u}) {
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = M;
                    lop.x_dtype = FTQ_DTYPE_F16;
                    lop.y_dtype = FTQ_DTYPE_F16;
                    lop.prec_flags = dec_pf;
                    lop.x_row_stride_bytes = (uint64_t)LDX * sizeof(uint16_t);
                    lop.x = ftq_buf_ptr(dxh, ((size_t)(M - 1u) * LDX + C) * sizeof(uint16_t));
                    lop.y = ftq_buf_ptr(dyh, (size_t)M * R * sizeof(uint16_t));
                    CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &lop) == FTQ_OK, "9b f16 batched");
                    CCHECK(cudaMemcpy(yh_got.data(), dyh, (size_t)M * R * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess, "9b f16 d2h");
                    CCHECK(std::memcmp(yh_got.data(), yh_m1.data(), (size_t)M * R * sizeof(uint16_t)) == 0,
                           "9b CUDA F16 EXEC_DECODE 0-ULP bit-exact vs M=1");
                }
            }

            /* Pre-quantized I8 input with EXEC_DECODE | STRICT_I8 | ALLOW_W8A8: 0-ULP across M=1 vs M={2,8,16,33} */
            {
                const uint32_t MI8 = 33u;
                std::vector<int8_t> hq((size_t)MI8 * C);
                std::vector<float> hsc(MI8);
                for (uint32_t m = 0u; m < MI8; ++m) {
                    hsc[m] = 0.02f * float(1u + (m % 7u));
                    for (uint32_t c = 0u; c < C; ++c) hq[(size_t)m * C + c] = int8_t((int((m * 13u + c * 5u) % 251u)) - 125);
                }
                int8_t *dq = nullptr;
                float *dsc = nullptr, *dy_i8 = nullptr;
                CCHECK(cudaMalloc(&dq, hq.size()) == cudaSuccess &&
                       cudaMalloc(&dsc, hsc.size() * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&dy_i8, (size_t)MI8 * R * sizeof(float)) == cudaSuccess, "9b i8 malloc");
                CCHECK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(dsc, hsc.data(), hsc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "9b i8 h2d");
                ftq_act_i8_desc ad{};
                ftq_act_i8_desc_init(&ad);
                ad.domain = FTQ_DOMAIN_LOGICAL;
                std::vector<float> yi8_m1((size_t)MI8 * R), yi8_got((size_t)MI8 * R);
                const uint32_t i8_pf = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                for (uint32_t m = 0u; m < MI8; ++m) {
                    ftq_linear_op l1{};
                    ftq_linear_op_init(&l1);
                    l1.batch = 1u;
                    l1.x_dtype = FTQ_DTYPE_I8;
                    l1.prec_flags = i8_pf;
                    l1.act_i8 = &ad;
                    l1.x = ftq_buf_ptr(dq + (size_t)m * C, C);
                    l1.x_scales = ftq_buf_ptr(dsc + m, sizeof(float));
                    l1.y = ftq_buf_ptr(dy1, R * sizeof(float));
                    CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &l1) == FTQ_OK, "9b i8 m1");
                    CCHECK(cudaMemcpy(yi8_m1.data() + (size_t)m * R, dy1, R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "9b i8 m1 d2h");
                }
                for (uint32_t M : {2u, 8u, 16u, 33u}) {
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = M;
                    lop.x_dtype = FTQ_DTYPE_I8;
                    lop.prec_flags = i8_pf;
                    lop.act_i8 = &ad;
                    lop.x = ftq_buf_ptr(dq, (size_t)M * C);
                    lop.x_scales = ftq_buf_ptr(dsc, (size_t)M * sizeof(float));
                    lop.y = ftq_buf_ptr(dy_i8, (size_t)M * R * sizeof(float));
                    CCHECK(ftq_linear(ctx, &cmd_s, cw_u, &lop) == FTQ_OK, "9b i8 batched");
                    CCHECK(cudaMemcpy(yi8_got.data(), dy_i8, (size_t)M * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "9b i8 d2h");
                    CCHECK(std::memcmp(yi8_got.data(), yi8_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                           "9b CUDA I8 STRICT_I8 EXEC_DECODE 0-ULP bit-exact vs M=1");
                }
                cudaFree(dy_i8); cudaFree(dsc); cudaFree(dq);
            }

            /* Fused dense epilogues (bias, dual SwiGLU, packed SwiGLU) 0-ULP vs M=1 */
            for (int ecase = 0; ecase < 3; ++ecase) {
                const ftq_weight *wt = (ecase == 2) ? cw_p : cw_u;
                std::vector<float> y_m1(16u * R, 0.0f), y_got(16u * R, 0.0f);
                for (uint32_t m = 0u; m < 16u; ++m) {
                    CCHECK(cudaMemcpyAsync(dx1, hx16.data() + (size_t)m * LDX, C * sizeof(float),
                                           cudaMemcpyHostToDevice, stream) == cudaSuccess, "9b ep m1 h2d");
                    ftq_epilogue ep1{};
                    ftq_epilogue_init(&ep1);
                    if (ecase == 0) {
                        ep1.bias_kind = FTQ_BIAS_FULL;
                        ep1.bias = ftq_buf_ptr(db + (size_t)m * R, R * sizeof(float));
                    } else if (ecase == 1) {
                        ep1.glu_op = FTQ_GLU_SWIGLU;
                        ep1.w_gate = cw_g;
                        ep1.bias_kind = FTQ_BIAS_FULL;
                        ep1.bias = ftq_buf_ptr(db + (size_t)m * R, R * sizeof(float));
                        ep1.gate_bias_kind = FTQ_BIAS_BCAST;
                        ep1.gate_bias = ftq_buf_ptr(dgb, R * sizeof(float));
                    } else {
                        ep1.glu_op = FTQ_GLU_SWIGLU;
                        ep1.flags = FTQ_EPI_PACKED_GATE_UP;
                    }
                    ftq_linear_op l1{};
                    ftq_linear_op_init(&l1);
                    l1.batch = 1u;
                    l1.prec_flags = dec_pf;
                    l1.x = ftq_buf_ptr(dx1, C * sizeof(float));
                    l1.y = ftq_buf_ptr(dy1, R * sizeof(float));
                    l1.epilogue = &ep1;
                    CCHECK(ftq_linear(ctx, &cmd_s, wt, &l1) == FTQ_OK, "9b ep m1");
                    CCHECK(cudaMemcpyAsync(y_m1.data() + (size_t)m * R, dy1, R * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9b ep m1 d2h");
                }
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9b ep m1 sync");

                for (uint32_t M : {2u, 5u, 8u, 16u}) {
                    ftq_epilogue ep{};
                    ftq_epilogue_init(&ep);
                    if (ecase == 0) {
                        ep.bias_kind = FTQ_BIAS_FULL;
                        ep.bias = ftq_buf_ptr(db, (size_t)M * R * sizeof(float));
                    } else if (ecase == 1) {
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.w_gate = cw_g;
                        ep.bias_kind = FTQ_BIAS_FULL;
                        ep.bias = ftq_buf_ptr(db, (size_t)M * R * sizeof(float));
                        ep.gate_bias_kind = FTQ_BIAS_BCAST;
                        ep.gate_bias = ftq_buf_ptr(dgb, R * sizeof(float));
                    } else {
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.flags = FTQ_EPI_PACKED_GATE_UP;
                    }
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = M;
                    lop.prec_flags = dec_pf;
                    lop.x_row_stride_bytes = (uint64_t)LDX * sizeof(float);
                    lop.x = ftq_buf_ptr(dx, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                    lop.y = ftq_buf_ptr(dy, (size_t)M * R * sizeof(float));
                    lop.epilogue = &ep;
                    CCHECK(ftq_linear(ctx, &cmd_s, wt, &lop) == FTQ_OK, "9b ep batched");
                    CCHECK(cudaMemcpy(y_got.data(), dy, (size_t)M * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "9b ep d2h");
                    CCHECK(std::memcmp(y_got.data(), y_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                           "9b CUDA epilogue EXEC_DECODE 0-ULP bit-exact vs M=1");
                }
            }

            cudaFree(dyh1); cudaFree(dxh1); cudaFree(dyh); cudaFree(dxh);
            cudaFree(dy1); cudaFree(dx1); cudaFree(dgb); cudaFree(db); cudaFree(dy); cudaFree(dx);
            ftq_weight_destroy(cw_p); ftq_weight_destroy(cw_r); ftq_weight_destroy(cw_g); ftq_weight_destroy(cw_u);
            std::printf("[PASS] 9b. FTQ_EXEC_DECODE 0-ULP batch invariance & FTQ_EXEC_PREFILL on CUDA ftq_linear verified\n");
        }
    }

    /* 9c. Parity checks for fused FWHT-128+INT8 quantize (Item 2) & fused dense prefill GLU (Item 1) */
    {
        ftq::ThreadPool pool(4);
        ftq_encode_opts eo = fast_test_encode_opts();
        std::mt19937 rng9c(9093u);
        std::normal_distribution<float> nd9c(0.0f, 0.5f);

        auto bind_enc = [&](const std::vector<float> &hw, uint32_t R, uint32_t C,
                            uint32_t rate_q3, uint32_t flags, uint8_t lut_kind,
                            ftq::OwnedTensor &out_t, ftq_weight **out_w) -> int {
            ftq_encode_opts e = eo;
            out_t = ftq::encode_f32(hw.data(), R, C, uint16_t(rate_q3), flags, FTQ_QUALITY_FAST, &pool, &e, lut_kind, FTQ_SCALE_FP32);
            const ftq_tensor tv = out_t.view();
            CCHECK(bind_host_tensor(ctx, &tv, out_w) == FTQ_OK, "9c bind_enc");
            return 0;
        };

        /* 9c-1: Fused FWHT-128 + INT8 quantize vs CPU reference across 2-pass, SMEM fused, and recompute fused */
        {
            const uint32_t Ks[] = {128u, 384u, 1152u, 2560u, 4096u, 8192u, 12288u};
            const uint32_t Bs[] = {6u, 64u, 260u};
            const uint32_t R = 64u;
            for (uint32_t K : Ks) {
                const uint32_t ld_x = K + 7u;
                std::vector<float> hw(size_t(R) * K);
                for (float &v : hw) v = nd9c(rng9c);
                ftq::OwnedTensor tw_obj; ftq_weight *cw = nullptr;
                if (bind_enc(hw, R, K, 32u, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, tw_obj, &cw) != 0) return 1;
                const ftq_tensor tv = tw_obj.view();

                for (uint32_t B : Bs) {
                    std::vector<float> hx(size_t(B) * ld_x, 0.0f);
                    for (uint32_t m = 0u; m < B; ++m) {
                        float *row = hx.data() + size_t(m) * ld_x;
                        if (m == 0u) {
                            for (uint32_t c = 0u; c < K; ++c) row[c] = nd9c(rng9c);
                        } else if (m == 1u) {
                            /* zero row */
                        } else if (m == 2u) {
                            /* tiny-amax row (normal input > 2^-126 so FWHT butterfly avoids -ftz=1; amax < 2^-116 tests f64 scale path) */
                            const float tiny = std::ldexp(1.0f, -124);
                            for (uint32_t c = 0u; c < K; ++c) row[c] = tiny * ((c & 1u) ? -1.0f : 1.0f);
                        } else if (m == 3u) {
                            /* NaN row */
                            for (uint32_t c = 0u; c < K; ++c) row[c] = nd9c(rng9c);
                            row[K / 2u] = std::numeric_limits<float>::quiet_NaN();
                        } else {
                            for (uint32_t c = 0u; c < K; ++c) row[c] = 3.0f * nd9c(rng9c);
                        }
                    }
                    std::vector<uint16_t> hxh(hx.size());
                    for (size_t i = 0; i < hx.size(); ++i) hxh[i] = f32_to_f16(hx[i]);

                    float *dxf = nullptr, *dyf = nullptr;
                    uint16_t *dxh = nullptr, *dyh = nullptr;
                    CCHECK(cudaMalloc(&dxf, hx.size() * sizeof(float)) == cudaSuccess, "9c-1 malloc dxf");
                    CCHECK(cudaMalloc(&dxh, hxh.size() * sizeof(uint16_t)) == cudaSuccess, "9c-1 malloc dxh");
                    CCHECK(cudaMalloc(&dyf, size_t(B) * R * sizeof(float)) == cudaSuccess, "9c-1 malloc dyf");
                    CCHECK(cudaMalloc(&dyh, size_t(B) * R * sizeof(uint16_t)) == cudaSuccess, "9c-1 malloc dyh");
                    CCHECK(cudaMemcpyAsync(dxf, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "9c-1 h2d f");
                    CCHECK(cudaMemcpyAsync(dxh, hxh.data(), hxh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "9c-1 h2d h");

                    CCHECK(cuda_linear_device(ctx, stream, cw, B, dxf, FTQ_DTYPE_F32, ptrdiff_t(ld_x * sizeof(float)),
                                              dyf, FTQ_DTYPE_F32, 0, FTQ_PREC_ALLOW_W8A8) == FTQ_OK, "9c-1 w8a8 f32");
                    CCHECK(cuda_linear_device(ctx, stream, cw, B, dxh, FTQ_DTYPE_F16, ptrdiff_t(ld_x * sizeof(uint16_t)),
                                              dyh, FTQ_DTYPE_F16, 0, FTQ_PREC_ALLOW_W8A8) == FTQ_OK, "9c-1 w8a8 f16");

                    std::vector<float> yf(size_t(B) * R);
                    std::vector<uint16_t> yh(size_t(B) * R);
                    CCHECK(cudaMemcpyAsync(yf.data(), dyf, yf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9c-1 d2h yf");
                    CCHECK(cudaMemcpyAsync(yh.data(), dyh, yh.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9c-1 d2h yh");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9c-1 sync");

                    const uint32_t sample_rows[] = {0u, 1u, 2u, 3u, B - 1u};
                    std::vector<float> ref_f(R), ref_h(R), xh_f32(K);
                    for (uint32_t m : sample_rows) {
                        const float *yf_row = yf.data() + size_t(m) * R;
                        const uint16_t *yh_row = yh.data() + size_t(m) * R;
                        if (m == 3u) {
                            for (uint32_t r = 0u; r < R; ++r) {
                                CCHECK(std::isnan(yf_row[r]), "9c-1 f32 nan row");
                                CCHECK(std::isnan(f16_to_f32(yh_row[r])), "9c-1 f16 nan row");
                            }
                        } else if (m == 1u) {
                            for (uint32_t r = 0u; r < R; ++r) {
                                CCHECK(yf_row[r] == 0.0f, "9c-1 f32 zero row");
                                CCHECK(f16_to_f32(yh_row[r]) == 0.0f, "9c-1 f16 zero row");
                            }
                        } else if (m == 2u) {
                            float max_abs_f = 0.0f;
                            for (uint32_t r = 0u; r < R; ++r) {
                                CCHECK(std::isfinite(yf_row[r]), "9c-1 f32 tiny finite");
                                CCHECK(std::isfinite(f16_to_f32(yh_row[r])), "9c-1 f16 tiny finite");
                                max_abs_f = std::max(max_abs_f, std::fabs(yf_row[r]));
                            }
                            CCHECK(max_abs_f > 0.0f, "9c-1 f32 tiny row no FTZ collapse");
                        } else {
                            CCHECK(ftq_test::cpu_gemv_f32(&tv, hx.data() + size_t(m) * ld_x, ref_f.data(), nullptr) == FTQ_OK, "9c-1 cpu ref f32");
                            for (uint32_t c = 0u; c < K; ++c) xh_f32[c] = f16_to_f32(hxh[size_t(m) * ld_x + c]);
                            CCHECK(ftq_test::cpu_gemv_f32(&tv, xh_f32.data(), ref_h.data(), nullptr) == FTQ_OK, "9c-1 cpu ref f16");

                            double ef2 = 0.0, nf2 = 0.0, eh2 = 0.0, nh2 = 0.0;
                            for (uint32_t r = 0u; r < R; ++r) {
                                CCHECK(std::isfinite(yf_row[r]) && std::isfinite(f16_to_f32(yh_row[r])), "9c-1 normal finite");
                                const double df = double(yf_row[r]) - double(ref_f[r]);
                                ef2 += df * df; nf2 += double(ref_f[r]) * double(ref_f[r]);
                                const double dh = double(f16_to_f32(yh_row[r])) - double(ref_h[r]);
                                eh2 += dh * dh; nh2 += double(ref_h[r]) * double(ref_h[r]);
                            }
                            const double rel_f = std::sqrt(ef2 / std::max(nf2, 1e-30));
                            const double rel_h = std::sqrt(eh2 / std::max(nh2, 1e-30));
                            if (rel_f > 3e-2 || rel_h > 3e-2) {
                                std::fprintf(stderr, "FAIL 9c-1 K=%u B=%u m=%u: rel_f=%.6e rel_h=%.6e (tol=3e-2)\n",
                                             K, B, m, rel_f, rel_h);
                                return 1;
                            }
                        }
                    }
                    cudaFree(dyh); cudaFree(dyf); cudaFree(dxh); cudaFree(dxf);
                }
                ftq_weight_destroy(cw);
            }
            std::printf("[PASS] 9c-1. Fused FWHT-128 + INT8 quantize vs CPU ref (K=128..12288, B=6/64/260, F32/F16, NaN/zero/tiny)\n");
        }

        /* 9c-2: Fused Dense Prefill GLU vs CPU reference (W8A8 & FP16, packed/swapped/dual distinct fine_delta, rot, biases, rates, 6 GLU ops) */
        {
            auto check_glu_case = [&](ftq_weight *wt, ftq_weight *wt_g, const ftq_tensor &tv, const ftq_tensor *tv_g,
                                      uint32_t M, uint32_t out_rows, uint32_t C, const ftq_epilogue &ep_base,
                                      uint32_t prec_flags, double tol_vs_cpu, const char *tag) -> int {
                const uint32_t ld_x = C + 4u;
                const uint32_t ld_y = out_rows + 4u;
                std::vector<float> hx(size_t(M) * ld_x, 0.0f);
                std::vector<float> hb(size_t(M) * out_rows, 0.0f);
                std::vector<float> hgb(size_t(M) * out_rows, 0.0f);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t c = 0u; c < C; ++c) hx[size_t(m) * ld_x + c] = nd9c(rng9c);
                    for (uint32_t r = 0u; r < out_rows; ++r) {
                        hb[size_t(m) * out_rows + r] = 0.2f * nd9c(rng9c);
                        hgb[size_t(m) * out_rows + r] = -0.2f * nd9c(rng9c);
                    }
                }
                const void *cb_arg = (ep_base.bias_kind == FTQ_BIAS_NONE) ? nullptr : hb.data();
                const void *cgb_arg = (ep_base.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr : hgb.data();
                std::vector<float> y_cpu(size_t(M) * ld_y, 0.0f);
                CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv, tv_g, M, hx.data(), ptrdiff_t(ld_x * sizeof(float)),
                                                            cb_arg, cgb_arg, &ep_base, y_cpu.data(),
                                                            ptrdiff_t(ld_y * sizeof(float)), nullptr) == FTQ_OK, tag);

                float *dx = nullptr, *db = nullptr, *dgb = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&db, hb.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dgb, hgb.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dy, size_t(M) * ld_y * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(dgb, hgb.data(), hgb.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);

                const void *db_arg = (ep_base.bias_kind == FTQ_BIAS_NONE) ? nullptr : db;
                const void *dgb_arg = (ep_base.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr : dgb;
                CCHECK(run_epi(ctx, wt, wt_g, M, dx, ptrdiff_t(ld_x * sizeof(float)), db_arg, dgb_arg, &ep_base,
                               dy, ptrdiff_t(ld_y * sizeof(float)), prec_flags, stream) == FTQ_OK, tag);

                std::vector<float> y_gpu(size_t(M) * ld_y);
                CCHECK(cudaMemcpyAsync(y_gpu.data(), dy, y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);

                double e2 = 0.0, n2 = 0.0;
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t r = 0u; r < out_rows; ++r) {
                        const float a = y_cpu[size_t(m) * ld_y + r];
                        const float b = y_gpu[size_t(m) * ld_y + r];
                        CCHECK(std::isfinite(b), tag);
                        const double d = double(a) - double(b);
                        e2 += d * d;
                        n2 += double(a) * double(a);
                    }
                }
                const double rel = std::sqrt(e2 / std::max(n2, 1e-30));
                if (rel > tol_vs_cpu) {
                    std::fprintf(stderr, "FAIL %s: M=%u pf=%u rel_err=%.6e > tol=%.6e\n", tag, M, prec_flags, rel, tol_vs_cpu);
                    return 1;
                }
                cudaFree(dy); cudaFree(dgb); cudaFree(db); cudaFree(dx);
                return 0;
            };

            const uint32_t C = 256u, out_r = 160u;
            std::vector<float> hwu(size_t(out_r) * C), hwg(size_t(out_r) * C), hwp(size_t(2u * out_r) * C);
            for (float &v : hwu) v = nd9c(rng9c);
            for (float &v : hwg) v = 1.7f * nd9c(rng9c); /* distinct fine_delta vs up */
            for (size_t i = 0; i < hwp.size(); ++i) hwp[i] = nd9c(rng9c);

            const uint32_t pflags_list[2] = {FTQ_PREC_ALLOW_FP16, FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16};
            const uint32_t bias_kinds[3] = {FTQ_BIAS_NONE, FTQ_BIAS_BCAST, FTQ_BIAS_FULL};

            /* 4.0 bpw full matrix across batch sizes, rotations, packed/swapped/dual, and NONE/BCAST/FULL biases */
            for (uint32_t rot : {0u, FTQ_FLAG_ROT_IN_128}) {
                ftq::OwnedTensor tu, tg, tp; ftq_weight *cu = nullptr, *cg = nullptr, *cp = nullptr;
                if (bind_enc(hwu, out_r, C, 32u, rot, FTQ_LUT_INT8_1024, tu, &cu) != 0) return 1;
                if (bind_enc(hwg, out_r, C, 32u, rot, FTQ_LUT_INT8_1024, tg, &cg) != 0) return 1;
                if (bind_enc(hwp, 2u * out_r, C, 32u, rot, FTQ_LUT_INT8_1024, tp, &cp) != 0) return 1;
                const ftq_tensor tvu = tu.view(), tvg = tg.view(), tvp = tp.view();
                for (uint32_t pf : pflags_list) {
                    const double tol = (pf == FTQ_PREC_ALLOW_FP16) ? 5e-3 : 3e-2;
                    for (uint32_t M : {16u, 48u, 64u, 96u, 128u, 260u}) {
                        const uint32_t bk = bias_kinds[M % 3u];
                        const uint32_t gbk = bias_kinds[(M + 1u) % 3u];
                        ftq_epilogue ep{};
                        ftq_epilogue_init(&ep);
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.bias_kind = bk;
                        ep.gate_bias_kind = gbk;
                        if (check_glu_case(cu, cg, tvu, &tvg, M, out_r, C, ep, pf, tol, "9c-2 dual glu") != 0) return 1;
                        ep.flags = FTQ_EPI_PACKED_GATE_UP;
                        if (check_glu_case(cp, nullptr, tvp, nullptr, M, out_r, C, ep, pf, tol, "9c-2 packed glu") != 0) return 1;
                        ep.flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED;
                        ep.bias_kind = FTQ_BIAS_NONE;
                        ep.gate_bias_kind = FTQ_BIAS_NONE;
                        if (check_glu_case(cp, nullptr, tvp, nullptr, M, out_r, C, ep, pf, tol, "9c-2 packed swapped") != 0) return 1;
                    }
                }
                ftq_weight_destroy(cp); ftq_weight_destroy(cg); ftq_weight_destroy(cu);
            }

            /* Rate sweep at M = 64 and 128 */
            const uint32_t rates[] = {12u, 16u, 20u, 24u, 32u, 40u, 48u, 56u, 64u};
            for (uint32_t rq3 : rates) {
                const uint8_t lk = (rq3 >= 44u) ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024;
                for (uint32_t rot : {0u, FTQ_FLAG_ROT_IN_128}) {
                    ftq::OwnedTensor tu, tg, tp; ftq_weight *cu = nullptr, *cg = nullptr, *cp = nullptr;
                    if (bind_enc(hwu, out_r, C, rq3, rot, lk, tu, &cu) != 0) return 1;
                    if (bind_enc(hwg, out_r, C, rq3, rot, lk, tg, &cg) != 0) return 1;
                    if (bind_enc(hwp, 2u * out_r, C, rq3, rot, lk, tp, &cp) != 0) return 1;
                    const ftq_tensor tvu = tu.view(), tvg = tg.view(), tvp = tp.view();
                    for (uint32_t pf : pflags_list) {
                        const double tol = (pf == FTQ_PREC_ALLOW_FP16) ? 5e-3 : 3e-2;
                        for (uint32_t M : {64u, 128u}) {
                            ftq_epilogue ep{};
                            ftq_epilogue_init(&ep);
                            ep.glu_op = FTQ_GLU_SWIGLU;
                            ep.bias_kind = FTQ_BIAS_BCAST;
                            ep.gate_bias_kind = FTQ_BIAS_FULL;
                            if (check_glu_case(cu, cg, tvu, &tvg, M, out_r, C, ep, pf, tol, "9c-2 rate dual") != 0) return 1;
                            ep.flags = FTQ_EPI_PACKED_GATE_UP;
                            if (check_glu_case(cp, nullptr, tvp, nullptr, M, out_r, C, ep, pf, tol, "9c-2 rate packed") != 0) return 1;
                        }
                    }
                    ftq_weight_destroy(cp); ftq_weight_destroy(cg); ftq_weight_destroy(cu);
                }
            }

            /* Verify all 6 GLU ops at M=64 for W8A8 and FP16 */
            {
                ftq::OwnedTensor tp; ftq_weight *cp = nullptr;
                if (bind_enc(hwp, 2u * out_r, C, 32u, 0u, FTQ_LUT_INT8_1024, tp, &cp) != 0) return 1;
                const ftq_tensor tvp = tp.view();
                for (uint32_t op : {FTQ_GLU_SWIGLU, FTQ_GLU_GEGLU, FTQ_GLU_GEGLU_ERF,
                                    FTQ_GLU_SWIGLU_OAI, FTQ_GLU_SWIGLU_CLAMP, FTQ_GLU_SITU}) {
                    ftq_epilogue ep{};
                    ftq_epilogue_init(&ep);
                    ep.glu_op = op;
                    ep.flags = FTQ_EPI_PACKED_GATE_UP;
                    if (op == FTQ_GLU_SITU || op == FTQ_GLU_SWIGLU_OAI) {
                        ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
                        ep.glu_alpha = 1.5f;
                        ep.glu_limit = 4.0f;
                    } else if (op == FTQ_GLU_SWIGLU_CLAMP) {
                        ep.flags |= FTQ_EPI_CUSTOM_LIMIT;
                        ep.glu_limit = 4.0f;
                    }
                    ep.bias_kind = FTQ_BIAS_BCAST;
                    ep.gate_bias_kind = FTQ_BIAS_BCAST;
                    if (check_glu_case(cp, nullptr, tvp, nullptr, 64u, out_r, C, ep, FTQ_PREC_ALLOW_W8A8, 3e-2, "9c-2 all glu ops w8") != 0) return 1;
                    if (check_glu_case(cp, nullptr, tvp, nullptr, 64u, out_r, C, ep, FTQ_PREC_ALLOW_FP16, 5e-3, "9c-2 all glu ops f16") != 0) return 1;
                }
                ftq_weight_destroy(cp);
            }
            std::printf("[PASS] 9c-2. Fused dense prefill GLU vs CPU ref (W8A8/FP16, packed/swapped/dual, biases, rates, 6 GLU ops)\n");
        }
    }

    cudaStreamDestroy(stream);
    ftq_ctx_destroy(ctx);
    std::printf("[PASS] 9a. Stage 2 dense ftq_linear & epilogue verified\n");
    return 0;
}
