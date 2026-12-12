// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

int ftq_test_cuda_gemm_f32(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;

    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "s2 cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "s2 stream create");

    /* 9a. Dense ftq_cuda_gemm_f32_device: ABI/flag errors, >65504 pure-F32, 3-tier flags, strides */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        auto run_dense_f32 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t x_stride_b,
                                 ptrdiff_t y_stride_b, uint32_t flags, float x_scale,
                                 double tol, const char *tag) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = x_stride_b ? (x_stride_b / ptrdiff_t(sizeof(float))) : ptrdiff_t(C);
            const ptrdiff_t ld_y = y_stride_b ? (y_stride_b / ptrdiff_t(sizeof(float))) : ptrdiff_t(R);
            ftq_cuda_tensor *ct = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, tag);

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
                CCHECK(ftq_gemv_f32(&tv, xm.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, tag);
            }

            float *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, x_elems * sizeof(float)) == cudaSuccess, "d_f32 malloc dx");
            CCHECK(cudaMalloc(&dy, y_elems * sizeof(float)) == cudaSuccess, "d_f32 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "d_f32 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(float), stream) == cudaSuccess, "d_f32 zero dy");
            CCHECK(ftq_cuda_gemm_f32_device(ctx, ct, batch, dx, x_stride_b, dy, y_stride_b, flags, stream) == FTQ_OK, tag);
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
            ftq_cuda_tensor_destroy(ct);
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
            auto enc_rb = ftq::encode_f32(W_rb.data(), 128u, 128u, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                          &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc_fp16lut = ftq::encode_f32(W.data(), R, C, 44u, 0u, FTQ_QUALITY_FAST,
                                               &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);

            auto enc_rb_fp16 = ftq::encode_f32(W_rb.data(), 128u, 128u, 44u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                               &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);

            /* Error contract checks */
            {
                ftq_cuda_tensor *ct_err = nullptr;
                ftq_tensor tv_err = enc_u.view();
                CCHECK(ftq_cuda_tensor_create(ctx, &tv_err, &ct_err) == FTQ_OK, "err ct");
                float *dummy = nullptr;
                uint16_t *dummy16 = nullptr;
                CCHECK(cudaMalloc(&dummy, 256u * sizeof(float)) == cudaSuccess, "err malloc");
                dummy16 = reinterpret_cast<uint16_t *>(dummy);
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, 0, dummy, 0, FTQ_MOE_SKIP_MISSING, stream) == FTQ_E_UNSUPPORTED, "f32 dense skip_missing -> UNSUPPORTED");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_err, 2u, dummy16, 0, dummy16, 0, FTQ_MOE_SKIP_MISSING, stream) == FTQ_E_UNSUPPORTED, "f16 dense skip_missing -> UNSUPPORTED");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, 0, dummy, 0, (1u << 10), stream) == FTQ_E_UNSUPPORTED, "f32 unknown flag -> UNSUPPORTED");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, 3, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_ALIGNMENT, "f32 unaligned stride -> BAD_ALIGNMENT");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_err, 2u, dummy16, 1, dummy16, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_ALIGNMENT, "f16 unaligned stride -> BAD_ALIGNMENT");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, -4, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_INVALID_ARG, "f32 negative stride -> INVALID_ARG");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, ptrdiff_t((C - 1u) * sizeof(float)), dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_INVALID_ARG, "f32 short stride -> INVALID_ARG");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, UINT32_MAX, dummy, 0, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_SHAPE, "f32 max batch -> BAD_SHAPE");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, UINT32_MAX - 14u, dummy, 0, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_SHAPE, "f32 wrap batch -> BAD_SHAPE");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_err, UINT32_MAX - 14u, dummy16, 0, dummy16, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_SHAPE, "f16 wrap batch -> BAD_SHAPE");
                cudaFree(dummy);
                ftq_cuda_tensor_destroy(ct_err);
            }

            const ptrdiff_t xs_nt = ptrdiff_t((C + 3u) * sizeof(float));
            const ptrdiff_t ys_nt = ptrdiff_t((R + 5u) * sizeof(float));
            for (uint32_t B : {1u, 4u, 35u}) {
                if (run_dense_f32(enc_u.view(), B, xs_nt, ys_nt, FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, "dense f32 default >65504 unrot") != 0) return 1;
                if (run_dense_f32(enc_rb.view(), B, ptrdiff_t((128u + 3u) * sizeof(float)), ptrdiff_t((128u + 5u) * sizeof(float)),
                                  FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, "dense f32 default >65504 rot_both") != 0) return 1;
            }
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_FP16, 1.0f, 3e-3, "dense f32 allow_fp16") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 unrot 70000 allow_fp16") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_W8A8, 1.0f, 2e-2, "dense f32 allow_w8a8 int8") != 0) return 1;
            /* ALLOW_W8A8 WITHOUT ALLOW_FP16 on FP16-LUT tensor MUST fall back to pure-F32 (no Inf on >65504!) */
            if (run_dense_f32(enc_fp16lut.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_W8A8, 70000.0f, 1e-4, "dense f32 allow_w8a8->f32 fallback >65504") != 0) return 1;
            /* ALLOW_W8A8 | ALLOW_FP16 on FP16-LUT tensor falls back cleanly to FP16 MMA */
            if (run_dense_f32(enc_fp16lut.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 3e-3, "dense f32 w8a8|fp16->fp16 fallback") != 0) return 1;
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
                    CCHECK(ftq_gemv_f32(&tv, &hx[(size_t)m * ld_x], &ref[(size_t)m * O], nullptr) == FTQ_OK, tag);
                }
                ftq_cuda_tensor *ct = nullptr;
                CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, tag);
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct, B, dx, xs_c, dy, ys_c, flags, stream) == FTQ_OK, tag);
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
                ftq_cuda_tensor_destroy(ct);
                return 0;
            };
            if (run_coherent_f32(enc_rb.view(), FTQ_GEMM_ALLOW_FP16, 6000.0f, 3e-3, "dense f32 rot_both coherent 6000 allow_fp16") != 0) return 1;
            if (run_coherent_f32(enc_rb.view(), FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 rot_both coherent 70000 allow_fp16") != 0) return 1;
            if (run_coherent_f32(enc_rb.view(), FTQ_GEMM_ALLOW_W8A8, 6000.0f, 2e-2, "dense f32 rot_both coherent 6000 allow_w8a8") != 0) return 1;
            if (run_coherent_f32(enc_rb_fp16.view(), FTQ_GEMM_ALLOW_W8A8, 6000.0f, 1e-4, "dense f32 rot_both fp16lut allow_w8a8->f32") != 0) return 1;
            if (run_coherent_f32(enc_rb_fp16.view(), FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 6000.0f, 3e-3, "dense f32 rot_both fp16lut w8a8|fp16->fp16") != 0) return 1;
            /* Extreme +/-2^122 coherent input (unscaled butterfly sum 128 * 2^122 = Inf in F32) checked against double matmul */
            {
                std::vector<float> W_tiny(128u * 128u);
                for (size_t i = 0; i < W_tiny.size(); ++i) W_tiny[i] = 1e-4f * W_rb[i];
                auto enc_tiny = ftq::encode_f32(W_tiny.data(), 128u, 128u, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                                &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
                const ftq_tensor tv_t = enc_tiny.view();
                std::vector<float> wd(128u * 128u);
                CCHECK(ftq_decode_f32(&tv_t, 0, 0, wd.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode tiny");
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
                ftq_cuda_tensor *ct_ex = nullptr;
                CCHECK(ftq_cuda_tensor_create(ctx, &tv_t, &ct_ex) == FTQ_OK, "ct extreme");
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "dx extreme");
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "dy extreme");
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d extreme");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_ex, B_ex, dx, 0, dy, 0, FTQ_GEMM_ALLOW_FP16, stream) == FTQ_OK, "dense 2^122 allow_fp16");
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
                ftq_cuda_tensor_destroy(ct_ex);
            }
        }
    }


    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 9a. Stage 2 dense ftq_cuda_gemm_f32_device verified\n");
    return 0;
}
