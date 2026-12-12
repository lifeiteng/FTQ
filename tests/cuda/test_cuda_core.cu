// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

#include <limits>

using namespace ftq_cuda_test;

static int run_cuda_basic_and_zero_copy() {

    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "cuda_create(0)");

    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");

    const uint32_t R = 17u, C = 19u, PR = 128u, PC = 128u, B = 4u;
    std::vector<float> W((size_t)R * C);
    for (size_t i = 0; i < W.size(); ++i)
        W[i] = 0.35f * std::sin((float)(i * 7 + 3)) + 0.15f * std::cos((float)(i * 13 + 1));

    ftq::ThreadPool pool(2);
    ftq_encode_opts eo{};
    ftq_encode_opts_init(&eo);
    eo.quality = FTQ_QUALITY_FAST;
    eo.fit_custom_lut = 1u;
    auto enc = ftq::encode_f32(W.data(), R, C, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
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

    ftq_cuda_tensor *ct_blob = nullptr;
    CCHECK(ftq_cuda_tensor_from_device_blob(ctx, blob.data(), d_blob_base + kBlobOff, blob_bytes, &ct_blob) == FTQ_OK,
           "ftq_cuda_tensor_from_device_blob");

    /* 2. Also test ftq_cuda_tensor_from_device_ptrs directly (vLLM / PyTorch path) */
    {
        ftq_cuda_device_spans sp{};
        const uint8_t *db = d_blob_base + kBlobOff;
        sp.d_payload = db + lay.payload_offset;     sp.payload_bytes = lay.payload_bytes;
        sp.d_scales = db + lay.scales_offset;       sp.scales_bytes = lay.scales_bytes;
        sp.d_lut = db + lay.lut_offset;             sp.lut_bytes = lay.lut_bytes;
        sp.d_signs_in = db + lay.signs_in_offset;   sp.signs_in_bytes = lay.signs_in_bytes;
        sp.d_signs_out = db + lay.signs_out_offset; sp.signs_out_bytes = lay.signs_out_bytes;
        ftq_cuda_tensor *ct_ptrs = nullptr;
        CCHECK(ftq_cuda_tensor_from_device_ptrs(ctx, &lay.fmt, &sp, &ct_ptrs) == FTQ_OK,
               "ftq_cuda_tensor_from_device_ptrs");
        std::vector<float> cpu_rot((size_t)R * C), gpu_rot((size_t)R * C);
        CCHECK(ftq_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)(C * sizeof(float)),
                              FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec");
        CCHECK(ftq_cuda_decode_f32(ctx, ct_ptrs, gpu_rot.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "cuda ptrs dec");
        CCHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
               "CUDA from_device_ptrs decode bit-identical to CPU");
        ftq_cuda_tensor_destroy(ct_ptrs);
    }

    /* 3. Also test variable-rate zero-copy wrap (mixed exact q3=16 + off-grid q3=32 via fine_delta=0.1f, not rate_q3=32) */
    {
        std::vector<float> Wv(32u * 32u);
        for (size_t i = 0; i < Wv.size(); ++i) Wv[i] = 0.25f * std::sin((float)(i * 5 + 2));
        uint16_t tile_row_rates_q3[2] = {16u, 32u};
        ftq_encode_opts vo{};
        ftq_encode_opts_init(&vo);
        vo.quality = FTQ_QUALITY_FAST;
        vo.row_rates_q3 = tile_row_rates_q3;
        auto enc_v = ftq::encode_f32(Wv.data(), 32u, 32u, 32u, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST,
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
        ftq_cuda_tensor *ct_v = nullptr;
        CCHECK(ftq_cuda_tensor_from_device_blob(ctx, vb.data(), d_vb, vb_sz, &ct_v) == FTQ_OK, "var from_device_blob");
        std::vector<int8_t> cq(32u * 32u), gq(32u * 32u);
        std::vector<float> cs(32u), gs(32u);
        CCHECK(ftq_dequant_i8(&tvv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq_i8");
        CCHECK(ftq_cuda_dequant_i8(ctx, ct_v, gq.data(), gs.data()) == FTQ_OK, "cuda var blob dq_i8");
        CCHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "CUDA var-rate blob dq_i8 bit-identical");
        ftq_cuda_tensor_destroy(ct_v);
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

    CCHECK(ftq_cuda_gemv_f16_device(ctx, ct_blob, d_x16, d_y16, stream) == FTQ_OK, "cuda gemv_f16_device");
    CCHECK(ftq_cuda_dequant_i8_device(ctx, ct_blob, d_q8_pad, (ptrdiff_t)PC, d_sc_pad, FTQ_DECODE_PADDED, stream) == FTQ_OK,
           "cuda dequant_i8_device PADDED");
    CCHECK(ftq_cuda_decode_f16_device(ctx, ct_blob, d_f16_unrot, (ptrdiff_t)(C * sizeof(uint16_t)),
                                      FTQ_DECODE_DEFAULT, stream) == FTQ_OK,
           "cuda decode_f16_device DEFAULT");
    CCHECK(ftq_cuda_decode_f16_device(ctx, ct_blob, d_f16_pad, (ptrdiff_t)(PC * sizeof(uint16_t)),
                                      FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, stream) == FTQ_OK,
           "cuda decode_f16_device KEEP_ROTATED|PADDED");
    CCHECK(ftq_cuda_fwht128_batch_f32_device(d_xrot_f32, B, PC, d_signs_in, 1, stream) == FTQ_OK,
           "cuda fwht128_batch_f32_device signed");
    CCHECK(ftq_cuda_fwht128_batch_f16_device(d_xrot_f16, B, PC, d_signs_in, 1, stream) == FTQ_OK,
           "cuda fwht128_batch_f16_device signed");
    CCHECK(ftq_cuda_fwht128_batch_f32_device(d_xnosign_f32, B, PC, nullptr, 1, stream) == FTQ_OK,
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
    CCHECK(ftq_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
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
    CCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)PC, cpu_sc.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
           "cpu dq_i8 PADDED");
    CCHECK(std::memcmp(cpu_q8.data(), h_q8_pad.data(), cpu_q8.size()) == 0,
           "CUDA dequant_i8_device PADDED bit-identical to CPU");
    for (uint32_t r = 0; r < PR; ++r)
        CCHECK(std::fabs(cpu_sc[r] - h_sc_pad[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])),
               "CUDA dequant_i8_device PADDED scales match CPU");

    /* Verify decode_f16_device (DEFAULT + KEEP_ROTATED|PADDED) */
    std::vector<uint16_t> cpu_f16_unrot((size_t)R * C), cpu_f16_pad((size_t)PR * PC);
    CCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_unrot.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
           "cpu dec f16 default");
    CCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_pad.data(), (ptrdiff_t)(PC * sizeof(uint16_t)),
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
    CCHECK(ftq_cuda_fwht128_batch_f32_device(d_yrot_f32, B, PR, d_signs_out, 0, stream) == FTQ_OK, "cuda iFWHT_out");
    CCHECK(cudaMemcpyAsync(h_yrot.data(), d_yrot_f32, h_yrot.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h yrot");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync yrot");

    std::vector<float> cpu_Y((size_t)B * R);
    CCHECK(ftq_gemm_f32(&tv, B, X.data(), (ptrdiff_t)(C * sizeof(float)),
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
    ftq_cuda_tensor_destroy(ct_blob);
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
                ftq_cuda_tensor *ctf = nullptr;
                CCHECK(ftq_cuda_tensor_create(ctx, &tv_fb, &ctf) == FTQ_OK, "fb w8a8 create");
                CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ctf) == 1, "encoded fb>=1 stays w8a8 eligible");
                ftq_cuda_tensor_destroy(ctf);
            }

            ftq_format fmt{};
            ftq_format_init(&fmt, R, C, 28u); /* nc=40, fb=1 */
            fmt.flags = FTQ_F_CUSTOM_LUT;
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

            ftq_cuda_tensor *ct_ovf = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct_ovf) == FTQ_OK, "real-ovf cuda create");
            CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct_ovf) == 0, "real-ovf must disable w8a8");

            const uint32_t B = 4u;
            std::vector<uint16_t> hx((size_t)B * C, f32_to_f16(0.0f)), hy((size_t)B * R, 0u);
            for (uint32_t m = 0; m < B; ++m) hx[size_t(m) * C + 2u] = f32_to_f16(1.0f);
            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "ovf malloc dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "ovf malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "ovf h2d");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_ovf, B, dx, 0, dy, 0, FTQ_GEMM_ALLOW_W8A8, stream) == FTQ_OK, "ovf w8a8 fallback");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "ovf d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "ovf sync");
            /* Exact value for row 0 col 2: 159 * (2.0f / 64.0f) = 4.96875 (clipped 127 would give 3.96875) */
            for (uint32_t m = 0; m < B; ++m) {
                float got = f16_to_f32(hy[size_t(m) * R + 0u]);
                CCHECK(std::fabs(got - 4.96875f) < 1e-2f, "real-ovf output avoids clipping");
            }
            cudaFree(dx);
            cudaFree(dy);
            ftq_cuda_tensor_destroy(ct_ovf);
        }

        /* 2) Edge activations in W8A8: zero row, NaN propagation, and high-magnitude ROT_IN (>65504 pre-FWHT) */
        {
            const uint32_t R = 16u, C = 128u, B = 4u;
            std::vector<float> W(R * C, 0.0f);
            for (uint32_t i = 0; i < R * C; ++i) W[i] = 1e-3f * nd_w(rng_w);
            auto enc = ftq::encode_f32(W.data(), R, C, 32u, FTQ_F_ROT_IN_128, FTQ_QUALITY_FAST,
                                       &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            const ftq_tensor tv = enc.view();
            ftq_cuda_tensor *ct = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "edge w8a8 create");
            CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct) == 1, "rot_in enc eligible");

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
            CCHECK(ftq_gemv_f32(&tv, xm2.data(), ref_m2.data(), nullptr) == FTQ_OK, "high-fwht ref");

            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "edge malloc dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "edge malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "edge h2d");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, B, dx, 0, dy, 0, FTQ_GEMM_ALLOW_W8A8, stream) == FTQ_OK, "edge w8a8");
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
            ftq_cuda_tensor_destroy(ct);
        }

        /* 3) Large fine_delta (>65504 normalized weight) must trigger fp16_mma_safe=false SIMT fallback */
        {
            const uint32_t R = 16u, C = 32u, B = 4u;
            ftq_format fmt{};
            ftq_format_init(&fmt, R, C, 28u); /* nc=40, fb=1 */
            fmt.flags = FTQ_F_CUSTOM_LUT;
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

            ftq_cuda_tensor *ct_fd = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct_fd) == FTQ_OK, "large delta create");
            std::vector<uint16_t> hx((size_t)B * C, f32_to_f16(1.0f)), hy((size_t)B * R, 0u);
            uint16_t *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, hx.size() * sizeof(uint16_t)) == cudaSuccess, "ld malloc dx");
            CCHECK(cudaMalloc(&dy, hy.size() * sizeof(uint16_t)) == cudaSuccess, "ld malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "ld h2d");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_fd, B, dx, 0, dy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_OK, "ld gemm_f16");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "ld d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "ld sync");
            /* All u=0 -> -80000 * 1e-4 = -8.0 per col * 32 cols = -256.0f */
            for (uint32_t m = 0; m < B; ++m) {
                float got = f16_to_f32(hy[size_t(m) * R + 0u]);
                CCHECK(std::isfinite(got) && std::fabs(got + 256.0f) < 1.0f, "large fine_delta fallback avoids Inf");
            }
            cudaFree(dx);
            cudaFree(dy);
            ftq_cuda_tensor_destroy(ct_fd);
        }
    }

    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 7b. CUDA zero-copy interop (from_device_blob@+256, from_device_ptrs, async stream gemv/dq_i8/dec_f16/fwht128_batch, rotated prefill GEMM) verified\n");
    return 0;
}


int ftq_test_cuda_core(void) {
    ftq::ThreadPool pool(4);
    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    /* 7. CUDA GPU bit-exact decode, dequant_i8 & GEMV 4-LUT matrix (including 17x19 nc=32 & off-grid fallback) */
    {
        ftq_cuda_ctx *cctx = nullptr;
        CHECK(ftq_cuda_create(0, &cctx) == FTQ_OK, "cuda_create");
        printf("[INFO] CUDA GPU: %s\n", ftq_cuda_device_name(cctx));
        const uint16_t crates[] = { 8, 16, 20, 24, 32, 40, 48, 64 };
        for (size_t ri_idx = 0; ri_idx < sizeof(crates) / sizeof(crates[0]); ++ri_idx) {
            uint16_t q3 = crates[ri_idx];
            uint8_t lk = (uint8_t)(ri_idx & 3u); /* truly cycles all 4 LUT kinds */
            uint32_t flg = (q3 == 20u) ? FTQ_F_ROT_IN_128 : (q3 == 24u ? FTQ_F_ROT_OUT_128 : ((q3 == 8u || q3 == 16u || q3 == 32u) ? 0u : FTQ_F_ROT_BOTH_128));
            uint32_t cR = (q3 == 8u) ? 50u : ((q3 == 16u || q3 == 32u) ? 17u : R);
            uint32_t cC = (q3 == 8u) ? 70u : ((q3 == 16u || q3 == 32u) ? 19u : C);
            auto enc = ftq::encode_f32(W.data(), cR, cC, q3, flg, FTQ_QUALITY_FAST, &pool, nullptr, lk);
            auto tv = enc.view();
            ftq_cuda_tensor *ct = nullptr;
            CHECK(ftq_cuda_tensor_create(cctx, &tv, &ct) == FTQ_OK, "cuda_tensor_create");

            std::vector<float> cpu_rot((size_t)cR * cC), gpu_rot((size_t)cR * cC);
            CHECK(ftq_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)cC * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec");
            CHECK(ftq_cuda_decode_f32(cctx, ct, gpu_rot.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "cuda dec");
            CHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
                  "CUDA KEEP_ROTATED decode bit-identical to CPU");

            std::vector<float> cpu_y(cR), gpu_y(cR);
            CHECK(ftq_gemv_f32(&tv, x.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
            CHECK(ftq_cuda_gemv_f32(cctx, ct, x.data(), gpu_y.data()) == FTQ_OK, "cuda gemv");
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
            CHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)cC, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8");
            CHECK(ftq_cuda_dequant_i8(cctx, ct, gpu_q8.data(), gpu_sc.data()) == FTQ_OK, "cuda dq_i8");
            CHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0, "CUDA dequant_i8 matches CPU bit-for-bit");
            for (uint32_t r = 0; r < cR; r++) CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])), "CUDA dequant_i8 scales match CPU");
            ftq_cuda_tensor_destroy(ct);
        }
        /* Off-grid fine_delta=0.1f INT8 LUT fallback parity on CUDA (Codex P1-2) */
        {
            auto enc = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            enc.fmt.fine_delta = 0.1f;
            auto tv = enc.view();
            ftq_cuda_tensor *ct = nullptr;
            CHECK(ftq_cuda_tensor_create(cctx, &tv, &ct) == FTQ_OK, "cuda offgrid tensor");
            std::vector<int8_t> cq(17 * 19), gq(17 * 19);
            std::vector<float> cs(17), gs(17);
            CHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), 19, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu offgrid dq_i8");
            CHECK(ftq_cuda_dequant_i8(cctx, ct, gq.data(), gs.data()) == FTQ_OK, "cuda offgrid dq_i8");
            for (int r = 0; r < 17; r++) CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "CUDA off-grid INT8 fallback scales match CPU");
            ftq_cuda_tensor_destroy(ct);
        }
        /* Mixed var-rate (tile-row 0 q3=16 eligible; tile-row 1 q3=32 off-grid via fine_delta=0.1f), fine_delta=4.0f grid overflow row absmax fallback, stale-error isolation & padded decode_f32 on CUDA */
        {
            uint16_t tile_row_rates_q3[2] = { 16u, 32u };
            ftq_encode_opts vo{}; ftq_encode_opts_init(&vo);
            vo.quality = FTQ_QUALITY_FAST; vo.row_rates_q3 = tile_row_rates_q3;
            auto enc = ftq::encode_f32(W.data(), 32, 32, 32, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST, &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc.row_meta[0].fine_delta = 0.0f; /* q3=16 exact INT8 grid */
            enc.row_meta[1].fine_delta = 0.1f; /* off-grid due to fine_delta=0.1f -> row absmax fallback on tile-row 1 */
            auto tv = enc.view();
            ftq_cuda_tensor *ct = nullptr;
            CHECK(ftq_cuda_tensor_create(cctx, &tv, &ct) == FTQ_OK, "cuda mixed var-rate tensor");
            std::vector<int8_t> cq(32 * 32), gq(32 * 32);
            std::vector<float> cs(32), gs(32);
            CHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu mixed var dq_i8");
            CHECK(ftq_cuda_dequant_i8(cctx, ct, gq.data(), gs.data()) == FTQ_OK, "cuda mixed var dq_i8");
            CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "CUDA mixed var-rate dequant_i8 bit-identical to CPU");
            for (int r = 0; r < 32; r++)
                CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "CUDA mixed var-rate scales match CPU");
            ftq_cuda_tensor_destroy(ct);

            /* fine_delta=4.0f exact-grid overflow row absmax fallback parity (CPU vs CUDA) */
            auto enc_grid_overflow = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            enc_grid_overflow.fmt.fine_delta = 4.0f;
            auto overflow_view = enc_grid_overflow.view();
            CHECK(ftq_cuda_tensor_create(cctx, &overflow_view, &ct) == FTQ_OK, "cuda grid overflow tensor");
            std::vector<int8_t> ccq(17 * 19), gcq(17 * 19);
            std::vector<float> ccs(17), gcs(17), cref(17 * 19);
            CHECK(ftq_decode_f32(&overflow_view, 0, 0, cref.data(), 19 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu grid overflow ref");
            CHECK(ftq_dequant_i8(&overflow_view, 0, 0, ccq.data(), 19, ccs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu grid overflow dq_i8");
            CHECK(ftq_cuda_dequant_i8(cctx, ct, gcq.data(), gcs.data()) == FTQ_OK, "cuda grid overflow dq_i8");
            CHECK(std::memcmp(ccq.data(), gcq.data(), ccq.size()) == 0, "CUDA fine_delta=4.0f grid overflow dequant_i8 matches CPU bit-for-bit");
            for (int r = 0; r < 17; r++) {
                CHECK(std::fabs(ccs[r] - gcs[r]) <= 1e-5f * (1.0f + std::fabs(ccs[r])), "CUDA fine_delta=4.0f scales match CPU");
                for (int c = 0; c < 19; c++) {
                    float approx = (float)gcq[r * 19 + c] * gcs[r];
                    CHECK(std::fabs(approx - cref[r * 19 + c]) <= gcs[r] * 0.55f + 1e-5f,
                          "CUDA fine_delta=4.0f row absmax fallback preserves full dynamic range");
                }
            }
            /* Stale host-thread CUDA error isolation: invalid device create must not poison subsequent valid ops */
            ftq_cuda_ctx *bad_ctx = nullptr;
            CHECK(ftq_cuda_create(9999, &bad_ctx) != FTQ_OK, "invalid cuda device rejected");
            std::vector<float> post_err(17 * 19);
            CHECK(ftq_cuda_decode_f32(cctx, ct, post_err.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK,
                  "CUDA decode succeeds despite prior stale CUDA error on calling thread");
            ftq_cuda_tensor_destroy(ct);

            auto enc_p = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
            auto tvp = enc_p.view();
            CHECK(ftq_cuda_tensor_create(cctx, &tvp, &ct) == FTQ_OK, "cuda padded dec tensor");
            std::vector<float> cpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> gpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
            CHECK(ftq_decode_f32(&tvp, 0, 0, cpu_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu padded dec");
            CHECK(ftq_cuda_decode_f32(cctx, ct, gpu_pad.data(),
                                      FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "cuda padded dec");
            for (float v : gpu_pad) CHECK(std::isfinite(v), "cuda padded decode fills all 32x32 elements");
            CHECK(std::memcmp(cpu_pad.data(), gpu_pad.data(), cpu_pad.size() * sizeof(float)) == 0,
                  "CUDA FTQ_DECODE_PADDED bit-identical to CPU");
            ftq_cuda_tensor_destroy(ct);
        }
        ftq_cuda_destroy(cctx);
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
        enc_mix.fmt.fine_delta = 1.5f;
        auto tv_mix = enc_mix.view();
        const ptrdiff_t stride_bytes = 40;
        std::vector<int8_t> q_mix((size_t)16u * stride_bytes, (int8_t)0x5A);
        std::vector<float> s_mix(16u, -1.0f);
        CHECK(ftq_dequant_i8(&tv_mix, 0, 0, q_mix.data(), stride_bytes, s_mix.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "mix cpu dq_i8");

        ftq_cuda_ctx *mix_cctx = nullptr;
        ftq_cuda_tensor *mix_ct = nullptr;
        CHECK(ftq_cuda_create(0, &mix_cctx) == FTQ_OK, "mix cuda_create");
        CHECK(ftq_cuda_tensor_create(mix_cctx, &tv_mix, &mix_ct) == FTQ_OK, "mix cuda_tensor_create");
        std::vector<int8_t> gq_mix(16u * 32u, (int8_t)0x5A);
        std::vector<float> gs_mix(16u, -1.0f);
        CHECK(ftq_cuda_dequant_i8(mix_cctx, mix_ct, gq_mix.data(), gs_mix.data()) == FTQ_OK, "mix cuda dq_i8");
        for (uint32_t r = 0; r < 16u; r++) {
            CHECK(std::fabs(s_mix[r] - gs_mix[r]) <= 1e-6f * (1.0f + std::fabs(s_mix[r])),
                  "CUDA single eligible tile-row mixed-overflow scales match CPU");
            CHECK(std::memcmp(q_mix.data() + (size_t)r * stride_bytes, gq_mix.data() + (size_t)r * 32u, 32u) == 0,
                  "CUDA single eligible tile-row mixed-overflow codes match CPU bit-for-bit");
        }
        ftq_cuda_tensor_destroy(mix_ct);

        enc_mix.fmt.fine_delta = 0.1f;
        auto tv_off = enc_mix.view();
        ftq_cuda_tensor *off_ct = nullptr;
        CHECK(ftq_cuda_tensor_create(mix_cctx, &tv_off, &off_ct) == FTQ_OK, "off cuda_tensor_create");
        std::vector<int8_t> gq_off(16u * 32u, (int8_t)0x5A);
        std::vector<float> gs_off(16u, -1.0f);
        CHECK(ftq_cuda_dequant_i8(mix_cctx, off_ct, gq_off.data(), gs_off.data()) == FTQ_OK, "off cuda dq_i8");
        CHECK(gs_off[2] == 0.0f, "CUDA off-grid zero row 2 scale == 0");
        for (uint32_t c = 0; c < 32u; c++)
            CHECK(gq_off[(size_t)2u * 32u + c] == 0, "CUDA off-grid zero row 2 codes == 0");
        ftq_cuda_tensor_destroy(off_ct);
        ftq_cuda_destroy(mix_cctx);
    }

    return run_cuda_basic_and_zero_copy();
}
