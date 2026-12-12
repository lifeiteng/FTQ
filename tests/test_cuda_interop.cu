// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// End-to-end NVIDIA CUDA zero-copy & async cudaStream_t interop tests
// (validates the exact integration path used by llama.cpp / vLLM / PyTorch).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CCHECK(cond, msg)                                                                   \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

uint16_t f32_to_f16(float x) {
    __half h = __float2half_rn(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

int run_cuda_full_matrix_regressions();
int run_stage2_f32_and_moe_regressions();

} // namespace

int ftq_test_cuda_interop(void) {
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
    return run_cuda_full_matrix_regressions();
}

namespace {

struct SynthTensor {
    ftq_format fmt{};
    std::vector<uint8_t> payload;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> custom_lut;
    std::vector<ftq_row_meta> row_meta;
    const void *lut_ptr = nullptr;
    ftq_tensor view{};
};

SynthTensor make_synth_tensor(uint32_t R, uint32_t C, uint16_t rate_q3, uint8_t lut_kind,
                              float fine_delta_override, int custom_max_abs_i8, uint64_t seed) {
    SynthTensor out;
    ftq_format_init(&out.fmt, R, C, rate_q3);
    out.fmt.lut_kind = lut_kind;
    out.fmt.scale_kind = FTQ_SCALE_FP16;
    if (fine_delta_override > 0.0f) out.fmt.fine_delta = fine_delta_override;
    if (custom_max_abs_i8 >= 0) {
        out.fmt.flags |= FTQ_F_CUSTOM_LUT;
        out.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        out.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        out.fmt.lut_kind = FTQ_LUT_INT8_1024;
    }
    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&out.fmt, nullptr, &sz);
    out.payload.resize(sz.payload_bytes);
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ seed ^ (uint64_t(rate_q3) << 8) ^ lut_kind;
    for (size_t i = 0; i + 4 <= out.payload.size(); i += 4) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        uint32_t w = uint32_t((rng * 0x2545F4914F6CDD1DULL) >> 32);
        std::memcpy(out.payload.data() + i, &w, 4);
    }
    out.scales.resize(sz.scales_bytes);
    for (size_t i = 0; i + 2 <= out.scales.size(); i += 2) {
        float sc = 0.25f + 0.125f * float((i / 2u) % 7u);
        uint16_t h = f32_to_f16(sc);
        std::memcpy(out.scales.data() + i, &h, 2);
    }
    if (custom_max_abs_i8 >= 0) {
        out.custom_lut.resize(sz.lut_bytes);
        int8_t *lp = reinterpret_cast<int8_t *>(out.custom_lut.data());
        for (size_t i = 0; i < sz.lut_bytes; ++i) {
            lp[i] = int8_t((i * 19u + 3u) % uint32_t(custom_max_abs_i8 + 1));
        }
        out.lut_ptr = out.custom_lut.data();
    } else {
        out.lut_ptr = ftq_builtin_lut_resolve(out.fmt.lut_kind, out.fmt.lut_id, out.fmt.lut_version);
    }
    out.view.fmt = out.fmt;
    out.view.payload = out.payload.data();
    out.view.payload_bytes = out.payload.size();
    out.view.scales = out.scales.data();
    out.view.scales_bytes = out.scales.size();
    out.view.lut = out.lut_ptr;
    return out;
}

int verify_tensor_cuda_vs_cpu(ftq_cuda_ctx *ctx, const ftq_tensor &tv, cudaStream_t stream, bool check_padded_i8) {
    const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
    const uint32_t PR = ((R + 15u) / 16u) * 16u;
    const uint32_t PC = ((C + 15u) / 16u) * 16u;
    ftq_cuda_tensor *ct = nullptr;
    CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "reg cuda_tensor_create");

    /* 1. decode_f32 (KEEP_ROTATED exact bitwise parity for unrotated/stored) */
    std::vector<float> cpu_f32((size_t)R * C), gpu_f32((size_t)R * C);
    CCHECK(ftq_decode_f32(&tv, 0, 0, cpu_f32.data(), (ptrdiff_t)(C * sizeof(float)), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec f32");
    CCHECK(ftq_cuda_decode_f32(ctx, ct, gpu_f32.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "cuda dec f32");
    CCHECK(std::memcmp(cpu_f32.data(), gpu_f32.data(), cpu_f32.size() * sizeof(float)) == 0, "57-rate decode_f32 bitwise parity");

    /* 2. dequant_i8_device DEFAULT (odd stride = C) + optional PADDED */
    const ptrdiff_t stride_i8 = (ptrdiff_t)C;
    int8_t *d_q8 = nullptr;
    float *d_sc = nullptr;
    uint16_t *d_f16 = nullptr, *d_x16 = nullptr, *d_y16 = nullptr;
    const uint32_t max_rows = std::max(R, PR), max_cols = std::max(C, PC);
    CCHECK(cudaMalloc(&d_q8, (size_t)max_rows * max_cols) == cudaSuccess, "malloc d_q8");
    CCHECK(cudaMalloc(&d_sc, (size_t)max_rows * sizeof(float)) == cudaSuccess, "malloc d_sc");
    CCHECK(cudaMalloc(&d_f16, (size_t)R * C * sizeof(uint16_t)) == cudaSuccess, "malloc d_f16");
    CCHECK(cudaMalloc(&d_x16, (size_t)PC * sizeof(uint16_t)) == cudaSuccess, "malloc d_x16");
    CCHECK(cudaMalloc(&d_y16, (size_t)PR * sizeof(uint16_t)) == cudaSuccess, "malloc d_y16");

    std::vector<int8_t> cpu_q8((size_t)R * C), gpu_q8((size_t)R * C);
    std::vector<float> cpu_sc(R), gpu_sc(R);
    CCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), stride_i8, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8 def");
    CCHECK(ftq_cuda_dequant_i8_device(ctx, ct, d_q8, stride_i8, d_sc, FTQ_DECODE_DEFAULT, stream) == FTQ_OK, "cuda dq_i8 def");
    CCHECK(cudaMemcpyAsync(gpu_q8.data(), d_q8, gpu_q8.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h q8");
    CCHECK(cudaMemcpyAsync(gpu_sc.data(), d_sc, gpu_sc.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h sc");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync dq_i8 def");
    CCHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0, "57-rate dequant_i8 DEFAULT q8 bitwise parity");
    CCHECK(std::memcmp(cpu_sc.data(), gpu_sc.data(), cpu_sc.size() * sizeof(float)) == 0, "57-rate dequant_i8 DEFAULT scale bitwise parity");

    if (check_padded_i8) {
        std::vector<int8_t> cpq((size_t)PR * PC), gpq((size_t)PR * PC);
        std::vector<float> cps(PR), gps(PR);
        CCHECK(ftq_dequant_i8(&tv, 0, 0, cpq.data(), (ptrdiff_t)PC, cps.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu dq_i8 pad");
        CCHECK(ftq_cuda_dequant_i8_device(ctx, ct, d_q8, (ptrdiff_t)PC, d_sc, FTQ_DECODE_PADDED, stream) == FTQ_OK, "cuda dq_i8 pad");
        CCHECK(cudaMemcpyAsync(gpq.data(), d_q8, gpq.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h pad q8");
        CCHECK(cudaMemcpyAsync(gps.data(), d_sc, gps.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h pad sc");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync dq_i8 pad");
        CCHECK(std::memcmp(cpq.data(), gpq.data(), cpq.size()) == 0, "dequant_i8 PADDED q8 bitwise parity");
        CCHECK(std::memcmp(cps.data(), gps.data(), cps.size() * sizeof(float)) == 0, "dequant_i8 PADDED scale bitwise parity");
    }

    /* 3. decode_f16_device DEFAULT (odd stride = C * 2) */
    std::vector<uint16_t> cpu_f16((size_t)R * C), gpu_f16((size_t)R * C);
    CCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec f16");
    CCHECK(ftq_cuda_decode_f16_device(ctx, ct, d_f16, (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_KEEP_ROTATED, stream) == FTQ_OK, "cuda dec f16");
    CCHECK(cudaMemcpyAsync(gpu_f16.data(), d_f16, gpu_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync f16");
    CCHECK(std::memcmp(cpu_f16.data(), gpu_f16.data(), cpu_f16.size() * sizeof(uint16_t)) == 0, "57-rate decode_f16 bitwise parity");

    /* 4. gemv_f16_device + gemv_f32 vs CPU */
    std::vector<float> h_x(C), ref_y(R), gpu_y32(R);
    std::vector<uint16_t> h_x16(C), h_y16(R);
    for (uint32_t c = 0; c < C; ++c) {
        float v = 0.25f * std::sin(float(c * 5 + 1));
        h_x16[c] = f32_to_f16(v);
        h_x[c] = f16_to_f32(h_x16[c]);
    }
    CCHECK(ftq_gemv_f32(&tv, h_x.data(), ref_y.data(), nullptr) == FTQ_OK, "cpu gemv_f32");
    CCHECK(ftq_cuda_gemv_f32(ctx, ct, h_x.data(), gpu_y32.data()) == FTQ_OK, "cuda gemv_f32");
    for (uint32_t r = 0; r < R; ++r) {
        float tol = 2e-5f * (1.0f + std::fabs(ref_y[r]));
        CCHECK(std::fabs(ref_y[r] - gpu_y32[r]) <= tol, "57-rate gemv_f32 accuracy");
    }
    CCHECK(cudaMemcpyAsync(d_x16, h_x16.data(), C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d x16");
    CCHECK(ftq_cuda_gemv_f16_device(ctx, ct, d_x16, d_y16, stream) == FTQ_OK, "cuda gemv_f16_device");
    CCHECK(cudaMemcpyAsync(h_y16.data(), d_y16, R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h y16");
    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync gemv_f16");
    double err2 = 0.0, norm2 = 0.0;
    for (uint32_t r = 0; r < R; ++r) {
        double d = double(f16_to_f32(h_y16[r])) - double(ref_y[r]);
        err2 += d * d;
        norm2 += double(ref_y[r]) * double(ref_y[r]);
    }
    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "57-rate gemv_f16_device relative L2 parity");

    cudaFree(d_y16);
    cudaFree(d_x16);
    cudaFree(d_f16);
    cudaFree(d_sc);
    cudaFree(d_q8);
    ftq_cuda_tensor_destroy(ct);
    return 0;
}

int run_cuda_full_matrix_regressions() {
    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "reg cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "reg stream");

    const uint8_t lut_kinds[4] = {FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512};

    /* 1. All 57 rates x 4 LUT kinds on odd-tail unrotated shape 17x19 (plus aligned 32x64 on all 57 rates INT8_1024 + FP16_1024) */
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
        for (int lk_idx = 0; lk_idx < 4; ++lk_idx) {
            auto st17 = make_synth_tensor(17u, 19u, q3, lut_kinds[lk_idx], 0.0f, -1, 100u + lk_idx);
            if (verify_tensor_cuda_vs_cpu(ctx, st17.view, stream, true) != 0) return 1;
        }
        /* Aligned 32x64 (pc % 32 == 0) covers FullTile=true specializations: NC=32, NC=40 (FB=0..5), NC=0 FB=0, NC=0 FB>0 */
        for (int lk_idx = 0; lk_idx < 4; lk_idx += 2) {
            auto st32 = make_synth_tensor(32u, 64u, q3, lut_kinds[lk_idx], 0.0f, -1, 500u + lk_idx);
            if (verify_tensor_cuda_vs_cpu(ctx, st32.view, stream, false) != 0) return 1;
        }
    }

    /* 2. Odd shape 33x35 multi-tile-row & custom_safe_lut (grid_safe without overflow check) */
    {
        auto safe_custom = make_synth_tensor(33u, 35u, 48u, FTQ_LUT_INT8_1024, 0.0625f, 60, 777u);
        if (verify_tensor_cuda_vs_cpu(ctx, safe_custom.view, stream, true) != 0) return 1;
    }

    /* 3. F32 GEMV elementwise rounding regression (0x33800000 boundary across FullTile=true NC=32, NC=40, and FullTile=false) */
    {
        const uint16_t f32_rates[3] = {24u, 28u, 32u}; /* (nc=32,fb=1), (nc=40,fb=1), (nc=32,fb=2) */
        const uint32_t shapes[2][2] = {{16u, 32u}, {16u, 16u}};
        uint32_t delta_bits = 0x33800000u; /* 2^-24 */
        float tiny_delta = 0.0f;
        std::memcpy(&tiny_delta, &delta_bits, 4);
        for (int sh = 0; sh < 2; ++sh) {
            const uint32_t R = shapes[sh][0], C = shapes[sh][1];
            for (uint16_t q3 : f32_rates) {
                ftq_format fmt{};
                ftq_format_init(&fmt, R, C, q3);
                fmt.flags = FTQ_F_CUSTOM_LUT;
                fmt.lut_kind = FTQ_LUT_FP16_1024;
                fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt.scale_kind = FTQ_SCALE_FP32;
                fmt.fine_delta = tiny_delta;
                ftq_buffer_sizes sz{};
                ftq_encode_sizes(&fmt, nullptr, &sz);
                std::vector<uint8_t> payload(sz.payload_bytes, 0u);
                std::vector<float> scales(R, 1.0f);
                std::vector<uint16_t> lut(FTQ_LUT_FIB1024 * 2u, f32_to_f16(1.0f));
                ftq_tensor tv{};
                tv.fmt = fmt;
                tv.payload = payload.data();
                tv.payload_bytes = payload.size();
                tv.scales = scales.data();
                tv.scales_bytes = scales.size() * sizeof(float);
                tv.lut = lut.data();
                std::vector<float> X(C, 0.0f), cpu_y(R), gpu_y(R);
                X[0] = 2.0f;
                CCHECK(ftq_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "0x33800000 cpu gemv");
                ftq_cuda_tensor *ct = nullptr;
                CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "0x33800000 cuda create");
                CCHECK(ftq_cuda_gemv_f32(ctx, ct, X.data(), gpu_y.data()) == FTQ_OK, "0x33800000 cuda gemv");
                CCHECK(cpu_y[0] == gpu_y[0], "F32 GEMV 0x33800000 exact rounding parity (elementwise before fmaf)");
                ftq_cuda_tensor_destroy(ct);
            }
        }
    }

    /* 4. Padding-only overflow must NOT trigger row absmax fallback when logical [rows, cols] stays in [-127, 127] */
    {
        const uint32_t R = 16u, C = 17u, PC = 32u;
        ftq_format fmt{};
        ftq_format_init(&fmt, R, C, 28u); /* nc=40, fb=1 (eligible grid_may_overflow) */
        fmt.flags = FTQ_F_CUSTOM_LUT;
        fmt.lut_kind = FTQ_LUT_INT8_1024;
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        fmt.scale_kind = FTQ_SCALE_FP32;
        fmt.fine_delta = 1.0f; /* half_step = 32 */
        ftq_buffer_sizes sz{};
        ftq_encode_sizes(&fmt, nullptr, &sz);
        std::vector<uint8_t> payload(sz.payload_bytes, 0u);
        /* Fine plane for fb=1 starts at byte offset 80 (nc/2 * 4 = 20 * 4) inside each tile.
         * Tile 1 covers columns 16..31: set fine bit c=2..15 (cols 18..31 in padding) for row 0 to 1,
         * and custom LUT[idx(0)] = 127 so col 18..31 decodes to +127 + 32 = +159 (overflow in padding only!),
         * while col 0..17 has bit 0 (+127 - 32 = +95, no overflow in logical [0..16]!). */
        ftq_rate_spec sp28{};
        CCHECK(ftq_rate_info(28u, &sp28) == FTQ_OK && sp28.nc == 40u && sp28.fine_bits == 1u, "rate 28 spec");
        uint8_t *tile1_fine = payload.data() + sp28.tile_bytes + size_t(sp28.coarse_words) * 4u;
        uint16_t pad_bits = 0xFFFCu; /* cols 18..31 inside tile 1 */
        std::memcpy(tile1_fine, &pad_bits, 2);
        std::vector<int8_t> custom_lut(sz.lut_bytes, 127);
        std::vector<float> scales(R, 2.0f);
        ftq_tensor tv{};
        tv.fmt = fmt;
        tv.payload = payload.data();
        tv.payload_bytes = payload.size();
        tv.scales = scales.data();
        tv.scales_bytes = scales.size() * sizeof(float);
        tv.lut = custom_lut.data();

        std::vector<float> pad_dec((size_t)R * PC);
        CCHECK(ftq_decode_f32(&tv, 0, 0, pad_dec.data(), (ptrdiff_t)PC * sizeof(float), FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "pad-ovf decode padded");
        for (uint32_t c = 0; c < C; ++c) {
            CCHECK(std::fabs(pad_dec[c] * 32.0f - 95.0f) < 1e-4f, "logical col stays at +95");
        }
        CCHECK(std::fabs(pad_dec[18] * 32.0f - 159.0f) < 1e-4f, "padding col 18 must decode to +159");

        std::vector<int8_t> cpu_q8_def((size_t)R * C), gpu_q8_def((size_t)R * C);
        std::vector<float> cpu_sc_def(R), gpu_sc_def(R);
        CCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8_def.data(), (ptrdiff_t)C, cpu_sc_def.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "pad-ovf cpu def");
        CCHECK(std::fabs(cpu_sc_def[0] - (2.0f / 64.0f)) < 1e-7f, "pad-only overflow preserves stored/64 scale");

        ftq_cuda_tensor *ct = nullptr;
        CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "pad-ovf cuda create");
        CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct) == 1, "pad-only overflow remains w8a8 eligible");
        int8_t *d_q8 = nullptr;
        float *d_sc = nullptr;
        CCHECK(cudaMalloc(&d_q8, (size_t)R * PC) == cudaSuccess, "pad-ovf malloc q8");
        CCHECK(cudaMalloc(&d_sc, (size_t)R * sizeof(float)) == cudaSuccess, "pad-ovf malloc sc");
        CCHECK(ftq_cuda_dequant_i8_device(ctx, ct, d_q8, (ptrdiff_t)C, d_sc, FTQ_DECODE_DEFAULT, stream) == FTQ_OK, "pad-ovf cuda def");
        CCHECK(cudaMemcpyAsync(gpu_q8_def.data(), d_q8, gpu_q8_def.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h q8");
        CCHECK(cudaMemcpyAsync(gpu_sc_def.data(), d_sc, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h sc");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "pad-ovf sync");
        CCHECK(std::memcmp(cpu_q8_def.data(), gpu_q8_def.data(), cpu_q8_def.size()) == 0, "pad-ovf DEFAULT q8 parity");
        CCHECK(std::memcmp(cpu_sc_def.data(), gpu_sc_def.data(), R * sizeof(float)) == 0, "pad-ovf DEFAULT scale stays exact stored/64");

        /* Under PADDED, padding cols are included so absmax fallback triggers equally on CPU and CUDA */
        std::vector<int8_t> cpu_q8_pad((size_t)R * PC), gpu_q8_pad((size_t)R * PC);
        std::vector<float> cpu_sc_pad(R), gpu_sc_pad(R);
        CCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8_pad.data(), (ptrdiff_t)PC, cpu_sc_pad.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "pad-ovf cpu pad");
        CCHECK(ftq_cuda_dequant_i8_device(ctx, ct, d_q8, (ptrdiff_t)PC, d_sc, FTQ_DECODE_PADDED, stream) == FTQ_OK, "pad-ovf cuda pad");
        CCHECK(cudaMemcpyAsync(gpu_q8_pad.data(), d_q8, gpu_q8_pad.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h pad q8");
        CCHECK(cudaMemcpyAsync(gpu_sc_pad.data(), d_sc, R * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "pad-ovf d2h pad sc");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "pad-ovf sync pad");
        CCHECK(std::memcmp(cpu_q8_pad.data(), gpu_q8_pad.data(), cpu_q8_pad.size()) == 0, "pad-ovf PADDED q8 parity");
        CCHECK(std::memcmp(cpu_sc_pad.data(), gpu_sc_pad.data(), R * sizeof(float)) == 0, "pad-ovf PADDED scale parity");

        cudaFree(d_sc);
        cudaFree(d_q8);
        ftq_cuda_tensor_destroy(ct);
    }

    /* 5. Mixed var-rate (grid_safe + grid_may_overflow + off_grid) + multi-stream concurrent dequant_i8_device */
    {
        const uint32_t R = 48u, C = 49u, PC = 64u; /* PR=48, 3 tile rows, odd cols=49 */
        const uint16_t rates_q3[3] = {16u, 40u, 32u};
        ftq_format fmt{};
        ftq_format_init(&fmt, R, C, 32u);
        fmt.flags = FTQ_F_VAR_RATE;
        fmt.lut_kind = FTQ_LUT_INT8_1024;
        fmt.scale_kind = FTQ_SCALE_FP32;
        std::vector<ftq_row_meta> rm(3);
        uint64_t off = 0;
        const uint32_t tpr = PC / 16u;
        for (int tr = 0; tr < 3; ++tr) {
            ftq_rate_spec sp{};
            ftq_rate_info(rates_q3[tr], &sp);
            rm[tr].rate_q3 = rates_q3[tr];
            rm[tr].fine_delta = (tr == 0) ? 0.0f : ((tr == 1) ? 1.0f : 0.1f); /* safe / may_ovf / off_grid */
            rm[tr].byte_offset = off;
            off += uint64_t(tpr) * sp.tile_bytes;
        }
        std::vector<uint8_t> payload(off, 0u);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        for (size_t i = 0; i + 4 <= payload.size(); i += 4) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint32_t w = uint32_t((rng * 0x2545F4914F6CDD1DULL) >> 32);
            std::memcpy(payload.data() + i, &w, 4);
        }
        std::vector<float> scales(R, 1.5f);
        scales[35] = 0.0f; /* zero row in off_grid tile row */
        ftq_tensor tv{};
        tv.fmt = fmt;
        tv.payload = payload.data();
        tv.payload_bytes = payload.size();
        tv.scales = scales.data();
        tv.scales_bytes = scales.size() * sizeof(float);
        tv.row_meta = rm.data();
        tv.lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);

        std::vector<int8_t> cpu_q8((size_t)R * C), gq0((size_t)R * C), gq1((size_t)R * C);
        std::vector<float> cpu_sc(R), gs0(R), gs1(R);
        CCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)C, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "mixed cpu dq_i8");

        ftq_cuda_tensor *ct0 = nullptr, *ct1 = nullptr;
        CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct0) == FTQ_OK, "mixed cuda create 0");
        CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct1) == FTQ_OK, "mixed cuda create 1");
        cudaStream_t s0 = nullptr, s1 = nullptr;
        CCHECK(cudaStreamCreate(&s0) == cudaSuccess && cudaStreamCreate(&s1) == cudaSuccess, "create 2 streams");
        int8_t *dq0 = nullptr, *dq1 = nullptr;
        float *ds0 = nullptr, *ds1 = nullptr;
        CCHECK(cudaMalloc(&dq0, (size_t)R * C) == cudaSuccess && cudaMalloc(&dq1, (size_t)R * C) == cudaSuccess, "malloc 2 q8");
        CCHECK(cudaMalloc(&ds0, (size_t)R * sizeof(float)) == cudaSuccess && cudaMalloc(&ds1, (size_t)R * sizeof(float)) == cudaSuccess, "malloc 2 sc");

        for (int it = 0; it < 4; ++it) {
            CCHECK(ftq_cuda_dequant_i8_device(ctx, ct0, dq0, (ptrdiff_t)C, ds0, FTQ_DECODE_DEFAULT, s0) == FTQ_OK, "s0 dq_i8");
            CCHECK(ftq_cuda_dequant_i8_device(ctx, ct1, dq1, (ptrdiff_t)C, ds1, FTQ_DECODE_DEFAULT, s1) == FTQ_OK, "s1 dq_i8");
        }
        CCHECK(cudaMemcpyAsync(gq0.data(), dq0, gq0.size(), cudaMemcpyDeviceToHost, s0) == cudaSuccess, "d2h s0 q8");
        CCHECK(cudaMemcpyAsync(gs0.data(), ds0, R * sizeof(float), cudaMemcpyDeviceToHost, s0) == cudaSuccess, "d2h s0 sc");
        CCHECK(cudaMemcpyAsync(gq1.data(), dq1, gq1.size(), cudaMemcpyDeviceToHost, s1) == cudaSuccess, "d2h s1 q8");
        CCHECK(cudaMemcpyAsync(gs1.data(), ds1, R * sizeof(float), cudaMemcpyDeviceToHost, s1) == cudaSuccess, "d2h s1 sc");
        CCHECK(cudaStreamSynchronize(s0) == cudaSuccess && cudaStreamSynchronize(s1) == cudaSuccess, "sync s0 s1");
        CCHECK(std::memcmp(cpu_q8.data(), gq0.data(), cpu_q8.size()) == 0, "mixed var-rate s0 q8 parity");
        CCHECK(std::memcmp(cpu_sc.data(), gs0.data(), R * sizeof(float)) == 0, "mixed var-rate s0 sc parity");
        CCHECK(std::memcmp(cpu_q8.data(), gq1.data(), cpu_q8.size()) == 0, "mixed var-rate s1 q8 parity");
        CCHECK(std::memcmp(cpu_sc.data(), gs1.data(), R * sizeof(float)) == 0, "mixed var-rate s1 sc parity");

        cudaFree(ds1); cudaFree(ds0); cudaFree(dq1); cudaFree(dq0);
        cudaStreamDestroy(s1); cudaStreamDestroy(s0);
        ftq_cuda_tensor_destroy(ct1); ftq_cuda_tensor_destroy(ct0);
    }

    /* 6. Fused rotated FP16 GEMV parity (ROT_IN, ROT_OUT, ROT_BOTH, odd 17x19, and x==y overlap) */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;
        struct RotCase { uint32_t R, C, flags; bool test_overlap; };
        const RotCase cases[] = {
            {256u, 256u, 0u,                true},
            {256u, 256u, FTQ_F_ROT_IN_128,  true},
            {256u, 256u, FTQ_F_ROT_OUT_128, true},
            {256u, 256u, FTQ_F_ROT_BOTH_128,true},
            {17u,  19u,  FTQ_F_ROT_IN_128,  false},
            {17u,  19u,  FTQ_F_ROT_OUT_128, false},
            {17u,  19u,  FTQ_F_ROT_BOTH_128,false},
        };
        for (const auto &rc : cases) {
            std::vector<float> W((size_t)rc.R * rc.C);
            for (size_t i = 0; i < W.size(); ++i)
                W[i] = 0.35f * std::sin(float(i * 7 + 3)) + 0.15f * std::cos(float(i * 13 + 1));
            auto enc = ftq::encode_f32(W.data(), rc.R, rc.C, 32u, rc.flags, FTQ_QUALITY_FAST,
                                       &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            auto tv = enc.view();
            std::vector<uint16_t> hx(rc.C), hy(rc.R);
            std::vector<float> hx32(rc.C), ref_y(rc.R);
            for (uint32_t c = 0; c < rc.C; ++c) {
                hx[c] = f32_to_f16(0.25f * std::sin(float(c * 5 + 1)) + 0.05f * std::cos(float(c * 3)));
                hx32[c] = f16_to_f32(hx[c]);
            }
            CCHECK(ftq_gemv_f32(&tv, hx32.data(), ref_y.data(), nullptr) == FTQ_OK, "rot gemv cpu");

            ftq_cuda_tensor *ct = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "rot gemv cuda create");
            uint16_t *dx = nullptr, *dy = nullptr;
            const uint32_t max_rc = std::max(rc.R, rc.C);
            CCHECK(cudaMalloc(&dx, (size_t)max_rc * sizeof(uint16_t)) == cudaSuccess, "rot malloc dx");
            CCHECK(cudaMalloc(&dy, (size_t)max_rc * sizeof(uint16_t)) == cudaSuccess, "rot malloc dy");

            /* Out-of-place */
            CCHECK(cudaMemcpyAsync(dx, hx.data(), rc.C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot h2d");
            CCHECK(ftq_cuda_gemv_f16_device(ctx, ct, dx, dy, stream) == FTQ_OK, "rot gemv_f16 oop");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, rc.R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot d2h oop");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot sync oop");
            double err2 = 0.0, norm2 = 0.0;
            for (uint32_t r = 0; r < rc.R; ++r) {
                double d = double(f16_to_f32(hy[r])) - double(ref_y[r]);
                err2 += d * d;
                norm2 += double(ref_y[r]) * double(ref_y[r]);
            }
            CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "rot gemv_f16 oop relative L2 parity");

            /* In-place overlap (x == y) */
            if (rc.test_overlap) {
                CCHECK(cudaMemcpyAsync(dx, hx.data(), rc.C * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot h2d ip");
                CCHECK(ftq_cuda_gemv_f16_device(ctx, ct, dx, dx, stream) == FTQ_OK, "rot gemv_f16 inplace");
                CCHECK(cudaMemcpyAsync(hy.data(), dx, rc.R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot d2h ip");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot sync ip");
                double ip_err2 = 0.0;
                for (uint32_t r = 0; r < rc.R; ++r) {
                    double d = double(f16_to_f32(hy[r])) - double(ref_y[r]);
                    ip_err2 += d * d;
                }
                CCHECK(std::sqrt(ip_err2 / (norm2 + 1e-12)) < 3e-3, "rot gemv_f16 inplace relative L2 parity");
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_cuda_tensor_destroy(ct);
        }
    }

    /* 7. Phase-3 ftq_cuda_gemm_f16_device parity (batches, rates, strides, rotations, overlap, var-rate) */
    {
        auto verify_gemm_f16 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t ld_x_arg,
                                   ptrdiff_t ld_y_arg, bool check_overlap) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = ld_x_arg ? ld_x_arg : ptrdiff_t(C);
            const ptrdiff_t ld_y = ld_y_arg ? ld_y_arg : ptrdiff_t(R);
            ftq_cuda_tensor *ct = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "gemm_f16 cuda create");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, 0u, nullptr, 0, nullptr, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_OK, "gemm_f16 batch=0");

            const size_t x_elems = (batch ? (size_t(batch - 1u) * size_t(ld_x) + C) : 1u);
            const size_t y_elems = (batch ? (size_t(batch - 1u) * size_t(ld_y) + R) : 1u);
            std::vector<uint16_t> hx(x_elems, 0x7E00u), hy(y_elems, 0u);
            std::vector<float> ref_y((size_t)batch * R);
            for (uint32_t m = 0; m < batch; ++m) {
                std::vector<float> xm32(C);
                for (uint32_t c = 0; c < C; ++c) {
                    float v = 0.25f * std::sin(float(c * 5u + m * 11u + 1u)) +
                              0.05f * std::cos(float(c * 3u + m * 7u));
                    hx[size_t(m) * size_t(ld_x) + c] = f32_to_f16(v);
                    xm32[c] = f16_to_f32(hx[size_t(m) * size_t(ld_x) + c]);
                }
                CCHECK(ftq_gemv_f32(&tv, xm32.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, "gemm_f16 cpu row");
            }

            uint16_t *dx = nullptr, *dy = nullptr;
            const size_t max_elems = std::max(x_elems, y_elems);
            CCHECK(cudaMalloc(&dx, max_elems * sizeof(uint16_t)) == cudaSuccess, "gemm_f16 malloc dx");
            CCHECK(cudaMalloc(&dy, max_elems * sizeof(uint16_t)) == cudaSuccess, "gemm_f16 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "gemm_f16 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(uint16_t), stream) == cudaSuccess, "gemm_f16 zero dy");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, batch, dx, ld_x_arg * ptrdiff_t(sizeof(uint16_t)), dy, ld_y_arg * ptrdiff_t(sizeof(uint16_t)), FTQ_GEMM_DEFAULT, stream) == FTQ_OK, "gemm_f16 oop");
            CCHECK(cudaMemcpyAsync(hy.data(), dy, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "gemm_f16 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gemm_f16 sync");

            for (uint32_t m = 0; m < batch; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    double d = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r])) - double(ref_y[size_t(m) * R + r]);
                    err2 += d * d;
                    double rv = double(ref_y[size_t(m) * R + r]);
                    norm2 += rv * rv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "gemm_f16 oop per-row L2 parity");
            }

            if (check_overlap && ld_x == ld_y && C == R) {
                CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "gemm_f16 h2d ip");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, batch, dx, ld_x_arg * ptrdiff_t(sizeof(uint16_t)), dx, ld_y_arg * ptrdiff_t(sizeof(uint16_t)), FTQ_GEMM_DEFAULT, stream) == FTQ_OK, "gemm_f16 inplace");
                CCHECK(cudaMemcpyAsync(hy.data(), dx, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "gemm_f16 d2h ip");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gemm_f16 sync ip");
                for (uint32_t m = 0; m < batch; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        double d = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r])) - double(ref_y[size_t(m) * R + r]);
                        err2 += d * d;
                        double rv = double(ref_y[size_t(m) * R + r]);
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "gemm_f16 inplace per-row L2 parity");
                }
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_cuda_tensor_destroy(ct);
            return 0;
        };

        const uint16_t gemm_rates[] = {16u, 22u, 32u, 40u, 44u, 48u, 56u};
        const uint32_t batches[] = {1u, 2u, 3u, 4u, 5u, 8u, 9u, 16u, 19u, 32u, 35u};
        for (uint16_t q3 : gemm_rates) {
            for (int lk_idx = 0; lk_idx < 4; lk_idx += 2) {
                auto st = make_synth_tensor(256u, 256u, q3, lut_kinds[lk_idx], 0.0f, -1, 900u + q3 + lk_idx);
                for (uint32_t bm : batches) {
                    if (bm == 5u || bm == 16u || bm == 32u || bm == 35u || q3 == 32u) {
                        if (verify_gemm_f16(st.view, bm, 0, 0, bm == 5u) != 0) return 1;
                    }
                }
                if (q3 == 32u || q3 == 44u) {
                    if (verify_gemm_f16(st.view, 5u, 256 + 7, 256 + 5, false) != 0) return 1;
                    if (verify_gemm_f16(st.view, 16u, 256 + 8, 256 + 8, false) != 0) return 1;
                }
            }
        }

        /* Rotations on aligned 256x256 and odd 17x19 */
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;
        const uint32_t rot_flags[] = {FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
        for (uint32_t fl : rot_flags) {
            for (auto shp : std::vector<std::pair<uint32_t, uint32_t>>{{256u, 256u}, {17u, 19u}}) {
                std::vector<float> W((size_t)shp.first * shp.second);
                for (size_t i = 0; i < W.size(); ++i)
                    W[i] = 0.35f * std::sin(float(i * 7 + 3)) + 0.15f * std::cos(float(i * 13 + 1));
                auto enc = ftq::encode_f32(W.data(), shp.first, shp.second, 32u, fl, FTQ_QUALITY_FAST,
                                           &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                if (verify_gemm_f16(enc.view(), 5u, 0, 0, shp.first == 256u) != 0) return 1;
                if (shp.first == 256u) {
                    if (verify_gemm_f16(enc.view(), 16u, 0, 0, false) != 0) return 1;
                    if (verify_gemm_f16(enc.view(), 5u, 256 + 7, 256 + 5, false) != 0) return 1;
                }
            }
        }

        /* Mixed var-rate 48x49 with batch=5 */
        {
            const uint32_t R = 48u, C = 49u, PC = 64u;
            const uint16_t rates_q3[3] = {16u, 40u, 32u};
            ftq_format fmt{};
            ftq_format_init(&fmt, R, C, 32u);
            fmt.flags = FTQ_F_VAR_RATE;
            fmt.lut_kind = FTQ_LUT_INT8_1024;
            fmt.scale_kind = FTQ_SCALE_FP16;
            std::vector<ftq_row_meta> rm(3);
            uint64_t off = 0;
            for (int tr = 0; tr < 3; ++tr) {
                ftq_rate_spec sp{};
                ftq_rate_info(rates_q3[tr], &sp);
                rm[tr].rate_q3 = rates_q3[tr];
                rm[tr].fine_delta = sp.default_delta;
                rm[tr].byte_offset = off;
                off += uint64_t(PC / 16u) * sp.tile_bytes;
            }
            std::vector<uint8_t> payload(off, 0x3Au);
            std::vector<uint16_t> scales(R, f32_to_f16(1.25f));
            ftq_tensor tv{};
            tv.fmt = fmt;
            tv.payload = payload.data();
            tv.payload_bytes = payload.size();
            tv.scales = scales.data();
            tv.scales_bytes = scales.size() * sizeof(uint16_t);
            tv.row_meta = rm.data();
            tv.lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
            if (verify_gemm_f16(tv, 5u, 0, 0, false) != 0) return 1;
        }
    }

    /* 7d. Phase-3b ftq_cuda_gemm_f16_device (FTQ_GEMM_ALLOW_W8A8) parity (eligibility, exact i8-grid x, odd tiles, rotations, fallback) */
    {
        auto verify_w8a8 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t ld_x_arg,
                               ptrdiff_t ld_y_arg, bool check_overlap, bool exact_grid_x,
                               double tol, bool use_blob, const char *tag) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = ld_x_arg ? ld_x_arg : ptrdiff_t(C);
            const ptrdiff_t ld_y = ld_y_arg ? ld_y_arg : ptrdiff_t(R);

            ftq_cuda_tensor *ct = nullptr;
            uint8_t *d_blob = nullptr;
            std::vector<uint8_t> h_blob;
            if (use_blob) {
                uint64_t bsz = 0;
                CCHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "w8a8 blob_size");
                h_blob.resize(bsz);
                CCHECK(ftq_blob_write(&tv, h_blob.data(), bsz, &bsz) == FTQ_OK, "w8a8 blob_write");
                CCHECK(cudaMalloc(&d_blob, bsz + 256u) == cudaSuccess, "w8a8 malloc blob");
                CCHECK(cudaMemcpyAsync(d_blob + 128u, h_blob.data(), bsz, cudaMemcpyHostToDevice, stream) == cudaSuccess, "w8a8 h2d blob");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "w8a8 sync blob");
                CCHECK(ftq_cuda_tensor_from_device_blob(ctx, h_blob.data(), d_blob + 128u, bsz, &ct) == FTQ_OK, "w8a8 from_device_blob");
            } else {
                CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "w8a8 cuda create");
            }

            const bool expect_elig =
                (tv.fmt.lut_kind == FTQ_LUT_INT8_1024 || tv.fmt.lut_kind == FTQ_LUT_INT8_512) &&
                std::fabs(tv.fmt.fine_delta - 0.1f) > 1e-4f;
            if (expect_elig && !(tv.fmt.flags & FTQ_F_VAR_RATE)) {
                CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct) == 1, tag);
            }

            const size_t x_elems = (batch ? (size_t(batch - 1u) * size_t(ld_x) + C) : 1u);
            const size_t y_elems = (batch ? (size_t(batch - 1u) * size_t(ld_y) + R) : 1u);
            std::vector<uint16_t> hx(x_elems, 0x7E00u), hy(y_elems, 0u);
            std::vector<float> ref_y((size_t)batch * R), ref_q_y((size_t)batch * R);
            std::mt19937 rng_x(20261212u + batch + R * 17u);
            std::normal_distribution<float> nd_x(0.0f, 1.0f);
            static const float kGridVals[7] = {-127.0f / 64.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 127.0f / 64.0f};
            for (uint32_t m = 0; m < batch; ++m) {
                std::vector<float> xm32(C), xq32(C);
                float mx = 0.0f;
                for (uint32_t c = 0; c < C; ++c) {
                    float v = 0.0f;
                    if (exact_grid_x) {
                        if (c == 0u) v = 127.0f / 64.0f;
                        else if (c == 1u) v = -127.0f / 64.0f;
                        else v = kGridVals[(c * 13u + m * 5u + 3u) % 7u];
                    } else {
                        v = nd_x(rng_x);
                    }
                    hx[size_t(m) * size_t(ld_x) + c] = f32_to_f16(v);
                    xm32[c] = f16_to_f32(hx[size_t(m) * size_t(ld_x) + c]);
                    mx = std::max(mx, std::fabs(xm32[c]));
                }
                CCHECK(ftq_gemv_f32(&tv, xm32.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, "w8a8 cpu row");
                float sc = mx / 127.0f;
                float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                for (uint32_t c = 0; c < C; ++c) {
                    long q = std::lrintf(xm32[c] * inv);
                    q = std::max(-127l, std::min(127l, q));
                    xq32[c] = float(q) * sc;
                }
                CCHECK(ftq_gemv_f32(&tv, xq32.data(), ref_q_y.data() + size_t(m) * R, nullptr) == FTQ_OK, "w8a8 cpu qrow");
            }

            uint16_t *dx = nullptr, *dy = nullptr;
            const size_t max_elems = std::max(x_elems, y_elems);
            CCHECK(cudaMalloc(&dx, max_elems * sizeof(uint16_t)) == cudaSuccess, "w8a8 malloc dx");
            CCHECK(cudaMalloc(&dy, max_elems * sizeof(uint16_t)) == cudaSuccess, "w8a8 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "w8a8 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(uint16_t), stream) == cudaSuccess, "w8a8 zero dy");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, batch, dx, ld_x_arg * ptrdiff_t(sizeof(uint16_t)), dy, ld_y_arg * ptrdiff_t(sizeof(uint16_t)), FTQ_GEMM_ALLOW_W8A8, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(hy.data(), dy, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "w8a8 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "w8a8 sync");

            for (uint32_t m = 0; m < batch; ++m) {
                double err2 = 0.0, norm2 = 0.0, qerr2 = 0.0, qnorm2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    double gv = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r]));
                    double rv = double(ref_y[size_t(m) * R + r]);
                    double rqv = double(ref_q_y[size_t(m) * R + r]);
                    err2 += (gv - rv) * (gv - rv);
                    norm2 += rv * rv;
                    qerr2 += (gv - rqv) * (gv - rqv);
                    qnorm2 += rqv * rqv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
                if ((tv.fmt.flags & FTQ_F_ROT_IN_128) == 0u && !(tv.fmt.flags & FTQ_F_VAR_RATE)) {
                    CCHECK(std::sqrt(qerr2 / (qnorm2 + 1e-12)) < 1.5e-3, tag);
                }
            }

            if (check_overlap && ld_x == ld_y && C == R) {
                CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "w8a8 h2d ip");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, batch, dx, ld_x_arg * ptrdiff_t(sizeof(uint16_t)), dx, ld_y_arg * ptrdiff_t(sizeof(uint16_t)), FTQ_GEMM_ALLOW_W8A8, stream) == FTQ_OK, "w8a8 inplace");
                CCHECK(cudaMemcpyAsync(hy.data(), dx, y_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "w8a8 d2h ip");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "w8a8 sync ip");
                for (uint32_t m = 0; m < batch; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < R; ++r) {
                        double d = double(f16_to_f32(hy[size_t(m) * size_t(ld_y) + r])) - double(ref_y[size_t(m) * R + r]);
                        double rv = double(ref_y[size_t(m) * R + r]);
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, "w8a8 inplace parity");
                }
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_cuda_tensor_destroy(ct);
            if (d_blob) cudaFree(d_blob);
            return 0;
        };

        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        /* Eligibility checks across INT8, FP16, off-grid, and mixed var-rate */
        {
            std::vector<float> W(32u * 32u);
            for (size_t i = 0; i < W.size(); ++i) W[i] = 0.4f * std::sin(float(i * 7 + 1));
            auto enc_fp16 = ftq::encode_f32(W.data(), 32u, 32u, 44u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
            auto tv_fp16 = enc_fp16.view();
            ftq_cuda_tensor *ct_fp16 = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv_fp16, &ct_fp16) == FTQ_OK, "elig fp16 create");
            CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct_fp16) == 0, "FP16 LUT must not be w8a8 eligible");

            /* FP16 LUT fallback via ftq_cuda_gemm_w8a8_f16_device */
            const uint32_t B_fb = 12u;
            std::vector<uint16_t> hx_fb(B_fb * 32u), hy_w8(B_fb * 32u), hy_f16(B_fb * 32u);
            for (size_t i = 0; i < hx_fb.size(); ++i) hx_fb[i] = f32_to_f16(0.3f * std::cos(float(i * 3 + 2)));
            uint16_t *dx_fb = nullptr, *dy_w8 = nullptr, *dy_f16 = nullptr;
            CCHECK(cudaMalloc(&dx_fb, hx_fb.size() * sizeof(uint16_t)) == cudaSuccess, "fb dx");
            CCHECK(cudaMalloc(&dy_w8, hy_w8.size() * sizeof(uint16_t)) == cudaSuccess, "fb dy_w8");
            CCHECK(cudaMalloc(&dy_f16, hy_f16.size() * sizeof(uint16_t)) == cudaSuccess, "fb dy_f16");
            CCHECK(cudaMemcpyAsync(dx_fb, hx_fb.data(), hx_fb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "fb h2d");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_fp16, B_fb, dx_fb, 0, dy_w8, 0, FTQ_GEMM_ALLOW_W8A8, stream) == FTQ_OK, "fp16 fallback w8a8 call");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_fp16, B_fb, dx_fb, 0, dy_f16, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_OK, "fp16 direct gemm_f16");
            CCHECK(cudaMemcpyAsync(hy_w8.data(), dy_w8, hy_w8.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fb d2h w8");
            CCHECK(cudaMemcpyAsync(hy_f16.data(), dy_f16, hy_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fb d2h f16");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fb sync");
            double fb_err2 = 0.0, fb_norm2 = 0.0;
            for (size_t i = 0; i < hy_w8.size(); ++i) {
                double a = double(f16_to_f32(hy_w8[i])), b = double(f16_to_f32(hy_f16[i]));
                fb_err2 += (a - b) * (a - b);
                fb_norm2 += b * b;
            }
            CCHECK(std::sqrt(fb_err2 / (fb_norm2 + 1e-12)) < 1e-3, "FP16 LUT fallback parity");
            cudaFree(dy_f16);
            cudaFree(dy_w8);
            cudaFree(dx_fb);
            ftq_cuda_tensor_destroy(ct_fp16);

            auto offgrid = make_synth_tensor(32u, 32u, 32u, FTQ_LUT_INT8_1024, 0.1f, -1, 123u);
            ftq_cuda_tensor *ct_off = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &offgrid.view, &ct_off) == FTQ_OK, "elig offgrid create");
            CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct_off) == 0, "off-grid fine_delta must not be w8a8 eligible");
            ftq_cuda_tensor_destroy(ct_off);

            uint16_t mix_q3[2] = {16u, 32u};
            ftq_encode_opts mo = eo;
            mo.row_rates_q3 = mix_q3;
            auto enc_mix = ftq::encode_f32(W.data(), 32u, 32u, 32u, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST, &pool, &mo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_mix.row_meta[1].fine_delta = 0.1f;
            auto tv_mix = enc_mix.view();
            ftq_cuda_tensor *ct_mix = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv_mix, &ct_mix) == FTQ_OK, "elig mix create");
            CCHECK(ftq_cuda_tensor_is_w8a8_eligible(ct_mix) == 0, "mixed var-rate off-grid must not be w8a8 eligible");
            ftq_cuda_tensor_destroy(ct_mix);
        }

        /* Exact i8-grid x across key INT8 rates and batches (zero activation quantization error) */
        const uint16_t w8_rates[] = {16u, 20u, 22u, 32u, 44u, 64u};
        const uint32_t w8_batches[] = {1u, 2u, 3u, 5u, 8u, 12u, 16u, 32u, 35u, 64u, 70u};
        {
            std::vector<float> W128(128u * 128u);
            for (size_t i = 0; i < W128.size(); ++i)
                W128[i] = 0.38f * std::sin(float(i * 11 + 3)) + 0.17f * std::cos(float(i * 5 + 7));
            for (uint16_t q3 : w8_rates) {
                for (uint8_t lk : {FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512}) {
                    if (lk == FTQ_LUT_INT8_512 && q3 != 16u && q3 != 32u) continue;
                    auto enc = ftq::encode_f32(W128.data(), 128u, 128u, q3, 0u, FTQ_QUALITY_FAST,
                                               &pool, &eo, lk, FTQ_SCALE_FP16);
                    for (uint32_t bm : w8_batches) {
                        if (q3 == 32u || bm == 5u || bm == 16u || bm == 35u || bm == 70u) {
                            if (verify_w8a8(enc.view(), bm, 0, 0, bm == 5u || bm == 70u, true, 1.5e-3,
                                            (bm == 12u && q3 == 32u), "w8a8 exact grid") != 0)
                                return 1;
                        }
                    }
                    if (q3 == 32u || q3 == 44u) {
                        if (verify_w8a8(enc.view(), 35u, 128 + 7, 128 + 5, false, true, 1.5e-3, false, "w8a8 strided") != 0)
                            return 1;
                    }
                }
            }
        }

        /* Odd-tile non-32-multiple shape 50x70 (PC=80, tiles=5 odd) with mixed INT8 var-rate */
        {
            const uint32_t R = 50u, C = 70u;
            std::vector<float> Wodd((size_t)R * C);
            for (size_t i = 0; i < Wodd.size(); ++i)
                Wodd[i] = 0.33f * std::sin(float(i * 13 + 2)) + 0.12f * std::cos(float(i * 7 + 5));
            uint16_t row_q3[4] = {16u, 40u, 32u, 22u};
            ftq_encode_opts vo = eo;
            vo.row_rates_q3 = row_q3;
            auto enc_odd = ftq::encode_f32(Wodd.data(), R, C, 32u, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST,
                                           &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            if (verify_w8a8(enc_odd.view(), 35u, 70 + 3, 50 + 5, false, true, 1.5e-3, true, "w8a8 var_rate 50x70") != 0)
                return 1;
        }

        /* Rotations (ROT_IN, ROT_OUT, ROT_BOTH) + Gaussian activations */
        std::mt19937 rng_w(42u);
        std::normal_distribution<float> nd_w(0.0f, 1.0f);
        const uint32_t rot_flags[] = {FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
        for (uint32_t fl : rot_flags) {
            for (auto shp : std::vector<std::pair<uint32_t, uint32_t>>{{256u, 256u}, {50u, 70u}}) {
                std::vector<float> W((size_t)shp.first * shp.second);
                for (float &v : W) v = 0.2f * nd_w(rng_w);
                auto enc = ftq::encode_f32(W.data(), shp.first, shp.second, 32u, fl, FTQ_QUALITY_FAST,
                                           &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                if (verify_w8a8(enc.view(), 5u, 0, 0, shp.first == 256u, false, 1.5e-2, false, "w8a8 rot B=5") != 0)
                    return 1;
                if (shp.first == 256u) {
                    if (verify_w8a8(enc.view(), 35u, 256 + 7, 256 + 5, false, false, 1.5e-2, true, "w8a8 rot B=35") != 0)
                        return 1;
                }
            }
        }
    }

    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 7c. CUDA 57-rate x 4-LUT parity, 0x33800000 f32 GEMV, pad-only overflow, custom_safe_lut, mixed var-rate, multi-stream, fused rotated GEMV & Phase-3 gemm_f16 verified\n");
    return run_stage2_f32_and_moe_regressions();
}

int run_stage2_f32_and_moe_regressions() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;

    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "s2 cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "s2 stream create");

    auto serialize_blob = [](const ftq_tensor &tv, std::vector<uint8_t> &out) -> int {
        uint64_t bsz = 0;
        CCHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "s2 blob_size");
        out.resize(size_t(bsz));
        uint64_t written = 0;
        CCHECK(ftq_blob_write(&tv, out.data(), bsz, &written) == FTQ_OK && written == bsz, "s2 blob_write");
        return 0;
    };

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

    /* 9b. MoE ftq_cuda_moe_table_from_device_blobs & ftq_cuda_moe_gemm_f32_device */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        /* Build 16 heterogeneous experts (R=64, C=128) covering all LUTs, rates, var-rate, custom, rotations, overflow, and large fine_delta */
        const uint32_t E = 16u, R = 64u, C = 128u;
        std::vector<SynthTensor> synth_holders;
        std::vector<ftq::OwnedTensor> enc_holders;
        synth_holders.reserve(8);
        enc_holders.reserve(16);
        std::vector<ftq_tensor> slot_views(E);
        std::vector<bool> slot_is_w8a8(E, false);
        std::vector<bool> slot_is_fp16_safe(E, true);
        std::vector<float> W((size_t)R * C);
        std::mt19937 rng_m(9001u);
        std::normal_distribution<float> nd_m(0.0f, 0.25f);

        for (uint32_t e = 0; e < E; ++e) {
            for (float &v : W) v = nd_m(rng_m);
            if (e < 4u) {
                const uint16_t rs[4] = {16u, 22u, 32u, 44u};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, rs[e], 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                                      (e == 1u) ? FTQ_LUT_INT8_512 : FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e < 7u) {
                const uint32_t rots[3] = {FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 32u, rots[e - 4u], FTQ_QUALITY_FAST,
                                                      &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e < 10u) {
                const uint32_t rflags[3] = {0u, FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 40u, rflags[e - 7u], FTQ_QUALITY_FAST,
                                                      &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = false; /* FP16 LUT tier */
            } else if (e == 10u) {
                uint16_t mix_q3[4] = {16u, 32u, 44u, 22u};
                ftq_encode_opts vo = eo;
                vo.row_rates_q3 = mix_q3;
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 32u, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST,
                                                      &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e == 11u) {
                synth_holders.push_back(make_synth_tensor(R, C, 32u, FTQ_LUT_INT8_1024, 0.1f, 95, 700u + e));
                slot_views[e] = synth_holders.back().view; /* off-grid custom LUT -> !w8a8 */
                slot_is_w8a8[e] = false;
            } else if (e == 12u) {
                /* Crafted +159 overflow expert: fine_delta=1.0 (half_step=32), lut=127, scale=2.0 -> 159 * (1/64) * 2.0 = +4.96875 */
                synth_holders.emplace_back();
                SynthTensor &st = synth_holders.back();
                ftq_format_init(&st.fmt, R, C, 28u); /* nc=40, fb=1 */
                st.fmt.flags = FTQ_F_CUSTOM_LUT;
                st.fmt.lut_kind = FTQ_LUT_INT8_1024;
                st.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                st.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.fmt.scale_kind = FTQ_SCALE_FP32;
                st.fmt.fine_delta = 1.0f;
                ftq_buffer_sizes bsz{};
                ftq_encode_sizes(&st.fmt, nullptr, &bsz);
                ftq_rate_spec sp28{};
                ftq_rate_info(28u, &sp28);
                st.payload.assign(bsz.payload_bytes, 0u);
                uint16_t log_bit = 0x0004u; /* col 2 = +159 */
                std::memcpy(st.payload.data() + size_t(sp28.coarse_words) * 4u, &log_bit, 2);
                /* Fill tiles beyond (0,0) and LUT entries beyond state 0 with well-conditioned zero-mean data */
                uint64_t rng12 = 0x517cc1b727220a95ULL;
                for (size_t i = size_t(sp28.tile_bytes); i < st.payload.size(); ++i) {
                    rng12 ^= rng12 >> 12;
                    rng12 ^= rng12 << 25;
                    rng12 ^= rng12 >> 27;
                    st.payload[i] = uint8_t((rng12 * 0x2545F4914F6CDD1DULL) >> 56);
                }
                st.custom_lut.resize(bsz.lut_bytes);
                std::fill_n(st.custom_lut.begin(), std::min<size_t>(4u, bsz.lut_bytes), uint8_t(127u));
                for (size_t i = 4u; i < bsz.lut_bytes; ++i) {
                    st.custom_lut[i] = uint8_t((i * 37u + 11u) % 128u); /* Positive-quadrant INT8 magnitudes [0..127] */
                }
                st.scales.resize(size_t(R) * 4u);
                for (uint32_t r = 0; r < R; ++r) {
                    float sc = 2.0f;
                    std::memcpy(st.scales.data() + size_t(r) * 4u, &sc, 4);
                }
                st.view.fmt = st.fmt;
                st.view.payload = st.payload.data();
                st.view.payload_bytes = st.payload.size();
                st.view.scales = st.scales.data();
                st.view.scales_bytes = st.scales.size();
                st.view.lut = st.custom_lut.data();
                slot_views[e] = st.view;
                slot_is_w8a8[e] = false; /* overflow disables W8A8 -> falls back to FP16/F32 without clipping */
            } else if (e == 13u) {
                /* Large normalized fine_delta (>65504) -> forces F32 SIMT tier even under ALLOW_W8A8 | ALLOW_FP16 */
                synth_holders.emplace_back();
                SynthTensor &st = synth_holders.back();
                ftq_format_init(&st.fmt, R, C, 28u);
                st.fmt.flags = FTQ_F_CUSTOM_LUT;
                st.fmt.lut_kind = FTQ_LUT_FP16_1024;
                st.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                st.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.fmt.scale_kind = FTQ_SCALE_FP32;
                st.fmt.fine_delta = 160000.0f;
                ftq_buffer_sizes bsz{};
                ftq_encode_sizes(&st.fmt, nullptr, &bsz);
                st.payload.assign(bsz.payload_bytes, 0u);
                st.custom_lut.assign(bsz.lut_bytes, 0u);
                st.scales.resize(size_t(R) * 4u);
                for (uint32_t r = 0; r < R; ++r) {
                    float sc = 1e-4f;
                    std::memcpy(st.scales.data() + size_t(r) * 4u, &sc, 4);
                }
                st.view.fmt = st.fmt;
                st.view.payload = st.payload.data();
                st.view.payload_bytes = st.payload.size();
                st.view.scales = st.scales.data();
                st.view.scales_bytes = st.scales.size();
                st.view.lut = st.custom_lut.data();
                slot_views[e] = st.view;
                slot_is_w8a8[e] = false;
                slot_is_fp16_safe[e] = false; /* pure F32 SIMT tier */
            } else {
                const uint32_t fls[2] = {FTQ_F_ROT_BOTH_128, 0u};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, (e == 14u) ? 22u : 32u, fls[e - 14u],
                                                      FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            }
        }

        std::vector<std::vector<uint8_t>> blobs(E);
        std::vector<uint8_t> h_headers(size_t(E) * 64u, 0u);
        size_t max_blob_sz = 0, tight_total_sz = 0;
        for (uint32_t e = 0; e < E; ++e) {
            if (serialize_blob(slot_views[e], blobs[e]) != 0) return 1;
            CCHECK((blobs[e].size() & 7u) == 0u, "hetero blob_bytes must be 8B aligned for tight packing");
            std::memcpy(h_headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
            max_blob_sz = std::max(max_blob_sz, blobs[e].size());
            tight_total_sz += blobs[e].size();
        }

        const uint64_t padded_stride = ((uint64_t(max_blob_sz) + 128ull + 63ull) & ~63ull);
        std::vector<uint8_t> h_strided(size_t(E) * size_t(padded_stride), 0xA5u);
        std::vector<uint8_t> h_tight(tight_total_sz, 0u);
        size_t cur_tight = 0;
        for (uint32_t e = 0; e < E; ++e) {
            std::memcpy(h_strided.data() + size_t(e) * size_t(padded_stride), blobs[e].data(), blobs[e].size());
            std::memcpy(h_tight.data() + cur_tight, blobs[e].data(), blobs[e].size());
            cur_tight += blobs[e].size();
        }

        uint8_t *d_strided = nullptr, *d_tight = nullptr;
        CCHECK(cudaMalloc(&d_strided, h_strided.size()) == cudaSuccess, "moe malloc strided");
        CCHECK(cudaMalloc(&d_tight, h_tight.size()) == cudaSuccess, "moe malloc tight");
        CCHECK(cudaMemcpyAsync(d_strided, h_strided.data(), h_strided.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d strided");
        CCHECK(cudaMemcpyAsync(d_tight, h_tight.data(), h_tight.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d tight");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe h2d sync");

        ftq_cuda_moe_table *tbl_strided = nullptr, *tbl_tight = nullptr;
        CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, h_headers.data(), d_strided, padded_stride, &tbl_strided) == FTQ_OK, "moe table strided");
        CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, h_headers.data(), d_tight, 0ull, &tbl_tight) == FTQ_OK, "moe table tight");

        /* Check ABI/argument validation errors on moe_gemm_f32_device */
        {
            struct ExtDesc {
                ftq_moe_gemm_desc d{};
                uint8_t extra[8]{};
            } ext;
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc);
            ext.d.n_tokens = 0u;
            ext.d.top_k = 0u;
            ext.d.n_x_slots = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_OK, "moe zero n_tokens");
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc) - 4u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_E_ABI_MISMATCH, "moe small struct_size -> ABI_MISMATCH");
            ext.d.struct_size = sizeof(ExtDesc);
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_OK, "moe larger struct zero tail -> OK");
            ext.extra[3] = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_E_UNSUPPORTED, "moe non-zero tail -> UNSUPPORTED");
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc);
            ext.d.flags = (1u << 9);
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_E_UNSUPPORTED, "moe unknown flag -> UNSUPPORTED");
            ext.d.flags = 0u;
            ext.d.n_tokens = 2u;
            ext.d.top_k = 4u;
            ext.d.n_x_slots = 3u;
            int32_t dummy_i = 0;
            float dummy_f = 0.0f;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_E_INVALID_ARG, "moe non-divisor n_x_slots -> INVALID_ARG");
            ext.d.n_x_slots = 1u;
            ext.d.n_logical_experts = 0u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, &dummy_i, &dummy_f, &dummy_f, stream) == FTQ_E_INVALID_ARG, "moe map!=null with n_logical==0 -> INVALID_ARG");
            ext.d.ids_slot_stride_bytes = 2ull;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_E_BAD_ALIGNMENT, "moe ids alignment -> BAD_ALIGNMENT");
            ext.d.ids_slot_stride_bytes = 0ull;
            ext.d.n_tokens = UINT32_MAX;
            ext.d.top_k = 2u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_E_BAD_SHAPE, "moe n_pairs overflow -> BAD_SHAPE");
        }

        auto run_moe_case = [&](ftq_cuda_moe_table *tbl, const std::vector<ftq_tensor> &views,
                                uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
                                uint32_t n_logical_experts, const int32_t *h_e2s,
                                const std::vector<int32_t> &route_pattern,
                                uint64_t ids_slot_b, uint64_t ids_tok_b,
                                uint64_t x_slot_b, uint64_t x_tok_b,
                                uint64_t y_slot_b, uint64_t y_tok_b,
                                uint32_t flags, float x_scale, double tol,
                                bool use_large_on_non_w8_only, bool check_overflow159,
                                const char *tag) -> int {
            const uint32_t rows = views[0].fmt.rows, cols = views[0].fmt.cols;
            const uint64_t eff_ids_slot_e = (ids_slot_b ? ids_slot_b : sizeof(int32_t)) / sizeof(int32_t);
            const uint64_t eff_ids_tok_e  = (ids_tok_b  ? ids_tok_b  : uint64_t(top_k) * eff_ids_slot_e * sizeof(int32_t)) / sizeof(int32_t);
            const uint64_t eff_x_slot_e   = (x_slot_b   ? x_slot_b   : uint64_t(cols) * sizeof(float)) / sizeof(float);
            const uint64_t eff_x_tok_e    = (x_tok_b    ? x_tok_b    : uint64_t(n_x_slots) * eff_x_slot_e * sizeof(float)) / sizeof(float);
            const uint64_t eff_y_slot_e   = (y_slot_b   ? y_slot_b   : uint64_t(rows) * sizeof(float)) / sizeof(float);
            const uint64_t eff_y_tok_e    = (y_tok_b    ? y_tok_b    : uint64_t(top_k) * eff_y_slot_e * sizeof(float)) / sizeof(float);

            std::vector<int32_t> h_ids(size_t(n_tokens) * size_t(eff_ids_tok_e) + 8u, -999);
            std::vector<float> h_x(size_t(n_tokens) * size_t(eff_x_tok_e) + 8u, 0.0f);
            std::vector<float> h_y(size_t(n_tokens) * size_t(eff_y_tok_e) + 8u, -1234.5f);
            std::vector<float> ref_y(size_t(n_tokens) * size_t(top_k) * rows, -1234.5f);
            std::vector<int32_t> resolved_slot(size_t(n_tokens) * top_k, -1);

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t xs = 0; xs < n_x_slots; ++xs) {
                    for (uint32_t c = 0; c < cols; ++c) {
                        float v = 0.0f;
                        if (check_overflow159 && c == 2u) {
                            v = x_scale;
                        } else if (!check_overflow159) {
                            v = x_scale * (0.55f * std::sin(float(c * 5u + t * 11u + xs * 7u + 1u)) +
                                           0.25f * std::cos(float(c * 3u + t * 17u)));
                        }
                        h_x[size_t(t) * eff_x_tok_e + size_t(xs) * eff_x_slot_e + c] = v;
                    }
                }
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t id = route_pattern[(size_t(t) * top_k + s) % route_pattern.size()];
                    h_ids[size_t(t) * eff_ids_tok_e + size_t(s) * eff_ids_slot_e] = id;
                    int32_t slot = id;
                    if (h_e2s) {
                        slot = (id >= 0 && uint32_t(id) < n_logical_experts) ? h_e2s[id] : -1;
                    }
                    if (slot < 0 || uint32_t(slot) >= uint32_t(views.size())) {
                        slot = -1;
                    }
                    resolved_slot[size_t(t) * top_k + s] = slot;
                    if (slot >= 0) {
                        uint32_t xs = s % n_x_slots;
                        const float *xp = &h_x[size_t(t) * eff_x_tok_e + size_t(xs) * eff_x_slot_e];
                        CCHECK(ftq_gemv_f32(&views[slot], xp, &ref_y[(size_t(t) * top_k + s) * rows], nullptr) == FTQ_OK, tag);
                    } else if (!(flags & FTQ_MOE_SKIP_MISSING)) {
                        std::fill_n(&ref_y[(size_t(t) * top_k + s) * rows], rows, 0.0f);
                    }
                }
            }
            (void)use_large_on_non_w8_only;

            int32_t *d_ids = nullptr, *d_e2s = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "moe malloc ids");
            CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "moe malloc x");
            CCHECK(cudaMalloc(&d_y, h_y.size() * sizeof(float)) == cudaSuccess, "moe malloc y");
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d ids");
            CCHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d x");
            CCHECK(cudaMemcpyAsync(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d y");
            if (h_e2s && n_logical_experts > 0u) {
                CCHECK(cudaMalloc(&d_e2s, n_logical_experts * sizeof(int32_t)) == cudaSuccess, "moe malloc e2s");
                CCHECK(cudaMemcpyAsync(d_e2s, h_e2s, n_logical_experts * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d e2s");
            }

            ftq_moe_gemm_desc desc{};
            desc.struct_size = sizeof(desc);
            desc.flags = flags;
            desc.n_tokens = n_tokens;
            desc.top_k = top_k;
            desc.n_x_slots = n_x_slots;
            desc.n_logical_experts = h_e2s ? n_logical_experts : 0u;
            desc.ids_slot_stride_bytes = ids_slot_b;
            desc.ids_token_stride_bytes = ids_tok_b;
            desc.x_slot_stride_bytes = x_slot_b;
            desc.x_token_stride_bytes = x_tok_b;
            desc.y_slot_stride_bytes = y_slot_b;
            desc.y_token_stride_bytes = y_tok_b;

            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl, &desc, d_ids, d_e2s, d_x, d_y, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe d2h y");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe sync");

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t slot = resolved_slot[size_t(t) * top_k + s];
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = h_y[size_t(t) * eff_y_tok_e + size_t(s) * eff_y_slot_e + r];
                        float rv = ref_y[(size_t(t) * top_k + s) * rows + r];
                        CCHECK(std::isfinite(gv), tag);
                        if (slot < 0) {
                            CCHECK(gv == rv, tag); /* either exact 0.0f or preserved -1234.5f */
                        } else if (check_overflow159 && r == 0u) {
                            CCHECK(std::fabs(gv - 4.96875f) < 1e-2f, "moe overflow +159 avoids clipping");
                        } else {
                            double d = double(gv) - double(rv);
                            err2 += d * d;
                            norm2 += double(rv) * double(rv);
                        }
                    }
                    if (slot >= 0 && !check_overflow159) {
                        double rel = std::sqrt(err2 / (norm2 + 1e-12));
                        if (rel >= tol) {
                            std::fprintf(stderr, "FAIL detail [%s] t=%u s=%u slot=%d rel=%.6e tol=%.3e\n", tag, t, s, slot, rel, tol);
                        }
                        CCHECK(rel < tol, tag);
                    }
                }
            }

            if (d_e2s) cudaFree(d_e2s);
            cudaFree(d_y);
            cudaFree(d_x);
            cudaFree(d_ids);
            return 0;
        };

        /* Strided + tight table across all 4 flag combos, n_x_slots={1,2,4}, indirection, non-tight strides, SKIP_MISSING, overflow +159 */
        std::vector<int32_t> h_e2s(24, -1);
        for (uint32_t e = 0; e < E; ++e) h_e2s[e] = int32_t(e);
        h_e2s[16] = 0; /* duplicate alias */
        h_e2s[17] = 12; /* overflow slot alias */
        h_e2s[18] = -1; /* mapped missing */
        h_e2s[19] = 13; /* large fine_delta slot */
        std::vector<int32_t> route_mix = {
            0, 7, 13, 12,   1, -1, 16, 23,   4, 8, 10, 11,   2, 5, 6, 9,
            14, 15, 18, 19, 3, 3, 17, 100
        };
        std::vector<int32_t> route_all_neg = {-1, -5, 99, 18};
        std::vector<int32_t> route_non_w8 = {7, 8, 9, 11, 12, 13, -1, 19};
        std::vector<int32_t> route_ovf159 = {12, 17, -1, 12};

        /* 1) FTQ_GEMM_DEFAULT (pure F32) with |x| = 70000 (>65504) on strided & tight tables */
        for (uint32_t B : {1u, 5u, 40u}) {
            if (run_moe_case(tbl_strided, slot_views, B, 4u, 2u, 24u, h_e2s.data(), route_mix,
                             0, 0, 0, 0, 0, 0, FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, false, false, "moe strided pure-f32 >65504") != 0) return 1;
        }
        if (run_moe_case(tbl_tight, slot_views, 16u, 4u, 1u, 0u, nullptr,
                         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                         8ull, 40ull, (C + 4u) * sizeof(float), 0ull, (R + 3u) * sizeof(float), 0ull,
                         FTQ_GEMM_DEFAULT | FTQ_MOE_SKIP_MISSING, 70000.0f, 1e-4, false, false, "moe tight non-tight strides skip_missing") != 0) return 1;

        /* 2) FTQ_GEMM_ALLOW_FP16 */
        if (run_moe_case(tbl_strided, slot_views, 35u, 4u, 4u, 24u, h_e2s.data(), route_mix,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_FP16, 1.0f, 4e-3, false, false, "moe allow_fp16") != 0) return 1;

        /* 3) FTQ_GEMM_ALLOW_W8A8 WITHOUT ALLOW_FP16: non-W8 slots fall back to pure-F32 (survive |x|>65504!) */
        if (run_moe_case(tbl_strided, slot_views, 35u, 4u, 2u, 24u, h_e2s.data(), route_non_w8,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8, 70000.0f, 1e-4, true, false, "moe allow_w8a8 -> f32 fallback >65504") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 40u, 4u, 2u, 24u, h_e2s.data(), route_mix,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8, 1.0f, 2e-2, false, false, "moe allow_w8a8 hetero") != 0) return 1;

        /* 4) FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16 3-tier dispatch across M = 1,2,4,5,16,40,65 & all n_x_slots={1,2,4} */
        for (uint32_t B : {1u, 2u, 4u, 5u, 16u, 40u, 65u}) {
            uint32_t nx = (B == 1u) ? 1u : ((B == 4u || B == 40u) ? 2u : 4u);
            if (run_moe_case(tbl_strided, slot_views, B, 4u, nx, 24u, h_e2s.data(), route_mix,
                             0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 2e-2, false, false, "moe 3-tier M sweep") != 0) return 1;
        }
        if (run_moe_case(tbl_strided, slot_views, 40u, 4u, 1u, 24u, h_e2s.data(), route_ovf159,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 1e-2, false, true, "moe +159 ovf slot") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 5u, 4u, 2u, 24u, h_e2s.data(), route_all_neg,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_DEFAULT, 1.0f, 1e-4, false, false, "moe all-neg zeroing") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 5u, 4u, 2u, 24u, h_e2s.data(), route_all_neg,
                         0, 0, 0, 0, 0, 0, FTQ_MOE_SKIP_MISSING, 1.0f, 1e-4, false, false, "moe all-neg skip_missing") != 0) return 1;

        ftq_cuda_moe_table_destroy(tbl_strided);
        ftq_cuda_moe_table_destroy(tbl_tight);
        cudaFree(d_strided);
        cudaFree(d_tight);

        /* 5) Odd shape (137, 195) with rotations + M = 5, 35 */
        {
            const uint32_t OR = 137u, OC = 195u, OE = 4u;
            std::vector<float> Wo((size_t)OR * OC);
            std::vector<ftq::OwnedTensor> eodd;
            std::vector<ftq_tensor> vodd(OE);
            const uint32_t oflags[4] = {0u, FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
            std::vector<uint8_t> oheaders(size_t(OE) * 64u);
            std::vector<std::vector<uint8_t>> oblobs(OE);
            size_t omax = 0;
            for (uint32_t e = 0; e < OE; ++e) {
                for (float &v : Wo) v = nd_m(rng_m);
                eodd.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, oflags[e], FTQ_QUALITY_FAST,
                                               &pool, &eo, (e == 2u) ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                vodd[e] = eodd.back().view();
                if (serialize_blob(vodd[e], oblobs[e]) != 0) return 1;
                std::memcpy(oheaders.data() + size_t(e) * 64u, oblobs[e].data(), 64u);
                omax = std::max(omax, oblobs[e].size());
            }
            const uint64_t ostride = (uint64_t(omax) + 63ull) & ~63ull;
            std::vector<uint8_t> h_odd(size_t(OE) * size_t(ostride), 0u);
            for (uint32_t e = 0; e < OE; ++e) std::memcpy(h_odd.data() + size_t(e) * size_t(ostride), oblobs[e].data(), oblobs[e].size());
            uint8_t *d_odd = nullptr;
            CCHECK(cudaMalloc(&d_odd, h_odd.size()) == cudaSuccess, "odd malloc");
            CCHECK(cudaMemcpyAsync(d_odd, h_odd.data(), h_odd.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "odd h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "odd sync");
            ftq_cuda_moe_table *tbl_odd = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, OE, oheaders.data(), d_odd, ostride, &tbl_odd) == FTQ_OK, "odd moe table");
            for (uint32_t B : {5u, 35u}) {
                if (run_moe_case(tbl_odd, vodd, B, 4u, 2u, 0u, nullptr, {0, 1, 2, 3, 3, -1, 0, 2},
                                 0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 2e-2, false, false, "moe odd 137x195 rot") != 0) return 1;
            }
            /* MoE ROT_IN coherent +/-6000 & +/-2^122 (>= 5 pairs per slot -> genuinely hits bucket 1 FP16 MMA!) */
            {
                const uint32_t B = 20u, K = 2u; /* 40 pairs across 4 slots => 10 pairs/slot >= 5 */
                std::vector<int32_t> h_ids(B * K);
                std::vector<float> h_x((size_t)B * OC, 0.0f), h_y((size_t)B * K * OR, -1.0f), ref_y((size_t)B * K * OR, 0.0f);
                for (uint32_t t = 0; t < B; ++t) {
                    const uint8_t *sg = vodd[3].signs_in; /* slot 3 has ROT_BOTH_128 */
                    for (uint32_t c = 0; c < OC; ++c) {
                        bool neg = sg ? (((sg[c / 8u] >> (c & 7u)) & 1u) != 0u) : ((c & 1u) != 0u);
                        float amp = (t == 0u) ? 0.5f : 6000.0f;
                        h_x[(size_t)t * OC + c] = neg ? -amp : amp;
                    }
                    for (uint32_t s = 0; s < K; ++s) {
                        int32_t slot = int32_t((t * K + s) & 3u);
                        h_ids[(size_t)t * K + s] = slot;
                        CCHECK(ftq_gemv_f32(&vodd[slot], &h_x[(size_t)t * OC], &ref_y[((size_t)t * K + s) * OR], nullptr) == FTQ_OK, "moe coherent ref");
                    }
                }
                int32_t *d_ids_c = nullptr;
                float *d_x_c = nullptr, *d_y_c = nullptr;
                CCHECK(cudaMalloc(&d_ids_c, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "moe coh malloc ids");
                CCHECK(cudaMalloc(&d_x_c, h_x.size() * sizeof(float)) == cudaSuccess, "moe coh malloc x");
                CCHECK(cudaMalloc(&d_y_c, h_y.size() * sizeof(float)) == cudaSuccess, "moe coh malloc y");
                CCHECK(cudaMemcpyAsync(d_ids_c, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe coh h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_c, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe coh h2d x");
                ftq_moe_gemm_desc d_coh{};
                d_coh.struct_size = sizeof(d_coh);
                d_coh.flags = FTQ_GEMM_ALLOW_FP16;
                d_coh.n_tokens = B;
                d_coh.top_k = K;
                d_coh.n_x_slots = 1u;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_odd, &d_coh, d_ids_c, nullptr, d_x_c, d_y_c, stream) == FTQ_OK, "moe coherent allow_fp16");
                CCHECK(cudaMemcpyAsync(h_y.data(), d_y_c, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe coh d2h y");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe coh sync");
                for (uint32_t p = 0; p < B * K; ++p) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < OR; ++r) {
                        float gv = h_y[(size_t)p * OR + r];
                        CCHECK(std::isfinite(gv), "moe coherent finite");
                        double rv = double(ref_y[(size_t)p * OR + r]);
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe coherent rel_err");
                }
                cudaFree(d_y_c); cudaFree(d_x_c); cudaFree(d_ids_c);
            }
            /* MoE unrotated >65504 (unique_f16 path, 10 pairs/slot >= 5) + MoE rotated +/-2^122 extreme scale */
            {
                const uint32_t UE = 2u, UB = 10u, UK = 2u; /* 20 pairs across 2 slots => 10 pairs/slot */
                std::vector<ftq::OwnedTensor> eun;
                std::vector<ftq_tensor> vun(UE);
                std::vector<std::vector<uint8_t>> ublobs(UE);
                std::vector<uint8_t> uheaders(UE * 64u);
                size_t umax = 0u;
                for (uint32_t e = 0; e < UE; ++e) {
                    for (float &v : Wo) v = 1e-4f * nd_m(rng_m);
                    eun.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    vun[e] = eun.back().view();
                    if (serialize_blob(vun[e], ublobs[e]) != 0) return 1;
                    std::memcpy(uheaders.data() + size_t(e) * 64u, ublobs[e].data(), 64u);
                    umax = std::max(umax, ublobs[e].size());
                }
                const uint64_t ustride = (uint64_t(umax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_un(UE * size_t(ustride), 0u);
                for (uint32_t e = 0; e < UE; ++e) std::memcpy(h_un.data() + size_t(e) * size_t(ustride), ublobs[e].data(), ublobs[e].size());
                uint8_t *d_un = nullptr;
                CCHECK(cudaMalloc(&d_un, h_un.size()) == cudaSuccess, "unrot moe malloc");
                CCHECK(cudaMemcpyAsync(d_un, h_un.data(), h_un.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "unrot moe h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "unrot moe sync");
                ftq_cuda_moe_table *tbl_un = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, UE, uheaders.data(), d_un, ustride, &tbl_un) == FTQ_OK, "unrot moe tbl");
                if (run_moe_case(tbl_un, vun, UB, UK, 1u, 0u, nullptr, {0, 1},
                                 0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, false, false, "moe unrot 70000 allow_fp16") != 0) return 1;
                ftq_cuda_moe_table_destroy(tbl_un);
                cudaFree(d_un);

                /* Rotated +/-2^122 extreme MoE test against double decoded reference */
                std::vector<ftq::OwnedTensor> erot_ex;
                std::vector<ftq_tensor> vrot_ex(UE);
                std::vector<std::vector<float>> w_dec_ex(UE, std::vector<float>((size_t)OR * OC));
                std::vector<std::vector<uint8_t>> rblobs(UE);
                std::vector<uint8_t> rheaders(UE * 64u);
                size_t rmax = 0u;
                for (uint32_t e = 0; e < UE; ++e) {
                    for (float &v : Wo) v = 1e-4f * nd_m(rng_m);
                    erot_ex.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    vrot_ex[e] = erot_ex.back().view();
                    CCHECK(ftq_decode_f32(&vrot_ex[e], 0, 0, w_dec_ex[e].data(), OC * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode rot ex");
                    if (serialize_blob(vrot_ex[e], rblobs[e]) != 0) return 1;
                    std::memcpy(rheaders.data() + size_t(e) * 64u, rblobs[e].data(), 64u);
                    rmax = std::max(rmax, rblobs[e].size());
                }
                const uint64_t rstride = (uint64_t(rmax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_rex(UE * size_t(rstride), 0u);
                for (uint32_t e = 0; e < UE; ++e) std::memcpy(h_rex.data() + size_t(e) * size_t(rstride), rblobs[e].data(), rblobs[e].size());
                uint8_t *d_rex = nullptr;
                CCHECK(cudaMalloc(&d_rex, h_rex.size()) == cudaSuccess, "rot ex malloc");
                CCHECK(cudaMemcpyAsync(d_rex, h_rex.data(), h_rex.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot ex sync");
                ftq_cuda_moe_table *tbl_rex = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, UE, rheaders.data(), d_rex, rstride, &tbl_rex) == FTQ_OK, "rot ex tbl");

                std::vector<int32_t> h_ids(UB * UK);
                std::vector<float> h_x((size_t)UB * OC), h_y((size_t)UB * UK * OR, 0.0f);
                const float amp_ex = std::ldexp(1.0f, 122);
                const uint8_t *sg_ex = vrot_ex[1].signs_in;
                for (uint32_t t = 0; t < UB; ++t) {
                    for (uint32_t c = 0; c < OC; ++c) {
                        bool neg = ((sg_ex[c / 8u] >> (c & 7u)) & 1u) != 0u;
                        float amp = (t == 0u) ? 0.5f : amp_ex;
                        h_x[(size_t)t * OC + c] = neg ? -amp : amp;
                    }
                    h_ids[(size_t)t * UK + 0u] = 0;
                    h_ids[(size_t)t * UK + 1u] = 1;
                }
                int32_t *d_ids_ex = nullptr; float *d_x_ex = nullptr, *d_y_ex = nullptr;
                CCHECK(cudaMalloc(&d_ids_ex, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "rot ex ids");
                CCHECK(cudaMalloc(&d_x_ex, h_x.size() * sizeof(float)) == cudaSuccess, "rot ex x");
                CCHECK(cudaMalloc(&d_y_ex, h_y.size() * sizeof(float)) == cudaSuccess, "rot ex y");
                CCHECK(cudaMemcpyAsync(d_ids_ex, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_ex, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d x");
                ftq_moe_gemm_desc d_ex{};
                d_ex.struct_size = sizeof(d_ex);
                d_ex.flags = FTQ_GEMM_ALLOW_FP16;
                d_ex.n_tokens = UB; d_ex.top_k = UK; d_ex.n_x_slots = 1u;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_rex, &d_ex, d_ids_ex, nullptr, d_x_ex, d_y_ex, stream) == FTQ_OK, "moe 2^122 allow_fp16");
                CCHECK(cudaMemcpyAsync(h_y.data(), d_y_ex, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot ex d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot ex sync2");
                for (uint32_t t = 0; t < UB; ++t) {
                    for (uint32_t s = 0; s < UK; ++s) {
                        uint32_t slot = uint32_t(h_ids[(size_t)t * UK + s]);
                        double err2 = 0.0, norm2 = 0.0;
                        for (uint32_t r = 0; r < OR; ++r) {
                            double rv = 0.0;
                            for (uint32_t c = 0; c < OC; ++c) rv += double(w_dec_ex[slot][(size_t)r * OC + c]) * double(h_x[(size_t)t * OC + c]);
                            float gv = h_y[((size_t)t * UK + s) * OR + r];
                            CCHECK(std::isfinite(gv), "moe 2^122 finite");
                            double d = double(gv) - rv;
                            err2 += d * d;
                            norm2 += rv * rv;
                        }
                        CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe 2^122 rel_err");
                    }
                }
                cudaFree(d_y_ex); cudaFree(d_x_ex); cudaFree(d_ids_ex);
                ftq_cuda_moe_table_destroy(tbl_rex);
                cudaFree(d_rex);
            }
            ftq_cuda_moe_table_destroy(tbl_odd);
            cudaFree(d_odd);
        }

        /* 6) Aliased d_x == d_y (in-place overlap with ROT_OUT & -1 IDs on square 128x128) */
        {
            const uint32_t SR = 128u, SC = 128u, SE = 4u, B = 5u, TK = 4u;
            std::vector<float> Ws((size_t)SR * SC);
            std::vector<ftq::OwnedTensor> esq;
            std::vector<ftq_tensor> vsq(SE);
            std::vector<uint8_t> sheaders(size_t(SE) * 64u);
            std::vector<std::vector<uint8_t>> sblobs(SE);
            size_t smax = 0;
            const uint32_t sflags[4] = {FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128, 0u, FTQ_F_ROT_IN_128};
            for (uint32_t e = 0; e < SE; ++e) {
                for (float &v : Ws) v = nd_m(rng_m);
                esq.push_back(ftq::encode_f32(Ws.data(), SR, SC, 32u, sflags[e], FTQ_QUALITY_FAST,
                                              &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                vsq[e] = esq.back().view();
                if (serialize_blob(vsq[e], sblobs[e]) != 0) return 1;
                std::memcpy(sheaders.data() + size_t(e) * 64u, sblobs[e].data(), 64u);
                smax = std::max(smax, sblobs[e].size());
            }
            const uint64_t sstride = (uint64_t(smax) + 63ull) & ~63ull;
            std::vector<uint8_t> h_sq(size_t(SE) * size_t(sstride), 0u);
            for (uint32_t e = 0; e < SE; ++e) std::memcpy(h_sq.data() + size_t(e) * size_t(sstride), sblobs[e].data(), sblobs[e].size());
            uint8_t *d_sq = nullptr;
            CCHECK(cudaMalloc(&d_sq, h_sq.size()) == cudaSuccess, "sq malloc");
            CCHECK(cudaMemcpyAsync(d_sq, h_sq.data(), h_sq.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sq sync");
            ftq_cuda_moe_table *tbl_sq = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, SE, sheaders.data(), d_sq, sstride, &tbl_sq) == FTQ_OK, "sq moe table");

            std::vector<int32_t> h_ids(size_t(B) * TK);
            std::vector<float> h_buf(size_t(B) * TK * SC), h_out(h_buf.size()), ref_out(h_buf.size(), 0.0f);
            for (size_t i = 0; i < h_buf.size(); ++i) h_buf[i] = 0.4f * std::sin(float(i * 7u + 3u));
            const int32_t pat[4] = {0, -1, 1, 3};
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t s = 0; s < TK; ++s) {
                    int32_t id = pat[(t + s) & 3u];
                    h_ids[size_t(t) * TK + s] = id;
                    if (id >= 0) {
                        CCHECK(ftq_gemv_f32(&vsq[id], &h_buf[(size_t(t) * TK + s) * SC],
                                            &ref_out[(size_t(t) * TK + s) * SR], nullptr) == FTQ_OK, "sq cpu ref");
                    }
                }
            }
            int32_t *d_ids = nullptr;
            float *d_buf = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "sq ids");
            CCHECK(cudaMalloc(&d_buf, h_buf.size() * sizeof(float)) == cudaSuccess, "sq buf");
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d ids");
            CCHECK(cudaMemcpyAsync(d_buf, h_buf.data(), h_buf.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d buf");

            ftq_moe_gemm_desc desc{};
            desc.struct_size = sizeof(desc);
            desc.flags = FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
            desc.n_tokens = B;
            desc.top_k = TK;
            desc.n_x_slots = TK;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_sq, &desc, d_ids, nullptr, d_buf, d_buf, stream) == FTQ_OK, "sq moe inplace");
            CCHECK(cudaMemcpyAsync(h_out.data(), d_buf, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "sq d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sq sync");
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t s = 0; s < TK; ++s) {
                    int32_t id = h_ids[size_t(t) * TK + s];
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < SR; ++r) {
                        float gv = h_out[(size_t(t) * TK + s) * SR + r];
                        float rv = ref_out[(size_t(t) * TK + s) * SR + r];
                        if (id < 0) CCHECK(gv == 0.0f, "sq inplace neg id zero");
                        double d = double(gv) - double(rv);
                        err2 += d * d;
                        norm2 += double(rv) * double(rv);
                    }
                    if (id >= 0) CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 2e-2, "sq moe inplace parity");
                }
            }
            cudaFree(d_buf);
            cudaFree(d_ids);
            ftq_cuda_moe_table_destroy(tbl_sq);
            cudaFree(d_sq);
        }
    }

    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 9. Stage 2 ftq_cuda_gemm_f32_device & MoE (heterogeneous, 3-tier, routing, tight/strided, overlap, +159, odd) verified\n");
    return 0;
}

} // namespace

