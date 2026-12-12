// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// End-to-end NVIDIA CUDA zero-copy & async cudaStream_t interop tests
// (validates the exact integration path used by llama.cpp / vLLM / PyTorch).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_cuda.h"

#include <cmath>
#include <cstdio>
#include <cstring>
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

    /* 4. Async stream execution: gemv_f16_device, dequant_i8_device(PADDED), dequant_f16_device(DEFAULT & PADDED), fwht128_batch */
    std::vector<float> X((size_t)B * C);
    for (size_t i = 0; i < X.size(); ++i) X[i] = 0.4f * std::cos((float)(i * 11 + 5));
    std::vector<uint16_t> h_x16(C);
    for (uint32_t c = 0; c < C; ++c) h_x16[c] = f32_to_f16(X[c]);

    uint16_t *d_x16 = nullptr, *d_y16 = nullptr, *d_f16_unrot = nullptr, *d_f16_pad = nullptr;
    uint16_t *d_f16_unrot_compat = nullptr, *d_f16_pad_compat = nullptr, *d_xrot_f16 = nullptr;
    int8_t *d_q8_pad = nullptr;
    float *d_sc_pad = nullptr, *d_xrot_f32 = nullptr, *d_xnosign_f32 = nullptr, *d_yrot_f32 = nullptr;

    CCHECK(cudaMalloc(&d_x16, C * sizeof(uint16_t)) == cudaSuccess, "alloc d_x16");
    CCHECK(cudaMalloc(&d_y16, R * sizeof(uint16_t)) == cudaSuccess, "alloc d_y16");
    CCHECK(cudaMalloc(&d_q8_pad, (size_t)PR * PC) == cudaSuccess, "alloc d_q8_pad");
    CCHECK(cudaMalloc(&d_sc_pad, (size_t)PR * sizeof(float)) == cudaSuccess, "alloc d_sc_pad");
    CCHECK(cudaMalloc(&d_f16_unrot, (size_t)R * C * sizeof(uint16_t)) == cudaSuccess, "alloc d_f16_unrot");
    CCHECK(cudaMalloc(&d_f16_pad, (size_t)PR * PC * sizeof(uint16_t)) == cudaSuccess, "alloc d_f16_pad");
    CCHECK(cudaMalloc(&d_f16_unrot_compat, (size_t)R * C * sizeof(uint16_t)) == cudaSuccess, "alloc d_f16_unrot_compat");
    CCHECK(cudaMalloc(&d_f16_pad_compat, (size_t)PR * PC * sizeof(uint16_t)) == cudaSuccess, "alloc d_f16_pad_compat");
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
    CCHECK(ftq_cuda_dequant_f16_device(ctx, ct_blob, d_f16_unrot_compat, (ptrdiff_t)(C * sizeof(uint16_t)),
                                       FTQ_DECODE_DEFAULT, stream) == FTQ_OK,
           "cuda dequant_f16_device DEFAULT (compat)");
    CCHECK(ftq_cuda_dequant_f16_device(ctx, ct_blob, d_f16_pad_compat, (ptrdiff_t)(PC * sizeof(uint16_t)),
                                       FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, stream) == FTQ_OK,
           "cuda dequant_f16_device KEEP_ROTATED|PADDED (compat)");
    CCHECK(ftq_cuda_fwht128_batch_f32_device(d_xrot_f32, B, PC, d_signs_in, 1, stream) == FTQ_OK,
           "cuda fwht128_batch_f32_device signed");
    CCHECK(ftq_cuda_fwht128_batch_f16_device(d_xrot_f16, B, PC, d_signs_in, 1, stream) == FTQ_OK,
           "cuda fwht128_batch_f16_device signed");
    CCHECK(ftq_cuda_fwht128_batch_f32_device(d_xnosign_f32, B, PC, nullptr, 1, stream) == FTQ_OK,
           "cuda fwht128_batch_f32_device NULL signs");

    std::vector<uint16_t> h_y16(R), h_f16_unrot((size_t)R * C), h_f16_pad((size_t)PR * PC);
    std::vector<uint16_t> h_f16_unrot_compat((size_t)R * C), h_f16_pad_compat((size_t)PR * PC), h_xrot16_out((size_t)B * PC);
    std::vector<int8_t> h_q8_pad((size_t)PR * PC);
    std::vector<float> h_sc_pad(PR), h_xrot32_out((size_t)B * PC), h_xnosign_out((size_t)B * PC);

    CCHECK(cudaMemcpyAsync(h_y16.data(), d_y16, R * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h y16");
    CCHECK(cudaMemcpyAsync(h_q8_pad.data(), d_q8_pad, h_q8_pad.size(), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h q8");
    CCHECK(cudaMemcpyAsync(h_sc_pad.data(), d_sc_pad, PR * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h sc");
    CCHECK(cudaMemcpyAsync(h_f16_unrot.data(), d_f16_unrot, h_f16_unrot.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16_unrot");
    CCHECK(cudaMemcpyAsync(h_f16_pad.data(), d_f16_pad, h_f16_pad.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16_pad");
    CCHECK(cudaMemcpyAsync(h_f16_unrot_compat.data(), d_f16_unrot_compat, h_f16_unrot_compat.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16_unrot_compat");
    CCHECK(cudaMemcpyAsync(h_f16_pad_compat.data(), d_f16_pad_compat, h_f16_pad_compat.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h f16_pad_compat");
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

    /* Verify decode_f16_device + compat dequant_f16_device (DEFAULT + KEEP_ROTATED|PADDED) */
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
    CCHECK(std::memcmp(h_f16_unrot.data(), h_f16_unrot_compat.data(), h_f16_unrot.size() * sizeof(uint16_t)) == 0,
           "CUDA compat dequant_f16_device DEFAULT bit-identical to decode_f16_device");
    CCHECK(std::memcmp(h_f16_pad.data(), h_f16_pad_compat.data(), h_f16_pad.size() * sizeof(uint16_t)) == 0,
           "CUDA compat dequant_f16_device KEEP_ROTATED|PADDED bit-identical to decode_f16_device");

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
    cudaFree(d_f16_pad_compat);
    cudaFree(d_f16_unrot_compat);
    cudaFree(d_f16_pad);
    cudaFree(d_f16_unrot);
    cudaFree(d_sc_pad);
    cudaFree(d_q8_pad);
    cudaFree(d_y16);
    cudaFree(d_x16);
    ftq_cuda_tensor_destroy(ct_blob);
    cudaFree(d_blob_base);
    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 7b. CUDA zero-copy interop (from_device_blob@+256, from_device_ptrs, async stream gemv/dq_i8/dq_f16/fwht128_batch, rotated prefill GEMM) verified\n");
    return 0;
}
