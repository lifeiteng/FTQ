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
        ftq_format_init(&fmt, R, C, 40u); /* nc=40, fb=1 (eligible grid_may_overflow) */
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
        const ftq_rate_spec sp40 = [] { ftq_rate_spec s{}; ftq_rate_info(40u, &s); return s; }();
        uint8_t *tile1_fine = payload.data() + sp40.tile_bytes + 80u;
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

        std::vector<int8_t> cpu_q8_def((size_t)R * C), gpu_q8_def((size_t)R * C);
        std::vector<float> cpu_sc_def(R), gpu_sc_def(R);
        CCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8_def.data(), (ptrdiff_t)C, cpu_sc_def.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "pad-ovf cpu def");
        CCHECK(std::fabs(cpu_sc_def[0] - (2.0f / 64.0f)) < 1e-7f, "pad-only overflow preserves stored/64 scale");

        ftq_cuda_tensor *ct = nullptr;
        CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, "pad-ovf cuda create");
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
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, 0u, nullptr, 0, nullptr, 0, stream) == FTQ_OK, "gemm_f16 batch=0");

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
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, batch, dx, ld_x_arg, dy, ld_y_arg, stream) == FTQ_OK, "gemm_f16 oop");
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
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct, batch, dx, ld_x_arg, dx, ld_y_arg, stream) == FTQ_OK, "gemm_f16 inplace");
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

    /* 7d. Phase-3b ftq_cuda_gemm_w8a8_f16_device parity (eligibility, exact i8-grid x, odd tiles, rotations, fallback) */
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
                        else v = kGridVals[(c * 13u + m * 7u + 3u) % 7u];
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
            CCHECK(ftq_cuda_gemm_w8a8_f16_device(ctx, ct, batch, dx, ld_x_arg, dy, ld_y_arg, stream) == FTQ_OK, tag);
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
                CCHECK(ftq_cuda_gemm_w8a8_f16_device(ctx, ct, batch, dx, ld_x_arg, dx, ld_y_arg, stream) == FTQ_OK, "w8a8 inplace");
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
            CCHECK(ftq_cuda_gemm_w8a8_f16_device(ctx, ct_fp16, B_fb, dx_fb, 0, dy_w8, 0, stream) == FTQ_OK, "fp16 fallback w8a8 call");
            CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_fp16, B_fb, dx_fb, 0, dy_f16, 0, stream) == FTQ_OK, "fp16 direct gemm_f16");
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
    return 0;
}

} // namespace

