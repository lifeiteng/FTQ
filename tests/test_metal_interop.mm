// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// End-to-end Apple Metal zero-copy & async MTLCommandBuffer interop tests
// (validates the exact integration path used by llama.cpp / external runtimes).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_metal.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define MCHECK(cond, msg)                                                                   \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

} // namespace

int ftq_test_metal_interop(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
                std::printf("[SKIP] 6b. Metal zero-copy interop skipped (no GPU, FTQ_ALLOW_NO_GPU=1)\n");
                return 0;
            }
            MCHECK(false, "MTLCreateSystemDefaultDevice returned nil");
        }

        /* 1. ftq_metal_create_with_device validation + valid creation */
        ftq_metal_ctx *ctx = nullptr;
        MCHECK(ftq_metal_create_with_device(nullptr, &ctx) == FTQ_E_INVALID_ARG, "create_with_device NULL device");
        NSObject *not_dev = [NSObject new];
        MCHECK(ftq_metal_create_with_device((__bridge void *)not_dev, &ctx) == FTQ_E_INVALID_ARG,
               "create_with_device non-MTLDevice rejected");
        MCHECK(ftq_metal_create_with_device((__bridge void *)dev, &ctx) == FTQ_OK && ctx != nullptr,
               "create_with_device valid MTLDevice");
        MCHECK(ftq_metal_device(ctx) == (__bridge void *)dev, "ftq_metal_device returns same MTLDevice");

        /* Deterministic test weights and activations */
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

        /* Serialize to .ftq blob and place at non-zero offset (256B) in a shared MTLBuffer */
        uint64_t blob_bytes = 0;
        MCHECK(ftq_blob_size(&tv, &blob_bytes) == FTQ_OK, "blob_size");
        std::vector<uint8_t> blob(blob_bytes, 0);
        MCHECK(ftq_blob_write(&tv, blob.data(), blob_bytes, &blob_bytes) == FTQ_OK, "blob_write");

        ftq_blob_layout lay{};
        MCHECK(ftq_blob_parse_header(blob.data(), blob_bytes, &lay) == FTQ_OK, "blob_parse_header");

        const size_t kBlobOff = 256u;
        id<MTLBuffer> shared_blob = [dev newBufferWithLength:(kBlobOff + blob_bytes + 64u)
                                                     options:MTLResourceStorageModeShared];
        MCHECK(shared_blob != nil, "alloc shared_blob");
        std::memcpy((uint8_t *)shared_blob.contents + kBlobOff, blob.data(), blob_bytes);

        /* Reject MTLStorageModePrivate buffer */
        id<MTLBuffer> priv_blob = [dev newBufferWithLength:(kBlobOff + blob_bytes)
                                                   options:MTLResourceStorageModePrivate];
        MCHECK(priv_blob != nil, "alloc priv_blob");
        ftq_metal_tensor *mt_bad = nullptr;
        MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)priv_blob,
                                                 kBlobOff, blob_bytes, &mt_bad) == FTQ_E_UNSUPPORTED,
               "Private MTLBuffer rejected by from_blob_buffer");

        /* Zero-copy wrap from shared MTLBuffer at non-zero byte offset */
        ftq_metal_tensor *mt_blob = nullptr;
        MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)shared_blob,
                                                 kBlobOff, blob_bytes, &mt_blob) == FTQ_OK,
               "ftq_metal_tensor_from_blob_buffer");

        /* Also test variable-rate zero-copy wrap (tile-row 0 q3=16 on-grid; tile-row 1 q3=32 off-grid due to fine_delta=0.1f, not rate_q3=32) */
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
            MCHECK(ftq_blob_size(&tvv, &vb_sz) == FTQ_OK, "var blob_size");
            std::vector<uint8_t> vb(vb_sz);
            MCHECK(ftq_blob_write(&tvv, vb.data(), vb_sz, &vb_sz) == FTQ_OK, "var blob_write");
            id<MTLBuffer> vbuf = [dev newBufferWithBytes:vb.data() length:vb_sz options:MTLResourceStorageModeShared];
            ftq_metal_tensor *mt_v = nullptr;
            MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, vb.data(), (__bridge void *)vbuf, 0u, vb_sz, &mt_v) == FTQ_OK,
                   "var-rate from_blob_buffer");
            std::vector<int8_t> cq(32u * 32u), gq(32u * 32u);
            std::vector<float> cs(32u), gs(32u);
            MCHECK(ftq_dequant_i8(&tvv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq_i8");
            MCHECK(ftq_metal_dequant_i8(ctx, mt_v, gq.data(), gs.data()) == FTQ_OK, "metal var blob dq_i8");
            MCHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Metal var-rate blob dq_i8 bit-identical");
            ftq_metal_tensor_destroy(mt_v);
        }

        /* Prepare inputs & outputs on caller-owned MTLBuffers for single-CommandBuffer async test */
        std::vector<float> X((size_t)B * C);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.4f * std::cos((float)(i * 11 + 5));

        id<MTLBuffer> bx16 = [dev newBufferWithLength:C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by16 = [dev newBufferWithLength:R * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        for (uint32_t c = 0; c < C; ++c) ((uint16_t *)bx16.contents)[c] = f32_to_f16(X[c]);

        id<MTLBuffer> bq8_pad = [dev newBufferWithLength:(size_t)PR * PC options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc_pad = [dev newBufferWithLength:(size_t)PR * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_unrot = [dev newBufferWithLength:(size_t)R * C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_pad = [dev newBufferWithLength:(size_t)PR * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_unrot_compat = [dev newBufferWithLength:(size_t)R * C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_pad_compat = [dev newBufferWithLength:(size_t)PR * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_rot_f32 = [dev newBufferWithLength:(size_t)B * PC * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_rot_f16 = [dev newBufferWithLength:(size_t)B * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_nosign_f32 = [dev newBufferWithLength:(size_t)B * PC * sizeof(float) options:MTLResourceStorageModeShared];

        std::memset(bx_rot_f32.contents, 0, (size_t)B * PC * sizeof(float));
        std::memset(bx_rot_f16.contents, 0, (size_t)B * PC * sizeof(uint16_t));
        std::memset(bx_nosign_f32.contents, 0, (size_t)B * PC * sizeof(float));
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) {
                float v = X[(size_t)b * C + c];
                ((float *)bx_rot_f32.contents)[(size_t)b * PC + c] = v;
                ((uint16_t *)bx_rot_f16.contents)[(size_t)b * PC + c] = f32_to_f16(v);
                ((float *)bx_nosign_f32.contents)[(size_t)b * PC + c] = v;
            }
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        MCHECK(cmd != nil, "caller commandBuffer");

        /* Chain 6 async Metal encodes into a single caller MTLCommandBuffer (zero intermediate waits) */
        MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_blob, (__bridge void *)cmd,
                                         (__bridge void *)bx16, 0u, (__bridge void *)by16, 0u) == FTQ_OK,
               "encode_gemv_f16");
        MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bq8_pad, 0u, (ptrdiff_t)PC,
                                           (__bridge void *)bsc_pad, 0u, FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_dequant_i8 PADDED");
        MCHECK(ftq_metal_encode_decode_f16(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bf16_unrot, 0u, (ptrdiff_t)(C * sizeof(uint16_t)),
                                           FTQ_DECODE_DEFAULT) == FTQ_OK,
               "encode_decode_f16 DEFAULT");
        MCHECK(ftq_metal_encode_decode_f16(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bf16_pad, 0u, (ptrdiff_t)(PC * sizeof(uint16_t)),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_decode_f16 KEEP_ROTATED|PADDED");
        MCHECK(ftq_metal_encode_dequant_f16(ctx, mt_blob, (__bridge void *)cmd,
                                            (__bridge void *)bf16_unrot_compat, 0u, (ptrdiff_t)(C * sizeof(uint16_t)),
                                            FTQ_DECODE_DEFAULT) == FTQ_OK,
               "encode_dequant_f16 DEFAULT (compat)");
        MCHECK(ftq_metal_encode_dequant_f16(ctx, mt_blob, (__bridge void *)cmd,
                                            (__bridge void *)bf16_pad_compat, 0u, (ptrdiff_t)(PC * sizeof(uint16_t)),
                                            FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_dequant_f16 KEEP_ROTATED|PADDED (compat)");
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f32, 0u, B, PC,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_in_offset,
                                                  1) == FTQ_OK,
               "encode_fwht128_batch_f32 signed");
        MCHECK(ftq_metal_encode_fwht128_batch_f16(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f16, 0u, B, PC,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_in_offset,
                                                  1) == FTQ_OK,
               "encode_fwht128_batch_f16 signed");
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_nosign_f32, 0u, B, PC,
                                                  nullptr, 0u, 1) == FTQ_OK,
               "encode_fwht128_batch_f32 unsigned (NULL signs)");

        /* Overlap check on fwht128 must fail cleanly without corrupting cmd */
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f32, 0u, B, PC,
                                                  (__bridge void *)bx_rot_f32, 0u, 1) == FTQ_E_INVALID_ARG,
               "encode_fwht128_batch_f32 rejects overlapping data/signs");

        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "async MTLCommandBuffer completed");

        /* Verify 1: encode_gemv_f16 vs CPU ftq_gemv_f32 */
        std::vector<float> cpu_y(R);
        MCHECK(ftq_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
        double gerr = 0.0, gnorm = 0.0;
        for (uint32_t r = 0; r < R; ++r) {
            double d = f16_to_f32(((const uint16_t *)by16.contents)[r]) - cpu_y[r];
            gerr += d * d;
            gnorm += (double)cpu_y[r] * cpu_y[r];
        }
        MCHECK(std::sqrt(gerr / (gnorm + 1e-30)) < 2e-3, "Metal encode_gemv_f16 matches CPU GEMV");

        /* Verify 2: encode_dequant_i8(PADDED) bit-exact vs CPU */
        std::vector<int8_t> cpu_q8((size_t)PR * PC);
        std::vector<float> cpu_sc(PR);
        MCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)PC, cpu_sc.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
               "cpu dq_i8 PADDED");
        MCHECK(std::memcmp(cpu_q8.data(), bq8_pad.contents, cpu_q8.size()) == 0,
               "Metal encode_dequant_i8 PADDED bit-identical to CPU");
        for (uint32_t r = 0; r < PR; ++r)
            MCHECK(std::fabs(cpu_sc[r] - ((const float *)bsc_pad.contents)[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])),
                   "Metal encode_dequant_i8 PADDED scales match CPU");

        /* Verify 3: encode_decode_f16 + compat encode_dequant_f16 (DEFAULT + KEEP_ROTATED|PADDED) vs CPU ftq_decode_f16 */
        std::vector<uint16_t> cpu_f16_unrot((size_t)R * C), cpu_f16_pad((size_t)PR * PC);
        MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_unrot.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
               "cpu dec f16 default");
        MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_pad.data(), (ptrdiff_t)(PC * sizeof(uint16_t)),
                              FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
               "cpu dec f16 padded");
        for (size_t i = 0; i < cpu_f16_unrot.size(); ++i)
            MCHECK(std::fabs(f16_to_f32(cpu_f16_unrot[i]) - f16_to_f32(((const uint16_t *)bf16_unrot.contents)[i])) <= 2e-3f,
                   "Metal encode_decode_f16 DEFAULT matches CPU");
        MCHECK(std::memcmp(cpu_f16_pad.data(), bf16_pad.contents, cpu_f16_pad.size() * sizeof(uint16_t)) == 0,
               "Metal encode_decode_f16 KEEP_ROTATED|PADDED bit-identical to CPU");
        MCHECK(std::memcmp(bf16_unrot.contents, bf16_unrot_compat.contents, cpu_f16_unrot.size() * sizeof(uint16_t)) == 0,
               "Metal compat encode_dequant_f16 DEFAULT bit-identical to encode_decode_f16");
        MCHECK(std::memcmp(bf16_pad.contents, bf16_pad_compat.contents, cpu_f16_pad.size() * sizeof(uint16_t)) == 0,
               "Metal compat encode_dequant_f16 KEEP_ROTATED|PADDED bit-identical to encode_decode_f16");

        /* Verify 4: batch FWHT-128 (f32, f16, unsigned) vs CPU ftq_fwht128_f32 */
        std::vector<float> cpu_xrot((size_t)B * PC, 0.0f), cpu_xnosign((size_t)B * PC, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) {
                cpu_xrot[(size_t)b * PC + c] = X[(size_t)b * C + c];
                cpu_xnosign[(size_t)b * PC + c] = X[(size_t)b * C + c];
            }
            ftq_fwht128_f32(cpu_xrot.data() + (size_t)b * PC, PC / 128u, tv.signs_in, 1);
            ftq_fwht128_f32(cpu_xnosign.data() + (size_t)b * PC, PC / 128u, nullptr, 1);
        }
        for (size_t i = 0; i < cpu_xrot.size(); ++i) {
            MCHECK(std::fabs(cpu_xrot[i] - ((const float *)bx_rot_f32.contents)[i]) < 1e-5f,
                   "Metal encode_fwht128_batch_f32 matches CPU");
            MCHECK(std::fabs(cpu_xrot[i] - f16_to_f32(((const uint16_t *)bx_rot_f16.contents)[i])) < 3e-3f,
                   "Metal encode_fwht128_batch_f16 matches CPU");
            MCHECK(std::fabs(cpu_xnosign[i] - ((const float *)bx_nosign_f32.contents)[i]) < 1e-5f,
                   "Metal encode_fwht128_batch_f32 NULL-signs matches CPU");
        }

        /* Verify 5: End-to-end rotated Prefill GEMM:
         *   X_rot (Metal FWHT_in) * (Q8_pad * sc_pad)^T -> Y_rot -> Metal iFWHT_out -> crop == CPU ftq_gemm_f32 */
        id<MTLBuffer> by_rot = [dev newBufferWithLength:(size_t)B * PR * sizeof(float) options:MTLResourceStorageModeShared];
        const auto *xr = static_cast<const float *>(bx_rot_f32.contents);
        const auto *q8 = static_cast<const int8_t *>(bq8_pad.contents);
        const auto *sc = static_cast<const float *>(bsc_pad.contents);
        auto *yr = static_cast<float *>(by_rot.contents);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < PR; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < PC; ++c)
                    acc += (double)xr[(size_t)b * PC + c] * (double)q8[(size_t)r * PC + c];
                yr[(size_t)b * PR + r] = (float)(acc * (double)sc[r]);
            }
        }
        id<MTLCommandBuffer> cmd2 = [q commandBuffer];
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd2,
                                                  (__bridge void *)by_rot, 0u, B, PR,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_out_offset,
                                                  0) == FTQ_OK,
               "encode_fwht128_batch_f32 output inverse rotation");
        [cmd2 commit];
        [cmd2 waitUntilCompleted];
        MCHECK(cmd2.status == MTLCommandBufferStatusCompleted, "cmd2 completed");

        std::vector<float> cpu_Y((size_t)B * R);
        MCHECK(ftq_gemm_f32(&tv, B, X.data(), (ptrdiff_t)(C * sizeof(float)),
                            cpu_Y.data(), (ptrdiff_t)(R * sizeof(float)), nullptr) == FTQ_OK,
               "cpu gemm_f32");
        double perr = 0.0, pnorm = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                double d = yr[(size_t)b * PR + r] - cpu_Y[(size_t)b * R + r];
                perr += d * d;
                pnorm += (double)cpu_Y[(size_t)b * R + r] * cpu_Y[(size_t)b * R + r];
            }
        }
        MCHECK(std::sqrt(perr / (pnorm + 1e-30)) < 1e-4, "Metal end-to-end rotated Prefill GEMM matches CPU GEMM");

        ftq_metal_tensor_destroy(mt_blob);
        ftq_metal_destroy(ctx);
        std::printf("[PASS] 6b. Metal zero-copy interop (create_with_device, from_blob_buffer@+256, async encode gemv/dq_i8/dq_f16/fwht128_batch, rotated prefill GEMM) verified\n");
        return 0;
    }
}
