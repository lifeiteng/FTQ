// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_common.hpp"
#include "ftq/ftq_metal.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

int ftq_test_metal_suite(void) {
    ftq::ThreadPool pool(4);
    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    /* 6. Metal GPU bit-exact decode & GEMV parity matrix (all 4 LUTs, odd shape, rotations, var-rate, FP32 cancellation) */
    {
        ftq_metal_ctx *mctx = nullptr;
        ftq_status mst = ftq_metal_create(&mctx);
        if (mst == FTQ_E_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
            printf("[SKIP] 6. Metal GPU unavailable in headless environment (FTQ_ALLOW_NO_GPU=1)\n");
        } else {
        CHECK(mst == FTQ_OK, "metal_create");
        printf("[INFO] Metal GPU: %s\n", ftq_metal_device_name(mctx));
        const uint16_t mrates[] = { 8, 16, 20, 24, 32, 40, 48, 64 };
        for (size_t ri_idx = 0; ri_idx < sizeof(mrates) / sizeof(mrates[0]); ++ri_idx) {
            uint16_t q3 = mrates[ri_idx];
            uint8_t lk = (uint8_t)(ri_idx & 3u); /* truly cycles all 4 LUT kinds: INT8_1024, INT8_512, FP16_1024, FP16_512 */
            uint32_t flg = (q3 == 20u) ? FTQ_F_ROT_IN_128 : (q3 == 24u ? FTQ_F_ROT_OUT_128 : ((q3 == 8u || q3 == 16u || q3 == 32u) ? 0u : FTQ_F_ROT_BOTH_128));
            uint32_t mR = (q3 == 8u) ? 50u : ((q3 == 16u || q3 == 32u) ? 17u : R);
            uint32_t mC = (q3 == 8u) ? 70u : ((q3 == 16u || q3 == 32u) ? 19u : C);
            auto enc = ftq::encode_f32(W.data(), mR, mC, q3, flg, FTQ_QUALITY_FAST, &pool, nullptr, lk);
            auto tv = enc.view();
            ftq_metal_tensor *mt = nullptr;
            CHECK(ftq_metal_tensor_create(mctx, &tv, &mt) == FTQ_OK, "metal_tensor_create");

            std::vector<float> cpu_rot((size_t)mR * mC), gpu_rot((size_t)mR * mC);
            CHECK(ftq_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)mC * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec");
            CHECK(ftq_metal_decode_f32(mctx, mt, gpu_rot.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "metal dec");
            CHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
                  "Metal KEEP_ROTATED decode bit-identical to CPU");

            std::vector<float> cpu_y(mR), gpu_y(mR);
            CHECK(ftq_gemv_f32(&tv, x.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
            CHECK(ftq_metal_gemv_f32(mctx, mt, x.data(), gpu_y.data()) == FTQ_OK, "metal gemv f32");
            double gerr = 0, gnorm = 0;
            for (uint32_t r = 0; r < mR; r++) {
                double d = cpu_y[r] - gpu_y[r];
                gerr += d * d; gnorm += (double)cpu_y[r] * cpu_y[r];
            }
            double rel = std::sqrt(gerr / (gnorm + 1e-30));
            CHECK(rel < 1e-4, "Metal true-FP32 GEMV matches CPU GEMV");

            /* Verify logical-shape Metal dequant_i8 matches CPU bit-for-bit (including 17x19 nc=32 & all 4 LUTs) */
            std::vector<int8_t> cpu_q8((size_t)mR * mC), gpu_q8((size_t)mR * mC);
            std::vector<float> cpu_sc(mR), gpu_sc(mR);
            CHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)mC, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8");
            CHECK(ftq_metal_dequant_i8(mctx, mt, gpu_q8.data(), gpu_sc.data()) == FTQ_OK, "metal dq_i8");
            CHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0, "Metal dequant_i8 matches CPU bit-for-bit");
            for (uint32_t r = 0; r < mR; r++) CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])), "Metal dequant_i8 scales match CPU");
            ftq_metal_tensor_destroy(mt);
        }
        /* Off-grid fine_delta=0.1f INT8 LUT parity + Metal gemv_f16 overflow + gemv_f32 cancellation */
        {
            std::vector<float> Wo(16u * 32u, 0.0f);
            for (uint32_t r = 0; r < 16u; r++) {
                for (uint32_t c = 0; c < 16u; c++) Wo[(size_t)r * 32u + c] = 1.0f;
                for (uint32_t c = 16u; c < 32u; c++) Wo[(size_t)r * 32u + c] = -1.0f;
            }
            auto enc = ftq::encode_f32(Wo.data(), 16, 32, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            enc.fmt.fine_delta = 0.1f; /* Off-grid delta: must trigger identical fallback on CPU & Metal */
            auto tv = enc.view();
            ftq_metal_tensor *mt = nullptr;
            CHECK(ftq_metal_tensor_create(mctx, &tv, &mt) == FTQ_OK, "metal offgrid tensor");
            std::vector<int8_t> cq(16 * 32), gq(16 * 32);
            std::vector<float> cs(16), gs(16);
            CHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu offgrid dq_i8");
            CHECK(ftq_metal_dequant_i8(mctx, mt, gq.data(), gs.data()) == FTQ_OK, "metal offgrid dq_i8");
            for (int r = 0; r < 16; r++) CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "Metal off-grid INT8 fallback scales match CPU");
            /* High-magnitude FP16 overflow test on ftq_metal_gemv_f16 (Codex P1-7): x = 10000.0 (FP16 0x70E2) */
            std::vector<uint16_t> xh(32, 0x70E2u), yh(16, 0);
            CHECK(ftq_metal_gemv_f16(mctx, mt, xh.data(), yh.data()) == FTQ_OK, "metal gemv_f16 high-mag");
            for (int r = 0; r < 16; r++) CHECK((yh[r] & 0x7C00u) != 0x7C00u, "metal gemv_f16 finite on +160000 - 160000");
            ftq_metal_tensor_destroy(mt);
        }
        {
            auto enc = ftq::encode_f32(W.data(), 16, 16, 16, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_FP16_1024);
            auto tv = enc.view();
            ftq_metal_tensor *mt = nullptr;
            CHECK(ftq_metal_tensor_create(mctx, &tv, &mt) == FTQ_OK, "metal cancel tensor");
            std::vector<float> xc(16, 0.0f), yc(16, 0.0f), ym(16, 0.0f);
            xc[0] = 1.0f;
            xc[1] = -(1.0f - (1.0f / 8192.0f));
            CHECK(ftq_gemv_f32(&tv, xc.data(), yc.data(), nullptr) == FTQ_OK, "cpu cancel gemv");
            CHECK(ftq_metal_gemv_f32(mctx, mt, xc.data(), ym.data()) == FTQ_OK, "metal cancel gemv");
            for (int r = 0; r < 16; r++) CHECK(std::fabs(yc[r] - ym[r]) < 1e-5f, "metal gemv_f32 no half4 cancellation");
            ftq_metal_tensor_destroy(mt);
        }
        /* Mixed var-rate (tile-row 0 q3=16 eligible; tile-row 1 q3=32 off-grid via fine_delta=0.1f), fine_delta=4.0f grid overflow row absmax fallback, and padded decode_f32 parity on Metal */
        {
            uint16_t tile_row_rates_q3[2] = { 16u, 32u };
            ftq_encode_opts vo{}; ftq_encode_opts_init(&vo);
            vo.quality = FTQ_QUALITY_FAST; vo.row_rates_q3 = tile_row_rates_q3;
            auto enc = ftq::encode_f32(W.data(), 32, 32, 32, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST, &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc.row_meta[0].fine_delta = 0.0f; /* q3=16 exact INT8 grid */
            enc.row_meta[1].fine_delta = 0.1f; /* off-grid due to fine_delta=0.1f -> row absmax fallback on tile-row 1 */
            auto tv = enc.view();
            ftq_metal_tensor *mt = nullptr;
            CHECK(ftq_metal_tensor_create(mctx, &tv, &mt) == FTQ_OK, "metal mixed var-rate tensor");
            std::vector<int8_t> cq(32 * 32), gq(32 * 32);
            std::vector<float> cs(32), gs(32);
            CHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu mixed var dq_i8");
            CHECK(ftq_metal_dequant_i8(mctx, mt, gq.data(), gs.data()) == FTQ_OK, "metal mixed var dq_i8");
            CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Metal mixed var-rate dequant_i8 bit-identical to CPU");
            for (int r = 0; r < 32; r++)
                CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "Metal mixed var-rate scales match CPU");
            ftq_metal_tensor_destroy(mt);

            /* fine_delta=4.0f exact-grid overflow row absmax fallback parity (CPU vs Metal) */
            auto enc_grid_overflow = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            enc_grid_overflow.fmt.fine_delta = 4.0f;
            auto overflow_view = enc_grid_overflow.view();
            CHECK(ftq_metal_tensor_create(mctx, &overflow_view, &mt) == FTQ_OK, "metal grid overflow tensor");
            std::vector<int8_t> ccq(17 * 19), gcq(17 * 19);
            std::vector<float> ccs(17), gcs(17), cref(17 * 19);
            CHECK(ftq_decode_f32(&overflow_view, 0, 0, cref.data(), 19 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu grid overflow ref");
            CHECK(ftq_dequant_i8(&overflow_view, 0, 0, ccq.data(), 19, ccs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu grid overflow dq_i8");
            CHECK(ftq_metal_dequant_i8(mctx, mt, gcq.data(), gcs.data()) == FTQ_OK, "metal grid overflow dq_i8");
            CHECK(std::memcmp(ccq.data(), gcq.data(), ccq.size()) == 0, "Metal fine_delta=4.0f grid overflow dequant_i8 matches CPU bit-for-bit");
            for (int r = 0; r < 17; r++) {
                CHECK(std::fabs(ccs[r] - gcs[r]) <= 1e-5f * (1.0f + std::fabs(ccs[r])), "Metal fine_delta=4.0f scales match CPU");
                for (int c = 0; c < 19; c++) {
                    float approx = (float)gcq[r * 19 + c] * gcs[r];
                    CHECK(std::fabs(approx - cref[r * 19 + c]) <= gcs[r] * 0.55f + 1e-5f,
                          "fine_delta=4.0f row absmax fallback preserves full dynamic range (no saturation error)");
                }
            }
            ftq_metal_tensor_destroy(mt);

            auto enc_p = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
            auto tvp = enc_p.view();
            CHECK(ftq_metal_tensor_create(mctx, &tvp, &mt) == FTQ_OK, "metal padded dec tensor");
            std::vector<float> cpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
            std::vector<float> gpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
            CHECK(ftq_decode_f32(&tvp, 0, 0, cpu_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu padded dec");
            CHECK(ftq_metal_decode_f32(mctx, mt, gpu_pad.data(),
                                       FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "metal padded dec");
            for (float v : gpu_pad) CHECK(std::isfinite(v), "metal padded decode fills all 32x32 elements");
            CHECK(std::memcmp(cpu_pad.data(), gpu_pad.data(), cpu_pad.size() * sizeof(float)) == 0,
                  "Metal FTQ_DECODE_PADDED bit-identical to CPU");
            ftq_metal_tensor_destroy(mt);
        }
        ftq_metal_destroy(mctx);
        printf("[PASS] 6. Metal GPU bit-exact decode (incl. PADDED), dequant_i8 (4-LUT + 17x19 + off-grid + mixed var-rate), FP32 & overflow-safe FP16 GEMV verified\n");
        }
        extern int ftq_test_metal_interop(void);
        CHECK(ftq_test_metal_interop() == 0, "Metal zero-copy & async MTLCommandBuffer interop");
    }

    return 0;
}
