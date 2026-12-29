// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif
#include "test_common.hpp"
#include "test_metal_v2_helpers.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

int ftq_test_metal_suite(void) {
    if (const char *sec = std::getenv("FTQ_METAL_SECTION")) {
        if (std::strcmp(sec, "15f") == 0) {
            extern int ftq_test_metal_interop(void);
            CHECK(ftq_test_metal_interop() == 0, "Metal fast section gate");
            return 0;
        }
        if (std::strcmp(sec, "dynamic") == 0) {
            extern int ftq_test_metal_moe_dynamic(void);
            CHECK(ftq_test_metal_moe_dynamic() == 0, "Metal dynamic MoE table");
            return 0;
        }
        if (std::strcmp(sec, "passthrough") == 0) {
            extern int ftq_test_metal_passthrough(void);
            CHECK(ftq_test_metal_passthrough() == 0, "Metal native FP4/FP8 pass-through");
            return 0;
        }
    }

    ftq::ThreadPool pool(4);
    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    auto bind_host_weight = [](ftq_ctx *mctx, const ftq_tensor *tv, ftq_weight **out) {
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bd.host_tensor = tv;
        return ftq_weight_bind(mctx, &bd, out);
    };
    auto metal_decode_f32_sync = [](ftq_ctx *mctx, const ftq_weight *w, float *dst, uint32_t dflags) {
        return ftq_metal_test::sync_decode_f32(mctx, w, dst, dflags);
    };
    auto metal_dequant_i8_sync = [](ftq_ctx *mctx, const ftq_weight *w, int8_t *q8, float *sc) {
        return ftq_metal_test::sync_dequant_i8(mctx, w, q8, sc);
    };
    auto metal_gemv_f32_sync = [](ftq_ctx *mctx, const ftq_weight *w, const float *vx, float *vy) {
        return ftq_metal_test::sync_gemv_f32(mctx, w, vx, vy);
    };
    auto metal_gemv_f16_sync = [](ftq_ctx *mctx, const ftq_weight *w, const uint16_t *vx, uint16_t *vy, uint32_t prec_flags) {
        return ftq_metal_test::sync_gemv_f16(mctx, w, vx, vy, prec_flags);
    };

    /* 6. Metal GPU bit-exact decode & GEMV parity matrix (all 4 LUTs, odd shape, rotations, var-rate, FP32 cancellation) */
    {
        ftq_ctx *mctx = nullptr;
        ftq_status mst = ftq_ctx_create_metal(nullptr, &mctx);
        if (mst == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
            printf("[SKIP] 6. Metal GPU unavailable in headless environment (FTQ_ALLOW_NO_GPU=1)\n");
        } else {
            CHECK(mst == FTQ_OK && mctx != nullptr, "ftq_ctx_create_metal");
            ftq_ctx_info info{};
            ftq_ctx_info_init(&info);
            CHECK(ftq_ctx_get_info(mctx, &info) == FTQ_OK && info.backend == FTQ_BACKEND_METAL, "metal ctx_get_info");
            printf("[INFO] Metal GPU: %s\n", info.device_name);

            const uint16_t mrates[] = { 8, 16, 20, 24, 32, 40, 48, 64 };
            for (size_t ri_idx = 0; ri_idx < sizeof(mrates) / sizeof(mrates[0]); ++ri_idx) {
                uint16_t q3 = mrates[ri_idx];
                uint8_t lk = (uint8_t)(ri_idx & 3u);
                uint32_t flg = (q3 == 20u) ? FTQ_FLAG_ROT_IN_128 : (q3 == 24u ? FTQ_FLAG_ROT_OUT_128 : ((q3 == 8u || q3 == 16u || q3 == 32u) ? 0u : FTQ_FLAG_ROT_BOTH_128));
                uint32_t mR = (q3 == 8u) ? 50u : ((q3 == 16u || q3 == 32u) ? 17u : R);
                uint32_t mC = (q3 == 8u) ? 70u : ((q3 == 16u || q3 == 32u) ? 19u : C);
                auto enc = ftq::encode_f32(W.data(), mR, mC, q3, flg, FTQ_QUALITY_FAST, &pool, nullptr, lk);
                auto tv = enc.view();
                ftq_weight *mt = nullptr;
#ifdef FTQ_TEST_COUNTERS
                const ftq_test_snapshot cold;
#endif
                CHECK(bind_host_weight(mctx, &tv, &mt) == FTQ_OK, "metal_weight_bind");
#ifdef FTQ_TEST_COUNTERS
                CHECK(cold.delta(FTQ_TEST_UPLOAD) > 0 && cold.delta(FTQ_TEST_BIND) == 1, "Metal cold weight");
#endif

                std::vector<float> cpu_rot((size_t)mR * mC), gpu_rot((size_t)mR * mC);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)mC * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec");
                CHECK(metal_decode_f32_sync(mctx, mt, gpu_rot.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "metal dec");
                CHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
                      "Metal KEEP_ROTATED decode bit-identical to CPU");

                std::vector<float> cpu_y(mR), gpu_y(mR);
                CHECK(ftq_test::cpu_gemv_f32(&tv, x.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
                CHECK(metal_gemv_f32_sync(mctx, mt, x.data(), gpu_y.data()) == FTQ_OK, "metal gemv f32");
#ifdef FTQ_TEST_COUNTERS
                const ftq_test_snapshot warm;
                for (int rep = 0; rep < 100; ++rep) {
                    CHECK(metal_gemv_f32_sync(mctx, mt, x.data(), gpu_y.data()) == FTQ_OK, "metal gemv f32");
                }
                CHECK(warm.steady("Metal"), "Metal repeated work");
#endif
                double gerr = 0, gnorm = 0;
                for (uint32_t r = 0; r < mR; r++) {
                    double d = cpu_y[r] - gpu_y[r];
                    gerr += d * d; gnorm += (double)cpu_y[r] * cpu_y[r];
                }
                double rel = std::sqrt(gerr / (gnorm + 1e-30));
                CHECK(rel < 1e-4, "Metal true-FP32 GEMV matches CPU GEMV");

                std::vector<int8_t> cpu_q8((size_t)mR * mC), gpu_q8((size_t)mR * mC);
                std::vector<float> cpu_sc(mR), gpu_sc(mR);
                CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)mC, cpu_sc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8");
                CHECK(metal_dequant_i8_sync(mctx, mt, gpu_q8.data(), gpu_sc.data()) == FTQ_OK, "metal dq_i8");
                CHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0, "Metal dequant_i8 matches CPU bit-for-bit");
                for (uint32_t r = 0; r < mR; r++) CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])), "Metal dequant_i8 scales match CPU");
                ftq_weight_destroy(mt);
#ifdef FTQ_TEST_COUNTERS
                const char *section = std::getenv("FTQ_METAL_SECTION");
                if (section && std::strcmp(section, "work") == 0) {
                    ftq_ctx_destroy(mctx);
                    return 0;
                }
#endif
            }

            /* Off-grid fine_delta=0.1f INT8 LUT parity + Metal F16 GEMV overflow (strict prec_flags=0 vs ALLOW_FP16) */
            {
                std::vector<float> Wo(16u * 32u, 0.0f);
                for (uint32_t r = 0; r < 16u; r++) {
                    for (uint32_t c = 0; c < 16u; c++) Wo[(size_t)r * 32u + c] = 1.0f;
                    for (uint32_t c = 16u; c < 32u; c++) Wo[(size_t)r * 32u + c] = -1.0f;
                }
                auto enc = ftq::encode_f32(Wo.data(), 16, 32, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
                enc.fmt.fine_delta = 0.1f;
                auto tv = enc.view();
                ftq_weight *mt = nullptr;
                CHECK(bind_host_weight(mctx, &tv, &mt) == FTQ_OK, "metal offgrid tensor");
                std::vector<int8_t> cq(16 * 32), gq(16 * 32);
                std::vector<float> cs(16), gs(16);
                CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu offgrid dq_i8");
                CHECK(metal_dequant_i8_sync(mctx, mt, gq.data(), gs.data()) == FTQ_OK, "metal offgrid dq_i8");
                for (int r = 0; r < 16; r++) CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "Metal off-grid INT8 fallback scales match CPU");

                /* Strict F32 accumulation (prec_flags=0) prevents FP16 overflow on +160000 - 160000, while ALLOW_FP16 also runs cleanly */
                std::vector<uint16_t> xh(32, 0x70E2u), yh_strict(16, 0), yh_fast(16, 0);
                CHECK(metal_gemv_f16_sync(mctx, mt, xh.data(), yh_strict.data(), 0u) == FTQ_OK, "metal gemv_f16 strict f32 accum");
                for (int r = 0; r < 16; r++) CHECK((yh_strict[r] & 0x7C00u) != 0x7C00u, "metal gemv_f16 strict finite on +160000 - 160000");
                CHECK(metal_gemv_f16_sync(mctx, mt, xh.data(), yh_fast.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK, "metal gemv_f16 allow_fp16");
                for (int r = 0; r < 16; r++) CHECK((yh_fast[r] & 0x7C00u) != 0x7C00u, "metal gemv_f16 allow_fp16 finite on +160000 - 160000");
                ftq_weight_destroy(mt);
            }

            {
                auto enc = ftq::encode_f32(W.data(), 16, 16, 16, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_FP16_1024);
                auto tv = enc.view();
                ftq_weight *mt = nullptr;
                CHECK(bind_host_weight(mctx, &tv, &mt) == FTQ_OK, "metal cancel tensor");
                std::vector<float> xc(16, 0.0f), yc(16, 0.0f), ym(16, 0.0f);
                xc[0] = 1.0f;
                xc[1] = -(1.0f - (1.0f / 8192.0f));
                CHECK(ftq_test::cpu_gemv_f32(&tv, xc.data(), yc.data(), nullptr) == FTQ_OK, "cpu cancel gemv");
                CHECK(metal_gemv_f32_sync(mctx, mt, xc.data(), ym.data()) == FTQ_OK, "metal cancel gemv");
                for (int r = 0; r < 16; r++) CHECK(std::fabs(yc[r] - ym[r]) < 1e-5f, "metal gemv_f32 no half4 cancellation");
                ftq_weight_destroy(mt);
            }

            /* Mixed var-rate, padded decode_f32 parity on Metal */
            {
                uint16_t tile_row_rates_q3[2] = { 16u, 32u };
                ftq_encode_opts vo{}; ftq_encode_opts_init(&vo);
                vo.quality = FTQ_QUALITY_FAST; vo.row_rates_q3 = tile_row_rates_q3;
                auto enc = ftq::encode_f32(W.data(), 32, 32, 32, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST, &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                enc.row_meta[0].fine_delta = 0.0f;
                enc.row_meta[1].fine_delta = 0.1f;
                auto tv = enc.view();
                ftq_weight *mt = nullptr;
                CHECK(bind_host_weight(mctx, &tv, &mt) == FTQ_OK, "metal mixed var-rate tensor");
                std::vector<int8_t> cq(32 * 32), gq(32 * 32);
                std::vector<float> cs(32), gs(32);
                CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu mixed var dq_i8");
                CHECK(metal_dequant_i8_sync(mctx, mt, gq.data(), gs.data()) == FTQ_OK, "metal mixed var dq_i8");
                CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Metal mixed var-rate dequant_i8 bit-identical to CPU");
                for (int r = 0; r < 32; r++)
                    CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "Metal mixed var-rate scales match CPU");
                ftq_weight_destroy(mt);

#if defined(FTQ_VERIFY_I8_OVERFLOW)
                auto enc_grid_overflow = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
                enc_grid_overflow.fmt.fine_delta = 4.0f;
                auto overflow_view = enc_grid_overflow.view();
                CHECK(bind_host_weight(mctx, &overflow_view, &mt) == FTQ_OK, "metal grid overflow tensor");
                std::vector<int8_t> ccq(17 * 19), gcq(17 * 19);
                std::vector<float> ccs(17), gcs(17), cref(17 * 19);
                CHECK(ftq_test::cpu_decode_f32(&overflow_view, 0, 0, cref.data(), 19 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu grid overflow ref");
                CHECK(ftq_test::cpu_dequant_i8(&overflow_view, 0, 0, ccq.data(), 19, ccs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu grid overflow dq_i8");
                CHECK(metal_dequant_i8_sync(mctx, mt, gcq.data(), gcs.data()) == FTQ_OK, "metal grid overflow dq_i8");
                CHECK(std::memcmp(ccq.data(), gcq.data(), ccq.size()) == 0, "Metal fine_delta=4.0f grid overflow dequant_i8 matches CPU bit-for-bit");
                for (int r = 0; r < 17; r++) {
                    CHECK(std::fabs(ccs[r] - gcs[r]) <= 1e-5f * (1.0f + std::fabs(ccs[r])), "Metal fine_delta=4.0f scales match CPU");
                    for (int c = 0; c < 19; c++) {
                        float approx = (float)gcq[r * 19 + c] * gcs[r];
                        CHECK(std::fabs(approx - cref[r * 19 + c]) <= gcs[r] * 0.55f + 1e-5f,
                              "fine_delta=4.0f row absmax fallback preserves full dynamic range (no saturation error)");
                    }
                }
                ftq_weight_destroy(mt);
#endif

                auto enc_p = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
                auto tvp = enc_p.view();
                CHECK(bind_host_weight(mctx, &tvp, &mt) == FTQ_OK, "metal padded dec tensor");
                std::vector<float> cpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
                std::vector<float> gpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
                CHECK(ftq_test::cpu_decode_f32(&tvp, 0, 0, cpu_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                               FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu padded dec");
                CHECK(metal_decode_f32_sync(mctx, mt, gpu_pad.data(), FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "metal padded dec");
                for (float v : gpu_pad) CHECK(std::isfinite(v), "metal padded decode fills all 32x32 elements");
                CHECK(std::memcmp(cpu_pad.data(), gpu_pad.data(), cpu_pad.size() * sizeof(float)) == 0,
                      "Metal FTQ_DECODE_PADDED bit-identical to CPU");
                ftq_weight_destroy(mt);
            }
            ftq_ctx_destroy(mctx);
            printf("[PASS] 6. Metal GPU bit-exact decode (incl. PADDED), dequant_i8 (4-LUT + 17x19 + off-grid + mixed var-rate), FP32 & overflow-safe FP16 GEMV verified\n");
        }
        extern int ftq_test_metal_interop(void);
        CHECK(ftq_test_metal_interop() == 0, "Metal zero-copy & async MTLCommandBuffer interop");
        extern int ftq_test_metal_moe_dynamic(void);
        CHECK(ftq_test_metal_moe_dynamic() == 0, "Metal dynamic MoE table");
        extern int ftq_test_metal_passthrough(void);
        CHECK(ftq_test_metal_passthrough() == 0, "Metal native FP4/FP8 pass-through");
    }

    return 0;
}
