// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif
#include "test_common.hpp"
#include "test_metal_v2_helpers.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

// Packed QKV must preserve the reduction order of all three standalone projections.
static int test_packed_qkv(ftq_ctx *ctx, const ftq_tensor &tv, ftq_weight *packed, bool sweep) {
    constexpr uint32_t k = 2560, n = 6144;
    ftq_weight *parts[3]{};
    constexpr uint32_t offsets[] = {0, 4096, 5120, n};
    for (unsigned i = 0; i < 3; ++i) {
        ftq_tensor t = tv;
        t.fmt.rows = offsets[i + 1] - offsets[i];
        t.payload += tv.payload_bytes / n * offsets[i];
        t.payload_bytes = tv.payload_bytes / n * t.fmt.rows;
        t.scales = static_cast<const uint8_t *>(tv.scales) + 2 * offsets[i];
        t.scales_bytes = 2 * t.fmt.rows;
        t.signs_out += offsets[i] / 8;
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bd.host_tensor = &t;
        CHECK(ftq_weight_bind(ctx, &bd, &parts[i]) == FTQ_OK, "bind standalone QKV");
    }
    bool equal = true;
    for (uint32_t m : {1u, 2u, 16u, 31u, 64u, 91u, 127u, 191u, 256u, 319u, 384u, 447u, 512u}) {
        if (sweep && m > 2) break;
        std::vector<float> x(m * k), y(m * n), ref(m * 4096);
        uint32_t seed = 314159;
        for (float &v : x) {
            seed = seed * 1664525u + 1013904223u;
            v = float(int(seed >> 24) - 128) / 128;
        }
        const auto run = [&](ftq_weight *w, float *dst) {
            return ftq_metal_test::sync_linear_f32(ctx, w, nullptr, m, x.data(), dst,
                FTQ_PREC_ALLOW_FP16 | (m < 3 ? FTQ_EXEC_DECODE : FTQ_EXEC_PREFILL), nullptr);
        };
        CHECK(run(packed, y.data()) == FTQ_OK, "packed QKV");
        for (unsigned i = 0; i < 3; ++i) {
            CHECK(run(parts[i], ref.data()) == FTQ_OK, "standalone QKV");
            const auto width = offsets[i + 1] - offsets[i];
            for (uint32_t row = 0; row < m; ++row) {
                if (std::memcmp(y.data() + row * n + offsets[i], ref.data() + row * width, width * sizeof(float))) {
                    fprintf(stderr, "QKV mismatch projection=%c batch=%u row=%u rate=%u\n",
                            "QKV"[i], m, row, unsigned(tv.fmt.rate_q3));
                    equal = false;
                    break;
                }
            }
        }
    }
    for (auto *part : parts) ftq_weight_destroy(part);
    CHECK(equal, "packed vs standalone QKV bit parity");
    if (!sweep) printf("[PASS] packed QKV decode and prefill, rate_q3=%u, LUT=%u\n",
                       unsigned(tv.fmt.rate_q3), unsigned(tv.fmt.lut_kind));
    return 0;
}

// Exercise one and two tile rows at the same K and rate, plus the final partial K block.
static int test_rotated_decode(ftq_ctx *ctx, bool sweep) {
    struct Case { uint32_t n, k; uint16_t rate; uint8_t lut; };
    std::vector<Case> cases = {
        {1024, 2560, 24, FTQ_LUT_INT8_1024}, {4096, 2560, 24, FTQ_LUT_INT8_1024},
        {9728, 2560, 32, FTQ_LUT_FP16_1024}, {2560, 4096, 8, FTQ_LUT_INT8_1024},
        {2560, 9728, 53, FTQ_LUT_INT8_1024}, {1024, 2560, 23, FTQ_LUT_FP16_1024},
        {4096, 2560, 41, FTQ_LUT_INT8_1024}, {2560, 9728, 64, FTQ_LUT_FP16_1024},
        // Packed QKV uses a shared input sign vector across projection boundaries.
        {6144, 2560, 24, FTQ_LUT_FP16_1024}, {6144, 2560, 32, FTQ_LUT_INT8_1024},
        // Exercise the short final Down block across all fine-plane layouts.
        {2560, 9728, 16, FTQ_LUT_FP16_1024}, {2560, 9728, 24, FTQ_LUT_INT8_1024},
        {2560, 9728, 39, FTQ_LUT_INT8_1024}, {2560, 9728, 43, FTQ_LUT_FP16_1024},
        {2560, 9728, 61, FTQ_LUT_INT8_1024},
    };
    if (sweep) {
        cases.clear();
        for (uint8_t lut : {FTQ_LUT_INT8_1024, FTQ_LUT_FP16_1024}) {
            for (uint16_t rate = 8; rate <= 64; ++rate) {
                cases.push_back({6144, 2560, rate, lut});
                cases.push_back({9728, 2560, rate, lut});
                cases.push_back({2560, 9728, rate, lut});
            }
        }
    }
    // Capture the exact single-token output. Batch parity alone cannot detect
    // identical changes to the reduction order in both dispatches.
    auto fingerprint = [sweep](const Case &c, const char *op, const std::vector<float> &values) {
        if (!sweep) return;
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(values.data(), static_cast<CC_LONG>(values.size() * sizeof(float)), digest);
        printf("[BITS] %s N=%u K=%u rate_q3=%u LUT=%u ", op, c.n, c.k, unsigned(c.rate), unsigned(c.lut));
        for (unsigned char byte : digest) printf("%02x", unsigned(byte));
        printf("\n");
    };
    double worst = 0, worst_glu = 0;
    size_t glu_cases = 0;
    uint32_t seed = 3729023;
    auto next = [&]() { seed = seed * 1664525u + 1013904223u; return seed ^ (seed >> 15); };
    for (const auto &c : cases) {
        if (sweep) {
            printf("[CASE] N=%u K=%u rate_q3=%u LUT=%u\n", c.n, c.k, unsigned(c.rate), unsigned(c.lut));
        }
        ftq_tensor tv{};
        ftq_format_init(&tv.fmt, c.n, c.k, c.rate);
        ftq_format_set_flags(&tv.fmt, FTQ_FLAG_ROT_BOTH_128);
        ftq_format_set_lut_kind(&tv.fmt, c.lut);
        tv.fmt.scale_kind = FTQ_SCALE_FP16;
        ftq_buffer_sizes sz{};
        CHECK(ftq_encode_sizes(&tv.fmt, nullptr, &sz) == FTQ_OK, "rotated decode sizes");
        std::vector<uint32_t> data(sz.payload_bytes / 4);
        std::generate(data.begin(), data.end(), next);
        std::vector<uint16_t> scales(c.n);
        for (uint32_t r = 0; r < c.n; ++r) scales[r] = uint16_t(0x3400 + r % 2000);
        std::vector<uint8_t> in(c.k / 8, 0x39), out(c.n / 8, 0x53);
        if (sweep || c.n == 6144) {
            std::generate(in.begin(), in.end(), next);
            std::generate(out.begin(), out.end(), next);
        }
        tv.payload = reinterpret_cast<uint8_t *>(data.data());
        tv.payload_bytes = sz.payload_bytes;
        tv.scales = reinterpret_cast<uint8_t *>(scales.data());
        tv.scales_bytes = sz.scales_bytes;
        tv.signs_in = in.data();
        tv.signs_out = out.data();
        tv.lut = ftq_builtin_lut_resolve(c.lut, tv.fmt.lut_id, tv.fmt.lut_version);
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bd.host_tensor = &tv;
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind(ctx, &bd, &w) == FTQ_OK, "rotated decode bind");
        if (c.n == 6144) {
            ftq_ctx_info info{};
            ftq_ctx_info_init(&info);
            CHECK(ftq_ctx_get_info(ctx, &info) == FTQ_OK, "QKV device");
            if (std::strcmp(info.device_name, "Apple M5 Ultra") == 0) {
                CHECK(test_packed_qkv(ctx, tv, w, sweep) == 0, "QKV parity");
            }
        }
        std::vector<float> x(2 * c.k), y(2 * c.n), single(c.n), ref(c.n);
        for (float &v : x) v = float(int(next() >> 24) - 128) / 128;
        auto run = [&](uint32_t batch, const float *src, float *dst) {
            return ftq_metal_test::sync_linear_f32(ctx, w, nullptr, batch, src, dst,
                                                  FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16, nullptr);
        };
        CHECK(run(2, x.data(), y.data()) == FTQ_OK, "rotated decode batch");
        for (uint32_t m = 0; m < 2; ++m) {
            const float *src = x.data() + m * c.k;
            CHECK(run(1, src, single.data()) == FTQ_OK, "rotated decode single");
            fingerprint(c, m == 0 ? "linear0" : "linear1", single);
            CHECK(!std::memcmp(single.data(), y.data() + m * c.n, c.n * sizeof(float)), "decode batch parity");
            CHECK(ftq_test::cpu_gemv_f32(&tv, src, ref.data(), nullptr) == FTQ_OK, "rotated decode CPU");
            double err = 0, norm = 0;
            for (uint32_t i = 0; i < c.n; ++i) {
                double d = double(single[i]) - ref[i];
                err += d * d;
                norm += double(ref[i]) * ref[i];
            }
            CHECK(norm > 0 && err < 1e-8 * norm, "rotated decode relative L2");
            worst = std::max(worst, std::sqrt(err / norm));
        }
        if (c.n == 9728) {
            // Independent gate payload and output rotation, with the same input signs as Up.
            ftq_tensor gate = tv;
            std::vector<uint32_t> gate_data(data.size());
            std::vector<uint8_t> gate_out(out.size());
            std::generate(gate_data.begin(), gate_data.end(), next);
            std::generate(gate_out.begin(), gate_out.end(), next);
            gate.payload = reinterpret_cast<uint8_t *>(gate_data.data());
            gate.signs_out = gate_out.data();
            bd.host_tensor = &gate;
            ftq_weight *wg = nullptr;
            CHECK(ftq_weight_bind(ctx, &bd, &wg) == FTQ_OK, "rotated gate bind");
            ftq_epilogue ep{};
            ftq_epilogue_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            const float *src = x.data() + c.k; // ref holds the last Up output.
            CHECK(ftq_metal_test::sync_linear_f32(ctx, w, wg, 1, src, single.data(),
                  FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16, &ep) == FTQ_OK, "rotated SwiGLU");
            fingerprint(c, "swiglu", single);
            // Two-token decode retains the separate GEMVs and the safe-math epilogue.
            // The single-token fusion must preserve both intermediate reduction trees.
            ftq_ctx_info device{};
            ftq_ctx_info_init(&device);
            CHECK(ftq_ctx_get_info(ctx, &device) == FTQ_OK, "SwiGLU device");
            if (std::strcmp(device.device_name, "Apple M5 Ultra") == 0) {
                for (bool shared : {true, false}) {
                    std::vector<uint8_t> gate_in(in);
                    if (!shared) {
                        ftq_weight_destroy(wg);
                        gate_in[0] ^= 0xa5u;
                        gate.signs_in = gate_in.data();
                        CHECK(ftq_weight_bind(ctx, &bd, &wg) == FTQ_OK, "different Gate signs");
                    }
                    CHECK(ftq_metal_test::sync_linear_f32(ctx, w, wg, 2, x.data(), y.data(),
                          FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16, &ep) == FTQ_OK, "SwiGLU reference");
                    std::vector<float> actual(c.n);
                    CHECK(ftq_metal_test::sync_linear_f32(ctx, w, wg, 1, src, actual.data(),
                          FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16, &ep) == FTQ_OK, "SwiGLU single");
                    if (!shared) fingerprint(c, "swiglu-distinct", actual);
                    CHECK(!std::memcmp(actual.data(), y.data() + c.n, c.n * sizeof(float)), "SwiGLU bit parity");
                }
                gate.signs_in = in.data();
            }
            ftq_weight_destroy(wg);
            std::vector<float> g(c.n);
            CHECK(ftq_test::cpu_gemv_f32(&gate, src, g.data(), nullptr) == FTQ_OK, "gate CPU");
            double err = 0, norm = 0;
            for (uint32_t i = 0; i < c.n; ++i) {
                const double expected = double(ref[i]) * g[i] / (1.0 + std::exp(-double(g[i])));
                const double diff = single[i] - expected;
                err += diff * diff;
                norm += expected * expected;
            }
            CHECK(norm > 0 && err < 1e-8 * norm, "rotated SwiGLU relative L2");
            worst_glu = std::max(worst_glu, std::sqrt(err / norm));
            ++glu_cases;
        }
        ftq_weight_destroy(w);
    }
    if (sweep) {
        CHECK(cases.size() == 342 && glu_cases == 114, "decode sweep coverage");
        printf("[PASS] %zu rotated projections, %zu SwiGLU, max relative L2 %.8g / %.8g\n",
               cases.size(), glu_cases, worst, worst_glu);
    }
    return 0;
}

int ftq_test_metal_suite(void) {
    if (const char *sec = std::getenv("FTQ_METAL_SECTION")) {
        if (std::strcmp(sec, "15f") == 0 || std::strcmp(sec, "18b") == 0) {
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
            const char *selected = std::getenv("FTQ_METAL_SECTION");
            const bool sweep = selected && std::strcmp(selected, "decode-rates") == 0;
            CHECK(test_rotated_decode(mctx, sweep) == 0, "rotated decode projections");
            if (sweep) {
                ftq_ctx_destroy(mctx);
                return 0;
            }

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

            /* Native Packed E2M1 FP4 LUT (1024-byte FTQ_LUT_E2M1_1024): built-in IDs, custom/fit, FP4 NAX matmul2d,
             * Dense M=1..128 + SwiGLU + F16 I/O + W8A8 + Static (dedup & multi-custom-LUT) & Dynamic MoE + Weighted-Reduce */
            {
                ftq_ctx *cctx = nullptr;
                CHECK(ftq_ctx_create_cpu(nullptr, &cctx) == FTQ_OK && cctx != nullptr, "cpu ctx for E2M1 parity");

                const uint16_t e2m1_lids[] = {
                    FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_ID_E2M1_R165,
                    FTQ_LUT_ID_E2M1_P1_ROT, FTQ_LUT_ID_E2M1_P1_UNROT, FTQ_LUT_ID_E2M1_P1_ROT_LO
                };
                const uint16_t e2m1_rates[] = { 8u, 16u, 20u, 23u, 24u, 32u, 48u, 64u };
                for (size_t idx = 0; idx < sizeof(e2m1_rates) / sizeof(e2m1_rates[0]); ++idx) {
                    const uint16_t q3 = e2m1_rates[idx];
                    const uint16_t lid = e2m1_lids[idx % 6u];
                    const uint32_t flg = (idx == 1u) ? FTQ_FLAG_ROT_IN_128
                                       : (idx == 2u) ? FTQ_FLAG_ROT_OUT_128
                                       : (idx == 3u || idx == 5u) ? FTQ_FLAG_ROT_BOTH_128 : 0u;
                    /* Exercise pc % 32 == 0 (FP4 NAX matmul2d) and pc % 32 != 0 (odd 19/48-col fallback) */
                    const uint32_t mR = (idx == 0u) ? 50u : ((idx == 4u) ? 17u : R);
                    const uint32_t mC = (idx == 0u) ? 48u : ((idx == 4u) ? 19u : C);

                    ftq_format fmt{};
                    ftq_format_init(&fmt, mR, mC, q3);
                    fmt.flags = flg;
                    fmt.lut_kind = FTQ_LUT_E2M1_1024;
                    fmt.lut_id = lid;
                    fmt.lut_version = FTQ_LUT_VER_V1;
                    ftq_buffer_sizes sz{};
                    CHECK(ftq_encode_sizes(&fmt, nullptr, &sz) == FTQ_OK, "E2M1 metal encode_sizes");
                    std::vector<uint8_t> pay(sz.payload_bytes), sc(sz.scales_bytes);
                    std::vector<uint8_t> si(sz.signs_in_bytes ? sz.signs_in_bytes : 1u);
                    std::vector<uint8_t> so(sz.signs_out_bytes ? sz.signs_out_bytes : 1u);
                    ftq_encode_opts opts{}; ftq_encode_opts_init(&opts);
                    opts.quality = FTQ_QUALITY_FAST; opts.refine_iters = 2u;
                    size_t ws_b = 0, ws_a = 0;
                    CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, 4u, &ws_b, &ws_a) == FTQ_OK, "E2M1 ws");
                    std::vector<uint8_t> ws_v(ws_b + 64u);
                    void *ws_p = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws_v.data()) + 63u) & ~uintptr_t(63u));
                    ftq_exec ex_cfg{};
                    ex_cfg.ws = ws_p; ex_cfg.ws_bytes = ws_b;
                    ex_cfg.pfor = ftq_pool_parallel_for; ex_cfg.pfor_ctx = pool.raw(); ex_cfg.n_workers = 4u;
                    ftq_encode_out eout{};
                    eout.payload = pay.data(); eout.payload_cap = pay.size();
                    eout.scales = sc.data(); eout.scales_cap = sc.size();
                    eout.signs_in = sz.signs_in_bytes ? si.data() : nullptr; eout.signs_in_cap = sz.signs_in_bytes;
                    eout.signs_out = sz.signs_out_bytes ? so.data() : nullptr; eout.signs_out_cap = sz.signs_out_bytes;
                    CHECK(ftq_encode_f32(&fmt, &opts, W.data(), ptrdiff_t(mC * sizeof(float)), &eout, &ex_cfg) == FTQ_OK,
                          "E2M1 encode");
                    if (eout.fitted_fine_delta > 0.0f) fmt.fine_delta = eout.fitted_fine_delta;

                    ftq_tensor tv{};
                    tv.fmt = fmt;
                    tv.payload = pay.data(); tv.payload_bytes = eout.payload_bytes;
                    tv.scales = sc.data(); tv.scales_bytes = eout.scales_bytes;
                    tv.lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
                    tv.signs_in = sz.signs_in_bytes ? si.data() : nullptr;
                    tv.signs_out = sz.signs_out_bytes ? so.data() : nullptr;
                    uint64_t bsz = 0, wr = 0;
                    CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "E2M1 blob_size");
                    std::vector<uint8_t> blob(bsz);
                    CHECK(ftq_blob_write(&tv, blob.data(), bsz, &wr) == FTQ_OK, "E2M1 blob_write");

                    ftq_weight_bind_desc cbd{}; ftq_weight_bind_desc_init(&cbd);
                    cbd.blob = ftq_buf_ptr(blob.data(), wr);
                    cbd.flags = FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY;
                    ftq_weight *cw = nullptr, *mw = nullptr;
                    CHECK(ftq_weight_bind(cctx, &cbd, &cw) == FTQ_OK, "CPU bind E2M1 blob");

                    ftq_buf m_blob{};
                    CHECK(ftq_metal_test::alloc_shared_buf(mctx, size_t(wr), blob.data(), &m_blob) == FTQ_OK,
                          "Metal E2M1 blob buf");
                    ftq_weight_bind_desc mbd{}; ftq_weight_bind_desc_init(&mbd);
                    mbd.blob = m_blob;
                    mbd.flags = FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY;
                    CHECK(ftq_weight_bind(mctx, &mbd, &mw) == FTQ_OK, "Metal bind E2M1 blob");
                    ftq_metal_test::free_shared_buf(m_blob);

                    /* Stored decode & dequant_i8 bit-exact parity */
                    std::vector<float> cd_f32(size_t(mR) * mC), md_f32(size_t(mR) * mC);
                    CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cd_f32.data(), ptrdiff_t(mC * sizeof(float)),
                                                   FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec E2M1");
                    CHECK(metal_decode_f32_sync(mctx, mw, md_f32.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "mtl dec E2M1");
                    CHECK(std::memcmp(cd_f32.data(), md_f32.data(), cd_f32.size() * sizeof(float)) == 0,
                          "Metal E2M1 KEEP_ROTATED decode bit-identical to CPU");

                    std::vector<int8_t> cq8(size_t(mR) * mC), mq8(size_t(mR) * mC);
                    std::vector<float> csc(mR), msc(mR);
                    CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, cq8.data(), ptrdiff_t(mC), csc.data(),
                                                   FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8 E2M1");
                    CHECK(metal_dequant_i8_sync(mctx, mw, mq8.data(), msc.data()) == FTQ_OK, "mtl dq_i8 E2M1");
                    CHECK(std::memcmp(cq8.data(), mq8.data(), cq8.size()) == 0,
                          "Metal E2M1 dequant_i8 bit-identical to CPU");
                    for (uint32_t r = 0; r < mR; ++r) {
                        CHECK(std::fabs(csc[r] - msc[r]) <= 1e-6f * (1.0f + std::fabs(csc[r])),
                              "Metal E2M1 dequant_i8 scale matches CPU");
                    }

                    /* Dense M=1, M=8, M=64 (strict F32, ALLOW_FP16 / FP4 NAX matmul2d, ALLOW_W8A8, and Packed SwiGLU) */
                    for (uint32_t batch : { 1u, 8u, 64u }) {
                        std::vector<float> bx_h(size_t(batch) * mC);
                        for (size_t i = 0; i < bx_h.size(); ++i) bx_h[i] = x[i % x.size()];
                        for (uint32_t pflg : { 0u, uint32_t(FTQ_PREC_ALLOW_FP16),
                                               uint32_t(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8) }) {
                            std::vector<float> cy(size_t(batch) * mR, 0.0f), my(size_t(batch) * mR, 0.0f);
                            ftq_linear_op cop{}; ftq_linear_op_init(&cop);
                            cop.batch = batch; cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.prec_flags = pflg;
                            cop.x = ftq_buf_ptr(bx_h.data(), bx_h.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                            CHECK(ftq_linear(cctx, nullptr, cw, &cop) == FTQ_OK, "CPU E2M1 linear");
                            CHECK(ftq_metal_test::sync_linear_f32(mctx, mw, nullptr, batch, bx_h.data(), my.data(),
                                                                  pflg, nullptr) == FTQ_OK, "Metal E2M1 linear");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy.size(); ++i) {
                                double d = double(cy[i]) - double(my[i]);
                                err2 += d * d; nrm2 += double(cy[i]) * double(cy[i]);
                            }
                            const double tol = (pflg & FTQ_PREC_ALLOW_W8A8) ? 2e-2 : ((pflg & FTQ_PREC_ALLOW_FP16) ? 2e-3 : 1e-4);
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < tol, "Metal E2M1 linear matches CPU");
                        }

                        if ((mR % 32u) == 0u) {
                            const uint32_t out_r = mR / 2u;
                            std::vector<float> cy_g(size_t(batch) * out_r, 0.0f), my_g(size_t(batch) * out_r, 0.0f);
                            ftq_epilogue epi{}; ftq_epilogue_init(&epi);
                            epi.flags = FTQ_EPI_PACKED_GATE_UP;
                            epi.glu_op = FTQ_GLU_SWIGLU;
                            ftq_linear_op cop{}; ftq_linear_op_init(&cop);
                            cop.batch = batch; cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.prec_flags = FTQ_PREC_ALLOW_FP16;
                            cop.x = ftq_buf_ptr(bx_h.data(), bx_h.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy_g.data(), cy_g.size() * sizeof(float));
                            cop.epilogue = &epi;
                            CHECK(ftq_linear(cctx, nullptr, cw, &cop) == FTQ_OK, "CPU E2M1 packed SwiGLU");
                            CHECK(ftq_metal_test::sync_linear_f32(mctx, mw, nullptr, batch, bx_h.data(), my_g.data(),
                                                                  FTQ_PREC_ALLOW_FP16, &epi) == FTQ_OK,
                                  "Metal E2M1 packed SwiGLU");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy_g.size(); ++i) {
                                double d = double(cy_g[i]) - double(my_g[i]);
                                err2 += d * d; nrm2 += double(cy_g[i]) * double(cy_g[i]);
                            }
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 3e-3, "Metal E2M1 packed SwiGLU matches CPU");
                        }
                    }

                    /* F16 I/O GEMV (gemv_f16_fast when unrotated & aligned) */
                    if (flg == 0u && (mR % 16u) == 0u && (mC % 16u) == 0u) {
                        std::vector<uint16_t> x16(mC, 0x3C00u), y16_s(mR, 0u), y16_f(mR, 0u);
                        CHECK(metal_gemv_f16_sync(mctx, mw, x16.data(), y16_s.data(), 0u) == FTQ_OK, "E2M1 gemv_f16 strict");
                        CHECK(metal_gemv_f16_sync(mctx, mw, x16.data(), y16_f.data(), FTQ_PREC_ALLOW_FP16) == FTQ_OK,
                              "E2M1 gemv_f16 fast");
                        for (uint32_t r = 0; r < mR; ++r) {
                            CHECK((y16_f[r] & 0x7C00u) != 0x7C00u &&
                                  std::abs(int(y16_s[r]) - int(y16_f[r])) <= 4,
                                  "E2M1 gemv_f16_fast matches strict F32 accum");
                        }
                    }

                    ftq_weight_destroy(mw);

                    /* Also verify opt-in Metal 4.1 FP4 NAX matmul2d (FTQ_METAL_FP4_TENSOR=1) & 1 KB CLUT SWAR (FTQ_METAL_E2M1_CLUT=1) */
                    if (idx == 3u) {
                        setenv("FTQ_METAL_FP4_TENSOR", "1", 1);
                        setenv("FTQ_METAL_E2M1_CLUT", "1", 1);
                        ftq_buf m_blob2{};
                        CHECK(ftq_metal_test::alloc_shared_buf(mctx, size_t(wr), blob.data(), &m_blob2) == FTQ_OK,
                              "Metal E2M1 opt blob buf");
                        ftq_weight_bind_desc mbd2{}; ftq_weight_bind_desc_init(&mbd2);
                        mbd2.blob = m_blob2;
                        mbd2.flags = FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY;
                        ftq_weight *mw2 = nullptr;
                        CHECK(ftq_weight_bind(mctx, &mbd2, &mw2) == FTQ_OK, "Metal bind E2M1 opt");
                        ftq_metal_test::free_shared_buf(m_blob2);
                        for (uint32_t batch : { 1u, 64u }) {
                            std::vector<float> bx_h(size_t(batch) * mC);
                            for (size_t i = 0; i < bx_h.size(); ++i) bx_h[i] = x[i % x.size()];
                            std::vector<float> cy(size_t(batch) * mR, 0.0f), my(size_t(batch) * mR, 0.0f);
                            ftq_linear_op cop{}; ftq_linear_op_init(&cop);
                            cop.batch = batch; cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.prec_flags = FTQ_PREC_ALLOW_FP16;
                            cop.x = ftq_buf_ptr(bx_h.data(), bx_h.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                            CHECK(ftq_linear(cctx, nullptr, cw, &cop) == FTQ_OK, "CPU E2M1 opt ref");
                            CHECK(ftq_metal_test::sync_linear_f32(mctx, mw2, nullptr, batch, bx_h.data(), my.data(),
                                                                  FTQ_PREC_ALLOW_FP16, nullptr) == FTQ_OK,
                                  "Metal E2M1 FP4 NAX + CLUT SWAR");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy.size(); ++i) {
                                double d = double(cy[i]) - double(my[i]);
                                err2 += d * d; nrm2 += double(cy[i]) * double(cy[i]);
                            }
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 2e-3, "Metal E2M1 FP4 NAX + CLUT matches CPU");
                        }
                        ftq_weight_destroy(mw2);
                        unsetenv("FTQ_METAL_FP4_TENSOR");
                        unsetenv("FTQ_METAL_E2M1_CLUT");
                    }

                    ftq_weight_destroy(cw);
                }

                /* Static MoE E2M1 tests: (A) E=64 shared custom 1024B LUT deduplication + WEIGHTED_REDUCE,
                 * and (B) E=8 distinct per-expert custom 1024B LUTs across T=1, T=32 (tile_m=32), T=96 (tile_m=64) */
                for (int distinct_luts : { 0, 1 }) {
                    const uint32_t E = distinct_luts ? 8u : 64u;
                    const uint32_t mr = 64u, mc = 128u;
                    const uint16_t mq3 = distinct_luts ? 20u : 32u; /* 2.5 bpw (fb=0 FP4 tensor) & 4.0 bpw (fb=2 w_reduce dedup!) */
                    std::vector<uint8_t> packed_blobs;
                    std::vector<uint8_t> hdrs64(size_t(E) * 64u);
                    const auto *base_s150 = static_cast<const uint8_t *>(
                        ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_VER_V1));
                    for (uint32_t e = 0; e < E; ++e) {
                        std::vector<uint8_t> cust(base_s150, base_s150 + 1024u);
                        if (distinct_luts) {
                            for (size_t i = 0; i < 1024u; ++i) {
                                uint8_t ca = uint8_t((cust[i] + e) & 7u);
                                uint8_t cb = uint8_t((((cust[i] >> 4u) & 7u) + 2u * e) & 7u);
                                cust[i] = uint8_t(ca | (cb << 4u));
                            }
                        }
                        std::vector<float> we(size_t(mr) * mc);
                        for (size_t i = 0; i < we.size(); ++i) we[i] = W[(i + e * 37u) % W.size()];
                        ftq_format ef{}; ftq_format_init(&ef, mr, mc, mq3);
                        ef.flags = FTQ_FLAG_CUSTOM_LUT;
                        ef.lut_kind = FTQ_LUT_E2M1_1024;
                        ef.lut_id = FTQ_LUT_ID_CUSTOM;
                        ef.lut_version = FTQ_LUT_VER_CUSTOM;
                        ftq_buffer_sizes esz{};
                        CHECK(ftq_encode_sizes(&ef, nullptr, &esz) == FTQ_OK, "MoE E2M1 encode_sizes");
                        std::vector<uint8_t> epay(esz.payload_bytes), esc(esz.scales_bytes);
                        ftq_encode_opts eopts{}; ftq_encode_opts_init(&eopts);
                        eopts.quality = FTQ_QUALITY_FAST; eopts.refine_iters = 1u;
                        size_t wsb = 0, wsa = 0;
                        CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &ef, &eopts, 1u, &wsb, &wsa) == FTQ_OK, "MoE E2M1 ws");
                        std::vector<uint8_t> wsv(wsb + 64u);
                        void *wsp = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(wsv.data()) + 63u) & ~uintptr_t(63u));
                        ftq_exec eex{}; eex.ws = wsp; eex.ws_bytes = wsb; eex.n_workers = 1u;
                        ftq_encode_out eo{};
                        eo.payload = epay.data(); eo.payload_cap = epay.size();
                        eo.scales = esc.data(); eo.scales_cap = esc.size();
                        eo.lut_out = cust.data(); eo.lut_cap = 1024u;
                        CHECK(ftq_encode_f32(&ef, &eopts, we.data(), ptrdiff_t(mc * sizeof(float)), &eo, &eex) == FTQ_OK,
                              "MoE E2M1 encode");
                        if (eo.fitted_fine_delta > 0.0f) ef.fine_delta = eo.fitted_fine_delta;
                        ftq_tensor etv{};
                        etv.fmt = ef;
                        etv.payload = epay.data(); etv.payload_bytes = eo.payload_bytes;
                        etv.scales = esc.data(); etv.scales_bytes = eo.scales_bytes;
                        etv.lut = cust.data();
                        uint64_t bsz = 0, wr = 0;
                        CHECK(ftq_blob_size(&etv, &bsz) == FTQ_OK, "MoE E2M1 blob_size");
                        std::vector<uint8_t> eb(bsz);
                        CHECK(ftq_blob_write(&etv, eb.data(), bsz, &wr) == FTQ_OK, "MoE E2M1 blob_write");
                        std::memcpy(hdrs64.data() + size_t(e) * 64u, eb.data(), 64u);
                        packed_blobs.insert(packed_blobs.end(), eb.begin(), eb.end());
                    }

                    ftq_moe_part_desc cpd{}; ftq_moe_part_desc_init(&cpd);
                    cpd.base = ftq_buf_ptr(packed_blobs.data(), packed_blobs.size());
                    ftq_moe_table_desc ctd{}; ftq_moe_table_desc_init(&ctd);
                    ctd.mode = FTQ_MOE_TABLE_STATIC; ctd.n_slots = E; ctd.n_parts = 1u; ctd.parts = &cpd;
                    ctd.host_headers64 = hdrs64.data();
                    ftq_moe_table *ctbl = nullptr;
                    CHECK(ftq_moe_table_create(cctx, &ctd, &ctbl) == FTQ_OK, "CPU MoE table E2M1");

                    ftq_buf g_blob{};
                    CHECK(ftq_metal_test::alloc_shared_buf(mctx, packed_blobs.size(), packed_blobs.data(), &g_blob) == FTQ_OK,
                          "Metal MoE blob buf");
                    ftq_moe_part_desc mpd{}; ftq_moe_part_desc_init(&mpd);
                    mpd.base = g_blob;
                    ftq_moe_table_desc mtd{}; ftq_moe_table_desc_init(&mtd);
                    mtd.mode = FTQ_MOE_TABLE_STATIC; mtd.n_slots = E; mtd.n_parts = 1u; mtd.parts = &mpd;
                    mtd.host_headers64 = hdrs64.data();
                    ftq_moe_table *mtbl = nullptr;
                    CHECK(ftq_moe_table_create(mctx, &mtd, &mtbl) == FTQ_OK, "Metal MoE table E2M1");

                    for (uint32_t nt : { 1u, 32u, 96u }) {
                        const uint32_t tk = 4u;
                        std::vector<int32_t> ids(size_t(nt) * tk);
                        std::vector<float> probs(size_t(nt) * tk);
                        std::vector<float> mx_in(size_t(nt) * mc);
                        for (uint32_t t = 0; t < nt; ++t) {
                            for (uint32_t k = 0; k < tk; ++k) {
                                ids[size_t(t) * tk + k] = int32_t((t * 3u + k) % E);
                                probs[size_t(t) * tk + k] = 0.25f;
                            }
                            for (uint32_t c = 0; c < mc; ++c) mx_in[size_t(t) * mc + c] = x[(t * 17u + c) % x.size()];
                        }

                        /* (1) SLOTS + Packed SwiGLU */
                        for (int swiglu : { 0, 1 }) {
                            const uint32_t out_r = swiglu ? (mr / 2u) : mr;
                            std::vector<float> cy(size_t(nt) * tk * out_r, 0.0f), my(size_t(nt) * tk * out_r, 0.0f);
                            ftq_epilogue epi{}; ftq_epilogue_init(&epi);
                            if (swiglu) { epi.flags = FTQ_EPI_PACKED_GATE_UP; epi.glu_op = FTQ_GLU_SWIGLU; }
                            ftq_moe_routed_op cop{}; ftq_moe_routed_op_init(&cop);
                            cop.n_tokens = nt; cop.top_k = tk; cop.n_x_slots = 1u;
                            cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.prec_flags = FTQ_PREC_ALLOW_FP16;
                            cop.output_mode = FTQ_MOE_OUT_SLOTS;
                            cop.ids = ftq_buf_ptr(ids.data(), ids.size() * sizeof(int32_t));
                            cop.x = ftq_buf_ptr(mx_in.data(), mx_in.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                            cop.epilogue = swiglu ? &epi : nullptr;
                            CHECK(ftq_moe_routed(cctx, nullptr, ftq_proj(ctbl, 0u), &cop) == FTQ_OK, "CPU MoE E2M1");
                            CHECK(ftq_metal_test::sync_moe_routed_f32(
                                      mctx, ftq_proj(mtbl, 0u), ftq_proj(nullptr, 0u), nt, tk, 1u,
                                      ids.data(), mx_in.data(), nullptr, my.data(),
                                      FTQ_MOE_OUT_SLOTS, FTQ_PREC_ALLOW_FP16, swiglu ? &epi : nullptr) == FTQ_OK,
                                  "Metal MoE E2M1");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy.size(); ++i) {
                                double d = double(cy[i]) - double(my[i]);
                                err2 += d * d; nrm2 += double(cy[i]) * double(cy[i]);
                            }
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 3e-3, "Metal MoE E2M1 matches CPU");
                        }

                        /* (2) WEIGHTED_REDUCE (verifies custom LUT deduplication on E=64 fb=2 AND distinct LUTs on E=8 fb=0!) */
                        if (nt <= 8u) {
                            std::vector<float> mx_tk(size_t(nt) * tk * mc);
                            for (uint32_t t = 0; t < nt; ++t) {
                                for (uint32_t k = 0; k < tk; ++k) {
                                    std::memcpy(&mx_tk[(size_t(t) * tk + k) * mc], &mx_in[size_t(t) * mc], mc * sizeof(float));
                                }
                            }
                            std::vector<float> cy_r(size_t(nt) * mr, 0.0f), my_r(size_t(nt) * mr, 0.0f);
                            ftq_moe_routed_op cop{}; ftq_moe_routed_op_init(&cop);
                            cop.n_tokens = nt; cop.top_k = tk; cop.n_x_slots = tk;
                            cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.prec_flags = FTQ_PREC_ALLOW_FP16;
                            cop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                            cop.ids = ftq_buf_ptr(ids.data(), ids.size() * sizeof(int32_t));
                            cop.x = ftq_buf_ptr(mx_tk.data(), mx_tk.size() * sizeof(float));
                            cop.probs = ftq_buf_ptr(probs.data(), probs.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy_r.data(), cy_r.size() * sizeof(float));
                            CHECK(ftq_moe_routed(cctx, nullptr, ftq_proj(ctbl, 0u), &cop) == FTQ_OK, "CPU MoE E2M1 w_reduce");
                            CHECK(ftq_metal_test::sync_moe_routed_f32(
                                      mctx, ftq_proj(mtbl, 0u), ftq_proj(nullptr, 0u), nt, tk, tk,
                                      ids.data(), mx_tk.data(), probs.data(), my_r.data(),
                                      FTQ_MOE_OUT_WEIGHTED_REDUCE, FTQ_PREC_ALLOW_FP16, nullptr) == FTQ_OK,
                                  "Metal MoE E2M1 w_reduce");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy_r.size(); ++i) {
                                double d = double(cy_r[i]) - double(my_r[i]);
                                err2 += d * d; nrm2 += double(cy_r[i]) * double(cy_r[i]);
                            }
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 1e-3, "Metal MoE E2M1 weighted_reduce matches CPU");
                        }
                    }

                    ftq_moe_table_destroy(mtbl);
                    ftq_metal_test::free_shared_buf(g_blob);
                    ftq_moe_table_destroy(ctbl);
                }

                /* (C) Round-2 TDD Regression Suite:
                 *   M1: check_fp16_mma_safe binary16 half(fine_delta) rounding +Inf guard (fb=2,3,4,6)
                 *   M2: odd rows=257 MoE r4_s8 uniform threadgroup_barrier safety (T=1, 2)
                 *   M3: E=72 (>64 KB) distinct custom E2M1 LUTs across SLOTS, SwiGLU, and WEIGHTED_REDUCE (T=1, 32, 96)
                 *       + ROT_IN_128 WEIGHTED_REDUCE capability & ftq_op_check unification
                 *   M4: 4096x2560 ROT_BOTH_128 E2M1 Split-K (2.0, 2.5, 3.0 bpw; M=2, 4, 16, 128) */
                {
                    /* M1: binary16 half(fine_delta) rounding overflow cases */
                    struct Fp16RoundCase { uint16_t q3; float delta; };
                    const Fp16RoundCase rcases[] = {
                        { 32u, 43668.0f }, /* fb=2: half(43668)=43680, 1.5*43680 = 65520 > 65504 -> +Inf in FP16 */
                        { 40u, 18715.0f }, /* fb=3: half(18715)=18720, 3.5*18720 = 65520 > 65504 -> +Inf in FP16 */
                        { 48u,  8733.5f }, /* fb=4: half(8733.5)=8736, 7.5*8736  = 65520 > 65504 -> +Inf in FP16 */
                        { 64u,  2079.4f }, /* fb=6: half(2079.4)=2080, 31.5*2080 = 65520 > 65504 -> +Inf in FP16 */
                    };
                    for (const auto &rc : rcases) {
                        const uint32_t tr = 32u, tc = 128u, mb = 16u;
                        auto enc_ov = ftq::encode_f32(W.data(), tr, tc, rc.q3, 0u, FTQ_QUALITY_FAST, &pool,
                                                      nullptr, FTQ_LUT_E2M1_1024);
                        enc_ov.fmt.fine_delta = rc.delta;
                        std::fill(enc_ov.payload.begin(), enc_ov.payload.end(), uint8_t(0xFFu));
                        ftq_tensor tv_ov = enc_ov.view();
                        uint64_t bsz = 0, wr = 0;
                        CHECK(ftq_blob_size(&tv_ov, &bsz) == FTQ_OK, "M1 blob_size");
                        std::vector<uint8_t> b_ov(bsz);
                        CHECK(ftq_blob_write(&tv_ov, b_ov.data(), bsz, &wr) == FTQ_OK, "M1 blob_write");
                        ftq_weight_bind_desc cbd{}; ftq_weight_bind_desc_init(&cbd);
                        cbd.blob = ftq_buf_ptr(b_ov.data(), wr);
                        cbd.flags = FTQ_BIND_VERIFY_CRC;
                        ftq_weight *cw_ov = nullptr, *mw_ov = nullptr;
                        CHECK(ftq_weight_bind(cctx, &cbd, &cw_ov) == FTQ_OK, "M1 CPU bind");
                        ftq_buf mbuf_ov{};
                        CHECK(ftq_metal_test::alloc_shared_buf(mctx, wr, b_ov.data(), &mbuf_ov) == FTQ_OK, "M1 mtl buf");
                        ftq_weight_bind_desc mbd{}; ftq_weight_bind_desc_init(&mbd);
                        mbd.blob = mbuf_ov; mbd.flags = FTQ_BIND_VERIFY_CRC;
                        CHECK(ftq_weight_bind(mctx, &mbd, &mw_ov) == FTQ_OK, "M1 Metal bind");
                        ftq_weight_info wi{}; ftq_weight_info_init(&wi);
                        CHECK(ftq_weight_get_info(mw_ov, &wi) == FTQ_OK, "M1 weight_get_info");
                        CHECK((wi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u,
                              "M1 binary16 rounding +Inf delta must NOT be marked FP16_SAFE");
                        std::vector<float> xb(size_t(mb) * tc, 0.25f), cy(size_t(mb) * tr, 0.0f), my(size_t(mb) * tr, 0.0f);
                        ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                        lop.batch = mb; lop.x_dtype = FTQ_DTYPE_F32; lop.y_dtype = FTQ_DTYPE_F32;
                        lop.prec_flags = FTQ_PREC_ALLOW_FP16;
                        lop.x = ftq_buf_ptr(xb.data(), xb.size() * sizeof(float));
                        lop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                        CHECK(ftq_linear(cctx, nullptr, cw_ov, &lop) == FTQ_OK, "M1 CPU linear");
                        CHECK(ftq_metal_test::sync_linear_f32(mctx, mw_ov, nullptr, mb, xb.data(), my.data(),
                                                              FTQ_PREC_ALLOW_FP16, nullptr) == FTQ_OK,
                              "M1 Metal linear");
                        bool all_finite = true;
                        double max_rel = 0.0;
                        for (size_t i = 0; i < my.size(); ++i) {
                            if (!std::isfinite(my[i])) all_finite = false;
                            double d = std::fabs(double(my[i]) - double(cy[i])) / (std::fabs(double(cy[i])) + 1.0);
                            if (d > max_rel) max_rel = d;
                        }
                        CHECK(all_finite && max_rel < 1e-4, "M1 Metal linear finite & matches CPU (no +Inf FP16 overflow)");
                        ftq_weight_destroy(mw_ov);
                        ftq_metal_test::free_shared_buf(mbuf_ov);
                        ftq_weight_destroy(cw_ov);
                    }

                    /* M2: odd rows=257 MoE r4_s8 uniform threadgroup_barrier safety */
                    {
                        const uint32_t E = 8u, mr = 257u, mc = 128u, tk = 4u;
                        std::vector<uint8_t> packed_blobs;
                        std::vector<uint8_t> hdrs64(size_t(E) * 64u);
                        std::vector<float> we(size_t(mr) * mc);
                        for (uint32_t e = 0; e < E; ++e) {
                            for (size_t i = 0; i < we.size(); ++i) we[i] = W[(i + e * 53u) % W.size()];
                            auto enc_e = ftq::encode_f32(we.data(), mr, mc, 16u, 0u, FTQ_QUALITY_FAST, &pool,
                                                         nullptr, FTQ_LUT_E2M1_1024);
                            ftq_tensor etv = enc_e.view();
                            uint64_t bsz = 0, wr = 0;
                            CHECK(ftq_blob_size(&etv, &bsz) == FTQ_OK, "M2 blob_size");
                            std::vector<uint8_t> eb(bsz);
                            CHECK(ftq_blob_write(&etv, eb.data(), bsz, &wr) == FTQ_OK, "M2 blob_write");
                            std::memcpy(hdrs64.data() + size_t(e) * 64u, eb.data(), 64u);
                            packed_blobs.insert(packed_blobs.end(), eb.begin(), eb.end());
                        }
                        ftq_moe_part_desc cpd{}; ftq_moe_part_desc_init(&cpd);
                        cpd.base = ftq_buf_ptr(packed_blobs.data(), packed_blobs.size());
                        ftq_moe_table_desc ctd{}; ftq_moe_table_desc_init(&ctd);
                        ctd.mode = FTQ_MOE_TABLE_STATIC; ctd.n_slots = E; ctd.n_parts = 1u; ctd.parts = &cpd;
                        ctd.host_headers64 = hdrs64.data();
                        ftq_moe_table *ctbl = nullptr;
                        CHECK(ftq_moe_table_create(cctx, &ctd, &ctbl) == FTQ_OK, "M2 CPU MoE");
                        ftq_buf g_blob{};
                        CHECK(ftq_metal_test::alloc_shared_buf(mctx, packed_blobs.size(), packed_blobs.data(), &g_blob) == FTQ_OK,
                              "M2 mtl buf");
                        ftq_moe_part_desc mpd{}; ftq_moe_part_desc_init(&mpd); mpd.base = g_blob;
                        ftq_moe_table_desc mtd{}; ftq_moe_table_desc_init(&mtd);
                        mtd.mode = FTQ_MOE_TABLE_STATIC; mtd.n_slots = E; mtd.n_parts = 1u; mtd.parts = &mpd;
                        mtd.host_headers64 = hdrs64.data();
                        ftq_moe_table *mtbl = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &mtd, &mtbl) == FTQ_OK, "M2 Metal MoE");
                        for (uint32_t nt : { 1u, 2u }) {
                            std::vector<int32_t> ids(size_t(nt) * tk);
                            std::vector<float> mx_in(size_t(nt) * mc);
                            for (uint32_t t = 0; t < nt; ++t) {
                                for (uint32_t k = 0; k < tk; ++k) ids[size_t(t) * tk + k] = int32_t((t + k) % E);
                                for (uint32_t c = 0; c < mc; ++c) mx_in[size_t(t) * mc + c] = x[(t * 11u + c) % x.size()];
                            }
                            std::vector<float> cy(size_t(nt) * tk * mr, 0.0f), my(size_t(nt) * tk * mr, 0.0f);
                            ftq_moe_routed_op cop{}; ftq_moe_routed_op_init(&cop);
                            cop.n_tokens = nt; cop.top_k = tk; cop.n_x_slots = 1u;
                            cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.output_mode = FTQ_MOE_OUT_SLOTS;
                            cop.ids = ftq_buf_ptr(ids.data(), ids.size() * sizeof(int32_t));
                            cop.x = ftq_buf_ptr(mx_in.data(), mx_in.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                            CHECK(ftq_moe_routed(cctx, nullptr, ftq_proj(ctbl, 0u), &cop) == FTQ_OK, "M2 CPU routed");
                            CHECK(ftq_metal_test::sync_moe_routed_f32(
                                      mctx, ftq_proj(mtbl, 0u), ftq_proj(nullptr, 0u), nt, tk, 1u,
                                      ids.data(), mx_in.data(), nullptr, my.data(),
                                      FTQ_MOE_OUT_SLOTS, FTQ_PREC_F32, nullptr) == FTQ_OK,
                                  "M2 Metal routed r4_s8 rows=257");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy.size(); ++i) {
                                double d = double(cy[i]) - double(my[i]);
                                err2 += d * d; nrm2 += double(cy[i]) * double(cy[i]);
                            }
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 1e-4, "M2 rows=257 r4_s8 matches CPU");
                        }
                        ftq_moe_table_destroy(mtbl);
                        ftq_metal_test::free_shared_buf(g_blob);
                        ftq_moe_table_destroy(ctbl);
                    }

                    /* M3a: ROT_IN_128 MoE table must NOT advertise FTQ_MOE_CAP_WEIGHTED_REDUCE and op_check must reject */
                    {
                        auto enc_ri = ftq::encode_f32(W.data(), 32u, 128u, 16u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST,
                                                      &pool, nullptr, FTQ_LUT_E2M1_1024);
                        ftq_tensor tv_ri = enc_ri.view();
                        uint64_t bsz = 0, wr = 0;
                        CHECK(ftq_blob_size(&tv_ri, &bsz) == FTQ_OK, "M3a blob_size");
                        std::vector<uint8_t> b_ri(bsz);
                        CHECK(ftq_blob_write(&tv_ri, b_ri.data(), bsz, &wr) == FTQ_OK, "M3a blob_write");
                        ftq_buf g_ri{};
                        CHECK(ftq_metal_test::alloc_shared_buf(mctx, wr, b_ri.data(), &g_ri) == FTQ_OK, "M3a mtl buf");
                        ftq_moe_part_desc mpd{}; ftq_moe_part_desc_init(&mpd); mpd.base = g_ri;
                        ftq_moe_table_desc mtd{}; ftq_moe_table_desc_init(&mtd);
                        mtd.mode = FTQ_MOE_TABLE_STATIC; mtd.n_slots = 1u; mtd.n_parts = 1u; mtd.parts = &mpd;
                        mtd.host_headers64 = b_ri.data();
                        ftq_moe_table *mtbl_ri = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &mtd, &mtbl_ri) == FTQ_OK, "M3a Metal MoE ROT_IN_128");
                        ftq_moe_table_info minfo{}; ftq_moe_table_info_init(&minfo);
                        CHECK(ftq_moe_table_get_info(mtbl_ri, 0u, &minfo) == FTQ_OK, "M3a get_info");
                        CHECK((minfo.caps & FTQ_MOE_CAP_WEIGHTED_REDUCE) == 0u,
                              "M3a ROT_IN_128 table does not advertise FTQ_MOE_CAP_WEIGHTED_REDUCE");
                        ftq_moe_routed_op wrop{}; ftq_moe_routed_op_init(&wrop);
                        wrop.n_tokens = 1u; wrop.top_k = 1u; wrop.n_x_slots = 1u;
                        wrop.x_dtype = FTQ_DTYPE_F32; wrop.y_dtype = FTQ_DTYPE_F32;
                        wrop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                        wrop.ids = g_ri; wrop.x = g_ri; wrop.probs = g_ri; wrop.y = g_ri;
                        ftq_op_check_arg carg{}; ftq_op_check_arg_init(&carg, FTQ_OP_MOE_ROUTED);
                        carg.moe_proj = ftq_proj(mtbl_ri, 0u);
                        carg.op_desc = &wrop;
                        ftq_op_requirements req{}; ftq_op_requirements_init(&req);
                        CHECK(ftq_op_check(mctx, &carg, &req) == FTQ_OK && req.supported == 0u,
                              "M3a ftq_op_check rejects WEIGHTED_REDUCE on ROT_IN_128 MoE table");
                        ftq_moe_table_destroy(mtbl_ri);
                        ftq_metal_test::free_shared_buf(g_ri);
                    }

                    /* M3b: E=72 distinct per-expert custom 1024B E2M1 LUTs (72 KB > 64 KB constant buffer limit)
                     * across SLOTS, SLOTS+SwiGLU, and WEIGHTED_REDUCE at T=1, 32, 96! */
                    {
                        const uint32_t E = 72u, mr = 64u, mc = 128u, tk = 4u;
                        std::vector<uint8_t> packed_blobs;
                        std::vector<uint8_t> hdrs64(size_t(E) * 64u);
                        const auto *base_s150 = static_cast<const uint8_t *>(
                            ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_VER_V1));
                        for (uint32_t e = 0; e < E; ++e) {
                            std::vector<uint8_t> cust(base_s150, base_s150 + 1024u);
                            /* Stamp unique E2M1 pattern into entry e so all 72 custom LUTs are 100% distinct */
                            cust[e] = uint8_t(((e + 1u) & 7u) | ((((e / 7u) + 1u) & 7u) << 4u));
                            cust[(e * 13u + 100u) & 1023u] ^= uint8_t(((e & 3u) + 1u));
                            std::vector<float> we(size_t(mr) * mc);
                            for (size_t i = 0; i < we.size(); ++i) we[i] = W[(i + e * 29u) % W.size()];
                            ftq_format ef{}; ftq_format_init(&ef, mr, mc, 16u);
                            ef.flags = FTQ_FLAG_CUSTOM_LUT;
                            ef.lut_kind = FTQ_LUT_E2M1_1024;
                            ef.lut_id = FTQ_LUT_ID_CUSTOM;
                            ef.lut_version = FTQ_LUT_VER_CUSTOM;
                            ftq_buffer_sizes esz{};
                            CHECK(ftq_encode_sizes(&ef, nullptr, &esz) == FTQ_OK, "M3b encode_sizes");
                            std::vector<uint8_t> epay(esz.payload_bytes), esc(esz.scales_bytes);
                            ftq_encode_opts eopts{}; ftq_encode_opts_init(&eopts);
                            eopts.quality = FTQ_QUALITY_FAST; eopts.refine_iters = 1u;
                            size_t wsb = 0, wsa = 0;
                            CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &ef, &eopts, 1u, &wsb, &wsa) == FTQ_OK, "M3b ws");
                            std::vector<uint8_t> wsv(wsb + 64u);
                            void *wsp = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(wsv.data()) + 63u) & ~uintptr_t(63u));
                            ftq_exec eex{}; eex.ws = wsp; eex.ws_bytes = wsb; eex.n_workers = 1u;
                            ftq_encode_out eo{};
                            eo.payload = epay.data(); eo.payload_cap = epay.size();
                            eo.scales = esc.data(); eo.scales_cap = esc.size();
                            eo.lut_out = cust.data(); eo.lut_cap = 1024u;
                            CHECK(ftq_encode_f32(&ef, &eopts, we.data(), ptrdiff_t(mc * sizeof(float)), &eo, &eex) == FTQ_OK,
                                  "M3b encode");
                            ftq_tensor etv{};
                            etv.fmt = ef;
                            etv.payload = epay.data(); etv.payload_bytes = eo.payload_bytes;
                            etv.scales = esc.data(); etv.scales_bytes = eo.scales_bytes;
                            etv.lut = cust.data();
                            uint64_t bsz = 0, wr = 0;
                            CHECK(ftq_blob_size(&etv, &bsz) == FTQ_OK, "M3b blob_size");
                            std::vector<uint8_t> eb(bsz);
                            CHECK(ftq_blob_write(&etv, eb.data(), bsz, &wr) == FTQ_OK, "M3b blob_write");
                            std::memcpy(hdrs64.data() + size_t(e) * 64u, eb.data(), 64u);
                            packed_blobs.insert(packed_blobs.end(), eb.begin(), eb.end());
                        }
                        ftq_moe_part_desc cpd{}; ftq_moe_part_desc_init(&cpd);
                        cpd.base = ftq_buf_ptr(packed_blobs.data(), packed_blobs.size());
                        ftq_moe_table_desc ctd{}; ftq_moe_table_desc_init(&ctd);
                        ctd.mode = FTQ_MOE_TABLE_STATIC; ctd.n_slots = E; ctd.n_parts = 1u; ctd.parts = &cpd;
                        ctd.host_headers64 = hdrs64.data();
                        ftq_moe_table *ctbl = nullptr;
                        CHECK(ftq_moe_table_create(cctx, &ctd, &ctbl) == FTQ_OK, "M3b CPU MoE E=72");
                        ftq_buf g_blob{};
                        CHECK(ftq_metal_test::alloc_shared_buf(mctx, packed_blobs.size(), packed_blobs.data(), &g_blob) == FTQ_OK,
                              "M3b mtl buf E=72");
                        ftq_moe_part_desc mpd{}; ftq_moe_part_desc_init(&mpd); mpd.base = g_blob;
                        ftq_moe_table_desc mtd{}; ftq_moe_table_desc_init(&mtd);
                        mtd.mode = FTQ_MOE_TABLE_STATIC; mtd.n_slots = E; mtd.n_parts = 1u; mtd.parts = &mpd;
                        mtd.host_headers64 = hdrs64.data();
                        ftq_moe_table *mtbl = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &mtd, &mtbl) == FTQ_OK, "M3b Metal MoE E=72");

                        for (uint32_t nt : { 1u, 32u, 96u }) {
                            std::vector<int32_t> ids(size_t(nt) * tk);
                            std::vector<float> probs(size_t(nt) * tk);
                            std::vector<float> mx_in(size_t(nt) * mc);
                            std::vector<float> mx_tk(size_t(nt) * tk * mc);
                            for (uint32_t t = 0; t < nt; ++t) {
                                for (uint32_t k = 0; k < tk; ++k) {
                                    ids[size_t(t) * tk + k] = int32_t((t * 17u + k * 19u) % E);
                                    probs[size_t(t) * tk + k] = 0.1f * float(k + 1u);
                                }
                                for (uint32_t c = 0; c < mc; ++c) mx_in[size_t(t) * mc + c] = x[(t * 13u + c) % x.size()];
                                for (uint32_t k = 0; k < tk; ++k) {
                                    std::memcpy(&mx_tk[(size_t(t) * tk + k) * mc], &mx_in[size_t(t) * mc], mc * sizeof(float));
                                }
                            }
                            for (int swiglu : { 0, 1 }) {
                                const uint32_t out_r = swiglu ? (mr / 2u) : mr;
                                std::vector<float> cy(size_t(nt) * tk * out_r, 0.0f), my(size_t(nt) * tk * out_r, 0.0f);
                                ftq_epilogue epi{}; ftq_epilogue_init(&epi);
                                if (swiglu) { epi.flags = FTQ_EPI_PACKED_GATE_UP; epi.glu_op = FTQ_GLU_SWIGLU; }
                                ftq_moe_routed_op cop{}; ftq_moe_routed_op_init(&cop);
                                cop.n_tokens = nt; cop.top_k = tk; cop.n_x_slots = 1u;
                                cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                                cop.prec_flags = FTQ_PREC_ALLOW_FP16;
                                cop.output_mode = FTQ_MOE_OUT_SLOTS;
                                cop.ids = ftq_buf_ptr(ids.data(), ids.size() * sizeof(int32_t));
                                cop.x = ftq_buf_ptr(mx_in.data(), mx_in.size() * sizeof(float));
                                cop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                                cop.epilogue = swiglu ? &epi : nullptr;
                                CHECK(ftq_moe_routed(cctx, nullptr, ftq_proj(ctbl, 0u), &cop) == FTQ_OK, "M3b CPU E=72 slots");
                                CHECK(ftq_metal_test::sync_moe_routed_f32(
                                          mctx, ftq_proj(mtbl, 0u), ftq_proj(nullptr, 0u), nt, tk, 1u,
                                          ids.data(), mx_in.data(), nullptr, my.data(),
                                          FTQ_MOE_OUT_SLOTS, FTQ_PREC_ALLOW_FP16, swiglu ? &epi : nullptr) == FTQ_OK,
                                      "M3b Metal E=72 slots");
                                double err2 = 0.0, nrm2 = 0.0;
                                for (size_t i = 0; i < cy.size(); ++i) {
                                    double d = double(cy[i]) - double(my[i]);
                                    err2 += d * d; nrm2 += double(cy[i]) * double(cy[i]);
                                }
                                CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 3e-3, "M3b Metal E=72 slots matches CPU");
                            }
                            std::vector<float> cy_r(size_t(nt) * mr, 0.0f), my_r(size_t(nt) * mr, 0.0f);
                            ftq_moe_routed_op cop{}; ftq_moe_routed_op_init(&cop);
                            cop.n_tokens = nt; cop.top_k = tk; cop.n_x_slots = tk;
                            cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                            cop.prec_flags = FTQ_PREC_ALLOW_FP16;
                            cop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                            cop.ids = ftq_buf_ptr(ids.data(), ids.size() * sizeof(int32_t));
                            cop.x = ftq_buf_ptr(mx_tk.data(), mx_tk.size() * sizeof(float));
                            cop.probs = ftq_buf_ptr(probs.data(), probs.size() * sizeof(float));
                            cop.y = ftq_buf_ptr(cy_r.data(), cy_r.size() * sizeof(float));
                            CHECK(ftq_moe_routed(cctx, nullptr, ftq_proj(ctbl, 0u), &cop) == FTQ_OK,
                                  "M3b CPU E=72 weighted_reduce");
                            CHECK(ftq_metal_test::sync_moe_routed_f32(
                                      mctx, ftq_proj(mtbl, 0u), ftq_proj(nullptr, 0u), nt, tk, tk,
                                      ids.data(), mx_tk.data(), probs.data(), my_r.data(),
                                      FTQ_MOE_OUT_WEIGHTED_REDUCE, FTQ_PREC_ALLOW_FP16, nullptr) == FTQ_OK,
                                  "M3b Metal E=72 (>64 KB) weighted_reduce");
                            double err2 = 0.0, nrm2 = 0.0;
                            for (size_t i = 0; i < cy_r.size(); ++i) {
                                double d = double(cy_r[i]) - double(my_r[i]);
                                err2 += d * d; nrm2 += double(cy_r[i]) * double(cy_r[i]);
                            }
                            CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 3e-3,
                                  "M3b Metal E=72 weighted_reduce matches CPU");
                        }
                        ftq_moe_table_destroy(mtbl);
                        ftq_metal_test::free_shared_buf(g_blob);
                        ftq_moe_table_destroy(ctbl);
                    }

                    /* M3c: FTQ_METAL_E2M1_CLUT=1 + single-LUT E2M1 MoE at rate_q3=64 (fb=6 -> !clut && use_tg_lut) weighted_reduce */
                    {
                        const uint32_t E = 4u, mr = 64u, mc = 64u, tk = 2u, nt = 2u;
                        std::vector<uint8_t> packed_blobs, hdrs64(size_t(E) * 64u);
                        for (uint32_t e = 0; e < E; ++e) {
                            std::vector<float> ew(size_t(mr) * mc);
                            for (size_t i = 0; i < ew.size(); ++i) ew[i] = W[(i + e * 31u) % W.size()];
                            ftq_encode_opts eopts{}; ftq_encode_opts_init(&eopts);
                            eopts.quality = FTQ_QUALITY_FAST; eopts.refine_iters = 1u;
                            auto enc_e = ftq::encode_f32(ew.data(), mr, mc, 64u, 0u,
                                                         FTQ_QUALITY_FAST, &pool, &eopts, FTQ_LUT_E2M1_1024);
                            ftq_tensor tv_e = enc_e.view();
                            uint64_t bsz = 0, wr = 0;
                            CHECK(ftq_blob_size(&tv_e, &bsz) == FTQ_OK, "M3c blob_size");
                            std::vector<uint8_t> b_e(bsz);
                            CHECK(ftq_blob_write(&tv_e, b_e.data(), bsz, &wr) == FTQ_OK, "M3c blob_write");
                            std::memcpy(&hdrs64[size_t(e) * 64u], b_e.data(), 64u);
                            packed_blobs.insert(packed_blobs.end(), b_e.begin(), b_e.end());
                        }
                        setenv("FTQ_METAL_E2M1_CLUT", "1", 1);
                        ftq_moe_part_desc cpd{}; ftq_moe_part_desc_init(&cpd);
                        cpd.base = ftq_buf_ptr(packed_blobs.data(), packed_blobs.size());
                        ftq_moe_table_desc ctd{}; ftq_moe_table_desc_init(&ctd);
                        ctd.mode = FTQ_MOE_TABLE_STATIC; ctd.n_slots = E; ctd.n_parts = 1u; ctd.parts = &cpd;
                        ctd.host_headers64 = hdrs64.data();
                        ftq_moe_table *ctbl = nullptr;
                        CHECK(ftq_moe_table_create(cctx, &ctd, &ctbl) == FTQ_OK, "M3c CPU MoE q64");
                        ftq_buf g_blob{};
                        CHECK(ftq_metal_test::alloc_shared_buf(mctx, packed_blobs.size(), packed_blobs.data(), &g_blob) == FTQ_OK,
                              "M3c mtl buf q64");
                        ftq_moe_part_desc mpd{}; ftq_moe_part_desc_init(&mpd); mpd.base = g_blob;
                        ftq_moe_table_desc mtd{}; ftq_moe_table_desc_init(&mtd);
                        mtd.mode = FTQ_MOE_TABLE_STATIC; mtd.n_slots = E; mtd.n_parts = 1u; mtd.parts = &mpd;
                        mtd.host_headers64 = hdrs64.data();
                        ftq_moe_table *mtbl = nullptr;
                        CHECK(ftq_moe_table_create(mctx, &mtd, &mtbl) == FTQ_OK, "M3c Metal MoE q64");
                        unsetenv("FTQ_METAL_E2M1_CLUT");

                        const int32_t ids[4] = { 0, 2, 1, 3 };
                        const float probs[4] = { 0.6f, 0.4f, 0.35f, 0.65f };
                        std::vector<float> mx_tk(size_t(nt) * tk * mc);
                        for (size_t i = 0; i < mx_tk.size(); ++i) mx_tk[i] = x[i % x.size()];
                        std::vector<float> cy_r(size_t(nt) * mr, 0.0f), my_r(size_t(nt) * mr, 0.0f);
                        ftq_moe_routed_op cop{}; ftq_moe_routed_op_init(&cop);
                        cop.n_tokens = nt; cop.top_k = tk; cop.n_x_slots = tk;
                        cop.x_dtype = FTQ_DTYPE_F32; cop.y_dtype = FTQ_DTYPE_F32;
                        cop.prec_flags = FTQ_PREC_F32;
                        cop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                        cop.ids = ftq_buf_ptr(ids, sizeof(ids));
                        cop.x = ftq_buf_ptr(mx_tk.data(), mx_tk.size() * sizeof(float));
                        cop.probs = ftq_buf_ptr(probs, sizeof(probs));
                        cop.y = ftq_buf_ptr(cy_r.data(), cy_r.size() * sizeof(float));
                        CHECK(ftq_moe_routed(cctx, nullptr, ftq_proj(ctbl, 0u), &cop) == FTQ_OK, "M3c CPU wr");
                        CHECK(ftq_metal_test::sync_moe_routed_f32(
                                  mctx, ftq_proj(mtbl, 0u), ftq_proj(nullptr, 0u), nt, tk, tk,
                                  ids, mx_tk.data(), probs, my_r.data(),
                                  FTQ_MOE_OUT_WEIGHTED_REDUCE, FTQ_PREC_F32, nullptr) == FTQ_OK,
                              "M3c Metal wr");
                        double err2 = 0.0, nrm2 = 0.0;
                        for (size_t i = 0; i < cy_r.size(); ++i) {
                            double d = double(cy_r[i]) - double(my_r[i]);
                            err2 += d * d; nrm2 += double(cy_r[i]) * double(cy_r[i]);
                        }
                        CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 1e-5,
                              "M3c FTQ_METAL_E2M1_CLUT=1 q64 fb=6 weighted_reduce matches CPU");
                        ftq_moe_table_destroy(mtbl);
                        ftq_metal_test::free_shared_buf(g_blob);
                        ftq_moe_table_destroy(ctbl);
                    }

                    /* M4: 4096x2560 ROT_BOTH_128 E2M1 Split-K & small-batch (2.0, 2.5, 3.0 bpw; M=2, 4, 16, 128) */
                    {
                        const uint32_t sr = 4096u, sc = 2560u;
                        for (uint16_t sq3 : { 16u, 20u, 24u }) {
                            ftq_format sfmt{};
                            ftq_format_init(&sfmt, sr, sc, sq3);
                            sfmt.flags = FTQ_FLAG_ROT_BOTH_128;
                            sfmt.lut_kind = FTQ_LUT_E2M1_1024;
                            sfmt.scale_kind = FTQ_SCALE_FP16;
                            ftq_format_resolve_lut(&sfmt);
                            ftq_rate_spec rspec{};
                            CHECK(ftq_rate_info(sq3, &rspec) == FTQ_OK, "M4 rate_info");
                            if (rspec.fine_bits > 0u) sfmt.fine_delta = 0.5f;
                            ftq_buffer_sizes ssz{};
                            CHECK(ftq_encode_sizes(&sfmt, nullptr, &ssz) == FTQ_OK, "M4 encode_sizes");
                            std::vector<uint8_t> spay(ssz.payload_bytes);
                            uint32_t rng_sk = 0x517000u + sq3;
                            for (size_t bi = 0; bi < spay.size(); ++bi) {
                                rng_sk = rng_sk * 1664525u + 1013904223u;
                                spay[bi] = uint8_t(rng_sk >> 24);
                            }
                            std::vector<uint16_t> ssc(ssz.padded_rows, 0x3000u); /* 0.125 in FP16 */
                            for (uint32_t r = 0; r < sr; ++r) {
                                ssc[r] = uint16_t(0x3000u + (r & 7u) * 0x0080u); /* valid binary16 in [0.125, 0.234375] */
                            }
                            std::vector<uint8_t> ssi(ssz.signs_in_bytes, 0x69u), sso(ssz.signs_out_bytes, 0x36u);
                            ftq_tensor tv_sk{};
                            tv_sk.fmt = sfmt;
                            tv_sk.payload = spay.data(); tv_sk.payload_bytes = spay.size();
                            tv_sk.scales = ssc.data(); tv_sk.scales_bytes = ssz.scales_bytes;
                            tv_sk.lut = ftq_builtin_lut_resolve(sfmt.lut_kind, sfmt.lut_id, sfmt.lut_version);
                            tv_sk.signs_in = ssi.data(); tv_sk.signs_out = sso.data();
                            uint64_t bsz = 0, wr = 0;
                            CHECK(ftq_blob_size(&tv_sk, &bsz) == FTQ_OK, "M4 blob_size");
                            std::vector<uint8_t> b_sk(bsz);
                            CHECK(ftq_blob_write(&tv_sk, b_sk.data(), bsz, &wr) == FTQ_OK, "M4 blob_write");
                            ftq_weight_bind_desc cbd{}; ftq_weight_bind_desc_init(&cbd);
                            cbd.blob = ftq_buf_ptr(b_sk.data(), wr); cbd.flags = FTQ_BIND_VERIFY_CRC;
                            ftq_weight *cw_sk = nullptr, *mw_sk = nullptr;
                            CHECK(ftq_weight_bind(cctx, &cbd, &cw_sk) == FTQ_OK, "M4 CPU bind");
                            ftq_buf mb_sk{};
                            CHECK(ftq_metal_test::alloc_shared_buf(mctx, wr, b_sk.data(), &mb_sk) == FTQ_OK, "M4 mtl buf");
                            ftq_weight_bind_desc mbd{}; ftq_weight_bind_desc_init(&mbd);
                            mbd.blob = mb_sk; mbd.flags = FTQ_BIND_VERIFY_CRC;
                            CHECK(ftq_weight_bind(mctx, &mbd, &mw_sk) == FTQ_OK, "M4 Metal bind");
                            for (uint32_t mb : { 2u, 4u, 16u, 128u }) {
                                std::vector<float> sx(size_t(mb) * sc), cy(size_t(mb) * sr, 0.0f), my(size_t(mb) * sr, 0.0f);
                                for (size_t i = 0; i < sx.size(); ++i) sx[i] = x[i % x.size()];
                                ftq_linear_op lop{}; ftq_linear_op_init(&lop);
                                lop.batch = mb; lop.x_dtype = FTQ_DTYPE_F32; lop.y_dtype = FTQ_DTYPE_F32;
                                lop.prec_flags = FTQ_PREC_ALLOW_FP16;
                                lop.x = ftq_buf_ptr(sx.data(), sx.size() * sizeof(float));
                                lop.y = ftq_buf_ptr(cy.data(), cy.size() * sizeof(float));
                                ftq_cmd ccmd = ftq_cmd_cpu(ftq_pool_parallel_for, pool.raw(), pool.threads(), ftq_buf_null());
                                CHECK(ftq_linear(cctx, &ccmd, cw_sk, &lop) == FTQ_OK, "M4 CPU linear");
                                CHECK(ftq_metal_test::sync_linear_f32(mctx, mw_sk, nullptr, mb, sx.data(), my.data(),
                                                                      FTQ_PREC_ALLOW_FP16, nullptr) == FTQ_OK,
                                      "M4 Metal Split-K / small-batch linear");
                                double err2 = 0.0, nrm2 = 0.0;
                                for (size_t i = 0; i < cy.size(); ++i) {
                                    double d = double(cy[i]) - double(my[i]);
                                    err2 += d * d; nrm2 += double(cy[i]) * double(cy[i]);
                                }
                                CHECK(std::sqrt(err2 / (nrm2 + 1e-30)) < 3e-3, "M4 4096x2560 E2M1 Split-K matches CPU");
                            }
                            ftq_weight_destroy(mw_sk);
                            ftq_metal_test::free_shared_buf(mb_sk);
                            ftq_weight_destroy(cw_sk);
                        }
                    }
                }

                ftq_ctx_destroy(cctx);
                printf("[PASS] Native Packed E2M1 FP4 LUT (1024 B) Metal & CPU parity (FP4 NAX matmul2d, SWAR CLUT, MoE dedup & multi-LUT)\n");
            }
            ftq_ctx_destroy(mctx);
            printf("[PASS] 6. Metal GPU bit-exact decode (incl. PADDED), dequant_i8 (4-LUT + 17x19 + off-grid + mixed var-rate), FP32 & overflow-safe FP16 GEMV verified\n");
            if (const char *sec = std::getenv("FTQ_METAL_SECTION")) {
                if (std::strcmp(sec, "6") == 0) return 0;
            }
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
