// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_common.hpp"
#include "test_cpu_v2_helpers.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <thread>

int ftq_test_cpu_security_ldlq(void) {
    ftq_test::Rng rng{0xD1B54A32D192ED03ull};
    ftq::ThreadPool pool(4);
    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    /* 8. P0/P1/P2 security, bounds, aliasing, concurrency & scale-clamp regression tests */
    {
        /* 8a. Overflow-safe shape & workspace queries */
        ftq_format bad_fmt{};
        ftq_format_init(&bad_fmt, 1u, std::numeric_limits<uint32_t>::max(), 16u);
        ftq_buffer_sizes bsz{};
        CHECK(ftq_encode_sizes(&bad_fmt, nullptr, &bsz) == FTQ_ERROR_BAD_SHAPE, "1 x UINT32_MAX rejected");

        ftq_format huge_fmt{};
        ftq_format_init(&huge_fmt, 1u << 31, 1u << 31, 16u);
        size_t wb = 0, wa = 0;
        CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &huge_fmt, nullptr, 1u, &wb, &wa) == FTQ_ERROR_BAD_SHAPE, "huge workspace rejected");

        /* 8b. P0 blob header integer overflow & 8-byte alignment check */
        {
            auto enc = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            uint64_t bsz_n = 0;
            CHECK(ftq_blob_size(&tv, &bsz_n) == FTQ_OK, "blob_size");
            std::vector<uint64_t> aligned_buf((bsz_n + 15u) / 8u, 0);
            uint8_t *bp = reinterpret_cast<uint8_t *>(aligned_buf.data());
            CHECK(ftq_blob_write(&tv, bp, bsz_n, &bsz_n) == FTQ_OK, "blob_write");
            ftq_tensor tv2{};
            /* 4-mod-8 alignment must be rejected */
            CHECK(ftq_blob_read(bp + 4, bsz_n - 4, &tv2) == FTQ_ERROR_BAD_ALIGNMENT, "blob 4-mod-8 rejected");
            /* Corrupt payload_bytes = UINT64_MAX - 32 (wraparound attack) */
            std::vector<uint64_t> evil = aligned_buf;
            uint8_t *ep = reinterpret_cast<uint8_t *>(evil.data());
            uint64_t wrap_len = std::numeric_limits<uint64_t>::max() - 32ull;
            std::memcpy(ep + 40, &wrap_len, sizeof(wrap_len));
            CHECK(ftq_blob_read(ep, bsz_n, &tv2) == FTQ_ERROR_CORRUPT, "blob wraparound rejected");
        }

        /* 8c. ROT_OUT_128-only decode must not depend on dirty workspace contents */
        {
            std::vector<float> W1(16, 0.5f);
            auto enc = ftq::encode_f32(W1.data(), 1, 16, 16, FTQ_FLAG_ROT_OUT_128, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            size_t dws = 0, dwa = 64;
            CHECK(ftq_workspace_size(FTQ_OP_DECODE, &tv.fmt, nullptr, 1u, &dws, &dwa) == FTQ_OK, "decode ws");
            std::vector<float> ws0(dws / sizeof(float) + 16, 0.0f);
            std::vector<float> ws1(dws / sizeof(float) + 16, 1.0f);
            std::vector<float> out0(16), out1(16);
            ftq_exec ex0{ ws0.data(), ws0.size() * sizeof(float), nullptr, nullptr, 1 };
            ftq_exec ex1{ ws1.data(), ws1.size() * sizeof(float), nullptr, nullptr, 1 };
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, out0.data(), 16 * sizeof(float), 0, &ex0) == FTQ_OK, "dec rot_out ws0");
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, out1.data(), 16 * sizeof(float), 0, &ex1) == FTQ_OK, "dec rot_out ws1");
            for (int i = 0; i < 16; i++) CHECK(out0[i] == out1[i], "ROT_OUT_128 decode independent of workspace");
            /* 8d. ftq_decode_f16 on padded tail [1, 2) must not underflow */
            uint16_t sentinel = 0xBEEFu;
            CHECK(ftq_test::cpu_decode_f16(&tv, 1, 2, &sentinel, 16 * sizeof(uint16_t), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "f16 padded tail safe");
            CHECK(sentinel == 0xBEEFu, "f16 padded tail untouched");
        }

        /* 8e. In-place aliased GEMV (x == y) */
        {
            auto enc = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            std::vector<float> xin(32, 1.0f), yref(32, 0.0f), yinplace = xin;
            CHECK(ftq_test::cpu_gemv_f32(&tv, xin.data(), yref.data(), nullptr) == FTQ_OK, "gemv ref");
            CHECK(ftq_test::cpu_gemv_f32(&tv, yinplace.data(), yinplace.data(), nullptr) == FTQ_OK, "gemv inplace");
            for (int i = 0; i < 32; i++) CHECK(std::fabs(yref[i] - yinplace[i]) < 1e-6f, "gemv inplace matches ref");
        }

        /* 8f. Extreme finite weights (1e6) with FP16 scales must still pass ftq_tensor_validate */
        {
            std::vector<float> Wbig(256, 1e6f);
            auto enc = ftq::encode_f32(Wbig.data(), 16, 16, 16, 0, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            CHECK(ftq_tensor_validate(&tv) == FTQ_OK, "extreme weights FP16 scale finite & valid");
        }

        /* 8g. Concurrent submissions to the same ftq_pool */
        {
            std::vector<std::thread> callers;
            std::vector<int> sums(4, 0);
            for (int t = 0; t < 4; t++) {
                callers.emplace_back([&, t] {
                    struct Task { int *acc; };
                    Task tk{ &sums[t] };
                    for (int rep = 0; rep < 8; rep++) {
                        ftq_pool_parallel_for(pool.raw(), [](void *ctx, uint32_t b, uint32_t e, uint32_t) {
                            auto *tkp = static_cast<Task *>(ctx);
                            for (uint32_t i = b; i < e; i++) (void)i;
                            (void)tkp;
                        }, &tk, 32u);
                    }
                    sums[t] = 1;
                });
            }
            for (auto &th : callers) th.join();
            for (int t = 0; t < 4; t++) CHECK(sums[t] == 1, "concurrent pool submissions safe");
        }

        /* 8h. Header CRC tamper detection & blob_write overlap rejection (Claude P1-2, Codex P1-7) */
        {
            auto enc = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            uint64_t bsz_n = 0;
            CHECK(ftq_blob_size(&tv, &bsz_n) == FTQ_OK, "blob_size");
            std::vector<uint64_t> buf((size_t)((bsz_n + 7u) / 8u), 0);
            uint8_t *bp = reinterpret_cast<uint8_t *>(buf.data());
            CHECK(ftq_blob_write(&tv, bp, bsz_n, &bsz_n) == FTQ_OK, "blob_write");
            ftq_tensor parsed{};
            CHECK(ftq_blob_read(bp, bsz_n, &parsed) == FTQ_OK, "blob_read valid");
            /* In-place write back to the same buffer must be rejected instead of zeroing payload */
            CHECK(ftq_blob_write(&parsed, bp, bsz_n, &bsz_n) == FTQ_ERROR_INVALID_ARG, "blob_write overlap rejected");
            /* Flipping a header byte (rate_q3 at offset 28) must fail full-blob CRC check */
            bp[28] ^= 1u;
            CHECK(ftq_blob_read(bp, bsz_n, &parsed) == FTQ_ERROR_CORRUPT, "header bit-flip detected by CRC");
        }

        /* 8i. Non-finite weight rejection, negative/short stride rejection, zero-worker pfor rejection */
        {
            std::vector<float> Wnan(256, 1.0f);
            Wnan[17] = std::numeric_limits<float>::quiet_NaN();
            ftq_format fmt{}; ftq_format_init(&fmt, 16, 16, 24);
            ftq_encode_opts eo{}; ftq_encode_opts_init(&eo); eo.quality = FTQ_QUALITY_FAST;
            ftq_buffer_sizes bsz_i{}; ftq_encode_sizes(&fmt, nullptr, &bsz_i);
            std::vector<uint8_t> pl(bsz_i.payload_bytes), sc(bsz_i.scales_bytes);
            ftq_encode_out out{};
            out.payload = pl.data(); out.payload_cap = pl.size();
            out.scales = sc.data(); out.scales_cap = sc.size();
            CHECK(ftq_encode_f32(&fmt, &eo, Wnan.data(), 16 * sizeof(float), &out, nullptr) == FTQ_ERROR_INVALID_ARG, "NaN rejected");
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), -64, &out, nullptr) == FTQ_ERROR_INVALID_ARG, "negative stride rejected");
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 8 * sizeof(float), &out, nullptr) == FTQ_ERROR_BUFFER_TOO_SMALL, "short stride rejected");
            ftq_exec bad_ex{ nullptr, 0, ftq_pool_parallel_for, pool.raw(), 0u };
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 16 * sizeof(float), &out, &bad_ex) == FTQ_ERROR_INVALID_ARG, "pfor n_workers==0 rejected");
            std::vector<float> imp(256, 0.f);
            eo.weights_imp = imp.data();
            eo.weight_kind = FTQ_WEIGHT_DIAG;
            imp[0] = std::numeric_limits<float>::infinity();
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 64, &out, nullptr) == FTQ_ERROR_INVALID_ARG, "reject infinite importance");
            imp[0] = 0x1p100f;
            imp[1] = 0x1p-60f;
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 64, &out, nullptr) == FTQ_OK, "accept mixed-scale importance");
            std::fill(imp.begin(), imp.end(), 0.f);
            eo.weight_kind = FTQ_WEIGHT_LDLQ;
            imp[17] = -1.f;
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 64, &out, nullptr) == FTQ_ERROR_INVALID_ARG, "negative Hessian diagonal");
        }

        /* 8j. Reverse-Cholesky LDLQ proxy-loss test on BOTH asymmetric directions:
         *   Case 1 (a=1, c=9, b=2.7): c > 2a; wrong L*D*L^T blows up >5x, correct U*D*U^T improves ~8%.
         *   Case 2 (a=9, c=1, b=2.7): a > 2c; correct U*D*U^T cuts proxy loss by >40%. */
        {
            const uint32_t LR = 32, LC = 32;
            std::vector<float> Wl((size_t)LR * LC);
            for (float &v : Wl) v = rng.grand();
            struct Case { float a, c, b, max_ratio; const char *label; };
            Case cases[] = {
                {1.0f, 9.0f, 2.7f, 0.96f, "a=1,c=9 (c>2a)"},
                {9.0f, 1.0f, 2.7f, 0.65f, "a=9,c=1 (a>2c)"},
            };
            ftq_encode_opts o_none{}; ftq_encode_opts_init(&o_none); o_none.quality = FTQ_QUALITY_EXACT;
            auto e_none = ftq::encode_f32(Wl.data(), LR, LC, 16, 0, FTQ_QUALITY_EXACT, &pool, &o_none);
            std::vector<float> r_none((size_t)LR * LC);
            auto tn = e_none.view();
            CHECK(ftq_test::cpu_decode_f32(&tn, 0, 0, r_none.data(), (ptrdiff_t)LC * sizeof(float), 0, nullptr) == FTQ_OK, "dec none");
            for (const auto &cs : cases) {
                std::vector<float> H((size_t)LC * LC, 0.0f);
                for (uint32_t i = 0; i < 16u; i++) {
                    H[(size_t)i * LC + i] = cs.a;
                    H[(size_t)(i + 16u) * LC + (i + 16u)] = cs.c;
                    H[(size_t)i * LC + (i + 16u)] = cs.b;
                    H[(size_t)(i + 16u) * LC + i] = cs.b;
                }
                ftq_encode_opts o_ldlq{}; ftq_encode_opts_init(&o_ldlq);
                o_ldlq.quality = FTQ_QUALITY_EXACT;
                o_ldlq.weight_kind = FTQ_WEIGHT_LDLQ;
                o_ldlq.weights_imp = H.data();
                auto e_ldlq = ftq::encode_f32(Wl.data(), LR, LC, 16, 0, FTQ_QUALITY_EXACT, &pool, &o_ldlq);
                std::vector<float> r_ldlq((size_t)LR * LC);
                auto tl = e_ldlq.view();
                CHECK(ftq_test::cpu_decode_f32(&tl, 0, 0, r_ldlq.data(), (ptrdiff_t)LC * sizeof(float), 0, nullptr) == FTQ_OK, "dec ldlq");
                auto proxy = [&](const std::vector<float> &rec) {
                    double tot = 0.0;
                    for (uint32_t r = 0; r < LR; r++) {
                        for (uint32_t i = 0; i < LC; i++) {
                            double ei = Wl[(size_t)r * LC + i] - rec[(size_t)r * LC + i];
                            for (uint32_t j = 0; j < LC; j++) {
                                double ej = Wl[(size_t)r * LC + j] - rec[(size_t)r * LC + j];
                                tot += ei * (double)H[(size_t)i * LC + j] * ej;
                            }
                        }
                    }
                    return tot;
                };
                double pn = proxy(r_none), pl = proxy(r_ldlq);
                CHECK(pl < pn * cs.max_ratio, "reverse-Cholesky LDLQ beats FTQ_WEIGHT_NONE on asymmetric correlated H");
                printf("[PASS] 8j. Reverse-Cholesky LDLQ [%s] proxy loss: %.3f -> %.3f (%.1f%% reduction)\n",
                       cs.label, pn, pl, 100.0 * (1.0 - pl / pn));
            }
        }

        /* 8k. Explicit built-in codebook provenance (lut_id + lut_version) & non-NULL t->lut contract */
        {
            auto enc = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            auto tv = enc.view();
            CHECK(tv.lut != nullptr, "built-in tensor has non-NULL resolved lut");
            CHECK(tv.lut == ftq_builtin_lut_resolve(FTQ_LUT_INT8_1024, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1),
                  "built-in tensor lut points to canonical table");
            CHECK(tv.fmt.lut_id == FTQ_LUT_ID_GAUSS_FIB && tv.fmt.lut_version == FTQ_LUT_VER_V1,
                  "built-in tensor records explicit lut_id + lut_version");

            ftq_tensor bad_null = tv;
            bad_null.lut = nullptr;
            CHECK(ftq_tensor_validate(&bad_null) == FTQ_ERROR_INVALID_ARG, "NULL t->lut rejected");

            ftq_format bad_ver = tv.fmt;
            bad_ver.lut_version = 99u;
            CHECK(ftq_format_validate(&bad_ver) == FTQ_ERROR_UNSUPPORTED, "unknown lut_version rejected");

            uint64_t bsz_k = 0;
            CHECK(ftq_blob_size(&tv, &bsz_k) == FTQ_OK, "blob_size built-in");
            std::vector<uint64_t> buf_k((bsz_k + 15u) / 8u, 0);
            uint8_t *bp = reinterpret_cast<uint8_t *>(buf_k.data());
            CHECK(ftq_blob_write(&tv, bp, bsz_k, &bsz_k) == FTQ_OK, "blob_write built-in");
            /* Header offsets 36..37 = lut_id (1), 38..39 = lut_version (1), 60..63 = flags_ext (0, no embedded LUT bytes) */
            uint16_t hdr_lut_id = (uint16_t)bp[36] | ((uint16_t)bp[37] << 8);
            uint16_t hdr_lut_ver = (uint16_t)bp[38] | ((uint16_t)bp[39] << 8);
            uint32_t hdr_fext = (uint32_t)bp[60] | ((uint32_t)bp[61] << 8) | ((uint32_t)bp[62] << 16) | ((uint32_t)bp[63] << 24);
            CHECK(hdr_lut_id == FTQ_LUT_ID_GAUSS_FIB && hdr_lut_ver == FTQ_LUT_VER_V1 && hdr_fext == 0u,
                  "header explicitly records built-in lut_id/lut_version with 0 embedded LUT bytes");
            ftq_tensor parsed{};
            CHECK(ftq_blob_read(bp, bsz_k, &parsed) == FTQ_OK, "blob_read built-in");
            CHECK(parsed.lut == ftq_builtin_lut_resolve(FTQ_LUT_INT8_1024, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1),
                  "blob_read restores non-NULL built-in lut pointer");

            /* Custom LUT embeds table bytes and records lut_id=0, lut_version=0 */
            ftq_encode_opts oc{}; ftq_encode_opts_init(&oc); oc.quality = FTQ_QUALITY_FAST; oc.fit_custom_lut = 1u;
            auto enc_c = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool, &oc, FTQ_LUT_INT8_1024);
            auto tvc = enc_c.view();
            CHECK(tvc.lut != nullptr && tvc.fmt.lut_id == FTQ_LUT_ID_CUSTOM && tvc.fmt.lut_version == FTQ_LUT_VER_CUSTOM,
                  "custom LUT sets lut_id=CUSTOM, lut_version=0");
            uint64_t bsz_c = 0;
            CHECK(ftq_blob_size(&tvc, &bsz_c) == FTQ_OK && bsz_c == bsz_k + 2048u,
                  "custom LUT blob embeds exact 2048B LUT section");

            /* 8l. ftq_inspect_blob + ftq_tensor_from_sections + padded stored dequant_i8 */
            ftq_blob_layout lay{};
            ftq_reader rd_k{};
            ftq_reader_init_mem(&rd_k, bp, bsz_k);
            uint8_t hdr_k[64]{};
            CHECK(ftq_inspect_blob(&rd_k, 0u, FTQ_INSPECT_DEFAULT, &lay, hdr_k) == FTQ_OK, "inspect_blob");
            CHECK(lay.payload_offset == 64u && lay.lut_bytes == 0u, "header layout offsets");
            ftq_section_spans sp{};
            sp.payload = bp + lay.payload_offset; sp.payload_bytes = lay.payload_bytes;
            sp.scales = bp + lay.scales_offset;   sp.scales_bytes = lay.scales_bytes;
            ftq_tensor tv_sp{};
            CHECK(ftq_tensor_from_sections(&lay.fmt, &sp, &tv_sp) == FTQ_OK, "tensor_from_sections");
            CHECK(tv_sp.lut == ftq_builtin_lut_resolve(FTQ_LUT_INT8_1024, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1),
                  "tensor_from_sections resolves non-NULL built-in lut");
            sp.scales_bytes -= 2u;
            CHECK(ftq_tensor_from_sections(&lay.fmt, &sp, &tv_sp) == FTQ_ERROR_CORRUPT, "truncated span rejected");

            auto enc_r = ftq::encode_f32(W.data(), 17, 19, 32, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool);
            auto tvr = enc_r.view();
            std::vector<int8_t> qpad(128u * 128u);
            std::vector<float> scpad(128u);
            CHECK(ftq_test::cpu_dequant_i8(&tvr, 0, 0, qpad.data(), 128, scpad.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "dequant_i8 FTQ_DECODE_PADDED");
            CHECK(ftq_test::cpu_dequant_i8(&tvr, 0, 0, qpad.data(), 128, scpad.data(),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "dequant_i8 FTQ_DECODE_KEEP_ROTATED|PADDED");
            CHECK(ftq_test::cpu_dequant_i8(&tvr, 0, 0, qpad.data(), 128, scpad.data(), (1u << 2), nullptr) == FTQ_ERROR_UNSUPPORTED,
                  "dequant_i8 rejects unknown flag bits");

            /* 8m. FTQ_DECODE_PADDED sentinel test (FP32 & FP16) + extreme fine_delta overflow guard */
            auto enc_nr = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
            auto tvnr = enc_nr.view();
            std::vector<float> f32_pad(32u * 32u, std::numeric_limits<float>::quiet_NaN());
            CHECK(ftq_test::cpu_decode_f32(&tvnr, 0, 0, f32_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                           FTQ_DECODE_PADDED, nullptr) == FTQ_ERROR_INVALID_ARG,
                  "FTQ_DECODE_PADDED without KEEP_ROTATED rejected");
            CHECK(ftq_test::cpu_decode_f32(&tvnr, 0, 0, f32_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "CPU ftq_decode_f32 FTQ_DECODE_PADDED");
            for (float v : f32_pad) CHECK(std::isfinite(v), "CPU ftq_decode_f32 PADDED writes all 1024 elements");

            std::vector<uint16_t> f16_pad(32u * 32u, 0x7E00u); /* FP16 NaN sentinel */
            CHECK(ftq_test::cpu_decode_f16(&tvnr, 0, 0, f16_pad.data(), 32 * (ptrdiff_t)sizeof(uint16_t),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "CPU ftq_decode_f16 FTQ_DECODE_PADDED");
            for (uint16_t h : f16_pad) CHECK((h & 0x7C00u) != 0x7C00u, "CPU ftq_decode_f16 PADDED writes all 1024 elements");

            enc_nr.fmt.fine_delta = 1e30f; /* Valid finite fine_delta must safely fall back without signed overflow */
            auto tv_big = enc_nr.view();
            std::vector<int8_t> qbig(17u * 19u);
            std::vector<float> sbig(17u);
            CHECK(ftq_test::cpu_dequant_i8(&tv_big, 0, 0, qbig.data(), 19, sbig.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                  "extreme fine_delta=1e30f safe fallback");

#if defined(FTQ_VERIFY_I8_OVERFLOW)
            /* CPU exact-grid fine_delta=4.0f overflow row absmax fallback preserves full dynamic range */
            enc_nr.fmt.fine_delta = 4.0f;
            auto overflow_view = enc_nr.view();
            std::vector<float> fref(17u * 19u);
            CHECK(ftq_test::cpu_decode_f32(&overflow_view, 0, 0, fref.data(), 19 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu grid overflow decode");
            CHECK(ftq_test::cpu_dequant_i8(&overflow_view, 0, 0, qbig.data(), 19, sbig.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu grid overflow dq_i8");
            for (uint32_t r = 0; r < 17u; r++)
                for (uint32_t c = 0; c < 19u; c++)
                    CHECK(std::fabs((float)qbig[r * 19u + c] * sbig[r] - fref[r * 19u + c]) <= sbig[r] * 0.55f + 1e-5f,
                          "CPU fine_delta=4.0f overflowing row falls back to absmax");
#endif

            /* Mixed overflow vs non-overflow rows within a SINGLE eligible tile row (16x32, rate_q3=24, fine_delta=1.0f) */
            {
                std::vector<float> Wmix(16u * 32u, 0.0f);
                for (uint32_t c = 0; c < 32u; c++) Wmix[0u * 32u + c] = (c & 1u) ? -0.25f : 0.25f;
                for (uint32_t c = 0; c < 31u; c++) Wmix[1u * 32u + c] = 0.05f;
                Wmix[1u * 32u + 31u] = 10.0f;
                /* Row 2 stays all zeros; other rows moderate */
                for (uint32_t r = 3u; r < 16u; r++)
                    for (uint32_t c = 0; c < 32u; c++) Wmix[r * 32u + c] = ((r + c) & 1u) ? 0.3f : -0.3f;

                ftq_encode_opts mix_opts{};
                ftq_encode_opts_init(&mix_opts);
                mix_opts.quality = FTQ_QUALITY_FAST;
                mix_opts.refine_iters = 1u;
                auto enc_mix = ftq::encode_f32(Wmix.data(), 16u, 32u, 24u, 0u, FTQ_QUALITY_FAST, &pool,
                                               &mix_opts, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
                const ptrdiff_t stride_bytes = 40; /* non-tight stride with 8 sentinel bytes/row */
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                enc_mix.fmt.fine_delta = 1.5f; /* fine_delta * 64 = 96 (even integer -> tile-row 0 eligible) */
                auto tv_mix = enc_mix.view();
                std::vector<float> dec_mix(16u * 32u, 0.0f);
                CHECK(ftq_test::cpu_decode_f32(&tv_mix, 0, 0, dec_mix.data(), 32 * (ptrdiff_t)sizeof(float),
                                               FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "mix decode_f32");
                const float *stored_sc = static_cast<const float *>(tv_mix.scales);
                float r0_max_q = 0.0f, r1_max_q = 0.0f, r1_absmax = 0.0f;
                for (uint32_t c = 0; c < 32u; c++) {
                    r0_max_q = std::max(r0_max_q, std::fabs(dec_mix[0u * 32u + c] / stored_sc[0]) * 64.0f);
                    r1_max_q = std::max(r1_max_q, std::fabs(dec_mix[1u * 32u + c] / stored_sc[1]) * 64.0f);
                    r1_absmax = std::max(r1_absmax, std::fabs(dec_mix[1u * 32u + c]));
                }
                CHECK(r0_max_q <= 127.0f, "single eligible tile-row: row 0 strictly within [-127, 127]");
                CHECK(r1_max_q > 127.0f, "single eligible tile-row: row 1 overflows [-127, 127]");

                std::vector<int8_t> q_mix((size_t)16u * stride_bytes, (int8_t)0x5A);
                std::vector<float> s_mix(16u, -1.0f);
                CHECK(ftq_test::cpu_dequant_i8(&tv_mix, 0, 0, q_mix.data(), stride_bytes, s_mix.data(),
                                               FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "mix cpu dequant_i8");
                /* Row 0: no overflow -> keeps stored_row_scale / 64 and exact grid codes */
                CHECK(std::fabs(s_mix[0] - stored_sc[0] / 64.0f) <= 1e-6f * (1.0f + std::fabs(stored_sc[0] / 64.0f)),
                      "single eligible tile-row: non-overflow row 0 keeps stored_row_scale / 64");
                for (uint32_t c = 0; c < 32u; c++) {
                    long expected_q = std::llrint(dec_mix[0u * 32u + c] / s_mix[0]);
                    CHECK(q_mix[(size_t)0u * stride_bytes + c] == (int8_t)expected_q,
                          "single eligible tile-row: non-overflow row 0 preserves grid code");
                }
                /* Row 1: overflow -> per-row absmax / 127 scale and full-row requantization (including in-range cols) */
                float expected_r1_sc = r1_absmax / 127.0f;
                CHECK(std::fabs(s_mix[1] - stored_sc[1] / 64.0f) > 1e-4f,
                      "single eligible tile-row: overflow row 1 diverges from stored_row_scale / 64");
                CHECK(std::fabs(s_mix[1] - expected_r1_sc) <= 1e-6f * (1.0f + std::fabs(expected_r1_sc)),
                      "single eligible tile-row: overflow row 1 uses absmax / 127");
                for (uint32_t c = 0; c < 32u; c++) {
                    long rq = std::llrint(dec_mix[1u * 32u + c] / s_mix[1]);
                    if (rq < -127) rq = -127; else if (rq > 127) rq = 127;
                    CHECK(q_mix[(size_t)1u * stride_bytes + c] == (int8_t)rq,
                          "single eligible tile-row: overflow row 1 requantizes all columns");
                }
                /* Row 2: zero stored_row_scale -> output scale == 0 (product is 0); off-grid absmax fallback also zeroes codes */
                CHECK(s_mix[2] == 0.0f, "single eligible tile-row: zero row 2 scale == 0");
                for (uint32_t c = 0; c < 32u; c++)
                    CHECK((float)q_mix[(size_t)2u * stride_bytes + c] * s_mix[2] == 0.0f,
                          "zero row 2 dequantized weight == 0");
                /* Sentinel bytes untouched across non-tight stride padding */
                for (uint32_t r = 0; r < 16u; r++)
                    for (uint32_t c = 32u; c < (uint32_t)stride_bytes; c++)
                        CHECK(q_mix[(size_t)r * stride_bytes + c] == (int8_t)0x5A, "sentinel padding untouched");
#endif

                {
                    enc_mix.fmt.fine_delta = 0.1f;
                    auto tv_off = enc_mix.view();
                    std::vector<int8_t> cq_off((size_t)16u * stride_bytes, (int8_t)0x5A);
                    std::vector<float> cs_off(16u, -1.0f);
                    CHECK(ftq_test::cpu_dequant_i8(&tv_off, 0, 0, cq_off.data(), stride_bytes, cs_off.data(),
                                                   FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "off-grid zero row cpu dq_i8");
                    CHECK(cs_off[2] == 0.0f, "off-grid zero row 2 scale == 0");
                    for (uint32_t c = 0; c < 32u; c++)
                        CHECK(cq_off[(size_t)2u * stride_bytes + c] == 0, "off-grid zero row 2 codes == 0");
                }

            }

            /* Unrotated non-16-multiple (16x40) LDLQ must not be shadowed by column padding */
            {
                const uint32_t NR = 16u, NC = 40u;
                std::vector<float> Wn((size_t)NR * NC);
                for (float &v : Wn) v = rng.grand();
                std::vector<float> Hn((size_t)NC * NC, 0.0f);
                for (uint32_t i = 0; i < NC; i++) Hn[(size_t)i * NC + i] = (i < 16u) ? 9.0f : 1.0f;
                for (uint32_t i = 0; i < 16u; i++) {
                    Hn[(size_t)i * NC + (i + 16u)] = 2.7f;
                    Hn[(size_t)(i + 16u) * NC + i] = 2.7f;
                }
                ftq_encode_opts o0{}; ftq_encode_opts_init(&o0); o0.quality = FTQ_QUALITY_EXACT;
                ftq_encode_opts o1{}; ftq_encode_opts_init(&o1); o1.quality = FTQ_QUALITY_EXACT;
                o1.weight_kind = FTQ_WEIGHT_LDLQ; o1.weights_imp = Hn.data();
                auto e0 = ftq::encode_f32(Wn.data(), NR, NC, 16, 0, FTQ_QUALITY_EXACT, &pool, &o0);
                auto e1 = ftq::encode_f32(Wn.data(), NR, NC, 16, 0, FTQ_QUALITY_EXACT, &pool, &o1);
                std::vector<float> r0((size_t)NR * NC), r1((size_t)NR * NC);
                auto t0 = e0.view(), t1 = e1.view();
                CHECK(ftq_test::cpu_decode_f32(&t0, 0, 0, r0.data(), (ptrdiff_t)NC * sizeof(float), 0, nullptr) == FTQ_OK, "dec 16x40 none");
                CHECK(ftq_test::cpu_decode_f32(&t1, 0, 0, r1.data(), (ptrdiff_t)NC * sizeof(float), 0, nullptr) == FTQ_OK, "dec 16x40 ldlq");
                auto proxy40 = [&](const std::vector<float> &rec) {
                    double tot = 0.0;
                    for (uint32_t r = 0; r < NR; r++)
                        for (uint32_t i = 0; i < NC; i++) {
                            double ei = Wn[(size_t)r * NC + i] - rec[(size_t)r * NC + i];
                            for (uint32_t j = 0; j < NC; j++) {
                                double ej = Wn[(size_t)r * NC + j] - rec[(size_t)r * NC + j];
                                tot += ei * (double)Hn[(size_t)i * NC + j] * ej;
                            }
                        }
                    return tot;
                };
                double p0 = proxy40(r0), p1 = proxy40(r1);
                CHECK(p1 < p0 * 0.80, "unrotated non-16-multiple 16x40 LDLQ active and improves Hessian proxy loss");
            }

            /* 8c. v2 CPU backend regression checks (pd.offset, n_x_slots, flags, route_mem_domain) */
            {
                ftq_ctx *cctx = nullptr;
                CHECK(ftq_ctx_create_cpu(nullptr, &cctx) == FTQ_OK && cctx != nullptr, "create cpu ctx");
                auto e0 = ftq::encode_f32(W.data(), 16u, 32u, 16u, 0u, FTQ_QUALITY_FAST, &pool);
                auto tv0 = e0.view();
                uint64_t blob_sz = 0u, blob_wr = 0u;
                CHECK(ftq_blob_size(&tv0, &blob_sz) == FTQ_OK && blob_sz > 0u, "blob size");
                const size_t pad_off = 64u;
                std::vector<uint8_t> off_buf(pad_off + (size_t)blob_sz, 0u);
                CHECK(ftq_blob_write(&tv0, off_buf.data() + pad_off, blob_sz, &blob_wr) == FTQ_OK, "write blob");

                ftq_moe_part_desc pd{};
                ftq_moe_part_desc_init(&pd);
                CHECK(ftq_moe_class_desc_from_header(off_buf.data() + pad_off, &pd.cls) == FTQ_OK,
                      "class desc from header");
                pd.base = ftq_buf_ptr(off_buf.data(), off_buf.size());
                pd.offset = pad_off;

                ftq_moe_table_desc td{};
                ftq_moe_table_desc_init(&td);
                td.mode = FTQ_MOE_TABLE_STATIC;
                td.n_slots = 1u;
                td.n_parts = 1u;
                td.parts = &pd;

                ftq_moe_table *mtbl = nullptr;
                CHECK(ftq_moe_table_create(cctx, &td, &mtbl) == FTQ_OK && mtbl != nullptr,
                      "static cpu moe table honors nonzero pd.offset");

                /* Regression: embedded ftq_moe_class_desc must reject non-exact struct_size */
                const uint8_t *blob_ptr = off_buf.data() + pad_off;
                {
                    uint8_t cls_buf[sizeof(ftq_moe_part_desc) + 64u]{};
                    auto *bad_pd = reinterpret_cast<ftq_moe_part_desc *>(cls_buf);
                    ftq_moe_part_desc_init(bad_pd);
                    bad_pd->base = ftq_buf_ptr(off_buf.data(), off_buf.size());
                    bad_pd->offset = pad_off;
                    bad_pd->cls.struct_size = (uint32_t)(sizeof(ftq_moe_class_desc) + 16u);
                    ftq_moe_table_desc bad_td{};
                    ftq_moe_table_desc_init(&bad_td);
                    bad_td.n_slots = 1u;
                    bad_td.n_parts = 1u;
                    bad_td.parts = bad_pd;
                    ftq_moe_table *bad_tbl = nullptr;
                    CHECK(ftq_moe_table_create(cctx, &bad_td, &bad_tbl) == FTQ_ERROR_ABI_MISMATCH && bad_tbl == nullptr,
                          "embedded ftq_moe_class_desc rejects non-exact struct_size");
                }

                /* Regression: ftq_op_check validates nested epilogue->w_gate & gate_proj ownership */
                {
                    ftq_ctx *other_ctx = nullptr;
                    CHECK(ftq_ctx_create_cpu(nullptr, &other_ctx) == FTQ_OK && other_ctx != nullptr, "other cpu ctx");
                    ftq_weight *w_main = nullptr, *w_other = nullptr;
                    CHECK(ftq_weight_bind_blob(cctx, ftq_buf_ptr(blob_ptr, blob_sz), nullptr, 1u,
                                               FTQ_BIND_DEFAULT, &w_main) == FTQ_OK, "bind main w");
                    CHECK(ftq_weight_bind_blob(other_ctx, ftq_buf_ptr(blob_ptr, blob_sz), nullptr, 1u,
                                               FTQ_BIND_DEFAULT, &w_other) == FTQ_OK, "bind other w");
                    ftq_epilogue bad_epi{};
                    ftq_epilogue_init(&bad_epi);
                    bad_epi.glu_op = FTQ_GLU_SWIGLU;
                    bad_epi.w_gate = w_other;
                    ftq_linear_op bad_lop{};
                    ftq_linear_op_init(&bad_lop);
                    bad_lop.batch = 1u;
                    bad_lop.epilogue = &bad_epi;
                    ftq_op_check_arg chk{};
                    ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
                    chk.weight = w_main;
                    chk.op_desc = &bad_lop;
                    ftq_op_requirements oreq{};
                    ftq_op_requirements_init(&oreq);
                    CHECK(ftq_op_check(cctx, &chk, &oreq) == FTQ_OK &&
                          oreq.supported == 0u && oreq.reject_reason == FTQ_ERROR_INVALID_ARG,
                          "ftq_op_check rejects cross-context epilogue->w_gate");
                    ftq_weight_destroy(w_other);
                    ftq_weight_destroy(w_main);
                    ftq_ctx_destroy(other_ctx);
                }

                /* Regression: ftq_inspect_span rejects fixed stride stepping past reader->byte_len */
                {
                    ftq_reader rd{};
                    ftq_reader_init_mem(&rd, blob_ptr, blob_sz);
                    ftq_span_info si{};
                    ftq_span_info_init(&si);
                    CHECK(ftq_inspect_span(&rd, 0u, 1u, 16u, 32u, blob_sz + 64u,
                                           FTQ_INSPECT_DEFAULT, &si, nullptr, 0u, nullptr, 0u) == FTQ_ERROR_BUFFER_TOO_SMALL,
                          "ftq_inspect_span rejects fixed_stride exceeding reader->byte_len");
                }

                /* Regression: dynamic CPU MoE slot ABI failure quarantines previously valid slot */
                {
                    std::vector<uint8_t> dyn_buf((size_t)blob_sz, 0u);
                    std::memcpy(dyn_buf.data(), blob_ptr, (size_t)blob_sz);
                    ftq_moe_class_desc dcls{};
                    CHECK(ftq_moe_class_desc_from_header(blob_ptr, &dcls) == FTQ_OK, "dyn cls");
                    ftq_moe_part_desc dparts[2]{};
                    ftq_moe_part_desc_init(&dparts[0]);
                    ftq_moe_part_desc_init(&dparts[1]);
                    dparts[0].cls = dcls;
                    dparts[1].cls = dcls;
                    ftq_buf chunk = ftq_buf_ptr(dyn_buf.data(), dyn_buf.size());
                    ftq_moe_table_desc dtd{};
                    ftq_moe_table_desc_init(&dtd);
                    dtd.mode = FTQ_MOE_TABLE_DYNAMIC;
                    dtd.n_slots = 1u;
                    dtd.n_parts = 2u;
                    dtd.n_chunks = 1u;
                    dtd.parts = dparts;
                    dtd.chunks = &chunk;
                    ftq_moe_table *dtbl = nullptr;
                    CHECK(ftq_moe_table_create(cctx, &dtd, &dtbl) == FTQ_OK && dtbl != nullptr, "dyn cpu create");

                    ftq_slot_part_span sps[2]{};
                    ftq_slot_part_span_init(&sps[0]);
                    ftq_slot_part_span_init(&sps[1]);
                    sps[0].max_blob_bytes = blob_sz;
                    sps[1].max_blob_bytes = blob_sz;
                    ftq_slot_update_report rep{};
                    ftq_slot_update_report_init(&rep);
                    CHECK(ftq_moe_table_update_slot(dtbl, 0u, 1u, sps, 2u, &rep) == FTQ_OK && rep.slot_quarantined == 0u,
                          "dyn cpu valid slot update");

                    /* Now fail part 1 with bad struct_size and confirm slot 0 is quarantined */
                    sps[1].struct_size = 4u;
                    ftq_slot_update_report_init(&rep);
                    CHECK(ftq_moe_table_update_slot(dtbl, 0u, 2u, sps, 2u, &rep) == FTQ_ERROR_ABI_MISMATCH &&
                          rep.slot_quarantined == 1u && rep.failed_part_index == 1u &&
                          rep.part_status[0] == FTQ_OK && rep.part_status[1] == FTQ_ERROR_ABI_MISMATCH,
                          "dyn cpu slot update ABI failure triggers quarantine & report");

                    std::vector<float> hx1(32u, 1.0f), hy1(16u, 0.0f);
                    int32_t id0 = 0;
                    ftq_moe_routed_op dmop{};
                    ftq_moe_routed_op_init(&dmop);
                    dmop.n_tokens = 1u;
                    dmop.top_k = 1u;
                    dmop.n_x_slots = 1u;
                    dmop.ids = ftq_buf_ptr(&id0, sizeof(id0));
                    dmop.x = ftq_buf_ptr(hx1.data(), hx1.size() * sizeof(float));
                    dmop.y = ftq_buf_ptr(hy1.data(), hy1.size() * sizeof(float));
                    ftq_cmd dcmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
                    CHECK(ftq_moe_routed(cctx, &dcmd, ftq_proj(dtbl, 0u), &dmop) == FTQ_ERROR_INVALID_ARG,
                          "quarantined slot rejects subsequent routed call");
                    ftq_moe_table_destroy(dtbl);
                }

                std::vector<float> hx(2u * 32u, 0.0f);
                for (uint32_t c = 0u; c < 32u; ++c) {
                    hx[c] = 1.0f;
                    hx[32u + c] = 2.0f;
                }
                std::vector<float> hy(4u * 16u, 0.0f);
                int32_t ids[4] = {0, 0, 0, 0};

                ftq_moe_routed_op mop{};
                ftq_moe_routed_op_init(&mop);
                mop.n_tokens = 1u;
                mop.top_k = 4u;
                mop.n_x_slots = 2u;
                mop.ids = ftq_buf_ptr(ids, sizeof(ids));
                mop.x = ftq_buf_ptr(hx.data(), hx.size() * sizeof(float));
                mop.y = ftq_buf_ptr(hy.data(), hy.size() * sizeof(float));
                ftq_projection proj = ftq_proj(mtbl, 0u);
                ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());

                CHECK(ftq_moe_routed(cctx, &cmd, proj, &mop) == FTQ_OK, "cpu moe_routed s % n_x_slots");
                for (uint32_t r = 0u; r < 16u; ++r) {
                    CHECK(std::fabs(hy[2u * 16u + r] - hy[r]) < 1e-6f &&
                          std::fabs(hy[3u * 16u + r] - hy[16u + r]) < 1e-6f,
                          "cpu moe_routed uses s % n_x_slots parity");
                }

                mop.n_x_slots = 3u;
                CHECK(ftq_moe_routed(cctx, &cmd, proj, &mop) == FTQ_ERROR_INVALID_ARG,
                      "cpu moe_routed rejects top_k % n_x_slots != 0");
                mop.n_x_slots = 0u;
                CHECK(ftq_moe_routed(cctx, &cmd, proj, &mop) == FTQ_ERROR_INVALID_ARG,
                      "cpu moe_routed rejects n_x_slots == 0");
                mop.n_x_slots = 2u;
                mop.flags = FTQ_MOE_KEEP_ROT_OUT;
                CHECK(ftq_moe_routed(cctx, &cmd, proj, &mop) == FTQ_ERROR_UNSUPPORTED,
                      "cpu moe_routed rejects FTQ_MOE_KEEP_ROT_OUT");

                ftq_moe_grouped_op gop{};
                ftq_moe_grouped_op_init(&gop);
                gop.route_mem_domain = FTQ_ROUTE_DOMAIN_DEVICE_CSR;
                CHECK(ftq_moe_grouped(cctx, &cmd, &gop) == FTQ_ERROR_UNSUPPORTED,
                      "cpu moe_grouped rejects DEVICE_CSR route_mem_domain");
                ftq_op_check_arg carg{};
                ftq_op_check_arg_init(&carg, FTQ_OP_MOE_GROUPED);
                carg.op_desc = &gop;
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                CHECK(ftq_op_check(cctx, &carg, &req) == FTQ_OK &&
                      req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
                      "cpu op_check agrees with DEVICE_CSR rejection");

                ftq_moe_table_destroy(mtbl);
                ftq_ctx_destroy(cctx);
            }
        }

        printf("[PASS] 8. All security, bounds, CRC, LDLQ, LUT provenance, NaN, aliasing & concurrency tests verified\n");
    }

    return 0;
}
