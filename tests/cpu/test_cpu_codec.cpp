// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_common.hpp"

#include <algorithm>
#include <cstring>

int ftq_test_cpu_codec(void) {
    ftq_test::Rng rng;
    printf("FTQ v%s (ABI %u) | CPU ISA mask = 0x%x\n", ftq_version_string(), ftq_abi_version(), ftq_cpu_features());

    /* 1. Validate all 57 rates from 1.000 to 8.000 bpw (0.125 step) */
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; q3++) {
        ftq_rate_spec rs{};
        CHECK(ftq_rate_info(q3, &rs) == FTQ_OK, "rate_info valid");
        CHECK(rs.tile_bytes == 4u * q3, "exact tile bytes = 4 * rate_q3");
        CHECK((rs.coarse_words + rs.fine_words) * 4u == rs.tile_bytes, "exact word sum");
        CHECK(rs.nc >= 16u && rs.nc <= 46u && (rs.nc % 2u) == 0u, "nc bounds");
        CHECK(rs.fine_bits <= FTQ_FINE_BITS_MAX, "fine_bits bounds");
    }
    ftq_rate_spec bad_rs{};
    CHECK(ftq_rate_info(7, &bad_rs) == FTQ_E_BAD_RATE, "reject q3<8");
    CHECK(ftq_rate_info(65, &bad_rs) == FTQ_E_BAD_RATE, "reject q3>64");
    printf("[PASS] 1. All 57 rates (1.000..8.000 bpw @ 0.125 step) schedule verified\n");

    /* 2. FWHT-128 exact involution / orthogonality check */
    {
        std::vector<float> a(256), orig(256);
        for (float &v : a) v = rng.grand();
        orig = a;
        uint8_t signs[32];
        for (int i = 0; i < 32; i++) signs[i] = (uint8_t)(i * 37 + 13);
        ftq_fwht128_f32(a.data(), 2, signs, 1); /* R = H * diag(s) */
        ftq_fwht128_f32(a.data(), 2, signs, 0); /* R^T = diag(s) * H */
        double max_err = 0.0;
        for (size_t i = 0; i < 256; i++) max_err = std::max(max_err, std::fabs((double)a[i] - orig[i]));
        CHECK(max_err < 1e-5, "FWHT-128 roundtrip orthogonal");
        printf("[PASS] 2. FWHT-128 orthogonality (max_err = %.2e)\n", max_err);
    }

    /* 3. Round-trip Encode -> Decode -> GEMV -> Blob Serialize/Deserialize across 1.0..8.0 bpw */
    ftq::ThreadPool pool(4);
    const uint32_t R = 128, C = 256;
    std::vector<float> W((size_t)R * C), x(C);
    for (float &v : W) v = rng.grand();
    for (float &v : x) v = rng.grand();
    std::vector<float> y_true(R, 0.0f);
    for (uint32_t r = 0; r < R; r++) {
        double acc = 0;
        for (uint32_t c = 0; c < C; c++) acc += (double)W[(size_t)r * C + c] * x[c];
        y_true[r] = (float)acc;
    }

    const uint16_t test_rates[] = { 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64 };
    const double min_snr_fp16[] = { 5.2, 8.2, 11.2, 14.0, 17.0, 19.9, 22.9, 25.8, 28.8, 34.8, 40.8, 46.8 };
    const double min_snr_i8[]   = { 5.2, 8.2, 11.2, 14.0, 17.0, 19.8, 22.7, 25.4, 28.3, 33.0, 35.5, 38.0 };
    double prev_snr = -1e9;
    for (size_t ti = 0; ti < sizeof(test_rates) / sizeof(test_rates[0]); ti++) {
        uint16_t q3 = test_rates[ti];
        /* Explicitly test INT8-1024 across 1.0..8.0 bpw (including lossless dequant_i8) */
        auto encoded = ftq::encode_f32(W.data(), R, C, q3, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_EXACT, &pool,
                                       nullptr, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
        auto tv = encoded.view();
        CHECK(ftq_tensor_validate(&tv) == FTQ_OK, "encoded tensor valid");

        /* Blob round-trip with full-blob header+body CRC32 */
        uint64_t bsz = 0, bw = 0;
        CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "blob_size");
        std::vector<uint64_t> blob64((size_t)((bsz + 7u) / 8u), 0);
        uint8_t *blob = reinterpret_cast<uint8_t *>(blob64.data());
        CHECK(ftq_blob_write(&tv, blob, bsz, &bw) == FTQ_OK && bw == bsz, "blob_write");
        ftq_tensor parsed{};
        CHECK(ftq_blob_read(blob, bsz, &parsed) == FTQ_OK, "blob_read");

        /* Decode full matrix */
        std::vector<float> Wrec((size_t)R * C, 0.0f);
        CHECK(ftq_decode_f32(&parsed, 0, 0, Wrec.data(), (ptrdiff_t)C * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode_f32");
        double snr = ftq_test::calc_snr_db(W, Wrec);
        CHECK(snr >= min_snr_i8[ti], "INT8-1024 SNR meets threshold");
        CHECK(snr > prev_snr, "SNR strictly monotonic");
        prev_snr = snr;

        /* Verify exact INT8 grid dequant_i8 reconstruction matches decode_f32(KEEP_ROTATED) within tolerance */
        std::vector<float> Wrot((size_t)R * C, 0.0f);
        CHECK(ftq_decode_f32(&parsed, 0, 0, Wrot.data(), (ptrdiff_t)C * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "decode_f32 rot");
        std::vector<int8_t> q8((size_t)R * C);
        std::vector<float> sc8(R);
        CHECK(ftq_dequant_i8(&parsed, 0, 0, q8.data(), (ptrdiff_t)C, sc8.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "dequant_i8");
        double max_i8_diff = 0.0;
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t c = 0; c < C; c++) {
                float w_from_i8 = (float)q8[(size_t)r * C + c] * sc8[r];
                max_i8_diff = std::max(max_i8_diff, std::fabs((double)Wrot[(size_t)r * C + c] - w_from_i8));
            }
        }
        CHECK(max_i8_diff < 1e-6, "INT8 dequant_i8 reconstruction matches decode_f32(KEEP_ROTATED) within tolerance");

        /* Fused GEMV matches decoded matrix matvec to < 1e-4 relative error */
        std::vector<float> y_gemv(R, 0.0f), y_dec(R, 0.0f);
        CHECK(ftq_gemv_f32(&parsed, x.data(), y_gemv.data(), nullptr) == FTQ_OK, "gemv_f32");
        for (uint32_t r = 0; r < R; r++) {
            double acc = 0;
            for (uint32_t c = 0; c < C; c++) acc += (double)Wrec[(size_t)r * C + c] * x[c];
            y_dec[r] = (float)acc;
        }
        double gemv_err = 0.0, ynorm = 0.0;
        for (uint32_t r = 0; r < R; r++) {
            double d = y_gemv[r] - y_dec[r];
            gemv_err += d * d;
            ynorm += (double)y_dec[r] * y_dec[r];
        }
        double rel_gemv = std::sqrt(gemv_err / (ynorm + 1e-30));
        CHECK(rel_gemv < 1e-4, "fused GEMV matches decoded matvec");

        /* Also verify FP16-1024 high-precision SNR at key high bitrates */
        if (q3 == 32u || q3 == 48u || q3 == 64u) {
            auto enc16 = ftq::encode_f32(W.data(), R, C, q3, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_EXACT, &pool,
                                         nullptr, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
            auto tv16 = enc16.view();
            std::vector<float> W16((size_t)R * C, 0.0f);
            CHECK(ftq_decode_f32(&tv16, 0, 0, W16.data(), (ptrdiff_t)C * sizeof(float), 0, nullptr) == FTQ_OK, "fp16 decode");
            double snr16 = ftq_test::calc_snr_db(W, W16);
            CHECK(snr16 >= min_snr_fp16[ti], "FP16-1024 SNR meets SOTA threshold");
        }

        printf("  rate=%5.3f bpw (q3=%2u) | INT8-1024 SNR=%6.3f dB | dequant_i8 diff=%.1e | GEMV rel=%.2e | blob=%llu B\n",
               q3 / 8.0, q3, snr, max_i8_diff, rel_gemv, (unsigned long long)bsz);
    }
    printf("[PASS] 3. Full 1.0..8.0 bpw roundtrip + header CRC32 + lossless INT8 dequant + GEMV verified\n");

    /* 3b. Default LUT selection threshold (>= 5.5 bpw / rate_q3 >= 44 -> FTQ_LUT_FP16_1024) */
    {
        ftq_format fmt_lo{}, fmt_hi{};
        ftq_format_init(&fmt_lo, 16u, 16u, 43u);
        ftq_format_init(&fmt_hi, 16u, 16u, 44u);
        CHECK(fmt_lo.lut_kind == FTQ_LUT_INT8_1024, "rate_q3=43 format_init defaults to INT8_1024");
        CHECK(fmt_hi.lut_kind == FTQ_LUT_FP16_1024, "rate_q3=44 format_init defaults to FP16_1024");
        std::vector<float> W16(16u * 16u, 0.25f);
        auto e_lo = ftq::encode_f32(W16.data(), 16u, 16u, 43u, 0u, FTQ_QUALITY_FAST, &pool);
        auto e_hi = ftq::encode_f32(W16.data(), 16u, 16u, 44u, 0u, FTQ_QUALITY_FAST, &pool);
        CHECK(e_lo.fmt.lut_kind == FTQ_LUT_INT8_1024, "encode_f32 rate_q3=43 defaults to INT8_1024");
        CHECK(e_hi.fmt.lut_kind == FTQ_LUT_FP16_1024, "encode_f32 rate_q3=44 defaults to FP16_1024");
    }

    /* 4. Variable-rate per tile-row + true non-multiple shape (50 x 70) including logical dequant_i8 */
    {
        const uint32_t VR = 50, VC = 70;
        std::vector<float> Wv((size_t)VR * VC);
        for (float &v : Wv) v = rng.grand();
        uint16_t rrates[4] = { 16, 24, 32, 40 }; /* 4 tile rows for 50 logical rows (padded to 64) */
        ftq_encode_opts opts{};
        ftq_encode_opts_init(&opts);
        opts.quality = FTQ_QUALITY_BALANCED;
        opts.row_rates_q3 = rrates;
        auto enc = ftq::encode_f32(Wv.data(), VR, VC, 24, FTQ_F_VAR_RATE, FTQ_QUALITY_BALANCED, &pool, &opts);
        auto tv = enc.view();
        CHECK(ftq_tensor_validate(&tv) == FTQ_OK, "var-rate valid");
        std::vector<float> Wrec((size_t)VR * VC);
        CHECK(ftq_decode_f32(&tv, 0, 0, Wrec.data(), (ptrdiff_t)VC * sizeof(float), 0, nullptr) == FTQ_OK, "var-rate decode");
        /* Logical-size dequant_i8 must NOT overflow a VR x VC buffer */
        std::vector<int8_t> q8((size_t)VR * VC + 16, 0x55);
        std::vector<float> sc8(VR + 4, -99.0f);
        CHECK(ftq_dequant_i8(&tv, 0, 0, q8.data(), (ptrdiff_t)VC, sc8.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "logical dequant_i8");
        CHECK(q8[(size_t)VR * VC] == 0x55 && sc8[VR] == -99.0f, "logical dequant_i8 does not write past logical bounds");
        double snrs[3];
        for (int tr = 0; tr < 3; tr++) {
            std::vector<float> a(Wv.begin() + tr * 16 * VC, Wv.begin() + (tr + 1) * 16 * VC);
            std::vector<float> b(Wrec.begin() + tr * 16 * VC, Wrec.begin() + (tr + 1) * 16 * VC);
            snrs[tr] = ftq_test::calc_snr_db(a, b);
        }
        CHECK(snrs[0] > 10.5 && snrs[1] > snrs[0] + 4.5 && snrs[2] > snrs[1] + 4.5, "var-rate per-row SNRs");
        printf("[PASS] 4. Variable-rate + non-multiple 50x70 + logical dequant_i8 (%.2f / %.2f / %.2f dB)\n", snrs[0], snrs[1], snrs[2]);
    }

    /* 5. Unrotated heavy-tail Laplacian + Custom Quantile LUT + Curvature Weighting */
    {
        const uint32_t HR = 64, HC = 128;
        std::vector<float> Wh((size_t)HR * HC);
        for (float &v : Wh) v = rng.laplace();
        std::vector<float> imp(HC, 1.0f);
        for (uint32_t c = 0; c < HC; c += 8u) imp[c] = 20.0f; /* outlier activation channels mixed inside every tile */

        /* 5. Unrotated heavy-tail Laplacian + Custom Quantile LUT + Curvature Weighting */
        ftq_encode_opts o_base{}; ftq_encode_opts_init(&o_base);
        o_base.quality = FTQ_QUALITY_EXACT;
        auto e_gauss = ftq::encode_f32(Wh.data(), HR, HC, 24, 0, FTQ_QUALITY_EXACT, &pool, &o_base);

        ftq_encode_opts o_cust{}; ftq_encode_opts_init(&o_cust);
        o_cust.quality = FTQ_QUALITY_EXACT;
        o_cust.fit_custom_lut = 1u;
        o_cust.weight_kind = FTQ_WEIGHT_DIAG;
        o_cust.weights_imp = imp.data();
        auto e_cust = ftq::encode_f32(Wh.data(), HR, HC, 24, 0, FTQ_QUALITY_EXACT, &pool, &o_cust);

        std::vector<float> r_g((size_t)HR * HC), r_c((size_t)HR * HC);
        auto tvg = e_gauss.view(), tvc = e_cust.view();
        CHECK(ftq_decode_f32(&tvg, 0, 0, r_g.data(), (ptrdiff_t)HC * sizeof(float), 0, nullptr) == FTQ_OK, "decode gauss");
        CHECK(ftq_decode_f32(&tvc, 0, 0, r_c.data(), (ptrdiff_t)HC * sizeof(float), 0, nullptr) == FTQ_OK, "decode custom");

        double werr_g = 0, werr_c = 0;
        for (uint32_t r = 0; r < HR; r++)
            for (uint32_t c = 0; c < HC; c++) {
                double dg = Wh[(size_t)r * HC + c] - r_g[(size_t)r * HC + c];
                double dc = Wh[(size_t)r * HC + c] - r_c[(size_t)r * HC + c];
                werr_g += imp[c] * dg * dg;
                werr_c += imp[c] * dc * dc;
            }
        CHECK(werr_c < werr_g * 0.85, "custom LUT + curvature weighting reduces weighted error >15%");
        printf("[PASS] 5. Unrotated heavy-tail + custom LUT + curvature weighting (weighted MSE %.1f%% reduction)\n",
               100.0 * (1.0 - werr_c / werr_g));
    }


    return 0;
}
