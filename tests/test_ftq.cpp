// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.hpp"
#if defined(FTQ_WITH_METAL)
#  include "ftq/ftq_metal.h"
#endif
#if defined(FTQ_WITH_CUDA)
#  include "ftq/ftq_cuda.h"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static double urand() {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return ((g_rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static float grand() {
    return (float)(std::sqrt(-2.0 * std::log(urand())) * std::cos(2.0 * 3.14159265358979323846 * urand()));
}
static float laplace() {
    double u = urand();
    const double b = 1.0 / std::sqrt(2.0);
    return (float)((u < 0.5) ? b * std::log(2.0 * u) : -b * std::log(2.0 * (1.0 - u)));
}

static double calc_snr_db(const std::vector<float> &ref, const std::vector<float> &rec) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        sig += (double)ref[i] * ref[i];
        double d = (double)ref[i] - (double)rec[i];
        err += d * d;
    }
    return 10.0 * std::log10(sig / (err + 1e-30));
}

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); return 1; } } while (0)

int main() {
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
        for (float &v : a) v = grand();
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
    for (float &v : W) v = grand();
    for (float &v : x) v = grand();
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
        double snr = calc_snr_db(W, Wrec);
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
            double snr16 = calc_snr_db(W, W16);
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
        for (float &v : Wv) v = grand();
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
            snrs[tr] = calc_snr_db(a, b);
        }
        CHECK(snrs[0] > 10.5 && snrs[1] > snrs[0] + 4.5 && snrs[2] > snrs[1] + 4.5, "var-rate per-row SNRs");
        printf("[PASS] 4. Variable-rate + non-multiple 50x70 + logical dequant_i8 (%.2f / %.2f / %.2f dB)\n", snrs[0], snrs[1], snrs[2]);
    }

    /* 5. Unrotated heavy-tail Laplacian + Custom Quantile LUT + Curvature Weighting */
    {
        const uint32_t HR = 64, HC = 128;
        std::vector<float> Wh((size_t)HR * HC);
        for (float &v : Wh) v = laplace();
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

#if defined(FTQ_WITH_METAL)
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
#endif

#if defined(FTQ_WITH_CUDA)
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
        extern int ftq_test_cuda_interop(void);
        CHECK(ftq_test_cuda_interop() == 0, "CUDA zero-copy & async stream interop");
    }
#endif

    /* 8. P0/P1/P2 security, bounds, aliasing, concurrency & scale-clamp regression tests */
    {
        /* 8a. Overflow-safe shape & workspace queries */
        ftq_format bad_fmt{};
        ftq_format_init(&bad_fmt, 1u, std::numeric_limits<uint32_t>::max(), 16u);
        ftq_buffer_sizes bsz{};
        CHECK(ftq_encode_sizes(&bad_fmt, nullptr, &bsz) == FTQ_E_BAD_SHAPE, "1 x UINT32_MAX rejected");

        ftq_format huge_fmt{};
        ftq_format_init(&huge_fmt, 1u << 31, 1u << 31, 16u);
        size_t wb = 0, wa = 0;
        CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &huge_fmt, nullptr, 1u, &wb, &wa) == FTQ_E_BAD_SHAPE, "huge workspace rejected");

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
            CHECK(ftq_blob_read(bp + 4, bsz_n - 4, &tv2) == FTQ_E_BAD_ALIGNMENT, "blob 4-mod-8 rejected");
            /* Corrupt payload_bytes = UINT64_MAX - 32 (wraparound attack) */
            std::vector<uint64_t> evil = aligned_buf;
            uint8_t *ep = reinterpret_cast<uint8_t *>(evil.data());
            uint64_t wrap_len = std::numeric_limits<uint64_t>::max() - 32ull;
            std::memcpy(ep + 40, &wrap_len, sizeof(wrap_len));
            CHECK(ftq_blob_read(ep, bsz_n, &tv2) == FTQ_E_CORRUPT, "blob wraparound rejected");
        }

        /* 8c. ROT_OUT_128-only decode must not depend on dirty workspace contents */
        {
            std::vector<float> W1(16, 0.5f);
            auto enc = ftq::encode_f32(W1.data(), 1, 16, 16, FTQ_F_ROT_OUT_128, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            size_t dws = 0, dwa = 64;
            CHECK(ftq_workspace_size(FTQ_OP_DECODE, &tv.fmt, nullptr, 1u, &dws, &dwa) == FTQ_OK, "decode ws");
            std::vector<float> ws0(dws / sizeof(float) + 16, 0.0f);
            std::vector<float> ws1(dws / sizeof(float) + 16, 1.0f);
            std::vector<float> out0(16), out1(16);
            ftq_exec ex0{ ws0.data(), ws0.size() * sizeof(float), nullptr, nullptr, 1 };
            ftq_exec ex1{ ws1.data(), ws1.size() * sizeof(float), nullptr, nullptr, 1 };
            CHECK(ftq_decode_f32(&tv, 0, 0, out0.data(), 16 * sizeof(float), 0, &ex0) == FTQ_OK, "dec rot_out ws0");
            CHECK(ftq_decode_f32(&tv, 0, 0, out1.data(), 16 * sizeof(float), 0, &ex1) == FTQ_OK, "dec rot_out ws1");
            for (int i = 0; i < 16; i++) CHECK(out0[i] == out1[i], "ROT_OUT_128 decode independent of workspace");
            /* 8d. ftq_decode_f16 on padded tail [1, 2) must not underflow */
            uint16_t sentinel = 0xBEEFu;
            CHECK(ftq_decode_f16(&tv, 1, 2, &sentinel, 16 * sizeof(uint16_t), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "f16 padded tail safe");
            CHECK(sentinel == 0xBEEFu, "f16 padded tail untouched");
        }

        /* 8e. In-place aliased GEMV (x == y) */
        {
            auto enc = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            std::vector<float> xin(32, 1.0f), yref(32, 0.0f), yinplace = xin;
            CHECK(ftq_gemv_f32(&tv, xin.data(), yref.data(), nullptr) == FTQ_OK, "gemv ref");
            CHECK(ftq_gemv_f32(&tv, yinplace.data(), yinplace.data(), nullptr) == FTQ_OK, "gemv inplace");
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
            CHECK(ftq_blob_write(&parsed, bp, bsz_n, &bsz_n) == FTQ_E_INVALID_ARG, "blob_write overlap rejected");
            /* Flipping a header byte (rate_q3 at offset 28) must fail full-blob CRC check */
            bp[28] ^= 1u;
            CHECK(ftq_blob_read(bp, bsz_n, &parsed) == FTQ_E_CORRUPT, "header bit-flip detected by CRC");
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
            CHECK(ftq_encode_f32(&fmt, &eo, Wnan.data(), 16 * sizeof(float), &out, nullptr) == FTQ_E_INVALID_ARG, "NaN rejected");
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), -64, &out, nullptr) == FTQ_E_INVALID_ARG, "negative stride rejected");
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 8 * sizeof(float), &out, nullptr) == FTQ_E_BUFFER_TOO_SMALL, "short stride rejected");
            ftq_exec bad_ex{ nullptr, 0, ftq_pool_parallel_for, pool.raw(), 0u };
            CHECK(ftq_encode_f32(&fmt, &eo, W.data(), 16 * sizeof(float), &out, &bad_ex) == FTQ_E_INVALID_ARG, "pfor n_workers==0 rejected");
        }

        /* 8j. Reverse-Cholesky LDLQ proxy-loss test on BOTH asymmetric directions:
         *   Case 1 (a=1, c=9, b=2.7): c > 2a; wrong L*D*L^T blows up >5x, correct U*D*U^T improves ~8%.
         *   Case 2 (a=9, c=1, b=2.7): a > 2c; correct U*D*U^T cuts proxy loss by >40%. */
        {
            const uint32_t LR = 32, LC = 32;
            std::vector<float> Wl((size_t)LR * LC);
            for (float &v : Wl) v = grand();
            struct Case { float a, c, b, max_ratio; const char *label; };
            Case cases[] = {
                {1.0f, 9.0f, 2.7f, 0.96f, "a=1,c=9 (c>2a)"},
                {9.0f, 1.0f, 2.7f, 0.65f, "a=9,c=1 (a>2c)"},
            };
            ftq_encode_opts o_none{}; ftq_encode_opts_init(&o_none); o_none.quality = FTQ_QUALITY_EXACT;
            auto e_none = ftq::encode_f32(Wl.data(), LR, LC, 16, 0, FTQ_QUALITY_EXACT, &pool, &o_none);
            std::vector<float> r_none((size_t)LR * LC);
            auto tn = e_none.view();
            CHECK(ftq_decode_f32(&tn, 0, 0, r_none.data(), (ptrdiff_t)LC * sizeof(float), 0, nullptr) == FTQ_OK, "dec none");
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
                CHECK(ftq_decode_f32(&tl, 0, 0, r_ldlq.data(), (ptrdiff_t)LC * sizeof(float), 0, nullptr) == FTQ_OK, "dec ldlq");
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
            CHECK(ftq_tensor_validate(&bad_null) == FTQ_E_INVALID_ARG, "NULL t->lut rejected");

            ftq_format bad_ver = tv.fmt;
            bad_ver.lut_version = 99u;
            CHECK(ftq_format_validate(&bad_ver) == FTQ_E_UNSUPPORTED, "unknown lut_version rejected");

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

            /* 8l. ftq_blob_parse_header + ftq_tensor_from_sections + padded stored dequant_i8 */
            ftq_blob_layout lay{};
            CHECK(ftq_blob_parse_header(bp, bsz_k, &lay) == FTQ_OK, "blob_parse_header");
            CHECK(lay.payload_offset == 64u && lay.lut_bytes == 0u, "header layout offsets");
            ftq_section_spans sp{};
            sp.payload = bp + lay.payload_offset; sp.payload_bytes = lay.payload_bytes;
            sp.scales = bp + lay.scales_offset;   sp.scales_bytes = lay.scales_bytes;
            ftq_tensor tv_sp{};
            CHECK(ftq_tensor_from_sections(&lay.fmt, &sp, &tv_sp) == FTQ_OK, "tensor_from_sections");
            CHECK(tv_sp.lut == ftq_builtin_lut_resolve(FTQ_LUT_INT8_1024, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1),
                  "tensor_from_sections resolves non-NULL built-in lut");
            sp.scales_bytes -= 2u;
            CHECK(ftq_tensor_from_sections(&lay.fmt, &sp, &tv_sp) == FTQ_E_CORRUPT, "truncated span rejected");

            auto enc_r = ftq::encode_f32(W.data(), 17, 19, 32, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool);
            auto tvr = enc_r.view();
            std::vector<int8_t> qpad(128u * 128u);
            std::vector<float> scpad(128u);
            CHECK(ftq_dequant_i8(&tvr, 0, 0, qpad.data(), 128, scpad.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "dequant_i8 FTQ_DECODE_PADDED");
            CHECK(ftq_dequant_i8(&tvr, 0, 0, qpad.data(), 128, scpad.data(),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "dequant_i8 FTQ_DECODE_KEEP_ROTATED|PADDED");
            CHECK(ftq_dequant_i8(&tvr, 0, 0, qpad.data(), 128, scpad.data(), (1u << 2), nullptr) == FTQ_E_UNSUPPORTED,
                  "dequant_i8 rejects unknown flag bits");

            /* 8m. FTQ_DECODE_PADDED sentinel test (FP32 & FP16) + extreme fine_delta overflow guard */
            auto enc_nr = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
            auto tvnr = enc_nr.view();
            std::vector<float> f32_pad(32u * 32u, std::numeric_limits<float>::quiet_NaN());
            CHECK(ftq_decode_f32(&tvnr, 0, 0, f32_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                 FTQ_DECODE_PADDED, nullptr) == FTQ_E_INVALID_ARG,
                  "FTQ_DECODE_PADDED without KEEP_ROTATED rejected");
            CHECK(ftq_decode_f32(&tvnr, 0, 0, f32_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "CPU ftq_decode_f32 FTQ_DECODE_PADDED");
            for (float v : f32_pad) CHECK(std::isfinite(v), "CPU ftq_decode_f32 PADDED writes all 1024 elements");

            std::vector<uint16_t> f16_pad(32u * 32u, 0x7E00u); /* FP16 NaN sentinel */
            CHECK(ftq_decode_f16(&tvnr, 0, 0, f16_pad.data(), 32 * (ptrdiff_t)sizeof(uint16_t),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                  "CPU ftq_decode_f16 FTQ_DECODE_PADDED");
            for (uint16_t h : f16_pad) CHECK((h & 0x7C00u) != 0x7C00u, "CPU ftq_decode_f16 PADDED writes all 1024 elements");

            enc_nr.fmt.fine_delta = 1e30f; /* Valid finite fine_delta must safely fall back without signed overflow */
            auto tv_big = enc_nr.view();
            std::vector<int8_t> qbig(17u * 19u);
            std::vector<float> sbig(17u);
            CHECK(ftq_dequant_i8(&tv_big, 0, 0, qbig.data(), 19, sbig.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                  "extreme fine_delta=1e30f safe fallback");

            /* CPU exact-grid fine_delta=4.0f overflow row absmax fallback preserves full dynamic range */
            enc_nr.fmt.fine_delta = 4.0f;
            auto overflow_view = enc_nr.view();
            std::vector<float> fref(17u * 19u);
            CHECK(ftq_decode_f32(&overflow_view, 0, 0, fref.data(), 19 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu grid overflow decode");
            CHECK(ftq_dequant_i8(&overflow_view, 0, 0, qbig.data(), 19, sbig.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu grid overflow dq_i8");
            for (uint32_t r = 0; r < 17u; r++)
                for (uint32_t c = 0; c < 19u; c++)
                    CHECK(std::fabs((float)qbig[r * 19u + c] * sbig[r] - fref[r * 19u + c]) <= sbig[r] * 0.55f + 1e-5f,
                          "CPU fine_delta=4.0f overflowing row falls back to absmax");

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
                enc_mix.fmt.fine_delta = 1.5f; /* fine_delta * 64 = 96 (even integer -> tile-row 0 eligible) */
                auto tv_mix = enc_mix.view();
                std::vector<float> dec_mix(16u * 32u, 0.0f);
                CHECK(ftq_decode_f32(&tv_mix, 0, 0, dec_mix.data(), 32 * (ptrdiff_t)sizeof(float),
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

                const ptrdiff_t stride_bytes = 40; /* non-tight stride with 8 sentinel bytes/row */
                std::vector<int8_t> q_mix((size_t)16u * stride_bytes, (int8_t)0x5A);
                std::vector<float> s_mix(16u, -1.0f);
                CHECK(ftq_dequant_i8(&tv_mix, 0, 0, q_mix.data(), stride_bytes, s_mix.data(),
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
#if defined(FTQ_WITH_CUDA)
                {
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

                    /* Same fixture switched off-grid (fine_delta=0.1f): zero row 2 absmax fallback writes 0 codes & 0 scale */
                    enc_mix.fmt.fine_delta = 0.1f;
                    auto tv_off = enc_mix.view();
                    std::vector<int8_t> cq_off((size_t)16u * stride_bytes, (int8_t)0x5A);
                    std::vector<float> cs_off(16u, -1.0f);
                    CHECK(ftq_dequant_i8(&tv_off, 0, 0, cq_off.data(), stride_bytes, cs_off.data(),
                                         FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "off-grid zero row cpu dq_i8");
                    CHECK(cs_off[2] == 0.0f, "off-grid zero row 2 scale == 0");
                    for (uint32_t c = 0; c < 32u; c++)
                        CHECK(cq_off[(size_t)2u * stride_bytes + c] == 0, "off-grid zero row 2 codes == 0");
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
#else
                {
                    enc_mix.fmt.fine_delta = 0.1f;
                    auto tv_off = enc_mix.view();
                    std::vector<int8_t> cq_off((size_t)16u * stride_bytes, (int8_t)0x5A);
                    std::vector<float> cs_off(16u, -1.0f);
                    CHECK(ftq_dequant_i8(&tv_off, 0, 0, cq_off.data(), stride_bytes, cs_off.data(),
                                         FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "off-grid zero row cpu dq_i8");
                    CHECK(cs_off[2] == 0.0f, "off-grid zero row 2 scale == 0");
                    for (uint32_t c = 0; c < 32u; c++)
                        CHECK(cq_off[(size_t)2u * stride_bytes + c] == 0, "off-grid zero row 2 codes == 0");
                }
#endif
            }

            /* Unrotated non-16-multiple (16x40) LDLQ must not be shadowed by column padding */
            {
                const uint32_t NR = 16u, NC = 40u;
                std::vector<float> Wn((size_t)NR * NC);
                for (float &v : Wn) v = grand();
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
                CHECK(ftq_decode_f32(&t0, 0, 0, r0.data(), (ptrdiff_t)NC * sizeof(float), 0, nullptr) == FTQ_OK, "dec 16x40 none");
                CHECK(ftq_decode_f32(&t1, 0, 0, r1.data(), (ptrdiff_t)NC * sizeof(float), 0, nullptr) == FTQ_OK, "dec 16x40 ldlq");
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
        }

        printf("[PASS] 8. All security, bounds, CRC, LDLQ, LUT provenance, NaN, aliasing & concurrency tests verified\n");
    }

    printf("\nALL FTQ TESTS PASSED!\n");
    return 0;
}
