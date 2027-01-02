// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_common.hpp"
#include "test_cpu_v2_helpers.hpp"

#include <algorithm>
#include <cstring>

namespace {
int check_refinement_default() {
    ftq_test::Rng rng;
    std::vector<float> w(16 * 16);
    for (float &v : w) v = rng.grand();
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    CHECK(opts.refine_iters == 32u, "expected 32 refinement passes");
    auto encode = [&]() {
        return ftq::encode_f32(w.data(), 16, 16, 16, 0, FTQ_QUALITY_EXACT, nullptr, &opts);
    };
    const auto ref = encode();
    opts.refine_iters = 0;
    const auto automatic = encode();
    CHECK(ref.payload == automatic.payload && ref.scales == automatic.scales, "zero selects default refinement");
    opts.refine_iters = 1;
    const auto short_fit = encode();
    CHECK(ref.payload != short_fit.payload || ref.scales != short_fit.scales, "explicit refinement ignored");
    return 0;
}

int check_importance_scale() {
    ftq_test::Rng rng;
    std::vector<float> w(16 * 16), importance(16, 1.0f);
    for (auto &v : w) v = rng.grand();
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    opts.weight_kind = FTQ_WEIGHT_DIAG;
    opts.weights_imp = importance.data();
    for (uint32_t quality : {FTQ_QUALITY_EXACT, FTQ_QUALITY_BALANCED, FTQ_QUALITY_FAST}) {
        opts.quality = quality;
        for (bool with_zero : {false, true}) {
            std::fill(importance.begin(), importance.end(), 1.0f);
            if (with_zero) importance[0] = 0.f;
            const auto ref = ftq::encode_f32(w.data(), 16, 16, 16, 0, quality, nullptr, &opts);
            for (int exponent : {100, -100, -30, -32, 32}) {
                std::fill(importance.begin(), importance.end(), std::ldexp(1.0f, exponent));
                if (with_zero) importance[0] = 0.f;
                const auto enc = ftq::encode_f32(w.data(), 16, 16, 16, 0, quality, nullptr, &opts);
                CHECK(enc.payload == ref.payload && enc.scales == ref.scales,
                      "uniform rescaling of importance changed the quantizer");
            }
        }
    }
    std::vector<float> hessian(16 * 16);
    opts.weight_kind = FTQ_WEIGHT_LDLQ;
    opts.weights_imp = hessian.data();
    const auto encode_hessian = [&](int exponent) {
        for (int c = 0; c < 16; ++c) hessian[c * 17] = std::ldexp(float(c + 1), exponent);
        return ftq::encode_f32(w.data(), 16, 16, 16, 0, FTQ_QUALITY_EXACT, nullptr, &opts);
    };
    const auto ref = encode_hessian(0);
    for (int exponent : {-100, 100}) {
        const auto enc = encode_hessian(exponent);
        CHECK(enc.payload == ref.payload && enc.scales == ref.scales, "common Hessian scaling");
    }
    return 0;
}

int check_variable_size_bound() {
    ftq_format fmt{};
    ftq_format_init(&fmt, 32, 16, 16);
    fmt.flags = FTQ_FLAG_VAR_RATE;
    ftq_buffer_sizes nominal{}, bound{}, exact{};
    const uint16_t rates[] = {16, 17};
    CHECK(ftq_encode_sizes(&fmt, nullptr, &nominal) == FTQ_OK &&
          ftq_encode_sizes_upper_bound(&fmt, &bound) == FTQ_OK &&
          ftq_encode_sizes(&fmt, rates, &exact) == FTQ_OK, "variable-rate size query");
    CHECK(nominal.payload_bytes == 128 && exact.payload_bytes == 132 && bound.payload_bytes == 512,
          "unspecified row rates must bound every legal rate");
    const std::vector<float> w(32 * 16, 1.f);
    const auto enc = ftq::encode_f32(w.data(), 32, 16, 16, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST);
    CHECK(enc.payload.size() == 128 && enc.row_meta[1].byte_offset == 64,
          "encoding without a schedule still uses the nominal rate");
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    opts.row_rates_q3 = rates;
    ftq_encode_out out{};
    uint8_t payload[128] = {42};
    float scales[32]{};
    out.payload = payload;
    out.payload_cap = sizeof(payload);
    out.scales = scales;
    out.scales_cap = sizeof(scales);
    CHECK(ftq_encode_f32(&fmt, &opts, w.data(), 64, &out, nullptr) == FTQ_ERROR_BUFFER_TOO_SMALL &&
          payload[0] == 42, "nominal capacity insufficient for explicit schedule");
    fmt.struct_size = 0;
    CHECK(ftq_encode_sizes_upper_bound(&fmt, &bound) == FTQ_ERROR_ABI_MISMATCH, "validate original descriptor");
    return 0;
}

int check_adaptive_closure() {
    ftq_format fmt{};
    ftq_format_init(&fmt, 16, 16, 8);
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    size_t base = 0, bytes = 0, align = 0;
    CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, 2, &base, &align) == FTQ_OK, "exact scratch");
    CHECK(ftq_quality_adaptive(0) == FTQ_QUALITY_EXACT &&
          ftq_quality_adaptive(6) == FTQ_QUALITY_ADAPTIVE_6 &&
          ftq_quality_adaptive(32) == FTQ_QUALITY_ADAPTIVE_32, "adaptive presets");
    for (uint32_t q : {3u, 0x10000u, 0x10001u, 0x10021u, ftq_quality_adaptive(1), ftq_quality_adaptive(33)}) {
        opts.quality = q;
        CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, 2, &bytes, &align) == FTQ_ERROR_INVALID_ARG,
              "invalid adaptive quality");
    }
    for (unsigned b = 2; b <= 32; ++b) {
        opts.quality = ftq_quality_adaptive(b);
        CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, 2, &bytes, &align) == FTQ_OK &&
              bytes == base + 2 * 65536 * sizeof(float), "adaptive scratch independent of budget");
    }

    ftq_test::Rng rng;
    ftq::ThreadPool pool(2);
    std::vector<float> w(4 * 128), decoded(w.size()), importance(128);
    for (auto &v : w) v = rng.grand();
    for (unsigned i = 0; i < 128; ++i) importance[i] = std::ldexp(float(i % 9), 100);
    opts.weight_kind = FTQ_WEIGHT_DIAG;
    opts.weights_imp = importance.data();
    bool improved = false;
    for (uint16_t rate : {8, 17, 23, 24, 32, 40, 48, 56, 64}) {
        opts.quality = FTQ_QUALITY_EXACT;
        const auto encode = [&](ftq::ThreadPool *workers) {
            return ftq::encode_f32(w.data(), 4, 128, rate, FTQ_FLAG_ROW_TILE, opts.quality, workers, &opts);
        };
        const auto ref = encode(nullptr);
        opts.quality = FTQ_QUALITY_ADAPTIVE_6;
        const auto enc = encode(&pool);
        CHECK(enc.scales == ref.scales && enc.fmt.fine_delta == ref.fmt.fine_delta,
              "adaptive must not change scale or fine-delta refinement");
        if (rate == 8 || rate == 48) {
            CHECK(enc.payload == encode(nullptr).payload, "adaptive worker determinism");
        }
        auto loss = [&](const ftq::OwnedTensor &t) {
            auto tv = t.view();
            if (ftq_test::cpu_decode_f32(&tv, 0, 0, decoded.data(), 512, 0, nullptr) != FTQ_OK) return -1.0;
            double sum = 0;
            for (size_t i = 0; i < w.size(); ++i) {
                double d = double(w[i]) - decoded[i];
                sum += d*d*importance[i % 128];
            }
            return sum;
        };
        const double a = loss(ref), b = loss(enc);
        CHECK(b >= 0 && b <= a, "adaptive weighted reconstruction regressed");
        improved |= b < a;
    }
    CHECK(improved, "adaptive must improve at least one weighted input");
    return 0;
}

int check_ring_boundary_error() {
    // Put the same large but representable value at the start of every tile.
    // A ring chosen from the open path alone can sacrifice this pair.
    ftq_test::Rng rng;
    std::vector<float> w(16 * 128), decoded(w.size());
    for (float &v : w) v = rng.grand();
    for (unsigned i = 0; i < 128; i += 16) w[i] = 3.1f;
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    opts.refine_iters = 1;
    for (uint16_t rate : {64, 63, 58, 48}) {
        const auto enc = ftq::encode_f32(w.data(), 16, 128, rate, 0, FTQ_QUALITY_EXACT, nullptr, &opts);
        const auto tv = enc.view();
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, decoded.data(), 512, 0, nullptr) == FTQ_OK,
              "ring boundary decode");
        double head = 0, rest = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            const double d = double(w[i]) - decoded[i];
            (i < 128 && i % 16 < 2 ? head : rest) += d * d;
        }
        if (!(head < rest / 4)) fprintf(stderr, "rate %u: head %g rest %g\n", rate, head, rest);
        CHECK(head < rest / 4, "tile starts dominate reconstruction error");
    }
    return 0;
}

int check_exact_fixed_boundary() {
    ftq_test::Rng rng;
    std::vector<float> w(128), decoded(128);
    for (auto &v : w) v = rng.grand();
    auto enc = ftq::encode_f32(w.data(), 1, 128, 8, FTQ_FLAG_ROW_TILE, FTQ_QUALITY_EXACT,
                               nullptr, nullptr, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
    const auto tv = enc.view();
    auto error = [&]() {
        if (ftq_test::cpu_decode_f32(&tv, 0, 0, decoded.data(), 512, 0, nullptr) != FTQ_OK) return -1.0;
        double sse = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            double d = double(w[i]) - decoded[i];
            sse += d * d;
        }
        return sse;
    };
    const double ref = error();
    CHECK(ref >= 0, "exact row decode");
    // Change one interior byte while keeping the 16-bit ring boundary and scale fixed.
    for (int v = 0; v < 256; ++v) {
        enc.payload[5] = uint8_t(v);
        CHECK(error() + 1e-4 >= ref, "better path at the same trellis boundary");
    }
    return 0;
}

int check_external_up() {
    std::vector<float> w(256, 0.25f), x(32, 0.5f), gate(32), up(40), y(40);
    const auto enc = ftq::encode_f32(w.data(), 16, 16, 16, 0, FTQ_QUALITY_FAST);
    const auto tv = enc.view();
    CHECK(ftq_test::cpu_gemm_f32(&tv, 2, x.data(), 64, gate.data(), 64, nullptr) == FTQ_OK, "gate reference");
    for (size_t i = 0; i < up.size(); ++i) up[i] = (float)i - 12.f;
    ftq_epilogue ep{};
    ftq_epilogue_init(&ep);
    ep.glu_op = FTQ_GLU_SWIGLU;
    ep.flags = FTQ_EPI_EXT_UP;
    ep.bias_kind = FTQ_BIAS_NONE;
    for (bool full : {false, true}) {
        ep.external_up = full ? ftq_buf_ptr(y.data(), y.size() * sizeof(float))
                              : ftq_buf_ptr(up.data(), up.size() * sizeof(float));
        ep.external_up_row_stride_bytes = full ? 80u : 0u;
        y = up;
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = 2u;
        lop.x = ftq_buf_ptr(x.data(), x.size() * sizeof(float));
        lop.y = ftq_buf_ptr(y.data(), y.size() * sizeof(float));
        lop.x_row_stride_bytes = 64u;
        lop.y_row_stride_bytes = 80u;
        lop.epilogue = &ep;
        CHECK(ftq_cpu_linear_view(&tv, nullptr, &lop, nullptr) == FTQ_OK, "external up");
        for (size_t i = 0; i < gate.size(); ++i) {
            const size_t out = (i / 16) * 20 + i % 16;
            const float ref = gate[i] / (1.f + std::exp(-gate[i])) * up[full ? out : i];
            CHECK(std::fabs(y[out] - ref) < 1e-5f, "external up matches reference");
        }
    }
    {
        ftq_linear_op lop_bad{};
        ftq_linear_op_init(&lop_bad);
        lop_bad.batch = 2u;
        lop_bad.x = ftq_buf_ptr(x.data(), x.size() * sizeof(float));
        lop_bad.y = ftq_buf_ptr(y.data(), y.size() * sizeof(float));
        lop_bad.x_row_stride_bytes = 64u;
        lop_bad.y_row_stride_bytes = 80u;
        lop_bad.epilogue = &ep;
        ep.external_up = ftq_buf_ptr(up.data(), up.size() * sizeof(float));
        CHECK(ftq_cpu_linear_view(&tv, &tv, &lop_bad, nullptr) == FTQ_ERROR_INVALID_ARG, "external up rejects second gate");
        ep.glu_op = FTQ_GLU_SITU;
        CHECK(ftq_cpu_linear_view(&tv, nullptr, &lop_bad, nullptr) == FTQ_ERROR_INVALID_ARG, "external up requires SITU alpha/limit flags");
        ep.flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = 1.f;
        ep.glu_limit = -1.f;
        CHECK(ftq_cpu_linear_view(&tv, nullptr, &lop_bad, nullptr) == FTQ_ERROR_INVALID_ARG, "external up rejects negative SITU limit");
        ep.glu_limit = 0.f;
        ep.flags |= FTQ_EPI_PACKED_GATE_UP;
        CHECK(ftq_cpu_linear_view(&tv, nullptr, &lop_bad, nullptr) == FTQ_ERROR_UNSUPPORTED, "external up rejects packed");
    }
    return 0;
}
int check_routed_expert_reuse() {
    constexpr uint32_t rows = 64u, cols = 16u, tokens = 16u, top_k = 2u;
    ftq_test::Rng rng;
    std::vector<float> w(rows * cols), x(tokens * cols);
    for (float &v : x) v = rng.grand();
    std::vector<uint64_t> blobs;
    std::vector<float> decoded(2u * rows * cols);
    uint64_t stride = 0u;
    for (uint32_t s = 0; s < 2u; ++s) {
        for (float &v : w) v = rng.grand();
        const auto weight = ftq::encode_f32(w.data(), rows, cols, FTQ_BPW_4_125, 0, FTQ_QUALITY_FAST);
        const auto tv = weight.view();
        uint64_t bytes = 0u;
        CHECK(ftq_blob_size(&tv, &bytes) == FTQ_OK, "routed expert reuse blob size");
        if (s == 0u) {
            stride = (bytes + 7u) & ~uint64_t(7u);
            blobs.resize(size_t(2u * stride / sizeof(uint64_t)));
        }
        uint64_t written = 0u;
        auto *blob = reinterpret_cast<uint8_t *>(blobs.data()) + s * stride;
        CHECK(ftq_blob_write(&tv, blob, stride, &written) == FTQ_OK && written == bytes,
              "routed expert reuse serialize");
        ftq_decode_op decode{};
        ftq_decode_op_init(&decode);
        decode.dst = ftq_buf_ptr(decoded.data() + s * rows * cols, rows * cols * sizeof(float));
        CHECK(ftq_cpu_decode_view(&tv, &decode, nullptr) == FTQ_OK, "routed expert reuse reference decode");
    }
    ftq_ctx *ctx = nullptr;
    CHECK(ftq_ctx_create_cpu(nullptr, &ctx) == FTQ_OK, "routed expert reuse context");
    ftq_moe_part_desc part{};
    ftq_moe_part_desc_init(&part);
    part.base = ftq_buf_ptr(blobs.data(), 2u * stride);
    part.stride_bytes = stride;
    ftq_moe_table_desc table_desc{};
    ftq_moe_table_desc_init(&table_desc);
    table_desc.mode = FTQ_MOE_TABLE_STATIC;
    table_desc.n_slots = 2u;
    table_desc.n_parts = 1u;
    table_desc.parts = &part;
    ftq_moe_table *table = nullptr;
    CHECK(ftq_moe_table_create(ctx, &table_desc, &table) == FTQ_OK, "routed expert reuse table");
    std::vector<int32_t> ids(tokens * top_k);
    for (uint32_t t = 0u; t < tokens; ++t) {
        ids[t * top_k] = int32_t(t % 2u);
        ids[t * top_k + 1u] = 1 - ids[t * top_k];
    }
    std::vector<float> y(tokens * top_k * rows);
    ftq_moe_routed_op op{};
    ftq_moe_routed_op_init(&op);
    op.n_tokens = tokens;
    op.top_k = top_k;
    op.n_x_slots = 1u;
    op.ids = ftq_buf_ptr(ids.data(), ids.size() * sizeof(int32_t));
    op.x = ftq_buf_ptr(x.data(), x.size() * sizeof(float));
    op.y = ftq_buf_ptr(y.data(), y.size() * sizeof(float));

    uint32_t dispatches = 0u;
    const ftq_cmd cmd = ftq_cmd_cpu(
        [](void *counter, ftq_task_fn fn, void *task, uint32_t n) {
            ++*static_cast<uint32_t *>(counter);
            fn(task, 0u, n, 0u);
        }, &dispatches, 1u, ftq_buf_null());
    const auto proj = ftq_proj(table, 0u);
    CHECK(ftq_moe_routed(ctx, &cmd, proj, &op) == FTQ_OK, "routed expert reuse dispatch");
    CHECK(dispatches == 2u, "routed prefill dispatches once per reused expert");
    auto matches_reference = [&](uint32_t r0, uint32_t r1) {
        double err = 0.0, energy = 0.0;
        for (size_t i = 0u; i < ids.size(); ++i) {
            for (uint32_t r = r0; r < r1; ++r) {
                double expected = 0.0;
                for (uint32_t c = 0u; c < cols; ++c) {
                    expected += double(x[i / top_k * cols + c]) * decoded[(size_t(ids[i]) * rows + r) * cols + c];
                }
                const double diff = expected - y[i * (r1 - r0) + r - r0];
                err += diff * diff;
                energy += expected * expected;
            }
        }
        return err < 1e-6 * energy;
    };
    CHECK(matches_reference(0u, rows), "routed prefill matches independent dot products");

    dispatches = 0u;
    op.row_begin = 16u;
    op.row_end = 48u;
    CHECK(ftq_moe_routed(ctx, &cmd, proj, &op) == FTQ_OK && dispatches == 2u,
          "aligned partial rows still reuse experts");
    CHECK(matches_reference(16u, 48u), "routed partial rows match independent dot products");
    op.row_begin = op.row_end = 0u;

    ftq_cmd scratch_cmd = cmd;
    scratch_cmd.scratch = op.y;
    dispatches = 0u;
    CHECK(ftq_moe_routed(ctx, &scratch_cmd, proj, &op) == FTQ_OK && dispatches == tokens * top_k,
          "caller scratch keeps the original traversal");
    CHECK(matches_reference(0u, rows), "routed scratch fallback matches the reference");

    dispatches = 0u;
    op.prec_flags = FTQ_EXEC_DECODE;
    CHECK(ftq_moe_routed(ctx, &cmd, proj, &op) == FTQ_OK && dispatches == tokens * top_k,
          "deterministic decode keeps per-slot dispatch");
    dispatches = 0u;
    ids.back() = -1;
    op.prec_flags = FTQ_PREC_F32;
    CHECK(ftq_moe_routed(ctx, &cmd, proj, &op) == FTQ_ERROR_INVALID_ARG && dispatches == tokens * top_k - 1u,
          "missing route keeps traversal and error semantics");
    ftq_moe_table_destroy(table);
    ftq_ctx_destroy(ctx);
    return 0;
}

} // namespace

int ftq_test_cpu_codec(void) {
    if (check_routed_expert_reuse() != 0) return 1;
    int errors = check_refinement_default();
    errors += check_importance_scale();
    errors += check_variable_size_bound();
    errors += check_external_up();
    errors += check_exact_fixed_boundary();
    errors += check_ring_boundary_error();
    errors += check_adaptive_closure();
    if (errors) return 1;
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
    CHECK(ftq_rate_info(7, &bad_rs) == FTQ_ERROR_BAD_RATE, "reject q3<8");
    CHECK(ftq_rate_info(65, &bad_rs) == FTQ_ERROR_BAD_RATE, "reject q3>64");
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
        auto encoded = ftq::encode_f32(W.data(), R, C, q3, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_EXACT, &pool,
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
        CHECK(ftq_test::cpu_decode_f32(&parsed, 0, 0, Wrec.data(), (ptrdiff_t)C * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode_f32");
        double snr = ftq_test::calc_snr_db(W, Wrec);
        CHECK(snr >= min_snr_i8[ti], "INT8-1024 SNR meets threshold");
        CHECK(snr > prev_snr, "SNR strictly monotonic");
        prev_snr = snr;

        /* Verify exact INT8 grid dequant_i8 reconstruction matches decode_f32(KEEP_ROTATED) within tolerance */
        std::vector<float> Wrot((size_t)R * C, 0.0f);
        CHECK(ftq_test::cpu_decode_f32(&parsed, 0, 0, Wrot.data(), (ptrdiff_t)C * sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "decode_f32 rot");
        std::vector<int8_t> q8((size_t)R * C);
        std::vector<float> sc8(R);
        CHECK(ftq_test::cpu_dequant_i8(&parsed, 0, 0, q8.data(), (ptrdiff_t)C, sc8.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "dequant_i8");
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
        CHECK(ftq_test::cpu_gemv_f32(&parsed, x.data(), y_gemv.data(), nullptr) == FTQ_OK, "gemv_f32");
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
            auto enc16 = ftq::encode_f32(W.data(), R, C, q3, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_EXACT, &pool,
                                         nullptr, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
            auto tv16 = enc16.view();
            std::vector<float> W16((size_t)R * C, 0.0f);
            CHECK(ftq_test::cpu_decode_f32(&tv16, 0, 0, W16.data(), (ptrdiff_t)C * sizeof(float), 0, nullptr) == FTQ_OK, "fp16 decode");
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
        auto enc = ftq::encode_f32(Wv.data(), VR, VC, 24, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_BALANCED, &pool, &opts);
        auto tv = enc.view();
        CHECK(ftq_tensor_validate(&tv) == FTQ_OK, "var-rate valid");
        std::vector<float> Wrec((size_t)VR * VC);
        CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, Wrec.data(), (ptrdiff_t)VC * sizeof(float), 0, nullptr) == FTQ_OK, "var-rate decode");
        /* Logical-size dequant_i8 must NOT overflow a VR x VC buffer */
        std::vector<int8_t> q8((size_t)VR * VC + 16, 0x55);
        std::vector<float> sc8(VR + 4, -99.0f);
        CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, q8.data(), (ptrdiff_t)VC, sc8.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "logical dequant_i8");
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
        CHECK(ftq_test::cpu_decode_f32(&tvg, 0, 0, r_g.data(), (ptrdiff_t)HC * sizeof(float), 0, nullptr) == FTQ_OK, "decode gauss");
        CHECK(ftq_test::cpu_decode_f32(&tvc, 0, 0, r_c.data(), (ptrdiff_t)HC * sizeof(float), 0, nullptr) == FTQ_OK, "decode custom");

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

    /* 9. Multi-threaded CPU/NEON decode_f16 & dequant_i8 parity (rot, odd shapes, nc36/40/44, use_i16 vs !use_i16) */
    {
        ftq::ThreadPool pool8(8);
        std::vector<uint8_t> ws8(16ull << 20);
        ftq_exec ex8{};
        ex8.ws = ws8.data();
        ex8.ws_bytes = ws8.size();
        ex8.pfor = ftq_pool_parallel_for;
        ex8.pfor_ctx = pool8.raw();
        ex8.n_workers = 8u;

        auto fp16_to_f32_ref = [](uint16_t h) -> float {
            uint32_t s = (uint32_t)(h & 0x8000u) << 16;
            uint32_t e = (h >> 10) & 0x1Fu;
            uint32_t m = h & 0x3FFu;
            uint32_t bits = 0u;
            if (e == 0u) {
                if (m == 0u) bits = s;
                else {
                    e = 113u;
                    while ((m & 0x400u) == 0u) { m <<= 1; --e; }
                    m &= 0x3FFu;
                    bits = s | (e << 23) | (m << 13);
                }
            } else if (e == 31u) {
                bits = s | 0x7F800000u | (m << 13);
            } else {
                bits = s | ((e + 112u) << 23) | (m << 13);
            }
            float out;
            std::memcpy(&out, &bits, sizeof(out));
            return out;
        };

        struct CpuDecCase { uint32_t r, c; uint16_t q3; uint32_t flags; uint32_t df; };
        const CpuDecCase cases[] = {
            {17u, 19u, 18u, 0u, FTQ_DECODE_DEFAULT},
            {17u, 19u, 32u, FTQ_FLAG_ROT_IN_128, FTQ_DECODE_DEFAULT},
            {17u, 19u, 32u, FTQ_FLAG_ROT_OUT_128, FTQ_DECODE_DEFAULT},
            {17u, 19u, 40u, FTQ_FLAG_ROT_BOTH_128, FTQ_DECODE_DEFAULT},
            {17u, 19u, 44u, FTQ_FLAG_ROT_BOTH_128, FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED},
            {129u, 131u, 40u, FTQ_FLAG_ROT_OUT_128, FTQ_DECODE_DEFAULT}, /* pc=144 (not multiple of 128) */
            {145u, 147u, 18u, 0u, FTQ_DECODE_DEFAULT},
            {145u, 147u, 20u, FTQ_FLAG_ROT_IN_128, FTQ_DECODE_DEFAULT},
            {145u, 147u, 22u, FTQ_FLAG_ROT_OUT_128, FTQ_DECODE_DEFAULT},
            {145u, 147u, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_DECODE_DEFAULT},
            {145u, 147u, 44u, FTQ_FLAG_ROT_BOTH_128, FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED},
        };
        for (const auto &cs : cases) {
            std::vector<float> W((size_t)cs.r * cs.c);
            for (float &v : W) v = rng.grand();
            ftq::OwnedTensor enc = ftq::encode_f32(W.data(), cs.r, cs.c, cs.q3, cs.flags, FTQ_QUALITY_FAST, &pool8);
            auto tv = enc.view();
            ftq_buffer_sizes sz{};
            CHECK(ftq_encode_sizes(&tv.fmt, nullptr, &sz) == FTQ_OK, "mt decode_f16 sizes");
            const uint32_t out_r = (cs.df & FTQ_DECODE_PADDED) ? sz.padded_rows : cs.r;
            const uint32_t out_c = (cs.df & FTQ_DECODE_PADDED) ? sz.padded_cols : cs.c;

            std::vector<uint16_t> s_f16((size_t)out_r * out_c), m_f16((size_t)out_r * out_c);
            std::vector<float> s_f32((size_t)out_r * out_c), m_f32((size_t)out_r * out_c);
            CHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, s_f16.data(), (ptrdiff_t)(out_c * sizeof(uint16_t)), cs.df, nullptr) == FTQ_OK, "st f16");
            CHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, m_f16.data(), (ptrdiff_t)(out_c * sizeof(uint16_t)), cs.df, &ex8) == FTQ_OK, "mt f16");
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, s_f32.data(), (ptrdiff_t)(out_c * sizeof(float)), cs.df, nullptr) == FTQ_OK, "st f32");
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, m_f32.data(), (ptrdiff_t)(out_c * sizeof(float)), cs.df, &ex8) == FTQ_OK, "mt f32");
            CHECK(std::memcmp(s_f16.data(), m_f16.data(), s_f16.size() * sizeof(uint16_t)) == 0,
                  "MT decode_f16 bit-identical to single-thread");
            for (size_t i = 0; i < s_f32.size(); ++i) {
                CHECK(std::fabs(s_f32[i] - m_f32[i]) <= 1e-6f * (1.0f + std::fabs(s_f32[i])),
                      "MT decode_f32 matches single-thread");
                CHECK(std::fabs(fp16_to_f32_ref(m_f16[i]) - m_f32[i]) <= 2e-3f * (1.0f + std::fabs(m_f32[i])),
                      "MT decode_f16 matches decode_f32 within FP16 precision");
            }
        }

        /* MT dequant_i8 parity: normal use_i16 (abs(half_step)<=128) and large half_step (>128 fallback + independent ref) */
        const uint16_t dq_rates[] = {16u, 18u, 20u, 22u, 24u, 28u, 32u};
        const uint32_t Rq = 145u, Cq = 147u;
        std::vector<float> Wq((size_t)Rq * Cq);
        for (float &v : Wq) v = rng.grand();
        for (uint16_t q3 : dq_rates) {
            ftq::OwnedTensor enc = ftq::encode_f32(Wq.data(), Rq, Cq, q3, FTQ_FLAG_ROT_BOTH_128,
                                                   FTQ_QUALITY_FAST, &pool8, nullptr,
                                                   FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            /* fine_delta=4.25f gives half_step=136 (>128, exercises int32 NEON path) */
            const float deltas[2] = {0.0f, 4.25f};
            const unsigned nd = (q3 >= 24u) ? 2u : 1u;
            for (unsigned di = 0; di < nd; ++di) {
                if (deltas[di] > 0.0f) enc.fmt.fine_delta = deltas[di];
                auto tv = enc.view();
                for (uint32_t df : {FTQ_DECODE_DEFAULT, FTQ_DECODE_PADDED}) {
                    ftq_buffer_sizes sz{};
                    CHECK(ftq_encode_sizes(&tv.fmt, nullptr, &sz) == FTQ_OK, "mt dq sizes");
                    const uint32_t out_r = (df & FTQ_DECODE_PADDED) ? sz.padded_rows : Rq;
                    const uint32_t out_c = (df & FTQ_DECODE_PADDED) ? sz.padded_cols : Cq;
                    std::vector<int8_t> sq((size_t)out_r * out_c), mq((size_t)out_r * out_c);
                    std::vector<float> ssc(out_r), msc(out_r);
                    CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, sq.data(), (ptrdiff_t)out_c, ssc.data(), df, nullptr) == FTQ_OK, "st dq");
                    CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, mq.data(), (ptrdiff_t)out_c, msc.data(), df, &ex8) == FTQ_OK, "mt dq");
                    CHECK(std::memcmp(sq.data(), mq.data(), sq.size()) == 0, "MT dequant_i8 codes bit-identical to ST");
                    for (uint32_t r = 0; r < out_r; ++r)
                        CHECK(ssc[r] == msc[r], "MT dequant_i8 scales bit-identical to ST");
                }
            }
        }
        /* N3: Independent dequant_i8 parity across half_step=136 (>128, fallback to absmax & scalar ref) */
        {
            const uint32_t GR = 33u, GC = 51u;
            std::vector<float> GW((size_t)GR * GC);
            for (size_t i = 0; i < GW.size(); ++i) GW[i] = ((i % 2u) == 0u) ? -0.1f : 0.1f;
            ftq::OwnedTensor enc_g = ftq::encode_f32(GW.data(), GR, GC, 24u, 0u, FTQ_QUALITY_FAST,
                                                     &pool8, nullptr, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_g.fmt.fine_delta = 4.25f; /* half_step = 136 (>128); exercises int32 path + absmax requant */
            auto tv_g = enc_g.view();
            std::vector<int8_t> sq((size_t)GR * GC), mq((size_t)GR * GC);
            std::vector<float> ssc(GR), msc(GR);
            CHECK(ftq_test::cpu_dequant_i8(&tv_g, 0, 0, sq.data(), (ptrdiff_t)GC, ssc.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "grid st dq");
            CHECK(ftq_test::cpu_dequant_i8(&tv_g, 0, 0, mq.data(), (ptrdiff_t)GC, msc.data(), FTQ_DECODE_DEFAULT, &ex8) == FTQ_OK, "grid mt dq");
            CHECK(std::memcmp(sq.data(), mq.data(), sq.size()) == 0, "N3 half_step>128 mt==st");
            for (uint32_t r = 0; r < GR; ++r) {
                CHECK(ssc[r] == msc[r], "N3 half_step>128 scale mt==st");
            }
            std::vector<float> dec32((size_t)GR * GC);
            CHECK(ftq_test::cpu_decode_f32(&tv_g, 0, 0, dec32.data(), (ptrdiff_t)(GC * sizeof(float)),
                                           FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "grid f32 ref");
            bool clipped = false;
            for (uint32_t r = 0; r < GR; ++r) {
                const float grid = fp16_to_f32_ref(((const uint16_t *)tv_g.scales)[r]) / 64.f;
                for (uint32_t c = 0; c < GC; ++c) {
                    const size_t idx = (size_t)r * GC + c;
                    if (std::fabs(dec32[idx]) > 127.f * grid) clipped = true;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                    float qf = (float)mq[(size_t)r * GC + c] * msc[r];
                    CHECK(std::fabs(qf - dec32[(size_t)r * GC + c]) <= 1e-2f * (1.0f + std::fabs(dec32[(size_t)r * GC + c])),
                          "N3 half_step>128 reconstructed value matches independent f32 decode");
#else
                    const float code = std::round(dec32[idx] / grid);
                    CHECK(msc[r] == grid && mq[idx] == std::clamp(code, -127.f, 127.f), "grid saturation");
#endif
                }
            }
            CHECK(clipped, "exercise actual grid overflow");
        }
        /* Ring-plan sweep q3 = 8..31 covering all even nc=16..46 (incl. 18,20,22,26,28,30,34,38,42,46) */
        {
            const uint32_t RR = 17u, RC = 19u;
            std::vector<float> RW((size_t)RR * RC), RX(RC, 0.3f);
            for (float &v : RW) v = rng.grand();
            for (uint16_t q3 = 8u; q3 <= 31u; ++q3) {
                ftq::OwnedTensor enc_r = ftq::encode_f32(RW.data(), RR, RC, q3, 0u, FTQ_QUALITY_FAST, &pool8);
                auto tv_r = enc_r.view();
                std::vector<float> df32((size_t)RR * RC), y(RR);
                std::vector<uint16_t> df16((size_t)RR * RC);
                std::vector<int8_t> dq((size_t)RR * RC);
                std::vector<float> dsc(RR);
                CHECK(ftq_test::cpu_decode_f32(&tv_r, 0, 0, df32.data(), (ptrdiff_t)(RC * sizeof(float)), 0u, &ex8) == FTQ_OK, "ring dec f32");
                CHECK(ftq_test::cpu_decode_f16(&tv_r, 0, 0, df16.data(), (ptrdiff_t)(RC * sizeof(uint16_t)), 0u, &ex8) == FTQ_OK, "ring dec f16");
                CHECK(ftq_test::cpu_dequant_i8(&tv_r, 0, 0, dq.data(), (ptrdiff_t)RC, dsc.data(), 0u, &ex8) == FTQ_OK, "ring dq i8");
                CHECK(ftq_test::cpu_gemv_f32(&tv_r, RX.data(), y.data(), &ex8) == FTQ_OK, "ring gemv");
                for (uint32_t r = 0; r < RR; ++r) {
                    double dot = 0.0;
                    for (uint32_t c = 0; c < RC; ++c) dot += (double)df32[(size_t)r * RC + c] * RX[c];
                    CHECK(std::fabs(dot - y[r]) <= 1e-4 * (1.0 + std::fabs(dot)), "ring GEMV matches decode_f32 dot");
                }
            }
            /* ROT_OUT partial tile-row alignment check: 8-aligned succeeds, unaligned fails FTQ_ERROR_INVALID_ARG */
            ftq::OwnedTensor enc_p = ftq::encode_f32(RW.data(), RR, RC, 32u, FTQ_FLAG_ROT_OUT_128, FTQ_QUALITY_FAST, &pool8);
            auto tv_p = enc_p.view();
            std::vector<float> pf32((size_t)128u * RC);
            CHECK(ftq_test::cpu_decode_f32(&tv_p, 1u, 8u, pf32.data(), (ptrdiff_t)(RC * sizeof(float)), 0u, &ex8) == FTQ_ERROR_INVALID_ARG,
                  "ROT_OUT partial unaligned tile_row_begin rejected");
            CHECK(ftq_test::cpu_decode_f32(&tv_p, 0u, 8u, pf32.data(), (ptrdiff_t)(RC * sizeof(float)), 0u, &ex8) == FTQ_OK,
                  "ROT_OUT partial 8-aligned range succeeds");
        }
        printf("[PASS] 9. Multi-threaded CPU/NEON decode_f16 & dequant_i8 parity (frac nc, odd shapes, half_step>128) verified\n");
    }

    /* 10. Cross-row GEMM aliasing & bounded reader inspect + descriptor init */
    {
        /* 10a. ftq_gemm_f32 cross-row aliasing (K=16, N=16, batch=2, y = x + 16) */
        const uint32_t N = 16u, K = 16u, batch = 2u;
        std::vector<float> W((size_t)N * K);
        for (float &v : W) v = rng.grand();
        ftq::OwnedTensor enc = ftq::encode_f32(W.data(), N, K, 32u, 0u, FTQ_QUALITY_FAST, &pool);
        auto tv = enc.view();

        std::vector<float> x_ref((size_t)batch * K), y_ref((size_t)batch * N, 0.0f);
        for (float &v : x_ref) v = rng.grand();
        CHECK(ftq_test::cpu_gemm_f32(&tv, batch, x_ref.data(), (ptrdiff_t)(K * sizeof(float)),
                                     y_ref.data(), (ptrdiff_t)(N * sizeof(float)), nullptr) == FTQ_OK,
              "gemm non-overlapping ref");

        std::vector<float> buf((size_t)(batch + 1u) * K, 0.0f);
        std::memcpy(buf.data(), x_ref.data(), (size_t)batch * K * sizeof(float));
        float *x_alias = buf.data();
        float *y_alias = buf.data() + K;
        CHECK(ftq_test::cpu_gemm_f32(&tv, batch, x_alias, (ptrdiff_t)(K * sizeof(float)),
                                     y_alias, (ptrdiff_t)(N * sizeof(float)), nullptr) == FTQ_OK,
              "gemm cross-row aliased");
        CHECK(std::memcmp(y_alias, y_ref.data(), (size_t)batch * N * sizeof(float)) == 0,
              "gemm cross-row aliased output bit-identical to non-overlapping ref");

        /* 10b. ftq_inspect_blob & ftq_moe_routed_op_init */
        uint64_t exact_size = 0u, bw = 0u;
        CHECK(ftq_blob_size(&tv, &exact_size) == FTQ_OK, "blob_size for bounded header test");
        std::vector<uint64_t> blob64((size_t)((exact_size + 7u) / 8u), 0);
        uint8_t *blob = reinterpret_cast<uint8_t *>(blob64.data());
        CHECK(ftq_blob_write(&tv, blob, exact_size, &bw) == FTQ_OK && bw == exact_size,
              "blob_write for bounded header test");

        ftq_blob_layout lay_exact{};
        uint8_t hdr_ex[64]{};
        ftq_reader rd_ex{};
        ftq_reader_init_mem(&rd_ex, blob, exact_size);
        CHECK(ftq_inspect_blob(&rd_ex, 0u, FTQ_INSPECT_DEFAULT, &lay_exact, hdr_ex) == FTQ_OK,
              "inspect_blob succeeds on exact_size");
        CHECK(lay_exact.blob_bytes == exact_size, "inspect_blob exact_size blob_bytes");

        ftq_blob_layout lay_over{};
        ftq_reader rd_ov{};
        ftq_reader_init_mem(&rd_ov, blob, exact_size + 256u);
        CHECK(ftq_inspect_blob(&rd_ov, 0u, FTQ_INSPECT_DEFAULT, &lay_over, hdr_ex) == FTQ_OK,
              "inspect_blob succeeds on exact_size + 256");
        CHECK(lay_over.blob_bytes == exact_size, "inspect_blob exact_size + 256 sets exact blob_bytes");

        ftq_blob_layout lay_small{};
        ftq_reader rd_sm{};
        ftq_reader_init_mem(&rd_sm, blob, exact_size - 1u);
        CHECK(ftq_inspect_blob(&rd_sm, 0u, FTQ_INSPECT_DEFAULT, &lay_small, hdr_ex) != FTQ_OK,
              "inspect_blob fails on exact_size - 1");
        ftq_reader_init_mem(&rd_sm, blob, 0u);
        CHECK(ftq_inspect_blob(&rd_sm, 0u, FTQ_INSPECT_DEFAULT, &lay_small, hdr_ex) == FTQ_ERROR_BUFFER_TOO_SMALL,
              "inspect_blob fails on max_bytes=0");
        ftq_reader_init_mem(&rd_sm, blob, 63u);
        CHECK(ftq_inspect_blob(&rd_sm, 0u, FTQ_INSPECT_DEFAULT, &lay_small, hdr_ex) == FTQ_ERROR_BUFFER_TOO_SMALL,
              "inspect_blob fails on max_bytes=63");

        ftq_moe_routed_op mdesc{};
        std::memset(&mdesc, 0xA5, sizeof(mdesc));
        ftq_moe_routed_op_init(&mdesc);
        CHECK(mdesc.struct_size == sizeof(ftq_moe_routed_op) && mdesc.flags == FTQ_MOE_DEFAULT &&
              mdesc.n_tokens == 0u && mdesc.top_k == 0u && mdesc.n_x_slots == 1u &&
              mdesc.n_logical_experts == 0u && mdesc.ids_slot_stride_bytes == 0u &&
              mdesc.ids_token_stride_bytes == 0u && mdesc.x_slot_stride_bytes == 0u &&
              mdesc.x_token_stride_bytes == 0u && mdesc.y_slot_stride_bytes == 0u &&
              mdesc.y_token_stride_bytes == 0u,
              "ftq_moe_routed_op_init zeroes fields cleanly and sets struct_size");

        printf("[PASS] 10. Cross-row GEMM aliasing & bounded blob header parser + descriptor init verified\n");
    }

    /* 11. Regression tests: tiny-scale dequant_i8 (2^-125) and 512-entry LUT GEMV/GEMM */
    {
        /* 11a. Tiny-scale absmax dequant_i8: 16x16 custom INT8 LUT [0..127], off-grid fine_delta=0.01f, scale=2^-125 */
        std::vector<int8_t> custom_lut(2048, 0);
        for (size_t i = 0; i < custom_lut.size(); ++i) {
            custom_lut[i] = (int8_t)(i % 128u);
        }
        custom_lut[0] = 127;
        custom_lut[1] = 64;

        ftq_format fmt{};
        ftq_format_init(&fmt, 16u, 16u, 24u); /* nc=32, fine_bits=2, tile_bytes=96 */
        fmt.flags = FTQ_FLAG_CUSTOM_LUT;
        fmt.lut_kind = FTQ_LUT_INT8_1024;
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        fmt.scale_kind = FTQ_SCALE_FP32;
        fmt.fine_delta = 0.01f; /* off-grid -> triggers absmax fallback */

        std::vector<uint32_t> payload(24u, 0u);
        payload[16] = 0x55555555u; /* row 0 fine_bits=2: u[c]=1 -> 1.979375 & 0.995 before scale */

        std::vector<float> scales(16u, 0.0f);
        scales[0] = std::ldexp(1.0f, -125);

        ftq_tensor t{};
        t.fmt = fmt;
        t.payload = reinterpret_cast<const uint8_t *>(payload.data());
        t.payload_bytes = payload.size() * sizeof(uint32_t);
        t.scales = scales.data();
        t.scales_bytes = scales.size() * sizeof(float);
        t.lut = custom_lut.data();
        CHECK(ftq_tensor_validate(&t) == FTQ_OK, "tiny-scale custom INT8 LUT tensor valid");

        std::vector<float> dec32(16u * 16u, 0.0f);
        CHECK(ftq_test::cpu_decode_f32(&t, 0, 0, dec32.data(), (ptrdiff_t)(16u * sizeof(float)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "tiny-scale decode_f32");
        CHECK(dec32[0] > 4.6e-38f && dec32[0] < 4.7e-38f, "tiny-scale decoded[0] ~ 4.65e-38");
        CHECK(dec32[1] > 2.3e-38f && dec32[1] < 2.4e-38f, "tiny-scale decoded[1] ~ 2.34e-38");

        std::vector<int8_t> q8(16u * 16u, 0);
        std::vector<float> sc8(16u, -1.0f);
        CHECK(ftq_test::cpu_dequant_i8(&t, 0, 0, q8.data(), (ptrdiff_t)16, sc8.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "tiny-scale dequant_i8 (16-col SIMD path)");
        CHECK(q8[0] == 127 && q8[1] == 64, "tiny-scale dequant_i8 produces [127, 64] rather than [127, 127]");
        CHECK(std::isfinite(sc8[0]) && sc8[0] > 0.0f && std::fpclassify(sc8[0]) == FP_SUBNORMAL,
              "tiny-scale dequant_i8 row_scales[0] is finite positive subnormal");
        CHECK(sc8[1] == 0.0f && q8[16] == 0 && q8[17] == 0, "zero-scale row produces zero codes and scale");

        /* Also exercise scalar tail path (cols=10 < 16) on the same 16x16 tile payload */
        ftq_tensor t_tail = t;
        t_tail.fmt.cols = 10u;
        std::vector<int8_t> q8_tail(16u * 10u, 0);
        std::vector<float> sc8_tail(16u, -1.0f);
        CHECK(ftq_test::cpu_dequant_i8(&t_tail, 0, 0, q8_tail.data(), (ptrdiff_t)10, sc8_tail.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
              "tiny-scale dequant_i8 (10-col scalar tail path)");
        CHECK(q8_tail[0] == 127 && q8_tail[1] == 64, "tiny-scale scalar tail produces [127, 64]");
        CHECK(sc8_tail[0] == sc8[0], "tiny-scale scalar tail scale matches SIMD scale");

        /* 11b. 512-entry LUT GEMV/GEMM parity (exercises PairLutF32 with 512 active entries) */
        const uint32_t R512 = 32u, C512 = 32u, B512 = 3u;
        std::vector<float> W512((size_t)R512 * C512), X512((size_t)B512 * C512);
        for (float &v : W512) v = rng.grand();
        for (float &v : X512) v = rng.grand();
        for (uint8_t lk : {FTQ_LUT_INT8_512, FTQ_LUT_FP16_512}) {
            auto enc512 = ftq::encode_f32(W512.data(), R512, C512, 24u, 0u, FTQ_QUALITY_FAST, &pool, nullptr, lk, FTQ_SCALE_FP16);
            auto tv512 = enc512.view();
            std::vector<float> Wdec((size_t)R512 * C512);
            CHECK(ftq_test::cpu_decode_f32(&tv512, 0, 0, Wdec.data(), (ptrdiff_t)(C512 * sizeof(float)), 0u, nullptr) == FTQ_OK,
                  "512-LUT decode_f32");
            std::vector<float> Y_gemv(R512, 0.0f), Y_gemm((size_t)B512 * R512, 0.0f);
            CHECK(ftq_test::cpu_gemv_f32(&tv512, X512.data(), Y_gemv.data(), nullptr) == FTQ_OK, "512-LUT gemv_f32");
            CHECK(ftq_test::cpu_gemm_f32(&tv512, B512, X512.data(), (ptrdiff_t)(C512 * sizeof(float)),
                                         Y_gemm.data(), (ptrdiff_t)(R512 * sizeof(float)), nullptr) == FTQ_OK,
                  "512-LUT gemm_f32");
            for (uint32_t b = 0; b < B512; ++b) {
                for (uint32_t r = 0; r < R512; ++r) {
                    double dot = 0.0;
                    for (uint32_t c = 0; c < C512; ++c) dot += (double)Wdec[(size_t)r * C512 + c] * X512[(size_t)b * C512 + c];
                    float g = Y_gemm[(size_t)b * R512 + r];
                    CHECK(std::fabs((double)g - dot) <= 1e-4 * (1.0 + std::fabs(dot)), "512-LUT GEMM matches decode dot");
                    if (b == 0u) CHECK(g == Y_gemv[r], "512-LUT GEMM batch[0] matches GEMV");
                }
            }
        }
        printf("[PASS] 11. Regression tests: tiny-scale dequant_i8 (2^-125) and 512-LUT GEMV/GEMM verified\n");
    }

    /* 12. Row-trellis (1x128, FTQ_FLAG_ROW_TILE) & ftq_get_rows_f32/f16 */
    {
        /* 12a. Validation & size contracts */
        ftq_format bad_rt_out{};
        ftq_format_init(&bad_rt_out, 7u, 128u, 16u);
        bad_rt_out.flags = FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_OUT_128;
        ftq_buffer_sizes bsz_bad{};
        CHECK(ftq_encode_sizes(&bad_rt_out, nullptr, &bsz_bad) != FTQ_OK, "ROW_TILE forbids ROT_OUT_128");

        ftq_format bad_rt_vr{};
        ftq_format_init(&bad_rt_vr, 7u, 128u, 16u);
        bad_rt_vr.flags = FTQ_FLAG_ROW_TILE | FTQ_FLAG_VAR_RATE;
        CHECK(ftq_encode_sizes(&bad_rt_vr, nullptr, &bsz_bad) != FTQ_OK, "ROW_TILE forbids VAR_RATE");

        /* 12b. Encode/decode/blob/get_rows across fb=0..6 & nc!=32, non-multiple cols, ROT_IN_128, custom LUT & LDLQ */
        struct RtCase { uint32_t R, C; uint16_t q3; uint32_t flags; uint32_t wkind; uint32_t fit_clut; double min_snr; };
        const RtCase rt_cases[] = {
            {7u, 128u,  8u, FTQ_FLAG_ROW_TILE,                      FTQ_WEIGHT_NONE, 0u,  4.0},
            {7u, 128u,  9u, FTQ_FLAG_ROW_TILE,                      FTQ_WEIGHT_NONE, 0u,  5.0},
            {7u, 200u, 16u, FTQ_FLAG_ROW_TILE,                      FTQ_WEIGHT_NONE, 0u, 10.0},
            {7u, 128u, 24u, FTQ_FLAG_ROW_TILE,                      FTQ_WEIGHT_NONE, 0u, 16.0},
            {7u, 128u, 25u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 0u, 16.5},
            {7u, 200u, 32u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 0u, 21.0},
            {7u, 128u, 33u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 0u, 22.0},
            {7u, 128u, 40u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 0u, 27.0},
            {7u, 128u, 48u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 1u, 30.0},
            {7u, 128u, 56u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 0u, 36.0},
            {7u, 128u, 64u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_NONE, 0u, 41.0},
            {7u, 128u, 16u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, FTQ_WEIGHT_LDLQ, 0u,  9.5},
        };
        for (const auto &rc : rt_cases) {
            std::vector<float> W((size_t)rc.R * rc.C);
            for (float &v : W) v = rng.grand();

            std::vector<float> H;
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
            eo.quality = FTQ_QUALITY_EXACT;
            eo.fit_custom_lut = rc.fit_clut;
            if (rc.wkind == FTQ_WEIGHT_LDLQ) {
                H.assign((size_t)rc.C * rc.C, 0.0f);
                for (uint32_t i = 0; i < rc.C; ++i) H[(size_t)i * rc.C + i] = 1.0f + 0.01f * (float)(i & 15u);
                eo.weight_kind = FTQ_WEIGHT_LDLQ;
                eo.weights_imp = H.data();
            }

            const uint32_t eff_flags = rc.flags | (rc.fit_clut ? FTQ_FLAG_CUSTOM_LUT : 0u);
            auto enc = ftq::encode_f32(W.data(), rc.R, rc.C, rc.q3, eff_flags,
                                       FTQ_QUALITY_EXACT, &pool, &eo, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16);
            auto tv = enc.view();

            ftq_buffer_sizes rsz{};
            CHECK(ftq_encode_sizes(&tv.fmt, nullptr, &rsz) == FTQ_OK, "row_tile sizes");
            const uint32_t pc = ((rc.C + 127u) / 128u) * 128u;
            CHECK(rsz.padded_rows == rc.R && rsz.padded_cols == pc, "row_tile zero row padding");
            CHECK(rsz.payload_bytes == (uint64_t)rc.R * (pc / 128u) * 2u * rc.q3, "row_tile payload formula");

            ftq_exec ex{};
            ex.pfor = ftq_pool_parallel_for;
            ex.pfor_ctx = pool.raw();
            ex.n_workers = 4u;

            std::vector<float> dec32((size_t)rc.R * rc.C);
            std::vector<uint16_t> dec16((size_t)rc.R * rc.C);
            CHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, dec32.data(), (ptrdiff_t)(rc.C * sizeof(float)), FTQ_DECODE_DEFAULT, &ex) == FTQ_OK,
                  "row_tile decode_f32");
            CHECK(ftq_test::cpu_decode_f16(&tv, 0, 0, dec16.data(), (ptrdiff_t)(rc.C * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, &ex) == FTQ_OK,
                  "row_tile decode_f16");
            double snr = ftq_test::calc_snr_db(W, dec32);
            CHECK(snr >= rc.min_snr, "row_tile SNR above floor");

            /* .ftq blob roundtrip & header parser */
            uint64_t bsz = 0u, written = 0u;
            CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "row_tile blob_size");
            std::vector<uint8_t> blob((size_t)bsz);
            CHECK(ftq_blob_write(&tv, blob.data(), bsz, &written) == FTQ_OK && written == bsz, "row_tile blob_write");
            ftq_blob_layout lay{};
            uint8_t hdr_rt[64]{};
            ftq_reader rd_rt{};
            ftq_reader_init_mem(&rd_rt, blob.data(), bsz);
            CHECK(ftq_inspect_blob(&rd_rt, 0u, FTQ_INSPECT_DEFAULT, &lay, hdr_rt) == FTQ_OK && lay.blob_bytes == bsz, "row_tile inspect_blob");
            ftq_tensor tv_blob{};
            CHECK(ftq_blob_read(blob.data(), bsz, &tv_blob) == FTQ_OK, "row_tile blob_read");
            std::vector<float> dec_blob((size_t)rc.R * rc.C);
            CHECK(ftq_test::cpu_decode_f32(&tv_blob, 0, 0, dec_blob.data(), (ptrdiff_t)(rc.C * sizeof(float)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                  "row_tile blob decode");
            CHECK(std::memcmp(dec32.data(), dec_blob.data(), dec32.size() * sizeof(float)) == 0, "row_tile blob decode bit-exact");

            /* ftq_get_rows F32 & F16 with duplicate/reordered IDs & padded dst stride */
            const int32_t ids[] = {5, 0, 6, 2, 0};
            // A mutable row lookup must validate only the rows it consumes.
            auto changed = enc;
            changed.scales[0] = changed.scales[1] = 0xff;
            try {
                auto row = changed.get_rows_f32(ids, 1u);
                CHECK(!std::memcmp(row.data(), dec32.data() + 5 * rc.C, rc.C * sizeof(float)), "unrelated scale");
            } catch (const ftq::Error &) {
                CHECK(false, "row lookup scanned unrelated scales");
            }
            bool rejected = false;
            try {
                changed.get_rows_f32(ids + 1, 1u);
            } catch (const ftq::Error &e) {
                rejected = e.code() == FTQ_ERROR_CORRUPT;
            }
            CHECK(rejected, "selected scale must be checked");
            const uint32_t n_ids = 5u;
            const uint32_t dst_cols = rc.C + 11u;
            std::vector<float> gr32((size_t)n_ids * dst_cols, -99.0f);
            std::vector<uint16_t> gr16((size_t)n_ids * dst_cols, 0xFFFFu);
            CHECK(ftq_test::cpu_get_rows_f32(&tv, ids, n_ids, gr32.data(), (ptrdiff_t)(dst_cols * sizeof(float)), FTQ_GET_ROWS_STRICT_OOB, &ex) == FTQ_OK,
                  "row_tile get_rows_f32");
            CHECK(ftq_test::cpu_get_rows_f16(&tv, ids, n_ids, gr16.data(), (ptrdiff_t)(dst_cols * sizeof(uint16_t)), FTQ_GET_ROWS_STRICT_OOB, &ex) == FTQ_OK,
                  "row_tile get_rows_f16");
            for (uint32_t k = 0; k < n_ids; ++k) {
                uint32_t r = (uint32_t)ids[k];
                CHECK(std::memcmp(&gr32[(size_t)k * dst_cols], &dec32[(size_t)r * rc.C], rc.C * sizeof(float)) == 0,
                      "row_tile get_rows_f32 matches decode_f32");
                CHECK(std::memcmp(&gr16[(size_t)k * dst_cols], &dec16[(size_t)r * rc.C], rc.C * sizeof(uint16_t)) == 0,
                      "row_tile get_rows_f16 matches decode_f16");
            }
            CHECK(ftq_test::cpu_get_rows_f32(&tv, nullptr, 0u, nullptr, (ptrdiff_t)(rc.C * sizeof(float)), FTQ_GET_ROWS_DEFAULT, nullptr) == FTQ_OK,
                  "row_tile get_rows n_rows=0");
            const int32_t bad_neg = -1, bad_oob = (int32_t)rc.R;
            CHECK(ftq_test::cpu_get_rows_f32(&tv, &bad_neg, 1u, gr32.data(), (ptrdiff_t)(dst_cols * sizeof(float)), FTQ_GET_ROWS_DEFAULT, nullptr) == FTQ_OK,
                  "row_tile get_rows default zero-fills negative id");
            CHECK(gr32[0] == 0.0f && gr32[rc.C - 1u] == 0.0f, "negative id zero-filled");
            CHECK(ftq_test::cpu_get_rows_f32(&tv, &bad_neg, 1u, gr32.data(), (ptrdiff_t)(dst_cols * sizeof(float)), FTQ_GET_ROWS_STRICT_OOB, nullptr) == FTQ_ERROR_INVALID_ARG,
                  "row_tile get_rows STRICT_OOB rejects negative id");
            CHECK(ftq_test::cpu_get_rows_f32(&tv, &bad_oob, 1u, gr32.data(), (ptrdiff_t)(dst_cols * sizeof(float)), FTQ_GET_ROWS_STRICT_OOB, nullptr) == FTQ_ERROR_INVALID_ARG,
                  "row_tile get_rows STRICT_OOB rejects oob id");
            CHECK(ftq_test::cpu_get_rows_f32(&tv, reinterpret_cast<const int32_t *>(gr32.data()), 1u, gr32.data(),
                                             (ptrdiff_t)(dst_cols * sizeof(float)), FTQ_GET_ROWS_STRICT_OOB, nullptr) == FTQ_ERROR_INVALID_ARG,
                  "row_tile get_rows rejects overlapping row_ids/dst");

            /* Unsupported compute ops reject ROW_TILE cleanly */
            size_t ws_b = 0, ws_a = 0;
            CHECK(ftq_workspace_size(FTQ_OP_LINEAR, &tv.fmt, nullptr, 1u, &ws_b, &ws_a) == FTQ_ERROR_UNSUPPORTED,
                  "workspace_size(LINEAR) rejects ROW_TILE");
            std::vector<float> dummy_x(rc.C, 1.0f), dummy_y(rc.R, 0.0f), dummy_sc(rc.R, 0.0f);
            std::vector<int8_t> dummy_q8((size_t)rc.R * rc.C, 0);
            CHECK(ftq_test::cpu_dequant_i8(&tv, 0, 0, dummy_q8.data(), (ptrdiff_t)rc.C, dummy_sc.data(), 0u, nullptr) == FTQ_ERROR_UNSUPPORTED,
                  "dequant_i8 rejects ROW_TILE");
            CHECK(ftq_test::cpu_gemv_f32(&tv, dummy_x.data(), dummy_y.data(), nullptr) == FTQ_ERROR_UNSUPPORTED,
                  "gemv_f32 rejects ROW_TILE");
            CHECK(ftq_test::cpu_gemm_f32(&tv, 1u, dummy_x.data(), (ptrdiff_t)(rc.C * sizeof(float)),
                                         dummy_y.data(), (ptrdiff_t)(rc.R * sizeof(float)), nullptr) == FTQ_ERROR_UNSUPPORTED,
                  "gemm_f32 rejects ROW_TILE");
        }

        /* 12c. ftq_get_rows also supports 16x16 tensors with ROT_BOTH_128 */
        const uint32_t Rm = 19u, Cm = 135u;
        std::vector<float> Wm((size_t)Rm * Cm);
        for (float &v : Wm) v = rng.grand();
        auto enc16 = ftq::encode_f32(Wm.data(), Rm, Cm, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool);
        auto tv16 = enc16.view();
        std::vector<float> dec16_f32((size_t)Rm * Cm);
        ftq_exec ex16{};
        ex16.pfor = ftq_pool_parallel_for;
        ex16.pfor_ctx = pool.raw();
        ex16.n_workers = 4u;
        CHECK(ftq_test::cpu_decode_f32(&tv16, 0, 0, dec16_f32.data(), (ptrdiff_t)(Cm * sizeof(float)), FTQ_DECODE_DEFAULT, &ex16) == FTQ_OK,
              "16x16 rot_both decode");
        const int32_t ids16[] = {18, 0, 15, 16, 3};
        std::vector<float> gr16_f32(5u * Cm, 0.0f);
        CHECK(ftq_test::cpu_get_rows_f32(&tv16, ids16, 5u, gr16_f32.data(), (ptrdiff_t)(Cm * sizeof(float)), FTQ_GET_ROWS_STRICT_OOB, &ex16) == FTQ_OK,
              "16x16 rot_both get_rows_f32");
        for (uint32_t k = 0; k < 5u; ++k) {
            for (uint32_t c = 0; c < Cm; ++c) {
                float a = gr16_f32[(size_t)k * Cm + c];
                float b = dec16_f32[(size_t)ids16[k] * Cm + c];
                CHECK(std::fabs(a - b) <= 1e-5f * (1.0f + std::fabs(b)), "16x16 rot_both get_rows_f32 matches decode");
            }
        }
        /* Reject ROW_TILE when passed only as w_gate in dual-matrix epilogue */
        std::vector<float> Wok(16u * 128u, 0.25f), Wgt(16u * 128u, 0.25f);
        auto enc_ok = ftq::encode_f32(Wok.data(), 16u, 128u, 16u, 0u, FTQ_QUALITY_FAST, &pool);
        auto enc_gt_rt = ftq::encode_f32(Wgt.data(), 16u, 128u, 16u, FTQ_FLAG_ROW_TILE, FTQ_QUALITY_FAST, &pool);
        auto tv_ok = enc_ok.view(), tv_gt_rt = enc_gt_rt.view();
        ftq_epilogue ep_rt{};
        ftq_epilogue_init(&ep_rt);
        ep_rt.glu_op = FTQ_GLU_SWIGLU;
        std::vector<float> xe(128u, 1.0f), ye(16u, 0.0f);
        ftq_linear_op lop_rt{};
        ftq_linear_op_init(&lop_rt);
        lop_rt.batch = 0u;
        lop_rt.x = ftq_buf_ptr(xe.data(), xe.size() * sizeof(float));
        lop_rt.y = ftq_buf_ptr(ye.data(), ye.size() * sizeof(float));
        lop_rt.epilogue = &ep_rt;
        CHECK(ftq_cpu_linear_view(&tv_ok, &tv_gt_rt, &lop_rt, nullptr) == FTQ_ERROR_UNSUPPORTED,
              "cpu_linear_view rejects w_gate ROW_TILE even at batch=0");
        printf("[PASS] 12. Row-trellis (1x128, FTQ_FLAG_ROW_TILE) & ftq_get_rows_f32/f16 (incl. 16x16 ROT_BOTH_128) verified\n");
    }

    /* 13. ftq_blob_read_nocrc, ftq_moe_class_desc_from_header, and workspace reuse in dual-GLU epilogue */
    {
        const uint32_t R = 32u, C = 64u, B = 3u;
        std::vector<float> Wg((size_t)R * C), Wu((size_t)R * C), x((size_t)B * C);
        for (float &v : Wg) v = rng.grand();
        for (float &v : Wu) v = rng.grand();
        for (float &v : x) v = rng.grand();
        auto eg = ftq::encode_f32(Wg.data(), R, C, FTQ_BPW_2_000, 0u, FTQ_QUALITY_FAST, &pool);
        auto eu = ftq::encode_f32(Wu.data(), R, C, FTQ_BPW_2_000, 0u, FTQ_QUALITY_FAST, &pool);
        auto tv_g = eg.view(), tv_u = eu.view();
        uint64_t bsz_g = 0, bsz_u = 0;
        CHECK(ftq_blob_size(&tv_g, &bsz_g) == FTQ_OK && ftq_blob_size(&tv_u, &bsz_u) == FTQ_OK, "blob_size");
        std::vector<uint8_t> bg(bsz_g + 8u), bu(bsz_u + 8u);
        uint8_t *ag = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(bg.data()) + 7u) & ~uintptr_t(7u));
        uint8_t *au = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(bu.data()) + 7u) & ~uintptr_t(7u));
        CHECK(ftq_blob_write(&tv_g, ag, bsz_g, &bsz_g) == FTQ_OK &&
              ftq_blob_write(&tv_u, au, bsz_u, &bsz_u) == FTQ_OK, "blob_write");

        ftq_tensor ref_g{}, ref_u{}, nc_g{}, nc_u{};
        CHECK(ftq_blob_read(ag, bsz_g, &ref_g) == FTQ_OK &&
              ftq_blob_read(au, bsz_u, &ref_u) == FTQ_OK, "blob_read");
        CHECK(ftq_blob_read_nocrc(ag, bsz_g, &nc_g) == FTQ_OK &&
              ftq_blob_read_nocrc(au, bsz_u, &nc_u) == FTQ_OK, "blob_read_nocrc");
        CHECK(nc_g.payload == ref_g.payload && nc_g.scales == ref_g.scales && nc_g.lut == ref_g.lut,
              "blob_read_nocrc matches blob_read spans");
        ftq_tensor bad = nc_g;
        CHECK(ftq_blob_read_nocrc(ag + 1, bsz_g, &bad) == FTQ_ERROR_BAD_ALIGNMENT && bad.payload == nullptr,
              "nocrc alignment guard");
        bad = nc_g;
        CHECK(ftq_blob_read_nocrc(ag, bsz_g - 1u, &bad) == FTQ_ERROR_CORRUPT && bad.payload == nullptr,
              "nocrc length guard");

        ftq_reader rd_g{};
        ftq_reader_init_mem(&rd_g, ag, bsz_g);
        uint8_t hdr_g[64]{};
        ftq_span_info sinfo{};
        ftq_span_info_init(&sinfo);
        uint64_t off_g[2] = {0u, 0u};
        CHECK(ftq_inspect_span(&rd_g, 0u, 1u, R, C, 0u, FTQ_INSPECT_DEFAULT,
                               &sinfo, off_g, sizeof(off_g), hdr_g, sizeof(hdr_g)) == FTQ_OK &&
              off_g[0] == 0u && off_g[1] == bsz_g, "inspect_span class desc");
        CHECK(sinfo.common_class.rows == R && sinfo.common_class.cols == C &&
              sinfo.common_class.rate_q3 == FTQ_BPW_2_000 && sinfo.common_class.flags == 0u,
              "class_desc fields match");

        ftq_epilogue ep{};
        ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        std::vector<float> y_ref((size_t)B * R, 0.0f), y_ws((size_t)B * R, 0.0f);
        std::vector<float> ws((size_t)B * R * 2u + 64u, 0.0f);
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = B;
        lop.x = ftq_buf_ptr(x.data(), x.size() * sizeof(float));
        lop.x_row_stride_bytes = (uint64_t)C * sizeof(float);
        lop.y_row_stride_bytes = (uint64_t)R * sizeof(float);
        lop.epilogue = &ep;
        lop.y = ftq_buf_ptr(y_ref.data(), y_ref.size() * sizeof(float));
        CHECK(ftq_cpu_linear_view(&ref_u, &ref_g, &lop, nullptr) == FTQ_OK,
              "epilogue gemm ref");
        lop.y = ftq_buf_ptr(y_ws.data(), y_ws.size() * sizeof(float));
        ftq_cmd ws_cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_ptr(ws.data(), ws.size() * sizeof(float)));
        CHECK(ftq_cpu_linear_view(&nc_u, &nc_g, &lop, &ws_cmd) == FTQ_OK,
              "epilogue gemm nocrc + workspace");
        CHECK(std::memcmp(y_ref.data(), y_ws.data(), y_ref.size() * sizeof(float)) == 0,
              "nocrc + workspace dual-GLU output matches bit-for-bit");
        printf("[PASS] 13. ftq_blob_read_nocrc, ftq_moe_class_desc_from_header & workspace dual-GLU verified\n");
    }

    /* 14. Explicit execution_mode contract (FTQ_EXEC_AUTO / DECODE / PREFILL) & 0-ULP batch invariance */
    {
        CHECK(FTQ_EXEC_AUTO == 0u && FTQ_EXEC_DECODE == (1u << 4) && FTQ_EXEC_PREFILL == (2u << 4),
              "FTQ_EXEC_* bit positions");
        CHECK(FTQ_EXEC_MODE(FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8) == FTQ_EXEC_DECODE,
              "FTQ_EXEC_MODE extracts bits 4..5");

        ftq_ctx *ctx = nullptr;
        CHECK(ftq_ctx_create_cpu(nullptr, &ctx) == FTQ_OK && ctx != nullptr, "14 cpu ctx");
        ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());

        const uint32_t R = 32u, C = 64u;
        std::vector<float> W((size_t)R * C), Wg((size_t)R * C);
        for (size_t i = 0; i < W.size(); ++i) {
            W[i] = 0.35f * std::sin((float)(i * 5 + 3));
            Wg[i] = 0.30f * std::cos((float)(i * 7 + 1));
        }
        auto eu = ftq::encode_f32(W.data(), R, C, FTQ_BPW_3_000, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool);
        auto eg = ftq::encode_f32(Wg.data(), R, C, FTQ_BPW_3_000, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool);
        ftq_tensor tv_u = eu.view(), tv_g = eg.view();

        ftq_weight_bind_desc bdu{}, bdg{};
        ftq_weight_bind_desc_init(&bdu);
        bdu.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bdu.host_tensor = &tv_u;
        ftq_weight_bind_desc_init(&bdg);
        bdg.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bdg.host_tensor = &tv_g;
        ftq_weight *wu = nullptr, *wg = nullptr;
        CHECK(ftq_weight_bind(ctx, &bdu, &wu) == FTQ_OK && ftq_weight_bind(ctx, &bdg, &wg) == FTQ_OK, "14 bind trellis");

        /* Also bind an MXFP4 pass-through weight to verify pt_resolve_prec parity */
        ftq_format mx_fmt{};
        ftq_format_init_mxfp4(&mx_fmt, R, C);
        std::vector<uint8_t> mx_pl((size_t)R * (C / 2u), 0x23u);
        std::vector<uint8_t> mx_sc((size_t)R * (C / 32u), 127u);
        ftq_section_spans mx_sp{};
        mx_sp.payload = mx_pl.data(); mx_sp.payload_bytes = mx_pl.size();
        mx_sp.scales = mx_sc.data(); mx_sp.scales_bytes = mx_sc.size();
        ftq_tensor tv_mx{};
        CHECK(ftq_tensor_from_sections(&mx_fmt, &mx_sp, &tv_mx) == FTQ_OK, "14 mx tensor");
        ftq_weight_bind_desc bdm{};
        ftq_weight_bind_desc_init(&bdm);
        bdm.flags = FTQ_BIND_FROM_HOST_TENSOR;
        bdm.host_tensor = &tv_mx;
        ftq_weight *wmx = nullptr;
        CHECK(ftq_weight_bind(ctx, &bdm, &wmx) == FTQ_OK, "14 bind mx");

        std::vector<float> x16(16u * C), y16(16u * R);
        for (size_t i = 0; i < x16.size(); ++i) x16[i] = 0.25f * std::sin((float)(i * 11 + 2));

        for (ftq_weight *wt : {wu, wmx}) {
            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = 4u;
            lop.x_dtype = FTQ_DTYPE_F32;
            lop.y_dtype = FTQ_DTYPE_F32;
            lop.x = ftq_buf_ptr(x16.data(), 4u * C * sizeof(float));
            lop.y = ftq_buf_ptr(y16.data(), 4u * R * sizeof(float));
            ftq_op_check_arg ca{};
            ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
            ca.weight = wt;
            ca.op_desc = &lop;
            ftq_op_requirements rq{};
            ftq_op_requirements_init(&rq);

            /* Reserved (3 << 4) -> FTQ_ERROR_UNSUPPORTED */
            lop.prec_flags = FTQ_EXEC_MODE_MASK;
            CHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                  rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "14 op_check rejects reserved exec mode 3");
            CHECK(ftq_linear(ctx, &cmd, wt, &lop) == FTQ_ERROR_UNSUPPORTED,
                  "14 ftq_linear rejects reserved exec mode 3");

            /* Contradictory FTQ_EXEC_DECODE | STRICT_I8 | ALLOW_W8A8 on F32 -> FTQ_ERROR_INVALID_ARG */
            lop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
            CHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                  rq.reject_reason == FTQ_ERROR_INVALID_ARG, "14 op_check rejects EXEC_DECODE|STRICT_I8 on F32");
            CHECK(ftq_linear(ctx, &cmd, wt, &lop) == FTQ_ERROR_INVALID_ARG,
                  "14 ftq_linear rejects EXEC_DECODE|STRICT_I8 on F32");

            /* 0-ULP batch invariance M=1 vs M in {2, 5, 8, 16} under EXEC_DECODE and EXEC_PREFILL */
            for (uint32_t pf : {FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8,
                                FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8}) {
                lop.prec_flags = pf;
                CHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u, "14 op_check supports exec mode");
                std::vector<float> y_single(16u * R, 0.0f);
                for (uint32_t m = 0; m < 16u; ++m) {
                    ftq_linear_op l1 = lop;
                    l1.batch = 1u;
                    l1.x = ftq_buf_ptr(x16.data() + (size_t)m * C, C * sizeof(float));
                    l1.y = ftq_buf_ptr(y_single.data() + (size_t)m * R, R * sizeof(float));
                    CHECK(ftq_linear(ctx, &cmd, wt, &l1) == FTQ_OK, "14 M=1 linear");
                }
                for (uint32_t M : {2u, 5u, 8u, 16u}) {
                    std::fill(y16.begin(), y16.end(), -99.0f);
                    lop.batch = M;
                    lop.x = ftq_buf_ptr(x16.data(), (size_t)M * C * sizeof(float));
                    lop.y = ftq_buf_ptr(y16.data(), (size_t)M * R * sizeof(float));
                    CHECK(ftq_linear(ctx, &cmd, wt, &lop) == FTQ_OK, "14 batched linear");
                    CHECK(std::memcmp(y16.data(), y_single.data(), (size_t)M * R * sizeof(float)) == 0,
                          "14 CPU 0-ULP batch invariance");
                }
            }
        }

        /* MoE routed & grouped contract validation on CPU */
        uint64_t bsz = 0u;
        CHECK(ftq_blob_size(&tv_u, &bsz) == FTQ_OK, "14 moe blob_size");
        const size_t stride = (size_t)((bsz + 7ull) & ~7ull);
        std::vector<uint8_t> mblobs(2u * stride + 8u, 0u);
        uint8_t *mb = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(mblobs.data()) + 7u) & ~uintptr_t(7u));
        uint64_t w0 = 0u, w1 = 0u;
        CHECK(ftq_blob_write(&tv_u, mb, bsz, &w0) == FTQ_OK &&
              ftq_blob_write(&tv_g, mb + stride, bsz, &w1) == FTQ_OK, "14 moe blob_write");
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = ftq_buf_ptr(mb, 2u * stride);
        pd.stride_bytes = stride;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 2u;
        td.n_parts = 1u;
        td.parts = &pd;
        ftq_moe_table *mtbl = nullptr;
        CHECK(ftq_moe_table_create(ctx, &td, &mtbl) == FTQ_OK, "14 moe table");

        int32_t ids[10] = {0, 1, 1, 0, 0, 0, 1, 1, 0, 1};
        std::vector<float> ym(10u * R, 0.0f);
        ftq_moe_routed_op rop{};
        ftq_moe_routed_op_init(&rop);
        rop.n_tokens = 5u;
        rop.top_k = 2u;
        rop.n_x_slots = 1u;
        rop.ids = ftq_buf_ptr(ids, sizeof(ids));
        rop.x = ftq_buf_ptr(x16.data(), 5u * C * sizeof(float));
        rop.y = ftq_buf_ptr(ym.data(), ym.size() * sizeof(float));
        ftq_op_check_arg rca{};
        ftq_op_check_arg_init(&rca, FTQ_OP_MOE_ROUTED);
        rca.moe_proj = ftq_proj(mtbl, 0u);
        rca.op_desc = &rop;
        ftq_op_requirements rrq{};
        ftq_op_requirements_init(&rrq);
        rop.prec_flags = FTQ_EXEC_MODE_MASK;
        CHECK(ftq_op_check(ctx, &rca, &rrq) == FTQ_OK && rrq.supported == 0u &&
              rrq.reject_reason == FTQ_ERROR_UNSUPPORTED, "14 moe_routed op_check rejects mode 3");
        CHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(mtbl, 0u), &rop) == FTQ_ERROR_UNSUPPORTED,
              "14 moe_routed rejects mode 3");
        rop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
        CHECK(ftq_op_check(ctx, &rca, &rrq) == FTQ_OK && rrq.supported == 0u &&
              rrq.reject_reason == FTQ_ERROR_INVALID_ARG, "14 moe_routed op_check rejects DECODE|STRICT_I8");
        CHECK(ftq_moe_routed(ctx, &cmd, ftq_proj(mtbl, 0u), &rop) == FTQ_ERROR_INVALID_ARG,
              "14 moe_routed rejects DECODE|STRICT_I8");
        rop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
        CHECK(ftq_op_check(ctx, &rca, &rrq) == FTQ_OK && rrq.supported == 1u &&
              ftq_moe_routed(ctx, &cmd, ftq_proj(mtbl, 0u), &rop) == FTQ_OK, "14 moe_routed DECODE ok");

        uint64_t gptrs[2] = {(uint64_t)(uintptr_t)mb, (uint64_t)(uintptr_t)(mb + stride)};
        uint32_t gstarts[3] = {0u, 2u, 4u};
        uint32_t etok[4] = {0u, 1u, 2u, 3u}, edst[4] = {0u, 1u, 2u, 3u};
        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.route_mem_domain = FTQ_ROUTE_DOMAIN_HOST_CSR;
        gop.max_groups = 2u;
        gop.host_n_groups = 2u;
        gop.max_entries = 4u;
        gop.x_rows = 4u;
        gop.y_rows = 4u;
        gop.group_ptrs = ftq_buf_ptr(gptrs, sizeof(gptrs));
        gop.group_starts = ftq_buf_ptr(gstarts, sizeof(gstarts));
        gop.entry_tok = ftq_buf_ptr(etok, sizeof(etok));
        gop.entry_dst = ftq_buf_ptr(edst, sizeof(edst));
        gop.x = ftq_buf_ptr(x16.data(), 4u * C * sizeof(float));
        gop.y = ftq_buf_ptr(ym.data(), 4u * R * sizeof(float));
        ftq_op_check_arg gca{};
        ftq_op_check_arg_init(&gca, FTQ_OP_MOE_GROUPED);
        gca.op_desc = &gop;
        gop.prec_flags = FTQ_EXEC_MODE_MASK;
        CHECK(ftq_op_check(ctx, &gca, &rrq) == FTQ_OK && rrq.supported == 0u &&
              rrq.reject_reason == FTQ_ERROR_UNSUPPORTED, "14 moe_grouped op_check rejects mode 3");
        CHECK(ftq_moe_grouped(ctx, &cmd, &gop) == FTQ_ERROR_UNSUPPORTED, "14 moe_grouped rejects mode 3");
        gop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
        CHECK(ftq_op_check(ctx, &gca, &rrq) == FTQ_OK && rrq.supported == 0u &&
              rrq.reject_reason == FTQ_ERROR_INVALID_ARG, "14 moe_grouped op_check rejects DECODE|STRICT_I8");
        CHECK(ftq_moe_grouped(ctx, &cmd, &gop) == FTQ_ERROR_INVALID_ARG, "14 moe_grouped rejects DECODE|STRICT_I8");
        gop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
        CHECK(ftq_op_check(ctx, &gca, &rrq) == FTQ_OK && rrq.supported == 1u &&
              ftq_moe_grouped(ctx, &cmd, &gop) == FTQ_OK, "14 moe_grouped DECODE ok");

        ftq_moe_table_destroy(mtbl);
        ftq_weight_destroy(wmx);
        ftq_weight_destroy(wg);
        ftq_weight_destroy(wu);
        ftq_ctx_destroy(ctx);
        printf("[PASS] 14. FTQ_EXEC_* contract validation & CPU 0-ULP batch invariance verified\n");
    }

    /* 15. Raw C ftq_encode_f32 / ftq_workspace_size lut_id==0 auto-resolution & custom FP16 fine_delta * rms */
    {
        const uint32_t R = 32u, C = 128u;
        std::vector<float> W((size_t)R * C);
        for (float &v : W) v = rng.grand();

        struct AutoLutCase { uint16_t q3; uint32_t flags; uint16_t expected_id; };
        const AutoLutCase cases[] = {
            {16u, 0u,                    FTQ_LUT_ID_E2M1_P1_UNROT},
            {16u, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_ID_E2M1_P1_ROT_LO},
            {20u, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_ID_E2M1_P1_ROT},
        };
        for (const auto &ac : cases) {
            CHECK(ftq_default_lut_id(FTQ_LUT_E2M1_1024, ac.flags, ac.q3) == ac.expected_id,
                  "15 ftq_default_lut_id expected E2M1 ID");

            ftq_format fmt_zero{}, fmt_exp{};
            ftq_format_init(&fmt_zero, R, C, ac.q3);
            fmt_zero.flags = ac.flags;
            fmt_zero.lut_kind = FTQ_LUT_E2M1_1024;
            fmt_zero.lut_id = 0u;
            fmt_zero.lut_version = 0u;

            fmt_exp = fmt_zero;
            fmt_exp.lut_id = ac.expected_id;
            fmt_exp.lut_version = FTQ_LUT_VER_V1;

            ftq_encode_opts eopts{};
            ftq_encode_opts_init(&eopts);
            eopts.quality = FTQ_QUALITY_FAST;
            eopts.refine_iters = 2u;

            size_t ws_b0 = 0u, ws_a0 = 0u, ws_be = 0u, ws_ae = 0u;
            CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &fmt_zero, &eopts, 1u, &ws_b0, &ws_a0) == FTQ_OK,
                  "15 workspace_size auto-resolves lut_id==0");
            CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &fmt_exp, &eopts, 1u, &ws_be, &ws_ae) == FTQ_OK &&
                  ws_b0 == ws_be && ws_a0 == ws_ae, "15 workspace_size matches explicit lut_id");

            ftq_buffer_sizes sz{};
            CHECK(ftq_encode_sizes(&fmt_zero, nullptr, &sz) == FTQ_OK, "15 encode_sizes lut_id==0");
            std::vector<uint8_t> ws_buf(ws_b0 + 64u);
            void *ws_ptr = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws_buf.data()) + 63u) & ~uintptr_t(63u));
            ftq_exec exec{};
            exec.ws = ws_ptr;
            exec.ws_bytes = ws_b0;
            exec.n_workers = 1u;

            std::vector<uint8_t> pay0(sz.payload_bytes), sc0(sz.scales_bytes);
            std::vector<uint8_t> si0(sz.signs_in_bytes ? sz.signs_in_bytes : 1u);
            std::vector<uint8_t> so0(sz.signs_out_bytes ? sz.signs_out_bytes : 1u);
            ftq_encode_out out0{};
            out0.payload = pay0.data(); out0.payload_cap = pay0.size();
            out0.scales = sc0.data(); out0.scales_cap = sc0.size();
            out0.signs_in = sz.signs_in_bytes ? si0.data() : nullptr; out0.signs_in_cap = sz.signs_in_bytes;
            out0.signs_out = sz.signs_out_bytes ? so0.data() : nullptr; out0.signs_out_cap = sz.signs_out_bytes;

            std::vector<uint8_t> paye(sz.payload_bytes), sce(sz.scales_bytes);
            std::vector<uint8_t> sie(sz.signs_in_bytes ? sz.signs_in_bytes : 1u);
            std::vector<uint8_t> soe(sz.signs_out_bytes ? sz.signs_out_bytes : 1u);
            ftq_encode_out oute{};
            oute.payload = paye.data(); oute.payload_cap = paye.size();
            oute.scales = sce.data(); oute.scales_cap = sce.size();
            oute.signs_in = sz.signs_in_bytes ? sie.data() : nullptr; oute.signs_in_cap = sz.signs_in_bytes;
            oute.signs_out = sz.signs_out_bytes ? soe.data() : nullptr; oute.signs_out_cap = sz.signs_out_bytes;

            CHECK(ftq_encode_f32(&fmt_zero, &eopts, W.data(), (ptrdiff_t)(C * sizeof(float)), &out0, &exec) == FTQ_OK,
                  "15 ftq_encode_f32 succeeds with lut_id==0 (no CUSTOM_LUT)");
            CHECK(ftq_encode_f32(&fmt_exp, &eopts, W.data(), (ptrdiff_t)(C * sizeof(float)), &oute, &exec) == FTQ_OK,
                  "15 ftq_encode_f32 explicit lut_id");
            CHECK(pay0 == paye && sc0 == sce && out0.fitted_fine_delta == oute.fitted_fine_delta,
                  "15 ftq_encode_f32 lut_id==0 matches explicit ftq_default_lut_id bit-for-bit");
        }

        /* Custom scaled FP16_1024 LUT (0.25x scale -> st->rms ~ 0.25) must scale default fine_delta by st->rms */
        const uint16_t *base_fp16 = ftq_builtin_lut_fp16_1024();
        std::vector<uint16_t> scaled_fp16(FTQ_LUT_FIB1024 * 2u);
        auto h2f = [](uint16_t h) -> float {
            uint32_t e = (h >> 10) & 31u, m = h & 1023u;
            uint32_t b = (e == 0u) ? 0u : (((e + 112u) << 23) | (m << 13));
            float v = 0.0f; std::memcpy(&v, &b, sizeof(v)); return v;
        };
        auto f2h = [](float f) -> uint16_t {
            if (!(f > 0.0f)) return 0u;
            uint32_t b = 0u; std::memcpy(&b, &f, sizeof(b));
            int32_t e = int32_t((b >> 23) & 0xFFu) - 127 + 15;
            if (e <= 0) return 0u;
            if (e >= 31) return 0x7BFFu;
            return uint16_t((uint32_t(e) << 10) | ((b >> 13) & 0x3FFu));
        };
        for (size_t i = 0; i < scaled_fp16.size(); ++i) {
            scaled_fp16[i] = f2h(0.25f * h2f(base_fp16[i]));
        }

        ftq_format cfmt{};
        ftq_format_init(&cfmt, R, C, FTQ_BPW_3_000);
        cfmt.flags = FTQ_FLAG_CUSTOM_LUT | FTQ_FLAG_ROT_BOTH_128;
        cfmt.lut_kind = FTQ_LUT_FP16_1024;
        cfmt.lut_id = FTQ_LUT_ID_CUSTOM;
        cfmt.lut_version = FTQ_LUT_VER_CUSTOM;
        cfmt.fine_delta = 0.0f;

        ftq_buffer_sizes csz{};
        CHECK(ftq_encode_sizes(&cfmt, nullptr, &csz) == FTQ_OK, "15 custom FP16 encode_sizes");
        std::vector<uint8_t> cpay(csz.payload_bytes), csc(csz.scales_bytes);
        std::vector<uint8_t> csi(csz.signs_in_bytes), cso(csz.signs_out_bytes);
        ftq_encode_opts copts{};
        ftq_encode_opts_init(&copts);
        copts.quality = FTQ_QUALITY_FAST;
        copts.refine_iters = 1u;
        copts.fit_custom_lut = 0u;
        ftq_encode_out cout{};
        cout.payload = cpay.data(); cout.payload_cap = cpay.size();
        cout.scales = csc.data(); cout.scales_cap = csc.size();
        cout.lut_out = scaled_fp16.data(); cout.lut_cap = scaled_fp16.size() * sizeof(uint16_t);
        cout.signs_in = csi.data(); cout.signs_in_cap = csi.size();
        cout.signs_out = cso.data(); cout.signs_out_cap = cso.size();
        CHECK(ftq_encode_f32(&cfmt, &copts, W.data(), (ptrdiff_t)(C * sizeof(float)), &cout, nullptr) == FTQ_OK,
              "15 custom FP16 0.25x encode_f32");
        CHECK(cout.fitted_fine_delta > 0.10f && cout.fitted_fine_delta < 0.45f,
              "15 custom FP16 default fine_delta scaled by st->rms (~0.24 vs unscaled 0.95)");
        printf("[PASS] 15. Raw C lut_id==0 auto-resolution & custom FP16 fine_delta * rms verified\n");
    }

    /* 16. E2M1 NEON vqtbl1q_s8 decode/GEMV/dequant_i8, M=2/4 GEMM 0-ULP invariance & multi-start row weighting */
    {
        ftq_ctx *ctx = nullptr;
        CHECK(ftq_ctx_create_cpu(nullptr, &ctx) == FTQ_OK && ctx != nullptr, "16 cpu ctx");
        ftq_cmd cmd = ftq_cmd_cpu(ftq_pool_parallel_for, pool.raw(), 4u, ftq_buf_null());

        struct E2M1ShapeCase {
            uint32_t R;
            uint32_t C;
            uint16_t q3;
            uint32_t flags;
            uint8_t  fit_custom;
        };
        const E2M1ShapeCase scases[] = {
            {64u, 128u, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128, 0u}, /* nc=32, fb=0 */
            {64u, 128u, 18u,           FTQ_FLAG_ROT_BOTH_128, 0u}, /* nc=36, fb=0 */
            {64u, 128u, FTQ_BPW_2_500, FTQ_FLAG_ROT_BOTH_128, 0u}, /* nc=40, fb=0 */
            {64u, 128u, FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128, 0u}, /* nc=32, fb=1 (dyadic h search) */
            {64u, 128u, FTQ_BPW_4_000, FTQ_FLAG_ROT_BOTH_128, 0u}, /* nc=32, fb=2 */
            {33u,  51u, FTQ_BPW_2_000, 0u,                    0u}, /* odd tail shape, unrotated */
            {33u,  51u, FTQ_BPW_3_000, 0u,                    0u}, /* odd tail shape, fb=1 */
            {64u, 128u, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_CUSTOM_LUT, 1u},
            {64u, 128u, FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_CUSTOM_LUT, 1u},
        };

        for (const auto &sc : scases) {
            std::vector<float> W((size_t)sc.R * sc.C);
            for (size_t i = 0; i < W.size(); ++i) {
                float rscale = 0.25f + 0.15f * float((i / sc.C) % 16u);
                W[i] = rscale * rng.grand();
            }

            ftq_format fmt{};
            ftq_format_init(&fmt, sc.R, sc.C, sc.q3);
            fmt.flags = sc.flags;
            fmt.lut_kind = FTQ_LUT_E2M1_1024;
            if (sc.fit_custom) {
                fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            } else {
                ftq_format_resolve_lut(&fmt);
            }

            ftq_encode_opts eopts{};
            ftq_encode_opts_init(&eopts);
            eopts.quality = FTQ_QUALITY_BALANCED;
            eopts.refine_iters = 4u;
            eopts.fit_custom_lut = sc.fit_custom;

            const bool has_clut = (sc.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
            ftq_buffer_sizes bsz{};
            CHECK(ftq_encode_sizes(&fmt, nullptr, &bsz) == FTQ_OK, "16 encode_sizes");
            std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
            std::vector<uint64_t> scales64((bsz.scales_bytes + 7u) / 8u, 0ull);
            std::vector<uint64_t> lut64(has_clut ? ((bsz.lut_bytes + 7u) / 8u) : 1u, 0ull);
            std::vector<uint64_t> si64(bsz.signs_in_bytes ? ((bsz.signs_in_bytes + 7u) / 8u) : 1u, 0ull);
            std::vector<uint64_t> so64(bsz.signs_out_bytes ? ((bsz.signs_out_bytes + 7u) / 8u) : 1u, 0ull);
            uint8_t *pay_p = reinterpret_cast<uint8_t *>(pay64.data());
            uint8_t *scales_p = reinterpret_cast<uint8_t *>(scales64.data());
            uint8_t *lut_p = reinterpret_cast<uint8_t *>(lut64.data());
            uint8_t *si_p = reinterpret_cast<uint8_t *>(si64.data());
            uint8_t *so_p = reinterpret_cast<uint8_t *>(so64.data());
            ftq_encode_out eout{};
            eout.payload = pay_p; eout.payload_cap = bsz.payload_bytes;
            eout.scales = scales_p; eout.scales_cap = bsz.scales_bytes;
            eout.lut_out = has_clut ? lut_p : nullptr; eout.lut_cap = has_clut ? bsz.lut_bytes : 0u;
            eout.signs_in = bsz.signs_in_bytes ? si_p : nullptr; eout.signs_in_cap = bsz.signs_in_bytes;
            eout.signs_out = bsz.signs_out_bytes ? so_p : nullptr; eout.signs_out_cap = bsz.signs_out_bytes;

            ftq_exec exec{};
            exec.pfor = ftq_pool_parallel_for;
            exec.pfor_ctx = pool.raw();
            exec.n_workers = 4u;
            CHECK(ftq_encode_f32(&fmt, &eopts, W.data(), (ptrdiff_t)(sc.C * sizeof(float)), &eout, &exec) == FTQ_OK,
                  "16 E2M1 encode_f32");
            fmt.fine_delta = eout.fitted_fine_delta;

            ftq_section_spans sp{};
            sp.payload = pay_p; sp.payload_bytes = bsz.payload_bytes;
            sp.scales = scales_p; sp.scales_bytes = bsz.scales_bytes;
            sp.lut = has_clut ? lut_p : nullptr; sp.lut_bytes = has_clut ? bsz.lut_bytes : 0u;
            sp.signs_in = bsz.signs_in_bytes ? si_p : nullptr; sp.signs_in_bytes = bsz.signs_in_bytes;
            sp.signs_out = bsz.signs_out_bytes ? so_p : nullptr; sp.signs_out_bytes = bsz.signs_out_bytes;
            ftq_tensor tv{};
            CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_OK, "16 tensor_from_sections");

            /* Exact dyadic INT8 grid alignment (including 3.0 bpw auto fine_delta & custom E2M1) */
            std::vector<float> Wrot((size_t)sc.R * sc.C, 0.0f), Wdec((size_t)sc.R * sc.C, 0.0f);
            CHECK(ftq_test::cpu_decode_f32(&tv, 0u, 0u, Wrot.data(), (ptrdiff_t)(sc.C * sizeof(float)),
                                           FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "16 decode rot");
            CHECK(ftq_test::cpu_decode_f32(&tv, 0u, 0u, Wdec.data(), (ptrdiff_t)(sc.C * sizeof(float)),
                                           FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "16 decode full");
            std::vector<int8_t> q8((size_t)sc.R * sc.C, 0);
            std::vector<float> sc8(sc.R, 0.0f);
            CHECK(ftq_test::cpu_dequant_i8(&tv, 0u, 0u, q8.data(), (ptrdiff_t)sc.C, sc8.data(),
                                           FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "16 dequant_i8");
            double max_i8_err = 0.0;
            for (uint32_t r = 0; r < sc.R; ++r) {
                for (uint32_t c = 0; c < sc.C; ++c) {
                    double diff = std::fabs((double)Wrot[(size_t)r * sc.C + c] - (double)q8[(size_t)r * sc.C + c] * sc8[r]);
                    max_i8_err = std::max(max_i8_err, diff);
                }
            }
            CHECK(max_i8_err < 1e-6, "16 E2M1 dequant_i8 matches decode_f32(KEEP_ROTATED)");

            /* Bind weight & verify GEMV against decoded Wdec + 0-ULP M=1 vs M={2,3,4,5,7,16} batch invariance */
            ftq_weight_bind_desc bd{};
            ftq_weight_bind_desc_init(&bd);
            bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
            bd.host_tensor = &tv;
            ftq_weight *wt = nullptr;
            CHECK(ftq_weight_bind(ctx, &bd, &wt) == FTQ_OK && wt != nullptr, "16 bind E2M1 weight");

            std::vector<float> x16(16u * sc.C), y_m1(16u * sc.R, 0.0f), y_mb(16u * sc.R, 0.0f);
            for (float &v : x16) v = rng.grand();

            for (uint32_t m = 0; m < 16u; ++m) {
                ftq_linear_op l1{};
                ftq_linear_op_init(&l1);
                l1.batch = 1u;
                l1.x = ftq_buf_ptr(x16.data() + (size_t)m * sc.C, sc.C * sizeof(float));
                l1.y = ftq_buf_ptr(y_m1.data() + (size_t)m * sc.R, sc.R * sizeof(float));
                CHECK(ftq_linear(ctx, &cmd, wt, &l1) == FTQ_OK, "16 E2M1 M=1 linear");
            }

            /* Check m=0 matches decoded matvec */
            double g_err = 0.0, g_norm = 0.0;
            for (uint32_t r = 0; r < sc.R; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < sc.C; ++c) acc += (double)Wdec[(size_t)r * sc.C + c] * x16[c];
                double d = (double)y_m1[r] - acc;
                g_err += d * d;
                g_norm += acc * acc;
            }
            CHECK(std::sqrt(g_err / (g_norm + 1e-30)) < 1e-4, "16 E2M1 GEMV matches decoded matvec");

            for (uint32_t M : {2u, 3u, 4u, 5u, 7u, 16u}) {
                std::fill(y_mb.begin(), y_mb.end(), -77.0f);
                ftq_linear_op lb{};
                ftq_linear_op_init(&lb);
                lb.batch = M;
                lb.x = ftq_buf_ptr(x16.data(), (size_t)M * sc.C * sizeof(float));
                lb.y = ftq_buf_ptr(y_mb.data(), (size_t)M * sc.R * sizeof(float));
                CHECK(ftq_linear(ctx, &cmd, wt, &lb) == FTQ_OK, "16 E2M1 batched linear");
                CHECK(std::memcmp(y_mb.data(), y_m1.data(), (size_t)M * sc.R * sizeof(float)) == 0,
                      "16 E2M1 0-ULP batch invariance (M=2/4 register reuse)");
            }
            ftq_weight_destroy(wt);
        }

        /* Unrotated heterogeneous row-scale + heavy-tail test: multi-start + physical (a_r/a_max)^2 weighting */
        {
            const uint32_t R = 32u, C = 128u;
            std::vector<float> Whet((size_t)R * C);
            for (uint32_t r = 0; r < R; ++r) {
                float rmult = ((r & 3u) == 0u) ? 4.0f : 0.125f;
                for (uint32_t c = 0; c < C; ++c) {
                    float g = rng.grand();
                    if ((c & 15u) == 0u) g *= 2.8f;
                    Whet[(size_t)r * C + c] = rmult * g;
                }
            }
            auto run_e2m1_ref = [&](uint32_t ref_iters) -> double {
                ftq_format fmt{};
                ftq_format_init(&fmt, R, C, FTQ_BPW_2_000);
                fmt.flags = 0u;
                ftq_format_set_lut_kind(&fmt, FTQ_LUT_E2M1_1024);
                CHECK(fmt.lut_id == FTQ_LUT_ID_E2M1_P1_UNROT, "16 het format resolved to P1_UNROT");
                ftq_encode_opts eopts{};
                ftq_encode_opts_init(&eopts);
                eopts.quality = FTQ_QUALITY_BALANCED;
                eopts.refine_iters = ref_iters;
                ftq_buffer_sizes bsz{};
                CHECK(ftq_encode_sizes(&fmt, nullptr, &bsz) == FTQ_OK, "16 het encode_sizes");
                std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
                std::vector<uint64_t> sc64((bsz.scales_bytes + 7u) / 8u, 0ull);
                ftq_encode_out eout{};
                eout.payload = reinterpret_cast<uint8_t *>(pay64.data()); eout.payload_cap = bsz.payload_bytes;
                eout.scales = reinterpret_cast<uint8_t *>(sc64.data()); eout.scales_cap = bsz.scales_bytes;
                CHECK(ftq_encode_f32(&fmt, &eopts, Whet.data(), (ptrdiff_t)(C * sizeof(float)), &eout, nullptr) == FTQ_OK,
                      "16 het encode_f32");
                fmt.fine_delta = eout.fitted_fine_delta;
                ftq_section_spans sp{};
                sp.payload = eout.payload; sp.payload_bytes = bsz.payload_bytes;
                sp.scales = eout.scales; sp.scales_bytes = bsz.scales_bytes;
                ftq_tensor tv{};
                CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_OK, "16 het tensor_from_sections");
                std::vector<float> Wrec((size_t)R * C, 0.0f);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0u, 0u, Wrec.data(), (ptrdiff_t)(C * sizeof(float)), 0u, nullptr) == FTQ_OK,
                      "16 het decode_f32");
                return ftq_test::calc_snr_db(Whet, Wrec);
            };
            double snr1 = run_e2m1_ref(1u);
            double snr6 = run_e2m1_ref(6u);
            CHECK(snr6 >= snr1 + 0.15, "16 multi-start + physical row-weighted Viterbi improves heterogeneous SNR");
        }

        /* TDD Regression (#97 #1): ARMv9 NEON E2M1 F32 GEMV/GEMM (M=1,2,4, fb=0 & fb=1) must not overflow
         * unscaled +-96 dyadic values to +Inf when true output 1.5 * 2^122 is well inside FLT_MAX. */
        {
            std::vector<uint8_t> lut77(1024u, 0x77u); /* mag code 7 = 1.5 in both nibbles */
            const float x_big = std::ldexp(1.0f, 122);
            const float expected_abs = 1.5f * x_big;
            for (uint16_t rq : {(uint16_t)FTQ_BPW_2_000, (uint16_t)FTQ_BPW_3_000}) {
                ftq_format fmt{};
                ftq_format_init(&fmt, 16u, 16u, rq);
                fmt.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt.lut_kind = FTQ_LUT_E2M1_1024;
                fmt.scale_kind = FTQ_SCALE_FP32;
                fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt.fine_delta = (rq == FTQ_BPW_3_000) ? 0.25f : 0.0f;
                ftq_buffer_sizes bsz{};
                CHECK(ftq_encode_sizes(&fmt, nullptr, &bsz) == FTQ_OK, "16b overflow encode_sizes");
                std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
                std::vector<float> scales(16u, 1.0f);
                ftq_section_spans sp{};
                sp.payload = reinterpret_cast<const uint8_t *>(pay64.data());
                sp.payload_bytes = bsz.payload_bytes;
                sp.scales = scales.data();
                sp.scales_bytes = scales.size() * sizeof(float);
                sp.lut = lut77.data();
                sp.lut_bytes = lut77.size();
                ftq_tensor tv{};
                CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_OK, "16b overflow tensor_from_sections");
                for (uint32_t M : {1u, 2u, 4u}) {
                    std::vector<float> xb((size_t)M * 16u, 0.0f);
                    for (uint32_t m = 0; m < M; ++m) xb[(size_t)m * 16u + 0u] = x_big;
                    std::vector<float> yb((size_t)M * 16u, 0.0f);
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = M;
                    lop.x_dtype = FTQ_DTYPE_F32;
                    lop.y_dtype = FTQ_DTYPE_F32;
                    lop.x = ftq_buf_ptr((void *)xb.data(), xb.size() * sizeof(float));
                    lop.y = ftq_buf_ptr(yb.data(), yb.size() * sizeof(float));
                    CHECK(ftq_cpu_linear_view(&tv, nullptr, &lop, nullptr) == FTQ_OK, "16b overflow cpu_linear_view");
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t r = 0; r < 16u; ++r) {
                            const float got = yb[(size_t)m * 16u + r];
                            CHECK(std::isfinite(got), "16b NEON E2M1 F32 linear must be finite (no +-96 unscaled overflow)");
                            if (rq == FTQ_BPW_2_000) {
                                CHECK(std::fabs(got) == expected_abs, "16b NEON E2M1 F32 exact 1.5 * 2^122 magnitude");
                            }
                        }
                    }
                }
            }
        }

        /* TDD Regression (#97 #4): Production ftq_encode_f32 (FTQ_QUALITY_EXACT, 32 refine iters) must escape
         * the S150 state-0 bimodal (0.125, 1.0) local-minimum scale trap and achieve 0.0 SSE. */
        {
            const auto *s150_raw = static_cast<const uint8_t *>(
                ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_VER_V1));
            CHECK(s150_raw != nullptr && s150_raw[0] == 0x61u, "16c S150 slot 0 == 0x61 (0.125, 1.0)");
            std::vector<float> Wtrap(256u);
            for (uint32_t j = 0; j < 128u; ++j) {
                Wtrap[2u * j + 0u] = 0.125f;
                Wtrap[2u * j + 1u] = 1.0f;
            }
            for (int custom_mode = 0; custom_mode < 2; ++custom_mode) {
                ftq_format fmt{};
                ftq_format_init(&fmt, 16u, 16u, FTQ_BPW_2_000);
                fmt.lut_kind = FTQ_LUT_E2M1_1024;
                if (custom_mode == 0) {
                    fmt.flags = 0u;
                    fmt.lut_id = FTQ_LUT_ID_E2M1_S150;
                    fmt.lut_version = FTQ_LUT_VER_V1;
                } else {
                    fmt.flags = FTQ_FLAG_CUSTOM_LUT;
                    fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                    fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                }
                ftq_encode_opts eopts{};
                ftq_encode_opts_init(&eopts);
                eopts.quality = FTQ_QUALITY_EXACT;
                eopts.refine_iters = 32u;
                ftq_buffer_sizes bsz{};
                CHECK(ftq_encode_sizes(&fmt, nullptr, &bsz) == FTQ_OK, "16c S150 encode_sizes");
                std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
                std::vector<uint64_t> sc64((bsz.scales_bytes + 7u) / 8u, 0ull);
                std::vector<uint8_t> clut(s150_raw, s150_raw + 1024u);
                ftq_encode_out eout{};
                eout.payload = reinterpret_cast<uint8_t *>(pay64.data()); eout.payload_cap = bsz.payload_bytes;
                eout.scales = reinterpret_cast<uint8_t *>(sc64.data()); eout.scales_cap = bsz.scales_bytes;
                if (custom_mode == 1) {
                    eout.lut_out = clut.data();
                    eout.lut_cap = clut.size();
                }
                CHECK(ftq_encode_f32(&fmt, &eopts, Wtrap.data(), (ptrdiff_t)(16u * sizeof(float)), &eout, nullptr) == FTQ_OK,
                      "16c S150 encode_f32");
                ftq_section_spans sp{};
                sp.payload = eout.payload; sp.payload_bytes = bsz.payload_bytes;
                sp.scales = eout.scales; sp.scales_bytes = bsz.scales_bytes;
                if (custom_mode == 1) { sp.lut = clut.data(); sp.lut_bytes = clut.size(); }
                ftq_tensor tv{};
                CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_OK, "16c S150 tensor_from_sections");
                std::vector<float> Wrec(256u, 0.0f);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0u, 0u, Wrec.data(), (ptrdiff_t)(16u * sizeof(float)), 0u, nullptr) == FTQ_OK,
                      "16c S150 decode_f32");
                double sse = 0.0;
                for (size_t i = 0; i < 256u; ++i) {
                    double d = (double)Wtrap[i] - (double)Wrec[i];
                    sse += d * d;
                }
                CHECK(sse < 1e-12, "16c S150 state-0 bimodal (0.125, 1.0) achieves exact 0.0 SSE");
            }
        }

        /* TDD Regression (#97 #3): Raw-C ftq_format_set_lut_kind -> encode -> blob_write -> blob_read -> decode */
        {
            struct AutoCase { uint32_t flags; uint16_t rq; uint16_t exp_lid; };
            const AutoCase acases[] = {
                {0u, FTQ_BPW_2_000, FTQ_LUT_ID_E2M1_P1_UNROT},
                {FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_2_000, FTQ_LUT_ID_E2M1_P1_ROT_LO},
                {FTQ_FLAG_ROT_BOTH_128, FTQ_BPW_2_500, FTQ_LUT_ID_E2M1_P1_ROT},
            };
            std::vector<float> Wraw(128u * 128u, 0.25f);
            for (size_t i = 0; i < Wraw.size(); ++i) Wraw[i] = std::sin(float(i) * 0.13f);
            for (const auto &ac : acases) {
                ftq_format fmt{};
                ftq_format_init(&fmt, 128u, 128u, ac.rq);
                fmt.flags = ac.flags;
                ftq_format_set_lut_kind(&fmt, FTQ_LUT_E2M1_1024);
                CHECK(fmt.lut_id == ac.exp_lid && fmt.lut_version == FTQ_LUT_VER_V1,
                      "16d ftq_format_set_lut_kind selects expected default E2M1 lut_id");
                ftq_encode_opts eopts{};
                ftq_encode_opts_init(&eopts);
                eopts.quality = FTQ_QUALITY_FAST;
                eopts.refine_iters = 1u;
                ftq_buffer_sizes bsz{};
                CHECK(ftq_encode_sizes(&fmt, nullptr, &bsz) == FTQ_OK, "16d encode_sizes");
                std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
                std::vector<uint64_t> sc64((bsz.scales_bytes + 7u) / 8u, 0ull);
                std::vector<uint8_t> si(bsz.signs_in_bytes, 0u), so(bsz.signs_out_bytes, 0u);
                ftq_encode_out eout{};
                eout.payload = reinterpret_cast<uint8_t *>(pay64.data()); eout.payload_cap = bsz.payload_bytes;
                eout.scales = reinterpret_cast<uint8_t *>(sc64.data()); eout.scales_cap = bsz.scales_bytes;
                eout.signs_in = si.empty() ? nullptr : si.data(); eout.signs_in_cap = bsz.signs_in_bytes;
                eout.signs_out = so.empty() ? nullptr : so.data(); eout.signs_out_cap = bsz.signs_out_bytes;
                CHECK(ftq_encode_f32(&fmt, &eopts, Wraw.data(), (ptrdiff_t)(128u * sizeof(float)), &eout, nullptr) == FTQ_OK,
                      "16d encode_f32");
                fmt.fine_delta = eout.fitted_fine_delta;
                ftq_section_spans sp{};
                sp.payload = eout.payload; sp.payload_bytes = bsz.payload_bytes;
                sp.scales = eout.scales; sp.scales_bytes = bsz.scales_bytes;
                sp.signs_in = eout.signs_in; sp.signs_in_bytes = bsz.signs_in_bytes;
                sp.signs_out = eout.signs_out; sp.signs_out_bytes = bsz.signs_out_bytes;
                ftq_tensor tv{};
                CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_OK, "16d tensor_from_sections");
                uint64_t blob_bytes = 0u;
                CHECK(ftq_blob_size(&tv, &blob_bytes) == FTQ_OK, "16d blob_size");
                std::vector<uint64_t> blob64((blob_bytes + 7u) / 8u, 0ull);
                uint64_t written = 0u;
                CHECK(ftq_blob_write(&tv, reinterpret_cast<uint8_t *>(blob64.data()), blob_bytes, &written) == FTQ_OK &&
                      written == blob_bytes,
                      "16d blob_write");
                ftq_tensor tv_rd{};
                CHECK(ftq_blob_read(reinterpret_cast<const uint8_t *>(blob64.data()), blob_bytes, &tv_rd) == FTQ_OK,
                      "16d blob_read");
                CHECK(tv_rd.fmt.lut_id == ac.exp_lid && tv_rd.fmt.lut_kind == FTQ_LUT_E2M1_1024,
                      "16d blob header preserves resolved E2M1 lut_id");
                std::vector<float> W1(128u * 128u), W2(128u * 128u);
                CHECK(ftq_test::cpu_decode_f32(&tv, 0u, 0u, W1.data(), (ptrdiff_t)(128u * sizeof(float)), 0u, nullptr) == FTQ_OK &&
                      ftq_test::cpu_decode_f32(&tv_rd, 0u, 0u, W2.data(), (ptrdiff_t)(128u * sizeof(float)), 0u, nullptr) == FTQ_OK &&
                      std::memcmp(W1.data(), W2.data(), W1.size() * sizeof(float)) == 0,
                      "16d blob roundtrip decode bit-identical");
            }
        }

        /* TDD Regression (#114 #1 / #115 #1): ADAPTIVE_n closure must never overwrite a better EXACT incumbent
         * closed-ring payload (SSE(ADAPTIVE_n) <= SSE(EXACT) on 1x128 & padded 1x115 ROW_TILE E2M1). */
        {
            for (uint32_t cols_rt : {128u, 115u}) {
                for (uint32_t trial = 0u; trial < 12u; ++trial) {
                    ftq_test::Rng trng{0x2100ull + trial * 97ull + cols_rt};
                    std::vector<float> Wrt(cols_rt);
                    for (uint32_t c = 0u; c < cols_rt; ++c) Wrt[c] = trng.grand();
                    auto eval_rt_qual = [&](uint32_t qual) -> double {
                        ftq_format fmt{};
                        ftq_format_init(&fmt, 1u, cols_rt, FTQ_BPW_1_000);
                        fmt.flags = FTQ_FLAG_ROW_TILE;
                        ftq_format_set_lut_kind(&fmt, FTQ_LUT_E2M1_1024);
                        ftq_encode_opts eopts{};
                        ftq_encode_opts_init(&eopts);
                        eopts.quality = qual;
                        eopts.refine_iters = 32u;
                        ftq_buffer_sizes bsz{};
                        CHECK(ftq_encode_sizes(&fmt, nullptr, &bsz) == FTQ_OK, "16e encode_sizes");
                        std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
                        std::vector<uint64_t> sc64((bsz.scales_bytes + 7u) / 8u, 0ull);
                        ftq_encode_out eout{};
                        eout.payload = reinterpret_cast<uint8_t *>(pay64.data()); eout.payload_cap = bsz.payload_bytes;
                        eout.scales = reinterpret_cast<uint8_t *>(sc64.data()); eout.scales_cap = bsz.scales_bytes;
                        CHECK(ftq_encode_f32(&fmt, &eopts, Wrt.data(), (ptrdiff_t)(cols_rt * sizeof(float)), &eout, nullptr) == FTQ_OK,
                              "16e encode_f32");
                        fmt.fine_delta = eout.fitted_fine_delta;
                        ftq_section_spans sp{};
                        sp.payload = eout.payload; sp.payload_bytes = bsz.payload_bytes;
                        sp.scales = eout.scales; sp.scales_bytes = bsz.scales_bytes;
                        ftq_tensor tv{};
                        CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_OK, "16e tensor_from_sections");
                        std::vector<float> Wrec(cols_rt, 0.0f);
                        CHECK(ftq_test::cpu_decode_f32(&tv, 0u, 0u, Wrec.data(), (ptrdiff_t)(cols_rt * sizeof(float)), 0u, nullptr) == FTQ_OK,
                              "16e decode_f32");
                        double sse = 0.0;
                        for (uint32_t c = 0u; c < cols_rt; ++c) {
                            double d = (double)Wrt[c] - (double)Wrec[c];
                            sse += d * d;
                        }
                        return sse;
                    };
                    const double sse_ex = eval_rt_qual(FTQ_QUALITY_EXACT);
                    const double sse_ad = eval_rt_qual(ftq_quality_adaptive(2u));
                    CHECK(sse_ad <= sse_ex + 1e-10, "16e ADAPTIVE_2 SSE <= EXACT SSE on ROW_TILE E2M1");
                }
            }
        }

        /* TDD Regression (16f): E2M1 (P1_UNROT / P1_ROT) SSE must stay healthy vs INT8_1024 across
         * rate_q3=36..40 (and rq=44, specifically rq=37..39 where fb=2, nc=42/44/46), for static,
         * FTQ_FLAG_VAR_RATE, FTQ_FLAG_ROW_TILE, and FTQ_FLAG_ROT_BOTH_128. */
        {
            const uint32_t R = 64u, C = 256u;
            std::vector<float> Wg((size_t)R * C), Wh((size_t)R * C);
            ftq_test::Rng rng_g{0x36373839ull};
            ftq_test::Rng rng_h{0x41424344ull};
            for (float &v : Wg) v = rng_g.grand();
            for (uint32_t r = 0; r < R; ++r) {
                const float rmult = ((r & 3u) == 0u) ? 2.5f : 0.5f;
                for (uint32_t c = 0; c < C; ++c) {
                    float v = rng_h.laplace();
                    if ((c & 15u) == 0u) v *= 3.0f;
                    Wh[(size_t)r * C + c] = rmult * v;
                }
            }
            auto eval_sse = [&](const std::vector<float> &W, uint16_t rq, uint8_t lut_kind,
                                uint32_t flags, float *out_fd) -> double {
                ftq_format fmt{};
                ftq_format_init(&fmt, R, C, rq);
                fmt.flags = flags;
                fmt.scale_kind = FTQ_SCALE_FP16;
                ftq_format_set_lut_kind(&fmt, lut_kind);
                ftq_encode_opts eopts{};
                ftq_encode_opts_init(&eopts);
                eopts.quality = (flags == 0u) ? FTQ_QUALITY_EXACT : FTQ_QUALITY_BALANCED;
                eopts.refine_iters = 32u;
                ftq_buffer_sizes bsz{};
                if (ftq_encode_sizes(&fmt, nullptr, &bsz) != FTQ_OK) return -1.0;
                std::vector<uint64_t> pay64((bsz.payload_bytes + 7u) / 8u, 0ull);
                std::vector<uint64_t> sc64((bsz.scales_bytes + 7u) / 8u, 0ull);
                std::vector<uint8_t> si(bsz.signs_in_bytes, 0u), so(bsz.signs_out_bytes, 0u);
                std::vector<ftq_row_meta> rmeta(bsz.row_meta_entries);
                ftq_encode_out eout{};
                eout.payload = reinterpret_cast<uint8_t *>(pay64.data()); eout.payload_cap = bsz.payload_bytes;
                eout.scales = reinterpret_cast<uint8_t *>(sc64.data()); eout.scales_cap = bsz.scales_bytes;
                eout.signs_in = si.empty() ? nullptr : si.data(); eout.signs_in_cap = si.size();
                eout.signs_out = so.empty() ? nullptr : so.data(); eout.signs_out_cap = so.size();
                eout.row_meta = rmeta.empty() ? nullptr : rmeta.data(); eout.row_meta_cap = rmeta.size();
                ftq_exec exec16f{};
                exec16f.pfor = ftq_pool_parallel_for;
                exec16f.pfor_ctx = pool.raw();
                exec16f.n_workers = 4u;
                if (ftq_encode_f32(&fmt, &eopts, W.data(), (ptrdiff_t)(C * sizeof(float)), &eout, &exec16f) != FTQ_OK) {
                    return -1.0;
                }
                fmt.fine_delta = eout.fitted_fine_delta;
                if (out_fd) *out_fd = (flags & FTQ_FLAG_VAR_RATE) ? rmeta[0].fine_delta : eout.fitted_fine_delta;
                ftq_section_spans sp{};
                sp.payload = eout.payload; sp.payload_bytes = bsz.payload_bytes;
                sp.scales = eout.scales; sp.scales_bytes = bsz.scales_bytes;
                sp.signs_in = si.empty() ? nullptr : si.data(); sp.signs_in_bytes = si.size();
                sp.signs_out = so.empty() ? nullptr : so.data(); sp.signs_out_bytes = so.size();
                sp.row_meta = rmeta.empty() ? nullptr : rmeta.data(); sp.row_meta_bytes = rmeta.size() * sizeof(ftq_row_meta);
                ftq_tensor tv{};
                if (ftq_tensor_from_sections(&fmt, &sp, &tv) != FTQ_OK) return -1.0;
                std::vector<float> Wrec((size_t)R * C, 0.0f);
                if (ftq_test::cpu_decode_f32(&tv, 0u, 0u, Wrec.data(), (ptrdiff_t)(C * sizeof(float)), 0u, nullptr) != FTQ_OK) {
                    return -1.0;
                }
                double sse = 0.0;
                for (size_t i = 0; i < W.size(); ++i) {
                    double d = (double)W[i] - (double)Wrec[i];
                    sse += d * d;
                }
                return sse;
            };
            for (const char *label : {"gauss", "heavy"}) {
                const auto &W = (std::strcmp(label, "gauss") == 0) ? Wg : Wh;
                const double max_ratio = (std::strcmp(label, "gauss") == 0) ? 1.25 : 1.35;
                for (uint32_t fl : {uint32_t(0u), uint32_t(FTQ_FLAG_VAR_RATE), uint32_t(FTQ_FLAG_ROW_TILE)}) {
                    for (uint16_t rq : {36u, 37u, 38u, 39u, 40u}) {
                        float fd_i8 = 0.0f, fd_e2 = 0.0f;
                        const double sse_i8 = eval_sse(W, rq, FTQ_LUT_INT8_1024, fl, &fd_i8);
                        const double sse_e2 = eval_sse(W, rq, FTQ_LUT_E2M1_1024, fl, &fd_e2);
                        std::printf("  16f [%s flags=0x%x] rq=%u: INT8 sse=%.6f (fd=%.5f) vs E2M1 sse=%.6f (fd=%.5f) ratio=%.3fx\n",
                                    label, fl, (unsigned)rq, sse_i8, fd_i8, sse_e2, fd_e2, sse_e2 / (sse_i8 + 1e-30));
                        CHECK(sse_i8 > 0.0 && sse_e2 > 0.0, "16f encode/decode ok");
                        CHECK(sse_e2 <= max_ratio * sse_i8, "16f E2M1 SSE must stay within healthy bound of INT8_1024");
                    }
                }
            }
            for (uint16_t rq : {36u, 37u, 40u}) {
                float fd_i8 = 0.0f, fd_e2 = 0.0f;
                const uint32_t fl = FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_VAR_RATE;
                const double sse_i8 = eval_sse(Wg, rq, FTQ_LUT_INT8_1024, fl, &fd_i8);
                const double sse_e2 = eval_sse(Wg, rq, FTQ_LUT_E2M1_1024, fl, &fd_e2);
                std::printf("  16f [rot-var] rq=%u: INT8 sse=%.6f (fd=%.5f) vs E2M1 sse=%.6f (fd=%.5f) ratio=%.3fx\n",
                            (unsigned)rq, sse_i8, fd_i8, sse_e2, fd_e2, sse_e2 / (sse_i8 + 1e-30));
                CHECK(sse_i8 > 0.0 && sse_e2 > 0.0, "16f rot-var encode/decode ok");
                CHECK(sse_e2 <= 1.35 * sse_i8, "16f rot-var E2M1 SSE must stay within healthy bound of INT8_1024");
            }
            /* Verify non-aliasing half_step across all fine_bits 0..6 (nc==32 and nc!=32, static & VAR_RATE) */
            for (uint32_t fl : {uint32_t(0u), uint32_t(FTQ_FLAG_VAR_RATE), uint32_t(FTQ_FLAG_ROT_BOTH_128)}) {
                for (uint16_t rq : {16u, 20u, 24u, 29u, 32u, 37u, 40u, 48u, 56u, 64u}) {
                    ftq_rate_spec rs{};
                    CHECK(ftq_rate_info(rq, &rs) == FTQ_OK, "16f rate_info");
                    float fd = 0.0f;
                    const double sse = eval_sse(Wg, rq, FTQ_LUT_E2M1_1024, fl, &fd);
                    CHECK(sse > 0.0, "16f fb=0..6 E2M1 encode/decode ok");
                    if (rs.fine_bits == 0u) {
                        CHECK(fd == 0.0f, "16f fb=0 fine_delta == 0");
                    } else {
                        const int hs = (int)std::lrintf(fd * 32.0f);
                        CHECK(hs >= 1 && hs <= 63, "16f half_step in [1, 63]");
                        if (rs.fine_bits == 1u) {
                            CHECK((hs & 3) != 0, "16f fb=1 E2M1 half_step avoids mod-4 collisions");
                        } else {
                            CHECK((hs & 1) == 1, "16f fb>=2 E2M1 half_step is odd (non-aliasing)");
                        }
                    }
                }
            }
        }

        ftq_ctx_destroy(ctx);
        printf("[PASS] 16. E2M1 NEON vqtbl1q_s8 decode/GEMV, M=2/4 0-ULP batch invariance & multi-start scale search verified\n");
    }

    return 0;
}
