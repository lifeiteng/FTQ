// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include "ftq_backend_vtable.h"
#include "../../src/core/ftq_internal.hpp"
#include "../fixtures/golden_blobs.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond, msg) do {                                                 \
    if (!(cond)) {                                                            \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);      \
        return 1;                                                             \
    }                                                                         \
} while (0)

namespace {

static uint16_t test_f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 1u : 0u));
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) return (uint16_t)sign;
    return (uint16_t)(sign | ((uint32_t)e << 10) | ((mant + 0x1000u) >> 13));
}

static float test_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t bits = 0;
    if (exp == 31u) bits = sign | 0x7F800000u | (mant << 13);
    else if (exp != 0u) bits = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (mant != 0u) {
        uint32_t e = 113u;
        while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
        mant &= 0x3FFu;
        bits = sign | (e << 23) | (mant << 13);
    } else bits = sign;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static int verify_golden_fixture(ftq_ctx *ctx, const char *name,
                                 const uint8_t *blob, uint64_t blob_bytes,
                                 const uint32_t *expected_bits, uint64_t expected_count) {
    ftq_reader rd{};
    ftq_reader_init_mem(&rd, blob, blob_bytes);
    uint8_t hdr64[64]{};
    ftq_blob_layout lay{};
    CHECK(ftq_inspect_blob(&rd, 0u, FTQ_INSPECT_VERIFY_CRC, &lay, hdr64) == FTQ_OK, name);
    CHECK(lay.blob_bytes == blob_bytes, name);
    CHECK(std::memcmp(hdr64, blob, 64) == 0, name);
    CHECK((uint64_t)lay.fmt.rows * lay.fmt.cols == expected_count, name);

    /* 1. Verify CPU context decode is bit-exact against golden decoded bits */
    ftq_weight *w = nullptr;
    ftq_status st = ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob, blob_bytes), nullptr, 1u, FTQ_BIND_VERIFY_CRC, &w);
    CHECK(st == FTQ_OK && w != nullptr, name);

    if (!(lay.fmt.flags & (FTQ_FLAG_CUSTOM_LUT | FTQ_FLAG_PASSTHROUGH))) {
        ftq_weight *other = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob, blob_bytes), nullptr, 2u, FTQ_BIND_DEFAULT, &other) == FTQ_OK, name);
        const auto *a = static_cast<const ftq_internal::CpuWeightData *>(w->impl);
        const auto *b = static_cast<const ftq_internal::CpuWeightData *>(other->impl);
        const bool shared = sizeof(*a) < sizeof(ftq_internal::PairLutF32) && a->lut && a->lut == b->lut;
        ftq_weight_destroy(other);
        CHECK(shared, "CPU weights must share the expanded built-in LUT");
    }
    std::vector<float> dec(expected_count, 0.0f);
    ftq_decode_op dop{};
    ftq_decode_op_init(&dop);
    dop.dst_dtype = FTQ_DTYPE_F32;
    dop.domain = FTQ_DOMAIN_LOGICAL;
    dop.dst = ftq_buf_ptr(dec.data(), (uint64_t)dec.size() * sizeof(float));
    CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, name);

    for (uint64_t i = 0; i < expected_count; ++i) {
        uint32_t got = 0u;
        std::memcpy(&got, &dec[i], sizeof(uint32_t));
        if (got != expected_bits[i]) {
            std::fprintf(stderr, "[FAIL] %s bit mismatch at %llu: got 0x%08x expected 0x%08x\n",
                         name, (unsigned long long)i, got, expected_bits[i]);
            ftq_weight_destroy(w);
            return 1;
        }
    }

    /* 2. Verify re-serialization emits FTQ1 wire header constants (size=32, abi=1) */
    ftq_tensor tv{};
    CHECK(ftq_blob_read(blob, blob_bytes, &tv) == FTQ_OK, name);
    std::vector<float> decoded(expected_count);
    std::vector<uint8_t> unaligned(expected_count * sizeof(float) + 1);
    dop.dst = ftq_buf_ptr(unaligned.data() + 1, expected_count * sizeof(float));
    CHECK(ftq_cpu_decode_view(&tv, &dop, nullptr) == FTQ_ERROR_BAD_ALIGNMENT, "misaligned decode");
    dop.dst = ftq_buf_ptr(decoded.data(), expected_count * sizeof(float));
    auto oversized = dop;
    oversized.dst_row_stride_bytes = UINT64_MAX;
    CHECK(ftq_cpu_decode_view(&tv, &oversized, nullptr) == FTQ_ERROR_BAD_SHAPE, "decode stride overflow");
    auto i8 = dop;
    i8.dst_dtype = FTQ_DTYPE_I8;
    i8.domain = FTQ_DOMAIN_STORED;
    i8.dst_scales = ftq_buf_ptr(unaligned.data() + 1, tv.fmt.rows * sizeof(float));
    CHECK(ftq_cpu_decode_view(&tv, &i8, nullptr) == FTQ_ERROR_BAD_ALIGNMENT, "misaligned I8 scales");
    CHECK(ftq_cpu_decode_view(&tv, &dop, nullptr) == FTQ_OK, name);
    CHECK(std::memcmp(decoded.data(), dec.data(), expected_count * sizeof(float)) == 0, "decode view");
    int32_t ids[] = {static_cast<int32_t>(tv.fmt.rows - 1), 0};
    std::vector<float> gathered(2u * tv.fmt.cols);
    ftq_get_rows_op rows{};
    ftq_get_rows_op_init(&rows);
    rows.n_rows = 2;
    rows.dst_dtype = FTQ_DTYPE_F32;
    rows.row_ids = ftq_buf_ptr(ids, sizeof(ids));
    rows.dst = ftq_buf_ptr(gathered.data(), gathered.size() * sizeof(float));
    CHECK(ftq_cpu_get_rows_view(&tv, &rows, nullptr) == FTQ_OK, name);
    std::vector<float> bound(gathered.size());
    rows.dst = ftq_buf_ptr(bound.data(), bound.size() * sizeof(float));
    CHECK(ftq_get_rows(ctx, nullptr, w, &rows) == FTQ_OK, name);
    CHECK(std::memcmp(gathered.data(), bound.data(), bound.size() * sizeof(float)) == 0, name);
    // With both rotations the gather and full decode apply transforms in different orders.
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < tv.fmt.cols; ++j) {
            const float ref = dec[size_t(ids[i]) * tv.fmt.cols + j];
            CHECK(std::fabs(gathered[i * tv.fmt.cols + j] - ref) <= 1e-5f * (1.0f + std::fabs(ref)), name);
        }
    }
    rows.row_ids = ftq_buf_ptr(ids, sizeof(int32_t));
    CHECK(ftq_cpu_get_rows_view(&tv, &rows, nullptr) != FTQ_OK, "short row IDs");
    uint64_t out_sz = 0u;
    CHECK(ftq_blob_size(&tv, &out_sz) == FTQ_OK, name);
    CHECK(out_sz == blob_bytes, name);
    std::vector<uint8_t> rt(out_sz, 0u);
    uint64_t written = 0u;
    CHECK(ftq_blob_write(&tv, rt.data(), rt.size(), &written) == FTQ_OK, name);
    CHECK(written == blob_bytes, name);
    CHECK(std::memcmp(rt.data(), blob, (size_t)blob_bytes) == 0, name);

    uint32_t hdr_fmt_sz = 0u, hdr_fmt_abi = 0u;
    std::memcpy(&hdr_fmt_sz, rt.data() + 8, 4);
    std::memcpy(&hdr_fmt_abi, rt.data() + 12, 4);
    CHECK(hdr_fmt_sz == FTQ1_WIRE_FORMAT_SIZE, "wire format struct_size == 32");
    CHECK(hdr_fmt_abi == FTQ_ABI_VERSION, "wire format abi_version == 1");

    /* 3. Verify linear parity if matrix tile (not row tile) */
    if ((lay.fmt.flags & FTQ_FLAG_ROW_TILE) == 0u) {
        std::vector<float> x(lay.fmt.cols);
        for (uint32_t c = 0; c < lay.fmt.cols; ++c) x[c] = 0.05f * (float)((int)(c % 11u) - 5);
        std::vector<float> y(lay.fmt.rows, 0.0f);
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = 1u;
        lop.x = ftq_buf_ptr(x.data(), x.size() * sizeof(float));
        lop.y = ftq_buf_ptr(y.data(), y.size() * sizeof(float));
        CHECK(ftq_linear(ctx, nullptr, w, &lop) == FTQ_OK, name);
        for (uint32_t r = 0; r < lay.fmt.rows; ++r) {
            double ref = 0.0;
            for (uint32_t c = 0; c < lay.fmt.cols; ++c) ref += (double)dec[(size_t)r * lay.fmt.cols + c] * (double)x[c];
            if (std::fabs((double)y[r] - ref) > 1e-4) {
                std::fprintf(stderr, "[FAIL] %s linear parity r=%u got=%g ref=%g\n", name, r, y[r], ref);
                ftq_weight_destroy(w);
                return 1;
            }
        }
    }

    ftq_weight_destroy(w);
    return 0;
}

} // namespace

int ftq_test_cpu_wire(void) {
    CHECK(ftq_abi_version() == FTQ_ABI_VERSION && FTQ_ABI_VERSION == 1u, "runtime ABI == 1");

    ftq_cpu_cfg cfg{};
    ftq_cpu_cfg_init(&cfg);
    cfg.n_threads = 2u;
    ftq_ctx *ctx = nullptr;
    CHECK(ftq_ctx_create_cpu(&cfg, &ctx) == FTQ_OK && ctx != nullptr, "create cpu ctx");

    ftq_ctx_info cinfo{};
    ftq_ctx_info_init(&cinfo);
    CHECK(ftq_ctx_get_info(ctx, &cinfo) == FTQ_OK, "ctx_get_info");
    CHECK(cinfo.abi_version == FTQ_ABI_VERSION && cinfo.backend == FTQ_BACKEND_CPU, "ctx info fields");
    CHECK(ftq_ctx_warmup(ctx) == FTQ_OK, "ctx warmup");

    /* 1. All 11 golden wire fixtures */
    if (verify_golden_fixture(ctx, "r8_static", kGoldenBlob_r8_static, sizeof(kGoldenBlob_r8_static),
                              kGoldenDecBits_r8_static, 256)) return 1;
    if (verify_golden_fixture(ctx, "r24_static", kGoldenBlob_r24_static, sizeof(kGoldenBlob_r24_static),
                              kGoldenDecBits_r24_static, 256)) return 1;
    if (verify_golden_fixture(ctx, "r32_static", kGoldenBlob_r32_static, sizeof(kGoldenBlob_r32_static),
                              kGoldenDecBits_r32_static, 256)) return 1;
    if (verify_golden_fixture(ctx, "r44_fp16lut", kGoldenBlob_r44_fp16lut, sizeof(kGoldenBlob_r44_fp16lut),
                              kGoldenDecBits_r44_fp16lut, 256)) return 1;
    if (verify_golden_fixture(ctx, "r64_static", kGoldenBlob_r64_static, sizeof(kGoldenBlob_r64_static),
                              kGoldenDecBits_r64_static, 256)) return 1;
    if (verify_golden_fixture(ctx, "var_rate", kGoldenBlob_var_rate, sizeof(kGoldenBlob_var_rate),
                              kGoldenDecBits_var_rate, 512)) return 1;
    if (verify_golden_fixture(ctx, "rot_in", kGoldenBlob_rot_in, sizeof(kGoldenBlob_rot_in),
                              kGoldenDecBits_rot_in, 2048)) return 1;
    if (verify_golden_fixture(ctx, "rot_out", kGoldenBlob_rot_out, sizeof(kGoldenBlob_rot_out),
                              kGoldenDecBits_rot_out, 2048)) return 1;
    if (verify_golden_fixture(ctx, "rot_both", kGoldenBlob_rot_both, sizeof(kGoldenBlob_rot_both),
                              kGoldenDecBits_rot_both, 16384)) return 1;
    if (verify_golden_fixture(ctx, "custom_lut", kGoldenBlob_custom_lut, sizeof(kGoldenBlob_custom_lut),
                              kGoldenDecBits_custom_lut, 256)) return 1;
    if (verify_golden_fixture(ctx, "row_tile", kGoldenBlob_row_tile, sizeof(kGoldenBlob_row_tile),
                              kGoldenDecBits_row_tile, 512)) return 1;

    /* 2. Inspect span & bundle */
    std::vector<uint8_t> bundle;
    bundle.insert(bundle.end(), kGoldenBlob_rot_both, kGoldenBlob_rot_both + sizeof(kGoldenBlob_rot_both));
    bundle.insert(bundle.end(), kGoldenBlob_rot_both, kGoldenBlob_rot_both + sizeof(kGoldenBlob_rot_both));
    ftq_reader brd{};
    ftq_reader_init_mem(&brd, bundle.data(), bundle.size());
    uint64_t offs[3]{};
    uint8_t hdrs[128]{};
    ftq_span_info si{};
    ftq_span_info_init(&si);
    CHECK(ftq_inspect_span(&brd, 0u, 2u, 128u, 128u, 0u,
                           FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE | FTQ_INSPECT_REQUIRE_UNIFORM_CLASS,
                           &si, offs, sizeof(uint64_t) * 2u, hdrs, sizeof(hdrs)) == FTQ_ERROR_BUFFER_TOO_SMALL,
          "inspect_span rejects offsets_cap_bytes < (n_matrices + 1) * 8");
    CHECK(ftq_inspect_span(&brd, 0u, 2u, 128u, 128u, 0u,
                           FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE | FTQ_INSPECT_REQUIRE_UNIFORM_CLASS,
                           &si, offs, sizeof(offs), hdrs, sizeof(hdrs)) == FTQ_OK, "inspect_span");
    CHECK(offs[0] == 0u && offs[2] == si.total_bytes, "span offsets end matches total_bytes");
    CHECK(si.total_bytes == bundle.size() && si.is_uniform_class == 1u && si.is_uniform_stride == 1u, "span uniform");

    ftq_part_shape shapes[2] = { {128u, 128u}, {128u, 128u} };
    ftq_bundle_info bi{};
    ftq_bundle_info_init(&bi);
    CHECK(ftq_inspect_bundle(&brd, 0u, 2u, shapes, 0x3u, FTQ_INSPECT_VERIFY_CRC, &bi, hdrs, sizeof(hdrs)) == FTQ_OK, "inspect_bundle");
    CHECK(bi.n_parts == 2u && (bi.uniform_class_mask & 0x3u) == 0x3u && bi.total_bytes == bundle.size(), "bundle info");

    /* 3. Linear extended features: BLOCK_I8, F16 in/out, beta (incl poisoned NaN for beta=0), [row_begin, row_end), scattered */
    ftq_weight *w_rb = nullptr;
    CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(kGoldenBlob_rot_both, sizeof(kGoldenBlob_rot_both)),
                               nullptr, 7u, FTQ_BIND_COPY, &w_rb) == FTQ_OK, "bind rot_both copy");
    std::vector<float> dec_rb(16384);
    ftq_decode_op dop{};
    ftq_decode_op_init(&dop);
    dop.dst_dtype = FTQ_DTYPE_F32;
    dop.domain = FTQ_DOMAIN_LOGICAL;
    dop.dst = ftq_buf_ptr(dec_rb.data(), dec_rb.size() * sizeof(float));
    CHECK(ftq_decode(ctx, nullptr, w_rb, &dop) == FTQ_OK, "decode rot_both");

    /* 3a. Cold ftq_op_check */
    ftq_linear_op chk_op{};
    ftq_linear_op_init(&chk_op);
    chk_op.batch = 2u;
    chk_op.x_dtype = FTQ_DTYPE_BLOCK_I8;
    chk_op.y_dtype = FTQ_DTYPE_F16;
    ftq_act_block_i8_desc bdesc{};
    ftq_act_block_i8_desc_init_q8_1(&bdesc);
    chk_op.act_block_i8 = &bdesc;
    ftq_op_check_arg carg{};
    ftq_op_check_arg_init(&carg, FTQ_OP_LINEAR);
    carg.weight = w_rb;
    carg.op_desc = &chk_op;
    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK && req.supported == 1u, "op_check linear BLOCK_I8->F16");
    chk_op.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
    CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK && req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
          "op_check rejects STRICT_I8 on CPU");

    /* 3b. BLOCK_I8 + F16 out + beta + row slice [3, 67) on rot_both (128x128) */
    const uint32_t R0 = 3u, R1 = 67u, NSLICE = R1 - R0;
    uint8_t x_q81[4 * 36]; /* 128 cols / 32 = 4 blocks */
    std::vector<float> x_ref(128u);
    for (uint32_t b = 0; b < 4u; ++b) {
        float sc = 0.02f * (float)(b + 1u);
        uint16_t sh = test_f32_to_f16(sc);
        float sc_q = test_f16_to_f32(sh);
        std::memcpy(x_q81 + b * 36u, &sh, 2);
        x_q81[b * 36u + 2] = 0; x_q81[b * 36u + 3] = 0;
        for (uint32_t k = 0; k < 32u; ++k) {
            int8_t qv = (int8_t)((int)((b * 32u + k) % 21u) - 10);
            x_q81[b * 36u + 4u + k] = (uint8_t)qv;
            x_ref[b * 32u + k] = sc_q * (float)qv;
        }
    }
    std::vector<uint16_t> y_f16(NSLICE, 0x7E00u); /* Poison NaN: beta=0 must never read it! */
    ftq_linear_op lop_bi8{};
    ftq_linear_op_init(&lop_bi8);
    lop_bi8.batch = 1u;
    lop_bi8.x_dtype = FTQ_DTYPE_BLOCK_I8;
    lop_bi8.y_dtype = FTQ_DTYPE_F16;
    lop_bi8.row_begin = R0;
    lop_bi8.row_end = R1;
    lop_bi8.beta = 0.0f;
    lop_bi8.x = ftq_buf_ptr(x_q81, sizeof(x_q81));
    lop_bi8.y = ftq_buf_ptr(y_f16.data(), y_f16.size() * sizeof(uint16_t));
    lop_bi8.act_block_i8 = &bdesc;
    CHECK(ftq_linear(ctx, nullptr, w_rb, &lop_bi8) == FTQ_OK, "linear BLOCK_I8 -> F16 beta=0");

    for (uint32_t i = 0; i < NSLICE; ++i) {
        double ref = 0.0;
        for (uint32_t c = 0; c < 128u; ++c) ref += (double)dec_rb[(size_t)(R0 + i) * 128u + c] * (double)x_ref[c];
        float got = test_f16_to_f32(y_f16[i]);
        CHECK(std::fabs((double)got - ref) < 1e-2, "BLOCK_I8 -> F16 slice parity");
    }

    /* beta = 0.5f accumulation */
    std::vector<float> prev_f32(NSLICE);
    for (uint32_t i = 0; i < NSLICE; ++i) prev_f32[i] = test_f16_to_f32(y_f16[i]);
    lop_bi8.beta = 0.5f;
    CHECK(ftq_linear(ctx, nullptr, w_rb, &lop_bi8) == FTQ_OK, "linear beta=0.5");
    for (uint32_t i = 0; i < NSLICE; ++i) {
        double ref = 0.0;
        for (uint32_t c = 0; c < 128u; ++c) ref += (double)dec_rb[(size_t)(R0 + i) * 128u + c] * (double)x_ref[c];
        double exp_val = ref + 0.5 * (double)prev_f32[i];
        CHECK(std::fabs((double)test_f16_to_f32(y_f16[i]) - exp_val) < 2e-2, "beta=0.5 F16 parity");
    }

    /* 3c. ftq_cpu_linear_view scattered + SITU validation */
    ftq_tensor tv_rb{};
    CHECK(ftq_blob_read_nocrc(kGoldenBlob_rot_both, sizeof(kGoldenBlob_rot_both), &tv_rb) == FTQ_OK, "read rot_both view");
    std::vector<float> xs0 = x_ref, xs1 = x_ref;
    for (float &v : xs1) v *= -0.5f;
    std::vector<float> ys0(NSLICE, 0.0f), ys1(NSLICE, 0.0f);
    const float *xptrs[2] = { xs0.data(), xs1.data() };
    float *yptrs[2] = { ys0.data(), ys1.data() };
    ftq_linear_op lop_sc{};
    ftq_linear_op_init(&lop_sc);
    lop_sc.batch = 2u;
    lop_sc.row_begin = R0;
    lop_sc.row_end = R1;
    lop_sc.is_scattered = 1u;
    lop_sc.x_ptrs = xptrs;
    lop_sc.y_ptrs = yptrs;
    CHECK(ftq_cpu_linear_view(&tv_rb, nullptr, &lop_sc, nullptr) == FTQ_OK, "cpu_linear_view scattered");
    for (uint32_t i = 0; i < NSLICE; ++i) {
        double ref0 = 0.0;
        for (uint32_t c = 0; c < 128u; ++c) ref0 += (double)dec_rb[(size_t)(R0 + i) * 128u + c] * (double)xs0[c];
        CHECK(std::fabs((double)ys0[i] - ref0) < 1e-4, "scattered row 0");
        CHECK(std::fabs((double)ys1[i] + 0.5 * ref0) < 1e-4, "scattered row 1");
    }

    /* SITU requires CUSTOM_ALPHA & CUSTOM_LIMIT */
    ftq_epilogue epi_situ{};
    ftq_epilogue_init(&epi_situ);
    epi_situ.glu_op = FTQ_GLU_SITU;
    epi_situ.flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_CUSTOM_ALPHA; /* missing CUSTOM_LIMIT */
    epi_situ.glu_alpha = 2.0f;
    ftq_linear_op lop_bad_situ{};
    ftq_linear_op_init(&lop_bad_situ);
    lop_bad_situ.batch = 1u;
    lop_bad_situ.x = ftq_buf_ptr(x_ref.data(), x_ref.size() * sizeof(float));
    lop_bad_situ.y = ftq_buf_ptr(ys0.data(), 64u * sizeof(float));
    lop_bad_situ.epilogue = &epi_situ;
    CHECK(ftq_linear(ctx, nullptr, w_rb, &lop_bad_situ) == FTQ_ERROR_INVALID_ARG, "SITU missing CUSTOM_LIMIT rejected");

    epi_situ.flags |= FTQ_EPI_CUSTOM_LIMIT;
    epi_situ.glu_limit = 3.0f;
    CHECK(ftq_linear(ctx, nullptr, w_rb, &lop_bad_situ) == FTQ_OK, "SITU with both flags succeeds");

    /* 4. OOB get_rows: default zero-fill vs STRICT_OOB error */
    int32_t gids[3] = { -1, 0, 99999 };
    std::vector<float> grow(3u * 128u, 7.0f);
    ftq_get_rows_op grop{};
    ftq_get_rows_op_init(&grop);
    grop.n_rows = 3u;
    grop.row_ids = ftq_buf_ptr(gids, sizeof(gids));
    grop.dst = ftq_buf_ptr(grow.data(), grow.size() * sizeof(float));
    CHECK(ftq_get_rows(ctx, nullptr, w_rb, &grop) == FTQ_OK, "get_rows default OOB zero-fill");
    for (uint32_t c = 0; c < 128u; ++c) {
        CHECK(grow[c] == 0.0f && grow[2u * 128u + c] == 0.0f, "OOB rows zeroed");
        CHECK(std::fabs(grow[128u + c] - dec_rb[c]) <= 1e-5f * (1.0f + std::fabs(dec_rb[c])), "valid row 0 matches");
    }
    grop.flags = FTQ_GET_ROWS_STRICT_OOB;
    CHECK(ftq_get_rows(ctx, nullptr, w_rb, &grop) == FTQ_ERROR_INVALID_ARG, "STRICT_OOB rejects OOB");

    /* 5. Dynamic 3-part 2-chunk MoE table: update, quarantine on failure, evict */
    std::vector<uint8_t> chunk0(kGoldenBlob_rot_both, kGoldenBlob_rot_both + sizeof(kGoldenBlob_rot_both));
    std::vector<uint8_t> chunk1(kGoldenBlob_rot_both, kGoldenBlob_rot_both + sizeof(kGoldenBlob_rot_both));
    chunk1.insert(chunk1.end(), 64u, 0xABu); /* second area for invalid probe */

    ftq_moe_part_desc mparts[3];
    for (int p = 0; p < 3; ++p) {
        ftq_moe_part_desc_init(&mparts[p]);
        mparts[p].cls.rows = 128u;
        mparts[p].cls.cols = 128u;
        mparts[p].cls.flags = FTQ_FLAG_ROT_BOTH_128;
    }
    ftq_buf mchunks[2] = { ftq_buf_ptr(chunk0.data(), chunk0.size()), ftq_buf_ptr(chunk1.data(), chunk1.size()) };
    ftq_moe_table_desc mdesc{};
    ftq_moe_table_desc_init(&mdesc);
    mdesc.mode = FTQ_MOE_TABLE_DYNAMIC;
    mdesc.n_slots = 4u;
    mdesc.n_parts = 3u;
    mdesc.n_chunks = 2u;
    mdesc.parts = mparts;
    mdesc.chunks = mchunks;
    ftq_moe_table *mtbl = nullptr;
    CHECK(ftq_moe_table_create(ctx, &mdesc, &mtbl) == FTQ_OK && mtbl != nullptr, "dynamic moe table create");

    ftq_slot_part_span sps[3];
    for (int p = 0; p < 3; ++p) {
        ftq_slot_part_span_init(&sps[p]);
        sps[p].chunk_index = (p == 0) ? 0u : 1u;
        sps[p].byte_offset = 0u;
        sps[p].max_blob_bytes = sizeof(kGoldenBlob_rot_both);
    }
    ftq_slot_update_report rep{};
    ftq_slot_update_report_init(&rep);
    CHECK(ftq_moe_table_update_slot(mtbl, 1u, 10u, sps, 3u, &rep) == FTQ_OK, "update slot 1");

    int32_t m_ids[2] = { 1, 2 }; /* slot 2 unpopulated */
    float m_probs[2] = { 0.75f, 0.25f };
    std::vector<float> m_out(128u, 0.0f);
    uint32_t m_status = 0u;
    ftq_epilogue mepi{};
    ftq_epilogue_init(&mepi);
    mepi.glu_op = FTQ_GLU_SWIGLU;
    mepi.gate_proj = ftq_proj(mtbl, 0u);
    ftq_moe_routed_op mrop{};
    ftq_moe_routed_op_init(&mrop);
    mrop.n_tokens = 1u;
    mrop.top_k = 2u;
    mrop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
    mrop.flags = FTQ_MOE_SKIP_MISSING | FTQ_MOE_MISSING_IS_ERROR;
    mrop.ids = ftq_buf_ptr(m_ids, sizeof(m_ids));
    mrop.x = ftq_buf_ptr(x_ref.data(), x_ref.size() * sizeof(float));
    mrop.y = ftq_buf_ptr(m_out.data(), m_out.size() * sizeof(float));
    mrop.probs = ftq_buf_ptr(m_probs, sizeof(m_probs));
    mrop.status = ftq_buf_ptr(&m_status, sizeof(m_status));
    mrop.epilogue = &mepi;
    CHECK(ftq_moe_routed(ctx, nullptr, ftq_proj(mtbl, 1u), &mrop) == FTQ_ERROR_UNSUPPORTED,
          "weighted reduce rejects FTQ_MOE_SKIP_MISSING");
    mrop.flags = FTQ_MOE_MISSING_IS_ERROR;
    CHECK(ftq_moe_routed(ctx, nullptr, ftq_proj(mtbl, 1u), &mrop) == FTQ_OK, "moe_routed dynamic slot");
    CHECK((m_status & FTQ_MOE_STATUS_MISSING_SLOT) != 0u, "missing slot bit set");

    /* Failure on part 1 quarantines slot 1 */
    sps[1].byte_offset = sizeof(kGoldenBlob_rot_both); /* corrupt 0xAB bytes */
    sps[1].max_blob_bytes = 64u;
    ftq_slot_update_report_init(&rep);
    CHECK(ftq_moe_table_update_slot(mtbl, 1u, 11u, sps, 3u, &rep) != FTQ_OK, "corrupt part fails");
    CHECK(rep.failed_part_index == 1u && rep.slot_quarantined == 1u, "quarantine report fields");
    std::vector<float> m_slots_out(2u * 128u, 0.0f);
    mrop.output_mode = FTQ_MOE_OUT_SLOTS;
    mrop.flags = FTQ_MOE_DEFAULT;
    mrop.probs = ftq_buf_null();
    mrop.y = ftq_buf_ptr(m_slots_out.data(), m_slots_out.size() * sizeof(float));
    CHECK(ftq_moe_routed(ctx, nullptr, ftq_proj(mtbl, 1u), &mrop) == FTQ_ERROR_INVALID_ARG, "quarantined slot fails strictly");

    CHECK(ftq_moe_table_evict_slot(mtbl, 1u, 12u, &rep) == FTQ_OK, "evict slot");

    /* 6. DSO vtable handshake rejection checks */
    ftq_backend_vtable bad_vtable{};
    bad_vtable.struct_size = (uint32_t)sizeof(ftq_backend_vtable);
    bad_vtable.internal_abi = FTQ_INTERNAL_VTABLE_ABI;
    bad_vtable.build_id = FTQ_BUILD_ID_U64 ^ 1ull;
    bad_vtable.backend = FTQ_BACKEND_CPU;
    ftq_ctx *bad_ctx = nullptr;
    CHECK(ftq_internal_wrap_ctx(FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64 ^ 1ull,
                                &bad_vtable, (void *)1, &bad_ctx) == FTQ_ERROR_ABI_MISMATCH,
          "mismatch build_id rejected");
    CHECK(ftq_internal_wrap_ctx(FTQ_INTERNAL_VTABLE_ABI + 1u, FTQ_BUILD_ID_U64,
                                &bad_vtable, (void *)1, &bad_ctx) == FTQ_ERROR_ABI_MISMATCH,
          "mismatch internal_abi rejected");

    ftq_moe_table_destroy(mtbl);
    ftq_weight_destroy(w_rb);
    ftq_ctx_destroy(ctx);
    std::printf("[PASS] test_wire_format\n");
    return 0;
}
