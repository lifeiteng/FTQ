// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include "ftq/ftq.hpp"
#include "ftq_backend_vtable.h"
#include "../../src/core/ftq_internal.hpp"
#include "../../src/simd/ftq_x86_states.hpp"
#include "../fixtures/golden_blobs.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
    // Exercise every bit of the ring, including row zero's wrapped prefix.
    for (unsigned nc = 16; nc <= 46; nc += 2) {
        for (unsigned bit = 0; bit < 16 * nc; ++bit) {
            uint32_t words[23]{};
            words[bit / 32] = 1u << (bit % 32);
            for (unsigned r = 0; r < 16; ++r) {
                uint32_t states[8];
                ftq_internal::x86_row_states(words, nc, r, states);
                for (unsigned p = 0; p < 8; ++p) {
                    const auto end = ftq_internal::ftq_pair_end_bit(r * 8 + p, nc);
                    CHECK(states[p] == ftq_internal::ftq_extract_state_tb(words, end, nc),
                          "x86 coarse row window");
                }
            }
        }
    }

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

    /* 7. Native Packed E2M1 FP4 LUT (1024-byte FTQ_LUT_E2M1_1024) wire, built-in IDs, custom/fit & malformed rejection */
    {
        CHECK(ftq_lut_byte_size(FTQ_LUT_E2M1_1024) == 1024u, "FTQ_LUT_E2M1_1024 byte size == 1024");
        const uint8_t *gauss_e2m1 = ftq_builtin_lut_e2m1_1024();
        CHECK(gauss_e2m1 != nullptr, "ftq_builtin_lut_e2m1_1024 non-null");
        {
            uint32_t code_mask = 0u;
            for (size_t i = 0; i < 1024u; ++i) {
                code_mask |= (1u << (gauss_e2m1[i] & 7u));
                code_mask |= (1u << ((gauss_e2m1[i] >> 4u) & 7u));
            }
            CHECK(code_mask == 0xFFu, "canonical Gaussian E2M1 LUT populates all 8 codes 0..7");
        }
        CHECK(ftq_default_lut_id(FTQ_LUT_INT8_1024, 0u, 16u) == FTQ_LUT_ID_GAUSS_FIB,
              "ftq_default_lut_id INT8 -> GAUSS_FIB");
        CHECK(ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_CUSTOM_LUT, 16u) == FTQ_LUT_ID_CUSTOM,
              "ftq_default_lut_id CUSTOM_LUT -> CUSTOM");
        CHECK(ftq_default_lut_id(FTQ_LUT_E2M1_1024, 0u, 16u) == FTQ_LUT_ID_E2M1_P1_UNROT,
              "ftq_default_lut_id E2M1 unrot -> P1_UNROT");
        CHECK(ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_BOTH_128, 18u) == FTQ_LUT_ID_E2M1_P1_ROT_LO,
              "ftq_default_lut_id E2M1 rot <= 2.25 bpw -> P1_ROT_LO");
        CHECK(ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_BOTH_128, 19u) == FTQ_LUT_ID_E2M1_P1_ROT,
              "ftq_default_lut_id E2M1 rot > 2.25 bpw -> P1_ROT");
        const uint16_t e2m1_ids[] = {
            FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_ID_E2M1_S150, FTQ_LUT_ID_E2M1_R165,
            FTQ_LUT_ID_E2M1_P1_ROT, FTQ_LUT_ID_E2M1_P1_UNROT, FTQ_LUT_ID_E2M1_P1_ROT_LO
        };
        const char *const expected_e2m1_sha256[6] = {
            "038da7f341e769179453827853f8eca9121dc81a7d4b9b1e8dd257c6d3e4148e", /* lid=1 GAUSS_FIB */
            "904bd8a7d62d89da6c4c88ee56805318160ff1852f05505d89bf1b4ac031857b", /* lid=2 S150 */
            "10252af9ab498fe5fd473b425fee5c2c18205ab12452cb06d5cd8b07526ab37e", /* lid=3 R165 */
            "491ddcf17d8acaf93982bc89c03034d615f41b767811cd6fc9a03110791cac76", /* lid=4 P1_ROT */
            "05f529f5a0414bb6a873b6a96e50ffc04d29cb9953afb5c692215eac8fb5e6c7", /* lid=5 P1_UNROT */
            "ecfb2dd64976024a97d8574c7edd7a34b9bdd641cf74906b64edddbba039dbd2"  /* lid=6 P1_ROT_LO */
        };
        auto sha256_1024_hex = [](const uint8_t *msg) -> std::string {
            static const uint32_t k[64] = {
                0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
                0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
                0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
                0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
                0x27b70a85u,0x2e1b2138u,0x4d2c6dfc, 0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
                0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
                0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
                0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
            };
            auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
            uint8_t pad[1088] = {};
            std::memcpy(pad, msg, 1024u);
            pad[1024] = 0x80u;
            pad[1086] = 0x20u; /* 1024 * 8 = 8192 = 0x2000 bits big-endian */
            uint32_t h[8] = {
                0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
            };
            for (size_t blk = 0u; blk < 1088u; blk += 64u) {
                uint32_t w[64];
                for (int i = 0; i < 16; ++i) {
                    const uint8_t *b = pad + blk + 4 * i;
                    w[i] = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
                }
                for (int i = 16; i < 64; ++i) {
                    uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
                    uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
                    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
                }
                uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
                for (int i = 0; i < 64; ++i) {
                    uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
                    uint32_t ch = (e & f) ^ ((~e) & g);
                    uint32_t t1 = hh + S1 + ch + k[i] + w[i];
                    uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
                    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                    uint32_t t2 = S0 + maj;
                    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
                }
                h[0] += a; h[1] += b; h[2] += c; h[3] += d;
                h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
            }
            char out[65];
            for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
            return std::string(out, 64u);
        };
        for (size_t idx = 0u; idx < 6u; ++idx) {
            const uint16_t lid = e2m1_ids[idx];
            const auto *p = static_cast<const uint8_t *>(
                ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, lid, FTQ_LUT_VER_V1));
            CHECK(p != nullptr, "ftq_builtin_lut_resolve E2M1 built-in ID");
            bool sign_clean = true;
            for (size_t i = 0; i < 1024u; ++i) {
                if ((p[i] & 0x88u) != 0u) sign_clean = false;
            }
            CHECK(sign_clean, "E2M1 built-in LUT has zero sign bits");
            CHECK(sha256_1024_hex(p) == expected_e2m1_sha256[idx],
                  "Pinned V1 E2M1 built-in 1024B LUT SHA-256 digest");
            CHECK(ftq_builtin_lut_resolve(FTQ_LUT_INT8_1024,
                                          (lid == FTQ_LUT_ID_GAUSS_FIB) ? 99u : lid,
                                          FTQ_LUT_VER_V1) == nullptr,
                  "E2M1-specific lut_id rejected on INT8");
        }

        const uint32_t er = 33u, ec = 50u;
        std::vector<float> ew(size_t(er) * ec), ex(ec), ey(er), edec(size_t(er) * ec);
        for (size_t i = 0; i < ew.size(); ++i) ew[i] = std::sin(float(i) * 0.13f) * 0.8f;
        for (size_t i = 0; i < ex.size(); ++i) ex[i] = std::cos(float(i) * 0.17f);

        for (uint16_t lid : e2m1_ids) {
            ftq_format ef{};
            ftq_format_init(&ef, er, ec, (lid == FTQ_LUT_ID_E2M1_P1_ROT) ? 20u : 16u);
            ef.flags = (lid == FTQ_LUT_ID_E2M1_P1_ROT || lid == FTQ_LUT_ID_E2M1_P1_ROT_LO ||
                        lid == FTQ_LUT_ID_E2M1_R165) ? FTQ_FLAG_ROT_BOTH_128 : 0u;
            ef.lut_kind = FTQ_LUT_E2M1_1024;
            ef.lut_id = lid;
            ef.lut_version = FTQ_LUT_VER_V1;
            ftq_buffer_sizes esz{};
            CHECK(ftq_encode_sizes(&ef, nullptr, &esz) == FTQ_OK && esz.lut_bytes == 1024u,
                  "builtin E2M1 encode_sizes lut_bytes == 1024");
            std::vector<uint8_t> epay(esz.payload_bytes), esc(esz.scales_bytes);
            std::vector<uint8_t> esi(esz.signs_in_bytes ? esz.signs_in_bytes : 1u);
            std::vector<uint8_t> eso(esz.signs_out_bytes ? esz.signs_out_bytes : 1u);
            ftq_encode_opts eopts{};
            ftq_encode_opts_init(&eopts);
            eopts.quality = FTQ_QUALITY_FAST;
            eopts.refine_iters = 2u;
            size_t ws_b = 0, ws_a = 0;
            CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &ef, &eopts, 1u, &ws_b, &ws_a) == FTQ_OK, "E2M1 ws_size");
            std::vector<uint8_t> ws_vec(ws_b + 64u);
            void *ws_p = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(ws_vec.data()) + 63u) & ~uintptr_t(63u));
            ftq_exec eexec{}; eexec.ws = ws_p; eexec.ws_bytes = ws_b; eexec.n_workers = 1u;
            ftq_encode_out eout{};
            eout.payload = epay.data(); eout.payload_cap = epay.size();
            eout.scales = esc.data(); eout.scales_cap = esc.size();
            eout.signs_in = esz.signs_in_bytes ? esi.data() : nullptr; eout.signs_in_cap = esz.signs_in_bytes;
            eout.signs_out = esz.signs_out_bytes ? eso.data() : nullptr; eout.signs_out_cap = esz.signs_out_bytes;
            CHECK(ftq_encode_f32(&ef, &eopts, ew.data(), ptrdiff_t(ec * sizeof(float)), &eout, &eexec) == FTQ_OK,
                  "encode E2M1 builtin");

            ftq_tensor etv{};
            etv.fmt = ef;
            etv.payload = epay.data(); etv.payload_bytes = eout.payload_bytes;
            etv.scales = esc.data(); etv.scales_bytes = eout.scales_bytes;
            etv.lut = ftq_builtin_lut_resolve(ef.lut_kind, ef.lut_id, ef.lut_version);
            etv.signs_in = esz.signs_in_bytes ? esi.data() : nullptr;
            etv.signs_out = esz.signs_out_bytes ? eso.data() : nullptr;
            uint64_t bsz = 0, wr = 0;
            CHECK(ftq_blob_size(&etv, &bsz) == FTQ_OK, "E2M1 blob_size");
            std::vector<uint8_t> eblob(bsz);
            CHECK(ftq_blob_write(&etv, eblob.data(), bsz, &wr) == FTQ_OK, "E2M1 blob_write");
            ftq_blob_layout eblay{};
            CHECK(ftq_blob_parse_header(eblob.data(), wr, &eblay) == FTQ_OK && eblay.lut_bytes == 0u,
                  "builtin E2M1 wire blob omits LUT section (lut_bytes == 0)");
            ftq_tensor ert{};
            CHECK(ftq_blob_read(eblob.data(), wr, &ert) == FTQ_OK && ert.fmt.lut_id == lid, "E2M1 blob_read CRC");

            ftq_weight_bind_desc ebd{}; ftq_weight_bind_desc_init(&ebd);
            ebd.blob = ftq_buf_ptr(eblob.data(), wr);
            ebd.flags = FTQ_BIND_VERIFY_CRC;
            ftq_weight *ew_h = nullptr;
            CHECK(ftq_weight_bind(ctx, &ebd, &ew_h) == FTQ_OK, "CPU bind E2M1");
            ftq_decode_op dop{}; ftq_decode_op_init(&dop);
            dop.dst_dtype = FTQ_DTYPE_F32;
            dop.dst = ftq_buf_ptr(edec.data(), edec.size() * sizeof(float));
            dop.dst_row_stride_bytes = uint64_t(ec) * sizeof(float);
            CHECK(ftq_decode(ctx, nullptr, ew_h, &dop) == FTQ_OK, "CPU decode E2M1");
            ftq_linear_op lop{}; ftq_linear_op_init(&lop);
            lop.batch = 1u; lop.x_dtype = FTQ_DTYPE_F32; lop.y_dtype = FTQ_DTYPE_F32;
            lop.x = ftq_buf_ptr(ex.data(), ex.size() * sizeof(float));
            lop.y = ftq_buf_ptr(ey.data(), ey.size() * sizeof(float));
            CHECK(ftq_linear(ctx, nullptr, ew_h, &lop) == FTQ_OK, "CPU linear E2M1");
            for (uint32_t r = 0; r < er; ++r) {
                double ref = 0.0;
                for (uint32_t c = 0; c < ec; ++c) ref += double(edec[size_t(r) * ec + c]) * double(ex[c]);
                CHECK(std::fabs(float(ref) - ey[r]) < 1e-4f, "CPU linear matches decoded E2M1 weights");
            }
            ftq_weight_destroy(ew_h);
        }

        /* Custom 1024B E2M1 LUT + fit_custom_lut=1 + malformed sign-nibble (0x88) rejection */
        ftq_format cf{};
        ftq_format_init(&cf, 16u, 32u, 24u);
        cf.flags = FTQ_FLAG_CUSTOM_LUT;
        cf.lut_kind = FTQ_LUT_E2M1_1024;
        cf.lut_id = FTQ_LUT_ID_CUSTOM;
        cf.lut_version = FTQ_LUT_VER_CUSTOM;
        ftq_buffer_sizes csz{};
        CHECK(ftq_encode_sizes(&cf, nullptr, &csz) == FTQ_OK && csz.lut_bytes == 1024u, "custom E2M1 lut_bytes == 1024");
        std::vector<uint8_t> cpay(csz.payload_bytes), csc(csz.scales_bytes), clut(1024u, 0x21u);
        ftq_encode_opts copts{}; ftq_encode_opts_init(&copts);
        copts.quality = FTQ_QUALITY_FAST; copts.refine_iters = 1u; copts.fit_custom_lut = 1u;
        size_t cws_b = 0, cws_a = 0;
        CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &cf, &copts, 1u, &cws_b, &cws_a) == FTQ_OK, "custom E2M1 ws");
        std::vector<uint8_t> cws(cws_b + 64u);
        void *cws_p = reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(cws.data()) + 63u) & ~uintptr_t(63u));
        ftq_exec cexec{}; cexec.ws = cws_p; cexec.ws_bytes = cws_b; cexec.n_workers = 1u;
        ftq_encode_out cout{};
        cout.payload = cpay.data(); cout.payload_cap = cpay.size();
        cout.scales = csc.data(); cout.scales_cap = csc.size();
        cout.lut_out = clut.data(); cout.lut_cap = clut.size();
        CHECK(ftq_encode_f32(&cf, &copts, ew.data(), 32 * ptrdiff_t(sizeof(float)), &cout, &cexec) == FTQ_OK,
              "fit_custom_lut E2M1 encode");
        if (cout.fitted_fine_delta > 0.0f) cf.fine_delta = cout.fitted_fine_delta;

        /* Malformed sign bit in custom E2M1 LUT must be rejected on encode and blob_read/validate */
        copts.fit_custom_lut = 0u;
        std::vector<uint8_t> bad_lut = clut;
        bad_lut[513] |= 0x08u;
        cout.lut_out = bad_lut.data();
        cout.lut_cap = 1024u;
        CHECK(ftq_encode_f32(&cf, &copts, ew.data(), 32 * ptrdiff_t(sizeof(float)), &cout, &cexec) == FTQ_ERROR_INVALID_ARG,
              "malformed E2M1 sign bit rejected on encode");

        ftq_tensor ctv{};
        ctv.fmt = cf;
        ctv.payload = cpay.data(); ctv.payload_bytes = cout.payload_bytes;
        ctv.scales = csc.data(); ctv.scales_bytes = cout.scales_bytes;
        ctv.lut = clut.data();
        uint64_t cbsz = 0, cwr = 0;
        CHECK(ftq_blob_size(&ctv, &cbsz) == FTQ_OK, "custom E2M1 blob_size");
        std::vector<uint8_t> cblob(cbsz);
        CHECK(ftq_blob_write(&ctv, cblob.data(), cbsz, &cwr) == FTQ_OK, "custom E2M1 blob_write");
        ftq_blob_layout clay{};
        CHECK(ftq_blob_parse_header(cblob.data(), cwr, &clay) == FTQ_OK, "custom E2M1 blob_parse_header");
        std::vector<uint8_t> corrupt_blob = cblob;
        corrupt_blob[size_t(clay.lut_offset) + 777u] |= 0x80u;
        ftq_tensor bad_tv{};
        CHECK(ftq_blob_read_nocrc(corrupt_blob.data(), cwr, &bad_tv) == FTQ_ERROR_CORRUPT,
              "corrupt E2M1 sign bit rejected by ftq_blob_read_nocrc");

        /* Cross-backend E2M1 dispatch acceptance across all 5 backends (while still guarding passthrough) */
        struct MockBackend {
            int dummy = 7;
            static void destroy_cb(void *) {}
            static ftq_status info_cb(const void *, ftq_ctx_info *info) {
                ftq_ctx_info_init(info);
                return FTQ_OK;
            }
            static ftq_status warmup_cb(void *) { return FTQ_OK; }
            static ftq_status bind_cb(void *c, const ftq_weight_bind_desc *, void **out, ftq_weight_info *wi) {
                ftq_weight_info_init(wi);
                *out = c;
                return FTQ_OK;
            }
            static void wdestroy_cb(void *, void *) {}
            static ftq_status tbl_create_cb(void *c, const ftq_moe_table_desc *d, void **out, ftq_moe_table_info *ti) {
                ftq_moe_table_info_init(ti);
                ti->n_slots = d->n_slots;
                ti->n_parts = d->n_parts;
                *out = c;
                return FTQ_OK;
            }
            static ftq_status tbl_upd_cb(void *, void *, uint32_t, uint64_t, const ftq_slot_part_span *, uint32_t,
                                         ftq_slot_update_report *, ftq_moe_table_info *) {
                return FTQ_OK;
            }
            static void tbl_destroy_cb(void *, void *) {}
            static ftq_status op_check_cb(const void *, const ftq_op_check_arg *, ftq_op_requirements *req) {
                ftq_op_requirements_init(req);
                req->supported = 1u;
                return FTQ_OK;
            }
            static ftq_status linear_cb(void *, const ftq_cmd *, const ftq_weight *, const ftq_linear_op *) { return FTQ_OK; }
            static ftq_status grouped_cb(void *, const ftq_cmd *, const ftq_moe_grouped_op *) { return FTQ_OK; }
            static ftq_status rows_cb(void *, const ftq_cmd *, const ftq_weight *, const ftq_get_rows_op *) { return FTQ_OK; }
            static ftq_status dec_cb(void *, const ftq_cmd *, const ftq_weight *, const ftq_decode_op *) { return FTQ_OK; }
            static ftq_status fwht_cb(void *, const ftq_cmd *, const ftq_fwht128_op *) { return FTQ_OK; }
        };

        for (uint32_t bk : {uint32_t(FTQ_BACKEND_CUDA), uint32_t(FTQ_BACKEND_VULKAN), uint32_t(FTQ_BACKEND_WEBGPU)}) {
            MockBackend mb{};
            ftq_backend_vtable vt{};
            vt.struct_size = uint32_t(sizeof(ftq_backend_vtable));
            vt.internal_abi = FTQ_INTERNAL_VTABLE_ABI;
            vt.build_id = FTQ_BUILD_ID_U64;
            vt.backend = bk;
            vt.supports_passthrough = 0u;
            vt.ctx_destroy = MockBackend::destroy_cb;
            vt.ctx_get_info = MockBackend::info_cb;
            vt.ctx_warmup = MockBackend::warmup_cb;
            vt.weight_bind = MockBackend::bind_cb;
            vt.weight_destroy = MockBackend::wdestroy_cb;
            vt.moe_table_create = MockBackend::tbl_create_cb;
            vt.moe_table_update_slot = MockBackend::tbl_upd_cb;
            vt.moe_table_destroy = MockBackend::tbl_destroy_cb;
            vt.op_check = MockBackend::op_check_cb;
            vt.linear = MockBackend::linear_cb;
            vt.moe_grouped = MockBackend::grouped_cb;
            vt.get_rows = MockBackend::rows_cb;
            vt.decode = MockBackend::dec_cb;
            vt.fwht128 = MockBackend::fwht_cb;

            ftq_ctx *mctx = nullptr;
            CHECK(ftq_internal_wrap_ctx(FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64, &vt, &mb, &mctx) == FTQ_OK,
                  "wrap mock GPU ctx");

            /* Positive control: INT8 tensor bind allowed */
            ftq_format ifmt{};
            ftq_format_init(&ifmt, 16u, 16u, FTQ_BPW_2_000);
            ftq_format_set_lut_kind(&ifmt, FTQ_LUT_INT8_1024);
            uint8_t dummy_pay[64]{}, dummy_sc[32]{};
            ftq_tensor itv{};
            itv.fmt = ifmt;
            itv.payload = dummy_pay; itv.payload_bytes = sizeof(dummy_pay);
            itv.scales = dummy_sc; itv.scales_bytes = sizeof(dummy_sc);
            itv.lut = ftq_builtin_lut_int8_1024();
            ftq_weight *iw = nullptr;
            ftq_weight_bind_desc ibd{};
            ftq_weight_bind_desc_init(&ibd);
            ibd.flags = FTQ_BIND_FROM_HOST_TENSOR;
            ibd.host_tensor = &itv;
            CHECK(ftq_weight_bind(mctx, &ibd, &iw) == FTQ_OK && iw != nullptr, "INT8 allowed on mock GPU ctx");
            ftq_weight_destroy(iw);

            /* Negative control: passthrough still rejected when supports_passthrough == 0 */
            ftq_format pfmt{};
            ftq_format_init_mxfp4(&pfmt, 16u, 32u);
            ftq_sections psec{};
            ftq_sections_init(&psec);
            psec.payload = ftq_buf_slice(0x1000u, 0u, 256u);
            psec.scales = ftq_buf_slice(0x2000u, 0u, 16u);
            ftq_weight_bind_desc pbd{};
            ftq_weight_bind_desc_init(&pbd);
            pbd.flags = FTQ_BIND_FROM_SECTIONS;
            pbd.fmt = &pfmt;
            pbd.sections = &psec;
            ftq_weight *pw_bad = nullptr;
            CHECK(ftq_weight_bind(mctx, &pbd, &pw_bad) == FTQ_ERROR_UNSUPPORTED && pw_bad == nullptr,
                  "passthrough FROM_SECTIONS rejected when supports_passthrough == 0");

            /* 1. FROM_HOST_TENSOR E2M1 -> OK */
            ftq_weight *ew_ok = nullptr;
            ibd.host_tensor = &ctv;
            CHECK(ftq_weight_bind(mctx, &ibd, &ew_ok) == FTQ_OK && ew_ok != nullptr,
                  "E2M1 FROM_HOST_TENSOR dispatched on all GPU backends");
            ftq_weight_destroy(ew_ok);

            /* 2. FROM_SECTIONS E2M1 -> OK */
            ftq_sections sec{};
            ftq_sections_init(&sec);
            sec.payload = ftq_buf_slice(0x1000u, 0u, cout.payload_bytes);
            sec.scales = ftq_buf_slice(0x2000u, 0u, cout.scales_bytes);
            ftq_weight_bind_desc sbd{};
            ftq_weight_bind_desc_init(&sbd);
            sbd.flags = FTQ_BIND_FROM_SECTIONS;
            sbd.fmt = &cf;
            sbd.sections = &sec;
            ew_ok = nullptr;
            CHECK(ftq_weight_bind(mctx, &sbd, &ew_ok) == FTQ_OK && ew_ok != nullptr,
                  "E2M1 FROM_SECTIONS dispatched on all GPU backends");
            ftq_weight_destroy(ew_ok);

            /* 3. Device blob with host_hdr64 E2M1 -> OK */
            ftq_weight_bind_desc bbd{};
            ftq_weight_bind_desc_init(&bbd);
            bbd.blob = ftq_buf_slice(0x1000u, 0u, cwr);
            bbd.host_hdr64 = cblob.data();
            ew_ok = nullptr;
            CHECK(ftq_weight_bind(mctx, &bbd, &ew_ok) == FTQ_OK && ew_ok != nullptr,
                  "E2M1 device blob host_hdr64 dispatched on all GPU backends");
            ftq_weight_destroy(ew_ok);

            /* 4. Static MoE table with E2M1 host_headers64 and cls -> OK */
            ftq_moe_class_desc ecls{};
            CHECK(ftq_moe_class_desc_from_header(cblob.data(), &ecls) == FTQ_OK, "E2M1 moe_class_desc_from_header");
            ftq_moe_part_desc pd{};
            ftq_moe_part_desc_init(&pd);
            pd.base = ftq_buf_slice(0x1000u, 0u, cwr);
            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = 1u;
            td.n_parts = 1u;
            td.parts = &pd;
            td.host_headers64 = cblob.data();
            ftq_moe_table *btbl = nullptr;
            CHECK(ftq_moe_table_create(mctx, &td, &btbl) == FTQ_OK && btbl != nullptr,
                  "E2M1 static MoE host_headers64 dispatched on all GPU backends");
            ftq_moe_table_destroy(btbl);
            btbl = nullptr;
            td.host_headers64 = nullptr;
            pd.cls = ecls;
            CHECK(ftq_moe_table_create(mctx, &td, &btbl) == FTQ_OK && btbl != nullptr,
                  "E2M1 MoE part cls dispatched on all GPU backends");
            ftq_moe_table_destroy(btbl);

            /* 5. Dynamic MoE update_slot with E2M1 hdr64 -> OK */
            pd.cls = ecls;
            ftq_buf chunk = ftq_buf_slice(0x4000u, 0u, 65536u);
            td.mode = FTQ_MOE_TABLE_DYNAMIC;
            td.n_chunks = 1u;
            td.chunks = &chunk;
            btbl = nullptr;
            CHECK(ftq_moe_table_create(mctx, &td, &btbl) == FTQ_OK && btbl != nullptr, "E2M1 dyn MoE create");
            ftq_slot_part_span sp{};
            ftq_slot_part_span_init(&sp);
            sp.chunk_index = 0u;
            sp.max_blob_bytes = cwr;
            sp.hdr64 = cblob.data();
            CHECK(ftq_moe_table_update_slot(btbl, 0u, 1u, &sp, 1u, nullptr) == FTQ_OK,
                  "E2M1 dyn MoE update_slot dispatched on all GPU backends");
            ftq_moe_table_destroy(btbl);

            /* 6. op_check(MOE_GROUPED) & ftq_moe_grouped with E2M1 weight_class -> OK */
            ftq_moe_grouped_op gop{};
            ftq_moe_grouped_op_init(&gop);
            gop.weight_class = ecls;
            ftq_op_check_arg oarg{};
            ftq_op_check_arg_init(&oarg, FTQ_OP_MOE_GROUPED);
            oarg.op_desc = &gop;
            ftq_op_requirements oreq{};
            ftq_op_requirements_init(&oreq);
            CHECK(ftq_op_check(mctx, &oarg, &oreq) == FTQ_OK && oreq.supported == 1u,
                  "E2M1 op_check(MOE_GROUPED) dispatched on all GPU backends");
            ftq_cmd gcmd{};
            ftq_cmd_init(&gcmd, bk);
            CHECK(ftq_moe_grouped(mctx, &gcmd, &gop) == FTQ_OK,
                  "E2M1 ftq_moe_grouped dispatched on all GPU backends");

            ftq_ctx_destroy(mctx);
        }
    }

    ftq_moe_table_destroy(mtbl);
    ftq_weight_destroy(w_rb);
    ftq_ctx_destroy(ctx);

    /* Part 2 default LUT ladder: ftq_default_lut_kind_for / ftq_format_init / ftq_format_set_flags / ftq_moe_class_desc_init */
    {
        CHECK(FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3 == 19u && FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3 == 0u &&
              FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 == 44u,
              "Part 2 cutoff constants match empirically validated ladder");
        CHECK(ftq_default_lut_kind_for(0u, 8u) == FTQ_LUT_E2M1_1024, "unrot 1.0 bpw -> E2M1_1024");
        CHECK(ftq_default_lut_kind_for(0u, 19u) == FTQ_LUT_E2M1_1024, "unrot 2.375 bpw -> E2M1_1024");
        CHECK(ftq_default_lut_kind_for(FTQ_FLAG_ROW_TILE, 19u) == FTQ_LUT_E2M1_1024, "row_tile 2.375 bpw -> E2M1_1024");
        CHECK(ftq_default_lut_kind_for(0u, 20u) == FTQ_LUT_INT8_1024, "unrot 2.500 bpw -> INT8_1024");
        CHECK(ftq_default_lut_kind_for(0u, 43u) == FTQ_LUT_INT8_1024, "unrot 5.375 bpw -> INT8_1024");
        CHECK(ftq_default_lut_kind_for(0u, 44u) == FTQ_LUT_FP16_1024, "unrot 5.500 bpw -> FP16_1024");
        CHECK(ftq_default_lut_kind_for(FTQ_FLAG_ROT_IN_128, 16u) == FTQ_LUT_INT8_1024, "rot_in 2.0 bpw -> INT8_1024");
        CHECK(ftq_default_lut_kind_for(FTQ_FLAG_ROT_OUT_128, 16u) == FTQ_LUT_INT8_1024, "rot_out 2.0 bpw -> INT8_1024");
        CHECK(ftq_default_lut_kind_for(FTQ_FLAG_ROT_BOTH_128, 16u) == FTQ_LUT_INT8_1024, "rot_both 2.0 bpw -> INT8_1024");
        CHECK(ftq_default_lut_kind_for(FTQ_FLAG_ROT_BOTH_128, 44u) == FTQ_LUT_FP16_1024, "rot_both 5.5 bpw -> FP16_1024");
        CHECK(ftq_default_lut_kind(19u) == FTQ_LUT_E2M1_1024 && ftq_default_lut_kind(20u) == FTQ_LUT_INT8_1024,
              "ftq_default_lut_kind matches unrotated cutoff");

        ftq_format f{};
        ftq_format_init(&f, 128u, 128u, 19u);
        CHECK(f.lut_kind == FTQ_LUT_E2M1_1024 && f.lut_id == FTQ_LUT_ID_E2M1_P1_UNROT && f.lut_version == FTQ_LUT_VER_V1,
              "ftq_format_init(19) sets E2M1_1024 + P1_UNROT");
        ftq_format_set_flags(&f, FTQ_FLAG_ROT_BOTH_128);
        CHECK(f.lut_kind == FTQ_LUT_INT8_1024 && f.lut_id == FTQ_LUT_ID_GAUSS_FIB && f.lut_version == FTQ_LUT_VER_V1,
              "ftq_format_set_flags(ROT_BOTH) switches default LUT to INT8_1024 + GAUSS_FIB");
        ftq_format_set_flags(&f, 0u);
        CHECK(f.lut_kind == FTQ_LUT_E2M1_1024 && f.lut_id == FTQ_LUT_ID_E2M1_P1_UNROT,
              "ftq_format_set_flags(0) switches default LUT back to E2M1_1024 + P1_UNROT");
        ftq_format_set_flags(&f, FTQ_FLAG_CUSTOM_LUT);
        CHECK(f.lut_kind == FTQ_LUT_E2M1_1024 && f.lut_id == FTQ_LUT_ID_CUSTOM && f.lut_version == FTQ_LUT_VER_CUSTOM,
              "ftq_format_set_flags(CUSTOM_LUT) sets CUSTOM lut_id/version");
        ftq_format_set_flags(&f, FTQ_FLAG_ROT_BOTH_128);
        CHECK(f.lut_kind == FTQ_LUT_INT8_1024 && f.lut_id == FTQ_LUT_ID_GAUSS_FIB && f.lut_version == FTQ_LUT_VER_V1,
              "clearing CUSTOM_LUT restores default LUT for new flags");

        /* Explicit override must be preserved across ftq_format_set_flags. */
        ftq_format f_exp{};
        ftq_format_init(&f_exp, 128u, 128u, 16u);
        ftq_format_set_lut_kind(&f_exp, FTQ_LUT_INT8_1024);
        ftq_format_set_flags(&f_exp, FTQ_FLAG_ROT_BOTH_128);
        CHECK(f_exp.lut_kind == FTQ_LUT_INT8_1024 && f_exp.lut_id == FTQ_LUT_ID_GAUSS_FIB,
              "explicit INT8_1024 override preserved across set_flags");

        ftq_moe_class_desc mdesc{};
        ftq_moe_class_desc_init(&mdesc);
        CHECK(mdesc.rate_q3 == FTQ_BPW_4_000 && mdesc.lut_kind == FTQ_LUT_INT8_1024 &&
              mdesc.lut_id == FTQ_LUT_ID_GAUSS_FIB && mdesc.lut_version == FTQ_LUT_VER_V1,
              "ftq_moe_class_desc_init stays consistent with default ladder");

        /* C++ encode_f32 respects (flags, rate_q3) default ladder when lut_kind==FTQ_LUT_DEFAULT. */
        std::vector<float> W128(128u * 128u, 0.25f);
        auto e_u = ftq::encode_f32(W128.data(), 128u, 128u, 19u, 0u, FTQ_QUALITY_FAST);
        auto e_r = ftq::encode_f32(W128.data(), 128u, 128u, 16u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST);
        auto e_h = ftq::encode_f32(W128.data(), 128u, 128u, 20u, 0u, FTQ_QUALITY_FAST);
        CHECK(e_u.fmt.lut_kind == FTQ_LUT_E2M1_1024 && e_u.fmt.lut_id == FTQ_LUT_ID_E2M1_P1_UNROT,
              "C++ encode_f32 unrot 19 -> E2M1_1024 + P1_UNROT");
        CHECK(e_r.fmt.lut_kind == FTQ_LUT_INT8_1024 && e_r.fmt.lut_id == FTQ_LUT_ID_GAUSS_FIB,
              "C++ encode_f32 rot_both 16 -> INT8_1024 + GAUSS_FIB");
        CHECK(e_h.fmt.lut_kind == FTQ_LUT_INT8_1024 && e_h.fmt.lut_id == FTQ_LUT_ID_GAUSS_FIB,
              "C++ encode_f32 unrot 20 -> INT8_1024 + GAUSS_FIB");
    }

    std::printf("[PASS] test_wire_format\n");
    return 0;
}
