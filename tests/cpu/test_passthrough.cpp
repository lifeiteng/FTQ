// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include "ftq/ftq.hpp"
#include "../../src/core/ftq_internal.hpp"
#include "../../src/core/ftq_passthrough.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(cond, msg) do {                                                 \
    if (!(cond)) {                                                            \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);      \
        return 1;                                                             \
    }                                                                         \
} while (0)

namespace {

using namespace ftq_internal;

static inline uint32_t f32_bits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static inline float bits_f32(uint32_t b) {
    float v = 0.0f;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

static float ref_e4m3fn(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 0x0Fu && m == 0x07u) return 0.0f;
    double val = 0.0;
    if (e == 0u) val = std::ldexp((double)m, -9);
    else val = std::ldexp(1.0 + (double)m / 8.0, (int)e - 7);
    float f = (float)val;
    return s ? -f : f;
}

static float ref_e8m0(uint8_t e) {
    if (e == 0u) return bits_f32(0x00400000u);
    if (e == 0xFFu) return 0.0f;
    return bits_f32(uint32_t(e) << 23);
}

static float rel_l2(const std::vector<float> &got, const std::vector<float> &ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
    }
    return (float)(std::sqrt(num) / std::sqrt(den + 1e-30));
}

struct OwnedBlob {
    std::vector<uint8_t> bytes;
    ftq_format fmt{};
};

static OwnedBlob make_pt_blob(const ftq_format &fmt,
                              const std::vector<uint8_t> &payload,
                              const std::vector<uint8_t> &scales) {
    ftq_section_spans sp{};
    sp.payload = payload.data();
    sp.payload_bytes = payload.size();
    sp.scales = scales.data();
    sp.scales_bytes = scales.size();
    ftq_tensor t{};
    ftq_status st = ftq_tensor_from_sections(&fmt, &sp, &t);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "make_pt_blob: ftq_tensor_from_sections failed: %d\n", st);
        std::abort();
    }
    uint64_t sz = 0u;
    st = ftq_blob_size(&t, &sz);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "make_pt_blob: ftq_blob_size failed: %d\n", st);
        std::abort();
    }
    OwnedBlob out;
    out.fmt = fmt;
    out.bytes.resize((size_t)sz, 0u);
    uint64_t wr = 0u;
    st = ftq_blob_write(&t, out.bytes.data(), sz, &wr);
    if (st != FTQ_OK || wr != sz) {
        std::fprintf(stderr, "make_pt_blob: ftq_blob_write failed: %d\n", st);
        std::abort();
    }
    return out;
}

static OwnedBlob make_pt_blob_raw_crc(const ftq_format &fmt,
                                      const std::vector<uint8_t> &payload,
                                      const std::vector<uint8_t> &scales) {
    /* Build a valid-CRC FTQ1 blob WITHOUT running scale/payload validation,
     * so we can test untrusted-blob tiering on corrupt content. */
    ftq_buffer_sizes bsz{};
    if (compute_section_sizes(fmt, nullptr, &bsz) != FTQ_OK) std::abort();
    auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
    const uint64_t pl_off = 64u;
    const uint64_t sc_off = align16(pl_off + bsz.payload_bytes);
    const uint64_t total = align16(sc_off + bsz.scales_bytes);
    OwnedBlob out;
    out.fmt = fmt;
    out.bytes.assign((size_t)total, 0u);
    uint8_t *h = out.bytes.data();
    store_le32(h + 0, FTQ_MAGIC_U32);
    store_le32(h + 4, FTQ_FORMAT_VERSION);
    store_le32(h + 8, fmt.struct_size);
    store_le32(h + 12, fmt.abi_version);
    store_le32(h + 16, fmt.rows);
    store_le32(h + 20, fmt.cols);
    store_le32(h + 24, fmt.flags);
    store_le16(h + 28, fmt.rate_q3);
    h[30] = fmt.lut_kind;
    h[31] = fmt.scale_kind;
    uint32_t fd_bits = 0u;
    std::memcpy(&fd_bits, &fmt.fine_delta, 4);
    store_le32(h + 32, fd_bits);
    store_le16(h + 36, fmt.lut_id);
    store_le16(h + 38, fmt.lut_version);
    store_le64(h + 40, bsz.payload_bytes);
    store_le64(h + 48, bsz.scales_bytes);
    store_le32(h + 60, 0u);
    std::memcpy(out.bytes.data() + pl_off, payload.data(), payload.size());
    std::memcpy(out.bytes.data() + sc_off, scales.data(), scales.size());
    const uint32_t crc = crc32_update(0u, out.bytes.data(), (size_t)total);
    store_le32(h + 56, crc);
    return out;
}

static OwnedBlob make_trellis_blob(uint32_t rows, uint32_t cols, uint16_t rate_q3) {
    ftq_format fmt{};
    ftq_format_init(&fmt, rows, cols, rate_q3);
    std::vector<float> src((size_t)rows * cols);
    for (size_t i = 0; i < src.size(); ++i) src[i] = 0.05f * std::sin((float)i * 0.37f);
    ftq_buffer_sizes bsz{};
    if (ftq_encode_sizes(&fmt, nullptr, &bsz) != FTQ_OK) std::abort();
    std::vector<uint8_t> pl(bsz.payload_bytes, 0u);
    std::vector<uint8_t> sc(bsz.scales_bytes, 0u);
    ftq_encode_out eo{};
    eo.payload = pl.data(); eo.payload_cap = pl.size();
    eo.scales = sc.data(); eo.scales_cap = sc.size();
    if (ftq_encode_f32(&fmt, nullptr, src.data(), (ptrdiff_t)((size_t)cols * sizeof(float)), &eo, nullptr) != FTQ_OK) {
        std::abort();
    }
    ftq_section_spans sp{};
    sp.payload = pl.data(); sp.payload_bytes = eo.payload_bytes;
    sp.scales = sc.data(); sp.scales_bytes = eo.scales_bytes;
    sp.lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
    sp.lut_bytes = bsz.lut_bytes;
    ftq_tensor t{};
    if (ftq_tensor_from_sections(&fmt, &sp, &t) != FTQ_OK) std::abort();
    uint64_t sz = 0u;
    if (ftq_blob_size(&t, &sz) != FTQ_OK) std::abort();
    OwnedBlob out;
    out.fmt = fmt;
    out.bytes.resize((size_t)sz, 0u);
    uint64_t wr = 0u;
    if (ftq_blob_write(&t, out.bytes.data(), sz, &wr) != FTQ_OK || wr != sz) std::abort();
    return out;
}

static float ref_e2m1(uint8_t n) {
    static const uint32_t kBits[16] = {
        0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
        0x80000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u,
        0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u,
    };
    return bits_f32(kBits[n & 0x0Fu]);
}

static int test_golden_tables(ftq_ctx *ctx) {
    /* All 256 E4M3FN bytes via total decode table (scale=1.0 via E8M0=127, nocrc bind) */
    {
        ftq_format f8{};
        ftq_format_init_mxfp8(&f8, 1u, 256u);
        std::vector<uint8_t> pl(256u);
        for (uint32_t i = 0u; i < 256u; ++i) pl[i] = (uint8_t)i;
        std::vector<uint8_t> sc(8u, 127u);
        OwnedBlob blob = make_pt_blob_raw_crc(f8, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind all-256 E4M3FN");
        std::vector<float> dec32(256u, -1.0f);
        std::vector<uint16_t> dec16(256u, 0xFFFFu);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F32;
        dop.dst = ftq_buf_ptr(dec32.data(), dec32.size() * 4u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "decode all-256 E4M3FN F32");
        dop.dst_dtype = FTQ_DTYPE_F16;
        dop.dst = ftq_buf_ptr(dec16.data(), dec16.size() * 2u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "decode all-256 E4M3FN F16");
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint8_t b = (uint8_t)i;
            const float ref = ref_e4m3fn(b);
            CHECK(f32_bits(dec32[i]) == f32_bits(ref), "E4M3FN F32 bit mismatch");
            if (b == 0x7Fu || b == 0xFFu) {
                CHECK(f32_bits(dec32[i]) == 0u, "E4M3FN NaN must map to +0.0f");
                CHECK(dec16[i] == 0u, "E4M3FN NaN must map to +0.0h");
            } else {
                CHECK(dec16[i] == fp32_to_fp16(ref), "E4M3FN F16 0-ULP mismatch");
                CHECK(f32_bits(fp16_to_fp32(dec16[i])) == f32_bits(ref), "E4M3FN F16->F32 exact round-trip");
            }
        }
        ftq_weight_destroy(w);
    }

    /* All 256 E8M0 bytes (256 rows x 32 cols with weight=1.0 -> E2M1=0x22) */
    {
        ftq_format f4{};
        ftq_format_init_mxfp4(&f4, 256u, 32u);
        std::vector<uint8_t> pl(256u * 16u, 0x22u); /* +1.0 everywhere */
        std::vector<uint8_t> sc(256u);
        for (uint32_t e = 0u; e < 256u; ++e) sc[e] = (uint8_t)e;
        /* E8M0=0xFF fails nocrc scale validation, so check 0..254 via decode and 255 via CORRUPT. */
        sc[255] = 127u;
        OwnedBlob blob = make_pt_blob(f4, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_VERIFY_CRC, &w) == FTQ_OK, "bind E8M0 0..254");
        std::vector<float> dec(256u * 32u, -1.0f);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst = ftq_buf_ptr(dec.data(), dec.size() * 4u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "decode E8M0 0..254");
        CHECK(f32_bits(dec[0]) == 0x00400000u, "E8M0 0x00 must be 2^-127 (0x00400000)");
        for (uint32_t e = 0u; e < 255u; ++e) {
            CHECK(f32_bits(dec[e * 32u]) == f32_bits(ref_e8m0((uint8_t)e)), "E8M0 bit mismatch");
        }
        ftq_weight_destroy(w);
    }

    /* All 16 E2M1 nibbles (even = low nibble, odd = high nibble) */
    {
        ftq_format f4{};
        ftq_format_init_mxfp4(&f4, 1u, 32u);
        std::vector<uint8_t> pl(16u, 0u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            pl[i] = (uint8_t)((2u * i) | ((2u * i + 1u) << 4));
        }
        std::vector<uint8_t> sc = { 127u };
        OwnedBlob blob = make_pt_blob(f4, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_VERIFY_CRC, &w) == FTQ_OK, "bind all-16 E2M1");
        std::vector<float> dec(32u, 0.0f);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst = ftq_buf_ptr(dec.data(), dec.size() * 4u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "decode all-16 E2M1");
        for (uint32_t n = 0u; n < 16u; ++n) {
            CHECK(f32_bits(dec[n]) == f32_bits(ref_e2m1((uint8_t)n)), "E2M1 bit mismatch");
        }
        ftq_weight_destroy(w);
    }
    return 0;
}

static int test_nvfp4_modes_and_wire_validation(ftq_ctx *ctx) {
    /* Exact F32 bit round-trip for 0x3FC8F5C3 */
    const float g = bits_f32(0x3FC8F5C3u);
    ftq_format fmul{}, fdiv{};
    ftq_format_init_nvfp4_mul(&fmul, 2u, 32u, g);
    ftq_format_init_nvfp4_div(&fdiv, 2u, 32u, g);
    CHECK(ftq_format_validate(&fmul) == FTQ_OK, "NVFP4_MUL valid");
    CHECK(ftq_format_validate(&fdiv) == FTQ_OK, "NVFP4_DIV valid");

    std::vector<uint8_t> pl(32u);
    for (size_t i = 0; i < pl.size(); ++i) pl[i] = (uint8_t)(((i * 5u + 3u) & 0x0Fu) | (((i * 7u + 1u) & 0x0Fu) << 4));
    std::vector<uint8_t> sc = { 0x38u, 0x40u, 0x20u, 0x7Eu };

    OwnedBlob bmul = make_pt_blob(fmul, pl, sc);
    OwnedBlob bdiv = make_pt_blob(fdiv, pl, sc);

    /* Default parse_blob_header_bounded must reject PT (fail-closed) */
    ftq_blob_layout lay{};
    CHECK(parse_blob_header_bounded(bmul.bytes.data(), bmul.bytes.size(), &lay) == FTQ_ERROR_UNSUPPORTED,
          "default internal parse_blob_header_bounded must reject PT");
    CHECK(parse_blob_header_bounded(bmul.bytes.data(), bmul.bytes.size(), &lay, true) == FTQ_OK,
          "allow_passthrough=true must accept PT");

    ftq_tensor tmul{}, tdiv{};
    CHECK(ftq_blob_read(bmul.bytes.data(), bmul.bytes.size(), &tmul) == FTQ_OK, "blob_read MUL");
    CHECK(ftq_blob_read(bdiv.bytes.data(), bdiv.bytes.size(), &tdiv) == FTQ_OK, "blob_read DIV");
    CHECK(f32_bits(ftq_format_pt_global_scale(&tmul.fmt)) == 0x3FC8F5C3u, "MUL global_scale bits exact");
    CHECK(f32_bits(ftq_format_pt_global_scale(&tdiv.fmt)) == 0x3FC8F5C3u, "DIV global_scale bits exact");
    CHECK(tmul.lut == nullptr && tmul.signs_in == nullptr && tmul.signs_out == nullptr && tmul.row_meta == nullptr,
          "PT tensor aux pointers must be NULL");

    /* Verify strict left-to-right Layer-2 decode */
    ftq_weight *wmul = nullptr, *wdiv = nullptr;
    CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bmul.bytes.data(), bmul.bytes.size()), nullptr, 1u, FTQ_BIND_VERIFY_CRC, &wmul) == FTQ_OK, "bind MUL");
    CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bdiv.bytes.data(), bdiv.bytes.size()), nullptr, 1u, FTQ_BIND_VERIFY_CRC, &wdiv) == FTQ_OK, "bind DIV");

    std::vector<float> dmul(64u), ddiv(64u);
    ftq_decode_op dop{};
    ftq_decode_op_init(&dop);
    dop.dst = ftq_buf_ptr(dmul.data(), dmul.size() * 4u);
    CHECK(ftq_decode(ctx, nullptr, wmul, &dop) == FTQ_OK, "decode MUL");
    dop.dst = ftq_buf_ptr(ddiv.data(), ddiv.size() * 4u);
    CHECK(ftq_decode(ctx, nullptr, wdiv, &dop) == FTQ_OK, "decode DIV");

    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            uint8_t byte = pl[r * 16u + (c >> 1)];
            uint8_t nib = (c & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
            uint8_t sb = sc[r * 2u + (c >> 4)];
            float ref_m = (ref_e2m1(nib) * ref_e4m3fn(sb)) * g;
            float ref_d = (ref_e2m1(nib) * ref_e4m3fn(sb)) / g;
            CHECK(f32_bits(dmul[r * 32u + c]) == f32_bits(ref_m), "NVFP4_MUL decode bit-exact");
            CHECK(f32_bits(ddiv[r * 32u + c]) == f32_bits(ref_d), "NVFP4_DIV decode bit-exact");
        }
    }
    ftq_weight_destroy(wmul);
    ftq_weight_destroy(wdiv);

    /* g = 2^-129 is wire-valid with pt_fp16_safe == false */
    const float tiny_g = bits_f32(0x00100000u); /* 2^-129 subnormal F32 */
    ftq_format f_tiny{};
    ftq_format_init_nvfp4_div(&f_tiny, 1u, 16u, tiny_g);
    CHECK(ftq_format_validate(&f_tiny) == FTQ_OK, "g=2^-129 must be wire-valid");
    OwnedBlob b_tiny = make_pt_blob(f_tiny, std::vector<uint8_t>(8u, 0x22u), std::vector<uint8_t>{ 0x7Eu });
    ftq_weight *w_tiny = nullptr;
    CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(b_tiny.bytes.data(), b_tiny.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w_tiny) == FTQ_OK, "bind g=2^-129");
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    CHECK(ftq_weight_get_info(w_tiny, &wi) == FTQ_OK, "get_info g=2^-129");
    CHECK((wi.caps & FTQ_WEIGHT_CAP_PASSTHROUGH) != 0u, "PT cap set");
    CHECK((wi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u, "g=2^-129 must have pt_fp16_safe=false");
    ftq_weight_destroy(w_tiny);

    /* Invalid fine_delta values */
    const uint32_t bad_fds[] = { 0x00000000u, 0x80000000u, 0xBF800000u, 0x7F800000u, 0x7FC00000u };
    for (uint32_t bf : bad_fds) {
        ftq_format bad{};
        ftq_format_init_nvfp4_mul(&bad, 2u, 16u, bits_f32(bf));
        CHECK(ftq_format_validate(&bad) == FTQ_ERROR_INVALID_ARG, "bad fine_delta must fail validation");
    }

    /* Mixing trellis flags with FTQ_FLAG_PASSTHROUGH */
    const uint32_t trellis_flags[] = { FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_VAR_RATE, FTQ_FLAG_CUSTOM_LUT, FTQ_FLAG_ROW_TILE };
    for (uint32_t tf : trellis_flags) {
        ftq_format bad{};
        ftq_format_init_mxfp4(&bad, 2u, 32u);
        bad.flags |= tf;
        CHECK(ftq_format_validate(&bad) != FTQ_OK, "mixing trellis flag with PT must fail");
    }

    /* Non-zero fine_delta on MXFP4/FP8 must fail */
    ftq_format bad_mx{};
    ftq_format_init_mxfp4(&bad_mx, 2u, 32u);
    bad_mx.fine_delta = 1.0f;
    CHECK(ftq_format_validate(&bad_mx) != FTQ_OK, "MXFP4 non-zero fine_delta must fail");

    /* lut != NULL must be rejected under PT */
    ftq_format good_mx{};
    ftq_format_init_mxfp4(&good_mx, 1u, 32u);
    std::vector<uint8_t> mx_pl(16u, 0u), mx_sc(1u, 127u);
    uint8_t dummy_lut[4] = { 0, 0, 0, 0 };
    ftq_section_spans sp{};
    sp.payload = mx_pl.data(); sp.payload_bytes = mx_pl.size();
    sp.scales = mx_sc.data(); sp.scales_bytes = mx_sc.size();
    sp.lut = dummy_lut; sp.lut_bytes = 4u;
    ftq_tensor tmp_t{};
    CHECK(ftq_tensor_from_sections(&good_mx, &sp, &tmp_t) != FTQ_OK, "lut != NULL must be rejected for PT");

    /* Overflow / invalid shapes rejected cleanly */
    ftq_format ov{};
    ftq_format_init_fp8(&ov, 0xFFFFFFFFu, 0xFFFFFFFFu, FTQ_SCALE_FP32, 128u, 128u);
    ftq_buffer_sizes bsz{};
    /* 0xFFFFFFFF^2 fits in uint64_t on 64-bit, but 64 + align16(payload) + align16(scales) overflows uint64_t. */
    CHECK(ftq_encode_sizes(&ov, nullptr, &bsz) == FTQ_OK, "64-bit payload size check");
    ftq_tensor ov_t{};
    ov_t.fmt = ov;
    ov_t.payload = mx_pl.data(); ov_t.payload_bytes = bsz.payload_bytes;
    ov_t.scales = mx_sc.data(); ov_t.scales_bytes = bsz.scales_bytes;
    uint64_t ov_blob_sz = 0u;
    CHECK(ftq_blob_size(&ov_t, &ov_blob_sz) != FTQ_OK, "overflow ftq_blob_size must fail");
    ftq_format bad_shape{};
    ftq_format_init_mxfp4(&bad_shape, 4u, 31u); /* odd cols for FP4 */
    CHECK(ftq_encode_sizes(&bad_shape, nullptr, &bsz) != FTQ_OK, "odd FP4 cols must fail");
    CHECK(ftq_encode_sizes_upper_bound(&bad_shape, &bsz) != FTQ_OK, "odd FP4 cols upper_bound must fail");

    /* Encode & workspace(ENCODE) rejected */
    size_t wb = 0u, wa = 0u;
    CHECK(ftq_workspace_size(FTQ_OP_ENCODE, &good_mx, nullptr, 1u, &wb, &wa) == FTQ_ERROR_UNSUPPORTED,
          "workspace(ENCODE) must reject PT");
    CHECK(ftq_workspace_size(FTQ_OP_DECODE, &good_mx, nullptr, 1u, &wb, &wa) == FTQ_OK,
          "workspace(DECODE) must accept PT");
    std::vector<float> dummy_src(32u, 0.0f);
    ftq_encode_out eo{};
    CHECK(ftq_encode_f32(&good_mx, nullptr, dummy_src.data(), 128, &eo, nullptr) == FTQ_ERROR_UNSUPPORTED,
          "ftq_encode_f32 must reject PT");
    return 0;
}

static int test_layer6_decode_i8(ftq_ctx *ctx) {
    /* MXFP4 exact-I8 for e_max in {0, 1, 252, 253, 254} with finite Layer-2 payloads */
    const uint8_t emaxs[] = { 0u, 1u, 252u, 253u, 254u };
    for (uint8_t emax : emaxs) {
        ftq_format fmt{};
        ftq_format_init_mxfp4(&fmt, 1u, 64u);
        /* Choose payloads whose Layer-2 F32 values remain finite at e_max. */
        const uint8_t b0_byte = (emax <= 252u) ? 0xF7u : ((emax == 253u) ? 0xB3u : 0xA2u);
        const int8_t exp_b0 = (emax <= 252u) ? 96 : ((emax == 253u) ? 24 : 16);
        const uint8_t b1_byte = (emax <= 252u) ? 0xE6u : 0xA2u;
        const int8_t base_b1 = (emax <= 252u) ? 64 : 16;
        std::vector<uint8_t> pl(32u, 0u);
        for (size_t i = 0; i < 16u; ++i) pl[i] = b0_byte;
        for (size_t i = 16u; i < 32u; ++i) pl[i] = b1_byte;
        uint8_t s1 = (emax > 0u) ? (uint8_t)(emax - 1u) : 0u;
        std::vector<uint8_t> sc = { emax, s1 };
        OwnedBlob blob = make_pt_blob(fmt, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind MXFP4 exact-I8");

        /* LOGICAL domain must be rejected for I8 */
        std::vector<int8_t> q(64u);
        float row_sc = -1.0f;
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_LOGICAL;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(&row_sc, sizeof(float));
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_ERROR_UNSUPPORTED, "I8 LOGICAL must fail");

        /* KEEP_ROTATED / PADDED flags must be rejected */
        dop.domain = FTQ_DOMAIN_STORED;
        dop.flags = FTQ_DECODE_KEEP_ROTATED;
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_ERROR_UNSUPPORTED, "PT KEEP_ROTATED must fail");
        dop.flags = FTQ_DECODE_PADDED;
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_ERROR_UNSUPPORTED, "PT PADDED must fail");

        /* Valid STORED I8 decode */
        dop.flags = 0u;
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "MXFP4 exact-I8 STORED decode");
        const uint32_t exp_sc_bits = (emax == 0u) ? 0x00040000u : f32_bits((float)std::ldexp(1.0, (int)emax - 131));
        CHECK(f32_bits(row_sc) == exp_sc_bits, "MXFP4 exact-I8 scale bits");
        CHECK(q[0] == exp_b0 && q[1] == -exp_b0, "MXFP4 exact-I8 block 0 values");
        const int8_t exp_b1 = (emax > 0u) ? (int8_t)(base_b1 >> 1) : base_b1;
        CHECK(q[32] == exp_b1 && q[33] == -exp_b1, "MXFP4 exact-I8 block 1 values");

        ftq_op_check_arg carg{};
        ftq_op_check_arg_init(&carg, FTQ_OP_DECODE);
        carg.weight = w;
        carg.op_desc = &dop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK && req.supported == 1u, "op_check exact-I8 supported");
        ftq_weight_destroy(w);
    }

    /* Exact-grid MXFP4 with Layer-2 +-Inf (e_max=254, 0xF7 = +-6 * 2^127 = +-Inf) must reject */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp4(&fmt, 1u, 64u);
        std::vector<uint8_t> pl(32u, 0xF7u);
        std::vector<uint8_t> sc = { 254u, 254u };
        OwnedBlob blob = make_pt_blob(fmt, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind MXFP4 exact-grid Inf");
        std::vector<int8_t> q(64u);
        float row_sc = 0.0f;
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(&row_sc, sizeof(float));
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_ERROR_UNSUPPORTED, "exact-grid Layer-2 Inf MXFP4 decode(I8) must reject");
        ftq_op_check_arg carg{};
        ftq_op_check_arg_init(&carg, FTQ_OP_DECODE);
        carg.weight = w;
        carg.op_desc = &dop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK && req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "op_check must reject exact-grid Layer-2 Inf decode(I8)");
        ftq_weight_destroy(w);
    }

    /* Non-exact MXFP4 with Layer-2 +-Inf (e_max=254, code=6.0 -> +Inf; block 1 has d=8 > 6 so non-exact) */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp4(&fmt, 1u, 64u);
        std::vector<uint8_t> pl(32u, 0x77u);
        std::vector<uint8_t> sc = { 254u, 240u }; /* d=14 > 6 -> non-exact, block 0 overflows to +Inf */
        OwnedBlob blob = make_pt_blob(fmt, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind MXFP4 Inf");
        std::vector<int8_t> q(64u);
        float row_sc = 0.0f;
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(&row_sc, sizeof(float));
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_ERROR_UNSUPPORTED, "Layer-2 Inf MXFP4 decode(I8) must reject");
        ftq_op_check_arg carg{};
        ftq_op_check_arg_init(&carg, FTQ_OP_DECODE);
        carg.weight = w;
        carg.op_desc = &dop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK && req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
              "op_check must reject Layer-2 Inf decode(I8)");
        ftq_weight_destroy(w);
    }

    /* Tiny-amax (2^-149): FP8 payload 0x01 (+2^-9) and 0x81 (-2^-9), scale = 2^-140 -> amax = 2^-149 */
    {
        ftq_format fmt{};
        ftq_format_init_fp8(&fmt, 1u, 4u, FTQ_SCALE_FP32, 0u, 0u);
        std::vector<uint8_t> pl = { 0x01u, 0x81u, 0x00u, 0x02u }; /* 2^-9, -2^-9, 0, 2*2^-9 */
        const float sc_f = (float)std::ldexp(1.0, -140);
        std::vector<uint8_t> sc(4u);
        std::memcpy(sc.data(), &sc_f, 4u);
        OwnedBlob blob = make_pt_blob(fmt, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind tiny-amax");
        std::vector<int8_t> q(4u);
        float row_sc = 0.0f;
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(&row_sc, sizeof(float));
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "tiny-amax decode(I8)");
        CHECK(f32_bits(row_sc) == 0x00000001u, "tiny-amax scale must be 0x00000001u");
        CHECK(q[0] == 1 && q[1] == -1 && q[2] == 0 && q[3] == 2, "tiny-amax exact significand extraction");
        ftq_weight_destroy(w);
    }

    /* All-zero row */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp8(&fmt, 1u, 32u);
        OwnedBlob blob = make_pt_blob(fmt, std::vector<uint8_t>(32u, 0u), std::vector<uint8_t>{ 127u });
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind zero row");
        std::vector<int8_t> q(32u, 5);
        float row_sc = 1.0f;
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(&row_sc, sizeof(float));
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "zero row decode(I8)");
        CHECK(f32_bits(row_sc) == 0u, "zero row scale == 0");
        for (int8_t v : q) CHECK(v == 0, "zero row q == 0");
        ftq_weight_destroy(w);
    }

    /* FP8 Layer-2 Inf (e=254 -> 2^127, payload 0x7E = 448.0 -> Inf) */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp8(&fmt, 1u, 32u);
        OwnedBlob blob = make_pt_blob(fmt, std::vector<uint8_t>(32u, 0x7Eu), std::vector<uint8_t>{ 254u });
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind FP8 Inf");
        std::vector<int8_t> q(32u);
        float row_sc = 0.0f;
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(&row_sc, sizeof(float));
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_ERROR_UNSUPPORTED, "FP8 Layer-2 Inf decode(I8) must reject");
        ftq_weight_destroy(w);
    }
    return 0;
}

static int test_untrusted_blob_tiering(ftq_ctx *ctx) {
    /* 1. MXFP4 E8M0 0xFF scale */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp4(&fmt, 1u, 32u);
        OwnedBlob bad = make_pt_blob_raw_crc(fmt, std::vector<uint8_t>(16u, 0x22u), std::vector<uint8_t>{ 0xFFu });
        ftq_reader rd{};
        ftq_reader_init_mem(&rd, bad.bytes.data(), bad.bytes.size());
        ftq_blob_layout lay{};
        uint8_t hdr64[64]{};
        CHECK(ftq_inspect_blob(&rd, 0u, FTQ_INSPECT_VERIFY_CRC, &lay, hdr64) == FTQ_OK, "E8M0 0xFF valid CRC");
        ftq_tensor tv{};
        CHECK(ftq_blob_read(bad.bytes.data(), bad.bytes.size(), &tv) == FTQ_ERROR_CORRUPT, "E8M0 0xFF blob_read");
        CHECK(ftq_blob_read_nocrc(bad.bytes.data(), bad.bytes.size(), &tv) == FTQ_ERROR_CORRUPT, "E8M0 0xFF nocrc");
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bad.bytes.data(), bad.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_ERROR_CORRUPT, "E8M0 0xFF bind");
        ftq_section_spans sp{};
        std::vector<uint8_t> pl(16u, 0x22u), sc = { 0xFFu };
        sp.payload = pl.data(); sp.payload_bytes = pl.size();
        sp.scales = sc.data(); sp.scales_bytes = sc.size();
        CHECK(ftq_tensor_from_sections(&fmt, &sp, &tv) == FTQ_ERROR_CORRUPT, "E8M0 0xFF from_sections");
    }

    /* 2. NVFP4 scale >= 0x7F */
    for (uint8_t bad_sc : { (uint8_t)0x7Fu, (uint8_t)0x80u, (uint8_t)0xFFu }) {
        ftq_format fmt{};
        ftq_format_init_nvfp4_mul(&fmt, 1u, 16u, 1.0f);
        OwnedBlob bad = make_pt_blob_raw_crc(fmt, std::vector<uint8_t>(8u, 0x11u), std::vector<uint8_t>{ bad_sc });
        ftq_reader rd{};
        ftq_reader_init_mem(&rd, bad.bytes.data(), bad.bytes.size());
        ftq_blob_layout lay{};
        uint8_t hdr64[64]{};
        CHECK(ftq_inspect_blob(&rd, 0u, FTQ_INSPECT_VERIFY_CRC, &lay, hdr64) == FTQ_OK, "NVFP4 bad scale valid CRC");
        ftq_tensor tv{};
        CHECK(ftq_blob_read(bad.bytes.data(), bad.bytes.size(), &tv) == FTQ_ERROR_CORRUPT, "NVFP4 bad scale blob_read");
        CHECK(ftq_blob_read_nocrc(bad.bytes.data(), bad.bytes.size(), &tv) == FTQ_ERROR_CORRUPT, "NVFP4 bad scale nocrc");
    }

    /* 3. FP8 payload NaN (0x7F / 0xFF, incl. last byte) */
    for (uint8_t nan_b : { (uint8_t)0x7Fu, (uint8_t)0xFFu }) {
        ftq_format fmt{};
        ftq_format_init_mxfp8(&fmt, 2u, 33u);
        std::vector<uint8_t> pl(66u, 0x38u);
        pl.back() = nan_b; /* last byte */
        std::vector<uint8_t> sc(4u, 127u);
        OwnedBlob bad = make_pt_blob_raw_crc(fmt, pl, sc);
        ftq_reader rd{};
        ftq_reader_init_mem(&rd, bad.bytes.data(), bad.bytes.size());
        ftq_blob_layout lay{};
        uint8_t hdr64[64]{};
        CHECK(ftq_inspect_blob(&rd, 0u, FTQ_INSPECT_VERIFY_CRC, &lay, hdr64) == FTQ_OK, "FP8 payload NaN valid CRC");
        ftq_tensor tv{};
        CHECK(ftq_blob_read(bad.bytes.data(), bad.bytes.size(), &tv) == FTQ_ERROR_CORRUPT, "FP8 payload NaN blob_read");
        CHECK(ftq_blob_read_nocrc(bad.bytes.data(), bad.bytes.size(), &tv) == FTQ_OK, "FP8 payload NaN nocrc allows (tiering)");
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bad.bytes.data(), bad.bytes.size()), nullptr, 1u, FTQ_BIND_VERIFY_CRC, &w) == FTQ_ERROR_CORRUPT, "FP8 NaN bind VERIFY_CRC");
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bad.bytes.data(), bad.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "FP8 NaN bind nocrc");
        /* Total decode table must map NaN byte to 0.0f */
        std::vector<float> dec(66u, -1.0f);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst = ftq_buf_ptr(dec.data(), dec.size() * 4u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "FP8 NaN decode total");
        CHECK(f32_bits(dec.back()) == 0u, "FP8 NaN decoded to +0.0f");
        ftq_weight_destroy(w);
    }

    /* 4. VERIFY_CRC on FROM_SECTIONS / FROM_HOST_TENSOR -> UNSUPPORTED */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp4(&fmt, 1u, 32u);
        std::vector<uint8_t> pl(16u, 0u), sc(1u, 127u);
        ftq_sections secs{};
        ftq_sections_init(&secs);
        secs.payload = ftq_buf_ptr(pl.data(), pl.size());
        secs.scales = ftq_buf_ptr(sc.data(), sc.size());
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_SECTIONS | FTQ_BIND_VERIFY_CRC;
        bd.fmt = &fmt;
        bd.sections = &secs;
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind(ctx, &bd, &w) == FTQ_ERROR_UNSUPPORTED, "VERIFY_CRC on FROM_SECTIONS must return UNSUPPORTED");

        ftq_section_spans sp{};
        sp.payload = pl.data(); sp.payload_bytes = pl.size();
        sp.scales = sc.data(); sp.scales_bytes = sc.size();
        ftq_tensor ht{};
        CHECK(ftq_tensor_from_sections(&fmt, &sp, &ht) == FTQ_OK, "host tensor ok");
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_HOST_TENSOR | FTQ_BIND_VERIFY_CRC;
        bd.host_tensor = &ht;
        CHECK(ftq_weight_bind(ctx, &bd, &w) == FTQ_ERROR_UNSUPPORTED, "VERIFY_CRC on FROM_HOST_TENSOR must return UNSUPPORTED");
    }

    /* 5. Dynamic MoE update_slot quarantines bad scale */
    {
        ftq_format fmt{};
        ftq_format_init_mxfp4(&fmt, 1u, 32u);
        OwnedBlob bad = make_pt_blob_raw_crc(fmt, std::vector<uint8_t>(16u, 0x22u), std::vector<uint8_t>{ 0xFFu });
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        ftq_moe_class_desc_init_passthrough(&pd.cls, 1u, 32u, FTQ_PT_E2M1_MXFP4, FTQ_SCALE_E8M0, 1u, 32u);
        ftq_buf chunk = ftq_buf_ptr(bad.bytes.data(), bad.bytes.size());
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.n_slots = 2u;
        td.n_parts = 1u;
        td.n_chunks = 1u;
        td.parts = &pd;
        td.chunks = &chunk;
        ftq_moe_table *tbl = nullptr;
        CHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_OK, "create dynamic PT MoE");
        ftq_slot_part_span sps{};
        ftq_slot_part_span_init(&sps);
        sps.chunk_index = 0u;
        sps.byte_offset = 0u;
        sps.max_blob_bytes = bad.bytes.size();
        ftq_slot_update_report rep{};
        ftq_slot_update_report_init(&rep);
        CHECK(ftq_moe_table_update_slot(tbl, 0u, 1u, &sps, 1u, &rep) == FTQ_ERROR_CORRUPT, "bad scale update_slot");
        CHECK(rep.slot_quarantined == 1u, "bad scale slot quarantined");
        ftq_moe_table_destroy(tbl);
    }
    return 0;
}

static int test_tails_and_linear_ops(ftq_ctx *ctx) {
    const uint32_t Ks[] = { 1u, 2u, 3u, 16u, 18u, 30u, 31u, 32u, 33u, 34u, 63u, 65u, 127u, 129u, 130u };
    const uint32_t Rs[] = { 1u, 15u, 17u, 63u, 65u, 129u };
    const uint32_t Ms[] = { 1u, 7u, 8u, 9u, 15u, 16u, 17u, 64u, 129u };

    /* Sweep FP8 (1,128) & MXFP4 tails */
    for (uint32_t k : Ks) {
        ftq_format f8{};
        ftq_format_init_fp8(&f8, 17u, k, FTQ_SCALE_FP32, 1u, 128u);
        uint32_t sc_cols = (k + 127u) / 128u;
        std::vector<uint8_t> pl((size_t)17u * k);
        for (size_t i = 0; i < pl.size(); ++i) pl[i] = (uint8_t)((i * 31u + 5u) & 0x7Eu);
        std::vector<float> scf((size_t)17u * sc_cols);
        for (size_t i = 0; i < scf.size(); ++i) scf[i] = 0.01f * (float)(1u + (i % 7u));
        std::vector<uint8_t> sc(scf.size() * 4u);
        std::memcpy(sc.data(), scf.data(), sc.size());
        OwnedBlob blob = make_pt_blob(f8, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind FP8 tail");

        std::vector<float> x(k), y(17u), ref(17u, 0.0f);
        for (uint32_t c = 0u; c < k; ++c) x[c] = std::cos((float)c * 0.13f);
        for (uint32_t r = 0u; r < 17u; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < k; ++c) acc += (double)(ref_e4m3fn(pl[r * k + c]) * scf[r * sc_cols + (c / 128u)]) * (double)x[c];
            ref[r] = (float)acc;
        }
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = 1u;
        lop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
        lop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
        CHECK(ftq_linear(ctx, nullptr, w, &lop) == FTQ_OK, "FP8 tail linear");
        CHECK(rel_l2(y, ref) <= 1e-6f, "FP8 tail rel_l2");
        ftq_weight_destroy(w);
    }

    for (uint32_t r : Rs) {
        ftq_format f4{};
        ftq_format_init_mxfp4(&f4, r, 34u);
        std::vector<uint8_t> pl((size_t)r * 17u, 0x35u);
        std::vector<uint8_t> sc((size_t)r * 2u, 127u);
        OwnedBlob blob = make_pt_blob(f4, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_COPY, &w) == FTQ_OK, "bind MXFP4 rows");
        std::vector<float> dec((size_t)r * 34u);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.tile_row_begin = 0u;
        dop.tile_row_end = (r > 1u) ? (r - 1u) : 1u;
        dop.dst = ftq_buf_ptr(dec.data(), (size_t)dop.tile_row_end * 34u * 4u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "MXFP4 partial decode");
        ftq_weight_destroy(w);
    }

    /* Batch M sweep + beta + slice + scattered + PACKED_GATE_UP + EXT_UP + BIAS */
    {
        const uint32_t R = 32u, K = 32u;
        ftq_format f4{};
        ftq_format_init_nvfp4_mul(&f4, R, K, 0.25f);
        std::vector<uint8_t> pl((size_t)R * (K / 2u));
        for (size_t i = 0; i < pl.size(); ++i) pl[i] = (uint8_t)(((i * 3u) & 0x0Fu) | (((i * 11u) & 0x0Fu) << 4));
        std::vector<uint8_t> sc((size_t)R * (K / 16u), 0x38u);
        OwnedBlob blob = make_pt_blob(f4, pl, sc);
        ftq_weight *w = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(blob.bytes.data(), blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind NVFP4 batch");

        std::vector<float> W((size_t)R * K);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst = ftq_buf_ptr(W.data(), W.size() * 4u);
        CHECK(ftq_decode(ctx, nullptr, w, &dop) == FTQ_OK, "decode NVFP4 batch ref");

        for (uint32_t m : Ms) {
            std::vector<float> x((size_t)m * K), y((size_t)m * R), ref((size_t)m * R, 0.0f);
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((float)i * 0.09f);
            for (uint32_t b = 0u; b < m; ++b) {
                for (uint32_t r = 0u; r < R; ++r) {
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < K; ++c) acc += (double)W[r * K + c] * (double)x[b * K + c];
                    ref[b * R + r] = (float)acc;
                }
            }
            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = m;
            lop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
            lop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
            CHECK(ftq_linear(ctx, nullptr, w, &lop) == FTQ_OK, "NVFP4 batch linear");
            CHECK(rel_l2(y, ref) <= 1e-6f, "NVFP4 batch rel_l2");
        }

        /* PACKED_GATE_UP with bias & beta */
        {
            const uint32_t half = R / 2u;
            std::vector<float> x(K, 1.0f), bias(half, 0.5f), gbias(half, -0.25f);
            std::vector<float> y(half, 2.0f), ref(half, 0.0f);
            for (uint32_t r = 0u; r < half; ++r) {
                double dg = 0.0, du = 0.0;
                for (uint32_t c = 0u; c < K; ++c) {
                    dg += (double)W[r * K + c] * (double)x[c];
                    du += (double)W[(half + r) * K + c] * (double)x[c];
                }
                float g = (float)dg + gbias[r];
                float u = (float)du + bias[r];
                float silu = g / (1.0f + std::exp(-g));
                ref[r] = silu * u + 0.5f * y[r];
            }
            ftq_epilogue epi{};
            ftq_epilogue_init(&epi);
            epi.glu_op = FTQ_GLU_SWIGLU;
            epi.flags = FTQ_EPI_PACKED_GATE_UP;
            epi.bias_kind = FTQ_BIAS_BCAST;
            epi.bias = ftq_buf_ptr(bias.data(), bias.size() * 4u);
            epi.gate_bias_kind = FTQ_BIAS_BCAST;
            epi.gate_bias = ftq_buf_ptr(gbias.data(), gbias.size() * 4u);
            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = 1u;
            lop.beta = 0.5f;
            lop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
            lop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
            lop.epilogue = &epi;
            CHECK(ftq_linear(ctx, nullptr, w, &lop) == FTQ_OK, "PACKED_GATE_UP linear");
            CHECK(rel_l2(y, ref) <= 1e-6f, "PACKED_GATE_UP rel_l2");
        }

        /* Mixed trellis + PT dual-GLU (w=PT, w_gate=trellis) & ftq_cpu_linear_view */
        {
            OwnedBlob t_blob = make_trellis_blob(R, K, FTQ_BPW_4_000);
            ftq_weight *w_tr = nullptr;
            CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(t_blob.bytes.data(), t_blob.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w_tr) == FTQ_OK, "bind trellis gate");
            std::vector<float> x(K, 0.5f), y_mix(R, 0.0f), y_tr_only(R, 0.0f), y_pt_only(R, 0.0f), ref(R, 0.0f);
            ftq_linear_op l1{};
            ftq_linear_op_init(&l1);
            l1.batch = 1u;
            l1.x = ftq_buf_ptr(x.data(), x.size() * 4u);
            l1.y = ftq_buf_ptr(y_pt_only.data(), y_pt_only.size() * 4u);
            CHECK(ftq_linear(ctx, nullptr, w, &l1) == FTQ_OK, "pt only");
            l1.y = ftq_buf_ptr(y_tr_only.data(), y_tr_only.size() * 4u);
            CHECK(ftq_linear(ctx, nullptr, w_tr, &l1) == FTQ_OK, "tr only");
            for (uint32_t r = 0u; r < R; ++r) {
                float g = y_tr_only[r];
                ref[r] = (g / (1.0f + std::exp(-g))) * y_pt_only[r];
            }
            ftq_epilogue epi{};
            ftq_epilogue_init(&epi);
            epi.glu_op = FTQ_GLU_SWIGLU;
            epi.w_gate = w_tr;
            ftq_linear_op lmix{};
            ftq_linear_op_init(&lmix);
            lmix.batch = 1u;
            lmix.x = ftq_buf_ptr(x.data(), x.size() * 4u);
            lmix.y = ftq_buf_ptr(y_mix.data(), y_mix.size() * 4u);
            lmix.epilogue = &epi;
            CHECK(ftq_linear(ctx, nullptr, w, &lmix) == FTQ_OK, "mixed PT+trellis dual-GLU");
            CHECK(rel_l2(y_mix, ref) <= 1e-6f, "mixed PT+trellis dual-GLU rel_l2");

            ftq_tensor tv_pt{}, tv_tr{};
            CHECK(ftq_blob_read_nocrc(blob.bytes.data(), blob.bytes.size(), &tv_pt) == FTQ_OK, "tv_pt");
            CHECK(ftq_blob_read_nocrc(t_blob.bytes.data(), t_blob.bytes.size(), &tv_tr) == FTQ_OK, "tv_tr");
            std::vector<float> y_view(R, 0.0f);
            ftq_epilogue epi_v{};
            ftq_epilogue_init(&epi_v);
            epi_v.glu_op = FTQ_GLU_SWIGLU;
            lmix.epilogue = &epi_v;
            lmix.y = ftq_buf_ptr(y_view.data(), y_view.size() * 4u);
            CHECK(ftq_cpu_linear_view(&tv_pt, &tv_tr, &lmix, nullptr) == FTQ_OK, "ftq_cpu_linear_view mixed");
            CHECK(rel_l2(y_view, ref) <= 1e-6f, "ftq_cpu_linear_view rel_l2");
            ftq_weight_destroy(w_tr);
        }

        /* get_rows F32, F16, OOB zero-fill, STRICT_OOB */
        {
            std::vector<int32_t> ids = { 0, -1, 31, 32 };
            std::vector<float> gr_f32(4u * K, -99.0f);
            ftq_get_rows_op go{};
            ftq_get_rows_op_init(&go);
            go.n_rows = 4u;
            go.dst_dtype = FTQ_DTYPE_F32;
            go.row_ids = ftq_buf_ptr(ids.data(), ids.size() * 4u);
            go.dst = ftq_buf_ptr(gr_f32.data(), gr_f32.size() * 4u);
            CHECK(ftq_get_rows(ctx, nullptr, w, &go) == FTQ_OK, "get_rows F32 OOB zero-fill");
            for (uint32_t c = 0u; c < K; ++c) {
                CHECK(f32_bits(gr_f32[0u * K + c]) == f32_bits(W[0u * K + c]), "get_rows row 0");
                CHECK(f32_bits(gr_f32[1u * K + c]) == 0u, "get_rows OOB -1 zero");
                CHECK(f32_bits(gr_f32[2u * K + c]) == f32_bits(W[31u * K + c]), "get_rows row 31");
                CHECK(f32_bits(gr_f32[3u * K + c]) == 0u, "get_rows OOB 32 zero");
            }
            go.flags = FTQ_GET_ROWS_STRICT_OOB;
            CHECK(ftq_get_rows(ctx, nullptr, w, &go) == FTQ_ERROR_INVALID_ARG, "get_rows STRICT_OOB");

            std::vector<uint16_t> gr_f16(4u * K, 0xFFFFu);
            go.flags = 0u;
            go.dst_dtype = FTQ_DTYPE_F16;
            go.dst = ftq_buf_ptr(gr_f16.data(), gr_f16.size() * 2u);
            CHECK(ftq_get_rows(ctx, nullptr, w, &go) == FTQ_OK, "get_rows F16");
            for (uint32_t c = 0u; c < K; ++c) {
                CHECK(gr_f16[0u * K + c] == fp32_to_fp16(W[0u * K + c]), "get_rows F16 row 0");
                CHECK(gr_f16[1u * K + c] == 0u, "get_rows F16 OOB zero");
            }
        }
        ftq_weight_destroy(w);
    }
    return 0;
}

static int test_moe_and_precision_matrix(ftq_ctx *ctx) {
    /* Static MoE with per-expert distinct global_scale + PT wildcard lock */
    ftq_format f0{}, f1{};
    ftq_format_init_nvfp4_mul(&f0, 16u, 32u, 1.0f);
    ftq_format_init_nvfp4_mul(&f1, 16u, 32u, 2.5f);
    std::vector<uint8_t> pl(16u * 16u, 0x22u), sc(16u * 2u, 0x38u);
    OwnedBlob b0 = make_pt_blob(f0, pl, sc);
    OwnedBlob b1 = make_pt_blob(f1, pl, sc);
    std::vector<uint8_t> arena;
    arena.insert(arena.end(), b0.bytes.begin(), b0.bytes.end());
    arena.insert(arena.end(), b1.bytes.begin(), b1.bytes.end());

    /* Wildcard part descriptor: locks on slot 0 (NVFP4_MUL), accepts slot 1 (distinct global_scale) */
    ftq_moe_part_desc pd{};
    ftq_moe_part_desc_init(&pd);
    pd.base = ftq_buf_ptr(arena.data(), arena.size());
    pd.cls.rows = 0u; pd.cls.cols = 0u; pd.cls.flags = 0u; /* wildcard */
    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = 2u;
    td.n_parts = 1u;
    td.parts = &pd;
    ftq_moe_table *tbl = nullptr;
    CHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_OK, "PT wildcard static MoE distinct global_scale");

    /* Run OUT_SLOTS and WEIGHTED_REDUCE */
    std::vector<float> x(32u, 1.0f), y(32u, 0.0f), yr(16u, 0.0f);
    int32_t ids[2] = { 0, 1 };
    float probs[2] = { 0.4f, 0.6f };
    ftq_moe_routed_op mop{};
    ftq_moe_routed_op_init(&mop);
    mop.n_tokens = 1u; mop.top_k = 2u;
    mop.ids = ftq_buf_ptr(ids, sizeof(ids));
    mop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
    mop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
    CHECK(ftq_moe_routed(ctx, nullptr, ftq_proj(tbl, 0u), &mop) == FTQ_OK, "MoE OUT_SLOTS");
    /* Expert 1 has 2.5x global_scale of expert 0 */
    CHECK(std::fabs(y[16] - 2.5f * y[0]) <= 1e-5f * std::fabs(y[16]), "per-expert global_scale preserved");

    mop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
    mop.probs = ftq_buf_ptr(probs, sizeof(probs));
    mop.y = ftq_buf_ptr(yr.data(), yr.size() * 4u);
    CHECK(ftq_moe_routed(ctx, nullptr, ftq_proj(tbl, 0u), &mop) == FTQ_OK, "MoE WEIGHTED_REDUCE");
    CHECK(std::fabs(yr[0] - (0.4f * y[0] + 0.6f * y[16])) <= 1e-5f, "MoE WEIGHTED_REDUCE value");

    /* Section 3.4 Precision matrix on ftq_op_check & execution */
    const struct { uint32_t flags; ftq_status exp_st; } prec_cases[] = {
        { 0u,                                     FTQ_OK },
        { FTQ_PREC_ALLOW_FP16,                    FTQ_OK },
        { FTQ_PREC_ALLOW_W8A8,                    FTQ_OK },
        { FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, FTQ_OK },
        { FTQ_PREC_STRICT_I8,                     FTQ_ERROR_INVALID_ARG },
        { FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8, FTQ_ERROR_UNSUPPORTED },
        { (1u << 15),                             FTQ_ERROR_UNSUPPORTED },
    };
    for (const auto &pc : prec_cases) {
        mop.output_mode = FTQ_MOE_OUT_SLOTS;
        mop.probs = ftq_buf_null();
        mop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
        mop.prec_flags = pc.flags;
        ftq_op_check_arg carg{};
        ftq_op_check_arg_init(&carg, FTQ_OP_MOE_ROUTED);
        carg.moe_proj = ftq_proj(tbl, 0u);
        carg.op_desc = &mop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK, "op_check call ok");
        CHECK(req.supported == (pc.exp_st == FTQ_OK ? 1u : 0u), "op_check supported mismatch");
        CHECK(req.reject_reason == pc.exp_st, "op_check reject_reason mismatch");
        CHECK(ftq_moe_routed(ctx, nullptr, ftq_proj(tbl, 0u), &mop) == pc.exp_st, "exec status mismatch");
    }
    ftq_moe_table_destroy(tbl);

    /* PT wildcard locks slot 0: mixing NVFP4_MUL and NVFP4_DIV -> CLASS_MISMATCH */
    {
        ftq_format fdiv{};
        ftq_format_init_nvfp4_div(&fdiv, 16u, 32u, 1.0f);
        OwnedBlob bd = make_pt_blob(fdiv, pl, sc);
        std::vector<uint8_t> mix_arena;
        mix_arena.insert(mix_arena.end(), b0.bytes.begin(), b0.bytes.end());
        mix_arena.insert(mix_arena.end(), bd.bytes.begin(), bd.bytes.end());
        pd.base = ftq_buf_ptr(mix_arena.data(), mix_arena.size());
        CHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_CLASS_MISMATCH, "PT wildcard subtype mismatch");
    }

    /* Mixed trellis + PT -> CLASS_MISMATCH */
    {
        OwnedBlob tr = make_trellis_blob(16u, 32u, FTQ_BPW_4_000);
        std::vector<uint8_t> mix_arena;
        mix_arena.insert(mix_arena.end(), b0.bytes.begin(), b0.bytes.end());
        mix_arena.insert(mix_arena.end(), tr.bytes.begin(), tr.bytes.end());
        pd.base = ftq_buf_ptr(mix_arena.data(), mix_arena.size());
        CHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_CLASS_MISMATCH, "PT+trellis mix rejected");
    }

    /* Pure-trellis wildcard compatibility preserved (mixed trellis rates still succeed) */
    {
        OwnedBlob tr0 = make_trellis_blob(16u, 32u, FTQ_BPW_3_000);
        OwnedBlob tr1 = make_trellis_blob(16u, 32u, FTQ_BPW_4_000);
        std::vector<uint8_t> tr_arena;
        tr_arena.insert(tr_arena.end(), tr0.bytes.begin(), tr0.bytes.end());
        tr_arena.insert(tr_arena.end(), tr1.bytes.begin(), tr1.bytes.end());
        pd.base = ftq_buf_ptr(tr_arena.data(), tr_arena.size());
        CHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_OK, "pure-trellis wildcard preserved");
        ftq_moe_table_destroy(tbl);
    }

    /* Grouped MoE (no-scan view, distinct global_scale) */
    {
        uint64_t ptrs[2] = { (uint64_t)(uintptr_t)b0.bytes.data(), (uint64_t)(uintptr_t)b1.bytes.data() };
        uint32_t starts[3] = { 0u, 1u, 2u };
        uint32_t etok[2] = { 0u, 0u };
        uint32_t edst[2] = { 0u, 1u };
        std::vector<float> x(32u, 1.0f), y(32u, 0.0f);
        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.max_groups = 2u; gop.max_entries = 2u; gop.host_n_groups = 2u;
        gop.x_rows = 1u; gop.y_rows = 2u;
        gop.route_mem_domain = FTQ_ROUTE_DOMAIN_HOST_CSR;
        ftq_moe_class_desc_init_passthrough(&gop.weight_class, 16u, 32u, FTQ_PT_E2M1_NVFP4_MUL, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        gop.group_ptrs = ftq_buf_ptr(ptrs, sizeof(ptrs));
        gop.group_starts = ftq_buf_ptr(starts, sizeof(starts));
        gop.entry_tok = ftq_buf_ptr(etok, sizeof(etok));
        gop.entry_dst = ftq_buf_ptr(edst, sizeof(edst));
        gop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
        gop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_OK, "PT grouped MoE");
        CHECK(std::fabs(y[16] - 2.5f * y[0]) <= 1e-5f * std::fabs(y[16]), "grouped MoE distinct global_scale");
    }

    /* CPU rejects FTQ_MOE_TABLE_OPT_PT_W8A8 on dynamic and static MoE tables (Codex M6) */
    {
        ftq_moe_part_desc dpd{};
        ftq_moe_part_desc_init(&dpd);
        ftq_moe_class_desc_init_passthrough(&dpd.cls, 16u, 32u, FTQ_PT_E2M1_NVFP4_MUL, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        ftq_buf ch = ftq_buf_ptr(b0.bytes.data(), b0.bytes.size());
        ftq_moe_table_desc dtd{};
        ftq_moe_table_desc_init(&dtd);
        dtd.mode = FTQ_MOE_TABLE_DYNAMIC;
        dtd.n_slots = 2u; dtd.n_parts = 1u; dtd.n_chunks = 1u;
        dtd.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
        dtd.parts = &dpd;
        dtd.chunks = &ch;
        CHECK(ftq_moe_table_create(ctx, &dtd, &tbl) == FTQ_ERROR_UNSUPPORTED, "CPU dynamic MoE must reject OPT_PT_W8A8");

        ftq_moe_table_desc std_opt = td;
        std_opt.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
        CHECK(ftq_moe_table_create(ctx, &std_opt, &tbl) == FTQ_ERROR_UNSUPPORTED, "CPU static MoE must reject OPT_PT_W8A8");

        dtd.flags = (1u << 7);
        CHECK(ftq_moe_table_create(ctx, &dtd, &tbl) == FTQ_ERROR_UNSUPPORTED, "dynamic MoE unknown flag");
    }
    return 0;
}

static int test_round2_regressions(ftq_ctx *ctx) {
    /* 1. Codex B3 / R2-L1: call production pt_block_end() directly (no giant allocation). */
    {
        const uint32_t cols_even = 0xFFFFFFFEu;
        const uint32_t c0_mx = 0xFFFFFFE0u;
        CHECK(ftq_internal::pt_block_end(c0_mx, 32u, cols_even) == cols_even, "B3 MXFP4 tail end no wrap");
        CHECK(ftq_internal::pt_block_end(c0_mx, 32u, cols_even) - c0_mx == 30u, "B3 MXFP4 tail rem=30");
        const uint32_t cols_odd = 0xFFFFFFFFu;
        CHECK(ftq_internal::pt_block_end(0xFFFFFFFCu, 128u, cols_odd) == cols_odd, "B3 FP8 tail end no wrap");
        CHECK(ftq_internal::pt_block_end(0xFFFFFFFCu, 128u, cols_odd) - 0xFFFFFFFCu == 3u, "B3 FP8 tail rem=3");
    }

    /* 2. Codex H4 + Carbon H1: CPU FTQ_PREC_F32 must not overflow on unscaled intermediate dots. */
    {
        /* Counterexample A: MXFP4 1x32, nibble=0x2 (+1.0), E8M0=126 (0.5), x[0]=2^127 -> exact 2^126 */
        ftq_format fmx{};
        ftq_format_init_mxfp4(&fmx, 1u, 32u);
        std::vector<uint8_t> pl(16u, 0x00u);
        pl[0] = 0x02u; /* col 0 = +1.0, rest 0 */
        std::vector<uint8_t> sc = { 126u }; /* 0.5 */
        OwnedBlob bmx = make_pt_blob(fmx, pl, sc);
        ftq_weight *wmx = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bmx.bytes.data(), bmx.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &wmx) == FTQ_OK, "H4 bind MXFP4 A");
        std::vector<float> x(32u, 0.0f);
        x[0] = (float)std::ldexp(1.0, 127);
        float y = 0.0f;
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = 1u;
        lop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
        lop.y = ftq_buf_ptr(&y, 4u);
        CHECK(ftq_linear(ctx, nullptr, wmx, &lop) == FTQ_OK, "H4 linear MXFP4 A");
        CHECK(std::isfinite(y) && f32_bits(y) == f32_bits((float)std::ldexp(1.0, 126)), "H4 MXFP4 exact 2^126");
        ftq_weight_destroy(wmx);

        /* Counterexample B: MXFP4 1x32, all nibbles=0x7 (+6.0), E8M0=47 (2^-80), x=1e37 -> finite */
        std::vector<uint8_t> pl2(16u, 0x77u);
        std::vector<uint8_t> sc2 = { 47u };
        OwnedBlob bmx2 = make_pt_blob(fmx, pl2, sc2);
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bmx2.bytes.data(), bmx2.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &wmx) == FTQ_OK, "H4 bind MXFP4 B");
        std::fill(x.begin(), x.end(), 1e37f);
        CHECK(ftq_linear(ctx, nullptr, wmx, &lop) == FTQ_OK, "H4 linear MXFP4 B");
        const float ref_b = (float)(32.0 * (double)(6.0f * (float)std::ldexp(1.0, -80)) * (double)1e37f);
        CHECK(std::isfinite(y) && std::fabs(y - ref_b) <= 1e-6f * std::fabs(ref_b), "H4 MXFP4 finite match");
        ftq_weight_destroy(wmx);

        /* Counterexample C: NVFP4_MUL 1x16, all +6.0, E4M3=1.0 (0x38), g=2^-80, x=1e37 -> finite */
        ftq_format fnv{};
        ftq_format_init_nvfp4_mul(&fnv, 1u, 16u, (float)std::ldexp(1.0, -80));
        OwnedBlob bnv = make_pt_blob(fnv, std::vector<uint8_t>(8u, 0x77u), std::vector<uint8_t>{ 0x38u });
        ftq_weight *wnv = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(bnv.bytes.data(), bnv.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &wnv) == FTQ_OK, "H4 bind NVFP4");
        std::vector<float> x16(16u, 1e37f);
        lop.x = ftq_buf_ptr(x16.data(), x16.size() * 4u);
        CHECK(ftq_linear(ctx, nullptr, wnv, &lop) == FTQ_OK, "H4 linear NVFP4");
        const float ref_c = (float)(16.0 * (double)((6.0f * 1.0f) * (float)std::ldexp(1.0, -80)) * (double)1e37f);
        CHECK(std::isfinite(y) && std::fabs(y - ref_c) <= 1e-6f * std::fabs(ref_c), "H4 NVFP4 finite match");
        ftq_weight_destroy(wnv);
    }

    /* 3. Codex H10: explicit static trellis class rejects mismatched slot s==1 */
    {
        OwnedBlob tr0 = make_trellis_blob(16u, 32u, FTQ_BPW_3_000);
        OwnedBlob tr1 = make_trellis_blob(16u, 32u, FTQ_BPW_4_000);
        std::vector<uint8_t> arena;
        arena.insert(arena.end(), tr0.bytes.begin(), tr0.bytes.end());
        arena.insert(arena.end(), tr1.bytes.begin(), tr1.bytes.end());
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = ftq_buf_ptr(arena.data(), arena.size());
        CHECK(ftq_moe_class_desc_from_header(tr0.bytes.data(), &pd.cls) == FTQ_OK, "H10 cls from header");
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 2u; td.n_parts = 1u; td.parts = &pd;
        ftq_moe_table *tbl = nullptr;
        CHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_INVALID_ARG, "H10 explicit trellis slot 1 mismatch rejected");
    }

    /* 4. Codex M2: range-aware decode(I8) op_check vs exec (row 0 finite, row 1 +Inf) */
    {
        ftq_format f8{};
        ftq_format_init_mxfp8(&f8, 2u, 32u);
        std::vector<uint8_t> pl(64u, 0x38u);
        for (uint32_t c = 0u; c < 32u; ++c) pl[32u + c] = 0x7Eu; /* 448.0 */
        std::vector<uint8_t> sc = { 127u, 254u }; /* row 0 finite, row 1 +Inf */
        OwnedBlob b8 = make_pt_blob(f8, pl, sc);
        ftq_weight *w8 = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(b8.bytes.data(), b8.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w8) == FTQ_OK, "M2 bind FP8");
        std::vector<int8_t> q(64u);
        float scs[2] = {};
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_ptr(q.data(), q.size());
        dop.dst_scales = ftq_buf_ptr(scs, sizeof(scs));

        auto check_and_exec = [&](uint32_t r0, uint32_t r1, ftq_status exp_st) -> int {
            dop.tile_row_begin = r0;
            dop.tile_row_end = r1;
            ftq_op_check_arg carg{};
            ftq_op_check_arg_init(&carg, FTQ_OP_DECODE);
            carg.weight = w8;
            carg.op_desc = &dop;
            ftq_op_requirements req{};
            ftq_op_requirements_init(&req);
            CHECK(ftq_op_check(ctx, &carg, &req) == FTQ_OK, "M2 op_check call");
            CHECK(req.supported == (exp_st == FTQ_OK ? 1u : 0u), "M2 op_check supported");
            CHECK(req.reject_reason == exp_st, "M2 op_check reject_reason");
            CHECK(ftq_decode(ctx, nullptr, w8, &dop) == exp_st, "M2 exec status");
            return 0;
        };
        if (check_and_exec(0u, 1u, FTQ_OK) != 0) return 1;
        if (check_and_exec(0u, 2u, FTQ_ERROR_UNSUPPORTED) != 0) return 1;
        if (check_and_exec(1u, 2u, FTQ_ERROR_UNSUPPORTED) != 0) return 1;
        if (check_and_exec(2u, 3u, FTQ_ERROR_INVALID_ARG) != 0) return 1;
        ftq_weight_destroy(w8);
    }

    /* 5. Codex M3: misaligned offset=1 rejected in PT decode/get_rows */
    {
        ftq_format f4{};
        ftq_format_init_mxfp4(&f4, 2u, 32u);
        OwnedBlob b4 = make_pt_blob(f4, std::vector<uint8_t>(32u, 0x22u), std::vector<uint8_t>(2u, 127u));
        ftq_weight *w4 = nullptr;
        CHECK(ftq_weight_bind_blob(ctx, ftq_buf_ptr(b4.bytes.data(), b4.bytes.size()), nullptr, 1u, FTQ_BIND_DEFAULT, &w4) == FTQ_OK, "M3 bind");
        alignas(64) std::vector<uint8_t> raw(1024u, 0u);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F32;
        dop.dst = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 1u, 2u * 32u * 4u);
        CHECK(ftq_decode(ctx, nullptr, w4, &dop) == FTQ_ERROR_BAD_ALIGNMENT, "M3 decode dst unaligned");
        dop.dst_dtype = FTQ_DTYPE_I8;
        dop.domain = FTQ_DOMAIN_STORED;
        dop.dst = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 0u, 2u * 32u);
        dop.dst_scales = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 257u, 8u);
        CHECK(ftq_decode(ctx, nullptr, w4, &dop) == FTQ_ERROR_BAD_ALIGNMENT, "M3 decode dst_scales unaligned");
        ftq_get_rows_op go{};
        ftq_get_rows_op_init(&go);
        go.n_rows = 1u;
        go.dst_dtype = FTQ_DTYPE_F32;
        go.row_ids = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 1u, 4u);
        go.dst = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 64u, 32u * 4u);
        CHECK(ftq_get_rows(ctx, nullptr, w4, &go) == FTQ_ERROR_BAD_ALIGNMENT, "M3 get_rows row_ids unaligned");
        go.row_ids = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 0u, 4u);
        go.dst = ftq_buf_slice((uint64_t)(uintptr_t)raw.data(), 65u, 32u * 4u);
        CHECK(ftq_get_rows(ctx, nullptr, w4, &go) == FTQ_ERROR_BAD_ALIGNMENT, "M3 get_rows dst unaligned");
        ftq_weight_destroy(w4);
    }

    /* 6. Codex M4: no-scan grouped NVFP4 maps invalid scale 0xB8 to +0.0f (not -1.0f) */
    {
        ftq_format fnv{};
        ftq_format_init_nvfp4_mul(&fnv, 1u, 16u, 1.0f);
        OwnedBlob bad_sc = make_pt_blob_raw_crc(fnv, std::vector<uint8_t>(8u, 0x22u), std::vector<uint8_t>{ 0xB8u });
        uint64_t ptrs[1] = { (uint64_t)(uintptr_t)bad_sc.bytes.data() };
        uint32_t starts[2] = { 0u, 1u };
        uint32_t etok[1] = { 0u }, edst[1] = { 0u };
        std::vector<float> x(16u, 1.0f);
        float y = -123.0f;
        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.max_groups = 1u; gop.max_entries = 1u; gop.host_n_groups = 1u;
        gop.x_rows = 1u; gop.y_rows = 1u;
        gop.route_mem_domain = FTQ_ROUTE_DOMAIN_HOST_CSR;
        ftq_moe_class_desc_init_passthrough(&gop.weight_class, 1u, 16u, FTQ_PT_E2M1_NVFP4_MUL, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        gop.group_ptrs = ftq_buf_ptr(ptrs, sizeof(ptrs));
        gop.group_starts = ftq_buf_ptr(starts, sizeof(starts));
        gop.entry_tok = ftq_buf_ptr(etok, sizeof(etok));
        gop.entry_dst = ftq_buf_ptr(edst, sizeof(edst));
        gop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
        gop.y = ftq_buf_ptr(&y, 4u);
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_OK, "M4 grouped no-scan runs");
        CHECK(f32_bits(y) == 0u, "M4 invalid NVFP4 scale 0xB8 mapped to 0.0f");
    }

    /* 7. Codex M7 + Carbon M4: weight_class validation, PT wildcard lock, gate_ptrs validation, dynamic PACKED_GLU cap */
    {
        ftq_format fmul{}, fdiv{};
        ftq_format_init_nvfp4_mul(&fmul, 16u, 32u, 1.0f);
        ftq_format_init_nvfp4_div(&fdiv, 16u, 32u, 1.0f);
        OwnedBlob bm = make_pt_blob(fmul, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x38u));
        OwnedBlob bd = make_pt_blob(fdiv, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x38u));
        uint64_t ptrs[2] = { (uint64_t)(uintptr_t)bm.bytes.data(), (uint64_t)(uintptr_t)bd.bytes.data() };
        uint32_t starts[3] = { 0u, 1u, 2u }, etok[2] = { 0u, 0u }, edst[2] = { 0u, 1u };
        std::vector<float> x(32u, 1.0f), y(32u, 0.0f);
        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.max_groups = 2u; gop.max_entries = 2u; gop.host_n_groups = 2u;
        gop.x_rows = 1u; gop.y_rows = 2u;
        gop.route_mem_domain = FTQ_ROUTE_DOMAIN_HOST_CSR;
        gop.group_ptrs = ftq_buf_ptr(ptrs, sizeof(ptrs));
        gop.group_starts = ftq_buf_ptr(starts, sizeof(starts));
        gop.entry_tok = ftq_buf_ptr(etok, sizeof(etok));
        gop.entry_dst = ftq_buf_ptr(edst, sizeof(edst));
        gop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
        gop.y = ftq_buf_ptr(y.data(), y.size() * 4u);

        /* Bad struct_size, reserved, partial wildcard */
        gop.weight_class.struct_size = 8u;
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_ABI_MISMATCH, "M7 bad weight_class.struct_size");
        ftq_moe_class_desc_init(&gop.weight_class);
        gop.weight_class.reserved[0] = 1u;
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_UNSUPPORTED, "M7 non-zero weight_class.reserved");
        ftq_moe_class_desc_init(&gop.weight_class);
        gop.weight_class.rows = 16u; gop.weight_class.cols = 0u;
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_BAD_SHAPE, "M7 partial wildcard rejected");

        /* Wildcard locks PT class on first active group */
        ftq_moe_class_desc_init(&gop.weight_class);
        gop.weight_class.rows = 0u; gop.weight_class.cols = 0u; gop.weight_class.flags = 0u;
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_CLASS_MISMATCH, "M4 grouped wildcard PT subtype mismatch");

        /* Explicit PT weight_class rejects mismatched gate_ptrs[g] */
        uint64_t up_ptrs[1] = { (uint64_t)(uintptr_t)bm.bytes.data() };
        uint64_t gt_ptrs[1] = { (uint64_t)(uintptr_t)bd.bytes.data() };
        uint32_t starts1[2] = { 0u, 1u };
        gop.max_groups = 1u; gop.max_entries = 1u; gop.host_n_groups = 1u;
        ftq_moe_class_desc_init_passthrough(&gop.weight_class, 16u, 32u, FTQ_PT_E2M1_NVFP4_MUL, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        gop.group_ptrs = ftq_buf_ptr(up_ptrs, sizeof(up_ptrs));
        gop.gate_group_ptrs = ftq_buf_ptr(gt_ptrs, sizeof(gt_ptrs));
        gop.group_starts = ftq_buf_ptr(starts1, sizeof(starts1));
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_CLASS_MISMATCH, "M4 grouped gate_ptrs PT mismatch");

        /* Dynamic CPU PT MoE PACKED_GLU_PREFILL cap tracking */
        ftq_moe_part_desc dpd{};
        ftq_moe_part_desc_init(&dpd);
        ftq_moe_class_desc_init_passthrough(&dpd.cls, 15u, 32u, FTQ_PT_E2M1_NVFP4_MUL, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        ftq_buf ch_dummy = ftq_buf_ptr(bm.bytes.data(), bm.bytes.size());
        ftq_moe_table_desc dtd{};
        ftq_moe_table_desc_init(&dtd);
        dtd.mode = FTQ_MOE_TABLE_DYNAMIC; dtd.n_slots = 2u; dtd.n_parts = 1u; dtd.n_chunks = 1u;
        dtd.parts = &dpd; dtd.chunks = &ch_dummy;
        ftq_moe_table *dtbl = nullptr;
        CHECK(ftq_moe_table_create(ctx, &dtd, &dtbl) == FTQ_OK, "M4 dynamic odd rows create");
        ftq_moe_table_info ti{};
        ftq_moe_table_info_init(&ti);
        CHECK(ftq_moe_table_get_info(dtbl, 0u, &ti) == FTQ_OK, "M4 odd rows info");
        CHECK((ti.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) == 0u, "M4 odd rows clears PACKED_GLU_PREFILL");
        ftq_moe_table_destroy(dtbl);

        ftq_format f_unsafe{};
        ftq_format_init_nvfp4_div(&f_unsafe, 16u, 32u, bits_f32(0x00100000u)); /* g=2^-129 -> pt_fp16_safe=false */
        OwnedBlob b_unsafe = make_pt_blob(f_unsafe, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x7Eu));
        ftq_buf ch_u[2] = { ftq_buf_ptr(bd.bytes.data(), bd.bytes.size()), ftq_buf_ptr(b_unsafe.bytes.data(), b_unsafe.bytes.size()) };
        ftq_moe_class_desc_init_passthrough(&dpd.cls, 16u, 32u, FTQ_PT_E2M1_NVFP4_DIV, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        dtd.n_chunks = 2u; dtd.chunks = ch_u;
        CHECK(ftq_moe_table_create(ctx, &dtd, &dtbl) == FTQ_OK, "M4 dynamic even rows create");
        CHECK(ftq_moe_table_get_info(dtbl, 0u, &ti) == FTQ_OK && (ti.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) != 0u,
              "M4 even empty dynamic starts PACKED_GLU_PREFILL=1");
        ftq_slot_part_span sps{};
        ftq_slot_part_span_init(&sps);
        sps.chunk_index = 1u; sps.byte_offset = 0u; sps.max_blob_bytes = b_unsafe.bytes.size();
        ftq_slot_update_report rep{};
        ftq_slot_update_report_init(&rep);
        CHECK(ftq_moe_table_update_slot(dtbl, 0u, 1u, &sps, 1u, &rep) == FTQ_OK, "M4 insert unsafe slot");
        CHECK(ftq_moe_table_get_info(dtbl, 0u, &ti) == FTQ_OK && (ti.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) == 0u,
              "M4 unsafe slot clears PACKED_GLU_PREFILL");
        CHECK(ftq_moe_table_evict_slot(dtbl, 0u, 2u, &rep) == FTQ_OK, "M4 evict unsafe slot");
        CHECK(ftq_moe_table_get_info(dtbl, 0u, &ti) == FTQ_OK && (ti.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) != 0u,
              "M4 evicting unsafe slot restores PACKED_GLU_PREFILL");
        ftq_moe_table_destroy(dtbl);
    }
    return 0;
}

static int test_round3_regressions(ftq_ctx *ctx) {
    /* 1. Codex R2-H3: concurrent disjoint-slot dynamic update_slot / evict_slot / get_info stress. */
    {
        ftq_format f_safe{}, f_unsafe{};
        ftq_format_init_nvfp4_div(&f_safe, 16u, 32u, 1.0f);
        ftq_format_init_nvfp4_div(&f_unsafe, 16u, 32u, bits_f32(0x00100000u));
        OwnedBlob b_safe = make_pt_blob(f_safe, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x38u));
        OwnedBlob b_unsafe = make_pt_blob(f_unsafe, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x7Eu));

        ftq_moe_part_desc dpd{};
        ftq_moe_part_desc_init(&dpd);
        ftq_moe_class_desc_init_passthrough(&dpd.cls, 16u, 32u, FTQ_PT_E2M1_NVFP4_DIV, FTQ_SCALE_FP8_E4M3, 1u, 16u);
        ftq_buf ch[2] = { ftq_buf_ptr(b_safe.bytes.data(), b_safe.bytes.size()),
                          ftq_buf_ptr(b_unsafe.bytes.data(), b_unsafe.bytes.size()) };
        ftq_moe_table_desc dtd{};
        ftq_moe_table_desc_init(&dtd);
        dtd.mode = FTQ_MOE_TABLE_DYNAMIC; dtd.n_slots = 4u; dtd.n_parts = 1u; dtd.n_chunks = 2u;
        dtd.parts = &dpd; dtd.chunks = ch;
        ftq_moe_table *dtbl = nullptr;
        CHECK(ftq_moe_table_create(ctx, &dtd, &dtbl) == FTQ_OK, "R2-H3 create dynamic table");

        std::atomic<bool> failed{false};
        std::atomic<bool> done{false};
        std::vector<std::thread> workers;
        for (uint32_t s = 0u; s < 4u; ++s) {
            workers.emplace_back([&, s]() {
                for (uint64_t iter = 1u; iter <= 100u; ++iter) {
                    const uint64_t gen = iter * 4u + s;
                    ftq_slot_part_span sps{};
                    ftq_slot_part_span_init(&sps);
                    sps.chunk_index = (uint32_t)((iter + s) & 1u);
                    sps.byte_offset = 0u;
                    sps.max_blob_bytes = (sps.chunk_index == 0u) ? b_safe.bytes.size() : b_unsafe.bytes.size();
                    ftq_slot_update_report rep{};
                    ftq_slot_update_report_init(&rep);
                    if (ftq_moe_table_update_slot(dtbl, s, gen, &sps, 1u, &rep) != FTQ_OK) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if ((iter & 3u) == 0u) {
                        ftq_slot_update_report_init(&rep);
                        if (ftq_moe_table_evict_slot(dtbl, s, gen + 1000u, &rep) != FTQ_OK) {
                            failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            });
        }
        std::thread reader([&]() {
            while (!done.load(std::memory_order_acquire)) {
                ftq_moe_table_info ti{};
                ftq_moe_table_info_init(&ti);
                if (ftq_moe_table_get_info(dtbl, 0u, &ti) != FTQ_OK || ti.n_slots != 4u) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
        for (auto &th : workers) th.join();
        done.store(true, std::memory_order_release);
        reader.join();
        CHECK(!failed.load(std::memory_order_relaxed), "R2-H3 concurrent disjoint-slot updates failed");
        ftq_moe_table_destroy(dtbl);
    }

    /* 2. Codex R2-M2 + Carbon R2-M1: wildcard cpu_moe_grouped gate_ptrs class checks. */
    {
        ftq_format fmul{}, fdiv{};
        ftq_format_init_nvfp4_mul(&fmul, 16u, 32u, 1.0f);
        ftq_format_init_nvfp4_div(&fdiv, 16u, 32u, 1.0f);
        OwnedBlob bm = make_pt_blob(fmul, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x38u));
        OwnedBlob bd = make_pt_blob(fdiv, std::vector<uint8_t>(256u, 0x22u), std::vector<uint8_t>(32u, 0x38u));
        OwnedBlob tr = make_trellis_blob(16u, 32u, FTQ_BPW_4_000);

        uint64_t up_pt[1] = { (uint64_t)(uintptr_t)bm.bytes.data() };
        uint64_t gt_div[1] = { (uint64_t)(uintptr_t)bd.bytes.data() };
        uint64_t up_tr[1] = { (uint64_t)(uintptr_t)tr.bytes.data() };
        uint32_t starts[2] = { 0u, 1u }, etok[1] = { 0u }, edst[1] = { 0u };
        std::vector<float> x(32u, 1.0f), y(16u, 0.0f);
        ftq_epilogue epi{};
        ftq_epilogue_init(&epi);
        epi.glu_op = FTQ_GLU_SWIGLU;

        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.max_groups = 1u; gop.max_entries = 1u; gop.host_n_groups = 1u;
        gop.x_rows = 1u; gop.y_rows = 1u;
        gop.route_mem_domain = FTQ_ROUTE_DOMAIN_HOST_CSR;
        gop.weight_class.rows = 0u; gop.weight_class.cols = 0u; gop.weight_class.flags = 0u; /* wildcard */
        gop.group_ptrs = ftq_buf_ptr(up_pt, sizeof(up_pt));
        gop.gate_group_ptrs = ftq_buf_ptr(gt_div, sizeof(gt_div));
        gop.group_starts = ftq_buf_ptr(starts, sizeof(starts));
        gop.entry_tok = ftq_buf_ptr(etok, sizeof(etok));
        gop.entry_dst = ftq_buf_ptr(edst, sizeof(edst));
        gop.x = ftq_buf_ptr(x.data(), x.size() * 4u);
        gop.y = ftq_buf_ptr(y.data(), y.size() * 4u);
        gop.epilogue = &epi;
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_CLASS_MISMATCH,
              "R2-M2 wildcard PT up (MUL) + gate (DIV) must return CLASS_MISMATCH");

        gop.group_ptrs = ftq_buf_ptr(up_tr, sizeof(up_tr));
        gop.gate_group_ptrs = ftq_buf_ptr(up_pt, sizeof(up_pt));
        CHECK(ftq_moe_grouped(ctx, nullptr, &gop) == FTQ_ERROR_CLASS_MISMATCH,
              "R2-M2 wildcard trellis up + PT gate must return CLASS_MISMATCH");
    }
    return 0;
}

} // namespace

int ftq_test_cpu_passthrough(void) {
    ftq_cpu_cfg cfg{};
    ftq_cpu_cfg_init(&cfg);
    cfg.n_threads = 2u;
    ftq_ctx *ctx = nullptr;
    if (ftq_ctx_create_cpu(&cfg, &ctx) != FTQ_OK || !ctx) {
        std::fprintf(stderr, "[FAIL] ftq_ctx_create_cpu\n");
        return 1;
    }

    int rc = 0;
    rc |= test_golden_tables(ctx);
    rc |= test_nvfp4_modes_and_wire_validation(ctx);
    rc |= test_layer6_decode_i8(ctx);
    rc |= test_untrusted_blob_tiering(ctx);
    rc |= test_tails_and_linear_ops(ctx);
    rc |= test_moe_and_precision_matrix(ctx);
    rc |= test_round2_regressions(ctx);
    rc |= test_round3_regressions(ctx);

    ftq_ctx_destroy(ctx);
    if (rc == 0) std::printf("[PASS] test_ftq_cpu_passthrough\n");
    return rc;
}
