// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifdef FTQ_TEST_COUNTERS
#include "ftq_test_budget.hpp"
#endif
#include "test_cuda_common.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ftq_cuda_test;

namespace {

double rel_l2_diff(const float *ref, const float *got, size_t n) {
    double err2 = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        const double d = double(got[i]) - double(ref[i]);
        err2 += d * d;
        norm2 += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(err2 / (norm2 + 1e-24));
}

SynthTensor make_custom_e2m1_tensor(uint32_t R, uint32_t C, uint16_t rate_q3,
                                    float fine_delta_override, uint8_t fill_byte,
                                    uint64_t seed) {
    SynthTensor out;
    ftq_format_init(&out.fmt, R, C, rate_q3);
    out.fmt.flags = FTQ_FLAG_CUSTOM_LUT;
    out.fmt.lut_kind = FTQ_LUT_E2M1_1024;
    out.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
    out.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    out.fmt.scale_kind = FTQ_SCALE_FP32;
    if (fine_delta_override > 0.0f) out.fmt.fine_delta = fine_delta_override;

    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&out.fmt, nullptr, &sz);
    out.payload.resize(size_t(sz.payload_bytes));
    uint64_t rng = 0xD1B54A32D192ED03ULL ^ seed ^ (uint64_t(rate_q3) << 8);
    for (size_t i = 0; i + 4 <= out.payload.size(); i += 4) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t w = uint32_t((rng * 0x2545F4914F6CDD1DULL) >> 32);
        std::memcpy(out.payload.data() + i, &w, 4);
    }
    out.scales.resize(size_t(sz.scales_bytes));
    for (uint32_t r = 0; r < R; ++r) {
        const float sc = 0.25f + 0.125f * float(r % 7u);
        std::memcpy(out.scales.data() + size_t(r) * sizeof(float), &sc, sizeof(float));
    }
    out.custom_lut.resize(size_t(sz.lut_bytes));
    for (size_t i = 0; i < out.custom_lut.size(); ++i) {
        if (fill_byte != 0xFFu) {
            out.custom_lut[i] = fill_byte;
        } else {
            const uint8_t lo = uint8_t((i * 5u + 1u) & 7u);
            const uint8_t hi = uint8_t(((i * 3u + 4u) >> 1) & 7u);
            out.custom_lut[i] = uint8_t(lo | (hi << 4));
        }
    }
    out.lut_ptr = out.custom_lut.data();
    out.view.fmt = out.fmt;
    out.view.payload = out.payload.data();
    out.view.payload_bytes = out.payload.size();
    out.view.scales = out.scales.data();
    out.view.scales_bytes = out.scales.size();
    out.view.lut = out.lut_ptr;
    return out;
}

int verify_e2m1_cuda_end_to_end(ftq_ctx *ctx) {
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "e2m1 stream create");
    ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(), FTQ_CMD_DEFAULT);
    ftq::ThreadPool pool(4);
    const ftq_encode_opts fast_eo = fast_test_encode_opts();

    /* 12a. Negative corrupt-nibble (0x08 / 0x80 / 0x88) checks across host tensor, device sections, blob, and MoE */
    {
        SynthTensor good0 = make_custom_e2m1_tensor(32u, 64u, FTQ_BPW_2_000, 0.0f, 0xFFu, 101u);
        for (size_t bad_pos : {size_t(0), size_t(511), size_t(1023)}) {
            for (uint8_t bad_mask : {uint8_t(0x08u), uint8_t(0x80u), uint8_t(0x88u)}) {
                SynthTensor bad = good0;
                bad.custom_lut[bad_pos] = uint8_t(bad.custom_lut[bad_pos] | bad_mask);
                bad.view.lut = bad.custom_lut.data();

                ftq_weight *w = nullptr;
                CCHECK(bind_host_tensor(ctx, &bad.view, &w) == FTQ_ERROR_CORRUPT && w == nullptr,
                       "corrupt E2M1 FROM_HOST_TENSOR -> CORRUPT");

                uint8_t *d_pay = nullptr, *d_sc = nullptr, *d_lut = nullptr;
                CCHECK(cudaMalloc(&d_pay, bad.payload.size()) == cudaSuccess &&
                       cudaMalloc(&d_sc, bad.scales.size()) == cudaSuccess &&
                       cudaMalloc(&d_lut, bad.custom_lut.size()) == cudaSuccess,
                       "corrupt E2M1 sections malloc");
                CCHECK(cudaMemcpy(d_pay, bad.payload.data(), bad.payload.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_sc, bad.scales.data(), bad.scales.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_lut, bad.custom_lut.data(), bad.custom_lut.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                       "corrupt E2M1 sections h2d");

                ftq_sections sec{};
                ftq_sections_init(&sec);
                sec.payload = ftq_buf_ptr(d_pay, bad.payload.size());
                sec.scales = ftq_buf_ptr(d_sc, bad.scales.size());
                sec.lut = ftq_buf_ptr(d_lut, bad.custom_lut.size());
                ftq_weight_bind_desc sbd{};
                ftq_weight_bind_desc_init(&sbd);
                sbd.flags = FTQ_BIND_FROM_SECTIONS;
                sbd.fmt = &bad.fmt;
                sbd.sections = &sec;
                CCHECK(ftq_weight_bind(ctx, &sbd, &w) == FTQ_ERROR_CORRUPT && w == nullptr,
                       "corrupt E2M1 FROM_SECTIONS -> CORRUPT");

                /* Wrong lut_bytes (512 instead of 1024) -> CORRUPT */
                sec.lut = ftq_buf_ptr(d_lut, 512u);
                CCHECK(ftq_weight_bind(ctx, &sbd, &w) == FTQ_ERROR_CORRUPT && w == nullptr,
                       "E2M1 FROM_SECTIONS lut_bytes=512 -> CORRUPT");

                cudaFree(d_lut);
                cudaFree(d_sc);
                cudaFree(d_pay);
            }
        }

        /* Serialize a valid custom E2M1 blob, then flip 0x80 / 0x08 inside the device LUT section */
        std::vector<uint8_t> good_blob;
        CCHECK(serialize_blob(good0.view, good_blob) == 0, "serialize valid custom E2M1 blob");
        /* Custom LUT sits right after 64B header + aligned payload + aligned scales (last 1024B of unrotated blob) */
        CCHECK(good_blob.size() >= FTQ1_WIRE_HEADER_SIZE + 1024u, "custom E2M1 blob size");
        const size_t lut_off = good_blob.size() - 1024u;
        CCHECK(std::memcmp(good_blob.data() + lut_off, good0.custom_lut.data(), 1024u) == 0,
               "locate custom LUT offset in blob");

        std::vector<uint8_t> bad_blob = good_blob;
        bad_blob[lut_off + 777u] |= 0x80u;

        uint8_t *d_bad_blob = nullptr;
        CCHECK(cudaMalloc(&d_bad_blob, bad_blob.size()) == cudaSuccess &&
               cudaMemcpy(d_bad_blob, bad_blob.data(), bad_blob.size(), cudaMemcpyHostToDevice) == cudaSuccess,
               "corrupt E2M1 blob upload");
        {
            ftq_weight *w = nullptr;
            CCHECK(bind_dev_blob(ctx, d_bad_blob, bad_blob.size(), nullptr, FTQ_BIND_DEFAULT, &w) == FTQ_ERROR_CORRUPT && w == nullptr,
                   "corrupt E2M1 device blob (no host_hdr64) -> CORRUPT");
            CCHECK(bind_dev_blob(ctx, d_bad_blob, bad_blob.size(), bad_blob.data(), FTQ_BIND_DEFAULT, &w) == FTQ_ERROR_CORRUPT && w == nullptr,
                   "corrupt E2M1 device blob (host_hdr64) -> CORRUPT");
            CCHECK(bind_dev_blob(ctx, d_bad_blob, bad_blob.size(), bad_blob.data(), FTQ_BIND_COPY, &w) == FTQ_ERROR_CORRUPT && w == nullptr,
                   "corrupt E2M1 device blob (BIND_COPY) -> CORRUPT");
        }
        cudaFree(d_bad_blob);

        /* 2-slot MoE static table where slot 0 is valid custom E2M1 and slot 1 has 0x08 corrupt nibble */
        std::vector<uint8_t> two_slots(good_blob.size() * 2u, 0u);
        std::memcpy(two_slots.data(), good_blob.data(), good_blob.size());
        std::memcpy(two_slots.data() + good_blob.size(), bad_blob.data(), bad_blob.size());
        std::vector<uint8_t> two_hdrs(128u, 0u);
        std::memcpy(two_hdrs.data(), good_blob.data(), 64u);
        std::memcpy(two_hdrs.data() + 64u, bad_blob.data(), 64u);

        uint8_t *d_two = nullptr;
        CCHECK(cudaMalloc(&d_two, two_slots.size()) == cudaSuccess &&
               cudaMemcpy(d_two, two_slots.data(), two_slots.size(), cudaMemcpyHostToDevice) == cudaSuccess,
               "corrupt 2-slot MoE upload");
        {
            ftq_moe_part_desc pd{};
            ftq_moe_part_desc_init(&pd);
            pd.base = ftq_buf_ptr(d_two, two_slots.size());
            pd.stride_bytes = good_blob.size();
            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = 2u;
            td.n_parts = 1u;
            td.parts = &pd;
            ftq_moe_table *tbl = nullptr;
            CCHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_CORRUPT && tbl == nullptr,
                   "corrupt slot 1 E2M1 MoE STATIC (no host_headers64) -> CORRUPT");
            td.host_headers64 = two_hdrs.data();
            CCHECK(ftq_moe_table_create(ctx, &td, &tbl) == FTQ_ERROR_CORRUPT && tbl == nullptr,
                   "corrupt slot 1 E2M1 MoE STATIC (host_headers64) -> CORRUPT");
        }
        cudaFree(d_two);
    }

    /* 12b. All 6 built-in E2M1 lut_ids (1..6) + custom fitted E2M1 across host bind, device sections, and device blob */
    {
        const uint32_t R = 48u, C = 128u;
        std::vector<float> W(size_t(R) * C);
        for (size_t i = 0; i < W.size(); ++i) {
            W[i] = 0.35f * std::sin(float(i * 13 + 7)) + 0.15f * std::cos(float(i * 5 + 3));
        }
        const uint16_t lut_ids[7] = {
            FTQ_LUT_ID_GAUSS_FIB,
            FTQ_LUT_ID_E2M1_S150,
            FTQ_LUT_ID_E2M1_R165,
            FTQ_LUT_ID_E2M1_P1_ROT,
            FTQ_LUT_ID_E2M1_P1_UNROT,
            FTQ_LUT_ID_E2M1_P1_ROT_LO,
            FTQ_LUT_ID_CUSTOM
        };
        std::vector<float> h_x64(64u * C);
        std::vector<uint16_t> h_x16_64(64u * C);
        for (size_t i = 0; i < h_x64.size(); ++i) {
            const float v = 0.25f * std::cos(float(i * 7 + 2));
            h_x16_64[i] = f32_to_f16(v);
            h_x64[i] = f16_to_f32(h_x16_64[i]);
        }
        float *d_x = nullptr, *d_y = nullptr;
        uint16_t *d_x16 = nullptr, *d_y16 = nullptr;
        void *d_lscr = nullptr;
        const uint64_t lscr_bytes = 2ull * 1024ull * 1024ull;
        CCHECK(cudaMalloc(&d_x, h_x64.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_y, 64u * R * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_x16, h_x16_64.size() * sizeof(uint16_t)) == cudaSuccess &&
               cudaMalloc(&d_y16, 64u * R * sizeof(uint16_t)) == cudaSuccess &&
               cudaMalloc(&d_lscr, lscr_bytes) == cudaSuccess,
               "12b device buffers");
        const ftq_buf lscr_buf = ftq_buf_ptr(d_lscr, lscr_bytes);
        CCHECK(cudaMemcpy(d_x, h_x64.data(), h_x64.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_x16, h_x16_64.data(), h_x16_64.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
               "12b h2d x");

        for (size_t idx = 0; idx < 7u; ++idx) {
            const uint16_t lid = lut_ids[idx];
            const bool is_custom = (lid == FTQ_LUT_ID_CUSTOM);
            const uint32_t flg = is_custom ? FTQ_FLAG_CUSTOM_LUT
                                           : ((lid == FTQ_LUT_ID_E2M1_P1_ROT) ? FTQ_FLAG_ROT_IN_128 : 0u);
            const uint16_t q3 = (lid == FTQ_LUT_ID_E2M1_P1_ROT_LO) ? FTQ_BPW_1_500 : FTQ_BPW_2_250;
            auto enc = ftq::encode_f32(W.data(), R, C, q3, flg, FTQ_QUALITY_FAST, &pool, &fast_eo,
                                       FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, is_custom ? 0u : lid);
            const ftq_tensor tv = enc.view();
            CCHECK(tv.fmt.lut_kind == FTQ_LUT_E2M1_1024, "encoded lut_kind == E2M1_1024");
            CCHECK(tv.fmt.lut_id == lid, "encoded lut_id matches");
            if (is_custom) {
                for (uint8_t b : enc.custom_lut) {
                    CCHECK((b & 0x88u) == 0u, "fitted custom E2M1 LUT clears 0x88 bits");
                }
            }
            CCHECK(verify_tensor_cuda_vs_cpu(ctx, tv, stream, true) == 0, "12b verify_tensor_cuda_vs_cpu");

            /* Bind via device blob (both without and with host_hdr64) and via FROM_SECTIONS */
            std::vector<uint8_t> blob;
            CCHECK(serialize_blob(tv, blob) == 0, "12b serialize_blob");
            uint8_t *d_blob = nullptr;
            CCHECK(cudaMalloc(&d_blob, blob.size()) == cudaSuccess &&
                   cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                   "12b upload blob");

            uint8_t *d_pay = nullptr, *d_sc = nullptr, *d_lut = nullptr, *d_sin = nullptr;
            CCHECK(cudaMalloc(&d_pay, tv.payload_bytes) == cudaSuccess &&
                   cudaMalloc(&d_sc, tv.scales_bytes) == cudaSuccess,
                   "12b sections malloc");
            CCHECK(cudaMemcpy(d_pay, tv.payload, tv.payload_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_sc, tv.scales, tv.scales_bytes, cudaMemcpyHostToDevice) == cudaSuccess,
                   "12b sections copy");
            if (is_custom) {
                CCHECK(cudaMalloc(&d_lut, 1024u) == cudaSuccess &&
                       cudaMemcpy(d_lut, tv.lut, 1024u, cudaMemcpyHostToDevice) == cudaSuccess,
                       "12b custom lut copy");
            }
            if (!enc.signs_in.empty()) {
                CCHECK(cudaMalloc(&d_sin, enc.signs_in.size()) == cudaSuccess &&
                       cudaMemcpy(d_sin, enc.signs_in.data(), enc.signs_in.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                       "12b signs_in copy");
            }

            ftq_weight *w_blob_nohdr = nullptr, *w_blob_hdr = nullptr, *w_sec = nullptr;
            CCHECK(bind_dev_blob(ctx, d_blob, blob.size(), nullptr, FTQ_BIND_DEFAULT, &w_blob_nohdr) == FTQ_OK,
                   "12b bind_dev_blob no hdr");
            CCHECK(bind_dev_blob(ctx, d_blob, blob.size(), blob.data(), FTQ_BIND_DEFAULT, &w_blob_hdr) == FTQ_OK,
                   "12b bind_dev_blob with hdr");

            ftq_sections sec{};
            ftq_sections_init(&sec);
            sec.payload = ftq_buf_ptr(d_pay, tv.payload_bytes);
            sec.scales = ftq_buf_ptr(d_sc, tv.scales_bytes);
            if (is_custom) sec.lut = ftq_buf_ptr(d_lut, 1024u);
            if (d_sin) sec.signs_in = ftq_buf_ptr(d_sin, enc.signs_in.size());
            ftq_weight_bind_desc sbd{};
            ftq_weight_bind_desc_init(&sbd);
            sbd.flags = FTQ_BIND_FROM_SECTIONS;
            sbd.fmt = &tv.fmt;
            sbd.sections = &sec;
            CCHECK(ftq_weight_bind(ctx, &sbd, &w_sec) == FTQ_OK && w_sec != nullptr, "12b bind FROM_SECTIONS");

            for (ftq_weight *w : {w_blob_nohdr, w_blob_hdr, w_sec}) {
                ftq_weight_info wi{};
                ftq_weight_info_init(&wi);
                CCHECK(ftq_weight_get_info(w, &wi) == FTQ_OK, "12b weight_get_info");
                CCHECK((wi.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u, "12b E2M1 W8A8_ELIGIBLE");
                CCHECK((wi.caps & FTQ_WEIGHT_CAP_FP16_SAFE) != 0u, "12b E2M1 FP16_SAFE");

                for (uint32_t M : {1u, 5u, 64u}) {
                    std::vector<float> ref(size_t(M) * R), got_f32(size_t(M) * R), got_f16p(size_t(M) * R), got_w8(size_t(M) * R);
                    CCHECK(ftq_test::cpu_gemm_f32(&tv, M, h_x64.data(), ptrdiff_t(C * sizeof(float)),
                                                  ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK,
                           "12b cpu_gemm_f32");

                    CCHECK(cuda_linear_device(ctx, stream, w, M, d_x, FTQ_DTYPE_F32, ptrdiff_t(C * sizeof(float)),
                                              d_y, FTQ_DTYPE_F32, ptrdiff_t(R * sizeof(float)),
                                              FTQ_PREC_F32, nullptr, FTQ_CMD_DEFAULT, lscr_buf) == FTQ_OK,
                           "12b cuda F32");
                    CCHECK(cudaMemcpy(got_f32.data(), d_y, got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "12b d2h f32");
                    CCHECK(rel_l2_diff(ref.data(), got_f32.data(), ref.size()) < 1e-4, "12b F32 rel_l2");

                    CCHECK(cuda_linear_device(ctx, stream, w, M, d_x, FTQ_DTYPE_F32, ptrdiff_t(C * sizeof(float)),
                                              d_y, FTQ_DTYPE_F32, ptrdiff_t(R * sizeof(float)),
                                              FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT, lscr_buf) == FTQ_OK,
                           "12b cuda ALLOW_FP16");
                    CCHECK(cudaMemcpy(got_f16p.data(), d_y, got_f16p.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "12b d2h fp16");
                    CCHECK(rel_l2_diff(ref.data(), got_f16p.data(), ref.size()) < 3e-3, "12b FP16 rel_l2");

                    const uint32_t w8_prec = (M >= 16u) ? (FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_W8A8)
                                                        : FTQ_PREC_ALLOW_W8A8;
                    CCHECK(cuda_linear_device(ctx, stream, w, M, d_x, FTQ_DTYPE_F32, ptrdiff_t(C * sizeof(float)),
                                              d_y, FTQ_DTYPE_F32, ptrdiff_t(R * sizeof(float)),
                                              w8_prec, nullptr, FTQ_CMD_DEFAULT, lscr_buf) == FTQ_OK,
                           "12b cuda W8A8");
                    CCHECK(cudaMemcpy(got_w8.data(), d_y, got_w8.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "12b d2h w8a8");
                    CCHECK(rel_l2_diff(ref.data(), got_w8.data(), ref.size()) < 2.5e-2, "12b W8A8 rel_l2");

                    /* Also verify explicit ftq_quantize_act + FTQ_DTYPE_I8 + FTQ_PREC_STRICT_I8 native W8A8 */
                    if (M == 64u) {
                        int8_t *d_qx = nullptr;
                        float *d_xs = nullptr;
                        CCHECK(cudaMalloc(&d_qx, size_t(M) * C) == cudaSuccess &&
                               cudaMalloc(&d_xs, size_t(M) * sizeof(float)) == cudaSuccess,
                               "12b qact alloc");
                        ftq_act_i8_desc adesc{};
                        ftq_act_i8_desc_init(&adesc);
                        ftq_quantize_act_op qop{};
                        ftq_quantize_act_op_init(&qop);
                        qop.batch = M;
                        qop.cols = C;
                        qop.x_dtype = FTQ_DTYPE_F32;
                        qop.w_rot_ref = w;
                        qop.x = ftq_buf_ptr(d_x, size_t(M) * C * sizeof(float));
                        qop.out_qx = ftq_buf_ptr(d_qx, size_t(M) * C);
                        qop.out_scales = ftq_buf_ptr(d_xs, size_t(M) * sizeof(float));
                        qop.x_row_stride_bytes = uint64_t(C) * sizeof(float);
                        qop.out_act_desc = &adesc;
                        ftq_cmd qcmd = ftq_cmd_cuda(stream, lscr_buf, FTQ_CMD_DEFAULT);
                        CCHECK(ftq_quantize_act(ctx, &qcmd, &qop) == FTQ_OK, "12b ftq_quantize_act");

                        ftq_linear_op ilop{};
                        ftq_linear_op_init(&ilop);
                        ilop.batch = M;
                        ilop.x_dtype = FTQ_DTYPE_I8;
                        ilop.y_dtype = FTQ_DTYPE_F32;
                        ilop.x_domain = adesc.domain;
                        ilop.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8;
                        ilop.x = ftq_buf_ptr(d_qx, size_t(M) * C);
                        ilop.x_scales = ftq_buf_ptr(d_xs, size_t(M) * sizeof(float));
                        ilop.y = ftq_buf_ptr(d_y, size_t(M) * R * sizeof(float));
                        ilop.act_i8 = &adesc;
                        ilop.y_row_stride_bytes = uint64_t(R) * sizeof(float);
                        CCHECK(ftq_linear(ctx, &qcmd, w, &ilop) == FTQ_OK, "12b strict_i8 native W8A8");

                        std::vector<float> got_si8(size_t(M) * R);
                        CCHECK(cudaMemcpy(got_si8.data(), d_y, got_si8.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                               "12b d2h strict_i8");
                        CCHECK(rel_l2_diff(ref.data(), got_si8.data(), ref.size()) < 2.5e-2,
                               "12b STRICT_I8 W8A8 rel_l2");
                        cudaFree(d_xs);
                        cudaFree(d_qx);
                    }
                }
            }

            ftq_weight_destroy(w_sec);
            ftq_weight_destroy(w_blob_hdr);
            ftq_weight_destroy(w_blob_nohdr);
            if (d_sin) cudaFree(d_sin);
            if (d_lut) cudaFree(d_lut);
            cudaFree(d_sc);
            cudaFree(d_pay);
            cudaFree(d_blob);
        }
        cudaFree(d_lscr);
        cudaFree(d_y16);
        cudaFree(d_x16);
        cudaFree(d_y);
        cudaFree(d_x);
    }

    /* 12c. All fine_bits 0..6, nc==32 & nc!=32, odd shapes, VAR_RATE, ROW_TILE, rotations, DECODE & GET_ROWS */
    {
        struct CaseSpec {
            uint32_t rows;
            uint32_t cols;
            uint16_t rate_q3;
            uint32_t flags;
        };
        const CaseSpec cases[] = {
            {17u, 19u, 8u, 0u},                                   /* fb=0, nc=8, odd */
            {17u, 19u, 12u, 0u},                                  /* fb=0, nc=16, odd */
            {33u, 65u, 16u, 0u},                                  /* fb=0, nc=32, odd */
            {33u, 65u, 20u, 0u},                                  /* fb=0, nc=48, odd */
            {32u, 128u, 24u, FTQ_FLAG_ROT_IN_128},                /* fb=0, nc=64, ROT_IN */
            {32u, 128u, 26u, 0u},                                 /* fb=1, nc=32 */
            {128u, 128u, 28u, FTQ_FLAG_ROT_OUT_128},              /* fb=1, nc=40, ROT_OUT */
            {128u, 256u, 32u, FTQ_FLAG_ROT_BOTH_128},             /* fb=2, nc=32, ROT_BOTH */
            {32u, 96u, 40u, 0u},                                  /* fb=3, nc=32 */
            {32u, 96u, 44u, 0u},                                  /* fb=3, nc=48 */
            {32u, 96u, 48u, 0u},                                  /* fb=4, nc=32 */
            {32u, 96u, 56u, 0u},                                  /* fb=5, nc=32 */
            {32u, 96u, 64u, 0u},                                  /* fb=6, nc=32 */
            {64u, 128u, 24u, FTQ_FLAG_VAR_RATE | FTQ_FLAG_ROT_IN_128}, /* VAR_RATE + ROT_IN */
        };
        std::vector<float> W(128u * 256u);
        for (size_t i = 0; i < W.size(); ++i) W[i] = 0.4f * std::sin(float(i * 11 + 3));

        for (const auto &cs : cases) {
            ftq_encode_opts eo = fast_eo;
            const uint16_t vr_q3[4] = {12u, 18u, 28u, 48u};
            if (cs.flags & FTQ_FLAG_VAR_RATE) eo.row_rates_q3 = vr_q3;
            auto enc = ftq::encode_f32(W.data(), cs.rows, cs.cols, cs.rate_q3, cs.flags,
                                       FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_E2M1_1024);
            const ftq_tensor tv = enc.view();
            CCHECK(verify_tensor_cuda_vs_cpu(ctx, tv, stream, (cs.flags == 0u)) == 0,
                   "12c fb 0..6 / nc!=32 / VAR_RATE / rot verify_tensor");

            ftq_weight *w = nullptr;
            CCHECK(bind_host_tensor(ctx, &tv, &w) == FTQ_OK, "12c bind_host_tensor");

            /* Logical DECODE F32 & F16 + GET_ROWS check */
            std::vector<float> cpu_log(size_t(cs.rows) * cs.cols), gpu_log(size_t(cs.rows) * cs.cols);
            CCHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_log.data(), ptrdiff_t(cs.cols * sizeof(float)), 0u, nullptr) == FTQ_OK,
                   "12c cpu logical decode");
            float *d_dec = nullptr;
            CCHECK(cudaMalloc(&d_dec, gpu_log.size() * sizeof(float)) == cudaSuccess, "12c d_dec malloc");
            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst_dtype = FTQ_DTYPE_F32;
            dop.domain = FTQ_DOMAIN_LOGICAL;
            dop.dst = ftq_buf_ptr(d_dec, gpu_log.size() * sizeof(float));
            dop.dst_row_stride_bytes = uint64_t(cs.cols) * sizeof(float);
            CCHECK(ftq_decode(ctx, &cmd, w, &dop) == FTQ_OK, "12c cuda logical decode");
            CCHECK(cudaMemcpy(gpu_log.data(), d_dec, gpu_log.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "12c d2h logical decode");
            if ((cs.flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) == 0u) {
                CCHECK(std::memcmp(cpu_log.data(), gpu_log.data(), cpu_log.size() * sizeof(float)) == 0,
                       "12c unrotated logical decode bit-exact");
            } else {
                CCHECK(rel_l2_diff(cpu_log.data(), gpu_log.data(), cpu_log.size()) < 1e-5,
                       "12c rotated logical decode rel_l2");
            }
            cudaFree(d_dec);

            const int32_t h_ids[5] = {int32_t(cs.rows - 1u), 0, -1, int32_t(cs.rows / 2u), int32_t(cs.rows)};
            int32_t *d_ids = nullptr;
            float *d_rows = nullptr;
            uint32_t *d_st = nullptr;
            CCHECK(cudaMalloc(&d_ids, sizeof(h_ids)) == cudaSuccess &&
                   cudaMalloc(&d_rows, 5u * cs.cols * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_st, sizeof(uint32_t)) == cudaSuccess,
                   "12c get_rows malloc");
            CCHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemset(d_st, 0, sizeof(uint32_t)) == cudaSuccess,
                   "12c get_rows init");
            ftq_get_rows_op grop{};
            ftq_get_rows_op_init(&grop);
            grop.n_rows = 5u;
            grop.dst_dtype = FTQ_DTYPE_F32;
            grop.flags = FTQ_GET_ROWS_STRICT_OOB;
            grop.row_ids = ftq_buf_ptr(d_ids, sizeof(h_ids));
            grop.dst = ftq_buf_ptr(d_rows, 5u * cs.cols * sizeof(float));
            grop.dst_row_stride_bytes = uint64_t(cs.cols) * sizeof(float);
            grop.status = ftq_buf_ptr(d_st, sizeof(uint32_t));
            if (cs.flags & FTQ_FLAG_ROT_OUT_128) {
                CCHECK(ftq_get_rows(ctx, &cmd, w, &grop) == FTQ_ERROR_UNSUPPORTED,
                       "12c get_rows rejects ROT_OUT_128");
            } else {
                CCHECK(ftq_get_rows(ctx, &cmd, w, &grop) == FTQ_OK, "12c get_rows f32");
                std::vector<float> h_rows(5u * cs.cols);
                uint32_t h_status = 0u;
                CCHECK(cudaMemcpy(h_rows.data(), d_rows, h_rows.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                       cudaMemcpy(&h_status, d_st, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                       "12c get_rows d2h");
                CCHECK((h_status & FTQ_MOE_STATUS_OOB_INDEX) != 0u, "12c get_rows records OOB");
                for (uint32_t k = 0; k < 5u; ++k) {
                    const float *got_r = h_rows.data() + size_t(k) * cs.cols;
                    if (h_ids[k] < 0 || h_ids[k] >= int32_t(cs.rows)) {
                        for (uint32_t c = 0; c < cs.cols; ++c) CCHECK(got_r[c] == 0.0f, "12c OOB row zeroed");
                    } else {
                        const float *ref_r = cpu_log.data() + size_t(h_ids[k]) * cs.cols;
                        CCHECK(rel_l2_diff(ref_r, got_r, cs.cols) < 1e-5, "12c get_rows matches logical decode");
                    }
                }
            }
            cudaFree(d_st);
            cudaFree(d_rows);
            cudaFree(d_ids);
            ftq_weight_destroy(w);
        }

        /* ROW_TILE (1x128) + ROW_TILE | ROT_IN_128 with FTQ_LUT_E2M1_1024 */
        for (uint32_t rfl : {FTQ_FLAG_ROW_TILE, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128}) {
            for (uint16_t rq3 : {uint16_t(12u), uint16_t(18u), uint16_t(32u), uint16_t(56u)}) {
                const uint32_t Rr = 7u, Cr = 200u;
                auto enc = ftq::encode_f32(W.data(), Rr, Cr, rq3, rfl, FTQ_QUALITY_FAST, &pool, &fast_eo, FTQ_LUT_E2M1_1024);
                const ftq_tensor tv = enc.view();
                std::vector<float> cpu_dec(size_t(Rr) * Cr);
                std::vector<uint16_t> cpu_dec16(size_t(Rr) * Cr);
                CCHECK(ftq_test::cpu_decode_f32(&tv, 0, 0, cpu_dec.data(), ptrdiff_t(Cr * sizeof(float)), 0u, nullptr) == FTQ_OK &&
                       ftq_test::cpu_decode_f16(&tv, 0, 0, cpu_dec16.data(), ptrdiff_t(Cr * sizeof(uint16_t)), 0u, nullptr) == FTQ_OK,
                       "12c row_tile cpu decode");

                ftq_weight *w = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv, &w) == FTQ_OK, "12c row_tile bind");
                const int32_t rids[4] = {6, 0, -1, 3};
                int32_t *d_ids = nullptr;
                float *d_f32 = nullptr;
                uint16_t *d_f16 = nullptr;
                CCHECK(cudaMalloc(&d_ids, sizeof(rids)) == cudaSuccess &&
                       cudaMalloc(&d_f32, 4u * Cr * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_f16, 4u * Cr * sizeof(uint16_t)) == cudaSuccess &&
                       cudaMemcpy(d_ids, rids, sizeof(rids), cudaMemcpyHostToDevice) == cudaSuccess,
                       "12c row_tile malloc");
                ftq_get_rows_op grop{};
                ftq_get_rows_op_init(&grop);
                grop.n_rows = 4u;
                grop.row_ids = ftq_buf_ptr(d_ids, sizeof(rids));
                grop.dst_dtype = FTQ_DTYPE_F32;
                grop.dst = ftq_buf_ptr(d_f32, 4u * Cr * sizeof(float));
                grop.dst_row_stride_bytes = uint64_t(Cr) * sizeof(float);
                CCHECK(ftq_get_rows(ctx, &cmd, w, &grop) == FTQ_OK, "12c row_tile get_rows f32");

                grop.dst_dtype = FTQ_DTYPE_F16;
                grop.dst = ftq_buf_ptr(d_f16, 4u * Cr * sizeof(uint16_t));
                grop.dst_row_stride_bytes = uint64_t(Cr) * sizeof(uint16_t);
                CCHECK(ftq_get_rows(ctx, &cmd, w, &grop) == FTQ_OK, "12c row_tile get_rows f16");

                std::vector<float> h_f32(4u * Cr);
                std::vector<uint16_t> h_f16(4u * Cr);
                CCHECK(cudaMemcpy(h_f32.data(), d_f32, h_f32.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                       cudaMemcpy(h_f16.data(), d_f16, h_f16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                       "12c row_tile d2h");
                for (uint32_t k = 0; k < 4u; ++k) {
                    if (rids[k] < 0) {
                        for (uint32_t c = 0; c < Cr; ++c) {
                            CCHECK(h_f32[size_t(k) * Cr + c] == 0.0f && h_f16[size_t(k) * Cr + c] == 0u,
                                   "12c row_tile neg id zero");
                        }
                    } else {
                        CCHECK(std::memcmp(&h_f32[size_t(k) * Cr], &cpu_dec[size_t(rids[k]) * Cr], Cr * sizeof(float)) == 0 &&
                               std::memcmp(&h_f16[size_t(k) * Cr], &cpu_dec16[size_t(rids[k]) * Cr], Cr * sizeof(uint16_t)) == 0,
                               "12c row_tile E2M1 bit-exact get_rows");
                    }
                }
                cudaFree(d_f16);
                cudaFree(d_f32);
                cudaFree(d_ids);
                ftq_weight_destroy(w);
            }
        }
    }

    /* 12d. Plain & Dual-FWHT Split-K GEMV/GEMM under CUDA Graph capture + Dense Fused GLU */
    {
        const uint32_t R_sk = 256u, C_sk = 2560u, M_sk = 64u;
        std::vector<float> W_sk(size_t(R_sk) * C_sk);
        for (size_t i = 0; i < W_sk.size(); ++i) W_sk[i] = 0.15f * std::sin(float(i * 9 + 1));

        std::vector<float> h_x(size_t(M_sk) * C_sk);
        std::vector<uint16_t> h_x16(size_t(M_sk) * C_sk);
        for (size_t i = 0; i < h_x.size(); ++i) {
            const float v = 0.2f * std::cos(float(i * 3 + 5));
            h_x16[i] = f32_to_f16(v);
            h_x[i] = f16_to_f32(h_x16[i]);
        }

        uint16_t *d_x16 = nullptr, *d_y16 = nullptr;
        float *d_x32 = nullptr, *d_y32 = nullptr;
        CCHECK(cudaMalloc(&d_x16, h_x16.size() * sizeof(uint16_t)) == cudaSuccess &&
               cudaMalloc(&d_y16, size_t(M_sk) * R_sk * sizeof(uint16_t)) == cudaSuccess &&
               cudaMalloc(&d_x32, h_x.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_y32, size_t(M_sk) * R_sk * sizeof(float)) == cudaSuccess,
               "12d split-k malloc");
        CCHECK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_x32, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
               "12d split-k h2d");

        for (uint32_t flg : {0u, FTQ_FLAG_ROT_BOTH_128}) {
            for (uint16_t rq3 : {uint16_t(24u), uint16_t(32u)}) {
                auto enc = ftq::encode_f32(W_sk.data(), R_sk, C_sk, rq3, flg,
                                           FTQ_QUALITY_FAST, &pool, &fast_eo, FTQ_LUT_E2M1_1024);
                const ftq_tensor tv = enc.view();
                ftq_weight *w = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv, &w) == FTQ_OK, "12d bind split-k weight");

                for (uint32_t batch : {1u, 32u}) {
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = batch;
                    lop.x_dtype = FTQ_DTYPE_F16;
                    lop.y_dtype = FTQ_DTYPE_F16;
                    lop.prec_flags = FTQ_PREC_ALLOW_FP16;
                    lop.x = ftq_buf_ptr(d_x16, size_t(batch) * C_sk * sizeof(uint16_t));
                    lop.y = ftq_buf_ptr(d_y16, size_t(batch) * R_sk * sizeof(uint16_t));
                    lop.x_row_stride_bytes = uint64_t(C_sk) * sizeof(uint16_t);
                    lop.y_row_stride_bytes = uint64_t(R_sk) * sizeof(uint16_t);

                    ftq_op_check_arg chk{};
                    ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
                    chk.weight = w;
                    chk.op_desc = &lop;
                    ftq_op_requirements req{};
                    ftq_op_requirements_init(&req);
                    CCHECK(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported == 1u,
                           "12d split-k op_check");
                    void *d_scr = nullptr;
                    if (req.scratch_bytes > 0u) {
                        CCHECK(cudaMalloc(&d_scr, size_t(req.scratch_bytes)) == cudaSuccess, "12d scratch malloc");
                    }
                    ftq_buf scr = d_scr ? ftq_buf_ptr(d_scr, req.scratch_bytes) : ftq_buf_null();
                    ftq_cmd gcmd = ftq_cmd_cuda(stream, scr, FTQ_CMD_DEBUG_ASSERT_GRAPH);

                    /* Warm-up once, then capture & replay inside a CUDA Graph */
                    CCHECK(ftq_linear(ctx, &gcmd, w, &lop) == FTQ_OK, "12d warm launch");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "12d warm sync");

                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t gexec = nullptr;
                    CCHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "12d begin capture");
                    CCHECK(ftq_linear(ctx, &gcmd, w, &lop) == FTQ_OK, "12d captured ftq_linear");
                    CCHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "12d end capture");
                    CCHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) == cudaSuccess && gexec != nullptr,
                           "12d graph instantiate");
                    CCHECK(cudaMemsetAsync(d_y16, 0, size_t(batch) * R_sk * sizeof(uint16_t), stream) == cudaSuccess,
                           "12d clear y16");
                    CCHECK(cudaGraphLaunch(gexec, stream) == cudaSuccess, "12d graph launch");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "12d graph sync");
                    cudaGraphExecDestroy(gexec);
                    cudaGraphDestroy(graph);
                    if (d_scr) cudaFree(d_scr);

                    std::vector<uint16_t> got16(size_t(batch) * R_sk);
                    std::vector<float> got(size_t(batch) * R_sk), ref(size_t(batch) * R_sk);
                    CCHECK(cudaMemcpy(got16.data(), d_y16, got16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                           "12d d2h y16");
                    for (size_t i = 0; i < got.size(); ++i) got[i] = f16_to_f32(got16[i]);
                    CCHECK(ftq_test::cpu_gemm_f32(&tv, batch, h_x.data(), ptrdiff_t(C_sk * sizeof(float)),
                                                  ref.data(), ptrdiff_t(R_sk * sizeof(float)), nullptr) == FTQ_OK,
                           "12d cpu ref");
                    CCHECK(rel_l2_diff(ref.data(), got.data(), ref.size()) < 4e-3,
                           "12d Split-K / Dual-FWHT E2M1 CUDA Graph parity");
                }
                ftq_weight_destroy(w);
            }
        }

        /* Dense Fused GLU (dual gate + up + bias) across M=1 and M=32 with E2M1 */
        {
            const uint32_t Rg = 64u, Cg = 256u;
            std::vector<float> Wg(size_t(Rg) * Cg), Wu(size_t(Rg) * Cg), h_bu(Rg), h_bg(Rg);
            for (size_t i = 0; i < Wg.size(); ++i) {
                Wg[i] = 0.25f * std::sin(float(i * 7 + 1));
                Wu[i] = 0.25f * std::cos(float(i * 5 + 3));
            }
            for (uint32_t r = 0; r < Rg; ++r) {
                h_bu[r] = 0.05f * float(int(r % 7u) - 3);
                h_bg[r] = -0.04f * float(int(r % 5u) - 2);
            }
            auto enc_g = ftq::encode_f32(Wg.data(), Rg, Cg, FTQ_BPW_2_250, FTQ_FLAG_ROT_IN_128,
                                         FTQ_QUALITY_FAST, &pool, &fast_eo, FTQ_LUT_E2M1_1024);
            auto enc_u = ftq::encode_f32(Wu.data(), Rg, Cg, FTQ_BPW_2_250, FTQ_FLAG_ROT_IN_128,
                                         FTQ_QUALITY_FAST, &pool, &fast_eo, FTQ_LUT_E2M1_1024);
            const ftq_tensor tvg = enc_g.view(), tvu = enc_u.view();
            ftq_weight *wg = nullptr, *wu = nullptr;
            CCHECK(bind_host_tensor(ctx, &tvg, &wg) == FTQ_OK &&
                   bind_host_tensor(ctx, &tvu, &wu) == FTQ_OK,
                   "12d dense GLU bind");
            float *d_bu = nullptr, *d_bg = nullptr;
            void *d_gscr_lin = nullptr;
            const uint64_t gscr_lin_bytes = 2ull * 1024ull * 1024ull;
            CCHECK(cudaMalloc(&d_bu, Rg * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_bg, Rg * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_gscr_lin, gscr_lin_bytes) == cudaSuccess &&
                   cudaMemcpy(d_bu, h_bu.data(), Rg * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_bg, h_bg.data(), Rg * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                   "12d dense GLU bias upload");
            const ftq_buf gscr_lin_buf = ftq_buf_ptr(d_gscr_lin, gscr_lin_bytes);

            ftq_epilogue epi_gpu{};
            ftq_epilogue_init(&epi_gpu);
            epi_gpu.glu_op = FTQ_GLU_SWIGLU;
            epi_gpu.w_gate = wg;
            epi_gpu.bias_kind = FTQ_BIAS_BCAST;
            epi_gpu.gate_bias_kind = FTQ_BIAS_BCAST;
            epi_gpu.bias_dtype = FTQ_DTYPE_F32;
            epi_gpu.bias = ftq_buf_ptr(d_bu, Rg * sizeof(float));
            epi_gpu.gate_bias = ftq_buf_ptr(d_bg, Rg * sizeof(float));

            ftq_epilogue epi_cpu = epi_gpu;
            epi_cpu.w_gate = nullptr;

            for (uint32_t batch : {1u, 32u, 64u}) {
                std::vector<float> ref(size_t(batch) * Rg), got_f16(size_t(batch) * Rg), got_w8(size_t(batch) * Rg);
                CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tvu, &tvg, batch, h_x.data(), ptrdiff_t(Cg * sizeof(float)),
                                                            h_bu.data(), h_bg.data(), &epi_cpu,
                                                            ref.data(), ptrdiff_t(Rg * sizeof(float)), nullptr) == FTQ_OK,
                       "12d dense GLU cpu ref");
                CCHECK(cuda_linear_device(ctx, stream, wu, batch, d_x32, FTQ_DTYPE_F32, ptrdiff_t(Cg * sizeof(float)),
                                          d_y32, FTQ_DTYPE_F32, ptrdiff_t(Rg * sizeof(float)),
                                          FTQ_PREC_ALLOW_FP16, &epi_gpu, FTQ_CMD_DEFAULT, gscr_lin_buf) == FTQ_OK,
                       "12d dense GLU ALLOW_FP16");
                CCHECK(cudaMemcpy(got_f16.data(), d_y32, got_f16.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                       "12d dense GLU d2h fp16");
                CCHECK(rel_l2_diff(ref.data(), got_f16.data(), ref.size()) < 4e-3, "12d dense GLU FP16 rel_l2");

                CCHECK(cuda_linear_device(ctx, stream, wu, batch, d_x32, FTQ_DTYPE_F32, ptrdiff_t(Cg * sizeof(float)),
                                          d_y32, FTQ_DTYPE_F32, ptrdiff_t(Rg * sizeof(float)),
                                          FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, &epi_gpu, FTQ_CMD_DEFAULT, gscr_lin_buf) == FTQ_OK,
                       "12d dense GLU ALLOW_W8A8");
                CCHECK(cudaMemcpy(got_w8.data(), d_y32, got_w8.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                       "12d dense GLU d2h w8a8");
                CCHECK(rel_l2_diff(ref.data(), got_w8.data(), ref.size()) < 3.5e-2, "12d dense GLU W8A8 rel_l2");
            }

            cudaFree(d_gscr_lin);
            cudaFree(d_bg);
            cudaFree(d_bu);
            ftq_weight_destroy(wu);
            ftq_weight_destroy(wg);
        }

        cudaFree(d_y32);
        cudaFree(d_x32);
        cudaFree(d_y16);
        cudaFree(d_x16);
    }

    /* 12e. Binary16 fine_delta rounding overflow safety + FTQ_VERIFY_I8_OVERFLOW (+128 vs <=127) on E2M1 */
    {
        /* fb=2 (half_range=1.5), fine_delta=43665.0f:
         * FP32 1.5 + 1.5 * 43665.0 = 65499.0 <= 65504.0, yet binary16 __float2half_rn(43665.0f) = 43680.0
         * overflows c=3 in __hfma2 to +Inf! check_fp16_mma_safe MUST clear FP16_SAFE and fall back to F32! */
        SynthTensor st_b16 = make_custom_e2m1_tensor(32u, 64u, 32u, 43665.0f, 0x77u, 505u);
        for (uint32_t r = 0; r < 32u; ++r) {
            const float sc = 1e-4f;
            std::memcpy(st_b16.scales.data() + size_t(r) * sizeof(float), &sc, sizeof(float));
        }
        ftq_weight *w_b16 = nullptr;
        CCHECK(bind_host_tensor(ctx, &st_b16.view, &w_b16) == FTQ_OK, "12e bind binary16 boundary E2M1");
        ftq_weight_info wi_b16{};
        ftq_weight_info_init(&wi_b16);
        CCHECK(ftq_weight_get_info(w_b16, &wi_b16) == FTQ_OK, "12e weight_get_info");
        CCHECK((wi_b16.caps & FTQ_WEIGHT_CAP_FP16_SAFE) == 0u,
               "12e binary16 fine_delta rounding overflow clears FP16_SAFE");

        std::vector<float> h_x(32u * 64u, 0.25f), ref(32u * 32u), got(32u * 32u);
        float *d_x = nullptr, *d_y = nullptr;
        CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_y, got.size() * sizeof(float)) == cudaSuccess &&
               cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
               "12e malloc/copy");
        CCHECK(ftq_test::cpu_gemm_f32(&st_b16.view, 32u, h_x.data(), ptrdiff_t(64u * sizeof(float)),
                                      ref.data(), ptrdiff_t(32u * sizeof(float)), nullptr) == FTQ_OK,
               "12e cpu ref");
        CCHECK(cuda_linear_device(ctx, stream, w_b16, 32u, d_x, FTQ_DTYPE_F32, ptrdiff_t(64u * sizeof(float)),
                                  d_y, FTQ_DTYPE_F32, ptrdiff_t(32u * sizeof(float)), FTQ_PREC_ALLOW_FP16) == FTQ_OK,
               "12e ALLOW_FP16 falls back safely to F32");
        CCHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
               "12e d2h");
        CCHECK(rel_l2_diff(ref.data(), got.data(), ref.size()) < 1e-5,
               "12e finite exact output on binary16 overflow boundary");
        ftq_weight_destroy(w_b16);

        /* E2M1 max dyadic level is 0x7 -> 96 (1.5 * 64).
         * At rate_q3 = 28 (nc=40, fb=1):
         * - fine_delta = 0.5f -> half_step = 16 -> 96 + 16 = 112 <= 127 -> unconditionally W8A8_ELIGIBLE!
         * - fine_delta = 1.0f -> half_step = 32 -> 96 + 32 = +128 > 127! */
        SynthTensor st_w8_ok = make_custom_e2m1_tensor(32u, 64u, 28u, 0.5f, 0x77u, 606u);
        ftq_weight *w_ok = nullptr;
        CCHECK(bind_host_tensor(ctx, &st_w8_ok.view, &w_ok) == FTQ_OK, "12e bind E2M1 max=112");
        ftq_weight_info wi_ok{};
        ftq_weight_info_init(&wi_ok);
        CCHECK(ftq_weight_get_info(w_ok, &wi_ok) == FTQ_OK && (wi_ok.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) != 0u,
               "12e E2M1 96+16=112 is W8A8_ELIGIBLE");
        ftq_weight_destroy(w_ok);

        SynthTensor st_ovf = make_custom_e2m1_tensor(32u, 64u, 28u, 1.0f, 0x77u, 707u);
        std::fill(st_ovf.payload.begin(), st_ovf.payload.end(), 0u);
        ftq_rate_spec sp28{};
        ftq_rate_info(28u, &sp28);
        const uint16_t log_bit = 0x0004u; /* forces +96 + 32 = +128 on col 2 */
        std::memcpy(st_ovf.payload.data() + size_t(sp28.coarse_words) * 4u, &log_bit, sizeof(log_bit));
        ftq_weight *w_ovf = nullptr;
        CCHECK(bind_host_tensor(ctx, &st_ovf.view, &w_ovf) == FTQ_OK, "12e bind E2M1 +128 payload");
        ftq_weight_info wi_ovf{};
        ftq_weight_info_init(&wi_ovf);
        CCHECK(ftq_weight_get_info(w_ovf, &wi_ovf) == FTQ_OK, "12e weight_get_info +128");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        CCHECK((wi_ovf.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) == 0u,
               "12e FTQ_VERIFY_I8_OVERFLOW detects +128 on E2M1");
        std::vector<float> ref_ovf(32u * 32u), got_ovf(32u * 32u);
        CCHECK(ftq_test::cpu_gemm_f32(&st_ovf.view, 32u, h_x.data(), ptrdiff_t(64u * sizeof(float)),
                                      ref_ovf.data(), ptrdiff_t(32u * sizeof(float)), nullptr) == FTQ_OK,
               "12e +128 cpu ref");
        CCHECK(cuda_linear_device(ctx, stream, w_ovf, 32u, d_x, FTQ_DTYPE_F32, ptrdiff_t(64u * sizeof(float)),
                                  d_y, FTQ_DTYPE_F32, ptrdiff_t(32u * sizeof(float)),
                                  FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16) == FTQ_OK,
               "12e +128 ALLOW_W8A8|ALLOW_FP16 fallback");
        CCHECK(cudaMemcpy(got_ovf.data(), d_y, got_ovf.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
               "12e +128 d2h");
        CCHECK(rel_l2_diff(ref_ovf.data(), got_ovf.data(), ref_ovf.size()) < 2e-3,
               "12e +128 avoids INT8 wrap-around");
#endif
        ftq_weight_destroy(w_ovf);
        cudaFree(d_y);
        cudaFree(d_x);
    }

    /* 12f. MOE_ROUTED (built-in packed_glu W8A8 + weighted_reduce + dynamic table + custom-LUT content dedup) & MOE_GROUPED */
    {
        const uint32_t E = 4u, H = 32u, R2 = 2u * H, C = 128u;
        std::vector<ftq::OwnedTensor> enc_up_builtin, enc_dn_builtin;
        std::vector<std::vector<uint8_t>> blobs_up(E), blobs_dn(E);
        std::vector<uint8_t> hdrs_up(E * 64u, 0u), hdrs_dn(E * 64u, 0u);
        std::vector<float> Wup(size_t(R2) * C), Wdn(size_t(C) * H);

        for (uint32_t e = 0; e < E; ++e) {
            for (size_t i = 0; i < Wup.size(); ++i) Wup[i] = 0.2f * std::sin(float((e + 1u) * 17u + i * 5u));
            for (size_t i = 0; i < Wdn.size(); ++i) Wdn[i] = 0.2f * std::cos(float((e + 1u) * 13u + i * 7u));
            const uint16_t lid_up = (e == 0u) ? FTQ_LUT_ID_E2M1_P1_UNROT
                                              : ((e == 1u) ? FTQ_LUT_ID_E2M1_P1_ROT_LO : FTQ_LUT_ID_GAUSS_FIB);
            enc_up_builtin.push_back(ftq::encode_f32(Wup.data(), R2, C, FTQ_BPW_2_000, 0u,
                                                     FTQ_QUALITY_FAST, &pool, &fast_eo,
                                                     FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, lid_up));
            enc_dn_builtin.push_back(ftq::encode_f32(Wdn.data(), C, H, FTQ_BPW_2_000, 0u,
                                                     FTQ_QUALITY_FAST, &pool, &fast_eo,
                                                     FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, FTQ_LUT_ID_E2M1_P1_UNROT));
            CCHECK(serialize_blob(enc_up_builtin.back().view(), blobs_up[e]) == 0 &&
                   serialize_blob(enc_dn_builtin.back().view(), blobs_dn[e]) == 0,
                   "12f serialize MoE E2M1 blobs");
            std::memcpy(hdrs_up.data() + size_t(e) * 64u, blobs_up[e].data(), 64u);
            std::memcpy(hdrs_dn.data() + size_t(e) * 64u, blobs_dn[e].data(), 64u);
        }

        const size_t up_sz = blobs_up[0].size(), dn_sz = blobs_dn[0].size();
        uint8_t *d_up = nullptr, *d_dn = nullptr;
        CCHECK(cudaMalloc(&d_up, E * up_sz) == cudaSuccess &&
               cudaMalloc(&d_dn, E * dn_sz) == cudaSuccess,
               "12f malloc MoE arenas");
        for (uint32_t e = 0; e < E; ++e) {
            CCHECK(cudaMemcpy(d_up + size_t(e) * up_sz, blobs_up[e].data(), up_sz, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_dn + size_t(e) * dn_sz, blobs_dn[e].data(), dn_sz, cudaMemcpyHostToDevice) == cudaSuccess,
                   "12f upload MoE slots");
        }

        ftq_moe_part_desc pd_up{}, pd_dn{};
        ftq_moe_part_desc_init(&pd_up);
        pd_up.base = ftq_buf_ptr(d_up, E * up_sz);
        pd_up.stride_bytes = up_sz;
        ftq_moe_part_desc_init(&pd_dn);
        pd_dn.base = ftq_buf_ptr(d_dn, E * dn_sz);
        pd_dn.stride_bytes = dn_sz;

        ftq_moe_table_desc td_up{}, td_dn{};
        ftq_moe_table_desc_init(&td_up);
        td_up.mode = FTQ_MOE_TABLE_STATIC;
        td_up.n_slots = E;
        td_up.n_parts = 1u;
        td_up.parts = &pd_up;
        td_up.host_headers64 = hdrs_up.data();

        ftq_moe_table_desc_init(&td_dn);
        td_dn.mode = FTQ_MOE_TABLE_STATIC;
        td_dn.n_slots = E;
        td_dn.n_parts = 1u;
        td_dn.parts = &pd_dn;
        td_dn.host_headers64 = hdrs_dn.data();

        ftq_moe_table *tbl_up = nullptr, *tbl_dn = nullptr;
        CCHECK(ftq_moe_table_create(ctx, &td_up, &tbl_up) == FTQ_OK &&
               ftq_moe_table_create(ctx, &td_dn, &tbl_dn) == FTQ_OK,
               "12f create static E2M1 MoE tables");

        ftq_moe_table_info info_up{}, info_dn{};
        ftq_moe_table_info_init(&info_up);
        ftq_moe_table_info_init(&info_dn);
        CCHECK(ftq_moe_table_get_info(tbl_up, 0u, &info_up) == FTQ_OK &&
               ftq_moe_table_get_info(tbl_dn, 0u, &info_dn) == FTQ_OK,
               "12f moe_table_get_info");
        CCHECK((info_up.caps & FTQ_MOE_CAP_PACKED_GLU_PREFILL) != 0u, "12f tbl_up PACKED_GLU_PREFILL");
        CCHECK((info_dn.caps & FTQ_MOE_CAP_WEIGHTED_REDUCE) != 0u, "12f tbl_dn WEIGHTED_REDUCE");

        /* Run T=32 packed_glu prefill on tbl_up and T=1 & T=32 weighted_reduce on tbl_dn */
        const uint32_t T = 32u, K = 2u;
        std::vector<float> h_x_up(size_t(T) * C), h_x_dn(size_t(T) * K * H), h_probs(size_t(T) * K);
        std::vector<int32_t> h_ids(size_t(T) * K);
        for (size_t i = 0; i < h_x_up.size(); ++i) h_x_up[i] = 0.2f * std::sin(float(i * 3 + 1));
        for (size_t i = 0; i < h_x_dn.size(); ++i) h_x_dn[i] = 0.2f * std::cos(float(i * 5 + 2));
        for (uint32_t t = 0; t < T; ++t) {
            h_ids[size_t(t) * K + 0u] = int32_t(t % E);
            h_ids[size_t(t) * K + 1u] = (t == 7u) ? -1 : int32_t((t + 1u) % E);
            h_probs[size_t(t) * K + 0u] = 0.65f;
            h_probs[size_t(t) * K + 1u] = 0.35f;
        }

        float *d_x_up = nullptr, *d_y_glu = nullptr, *d_x_dn = nullptr, *d_y_wr = nullptr, *d_probs = nullptr;
        int32_t *d_ids = nullptr;
        CCHECK(cudaMalloc(&d_x_up, h_x_up.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_y_glu, size_t(T) * K * H * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_x_dn, h_x_dn.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_y_wr, size_t(T) * C * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_probs, h_probs.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess,
               "12f malloc routed buffers");
        CCHECK(cudaMemcpy(d_x_up, h_x_up.data(), h_x_up.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_x_dn, h_x_dn.data(), h_x_dn.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_probs, h_probs.data(), h_probs.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
               "12f copy routed buffers");

        ftq_epilogue swi{};
        ftq_epilogue_init(&swi);
        swi.glu_op = FTQ_GLU_SWIGLU;

        ftq_epilogue swi_packed = swi;
        swi_packed.flags = FTQ_EPI_PACKED_GATE_UP;

        ftq_moe_routed_op rop_glu{};
        ftq_moe_routed_op_init(&rop_glu);
        rop_glu.n_tokens = T;
        rop_glu.top_k = K;
        rop_glu.n_x_slots = 1u;
        rop_glu.output_mode = FTQ_MOE_OUT_SLOTS;
        rop_glu.prec_flags = FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
        rop_glu.x = ftq_buf_ptr(d_x_up, h_x_up.size() * sizeof(float));
        rop_glu.x_token_stride_bytes = uint64_t(C) * sizeof(float);
        rop_glu.ids = ftq_buf_ptr(d_ids, h_ids.size() * sizeof(int32_t));
        rop_glu.y = ftq_buf_ptr(d_y_glu, size_t(T) * K * H * sizeof(float));
        rop_glu.epilogue = &swi_packed;

        ftq_op_check_arg rchk{};
        ftq_op_check_arg_init(&rchk, FTQ_OP_MOE_ROUTED);
        rchk.moe_proj = ftq_proj(tbl_up, 0u);
        rchk.op_desc = &rop_glu;
        ftq_op_requirements rreq{};
        ftq_op_requirements_init(&rreq);
        CCHECK(ftq_op_check(ctx, &rchk, &rreq) == FTQ_OK && rreq.supported == 1u, "12f op_check packed_glu");
        void *d_rscr = nullptr;
        if (rreq.scratch_bytes > 0u) CCHECK(cudaMalloc(&d_rscr, size_t(rreq.scratch_bytes)) == cudaSuccess, "12f rscr");
        ftq_cmd rcmd = ftq_cmd_cuda(stream, d_rscr ? ftq_buf_ptr(d_rscr, rreq.scratch_bytes) : ftq_buf_null(), FTQ_CMD_DEFAULT);
        CCHECK(ftq_moe_routed(ctx, &rcmd, ftq_proj(tbl_up, 0u), &rop_glu) == FTQ_OK, "12f launch packed_glu");
        if (d_rscr) cudaFree(d_rscr);

        std::vector<float> got_glu(size_t(T) * K * H), ref_glu(size_t(T) * K * H, 0.0f);
        CCHECK(cudaMemcpy(got_glu.data(), d_y_glu, got_glu.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
               "12f d2h packed_glu");
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < K; ++k) {
                const int32_t eid = h_ids[size_t(t) * K + k];
                if (eid < 0) continue;
                std::vector<float> full_gu(R2, 0.0f);
                const ftq_tensor tv = enc_up_builtin[size_t(eid)].view();
                CCHECK(ftq_test::cpu_gemv_f32(&tv, &h_x_up[size_t(t) * C], full_gu.data(), nullptr) == FTQ_OK,
                       "12f cpu packed_glu ref");
                for (uint32_t h = 0; h < H; ++h) {
                    const float g = full_gu[h];
                    const float u = full_gu[H + h];
                    const float silu = g / (1.0f + std::exp(-g));
                    ref_glu[(size_t(t) * K + k) * H + h] = silu * u;
                }
            }
        }
        CCHECK(rel_l2_diff(ref_glu.data(), got_glu.data(), ref_glu.size()) < 3e-2,
               "12f packed_glu W8A8 E2M1 rel_l2");

        for (uint32_t n_tok : {1u, T}) {
            ftq_moe_routed_op rop_wr{};
            ftq_moe_routed_op_init(&rop_wr);
            rop_wr.n_tokens = n_tok;
            rop_wr.top_k = K;
            rop_wr.n_x_slots = K;
            rop_wr.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
            rop_wr.prec_flags = FTQ_PREC_ALLOW_FP16;
            rop_wr.x = ftq_buf_ptr(d_x_dn, size_t(n_tok) * K * H * sizeof(float));
            rop_wr.x_slot_stride_bytes = uint64_t(H) * sizeof(float);
            rop_wr.x_token_stride_bytes = uint64_t(K * H) * sizeof(float);
            rop_wr.ids = ftq_buf_ptr(d_ids, size_t(n_tok) * K * sizeof(int32_t));
            rop_wr.probs = ftq_buf_ptr(d_probs, size_t(n_tok) * K * sizeof(float));
            rop_wr.y = ftq_buf_ptr(d_y_wr, size_t(n_tok) * C * sizeof(float));

            rchk.moe_proj = ftq_proj(tbl_dn, 0u);
            rchk.op_desc = &rop_wr;
            ftq_op_requirements_init(&rreq);
            CCHECK(ftq_op_check(ctx, &rchk, &rreq) == FTQ_OK && rreq.supported == 1u, "12f op_check wr");
            void *d_wscr = nullptr;
            if (rreq.scratch_bytes > 0u) CCHECK(cudaMalloc(&d_wscr, size_t(rreq.scratch_bytes)) == cudaSuccess, "12f wscr");
            ftq_cmd wcmd = ftq_cmd_cuda(stream, d_wscr ? ftq_buf_ptr(d_wscr, rreq.scratch_bytes) : ftq_buf_null(), FTQ_CMD_DEFAULT);
            CCHECK(ftq_moe_routed(ctx, &wcmd, ftq_proj(tbl_dn, 0u), &rop_wr) == FTQ_OK, "12f launch wr");
            if (d_wscr) cudaFree(d_wscr);

            std::vector<float> got_wr(size_t(n_tok) * C), ref_wr(size_t(n_tok) * C, 0.0f);
            CCHECK(cudaMemcpy(got_wr.data(), d_y_wr, got_wr.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "12f d2h wr");
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int32_t eid = h_ids[size_t(t) * K + k];
                    if (eid < 0) continue;
                    std::vector<float> tmp(C, 0.0f);
                    const ftq_tensor tv = enc_dn_builtin[size_t(eid)].view();
                    CCHECK(ftq_test::cpu_gemv_f32(&tv, &h_x_dn[(size_t(t) * K + k) * H], tmp.data(), nullptr) == FTQ_OK,
                           "12f cpu wr ref");
                    const float p = h_probs[size_t(t) * K + k];
                    for (uint32_t c = 0; c < C; ++c) ref_wr[size_t(t) * C + c] += p * tmp[c];
                }
            }
            CCHECK(rel_l2_diff(ref_wr.data(), got_wr.data(), ref_wr.size()) < 4e-3,
                   "12f weighted_reduce E2M1 rel_l2");
        }

        /* Static MoE explicit E2M1 class validation (match + mismatch) & CUDA dynamic-mode contract */
        {
            ftq_moe_class_desc e2m1_cls{};
            CCHECK(ftq_moe_class_desc_from_header(blobs_dn[0].data(), &e2m1_cls) == FTQ_OK, "12f e2m1 class_desc");
            CCHECK(e2m1_cls.lut_kind == FTQ_LUT_E2M1_1024 && e2m1_cls.lut_id == FTQ_LUT_ID_E2M1_P1_UNROT,
                   "12f class E2M1_P1_UNROT");

            /* 1) STATIC table with matching explicit E2M1 pd.cls succeeds (with and without host_headers64) */
            ftq_moe_part_desc cls_pd{};
            ftq_moe_part_desc_init(&cls_pd);
            cls_pd.base = ftq_buf_ptr(d_dn, E * dn_sz);
            cls_pd.stride_bytes = dn_sz;
            cls_pd.cls = e2m1_cls;
            ftq_moe_table_desc cls_td{};
            ftq_moe_table_desc_init(&cls_td);
            cls_td.mode = FTQ_MOE_TABLE_STATIC;
            cls_td.n_slots = E;
            cls_td.n_parts = 1u;
            cls_td.parts = &cls_pd;
            ftq_moe_table *cls_tbl = nullptr;
            CCHECK(ftq_moe_table_create(ctx, &cls_td, &cls_tbl) == FTQ_OK && cls_tbl != nullptr,
                   "12f STATIC explicit E2M1 cls (dev headers)");
            ftq_moe_table_destroy(cls_tbl);
            cls_tbl = nullptr;

            /* 2) STATIC table with mismatched E2M1 lut_id in pd.cls is rejected with INVALID_ARG */
            cls_pd.cls.lut_id = FTQ_LUT_ID_E2M1_P1_ROT;
            cls_td.host_headers64 = hdrs_dn.data();
            CCHECK(ftq_moe_table_create(ctx, &cls_td, &cls_tbl) == FTQ_ERROR_INVALID_ARG && cls_tbl == nullptr,
                   "12f STATIC mismatched E2M1 lut_id -> INVALID_ARG");

            /* 3) CUDA does not expose FTQ_CAP_MOE_DYNAMIC (streaming uses FTQ_OP_MOE_GROUPED) */
            ftq_moe_part_desc dpd{};
            ftq_moe_part_desc_init(&dpd);
            dpd.cls = e2m1_cls;
            ftq_buf chunk = ftq_buf_ptr(d_dn, E * dn_sz);
            ftq_moe_table_desc dtd{};
            ftq_moe_table_desc_init(&dtd);
            dtd.mode = FTQ_MOE_TABLE_DYNAMIC;
            dtd.n_slots = E;
            dtd.n_parts = 1u;
            dtd.n_chunks = 1u;
            dtd.parts = &dpd;
            dtd.chunks = &chunk;
            ftq_moe_table *dtbl = nullptr;
            CCHECK(ftq_moe_table_create(ctx, &dtd, &dtbl) == FTQ_ERROR_UNSUPPORTED && dtbl == nullptr,
                   "12f CUDA DYNAMIC table -> UNSUPPORTED");
        }

        /* 4-expert shared Custom E2M1 LUT static MoE table: verify content deduplication! */
        {
            std::vector<SynthTensor> cust_slots;
            cust_slots.reserve(E);
            SynthTensor base_lut = make_custom_e2m1_tensor(C, H, FTQ_BPW_2_000, 0.0f, 0xFFu, 900u);
            std::vector<std::vector<uint8_t>> cblobs(E);
            std::vector<uint8_t> chdrs(E * 64u, 0u);
            for (uint32_t e = 0; e < E; ++e) {
                cust_slots.push_back(make_custom_e2m1_tensor(C, H, FTQ_BPW_2_000, 0.0f, 0xFFu, 900u + e));
                /* Share exact same custom 1024B E2M1 LUT bytes across all 4 slots */
                cust_slots.back().custom_lut = base_lut.custom_lut;
                cust_slots.back().lut_ptr = cust_slots.back().custom_lut.data();
                cust_slots.back().view.lut = cust_slots.back().lut_ptr;
                CCHECK(serialize_blob(cust_slots.back().view, cblobs[e]) == 0, "12f custom dedup serialize");
                std::memcpy(chdrs.data() + size_t(e) * 64u, cblobs[e].data(), 64u);
            }
            const size_t csz = cblobs[0].size();
            uint8_t *d_cust = nullptr;
            CCHECK(cudaMalloc(&d_cust, E * csz) == cudaSuccess, "12f custom dedup malloc");
            for (uint32_t e = 0; e < E; ++e) {
                CCHECK(cudaMemcpy(d_cust + size_t(e) * csz, cblobs[e].data(), csz, cudaMemcpyHostToDevice) == cudaSuccess,
                       "12f custom dedup upload");
            }

            ftq_moe_part_desc cpd{};
            ftq_moe_part_desc_init(&cpd);
            cpd.base = ftq_buf_ptr(d_cust, E * csz);
            cpd.stride_bytes = csz;
            ftq_moe_table_desc ctd{};
            ftq_moe_table_desc_init(&ctd);
            ctd.mode = FTQ_MOE_TABLE_STATIC;
            ctd.n_slots = E;
            ctd.n_parts = 1u;
            ctd.parts = &cpd;
            ctd.host_headers64 = chdrs.data();

#ifdef FTQ_TEST_COUNTERS
            const ftq_test_snapshot dedup_snap;
#endif
            ftq_moe_table *ctbl = nullptr;
            CCHECK(ftq_moe_table_create(ctx, &ctd, &ctbl) == FTQ_OK && ctbl != nullptr,
                   "12f create shared-custom-LUT MoE table");
#ifdef FTQ_TEST_COUNTERS
            /* 1 distinct custom LUT -> at most 3 sidecars (F32 + half2 + i8), NOT 4 * 3 = 12 */
            CCHECK(dedup_snap.delta(FTQ_TEST_LUT) > 0u && dedup_snap.delta(FTQ_TEST_LUT) <= 3u,
                   "12f content deduplication expands shared custom E2M1 LUT only once");
#endif
            ftq_moe_table_info cinfo{};
            ftq_moe_table_info_init(&cinfo);
            CCHECK(ftq_moe_table_get_info(ctbl, 0u, &cinfo) == FTQ_OK, "12f custom dedup info");
            CCHECK((cinfo.caps & FTQ_MOE_CAP_WEIGHTED_REDUCE) != 0u,
                   "12f shared custom E2M1 LUT preserves FTQ_MOE_CAP_WEIGHTED_REDUCE");

            ftq_moe_routed_op crop{};
            ftq_moe_routed_op_init(&crop);
            crop.n_tokens = 4u;
            crop.top_k = K;
            crop.n_x_slots = K;
            crop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
            crop.prec_flags = FTQ_PREC_ALLOW_FP16;
            crop.x = ftq_buf_ptr(d_x_dn, 4u * K * H * sizeof(float));
            crop.x_slot_stride_bytes = uint64_t(H) * sizeof(float);
            crop.x_token_stride_bytes = uint64_t(K * H) * sizeof(float);
            crop.ids = ftq_buf_ptr(d_ids, 4u * K * sizeof(int32_t));
            crop.probs = ftq_buf_ptr(d_probs, 4u * K * sizeof(float));
            crop.y = ftq_buf_ptr(d_y_wr, 4u * C * sizeof(float));
            void *d_cscr = nullptr;
            const uint64_t cscr_bytes = 1024ull * 1024ull;
            CCHECK(cudaMalloc(&d_cscr, cscr_bytes) == cudaSuccess, "12f cscr malloc");
            ftq_cmd ccmd = ftq_cmd_cuda(stream, ftq_buf_ptr(d_cscr, cscr_bytes), FTQ_CMD_DEFAULT);
            CCHECK(ftq_moe_routed(ctx, &ccmd, ftq_proj(ctbl, 0u), &crop) == FTQ_OK,
                   "12f shared custom E2M1 weighted_reduce");
            cudaFree(d_cscr);

            std::vector<float> got_c(4u * C), ref_c(4u * C, 0.0f);
            CCHECK(cudaMemcpy(got_c.data(), d_y_wr, got_c.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "12f custom dedup d2h");
            for (uint32_t t = 0; t < 4u; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int32_t eid = h_ids[size_t(t) * K + k];
                    if (eid < 0) continue;
                    std::vector<float> tmp(C, 0.0f);
                    CCHECK(ftq_test::cpu_gemv_f32(&cust_slots[size_t(eid)].view, &h_x_dn[(size_t(t) * K + k) * H],
                                                  tmp.data(), nullptr) == FTQ_OK,
                           "12f custom dedup cpu ref");
                    for (uint32_t c = 0; c < C; ++c) ref_c[size_t(t) * C + c] += h_probs[size_t(t) * K + k] * tmp[c];
                }
            }
            CCHECK(rel_l2_diff(ref_c.data(), got_c.data(), ref_c.size()) < 4e-3,
                   "12f shared custom E2M1 weighted_reduce parity");

            /* Mutate slot 1's custom LUT to a distinct valid E2M1 byte so uniform_lut_h2 becomes null */
            cust_slots[1].custom_lut[0] ^= 0x11u;
            CCHECK((cust_slots[1].custom_lut[0] & 0x88u) == 0u, "distinct custom LUT remains valid E2M1");
            CCHECK(serialize_blob(cust_slots[1].view, cblobs[1]) == 0, "12f distinct custom serialize");
            std::memcpy(chdrs.data() + 64u, cblobs[1].data(), 64u);
            CCHECK(cudaMemcpy(d_cust + csz, cblobs[1].data(), csz, cudaMemcpyHostToDevice) == cudaSuccess,
                   "12f distinct custom upload");
            ftq_moe_table *dtbl2 = nullptr;
            CCHECK(ftq_moe_table_create(ctx, &ctd, &dtbl2) == FTQ_OK && dtbl2 != nullptr,
                   "12f distinct custom E2M1 MoE table");
            ftq_moe_table_info dinfo2{};
            ftq_moe_table_info_init(&dinfo2);
            CCHECK(ftq_moe_table_get_info(dtbl2, 0u, &dinfo2) == FTQ_OK, "12f distinct custom info");
            CCHECK((dinfo2.caps & FTQ_MOE_CAP_WEIGHTED_REDUCE) == 0u,
                   "12f distinct custom E2M1 LUTs disable uniform WEIGHTED_REDUCE cap");
            ftq_moe_table_destroy(dtbl2);

            ftq_moe_table_destroy(ctbl);
            cudaFree(d_cust);
        }

        /* MOE_GROUPED with FTQ_LUT_E2M1_1024 (P1_UNROT & GAUSS_FIB), dual-SwiGLU, F32/F16/BLOCK_I8 */
        for (uint16_t glid : {uint16_t(FTQ_LUT_ID_E2M1_P1_UNROT), uint16_t(FTQ_LUT_ID_GAUSS_FIB)}) {
            const uint32_t Rg = 48u, Cg = 128u, G = 3u, Tg = 4u, ME = 5u;
            std::vector<ftq::OwnedTensor> hg, hu;
            std::vector<std::vector<uint8_t>> bg(G), bu(G);
            std::vector<float> Wg(size_t(Rg) * Cg), Wu(size_t(Rg) * Cg);
            for (uint32_t g = 0; g < G; ++g) {
                for (size_t i = 0; i < Wg.size(); ++i) {
                    Wg[i] = 0.25f * std::sin(float((g + 1u) * 19u + i * 3u));
                    Wu[i] = 0.25f * std::cos(float((g + 1u) * 23u + i * 5u));
                }
                hg.push_back(ftq::encode_f32(Wg.data(), Rg, Cg, FTQ_BPW_2_125, 0u,
                                             FTQ_QUALITY_FAST, &pool, &fast_eo,
                                             FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, glid));
                hu.push_back(ftq::encode_f32(Wu.data(), Rg, Cg, FTQ_BPW_2_125, 0u,
                                             FTQ_QUALITY_FAST, &pool, &fast_eo,
                                             FTQ_LUT_E2M1_1024, FTQ_SCALE_FP16, glid));
                CCHECK(serialize_blob(hg.back().view(), bg[g]) == 0 &&
                       serialize_blob(hu.back().view(), bu[g]) == 0,
                       "12f grouped E2M1 serialize");
            }
            ftq_moe_class_desc gcls{};
            CCHECK(ftq_moe_class_desc_from_header(bu[0].data(), &gcls) == FTQ_OK &&
                   gcls.lut_kind == FTQ_LUT_E2M1_1024 && gcls.lut_id == glid,
                   "12f grouped class_desc E2M1");

            const size_t gbsz = bu[0].size();
            const size_t gstride = (gbsz * 2u + 63u) & ~size_t(63u);
            const size_t up_off = (gbsz + 15u) & ~size_t(15u);
            uint8_t *d_garena = nullptr;
            CCHECK(cudaMalloc(&d_garena, G * gstride) == cudaSuccess, "12f grouped arena malloc");
            std::vector<const void *> h_pg(G), h_pu(G);
            for (uint32_t g = 0; g < G; ++g) {
                uint8_t *base = d_garena + size_t(g) * gstride;
                CCHECK(cudaMemcpy(base, bg[g].data(), gbsz, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(base + up_off, bu[g].data(), gbsz, cudaMemcpyHostToDevice) == cudaSuccess,
                       "12f grouped upload");
                h_pg[g] = base;
                h_pu[g] = base + up_off;
            }
            const int32_t h_st[G + 1u] = {0, 2, 3, 5};
            const int32_t h_tk[ME] = {0, 2, 1, 3, 0};
            const int32_t h_ds[ME] = {1, 0, 4, 2, 3};
            std::vector<float> h_gx(size_t(Tg) * Cg);
            std::vector<uint16_t> h_gx16(size_t(Tg) * Cg);
            for (size_t i = 0; i < h_gx.size(); ++i) {
                const float v = 0.25f * std::sin(float(i * 7 + 4));
                h_gx16[i] = f32_to_f16(v);
                h_gx[i] = f16_to_f32(h_gx16[i]);
            }

            const void **d_pg = nullptr, **d_pu = nullptr;
            int32_t *d_st = nullptr, *d_tk = nullptr, *d_ds = nullptr;
            float *d_gx = nullptr, *d_gy = nullptr;
            uint16_t *d_gx16 = nullptr, *d_gy16 = nullptr;
            CCHECK(cudaMalloc(&d_pg, G * sizeof(void *)) == cudaSuccess &&
                   cudaMalloc(&d_pu, G * sizeof(void *)) == cudaSuccess &&
                   cudaMalloc(&d_st, sizeof(h_st)) == cudaSuccess &&
                   cudaMalloc(&d_tk, sizeof(h_tk)) == cudaSuccess &&
                   cudaMalloc(&d_ds, sizeof(h_ds)) == cudaSuccess &&
                   cudaMalloc(&d_gx, h_gx.size() * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_gy, ME * Rg * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_gx16, h_gx16.size() * sizeof(uint16_t)) == cudaSuccess &&
                   cudaMalloc(&d_gy16, ME * Rg * sizeof(uint16_t)) == cudaSuccess,
                   "12f grouped buffers malloc");
            CCHECK(cudaMemcpy(d_pg, h_pg.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_pu, h_pu.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_st, h_st, sizeof(h_st), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_tk, h_tk, sizeof(h_tk), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_ds, h_ds, sizeof(h_ds), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_gx, h_gx.data(), h_gx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_gx16, h_gx16.data(), h_gx16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess,
                   "12f grouped buffers h2d");

            ftq_moe_grouped_op gop{};
            ftq_moe_grouped_op_init(&gop);
            gop.max_groups = G;
            gop.max_entries = ME;
            gop.x_rows = Tg;
            gop.y_rows = ME;
            gop.weight_class = gcls;
            gop.group_ptrs = ftq_buf_ptr(d_pu, G * sizeof(void *));
            gop.gate_group_ptrs = ftq_buf_ptr(d_pg, G * sizeof(void *));
            gop.group_starts = ftq_buf_ptr(d_st, sizeof(h_st));
            gop.entry_tok = ftq_buf_ptr(d_tk, sizeof(h_tk));
            gop.entry_dst = ftq_buf_ptr(d_ds, sizeof(h_ds));
            gop.x = ftq_buf_ptr(d_gx, h_gx.size() * sizeof(float));
            gop.y = ftq_buf_ptr(d_gy, ME * Rg * sizeof(float));
            gop.prec_flags = FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
            gop.epilogue = &swi;

            ftq_op_check_arg gchk{};
            ftq_op_check_arg_init(&gchk, FTQ_OP_MOE_GROUPED);
            gchk.op_desc = &gop;
            ftq_op_requirements greq{};
            ftq_op_requirements_init(&greq);
            CCHECK(ftq_op_check(ctx, &gchk, &greq) == FTQ_OK && greq.supported == 1u, "12f op_check grouped E2M1");

            void *d_gscr = nullptr;
            if (greq.scratch_bytes > 0u) CCHECK(cudaMalloc(&d_gscr, size_t(greq.scratch_bytes)) == cudaSuccess, "12f gscr");
            ftq_cmd gcmd = ftq_cmd_cuda(stream, d_gscr ? ftq_buf_ptr(d_gscr, greq.scratch_bytes) : ftq_buf_null(),
                                        FTQ_CMD_DEBUG_ASSERT_GRAPH);
            CCHECK(ftq_moe_grouped(ctx, &gcmd, &gop) == FTQ_OK, "12f grouped E2M1 F32 launch");
            if (d_gscr) cudaFree(d_gscr);

            std::vector<float> got_gf32(ME * Rg), ref_g(ME * Rg, 0.0f);
            CCHECK(cudaMemcpy(got_gf32.data(), d_gy, got_gf32.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "12f grouped d2h f32");
            for (uint32_t g = 0; g < G; ++g) {
                const ftq_tensor tv_u = hu[g].view(), tv_g = hg[g].view();
                for (int32_t e = h_st[g]; e < h_st[g + 1u]; ++e) {
                    CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_u, &tv_g, 1u,
                                                                &h_gx[size_t(h_tk[e]) * Cg], ptrdiff_t(Cg * sizeof(float)),
                                                                nullptr, nullptr, &swi,
                                                                &ref_g[size_t(h_ds[e]) * Rg], ptrdiff_t(Rg * sizeof(float)),
                                                                nullptr) == FTQ_OK,
                           "12f grouped cpu ref");
                }
            }
            CCHECK(rel_l2_diff(ref_g.data(), got_gf32.data(), ref_g.size()) < 4e-3,
                   "12f grouped E2M1 F32 parity");

            /* Grouped F16 I/O */
            gop.x_dtype = FTQ_DTYPE_F16;
            gop.y_dtype = FTQ_DTYPE_F16;
            gop.x = ftq_buf_ptr(d_gx16, h_gx16.size() * sizeof(uint16_t));
            gop.y = ftq_buf_ptr(d_gy16, ME * Rg * sizeof(uint16_t));
            ftq_op_requirements_init(&greq);
            CCHECK(ftq_op_check(ctx, &gchk, &greq) == FTQ_OK && greq.supported == 1u, "12f op_check grouped F16");
            void *d_gscr16 = nullptr;
            if (greq.scratch_bytes > 0u) CCHECK(cudaMalloc(&d_gscr16, size_t(greq.scratch_bytes)) == cudaSuccess, "12f gscr16");
            ftq_cmd gcmd16 = ftq_cmd_cuda(stream, d_gscr16 ? ftq_buf_ptr(d_gscr16, greq.scratch_bytes) : ftq_buf_null(),
                                          FTQ_CMD_DEBUG_ASSERT_GRAPH);
            CCHECK(ftq_moe_grouped(ctx, &gcmd16, &gop) == FTQ_OK, "12f grouped E2M1 F16 launch");
            if (d_gscr16) cudaFree(d_gscr16);

            std::vector<uint16_t> got_g16_raw(ME * Rg);
            std::vector<float> got_g16(ME * Rg);
            CCHECK(cudaMemcpy(got_g16_raw.data(), d_gy16, got_g16_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "12f grouped d2h f16");
            for (size_t i = 0; i < got_g16.size(); ++i) got_g16[i] = f16_to_f32(got_g16_raw[i]);
            CCHECK(rel_l2_diff(ref_g.data(), got_g16.data(), ref_g.size()) < 5e-3,
                   "12f grouped E2M1 F16 parity");

            /* Grouped BLOCK_I8 (q8_1) input + 100-iter FTQ_TEST_COUNTERS warm check on first glid */
            ftq_act_block_i8_desc bdesc{};
            ftq_act_block_i8_desc_init_q8_1(&bdesc);
            const uint32_t n_blk = Cg / bdesc.block_elems;
            const size_t blk_row_b = size_t(n_blk) * bdesc.block_bytes;
            std::vector<uint8_t> h_x_blk(size_t(Tg) * blk_row_b, 0u);
            std::vector<float> h_x_deq(size_t(Tg) * Cg, 0.0f);
            for (uint32_t t = 0; t < Tg; ++t) {
                for (uint32_t b = 0; b < n_blk; ++b) {
                    uint8_t *bp = &h_x_blk[size_t(t) * blk_row_b + size_t(b) * bdesc.block_bytes];
                    const uint16_t sc16 = f32_to_f16(0.05f * float(1u + ((t + b) % 4u)));
                    const float sc = f16_to_f32(sc16);
                    std::memcpy(bp + bdesc.scale_offset, &sc16, sizeof(sc16));
                    for (uint32_t k = 0; k < bdesc.block_elems; ++k) {
                        const int8_t qv = int8_t(((int(t * 7u + b * 11u + k * 5u) % 19) - 9) * 5);
                        std::memcpy(bp + bdesc.data_offset + k, &qv, 1);
                        h_x_deq[size_t(t) * Cg + size_t(b) * bdesc.block_elems + k] = sc * float(qv);
                    }
                }
            }
            uint8_t *d_x_blk = nullptr;
            CCHECK(cudaMalloc(&d_x_blk, h_x_blk.size()) == cudaSuccess &&
                   cudaMemcpy(d_x_blk, h_x_blk.data(), h_x_blk.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                   "12f grouped block_i8 upload");
            gop.x_dtype = FTQ_DTYPE_BLOCK_I8;
            gop.y_dtype = FTQ_DTYPE_F32;
            gop.act_block_i8 = &bdesc;
            gop.x = ftq_buf_ptr(d_x_blk, h_x_blk.size());
            gop.y = ftq_buf_ptr(d_gy, ME * Rg * sizeof(float));
            ftq_op_requirements_init(&greq);
            CCHECK(ftq_op_check(ctx, &gchk, &greq) == FTQ_OK && greq.supported == 1u, "12f op_check grouped block_i8");
            void *d_gscrb = nullptr;
            if (greq.scratch_bytes > 0u) CCHECK(cudaMalloc(&d_gscrb, size_t(greq.scratch_bytes)) == cudaSuccess, "12f gscrb");
            ftq_cmd gcmdb = ftq_cmd_cuda(stream, d_gscrb ? ftq_buf_ptr(d_gscrb, greq.scratch_bytes) : ftq_buf_null(),
                                         FTQ_CMD_DEBUG_ASSERT_GRAPH);
            CCHECK(ftq_moe_grouped(ctx, &gcmdb, &gop) == FTQ_OK, "12f grouped E2M1 block_i8 launch");

            std::vector<float> got_gb(ME * Rg), ref_gb(ME * Rg, 0.0f);
            CCHECK(cudaMemcpy(got_gb.data(), d_gy, got_gb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                   "12f grouped d2h block_i8");
            for (uint32_t g = 0; g < G; ++g) {
                const ftq_tensor tv_u = hu[g].view(), tv_g = hg[g].view();
                for (int32_t e = h_st[g]; e < h_st[g + 1u]; ++e) {
                    CCHECK(ftq_test::cpu_gemm_f32_with_epilogue(&tv_u, &tv_g, 1u,
                                                                &h_x_deq[size_t(h_tk[e]) * Cg], ptrdiff_t(Cg * sizeof(float)),
                                                                nullptr, nullptr, &swi,
                                                                &ref_gb[size_t(h_ds[e]) * Rg], ptrdiff_t(Rg * sizeof(float)),
                                                                nullptr) == FTQ_OK,
                           "12f grouped block_i8 cpu ref");
                }
            }
            CCHECK(rel_l2_diff(ref_gb.data(), got_gb.data(), ref_gb.size()) < 4e-3,
                   "12f grouped E2M1 BLOCK_I8 parity");

#ifdef FTQ_TEST_COUNTERS
            if (glid == FTQ_LUT_ID_E2M1_P1_UNROT) {
                const ftq_tensor tv0 = hu[0].view();
                ftq_weight *w_warm = nullptr;
                CCHECK(bind_host_tensor(ctx, &tv0, &w_warm) == FTQ_OK, "12g warm bind");
                float *d_decw = nullptr;
                int32_t h_rid0 = 0;
                int32_t *d_rid0 = nullptr;
                void *d_wscr_warm = nullptr;
                const uint64_t wscr_warm_bytes = 2ull * 1024ull * 1024ull;
                CCHECK(cudaMalloc(&d_decw, size_t(Rg) * Cg * sizeof(float)) == cudaSuccess &&
                       cudaMalloc(&d_rid0, sizeof(int32_t)) == cudaSuccess &&
                       cudaMalloc(&d_wscr_warm, wscr_warm_bytes) == cudaSuccess &&
                       cudaMemcpy(d_rid0, &h_rid0, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess,
                       "12g warm alloc");
                const ftq_buf wscr_warm_buf = ftq_buf_ptr(d_wscr_warm, wscr_warm_bytes);
                ftq_cmd cmd_warm = ftq_cmd_cuda(stream, wscr_warm_buf, FTQ_CMD_DEFAULT);

                ftq_decode_op dopw{};
                ftq_decode_op_init(&dopw);
                dopw.dst_dtype = FTQ_DTYPE_F32;
                dopw.domain = FTQ_DOMAIN_LOGICAL;
                dopw.dst = ftq_buf_ptr(d_decw, size_t(Rg) * Cg * sizeof(float));
                dopw.dst_row_stride_bytes = uint64_t(Cg) * sizeof(float);

                ftq_get_rows_op gropw{};
                ftq_get_rows_op_init(&gropw);
                gropw.n_rows = 1u;
                gropw.dst_dtype = FTQ_DTYPE_F32;
                gropw.row_ids = ftq_buf_ptr(d_rid0, sizeof(int32_t));
                gropw.dst = ftq_buf_ptr(d_decw, Cg * sizeof(float));
                gropw.dst_row_stride_bytes = uint64_t(Cg) * sizeof(float);

                ftq_moe_routed_op wrop{};
                ftq_moe_routed_op_init(&wrop);
                wrop.n_tokens = 1u;
                wrop.top_k = K;
                wrop.n_x_slots = K;
                wrop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                wrop.prec_flags = FTQ_PREC_ALLOW_FP16;
                wrop.x = ftq_buf_ptr(d_x_dn, K * H * sizeof(float));
                wrop.x_slot_stride_bytes = uint64_t(H) * sizeof(float);
                wrop.x_token_stride_bytes = uint64_t(K * H) * sizeof(float);
                wrop.ids = ftq_buf_ptr(d_ids, K * sizeof(int32_t));
                wrop.probs = ftq_buf_ptr(d_probs, K * sizeof(float));
                wrop.y = ftq_buf_ptr(d_y_wr, C * sizeof(float));

                /* Warm-up pass */
                CCHECK(ftq_decode(ctx, &cmd_warm, w_warm, &dopw) == FTQ_OK &&
                       ftq_get_rows(ctx, &cmd_warm, w_warm, &gropw) == FTQ_OK &&
                       cuda_linear_device(ctx, stream, w_warm, 1u, d_gx, FTQ_DTYPE_F32, ptrdiff_t(Cg * sizeof(float)),
                                          d_gy, FTQ_DTYPE_F32, ptrdiff_t(Rg * sizeof(float)),
                                          FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT, wscr_warm_buf) == FTQ_OK &&
                       cuda_linear_device(ctx, stream, w_warm, Tg, d_gx, FTQ_DTYPE_F32, ptrdiff_t(Cg * sizeof(float)),
                                          d_gy, FTQ_DTYPE_F32, ptrdiff_t(Rg * sizeof(float)),
                                          FTQ_PREC_ALLOW_W8A8, nullptr, FTQ_CMD_DEFAULT, wscr_warm_buf) == FTQ_OK &&
                       ftq_moe_routed(ctx, &cmd_warm, ftq_proj(tbl_dn, 0u), &wrop) == FTQ_OK &&
                       ftq_moe_grouped(ctx, &gcmdb, &gop) == FTQ_OK &&
                       cudaStreamSynchronize(stream) == cudaSuccess,
                       "12g warm-up pass");

                const ftq_test_snapshot warm;
                for (int rep = 0; rep < 100; ++rep) {
                    CCHECK(ftq_decode(ctx, &cmd_warm, w_warm, &dopw) == FTQ_OK &&
                           ftq_get_rows(ctx, &cmd_warm, w_warm, &gropw) == FTQ_OK &&
                           cuda_linear_device(ctx, stream, w_warm, 1u, d_gx, FTQ_DTYPE_F32, ptrdiff_t(Cg * sizeof(float)),
                                              d_gy, FTQ_DTYPE_F32, ptrdiff_t(Rg * sizeof(float)),
                                              FTQ_PREC_ALLOW_FP16, nullptr, FTQ_CMD_DEFAULT, wscr_warm_buf) == FTQ_OK &&
                           cuda_linear_device(ctx, stream, w_warm, Tg, d_gx, FTQ_DTYPE_F32, ptrdiff_t(Cg * sizeof(float)),
                                              d_gy, FTQ_DTYPE_F32, ptrdiff_t(Rg * sizeof(float)),
                                              FTQ_PREC_ALLOW_W8A8, nullptr, FTQ_CMD_DEFAULT, wscr_warm_buf) == FTQ_OK &&
                           ftq_moe_routed(ctx, &cmd_warm, ftq_proj(tbl_dn, 0u), &wrop) == FTQ_OK &&
                           ftq_moe_grouped(ctx, &gcmdb, &gop) == FTQ_OK,
                           "12g 100-iter steady-state loop");
                }
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "12g 100-iter sync");
                CCHECK(warm.delta(FTQ_TEST_LUT) == 0u && warm.steady("CUDA-E2M1"),
                       "12g 100-iter zero warm LUT/rebind counters");

                cudaFree(d_wscr_warm);
                cudaFree(d_rid0);
                cudaFree(d_decw);
                ftq_weight_destroy(w_warm);
            }
#endif

            if (d_gscrb) cudaFree(d_gscrb);
            cudaFree(d_x_blk);
            cudaFree(d_gy16);
            cudaFree(d_gx16);
            cudaFree(d_gy);
            cudaFree(d_gx);
            cudaFree(d_ds);
            cudaFree(d_tk);
            cudaFree(d_st);
            cudaFree(d_pu);
            cudaFree(d_pg);
            cudaFree(d_garena);
        }

        cudaFree(d_ids);
        cudaFree(d_probs);
        cudaFree(d_y_wr);
        cudaFree(d_x_dn);
        cudaFree(d_y_glu);
        cudaFree(d_x_up);
        ftq_moe_table_destroy(tbl_dn);
        ftq_moe_table_destroy(tbl_up);
        cudaFree(d_dn);
        cudaFree(d_up);
    }

    cudaStreamDestroy(stream);
    return 0;
}

} // namespace

int ftq_test_cuda_passthrough(void) {
    const uint32_t R = 16u;
    const uint32_t C = 32u;

    ftq_format fmt{};
    ftq_format_init_mxfp4(&fmt, R, C);
    CHECK(ftq_format_validate(&fmt) == FTQ_OK, "mxfp4 format valid");

    ftq_buffer_sizes sz{};
    CHECK(ftq_encode_sizes(&fmt, nullptr, &sz) == FTQ_OK, "mxfp4 encode_sizes");
    CHECK(sz.payload_bytes == uint64_t(R) * (C / 2u), "mxfp4 payload bytes");
    CHECK(sz.scales_bytes == uint64_t(R) * (C / 32u), "mxfp4 scales bytes");
    CHECK(sz.lut_bytes == 0u, "mxfp4 lut bytes == 0");

    std::vector<uint8_t> h_payload(size_t(sz.payload_bytes), 0x27u);
    std::vector<uint8_t> h_scales(size_t(sz.scales_bytes), 127u);

    ftq_section_spans spans{};
    spans.payload = h_payload.data();
    spans.payload_bytes = sz.payload_bytes;
    spans.scales = h_scales.data();
    spans.scales_bytes = sz.scales_bytes;

    ftq_tensor tv{};
    CHECK(ftq_tensor_from_sections(&fmt, &spans, &tv) == FTQ_OK, "mxfp4 tensor_from_sections");
    CHECK(tv.lut == nullptr, "mxfp4 tensor lut == NULL");

    std::vector<uint8_t> h_blob;
    if (serialize_blob(tv, h_blob) != 0) return 1;
    CHECK(h_blob.size() >= FTQ1_WIRE_HEADER_SIZE, "mxfp4 blob size >= header");

    ftq_ctx *ctx = nullptr;
    CHECK(ftq_ctx_create_cuda(0, &ctx) == FTQ_OK && ctx != nullptr, "ftq_ctx_create_cuda(0)");

    uint8_t *d_blob = nullptr;
    uint8_t *d_payload = nullptr;
    uint8_t *d_scales = nullptr;

    auto cleanup = [&]() {
        if (d_scales) cudaFree(d_scales);
        if (d_payload) cudaFree(d_payload);
        if (d_blob) cudaFree(d_blob);
        if (ctx) ftq_ctx_destroy(ctx);
    };

    if (cudaMalloc(&d_blob, h_blob.size()) != cudaSuccess ||
        cudaMalloc(&d_payload, h_payload.size()) != cudaSuccess ||
        cudaMalloc(&d_scales, h_scales.size()) != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "FAIL [%s:%d]: cudaMalloc failed\n", __FILE__, __LINE__);
        return 1;
    }
    if (cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_payload, h_payload.data(), h_payload.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        std::fprintf(stderr, "FAIL [%s:%d]: cudaMemcpy H2D failed\n", __FILE__, __LINE__);
        return 1;
    }

    int rc = 0;
    auto check_eq = [&](bool cond, const char *msg) {
        if (!cond && rc == 0) {
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);
            rc = 1;
        }
    };

    /* 1. ftq_weight_bind(FROM_HOST_TENSOR, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_weight *w = nullptr;
        ftq_status st = bind_host_tensor(ctx, &tv, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind FROM_HOST_TENSOR MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    /* 2. ftq_weight_bind(FROM_SECTIONS, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_sections sec{};
        ftq_sections_init(&sec);
        sec.payload = ftq_buf_ptr(d_payload, uint64_t(h_payload.size()));
        sec.scales = ftq_buf_ptr(d_scales, uint64_t(h_scales.size()));
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_SECTIONS;
        bd.fmt = &fmt;
        bd.sections = &sec;
        ftq_weight *w = nullptr;
        ftq_status st = ftq_weight_bind(ctx, &bd, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind FROM_SECTIONS MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    /* 3. ftq_weight_bind(BLOB + host_hdr64, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_weight *w = nullptr;
        ftq_status st = bind_dev_blob(ctx, d_blob, uint64_t(h_blob.size()),
                                      h_blob.data(), FTQ_BIND_DEFAULT, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind BLOB + host_hdr64 MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    /* 4. ftq_weight_bind(BLOB, host_hdr64=NULL, MXFP4) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_weight *w = nullptr;
        ftq_status st = bind_dev_blob(ctx, d_blob, uint64_t(h_blob.size()),
                                      nullptr, FTQ_BIND_DEFAULT, &w);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && w == nullptr,
                 "weight_bind BLOB host_hdr64=NULL MXFP4 -> UNSUPPORTED");
        if (w) ftq_weight_destroy(w);
    }

    ftq_buf chunk_buf = ftq_buf_ptr(d_blob, uint64_t(h_blob.size()));
    ftq_moe_class_desc pt_cls{};
    ftq_moe_class_desc_init_passthrough(&pt_cls, R, C, FTQ_PT_E2M1_MXFP4, FTQ_SCALE_E8M0, 1u, 32u);

    /* 5. ftq_moe_table_create(STATIC, PT class) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        pd.cls = pt_cls;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = h_blob.data();
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC PT class -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 6. ftq_moe_table_create(STATIC, OPT_PT_W8A8) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = h_blob.data();
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC OPT_PT_W8A8 -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 7. ftq_moe_table_create(STATIC, host_hdr64 PT) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = h_blob.data();
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC host_hdr64 PT -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 8. ftq_moe_table_create(STATIC, dev hdr PT) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.base = chunk_buf;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.parts = &pd;
        td.host_headers64 = nullptr;
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create STATIC dev hdr PT -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 9. ftq_moe_table_create(DYNAMIC, PT class) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.cls = pt_cls;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.n_chunks = 1u;
        td.parts = &pd;
        td.chunks = &chunk_buf;
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create DYNAMIC PT class -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 10. ftq_moe_table_create(DYNAMIC, OPT_PT_W8A8) -> FTQ_ERROR_UNSUPPORTED */
    {
        ftq_moe_part_desc pd{};
        ftq_moe_part_desc_init(&pd);
        pd.cls = pt_cls;
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.flags = FTQ_MOE_TABLE_OPT_PT_W8A8;
        td.n_slots = 1u;
        td.n_parts = 1u;
        td.n_chunks = 1u;
        td.parts = &pd;
        td.chunks = &chunk_buf;
        ftq_moe_table *tbl = nullptr;
        ftq_status st = ftq_moe_table_create(ctx, &td, &tbl);
        check_eq(st == FTQ_ERROR_UNSUPPORTED && tbl == nullptr,
                 "moe_table_create DYNAMIC OPT_PT_W8A8 -> UNSUPPORTED");
        if (tbl) ftq_moe_table_destroy(tbl);
    }

    /* 11. ftq_op_check(FTQ_OP_MOE_GROUPED, MXFP4) -> FTQ_OK, supported=0, reject=UNSUPPORTED */
    {
        ftq_moe_grouped_op gop{};
        ftq_moe_grouped_op_init(&gop);
        gop.weight_class = pt_cls;
        ftq_op_check_arg arg{};
        ftq_op_check_arg_init(&arg, FTQ_OP_MOE_GROUPED);
        arg.op_desc = &gop;
        ftq_op_requirements req{};
        ftq_op_requirements_init(&req);
        ftq_status st = ftq_op_check(ctx, &arg, &req);
        check_eq(st == FTQ_OK && req.supported == 0u && req.reject_reason == FTQ_ERROR_UNSUPPORTED,
                 "op_check MOE_GROUPED MXFP4 -> OK supported=0 UNSUPPORTED");
    }

    /* 12. Full production FTQ_LUT_E2M1_1024 CUDA coverage (corrupt-nibble guards, built-in IDs 1..6 + custom,
     *     fb 0..6, nc==32 & nc!=32, VAR_RATE, ROW_TILE, Split-K + CUDA Graph, Dense GLU, binary16/I8 overflow,
     *     MOE_ROUTED + custom-LUT dedup, MOE_GROUPED, and 100-iter warm FTQ_TEST_COUNTERS) */
    if (rc == 0) {
        if (verify_e2m1_cuda_end_to_end(ctx) != 0) {
            rc = 1;
        }
    }

    cleanup();
    if (rc == 0) {
        std::printf("[PASS] test_ftq_cuda_passthrough: 11/11 CUDA PT guards + full FTQ_LUT_E2M1_1024 CUDA suite passed\n");
    }
    return rc;
}
