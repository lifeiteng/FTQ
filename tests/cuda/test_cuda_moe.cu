// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

int ftq_test_cuda_moe(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;

    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "moe cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "moe stream create");

    /* 9b. MoE ftq_cuda_moe_table_from_device_blobs & ftq_cuda_moe_gemm_f32_device */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        /* Build 16 heterogeneous experts (R=64, C=128) covering all LUTs, rates, var-rate, custom, rotations, overflow, and large fine_delta */
        const uint32_t E = 16u, R = 64u, C = 128u;
        std::vector<SynthTensor> synth_holders;
        std::vector<ftq::OwnedTensor> enc_holders;
        synth_holders.reserve(8);
        enc_holders.reserve(16);
        std::vector<ftq_tensor> slot_views(E);
        std::vector<bool> slot_is_w8a8(E, false);
        std::vector<bool> slot_is_fp16_safe(E, true);
        std::vector<float> W((size_t)R * C);
        std::mt19937 rng_m(9001u);
        std::normal_distribution<float> nd_m(0.0f, 0.25f);

        for (uint32_t e = 0; e < E; ++e) {
            for (float &v : W) v = nd_m(rng_m);
            if (e < 4u) {
                const uint16_t rs[4] = {16u, 22u, 32u, 44u};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, rs[e], 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                                      (e == 1u) ? FTQ_LUT_INT8_512 : FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e < 7u) {
                const uint32_t rots[3] = {FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 32u, rots[e - 4u], FTQ_QUALITY_FAST,
                                                      &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e < 10u) {
                const uint32_t rflags[3] = {0u, FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 40u, rflags[e - 7u], FTQ_QUALITY_FAST,
                                                      &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = false; /* FP16 LUT tier */
            } else if (e == 10u) {
                uint16_t mix_q3[4] = {16u, 32u, 44u, 22u};
                ftq_encode_opts vo = eo;
                vo.row_rates_q3 = mix_q3;
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 32u, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST,
                                                      &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e == 11u) {
                synth_holders.push_back(make_synth_tensor(R, C, 32u, FTQ_LUT_INT8_1024, 0.1f, 95, 700u + e));
                slot_views[e] = synth_holders.back().view; /* off-grid custom LUT -> !w8a8 */
                slot_is_w8a8[e] = false;
            } else if (e == 12u) {
                /* Crafted +159 overflow expert: fine_delta=1.0 (half_step=32), lut=127, scale=2.0 -> 159 * (1/64) * 2.0 = +4.96875 */
                synth_holders.emplace_back();
                SynthTensor &st = synth_holders.back();
                ftq_format_init(&st.fmt, R, C, 28u); /* nc=40, fb=1 */
                st.fmt.flags = FTQ_F_CUSTOM_LUT;
                st.fmt.lut_kind = FTQ_LUT_INT8_1024;
                st.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                st.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.fmt.scale_kind = FTQ_SCALE_FP32;
                st.fmt.fine_delta = 1.0f;
                ftq_buffer_sizes bsz{};
                ftq_encode_sizes(&st.fmt, nullptr, &bsz);
                ftq_rate_spec sp28{};
                ftq_rate_info(28u, &sp28);
                st.payload.assign(bsz.payload_bytes, 0u);
                uint16_t log_bit = 0x0004u; /* col 2 = +159 */
                std::memcpy(st.payload.data() + size_t(sp28.coarse_words) * 4u, &log_bit, 2);
                /* Fill tiles beyond (0,0) and LUT entries beyond state 0 with well-conditioned zero-mean data */
                uint64_t rng12 = 0x517cc1b727220a95ULL;
                for (size_t i = size_t(sp28.tile_bytes); i < st.payload.size(); ++i) {
                    rng12 ^= rng12 >> 12;
                    rng12 ^= rng12 << 25;
                    rng12 ^= rng12 >> 27;
                    st.payload[i] = uint8_t((rng12 * 0x2545F4914F6CDD1DULL) >> 56);
                }
                st.custom_lut.resize(bsz.lut_bytes);
                std::fill_n(st.custom_lut.begin(), std::min<size_t>(4u, bsz.lut_bytes), uint8_t(127u));
                for (size_t i = 4u; i < bsz.lut_bytes; ++i) {
                    st.custom_lut[i] = uint8_t((i * 37u + 11u) % 128u); /* Positive-quadrant INT8 magnitudes [0..127] */
                }
                st.scales.resize(size_t(R) * 4u);
                for (uint32_t r = 0; r < R; ++r) {
                    float sc = 2.0f;
                    std::memcpy(st.scales.data() + size_t(r) * 4u, &sc, 4);
                }
                st.view.fmt = st.fmt;
                st.view.payload = st.payload.data();
                st.view.payload_bytes = st.payload.size();
                st.view.scales = st.scales.data();
                st.view.scales_bytes = st.scales.size();
                st.view.lut = st.custom_lut.data();
                slot_views[e] = st.view;
                slot_is_w8a8[e] = false; /* overflow disables W8A8 -> falls back to FP16/F32 without clipping */
            } else if (e == 13u) {
                /* Large normalized fine_delta (>65504) -> forces F32 SIMT tier even under ALLOW_W8A8 | ALLOW_FP16 */
                synth_holders.emplace_back();
                SynthTensor &st = synth_holders.back();
                ftq_format_init(&st.fmt, R, C, 28u);
                st.fmt.flags = FTQ_F_CUSTOM_LUT;
                st.fmt.lut_kind = FTQ_LUT_FP16_1024;
                st.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                st.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.fmt.scale_kind = FTQ_SCALE_FP32;
                st.fmt.fine_delta = 160000.0f;
                ftq_buffer_sizes bsz{};
                ftq_encode_sizes(&st.fmt, nullptr, &bsz);
                st.payload.assign(bsz.payload_bytes, 0u);
                st.custom_lut.assign(bsz.lut_bytes, 0u);
                st.scales.resize(size_t(R) * 4u);
                for (uint32_t r = 0; r < R; ++r) {
                    float sc = 1e-4f;
                    std::memcpy(st.scales.data() + size_t(r) * 4u, &sc, 4);
                }
                st.view.fmt = st.fmt;
                st.view.payload = st.payload.data();
                st.view.payload_bytes = st.payload.size();
                st.view.scales = st.scales.data();
                st.view.scales_bytes = st.scales.size();
                st.view.lut = st.custom_lut.data();
                slot_views[e] = st.view;
                slot_is_w8a8[e] = false;
                slot_is_fp16_safe[e] = false; /* pure F32 SIMT tier */
            } else {
                const uint32_t fls[2] = {FTQ_F_ROT_BOTH_128, 0u};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, (e == 14u) ? 22u : 32u, fls[e - 14u],
                                                      FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            }
        }

        std::vector<std::vector<uint8_t>> blobs(E);
        std::vector<uint8_t> h_headers(size_t(E) * 64u, 0u);
        size_t max_blob_sz = 0, tight_total_sz = 0;
        for (uint32_t e = 0; e < E; ++e) {
            if (serialize_blob(slot_views[e], blobs[e]) != 0) return 1;
            CCHECK((blobs[e].size() & 7u) == 0u, "hetero blob_bytes must be 8B aligned for tight packing");
            std::memcpy(h_headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
            max_blob_sz = std::max(max_blob_sz, blobs[e].size());
            tight_total_sz += blobs[e].size();
        }

        const uint64_t padded_stride = ((uint64_t(max_blob_sz) + 128ull + 63ull) & ~63ull);
        std::vector<uint8_t> h_strided(size_t(E) * size_t(padded_stride), 0xA5u);
        std::vector<uint8_t> h_tight(tight_total_sz, 0u);
        size_t cur_tight = 0;
        for (uint32_t e = 0; e < E; ++e) {
            std::memcpy(h_strided.data() + size_t(e) * size_t(padded_stride), blobs[e].data(), blobs[e].size());
            std::memcpy(h_tight.data() + cur_tight, blobs[e].data(), blobs[e].size());
            cur_tight += blobs[e].size();
        }

        uint8_t *d_strided = nullptr, *d_tight = nullptr;
        CCHECK(cudaMalloc(&d_strided, h_strided.size()) == cudaSuccess, "moe malloc strided");
        CCHECK(cudaMalloc(&d_tight, h_tight.size()) == cudaSuccess, "moe malloc tight");
        CCHECK(cudaMemcpyAsync(d_strided, h_strided.data(), h_strided.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d strided");
        CCHECK(cudaMemcpyAsync(d_tight, h_tight.data(), h_tight.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d tight");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe h2d sync");

        ftq_cuda_moe_table *tbl_strided = nullptr, *tbl_tight = nullptr;
        CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, h_headers.data(), d_strided, padded_stride, &tbl_strided) == FTQ_OK, "moe table strided");
        CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, h_headers.data(), d_tight, 0ull, &tbl_tight) == FTQ_OK, "moe table tight");

        /* Check ABI/argument validation errors on moe_gemm_f32_device */
        {
            struct ExtDesc {
                ftq_moe_gemm_desc d{};
                uint8_t extra[8]{};
            } ext;
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc);
            ext.d.n_tokens = 0u;
            ext.d.top_k = 0u;
            ext.d.n_x_slots = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_OK, "moe zero n_tokens");
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc) - 4u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_E_ABI_MISMATCH, "moe small struct_size -> ABI_MISMATCH");
            ext.d.struct_size = sizeof(ExtDesc);
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_OK, "moe larger struct zero tail -> OK");
            ext.extra[3] = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_E_UNSUPPORTED, "moe non-zero tail -> UNSUPPORTED");
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc);
            ext.d.flags = (1u << 9);
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_E_UNSUPPORTED, "moe unknown flag -> UNSUPPORTED");
            ext.d.flags = 0u;
            ext.d.n_tokens = 2u;
            ext.d.top_k = 4u;
            ext.d.n_x_slots = 3u;
            int32_t dummy_i = 0;
            float dummy_f = 0.0f;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_E_INVALID_ARG, "moe non-divisor n_x_slots -> INVALID_ARG");
            ext.d.n_x_slots = 1u;
            ext.d.n_logical_experts = 0u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, &dummy_i, &dummy_f, &dummy_f, stream) == FTQ_E_INVALID_ARG, "moe map!=null with n_logical==0 -> INVALID_ARG");
            ext.d.ids_slot_stride_bytes = 2ull;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_E_BAD_ALIGNMENT, "moe ids alignment -> BAD_ALIGNMENT");
            ext.d.ids_slot_stride_bytes = 0ull;
            ext.d.n_tokens = UINT32_MAX;
            ext.d.top_k = 2u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_E_BAD_SHAPE, "moe n_pairs overflow -> BAD_SHAPE");
        }

        auto run_moe_case = [&](ftq_cuda_moe_table *tbl, const std::vector<ftq_tensor> &views,
                                uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
                                uint32_t n_logical_experts, const int32_t *h_e2s,
                                const std::vector<int32_t> &route_pattern,
                                uint64_t ids_slot_b, uint64_t ids_tok_b,
                                uint64_t x_slot_b, uint64_t x_tok_b,
                                uint64_t y_slot_b, uint64_t y_tok_b,
                                uint32_t flags, float x_scale, double tol,
                                bool use_large_on_non_w8_only, bool check_overflow159,
                                const char *tag) -> int {
            const uint32_t rows = views[0].fmt.rows, cols = views[0].fmt.cols;
            const uint64_t eff_ids_slot_e = (ids_slot_b ? ids_slot_b : sizeof(int32_t)) / sizeof(int32_t);
            const uint64_t eff_ids_tok_e  = (ids_tok_b  ? ids_tok_b  : uint64_t(top_k) * eff_ids_slot_e * sizeof(int32_t)) / sizeof(int32_t);
            const uint64_t eff_x_slot_e   = (x_slot_b   ? x_slot_b   : uint64_t(cols) * sizeof(float)) / sizeof(float);
            const uint64_t eff_x_tok_e    = (x_tok_b    ? x_tok_b    : uint64_t(n_x_slots) * eff_x_slot_e * sizeof(float)) / sizeof(float);
            const uint64_t eff_y_slot_e   = (y_slot_b   ? y_slot_b   : uint64_t(rows) * sizeof(float)) / sizeof(float);
            const uint64_t eff_y_tok_e    = (y_tok_b    ? y_tok_b    : uint64_t(top_k) * eff_y_slot_e * sizeof(float)) / sizeof(float);

            std::vector<int32_t> h_ids(size_t(n_tokens) * size_t(eff_ids_tok_e) + 8u, -999);
            std::vector<float> h_x(size_t(n_tokens) * size_t(eff_x_tok_e) + 8u, 0.0f);
            std::vector<float> h_y(size_t(n_tokens) * size_t(eff_y_tok_e) + 8u, -1234.5f);
            std::vector<float> ref_y(size_t(n_tokens) * size_t(top_k) * rows, -1234.5f);
            std::vector<int32_t> resolved_slot(size_t(n_tokens) * top_k, -1);

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t xs = 0; xs < n_x_slots; ++xs) {
                    for (uint32_t c = 0; c < cols; ++c) {
                        float v = 0.0f;
                        if (check_overflow159 && c == 2u) {
                            v = x_scale;
                        } else if (!check_overflow159) {
                            v = x_scale * (0.55f * std::sin(float(c * 5u + t * 11u + xs * 7u + 1u)) +
                                           0.25f * std::cos(float(c * 3u + t * 17u)));
                        }
                        h_x[size_t(t) * eff_x_tok_e + size_t(xs) * eff_x_slot_e + c] = v;
                    }
                }
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t id = route_pattern[(size_t(t) * top_k + s) % route_pattern.size()];
                    h_ids[size_t(t) * eff_ids_tok_e + size_t(s) * eff_ids_slot_e] = id;
                    int32_t slot = id;
                    if (h_e2s) {
                        slot = (id >= 0 && uint32_t(id) < n_logical_experts) ? h_e2s[id] : -1;
                    }
                    if (slot < 0 || uint32_t(slot) >= uint32_t(views.size())) {
                        slot = -1;
                    }
                    resolved_slot[size_t(t) * top_k + s] = slot;
                    if (slot >= 0) {
                        uint32_t xs = s % n_x_slots;
                        const float *xp = &h_x[size_t(t) * eff_x_tok_e + size_t(xs) * eff_x_slot_e];
                        CCHECK(ftq_gemv_f32(&views[slot], xp, &ref_y[(size_t(t) * top_k + s) * rows], nullptr) == FTQ_OK, tag);
                    } else if (!(flags & FTQ_MOE_SKIP_MISSING)) {
                        std::fill_n(&ref_y[(size_t(t) * top_k + s) * rows], rows, 0.0f);
                    }
                }
            }
            (void)use_large_on_non_w8_only;

            int32_t *d_ids = nullptr, *d_e2s = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "moe malloc ids");
            CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "moe malloc x");
            CCHECK(cudaMalloc(&d_y, h_y.size() * sizeof(float)) == cudaSuccess, "moe malloc y");
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d ids");
            CCHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d x");
            CCHECK(cudaMemcpyAsync(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d y");
            if (h_e2s && n_logical_experts > 0u) {
                CCHECK(cudaMalloc(&d_e2s, n_logical_experts * sizeof(int32_t)) == cudaSuccess, "moe malloc e2s");
                CCHECK(cudaMemcpyAsync(d_e2s, h_e2s, n_logical_experts * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d e2s");
            }

            ftq_moe_gemm_desc desc{};
            desc.struct_size = sizeof(desc);
            desc.flags = flags;
            desc.n_tokens = n_tokens;
            desc.top_k = top_k;
            desc.n_x_slots = n_x_slots;
            desc.n_logical_experts = h_e2s ? n_logical_experts : 0u;
            desc.ids_slot_stride_bytes = ids_slot_b;
            desc.ids_token_stride_bytes = ids_tok_b;
            desc.x_slot_stride_bytes = x_slot_b;
            desc.x_token_stride_bytes = x_tok_b;
            desc.y_slot_stride_bytes = y_slot_b;
            desc.y_token_stride_bytes = y_tok_b;

            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl, &desc, d_ids, d_e2s, d_x, d_y, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe d2h y");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe sync");

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t slot = resolved_slot[size_t(t) * top_k + s];
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = h_y[size_t(t) * eff_y_tok_e + size_t(s) * eff_y_slot_e + r];
                        float rv = ref_y[(size_t(t) * top_k + s) * rows + r];
                        CCHECK(std::isfinite(gv), tag);
                        if (slot < 0) {
                            CCHECK(gv == rv, tag); /* either exact 0.0f or preserved -1234.5f */
                        } else if (check_overflow159 && r == 0u) {
                            CCHECK(std::fabs(gv - 4.96875f) < 1e-2f, "moe overflow +159 avoids clipping");
                        } else {
                            double d = double(gv) - double(rv);
                            err2 += d * d;
                            norm2 += double(rv) * double(rv);
                        }
                    }
                    if (slot >= 0 && !check_overflow159) {
                        double rel = std::sqrt(err2 / (norm2 + 1e-12));
                        if (rel >= tol) {
                            std::fprintf(stderr, "FAIL detail [%s] t=%u s=%u slot=%d rel=%.6e tol=%.3e\n", tag, t, s, slot, rel, tol);
                        }
                        CCHECK(rel < tol, tag);
                    }
                }
            }

            if (d_e2s) cudaFree(d_e2s);
            cudaFree(d_y);
            cudaFree(d_x);
            cudaFree(d_ids);
            return 0;
        };

        /* Strided + tight table across all 4 flag combos, n_x_slots={1,2,4}, indirection, non-tight strides, SKIP_MISSING, overflow +159 */
        std::vector<int32_t> h_e2s(24, -1);
        for (uint32_t e = 0; e < E; ++e) h_e2s[e] = int32_t(e);
        h_e2s[16] = 0; /* duplicate alias */
        h_e2s[17] = 12; /* overflow slot alias */
        h_e2s[18] = -1; /* mapped missing */
        h_e2s[19] = 13; /* large fine_delta slot */
        std::vector<int32_t> route_mix = {
            0, 7, 13, 12,   1, -1, 16, 23,   4, 8, 10, 11,   2, 5, 6, 9,
            14, 15, 18, 19, 3, 3, 17, 100
        };
        std::vector<int32_t> route_all_neg = {-1, -5, 99, 18};
        std::vector<int32_t> route_non_w8 = {7, 8, 9, 11, 12, 13, -1, 19};
        std::vector<int32_t> route_ovf159 = {12, 17, -1, 12};

        /* 1) FTQ_GEMM_DEFAULT (pure F32) with |x| = 70000 (>65504) on strided & tight tables */
        for (uint32_t B : {1u, 5u, 40u}) {
            if (run_moe_case(tbl_strided, slot_views, B, 4u, 2u, 24u, h_e2s.data(), route_mix,
                             0, 0, 0, 0, 0, 0, FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, false, false, "moe strided pure-f32 >65504") != 0) return 1;
        }
        if (run_moe_case(tbl_tight, slot_views, 16u, 4u, 1u, 0u, nullptr,
                         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                         8ull, 40ull, (C + 4u) * sizeof(float), 0ull, (R + 3u) * sizeof(float), 0ull,
                         FTQ_GEMM_DEFAULT | FTQ_MOE_SKIP_MISSING, 70000.0f, 1e-4, false, false, "moe tight non-tight strides skip_missing") != 0) return 1;

        /* 2) FTQ_GEMM_ALLOW_FP16 */
        if (run_moe_case(tbl_strided, slot_views, 35u, 4u, 4u, 24u, h_e2s.data(), route_mix,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_FP16, 1.0f, 4e-3, false, false, "moe allow_fp16") != 0) return 1;

        /* 3) FTQ_GEMM_ALLOW_W8A8 WITHOUT ALLOW_FP16: non-W8 slots fall back to pure-F32 (survive |x|>65504!) */
        if (run_moe_case(tbl_strided, slot_views, 35u, 4u, 2u, 24u, h_e2s.data(), route_non_w8,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8, 70000.0f, 1e-4, true, false, "moe allow_w8a8 -> f32 fallback >65504") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 40u, 4u, 2u, 24u, h_e2s.data(), route_mix,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8, 1.0f, 2e-2, false, false, "moe allow_w8a8 hetero") != 0) return 1;

        /* 4) FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16 3-tier dispatch across M = 1,2,4,5,16,40,65 & all n_x_slots={1,2,4} */
        for (uint32_t B : {1u, 2u, 4u, 5u, 16u, 40u, 65u}) {
            uint32_t nx = (B == 1u) ? 1u : ((B == 4u || B == 40u) ? 2u : 4u);
            if (run_moe_case(tbl_strided, slot_views, B, 4u, nx, 24u, h_e2s.data(), route_mix,
                             0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 2e-2, false, false, "moe 3-tier M sweep") != 0) return 1;
        }
        if (run_moe_case(tbl_strided, slot_views, 40u, 4u, 1u, 24u, h_e2s.data(), route_ovf159,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 1e-2, false, true, "moe +159 ovf slot") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 5u, 4u, 2u, 24u, h_e2s.data(), route_all_neg,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_DEFAULT, 1.0f, 1e-4, false, false, "moe all-neg zeroing") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 5u, 4u, 2u, 24u, h_e2s.data(), route_all_neg,
                         0, 0, 0, 0, 0, 0, FTQ_MOE_SKIP_MISSING, 1.0f, 1e-4, false, false, "moe all-neg skip_missing") != 0) return 1;

        ftq_cuda_moe_table_destroy(tbl_strided);
        ftq_cuda_moe_table_destroy(tbl_tight);
        cudaFree(d_strided);
        cudaFree(d_tight);

        /* 5) Odd shape (137, 195) with rotations + M = 5, 35 */
        {
            const uint32_t OR = 137u, OC = 195u, OE = 4u;
            std::vector<float> Wo((size_t)OR * OC);
            std::vector<ftq::OwnedTensor> eodd;
            std::vector<ftq_tensor> vodd(OE);
            const uint32_t oflags[4] = {0u, FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
            std::vector<uint8_t> oheaders(size_t(OE) * 64u);
            std::vector<std::vector<uint8_t>> oblobs(OE);
            size_t omax = 0;
            for (uint32_t e = 0; e < OE; ++e) {
                for (float &v : Wo) v = nd_m(rng_m);
                eodd.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, oflags[e], FTQ_QUALITY_FAST,
                                               &pool, &eo, (e == 2u) ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                vodd[e] = eodd.back().view();
                if (serialize_blob(vodd[e], oblobs[e]) != 0) return 1;
                std::memcpy(oheaders.data() + size_t(e) * 64u, oblobs[e].data(), 64u);
                omax = std::max(omax, oblobs[e].size());
            }
            const uint64_t ostride = (uint64_t(omax) + 63ull) & ~63ull;
            std::vector<uint8_t> h_odd(size_t(OE) * size_t(ostride), 0u);
            for (uint32_t e = 0; e < OE; ++e) std::memcpy(h_odd.data() + size_t(e) * size_t(ostride), oblobs[e].data(), oblobs[e].size());
            uint8_t *d_odd = nullptr;
            CCHECK(cudaMalloc(&d_odd, h_odd.size()) == cudaSuccess, "odd malloc");
            CCHECK(cudaMemcpyAsync(d_odd, h_odd.data(), h_odd.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "odd h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "odd sync");
            ftq_cuda_moe_table *tbl_odd = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, OE, oheaders.data(), d_odd, ostride, &tbl_odd) == FTQ_OK, "odd moe table");
            for (uint32_t B : {5u, 35u}) {
                if (run_moe_case(tbl_odd, vodd, B, 4u, 2u, 0u, nullptr, {0, 1, 2, 3, 3, -1, 0, 2},
                                 0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 2e-2, false, false, "moe odd 137x195 rot") != 0) return 1;
            }
            /* MoE ROT_IN coherent +/-6000 & +/-2^122 (>= 5 pairs per slot -> genuinely hits bucket 1 FP16 MMA!) */
            {
                const uint32_t B = 20u, K = 2u; /* 40 pairs across 4 slots => 10 pairs/slot >= 5 */
                std::vector<int32_t> h_ids(B * K);
                std::vector<float> h_x((size_t)B * OC, 0.0f), h_y((size_t)B * K * OR, -1.0f), ref_y((size_t)B * K * OR, 0.0f);
                for (uint32_t t = 0; t < B; ++t) {
                    const uint8_t *sg = vodd[3].signs_in; /* slot 3 has ROT_BOTH_128 */
                    for (uint32_t c = 0; c < OC; ++c) {
                        bool neg = sg ? (((sg[c / 8u] >> (c & 7u)) & 1u) != 0u) : ((c & 1u) != 0u);
                        float amp = (t == 0u) ? 0.5f : 6000.0f;
                        h_x[(size_t)t * OC + c] = neg ? -amp : amp;
                    }
                    for (uint32_t s = 0; s < K; ++s) {
                        int32_t slot = int32_t((t * K + s) & 3u);
                        h_ids[(size_t)t * K + s] = slot;
                        CCHECK(ftq_gemv_f32(&vodd[slot], &h_x[(size_t)t * OC], &ref_y[((size_t)t * K + s) * OR], nullptr) == FTQ_OK, "moe coherent ref");
                    }
                }
                int32_t *d_ids_c = nullptr;
                float *d_x_c = nullptr, *d_y_c = nullptr;
                CCHECK(cudaMalloc(&d_ids_c, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "moe coh malloc ids");
                CCHECK(cudaMalloc(&d_x_c, h_x.size() * sizeof(float)) == cudaSuccess, "moe coh malloc x");
                CCHECK(cudaMalloc(&d_y_c, h_y.size() * sizeof(float)) == cudaSuccess, "moe coh malloc y");
                CCHECK(cudaMemcpyAsync(d_ids_c, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe coh h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_c, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe coh h2d x");
                ftq_moe_gemm_desc d_coh{};
                d_coh.struct_size = sizeof(d_coh);
                d_coh.flags = FTQ_GEMM_ALLOW_FP16;
                d_coh.n_tokens = B;
                d_coh.top_k = K;
                d_coh.n_x_slots = 1u;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_odd, &d_coh, d_ids_c, nullptr, d_x_c, d_y_c, stream) == FTQ_OK, "moe coherent allow_fp16");
                CCHECK(cudaMemcpyAsync(h_y.data(), d_y_c, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe coh d2h y");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe coh sync");
                for (uint32_t p = 0; p < B * K; ++p) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < OR; ++r) {
                        float gv = h_y[(size_t)p * OR + r];
                        CCHECK(std::isfinite(gv), "moe coherent finite");
                        double rv = double(ref_y[(size_t)p * OR + r]);
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe coherent rel_err");
                }
                cudaFree(d_y_c); cudaFree(d_x_c); cudaFree(d_ids_c);
            }
            /* MoE unrotated >65504 (unique_f16 path, 10 pairs/slot >= 5) + MoE rotated +/-2^122 extreme scale */
            {
                const uint32_t UE = 2u, UB = 10u, UK = 2u; /* 20 pairs across 2 slots => 10 pairs/slot */
                std::vector<ftq::OwnedTensor> eun;
                std::vector<ftq_tensor> vun(UE);
                std::vector<std::vector<uint8_t>> ublobs(UE);
                std::vector<uint8_t> uheaders(UE * 64u);
                size_t umax = 0u;
                for (uint32_t e = 0; e < UE; ++e) {
                    for (float &v : Wo) v = 1e-4f * nd_m(rng_m);
                    eun.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    vun[e] = eun.back().view();
                    if (serialize_blob(vun[e], ublobs[e]) != 0) return 1;
                    std::memcpy(uheaders.data() + size_t(e) * 64u, ublobs[e].data(), 64u);
                    umax = std::max(umax, ublobs[e].size());
                }
                const uint64_t ustride = (uint64_t(umax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_un(UE * size_t(ustride), 0u);
                for (uint32_t e = 0; e < UE; ++e) std::memcpy(h_un.data() + size_t(e) * size_t(ustride), ublobs[e].data(), ublobs[e].size());
                uint8_t *d_un = nullptr;
                CCHECK(cudaMalloc(&d_un, h_un.size()) == cudaSuccess, "unrot moe malloc");
                CCHECK(cudaMemcpyAsync(d_un, h_un.data(), h_un.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "unrot moe h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "unrot moe sync");
                ftq_cuda_moe_table *tbl_un = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, UE, uheaders.data(), d_un, ustride, &tbl_un) == FTQ_OK, "unrot moe tbl");
                if (run_moe_case(tbl_un, vun, UB, UK, 1u, 0u, nullptr, {0, 1},
                                 0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, false, false, "moe unrot 70000 allow_fp16") != 0) return 1;
                ftq_cuda_moe_table_destroy(tbl_un);
                cudaFree(d_un);

                /* Rotated +/-2^122 extreme MoE test against double decoded reference */
                std::vector<ftq::OwnedTensor> erot_ex;
                std::vector<ftq_tensor> vrot_ex(UE);
                std::vector<std::vector<float>> w_dec_ex(UE, std::vector<float>((size_t)OR * OC));
                std::vector<std::vector<uint8_t>> rblobs(UE);
                std::vector<uint8_t> rheaders(UE * 64u);
                size_t rmax = 0u;
                for (uint32_t e = 0; e < UE; ++e) {
                    for (float &v : Wo) v = 1e-4f * nd_m(rng_m);
                    erot_ex.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    vrot_ex[e] = erot_ex.back().view();
                    CCHECK(ftq_decode_f32(&vrot_ex[e], 0, 0, w_dec_ex[e].data(), OC * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode rot ex");
                    if (serialize_blob(vrot_ex[e], rblobs[e]) != 0) return 1;
                    std::memcpy(rheaders.data() + size_t(e) * 64u, rblobs[e].data(), 64u);
                    rmax = std::max(rmax, rblobs[e].size());
                }
                const uint64_t rstride = (uint64_t(rmax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_rex(UE * size_t(rstride), 0u);
                for (uint32_t e = 0; e < UE; ++e) std::memcpy(h_rex.data() + size_t(e) * size_t(rstride), rblobs[e].data(), rblobs[e].size());
                uint8_t *d_rex = nullptr;
                CCHECK(cudaMalloc(&d_rex, h_rex.size()) == cudaSuccess, "rot ex malloc");
                CCHECK(cudaMemcpyAsync(d_rex, h_rex.data(), h_rex.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot ex sync");
                ftq_cuda_moe_table *tbl_rex = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, UE, rheaders.data(), d_rex, rstride, &tbl_rex) == FTQ_OK, "rot ex tbl");

                std::vector<int32_t> h_ids(UB * UK);
                std::vector<float> h_x((size_t)UB * OC), h_y((size_t)UB * UK * OR, 0.0f);
                const float amp_ex = std::ldexp(1.0f, 122);
                const uint8_t *sg_ex = vrot_ex[1].signs_in;
                for (uint32_t t = 0; t < UB; ++t) {
                    for (uint32_t c = 0; c < OC; ++c) {
                        bool neg = ((sg_ex[c / 8u] >> (c & 7u)) & 1u) != 0u;
                        float amp = (t == 0u) ? 0.5f : amp_ex;
                        h_x[(size_t)t * OC + c] = neg ? -amp : amp;
                    }
                    h_ids[(size_t)t * UK + 0u] = 0;
                    h_ids[(size_t)t * UK + 1u] = 1;
                }
                int32_t *d_ids_ex = nullptr; float *d_x_ex = nullptr, *d_y_ex = nullptr;
                CCHECK(cudaMalloc(&d_ids_ex, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "rot ex ids");
                CCHECK(cudaMalloc(&d_x_ex, h_x.size() * sizeof(float)) == cudaSuccess, "rot ex x");
                CCHECK(cudaMalloc(&d_y_ex, h_y.size() * sizeof(float)) == cudaSuccess, "rot ex y");
                CCHECK(cudaMemcpyAsync(d_ids_ex, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_ex, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d x");
                ftq_moe_gemm_desc d_ex{};
                d_ex.struct_size = sizeof(d_ex);
                d_ex.flags = FTQ_GEMM_ALLOW_FP16;
                d_ex.n_tokens = UB; d_ex.top_k = UK; d_ex.n_x_slots = 1u;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_rex, &d_ex, d_ids_ex, nullptr, d_x_ex, d_y_ex, stream) == FTQ_OK, "moe 2^122 allow_fp16");
                CCHECK(cudaMemcpyAsync(h_y.data(), d_y_ex, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot ex d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot ex sync2");
                for (uint32_t t = 0; t < UB; ++t) {
                    for (uint32_t s = 0; s < UK; ++s) {
                        uint32_t slot = uint32_t(h_ids[(size_t)t * UK + s]);
                        double err2 = 0.0, norm2 = 0.0;
                        for (uint32_t r = 0; r < OR; ++r) {
                            double rv = 0.0;
                            for (uint32_t c = 0; c < OC; ++c) rv += double(w_dec_ex[slot][(size_t)r * OC + c]) * double(h_x[(size_t)t * OC + c]);
                            float gv = h_y[((size_t)t * UK + s) * OR + r];
                            CCHECK(std::isfinite(gv), "moe 2^122 finite");
                            double d = double(gv) - rv;
                            err2 += d * d;
                            norm2 += rv * rv;
                        }
                        CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe 2^122 rel_err");
                    }
                }
                cudaFree(d_y_ex); cudaFree(d_x_ex); cudaFree(d_ids_ex);
                ftq_cuda_moe_table_destroy(tbl_rex);
                cudaFree(d_rex);
            }
            ftq_cuda_moe_table_destroy(tbl_odd);
            cudaFree(d_odd);
        }

        /* 6) Aliased d_x == d_y (in-place overlap with ROT_OUT & -1 IDs on square 128x128) */
        {
            const uint32_t SR = 128u, SC = 128u, SE = 4u, B = 5u, TK = 4u;
            std::vector<float> Ws((size_t)SR * SC);
            std::vector<ftq::OwnedTensor> esq;
            std::vector<ftq_tensor> vsq(SE);
            std::vector<uint8_t> sheaders(size_t(SE) * 64u);
            std::vector<std::vector<uint8_t>> sblobs(SE);
            size_t smax = 0;
            const uint32_t sflags[4] = {FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128, 0u, FTQ_F_ROT_IN_128};
            for (uint32_t e = 0; e < SE; ++e) {
                for (float &v : Ws) v = nd_m(rng_m);
                esq.push_back(ftq::encode_f32(Ws.data(), SR, SC, 32u, sflags[e], FTQ_QUALITY_FAST,
                                              &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                vsq[e] = esq.back().view();
                if (serialize_blob(vsq[e], sblobs[e]) != 0) return 1;
                std::memcpy(sheaders.data() + size_t(e) * 64u, sblobs[e].data(), 64u);
                smax = std::max(smax, sblobs[e].size());
            }
            const uint64_t sstride = (uint64_t(smax) + 63ull) & ~63ull;
            std::vector<uint8_t> h_sq(size_t(SE) * size_t(sstride), 0u);
            for (uint32_t e = 0; e < SE; ++e) std::memcpy(h_sq.data() + size_t(e) * size_t(sstride), sblobs[e].data(), sblobs[e].size());
            uint8_t *d_sq = nullptr;
            CCHECK(cudaMalloc(&d_sq, h_sq.size()) == cudaSuccess, "sq malloc");
            CCHECK(cudaMemcpyAsync(d_sq, h_sq.data(), h_sq.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sq sync");
            ftq_cuda_moe_table *tbl_sq = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, SE, sheaders.data(), d_sq, sstride, &tbl_sq) == FTQ_OK, "sq moe table");

            std::vector<int32_t> h_ids(size_t(B) * TK);
            std::vector<float> h_buf(size_t(B) * TK * SC), h_out(h_buf.size()), ref_out(h_buf.size(), 0.0f);
            for (size_t i = 0; i < h_buf.size(); ++i) h_buf[i] = 0.4f * std::sin(float(i * 7u + 3u));
            const int32_t pat[4] = {0, -1, 1, 3};
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t s = 0; s < TK; ++s) {
                    int32_t id = pat[(t + s) & 3u];
                    h_ids[size_t(t) * TK + s] = id;
                    if (id >= 0) {
                        CCHECK(ftq_gemv_f32(&vsq[id], &h_buf[(size_t(t) * TK + s) * SC],
                                            &ref_out[(size_t(t) * TK + s) * SR], nullptr) == FTQ_OK, "sq cpu ref");
                    }
                }
            }
            int32_t *d_ids = nullptr;
            float *d_buf = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "sq ids");
            CCHECK(cudaMalloc(&d_buf, h_buf.size() * sizeof(float)) == cudaSuccess, "sq buf");
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d ids");
            CCHECK(cudaMemcpyAsync(d_buf, h_buf.data(), h_buf.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d buf");

            ftq_moe_gemm_desc desc{};
            desc.struct_size = sizeof(desc);
            desc.flags = FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
            desc.n_tokens = B;
            desc.top_k = TK;
            desc.n_x_slots = TK;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_sq, &desc, d_ids, nullptr, d_buf, d_buf, stream) == FTQ_OK, "sq moe inplace");
            CCHECK(cudaMemcpyAsync(h_out.data(), d_buf, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "sq d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sq sync");
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t s = 0; s < TK; ++s) {
                    int32_t id = h_ids[size_t(t) * TK + s];
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < SR; ++r) {
                        float gv = h_out[(size_t(t) * TK + s) * SR + r];
                        float rv = ref_out[(size_t(t) * TK + s) * SR + r];
                        if (id < 0) CCHECK(gv == 0.0f, "sq inplace neg id zero");
                        double d = double(gv) - double(rv);
                        err2 += d * d;
                        norm2 += double(rv) * double(rv);
                    }
                    if (id >= 0) CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 2e-2, "sq moe inplace parity");
                }
            }
            cudaFree(d_buf);
            cudaFree(d_ids);
            ftq_cuda_moe_table_destroy(tbl_sq);
            cudaFree(d_sq);
        }
    }

    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 9. Stage 2 ftq_cuda_gemm_f32_device & MoE (heterogeneous, 3-tier, routing, tight/strided, overlap, +159, odd) verified\n");
    return 0;
}

