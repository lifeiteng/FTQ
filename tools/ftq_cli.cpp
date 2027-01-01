// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

static void usage() {
    printf("ftq-cli v%s — Flexible Trellis Quantization CLI\n", ftq_version_string());
    printf("Usage:\n");
    printf("  ftq-cli info                         Show CPU ISA and full 57-rate 1.0..8.0 bpw table\n");
    printf("  ftq-cli bench <rows> <cols> <bpw> [--rot] [--e2m1] [--lut-id <id>] [--refine <n>]\n");
    printf("                                       Encode/decode/GEMV quick benchmark on synthetic uniform weights\n");
}

int main(int argc, char **argv) {
    try {
        if (argc < 2 || std::strcmp(argv[1], "info") == 0) {
            printf("FTQ v%s (ABI %u, Format %u) | CPU ISA features = 0x%x\n",
                   ftq_version_string(), ftq_abi_version(), FTQ_FORMAT_VERSION, ftq_cpu_features());
            printf("%-8s %-8s %-6s %-10s %-11s %-18s\n",
                   "BPW", "rate_q3", "nc", "fine_bits", "tile_bytes", "default_fine_delta");
            for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
                ftq_rate_spec rs{};
                ftq_rate_info(q3, &rs);
                printf("%-8.3f %-8u %-6u %-10u %-11u %-18.4f\n",
                       q3 / 8.0, q3, rs.nc, rs.fine_bits, rs.tile_bytes, rs.default_delta);
            }
            return 0;
        }
        if (std::strcmp(argv[1], "bench") == 0 && argc >= 5) {
            unsigned long r_in = std::strtoul(argv[2], nullptr, 10);
            unsigned long c_in = std::strtoul(argv[3], nullptr, 10);
            double bpw = std::atof(argv[4]);
            if (r_in == 0 || c_in == 0 || r_in > 65536 || c_in > 65536 || bpw < 1.0 || bpw > 8.0) {
                fprintf(stderr, "Invalid bench arguments: rows/cols must be in [1..65536], bpw in [1.0..8.0]\n");
                return 1;
            }
            bool enable_rot = false;
            bool use_e2m1 = false;
            uint16_t explicit_lut_id = 0u;
            int refine_override = -1;
            for (int ai = 5; ai < argc; ++ai) {
                if (std::strcmp(argv[ai], "--rot") == 0) enable_rot = true;
                else if (std::strcmp(argv[ai], "--e2m1") == 0) use_e2m1 = true;
                else if (std::strcmp(argv[ai], "--lut-id") == 0 && ai + 1 < argc) {
                    const char *arg = argv[++ai];
                    char *end = nullptr;
                    errno = 0;
                    unsigned long v = std::strtoul(arg, &end, 10);
                    if (errno != 0 || !end || *end != '\0' || arg[0] == '-' || v > 65535ul) {
                        fprintf(stderr, "Invalid --lut-id: must be an integer in [0..65535]\n");
                        return 1;
                    }
                    explicit_lut_id = (uint16_t)v;
                } else if (std::strcmp(argv[ai], "--refine") == 0 && ai + 1 < argc) {
                    const char *arg = argv[++ai];
                    char *end = nullptr;
                    errno = 0;
                    long v = std::strtol(arg, &end, 10);
                    if (errno != 0 || !end || *end != '\0' || v < 0l || v > 1024l) {
                        fprintf(stderr, "Invalid --refine: must be an integer in [0..1024]\n");
                        return 1;
                    }
                    refine_override = (int)v;
                }
            }
            uint32_t R = (uint32_t)r_in;
            uint32_t C = (uint32_t)c_in;
            uint16_t q3 = (uint16_t)std::llround(bpw * 8.0);
            ftq::ThreadPool pool(4);
            std::vector<float> W((size_t)R * C), Wrec((size_t)R * C), x(C, 0.1f), y(R);
            uint64_t s = 42;
            for (float &v : W) {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                v = ((s >> 40) / 16777216.0f - 0.5f) * 2.0f;
            }
            ftq_encode_opts opts{};
            ftq_encode_opts_init(&opts);
            opts.quality = FTQ_QUALITY_BALANCED;
            if (refine_override >= 0) opts.refine_iters = (uint32_t)refine_override;
            const uint8_t lkind = use_e2m1 ? FTQ_LUT_E2M1_1024 : FTQ_LUT_DEFAULT;
            auto t0 = std::chrono::steady_clock::now();
            auto enc = ftq::encode_f32(W.data(), R, C, q3, enable_rot ? FTQ_FLAG_ROT_BOTH_128 : 0u,
                                       FTQ_QUALITY_BALANCED, &pool, &opts, lkind, FTQ_SCALE_FP16, explicit_lut_id);
            auto t1 = std::chrono::steady_clock::now();
            auto tv = enc.view();
            auto ctx = ftq::Context::create_cpu(4u);
            ftq_weight_bind_desc bdesc{};
            ftq_weight_bind_desc_init(&bdesc);
            bdesc.flags = FTQ_BIND_FROM_HOST_TENSOR;
            bdesc.host_tensor = &tv;
            auto w = ftq::Weight::bind(ctx.raw(), bdesc);

            ftq_decode_op dop{};
            ftq_decode_op_init(&dop);
            dop.dst_dtype = FTQ_DTYPE_F32;
            dop.domain = FTQ_DOMAIN_LOGICAL;
            dop.dst = ftq_buf_ptr(Wrec.data(), uint64_t(Wrec.size()) * sizeof(float));
            dop.dst_row_stride_bytes = uint64_t(C) * sizeof(float);
            ftq::check(ftq_decode(ctx.raw(), nullptr, w.raw(), &dop));
            auto t2 = std::chrono::steady_clock::now();

            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = 1u;
            lop.x_dtype = FTQ_DTYPE_F32;
            lop.y_dtype = FTQ_DTYPE_F32;
            lop.x = ftq_buf_ptr(x.data(), uint64_t(x.size()) * sizeof(float));
            lop.y = ftq_buf_ptr(y.data(), uint64_t(y.size()) * sizeof(float));
            ftq::check(ftq_linear(ctx.raw(), nullptr, w.raw(), &lop));
            auto t3 = std::chrono::steady_clock::now();

            double sig = 0, err = 0;
            for (size_t i = 0; i < W.size(); i++) {
                sig += (double)W[i] * W[i];
                double d = W[i] - Wrec[i];
                err += d * d;
            }
            double y_ref = 0.0, y_got = 0.0;
            for (uint32_t c = 0; c < C; c++) y_ref += (double)Wrec[c] * x[c];
            y_got = y[0];
            double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            double gemv_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
            printf("FTQ %ux%u @ %.3f bpw (q3=%u, lut_kind=%u, lut_id=%u): SNR = %.3f dB | payload = %zu B | enc=%.2f ms dec=%.2f ms gemv=%.2f ms (|y0-ref|=%.2e)\n",
                   R, C, q3 / 8.0, q3, enc.fmt.lut_kind, enc.fmt.lut_id, 10.0 * std::log10(sig / (err + 1e-30)),
                   enc.payload.size(), enc_ms, dec_ms, gemv_ms, std::fabs(y_got - y_ref));
            return 0;
        }
        usage();
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "ftq-cli error: %s\n", e.what());
        return 1;
    }
}
