// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_efficiency.hpp"

#include <chrono>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

template <typename T>
bool parse_csv_ints(const std::string &s, std::vector<T> &out) {
    out.clear();
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) return false;
        char *end = nullptr;
        const unsigned long val = std::strtoul(item.c_str(), &end, 10);
        if (!end || *end != '\0' || val == 0ul) return false;
        out.push_back(static_cast<T>(val));
    }
    return !out.empty();
}

void print_usage(const char *prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --suite      all | row-tile | moe-rot | dense | efficiency        (default: all)\n"
        "  --backend    all | auto | cpu | metal | cuda | vulkan (default: all)\n"
        "  --preset     qwen4 | ngram | small           (default: qwen4)\n"
        "  --vocab      N                               (override embedding rows)\n"
        "  --dim        N                               (override embedding cols)\n"
        "  --batches    b1,b2,...                       (default: 1,8,32,128,512,2048)\n"
        "  --rates      q1,q2,...                       (row-tile rate_q3, default: 16,24,32)\n"
        "  --experts    N                               (MoE slot count, default: 64)\n"
        "  --topk       N                               (MoE top_k, default: 8)\n"
        "  --rows       N                               (MoE input-rot rows, default: 1024)\n"
        "  --cols       N                               (MoE input-rot cols, default: 2048)\n"
        "  --tokens     t1,t2,...                       (MoE token batches, default: 1,4,16,64,256)\n"
        "  --moe-rates  q1,q2,...                       (MoE rate_q3, default: 24,32)\n"
        "  --mode       w8a8 | fp16 | f32               (MoE compute mode, default: w8a8)\n"
        "  --threads    N                               (CPU pool threads, default: 4)\n"
        "  --warmup     N                               (warmup runs, default: 3)\n"
        "  --iters      N                               (timed runs, default: 15)\n"
        "  --cold-mb    N                               (cache flush size in MB, default: 256)\n"
        "  --gpu          ID                              (CUDA device id, default: 0)\n"
        "  --vk-device    ID                              (Vulkan device id, default: auto)\n"
        "  --device-uuid  UUID                            (Vulkan 32-hex device UUID)\n",
        prog);
}

const std::vector<float> &fp16_lut() {
    static const std::vector<float> lut = [] {
        std::vector<float> t(65536u, 0.0f);
        for (uint32_t h = 0; h < 65536u; ++h) {
            const uint32_t s = (h & 0x8000u) << 16;
            const uint32_t e = (h >> 10) & 0x1Fu;
            const uint32_t m = h & 0x03FFu;
            uint32_t u = 0;
            if (e == 0u) {
                if (m == 0u) {
                    u = s;
                } else {
                    int shift = 0;
                    uint32_t mm = m;
                    while ((mm & 0x0400u) == 0u) {
                        mm <<= 1;
                        ++shift;
                    }
                    const uint32_t exp = uint32_t(127 - 15 + 1 - shift);
                    u = s | (exp << 23) | ((mm & 0x03FFu) << 13);
                }
            } else if (e == 31u) {
                u = s | 0x7F800000u | (m << 13);
            } else {
                u = s | ((e + 112u) << 23) | (m << 13);
            }
            std::memcpy(&t[h], &u, sizeof(float));
        }
        return t;
    }();
    return lut;
}

void gather_fp16_rows_cpu(
    const uint16_t *table, uint32_t dim, const int32_t *ids, uint32_t n_rows,
    float *dst, uint32_t threads) {
    const float *lut = fp16_lut().data();
    auto worker = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t *src = table + size_t(ids[r]) * dim;
            float *out = dst + size_t(r) * dim;
            for (uint32_t c = 0; c < dim; ++c) {
                out[c] = lut[src[c]];
            }
        }
    };
    if (threads <= 1u || n_rows < threads * 2u) {
        worker(0u, n_rows);
        return;
    }
    const uint32_t nt = std::min<uint32_t>(threads, n_rows);
    std::vector<std::thread> pool;
    pool.reserve(nt - 1u);
    const uint32_t chunk = (n_rows + nt - 1u) / nt;
    for (uint32_t t = 1u; t < nt; ++t) {
        const uint32_t b = t * chunk;
        const uint32_t e = std::min<uint32_t>(n_rows, b + chunk);
        if (b < e) pool.emplace_back(worker, b, e);
    }
    worker(0u, std::min<uint32_t>(n_rows, chunk));
    for (auto &th : pool) th.join();
}

volatile uint64_t g_cpu_sink = 0u;

void flush_cpu_cache(std::vector<uint64_t> &buf) {
    if (buf.empty()) return;
    uint64_t acc = g_cpu_sink;
    for (size_t i = 0; i < buf.size(); i += 8u) {
        buf[i] += 1u;
        acc ^= buf[i];
    }
    g_cpu_sink = acc;
}

template <typename Fn>
ftq_bench::TimingStats bench_cpu_op(
    std::vector<uint64_t> &flush_buf, uint32_t warmup, uint32_t iters, Fn &&fn) {
    for (uint32_t i = 0; i < warmup; ++i) {
        flush_cpu_cache(flush_buf);
        fn();
    }
    std::vector<double> samples;
    samples.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        flush_cpu_cache(flush_buf);
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return ftq_bench::summarize_timings(samples);
}

int run_cpu_row_tile_bench(const ftq_bench::BenchConfig &cfg) {
    const uint32_t cpu_flush_mb = std::min<uint32_t>(cfg.cold_mb, 128u);
    std::vector<uint64_t> flush_buf((size_t(cpu_flush_mb) * 1024u * 1024u) / sizeof(uint64_t), 0x55AA55AA55AA55AAULL);

    const uint64_t fp16_bytes = uint64_t(cfg.vocab) * cfg.dim * sizeof(uint16_t);
    std::vector<uint16_t> fp16_table(size_t(cfg.vocab) * cfg.dim);
    for (size_t i = 0; i < fp16_table.size(); ++i) {
        fp16_table[i] = ftq_bench::f32_to_f16_bits(float((i % 29u) - 14) * 0.03125f);
    }

    const uint32_t max_batch = *std::max_element(cfg.batches.begin(), cfg.batches.end());
    std::vector<float> dst(size_t(max_batch) * cfg.dim, 0.0f);
    std::vector<std::vector<int32_t>> ids_per_batch;
    for (uint32_t b : cfg.batches) {
        ids_per_batch.push_back(ftq_bench::make_row_ids(cfg.vocab, b, 0xCAFE0000ULL + b));
    }

    ftq_ctx *ctx_1 = nullptr;
    ftq_status pst = ftq_ctx_create_cpu(nullptr, &ctx_1);
    if (pst != FTQ_OK || !ctx_1) {
        std::fprintf(stderr, "ftq_ctx_create_cpu(1) failed: %s\n", ftq_strerror(pst));
        return 1;
    }
    ftq_ctx *ctx_mt = nullptr;
    if (cfg.threads > 1u) {
        ftq_cpu_cfg ccfg{};
        ftq_cpu_cfg_init(&ccfg);
        ccfg.n_threads = cfg.threads;
        pst = ftq_ctx_create_cpu(&ccfg, &ctx_mt);
        if (pst != FTQ_OK || !ctx_mt) {
            std::fprintf(stderr, "ftq_ctx_create_cpu(%u) failed: %s\n", cfg.threads, ftq_strerror(pst));
            ftq_ctx_destroy(ctx_1);
            return 1;
        }
    }

    std::printf("\n================================================================================\n");
    std::printf("[CPU Row-Tile Gather] vocab=%u dim=%u cold_flush=%uMB iters=%u threads=1 & %u\n",
                cfg.vocab, cfg.dim, cpu_flush_mb, cfg.iters, cfg.threads);
    std::printf("  FP16 table footprint: %.2f MiB\n", ftq_bench::payload_mib(fp16_bytes));

    for (uint16_t q3 : cfg.rates_q3) {
        auto t16 = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, 0u, 0x1000u + q3, 0u, 0u);
        auto trt = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, FTQ_FLAG_ROW_TILE, 0x2000u + q3, 0u, 0u);
        const uint64_t b16 = t16.payload.size() + t16.scales_f16.size() * 2u;
        const uint64_t brt = trt.payload.size() + trt.scales_f16.size() * 2u;

        std::printf("\n--- rate_q3=%u (%.3f bpw) | 16x16=%.2f MiB | row-tile=%.2f MiB (%.2fx vs FP16) ---\n",
                    q3, double(q3) / 8.0, ftq_bench::payload_mib(b16), ftq_bench::payload_mib(brt),
                    double(fp16_bytes) / double(brt));

        const std::vector<uint32_t> thread_configs =
            (cfg.threads > 1u) ? std::vector<uint32_t>{1u, cfg.threads} : std::vector<uint32_t>{1u};

        for (uint32_t nt : thread_configs) {
            ftq_ctx *ctx_cur = (nt > 1u && ctx_mt) ? ctx_mt : ctx_1;
            ftq_weight_bind_desc bd16{}, bdrt{};
            ftq_weight_bind_desc_init(&bd16);
            ftq_weight_bind_desc_init(&bdrt);
            bd16.flags = FTQ_BIND_FROM_HOST_TENSOR;
            bd16.host_tensor = &t16.view;
            bdrt.flags = FTQ_BIND_FROM_HOST_TENSOR;
            bdrt.host_tensor = &trt.view;
            ftq_weight *w16 = nullptr, *wrt = nullptr;
            if (ftq_weight_bind(ctx_cur, &bd16, &w16) != FTQ_OK ||
                ftq_weight_bind(ctx_cur, &bdrt, &wrt) != FTQ_OK) {
                std::fprintf(stderr, "CPU ftq_weight_bind failed\n");
                if (w16) ftq_weight_destroy(w16);
                if (wrt) ftq_weight_destroy(wrt);
                if (ctx_mt) ftq_ctx_destroy(ctx_mt);
                ftq_ctx_destroy(ctx_1);
                return 1;
            }

            std::printf("  [threads=%u]\n", nt);
            std::printf("  %7s | %10s | %10s | %10s | %9s | %9s | %10s\n",
                        "n_rows", "FP16(us)", "16x16(us)", "RowT(us)", "vs 16x16", "vs FP16", "RT GB/s");
            for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
                const uint32_t n_rows = cfg.batches[bi];
                const int32_t *ids = ids_per_batch[bi].data();
                ftq_get_rows_op op{};
                ftq_get_rows_op_init(&op);
                op.n_rows = n_rows;
                op.dst_dtype = FTQ_DTYPE_F32;
                op.row_ids = ftq_buf_ptr(ids, uint64_t(n_rows) * sizeof(int32_t));
                op.dst = ftq_buf_ptr(dst.data(), uint64_t(dst.size()) * sizeof(float));

                const auto s_fp16 = bench_cpu_op(flush_buf, cfg.warmup, cfg.iters, [&] {
                    gather_fp16_rows_cpu(fp16_table.data(), cfg.dim, ids, n_rows, dst.data(), nt);
                    g_cpu_sink ^= uint64_t(dst[0] * 100.0f);
                });
                const auto s_16 = bench_cpu_op(flush_buf, cfg.warmup, cfg.iters, [&] {
                    const ftq_status st = ftq_get_rows(ctx_cur, nullptr, w16, &op);
                    if (st != FTQ_OK) {
                        std::fprintf(stderr, "CPU 16x16 ftq_get_rows failed: %s\n", ftq_strerror(st));
                        std::exit(2);
                    }
                });
                const auto s_rt = bench_cpu_op(flush_buf, cfg.warmup, cfg.iters, [&] {
                    const ftq_status st = ftq_get_rows(ctx_cur, nullptr, wrt, &op);
                    if (st != FTQ_OK) {
                        std::fprintf(stderr, "CPU row-tile ftq_get_rows failed: %s\n", ftq_strerror(st));
                        std::exit(2);
                    }
                });
                const uint64_t row_bytes = uint64_t(n_rows) * ((uint64_t(cfg.dim) * q3) / 8u + sizeof(uint16_t) + uint64_t(cfg.dim) * sizeof(float));
                std::printf("  %7u | %10.1f | %10.1f | %10.1f | %8.2fx | %8.2fx | %9.1f\n",
                            n_rows, s_fp16.min_us, s_16.min_us, s_rt.min_us,
                            s_16.min_us / std::max(1e-6, s_rt.min_us),
                            s_fp16.min_us / std::max(1e-6, s_rt.min_us),
                            ftq_bench::effective_gbps(row_bytes, s_rt.min_us));
            }
            ftq_weight_destroy(wrt);
            ftq_weight_destroy(w16);
        }
    }

    if (ctx_mt) ftq_ctx_destroy(ctx_mt);
    ftq_ctx_destroy(ctx_1);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    ftq_bench::BenchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--suite") {
            const std::string v = need_val("--suite");
            if (v == "all") cfg.suite = ftq_bench::SuiteKind::All;
            else if (v == "row-tile") cfg.suite = ftq_bench::SuiteKind::RowTile;
            else if (v == "moe-rot") cfg.suite = ftq_bench::SuiteKind::MoeRot;
            else if (v == "efficiency") cfg.suite = ftq_bench::SuiteKind::Efficiency;
            else if (v == "dense") cfg.suite = ftq_bench::SuiteKind::Dense;
            else { std::fprintf(stderr, "Invalid --suite: %s\n", v.c_str()); return 1; }
        } else if (a == "--backend") {
            const std::string v = need_val("--backend");
            if (v == "all") cfg.backend = ftq_bench::BackendKind::All;
            else if (v == "auto") cfg.backend = ftq_bench::BackendKind::Auto;
            else if (v == "cpu") cfg.backend = ftq_bench::BackendKind::Cpu;
            else if (v == "metal") cfg.backend = ftq_bench::BackendKind::Metal;
            else if (v == "cuda") cfg.backend = ftq_bench::BackendKind::CUDA;
            else if (v == "vulkan") cfg.backend = ftq_bench::BackendKind::Vulkan;
            else { std::fprintf(stderr, "Invalid --backend: %s\n", v.c_str()); return 1; }
        } else if (a == "--preset") {
            const std::string v = need_val("--preset");
            if (v == "qwen4") {
                cfg.preset = ftq_bench::PresetKind::Qwen4;
                cfg.vocab = 151936u; cfg.dim = 2048u;
                cfg.experts = 64u; cfg.top_k = 8u; cfg.moe_rows = 1024u; cfg.moe_cols = 2048u;
            } else if (v == "ngram") {
                cfg.preset = ftq_bench::PresetKind::Ngram;
                cfg.vocab = 262144u; cfg.dim = 512u;
                cfg.experts = 64u; cfg.top_k = 8u; cfg.moe_rows = 1024u; cfg.moe_cols = 2048u;
            } else if (v == "small") {
                cfg.preset = ftq_bench::PresetKind::Small;
                cfg.vocab = 32768u; cfg.dim = 1024u;
                cfg.experts = 16u; cfg.top_k = 4u; cfg.moe_rows = 512u; cfg.moe_cols = 1024u;
            } else {
                std::fprintf(stderr, "Invalid --preset: %s\n", v.c_str()); return 1;
            }
        } else if (a == "--vocab") {
            cfg.vocab = uint32_t(std::strtoul(need_val("--vocab").c_str(), nullptr, 10));
        } else if (a == "--dim") {
            cfg.dim = uint32_t(std::strtoul(need_val("--dim").c_str(), nullptr, 10));
        } else if (a == "--batches") {
            if (!parse_csv_ints(need_val("--batches"), cfg.batches)) {
                std::fprintf(stderr, "Invalid --batches\n"); return 1;
            }
        } else if (a == "--rates") {
            if (!parse_csv_ints(need_val("--rates"), cfg.rates_q3)) {
                std::fprintf(stderr, "Invalid --rates\n"); return 1;
            }
        } else if (a == "--experts") {
            cfg.experts = uint32_t(std::strtoul(need_val("--experts").c_str(), nullptr, 10));
        } else if (a == "--topk") {
            cfg.top_k = uint32_t(std::strtoul(need_val("--topk").c_str(), nullptr, 10));
        } else if (a == "--rows") {
            cfg.moe_rows = uint32_t(std::strtoul(need_val("--rows").c_str(), nullptr, 10));
            cfg.custom_moe_shape = true;
        } else if (a == "--cols") {
            cfg.moe_cols = uint32_t(std::strtoul(need_val("--cols").c_str(), nullptr, 10));
            cfg.custom_moe_shape = true;
        } else if (a == "--tokens") {
            if (!parse_csv_ints(need_val("--tokens"), cfg.tokens)) {
                std::fprintf(stderr, "Invalid --tokens\n"); return 1;
            }
        } else if (a == "--moe-rates") {
            if (!parse_csv_ints(need_val("--moe-rates"), cfg.moe_rates_q3)) {
                std::fprintf(stderr, "Invalid --moe-rates\n"); return 1;
            }
        } else if (a == "--mode") {
            const std::string v = need_val("--mode");
            if (v == "w8a8") cfg.mode = ftq_bench::GemmMode::W8A8;
            else if (v == "fp16") cfg.mode = ftq_bench::GemmMode::Fp16;
            else if (v == "f32") cfg.mode = ftq_bench::GemmMode::F32;
            else { std::fprintf(stderr, "Invalid --mode: %s\n", v.c_str()); return 1; }
        } else if (a == "--threads") {
            cfg.threads = std::max<uint32_t>(1u, uint32_t(std::strtoul(need_val("--threads").c_str(), nullptr, 10)));
        } else if (a == "--warmup") {
            cfg.warmup = uint32_t(std::strtoul(need_val("--warmup").c_str(), nullptr, 10));
        } else if (a == "--iters") {
            cfg.iters = std::max<uint32_t>(1u, uint32_t(std::strtoul(need_val("--iters").c_str(), nullptr, 10)));
        } else if (a == "--cold-mb") {
            cfg.cold_mb = uint32_t(std::strtoul(need_val("--cold-mb").c_str(), nullptr, 10));
        } else if (a == "--gpu") {
            cfg.gpu = std::atoi(need_val("--gpu").c_str());
        } else if (a == "--vk-device") {
            cfg.vk_device = std::atoi(need_val("--vk-device").c_str());
        } else if (a == "--device-uuid") {
            cfg.device_uuid = need_val("--device-uuid");
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    std::printf("FTQ Standalone Benchmark (version=%s, abi=%u, mode=%s, cold_mb=%u, warmup=%u, iters=%u)\n",
                ftq_version_string(), ftq_abi_version(), ftq_bench::mode_name(cfg.mode),
                cfg.cold_mb, cfg.warmup, cfg.iters);

#if !defined(FTQ_BENCH_HAS_METAL) && !defined(FTQ_BENCH_HAS_CUDA)
    if (cfg.backend == ftq_bench::BackendKind::Auto) {
        std::fprintf(stderr, "No auto-selectable GPU backend built. Select a backend explicitly.\n");
        return 1;
    }
#if !defined(FTQ_BENCH_HAS_VULKAN)
    if (cfg.suite == ftq_bench::SuiteKind::MoeRot && cfg.backend == ftq_bench::BackendKind::All) {
        std::fprintf(stderr, "No GPU backend built for moe-rot.\n");
        return 1;
    }
#endif
#endif
    const bool want_cpu = (cfg.backend == ftq_bench::BackendKind::All || cfg.backend == ftq_bench::BackendKind::Cpu);
    [[maybe_unused]] const bool want_metal = (cfg.backend == ftq_bench::BackendKind::All ||
                             cfg.backend == ftq_bench::BackendKind::Auto ||
                             cfg.backend == ftq_bench::BackendKind::Metal);
    [[maybe_unused]] const bool want_cuda = (cfg.backend == ftq_bench::BackendKind::All ||
                            cfg.backend == ftq_bench::BackendKind::Auto ||
                            cfg.backend == ftq_bench::BackendKind::CUDA);
    [[maybe_unused]] const bool want_vulkan = (cfg.backend == ftq_bench::BackendKind::All ||
                              cfg.backend == ftq_bench::BackendKind::Vulkan);

    if (want_cpu) {
        if (cfg.suite == ftq_bench::SuiteKind::Efficiency || cfg.suite == ftq_bench::SuiteKind::Dense) {
            using namespace ftq_bench;
            ftq_cpu_cfg cc{};
            ftq_cpu_cfg_init(&cc);
            cc.n_threads = cfg.threads;
            ftq_ctx *ctx = nullptr;
            hw_check(ftq_ctx_create_cpu(&cc, &ctx) == FTQ_OK, "CPU context");
            std::vector<std::unique_ptr<uint8_t[]>> buffers;
            auto upload = [&](const void *src, size_t n) {
                buffers.emplace_back(new uint8_t[n]);
                return ftq_buf_ptr(std::memcpy(buffers.back().get(), src, n), n);
            };
            auto read = [](ftq_buf src, void *dst, size_t n) {
                std::memcpy(dst, reinterpret_cast<void *>(src.handle), n);
            };
            auto copy = [&](ftq_buf src, ftq_buf dst, size_t n) {
                read(src, reinterpret_cast<void *>(dst.handle), n);
            };
            std::vector<uint8_t> scratch;
            auto submit = [&](size_t n, auto fn) {
                if (scratch.size() < n) scratch.resize(n);
                auto cmd = ftq_cmd_cpu(nullptr, nullptr, cfg.threads,
                                       n ? ftq_buf_ptr(scratch.data(), n) : ftq_buf_null());
                hw_check(fn(cmd) == FTQ_OK, "CPU invocation");
            };
            int ret = run_efficiency(cfg, "cpu", ctx, upload, read, submit, copy, [&]{ buffers.clear(); });
            ftq_ctx_destroy(ctx);
            if (ret) return ret;
        }
        if (cfg.suite == ftq_bench::SuiteKind::All || cfg.suite == ftq_bench::SuiteKind::RowTile) {
            if (run_cpu_row_tile_bench(cfg) != 0) return 1;
        }
        if (cfg.suite == ftq_bench::SuiteKind::MoeRot && cfg.backend == ftq_bench::BackendKind::Cpu) {
            std::fprintf(stderr, "CPU moe-rot unsupported. Use --suite efficiency for routed MoE.\n");
            return 1;
        }
    }

#if defined(FTQ_BENCH_HAS_METAL)
    if (want_metal) {
        if (ftq_bench::run_metal_benchmarks(cfg) != 0) return 1;
    }
#else
    if (cfg.backend == ftq_bench::BackendKind::Metal) {
        std::fprintf(stderr, "Metal backend was not built in this binary.\n");
        return 1;
    }
#endif

#if defined(FTQ_BENCH_HAS_CUDA)
    if (want_cuda) {
        if (ftq_bench::run_cuda_benchmarks(cfg) != 0) return 1;
    }
#else
    if (cfg.backend == ftq_bench::BackendKind::CUDA) {
        std::fprintf(stderr, "CUDA backend was not built in this binary.\n");
        return 1;
    }
#endif

#if defined(FTQ_BENCH_HAS_VULKAN)
    if (want_vulkan) {
        if (ftq_bench::run_vulkan_benchmarks(cfg) != 0) return 1;
    }
#else
    if (cfg.backend == ftq_bench::BackendKind::Vulkan) {
        std::fprintf(stderr, "Vulkan backend was not built in this binary.\n");
        return 1;
    }
#endif

    return 0;
}
