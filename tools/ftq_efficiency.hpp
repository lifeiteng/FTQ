// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include "ftq_bench.hpp"
#include <chrono>
#include <limits>
#include <memory>

namespace ftq_bench {
inline void hw_check(bool ok, const char *what) {
    if (!ok) {
        std::fprintf(stderr, "Efficiency check failed: %s\n", what);
        std::exit(2);
    }
}

template<class Fn>
std::vector<double> hw_time(const BenchConfig &cfg, Fn fn) {
    using Clock = std::chrono::steady_clock;
    std::vector<double> samples(cfg.iters);
    for (uint32_t i = 0; i < cfg.warmup; ++i) fn();
    for (double &sample : samples) {
        auto t = Clock::now();
        fn();
        sample = std::chrono::duration<double, std::micro>(Clock::now() - t).count();
    }
    return samples;
}

inline void hw_finish_row(const std::vector<double> &samples) {
    std::printf(",\"samples_us\":[");
    for (size_t i = 0; i < samples.size(); ++i)
        std::printf("%s%.6f", i ? "," : "", samples[i]);
    std::puts("]}");
    std::fflush(stdout);
}

// Group all routes by expert for validation. Decode outside the timing
// interval and accumulate the reference dot products in double precision.
inline double hw_error(const MoeBlobPack &pack, size_t stride, uint32_t rows,
                       uint32_t cols, const std::vector<float> &x,
                       const std::vector<float> &y, const std::vector<int32_t> &ids,
                       uint32_t top) {
    for (float v : y) hw_check(std::isfinite(v), "nonfinite or unwritten output");
    std::vector<float> weights(size_t(rows) * cols);
    std::vector<std::vector<size_t>> routes(pack.blobs.size() / stride);
    for (size_t s = 0; s < ids.size(); ++s) routes[ids[s]].push_back(s);
    double worst = 0;
    for (size_t expert = 0; expert < routes.size(); ++expert) {
        if (routes[expert].empty()) continue;
        ftq_tensor view{};
        hw_check(ftq_blob_read(pack.blobs.data() + stride * expert, stride, &view) == FTQ_OK, "blob");
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.dst = ftq_buf_ptr(weights.data(), weights.size() * sizeof(float));
        hw_check(ftq_cpu_decode_view(&view, &op, nullptr) == FTQ_OK, "reference decode");
        for (size_t s : routes[expert]) {
            double err = 0, norm = 0;
            for (size_t r = 0; r < rows; ++r) {
                double ref = 0;
                for (size_t k = 0; k < cols; ++k)
                    ref += double(weights[r * cols + k]) * x[(s / top) * cols + k];
                double d = ref - y[s * rows + r];
                err += d * d;
                norm += ref * ref;
            }
            hw_check(norm > 0 && std::isfinite(err), "invalid reference");
            worst = std::max(worst, std::sqrt(err / norm));
        }
    }
    return worst;
}

// All adapters synchronously complete one invocation. This measures hot
// operator latency including host dispatch, never isolated GPU timestamps.
template<class Upload, class Read, class Submit, class Copy, class Release>
int run_efficiency(const BenchConfig &cfg, const char *backend, ftq_ctx *ctx,
                   Upload upload, Read read, Submit submit, Copy copy, Release release) {
    const uint32_t rows = cfg.moe_rows, cols = cfg.moe_cols;
    const bool dense_only = cfg.suite == SuiteKind::Dense;
    const uint32_t experts = dense_only ? 1u : cfg.experts;
    hw_check(rows && cols && experts && cfg.top_k && cfg.top_k <= cfg.experts &&
             !cfg.tokens.empty() && !cfg.moe_rates_q3.empty(), "dimensions");
    if (!dense_only) {
        ftq_ctx_info info{};
        ftq_ctx_info_init(&info);
        hw_check(ftq_ctx_get_info(ctx, &info) == FTQ_OK && info.device_name[0], "hardware identity");
        for (char &c : info.device_name) {
            if (!c) break;
            if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 32) c = '_';
        }
        std::vector<uint8_t> bulk(64u << 20, 0x5a);
        auto src = upload(bulk.data(), bulk.size());
        std::fill(bulk.begin(), bulk.end(), 0);
        auto dst = upload(bulk.data(), bulk.size());
        auto times = hw_time(cfg, [&]{ copy(src, dst, bulk.size()); });
        read(dst, bulk.data(), bulk.size());
        hw_check(std::all_of(bulk.begin(), bulk.end(), [](uint8_t b){ return b == 0x5a; }), "copy");
        std::printf("FTQ_HW {\"kind\":\"copy\",\"hardware\":\"%s\",\"bytes\":%zu", info.device_name, 2 * bulk.size());
        hw_finish_row(times);
        release();
    }
    for (uint16_t q : cfg.moe_rates_q3) {
        auto pack = build_moe_blob_pack(experts, rows, cols, q, 0, false, 12345);
        const size_t stride = pack.blobs.size() / experts;
        auto base = upload(pack.blobs.data(), pack.blobs.size());
        ftq_weight *w = nullptr;
        hw_check(ftq_weight_bind_blob(ctx, base, pack.blobs.data(), 0, FTQ_BIND_DEFAULT, &w) == FTQ_OK, "bind");
        ftq_moe_table *table = nullptr;
        if (!dense_only) {
            ftq_moe_part_desc part{};
            ftq_moe_part_desc_init(&part);
            part.base = base;
            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = experts;
            td.n_parts = 1;
            td.parts = &part;
            td.host_headers64 = pack.headers64.data();
            hw_check(ftq_moe_table_create(ctx, &td, &table) == FTQ_OK, "table");
        }
        for (uint32_t m : cfg.tokens) {
            hw_check(m > 0, "tokens");
            auto x = make_f32_vec(size_t(m) * cols, 23456);
            auto xb = upload(x.data(), x.size() * sizeof(float));
            for (int moe = 0; moe <= int(!dense_only); ++moe) {
                uint32_t top = moe ? cfg.top_k : 1;
                std::vector<int32_t> ids(size_t(m) * top);
                if (moe) for (size_t s = 0; s < ids.size(); ++s) ids[s] = int32_t(s % experts);
                size_t active = moe ? std::min<size_t>(experts, ids.size()) : 1;
                std::vector<float> y(ids.size() * rows, std::numeric_limits<float>::quiet_NaN());
                auto yb = upload(y.data(), y.size() * sizeof(float));
                ftq_linear_op lin{};
                ftq_linear_op_init(&lin);
                ftq_moe_routed_op route{};
                ftq_moe_routed_op_init(&route);
                lin.x = route.x = xb;
                lin.y = route.y = yb;
                lin.x_dtype = route.x_dtype = lin.y_dtype = route.y_dtype = FTQ_DTYPE_F32;
                lin.prec_flags = route.prec_flags = prec_flags_for_mode(cfg.mode);
                lin.batch = route.n_tokens = m;
                ftq_op_check_arg chk{};
                ftq_op_check_arg_init(&chk, moe ? FTQ_OP_MOE_ROUTED : FTQ_OP_LINEAR);
                if (moe) {
                    route.n_x_slots = 1;
                    route.top_k = top;
                    route.output_mode = FTQ_MOE_OUT_SLOTS;
                    route.ids = upload(ids.data(), ids.size() * sizeof(int32_t));
                    chk.moe_proj = ftq_proj(table, 0);
                    chk.op_desc = &route;
                } else {
                    chk.weight = w;
                    chk.op_desc = &lin;
                }
                ftq_op_requirements req{};
                ftq_op_requirements_init(&req);
                hw_check(ftq_op_check(ctx, &chk, &req) == FTQ_OK && req.supported, "unsupported op");
                auto times = hw_time(cfg, [&] {
                    submit(size_t(req.scratch_bytes), [&](const ftq_cmd &cmd) {
                        return moe ? ftq_moe_routed(ctx, &cmd, chk.moe_proj, &route)
                                   : ftq_linear(ctx, &cmd, w, &lin);
                    });
                });
                read(yb, y.data(), y.size() * sizeof(float));
                double rel = hw_error(pack, stride, rows, cols, x, y, ids, top);
                size_t bytes = active * stride + (x.size() + y.size()) * sizeof(float)
                               + (moe ? ids.size() * sizeof(int32_t) : 0);
                std::printf("FTQ_HW {\"kind\":\"%s\",\"backend\":\"%s\",\"tokens\":%u,\"q3\":%u,"
                            "\"rows\":%u,\"cols\":%u,\"topk\":%u,\"active\":%zu,\"path\":%u,"
                            "\"scratch\":%zu,\"bytes\":%zu,\"rel_l2\":%.10g",
                            moe ? "moe" : m == 1 ? "decode" : "prefill", backend, m, unsigned(q),
                            rows, cols, top, active, req.selected_path, size_t(req.scratch_bytes), bytes, rel);
                hw_finish_row(times);
                hw_check(rel <= (cfg.mode == GemmMode::F32 ? .001 : cfg.mode == GemmMode::Fp16 ? .005 : .04),
                         "projection error");
            }
        }
        if (table) ftq_moe_table_destroy(table);
        ftq_weight_destroy(w);
        release();
    }
    return 0;
}
} // namespace ftq_bench
