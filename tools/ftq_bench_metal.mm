// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq_efficiency.hpp"
#include "ftq/ftq_metal.h"

#include <chrono>

namespace {

using Clock = std::chrono::steady_clock;

const char *kBenchMetalSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void bench_flush_u32(
    device uint *buf [[buffer(0)]],
    constant uint &n_words [[buffer(1)]],
    constant uint &seed [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint stride = 262144u;
    for (uint idx = gid; idx < n_words; idx += stride) {
        buf[idx] = (idx ^ seed) + 1u;
    }
}

kernel void bench_gather_f16_to_f32(
    device const half *table [[buffer(0)]],
    device const int *row_ids [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant uint &vocab [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]) {
    int rid = row_ids[tg];
    device float4 *out4 = reinterpret_cast<device float4 *>(dst + size_t(tg) * size_t(dim));
    uint dim4 = dim / 4u;
    if (rid < 0 || uint(rid) >= vocab) {
        for (uint c4 = tid; c4 < dim4; c4 += tg_size) out4[c4] = float4(0.0f);
        for (uint c = dim4 * 4u + tid; c < dim; c += tg_size) dst[size_t(tg) * dim + c] = 0.0f;
        return;
    }
    device const half *src = table + size_t(rid) * size_t(dim);
    device const half4 *src4 = reinterpret_cast<device const half4 *>(src);
    for (uint c4 = tid; c4 < dim4; c4 += tg_size) {
        out4[c4] = float4(src4[c4]);
    }
    for (uint c = dim4 * 4u + tid; c < dim; c += tg_size) {
        dst[size_t(tg) * size_t(dim) + c] = float(src[c]);
    }
}
)";

struct MetalBenchEnv {
    ftq_ctx *ctx = nullptr;
    ftq_ctx_info info{};
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> flush_pso = nil;
    id<MTLComputePipelineState> gather_f16_pso = nil;
    id<MTLBuffer> flush_buf = nil;
    uint32_t flush_words = 0u;

    ~MetalBenchEnv() {
        if (ctx) ftq_ctx_destroy(ctx);
    }
};

bool init_metal_env(const ftq_bench::BenchConfig &cfg, MetalBenchEnv &env) {
    ftq_status st = ftq_ctx_create_metal(nil, &env.ctx);
    if (st != FTQ_OK || !env.ctx) {
        std::fprintf(stderr, "ftq_ctx_create_metal failed: %s\n", ftq_strerror(st));
        return false;
    }
    ftq_ctx_info_init(&env.info);
    st = ftq_ctx_get_info(env.ctx, &env.info);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_ctx_get_info failed: %s\n", ftq_strerror(st));
        return false;
    }
    env.dev = (__bridge id<MTLDevice>)ftq_metal_device(env.ctx);
    env.queue = [env.dev newCommandQueue];
    if (!env.dev || !env.queue) {
        std::fprintf(stderr, "Failed to create Metal command queue\n");
        return false;
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [env.dev newLibraryWithSource:[NSString stringWithUTF8String:kBenchMetalSource]
                                               options:nil
                                                 error:&err];
    if (!lib) {
        std::fprintf(stderr, "Metal library compile failed: %s\n",
                     err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    id<MTLFunction> fn_flush = [lib newFunctionWithName:@"bench_flush_u32"];
    id<MTLFunction> fn_gather = [lib newFunctionWithName:@"bench_gather_f16_to_f32"];
    env.flush_pso = [env.dev newComputePipelineStateWithFunction:fn_flush error:&err];
    if (!env.flush_pso) {
        std::fprintf(stderr, "Metal flush PSO failed\n");
        return false;
    }
    env.gather_f16_pso = [env.dev newComputePipelineStateWithFunction:fn_gather error:&err];
    if (!env.gather_f16_pso) {
        std::fprintf(stderr, "Metal gather_f16 PSO failed\n");
        return false;
    }
    if (cfg.cold_mb > 0u) {
        const size_t bytes = size_t(cfg.cold_mb) * 1024u * 1024u;
        env.flush_words = uint32_t(bytes / sizeof(uint32_t));
        env.flush_buf = [env.dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!env.flush_buf) {
            std::fprintf(stderr, "Failed to allocate %u MiB Metal flush buffer\n", cfg.cold_mb);
            return false;
        }
    }
    return true;
}

void flush_metal_cache(MetalBenchEnv &env, uint32_t iter_seed) {
    if (!env.flush_buf || env.flush_words == 0u) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [env.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:env.flush_pso];
        [enc setBuffer:env.flush_buf offset:0 atIndex:0];
        [enc setBytes:&env.flush_words length:sizeof(env.flush_words) atIndex:1];
        [enc setBytes:&iter_seed length:sizeof(iter_seed) atIndex:2];
        const NSUInteger tg_w = 256u;
        const NSUInteger n_threads = std::min<NSUInteger>(env.flush_words, 262144u);
        [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_w, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

template <typename EncodeFn>
ftq_bench::TimingStats bench_metal_cb(
    MetalBenchEnv &env, uint32_t warmup, uint32_t iters, EncodeFn &&encode_fn) {
    for (uint32_t i = 0; i < warmup; ++i) {
        flush_metal_cache(env, 0x100u + i);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            const ftq_status st = encode_fn(cb);
            if (st != FTQ_OK) {
                std::fprintf(stderr, "Metal encode failed: %s\n", ftq_strerror(st));
                std::exit(2);
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "Metal command buffer failed during warmup\n");
                std::exit(2);
            }
        }
    }

    std::vector<double> samples;
    samples.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        flush_metal_cache(env, 0x1000u + i);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [env.queue commandBuffer];
            const ftq_status st = encode_fn(cb);
            if (st != FTQ_OK) {
                std::fprintf(stderr, "Metal encode failed: %s\n", ftq_strerror(st));
                std::exit(2);
            }
            const auto t0 = Clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            const auto t1 = Clock::now();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::fprintf(stderr, "Metal command buffer failed\n");
                std::exit(2);
            }
            const CFTimeInterval gpu_dt = cb.GPUEndTime - cb.GPUStartTime;
            const double us = (gpu_dt > 0.0)
                ? (gpu_dt * 1e6)
                : std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples.push_back(us);
        }
    }
    return ftq_bench::summarize_timings(samples);
}

int run_metal_row_tile(MetalBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    const uint64_t fp16_bytes = uint64_t(cfg.vocab) * cfg.dim * sizeof(uint16_t);
    id<MTLBuffer> buf_fp16 = [env.dev newBufferWithLength:size_t(fp16_bytes) options:MTLResourceStorageModeShared];
    if (!buf_fp16) {
        std::fprintf(stderr, "Failed to allocate Metal FP16 embedding table\n");
        return 1;
    }
    {
        uint16_t *p = static_cast<uint16_t *>([buf_fp16 contents]);
        const size_t n_elems = size_t(cfg.vocab) * cfg.dim;
        for (size_t i = 0; i < n_elems; ++i) {
            p[i] = ftq_bench::f32_to_f16_bits(float((i % 29u) - 14) * 0.03125f);
        }
    }

    const uint32_t max_batch = *std::max_element(cfg.batches.begin(), cfg.batches.end());
    id<MTLBuffer> buf_dst = [env.dev newBufferWithLength:size_t(max_batch) * cfg.dim * sizeof(float)
                                                options:MTLResourceStorageModeShared];
    std::vector<id<MTLBuffer>> buf_ids_vec;
    for (uint32_t b : cfg.batches) {
        auto ids = ftq_bench::make_row_ids(cfg.vocab, b, 0xCAFE0000ULL + b);
        id<MTLBuffer> bid = [env.dev newBufferWithBytes:ids.data()
                                                 length:ids.size() * sizeof(int32_t)
                                                options:MTLResourceStorageModeShared];
        buf_ids_vec.push_back(bid);
    }

    std::printf("\n================================================================================\n");
    std::printf("[Metal Row-Tile Gather] device=\"%s\" vocab=%u dim=%u cold_flush=%uMB iters=%u\n",
                env.info.device_name, cfg.vocab, cfg.dim, cfg.cold_mb, cfg.iters);
    std::printf("  FP16 table footprint: %.2f MiB\n", ftq_bench::payload_mib(fp16_bytes));

    for (uint16_t q3 : cfg.rates_q3) {
        auto h16 = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, 0u, 0x1000u + q3, 0u, 0u);
        auto hrt = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, FTQ_FLAG_ROW_TILE, 0x2000u + q3, 0u, 0u);
        ftq_weight *w16 = nullptr;
        ftq_weight *wrt = nullptr;
        auto bind_host = [&](const ftq_bench::SynthFtqTensor &ht, ftq_weight **out_w, const char *label) -> bool {
            ftq_weight_bind_desc bd{};
            ftq_weight_bind_desc_init(&bd);
            bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
            bd.host_tensor = &ht.view;
            const ftq_status b_st = ftq_weight_bind(env.ctx, &bd, out_w);
            if (b_st != FTQ_OK) {
                std::fprintf(stderr, "ftq_weight_bind(%s) failed: %s\n", label, ftq_strerror(b_st));
                return false;
            }
            return true;
        };
        if (!bind_host(h16, &w16, "16x16")) return 1;
        if (!bind_host(hrt, &wrt, "row_tile")) {
            ftq_weight_destroy(w16);
            return 1;
        }

        const uint64_t b16 = h16.payload.size() + h16.scales_f16.size() * 2u;
        const uint64_t brt = hrt.payload.size() + hrt.scales_f16.size() * 2u;
        std::printf("\n--- rate_q3=%u (%.3f bpw) | 16x16=%.2f MiB | row-tile=%.2f MiB (%.2fx vs FP16) ---\n",
                    q3, double(q3) / 8.0, ftq_bench::payload_mib(b16), ftq_bench::payload_mib(brt),
                    double(fp16_bytes) / double(brt));
        std::printf("  %7s | %10s | %10s | %10s | %9s | %9s | %10s\n",
                    "n_rows", "FP16(us)", "16x16(us)", "RowT(us)", "vs 16x16", "vs FP16", "RT GB/s");

        for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
            const uint32_t n_rows = cfg.batches[bi];
            id<MTLBuffer> bid = buf_ids_vec[bi];
            const auto s_fp16 = bench_metal_cb(env, cfg.warmup, cfg.iters, [&](id<MTLCommandBuffer> cb) -> ftq_status {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:env.gather_f16_pso];
                [enc setBuffer:buf_fp16 offset:0 atIndex:0];
                [enc setBuffer:bid offset:0 atIndex:1];
                [enc setBuffer:buf_dst offset:0 atIndex:2];
                const uint32_t v = cfg.vocab;
                const uint32_t d = cfg.dim;
                [enc setBytes:&v length:sizeof(v) atIndex:3];
                [enc setBytes:&d length:sizeof(d) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                return FTQ_OK;
            });
            auto run_rows = [&](const ftq_weight *w) {
                ftq_get_rows_op op{};
                ftq_get_rows_op_init(&op);
                op.n_rows = n_rows;
                op.dst_dtype = FTQ_DTYPE_F32;
                op.row_ids = ftq_buf_mtl((__bridge void *)bid, 0u, [bid length]);
                op.dst = ftq_buf_mtl((__bridge void *)buf_dst, 0u, [buf_dst length]);
                return bench_metal_cb(env, cfg.warmup, cfg.iters, [&](id<MTLCommandBuffer> cb) -> ftq_status {
                    ftq_cmd cmd = ftq_cmd_metal((__bridge void *)cb, nil, ftq_buf_null(), FTQ_CMD_DEFAULT);
                    return ftq_get_rows(env.ctx, &cmd, w, &op);
                });
            };
            const auto s_16 = run_rows(w16);
            const auto s_rt = run_rows(wrt);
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
    return 0;
}

int run_metal_moe_rot(MetalBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    const uint32_t max_tok = *std::max_element(cfg.tokens.begin(), cfg.tokens.end());
    const uint32_t prec_flags = ftq_bench::prec_flags_for_mode(cfg.mode);

    auto run_subsuite = [&](const char *title, uint32_t rows, uint32_t cols, uint32_t n_x_slots, bool is_out_side) -> int {
        std::printf("\n================================================================================\n");
        std::printf("[Metal MoE %s] device=\"%s\" E=%u top_k=%u shape=[%u,%u] n_x_slots=%u mode=%s cold=%uMB iters=%u\n",
                    title, env.info.device_name, cfg.experts, cfg.top_k, rows, cols,
                    n_x_slots, ftq_bench::mode_name(cfg.mode), cfg.cold_mb, cfg.iters);

        const uint32_t pr_max = ((rows + 127u) / 128u) * 128u;
        const size_t x_bytes = size_t(max_tok) * n_x_slots * cols * sizeof(float);
        const size_t y_bytes = size_t(max_tok) * cfg.top_k * std::max(rows, pr_max) * sizeof(float);
        auto x_host = ftq_bench::make_f32_vec(x_bytes / sizeof(float), is_out_side ? 0xBEEF2u : 0xBEEF1u);
        id<MTLBuffer> buf_x = [env.dev newBufferWithBytes:x_host.data() length:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [env.dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

        std::vector<id<MTLBuffer>> buf_ids_vec;
        for (uint32_t nt : cfg.tokens) {
            auto ids = ftq_bench::make_moe_ids(nt, cfg.top_k, cfg.experts, 0xFACE0000ULL + nt);
            buf_ids_vec.push_back([env.dev newBufferWithBytes:ids.data()
                                                       length:ids.size() * sizeof(int32_t)
                                                      options:MTLResourceStorageModeShared]);
        }

        const uint32_t rot_flag = is_out_side ? FTQ_FLAG_ROT_OUT_128 : FTQ_FLAG_ROT_IN_128;

        for (uint16_t q3 : cfg.moe_rates_q3) {
            auto pack_unrot = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, 0u, false, 0x3000u + q3);
            auto pack_per   = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, rot_flag, false, 0x4000u + q3);
            auto pack_share = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, rot_flag, true,  0x5000u + q3);

            auto create_tbl = [&](const ftq_bench::MoeBlobPack &pk, id<MTLBuffer> __strong &out_buf, ftq_moe_table **out_tbl) -> bool {
                out_buf = [env.dev newBufferWithBytes:pk.blobs.data() length:pk.blobs.size() options:MTLResourceStorageModeShared];
                if (!out_buf) return false;
                ftq_moe_part_desc pd{};
                ftq_moe_part_desc_init(&pd);
                pd.base = ftq_buf_mtl((__bridge void *)out_buf, 0u, [out_buf length]);
                ftq_moe_table_desc td{};
                ftq_moe_table_desc_init(&td);
                td.mode = FTQ_MOE_TABLE_STATIC;
                td.n_slots = cfg.experts;
                td.n_parts = 1u;
                td.parts = &pd;
                td.host_headers64 = pk.headers64.data();
                const ftq_status st = ftq_moe_table_create(env.ctx, &td, out_tbl);
                if (st != FTQ_OK) {
                    std::fprintf(stderr, "ftq_moe_table_create failed: %s\n", ftq_strerror(st));
                    return false;
                }
                return true;
            };

            id<MTLBuffer> b_unrot = nil, b_per = nil, b_share = nil;
            ftq_moe_table *t_unrot = nullptr, *t_per = nullptr, *t_share = nullptr;
            if (!create_tbl(pack_unrot, b_unrot, &t_unrot) ||
                !create_tbl(pack_per, b_per, &t_per) ||
                !create_tbl(pack_share, b_share, &t_share)) {
                if (t_share) ftq_moe_table_destroy(t_share);
                if (t_per) ftq_moe_table_destroy(t_per);
                if (t_unrot) ftq_moe_table_destroy(t_unrot);
                return 1;
            }

            auto get_caps = [&](const ftq_moe_table *tbl, uint32_t &out_caps) -> bool {
                ftq_moe_table_info ti{};
                ftq_moe_table_info_init(&ti);
                if (ftq_moe_table_get_info(tbl, 0u, &ti) != FTQ_OK) return false;
                out_caps = ti.caps;
                return true;
            };
            uint32_t caps_per = 0u, caps_share = 0u;
            if (!get_caps(t_per, caps_per) || !get_caps(t_share, caps_share)) {
                std::fprintf(stderr, "ftq_moe_table_get_info failed\n");
                ftq_moe_table_destroy(t_share);
                ftq_moe_table_destroy(t_per);
                ftq_moe_table_destroy(t_unrot);
                return 1;
            }

            if (is_out_side) {
                if ((caps_per & FTQ_MOE_CAP_SHARED_ROT_OUT) != 0u ||
                    (caps_share & FTQ_MOE_CAP_SHARED_ROT_OUT) == 0u) {
                    std::fprintf(stderr, "Metal shared_rot_out introspection mismatch\n");
                    ftq_moe_table_destroy(t_share);
                    ftq_moe_table_destroy(t_per);
                    ftq_moe_table_destroy(t_unrot);
                    return 1;
                }
            } else {
                if ((caps_per & FTQ_MOE_CAP_SHARED_ROT_IN) != 0u ||
                    (caps_share & FTQ_MOE_CAP_SHARED_ROT_IN) == 0u) {
                    std::fprintf(stderr, "Metal shared_rot_in introspection mismatch\n");
                    ftq_moe_table_destroy(t_share);
                    ftq_moe_table_destroy(t_per);
                    ftq_moe_table_destroy(t_unrot);
                    return 1;
                }
            }

            std::printf("\n--- rate_q3=%u (%.3f bpw) | w8a8_eligible=%d ---\n",
                        q3, double(q3) / 8.0, (caps_share & FTQ_MOE_CAP_W8A8_ELIGIBLE) != 0u ? 1 : 0);
            std::printf("  %6s | %10s | %10s | %10s | %10s | %9s | %10s\n",
                        "tokens", "unrot(us)", "perExp(us)",
                        is_out_side ? "keepRO(us)" : "shared(us)",
                        "vs perExp", "vs unrot", "RotSaved%");

            for (size_t ti = 0; ti < cfg.tokens.size(); ++ti) {
                const uint32_t nt = cfg.tokens[ti];
                id<MTLBuffer> bid = buf_ids_vec[ti];

                auto run_tbl = [&](const ftq_moe_table *tbl, uint32_t extra_flags) {
                    ftq_moe_routed_op op{};
                    ftq_moe_routed_op_init(&op);
                    op.n_tokens = nt;
                    op.top_k = cfg.top_k;
                    op.n_x_slots = n_x_slots;
                    op.x_dtype = FTQ_DTYPE_F32;
                    op.y_dtype = FTQ_DTYPE_F32;
                    op.prec_flags = prec_flags;
                    op.output_mode = FTQ_MOE_OUT_SLOTS;
                    op.flags = extra_flags;
                    op.ids = ftq_buf_mtl((__bridge void *)bid, 0u, [bid length]);
                    op.x = ftq_buf_mtl((__bridge void *)buf_x, 0u, [buf_x length]);
                    op.y = ftq_buf_mtl((__bridge void *)buf_y, 0u, [buf_y length]);
                    if ((extra_flags & FTQ_MOE_KEEP_ROT_OUT) != 0u) {
                        op.y_slot_stride_bytes = uint64_t(pr_max) * sizeof(float);
                    }
                    return bench_metal_cb(env, cfg.warmup, cfg.iters, [&](id<MTLCommandBuffer> cb) -> ftq_status {
                        ftq_cmd cmd = ftq_cmd_metal((__bridge void *)cb, nil, ftq_buf_null(), FTQ_CMD_DEFAULT);
                        return ftq_moe_routed(env.ctx, &cmd, ftq_proj(tbl, 0u), &op);
                    });
                };

                const auto s_unrot = run_tbl(t_unrot, 0u);
                const auto s_per   = run_tbl(t_per, 0u);
                const auto s_share = run_tbl(t_share, is_out_side ? FTQ_MOE_KEEP_ROT_OUT : 0u);

                const double ov_per = s_per.min_us - s_unrot.min_us;
                const double saved_pct = (ov_per > 1.0)
                    ? (100.0 * (s_per.min_us - s_share.min_us) / ov_per)
                    : 0.0;
                const double vs_unrot_pct = 100.0 * (s_share.min_us - s_unrot.min_us) / std::max(1e-6, s_unrot.min_us);
                std::printf("  %6u | %10.1f | %10.1f | %10.1f | %9.2fx | %+8.1f%% | %9.1f%%\n",
                            nt, s_unrot.min_us, s_per.min_us, s_share.min_us,
                            s_per.min_us / std::max(1e-6, s_share.min_us),
                            vs_unrot_pct, saved_pct);
            }

            ftq_moe_table_destroy(t_share);
            ftq_moe_table_destroy(t_per);
            ftq_moe_table_destroy(t_unrot);
        }
        return 0;
    };

    if (run_subsuite("Shared ROT_IN (gate/up-like)", cfg.moe_rows, cfg.moe_cols, 1u, false) != 0) return 1;
    const uint32_t out_r = cfg.custom_moe_shape ? cfg.moe_rows : cfg.moe_cols;
    const uint32_t out_c = cfg.custom_moe_shape ? cfg.moe_cols : cfg.moe_rows;
    if (run_subsuite("Shared ROT_OUT + KEEP_ROT_OUT (down-like)", out_r, out_c, cfg.top_k, true) != 0) return 1;
    return 0;
}

} // namespace

namespace ftq_bench {

int run_metal_benchmarks(const BenchConfig &cfg) {
    MetalBenchEnv env;
    if (!init_metal_env(cfg, env)) return 1;
    if (cfg.suite == SuiteKind::Efficiency || cfg.suite == SuiteKind::Dense) {
        @autoreleasepool {
            NSMutableArray *buffers = [NSMutableArray array];
            auto upload = [&](const void *src, size_t n) {
                id<MTLBuffer> b = [env.dev newBufferWithBytes:src length:n options:MTLResourceStorageModeShared];
                hw_check(b != nil, "Metal allocation");
                [buffers addObject:b];
                return ftq_buf_mtl((__bridge void *)b, 0, n);
            };
            auto buf = [](ftq_buf b) { return (__bridge id<MTLBuffer>)(void *)b.handle; };
            auto read = [&](ftq_buf src, void *dst, size_t n) {
                std::memcpy(dst, [buf(src) contents], n);
            };
            auto wait = [](id<MTLCommandBuffer> cb) {
                [cb commit];
                [cb waitUntilCompleted];
                hw_check(cb.status == MTLCommandBufferStatusCompleted, "Metal completion");
            };
            auto copy = [&](ftq_buf src, ftq_buf dst, size_t n) {
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
                [enc copyFromBuffer:buf(src) sourceOffset:0 toBuffer:buf(dst) destinationOffset:0 size:n];
                [enc endEncoding];
                wait(cb);
            };
            id<MTLBuffer> scratch = nil;
            auto submit = [&](size_t n, auto fn) {
                if (n > scratch.length) {
                    scratch = [env.dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
                    hw_check(scratch != nil, "Metal scratch");
                }
                auto workspace = n ? ftq_buf_mtl((__bridge void *)scratch, 0, n) : ftq_buf_null();
                id<MTLCommandBuffer> cb = [env.queue commandBuffer];
                auto cmd = ftq_cmd_metal((__bridge void *)cb, nil, workspace, FTQ_CMD_DEFAULT);
                hw_check(fn(cmd) == FTQ_OK, "Metal invocation");
                wait(cb);
            };
            return run_efficiency(cfg, "metal", env.ctx, upload, read, submit, copy, [&]{ [buffers removeAllObjects]; });
        }
    }
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::RowTile) {
        if (run_metal_row_tile(env, cfg) != 0) return 1;
    }
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::MoeRot) {
        if (run_metal_moe_rot(env, cfg) != 0) return 1;
    }
    return 0;
}

} // namespace ftq_bench
