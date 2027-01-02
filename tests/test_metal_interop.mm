// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// End-to-end Apple Metal zero-copy & async MTLCommandBuffer interop tests
// (validates the exact integration path used by llama.cpp / external runtimes).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/test_metal_v2_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define MCHECK(cond, msg)                                                                   \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

@interface FTQTestEncoderSpy : NSObject
@property(nonatomic, strong) id<MTLComputeCommandEncoder> encoder;
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nonatomic, readonly) unsigned dispatches;
@property(nonatomic, readonly) NSUInteger maxDepth;
@property(nonatomic, readonly) NSUInteger splitRows;
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline;
@end

@implementation FTQTestEncoderSpy
- (id<MTLDevice>)device { return self.encoder.device; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline {
    ++_dispatches;
    [self.encoder setComputePipelineState:pipeline];
}
- (void)dispatchThreadgroups:(MTLSize)groups threadsPerThreadgroup:(MTLSize)threads {
    if (groups.depth > 1) _splitRows = groups.height;
    _maxDepth = std::max(_maxDepth, groups.depth);
    [self.encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}
- (id)forwardingTargetForSelector:(SEL)selector {
    return [self.encoder respondsToSelector:selector] ? self.encoder : [super forwardingTargetForSelector:selector];
}
@end

namespace {

uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

ftq_encode_opts fast_metal_encode_opts(uint32_t quality = FTQ_QUALITY_FAST) {
    ftq_encode_opts eo{};
    ftq_encode_opts_init(&eo);
    eo.quality = quality;
    eo.refine_iters = 1u;
    return eo;
}

/* ---------- 15. Fused epilogue (ftq_metal_encode_gemm_f32_with_epilogue / ftq_metal_encode_moe_gemm_f32_with_epilogue) ---------- */

struct EpTensors {
    std::vector<ftq::OwnedTensor> host;
    std::vector<ftq_metal_tensor *> dev;
};

int ep_make_dense(ftq_metal_ctx *ctx, ftq::ThreadPool &pool, uint32_t rows, uint32_t cols, uint32_t flags,
                  uint32_t seed, uint16_t q3, uint8_t lut, EpTensors &out) {
    std::vector<float> w((size_t)rows * cols);
    for (size_t i = 0; i < w.size(); ++i)
        w[i] = 0.3f * std::sin((float)(i * 7 + seed * 131 + 1)) + 0.05f * std::cos((float)(i * 3 + seed));
    ftq_encode_opts eo{};
    ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
    eo.quality = FTQ_QUALITY_FAST;
    out.host.push_back(ftq::encode_f32(w.data(), rows, cols, q3, flags, FTQ_QUALITY_FAST, &pool, &eo, lut));
    auto tv = out.host.back().view();
    ftq_metal_tensor *mt = nullptr;
    MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK && mt != nullptr, "ep dense tensor create");
    out.dev.push_back(mt);
    return 0;
}

/* Zero-copy dense tensor wrapping a serialized blob placed at a non-zero byte offset of a shared MTLBuffer. */
int ep_make_blob_tensor(id<MTLDevice> dev, ftq_metal_ctx *ctx, const ftq::OwnedTensor &h, size_t byte_off,
                        std::vector<id<MTLBuffer>> &keep, ftq_metal_tensor **out) {
    auto tv = h.view();
    uint64_t sz = 0u;
    MCHECK(ftq_blob_size(&tv, &sz) == FTQ_OK, "ep blob tensor size");
    std::vector<uint8_t> blob(sz);
    MCHECK(ftq_blob_write(&tv, blob.data(), sz, &sz) == FTQ_OK, "ep blob tensor write");
    id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)sz + byte_off options:MTLResourceStorageModeShared];
    std::memcpy((uint8_t *)buf.contents + byte_off, blob.data(), (size_t)sz);
    keep.push_back(buf);
    MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)buf, byte_off, sz, out) == FTQ_OK &&
               *out != nullptr,
           "ep blob tensor from_blob_buffer");
    return 0;
}

/* Builds a tight-packed MoE table (blob_stride_bytes == 0) from host slot tensors. */
/* Slot s of the table holds host tensor slots[(s + rot) % n] (rot > 0 reuses encodings for a distinct gate table). */
int ep_make_moe_table(id<MTLDevice> dev, ftq_metal_ctx *ctx, std::vector<ftq::OwnedTensor> &slots, size_t rot,
                      std::vector<id<MTLBuffer>> &keep, ftq_metal_moe_table **out) {
    std::vector<uint8_t> headers(slots.size() * 64u, 0u);
    std::vector<std::vector<uint8_t>> blobs(slots.size());
    uint64_t total = 0u;
    for (size_t s = 0; s < slots.size(); ++s) {
        auto tv = slots[(s + rot) % slots.size()].view();
        uint64_t sz = 0u;
        MCHECK(ftq_blob_size(&tv, &sz) == FTQ_OK, "ep moe blob size");
        blobs[s].resize(sz);
        MCHECK(ftq_blob_write(&tv, blobs[s].data(), sz, &sz) == FTQ_OK, "ep moe blob write");
        std::memcpy(headers.data() + s * 64u, blobs[s].data(), 64u);
        total += sz;
    }
    id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)total + 64u options:MTLResourceStorageModeShared];
    uint64_t cur = 64u;
    for (size_t s = 0; s < slots.size(); ++s) {
        std::memcpy((uint8_t *)buf.contents + cur, blobs[s].data(), blobs[s].size());
        cur += blobs[s].size();
    }
    keep.push_back(buf);
    MCHECK(ftq_metal_moe_table_from_blob_buffer(ctx, (uint32_t)slots.size(), headers.data(), (__bridge void *)buf,
                                                64u, 0u, out) == FTQ_OK && *out != nullptr,
           "ep moe table create");
    return 0;
}

ftq::OwnedTensor make_constant_tiles(uint32_t rows, uint32_t cols, float scale, uint16_t rate = 16u) {
    ftq::OwnedTensor tensor;
    ftq_format_init(&tensor.fmt, rows, cols, rate);
    tensor.fmt.scale_kind = FTQ_SCALE_FP32;
    tensor.payload.assign((size_t)rows * cols * rate / 64u, 0x55u);
    std::vector<float> scales(rows, scale);
    tensor.scales.resize(scales.size() * sizeof(float));
    std::memcpy(tensor.scales.data(), scales.data(), tensor.scales.size());
    return tensor;
}

int test_fp16_scale_extremes(id<MTLDevice> dev, ftq_metal_ctx *ctx, float scale, float input) {
    constexpr uint32_t rows = 16u, cols = 16u, batch = 16u;
    const auto normal = make_constant_tiles(rows, cols, 1.0f);
    auto normal_view = normal.view();
    float decoded[rows * cols];
    MCHECK(ftq_decode_f32(&normal_view, 0u, 0u, decoded, cols * sizeof(float), 0u, nullptr) == FTQ_OK,
           "fp16 scaling reference weights");
    auto tensor = make_constant_tiles(rows, cols, scale);
    auto tv = tensor.view();
    ftq_metal_tensor *w = nullptr;
    MCHECK(ftq_metal_tensor_create(ctx, &tv, &w) == FTQ_OK, "fp16 scaling tensor");
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> x = [dev newBufferWithLength:batch * cols * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:batch * rows * sizeof(float) options:MTLResourceStorageModeShared];
    std::fill_n((float *)x.contents, batch * cols, input);
    id<MTLBuffer> bias = [dev newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];
    std::fill_n((float *)bias.contents, rows, 0.0f);
    ftq_epilogue_desc ep;
    ftq_epilogue_desc_init(&ep);
    ep.bias_kind = FTQ_BIAS_BCAST;
    for (bool fused : {false, true}) {
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        const ftq_status status = fused
            ? ftq_metal_encode_gemm_f32_with_epilogue(ctx, w, nullptr, (__bridge void *)cmd, batch,
                  (__bridge void *)x, 0u, 0, (__bridge void *)bias, 0u, nullptr, 0u, &ep,
                  (__bridge void *)y, 0u, 0, FTQ_GEMM_ALLOW_FP16)
            : ftq_metal_encode_gemm_f32(ctx, w, (__bridge void *)cmd, batch,
                  (__bridge void *)x, 0u, 0, (__bridge void *)y, 0u, 0, FTQ_GEMM_ALLOW_FP16);
        MCHECK(status == FTQ_OK, "fp16 scaling encode");
        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "fp16 scaling command");
        for (uint32_t r = 0; r < rows; ++r) {
            double dot = 0.0;
            for (uint32_t c = 0; c < cols; ++c) dot += decoded[r * cols + c];
            const double ref = dot * double(scale) * double(input);
            for (uint32_t b = 0; b < batch; ++b) {
                const float result = ((float *)y.contents)[b * rows + r];
                if (!(std::fabs(result - ref) <= 0.002 * std::fabs(ref))) {
                    std::fprintf(stderr, "Metal FP16 fused=%d scale=%g input=%g reference=%g result=%g\n",
                                 fused, scale, input, ref, result);
                    ftq_metal_tensor_destroy(w);
                    MCHECK(false, "fp16 scaling preserves representable output");
                }
            }
        }
    }
    ftq_metal_tensor_destroy(w);
    return 0;
}

enum class ReduceCase { SplitK, Missing, SkipMissing, MixedRate, VariableRate };

int test_weighted_reduce_limits(id<MTLDevice> dev, ftq_metal_ctx *ctx, ReduceCase test) {
    constexpr uint32_t rows = 16u, cols = 64u;
    std::vector<ftq::OwnedTensor> slots{make_constant_tiles(rows, cols, 1e20f)};
    if (test == ReduceCase::MixedRate || test == ReduceCase::VariableRate) {
        std::vector<float> weights(rows * cols, 0.125f);
        ftq_encode_opts opts;
        ftq_encode_opts_init(&opts);
        opts.refine_iters = 1u;
        opts.quality = FTQ_QUALITY_FAST;
        const uint16_t rates[]{16u};
        if (test == ReduceCase::VariableRate) opts.row_rates_q3 = rates;
        slots.push_back(ftq::encode_f32(weights.data(), rows, cols, 24u,
                                      test == ReduceCase::VariableRate ? FTQ_FLAG_VAR_RATE : 0u,
                                      FTQ_QUALITY_FAST, nullptr, &opts));
    }
    std::vector<id<MTLBuffer>> keep;
    ftq_metal_moe_table *table = nullptr;
    if (ep_make_moe_table(dev, ctx, slots, 0u, keep, &table) != 0) return 1;

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> x = [dev newBufferWithLength:cols * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ids = [dev newBufferWithLength:sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> probs = [dev newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
    std::fill_n((float *)x.contents, cols, 0.0f);
    std::fill_n((float *)x.contents, 16u, 1e20f);
    std::fill_n((float *)x.contents + 32u, 16u, -1e20f);
    std::fill_n((float *)y.contents, rows, 42.0f);
    *(int32_t *)ids.contents = test == ReduceCase::Missing || test == ReduceCase::SkipMissing ? -1 : 0;
    *(float *)probs.contents = 1.0f;
    ftq_moe_gemm_desc desc;
    ftq_moe_gemm_desc_init(&desc);
    desc.top_k = desc.n_tokens = desc.n_x_slots = 1u;
    desc.moe_flags = test == ReduceCase::SkipMissing ? FTQ_MOE_SKIP_MISSING : 0u;

    id<MTLCommandBuffer> cmd = [q commandBuffer];
    ftq_status status = ftq_metal_encode_moe_gemm_f32_weighted_reduce(
        ctx, table, (__bridge void *)cmd, &desc, (__bridge void *)ids, 0u, nullptr, 0u,
        (__bridge void *)x, 0u, (__bridge void *)probs, 0u, 0u, 0u, nullptr, 0u, 0u,
        (__bridge void *)y, 0u, 0u);
    if (status == FTQ_OK) {
        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "weighted reduce command");
    }
    ftq_metal_moe_table_destroy(table);
    switch (test) {
    case ReduceCase::SplitK:
    case ReduceCase::Missing:
        MCHECK(status == FTQ_OK, "weighted reduce encode");
        for (uint32_t r = 0; r < rows; ++r) {
            MCHECK(((float *)y.contents)[r] == 0.0f,
                   test == ReduceCase::SplitK ? "weighted reduce cancels partial dots before applying large scale"
                                              : "missing expert contributes zero by default");
        }
        break;
    case ReduceCase::SkipMissing:
        MCHECK(status == FTQ_ERROR_UNSUPPORTED, "weighted reduce rejects SKIP_MISSING");
        MCHECK(*(float *)y.contents == 42.0f, "weighted reduce leaves output untouched when rejecting flags");
        break;
    case ReduceCase::MixedRate:
        MCHECK(status == FTQ_ERROR_UNSUPPORTED, "weighted reduce rejects mixed rates");
        break;
    case ReduceCase::VariableRate:
        MCHECK(status == FTQ_ERROR_UNSUPPORTED, "weighted reduce rejects variable rates");
        break;
    }
    return 0;
}

int test_weighted_reduce_extreme_experts(id<MTLDevice> dev, ftq_metal_ctx *ctx, uint32_t top_k,
                                        uint16_t rate, float input, float first_prob,
                                        uint32_t n_tokens = 1u, uint32_t prec_flags = 0u) {
    constexpr uint32_t rows = 16u, cols = 64u;
    const float residual_value = rate == 16u ? 1.25f : 0.0f;
    std::vector<ftq::OwnedTensor> slots{make_constant_tiles(rows, cols, rate == 16u ? 1e20f : 0.01f, rate)};
    std::vector<id<MTLBuffer>> keep;
    ftq_metal_moe_table *table = nullptr;
    if (ep_make_moe_table(dev, ctx, slots, 0u, keep, &table) != 0) return 1;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> x = [dev newBufferWithLength:(size_t)n_tokens * top_k * cols * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [dev newBufferWithLength:(size_t)n_tokens * rows * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> residual = [dev newBufferWithLength:(size_t)n_tokens * rows * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> ids = [dev newBufferWithLength:(size_t)n_tokens * top_k * sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> probs = [dev newBufferWithLength:(size_t)n_tokens * top_k * sizeof(float) options:MTLResourceStorageModeShared];
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        float *xt = (float *)x.contents + (size_t)t * top_k * cols;
        std::fill_n(xt, cols, input);
        std::fill_n(xt + cols, (top_k - 1u) * cols, -input);
        int32_t *it = (int32_t *)ids.contents + (size_t)t * top_k;
        std::fill_n(it, top_k, -1);
        it[0] = 0;
        if (rate == 16u && !(first_prob < 1.0f && first_prob > 0.0f)) it[top_k - 1u] = 0;
        float *pt = (float *)probs.contents + (size_t)t * top_k;
        std::fill_n(pt, top_k, 1.0f);
        pt[0] = first_prob;
    }
    std::fill_n((float *)residual.contents, (size_t)n_tokens * rows, residual_value);
    ftq_moe_gemm_desc desc;
    ftq_moe_gemm_desc_init(&desc);
    desc.prec_flags = prec_flags;
    desc.n_tokens = n_tokens;
    desc.n_x_slots = desc.top_k = top_k;
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    const ftq_status status = ftq_metal_encode_moe_gemm_f32_weighted_reduce(
        ctx, table, (__bridge void *)cmd, &desc, (__bridge void *)ids, 0u, nullptr, 0u,
        (__bridge void *)x, 0u, (__bridge void *)probs, 0u, 0u, 0u, (__bridge void *)residual, 0u, 0u,
        (__bridge void *)y, 0u, 0u);
    MCHECK(status == FTQ_OK, "weighted reduce extreme experts encode");
    [cmd commit];
    [cmd waitUntilCompleted];
    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "weighted reduce extreme experts command");
    ftq_metal_moe_table_destroy(table);
    auto view = slots[0].view();
    float weights[rows * cols];
    MCHECK(ftq_decode_f32(&view, 0u, 0u, weights, cols * sizeof(float), 0u, nullptr) == FTQ_OK,
           "weighted reduce extreme experts reference weights");
    const bool single_slot_scaled = (rate == 64u) || (first_prob < 1.0f && first_prob > 0.0f);
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        for (uint32_t r = 0; r < rows; ++r) {
            double ref = residual_value;
            if (single_slot_scaled) {
                for (uint32_t c = 0; c < cols; ++c)
                    ref += double(weights[r * cols + c]) * double(input) * double(first_prob);
            }
            const float result = ((float *)y.contents)[(size_t)t * rows + r];
            if (!std::isfinite(result) || !(std::fabs(double(result) - ref) <= 0.001 * std::fabs(ref))) {
                std::fprintf(stderr, "Metal weighted reduce T=%u pf=0x%x tok=%u top_k=%u rate=%u x=%g prob=%g actual=%g expected=%g\n",
                             n_tokens, prec_flags, t, top_k, unsigned(rate), input, first_prob, result, ref);
                MCHECK(false, "weighted reduce extreme experts preserves representable output");
            }
        }
    }
    return 0;
}

struct SplitKCase {
    unsigned m, depth, grid_rows;
    bool padded = false, overlap = false;
};

int check_dense_split_k(id<MTLDevice> dev, ftq_metal_ctx *ctx, unsigned n, unsigned k,
                        std::initializer_list<SplitKCase> cases) {
    auto queue = [dev newCommandQueue];
    auto x = [dev newBufferWithLength:513 * k * 4 options:MTLResourceStorageModeShared];
    auto y = [dev newBufferWithLength:513 * (n + 1) * 4 options:MTLResourceStorageModeShared];
    for (unsigned i = 0; i < 513 * k; ++i)
        static_cast<float *>(x.contents)[i] = std::sin(i * 0.013f) * (i / k == 64 ? 1e5f : 1.0f);
    for (unsigned bits : {3u, 4u}) {
        auto tensor = make_constant_tiles(n, k, 0.01f, 8u * bits);
        tensor.fmt.flags = FTQ_FLAG_ROT_BOTH_128;
        tensor.fmt.lut_kind = bits == 3 ? FTQ_LUT_INT8_1024 : FTQ_LUT_FP16_1024;
        tensor.signs_in.assign(k / 8, 0x69);
        tensor.signs_out.assign(n / 8, 0x36);
        uint32_t seed = 71;
        for (auto &v : tensor.payload) {
            seed = seed * 1664525u + 1013904223u;
            v = uint8_t(seed >> 24);
        }
        auto tv = tensor.view();
        ftq_metal_tensor *w = nullptr;
        MCHECK(ftq_metal_tensor_create(ctx, &tv, &w) == FTQ_OK, "split K bind");
        for (auto [m, depth, grid_rows, padded, overlap] : cases) @autoreleasepool {
            const unsigned ld = n + unsigned(padded);
            std::memset(y.contents, 0xff, y.length);
            if (overlap) {
                MCHECK(k <= n, "test input fits aliased output");
                std::memcpy(y.contents, x.contents, m * k * sizeof(float));
            }
            auto cb = [queue commandBuffer];
            FTQTestEncoderSpy *spy = [FTQTestEncoderSpy new];
            spy.encoder = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto cmd = ftq_cmd_metal((__bridge void *)cb, (__bridge void *)spy,
                                     ftq_buf_null(), FTQ_CMD_MTL_CONCURRENT);
            ftq_linear_op op;
            ftq_linear_op_init(&op);
            op.batch = m;
            op.x_dtype = op.y_dtype = FTQ_DTYPE_F32;
            op.x = ftq_buf_mtl((__bridge void *)x, 0, x.length);
            op.y = ftq_buf_mtl((__bridge void *)y, 0, y.length);
            if (overlap) op.x = op.y;
            if (padded) op.y_row_stride_bytes = ld * sizeof(float);
            op.prec_flags = FTQ_PREC_ALLOW_FP16;
            MCHECK(ftq_linear(ctx, &cmd, w, &op) == FTQ_OK, "split K encode");
            [spy.encoder endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MCHECK(cb.status == MTLCommandBufferStatusCompleted, "split K complete");
            MCHECK(spy.maxDepth == depth && spy.splitRows == grid_rows, "split K grid shape");
            std::vector<float> ref(n);
            for (unsigned row = 0; row < m; ++row) {
                if (row != 0 && row + 1 != m && row % 32 != 0 && row % 32 != 31 &&
                    row != 15 && row != 16) continue;
                MCHECK(ftq_gemv_f32(&tv, static_cast<float *>(x.contents) + row*k, ref.data(), nullptr) == FTQ_OK,
                       "split K boundary reference");
                double err = 0, norm = 0;
                for (unsigned i = 0; i < n; ++i) {
                    double d = static_cast<float *>(y.contents)[row*ld+i] - ref[i];
                    err += d*d;
                    norm += double(ref[i])*ref[i];
                }
                MCHECK(std::sqrt(err/norm) < .001, "split K boundary relative L2");
            }
        }
        if (n == 4096 && k == 2560) {
            // Grow and reuse planes in ordered passes. A borrowed concurrent encoder
            // must keep the same three projections independent.
            constexpr unsigned batches[] = {16, 128, 32};
            for (bool concurrent : {false, true}) @autoreleasepool {
                auto cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = concurrent
                    ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : nil;
                auto cmd = ftq_cmd_metal((__bridge void *)cb, (__bridge void *)enc, ftq_buf_null(),
                                         concurrent ? FTQ_CMD_MTL_CONCURRENT : 0);
                std::memset(y.contents, 0xff, y.length);
                for (unsigned j = 0; j < 3; ++j) {
                    ftq_linear_op op;
                    ftq_linear_op_init(&op);
                    op.batch = batches[j];
                    op.x_dtype = op.y_dtype = FTQ_DTYPE_F32;
                    op.x = ftq_buf_mtl((__bridge void *)x, j * k * 4, op.batch * k * 4);
                    op.y = ftq_buf_mtl((__bridge void *)y, j * 128 * n * 4, op.batch * n * 4);
                    op.prec_flags = FTQ_PREC_ALLOW_FP16;
                    MCHECK(ftq_linear(ctx, &cmd, w, &op) == FTQ_OK, "split K multi-pass encode");
                }
                if (enc) [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                MCHECK(cb.status == MTLCommandBufferStatusCompleted, "split K multi-pass complete");
                std::vector<float> ref(n);
                for (unsigned j = 0; j < 3; ++j) {
                    const unsigned last = batches[j] - 1;
                    MCHECK(ftq_gemv_f32(&tv, static_cast<float *>(x.contents) + (j+last)*k,
                                       ref.data(), nullptr) == FTQ_OK, "split K multi-pass reference");
                    double err = 0, norm = 0;
                    for (unsigned i = 0; i < n; ++i) {
                        double d = static_cast<float *>(y.contents)[(j*128+last)*n+i] - ref[i];
                        err += d*d;
                        norm += double(ref[i])*ref[i];
                    }
                    MCHECK(std::sqrt(err/norm) < .001, "split K multi-pass accuracy");
                }
            }
        }
        ftq_metal_tensor_destroy(w);
    }
    return 0;
}

int test_dense_split_k(id<MTLDevice> dev, ftq_metal_ctx *ctx) {
    if (![dev.name isEqualToString:@"Apple M5 Ultra"]) return 0;
    // Populate the same K/rate cache first with an unsupported small N (< 1024), then verify generalized M=16..64 Split-K on N=2048.
    if (check_dense_split_k(dev, ctx, 512, 2560, {{64,1,0}})) return 1;
    if (check_dense_split_k(dev, ctx, 2048, 2560, {{16,10,1}, {32,10,1}, {64,10,1}, {128,1,0}})) return 1;
    // A zero row count denotes the original unsplit path. Include ragged M and K tails.
    if (check_dense_split_k(dev, ctx, 4096, 2560,
            {{1,1,0}, {15,1,0}, {16,8,1}, {17,6,1}, {32,6,1}, {33,5,1}, {63,5,1}, {64,5,1},
             {65,5,1}, {96,5,1}, {97,4,2}, {128,4,2}, {129,2,3}, {257,3,5}, {384,1,0},
             {512,2,8}, {513,1,0}, {65,1,0,true}, {65,1,0,false,true}})) return 1;
    if (check_dense_split_k(dev, ctx, 1024, 2560,
            {{16,16,1}, {31,12,2}, {64,16,1}, {65,12,2}, {193,6,4}, {512,3,8}})) return 1;
    if (check_dense_split_k(dev, ctx, 2560, 4096,
            {{16,10,1}, {32,10,1}, {64,10,1}, {65,8,3}, {127,5,2}, {192,8,3}, {512,3,8}})) return 1;
    if (check_dense_split_k(dev, ctx, 9728, 2560,
            {{16,3,1}, {47,3,1}, {65,2,1}, {97,3,2}, {128,3,2}, {129,1,0}, {512,1,0}})) return 1;
    if (check_dense_split_k(dev, ctx, 2560, 9728,
            {{16,12,1}, {64,12,1}, {80,8,3}, {128,12,2}, {192,8,3}, {256,6,4},
             {320,5,5}, {384,4,6}, {448,3,7}, {512,3,8}})) return 1;
    return 0;
}

int test_borrowed_encoder_rebind(id<MTLDevice> dev, ftq_metal_ctx *ctx) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    FTQTestEncoderSpy *spy = [FTQTestEncoderSpy new];
    FTQTestEncoderSpy *other_spy = [FTQTestEncoderSpy new];
    spy.encoder = enc;
    other_spy.encoder = enc;

    ftq_metal_ctx *other = nullptr;
    MCHECK(ftq_ctx_create_metal((__bridge void *)dev, &other) == FTQ_OK, "second Metal context");

    id<MTLBuffer> x = [dev newBufferWithLength:128u * sizeof(float) options:MTLResourceStorageModeShared];
    std::fill_n((float *)x.contents, 128u, 1.0f);
    ftq_fwht128_op fop{};
    ftq_fwht128_op_init(&fop);
    fop.dtype = FTQ_DTYPE_F32;
    fop.batch = 1u;
    fop.padded_width = 128u;
    fop.data = ftq_buf_mtl((__bridge void *)x, 0u, x.length);

    ftq_cmd c1 = ftq_cmd_metal((__bridge void *)cmd, (__bridge void *)spy, ftq_buf_null(), 0u);
    ftq_cmd c2 = ftq_cmd_metal((__bridge void *)cmd, (__bridge void *)other_spy, ftq_buf_null(), 0u);
    MCHECK(ftq_fwht128(ctx, &c1, &fop) == FTQ_OK && ftq_fwht128(other, &c2, &fop) == FTQ_OK,
           "encode through each borrowed encoder");
    const bool isolated = spy.dispatches == 1u && other_spy.dispatches == 1u;
    ftq_ctx_destroy(other);
    MCHECK(isolated, "stateless borrowed encoder bindings are isolated per dispatch");
    [enc endEncoding];

    ftq_cmd c_unborrowed = ftq_cmd_metal((__bridge void *)cmd, nullptr, ftq_buf_null(), 0u);
    MCHECK(ftq_fwht128(ctx, &c_unborrowed, &fop) == FTQ_OK,
           "encode using a new encoder without borrowed encoder");
    [cmd commit];
    [cmd waitUntilCompleted];
    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "rebound command completed");
    MCHECK(std::fabs(*(float *)x.contents - std::sqrt(128.0f)) < 1e-4f,
           "unborrowed dispatch must not use previous borrowed encoder");
    MCHECK(spy.dispatches == 1u, "cleared borrowed encoder must not receive unborrowed dispatch");
    return 0;
}

/* 18b. Dense F32 linear on ROW_TILE (selectable through FTQ_METAL_SECTION=18b) */
int ep_run_section18b(id<MTLDevice> dev, ftq_metal_ctx *ctx) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    ftq::ThreadPool pool(4);
    const ftq_encode_opts fast_eo = fast_metal_encode_opts();
    /* 18b. Dense F32 linear on ROW_TILE: every rate, batch 1..9, padded strides, unaligned x and aliased x/y */
    {
        double worst = 0.0;
        uint32_t n_cases = 0u;
        for (uint32_t shape = 0u; shape < 2u; ++shape) {
            const uint32_t R = shape ? 133u : 7u, C = shape ? 384u : 200u;
            std::vector<float> Wl((size_t)R * C);
            for (size_t i = 0; i < Wl.size(); ++i)
                Wl[i] = 0.35f * std::sin((float)(i * 17 + 5)) * (1.0f + 0.1f * (float)((i / C) % 9u));
            for (uint32_t fl : {FTQ_FLAG_ROW_TILE, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128}) {
                for (uint16_t q3 = 8u; q3 <= 64u; ++q3) {
                    if (shape && (q3 % 4u) != 0u) continue;
                    /* alternate 1024- and 512-entry LUTs */
                    const uint8_t lk = (q3 & 1u) ? (uint8_t)FTQ_LUT_INT8_512 : ftq_default_lut_kind_for(fl, q3);
                    auto enc = ftq::encode_f32(Wl.data(), R, C, q3, fl, FTQ_QUALITY_FAST, &pool, &fast_eo, lk);
                    auto tv = enc.view();
                    std::vector<float> dec((size_t)R * C);
                    MCHECK(ftq_decode_f32(&tv, 0, 0, dec.data(), (ptrdiff_t)(C * sizeof(float)), 0u, nullptr) == FTQ_OK,
                           "row_tile linear cpu ref");
                    ftq_metal_tensor *mt = nullptr;
                    MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "row_tile linear tensor");
                    for (uint32_t M : {1u, 2u, 3u, 7u, 9u, 16u}) { /* chunks of 1, 2, 2+1, 4+2+1, 8+1 and 8+8 */
                        for (uint32_t alias = 0u; alias < 2u; ++alias) {
                            const uint32_t ldx = C + ((M & 1u) ? 5u : 6u), ldy = R + 3u, x0 = 1u; /* odd strides stage x, even ones bind it */
                            const size_t total = (size_t)x0 + (size_t)M * std::max(ldx, ldy) + 16u;
                            id<MTLBuffer> bx = [dev newBufferWithLength:total * sizeof(float) options:MTLResourceStorageModeShared];
                            id<MTLBuffer> by = alias ? bx : [dev newBufferWithLength:total * sizeof(float) options:MTLResourceStorageModeShared];
                            float *px = (float *)bx.contents, *py = (float *)by.contents;
                            for (size_t i = 0; i < total; ++i) py[i] = 77.0f;
                            std::vector<float> xr((size_t)M * C);
                            for (uint32_t m = 0; m < M; ++m)
                                for (uint32_t k = 0; k < C; ++k) {
                                    xr[(size_t)m * C + k] = std::cos((float)(m * 31u + k * 7u + 3u)) * (float)(1u + m);
                                    px[x0 + (size_t)m * ldx + k] = xr[(size_t)m * C + k];
                                }
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            MCHECK(ftq_metal_encode_gemm_f32(ctx, mt, (__bridge void *)cb, M,
                                                             (__bridge void *)bx, x0 * sizeof(float), (ptrdiff_t)(ldx * sizeof(float)),
                                                             (__bridge void *)by, 0u, (ptrdiff_t)(ldy * sizeof(float)), 0u) == FTQ_OK,
                                   "row_tile gemm_f32 encodes");
                            [cb commit];
                            [cb waitUntilCompleted];
                            MCHECK(cb.status == MTLCommandBufferStatusCompleted, "row_tile gemm_f32 completed");
                            for (uint32_t m = 0; m < M; ++m) {
                                for (uint32_t r = 0; r < R; ++r) {
                                    double ref = 0.0, mag = 0.0;
                                    for (uint32_t k = 0; k < C; ++k) {
                                        const double t = (double)dec[(size_t)r * C + k] * (double)xr[(size_t)m * C + k];
                                        ref += t;
                                        mag += std::fabs(t);
                                    }
                                    const double err = std::fabs((double)py[(size_t)m * ldy + r] - ref) / (mag + 1e-30);
                                    MCHECK(std::isfinite(err), "row_tile gemm_f32 output is finite");
                                    worst = std::max(worst, err);
                                }
                                if (!alias) MCHECK(py[(size_t)m * ldy + R] == 77.0f, "row_tile gemm_f32 keeps y padding");
                            }
                            ++n_cases;
                        }
                    }
                    std::vector<float> hx(C, 0.5f), hy(R, 0.0f);
                    MCHECK(ftq_metal_gemv_f32(ctx, mt, hx.data(), hy.data()) == FTQ_OK, "row_tile gemv_f32");
                    for (uint32_t r = 0; r < R; ++r) {
                        double ref = 0.0, mag = 1e-30;
                        for (uint32_t k = 0; k < C; ++k) {
                            ref += 0.5 * (double)dec[(size_t)r * C + k];
                            mag += 0.5 * std::fabs((double)dec[(size_t)r * C + k]);
                        }
                        MCHECK(std::fabs((double)hy[r] - ref) / mag < 2e-6, "row_tile gemv_f32 matches decoded reference");
                    }
                    ftq_metal_tensor_destroy(mt);
                }
            }
        }
        std::printf("[INFO] 18b. row_tile linear: %u cases, worst |err| / sum|w*x| = %.3g\n", n_cases, worst);
        MCHECK(worst < 2e-6, "row_tile gemm_f32 matches decoded reference");
    }
    std::printf("[PASS] 18b. Metal row-trellis dense F32 linear verified\n");
    return 0;
}

/* 15f. Non-nc=32 / high fine-bit parity guardrails for the fused epilogue: q3 = 27 (nc != 32 -> EP_CLUT_KEY
 * constant LUT), q3 = 44 (fine_bits = 3 compile-time specialization) and q3 = 64 (fine_bits = 6 factored path).
 * Dense: single+bias, dual GLU sharing the up LUT (own_b = false) and dual GLU with a distinct gate LUT
 * (own_b = true) at M = 1 / 6. MoE (q3 = 27 / 44, uniform-rate 2-slot tables reusing the dense encodings):
 * T = 1 decode and T = 12 / 24 grouped prefill where every slot receives all T tokens (m_len = 12 -> 16 x 64 and
 * m_len = 24 -> 32 x 64 matmul2d tiles), F32 and ALLOW_FP16 (+ forced simdgroup MMA). Error metric:
 * max|gpu - ref| / max|ref| against ftq_gemm_f32_with_epilogue (per routed pair for MoE). F32 paths must stay below 1e-4.
 * FP16 grouped prefill rounds activations and decoded weights to half precision (measured up to ~2.1e-3 at this
 * shape on M5 Ultra), so it is bounded at 1e-2. Encode cost scales with cols, so tensors are 64 x 64 to keep the
 * section fast. */
int ep_run_section15f(id<MTLDevice> dev, ftq_metal_ctx *ctx) {
    if (test_dense_split_k(dev, ctx) != 0) return 1;
    int limit_failures = test_fp16_scale_extremes(dev, ctx, 1e30f, 1e-37f);
    limit_failures += test_fp16_scale_extremes(dev, ctx, 1e30f, 1e-39f);
    limit_failures += test_fp16_scale_extremes(dev, ctx, 1e30f, 0.0f);
    limit_failures += test_fp16_scale_extremes(dev, ctx, 1e37f, 1e-10f);
    limit_failures += test_fp16_scale_extremes(dev, ctx, 1e-38f, 1e37f);
    for (auto test : {ReduceCase::SplitK, ReduceCase::Missing, ReduceCase::SkipMissing,
                      ReduceCase::MixedRate, ReduceCase::VariableRate})
        limit_failures += test_weighted_reduce_limits(dev, ctx, test);
    for (uint32_t top_k : {2u, 8u, 16u, 17u}) {
        for (int grouped = 0; grouped < 2; ++grouped) {
            const uint32_t nt = grouped ? 16u : 1u;
            const uint32_t pf = grouped ? (FTQ_PREC_ALLOW_FP16 | FTQ_EXEC_PREFILL) : 0u;
            limit_failures += test_weighted_reduce_extreme_experts(dev, ctx, top_k, 16u, 1e20f, 1.0f, nt, pf);
            limit_failures += test_weighted_reduce_extreme_experts(dev, ctx, top_k, 16u, 1.0f, 1.0f, nt, pf);
            limit_failures += test_weighted_reduce_extreme_experts(dev, ctx, top_k, 16u, 1e20f, 1e-10f, nt, pf);
            limit_failures += test_weighted_reduce_extreme_experts(dev, ctx, top_k, 64u, 1e36f, 1.0f, nt, pf);
            limit_failures += test_weighted_reduce_extreme_experts(dev, ctx, top_k, 64u, 1e38f, 1.0f, nt, pf);
            limit_failures += test_weighted_reduce_extreme_experts(dev, ctx, top_k, 64u, 1e38f, 0.0f, nt, pf);
        }
    }
    limit_failures += test_borrowed_encoder_rebind(dev, ctx);
    {
        ftq_ctx *pub_ctx = nullptr;
        MCHECK(ftq_ctx_create_metal(nullptr, &pub_ctx) == FTQ_OK && pub_ctx != nullptr, "15f create pub_ctx");
        id<MTLDevice> pdev = (__bridge id<MTLDevice>)ftq_metal_device(pub_ctx);
        ftq::ThreadPool rpool(2);
        std::vector<float> rw(128u * 128u, 0.15f);
        ftq_encode_opts reo0{}, reo1{};
        ftq_encode_opts_init(&reo0); ftq_encode_opts_init(&reo1);
        reo0.quality = reo1.quality = FTQ_QUALITY_FAST;
        reo0.refine_iters = reo1.refine_iters = 1u;
        reo0.sign_seed = 0x1111ull; reo1.sign_seed = 0x2222ull;
        auto ru = ftq::encode_f32(rw.data(), 128u, 128u, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128,
                                  FTQ_QUALITY_FAST, &rpool, &reo0, FTQ_LUT_E2M1_1024);
        auto rg = ftq::encode_f32(rw.data(), 128u, 128u, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128,
                                  FTQ_QUALITY_FAST, &rpool, &reo1, FTQ_LUT_E2M1_1024);
        ftq_tensor rtu = ru.view(), rtg = rg.view();
        uint64_t rbsz = 0u, rw0 = 0u, rw1 = 0u;
        MCHECK(ftq_blob_size(&rtu, &rbsz) == FTQ_OK, "15f rot moe blob_size");
        const size_t rst = (size_t)((rbsz + 15ull) & ~15ull);
        id<MTLBuffer> rmb_u = [pdev newBufferWithLength:2u * rst options:MTLResourceStorageModeShared];
        id<MTLBuffer> rmb_g = [pdev newBufferWithLength:2u * rst options:MTLResourceStorageModeShared];
        for (uint32_t s = 0u; s < 2u; ++s) {
            MCHECK(ftq_blob_write(&rtu, static_cast<uint8_t *>(rmb_u.contents) + s * rst, rbsz, &rw0) == FTQ_OK &&
                   ftq_blob_write(&rtg, static_cast<uint8_t *>(rmb_g.contents) + s * rst, rbsz, &rw1) == FTQ_OK,
                   "15f rot moe blob_write");
        }
        ftq_moe_part_desc rpds[2]{};
        ftq_moe_part_desc_init(&rpds[0]); rpds[0].base = ftq_buf_mtl((__bridge void *)rmb_u, 0, rmb_u.length); rpds[0].stride_bytes = rst;
        ftq_moe_part_desc_init(&rpds[1]); rpds[1].base = ftq_buf_mtl((__bridge void *)rmb_g, 0, rmb_g.length); rpds[1].stride_bytes = rst;
        ftq_moe_table_desc rtd{};
        ftq_moe_table_desc_init(&rtd);
        rtd.mode = FTQ_MOE_TABLE_STATIC; rtd.n_slots = 2u; rtd.n_parts = 2u; rtd.parts = rpds;
        ftq_moe_table *rmtbl = nullptr;
        MCHECK(ftq_moe_table_create(pub_ctx, &rtd, &rmtbl) == FTQ_OK, "15f rot moe_table_create");
        ftq_epilogue rep{};
        ftq_epilogue_init(&rep);
        rep.glu_op = FTQ_GLU_SWIGLU;
        rep.gate_proj = ftq_proj(rmtbl, 1u);
        ftq_moe_routed_op rrop{};
        ftq_moe_routed_op_init(&rrop);
        rrop.n_tokens = 16u;
        rrop.top_k = 2u;
        rrop.n_x_slots = 1u;
        rrop.prec_flags = FTQ_PREC_ALLOW_FP16;
        rrop.epilogue = &rep;
        ftq_op_check_arg rmca{};
        ftq_op_check_arg_init(&rmca, FTQ_OP_MOE_ROUTED);
        rmca.moe_proj = ftq_proj(rmtbl, 0u);
        rmca.op_desc = &rrop;
        ftq_op_requirements rmrq{};
        ftq_op_requirements_init(&rmrq);
        if (!(ftq_op_check(pub_ctx, &rmca, &rmrq) == FTQ_OK && rmrq.supported == 1u &&
              rmrq.selected_path == FTQ_PATH_FP16_MMA)) {
            std::fprintf(stderr, "15f ROT_BOTH_128 dual MoE SwiGLU op_check got path=%u expected=%u\n",
                         rmrq.selected_path, FTQ_PATH_FP16_MMA);
            ++limit_failures;
        }
        ftq_moe_table_destroy(rmtbl);
        ftq_ctx_destroy(pub_ctx);
    }
    if (limit_failures != 0) return 1;

    id<MTLCommandQueue> q = [dev newCommandQueue];
    MCHECK(q != nil, "15f cmd queue");
    ftq::ThreadPool pool(4);
    auto fill = [](std::vector<float> &v, uint32_t seed, float amp) {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = amp * std::sin((float)(i * 13 + seed * 7 + 3)) + 0.02f * std::cos((float)(i + seed));
    };
    auto newbuf = [&](size_t bytes) {
        return [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    };
    auto ep_init = [](uint32_t glu, uint32_t bk) {
        ftq_epilogue_desc ep;
        ftq_epilogue_desc_init(&ep);
        ep.glu_op = glu;
        ep.bias_kind = bk;
        return ep;
    };
    auto other_lut = [](uint16_t q3) {
        const uint8_t d = ftq_default_lut_kind(q3);
        return (uint8_t)(d == FTQ_LUT_FP16_1024 ? FTQ_LUT_INT8_1024 : FTQ_LUT_FP16_1024);
    };
    /* Accumulates max|v - ref| and max|ref| over one case. */
    struct RelErr {
        double num = 0.0, den = 0.0;
        bool finite = true;
        void add(float v, float ref) {
            finite = finite && std::isfinite(v);
            num = std::max(num, (double)std::fabs(v - ref));
            den = std::max(den, (double)std::fabs(ref));
        }
        double value() const { return num / std::max(den, 1e-6); }
    };
    const double kF32Tol = 1e-4, kF16GroupedTol = 1e-2;
    double worst_dense = 0.0, worst_moe_f32 = 0.0, worst_moe_f16 = 0.0;

    const uint32_t R = 64u, K = 64u, TOPK = 2u;
    for (uint16_t q3 : {(uint16_t)16u, (uint16_t)27u, (uint16_t)32u, (uint16_t)36u,
                        (uint16_t)44u, (uint16_t)52u, (uint16_t)60u, (uint16_t)64u}) {
        /* [0] up, [1] gate (same LUT kind -> own_b = false), [2] gate (other LUT kind -> own_b = true) */
        EpTensors set;
        if (ep_make_dense(ctx, pool, R, K, 0u, 70u + q3, q3, FTQ_LUT_DEFAULT, set) != 0 ||
            ep_make_dense(ctx, pool, R, K, 0u, 71u + q3, q3, FTQ_LUT_DEFAULT, set) != 0 ||
            ep_make_dense(ctx, pool, R, K, 0u, 72u + q3, q3, other_lut(q3), set) != 0)
            return 1;
        {
            ftq_rate_spec rs{};
            MCHECK(ftq_rate_info(q3, &rs) == FTQ_OK, "15f rate info");
            for (const ftq::OwnedTensor &h : set.host) {
                auto tv = h.view();
                MCHECK(tv.fmt.rate_q3 == q3 && (tv.fmt.flags & FTQ_FLAG_VAR_RATE) == 0u, "15f static-rate tensor");
            }
            if (q3 == 16u) MCHECK(rs.nc == 32u && rs.fine_bits == 0u, "15f q3=16 -> nc=32, fb=0");
            if (q3 == 27u) MCHECK(rs.nc != 32u && rs.fine_bits == 1u, "15f q3=27 -> nc != 32, fine_bits = 1");
            if (q3 == 32u) MCHECK(rs.nc == 32u && rs.fine_bits == 2u, "15f q3=32 -> nc=32, fb=2");
            if (q3 == 36u) MCHECK(rs.nc == 40u && rs.fine_bits == 2u, "15f q3=36 -> nc=40, fb=2");
            if (q3 == 44u) MCHECK(rs.fine_bits == 3u, "15f q3=44 -> fine_bits = 3");
            if (q3 == 52u) MCHECK(rs.fine_bits == 4u, "15f q3=52 -> fine_bits = 4");
            if (q3 == 60u) MCHECK(rs.fine_bits == 5u, "15f q3=60 -> fine_bits = 5");
            if (q3 == 64u) MCHECK(rs.fine_bits == 6u, "15f q3=64 -> fine_bits = 6");
        }

        /* ---- Dense ---- */
        struct DCase {
            const char *name;
            uint32_t glu, bk;
            int g_idx;
        };
        const DCase dcases[] = {
            {"single+bcast", FTQ_GLU_NONE, FTQ_BIAS_BCAST, -1},
            {"single+full", FTQ_GLU_NONE, FTQ_BIAS_FULL, -1},
            {"dual swiglu shared-lut", FTQ_GLU_SWIGLU, FTQ_BIAS_BCAST, 1},
            {"dual geglu own-lut", FTQ_GLU_GEGLU, FTQ_BIAS_NONE, 2},
        };
        for (const DCase &cs : dcases) {
            for (uint32_t M : {1u, 6u}) {
                ftq_tensor wv = set.host[0].view();
                ftq_tensor gv{};
                if (cs.g_idx >= 0) gv = set.host[cs.g_idx].view();
                std::vector<float> hx((size_t)M * K), hb;
                fill(hx, M + q3, 0.35f);
                if (cs.bk != FTQ_BIAS_NONE) {
                    hb.assign(cs.bk == FTQ_BIAS_BCAST ? R : (size_t)M * R, 0.0f);
                    fill(hb, 33u + q3, 0.2f);
                }
                ftq_epilogue_desc ep = ep_init(cs.glu, cs.bk);
                std::vector<float> yref((size_t)M * R);
                MCHECK(ftq_gemm_f32_with_epilogue(&wv, cs.g_idx >= 0 ? &gv : nullptr, M, hx.data(), (ptrdiff_t)K * 4,
                                                  hb.empty() ? nullptr : hb.data(), nullptr, &ep, yref.data(), (ptrdiff_t)R * 4,
                                                  nullptr) == FTQ_OK,
                       "15f dense cpu reference");
                id<MTLBuffer> bx = newbuf(hx.size() * 4u), by = newbuf(yref.size() * 4u);
                id<MTLBuffer> bb = hb.empty() ? nil : newbuf(hb.size() * 4u);
                std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                if (bb) std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
                id<MTLCommandBuffer> cmd = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(ctx, set.dev[0], cs.g_idx >= 0 ? set.dev[cs.g_idx] : nullptr,
                                                               (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                                               bb ? (__bridge void *)bb : nullptr, 0u, nullptr, 0u, &ep,
                                                               (__bridge void *)by, 0u, 0, FTQ_GEMM_DEFAULT) == FTQ_OK,
                       "15f dense encode");
                [cmd commit];
                [cmd waitUntilCompleted];
                MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15f dense cmd completed");
                RelErr re;
                const float *gy = (const float *)by.contents;
                for (size_t i = 0; i < yref.size(); ++i) re.add(gy[i], yref[i]);
                worst_dense = std::max(worst_dense, re.value());
                if (!(re.finite && re.value() < kF32Tol)) {
                    std::fprintf(stderr, "15f dense q3=%u %s M=%u rel_err=%.3g\n", q3, cs.name, M, re.value());
                    MCHECK(false, "15f dense parity (rel_err < 1e-4)");
                }
            }
        }

        /* ---- MoE: uniform 2-slot tables over the shared-LUT encodings (gate table = slots rotated by one) ---- */
        {
            std::vector<ftq::OwnedTensor> slots = {set.host[0], set.host[1]};
            const uint32_t NS = (uint32_t)slots.size();
            std::vector<id<MTLBuffer>> keep;
            ftq_metal_moe_table *t_up = nullptr, *t_gate = nullptr;
            if (ep_make_moe_table(dev, ctx, slots, 0u, keep, &t_up) || ep_make_moe_table(dev, ctx, slots, 1u, keep, &t_gate))
                return 1;
            struct MCase {
                const char *name;
                uint32_t glu, bk;
                bool dual;
            };
            const MCase mcases[] = {
                {"moe single+bcast", FTQ_GLU_NONE, FTQ_BIAS_BCAST, false},
                {"moe dual swiglu", FTQ_GLU_SWIGLU, FTQ_BIAS_BCAST, true},
            };
            for (const MCase &cs : mcases) {
                for (uint32_t T : {1u, 12u, 24u}) {
                    if (q3 == 64u && T > 1u) continue;
                    for (uint32_t f16 : {0u, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
                        for (int force = 0; force < ((f16 && T > 1u) ? 2 : 1); ++force) {
                            /* k = 0 -> slot 0 and k = 1 -> slot 1 for every token (m_len = T per slot). */
                            std::vector<int32_t> ids((size_t)T * TOPK);
                            for (uint32_t t = 0; t < T; ++t) {
                                ids[(size_t)t * TOPK] = 0;
                                ids[(size_t)t * TOPK + 1u] = 1;
                            }
                            std::vector<float> hx((size_t)T * K), hb(R);
                            fill(hx, 5u * T + q3, 0.3f);
                            fill(hb, 11u, 0.2f);
                            id<MTLBuffer> bids = newbuf(ids.size() * 4u), bx = newbuf(hx.size() * 4u),
                                          bb = newbuf(hb.size() * 4u), by = newbuf((size_t)T * TOPK * R * 4u);
                            std::memcpy(bids.contents, ids.data(), ids.size() * 4u);
                            std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                            std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
                            ftq_moe_gemm_desc d{};
                            d.struct_size = sizeof(d);
                            d.prec_flags = f16;
                            d.n_tokens = T;
                            d.top_k = TOPK;
                            d.n_x_slots = 1u;
                            ftq_epilogue_desc ep = ep_init(cs.glu, cs.bk);
                            if (force) setenv("FTQ_METAL_EPILOGUE_FORCE_MMA", "1", 1);
                            id<MTLCommandBuffer> cmd = [q commandBuffer];
                            ftq_status st = ftq_metal_encode_moe_gemm_f32_with_epilogue(
                                ctx, t_up, cs.dual ? t_gate : nullptr, (__bridge void *)cmd, &d, (__bridge void *)bids,
                                0u, nullptr, 0u, (__bridge void *)bx, 0u, (__bridge void *)bb, 0u, nullptr, 0u, &ep,
                                (__bridge void *)by, 0u);
                            if (force) unsetenv("FTQ_METAL_EPILOGUE_FORCE_MMA");
                            MCHECK(st == FTQ_OK, "15f moe encode");
                            [cmd commit];
                            [cmd waitUntilCompleted];
                            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15f moe cmd completed");
                            RelErr re;
                            const float *gy = (const float *)by.contents;
                            for (uint32_t k = 0; k < TOPK; ++k) {
                                auto av = slots[k].view();
                                auto gv = slots[(k + 1u) % NS].view();
                                std::vector<float> ref((size_t)T * R);
                                MCHECK(ftq_gemm_f32_with_epilogue(&av, cs.dual ? &gv : nullptr, T, hx.data(), (ptrdiff_t)K * 4,
                                                                  hb.data(), nullptr, &ep, ref.data(), (ptrdiff_t)R * 4,
                                                                  nullptr) == FTQ_OK,
                                       "15f moe cpu reference");
                                for (uint32_t t = 0; t < T; ++t)
                                    for (uint32_t r = 0; r < R; ++r)
                                        re.add(gy[((size_t)t * TOPK + k) * R + r], ref[(size_t)t * R + r]);
                            }
                            const bool f16_grouped = f16 && T > 1u;
                            const double tol = f16_grouped ? kF16GroupedTol : kF32Tol;
                            double &worst = f16_grouped ? worst_moe_f16 : worst_moe_f32;
                            worst = std::max(worst, re.value());
                            if (!(re.finite && re.value() < tol)) {
                                std::fprintf(stderr, "15f moe q3=%u %s T=%u fp16=%u force_mma=%d rel_err=%.3g (tol %.0e)\n",
                                             q3, cs.name, T, f16 ? 1u : 0u, force, re.value(), tol);
                                MCHECK(false, "15f moe parity");
                            }
                        }
                    }
                }
            }
            ftq_metal_moe_table_destroy(t_up);
            ftq_metal_moe_table_destroy(t_gate);

            if (q3 == 16u || q3 == 36u || q3 == 44u || q3 == 52u || q3 == 64u) {
                /* 8-slot uniform table for weighted top-k reduce parity (missing id=-1, T=1/3, +/-/in-place residual). */
                std::vector<ftq::OwnedTensor> rslots;
                for (uint32_t s = 0u; s < 8u; ++s) rslots.push_back(set.host[s % NS]);
                std::vector<id<MTLBuffer>> rkeep;
                ftq_metal_moe_table *t_red = nullptr;
                if (ep_make_moe_table(dev, ctx, rslots, 0u, rkeep, &t_red)) return 1;
                ftq_epilogue_desc noop_ep = ep_init(FTQ_GLU_NONE, FTQ_BIAS_NONE);
                for (uint32_t red_k : {4u, 8u}) {
                    for (uint32_t T : {1u, 3u}) {
                        for (uint32_t x_slots : {1u, red_k}) {
                            std::vector<int32_t> rids((size_t)T * red_k);
                            std::vector<float> rprobs((size_t)T * red_k);
                            std::vector<float> rx((size_t)T * x_slots * K);
                            std::vector<float> rres((size_t)T * R);
                            fill(rx, 17u * T + red_k + q3, 0.25f);
                            fill(rres, 29u * T + q3, 0.4f);
                            for (uint32_t t = 0u; t < T; ++t) {
                                for (uint32_t k = 0u; k < red_k; ++k) {
                                    rids[(size_t)t * red_k + k] = (k == 1u && t == 0u) ? -1 : int32_t((t + k) % 8u);
                                    rprobs[(size_t)t * red_k + k] = 0.12f * (float)(k + 1u) - 0.05f * (float)(t & 1u);
                                }
                            }
                            std::vector<float> ref_nores((size_t)T * R, 0.0f), ref_res((size_t)T * R, 0.0f);
                            for (uint32_t t = 0u; t < T; ++t) {
                                for (uint32_t r = 0u; r < R; ++r) ref_res[(size_t)t * R + r] = rres[(size_t)t * R + r];
                                for (uint32_t k = 0u; k < red_k; ++k) {
                                    int32_t sid = rids[(size_t)t * red_k + k];
                                    if (sid < 0) continue;
                                    auto av = rslots[(size_t)sid].view();
                                    std::vector<float> single_y(R);
                                    uint32_t sx = k % x_slots;
                                    MCHECK(ftq_gemm_f32_with_epilogue(
                                               &av, nullptr, 1u, rx.data() + ((size_t)t * x_slots + sx) * K,
                                               (ptrdiff_t)K * 4, nullptr, nullptr, &noop_ep, single_y.data(),
                                               (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                                           "15f moe weighted_reduce cpu ref");
                                    float w = rprobs[(size_t)t * red_k + k];
                                    for (uint32_t r = 0u; r < R; ++r) {
                                        ref_nores[(size_t)t * R + r] += w * single_y[r];
                                        ref_res[(size_t)t * R + r] += w * single_y[r];
                                    }
                                }
                            }
                            id<MTLBuffer> bids = newbuf(rids.size() * 4u), bx = newbuf(rx.size() * 4u),
                                          bp = newbuf(rprobs.size() * 4u), bres = newbuf(rres.size() * 4u),
                                          by = newbuf((size_t)T * R * 4u);
                            std::memcpy(bids.contents, rids.data(), rids.size() * 4u);
                            std::memcpy(bx.contents, rx.data(), rx.size() * 4u);
                            std::memcpy(bp.contents, rprobs.data(), rprobs.size() * 4u);
                            for (int rmode = 0; rmode < 3; ++rmode) {
                                if (rmode == 1) std::memcpy(bres.contents, rres.data(), rres.size() * 4u);
                                if (rmode == 2) std::memcpy(by.contents, rres.data(), rres.size() * 4u);
                                ftq_moe_gemm_desc rd{};
                                rd.struct_size = sizeof(rd);
                                rd.n_tokens = T;
                                rd.top_k = red_k;
                                rd.n_x_slots = x_slots;
                                void *res_buf = (rmode == 0) ? nullptr
                                              : (rmode == 1) ? (__bridge void *)bres
                                                             : (__bridge void *)by;
                                id<MTLCommandBuffer> cmd = [q commandBuffer];
                                ftq_status st = ftq_metal_encode_moe_gemm_f32_weighted_reduce(
                                    ctx, t_red, (__bridge void *)cmd, &rd, (__bridge void *)bids, 0u, nullptr, 0u,
                                    (__bridge void *)bx, 0u, (__bridge void *)bp, 0u, 0u, 0u, res_buf, 0u, 0u,
                                    (__bridge void *)by, 0u, 0u);
                                MCHECK(st == FTQ_OK, "15f moe weighted_reduce encode");
                                [cmd commit];
                                [cmd waitUntilCompleted];
                                MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15f moe weighted_reduce cmd");
                                RelErr re;
                                const float *gy = (const float *)by.contents;
                                const std::vector<float> &ref = (rmode == 0) ? ref_nores : ref_res;
                                for (size_t i = 0; i < ref.size(); ++i) re.add(gy[i], ref[i]);
                                worst_moe_f32 = std::max(worst_moe_f32, re.value());
                                if (!(re.finite && re.value() < kF32Tol)) {
                                    std::fprintf(stderr, "15f moe_reduce q3=%u k=%u T=%u xs=%u rmode=%d rel_err=%.3g\n",
                                                 q3, red_k, T, x_slots, rmode, re.value());
                                    MCHECK(false, "15f moe weighted_reduce parity");
                                }
                            }
                        }
                    }
                }
                ftq_metal_moe_table_destroy(t_red);
            }

            if (q3 == 32u || q3 == 52u) {
                /* FTQ_EPILOGUE_EXT_UP with strided bias (row stride = 2*R floats) for M=1 (GEMV), M=64 (MMA/W8A8),
                 * plus in-place up==y general apply path. */
                ftq_tensor wv = set.host[0].view();
                for (uint32_t M : {1u, 64u}) {
                    for (uint32_t flags : (M == 1u ? std::initializer_list<uint32_t>{FTQ_GEMM_DEFAULT}
                                                     : std::initializer_list<uint32_t>{FTQ_GEMM_DEFAULT,
                                                                                       FTQ_GEMM_ALLOW_FP16,
                                                                                       FTQ_GEMM_ALLOW_W8A8})) {
                        if ((flags & FTQ_GEMM_ALLOW_W8A8) && !ftq_metal_tensor_is_w8a8_eligible(set.dev[0])) continue;
                        std::vector<float> hx((size_t)M * K);
                        std::vector<float> hup((size_t)M * (2u * R), 0.0f);
                        fill(hx, M + q3 + flags, 0.35f);
                        fill(hup, 71u + M + q3, 0.25f);
                        ftq_epilogue_desc noop_ep = ep_init(FTQ_GLU_NONE, FTQ_BIAS_NONE);
                        std::vector<float> gate_ref((size_t)M * R);
                        MCHECK(ftq_gemm_f32_with_epilogue(&wv, nullptr, M, hx.data(), (ptrdiff_t)K * 4, nullptr, nullptr,
                                                          &noop_ep, gate_ref.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                               "15f ext_up cpu ref");
                        std::vector<float> yref((size_t)M * R);
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t r = 0; r < R; ++r) {
                                float g = gate_ref[(size_t)m * R + r];
                                float sig = 1.0f / (1.0f + std::exp(-g));
                                yref[(size_t)m * R + r] = (g * sig) * hup[(size_t)m * (2u * R) + r];
                            }
                        }
                        ftq_epilogue_desc ext_ep{};
                        ftq_epilogue_desc_init(&ext_ep);
                        ext_ep.glu_op = FTQ_GLU_SWIGLU;
                        ext_ep.flags = FTQ_EPILOGUE_EXT_UP;
                        ext_ep.bias_kind = FTQ_BIAS_NONE;
                        id<MTLBuffer> bx = newbuf(hx.size() * 4u), bup = newbuf(hup.size() * 4u),
                                      by = newbuf(yref.size() * 4u);
                        ext_ep.external_up = ftq_buf_mtl((__bridge void *)bup, 0u, bup.length);
                        ext_ep.external_up_row_stride_bytes = uint64_t(2u * R) * sizeof(float);
                        std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                        std::memcpy(bup.contents, hup.data(), hup.size() * 4u);
                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(
                                   ctx, set.dev[0], nullptr, (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                   nullptr, 0u, nullptr, 0u, &ext_ep, (__bridge void *)by, 0u, 0, flags) ==
                                   FTQ_OK,
                               "15f ext_up encode");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15f ext_up cmd");
                        RelErr re;
                        const float *gy = (const float *)by.contents;
                        for (size_t i = 0; i < yref.size(); ++i) re.add(gy[i], yref[i]);
                        const double tol = (flags == FTQ_GEMM_DEFAULT) ? kF32Tol
                                         : (flags & FTQ_GEMM_ALLOW_W8A8) ? 2.5e-2
                                                                         : kF16GroupedTol;
                        if (flags == FTQ_GEMM_DEFAULT) worst_dense = std::max(worst_dense, re.value());
                        if (!(re.finite && re.value() < tol)) {
                            std::fprintf(stderr, "15f ext_up q3=%u M=%u flags=%u rel_err=%.3g (tol %.1e)\n",
                                         q3, M, flags, re.value(), tol);
                            MCHECK(false, "15f ext_up parity");
                        }
                    }
                }
            }
        }
        for (ftq_metal_tensor *t : set.dev) ftq_metal_tensor_destroy(t);
    }
    std::printf("[INFO] 15f. fb=0..6 (q3=16/27/32/36/44/52/60/64) fused epilogue: dense GLU own_b=0/1 + bias "
                "M=1/6 max rel_err %.2e; MoE T=1/12/24 F32 %.2e, FP16 grouped %.2e verified\n",
                worst_dense, worst_moe_f32, worst_moe_f16);
    return 0;
}

int ep_run_section15(id<MTLDevice> dev, ftq_metal_ctx *ctx) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MCHECK(q != nil, "ep cmd queue");
    ftq::ThreadPool pool(4);
    const uint32_t EC = 136u;
    const float kSent = -555.5f;
    auto fill = [](std::vector<float> &v, uint32_t seed, float amp) {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = amp * std::sin((float)(i * 13 + seed * 7 + 3)) + 0.02f * std::cos((float)(i + seed));
    };
    auto newbuf = [&](size_t bytes) {
        return [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    };
    auto ep_init = [](uint32_t glu, uint32_t flags, uint32_t bk, uint32_t gbk) {
        ftq_epilogue_desc ep;
        ftq_epilogue_desc_init(&ep);
        ep.glu_op = glu;
        ep.flags = flags;
        ep.bias_kind = bk;
        ep.gate_bias_kind = gbk;
        return ep;
    };

    /* Base unrotated dense tensors: [0] up64, [1] gate64, [2] packed128, [3] up43, [4] gate43, [5] packed86. */
    const uint32_t kDenseRows[6] = {64u, 64u, 128u, 43u, 43u, 86u};
    EpTensors base;
    {
        const uint32_t *rr = kDenseRows;
        for (uint32_t i = 0; i < 6u; ++i) {
            if (ep_make_dense(ctx, pool, rr[i], EC, 0u, 10u + i, (uint16_t)(i == 1u ? 24u : 32u),
                              (uint8_t)(i == 1u ? FTQ_LUT_INT8_512 : FTQ_LUT_DEFAULT), base) != 0)
                return 1;
        }
    }

    /* 15a. Validation / error contracts */
    {
        id<MTLBuffer> bx = newbuf((size_t)8u * EC * sizeof(float));
        id<MTLBuffer> by = newbuf((size_t)8u * 128u * sizeof(float));
        id<MTLBuffer> bb = newbuf((size_t)8u * 128u * sizeof(float));
        id<MTLBuffer> bsmall = newbuf(16u);
        id<MTLCommandBuffer> ec = [q commandBuffer];
        ftq_metal_tensor *up = base.dev[0], *gate = base.dev[1], *packed = base.dev[2], *gate75 = base.dev[4];
        void *X = (__bridge void *)bx, *Y = (__bridge void *)by, *B = (__bridge void *)bb, *CB = (__bridge void *)ec;
        auto call = [&](const ftq_metal_tensor *w, const ftq_metal_tensor *wg, const ftq_epilogue_desc *ep,
                        void *bias, size_t offb, void *gbias, size_t offg, void *ybuf, size_t offy, uint32_t batch) {
            return ftq_metal_encode_gemm_f32_with_epilogue(ctx, w, wg, CB, batch, X, 0u, 0, bias, offb, gbias, offg, ep,
                                                           ybuf, offy, 0, FTQ_GEMM_DEFAULT);
        };
        ftq_epilogue_desc ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(up, nullptr, nullptr, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_OK,
               "ex: NULL epilogue delegates to encode_gemm_f32");
        ep.struct_size = 60u;
        MCHECK(call(up, nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_ABI_MISMATCH, "ex: struct_size < 64");
        ep.struct_size = 5000u;
        MCHECK(call(up, nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_ABI_MISMATCH, "ex: struct_size > 4096");
        struct ExtEp {
            ftq_epilogue_desc base;
            uint64_t tail;
        } ext{};
        ftq_epilogue_desc_init(&ext.base);
        ext.base.struct_size = sizeof(ext);
        ext.tail = 1u;
        MCHECK(call(up, nullptr, &ext.base, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: non-zero tail");
        ext.tail = 0u;
        ext.base.bias_kind = FTQ_BIAS_BCAST;
        MCHECK(call(up, nullptr, &ext.base, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_OK, "ex: zero tail accepted");
        ep = ep_init(7u, 0u, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(up, gate, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: unknown glu_op");
        ep = ep_init(FTQ_GLU_SITU, 0u, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        ep.glu_alpha = 2.0f;
        ep.glu_limit = 4.0f;
        MCHECK(call(up, gate, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG,
               "ex: SITU requires CUSTOM_ALPHA and CUSTOM_LIMIT flags");
        ep.flags = FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        ep.glu_alpha = 0.0f;
        ep.glu_limit = 4.0f;
        MCHECK(call(up, gate, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG,
               "ex: SITU requires glu_alpha > 0");
        ep.glu_alpha = 2.0f;
        ep.glu_limit = -1.0f;
        MCHECK(call(up, gate, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG,
               "ex: SITU rejects negative glu_limit");
        ep = ep_init(FTQ_GLU_SWIGLU, 1u << 5, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(up, gate, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: unknown flags");
        ep = ep_init(FTQ_GLU_SWIGLU, FTQ_EPILOGUE_PACKED_SWAPPED, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(packed, nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED,
               "ex: PACKED_SWAPPED requires PACKED_GATE_UP");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE);
        ep.bias_dtype = 7u;
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: bad bias_dtype");
        ep = ep_init(FTQ_GLU_NONE, 0u, 4u, FTQ_BIAS_NONE);
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: unknown bias_kind");
        ep = ep_init(FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_NONE, 9u);
        MCHECK(call(up, gate, &ep, nullptr, 0u, B, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: unknown gate_bias_kind");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_EXPERT, FTQ_BIAS_NONE);
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: dense rejects BIAS_EXPERT");
        ep = ep_init(FTQ_GLU_NONE, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(packed, nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_UNSUPPORTED, "ex: packed requires GLU");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE);
        MCHECK(call(up, gate, &ep, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: GLU_NONE rejects w_gate");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_BCAST);
        MCHECK(call(up, nullptr, &ep, B, 0u, B, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: GLU_NONE rejects gate bias");
        ep = ep_init(FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(up, nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: dual GLU needs w_gate");
        MCHECK(call(up, gate75, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_BAD_SHAPE, "ex: mismatched w_gate shape");
        ep = ep_init(FTQ_GLU_SWIGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(packed, gate, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: packed rejects w_gate");
        MCHECK(call(base.dev[3], nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_BAD_SHAPE, "ex: packed odd rows");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: BIAS_NONE with buffer");
        MCHECK(call(up, nullptr, &ep, nullptr, 4u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: NULL bias with offset");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE);
        MCHECK(call(up, nullptr, &ep, nullptr, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: BCAST needs buffer");
        ep.bias_row_stride_bytes = 400u;
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 1u) == FTQ_ERROR_INVALID_ARG, "ex: BCAST rejects row stride");
        ep = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE);
        ep.bias_row_stride_bytes = 258u;
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_BAD_ALIGNMENT, "ex: FULL unaligned row stride");
        ep.bias_row_stride_bytes = 252u;
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_INVALID_ARG, "ex: FULL short row stride");
        ep.bias_row_stride_bytes = 0u;
        ep.bias_token_stride_bytes = 4096u;
        MCHECK(call(up, nullptr, &ep, B, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_INVALID_ARG, "ex: dense FULL token stride");
        ep.bias_token_stride_bytes = 0u;
        MCHECK(call(up, nullptr, &ep, B, 2u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_BAD_ALIGNMENT, "ex: unaligned bias offset");
        MCHECK(call(up, nullptr, &ep, (__bridge void *)bsmall, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_BUFFER_TOO_SMALL,
               "ex: bias buffer too small");
        MCHECK(call(up, nullptr, &ep, Y, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_OK, "ex: exact in-place residual accepted");
        MCHECK(call(up, nullptr, &ep, Y, 4u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_INVALID_ARG, "ex: shifted bias/y alias rejected");
        ep.bias_row_stride_bytes = 64u * 4u + 16u;
        MCHECK(call(up, nullptr, &ep, Y, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_INVALID_ARG, "ex: in-place stride mismatch rejected");
        ep = ep_init(FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE);
        MCHECK(call(up, gate, &ep, Y, 0u, nullptr, 0u, Y, 0u, 2u) == FTQ_ERROR_INVALID_ARG, "ex: GLU bias aliasing y rejected");
        ep = ep_init(FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_NONE, FTQ_BIAS_BCAST);
        MCHECK(call(up, gate, &ep, nullptr, 0u, Y, 0u, Y, 0u, 2u) == FTQ_ERROR_INVALID_ARG, "ex: gate bias aliasing y rejected");
        MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(ctx, up, gate, CB, 1u, X, 0u, 0, nullptr, 0u, B, 0u, &ep, Y, 0u, 0,
                                                       (1u << 15)) == FTQ_ERROR_UNSUPPORTED,
               "ex: dense rejects unknown prec flag");
        MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(ctx, up, gate, CB, 1u, X, 0u, 2, nullptr, 0u, B, 0u, &ep, Y, 0u, 0,
                                                       FTQ_GEMM_DEFAULT) == FTQ_ERROR_BAD_ALIGNMENT,
               "ex: unaligned x stride");
        MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(ctx, up, gate, CB, 0u, X, 0u, 0, nullptr, 0u, B, 0u, &ep, Y, 0u, 0,
                                                       FTQ_GEMM_DEFAULT) == FTQ_OK,
               "ex: batch 0 no-op");
        [ec commit];
        [ec waitUntilCompleted];
    }

    /* 15b. Dense parity vs ftq_gemm_f32_with_epilogue: rotations x M={1,6,64} x {F32, ALLOW_FP16} x single/dual/packed */
    struct DenseCase {
        const char *name;
        uint32_t glu, ep_flags, bk, gbk;
        int w_idx, g_idx; /* tensor indices within a set (-1 = none) */
        float alpha, limit;
        int alias;        /* 0 none, 1 bias == y in-place residual, 2 x/y overlap */
    };
    const DenseCase cases[] = {
        {"single+bcast", FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 0, -1, 0.f, 0.f, 0},
        {"single+full", FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE, 3, -1, 0.f, 0.f, 0},
        {"single+residual", FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE, 0, -1, 0.f, 0.f, 1},
        {"dual swiglu", FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_FULL, 3, 4, 0.f, 0.f, 0},
        {"dual geglu", FTQ_GLU_GEGLU, 0u, FTQ_BIAS_FULL, FTQ_BIAS_BCAST, 0, 1, 0.f, 0.f, 0},
        {"dual geglu_erf", FTQ_GLU_GEGLU_ERF, 0u, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 3, 4, 0.f, 0.f, 0},
        {"dual swiglu_oai", FTQ_GLU_SWIGLU_OAI, FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_BCAST, FTQ_BIAS_BCAST, 0, 1, 1.5f, 0.75f, 0},
        {"dual swiglu_clamp", FTQ_GLU_SWIGLU_CLAMP, FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_NONE, FTQ_BIAS_BCAST, 0, 1, 0.f, 0.5f, 0},
        {"packed situ lb>0", FTQ_GLU_SITU, FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 2, -1, 2.0f, 4.0f, 0},
        {"dual situ lb=0", FTQ_GLU_SITU, FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 0, 1, 2.0f, 0.0f, 0},
        {"packed swiglu", FTQ_GLU_SWIGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_BCAST, FTQ_BIAS_FULL, 2, -1, 0.f, 0.f, 0},
        {"packed swapped geglu_erf", FTQ_GLU_GEGLU_ERF, FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED,
         FTQ_BIAS_FULL, FTQ_BIAS_NONE, 2, -1, 0.f, 0.f, 0},
        {"packed75 swiglu_oai", FTQ_GLU_SWIGLU_OAI, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE, FTQ_BIAS_BCAST, 5, -1, 0.f, 0.f, 0},
        {"dual swiglu x/y overlap", FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 0, 1, 0.f, 0.f, 2},
        {"single+bcast x/y overlap", FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 3, -1, 0.f, 0.f, 2},
    };

    auto run_dense = [&](EpTensors &set, const DenseCase &cs, uint32_t M, uint32_t gflags, uint32_t ec,
                         size_t boff) -> int {
        ftq_tensor wv = set.host[cs.w_idx].view();
        ftq_tensor gv{};
        if (cs.g_idx >= 0) gv = set.host[cs.g_idx].view();
        const bool packed = (cs.ep_flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
        const uint32_t R = packed ? wv.fmt.rows / 2u : wv.fmt.rows;
        const uint32_t ld_x = ec + 8u;
        const uint32_t ld_y = (cs.alias == 2) ? ld_x : R + 5u;
        const uint32_t ld_b = (cs.alias == 1) ? ld_y : R + 3u;
        const uint32_t ld_g = R + 2u;
        std::vector<float> hx((size_t)M * ld_x, 0.0f), hb, hg;
        fill(hx, M * 3u + gflags, 0.35f);
        if (cs.bk != FTQ_BIAS_NONE) {
            hb.assign(cs.bk == FTQ_BIAS_BCAST ? R : (size_t)M * ld_b, 0.0f);
            fill(hb, 77u, 0.2f);
        }
        if (cs.gbk != FTQ_BIAS_NONE) {
            hg.assign(cs.gbk == FTQ_BIAS_BCAST ? R : (size_t)M * ld_g, 0.0f);
            fill(hg, 91u, 0.2f);
        }
        ftq_epilogue_desc ep = ep_init(cs.glu, cs.ep_flags, cs.bk, cs.gbk);
        ep.glu_alpha = cs.alpha;
        ep.glu_limit = cs.limit;
        if (cs.bk == FTQ_BIAS_FULL) ep.bias_row_stride_bytes = (uint64_t)ld_b * sizeof(float);
        if (cs.gbk == FTQ_BIAS_FULL) ep.gate_bias_row_stride_bytes = (uint64_t)ld_g * sizeof(float);

        /* CPU reference (and per-element tolerance scale from the raw up/gate GEMM outputs). */
        std::vector<float> yref((size_t)M * ld_y, kSent);
        if (cs.alias == 1) {
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t r = 0; r < R; ++r) yref[(size_t)m * ld_y + r] = hb[(size_t)m * ld_b + r];
        }
        const void *ref_bias = cs.bk == FTQ_BIAS_NONE ? nullptr : (cs.alias == 1 ? (const void *)yref.data() : hb.data());
        MCHECK(ftq_gemm_f32_with_epilogue(&wv, cs.g_idx >= 0 ? &gv : nullptr, M, hx.data(), (ptrdiff_t)ld_x * 4, ref_bias,
                                          cs.gbk == FTQ_BIAS_NONE ? nullptr : hg.data(), &ep, yref.data(), (ptrdiff_t)ld_y * 4,
                                          nullptr) == FTQ_OK,
               "ep cpu ftq_gemm_f32_with_epilogue reference");
        std::vector<float> uu((size_t)M * wv.fmt.rows), gg;
        MCHECK(ftq_gemm_f32(&wv, M, hx.data(), (ptrdiff_t)ld_x * 4, uu.data(), (ptrdiff_t)wv.fmt.rows * 4, nullptr) == FTQ_OK,
               "ep cpu up gemm");
        if (cs.g_idx >= 0) {
            gg.resize((size_t)M * R);
            MCHECK(ftq_gemm_f32(&gv, M, hx.data(), (ptrdiff_t)ld_x * 4, gg.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                   "ep cpu gate gemm");
        }

        /* GPU */
        id<MTLBuffer> bx = newbuf(hx.size() * sizeof(float) + boff);
        id<MTLBuffer> by = newbuf((size_t)M * ld_y * sizeof(float) + boff);
        id<MTLBuffer> bb = hb.empty() ? nil : newbuf(hb.size() * sizeof(float) + boff);
        id<MTLBuffer> bg = hg.empty() ? nil : newbuf(hg.size() * sizeof(float) + boff);
        std::memcpy((uint8_t *)bx.contents + boff, hx.data(), hx.size() * sizeof(float));
        if (bb) std::memcpy((uint8_t *)bb.contents + boff, hb.data(), hb.size() * sizeof(float));
        if (bg) std::memcpy((uint8_t *)bg.contents + boff, hg.data(), hg.size() * sizeof(float));
        std::vector<float> yinit((size_t)M * ld_y, kSent);
        if (cs.alias == 1) {
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t r = 0; r < R; ++r) yinit[(size_t)m * ld_y + r] = hb[(size_t)m * ld_b + r];
        }
        id<MTLBuffer> ybuf = (cs.alias == 2) ? bx : by;
        if (cs.alias != 2) std::memcpy((uint8_t *)by.contents + boff, yinit.data(), yinit.size() * sizeof(float));
        void *bias_arg = cs.alias == 1 ? (__bridge void *)by : (bb ? (__bridge void *)bb : nullptr);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        ftq_status st = ftq_metal_encode_gemm_f32_with_epilogue(
            ctx, set.dev[cs.w_idx], cs.g_idx >= 0 ? set.dev[cs.g_idx] : nullptr, (__bridge void *)cmd, M,
            (__bridge void *)bx, boff, (ptrdiff_t)ld_x * 4, bias_arg, bias_arg ? boff : 0u,
            bg ? (__bridge void *)bg : nullptr, bg ? boff : 0u, &ep, (__bridge void *)ybuf, boff, (ptrdiff_t)ld_y * 4,
            gflags);
        if (st != FTQ_OK) std::fprintf(stderr, "case %s M=%u flags=%u -> %d\n", cs.name, M, gflags, (int)st);
        MCHECK(st == FTQ_OK, "ep encode_gemm_f32_with_epilogue ok");
        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "ep dense cmd completed");
        const float *gy = (const float *)((const uint8_t *)ybuf.contents + boff);
        const bool fp16 = (M > 8u) && (gflags & FTQ_GEMM_ALLOW_FP16);
        const float rel = fp16 ? 3e-2f : 3e-4f;
        const uint32_t u_off = packed ? ((cs.ep_flags & FTQ_EPILOGUE_PACKED_SWAPPED) ? 0u : R) : 0u;
        const uint32_t g_off = packed ? ((cs.ep_flags & FTQ_EPILOGUE_PACKED_SWAPPED) ? R : 0u) : 0u;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < R; ++r) {
                float u = std::fabs(uu[(size_t)m * wv.fmt.rows + u_off + r]);
                float g = 0.0f;
                if (cs.glu != FTQ_GLU_NONE)
                    g = std::fabs(packed ? uu[(size_t)m * wv.fmt.rows + g_off + r] : gg[(size_t)m * R + r]);
                float scale = 1.0f + u + g + u * g;
                float v = gy[(size_t)m * ld_y + r], ref = yref[(size_t)m * ld_y + r];
                if (!(std::isfinite(v) && std::fabs(v - ref) <= rel * scale)) {
                    std::fprintf(stderr, "case %s M=%u flags=%u m=%u r=%u gpu=%.7g ref=%.7g\n", cs.name, M, gflags, m,
                                 r, v, ref);
                    MCHECK(false, "ep dense parity vs ftq_gemm_f32_with_epilogue");
                }
            }
            if (cs.alias != 2) {
                for (uint32_t r = R; r < ld_y; ++r)
                    MCHECK(gy[(size_t)m * ld_y + r] == kSent, "ep dense leaves y row padding untouched");
            }
        }
        return 0;
    };

    const uint32_t rot_cfgs[3] = {0u, (uint32_t)FTQ_FLAG_ROT_IN_128, (uint32_t)FTQ_FLAG_ROT_BOTH_128};
    for (uint32_t rc = 0; rc < 3u; ++rc) {
        EpTensors rset;
        EpTensors *set = &base;
        if (rot_cfgs[rc] != 0u) {
            /* Rotated sets encode only the R=64 up/gate/packed tensors (CPU encode dominates test time). */
            for (uint32_t i = 0; i < 3u; ++i) {
                if (ep_make_dense(ctx, pool, kDenseRows[i], EC, rot_cfgs[rc], 10u + i, (uint16_t)(i == 1u ? 24u : 32u),
                                  (uint8_t)(i == 1u ? FTQ_LUT_INT8_512 : FTQ_LUT_DEFAULT), rset) != 0)
                    return 1;
            }
            set = &rset;
        }
        for (const DenseCase &cs : cases) {
            if (rot_cfgs[rc] != 0u && (cs.w_idx >= 3 || cs.g_idx >= 3)) continue;
            for (uint32_t M : {1u, 6u, 64u}) {
                for (uint32_t gf : {(uint32_t)FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
                    if (run_dense(*set, cs, M, gf, EC, 0u) != 0) return 1;
                    if (M > 8u && gf == FTQ_GEMM_ALLOW_FP16) {
                        /* Second pass forcing the simdgroup-MMA kernels (tensor path masks them on M5). */
                        setenv("FTQ_METAL_EPILOGUE_FORCE_MMA", "1", 1);
                        int fr = run_dense(*set, cs, M, gf, EC, 0u);
                        unsetenv("FTQ_METAL_EPILOGUE_FORCE_MMA");
                        if (fr != 0) return 1;
                    }
                }
            }
        }
        if (rot_cfgs[rc] == FTQ_FLAG_ROT_IN_128) {
            /* Zero-copy blob-backed ROT_IN tensors (non-zero payload/sign offsets) with 20-byte buffer offsets. */
            EpTensors bset;
            std::vector<id<MTLBuffer>> bkeep;
            for (uint32_t i = 0; i < 3u; ++i) {
                bset.host.push_back(rset.host[i]);
                ftq_metal_tensor *bt = nullptr;
                if (ep_make_blob_tensor(dev, ctx, rset.host[i], 256u + 64u * i, bkeep, &bt) != 0) return 1;
                bset.dev.push_back(bt);
            }
            for (const DenseCase &cs : cases) {
                if (cs.w_idx >= 3 || cs.g_idx >= 3) continue;
                for (uint32_t M : {1u, 6u, 64u})
                    for (uint32_t gf : {(uint32_t)FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16})
                        if (run_dense(bset, cs, M, gf, EC, 20u) != 0) return 1;
            }
            for (ftq_metal_tensor *t : bset.dev) ftq_metal_tensor_destroy(t);
        }
        for (ftq_metal_tensor *t : rset.dev) ftq_metal_tensor_destroy(t);
    }

    /* Mixed rotation dual GLU (up ROT_IN, gate unrotated; equal pc = 128 -> separate fused x streams). */
    {
        EpTensors mix;
        if (ep_make_dense(ctx, pool, 64u, 128u, FTQ_FLAG_ROT_IN_128, 41u, 32u, FTQ_LUT_DEFAULT, mix) != 0) return 1;
        if (ep_make_dense(ctx, pool, 64u, 128u, 0u, 42u, 32u, FTQ_LUT_DEFAULT, mix) != 0) return 1;
        const DenseCase mc = {"mixed-rot dual swiglu", FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_BCAST, 0, 1, 0.f, 0.f, 0};
        for (uint32_t M : {1u, 6u, 64u})
            for (uint32_t gf : {(uint32_t)FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16})
                if (run_dense(mix, mc, M, gf, 128u, 0u) != 0) return 1;
        for (ftq_metal_tensor *t : mix.dev) ftq_metal_tensor_destroy(t);
    }
    std::printf("[INFO] 15b. Dense fused epilogue parity (single/dual/packed, 5 GLU ops, rotations, M=1/6/64) verified\n");

    /* 15e. Split-K M=1 GEMV variants: K = 38 tiles (8-SG variant, tile pairs not a multiple of 8) and K = 65 tiles
     * (16-SG variant, odd tile count) for dense single/dual/packed and MoE decode single/dual/packed. */
    for (uint32_t kc : {600u, 1030u}) {
        /* [0] up16, [1] gate16 (distinct rate/LUT), [2] packed32, [3] up19, [4] gate19, [5] packed38 */
        const uint32_t sk_rows[6] = {16u, 16u, 32u, 19u, 19u, 38u};
        EpTensors sk;
        for (uint32_t i = 0; i < 6u; ++i) {
            if (ep_make_dense(ctx, pool, sk_rows[i], kc, 0u, 60u + i, (uint16_t)(i == 1u ? 24u : 32u),
                              (uint8_t)(i == 1u ? FTQ_LUT_INT8_512 : FTQ_LUT_DEFAULT), sk) != 0)
                return 1;
        }
        for (const DenseCase &cs : cases) {
            if (cs.alias == 2) continue; /* x/y overlap takes the general path */
            if (run_dense(sk, cs, 1u, FTQ_GEMM_DEFAULT, kc, 0u) != 0) return 1;
        }

        /* MoE decode (T=1, top_k=2): 3-slot tables replicating one encoding; pairs route to slots 2 and 0. */
        const uint32_t SK_TOPK = 2u, SK_NS = 3u;
        std::vector<id<MTLBuffer>> skeep;
        std::vector<ftq::OwnedTensor> s_up(SK_NS, sk.host[0]), s_gate(SK_NS, sk.host[1]), s_pk(SK_NS, sk.host[2]);
        ftq_metal_moe_table *m_up = nullptr, *m_gate = nullptr, *m_pk = nullptr;
        if (ep_make_moe_table(dev, ctx, s_up, 0u, skeep, &m_up) || ep_make_moe_table(dev, ctx, s_gate, 0u, skeep, &m_gate) ||
            ep_make_moe_table(dev, ctx, s_pk, 0u, skeep, &m_pk))
            return 1;
        struct SkMoeCase {
            const char *name;
            uint32_t glu, ep_flags, bk;
            ftq_metal_moe_table *a, *g;
            int ha, hg;
        };
        const SkMoeCase skm[] = {
            {"sk moe single+bcast", FTQ_GLU_NONE, 0u, FTQ_BIAS_BCAST, m_up, nullptr, 0, -1},
            {"sk moe dual swiglu", FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, m_up, m_gate, 0, 1},
            {"sk moe packed geglu", FTQ_GLU_GEGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE, m_pk, nullptr, 2, -1},
        };
        const int32_t sk_ids[2] = {2, 0};
        const uint32_t R = sk_rows[0];
        std::vector<float> hx(kc), hb(R);
        fill(hx, kc, 0.3f);
        fill(hb, 3u, 0.2f);
        id<MTLBuffer> bids = newbuf(sizeof(sk_ids)), bx = newbuf(hx.size() * 4u), bb = newbuf(hb.size() * 4u);
        std::memcpy(bids.contents, sk_ids, sizeof(sk_ids));
        std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
        std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
        for (const SkMoeCase &cs : skm) {
            id<MTLBuffer> by = newbuf((size_t)SK_TOPK * R * 4u);
            ftq_moe_gemm_desc d{};
            d.struct_size = sizeof(d);
            d.n_tokens = 1u;
            d.top_k = SK_TOPK;
            d.n_x_slots = 1u;
            ftq_epilogue_desc ep = ep_init(cs.glu, cs.ep_flags, cs.bk, FTQ_BIAS_NONE);
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(ctx, cs.a, cs.g, (__bridge void *)cmd, &d, (__bridge void *)bids, 0u,
                                                               nullptr, 0u, (__bridge void *)bx, 0u,
                                                               cs.bk ? (__bridge void *)bb : nullptr, 0u, nullptr, 0u, &ep,
                                                               (__bridge void *)by, 0u) == FTQ_OK,
                   "sk moe encode");
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "sk moe cmd completed");
            auto av = sk.host[cs.ha].view();
            ftq_tensor gv{};
            if (cs.hg >= 0) gv = sk.host[cs.hg].view();
            std::vector<float> ref(R), uu(av.fmt.rows), gg(R, 0.0f);
            MCHECK(ftq_gemm_f32_with_epilogue(&av, cs.hg >= 0 ? &gv : nullptr, 1u, hx.data(), (ptrdiff_t)kc * 4,
                                              cs.bk ? hb.data() : nullptr, nullptr, &ep, ref.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                   "sk moe cpu reference");
            MCHECK(ftq_gemv_f32(&av, hx.data(), uu.data(), nullptr) == FTQ_OK, "sk moe cpu up");
            if (cs.hg >= 0) MCHECK(ftq_gemv_f32(&gv, hx.data(), gg.data(), nullptr) == FTQ_OK, "sk moe cpu gate");
            const bool packed = (cs.ep_flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
            const float *gy = (const float *)by.contents;
            for (uint32_t k = 0; k < SK_TOPK; ++k) {
                for (uint32_t r = 0; r < R; ++r) {
                    float u = std::fabs(uu[(packed ? R : 0u) + r]);
                    float g = packed ? std::fabs(uu[r]) : std::fabs(gg[r]);
                    float v = gy[(size_t)k * R + r];
                    if (!(std::isfinite(v) && std::fabs(v - ref[r]) <= 3e-4f * (1.0f + u + g + u * g))) {
                        std::fprintf(stderr, "case %s K=%u k=%u r=%u gpu=%.7g ref=%.7g\n", cs.name, kc, k, r, v, ref[r]);
                        MCHECK(false, "sk moe parity vs ftq_gemm_f32_with_epilogue");
                    }
                }
            }
        }
        ftq_metal_moe_table_destroy(m_up);
        ftq_metal_moe_table_destroy(m_gate);
        ftq_metal_moe_table_destroy(m_pk);
        for (ftq_metal_tensor *t : sk.dev) ftq_metal_tensor_destroy(t);
    }
    std::printf("[INFO] 15e. Split-K GEMV variants (K = 38 / 65 tiles, dense + MoE decode) verified\n");

    if (ep_run_section15f(dev, ctx) != 0) return 1;

    /* 15c. MoE parity: T={1,40} x {F32, ALLOW_FP16} x {zero, SKIP_MISSING} x single/dual/packed + bias kinds */
    {
        const uint32_t MR = 48u, MC = 72u, NS = 6u, NL = 8u, TOPK = 4u, GROT = 2u;
        std::vector<ftq::OwnedTensor> up_s, pk_s, upr_s, uni_s, unipk_s;
        auto make_slots = [&](std::vector<ftq::OwnedTensor> &dst, uint32_t rows, uint32_t flags, uint32_t seed,
                              bool uniform = false) {
            for (uint32_t s = 0; s < NS; ++s) {
                std::vector<float> w((size_t)rows * MC);
                for (size_t i = 0; i < w.size(); ++i)
                    w[i] = 0.3f * std::sin((float)(i * 5 + s * 23 + seed * 101 + 1));
                ftq_encode_opts eo{};
                ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
                eo.quality = FTQ_QUALITY_FAST;
                uint16_t q3 = (uniform || s % 3u != 0u) ? 32u : 24u;
                uint8_t lut = (uniform || s % 2u == 0u) ? FTQ_LUT_DEFAULT : FTQ_LUT_FP16_1024;
                dst.push_back(ftq::encode_f32(w.data(), rows, MC, q3, flags, FTQ_QUALITY_FAST, &pool, &eo, lut));
            }
        };
        make_slots(up_s, MR, 0u, 1u);
        make_slots(pk_s, 2u * MR, 0u, 3u);
        make_slots(upr_s, MR, FTQ_FLAG_ROT_BOTH_128, 4u);
        make_slots(uni_s, MR, 0u, 6u, true);   /* uniform-rate tables -> function-constant specialised pipelines */
        make_slots(unipk_s, 2u * MR, 0u, 7u, true);
        std::vector<id<MTLBuffer>> keep;
        ftq_metal_moe_table *t_up = nullptr, *t_gate = nullptr, *t_pk = nullptr, *t_upr = nullptr, *t_gater = nullptr;
        ftq_metal_moe_table *t_uni = nullptr, *t_unig = nullptr, *t_unipk = nullptr;
        if (ep_make_moe_table(dev, ctx, up_s, 0u, keep, &t_up) || ep_make_moe_table(dev, ctx, up_s, GROT, keep, &t_gate) ||
            ep_make_moe_table(dev, ctx, pk_s, 0u, keep, &t_pk) || ep_make_moe_table(dev, ctx, upr_s, 0u, keep, &t_upr) ||
            ep_make_moe_table(dev, ctx, upr_s, GROT, keep, &t_gater) || ep_make_moe_table(dev, ctx, uni_s, 0u, keep, &t_uni) ||
            ep_make_moe_table(dev, ctx, uni_s, GROT, keep, &t_unig) || ep_make_moe_table(dev, ctx, unipk_s, 0u, keep, &t_unipk))
            return 1;
        int32_t h_e2s[NL];
        for (uint32_t e = 0; e < NL; ++e) h_e2s[e] = (e < NS) ? (int32_t)((e * 5u) % NS) : -1;
        id<MTLBuffer> b_e2s = newbuf(sizeof(h_e2s));
        std::memcpy(b_e2s.contents, h_e2s, sizeof(h_e2s));

        /* MoE validation */
        {
            id<MTLBuffer> bids = newbuf((size_t)TOPK * 2u * MR * 4u), bx = newbuf((size_t)TOPK * MC * 4u),
                          by = newbuf((size_t)TOPK * 2u * MR * 4u);
            id<MTLBuffer> bb = newbuf((size_t)NL * MR * 4u);
            id<MTLCommandBuffer> ec = [q commandBuffer];
            ftq_moe_gemm_desc d{};
            d.struct_size = sizeof(d);
            d.n_tokens = 1u;
            d.top_k = TOPK;
            d.n_x_slots = 1u;
            d.n_logical_experts = NL;
            ftq_epilogue_desc ep = ep_init(FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_EXPERT, FTQ_BIAS_NONE);
            auto mcall = [&](const ftq_metal_moe_table *a, const ftq_metal_moe_table *g, const ftq_epilogue_desc *e,
                             void *bias, void *gbias, void *ybuf) {
                return ftq_metal_encode_moe_gemm_f32_with_epilogue(ctx, a, g, (__bridge void *)ec, &d, (__bridge void *)bids, 0u,
                                                                   (__bridge void *)b_e2s, 0u, (__bridge void *)bx, 0u, bias, 0u,
                                                                   gbias, 0u, e, ybuf, 0u);
            };
            MCHECK(mcall(t_up, t_gate, nullptr, nullptr, nullptr, (__bridge void *)by) == FTQ_ERROR_INVALID_ARG,
                   "moe ex: NULL epilogue rejects tbl_gate");
            MCHECK(mcall(t_up, t_gate, &ep, (__bridge void *)bb, nullptr, (__bridge void *)by) == FTQ_OK,
                   "moe ex: EXPERT bias accepted");
            MCHECK(mcall(t_up, t_pk, &ep, (__bridge void *)bb, nullptr, (__bridge void *)by) == FTQ_ERROR_BAD_SHAPE,
                   "moe ex: mismatched tbl_gate shape");
            MCHECK(mcall(t_up, nullptr, &ep, (__bridge void *)bb, nullptr, (__bridge void *)by) == FTQ_ERROR_INVALID_ARG,
                   "moe ex: dual GLU needs tbl_gate");
            ftq_epilogue_desc ep2 = ep_init(FTQ_GLU_SWIGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE, FTQ_BIAS_NONE);
            MCHECK(mcall(t_pk, t_gate, &ep2, nullptr, nullptr, (__bridge void *)by) == FTQ_ERROR_INVALID_ARG,
                   "moe ex: packed rejects tbl_gate");
            ep2 = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE);
            ep2.bias_row_stride_bytes = MR * 4u;
            ep2.bias_token_stride_bytes = MR * 4u * TOPK - 4u;
            MCHECK(mcall(t_up, nullptr, &ep2, (__bridge void *)bb, nullptr, (__bridge void *)by) == FTQ_ERROR_INVALID_ARG,
                   "moe ex: FULL short token stride");
            ep2.bias_token_stride_bytes = 0u;
            ep2.bias_row_stride_bytes = MR * 4u + 4u;
            MCHECK(mcall(t_up, nullptr, &ep2, (__bridge void *)by, nullptr, (__bridge void *)by) == FTQ_ERROR_INVALID_ARG,
                   "moe ex: in-place stride mismatch rejected");
            ep2.bias_row_stride_bytes = 0u;
            MCHECK(mcall(t_up, nullptr, &ep2, (__bridge void *)by, nullptr, (__bridge void *)by) == FTQ_OK,
                   "moe ex: exact in-place residual accepted");
            ep2 = ep_init(FTQ_GLU_NONE, 0u, FTQ_BIAS_EXPERT, FTQ_BIAS_NONE);
            id<MTLBuffer> bsmall = newbuf((size_t)(NL - 1u) * MR * 4u);
            MCHECK(mcall(t_up, nullptr, &ep2, (__bridge void *)bsmall, nullptr, (__bridge void *)by) == FTQ_ERROR_BUFFER_TOO_SMALL,
                   "moe ex: EXPERT bias span covers n_logical_experts rows");
            MCHECK(mcall(t_up, nullptr, &ep2, (__bridge void *)bb, nullptr, (__bridge void *)bids) == FTQ_ERROR_INVALID_ARG,
                   "moe ex: y aliasing ids rejected");
            [ec commit];
            [ec waitUntilCompleted];
        }

        struct MoeCase {
            const char *name;
            uint32_t glu, ep_flags, bk, gbk;
            int kind;   /* 0 single, 1 dual, 2 packed, 3 rotated dual, 4 rotated single, 5/6/7 uniform single/dual/packed */
            int alias;  /* 1 = bias == y in-place residual */
            float alpha = 0.0f, limit = 0.0f;
        };
        const MoeCase mcases[] = {
            {"moe single+expert", FTQ_GLU_NONE, 0u, FTQ_BIAS_EXPERT, FTQ_BIAS_NONE, 0, 0},
            {"moe single+residual", FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE, 0, 1},
            {"moe dual swiglu", FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_EXPERT, 1, 0},
            {"moe dual geglu full", FTQ_GLU_GEGLU, 0u, FTQ_BIAS_FULL, FTQ_BIAS_FULL, 1, 0},
            {"moe packed swiglu_oai", FTQ_GLU_SWIGLU_OAI, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_EXPERT, FTQ_BIAS_BCAST, 2, 0},
            {"moe packed swapped geglu_erf", FTQ_GLU_GEGLU_ERF, FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED,
             FTQ_BIAS_NONE, FTQ_BIAS_NONE, 2, 0},
            {"moe rotated dual swiglu_clamp", FTQ_GLU_SWIGLU_CLAMP, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 3, 0},
            {"moe rotated single+full", FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE, 4, 0},
            {"moe uniform single+full", FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE, 5, 0},
            {"moe uniform dual swiglu", FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_EXPERT, 6, 0},
            {"moe uniform packed geglu", FTQ_GLU_GEGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_EXPERT, FTQ_BIAS_NONE, 7, 0},
            {"moe packed situ lb>0", FTQ_GLU_SITU, FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 2, 0, 2.0f, 4.0f},
            {"moe packed situ lb=0", FTQ_GLU_SITU, FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 7, 0, 2.0f, 0.0f},
        };
        auto tbl_a = [&](int kind) -> const ftq_metal_moe_table * {
            const ftq_metal_moe_table *m[8] = {t_up, t_up, t_pk, t_upr, t_upr, t_uni, t_uni, t_unipk};
            return m[kind];
        };
        auto tbl_g = [&](int kind) -> const ftq_metal_moe_table * {
            return kind == 1 ? t_gate : (kind == 3 ? t_gater : (kind == 6 ? t_unig : nullptr));
        };
        auto host_a = [&](int kind) -> std::vector<ftq::OwnedTensor> & {
            std::vector<ftq::OwnedTensor> *m[8] = {&up_s, &up_s, &pk_s, &upr_s, &upr_s, &uni_s, &uni_s, &unipk_s};
            return *m[kind];
        };
        auto host_g = [&](int kind) -> std::vector<ftq::OwnedTensor> * {
            return kind == 1 ? &up_s : (kind == 3 ? &upr_s : (kind == 6 ? &uni_s : nullptr));
        };

        struct MoeIo {
            uint32_t T, nx, ld_xs, ld_xt, ld_ys, ld_yt, ld_bs, ld_bt;
            bool use_e2s;
            std::vector<int32_t> ids;
            std::vector<float> hx, hb, hg, yinit;
            id<MTLBuffer> bids, bx, by, bb, bg;
        };
        auto setup_io = [&](MoeIo &io, const MoeCase &cs, uint32_t T, uint32_t seed, uint32_t nx = 1u,
                            bool use_e2s = true) {
            io.T = T;
            io.nx = nx;
            io.use_e2s = use_e2s;
            io.ld_xs = MC + 3u;
            io.ld_xt = nx * io.ld_xs + 1u;
            io.ld_ys = MR + 6u;
            io.ld_yt = TOPK * io.ld_ys + 2u;
            io.ld_bs = (cs.alias == 1) ? io.ld_ys : MR + 4u;
            io.ld_bt = (cs.alias == 1) ? io.ld_yt : TOPK * io.ld_bs + 4u;
            io.ids.resize((size_t)T * TOPK);
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t k = 0; k < TOPK; ++k) {
                    const uint32_t n_ids = use_e2s ? NL : NS;
                    int32_t id = (int32_t)((t * 3u + k * 7u + seed) % (n_ids + 1u));
                    if (id == (int32_t)n_ids) id = -1;           /* negative id -> missing */
                    if ((t + k) % 11u == 5u) id = (int32_t)n_ids + 3; /* out of range -> missing */
                    io.ids[(size_t)t * TOPK + k] = id;
                }
            io.hx.assign((size_t)T * io.ld_xt, 0.0f);
            fill(io.hx, seed + T, 0.3f);
            auto bias_len = [&](uint32_t kind, uint32_t ld_s, uint32_t ld_t) -> size_t {
                if (kind == FTQ_BIAS_BCAST) return MR;
                if (kind == FTQ_BIAS_EXPERT) return (size_t)(use_e2s ? NL : NS) * ld_s;
                if (kind == FTQ_BIAS_FULL) return (size_t)(T - 1u) * ld_t + (size_t)(TOPK - 1u) * ld_s + MR;
                return 0u;
            };
            io.hb.assign(bias_len(cs.bk, io.ld_bs, io.ld_bt), 0.0f);
            io.hg.assign(bias_len(cs.gbk, io.ld_bs, io.ld_bt), 0.0f);
            fill(io.hb, 5u, 0.2f);
            fill(io.hg, 9u, 0.2f);
            io.yinit.assign((size_t)T * io.ld_yt, kSent);
            if (cs.alias == 1) {
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t k = 0; k < TOPK; ++k)
                        for (uint32_t r = 0; r < MR; ++r)
                            io.yinit[(size_t)t * io.ld_yt + (size_t)k * io.ld_ys + r] =
                                io.hb[(size_t)t * io.ld_bt + (size_t)k * io.ld_bs + r];
            }
            io.bids = newbuf(io.ids.size() * 4u);
            io.bx = newbuf(io.hx.size() * 4u);
            io.by = newbuf(io.yinit.size() * 4u);
            io.bb = io.hb.empty() ? nil : newbuf(io.hb.size() * 4u);
            io.bg = io.hg.empty() ? nil : newbuf(io.hg.size() * 4u);
            std::memcpy(io.bids.contents, io.ids.data(), io.ids.size() * 4u);
            std::memcpy(io.bx.contents, io.hx.data(), io.hx.size() * 4u);
            std::memcpy(io.by.contents, io.yinit.data(), io.yinit.size() * 4u);
            if (io.bb) std::memcpy(io.bb.contents, io.hb.data(), io.hb.size() * 4u);
            if (io.bg) std::memcpy(io.bg.contents, io.hg.data(), io.hg.size() * 4u);
        };
        auto make_desc = [&](const MoeIo &io, uint32_t prec_flags, uint32_t moe_flags) {
            ftq_moe_gemm_desc d{};
            d.struct_size = sizeof(d);
            d.prec_flags = prec_flags;
            d.moe_flags = moe_flags;
            d.n_tokens = io.T;
            d.top_k = TOPK;
            d.n_x_slots = io.nx;
            d.n_logical_experts = io.use_e2s ? NL : 0u;
            d.x_slot_stride_bytes = (uint64_t)io.ld_xs * 4u;
            d.x_token_stride_bytes = (uint64_t)io.ld_xt * 4u;
            d.y_slot_stride_bytes = (uint64_t)io.ld_ys * 4u;
            d.y_token_stride_bytes = (uint64_t)io.ld_yt * 4u;
            return d;
        };
        auto make_ep = [&](const MoeCase &cs, const MoeIo &io) {
            ftq_epilogue_desc ep = ep_init(cs.glu, cs.ep_flags, cs.bk, cs.gbk);
            ep.glu_alpha = cs.alpha;
            ep.glu_limit = cs.limit;
            if (cs.bk == FTQ_BIAS_FULL || cs.bk == FTQ_BIAS_EXPERT) ep.bias_row_stride_bytes = (uint64_t)io.ld_bs * 4u;
            if (cs.bk == FTQ_BIAS_FULL) ep.bias_token_stride_bytes = (uint64_t)io.ld_bt * 4u;
            if (cs.gbk == FTQ_BIAS_FULL || cs.gbk == FTQ_BIAS_EXPERT) ep.gate_bias_row_stride_bytes = (uint64_t)io.ld_bs * 4u;
            if (cs.gbk == FTQ_BIAS_FULL) ep.gate_bias_token_stride_bytes = (uint64_t)io.ld_bt * 4u;
            return ep;
        };
        auto encode_case = [&](id<MTLCommandBuffer> cmd, const MoeCase &cs, MoeIo &io,
                               uint32_t prec_flags, uint32_t moe_flags) -> ftq_status {
            const ftq_metal_moe_table *ta = tbl_a(cs.kind);
            const ftq_metal_moe_table *tg = tbl_g(cs.kind);
            ftq_moe_gemm_desc d = make_desc(io, prec_flags, moe_flags);
            ftq_epilogue_desc ep = make_ep(cs, io);
            void *bias = cs.alias == 1 ? (__bridge void *)io.by : (io.bb ? (__bridge void *)io.bb : nullptr);
            return ftq_metal_encode_moe_gemm_f32_with_epilogue(ctx, ta, tg, (__bridge void *)cmd, &d, (__bridge void *)io.bids, 0u,
                                                               io.use_e2s ? (__bridge void *)b_e2s : nullptr, 0u,
                                                               (__bridge void *)io.bx, 0u, bias, 0u,
                                                               io.bg ? (__bridge void *)io.bg : nullptr, 0u, &ep,
                                                               (__bridge void *)io.by, 0u);
        };
        auto verify_case = [&](const MoeCase &cs, const MoeIo &io, uint32_t prec_flags, uint32_t moe_flags) -> int {
            const bool skip = (moe_flags & FTQ_MOE_SKIP_MISSING) != 0u;
            const uint32_t n_pairs = io.T * TOPK;
            const bool fp16 = (prec_flags & FTQ_GEMM_ALLOW_FP16) && (n_pairs > NS || io.T >= 16u);
            const float rel = fp16 ? 3e-2f : 3e-4f;
            const float *gy = (const float *)io.by.contents;
            std::vector<ftq::OwnedTensor> &A = host_a(cs.kind);
            std::vector<ftq::OwnedTensor> *G = host_g(cs.kind);
            const bool packed = (cs.ep_flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
            const bool swapped = (cs.ep_flags & FTQ_EPILOGUE_PACKED_SWAPPED) != 0u;
            for (uint32_t t = 0; t < io.T; ++t) {
                for (uint32_t k = 0; k < TOPK; ++k) {
                    int32_t raw = io.ids[(size_t)t * TOPK + k];
                    int32_t slot = io.use_e2s ? ((raw >= 0 && (uint32_t)raw < NL) ? h_e2s[raw] : -1)
                                              : ((raw >= 0 && (uint32_t)raw < NS) ? raw : -1);
                    const float *yp = gy + (size_t)t * io.ld_yt + (size_t)k * io.ld_ys;
                    const float *y0 = io.yinit.data() + (size_t)t * io.ld_yt + (size_t)k * io.ld_ys;
                    for (uint32_t r = MR; r < io.ld_ys; ++r)
                        MCHECK(yp[r] == y0[r], "moe ex leaves y slot padding untouched");
                    if (slot < 0) {
                        for (uint32_t r = 0; r < MR; ++r) {
                            if (skip) MCHECK(yp[r] == y0[r], "moe ex SKIP_MISSING preserves y");
                            else MCHECK(yp[r] == 0.0f, "moe ex missing pair zeroed");
                        }
                        continue;
                    }
                    const float *xp = io.hx.data() + (size_t)t * io.ld_xt + (size_t)(k % io.nx) * io.ld_xs;
                    auto bias_row = [&](uint32_t kind, const std::vector<float> &h) -> const float * {
                        if (kind == FTQ_BIAS_BCAST) return h.data();
                        if (kind == FTQ_BIAS_EXPERT) return h.data() + (size_t)raw * io.ld_bs;
                        if (kind == FTQ_BIAS_FULL) return h.data() + (size_t)t * io.ld_bt + (size_t)k * io.ld_bs;
                        return nullptr;
                    };
                    ftq_epilogue_desc ep = ep_init(cs.glu, cs.ep_flags, cs.bk == FTQ_BIAS_NONE ? 0u : FTQ_BIAS_BCAST,
                                                   cs.gbk == FTQ_BIAS_NONE ? 0u : FTQ_BIAS_BCAST);
                    ep.glu_alpha = cs.alpha;
                    ep.glu_limit = cs.limit;
                    auto av = A[slot].view();
                    ftq_tensor gv{};
                    if (G) gv = (*G)[((uint32_t)slot + GROT) % NS].view();
                    std::vector<float> ref(MR), uu(av.fmt.rows), gg(MR, 0.0f);
                    MCHECK(ftq_gemm_f32_with_epilogue(&av, G ? &gv : nullptr, 1u, xp, (ptrdiff_t)MC * 4, bias_row(cs.bk, io.hb),
                                                      bias_row(cs.gbk, io.hg), &ep, ref.data(), (ptrdiff_t)MR * 4, nullptr) == FTQ_OK,
                           "moe ex cpu reference");
                    MCHECK(ftq_gemv_f32(&av, xp, uu.data(), nullptr) == FTQ_OK, "moe ex cpu up");
                    if (G) MCHECK(ftq_gemv_f32(&gv, xp, gg.data(), nullptr) == FTQ_OK, "moe ex cpu gate");
                    for (uint32_t r = 0; r < MR; ++r) {
                        float u = std::fabs(uu[(packed && !swapped ? MR : 0u) + r]);
                        float g = 0.0f;
                        if (cs.glu != FTQ_GLU_NONE) g = std::fabs(packed ? uu[(swapped ? MR : 0u) + r] : gg[r]);
                        float scale = 1.0f + u + g + u * g;
                        if (!(std::isfinite(yp[r]) && std::fabs(yp[r] - ref[r]) <= rel * scale)) {
                            std::fprintf(stderr, "moe case %s T=%u prec=%u moe=%u t=%u k=%u r=%u gpu=%.7g ref=%.7g\n", cs.name,
                                         io.T, prec_flags, moe_flags, t, k, r, yp[r], ref[r]);
                            MCHECK(false, "moe ex parity");
                        }
                    }
                }
            }
            return 0;
        };

        for (const MoeCase &cs : mcases) {
            for (uint32_t T : {1u, 40u}) {
                for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                    for (uint32_t f16 : {0u, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
                        for (int force = 0; force < ((f16 && T > 1u) ? 2 : 1); ++force) {
                            MoeIo io;
                            setup_io(io, cs, T, 17u + T + skip);
                            if (force) setenv("FTQ_METAL_EPILOGUE_FORCE_MMA", "1", 1);
                            id<MTLCommandBuffer> cmd = [q commandBuffer];
                            ftq_status st = encode_case(cmd, cs, io, f16, skip);
                            if (force) unsetenv("FTQ_METAL_EPILOGUE_FORCE_MMA");
                            if (st != FTQ_OK) std::fprintf(stderr, "moe case %s T=%u f16=%u skip=%u -> %d\n", cs.name, T, f16, skip, (int)st);
                            MCHECK(st == FTQ_OK, "moe ex encode ok");
                            [cmd commit];
                            [cmd waitUntilCompleted];
                            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "moe ex cmd completed");
                            if (verify_case(cs, io, f16, skip) != 0) return 1;
                        }
                    }
                }
            }
        }
        /* n_x_slots == top_k (per-slot x rows) and EXPERT bias indexed by raw slot id (no expert_to_slot). */
        for (int ci : {0, 2, 4, 6, 9}) {
            for (uint32_t T : {1u, 40u}) {
                for (uint32_t f16 : {0u, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
                    MoeIo io;
                    setup_io(io, mcases[ci], T, 29u + T, TOPK, false);
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(encode_case(cmd, mcases[ci], io, f16, 0u) == FTQ_OK, "moe ex nx=top_k / no-e2s encode ok");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "moe ex nx=top_k cmd completed");
                    if (verify_case(mcases[ci], io, f16, 0u) != 0) return 1;
                }
            }
        }
        std::printf("[INFO] 15c. MoE fused epilogue parity (single/dual/packed, BCAST/FULL/EXPERT, missing/SKIP, T=1/40) verified\n");

        /* 15d. Concurrent encoder borrowing: dense dual + MoE decode + grouped MoE GLU in one concurrent encoder */
        {
            const MoeCase &c_dual = mcases[2];
            const MoeCase &c_pk = mcases[4];
            MoeIo io_dec, io_grp;
            setup_io(io_dec, c_dual, 2u, 3u);
            setup_io(io_grp, c_pk, 40u, 4u);
            const uint32_t M = 6u, R = 64u;
            std::vector<float> hx((size_t)M * EC);
            fill(hx, 123u, 0.3f);
            std::vector<float> hbias(R);
            fill(hbias, 7u, 0.1f);
            id<MTLBuffer> bx = newbuf(hx.size() * 4u), by = newbuf((size_t)M * R * 4u), bb = newbuf(R * 4u);
            std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
            std::memcpy(bb.contents, hbias.data(), R * 4u);
            ftq_epilogue_desc ep = ep_init(FTQ_GLU_GEGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE);

            id<MTLCommandBuffer> cmd = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            MCHECK(enc != nil, "ep concurrent encoder");
            ftq_cmd c_conc = ftq_cmd_metal((__bridge void *)cmd, (__bridge void *)enc,
                                           ftq_buf_null(), FTQ_CMD_MTL_CONCURRENT);
            {
                ftq_epilogue ep_conc = ep;
                ep_conc.w_gate = base.dev[1];
                ep_conc.bias = ftq_buf_mtl((__bridge void *)bb, 0u, bb.length);
                ftq_linear_op lop{};
                ftq_linear_op_init(&lop);
                lop.batch = M;
                lop.x_dtype = FTQ_DTYPE_F32;
                lop.y_dtype = FTQ_DTYPE_F32;
                lop.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
                lop.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
                lop.epilogue = &ep_conc;
                MCHECK(ftq_linear(ctx, &c_conc, base.dev[0], &lop) == FTQ_OK, "ep conc dense dual");
            }
            auto encode_conc = [&](const MoeCase &cs, MoeIo &io, uint32_t prec_flags) -> ftq_status {
                const ftq_metal_moe_table *ta = tbl_a(cs.kind);
                const ftq_metal_moe_table *tg = tbl_g(cs.kind);
                ftq_moe_routed_op mop{};
                ftq_moe_routed_op_init(&mop);
                mop.n_tokens = io.T;
                mop.top_k = TOPK;
                mop.n_x_slots = io.nx;
                mop.n_logical_experts = io.use_e2s ? NL : 0u;
                mop.x_dtype = FTQ_DTYPE_F32;
                mop.y_dtype = FTQ_DTYPE_F32;
                mop.prec_flags = prec_flags;
                mop.output_mode = FTQ_MOE_OUT_SLOTS;
                mop.ids = ftq_buf_mtl((__bridge void *)io.bids, 0u, io.bids.length);
                mop.expert_to_slot = io.use_e2s ? ftq_buf_mtl((__bridge void *)b_e2s, 0u, b_e2s.length) : ftq_buf_null();
                mop.x = ftq_buf_mtl((__bridge void *)io.bx, 0u, io.bx.length);
                mop.y = ftq_buf_mtl((__bridge void *)io.by, 0u, io.by.length);
                mop.x_slot_stride_bytes = (uint64_t)io.ld_xs * 4u;
                mop.x_token_stride_bytes = (uint64_t)io.ld_xt * 4u;
                mop.y_slot_stride_bytes = (uint64_t)io.ld_ys * 4u;
                mop.y_token_stride_bytes = (uint64_t)io.ld_yt * 4u;
                ftq_epilogue ep_m = make_ep(cs, io);
                if (tg) ep_m.gate_proj = ftq_proj(tg, 0u);
                if (cs.alias == 1) ep_m.bias = ftq_buf_mtl((__bridge void *)io.by, 0u, io.by.length);
                else if (io.bb)    ep_m.bias = ftq_buf_mtl((__bridge void *)io.bb, 0u, io.bb.length);
                if (io.bg)         ep_m.gate_bias = ftq_buf_mtl((__bridge void *)io.bg, 0u, io.bg.length);
                mop.epilogue = &ep_m;
                return ftq_moe_routed(ctx, &c_conc, ftq_proj(ta, 0u), &mop);
            };
            MCHECK(encode_conc(c_dual, io_dec, 0u) == FTQ_OK, "ep conc moe decode dual");
            MCHECK(encode_conc(c_pk, io_grp, FTQ_GEMM_ALLOW_FP16) == FTQ_OK, "ep conc moe grouped packed");
            MoeIo io_rot;
            setup_io(io_rot, mcases[6], 3u, 5u);
            MCHECK(encode_conc(mcases[6], io_rot, 0u) == FTQ_OK, "ep conc moe general path");
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "ep conc cmd completed");

            auto wv = base.host[0].view();
            auto gv = base.host[1].view();
            std::vector<float> yref((size_t)M * R);
            MCHECK(ftq_gemm_f32_with_epilogue(&wv, &gv, M, hx.data(), (ptrdiff_t)EC * 4, hbias.data(), nullptr, &ep, yref.data(),
                                              (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                   "ep conc dense cpu");
            const float *gy = (const float *)by.contents;
            for (size_t i = 0; i < yref.size(); ++i)
                MCHECK(std::fabs(gy[i] - yref[i]) <= 3e-4f * (1.0f + std::fabs(yref[i])) + 1e-3f, "ep conc dense parity");
            if (verify_case(c_dual, io_dec, 0u, 0u) != 0) return 1;
            if (verify_case(c_pk, io_grp, FTQ_GEMM_ALLOW_FP16, 0u) != 0) return 1;
            if (verify_case(mcases[6], io_rot, 0u, 0u) != 0) return 1;
        }

        /* 15g. Rotated dense & MoE epilogue parity (fused ep_fwht_post_apply_* + relaxed MoE rot_in grouped prefill) */
        {
            /* Dense rotated tensors (K=EC=136). */
            EpTensors rset;
            const uint32_t DR[6] = {128u, 128u, 128u, 256u, 128u, 100u};
            const uint32_t DF[6] = {FTQ_FLAG_ROT_BOTH_128, FTQ_FLAG_ROT_BOTH_128, 0u,
                                    FTQ_FLAG_ROT_BOTH_128, FTQ_FLAG_ROT_BOTH_128, FTQ_FLAG_ROT_OUT_128};
            for (uint32_t i = 0; i < 6u; ++i) {
                if (ep_make_dense(ctx, pool, DR[i], EC, DF[i], 200u + i, 32u, FTQ_LUT_DEFAULT, rset) != 0) return 1;
            }
            struct RotDenseCase {
                const char *name;
                uint32_t wi;
                int gi;
                uint32_t glu, ep_flags, bk, gbk;
                int inplace;
                float alpha, limit;
            };
            const RotDenseCase rd_cases[] = {
                {"dense rot_out single inplace", 5u, -1, FTQ_GLU_NONE, 0u, FTQ_BIAS_FULL, FTQ_BIAS_NONE, 1, 0.0f, 0.0f},
                {"dense rot_both dual swiglu", 0u, 1, FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_FULL, FTQ_BIAS_BCAST, 0, 0.0f, 0.0f},
                {"dense rot_both dual situ", 0u, 1, FTQ_GLU_SITU, FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 0, 2.0f, 4.0f},
                {"dense mixed rot_out dual", 0u, 2, FTQ_GLU_SWIGLU, 0u, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 0, 0.0f, 0.0f},
                {"dense rot_both packed128", 3u, -1, FTQ_GLU_SWIGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_BCAST,
                 FTQ_BIAS_BCAST, 0, 0.0f, 0.0f},
                {"dense rot_both packed128 swapped", 3u, -1, FTQ_GLU_SWIGLU,
                 FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 0, 0.0f, 0.0f},
                {"dense rot_both packed64 fallback", 4u, -1, FTQ_GLU_GEGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE,
                 FTQ_BIAS_NONE, 0, 0.0f, 0.0f},
            };
            for (const RotDenseCase &rc : rd_cases) {
                ftq_tensor wv = rset.host[rc.wi].view();
                ftq_tensor gv = (rc.gi >= 0) ? rset.host[rc.gi].view() : ftq_tensor{};
                const bool pk = (rc.ep_flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
                const uint32_t RR = pk ? (wv.fmt.rows / 2u) : wv.fmt.rows;
                for (uint32_t M : {1u, 4u, 32u}) {
                    for (uint32_t gf : {0u, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
                        const uint32_t ldx = EC + 4u, ldy = RR + 5u;
                        std::vector<float> hx((size_t)M * ldx, 0.0f), hb, hg;
                        fill(hx, 301u + M + gf, 0.3f);
                        if (rc.bk != FTQ_BIAS_NONE) {
                            hb.assign(rc.bk == FTQ_BIAS_BCAST ? RR : (size_t)M * ldy, 0.0f);
                            fill(hb, 19u, 0.2f);
                        }
                        if (rc.gbk != FTQ_BIAS_NONE) {
                            hg.assign(rc.gbk == FTQ_BIAS_BCAST ? RR : (size_t)M * ldy, 0.0f);
                            fill(hg, 29u, 0.2f);
                        }
                        ftq_epilogue_desc ep = ep_init(rc.glu, rc.ep_flags, rc.bk, rc.gbk);
                        ep.glu_alpha = rc.alpha;
                        ep.glu_limit = rc.limit;
                        if (rc.bk == FTQ_BIAS_FULL) ep.bias_row_stride_bytes = (uint64_t)ldy * 4u;
                        std::vector<float> yref((size_t)M * ldy, kSent);
                        if (rc.inplace) {
                            for (size_t i = 0; i < yref.size(); ++i) yref[i] = hb[i];
                        }
                        const void *rbias = (rc.bk == FTQ_BIAS_NONE) ? nullptr
                                                                     : (rc.inplace ? (const void *)yref.data() : hb.data());
                        MCHECK(ftq_gemm_f32_with_epilogue(&wv, rc.gi >= 0 ? &gv : nullptr, M, hx.data(), (ptrdiff_t)ldx * 4, rbias,
                                                          rc.gbk == FTQ_BIAS_NONE ? nullptr : hg.data(), &ep, yref.data(),
                                                          (ptrdiff_t)ldy * 4, nullptr) == FTQ_OK,
                               "15g dense cpu ref");
                        std::vector<float> uu((size_t)M * wv.fmt.rows), gg;
                        MCHECK(ftq_gemm_f32(&wv, M, hx.data(), (ptrdiff_t)ldx * 4, uu.data(),
                                            (ptrdiff_t)wv.fmt.rows * 4, nullptr) == FTQ_OK,
                               "15g dense cpu up");
                        if (rc.gi >= 0) {
                            gg.resize((size_t)M * RR);
                            MCHECK(ftq_gemm_f32(&gv, M, hx.data(), (ptrdiff_t)ldx * 4, gg.data(),
                                                (ptrdiff_t)RR * 4, nullptr) == FTQ_OK,
                                   "15g dense cpu gate");
                        }
                        id<MTLBuffer> bx = newbuf(hx.size() * 4u), by = newbuf(yref.size() * 4u);
                        id<MTLBuffer> bb = hb.empty() ? nil : newbuf(hb.size() * 4u);
                        id<MTLBuffer> bg = hg.empty() ? nil : newbuf(hg.size() * 4u);
                        std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                        std::memcpy(by.contents, rc.inplace ? hb.data() : yref.data(), yref.size() * 4u);
                        if (!rc.inplace) {
                            float *yp0 = (float *)by.contents;
                            std::fill(yp0, yp0 + yref.size(), kSent);
                        }
                        if (bb) std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
                        if (bg) std::memcpy(bg.contents, hg.data(), hg.size() * 4u);
                        void *g_bb = rc.inplace ? (__bridge void *)by : (bb ? (__bridge void *)bb : nullptr);
                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(
                                   ctx, rset.dev[rc.wi], rc.gi >= 0 ? rset.dev[rc.gi] : nullptr, (__bridge void *)cmd, M,
                                   (__bridge void *)bx, 0u, (ptrdiff_t)ldx * 4, g_bb, 0u,
                                   bg ? (__bridge void *)bg : nullptr, 0u, &ep, (__bridge void *)by, 0u,
                                   (ptrdiff_t)ldy * 4, gf) == FTQ_OK,
                               "15g dense gpu encode");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15g dense cmd completed");
                        const float tol = (gf && M > 8u) ? 3e-2f : 5e-4f;
                        const bool sw = (rc.ep_flags & FTQ_EPILOGUE_PACKED_SWAPPED) != 0u;
                        const float *gy = (const float *)by.contents;
                        for (uint32_t m = 0; m < M; ++m) {
                            for (uint32_t r = 0; r < RR; ++r) {
                                float u = std::fabs(uu[(size_t)m * wv.fmt.rows + (pk && !sw ? RR : 0u) + r]);
                                float g = (rc.glu == FTQ_GLU_NONE)
                                              ? 0.0f
                                              : std::fabs(pk ? uu[(size_t)m * wv.fmt.rows + (sw ? RR : 0u) + r]
                                                             : gg[(size_t)m * RR + r]);
                                float scale = 1.0f + u + g + u * g;
                                float diff = std::fabs(gy[(size_t)m * ldy + r] - yref[(size_t)m * ldy + r]);
                                if (!(std::isfinite(gy[(size_t)m * ldy + r]) && diff <= tol * scale)) {
                                    std::fprintf(stderr, "15g dense %s M=%u gf=%u m=%u r=%u gpu=%.7g ref=%.7g\n",
                                                 rc.name, M, gf, m, r, gy[(size_t)m * ldy + r],
                                                 yref[(size_t)m * ldy + r]);
                                    MCHECK(false, "15g dense parity");
                                }
                            }
                            for (uint32_t r = RR; r < ldy; ++r) {
                                MCHECK(gy[(size_t)m * ldy + r] == (rc.inplace ? hb[(size_t)m * ldy + r] : kSent),
                                       "15g dense padding untouched");
                            }
                        }
                    }
                }
            }
            for (ftq_metal_tensor *t : rset.dev) ftq_metal_tensor_destroy(t);

            /* MoE rotated cases: rot_in grouped prefill, packed128 rot_both fused, packed64 fallback, dual SITU, single inplace. */
            const uint32_t RNS = 4u, RNL = 6u, RTOPK = 4u, RMC = 128u;
            std::vector<ftq::OwnedTensor> m_rin_pk, m_rb_pk128, m_rb_pk64, m_rb_single, m_rb_du_u, m_rb_du_g;
            auto make_rmoe = [&](std::vector<ftq::OwnedTensor> &dst, uint32_t rows, uint32_t fl, uint32_t seed) {
                for (uint32_t s = 0; s < RNS; ++s) {
                    std::vector<float> w((size_t)rows * RMC);
                    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.25f * std::sin((float)(i * 7 + s * 19 + seed));
                    ftq_encode_opts eo{};
                    ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
                    eo.quality = FTQ_QUALITY_FAST;
                    dst.push_back(ftq::encode_f32(w.data(), rows, RMC, 32u, fl, FTQ_QUALITY_FAST, &pool, &eo));
                }
            };
            make_rmoe(m_rin_pk, 96u, FTQ_FLAG_ROT_IN_128, 1u);
            make_rmoe(m_rb_pk128, 256u, FTQ_FLAG_ROT_BOTH_128, 13u);
            make_rmoe(m_rb_pk64, 128u, FTQ_FLAG_ROT_BOTH_128, 29u);
            make_rmoe(m_rb_single, 100u, FTQ_FLAG_ROT_BOTH_128, 41u);
            make_rmoe(m_rb_du_u, 128u, FTQ_FLAG_ROT_BOTH_128, 53u);
            make_rmoe(m_rb_du_g, 128u, FTQ_FLAG_ROT_BOTH_128, 67u);
            ftq_metal_moe_table *mt_rin_pk = nullptr, *mt_rb_pk128 = nullptr, *mt_rb_pk64 = nullptr,
                                *mt_rb_single = nullptr, *mt_rb_du_u = nullptr, *mt_rb_du_g = nullptr;
            if (ep_make_moe_table(dev, ctx, m_rin_pk, 0u, keep, &mt_rin_pk) ||
                ep_make_moe_table(dev, ctx, m_rb_pk128, 0u, keep, &mt_rb_pk128) ||
                ep_make_moe_table(dev, ctx, m_rb_pk64, 0u, keep, &mt_rb_pk64) ||
                ep_make_moe_table(dev, ctx, m_rb_single, 0u, keep, &mt_rb_single) ||
                ep_make_moe_table(dev, ctx, m_rb_du_u, 0u, keep, &mt_rb_du_u) ||
                ep_make_moe_table(dev, ctx, m_rb_du_g, 0u, keep, &mt_rb_du_g)) {
                return 1;
            }
            int32_t he2s[RNL] = {1, 3, 0, 2, -1, 0};
            id<MTLBuffer> be2s = newbuf(sizeof(he2s));
            std::memcpy(be2s.contents, he2s, sizeof(he2s));

            struct RotMoeCase {
                const char *name;
                ftq_metal_moe_table *ta, *tg;
                std::vector<ftq::OwnedTensor> *ha, *hg;
                uint32_t out_rows, glu, ep_flags, bk, gbk;
                int inplace;
                float alpha, limit;
            };
            const RotMoeCase rm_cases[] = {
                {"moe rot_in packed48", mt_rin_pk, nullptr, &m_rin_pk, nullptr, 48u, FTQ_GLU_SWIGLU,
                 FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_BCAST, FTQ_BIAS_NONE, 0, 0.0f, 0.0f},
                {"moe rot_both packed128", mt_rb_pk128, nullptr, &m_rb_pk128, nullptr, 128u, FTQ_GLU_SWIGLU,
                 FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_EXPERT, FTQ_BIAS_BCAST, 0, 0.0f, 0.0f},
                {"moe rot_both packed128 swapped", mt_rb_pk128, nullptr, &m_rb_pk128, nullptr, 128u, FTQ_GLU_SWIGLU,
                 FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 0, 0.0f, 0.0f},
                {"moe rot_both packed64 fallback", mt_rb_pk64, nullptr, &m_rb_pk64, nullptr, 64u, FTQ_GLU_GEGLU,
                 FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_NONE, FTQ_BIAS_NONE, 0, 0.0f, 0.0f},
                {"moe rot_both single inplace", mt_rb_single, nullptr, &m_rb_single, nullptr, 100u, FTQ_GLU_NONE, 0u,
                 FTQ_BIAS_FULL, FTQ_BIAS_NONE, 1, 0.0f, 0.0f},
                {"moe rot_both dual situ", mt_rb_du_u, mt_rb_du_g, &m_rb_du_u, &m_rb_du_g, 128u, FTQ_GLU_SITU, FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT,
                 FTQ_BIAS_BCAST, FTQ_BIAS_FULL, 0, 2.0f, 4.0f},
            };
            for (const RotMoeCase &mc : rm_cases) {
                const bool pk = (mc.ep_flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
                const bool sw = (mc.ep_flags & FTQ_EPILOGUE_PACKED_SWAPPED) != 0u;
                for (uint32_t T : {1u, 40u}) {
                    for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                        for (uint32_t gf : {0u, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
                            const uint32_t ld_xs = RMC + 2u, ld_xt = ld_xs;
                            const uint32_t ld_ys = mc.out_rows + 5u, ld_yt = RTOPK * ld_ys + 2u;
                            std::vector<int32_t> hids((size_t)T * RTOPK);
                            for (uint32_t t = 0; t < T; ++t)
                                for (uint32_t k = 0; k < RTOPK; ++k) {
                                    int32_t id = (int32_t)((t * 3u + k * 5u + skip) % (RNL + 2u));
                                    hids[(size_t)t * RTOPK + k] = (id >= (int32_t)RNL) ? -1 : id;
                                }
                            std::vector<float> hx((size_t)T * ld_xt, 0.0f), hb, hg, yinit((size_t)T * ld_yt, kSent);
                            fill(hx, 401u + T, 0.3f);
                            auto bsz = [&](uint32_t kind) -> size_t {
                                if (kind == FTQ_BIAS_BCAST) return mc.out_rows;
                                if (kind == FTQ_BIAS_EXPERT) return (size_t)RNL * ld_ys;
                                if (kind == FTQ_BIAS_FULL) return (size_t)T * ld_yt;
                                return 0u;
                            };
                            hb.assign(bsz(mc.bk), 0.0f);
                            hg.assign(bsz(mc.gbk), 0.0f);
                            fill(hb, 51u, 0.2f);
                            fill(hg, 61u, 0.2f);
                            if (mc.inplace) yinit = hb;
                            id<MTLBuffer> bids = newbuf(hids.size() * 4u), bx = newbuf(hx.size() * 4u),
                                          by = newbuf(yinit.size() * 4u);
                            id<MTLBuffer> bb = hb.empty() ? nil : newbuf(hb.size() * 4u);
                            id<MTLBuffer> bg = hg.empty() ? nil : newbuf(hg.size() * 4u);
                            std::memcpy(bids.contents, hids.data(), hids.size() * 4u);
                            std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                            std::memcpy(by.contents, yinit.data(), yinit.size() * 4u);
                            if (bb) std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
                            if (bg) std::memcpy(bg.contents, hg.data(), hg.size() * 4u);

                            ftq_moe_gemm_desc d{};
                            d.struct_size = sizeof(d);
                            d.prec_flags = gf;
                            d.moe_flags = skip;
                            d.n_tokens = T;
                            d.top_k = RTOPK;
                            d.n_x_slots = 1u;
                            d.n_logical_experts = RNL;
                            d.x_slot_stride_bytes = (uint64_t)ld_xs * 4u;
                            d.x_token_stride_bytes = (uint64_t)ld_xt * 4u;
                            d.y_slot_stride_bytes = (uint64_t)ld_ys * 4u;
                            d.y_token_stride_bytes = (uint64_t)ld_yt * 4u;
                            ftq_epilogue_desc ep = ep_init(mc.glu, mc.ep_flags, mc.bk, mc.gbk);
                            ep.glu_alpha = mc.alpha;
                            ep.glu_limit = mc.limit;
                            if (mc.bk == FTQ_BIAS_FULL || mc.bk == FTQ_BIAS_EXPERT)
                                ep.bias_row_stride_bytes = (uint64_t)ld_ys * 4u;
                            if (mc.bk == FTQ_BIAS_FULL) ep.bias_token_stride_bytes = (uint64_t)ld_yt * 4u;
                            if (mc.gbk == FTQ_BIAS_FULL || mc.gbk == FTQ_BIAS_EXPERT)
                                ep.gate_bias_row_stride_bytes = (uint64_t)ld_ys * 4u;
                            if (mc.gbk == FTQ_BIAS_FULL) ep.gate_bias_token_stride_bytes = (uint64_t)ld_yt * 4u;

                            void *gb = mc.inplace ? (__bridge void *)by : (bb ? (__bridge void *)bb : nullptr);
                            id<MTLCommandBuffer> cmd = [q commandBuffer];
                            MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                                       ctx, mc.ta, mc.tg, (__bridge void *)cmd, &d, (__bridge void *)bids, 0u,
                                       (__bridge void *)be2s, 0u, (__bridge void *)bx, 0u, gb, 0u,
                                       bg ? (__bridge void *)bg : nullptr, 0u, &ep, (__bridge void *)by, 0u) == FTQ_OK,
                                   "15g moe gpu encode");
                            [cmd commit];
                            [cmd waitUntilCompleted];
                            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15g moe cmd completed");

                            const float *gy = (const float *)by.contents;
                            const bool f16_grp = (gf && (T * RTOPK > RNS || T >= 16u));
                            const float tol = f16_grp ? 3e-2f : 5e-4f;
                            for (uint32_t t = 0; t < T; ++t) {
                                for (uint32_t k = 0; k < RTOPK; ++k) {
                                    int32_t raw = hids[(size_t)t * RTOPK + k];
                                    int32_t slot = (raw >= 0 && (uint32_t)raw < RNL) ? he2s[raw] : -1;
                                    const float *yp = gy + (size_t)t * ld_yt + (size_t)k * ld_ys;
                                    const float *y0 = yinit.data() + (size_t)t * ld_yt + (size_t)k * ld_ys;
                                    for (uint32_t r = mc.out_rows; r < ld_ys; ++r)
                                        MCHECK(yp[r] == y0[r], "15g moe padding untouched");
                                    if (slot < 0) {
                                        for (uint32_t r = 0; r < mc.out_rows; ++r) {
                                            if (skip) MCHECK(yp[r] == y0[r], "15g moe SKIP_MISSING preserves y");
                                            else MCHECK(yp[r] == 0.0f, "15g moe missing pair zeroed");
                                        }
                                        continue;
                                    }
                                    auto brow = [&](uint32_t kind, const std::vector<float> &h) -> const float * {
                                        if (kind == FTQ_BIAS_BCAST) return h.data();
                                        if (kind == FTQ_BIAS_EXPERT) return h.data() + (size_t)raw * ld_ys;
                                        if (kind == FTQ_BIAS_FULL) return h.data() + (size_t)t * ld_yt + (size_t)k * ld_ys;
                                        return nullptr;
                                    };
                                    ftq_epilogue_desc cep = ep_init(mc.glu, mc.ep_flags,
                                                                    mc.bk == FTQ_BIAS_NONE ? 0u : FTQ_BIAS_BCAST,
                                                                    mc.gbk == FTQ_BIAS_NONE ? 0u : FTQ_BIAS_BCAST);
                                    cep.glu_alpha = mc.alpha;
                                    cep.glu_limit = mc.limit;
                                    auto av = (*mc.ha)[slot].view();
                                    ftq_tensor gv = mc.hg ? (*mc.hg)[slot].view() : ftq_tensor{};
                                    std::vector<float> ref(mc.out_rows), uu(av.fmt.rows), gg(mc.out_rows, 0.0f);
                                    const float *xp = hx.data() + (size_t)t * ld_xt;
                                    MCHECK(ftq_gemm_f32_with_epilogue(&av, mc.hg ? &gv : nullptr, 1u, xp, (ptrdiff_t)RMC * 4,
                                                                      brow(mc.bk, hb), brow(mc.gbk, hg), &cep, ref.data(),
                                                                      (ptrdiff_t)mc.out_rows * 4, nullptr) == FTQ_OK,
                                           "15g moe cpu ref");
                                    MCHECK(ftq_gemv_f32(&av, xp, uu.data(), nullptr) == FTQ_OK, "15g moe cpu up");
                                    if (mc.hg) MCHECK(ftq_gemv_f32(&gv, xp, gg.data(), nullptr) == FTQ_OK, "15g moe cpu gate");
                                    for (uint32_t r = 0; r < mc.out_rows; ++r) {
                                        float u = std::fabs(uu[(pk && !sw ? mc.out_rows : 0u) + r]);
                                        float g = (mc.glu == FTQ_GLU_NONE)
                                                      ? 0.0f
                                                      : std::fabs(pk ? uu[(sw ? mc.out_rows : 0u) + r] : gg[r]);
                                        float scale = 1.0f + u + g + u * g;
                                        if (!(std::isfinite(yp[r]) && std::fabs(yp[r] - ref[r]) <= tol * scale)) {
                                            std::fprintf(stderr, "15g moe %s T=%u skip=%u gf=%u t=%u k=%u r=%u gpu=%.7g ref=%.7g\n",
                                                         mc.name, T, skip, gf, t, k, r, yp[r], ref[r]);
                                            MCHECK(false, "15g moe parity");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ftq_metal_moe_table_destroy(mt_rin_pk);
            ftq_metal_moe_table_destroy(mt_rb_pk128);
            ftq_metal_moe_table_destroy(mt_rb_pk64);
            ftq_metal_moe_table_destroy(mt_rb_single);
            ftq_metal_moe_table_destroy(mt_rb_du_u);
            ftq_metal_moe_table_destroy(mt_rb_du_g);

            /* 15h. TM=64 single-expert MoE prefill (m_len = 50 and m_len = 64 + 36) for standalone + epilogue */
            {
                const uint32_t TM_NS = 2u, TM_MR = 128u, TM_MC = 128u;
                std::vector<ftq::OwnedTensor> tm_pk;
                for (uint32_t s = 0; s < TM_NS; ++s) {
                    std::vector<float> w((size_t)TM_MR * TM_MC);
                    for (size_t i = 0; i < w.size(); ++i) w[i] = 0.25f * std::sin((float)(i * 11 + s * 29 + 7));
                    ftq_encode_opts eo{};
                    ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
                    eo.quality = FTQ_QUALITY_FAST;
                    tm_pk.push_back(ftq::encode_f32(w.data(), TM_MR, TM_MC, 32u, 0u, FTQ_QUALITY_FAST, &pool, &eo));
                }
                ftq_metal_moe_table *mt_tm64 = nullptr;
                if (ep_make_moe_table(dev, ctx, tm_pk, 0u, keep, &mt_tm64)) return 1;
                for (uint32_t T : {50u, 100u}) {
                    std::vector<int32_t> hids(T, 0); /* all tokens route to slot 0 => n_pairs > 22*2 triggers TM=64 */
                    std::vector<float> hx((size_t)T * TM_MC), hb(TM_MR / 2u), hy_standalone((size_t)T * TM_MR),
                        hy_ep((size_t)T * (TM_MR / 2u));
                    fill(hx, 601u + T, 0.3f);
                    fill(hb, 71u, 0.2f);
                    id<MTLBuffer> bids = newbuf(hids.size() * 4u), bx = newbuf(hx.size() * 4u),
                                  bb = newbuf(hb.size() * 4u), bys = newbuf(hy_standalone.size() * 4u),
                                  bye = newbuf(hy_ep.size() * 4u);
                    std::memcpy(bids.contents, hids.data(), hids.size() * 4u);
                    std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                    std::memcpy(bb.contents, hb.data(), hb.size() * 4u);

                    ftq_moe_gemm_desc d{};
                    d.struct_size = sizeof(d);
                    d.prec_flags = FTQ_GEMM_ALLOW_FP16;
                    d.n_tokens = T;
                    d.top_k = 1u;
                    d.n_x_slots = 1u;
                    ftq_epilogue_desc ep = ep_init(FTQ_GLU_SWIGLU, FTQ_EPILOGUE_PACKED_GATE_UP, FTQ_BIAS_BCAST, FTQ_BIAS_NONE);

                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, mt_tm64, (__bridge void *)cmd, &d, (__bridge void *)bids,
                                                         0u, nullptr, 0u, (__bridge void *)bx, 0u, (__bridge void *)bys,
                                                         0u) == FTQ_OK,
                           "15h standalone tm64 encode");
                    MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                               ctx, mt_tm64, nullptr, (__bridge void *)cmd, &d, (__bridge void *)bids, 0u, nullptr, 0u,
                               (__bridge void *)bx, 0u, (__bridge void *)bb, 0u, nullptr, 0u, &ep, (__bridge void *)bye,
                               0u) == FTQ_OK,
                           "15h epilogue tm64 encode");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "15h tm64 cmd completed");

                    auto av = tm_pk[0].view();
                    std::vector<float> ref_s((size_t)T * TM_MR), ref_e((size_t)T * (TM_MR / 2u));
                    MCHECK(ftq_gemm_f32(&av, T, hx.data(), (ptrdiff_t)TM_MC * 4, ref_s.data(),
                                        (ptrdiff_t)TM_MR * 4, nullptr) == FTQ_OK,
                           "15h cpu standalone ref");
                    MCHECK(ftq_gemm_f32_with_epilogue(&av, nullptr, T, hx.data(), (ptrdiff_t)TM_MC * 4, hb.data(), nullptr, &ep,
                                                      ref_e.data(), (ptrdiff_t)(TM_MR / 2u) * 4, nullptr) == FTQ_OK,
                           "15h cpu epilogue ref");
                    const float *gs = (const float *)bys.contents;
                    const float *ge = (const float *)bye.contents;
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t r = 0; r < TM_MR; ++r) {
                            float sc = 1.0f + std::fabs(ref_s[(size_t)t * TM_MR + r]);
                            MCHECK(std::fabs(gs[(size_t)t * TM_MR + r] - ref_s[(size_t)t * TM_MR + r]) <= 3e-2f * sc,
                                   "15h standalone tm64 parity");
                        }
                        for (uint32_t r = 0; r < TM_MR / 2u; ++r) {
                            float u = std::fabs(ref_s[(size_t)t * TM_MR + (TM_MR / 2u) + r]);
                            float g = std::fabs(ref_s[(size_t)t * TM_MR + r]);
                            float sc = 1.0f + u + g + u * g;
                            MCHECK(std::fabs(ge[(size_t)t * (TM_MR / 2u) + r] - ref_e[(size_t)t * (TM_MR / 2u) + r]) <=
                                       3e-2f * sc,
                                   "15h epilogue tm64 parity");
                        }
                    }
                }
                ftq_metal_moe_table_destroy(mt_tm64);
            }
            std::printf("[INFO] 15g. Rotated dense & MoE epilogue parity (fused FWHT+epilogue, packed128/64, relaxed rot_in, TM=64) verified\n");
        }

        ftq_metal_moe_table_destroy(t_up);
        ftq_metal_moe_table_destroy(t_gate);
        ftq_metal_moe_table_destroy(t_pk);
        ftq_metal_moe_table_destroy(t_upr);
        ftq_metal_moe_table_destroy(t_gater);
        ftq_metal_moe_table_destroy(t_uni);
        ftq_metal_moe_table_destroy(t_unig);
        ftq_metal_moe_table_destroy(t_unipk);
    }

    for (ftq_metal_tensor *t : base.dev) ftq_metal_tensor_destroy(t);
    std::printf("[PASS] 15. Metal fused epilogue API (validation, dense/MoE parity, concurrent encoder) verified\n");
    return 0;
}

/* ---------- 16. M5 W8A8 matmul2d & Round-2 Regression Tests (H3, H5, M7) ---------- */
int ep_run_section16(id<MTLDevice> dev, ftq_metal_ctx *ctx) {
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MCHECK(q != nil, "16 cmd queue");
    ftq::ThreadPool pool(4);
    auto fill = [](std::vector<float> &v, uint32_t seed, float amp) {
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = amp * std::sin((float)(i * 11 + seed * 17 + 5)) + 0.03f * std::cos((float)(i * 3 + seed));
    };
    auto newbuf = [&](size_t bytes) {
        return [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModeShared];
    };

    /* 16a. W8A8 eligibility API checks */
    {
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(nullptr) == 0, "null tensor not w8a8 eligible");
        MCHECK(ftq_metal_moe_table_is_w8a8_eligible(nullptr) == 0, "null moe table not w8a8 eligible");

        const uint32_t R = 64u, K = 144u;
        std::vector<float> w((size_t)R * K);
        fill(w, 1u, 0.3f);

        auto mk_tensor = [&](uint16_t q3, uint8_t lut, float custom_delta, ftq::OwnedTensor &out_h,
                             ftq_metal_tensor **out_m) -> int {
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            eo.quality = FTQ_QUALITY_FAST;
            out_h = ftq::encode_f32(w.data(), R, K, q3, 0u, FTQ_QUALITY_FAST, &pool, &eo, lut);
            ftq_tensor tv = out_h.view();
            if (custom_delta > 0.0f) tv.fmt.fine_delta = custom_delta;
            MCHECK(ftq_metal_tensor_create(ctx, &tv, out_m) == FTQ_OK && *out_m != nullptr, "16a create tensor");
            return 0;
        };

        ftq::OwnedTensor h_i8_fb0, h_i8_fb1, h_i8_fb2, h_i8_fb3, h_f16_lut, h_offgrid;
        ftq_metal_tensor *m_i8_fb0 = nullptr, *m_i8_fb1 = nullptr, *m_i8_fb2 = nullptr, *m_i8_fb3 = nullptr,
                         *m_f16_lut = nullptr, *m_offgrid = nullptr;
        if (mk_tensor(16u, FTQ_LUT_INT8_1024, 0.0f, h_i8_fb0, &m_i8_fb0) ||
            mk_tensor(24u, FTQ_LUT_INT8_1024, 0.0f, h_i8_fb1, &m_i8_fb1) ||
            mk_tensor(32u, FTQ_LUT_INT8_512, 0.0f, h_i8_fb2, &m_i8_fb2) ||
            mk_tensor(43u, FTQ_LUT_INT8_1024, 0.0f, h_i8_fb3, &m_i8_fb3) ||
            mk_tensor(32u, FTQ_LUT_FP16_1024, 0.0f, h_f16_lut, &m_f16_lut) ||
            mk_tensor(32u, FTQ_LUT_INT8_1024, 0.13f, h_offgrid, &m_offgrid))
            return 1;

        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_i8_fb0) == 1, "INT8_1024 fb=0 is w8a8 eligible");
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_i8_fb1) == 1, "INT8_1024 fb=1 (3.0 bpw) is w8a8 eligible");
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_i8_fb2) == 1, "INT8_512 fb=2 is w8a8 eligible");
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_i8_fb3) == 1, "INT8_1024 fb=3 (5.375 bpw) is w8a8 eligible");
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_f16_lut) == 0, "FP16_1024 is not w8a8 eligible");
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_offgrid) == 0, "off-grid fine_delta is not w8a8 eligible");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        ftq::OwnedTensor h_ovf;
        ftq_metal_tensor *m_ovf = nullptr;
        if (mk_tensor(32u, FTQ_LUT_INT8_1024, 2.0f, h_ovf, &m_ovf)) return 1;
        MCHECK(ftq_metal_tensor_is_w8a8_eligible(m_ovf) == 0, "overflow-risk fine_delta is not w8a8 eligible");
        ftq_metal_tensor_destroy(m_ovf);
#endif

        std::vector<ftq::OwnedTensor> elig_slots = {h_i8_fb0, h_i8_fb1, h_i8_fb2, h_i8_fb3};
        std::vector<ftq::OwnedTensor> mix_slots = {h_i8_fb0, h_f16_lut};
        std::vector<id<MTLBuffer>> keep;
        ftq_metal_moe_table *t_elig = nullptr, *t_mix = nullptr;
        if (ep_make_moe_table(dev, ctx, elig_slots, 0u, keep, &t_elig) ||
            ep_make_moe_table(dev, ctx, mix_slots, 0u, keep, &t_mix))
            return 1;
        MCHECK(ftq_metal_moe_table_is_w8a8_eligible(t_elig) == 1, "all-INT8 grid-safe MoE table is w8a8 eligible");
        MCHECK(ftq_metal_moe_table_is_w8a8_eligible(t_mix) == 0, "mixed INT8+FP16 MoE table is not w8a8 eligible");

        ftq_metal_moe_table_destroy(t_elig);
        ftq_metal_moe_table_destroy(t_mix);
        ftq_metal_tensor_destroy(m_i8_fb0);
        ftq_metal_tensor_destroy(m_i8_fb1);
        ftq_metal_tensor_destroy(m_i8_fb2);
        ftq_metal_tensor_destroy(m_i8_fb3);
        ftq_metal_tensor_destroy(m_f16_lut);
        ftq_metal_tensor_destroy(m_offgrid);
    }

    /* 16b. M5 W8A8 dense GEMM + dense epilogue (fb=0 & fb=2, rot/non-rot, non-64-multiple K, tiny-normal) */
    {
        for (uint32_t K : {48u, 208u}) {
            for (uint16_t q3 : {(uint16_t)16u, (uint16_t)32u}) {
                for (uint32_t rot : {0u, (uint32_t)FTQ_FLAG_ROT_IN_128, (uint32_t)FTQ_FLAG_ROT_BOTH_128}) {
                    if (K == 48u && rot != 0u) continue;
                    const uint32_t R = 128u;
                    EpTensors wset;
                    if (ep_make_dense(ctx, pool, R, K, rot, 100u + q3 + K, q3, FTQ_LUT_INT8_1024, wset) != 0 ||
                        ep_make_dense(ctx, pool, R, K, rot, 200u + q3 + K, q3, FTQ_LUT_INT8_512, wset) != 0 ||
                        ep_make_dense(ctx, pool, 2u * R, K, rot, 300u + q3 + K, q3, FTQ_LUT_INT8_1024, wset) != 0)
                        return 1;
                    MCHECK(ftq_metal_tensor_is_w8a8_eligible(wset.dev[0]) == 1, "16b up tensor w8a8 eligible");

                    const uint32_t M = 24u;
                    std::vector<float> hx((size_t)M * K), hb(R), hg(R);
                    fill(hx, K + q3 + rot, 0.35f);
                    if (K == 208u && rot == FTQ_FLAG_ROT_BOTH_128) {
                        for (uint32_t c = 0; c < K; ++c) hx[(size_t)(M - 1u) * K + c] = std::ldexp(1.0f, -120);
                    }
                    fill(hb, 13u, 0.2f);
                    fill(hg, 19u, 0.2f);
                    id<MTLBuffer> bx = newbuf(hx.size() * 4u), bb = newbuf(hb.size() * 4u),
                                  bg = newbuf(hg.size() * 4u), by = newbuf((size_t)M * R * 4u);
                    std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                    std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
                    std::memcpy(bg.contents, hg.data(), hg.size() * 4u);

                    /* Dense GEMM (FTQ_GEMM_ALLOW_W8A8) */
                    {
                        auto wv = wset.host[0].view();
                        std::vector<float> ref((size_t)M * R);
                        MCHECK(ftq_gemm_f32(&wv, M, hx.data(), (ptrdiff_t)K * 4, ref.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                               "16b cpu gemm ref");
                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_gemm_f32(ctx, wset.dev[0], (__bridge void *)cmd, M,
                                                         (__bridge void *)bx, 0u, 0,
                                                         (__bridge void *)by, 0u, 0,
                                                         FTQ_GEMM_ALLOW_W8A8) == FTQ_OK,
                               "16b encode gemm w8a8");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16b gemm w8a8 completed");
                        const float *gy = (const float *)by.contents;
                        const bool has_tiny_row = (K == 208u && rot == FTQ_FLAG_ROT_BOTH_128);
                        bool tiny_row_nonzero = false;
                        for (uint32_t m = 0; m < M; ++m) {
                            const bool is_tiny = has_tiny_row && (m == M - 1u);
                            for (uint32_t r = 0; r < R; ++r) {
                                float v = gy[(size_t)m * R + r], rv = ref[(size_t)m * R + r];
                                MCHECK(std::isfinite(v), "16b gemm w8a8 finite");
                                if (is_tiny) {
                                    if (v != 0.0f) tiny_row_nonzero = true;
                                    MCHECK(std::fabs(v - rv) <= 5e-2f * std::fabs(rv) + std::ldexp(1.0f, -121),
                                           "16b gemm w8a8 tiny-normal parity");
                                } else {
                                    MCHECK(std::fabs(v - rv) <= 5e-2f * (1.0f + std::fabs(rv)) + 1e-3f,
                                           "16b gemm w8a8 parity");
                                }
                            }
                        }
                        if (has_tiny_row) MCHECK(tiny_row_nonzero, "16b gemm w8a8 tiny-normal nonzero");
                    }

                    /* Dense Epilogue: single+bcast, dual swiglu, packed geglu */
                    for (int mode = 0; mode < 3; ++mode) {
                        ftq_epilogue_desc ep;
                        ftq_epilogue_desc_init(&ep);
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        if (mode == 1) {
                            ep.glu_op = FTQ_GLU_SWIGLU;
                            ep.gate_bias_kind = FTQ_BIAS_BCAST;
                        } else if (mode == 2) {
                            ep.glu_op = FTQ_GLU_GEGLU;
                            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                        }
                        auto av = wset.host[mode == 2 ? 2 : 0].view();
                        auto gv = wset.host[1].view();
                        std::vector<float> ref((size_t)M * R);
                        MCHECK(ftq_gemm_f32_with_epilogue(&av, mode == 1 ? &gv : nullptr, M, hx.data(),
                                                          (ptrdiff_t)K * 4, hb.data(), mode == 1 ? hg.data() : nullptr,
                                                          &ep, ref.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                               "16b cpu ep ref");
                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(
                                   ctx, wset.dev[mode == 2 ? 2 : 0], mode == 1 ? wset.dev[1] : nullptr,
                                   (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                   (__bridge void *)bb, 0u, mode == 1 ? (__bridge void *)bg : nullptr, 0u,
                                   &ep, (__bridge void *)by, 0u, 0, FTQ_GEMM_ALLOW_W8A8) == FTQ_OK,
                               "16b encode dense ep w8a8");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16b dense ep w8a8 completed");
                        const float *gy = (const float *)by.contents;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            float v = gy[i], rv = ref[i];
                            MCHECK(std::isfinite(v) && std::fabs(v - rv) <= 5e-2f * (1.0f + std::fabs(rv)) + 2e-2f,
                                   "16b dense ep w8a8 parity");
                        }
                    }
                    for (ftq_metal_tensor *t : wset.dev) ftq_metal_tensor_destroy(t);
                }
            }
        }
    }

    /* 16c. M5 W8A8 MoE grouped + MoE epilogue (uniform & mixed-LUT INT8 tables, K=208, T=40 -> TM=64 & TM=32) */
    {
        const uint32_t R = 128u, K = 208u, NS = 3u, T = 40u, TOPK = 2u;
        std::vector<ftq::OwnedTensor> u_up(NS), u_gate(NS), m_up(NS), u_pk(NS);
        for (uint32_t s = 0; s < NS; ++s) {
            std::vector<float> w0((size_t)R * K), w1((size_t)R * K), wp((size_t)2u * R * K);
            fill(w0, 400u + s, 0.3f);
            fill(w1, 410u + s, 0.3f);
            fill(wp, 420u + s, 0.3f);
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            eo.quality = FTQ_QUALITY_FAST;
            u_up[s] = ftq::encode_f32(w0.data(), R, K, 16u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo,
                                      FTQ_LUT_INT8_1024);
            u_gate[s] = ftq::encode_f32(w1.data(), R, K, 16u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo,
                                        FTQ_LUT_INT8_512);
            m_up[s] = ftq::encode_f32(w0.data(), R, K, (uint16_t)(s == 0u ? 16u : 32u),
                                      (uint32_t)(s == 0u ? 0u : FTQ_FLAG_ROT_IN_128), FTQ_QUALITY_FAST, &pool, &eo,
                                      (uint8_t)(s == 1u ? FTQ_LUT_INT8_512 : FTQ_LUT_INT8_1024));
            u_pk[s] = ftq::encode_f32(wp.data(), 2u * R, K, 32u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &eo,
                                      FTQ_LUT_INT8_1024);
        }
        std::vector<id<MTLBuffer>> keep;
        ftq_metal_moe_table *tu = nullptr, *tg = nullptr, *tm = nullptr, *tpk = nullptr;
        if (ep_make_moe_table(dev, ctx, u_up, 0u, keep, &tu) ||
            ep_make_moe_table(dev, ctx, u_gate, 0u, keep, &tg) ||
            ep_make_moe_table(dev, ctx, m_up, 0u, keep, &tm) ||
            ep_make_moe_table(dev, ctx, u_pk, 0u, keep, &tpk))
            return 1;
        MCHECK(ftq_metal_moe_table_is_w8a8_eligible(tu) == 1 && ftq_metal_moe_table_is_w8a8_eligible(tm) == 1,
               "16c moe tables w8a8 eligible");

        std::vector<int32_t> hids((size_t)T * TOPK);
        for (uint32_t t = 0; t < T; ++t) {
            hids[(size_t)t * TOPK] = (t == 5u) ? -1 : 0; /* slot 0 gets 39 tokens -> TM=64! */
            hids[(size_t)t * TOPK + 1u] = (int32_t)(1u + (t & 1u));
        }
        std::vector<float> hx((size_t)T * K), hb(R);
        fill(hx, 500u, 0.35f);
        fill(hb, 501u, 0.2f);
        id<MTLBuffer> bids = newbuf(hids.size() * 4u), bx = newbuf(hx.size() * 4u),
                      bb = newbuf(hb.size() * 4u), by = newbuf((size_t)T * TOPK * R * 4u);
        std::memcpy(bids.contents, hids.data(), hids.size() * 4u);
        std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
        std::memcpy(bb.contents, hb.data(), hb.size() * 4u);

        for (int pass = 0; pass < 3; ++pass) {
            ftq_moe_gemm_desc d{};
            d.struct_size = sizeof(d);
            d.prec_flags = FTQ_GEMM_ALLOW_W8A8;
            d.n_tokens = T;
            d.top_k = TOPK;
            d.n_x_slots = 1u;
            ftq_epilogue_desc ep;
            ftq_epilogue_desc_init(&ep);
            ep.bias_kind = FTQ_BIAS_BCAST;
            if (pass == 1) ep.glu_op = FTQ_GLU_SWIGLU;
            if (pass == 2) {
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
            }
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            if (pass == 0) {
                MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tm, (__bridge void *)cmd, &d, (__bridge void *)bids, 0u,
                                                     nullptr, 0u, (__bridge void *)bx, 0u,
                                                     (__bridge void *)by, 0u) == FTQ_OK,
                       "16c moe grouped w8a8");
            } else {
                MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                           ctx, pass == 1 ? tu : tpk, pass == 1 ? tg : nullptr, (__bridge void *)cmd, &d,
                           (__bridge void *)bids, 0u, nullptr, 0u, (__bridge void *)bx, 0u,
                           (__bridge void *)bb, 0u, nullptr, 0u, &ep, (__bridge void *)by, 0u) == FTQ_OK,
                       "16c moe ep w8a8");
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16c moe w8a8 completed");
            const float *gy = (const float *)by.contents;
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < TOPK; ++k) {
                    int32_t slot = hids[(size_t)t * TOPK + k];
                    const float *yp = gy + ((size_t)t * TOPK + k) * R;
                    if (slot < 0) {
                        for (uint32_t r = 0; r < R; ++r) MCHECK(yp[r] == 0.0f, "16c missing zeroed");
                        continue;
                    }
                    auto av = (pass == 0 ? m_up[slot] : (pass == 1 ? u_up[slot] : u_pk[slot])).view();
                    auto gv = u_gate[slot].view();
                    std::vector<float> ref(R);
                    if (pass == 0) {
                        MCHECK(ftq_gemv_f32(&av, hx.data() + (size_t)t * K, ref.data(), nullptr) == FTQ_OK,
                               "16c cpu ref");
                    } else {
                        MCHECK(ftq_gemm_f32_with_epilogue(&av, pass == 1 ? &gv : nullptr, 1u,
                                                          hx.data() + (size_t)t * K, (ptrdiff_t)K * 4, hb.data(),
                                                          nullptr, &ep, ref.data(), (ptrdiff_t)R * 4,
                                                          nullptr) == FTQ_OK,
                               "16c cpu ep ref");
                    }
                    for (uint32_t r = 0; r < R; ++r) {
                        MCHECK(std::isfinite(yp[r]) &&
                                   std::fabs(yp[r] - ref[r]) <= 5e-2f * (1.0f + std::fabs(ref[r])) + 2e-2f,
                               "16c moe w8a8 parity");
                    }
                }
            }
        }
        ftq_metal_moe_table_destroy(tu);
        ftq_metal_moe_table_destroy(tg);
        ftq_metal_moe_table_destroy(tm);
        ftq_metal_moe_table_destroy(tpk);
    }

    /* 16d. Codex H3 regression: dual-MoE with DIFFERENT ROT_IN seeds + ROT_OUT (shared routing, independent prep) */
    {
        const uint32_t R = 128u, K = 144u, NS = 4u, T = 24u, TOPK = 4u;
        std::vector<ftq::OwnedTensor> h_up(NS), h_gate(NS);
        for (uint32_t s = 0; s < NS; ++s) {
            std::vector<float> w0((size_t)R * K), w1((size_t)R * K);
            fill(w0, 600u + s, 0.3f);
            fill(w1, 700u + s, 0.3f);
            ftq_encode_opts eo0{}, eo1{};
            ftq_encode_opts_init(&eo0);
            ftq_encode_opts_init(&eo1);
            eo0.refine_iters = 1u;
            eo1.refine_iters = 1u;
            eo0.quality = FTQ_QUALITY_FAST;
            eo1.quality = FTQ_QUALITY_FAST;
            eo0.sign_seed = 0x11110000ULL + s;
            eo1.sign_seed = 0x99990000ULL + s; /* DIFFERENT ROT_IN_128 & ROT_OUT_128 seeds! */
            h_up[s] = ftq::encode_f32(w0.data(), R, K, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo0,
                                      FTQ_LUT_INT8_1024);
            h_gate[s] = ftq::encode_f32(w1.data(), R, K, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo1,
                                        FTQ_LUT_INT8_1024);
        }
        std::vector<id<MTLBuffer>> keep;
        ftq_metal_moe_table *tu = nullptr, *tg = nullptr;
        if (ep_make_moe_table(dev, ctx, h_up, 0u, keep, &tu) ||
            ep_make_moe_table(dev, ctx, h_gate, 0u, keep, &tg))
            return 1;

        std::vector<int32_t> hids((size_t)T * TOPK);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < TOPK; ++k) {
                hids[(size_t)t * TOPK + k] = (t % 7u == 0u && k == 3u) ? -1 : (int32_t)((t * 3u + k) % NS);
            }
        }
        std::vector<float> hx((size_t)T * K), hb(R);
        fill(hx, 800u, 0.35f);
        fill(hb, 801u, 0.2f);
        const float kSent = -444.25f;
        id<MTLBuffer> bids = newbuf(hids.size() * 4u), bx = newbuf(hx.size() * 4u),
                      bb = newbuf(hb.size() * 4u), by = newbuf((size_t)T * TOPK * R * 4u);
        std::memcpy(bids.contents, hids.data(), hids.size() * 4u);
        std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
        std::memcpy(bb.contents, hb.data(), hb.size() * 4u);

        for (uint32_t gf : {(uint32_t)FTQ_GEMM_ALLOW_FP16, (uint32_t)FTQ_GEMM_ALLOW_W8A8}) {
            for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                std::vector<float> yinit((size_t)T * TOPK * R, kSent);
                std::memcpy(by.contents, yinit.data(), yinit.size() * 4u);
                ftq_moe_gemm_desc d{};
                d.struct_size = sizeof(d);
                d.prec_flags = gf;
                d.moe_flags = skip;
                d.n_tokens = T;
                d.top_k = TOPK;
                d.n_x_slots = 1u;
                ftq_epilogue_desc ep;
                ftq_epilogue_desc_init(&ep);
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.bias_kind = FTQ_BIAS_BCAST;
                id<MTLCommandBuffer> cmd = [q commandBuffer];
                MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                           ctx, tu, tg, (__bridge void *)cmd, &d, (__bridge void *)bids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)bb, 0u, nullptr, 0u, &ep,
                           (__bridge void *)by, 0u) == FTQ_OK,
                       "16d H3 encode");
                [cmd commit];
                [cmd waitUntilCompleted];
                MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16d H3 cmd completed");
                const float *gy = (const float *)by.contents;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t k = 0; k < TOPK; ++k) {
                        int32_t slot = hids[(size_t)t * TOPK + k];
                        const float *yp = gy + ((size_t)t * TOPK + k) * R;
                        if (slot < 0) {
                            for (uint32_t r = 0; r < R; ++r) {
                                MCHECK(yp[r] == (skip ? kSent : 0.0f), "16d H3 missing slot");
                            }
                            continue;
                        }
                        auto av = h_up[slot].view();
                        auto gv = h_gate[slot].view();
                        std::vector<float> ref(R);
                        MCHECK(ftq_gemm_f32_with_epilogue(&av, &gv, 1u, hx.data() + (size_t)t * K, (ptrdiff_t)K * 4,
                                                          hb.data(), nullptr, &ep, ref.data(), (ptrdiff_t)R * 4,
                                                          nullptr) == FTQ_OK,
                               "16d H3 cpu ref");
                        for (uint32_t r = 0; r < R; ++r) {
                            MCHECK(std::isfinite(yp[r]) &&
                                       std::fabs(yp[r] - ref[r]) <= 5e-2f * (1.0f + std::fabs(ref[r])) + 2e-2f,
                                   "16d H3 dual diff-rot parity");
                        }
                    }
                }
            }
        }
        ftq_metal_moe_table_destroy(tu);
        ftq_metal_moe_table_destroy(tg);
    }

    /* 16e. Codex H5 regression: dropped uncommitted dequant_i8 command buffer must release inflight claim cleanly */
    {
        const uint32_t R = 64u, K = 64u;
        std::vector<float> w((size_t)R * K);
        fill(w, 900u, 0.3f);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
        eo.quality = FTQ_QUALITY_FAST;
        auto h_mix = ftq::encode_f32(w.data(), R, K, 32u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_FP16_1024);
        auto tv = h_mix.view();
        ftq_metal_tensor *mt = nullptr;
        MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "16e create off-grid tensor");

        id<MTLBuffer> bq = newbuf((size_t)R * K);
        id<MTLBuffer> bs = newbuf((size_t)R * sizeof(float));
        @autoreleasepool {
            id<MTLCommandBuffer> dropped = [q commandBuffer];
            MCHECK(ftq_metal_encode_dequant_i8(ctx, mt, (__bridge void *)dropped, (__bridge void *)bq, 0u,
                                               (ptrdiff_t)K, (__bridge void *)bs, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                   "16e encode onto dropped cmd");
            /* Intentionally drop `dropped` without commit! */
        }
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        MCHECK(ftq_metal_encode_dequant_i8(ctx, mt, (__bridge void *)cmd, (__bridge void *)bq, 0u,
                                           (ptrdiff_t)K, (__bridge void *)bs, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
               "16e encode after dropped cmd");
        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16e cmd completed");

        std::vector<int8_t> rq((size_t)R * K);
        std::vector<float> rs(R);
        MCHECK(ftq_dequant_i8(&tv, 0, 0, rq.data(), (ptrdiff_t)K, rs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
               "16e cpu ref");
        const int8_t *gq = (const int8_t *)bq.contents;
        const float *gs = (const float *)bs.contents;
        for (uint32_t r = 0; r < R; ++r) {
            MCHECK(std::fabs(gs[r] - rs[r]) <= 1e-5f * (1.0f + std::fabs(rs[r])), "16e H5 scale parity");
            for (uint32_t c = 0; c < K; ++c) {
                MCHECK(std::abs((int)gq[(size_t)r * K + c] - (int)rq[(size_t)r * K + c]) <= 1, "16e H5 q8 parity");
            }
        }
        ftq_metal_tensor_destroy(mt);
    }

    /* 16f. Codex M7 regression: unsafe fine_delta (high > 65504 or tiny < 2^-14) safely falls back from FP16 MMA to F32 */
    {
        const uint32_t R = 64u, K = 64u, M = 16u;
        std::vector<float> w((size_t)R * K);
        fill(w, 950u, 0.3f);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
        eo.quality = FTQ_QUALITY_FAST;
        auto h_base = ftq::encode_f32(w.data(), R, K, 32u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_FP16_1024);

        for (float bad_delta : {50000.0f, 1e-6f}) {
            ftq_tensor tv = h_base.view();
            tv.fmt.fine_delta = bad_delta;
            /* Scale rows small for high delta so F32 output itself stays normal, while pre-scale half decode would overflow. */
            std::vector<float> small_scales(R, (bad_delta > 1.0f) ? 1e-4f : 1.0f);
            if (bad_delta > 1.0f) {
                tv.fmt.scale_kind = FTQ_SCALE_FP32;
                tv.scales = small_scales.data();
                tv.scales_bytes = (uint64_t)small_scales.size() * sizeof(float);
            }
            ftq_metal_tensor *mt = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "16f create unsafe fp16 tensor");

            uint64_t bsz = 0u;
            MCHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "16f blob size");
            std::vector<uint8_t> blob(bsz);
            MCHECK(ftq_blob_write(&tv, blob.data(), bsz, &bsz) == FTQ_OK, "16f blob write");
            const uint32_t NS = 2u, TOPK = 2u;
            std::vector<uint8_t> hdrs(NS * 64u);
            id<MTLBuffer> tbuf = [dev newBufferWithLength:(size_t)(NS * bsz + 64u) options:MTLResourceStorageModeShared];
            for (uint32_t s = 0; s < NS; ++s) {
                std::memcpy(hdrs.data() + s * 64u, blob.data(), 64u);
                std::memcpy((uint8_t *)tbuf.contents + 64u + s * bsz, blob.data(), bsz);
            }
            ftq_metal_moe_table *mtbl = nullptr;
            MCHECK(ftq_metal_moe_table_from_blob_buffer(ctx, NS, hdrs.data(), (__bridge void *)tbuf, 64u, bsz, &mtbl) ==
                       FTQ_OK,
                   "16f moe table create");

            std::vector<float> hx((size_t)M * K), hb(R);
            fill(hx, 960u, 0.3f);
            fill(hb, 961u, 0.2f);
            std::vector<int32_t> hids((size_t)M * TOPK, 0);
            for (uint32_t t = 0; t < M; ++t) hids[(size_t)t * TOPK + 1u] = 1;

            id<MTLBuffer> bx = newbuf(hx.size() * 4u), bb = newbuf(hb.size() * 4u),
                          bids = newbuf(hids.size() * 4u), by_d = newbuf((size_t)M * R * 4u),
                          by_de = newbuf((size_t)M * R * 4u), by_m = newbuf((size_t)M * TOPK * R * 4u),
                          by_me = newbuf((size_t)M * TOPK * R * 4u);
            std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
            std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
            std::memcpy(bids.contents, hids.data(), hids.size() * 4u);

            ftq_epilogue_desc ep;
            ftq_epilogue_desc_init(&ep);
            ep.bias_kind = FTQ_BIAS_BCAST;
            ftq_moe_gemm_desc md{};
            md.struct_size = sizeof(md);
            md.prec_flags = FTQ_GEMM_ALLOW_FP16;
            md.n_tokens = M;
            md.top_k = TOPK;
            md.n_x_slots = 1u;

            id<MTLCommandBuffer> cmd = [q commandBuffer];
            MCHECK(ftq_metal_encode_gemm_f32(ctx, mt, (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                             (__bridge void *)by_d, 0u, 0, FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                   "16f dense gemm");
            MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(ctx, mt, nullptr, (__bridge void *)cmd, M,
                                                           (__bridge void *)bx, 0u, 0, (__bridge void *)bb, 0u,
                                                           nullptr, 0u, &ep, (__bridge void *)by_de, 0u, 0,
                                                           FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                   "16f dense ep");
            MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, mtbl, (__bridge void *)cmd, &md, (__bridge void *)bids, 0u,
                                                 nullptr, 0u, (__bridge void *)bx, 0u,
                                                 (__bridge void *)by_m, 0u) == FTQ_OK,
                   "16f moe gemm");
            MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                       ctx, mtbl, nullptr, (__bridge void *)cmd, &md, (__bridge void *)bids, 0u, nullptr, 0u,
                       (__bridge void *)bx, 0u, (__bridge void *)bb, 0u, nullptr, 0u, &ep,
                       (__bridge void *)by_me, 0u) == FTQ_OK,
                   "16f moe ep");
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16f cmd completed");

            std::vector<float> ref_d((size_t)M * R), ref_de((size_t)M * R);
            MCHECK(ftq_gemm_f32(&tv, M, hx.data(), (ptrdiff_t)K * 4, ref_d.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                   "16f cpu ref d");
            MCHECK(ftq_gemm_f32_with_epilogue(&tv, nullptr, M, hx.data(), (ptrdiff_t)K * 4, hb.data(), nullptr, &ep,
                                              ref_de.data(), (ptrdiff_t)R * 4, nullptr) == FTQ_OK,
                   "16f cpu ref de");
            const float *gd = (const float *)by_d.contents;
            const float *gde = (const float *)by_de.contents;
            const float *gm = (const float *)by_m.contents;
            const float *gme = (const float *)by_me.contents;
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t r = 0; r < R; ++r) {
                    const size_t idx = (size_t)t * R + r;
                    MCHECK(std::isfinite(gd[idx]) &&
                               std::fabs(gd[idx] - ref_d[idx]) <= 1e-3f * (1.0f + std::fabs(ref_d[idx])),
                           "16f M7 dense gemm F32 fallback parity");
                    MCHECK(std::isfinite(gde[idx]) &&
                               std::fabs(gde[idx] - ref_de[idx]) <= 1e-3f * (1.0f + std::fabs(ref_de[idx])),
                           "16f M7 dense ep F32 fallback parity");
                    for (uint32_t k = 0; k < TOPK; ++k) {
                        const size_t midx = ((size_t)t * TOPK + k) * R + r;
                        MCHECK(std::isfinite(gm[midx]) &&
                                   std::fabs(gm[midx] - ref_d[idx]) <= 1e-3f * (1.0f + std::fabs(ref_d[idx])),
                               "16f M7 moe gemm F32 fallback parity");
                        MCHECK(std::isfinite(gme[midx]) &&
                                   std::fabs(gme[midx] - ref_de[idx]) <= 1e-3f * (1.0f + std::fabs(ref_de[idx])),
                               "16f M7 moe ep F32 fallback parity");
                    }
                }
            }
            ftq_metal_moe_table_destroy(mtbl);
            ftq_metal_tensor_destroy(mt);
        }
    }

    /* 16g. Codex Final Audit regressions (#1, #4, #6, #7, #8, #10, #14) */
    {
        const bool has_metal4_tensor =
            [dev supportsFamily:(MTLGPUFamily)1010] && [dev supportsFamily:(MTLGPUFamily)5002];
        /* #1: Custom INT8 LUT (+127) + fine (+1) saturation without -128 wrap-around */
        {
            const uint32_t R = 64u, K = 64u, M = 16u;
            std::vector<float> w((size_t)R * K, 1.0f);
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            eo.quality = FTQ_QUALITY_FAST;
            auto h_base = ftq::encode_f32(w.data(), R, K, 24u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024);
            ftq_tensor tv = h_base.view();
            std::vector<uint8_t> pay(tv.payload_bytes, 0u);
            /* q3=24 (nc=32, fb=1): coarse_words=16 (0 -> sign=+1, LUT=127), fine_words=8 (0xFFFFFFFF -> +1) */
            ftq_rate_spec spec{};
            MCHECK(ftq_rate_info(24u, &spec) == FTQ_OK, "16g #1 rate info");
            const uint32_t tile_words = spec.tile_bytes / 4u;
            auto *pw = reinterpret_cast<uint32_t *>(pay.data());
            for (size_t t = 0; t < pay.size() / spec.tile_bytes; ++t) {
                for (uint32_t j = spec.coarse_words; j < tile_words; ++j) pw[t * tile_words + j] = 0xFFFFFFFFu;
            }
            std::vector<int8_t> clut(2048u, 127);
            std::vector<float> sc(R, 1.0f);
            tv.payload = pay.data();
            tv.fmt.flags |= FTQ_FLAG_CUSTOM_LUT;
            tv.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            tv.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            tv.lut = clut.data();
            tv.fmt.fine_delta = 1.0f / 32.0f;
            tv.fmt.scale_kind = FTQ_SCALE_FP32;
            tv.scales = sc.data();
            tv.scales_bytes = sc.size() * sizeof(float);

            ftq_metal_tensor *mt = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK && mt != nullptr, "16g #1 create tensor");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            MCHECK(ftq_metal_tensor_is_w8a8_eligible(mt) == 0, "16g #1 ON rejects overflow tensor for w8a8");
#else
            MCHECK(ftq_metal_tensor_is_w8a8_eligible(mt) == 1, "16g #1 OFF allows grid tensor for w8a8");
#endif
            std::vector<float> hx((size_t)M * K, 1.0f);
            id<MTLBuffer> bx = newbuf(hx.size() * 4u), by = newbuf((size_t)M * R * 4u);
            std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            MCHECK(ftq_metal_encode_gemm_f32(ctx, mt, (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                             (__bridge void *)by, 0u, 0, FTQ_GEMM_ALLOW_W8A8) == FTQ_OK,
                   "16g #1 gemm");
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #1 cmd completed");
            const float *gy = (const float *)by.contents;
            for (size_t i = 0; i < (size_t)M * R; ++i) {
                MCHECK(std::isfinite(gy[i]) && gy[i] >= 126.0f && gy[i] <= 129.0f,
                       "16g #1 saturated positive (no -128 wrap)");
            }
            ftq_metal_tensor_destroy(mt);
        }

        /* #6 & #10: W8A8 extreme scales (ws=2^-124, x=2^-140, ws=2^120 & x=2^-100) + NaN/+Inf activation prep */
        {
            const uint32_t R = 64u, K = 128u, M = 16u;
            std::vector<float> w((size_t)R * K);
            fill(w, 1201u, 0.4f);
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            eo.quality = FTQ_QUALITY_FAST;
            for (uint32_t rot : {0u, (uint32_t)FTQ_FLAG_ROT_IN_128}) {
                auto h_base = ftq::encode_f32(w.data(), R, K, 16u, rot, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024);
                ftq_tensor tv = h_base.view();
                /* Scale variant A: tiny ws = 2^-124 (with x = 1.0) & tiny x = 2^-140 (with ws = 1.0);
                 * Scale variant B: complementary ws = 2^120 with x = 2^-100 */
                for (int sv = 0; sv < 2; ++sv) {
                    std::vector<float> sc(R, (sv == 0) ? std::ldexp(1.0f, -124) : std::ldexp(1.0f, 120));
                    if (sv == 0) sc[0] = 1.0f; /* row 0 tests x = 2^-140 survival */
                    tv.fmt.scale_kind = FTQ_SCALE_FP32;
                    tv.scales = sc.data();
                    tv.scales_bytes = sc.size() * sizeof(float);

                    ftq_metal_tensor *mt = nullptr;
                    MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "16g #6 create tensor");

                    std::vector<float> hx((size_t)M * K);
                    fill(hx, 1202u + (uint32_t)sv, 1.0f);
                    if (sv == 0) {
                        for (uint32_t c = 0; c < K; ++c) hx[(size_t)(M - 1u) * K + c] = std::ldexp(1.0f, -140);
                    } else {
                        for (float &v : hx) v *= std::ldexp(1.0f, -100);
                    }
                    std::vector<float> ref((size_t)M * R);
                    MCHECK(ftq_gemm_f32(&tv, M, hx.data(), (ptrdiff_t)K * 4, ref.data(), (ptrdiff_t)R * 4, nullptr) ==
                               FTQ_OK,
                           "16g #6 cpu ref");

                    id<MTLBuffer> bx = newbuf(hx.size() * 4u), by = newbuf((size_t)M * R * 4u),
                                  by_ep = newbuf((size_t)M * R * 4u), bz = newbuf(R * 4u);
                    std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                    std::memset(bz.contents, 0, R * 4u);
                    ftq_epilogue_desc ep;
                    ftq_epilogue_desc_init(&ep);
                    ep.bias_kind = FTQ_BIAS_BCAST;

                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt, (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0, FTQ_GEMM_ALLOW_W8A8) == FTQ_OK,
                           "16g #6 gemm");
                    MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(
                               ctx, mt, nullptr, (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                               (__bridge void *)bz, 0u, nullptr, 0u, &ep, (__bridge void *)by_ep, 0u, 0,
                               FTQ_GEMM_ALLOW_W8A8) == FTQ_OK,
                           "16g #6 dense ep");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #6 cmd completed");

                    const float *gy = (const float *)by.contents;
                    const float *gy_ep = (const float *)by_ep.contents;
                    bool saw_tiny_x_nonzero = false;
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t r = 0; r < R; ++r) {
                            const size_t idx = (size_t)m * R + r;
                            float v = gy[idx], ve = gy_ep[idx], rv = ref[idx];
                            MCHECK(std::isfinite(v) && std::isfinite(ve), "16g #6 output finite");
                            if (sv == 0 && m == M - 1u && r == 0u) {
                                float tol = 5e-2f * std::fabs(rv) + std::ldexp(1.0f, -138);
                                if (has_metal4_tensor) {
                                    if (v != 0.0f && ve != 0.0f) saw_tiny_x_nonzero = true;
                                    MCHECK(std::fabs(v - rv) <= tol, "16g #6 x=2^-140 survival");
                                    MCHECK(std::fabs(ve - rv) <= tol, "16g #6 ep x=2^-140 survival");
                                } else {
                                    MCHECK(v == 0.0f || std::fabs(v - rv) <= tol, "16g #6 x=2^-140 fp32 fallback");
                                    MCHECK(ve == 0.0f || std::fabs(ve - rv) <= tol, "16g #6 ep x=2^-140 fp32 fallback");
                                }
                            } else {
                                float floor_sc = (sv == 0) ? (sc[r] * 0.5f * std::sqrt(float(K)))
                                                           : (std::ldexp(1.0f, 20) * 0.5f * std::sqrt(float(K)));
                                float tol = 5e-2f * (std::fabs(rv) + floor_sc);
                                MCHECK(std::fabs(v - rv) <= tol && std::fabs(ve - rv) <= tol,
                                       "16g #6 extreme scale parity");
                            }
                        }
                    }
                    if (sv == 0 && has_metal4_tensor) MCHECK(saw_tiny_x_nonzero, "16g #6 x=2^-140 produced nonzero");
                    ftq_metal_tensor_destroy(mt);
                }

                /* #10: NaN and +Inf activation prep (unrotated & rot_in) */
                {
                    auto mt_res = [&]() -> ftq_metal_tensor * {
                        ftq_metal_tensor *mt = nullptr;
                        ftq_tensor tv1 = h_base.view();
                        if (ftq_metal_tensor_create(ctx, &tv1, &mt) != FTQ_OK) return nullptr;
                        return mt;
                    }();
                    MCHECK(mt_res != nullptr, "16g #10 create tensor");
                    std::vector<float> hx((size_t)M * K, 0.25f);
                    hx[1u * K + 3u] = std::numeric_limits<float>::quiet_NaN();
                    hx[2u * K + 0u] = std::numeric_limits<float>::infinity();
                    for (uint32_t c = 1u; c < K; ++c) hx[2u * K + c] = 0.25f;

                    id<MTLBuffer> bx = newbuf(hx.size() * 4u), by = newbuf((size_t)M * R * 4u);
                    std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_res, (__bridge void *)cmd, M, (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0, FTQ_GEMM_ALLOW_W8A8) == FTQ_OK,
                           "16g #10 gemm");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #10 cmd completed");
                    const float *gy = (const float *)by.contents;
                    for (uint32_t r = 0; r < R; ++r) {
                        MCHECK(std::isfinite(gy[0u * R + r]), "16g #10 finite row stays finite");
                        MCHECK(std::isnan(gy[1u * R + r]), "16g #10 NaN row propagates NaN");
                        MCHECK(has_metal4_tensor ? std::isinf(gy[2u * R + r]) : !std::isfinite(gy[2u * R + r]),
                               "16g #10 +Inf row produces non-finite (not zeroed)");
                    }
                    ftq_metal_tensor_destroy(mt_res);
                }
            }
        }

        /* #6 & #10 (MoE): moe_prep_sorted_i8 / _norot + moe_grouped_w8a8_tensor + ep_moe_grouped_w8a8_tensor */
        {
            const uint32_t R = 64u, K = 128u, NS = 2u, T = 16u, TOPK = 2u;
            for (uint32_t rot : {0u, (uint32_t)FTQ_FLAG_ROT_IN_128}) {
                std::vector<ftq::OwnedTensor> slots_a(NS), slots_tiny(NS), slots_big(NS);
                for (uint32_t s = 0; s < NS; ++s) {
                    std::vector<float> w((size_t)R * K);
                    fill(w, 1300u + s, 0.4f);
                    ftq_encode_opts eo{};
                    ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
                    eo.quality = FTQ_QUALITY_FAST;
                    slots_a[s] = ftq::encode_f32(w.data(), R, K, 16u, rot, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024);
                    slots_tiny[s] = slots_a[s];
                    slots_big[s] = slots_a[s];
                    std::vector<float> sc_tiny(R, std::ldexp(1.0f, -124));
                    sc_tiny[0] = 1.0f;
                    std::vector<float> sc_big(R, std::ldexp(1.0f, 120));
                    slots_tiny[s].fmt.scale_kind = FTQ_SCALE_FP32;
                    slots_tiny[s].scales.resize(R * sizeof(float));
                    std::memcpy(slots_tiny[s].scales.data(), sc_tiny.data(), R * sizeof(float));
                    slots_big[s].fmt.scale_kind = FTQ_SCALE_FP32;
                    slots_big[s].scales.resize(R * sizeof(float));
                    std::memcpy(slots_big[s].scales.data(), sc_big.data(), R * sizeof(float));
                }
                std::vector<id<MTLBuffer>> keep;
                ftq_metal_moe_table *t_norm = nullptr, *t_tiny = nullptr, *t_big = nullptr;
                if (ep_make_moe_table(dev, ctx, slots_a, 0u, keep, &t_norm) ||
                    ep_make_moe_table(dev, ctx, slots_tiny, 0u, keep, &t_tiny) ||
                    ep_make_moe_table(dev, ctx, slots_big, 0u, keep, &t_big))
                    return 1;

                std::vector<int32_t> hids((size_t)T * TOPK);
                for (uint32_t t = 0; t < T; ++t) {
                    hids[(size_t)t * TOPK] = 0;
                    hids[(size_t)t * TOPK + 1u] = 1;
                }
                id<MTLBuffer> bids = newbuf(hids.size() * 4u), bz = newbuf(R * 4u),
                              by = newbuf((size_t)T * TOPK * R * 4u), by_ep = newbuf((size_t)T * TOPK * R * 4u);
                std::memcpy(bids.contents, hids.data(), hids.size() * 4u);
                std::memset(bz.contents, 0, R * 4u);

                /* Extreme scales MoE */
                for (int sv = 0; sv < 2; ++sv) {
                    std::vector<float> hx((size_t)T * K);
                    fill(hx, 1310u + (uint32_t)sv, 1.0f);
                    if (sv == 0) {
                        for (uint32_t c = 0; c < K; ++c) hx[(size_t)(T - 1u) * K + c] = std::ldexp(1.0f, -140);
                    } else {
                        for (float &v : hx) v *= std::ldexp(1.0f, -100);
                    }
                    id<MTLBuffer> bx = newbuf(hx.size() * 4u);
                    std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                    ftq_moe_gemm_desc md{};
                    md.struct_size = sizeof(md);
                    md.prec_flags = FTQ_GEMM_ALLOW_W8A8;
                    md.n_tokens = T;
                    md.top_k = TOPK;
                    md.n_x_slots = 1u;
                    ftq_epilogue_desc ep;
                    ftq_epilogue_desc_init(&ep);
                    ep.bias_kind = FTQ_BIAS_BCAST;
                    ftq_metal_moe_table *tbl = (sv == 0) ? t_tiny : t_big;
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tbl, (__bridge void *)cmd, &md, (__bridge void *)bids, 0u,
                                                         nullptr, 0u, (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_OK,
                           "16g #6 moe gemm");
                    MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                               ctx, tbl, nullptr, (__bridge void *)cmd, &md, (__bridge void *)bids, 0u, nullptr, 0u,
                               (__bridge void *)bx, 0u, (__bridge void *)bz, 0u, nullptr, 0u, &ep,
                               (__bridge void *)by_ep, 0u) == FTQ_OK,
                           "16g #6 moe ep");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #6 moe cmd completed");

                    const float *gy = (const float *)by.contents;
                    const float *gy_ep = (const float *)by_ep.contents;
                    bool saw_tiny_x_nonzero = false;
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t k = 0; k < TOPK; ++k) {
                            auto tv = (sv == 0 ? slots_tiny[k] : slots_big[k]).view();
                            std::vector<float> ref(R);
                            MCHECK(ftq_gemv_f32(&tv, hx.data() + (size_t)t * K, ref.data(), nullptr) == FTQ_OK,
                                   "16g #6 moe cpu ref");
                            for (uint32_t r = 0; r < R; ++r) {
                                const size_t idx = ((size_t)t * TOPK + k) * R + r;
                                float v = gy[idx], ve = gy_ep[idx], rv = ref[r];
                                MCHECK(std::isfinite(v) && std::isfinite(ve), "16g #6 moe output finite");
                                if (sv == 0 && t == T - 1u && r == 0u) {
                                    float tol = 5e-2f * std::fabs(rv) + std::ldexp(1.0f, -138);
                                    if (has_metal4_tensor) {
                                        if (v != 0.0f && ve != 0.0f) saw_tiny_x_nonzero = true;
                                        MCHECK(std::fabs(v - rv) <= tol && std::fabs(ve - rv) <= tol,
                                               "16g #6 moe x=2^-140 survival");
                                    } else {
                                        MCHECK((v == 0.0f || std::fabs(v - rv) <= tol) &&
                                                   (ve == 0.0f || std::fabs(ve - rv) <= tol),
                                               "16g #6 moe x=2^-140 fp32 fallback");
                                    }
                                } else {
                                    float wsc = (sv == 0) ? (r == 0u ? 1.0f : std::ldexp(1.0f, -124))
                                                          : std::ldexp(1.0f, 120);
                                    float xsc = (sv == 0) ? 1.0f : std::ldexp(1.0f, -100);
                                    float tol = 5e-2f * (std::fabs(rv) + wsc * xsc * 0.5f * std::sqrt(float(K)));
                                    MCHECK(std::fabs(v - rv) <= tol && std::fabs(ve - rv) <= tol,
                                           "16g #6 moe extreme scale parity");
                                }
                            }
                        }
                    }
                    if (sv == 0 && has_metal4_tensor) MCHECK(saw_tiny_x_nonzero, "16g #6 moe x=2^-140 nonzero");
                }

                /* NaN/+Inf MoE */
                {
                    std::vector<float> hx((size_t)T * K, 0.25f);
                    hx[1u * K + 3u] = std::numeric_limits<float>::quiet_NaN();
                    hx[2u * K + 0u] = std::numeric_limits<float>::infinity();
                    id<MTLBuffer> bx = newbuf(hx.size() * 4u);
                    std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
                    ftq_moe_gemm_desc md{};
                    md.struct_size = sizeof(md);
                    md.prec_flags = FTQ_GEMM_ALLOW_W8A8;
                    md.n_tokens = T;
                    md.top_k = TOPK;
                    md.n_x_slots = 1u;
                    ftq_epilogue_desc ep;
                    ftq_epilogue_desc_init(&ep);
                    ep.bias_kind = FTQ_BIAS_BCAST;
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, t_norm, (__bridge void *)cmd, &md, (__bridge void *)bids, 0u,
                                                         nullptr, 0u, (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_OK,
                           "16g #10 moe gemm");
                    MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                               ctx, t_norm, nullptr, (__bridge void *)cmd, &md, (__bridge void *)bids, 0u, nullptr, 0u,
                               (__bridge void *)bx, 0u, (__bridge void *)bz, 0u, nullptr, 0u, &ep,
                               (__bridge void *)by_ep, 0u) == FTQ_OK,
                           "16g #10 moe ep");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #10 moe cmd completed");
                    const float *gy = (const float *)by.contents;
                    const float *gy_ep = (const float *)by_ep.contents;
                    for (uint32_t k = 0; k < TOPK; ++k) {
                        for (uint32_t r = 0; r < R; ++r) {
                            MCHECK(std::isnan(gy[(1u * TOPK + k) * R + r]) &&
                                       std::isnan(gy_ep[(1u * TOPK + k) * R + r]),
                                   "16g #10 moe NaN propagates");
                            MCHECK(has_metal4_tensor
                                       ? (std::isinf(gy[(2u * TOPK + k) * R + r]) &&
                                          std::isinf(gy_ep[(2u * TOPK + k) * R + r]))
                                       : (!std::isfinite(gy[(2u * TOPK + k) * R + r]) &&
                                          !std::isfinite(gy_ep[(2u * TOPK + k) * R + r])),
                                   "16g #10 moe +Inf propagates");
                        }
                    }
                }
                ftq_metal_moe_table_destroy(t_norm);
                ftq_metal_moe_table_destroy(t_tiny);
                ftq_metal_moe_table_destroy(t_big);
            }
        }

        /* #7: dequant_i8 tiny-scale 127/mx overflow at 2^-125 -> [127, 64] instead of [127, 127] */
        {
            const uint32_t R = 16u, K = 32u;
            std::vector<float> w((size_t)R * K, 1.0f);
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            eo.quality = FTQ_QUALITY_FAST;
            auto h_base = ftq::encode_f32(w.data(), R, K, 16u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_FP16_1024);
            ftq_tensor tv = h_base.view();
            std::vector<uint8_t> pay(tv.payload_bytes, 0u);
            std::vector<uint16_t> clut(1024u * 2u, 0x3C00u);
            clut[0] = 0x3C00u; /* 1.0h */
            clut[1] = 0x3800u; /* 0.5h */
            std::vector<float> sc(R, std::ldexp(1.0f, -125));
            tv.payload = pay.data();
            tv.fmt.flags |= FTQ_FLAG_CUSTOM_LUT;
            tv.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            tv.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            tv.lut = clut.data();
            tv.fmt.scale_kind = FTQ_SCALE_FP32;
            tv.scales = sc.data();
            tv.scales_bytes = sc.size() * sizeof(float);

            ftq_metal_tensor *mt = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "16g #7 create tensor");
            std::vector<int8_t> gq((size_t)R * K), cq((size_t)R * K);
            std::vector<float> gs(R), cs(R);
            MCHECK(ftq_metal_dequant_i8(ctx, mt, gq.data(), gs.data()) == FTQ_OK, "16g #7 metal dequant_i8");
            MCHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), (ptrdiff_t)K, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                   "16g #7 cpu dequant_i8");
            const float expected_sc = std::ldexp(1.0f, -125) / 127.0f;
            for (uint32_t r = 0; r < R; ++r) {
                MCHECK(std::fabs(gs[r] - expected_sc) <= 1e-6f * expected_sc, "16g #7 scale exact");
                for (uint32_t c = 0; c < K; ++c) {
                    int expected_q = (c & 1u) ? 64 : 127;
                    MCHECK(gq[(size_t)r * K + c] == expected_q, "16g #7 q8 is [127, 64]");
                    MCHECK(gq[(size_t)r * K + c] == cq[(size_t)r * K + c], "16g #7 matches CPU");
                }
            }
            ftq_metal_tensor_destroy(mt);
        }

#if defined(FTQ_VERIFY_I8_OVERFLOW)
        /* #8: FTQ_VERIFY_I8_OVERFLOW=ON + FTQ_DECODE_PADDED unscanned padding overflow */
        {
            const uint32_t R = 17u, K = 17u;
            std::vector<float> w((size_t)R * K, 1.0f);
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            eo.quality = FTQ_QUALITY_FAST;
            auto h_base = ftq::encode_f32(w.data(), R, K, 24u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024);
            ftq_tensor tv = h_base.view();
            /* pr=32, pc=32 (2x2 tiles). Set fine=+1 ONLY in padding tiles/cols (c >= 17 or r >= 17), 0 (-1) in logical */
            ftq_rate_spec spec{};
            MCHECK(ftq_rate_info(24u, &spec) == FTQ_OK, "16g #8 rate info");
            std::vector<uint8_t> pay(tv.payload_bytes, 0u);
            auto *pw = reinterpret_cast<uint32_t *>(pay.data());
            const uint32_t tile_words = spec.tile_bytes / 4u;
            /* Tile (tr=0, tc=0): rows 0..15, cols 0..15 -> fine = 0 (-1 -> +126, no overflow) */
            /* Tile (tr=0, tc=1): rows 0..15, cols 16..31 -> col 16 is logical (fine bit 0 = 0), cols 17..31 overflow (0xFFFE) */
            for (uint32_t r = 0u; r < 16u; ++r) {
                reinterpret_cast<uint16_t *>(pw + 1u * tile_words + spec.coarse_words)[r] = 0xFFFEu;
            }
            /* Tile (tr=1, tc=0): row 16 (r=0) logical (fine=0), rows 17..31 (r=1..15) padding (fine=0xFFFF -> overflow) */
            for (uint32_t r = 1u; r < 16u; ++r) {
                reinterpret_cast<uint16_t *>(pw + 2u * tile_words + spec.coarse_words)[r] = 0xFFFFu;
            }
            /* Tile (tr=1, tc=1): row 16 cols 17..31 (0xFFFE), rows 17..31 cols 16..31 (0xFFFF) */
            reinterpret_cast<uint16_t *>(pw + 3u * tile_words + spec.coarse_words)[0] = 0xFFFEu;
            for (uint32_t r = 1u; r < 16u; ++r) {
                reinterpret_cast<uint16_t *>(pw + 3u * tile_words + spec.coarse_words)[r] = 0xFFFFu;
            }
            std::vector<int8_t> clut(2048u, 127);
            std::vector<float> sc(32u, 1.0f);
            tv.payload = pay.data();
            tv.fmt.flags |= FTQ_FLAG_CUSTOM_LUT;
            tv.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
            tv.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
            tv.lut = clut.data();
            tv.fmt.fine_delta = 1.0f / 32.0f;
            tv.fmt.scale_kind = FTQ_SCALE_FP32;
            tv.scales = sc.data();
            tv.scales_bytes = sc.size() * sizeof(float);

            ftq_metal_tensor *mt = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "16g #8 create tensor");
            const uint32_t PR = 32u, PC = 32u;
            id<MTLBuffer> bq = newbuf((size_t)PR * PC), bs = newbuf((size_t)PR * sizeof(float));
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            MCHECK(ftq_metal_encode_dequant_i8(ctx, mt, (__bridge void *)cmd, (__bridge void *)bq, 0u,
                                               (ptrdiff_t)PC, (__bridge void *)bs, 0u, FTQ_DECODE_PADDED) == FTQ_OK,
                   "16g #8 encode dequant_i8 PADDED");
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #8 cmd completed");

            std::vector<int8_t> cq((size_t)PR * PC);
            std::vector<float> cs(PR);
            MCHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), (ptrdiff_t)PC, cs.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
                   "16g #8 cpu ref PADDED");
            const int8_t *gq = (const int8_t *)bq.contents;
            const float *gs = (const float *)bs.contents;
            for (uint32_t r = 0; r < PR; ++r) {
                MCHECK(std::fabs(gs[r] - cs[r]) <= 1e-6f * (1.0f + std::fabs(cs[r])), "16g #8 PADDED scale matches CPU");
                for (uint32_t c = 0; c < PC; ++c) {
                    MCHECK(gq[(size_t)r * PC + c] == cq[(size_t)r * PC + c], "16g #8 PADDED q8 matches CPU");
                }
            }
            ftq_metal_tensor_destroy(mt);
        }
#endif

        /* #4: Dual post-FWHT MoE with mismatched eligibility (up=W8A8 vs gate=FP16-only or F32-only) */
        {
            const uint32_t R = 128u, K = 144u, NS = 2u, T = 40u, TOPK = 2u;
            std::vector<ftq::OwnedTensor> h_up(NS), h_gate_fp16(NS), h_gate_f32(NS);
            for (uint32_t s = 0; s < NS; ++s) {
                std::vector<float> w0((size_t)R * K), w1((size_t)R * K);
                fill(w0, 1400u + s, 0.3f);
                fill(w1, 1500u + s, 0.3f);
                ftq_encode_opts eo{};
                ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
                eo.quality = FTQ_QUALITY_FAST;
                h_up[s] = ftq::encode_f32(w0.data(), R, K, 16u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo,
                                          FTQ_LUT_INT8_1024);
                h_gate_fp16[s] = ftq::encode_f32(w1.data(), R, K, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo,
                                                 FTQ_LUT_FP16_1024);
                h_gate_f32[s] = ftq::encode_f32(w1.data(), R, K, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo,
                                                FTQ_LUT_FP16_1024);
                h_gate_f32[s].fmt.fine_delta = 1e-6f;
            }
            std::vector<id<MTLBuffer>> keep;
            ftq_metal_moe_table *tu = nullptr, *tg_fp16 = nullptr, *tg_f32 = nullptr;
            if (ep_make_moe_table(dev, ctx, h_up, 0u, keep, &tu) ||
                ep_make_moe_table(dev, ctx, h_gate_fp16, 0u, keep, &tg_fp16) ||
                ep_make_moe_table(dev, ctx, h_gate_f32, 0u, keep, &tg_f32))
                return 1;

            std::vector<int32_t> hids((size_t)T * TOPK);
            for (uint32_t t = 0; t < T; ++t) {
                hids[(size_t)t * TOPK] = (t == 3u) ? -1 : 0;
                hids[(size_t)t * TOPK + 1u] = 1;
            }
            std::vector<float> hx((size_t)T * K), hb(R), hg(R);
            fill(hx, 1510u, 0.3f);
            fill(hb, 1511u, 0.2f);
            fill(hg, 1512u, 0.2f);
            id<MTLBuffer> bids = newbuf(hids.size() * 4u), bx = newbuf(hx.size() * 4u),
                          bb = newbuf(hb.size() * 4u), bg = newbuf(hg.size() * 4u),
                          by = newbuf((size_t)T * TOPK * R * 4u);
            std::memcpy(bids.contents, hids.data(), hids.size() * 4u);
            std::memcpy(bx.contents, hx.data(), hx.size() * 4u);
            std::memcpy(bb.contents, hb.data(), hb.size() * 4u);
            std::memcpy(bg.contents, hg.data(), hg.size() * 4u);

            for (int gmode = 0; gmode < 2; ++gmode) {
                ftq_moe_gemm_desc md{};
                md.struct_size = sizeof(md);
                md.prec_flags = FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
                md.n_tokens = T;
                md.top_k = TOPK;
                md.n_x_slots = 1u;
                ftq_epilogue_desc ep;
                ftq_epilogue_desc_init(&ep);
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.bias_kind = FTQ_BIAS_BCAST;
                ep.gate_bias_kind = FTQ_BIAS_BCAST;
                id<MTLCommandBuffer> cmd = [q commandBuffer];
                MCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                           ctx, tu, gmode == 0 ? tg_fp16 : tg_f32, (__bridge void *)cmd, &md,
                           (__bridge void *)bids, 0u, nullptr, 0u, (__bridge void *)bx, 0u,
                           (__bridge void *)bb, 0u, (__bridge void *)bg, 0u, &ep,
                           (__bridge void *)by, 0u) == FTQ_OK,
                       "16g #4 encode dual rot_out moe");
                [cmd commit];
                [cmd waitUntilCompleted];
                MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "16g #4 cmd completed");
                const float *gy = (const float *)by.contents;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t k = 0; k < TOPK; ++k) {
                        int32_t slot = hids[(size_t)t * TOPK + k];
                        const float *yp = gy + ((size_t)t * TOPK + k) * R;
                        if (slot < 0) {
                            for (uint32_t r = 0; r < R; ++r) MCHECK(yp[r] == 0.0f, "16g #4 missing zeroed");
                            continue;
                        }
                        auto av = h_up[slot].view();
                        auto gv = (gmode == 0 ? h_gate_fp16[slot] : h_gate_f32[slot]).view();
                        std::vector<float> ref(R);
                        MCHECK(ftq_gemm_f32_with_epilogue(&av, &gv, 1u, hx.data() + (size_t)t * K, (ptrdiff_t)K * 4,
                                                          hb.data(), hg.data(), &ep, ref.data(), (ptrdiff_t)R * 4,
                                                          nullptr) == FTQ_OK,
                               "16g #4 cpu ref");
                        for (uint32_t r = 0; r < R; ++r) {
                            MCHECK(std::isfinite(yp[r]) &&
                                       std::fabs(yp[r] - ref[r]) <= 5e-2f * (1.0f + std::fabs(ref[r])) + 2e-2f,
                                   "16g #4 dual rot_out moe parity");
                        }
                    }
                }
            }
            ftq_metal_moe_table_destroy(tu);
            ftq_metal_moe_table_destroy(tg_fp16);
            ftq_metal_moe_table_destroy(tg_f32);
        }

        /* #14: batch near UINT32_MAX - 31 returns FTQ_ERROR_BAD_SHAPE instead of 32-bit wrap */
        {
            const uint32_t R = 64u, K = 64u;
            std::vector<float> w((size_t)R * K, 0.1f);
            ftq_encode_opts eo{};
            ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
            auto h_base = ftq::encode_f32(w.data(), R, K, 16u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024);
            auto tv = h_base.view();
            ftq_metal_tensor *mt = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "16g #14 create tensor");
            id<MTLBuffer> bx = newbuf(K * 4u), by = newbuf(R * 4u), bb = newbuf(R * 4u);
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            MCHECK(ftq_metal_encode_gemm_f32(ctx, mt, (__bridge void *)cmd, UINT32_MAX - 31u,
                                             (__bridge void *)bx, 0u, 0, (__bridge void *)by, 0u, 0,
                                             FTQ_GEMM_ALLOW_W8A8) == FTQ_ERROR_BAD_SHAPE,
                   "16g #14 gemm rejects UINT32_MAX-31");
            ftq_epilogue_desc ep;
            ftq_epilogue_desc_init(&ep);
            ep.bias_kind = FTQ_BIAS_BCAST;
            MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(
                       ctx, mt, nullptr, (__bridge void *)cmd, UINT32_MAX - 31u, (__bridge void *)bx, 0u, 0,
                       (__bridge void *)bb, 0u, nullptr, 0u, &ep, (__bridge void *)by, 0u, 0,
                       FTQ_GEMM_ALLOW_W8A8) == FTQ_ERROR_BAD_SHAPE,
                   "16g #14 dense ep rejects UINT32_MAX-31");
            ftq_metal_tensor_destroy(mt);
        }
    }

    std::printf("[PASS] 16. M5 W8A8 matmul2d (dense/MoE/epilogue, non-64 K, tiny-normal) & H3/H5/M7 & Audit regressions verified\n");
    return 0;
}

int ep_run_section21d_prec(id<MTLDevice> dev, ftq_metal_ctx *ctx, ftq::ThreadPool &pool) {
    const uint32_t DR = 64u, DC = 128u, DT = 16u;
    std::vector<float> wu(DR * DC), wg(DR * DC);
    for (uint32_t r = 0; r < DR; ++r) {
        for (uint32_t c = 0; c < DC; ++c) {
            wu[r * DC + c] = 0.6f * std::sin(float(r * 11u + c * 7u + 1u));
            wg[r * DC + c] = 0.6f * std::cos(float(r * 13u + c * 5u + 2u));
        }
    }
    ftq_encode_opts eo_a{}, eo_b{};
    ftq_encode_opts_init(&eo_a);
    ftq_encode_opts_init(&eo_b);
    eo_a.quality = FTQ_QUALITY_FAST; eo_a.refine_iters = 2u; eo_a.sign_seed = 0x1111ull;
    eo_b.quality = FTQ_QUALITY_FAST; eo_b.refine_iters = 2u; eo_b.sign_seed = 0x3333ull;
    /* Case A & B require up=E2M1 (W8A8-eligible) and gate=FP16_1024 (!W8A8-eligible, FP16-safe). */
    auto enc_g_same = ftq::encode_f32(wg.data(), DR, DC, FTQ_BPW_3_000, FTQ_FLAG_ROT_IN_128,
                                      FTQ_QUALITY_FAST, &pool, &eo_a, FTQ_LUT_FP16_1024);
    auto enc_g_diff = ftq::encode_f32(wg.data(), DR, DC, FTQ_BPW_3_000, FTQ_FLAG_ROT_IN_128,
                                      FTQ_QUALITY_FAST, &pool, &eo_b, FTQ_LUT_FP16_1024);
    /* Shape wu so rotated col 0 is ~0 while cols 1..127 carry signal (maximizes W8A8 vs F32/FP16 divergence). */
    auto tmp_u = ftq::encode_f32(wu.data(), DR, DC, FTQ_BPW_2_000, FTQ_FLAG_ROT_IN_128,
                                 FTQ_QUALITY_FAST, &pool, &eo_a, FTQ_LUT_E2M1_1024);
    for (uint32_t r = 0; r < DR; ++r) {
        wu[r * DC + 0u] = 0.0f;
        for (uint32_t c = 1u; c < DC; ++c) wu[r * DC + c] = (c & 1u) ? 0.5f : -0.5f;
        ftq_fwht128_f32(wu.data() + size_t(r) * DC, 1u, tmp_u.signs_in.data(), 0);
    }
    auto enc_u = ftq::encode_f32(wu.data(), DR, DC, FTQ_BPW_2_000, FTQ_FLAG_ROT_IN_128,
                                 FTQ_QUALITY_FAST, &pool, &eo_a, FTQ_LUT_E2M1_1024);

    auto make_2part_tbl = [&](const ftq::OwnedTensor &tu, const ftq::OwnedTensor &tg,
                              ftq_moe_table **out_tbl) -> int {
        *out_tbl = nullptr;
        ftq_tensor tvu = tu.view(), tvg = tg.view();
        uint64_t bsz_u = 0u, bsz_g = 0u, wu_wr = 0u, wg_wr = 0u;
        MCHECK(ftq_blob_size(&tvu, &bsz_u) == FTQ_OK && ftq_blob_size(&tvg, &bsz_g) == FTQ_OK, "21d_prec size");
        const size_t su = size_t((bsz_u + 15ull) & ~15ull), sg = size_t((bsz_g + 15ull) & ~15ull);
        id<MTLBuffer> bu = [dev newBufferWithLength:2u * su options:MTLResourceStorageModeShared];
        id<MTLBuffer> bg = [dev newBufferWithLength:2u * sg options:MTLResourceStorageModeShared];
        for (uint32_t s = 0u; s < 2u; ++s) {
            MCHECK(ftq_blob_write(&tvu, static_cast<uint8_t *>(bu.contents) + s * su, bsz_u, &wu_wr) == FTQ_OK &&
                   ftq_blob_write(&tvg, static_cast<uint8_t *>(bg.contents) + s * sg, bsz_g, &wg_wr) == FTQ_OK,
                   "21d_prec write");
        }
        ftq_moe_part_desc pds[2]{};
        ftq_moe_part_desc_init(&pds[0]); pds[0].base = ftq_buf_mtl((__bridge void *)bu, 0, bu.length); pds[0].stride_bytes = su;
        ftq_moe_part_desc_init(&pds[1]); pds[1].base = ftq_buf_mtl((__bridge void *)bg, 0, bg.length); pds[1].stride_bytes = sg;
        ftq_moe_table_desc td{}; ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_STATIC; td.n_slots = 2u; td.n_parts = 2u; td.parts = pds;
        MCHECK(ftq_moe_table_create(ctx, &td, out_tbl) == FTQ_OK && *out_tbl != nullptr, "21d_prec table");
        return 0;
    };

    std::vector<int32_t> h_ids(DT);
    for (uint32_t t = 0; t < DT; ++t) h_ids[t] = int32_t(t & 1u);
    std::vector<float> hx(size_t(DT) * DC);
    for (uint32_t t = 0; t < DT; ++t) {
        float *xr = hx.data() + size_t(t) * DC;
        xr[0] = 127.0f;
        for (uint32_t c = 1u; c < DC; ++c) xr[c] = 0.25f * ((c & 1u) ? 1.0f : -1.0f);
        ftq_fwht128_f32(xr, 1u, enc_u.signs_in.data(), 0);
    }
    id<MTLBuffer> bids = [dev newBufferWithBytes:h_ids.data() length:DT * sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx   = [dev newBufferWithBytes:hx.data() length:hx.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> by   = [dev newBufferWithLength:size_t(DT) * DR * sizeof(float) options:MTLResourceStorageModeShared];

    ftq_ctx *cctx = nullptr;
    ftq_cpu_cfg ccfg{}; ftq_cpu_cfg_init(&ccfg);
    MCHECK(ftq_ctx_create_cpu(&ccfg, &cctx) == FTQ_OK, "21d_prec cpu ctx");
    auto enc_u_tv = enc_u.view(), enc_gs_tv = enc_g_same.view(), enc_gd_tv = enc_g_diff.view();
    auto bind_cpu = [&](const ftq_tensor *tv, ftq_weight **out_w) -> int {
        ftq_weight_bind_desc bd{}; ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_HOST_TENSOR; bd.host_tensor = tv;
        MCHECK(ftq_weight_bind(cctx, &bd, out_w) == FTQ_OK && *out_w != nullptr, "21d_prec cpu bind");
        return 0;
    };
    ftq_weight *cw_u = nullptr, *cw_gs = nullptr, *cw_gd = nullptr;
    if (bind_cpu(&enc_u_tv, &cw_u) != 0 || bind_cpu(&enc_gs_tv, &cw_gs) != 0 ||
        bind_cpu(&enc_gd_tv, &cw_gd) != 0) return 1;
    auto cpu_swiglu_ref = [&](ftq_weight *cw_g, std::vector<float> &out) -> int {
        std::vector<float> yu(size_t(DT) * DR), yg(size_t(DT) * DR);
        ftq_cmd ccmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
        ftq_linear_op lu{}, lg{}; ftq_linear_op_init(&lu); ftq_linear_op_init(&lg);
        lu.batch = lg.batch = DT;
        lu.x_dtype = lg.x_dtype = FTQ_DTYPE_F32; lu.y_dtype = lg.y_dtype = FTQ_DTYPE_F32;
        lu.x = lg.x = ftq_buf_ptr(hx.data(), hx.size() * sizeof(float));
        lu.y = ftq_buf_ptr(yu.data(), yu.size() * sizeof(float));
        lg.y = ftq_buf_ptr(yg.data(), yg.size() * sizeof(float));
        MCHECK(ftq_linear(cctx, &ccmd, cw_u, &lu) == FTQ_OK && ftq_linear(cctx, &ccmd, cw_g, &lg) == FTQ_OK,
               "21d_prec cpu ref");
        out.resize(size_t(DT) * DR);
        for (size_t i = 0; i < out.size(); ++i) out[i] = (yg[i] / (1.0f + std::exp(-yg[i]))) * yu[i];
        return 0;
    };
    std::vector<float> ref_a, ref_b;
    if (cpu_swiglu_ref(cw_gs, ref_a) != 0 || cpu_swiglu_ref(cw_gd, ref_b) != 0) return 1;
    ftq_weight_destroy(cw_u); ftq_weight_destroy(cw_gs); ftq_weight_destroy(cw_gd); ftq_ctx_destroy(cctx);

    id<MTLCommandQueue> pq = [dev newCommandQueue];
    MCHECK(pq != nil, "21d_prec queue");
    auto run_moe_case = [&](ftq_moe_table *mtbl, uint32_t prec_flags, uint32_t exp_path,
                            const std::vector<float> &ref, double tol, const char *label) -> int {
        ftq_epilogue ep{}; ftq_epilogue_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU; ep.gate_proj = ftq_proj(mtbl, 1u);
        ftq_moe_routed_op rop{}; ftq_moe_routed_op_init(&rop);
        rop.n_tokens = DT; rop.top_k = 1u; rop.n_x_slots = 1u;
        rop.prec_flags = prec_flags; rop.epilogue = &ep;
        rop.ids = ftq_buf_mtl((__bridge void *)bids, 0, bids.length);
        rop.x = ftq_buf_mtl((__bridge void *)bx, 0, bx.length);
        rop.y = ftq_buf_mtl((__bridge void *)by, 0, by.length);
        ftq_op_check_arg mca{}; ftq_op_check_arg_init(&mca, FTQ_OP_MOE_ROUTED);
        mca.moe_proj = ftq_proj(mtbl, 0u); mca.op_desc = &rop;
        ftq_op_requirements mrq{}; ftq_op_requirements_init(&mrq);
        MCHECK(ftq_op_check(ctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
               mrq.selected_path == exp_path, label);
        id<MTLCommandBuffer> cb = [pq commandBuffer];
        ftq_cmd mcmd{}; ftq_cmd_init(&mcmd, FTQ_BACKEND_METAL);
        mcmd.stream = (uint64_t)(uintptr_t)(__bridge void *)cb;
        std::memset(by.contents, 0, by.length);
        MCHECK(ftq_moe_routed(ctx, &mcmd, ftq_proj(mtbl, 0u), &rop) == FTQ_OK, label);
        [cb commit]; [cb waitUntilCompleted];
        MCHECK(cb.status == MTLCommandBufferStatusCompleted, label);
        const float *got = static_cast<const float *>(by.contents);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = double(got[i]) - double(ref[i]);
            num += d * d; den += double(ref[i]) * double(ref[i]);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-12));
        if (!(rel <= tol)) {
            std::fprintf(stderr, "FAIL %s: rel_l2=%.4e > tol=%.4e\n", label, rel, tol);
        }
        MCHECK(rel <= tol, label);
        return 0;
    };

    ftq_moe_table *mt_a = nullptr, *mt_b = nullptr;
    if (make_2part_tbl(enc_u, enc_g_same, &mt_a) != 0 || make_2part_tbl(enc_u, enc_g_diff, &mt_b) != 0) return 1;
    if (run_moe_case(mt_a, FTQ_PREC_ALLOW_W8A8, FTQ_PATH_F32, ref_a, 1e-4,
                     "21d Case A dual MoE ROT_IN ALLOW_W8A8 only -> harmonized F32") != 0 ||
        run_moe_case(mt_b, FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16, FTQ_PATH_FP16_MMA, ref_b, 2e-3,
                     "21d Case B dual MoE different signs_in W8A8|FP16 -> harmonized FP16_MMA") != 0) {
        ftq_moe_table_destroy(mt_a); ftq_moe_table_destroy(mt_b);
        return 1;
    }
    ftq_moe_table_destroy(mt_a); ftq_moe_table_destroy(mt_b);
    return 0;
}

} // namespace

int ftq_test_metal_interop(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
                std::printf("[SKIP] 6b. Metal zero-copy interop skipped (no GPU, FTQ_ALLOW_NO_GPU=1)\n");
                return 0;
            }
            MCHECK(false, "MTLCreateSystemDefaultDevice returned nil");
        }

        /* 1. ftq_ctx_create_metal validation + valid creation */
        ftq_metal_ctx *ctx = nullptr;
        MCHECK(ftq_ctx_create_metal(nullptr, &ctx) == FTQ_OK && ctx != nullptr, "create default Metal ctx");
        ftq_ctx_destroy(ctx);
        ctx = nullptr;
        NSObject *not_dev = [NSObject new];
        MCHECK(ftq_ctx_create_metal((__bridge void *)not_dev, &ctx) == FTQ_ERROR_INVALID_ARG,
               "create_metal non-MTLDevice rejected");
        MCHECK(ftq_ctx_create_metal((__bridge void *)dev, &ctx) == FTQ_OK && ctx != nullptr,
               "create_metal valid MTLDevice");
        MCHECK(ftq_metal_device(ctx) == (__bridge void *)dev, "ftq_metal_device returns same MTLDevice");

        if (const char *sec = std::getenv("FTQ_METAL_SECTION")) {
            if (std::strcmp(sec, "15f") == 0) {
                int rc = ep_run_section15f(dev, ctx);
                ftq_ctx_destroy(ctx);
                return rc;
            }
            if (std::strcmp(sec, "18b") == 0) {
                int rc = ep_run_section18b(dev, ctx);
                ftq_ctx_destroy(ctx);
                return rc;
            }
            if (std::strcmp(sec, "21d_prec") == 0) {
                ftq::ThreadPool dpool(2);
                int rc = ep_run_section21d_prec(dev, ctx, dpool);
                ftq_ctx_destroy(ctx);
                return rc;
            }
        }

        /* Deterministic test weights and activations */
        const uint32_t R = 17u, C = 19u, PR = 128u, PC = 128u, B = 4u;
        std::vector<float> W((size_t)R * C);
        for (size_t i = 0; i < W.size(); ++i)
            W[i] = 0.35f * std::sin((float)(i * 7 + 3)) + 0.15f * std::cos((float)(i * 13 + 1));

        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
        eo.quality = FTQ_QUALITY_FAST;
        eo.fit_custom_lut = 1u;
        auto enc = ftq::encode_f32(W.data(), R, C, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                   &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
        auto tv = enc.view();

        /* Serialize to .ftq blob and place at non-zero offset (256B) in a shared MTLBuffer */
        uint64_t blob_bytes = 0;
        MCHECK(ftq_blob_size(&tv, &blob_bytes) == FTQ_OK, "blob_size");
        std::vector<uint8_t> blob(blob_bytes, 0);
        MCHECK(ftq_blob_write(&tv, blob.data(), blob_bytes, &blob_bytes) == FTQ_OK, "blob_write");

        ftq_blob_layout lay{};
        MCHECK(ftq_blob_parse_header(blob.data(), blob_bytes, &lay) == FTQ_OK, "blob_parse_header");

        const size_t kBlobOff = 256u;
        id<MTLBuffer> shared_blob = [dev newBufferWithLength:(kBlobOff + blob_bytes + 64u)
                                                     options:MTLResourceStorageModeShared];
        MCHECK(shared_blob != nil, "alloc shared_blob");
        std::memcpy((uint8_t *)shared_blob.contents + kBlobOff, blob.data(), blob_bytes);

        /* Reject MTLStorageModePrivate buffer */
        id<MTLBuffer> priv_blob = [dev newBufferWithLength:(kBlobOff + blob_bytes)
                                                   options:MTLResourceStorageModePrivate];
        MCHECK(priv_blob != nil, "alloc priv_blob");
        ftq_metal_tensor *mt_bad = nullptr;
        MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)priv_blob,
                                                 kBlobOff, blob_bytes, &mt_bad) == FTQ_ERROR_UNSUPPORTED,
               "Private MTLBuffer rejected by from_blob_buffer");

        /* Zero-copy wrap from shared MTLBuffer at non-zero byte offset */
        ftq_metal_tensor *mt_blob = nullptr;
        MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)shared_blob,
                                                 kBlobOff, blob_bytes, &mt_blob) == FTQ_OK,
               "ftq_metal_tensor_from_blob_buffer");

        /* Also test variable-rate zero-copy wrap (tile-row 0 q3=16 on-grid; tile-row 1 q3=32 off-grid due to fine_delta=0.1f, not rate_q3=32) */
        {
            std::vector<float> Wv(32u * 32u);
            for (size_t i = 0; i < Wv.size(); ++i) Wv[i] = 0.25f * std::sin((float)(i * 5 + 2));
            uint16_t tile_row_rates_q3[2] = {16u, 32u};
            ftq_encode_opts vo{};
            ftq_encode_opts_init(&vo);
            vo.refine_iters = 1u;
            vo.quality = FTQ_QUALITY_FAST;
            vo.row_rates_q3 = tile_row_rates_q3;
            auto enc_v = ftq::encode_f32(Wv.data(), 32u, 32u, 32u, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST,
                                         &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_v.row_meta[0].fine_delta = 0.0f; /* q3=16: exact INT8 grid */
            enc_v.row_meta[1].fine_delta = 0.1f; /* off-grid because fine_delta=0.1f (not rate_q3=32) */
            auto tvv = enc_v.view();
            uint64_t vb_sz = 0;
            MCHECK(ftq_blob_size(&tvv, &vb_sz) == FTQ_OK, "var blob_size");
            std::vector<uint8_t> vb(vb_sz);
            MCHECK(ftq_blob_write(&tvv, vb.data(), vb_sz, &vb_sz) == FTQ_OK, "var blob_write");
            id<MTLBuffer> vbuf = [dev newBufferWithBytes:vb.data() length:vb_sz options:MTLResourceStorageModeShared];
            ftq_metal_tensor *mt_v = nullptr;
            MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, vb.data(), (__bridge void *)vbuf, 0u, vb_sz, &mt_v) == FTQ_OK,
                   "var-rate from_blob_buffer");
            std::vector<int8_t> cq(32u * 32u), gq(32u * 32u);
            std::vector<float> cs(32u), gs(32u);
            MCHECK(ftq_dequant_i8(&tvv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq_i8");
            MCHECK(ftq_metal_dequant_i8(ctx, mt_v, gq.data(), gs.data()) == FTQ_OK, "metal var blob dq_i8");
            MCHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Metal var-rate blob dq_i8 bit-identical");
            ftq_metal_tensor_destroy(mt_v);
        }

        /* Prepare inputs & outputs on caller-owned MTLBuffers for single-CommandBuffer async test */
        std::vector<float> X((size_t)B * C);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.4f * std::cos((float)(i * 11 + 5));

        id<MTLBuffer> bx16 = [dev newBufferWithLength:C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by16 = [dev newBufferWithLength:R * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        for (uint32_t c = 0; c < C; ++c) ((uint16_t *)bx16.contents)[c] = f32_to_f16(X[c]);

        id<MTLBuffer> bq8_pad = [dev newBufferWithLength:(size_t)PR * PC options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc_pad = [dev newBufferWithLength:(size_t)PR * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_unrot = [dev newBufferWithLength:(size_t)R * C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_pad = [dev newBufferWithLength:(size_t)PR * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_rot_f32 = [dev newBufferWithLength:(size_t)B * PC * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_rot_f16 = [dev newBufferWithLength:(size_t)B * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_nosign_f32 = [dev newBufferWithLength:(size_t)B * PC * sizeof(float) options:MTLResourceStorageModeShared];

        std::memset(bx_rot_f32.contents, 0, (size_t)B * PC * sizeof(float));
        std::memset(bx_rot_f16.contents, 0, (size_t)B * PC * sizeof(uint16_t));
        std::memset(bx_nosign_f32.contents, 0, (size_t)B * PC * sizeof(float));
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) {
                float v = X[(size_t)b * C + c];
                ((float *)bx_rot_f32.contents)[(size_t)b * PC + c] = v;
                ((uint16_t *)bx_rot_f16.contents)[(size_t)b * PC + c] = f32_to_f16(v);
                ((float *)bx_nosign_f32.contents)[(size_t)b * PC + c] = v;
            }
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        MCHECK(cmd != nil, "caller commandBuffer");

        /* Chain 6 async Metal encodes into a single caller MTLCommandBuffer (zero intermediate waits) */
        MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_blob, (__bridge void *)cmd,
                                         (__bridge void *)bx16, 0u, (__bridge void *)by16, 0u) == FTQ_OK,
               "encode_gemv_f16");
        MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bq8_pad, 0u, (ptrdiff_t)PC,
                                           (__bridge void *)bsc_pad, 0u, FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_dequant_i8 PADDED");
        MCHECK(ftq_metal_encode_decode_f16(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bf16_unrot, 0u, (ptrdiff_t)(C * sizeof(uint16_t)),
                                           FTQ_DECODE_DEFAULT) == FTQ_OK,
               "encode_decode_f16 DEFAULT");
        MCHECK(ftq_metal_encode_decode_f16(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bf16_pad, 0u, (ptrdiff_t)(PC * sizeof(uint16_t)),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_decode_f16 KEEP_ROTATED|PADDED");
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f32, 0u, B, PC,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_in_offset,
                                                  1) == FTQ_OK,
               "encode_fwht128_batch_f32 signed");
        MCHECK(ftq_metal_encode_fwht128_batch_f16(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f16, 0u, B, PC,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_in_offset,
                                                  1) == FTQ_OK,
               "encode_fwht128_batch_f16 signed");
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_nosign_f32, 0u, B, PC,
                                                  nullptr, 0u, 1) == FTQ_OK,
               "encode_fwht128_batch_f32 unsigned (NULL signs)");

        /* Overlap check on fwht128 must fail cleanly without corrupting cmd */
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f32, 0u, B, PC,
                                                  (__bridge void *)bx_rot_f32, 0u, 1) == FTQ_ERROR_INVALID_ARG,
               "encode_fwht128_batch_f32 rejects overlapping data/signs");

        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "async MTLCommandBuffer completed");

        /* Verify 1: encode_gemv_f16 vs CPU ftq_gemv_f32 */
        std::vector<float> cpu_y(R);
        MCHECK(ftq_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
        double gerr = 0.0, gnorm = 0.0;
        for (uint32_t r = 0; r < R; ++r) {
            double d = f16_to_f32(((const uint16_t *)by16.contents)[r]) - cpu_y[r];
            gerr += d * d;
            gnorm += (double)cpu_y[r] * cpu_y[r];
        }
        MCHECK(std::sqrt(gerr / (gnorm + 1e-30)) < 2e-3, "Metal encode_gemv_f16 matches CPU GEMV");

        /* Verify 2: encode_dequant_i8(PADDED) bit-exact vs CPU */
        std::vector<int8_t> cpu_q8((size_t)PR * PC);
        std::vector<float> cpu_sc(PR);
        MCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)PC, cpu_sc.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
               "cpu dq_i8 PADDED");
        MCHECK(std::memcmp(cpu_q8.data(), bq8_pad.contents, cpu_q8.size()) == 0,
               "Metal encode_dequant_i8 PADDED bit-identical to CPU");
        for (uint32_t r = 0; r < PR; ++r)
            MCHECK(std::fabs(cpu_sc[r] - ((const float *)bsc_pad.contents)[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])),
                   "Metal encode_dequant_i8 PADDED scales match CPU");

        /* Verify 3: encode_decode_f16 (DEFAULT + KEEP_ROTATED|PADDED) vs CPU ftq_decode_f16 */
        std::vector<uint16_t> cpu_f16_unrot((size_t)R * C), cpu_f16_pad((size_t)PR * PC);
        MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_unrot.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
               "cpu dec f16 default");
        MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_pad.data(), (ptrdiff_t)(PC * sizeof(uint16_t)),
                              FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
               "cpu dec f16 padded");
        for (size_t i = 0; i < cpu_f16_unrot.size(); ++i)
            MCHECK(std::fabs(f16_to_f32(cpu_f16_unrot[i]) - f16_to_f32(((const uint16_t *)bf16_unrot.contents)[i])) <= 2e-3f,
                   "Metal encode_decode_f16 DEFAULT matches CPU");
        MCHECK(std::memcmp(cpu_f16_pad.data(), bf16_pad.contents, cpu_f16_pad.size() * sizeof(uint16_t)) == 0,
               "Metal encode_decode_f16 KEEP_ROTATED|PADDED bit-identical to CPU");

        /* Verify 4: batch FWHT-128 (f32, f16, unsigned) vs CPU ftq_fwht128_f32 */
        std::vector<float> cpu_xrot((size_t)B * PC, 0.0f), cpu_xnosign((size_t)B * PC, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) {
                cpu_xrot[(size_t)b * PC + c] = X[(size_t)b * C + c];
                cpu_xnosign[(size_t)b * PC + c] = X[(size_t)b * C + c];
            }
            ftq_fwht128_f32(cpu_xrot.data() + (size_t)b * PC, PC / 128u, tv.signs_in, 1);
            ftq_fwht128_f32(cpu_xnosign.data() + (size_t)b * PC, PC / 128u, nullptr, 1);
        }
        for (size_t i = 0; i < cpu_xrot.size(); ++i) {
            MCHECK(std::fabs(cpu_xrot[i] - ((const float *)bx_rot_f32.contents)[i]) < 1e-5f,
                   "Metal encode_fwht128_batch_f32 matches CPU");
            MCHECK(std::fabs(cpu_xrot[i] - f16_to_f32(((const uint16_t *)bx_rot_f16.contents)[i])) < 3e-3f,
                   "Metal encode_fwht128_batch_f16 matches CPU");
            MCHECK(std::fabs(cpu_xnosign[i] - ((const float *)bx_nosign_f32.contents)[i]) < 1e-5f,
                   "Metal encode_fwht128_batch_f32 NULL-signs matches CPU");
        }

        /* Verify 5: End-to-end rotated Prefill GEMM:
         *   X_rot (Metal FWHT_in) * (Q8_pad * sc_pad)^T -> Y_rot -> Metal iFWHT_out -> crop == CPU ftq_gemm_f32 */
        id<MTLBuffer> by_rot = [dev newBufferWithLength:(size_t)B * PR * sizeof(float) options:MTLResourceStorageModeShared];
        const auto *xr = static_cast<const float *>(bx_rot_f32.contents);
        const auto *q8 = static_cast<const int8_t *>(bq8_pad.contents);
        const auto *sc = static_cast<const float *>(bsc_pad.contents);
        auto *yr = static_cast<float *>(by_rot.contents);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < PR; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < PC; ++c)
                    acc += (double)xr[(size_t)b * PC + c] * (double)q8[(size_t)r * PC + c];
                yr[(size_t)b * PR + r] = (float)(acc * (double)sc[r]);
            }
        }
        id<MTLCommandBuffer> cmd2 = [q commandBuffer];
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd2,
                                                  (__bridge void *)by_rot, 0u, B, PR,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_out_offset,
                                                  0) == FTQ_OK,
               "encode_fwht128_batch_f32 output inverse rotation");
        [cmd2 commit];
        [cmd2 waitUntilCompleted];
        MCHECK(cmd2.status == MTLCommandBufferStatusCompleted, "cmd2 completed");

        std::vector<float> cpu_Y((size_t)B * R);
        MCHECK(ftq_gemm_f32(&tv, B, X.data(), (ptrdiff_t)(C * sizeof(float)),
                            cpu_Y.data(), (ptrdiff_t)(R * sizeof(float)), nullptr) == FTQ_OK,
               "cpu gemm_f32");
        double perr = 0.0, pnorm = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                double d = yr[(size_t)b * PR + r] - cpu_Y[(size_t)b * R + r];
                perr += d * d;
                pnorm += (double)cpu_Y[(size_t)b * R + r] * cpu_Y[(size_t)b * R + r];
            }
        }
        MCHECK(std::sqrt(perr / (pnorm + 1e-30)) < 1e-4, "Metal end-to-end rotated Prefill GEMM matches CPU GEMM");

        ftq_metal_tensor_destroy(mt_blob);

        /* Verify 6: Fractional nc=36/40/44 parity (encode_gemv_f16, gemv_f32, decode_f16, dequant_i8) */
        {
            ftq::ThreadPool pool_f(4);
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            const uint16_t frac_rates[] = {18u, 20u, 22u, 26u, 28u, 36u, 44u};
            const uint32_t shapes[][2] = {{128u, 128u}, {33u, 51u}};
            for (const auto &sh : shapes) {
                const uint32_t SR = sh[0], SC = sh[1];
                std::vector<float> SW((size_t)SR * SC), SX(SC);
                for (size_t i = 0; i < SW.size(); ++i) SW[i] = 0.25f * std::sin((float)(i * 17 + 3));
                for (uint32_t c = 0; c < SC; ++c) SX[c] = 0.35f * std::cos((float)(c * 9 + 1));

                id<MTLBuffer> s_bx16 = [dev newBufferWithLength:SC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_by16 = [dev newBufferWithLength:SR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_bf16 = [dev newBufferWithLength:(size_t)SR * SC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_bq8 = [dev newBufferWithLength:(size_t)SR * SC options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_bsc = [dev newBufferWithLength:SR * sizeof(float) options:MTLResourceStorageModeShared];
                std::vector<float> SX_f16(SC);
                for (uint32_t c = 0; c < SC; ++c) {
                    uint16_t h = f32_to_f16(SX[c]);
                    ((uint16_t *)s_bx16.contents)[c] = h;
                    SX_f16[c] = f16_to_f32(h);
                }

                for (uint16_t q3 : frac_rates) {
                    ftq::OwnedTensor enc = ftq::encode_f32(SW.data(), SR, SC, q3, 0u, FTQ_QUALITY_FAST,
                                                           &pool_f, &fast_eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                    auto tv_f = enc.view();
                    ftq_metal_tensor *mt_f = nullptr;
                    MCHECK(ftq_metal_tensor_create(ctx, &tv_f, &mt_f) == FTQ_OK, "frac tensor_create");

                    std::vector<float> g_y32(SR), c_y32(SR);
                    MCHECK(ftq_metal_gemv_f32(ctx, mt_f, SX.data(), g_y32.data()) == FTQ_OK, "frac metal gemv_f32");
                    MCHECK(ftq_gemv_f32(&tv_f, SX.data(), c_y32.data(), nullptr) == FTQ_OK, "frac cpu gemv_f32");
                    for (uint32_t r = 0; r < SR; ++r)
                        MCHECK(std::fabs(g_y32[r] - c_y32[r]) <= 1e-4f * (1.0f + std::fabs(c_y32[r])),
                               "frac metal gemv_f32 matches CPU");

                    id<MTLCommandBuffer> cbuf = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_f, (__bridge void *)cbuf,
                                                     (__bridge void *)s_bx16, 0u,
                                                     (__bridge void *)s_by16, 0u) == FTQ_OK, "frac encode_gemv_f16");
                    MCHECK(ftq_metal_encode_decode_f16(ctx, mt_f, (__bridge void *)cbuf,
                                                       (__bridge void *)s_bf16, 0u, (ptrdiff_t)(SC * sizeof(uint16_t)),
                                                       FTQ_DECODE_DEFAULT) == FTQ_OK, "frac encode_decode_f16");
                    MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_f, (__bridge void *)cbuf,
                                                       (__bridge void *)s_bq8, 0u, (ptrdiff_t)SC,
                                                       (__bridge void *)s_bsc, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                           "frac encode_dequant_i8");
                    [cbuf commit];
                    [cbuf waitUntilCompleted];
                    MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, "frac cbuf completed");

                    std::vector<float> c_yf16(SR);
                    MCHECK(ftq_gemv_f32(&tv_f, SX_f16.data(), c_yf16.data(), nullptr) == FTQ_OK, "frac cpu gemv_f32 f16x");
                    for (uint32_t r = 0; r < SR; ++r) {
                        float gy = f16_to_f32(((const uint16_t *)s_by16.contents)[r]);
                        MCHECK(std::fabs(gy - c_yf16[r]) <= 3e-3f * (1.0f + std::fabs(c_yf16[r])),
                               "frac metal encode_gemv_f16 matches CPU");
                    }

                    std::vector<uint16_t> c_f16((size_t)SR * SC);
                    MCHECK(ftq_decode_f16(&tv_f, 0, 0, c_f16.data(), (ptrdiff_t)(SC * sizeof(uint16_t)),
                                          FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "frac cpu decode_f16");
                    MCHECK(std::memcmp(c_f16.data(), s_bf16.contents, c_f16.size() * sizeof(uint16_t)) == 0,
                           "frac metal encode_decode_f16 bit-exact to CPU");

                    std::vector<int8_t> c_q8((size_t)SR * SC);
                    std::vector<float> c_sc(SR);
                    MCHECK(ftq_dequant_i8(&tv_f, 0, 0, c_q8.data(), (ptrdiff_t)SC, c_sc.data(),
                                          FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "frac cpu dequant_i8");
                    MCHECK(std::memcmp(c_q8.data(), s_bq8.contents, c_q8.size()) == 0,
                           "frac metal encode_dequant_i8 bit-exact to CPU");
                    for (uint32_t r = 0; r < SR; ++r)
                        MCHECK(std::fabs(c_sc[r] - ((const float *)s_bsc.contents)[r]) <= 1e-6f * (1.0f + std::fabs(c_sc[r])),
                               "frac metal dequant_i8 scales match CPU");

                    ftq_metal_tensor_destroy(mt_f);
                }
            }
        }

        /* Verify 7: Odd-shape 17x19 rotated encode_gemv_f16 + x=10000.0f FP16 accumulation overflow test */
        {
            const uint32_t OR = 17u, OC = 19u;
            std::vector<float> OW((size_t)OR * OC);
            for (size_t i = 0; i < OW.size(); ++i) OW[i] = 1e-3f * std::sin((float)(i * 13 + 7));
            std::vector<float> OX(OC, 10000.0f);
            OX[0] = -10000.0f;
            OX[OC - 1u] = 10000.0f;

            id<MTLBuffer> obx = [dev newBufferWithLength:OC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> oby = [dev newBufferWithLength:OR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            std::vector<float> OX_f16(OC);
            for (uint32_t c = 0; c < OC; ++c) {
                uint16_t h = f32_to_f16(OX[c]);
                ((uint16_t *)obx.contents)[c] = h;
                OX_f16[c] = f16_to_f32(h);
            }

            const uint32_t rot_cases[] = {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128};
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            for (uint32_t rf : rot_cases) {
                ftq::OwnedTensor enc = ftq::encode_f32(OW.data(), OR, OC, 32u, rf, FTQ_QUALITY_FAST,
                                                       nullptr, &fast_eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
                auto tv_o = enc.view();
                ftq_metal_tensor *mt_o = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_o, &mt_o) == FTQ_OK, "odd rot tensor_create");

                id<MTLCommandBuffer> cbuf = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_o, (__bridge void *)cbuf,
                                                 (__bridge void *)obx, 0u, (__bridge void *)oby, 0u) == FTQ_OK,
                       "odd rot encode_gemv_f16");
                [cbuf commit];
                [cbuf waitUntilCompleted];
                MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, "odd rot cbuf completed");

                std::vector<float> c_y(OR);
                MCHECK(ftq_gemv_f32(&tv_o, OX_f16.data(), c_y.data(), nullptr) == FTQ_OK, "odd rot cpu gemv");
                for (uint32_t r = 0; r < OR; ++r) {
                    float gy = f16_to_f32(((const uint16_t *)oby.contents)[r]);
                    MCHECK(std::isfinite(gy) &&
                           std::fabs(gy - c_y[r]) <= 5e-3f * (1.0f + std::fabs(c_y[r])),
                           "odd 17x19 rotated x=10000 encode_gemv_f16 overflow-safe & matches CPU");
                }
                ftq_metal_tensor_destroy(mt_o);
            }
        }

        /* Verify 8: Metal encode_dequant_i8 FP16_1024, fine_delta=4 overflow, VAR_RATE & concurrent reuse */
        {
            const uint32_t DR = 33u, DC = 131u;
            const uint32_t DPR = 128u, DPC = 256u;
            std::vector<float> DW((size_t)DR * DC);
            for (size_t i = 0; i < DW.size(); ++i) DW[i] = 0.6f * std::cos((float)(i * 23 + 11));

            auto check_dequant_parity = [&](const ftq::OwnedTensor &enc, uint32_t dflags, const char *label) -> int {
                auto tv_d = enc.view();
                const uint32_t out_r = (dflags & FTQ_DECODE_PADDED) ? DPR : DR;
                const uint32_t out_c = (dflags & FTQ_DECODE_PADDED) ? DPC : DC;
                ftq_metal_tensor *mt_d = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_d, &mt_d) == FTQ_OK, label);

                id<MTLBuffer> bq = [dev newBufferWithLength:(size_t)out_r * out_c options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)out_r * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cbuf = [q commandBuffer];
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_d, (__bridge void *)cbuf,
                                                   (__bridge void *)bq, 0u, (ptrdiff_t)out_c,
                                                   (__bridge void *)bs, 0u, dflags) == FTQ_OK, label);
                [cbuf commit];
                [cbuf waitUntilCompleted];
                MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, label);

                std::vector<int8_t> cq((size_t)out_r * out_c);
                std::vector<float> cs(out_r);
                MCHECK(ftq_dequant_i8(&tv_d, 0, 0, cq.data(), (ptrdiff_t)out_c, cs.data(), dflags, nullptr) == FTQ_OK, label);
                for (uint32_t r = 0; r < out_r; ++r) {
                    float ms = ((const float *)bs.contents)[r];
                    MCHECK(std::fabs(cs[r] - ms) <= 1e-5f * (1.0f + std::fabs(cs[r])), label);
                    const int8_t *mq = (const int8_t *)bq.contents + (size_t)r * out_c;
                    for (uint32_t c = 0; c < out_c; ++c) {
                        if (std::abs((int)cq[(size_t)r * out_c + c] - (int)mq[c]) > 1) {
                            std::fprintf(stderr, "FAIL [%s] r=%u c=%u cpu=%d metal=%d\n",
                                         label, r, c, (int)cq[(size_t)r * out_c + c], (int)mq[c]);
                            ftq_metal_tensor_destroy(mt_d);
                            return 1;
                        }
                    }
                }
                ftq_metal_tensor_destroy(mt_d);
                return 0;
            };

            /* 8a: FP16_1024 + ROT_BOTH_128 + non-multiple dims */
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            ftq::OwnedTensor enc_f16 = ftq::encode_f32(DW.data(), DR, DC, 32u, FTQ_FLAG_ROT_BOTH_128,
                                                       FTQ_QUALITY_FAST, nullptr, &fast_eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
            if (check_dequant_parity(enc_f16, FTQ_DECODE_DEFAULT, "Metal dq_i8 FP16_1024 DEFAULT") != 0) return 1;
            if (check_dequant_parity(enc_f16, FTQ_DECODE_PADDED, "Metal dq_i8 FP16_1024 PADDED") != 0) return 1;

#if defined(FTQ_VERIFY_I8_OVERFLOW)
            /* 8b: INT8_1024 with fine_delta=4.0f causing grid overflow -> absmax fallback */
            ftq::OwnedTensor enc_ov = ftq::encode_f32(DW.data(), DR, DC, 24u, 0u,
                                                      FTQ_QUALITY_FAST, nullptr, &fast_eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_ov.fmt.fine_delta = 4.0f;
            if (check_dequant_parity(enc_ov, FTQ_DECODE_DEFAULT, "Metal dq_i8 fine_delta=4 overflow") != 0) return 1;
#endif

            /* 8c: Mixed FTQ_FLAG_VAR_RATE tile rows (nc=32/40/32 + fb=0/1/4) */
            ftq_encode_opts vopts{};
            ftq_encode_opts_init(&vopts);
            vopts.refine_iters = 1u;
            vopts.quality = FTQ_QUALITY_FAST;
            const uint16_t r_rates[8] = {16u, 20u, 28u, 48u, 16u, 20u, 28u, 48u}; /* DPR/16 = 8 tile rows */
            vopts.row_rates_q3 = r_rates;
            ftq::OwnedTensor enc_vr = ftq::encode_f32(DW.data(), DR, DC, 28u, FTQ_FLAG_VAR_RATE,
                                                      FTQ_QUALITY_FAST, nullptr, &vopts, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            if (check_dequant_parity(enc_vr, FTQ_DECODE_DEFAULT, "Metal dq_i8 VAR_RATE") != 0) return 1;

            /* 8d: Concurrent multi-threaded encode_dequant_i8 on shared ftq_metal_tensor */
            auto tv_c = enc_f16.view();
            ftq_metal_tensor *mt_shared = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv_c, &mt_shared) == FTQ_OK, "concurrent mt_shared");
            std::vector<int8_t> ref_def((size_t)DR * DC), ref_pad((size_t)DPR * DPC);
            std::vector<float> sc_def(DR), sc_pad(DPR);
            MCHECK(ftq_dequant_i8(&tv_c, 0, 0, ref_def.data(), (ptrdiff_t)DC, sc_def.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "ref def");
            MCHECK(ftq_dequant_i8(&tv_c, 0, 0, ref_pad.data(), (ptrdiff_t)DPC, sc_pad.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "ref pad");

            std::atomic<int> mt_fail{0};
            std::vector<std::thread> workers;
            for (int tid = 0; tid < 4; ++tid) {
                workers.emplace_back([&, tid] {
                    const uint32_t df = (tid % 2 == 0) ? FTQ_DECODE_DEFAULT : FTQ_DECODE_PADDED;
                    const uint32_t orows = (df & FTQ_DECODE_PADDED) ? DPR : DR;
                    const uint32_t ocols = (df & FTQ_DECODE_PADDED) ? DPC : DC;
                    id<MTLBuffer> tbq = [dev newBufferWithLength:(size_t)orows * ocols options:MTLResourceStorageModeShared];
                    id<MTLBuffer> tbs = [dev newBufferWithLength:(size_t)orows * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> tcmd = [q commandBuffer];
                    if (ftq_metal_encode_dequant_i8(ctx, mt_shared, (__bridge void *)tcmd,
                                                    (__bridge void *)tbq, 0u, (ptrdiff_t)ocols,
                                                    (__bridge void *)tbs, 0u, df) != FTQ_OK) {
                        mt_fail.store(1);
                        return;
                    }
                    [tcmd commit];
                    [tcmd waitUntilCompleted];
                    if (tcmd.status != MTLCommandBufferStatusCompleted) {
                        mt_fail.store(1);
                        return;
                    }
                    const auto &rq = (df & FTQ_DECODE_PADDED) ? ref_pad : ref_def;
                    const auto &rs = (df & FTQ_DECODE_PADDED) ? sc_pad : sc_def;
                    for (uint32_t r = 0; r < orows; ++r) {
                        if (std::fabs(rs[r] - ((const float *)tbs.contents)[r]) > 1e-5f * (1.0f + std::fabs(rs[r])))
                            mt_fail.store(1);
                        const int8_t *mq = (const int8_t *)tbq.contents + (size_t)r * ocols;
                        for (uint32_t c = 0; c < ocols; ++c) {
                            if (std::abs((int)rq[(size_t)r * ocols + c] - (int)mq[c]) > 1) mt_fail.store(1);
                        }
                    }
                });
            }
            for (auto &w : workers) w.join();
            /* 8e: Deterministic steady-state reuse & two encode_dequant_i8 ops in one MTLCommandBuffer */
            {
                id<MTLBuffer> rq1 = [dev newBufferWithLength:(size_t)DR * DC options:MTLResourceStorageModeShared];
                id<MTLBuffer> rs1 = [dev newBufferWithLength:DR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> rq2 = [dev newBufferWithLength:(size_t)DR * DC options:MTLResourceStorageModeShared];
                id<MTLBuffer> rs2 = [dev newBufferWithLength:DR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd_r = [q commandBuffer];
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_shared, (__bridge void *)cmd_r,
                                                   (__bridge void *)rq1, 0u, (ptrdiff_t)DC,
                                                   (__bridge void *)rs1, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK, "steady 1");
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_shared, (__bridge void *)cmd_r,
                                                   (__bridge void *)rq2, 0u, (ptrdiff_t)DC,
                                                   (__bridge void *)rs2, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK, "steady 2");
                [cmd_r commit];
                [cmd_r waitUntilCompleted];
                MCHECK(cmd_r.status == MTLCommandBufferStatusCompleted, "steady double dequant completed");
                MCHECK(std::memcmp(rq1.contents, rq2.contents, (size_t)DR * DC) == 0,
                       "Steady-state double dequant_i8 in one command buffer matches bit-for-bit");
                for (uint32_t r = 0; r < DR; ++r) {
                    MCHECK(((const float *)rs1.contents)[r] == ((const float *)rs2.contents)[r],
                           "Steady-state double dequant_i8 scales identical");
                    MCHECK(std::fabs(sc_def[r] - ((const float *)rs1.contents)[r]) <= 1e-5f * (1.0f + std::fabs(sc_def[r])),
                           "Steady-state dequant_i8 scale matches CPU");
                }
            }
            ftq_metal_tensor_destroy(mt_shared);
            MCHECK(mt_fail.load() == 0, "Concurrent multi-threaded encode_dequant_i8 shared tensor parity");
        }

        /* Verify 9 (H1): Untested Metal decode kernels across ALL 3 rotations (ROT_IN, ROT_OUT, ROT_BOTH)
         * Covering decode_f16_rot_in, decode_f32_stored_T + fwht128_batch_cols_from_T_to_f16,
         * decode_f32_rot_in, and fwht128_cols_f32 on 145x147 and non-128-multiple ROT_OUT 129x131. */
        {
            ftq::ThreadPool pool_r(4);
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            struct RotDecSpec { uint32_t R, C, flags; uint16_t q3; };
            const RotDecSpec rspecs[] = {
                {145u, 147u, FTQ_FLAG_ROT_IN_128,   32u},
                {145u, 147u, FTQ_FLAG_ROT_OUT_128,  32u},
                {145u, 147u, FTQ_FLAG_ROT_BOTH_128, 32u},
                {129u, 131u, FTQ_FLAG_ROT_OUT_128,  40u}, /* pc=144, padded width not multiple of 128 */
                {129u, 131u, FTQ_FLAG_ROT_IN_128,   28u}, /* nc=40 fractional rotated */
            };
            for (const auto &rs : rspecs) {
                std::vector<float> RW((size_t)rs.R * rs.C);
                for (size_t i = 0; i < RW.size(); ++i) RW[i] = 0.5f * std::sin((float)(i * 19 + 5));
                ftq::OwnedTensor enc = ftq::encode_f32(RW.data(), rs.R, rs.C, rs.q3, rs.flags, FTQ_QUALITY_FAST,
                                                       &pool_r, &fast_eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
                auto tv_r = enc.view();
                ftq_metal_tensor *mt_r = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_r, &mt_r) == FTQ_OK, "rot dec tensor_create");

                std::vector<float> c_f32((size_t)rs.R * rs.C), m_f32((size_t)rs.R * rs.C);
                MCHECK(ftq_decode_f32(&tv_r, 0, 0, c_f32.data(), (ptrdiff_t)(rs.C * sizeof(float)),
                                      FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rot decode_f32");
                MCHECK(ftq_metal_decode_f32(ctx, mt_r, m_f32.data(), FTQ_DECODE_DEFAULT) == FTQ_OK,
                       "metal rot decode_f32 DEFAULT");
                for (size_t i = 0; i < c_f32.size(); ++i)
                    MCHECK(std::fabs(c_f32[i] - m_f32[i]) <= 2e-5f * (1.0f + std::fabs(c_f32[i])),
                           "Metal decode_f32 DEFAULT matches CPU across all rotation modes");

                id<MTLBuffer> bf16 = [dev newBufferWithLength:(size_t)rs.R * rs.C * sizeof(uint16_t)
                                                      options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cbuf = [q commandBuffer];
                MCHECK(ftq_metal_encode_decode_f16(ctx, mt_r, (__bridge void *)cbuf,
                                                   (__bridge void *)bf16, 0u, (ptrdiff_t)(rs.C * sizeof(uint16_t)),
                                                   FTQ_DECODE_DEFAULT) == FTQ_OK,
                       "metal rot encode_decode_f16 DEFAULT");
                [cbuf commit];
                [cbuf waitUntilCompleted];
                MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, "rot decode_f16 cbuf completed");

                std::vector<uint16_t> c_f16((size_t)rs.R * rs.C);
                MCHECK(ftq_decode_f16(&tv_r, 0, 0, c_f16.data(), (ptrdiff_t)(rs.C * sizeof(uint16_t)),
                                      FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rot decode_f16 DEFAULT");
                for (size_t i = 0; i < c_f16.size(); ++i)
                    MCHECK(std::fabs(f16_to_f32(c_f16[i]) - f16_to_f32(((const uint16_t *)bf16.contents)[i])) <= 2e-3f,
                           "Metal encode_decode_f16 DEFAULT matches CPU across all rotation modes");

                /* Also verify ftq_metal_encode_gemv_f32 across all rotation modes & large dynamic range */
                std::vector<float> rx(rs.C), cy32(rs.R), my32(rs.R);
                for (uint32_t c = 0; c < rs.C; ++c) rx[c] = (c % 17u == 0u) ? 70000.0f : (0.4f * std::sin((float)(c * 5 + 3)));
                MCHECK(ftq_gemv_f32(&tv_r, rx.data(), cy32.data(), nullptr) == FTQ_OK, "cpu gemv_f32 for encode_gemv_f32");
                MCHECK(ftq_metal_gemv_f32(ctx, mt_r, rx.data(), my32.data()) == FTQ_OK, "metal sync gemv_f32 for encode_gemv_f32");
                id<MTLBuffer> bx32 = [dev newBufferWithBytes:rx.data() length:rs.C * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> by32 = [dev newBufferWithLength:rs.R * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xy = [dev newBufferWithLength:std::max(rs.R, rs.C) * sizeof(float) + 4u
                                                   options:MTLResourceStorageModeShared];
                std::memcpy(b_xy.contents, rx.data(), rs.C * sizeof(float));

                id<MTLCommandBuffer> cbuf32 = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)bx32, 0u, (__bridge void *)by32, 0u) == FTQ_OK,
                       "encode_gemv_f32 normal");
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)b_xy, 0u, (__bridge void *)b_xy, 0u) == FTQ_OK,
                       "encode_gemv_f32 overlap");
                /* Misaligned and out-of-bounds error checks must not taint cbuf32 */
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)b_xy, 2u, (__bridge void *)by32, 0u) == FTQ_ERROR_BAD_ALIGNMENT,
                       "encode_gemv_f32 rejects unaligned off_x");
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)bx32, 4u, (__bridge void *)by32, 0u) == FTQ_ERROR_BUFFER_TOO_SMALL,
                       "encode_gemv_f32 rejects oob off_x");
                [cbuf32 commit];
                [cbuf32 waitUntilCompleted];
                MCHECK(cbuf32.status == MTLCommandBufferStatusCompleted, "encode_gemv_f32 cbuf completed");
                double err32 = 0.0, err_ov = 0.0, norm32 = 0.0;
                for (uint32_t r = 0; r < rs.R; ++r) {
                    float gy = ((const float *)by32.contents)[r];
                    float goy = ((const float *)b_xy.contents)[r];
                    MCHECK(std::isfinite(gy) && gy == my32[r],
                           "encode_gemv_f32 bit-exact with ftq_metal_gemv_f32 without FP16 clamping");
                    MCHECK(std::isfinite(goy) && goy == my32[r],
                           "encode_gemv_f32 overlap bit-exact with ftq_metal_gemv_f32");
                    double d1 = (double)gy - cy32[r];
                    double d2 = (double)goy - cy32[r];
                    err32 += d1 * d1;
                    err_ov += d2 * d2;
                    norm32 += (double)cy32[r] * cy32[r];
                }
                MCHECK(std::sqrt(err32 / (norm32 + 1e-30)) < 1e-5,
                       "encode_gemv_f32 matches CPU gemv_f32 L2 rel_err < 1e-5");
                MCHECK(std::sqrt(err_ov / (norm32 + 1e-30)) < 1e-5,
                       "encode_gemv_f32 overlap matches CPU gemv_f32 L2 rel_err < 1e-5");

                ftq_metal_tensor_destroy(mt_r);
            }
        }

        /* Verify 10 (N1 + N2): Concurrent ScratchPool stress test & unrotated nc=32/36/40/44 x=10000 overflow test */
        {
            ftq::ThreadPool pool_c(4);
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            /* N1: Concurrent threads sharing ScratchPool across rotated encode_gemv_f16 and ROT_BOTH decode_f16 */
            const uint32_t CR = 145u, CC = 147u;
            std::vector<float> CW((size_t)CR * CC), CX(CC);
            for (size_t i = 0; i < CW.size(); ++i) CW[i] = 0.3f * std::sin((float)(i * 29 + 1));
            for (uint32_t c = 0; c < CC; ++c) CX[c] = 0.4f * std::cos((float)(c * 13 + 7));
            ftq::OwnedTensor enc_s = ftq::encode_f32(CW.data(), CR, CC, 32u, FTQ_FLAG_ROT_BOTH_128,
                                                     FTQ_QUALITY_FAST, &pool_c, &fast_eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            auto tv_s = enc_s.view();
            ftq_metal_tensor *mt_s = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv_s, &mt_s) == FTQ_OK, "scratch pool concurrent tensor");

            std::vector<float> CX_f16(CC);
            std::vector<uint16_t> CX_h16(CC);
            for (uint32_t c = 0; c < CC; ++c) {
                CX_h16[c] = f32_to_f16(CX[c]);
                CX_f16[c] = f16_to_f32(CX_h16[c]);
            }
            std::vector<float> cy_ref(CR);
            std::vector<uint16_t> cf16_ref((size_t)CR * CC);
            MCHECK(ftq_gemv_f32(&tv_s, CX_f16.data(), cy_ref.data(), nullptr) == FTQ_OK, "sp ref gemv");
            MCHECK(ftq_decode_f16(&tv_s, 0, 0, cf16_ref.data(), (ptrdiff_t)(CC * sizeof(uint16_t)),
                                  FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "sp ref dec_f16");

            std::atomic<int> sp_fail{0};
            std::vector<std::thread> sp_workers;
            for (int tid = 0; tid < 4; ++tid) {
                sp_workers.emplace_back([&, tid] {
                    id<MTLBuffer> bx = [dev newBufferWithBytes:CX_h16.data() length:CC * sizeof(uint16_t)
                                                       options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:CR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bf = [dev newBufferWithLength:(size_t)CR * CC * sizeof(uint16_t)
                                                       options:MTLResourceStorageModeShared];
                    for (int iter = 0; iter < 3; ++iter) {
                        id<MTLCommandBuffer> cbuf = [q commandBuffer];
                        if ((tid + iter) % 2 == 0) {
                            if (ftq_metal_encode_gemv_f16(ctx, mt_s, (__bridge void *)cbuf,
                                                          (__bridge void *)bx, 0u, (__bridge void *)by, 0u) != FTQ_OK)
                                sp_fail.store(1);
                        } else {
                            if (ftq_metal_encode_decode_f16(ctx, mt_s, (__bridge void *)cbuf,
                                                            (__bridge void *)bf, 0u, (ptrdiff_t)(CC * sizeof(uint16_t)),
                                                            FTQ_DECODE_DEFAULT) != FTQ_OK)
                                sp_fail.store(1);
                        }
                        [cbuf commit];
                        [cbuf waitUntilCompleted];
                        if (cbuf.status != MTLCommandBufferStatusCompleted) {
                            sp_fail.store(1);
                            continue;
                        }
                        if ((tid + iter) % 2 == 0) {
                            for (uint32_t r = 0; r < CR; ++r) {
                                float gy = f16_to_f32(((const uint16_t *)by.contents)[r]);
                                if (std::fabs(gy - cy_ref[r]) > 3e-3f * (1.0f + std::fabs(cy_ref[r]))) sp_fail.store(1);
                            }
                        } else {
                            for (size_t i = 0; i < cf16_ref.size(); ++i) {
                                if (std::fabs(f16_to_f32(cf16_ref[i]) - f16_to_f32(((const uint16_t *)bf.contents)[i])) > 2e-3f)
                                    sp_fail.store(1);
                            }
                        }
                    }
                });
            }
            for (auto &w : sp_workers) w.join();
            ftq_metal_tensor_destroy(mt_s);
            MCHECK(sp_fail.load() == 0, "Concurrent ScratchPool rotated gemv_f16 & decode_f16 parity");

            /* N2: Unrotated 128x128 x=10000.0f overflow-safety test across nc=32/36/40/44 */
            const uint32_t UR = 128u, UC = 128u;
            std::vector<float> UW((size_t)UR * UC);
            for (size_t i = 0; i < UW.size(); ++i) UW[i] = 1e-3f * std::cos((float)(i * 7 + 3));
            std::vector<float> UX(UC, 10000.0f);
            for (uint32_t c = 0; c < UC; c += 2u) UX[c] = -10000.0f;
            id<MTLBuffer> ubx = [dev newBufferWithLength:UC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> uby = [dev newBufferWithLength:UR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ubx32 = [dev newBufferWithLength:(UC + 8u) * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> uby32 = [dev newBufferWithLength:(UR + 8u) * sizeof(float) options:MTLResourceStorageModeShared];
            std::memcpy((uint8_t *)ubx32.contents + 16u, UX.data(), UC * sizeof(float));
            std::vector<float> UX_f16(UC);
            for (uint32_t c = 0; c < UC; ++c) {
                uint16_t h = f32_to_f16(UX[c]);
                ((uint16_t *)ubx.contents)[c] = h;
                UX_f16[c] = f16_to_f32(h);
            }
            const uint16_t u_rates[] = {16u, 18u, 20u, 22u, 28u, 32u, 44u};
            for (uint16_t q3 : u_rates) {
                ftq::OwnedTensor enc_u = ftq::encode_f32(UW.data(), UR, UC, q3, 0u, FTQ_QUALITY_FAST,
                                                         &pool_c, &fast_eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
                auto tv_u = enc_u.view();
                ftq_metal_tensor *mt_u = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_u, &mt_u) == FTQ_OK, "unrot 128x128 fast gemv create");
                id<MTLCommandBuffer> ucmd = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_u, (__bridge void *)ucmd,
                                                 (__bridge void *)ubx, 0u, (__bridge void *)uby, 0u) == FTQ_OK,
                       "unrot 128x128 fast encode_gemv_f16");
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_u, (__bridge void *)ucmd,
                                                 (__bridge void *)ubx32, 16u, (__bridge void *)uby32, 0u) == FTQ_OK,
                       "unrot 128x128 direct zero-scratch encode_gemv_f32");
                [ucmd commit];
                [ucmd waitUntilCompleted];
                MCHECK(ucmd.status == MTLCommandBufferStatusCompleted, "unrot 128x128 cmd completed");

                std::vector<float> cy_u(UR), cy_u32(UR), my_u32(UR);
                MCHECK(ftq_gemv_f32(&tv_u, UX_f16.data(), cy_u.data(), nullptr) == FTQ_OK, "unrot cpu gemv");
                MCHECK(ftq_gemv_f32(&tv_u, UX.data(), cy_u32.data(), nullptr) == FTQ_OK, "unrot cpu gemv f32");
                MCHECK(ftq_metal_gemv_f32(ctx, mt_u, UX.data(), my_u32.data()) == FTQ_OK, "unrot metal gemv f32");
                for (uint32_t r = 0; r < UR; ++r) {
                    float gy = f16_to_f32(((const uint16_t *)uby.contents)[r]);
                    float gy32 = ((const float *)uby32.contents)[r];
                    MCHECK(std::isfinite(gy) &&
                           std::fabs(gy - cy_u[r]) <= 5e-3f * (1.0f + std::fabs(cy_u[r])),
                           "unrotated 128x128 fast encode_gemv_f16 nc=32/36/40/44 overflow-safe & matches CPU");
                    MCHECK(std::isfinite(gy32) && gy32 == my_u32[r] &&
                           std::fabs(gy32 - cy_u32[r]) <= 1e-4f * (1.0f + std::fabs(cy_u32[r])),
                           "unrotated 128x128 direct encode_gemv_f32 matches Metal/CPU gemv_f32");
                }
                ftq_metal_tensor_destroy(mt_u);
            }
        }

        /* 12. Stage 2: ftq_metal_encode_gemm_f32 contracts, strides, overlap, extreme FWHT, flags */
        {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            MCHECK(q != nil, "stage2 gemm cmd queue");

            const uint32_t GR = 139u, GC = 163u;
            std::vector<float> GW((size_t)GR * GC);
            for (size_t i = 0; i < GW.size(); ++i)
                GW[i] = 0.25f * std::sin((float)(i * 11 + 5)) - 0.12f * std::cos((float)(i * 17 + 3));

            for (uint32_t rot : {0u, (uint32_t)FTQ_FLAG_ROT_BOTH_128}) {
                ftq_encode_opts ge{};
                ftq_encode_opts_init(&ge);
                ge.refine_iters = 1u;
                ge.quality = FTQ_QUALITY_FAST;
                auto g_enc = ftq::encode_f32(GW.data(), GR, GC, 32u, rot, FTQ_QUALITY_FAST, &pool, &ge);
                auto g_tv = g_enc.view();
                uint64_t g_sz = 0;
                MCHECK(ftq_blob_size(&g_tv, &g_sz) == FTQ_OK, "gemm blob_size");
                std::vector<uint8_t> g_blob(g_sz);
                MCHECK(ftq_blob_write(&g_tv, g_blob.data(), g_sz, &g_sz) == FTQ_OK, "gemm blob_write");

                id<MTLBuffer> gw_buf = [dev newBufferWithLength:g_sz options:MTLResourceStorageModeShared];
                std::memcpy(gw_buf.contents, g_blob.data(), g_sz);
                ftq_metal_tensor *mt_g = nullptr;
                MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, g_blob.data(), (__bridge void *)gw_buf, 0u, g_sz, &mt_g) == FTQ_OK,
                       "gemm metal tensor from blob");

                const uint32_t kMaxB = 64u;
                const uint32_t ld_x = GC + 13u; /* 176 floats (704B), strided */
                const uint32_t ld_y = GR + 17u; /* 156 floats (624B), strided */
                const uint32_t max_floats = std::max(kMaxB * ld_x, kMaxB * ld_y) + 32u;
                id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)max_floats * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:(size_t)max_floats * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bxy = [dev newBufferWithLength:(size_t)max_floats * sizeof(float)
                                                    options:MTLResourceStorageModeShared];

                /* Error contracts */
                {
                    id<MTLCommandBuffer> ec = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     (1u << 16)) == FTQ_ERROR_UNSUPPORTED,
                           "gemm rejects unknown prec bit 16");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_STRICT_INT8) == FTQ_ERROR_UNSUPPORTED,
                           "gemm rejects FTQ_GEMM_STRICT_INT8");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     (1u << 15)) == FTQ_ERROR_UNSUPPORTED,
                           "gemm rejects unknown flag bits");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, (ptrdiff_t)(GC * sizeof(float)) + 2,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_ERROR_BAD_ALIGNMENT,
                           "gemm rejects unaligned x_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, (ptrdiff_t)(GR * sizeof(float)) + 2,
                                                     FTQ_GEMM_DEFAULT) == FTQ_ERROR_BAD_ALIGNMENT,
                           "gemm rejects unaligned y_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, (ptrdiff_t)-4,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_ERROR_BAD_SHAPE,
                           "gemm rejects wrapped/oversized x_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 4,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_ERROR_INVALID_ARG,
                           "gemm rejects short x_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, (ptrdiff_t)(GR * sizeof(float)) - 4,
                                                     FTQ_GEMM_DEFAULT) == FTQ_ERROR_INVALID_ARG,
                           "gemm rejects short y_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 0u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_OK,
                           "gemm batch=0 succeeds as no-op");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, UINT32_MAX - 14u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_ERROR_BAD_SHAPE,
                           "gemm huge batch fails with FTQ_ERROR_BAD_SHAPE");
                }

                /* batch = {1, 4, 35, 64}, strided ld_x/ld_y, flags, plus x == y overlap */
                for (uint32_t batch : {1u, 4u, 35u, 64u}) {
                    std::vector<float> hx((size_t)batch * ld_x, -99.0f);
                    for (uint32_t b = 0; b < batch; ++b) {
                        for (uint32_t c = 0; c < GC; ++c)
                            hx[(size_t)b * ld_x + c] = 0.4f * std::cos((float)((b + 1) * 29 + c * 5)) - 0.1f;
                    }
                    for (uint32_t gemm_flags :
                         {FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16, (uint32_t)FTQ_GEMM_ALLOW_W8A8}) {
                        std::memcpy(bx.contents, hx.data(), hx.size() * sizeof(float));
                        std::memset(by.contents, 0xA5, (size_t)batch * ld_y * sizeof(float));
                        std::memcpy(bxy.contents, hx.data(), hx.size() * sizeof(float));

                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_gemm_f32(
                                   ctx, mt_g, (__bridge void *)cmd, batch,
                                   (__bridge void *)bx, 0u, (ptrdiff_t)(ld_x * sizeof(float)),
                                   (__bridge void *)by, 0u, (ptrdiff_t)(ld_y * sizeof(float)),
                                   gemm_flags) == FTQ_OK,
                               "encode_gemm_f32 strided ok");
                        MCHECK(ftq_metal_encode_gemm_f32(
                                   ctx, mt_g, (__bridge void *)cmd, batch,
                                   (__bridge void *)bxy, 0u, (ptrdiff_t)(ld_x * sizeof(float)),
                                   (__bridge void *)bxy, 0u, (ptrdiff_t)(ld_y * sizeof(float)),
                                   gemm_flags) == FTQ_OK,
                               "encode_gemm_f32 x==y overlap ok");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "gemm cmd completed");

                        const float *gy = (const float *)by.contents;
                        const float *gy_ov = (const float *)bxy.contents;
                        float rel_tol = (gemm_flags == FTQ_GEMM_DEFAULT) ? 2e-4f : 5e-2f;
                        float abs_tol = (gemm_flags == FTQ_GEMM_DEFAULT) ? 1e-4f : 2e-2f;
                        for (uint32_t b = 0; b < batch; ++b) {
                            std::vector<float> cy(GR, 0.0f);
                            MCHECK(ftq_gemv_f32(&g_tv, hx.data() + (size_t)b * ld_x, cy.data(), nullptr) == FTQ_OK,
                                   "cpu gemv ref");
                            for (uint32_t r = 0; r < GR; ++r) {
                                float v = gy[(size_t)b * ld_y + r];
                                float v_ov = gy_ov[(size_t)b * ld_y + r];
                                MCHECK(std::isfinite(v) && v == v_ov, "gemm x==y overlap matches separate");
                                MCHECK(std::fabs(v - cy[r]) <= abs_tol + rel_tol * std::fabs(cy[r]),
                                       "gemm matches CPU ftq_gemv_f32 within flag tolerance");
                            }
                        }
                    }
                }

                /* Extreme coherent inputs (70000.0f and 2^122) under FWHT without overflow */
                if (rot == FTQ_FLAG_ROT_BOTH_128) {
                    const float two_122 = std::ldexp(1.0f, 122);
                    std::vector<float> ex((size_t)2u * GC, 0.0f);
                    for (uint32_t c = 0; c < GC; ++c) {
                        ex[c] = 70000.0f;
                        ex[GC + c] = two_122;
                    }
                    std::memcpy(bx.contents, ex.data(), ex.size() * sizeof(float));
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)cmd, 2u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_OK,
                           "gemm extreme coherent inputs");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "gemm extreme cmd completed");
                    const float *gy = (const float *)by.contents;
                    for (uint32_t b = 0; b < 2u; ++b) {
                        std::vector<float> cy(GR, 0.0f);
                        MCHECK(ftq_gemv_f32(&g_tv, ex.data() + (size_t)b * GC, cy.data(), nullptr) == FTQ_OK,
                               "cpu ref extreme");
                        for (uint32_t r = 0; r < GR; ++r) {
                            float v = gy[(size_t)b * GR + r];
                            MCHECK(std::isfinite(v), "gemm extreme finite (no FLT_MAX FWHT overflow)");
                            MCHECK(std::fabs(v - cy[r]) <= 1e-3f * (1.0f + std::fabs(cy[r])),
                                   "gemm extreme relative accuracy");
                        }
                    }
                }

                ftq_metal_tensor_destroy(mt_g);
            }
        }

        /* 13. Stage 2: ftq_metal_moe_table + ftq_metal_encode_moe_gemm_f32 */
        {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            MCHECK(q != nil, "stage2 moe cmd queue");

            const uint32_t MR = 135u, MC = 141u;
            const uint32_t n_slots = 16u;
            const uint32_t n_logical = 20u;
            ftq::ThreadPool moe_pool(4);

            const uint8_t luts[4] = {
                FTQ_LUT_INT8_512,
                FTQ_LUT_FP16_512,
                FTQ_LUT_INT8_1024,
                FTQ_LUT_FP16_1024,
            };
            const uint32_t rots[4] = {
                0u,
                (uint32_t)FTQ_FLAG_ROT_IN_128,
                (uint32_t)FTQ_FLAG_ROT_OUT_128,
                (uint32_t)FTQ_FLAG_ROT_BOTH_128,
            };

            const uint32_t max_tr = (((MR + 127u) / 128u) * 128u) / 16u;
            std::vector<uint16_t> vr_rates(max_tr, 24u);
            for (uint32_t tr = 0; tr < max_tr; ++tr)
                vr_rates[tr] = (uint16_t)(16u + (tr % 4u) * 8u); /* 2.0 .. 5.0 bpw mixed tile rows */

            std::vector<ftq::OwnedTensor> slot_tensors;
            std::vector<std::vector<uint8_t>> slot_blobs(n_slots);
            std::vector<uint8_t> host_headers(n_slots * 64u, 0u);
            uint64_t max_blob_sz = 0u;
            uint64_t total_tight_sz = 0u;

            for (uint32_t s = 0; s < n_slots; ++s) {
                std::vector<float> sw((size_t)MR * MC);
                for (size_t i = 0; i < sw.size(); ++i)
                    sw[i] = 0.3f * std::sin((float)(i * 7 + s * 19 + 1));

                ftq_encode_opts se{};
                ftq_encode_opts_init(&se);
                se.refine_iters = 1u;
                se.quality = FTQ_QUALITY_FAST;
                uint8_t lut_kind = luts[s % 4u];
                uint32_t flags = rots[(s / 4u) % 4u];
                uint16_t n_code = 32u;
                if (s == 1u || s == 9u) {
                    se.fit_custom_lut = 1u; /* custom LUT slots */
                }
                if (s == 2u || s == 10u) {
                    flags |= FTQ_FLAG_VAR_RATE;
                    se.row_rates_q3 = vr_rates.data();
                    n_code = 28u;
                }
                if (s == 3u) {
                    /* 6.0 bpw FP16_1024 slot */
                    lut_kind = FTQ_LUT_FP16_1024;
                    n_code = 48u;
                }
                slot_tensors.push_back(
                    ftq::encode_f32(sw.data(), MR, MC, n_code, flags, FTQ_QUALITY_FAST, &moe_pool, &se, lut_kind,
                                    FTQ_SCALE_FP16));
                auto stv = slot_tensors.back().view();
                uint64_t bsz = 0u;
                MCHECK(ftq_blob_size(&stv, &bsz) == FTQ_OK, "moe slot blob_size");
                slot_blobs[s].resize(bsz);
                MCHECK(ftq_blob_write(&stv, slot_blobs[s].data(), bsz, &bsz) == FTQ_OK, "moe slot blob_write");
                std::memcpy(host_headers.data() + (size_t)s * 64u, slot_blobs[s].data(), 64u);
                if (bsz > max_blob_sz)
                    max_blob_sz = bsz;
                uint64_t aligned_bsz = (bsz + 63u) & ~uint64_t(63u);
                total_tight_sz += aligned_bsz;
            }

            const uint64_t strided_stride = (max_blob_sz + 63u) & ~uint64_t(63u);
            id<MTLBuffer> strided_buf = [dev newBufferWithLength:(size_t)(n_slots * strided_stride + 256u)
                                                        options:MTLResourceStorageModeShared];
            for (uint32_t s = 0; s < n_slots; ++s) {
                std::memcpy((uint8_t *)strided_buf.contents + 256u + (size_t)s * strided_stride,
                            slot_blobs[s].data(), slot_blobs[s].size());
            }

            id<MTLBuffer> tight_buf = [dev newBufferWithLength:(size_t)(total_tight_sz + 128u)
                                                      options:MTLResourceStorageModeShared];
            {
                uint64_t cur = 128u;
                for (uint32_t s = 0; s < n_slots; ++s) {
                    std::memcpy((uint8_t *)tight_buf.contents + cur, slot_blobs[s].data(), slot_blobs[s].size());
                    cur += slot_blobs[s].size();
                }
            }

            /* Table creation error contracts */
            {
                ftq_metal_moe_table *bad_tbl = nullptr;
                MCHECK(ftq_metal_moe_table_from_blob_buffer(
                           ctx, n_slots, host_headers.data(), (__bridge void *)strided_buf, 260u,
                           strided_stride, &bad_tbl) == FTQ_ERROR_BAD_ALIGNMENT,
                       "moe table rejects unaligned base offset");

                std::vector<float> tiny_w((size_t)17u * 19u, 0.25f);
                ftq_encode_opts te{};
                ftq_encode_opts_init(&te);
                te.refine_iters = 1u;
                te.quality = FTQ_QUALITY_FAST;
                auto tiny_enc = ftq::encode_f32(tiny_w.data(), 17u, 19u, 24u, 0u, FTQ_QUALITY_FAST, &moe_pool, &te);
                auto tiny_tv = tiny_enc.view();
                uint64_t tiny_sz = 0u;
                MCHECK(ftq_blob_size(&tiny_tv, &tiny_sz) == FTQ_OK, "tiny blob size");
                std::vector<uint8_t> tiny_blob(tiny_sz);
                MCHECK(ftq_blob_write(&tiny_tv, tiny_blob.data(), tiny_sz, &tiny_sz) == FTQ_OK, "tiny blob write");

                id<MTLBuffer> bad_shape_buf = [dev newBufferWithLength:(size_t)(256u + 2u * strided_stride)
                                                              options:MTLResourceStorageModeShared];
                std::memcpy((uint8_t *)bad_shape_buf.contents + 256u, slot_blobs[0].data(), slot_blobs[0].size());
                std::memcpy((uint8_t *)bad_shape_buf.contents + 256u + strided_stride, tiny_blob.data(), tiny_blob.size());
                std::vector<uint8_t> bad_hdrs(2u * 64u);
                std::memcpy(bad_hdrs.data(), host_headers.data(), 64u);
                std::memcpy(bad_hdrs.data() + 64u, tiny_blob.data(), 64u);
                ftq_status bad_shape_st = ftq_metal_moe_table_from_blob_buffer(
                    ctx, 2u, bad_hdrs.data(), (__bridge void *)bad_shape_buf, 256u, strided_stride, &bad_tbl);
                MCHECK(bad_shape_st == FTQ_ERROR_BAD_SHAPE, "moe table rejects mismatched slot shape");

                /* P1-1 wrap-around regression: slots 0 and 1 fit completely, slot 2 starts past buf.length */
                const uint64_t wrap_stride = strided_stride + 64u;
                id<MTLBuffer> short_strided_buf = [dev newBufferWithLength:(size_t)(2u * wrap_stride - 8u)
                                                                  options:MTLResourceStorageModeShared];
                std::memcpy((uint8_t *)short_strided_buf.contents, slot_blobs[0].data(), slot_blobs[0].size());
                std::memcpy((uint8_t *)short_strided_buf.contents + wrap_stride, slot_blobs[1].data(), slot_blobs[1].size());
                MCHECK(ftq_metal_moe_table_from_blob_buffer(
                           ctx, 3u, host_headers.data(), (__bridge void *)short_strided_buf, 0u,
                           wrap_stride, &bad_tbl) == FTQ_ERROR_BUFFER_TOO_SMALL,
                       "moe table rejects strided slots starting past buffer length (no wraparound)");
            }

            ftq_metal_moe_table *tbl_strided = nullptr;
            ftq_metal_moe_table *tbl_tight = nullptr;
            MCHECK(ftq_metal_moe_table_from_blob_buffer(
                       ctx, n_slots, host_headers.data(), (__bridge void *)strided_buf, 256u,
                       strided_stride, &tbl_strided) == FTQ_OK && tbl_strided != nullptr,
                   "moe table strided created");
            MCHECK(ftq_metal_moe_table_from_blob_buffer(
                       ctx, n_slots, host_headers.data(), (__bridge void *)tight_buf, 128u,
                       0u, &tbl_tight) == FTQ_OK && tbl_tight != nullptr,
                   "moe table tight (blob_stride_bytes==0) created");

            const uint32_t n_tokens = 3u, top_k = 4u;
            /* Routing ids: mix valid slots, out-of-range, negative id, missing logical slot (-1) */
            int32_t h_ids[n_tokens * top_k] = {
                0,  3,  19, -1,   /* logical 19 -> slot -1 (missing), -1 -> invalid id; slot 3 = 6bpw FP16_1024 */
                5,  18, 25, 7,    /* all valid slots (5, 18->15, 7) have ROT_IN_128 for 2^122 coherent FWHT test; 25 -> >= n_logical */
                1,  2,  9,  14,   /* custom LUT + var-rate + ROT_OUT + ROT_BOTH with 2^-42 underflow test */
            };
            int32_t h_e2s[n_logical];
            for (uint32_t e = 0; e < n_logical; ++e)
                h_e2s[e] = (e < 16u) ? (int32_t)e : (e == 18u ? 15 : -1);

            id<MTLBuffer> b_ids = [dev newBufferWithLength:sizeof(h_ids) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_e2s = [dev newBufferWithLength:sizeof(h_e2s) options:MTLResourceStorageModeShared];
            std::memcpy(b_ids.contents, h_ids, sizeof(h_ids));
            std::memcpy(b_e2s.contents, h_e2s, sizeof(h_e2s));

            /* Descriptor error contracts */
            {
                id<MTLBuffer> bx = [dev newBufferWithLength:sizeof(float) * MC * n_tokens * top_k
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:sizeof(float) * MR * n_tokens * top_k
                                                   options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> ec = [q commandBuffer];
                ftq_moe_gemm_desc d{};
                d.struct_size = sizeof(d) - 4u;
                d.n_tokens = n_tokens;
                d.top_k = top_k;
                d.n_x_slots = 1u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_ERROR_ABI_MISMATCH,
                       "moe rejects small struct_size");
                d.struct_size = sizeof(d);
                d.prec_flags = FTQ_GEMM_STRICT_INT8;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_ERROR_UNSUPPORTED,
                       "moe rejects FTQ_GEMM_STRICT_INT8");
                d.prec_flags = FTQ_GEMM_DEFAULT;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)by, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_ERROR_INVALID_ARG,
                       "moe rejects y aliasing ids");

                struct ExtendedDesc {
                    ftq_moe_gemm_desc base;
                    uint64_t tail = 1u;
                } ext{};
                ext.base.struct_size = sizeof(ext);
                ext.base.n_tokens = n_tokens;
                ext.base.top_k = top_k;
                ext.base.n_x_slots = 1u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &ext.base,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_ERROR_UNSUPPORTED,
                       "moe rejects non-zero extended tail");

                d = {};
                d.struct_size = sizeof(d);
                d.n_tokens = n_tokens;
                d.top_k = top_k;
                d.n_x_slots = 1u;
                d.n_logical_experts = n_logical;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_ERROR_INVALID_ARG,
                       "moe rejects e2s==nullptr with n_logical_experts!=0");
                d.n_logical_experts = 0u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, (__bridge void *)b_e2s, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_ERROR_INVALID_ARG,
                       "moe rejects e2s!=nullptr with n_logical_experts==0");
            }

            /* Run both tables (strided & tight), n_x_slots={1, top_k}, SKIP_MISSING={0, 1}, and d_x==d_y */
            for (int use_tight = 0; use_tight < 2; ++use_tight) {
                ftq_metal_moe_table *tbl = use_tight ? tbl_tight : tbl_strided;
                for (uint32_t nx : {1u, top_k}) {
                    for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                        const uint32_t ld_x_slot = MC + 9u;
                        const uint32_t ld_x_tok = nx * ld_x_slot + 5u;
                        const uint32_t ld_y_slot = MR + 7u;
                        const uint32_t ld_y_tok = top_k * ld_y_slot + 3u;
                        const float kSentinel = -777.25f;

                        std::vector<float> hx((size_t)n_tokens * ld_x_tok, 0.0f);
                        for (uint32_t t = 0; t < n_tokens; ++t) {
                            for (uint32_t s = 0; s < nx; ++s) {
                                float *xp = hx.data() + (size_t)t * ld_x_tok + (size_t)s * ld_x_slot;
                                for (uint32_t c = 0; c < MC; ++c)
                                    xp[c] = 0.25f * std::sin((float)(t * 31 + s * 13 + c * 3));
                                /* Extreme underflow / overflow isolation on token 1 vs token 2 */
                                if (t == 1u && s == (nx > 1u ? 1u : 0u)) {
                                    for (uint32_t c = 0; c < MC; ++c)
                                        xp[c] = std::ldexp(1.0f, 122);
                                } else if (t == 2u) {
                                    for (uint32_t c = 0; c < MC; ++c)
                                        xp[c] = std::ldexp(1.0f, -42);
                                }
                            }
                        }

                        const size_t max_bytes = std::max(hx.size(), (size_t)n_tokens * ld_y_tok) * sizeof(float) + 256u;
                        id<MTLBuffer> bx = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bxy = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
                        std::memcpy(bx.contents, hx.data(), hx.size() * sizeof(float));
                        std::memcpy(bxy.contents, hx.data(), hx.size() * sizeof(float));
                        std::vector<float> init_y((size_t)n_tokens * ld_y_tok, kSentinel);
                        std::memcpy(by.contents, init_y.data(), init_y.size() * sizeof(float));

                        ftq_moe_gemm_desc d{};
                        d.struct_size = sizeof(d);
                        d.moe_flags = skip;
                        d.n_tokens = n_tokens;
                        d.top_k = top_k;
                        d.n_x_slots = nx;
                        d.n_logical_experts = n_logical;
                        d.ids_slot_stride_bytes = sizeof(int32_t);
                        d.ids_token_stride_bytes = top_k * sizeof(int32_t);
                        d.x_token_stride_bytes = ld_x_tok * sizeof(float);
                        d.x_slot_stride_bytes = ld_x_slot * sizeof(float);
                        d.y_token_stride_bytes = ld_y_tok * sizeof(float);
                        d.y_slot_stride_bytes = ld_y_slot * sizeof(float);

                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, tbl, (__bridge void *)cmd, &d,
                                   (__bridge void *)b_ids, 0u,
                                   (__bridge void *)b_e2s, 0u,
                                   (__bridge void *)bx, 0u,
                                   (__bridge void *)by, 0u) == FTQ_OK,
                               "encode_moe_gemm_f32 ok");
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, tbl, (__bridge void *)cmd, &d,
                                   (__bridge void *)b_ids, 0u,
                                   (__bridge void *)b_e2s, 0u,
                                   (__bridge void *)bxy, 0u,
                                   (__bridge void *)bxy, 0u) == FTQ_OK,
                               "encode_moe_gemm_f32 overlap ok");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "moe cmd completed");

                        const float *gy = (const float *)by.contents;
                        const float *gy_ov = (const float *)bxy.contents;
                        for (uint32_t t = 0; t < n_tokens; ++t) {
                            for (uint32_t k = 0; k < top_k; ++k) {
                                int32_t lid = h_ids[t * top_k + k];
                                int32_t slot = (lid >= 0 && (uint32_t)lid < n_logical) ? h_e2s[lid] : -1;
                                const float *yp = gy + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                const float *yp_ov = gy_ov + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                if (slot < 0 || (uint32_t)slot >= n_slots) {
                                    for (uint32_t r = 0; r < MR; ++r) {
                                        if (skip) {
                                            MCHECK(yp[r] == kSentinel, "SKIP_MISSING preserves destination");
                                        } else {
                                            MCHECK(yp[r] == 0.0f && yp_ov[r] == 0.0f, "missing slot zeros destination");
                                        }
                                    }
                                    continue;
                                }
                                uint32_t xslot = (nx == 1u) ? 0u : k;
                                const float *xp = hx.data() + (size_t)t * ld_x_tok + (size_t)xslot * ld_x_slot;
                                auto stv = slot_tensors[slot].view();
                                std::vector<float> cy(MR, 0.0f);
                                MCHECK(ftq_gemv_f32(&stv, xp, cy.data(), nullptr) == FTQ_OK, "moe cpu ref");
                                for (uint32_t r = 0; r < MR; ++r) {
                                    MCHECK(std::isfinite(yp[r]) && std::isfinite(cy[r]) && yp[r] == yp_ov[r],
                                           "moe d_x==d_y overlap matches separate");
                                    if (t == 2u) {
                                        /* Underflow isolation check: 2^-42 stays non-zero proportional to CPU ref */
                                        MCHECK(std::fabs(yp[r] - cy[r]) <= 1e-4f * std::fabs(cy[r]) + 1e-18f,
                                               "moe 2^-42 underflow isolation");
                                    } else if (std::fabs(yp[r] - cy[r]) > 1e-3f * (1.0f + std::fabs(cy[r]))) {
                                        // With coherent 2^122 inputs a nearly cancelling dot can have a
                                        // tiny result relative to its terms. Check both implementations
                                        // against the decoded FP64 dot within one FP32 unit roundoff.
                                        MCHECK(t == 1u && xp[0] == std::ldexp(1.0f, 122),
                                               "moe output matches CPU ftq_gemv_f32");
                                        std::vector<float> weights((size_t)MR * MC);
                                        MCHECK(ftq_decode_f32(&stv, 0, 0, weights.data(), MC * sizeof(float),
                                                             FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "moe decode reference");
                                        double dot = 0.0, magnitude = 0.0;
                                        for (uint32_t c = 0; c < MC; ++c) {
                                            const double term = (double)weights[(size_t)r * MC + c] * xp[c];
                                            dot += term;
                                            magnitude += std::fabs(term);
                                        }
                                        const double bound = 0.5 * std::numeric_limits<float>::epsilon() * magnitude;
                                        MCHECK(std::fabs(yp[r] - dot) <= bound && std::fabs(cy[r] - dot) <= bound,
                                               "moe coherent-input cancellation exceeds FP32 roundoff");
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /* Grouped MoE MMA path: n_tokens = 64 (rot/non-rot, mixed & uniform rate, skip/zero, overlap, extreme mag) */
            {
                const uint32_t gn_tokens = 64u, gtop_k = 4u;
                std::vector<int32_t> gh_ids(gn_tokens * gtop_k);
                for (uint32_t t = 0; t < gn_tokens; ++t) {
                    for (uint32_t k = 0; k < gtop_k; ++k) {
                        if (t % 17u == 0u && k == 3u) gh_ids[t * gtop_k + k] = (t == 0u) ? 19 : -1;
                        else gh_ids[t * gtop_k + k] = (int32_t)((t * 5u + k * 3u) % 19u);
                    }
                }
                id<MTLBuffer> gb_ids = [dev newBufferWithLength:gh_ids.size() * sizeof(int32_t)
                                                       options:MTLResourceStorageModeShared];
                std::memcpy(gb_ids.contents, gh_ids.data(), gh_ids.size() * sizeof(int32_t));

                /* Also test a uniform-rate MoE table (all slots fixed rate 3.0bpw + ROT_BOTH_128) */
                const uint32_t u_slots = 4u;
                std::vector<ftq::OwnedTensor> u_tensors;
                std::vector<std::vector<uint8_t>> u_blobs;
                std::vector<uint8_t> u_headers(u_slots * 64u);
                size_t u_total = 128u;
                for (uint32_t e = 0; e < u_slots; ++e) {
                    std::vector<float> EW((size_t)MR * MC);
                    for (size_t i = 0; i < EW.size(); ++i)
                        EW[i] = 0.22f * std::sin((float)((e + 1) * 19 + i * 7)) - 0.1f * std::cos((float)(i * 11 + e));
                    ftq_encode_opts ee{};
                    ftq_encode_opts_init(&ee);
                    ee.refine_iters = 1u;
                    ee.quality = FTQ_QUALITY_FAST;
                    auto t_enc = ftq::encode_f32(EW.data(), MR, MC, 24u, FTQ_FLAG_ROT_BOTH_128,
                                                 FTQ_QUALITY_FAST, &pool, &ee, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16);
                    auto tv_e = t_enc.view();
                    uint64_t sz_e = 0u;
                    MCHECK(ftq_blob_size(&tv_e, &sz_e) == FTQ_OK, "uniform moe blob_size");
                    std::vector<uint8_t> b_e(sz_e);
                    MCHECK(ftq_blob_write(&tv_e, b_e.data(), sz_e, &sz_e) == FTQ_OK, "uniform moe blob_write");
                    std::memcpy(u_headers.data() + (size_t)e * 64u, b_e.data(), 64u);
                    u_total += sz_e;
                    u_tensors.push_back(std::move(t_enc));
                    u_blobs.push_back(std::move(b_e));
                }
                id<MTLBuffer> u_buf = [dev newBufferWithLength:u_total options:MTLResourceStorageModeShared];
                size_t u_off = 128u;
                for (uint32_t e = 0; e < u_slots; ++e) {
                    std::memcpy((uint8_t *)u_buf.contents + u_off, u_blobs[e].data(), u_blobs[e].size());
                    u_off += u_blobs[e].size();
                }
                ftq_metal_moe_table *tbl_uniform = nullptr;
                MCHECK(ftq_metal_moe_table_from_blob_buffer(
                           ctx, u_slots, u_headers.data(), (__bridge void *)u_buf, 128u, 0u, &tbl_uniform) == FTQ_OK &&
                           tbl_uniform != nullptr,
                       "uniform moe table created");

                for (int mode = 0; mode < 2; ++mode) {
                    ftq_metal_moe_table *mt = (mode == 0) ? tbl_strided : tbl_uniform;
                    uint32_t cur_slots = (mode == 0) ? n_slots : u_slots;
                    std::vector<int32_t> cur_ids = gh_ids;
                    if (mode == 1) {
                        for (int32_t &id : cur_ids) id = (id < 0) ? -1 : (id % (int32_t)u_slots);
                        std::memcpy(gb_ids.contents, cur_ids.data(), cur_ids.size() * sizeof(int32_t));
                    }
                    std::vector<std::vector<float>> cpu_refs((size_t)gn_tokens * gtop_k);
                    std::vector<uint8_t> has_cpu_ref((size_t)gn_tokens * gtop_k, 0u);
                    for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                        const uint32_t nx = 1u;
                        const uint32_t ld_x_slot = MC + 4u;
                        const uint32_t ld_x_tok = nx * ld_x_slot;
                        const uint32_t ld_y_slot = MR + 5u;
                        const uint32_t ld_y_tok = gtop_k * ld_y_slot;
                        const float kSentinel = -555.5f;

                        std::vector<float> hx((size_t)gn_tokens * ld_x_tok, 0.0f);
                        for (uint32_t t = 0; t < gn_tokens; ++t) {
                            float *xp = hx.data() + (size_t)t * ld_x_tok;
                            if (t == 1u) {
                                for (uint32_t c = 0; c < MC; ++c) xp[c] = std::ldexp(1.0f, 118);
                            } else if (t == 2u) {
                                for (uint32_t c = 0; c < MC; ++c) xp[c] = std::ldexp(1.0f, -42);
                            } else {
                                for (uint32_t c = 0; c < MC; ++c)
                                    xp[c] = 0.25f * std::sin((float)(t * 17 + c * 3)) + 0.05f;
                            }
                        }

                        const size_t bytes_x = hx.size() * sizeof(float);
                        const size_t bytes_y = (size_t)gn_tokens * ld_y_tok * sizeof(float);
                        const size_t bytes_xy = std::max(bytes_x, bytes_y) + 256u;
                        id<MTLBuffer> gbx = [dev newBufferWithLength:bytes_xy options:MTLResourceStorageModeShared];
                        id<MTLBuffer> gby = [dev newBufferWithLength:bytes_xy options:MTLResourceStorageModeShared];
                        id<MTLBuffer> gbxy = [dev newBufferWithLength:bytes_xy options:MTLResourceStorageModeShared];
                        std::memcpy(gbx.contents, hx.data(), bytes_x);
                        std::memcpy(gbxy.contents, hx.data(), bytes_x);
                        std::vector<float> ginit((size_t)gn_tokens * ld_y_tok, kSentinel);
                        std::memcpy(gby.contents, ginit.data(), bytes_y);

                        ftq_moe_gemm_desc d{};
                        d.struct_size = sizeof(d);
                        d.prec_flags = FTQ_GEMM_ALLOW_FP16;
                        d.moe_flags = skip;
                        d.n_tokens = gn_tokens;
                        d.top_k = gtop_k;
                        d.n_x_slots = nx;
                        d.n_logical_experts = (mode == 0) ? n_logical : 0u;
                        d.ids_slot_stride_bytes = sizeof(int32_t);
                        d.ids_token_stride_bytes = gtop_k * sizeof(int32_t);
                        d.x_token_stride_bytes = ld_x_tok * sizeof(float);
                        d.x_slot_stride_bytes = ld_x_slot * sizeof(float);
                        d.y_token_stride_bytes = ld_y_tok * sizeof(float);
                        d.y_slot_stride_bytes = ld_y_slot * sizeof(float);

                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, mt, (__bridge void *)cmd, &d,
                                   (__bridge void *)gb_ids, 0u,
                                   (mode == 0) ? (__bridge void *)b_e2s : nullptr, 0u,
                                   (__bridge void *)gbx, 0u, (__bridge void *)gby, 0u) == FTQ_OK,
                               "grouped moe mma ok");
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, mt, (__bridge void *)cmd, &d,
                                   (__bridge void *)gb_ids, 0u,
                                   (mode == 0) ? (__bridge void *)b_e2s : nullptr, 0u,
                                   (__bridge void *)gbxy, 0u, (__bridge void *)gbxy, 0u) == FTQ_OK,
                               "grouped moe mma overlap ok");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "grouped moe cmd completed");

                        const float *gy = (const float *)gby.contents;
                        const float *gy_ov = (const float *)gbxy.contents;
                        for (uint32_t t = 0; t < gn_tokens; ++t) {
                            for (uint32_t k = 0; k < gtop_k; ++k) {
                                int32_t lid = cur_ids[t * gtop_k + k];
                                int32_t slot = (mode == 0)
                                                   ? ((lid >= 0 && (uint32_t)lid < n_logical) ? h_e2s[lid] : -1)
                                                   : ((lid >= 0 && (uint32_t)lid < cur_slots) ? lid : -1);
                                const float *yp = gy + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                const float *yp_ov = gy_ov + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                if (slot < 0 || (uint32_t)slot >= cur_slots) {
                                    for (uint32_t r = 0; r < MR; ++r) {
                                        if (skip) MCHECK(yp[r] == kSentinel, "grouped moe SKIP_MISSING preserves y");
                                        else MCHECK(yp[r] == 0.0f && yp_ov[r] == 0.0f, "grouped moe zeros missing y");
                                    }
                                    continue;
                                }
                                const size_t pair_idx = (size_t)t * gtop_k + k;
                                if (!has_cpu_ref[pair_idx]) {
                                    const float *xp = hx.data() + (size_t)t * ld_x_tok;
                                    auto stv = (mode == 0) ? slot_tensors[slot].view() : u_tensors[slot].view();
                                    cpu_refs[pair_idx].assign(MR, 0.0f);
                                    MCHECK(ftq_gemv_f32(&stv, xp, cpu_refs[pair_idx].data(), nullptr) == FTQ_OK,
                                           "grouped moe cpu ref");
                                    has_cpu_ref[pair_idx] = 1u;
                                }
                                const std::vector<float> &cy = cpu_refs[pair_idx];
                                float tol_scale = (t == 1u) ? std::ldexp(1.0f, 118) : 0.0f;
                                for (uint32_t r = 0; r < MR; ++r) {
                                    MCHECK(std::isfinite(yp[r]) && yp[r] == yp_ov[r],
                                           "grouped moe x==y overlap matches separate");
                                    const float tol = 2e-2f + 5e-2f * std::fabs(cy[r]) + 5e-3f * tol_scale;
                                    MCHECK(std::fabs(yp[r] - cy[r]) <= tol,
                                           "grouped moe output matches CPU ref within FP16 tol");
                                }
                            }
                        }
                    }
                }
                ftq_metal_moe_table_destroy(tbl_uniform);
            }

            /* 14. Concurrent compute encoder borrowing (GEMV + GEMM + non-grouped & grouped MoE in one encoder) */
            {
                auto ce_tv = slot_tensors[15].view(); /* FTQ_FLAG_ROT_BOTH_128 */
                uint64_t ce_sz = 0u;
                MCHECK(ftq_blob_size(&ce_tv, &ce_sz) == FTQ_OK, "conc blob_size");
                std::vector<uint8_t> ce_blob(ce_sz);
                MCHECK(ftq_blob_write(&ce_tv, ce_blob.data(), ce_sz, &ce_sz) == FTQ_OK, "conc blob_write");
                id<MTLBuffer> ce_wbuf = [dev newBufferWithLength:ce_sz options:MTLResourceStorageModeShared];
                std::memcpy(ce_wbuf.contents, ce_blob.data(), ce_sz);
                ftq_metal_tensor *mt_ce = nullptr;
                MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, ce_blob.data(), (__bridge void *)ce_wbuf, 0u, ce_sz, &mt_ce) == FTQ_OK,
                       "conc metal tensor");

                const uint32_t cb = 20u;
                std::vector<float> hx_c((size_t)cb * MC);
                for (uint32_t t = 0; t < cb; ++t)
                    for (uint32_t c = 0; c < MC; ++c)
                        hx_c[(size_t)t * MC + c] = 0.2f * std::sin((float)(t * 11 + c * 5)) + 0.03f;
                std::vector<int32_t> hids_c((size_t)cb * top_k);
                for (uint32_t t = 0; t < cb; ++t)
                    for (uint32_t k = 0; k < top_k; ++k)
                        hids_c[(size_t)t * top_k + k] = (int32_t)((t * 3u + k) % 16u);

                id<MTLBuffer> bx_c = [dev newBufferWithLength:hx_c.size() * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_gv = [dev newBufferWithLength:MR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_gm = [dev newBufferWithLength:(size_t)cb * MR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bids_c = [dev newBufferWithLength:hids_c.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_m1 = [dev newBufferWithLength:(size_t)2u * top_k * MR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_mg = [dev newBufferWithLength:(size_t)cb * top_k * MR * sizeof(float) options:MTLResourceStorageModeShared];
                std::memcpy(bx_c.contents, hx_c.data(), hx_c.size() * sizeof(float));
                std::memcpy(bids_c.contents, hids_c.data(), hids_c.size() * sizeof(int32_t));

                id<MTLCommandBuffer> cmd = [q commandBuffer];
                id<MTLComputeCommandEncoder> conc_enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                MCHECK(conc_enc != nil, "concurrent compute encoder");
                ftq_cmd c_conc = ftq_cmd_metal((__bridge void *)cmd, (__bridge void *)conc_enc,
                                               ftq_buf_null(), FTQ_CMD_MTL_CONCURRENT);

                {
                    ftq_linear_op gv_op{};
                    ftq_linear_op_init(&gv_op);
                    gv_op.batch = 1u;
                    gv_op.x_dtype = FTQ_DTYPE_F32;
                    gv_op.y_dtype = FTQ_DTYPE_F32;
                    gv_op.x = ftq_buf_mtl((__bridge void *)bx_c, 0u, bx_c.length);
                    gv_op.y = ftq_buf_mtl((__bridge void *)by_gv, 0u, by_gv.length);
                    MCHECK(ftq_linear(ctx, &c_conc, mt_ce, &gv_op) == FTQ_OK, "conc gemv");

                    ftq_linear_op gm_op{};
                    ftq_linear_op_init(&gm_op);
                    gm_op.batch = cb;
                    gm_op.x_dtype = FTQ_DTYPE_F32;
                    gm_op.y_dtype = FTQ_DTYPE_F32;
                    gm_op.prec_flags = FTQ_PREC_ALLOW_FP16;
                    gm_op.x = ftq_buf_mtl((__bridge void *)bx_c, 0u, bx_c.length);
                    gm_op.y = ftq_buf_mtl((__bridge void *)by_gm, 0u, by_gm.length);
                    MCHECK(ftq_linear(ctx, &c_conc, mt_ce, &gm_op) == FTQ_OK, "conc gemm");
                }

                {
                    ftq_moe_routed_op m1_op{};
                    ftq_moe_routed_op_init(&m1_op);
                    m1_op.n_tokens = 2u;
                    m1_op.top_k = top_k;
                    m1_op.n_x_slots = 1u;
                    m1_op.x_dtype = FTQ_DTYPE_F32;
                    m1_op.y_dtype = FTQ_DTYPE_F32;
                    m1_op.ids = ftq_buf_mtl((__bridge void *)bids_c, 0u, bids_c.length);
                    m1_op.x = ftq_buf_mtl((__bridge void *)bx_c, 0u, bx_c.length);
                    m1_op.y = ftq_buf_mtl((__bridge void *)by_m1, 0u, by_m1.length);
                    MCHECK(ftq_moe_routed(ctx, &c_conc, ftq_proj(tbl_strided, 0u), &m1_op) == FTQ_OK, "conc moe decode");

                    ftq_moe_routed_op mg_op = m1_op;
                    mg_op.prec_flags = FTQ_PREC_ALLOW_FP16;
                    mg_op.n_tokens = cb;
                    mg_op.y = ftq_buf_mtl((__bridge void *)by_mg, 0u, by_mg.length);
                    MCHECK(ftq_moe_routed(ctx, &c_conc, ftq_proj(tbl_strided, 0u), &mg_op) == FTQ_OK, "conc moe grouped");
                }

                [conc_enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "concurrent multi-op cmd completed");

                std::vector<float> cy_gv(MR, 0.0f);
                MCHECK(ftq_gemv_f32(&ce_tv, hx_c.data(), cy_gv.data(), nullptr) == FTQ_OK, "conc gv cpu");
                const float *pgv = (const float *)by_gv.contents;
                const float *pgm = (const float *)by_gm.contents;
                const float *pm1 = (const float *)by_m1.contents;
                const float *pmg = (const float *)by_mg.contents;
                for (uint32_t r = 0; r < MR; ++r) {
                    MCHECK(std::fabs(pgv[r] - cy_gv[r]) <= 1e-3f * (1.0f + std::fabs(cy_gv[r])), "conc gv parity");
                }
                for (uint32_t t = 0; t < cb; ++t) {
                    std::vector<float> cy(MR, 0.0f);
                    MCHECK(ftq_gemv_f32(&ce_tv, hx_c.data() + (size_t)t * MC, cy.data(), nullptr) == FTQ_OK, "conc gm cpu");
                    for (uint32_t r = 0; r < MR; ++r) {
                        MCHECK(std::fabs(pgm[(size_t)t * MR + r] - cy[r]) <= 2e-2f + 5e-2f * std::fabs(cy[r]), "conc gm parity");
                    }
                    int32_t slot0 = hids_c[(size_t)t * top_k];
                    auto stv = slot_tensors[slot0].view();
                    MCHECK(ftq_gemv_f32(&stv, hx_c.data() + (size_t)t * MC, cy.data(), nullptr) == FTQ_OK, "conc moe cpu");
                    for (uint32_t r = 0; r < MR; ++r) {
                        MCHECK(std::fabs(pmg[((size_t)t * top_k) * MR + r] - cy[r]) <= 2e-2f + 5e-2f * std::fabs(cy[r]),
                               "conc grouped moe parity");
                        if (t < 2u) {
                            MCHECK(std::fabs(pm1[((size_t)t * top_k) * MR + r] - cy[r]) <= 1e-3f * (1.0f + std::fabs(cy[r])),
                                   "conc decode moe parity");
                        }
                    }
                }
                ftq_metal_tensor_destroy(mt_ce);
            }

            ftq_metal_moe_table_destroy(tbl_strided);
            ftq_metal_moe_table_destroy(tbl_tight);
        }

        if (ep_run_section15(dev, ctx) != 0) return 1;
        if (ep_run_section16(dev, ctx) != 0) return 1;

        /* Tiny-scale dequant_i8 exact parity (0x0100177d [1.0, 0.5] -> [127, 64]) & fine_delta > 65504 check. */
        {
            const uint32_t Rt = 17u, Ct = 32u;
            ftq_format fmt_t{};
            ftq_format_init(&fmt_t, Rt, Ct, 16u);
            fmt_t.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt_t.lut_kind = FTQ_LUT_FP16_1024;
            fmt_t.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt_t.lut_version = FTQ_LUT_VER_CUSTOM;
            fmt_t.scale_kind = FTQ_SCALE_FP32;

            ftq_buffer_sizes bsz{};
            MCHECK(ftq_encode_sizes(&fmt_t, nullptr, &bsz) == FTQ_OK, "tiny metal dq_i8 sizes");
            std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
            std::vector<uint8_t> clut(bsz.lut_bytes, 0u);
            const uint16_t h1 = f32_to_f16(1.0f), h05 = f32_to_f16(0.5f);
            std::memcpy(clut.data(), &h1, 2u);
            std::memcpy(clut.data() + 2u, &h05, 2u);
            float rs_edge = 0.0f;
            uint32_t rs_bits = 0x0100177du;
            std::memcpy(&rs_edge, &rs_bits, sizeof(float));
            std::vector<float> sc(bsz.scales_bytes / sizeof(float), rs_edge);

            ftq_tensor tv_t{};
            tv_t.fmt = fmt_t;
            tv_t.payload = pay.data();
            tv_t.payload_bytes = pay.size();
            tv_t.scales = sc.data();
            tv_t.scales_bytes = sc.size() * sizeof(float);
            tv_t.lut = clut.data();

            std::vector<int8_t> cq((size_t)Rt * Ct);
            std::vector<float> cs(Rt);
            MCHECK(ftq_dequant_i8(&tv_t, 0, 0, cq.data(), (ptrdiff_t)Ct, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                   "tiny metal dq_i8 cpu ref");
            MCHECK(cq[0] == 127 && cq[1] == 64, "tiny metal dq_i8 cpu ref [127, 64]");

            ftq_metal_tensor *mt_edge = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv_t, &mt_edge) == FTQ_OK, "tiny metal dq_i8 tensor_create");
            id<MTLBuffer> bq = [dev newBufferWithLength:(size_t)Rt * Ct options:MTLResourceStorageModeShared];
            id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)Rt * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_edge, (__bridge void *)cmd,
                                               (__bridge void *)bq, 0u, (ptrdiff_t)Ct,
                                               (__bridge void *)bs, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                   "tiny metal dq_i8 encode");
            [cmd commit];
            [cmd waitUntilCompleted];
            MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "tiny metal dq_i8 completed");
            const int8_t *gq = (const int8_t *)bq.contents;
            const float *gs = (const float *)bs.contents;
            MCHECK(gq[0] == 127 && gq[1] == 64, "tiny metal dq_i8 produces [127, 64]");
            MCHECK(std::memcmp(cq.data(), gq, cq.size()) == 0, "tiny metal dq_i8 matches CPU bit-for-bit");
            MCHECK(std::memcmp(cs.data(), gs, cs.size() * sizeof(float)) == 0, "tiny metal dq_i8 scales match CPU");

            /* Opus B1 regression: tiny rs = 2^-120 with m_raw = 64.0 (exp_sum = -114 >= -115 else branch, -net_shift). */
            {
                const uint16_t h64 = f32_to_f16(64.0f), h32 = f32_to_f16(32.0f);
                std::vector<uint8_t> clut_b1(bsz.lut_bytes, 0u);
                std::memcpy(clut_b1.data(), &h64, 2u);
                std::memcpy(clut_b1.data() + 2u, &h32, 2u);
                std::vector<float> sc_b1(bsz.scales_bytes / sizeof(float), std::ldexp(1.0f, -120));
                ftq_tensor tv_b1 = tv_t;
                tv_b1.scales = sc_b1.data();
                tv_b1.lut = clut_b1.data();
                std::vector<int8_t> cq_b1((size_t)Rt * Ct);
                std::vector<float> cs_b1(Rt);
                MCHECK(ftq_dequant_i8(&tv_b1, 0, 0, cq_b1.data(), (ptrdiff_t)Ct, cs_b1.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                       "opus b1 cpu ref");
                MCHECK(cq_b1[0] == 127 && cq_b1[1] == 64, "opus b1 cpu ref [127, 64]");

                ftq_metal_tensor *mt_b1 = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_b1, &mt_b1) == FTQ_OK, "opus b1 create");
                id<MTLBuffer> bq1 = [dev newBufferWithLength:(size_t)Rt * Ct options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs1 = [dev newBufferWithLength:(size_t)Rt * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd1 = [q commandBuffer];
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_b1, (__bridge void *)cmd1,
                                                   (__bridge void *)bq1, 0u, (ptrdiff_t)Ct,
                                                   (__bridge void *)bs1, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                       "opus b1 encode");
                [cmd1 commit];
                [cmd1 waitUntilCompleted];
                MCHECK(cmd1.status == MTLCommandBufferStatusCompleted, "opus b1 completed");
                const int8_t *gq1 = (const int8_t *)bq1.contents;
                const float *gs1 = (const float *)bs1.contents;
                MCHECK(gq1[0] == 127 && gq1[1] == 64, "opus b1 produces [127, 64] (no 2^128 zeroing)");
                MCHECK(std::memcmp(cq_b1.data(), gq1, cq_b1.size()) == 0, "opus b1 matches CPU bit-for-bit");
                MCHECK(std::memcmp(cs_b1.data(), gs1, cs_b1.size() * sizeof(float)) == 0, "opus b1 scales match CPU");
                ftq_metal_tensor_destroy(mt_b1);
            }

            /* Opus B2 regression: quant_i8_exact_ratio half-way tie-break with |q_lo| < 2^-25 (q_hi=11.5, q_lo=-2.6e-8 -> 11). */
            {
                ftq_format fmt_b2{};
                ftq_format_init(&fmt_b2, Rt, Ct, 28u); /* nc=40, fine_bits=1 */
                fmt_b2.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt_b2.lut_kind = FTQ_LUT_FP16_1024;
                fmt_b2.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt_b2.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt_b2.scale_kind = FTQ_SCALE_FP32;
                uint32_t fd_bits = 0x3f95b7eau;
                std::memcpy(&fmt_b2.fine_delta, &fd_bits, sizeof(float));

                ftq_buffer_sizes bsz_b2{};
                MCHECK(ftq_encode_sizes(&fmt_b2, nullptr, &bsz_b2) == FTQ_OK, "opus b2 sizes");
                std::vector<uint8_t> pay_b2(bsz_b2.payload_bytes, 0u);
                ftq_rate_spec sp28{};
                MCHECK(ftq_rate_info(28u, &sp28) == FTQ_OK, "opus b2 rate28");
                uint16_t fine_bit0 = 0x0001u; /* col 0 gets +0.5*fd -> max m_raw; col 1 gets -0.5*fd -> 11.5 - 2.6e-8 */
                std::memcpy(pay_b2.data() + size_t(sp28.coarse_words) * 4u, &fine_bit0, sizeof(fine_bit0));

                std::vector<uint8_t> clut_b2(bsz_b2.lut_bytes, 0u);
                const uint16_t h4 = f32_to_f16(4.0f);
                std::memcpy(clut_b2.data(), &h4, 2u);
                std::memcpy(clut_b2.data() + 2u, &h1, 2u);
                std::vector<float> sc_b2(bsz_b2.scales_bytes / sizeof(float), std::ldexp(1.0f, -120));

                ftq_tensor tv_b2{};
                tv_b2.fmt = fmt_b2;
                tv_b2.payload = pay_b2.data(); tv_b2.payload_bytes = pay_b2.size();
                tv_b2.scales = sc_b2.data();   tv_b2.scales_bytes = sc_b2.size() * sizeof(float);
                tv_b2.lut = clut_b2.data();

                std::vector<int8_t> cq_b2((size_t)Rt * Ct);
                std::vector<float> cs_b2(Rt);
                MCHECK(ftq_dequant_i8(&tv_b2, 0, 0, cq_b2.data(), (ptrdiff_t)Ct, cs_b2.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                       "opus b2 cpu ref");
                MCHECK(cq_b2[0] == 127 && cq_b2[1] == 11, "opus b2 cpu ref [127, 11]");

                ftq_metal_tensor *mt_b2 = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_b2, &mt_b2) == FTQ_OK, "opus b2 create");
                id<MTLBuffer> bq2 = [dev newBufferWithLength:(size_t)Rt * Ct options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs2 = [dev newBufferWithLength:(size_t)Rt * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd_b2 = [q commandBuffer];
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_b2, (__bridge void *)cmd_b2,
                                                   (__bridge void *)bq2, 0u, (ptrdiff_t)Ct,
                                                   (__bridge void *)bs2, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                       "opus b2 encode");
                [cmd_b2 commit];
                [cmd_b2 waitUntilCompleted];
                MCHECK(cmd_b2.status == MTLCommandBufferStatusCompleted, "opus b2 completed");
                const int8_t *gq2 = (const int8_t *)bq2.contents;
                const float *gs2 = (const float *)bs2.contents;
                MCHECK(gq2[0] == 127 && gq2[1] == 11, "opus b2 tie-break gives [127, 11] (not 12)");
                MCHECK(std::memcmp(cq_b2.data(), gq2, cq_b2.size()) == 0, "opus b2 matches CPU bit-for-bit");
                MCHECK(std::memcmp(cs_b2.data(), gs2, cs_b2.size() * sizeof(float)) == 0, "opus b2 scales match CPU");
                ftq_metal_tensor_destroy(mt_b2);
            }

            /* Subnormal W8A8 product regression: ws = 2^-70 * 64, xs = 2^-70 -> y_ref ~ 2^-140 non-zero. */
            const uint32_t MR2 = 64u, MC2 = 64u, MB2 = 16u;
            ftq_format fmt_sub{};
            ftq_format_init(&fmt_sub, MR2, MC2, 16u);
            fmt_sub.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt_sub.lut_kind = FTQ_LUT_INT8_1024;
            fmt_sub.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt_sub.lut_version = FTQ_LUT_VER_CUSTOM;
            fmt_sub.scale_kind = FTQ_SCALE_FP32;
            ftq_buffer_sizes bsz2{};
            MCHECK(ftq_encode_sizes(&fmt_sub, nullptr, &bsz2) == FTQ_OK, "subnormal w8a8 sizes");
            std::vector<uint8_t> pay2(bsz2.payload_bytes, 0u);
            std::vector<int8_t> ilut2(bsz2.lut_bytes, 0);
            ilut2[0] = 64; ilut2[1] = 0;
            std::vector<float> sc2(bsz2.scales_bytes / sizeof(float), std::ldexp(1.0f, -68));
            ftq_tensor tv2{};
            tv2.fmt = fmt_sub;
            tv2.payload = pay2.data(); tv2.payload_bytes = pay2.size();
            tv2.scales = sc2.data(); tv2.scales_bytes = sc2.size() * sizeof(float);
            tv2.lut = ilut2.data();
            ftq_metal_tensor *mt_sub = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv2, &mt_sub) == FTQ_OK, "subnormal w8a8 tensor_create");
            std::vector<float> hx2((size_t)MB2 * MC2, 0.0f);
            for (uint32_t m = 0; m < MB2; ++m) hx2[(size_t)m * MC2 + 0u] = std::ldexp(1.0f, -68);
            id<MTLBuffer> bx2 = [dev newBufferWithLength:hx2.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by2 = [dev newBufferWithLength:(size_t)MB2 * MR2 * sizeof(float) options:MTLResourceStorageModeShared];
            std::memcpy(bx2.contents, hx2.data(), hx2.size() * sizeof(float));
            id<MTLCommandBuffer> cmd2 = [q commandBuffer];
            MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_sub, (__bridge void *)cmd2, MB2,
                                             (__bridge void *)bx2, 0u, (ptrdiff_t)MC2 * sizeof(float),
                                             (__bridge void *)by2, 0u, (ptrdiff_t)MR2 * sizeof(float),
                                             FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                   "subnormal w8a8 encode");
            [cmd2 commit];
            [cmd2 waitUntilCompleted];
            MCHECK(cmd2.status == MTLCommandBufferStatusCompleted, "subnormal w8a8 completed");
            const float *gy2 = (const float *)by2.contents;
            const float expect_sub = std::ldexp(1.0f, -136);
            const bool has_metal4_tensor =
                [dev supportsFamily:(MTLGPUFamily)1010] && [dev supportsFamily:(MTLGPUFamily)5002];
            if (has_metal4_tensor) {
                MCHECK(std::fabs(gy2[0] - expect_sub) <= 0.1f * expect_sub, "subnormal w8a8 dot non-zero");
            } else {
                MCHECK(std::isfinite(gy2[0]) &&
                           (gy2[0] == 0.0f || std::fabs(gy2[0] - expect_sub) <= 0.1f * expect_sub),
                       "subnormal w8a8 fallback finite or exact");
            }

            /* Reject fine_delta > 65504 in FP16 MMA safety check (falls back to F32 with finite exact output, no half(+Inf)->NaN). */
            ftq_format fmt_fd{};
            ftq_format_init(&fmt_fd, 16u, 32u, 24u);
            fmt_fd.flags = FTQ_FLAG_CUSTOM_LUT;
            fmt_fd.fine_delta = 100000.0f;
            fmt_fd.lut_kind = FTQ_LUT_FP16_1024;
            fmt_fd.lut_id = FTQ_LUT_ID_CUSTOM;
            fmt_fd.lut_version = FTQ_LUT_VER_CUSTOM;
            fmt_fd.scale_kind = FTQ_SCALE_FP32;
            ftq_buffer_sizes bsz3{};
            MCHECK(ftq_encode_sizes(&fmt_fd, nullptr, &bsz3) == FTQ_OK, "fine_delta>65504 sizes");
            std::vector<uint8_t> pay3(bsz3.payload_bytes, 0u);
            std::vector<uint8_t> clut3(bsz3.lut_bytes, 0u);
            std::memcpy(clut3.data(), &h1, 2u);
            std::vector<float> sc3(bsz3.scales_bytes / sizeof(float), 1.0f);
            ftq_tensor tv3{};
            tv3.fmt = fmt_fd;
            tv3.payload = pay3.data(); tv3.payload_bytes = pay3.size();
            tv3.scales = sc3.data(); tv3.scales_bytes = sc3.size() * sizeof(float);
            tv3.lut = clut3.data();
            ftq_metal_tensor *mt_fd = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv3, &mt_fd) == FTQ_OK, "fine_delta>65504 create");
            std::vector<float> hx3(16u * 32u, 0.0f);
            for (uint32_t m = 0; m < 16u; ++m) hx3[(size_t)m * 32u] = 1.0f;
            std::vector<float> cy3(16u, 0.0f);
            MCHECK(ftq_gemv_f32(&tv3, hx3.data(), cy3.data(), nullptr) == FTQ_OK, "fine_delta>65504 cpu ref");
            id<MTLBuffer> bx3 = [dev newBufferWithLength:hx3.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by3 = [dev newBufferWithLength:16u * 16u * sizeof(float) options:MTLResourceStorageModeShared];
            std::memcpy(bx3.contents, hx3.data(), hx3.size() * sizeof(float));
            id<MTLCommandBuffer> cmd3 = [q commandBuffer];
            MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_fd, (__bridge void *)cmd3, 16u,
                                             (__bridge void *)bx3, 0u, (ptrdiff_t)32u * sizeof(float),
                                             (__bridge void *)by3, 0u, (ptrdiff_t)16u * sizeof(float),
                                             FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                   "fine_delta>65504 falls back cleanly");
            [cmd3 commit];
            [cmd3 waitUntilCompleted];
            MCHECK(cmd3.status == MTLCommandBufferStatusCompleted, "fine_delta>65504 completed");
            const float *gy3 = (const float *)by3.contents;
            MCHECK(std::isfinite(gy3[0]) && std::fabs(gy3[0] - cy3[0]) <= 1e-2f * (1.0f + std::fabs(cy3[0])),
                   "fine_delta>65504 avoids FP16 +Inf/NaN");
            ftq_metal_tensor_destroy(mt_fd);
            ftq_metal_tensor_destroy(mt_sub);
            ftq_metal_tensor_destroy(mt_edge);
        }

        /* 17. MoE Shared Hidden-Side Rotation (shared_rot_in/out + FTQ_MOE_KEEP_ROT_OUT) */
        {
            const uint32_t E = 3u, Rm = 128u, Km = 128u;
            const uint16_t q3m = 24u;
            std::vector<ftq::OwnedTensor> shared_slots, unshared_slots;
            ftq::ThreadPool pool(4);
            for (uint32_t e = 0; e < E; ++e) {
                std::vector<float> w((size_t)Rm * Km);
                for (size_t i = 0; i < w.size(); ++i)
                    w[i] = 0.25f * std::sin((float)(i * 11 + e * 37 + 1));
                ftq_encode_opts eo{};
                ftq_encode_opts_init(&eo);
    eo.refine_iters = 1u;
                eo.quality = FTQ_QUALITY_FAST;
                eo.sign_seed = 0x123456789ABCDEF0ULL;
                shared_slots.push_back(ftq::encode_f32(w.data(), Rm, Km, q3m, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo));
                if (e == E - 1u) eo.sign_seed ^= 1u;
                unshared_slots.push_back(ftq::encode_f32(w.data(), Rm, Km, q3m, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo));
            }
            std::vector<id<MTLBuffer>> keep_m;
            ftq_metal_moe_table *tbl_sh = nullptr, *tbl_unsh = nullptr;
            if (ep_make_moe_table(dev, ctx, shared_slots, 0u, keep_m, &tbl_sh) != 0) return 1;
            if (ep_make_moe_table(dev, ctx, unshared_slots, 0u, keep_m, &tbl_unsh) != 0) return 1;

            MCHECK(ftq_metal_moe_table_has_shared_rot_in(tbl_sh) == 1 && ftq_metal_moe_table_has_shared_rot_out(tbl_sh) == 1,
                   "shared MoE table detects shared_rot_in/out");
            MCHECK(ftq_metal_moe_table_has_shared_rot_in(tbl_unsh) == 0 && ftq_metal_moe_table_has_shared_rot_out(tbl_unsh) == 0,
                   "unshared MoE table does not report shared_rot_in/out");
            void *sin_buf = nullptr, *sout_buf = nullptr;
            size_t sin_off = 0u, sout_off = 0u;
            MCHECK(ftq_metal_moe_table_shared_signs_in(tbl_sh, &sin_buf, &sin_off) == FTQ_OK && sin_buf != nullptr,
                   "shared_signs_in");
            MCHECK(ftq_metal_moe_table_shared_signs_out(tbl_sh, &sout_buf, &sout_off) == FTQ_OK && sout_buf != nullptr,
                   "shared_signs_out");

            id<MTLCommandQueue> q = [dev newCommandQueue];
            for (uint32_t T : {1u, 24u}) {
                const uint32_t TOPK = 2u;
                std::vector<int32_t> h_ids((size_t)T * TOPK);
                for (uint32_t t = 0; t < T; ++t) {
                    h_ids[(size_t)t * TOPK + 0u] = (int32_t)(t % E);
                    h_ids[(size_t)t * TOPK + 1u] = (int32_t)((t + 1u) % E);
                }
                std::vector<float> h_x((size_t)T * Km);
                for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.2f * std::cos((float)(i * 5 + 3));

                id<MTLBuffer> bids = [dev newBufferWithLength:h_ids.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bx = [dev newBufferWithLength:h_x.size() * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_norm = [dev newBufferWithLength:(size_t)T * TOPK * Rm * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_keep = [dev newBufferWithLength:(size_t)T * TOPK * Rm * sizeof(float) options:MTLResourceStorageModeShared];
                std::memcpy(bids.contents, h_ids.data(), h_ids.size() * sizeof(int32_t));
                std::memcpy(bx.contents, h_x.data(), h_x.size() * sizeof(float));

                for (uint32_t fl_gemm : {(uint32_t)0u, (uint32_t)FTQ_GEMM_ALLOW_FP16, (uint32_t)FTQ_GEMM_ALLOW_W8A8}) {
                    if (T == 1u && fl_gemm == FTQ_GEMM_ALLOW_W8A8) continue;
                    ftq_moe_gemm_desc d{};
                    d.struct_size = sizeof(d);
                    d.n_tokens = T;
                    d.top_k = TOPK;
                    d.n_x_slots = 1u;
                    d.ids_slot_stride_bytes = sizeof(int32_t);
                    d.ids_token_stride_bytes = TOPK * sizeof(int32_t);
                    d.x_slot_stride_bytes = 0u;
                    d.x_token_stride_bytes = Km * sizeof(float);
                    d.y_slot_stride_bytes = Rm * sizeof(float);
                    d.y_token_stride_bytes = TOPK * Rm * sizeof(float);
                    d.prec_flags = fl_gemm;

                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tbl_sh, (__bridge void *)cmd, &d,
                                                         (__bridge void *)bids, 0u, nullptr, 0u,
                                                         (__bridge void *)bx, 0u, (__bridge void *)by_norm, 0u) == FTQ_OK,
                           "shared rot MoE gemm");
                    d.moe_flags = FTQ_MOE_KEEP_ROT_OUT;
                    MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tbl_sh, (__bridge void *)cmd, &d,
                                                         (__bridge void *)bids, 0u, nullptr, 0u,
                                                         (__bridge void *)bx, 0u, (__bridge void *)by_keep, 0u) == FTQ_OK,
                           "shared rot MoE KEEP_ROT_OUT");
                    MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                              (__bridge void *)by_keep, 0u, T * TOPK, Rm,
                                                              sout_buf, sout_off, 0) == FTQ_OK,
                           "single post-FWHT on KEEP_ROT_OUT");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "shared rot MoE completed");

                    const float tol = (fl_gemm == 0u) ? 2e-3f : 2e-2f;
                    const float *yn = (const float *)by_norm.contents;
                    const float *yk = (const float *)by_keep.contents;
                    for (uint32_t t = 0; t < T; ++t) {
                        for (uint32_t s = 0; s < TOPK; ++s) {
                            uint32_t e = (uint32_t)h_ids[(size_t)t * TOPK + s];
                            auto tv = shared_slots[e].view();
                            std::vector<float> cpu_ref(Rm, 0.0f);
                            MCHECK(ftq_gemv_f32(&tv, h_x.data() + (size_t)t * Km, cpu_ref.data(), nullptr) == FTQ_OK, "cpu ref");
                            const float *gn = yn + ((size_t)t * TOPK + s) * Rm;
                            const float *gk = yk + ((size_t)t * TOPK + s) * Rm;
                            for (uint32_t r = 0; r < Rm; ++r) {
                                MCHECK(std::fabs(gn[r] - cpu_ref[r]) <= tol * (1.0f + std::fabs(cpu_ref[r])),
                                       "shared rot MoE matches CPU ref");
                                MCHECK(std::fabs(gk[r] - gn[r]) <= 2e-3f * (1.0f + std::fabs(gn[r])),
                                       "KEEP_ROT_OUT + single FWHT matches normal MoE");
                            }
                        }
                    }
                }
            }
            ftq_metal_moe_table_destroy(tbl_sh);
            ftq_metal_moe_table_destroy(tbl_unsh);
            std::printf("[PASS] 17. Metal MoE shared hidden-side rotation & KEEP_ROT_OUT verified\n");
        }

        /* 18. Metal Row-Trellis (FTQ_FLAG_ROW_TILE) & ftq_metal_encode_get_rows_f32 */
        {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            ftq::ThreadPool pool(4);
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            const uint32_t Rr = 7u, Cr = 200u;
            std::vector<float> W((size_t)Rr * Cr);
            for (size_t i = 0; i < W.size(); ++i) W[i] = 0.35f * std::sin((float)(i * 17 + 5));

            for (uint32_t fl : {FTQ_FLAG_ROW_TILE, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128}) {
                for (uint16_t q3 : {(uint16_t)9u, (uint16_t)16u, (uint16_t)24u, (uint16_t)32u,
                                    (uint16_t)40u, (uint16_t)48u, (uint16_t)56u, (uint16_t)64u}) {
                    auto enc = ftq::encode_f32(W.data(), Rr, Cr, q3, fl, FTQ_QUALITY_FAST, &pool, &fast_eo);
                    auto tv = enc.view();
                    std::vector<float> cpu_dec((size_t)Rr * Cr);
                    MCHECK(ftq_decode_f32(&tv, 0, 0, cpu_dec.data(), (ptrdiff_t)(Cr * sizeof(float)), 0u, nullptr) == FTQ_OK,
                           "row_tile cpu decode");

                    ftq_metal_tensor *mt = nullptr;
                    MCHECK(ftq_metal_tensor_create(ctx, &tv, &mt) == FTQ_OK, "row_tile metal tensor create");
                    std::vector<float> gpu_dec((size_t)Rr * Cr);
                    MCHECK(ftq_metal_decode_f32(ctx, mt, gpu_dec.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "row_tile metal decode_f32");
                    MCHECK(std::memcmp(cpu_dec.data(), gpu_dec.data(), cpu_dec.size() * sizeof(float)) == 0,
                           "row_tile metal decode_f32 bit-exact with CPU");

                    /* Async decode_f16 + get_rows_f32 (with duplicate/negative/OOB IDs + padded stride) */
                    const int32_t rids[] = {5, 0, -1, 6, 7, 2};
                    const uint32_t n_ids = 6u, dst_cols = Cr + 8u;
                    id<MTLBuffer> bids = [dev newBufferWithLength:sizeof(rids) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bdst = [dev newBufferWithLength:(size_t)n_ids * dst_cols * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bf16 = [dev newBufferWithLength:(size_t)Rr * Cr * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    std::memcpy(bids.contents, rids, sizeof(rids));
                    std::memset(bdst.contents, 0x55, bdst.length);

                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_decode_f16(ctx, mt, (__bridge void *)cmd,
                                                       (__bridge void *)bf16, 0u, (ptrdiff_t)(Cr * sizeof(uint16_t)), 0u) == FTQ_OK,
                           "row_tile metal decode_f16");
                    MCHECK(ftq_metal_encode_get_rows_f32(ctx, mt, (__bridge void *)cmd,
                                                         (__bridge void *)bids, 0u, n_ids,
                                                         (__bridge void *)bdst, 0u, (ptrdiff_t)(dst_cols * sizeof(float))) == FTQ_OK,
                           "row_tile metal get_rows_f32");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "row_tile metal cmd completed");

                    std::vector<uint16_t> cpu_dec16((size_t)Rr * Cr);
                    MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_dec16.data(), (ptrdiff_t)(Cr * sizeof(uint16_t)), 0u, nullptr) == FTQ_OK,
                           "row_tile cpu decode_f16");
                    MCHECK(std::memcmp(cpu_dec16.data(), bf16.contents, cpu_dec16.size() * sizeof(uint16_t)) == 0,
                           "row_tile metal decode_f16 matches CPU");

                    const float *gr = (const float *)bdst.contents;
                    for (uint32_t k = 0; k < n_ids; ++k) {
                        const float *rowp = gr + (size_t)k * dst_cols;
                        if (rids[k] < 0 || rids[k] >= (int32_t)Rr) {
                            for (uint32_t c = 0; c < Cr; ++c) MCHECK(rowp[c] == 0.0f, "metal get_rows zeros OOB/negative id");
                        } else {
                            MCHECK(std::memcmp(rowp, &cpu_dec[(size_t)rids[k] * Cr], Cr * sizeof(float)) == 0,
                                   "metal get_rows_f32 matches CPU decode");
                        }
                    }

                    /* Unsupported ops reject ROW_TILE and STRICT_OOB */
                    id<MTLBuffer> bdum = [dev newBufferWithLength:4096u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bstat = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cmd_bad = [q commandBuffer];
                    {
                        ftq_get_rows_op strict_op{};
                        ftq_get_rows_op_init(&strict_op);
                        strict_op.n_rows = n_ids;
                        strict_op.dst_dtype = FTQ_DTYPE_F32;
                        strict_op.flags = FTQ_GET_ROWS_STRICT_OOB;
                        strict_op.row_ids = ftq_buf_mtl((__bridge void *)bids, 0u, bids.length);
                        strict_op.dst = ftq_buf_mtl((__bridge void *)bdst, 0u, bdst.length);
                        strict_op.status = ftq_buf_mtl((__bridge void *)bstat, 0u, bstat.length);
                        strict_op.dst_row_stride_bytes = uint64_t(dst_cols) * sizeof(float);
                        ftq_cmd cmd_strict = ftq_cmd_metal((__bridge void *)cmd_bad, nullptr, ftq_buf_null(), 0u);
                        MCHECK(ftq_get_rows(ctx, &cmd_strict, mt, &strict_op) == FTQ_ERROR_UNSUPPORTED,
                               "metal get_rows rejects FTQ_GET_ROWS_STRICT_OOB");
                    }
                    MCHECK(ftq_metal_encode_dequant_i8(ctx, mt, (__bridge void *)cmd_bad, (__bridge void *)bdum, 0u, (ptrdiff_t)Cr,
                                                       (__bridge void *)bdum, 0u, 0u) == FTQ_ERROR_UNSUPPORTED,
                           "metal dequant_i8 rejects ROW_TILE");
                    ftq_metal_tensor_destroy(mt);
                }
            }

            if (int rc = ep_run_section18b(dev, ctx)) return rc;

            /* 16x16 non-ROT_OUT_128 also works via ftq_metal_encode_get_rows_f32 */
            std::vector<float> W16(19u * 135u);
            for (size_t i = 0; i < W16.size(); ++i) W16[i] = 0.25f * std::cos((float)(i * 7 + 1));
            auto enc16 = ftq::encode_f32(W16.data(), 19u, 135u, 24u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &fast_eo);
            auto tv16 = enc16.view();
            ftq_metal_tensor *mt16 = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv16, &mt16) == FTQ_OK, "16x16 get_rows create");
            const int32_t ids16[] = {18, 0, -1, 19, 4};
            std::vector<float> cpu_dec16(19u * 135u);
            MCHECK(ftq_decode_f32(&tv16, 0, 0, cpu_dec16.data(), (ptrdiff_t)(135u * sizeof(float)), 0u, nullptr) == FTQ_OK,
                   "16x16 get_rows cpu ref");
            id<MTLBuffer> bids16 = [dev newBufferWithLength:sizeof(ids16) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bdst16 = [dev newBufferWithLength:5u * 135u * sizeof(float) options:MTLResourceStorageModeShared];
            std::memcpy(bids16.contents, ids16, sizeof(ids16));
            id<MTLCommandBuffer> cmd16 = [q commandBuffer];
            MCHECK(ftq_metal_encode_get_rows_f32(ctx, mt16, (__bridge void *)cmd16, (__bridge void *)bids16, 0u, 5u,
                                                 (__bridge void *)bdst16, 0u, (ptrdiff_t)(135u * sizeof(float))) == FTQ_OK,
                   "metal 16x16 get_rows_f32");
            [cmd16 commit];
            [cmd16 waitUntilCompleted];
            MCHECK(cmd16.status == MTLCommandBufferStatusCompleted, "metal 16x16 get_rows completed");
            const float *gr16 = (const float *)bdst16.contents;
            for (uint32_t k = 0; k < 5u; ++k) {
                if (ids16[k] < 0 || ids16[k] >= 19) {
                    for (uint32_t c = 0; c < 135u; ++c) MCHECK(gr16[k * 135u + c] == 0.0f, "metal 16x16 get_rows OOB zero");
                } else {
                    MCHECK(std::memcmp(gr16 + (size_t)k * 135u, &cpu_dec16[(size_t)ids16[k] * 135u], 135u * sizeof(float)) == 0,
                           "metal 16x16 get_rows matches CPU");
                }
            }
            ftq_metal_tensor_destroy(mt16);
            std::printf("[PASS] 18. Metal row-trellis (FTQ_FLAG_ROW_TILE) & ftq_metal_encode_get_rows_f32 verified\n");
        }

        /* 19. v2 Metal bounds & command-buffer contract regression checks */
        {
            std::vector<float> Wv(16u * 32u, 0.25f);
            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            auto encv = ftq::encode_f32(Wv.data(), 16u, 32u, 16u, 0u, FTQ_QUALITY_FAST, &pool, &fast_eo);
            auto tvv = encv.view();
            ftq_weight *wv = nullptr;
            ftq_weight_bind_desc bdv{};
            ftq_weight_bind_desc_init(&bdv);
            bdv.flags = FTQ_BIND_FROM_HOST_TENSOR;
            bdv.host_tensor = &tvv;
            MCHECK(ftq_weight_bind(ctx, &bdv, &wv) == FTQ_OK && wv != nullptr, "bind v2 metal weight");

            id<MTLBuffer> bx = [dev newBufferWithLength:4096u options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:4096u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bids = [dev newBufferWithLength:4096u options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb_ret = [q commandBuffer];
            ftq_cmd cmd_ret = ftq_cmd_metal((__bridge void *)cb_ret, nullptr, ftq_buf_null(), 0u);

            ftq_linear_op lop{};
            ftq_linear_op_init(&lop);
            lop.batch = 1u;
            lop.x = ftq_buf_mtl((__bridge void *)bx, 0u, 16u);
            lop.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
            MCHECK(ftq_linear(ctx, &cmd_ret, wv, &lop) == FTQ_ERROR_BUFFER_TOO_SMALL,
                   "metal linear enforces logical x ftq_buf.size");

            ftq_get_rows_op gr{};
            ftq_get_rows_op_init(&gr);
            gr.n_rows = 2u;
            gr.row_ids = ftq_buf_mtl((__bridge void *)bids, 0u, 4u);
            gr.dst = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
            MCHECK(ftq_get_rows(ctx, &cmd_ret, wv, &gr) == FTQ_ERROR_BUFFER_TOO_SMALL,
                   "metal get_rows enforces logical row_ids ftq_buf.size");

            ftq_decode_op dec{};
            ftq_decode_op_init(&dec);
            dec.domain = FTQ_DOMAIN_LOGICAL;
            dec.dst_dtype = FTQ_DTYPE_F32;
            dec.dst = ftq_buf_mtl((__bridge void *)by, 0u, 16u);
            MCHECK(ftq_decode(ctx, &cmd_ret, wv, &dec) == FTQ_ERROR_BUFFER_TOO_SMALL,
                   "metal decode enforces logical dst ftq_buf.size");

            id<MTLCommandBuffer> cb_unret = [q commandBufferWithUnretainedReferences];
            ftq_cmd cmd_unret = ftq_cmd_metal((__bridge void *)cb_unret, nullptr, ftq_buf_null(), 0u);
            lop.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
            MCHECK(ftq_linear(ctx, &cmd_unret, wv, &lop) == FTQ_ERROR_INVALID_ARG,
                   "metal rejects unretained commandBuffer");

            ftq_moe_part_desc pd{};
            ftq_moe_part_desc_init(&pd);
            uint64_t blob_sz = 0u, blob_wr = 0u;
            MCHECK(ftq_blob_size(&tvv, &blob_sz) == FTQ_OK && blob_sz > 0u, "v2 blob size");
            std::vector<uint8_t> v2_blob((size_t)blob_sz);
            MCHECK(ftq_blob_write(&tvv, v2_blob.data(), blob_sz, &blob_wr) == FTQ_OK, "v2 blob write");
            MCHECK(ftq_moe_class_desc_from_header(v2_blob.data(), &pd.cls) == FTQ_OK, "v2 cls from header");
            id<MTLBuffer> bblob = [dev newBufferWithBytes:v2_blob.data()
                                                 length:v2_blob.size()
                                                options:MTLResourceStorageModeShared];
            pd.base = ftq_buf_mtl((__bridge void *)bblob, 0u, bblob.length);
            ftq_moe_table_desc td{};
            ftq_moe_table_desc_init(&td);
            td.mode = FTQ_MOE_TABLE_STATIC;
            td.n_slots = 1u;
            td.n_parts = 1u;
            td.parts = &pd;
            ftq_moe_table *mtbl = nullptr;
            MCHECK(ftq_moe_table_create(ctx, &td, &mtbl) == FTQ_OK && mtbl != nullptr, "metal static moe table");

            ftq_moe_routed_op mop{};
            ftq_moe_routed_op_init(&mop);
            mop.n_tokens = 1u;
            mop.top_k = 1u;
            mop.n_x_slots = 1u;
            mop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
            mop.y_slot_stride_bytes = 64u;
            mop.ids = ftq_buf_mtl((__bridge void *)bids, 0u, bids.length);
            mop.x = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
            mop.y = ftq_buf_mtl((__bridge void *)by, 0u, by.length);
            mop.probs = ftq_buf_mtl((__bridge void *)bx, 0u, bx.length);
            MCHECK(ftq_moe_routed(ctx, &cmd_ret, ftq_proj(mtbl, 0u), &mop) == FTQ_ERROR_INVALID_ARG,
                   "metal weighted_reduce rejects non-zero y_slot_stride_bytes");

            ftq_moe_table_destroy(mtbl);
            ftq_weight_destroy(wv);
            std::printf("[PASS] 19. Metal v2 buffer bounds, WR stride & retained cmd validation verified\n");
        }

        /* 20. Safetensors 16 KiB header mmap + zero-copy FTQ_BIND_FROM_SECTIONS & host nocopy */
        {
            const long ps_raw = ::sysconf(_SC_PAGESIZE);
            MCHECK(ps_raw > 0 && (ps_raw & (ps_raw - 1L)) == 0L, "valid OS page size");
            const size_t page_sz = (size_t)ps_raw;

            const ftq_encode_opts fast_eo = fast_metal_encode_opts();
            const uint32_t R = 32u, C = 128u;
            std::vector<float> W_up(R * C), W_gate(R * C), W_rt(7u * 128u), x_vec(4u * C);
            for (size_t i = 0; i < W_up.size(); ++i) {
                W_up[i] = 0.3f * std::sin((float)(i * 3 + 1));
                W_gate[i] = 0.25f * std::cos((float)(i * 5 + 2));
            }
            for (size_t i = 0; i < W_rt.size(); ++i) W_rt[i] = 0.4f * std::sin((float)(i * 7 + 3));
            for (size_t i = 0; i < x_vec.size(); ++i) x_vec[i] = 0.2f * std::cos((float)(i * 11 + 1));

            ftq_encode_opts shared_eo = fast_eo;
            shared_eo.sign_seed = 0xCAFEBABE12345678ull;
            auto enc_up = ftq::encode_f32(W_up.data(), R, C, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &shared_eo);
            auto enc_gate = ftq::encode_f32(W_gate.data(), R, C, 24u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &shared_eo);
            auto enc_rt = ftq::encode_f32(W_rt.data(), 7u, 128u, 16u, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128,
                                          FTQ_QUALITY_FAST, &pool, &shared_eo);
            MCHECK(enc_up.signs_in == enc_gate.signs_in, "shared signs_in match");

            /* Also build an odd-tail MXFP4 pass-through tensor (3 x 34 -> payload 51 B, scales 6 B) + FP8 F16-scale tensor */
            ftq_format fmt_mx{}, fmt_fp8{};
            ftq_format_init_mxfp4(&fmt_mx, 3u, 34u);
            std::vector<uint8_t> mx_pl(3u * 17u, 0x27u); /* +6.0, +1.0 */
            std::vector<uint8_t> mx_sc(3u * 2u, 127u);   /* 1.0 */
            ftq_format_init_fp8(&fmt_fp8, 4u, 32u, FTQ_SCALE_FP16, 1u, 0u);
            std::vector<uint8_t> fp8_pl(4u * 32u, 0x38u); /* 1.0 */
            std::vector<uint16_t> fp8_sc(4u, 0x4000u);    /* 2.0h */

            /* Assemble a synthetic 16 KiB-header Safetensors-style shard on disk (unaligned odd EOF, NO tail padding!):
             *   [0 .. 16384): 8-byte hdr_len + space-padded JSON header
             *   [16384 .. ):  4B-aligned payloads -> 2B-aligned F16 scales -> 1B shared signs & MXFP4 odd tail (51 B) */
            const size_t kHdrTotal = std::max<size_t>(16384u, page_sz);
            std::vector<uint8_t> shard(kHdrTotal, 0x20u);
            const uint64_t hdr_len_le = (uint64_t)(kHdrTotal - 8u);
            std::memcpy(shard.data(), &hdr_len_le, 8u);
            shard[8] = '{';
            shard[9] = '}';

            auto append_bytes = [&](const void *src, size_t len) -> size_t {
                const size_t off = shard.size();
                const auto *p = static_cast<const uint8_t *>(src);
                shard.insert(shard.end(), p, p + len);
                return off;
            };
            const size_t off_up_pl   = append_bytes(enc_up.payload.data(), enc_up.payload.size());
            const size_t off_gate_pl = append_bytes(enc_gate.payload.data(), enc_gate.payload.size());
            const size_t off_rt_pl   = append_bytes(enc_rt.payload.data(), enc_rt.payload.size());
            MCHECK((off_up_pl & 3u) == 0u && (off_gate_pl & 3u) == 0u && (off_rt_pl & 3u) == 0u, "4B payload offsets");

            const size_t off_up_sc   = append_bytes(enc_up.scales.data(), enc_up.scales.size());
            const size_t off_gate_sc = append_bytes(enc_gate.scales.data(), enc_gate.scales.size());
            const size_t off_rt_sc   = append_bytes(enc_rt.scales.data(), enc_rt.scales.size());
            const size_t off_fp8_sc  = append_bytes(fp8_sc.data(), fp8_sc.size() * sizeof(uint16_t));
            MCHECK((off_fp8_sc & 1u) == 0u, "2B FP16 scale offset");

            /* Shared signs + 1B payloads placed in 1B bucket (including odd offsets!) */
            const size_t off_fp8_pl     = append_bytes(fp8_pl.data(), fp8_pl.size());
            const size_t off_mx_pl      = append_bytes(mx_pl.data(), mx_pl.size()); /* 51 B odd! */
            const size_t off_mx_sc      = append_bytes(mx_sc.data(), mx_sc.size()); /* odd offset! */
            const size_t off_sh_sin     = append_bytes(enc_up.signs_in.data(), enc_up.signs_in.size()); /* odd offset! */
            const size_t off_up_sout    = append_bytes(enc_up.signs_out.data(), enc_up.signs_out.size());
            const size_t off_gate_sout  = append_bytes(enc_gate.signs_out.data(), enc_gate.signs_out.size());
            const size_t off_rt_sin     = append_bytes(enc_rt.signs_in.data(), enc_rt.signs_in.size());
            MCHECK((off_sh_sin & 1u) == 1u && (shard.size() % page_sz) != 0u, "odd sign offset & unpadded EOF");

            /* 20a. Direct shared MTLBuffer FTQ_BIND_FROM_SECTIONS zero-copy vs FTQ_BIND_COPY check */
            id<MTLBuffer> mem_shard = [dev newBufferWithBytes:shard.data()
                                                       length:shard.size()
                                                      options:MTLResourceStorageModeShared];
            MCHECK(mem_shard != nil, "alloc mem_shard");
            ftq_sections sec_up{};
            ftq_sections_init(&sec_up);
            sec_up.payload   = ftq_buf_mtl((__bridge void *)mem_shard, off_up_pl, enc_up.payload.size());
            sec_up.scales    = ftq_buf_mtl((__bridge void *)mem_shard, off_up_sc, enc_up.scales.size());
            sec_up.signs_in  = ftq_buf_mtl((__bridge void *)mem_shard, off_sh_sin, enc_up.signs_in.size());
            sec_up.signs_out = ftq_buf_mtl((__bridge void *)mem_shard, off_up_sout, enc_up.signs_out.size());

            ftq_weight_bind_desc bsec_zc{};
            ftq_weight_bind_desc_init(&bsec_zc);
            bsec_zc.flags = FTQ_BIND_FROM_SECTIONS;
            bsec_zc.fmt = &enc_up.fmt;
            bsec_zc.sections = &sec_up;
            ftq_weight *w_up_zc = nullptr;
            MCHECK(ftq_weight_bind(ctx, &bsec_zc, &w_up_zc) == FTQ_OK && w_up_zc != nullptr,
                   "FTQ_BIND_FROM_SECTIONS zero-copy bind");

            ftq_weight_info wi_zc{};
            ftq_weight_info_init(&wi_zc);
            MCHECK(ftq_weight_get_info(w_up_zc, &wi_zc) == FTQ_OK, "get_info zero-copy");
            MCHECK(wi_zc.signs_in.handle == (uint64_t)(uintptr_t)(__bridge void *)mem_shard &&
                   wi_zc.signs_in.offset == off_sh_sin,
                   "FTQ_BIND_FROM_SECTIONS (!COPY) retains caller signs_in MTLBuffer + exact odd offset");
            MCHECK(wi_zc.signs_out.handle == (uint64_t)(uintptr_t)(__bridge void *)mem_shard &&
                   wi_zc.signs_out.offset == off_up_sout,
                   "FTQ_BIND_FROM_SECTIONS (!COPY) retains caller signs_out MTLBuffer + offset");

            ftq_weight_bind_desc bsec_cp = bsec_zc;
            bsec_cp.flags = FTQ_BIND_FROM_SECTIONS | FTQ_BIND_COPY;
            ftq_weight *w_up_cp = nullptr;
            MCHECK(ftq_weight_bind(ctx, &bsec_cp, &w_up_cp) == FTQ_OK && w_up_cp != nullptr,
                   "FTQ_BIND_FROM_SECTIONS | FTQ_BIND_COPY bind");
            ftq_weight_info wi_cp{};
            ftq_weight_info_init(&wi_cp);
            MCHECK(ftq_weight_get_info(w_up_cp, &wi_cp) == FTQ_OK, "get_info copy");
            MCHECK(wi_cp.signs_in.handle != (uint64_t)(uintptr_t)(__bridge void *)mem_shard &&
                   wi_cp.signs_in.offset == 0u,
                   "FTQ_BIND_FROM_SECTIONS | FTQ_BIND_COPY allocates independent MTLBuffer");

            /* Mutate backing mem_shard payload after binding to prove w_up_zc reads mem_shard zero-copy while w_up_cp is isolated */
            std::vector<float> dec_before(R * C), dec_zc_mut(R * C), dec_cp_mut(R * C);
            MCHECK(ftq_metal_decode_f32(ctx, w_up_zc, dec_before.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "decode before mut");
            uint8_t *mut_pl = static_cast<uint8_t *>(mem_shard.contents) + off_up_pl;
            for (size_t k = 0; k < 64u && k < enc_up.payload.size(); ++k) mut_pl[k] ^= 0xFFu;
            MCHECK(ftq_metal_decode_f32(ctx, w_up_zc, dec_zc_mut.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "decode zc after mut");
            MCHECK(ftq_metal_decode_f32(ctx, w_up_cp, dec_cp_mut.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "decode cp after mut");
            MCHECK(std::memcmp(dec_before.data(), dec_cp_mut.data(), R * C * sizeof(float)) == 0,
                   "FTQ_BIND_COPY isolated from source MTLBuffer mutation");
            MCHECK(std::memcmp(dec_before.data(), dec_zc_mut.data(), R * C * sizeof(float)) != 0,
                   "FTQ_BIND_FROM_SECTIONS (!COPY) reads payload zero-copy from caller MTLBuffer");
            ftq_weight_destroy(w_up_zc);
            ftq_weight_destroy(w_up_cp);

            /* Misaligned trellis payload offset (mod 4 != 0) & misaligned FP16 PT scales offset (mod 2 != 0) rejected */
            ftq_sections sec_bad_pl = sec_up;
            sec_bad_pl.payload = ftq_buf_mtl((__bridge void *)mem_shard, off_up_pl + 2u, enc_up.payload.size());
            ftq_weight_bind_desc bbad = bsec_zc;
            bbad.sections = &sec_bad_pl;
            ftq_weight *w_bad = nullptr;
            MCHECK(ftq_weight_bind(ctx, &bbad, &w_bad) == FTQ_ERROR_BAD_ALIGNMENT && w_bad == nullptr,
                   "misaligned trellis payload offset rejected");

            ftq_sections sec_bad_pt{};
            ftq_sections_init(&sec_bad_pt);
            sec_bad_pt.payload = ftq_buf_mtl((__bridge void *)mem_shard, off_fp8_pl, fp8_pl.size());
            sec_bad_pt.scales  = ftq_buf_mtl((__bridge void *)mem_shard, off_fp8_sc + 1u, fp8_sc.size() * sizeof(uint16_t));
            bbad.fmt = &fmt_fp8;
            bbad.sections = &sec_bad_pt;
            MCHECK(ftq_weight_bind(ctx, &bbad, &w_bad) == FTQ_ERROR_BAD_ALIGNMENT && w_bad == nullptr,
                   "misaligned FP16 passthrough scales offset rejected");

            /* 20b. Write unpadded shard file to disk and test ftq_metal_buffer_from_mmap_file (offset=0 & offset=kHdrTotal) */
            char tmp_tmpl[] = "/tmp/ftq_metal_st_mmap_XXXXXX";
            const int tfd = ::mkstemp(tmp_tmpl);
            MCHECK(tfd >= 0, "mkstemp shard");
            size_t wr_off = 0u;
            while (wr_off < shard.size()) {
                ssize_t nw = ::write(tfd, shard.data() + wr_off, shard.size() - wr_off);
                if (nw <= 0) { ::close(tfd); ::unlink(tmp_tmpl); MCHECK(false, "write shard"); }
                wr_off += (size_t)nw;
            }
            ::close(tfd);

            void *bad_mmap_buf = nullptr;
            uint64_t bad_mapped = 99u;
            MCHECK(ftq_metal_buffer_from_mmap_file(ctx, tmp_tmpl, 16u, 0u, &bad_mmap_buf, &bad_mapped) == FTQ_ERROR_BAD_ALIGNMENT &&
                   bad_mmap_buf == nullptr && bad_mapped == 0u,
                   "unaligned file_offset rejected by ftq_metal_buffer_from_mmap_file");
            MCHECK(ftq_metal_buffer_from_mmap_file(ctx, tmp_tmpl, 0u, shard.size() + 1u, &bad_mmap_buf, nullptr) == FTQ_ERROR_BUFFER_TOO_SMALL &&
                   bad_mmap_buf == nullptr,
                   "out-of-range length rejected by ftq_metal_buffer_from_mmap_file");

            /* Map ONLY the data section starting at page-aligned file_offset = kHdrTotal (16 KiB)! */
            void *data_mtl_buf = nullptr;
            uint64_t mapped_bytes = 0u;
            const uint64_t expected_data_bytes = shard.size() - kHdrTotal;
            ftq_status mst = ftq_metal_buffer_from_mmap_file(ctx, tmp_tmpl, (uint64_t)kHdrTotal, 0u,
                                                             &data_mtl_buf, &mapped_bytes);
            ::unlink(tmp_tmpl);
            MCHECK(mst == FTQ_OK && data_mtl_buf != nullptr && mapped_bytes == expected_data_bytes,
                   "ftq_metal_buffer_from_mmap_file at 16 KiB data_base succeeded with exact unpadded byte count");
            id<MTLBuffer> dbuf_obj = (__bridge id<MTLBuffer>)data_mtl_buf;
            MCHECK((dbuf_obj.length % page_sz) == 0u && dbuf_obj.length >= expected_data_bytes,
                   "mmap MTLBuffer length rounded up to VM page multiple");

            auto data_slice = [&](size_t file_off, size_t len) -> ftq_buf {
                return ftq_buf_mtl(data_mtl_buf, file_off - kHdrTotal, len);
            };
            ftq_sections dsec_up{}, dsec_gate{}, dsec_rt{}, dsec_mx{}, dsec_fp8{};
            ftq_sections_init(&dsec_up);
            dsec_up.payload   = data_slice(off_up_pl, enc_up.payload.size());
            dsec_up.scales    = data_slice(off_up_sc, enc_up.scales.size());
            dsec_up.signs_in  = data_slice(off_sh_sin, enc_up.signs_in.size());
            dsec_up.signs_out = data_slice(off_up_sout, enc_up.signs_out.size());

            ftq_sections_init(&dsec_gate);
            dsec_gate.payload   = data_slice(off_gate_pl, enc_gate.payload.size());
            dsec_gate.scales    = data_slice(off_gate_sc, enc_gate.scales.size());
            dsec_gate.signs_in  = data_slice(off_sh_sin, enc_gate.signs_in.size()); /* shared key! */
            dsec_gate.signs_out = data_slice(off_gate_sout, enc_gate.signs_out.size());

            ftq_sections_init(&dsec_rt);
            dsec_rt.payload  = data_slice(off_rt_pl, enc_rt.payload.size());
            dsec_rt.scales   = data_slice(off_rt_sc, enc_rt.scales.size());
            dsec_rt.signs_in = data_slice(off_rt_sin, enc_rt.signs_in.size());

            ftq_sections_init(&dsec_mx);
            dsec_mx.payload = data_slice(off_mx_pl, mx_pl.size());
            dsec_mx.scales  = data_slice(off_mx_sc, mx_sc.size());

            ftq_sections_init(&dsec_fp8);
            dsec_fp8.payload = data_slice(off_fp8_pl, fp8_pl.size());
            dsec_fp8.scales  = data_slice(off_fp8_sc, fp8_sc.size() * sizeof(uint16_t));

            auto bind_zc = [&](const ftq_format &f, const ftq_sections &s, ftq_weight **out_w) -> ftq_status {
                ftq_weight_bind_desc d{};
                ftq_weight_bind_desc_init(&d);
                d.flags = FTQ_BIND_FROM_SECTIONS;
                d.fmt = &f;
                d.sections = &s;
                return ftq_weight_bind(ctx, &d, out_w);
            };
            ftq_weight *mw_up = nullptr, *mw_gate = nullptr, *mw_rt = nullptr, *mw_mx = nullptr, *mw_fp8 = nullptr;
            MCHECK(bind_zc(enc_up.fmt, dsec_up, &mw_up) == FTQ_OK, "bind mmap up");
            MCHECK(bind_zc(enc_gate.fmt, dsec_gate, &mw_gate) == FTQ_OK, "bind mmap gate");
            MCHECK(bind_zc(enc_rt.fmt, dsec_rt, &mw_rt) == FTQ_OK, "bind mmap row_tile");
            MCHECK(bind_zc(fmt_mx, dsec_mx, &mw_mx) == FTQ_OK, "bind mmap mxfp4");
            MCHECK(bind_zc(fmt_fp8, dsec_fp8, &mw_fp8) == FTQ_OK, "bind mmap fp8");

            /* Release our +1 caller handle BEFORE GPU compute to verify ARC keeps mmap alive through ftq_weight handles! */
            dbuf_obj = nil;
            ftq_metal_buffer_release(data_mtl_buf);
            data_mtl_buf = nullptr;

            /* Verify dual-SwiGLU fused epilogue (exercising shared signs_in pointer+offset equality fast path!),
             * row_tile get_rows, and MXFP4/FP8 decode against CPU reference */
            ftq_epilogue ep_dual{};
            ftq_epilogue_init(&ep_dual);
            ep_dual.glu_op = FTQ_GLU_SWIGLU;
            ep_dual.w_gate = mw_gate;

            auto tv_up = enc_up.view(), tv_gate = enc_gate.view(), tv_rt = enc_rt.view();
            ftq_epilogue cpu_ep = ep_dual;
            cpu_ep.w_gate = nullptr;
            std::vector<float> cpu_y(4u * R), gpu_y(4u * R);
            MCHECK(ftq_gemm_f32_with_epilogue(&tv_up, &tv_gate, 4u, x_vec.data(), C * sizeof(float),
                                              nullptr, nullptr, &cpu_ep,
                                              cpu_y.data(), R * sizeof(float), nullptr) == FTQ_OK,
                   "cpu dual swiglu ref");
            id<MTLBuffer> bx = [dev newBufferWithBytes:x_vec.data() length:x_vec.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:gpu_y.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MCHECK(ftq_metal_encode_gemm_f32_with_epilogue(ctx, mw_up, mw_gate, (__bridge void *)cb, 4u,
                                                           (__bridge void *)bx, 0u, C * sizeof(float),
                                                           nullptr, 0u, nullptr, 0u, &ep_dual,
                                                           (__bridge void *)by, 0u, R * sizeof(float), 0u) == FTQ_OK,
                   "metal mmap dual swiglu encode");
            [cb commit];
            [cb waitUntilCompleted];
            MCHECK(cb.status == MTLCommandBufferStatusCompleted, "metal mmap dual swiglu complete");
            std::memcpy(gpu_y.data(), by.contents, gpu_y.size() * sizeof(float));
            for (size_t i = 0; i < gpu_y.size(); ++i) {
                MCHECK(std::fabs(gpu_y[i] - cpu_y[i]) < 1e-4f, "mmap dual swiglu parity");
            }

            const int32_t rids[3] = {5, 0, 6};
            std::vector<float> rt_all(7u * 128u), rt_gpu(3u * 128u);
            MCHECK(ftq_decode_f32(&tv_rt, 0u, 0u, rt_all.data(), 128 * (ptrdiff_t)sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rt decode");
            id<MTLBuffer> bids = [dev newBufferWithBytes:rids length:sizeof(rids) options:MTLResourceStorageModeShared];
            id<MTLBuffer> brt_dst = [dev newBufferWithLength:rt_gpu.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            MCHECK(ftq_metal_encode_get_rows_f32(ctx, mw_rt, (__bridge void *)cb2,
                                                 (__bridge void *)bids, 0u, 3u,
                                                 (__bridge void *)brt_dst, 0u, 128 * sizeof(float)) == FTQ_OK,
                   "metal mmap row_tile get_rows");
            [cb2 commit];
            [cb2 waitUntilCompleted];
            MCHECK(cb2.status == MTLCommandBufferStatusCompleted, "metal mmap row_tile complete");
            std::memcpy(rt_gpu.data(), brt_dst.contents, rt_gpu.size() * sizeof(float));
            for (size_t k = 0; k < 3u; ++k) {
                MCHECK(std::memcmp(&rt_gpu[k * 128u], &rt_all[(size_t)rids[k] * 128u], 128u * sizeof(float)) == 0,
                       "mmap row_tile get_rows exact");
            }

            std::vector<float> mx_dec(3u * 34u), fp8_dec(4u * 32u);
            MCHECK(ftq_metal_decode_f32(ctx, mw_mx, mx_dec.data(), 0u) == FTQ_OK, "mmap mxfp4 decode");
            MCHECK(ftq_metal_decode_f32(ctx, mw_fp8, fp8_dec.data(), 0u) == FTQ_OK, "mmap fp8 decode");
            MCHECK(mx_dec[0] == 6.0f && mx_dec[1] == 1.0f && fp8_dec[0] == 2.0f, "mmap passthrough exact values");

            ftq_weight_destroy(mw_up);
            ftq_weight_destroy(mw_gate);
            ftq_weight_destroy(mw_rt);
            ftq_weight_destroy(mw_mx);
            ftq_weight_destroy(mw_fp8);

            /* 20c. ftq_metal_buffer_from_host_nocopy page alignment & custom deallocator lifecycle */
            void *vm_reg = ::mmap(nullptr, page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            MCHECK(vm_reg != MAP_FAILED && vm_reg != nullptr, "anon mmap page");
            std::memcpy(vm_reg, enc_up.payload.data(), std::min(page_sz, enc_up.payload.size()));
            std::atomic<int> dealloc_hits{0};
            auto host_dealloc = [](void *p, uint64_t bytes, void *user) {
                static_cast<std::atomic<int> *>(user)->fetch_add(1, std::memory_order_relaxed);
                ::munmap(p, (size_t)bytes);
            };
            void *bad_hc = nullptr;
            MCHECK(ftq_metal_buffer_from_host_nocopy(ctx, static_cast<uint8_t *>(vm_reg) + 16u, page_sz,
                                                     host_dealloc, &dealloc_hits, &bad_hc) == FTQ_ERROR_BAD_ALIGNMENT &&
                   bad_hc == nullptr && dealloc_hits.load() == 0,
                   "unaligned ptr rejected without invoking deallocator");
            MCHECK(ftq_metal_buffer_from_host_nocopy(ctx, vm_reg, page_sz - 16u,
                                                     host_dealloc, &dealloc_hits, &bad_hc) == FTQ_ERROR_BAD_ALIGNMENT &&
                   bad_hc == nullptr && dealloc_hits.load() == 0,
                   "unaligned len rejected without invoking deallocator");

            void *hc_buf = nullptr;
            MCHECK(ftq_metal_buffer_from_host_nocopy(ctx, vm_reg, page_sz, host_dealloc, &dealloc_hits, &hc_buf) == FTQ_OK &&
                   hc_buf != nullptr,
                   "ftq_metal_buffer_from_host_nocopy succeeded");
            {
                @autoreleasepool {
                    id<MTLBuffer> hc_obj = (__bridge id<MTLBuffer>)hc_buf;
                    MCHECK(hc_obj.contents == vm_reg, "host_nocopy shares exact VM address");
                }
            }
            @autoreleasepool {
                ftq_metal_buffer_release(hc_buf);
                hc_buf = nullptr;
            }
            MCHECK(dealloc_hits.load() == 1, "host_nocopy deallocator fired exactly once on final release");
            ftq_metal_buffer_release(nullptr); /* NULL-safe */

            std::printf("[PASS] 20. Safetensors 16 KiB mmap + zero-copy FTQ_BIND_FROM_SECTIONS & host_nocopy verified\n");
        }

        /* 21. Explicit execution_mode contract (FTQ_EXEC_DECODE 0-ULP batch/routing invariance & FTQ_EXEC_PREFILL) */
        {
            ftq_ctx_info minfo{};
            ftq_ctx_info_init(&minfo);
            MCHECK(ftq_ctx_get_info(ctx, &minfo) == FTQ_OK, "21 ctx_get_info");
            const bool has_w8a8 = (minfo.caps & FTQ_CAP_W8A8) != 0u;
            const uint32_t dec_pf = FTQ_EXEC_DECODE | FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8;
            const uint32_t dec_f32 = FTQ_EXEC_DECODE | FTQ_PREC_F32;

            auto bind_host = [&](const ftq_tensor &tv, ftq_weight **out_w) {
                ftq_weight_bind_desc bd{};
                ftq_weight_bind_desc_init(&bd);
                bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
                bd.host_tensor = &tv;
                return ftq_weight_bind(ctx, &bd, out_w);
            };
            auto run_cmd_linear = [&](const ftq_weight *w_h, const ftq_linear_op &lop) -> ftq_status {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                ftq_cmd cmd_m = ftq_cmd_metal((__bridge void *)cb, nullptr, ftq_buf_null(), 0u);
                ftq_status st = ftq_linear(ctx, &cmd_m, w_h, &lop);
                if (st != FTQ_OK) return st;
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.status == MTLCommandBufferStatusCompleted) ? FTQ_OK : FTQ_ERROR_BACKEND;
            };
            auto run_cmd_moe = [&](ftq_projection proj, const ftq_moe_routed_op &rop) -> ftq_status {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                ftq_cmd cmd_m = ftq_cmd_metal((__bridge void *)cb, nullptr, ftq_buf_null(), 0u);
                ftq_status st = ftq_moe_routed(ctx, &cmd_m, proj, &rop);
                if (st != FTQ_OK) return st;
                [cb commit];
                [cb waitUntilCompleted];
                return (cb.status == MTLCommandBufferStatusCompleted) ? FTQ_OK : FTQ_ERROR_BACKEND;
            };

            const uint32_t R = 256u, C = 256u;
            ftq_encode_opts eo = fast_metal_encode_opts(FTQ_QUALITY_FAST);
            std::vector<float> W0((size_t)R * C), W1((size_t)R * C), Wp((size_t)(2u * R) * C);
            for (size_t i = 0; i < W0.size(); ++i) {
                W0[i] = 0.25f * std::sin((float)(i * 7 + 3));
                W1[i] = 0.20f * std::cos((float)(i * 11 + 5));
            }
            for (size_t i = 0; i < Wp.size(); ++i) Wp[i] = 0.22f * std::sin((float)(i * 13 + 9));

            auto enc_u = ftq::encode_f32(W0.data(), R, C, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo);
            auto enc_g = ftq::encode_f32(W1.data(), R, C, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo);
            auto enc_rot = ftq::encode_f32(W0.data(), R, C, FTQ_BPW_3_000, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo);
            auto enc_pk = ftq::encode_f32(Wp.data(), 2u * R, C, FTQ_BPW_4_000, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST, &pool, &eo);
            uint16_t vr_sched[16];
            for (uint32_t tr = 0; tr < 16u; ++tr) vr_sched[tr] = uint16_t(FTQ_BPW_2_000 + (tr % 4u) * 4u);
            ftq_encode_opts eo_vr = eo;
            eo_vr.row_rates_q3 = vr_sched;
            auto enc_vr = ftq::encode_f32(W0.data(), R, C, FTQ_BPW_3_000, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST, &pool, &eo_vr);

            ftq_tensor tv_u = enc_u.view(), tv_g = enc_g.view(), tv_rot = enc_rot.view(), tv_pk = enc_pk.view(), tv_vr = enc_vr.view();
            ftq_weight *mw_u = nullptr, *mw_g = nullptr, *mw_rot = nullptr, *mw_pk = nullptr, *mw_vr = nullptr;
            MCHECK(bind_host(tv_u, &mw_u) == FTQ_OK && bind_host(tv_g, &mw_g) == FTQ_OK &&
                   bind_host(tv_rot, &mw_rot) == FTQ_OK && bind_host(tv_pk, &mw_pk) == FTQ_OK &&
                   bind_host(tv_vr, &mw_vr) == FTQ_OK, "21 bind trellis weights");

            /* 4B-aligned (non-16B-aligned) row stride (C + 1) * 4 */
            const uint32_t LDX = C + 1u;
            std::vector<float> x16(16u * LDX), bias_full(16u * R), gbias_bcast(R);
            for (size_t i = 0; i < x16.size(); ++i) x16[i] = 0.4f * std::sin((float)(i * 17 + 1));
            for (size_t i = 0; i < bias_full.size(); ++i) bias_full[i] = 0.05f * std::cos((float)(i * 3 + 2));
            for (size_t i = 0; i < gbias_bcast.size(); ++i) gbias_bcast[i] = -0.03f * std::sin((float)(i + 4));
            id<MTLBuffer> bx = [dev newBufferWithBytes:x16.data() length:x16.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bb = [dev newBufferWithBytes:bias_full.data() length:bias_full.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bgb = [dev newBufferWithBytes:gbias_bcast.data() length:gbias_bcast.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:16u * R * sizeof(float) options:MTLResourceStorageModeShared];

            /* 21a. Contract errors on trellis ftq_linear */
            {
                ftq_linear_op lop{};
                ftq_linear_op_init(&lop);
                lop.batch = 4u;
                lop.x = ftq_buf_mtl((__bridge void *)bx, 0, 4u * C * sizeof(float));
                lop.y = ftq_buf_mtl((__bridge void *)by, 0, 4u * R * sizeof(float));
                ftq_op_check_arg ca{};
                ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                ca.weight = mw_u;
                ca.op_desc = &lop;
                ftq_op_requirements rq{};
                ftq_op_requirements_init(&rq);
                lop.prec_flags = FTQ_EXEC_MODE_MASK;
                MCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                       rq.reject_reason == FTQ_ERROR_UNSUPPORTED, "21a op_check rejects mode 3");
                MCHECK(run_cmd_linear(mw_u, lop) == FTQ_ERROR_UNSUPPORTED, "21a exec rejects mode 3");
                lop.prec_flags = FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8;
                MCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 0u &&
                       rq.reject_reason == FTQ_ERROR_INVALID_ARG, "21a op_check rejects DECODE|STRICT_I8");
                MCHECK(run_cmd_linear(mw_u, lop) == FTQ_ERROR_INVALID_ARG, "21a exec rejects DECODE|STRICT_I8");

                /* FTQ_EXEC_PREFILL at M=4 bypasses batch>=16 / batch>8 thresholds */
                lop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_FP16;
                MCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                       rq.selected_path == FTQ_PATH_FP16_MMA, "21a EXEC_PREFILL selects FP16_MMA at M=4");
                MCHECK(run_cmd_linear(mw_u, lop) == FTQ_OK, "21a EXEC_PREFILL FP16_MMA M=4 run");
                if (has_w8a8) {
                    lop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                    MCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                           rq.selected_path == FTQ_PATH_W8A8_MMA, "21a EXEC_PREFILL selects W8A8_MMA at M=4");
                    MCHECK(run_cmd_linear(mw_u, lop) == FTQ_OK, "21a EXEC_PREFILL W8A8_MMA M=4 run");
                }
            }

            /* 21b. Unfused trellis ftq_linear 0-ULP bit-identity across M=1 vs M={2,5,8,16} (4B stride + 2D overlap) */
            for (const ftq_weight *wt : {mw_u, mw_rot, mw_vr}) {
                for (uint32_t pf : {dec_pf, dec_f32}) {
                    std::vector<float> y_m1(16u * R, 0.0f);
                    for (uint32_t m = 0u; m < 16u; ++m) {
                        id<MTLBuffer> bx1 = [dev newBufferWithBytes:(x16.data() + (size_t)m * LDX)
                                                             length:C * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by1 = [dev newBufferWithLength:R * sizeof(float) options:MTLResourceStorageModeShared];
                        ftq_linear_op l1{};
                        ftq_linear_op_init(&l1);
                        l1.batch = 1u;
                        l1.prec_flags = pf;
                        l1.x = ftq_buf_mtl((__bridge void *)bx1, 0, bx1.length);
                        l1.y = ftq_buf_mtl((__bridge void *)by1, 0, by1.length);
                        MCHECK(run_cmd_linear(wt, l1) == FTQ_OK, "21b M=1 unfused");
                        std::memcpy(y_m1.data() + (size_t)m * R, by1.contents, R * sizeof(float));
                    }
                    for (uint32_t M : {2u, 5u, 8u, 16u}) {
                        ftq_linear_op lop{};
                        ftq_linear_op_init(&lop);
                        lop.batch = M;
                        lop.prec_flags = pf;
                        lop.x_row_stride_bytes = (uint64_t)LDX * sizeof(float);
                        lop.x = ftq_buf_mtl((__bridge void *)bx, 0, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                        lop.y = ftq_buf_mtl((__bridge void *)by, 0, (size_t)M * R * sizeof(float));
                        ftq_op_check_arg ca{};
                        ftq_op_check_arg_init(&ca, FTQ_OP_LINEAR);
                        ca.weight = wt;
                        ca.op_desc = &lop;
                        ftq_op_requirements rq{};
                        ftq_op_requirements_init(&rq);
                        MCHECK(ftq_op_check(ctx, &ca, &rq) == FTQ_OK && rq.supported == 1u &&
                               rq.selected_path == FTQ_PATH_F32, "21b EXEC_DECODE -> FTQ_PATH_F32");
                        MCHECK(run_cmd_linear(wt, lop) == FTQ_OK, "21b batched unfused EXEC_DECODE");
                        MCHECK(std::memcmp(by.contents, y_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                               "21b unfused trellis EXEC_DECODE 0-ULP bit-exact vs M=1");

                        /* 2D in-place overlap safety & 0-ULP parity */
                        const size_t ov_b = std::max<size_t>((size_t)M * LDX * sizeof(float), (size_t)M * R * sizeof(float));
                        id<MTLBuffer> bxy = [dev newBufferWithLength:ov_b options:MTLResourceStorageModeShared];
                        std::memcpy(bxy.contents, x16.data(), (size_t)M * LDX * sizeof(float));
                        lop.x = ftq_buf_mtl((__bridge void *)bxy, 0, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                        lop.y = ftq_buf_mtl((__bridge void *)bxy, 0, (size_t)M * R * sizeof(float));
                        MCHECK(run_cmd_linear(wt, lop) == FTQ_OK, "21b overlap unfused EXEC_DECODE");
                        MCHECK(std::memcmp(bxy.contents, y_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                               "21b overlap unfused EXEC_DECODE 0-ULP bit-exact vs M=1");
                    }
                }
            }

            /* 21c. Fused dense epilogues (dual SwiGLU + FULL/BCAST bias, packed SwiGLU + ROT_IN, ROT_OUT bias) 0-ULP vs M=1 */
            for (int ecase = 0; ecase < 3; ++ecase) {
                const ftq_weight *wt = (ecase == 0) ? mw_u : ((ecase == 1) ? mw_pk : mw_rot);
                std::vector<float> y_m1(16u * R, 0.0f);
                for (uint32_t m = 0u; m < 16u; ++m) {
                    id<MTLBuffer> bx1 = [dev newBufferWithBytes:(x16.data() + (size_t)m * LDX)
                                                         length:C * sizeof(float)
                                                        options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by1 = [dev newBufferWithLength:R * sizeof(float) options:MTLResourceStorageModeShared];
                    ftq_epilogue ep1{};
                    ftq_epilogue_init(&ep1);
                    if (ecase == 0) {
                        ep1.glu_op = FTQ_GLU_SWIGLU;
                        ep1.w_gate = mw_g;
                        ep1.bias_kind = FTQ_BIAS_FULL;
                        ep1.bias = ftq_buf_mtl((__bridge void *)bb, (size_t)m * R * sizeof(float), R * sizeof(float));
                        ep1.gate_bias_kind = FTQ_BIAS_BCAST;
                        ep1.gate_bias = ftq_buf_mtl((__bridge void *)bgb, 0, R * sizeof(float));
                    } else if (ecase == 1) {
                        ep1.glu_op = FTQ_GLU_SWIGLU;
                        ep1.flags = FTQ_EPI_PACKED_GATE_UP;
                    } else {
                        ep1.glu_op = FTQ_GLU_NONE;
                        ep1.bias_kind = FTQ_BIAS_BCAST;
                        ep1.bias = ftq_buf_mtl((__bridge void *)bgb, 0, R * sizeof(float));
                    }
                    ftq_linear_op l1{};
                    ftq_linear_op_init(&l1);
                    l1.batch = 1u;
                    l1.prec_flags = dec_pf;
                    l1.x = ftq_buf_mtl((__bridge void *)bx1, 0, bx1.length);
                    l1.y = ftq_buf_mtl((__bridge void *)by1, 0, by1.length);
                    l1.epilogue = &ep1;
                    MCHECK(run_cmd_linear(wt, l1) == FTQ_OK, "21c M=1 epilogue");
                    std::memcpy(y_m1.data() + (size_t)m * R, by1.contents, R * sizeof(float));
                }
                for (uint32_t M : {2u, 5u, 8u, 16u}) {
                    ftq_epilogue ep{};
                    ftq_epilogue_init(&ep);
                    if (ecase == 0) {
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.w_gate = mw_g;
                        ep.bias_kind = FTQ_BIAS_FULL;
                        ep.bias = ftq_buf_mtl((__bridge void *)bb, 0, (size_t)M * R * sizeof(float));
                        ep.gate_bias_kind = FTQ_BIAS_BCAST;
                        ep.gate_bias = ftq_buf_mtl((__bridge void *)bgb, 0, R * sizeof(float));
                    } else if (ecase == 1) {
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.flags = FTQ_EPI_PACKED_GATE_UP;
                    } else {
                        ep.glu_op = FTQ_GLU_NONE;
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        ep.bias = ftq_buf_mtl((__bridge void *)bgb, 0, R * sizeof(float));
                    }
                    ftq_linear_op lop{};
                    ftq_linear_op_init(&lop);
                    lop.batch = M;
                    lop.prec_flags = dec_pf;
                    lop.x_row_stride_bytes = (uint64_t)LDX * sizeof(float);
                    lop.x = ftq_buf_mtl((__bridge void *)bx, 0, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                    lop.y = ftq_buf_mtl((__bridge void *)by, 0, (size_t)M * R * sizeof(float));
                    lop.epilogue = &ep;
                    MCHECK(run_cmd_linear(wt, lop) == FTQ_OK, "21c batched epilogue EXEC_DECODE");
                    MCHECK(std::memcmp(by.contents, y_m1.data(), (size_t)M * R * sizeof(float)) == 0,
                           "21c epilogue EXEC_DECODE 0-ULP bit-exact vs M=1");
                }
            }

            /* 21d. Trellis ftq_moe_routed (OUT_SLOTS unfused, dual SwiGLU epilogue, OUT_WEIGHTED_REDUCE) 0-ULP M=1 vs M={2,5,8,16} */
            {
                const uint32_t NSLOTS = 4u, TOPK = 2u;
                std::vector<ftq::OwnedTensor> exp_u, exp_g;
                uint64_t bsz = 0u;
                for (uint32_t s = 0u; s < NSLOTS; ++s) {
                    std::vector<float> Wu((size_t)R * C), Wg_s((size_t)R * C);
                    for (size_t i = 0; i < Wu.size(); ++i) {
                        Wu[i] = 0.25f * std::sin((float)(i * (3u + s) + s * 17u));
                        Wg_s[i] = 0.22f * std::cos((float)(i * (5u + s) + s * 23u));
                    }
                    exp_u.push_back(ftq::encode_f32(Wu.data(), R, C, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo));
                    exp_g.push_back(ftq::encode_f32(Wg_s.data(), R, C, FTQ_BPW_3_000, 0u, FTQ_QUALITY_FAST, &pool, &eo));
                }
                ftq_tensor tv0 = exp_u[0].view();
                MCHECK(ftq_blob_size(&tv0, &bsz) == FTQ_OK, "21d moe blob_size");
                const size_t st_b = (size_t)((bsz + 15ull) & ~15ull);
                id<MTLBuffer> mb_u = [dev newBufferWithLength:NSLOTS * st_b options:MTLResourceStorageModeShared];
                id<MTLBuffer> mb_g = [dev newBufferWithLength:NSLOTS * st_b options:MTLResourceStorageModeShared];
                for (uint32_t s = 0u; s < NSLOTS; ++s) {
                    ftq_tensor tu = exp_u[s].view(), tg = exp_g[s].view();
                    uint64_t wu_b = 0u, wg_b = 0u;
                    MCHECK(ftq_blob_write(&tu, static_cast<uint8_t *>(mb_u.contents) + s * st_b, bsz, &wu_b) == FTQ_OK &&
                           ftq_blob_write(&tg, static_cast<uint8_t *>(mb_g.contents) + s * st_b, bsz, &wg_b) == FTQ_OK,
                           "21d moe blob_write");
                }
                ftq_moe_part_desc pds[2]{};
                ftq_moe_part_desc_init(&pds[0]);
                pds[0].base = ftq_buf_mtl((__bridge void *)mb_u, 0, mb_u.length);
                pds[0].stride_bytes = st_b;
                ftq_moe_part_desc_init(&pds[1]);
                pds[1].base = ftq_buf_mtl((__bridge void *)mb_g, 0, mb_g.length);
                pds[1].stride_bytes = st_b;
                ftq_moe_table_desc td{};
                ftq_moe_table_desc_init(&td);
                td.mode = FTQ_MOE_TABLE_STATIC;
                td.n_slots = NSLOTS;
                td.n_parts = 2u;
                td.parts = pds;
                ftq_moe_table *mtbl = nullptr;
                MCHECK(ftq_moe_table_create(ctx, &td, &mtbl) == FTQ_OK, "21d moe_table_create");

                /* Skewed hot-expert routing: every token hits expert 0 + rotating expert (crosses n_pairs > max_slots at M>=3!) */
                std::vector<int32_t> ids16(16u * TOPK);
                std::vector<float> probs16(16u * TOPK), res16(16u * R);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    ids16[2u * t + 0u] = 0;
                    ids16[2u * t + 1u] = int32_t(1u + (t % (NSLOTS - 1u)));
                    probs16[2u * t + 0u] = 0.65f;
                    probs16[2u * t + 1u] = 0.35f;
                }
                for (size_t i = 0; i < res16.size(); ++i) res16[i] = 0.1f * std::sin((float)(i * 3 + 7));
                id<MTLBuffer> b_ids = [dev newBufferWithBytes:ids16.data() length:ids16.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_prb = [dev newBufferWithBytes:probs16.data() length:probs16.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_res = [dev newBufferWithBytes:res16.data() length:res16.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ym  = [dev newBufferWithLength:16u * TOPK * R * 4u options:MTLResourceStorageModeShared];

                /* Mode 0: OUT_SLOTS unfused; Mode 1: OUT_SLOTS dual SwiGLU; Mode 2: OUT_WEIGHTED_REDUCE */
                for (int mmode = 0; mmode < 3; ++mmode) {
                    const uint32_t per_tok_floats = (mmode == 2) ? R : (TOPK * R);
                    std::vector<float> y_m1(16u * per_tok_floats, 0.0f);
                    ftq_epilogue mep{};
                    ftq_epilogue_init(&mep);
                    mep.glu_op = FTQ_GLU_SWIGLU;
                    mep.gate_proj = ftq_proj(mtbl, 1u);

                    for (uint32_t t = 0u; t < 16u; ++t) {
                        id<MTLBuffer> bx1 = [dev newBufferWithBytes:(x16.data() + (size_t)t * LDX)
                                                             length:C * sizeof(float)
                                                            options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by1 = [dev newBufferWithLength:per_tok_floats * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
                        ftq_moe_routed_op r1{};
                        ftq_moe_routed_op_init(&r1);
                        r1.n_tokens = 1u;
                        r1.top_k = TOPK;
                        r1.n_x_slots = 1u;
                        r1.prec_flags = dec_pf;
                        r1.ids = ftq_buf_mtl((__bridge void *)b_ids, (size_t)t * TOPK * 4u, TOPK * 4u);
                        r1.x   = ftq_buf_mtl((__bridge void *)bx1, 0, bx1.length);
                        r1.y   = ftq_buf_mtl((__bridge void *)by1, 0, by1.length);
                        if (mmode == 1) {
                            r1.epilogue = &mep;
                        } else if (mmode == 2) {
                            r1.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                            r1.probs = ftq_buf_mtl((__bridge void *)b_prb, (size_t)t * TOPK * 4u, TOPK * 4u);
                            r1.residual = ftq_buf_mtl((__bridge void *)b_res, (size_t)t * R * 4u, R * 4u);
                        }
                        MCHECK(run_cmd_moe(ftq_proj(mtbl, 0u), r1) == FTQ_OK, "21d M=1 moe");
                        std::memcpy(y_m1.data() + (size_t)t * per_tok_floats, by1.contents, per_tok_floats * sizeof(float));
                    }

                    for (uint32_t M : {2u, 5u, 8u, 16u}) {
                        ftq_moe_routed_op rop{};
                        ftq_moe_routed_op_init(&rop);
                        rop.n_tokens = M;
                        rop.top_k = TOPK;
                        rop.n_x_slots = 1u;
                        rop.prec_flags = dec_pf;
                        rop.x_token_stride_bytes = (uint64_t)LDX * sizeof(float);
                        rop.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, (size_t)M * TOPK * 4u);
                        rop.x   = ftq_buf_mtl((__bridge void *)bx, 0, ((size_t)(M - 1u) * LDX + C) * sizeof(float));
                        rop.y   = ftq_buf_mtl((__bridge void *)b_ym, 0, (size_t)M * per_tok_floats * sizeof(float));
                        if (mmode == 1) {
                            rop.epilogue = &mep;
                        } else if (mmode == 2) {
                            rop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                            rop.probs = ftq_buf_mtl((__bridge void *)b_prb, 0, (size_t)M * TOPK * 4u);
                            rop.residual = ftq_buf_mtl((__bridge void *)b_res, 0, (size_t)M * R * 4u);
                        }
                        ftq_op_check_arg mca{};
                        ftq_op_check_arg_init(&mca, FTQ_OP_MOE_ROUTED);
                        mca.moe_proj = ftq_proj(mtbl, 0u);
                        mca.op_desc = &rop;
                        ftq_op_requirements mrq{};
                        ftq_op_requirements_init(&mrq);
                        MCHECK(ftq_op_check(ctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                               mrq.selected_path == ((mmode == 2) ? FTQ_PATH_WEIGHTED_REDUCE : FTQ_PATH_F32),
                               "21d MoE op_check EXEC_DECODE path");
                        MCHECK(run_cmd_moe(ftq_proj(mtbl, 0u), rop) == FTQ_OK, "21d batched MoE EXEC_DECODE");
                        MCHECK(std::memcmp(b_ym.contents, y_m1.data(), (size_t)M * per_tok_floats * sizeof(float)) == 0,
                               "21d trellis MoE EXEC_DECODE 0-ULP bit-exact vs M=1");
                    }
                }

                /* Also verify FTQ_EXEC_PREFILL on MoE at M=1 (n_pairs=2 <= max_slots=4) forces grouped W8A8/FP16 MMA */
                {
                    ftq_moe_routed_op rop{};
                    ftq_moe_routed_op_init(&rop);
                    rop.n_tokens = 1u;
                    rop.top_k = TOPK;
                    rop.n_x_slots = 1u;
                    rop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_FP16;
                    rop.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, TOPK * 4u);
                    rop.x   = ftq_buf_mtl((__bridge void *)bx, 0, C * 4u);
                    rop.y   = ftq_buf_mtl((__bridge void *)b_ym, 0, TOPK * R * 4u);
                    ftq_op_check_arg mca{};
                    ftq_op_check_arg_init(&mca, FTQ_OP_MOE_ROUTED);
                    mca.moe_proj = ftq_proj(mtbl, 0u);
                    mca.op_desc = &rop;
                    ftq_op_requirements mrq{};
                    ftq_op_requirements_init(&mrq);
                    MCHECK(ftq_op_check(ctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                           mrq.selected_path == FTQ_PATH_FP16_MMA, "21d MoE EXEC_PREFILL selects FP16_MMA at M=1");
                    MCHECK(run_cmd_moe(ftq_proj(mtbl, 0u), rop) == FTQ_OK, "21d MoE EXEC_PREFILL M=1 run");
                    if (has_w8a8) {
                        rop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
                        MCHECK(ftq_op_check(ctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                               mrq.selected_path == FTQ_PATH_W8A8_MMA, "21d MoE EXEC_PREFILL selects W8A8_MMA at M=1");
                        MCHECK(run_cmd_moe(ftq_proj(mtbl, 0u), rop) == FTQ_OK, "21d MoE EXEC_PREFILL W8A8 M=1 run");
                    }

                    /* Weighted-reduce op_check contracts: top_k==0 rejected when n_tokens>0, and grouped prefill reports internal scratch + extra launch */
                    ftq_moe_routed_op wrop{};
                    ftq_moe_routed_op_init(&wrop);
                    wrop.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
                    wrop.n_tokens = 1u;
                    wrop.top_k = 0u;
                    wrop.n_x_slots = 1u;
                    wrop.prec_flags = FTQ_EXEC_PREFILL | FTQ_PREC_ALLOW_FP16;
                    wrop.ids = ftq_buf_mtl((__bridge void *)b_ids, 0, TOPK * 4u);
                    wrop.x   = ftq_buf_mtl((__bridge void *)bx, 0, C * 4u);
                    wrop.probs = ftq_buf_mtl((__bridge void *)b_prb, 0, TOPK * 4u);
                    wrop.y   = ftq_buf_mtl((__bridge void *)b_ym, 0, R * 4u);
                    mca.op_desc = &wrop;
                    MCHECK(ftq_op_check(ctx, &mca, &mrq) == FTQ_OK && mrq.supported == 0u &&
                           mrq.reject_reason == FTQ_ERROR_INVALID_ARG,
                           "21d weighted_reduce op_check rejects top_k==0 when n_tokens>0");
                    wrop.top_k = TOPK;
                    MCHECK(ftq_op_check(ctx, &mca, &mrq) == FTQ_OK && mrq.supported == 1u &&
                           mrq.selected_path == FTQ_PATH_WEIGHTED_REDUCE &&
                           mrq.extra_launches >= 1u && mrq.internal_scratch_bytes > 0u,
                           "21d grouped weighted_reduce op_check reports internal_scratch_bytes & extra_launches");
                }

                ftq_moe_table_destroy(mtbl);

                /* TDD Regression (#114 #2 / #115 #3): Dual-table ROT_BOTH_128 MoE SwiGLU at T=16, ALLOW_FP16
                 * executes grouped FP16_MMA and must report FTQ_PATH_FP16_MMA in ftq_op_check (not FTQ_PATH_F32). */
                {
                    const uint32_t RR = 128u, RC = 128u;
                    std::vector<float> rw(RR * RC, 0.15f);
                    ftq_encode_opts reo0 = eo, reo1 = eo;
                    reo0.sign_seed = 0x1111ull;
                    reo1.sign_seed = 0x2222ull;
                    auto ru = ftq::encode_f32(rw.data(), RR, RC, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128,
                                              FTQ_QUALITY_FAST, &pool, &reo0, FTQ_LUT_E2M1_1024);
                    auto rg = ftq::encode_f32(rw.data(), RR, RC, FTQ_BPW_2_000, FTQ_FLAG_ROT_BOTH_128,
                                              FTQ_QUALITY_FAST, &pool, &reo1, FTQ_LUT_E2M1_1024);
                    ftq_tensor rtu = ru.view(), rtg = rg.view();
                    uint64_t rbsz = 0u, rw0 = 0u, rw1 = 0u;
                    MCHECK(ftq_blob_size(&rtu, &rbsz) == FTQ_OK, "21d rot moe blob_size");
                    const size_t rst = (size_t)((rbsz + 15ull) & ~15ull);
                    id<MTLBuffer> rmb_u = [dev newBufferWithLength:2u * rst options:MTLResourceStorageModeShared];
                    id<MTLBuffer> rmb_g = [dev newBufferWithLength:2u * rst options:MTLResourceStorageModeShared];
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        MCHECK(ftq_blob_write(&rtu, static_cast<uint8_t *>(rmb_u.contents) + s * rst, rbsz, &rw0) == FTQ_OK &&
                               ftq_blob_write(&rtg, static_cast<uint8_t *>(rmb_g.contents) + s * rst, rbsz, &rw1) == FTQ_OK,
                               "21d rot moe blob_write");
                    }
                    ftq_moe_part_desc rpds[2]{};
                    ftq_moe_part_desc_init(&rpds[0]); rpds[0].base = ftq_buf_mtl((__bridge void *)rmb_u, 0, rmb_u.length); rpds[0].stride_bytes = rst;
                    ftq_moe_part_desc_init(&rpds[1]); rpds[1].base = ftq_buf_mtl((__bridge void *)rmb_g, 0, rmb_g.length); rpds[1].stride_bytes = rst;
                    ftq_moe_table_desc rtd{};
                    ftq_moe_table_desc_init(&rtd);
                    rtd.mode = FTQ_MOE_TABLE_STATIC; rtd.n_slots = 2u; rtd.n_parts = 2u; rtd.parts = rpds;
                    ftq_moe_table *rmtbl = nullptr;
                    MCHECK(ftq_moe_table_create(ctx, &rtd, &rmtbl) == FTQ_OK, "21d rot moe_table_create");
                    ftq_epilogue rep{};
                    ftq_epilogue_init(&rep);
                    rep.glu_op = FTQ_GLU_SWIGLU;
                    rep.gate_proj = ftq_proj(rmtbl, 1u);
                    ftq_moe_routed_op rrop{};
                    ftq_moe_routed_op_init(&rrop);
                    rrop.n_tokens = 16u;
                    rrop.top_k = 2u;
                    rrop.n_x_slots = 1u;
                    rrop.prec_flags = FTQ_PREC_ALLOW_FP16;
                    rrop.epilogue = &rep;
                    ftq_op_check_arg rmca{};
                    ftq_op_check_arg_init(&rmca, FTQ_OP_MOE_ROUTED);
                    rmca.moe_proj = ftq_proj(rmtbl, 0u);
                    rmca.op_desc = &rrop;
                    ftq_op_requirements rmrq{};
                    ftq_op_requirements_init(&rmrq);
                    MCHECK(ftq_op_check(ctx, &rmca, &rmrq) == FTQ_OK && rmrq.supported == 1u &&
                           rmrq.selected_path == FTQ_PATH_FP16_MMA,
                           "21d ROT_BOTH_128 dual MoE SwiGLU T=16 ALLOW_FP16 op_check reports FTQ_PATH_FP16_MMA");
                    ftq_moe_table_destroy(rmtbl);
                }

                /* TDD Regression (#144 #1 / #146 #2): General nested dual-MoE dispatch must match harmonized op_check */
                if (ep_run_section21d_prec(dev, ctx, pool) != 0) return 1;
            }

            ftq_weight_destroy(mw_vr);
            ftq_weight_destroy(mw_pk);
            ftq_weight_destroy(mw_rot);
            ftq_weight_destroy(mw_g);
            ftq_weight_destroy(mw_u);
            std::printf("[PASS] 21. Explicit execution_mode contract (FTQ_EXEC_DECODE 0-ULP batch/routing invariance & FTQ_EXEC_PREFILL) verified\n");
        }

        ftq_ctx_destroy(ctx);
        std::printf("[PASS] 6b. Metal zero-copy interop & regression suite (frac nc36/40/44, all rot decode, ScratchPool/dequant concurrency, overflow) verified\n");
        return 0;
    }
}
