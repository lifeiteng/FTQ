// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#import <Metal/Metal.h>
#include <ftq/ftq_metal.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>

static void check(ftq_status result) {
    if (result != FTQ_OK) {
        fprintf(stderr, "FTQ returned %d\n", result);
        exit(1);
    }
}

static ftq_buf view(id<MTLBuffer> b) {
    return ftq_buf_mtl((__bridge void *)b, 0, b.length);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        fprintf(stderr, "%s\n", dev.name.UTF8String);
        ftq_ctx *ctx = nullptr;
        check(ftq_ctx_create_metal((__bridge void *)dev, &ctx));
        auto root = [NSString stringWithUTF8String:argv[1]];
        constexpr int k = 2560, n = 4096, calls = 20;
        auto buf = [&](size_t bytes) { return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
        auto scratch = buf(64u << 20);
        auto x = buf(512 * k * sizeof(float));
        auto y = buf(512 * n * sizeof(float));
        std::mt19937 rng(8231);
        std::normal_distribution<float> normal;
        for (int i = 0; i < 512 * k; ++i) ((float *)x.contents)[i] = normal(rng);
        auto save = [&](NSString *file, id<MTLBuffer> data) {
            if (![[NSData dataWithBytes:data.contents length:data.length]
                    writeToFile:[root stringByAppendingPathComponent:file] atomically:YES]) exit(3);
        };
        save(@"input.bin", x);
        puts("bits,M,round,arm,us");
        for (int bits : {3, 4}) {
            ftq_weight *weights[2]{};
            id<MTLBuffer> __attribute__((objc_precise_lifetime)) blobs[2];
            for (int a : {0, 1}) {
                auto file = [NSString stringWithFormat:@"%@/%@/w15_q_proj-%d.ftq", root, a ? @"new" : @"base", bits];
                NSData *data = [NSData dataWithContentsOfFile:file];
                if (!data) return 4;
                blobs[a] = [dev newBufferWithBytes:data.bytes length:data.length options:MTLResourceStorageModeShared];
                check(ftq_weight_bind_blob(ctx, view(blobs[a]), nullptr, 0, 0, &weights[a]));
                ftq_weight_info info;
                ftq_weight_info_init(&info);
                check(ftq_weight_get_info(weights[a], &info));
                if (info.fmt.rows != n || info.fmt.cols != k) return 5;
            }
            for (int m : {1, 64, 128, 512}) {
                ftq_linear_op op;
                ftq_linear_op_init(&op);
                op.batch = m;
                op.x_dtype = op.y_dtype = FTQ_DTYPE_F32;
                op.prec_flags = FTQ_PREC_ALLOW_FP16;
                op.x = view(x);
                op.y = view(y);
                std::array<int, 3> order{0, 1, 2};
                for (int r = -2; r < 30; ++r) {
                    std::shuffle(order.begin(), order.end(), rng);
                    for (int a : order) @autoreleasepool {
                        auto cb = [queue commandBuffer];
                        auto cmd = ftq_cmd_metal((__bridge void *)cb, nullptr, view(scratch), 0);
                        for (int i = 0; i < calls; ++i) check(ftq_linear(ctx, &cmd, weights[a == 1], &op));
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime) return 6;
                        if (r >= 0) printf("%d,%d,%d,%d,%.6f\n", bits, m, r, a,
                                          1e6 * (cb.GPUEndTime - cb.GPUStartTime) / calls);
                        if (r == 29 && a != 2)
                            save([NSString stringWithFormat:@"%d-%d-%d.bin", bits, m, a], y);
                    }
                }
            }
            for (auto *w : weights) ftq_weight_destroy(w);
        }
        ftq_ctx_destroy(ctx);
    }
}
