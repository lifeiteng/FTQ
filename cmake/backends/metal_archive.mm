// SPDX-License-Identifier: AGPL-3.0-only
// Harvest native pipelines on the build GPU. No model or inference runtime required.
#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>

static bool harvest(id<MTLDevice> dev, NSURL *dir, bool universal) API_AVAILABLE(macos(13.0)) {
    NSError *error = nil;
    auto archive = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
    if (!archive) return false;
    unsigned count = 0;
    NSMutableArray *plan = [NSMutableArray array];
    // Only a performance hint. Metal keys each entry by the actual specialized
    // function, so other rates, tile counts and optional kernels use normal PSO creation.
    auto add = [&](NSString *key, NSArray<NSString *> *names, int tiles = -1) {
        // Share the entry points and tile widths with the offline translator.
        if (universal && ![key containsString:@"tensor"])
            [plan addObject:@[key, names, @(tiles)]];
        NSURL *url = [dir URLByAppendingPathComponent:[key stringByAppendingString:@".metallib"]];
        auto lib = [dev newLibraryWithURL:url error:nil];
        if (!lib) return;
        auto values = [MTLFunctionConstantValues new];
        if (tiles >= 0) {
            // Uniform FTQ4, 1024-entry LUT. Epilogues use dynamic row widths.
            const uint16_t nc = 32, fine = 2;
            const uint32_t shift = 21, mask = 1023, width = tiles;
            const bool off = false, clut = true;  // GEMM always enables index 8, including pre-Apple10 devices.
            [values setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
            [values setConstantValue:&fine type:MTLDataTypeUShort atIndex:1];
            [values setConstantValue:&off type:MTLDataTypeBool atIndex:2];
            [values setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
            [values setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
            [values setConstantValue:&width type:MTLDataTypeUInt atIndex:5];
            [values setConstantValue:&off type:MTLDataTypeBool atIndex:6];
            if (tiles == 0) {
                [values setConstantValue:&off type:MTLDataTypeBool atIndex:7];
                [values setConstantValue:&clut type:MTLDataTypeBool atIndex:8];
            }
        }
        for (NSString *name in names) {
            id<MTLFunction> fn = tiles < 0 ? [lib newFunctionWithName:name] : nil;
            if (!fn || fn.functionConstantsDictionary.count)
                fn = [lib newFunctionWithName:name constantValues:values error:nil];
            if (!fn) continue;
            auto desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            if ([archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) ++count;
        }
    };
    add(@"core_safe", @[
        @"fwht128_f32", @"fwht128_f16", @"fwht128_cols_f32", @"fwht128_batch_cols_from_T_to_f16",
        @"f16_to_f32_pad", @"f16_to_f32_pad_fwht", @"fwht128_f32_to_f16", @"f32_pad", @"f32_pad_fwht",
        @"fwht128_f32_crop", @"f32_strided_pad_fwht_batch", @"f32_strided_pad_fwht_scale_f16_batch",
        @"fwht128_batch_f32_crop_strided", @"fwht128_split_k", @"f32_copy_2d", @"moe_fwht_pre_pairs_f32",
        @"moe_fwht_pre_unique_f32", @"moe_gemm_f32_pairs", @"moe_gemm_f32_pairs_norot",
        @"moe_fwht_post_pairs_f32", @"moe_prep_sorted_f16", @"moe_fwht_post_sorted_f32",
        @"f32_strided_pad_scale_f16_batch", @"moe_prep_sorted_f16_norot", @"f32_strided_pad_fwht_scale_i8_batch",
        @"f32_strided_pad_scale_i8_batch", @"moe_prep_sorted_i8", @"moe_prep_sorted_i8_norot",
        @"decode_row128_f32", @"decode_row128_f16", @"get_rows_row128_f32", @"get_rows_tile16_f32",
        @"f16_copy_1d", @"f32_copy_moe_x"]);
    add(@"core_fast", @[@"moe_zero_u32", @"moe_hist_pairs", @"moe_scan_emit_tiles", @"moe_scatter_pairs",
                         @"moe_route_map_tiles", @"moe_zero_missing_f32", @"moe_grouped_f16_mma"]);
    add(@"tensor_safe", @[@"moe_grouped_f16_tensor", @"moe_grouped_w8a8_tensor"]);
    for (int tiles : {48, 192}) {
        add(@"core_safe", @[@"gemv_f32_precise", @"gemv_f32_precise_f32_to_f16", @"gemv_f32_precise_f16_to_f32",
            @"gemv_f32_precise_f16_io", @"decode_f32_stored", @"decode_f32_rot_in", @"decode_f32_stored_T",
            @"decode_f32_rot_in_T", @"decode_f16_stored", @"decode_f16_rot_in", @"precompute_i8_row_params",
            @"decode_i8_with_params"], tiles);
        add(@"core_fast", @[@"gemv_f32_opt_const_lut_s4", @"gemv_f32_opt_s4", @"gemv_f32_opt_s8",
            @"gemv_f32_opt_s16", @"gemv_f32_opt_rot_in", @"gemm_f32_batch8", @"gemm_f16_mma", @"gemv_f16_fast"], tiles);
        add(@"tensor_safe", @[@"gemm_f16_tensor", @"gemm_w8a8_tensor"], tiles);
    }
    add(@"ep_fast", @[@"ep_gemm_mma"], 0);
    add(@"ep_tensor_safe", @[@"ep_gemm_tensor"], 0);
    if (universal) {
        NSData *json = [NSJSONSerialization dataWithJSONObject:plan options:0 error:&error];
        if (![json writeToURL:[dir URLByAppendingPathComponent:@"pipelines.json"] atomically:YES]) return false;
    }
    if (!count || ![archive serializeToURL:[dir URLByAppendingPathComponent:@"device.bin"] error:&error])
        return false;
    std::fprintf(stderr, "FTQ: harvested %u Metal pipeline descriptors\n", count);
    std::puts(dev.architecture.name.UTF8String);
    return true;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (@available(macOS 13.0, *)) {
            auto dev = MTLCreateSystemDefaultDevice();
            if ((argc == 2 || argc == 3) && dev &&
                harvest(dev, [NSURL fileURLWithPath:@(argv[1]) isDirectory:YES], argc == 3)) return 0;
        }
        return 1;
    }
}
