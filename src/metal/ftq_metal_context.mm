// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Metal backend context: device / library / pipeline initialization, the per-command-buffer scratch pool,
// dense tensor creation (host copy and zero-copy blob), encoder borrowing, shared dispatch helpers, and the
// ftq_metal_bridge accessors used by ftq_metal_epilogue.mm.
#include "ftq_metal_internal.hpp"

#include <IOKit/IOKitLib.h>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

@implementation FTQCmdScratchBatch
@end

__attribute__((visibility("hidden")))
@interface FTQPipelineArchive : NSObject {
@public
    id<MTLBinaryArchive> archive;
    NSString *path;
    std::string tag;
    std::mutex mu;
    bool loaded_from_disk;
    bool dirty;
    bool logged_warm;
    bool log_enabled;
    uint64_t hits;
    uint64_t misses;
    uint64_t added;
}
@end
@implementation FTQPipelineArchive
@end

using namespace ftq_metal_internal;

namespace ftq_metal_internal {

namespace {
thread_local BorrowedEncoderState g_borrowed_encoder{};
} // namespace

ScopedMetalCmdEncoder::ScopedMetalCmdEncoder(Command cmd, Encoder enc, bool concurrent) {
    prev = g_borrowed_encoder;
    g_borrowed_encoder = BorrowedEncoderState{cmd, enc, concurrent};
}

ScopedMetalCmdEncoder::~ScopedMetalCmdEncoder() {
    g_borrowed_encoder = prev;
}

static bool ftq_metal_cache_disabled() {
    const char *env = std::getenv("FTQ_METAL_CACHE");
    // Metal already caches pipelines. Building a second archive synchronously
    // on a miss can dominate the first request, so require explicit opt-in.
    if (!env || !*env) return true;
    return std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0;
}

static bool ftq_metal_cache_log_enabled() {
    const char *env = std::getenv("FTQ_METAL_CACHE_LOG");
    return env && std::strcmp(env, "1") == 0;
}

static NSString *ftq_metal_cache_dir() {
    const char *env = std::getenv("FTQ_METAL_CACHE_DIR");
    if (env && *env) {
        return [NSString stringWithUTF8String:env];
    }
    NSArray<NSString *> *paths = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES);
    NSString *base = paths.count > 0 ? paths[0] : NSTemporaryDirectory();
    return [base stringByAppendingPathComponent:@"ftq-metal"];
}

static id archive_for_library(const ftq_metal_ctx *c, id<MTLLibrary> library) {
    if (!c || !library) return nil;
    if (library == c->librarySafe) return c->archiveSafe;
    if (library == c->libraryFast) return c->archiveFast;
    if (library == c->libraryTensor) return c->archiveTensor;
    if (library == c->libraryTensorFp4) return c->archiveTensorFp4;
    return nil;
}

Pipeline pipeline(ftq_metal_ctx *c, id<MTLLibrary> library, NSString *name, MTLFunctionConstantValues *constants) {
    return ftq_metal_bridge::archive_pipeline(archive_for_library(c, library), c->device, library, name, constants, 0u);
}

// Publish passthrough pipelines before the first corresponding weight or
// expert table escapes. Ordinary trellis contexts never need this family.
ftq_status ensure_pt_pipelines(ftq_metal_ctx *c) {
    std::call_once(c->ptOnce, [c] {
        c->ptDecodeF32 = pipeline(c, c->librarySafe, @"pt_decode_f32");
        c->ptDecodeF16 = pipeline(c, c->librarySafe, @"pt_decode_f16");
        c->ptDecodeI8 = pipeline(c, c->librarySafe, @"pt_decode_i8");
        c->ptGetRowsF32 = pipeline(c, c->librarySafe, @"pt_get_rows_f32");
        c->ptGemvF32 = pipeline(c, c->librarySafe, @"pt_gemv_f32");
        c->ptGemvF16Io = pipeline(c, c->librarySafe, @"pt_gemv_f16_io");
        c->ptGemmF32Batched = pipeline(c, c->librarySafe, @"pt_gemm_f32_batched");
        c->ptMoeRouteMapTiles = pipeline(c, c->libraryFast, @"pt_moe_route_map_tiles");
        c->ptMoeHistPairs = pipeline(c, c->libraryFast, @"pt_moe_hist_pairs");
        c->ptMoeScatterPairs = pipeline(c, c->libraryFast, @"pt_moe_scatter_pairs");
        c->ptMoeZeroMissingF32 = pipeline(c, c->libraryFast, @"pt_moe_zero_missing_f32");
        c->ptMoePrepSortedF16 = pipeline(c, c->librarySafe, @"pt_moe_prep_sorted_f16");
        c->ptMoePrepSortedI8 = pipeline(c, c->librarySafe, @"pt_moe_prep_sorted_i8");
        c->ptMoeGemvF32 = pipeline(c, c->librarySafe, @"pt_moe_gemv_f32");
        c->ptMoeWeightedReduceF32 = pipeline(c, c->librarySafe, @"pt_moe_weighted_reduce_f32");
        if (c->hasTensor) {
            auto load_pt_t = [&](NSString *nm) -> Pipeline {
                Pipeline p = pipeline(c, c->libraryTensor, nm);
                if (p && (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)) p = nil;
                return p;
            };
            c->ptGemmF16TensorK32 = load_pt_t(@"pt_gemm_f16_tensor_k32");
            c->ptGemmF16TensorFp8F1 = load_pt_t(@"pt_gemm_f16_tensor_fp8_f1");
            c->ptGemmF16TensorFp8F4 = load_pt_t(@"pt_gemm_f16_tensor_fp8_f4");
            c->ptGemmF16TensorMxfp4F1 = load_pt_t(@"pt_gemm_f16_tensor_mxfp4_f1");
            c->ptGemmF16TensorNvfp4K16 = load_pt_t(@"pt_gemm_f16_tensor_nvfp4_k16");
            c->ptMoeGroupedF16TensorK32 = load_pt_t(@"pt_moe_grouped_f16_tensor_k32");
            c->ptMoeGroupedF16TensorNvfp4K16 = load_pt_t(@"pt_moe_grouped_f16_tensor_nvfp4_k16");
            if (c->isApple10) {
                c->ptGemmW8A8Mxfp4Tensor = load_pt_t(@"pt_gemm_w8a8_mxfp4_tensor");
                c->ptGemmW8A8Nvfp4Tensor = load_pt_t(@"pt_gemm_w8a8_nvfp4_tensor");
                c->ptMoeGroupedW8A8Mxfp4Tensor = load_pt_t(@"pt_moe_grouped_w8a8_mxfp4_tensor");
                c->ptMoeGroupedW8A8Nvfp4Tensor = load_pt_t(@"pt_moe_grouped_w8a8_nvfp4_tensor");
            }
        }
        ftq_metal_bridge::ctx_flush_archives(c);
    });
    if (!c->ptDecodeF32 || !c->ptDecodeF16 || !c->ptDecodeI8 || !c->ptGetRowsF32 ||
        !c->ptGemvF32 || !c->ptGemvF16Io || !c->ptGemmF32Batched ||
        !c->ptMoeRouteMapTiles || !c->ptMoeHistPairs || !c->ptMoeScatterPairs ||
        !c->ptMoeZeroMissingF32 || !c->ptMoePrepSortedF16 || !c->ptMoePrepSortedI8 ||
        !c->ptMoeGemvF32 || !c->ptMoeWeightedReduceF32)
        return FTQ_ERROR_BACKEND;
    return FTQ_OK;
}

Buffer allocate(ftq_metal_ctx *c, size_t bytes, const void *source) {
    if (!bytes || bytes > c->device.maxBufferLength)
        return nil;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_UPLOAD, source ? bytes : 0);
#endif
    return source ? [c->device newBufferWithBytes:source length:bytes options:MTLResourceStorageModeShared]
                  : [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

static Buffer checkout_impl(const ftq_metal_ctx *c, Command cmd, size_t bytes, bool serial_split) {
    if (!c || !c->scratch_pool) return nil;
    if (serial_split) {
        auto *pool = c->scratch_pool.get();
        std::lock_guard<std::mutex> g(pool->mu);
        auto *batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, pool);
        if (batch && batch->serial_split_slot) {
            Buffer prev = batch->bufs[batch->serial_split_slot - 1];
            if (prev.length >= bytes) return prev;
        }
    }
    Buffer buf = c->scratch_pool->acquire(bytes);
    if (buf && cmd) {
        std::shared_ptr<ScratchPool> pool = c->scratch_pool;
        bool need_handler = false;
        FTQCmdScratchBatch *batch = nil;
        {
            std::lock_guard<std::mutex> g(pool->mu);
            batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, pool.get());
            if (!batch) {
                batch = [FTQCmdScratchBatch new];
                objc_setAssociatedObject(cmd, pool.get(), batch, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                need_handler = true;
            }
            batch->bufs.push_back(buf);
            if (serial_split) batch->serial_split_slot = batch->bufs.size();
        }
        if (need_handler) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                pool->recycleBatch(batch);
            }];
        }
    }
    return buf;
}

Buffer checkout_scratch(const ftq_metal_ctx *c, Command cmd, size_t bytes) {
    return checkout_impl(c, cmd, bytes, false);
}

Buffer checkout_split_planes(const ftq_metal_ctx *c, Command cmd, size_t bytes) {
    // Only reuse tracked private buffers between separate, ordered compute passes.
    // A borrowed encoder can dispatch several independent projections concurrently.
    const bool owned = cmd && !(g_borrowed_encoder.cmd == cmd && g_borrowed_encoder.enc);
    return checkout_impl(c, cmd, bytes, owned);
}

Encoder acquire_encoder(const ftq_metal_ctx *c, Command cmd, bool *out_owned, bool *out_concurrent) {
    (void)c;
    if (cmd && g_borrowed_encoder.cmd == cmd && g_borrowed_encoder.enc != nil) {
        *out_owned = false;
        *out_concurrent = g_borrowed_encoder.concurrent;
        return g_borrowed_encoder.enc;
    }
    *out_owned = true;
    *out_concurrent = false;
    return [cmd computeCommandEncoder];
}

// Threads per TG for the split-K GEMV kernels: grow SGs per TG until the grid holds about target_sgs SGs
// (memory-level parallelism for the latency-bound M=1 chain), keeping >= min_tiles_per_sg tiles per half-SG,
// 4..16 SGs, and the pipeline limit.
unsigned split_k_threads(Pipeline p, uint32_t k_tiles, uint32_t groups, uint32_t target_sgs, uint32_t min_tiles_per_sg) {
    const uint32_t g = std::max<uint32_t>(groups, 1u);
    uint32_t want = (target_sgs + g - 1u) / g;
    uint32_t nsg = std::clamp<uint32_t>(std::min<uint32_t>(want, k_tiles / min_tiles_per_sg), 4u, 16u);
    nsg = std::min<uint32_t>(nsg, uint32_t(p.maxTotalThreadsPerThreadgroup / 32u));
    return 32u * std::max<uint32_t>(nsg, 1u);
}

bool check_mtl_span(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off, size_t len, size_t align) {
    if (!buf || buf.device != dev) return false;
    if (align > 1u && (off % align) != 0u) return false;
    if (len > buf.length || off > buf.length - len) return false;
    return true;
}

bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes,
                     ptrdiff_t stride_bytes, size_t *out_span) {
    if (nrows == 0u || ncols == 0u) { *out_span = 0u; return true; }
    size_t row_bytes = 0, prev_span = 0;
    if (!ftq_internal::safe_mul_size((size_t)ncols, elem_bytes, &row_bytes)) return false;
    if (nrows > 1u) {
        if (!ftq_internal::safe_mul_size((size_t)(nrows - 1u), (size_t)stride_bytes, &prev_span)) return false;
    }
    return ftq_internal::safe_add_size(prev_span, row_bytes, out_span);
}

bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &lut, const TileRowRate *rates, uint32_t nr) {
    float max_lut = 0.0f;
    for (uint32_t i = 0u; i < lut.entries; ++i) {
        if (!std::isfinite(lut.a[i]) || !std::isfinite(lut.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(lut.a[i]), std::fabs(lut.b[i])));
    }
    if (max_lut > 65504.0f) return false;
    const uint16_t max_lut_bits = ftq_internal::fp32_to_fp16(max_lut);
    if ((max_lut_bits & 0x7C00u) == 0x7C00u) return false;
    const float max_lut_h = ftq_internal::fp16_to_fp32(max_lut_bits);
    for (uint32_t r = 0u; r < nr; ++r) {
        const uint16_t fb = rates[r].fine_bits;
        const float eff_delta = rates[r].fine_delta;
        if (fb == 0u || eff_delta == 0.0f) continue;
        if (!std::isfinite(eff_delta) || eff_delta < 6.103515625e-5f || eff_delta > 65504.0f) return false;
        const uint16_t h_delta_bits = ftq_internal::fp32_to_fp16(eff_delta);
        if ((h_delta_bits & 0x7C00u) == 0x7C00u || (h_delta_bits & 0x7FFFu) < 0x0400u) return false;
        const float h_delta = ftq_internal::fp16_to_fp32(h_delta_bits);
        const float half_range = 0.5f * float((1u << fb) - 1u);
        const uint16_t fine_prod_bits = ftq_internal::fp32_to_fp16(half_range * h_delta);
        if ((fine_prod_bits & 0x7C00u) == 0x7C00u) return false;
        const float fine_prod_h = ftq_internal::fp16_to_fp32(fine_prod_bits);
        const uint16_t unfused_bits = ftq_internal::fp32_to_fp16(max_lut_h + fine_prod_h);
        const uint16_t fused_bits = ftq_internal::fp32_to_fp16(std::fma(half_range, h_delta, max_lut_h));
        if ((unfused_bits & 0x7C00u) == 0x7C00u || (fused_bits & 0x7C00u) == 0x7C00u) return false;
    }
    return true;
}

bool metal_pt_is_decode_i8_safe(const ftq_metal_tensor *w) {
    if (!w || !w->pt.is_pt) return false;
    int8_t st = w->pt.pt_decode_i8_safe_state.load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    if (!w->payload || !w->payload.contents || !w->pt.raw_scales || !w->pt.raw_scales.contents) {
        return false;
    }
    const auto *pl = static_cast<const uint8_t *>(w->payload.contents) + w->payload_offset_bytes;
    const auto *sc = static_cast<const uint8_t *>(w->pt.raw_scales.contents) + w->pt.scales_offset_bytes;
    const bool ok = metal_pt_compute_decode_i8_safe(w->fmt, pl, sc);
    w->pt.pt_decode_i8_safe_state.store(ok ? 1 : 0, std::memory_order_release);
    return ok;
}

bool resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                        const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                        uint32_t *out_entries) {
    if (out_entries) *out_entries = 0u;
    if (!ftq_internal::is_lut_dyadic_i8_grid(lut_kind)) return true;
    const uint32_t M = ftq_internal::lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u || M > FTQ_LUT_MAX_ENTRIES) return false;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_LUT, 1);
#endif
    if (ftq_internal::is_lut_e2m1(lut_kind)) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        for (uint32_t m = 0u; m < M; ++m) {
            const uint8_t b = p[m];
            const uint8_t qa = uint8_t(ftq_internal::kE2M1DyadicLevelsI8[b & 7u]);
            const uint8_t qb = uint8_t(ftq_internal::kE2M1DyadicLevelsI8[(b >> 4u) & 7u]);
            out[m] = uint16_t(qa) | (uint16_t(qb) << 8u);
        }
    } else {
        const int8_t *p = static_cast<const int8_t *>(src);
        for (uint32_t m = 0u; m < M; ++m) {
            int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
            int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
            out[m] = uint16_t(uint8_t(qa)) | (uint16_t(uint8_t(qb)) << 8u);
        }
    }
    if (out_entries) *out_entries = M;
    return true;
}

} // namespace ftq_metal_internal

namespace {
// Uniform-rate dense pipeline set for one (nc, fine_bits, LUT size, tile count) key, cached on the context.
ftq_status specialize(ftq_metal_ctx *c, ftq_metal_tensor *w, uint16_t nc, uint16_t fb, bool var) {
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t shift = w->lutEntries == 1024 ? 21 : 22, mask = w->lutEntries - 1;
    uint32_t tiles = w->pc / 16;
    const bool has_e2m1 = (!var && w->is_e2m1 && w->lutE2M1 != nil);
    const bool gemv_e2m1 =
        has_e2m1 && (c->isApple10 ? metal_use_e2m1_clut_for_fb(fb, w->e2m1_clut_override)
                                  : (w->e2m1_clut_override == 1));
    const bool gemm_e2m1 = has_e2m1 && (w->e2m1_clut_override == 1);
    const bool allow_clut = c->isApple10 || gemv_e2m1;
    const bool use_fp4_t = has_e2m1 && w->use_fp4_tensor;
    w->bind_e2m1 = gemv_e2m1;
    w->bind_e2m1_gemm = gemm_e2m1;
    NSNumber *key = @((uint64_t(!var ? tiles : 0) << 32) | (uint64_t(gemv_e2m1 ? 1u : 0u) << 31) |
                      (uint64_t(use_fp4_t ? 1u : 0u) << 30) | (uint64_t(gemm_e2m1 ? 1u : 0u) << 29) |
                      (w->lutEntries << 10) | (nc << 4) | (fb << 1) | var);
    NSArray *pipelines = c->cache[key];
    auto make_constants = [&](bool is_e2m1_flag) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
        [v setConstantValue:&is_e2m1_flag type:MTLDataTypeBool atIndex:6];
        return v;
    };
    if (!pipelines) {
        MTLFunctionConstantValues *v_gemv = make_constants(gemv_e2m1);
        MTLFunctionConstantValues *v_gemm = (gemm_e2m1 == gemv_e2m1) ? v_gemv : make_constants(gemm_e2m1);
        MTLFunctionConstantValues *v_fp4  = gemv_e2m1 ? v_gemv : make_constants(true);
        Pipeline gemv_f32_precise = pipeline(c, c->librarySafe, @"gemv_f32_precise", v_gemv);
        const bool opt_clut_s4 = allow_clut && (!var && (fb <= 4u));
        const bool opt_clut_s8_16 = allow_clut && (!var && (gemv_e2m1 ? (fb <= 4u) : (fb <= 1u || fb == 4u)));
        const bool opt_rot_in_clut = allow_clut && (!var && (gemv_e2m1 ? (fb <= 4u) : (nc < 32u || fb <= 1u || fb == 4u)));
        Pipeline gemv_f32_opt = pipeline(c, c->libraryFast, opt_clut_s4 ? @"gemv_f32_opt_const_lut_s4" : @"gemv_f32_opt_s4", v_gemv);
        Pipeline gemv_f32_opt_s8 = pipeline(c, c->libraryFast, opt_clut_s8_16 ? @"gemv_f32_opt_const_lut_s8" : @"gemv_f32_opt_s8", v_gemv);
        Pipeline gemv_f32_opt_s16 = pipeline(c, c->libraryFast, opt_clut_s8_16 ? @"gemv_f32_opt_const_lut_s16" : @"gemv_f32_opt_s16", v_gemv);
        if (gemv_f32_opt_s8 && (gemv_f32_opt_s8.threadExecutionWidth != 32 || gemv_f32_opt_s8.maxTotalThreadsPerThreadgroup < 256))
            gemv_f32_opt_s8 = nil;
        if (gemv_f32_opt_s16 && (gemv_f32_opt_s16.threadExecutionWidth != 32 || gemv_f32_opt_s16.maxTotalThreadsPerThreadgroup < 512))
            gemv_f32_opt_s16 = nil;
        Pipeline gemv_f32_opt_rot_in = pipeline(
            c, c->libraryFast, opt_rot_in_clut ? @"gemv_f32_opt_rot_in_clut" : @"gemv_f32_opt_rot_in", v_gemv);
        Pipeline gemv_f32_precise_f32_to_f16 = pipeline(c, c->librarySafe, @"gemv_f32_precise_f32_to_f16", v_gemv);
        Pipeline gemv_f32_precise_f16_to_f32 = pipeline(c, c->librarySafe, @"gemv_f32_precise_f16_to_f32", v_gemv);
        Pipeline gemv_f32_precise_f16_io = pipeline(c, c->librarySafe, @"gemv_f32_precise_f16_io", v_gemv);
        Pipeline decode_f32_stored = pipeline(c, c->librarySafe, @"decode_f32_stored", v_gemm);
        Pipeline decode_f32_rot_in = pipeline(c, c->librarySafe, @"decode_f32_rot_in", v_gemm);
        Pipeline decode_f32_stored_T = pipeline(c, c->librarySafe, @"decode_f32_stored_T", v_gemm);
        Pipeline decode_f32_rot_in_T = pipeline(c, c->librarySafe, @"decode_f32_rot_in_T", v_gemm);
        Pipeline decode_f16_stored = pipeline(c, c->librarySafe, @"decode_f16_stored", v_gemm);
        Pipeline decode_f16_rot_in = pipeline(c, c->librarySafe, @"decode_f16_rot_in", v_gemm);
        Pipeline precompute_i8_row_params = pipeline(c, c->librarySafe, @"precompute_i8_row_params", v_gemm);
        Pipeline decode_i8_with_params = pipeline(c, c->librarySafe, @"decode_i8_with_params", v_gemm);
        Pipeline gemm_f32_batch8 = pipeline(c, c->libraryFast, @"gemm_f32_batch8", v_gemm);
        Pipeline gemm_f16_mma = pipeline(c, c->libraryFast, @"gemm_f16_mma", v_gemm);
        Pipeline gemm_f16_tensor = (c->hasTensor && c->libraryTensor)
                                       ? pipeline(c, c->libraryTensor, @"gemm_f16_tensor", v_gemm)
                                       : nil;
        if (gemm_f16_tensor && (gemm_f16_tensor.threadExecutionWidth != 32 || gemm_f16_tensor.maxTotalThreadsPerThreadgroup < 128))
            gemm_f16_tensor = nil;
        Pipeline gemm_w8a8_tensor = (c->isApple10 && c->hasTensor && c->libraryTensor)
                                        ? pipeline(c, c->libraryTensor, @"gemm_w8a8_tensor", v_gemm)
                                        : nil;
        if (gemm_w8a8_tensor && (gemm_w8a8_tensor.threadExecutionWidth != 32 || gemm_w8a8_tensor.maxTotalThreadsPerThreadgroup < 128))
            gemm_w8a8_tensor = nil;
        Pipeline gemm_fp4_tensor = (use_fp4_t && fb == 0u && c->hasFp4Tensor && c->libraryTensorFp4)
                                       ? pipeline(c, c->libraryTensorFp4, @"gemm_fp4_tensor", v_fp4)
                                       : nil;
        if (gemm_fp4_tensor && (gemm_fp4_tensor.threadExecutionWidth != 32 || gemm_fp4_tensor.maxTotalThreadsPerThreadgroup < 128))
            gemm_fp4_tensor = nil;
        Pipeline gemv_f16_fast = nil;
        if (!var) {
            gemv_f16_fast = pipeline(c, c->libraryFast, @"gemv_f16_fast", v_gemv);
            if (!gemv_f16_fast) return FTQ_ERROR_BACKEND;
            if (gemv_f16_fast.threadExecutionWidth != 32 || gemv_f16_fast.maxTotalThreadsPerThreadgroup < 512)
                return FTQ_ERROR_UNSUPPORTED;
        }
        if (!gemv_f32_opt || !gemv_f32_opt_rot_in || !gemv_f32_precise ||
            !gemv_f32_precise_f32_to_f16 || !gemv_f32_precise_f16_to_f32 || !gemv_f32_precise_f16_io ||
            !gemm_f32_batch8 || !gemm_f16_mma ||
            !decode_f32_stored || !decode_f32_rot_in ||
            !decode_f32_stored_T || !decode_f32_rot_in_T ||
            !decode_f16_stored || !decode_f16_rot_in ||
            !precompute_i8_row_params || !decode_i8_with_params)
            return FTQ_ERROR_BACKEND;
        if (gemv_f32_opt.threadExecutionWidth != 32 || gemv_f32_opt.maxTotalThreadsPerThreadgroup < 128 ||
            gemv_f32_opt_rot_in.threadExecutionWidth != 32 || gemv_f32_opt_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            gemv_f32_precise.threadExecutionWidth != 32 || gemv_f32_precise.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f32_to_f16.threadExecutionWidth != 32 || gemv_f32_precise_f32_to_f16.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_to_f32.threadExecutionWidth != 32 || gemv_f32_precise_f16_to_f32.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_io.threadExecutionWidth != 32 || gemv_f32_precise_f16_io.maxTotalThreadsPerThreadgroup < 256 ||
            gemm_f32_batch8.threadExecutionWidth != 32 || gemm_f32_batch8.maxTotalThreadsPerThreadgroup < 256 ||
            gemm_f16_mma.threadExecutionWidth != 32 || gemm_f16_mma.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored.threadExecutionWidth != 32 || decode_f32_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in.threadExecutionWidth != 32 || decode_f32_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored_T.threadExecutionWidth != 32 || decode_f32_stored_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in_T.threadExecutionWidth != 32 || decode_f32_rot_in_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_stored.threadExecutionWidth != 32 || decode_f16_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_rot_in.threadExecutionWidth != 32 || decode_f16_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            precompute_i8_row_params.threadExecutionWidth != 32 || precompute_i8_row_params.maxTotalThreadsPerThreadgroup < 256 ||
            decode_i8_with_params.threadExecutionWidth != 32 || decode_i8_with_params.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_ERROR_UNSUPPORTED;
        pipelines = @[ gemv_f32_precise, gemv_f32_precise_f32_to_f16,
                       gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                       decode_f32_stored, decode_f32_rot_in,
                       decode_f32_stored_T, decode_f32_rot_in_T,
                       decode_f16_stored, decode_f16_rot_in,
                       precompute_i8_row_params, decode_i8_with_params,
                       gemm_f32_batch8, gemv_f32_opt, gemm_f16_mma,
                       (gemm_f16_tensor ? (id)gemm_f16_tensor : (id)[NSNull null]),
                       (gemv_f16_fast ? (id)gemv_f16_fast : (id)[NSNull null]),
                       gemv_f32_opt_rot_in,
                       (gemm_w8a8_tensor ? (id)gemm_w8a8_tensor : (id)[NSNull null]),
                       (gemv_f32_opt_s8 ? (id)gemv_f32_opt_s8 : (id)[NSNull null]),
                       (gemv_f32_opt_s16 ? (id)gemv_f32_opt_s16 : (id)[NSNull null]),
                       (gemm_fp4_tensor ? (id)gemm_fp4_tensor : (id)[NSNull null]) ];
        c->cache[key] = pipelines;
    }
    w->gemv_f32_precise = pipelines[0];
    w->gemv_f32_precise_f32_to_f16 = pipelines[1];
    w->gemv_f32_precise_f16_to_f32 = pipelines[2];
    w->gemv_f32_precise_f16_io = pipelines[3];
    w->decode_f32_stored = pipelines[4];
    w->decode_f32_rot_in = pipelines[5];
    w->decode_f32_stored_T = pipelines[6];
    w->decode_f32_rot_in_T = pipelines[7];
    w->decode_f16_stored = pipelines[8];
    w->decode_f16_rot_in = pipelines[9];
    w->precompute_i8_row_params = pipelines[10];
    w->decode_i8_with_params = pipelines[11];
    w->gemm_f32_batch8 = pipelines[12];
    w->gemv_f32_opt[0] = pipelines[13];
    w->gemm_f16_mma = pipelines[14];
    w->gemm_f16_tensor = (pipelines[15] != [NSNull null]) ? pipelines[15] : nil;
    w->gemv_f16_fast = (pipelines[16] != [NSNull null]) ? pipelines[16] : nil;
    w->gemv_f32_opt_rot_in = pipelines[17];
    w->gemm_w8a8_tensor = (pipelines[18] != [NSNull null]) ? pipelines[18] : nil;
    w->gemv_f32_opt[1] = (pipelines[19] != [NSNull null]) ? pipelines[19] : nil;
    w->gemv_f32_opt[2] = (pipelines[20] != [NSNull null]) ? pipelines[20] : nil;
    w->gemm_fp4_tensor = (pipelines[21] != [NSNull null]) ? pipelines[21] : nil;
    // The shared cache key omits N, rotation and scale safety. Extend the entry
    // only on the first eligible bind, even if an earlier tensor used the same K.
    const uint32_t n = w->fmt.rows, k = w->fmt.cols;
    // Keep the ordinary pipeline when the optional wide group exceeds device limits.
    // Small K/V projections need one tile row per group to keep enough groups in flight.
    // 6144 rows cover packed QKV (4096 + 1024 + 1024) with a single input sign vector.
    const bool wide_shape = (k == 2560 && (n == 1024 || n == 4096 || n == 6144 || n == 9728)) ||
                            (n == 2560 && (k == 4096 || k == 9728));
    auto bind_swiglu = [&](bool shared, uint32_t groups, uint32_t order) {
        NSNumber *ffn_key = @((uint64_t(tiles) << 32) | (uint64_t(nc) << 16) | (fb << 8) | (uint64_t(1 + shared) << 56));
        Pipeline ffn = c->rotGemvCache[ffn_key];
        if (!ffn) {
            MTLFunctionConstantValues *v = make_constants(false);
            [v setConstantValue:&order type:MTLDataTypeUInt atIndex:10];
            [v setConstantValue:&shared type:MTLDataTypeBool atIndex:12];
            [v setConstantValue:&groups type:MTLDataTypeUInt atIndex:13];
            ffn = pipeline(c, c->libraryFast, @"gemv_swiglu_rot", v);
            if (ffn) c->rotGemvCache[ffn_key] = ffn;
        }
        if (ffn && ffn.threadExecutionWidth == 32 && ffn.maxTotalThreadsPerThreadgroup >= 32u * groups &&
            ffn.staticThreadgroupMemoryLength + k * sizeof(float) <= c->device.maxThreadgroupMemoryLength) {
            w->rot_swiglu[shared] = ffn;
            w->rot_swiglu_groups[shared] = groups;
        }
    };
    // On 10-core M4, stage the rotated input once instead of repeating its
    // FWHT in every output group. These shapes retain four K splits in both paths.
    if (!var && wide_shape && n != 1024 && c->gpuCores == 10u && [c->name isEqualToString:@"Apple M4"] &&
        w->fmt.flags == FTQ_FLAG_ROT_BOTH_128 &&
        (w->fmt.lut_kind == FTQ_LUT_INT8_1024 || w->fmt.lut_kind == FTQ_LUT_FP16_1024)) {
        w->gemv_f32_opt_rot_in = nil;
        // Only fuse shared rotations at the measured 3 and 4 bpw rates.
        if (n == 9728 && (w->fmt.rate_q3 == 24 || w->fmt.rate_q3 == 32)) {
            bind_swiglu(true, 16u, 1u);
        }
    }
    if (!var && wide_shape && [c->name isEqualToString:@"Apple M5 Ultra"] &&
        w->fmt.flags == FTQ_FLAG_ROT_BOTH_128 &&
        (w->fmt.lut_kind == FTQ_LUT_INT8_1024 || w->fmt.lut_kind == FTQ_LUT_FP16_1024)) {
        const uint32_t rows = n == 1024 ? 1u : 2u;
        const uint32_t sgs = k == 2560 ? 20u : 32u;
        NSNumber *rot_key = @((uint64_t(tiles) << 32) | (uint64_t(nc) << 16) | (fb << 8) | rows);
        Pipeline wide = c->rotGemvCache[rot_key];
        if (!wide) {
            MTLFunctionConstantValues *v = make_constants(false);
            [v setConstantValue:&rows type:MTLDataTypeUInt atIndex:8];
            [v setConstantValue:&sgs type:MTLDataTypeUInt atIndex:9];
            wide = pipeline(c, c->libraryFast, @"gemv_f32_rot_wide", v);
            if (wide) c->rotGemvCache[rot_key] = wide;
        }
        if (wide && wide.threadExecutionWidth == 32 && wide.maxTotalThreadsPerThreadgroup >= 32u * sgs &&
            wide.staticThreadgroupMemoryLength + sgs * 128u * sizeof(float) <= c->device.maxThreadgroupMemoryLength) {
            w->gemv_f32_opt_rot_in = wide;
            w->rot_tile_rows = rows;
            w->rot_threads = 32u * sgs;
            if (n == 9728 && k == 2560) {
                const bool low = w->fmt.rate_q3 < 48;
                bind_swiglu(false, 20u, low ? 1u : 2u);
                bind_swiglu(true, low ? 32u : 20u, 2u);
            }
        }
    }
    const uint32_t split_min_n = (c->gpuCores < 64u) ? 512u : 1024u;
    const bool measured = wide_shape ||
                          (k >= 1024u && n >= split_min_n && (k % 128u) == 0u && (n % 128u) == 0u);
    if (measured && w->gemm_f16_tensor && c->fwht128SplitK && w->fp16_mma_safe &&
        !var && nc <= 48u && fb <= 2u && mask == 1023 &&
        w->fmt.flags == FTQ_FLAG_ROT_BOTH_128 &&
        (w->fmt.lut_kind == FTQ_LUT_INT8_1024 || w->fmt.lut_kind == FTQ_LUT_FP16_1024 ||
         w->fmt.lut_kind == FTQ_LUT_E2M1_1024)) {
        constexpr NSUInteger first = 22;
        if (pipelines.count == first) {
            NSMutableArray *extended = [pipelines mutableCopy];
            MTLFunctionConstantValues *v = make_constants(gemm_e2m1);
            NSString *names[] = {@"gemm_f16_split_k16", @"gemm_f16_split_k32",
                                 @"gemm_f16_split_k64", @"gemm_f16_split_k96"};
            for (unsigned i = 0; i < 4; ++i) {
                Pipeline p = (i != 3 || k == 2560) ? pipeline(c, c->libraryTensor, names[i], v) : nil;
                if (p && (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)) p = nil;
                [extended addObject:(p ? (id)p : (id)[NSNull null])];
            }
            c->cache[key] = pipelines = [extended copy];
        }
        for (unsigned i = 0; i < 4; ++i)
            w->gemm_f16_split_k[i] = pipelines[first + i] != [NSNull null] ? pipelines[first + i] : nil;
    }
    ftq_metal_bridge::ctx_flush_archives(c);
    return FTQ_OK;
}

// Row-tile linear pipelines for one (nc, fine_bits, LUT size) key, cached next to the dense sets.
// On failure the tensor keeps gather and decode; only linear reports FTQ_ERROR_UNSUPPORTED.
static void specialize_row_tile(ftq_metal_ctx *c, ftq_metal_tensor *w) {
    std::lock_guard<std::mutex> guard(c->lock);
    NSNumber *key = @((1ull << 63) | (uint64_t(w->lutEntries) << 16) | (uint64_t(w->row_tile_nc) << 8) | w->row_tile_fb);
    NSArray *pipelines = c->cache[key];
    if (!pipelines) {
        const uint32_t shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u, mask = w->lutEntries - 1u;
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&w->row_tile_nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&w->row_tile_fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        NSMutableArray *built = [NSMutableArray new];
        for (NSString *name in @[ @"gemm_row128_f32_m1", @"gemm_row128_f32_m2", @"gemm_row128_f32_m4", @"gemm_row128_f32_m8" ]) {
            Pipeline p = pipeline(c, c->libraryFast, name, v);
            if (!p || p.threadExecutionWidth != 32u || p.maxTotalThreadsPerThreadgroup < 256u) return;
            [built addObject:p];
        }
        c->cache[key] = pipelines = built;
        ftq_metal_bridge::archive_flush(c->archiveFast);
    }
    for (unsigned i = 0u; i < 4u; ++i) w->gemm_row128[i] = pipelines[i];
}

ftq_status populate_tensor_metadata(ftq_metal_ctx *c, ftq_metal_tensor *w, const ftq_tensor &tv) {
    const uint32_t pr = w->pr, pc = w->pc;
    w->is_row_tile = (tv.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    w->scales = allocate(c, size_t(pr) * 4u);
    w->i8_params[0] = std::make_shared<I8RowParamsCache>();
    w->i8_params[1] = std::make_shared<I8RowParamsCache>();
    if (!w->scales || !w->i8_params[0] || !w->i8_params[1])
        return FTQ_ERROR_OUT_OF_MEMORY;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_UPLOAD, size_t(pr) * sizeof(float));
#endif
    const bool var = (tv.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut);
#endif
    w->may_have_i8_grid_overflow = false;
    w->has_actual_i8_overflow = false;
    ftq_rate_spec spec{};
    uint32_t nr = 0u;
    TileRowRate *tile_row_rates = nullptr;
    if (w->is_row_tile) {
        ftq_rate_info(tv.fmt.rate_q3, &spec);
        w->row_tile_nc = spec.nc;
        w->row_tile_fb = spec.fine_bits;
        w->row_tile_bytes = 2u * uint32_t(tv.fmt.rate_q3);
        w->row_tile_delta = (tv.fmt.fine_delta > 0.0f) ? tv.fmt.fine_delta : spec.default_delta;
        w->packed_payload_bytes = size_t(pr) * size_t(pc / FTQ_ROW_TILE_COLS) * size_t(w->row_tile_bytes);
        w->i8_grid_mode = i8_grid_none_eligible;
    } else {
        w->tile_row_rates = allocate(c, size_t(pr / 16u) * sizeof(TileRowRate));
        w->tile_row_i8_grid_eligible = allocate(c, size_t(pr / 16u));
        if (!w->tile_row_rates || !w->tile_row_i8_grid_eligible)
            return FTQ_ERROR_OUT_OF_MEMORY;
        nr = pr / 16u;
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, size_t(nr) * (sizeof(TileRowRate) + 1u));
#endif
        uint32_t num_eligible_tile_rows = 0u;
        tile_row_rates = static_cast<TileRowRate *>(w->tile_row_rates.contents);
        auto *host_tile_row_i8_grid_eligible = static_cast<uint8_t *>(w->tile_row_i8_grid_eligible.contents);
        for (uint32_t i = 0u; i < nr; ++i) {
            ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
            const float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
            const float eff_delta = delta > 0.0f ? delta : spec.default_delta;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                tv.fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[i] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
#else
            host_tile_row_i8_grid_eligible[i] = ftq_internal::is_tile_row_i8_grid_eligible(
                tv.fmt.lut_kind, spec.fine_bits, eff_delta) ? 1u : 0u;
#endif
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[i];
            tile_row_rates[i] = {w->packed_payload_bytes / 4u, eff_delta, spec.nc, spec.fine_bits};
            w->packed_payload_bytes += size_t(pc / 16u) * spec.tile_bytes;
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr)
                              ? i8_grid_all_eligible
                              : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
    }
    for (uint32_t i = 0u; i < pr; ++i)
        static_cast<float *>(w->scales.contents)[i] = ftq_internal::load_row_scale(&tv, i);
    const bool custom_lut = (tv.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
    w->is_e2m1 = ftq_internal::is_lut_e2m1(tv.fmt.lut_kind);
    w->bind_e2m1 = false;
    w->bind_e2m1_gemm = false;
    w->use_fp4_tensor = w->is_e2m1 && metal_use_fp4_tensor();
    w->e2m1_clut_override = metal_env_e2m1_clut_override();

    ftq_internal::PairLutF32 lut;
    ftq_internal::resolve_lut_f32(&tv, lut);

    if (!custom_lut) {
        std::lock_guard<std::mutex> guard(c->lock);
        const ftq_metal_ctx::BuiltinLutBufEntry *hit = nullptr;
        for (const auto &ent : c->builtin_luts) {
            if (ent.kind == tv.fmt.lut_kind && ent.lut_id == tv.fmt.lut_id && ent.lut_ver == tv.fmt.lut_version) {
                hit = &ent;
                break;
            }
        }
        if (!hit) {
            ftq_metal_ctx::BuiltinLutBufEntry ent{};
            ent.kind = tv.fmt.lut_kind;
            ent.lut_id = tv.fmt.lut_id;
            ent.lut_ver = tv.fmt.lut_version;
            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
            ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, nullptr, lut_h2, &ent.entries,
                                                tv.fmt.lut_id, tv.fmt.lut_version);
            ent.lut_hash = metal_hash_bytes_fnv1a(lut_h2, size_t(ent.entries) * sizeof(uint32_t));
            ent.lutHalf2 = allocate(c, size_t(ent.entries) * sizeof(uint32_t), lut_h2);
            if (w->is_e2m1) {
                const void *raw_e2m1 = ftq_builtin_lut_resolve(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version);
                if (!raw_e2m1) return FTQ_ERROR_UNSUPPORTED;
                ent.lutE2M1 = allocate(c, FTQ_LUT_FIB1024, raw_e2m1);
                if (!ent.lutE2M1) return FTQ_ERROR_OUT_OF_MEMORY;
            }
            ent.lut32 = allocate(c, size_t(lut.entries) * 2u * sizeof(float));
            if (!ent.lut32 || !ent.lutHalf2) return FTQ_ERROR_OUT_OF_MEMORY;
#ifdef FTQ_TEST_COUNTERS
            ftq_test_add(FTQ_TEST_UPLOAD, size_t(lut.entries) * 2u * sizeof(float));
#endif
            auto *pairs = static_cast<float *>(ent.lut32.contents);
            for (uint32_t i = 0u; i < lut.entries; ++i) {
                pairs[2u * i] = lut.a[i];
                pairs[2u * i + 1u] = lut.b[i];
            }
            if (ftq_internal::is_lut_dyadic_i8_grid(tv.fmt.lut_kind)) {
                uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
                uint32_t i8_entries = 0u;
                if (!resolve_lut_i8_u16(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version,
                                        nullptr, lut_i8, &i8_entries))
                    return FTQ_ERROR_UNSUPPORTED;
                if (i8_entries > 0u) {
                    ent.lutI8 = allocate(c, size_t(i8_entries) * sizeof(uint16_t), lut_i8);
                    if (!ent.lutI8) return FTQ_ERROR_OUT_OF_MEMORY;
                }
            }
            c->builtin_luts.push_back(ent);
            hit = &c->builtin_luts.back();
        }
        w->lutEntries = hit->entries;
        w->lut_hash = hit->lut_hash;
        w->lutHalf2 = hit->lutHalf2;
        w->lutE2M1 = hit->lutE2M1;
        w->lut32 = hit->lut32;
        w->lutI8 = hit->lutI8;
    } else {
        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, tv.lut, lut_h2, &w->lutEntries,
                                            tv.fmt.lut_id, tv.fmt.lut_version);
        w->lut_hash = metal_hash_bytes_fnv1a(lut_h2, size_t(w->lutEntries) * sizeof(uint32_t));
        w->lutHalf2 = allocate(c, w->lutEntries * sizeof(uint32_t), lut_h2);
        if (w->is_e2m1) {
            if (!tv.lut) return FTQ_ERROR_UNSUPPORTED;
            w->lutE2M1 = allocate(c, FTQ_LUT_FIB1024, tv.lut);
            if (!w->lutE2M1) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        w->lut32 = allocate(c, lut.entries * 2u * sizeof(float));
        if (!w->lut32 || !w->lutHalf2)
            return FTQ_ERROR_OUT_OF_MEMORY;
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, lut.entries * 2u * sizeof(float));
#endif
        auto *pairs = static_cast<float *>(w->lut32.contents);
        for (uint32_t i = 0u; i < lut.entries; ++i) {
            pairs[2u * i] = lut.a[i];
            pairs[2u * i + 1u] = lut.b[i];
        }
        if (ftq_internal::is_lut_dyadic_i8_grid(tv.fmt.lut_kind)) {
            uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
            uint32_t i8_entries = 0u;
            if (!resolve_lut_i8_u16(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version,
                                    tv.lut, lut_i8, &i8_entries))
                return FTQ_ERROR_UNSUPPORTED;
            if (i8_entries > 0u) {
                w->lutI8 = allocate(c, size_t(i8_entries) * sizeof(uint16_t), lut_i8);
                if (!w->lutI8) return FTQ_ERROR_OUT_OF_MEMORY;
            }
        }
    }
    // Reached without holding c->lock: the specialization takes it again.
    if (w->is_row_tile) {
        w->fp16_mma_safe = false;
        w->w8a8_eligible = false;
        specialize_row_tile(c, w);
        return FTQ_OK;
    }
    w->fp16_mma_safe = check_fp16_mma_safe(lut, tile_row_rates, nr);
    w->w8a8_eligible = false;
    return specialize(c, w, var ? 0u : spec.nc, var ? 0u : spec.fine_bits, var);
}

ftq_status finalize_w8a8_eligibility(ftq_metal_ctx *c, ftq_metal_tensor *w) {
    w->w8a8_eligible = false;
    w->has_actual_i8_overflow = false;
    if (w->is_row_tile || w->i8_grid_mode != i8_grid_all_eligible || w->lutI8 == nil)
        return FTQ_OK;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    if (!w->may_have_i8_grid_overflow) {
        w->w8a8_eligible = true;
        return FTQ_OK;
    }
    const uint32_t ovf_rows = w->outSigns ? w->pr : w->fmt.rows;
    const uint32_t ovf_cols = w->inSigns ? w->pc : w->fmt.cols;
    const uint32_t ovf_tr = (ovf_rows + 15u) / 16u;
    if (ovf_tr == 0u || ovf_cols == 0u || w->lutEntries == 0u) {
        w->w8a8_eligible = true;
        return FTQ_OK;
    }
    Buffer ovf_buf = allocate(c, sizeof(uint32_t));
    if (!ovf_buf)
        return FTQ_ERROR_OUT_OF_MEMORY;
    *static_cast<uint32_t *>(ovf_buf.contents) = 0u;
    Command cmd = [c->queue commandBuffer];
    Encoder enc = [cmd computeCommandEncoder];
    if (!cmd || !enc)
        return FTQ_ERROR_BACKEND;
    const uint32_t lshift = (w->lutEntries == 1024u) ? 21u : 22u;
    const uint32_t lmask = w->lutEntries - 1u;
    const uint32_t cfg[4] = {ovf_rows, ovf_cols, lshift, lmask};
    [enc setComputePipelineState:c->checkI8ActualOverflow];
    [enc setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [enc setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [enc setBuffer:w->lutI8 offset:0 atIndex:2];
    [enc setBuffer:ovf_buf offset:0 atIndex:3];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ovf_tr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        return FTQ_ERROR_BACKEND;
    w->has_actual_i8_overflow = (*static_cast<const uint32_t *>(ovf_buf.contents) != 0u);
    w->w8a8_eligible = !w->has_actual_i8_overflow;
    return FTQ_OK;
#else
    (void)c;
    w->w8a8_eligible = true;
    return FTQ_OK;
#endif
}
} // namespace

static uint32_t query_metal_gpu_cores(id<MTLDevice> dev, bool is_apple10) {
    const uint32_t fallback = is_apple10 ? 80u : 10u;
    if (!dev) return fallback;
    io_iterator_t iter = 0;
    mach_port_t main_port = 0;
#if defined(MAC_OS_VERSION_12_0) && MAC_OS_X_VERSION_MAX_ALLOWED >= MAC_OS_VERSION_12_0
    if (@available(macOS 12.0, *)) {
        main_port = kIOMainPortDefault;
    }
#endif
    if (IOServiceGetMatchingServices(main_port, IOServiceMatching("AGXAccelerator"), &iter) != KERN_SUCCESS || !iter) {
        return fallback;
    }
    const uint64_t target_reg_id = dev.registryID;
    uint32_t first_cores = 0u;
    uint32_t matched_cores = 0u;
    for (io_object_t svc = IOIteratorNext(iter); svc != 0; svc = IOIteratorNext(iter)) {
        uint64_t entry_id = 0u;
        const bool id_ok = (IORegistryEntryGetRegistryEntryID(svc, &entry_id) == KERN_SUCCESS);
        CFTypeRef prop = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (prop) {
            int32_t val = 0;
            if (CFGetTypeID(prop) == CFNumberGetTypeID() &&
                CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt32Type, &val) && val > 0) {
                const uint32_t cores = static_cast<uint32_t>(val);
                if (first_cores == 0u) first_cores = cores;
                if (id_ok && entry_id == target_reg_id) matched_cores = cores;
            }
            CFRelease(prop);
        }
        IOObjectRelease(svc);
        if (matched_cores > 0u) break;
    }
    IOObjectRelease(iter);
    if (matched_cores > 0u) return matched_cores;
    return first_cores > 0u ? first_cores : fallback;
}

static ftq_status create_ctx_for_device(id<MTLDevice> dev, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!dev)
        return FTQ_ERROR_UNSUPPORTED;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_ctx> c(new (std::nothrow) ftq_metal_ctx{});
        if (!c)
            return FTQ_ERROR_OUT_OF_MEMORY;
        c->device = dev;
        c->name = c->device.name;
        c->isApple10 = [c->device supportsFamily:(MTLGPUFamily)1010];
        c->gpuCores = query_metal_gpu_cores(c->device, c->isApple10);
        c->queue = [c->device newCommandQueue];
        c->cache = [NSMutableDictionary new];
        c->rotGemvCache = [NSMutableDictionary new];
        c->scratch_pool = std::make_shared<ScratchPool>();
        c->scratch_pool->device = dev;
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSString *mainSource = [NSString stringWithFormat:@"%s\n%s%s", kShaderCommon, kShaderCore, kShaderGemmMoe];
        if (!ftq_metal_bridge::compile_pair(dev, mainSource, options, c->librarySafe, c->libraryFast, "core"))
            return FTQ_ERROR_BACKEND;
        c->archiveSafe = ftq_metal_bridge::archive_open(dev, "core", mainSource, "safe");
        c->archiveFast = ftq_metal_bridge::archive_open(c->device, "core", mainSource, "fast");
        if ((c->isApple10 || [c->device supportsFamily:(MTLGPUFamily)1009]) &&
            [c->device supportsFamily:(MTLGPUFamily)5002]) {
            MTLCompileOptions *tOpts = [MTLCompileOptions new];
            tOpts.languageVersion = (MTLLanguageVersion)(4u << 16);
            if (@available(macOS 15.0, *)) {
                tOpts.mathMode = MTLMathModeSafe;
                tOpts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
            NSString *tensorSource = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShaderTensor];
            NSError *tErr = nil;
            const char *tOptsTag = "t40s";
            id<MTLLibrary> tLib = ftq_metal_bridge::load_library(dev, "tensor_safe", tensorSource, tOpts, &tErr);
            if (!tLib) {
                NSLog(@"FTQ Metal tensor shader compilation with Safe math failed (%@), retrying with default math options", tErr);
                MTLCompileOptions *tFallbackOpts = [MTLCompileOptions new];
                tFallbackOpts.languageVersion = (MTLLanguageVersion)(4u << 16);
                tErr = nil;
                tOptsTag = "t40f";
                tLib = [c->device newLibraryWithSource:tensorSource options:tFallbackOpts error:&tErr];
            }
            if (tLib) {
                c->archiveTensor = ftq_metal_bridge::archive_open(c->device, "tensor", tensorSource, tOptsTag);
                Pipeline groupedT = ftq_metal_bridge::archive_pipeline(c->archiveTensor, c->device, tLib, @"moe_grouped_f16_tensor", nil, 0u);
                if (groupedT && groupedT.threadExecutionWidth == 32 && groupedT.maxTotalThreadsPerThreadgroup >= 128) {
                    c->libraryTensor = tLib;
                    c->moeGroupedF16Tensor = groupedT;
                    if (c->isApple10) {
                        Pipeline groupedW8 = pipeline(c.get(), tLib, @"moe_grouped_w8a8_tensor");
                        if (groupedW8 && groupedW8.threadExecutionWidth == 32 &&
                            groupedW8.maxTotalThreadsPerThreadgroup >= 128)
                            c->moeGroupedW8A8Tensor = groupedW8;
                    }
                    c->hasTensor = true;

                    // Optional Metal 4.1 native metal_fp4_e2m1_format NAX matmul2d library (Apple10 / M5 family only).
                    if (c->isApple10) {
                        MTLCompileOptions *fp4Opts = [MTLCompileOptions new];
                        fp4Opts.languageVersion = (MTLLanguageVersion)((4u << 16) | 1u);
                        if (@available(macOS 15.0, *)) {
                            fp4Opts.mathMode = MTLMathModeSafe;
                            fp4Opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
                        }
                        NSString *fp4Source = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShaderTensorFp4];
                        NSError *fp4Err = nil;
                        const char *fp4OptsTag = "t41s";
                        id<MTLLibrary> fp4Lib = ftq_metal_bridge::load_library(dev, "fp4_safe", fp4Source, fp4Opts, &fp4Err);
                        if (!fp4Lib) {
                            MTLCompileOptions *fp4Fallback = [MTLCompileOptions new];
                            fp4Fallback.languageVersion = (MTLLanguageVersion)((4u << 16) | 1u);
                            fp4Err = nil;
                            fp4OptsTag = "t41f";
                            fp4Lib = [c->device newLibraryWithSource:fp4Source options:fp4Fallback error:&fp4Err];
                        }
                        if (fp4Lib) {
                            c->libraryTensorFp4 = fp4Lib;
                            c->archiveTensorFp4 = ftq_metal_bridge::archive_open(c->device, "tensor_fp4", fp4Source, fp4OptsTag);
                            c->hasFp4Tensor = true;
                        }
                    }
                }
            } else if (tErr) {
                NSLog(@"FTQ Metal tensor shader compilation: %@", tErr);
            }
        }
        c->fwht = pipeline(c.get(), c->librarySafe, @"fwht128_f32");
        c->fwht16 = pipeline(c.get(), c->librarySafe, @"fwht128_f16");
        c->fwhtColsF32 = pipeline(c.get(), c->librarySafe, @"fwht128_cols_f32");
        c->fwhtColsFromTToF16 = pipeline(c.get(), c->librarySafe, @"fwht128_batch_cols_from_T_to_f16");
        c->f16ToF32Pad = pipeline(c.get(), c->librarySafe, @"f16_to_f32_pad");
        c->f16ToF32PadFwht = pipeline(c.get(), c->librarySafe, @"f16_to_f32_pad_fwht");
        c->fwht128F32ToF16 = pipeline(c.get(), c->librarySafe, @"fwht128_f32_to_f16");
        c->f32Pad = pipeline(c.get(), c->librarySafe, @"f32_pad");
        c->f32PadFwht = pipeline(c.get(), c->librarySafe, @"f32_pad_fwht");
        c->fwht128F32Crop = pipeline(c.get(), c->librarySafe, @"fwht128_f32_crop");
        c->f32StridedPadFwhtBatch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_batch");
        c->f32StridedPadFwhtScaleF16Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_scale_f16_batch");
        c->fwht128BatchF32CropStrided = pipeline(c.get(), c->librarySafe, @"fwht128_batch_f32_crop_strided");
        if (c->hasTensor) {
            Pipeline post = pipeline(c.get(), c->librarySafe, @"fwht128_split_k");
            if (post && post.threadExecutionWidth == 32 && post.maxTotalThreadsPerThreadgroup >= 256)
                c->fwht128SplitK = post;
        }
        c->f32Copy2d = pipeline(c.get(), c->librarySafe, @"f32_copy_2d");
        c->moeFwhtPrePairsF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_pre_pairs_f32");
        c->moeFwhtPreUniqueF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_pre_unique_f32");
        c->moeGemmF32Pairs = pipeline(c.get(), c->librarySafe, @"moe_gemm_f32_pairs");
        c->moeGemmF32PairsNorot = pipeline(c.get(), c->librarySafe, @"moe_gemm_f32_pairs_norot");
        c->moeFwhtPostPairsF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_post_pairs_f32");
        c->moeZeroU32 = pipeline(c.get(), c->libraryFast, @"moe_zero_u32");
        c->moeHistPairs = pipeline(c.get(), c->libraryFast, @"moe_hist_pairs");
        c->moeScanEmitTiles = pipeline(c.get(), c->libraryFast, @"moe_scan_emit_tiles");
        c->moeScatterPairs = pipeline(c.get(), c->libraryFast, @"moe_scatter_pairs");
        c->moeRouteMapTiles = pipeline(c.get(), c->libraryFast, @"moe_route_map_tiles");
        c->moePrepSortedF16 = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_f16");
        c->moeZeroMissingF32 = pipeline(c.get(), c->libraryFast, @"moe_zero_missing_f32");
        c->moeGroupedF16Mma = pipeline(c.get(), c->libraryFast, @"moe_grouped_f16_mma");
        c->moeFwhtPostSortedF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_post_sorted_f32");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        c->checkI8ActualOverflow = pipeline(c.get(), c->librarySafe, @"check_i8_actual_overflow");
#endif
        c->moeCache = [NSMutableDictionary new];
        // Optional unrotated single-pass activation prep (falls back to the rotation-capable kernels when absent).
        c->f32StridedPadScaleF16Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_scale_f16_batch");
        c->moePrepSortedF16Norot = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_f16_norot");
        c->f32StridedPadFwhtScaleI8Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_scale_i8_batch");
        c->f32StridedPadScaleI8Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_scale_i8_batch");
        c->moePrepSortedI8 = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_i8");
        c->moePrepSortedI8Norot = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_i8_norot");
        c->decodeRow128F32 = pipeline(c.get(), c->librarySafe, @"decode_row128_f32");
        c->decodeRow128F16 = pipeline(c.get(), c->librarySafe, @"decode_row128_f16");
        c->getRowsRow128F32 = pipeline(c.get(), c->librarySafe, @"get_rows_row128_f32");
        c->getRowsTile16F32 = pipeline(c.get(), c->librarySafe, @"get_rows_tile16_f32");
        c->f16Copy1d = pipeline(c.get(), c->librarySafe, @"f16_copy_1d");
        c->f32CopyMoeX = pipeline(c.get(), c->librarySafe, @"f32_copy_moe_x");
        if (c->f32StridedPadScaleF16Batch && (c->f32StridedPadScaleF16Batch.threadExecutionWidth != 32 ||
                                              c->f32StridedPadScaleF16Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadScaleF16Batch = nil;
        if (c->moePrepSortedF16Norot && (c->moePrepSortedF16Norot.threadExecutionWidth != 32 ||
                                         c->moePrepSortedF16Norot.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedF16Norot = nil;
        if (c->f32StridedPadFwhtScaleI8Batch && (c->f32StridedPadFwhtScaleI8Batch.threadExecutionWidth != 32 ||
                                                  c->f32StridedPadFwhtScaleI8Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadFwhtScaleI8Batch = nil;
        if (c->f32StridedPadScaleI8Batch && (c->f32StridedPadScaleI8Batch.threadExecutionWidth != 32 ||
                                              c->f32StridedPadScaleI8Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadScaleI8Batch = nil;
        if (c->moePrepSortedI8 && (c->moePrepSortedI8.threadExecutionWidth != 32 ||
                                   c->moePrepSortedI8.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedI8 = nil;
        if (c->moePrepSortedI8Norot && (c->moePrepSortedI8Norot.threadExecutionWidth != 32 ||
                                        c->moePrepSortedI8Norot.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedI8Norot = nil;
        if (!c->queue || !c->fwht || !c->fwht16 || !c->fwhtColsF32 ||
            !c->fwhtColsFromTToF16 || !c->f16ToF32Pad || !c->f16ToF32PadFwht || !c->fwht128F32ToF16 ||
            !c->f32Pad || !c->f32PadFwht || !c->fwht128F32Crop ||
            !c->f32StridedPadFwhtBatch || !c->f32StridedPadFwhtScaleF16Batch || !c->fwht128BatchF32CropStrided ||
            !c->f32Copy2d || !c->moeFwhtPrePairsF32 || !c->moeFwhtPreUniqueF32 || !c->moeGemmF32Pairs || !c->moeGemmF32PairsNorot ||
            !c->moeFwhtPostPairsF32 ||
            !c->moeZeroU32 || !c->moeHistPairs || !c->moeScanEmitTiles || !c->moeScatterPairs || !c->moeRouteMapTiles ||
            !c->moePrepSortedF16 || !c->moeZeroMissingF32 || !c->moeGroupedF16Mma || !c->moeFwhtPostSortedF32 ||
            !c->decodeRow128F32 || !c->decodeRow128F16 || !c->getRowsRow128F32 || !c->getRowsTile16F32 ||
            !c->f16Copy1d || !c->f32CopyMoeX
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            || !c->checkI8ActualOverflow
#endif
            )
            return FTQ_ERROR_BACKEND;
        if (c->fwht.threadExecutionWidth != 32 || c->fwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht16.threadExecutionWidth != 32 || c->fwht16.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwhtColsF32.threadExecutionWidth != 32 || c->fwhtColsF32.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwhtColsFromTToF16.threadExecutionWidth != 32 || c->fwhtColsFromTToF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->f16ToF32PadFwht.threadExecutionWidth != 32 || c->f16ToF32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32ToF16.threadExecutionWidth != 32 || c->fwht128F32ToF16.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32PadFwht.threadExecutionWidth != 32 || c->f32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32Crop.threadExecutionWidth != 32 || c->fwht128F32Crop.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32StridedPadFwhtBatch.threadExecutionWidth != 32 || c->f32StridedPadFwhtBatch.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32StridedPadFwhtScaleF16Batch.threadExecutionWidth != 32 || c->f32StridedPadFwhtScaleF16Batch.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwht128BatchF32CropStrided.threadExecutionWidth != 32 || c->fwht128BatchF32CropStrided.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32Copy2d.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeFwhtPrePairsF32.threadExecutionWidth != 32 || c->moeFwhtPrePairsF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeFwhtPreUniqueF32.threadExecutionWidth != 32 || c->moeFwhtPreUniqueF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeGemmF32Pairs.threadExecutionWidth != 32 || c->moeGemmF32Pairs.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeGemmF32PairsNorot.threadExecutionWidth != 32 || c->moeGemmF32PairsNorot.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeFwhtPostPairsF32.threadExecutionWidth != 32 || c->moeFwhtPostPairsF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeZeroU32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeHistPairs.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeScanEmitTiles.threadExecutionWidth != 32 || c->moeScanEmitTiles.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeScatterPairs.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeRouteMapTiles.threadExecutionWidth != 32 || c->moeRouteMapTiles.maxTotalThreadsPerThreadgroup < 256 ||
            c->moePrepSortedF16.threadExecutionWidth != 32 || c->moePrepSortedF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeZeroMissingF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeGroupedF16Mma.threadExecutionWidth != 32 || c->moeGroupedF16Mma.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeFwhtPostSortedF32.threadExecutionWidth != 32 || c->moeFwhtPostSortedF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->decodeRow128F32.threadExecutionWidth != 32 || c->decodeRow128F32.maxTotalThreadsPerThreadgroup < 256 ||
            c->decodeRow128F16.threadExecutionWidth != 32 || c->decodeRow128F16.maxTotalThreadsPerThreadgroup < 256 ||
            c->getRowsRow128F32.threadExecutionWidth != 32 || c->getRowsRow128F32.maxTotalThreadsPerThreadgroup < 256 ||
            c->getRowsTile16F32.threadExecutionWidth != 32 || c->getRowsTile16F32.maxTotalThreadsPerThreadgroup < 256
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            || c->checkI8ActualOverflow.threadExecutionWidth != 32 || c->checkI8ActualOverflow.maxTotalThreadsPerThreadgroup < 256
#endif
            )
            return FTQ_ERROR_UNSUPPORTED;
        ftq_metal_bridge::ctx_flush_archives(c.get());
        *out = c.release();
        return FTQ_OK;
    }
}

static ftq_status populate_pt_tensor(ftq_metal_ctx *c, ftq_metal_tensor *w, const ftq_tensor &tv,
                                     Buffer zc_payload_buf, size_t payload_off,
                                     Buffer zc_scales_buf, size_t scales_off) {
    ftq_buffer_sizes sz{};
    if (tv.fmt.cols > kMaxMetalPtCols) return FTQ_ERROR_BAD_SHAPE;
    ftq_status st = ftq_encode_sizes(&tv.fmt, nullptr, &sz);
    if (st != FTQ_OK) return st;

    w->pr = tv.fmt.rows;
    w->pc = tv.fmt.cols;
    w->is_row_tile = false;
    w->packed_payload_bytes = size_t(sz.payload_bytes);

    PtMeta &pm = w->pt;
    pm.is_pt = true;
    pm.pt_kind = ftq_format_pt_kind(&tv.fmt);
    pm.scale_kind = tv.fmt.scale_kind;
    pm.block_rows = ftq_format_pt_block_rows(&tv.fmt);
    pm.block_cols = ftq_format_pt_block_cols(&tv.fmt);
    metal_pt_effective_block_dims(tv.fmt, &pm.eff_br, &pm.eff_bc);
    pm.scale_rows = metal_pt_scale_rows(tv.fmt);
    pm.scale_cols = metal_pt_scale_cols(tv.fmt);
    pm.global_scale = ftq_format_pt_global_scale(&tv.fmt);
    pm.scales_bytes = size_t(sz.scales_bytes);

    if (zc_payload_buf != nil && zc_scales_buf != nil) {
        w->payload = zc_payload_buf;
        w->payload_offset_bytes = payload_off;
        pm.raw_scales = zc_scales_buf;
        pm.scales_offset_bytes = scales_off;
    } else {
        w->payload = allocate(c, size_t(sz.payload_bytes), tv.payload);
        w->payload_offset_bytes = 0u;
        pm.raw_scales = allocate(c, size_t(sz.scales_bytes), tv.scales);
        pm.scales_offset_bytes = 0u;
        if (!w->payload || !pm.raw_scales) return FTQ_ERROR_OUT_OF_MEMORY;
    }

    pm.pt_fp16_safe = metal_pt_compute_fp16_safe(tv.fmt, tv.scales);
    /* Strictly O(scales) conservative proof at bind time; extreme-scale tensors scan lazily on I8 query/decode. */
    pm.pt_decode_i8_safe_state.store(metal_pt_compute_decode_i8_safe_fast(tv.fmt, tv.scales), std::memory_order_release);
    pm.pt_exact_i8 = false;
    pm.pt_approx_w8a8 = false;

    /* Cold Apple10+hasTensor-gated zero-payload-copy W8A8 sidecar construction. */
    if (c->hasTensor && c->isApple10) {
        if (pm.pt_kind == FTQ_PT_E2M1_MXFP4) {
            std::vector<uint8_t> shifts;
            std::vector<float> rscales;
            if (metal_pt_build_mxfp4_sidecar(tv.fmt, tv.payload, static_cast<const uint8_t *>(tv.scales),
                                             &shifts, &rscales)) {
                pm.pt_sidecar_codes = allocate(c, shifts.size(), shifts.data());
                pm.pt_sidecar_row_scales = allocate(c, rscales.size() * sizeof(float), rscales.data());
                if (!pm.pt_sidecar_codes || !pm.pt_sidecar_row_scales) return FTQ_ERROR_OUT_OF_MEMORY;
                pm.pt_exact_i8 = true;
            }
        } else if ((pm.pt_kind == FTQ_PT_E2M1_NVFP4_MUL || pm.pt_kind == FTQ_PT_E2M1_NVFP4_DIV) &&
                   kMetalPtEnableNvfp4ApproxW8A8) {
            std::vector<uint8_t> mb;
            std::vector<float> rscales;
            if (metal_pt_build_nvfp4_sidecar(tv.fmt, tv.payload, static_cast<const uint8_t *>(tv.scales),
                                             &mb, &rscales)) {
                pm.pt_sidecar_codes = allocate(c, mb.size(), mb.data());
                pm.pt_sidecar_row_scales = allocate(c, rscales.size() * sizeof(float), rscales.data());
                if (!pm.pt_sidecar_codes || !pm.pt_sidecar_row_scales) return FTQ_ERROR_OUT_OF_MEMORY;
                pm.pt_approx_w8a8 = true;
            }
        }
    }

    w->fp16_mma_safe = pm.pt_fp16_safe;
    w->w8a8_eligible = pm.pt_exact_i8 || (pm.pt_approx_w8a8 && kMetalPtEnableNvfp4ApproxW8A8);
    return ensure_pt_pipelines(c);
}

static ftq_status create_metal_tensor_from_host(ftq_metal_ctx *c, const ftq_tensor *t,
                                                 ftq_metal_tensor **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!c || !t)
        return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK)
        return st;
    if (ftq_format_is_passthrough(&t->fmt)) {
        @autoreleasepool {
            std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
            if (!w) return FTQ_ERROR_OUT_OF_MEMORY;
            w->owner = c;
            w->fmt = t->fmt;
            st = populate_pt_tensor(c, w.get(), *t, nil, 0u, nil, 0u);
            if (st != FTQ_OK) return st;
            *out = w.release();
            return FTQ_OK;
        }
    }
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt), pc = ftq_internal::padded_cols_for(t->fmt);
    if (pr < t->fmt.rows || pc < t->fmt.cols)
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_ERROR_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = t->fmt;
        w->pr = pr;
        w->pc = pc;
        st = populate_tensor_metadata(c, w.get(), *t);
        if (st != FTQ_OK)
            return st;
        w->payload = allocate(c, w->packed_payload_bytes, t->payload);
        if (t->fmt.flags & FTQ_FLAG_ROT_IN_128)
            w->inSigns = allocate(c, pc / 8, t->signs_in);
        if (t->fmt.flags & FTQ_FLAG_ROT_OUT_128)
            w->outSigns = allocate(c, pr / 8, t->signs_out);
        if (!w->payload || ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) && !w->inSigns) ||
            ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) && !w->outSigns))
            return FTQ_ERROR_OUT_OF_MEMORY;
        st = finalize_w8a8_eligibility(c, w.get());
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

static ftq_status create_metal_tensor_from_blob_buffer(ftq_metal_ctx *c, const uint8_t *hdr64_opt,
                                                        void *mtl_buf, size_t byte_offset,
                                                        uint64_t blob_bytes, bool verify_crc,
                                                        bool copy_buffers, ftq_metal_tensor **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!c || !mtl_buf)
        return FTQ_ERROR_INVALID_ARG;
    if ((byte_offset & 7u) != 0u)
        return FTQ_ERROR_BAD_ALIGNMENT;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if (byte_offset > buf.length || blob_bytes < FTQ1_WIRE_HEADER_SIZE ||
            blob_bytes > buf.length - byte_offset)
            return FTQ_ERROR_CORRUPT;
        if (buf.storageMode != MTLStorageModeShared)
            return FTQ_ERROR_UNSUPPORTED;
        const uint8_t *base = static_cast<const uint8_t *>(buf.contents);
        if (!base)
            return FTQ_ERROR_UNSUPPORTED;
        const uint8_t *bp = base + byte_offset;
        if (hdr64_opt && std::memcmp(hdr64_opt, bp, FTQ1_WIRE_HEADER_SIZE) != 0) {
            return FTQ_ERROR_CORRUPT;
        }

        ftq_tensor tv{};
        ftq_blob_layout lay{};
        ftq_status st = ftq_internal::parse_blob_header_bounded(bp, blob_bytes, &lay, /*allow_passthrough=*/true);
        if (st != FTQ_OK)
            return st;

        if (verify_crc) {
            st = ftq_blob_read(bp, lay.blob_bytes, &tv);
            if (st != FTQ_OK) return st;
        } else {
            ftq_section_spans sp{};
            sp.payload = bp + lay.payload_offset;
            sp.payload_bytes = lay.payload_bytes;
            sp.scales = bp + lay.scales_offset;
            sp.scales_bytes = lay.scales_bytes;
            if (lay.lut_bytes) { sp.lut = bp + lay.lut_offset; sp.lut_bytes = lay.lut_bytes; }
            if (lay.signs_in_bytes) { sp.signs_in = bp + lay.signs_in_offset; sp.signs_in_bytes = lay.signs_in_bytes; }
            if (lay.signs_out_bytes) { sp.signs_out = bp + lay.signs_out_offset; sp.signs_out_bytes = lay.signs_out_bytes; }
            if (lay.row_meta_bytes) { sp.row_meta = bp + lay.row_meta_offset; sp.row_meta_bytes = lay.row_meta_bytes; }
            st = ftq_tensor_from_sections(&lay.fmt, &sp, &tv);
            if (st != FTQ_OK) return st;
        }

        if (copy_buffers) {
            return create_metal_tensor_from_host(c, &tv, out);
        }

        if (ftq_format_is_passthrough(&tv.fmt)) {
            std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
            if (!w) return FTQ_ERROR_OUT_OF_MEMORY;
            w->owner = c;
            w->fmt = tv.fmt;
            st = populate_pt_tensor(c, w.get(), tv, buf,
                                    byte_offset + size_t(lay.payload_offset),
                                    buf,
                                    byte_offset + size_t(lay.scales_offset));
            if (st != FTQ_OK) return st;
            *out = w.release();
            return FTQ_OK;
        }

        uint32_t pr = ftq_internal::padded_rows_for(tv.fmt), pc = ftq_internal::padded_cols_for(tv.fmt);
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_ERROR_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = tv.fmt;
        w->pr = pr;
        w->pc = pc;
        w->payload = buf;
        w->payload_offset_bytes = byte_offset + size_t(lay.payload_offset);
        if (lay.signs_in_bytes) {
            w->inSigns = buf;
            w->inSignsOffset = byte_offset + size_t(lay.signs_in_offset);
        }
        if (lay.signs_out_bytes) {
            w->outSigns = buf;
            w->outSignsOffset = byte_offset + size_t(lay.signs_out_offset);
        }
        st = populate_tensor_metadata(c, w.get(), tv);
        if (st != FTQ_OK)
            return st;
        st = finalize_w8a8_eligibility(c, w.get());
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

namespace {

struct MetalCmdScope {
    ftq_metal_ctx *c = nullptr;
    Command cmd = nil;
    bool sync_owned = false;
    bool has_enc = false;
    alignas(ScopedMetalCmdEncoder) unsigned char enc_storage[sizeof(ScopedMetalCmdEncoder)]{};

    ~MetalCmdScope() {
        if (has_enc) {
            reinterpret_cast<ScopedMetalCmdEncoder *>(enc_storage)->~ScopedMetalCmdEncoder();
            has_enc = false;
        }
    }

    ftq_status begin(ftq_metal_ctx *ctx_ptr, const ftq_cmd *in_cmd) {
        c = ctx_ptr;
        if (!c || !in_cmd) return FTQ_ERROR_INVALID_ARG;
        if ((in_cmd->flags & ~FTQ_CMD_MTL_CONCURRENT) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if (in_cmd->stream == 0u) {
            if (in_cmd->encoder != 0u || (in_cmd->flags & FTQ_CMD_MTL_CONCURRENT) != 0u) {
                return FTQ_ERROR_INVALID_ARG;
            }
            cmd = [c->queue commandBuffer];
            if (!cmd) return FTQ_ERROR_BACKEND;
            sync_owned = true;
            return FTQ_OK;
        }
        cmd = (__bridge id<MTLCommandBuffer>)(void *)(uintptr_t)in_cmd->stream;
        if (!cmd || cmd.device != c->device || !cmd.retainedReferences ||
            cmd.status > MTLCommandBufferStatusEnqueued) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (in_cmd->encoder != 0u) {
            Encoder enc = (__bridge id<MTLComputeCommandEncoder>)(void *)(uintptr_t)in_cmd->encoder;
            if (!enc || enc.device != c->device) return FTQ_ERROR_INVALID_ARG;
            new (enc_storage) ScopedMetalCmdEncoder(cmd, enc, (in_cmd->flags & FTQ_CMD_MTL_CONCURRENT) != 0u);
            has_enc = true;
        }
        return FTQ_OK;
    }

    ftq_status end(ftq_status body_status) {
        if (has_enc) {
            reinterpret_cast<ScopedMetalCmdEncoder *>(enc_storage)->~ScopedMetalCmdEncoder();
            has_enc = false;
        }
        if (body_status != FTQ_OK) {
            if (sync_owned) {
                cmd = nil;
                sync_owned = false;
            }
            return body_status;
        }
        if (sync_owned && cmd != nil) {
            return finish(cmd);
        }
        return FTQ_OK;
    }
};

static ftq_status resolve_shared_sec_buf(const ftq_metal_ctx *c, const ftq_buf &b,
                                         id<MTLBuffer> *out_buf, size_t *out_off,
                                         const void **out_ptr, uint64_t *out_bytes) {
    if (out_buf) *out_buf = nil;
    if (out_off) *out_off = 0u;
    *out_ptr = nullptr;
    *out_bytes = 0u;
    if (b.handle == 0u) {
        if (b.offset != 0u || b.size != 0u) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (b.size == 0u || b.offset > SIZE_MAX) return FTQ_ERROR_INVALID_ARG;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)(void *)(uintptr_t)b.handle;
    if (!mb || mb.device != c->device) return FTQ_ERROR_INVALID_ARG;
    if (mb.storageMode != MTLStorageModeShared || !mb.contents) return FTQ_ERROR_UNSUPPORTED;
    if (b.offset > mb.length || b.size > mb.length - b.offset) return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (out_buf) *out_buf = mb;
    if (out_off) *out_off = (size_t)b.offset;
    *out_ptr = static_cast<const uint8_t *>(mb.contents) + (size_t)b.offset;
    *out_bytes = b.size;
    return FTQ_OK;
}

static void fill_weight_info_metal(const ftq_metal_tensor *w, ftq_weight_info *out_info) {
    ftq_weight_info_init(out_info);
    out_info->backend = FTQ_BACKEND_METAL;
    out_info->padded_rows = w->pr;
    out_info->padded_cols = w->pc;
    uint32_t caps = 0u;
    if (w->pt.is_pt) {
        caps |= FTQ_WEIGHT_CAP_PASSTHROUGH;
        if (w->pt.pt_fp16_safe) caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
        if (w->pt.pt_exact_i8) caps |= (FTQ_WEIGHT_CAP_PT_EXACT_I8 | FTQ_WEIGHT_CAP_W8A8_ELIGIBLE);
        if (w->pt.pt_approx_w8a8) {
            caps |= FTQ_WEIGHT_CAP_PT_APPROX_W8A8;
            if (kMetalPtEnableNvfp4ApproxW8A8) caps |= FTQ_WEIGHT_CAP_W8A8_ELIGIBLE;
        }
    } else {
        if (w->w8a8_eligible) caps |= FTQ_WEIGHT_CAP_W8A8_ELIGIBLE;
        if (w->fp16_mma_safe) caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
        if (w->is_row_tile)   caps |= FTQ_WEIGHT_CAP_ROW_TILE;
    }
    out_info->caps = caps;
    out_info->fmt = w->fmt;
    if (w->inSigns) {
        out_info->signs_in = ftq_buf_mtl((__bridge void *)w->inSigns, w->inSignsOffset, uint64_t(w->pc / 8u));
    }
    if (w->outSigns) {
        out_info->signs_out = ftq_buf_mtl((__bridge void *)w->outSigns, w->outSignsOffset, uint64_t(w->pr / 8u));
    }
}

static void metal_ctx_destroy_cb(void *impl) {
    auto *c = static_cast<ftq_metal_ctx *>(impl);
    if (c) ftq_metal_bridge::ctx_flush_archives(c);
    delete c;
}

static ftq_status metal_ctx_get_info_cb(const void *impl, ftq_ctx_info *out_info) {
    const auto *c = static_cast<const ftq_metal_ctx *>(impl);
    if (!c || !out_info) return FTQ_ERROR_INVALID_ARG;
    out_info->backend = FTQ_BACKEND_METAL;
    uint32_t caps = FTQ_CAP_FP16_MMA | FTQ_CAP_UMA | FTQ_CAP_MOE_DYNAMIC |
                    FTQ_CAP_MOE_WEIGHTED_REDUCE | FTQ_CAP_EPILOGUE;
    if (c->hasTensor && c->isApple10) caps |= FTQ_CAP_W8A8;
    out_info->caps = caps;
    out_info->cpu_simd = 0u;
    out_info->min_buf_align = 4u;
    out_info->max_buf_range = (uint64_t)c->device.maxBufferLength;
    const char *nm = c->name ? c->name.UTF8String : "Apple Metal";
    if (nm) {
        std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", nm);
    }
    return FTQ_OK;
}

static ftq_status metal_ctx_warmup_cb(void *impl) {
    auto *c = static_cast<ftq_metal_ctx *>(impl);
    return (c && c->device && c->queue && c->librarySafe && c->libraryFast) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

static ftq_status metal_weight_bind_cb(void *ctx_impl, const ftq_weight_bind_desc *desc,
                                       void **out_w_impl, ftq_weight_info *out_info) {
    @autoreleasepool {
    auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
    if (!c || !desc || !out_w_impl || !out_info) return FTQ_ERROR_INVALID_ARG;
    *out_w_impl = nullptr;

    ftq_metal_tensor *w = nullptr;
    ftq_status st = FTQ_OK;
    const bool verify_crc = (desc->flags & FTQ_BIND_VERIFY_CRC) != 0u;
    const bool copy_bufs  = (desc->flags & FTQ_BIND_COPY) != 0u;

    if (desc->flags & FTQ_BIND_FROM_HOST_TENSOR) {
        if (!desc->host_tensor) return FTQ_ERROR_INVALID_ARG;
        if (verify_crc) {
            st = ftq_tensor_validate(desc->host_tensor);
            if (st != FTQ_OK) return st;
        }
        st = create_metal_tensor_from_host(c, desc->host_tensor, &w);
    } else if (desc->flags & FTQ_BIND_FROM_SECTIONS) {
        const ftq_sections *sec = desc->sections;
        if (!desc->fmt || !sec) return FTQ_ERROR_INVALID_ARG;
        if (sec->tile_row_pitch_bytes != 0u) return FTQ_ERROR_UNSUPPORTED;
        ftq_section_spans sp{};
        @autoreleasepool {
            id<MTLBuffer> pl_buf = nil, sc_buf = nil, sin_buf = nil, sout_buf = nil;
            size_t pl_off = 0u, sc_off = 0u, sin_off = 0u, sout_off = 0u;
            st = resolve_shared_sec_buf(c, sec->payload, &pl_buf, &pl_off, &sp.payload, &sp.payload_bytes);
            if (st == FTQ_OK) st = resolve_shared_sec_buf(c, sec->scales, &sc_buf, &sc_off, &sp.scales, &sp.scales_bytes);
            if (st == FTQ_OK) st = resolve_shared_sec_buf(c, sec->lut, nullptr, nullptr, &sp.lut, &sp.lut_bytes);
            if (st == FTQ_OK) st = resolve_shared_sec_buf(c, sec->signs_in, &sin_buf, &sin_off, &sp.signs_in, &sp.signs_in_bytes);
            if (st == FTQ_OK) st = resolve_shared_sec_buf(c, sec->signs_out, &sout_buf, &sout_off, &sp.signs_out, &sp.signs_out_bytes);
            if (st == FTQ_OK) st = resolve_shared_sec_buf(c, sec->row_meta, nullptr, nullptr, &sp.row_meta, &sp.row_meta_bytes);
            if (st != FTQ_OK) return st;
            ftq_tensor tv{};
            st = ftq_tensor_from_sections(desc->fmt, &sp, &tv);
            if (st != FTQ_OK) return st;
            if (copy_bufs) {
                st = create_metal_tensor_from_host(c, &tv, &w);
            } else if (ftq_format_is_passthrough(&tv.fmt)) {
                const uint64_t se = ftq_internal::scale_elem_bytes(tv.fmt.scale_kind);
                if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
                if (se > 1u && ((sc_off & size_t(se - 1u)) != 0u)) return FTQ_ERROR_BAD_ALIGNMENT;
                std::unique_ptr<ftq_metal_tensor> uw(new (std::nothrow) ftq_metal_tensor{});
                if (!uw) return FTQ_ERROR_OUT_OF_MEMORY;
                uw->owner = c;
                uw->fmt = tv.fmt;
                st = populate_pt_tensor(c, uw.get(), tv, pl_buf, pl_off, sc_buf, sc_off);
                if (st != FTQ_OK) return st;
                w = uw.release();
            } else {
                if ((pl_off & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
                const uint32_t pr = ftq_internal::padded_rows_for(tv.fmt);
                const uint32_t pc = ftq_internal::padded_cols_for(tv.fmt);
                if (pr < tv.fmt.rows || pc < tv.fmt.cols) return FTQ_ERROR_BAD_SHAPE;
                std::unique_ptr<ftq_metal_tensor> uw(new (std::nothrow) ftq_metal_tensor{});
                if (!uw) return FTQ_ERROR_OUT_OF_MEMORY;
                uw->owner = c;
                uw->fmt = tv.fmt;
                uw->pr = pr;
                uw->pc = pc;
                uw->payload = pl_buf;
                uw->payload_offset_bytes = pl_off;
                if (tv.fmt.flags & FTQ_FLAG_ROT_IN_128) {
                    uw->inSigns = sin_buf;
                    uw->inSignsOffset = sin_off;
                }
                if (tv.fmt.flags & FTQ_FLAG_ROT_OUT_128) {
                    uw->outSigns = sout_buf;
                    uw->outSignsOffset = sout_off;
                }
                st = populate_tensor_metadata(c, uw.get(), tv);
                if (st == FTQ_OK) st = finalize_w8a8_eligibility(c, uw.get());
                if (st != FTQ_OK) return st;
                w = uw.release();
            }
        }
    } else {
        if (desc->blob.handle == 0u || desc->blob.size == 0u || desc->blob.size > SIZE_MAX) {
            return FTQ_ERROR_INVALID_ARG;
        }
        st = create_metal_tensor_from_blob_buffer(
            c, desc->host_hdr64, (void *)(uintptr_t)desc->blob.handle,
            (size_t)desc->blob.offset, desc->blob.size, verify_crc, copy_bufs, &w);
    }
    if (st != FTQ_OK || !w) return (st != FTQ_OK) ? st : FTQ_ERROR_BACKEND;
    fill_weight_info_metal(w, out_info);
    *out_w_impl = w;
    return FTQ_OK;
    }
}

static void metal_weight_destroy_cb(void *ctx_impl, void *w_impl) {
    (void)ctx_impl;
    delete static_cast<ftq_metal_tensor *>(w_impl);
}

static ftq_status metal_linear_check_and_run(const ftq_metal_ctx *c, const ftq_weight *w_handle,
                                             const ftq_linear_op *op, ftq_op_requirements *out_req,
                                             bool execute, ftq_metal_ctx *mut_c, const ftq_cmd *cmd) {
    if (!c || !w_handle || !w_handle->impl || !op) return FTQ_ERROR_INVALID_ARG;
    const auto *w = static_cast<const ftq_metal_tensor *>(w_handle->impl);
    if (w->owner != c) return FTQ_ERROR_INVALID_ARG;

    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->x_dtype < FTQ_DTYPE_F32 || op->x_dtype > FTQ_DTYPE_BLOCK_I8 ||
        (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->is_scattered != 0u || op->beta != 0.0f) return reject(FTQ_ERROR_UNSUPPORTED);
    if (w->is_row_tile && (!w->gemm_row128[0] || (w->payload_offset_bytes & 1u) != 0u || op->epilogue != nullptr || op->x_dtype != FTQ_DTYPE_F32 || op->y_dtype != FTQ_DTYPE_F32))
        return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->x_dtype != FTQ_DTYPE_I8 && op->act_i8 != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->x_scales.handle != 0u && op->x_dtype != FTQ_DTYPE_I8) return reject(FTQ_ERROR_INVALID_ARG);

    const ftq_metal_tensor *w_gate = nullptr;
    uint32_t out_rows = w->fmt.rows;
    if (op->epilogue != nullptr) {
        ftq_status es = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                                          (uint32_t)sizeof(ftq_epilogue), 4096u);
        if (es != FTQ_OK) return reject(es);
        if (op->x_dtype != FTQ_DTYPE_F32 || op->y_dtype != FTQ_DTYPE_F32) return reject(FTQ_ERROR_UNSUPPORTED);
        es = metal_validate_epilogue_header(op->epilogue, false);
        if (es != FTQ_OK) return reject(es);
        if (op->epilogue->gate_proj.table != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
        const bool is_packed = (op->epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
        const bool is_ext_up = (op->epilogue->flags & FTQ_EPI_EXT_UP) != 0u;
        if (op->epilogue->glu_op == FTQ_GLU_NONE && is_packed) return reject(FTQ_ERROR_UNSUPPORTED);
        if ((op->epilogue->glu_op == FTQ_GLU_NONE || is_packed || is_ext_up) &&
            op->epilogue->w_gate != nullptr) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        if (op->epilogue->glu_op != FTQ_GLU_NONE && is_packed) {
            if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return reject(FTQ_ERROR_BAD_SHAPE);
            out_rows = w->fmt.rows / 2u;
        } else if (op->epilogue->glu_op != FTQ_GLU_NONE && !is_ext_up) {
            if (!op->epilogue->w_gate || op->epilogue->w_gate->owner_ctx != w_handle->owner_ctx ||
                !op->epilogue->w_gate->impl) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            w_gate = static_cast<const ftq_metal_tensor *>(op->epilogue->w_gate->impl);
            if (w_gate->owner != c) return reject(FTQ_ERROR_INVALID_ARG);
            if (w_gate->is_row_tile) return reject(FTQ_ERROR_UNSUPPORTED);
            if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return reject(FTQ_ERROR_BAD_SHAPE);
        }
    }

    const bool any_pt = w->pt.is_pt || (w_gate && w_gate->pt.is_pt);
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(op->prec_flags, op->x_dtype == FTQ_DTYPE_I8);
    if (prec_st != FTQ_OK) return reject(prec_st);
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u &&
        (!w->pt.is_pt || (w_gate && !w_gate->pt.is_pt))) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    const uint32_t exec_mode = FTQ_EXEC_MODE(op->prec_flags);

    if (op->row_begin != 0u || (op->row_end != 0u && op->row_end != out_rows)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }

    const bool f16_gemv = (op->x_dtype == FTQ_DTYPE_F16 && op->y_dtype == FTQ_DTYPE_F16 &&
                           op->batch == 1u && op->epilogue == nullptr);
    const bool f32_gemm = (op->x_dtype == FTQ_DTYPE_F32 && op->y_dtype == FTQ_DTYPE_F32);
    if (!f16_gemv && !f32_gemm) return reject(FTQ_ERROR_UNSUPPORTED);

    if (op->x_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX) ||
        op->y_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }

    if (f16_gemv) {
        const ptrdiff_t xs = (op->x_row_stride_bytes == 0u) ? ptrdiff_t(size_t(w->fmt.cols) * 2u)
                                                            : ptrdiff_t(op->x_row_stride_bytes);
        const ptrdiff_t ys = (op->y_row_stride_bytes == 0u) ? ptrdiff_t(size_t(w->fmt.rows) * 2u)
                                                            : ptrdiff_t(op->y_row_stride_bytes);
        ftq_status st_xs = ftq_internal::validate_row_stride_bytes(xs, 2u, w->fmt.cols, 1u);
        if (st_xs != FTQ_OK) return reject(st_xs);
        ftq_status st_ys = ftq_internal::validate_row_stride_bytes(ys, 2u, w->fmt.rows, 1u);
        if (st_ys != FTQ_OK) return reject(st_ys);
    } else if (op->batch > 0u) {
        const ptrdiff_t eff_xs = op->x_row_stride_bytes ? ptrdiff_t(op->x_row_stride_bytes)
                                                        : ptrdiff_t(size_t(w->fmt.cols) * sizeof(float));
        const ptrdiff_t eff_ys = op->y_row_stride_bytes ? ptrdiff_t(op->y_row_stride_bytes)
                                                        : ptrdiff_t(size_t(out_rows) * sizeof(float));
        ftq_status st_xs = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), w->fmt.cols, op->batch);
        if (st_xs == FTQ_ERROR_BUFFER_TOO_SMALL) st_xs = FTQ_ERROR_INVALID_ARG;
        if (st_xs != FTQ_OK) return reject(st_xs);
        ftq_status st_ys = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), out_rows, op->batch);
        if (st_ys == FTQ_ERROR_BUFFER_TOO_SMALL) st_ys = FTQ_ERROR_INVALID_ARG;
        if (st_ys != FTQ_OK) return reject(st_ys);
        if (op->batch > UINT32_MAX - 63u) return reject(FTQ_ERROR_BAD_SHAPE);
        size_t span_x_chk = 0u, span_y_chk = 0u;
        if (!compute_2d_span(op->batch, w->fmt.cols, sizeof(float), eff_xs, &span_x_chk) ||
            !compute_2d_span(op->batch, out_rows, sizeof(float), eff_ys, &span_y_chk)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
    }

    MetalPtExecPlan pt_plan{};
    uint32_t exec_prec_flags = op->prec_flags;
    if (any_pt) {
        auto pt_tensor_caps = [&](const ftq_metal_tensor *tw, bool &fp16_pipe, bool &w8_pipe, bool &fp16_safe,
                                  bool &exact_i8, bool &approx_w8, bool &k_ok) {
            uint32_t pk_f16 = 0u, pk_i8 = 0u;
            const bool f16_dims_ok = metal_pt_align_up_checked(tw->fmt.cols, 32u, &pk_f16) &&
                                     pk_f16 <= uint32_t(INT32_MAX) && tw->fmt.rows <= uint32_t(INT32_MAX);
            const bool i8_dims_ok = metal_pt_align_up_checked(tw->fmt.cols, 64u, &pk_i8) &&
                                    pk_i8 <= kMaxMetalW8A8K && tw->fmt.rows <= uint32_t(INT32_MAX);
            if (tw->pt.is_pt) {
                const bool is_nvfp4 = (tw->pt.pt_kind == FTQ_PT_E2M1_NVFP4_MUL || tw->pt.pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
                fp16_pipe = c->hasTensor && f16_dims_ok &&
                            (is_nvfp4 ? (c->ptGemmF16TensorNvfp4K16 != nil) : (c->ptGemmF16TensorK32 != nil));
                w8_pipe = c->hasTensor && (c->f32StridedPadFwhtScaleI8Batch != nil) &&
                          ((tw->pt.pt_kind == FTQ_PT_E2M1_MXFP4) ? (c->ptGemmW8A8Mxfp4Tensor != nil)
                                                                 : (c->ptGemmW8A8Nvfp4Tensor != nil));
                fp16_safe = tw->pt.pt_fp16_safe;
                exact_i8 = tw->pt.pt_exact_i8;
                approx_w8 = tw->pt.pt_approx_w8a8;
                k_ok = i8_dims_ok;
            } else {
                fp16_pipe = f16_dims_ok && (tw->gemm_f16_tensor != nil || tw->gemm_f16_mma != nil);
                w8_pipe = c->hasTensor && tw->w8a8_eligible && (tw->gemm_w8a8_tensor != nil) &&
                          (c->f32StridedPadFwhtScaleI8Batch != nil);
                fp16_safe = tw->fp16_mma_safe;
                exact_i8 = false;
                approx_w8 = tw->w8a8_eligible;
                k_ok = (tw->pc <= kMaxMetalW8A8K);
            }
        };
        bool fp16_p0 = false, w8_p0 = false, fp16_s0 = false, ex0 = false, ap0 = false, kok0 = false;
        pt_tensor_caps(w, fp16_p0, w8_p0, fp16_s0, ex0, ap0, kok0);
        bool fp16_p1 = true, w8_p1 = true, fp16_s1 = true, ex1 = true, ap1 = true, kok1 = true;
        if (w_gate) pt_tensor_caps(w_gate, fp16_p1, w8_p1, fp16_s1, ex1, ap1, kok1);
        const bool pt_w8_batch = !f16_gemv && ((exec_mode == FTQ_EXEC_PREFILL) ? (op->batch >= 1u) : (op->batch >= 16u));
        const bool pt_f16_batch = !f16_gemv && ((exec_mode == FTQ_EXEC_PREFILL) ? (op->batch >= 1u) : (op->batch > 8u));
        ftq_status pst = metal_pt_resolve_plan(
            op->prec_flags,
            pt_w8_batch,
            pt_f16_batch,
            fp16_s0 && fp16_s1,
            !f16_gemv && fp16_p0 && fp16_p1,
            ex0 && ex1,
            (ap0 || ex0) && (ap1 || ex1) && !(ex0 && ex1),
            !f16_gemv && w8_p0 && w8_p1,
            kok0 && kok1,
            &pt_plan);
        if (pst != FTQ_OK) return reject(pst);
        if (pt_plan.kind == MetalPtExecKind::F32) exec_prec_flags = FTQ_PREC_F32 | exec_mode;
        else if (pt_plan.kind == MetalPtExecKind::Fp16Mma) exec_prec_flags = FTQ_PREC_ALLOW_FP16 | exec_mode;
    }

    if (out_req) {
        if (op->batch > UINT32_MAX - 63u) return reject(FTQ_ERROR_BAD_SHAPE);
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->capturable = 0u;
        if (any_pt) {
            out_req->selected_path = pt_plan.selected_path;
        } else if (w->is_row_tile) {
            out_req->selected_path = FTQ_PATH_ROW_TILE;
        } else if (f16_gemv) {
            out_req->selected_path = ((op->prec_flags & FTQ_PREC_ALLOW_FP16) && w->gemv_f16_fast != nil &&
                                      !w->inSigns && !w->outSigns)
                                         ? FTQ_PATH_FP16_MMA
                                         : FTQ_PATH_F32;
        } else {
            const bool w8_batch_ok = (exec_mode == FTQ_EXEC_DECODE) ? false
                                   : ((exec_mode == FTQ_EXEC_PREFILL) ? (op->batch >= 1u) : (op->batch >= 16u));
            const bool f16_batch_ok = (exec_mode == FTQ_EXEC_DECODE) ? false
                                    : ((exec_mode == FTQ_EXEC_PREFILL) ? (op->batch >= 1u) : (op->batch > 8u));
            const bool can_w8 = ((op->prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u) && w8_batch_ok &&
                                c->isApple10 && c->hasTensor && (w->gemm_w8a8_tensor != nil) &&
                                w->w8a8_eligible && (!w_gate || (w_gate->w8a8_eligible && w_gate->gemm_w8a8_tensor != nil)) &&
                                w->pc <= kMaxMetalW8A8K && (!w_gate || w_gate->pc <= kMaxMetalW8A8K);
            const bool can_f16 = ((op->prec_flags & FTQ_PREC_ALLOW_FP16) != 0u) && f16_batch_ok &&
                                 w->fp16_mma_safe && (!w_gate || w_gate->fp16_mma_safe);
            out_req->selected_path = can_w8 ? FTQ_PATH_W8A8_MMA : (can_f16 ? FTQ_PATH_FP16_MMA : FTQ_PATH_F32);
        }
        return FTQ_OK;
    }

    MetalCmdScope scope;
    ftq_status st = scope.begin(mut_c, cmd);
    if (st != FTQ_OK) return st;

    if (f16_gemv) {
        st = check_mtl_ftq_buf(op->x, mut_c->device, size_t(w->fmt.cols) * 2u, 2u);
        if (st != FTQ_OK) return scope.end(st);
        st = check_mtl_ftq_buf(op->y, mut_c->device, size_t(w->fmt.rows) * 2u, 2u);
        if (st != FTQ_OK) return scope.end(st);
        Buffer bx = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->x.handle;
        Buffer by = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->y.handle;
        st = metal_encode_gemv_f16(mut_c, w, scope.cmd, bx, (size_t)op->x.offset,
                                   by, (size_t)op->y.offset, op->prec_flags);
        return scope.end(st);
    }

    if (op->batch == 0u && op->epilogue == nullptr) {
        return scope.end(FTQ_OK);
    }
    if (op->x_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX) ||
        op->y_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) {
        return scope.end(FTQ_ERROR_BAD_SHAPE);
    }
    if (op->batch > 0u) {
        const ptrdiff_t eff_xs = op->x_row_stride_bytes ? ptrdiff_t(op->x_row_stride_bytes)
                                                        : ptrdiff_t(size_t(w->fmt.cols) * sizeof(float));
        const ptrdiff_t eff_ys = op->y_row_stride_bytes ? ptrdiff_t(op->y_row_stride_bytes)
                                                        : ptrdiff_t(size_t(out_rows) * sizeof(float));
        st = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), w->fmt.cols, op->batch);
        if (st == FTQ_ERROR_BUFFER_TOO_SMALL) st = FTQ_ERROR_INVALID_ARG;
        if (st != FTQ_OK) return scope.end(st);
        st = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), out_rows, op->batch);
        if (st == FTQ_ERROR_BUFFER_TOO_SMALL) st = FTQ_ERROR_INVALID_ARG;
        if (st != FTQ_OK) return scope.end(st);
        if (op->batch > UINT32_MAX - 63u) return scope.end(FTQ_ERROR_BAD_SHAPE);
        size_t span_x = 0u, span_y = 0u;
        if (!compute_2d_span(op->batch, w->fmt.cols, sizeof(float), eff_xs, &span_x) ||
            !compute_2d_span(op->batch, out_rows, sizeof(float), eff_ys, &span_y)) {
            return scope.end(FTQ_ERROR_BAD_SHAPE);
        }
        st = check_mtl_ftq_buf(op->x, mut_c->device, span_x, 4u);
        if (st != FTQ_OK) return scope.end(st);
        st = check_mtl_ftq_buf(op->y, mut_c->device, span_y, 4u);
        if (st != FTQ_OK) return scope.end(st);
    }
    if (op->epilogue != nullptr) {
        const uint32_t eff_b = op->batch ? op->batch : 1u;
        auto check_epi_buf = [&](uint32_t kind, const ftq_buf &buf, uint64_t rstride) -> ftq_status {
            if (kind == FTQ_BIAS_NONE) return check_mtl_ftq_buf(buf, mut_c->device, 0u, 1u, true);
            const uint64_t row_b = uint64_t(out_rows) * sizeof(float);
            uint64_t span = row_b;
            if (kind == FTQ_BIAS_FULL) {
                uint64_t rs = rstride ? rstride : row_b;
                size_t sp = 0u;
                if (rs > static_cast<uint64_t>(PTRDIFF_MAX) ||
                    !compute_2d_span(eff_b, out_rows, sizeof(float), ptrdiff_t(rs), &sp)) {
                    return FTQ_ERROR_BAD_SHAPE;
                }
                span = sp;
            }
            return check_mtl_ftq_buf(buf, mut_c->device, size_t(span), 4u);
        };
        if ((op->epilogue->flags & FTQ_EPI_EXT_UP) != 0u) {
            st = check_epi_buf(FTQ_BIAS_FULL, op->epilogue->external_up, op->epilogue->external_up_row_stride_bytes);
            if (st != FTQ_OK) return scope.end(st);
        } else {
            st = check_epi_buf(op->epilogue->bias_kind, op->epilogue->bias, op->epilogue->bias_row_stride_bytes);
            if (st != FTQ_OK) return scope.end(st);
            st = check_epi_buf(op->epilogue->gate_bias_kind, op->epilogue->gate_bias,
                               op->epilogue->gate_bias_row_stride_bytes);
            if (st != FTQ_OK) return scope.end(st);
        }
    }
    Buffer bx = op->x.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->x.handle : nil;
    Buffer by = op->y.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->y.handle : nil;
    if (op->epilogue != nullptr) {
        st = metal_encode_gemm_f32_with_epilogue(
            mut_c, w, w_gate, scope.cmd, op->batch,
            bx, (size_t)op->x.offset, (ptrdiff_t)op->x_row_stride_bytes,
            by, (size_t)op->y.offset, (ptrdiff_t)op->y_row_stride_bytes,
            exec_prec_flags, op->epilogue);
    } else {
        st = metal_encode_gemm_f32(
            mut_c, w, scope.cmd, op->batch,
            bx, (size_t)op->x.offset, (ptrdiff_t)op->x_row_stride_bytes,
            by, (size_t)op->y.offset, (ptrdiff_t)op->y_row_stride_bytes,
            exec_prec_flags);
    }
    return scope.end(st);
}

static ftq_status metal_moe_check_and_run(const ftq_metal_ctx *c, ftq_projection proj,
                                          const ftq_moe_routed_op *op, ftq_op_requirements *out_req,
                                          bool execute, ftq_metal_ctx *mut_c, const ftq_cmd *cmd) {
    if (!c || !proj.table || !proj.table->impl || !op) return FTQ_ERROR_INVALID_ARG;
    const auto *b = static_cast<const ftq_metal_moe_table *>(proj.table->impl);
    if (b->owner != c || proj.part >= b->n_parts) return FTQ_ERROR_INVALID_ARG;
    const ftq_metal_moe_part *tbl = b->parts[proj.part].get();

    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->x_dtype != FTQ_DTYPE_F32 || op->y_dtype != FTQ_DTYPE_F32) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->act_block_i8 != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->beta != 0.0f) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->flags & FTQ_MOE_MISSING_IS_ERROR) != 0u || op->status.handle != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->output_mode != FTQ_MOE_OUT_SLOTS && op->output_mode != FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    /* Shared routing & stride validation before PT/trellis dispatch (Codex B1). */
    if ((op->expert_to_slot.handle != 0u) != (op->n_logical_experts != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->expert_to_slot.handle == 0u &&
        (op->expert_to_slot.offset != 0u || op->expert_to_slot.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if ((op->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (op->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (op->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (op->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (op->y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (op->y_token_stride_bytes % sizeof(float)) != 0ull) {
        return reject(FTQ_ERROR_BAD_ALIGNMENT);
    }

    const ftq_metal_moe_part *tbl_gate = nullptr;
    const bool keep_rot_out = (op->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u;
    if (keep_rot_out && !tbl->shared_rot_out) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    uint32_t out_rows = keep_rot_out ? tbl->pr_max : tbl->rows;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        if (op->epilogue != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
        if ((op->flags & (FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT)) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
        if ((!tbl->is_pt && !tbl->uniform_rate) || tbl->has_rot_in || tbl->has_rot_out) return reject(FTQ_ERROR_UNSUPPORTED);
        if (op->y_slot_stride_bytes != 0u) return reject(FTQ_ERROR_INVALID_ARG);
        if (op->residual.handle == 0u &&
            (op->residual.offset != 0u || op->residual.size != 0u || op->residual_row_stride_bytes != 0u)) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        if (op->probs.handle == 0u) return reject(FTQ_ERROR_INVALID_ARG);
    } else {
        if (op->probs.handle != 0u || op->residual.handle != 0u) return reject(FTQ_ERROR_INVALID_ARG);
        if (op->epilogue != nullptr) {
            if ((op->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
            ftq_status es = ftq_internal::validate_ext_struct(op->epilogue, op->epilogue->struct_size,
                                                              (uint32_t)sizeof(ftq_epilogue), 4096u);
            if (es != FTQ_OK) return reject(es);
            es = metal_validate_epilogue_header(op->epilogue, true);
            if (es != FTQ_OK) return reject(es);
            if (op->epilogue->w_gate != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
            const bool is_packed = (op->epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
            if (op->epilogue->glu_op == FTQ_GLU_NONE && is_packed) return reject(FTQ_ERROR_UNSUPPORTED);
            if ((op->epilogue->glu_op == FTQ_GLU_NONE || is_packed) &&
                op->epilogue->gate_proj.table != nullptr) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            if (op->epilogue->glu_op != FTQ_GLU_NONE && is_packed) {
                if ((tbl->rows & 1u) != 0u || tbl->rows < 2u) return reject(FTQ_ERROR_BAD_SHAPE);
                out_rows = tbl->rows / 2u;
            } else if (op->epilogue->glu_op != FTQ_GLU_NONE) {
                const ftq_projection &gp = op->epilogue->gate_proj;
                if (!gp.table || gp.table->owner_ctx != proj.table->owner_ctx || !gp.table->impl) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                const auto *bg = static_cast<const ftq_metal_moe_table *>(gp.table->impl);
                if (bg->owner != c || gp.part >= bg->n_parts) return reject(FTQ_ERROR_INVALID_ARG);
                tbl_gate = bg->parts[gp.part].get();
                if (tbl_gate->max_slots != tbl->max_slots || tbl_gate->rows != tbl->rows || tbl_gate->cols != tbl->cols) {
                    return reject(FTQ_ERROR_BAD_SHAPE);
                }
            }
        }
    }

    const bool any_pt = tbl->is_pt || (tbl_gate && tbl_gate->is_pt);
    ftq_status prec_st = ftq_internal::validate_exec_and_prec_flags(op->prec_flags, /*x_is_i8=*/false);
    if (prec_st != FTQ_OK) return reject(prec_st);
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u &&
        (!tbl->is_pt || (tbl_gate && !tbl_gate->is_pt))) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    const uint32_t exec_mode = FTQ_EXEC_MODE(op->prec_flags);

    if (op->row_begin != 0u || (op->row_end != 0u && op->row_end != out_rows)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }

    auto moe_span2d = [](uint32_t outer, uint64_t os, uint32_t inner, uint64_t is,
                         uint64_t eb, size_t *out) -> bool {
        uint64_t o_sp = 0u, i_sp = 0u, tot = 0u;
        if (outer > 1u && !ftq_internal::safe_mul_u64(outer - 1u, os, &o_sp)) return false;
        if (inner > 1u && !ftq_internal::safe_mul_u64(inner - 1u, is, &i_sp)) return false;
        if (!ftq_internal::safe_add_u64(o_sp, i_sp, &tot) ||
            !ftq_internal::safe_add_u64(tot, eb, &tot) || tot > SIZE_MAX) return false;
        *out = size_t(tot);
        return true;
    };
    size_t ids_sp = 0u, x_sp = 0u, y_sp = 0u, p_sp = 0u, res_sp = 0u;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE && op->n_tokens > 0u && out_rows > 0u) {
        if (op->top_k == 0u || op->n_x_slots == 0u || (op->top_k % op->n_x_slots) != 0u) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
    }
    if (op->n_tokens > 0u && op->top_k > 0u) {
        if (op->n_x_slots == 0u || (op->top_k % op->n_x_slots) != 0u) return reject(FTQ_ERROR_INVALID_ARG);
        const uint64_t ids_ss = op->ids_slot_stride_bytes ? op->ids_slot_stride_bytes : sizeof(int32_t);
        uint64_t ids_ts = op->ids_token_stride_bytes;
        if (ids_ts == 0u && !ftq_internal::safe_mul_u64(op->top_k, ids_ss, &ids_ts)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        const uint64_t x_rb = uint64_t(tbl->cols) * sizeof(float);
        const uint64_t x_ss = op->x_slot_stride_bytes ? op->x_slot_stride_bytes : x_rb;
        uint64_t x_ts = op->x_token_stride_bytes;
        if (x_ts == 0u && !ftq_internal::safe_mul_u64(op->n_x_slots, x_ss, &x_ts)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        const uint64_t y_rb = uint64_t(out_rows) * sizeof(float);
        const uint64_t y_ss = op->y_slot_stride_bytes ? op->y_slot_stride_bytes : y_rb;
        uint64_t y_ts = op->y_token_stride_bytes;
        if (y_ts == 0u) {
            if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) y_ts = y_rb;
            else if (!ftq_internal::safe_mul_u64(op->top_k, y_ss, &y_ts)) return reject(FTQ_ERROR_BAD_SHAPE);
        }
        const uint32_t y_in = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? 1u : op->top_k;
        if (!moe_span2d(op->n_tokens, ids_ts, op->top_k, ids_ss, sizeof(int32_t), &ids_sp) ||
            !moe_span2d(op->n_tokens, x_ts, op->n_x_slots, x_ss, x_rb, &x_sp) ||
            !moe_span2d(op->n_tokens, y_ts, y_in, y_ss, y_rb, &y_sp)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            const uint64_t p_ss = op->probs_slot_stride_bytes ? op->probs_slot_stride_bytes : sizeof(float);
            uint64_t p_ts = op->probs_token_stride_bytes;
            if (p_ts == 0u && !ftq_internal::safe_mul_u64(op->top_k, p_ss, &p_ts)) {
                return reject(FTQ_ERROR_BAD_SHAPE);
            }
            if (!moe_span2d(op->n_tokens, p_ts, op->top_k, p_ss, sizeof(float), &p_sp)) {
                return reject(FTQ_ERROR_BAD_SHAPE);
            }
            if (op->residual.handle != 0u) {
                uint64_t res_rs = op->residual_row_stride_bytes ? op->residual_row_stride_bytes : y_rb;
                if (!moe_span2d(op->n_tokens, res_rs, 1u, 0u, y_rb, &res_sp)) return reject(FTQ_ERROR_BAD_SHAPE);
            }
        }
        if (ids_ss < sizeof(int32_t) || ids_ts < uint64_t(op->top_k) * ids_ss ||
            x_ss < x_rb || x_ts < uint64_t(op->n_x_slots) * x_ss ||
            (op->output_mode != FTQ_MOE_OUT_WEIGHTED_REDUCE &&
             (y_ss < y_rb || y_ts < uint64_t(op->top_k) * y_ss)) ||
            (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE && y_ts < y_rb)) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            const uint64_t p_ss = op->probs_slot_stride_bytes ? op->probs_slot_stride_bytes : sizeof(float);
            const uint64_t p_ts = op->probs_token_stride_bytes ? op->probs_token_stride_bytes : (uint64_t(op->top_k) * p_ss);
            if (p_ss < sizeof(float) || p_ts < uint64_t(op->top_k) * p_ss) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            if (op->residual.handle != 0u) {
                const uint64_t res_rs = op->residual_row_stride_bytes ? op->residual_row_stride_bytes : y_rb;
                if (res_rs < y_rb) return reject(FTQ_ERROR_INVALID_ARG);
            }
        }
    }

    MetalPtExecPlan moe_pt_plan{};
    uint32_t exec_moe_prec_flags = op->prec_flags;
    if (any_pt) {
        uint64_t np64 = uint64_t(op->n_tokens) * uint64_t(op->top_k);
        uint32_t np = (np64 > UINT32_MAX) ? UINT32_MAX : uint32_t(np64);
        const bool is_wr = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE);
        const bool grouped_batch = !is_wr && ((exec_mode == FTQ_EXEC_DECODE) ? false
                                             : ((exec_mode == FTQ_EXEC_PREFILL) ? (np >= 1u)
                                             : metal_moe_auto_grouped_batch(c, tbl->max_slots, op->n_tokens, np)));
        auto pt_moe_caps = [&](const ftq_metal_moe_part *tp, bool &fp16_pipe, bool &w8_pipe, bool &fp16_safe,
                               bool &exact_i8, bool &approx_w8, bool &k_ok) {
            uint32_t pk_f16 = 0u, pk_i8 = 0u;
            const bool f16_dims_ok = metal_pt_align_up_checked(tp->cols, 32u, &pk_f16) &&
                                     pk_f16 <= uint32_t(INT32_MAX) && tp->rows <= uint32_t(INT32_MAX);
            const bool i8_dims_ok = metal_pt_align_up_checked(tp->cols, 64u, &pk_i8) &&
                                    pk_i8 <= kMaxMetalW8A8K && tp->rows <= uint32_t(INT32_MAX);
            fp16_safe = tp->all_fp16_mma_safe.load(std::memory_order_acquire);
            if (tp->is_pt) {
                const bool is_nvfp4 = (tp->pt_kind == FTQ_PT_E2M1_NVFP4_MUL || tp->pt_kind == FTQ_PT_E2M1_NVFP4_DIV);
                fp16_pipe = !is_wr && c->hasTensor && f16_dims_ok &&
                            (is_nvfp4 ? (c->ptMoeGroupedF16TensorNvfp4K16 != nil)
                                      : (c->ptMoeGroupedF16TensorK32 != nil));
                w8_pipe = !is_wr && c->hasTensor && (c->ptMoePrepSortedI8 != nil) &&
                          ((tp->pt_kind == FTQ_PT_E2M1_MXFP4) ? (c->ptMoeGroupedW8A8Mxfp4Tensor != nil)
                                                              : (c->ptMoeGroupedW8A8Nvfp4Tensor != nil));
                exact_i8 = tp->pt_all_exact_i8;
                approx_w8 = tp->pt_all_approx_w8a8;
                k_ok = i8_dims_ok;
            } else {
                const bool has_trellis_f16 = (tp->moe_grouped_tensor_uniform != nil) ||
                                             (tp->moe_grouped_mma_uniform != nil) ||
                                             (c->moeGroupedF16Tensor != nil) || (c->moeGroupedF16Mma != nil);
                id<MTLComputePipelineState> tr_w8_pipe =
                    tp->uniform_rate ? tp->moe_grouped_w8a8_tensor_uniform : c->moeGroupedW8A8Tensor;
                const bool has_trellis_w8 = c->hasTensor && tp->all_w8a8_eligible &&
                                            (c->moePrepSortedI8 != nil) && (tr_w8_pipe != nil);
                fp16_pipe = !is_wr && f16_dims_ok && has_trellis_f16;
                w8_pipe = !is_wr && has_trellis_w8;
                exact_i8 = false;
                approx_w8 = tp->all_w8a8_eligible;
                k_ok = (tp->pc_max <= kMaxMetalW8A8K);
            }
        };
        bool fp16_p0 = false, w8_p0 = false, fp16_s0 = false, ex0 = false, ap0 = false, kok0 = false;
        pt_moe_caps(tbl, fp16_p0, w8_p0, fp16_s0, ex0, ap0, kok0);
        bool fp16_p1 = true, w8_p1 = true, fp16_s1 = true, ex1 = true, ap1 = true, kok1 = true;
        if (tbl_gate) pt_moe_caps(tbl_gate, fp16_p1, w8_p1, fp16_s1, ex1, ap1, kok1);
        ftq_status pst = metal_pt_resolve_plan(
            op->prec_flags,
            grouped_batch,
            grouped_batch,
            fp16_s0 && fp16_s1,
            fp16_p0 && fp16_p1,
            ex0 && ex1,
            (ap0 || ex0) && (ap1 || ex1) && !(ex0 && ex1),
            w8_p0 && w8_p1,
            kok0 && kok1,
            &moe_pt_plan);
        if (pst != FTQ_OK) return reject(pst);
        if (moe_pt_plan.kind == MetalPtExecKind::F32) exec_moe_prec_flags = FTQ_PREC_F32 | exec_mode;
        else if (moe_pt_plan.kind == MetalPtExecKind::Fp16Mma) exec_moe_prec_flags = FTQ_PREC_ALLOW_FP16 | exec_mode;
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->capturable = 0u;
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            out_req->selected_path = FTQ_PATH_WEIGHTED_REDUCE;
            if (!any_pt && op->n_tokens > 0u && op->top_k > 0u && out_rows > 0u &&
                ((op->prec_flags & (FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8)) != 0u)) {
                size_t n_pairs_sz = 0u, ys_elems = 0u, ys_bytes = 0u;
                if (ftq_internal::safe_mul_size(size_t(op->n_tokens), size_t(op->top_k), &n_pairs_sz) &&
                    n_pairs_sz <= (UINT32_MAX - 256u)) {
                    const uint32_t gp_flags = op->prec_flags & (FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 | FTQ_EXEC_MODE_MASK);
                    ftq_metal_bridge::MoeGroupedPlan gp = ftq_metal_bridge::resolve_moe_grouped_plan(
                        c, tbl, gp_flags, op->n_tokens, uint32_t(n_pairs_sz));
                    if (gp.grouped &&
                        ftq_internal::safe_mul_size(n_pairs_sz, size_t(out_rows), &ys_elems) &&
                        ftq_internal::safe_mul_size(ys_elems, sizeof(float), &ys_bytes) &&
                        ys_bytes <= (128ull << 20)) {
                        out_req->extra_launches = 1u;
                        out_req->internal_scratch_bytes = uint64_t(ys_bytes);
                    }
                }
            }
        } else if (any_pt) {
            out_req->selected_path = moe_pt_plan.selected_path;
        } else {
            uint64_t np64 = uint64_t(op->n_tokens) * uint64_t(op->top_k);
            uint32_t np = (np64 > UINT32_MAX) ? UINT32_MAX : uint32_t(np64);
            ftq_metal_bridge::DualMoePlan dp = ftq_metal_bridge::harmonize_dual_moe_prec(
                c, tbl, tbl_gate, op->prec_flags, op->n_tokens, np);
            out_req->selected_path = dp.gp.grouped ? (dp.gp.use_w8a8 ? FTQ_PATH_W8A8_MMA : FTQ_PATH_FP16_MMA)
                                                   : FTQ_PATH_F32;
        }
        return FTQ_OK;
    }

    MetalCmdScope scope;
    ftq_status st = scope.begin(mut_c, cmd);
    if (st != FTQ_OK) return st;

    if (op->n_tokens > 0u && op->top_k > 0u) {
        const uint64_t y_rb = uint64_t(out_rows) * sizeof(float);
        if ((st = check_mtl_ftq_buf(op->ids, mut_c->device, ids_sp, 4u)) != FTQ_OK ||
            (st = check_mtl_ftq_buf(op->x, mut_c->device, x_sp, 4u)) != FTQ_OK ||
            (st = check_mtl_ftq_buf(op->y, mut_c->device, y_sp, 4u)) != FTQ_OK) {
            return scope.end(st);
        }
        if (op->expert_to_slot.handle != 0u) {
            size_t e2s_b = 0u;
            if (!ftq_internal::safe_mul_size(size_t(op->n_logical_experts), sizeof(int32_t), &e2s_b)) {
                return scope.end(FTQ_ERROR_BAD_SHAPE);
            }
            st = check_mtl_ftq_buf(op->expert_to_slot, mut_c->device, e2s_b, 4u);
            if (st != FTQ_OK) return scope.end(st);
        }
        if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
            st = check_mtl_ftq_buf(op->probs, mut_c->device, p_sp, 4u);
            if (st != FTQ_OK) return scope.end(st);
            if (op->residual.handle != 0u) {
                st = check_mtl_ftq_buf(op->residual, mut_c->device, res_sp, 4u);
                if (st != FTQ_OK) return scope.end(st);
            }
        }
        if (op->epilogue != nullptr) {
            auto check_moe_bias = [&](uint32_t kind, const ftq_buf &buf, uint64_t rs, uint64_t ts) -> ftq_status {
                if (kind == FTQ_BIAS_NONE) return check_mtl_ftq_buf(buf, mut_c->device, 0u, 1u, true);
                size_t bsp = size_t(y_rb);
                if (kind == FTQ_BIAS_FULL) {
                    uint64_t rrb = rs ? rs : y_rb;
                    uint64_t rtb = ts;
                    if (rtb == 0u && !ftq_internal::safe_mul_u64(op->top_k, rrb, &rtb)) return FTQ_ERROR_BAD_SHAPE;
                    if (!moe_span2d(op->n_tokens, rtb, op->top_k, rrb, y_rb, &bsp)) return FTQ_ERROR_BAD_SHAPE;
                }
                return check_mtl_ftq_buf(buf, mut_c->device, bsp, 4u);
            };
            if ((st = check_moe_bias(op->epilogue->bias_kind, op->epilogue->bias,
                                     op->epilogue->bias_row_stride_bytes,
                                     op->epilogue->bias_token_stride_bytes)) != FTQ_OK ||
                (st = check_moe_bias(op->epilogue->gate_bias_kind, op->epilogue->gate_bias,
                                     op->epilogue->gate_bias_row_stride_bytes,
                                     op->epilogue->gate_bias_token_stride_bytes)) != FTQ_OK) {
                return scope.end(st);
            }
        }
    }

    MetalMoeDesc desc{};
    desc.struct_size = sizeof(MetalMoeDesc);
    desc.flags = op->flags;
    desc.prec_flags = exec_moe_prec_flags;
    desc.n_tokens = op->n_tokens;
    desc.top_k = op->top_k;
    desc.n_x_slots = op->n_x_slots;
    desc.n_logical_experts = op->n_logical_experts;
    desc.ids_slot_stride_bytes = op->ids_slot_stride_bytes;
    desc.ids_token_stride_bytes = op->ids_token_stride_bytes;
    desc.x_slot_stride_bytes = op->x_slot_stride_bytes;
    desc.x_token_stride_bytes = op->x_token_stride_bytes;
    desc.y_slot_stride_bytes = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? 0u : op->y_slot_stride_bytes;
    desc.y_token_stride_bytes = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? 0u : op->y_token_stride_bytes;

    Buffer bids = op->ids.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->ids.handle : nil;
    Buffer be2s = op->expert_to_slot.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->expert_to_slot.handle : nil;
    Buffer bx   = op->x.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->x.handle : nil;
    Buffer by   = op->y.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->y.handle : nil;

    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        Buffer bprobs = (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->probs.handle;
        Buffer bres   = op->residual.handle ? (__bridge id<MTLBuffer>)(void *)(uintptr_t)op->residual.handle : nil;
        st = metal_encode_moe_gemm_f32_weighted_reduce(
            mut_c, tbl, scope.cmd, &desc,
            bids, (size_t)op->ids.offset,
            be2s, (size_t)op->expert_to_slot.offset,
            bx, (size_t)op->x.offset,
            bprobs, (size_t)op->probs.offset,
            op->probs_slot_stride_bytes, op->probs_token_stride_bytes,
            bres, (size_t)op->residual.offset,
            op->residual_row_stride_bytes,
            by, (size_t)op->y.offset,
            op->y_token_stride_bytes);
    } else if (op->epilogue != nullptr) {
        st = metal_encode_moe_gemm_f32_with_epilogue(
            mut_c, tbl, tbl_gate, scope.cmd, &desc,
            bids, (size_t)op->ids.offset,
            be2s, (size_t)op->expert_to_slot.offset,
            bx, (size_t)op->x.offset,
            by, (size_t)op->y.offset,
            op->epilogue);
    } else {
        st = metal_encode_moe_gemm_f32(
            mut_c, tbl, scope.cmd, &desc,
            bids, (size_t)op->ids.offset,
            be2s, (size_t)op->expert_to_slot.offset,
            bx, (size_t)op->x.offset,
            by, (size_t)op->y.offset);
    }
    return scope.end(st);
}

static ftq_status metal_op_check_cb(const void *ctx_impl, const ftq_op_check_arg *arg,
                                    ftq_op_requirements *out_req) {
    const auto *c = static_cast<const ftq_metal_ctx *>(ctx_impl);
    if (!c || !arg || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    switch (arg->op_kind) {
        case FTQ_OP_LINEAR: {
            if (!arg->weight || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_linear_op *>(arg->op_desc);
            ftq_status st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                              (uint32_t)sizeof(ftq_linear_op), 4096u);
            if (st != FTQ_OK) return st;
            return metal_linear_check_and_run(c, arg->weight, op, out_req, false, nullptr, nullptr);
        }
        case FTQ_OP_MOE_ROUTED: {
            if (!arg->moe_proj.table || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_moe_routed_op *>(arg->op_desc);
            ftq_status st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                              (uint32_t)sizeof(ftq_moe_routed_op), 4096u);
            if (st != FTQ_OK) return st;
            return metal_moe_check_and_run(c, arg->moe_proj, op, out_req, false, nullptr, nullptr);
        }
        case FTQ_OP_GET_ROWS: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *w = static_cast<const ftq_metal_tensor *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_get_rows_op *>(arg->op_desc);
            ftq_status st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                              (uint32_t)sizeof(ftq_get_rows_op), 4096u);
            if (st != FTQ_OK) return st;
            if (op->dst_dtype != FTQ_DTYPE_F32 || (!w->is_row_tile && w->outSigns) ||
                (op->flags & FTQ_GET_ROWS_STRICT_OOB) != 0u || op->flags > FTQ_GET_ROWS_STRICT_OOB ||
                op->status.handle != 0u) {
                out_req->supported = 0u;
                out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
                return FTQ_OK;
            }
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = w->pt.is_pt ? FTQ_PATH_PASSTHROUGH_F32
                                                 : (w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32);
            return FTQ_OK;
        }
        case FTQ_OP_DECODE: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *w = static_cast<const ftq_metal_tensor *>(arg->weight->impl);
            const auto *op = static_cast<const ftq_decode_op *>(arg->op_desc);
            ftq_status st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                              (uint32_t)sizeof(ftq_decode_op), 4096u);
            if (st != FTQ_OK) return st;
            const uint32_t expected_tr = (w->pt.is_pt || w->is_row_tile) ? w->fmt.rows : (w->pr / 16u);
            if (op->domain > FTQ_DOMAIN_STORED) {
                out_req->supported = 0u;
                out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
                return FTQ_OK;
            }
            if (w->pt.is_pt) {
                ftq_status vst = metal_pt_validate_decode_desc(w, op);
                if (vst != FTQ_OK) {
                    out_req->supported = 0u;
                    out_req->reject_reason = vst;
                    return FTQ_OK;
                }
                out_req->supported = 1u;
                out_req->reject_reason = FTQ_OK;
                out_req->selected_path = FTQ_PATH_PASSTHROUGH_F32;
                return FTQ_OK;
            }
            if ((op->flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) {
                out_req->supported = 0u;
                out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
                return FTQ_OK;
            }
            if ((op->dst_dtype != FTQ_DTYPE_F32 && op->dst_dtype != FTQ_DTYPE_F16 && op->dst_dtype != FTQ_DTYPE_I8) ||
                (op->dst_dtype == FTQ_DTYPE_I8 && (op->domain != FTQ_DOMAIN_STORED || w->is_row_tile)) ||
                op->tile_row_begin != 0u || (op->tile_row_end != 0u && op->tile_row_end != expected_tr)) {
                out_req->supported = 0u;
                out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
                return FTQ_OK;
            }
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
            return FTQ_OK;
        }
        case FTQ_OP_FWHT128: {
            if (!arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_fwht128_op *>(arg->op_desc);
            ftq_status st = ftq_internal::validate_ext_struct(op, op->struct_size,
                                                              (uint32_t)sizeof(ftq_fwht128_op), 4096u);
            if (st != FTQ_OK) return st;
            if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) {
                out_req->supported = 0u;
                out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
                return FTQ_OK;
            }
            if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) {
                out_req->supported = 0u;
                out_req->reject_reason = FTQ_ERROR_INVALID_ARG;
                return FTQ_OK;
            }
            out_req->supported = 1u;
            out_req->reject_reason = FTQ_OK;
            out_req->selected_path = FTQ_PATH_F32;
            return FTQ_OK;
        }
        default:
            out_req->supported = 0u;
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
    }
}

static ftq_status metal_linear_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_weight *w, const ftq_linear_op *op) {
    @autoreleasepool {
        auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
        return metal_linear_check_and_run(c, w, op, nullptr, true, c, cmd);
    }
}

static ftq_status metal_moe_routed_cb(void *ctx_impl, const ftq_cmd *cmd, ftq_projection proj,
                                      const ftq_moe_routed_op *op) {
    @autoreleasepool {
        auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
        return metal_moe_check_and_run(c, proj, op, nullptr, true, c, cmd);
    }
}

static ftq_status metal_get_rows_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_weight *w_handle,
                                    const ftq_get_rows_op *op) {
    @autoreleasepool {
        auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
        if (!c || !w_handle || !w_handle->impl || !op) return FTQ_ERROR_INVALID_ARG;
        const auto *w = static_cast<const ftq_metal_tensor *>(w_handle->impl);
        MetalCmdScope scope;
        ftq_status st = scope.begin(c, cmd);
        if (st != FTQ_OK) return st;
        return scope.end(metal_get_rows_exec(c, w, scope.cmd, op));
    }
}

static ftq_status metal_decode_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_weight *w_handle,
                                  const ftq_decode_op *op) {
    @autoreleasepool {
        auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
        if (!c || !w_handle || !w_handle->impl || !op) return FTQ_ERROR_INVALID_ARG;
        const auto *w = static_cast<const ftq_metal_tensor *>(w_handle->impl);
        MetalCmdScope scope;
        ftq_status st = scope.begin(c, cmd);
        if (st != FTQ_OK) return st;
        return scope.end(metal_decode_exec(c, w, scope.cmd, op));
    }
}

static ftq_status metal_fwht128_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_fwht128_op *op) {
    @autoreleasepool {
        auto *c = static_cast<ftq_metal_ctx *>(ctx_impl);
        if (!c || !op) return FTQ_ERROR_INVALID_ARG;
        MetalCmdScope scope;
        ftq_status st = scope.begin(c, cmd);
        if (st != FTQ_OK) return st;
        return scope.end(metal_fwht128_exec(c, scope.cmd, op));
    }
}

const ftq_backend_vtable g_metal_vtable = {
    (uint32_t)sizeof(ftq_backend_vtable),
    FTQ_INTERNAL_VTABLE_ABI,
    FTQ_BUILD_ID_U64,
    FTQ_BACKEND_METAL,
    1u, /* supports_passthrough */
    metal_ctx_destroy_cb,
    metal_ctx_get_info_cb,
    metal_ctx_warmup_cb,
    metal_weight_bind_cb,
    metal_weight_destroy_cb,
    metal_moe_table_create_impl,
    metal_moe_table_update_slot_impl,
    metal_moe_table_evict_slot_impl,
    metal_moe_table_get_info_impl,
    metal_moe_table_destroy_impl,
    metal_op_check_cb,
    metal_linear_cb,
    metal_moe_routed_cb,
    nullptr,
    metal_get_rows_cb,
    metal_decode_cb,
    metal_fwht128_cb,
    nullptr,
};

} // namespace

extern "C" {

FTQ_METAL_API ftq_status ftq_ctx_create_metal(void *mtl_device, ftq_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = nil;
        if (mtl_device != nullptr) {
            id<NSObject> obj = (__bridge id<NSObject>)mtl_device;
            if (![obj conformsToProtocol:@protocol(MTLDevice)]) return FTQ_ERROR_INVALID_ARG;
            dev = (id<MTLDevice>)obj;
        } else {
            dev = MTLCreateSystemDefaultDevice();
        }
        ftq_metal_ctx *impl = nullptr;
        ftq_status st = create_ctx_for_device(dev, &impl);
        if (st != FTQ_OK) return st;
        st = ftq_internal_wrap_ctx(FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64,
                                   &g_metal_vtable, impl, out_ctx);
        if (st != FTQ_OK) {
            delete impl;
            return st;
        }
        return FTQ_OK;
    }
}

FTQ_METAL_API void *ftq_metal_device(const ftq_ctx *ctx) {
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_METAL || !ctx->impl) {
        return nullptr;
    }
    const auto *c = static_cast<const ftq_metal_ctx *>(ctx->impl);
    return (__bridge void *)c->device;
}

FTQ_METAL_API ftq_status ftq_metal_buffer_from_mmap_file(const ftq_ctx *ctx, const char *path,
                                                         uint64_t file_offset, uint64_t length,
                                                         void **out_mtl_buf, uint64_t *out_mapped_bytes) {
    if (out_mapped_bytes) *out_mapped_bytes = 0u;
    if (!out_mtl_buf) return FTQ_ERROR_INVALID_ARG;
    *out_mtl_buf = nullptr;
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_METAL || !ctx->impl ||
        !path || path[0] == '\0') {
        return FTQ_ERROR_INVALID_ARG;
    }
    const auto *c = static_cast<const ftq_metal_ctx *>(ctx->impl);
    if (!c->device) return FTQ_ERROR_BACKEND;

    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0 || (ps & (ps - 1L)) != 0L) return FTQ_ERROR_BACKEND;
    const uint64_t page_sz = (uint64_t)ps;
    if ((file_offset & (page_sz - 1ull)) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    if (file_offset > (uint64_t)std::numeric_limits<off_t>::max()) return FTQ_ERROR_INVALID_ARG;

    int open_flags = O_RDONLY;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path, open_flags);
    if (fd < 0) return FTQ_ERROR_IO;

    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < 0) {
        ::close(fd);
        return FTQ_ERROR_IO;
    }
    const uint64_t file_sz = (uint64_t)st_buf.st_size;
    if (file_offset >= file_sz) {
        ::close(fd);
        return (file_sz == 0ull || file_offset == file_sz) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_ERROR_INVALID_ARG;
    }
    const uint64_t avail = file_sz - file_offset;
    const uint64_t eff_len = (length == 0ull) ? avail : length;
    if (eff_len == 0ull || eff_len > avail) {
        ::close(fd);
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    if (eff_len > UINT64_MAX - (page_sz - 1ull)) {
        ::close(fd);
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint64_t aligned_len = (eff_len + (page_sz - 1ull)) & ~(page_sz - 1ull);
    if (aligned_len > (uint64_t)SIZE_MAX || aligned_len > (uint64_t)c->device.maxBufferLength) {
        ::close(fd);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    const size_t map_len = (size_t)eff_len;
    void *ptr = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)file_offset);
    ::close(fd);
    if (ptr == MAP_FAILED || !ptr) return FTQ_ERROR_IO;

    @autoreleasepool {
        auto unmapped = std::make_shared<std::atomic<bool>>(false);
        id<MTLBuffer> buf = [c->device newBufferWithBytesNoCopy:ptr
                                                         length:(NSUInteger)aligned_len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:^(void *p, NSUInteger /*len*/) {
                                                        if (!unmapped->exchange(true, std::memory_order_acq_rel)) {
                                                            ::munmap(p, map_len);
                                                        }
                                                    }];
        if (!buf) {
            if (!unmapped->exchange(true, std::memory_order_acq_rel)) {
                ::munmap(ptr, map_len);
            }
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        *out_mtl_buf = (__bridge_retained void *)buf;
        if (out_mapped_bytes) *out_mapped_bytes = eff_len;
        return FTQ_OK;
    }
}

FTQ_METAL_API ftq_status ftq_metal_buffer_from_host_nocopy(const ftq_ctx *ctx, void *page_aligned_ptr,
                                                           uint64_t page_aligned_bytes,
                                                           ftq_metal_deallocator_fn deallocator,
                                                           void *user, void **out_mtl_buf) {
    if (!out_mtl_buf) return FTQ_ERROR_INVALID_ARG;
    *out_mtl_buf = nullptr;
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_METAL || !ctx->impl ||
        !page_aligned_ptr || page_aligned_bytes == 0ull) {
        return FTQ_ERROR_INVALID_ARG;
    }
    const auto *c = static_cast<const ftq_metal_ctx *>(ctx->impl);
    if (!c->device) return FTQ_ERROR_BACKEND;

    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0 || (ps & (ps - 1L)) != 0L) return FTQ_ERROR_BACKEND;
    const uint64_t page_sz = (uint64_t)ps;
    if ((((uintptr_t)page_aligned_ptr & (uintptr_t)(page_sz - 1ull)) != 0u) ||
        ((page_aligned_bytes & (page_sz - 1ull)) != 0ull)) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    if (page_aligned_bytes > (uint64_t)SIZE_MAX || page_aligned_bytes > (uint64_t)c->device.maxBufferLength) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = nil;
        if (deallocator != nullptr) {
            auto armed = std::make_shared<std::atomic<bool>>(false);
            buf = [c->device newBufferWithBytesNoCopy:page_aligned_ptr
                                               length:(NSUInteger)page_aligned_bytes
                                              options:MTLResourceStorageModeShared
                                          deallocator:^(void *p, NSUInteger len) {
                                              if (armed->exchange(false, std::memory_order_acq_rel)) {
                                                  deallocator(p, (uint64_t)len, user);
                                              }
                                          }];
            if (!buf) return FTQ_ERROR_OUT_OF_MEMORY;
            armed->store(true, std::memory_order_release);
        } else {
            buf = [c->device newBufferWithBytesNoCopy:page_aligned_ptr
                                               length:(NSUInteger)page_aligned_bytes
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
            if (!buf) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        *out_mtl_buf = (__bridge_retained void *)buf;
        return FTQ_OK;
    }
}

FTQ_METAL_API void ftq_metal_buffer_release(void *mtl_buf) {
    if (!mtl_buf) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)mtl_buf;
        (void)buf;
    }
}

} // extern "C"

/* ---------- Internal bridge accessors for the fused epilogue TU (ftq_metal_epilogue.mm) ---------- */
namespace ftq_metal_bridge {

id<MTLDevice> ctx_device(const ftq_metal_ctx *c) {
    return c ? c->device : nil;
}

static std::mutex g_archive_serialize_mu;
static std::atomic<uint64_t> g_archive_tmp_seq{0};

#ifdef FTQ_METAL_EMBEDDED
static dispatch_data_t embedded_library(const char *key) {
    auto blob = [](const auto &bytes) {
        return dispatch_data_create(bytes, sizeof(bytes) - 1, nullptr, ^{});
    };
#include "libraries.inc"
    return nil;
}
#endif

id<MTLLibrary> load_library(id<MTLDevice> dev, const char *key, NSString *source,
                            MTLCompileOptions *options, NSError **error) {
#ifdef FTQ_METAL_EMBEDDED
    if (dispatch_data_t data = embedded_library(key)) {
        if (id<MTLLibrary> library = [dev newLibraryWithData:data error:nil])
            return library;
    }
#endif
    // A newer SDK's metallib may be unreadable on the deployment OS.
    return [dev newLibraryWithSource:source options:options error:error];
}

#ifdef FTQ_DEVICE_ARCHIVE
#include "device.h"
// Metal accepts only a file URL. Keep the dylib self-contained and unlink the
// private staging file as soon as Metal opens it. Never update this archive.
#ifdef FTQ_METAL_UNIVERSAL
static NSData *native_slice(NSString *gpu) API_AVAILABLE(macos(13.0)) {
    auto inflate = [](const char *data, size_t size, size_t expected) -> NSData * {
        NSData *compressed = [NSData dataWithBytesNoCopy:const_cast<char *>(data) length:size freeWhenDone:NO];
        NSData *raw = [compressed decompressedDataUsingAlgorithm:NSDataCompressionAlgorithmZlib error:nil];
        return raw.length == expected ? raw : nil;
    };
#include "device.inc"
    return nil;
}
#endif

static id<MTLBinaryArchive> open_embedded_archive(id<MTLDevice> dev) API_AVAILABLE(macos(13.0)) {
#ifdef FTQ_METAL_UNIVERSAL
    NSData *slice = native_slice(dev.architecture.name);
    const void *bytes = slice.bytes;
    const size_t length = slice.length;
#else
    static const char bytes[] =
#include "device.inc"
    ;
    const size_t length = sizeof(bytes) - 1;
#endif
    NSString *path = [NSTemporaryDirectory() stringByAppendingPathComponent:@"ftq-metal.XXXXXX"];
    if (!path || !length) return nil;
    std::string name(path.fileSystemRepresentation);
    int fd = ::mkstemp(name.data());
    if (fd < 0) return nil;
    const auto written = ::write(fd, bytes, length);
    ::close(fd);
    id<MTLBinaryArchive> result = nil;
    if (written == static_cast<ssize_t>(length)) {
        auto desc = [MTLBinaryArchiveDescriptor new];
        desc.url = [NSURL fileURLWithFileSystemRepresentation:name.c_str() isDirectory:NO relativeToURL:nil];
        result = [dev newBinaryArchiveWithDescriptor:desc error:nil];
    }
    ::unlink(name.c_str());
    return result;
}
#endif

id archive_open(id<MTLDevice> dev, const char *tag, NSString *source, const char *opts_tag) {
    if (!dev || !tag || !source || !opts_tag) return nil;
#ifdef FTQ_DEVICE_ARCHIVE
    if (@available(macOS 13.0, *)) {
        if (!std::getenv("FTQ_METAL_CACHE")) {
#ifndef FTQ_METAL_UNIVERSAL
            if (![dev.architecture.name isEqualToString:@FTQ_DEVICE_ARCH]) return nil;
#endif
            static id<MTLBinaryArchive> native = open_embedded_archive(dev);
            if (!native || native.device != dev) return nil;
            auto ar = [FTQPipelineArchive new];
            ar->archive = native;
            ar->tag = std::string(tag) + ":" + opts_tag;
            ar->loaded_from_disk = true;
            ar->log_enabled = ftq_metal_cache_log_enabled();
            return ar;
        }
    }
#endif
    if (ftq_metal_cache_disabled()) return nil;
    if (@available(macOS 11.0, *)) {
        @autoreleasepool {
            NSString *dir = ftq_metal_cache_dir();
            NSFileManager *fm = [NSFileManager defaultManager];
            NSError *dirErr = nil;
            if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&dirErr]) {
                return nil;
            }
            const char *utf8 = source.UTF8String;
            if (!utf8) return nil;
            const size_t len = std::strlen(utf8);
            const uint64_t hash = metal_hash_bytes_fnv1a(utf8, len);
            const NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
            NSString *prefix = [NSString stringWithFormat:@"ftq-%s-%llx-%ld.%ld.%ld-%s-",
                                tag, (unsigned long long)dev.registryID,
                                (long)os.majorVersion, (long)os.minorVersion, (long)os.patchVersion,
                                opts_tag];
            NSString *name = [NSString stringWithFormat:@"%@%016llx-%zu.metalarc",
                              prefix, (unsigned long long)hash, len];
            NSString *fullPath = [dir stringByAppendingPathComponent:name];

            // Never scan or delete sibling files/directories. Only attempt to load if the exact
            // target path is a regular file; corrupt archives are replaced via atomic rename on flush.
            struct stat st{};
            const bool is_reg = (::stat(fullPath.fileSystemRepresentation, &st) == 0 && S_ISREG(st.st_mode));
            MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
            if (is_reg) desc.url = [NSURL fileURLWithPath:fullPath];
            NSError *err = nil;
            id<MTLBinaryArchive> bin = [dev newBinaryArchiveWithDescriptor:desc error:&err];
            bool loaded = (bin != nil && is_reg);
            if (!bin && is_reg) {
                MTLBinaryArchiveDescriptor *fresh = [MTLBinaryArchiveDescriptor new];
                err = nil;
                bin = [dev newBinaryArchiveWithDescriptor:fresh error:&err];
                loaded = false;
            }
            if (!bin) return nil;
            FTQPipelineArchive *ar = [FTQPipelineArchive new];
            ar->archive = bin;
            ar->path = fullPath;
            ar->tag = std::string(tag) + ":" + opts_tag;
            ar->loaded_from_disk = loaded;
            ar->dirty = false;
            ar->logged_warm = false;
            ar->log_enabled = ftq_metal_cache_log_enabled();
            ar->hits = 0;
            ar->misses = 0;
            ar->added = 0;
            return ar;
        }
    }
    return nil;
}

void archive_flush(id archive_obj) {
    if (!archive_obj) return;
    if (@available(macOS 11.0, *)) {
        FTQPipelineArchive *ar = (FTQPipelineArchive *)archive_obj;
        std::lock_guard<std::mutex> guard(ar->mu);
        if (!ar->dirty) {
            if (ar->log_enabled && !ar->logged_warm && (ar->hits > 0 || ar->misses > 0)) {
                std::fprintf(stderr, "[ftq-metal-cache] %s: hits=%llu misses=%llu added=%llu flushed=0\n",
                             ar->tag.c_str(), (unsigned long long)ar->hits,
                             (unsigned long long)ar->misses, (unsigned long long)ar->added);
                // Read-only archives can see more specializations after each flush.
                if (ar->path) ar->logged_warm = true;
                else ar->hits = ar->misses = 0;
            }
            return;
        }
        @autoreleasepool {
            const uint64_t seq = g_archive_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
            std::string tmpl = std::string(ar->path.fileSystemRepresentation) + ".tmp." +
                               std::to_string((int)getpid()) + "." + std::to_string((unsigned long long)seq) +
                               ".XXXXXX";
            const int fd = ::mkstemp(tmpl.data());
            if (fd < 0) {
                if (ar->log_enabled) {
                    std::fprintf(stderr, "[ftq-metal-cache] %s: hits=%llu misses=%llu added=%llu flushed=0 errno=%d\n",
                                 ar->tag.c_str(), (unsigned long long)ar->hits,
                                 (unsigned long long)ar->misses, (unsigned long long)ar->added, errno);
                    ar->logged_warm = true;
                }
                return;
            }
            ::close(fd);
            NSString *tmpPath = [NSString stringWithUTF8String:tmpl.c_str()];
            NSURL *tmpUrl = tmpPath ? [NSURL fileURLWithPath:tmpPath] : nil;
            NSError *err = nil;
            bool ok = false;
            if (tmpUrl) {
                // Serialize Metal's internal binary archive writer across contexts in this process.
                std::lock_guard<std::mutex> sguard(g_archive_serialize_mu);
                ok = [ar->archive serializeToURL:tmpUrl error:&err];
            }
            if (ok) {
                const int rc = std::rename(tmpl.c_str(), ar->path.fileSystemRepresentation);
                ok = (rc == 0);
            }
            if (!ok) {
                ::unlink(tmpl.c_str());
            } else {
                ar->dirty = false;
                ar->loaded_from_disk = true;
            }
            if (ar->log_enabled) {
                std::fprintf(stderr, "[ftq-metal-cache] %s: hits=%llu misses=%llu added=%llu flushed=%d\n",
                             ar->tag.c_str(), (unsigned long long)ar->hits,
                             (unsigned long long)ar->misses, (unsigned long long)ar->added, ok ? 1 : 0);
                ar->logged_warm = true;
            }
        }
    }
}

id<MTLComputePipelineState> archive_pipeline(id archive_obj, id<MTLDevice> dev, id<MTLLibrary> lib,
                                             NSString *name, MTLFunctionConstantValues *constants,
                                             NSUInteger min_threads) {
    if (!dev || !lib || !name) return nil;
    NSError *error = nil;
    id<MTLFunction> fn = constants
                             ? [lib newFunctionWithName:name constantValues:constants error:&error]
                             : [lib newFunctionWithName:name];
    if (!constants && fn && fn.functionConstantsDictionary.count > 0) {
        MTLFunctionConstantValues *empty = [MTLFunctionConstantValues new];
        fn = [lib newFunctionWithName:name constantValues:empty error:&error];
    }
    if (!fn) {
        NSLog(@"FTQ Metal pipeline %@: %@", name, error);
        return nil;
    }
    Pipeline p = nil;
    if (archive_obj) {
        if (@available(macOS 11.0, *)) {
            FTQPipelineArchive *ar = (FTQPipelineArchive *)archive_obj;
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            bool try_cache = false;
            {
                std::lock_guard<std::mutex> guard(ar->mu);
                try_cache = (ar->loaded_from_disk || ar->added > 0);
            }
            if (try_cache) {
                desc.binaryArchives = @[ ar->archive ];
                error = nil;
                p = [dev newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                    reflection:nil
                                                         error:&error];
                if (p) {
                    std::lock_guard<std::mutex> guard(ar->mu);
                    ar->hits++;
                }
            }
            // Embedded archives are read-only. Reuse the specialized function
            // on a miss, without adding a second synchronous compilation.
            if (!p && !ar->path) {
                if (ar->log_enabled && try_cache) {
                    std::lock_guard<std::mutex> guard(ar->mu);
                    ar->misses++;
                }
                error = nil;
                p = [dev newComputePipelineStateWithFunction:fn error:&error];
            } else if (!p) {
                desc.binaryArchives = nil;
                error = nil;
                p = [dev newComputePipelineStateWithDescriptor:desc
                                                       options:MTLPipelineOptionNone
                                                    reflection:nil
                                                         error:&error];
                if (p) {
                    std::lock_guard<std::mutex> guard(ar->mu);
                    NSError *addErr = nil;
                    if ([ar->archive addComputePipelineFunctionsWithDescriptor:desc error:&addErr]) {
                        ar->dirty = true;
                        ar->added++;
                    }
                    ar->misses++;
                }
            }
        }
    }
    if (!p && !archive_obj) {
        error = nil;
        p = [dev newComputePipelineStateWithFunction:fn error:&error];
    }
    if (!p) {
        NSLog(@"FTQ Metal pipeline %@: %@", name, error);
        return nil;
    }
    if (min_threads > 0u && (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < min_threads)) {
        return nil;
    }
    return p;
}

void ctx_flush_archives(const ftq_metal_ctx *c) {
    if (!c) return;
    archive_flush(c->archiveSafe);
    archive_flush(c->archiveFast);
    archive_flush(c->archiveTensor);
    archive_flush(c->archiveTensorFp4);
}

id ctx_lifetime_anchor(const ftq_metal_ctx *c) {
    return c ? (id)c->cache : nil;
}

id ctx_get_epilogue_state(const ftq_metal_ctx *c) {
    if (!c) return nil;
    const void *p = c->epilogue_fast_ptr.load(std::memory_order_acquire);
    return p ? (__bridge id)p : nil;
}

void ctx_set_epilogue_state(const ftq_metal_ctx *c, id state) {
    if (!c || !state) return;
    std::lock_guard<std::mutex> guard(const_cast<ftq_metal_ctx *>(c)->lock);
    if (!c->epilogue_state_owner) {
        c->epilogue_state_owner = state;
        c->epilogue_fast_ptr.store((__bridge const void *)state, std::memory_order_release);
    }
}

bool ctx_has_tensor_ops(const ftq_metal_ctx *c) {
    return c && c->hasTensor && c->libraryTensor != nil;
}

bool ctx_has_fp4_tensor_ops(const ftq_metal_ctx *c) {
    return c && c->hasFp4Tensor && c->libraryTensorFp4 != nil;
}

bool ctx_is_apple10(const ftq_metal_ctx *c) {
    return c && c->isApple10;
}

bool moe_auto_grouped_batch(const ftq_metal_ctx *c, uint32_t max_slots, uint32_t n_tokens, uint32_t n_pairs) {
    return ftq_metal_internal::metal_moe_auto_grouped_batch(c, max_slots, n_tokens, n_pairs);
}

id<MTLComputePipelineState> ctx_pipeline(const ftq_metal_ctx *c, CtxPipe which) {
    if (!c) return nil;
    switch (which) {
        case CtxPipe::f32_strided_pad_fwht_batch: return c->f32StridedPadFwhtBatch;
        case CtxPipe::f32_strided_pad_fwht_scale_f16_batch: return c->f32StridedPadFwhtScaleF16Batch;
        case CtxPipe::f32_strided_pad_scale_f16_batch: return c->f32StridedPadScaleF16Batch;
        case CtxPipe::f32_strided_pad_fwht_scale_i8_batch: return c->f32StridedPadFwhtScaleI8Batch;
        case CtxPipe::f32_strided_pad_scale_i8_batch: return c->f32StridedPadScaleI8Batch;
        case CtxPipe::moe_zero_u32: return c->moeZeroU32;
        case CtxPipe::moe_hist_pairs: return c->moeHistPairs;
        case CtxPipe::moe_scan_emit_tiles: return c->moeScanEmitTiles;
        case CtxPipe::moe_scatter_pairs: return c->moeScatterPairs;
        case CtxPipe::moe_prep_sorted_f16: return c->moePrepSortedF16;
        case CtxPipe::moe_prep_sorted_f16_norot: return c->moePrepSortedF16Norot;
        case CtxPipe::moe_prep_sorted_i8: return c->moePrepSortedI8;
        case CtxPipe::moe_prep_sorted_i8_norot: return c->moePrepSortedI8Norot;
        case CtxPipe::moe_zero_missing_f32: return c->moeZeroMissingF32;
        case CtxPipe::moe_route_map_tiles: return c->moeRouteMapTiles;
        case CtxPipe::moe_fwht_pre_unique_f32: return c->moeFwhtPreUniqueF32;
    }
    return nil;
}

bool tensor_view(const ftq_metal_ctx *c, const ftq_metal_tensor *w, TensorView *out) {
    if (!c || !w || w->owner != c || !out) return false;
    out->payload = w->payload;
    out->tile_row_rates = w->tile_row_rates;
    out->scales = w->scales;
    out->lut_half2 = w->lutHalf2;
    out->lut_e2m1 = w->lutE2M1;
    out->lut_i8 = w->lutI8;
    out->in_signs = w->inSigns;
    out->out_signs = w->outSigns;
    out->payload_offset_bytes = w->payload_offset_bytes;
    out->in_signs_offset = w->inSignsOffset;
    out->out_signs_offset = w->outSignsOffset;
    out->fmt = w->fmt;
    out->pr = w->pr;
    out->pc = w->pc;
    out->lut_entries = w->lutEntries;
    out->lut_hash = w->lut_hash;
    out->e2m1_clut_override = w->e2m1_clut_override;
    out->use_fp4_tensor = w->use_fp4_tensor;
    out->fp16_mma_safe = w->fp16_mma_safe;
    out->w8a8_eligible = w->w8a8_eligible;
    out->is_pt = w->pt.is_pt;
    out->is_e2m1 = w->is_e2m1;
    return true;
}

bool moe_table_view(const ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, MoeTableView *out) {
    if (!c || !tbl || tbl->owner != c || !out) return false;
    out->blob = tbl->blob_buf;
    out->slots = tbl->slots_buf;
    out->slot_valid = tbl->slot_valid_buf;
    out->row_rates_pool = tbl->row_rates_pool;
    out->scales_pool = tbl->scales_pool;
    out->lut_half2_pool = tbl->lut_half2_pool;
    out->lut_e2m1_pool = tbl->lut_e2m1_pool;
    out->lut_i8_pool = tbl->lut_i8_pool;
    out->max_slots = tbl->max_slots;
    out->rows = tbl->rows;
    out->cols = tbl->cols;
    out->pr_max = tbl->pr_max;
    out->pc_max = tbl->pc_max;
    out->n_unique_luts = tbl->n_unique_luts;
    out->lut_hash = tbl->lut_hash;
    out->e2m1_clut_override = tbl->e2m1_clut_override;
    out->use_fp4_tensor = tbl->use_fp4_tensor;
    out->has_rot_in = tbl->has_rot_in;
    out->has_rot_out = tbl->has_rot_out;
    out->shared_rot_in = tbl->shared_rot_in;
    out->shared_rot_out = tbl->shared_rot_out;
    out->shared_signs_in_off = tbl->shared_signs_in_off;
    out->shared_signs_out_off = tbl->shared_signs_out_off;
    out->all_fp16_mma_safe = tbl->all_fp16_mma_safe.load(std::memory_order_acquire);
    out->all_w8a8_eligible = tbl->all_w8a8_eligible;
    out->is_pt = tbl->is_pt;
    out->single_builtin_lut = tbl->single_builtin_lut;
    out->single_unique_lut = tbl->single_unique_lut;
    out->all_e2m1 = tbl->all_e2m1;
    out->builtin_lut_kind = tbl->builtin_lut_kind;
    out->builtin_lut_id = tbl->builtin_lut_id;
    out->builtin_lut_version = tbl->builtin_lut_version;
    out->uniform_rate = false;
    out->u_nc = 0u;
    out->u_fine_bits = 0u;
    out->u_lut_entries = 0u;
    if (tbl->uniform_rate) {
        out->uniform_rate = true;
        out->u_nc = tbl->u_nc;
        out->u_fine_bits = tbl->u_fb;
        out->u_lut_entries = tbl->u_lut_entries;
    }
    return true;
}

id<MTLBuffer> checkout_scratch(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd, size_t bytes) {
    return ftq_metal_internal::checkout_scratch(c, cmd, bytes);
}

id<MTLComputeCommandEncoder> acquire_encoder(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd,
                                            bool *out_owned, bool *out_concurrent) {
    return ftq_metal_internal::acquire_encoder(c, cmd, out_owned, out_concurrent);
}

const char *shader_source(ShaderPart part) {
    switch (part) {
        case ShaderPart::common: return kShaderCommon;
        case ShaderPart::core: return kShaderCore;
        case ShaderPart::gemm_moe: return kShaderGemmMoe;
        case ShaderPart::tensor: return kShaderTensor;
        case ShaderPart::tensor_fp4: return kShaderTensorFp4;
    }
    return nullptr;
}

MoeGroupedPlan resolve_moe_grouped_plan(const ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, uint32_t flags,
                                        uint32_t n_tokens, uint32_t n_pairs) {
    MoeGroupedPlan out{};
    if (!c || !tbl || tbl->owner != c || tbl->max_slots == 0u || n_pairs == 0u) return out;
    const uint32_t exec_mode = FTQ_EXEC_MODE(flags);
    if (exec_mode == FTQ_EXEC_DECODE) return out;
    if (exec_mode != FTQ_EXEC_PREFILL &&
        !ftq_metal_internal::metal_moe_auto_grouped_batch(c, tbl->max_slots, n_tokens, n_pairs)) return out;
    id<MTLComputePipelineState> w8a8_pipe =
        tbl->uniform_rate ? tbl->moe_grouped_w8a8_tensor_uniform : c->moeGroupedW8A8Tensor;
    const bool use_w8a8 =
        ((flags & FTQ_PREC_ALLOW_W8A8) != 0u) && c->hasTensor && (w8a8_pipe != nil) &&
        tbl->all_w8a8_eligible && (tbl->pc_max <= ftq_metal_internal::kMaxMetalW8A8K) &&
        (c->moePrepSortedI8 != nil);
    const bool use_fp16_grouped =
        (!use_w8a8) && ((flags & FTQ_PREC_ALLOW_FP16) != 0u) && tbl->all_fp16_mma_safe.load(std::memory_order_acquire);
    id<MTLComputePipelineState> grouped_pipe = nil;
    bool use_tensor_grouped = false;
    if (use_w8a8) {
        grouped_pipe = w8a8_pipe;
        use_tensor_grouped = true;
    } else if (use_fp16_grouped) {
        const bool can_fp4 =
            tbl->uniform_rate && ((tbl->pc_max & 31u) == 0u) && (tbl->moe_grouped_fp4_tensor_uniform != nil);
        grouped_pipe =
            tbl->uniform_rate
                ? (can_fp4 ? tbl->moe_grouped_fp4_tensor_uniform
                           : (tbl->moe_grouped_tensor_uniform ? tbl->moe_grouped_tensor_uniform : tbl->moe_grouped_mma_uniform))
                : (c->moeGroupedF16Tensor ? c->moeGroupedF16Tensor : c->moeGroupedF16Mma);
        use_tensor_grouped =
            (grouped_pipe == tbl->moe_grouped_fp4_tensor_uniform ||
             grouped_pipe == tbl->moe_grouped_tensor_uniform ||
             grouped_pipe == c->moeGroupedF16Tensor);
    }
    if (!grouped_pipe) return out;
    out.grouped = true;
    out.use_w8a8 = use_w8a8;
    out.use_tensor_grouped = use_tensor_grouped;
    out.grouped_pipe = grouped_pipe;
    out.tile_m =
        (use_tensor_grouped && c->device.maxThreadgroupMemoryLength >= 16384u && n_pairs > 22u * tbl->max_slots)
            ? 64u
            : 32u;
    return out;
}

DualMoePlan harmonize_dual_moe_prec(const ftq_metal_ctx *c, const ftq_metal_moe_part *tbl,
                                    const ftq_metal_moe_part *tbl_gate, uint32_t prec_flags,
                                    uint32_t n_tokens, uint32_t n_pairs) {
    DualMoePlan out{};
    out.harmonized_prec_flags = prec_flags;
    const uint32_t gp_flags = prec_flags & (FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 | FTQ_EXEC_MODE_MASK);
    out.gp = resolve_moe_grouped_plan(c, tbl, gp_flags, n_tokens, n_pairs);
    if (!tbl_gate) {
        if (!out.gp.grouped) {
            out.harmonized_prec_flags &= ~(uint32_t)(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8);
        } else {
            out.force_tile_m = out.gp.tile_m;
        }
        return out;
    }
    if (!out.gp.grouped) {
        out.harmonized_prec_flags &= ~(uint32_t)(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8);
        return out;
    }
    MoeGroupedPlan gp_g = resolve_moe_grouped_plan(c, tbl_gate, gp_flags, n_tokens, n_pairs);
    if (!gp_g.grouped) {
        out.gp.grouped = false;
        out.harmonized_prec_flags &= ~(uint32_t)(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8);
        return out;
    }
    if (out.gp.use_w8a8 != gp_g.use_w8a8) {
        if ((gp_flags & FTQ_PREC_ALLOW_FP16) != 0u) {
            const uint32_t f16_flags = gp_flags & ~(uint32_t)FTQ_PREC_ALLOW_W8A8;
            out.harmonized_prec_flags &= ~(uint32_t)FTQ_PREC_ALLOW_W8A8;
            out.gp = resolve_moe_grouped_plan(c, tbl, f16_flags, n_tokens, n_pairs);
            gp_g = resolve_moe_grouped_plan(c, tbl_gate, f16_flags, n_tokens, n_pairs);
            if (!out.gp.grouped || !gp_g.grouped || out.gp.use_w8a8 != gp_g.use_w8a8) {
                out.gp.grouped = false;
                out.harmonized_prec_flags &= ~(uint32_t)FTQ_PREC_ALLOW_FP16;
            }
        } else {
            out.gp.grouped = false;
            out.harmonized_prec_flags &= ~(uint32_t)FTQ_PREC_ALLOW_W8A8;
        }
    }
    if (out.gp.grouped && gp_g.grouped && out.gp.use_w8a8 == gp_g.use_w8a8) {
        out.force_tile_m = std::min(out.gp.tile_m, gp_g.tile_m);
    }
    return out;
}

} // namespace ftq_metal_bridge
