// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Internal declarations shared by the Metal backend translation units (mirrors src/cuda/ftq_cuda_internal.cuh):
//   ftq_metal_shaders_core.mm / ftq_metal_shaders_gemm.mm  embedded MSL sources
//   ftq_metal_context.mm    context / library / pipeline setup, scratch pool, dense tensors, shared helpers, bridge
//   ftq_metal_gemm.mm       dense GEMV / GEMM entry points and the GEMV benchmark
//   ftq_metal_decode.mm     decode, i8 dequant and FWHT entry points
//   ftq_metal_moe_table.mm  MoE tables and uniform-rate MoE pipelines
//   ftq_metal_moe_gemm.mm   MoE GEMM (decode GEMV, grouped prefill) entry point
//   ftq_metal_epilogue.mm   fused epilogue entry points (uses only the ftq_metal_bridge views below)
// Everything after the includes and the Objective-C scratch batch class is hidden from libftq_metal's exports.
#ifndef FTQ_METAL_INTERNAL_HPP
#define FTQ_METAL_INTERNAL_HPP

#if !__has_feature(objc_arc)
#error "src/metal must be compiled with -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "ftq/ftq_metal.h"
#include "../internal/ftq_backend_vtable.h"
#include "ftq_internal.hpp"
#include "ftq_metal_pt_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

// Scratch buffers checked out against one command buffer and released by its completion handler.
@interface FTQCmdScratchBatch : NSObject {
@public
    std::vector<id<MTLBuffer>> bufs;
    // One-based position in bufs, valid only until completion.
    size_t serial_split_slot;
}
@end

#define FTQ_METAL_HIDDEN __attribute__((visibility("hidden")))
#define FTQ_METAL_BRIDGE_API FTQ_METAL_HIDDEN

#pragma GCC visibility push(hidden)

namespace ftq_metal_internal {

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;

inline bool metal_use_fp4_tensor() {
    const char *v = std::getenv("FTQ_METAL_FP4_TENSOR");
    return v && v[0] != '\0' && v[0] != '0';
}

inline int8_t metal_env_e2m1_clut_override() {
    if (const char *v = std::getenv("FTQ_METAL_E2M1_CLUT")) {
        if (v[0] != '\0') return (v[0] != '0') ? 1 : 0;
    }
    return -1;
}

inline bool metal_use_e2m1_clut_for_fb(uint32_t fb, int8_t override_mode = -1) {
    if (override_mode >= 0) return override_mode != 0;
    return fb == 0u;
}

inline uint64_t metal_hash_bytes_fnv1a(const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0u; i < len; ++i) {
        h ^= uint64_t(p[i]);
        h *= 0x100000001b3ull;
    }
    return h;
}

// Mirrors TileRowRate in MSL. Offsets are in 32-bit words, including for variable-rate tile rows.
struct TileRowRate {
    uint64_t word_offset;
    float fine_delta;
    uint16_t nc, fine_bits;
};
static_assert(sizeof(TileRowRate) == 16);

struct RowTileCfg {
    uint32_t rows;
    uint32_t cols;
    uint32_t pc;
    uint32_t nc;
    uint32_t fb;
    uint32_t tile_bytes;
    float    fine_delta;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t rot_in;
    uint32_t dst_stride_elems;
    uint32_t n_rows_gather;
};
static_assert(sizeof(RowTileCfg) == 48u);

struct Row128LinearCfg {
    uint32_t rows;
    uint32_t tiles;
    uint32_t tile_u16;
    float    fine_delta;
    uint64_t ld_x; /* in float pairs */
    uint64_t ld_y; /* in floats */
};
static_assert(sizeof(Row128LinearCfg) == 32u);
constexpr uint32_t kRow128RowsPerGroup = 128u; /* 8 simdgroups x kRow128RowsPerSg rows */

struct alignas(16) I8RowParam {
    float dst_scale;
    float rscale;
    float inv;
    uint32_t is_grid; /* 0 = normal, 1 = grid (1/64), 2 = tiny-normal boost (0x1p64f) */
};
static_assert(sizeof(I8RowParam) == 16);

struct MetalMoeSlot {
    uint64_t payload_off_words;
    uint64_t scales_off_elems;
    uint64_t row_rates_off_elems;
    uint64_t lut_off_elems;
    uint64_t lut_half2_off_elems;
    uint64_t lut_i8_off_elems;
    uint64_t signs_in_off_bytes;
    uint64_t signs_out_off_bytes;
    uint32_t pr;
    uint32_t pc;
    uint32_t flags;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint16_t nc;
    uint16_t fine_bits;
    uint8_t  is_var;
    uint8_t  valid;
    uint16_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(MetalMoeSlot) == 96);

/* Dedicated 80-byte pass-through MoE slot descriptor (mirrored in kShaderCommon & ftq_metal_epilogue.mm). */
struct MetalMoePtSlot {
    uint64_t payload_off_bytes;             // offset  0
    uint64_t scales_off_bytes;              // offset  8
    uint64_t sidecar_off_bytes;             // offset 16
    uint64_t sidecar_row_scales_off_elems;  // offset 24
    float    global_scale;                  // offset 32
    uint32_t rows;                          // offset 36
    uint32_t cols;                          // offset 40
    uint32_t scale_rows;                    // offset 44
    uint32_t scale_cols;                    // offset 48
    uint32_t pt_kind;                       // offset 52
    uint32_t scale_kind;                    // offset 56
    uint32_t block_rows;                    // offset 60
    uint32_t block_cols;                    // offset 64
    uint32_t valid;                         // offset 68
    uint32_t w8a8_eligible;                 // offset 72
    uint32_t pad0;                          // offset 76 -> sizeof == 80, alignof == 8
};
static_assert(sizeof(MetalMoePtSlot) == 80, "MetalMoePtSlot size must be 80 bytes");
static_assert(alignof(MetalMoePtSlot) == 8, "MetalMoePtSlot align must be 8 bytes");
static_assert(offsetof(MetalMoePtSlot, payload_off_bytes) == 0);
static_assert(offsetof(MetalMoePtSlot, scales_off_bytes) == 8);
static_assert(offsetof(MetalMoePtSlot, sidecar_off_bytes) == 16);
static_assert(offsetof(MetalMoePtSlot, sidecar_row_scales_off_elems) == 24);
static_assert(offsetof(MetalMoePtSlot, global_scale) == 32);
static_assert(offsetof(MetalMoePtSlot, valid) == 68);
static_assert(offsetof(MetalMoePtSlot, w8a8_eligible) == 72);
static_assert(offsetof(MetalMoePtSlot, pad0) == 76);

struct PtDenseCfg {
    uint32_t rows;
    uint32_t cols;
    uint32_t pad_k;
    uint32_t batch;
    uint32_t pt_kind;
    uint32_t scale_kind;
    uint32_t eff_br;
    uint32_t eff_bc;
    uint32_t scale_rows;
    uint32_t scale_cols;
    float    global_scale;
    uint32_t aux; /* dst_stride_elems or n_rows_gather or steps_per_flush */
};
static_assert(sizeof(PtDenseCfg) == 48u);

struct PtMeta {
    bool     is_pt = false;
    uint8_t  pt_kind = 0u;
    uint8_t  scale_kind = 0u;
    uint16_t block_rows = 0u;
    uint16_t block_cols = 0u;
    uint32_t eff_br = 0u;
    uint32_t eff_bc = 0u;
    uint32_t scale_rows = 0u;
    uint32_t scale_cols = 0u;
    float    global_scale = 0.0f;
    bool     pt_fp16_safe = false;
    mutable std::atomic<int8_t> pt_decode_i8_safe_state{-1}; /* -1 = lazy scan needed, 0 = false, 1 = true */
    bool     pt_exact_i8 = false;
    bool     pt_approx_w8a8 = false;
    size_t   scales_offset_bytes = 0u;
    size_t   scales_bytes = 0u;
    Buffer   raw_scales = nil;
    Buffer   pt_sidecar_codes = nil;
    Buffer   pt_sidecar_row_scales = nil;
};

struct MetalMoeTile {
    uint32_t slot;
    uint32_t pos_start;
    uint32_t m_len;
    uint32_t pad;
};
static_assert(sizeof(MetalMoeTile) == 16);

struct MetalMoeArgs {
    uint32_t n_pairs;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_slots;
    uint32_t n_logical_experts;
    uint32_t valid_rows;
    uint32_t valid_cols;
    uint32_t flags;
    uint64_t ids_slot_s;
    uint64_t ids_tok_s;
    uint64_t x_slot_s;
    uint64_t x_tok_s;
    uint64_t y_slot_s;
    uint64_t y_tok_s;
    uint32_t x_is_rot_buf;
    uint32_t y_is_rot_buf;
    uint32_t pc_max;
    uint32_t pr_max;
    uint32_t max_m_tiles;
    uint32_t tile_m;
};
static_assert(sizeof(MetalMoeArgs) == 104);

/* Embedded MSL sources (ftq_metal_shaders_core.mm / ftq_metal_shaders_gemm.mm). */
extern const char kShaderCommon[];    /* prelude prepended to every library */
extern const char kShaderCore[];      /* dense GEMV, decode, i8 dequant, FWHT (first half of the main library) */
extern const char kShaderGemmMoe[];   /* dense GEMM + MoE kernels (second half, continues kShaderCore) */
extern const char kShaderTensor[];    /* Metal 4 matmul2d dense + MoE grouped kernels */
extern const char kShaderTensorFp4[]; /* Metal 4.1 native metal_fp4_e2m1_format matmul2d kernels */

enum I8GridMode : uint8_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible = 1u,
    i8_grid_mixed = 2u,
};

struct ScratchPool {
    std::mutex mu;
    id<MTLDevice> device = nil;
    std::vector<Buffer> free_bufs;
    size_t cached_bytes = 0;
    static constexpr size_t kMaxCachedBytes = 512ull << 20;

    Buffer acquire(size_t bytes) {
        if (!bytes || !device || bytes > device.maxBufferLength) return nil;
        {
            std::lock_guard<std::mutex> g(mu);
            size_t best_idx = free_bufs.size();
            size_t best_len = SIZE_MAX;
            for (size_t i = 0; i < free_bufs.size(); ++i) {
                size_t len = free_bufs[i].length;
                if (len >= bytes && len <= bytes * 2 && len < best_len) {
                    best_len = len;
                    best_idx = i;
                }
            }
            if (best_idx < free_bufs.size()) {
                Buffer buf = free_bufs[best_idx];
                free_bufs.erase(free_bufs.begin() + ptrdiff_t(best_idx));
                cached_bytes -= best_len;
                return buf;
            }
        }
        return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    }

    void recycle(Buffer buf) {
        if (!buf) return;
        size_t len = buf.length;
        if (len > kMaxCachedBytes) return;
        std::lock_guard<std::mutex> g(mu);
        while (!free_bufs.empty() && cached_bytes + len > kMaxCachedBytes) {
            cached_bytes -= free_bufs.front().length;
            free_bufs.erase(free_bufs.begin());
        }
        free_bufs.push_back(buf);
        cached_bytes += len;
    }

    void recycleBatch(FTQCmdScratchBatch *batch) {
        if (!batch) return;
        std::vector<Buffer> local;
        {
            std::lock_guard<std::mutex> g(mu);
            local.swap(batch->bufs);
            batch->serial_split_slot = 0;
        }
        if (local.empty()) return;
        std::lock_guard<std::mutex> g(mu);
        for (const Buffer &buf : local) {
            if (!buf) continue;
            size_t len = buf.length;
            if (len > kMaxCachedBytes) continue;
            while (!free_bufs.empty() && cached_bytes + len > kMaxCachedBytes) {
                cached_bytes -= free_bufs.front().length;
                free_bufs.erase(free_bufs.begin());
            }
            free_bufs.push_back(buf);
            cached_bytes += len;
        }
    }
};

static constexpr uint32_t kMaxMetalW8A8K = 133120u; /* floor(INT32_MAX / (127 * 127)) */

struct I8RowParamsCache {
    std::atomic<bool> ready{false};
    std::mutex mu;
    bool inflight = false;
    Buffer buf;
};

} // namespace ftq_metal_internal

/* Opaque public handles (declared in ftq/ftq_metal.h). */
struct ftq_metal_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> librarySafe, libraryFast, libraryTensor, libraryTensorFp4;
    id archiveSafe, archiveFast, archiveTensor, archiveTensorFp4;
    bool hasTensor, hasFp4Tensor, isApple10;
    uint32_t gpuCores;
    NSString *name;
    ftq_metal_internal::Pipeline fwht, fwht16, fwhtColsF32, fwhtColsFromTToF16, f16ToF32Pad, f16ToF32PadFwht, fwht128F32ToF16,
                                 f32Pad, f32PadFwht, fwht128F32Crop, f32StridedPadFwhtBatch, f32StridedPadFwhtScaleF16Batch,
                                 f32StridedPadFwhtScaleI8Batch, f32StridedPadScaleI8Batch,
                                 fwht128BatchF32CropStrided, fwht128SplitK, f32Copy2d,
                                 moeFwhtPrePairsF32, moeFwhtPreUniqueF32, moeGemmF32Pairs, moeFwhtPostPairsF32,
                                 moeZeroU32, moeHistPairs, moeScanEmitTiles, moeScatterPairs,
                                 moePrepSortedF16, moePrepSortedI8, moePrepSortedI8Norot,
                                 moeZeroMissingF32, moeGroupedF16Mma, moeGroupedF16Tensor, moeGroupedW8A8Tensor,
                                 moeFwhtPostSortedF32,
                                 f32StridedPadScaleF16Batch, moePrepSortedF16Norot, moeGemmF32PairsNorot, moeRouteMapTiles,
                                 decodeRow128F32, decodeRow128F16, getRowsRow128F32, getRowsTile16F32,
                                 ptDecodeF32, ptDecodeF16, ptDecodeI8, ptGetRowsF32,
                                 f16Copy1d, f32CopyMoeX,
                                 ptGemvF32, ptGemvF16Io, ptGemmF32Batched,
                                 ptGemmF16TensorK32, ptGemmF16TensorFp8F1, ptGemmF16TensorFp8F4,
                                 ptGemmF16TensorMxfp4F1, ptGemmF16TensorNvfp4K16,
                                 ptGemmW8A8Mxfp4Tensor, ptGemmW8A8Nvfp4Tensor,
                                 ptMoeRouteMapTiles, ptMoeHistPairs, ptMoeScatterPairs, ptMoeZeroMissingF32,
                                 ptMoePrepSortedF16, ptMoePrepSortedI8,
                                 ptMoeGemvF32, ptMoeWeightedReduceF32,
                                 ptMoeGroupedF16TensorK32, ptMoeGroupedF16TensorNvfp4K16,
                                 ptMoeGroupedW8A8Mxfp4Tensor, ptMoeGroupedW8A8Nvfp4Tensor
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                                 , checkI8ActualOverflow
#endif
                                 ;
    NSMutableDictionary<NSNumber *, NSArray *> *cache;
    NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *rotGemvCache;
    NSMutableDictionary<NSNumber *, NSArray *> *moeCache;
    struct BuiltinLutBufEntry {
        uint8_t kind = 0u;
        uint16_t lut_id = 0u;
        uint16_t lut_ver = 0u;
        uint32_t entries = 0u;
        uint64_t lut_hash = 0ull;
        ftq_metal_internal::Buffer lut32 = nil;
        ftq_metal_internal::Buffer lutHalf2 = nil;
        ftq_metal_internal::Buffer lutE2M1 = nil;
        ftq_metal_internal::Buffer lutI8 = nil;
    };
    std::vector<BuiltinLutBufEntry> builtin_luts;
    std::mutex lock;
    std::once_flag ptOnce;
    std::shared_ptr<ftq_metal_internal::ScratchPool> scratch_pool;
    mutable std::atomic<const void *> epilogue_fast_ptr{nullptr};
    mutable id epilogue_state_owner;
};

struct ftq_metal_tensor {
    const ftq_metal_ctx *owner;
    ftq_format fmt;
    uint32_t pr, pc;
    bool is_row_tile;
    uint16_t row_tile_nc, row_tile_fb;
    uint32_t row_tile_bytes;
    float row_tile_delta;
    ftq_metal_internal::Pipeline gemm_row128[4] = {nil, nil, nil, nil}; /* batch 1, 2, 4, 8 */
    size_t packed_payload_bytes;
    size_t payload_offset_bytes, inSignsOffset, outSignsOffset;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow;
    bool has_actual_i8_overflow;
    bool fp16_mma_safe;
    bool w8a8_eligible;
    bool is_e2m1;
    bool bind_e2m1;
    bool bind_e2m1_gemm;
    uint32_t rot_tile_rows = 1;
    uint32_t rot_threads = 0;
    uint32_t rot_swiglu_groups[2] = {};
    ftq_metal_internal::Pipeline rot_swiglu[2] = {nil, nil};
    bool use_fp4_tensor;
    int8_t e2m1_clut_override;
    uint64_t lut_hash;
    ftq_metal_internal::Buffer payload, tile_row_rates, tile_row_i8_grid_eligible, scales, lut32, lutHalf2, lutE2M1, lutI8,
                               inSigns, outSigns;
    uint32_t lutEntries;
    ftq_metal_internal::Pipeline gemv_f16_fast, gemv_f32_opt[3], gemv_f32_opt_rot_in, gemv_f32_precise,
                                 gemv_f32_precise_f32_to_f16, gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                                 gemm_f32_batch8, gemm_f16_mma, gemm_f16_tensor, gemm_fp4_tensor, gemm_f16_split_k[4], gemm_w8a8_tensor,
                                 decode_f32_stored, decode_f32_rot_in, decode_f32_stored_T, decode_f32_rot_in_T,
                                 decode_f16_stored, decode_f16_rot_in,
                                 precompute_i8_row_params, decode_i8_with_params;
    mutable std::shared_ptr<ftq_metal_internal::I8RowParamsCache> i8_params[2]; /* 0: DEFAULT (fmt.rows x fmt.cols), 1: PADDED (pr x pc) */
    ftq_metal_internal::PtMeta pt;
};

struct ftq_metal_moe_part {
    const ftq_metal_ctx *owner;
    uint32_t max_slots, rows, cols, pr_max, pc_max;
    bool has_rot_in, has_rot_out, shared_rot_in, shared_rot_out, uniform_rate, all_w8a8_eligible;
    std::atomic<bool> all_fp16_mma_safe{false};
    bool single_builtin_lut;
    bool single_unique_lut;
    bool all_e2m1;
    bool bind_e2m1_gemv;
    bool bind_e2m1_grouped;
    bool use_fp4_tensor;
    int8_t e2m1_clut_override;
    uint32_t n_unique_luts;
    uint64_t lut_hash;
    bool is_dynamic;
    bool is_pt;
    bool opt_pt_w8a8;
    bool pt_all_exact_i8;
    bool pt_all_approx_w8a8;
    uint8_t pt_kind;
    uint8_t pt_scale_kind;
    uint16_t pt_block_rows;
    uint16_t pt_block_cols;
    uint32_t pt_sidecar_bytes_per_slot;
    uint8_t builtin_lut_kind;
    uint16_t builtin_lut_id, builtin_lut_version;
    uint16_t u_nc, u_fb;
    uint32_t u_lut_entries;
    uint32_t n_row_rates_per_slot;
    ftq_moe_class_desc weight_class;
    size_t shared_signs_in_off, shared_signs_out_off;
    ftq_metal_internal::Buffer blob_buf, slots_buf, slot_valid_buf, row_rates_pool, scales_pool, lut_pool, lut_half2_pool, lut_e2m1_pool, lut_i8_pool;
    ftq_metal_internal::Buffer pt_sidecar_pool, pt_sidecar_row_scales_pool;
    mutable std::mutex pt_fp16_mu;
    std::vector<uint8_t> pt_slot_fp16_safe;  /* per-slot fp16_safe for dynamic PT parts (guarded by pt_fp16_mu) */
    std::vector<uint8_t> pt_slot_valid_host; /* per-slot valid mirror for dynamic PT parts (guarded by pt_fp16_mu) */
    ftq_metal_internal::Pipeline moe_gemv_uniform, moe_gemv_uniform_norot,
                                 moe_gemv_uniform_norot_r4_s4, moe_gemv_uniform_norot_r4_s8, moe_grouped_mma_uniform,
                                 moe_grouped_tensor_uniform, moe_grouped_fp4_tensor_uniform, moe_grouped_w8a8_tensor_uniform;
};

struct ftq_metal_moe_table {
    const ftq_metal_ctx *owner = nullptr;
    uint32_t max_slots = 0u;
    uint32_t n_parts = 0u;
    bool is_dynamic = false;
    std::atomic<uint64_t> generation{0ull};
    std::vector<std::unique_ptr<ftq_metal_moe_part>> parts;
    std::vector<ftq_buf> dyn_chunks;
    std::unique_ptr<std::atomic<uint8_t>[]> slot_quarantined;
};

namespace ftq_metal_internal {

inline uint32_t metal_target_gemv_sgs(const ftq_metal_ctx *c) {
    if (!c || c->isApple10) return 2048u;
    const uint32_t cores = c->gpuCores ? c->gpuCores : 10u;
    return std::clamp(32u * cores, 256u, 1024u);
}

inline bool metal_moe_auto_grouped_batch(const ftq_metal_ctx *c, uint32_t max_slots,
                                         uint32_t n_tokens, uint32_t n_pairs) {
    if (!c || c->isApple10) return (n_pairs > max_slots || n_tokens >= 16u);
    return (uint64_t(n_pairs) >= 4ull * uint64_t(max_slots));
}

struct BorrowedEncoderState {
    Command cmd = nil;
    Encoder enc = nil;
    bool concurrent = false;
};

struct ScopedMetalCmdEncoder {
    BorrowedEncoderState prev{};
    ScopedMetalCmdEncoder(Command cmd, Encoder enc, bool concurrent);
    ~ScopedMetalCmdEncoder();
    ScopedMetalCmdEncoder(const ScopedMetalCmdEncoder &) = delete;
    ScopedMetalCmdEncoder &operator=(const ScopedMetalCmdEncoder &) = delete;
};

struct MetalMoeDesc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t prec_flags;
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_logical_experts;
    uint64_t ids_slot_stride_bytes;
    uint64_t ids_token_stride_bytes;
    uint64_t x_slot_stride_bytes;
    uint64_t x_token_stride_bytes;
    uint64_t y_slot_stride_bytes;
    uint64_t y_token_stride_bytes;
};

/* ---------- Internal compute entry points wired through g_metal_vtable ---------- */
FTQ_METAL_HIDDEN ftq_status metal_encode_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                                  Buffer bx, size_t off_x, Buffer by, size_t off_y,
                                                  uint32_t prec_flags);
FTQ_METAL_HIDDEN ftq_status metal_encode_gemm_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                                  uint32_t batch, Buffer bx, size_t off_x,
                                                  ptrdiff_t x_row_stride_bytes, Buffer by, size_t off_y,
                                                  ptrdiff_t y_row_stride_bytes, uint32_t prec_flags);

FTQ_METAL_HIDDEN ftq_status metal_get_rows_exec(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                                const ftq_get_rows_op *op);
FTQ_METAL_HIDDEN ftq_status metal_decode_exec(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                              const ftq_decode_op *op);
FTQ_METAL_HIDDEN ftq_status metal_fwht128_exec(ftq_metal_ctx *c, Command cmd, const ftq_fwht128_op *op);

FTQ_METAL_HIDDEN ftq_status metal_moe_table_create_impl(void *ctx_impl, const ftq_moe_table_desc *desc,
                                                        void **out_tbl_impl, ftq_moe_table_info *out_info);
FTQ_METAL_HIDDEN ftq_status metal_moe_table_update_slot_impl(void *ctx_impl, void *tbl_impl, uint32_t slot,
                                                             uint64_t generation, const ftq_slot_part_span *parts,
                                                             uint32_t n_parts, ftq_slot_update_report *out_report,
                                                             ftq_moe_table_info *inout_info);
FTQ_METAL_HIDDEN ftq_status metal_moe_table_evict_slot_impl(void *ctx_impl, void *tbl_impl, uint32_t slot,
                                                            uint64_t generation, ftq_slot_update_report *out_report,
                                                            ftq_moe_table_info *inout_info);
FTQ_METAL_HIDDEN ftq_status metal_moe_table_get_info_impl(const void *ctx_impl, const void *tbl_impl,
                                                          uint32_t part, ftq_moe_table_info *out_info);
FTQ_METAL_HIDDEN void       metal_moe_table_destroy_impl(void *ctx_impl, void *tbl_impl);

FTQ_METAL_HIDDEN ftq_status metal_encode_moe_gemm_f32(ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, Command cmd,
                                                      const MetalMoeDesc *desc, Buffer bids, size_t off_ids,
                                                      Buffer be2s, size_t off_e2s, Buffer bx, size_t off_x,
                                                      Buffer by, size_t off_y);
FTQ_METAL_HIDDEN ftq_status metal_validate_epilogue_header(const ftq_epilogue *ep, bool is_moe);
FTQ_METAL_HIDDEN ftq_status metal_encode_gemm_f32_with_epilogue(
    ftq_metal_ctx *c, const ftq_metal_tensor *w, const ftq_metal_tensor *w_gate, Command cmd, uint32_t batch,
    Buffer bx, size_t off_x, ptrdiff_t x_row_stride_bytes, Buffer by, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t prec_flags, const ftq_epilogue *epilogue);
FTQ_METAL_HIDDEN ftq_status metal_encode_moe_gemm_f32_with_epilogue(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, const ftq_metal_moe_part *tbl_gate, Command cmd,
    const MetalMoeDesc *desc, Buffer bids, size_t off_ids, Buffer be2s, size_t off_e2s, Buffer bx, size_t off_x,
    Buffer by, size_t off_y, const ftq_epilogue *epilogue);
FTQ_METAL_HIDDEN ftq_status metal_encode_moe_gemm_f32_weighted_reduce(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, Command cmd, const MetalMoeDesc *desc, Buffer bids,
    size_t off_ids, Buffer be2s, size_t off_e2s, Buffer bx, size_t off_x, Buffer bprobs, size_t off_probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes, Buffer bres, size_t off_res,
    uint64_t residual_row_stride_bytes, Buffer by, size_t off_y, uint64_t y_row_stride_bytes);

FTQ_METAL_HIDDEN ftq_status metal_resolve_linear_check(const ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                                       const ftq_linear_op *op, uint32_t is_concurrent,
                                                       ftq_op_requirements *out_req);
FTQ_METAL_HIDDEN ftq_status metal_resolve_moe_check(const ftq_metal_ctx *c, const ftq_metal_moe_part *tbl,
                                                    const ftq_moe_routed_op *op, uint32_t is_concurrent,
                                                    ftq_op_requirements *out_req);

/* ---------- Shared helpers (defined in ftq_metal_context.mm) ---------- */
FTQ_METAL_HIDDEN ftq_status ensure_pt_pipelines(ftq_metal_ctx *c);
FTQ_METAL_HIDDEN Pipeline pipeline(ftq_metal_ctx *c, id<MTLLibrary> library, NSString *name,
                                   MTLFunctionConstantValues *constants = nil);

static inline ftq_status check_mtl_ftq_buf(const ftq_buf &b, id<MTLDevice> dev,
                                           size_t need_bytes, size_t align,
                                           bool optional = false) {
    if (b.handle == 0u) {
        if (b.offset != 0u || b.size != 0u) return FTQ_ERROR_INVALID_ARG;
        return optional ? FTQ_OK : FTQ_ERROR_INVALID_ARG;
    }
    if (b.size == 0u) return FTQ_ERROR_INVALID_ARG;
    if (b.size != FTQ_BUF_UNSIZED && b.size < need_bytes) return FTQ_ERROR_BUFFER_TOO_SMALL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)(void *)(uintptr_t)b.handle;
    if (!mb || mb.device != dev) return FTQ_ERROR_INVALID_ARG;
    if (align > 1u && (size_t(b.offset) % align) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (need_bytes > mb.length || b.offset > mb.length - need_bytes) return FTQ_ERROR_BUFFER_TOO_SMALL;
    return FTQ_OK;
}
FTQ_METAL_HIDDEN Buffer allocate(ftq_metal_ctx *c, size_t bytes, const void *source = nullptr);
FTQ_METAL_HIDDEN Buffer checkout_scratch(const ftq_metal_ctx *c, Command cmd, size_t bytes);
FTQ_METAL_HIDDEN Buffer checkout_split_planes(const ftq_metal_ctx *c, Command cmd, size_t bytes);
FTQ_METAL_HIDDEN Encoder acquire_encoder(const ftq_metal_ctx *c, Command cmd, bool *out_owned, bool *out_concurrent);
FTQ_METAL_HIDDEN unsigned split_k_threads(Pipeline p, uint32_t k_tiles, uint32_t groups, uint32_t target_sgs,
                                          uint32_t min_tiles_per_sg);
FTQ_METAL_HIDDEN bool check_mtl_span(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off, size_t len, size_t align);
FTQ_METAL_HIDDEN bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes, ptrdiff_t stride_bytes,
                                      size_t *out_span);
FTQ_METAL_HIDDEN bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &lut, const TileRowRate *rates, uint32_t nr);
FTQ_METAL_HIDDEN bool metal_pt_is_decode_i8_safe(const ftq_metal_tensor *w);
FTQ_METAL_HIDDEN ftq_status metal_pt_validate_decode_desc(const ftq_metal_tensor *w, const ftq_decode_op *op,
                                                          ptrdiff_t *out_eff_stride = nullptr,
                                                          uint32_t *out_stride_elems = nullptr,
                                                          size_t *out_dst_span = nullptr,
                                                          size_t *out_sc_span = nullptr);
FTQ_METAL_HIDDEN bool resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                                         const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                                         uint32_t *out_entries);

inline void stage_barrier(Encoder e, bool concurrent, id<MTLResource> r0, id<MTLResource> r1 = nil,
                          id<MTLResource> r2 = nil) {
    if (!concurrent) return;
    id<MTLResource> res[3];
    NSUInteger n = 0;
    if (r0) res[n++] = r0;
    if (r1) res[n++] = r1;
    if (r2) res[n++] = r2;
    if (n) [e memoryBarrierWithResources:res count:n];
}

inline ftq_status finish(Command cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline void dispatch_end(Encoder e, bool owned, size_t x, size_t y, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    if (owned) [e endEncoding];
}

inline void dispatch(Encoder e, size_t x, size_t y, unsigned threads) {
    dispatch_end(e, true, x, y, threads);
}

} // namespace ftq_metal_internal

/* ---------- Bridge for the fused epilogue TU (ftq_metal_epilogue.mm): read-only POD views + helper entry points.
 * The epilogue does not use ftq_metal_internal directly; it only reaches the core backend through these. ---------- */
namespace ftq_metal_bridge {

id<MTLLibrary> load_library(id<MTLDevice> dev, const char *key, NSString *source,
                            MTLCompileOptions *options, NSError **error);

// Both variants are required before publishing the context. Compile independently
// and join here, without changing the math options or sharing an error slot.
inline bool compile_pair(id<MTLDevice> dev, NSString *source, MTLCompileOptions *safe_options,
                         id<MTLLibrary> __strong &safe, id<MTLLibrary> __strong &fast, const char *label) {
    struct Result { id<MTLLibrary> library; NSError *error; };
    Result results[2]{};
    Result *slots = results;
    dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t i) {
        @autoreleasepool {
            NSError *error = nil;
            MTLCompileOptions *opts = i == 0 ? safe_options : [MTLCompileOptions new];
            const bool core = !strcmp(label, "core");
            const char *key = core ? (i ? "core_fast" : "core_safe") : (i ? "ep_fast" : "ep_safe");
            slots[i].library = load_library(dev, key, source, opts, &error);
            slots[i].error = error;
        }
    });
    for (size_t i = 0; i < 2; ++i) {
        if (!results[i].library) {
            NSLog(@"FTQ Metal %s %s compilation: %@", label, i == 0 ? "safe" : "fast", results[i].error);
            return false;
        }
    }
    safe = results[0].library;
    fast = results[1].library;
    return true;
}


static constexpr uint32_t kMaxW8A8K = ftq_metal_internal::kMaxMetalW8A8K;

/* Read-only view of a dense ftq_metal_tensor. */
struct TensorView {
    id<MTLBuffer> payload, tile_row_rates, scales, lut_half2, lut_e2m1, lut_i8, in_signs, out_signs;
    size_t payload_offset_bytes, in_signs_offset, out_signs_offset;
    ftq_format fmt;
    uint32_t pr, pc, lut_entries;
    uint64_t lut_hash;
    int8_t e2m1_clut_override;
    bool use_fp4_tensor;
    bool fp16_mma_safe;
    bool w8a8_eligible;
    bool is_pt;
    bool is_e2m1;
};

/* Read-only view of an ftq_metal_moe_table. */
struct MoeTableView {
    id<MTLBuffer> blob, slots, slot_valid, row_rates_pool, scales_pool, lut_half2_pool, lut_e2m1_pool, lut_i8_pool;
    uint32_t max_slots, rows, cols, pr_max, pc_max;
    uint32_t n_unique_luts;
    uint64_t lut_hash;
    int8_t e2m1_clut_override;
    bool use_fp4_tensor;
    bool has_rot_in, has_rot_out, shared_rot_in, shared_rot_out;
    size_t shared_signs_in_off, shared_signs_out_off;
    bool all_fp16_mma_safe, all_w8a8_eligible;
    bool is_pt;
    bool single_builtin_lut, single_unique_lut, all_e2m1;
    uint8_t builtin_lut_kind;
    uint16_t builtin_lut_id, builtin_lut_version;
    bool uniform_rate;          /* all slots share (nc, fine_bits, LUT entries) and none is variable-rate */
    uint16_t u_nc, u_fine_bits; /* valid iff uniform_rate */
    uint32_t u_lut_entries;     /* valid iff uniform_rate */
};

/* Shared context pipelines reused by the fused epilogue paths. */
enum class CtxPipe : uint32_t {
    f32_strided_pad_fwht_batch = 0,
    f32_strided_pad_fwht_scale_f16_batch,
    f32_strided_pad_scale_f16_batch,
    f32_strided_pad_fwht_scale_i8_batch,
    f32_strided_pad_scale_i8_batch,
    moe_zero_u32,
    moe_hist_pairs,
    moe_scan_emit_tiles,
    moe_scatter_pairs,
    moe_prep_sorted_f16,
    moe_prep_sorted_f16_norot,
    moe_prep_sorted_i8,
    moe_prep_sorted_i8_norot,
    moe_zero_missing_f32,
    /* Single-TG fused zero + hist + scan_emit + scatter (same buffers/totals as the 4-kernel path). Valid when
     * n_slots <= 256; dispatch 1 TG of 256..1024 threads (multiple of 32, 1024 measured best). */
    moe_route_map_tiles,
    moe_fwht_pre_unique_f32,
};

/* kShaderCore + kShaderGemmMoe form the main library source (contiguous, no separator). */
enum class ShaderPart : uint32_t { common = 0, core, gemm_moe, tensor, tensor_fp4 };

FTQ_METAL_BRIDGE_API id<MTLDevice> ctx_device(const ftq_metal_ctx *c);
/* Persistent MTLBinaryArchive helpers (hidden internal, NULL-safe). */
FTQ_METAL_BRIDGE_API id archive_open(id<MTLDevice> dev, const char *tag, NSString *source, const char *opts_tag);
FTQ_METAL_BRIDGE_API void archive_flush(id archive);
FTQ_METAL_BRIDGE_API id<MTLComputePipelineState> archive_pipeline(id archive, id<MTLDevice> dev, id<MTLLibrary> lib,
                                                                  NSString *name, MTLFunctionConstantValues *constants,
                                                                  NSUInteger min_threads);
FTQ_METAL_BRIDGE_API void ctx_flush_archives(const ftq_metal_ctx *c);
/* Ctx-owned object whose lifetime matches the context (anchor for lazily attached state). */
FTQ_METAL_BRIDGE_API id ctx_lifetime_anchor(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API id ctx_get_epilogue_state(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API void ctx_set_epilogue_state(const ftq_metal_ctx *c, id state);
FTQ_METAL_BRIDGE_API bool ctx_has_tensor_ops(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API bool ctx_has_fp4_tensor_ops(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API bool ctx_is_apple10(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API bool moe_auto_grouped_batch(const ftq_metal_ctx *c, uint32_t max_slots,
                                                 uint32_t n_tokens, uint32_t n_pairs);
FTQ_METAL_BRIDGE_API id<MTLComputePipelineState> ctx_pipeline(const ftq_metal_ctx *c, CtxPipe which);
/* Returns false when w is NULL or not owned by c. */
FTQ_METAL_BRIDGE_API bool tensor_view(const ftq_metal_ctx *c, const ftq_metal_tensor *w, TensorView *out);
/* Returns false when tbl is NULL or not owned by c. */
FTQ_METAL_BRIDGE_API bool moe_table_view(const ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, MoeTableView *out);
FTQ_METAL_BRIDGE_API id<MTLBuffer> checkout_scratch(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd, size_t bytes);
FTQ_METAL_BRIDGE_API id<MTLComputeCommandEncoder> acquire_encoder(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd,
                                                                 bool *out_owned, bool *out_concurrent);
FTQ_METAL_BRIDGE_API const char *shader_source(ShaderPart part);

struct DenseRawPrep {
    id<MTLBuffer> x_f16 = nil;
    id<MTLBuffer> x_i8 = nil;
    id<MTLBuffer> x_scales = nil;
};

struct MoeGroupedPlan {
    bool grouped = false;
    bool use_w8a8 = false;
    bool use_tensor_grouped = false;
    uint32_t tile_m = 0u;
    id<MTLComputePipelineState> grouped_pipe = nil;
};

struct DualMoePlan {
    uint32_t harmonized_prec_flags = 0u;
    MoeGroupedPlan gp{};
    uint32_t force_tile_m = 0u;
};

struct MoeRawPrep {
    id<MTLBuffer> work = nil;
    id<MTLBuffer> x_sorted_f16 = nil;
    id<MTLBuffer> x_sorted_i8 = nil;
    size_t off_totals = 0u, off_sorted = 0u, off_mtiles = 0u, off_xscales = 0u;
    uint32_t max_m_tiles = 0u;
    uint32_t tile_m = 0u;
    uint32_t force_tile_m = 0u;
    bool grouped = false;
    bool allow_x_reuse = true;
};

FTQ_METAL_BRIDGE_API MoeGroupedPlan resolve_moe_grouped_plan(const ftq_metal_ctx *c,
                                                             const ftq_metal_moe_part *tbl,
                                                             uint32_t flags,
                                                             uint32_t n_tokens,
                                                             uint32_t n_pairs);

FTQ_METAL_BRIDGE_API DualMoePlan harmonize_dual_moe_prec(const ftq_metal_ctx *c,
                                                         const ftq_metal_moe_part *tbl,
                                                         const ftq_metal_moe_part *tbl_gate,
                                                         uint32_t prec_flags,
                                                         uint32_t n_tokens,
                                                         uint32_t n_pairs);

FTQ_METAL_BRIDGE_API ftq_status prepare_dense_mma_input(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                                        id<MTLCommandBuffer> cmd, uint32_t batch, id<MTLBuffer> bx,
                                                        size_t off_x, ptrdiff_t x_row_stride_bytes,
                                                        bool w8a8, DenseRawPrep *out_prep);
FTQ_METAL_BRIDGE_API ftq_status encode_dense_gemm_raw_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                                          id<MTLCommandBuffer> cmd, uint32_t batch, id<MTLBuffer> bx,
                                                          size_t off_x, ptrdiff_t x_row_stride_bytes,
                                                          id<MTLBuffer> y_rot, size_t off_y_rot,
                                                          ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags,
                                                          const DenseRawPrep *shared_prep);
FTQ_METAL_BRIDGE_API ftq_status encode_moe_gemm_raw_f32(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, id<MTLCommandBuffer> cmd,
    const ftq_metal_internal::MetalMoeDesc *desc, id<MTLBuffer> bids, size_t off_ids, id<MTLBuffer> be2s,
    size_t off_expert_to_slot, id<MTLBuffer> bx, size_t off_x, id<MTLBuffer> y_rot, size_t off_y_rot,
    const MoeRawPrep *shared_prep, MoeRawPrep *out_prep);

FTQ_METAL_BRIDGE_API ftq_status encode_pt_moe_weighted_reduce(
    ftq_metal_ctx *c, const ftq_metal_moe_part *tbl, id<MTLCommandBuffer> cmd,
    const ftq_metal_internal::MetalMoeDesc *desc, id<MTLBuffer> bids, size_t off_ids, id<MTLBuffer> be2s,
    size_t off_e2s, id<MTLBuffer> bx, size_t off_x, id<MTLBuffer> bprobs, size_t off_probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes, id<MTLBuffer> bres, size_t off_res,
    uint64_t residual_row_stride_bytes, id<MTLBuffer> by, size_t off_y, uint64_t y_row_stride_bytes);

} // namespace ftq_metal_bridge

#pragma GCC visibility pop

#endif /* FTQ_METAL_INTERNAL_HPP */
