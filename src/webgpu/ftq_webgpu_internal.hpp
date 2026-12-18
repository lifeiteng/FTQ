// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_WEBGPU_INTERNAL_HPP
#define FTQ_WEBGPU_INTERNAL_HPP

#include "ftq/ftq_webgpu.h"
#if __has_include("ftq_internal.hpp")
#  include "ftq_internal.hpp"
#else
#  include "../core/ftq_internal.hpp"
#endif
#include "../internal/ftq_backend_vtable.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef FTQ_WEBGPU_RETURN_IF_ERR
#define FTQ_WEBGPU_RETURN_IF_ERR(expr) do { ftq_status st_ = (expr); if (st_ != FTQ_OK) return st_; } while (0)
#endif

#pragma GCC visibility push(hidden)

struct ftq_webgpu_ctx;
struct ftq_webgpu_tensor;

namespace ftq_webgpu_internal {

struct WgpuTileRowRate {
    uint32_t word_offset;
    float    fine_delta;
    uint32_t nc;
    uint32_t fine_bits;
};
static_assert(sizeof(WgpuTileRowRate) == 16u, "WgpuTileRowRate must be 16 bytes");

struct UniformDecodeCfg {
    uint32_t tiles_per_row;
    uint32_t valid_rows;
    uint32_t valid_cols;
    uint32_t pr;
    uint32_t pc;
    uint32_t out_stride_elems;
    uint32_t out_elem_shift;
    uint32_t keep_rotated;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t nc;
    uint32_t fb;
    uint32_t tile_bytes;
    float    fine_delta;
    uint32_t rot_in;
    uint32_t pad0;
};
static_assert(sizeof(UniformDecodeCfg) == 64u, "UniformDecodeCfg must be 64 bytes");

struct UniformFwhtCfg {
    uint32_t batch;
    uint32_t padded_width;
    uint32_t blocks_per_line;
    uint32_t line_stride_elems;
    uint32_t pre_sign;
    uint32_t has_signs;
    uint32_t data_word_shift;
    uint32_t signs_word_shift;
};
static_assert(sizeof(UniformFwhtCfg) == 32u, "UniformFwhtCfg must be 32 bytes");

struct UniformGetRowsCfg {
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
    uint32_t ids_word_shift;
    uint32_t dst_word_shift;
    uint32_t gx_tiles;
    uint32_t total_wg;
};
static_assert(sizeof(UniformGetRowsCfg) == 64u, "UniformGetRowsCfg must be 64 bytes");

struct UniformGemvCfg {
    uint32_t tiles_per_row;
    uint32_t out_rows_lim;
    uint32_t valid_cols;
    uint32_t x_elem_shift;
    uint32_t y_elem_shift;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t pad0;
};
static_assert(sizeof(UniformGemvCfg) == 32u, "UniformGemvCfg must be 32 bytes");

struct UniformGemmCfg {
    uint32_t tiles_per_row;
    uint32_t valid_cols;
    uint32_t out_rows_lim;
    uint32_t batch;
    uint32_t ld_x_elems;
    uint32_t ld_y_elems;
    uint32_t x_word_shift;
    uint32_t y_word_shift;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t row_tile_off;
    uint32_t use_f16_io;
};
static_assert(sizeof(UniformGemmCfg) == 48u, "UniformGemmCfg must be 48 bytes");

struct UniformF16ConvertCfg {
    uint32_t batch;
    uint32_t valid_cols;
    uint32_t pc;
    uint32_t ld_src_elems;
    uint32_t ld_dst_elems;
    uint32_t src_word_shift;
    uint32_t dst_word_shift;
    uint32_t pad0;
};
static_assert(sizeof(UniformF16ConvertCfg) == 32u, "UniformF16ConvertCfg must be 32 bytes");

struct UniformEpilogueCfg {
    uint32_t glu_op;
    float    glu_alpha;
    float    glu_limit;
    uint32_t bias_kind;
    uint32_t gbias_kind;
    uint32_t out_rows;
    uint32_t batch;
    uint32_t has_gate;
    uint32_t ld_u_elems;
    uint32_t ld_g_elems;
    uint32_t ld_y_elems;
    uint32_t bias_row_elems;
    uint32_t gbias_row_elems;
    uint32_t u_word_shift;
    uint32_t g_word_shift;
    uint32_t bias_word_shift;
    uint32_t gbias_word_shift;
    uint32_t y_word_shift;
    uint32_t u_from_y;
    uint32_t ext_up;
};
static_assert(sizeof(UniformEpilogueCfg) == 80u, "UniformEpilogueCfg must be 80 bytes");

struct PipelineKey {
    uint32_t kind;
    uint32_t nc;
    uint32_t fb;
    uint32_t var_rate;
    uint32_t lut_entries;
    uint32_t tiles_per_row;
    uint32_t extra;

    bool operator==(const PipelineKey &o) const {
        return kind == o.kind && nc == o.nc && fb == o.fb && var_rate == o.var_rate &&
               lut_entries == o.lut_entries && tiles_per_row == o.tiles_per_row && extra == o.extra;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey &k) const {
        uint64_t h = uint64_t(k.kind) * 0x9E3779B97F4A7C15ull;
        h ^= uint64_t(k.nc) << 8;
        h ^= uint64_t(k.fb) << 16;
        h ^= uint64_t(k.var_rate) << 20;
        h ^= uint64_t(k.lut_entries) << 24;
        h ^= uint64_t(k.tiles_per_row) << 36;
        h ^= uint64_t(k.extra) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        return size_t(h);
    }
};

enum PipelineKind : uint32_t {
    kPipeDecodeF32Stored = 1u,
    kPipeDecodeF32RotIn = 2u,
    kPipeDecodeF16Stored = 3u,
    kPipeDecodeRowTileF32 = 5u,
    kPipeFwhtColsF32 = 7u,
    kPipeFwhtBatchF32 = 8u,
    kPipeFwhtBatchF16 = 9u,
    kPipeGetRowsRowTileF32 = 10u,
    kPipeGetRowsTile16F32 = 11u,
    kPipeGemvF32Wg128 = 13u,
    kPipeGemvF32Wg256 = 14u,
    kPipeGemmF32Fused = 16u,
    kPipeGemmF32Tiled = 17u,
    kPipeGemmF16Tiled = 18u,
    kPipeF16ToF32Pad = 20u,
    kPipeEpilogueApply = 21u,
    kPipeEpilogueInplace = 22u,
    kPipePackF32ToF16Pairs = 23u,
    kPipeF32StridedPad = 25u,
    kPipeFwhtBatchF32Sg = 26u,
    kPipeFwhtBatchF16Sg = 27u,
    kPipeGetRowsRowTileF32Sg = 28u,
    kPipeGemvSgWg256 = 29u,
    kPipeGemvSgWg512 = 30u,
    kPipeGemmF32Tiled128 = 31u,
    kPipeGemmF16Tiled128 = 32u,
};

struct CachedPipeline {
    WGPUBindGroupLayout bgl = nullptr;
    WGPUPipelineLayout  pl = nullptr;
    WGPUComputePipeline cp = nullptr;
};

/* ---------- Provider layer (implemented in ftq_webgpu_provider_wgpu.cpp) ---------- */
ftq_status provider_create_instance(WGPUInstance *out_inst);
ftq_status provider_select_and_create_device(
    WGPUInstance inst,
    const ftq_webgpu_adapter_desc *desc,
    WGPUAdapter *out_adapter,
    WGPUDevice *out_device,
    WGPUQueue *out_queue,
    std::string *out_name,
    uint32_t *out_features,
    WGPULimits *out_limits,
    uint32_t *out_backend_type,
    uint32_t *out_sg_min,
    uint32_t *out_sg_max);
ftq_status provider_inspect_external_device(
    WGPUDevice device,
    uint32_t *out_features,
    WGPULimits *out_limits,
    std::string *out_name,
    uint32_t *out_backend_type,
    uint32_t *out_sg_min,
    uint32_t *out_sg_max);
bool provider_needs_enable_subgroups();
void provider_poll_device(WGPUDevice device, bool wait);
ftq_status provider_create_shader_module(WGPUDevice device, const char *wgsl, const char *label,
                                         bool trusted_shaders, WGPUShaderModule *out_mod);
ftq_status provider_create_compute_pipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *desc,
                                            WGPUComputePipeline *out_cp);
ftq_status provider_submit_and_wait(WGPUDevice device, WGPUQueue queue, WGPUCommandBuffer cmd);
ftq_status provider_map_read_sync(WGPUDevice device, WGPUBuffer staging, size_t offset, size_t size, void *dst);
void provider_push_error_scopes(WGPUDevice device);
ftq_status provider_pop_error_scopes(WGPUDevice device);

struct ScopedErrorGuard {
    WGPUDevice dev = nullptr;
    bool active = false;
    explicit ScopedErrorGuard(WGPUDevice d) : dev(d), active(d != nullptr) {
        if (active) provider_push_error_scopes(dev);
    }
    ~ScopedErrorGuard() {
        if (active) (void)provider_pop_error_scopes(dev);
    }
    ftq_status finish() {
        if (!active) return FTQ_OK;
        active = false;
        return provider_pop_error_scopes(dev);
    }
    ScopedErrorGuard(const ScopedErrorGuard &) = delete;
    ScopedErrorGuard &operator=(const ScopedErrorGuard &) = delete;
};

/* ---------- Buffer / Binding / Alignment Helpers ---------- */
inline bool can_use_subgroups_32(uint32_t features, uint32_t subgroup_min_size, uint32_t subgroup_max_size) {
    return (features & FTQ_WEBGPU_FEAT_SUBGROUPS) != 0u &&
           subgroup_min_size == 32u && subgroup_max_size == 32u;
}

inline bool has_storage_usage(WGPUBuffer buf) {
    return buf != nullptr && (wgpuBufferGetUsage(buf) & WGPUBufferUsage_Storage) != 0u;
}

inline ftq_status stride_bytes_to_u32_elems(ptrdiff_t stride_bytes, size_t elem_size, uint32_t *out_elems) {
    if (stride_bytes < 0 || (size_t(stride_bytes) % elem_size) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t elems = uint64_t(stride_bytes) / uint64_t(elem_size);
    if (elems > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    *out_elems = uint32_t(elems);
    return FTQ_OK;
}

inline bool check_fp16_safe(const ftq_internal::PairLutF32 &lut, const WgpuTileRowRate *rates, uint32_t nr,
                            const float *scales_f32, uint32_t pr) {
    if (!rates || nr == 0u || !scales_f32 || pr == 0u) return false;
    float max_lut = 0.0f;
    float min_nz_lut = std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < lut.entries; ++i) {
        if (!std::isfinite(lut.a[i]) || !std::isfinite(lut.b[i])) return false;
        const float aa = std::fabs(lut.a[i]);
        const float ab = std::fabs(lut.b[i]);
        max_lut = std::max(max_lut, std::max(aa, ab));
        if (aa > 0.0f) min_nz_lut = std::min(min_nz_lut, aa);
        if (ab > 0.0f) min_nz_lut = std::min(min_nz_lut, ab);
    }
    if (!std::isfinite(max_lut) || max_lut > 65504.0f) return false;
    uint32_t cached_fb = UINT32_MAX;
    float cached_delta = -1.0f;
    float cached_min_nz_w = min_nz_lut;
    for (uint32_t r = 0u; r < pr; ++r) {
        const float rs = scales_f32[r];
        if (!std::isfinite(rs)) return false;
        const float abs_rs = std::fabs(rs);
        const uint32_t tr = r / 16u;
        if (tr >= nr) return false;
        const uint32_t fb = rates[tr].fine_bits;
        const float eff_delta = rates[tr].fine_delta;
        if (fb > 0u && (!std::isfinite(eff_delta) || eff_delta < 0.0f)) return false;
        const float half_range = (fb > 0u && eff_delta > 0.0f) ? 0.5f * float((1u << fb) - 1u) : 0.0f;
        const float max_w = max_lut + half_range * eff_delta;
        if (!std::isfinite(max_w) || max_w > 65504.0f) return false;
        const float max_scaled = abs_rs * max_w;
        if (!std::isfinite(max_scaled) || max_scaled > 65504.0f * 0.99f) return false;
        if (abs_rs > 0.0f) {
            if (fb != cached_fb || eff_delta != cached_delta) {
                cached_fb = fb;
                cached_delta = eff_delta;
                cached_min_nz_w = min_nz_lut;
                if (fb > 0u && eff_delta > 0.0f) {
                    const uint32_t fine_levels = 1u << fb;
                    for (uint32_t i = 0u; i < lut.entries; ++i) {
                        const float cand_base[4] = {lut.a[i], -lut.a[i], lut.b[i], -lut.b[i]};
                        for (float bv : cand_base) {
                            for (uint32_t u = 0u; u < fine_levels; ++u) {
                                const float wv = std::fabs(bv + (float(u) - half_range) * eff_delta);
                                if (wv > 0.0f) cached_min_nz_w = std::min(cached_min_nz_w, wv);
                            }
                        }
                    }
                }
            }
            if (std::isfinite(cached_min_nz_w) && (abs_rs * cached_min_nz_w) < 6.103515625e-5f) return false;
        }
    }
    return true;
}

inline bool plan_grid_1d(uint64_t total_wg, uint32_t max_dim, uint32_t *out_a, uint32_t *out_b) {
    if (total_wg == 0ull) {
        *out_a = 0u;
        *out_b = 1u;
        return true;
    }
    if (max_dim == 0u) return false;
    if (total_wg <= uint64_t(max_dim)) {
        *out_a = uint32_t(total_wg);
        *out_b = 1u;
        return true;
    }
    const uint64_t b = (total_wg + uint64_t(max_dim) - 1ull) / uint64_t(max_dim);
    if (b > uint64_t(max_dim)) return false;
    *out_a = max_dim;
    *out_b = uint32_t(b);
    return true;
}

struct AlignedBinding {
    uint64_t offset;
    uint64_t size;
    uint32_t elem_shift;
};

inline bool make_aligned_binding(uint64_t byte_off, uint64_t byte_len, uint64_t buf_size,
                                 uint32_t min_align, uint32_t elem_bytes,
                                 uint64_t max_binding_size, AlignedBinding *out) {
    if (byte_len == 0u || byte_off > buf_size || byte_len > buf_size - byte_off) return false;
    if (min_align == 0u || (min_align & (min_align - 1u)) != 0u) return false;
    const uint64_t mask = uint64_t(min_align) - 1ull;
    const uint64_t bind_off = byte_off & ~mask;
    const uint64_t delta = byte_off - bind_off;
    if ((delta % elem_bytes) != 0u) return false;
    if (delta + byte_len > UINT64_MAX - 3ull) return false;
    uint64_t bind_sz = (delta + byte_len + 3ull) & ~3ull;
    if (bind_off + bind_sz > buf_size) {
        // Clamp to buffer end if delta + byte_len fits and buffer size is 4B-aligned.
        if (bind_off + delta + byte_len <= buf_size && (buf_size & 3ull) == 0ull) {
            bind_sz = buf_size - bind_off;
        } else {
            return false;
        }
    }
    if (max_binding_size > 0u && bind_sz > max_binding_size) return false;
    out->offset = bind_off;
    out->size = bind_sz;
    out->elem_shift = uint32_t(delta / elem_bytes);
    return true;
}

inline WGPUBuffer create_buffer_with_limit(WGPUDevice dev, uint64_t max_buf_sz,
                                           WGPUBufferUsage usage, uint64_t size, const void *init_data) {
    if (!dev || size > UINT64_MAX - 3ull) return nullptr;
    const uint64_t aligned_sz = std::max<uint64_t>(4ull, (size + 3ull) & ~3ull);
    if (max_buf_sz > 0u && aligned_sz > max_buf_sz) return nullptr;
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = usage;
    bd.size = aligned_sz;
    bd.mappedAtCreation = init_data ? WGPU_TRUE : WGPU_FALSE;
    WGPUBuffer buf = wgpuDeviceCreateBuffer(dev, &bd);
    if (!buf) return nullptr;
    if (init_data) {
        void *ptr = wgpuBufferGetMappedRange(buf, 0, size_t(aligned_sz));
        if (!ptr) {
            wgpuBufferRelease(buf);
            return nullptr;
        }
        if (aligned_sz > size) std::memset(static_cast<uint8_t *>(ptr) + size, 0, size_t(aligned_sz - size));
        if (size > 0u) std::memcpy(ptr, init_data, size_t(size));
        wgpuBufferUnmap(buf);
    }
    return buf;
}

inline WGPUBindGroupLayout create_storage_bgl(WGPUDevice dev, const WGPUBufferBindingType *types, size_t count) {
    std::vector<WGPUBindGroupLayoutEntry> entries(count, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT);
    for (size_t i = 0; i < count; ++i) {
        entries[i].binding = uint32_t(i);
        entries[i].visibility = WGPUShaderStage_Compute;
        entries[i].buffer.type = types[i];
    }
    WGPUBindGroupLayoutDescriptor desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    desc.entryCount = count;
    desc.entries = entries.data();
    return wgpuDeviceCreateBindGroupLayout(dev, &desc);
}

inline WGPUBindGroup create_bind_group(WGPUDevice dev, WGPUBindGroupLayout bgl,
                                      const WGPUBuffer *bufs, const uint64_t *offs,
                                      const uint64_t *sizes, size_t count) {
    std::vector<WGPUBindGroupEntry> entries(count, WGPU_BIND_GROUP_ENTRY_INIT);
    for (size_t i = 0; i < count; ++i) {
        entries[i].binding = uint32_t(i);
        entries[i].buffer = bufs[i];
        entries[i].offset = offs[i];
        entries[i].size = sizes[i];
    }
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = bgl;
    desc.entryCount = count;
    desc.entries = entries.data();
    return wgpuDeviceCreateBindGroup(dev, &desc);
}

inline bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes,
                            ptrdiff_t stride_bytes, size_t *out_span) {
    if (nrows == 0u || ncols == 0u) { *out_span = 0u; return true; }
    size_t row_bytes = 0, prev_span = 0;
    if (!ftq_internal::safe_mul_size(size_t(ncols), elem_bytes, &row_bytes)) return false;
    if (nrows > 1u && !ftq_internal::safe_mul_size(size_t(nrows - 1u), size_t(stride_bytes), &prev_span)) {
        return false;
    }
    return ftq_internal::safe_add_size(prev_span, row_bytes, out_span);
}

inline uint32_t lut_shift_for(uint32_t entries) {
    return (entries == FTQ_LUT_FIB1024) ? 21u : 22u;
}

/* ---------- Context & Tensor Definitions ---------- */
ftq_status get_pipeline(ftq_webgpu_ctx *ctx, const PipelineKey &key, CachedPipeline *out);
ftq_status encode_fwht128_cols_f32(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                  WGPUBuffer buf_mat, uint64_t mat_off, uint64_t mat_bytes,
                                  WGPUBuffer buf_signs, uint32_t pr, uint32_t pc);
ftq_status encode_f16_to_f32_pad(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                 WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
                                 WGPUBuffer buf_dst, uint32_t batch, uint32_t valid_cols, uint32_t pc);
ftq_status encode_f32_strided_pad(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                  WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
                                  WGPUBuffer buf_dst, uint64_t off_dst, uint32_t ld_dst_elems,
                                  uint32_t rows, uint32_t valid_cols, uint32_t dst_cols_lim);
ftq_status encode_pack_f32_to_f16_pub(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                      WGPUBuffer src, uint64_t src_off, uint64_t src_span, uint32_t src_stride_elems,
                                      WGPUBuffer dst, uint64_t dst_off, uint64_t dst_span, uint32_t dst_stride_elems,
                                      uint32_t rows, uint32_t cols);
ftq_status encode_gemm_f32_slice(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    uint32_t batch, uint32_t row_tile_off, uint32_t out_rows,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags, bool raw_rot_out);

ftq_status encode_webgpu_decode_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes,
    uint32_t decode_flags);
ftq_status encode_webgpu_decode_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes,
    uint32_t decode_flags);
ftq_status encode_webgpu_fwht128_batch_f32(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign);
ftq_status encode_webgpu_fwht128_batch_f16(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign);
ftq_status encode_webgpu_get_rows_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_row_ids, size_t off_row_ids, uint32_t n_rows,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes);
ftq_status encode_webgpu_gemv_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_x, size_t off_x,
    WGPUBuffer buf_y, size_t off_y);
ftq_status encode_webgpu_gemm_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    uint32_t batch,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);

// Shared v2 check-and-run dispatchers (enc == nullptr && !execute -> op_check)
ftq_status webgpu_linear_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_linear_op *op, ftq_op_requirements *out_req, bool execute);
ftq_status webgpu_epilogue_linear_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_linear_op *op, ftq_op_requirements *out_req, bool execute);
ftq_status webgpu_get_rows_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_get_rows_op *op, ftq_op_requirements *out_req, bool execute);
ftq_status webgpu_decode_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_decode_op *op, ftq_op_requirements *out_req, bool execute);
ftq_status webgpu_fwht128_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
    const ftq_fwht128_op *op, ftq_op_requirements *out_req, bool execute);

void webgpu_ctx_destroy(void *impl);
void webgpu_tensor_destroy(void *ctx_impl, void *tensor_impl);

} // namespace ftq_webgpu_internal

struct ftq_webgpu_ctx {
    WGPUInstance instance = nullptr;
    WGPUAdapter  adapter = nullptr;
    WGPUDevice   device = nullptr;
    WGPUQueue    queue = nullptr;
    bool         owns_instance = false;
    bool         owns_adapter = false;
    bool         owns_device = false;
    bool         owns_queue = false;
    uint32_t     features = 0u;
    uint32_t     backend_type = FTQ_WEBGPU_BACKEND_ANY;
    uint32_t     subgroup_min_size = 0u;
    uint32_t     subgroup_max_size = 0u;
    std::atomic<bool> subgroup_32_safe{false};
    bool         env_no_subgroups = false;
    bool         env_trusted_shaders = false;
    int          env_gemv_wg = 0;
    int          env_lut_smem = -1;
    int          env_gemm_path = -1;
    int          env_gemm_tile = -1;
    int          env_gemm_f16w = -1;
    WGPULimits   limits{};
    std::string  device_name;
    WGPUBuffer   dummy_u32 = nullptr;

    std::mutex mu;
    std::unordered_map<std::string, WGPUShaderModule> modules;
    std::unordered_map<ftq_webgpu_internal::PipelineKey, ftq_webgpu_internal::CachedPipeline,
                       ftq_webgpu_internal::PipelineKeyHash> pipelines;
};

namespace ftq_webgpu_internal {

inline bool decode_use_subgroups(const ftq_webgpu_ctx *ctx) {
    return ctx && !ctx->env_no_subgroups && ctx->subgroup_32_safe.load(std::memory_order_acquire);
}

inline bool gemv_use_subgroups(const ftq_webgpu_ctx *ctx) {
    return ctx && !ctx->env_no_subgroups && ctx->env_gemv_wg != 128 &&
           ctx->subgroup_32_safe.load(std::memory_order_acquire);
}

inline WGPUBuffer create_buffer(const ftq_webgpu_ctx *ctx, WGPUBufferUsage usage, uint64_t size, const void *init_data) {
    if (!ctx) return nullptr;
    return create_buffer_with_limit(ctx->device, ctx->limits.maxBufferSize, usage, size, init_data);
}

template <typename T>
inline WGPUBuffer create_uniform_buffer(const ftq_webgpu_ctx *ctx, const T &val) {
    return create_buffer(ctx, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, sizeof(T), &val);
}

inline ftq_status dispatch_compute(
    const ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const CachedPipeline &cp,
    const WGPUBuffer *bufs, const uint64_t *offs, const uint64_t *sizes, size_t n_bindings,
    uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    if (gx == 0u || gy == 0u || gz == 0u) return FTQ_OK;
    const uint32_t max_wg = ctx->limits.maxComputeWorkgroupsPerDimension;
    if (max_wg == 0u || gx > max_wg || gy > max_wg || gz > max_wg) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    for (size_t i = 0; i + 1u < n_bindings; ++i) {
        if (sizes[i] == 0u || (sizes[i] & 3ull) != 0ull ||
            sizes[i] > ctx->limits.maxStorageBufferBindingSize) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
    }
    if (n_bindings > 0u && sizes[n_bindings - 1u] > ctx->limits.maxUniformBufferBindingSize) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    WGPUBindGroup bg = create_bind_group(ctx->device, cp.bgl, bufs, offs, sizes, n_bindings);
    if (!bg) return FTQ_ERROR_OUT_OF_MEMORY;
    WGPUComputePassDescriptor pass_desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pass_desc);
    if (!pass) {
        wgpuBindGroupRelease(bg);
        return FTQ_ERROR_BACKEND;
    }
    wgpuComputePassEncoderSetPipeline(pass, cp.cp);
    wgpuComputePassEncoderSetBindGroup(pass, 0u, bg, 0u, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, gx, gy, gz);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    wgpuBindGroupRelease(bg);
    return FTQ_OK;
}

} // namespace ftq_webgpu_internal

struct ftq_webgpu_tensor {
    ftq_webgpu_ctx *owner = nullptr;
    uint64_t        generation = 0;
    ftq_format      fmt{};
    uint32_t        pr = 0u;
    uint32_t        pc = 0u;
    bool            is_row_tile = false;
    bool            is_var_rate = false;
    bool            fp16_safe = false;
    uint32_t        static_nc = 0u;
    uint32_t        static_fb = 0u;
    uint32_t        row_tile_bytes = 0u;
    float           row_tile_delta = 0.0f;
    uint32_t        lut_entries = 0u;
    uint64_t        payload_bytes = 0u;
    uint64_t        scales_bytes = 0u;
    uint64_t        lut_bytes = 0u;
    uint64_t        signs_in_bytes = 0u;
    uint64_t        signs_out_bytes = 0u;
    uint64_t        row_rates_bytes = 0u;

    WGPUBuffer      payload = nullptr;
    WGPUBuffer      scales = nullptr;
    WGPUBuffer      lut_h2 = nullptr;
    WGPUBuffer      signs_in = nullptr;
    WGPUBuffer      signs_out = nullptr;
    WGPUBuffer      row_rates = nullptr;
};

#pragma GCC visibility pop

#endif /* FTQ_WEBGPU_INTERNAL_HPP */
