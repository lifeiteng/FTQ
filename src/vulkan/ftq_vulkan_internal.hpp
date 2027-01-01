// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_VULKAN_INTERNAL_HPP
#define FTQ_VULKAN_INTERNAL_HPP

#include "ftq/ftq_vulkan.h"
#include "../core/ftq_internal.hpp"
#include "../internal/ftq_backend_vtable.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#define FTQ_VK_RETURN_IF_ERR(expr) do { ftq_status st_ = (expr); if (st_ != FTQ_OK) return st_; } while (0)

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility push(hidden)
#endif

struct ftq_vulkan_ctx;
struct ftq_vulkan_tensor;
struct ftq_vulkan_moe_table;

struct ftq_vulkan_buffer {
    VkBuffer     buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size   = 0;
};

inline ftq_vulkan_buffer ftq_vulkan_buffer_null() noexcept {
    return ftq_vulkan_buffer{VK_NULL_HANDLE, 0, 0};
}

inline ftq_vulkan_buffer ftq_vulkan_buffer_make(VkBuffer buf, VkDeviceSize offset, VkDeviceSize size) noexcept {
    return ftq_vulkan_buffer{buf, offset, size};
}

inline ftq_vulkan_buffer vk_buf_from_ftq_buf(const ftq_buf &b) noexcept {
    return ftq_vulkan_buffer{(VkBuffer)(uintptr_t)b.handle, (VkDeviceSize)b.offset, (VkDeviceSize)b.size};
}

namespace ftq_vulkan_internal {

enum class ShaderId : uint32_t {
    Fwht128F32 = 0,
    Fwht128F16,
    Fwht128ColsF32,
    Fwht128ColsF16,
    DecodeF32,
    DecodeF16,
    PrecomputeI8RowParams,
    DecodeI8,
    CheckI8Overflow,
    GetRows,
    CopyPad2DF32,
    CopyPad2DF16,
    GemvF32,
    GemvF16,
    GemmTiledF32,
    Epilogue,
    MoeRouteMap,
    MoeFwhtPre,
    MoeFwhtPost,
    MoeGemv,
    MoeGemm,
    MoeWeightedReduce,
    MoeCheckSharedSigns,
    MoeZeroMissing,
    Count
};

enum class LayoutKind : uint32_t {
    Core8 = 0,
    Ext12 = 1
};

struct VkDispatch {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr   vkGetDeviceProcAddr   = nullptr;

    // Global
    PFN_vkEnumerateInstanceVersion             vkEnumerateInstanceVersion             = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties = nullptr;
    PFN_vkCreateInstance                       vkCreateInstance                       = nullptr;

    // Instance
    PFN_vkDestroyInstance                          vkDestroyInstance                          = nullptr;
    PFN_vkEnumeratePhysicalDevices                 vkEnumeratePhysicalDevices                 = nullptr;
    PFN_vkGetPhysicalDeviceProperties              vkGetPhysicalDeviceProperties              = nullptr;
    PFN_vkGetPhysicalDeviceProperties2             vkGetPhysicalDeviceProperties2             = nullptr;
    PFN_vkGetPhysicalDeviceFeatures                vkGetPhysicalDeviceFeatures                = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2               vkGetPhysicalDeviceFeatures2               = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties        vkGetPhysicalDeviceMemoryProperties        = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties   vkGetPhysicalDeviceQueueFamilyProperties   = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties       vkEnumerateDeviceExtensionProperties       = nullptr;
    PFN_vkCreateDevice                             vkCreateDevice                             = nullptr;

    // Device
    PFN_vkDestroyDevice                vkDestroyDevice                = nullptr;
    PFN_vkGetDeviceQueue               vkGetDeviceQueue               = nullptr;
    PFN_vkCreateBuffer                 vkCreateBuffer                 = nullptr;
    PFN_vkDestroyBuffer                vkDestroyBuffer                = nullptr;
    PFN_vkGetBufferMemoryRequirements  vkGetBufferMemoryRequirements  = nullptr;
    PFN_vkAllocateMemory               vkAllocateMemory               = nullptr;
    PFN_vkFreeMemory                   vkFreeMemory                   = nullptr;
    PFN_vkBindBufferMemory             vkBindBufferMemory             = nullptr;
    PFN_vkMapMemory                    vkMapMemory                    = nullptr;
    PFN_vkUnmapMemory                  vkUnmapMemory                  = nullptr;
    PFN_vkFlushMappedMemoryRanges      vkFlushMappedMemoryRanges      = nullptr;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges = nullptr;
    PFN_vkCreateShaderModule           vkCreateShaderModule           = nullptr;
    PFN_vkDestroyShaderModule          vkDestroyShaderModule          = nullptr;
    PFN_vkCreateDescriptorSetLayout    vkCreateDescriptorSetLayout    = nullptr;
    PFN_vkDestroyDescriptorSetLayout   vkDestroyDescriptorSetLayout   = nullptr;
    PFN_vkCreatePipelineLayout         vkCreatePipelineLayout         = nullptr;
    PFN_vkDestroyPipelineLayout        vkDestroyPipelineLayout        = nullptr;
    PFN_vkCreatePipelineCache          vkCreatePipelineCache          = nullptr;
    PFN_vkDestroyPipelineCache         vkDestroyPipelineCache         = nullptr;
    PFN_vkGetPipelineCacheData         vkGetPipelineCacheData         = nullptr;
    PFN_vkCreateComputePipelines       vkCreateComputePipelines       = nullptr;
    PFN_vkDestroyPipeline              vkDestroyPipeline              = nullptr;
    PFN_vkCreateDescriptorPool         vkCreateDescriptorPool         = nullptr;
    PFN_vkDestroyDescriptorPool        vkDestroyDescriptorPool        = nullptr;
    PFN_vkResetDescriptorPool          vkResetDescriptorPool          = nullptr;
    PFN_vkAllocateDescriptorSets       vkAllocateDescriptorSets       = nullptr;
    PFN_vkUpdateDescriptorSets         vkUpdateDescriptorSets         = nullptr;
    PFN_vkCreateCommandPool            vkCreateCommandPool            = nullptr;
    PFN_vkDestroyCommandPool           vkDestroyCommandPool           = nullptr;
    PFN_vkResetCommandPool             vkResetCommandPool             = nullptr;
    PFN_vkAllocateCommandBuffers       vkAllocateCommandBuffers       = nullptr;
    PFN_vkFreeCommandBuffers           vkFreeCommandBuffers           = nullptr;
    PFN_vkBeginCommandBuffer           vkBeginCommandBuffer           = nullptr;
    PFN_vkEndCommandBuffer             vkEndCommandBuffer             = nullptr;
    PFN_vkResetCommandBuffer           vkResetCommandBuffer           = nullptr;
    PFN_vkCreateFence                  vkCreateFence                  = nullptr;
    PFN_vkDestroyFence                 vkDestroyFence                 = nullptr;
    PFN_vkWaitForFences                vkWaitForFences                = nullptr;
    PFN_vkResetFences                  vkResetFences                  = nullptr;
    PFN_vkQueueSubmit                  vkQueueSubmit                  = nullptr;
    PFN_vkQueueWaitIdle                vkQueueWaitIdle                = nullptr;
    PFN_vkDeviceWaitIdle               vkDeviceWaitIdle               = nullptr;
    PFN_vkCmdBindPipeline              vkCmdBindPipeline              = nullptr;
    PFN_vkCmdBindDescriptorSets        vkCmdBindDescriptorSets        = nullptr;
    PFN_vkCmdPushConstants             vkCmdPushConstants             = nullptr;
    PFN_vkCmdDispatch                  vkCmdDispatch                  = nullptr;
    PFN_vkCmdPipelineBarrier           vkCmdPipelineBarrier           = nullptr;
    PFN_vkCmdCopyBuffer                vkCmdCopyBuffer                = nullptr;
    PFN_vkCmdFillBuffer                vkCmdFillBuffer                = nullptr;
    PFN_vkCmdPushDescriptorSetKHR      vkCmdPushDescriptorSetKHR      = nullptr;
};

struct VulkanBuffer {
    ftq_vulkan_ctx *owner = nullptr;
    VkBuffer        buffer = VK_NULL_HANDLE;
    VkDeviceMemory  memory = VK_NULL_HANDLE;
    VkDeviceSize    size   = 0;
    void           *mapped = nullptr;
    bool            device_local = false;
    bool            host_visible = false;

    VulkanBuffer() = default;
    VulkanBuffer(const VulkanBuffer &) = delete;
    VulkanBuffer &operator=(const VulkanBuffer &) = delete;
    VulkanBuffer(VulkanBuffer &&o) noexcept { *this = std::move(o); }
    VulkanBuffer &operator=(VulkanBuffer &&o) noexcept {
        if (this != &o) {
            release();
            owner = o.owner;
            buffer = o.buffer;
            memory = o.memory;
            size = o.size;
            mapped = o.mapped;
            device_local = o.device_local;
            host_visible = o.host_visible;
            o.owner = nullptr;
            o.buffer = VK_NULL_HANDLE;
            o.memory = VK_NULL_HANDLE;
            o.size = 0;
            o.mapped = nullptr;
            o.device_local = false;
            o.host_visible = false;
        }
        return *this;
    }
    ~VulkanBuffer() { release(); }

    void detach() noexcept {
        owner = nullptr;
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        size = 0;
        mapped = nullptr;
        device_local = false;
        host_visible = false;
    }

    void release();
};

struct PendingSyncSubmission {
    static constexpr size_t kMaxHeldBuffers = 4u;
    VkFence                fence = VK_NULL_HANDLE;
    VkCommandBuffer        cmd   = VK_NULL_HANDLE;
    VulkanBuffer           held_buffers[kMaxHeldBuffers];
    uint32_t               n_held_buffers = 0u;
    ftq_vk_encoder        *held_encoder   = nullptr;
    PendingSyncSubmission *next           = nullptr;
};

struct DeferredBufferNode {
    VulkanBuffer        buf;
    DeferredBufferNode *next = nullptr;
};

void release_or_defer_buffer(ftq_vulkan_ctx *ctx, VulkanBuffer &buf, DeferredBufferNode *&prealloc_node);

struct PipelineKey {
    uint32_t shader_id   = 0;
    uint32_t layout_kind = 0;
    uint32_t n_spec      = 0;
    uint32_t stage_flags = 0;
    uint32_t use_nosg    = 0;
    uint32_t spec0       = 0;
    uint32_t spec1       = 0;
    uint32_t spec2       = 0;
    uint32_t spec3       = 0;
    uint32_t spec4       = 0;
    uint32_t spec5       = 0;

    bool operator==(const PipelineKey &o) const {
        return shader_id == o.shader_id && layout_kind == o.layout_kind &&
               n_spec == o.n_spec && stage_flags == o.stage_flags &&
               use_nosg == o.use_nosg && spec0 == o.spec0 && spec1 == o.spec1 &&
               spec2 == o.spec2 && spec3 == o.spec3 && spec4 == o.spec4 && spec5 == o.spec5;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey &k) const noexcept {
        size_t h = std::hash<uint32_t>{}(k.shader_id);
        auto mix = [&](uint32_t v) {
            h ^= std::hash<uint32_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix(k.layout_kind);
        mix(k.n_spec);
        mix(k.stage_flags);
        mix(k.use_nosg);
        mix(k.spec0);
        mix(k.spec1);
        mix(k.spec2);
        mix(k.spec3);
        mix(k.spec4);
        mix(k.spec5);
        return h;
    }
};

struct PipelineBundle {
    VkPipeline       pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout   = VK_NULL_HANDLE;
    LayoutKind       kind     = LayoutKind::Core8;
};

struct SsboBinding {
    VkDescriptorBufferInfo info{};
    uint32_t               byte_delta = 0;
};

enum I8GridMode : uint32_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible  = 1u,
    i8_grid_mixed         = 2u,
};

// Helper prototypes (implemented in ftq_vulkan_context.cpp)
ftq_status alloc_buffer(ftq_vulkan_ctx *ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                        VkMemoryPropertyFlags preferred_props, VkMemoryPropertyFlags required_props,
                        bool persistent_map, VulkanBuffer &out_buf);
ftq_status upload_to_device_buffer(ftq_vulkan_ctx *ctx, const void *src, VkDeviceSize bytes,
                                   VkBufferUsageFlags usage, VulkanBuffer &out_buf);
ftq_status download_from_device_buffer(ftq_vulkan_ctx *ctx, VulkanBuffer &src_buf,
                                       VkDeviceSize offset, void *dst, VkDeviceSize bytes);

ftq_status make_ssbo_binding(const ftq_vulkan_ctx *ctx, ftq_vulkan_buffer buf,
                             uint64_t required_bytes, uint64_t required_align,
                             SsboBinding *out_bind);
ftq_status validate_2d_buffer_span(const ftq_vulkan_ctx *ctx, ftq_vulkan_buffer buf,
                                   uint32_t nrows, uint32_t ncols, size_t elem_size,
                                   ptrdiff_t row_stride_bytes, size_t required_align,
                                   uint64_t *out_span);

ftq_status get_pipeline(ftq_vulkan_ctx *ctx, ShaderId shader, LayoutKind layout_kind,
                        const uint32_t *spec_vals, uint32_t n_spec, PipelineBundle *out_bundle);

using SyncEncodeFn = ftq_status (*)(ftq_vk_encoder *enc, void *user);
ftq_status run_sync_encode(ftq_vulkan_ctx *ctx, SyncEncodeFn fn, void *user,
                           VulkanBuffer *const *pinned_bufs = nullptr, size_t n_pinned = 0u);

struct GpuMoeSlotMeta {
    uint32_t payload_word_off;
    uint32_t scales_byte_off;
    uint32_t lut_byte_off;
    uint32_t signs_in_byte_off;
    uint32_t signs_out_byte_off;
    uint32_t row_meta_byte_off;
    uint32_t rows;
    uint32_t blob_end_words;
    uint32_t pr;
    uint32_t pc;
    uint32_t meta_flags;       // [15:0]=fmt.flags, [19:16]=lut_kind, [23:20]=scale_kind, [31]=valid
    uint32_t static_nc;
    uint32_t static_fb;
    uint32_t static_fine_delta_bits;
    uint32_t lut_shift;
    uint32_t lut_mask;
};
static_assert(sizeof(GpuMoeSlotMeta) == 64u, "GpuMoeSlotMeta must match 16 uint32 words in shaders");

inline ftq_status check_blob_dst_overlap_vk(const ftq_vulkan_buffer &blob_buf,
                                            ftq_vulkan_buffer dst, uint64_t dst_span) {
    if (blob_buf.buffer == dst.buffer &&
        ftq_internal::byte_ranges_overlap(blob_buf.offset, blob_buf.size, dst.offset, dst_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    return FTQ_OK;
}

inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ull && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

inline bool safe_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

uint32_t builtin_lut_u32_offset(uint8_t lut_kind, uint16_t lut_id = FTQ_LUT_ID_GAUSS_FIB);

} // namespace ftq_vulkan_internal

struct ftq_vulkan_ctx {
    ftq_vulkan_internal::VkDispatch vk{};
    bool                            owns_instance = false;
    bool                            owns_device   = false;
    bool                            is_external   = false;

    VkInstance       instance           = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device    = VK_NULL_HANDLE;
    VkDevice         device             = VK_NULL_HANDLE;
    VkQueue          compute_queue      = VK_NULL_HANDLE;
    uint32_t         queue_family_index = 0;

    ftq_vulkan_device_info               info{};
    VkPhysicalDeviceMemoryProperties     mem_props{};

    // Private hardware limits & subgroup verification state (C11 ABI preserved)
    uint32_t           max_workgroup_count[3]{65535u, 65535u, 65535u};
    uint32_t           max_compute_wg_invocations  = 128u;
    uint32_t           min_subgroup_size           = 0u;
    uint32_t           max_subgroup_size           = 0u;
    VkShaderStageFlags required_subgroup_stages    = 0u;
    bool               has_subgroup_basic          = false;
    bool               has_subgroup_vote           = false;
    bool               has_subgroup_compute_stage  = false;
    bool               has_compute_full_subgroups  = false;
    bool               can_require_sg32            = false;
    bool               sg32_verified               = false;
    bool               env_no_subgroups            = false;

    // Standalone queue/submit synchronization
    std::mutex                                queue_mu;
    VkCommandPool                             sync_cmd_pool        = VK_NULL_HANDLE;
    ftq_vulkan_internal::PendingSyncSubmission *pending_sync_head  = nullptr;
    ftq_vulkan_internal::PendingSyncSubmission *spare_sync_node    = nullptr;
    ftq_vulkan_internal::DeferredBufferNode   *deferred_buffers_head = nullptr;

    // Built-in LUT GPU buffer (all built-in half2 LUTs packed, 36864 B, host-visible so external never submits)
    ftq_vulkan_internal::VulkanBuffer builtin_lut_buf;
    // 16-byte dummy buffer for optional absent bindings
    ftq_vulkan_internal::VulkanBuffer dummy_buf;

    // Pipeline infrastructure
    std::mutex                                                                   pipe_mu;
    VkDescriptorSetLayout                                                        dsl_core8  = VK_NULL_HANDLE;
    VkDescriptorSetLayout                                                        dsl_ext12  = VK_NULL_HANDLE;
    VkPipelineLayout                                                             pl_core8   = VK_NULL_HANDLE;
    VkPipelineLayout                                                             pl_ext12   = VK_NULL_HANDLE;
    VkPipelineCache                                                              pipe_cache = VK_NULL_HANDLE;
    VkShaderModule                                                               modules[(size_t)ftq_vulkan_internal::ShaderId::Count][2]{};
    std::unordered_map<ftq_vulkan_internal::PipelineKey, VkPipeline, ftq_vulkan_internal::PipelineKeyHash> pipelines;
};

struct ftq_vulkan_tensor {
    ftq_vulkan_ctx *owner = nullptr;
    uint64_t        generation = 0;
    ftq_format      fmt{};
    uint32_t        pr = 0;
    uint32_t        pc = 0;
    uint32_t        lut_entries = 0;
    uint32_t        lut_shift   = 0;
    uint32_t        lut_mask    = 0;
    bool            is_row_tile = false;
    bool            has_rot_in  = false;
    bool            has_rot_out = false;
    bool            is_var_rate = false;
    bool            is_custom_lut = false;

    // Owned storage when created via ftq_vulkan_tensor_create()
    ftq_vulkan_internal::VulkanBuffer       owned_blob;
    ftq_vulkan_internal::DeferredBufferNode *deferred_blob_node = nullptr;

    ~ftq_vulkan_tensor() {
        delete deferred_blob_node;
        deferred_blob_node = nullptr;
    }

    // Active blob span (either owned_blob or caller-borrowed buffer)
    ftq_vulkan_buffer blob_buf{};
    uint64_t          payload_rel_off   = 0;
    uint64_t          payload_bytes     = 0;
    uint64_t          scales_rel_off    = 0;
    uint64_t          scales_bytes      = 0;
    uint64_t          lut_rel_off       = 0;
    uint64_t          lut_bytes         = 0;
    uint64_t          signs_in_rel_off  = 0;
    uint64_t          signs_in_bytes    = 0;
    uint64_t          signs_out_rel_off = 0;
    uint64_t          signs_out_bytes   = 0;
    uint64_t          row_meta_rel_off  = 0;
    uint64_t          row_meta_bytes    = 0;

    // Static rate info (nominal for var-rate)
    uint16_t static_nc         = 0;
    uint16_t static_fb         = 0;
    float    static_fine_delta = 0.0f;

    // W8A8 / INT8 eligibility & overflow state
    ftq_vulkan_internal::I8GridMode i8_grid_mode = ftq_vulkan_internal::i8_grid_none_eligible;
    bool     may_have_i8_grid_overflow = false;
    bool     has_actual_i8_overflow    = false;
    bool     w8a8_eligible             = false;
    bool     fp16_mma_safe             = false;
};

struct ftq_vulkan_moe_part {
    uint32_t          rows       = 0;
    uint32_t          cols       = 0;
    uint32_t          pr_max     = 0;
    uint32_t          pc_max     = 0;
    ftq_vulkan_buffer blob_buf{};
    // Host-visible-coherent array of GPU slot descriptors + W8A8/rot flags
    ftq_vulkan_internal::VulkanBuffer        slot_meta_buf;
    ftq_vulkan_internal::DeferredBufferNode *deferred_meta_node = nullptr;

    ~ftq_vulkan_moe_part() {
        delete deferred_meta_node;
        deferred_meta_node = nullptr;
    }
    std::unique_ptr<uint8_t[]>        slot_valid;
    std::unique_ptr<uint64_t[]>       slot_blob_offsets;
    std::unique_ptr<uint64_t[]>       slot_blob_bytes;
    uint64_t          shared_signs_in_off   = 0;
    uint64_t          shared_signs_in_bytes = 0;
    uint64_t          shared_signs_out_off  = 0;
    uint64_t          shared_signs_out_bytes = 0;
    bool              w8a8_eligible  = false;
    bool              shared_rot_in  = false;
    bool              shared_rot_out = false;
    bool              any_rot_in     = false;
    bool              any_rot_out    = false;
};

struct ftq_vulkan_moe_table {
    ftq_vulkan_ctx   *owner       = nullptr;
    uint32_t          n_parts     = 0;
    uint32_t          n_slots     = 0;
    uint32_t          table_flags = 0;
    std::atomic<uint64_t> generation{1};
    std::vector<std::unique_ptr<ftq_vulkan_moe_part>> parts;
};

struct ftq_vk_encoder {
    ftq_vulkan_ctx   *owner     = nullptr;
    VkCommandBuffer   cmd       = VK_NULL_HANDLE;
    bool              recording = false;

    // Optional caller-provided scratch buffer
    ftq_vulkan_buffer user_scratch{};
    VkDeviceSize      user_scratch_cursor = 0;
    bool              user_scratch_needs_barrier = false;

    // Internal scratch pool (kept alive until retire())
    std::vector<ftq_vulkan_internal::VulkanBuffer> used_scratches;
    std::vector<ftq_vulkan_internal::VulkanBuffer> free_scratches;

    // Pooled descriptor sets (fallback when VK_KHR_push_descriptor is unavailable)
    std::vector<VkDescriptorPool> used_pools;
    std::vector<VkDescriptorPool> free_pools;
    VkDescriptorPool              active_pool      = VK_NULL_HANDLE;
    uint32_t                      active_pool_sets = 0;
};

namespace ftq_vulkan_internal {

using ftq_vulkan_encoder = ftq_vk_encoder;

inline bool use_sg32_vk(const ftq_vulkan_ctx *ctx) {
    return ctx && ctx->sg32_verified;
}

inline bool use_sg32_vote_vk(const ftq_vulkan_ctx *ctx) {
    return ctx && ctx->sg32_verified && ctx->has_subgroup_vote;
}

ftq_status encoder_checkout_scratch(ftq_vulkan_encoder *enc, VkDeviceSize bytes, VkDeviceSize align,
                                    ftq_vulkan_buffer *out_buf);
void       encoder_compute_barrier(ftq_vulkan_encoder *enc);
ftq_status encoder_bind_and_dispatch(ftq_vulkan_encoder *enc,
                                     ShaderId shader, LayoutKind layout_kind,
                                     const uint32_t *spec_vals, uint32_t n_spec,
                                     const VkDescriptorBufferInfo *bindings, uint32_t n_bindings,
                                     const void *push_data, uint32_t push_bytes,
                                     uint32_t gx, uint32_t gy, uint32_t gz);

struct ResolvedVkBias {
    uint32_t          kind = FTQ_BIAS_NONE;
    ftq_vulkan_buffer buf{};
    uint64_t          row_stride_bytes = 0u;
    uint64_t          tok_stride_bytes = 0u;
    uint32_t          row_stride_elems = 0u;
    uint32_t          tok_stride_elems = 0u;
    uint64_t          span_bytes       = 0u;
};

ftq_status validate_vk_epilogue_header(const ftq_epilogue *ep, bool is_moe, bool allow_null_buf = false);
ftq_status validate_vk_bias_spec(
    const ftq_vulkan_ctx *ctx, uint32_t kind, ftq_vulkan_buffer buf,
    uint64_t row_stride, uint64_t tok_stride,
    uint32_t out_rows, uint32_t n_tokens, uint32_t top_k, uint32_t n_expert_entries,
    bool is_moe, ResolvedVkBias *out, bool allow_null_buf = false);
ftq_status encode_vk_copy_pad_2d(
    ftq_vulkan_encoder *enc, ftq_vulkan_buffer src, uint32_t src_stride_elems,
    ftq_vulkan_buffer dst, uint32_t dst_stride_elems,
    uint32_t copy_cols, uint32_t dst_cols, uint32_t n_rows,
    bool src_is_f16, bool dst_is_f16);
ftq_status encode_vk_epilogue_dispatch(
    ftq_vulkan_encoder *enc, const ftq_epilogue *ep,
    bool is_moe, uint32_t out_rows, uint32_t n_tokens, uint32_t top_k,
    uint32_t n_slots, uint32_t n_logical,
    ftq_vulkan_buffer y_up, uint32_t up_row_s, uint32_t up_tok_s, uint64_t up_span,
    ftq_vulkan_buffer y_gate, uint32_t gate_row_s, uint32_t gate_tok_s, uint64_t gate_span,
    const ResolvedVkBias &bias, const ResolvedVkBias &gbias,
    ftq_vulkan_buffer ids, uint32_t ids_slot_s, uint32_t ids_tok_s, uint64_t ids_span,
    ftq_vulkan_buffer e2s, uint64_t e2s_span, ftq_vulkan_buffer slot_meta,
    ftq_vulkan_buffer y_out, uint32_t out_row_s, uint32_t out_tok_s, uint64_t out_span);

// Context lifecycle (implemented in ftq_vulkan_context.cpp)
void       vulkan_ctx_destroy(void *impl);

// Encoder lifecycle & scratch helpers (internalized from ftq_vulkan_encoder.cpp)
ftq_status vk_encoder_create_impl(ftq_vulkan_ctx *ctx, ftq_vk_encoder **out_enc);
void       vk_encoder_destroy_impl(ftq_vk_encoder *enc);
ftq_status vk_encoder_begin_impl(ftq_vk_encoder *enc, VkCommandBuffer cmd_buf);
ftq_status vk_encoder_set_scratch_impl(ftq_vk_encoder *enc, ftq_vulkan_buffer scratch);
ftq_status vk_encoder_end_impl(ftq_vk_encoder *enc);
ftq_status vk_encoder_retire_impl(ftq_vk_encoder *enc);

ftq_status encode_vk_fwht128_batch(ftq_vulkan_encoder *enc,
                                   ftq_vulkan_buffer data,
                                   uint32_t batch, uint32_t padded_width,
                                   ftq_vulkan_buffer signs, int pre_sign,
                                   bool is_f16);

// Tensor / Weight vtable helpers (implemented in ftq_vulkan_tensor.cpp)
ftq_status vulkan_tensor_bind_impl(void *ctx_impl, const ftq_weight_bind_desc *desc,
                                   void **out_weight, ftq_weight_info *out_info);
void       vulkan_tensor_destroy_impl(void *ctx_impl, void *weight_impl);
void       fill_weight_info_vulkan(const ftq_vulkan_tensor *w, ftq_weight_info *out_info);

// MoE table vtable helpers (implemented in ftq_vulkan_moe.cpp)
ftq_status vulkan_moe_table_create_impl(void *ctx_impl, const ftq_moe_table_desc *desc,
                                        void **out_table, ftq_moe_table_info *out_info);
ftq_status vulkan_moe_table_get_info_impl(const void *ctx_impl, const void *table_impl,
                                          uint32_t part, ftq_moe_table_info *out_info);
void       vulkan_moe_table_destroy_impl(void *ctx_impl, void *table_impl);

// Shared check-and-run dispatchers (execute == false performs op_check only)
ftq_status vulkan_linear_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                       const ftq_vulkan_tensor *w,
                                       const ftq_linear_op *op, ftq_op_requirements *out_req,
                                       bool execute);
ftq_status vulkan_moe_routed_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                           ftq_projection proj,
                                           const ftq_moe_routed_op *op, ftq_op_requirements *out_req,
                                           bool execute);
ftq_status vulkan_get_rows_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                         const ftq_vulkan_tensor *w,
                                         const ftq_get_rows_op *op, ftq_op_requirements *out_req,
                                         bool execute);
ftq_status vulkan_decode_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                       const ftq_vulkan_tensor *w,
                                       const ftq_decode_op *op, ftq_op_requirements *out_req,
                                       bool execute);
ftq_status vulkan_fwht128_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                        const ftq_fwht128_op *op, ftq_op_requirements *out_req,
                                        bool execute);

// Inline helper to run a check_and_run callback against ftq_cmd (borrowed encoder or sync fallback)
template <typename OpFn>
inline ftq_status vulkan_run_cmd(ftq_vulkan_ctx *ctx, const ftq_cmd *cmd, OpFn &&fn) {
    if (!ctx || !cmd || cmd->backend != FTQ_BACKEND_VULKAN) return FTQ_ERROR_INVALID_ARG;
    if (cmd->flags != 0u || cmd->encoder != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (cmd->pfor != nullptr || cmd->pfor_ctx != nullptr || cmd->n_workers != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (cmd->scratch.handle == 0u && (cmd->scratch.offset != 0u || cmd->scratch.size != 0u)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    ftq_vulkan_buffer cmd_scratch = ftq_vulkan_buffer_null();
    if (cmd->scratch.handle != 0u) {
        if (cmd->scratch.size == 0u) return FTQ_ERROR_INVALID_ARG;
        cmd_scratch = vk_buf_from_ftq_buf(cmd->scratch);
        VkDeviceSize req_align = std::max<VkDeviceSize>(ctx->info.min_storage_buffer_offset_alignment, 16u);
        if ((cmd_scratch.offset % req_align) != 0u) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
    }
    if (cmd->stream != 0u) {
        ftq_vk_encoder *enc = reinterpret_cast<ftq_vk_encoder *>(static_cast<uintptr_t>(cmd->stream));
        if (!enc || enc->owner != ctx || !enc->recording) return FTQ_ERROR_INVALID_ARG;
        const ftq_vulkan_buffer prev_scratch = enc->user_scratch;
        const VkDeviceSize      prev_cursor  = enc->user_scratch_cursor;
        const bool              prev_barrier = enc->user_scratch_needs_barrier;
        if (cmd->scratch.handle != 0u) {
            enc->user_scratch = cmd_scratch;
            enc->user_scratch_cursor = 0u;
            enc->user_scratch_needs_barrier = true;
        }
        ftq_status st = fn(enc);
        if (cmd->scratch.handle != 0u) {
            enc->user_scratch = prev_scratch;
            enc->user_scratch_cursor = prev_cursor;
            enc->user_scratch_needs_barrier = prev_barrier || (prev_scratch.buffer != VK_NULL_HANDLE);
        }
        return st;
    }

    struct SyncWrap {
        OpFn *fn_ptr;
        ftq_vulkan_buffer scratch;
    } wrap{&fn, cmd_scratch};
    return run_sync_encode(
        ctx,
        [](ftq_vk_encoder *sync_enc, void *u) -> ftq_status {
            SyncWrap *w = static_cast<SyncWrap *>(u);
            if (w->scratch.buffer != VK_NULL_HANDLE) {
                FTQ_VK_RETURN_IF_ERR(vk_encoder_set_scratch_impl(sync_enc, w->scratch));
            }
            return (*w->fn_ptr)(sync_enc);
        },
        &wrap);
}

} // namespace ftq_vulkan_internal

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility pop
#endif

#endif /* FTQ_VULKAN_INTERNAL_HPP */
