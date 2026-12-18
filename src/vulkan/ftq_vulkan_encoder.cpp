// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

using namespace ftq_vulkan_internal;

namespace ftq_vulkan_internal {

namespace {
constexpr uint32_t kSetsPerPool = 256u;

ftq_status alloc_desc_set(ftq_vulkan_encoder *enc, LayoutKind kind, VkDescriptorSet *out_set) {
    ftq_vulkan_ctx *ctx = enc->owner;
    VkDescriptorSetLayout dsl = (kind == LayoutKind::Core8) ? ctx->dsl_core8 : ctx->dsl_ext12;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (enc->active_pool == VK_NULL_HANDLE || enc->active_pool_sets >= kSetsPerPool) {
            if (!enc->free_pools.empty()) {
                enc->active_pool = enc->free_pools.back();
                enc->free_pools.pop_back();
            } else {
                VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * 12u};
                VkDescriptorPoolCreateInfo pci{};
                pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                pci.maxSets = kSetsPerPool;
                pci.poolSizeCount = 1u;
                pci.pPoolSizes = &psz;
                if (ctx->vk.vkCreateDescriptorPool(ctx->device, &pci, nullptr, &enc->active_pool) != VK_SUCCESS) {
                    return FTQ_ERROR_OUT_OF_MEMORY;
                }
            }
            enc->used_pools.push_back(enc->active_pool);
            enc->active_pool_sets = 0u;
        }
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = enc->active_pool;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts = &dsl;
        VkResult r = ctx->vk.vkAllocateDescriptorSets(ctx->device, &ai, out_set);
        if (r == VK_SUCCESS) {
            ++enc->active_pool_sets;
            return FTQ_OK;
        }
        enc->active_pool_sets = kSetsPerPool;
    }
    return FTQ_ERROR_BACKEND;
}
} // namespace

ftq_status encoder_checkout_scratch(ftq_vulkan_encoder *enc, VkDeviceSize bytes, VkDeviceSize align,
                                    ftq_vulkan_buffer *out_buf) {
    if (!enc || !out_buf || bytes == 0u) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;
    VkDeviceSize eff_align = std::max<VkDeviceSize>(
        std::max<VkDeviceSize>(align, ctx->info.min_storage_buffer_offset_alignment), 16u);

    if (enc->user_scratch.buffer != VK_NULL_HANDLE) {
        VkDeviceSize base = (enc->user_scratch_cursor + eff_align - 1u) & ~(eff_align - 1u);
        if (base <= enc->user_scratch.size && bytes <= enc->user_scratch.size - base) {
            if (enc->user_scratch_needs_barrier) {
                VkMemoryBarrier mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                mb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                ctx->vk.vkCmdPipelineBarrier(
                    enc->cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
                enc->user_scratch_needs_barrier = false;
            }
            out_buf->buffer = enc->user_scratch.buffer;
            out_buf->offset = enc->user_scratch.offset + base;
            out_buf->size = bytes;
            enc->user_scratch_cursor = base + bytes;
            return FTQ_OK;
        }
    }

    // Search reusable pool
    size_t best_idx = enc->free_scratches.size();
    VkDeviceSize best_sz = UINT64_MAX;
    for (size_t i = 0; i < enc->free_scratches.size(); ++i) {
        VkDeviceSize sz = enc->free_scratches[i].size;
        if (sz >= bytes && sz <= bytes * 2u && sz < best_sz) {
            best_sz = sz;
            best_idx = i;
        }
    }
    if (best_idx < enc->free_scratches.size()) {
        VulkanBuffer buf = std::move(enc->free_scratches[best_idx]);
        enc->free_scratches.erase(enc->free_scratches.begin() + static_cast<ptrdiff_t>(best_idx));
        out_buf->buffer = buf.buffer;
        out_buf->offset = 0u;
        out_buf->size = bytes;
        enc->used_scratches.push_back(std::move(buf));
        return FTQ_OK;
    }

    VulkanBuffer buf;
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        0u, false, buf));
    out_buf->buffer = buf.buffer;
    out_buf->offset = 0u;
    out_buf->size = bytes;
    enc->used_scratches.push_back(std::move(buf));
    return FTQ_OK;
}

void encoder_compute_barrier(ftq_vulkan_encoder *enc) {
    if (!enc || enc->cmd == VK_NULL_HANDLE) return;
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    enc->owner->vk.vkCmdPipelineBarrier(
        enc->cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

ftq_status encoder_bind_and_dispatch(ftq_vulkan_encoder *enc,
                                     ShaderId shader, LayoutKind layout_kind,
                                     const uint32_t *spec_vals, uint32_t n_spec,
                                     const VkDescriptorBufferInfo *bindings, uint32_t n_bindings,
                                     const void *push_data, uint32_t push_bytes,
                                     uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!enc || !enc->recording || enc->cmd == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
    if (gx == 0u || gy == 0u || gz == 0u) return FTQ_ERROR_INVALID_ARG;
    const uint32_t max_binds = (layout_kind == LayoutKind::Core8) ? 8u : 12u;
    if (n_bindings > max_binds || (n_bindings > 0u && !bindings)) return FTQ_ERROR_INVALID_ARG;
    if (push_bytes > 128u || (push_bytes & 3u) != 0u || (push_bytes > 0u && !push_data)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    ftq_vulkan_ctx *ctx = enc->owner;
    if (gx > ctx->max_workgroup_count[0] ||
        gy > ctx->max_workgroup_count[1] ||
        gz > ctx->max_workgroup_count[2]) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    PipelineBundle pb;
    FTQ_VK_RETURN_IF_ERR(get_pipeline(ctx, shader, layout_kind, spec_vals, n_spec, &pb));

    ctx->vk.vkCmdBindPipeline(enc->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pb.pipeline);

    if (n_bindings > 0u) {
        VkWriteDescriptorSet writes[12]{};
        for (uint32_t i = 0; i < n_bindings; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1u;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bindings[i];
        }
        if (ctx->info.active_features.push_descriptor != 0u && ctx->vk.vkCmdPushDescriptorSetKHR) {
            ctx->vk.vkCmdPushDescriptorSetKHR(
                enc->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pb.layout, 0u, n_bindings, writes);
        } else {
            VkDescriptorSet dset = VK_NULL_HANDLE;
            FTQ_VK_RETURN_IF_ERR(alloc_desc_set(enc, layout_kind, &dset));
            for (uint32_t i = 0; i < n_bindings; ++i) writes[i].dstSet = dset;
            ctx->vk.vkUpdateDescriptorSets(ctx->device, n_bindings, writes, 0u, nullptr);
            ctx->vk.vkCmdBindDescriptorSets(
                enc->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pb.layout, 0u, 1u, &dset, 0u, nullptr);
        }
    }

    if (push_data && push_bytes > 0u) {
        ctx->vk.vkCmdPushConstants(enc->cmd, pb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, push_bytes, push_data);
    }
    ctx->vk.vkCmdDispatch(enc->cmd, gx, gy, gz);
    return FTQ_OK;
}

ftq_status vk_encoder_create_impl(ftq_vulkan_ctx *ctx, ftq_vk_encoder **out_enc) {
    if (!ctx || !out_enc) return FTQ_ERROR_INVALID_ARG;
    *out_enc = nullptr;
    ftq_vk_encoder *enc = new (std::nothrow) ftq_vk_encoder();
    if (!enc) return FTQ_ERROR_OUT_OF_MEMORY;
    enc->owner = ctx;
    *out_enc = enc;
    return FTQ_OK;
}

void vk_encoder_destroy_impl(ftq_vk_encoder *enc) {
    if (!enc) return;
    ftq_vulkan_ctx *ctx = enc->owner;
    enc->used_scratches.clear();
    enc->free_scratches.clear();
    if (ctx && ctx->device != VK_NULL_HANDLE) {
        for (VkDescriptorPool p : enc->used_pools) {
            if (p != VK_NULL_HANDLE) ctx->vk.vkDestroyDescriptorPool(ctx->device, p, nullptr);
        }
        for (VkDescriptorPool p : enc->free_pools) {
            if (p != VK_NULL_HANDLE) ctx->vk.vkDestroyDescriptorPool(ctx->device, p, nullptr);
        }
    }
    delete enc;
}

ftq_status vk_encoder_begin_impl(ftq_vk_encoder *enc, VkCommandBuffer cmd_buf) {
    if (!enc || cmd_buf == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
    if (enc->recording) return FTQ_ERROR_INVALID_ARG;
    enc->cmd = cmd_buf;
    enc->recording = true;
    enc->user_scratch = ftq_vulkan_buffer_null();
    enc->user_scratch_cursor = 0u;
    enc->user_scratch_needs_barrier = false;
    return FTQ_OK;
}

ftq_status vk_encoder_set_scratch_impl(ftq_vk_encoder *enc, ftq_vulkan_buffer scratch) {
    if (!enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    if (scratch.buffer == VK_NULL_HANDLE) {
        if (scratch.offset != 0u || scratch.size != 0u) return FTQ_ERROR_INVALID_ARG;
        enc->user_scratch = scratch;
        enc->user_scratch_cursor = 0u;
        enc->user_scratch_needs_barrier = false;
        return FTQ_OK;
    }
    if (scratch.size == 0u) return FTQ_ERROR_INVALID_ARG;
    VkDeviceSize req_align = std::max<VkDeviceSize>(enc->owner->info.min_storage_buffer_offset_alignment, 16u);
    if ((scratch.offset % req_align) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    enc->user_scratch = scratch;
    enc->user_scratch_cursor = 0u;
    enc->user_scratch_needs_barrier = true;
    return FTQ_OK;
}

ftq_status vk_encoder_end_impl(ftq_vk_encoder *enc) {
    if (!enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    enc->cmd = VK_NULL_HANDLE;
    enc->recording = false;
    return FTQ_OK;
}

ftq_status vk_encoder_retire_impl(ftq_vk_encoder *enc) {
    if (!enc) return FTQ_ERROR_INVALID_ARG;
    if (enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;

    for (auto &b : enc->used_scratches) {
        if (enc->free_scratches.size() < 32u) {
            enc->free_scratches.push_back(std::move(b));
        }
    }
    enc->used_scratches.clear();

    for (VkDescriptorPool p : enc->used_pools) {
        if (p != VK_NULL_HANDLE) {
            ctx->vk.vkResetDescriptorPool(ctx->device, p, 0u);
            enc->free_pools.push_back(p);
        }
    }
    enc->used_pools.clear();
    enc->active_pool = VK_NULL_HANDLE;
    enc->active_pool_sets = 0u;
    enc->user_scratch = ftq_vulkan_buffer_null();
    enc->user_scratch_cursor = 0u;
    enc->user_scratch_needs_barrier = false;
    return FTQ_OK;
}

} // namespace ftq_vulkan_internal

extern "C" {

FTQ_VULKAN_API ftq_status ftq_vk_encoder_create(ftq_ctx *ctx, ftq_vk_encoder **out_enc) {
    if (out_enc) *out_enc = nullptr;
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || !ctx->vtbl || ctx->backend != FTQ_BACKEND_VULKAN || !ctx->impl || !out_enc) {
        return FTQ_ERROR_INVALID_ARG;
    }
    return vk_encoder_create_impl(static_cast<ftq_vulkan_ctx *>(ctx->impl), out_enc);
}

FTQ_VULKAN_API void ftq_vk_encoder_destroy(ftq_vk_encoder *enc) {
    vk_encoder_destroy_impl(enc);
}

FTQ_VULKAN_API ftq_status ftq_vk_encoder_begin(ftq_vk_encoder *enc, VkCommandBuffer cmd_buf) {
    return vk_encoder_begin_impl(enc, cmd_buf);
}

FTQ_VULKAN_API ftq_status ftq_vk_encoder_set_scratch(ftq_vk_encoder *enc, ftq_buf scratch) {
    if (scratch.handle == 0u) {
        if (scratch.offset != 0u || scratch.size != 0u) return FTQ_ERROR_INVALID_ARG;
        return vk_encoder_set_scratch_impl(enc, ftq_vulkan_buffer_null());
    }
    if (scratch.size == 0u) return FTQ_ERROR_INVALID_ARG;
    return vk_encoder_set_scratch_impl(enc, vk_buf_from_ftq_buf(scratch));
}

FTQ_VULKAN_API ftq_status ftq_vk_encoder_end(ftq_vk_encoder *enc) {
    return vk_encoder_end_impl(enc);
}

FTQ_VULKAN_API ftq_status ftq_vk_encoder_retire(ftq_vk_encoder *enc) {
    return vk_encoder_retire_impl(enc);
}

} // extern "C"
