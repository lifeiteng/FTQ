// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Cross-Platform Vulkan Backend Interop Header (v2.0)
 */
#ifndef FTQ_VULKAN_H
#define FTQ_VULKAN_H

#include "ftq.h"
#include <vulkan/vulkan_core.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_VULKAN_DLL)
#    define FTQ_VULKAN_API __declspec(dllexport)
#  elif defined(FTQ_USING_VULKAN_DLL)
#    define FTQ_VULKAN_API __declspec(dllimport)
#  else
#    define FTQ_VULKAN_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_VULKAN_API __attribute__((visibility("default")))
#  else
#    define FTQ_VULKAN_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FTQ_VULKAN_ABI_VERSION      2u
#define FTQ_VULKAN_EXTERNAL_DEFAULT 0u

typedef struct ftq_vk_encoder ftq_vk_encoder;

typedef struct ftq_vulkan_features {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t shader_float16;
    uint32_t shader_int8;
    uint32_t storage_buffer_16bit;
    uint32_t storage_buffer_8bit;
    uint32_t subgroup_shuffle;
    uint32_t subgroup_arithmetic;
    uint32_t subgroup_size_control;
    uint32_t push_descriptor;
    uint32_t integer_dot_product;
    uint32_t cooperative_matrix;
    uint32_t vulkan_memory_model;
    uint32_t shader_int64;
    uint32_t reserved[4];
} ftq_vulkan_features;

static inline void ftq_vulkan_features_init(ftq_vulkan_features *f) {
    if (!f) return;
    uint8_t *p = (uint8_t *)f;
    for (size_t i = 0; i < sizeof(*f); ++i) p[i] = 0u;
    f->struct_size = (uint32_t)sizeof(*f);
    f->abi_version = FTQ_VULKAN_ABI_VERSION;
}

typedef struct ftq_vulkan_external_device_desc {
    uint32_t                  struct_size;
    uint32_t                  abi_version;
    VkInstance                instance;
    VkPhysicalDevice          physical_device;
    VkDevice                  device;
    VkQueue                   compute_queue;
    uint32_t                  queue_family_index;
    uint32_t                  flags;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    PFN_vkGetDeviceProcAddr   get_device_proc_addr;
    ftq_vulkan_features       enabled_features;
} ftq_vulkan_external_device_desc;

static inline void ftq_vulkan_external_device_desc_init(ftq_vulkan_external_device_desc *d) {
    if (!d) return;
    uint8_t *p = (uint8_t *)d;
    for (size_t i = 0; i < sizeof(*d); ++i) p[i] = 0u;
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = FTQ_VULKAN_ABI_VERSION;
    ftq_vulkan_features_init(&d->enabled_features);
}

typedef struct ftq_vulkan_device_info {
    uint32_t            struct_size;
    uint32_t            abi_version;
    char                device_name[256];
    uint8_t             device_uuid[16];
    uint32_t            vendor_id;
    uint32_t            device_id;
    uint32_t            api_version;
    uint32_t            driver_version;
    uint32_t            subgroup_size;
    uint32_t            max_compute_shared_memory_size;
    uint64_t            max_storage_buffer_range;
    uint64_t            min_storage_buffer_offset_alignment;
    uint32_t            max_push_constants_size;
    uint32_t            is_uma;
    uint32_t            is_external;
    ftq_vulkan_features active_features;
} ftq_vulkan_device_info;

static inline void ftq_vulkan_device_info_init(ftq_vulkan_device_info *info) {
    if (!info) return;
    uint8_t *p = (uint8_t *)info;
    for (size_t i = 0; i < sizeof(*info); ++i) p[i] = 0u;
    info->struct_size = (uint32_t)sizeof(*info);
    info->abi_version = FTQ_VULKAN_ABI_VERSION;
}

FTQ_VULKAN_API ftq_status ftq_ctx_create_vulkan(int device_index, ftq_ctx **out_ctx);
FTQ_VULKAN_API ftq_status ftq_ctx_create_vulkan_by_uuid(const uint8_t device_uuid[16], ftq_ctx **out_ctx);
FTQ_VULKAN_API ftq_status ftq_ctx_create_vulkan_with_device(const ftq_vulkan_external_device_desc *desc,
                                                            ftq_ctx **out_ctx);
FTQ_VULKAN_API ftq_status ftq_vulkan_get_device_info(const ftq_ctx *ctx, ftq_vulkan_device_info *out_info);

FTQ_VULKAN_API ftq_status ftq_vk_encoder_create(ftq_ctx *ctx, ftq_vk_encoder **out_enc);
FTQ_VULKAN_API void       ftq_vk_encoder_destroy(ftq_vk_encoder *enc);
FTQ_VULKAN_API ftq_status ftq_vk_encoder_begin(ftq_vk_encoder *enc, VkCommandBuffer cmd_buf);
FTQ_VULKAN_API ftq_status ftq_vk_encoder_set_scratch(ftq_vk_encoder *enc, ftq_buf scratch);
FTQ_VULKAN_API ftq_status ftq_vk_encoder_end(ftq_vk_encoder *enc);
FTQ_VULKAN_API ftq_status ftq_vk_encoder_retire(ftq_vk_encoder *enc);

static inline ftq_buf ftq_buf_vk(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size_bytes) {
    return ftq_buf_slice((uint64_t)buffer, (uint64_t)offset, (uint64_t)size_bytes);
}

static inline ftq_cmd ftq_cmd_vulkan(ftq_vk_encoder *enc, ftq_buf scratch) {
    ftq_cmd c;
    ftq_cmd_init(&c, FTQ_BACKEND_VULKAN);
    c.stream = (uint64_t)(uintptr_t)enc;
    c.scratch = scratch;
    return c;
}

#ifdef __cplusplus
}
#endif

#endif /* FTQ_VULKAN_H */
