// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — WebGPU Backend Interop Header (v2.0)
 */
#ifndef FTQ_WEBGPU_H
#define FTQ_WEBGPU_H

#include "ftq.h"
#include <webgpu/webgpu.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_WEBGPU_DLL)
#    define FTQ_WEBGPU_API __declspec(dllexport)
#  elif defined(FTQ_USING_WEBGPU_DLL)
#    define FTQ_WEBGPU_API __declspec(dllimport)
#  else
#    define FTQ_WEBGPU_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_WEBGPU_API __attribute__((visibility("default")))
#  else
#    define FTQ_WEBGPU_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FTQ_WEBGPU_BACKEND_ANY     0u
#define FTQ_WEBGPU_BACKEND_METAL   1u
#define FTQ_WEBGPU_BACKEND_VULKAN  2u
#define FTQ_WEBGPU_BACKEND_D3D12   3u

#define FTQ_WEBGPU_SEL_BACKEND        (1u << 0)
#define FTQ_WEBGPU_SEL_VENDOR         (1u << 1)
#define FTQ_WEBGPU_SEL_DEVICE         (1u << 2)
#define FTQ_WEBGPU_SEL_NAME           (1u << 3)
#define FTQ_WEBGPU_SEL_INDEX          (1u << 4)
#define FTQ_WEBGPU_SEL_REQUIRE_UNIQUE (1u << 5)

#define FTQ_WEBGPU_FEAT_SHADER_F16      (1u << 0)
#define FTQ_WEBGPU_FEAT_SUBGROUPS       (1u << 1)
#define FTQ_WEBGPU_FEAT_TIMESTAMP_QUERY (1u << 2)

typedef struct ftq_webgpu_adapter_desc {
    uint32_t    struct_size;
    uint32_t    flags;
    uint32_t    backend;
    uint32_t    vendor_id;
    uint32_t    device_id;
    uint32_t    adapter_index;
    uint64_t    reserved;
    const char *name_substring;
} ftq_webgpu_adapter_desc;

static inline void ftq_webgpu_adapter_desc_init(ftq_webgpu_adapter_desc *desc) {
    if (!desc) return;
    desc->struct_size = (uint32_t)sizeof(ftq_webgpu_adapter_desc);
    desc->flags = 0u;
    desc->backend = FTQ_WEBGPU_BACKEND_ANY;
    desc->vendor_id = 0u;
    desc->device_id = 0u;
    desc->adapter_index = 0u;
    desc->reserved = 0u;
    desc->name_substring = NULL;
}

FTQ_WEBGPU_API ftq_status ftq_ctx_create_webgpu(ftq_ctx **out_ctx);
FTQ_WEBGPU_API ftq_status ftq_ctx_create_webgpu_selected(const ftq_webgpu_adapter_desc *desc, ftq_ctx **out_ctx);
FTQ_WEBGPU_API ftq_status ftq_ctx_create_webgpu_with_device(WGPUInstance instance, WGPUDevice device,
                                                            WGPUQueue queue, ftq_ctx **out_ctx);
FTQ_WEBGPU_API WGPUDevice ftq_webgpu_device(const ftq_ctx *ctx);
FTQ_WEBGPU_API WGPUQueue  ftq_webgpu_queue(const ftq_ctx *ctx);
FTQ_WEBGPU_API uint32_t   ftq_webgpu_features(const ftq_ctx *ctx);

static inline ftq_buf ftq_buf_wgpu(WGPUBuffer buf, uint64_t offset, uint64_t size_bytes) {
    return ftq_buf_slice((uint64_t)(uintptr_t)buf, offset, size_bytes);
}

static inline ftq_cmd ftq_cmd_webgpu(WGPUCommandEncoder enc, ftq_buf scratch) {
    ftq_cmd c;
    ftq_cmd_init(&c, FTQ_BACKEND_WEBGPU);
    c.stream = (uint64_t)(uintptr_t)enc;
    c.scratch = scratch;
    return c;
}

#ifdef __cplusplus
}
#endif

#endif /* FTQ_WEBGPU_H */
