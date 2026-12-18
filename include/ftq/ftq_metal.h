// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Apple Metal Backend Interop Header (v2.0)
 */
#ifndef FTQ_METAL_H
#define FTQ_METAL_H

#include "ftq.h"

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_METAL_DLL)
#    define FTQ_METAL_API __declspec(dllexport)
#  elif defined(FTQ_USING_METAL_DLL)
#    define FTQ_METAL_API __declspec(dllimport)
#  else
#    define FTQ_METAL_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_METAL_API __attribute__((visibility("default")))
#  else
#    define FTQ_METAL_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Create a Metal ftq_ctx (pass mtl_device == NULL for default system MTLDevice). */
FTQ_METAL_API ftq_status ftq_ctx_create_metal(void *mtl_device, ftq_ctx **out_ctx);
/* Borrow the underlying id<MTLDevice> (as void*) owned/retained by ctx (NULL if non-Metal ctx). */
FTQ_METAL_API void      *ftq_metal_device(const ftq_ctx *ctx);

static inline ftq_buf ftq_buf_mtl(void *mtl_buf, uint64_t offset, uint64_t size_bytes) {
    return ftq_buf_slice((uint64_t)(uintptr_t)mtl_buf, offset, size_bytes);
}

static inline ftq_cmd ftq_cmd_metal(void *mtl_cmd_buf, void *mtl_compute_encoder,
                                    ftq_buf scratch, uint32_t flags) {
    ftq_cmd c;
    ftq_cmd_init(&c, FTQ_BACKEND_METAL);
    c.flags = flags;
    c.stream = (uint64_t)(uintptr_t)mtl_cmd_buf;
    c.encoder = (uint64_t)(uintptr_t)mtl_compute_encoder;
    c.scratch = scratch;
    return c;
}

#ifdef __cplusplus
}
#endif

#endif /* FTQ_METAL_H */
