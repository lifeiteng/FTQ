// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Apple Metal Backend Interop Header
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

/* ftq_linear accepts FTQ_FLAG_ROW_TILE weights (F32 x/y, any batch, no epilogue). */
#define FTQ_METAL_HAS_ROW_TILE_LINEAR 1u

/* Create a Metal ftq_ctx (pass mtl_device == NULL for default system MTLDevice). */
FTQ_METAL_API ftq_status ftq_ctx_create_metal(void *mtl_device, ftq_ctx **out_ctx);
/* Borrow the underlying id<MTLDevice> (as void*) owned/retained by ctx (NULL if non-Metal ctx). */
FTQ_METAL_API void      *ftq_metal_device(const ftq_ctx *ctx);

/* Custom host deallocator callback invoked when Metal finishes releasing a no-copy buffer. */
typedef void (*ftq_metal_deallocator_fn)(void *ptr, uint64_t bytes, void *user);

/* Memory-map [file_offset, file_offset + length) of a read-only regular file (`length == 0` maps
 * through EOF) and wrap it zero-copy as a shared id<MTLBuffer> (+1 retained; release with
 * ftq_metal_buffer_release). Requires `file_offset` to be OS-page-aligned (e.g. 0 or a 16 KiB
 * Safetensors data section offset); rounds the Metal buffer span up to full VM pages internally
 * while writing the exact unpadded mapped byte count to `*out_mapped_bytes` (when non-NULL) and
 * unmapping automatically once all Metal and ftq_weight references are released. */
FTQ_METAL_API ftq_status ftq_metal_buffer_from_mmap_file(const ftq_ctx *ctx,
                                                         const char *path,
                                                         uint64_t file_offset,
                                                         uint64_t length,
                                                         void **out_mtl_buf,
                                                         uint64_t *out_mapped_bytes);

/* Wrap an existing OS-page-aligned host/mmap range [page_aligned_ptr, +page_aligned_bytes)
 * zero-copy as a shared id<MTLBuffer> (+1 retained; release with ftq_metal_buffer_release).
 * Both `page_aligned_ptr` and `page_aligned_bytes` (> 0) must be multiples of the OS VM page size.
 * Optional `deallocator` is invoked only after a successful return, when Metal releases the buffer. */
FTQ_METAL_API ftq_status ftq_metal_buffer_from_host_nocopy(const ftq_ctx *ctx,
                                                           void *page_aligned_ptr,
                                                           uint64_t page_aligned_bytes,
                                                           ftq_metal_deallocator_fn deallocator,
                                                           void *user,
                                                           void **out_mtl_buf);

/* Release a +1 retained id<MTLBuffer> returned by ftq_metal_buffer_from_* (NULL-safe). */
FTQ_METAL_API void       ftq_metal_buffer_release(void *mtl_buf);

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
