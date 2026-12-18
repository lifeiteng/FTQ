// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — NVIDIA CUDA Backend Interop Header (v2.0)
 */
#ifndef FTQ_CUDA_H
#define FTQ_CUDA_H

#include "ftq.h"

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_CUDA_DLL)
#    define FTQ_CUDA_API __declspec(dllexport)
#  elif defined(FTQ_USING_CUDA_DLL)
#    define FTQ_CUDA_API __declspec(dllimport)
#  else
#    define FTQ_CUDA_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_CUDA_API __attribute__((visibility("default")))
#  else
#    define FTQ_CUDA_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Create a CUDA ftq_ctx bound to `device_id` (0 = default GPU). */
FTQ_CUDA_API ftq_status ftq_ctx_create_cuda(int device_id, ftq_ctx **out_ctx);

static inline ftq_cmd ftq_cmd_cuda(void *cuda_stream, ftq_buf scratch, uint32_t flags) {
    ftq_cmd c;
    ftq_cmd_init(&c, FTQ_BACKEND_CUDA);
    c.flags = flags;
    c.stream = (uint64_t)(uintptr_t)cuda_stream;
    c.scratch = scratch;
    return c;
}

#ifdef __cplusplus
}
#endif

#endif /* FTQ_CUDA_H */
