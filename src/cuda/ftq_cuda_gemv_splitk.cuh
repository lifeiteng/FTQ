// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include "ftq_cuda_f16_dispatch.h"
#include "ftq_cuda_internal.cuh"

namespace ftq_cuda_internal {

// The partial planes are in the same order as the unsplit GEMV's warps.
// Each plane holds one FP32 value per output row.
inline size_t gemv_splitk_bytes(const ::ftq_cuda_ctx *ctx, const ftq_format &fmt) {
    const auto planes = plain_gemv_planes(ctx->prop.major, ctx->prop.minor, ctx->sm_count,
                                         ctx->prop.l2CacheSize, fmt);
    if (planes) return size_t(fmt.rows) * planes * sizeof(float);
    if (!supports_dual_fwht_splitk(ctx->prop.major, ctx->prop.minor, ctx->sm_count, ctx->prop.l2CacheSize, fmt))
        return 0;
    if (fmt.cols == 2560 && (fmt.rows == 1024 || fmt.rows == 4096 || fmt.rows == 9728))
        return size_t(fmt.rows) * (fmt.rows == 9728 ? 8 : 16) * sizeof(float);
    if (fmt.rows == 2560 && (fmt.cols == 4096 || fmt.cols == 9728))
        return size_t(fmt.rows) * 16 * sizeof(float);
    return 0;
}

ftq_status launch_gemv_splitk(const ::ftq_cuda_tensor *w, const uint16_t *x, uint16_t *y,
                             float *partials, cudaStream_t stream);

} // namespace ftq_cuda_internal
