// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once
#include "ftq_cuda_internal.cuh"

namespace ftq_cuda_internal {

// Called only after the W8A8 grid and actual overflow checks, for direct FP16 output.
bool use_long_prefill(const cudaDeviceProp &prop, Weights w, unsigned rows, unsigned k,
                             unsigned batch, const int8_t *x);

ftq_status launch_long_prefill(Weights w, unsigned rows, unsigned batch, const int8_t *x,
                               const float *xs, uint16_t *y, ptrdiff_t ld, cudaStream_t stream);

} // namespace ftq_cuda_internal
