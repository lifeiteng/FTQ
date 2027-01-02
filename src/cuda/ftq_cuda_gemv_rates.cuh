// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include "ftq_cuda_internal.cuh"

namespace ftq_cuda_internal {

// Opt in only for measured dense and routed FP16 and W8A8 paths. Other kernels
// multiply each rate by several split, epilogue and batch configurations.
template<int Q3>
using HalfGemvRate = RateTag<(Q3 < 24 ? 2 * Q3 : 32 + 2 * (Q3 % 8)),
                            (Q3 < 24 ? 0 : Q3 / 8 - 2)>;

template<int... I>
auto half_gemv_rates(std::integer_sequence<int, I...>)
    -> RateList<HalfGemvRate<FTQ_RATE_Q3_MIN + I>...>;

using HalfGemvRates = decltype(half_gemv_rates(
    std::make_integer_sequence<int, FTQ_RATE_Q3_MAX - FTQ_RATE_Q3_MIN + 1>{}));

} // namespace ftq_cuda_internal
