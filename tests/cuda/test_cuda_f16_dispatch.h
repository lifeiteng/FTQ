// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include <initializer_list>

#include "../../src/cuda/ftq_cuda_f16_dispatch.h"

namespace ftq_cuda_test {

constexpr bool f16_dispatch_boundary() {
    using ftq_cuda_internal::prefer_generic_dual_fwht_f16;
    constexpr int l2 = 72 * 1024 * 1024;
    ftq_format fmt{};
    fmt.rows = 4096;
    fmt.cols = 2560;
    fmt.flags = FTQ_FLAG_ROT_BOTH_128;
    fmt.lut_kind = FTQ_LUT_INT8_1024;
    fmt.rate_q3 = 24;
    if (prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 64) ||
        !prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 65) ||
        !prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128) ||
        prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 129) ||
        prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 512)) {
        return false;
    }
    fmt.rate_q3 = 32;
    if (!prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128) ||
        prefer_generic_dual_fwht_f16(12, 0, 128, l2, fmt, 128) ||
        prefer_generic_dual_fwht_f16(8, 9, 126, l2, fmt, 128) ||
        prefer_generic_dual_fwht_f16(8, 9, 128, l2 / 2, fmt, 128)) {
        return false;
    }
    fmt.cols = 4096;
    if (prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    fmt.cols = 2560;
    fmt.rows = 1024;
    if (prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    fmt.rows = 4096;
    fmt.rate_q3 = 25;
    if (prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    fmt.rate_q3 = 32;
    fmt.lut_kind = FTQ_LUT_FP16_1024;
    if (!prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    fmt.rate_q3 = 24;
    if (!prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 65)) return false;
    fmt.lut_kind = FTQ_LUT_E2M1_1024;
    if (!prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 65)) return false;
    fmt.rate_q3 = 32;
    if (!prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    fmt.lut_kind = FTQ_LUT_FP16_512;
    if (prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    fmt.lut_kind = FTQ_LUT_INT8_1024;
    for (const auto flag : {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, 0u,
                           FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_VAR_RATE,
                           FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_CUSTOM_LUT}) {
        fmt.flags = flag;
        if (prefer_generic_dual_fwht_f16(8, 9, 128, l2, fmt, 128)) return false;
    }
    return true;
}

static_assert(f16_dispatch_boundary());

constexpr bool splitk_boundary() {
    ftq_format fmt{};
    fmt.flags = FTQ_FLAG_ROT_BOTH_128;
    constexpr int l2 = 72 << 20;
    auto splits = [&](unsigned m) {
        return ftq_cuda_internal::dual_fwht_splits(8, 9, 128, l2, fmt, m);
    };
    struct Shape { unsigned rows, cols; };
    for (auto shape : {Shape{4096, 2560}, Shape{1024, 2560}, Shape{9728, 2560},
                       Shape{2560, 4096}, Shape{2560, 9728}}) {
        fmt.rows = shape.rows;
        fmt.cols = shape.cols;
        for (auto lut : {FTQ_LUT_INT8_1024, FTQ_LUT_FP16_1024, FTQ_LUT_E2M1_1024}) {
            fmt.lut_kind = lut;
            for (unsigned rate = 8; rate <= 64; ++rate) {
                fmt.rate_q3 = rate;
                for (unsigned m : {1u, 15u, 16u, 32u, 63u, 64u, 65u, 96u, 127u, 128u, 129u, 256u, 512u, 513u}) {
                    const bool enabled = (rate == 24 || rate == 32) && m >= 16 && m <= 512;
                    const auto count = splits(m);
                    if ((count != 0) != enabled || (count && shape.cols % (16 * count))) return false;
                }
            }
        }
    }
    fmt.rate_q3 = 24;
    using ftq_cuda_internal::dual_fwht_splits;
    if (dual_fwht_splits(12, 0, 128, l2, fmt, 128) ||
        dual_fwht_splits(8, 9, 126, l2, fmt, 128) ||
        dual_fwht_splits(8, 9, 128, l2 / 2, fmt, 128)) return false;
    fmt.cols = 2560;
    if (splits(128)) return false;
    fmt.cols = 4096;
    fmt.lut_kind = FTQ_LUT_FP16_512;
    if (splits(128)) return false;
    fmt.lut_kind = FTQ_LUT_FP16_1024;
    for (auto flag : {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, 0u,
                      FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_VAR_RATE,
                      FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_CUSTOM_LUT}) {
        fmt.flags = flag;
        if (splits(128)) return false;
    }
    return true;
}
static_assert(splitk_boundary());

constexpr bool blackwell_splitk_boundary() {
    using ftq_cuda_internal::dual_fwht_splits;
    constexpr int l2 = 128 << 20;
    ftq_format fmt{};
    fmt.flags = FTQ_FLAG_ROT_BOTH_128;
    fmt.lut_kind = FTQ_LUT_INT8_1024;
    fmt.rows = 4096;
    fmt.cols = 2560;
    for (auto lk : {FTQ_LUT_INT8_1024, FTQ_LUT_E2M1_1024}) {
        fmt.lut_kind = lk;
        for (unsigned rate = 8; rate <= 64; ++rate) {
            fmt.rate_q3 = rate;
            for (unsigned m : {1u, 15u, 16u, 64u, 128u, 512u, 513u}) {
                const bool expected = (rate == 24 || rate == 32) && m >= 16 && m <= 512;
                if (bool(dual_fwht_splits(12, 0, 188, l2, fmt, m)) != expected) return false;
            }
        }
    }
    fmt.rate_q3 = 32;
    if (dual_fwht_splits(12, 0, 170, l2, fmt, 128) ||
        dual_fwht_splits(12, 0, 188, l2 / 2, fmt, 128) ||
        dual_fwht_splits(12, 1, 188, l2, fmt, 128) ||
        ftq_cuda_internal::prefer_generic_dual_fwht_f16(12, 0, 188, l2, fmt, 128)) return false;
    fmt.flags |= FTQ_FLAG_VAR_RATE;
    return !dual_fwht_splits(12, 0, 188, l2, fmt, 128);
}
static_assert(blackwell_splitk_boundary());

constexpr bool plain_splitk_boundary() {
    using ftq_cuda_internal::plain_f16_splits;
    constexpr int l2 = 72 << 20;
    ftq_format fmt{};
    fmt.lut_kind = FTQ_LUT_FP16_1024;
    auto splits = [&](unsigned m) { return plain_f16_splits(8, 9, 128, l2, fmt, m); };
    auto planes = [&]() { return ftq_cuda_internal::plain_gemv_planes(8, 9, 128, l2, fmt); };
    // Forced prefill at M=1 must not consume a GEMV plane count as an MMA layout.
    fmt.rows = 9728;
    fmt.cols = 2560;
    fmt.rate_q3 = 24;
    if (splits(1) || planes() != 8) return false;
    struct Shape { unsigned rows, cols; };
    for (auto lk : {FTQ_LUT_FP16_1024, FTQ_LUT_E2M1_1024}) {
        fmt.lut_kind = lk;
        for (auto shape : {Shape{9728, 2560}, Shape{2560, 4096}, Shape{2560, 9728}}) {
            fmt.rows = shape.rows;
            fmt.cols = shape.cols;
            for (auto flag : {0u, FTQ_FLAG_CUSTOM_LUT}) {
                fmt.flags = flag;
                for (unsigned rate = 8; rate <= 64; ++rate) {
                    fmt.rate_q3 = rate;
                    for (unsigned m : {1u, 16u, 63u, 64u, 65u, 127u, 128u, 129u}) {
                        const bool enabled = (rate == 24 || rate == 32) && (m == 1 || m == 64 || m == 128);
                        const auto count = m == 1 ? planes() : splits(m);
                        if ((count != 0) != enabled || (count && shape.cols % (16 * count))) return false;
                    }
                }
            }
        }
    }
    fmt.rate_q3 = 24;
    for (auto flag : {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128,
                      FTQ_FLAG_VAR_RATE, FTQ_FLAG_ROW_TILE, FTQ_FLAG_CUSTOM_LUT | FTQ_FLAG_VAR_RATE}) {
        fmt.flags = flag;
        if (planes() || splits(64)) return false;
    }
    fmt.flags = 0;
    if (plain_f16_splits(12, 0, 128, l2, fmt, 64) != 0 || ftq_cuda_internal::plain_gemv_planes(8, 9, 126, l2, fmt) != 0 ||
        plain_f16_splits(8, 9, 128, l2 / 2, fmt, 128) != 0) return false;
    fmt.lut_kind = FTQ_LUT_FP16_512;
    if (planes() || splits(128)) return false;
    fmt.lut_kind = FTQ_LUT_FP16_1024;
    fmt.cols = 2560;
    return !splits(64) && !planes();
}
static_assert(plain_splitk_boundary());

}  // namespace ftq_cuda_test
