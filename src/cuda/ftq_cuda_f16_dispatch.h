// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#pragma once

#include <ftq/ftq_format.h>
#include <type_traits>

namespace ftq_cuda_internal {

constexpr bool supports_dual_fwht_splitk(
    int major, int minor, unsigned sm_count, int l2_bytes, const ftq_format &fmt) {
    const bool lut1024 = fmt.lut_kind == FTQ_LUT_INT8_1024 || fmt.lut_kind == FTQ_LUT_FP16_1024 ||
                         fmt.lut_kind == FTQ_LUT_E2M1_1024;
    const bool ada = major == 8 && minor == 9 && sm_count == 128u && l2_bytes == (72 << 20);
    const bool blackwell = major == 12 && minor == 0 && sm_count == 188u && l2_bytes == (128 << 20);
    return (ada || blackwell) &&
           fmt.flags == FTQ_FLAG_ROT_BOTH_128 && lut1024 &&
           (fmt.rate_q3 == 24u || fmt.rate_q3 == 32u);
}

constexpr bool prefer_generic_dual_fwht_f16(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    return major == 8 && batch > 64u && batch <= 128u && fmt.rows == 4096u && fmt.cols == 2560u &&
           supports_dual_fwht_splitk(major, minor, sm_count, l2_bytes, fmt);
}

template<unsigned K, unsigned S, unsigned BM, unsigned W>
struct FwhtTile {
    static_assert(K % (16 * S) == 0 && K % 512 == 0 && BM % 8 == 0);
    static constexpr unsigned splits = S, count = K / (16 * S), tile = BM, warps = W;
};

// Share the measured layout between scratch sizing and kernel instantiation.
// Narrow projections need more independent slices. Larger M supplies its own
// parallelism and benefits from fewer partial writes and more weight reuse.
template<class Visitor>
constexpr auto visit_fwht_tile(unsigned rows, unsigned cols, unsigned m, Visitor visit) {
    if (cols == 2560 && rows == 4096) {
        if (m <= 16) return visit(FwhtTile<2560, 8, 16, 8>{});
        if (m <= 32) return visit(FwhtTile<2560, 8, 32, 8>{});
        if (m <= 48) return visit(FwhtTile<2560, 4, 48, 8>{});
        if (m <= 64) return visit(FwhtTile<2560, 4, 64, 8>{});
        if (m <= 96) return visit(FwhtTile<2560, 4, 48, 8>{});
        if (m <= 192) return visit(FwhtTile<2560, 4, 64, 8>{});
        if (m <= 384) return visit(FwhtTile<2560, 2, 128, 8>{});
        return visit(FwhtTile<2560, 1, 128, 8>{});
    }
    if (cols == 2560 && rows == 1024) {
        if (m <= 64) return visit(FwhtTile<2560, 16, 32, 8>{});
        if (m <= 128) return visit(FwhtTile<2560, 16, 128, 8>{});
        if (m <= 384) return visit(FwhtTile<2560, 8, 128, 8>{});
        return visit(FwhtTile<2560, 4, 128, 8>{});
    }
    if (cols == 2560 && rows == 9728) {
        if (m <= 16) return visit(FwhtTile<2560, 10, 16, 8>{});
        if (m <= 32) return visit(FwhtTile<2560, 5, 32, 8>{});
        if (m <= 48) return visit(FwhtTile<2560, 5, 48, 8>{});
        if (m <= 64) return visit(FwhtTile<2560, 5, 64, 8>{});
        if (m <= 96 || (m > 128 && m <= 192)) return visit(FwhtTile<2560, 4, 96, 4>{});
        if (m <= 128) return visit(FwhtTile<2560, 5, 128, 4>{});
        return visit(FwhtTile<2560, 2, 128, 4>{});
    }
    if (rows == 2560 && cols == 4096) {
        if (m <= 16) return visit(FwhtTile<4096, 16, 16, 4>{});
        if (m <= 32) return visit(FwhtTile<4096, 16, 32, 4>{});
        if (m <= 48) return visit(FwhtTile<4096, 16, 48, 4>{});
        if (m <= 64) return visit(FwhtTile<4096, 8, 32, 4>{});
        if (m <= 96) return visit(FwhtTile<4096, 8, 48, 4>{});
        if (m <= 128) return visit(FwhtTile<4096, 8, 64, 4>{});
        if (m <= 192) return visit(FwhtTile<4096, 4, 48, 4>{});
        if (m <= 256) return visit(FwhtTile<4096, 8, 128, 4>{});
        if (m <= 384) return visit(FwhtTile<4096, 4, 48, 8>{});
        return visit(FwhtTile<4096, 4, 128, 4>{});
    }
    if (rows == 2560 && cols == 9728) {
        if (m <= 16) return visit(FwhtTile<9728, 19, 16, 8>{});
        if (m <= 32) return visit(FwhtTile<9728, 19, 32, 8>{});
        if (m <= 48) return visit(FwhtTile<9728, 19, 48, 8>{});
        if (m <= 64) return visit(FwhtTile<9728, 19, 64, 8>{});
        if (m <= 96) return visit(FwhtTile<9728, 8, 48, 4>{});
        if (m <= 128) return visit(FwhtTile<9728, 16, 128, 4>{});
        if (m <= 192) return visit(FwhtTile<9728, 8, 48, 8>{});
        if (m <= 256) return visit(FwhtTile<9728, 8, 128, 4>{});
        if (m <= 384) return visit(FwhtTile<9728, 4, 48, 8>{});
        return visit(FwhtTile<9728, 4, 128, 4>{});
    }
    return visit(nullptr);
}

// Zero selects the original unpacked path. One still uses the packed layout.
constexpr unsigned dual_fwht_splits(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    if (batch < 16 || batch > 512 || !supports_dual_fwht_splitk(major, minor, sm_count, l2_bytes, fmt)) return 0;
    return visit_fwht_tile(fmt.rows, fmt.cols, batch, [](auto layout) {
        if constexpr (std::is_same_v<decltype(layout), std::nullptr_t>) return 0u;
        else return layout.splits;
    });
}

// No-rotation kernels consume the same MMA fragments, but pack the input
// without a transform and reduce directly to half. Only admit measured shapes.
constexpr unsigned plain_gemv_planes(
    int major, int minor, unsigned sm_count, int l2_bytes, const ftq_format &fmt) {
    const bool plain_lut = fmt.lut_kind == FTQ_LUT_FP16_1024 || fmt.lut_kind == FTQ_LUT_E2M1_1024;
    if (major != 8 || minor != 9 || sm_count != 128 || l2_bytes != 72 * 1024 * 1024 ||
        !plain_lut || (fmt.flags & ~FTQ_FLAG_CUSTOM_LUT) ||
        (fmt.rate_q3 != 24 && fmt.rate_q3 != 32)) return 0;
    const bool wide = fmt.cols == 2560 && fmt.rows == 9728;
    if (!wide && !(fmt.rows == 2560 && (fmt.cols == 4096 || fmt.cols == 9728))) return 0;
    return wide ? 8 : 16;
}

constexpr unsigned plain_f16_splits(
    int major, int minor, unsigned sm_count, int l2_bytes,
    const ftq_format &fmt, uint32_t batch) {
    if ((batch != 64 && batch != 128) || !plain_gemv_planes(major, minor, sm_count, l2_bytes, fmt)) return 0;
    return visit_fwht_tile(fmt.rows, fmt.cols, batch, [](auto layout) {
        if constexpr (std::is_same_v<decltype(layout), std::nullptr_t>) return 0u;
        else return layout.splits;
    });
}

// Each warp writes one float4 per lane for a 16 by 8 MMA fragment.
constexpr size_t splitk_partial_bytes(unsigned batch, unsigned splits, unsigned rows) {
    return size_t((batch + 7u) / 8u) * 8u * rows * sizeof(float) * splits;
}

}  // namespace ftq_cuda_internal
