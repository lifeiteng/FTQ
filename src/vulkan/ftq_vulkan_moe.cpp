// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

using namespace ftq_vulkan_internal;

namespace {

struct ValidatedMoeDesc {
    uint32_t n_tokens = 0;
    uint32_t top_k = 0;
    uint32_t n_x_slots = 1;
    uint32_t n_logical_experts = 0;
    uint32_t n_pairs = 0;
    uint32_t ids_slot_s = 1;
    uint32_t ids_tok_s = 1;
    uint32_t x_slot_s = 0;
    uint32_t x_tok_s = 0;
    uint32_t y_slot_s = 0;
    uint32_t y_tok_s = 0;
    uint64_t ids_span = 0;
    uint64_t e2s_span = 0;
    uint64_t x_span = 0;
    uint64_t y_span = 0;
};

ftq_status validate_moe_routed_and_buffers(
    const ftq_vulkan_ctx *ctx, uint32_t n_slots, const ftq_vulkan_moe_part *tbl,
    const ftq_moe_routed_op *op, uint32_t out_rows,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer e2s,
    ftq_vulkan_buffer x, ftq_vulkan_buffer y,
    bool check_buffers, bool check_y_buffer, bool allow_packed_y, ValidatedMoeDesc *out,
    bool *out_x_y_overlap = nullptr) {
    if (out_x_y_overlap) *out_x_y_overlap = false;
    if (!tbl || !op || !out) return FTQ_ERROR_INVALID_ARG;
    if (op->top_k == 0u || op->n_x_slots == 0u || (op->top_k % op->n_x_slots) != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (uint64_t(op->n_tokens) > UINT32_MAX / op->top_k) return FTQ_ERROR_BAD_SHAPE;

    ValidatedMoeDesc v{};
    v.n_tokens = op->n_tokens;
    v.top_k = op->top_k;
    v.n_x_slots = op->n_x_slots;
    v.n_logical_experts = op->n_logical_experts;
    v.n_pairs = v.n_tokens * v.top_k;

    if ((op->ids_slot_stride_bytes & 3ull) != 0ull || (op->ids_token_stride_bytes & 3ull) != 0ull ||
        (op->x_slot_stride_bytes & 3ull) != 0ull || (op->x_token_stride_bytes & 3ull) != 0ull ||
        (op->y_slot_stride_bytes & 3ull) != 0ull || (op->y_token_stride_bytes & 3ull) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const uint64_t ids_slot_b = op->ids_slot_stride_bytes ? op->ids_slot_stride_bytes : sizeof(int32_t);
    uint64_t min_ids_tok_b = 0ull;
    if (ids_slot_b < sizeof(int32_t) || !safe_mul_u64(v.top_k, ids_slot_b, &min_ids_tok_b)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t ids_tok_b = op->ids_token_stride_bytes ? op->ids_token_stride_bytes : min_ids_tok_b;
    if (ids_tok_b < min_ids_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((ids_slot_b / 4ull) > UINT32_MAX || (ids_tok_b / 4ull) > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;

    const uint64_t min_x_slot_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = op->x_slot_stride_bytes ? op->x_slot_stride_bytes : min_x_slot_b;
    if (x_slot_b < min_x_slot_b) return FTQ_ERROR_INVALID_ARG;
    uint64_t min_x_tok_b = 0ull;
    if (!safe_mul_u64(v.n_x_slots, x_slot_b, &min_x_tok_b)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t x_tok_b = op->x_token_stride_bytes ? op->x_token_stride_bytes : min_x_tok_b;
    if (x_tok_b < min_x_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((x_slot_b / 4ull) > UINT32_MAX || (x_tok_b / 4ull) > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;

    const uint64_t min_y_slot_b = uint64_t(out_rows) * sizeof(float);
    const uint64_t req_y_slot_b = (allow_packed_y && (out_rows & 1u) == 0u)
        ? uint64_t(out_rows / 2u) * sizeof(float)
        : min_y_slot_b;
    const uint64_t y_slot_b = op->y_slot_stride_bytes ? op->y_slot_stride_bytes : min_y_slot_b;
    if (y_slot_b < req_y_slot_b) return FTQ_ERROR_INVALID_ARG;
    uint64_t min_y_tok_b = 0ull;
    if (!safe_mul_u64(v.top_k, y_slot_b, &min_y_tok_b)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t y_tok_b = op->y_token_stride_bytes ? op->y_token_stride_bytes : min_y_tok_b;
    if (y_tok_b < min_y_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((y_slot_b / 4ull) > UINT32_MAX || (y_tok_b / 4ull) > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;

    v.ids_slot_s = static_cast<uint32_t>(ids_slot_b / 4ull);
    v.ids_tok_s  = static_cast<uint32_t>(ids_tok_b / 4ull);
    v.x_slot_s   = static_cast<uint32_t>(x_slot_b / 4ull);
    v.x_tok_s    = static_cast<uint32_t>(x_tok_b / 4ull);
    v.y_slot_s   = static_cast<uint32_t>(y_slot_b / 4ull);
    v.y_tok_s    = static_cast<uint32_t>(y_tok_b / 4ull);

    if (v.n_tokens > 0u) {
        uint64_t t0 = 0ull, t1 = 0ull, t2 = 0ull;
        if (!safe_mul_u64(v.n_tokens - 1u, ids_tok_b, &t0) ||
            !safe_mul_u64(v.top_k - 1u, ids_slot_b, &t1) ||
            !safe_add_u64(t0, t1, &t2) ||
            !safe_add_u64(t2, sizeof(int32_t), &v.ids_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (!safe_mul_u64(v.n_tokens - 1u, x_tok_b, &t0) ||
            !safe_mul_u64(v.n_x_slots - 1u, x_slot_b, &t1) ||
            !safe_add_u64(t0, t1, &t2) ||
            !safe_add_u64(t2, min_x_slot_b, &v.x_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (!safe_mul_u64(v.n_tokens - 1u, y_tok_b, &t0) ||
            !safe_mul_u64(v.top_k - 1u, y_slot_b, &t1) ||
            !safe_add_u64(t0, t1, &t2) ||
            !safe_add_u64(t2, min_y_slot_b, &v.y_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (v.n_logical_experts > 0u) {
        v.e2s_span = uint64_t(v.n_logical_experts) * sizeof(int32_t);
        if (ctx && v.e2s_span > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
    }

    if (v.n_logical_experts > 0u) {
        if (e2s.buffer == VK_NULL_HANDLE) {
            if (check_buffers || e2s.offset != 0u || e2s.size != 0u) return FTQ_ERROR_INVALID_ARG;
        } else {
            if ((e2s.offset & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
            if (v.e2s_span > e2s.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
    } else if (e2s.buffer != VK_NULL_HANDLE || e2s.offset != 0u || e2s.size != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (v.n_tokens > 0u) {
        if (ids.buffer == VK_NULL_HANDLE) {
            if (check_buffers || ids.offset != 0u || ids.size != 0u) return FTQ_ERROR_INVALID_ARG;
        } else {
            if ((ids.offset & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
            if (ctx && v.ids_span > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
            if (v.ids_span > ids.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (x.buffer == VK_NULL_HANDLE) {
            if (check_buffers || x.offset != 0u || x.size != 0u) return FTQ_ERROR_INVALID_ARG;
        } else {
            if ((x.offset & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
            if (ctx && v.x_span > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
            if (v.x_span > x.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (check_y_buffer) {
            if (y.buffer == VK_NULL_HANDLE) {
                if (check_buffers || y.offset != 0u || y.size != 0u) return FTQ_ERROR_INVALID_ARG;
            } else {
                if ((y.offset & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
                if (ctx && v.y_span > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
                if (v.y_span > y.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
                FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(tbl->blob_buf, y, v.y_span));
                if (ids.buffer != VK_NULL_HANDLE && y.buffer == ids.buffer &&
                    ftq_internal::byte_ranges_overlap(y.offset, v.y_span, ids.offset, v.ids_span)) {
                    return FTQ_ERROR_INVALID_ARG;
                }
                if (v.n_logical_experts > 0u && e2s.buffer != VK_NULL_HANDLE && y.buffer == e2s.buffer &&
                    ftq_internal::byte_ranges_overlap(y.offset, v.y_span, e2s.offset, v.e2s_span)) {
                    return FTQ_ERROR_INVALID_ARG;
                }
                if (out_x_y_overlap && x.buffer != VK_NULL_HANDLE && y.buffer == x.buffer &&
                    ftq_internal::byte_ranges_overlap(y.offset, v.y_span, x.offset, v.x_span)) {
                    *out_x_y_overlap = true;
                }
            }
        }
    } else if (check_buffers) {
        if ((ids.buffer == VK_NULL_HANDLE && (ids.offset != 0u || ids.size != 0u)) ||
            (x.buffer == VK_NULL_HANDLE && (x.offset != 0u || x.size != 0u)) ||
            (check_y_buffer && y.buffer == VK_NULL_HANDLE && (y.offset != 0u || y.size != 0u))) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }

    (void)n_slots;
    *out = v;
    return FTQ_OK;
}

ftq_status dispatch_moe_table_gemm(
    ftq_vulkan_encoder *enc, uint32_t n_slots, const ftq_vulkan_moe_part *tbl, const ValidatedMoeDesc &v,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer e2s, ftq_vulkan_buffer x,
    ftq_vulkan_buffer y_dst, uint32_t y_slot_s, uint32_t y_tok_s, uint64_t y_span_bytes,
    bool keep_rot_out, ftq_vulkan_buffer *out_totals = nullptr) {
    if (out_totals) *out_totals = ftq_vulkan_buffer_null();
    if (v.n_pairs == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;
    const uint32_t sg32 = use_sg32_vk(ctx) ? 1u : 0u;
    const bool use_gemv = (v.n_pairs <= n_slots * 8u) ||
                          (ctx->info.max_compute_shared_memory_size < 20992u);
    const uint32_t tile_m = use_gemv ? 8u : 32u;

    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };

    // Routing scratch: totals (16B) + sorted_pair + m_tiles
    ftq_vulkan_buffer b_totals{}, b_sorted{}, b_tiles{};
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, 16u, 16u, &b_totals));
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, uint64_t(v.n_pairs) * 4ull, 16u, &b_sorted));
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, uint64_t(v.n_pairs) * 16ull, 16u, &b_tiles));

    SsboBinding sb_ids{}, sb_e2s{}, sb_smeta{}, sb_sorted{}, sb_tiles{}, sb_totals{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, ids, v.ids_span, 4u, &sb_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s, v.e2s_span, &sb_e2s));
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, smeta_buf, smeta_buf.size, 16u, &sb_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_sorted, b_sorted.size, 16u, &sb_sorted));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_tiles, b_tiles.size, 16u, &sb_tiles));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_totals, 16u, 16u, &sb_totals));

        struct RoutePush {
            uint32_t ids_off_elems;
            uint32_t e2s_off_elems;
            uint32_t sorted_off_elems;
            uint32_t tiles_off_uvec4;
            uint32_t totals_off_elems;
            uint32_t n_pairs;
            uint32_t top_k;
            uint32_t n_slots;
            uint32_t n_logical;
            uint32_t ids_slot_s;
            uint32_t ids_tok_s;
            uint32_t tile_m;
        } rpush{};
        static_assert(sizeof(rpush) <= 128u && (sizeof(rpush) & 3u) == 0u, "moe_route_map push");
    rpush.ids_off_elems = sb_ids.byte_delta / 4u;
    rpush.e2s_off_elems = sb_e2s.byte_delta / 4u;
    rpush.sorted_off_elems = sb_sorted.byte_delta / 4u;
    rpush.tiles_off_uvec4 = sb_tiles.byte_delta / 16u;
    rpush.totals_off_elems = sb_totals.byte_delta / 4u;
    rpush.n_pairs = v.n_pairs;
    rpush.top_k = v.top_k;
    rpush.n_slots = n_slots;
    rpush.n_logical = v.n_logical_experts;
    rpush.ids_slot_s = v.ids_slot_s;
    rpush.ids_tok_s = v.ids_tok_s;
    rpush.tile_m = tile_m;

    VkDescriptorBufferInfo rbinds[6] = {
        sb_ids.info, sb_e2s.info, sb_smeta.info, sb_sorted.info, sb_tiles.info, sb_totals.info
    };
    FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
        enc, ShaderId::MoeRouteMap, LayoutKind::Core8,
        nullptr, 0u, rbinds, 6u, &rpush, sizeof(rpush), 1u, 1u, 1u));
    encoder_compute_barrier(enc);
    if (out_totals) *out_totals = b_totals;

    SsboBinding sb_blob{}, sb_lut{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, tbl->blob_buf, tbl->blob_buf.size, 8u, &sb_blob));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
        ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
        ctx->builtin_lut_buf.size, 4u, &sb_lut));

    ftq_vulkan_buffer x_use = x;
    if (tbl->any_rot_in) {
        ftq_vulkan_buffer b_xrot{};
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, uint64_t(v.n_pairs) * tbl->pc_max * sizeof(float), 16u, &b_xrot));
        SsboBinding sb_x{}, sb_xrot{};
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, x, v.x_span, 4u, &sb_x));
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_xrot, b_xrot.size, 16u, &sb_xrot));

        struct PrePush {
            uint32_t sorted_off_elems;
            uint32_t totals_off_elems;
            uint32_t ids_off_elems;
            uint32_t e2s_off_elems;
            uint32_t x_off_elems;
            uint32_t x_rot_off_elems;
            uint32_t top_k;
            uint32_t n_x_slots;
            uint32_t n_slots;
            uint32_t n_logical;
            uint32_t ids_slot_s;
            uint32_t ids_tok_s;
            uint32_t x_slot_s;
            uint32_t x_tok_s;
            uint32_t valid_cols;
            uint32_t pc_max;
        } ppush{};
        static_assert(sizeof(ppush) <= 128u && (sizeof(ppush) & 3u) == 0u, "moe_fwht_pre push");
        ppush.sorted_off_elems = sb_sorted.byte_delta / 4u;
        ppush.totals_off_elems = sb_totals.byte_delta / 4u;
        ppush.ids_off_elems = sb_ids.byte_delta / 4u;
        ppush.e2s_off_elems = sb_e2s.byte_delta / 4u;
        ppush.x_off_elems = sb_x.byte_delta / 4u;
        ppush.x_rot_off_elems = sb_xrot.byte_delta / 4u;
        ppush.top_k = v.top_k;
        ppush.n_x_slots = v.n_x_slots;
        ppush.n_slots = n_slots;
        ppush.n_logical = v.n_logical_experts;
        ppush.ids_slot_s = v.ids_slot_s;
        ppush.ids_tok_s = v.ids_tok_s;
        ppush.x_slot_s = v.x_slot_s;
        ppush.x_tok_s = v.x_tok_s;
        ppush.valid_cols = tbl->cols;
        ppush.pc_max = tbl->pc_max;

        VkDescriptorBufferInfo pbinds[8] = {
            sb_blob.info, sb_sorted.info, sb_totals.info, sb_ids.info,
            sb_e2s.info, sb_smeta.info, sb_x.info, sb_xrot.info
        };
        const uint32_t pre_gy = std::min((v.n_pairs + 3u) / 4u, ctx->max_workgroup_count[1]);
        FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
            enc, ShaderId::MoeFwhtPre, LayoutKind::Core8,
            &sg32, 1u, pbinds, 8u, &ppush, sizeof(ppush),
            tbl->pc_max / 128u, pre_gy, 1u));
        encoder_compute_barrier(enc);
        if (out_totals) *out_totals = b_totals;
        x_use = b_xrot;
    }

    const bool do_post_rot = tbl->any_rot_out && !keep_rot_out;
    ftq_vulkan_buffer y_use = y_dst;
    if (do_post_rot) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, uint64_t(v.n_pairs) * tbl->pr_max * sizeof(float), 16u, &y_use));
    }

    SsboBinding sb_xu{}, sb_yu{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, x_use, tbl->any_rot_in ? x_use.size : v.x_span, 4u, &sb_xu));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
        ctx, y_use, do_post_rot ? y_use.size : std::max<uint64_t>(y_span_bytes, 4ull), 4u, &sb_yu));

    struct GemmPush {
        uint32_t tiles_off_uvec4;
        uint32_t totals_off_elems;
        uint32_t sorted_off_elems;
        uint32_t x_off_elems;
        uint32_t y_off_elems;
        uint32_t top_k;
        uint32_t n_x_slots;
        uint32_t valid_cols;
        uint32_t pc_max;
        uint32_t pr_max;
        uint32_t x_slot_s;
        uint32_t x_tok_s;
        uint32_t y_slot_s;
        uint32_t y_tok_s;
        uint32_t blob_words;
    } gpush{};
    static_assert(sizeof(gpush) <= 128u && (sizeof(gpush) & 3u) == 0u, "moe_gemm push");
    gpush.tiles_off_uvec4 = sb_tiles.byte_delta / 16u;
    gpush.totals_off_elems = sb_totals.byte_delta / 4u;
    gpush.sorted_off_elems = sb_sorted.byte_delta / 4u;
    gpush.x_off_elems = sb_xu.byte_delta / 4u;
    gpush.y_off_elems = sb_yu.byte_delta / 4u;
    gpush.top_k = v.top_k;
    gpush.n_x_slots = v.n_x_slots;
    gpush.valid_cols = tbl->cols;
    gpush.pc_max = tbl->pc_max;
    gpush.pr_max = tbl->pr_max;
    gpush.x_slot_s = v.x_slot_s;
    gpush.x_tok_s = v.x_tok_s;
    gpush.y_slot_s = y_slot_s;
    gpush.y_tok_s = y_tok_s;
    gpush.blob_words = static_cast<uint32_t>(sb_blob.info.range / 4ull);

    const uint32_t shfl_x = (sg32 != 0u && ctx->info.vendor_id != 0x106Bu) ? 1u : 0u;
    uint32_t gspecs[4] = {sg32, tbl->any_rot_in ? 1u : 0u, do_post_rot ? 1u : 0u, shfl_x};
    VkDescriptorBufferInfo gbinds[8] = {
        sb_blob.info, sb_lut.info, sb_smeta.info, sb_tiles.info,
        sb_totals.info, sb_sorted.info, sb_xu.info, sb_yu.info
    };
    const uint32_t max_tiles = std::min(v.n_pairs, n_slots + v.n_pairs / tile_m);
    const uint32_t raw_gy = use_gemv ? (tbl->pr_max / 16u) : ((tbl->pr_max + 31u) / 32u);
    const uint32_t gy = std::min(raw_gy, ctx->max_workgroup_count[1]);
    FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
        enc, use_gemv ? ShaderId::MoeGemv : ShaderId::MoeGemm, LayoutKind::Core8,
        gspecs, use_gemv ? 4u : 3u, gbinds, 8u, &gpush, sizeof(gpush), max_tiles, gy, 1u));

    if (do_post_rot) {
        encoder_compute_barrier(enc);
        if (out_totals) *out_totals = b_totals;
        SsboBinding sb_yout{};
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, y_dst, std::max<uint64_t>(y_span_bytes, 4ull), 4u, &sb_yout));

        struct PostPush {
            uint32_t sorted_off_elems;
            uint32_t totals_off_elems;
            uint32_t ids_off_elems;
            uint32_t e2s_off_elems;
            uint32_t y_rot_off_elems;
            uint32_t y_out_off_elems;
            uint32_t top_k;
            uint32_t n_slots;
            uint32_t n_logical;
            uint32_t ids_slot_s;
            uint32_t ids_tok_s;
            uint32_t y_slot_s;
            uint32_t y_tok_s;
            uint32_t pr_max;
        } opush{};
        static_assert(sizeof(opush) <= 128u && (sizeof(opush) & 3u) == 0u, "moe_fwht_post push");
        opush.sorted_off_elems = sb_sorted.byte_delta / 4u;
        opush.totals_off_elems = sb_totals.byte_delta / 4u;
        opush.ids_off_elems = sb_ids.byte_delta / 4u;
        opush.e2s_off_elems = sb_e2s.byte_delta / 4u;
        opush.y_rot_off_elems = sb_yu.byte_delta / 4u;
        opush.y_out_off_elems = sb_yout.byte_delta / 4u;
        opush.top_k = v.top_k;
        opush.n_slots = n_slots;
        opush.n_logical = v.n_logical_experts;
        opush.ids_slot_s = v.ids_slot_s;
        opush.ids_tok_s = v.ids_tok_s;
        opush.y_slot_s = y_slot_s;
        opush.y_tok_s = y_tok_s;
        opush.pr_max = tbl->pr_max;

        VkDescriptorBufferInfo obinds[8] = {
            sb_blob.info, sb_sorted.info, sb_totals.info, sb_ids.info,
            sb_e2s.info, sb_smeta.info, sb_yu.info, sb_yout.info
        };
        const uint32_t post_gy = std::min((v.n_pairs + 3u) / 4u, ctx->max_workgroup_count[1]);
        FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
            enc, ShaderId::MoeFwhtPost, LayoutKind::Core8,
            &sg32, 1u, obinds, 8u, &opush, sizeof(opush),
            tbl->pr_max / 128u, post_gy, 1u));
    }
    return FTQ_OK;
}

ftq_status dispatch_moe_zero_missing(
    ftq_vulkan_encoder *enc, uint32_t n_slots, const ftq_vulkan_moe_part *tbl, const ValidatedMoeDesc &v,
    uint32_t out_rows, ftq_vulkan_buffer ids, ftq_vulkan_buffer e2s,
    ftq_vulkan_buffer y_dst, uint32_t y_slot_s, uint32_t y_tok_s, uint64_t y_span_bytes,
    ftq_vulkan_buffer totals_guard = ftq_vulkan_buffer_null()) {
    if (v.n_pairs == 0u || out_rows == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;
    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };
    SsboBinding sb_ids{}, sb_e2s{}, sb_smeta{}, sb_y{}, sb_totals{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, ids, v.ids_span, 4u, &sb_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s, v.e2s_span, &sb_e2s));
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, smeta_buf, smeta_buf.size, 16u, &sb_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
        ctx, y_dst, std::max<uint64_t>(y_span_bytes, 4ull), 4u, &sb_y));
    const bool has_guard = (totals_guard.buffer != VK_NULL_HANDLE);
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(totals_guard, has_guard ? 16u : 4u, &sb_totals));
    struct ZeroPush {
        uint32_t ids_off_elems, e2s_off_elems, y_off_elems;
        uint32_t top_k, n_tokens, n_slots, n_logical, out_rows;
        uint32_t ids_slot_s, ids_tok_s, y_slot_s, y_tok_s;
        uint32_t totals_off_elems, has_totals_guard;
    } zpush{
        sb_ids.byte_delta / 4u, sb_e2s.byte_delta / 4u, sb_y.byte_delta / 4u,
        v.top_k, v.n_tokens, n_slots, v.n_logical_experts, out_rows,
        v.ids_slot_s, v.ids_tok_s, y_slot_s, y_tok_s,
        has_guard ? static_cast<uint32_t>(sb_totals.byte_delta / 4u) : 0u, has_guard ? 1u : 0u
    };
    static_assert(sizeof(zpush) <= 128u && (sizeof(zpush) & 3u) == 0u, "moe_zero_missing push");
    VkDescriptorBufferInfo zbinds[5] = {sb_ids.info, sb_e2s.info, sb_smeta.info, sb_y.info, sb_totals.info};
    const uint32_t gy = std::min(v.n_pairs, ctx->max_workgroup_count[1]);
    return encoder_bind_and_dispatch(
        enc, ShaderId::MoeZeroMissing, LayoutKind::Core8,
        nullptr, 0u, zbinds, 5u, &zpush, sizeof(zpush),
        (out_rows + 255u) / 256u, gy, 1u);
}

ftq_status compute_moe_workspace_size(
    const ftq_vulkan_ctx *ctx, const ftq_vulkan_moe_part *tbl,
    uint32_t n_pairs, size_t *out_bytes, size_t *out_align) {
    const uint64_t align = std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 16ull);
    *out_align = static_cast<size_t>(align);
    if (n_pairs == 0u) {
        *out_bytes = 0u;
        return FTQ_OK;
    }

    auto align_up_safe = [&](uint64_t sz, uint64_t *out_sz) -> bool {
        if (sz > UINT64_MAX - (align - 1ull)) return false;
        *out_sz = (sz + (align - 1ull)) & ~(align - 1ull);
        return true;
    };
    auto add_aligned = [&](uint64_t &acc, uint64_t item_bytes) -> bool {
        uint64_t a = 0ull;
        if (!align_up_safe(item_bytes, &a)) return false;
        return safe_add_u64(acc, a, &acc);
    };

    uint64_t up_elems = 0ull, gate_elems = 0ull, rot_in_elems = 0ull, rot_out_elems = 0ull;
    uint64_t gate_rot_in_elems = 0ull, gate_rot_out_elems = 0ull;
    uint64_t sorted_bytes = 0ull, tiles_bytes = 0ull;
    const uint32_t up_rows = std::max(tbl->rows, tbl->pr_max);
    const uint64_t rot_pc64 = (uint64_t(tbl->cols) + 127ull) & ~127ull;
    const uint64_t rot_pr64 = (uint64_t(tbl->rows) + 127ull) & ~127ull;
    const uint32_t max_rot_pc = (rot_pc64 <= UINT32_MAX) ? std::max(tbl->pc_max, static_cast<uint32_t>(rot_pc64)) : 0u;
    const uint32_t max_rot_pr = (rot_pr64 <= UINT32_MAX) ? std::max(tbl->pr_max, static_cast<uint32_t>(rot_pr64)) : 0u;
    if (max_rot_pc == 0u || max_rot_pr == 0u ||
        !safe_mul_u64(n_pairs, uint64_t(up_rows) * sizeof(float), &up_elems) ||
        !safe_mul_u64(n_pairs, uint64_t(tbl->rows) * sizeof(float), &gate_elems) ||
        !safe_mul_u64(n_pairs, 4ull, &sorted_bytes) ||
        !safe_mul_u64(n_pairs, 16ull, &tiles_bytes) ||
        (tbl->any_rot_in && !safe_mul_u64(n_pairs, uint64_t(tbl->pc_max) * sizeof(float), &rot_in_elems)) ||
        (tbl->any_rot_out && !safe_mul_u64(n_pairs, uint64_t(tbl->pr_max) * sizeof(float), &rot_out_elems)) ||
        !safe_mul_u64(n_pairs, uint64_t(max_rot_pc) * sizeof(float), &gate_rot_in_elems) ||
        !safe_mul_u64(n_pairs, uint64_t(max_rot_pr) * sizeof(float), &gate_rot_out_elems)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    uint64_t total = 0ull;
    if (!add_aligned(total, up_elems) ||
        !add_aligned(total, gate_elems)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    for (int branch = 0; branch < 2; ++branch) {
        if (!add_aligned(total, 16ull) ||
            !add_aligned(total, sorted_bytes) ||
            !add_aligned(total, tiles_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint64_t r_in = (branch == 0) ? (tbl->any_rot_in ? rot_in_elems : 0ull) : gate_rot_in_elems;
        const uint64_t r_out = (branch == 0) ? (tbl->any_rot_out ? rot_out_elems : 0ull) : gate_rot_out_elems;
        if (r_in > 0ull && !add_aligned(total, r_in)) return FTQ_ERROR_BAD_SHAPE;
        if (r_out > 0ull && !add_aligned(total, r_out)) return FTQ_ERROR_BAD_SHAPE;
    }
    if (total > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
    *out_bytes = static_cast<size_t>(total);
    return FTQ_OK;
}

ftq_status build_static_moe_part(
    ftq_vulkan_ctx *ctx, uint32_t n_slots, const uint8_t *host_headers64,
    ftq_vulkan_buffer blob_buf, uint64_t blob_stride_bytes,
    const ftq_moe_class_desc *expected_cls,
    std::unique_ptr<ftq_vulkan_moe_part> *out_part) {
    *out_part = nullptr;
    if (!ctx || n_slots == 0u || !host_headers64 || blob_buf.buffer == VK_NULL_HANDLE) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((blob_buf.offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_ERROR_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    }

    SsboBinding base_bind{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, blob_buf, 64u, 8u, &base_bind));

    if (uint64_t(n_slots) > SIZE_MAX / sizeof(GpuMoeSlotMeta)) return FTQ_ERROR_BAD_SHAPE;
    std::unique_ptr<ftq_vulkan_moe_part> part(new (std::nothrow) ftq_vulkan_moe_part());
    if (!part) return FTQ_ERROR_OUT_OF_MEMORY;
    part->deferred_meta_node = new (std::nothrow) DeferredBufferNode();
    if (!part->deferred_meta_node) return FTQ_ERROR_OUT_OF_MEMORY;
    part->slot_valid.reset(new (std::nothrow) uint8_t[n_slots]);
    part->slot_blob_offsets.reset(new (std::nothrow) uint64_t[n_slots]());
    part->slot_blob_bytes.reset(new (std::nothrow) uint64_t[n_slots]());
    std::unique_ptr<GpuMoeSlotMeta[]> metas(new (std::nothrow) GpuMoeSlotMeta[n_slots]());
    if (!part->slot_valid || !part->slot_blob_offsets || !part->slot_blob_bytes || !metas) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    std::memset(part->slot_valid.get(), 1, n_slots);
    uint64_t running_off = 0ull;
    bool all_w8a8 = true;
    bool all_sin_present = true;
    bool all_sout_present = true;
    bool any_custom_e2m1 = false;
    uint64_t shared_sin_bytes = 0ull;
    uint64_t shared_sout_bytes = 0ull;
    uint64_t shared_sin_off = 0ull;
    uint64_t shared_sout_off = 0ull;

    for (uint32_t e = 0u; e < n_slots; ++e) {
        uint64_t rel_off = 0ull;
        if (blob_stride_bytes > 0ull) {
            if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
            rel_off = uint64_t(e) * blob_stride_bytes;
        } else {
            rel_off = running_off;
        }
        if (rel_off > blob_buf.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        const uint64_t max_b = blob_stride_bytes > 0ull
            ? std::min<uint64_t>(blob_stride_bytes, blob_buf.size - rel_off)
            : (blob_buf.size - rel_off);
        ftq_blob_layout lay{};
        const uint8_t *hdr = host_headers64 + size_t(e) * 64u;
        FTQ_VK_RETURN_IF_ERR(ftq_blob_parse_header_bounded(hdr, max_b, &lay));
        if ((lay.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if ((lay.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if ((rel_off & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (expected_cls && (expected_cls->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (expected_cls && (expected_cls->rows != 0u || expected_cls->cols != 0u)) {
            ftq_moe_class_desc slot_cls{};
            FTQ_VK_RETURN_IF_ERR(ftq_moe_class_desc_from_header(hdr, &slot_cls));
            if (!ftq_moe_class_equal(&slot_cls, expected_cls)) {
                return FTQ_ERROR_CLASS_MISMATCH;
            }
        }
        if (blob_stride_bytes == 0ull) {
            if (lay.blob_bytes > UINT64_MAX - running_off) return FTQ_ERROR_BAD_SHAPE;
            running_off += lay.blob_bytes;
        }
        if (rel_off + lay.blob_bytes > blob_buf.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (uint64_t(base_bind.byte_delta) + rel_off + lay.blob_bytes > uint64_t(UINT32_MAX)) {
            return FTQ_ERROR_BAD_SHAPE;
        }

        if (e == 0u) {
            part->rows = lay.fmt.rows;
            part->cols = lay.fmt.cols;
        } else if (lay.fmt.rows != part->rows || lay.fmt.cols != part->cols) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint32_t pr = ftq_internal::padded_rows_for(lay.fmt);
        const uint32_t pc = ftq_internal::padded_cols_for(lay.fmt);
        if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;
        part->pr_max = std::max(part->pr_max, pr);
        part->pc_max = std::max(part->pc_max, pc);

        part->slot_blob_offsets[e] = rel_off;
        part->slot_blob_bytes[e] = lay.blob_bytes;

        const bool sin = (lay.fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u && lay.signs_in_bytes > 0ull;
        const bool sout = (lay.fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u && lay.signs_out_bytes > 0ull;
        if (sin) {
            part->any_rot_in = true;
            if (e == 0u) {
                shared_sin_bytes = lay.signs_in_bytes;
                shared_sin_off = rel_off + lay.signs_in_offset;
            } else if (lay.signs_in_bytes != shared_sin_bytes) {
                all_sin_present = false;
            }
        } else {
            all_sin_present = false;
        }
        if (sout) {
            part->any_rot_out = true;
            if (e == 0u) {
                shared_sout_bytes = lay.signs_out_bytes;
                shared_sout_off = rel_off + lay.signs_out_offset;
            } else if (lay.signs_out_bytes != shared_sout_bytes) {
                all_sout_present = false;
            }
        } else {
            all_sout_present = false;
        }

        ftq_rate_spec rs{};
        FTQ_VK_RETURN_IF_ERR(ftq_rate_info(lay.fmt.rate_q3, &rs));
        const float eff_fd = (lay.fmt.fine_delta != 0.0f) ? lay.fmt.fine_delta : rs.default_delta;
        const uint32_t lut_entries = ftq_internal::lut_entry_count(lay.fmt.lut_kind);
        const uint32_t blob_base = base_bind.byte_delta + static_cast<uint32_t>(rel_off);
        const bool is_custom = (lay.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
        if (is_custom && ftq_internal::is_lut_e2m1(lay.fmt.lut_kind)) {
            any_custom_e2m1 = true;
        }

        if (!ftq_internal::is_lut_dyadic_i8_grid(lay.fmt.lut_kind) ||
            (lay.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u ||
            !ftq_internal::is_tile_row_i8_grid_eligible(lay.fmt.lut_kind, rs.fine_bits, eff_fd, nullptr)) {
            all_w8a8 = false;
        }

        GpuMoeSlotMeta &m = metas[e];
        m.payload_word_off = static_cast<uint32_t>((uint64_t(blob_base) + lay.payload_offset) >> 2u);
        m.scales_byte_off  = blob_base + static_cast<uint32_t>(lay.scales_offset);
        m.lut_byte_off     = is_custom ? (blob_base + static_cast<uint32_t>(lay.lut_offset))
                                       : builtin_lut_u32_offset(lay.fmt.lut_kind, lay.fmt.lut_id);
        m.signs_in_byte_off  = lay.signs_in_bytes ? (blob_base + static_cast<uint32_t>(lay.signs_in_offset)) : 0u;
        m.signs_out_byte_off = lay.signs_out_bytes ? (blob_base + static_cast<uint32_t>(lay.signs_out_offset)) : 0u;
        m.row_meta_byte_off  = lay.row_meta_bytes ? (blob_base + static_cast<uint32_t>(lay.row_meta_offset)) : 0u;
        m.rows = lay.fmt.rows;
        m.blob_end_words = static_cast<uint32_t>((uint64_t(blob_base) + lay.blob_bytes) >> 2u);
        m.pr   = pr;
        m.pc   = pc;
        m.meta_flags = (lay.fmt.flags & 0xFFFFu) |
                       (static_cast<uint32_t>(lay.fmt.lut_kind & 0xFu) << 16u) |
                       (static_cast<uint32_t>(lay.fmt.scale_kind & 0xFu) << 20u) |
                       0x80000000u;
        m.static_nc = rs.nc;
        m.static_fb = rs.fine_bits;
        std::memcpy(&m.static_fine_delta_bits, &eff_fd, sizeof(float));
        m.lut_shift = (lut_entries == 1024u) ? 21u : 22u;
        m.lut_mask  = lut_entries - 1u;
    }

    uint64_t total_span = running_off;
    if (blob_stride_bytes > 0ull) {
        uint64_t span_off = 0ull;
        if (!safe_mul_u64(n_slots - 1u, blob_stride_bytes, &span_off) ||
            !safe_add_u64(span_off, part->slot_blob_bytes[n_slots - 1u], &total_span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (total_span > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
    part->blob_buf = ftq_vulkan_buffer_make(blob_buf.buffer, blob_buf.offset, total_span);
    part->w8a8_eligible = all_w8a8;

    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, VkDeviceSize(n_slots) * sizeof(GpuMoeSlotMeta),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, part->slot_meta_buf));
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_UPLOAD, size_t(n_slots) * sizeof(GpuMoeSlotMeta));
#endif
    std::memcpy(part->slot_meta_buf.mapped, metas.get(), size_t(n_slots) * sizeof(GpuMoeSlotMeta));

    if (n_slots == 1u) {
        part->shared_rot_in = all_sin_present;
        part->shared_rot_out = all_sout_present;
    }
    const bool check_shared_in = (n_slots > 1u) && all_sin_present;
    const bool check_shared_out = (n_slots > 1u) && all_sout_present;
    if ((check_shared_in || check_shared_out || any_custom_e2m1) &&
        !ctx->is_external && ctx->sync_cmd_pool != VK_NULL_HANDLE && ctx->compute_queue != VK_NULL_HANDLE) {
        VulkanBuffer flags_buf;
        ftq_status fst = alloc_buffer(
            ctx, 12u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, flags_buf);
        if (fst != FTQ_OK) {
            release_or_defer_buffer(ctx, part->slot_meta_buf, part->deferred_meta_node);
            return fst;
        }
        std::memset(flags_buf.mapped, 0, 12u);

        struct CheckArgs {
            ftq_vulkan_ctx *c;
            ftq_vulkan_moe_part *p;
            uint32_t n_slots;
            VkBuffer fbuf;
            bool check_in, check_out, check_e2m1;
            uint32_t sin_b, sout_b;
        } args{
            ctx, part.get(), n_slots, flags_buf.buffer, check_shared_in, check_shared_out, any_custom_e2m1,
            static_cast<uint32_t>(shared_sin_bytes), static_cast<uint32_t>(shared_sout_bytes)
        };
        VulkanBuffer *pins[2] = {&flags_buf, &part->slot_meta_buf};
        fst = run_sync_encode(ctx, [](ftq_vulkan_encoder *enc, void *u) -> ftq_status {
            auto *a = static_cast<CheckArgs *>(u);
            ftq_vulkan_ctx *c = a->c;
            SsboBinding sb_blob{}, sb_meta{}, sb_flags{};
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(c, a->p->blob_buf, a->p->blob_buf.size, 8u, &sb_blob));
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
                c, ftq_vulkan_buffer_make(a->p->slot_meta_buf.buffer, 0u, a->p->slot_meta_buf.size),
                a->p->slot_meta_buf.size, 16u, &sb_meta));
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
                c, ftq_vulkan_buffer_make(a->fbuf, 0u, 12u), 12u, 4u, &sb_flags));
            struct Push {
                uint32_t n_slots, check_in, check_out, signs_in_bytes, signs_out_bytes, check_e2m1;
            } push{
                a->n_slots, a->check_in ? 1u : 0u, a->check_out ? 1u : 0u,
                a->sin_b, a->sout_b, a->check_e2m1 ? 1u : 0u
            };
            static_assert(sizeof(push) <= 128u && (sizeof(push) & 3u) == 0u, "moe_check_shared_signs push");
            VkDescriptorBufferInfo binds[3] = {sb_blob.info, sb_meta.info, sb_flags.info};
            FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
                enc, ShaderId::MoeCheckSharedSigns, LayoutKind::Core8,
                nullptr, 0u, binds, 3u, &push, sizeof(push), 1u, 1u, 1u));
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            c->vk.vkCmdPipelineBarrier(
                enc->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
            return FTQ_OK;
        }, &args, pins, 2u);
        if (fst != FTQ_OK) {
            release_or_defer_buffer(ctx, part->slot_meta_buf, part->deferred_meta_node);
            return fst;
        }
        const auto *fl = static_cast<const uint32_t *>(flags_buf.mapped);
        if (any_custom_e2m1 && fl[2] != 0u) {
            release_or_defer_buffer(ctx, part->slot_meta_buf, part->deferred_meta_node);
            return FTQ_ERROR_CORRUPT;
        }
        if (n_slots > 1u) {
            part->shared_rot_in = all_sin_present && (fl[0] == 0u);
            part->shared_rot_out = all_sout_present && (fl[1] == 0u);
        }
    }

    if (part->shared_rot_in) {
        part->shared_signs_in_off = shared_sin_off;
        part->shared_signs_in_bytes = shared_sin_bytes;
    }
    if (part->shared_rot_out) {
        part->shared_signs_out_off = shared_sout_off;
        part->shared_signs_out_bytes = shared_sout_bytes;
    }
    *out_part = std::move(part);
    return FTQ_OK;
}

void fill_vk_moe_table_info(const ftq_vulkan_moe_table *tbl, uint32_t part_idx,
                            ftq_moe_table_info *out_info) {
    ftq_moe_table_info_init(out_info);
    if (!tbl || part_idx >= tbl->parts.size()) return;
    const ftq_vulkan_moe_part *p = tbl->parts[part_idx].get();
    out_info->n_slots = tbl->n_slots;
    out_info->n_parts = tbl->n_parts;
    out_info->is_dynamic = 0u;
    uint32_t caps = 0u;
    if (p->w8a8_eligible)  caps |= FTQ_MOE_CAP_W8A8_ELIGIBLE;
    if (p->shared_rot_in)  caps |= FTQ_MOE_CAP_SHARED_ROT_IN;
    if (p->shared_rot_out) caps |= FTQ_MOE_CAP_SHARED_ROT_OUT;
    if (!p->any_rot_out)   caps |= FTQ_MOE_CAP_WEIGHTED_REDUCE;
    out_info->caps = caps;
    out_info->rows = p->rows;
    out_info->cols = p->cols;
    out_info->generation = tbl->generation.load(std::memory_order_acquire);
    if (p->shared_rot_in && p->shared_signs_in_bytes > 0u) {
        out_info->shared_signs_in = ftq_buf_vk(
            p->blob_buf.buffer, p->blob_buf.offset + p->shared_signs_in_off, p->shared_signs_in_bytes);
    }
    if (p->shared_rot_out && p->shared_signs_out_bytes > 0u) {
        out_info->shared_signs_out = ftq_buf_vk(
            p->blob_buf.buffer, p->blob_buf.offset + p->shared_signs_out_off, p->shared_signs_out_bytes);
    }
}

} // namespace

namespace ftq_vulkan_internal {

ftq_status vulkan_moe_table_create_impl(void *ctx_impl, const ftq_moe_table_desc *desc,
                                        void **out_table, ftq_moe_table_info *out_info) {
    if (out_table) *out_table = nullptr;
    ftq_vulkan_ctx *ctx = static_cast<ftq_vulkan_ctx *>(ctx_impl);
    if (!ctx || !desc || !out_table || !out_info) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        desc, desc->struct_size, static_cast<uint32_t>(sizeof(ftq_moe_table_desc)), 4096u));
    if (desc->mode == FTQ_MOE_TABLE_DYNAMIC) return FTQ_ERROR_UNSUPPORTED;
    if (desc->mode != FTQ_MOE_TABLE_STATIC) return FTQ_ERROR_INVALID_ARG;
    if (desc->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (desc->n_chunks != 0u || desc->chunks != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (desc->n_slots == 0u || desc->n_parts == 0u || desc->n_parts > FTQ_MAX_BUNDLE_PARTS ||
        !desc->parts || !desc->host_headers64) {
        return FTQ_ERROR_INVALID_ARG;
    }

    std::unique_ptr<ftq_vulkan_moe_table> tbl(new (std::nothrow) ftq_vulkan_moe_table());
    if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
    tbl->owner = ctx;
    tbl->n_parts = desc->n_parts;
    tbl->n_slots = desc->n_slots;
    tbl->table_flags = desc->flags;
    tbl->generation.store(desc->generation, std::memory_order_relaxed);
    tbl->parts.reserve(desc->n_parts);

    auto cleanup_parts = [&]() {
        for (auto &pt : tbl->parts) {
            if (pt) release_or_defer_buffer(ctx, pt->slot_meta_buf, pt->deferred_meta_node);
        }
        tbl->parts.clear();
    };

    for (uint32_t p = 0u; p < desc->n_parts; ++p) {
        const ftq_moe_part_desc &pd = desc->parts[p];
        ftq_status st = ftq_internal::validate_ext_struct(
            &pd, pd.struct_size, static_cast<uint32_t>(sizeof(ftq_moe_part_desc)), 4096u);
        if (st != FTQ_OK) {
            cleanup_parts();
            return st;
        }
        if (pd.reserved != 0u) {
            cleanup_parts();
            return FTQ_ERROR_INVALID_ARG;
        }
        if (pd.base.handle == 0u || pd.base.size == 0u) {
            cleanup_parts();
            return FTQ_ERROR_INVALID_ARG;
        }
        if (pd.offset > pd.base.size) {
            cleanup_parts();
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (pd.cls.struct_size != 0u) {
            if (pd.cls.struct_size != static_cast<uint32_t>(sizeof(ftq_moe_class_desc))) {
                cleanup_parts();
                return FTQ_ERROR_ABI_MISMATCH;
            }
            if (pd.cls.reserved[0] != 0u || pd.cls.reserved[1] != 0u ||
                (pd.cls.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
                cleanup_parts();
                return FTQ_ERROR_UNSUPPORTED;
            }
        }
        uint64_t abs_off = 0ull;
        if (!safe_add_u64(pd.base.offset, pd.offset, &abs_off)) {
            cleanup_parts();
            return FTQ_ERROR_BAD_SHAPE;
        }
        ftq_vulkan_buffer part_buf = ftq_vulkan_buffer_make(
            reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(pd.base.handle)),
            static_cast<VkDeviceSize>(abs_off),
            static_cast<VkDeviceSize>(pd.base.size - pd.offset));
        const uint8_t *part_hdrs = desc->host_headers64 + size_t(p) * size_t(desc->n_slots) * 64u;
        std::unique_ptr<ftq_vulkan_moe_part> part;
        st = build_static_moe_part(
            ctx, desc->n_slots, part_hdrs, part_buf, pd.stride_bytes,
            (pd.cls.struct_size != 0u) ? &pd.cls : nullptr, &part);
        if (st != FTQ_OK) {
            cleanup_parts();
            return st;
        }
        tbl->parts.push_back(std::move(part));
    }

    fill_vk_moe_table_info(tbl.get(), 0u, out_info);
    *out_table = tbl.release();
    return FTQ_OK;
}

ftq_status vulkan_moe_table_get_info_impl(const void *ctx_impl, const void *table_impl,
                                          uint32_t part, ftq_moe_table_info *out_info) {
    const ftq_vulkan_ctx *ctx = static_cast<const ftq_vulkan_ctx *>(ctx_impl);
    const ftq_vulkan_moe_table *tbl = static_cast<const ftq_vulkan_moe_table *>(table_impl);
    if (!ctx || !tbl || tbl->owner != ctx || !out_info || part >= tbl->n_parts) {
        return FTQ_ERROR_INVALID_ARG;
    }
    fill_vk_moe_table_info(tbl, part, out_info);
    return FTQ_OK;
}

void vulkan_moe_table_destroy_impl(void *ctx_impl, void *table_impl) {
    (void)ctx_impl;
    ftq_vulkan_moe_table *tbl = static_cast<ftq_vulkan_moe_table *>(table_impl);
    if (!tbl) return;
    for (auto &pt : tbl->parts) {
        if (pt) release_or_defer_buffer(tbl->owner, pt->slot_meta_buf, pt->deferred_meta_node);
    }
    delete tbl;
}

ftq_status vulkan_moe_routed_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                           ftq_projection proj,
                                           const ftq_moe_routed_op *op, ftq_op_requirements *out_req,
                                           bool execute) {
    if (!ctx || !proj.table || !proj.table->impl || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_moe_routed_op)), 4096u));
    if (op->epilogue != nullptr) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
            op->epilogue, op->epilogue->struct_size,
            static_cast<uint32_t>(sizeof(ftq_epilogue)), 4096u));
    }

    const ftq_vulkan_moe_table *bundle = static_cast<const ftq_vulkan_moe_table *>(proj.table->impl);
    if (bundle->owner != ctx || proj.part >= bundle->n_parts) return FTQ_ERROR_INVALID_ARG;
    const ftq_vulkan_moe_part *tbl = bundle->parts[proj.part].get();

    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->reserved != 0u) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->x_dtype != FTQ_DTYPE_F32 || op->y_dtype != FTQ_DTYPE_F32) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->act_block_i8 != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->beta != 0.0f) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->prec_flags & ~(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return reject(((op->prec_flags & FTQ_PREC_ALLOW_W8A8) == 0u)
                          ? FTQ_ERROR_INVALID_ARG
                          : FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->flags & FTQ_MOE_MISSING_IS_ERROR) != 0u || op->status.handle != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->status.offset != 0u || op->status.size != 0u) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->output_mode != FTQ_MOE_OUT_SLOTS && op->output_mode != FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }

    const bool keep_rot_out = (op->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u;
    const ftq_epilogue *ep = op->epilogue;
    const ftq_vulkan_moe_part *tbl_gate = nullptr;
    bool is_glu = false;
    bool packed = false;
    uint32_t out_rows = tbl->rows;

    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        if (ep != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
        if ((op->flags & (FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT)) != 0u) {
            return reject(FTQ_ERROR_UNSUPPORTED);
        }
        if (op->y_slot_stride_bytes != 0ull) {
            return reject(FTQ_ERROR_UNSUPPORTED);
        }
        if (execute && op->probs.handle == 0u) return reject(FTQ_ERROR_INVALID_ARG);
        if (op->probs.handle == 0u && (op->probs.offset != 0u || op->probs.size != 0u)) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        if (op->residual.handle == 0u &&
            (op->residual.offset != 0u || op->residual.size != 0u || op->residual_row_stride_bytes != 0ull)) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
    } else {
        if (op->probs.handle != 0u || op->probs.offset != 0u || op->probs.size != 0u ||
            op->probs_slot_stride_bytes != 0ull || op->probs_token_stride_bytes != 0ull ||
            op->residual.handle != 0u || op->residual.offset != 0u || op->residual.size != 0u ||
            op->residual_row_stride_bytes != 0ull) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        if (ep != nullptr) {
            if (keep_rot_out) return reject(FTQ_ERROR_UNSUPPORTED);
            ftq_status est = validate_vk_epilogue_header(ep, true, !execute);
            if (est != FTQ_OK) return reject(est);
            if (ep->w_gate != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
            is_glu = (ep->glu_op != FTQ_GLU_NONE);
            packed = (ep->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
            if (!is_glu) {
                if (ep->gate_proj.table != nullptr || ep->gate_proj.part != 0u ||
                    ep->gate_bias_kind != FTQ_BIAS_NONE ||
                    ep->gate_bias.handle != 0u || ep->gate_bias.offset != 0u || ep->gate_bias.size != 0u ||
                    ep->gate_bias_row_stride_bytes != 0ull || ep->gate_bias_token_stride_bytes != 0ull ||
                    packed) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
            } else if (packed) {
                if (ep->gate_proj.table != nullptr || ep->gate_proj.part != 0u) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                if ((tbl->rows & 1u) != 0u || tbl->rows < 2u) return reject(FTQ_ERROR_BAD_SHAPE);
                out_rows = tbl->rows / 2u;
            } else {
                const ftq_projection &gp = ep->gate_proj;
                if (!gp.table || gp.table->owner_ctx != proj.table->owner_ctx || !gp.table->impl) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                const auto *bg = static_cast<const ftq_vulkan_moe_table *>(gp.table->impl);
                if (bg->owner != ctx || gp.part >= bg->n_parts) return reject(FTQ_ERROR_INVALID_ARG);
                tbl_gate = bg->parts[gp.part].get();
                if (tbl_gate->rows != tbl->rows || tbl_gate->cols != tbl->cols || bg->n_slots != bundle->n_slots) {
                    return reject(FTQ_ERROR_BAD_SHAPE);
                }
            }
        } else {
            if (keep_rot_out && !tbl->shared_rot_out) return reject(FTQ_ERROR_UNSUPPORTED);
            out_rows = keep_rot_out ? tbl->pr_max : tbl->rows;
        }
    }

    if (op->row_begin != 0u || (op->row_end != 0u && op->row_end != out_rows)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }

    ftq_vulkan_buffer ids_buf  = vk_buf_from_ftq_buf(op->ids);
    ftq_vulkan_buffer e2s_buf  = vk_buf_from_ftq_buf(op->expert_to_slot);
    ftq_vulkan_buffer x_buf    = vk_buf_from_ftq_buf(op->x);
    ftq_vulkan_buffer y_buf    = vk_buf_from_ftq_buf(op->y);

    ValidatedMoeDesc v{};
    bool x_y_overlap = false;
    ftq_moe_routed_op norm_op = *op;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        norm_op.y_slot_stride_bytes = 0ull;
        norm_op.y_token_stride_bytes = 0ull;
    }
    ftq_status vst = validate_moe_routed_and_buffers(
        ctx, bundle->n_slots, tbl, &norm_op, out_rows,
        ids_buf, e2s_buf, x_buf,
        (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? ftq_vulkan_buffer_null() : y_buf,
        execute, op->output_mode != FTQ_MOE_OUT_WEIGHTED_REDUCE,
        /*allow_packed_y=*/false, &v, &x_y_overlap);
    if (vst != FTQ_OK) return reject(vst);

    if (tbl_gate && v.n_tokens > 0u && y_buf.buffer != VK_NULL_HANDLE &&
        op->output_mode == FTQ_MOE_OUT_SLOTS) {
        vst = check_blob_dst_overlap_vk(tbl_gate->blob_buf, y_buf, v.y_span);
        if (vst != FTQ_OK) return reject(vst);
    }

    ResolvedVkBias rb{}, rgb{};
    if (ep != nullptr) {
        const uint32_t n_expert_entries = (v.n_logical_experts > 0u) ? v.n_logical_experts : bundle->n_slots;
        vst = validate_vk_bias_spec(
            ctx, ep->bias_kind, vk_buf_from_ftq_buf(ep->bias),
            ep->bias_row_stride_bytes, ep->bias_token_stride_bytes,
            out_rows, v.n_tokens ? v.n_tokens : 1u, v.top_k, n_expert_entries, true, &rb, !execute);
        if (vst != FTQ_OK) return reject(vst);
        vst = validate_vk_bias_spec(
            ctx, ep->gate_bias_kind, vk_buf_from_ftq_buf(ep->gate_bias),
            ep->gate_bias_row_stride_bytes, ep->gate_bias_token_stride_bytes,
            out_rows, v.n_tokens ? v.n_tokens : 1u, v.top_k, n_expert_entries, true, &rgb, !execute);
        if (vst != FTQ_OK) return reject(vst);

        if (y_buf.buffer != VK_NULL_HANDLE && rb.buf.buffer == y_buf.buffer &&
            ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y_buf.offset, v.y_span)) {
            if (!(rb.buf.offset == y_buf.offset && rb.kind == FTQ_BIAS_FULL && !is_glu &&
                  rb.row_stride_elems == v.y_slot_s && rb.tok_stride_elems == v.y_tok_s)) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
        }
        if (y_buf.buffer != VK_NULL_HANDLE && rgb.buf.buffer == y_buf.buffer &&
            ftq_internal::byte_ranges_overlap(rgb.buf.offset, rgb.span_bytes, y_buf.offset, v.y_span)) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
    }

    uint64_t p_slot_b = 0ull, p_tok_b = 0ull, res_row_b = 0ull, y_row_b = 0ull;
    uint64_t p_span = 0ull, wy_span = 0ull, res_span = 0ull;
    ftq_vulkan_buffer probs_buf = vk_buf_from_ftq_buf(op->probs);
    ftq_vulkan_buffer res_buf   = vk_buf_from_ftq_buf(op->residual);
    const bool has_res = (res_buf.buffer != VK_NULL_HANDLE);

    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        if ((op->probs_slot_stride_bytes & 3ull) != 0ull ||
            (op->probs_token_stride_bytes & 3ull) != 0ull ||
            (op->residual_row_stride_bytes & 3ull) != 0ull ||
            (op->y_token_stride_bytes & 3ull) != 0ull) {
            return reject(FTQ_ERROR_BAD_ALIGNMENT);
        }
        p_slot_b = op->probs_slot_stride_bytes ? op->probs_slot_stride_bytes : sizeof(float);
        uint64_t min_ptok_b = 0ull;
        if (p_slot_b < sizeof(float) || !safe_mul_u64(v.top_k, p_slot_b, &min_ptok_b)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        p_tok_b = op->probs_token_stride_bytes ? op->probs_token_stride_bytes : min_ptok_b;
        if (p_tok_b < min_ptok_b) return reject(FTQ_ERROR_INVALID_ARG);
        if ((p_slot_b / 4ull) > UINT32_MAX || (p_tok_b / 4ull) > UINT32_MAX) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }

        const uint64_t min_row_b = uint64_t(tbl->rows) * sizeof(float);
        res_row_b = op->residual_row_stride_bytes ? op->residual_row_stride_bytes : min_row_b;
        y_row_b   = op->y_token_stride_bytes ? op->y_token_stride_bytes : min_row_b;
        if (y_row_b < min_row_b) return reject(FTQ_ERROR_INVALID_ARG);
        if ((y_row_b / 4ull) > UINT32_MAX || (res_row_b / 4ull) > UINT32_MAX) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        if (has_res && res_row_b < min_row_b) return reject(FTQ_ERROR_INVALID_ARG);

        if (v.n_tokens > 0u) {
            uint64_t t0 = 0ull, t1 = 0ull, t2 = 0ull;
            if (!safe_mul_u64(v.n_tokens - 1u, p_tok_b, &t0) ||
                !safe_mul_u64(v.top_k - 1u, p_slot_b, &t1) ||
                !safe_add_u64(t0, t1, &t2) ||
                !safe_add_u64(t2, sizeof(float), &p_span) ||
                !safe_mul_u64(v.n_tokens - 1u, y_row_b, &t0) ||
                !safe_add_u64(t0, min_row_b, &wy_span)) {
                return reject(FTQ_ERROR_BAD_SHAPE);
            }
            if (p_span > ctx->info.max_storage_buffer_range ||
                wy_span > ctx->info.max_storage_buffer_range) {
                return reject(FTQ_ERROR_BAD_SHAPE);
            }
            if (probs_buf.buffer != VK_NULL_HANDLE) {
                if ((probs_buf.offset & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
                if (p_span > probs_buf.size) return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            } else if (execute) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            if (y_buf.buffer != VK_NULL_HANDLE) {
                if ((y_buf.offset & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
                if (wy_span > y_buf.size) return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
                vst = check_blob_dst_overlap_vk(tbl->blob_buf, y_buf, wy_span);
                if (vst != FTQ_OK) return reject(vst);
                if (probs_buf.buffer != VK_NULL_HANDLE && y_buf.buffer == probs_buf.buffer &&
                    ftq_internal::byte_ranges_overlap(y_buf.offset, wy_span, probs_buf.offset, p_span)) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                if (ids_buf.buffer != VK_NULL_HANDLE && y_buf.buffer == ids_buf.buffer &&
                    ftq_internal::byte_ranges_overlap(y_buf.offset, wy_span, ids_buf.offset, v.ids_span)) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                if (v.n_logical_experts > 0u && e2s_buf.buffer != VK_NULL_HANDLE &&
                    y_buf.buffer == e2s_buf.buffer &&
                    ftq_internal::byte_ranges_overlap(y_buf.offset, wy_span, e2s_buf.offset, v.e2s_span)) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
            } else if (execute) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            if (has_res) {
                if ((res_buf.offset & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
                if (!safe_mul_u64(v.n_tokens - 1u, res_row_b, &t0) ||
                    !safe_add_u64(t0, min_row_b, &res_span)) {
                    return reject(FTQ_ERROR_BAD_SHAPE);
                }
                if (res_span > ctx->info.max_storage_buffer_range) return reject(FTQ_ERROR_BAD_SHAPE);
                if (res_span > res_buf.size) return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
                if (y_buf.buffer != VK_NULL_HANDLE && y_buf.buffer == res_buf.buffer &&
                    ftq_internal::byte_ranges_overlap(y_buf.offset, wy_span, res_buf.offset, res_span)) {
                    if (!(res_buf.offset == y_buf.offset && res_row_b == y_row_b)) {
                        return reject(FTQ_ERROR_INVALID_ARG);
                    }
                }
            }
        }
    }

    if (out_req) {
        size_t ws_bytes = 0u, ws_align = 0u;
        ftq_status wst = compute_moe_workspace_size(ctx, tbl, v.n_pairs, &ws_bytes, &ws_align);
        if (wst != FTQ_OK) return reject(wst);
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE)
            ? FTQ_PATH_WEIGHTED_REDUCE
            : FTQ_PATH_F32;
        out_req->scratch_bytes = ws_bytes;
        out_req->scratch_align = ws_align;
    }

    if (!execute) return FTQ_OK;
    if (v.n_tokens == 0u) return FTQ_OK;

    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        const uint64_t tmp_bytes = uint64_t(v.n_pairs) * tbl->rows * sizeof(float);
        ftq_vulkan_buffer tmp_y{};
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, tmp_bytes, 16u, &tmp_y));
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
            enc, bundle->n_slots, tbl, v, ids_buf, e2s_buf, x_buf, tmp_y,
            tbl->rows, v.top_k * tbl->rows, tmp_bytes, false));

        encoder_compute_barrier(enc);

        auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
            if (b.buffer == VK_NULL_HANDLE) {
                return make_ssbo_binding(
                    ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                    ctx->dummy_buf.size, 4u, out_b);
            }
            return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
        };

        SsboBinding sb_tmpy{}, sb_probs{}, sb_res{}, sb_ids{}, sb_e2s{}, sb_smeta{}, sb_y{};
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, tmp_y, tmp_bytes, 16u, &sb_tmpy));
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, probs_buf, p_span, 4u, &sb_probs));
        FTQ_VK_RETURN_IF_ERR(bind_or_dummy(res_buf, has_res ? res_span : 4ull, &sb_res));
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, ids_buf, v.ids_span, 4u, &sb_ids));
        FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s_buf, v.e2s_span, &sb_e2s));
        ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(
            tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, smeta_buf, smeta_buf.size, 16u, &sb_smeta));
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_buf, wy_span, 4u, &sb_y));

        struct RedPush {
            uint32_t tmp_y_off_elems;
            uint32_t probs_off_elems;
            uint32_t res_off_elems;
            uint32_t ids_off_elems;
            uint32_t e2s_off_elems;
            uint32_t y_off_elems;
            uint32_t rows;
            uint32_t n_tokens;
            uint32_t top_k;
            uint32_t n_slots;
            uint32_t n_logical;
            uint32_t ids_slot_s;
            uint32_t ids_tok_s;
            uint32_t probs_slot_s;
            uint32_t probs_tok_s;
            uint32_t res_row_s;
            uint32_t y_row_s;
            uint32_t has_residual;
        } rpush{};
        rpush.tmp_y_off_elems = sb_tmpy.byte_delta / 4u;
        rpush.probs_off_elems = sb_probs.byte_delta / 4u;
        rpush.res_off_elems   = sb_res.byte_delta / 4u;
        rpush.ids_off_elems   = sb_ids.byte_delta / 4u;
        rpush.e2s_off_elems   = sb_e2s.byte_delta / 4u;
        rpush.y_off_elems     = sb_y.byte_delta / 4u;
        rpush.rows            = tbl->rows;
        rpush.n_tokens        = v.n_tokens;
        rpush.top_k           = v.top_k;
        rpush.n_slots         = bundle->n_slots;
        rpush.n_logical       = v.n_logical_experts;
        rpush.ids_slot_s      = v.ids_slot_s;
        rpush.ids_tok_s       = v.ids_tok_s;
        rpush.probs_slot_s    = static_cast<uint32_t>(p_slot_b / 4ull);
        rpush.probs_tok_s     = static_cast<uint32_t>(p_tok_b / 4ull);
        rpush.res_row_s       = static_cast<uint32_t>(res_row_b / 4ull);
        rpush.y_row_s         = static_cast<uint32_t>(y_row_b / 4ull);
        rpush.has_residual    = has_res ? 1u : 0u;

        static_assert(sizeof(rpush) <= 128u && (sizeof(rpush) & 3u) == 0u, "moe_weighted_reduce push");
        VkDescriptorBufferInfo rbinds[7] = {
            sb_tmpy.info, sb_probs.info, sb_res.info, sb_ids.info,
            sb_e2s.info, sb_smeta.info, sb_y.info
        };
        const uint32_t gy = std::min(v.n_tokens, ctx->max_workgroup_count[1]);
        return encoder_bind_and_dispatch(
            enc, ShaderId::MoeWeightedReduce, LayoutKind::Core8,
            nullptr, 0u, rbinds, 7u, &rpush, sizeof(rpush),
            (tbl->rows + 255u) / 256u, gy, 1u);
    }

    if (ep == nullptr) {
        ftq_vulkan_buffer b_totals{};
        if (x_y_overlap) {
            const uint64_t tmp_bytes = uint64_t(v.n_pairs) * out_rows * sizeof(float);
            ftq_vulkan_buffer y_tmp{};
            FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, tmp_bytes, 16u, &y_tmp));
            FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
                enc, bundle->n_slots, tbl, v, ids_buf, e2s_buf, x_buf, y_tmp,
                out_rows, v.top_k * out_rows, tmp_bytes, keep_rot_out, &b_totals));
            encoder_compute_barrier(enc);
            ftq_epilogue copy_ep{};
            ftq_epilogue_init(&copy_ep);
            copy_ep.glu_op = FTQ_GLU_NONE;
            copy_ep.bias_kind = FTQ_BIAS_NONE;
            copy_ep.gate_bias_kind = FTQ_BIAS_NONE;
            ResolvedVkBias no_bias{};
            ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(
                tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
            FTQ_VK_RETURN_IF_ERR(encode_vk_epilogue_dispatch(
                enc, &copy_ep, true, out_rows, v.n_tokens, v.top_k, bundle->n_slots, v.n_logical_experts,
                y_tmp, out_rows, v.top_k * out_rows, tmp_bytes,
                ftq_vulkan_buffer_null(), 0u, 0u, 0ull,
                no_bias, no_bias,
                ids_buf, v.ids_slot_s, v.ids_tok_s, v.ids_span,
                e2s_buf, v.e2s_span, smeta_buf,
                y_buf, v.y_slot_s, v.y_tok_s, v.y_span));
        } else {
            FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
                enc, bundle->n_slots, tbl, v, ids_buf, e2s_buf, x_buf, y_buf,
                v.y_slot_s, v.y_tok_s, v.y_span, keep_rot_out, &b_totals));
        }
        if ((op->flags & FTQ_MOE_SKIP_MISSING) == 0u) {
            encoder_compute_barrier(enc);
            FTQ_VK_RETURN_IF_ERR(dispatch_moe_zero_missing(
                enc, bundle->n_slots, tbl, v, out_rows, ids_buf, e2s_buf, y_buf,
                v.y_slot_s, v.y_tok_s, v.y_span, b_totals));
        }
        return FTQ_OK;
    }

    if (!is_glu && ep->bias_kind == FTQ_BIAS_NONE && !x_y_overlap) {
        ftq_vulkan_buffer b_totals{};
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
            enc, bundle->n_slots, tbl, v, ids_buf, e2s_buf, x_buf, y_buf,
            v.y_slot_s, v.y_tok_s, v.y_span, false, &b_totals));
        if ((op->flags & FTQ_MOE_SKIP_MISSING) == 0u) {
            encoder_compute_barrier(enc);
            FTQ_VK_RETURN_IF_ERR(dispatch_moe_zero_missing(
                enc, bundle->n_slots, tbl, v, out_rows, ids_buf, e2s_buf, y_buf,
                v.y_slot_s, v.y_tok_s, v.y_span, b_totals));
        }
        return FTQ_OK;
    }

    const bool need_tmp_up = is_glu || x_y_overlap ||
        (rb.buf.buffer == y_buf.buffer &&
         ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y_buf.offset, v.y_span));
    ftq_vulkan_buffer y_up = y_buf;
    uint32_t y_up_slot_s = v.y_slot_s;
    uint32_t y_up_tok_s  = v.y_tok_s;
    uint64_t y_up_span   = v.y_span;
    if (need_tmp_up) {
        y_up_span = uint64_t(v.n_pairs) * tbl->rows * sizeof(float);
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, y_up_span, 16u, &y_up));
        y_up_slot_s = tbl->rows;
        y_up_tok_s  = v.top_k * tbl->rows;
    }
    ftq_vulkan_buffer b_totals{};
    FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
        enc, bundle->n_slots, tbl, v, ids_buf, e2s_buf, x_buf, y_up,
        y_up_slot_s, y_up_tok_s, y_up_span, false, &b_totals));

    ftq_vulkan_buffer y_gate = ftq_vulkan_buffer_null();
    uint32_t y_gate_slot_s = out_rows;
    uint32_t y_gate_tok_s  = v.top_k * out_rows;
    uint64_t y_gate_span   = 0ull;
    if (tbl_gate != nullptr) {
        y_gate_span = uint64_t(v.n_pairs) * out_rows * sizeof(float);
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, y_gate_span, 16u, &y_gate));
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
            enc, bundle->n_slots, tbl_gate, v, ids_buf, e2s_buf, x_buf, y_gate,
            y_gate_slot_s, y_gate_tok_s, y_gate_span, false));
    }

    encoder_compute_barrier(enc);
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(
        tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(encode_vk_epilogue_dispatch(
        enc, ep, true, out_rows, v.n_tokens, v.top_k, bundle->n_slots, v.n_logical_experts,
        y_up, y_up_slot_s, y_up_tok_s, y_up_span,
        y_gate, y_gate_slot_s, y_gate_tok_s, y_gate_span,
        rb, rgb,
        ids_buf, v.ids_slot_s, v.ids_tok_s, v.ids_span,
        e2s_buf, v.e2s_span, smeta_buf,
        y_buf, v.y_slot_s, v.y_tok_s, v.y_span));
    if ((op->flags & FTQ_MOE_SKIP_MISSING) == 0u) {
        encoder_compute_barrier(enc);
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_zero_missing(
            enc, bundle->n_slots, tbl, v, out_rows, ids_buf, e2s_buf, y_buf,
            v.y_slot_s, v.y_tok_s, v.y_span,
            (tbl_gate == nullptr) ? b_totals : ftq_vulkan_buffer_null()));
    }
    return FTQ_OK;
}

} // namespace ftq_vulkan_internal
