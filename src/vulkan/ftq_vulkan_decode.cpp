// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

using namespace ftq_vulkan_internal;

namespace {

ftq_status check_blob_dst_overlap(const ftq_vulkan_tensor *w, ftq_vulkan_buffer dst, uint64_t dst_span) {
    if (w->blob_buf.buffer == dst.buffer &&
        ftq_internal::byte_ranges_overlap(w->blob_buf.offset, w->blob_buf.size, dst.offset, dst_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    return FTQ_OK;
}

ftq_status encode_decode_impl(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                              ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes,
                              uint32_t decode_flags, bool is_f16) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;
    if (is_f16 && (!ctx->info.active_features.storage_buffer_16bit ||
                   !ctx->info.active_features.shader_float16)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile && padded) return FTQ_ERROR_UNSUPPORTED;

    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const size_t elem_size = is_f16 ? sizeof(uint16_t) : sizeof(float);

    uint64_t dst_span = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(
        ctx, dst, out_rows, out_cols, elem_size, dst_row_stride_bytes, elem_size, &dst_span));
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap(w, dst, dst_span));

    const uint32_t stride_elems = (dst_row_stride_bytes == 0)
        ? out_cols
        : static_cast<uint32_t>(static_cast<size_t>(dst_row_stride_bytes) / elem_size);

    SsboBinding b_blob{}, b_lut{}, b_dst{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, w->blob_buf, w->blob_buf.size, 8u, &b_blob));
    if (w->is_custom_lut) {
        b_lut = b_blob;
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
            ctx->builtin_lut_buf.size, 4u, &b_lut));
    }
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, dst, dst_span, elem_size, &b_dst));

    const uint32_t sg32 = use_sg32_vk(ctx) ? 1u : 0u;

    if (w->is_row_tile) {
        SsboBinding b_dummy{};
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
            ctx->dummy_buf.size, 4u, &b_dummy));

        ftq_vulkan_buffer tmp_f32{};
        SsboBinding b_tmp{};
        if (is_f16) {
            uint64_t tmp_bytes = static_cast<uint64_t>(w->fmt.rows) * w->fmt.cols * sizeof(float);
            FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, tmp_bytes, 16u, &tmp_f32));
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, tmp_f32, tmp_bytes, 4u, &b_tmp));
        }

        uint32_t specs[3] = {sg32, 1u, 0u};
        struct Push {
            uint32_t payload_byte_off;
            uint32_t scales_byte_off;
            uint32_t lut_byte_off;
            uint32_t signs_in_byte_off;
            uint32_t row_meta_byte_off;
            uint32_t row_ids_off_elems;
            uint32_t dst_off_elems;
            uint32_t rows;
            uint32_t cols;
            uint32_t padded_cols;
            uint32_t dst_stride_elems;
            uint32_t n_rows_gather;
            uint32_t flags;
            uint32_t static_nc;
            uint32_t static_fb;
            float    static_fine_delta;
            uint32_t lut_shift;
            uint32_t lut_mask;
            uint32_t scale_kind;
            uint32_t lut_kind;
            uint32_t blob_words;
        } push{};
        static_assert(sizeof(push) <= 128u && (sizeof(push) % 4u) == 0u, "RowTile decode push");
        push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
        push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
        push.lut_byte_off = w->is_custom_lut
            ? (b_blob.byte_delta + static_cast<uint32_t>(w->lut_rel_off))
            : builtin_lut_u32_offset(w->fmt.lut_kind, w->fmt.lut_id);
        push.signs_in_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->signs_in_rel_off);
        push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
        push.dst_off_elems = is_f16 ? (b_tmp.byte_delta / 4u) : static_cast<uint32_t>(b_dst.byte_delta / elem_size);
        push.rows = w->fmt.rows;
        push.cols = w->fmt.cols;
        push.padded_cols = w->pc;
        push.dst_stride_elems = is_f16 ? w->fmt.cols : stride_elems;
        push.n_rows_gather = w->fmt.rows;
        push.flags = keep_rot ? (w->fmt.flags & ~FTQ_FLAG_ROT_IN_128) : w->fmt.flags;
        push.static_nc = w->static_nc;
        push.static_fb = w->static_fb;
        push.static_fine_delta = w->static_fine_delta;
        push.lut_shift = w->lut_shift;
        push.lut_mask = w->lut_mask;
        push.scale_kind = w->fmt.scale_kind;
        push.lut_kind = w->fmt.lut_kind;
        push.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);
        VkDescriptorBufferInfo binds[4] = {b_blob.info, b_lut.info, b_dummy.info, is_f16 ? b_tmp.info : b_dst.info};
        uint32_t gy = std::min((w->fmt.rows + 7u) / 8u, ctx->max_workgroup_count[1]);
        FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
            enc, ShaderId::GetRows, LayoutKind::Core8,
            specs, 3u, binds, 4u, &push, sizeof(push),
            (w->pc + 127u) / 128u, gy, 1u));
        if (is_f16) {
            encoder_compute_barrier(enc);
            return encode_vk_copy_pad_2d(
                enc, tmp_f32, w->fmt.cols, dst, stride_elems,
                w->fmt.cols, w->fmt.cols, w->fmt.rows, false, true);
        }
        return FTQ_OK;
    }

    const bool unrot_in = (!keep_rot && w->has_rot_in);
    const bool unrot_out = (!keep_rot && w->has_rot_out);

    struct DecodePush {
        uint32_t payload_byte_off;
        uint32_t scales_byte_off;
        uint32_t lut_byte_off;
        uint32_t signs_in_byte_off;
        uint32_t row_meta_byte_off;
        uint32_t dst_off_elems;
        uint32_t out_rows;
        uint32_t out_cols;
        uint32_t dst_stride_elems;
        uint32_t tiles_per_row;
        uint32_t flags;
        uint32_t static_nc;
        uint32_t static_fb;
        float    static_fine_delta;
        uint32_t lut_shift;
        uint32_t lut_mask;
        uint32_t scale_kind;
        uint32_t lut_kind;
        uint32_t blob_words;
    } push{};
    static_assert(sizeof(push) <= 128u && (sizeof(push) % 4u) == 0u, "DecodePush");

    push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
    push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
    push.lut_byte_off = w->is_custom_lut
        ? (b_blob.byte_delta + static_cast<uint32_t>(w->lut_rel_off))
        : builtin_lut_u32_offset(w->fmt.lut_kind, w->fmt.lut_id);
    push.signs_in_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->signs_in_rel_off);
    push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
    push.tiles_per_row = w->pc / 16u;
    push.flags = w->fmt.flags;
    push.static_nc = w->static_nc;
    push.static_fb = w->static_fb;
    push.static_fine_delta = w->static_fine_delta;
    push.lut_shift = w->lut_shift;
    push.lut_mask = w->lut_mask;
    push.scale_kind = w->fmt.scale_kind;
    push.lut_kind = w->fmt.lut_kind;
    push.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);

    const uint32_t dec_gy = std::min(w->pr / 16u, ctx->max_workgroup_count[1]);
    if (!unrot_out) {
        push.dst_off_elems = static_cast<uint32_t>(b_dst.byte_delta / elem_size);
        push.out_rows = out_rows;
        push.out_cols = out_cols;
        push.dst_stride_elems = stride_elems;
        uint32_t specs[2] = {sg32, unrot_in ? 1u : 0u};
        VkDescriptorBufferInfo binds[3] = {b_blob.info, b_lut.info, b_dst.info};
        return encoder_bind_and_dispatch(
            enc, is_f16 ? ShaderId::DecodeF16 : ShaderId::DecodeF32, LayoutKind::Core8,
            specs, 2u, binds, 3u, &push, sizeof(push),
            (push.tiles_per_row + 7u) / 8u, dec_gy, 1u);
    }

    // Need scratch [pr, pc] F32 followed by column-wise FWHT-128 + crop
    uint64_t scratch_bytes = static_cast<uint64_t>(w->pr) * w->pc * sizeof(float);
    ftq_vulkan_buffer scratch{};
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, scratch_bytes, 16u, &scratch));
    SsboBinding b_scr{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, scratch, scratch_bytes, 4u, &b_scr));

    push.dst_off_elems = b_scr.byte_delta / 4u;
    push.out_rows = w->pr;
    push.out_cols = w->pc;
    push.dst_stride_elems = w->pc;
    uint32_t specs_dec[2] = {sg32, unrot_in ? 1u : 0u};
    VkDescriptorBufferInfo binds_dec[3] = {b_blob.info, b_lut.info, b_scr.info};
    FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
        enc, ShaderId::DecodeF32, LayoutKind::Core8,
        specs_dec, 2u, binds_dec, 3u, &push, sizeof(push),
        (push.tiles_per_row + 7u) / 8u, dec_gy, 1u));

    encoder_compute_barrier(enc);

    struct ColPush {
        uint32_t signs_out_byte_off;
        uint32_t src_off_elems;
        uint32_t dst_off_elems;
        uint32_t pr;
        uint32_t pc_cols;
        uint32_t out_rows;
        uint32_t out_cols;
        uint32_t dst_stride_elems;
    } cpush{};
    static_assert(sizeof(cpush) <= 128u && (sizeof(cpush) % 4u) == 0u, "ColPush");
    cpush.signs_out_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->signs_out_rel_off);
    cpush.src_off_elems = b_scr.byte_delta / 4u;
    cpush.dst_off_elems = static_cast<uint32_t>(b_dst.byte_delta / elem_size);
    cpush.pr = w->pr;
    cpush.pc_cols = w->pc;
    cpush.out_rows = out_rows;
    cpush.out_cols = out_cols;
    cpush.dst_stride_elems = stride_elems;

    VkDescriptorBufferInfo binds_col[3] = {b_blob.info, b_scr.info, b_dst.info};
    const uint32_t col_gy = std::min((w->pc + 15u) / 16u, ctx->max_workgroup_count[1]);
    return encoder_bind_and_dispatch(
        enc, is_f16 ? ShaderId::Fwht128ColsF16 : ShaderId::Fwht128ColsF32, LayoutKind::Core8,
        &sg32, 1u, binds_col, 3u, &cpush, sizeof(cpush),
        w->pr / 128u, col_gy, 1u);
}

ftq_status encode_dequant_i8_impl(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                   ftq_vulkan_buffer dst_q8, ptrdiff_t dst_row_stride_bytes,
                                   ftq_vulkan_buffer dst_scales, uint32_t decode_flags) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;
    if (!ctx->info.active_features.storage_buffer_8bit || !ctx->info.active_features.shader_int8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;

    uint64_t q8_span = 0u, sc_span = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(
        ctx, dst_q8, out_rows, out_cols, sizeof(int8_t), dst_row_stride_bytes, 1u, &q8_span));
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(
        ctx, dst_scales, out_rows, 1u, sizeof(float), 0, 4u, &sc_span));
    if (dst_q8.buffer == dst_scales.buffer &&
        ftq_internal::byte_ranges_overlap(dst_q8.offset, q8_span, dst_scales.offset, sc_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap(w, dst_q8, q8_span));
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap(w, dst_scales, sc_span));

    const uint32_t dst_stride_bytes = (dst_row_stride_bytes == 0)
        ? out_cols
        : static_cast<uint32_t>(dst_row_stride_bytes);

    SsboBinding b_blob{}, b_lut{}, b_params{}, b_q8{}, b_sc{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, w->blob_buf, w->blob_buf.size, 8u, &b_blob));
    if (w->is_custom_lut) {
        b_lut = b_blob;
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
            ctx->builtin_lut_buf.size, 4u, &b_lut));
    }
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, dst_q8, q8_span, 1u, &b_q8));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, dst_scales, sc_span, 4u, &b_sc));

    uint64_t params_bytes = static_cast<uint64_t>(out_rows) * 16u;
    ftq_vulkan_buffer params_buf{};
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, params_bytes, 16u, &params_buf));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, params_buf, params_bytes, 16u, &b_params));

    const uint32_t sg32 = use_sg32_vk(ctx) ? 1u : 0u;
    const uint32_t lut_off = w->is_custom_lut
        ? (b_blob.byte_delta + static_cast<uint32_t>(w->lut_rel_off))
        : builtin_lut_u32_offset(w->fmt.lut_kind, w->fmt.lut_id);

    struct PrePush {
        uint32_t payload_byte_off;
        uint32_t scales_byte_off;
        uint32_t lut_byte_off;
        uint32_t row_meta_byte_off;
        uint32_t out_rows;
        uint32_t out_cols;
        uint32_t padded_tiles_per_row;
        uint32_t flags;
        uint32_t static_nc;
        uint32_t static_fb;
        float    static_fine_delta;
        uint32_t lut_shift;
        uint32_t lut_mask;
        uint32_t scale_kind;
        uint32_t lut_kind;
        uint32_t verify_overflow;
        uint32_t blob_words;
    } ppush{};
    static_assert(sizeof(ppush) <= 128u && (sizeof(ppush) % 4u) == 0u, "PrePush");
    ppush.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
    ppush.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
    ppush.lut_byte_off = lut_off;
    ppush.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
    ppush.out_rows = out_rows;
    ppush.out_cols = out_cols;
    ppush.padded_tiles_per_row = w->pc / 16u;
    ppush.flags = w->fmt.flags;
    ppush.static_nc = w->static_nc;
    ppush.static_fb = w->static_fb;
    ppush.static_fine_delta = w->static_fine_delta;
    ppush.lut_shift = w->lut_shift;
    ppush.lut_mask = w->lut_mask;
    ppush.scale_kind = w->fmt.scale_kind;
    ppush.lut_kind = w->fmt.lut_kind;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    ppush.verify_overflow = 1u;
#else
    ppush.verify_overflow = 0u;
#endif
    ppush.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);

    VkDescriptorBufferInfo binds_pre[3] = {b_blob.info, b_lut.info, b_params.info};
    uint32_t pre_gx = std::min((out_rows + 15u) / 16u, ctx->max_workgroup_count[0]);
    FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
        enc, ShaderId::PrecomputeI8RowParams, LayoutKind::Core8,
        &sg32, 1u, binds_pre, 3u, &ppush, sizeof(ppush),
        pre_gx, 1u, 1u));

    encoder_compute_barrier(enc);

    struct DecI8Push {
        uint32_t payload_byte_off;
        uint32_t lut_byte_off;
        uint32_t row_meta_byte_off;
        uint32_t out_q_byte_off;
        uint32_t out_scales_off_elems;
        uint32_t out_rows;
        uint32_t out_cols;
        uint32_t dst_stride_bytes;
        uint32_t padded_tiles_per_row;
        uint32_t flags;
        uint32_t static_nc;
        uint32_t static_fb;
        float    static_fine_delta;
        uint32_t lut_shift;
        uint32_t lut_mask;
        uint32_t lut_kind;
        uint32_t blob_words;
    } dpush{};
    static_assert(sizeof(dpush) <= 128u && (sizeof(dpush) % 4u) == 0u, "DecI8Push");
    dpush.payload_byte_off = ppush.payload_byte_off;
    dpush.lut_byte_off = lut_off;
    dpush.row_meta_byte_off = ppush.row_meta_byte_off;
    dpush.out_q_byte_off = b_q8.byte_delta;
    dpush.out_scales_off_elems = b_sc.byte_delta / 4u;
    dpush.out_rows = out_rows;
    dpush.out_cols = out_cols;
    dpush.dst_stride_bytes = dst_stride_bytes;
    dpush.padded_tiles_per_row = w->pc / 16u;
    dpush.flags = w->fmt.flags;
    dpush.static_nc = w->static_nc;
    dpush.static_fb = w->static_fb;
    dpush.static_fine_delta = w->static_fine_delta;
    dpush.lut_shift = w->lut_shift;
    dpush.lut_mask = w->lut_mask;
    dpush.lut_kind = w->fmt.lut_kind;
    dpush.blob_words = ppush.blob_words;

    uint32_t valid_tiles = (out_cols + 15u) / 16u;
    uint32_t dec_gy = std::min((out_rows + 15u) / 16u, ctx->max_workgroup_count[1]);
    VkDescriptorBufferInfo binds_dec[5] = {b_blob.info, b_lut.info, b_params.info, b_q8.info, b_sc.info};
    return encoder_bind_and_dispatch(
        enc, ShaderId::DecodeI8, LayoutKind::Core8,
        &sg32, 1u, binds_dec, 5u, &dpush, sizeof(dpush),
        (valid_tiles + 7u) / 8u, dec_gy, 1u);
}

ftq_status encode_get_rows_f32_impl(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                     ftq_vulkan_buffer row_ids, uint32_t n_rows,
                                     ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    if (w->has_rot_out) return FTQ_ERROR_UNSUPPORTED;
    if (n_rows == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;

    uint64_t ids_span = 0u, dst_span = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, row_ids, n_rows, 1u, sizeof(int32_t), 0, 4u, &ids_span));
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, dst, n_rows, w->fmt.cols, sizeof(float), dst_row_stride_bytes, 4u, &dst_span));
    if (row_ids.buffer == dst.buffer &&
        ftq_internal::byte_ranges_overlap(row_ids.offset, ids_span, dst.offset, dst_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap(w, dst, dst_span));

    SsboBinding b_blob{}, b_lut{}, b_ids{}, b_dst{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, w->blob_buf, w->blob_buf.size, 8u, &b_blob));
    if (w->is_custom_lut) {
        b_lut = b_blob;
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
            ctx->builtin_lut_buf.size, 4u, &b_lut));
    }
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, row_ids, ids_span, 4u, &b_ids));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, dst, dst_span, 4u, &b_dst));

    const uint32_t stride_elems = (dst_row_stride_bytes == 0)
        ? w->fmt.cols
        : static_cast<uint32_t>(static_cast<size_t>(dst_row_stride_bytes) / sizeof(float));

    uint32_t specs[3] = {use_sg32_vk(ctx) ? 1u : 0u, w->is_row_tile ? 1u : 0u, 1u};
    struct Push {
        uint32_t payload_byte_off;
        uint32_t scales_byte_off;
        uint32_t lut_byte_off;
        uint32_t signs_in_byte_off;
        uint32_t row_meta_byte_off;
        uint32_t row_ids_off_elems;
        uint32_t dst_off_elems;
        uint32_t rows;
        uint32_t cols;
        uint32_t padded_cols;
        uint32_t dst_stride_elems;
        uint32_t n_rows_gather;
        uint32_t flags;
        uint32_t static_nc;
        uint32_t static_fb;
        float    static_fine_delta;
        uint32_t lut_shift;
        uint32_t lut_mask;
        uint32_t scale_kind;
        uint32_t lut_kind;
        uint32_t blob_words;
    } push{};
    static_assert(sizeof(push) <= 128u && (sizeof(push) % 4u) == 0u, "GetRows push");
    push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
    push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
    push.lut_byte_off = w->is_custom_lut
        ? (b_blob.byte_delta + static_cast<uint32_t>(w->lut_rel_off))
        : builtin_lut_u32_offset(w->fmt.lut_kind, w->fmt.lut_id);
    push.signs_in_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->signs_in_rel_off);
    push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
    push.row_ids_off_elems = b_ids.byte_delta / 4u;
    push.dst_off_elems = b_dst.byte_delta / 4u;
    push.rows = w->fmt.rows;
    push.cols = w->fmt.cols;
    push.padded_cols = w->pc;
    push.dst_stride_elems = stride_elems;
    push.n_rows_gather = n_rows;
    push.flags = w->fmt.flags;
    push.static_nc = w->static_nc;
    push.static_fb = w->static_fb;
    push.static_fine_delta = w->static_fine_delta;
    push.lut_shift = w->lut_shift;
    push.lut_mask = w->lut_mask;
    push.scale_kind = w->fmt.scale_kind;
    push.lut_kind = w->fmt.lut_kind;
    push.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);

    VkDescriptorBufferInfo binds[4] = {b_blob.info, b_lut.info, b_ids.info, b_dst.info};
    uint32_t gy = std::min((n_rows + 7u) / 8u, ctx->max_workgroup_count[1]);
    return encoder_bind_and_dispatch(
        enc, ShaderId::GetRows, LayoutKind::Core8,
        specs, 3u, binds, 4u, &push, sizeof(push),
        (w->pc + 127u) / 128u, gy, 1u);
}

} // namespace

namespace ftq_vulkan_internal {

ftq_status vulkan_get_rows_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                         const ftq_vulkan_tensor *w,
                                         const ftq_get_rows_op *op, ftq_op_requirements *out_req,
                                         bool execute) {
    if (!ctx || !w || w->owner != ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_get_rows_op)), 4096u));
    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->dst_dtype != FTQ_DTYPE_F32) return reject(FTQ_ERROR_UNSUPPORTED);
    if (w->has_rot_out) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->flags & ~FTQ_GET_ROWS_STRICT_OOB) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->flags & FTQ_GET_ROWS_STRICT_OOB) != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->status.handle != 0u) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->status.offset != 0u || op->status.size != 0u) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) return reject(FTQ_ERROR_BAD_SHAPE);

    if (op->n_rows > 0u && op->dst_row_stride_bytes != 0u) {
        ftq_status st = ftq_internal::validate_row_stride_bytes(
            static_cast<ptrdiff_t>(op->dst_row_stride_bytes), sizeof(float), w->fmt.cols, op->n_rows);
        if (st != FTQ_OK) return reject(st);
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
        out_req->scratch_bytes = 0u;
        out_req->scratch_align = static_cast<size_t>(
            std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 16u));
    }

    if (!execute) {
        if (op->n_rows > 0u) {
            uint64_t ids_span = 0u, dst_span = 0u;
            ftq_vulkan_buffer ids = vk_buf_from_ftq_buf(op->row_ids);
            ftq_vulkan_buffer dst = vk_buf_from_ftq_buf(op->dst);
            if (ids.buffer != VK_NULL_HANDLE) {
                ftq_status st = validate_2d_buffer_span(ctx, ids, op->n_rows, 1u, sizeof(int32_t), 0, 4u, &ids_span);
                if (st != FTQ_OK) return reject(st);
            }
            if (dst.buffer != VK_NULL_HANDLE) {
                ftq_status st = validate_2d_buffer_span(
                    ctx, dst, op->n_rows, w->fmt.cols, sizeof(float),
                    static_cast<ptrdiff_t>(op->dst_row_stride_bytes), 4u, &dst_span);
                if (st != FTQ_OK) return reject(st);
                if (ids.buffer != VK_NULL_HANDLE && ids.buffer == dst.buffer &&
                    ftq_internal::byte_ranges_overlap(ids.offset, ids_span, dst.offset, dst_span)) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                st = check_blob_dst_overlap(w, dst, dst_span);
                if (st != FTQ_OK) return reject(st);
            }
        }
        return FTQ_OK;
    }

    if (op->n_rows == 0u) return FTQ_OK;
    if (op->row_ids.handle == 0u || op->dst.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    return encode_get_rows_f32_impl(
        enc, w,
        vk_buf_from_ftq_buf(op->row_ids), op->n_rows,
        vk_buf_from_ftq_buf(op->dst),
        static_cast<ptrdiff_t>(op->dst_row_stride_bytes));
}

ftq_status vulkan_decode_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                       const ftq_vulkan_tensor *w,
                                       const ftq_decode_op *op, ftq_op_requirements *out_req,
                                       bool execute) {
    if (!ctx || !w || w->owner != ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_decode_op)), 4096u));
    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (op->domain != FTQ_DOMAIN_LOGICAL && op->domain != FTQ_DOMAIN_STORED) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if ((op->flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->tile_row_end != 0u && op->tile_row_begin > op->tile_row_end) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    const uint32_t expected_tile_rows = w->is_row_tile ? w->fmt.rows : (w->pr / 16u);
    if (op->tile_row_begin != 0u || (op->tile_row_end != 0u && op->tile_row_end != expected_tile_rows)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->dst_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }

    const bool keep_rot = (op->domain == FTQ_DOMAIN_STORED) || ((op->flags & FTQ_DECODE_KEEP_ROTATED) != 0u);
    const bool padded   = (op->flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return reject(FTQ_ERROR_INVALID_ARG);
    if (w->is_row_tile && padded) return reject(FTQ_ERROR_UNSUPPORTED);

    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    const uint32_t decode_flags = (keep_rot ? FTQ_DECODE_KEEP_ROTATED : 0u) | (padded ? FTQ_DECODE_PADDED : 0u);

    size_t req_scratch = 0u;
    size_t elem_size = 0u;
    size_t req_align = 1u;
    if (op->dst_dtype == FTQ_DTYPE_I8) {
        if (op->domain != FTQ_DOMAIN_STORED || w->is_row_tile) return reject(FTQ_ERROR_UNSUPPORTED);
        if (!ctx->info.active_features.storage_buffer_8bit || !ctx->info.active_features.shader_int8) {
            return reject(FTQ_ERROR_UNSUPPORTED);
        }
        elem_size = sizeof(int8_t);
        req_align = 1u;
        req_scratch = static_cast<size_t>(out_rows) * 16u;
    } else if (op->dst_dtype == FTQ_DTYPE_F16 || op->dst_dtype == FTQ_DTYPE_F32) {
        if (op->dst_scales.handle != 0u || op->dst_scales.offset != 0u || op->dst_scales.size != 0u) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        const bool is_f16 = (op->dst_dtype == FTQ_DTYPE_F16);
        if (is_f16 && (!ctx->info.active_features.storage_buffer_16bit ||
                       !ctx->info.active_features.shader_float16)) {
            return reject(FTQ_ERROR_UNSUPPORTED);
        }
        elem_size = is_f16 ? sizeof(uint16_t) : sizeof(float);
        req_align = elem_size;
        if (w->is_row_tile) {
            if (is_f16) {
                req_scratch = static_cast<size_t>(w->fmt.rows) * w->fmt.cols * sizeof(float);
            }
        } else if (!keep_rot && w->has_rot_out) {
            req_scratch = static_cast<size_t>(w->pr) * w->pc * sizeof(float);
        }
    } else {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }

    if (op->dst_row_stride_bytes != 0u) {
        ftq_status st = ftq_internal::validate_row_stride_bytes(
            static_cast<ptrdiff_t>(op->dst_row_stride_bytes), elem_size, out_cols, out_rows);
        if (st != FTQ_OK) return reject(st);
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
        out_req->scratch_bytes = req_scratch;
        out_req->scratch_align = static_cast<size_t>(
            std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 16u));
    }

    if (!execute) {
        ftq_vulkan_buffer dst = vk_buf_from_ftq_buf(op->dst);
        uint64_t dst_span = 0u;
        if (dst.buffer != VK_NULL_HANDLE) {
            ftq_status st = validate_2d_buffer_span(
                ctx, dst, out_rows, out_cols, elem_size,
                static_cast<ptrdiff_t>(op->dst_row_stride_bytes), req_align, &dst_span);
            if (st != FTQ_OK) return reject(st);
            st = check_blob_dst_overlap(w, dst, dst_span);
            if (st != FTQ_OK) return reject(st);
        }
        if (op->dst_dtype == FTQ_DTYPE_I8 && op->dst_scales.handle != 0u) {
            ftq_vulkan_buffer sc = vk_buf_from_ftq_buf(op->dst_scales);
            uint64_t sc_span = 0u;
            ftq_status st = validate_2d_buffer_span(ctx, sc, out_rows, 1u, sizeof(float), 0, 4u, &sc_span);
            if (st != FTQ_OK) return reject(st);
            if (dst.buffer != VK_NULL_HANDLE && dst.buffer == sc.buffer &&
                ftq_internal::byte_ranges_overlap(dst.offset, dst_span, sc.offset, sc_span)) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            st = check_blob_dst_overlap(w, sc, sc_span);
            if (st != FTQ_OK) return reject(st);
        }
        return FTQ_OK;
    }

    if (op->dst.handle == 0u) return FTQ_ERROR_INVALID_ARG;
    if (op->dst_dtype == FTQ_DTYPE_I8) {
        if (op->dst_scales.handle == 0u) return FTQ_ERROR_INVALID_ARG;
        return encode_dequant_i8_impl(
            enc, w,
            vk_buf_from_ftq_buf(op->dst),
            static_cast<ptrdiff_t>(op->dst_row_stride_bytes),
            vk_buf_from_ftq_buf(op->dst_scales),
            decode_flags);
    }
    return encode_decode_impl(
        enc, w,
        vk_buf_from_ftq_buf(op->dst),
        static_cast<ptrdiff_t>(op->dst_row_stride_bytes),
        decode_flags,
        op->dst_dtype == FTQ_DTYPE_F16);
}

} // namespace ftq_vulkan_internal
