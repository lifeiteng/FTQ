// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace ftq_vulkan_internal;

namespace ftq_vulkan_internal {

ftq_status validate_vk_epilogue_header(const ftq_epilogue *ep, bool is_moe, bool allow_null_buf) {
    if (!ep) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        ep, ep->struct_size, static_cast<uint32_t>(sizeof(ftq_epilogue)), 4096u));
    const uint32_t known_flags = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED |
                                 FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT |
                                 (is_moe ? 0u : FTQ_EPI_EXT_UP);
    if ((ep->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((ep->flags & FTQ_EPI_PACKED_SWAPPED) && !(ep->flags & FTQ_EPI_PACKED_GATE_UP)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((ep->flags & FTQ_EPI_CUSTOM_ALPHA) && !std::isfinite(ep->glu_alpha)) return FTQ_ERROR_INVALID_ARG;
    if ((ep->flags & FTQ_EPI_CUSTOM_LIMIT) && !std::isfinite(ep->glu_limit)) return FTQ_ERROR_INVALID_ARG;
    if ((ep->flags & FTQ_EPI_EXT_UP) != 0u) {
        if ((ep->flags & (FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED)) != 0u ||
            ep->glu_op == FTQ_GLU_NONE || ep->bias_kind != FTQ_BIAS_NONE ||
            ep->gate_bias_kind != FTQ_BIAS_NONE ||
            ep->bias.handle != 0u || ep->bias.offset != 0u || ep->bias.size != 0u ||
            ep->gate_bias.handle != 0u || ep->gate_bias.offset != 0u || ep->gate_bias.size != 0u ||
            ep->bias_row_stride_bytes != 0ull || ep->bias_token_stride_bytes != 0ull ||
            ep->gate_bias_row_stride_bytes != 0ull || ep->gate_bias_token_stride_bytes != 0ull) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (ep->external_up.handle == 0u) {
            if (!allow_null_buf || ep->external_up.offset != 0u || ep->external_up.size != 0u) {
                return FTQ_ERROR_INVALID_ARG;
            }
        } else if (ep->external_up.size == 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (ep->external_up.handle != 0u || ep->external_up.offset != 0u || ep->external_up.size != 0u ||
               ep->external_up_row_stride_bytes != 0ull) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (ep->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
    if (ep->glu_op == FTQ_GLU_SITU) {
        if ((ep->flags & (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) !=
            (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (!(std::isfinite(ep->glu_alpha) && ep->glu_alpha > 0.0f &&
              std::isfinite(ep->glu_limit) && ep->glu_limit >= 0.0f)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (ep->bias_dtype != 0u && ep->bias_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
    if (ep->bias_kind > FTQ_BIAS_EXPERT || ep->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
    if (!is_moe && (ep->bias_kind == FTQ_BIAS_EXPERT || ep->gate_bias_kind == FTQ_BIAS_EXPERT)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

ftq_status validate_vk_bias_spec(
    const ftq_vulkan_ctx *ctx, uint32_t kind, ftq_vulkan_buffer buf,
    uint64_t row_stride, uint64_t tok_stride,
    uint32_t out_rows, uint32_t n_tokens, uint32_t top_k, uint32_t n_expert_entries,
    bool is_moe, ResolvedVkBias *out, bool allow_null_buf) {
    (void)ctx;
    *out = ResolvedVkBias{};
    out->kind = kind;
    if (kind == FTQ_BIAS_NONE) {
        if (buf.buffer != VK_NULL_HANDLE || buf.offset != 0u || buf.size != 0u ||
            row_stride != 0ull || tok_stride != 0ull) {
            return FTQ_ERROR_INVALID_ARG;
        }
        return FTQ_OK;
    }
    if (buf.buffer == VK_NULL_HANDLE) {
        if (!allow_null_buf || buf.offset != 0u || buf.size != 0u) return FTQ_ERROR_INVALID_ARG;
    } else if ((buf.offset & 3u) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    out->buf = buf;

    const uint64_t min_row_b = uint64_t(out_rows) * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->span_bytes = min_row_b;
        return (buf.buffer != VK_NULL_HANDLE && out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull || (tok_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t eff_row_b = (row_stride == 0ull) ? min_row_b : row_stride;
    if (eff_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_row_b / sizeof(float)) > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->row_stride_bytes = eff_row_b;
    out->row_stride_elems = static_cast<uint32_t>(eff_row_b / sizeof(float));

    if (kind == FTQ_BIAS_EXPERT) {
        if (!is_moe) return FTQ_ERROR_UNSUPPORTED;
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        if (n_expert_entries > 1u && uint64_t(n_expert_entries - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_bytes = (n_expert_entries > 1u ? uint64_t(n_expert_entries - 1u) * eff_row_b : 0ull) + min_row_b;
        return (buf.buffer != VK_NULL_HANDLE && out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
    }

    if (!is_moe) {
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->tok_stride_bytes = eff_row_b;
        out->tok_stride_elems = out->row_stride_elems;
        if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_bytes = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * eff_row_b : 0ull) + min_row_b;
        return (buf.buffer != VK_NULL_HANDLE && out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
    }

    if (uint64_t(top_k) > UINT64_MAX / eff_row_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t min_tok_b = uint64_t(top_k) * eff_row_b;
    const uint64_t eff_tok_b = (tok_stride == 0ull) ? min_tok_b : tok_stride;
    if (eff_tok_b < min_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_tok_b / sizeof(float)) > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->tok_stride_bytes = eff_tok_b;
    out->tok_stride_elems = static_cast<uint32_t>(eff_tok_b / sizeof(float));
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    const uint64_t tail_b = uint64_t(top_k - 1u) * eff_row_b + min_row_b;
    if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_b) / eff_tok_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->span_bytes = uint64_t(n_tokens - 1u) * eff_tok_b + tail_b;
    return (buf.buffer != VK_NULL_HANDLE && out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
}

ftq_status encode_vk_copy_pad_2d(
    ftq_vulkan_encoder *enc, ftq_vulkan_buffer src, uint32_t src_stride_elems,
    ftq_vulkan_buffer dst, uint32_t dst_stride_elems,
    uint32_t copy_cols, uint32_t dst_cols, uint32_t n_rows,
    bool src_is_f16, bool dst_is_f16) {
    if (n_rows == 0u || dst_cols == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;
    if ((src_is_f16 || dst_is_f16) &&
        (!ctx->info.active_features.storage_buffer_16bit ||
         !ctx->info.active_features.shader_float16)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const size_t src_elem_sz = src_is_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t dst_elem_sz = dst_is_f16 ? sizeof(uint16_t) : sizeof(float);

    uint64_t src_row_span = 0ull, src_tail = 0ull, src_span = 0ull;
    uint64_t dst_row_span = 0ull, dst_tail = 0ull, dst_span = 0ull;
    if (!safe_mul_u64(n_rows > 1u ? uint64_t(n_rows - 1u) : 0ull, uint64_t(src_stride_elems) * src_elem_sz, &src_row_span) ||
        !safe_mul_u64(uint64_t(copy_cols), src_elem_sz, &src_tail) ||
        !safe_add_u64(src_row_span, src_tail, &src_span) ||
        !safe_mul_u64(n_rows > 1u ? uint64_t(n_rows - 1u) : 0ull, uint64_t(dst_stride_elems) * dst_elem_sz, &dst_row_span) ||
        !safe_mul_u64(uint64_t(dst_cols), dst_elem_sz, &dst_tail) ||
        !safe_add_u64(dst_row_span, dst_tail, &dst_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    SsboBinding b_src{}, b_dst{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, src, std::max<uint64_t>(src_span, src_elem_sz), src_elem_sz, &b_src));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, dst, dst_span, dst_elem_sz, &b_dst));

    struct Push {
        uint32_t src_off_elems;
        uint32_t dst_off_elems;
        uint32_t src_stride_elems;
        uint32_t dst_stride_elems;
        uint32_t copy_cols;
        uint32_t dst_cols;
        uint32_t n_rows;
    } push{};
    static_assert(sizeof(push) <= 128u && (sizeof(push) & 3u) == 0u, "copy_pad_2d push constants");
    push.src_off_elems = static_cast<uint32_t>(b_src.byte_delta / src_elem_sz);
    push.dst_off_elems = static_cast<uint32_t>(b_dst.byte_delta / dst_elem_sz);
    push.src_stride_elems = src_stride_elems;
    push.dst_stride_elems = dst_stride_elems;
    push.copy_cols = copy_cols;
    push.dst_cols = dst_cols;
    push.n_rows = n_rows;

    const uint32_t gx = (dst_cols + 255u) / 256u;
    const uint32_t gy = std::min(n_rows, ctx->max_workgroup_count[1]);

    if (!src_is_f16 && !dst_is_f16) {
        VkDescriptorBufferInfo binds[2] = {b_src.info, b_dst.info};
        return encoder_bind_and_dispatch(
            enc, ShaderId::CopyPad2DF32, LayoutKind::Core8,
            nullptr, 0u, binds, 2u, &push, sizeof(push), gx, gy, 1u);
    }

    SsboBinding b_dummy{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
        ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
        ctx->dummy_buf.size, 4u, &b_dummy));
    VkDescriptorBufferInfo binds[4] = {
        src_is_f16 ? b_src.info : b_dummy.info,
        dst_is_f16 ? b_dst.info : b_dummy.info,
        src_is_f16 ? b_dummy.info : b_src.info,
        dst_is_f16 ? b_dummy.info : b_dst.info,
    };
    uint32_t specs[2] = {src_is_f16 ? 0u : 1u, dst_is_f16 ? 0u : 1u};
    return encoder_bind_and_dispatch(
        enc, ShaderId::CopyPad2DF16, LayoutKind::Core8,
        specs, 2u, binds, 4u, &push, sizeof(push), gx, gy, 1u);
}

ftq_status encode_vk_epilogue_dispatch(
    ftq_vulkan_encoder *enc, const ftq_epilogue *ep,
    bool is_moe, uint32_t out_rows, uint32_t n_tokens, uint32_t top_k,
    uint32_t n_slots, uint32_t n_logical,
    ftq_vulkan_buffer y_up, uint32_t up_row_s, uint32_t up_tok_s, uint64_t up_span,
    ftq_vulkan_buffer y_gate, uint32_t gate_row_s, uint32_t gate_tok_s, uint64_t gate_span,
    const ResolvedVkBias &bias, const ResolvedVkBias &gbias,
    ftq_vulkan_buffer ids, uint32_t ids_slot_s, uint32_t ids_tok_s, uint64_t ids_span,
    ftq_vulkan_buffer e2s, uint64_t e2s_span, ftq_vulkan_buffer slot_meta,
    ftq_vulkan_buffer y_out, uint32_t out_row_s, uint32_t out_tok_s, uint64_t out_span) {
    if (out_rows == 0u || n_tokens == 0u || (is_moe && top_k == 0u)) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;

    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };

    const uint64_t smeta_span = n_slots ? uint64_t(n_slots) * sizeof(GpuMoeSlotMeta) : 4ull;
    SsboBinding b_up{}, b_gate{}, b_bias{}, b_gbias{}, b_ids{}, b_e2s{}, b_smeta{}, b_out{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_up, std::max<uint64_t>(up_span, 4u), 4u, &b_up));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(y_gate, gate_span, &b_gate));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(bias.buf, bias.span_bytes, &b_bias));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(gbias.buf, gbias.span_bytes, &b_gbias));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(ids, ids_span, &b_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s, e2s_span, &b_e2s));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(slot_meta, smeta_span, &b_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_out, std::max<uint64_t>(out_span, 4u), 4u, &b_out));

    struct Push {
        uint32_t up_off_elems;
        uint32_t gate_off_elems;
        uint32_t out_off_elems;
        uint32_t bias_off_elems;
        uint32_t gbias_off_elems;
        uint32_t ids_off_elems;
        uint32_t e2s_off_elems;
        uint32_t up_row_s;
        uint32_t up_tok_s;
        uint32_t gate_row_s;
        uint32_t gate_tok_s;
        uint32_t out_row_s;
        uint32_t out_tok_s;
        uint32_t bias_row_s;
        uint32_t bias_tok_s;
        uint32_t gbias_row_s;
        uint32_t gbias_tok_s;
        uint32_t ids_slot_s;
        uint32_t ids_tok_s;
        uint32_t out_rows;
        uint32_t n_tokens;
        uint32_t top_k;
        uint32_t glu_op;
        uint32_t ep_flags;
        uint32_t bias_kind;
        uint32_t gbias_kind;
        uint32_t n_slots;
        uint32_t n_logical;
        float    glu_alpha;
        float    glu_limit;
    } push{};
    static_assert(sizeof(push) <= 128u, "epilogue push constants <= 128 B");

    push.up_off_elems    = b_up.byte_delta / 4u;
    push.gate_off_elems  = b_gate.byte_delta / 4u;
    push.out_off_elems   = b_out.byte_delta / 4u;
    push.bias_off_elems  = b_bias.byte_delta / 4u;
    push.gbias_off_elems = b_gbias.byte_delta / 4u;
    push.ids_off_elems   = b_ids.byte_delta / 4u;
    push.e2s_off_elems   = b_e2s.byte_delta / 4u;
    push.up_row_s   = up_row_s;
    push.up_tok_s   = up_tok_s;
    push.gate_row_s = gate_row_s;
    push.gate_tok_s = gate_tok_s;
    push.out_row_s  = out_row_s;
    push.out_tok_s  = out_tok_s;
    push.bias_row_s = bias.row_stride_elems;
    push.bias_tok_s = bias.tok_stride_elems;
    push.gbias_row_s = gbias.row_stride_elems;
    push.gbias_tok_s = gbias.tok_stride_elems;
    push.ids_slot_s = ids_slot_s;
    push.ids_tok_s  = ids_tok_s;
    push.out_rows   = out_rows;
    push.n_tokens   = n_tokens;
    push.top_k      = is_moe ? top_k : 1u;
    push.glu_op     = ep->glu_op;
    push.ep_flags   = (ep->flags & 7u) | (is_moe ? 0x80000000u : 0u);
    push.bias_kind  = bias.kind;
    push.gbias_kind = gbias.kind;
    push.n_slots    = n_slots;
    push.n_logical  = n_logical;
    push.glu_alpha  = ((ep->flags & FTQ_EPI_CUSTOM_ALPHA) != 0u) ? ep->glu_alpha : 1.702f;
    push.glu_limit  = ((ep->flags & FTQ_EPI_CUSTOM_LIMIT) != 0u) ? ep->glu_limit : 7.0f;

    VkDescriptorBufferInfo binds[8] = {
        b_up.info, b_gate.info, b_bias.info, b_gbias.info,
        b_ids.info, b_e2s.info, b_smeta.info, b_out.info
    };
    const uint32_t entries = is_moe ? (n_tokens * top_k) : n_tokens;
    const uint32_t gy = std::min(entries, ctx->max_workgroup_count[1]);
    return encoder_bind_and_dispatch(
        enc, ShaderId::Epilogue, LayoutKind::Core8,
        nullptr, 0u, binds, 8u, &push, sizeof(push),
        (out_rows + 255u) / 256u, gy, 1u);
}

} // namespace ftq_vulkan_internal

namespace {

ftq_status dispatch_gemv_or_gemm_raw(
    ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w, uint32_t batch,
    ftq_vulkan_buffer x_eff, uint32_t x_stride_elems, uint32_t eff_cols, uint64_t x_span,
    ftq_vulkan_buffer y_dst, uint32_t y_stride_elems, uint64_t y_span, bool is_f16_io) {
    if (is_f16_io && batch > 8u) return FTQ_ERROR_UNSUPPORTED;
    ftq_vulkan_ctx *ctx = enc->owner;
    const uint32_t out_rows = w->has_rot_out ? w->pr : w->fmt.rows;

    if (!is_f16_io && batch > 8u && ctx->info.max_compute_shared_memory_size < 20736u) {
        for (uint32_t m0 = 0u; m0 < batch; m0 += 8u) {
            const uint32_t chunk = std::min(batch - m0, 8u);
            const uint64_t x_byte_off = uint64_t(m0) * x_stride_elems * sizeof(float);
            const uint64_t y_byte_off = uint64_t(m0) * y_stride_elems * sizeof(float);
            ftq_vulkan_buffer sub_x = ftq_vulkan_buffer_make(
                x_eff.buffer, x_eff.offset + x_byte_off, x_eff.size - x_byte_off);
            ftq_vulkan_buffer sub_y = ftq_vulkan_buffer_make(
                y_dst.buffer, y_dst.offset + y_byte_off, y_dst.size - y_byte_off);
            const uint64_t sub_x_span =
                (chunk > 1u ? uint64_t(chunk - 1u) * x_stride_elems * sizeof(float) : 0ull) +
                uint64_t(eff_cols) * sizeof(float);
            const uint64_t sub_y_span =
                (chunk > 1u ? uint64_t(chunk - 1u) * y_stride_elems * sizeof(float) : 0ull) +
                uint64_t(out_rows) * sizeof(float);
            FTQ_VK_RETURN_IF_ERR(dispatch_gemv_or_gemm_raw(
                enc, w, chunk, sub_x, x_stride_elems, eff_cols, std::max<uint64_t>(sub_x_span, sizeof(float)),
                sub_y, y_stride_elems, std::max<uint64_t>(sub_y_span, sizeof(float)), false));
        }
        return FTQ_OK;
    }

    SsboBinding b_blob{}, b_lut{}, b_x{}, b_y{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, w->blob_buf, w->blob_buf.size, 8u, &b_blob));
    if (w->is_custom_lut) {
        b_lut = b_blob;
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
            ctx->builtin_lut_buf.size, 4u, &b_lut));
    }
    const size_t elem_sz = is_f16_io ? sizeof(uint16_t) : sizeof(float);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, x_eff, std::max<uint64_t>(x_span, elem_sz), elem_sz, &b_x));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_dst, std::max<uint64_t>(y_span, elem_sz), elem_sz, &b_y));

    const uint32_t sg32 = use_sg32_vk(ctx) ? 1u : 0u;
    const uint32_t rt_spec = w->is_row_tile ? 1u : 0u;
    const uint32_t nc_mode = (!w->is_var_rate && !w->is_row_tile && w->static_nc == 32u) ? 1u : 0u;
    const uint32_t fb_mode = (!w->is_var_rate && !w->is_row_tile && w->static_fb <= 2u) ? w->static_fb : 3u;
    const uint32_t shfl_x = (sg32 != 0u && ctx->info.vendor_id != 0x106Bu) ? 1u : 0u;
    const uint32_t lut_off = w->is_custom_lut
        ? (b_blob.byte_delta + static_cast<uint32_t>(w->lut_rel_off))
        : builtin_lut_u32_offset(w->fmt.lut_kind, w->fmt.lut_id);

    if (is_f16_io || batch <= 8u) {
        uint32_t spec_batch = 1u;
        if (batch > 4u) spec_batch = 8u;
        else if (batch > 2u) spec_batch = 4u;
        else if (batch > 1u) spec_batch = 2u;

        struct Push {
            uint32_t payload_byte_off;
            uint32_t scales_byte_off;
            uint32_t lut_byte_off;
            uint32_t row_meta_byte_off;
            uint32_t x_off_elems;
            uint32_t x_stride_elems;
            uint32_t y_off_elems;
            uint32_t y_stride_elems;
            uint32_t rows;
            uint32_t cols;
            uint32_t padded_tiles_per_row;
            uint32_t flags;
            uint32_t static_nc;
            uint32_t static_fb;
            float    static_fine_delta;
            uint32_t lut_shift;
            uint32_t lut_mask;
            uint32_t scale_kind;
            uint32_t lut_kind;
            uint32_t batch_m;
            uint32_t blob_words;
        } push{};
        static_assert(sizeof(push) <= 128u && (sizeof(push) & 3u) == 0u, "gemv push constants");
        push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
        push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
        push.lut_byte_off = lut_off;
        push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
        push.x_off_elems = static_cast<uint32_t>(b_x.byte_delta / elem_sz);
        push.x_stride_elems = x_stride_elems;
        push.y_off_elems = static_cast<uint32_t>(b_y.byte_delta / elem_sz);
        push.y_stride_elems = y_stride_elems;
        push.rows = out_rows;
        push.cols = eff_cols;
        push.padded_tiles_per_row = w->is_row_tile ? (w->pc / 128u) : (w->pc / 16u);
        push.flags = w->fmt.flags;
        push.static_nc = w->static_nc;
        push.static_fb = w->static_fb;
        push.static_fine_delta = w->static_fine_delta;
        push.lut_shift = w->lut_shift;
        push.lut_mask = w->lut_mask;
        push.scale_kind = w->fmt.scale_kind;
        push.lut_kind = w->fmt.lut_kind;
        push.batch_m = batch;
        push.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);

        uint32_t specs[6] = {sg32, rt_spec, spec_batch, nc_mode, fb_mode, shfl_x};
        VkDescriptorBufferInfo binds[4] = {b_blob.info, b_lut.info, b_x.info, b_y.info};
        uint32_t gy = std::min(w->is_row_tile ? out_rows : (w->pr / 16u), ctx->max_workgroup_count[1]);
        return encoder_bind_and_dispatch(
            enc, is_f16_io ? ShaderId::GemvF16 : ShaderId::GemvF32, LayoutKind::Core8,
            specs, 6u, binds, 4u, &push, sizeof(push), 1u, gy, 1u);
    }

    struct PushGemm {
        uint32_t payload_byte_off;
        uint32_t scales_byte_off;
        uint32_t lut_byte_off;
        uint32_t row_meta_byte_off;
        uint32_t x_off_elems;
        uint32_t x_stride_elems;
        uint32_t y_off_elems;
        uint32_t y_stride_elems;
        uint32_t rows;
        uint32_t cols;
        uint32_t padded_tiles_per_row;
        uint32_t padded_tile_rows;
        uint32_t flags;
        uint32_t static_nc;
        uint32_t static_fb;
        float    static_fine_delta;
        uint32_t lut_shift;
        uint32_t lut_mask;
        uint32_t scale_kind;
        uint32_t lut_kind;
        uint32_t batch_m;
        uint32_t blob_words;
    } push{};
    static_assert(sizeof(push) <= 128u && (sizeof(push) & 3u) == 0u, "gemm push constants");
    push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
    push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
    push.lut_byte_off = lut_off;
    push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
    push.x_off_elems = b_x.byte_delta / 4u;
    push.x_stride_elems = x_stride_elems;
    push.y_off_elems = b_y.byte_delta / 4u;
    push.y_stride_elems = y_stride_elems;
    push.rows = out_rows;
    push.cols = eff_cols;
    push.padded_tiles_per_row = w->is_row_tile ? (w->pc / 128u) : (w->pc / 16u);
    push.padded_tile_rows = w->pr / 16u;
    push.flags = w->fmt.flags;
    push.static_nc = w->static_nc;
    push.static_fb = w->static_fb;
    push.static_fine_delta = w->static_fine_delta;
    push.lut_shift = w->lut_shift;
    push.lut_mask = w->lut_mask;
    push.scale_kind = w->fmt.scale_kind;
    push.lut_kind = w->fmt.lut_kind;
    push.batch_m = batch;
    push.blob_words = static_cast<uint32_t>(b_blob.info.range / 4ull);

    const uint32_t tile_m32 = (batch <= 32u) ? 1u : 0u;
    uint32_t specs[5] = {sg32, rt_spec, nc_mode, fb_mode, tile_m32};
    VkDescriptorBufferInfo binds[4] = {b_blob.info, b_lut.info, b_x.info, b_y.info};
    uint32_t gx = tile_m32 ? ((batch + 31u) / 32u) : ((batch + 63u) / 64u);
    uint32_t gy = w->is_row_tile ? ((out_rows + 63u) / 64u) : (((w->pr / 16u) + 3u) / 4u);
    return encoder_bind_and_dispatch(
        enc, ShaderId::GemmTiledF32, LayoutKind::Core8,
        specs, 5u, binds, 4u, &push, sizeof(push), gx, gy, 1u);
}

ftq_status encode_dense_single_branch(
    ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w, uint32_t batch,
    ftq_vulkan_buffer x, uint32_t x_stride_elems, uint64_t x_span,
    ftq_vulkan_buffer y, uint32_t y_stride_elems, uint64_t y_span,
    bool is_f16_io, bool x_y_alias) {
    if (is_f16_io && (w->has_rot_in || w->has_rot_out)) {
        ftq_vulkan_buffer x_use = x;
        uint32_t x_s = x_stride_elems;
        uint32_t eff_cols = w->fmt.cols;
        uint64_t x_use_span = 0ull;

        if (w->has_rot_in) {
            ftq_vulkan_buffer x_rot{};
            const uint64_t rot_bytes = uint64_t(batch) * w->pc * sizeof(float);
            FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, rot_bytes, 16u, &x_rot));
            FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
                enc, x, x_stride_elems, x_rot, w->pc, w->fmt.cols, w->pc, batch, true, false));
            encoder_compute_barrier(enc);
            ftq_vulkan_buffer signs_in = ftq_vulkan_buffer_make(
                w->blob_buf.buffer, w->blob_buf.offset + w->signs_in_rel_off, w->signs_in_bytes);
            FTQ_VK_RETURN_IF_ERR(encode_vk_fwht128_batch(enc, x_rot, batch, w->pc, signs_in, 1, false));
            encoder_compute_barrier(enc);
            x_use = x_rot;
            x_s = w->pc;
            eff_cols = w->pc;
            x_use_span = rot_bytes;
        } else {
            ftq_vulkan_buffer x_f32{};
            const uint64_t f32_bytes = uint64_t(batch) * w->fmt.cols * sizeof(float);
            FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, f32_bytes, 16u, &x_f32));
            FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
                enc, x, x_stride_elems, x_f32, w->fmt.cols, w->fmt.cols, w->fmt.cols, batch, true, false));
            encoder_compute_barrier(enc);
            x_use = x_f32;
            x_s = w->fmt.cols;
            eff_cols = w->fmt.cols;
            x_use_span = f32_bytes;
        }

        const uint32_t scratch_y_cols = w->has_rot_out ? w->pr : w->fmt.rows;
        const uint64_t y_f32_bytes = uint64_t(batch) * scratch_y_cols * sizeof(float);
        ftq_vulkan_buffer y_f32{};
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, y_f32_bytes, 16u, &y_f32));

        FTQ_VK_RETURN_IF_ERR(dispatch_gemv_or_gemm_raw(
            enc, w, batch, x_use, x_s, eff_cols, x_use_span,
            y_f32, scratch_y_cols, y_f32_bytes, false));

        if (w->has_rot_out) {
            encoder_compute_barrier(enc);
            ftq_vulkan_buffer signs_out = ftq_vulkan_buffer_make(
                w->blob_buf.buffer, w->blob_buf.offset + w->signs_out_rel_off, w->signs_out_bytes);
            FTQ_VK_RETURN_IF_ERR(encode_vk_fwht128_batch(enc, y_f32, batch, w->pr, signs_out, 0, false));
        }
        encoder_compute_barrier(enc);
        return encode_vk_copy_pad_2d(
            enc, y_f32, scratch_y_cols, y, y_stride_elems, w->fmt.rows, w->fmt.rows, batch, false, true);
    }

    const size_t elem_sz = is_f16_io ? sizeof(uint16_t) : sizeof(float);
    ftq_vulkan_buffer x_use = x;
    uint32_t x_s = x_stride_elems;
    uint32_t eff_cols = w->fmt.cols;
    uint64_t x_use_span = x_span;

    if (w->has_rot_in) {
        ftq_vulkan_buffer x_rot{};
        const uint64_t rot_bytes = uint64_t(batch) * w->pc * elem_sz;
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, rot_bytes, 16u, &x_rot));
        FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
            enc, x, x_stride_elems, x_rot, w->pc, w->fmt.cols, w->pc, batch, is_f16_io, is_f16_io));
        encoder_compute_barrier(enc);
        ftq_vulkan_buffer signs_in = ftq_vulkan_buffer_make(
            w->blob_buf.buffer, w->blob_buf.offset + w->signs_in_rel_off, w->signs_in_bytes);
        FTQ_VK_RETURN_IF_ERR(encode_vk_fwht128_batch(enc, x_rot, batch, w->pc, signs_in, 1, false));
        encoder_compute_barrier(enc);
        x_use = x_rot;
        x_s = w->pc;
        eff_cols = w->pc;
        x_use_span = rot_bytes;
    }

    const bool need_y_scratch = w->has_rot_out || x_y_alias;
    ftq_vulkan_buffer y_use = y;
    uint32_t y_s = y_stride_elems;
    uint64_t y_use_span = y_span;
    uint32_t scratch_y_cols = w->has_rot_out ? w->pr : w->fmt.rows;
    if (need_y_scratch) {
        y_use_span = uint64_t(batch) * scratch_y_cols * elem_sz;
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, y_use_span, 16u, &y_use));
        y_s = scratch_y_cols;
    }

    FTQ_VK_RETURN_IF_ERR(dispatch_gemv_or_gemm_raw(
        enc, w, batch, x_use, x_s, eff_cols, x_use_span,
        y_use, y_s, y_use_span, is_f16_io));

    if (w->has_rot_out) {
        encoder_compute_barrier(enc);
        ftq_vulkan_buffer signs_out = ftq_vulkan_buffer_make(
            w->blob_buf.buffer, w->blob_buf.offset + w->signs_out_rel_off, w->signs_out_bytes);
        FTQ_VK_RETURN_IF_ERR(encode_vk_fwht128_batch(enc, y_use, batch, w->pr, signs_out, 0, false));
        encoder_compute_barrier(enc);
        FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
            enc, y_use, w->pr, y, y_stride_elems, w->fmt.rows, w->fmt.rows, batch, false, false));
    } else if (x_y_alias) {
        encoder_compute_barrier(enc);
        FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
            enc, y_use, scratch_y_cols, y, y_stride_elems, w->fmt.rows, w->fmt.rows, batch, is_f16_io, is_f16_io));
    }
    return FTQ_OK;
}

size_t align_up_sz(size_t val, size_t align) {
    return (val + align - 1u) & ~(align - 1u);
}

size_t estimate_branch_scratch(const ftq_vulkan_tensor *w, uint32_t batch, bool is_f16_io,
                               bool may_alias_y, size_t align) {
    if (batch == 0u) return 0u;
    size_t total = 0u;
    if (is_f16_io && (w->has_rot_in || w->has_rot_out)) {
        const size_t x_cols = w->has_rot_in ? w->pc : w->fmt.cols;
        const size_t y_cols = w->has_rot_out ? w->pr : w->fmt.rows;
        total += align_up_sz(size_t(batch) * x_cols * sizeof(float), align);
        total += align_up_sz(size_t(batch) * y_cols * sizeof(float), align);
        return total;
    }
    const size_t elem_sz = is_f16_io ? sizeof(uint16_t) : sizeof(float);
    if (w->has_rot_in) {
        total += align_up_sz(size_t(batch) * w->pc * elem_sz, align);
    }
    if (w->has_rot_out) {
        total += align_up_sz(size_t(batch) * w->pr * elem_sz, align);
    } else if (may_alias_y) {
        total += align_up_sz(size_t(batch) * w->fmt.rows * elem_sz, align);
    }
    return total;
}

} // namespace

namespace ftq_vulkan_internal {

ftq_status vulkan_linear_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                       const ftq_vulkan_tensor *w,
                                       const ftq_linear_op *op, ftq_op_requirements *out_req,
                                       bool execute) {
    if (!ctx || !w || w->owner != ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_linear_op)), 4096u));
    if (op->epilogue != nullptr) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
            op->epilogue, op->epilogue->struct_size,
            static_cast<uint32_t>(sizeof(ftq_epilogue)), 4096u));
    }

    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if ((op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16) ||
        (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->x_dtype == FTQ_DTYPE_F16) != (op->y_dtype == FTQ_DTYPE_F16)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    const bool is_f16_io = (op->x_dtype == FTQ_DTYPE_F16);
    if (is_f16_io) {
        if (op->batch != 1u || op->epilogue != nullptr) return reject(FTQ_ERROR_UNSUPPORTED);
        if (!ctx->info.active_features.storage_buffer_16bit ||
            !ctx->info.active_features.shader_float16) {
            return reject(FTQ_ERROR_UNSUPPORTED);
        }
    }
    if (op->is_scattered != 0u || op->beta != 0.0f) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->x_ptrs != nullptr || op->y_ptrs != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->act_i8 != nullptr || op->act_block_i8 != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->x_scales.handle != 0u || op->x_scales.offset != 0u || op->x_scales.size != 0u) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->x_domain != 0u && op->x_domain != FTQ_DOMAIN_LOGICAL) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->prec_flags & ~(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return reject(((op->prec_flags & FTQ_PREC_ALLOW_W8A8) == 0u)
                          ? FTQ_ERROR_INVALID_ARG
                          : FTQ_ERROR_UNSUPPORTED);
    }

    const ftq_epilogue *ep = op->epilogue;
    const ftq_vulkan_tensor *w_gate = nullptr;
    bool is_glu = false;
    bool packed = false;
    bool ext_up = false;

    if (ep != nullptr) {
        ftq_status est = validate_vk_epilogue_header(ep, false, !execute);
        if (est != FTQ_OK) return reject(est);
        if (ep->gate_proj.table != nullptr || ep->gate_proj.part != 0u) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        is_glu = (ep->glu_op != FTQ_GLU_NONE);
        packed = (ep->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
        ext_up = (ep->flags & FTQ_EPI_EXT_UP) != 0u;
        if (!is_glu) {
            if (ep->w_gate != nullptr || ep->gate_bias_kind != FTQ_BIAS_NONE ||
                ep->gate_bias.handle != 0u || ep->gate_bias.offset != 0u || ep->gate_bias.size != 0u ||
                ep->gate_bias_row_stride_bytes != 0ull || ep->gate_bias_token_stride_bytes != 0ull ||
                packed || ext_up) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
        } else if (packed || ext_up) {
            if (ep->w_gate != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
            if (packed && ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u)) {
                return reject(FTQ_ERROR_BAD_SHAPE);
            }
        } else {
            if (!ep->w_gate || !ep->w_gate->impl || ep->w_gate->backend != FTQ_BACKEND_VULKAN) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            w_gate = static_cast<const ftq_vulkan_tensor *>(ep->w_gate->impl);
            if (w_gate->owner != ctx) return reject(FTQ_ERROR_INVALID_ARG);
            if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) {
                return reject(FTQ_ERROR_BAD_SHAPE);
            }
        }
    }

    const uint32_t out_rows = packed ? (w->fmt.rows / 2u) : w->fmt.rows;
    if (op->row_begin != 0u || (op->row_end != 0u && op->row_end != out_rows)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->x_row_stride_bytes > uint64_t(PTRDIFF_MAX) ||
        op->y_row_stride_bytes > uint64_t(PTRDIFF_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }
    if (op->x.handle == 0u && (op->x.offset != 0u || op->x.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->y.handle == 0u && (op->y.offset != 0u || op->y.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    const size_t io_elem_sz = is_f16_io ? sizeof(uint16_t) : sizeof(float);
    const uint32_t check_rows = op->batch ? op->batch : 1u;
    if (op->x_row_stride_bytes != 0ull) {
        ftq_status st = ftq_internal::validate_row_stride_bytes(
            static_cast<ptrdiff_t>(op->x_row_stride_bytes), io_elem_sz, w->fmt.cols, check_rows);
        if (st != FTQ_OK) return reject(st);
    }
    if (op->y_row_stride_bytes != 0ull) {
        ftq_status st = ftq_internal::validate_row_stride_bytes(
            static_cast<ptrdiff_t>(op->y_row_stride_bytes), io_elem_sz, out_rows, check_rows);
        if (st != FTQ_OK) return reject(st);
    }

    ResolvedVkBias rb{}, rgb{};
    if (ep != nullptr) {
        ftq_status bst = FTQ_OK;
        if (ext_up) {
            bst = validate_vk_bias_spec(
                ctx, FTQ_BIAS_FULL, vk_buf_from_ftq_buf(ep->external_up),
                ep->external_up_row_stride_bytes, 0ull,
                out_rows, check_rows, 1u, 0u, false, &rb, !execute);
        } else {
            bst = validate_vk_bias_spec(
                ctx, ep->bias_kind, vk_buf_from_ftq_buf(ep->bias),
                ep->bias_row_stride_bytes, ep->bias_token_stride_bytes,
                out_rows, check_rows, 1u, 0u, false, &rb, !execute);
        }
        if (bst != FTQ_OK) return reject(bst);
        bst = validate_vk_bias_spec(
            ctx, ep->gate_bias_kind, vk_buf_from_ftq_buf(ep->gate_bias),
            ep->gate_bias_row_stride_bytes, ep->gate_bias_token_stride_bytes,
            out_rows, check_rows, 1u, 0u, false, &rgb, !execute);
        if (bst != FTQ_OK) return reject(bst);
    }

    ftq_vulkan_buffer x_buf = vk_buf_from_ftq_buf(op->x);
    ftq_vulkan_buffer y_buf = vk_buf_from_ftq_buf(op->y);
    uint64_t x_span = 0ull, y_span = 0ull;
    if (x_buf.buffer != VK_NULL_HANDLE) {
        ftq_status st = validate_2d_buffer_span(
            ctx, x_buf, check_rows, w->fmt.cols, io_elem_sz,
            static_cast<ptrdiff_t>(op->x_row_stride_bytes), io_elem_sz, &x_span);
        if (st != FTQ_OK) return reject(st);
    }
    if (y_buf.buffer != VK_NULL_HANDLE) {
        ftq_status st = validate_2d_buffer_span(
            ctx, y_buf, check_rows, out_rows, io_elem_sz,
            static_cast<ptrdiff_t>(op->y_row_stride_bytes), io_elem_sz, &y_span);
        if (st != FTQ_OK) return reject(st);
        st = check_blob_dst_overlap_vk(w->blob_buf, y_buf, y_span);
        if (st != FTQ_OK) return reject(st);
        if (w_gate != nullptr) {
            st = check_blob_dst_overlap_vk(w_gate->blob_buf, y_buf, y_span);
            if (st != FTQ_OK) return reject(st);
        }
        const uint64_t eff_y_row_b = op->y_row_stride_bytes
            ? op->y_row_stride_bytes
            : uint64_t(out_rows) * io_elem_sz;
        if (rb.buf.buffer != VK_NULL_HANDLE && rb.buf.buffer == y_buf.buffer &&
            ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y_buf.offset, y_span)) {
            if (!(rb.buf.offset == y_buf.offset && rb.kind == FTQ_BIAS_FULL &&
                  (!is_glu || ext_up) && rb.row_stride_bytes == eff_y_row_b)) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
        }
        if (rgb.buf.buffer != VK_NULL_HANDLE && rgb.buf.buffer == y_buf.buffer &&
            ftq_internal::byte_ranges_overlap(rgb.buf.offset, rgb.span_bytes, y_buf.offset, y_span)) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
    }

    const size_t scratch_align = static_cast<size_t>(
        std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 16u));
    const bool x_y_alias = (x_buf.buffer != VK_NULL_HANDLE && y_buf.buffer != VK_NULL_HANDLE &&
                            x_buf.buffer == y_buf.buffer &&
                            ftq_internal::byte_ranges_overlap(x_buf.offset, x_span, y_buf.offset, y_span));
    const bool rb_y_alias = (ep != nullptr && rb.buf.buffer != VK_NULL_HANDLE &&
                             (y_buf.buffer == VK_NULL_HANDLE ||
                              (rb.buf.buffer == y_buf.buffer &&
                               ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y_buf.offset, y_span))));
    const bool need_tmp_up = (ep != nullptr) && (is_glu || rb_y_alias || x_y_alias || y_buf.buffer == VK_NULL_HANDLE);

    size_t req_scratch = 0u;
    if (ep != nullptr && (is_glu || ep->bias_kind != FTQ_BIAS_NONE)) {
        if (need_tmp_up) {
            req_scratch += align_up_sz(size_t(op->batch) * w->fmt.rows * sizeof(float), scratch_align);
        }
        req_scratch += estimate_branch_scratch(w, op->batch, false, !need_tmp_up && (x_y_alias || x_buf.buffer == VK_NULL_HANDLE), scratch_align);
        if (w_gate != nullptr) {
            req_scratch += align_up_sz(size_t(op->batch) * out_rows * sizeof(float), scratch_align);
            req_scratch += estimate_branch_scratch(w_gate, op->batch, false, false, scratch_align);
        }
    } else {
        req_scratch = estimate_branch_scratch(w, op->batch, is_f16_io, x_y_alias || x_buf.buffer == VK_NULL_HANDLE || y_buf.buffer == VK_NULL_HANDLE, scratch_align);
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = w->is_row_tile ? FTQ_PATH_ROW_TILE : FTQ_PATH_F32;
        out_req->scratch_bytes = req_scratch;
        out_req->scratch_align = scratch_align;
    }

    if (!execute) return FTQ_OK;

    if (x_buf.buffer == VK_NULL_HANDLE || y_buf.buffer == VK_NULL_HANDLE) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (op->batch == 0u) return FTQ_OK;

    const uint32_t xs = op->x_row_stride_bytes
        ? static_cast<uint32_t>(op->x_row_stride_bytes / io_elem_sz)
        : w->fmt.cols;
    const uint32_t ys = op->y_row_stride_bytes
        ? static_cast<uint32_t>(op->y_row_stride_bytes / io_elem_sz)
        : out_rows;

    if (ep == nullptr || (!is_glu && ep->bias_kind == FTQ_BIAS_NONE)) {
        return encode_dense_single_branch(
            enc, w, op->batch, x_buf, xs, x_span, y_buf, ys, y_span, is_f16_io, x_y_alias);
    }

    const bool real_need_tmp_up = is_glu || x_y_alias ||
        (rb.buf.buffer == y_buf.buffer &&
         ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y_buf.offset, y_span));

    ftq_vulkan_buffer y_up_buf = y_buf;
    uint32_t y_up_s = ys;
    uint64_t y_up_span = y_span;
    if (real_need_tmp_up) {
        y_up_span = uint64_t(op->batch) * w->fmt.rows * sizeof(float);
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, y_up_span, 16u, &y_up_buf));
        y_up_s = w->fmt.rows;
    }
    FTQ_VK_RETURN_IF_ERR(encode_dense_single_branch(
        enc, w, op->batch, x_buf, xs, x_span, y_up_buf, y_up_s, y_up_span, false, false));

    ftq_vulkan_buffer y_gate_buf = ftq_vulkan_buffer_null();
    uint32_t y_gate_s = out_rows;
    uint64_t y_gate_span = 0ull;
    if (w_gate != nullptr) {
        y_gate_span = uint64_t(op->batch) * out_rows * sizeof(float);
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, y_gate_span, 16u, &y_gate_buf));
        FTQ_VK_RETURN_IF_ERR(encode_dense_single_branch(
            enc, w_gate, op->batch, x_buf, xs, x_span, y_gate_buf, y_gate_s, y_gate_span, false, false));
    }

    encoder_compute_barrier(enc);
    return encode_vk_epilogue_dispatch(
        enc, ep, false, out_rows, op->batch, 1u, 0u, 0u,
        y_up_buf, y_up_s, y_up_s, y_up_span,
        y_gate_buf, y_gate_s, y_gate_s, y_gate_span,
        rb, rgb,
        ftq_vulkan_buffer_null(), 0u, 0u, 0ull,
        ftq_vulkan_buffer_null(), 0ull, ftq_vulkan_buffer_null(),
        y_buf, ys, ys, y_span);
}

} // namespace ftq_vulkan_internal
