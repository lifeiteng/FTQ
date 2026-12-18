// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

using namespace ftq_vulkan_internal;

namespace ftq_vulkan_internal {

ftq_status encode_vk_fwht128_batch(ftq_vulkan_encoder *enc,
                                   ftq_vulkan_buffer data,
                                   uint32_t batch, uint32_t padded_width,
                                   ftq_vulkan_buffer signs, int pre_sign,
                                   bool is_f16) {
    if (!enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;
    if (is_f16 && (!ctx->info.active_features.storage_buffer_16bit ||
                   !ctx->info.active_features.shader_float16)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (padded_width == 0u || (padded_width % FTQ_FWHT_BLOCK) != 0u) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (batch == 0u) {
        if (data.buffer == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    size_t elem_size = is_f16 ? sizeof(uint16_t) : sizeof(float);
    uint64_t data_bytes = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(
        ctx, data, batch, padded_width, elem_size, 0, elem_size, &data_bytes));

    bool has_signs = (signs.buffer != VK_NULL_HANDLE);
    if (!has_signs && (signs.offset != 0u || signs.size != 0u)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    SsboBinding b_data{}, b_signs{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, data, data_bytes, elem_size, &b_data));
    if (has_signs) {
        uint64_t signs_bytes = padded_width / 8u;
        if (data.buffer == signs.buffer &&
            ftq_internal::byte_ranges_overlap(data.offset, data_bytes, signs.offset, signs_bytes)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, signs, signs_bytes, 1u, &b_signs));
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
            ctx->dummy_buf.size, 4u, &b_signs));
    }

    uint32_t blocks_per_line = padded_width / 128u;
    uint32_t spec = use_sg32_vk(ctx) ? 1u : 0u;
    struct Push {
        uint32_t data_off_elems;
        uint32_t signs_byte_off;
        uint32_t step;
        uint32_t line_stride;
        uint32_t flags;
        uint32_t lines;
        uint32_t blocks_per_line;
        uint32_t pad0;
    } push{};
    static_assert(sizeof(push) <= 128u && (sizeof(push) % 4u) == 0u, "Fwht128 push");
    push.data_off_elems = static_cast<uint32_t>(b_data.byte_delta / elem_size);
    push.signs_byte_off = has_signs ? b_signs.byte_delta : 0u;
    push.step = 1u;
    push.line_stride = padded_width;
    push.flags = (pre_sign ? 1u : 0u) | (has_signs ? 2u : 0u);
    push.lines = batch;
    push.blocks_per_line = blocks_per_line;

    VkDescriptorBufferInfo binds[2] = {b_data.info, b_signs.info};
    uint32_t gx = (batch == 1u)
        ? std::min((blocks_per_line + 7u) / 8u, ctx->max_workgroup_count[0])
        : blocks_per_line;
    uint32_t gy = (batch == 1u)
        ? 1u
        : std::min((batch + 7u) / 8u, ctx->max_workgroup_count[1]);
    return encoder_bind_and_dispatch(
        enc, is_f16 ? ShaderId::Fwht128F16 : ShaderId::Fwht128F32, LayoutKind::Core8,
        &spec, 1u, binds, 2u, &push, sizeof(push), gx, gy, 1u);
}

ftq_status vulkan_fwht128_check_and_run(ftq_vulkan_ctx *ctx, ftq_vk_encoder *enc,
                                        const ftq_fwht128_op *op, ftq_op_requirements *out_req,
                                        bool execute) {
    if (!ctx || !op) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_fwht128_op)), 4096u));
    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };
    if (op->reserved != 0u) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->dtype != FTQ_DTYPE_F32 && op->dtype != FTQ_DTYPE_F16) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    const bool is_f16 = (op->dtype == FTQ_DTYPE_F16);
    if (is_f16 && (!ctx->info.active_features.storage_buffer_16bit ||
                   !ctx->info.active_features.shader_float16)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->padded_width == 0u || (op->padded_width % FTQ_FWHT_BLOCK) != 0u) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }
    if (op->signs.handle == 0u && (op->signs.offset != 0u || op->signs.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->data.handle == 0u && (op->data.offset != 0u || op->data.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = FTQ_PATH_F32;
        out_req->scratch_bytes = 0u;
        out_req->scratch_align = static_cast<size_t>(
            std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 16u));
    }

    if (!execute) {
        if (op->batch > 0u && op->data.handle != 0u) {
            const size_t elem_size = is_f16 ? sizeof(uint16_t) : sizeof(float);
            uint64_t data_bytes = 0u;
            ftq_vulkan_buffer data = vk_buf_from_ftq_buf(op->data);
            ftq_status st = validate_2d_buffer_span(
                ctx, data, op->batch, op->padded_width, elem_size, 0, elem_size, &data_bytes);
            if (st != FTQ_OK) return reject(st);
            SsboBinding b_data{};
            st = make_ssbo_binding(ctx, data, data_bytes, elem_size, &b_data);
            if (st != FTQ_OK) return reject(st);
            if (op->signs.handle != 0u) {
                uint64_t signs_bytes = op->padded_width / 8u;
                ftq_vulkan_buffer signs = vk_buf_from_ftq_buf(op->signs);
                if (data.buffer == signs.buffer &&
                    ftq_internal::byte_ranges_overlap(data.offset, data_bytes, signs.offset, signs_bytes)) {
                    return reject(FTQ_ERROR_INVALID_ARG);
                }
                SsboBinding b_signs{};
                st = make_ssbo_binding(ctx, signs, signs_bytes, 1u, &b_signs);
                if (st != FTQ_OK) return reject(st);
            }
        } else if (op->signs.handle != 0u) {
            uint64_t signs_bytes = op->padded_width / 8u;
            SsboBinding b_signs{};
            ftq_status st = make_ssbo_binding(
                ctx, vk_buf_from_ftq_buf(op->signs), signs_bytes, 1u, &b_signs);
            if (st != FTQ_OK) return reject(st);
        }
        return FTQ_OK;
    }

    return encode_vk_fwht128_batch(
        enc,
        vk_buf_from_ftq_buf(op->data),
        op->batch,
        op->padded_width,
        vk_buf_from_ftq_buf(op->signs),
        op->pre_sign,
        is_f16);
}

} // namespace ftq_vulkan_internal
