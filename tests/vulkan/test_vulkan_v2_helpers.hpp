// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TEST_VULKAN_V2_HELPERS_HPP
#define FTQ_TEST_VULKAN_V2_HELPERS_HPP

#include "ftq/ftq.hpp"
#include "ftq/ftq_vulkan.h"
#include "../../src/vulkan/ftq_vulkan_internal.hpp"
#include "../cpu/test_cpu_v2_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ftq_vulkan_test {

using ftq_epilogue_desc = ftq_epilogue;

#ifndef FTQ_GEMM_DEFAULT
#define FTQ_GEMM_DEFAULT    0u
#endif
#ifndef FTQ_GEMM_ALLOW_FP16
#define FTQ_GEMM_ALLOW_FP16 FTQ_PREC_ALLOW_FP16
#endif
#ifndef FTQ_GEMM_ALLOW_W8A8
#define FTQ_GEMM_ALLOW_W8A8 FTQ_PREC_ALLOW_W8A8
#endif

#ifndef FTQ_EPILOGUE_PACKED_GATE_UP
#define FTQ_EPILOGUE_PACKED_GATE_UP FTQ_EPI_PACKED_GATE_UP
#endif
#ifndef FTQ_EPILOGUE_PACKED_SWAPPED
#define FTQ_EPILOGUE_PACKED_SWAPPED FTQ_EPI_PACKED_SWAPPED
#endif
#ifndef FTQ_EPILOGUE_EXT_UP
#define FTQ_EPILOGUE_EXT_UP         FTQ_EPI_EXT_UP
#endif

#ifndef FTQ_VULKAN_OP_FWHT
#define FTQ_VULKAN_OP_FWHT       FTQ_OP_FWHT128
#define FTQ_VULKAN_OP_DECODE     FTQ_OP_DECODE
#define FTQ_VULKAN_OP_DEQUANT_I8 1001u
#define FTQ_VULKAN_OP_GET_ROWS   FTQ_OP_GET_ROWS
#define FTQ_VULKAN_OP_GEMV       1002u
#define FTQ_VULKAN_OP_GEMM       FTQ_OP_LINEAR
#define FTQ_VULKAN_OP_MOE_GEMM   FTQ_OP_MOE_ROUTED
#endif

using ftq_vulkan_buffer = ::ftq_vulkan_buffer;

inline ftq_buf vk_buf_arg(const ftq_vulkan_buffer &b) {
    ftq_buf out{};
    out.handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b.buffer));
    out.offset = static_cast<uint64_t>(b.offset);
    out.size   = static_cast<uint64_t>(b.size);
    return out;
}

inline void ftq_epilogue_desc_init(ftq_epilogue *ep) {
    ftq_epilogue_init(ep);
}

struct ftq_moe_gemm_desc {
    uint32_t struct_size;
    uint32_t flags;
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_logical_experts;
    uint64_t ids_slot_stride_bytes;
    uint64_t ids_token_stride_bytes;
    uint64_t x_slot_stride_bytes;
    uint64_t x_token_stride_bytes;
    uint64_t y_slot_stride_bytes;
    uint64_t y_token_stride_bytes;
};

inline void ftq_moe_gemm_desc_init(ftq_moe_gemm_desc *d) {
    if (!d) return;
    std::memset(d, 0, sizeof(*d));
    d->struct_size = static_cast<uint32_t>(sizeof(*d));
    d->n_x_slots = 1u;
}

namespace detail {

inline std::mutex &enc_map_mu() {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<ftq_vk_encoder *, ftq_ctx *> &enc_map() {
    static std::unordered_map<ftq_vk_encoder *, ftq_ctx *> m;
    return m;
}

inline ftq_ctx *ctx_for_enc(ftq_vk_encoder *enc) {
    std::lock_guard<std::mutex> lk(enc_map_mu());
    auto it = enc_map().find(enc);
    return (it == enc_map().end()) ? nullptr : it->second;
}

inline const ::ftq_vulkan_ctx *unwrap_vk_ctx(const ftq_ctx *ctx) {
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_VULKAN) return nullptr;
    return static_cast<const ::ftq_vulkan_ctx *>(ctx->impl);
}

inline ::ftq_vulkan_ctx *unwrap_vk_ctx_mut(ftq_ctx *ctx) {
    if (!ctx || ctx->magic != FTQ_CTX_MAGIC || ctx->backend != FTQ_BACKEND_VULKAN) return nullptr;
    return static_cast<::ftq_vulkan_ctx *>(ctx->impl);
}

struct HostIoBuf {
    ::ftq_vulkan_ctx *vc = nullptr;
    VkBuffer          buf = VK_NULL_HANDLE;
    VkDeviceMemory    mem = VK_NULL_HANDLE;
    void             *mapped = nullptr;
    VkDeviceSize      size = 0;

    ~HostIoBuf() {
        if (vc && vc->device != VK_NULL_HANDLE) {
            if (mapped && mem != VK_NULL_HANDLE) vc->vk.vkUnmapMemory(vc->device, mem);
            if (buf != VK_NULL_HANDLE) vc->vk.vkDestroyBuffer(vc->device, buf, nullptr);
            if (mem != VK_NULL_HANDLE) vc->vk.vkFreeMemory(vc->device, mem, nullptr);
        }
    }

    ftq_status alloc(ftq_ctx *ctx, VkDeviceSize bytes, const void *init_data) {
        vc = unwrap_vk_ctx_mut(ctx);
        if (!vc) return FTQ_ERROR_INVALID_ARG;
        size = std::max<VkDeviceSize>(bytes, 16u);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vc->vk.vkCreateBuffer(vc->device, &bci, nullptr, &buf) != VK_SUCCESS) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        VkMemoryRequirements mr{};
        vc->vk.vkGetBufferMemoryRequirements(vc->device, buf, &mr);
        uint32_t mtype = UINT32_MAX;
        const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0u; i < vc->mem_props.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) != 0u &&
                (vc->mem_props.memoryTypes[i].propertyFlags & req) == req) {
                mtype = i;
                break;
            }
        }
        if (mtype == UINT32_MAX) return FTQ_ERROR_UNSUPPORTED;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mtype;
        if (vc->vk.vkAllocateMemory(vc->device, &mai, nullptr, &mem) != VK_SUCCESS) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        if (vc->vk.vkBindBufferMemory(vc->device, buf, mem, 0u) != VK_SUCCESS) {
            return FTQ_ERROR_BACKEND;
        }
        if (vc->vk.vkMapMemory(vc->device, mem, 0u, size, 0u, &mapped) != VK_SUCCESS) {
            return FTQ_ERROR_BACKEND;
        }
        if (init_data && bytes > 0u) {
            std::memcpy(mapped, init_data, static_cast<size_t>(bytes));
        } else if (bytes > 0u) {
            std::memset(mapped, 0, static_cast<size_t>(bytes));
        }
        return FTQ_OK;
    }

    ftq_buf as_buf(VkDeviceSize valid_bytes) const {
        return ftq_buf_vk(buf, 0u, valid_bytes);
    }
};

} // namespace detail

inline const ::ftq_vulkan_ctx *vk_test_ctx_impl(const ftq_ctx *ctx) {
    return detail::unwrap_vk_ctx(ctx);
}

inline ::ftq_vulkan_ctx *vk_test_ctx_impl(ftq_ctx *ctx) {
    return detail::unwrap_vk_ctx_mut(ctx);
}

inline bool vk_test_ctx_sg32_verified(const ftq_ctx *ctx) {
    const ::ftq_vulkan_ctx *vc = detail::unwrap_vk_ctx(ctx);
    return vc ? vc->sg32_verified : false;
}

inline uint32_t vk_test_ctx_max_wg_y(const ftq_ctx *ctx) {
    const ::ftq_vulkan_ctx *vc = detail::unwrap_vk_ctx(ctx);
    return vc ? vc->max_workgroup_count[1] : 0u;
}

inline const ftq_vulkan_internal::PendingSyncSubmission *vk_test_ctx_pending_sync_head(const ftq_ctx *ctx) {
    const ::ftq_vulkan_ctx *vc = detail::unwrap_vk_ctx(ctx);
    return vc ? vc->pending_sync_head : nullptr;
}

inline VkBuffer vk_test_weight_owned_buf(const ftq_weight *w) {
    if (!w || !w->impl) return VK_NULL_HANDLE;
    return static_cast<const ::ftq_vulkan_tensor *>(w->impl)->owned_blob.buffer;
}

inline VkDeviceMemory vk_test_weight_owned_mem(const ftq_weight *w) {
    if (!w || !w->impl) return VK_NULL_HANDLE;
    return static_cast<const ::ftq_vulkan_tensor *>(w->impl)->owned_blob.memory;
}

inline VkDeviceSize vk_test_weight_owned_size(const ftq_weight *w) {
    if (!w || !w->impl) return 0u;
    return static_cast<const ::ftq_vulkan_tensor *>(w->impl)->owned_blob.size;
}

inline bool vk_test_enc_used_scratches_empty(const ftq_vk_encoder *enc) {
    return enc ? enc->used_scratches.empty() : true;
}

inline ftq_status ftq_vulkan_create(int device_index, ftq_ctx **out_ctx) {
    return ftq_ctx_create_vulkan(device_index, out_ctx);
}

inline ftq_status ftq_vulkan_create_by_uuid(const uint8_t uuid[16], ftq_ctx **out_ctx) {
    return ftq_ctx_create_vulkan_by_uuid(uuid, out_ctx);
}

inline ftq_status ftq_vulkan_create_with_device(const ftq_vulkan_external_device_desc *desc,
                                                ftq_ctx **out_ctx) {
    return ftq_ctx_create_vulkan_with_device(desc, out_ctx);
}

inline void ftq_vulkan_destroy(ftq_ctx *ctx) {
    ftq_ctx_destroy(ctx);
}

inline const char *ftq_vulkan_device_name(const ftq_ctx *ctx) {
    static thread_local char name_buf[256];
    ftq_vulkan_device_info di{};
    ftq_vulkan_device_info_init(&di);
    if (ftq_vulkan_get_device_info(ctx, &di) != FTQ_OK) return nullptr;
    std::snprintf(name_buf, sizeof(name_buf), "%s", di.device_name);
    return name_buf;
}

inline ftq_status ftq_vulkan_encoder_create(ftq_ctx *ctx, ftq_vk_encoder **out_enc) {
    ftq_status st = ftq_vk_encoder_create(ctx, out_enc);
    if (st == FTQ_OK && out_enc && *out_enc) {
        std::lock_guard<std::mutex> lk(detail::enc_map_mu());
        detail::enc_map()[*out_enc] = ctx;
    }
    return st;
}

inline void ftq_vulkan_encoder_destroy(ftq_vk_encoder *enc) {
    if (enc) {
        std::lock_guard<std::mutex> lk(detail::enc_map_mu());
        detail::enc_map().erase(enc);
    }
    ftq_vk_encoder_destroy(enc);
}

inline ftq_status ftq_vulkan_encoder_begin(ftq_vk_encoder *enc, VkCommandBuffer cmd_buf) {
    return ftq_vk_encoder_begin(enc, cmd_buf);
}

inline ftq_status ftq_vulkan_encoder_set_scratch(ftq_vk_encoder *enc, ftq_vulkan_buffer scratch) {
    return ftq_vk_encoder_set_scratch(enc, vk_buf_arg(scratch));
}

inline ftq_status ftq_vulkan_encoder_end(ftq_vk_encoder *enc) {
    return ftq_vk_encoder_end(enc);
}

inline ftq_status ftq_vulkan_encoder_retire(ftq_vk_encoder *enc) {
    return ftq_vk_encoder_retire(enc);
}

inline ftq_status ftq_vulkan_tensor_create(ftq_ctx *ctx, const ftq_tensor *host_tensor, ftq_weight **out_w) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = host_tensor;
    return ftq_weight_bind(ctx, &bd, out_w);
}

inline ftq_status ftq_vulkan_tensor_from_blob_buffer(ftq_ctx *ctx, const uint8_t hdr64[64],
                                                     ftq_vulkan_buffer blob_buf, ftq_weight **out_w) {
    return ftq_weight_bind_blob(ctx, vk_buf_arg(blob_buf), hdr64, 1u, FTQ_BIND_DEFAULT, out_w);
}

inline void ftq_vulkan_tensor_destroy(ftq_weight *w) {
    ftq_weight_destroy(w);
}

inline int ftq_vulkan_tensor_is_w8a8_eligible(const ftq_weight *w) {
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    if (ftq_weight_get_info(w, &wi) != FTQ_OK) return 0;
    return (wi.caps & FTQ_WEIGHT_CAP_W8A8_ELIGIBLE) ? 1 : 0;
}

inline ftq_status ftq_vulkan_moe_table_from_blob_buffer(
    ftq_ctx *ctx, uint32_t n_slots, const uint8_t *host_headers64,
    ftq_vulkan_buffer blob_buf, uint64_t blob_stride_bytes, ftq_moe_table **out_tbl) {
    ftq_moe_part_desc pd{};
    ftq_moe_part_desc_init(&pd);
    pd.base = vk_buf_arg(blob_buf);
    pd.stride_bytes = blob_stride_bytes;
    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = n_slots;
    td.n_parts = 1u;
    td.parts = &pd;
    td.host_headers64 = host_headers64;
    return ftq_moe_table_create(ctx, &td, out_tbl);
}

inline void ftq_vulkan_moe_table_destroy(ftq_moe_table *tbl) {
    ftq_moe_table_destroy(tbl);
}

inline int ftq_vulkan_moe_table_is_w8a8_eligible(const ftq_moe_table *tbl) {
    ftq_moe_table_info mi{};
    ftq_moe_table_info_init(&mi);
    if (ftq_moe_table_get_info(tbl, 0u, &mi) != FTQ_OK) return 0;
    return (mi.caps & FTQ_MOE_CAP_W8A8_ELIGIBLE) ? 1 : 0;
}

inline int ftq_vulkan_moe_table_has_shared_rot_in(const ftq_moe_table *tbl) {
    ftq_moe_table_info mi{};
    ftq_moe_table_info_init(&mi);
    if (ftq_moe_table_get_info(tbl, 0u, &mi) != FTQ_OK) return 0;
    return (mi.caps & FTQ_MOE_CAP_SHARED_ROT_IN) ? 1 : 0;
}

inline int ftq_vulkan_moe_table_has_shared_rot_out(const ftq_moe_table *tbl) {
    ftq_moe_table_info mi{};
    ftq_moe_table_info_init(&mi);
    if (ftq_moe_table_get_info(tbl, 0u, &mi) != FTQ_OK) return 0;
    return (mi.caps & FTQ_MOE_CAP_SHARED_ROT_OUT) ? 1 : 0;
}

inline ftq_status ftq_vulkan_encode_fwht128_batch_f32(ftq_vk_encoder *enc,
                                                      ftq_vulkan_buffer data,
                                                      uint32_t batch, uint32_t padded_width,
                                                      ftq_vulkan_buffer signs, int pre_sign) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F32;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = vk_buf_arg(data);
    op.signs = vk_buf_arg(signs);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_fwht128(ctx, &cmd, &op);
}

inline ftq_status ftq_vulkan_encode_fwht128_batch_f16(ftq_vk_encoder *enc,
                                                      ftq_vulkan_buffer data,
                                                      uint32_t batch, uint32_t padded_width,
                                                      ftq_vulkan_buffer signs, int pre_sign) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F16;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = vk_buf_arg(data);
    op.signs = vk_buf_arg(signs);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_fwht128(ctx, &cmd, &op);
}

inline ftq_status ftq_vulkan_encode_decode_f32(ftq_vk_encoder *enc, const ftq_weight *w,
                                               ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes,
                                               uint32_t decode_flags) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F32;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = vk_buf_arg(dst);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_decode_f16(ftq_vk_encoder *enc, const ftq_weight *w,
                                               ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes,
                                               uint32_t decode_flags) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F16;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = vk_buf_arg(dst);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_dequant_i8(ftq_vk_encoder *enc, const ftq_weight *w,
                                               ftq_vulkan_buffer dst_q8, ptrdiff_t dst_row_stride_bytes,
                                               ftq_vulkan_buffer dst_scales, uint32_t decode_flags) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_I8;
    op.domain = FTQ_DOMAIN_STORED;
    op.flags = decode_flags;
    op.dst = vk_buf_arg(dst_q8);
    op.dst_scales = vk_buf_arg(dst_scales);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_get_rows_f32(ftq_vk_encoder *enc, const ftq_weight *w,
                                                 ftq_vulkan_buffer row_ids, uint32_t n_rows,
                                                 ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.n_rows = n_rows;
    op.dst_dtype = FTQ_DTYPE_F32;
    op.row_ids = vk_buf_arg(row_ids);
    op.dst = vk_buf_arg(dst);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_get_rows(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_gemv_f32(ftq_vk_encoder *enc, const ftq_weight *w,
                                             ftq_vulkan_buffer x, ftq_vulkan_buffer y) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x = vk_buf_arg(x);
    op.y = vk_buf_arg(y);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_gemv_f16(ftq_vk_encoder *enc, const ftq_weight *w,
                                             ftq_vulkan_buffer x, ftq_vulkan_buffer y) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F16;
    op.y_dtype = FTQ_DTYPE_F16;
    op.x = vk_buf_arg(x);
    op.y = vk_buf_arg(y);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_gemm_f32(ftq_vk_encoder *enc, const ftq_weight *w,
                                             uint32_t batch,
                                             ftq_vulkan_buffer x, ptrdiff_t x_row_stride_bytes,
                                             ftq_vulkan_buffer y, ptrdiff_t y_row_stride_bytes,
                                             uint32_t gemm_flags) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = vk_buf_arg(x);
    op.y = vk_buf_arg(y);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_gemm_f32_with_epilogue(
    ftq_vk_encoder *enc, const ftq_weight *w, const ftq_weight *w_gate,
    uint32_t batch,
    ftq_vulkan_buffer x, ptrdiff_t x_row_stride_bytes,
    ftq_vulkan_buffer bias, ftq_vulkan_buffer gate_bias,
    const ftq_epilogue *epilogue,
    ftq_vulkan_buffer y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording || !epilogue) return FTQ_ERROR_INVALID_ARG;
    if (epilogue->struct_size < sizeof(ftq_epilogue) || epilogue->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::vector<uint8_t> ep_storage(epilogue->struct_size);
    std::memcpy(ep_storage.data(), epilogue, epilogue->struct_size);
    auto *ep = reinterpret_cast<ftq_epilogue *>(ep_storage.data());
    ep->w_gate = w_gate;
    if ((ep->flags & FTQ_EPI_EXT_UP) != 0u) {
        ep->external_up = vk_buf_arg(bias);
        ep->external_up_row_stride_bytes = ep->bias_row_stride_bytes;
        ep->bias_kind = FTQ_BIAS_NONE;
        ep->bias = ftq_buf_null();
        ep->bias_row_stride_bytes = 0ull;
        ep->bias_token_stride_bytes = 0ull;
    } else {
        ep->bias = vk_buf_arg(bias);
    }
    ep->gate_bias = vk_buf_arg(gate_bias);
    if (ep->glu_op == FTQ_GLU_SITU) {
        ep->flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
    } else {
        if (ep->glu_alpha != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_ALPHA;
        if (ep->glu_limit != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_LIMIT;
    }

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = vk_buf_arg(x);
    op.y = vk_buf_arg(y);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    op.epilogue = ep;
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_vulkan_encode_moe_gemm_f32(
    ftq_vk_encoder *enc, const ftq_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer y) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording || !desc) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::vector<uint8_t> op_storage(sizeof(ftq_moe_routed_op) + (desc->struct_size - sizeof(ftq_moe_gemm_desc)));
    std::memset(op_storage.data(), 0, op_storage.size());
    auto *op = reinterpret_cast<ftq_moe_routed_op *>(op_storage.data());
    ftq_moe_routed_op_init(op);
    op->struct_size = static_cast<uint32_t>(op_storage.size());
    if (desc->struct_size > sizeof(ftq_moe_gemm_desc)) {
        std::memcpy(op_storage.data() + sizeof(ftq_moe_routed_op),
                    reinterpret_cast<const uint8_t *>(desc) + sizeof(ftq_moe_gemm_desc),
                    desc->struct_size - sizeof(ftq_moe_gemm_desc));
    }
    op->n_tokens = desc->n_tokens;
    op->top_k = desc->top_k;
    op->n_x_slots = desc->n_x_slots;
    op->n_logical_experts = desc->n_logical_experts;
    op->prec_flags = FTQ_PREC_F32;
    op->flags = desc->flags;
    op->ids = vk_buf_arg(ids);
    op->expert_to_slot = vk_buf_arg(expert_to_slot);
    op->x = vk_buf_arg(x);
    op->y = vk_buf_arg(y);
    op->ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op->ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op->x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op->x_token_stride_bytes = desc->x_token_stride_bytes;
    op->y_slot_stride_bytes = desc->y_slot_stride_bytes;
    op->y_token_stride_bytes = desc->y_token_stride_bytes;
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_moe_routed(ctx, &cmd, ftq_projection{tbl, 0u, 0u}, op);
}

inline ftq_status ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
    ftq_vk_encoder *enc, const ftq_moe_table *tbl, const ftq_moe_table *tbl_gate,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer bias, ftq_vulkan_buffer gate_bias,
    const ftq_epilogue *epilogue,
    ftq_vulkan_buffer y) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording || !desc || !epilogue) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u ||
        epilogue->struct_size < sizeof(ftq_epilogue) || epilogue->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::vector<uint8_t> ep_storage(epilogue->struct_size);
    std::memcpy(ep_storage.data(), epilogue, epilogue->struct_size);
    auto *ep = reinterpret_cast<ftq_epilogue *>(ep_storage.data());
    ep->gate_proj = ftq_projection{tbl_gate, 0u, 0u};
    ep->bias = vk_buf_arg(bias);
    ep->gate_bias = vk_buf_arg(gate_bias);
    if (ep->glu_op == FTQ_GLU_SITU) {
        ep->flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
    } else {
        if (ep->glu_alpha != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_ALPHA;
        if (ep->glu_limit != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_LIMIT;
    }

    ftq_moe_routed_op op{};
    ftq_moe_routed_op_init(&op);
    op.n_tokens = desc->n_tokens;
    op.top_k = desc->top_k;
    op.n_x_slots = desc->n_x_slots;
    op.n_logical_experts = desc->n_logical_experts;
    op.prec_flags = desc->flags & (FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8);
    op.flags = desc->flags & ~(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8);
    op.ids = vk_buf_arg(ids);
    op.expert_to_slot = vk_buf_arg(expert_to_slot);
    op.x = vk_buf_arg(x);
    op.y = vk_buf_arg(y);
    op.ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op.ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op.x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op.x_token_stride_bytes = desc->x_token_stride_bytes;
    op.y_slot_stride_bytes = desc->y_slot_stride_bytes;
    op.y_token_stride_bytes = desc->y_token_stride_bytes;
    op.epilogue = ep;
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_moe_routed(ctx, &cmd, ftq_projection{tbl, 0u, 0u}, &op);
}

inline ftq_status ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
    ftq_vk_encoder *enc, const ftq_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    ftq_vulkan_buffer residual, uint64_t residual_row_stride_bytes,
    ftq_vulkan_buffer y, uint64_t y_row_stride_bytes) {
    ftq_ctx *ctx = detail::ctx_for_enc(enc);
    if (!ctx || !enc || !enc->recording || !desc) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::vector<uint8_t> op_storage(sizeof(ftq_moe_routed_op) + (desc->struct_size - sizeof(ftq_moe_gemm_desc)));
    std::memset(op_storage.data(), 0, op_storage.size());
    auto *op = reinterpret_cast<ftq_moe_routed_op *>(op_storage.data());
    ftq_moe_routed_op_init(op);
    op->struct_size = static_cast<uint32_t>(op_storage.size());
    if (desc->struct_size > sizeof(ftq_moe_gemm_desc)) {
        std::memcpy(op_storage.data() + sizeof(ftq_moe_routed_op),
                    reinterpret_cast<const uint8_t *>(desc) + sizeof(ftq_moe_gemm_desc),
                    desc->struct_size - sizeof(ftq_moe_gemm_desc));
    }
    op->n_tokens = desc->n_tokens;
    op->top_k = desc->top_k;
    op->n_x_slots = desc->n_x_slots;
    op->n_logical_experts = desc->n_logical_experts;
    op->prec_flags = FTQ_PREC_F32;
    op->flags = desc->flags;
    op->output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
    op->ids = vk_buf_arg(ids);
    op->expert_to_slot = vk_buf_arg(expert_to_slot);
    op->x = vk_buf_arg(x);
    op->y = vk_buf_arg(y);
    op->probs = vk_buf_arg(probs);
    op->residual = vk_buf_arg(residual);
    op->ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op->ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op->x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op->x_token_stride_bytes = desc->x_token_stride_bytes;
    op->y_slot_stride_bytes = desc->y_slot_stride_bytes;
    op->y_token_stride_bytes = desc->y_token_stride_bytes;
    op->probs_slot_stride_bytes = probs_slot_stride_bytes;
    op->probs_token_stride_bytes = probs_token_stride_bytes;
    op->residual_row_stride_bytes = residual_row_stride_bytes;
    op->y_token_stride_bytes = y_row_stride_bytes;
    ftq_cmd cmd = ftq_cmd_vulkan(enc, ftq_buf_null());
    return ftq_moe_routed(ctx, &cmd, ftq_projection{tbl, 0u, 0u}, op);
}

inline ftq_status ftq_vulkan_workspace_size(const ftq_ctx *ctx, uint32_t op_kind,
                                            const ftq_weight *w, uint32_t batch,
                                            uint32_t flags, size_t *out_bytes, size_t *out_align) {
    if (!ctx || !out_bytes || !out_align) return FTQ_ERROR_INVALID_ARG;
    *out_bytes = 0u;
    *out_align = 16u;
    ftq_op_check_arg arg{};
    ftq_op_check_arg_init(&arg, 0u);
    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    switch (op_kind) {
        case FTQ_VULKAN_OP_FWHT: {
            ftq_fwht128_op op{};
            ftq_fwht128_op_init(&op);
            op.batch = batch;
            op.padded_width = 128u;
            arg.op_kind = FTQ_OP_FWHT128;
            arg.op_desc = &op;
            ftq_status st = ftq_op_check(ctx, &arg, &req);
            if (st != FTQ_OK) return st;
            if (!req.supported) return req.reject_reason;
            *out_bytes = req.scratch_bytes;
            *out_align = req.scratch_align;
            return FTQ_OK;
        }
        case FTQ_VULKAN_OP_DECODE:
        case FTQ_VULKAN_OP_DEQUANT_I8: {
            if (!w || w->owner_ctx != ctx) return FTQ_ERROR_INVALID_ARG;
            ftq_decode_op op{};
            ftq_decode_op_init(&op);
            op.dst_dtype = (op_kind == FTQ_VULKAN_OP_DEQUANT_I8) ? FTQ_DTYPE_I8 : FTQ_DTYPE_F32;
            op.domain = (op_kind == FTQ_VULKAN_OP_DEQUANT_I8 || (flags & FTQ_DECODE_KEEP_ROTATED))
                ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
            op.flags = flags;
            arg.op_kind = FTQ_OP_DECODE;
            arg.weight = w;
            arg.op_desc = &op;
            ftq_status st = ftq_op_check(ctx, &arg, &req);
            if (st != FTQ_OK) return st;
            if (!req.supported) return req.reject_reason;
            *out_bytes = req.scratch_bytes;
            *out_align = req.scratch_align;
            return FTQ_OK;
        }
        case FTQ_VULKAN_OP_GET_ROWS: {
            if (!w || w->owner_ctx != ctx) return FTQ_ERROR_INVALID_ARG;
            ftq_get_rows_op op{};
            ftq_get_rows_op_init(&op);
            op.n_rows = batch;
            arg.op_kind = FTQ_OP_GET_ROWS;
            arg.weight = w;
            arg.op_desc = &op;
            ftq_status st = ftq_op_check(ctx, &arg, &req);
            if (st != FTQ_OK) return st;
            if (!req.supported) return req.reject_reason;
            *out_bytes = req.scratch_bytes;
            *out_align = req.scratch_align;
            return FTQ_OK;
        }
        case FTQ_VULKAN_OP_GEMV:
        case FTQ_VULKAN_OP_GEMM: {
            if (!w || w->owner_ctx != ctx) return FTQ_ERROR_INVALID_ARG;
            ftq_linear_op op{};
            ftq_linear_op_init(&op);
            op.batch = (op_kind == FTQ_VULKAN_OP_GEMV) ? 1u : std::max(batch, 1u);
            arg.op_kind = FTQ_OP_LINEAR;
            arg.weight = w;
            arg.op_desc = &op;
            ftq_status st = ftq_op_check(ctx, &arg, &req);
            if (st != FTQ_OK) return st;
            if (!req.supported) return req.reject_reason;
            *out_bytes = req.scratch_bytes;
            *out_align = req.scratch_align;
            return FTQ_OK;
        }
        default:
            return FTQ_ERROR_UNSUPPORTED;
    }
}

inline ftq_status ftq_vulkan_moe_workspace_size(
    const ftq_ctx *ctx, const ftq_moe_table *tbl,
    const ftq_moe_gemm_desc *desc, size_t *out_bytes, size_t *out_align) {
    if (!ctx || !tbl || tbl->owner_ctx != ctx || !desc || !out_bytes || !out_align) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::vector<uint8_t> op_storage(sizeof(ftq_moe_routed_op) + (desc->struct_size - sizeof(ftq_moe_gemm_desc)));
    std::memset(op_storage.data(), 0, op_storage.size());
    auto *op = reinterpret_cast<ftq_moe_routed_op *>(op_storage.data());
    ftq_moe_routed_op_init(op);
    op->struct_size = static_cast<uint32_t>(op_storage.size());
    if (desc->struct_size > sizeof(ftq_moe_gemm_desc)) {
        std::memcpy(op_storage.data() + sizeof(ftq_moe_routed_op),
                    reinterpret_cast<const uint8_t *>(desc) + sizeof(ftq_moe_gemm_desc),
                    desc->struct_size - sizeof(ftq_moe_gemm_desc));
    }
    op->n_tokens = desc->n_tokens;
    op->top_k = desc->top_k;
    op->n_x_slots = desc->n_x_slots;
    op->n_logical_experts = desc->n_logical_experts;
    op->prec_flags = FTQ_PREC_F32;
    op->flags = desc->flags;
    op->ids_slot_stride_bytes = desc->ids_slot_stride_bytes;
    op->ids_token_stride_bytes = desc->ids_token_stride_bytes;
    op->x_slot_stride_bytes = desc->x_slot_stride_bytes;
    op->x_token_stride_bytes = desc->x_token_stride_bytes;
    op->y_slot_stride_bytes = desc->y_slot_stride_bytes;
    op->y_token_stride_bytes = desc->y_token_stride_bytes;

    ftq_op_check_arg arg{};
    ftq_op_check_arg_init(&arg, FTQ_OP_MOE_ROUTED);
    arg.moe_proj = ftq_projection{tbl, 0u, 0u};
    arg.op_desc = op;
    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    ftq_status st = ftq_op_check(ctx, &arg, &req);
    if (st != FTQ_OK) return st;
    if (!req.supported) return req.reject_reason;
    *out_bytes = req.scratch_bytes;
    *out_align = req.scratch_align;
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_decode_f32(ftq_ctx *ctx, const ftq_weight *w,
                                        float *dst, uint32_t decode_flags) {
    if (!ctx || !w || w->owner_ctx != ctx || !dst) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? wi.padded_rows : wi.fmt.rows;
    const uint32_t out_cols = padded ? wi.padded_cols : wi.fmt.cols;
    const VkDeviceSize bytes = VkDeviceSize(out_rows) * out_cols * sizeof(float);

    detail::HostIoBuf out_buf;
    FTQ_VK_RETURN_IF_ERR(out_buf.alloc(ctx, bytes, nullptr));
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F32;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = out_buf.as_buf(bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_decode(ctx, &cmd, w, &op));
    std::memcpy(dst, out_buf.mapped, static_cast<size_t>(bytes));
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_decode_f16(ftq_ctx *ctx, const ftq_weight *w,
                                        uint16_t *dst, uint32_t decode_flags) {
    if (!ctx || !w || w->owner_ctx != ctx || !dst) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? wi.padded_rows : wi.fmt.rows;
    const uint32_t out_cols = padded ? wi.padded_cols : wi.fmt.cols;
    const VkDeviceSize bytes = VkDeviceSize(out_rows) * out_cols * sizeof(uint16_t);

    detail::HostIoBuf out_buf;
    FTQ_VK_RETURN_IF_ERR(out_buf.alloc(ctx, bytes, nullptr));
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F16;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = out_buf.as_buf(bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_decode(ctx, &cmd, w, &op));
    std::memcpy(dst, out_buf.mapped, static_cast<size_t>(bytes));
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_dequant_i8(ftq_ctx *ctx, const ftq_weight *w,
                                        int8_t *dst_q8, float *dst_row_scales) {
    if (!ctx || !w || w->owner_ctx != ctx || !dst_q8 || !dst_row_scales) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    const VkDeviceSize q8_bytes = VkDeviceSize(wi.fmt.rows) * wi.fmt.cols;
    const VkDeviceSize sc_bytes = VkDeviceSize(wi.fmt.rows) * sizeof(float);

    detail::HostIoBuf q8_buf, sc_buf;
    FTQ_VK_RETURN_IF_ERR(q8_buf.alloc(ctx, q8_bytes, nullptr));
    FTQ_VK_RETURN_IF_ERR(sc_buf.alloc(ctx, sc_bytes, nullptr));
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_I8;
    op.domain = FTQ_DOMAIN_STORED;
    op.dst = q8_buf.as_buf(q8_bytes);
    op.dst_scales = sc_buf.as_buf(sc_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_decode(ctx, &cmd, w, &op));
    std::memcpy(dst_q8, q8_buf.mapped, static_cast<size_t>(q8_bytes));
    std::memcpy(dst_row_scales, sc_buf.mapped, static_cast<size_t>(sc_bytes));
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_get_rows_f32(ftq_ctx *ctx, const ftq_weight *w,
                                          const int32_t *row_ids, uint32_t n_rows,
                                          float *dst, ptrdiff_t dst_row_stride_bytes) {
    if (!ctx || !w || w->owner_ctx != ctx) return FTQ_ERROR_INVALID_ARG;
    if (n_rows == 0u) return FTQ_OK;
    if (!row_ids || !dst) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_row_stride_bytes(
        dst_row_stride_bytes == 0 ? ptrdiff_t(wi.fmt.cols) * 4 : dst_row_stride_bytes,
        sizeof(float), wi.fmt.cols, n_rows));

    const VkDeviceSize ids_bytes = VkDeviceSize(n_rows) * sizeof(int32_t);
    const VkDeviceSize tight_bytes = VkDeviceSize(n_rows) * wi.fmt.cols * sizeof(float);
    detail::HostIoBuf ids_buf, dst_buf;
    FTQ_VK_RETURN_IF_ERR(ids_buf.alloc(ctx, ids_bytes, row_ids));
    FTQ_VK_RETURN_IF_ERR(dst_buf.alloc(ctx, tight_bytes, nullptr));

    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.n_rows = n_rows;
    op.dst_dtype = FTQ_DTYPE_F32;
    op.row_ids = ids_buf.as_buf(ids_bytes);
    op.dst = dst_buf.as_buf(tight_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_get_rows(ctx, &cmd, w, &op));

    if (dst_row_stride_bytes == 0 || size_t(dst_row_stride_bytes) == size_t(wi.fmt.cols) * sizeof(float)) {
        std::memcpy(dst, dst_buf.mapped, static_cast<size_t>(tight_bytes));
    } else {
        const auto *src = static_cast<const float *>(dst_buf.mapped);
        for (uint32_t r = 0u; r < n_rows; ++r) {
            std::memcpy(reinterpret_cast<uint8_t *>(dst) + size_t(r) * size_t(dst_row_stride_bytes),
                        src + size_t(r) * wi.fmt.cols, size_t(wi.fmt.cols) * sizeof(float));
        }
    }
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_gemv_f32(ftq_ctx *ctx, const ftq_weight *w,
                                      const float *x, float *y) {
    if (!ctx || !w || w->owner_ctx != ctx || !x || !y) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    const VkDeviceSize x_bytes = VkDeviceSize(wi.fmt.cols) * sizeof(float);
    const VkDeviceSize y_bytes = VkDeviceSize(wi.fmt.rows) * sizeof(float);
    detail::HostIoBuf dx, dy;
    FTQ_VK_RETURN_IF_ERR(dx.alloc(ctx, x_bytes, x));
    FTQ_VK_RETURN_IF_ERR(dy.alloc(ctx, y_bytes, nullptr));
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x = dx.as_buf(x_bytes);
    op.y = dy.as_buf(y_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_linear(ctx, &cmd, w, &op));
    std::memcpy(y, dy.mapped, static_cast<size_t>(y_bytes));
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_gemv_f16(ftq_ctx *ctx, const ftq_weight *w,
                                      const uint16_t *x, uint16_t *y) {
    if (!ctx || !w || w->owner_ctx != ctx || !x || !y) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    const VkDeviceSize x_bytes = VkDeviceSize(wi.fmt.cols) * sizeof(uint16_t);
    const VkDeviceSize y_bytes = VkDeviceSize(wi.fmt.rows) * sizeof(uint16_t);
    detail::HostIoBuf dx, dy;
    FTQ_VK_RETURN_IF_ERR(dx.alloc(ctx, x_bytes, x));
    FTQ_VK_RETURN_IF_ERR(dy.alloc(ctx, y_bytes, nullptr));
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F16;
    op.y_dtype = FTQ_DTYPE_F16;
    op.x = dx.as_buf(x_bytes);
    op.y = dy.as_buf(y_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_linear(ctx, &cmd, w, &op));
    std::memcpy(y, dy.mapped, static_cast<size_t>(y_bytes));
    return FTQ_OK;
}

inline ftq_status ftq_vulkan_gemm_f32(ftq_ctx *ctx, const ftq_weight *w,
                                      uint32_t batch,
                                      const float *x, ptrdiff_t x_row_stride_bytes,
                                      float *y, ptrdiff_t y_row_stride_bytes,
                                      uint32_t gemm_flags) {
    if (!ctx || !w || w->owner_ctx != ctx) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    FTQ_VK_RETURN_IF_ERR(ftq_weight_get_info(w, &wi));
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if (batch > 0u && (!x || !y)) return FTQ_ERROR_INVALID_ARG;
    if (x_row_stride_bytes > 0) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_row_stride_bytes(
            x_row_stride_bytes, sizeof(float), wi.fmt.cols, batch ? batch : 1u));
    }
    if (y_row_stride_bytes > 0) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_row_stride_bytes(
            y_row_stride_bytes, sizeof(float), wi.fmt.rows, batch ? batch : 1u));
    }
    if (batch == 0u) return FTQ_OK;

    const size_t x_rs = x_row_stride_bytes ? size_t(x_row_stride_bytes) : size_t(wi.fmt.cols) * sizeof(float);
    const size_t y_rs = y_row_stride_bytes ? size_t(y_row_stride_bytes) : size_t(wi.fmt.rows) * sizeof(float);
    const size_t x_span = (batch - 1u) * x_rs + size_t(wi.fmt.cols) * sizeof(float);
    const size_t y_span = (batch - 1u) * y_rs + size_t(wi.fmt.rows) * sizeof(float);

    detail::HostIoBuf dx, dy;
    FTQ_VK_RETURN_IF_ERR(dx.alloc(ctx, x_span, x));
    FTQ_VK_RETURN_IF_ERR(dy.alloc(ctx, y_span, nullptr));
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = dx.as_buf(x_span);
    op.y = dy.as_buf(y_span);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_vulkan(nullptr, ftq_buf_null());
    FTQ_VK_RETURN_IF_ERR(ftq_linear(ctx, &cmd, w, &op));
    std::memcpy(y, dy.mapped, y_span);
    return FTQ_OK;
}

} // namespace ftq_vulkan_test

#endif /* FTQ_TEST_VULKAN_V2_HELPERS_HPP */
