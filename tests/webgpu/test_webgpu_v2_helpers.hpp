// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TEST_WEBGPU_V2_HELPERS_HPP
#define FTQ_TEST_WEBGPU_V2_HELPERS_HPP

#include "ftq/ftq.hpp"
#include "ftq/ftq_webgpu.h"
#include "../../src/core/ftq_internal.hpp"
#include "../cpu/test_cpu_v2_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace ftq_webgpu_test {

using ftq_webgpu_ctx    = ftq_ctx;
using ftq_webgpu_tensor = ftq_weight;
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

inline void ftq_epilogue_desc_init(ftq_epilogue *ep) {
    ftq_epilogue_init(ep);
}

namespace detail {

inline ftq_buf wgpu_buf_arg(WGPUBuffer buf, uint64_t off) {
    if (!buf) return ftq_buf_null();
    const uint64_t total = wgpuBufferGetSize(buf);
    const uint64_t span = (total > off) ? (total - off) : 0ull;
    return ftq_buf_wgpu(buf, off, span);
}

inline WGPUBuffer create_storage_buf(WGPUDevice dev, uint64_t bytes, const void *init_data) {
    const uint64_t sz = std::max<uint64_t>((bytes + 3ull) & ~3ull, 16ull);
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
    bd.size = sz;
    bd.mappedAtCreation = (init_data != nullptr && bytes > 0u) ? 1u : 0u;
    WGPUBuffer buf = wgpuDeviceCreateBuffer(dev, &bd);
    if (!buf) return nullptr;
    if (init_data && bytes > 0u) {
        void *mapped = wgpuBufferGetMappedRange(buf, 0u, static_cast<size_t>(sz));
        if (!mapped) {
            wgpuBufferUnmap(buf);
            wgpuBufferRelease(buf);
            return nullptr;
        }
        std::memcpy(mapped, init_data, static_cast<size_t>(bytes));
        if (sz > bytes) {
            std::memset(static_cast<uint8_t *>(mapped) + bytes, 0, static_cast<size_t>(sz - bytes));
        }
        wgpuBufferUnmap(buf);
    }
    return buf;
}

inline bool read_back_buf(ftq_ctx *ctx, WGPUBuffer src, uint64_t off, size_t bytes, void *dst) {
    if (!ctx || !src) return false;
    if (bytes == 0u) return true;
    if (!dst) return false;
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    if (!dev || !queue) return false;

    const uint64_t csz = (uint64_t(bytes) + 3ull) & ~3ull;
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    bd.size = csz;
    WGPUBuffer stg = wgpuDeviceCreateBuffer(dev, &bd);
    if (!stg) return false;

    WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(e, src, off, stg, 0u, csz);
    WGPUCommandBuffer c = wgpuCommandEncoderFinish(e, nullptr);
    wgpuCommandEncoderRelease(e);
    wgpuQueueSubmit(queue, 1u, &c);
    wgpuCommandBufferRelease(c);

    struct MS {
        std::atomic<bool> done{false};
        WGPUMapAsyncStatus st = WGPUMapAsyncStatus_Error;
    };
    auto ms = std::make_shared<MS>();
    auto *mholder = new std::shared_ptr<MS>(ms);
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode = WGPUCallbackMode_AllowSpontaneous;
    mcb.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void *u1, void *) {
        auto *h = static_cast<std::shared_ptr<MS> *>(u1);
        std::shared_ptr<MS> p = *h;
        delete h;
        p->st = s;
        p->done.store(true, std::memory_order_release);
    };
    mcb.userdata1 = mholder;
    wgpuBufferMapAsync(stg, WGPUMapMode_Read, 0u, static_cast<size_t>(csz), mcb);

    WGPUBuffer pump_buf = nullptr;
    for (int tries = 0; !ms->done.load(std::memory_order_acquire) && tries < 64; ++tries) {
        if (!pump_buf) pump_buf = create_storage_buf(dev, 128u * sizeof(float), nullptr);
        if (!pump_buf) break;
        ftq_fwht128_op fop{};
        ftq_fwht128_op_init(&fop);
        fop.dtype = FTQ_DTYPE_F32;
        fop.batch = 1u;
        fop.padded_width = 128u;
        fop.pre_sign = 1;
        fop.data = ftq_buf_wgpu(pump_buf, 0u, 128u * sizeof(float));
        ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
        (void)ftq_fwht128(ctx, &cmd, &fop);
    }
    if (pump_buf) wgpuBufferRelease(pump_buf);

    const bool ok = ms->done.load(std::memory_order_acquire) && ms->st == WGPUMapAsyncStatus_Success;
    if (ok) {
        const void *p = wgpuBufferGetConstMappedRange(stg, 0u, static_cast<size_t>(csz));
        std::memcpy(dst, p, bytes);
        wgpuBufferUnmap(stg);
    }
    wgpuBufferRelease(stg);
    return ok;
}

struct ScopedWgpuBuf {
    WGPUBuffer buf = nullptr;
    ~ScopedWgpuBuf() {
        if (buf) wgpuBufferRelease(buf);
    }
    bool alloc(WGPUDevice dev, uint64_t bytes, const void *init_data) {
        buf = create_storage_buf(dev, bytes, init_data);
        return buf != nullptr;
    }
    ftq_buf as_buf(uint64_t valid_bytes) const {
        return buf ? ftq_buf_wgpu(buf, 0u, valid_bytes) : ftq_buf_null();
    }
};

inline bool query_device_limits(const ftq_ctx *ctx, WGPULimits *out_lim) {
    if (!ctx || !out_lim) return false;
    *out_lim = WGPULimits{};
    WGPUDevice dev = ftq_webgpu_device(ctx);
    return dev && wgpuDeviceGetLimits(dev, out_lim) == WGPUStatus_Success;
}

} // namespace detail

inline ftq_status ftq_webgpu_create(ftq_ctx **out_ctx) {
    return ftq_ctx_create_webgpu(out_ctx);
}

inline ftq_status ftq_webgpu_create_selected(const ftq_webgpu_adapter_desc *desc, ftq_ctx **out_ctx) {
    return ftq_ctx_create_webgpu_selected(desc, out_ctx);
}

inline ftq_status ftq_webgpu_create_with_device(WGPUInstance instance, WGPUDevice device,
                                                WGPUQueue queue, ftq_ctx **out_ctx) {
    return ftq_ctx_create_webgpu_with_device(instance, device, queue, out_ctx);
}

inline void ftq_webgpu_destroy(ftq_ctx *ctx) {
    ftq_ctx_destroy(ctx);
}

inline const char *ftq_webgpu_device_name(const ftq_ctx *ctx) {
    static thread_local char name_buf[128];
    ftq_ctx_info ci{};
    ftq_ctx_info_init(&ci);
    if (ftq_ctx_get_info(ctx, &ci) != FTQ_OK || ci.device_name[0] == '\0') return nullptr;
    std::snprintf(name_buf, sizeof(name_buf), "%s", ci.device_name);
    return name_buf;
}

inline ftq_status ftq_webgpu_tensor_create(ftq_ctx *ctx, const ftq_tensor *host_tensor, ftq_weight **out_w) {
    ftq_weight_bind_desc bd{};
    ftq_weight_bind_desc_init(&bd);
    bd.flags = FTQ_BIND_FROM_HOST_TENSOR;
    bd.host_tensor = host_tensor;
    return ftq_weight_bind(ctx, &bd, out_w);
}

inline void ftq_webgpu_tensor_destroy(ftq_weight *w) {
    ftq_weight_destroy(w);
}

inline ftq_status ftq_webgpu_encode_decode_f32(ftq_ctx *ctx, const ftq_weight *w,
                                               WGPUCommandEncoder enc, WGPUBuffer dst, uint64_t dst_off,
                                               ptrdiff_t dst_row_stride_bytes, uint32_t decode_flags) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F32;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = detail::wgpu_buf_arg(dst, dst_off);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_encode_decode_f16(ftq_ctx *ctx, const ftq_weight *w,
                                               WGPUCommandEncoder enc, WGPUBuffer dst, uint64_t dst_off,
                                               ptrdiff_t dst_row_stride_bytes, uint32_t decode_flags) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F16;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = detail::wgpu_buf_arg(dst, dst_off);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_decode(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_encode_fwht128_batch_f32(ftq_ctx *ctx, WGPUCommandEncoder enc,
                                                      WGPUBuffer data, uint64_t data_off,
                                                      uint32_t batch, uint32_t padded_width,
                                                      WGPUBuffer signs, uint64_t signs_off, int pre_sign) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F32;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = detail::wgpu_buf_arg(data, data_off);
    op.signs = detail::wgpu_buf_arg(signs, signs_off);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_fwht128(ctx, &cmd, &op);
}

inline ftq_status ftq_webgpu_encode_fwht128_batch_f16(ftq_ctx *ctx, WGPUCommandEncoder enc,
                                                      WGPUBuffer data, uint64_t data_off,
                                                      uint32_t batch, uint32_t padded_width,
                                                      WGPUBuffer signs, uint64_t signs_off, int pre_sign) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F16;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = detail::wgpu_buf_arg(data, data_off);
    op.signs = detail::wgpu_buf_arg(signs, signs_off);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_fwht128(ctx, &cmd, &op);
}

inline ftq_status ftq_webgpu_encode_get_rows_f32(ftq_ctx *ctx, const ftq_weight *w,
                                                 WGPUCommandEncoder enc,
                                                 WGPUBuffer row_ids, uint64_t ids_off, uint32_t n_rows,
                                                 WGPUBuffer dst, uint64_t dst_off,
                                                 ptrdiff_t dst_row_stride_bytes) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F32;
    op.n_rows = n_rows;
    op.row_ids = detail::wgpu_buf_arg(row_ids, ids_off);
    op.dst = detail::wgpu_buf_arg(dst, dst_off);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_get_rows(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_encode_gemv_f32(ftq_ctx *ctx, const ftq_weight *w,
                                             WGPUCommandEncoder enc,
                                             WGPUBuffer x, uint64_t x_off,
                                             WGPUBuffer y, uint64_t y_off) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x = detail::wgpu_buf_arg(x, x_off);
    op.y = detail::wgpu_buf_arg(y, y_off);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_encode_gemv_f16(ftq_ctx *ctx, const ftq_weight *w,
                                             WGPUCommandEncoder enc,
                                             WGPUBuffer x, uint64_t x_off,
                                             WGPUBuffer y, uint64_t y_off) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F16;
    op.y_dtype = FTQ_DTYPE_F16;
    op.x = detail::wgpu_buf_arg(x, x_off);
    op.y = detail::wgpu_buf_arg(y, y_off);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_encode_gemm_f32(ftq_ctx *ctx, const ftq_weight *w,
                                             WGPUCommandEncoder enc, uint32_t batch,
                                             WGPUBuffer x, uint64_t x_off, ptrdiff_t x_row_stride_bytes,
                                             WGPUBuffer y, uint64_t y_off, ptrdiff_t y_row_stride_bytes,
                                             uint32_t gemm_flags) {
    if (!ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = detail::wgpu_buf_arg(x, x_off);
    op.y = detail::wgpu_buf_arg(y, y_off);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_encode_gemm_f32_with_epilogue(
    ftq_ctx *ctx, const ftq_weight *w, const ftq_weight *w_gate,
    WGPUCommandEncoder enc, uint32_t batch,
    WGPUBuffer x, uint64_t x_off, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer bias, uint64_t bias_off,
    WGPUBuffer gate_bias, uint64_t gate_bias_off,
    const ftq_epilogue *epilogue,
    WGPUBuffer y, uint64_t y_off, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags) {
    if (!ctx || !enc || !epilogue) return FTQ_ERROR_INVALID_ARG;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if (epilogue->struct_size < sizeof(ftq_epilogue) || epilogue->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    std::vector<uint8_t> ep_storage(epilogue->struct_size);
    std::memcpy(ep_storage.data(), epilogue, epilogue->struct_size);
    auto *ep = reinterpret_cast<ftq_epilogue *>(ep_storage.data());
    ep->w_gate = w_gate;
    if ((ep->flags & FTQ_EPI_EXT_UP) != 0u) {
        ep->external_up = detail::wgpu_buf_arg(bias, bias_off);
        ep->external_up_row_stride_bytes = ep->bias_row_stride_bytes;
        ep->bias_kind = FTQ_BIAS_NONE;
        ep->bias = ftq_buf_null();
        ep->bias_row_stride_bytes = 0ull;
        ep->bias_token_stride_bytes = 0ull;
    } else {
        ep->bias = detail::wgpu_buf_arg(bias, bias_off);
    }
    ep->gate_bias = detail::wgpu_buf_arg(gate_bias, gate_bias_off);
    if (ep->glu_op == FTQ_GLU_SITU) {
        if (ep->glu_alpha > 0.0f && ep->glu_limit >= 0.0f) {
            ep->flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        }
    } else {
        if (ep->glu_alpha != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_ALPHA;
        if (ep->glu_limit != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_LIMIT;
    }

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = detail::wgpu_buf_arg(x, x_off);
    op.y = detail::wgpu_buf_arg(y, y_off);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    op.epilogue = ep;
    ftq_cmd cmd = ftq_cmd_webgpu(enc, ftq_buf_null());
    return ftq_linear(ctx, &cmd, w, &op);
}

inline ftq_status ftq_webgpu_decode_f32(ftq_ctx *ctx, const ftq_weight *w,
                                        float *dst, ptrdiff_t dst_row_stride_bytes,
                                        uint32_t decode_flags) {
    if (!ctx || !w || !dst || dst_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? wi.padded_rows : wi.fmt.rows;
    const uint32_t out_cols = padded ? wi.padded_cols : wi.fmt.cols;
    const size_t min_rs = size_t(out_cols) * sizeof(float);
    const size_t rs = dst_row_stride_bytes ? size_t(dst_row_stride_bytes) : min_rs;
    if (rs < min_rs) return FTQ_ERROR_INVALID_ARG;
    const uint64_t bytes = (out_rows > 0u) ? uint64_t(out_rows - 1u) * rs + min_rs : 0ull;

    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf dbuf;
    if (!dbuf.alloc(dev, bytes, nullptr)) return FTQ_ERROR_OUT_OF_MEMORY;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F32;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = dbuf.as_buf(bytes);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_decode(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, dbuf.buf, 0u, static_cast<size_t>(bytes), dst) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_decode_f16(ftq_ctx *ctx, const ftq_weight *w,
                                        uint16_t *dst, ptrdiff_t dst_row_stride_bytes,
                                        uint32_t decode_flags) {
    if (!ctx || !w || !dst || dst_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? wi.padded_rows : wi.fmt.rows;
    const uint32_t out_cols = padded ? wi.padded_cols : wi.fmt.cols;
    const size_t min_rs = size_t(out_cols) * sizeof(uint16_t);
    const size_t rs = dst_row_stride_bytes ? size_t(dst_row_stride_bytes) : min_rs;
    if (rs < min_rs) return FTQ_ERROR_INVALID_ARG;
    const uint64_t bytes = (out_rows > 0u) ? uint64_t(out_rows - 1u) * rs + min_rs : 0ull;

    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf dbuf;
    if (!dbuf.alloc(dev, bytes, nullptr)) return FTQ_ERROR_OUT_OF_MEMORY;
    ftq_decode_op op{};
    ftq_decode_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F16;
    op.domain = (decode_flags & FTQ_DECODE_KEEP_ROTATED) ? FTQ_DOMAIN_STORED : FTQ_DOMAIN_LOGICAL;
    op.flags = decode_flags;
    op.dst = dbuf.as_buf(bytes);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_decode(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, dbuf.buf, 0u, static_cast<size_t>(bytes), dst) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_fwht128_batch_f32(ftq_ctx *ctx, float *data,
                                              uint32_t batch, uint32_t padded_width,
                                              const uint8_t *packed_signs, int pre_sign) {
    if (!ctx) return FTQ_ERROR_INVALID_ARG;
    if (padded_width == 0u || (padded_width % 128u) != 0u) return FTQ_ERROR_BAD_SHAPE;
    if (batch > 0u && uint64_t(batch) > UINT64_MAX / padded_width) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t elems = uint64_t(batch) * padded_width;
    if (elems > UINT64_MAX / sizeof(float)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t data_bytes = elems * sizeof(float);
    WGPULimits lim{};
    if (detail::query_device_limits(ctx, &lim)) {
        if (data_bytes > lim.maxBufferSize || data_bytes > lim.maxStorageBufferBindingSize) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
    }
    if (batch == 0u) return FTQ_OK;
    if (!data) return FTQ_ERROR_INVALID_ARG;

    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf dbuf, sbuf;
    if (!dbuf.alloc(dev, data_bytes, data)) return FTQ_ERROR_OUT_OF_MEMORY;
    const uint64_t signs_bytes = (uint64_t(padded_width) / 128u) * 16ull;
    if (packed_signs && !sbuf.alloc(dev, signs_bytes, packed_signs)) return FTQ_ERROR_OUT_OF_MEMORY;

    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F32;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = dbuf.as_buf(data_bytes);
    op.signs = packed_signs ? sbuf.as_buf(signs_bytes) : ftq_buf_null();
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    ftq_status st = ftq_fwht128(ctx, &cmd, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, dbuf.buf, 0u, static_cast<size_t>(data_bytes), data) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_fwht128_batch_f16(ftq_ctx *ctx, uint16_t *data,
                                              uint32_t batch, uint32_t padded_width,
                                              const uint8_t *packed_signs, int pre_sign) {
    if (!ctx) return FTQ_ERROR_INVALID_ARG;
    if (padded_width == 0u || (padded_width % 128u) != 0u) return FTQ_ERROR_BAD_SHAPE;
    if (batch > 0u && uint64_t(batch) > UINT64_MAX / padded_width) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t elems = uint64_t(batch) * padded_width;
    if (elems > UINT64_MAX / sizeof(uint16_t)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t data_bytes = elems * sizeof(uint16_t);
    WGPULimits lim{};
    if (detail::query_device_limits(ctx, &lim)) {
        if (data_bytes > lim.maxBufferSize || data_bytes > lim.maxStorageBufferBindingSize) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
    }
    if (batch == 0u) return FTQ_OK;
    if (!data) return FTQ_ERROR_INVALID_ARG;

    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf dbuf, sbuf;
    if (!dbuf.alloc(dev, data_bytes, data)) return FTQ_ERROR_OUT_OF_MEMORY;
    const uint64_t signs_bytes = (uint64_t(padded_width) / 128u) * 16ull;
    if (packed_signs && !sbuf.alloc(dev, signs_bytes, packed_signs)) return FTQ_ERROR_OUT_OF_MEMORY;

    ftq_fwht128_op op{};
    ftq_fwht128_op_init(&op);
    op.dtype = FTQ_DTYPE_F16;
    op.batch = batch;
    op.padded_width = padded_width;
    op.pre_sign = pre_sign;
    op.data = dbuf.as_buf(data_bytes);
    op.signs = packed_signs ? sbuf.as_buf(signs_bytes) : ftq_buf_null();
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    ftq_status st = ftq_fwht128(ctx, &cmd, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, dbuf.buf, 0u, static_cast<size_t>(data_bytes), data) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_get_rows_f32(ftq_ctx *ctx, const ftq_weight *w,
                                          const int32_t *row_ids, uint32_t n_rows,
                                          float *dst, ptrdiff_t dst_row_stride_bytes) {
    if (!ctx || !w || dst_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if (n_rows == 0u) return FTQ_OK;
    if (!row_ids || !dst) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const size_t min_rs = size_t(wi.fmt.cols) * sizeof(float);
    const size_t rs = dst_row_stride_bytes ? size_t(dst_row_stride_bytes) : min_rs;
    if (rs < min_rs) return FTQ_ERROR_INVALID_ARG;
    const uint64_t ids_bytes = uint64_t(n_rows) * sizeof(int32_t);
    const uint64_t dst_bytes = uint64_t(n_rows - 1u) * rs + min_rs;

    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf ibuf, dbuf;
    if (!ibuf.alloc(dev, ids_bytes, row_ids) || !dbuf.alloc(dev, dst_bytes, nullptr)) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    ftq_get_rows_op op{};
    ftq_get_rows_op_init(&op);
    op.dst_dtype = FTQ_DTYPE_F32;
    op.n_rows = n_rows;
    op.row_ids = ibuf.as_buf(ids_bytes);
    op.dst = dbuf.as_buf(dst_bytes);
    op.dst_row_stride_bytes = static_cast<uint64_t>(dst_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_get_rows(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, dbuf.buf, 0u, static_cast<size_t>(dst_bytes), dst) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_gemv_f32(ftq_ctx *ctx, const ftq_weight *w, const float *x, float *y) {
    if (!ctx || !w || !x || !y) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const uint64_t x_bytes = uint64_t(wi.fmt.cols) * sizeof(float);
    const uint64_t y_bytes = uint64_t(wi.fmt.rows) * sizeof(float);
    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf bx, by;
    if (!bx.alloc(dev, x_bytes, x) || !by.alloc(dev, y_bytes, nullptr)) return FTQ_ERROR_OUT_OF_MEMORY;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x = bx.as_buf(x_bytes);
    op.y = by.as_buf(y_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_linear(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, by.buf, 0u, static_cast<size_t>(y_bytes), y) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_gemv_f16(ftq_ctx *ctx, const ftq_weight *w, const uint16_t *x, uint16_t *y) {
    if (!ctx || !w || !x || !y) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    const uint64_t x_bytes = uint64_t(wi.fmt.cols) * sizeof(uint16_t);
    const uint64_t y_bytes = uint64_t(wi.fmt.rows) * sizeof(uint16_t);
    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf bx, by;
    if (!bx.alloc(dev, x_bytes, x) || !by.alloc(dev, y_bytes, nullptr)) return FTQ_ERROR_OUT_OF_MEMORY;
    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = 1u;
    op.x_dtype = FTQ_DTYPE_F16;
    op.y_dtype = FTQ_DTYPE_F16;
    op.x = bx.as_buf(x_bytes);
    op.y = by.as_buf(y_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_linear(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, by.buf, 0u, static_cast<size_t>(y_bytes), y) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_gemm_f32(ftq_ctx *ctx, const ftq_weight *w, uint32_t batch,
                                      const float *x, ptrdiff_t x_row_stride_bytes,
                                      float *y, ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags) {
    if (!ctx || !w || x_row_stride_bytes < 0 || y_row_stride_bytes < 0) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (batch > 0u && (!x || !y)) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;
    if (batch == 0u) return FTQ_OK;

    const uint64_t x_min = uint64_t(wi.fmt.cols) * sizeof(float);
    const uint64_t y_min = uint64_t(wi.fmt.rows) * sizeof(float);
    const uint64_t x_rs = x_row_stride_bytes ? uint64_t(x_row_stride_bytes) : x_min;
    const uint64_t y_rs = y_row_stride_bytes ? uint64_t(y_row_stride_bytes) : y_min;
    if (x_rs < x_min || y_rs < y_min) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(batch - 1u) > UINT64_MAX / std::max<uint64_t>(x_rs, y_rs)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t x_span = uint64_t(batch - 1u) * x_rs + x_min;
    const uint64_t y_span = uint64_t(batch - 1u) * y_rs + y_min;

    WGPULimits lim{};
    if (detail::query_device_limits(ctx, &lim)) {
        if (x_span > lim.maxBufferSize || x_span > lim.maxStorageBufferBindingSize ||
            y_span > lim.maxBufferSize || y_span > lim.maxStorageBufferBindingSize) {
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
    }

    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf bx, by;
    if (!bx.alloc(dev, x_span, x) || !by.alloc(dev, y_span, nullptr)) return FTQ_ERROR_OUT_OF_MEMORY;

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = bx.as_buf(x_span);
    op.y = by.as_buf(y_span);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_linear(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, by.buf, 0u, static_cast<size_t>(y_span), y) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline ftq_status ftq_webgpu_gemm_f32_with_epilogue(
    ftq_ctx *ctx, const ftq_weight *w, const ftq_weight *w_gate, uint32_t batch,
    const float *x, ptrdiff_t x_row_stride_bytes,
    const void *bias, const void *gate_bias,
    const ftq_epilogue *epilogue,
    float *y, ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags) {
    if (!ctx || !w || !epilogue || x_row_stride_bytes < 0 || y_row_stride_bytes < 0) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (epilogue->struct_size < sizeof(ftq_epilogue) || epilogue->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (batch > 0u && (!x || !y)) return FTQ_ERROR_INVALID_ARG;
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    ftq_status st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) return st;

    const bool packed_glu = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const uint32_t out_rows = (packed_glu && (wi.fmt.rows % 2u == 0u)) ? (wi.fmt.rows / 2u) : wi.fmt.rows;

    std::vector<uint8_t> ep_storage(epilogue->struct_size);
    std::memcpy(ep_storage.data(), epilogue, epilogue->struct_size);
    auto *ep = reinterpret_cast<ftq_epilogue *>(ep_storage.data());
    ep->w_gate = w_gate;
    if (ep->glu_op == FTQ_GLU_SITU) {
        if (ep->glu_alpha > 0.0f && ep->glu_limit >= 0.0f) {
            ep->flags |= FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        }
    } else {
        if (ep->glu_alpha != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_ALPHA;
        if (ep->glu_limit != 0.0f) ep->flags |= FTQ_EPI_CUSTOM_LIMIT;
    }

    if (batch == 0u) {
        ftq_linear_op op{};
        ftq_linear_op_init(&op);
        op.batch = 0u;
        op.prec_flags = gemm_flags;
        op.epilogue = ep;
        ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
        return ftq_linear(ctx, &cmd, w, &op);
    }

    const uint64_t x_min = uint64_t(wi.fmt.cols) * sizeof(float);
    const uint64_t y_min = uint64_t(out_rows) * sizeof(float);
    const uint64_t x_rs = x_row_stride_bytes ? uint64_t(x_row_stride_bytes) : x_min;
    const uint64_t y_rs = y_row_stride_bytes ? uint64_t(y_row_stride_bytes) : y_min;
    const uint64_t x_span = uint64_t(batch - 1u) * x_rs + x_min;
    const uint64_t y_span = uint64_t(batch - 1u) * y_rs + y_min;

    const bool inplace_bias = (bias != nullptr && bias == static_cast<const void *>(y));
    WGPUDevice dev = ftq_webgpu_device(ctx);
    detail::ScopedWgpuBuf bx, by, bb, bgb;
    if (!bx.alloc(dev, x_span, x) || !by.alloc(dev, y_span, inplace_bias ? y : nullptr)) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    auto alloc_bias_buf = [&](uint32_t kind, uint64_t rs_b, const void *ptr, detail::ScopedWgpuBuf &out, ftq_buf &out_buf) -> ftq_status {
        if (kind == FTQ_BIAS_NONE || !ptr) {
            out_buf = ftq_buf_null();
            return FTQ_OK;
        }
        if (ptr == static_cast<const void *>(y)) {
            out_buf = by.as_buf(y_span);
            return FTQ_OK;
        }
        uint64_t bytes = 0ull;
        if (kind == FTQ_BIAS_BCAST) {
            bytes = uint64_t(out_rows) * sizeof(float);
        } else {
            const uint64_t min_b = uint64_t(out_rows) * sizeof(float);
            const uint64_t eff_rs = rs_b ? rs_b : min_b;
            bytes = uint64_t(batch - 1u) * eff_rs + min_b;
        }
        if (!out.alloc(dev, bytes, ptr)) return FTQ_ERROR_OUT_OF_MEMORY;
        out_buf = out.as_buf(bytes);
        return FTQ_OK;
    };

    if ((ep->flags & FTQ_EPI_EXT_UP) != 0u) {
        const uint32_t ext_kind = ep->bias_kind ? ep->bias_kind : FTQ_BIAS_FULL;
        st = alloc_bias_buf(ext_kind, ep->bias_row_stride_bytes, bias, bb, ep->external_up);
        if (st != FTQ_OK) return st;
        ep->external_up_row_stride_bytes = ep->bias_row_stride_bytes;
        ep->bias_kind = FTQ_BIAS_NONE;
        ep->bias = ftq_buf_null();
        ep->bias_row_stride_bytes = 0ull;
        ep->bias_token_stride_bytes = 0ull;
    } else {
        st = alloc_bias_buf(ep->bias_kind, ep->bias_row_stride_bytes, bias, bb, ep->bias);
        if (st != FTQ_OK) return st;
    }
    st = alloc_bias_buf(ep->gate_bias_kind, ep->gate_bias_row_stride_bytes, gate_bias, bgb, ep->gate_bias);
    if (st != FTQ_OK) return st;

    ftq_linear_op op{};
    ftq_linear_op_init(&op);
    op.batch = batch;
    op.prec_flags = gemm_flags;
    op.x = bx.as_buf(x_span);
    op.y = by.as_buf(y_span);
    op.x_row_stride_bytes = static_cast<uint64_t>(x_row_stride_bytes);
    op.y_row_stride_bytes = static_cast<uint64_t>(y_row_stride_bytes);
    op.epilogue = ep;
    ftq_cmd cmd = ftq_cmd_webgpu(nullptr, ftq_buf_null());
    st = ftq_linear(ctx, &cmd, w, &op);
    if (st != FTQ_OK) return st;
    return detail::read_back_buf(ctx, by.buf, 0u, static_cast<size_t>(y_span), y) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

} // namespace ftq_webgpu_test

#endif /* FTQ_TEST_WEBGPU_V2_HELPERS_HPP */
