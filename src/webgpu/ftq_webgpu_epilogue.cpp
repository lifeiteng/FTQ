// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"

#include <cmath>
#include <cstring>
#include <vector>

using namespace ftq_webgpu_internal;

namespace {

struct ResolvedBias {
    uint32_t kind = FTQ_BIAS_NONE;
    uint64_t row_b = 0ull;
    uint64_t span_b = 0ull;
};

ftq_status validate_epilogue_header(const ftq_epilogue *ep, bool allow_null_buf) {
    if (!ep) return FTQ_ERROR_INVALID_ARG;
    FTQ_WEBGPU_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        ep, ep->struct_size, static_cast<uint32_t>(sizeof(ftq_epilogue)), 4096u));
    const uint32_t known_flags =
        FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED | FTQ_EPI_EXT_UP |
        FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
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
    if (ep->bias_kind > FTQ_BIAS_FULL || ep->gate_bias_kind > FTQ_BIAS_FULL) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

ftq_status validate_bias_spec(uint32_t kind, bool has_ptr, bool allow_null_ptr,
                              uint64_t row_stride, uint64_t tok_stride,
                              uint32_t out_rows, uint32_t batch, ResolvedBias *out) {
    *out = ResolvedBias{};
    out->kind = kind;
    if (kind == FTQ_BIAS_NONE) {
        if (has_ptr || row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (!has_ptr && !allow_null_ptr) return FTQ_ERROR_INVALID_ARG;
    const uint64_t min_row_b = uint64_t(out_rows) * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->span_b = min_row_b;
        return FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull || (tok_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t eff_row_b = (row_stride == 0ull) ? min_row_b : row_stride;
    if (eff_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;
    if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
    if (batch > 1u && uint64_t(batch - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->row_b = eff_row_b;
    out->span_b = (batch > 1u ? uint64_t(batch - 1u) * eff_row_b : 0ull) + min_row_b;
    return ((out->span_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
}

float resolved_alpha(const ftq_epilogue *ep) {
    if ((ep->flags & FTQ_EPI_CUSTOM_ALPHA) != 0u) return ep->glu_alpha;
    return 1.702f;
}

float resolved_limit(const ftq_epilogue *ep) {
    if ((ep->flags & FTQ_EPI_CUSTOM_LIMIT) != 0u) return ep->glu_limit;
    return 7.0f;
}

bool check_tensor_overlap(const ftq_webgpu_tensor *w, WGPUBuffer buf) {
    return buf == w->payload || buf == w->scales || buf == w->lut_h2 ||
           (w->signs_in && buf == w->signs_in) || (w->signs_out && buf == w->signs_out) ||
           (w->row_rates && buf == w->row_rates);
}

} // namespace

namespace ftq_webgpu_internal {

ftq_status webgpu_epilogue_linear_check_and_run(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc, const ftq_webgpu_tensor *w,
    const ftq_linear_op *op, ftq_op_requirements *out_req, bool execute) {
    if (!ctx || !w || w->owner != ctx || !op || !op->epilogue) return FTQ_ERROR_INVALID_ARG;
    FTQ_WEBGPU_RETURN_IF_ERR(ftq_internal::validate_ext_struct(
        op, op->struct_size, static_cast<uint32_t>(sizeof(ftq_linear_op)), 4096u));
    const ftq_epilogue *epilogue = op->epilogue;

    auto reject = [&](ftq_status err) -> ftq_status {
        if (out_req) {
            ftq_op_requirements_init(out_req);
            out_req->supported = 0u;
            out_req->reject_reason = err;
        }
        return execute ? err : FTQ_OK;
    };

    if (w->is_row_tile) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->x_dtype != FTQ_DTYPE_F32 || op->y_dtype != FTQ_DTYPE_F32) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->is_scattered != 0u || op->beta != 0.0f) return reject(FTQ_ERROR_UNSUPPORTED);
    if (op->x_ptrs != nullptr || op->y_ptrs != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->act_i8 != nullptr || op->act_block_i8 != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->x_scales.handle != 0u || op->x_scales.offset != 0u || op->x_scales.size != 0u) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (op->x_domain != 0u && op->x_domain != FTQ_DOMAIN_LOGICAL) return reject(FTQ_ERROR_UNSUPPORTED);
    if ((op->prec_flags & ~(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8)) != 0u) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return reject(((op->prec_flags & FTQ_PREC_ALLOW_W8A8) == 0u)
                          ? FTQ_ERROR_INVALID_ARG
                          : FTQ_ERROR_UNSUPPORTED);
    }

    ftq_status vs = validate_epilogue_header(epilogue, !execute);
    if (vs != FTQ_OK) return reject(vs);
    if (epilogue->gate_proj.table != nullptr || epilogue->gate_proj.part != 0u) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    const uint32_t glu_op = epilogue->glu_op;
    const bool is_packed = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
    const bool is_ext_up = (epilogue->flags & FTQ_EPI_EXT_UP) != 0u;
    const bool glu = (glu_op != FTQ_GLU_NONE) && !is_ext_up;
    const bool dual = glu && !is_packed;

    const ftq_webgpu_tensor *w_gate = nullptr;
    uint32_t out_rows = w->fmt.rows;
    if (!glu) {
        if (is_packed) return reject(FTQ_ERROR_UNSUPPORTED);
        if (epilogue->w_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE ||
            epilogue->gate_bias.handle != 0u || epilogue->gate_bias.offset != 0u ||
            epilogue->gate_bias.size != 0u) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
    } else if (is_packed) {
        if (epilogue->w_gate != nullptr) return reject(FTQ_ERROR_INVALID_ARG);
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return reject(FTQ_ERROR_BAD_SHAPE);
        out_rows = w->fmt.rows / 2u;
    } else {
        if (!epilogue->w_gate || !epilogue->w_gate->impl || epilogue->w_gate->backend != FTQ_BACKEND_WEBGPU) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
        w_gate = static_cast<const ftq_webgpu_tensor *>(epilogue->w_gate->impl);
        if (w_gate->owner != ctx) return reject(FTQ_ERROR_INVALID_ARG);
        if (w_gate->is_row_tile) return reject(FTQ_ERROR_UNSUPPORTED);
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return reject(FTQ_ERROR_BAD_SHAPE);
    }

    if (op->row_begin != 0u || (op->row_end != 0u && op->row_end != out_rows)) {
        return reject(FTQ_ERROR_UNSUPPORTED);
    }
    if (op->x_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX) ||
        op->y_row_stride_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }
    if (op->x.handle == 0u && (op->x.offset != 0u || op->x.size != 0u)) return reject(FTQ_ERROR_INVALID_ARG);
    if (op->y.handle == 0u && (op->y.offset != 0u || op->y.size != 0u)) return reject(FTQ_ERROR_INVALID_ARG);

    const uint32_t batch = op->batch;
    const uint32_t cols = w->fmt.cols;
    const ptrdiff_t eff_xs = (op->x_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(cols) * sizeof(float))
        : ptrdiff_t(op->x_row_stride_bytes);
    const ptrdiff_t eff_ys = (op->y_row_stride_bytes == 0u)
        ? ptrdiff_t(size_t(out_rows) * sizeof(float))
        : ptrdiff_t(op->y_row_stride_bytes);
    if ((eff_xs & 3) != 0 || (eff_ys & 3) != 0) return reject(FTQ_ERROR_BAD_ALIGNMENT);
    vs = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), cols, batch);
    if (vs != FTQ_OK) return reject(vs);
    vs = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), out_rows, batch);
    if (vs != FTQ_OK) return reject(vs);
    if (uint64_t(eff_xs / ptrdiff_t(sizeof(float))) > uint64_t(UINT32_MAX) ||
        uint64_t(eff_ys / ptrdiff_t(sizeof(float))) > uint64_t(UINT32_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }

    const ftq_buf eff_bias_buf = is_ext_up ? epilogue->external_up : epilogue->bias;
    const uint32_t eff_bias_kind = is_ext_up ? FTQ_BIAS_FULL : epilogue->bias_kind;
    const uint64_t eff_bias_row_s = is_ext_up ? epilogue->external_up_row_stride_bytes : epilogue->bias_row_stride_bytes;
    const uint64_t eff_bias_tok_s = is_ext_up ? 0ull : epilogue->bias_token_stride_bytes;
    if (eff_bias_buf.handle == 0u && (eff_bias_buf.offset != 0u || eff_bias_buf.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }
    if (epilogue->gate_bias.handle == 0u && (epilogue->gate_bias.offset != 0u || epilogue->gate_bias.size != 0u)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    ResolvedBias rb{}, rgb{};
    vs = validate_bias_spec(eff_bias_kind, eff_bias_buf.handle != 0u, !execute,
                            eff_bias_row_s, eff_bias_tok_s, out_rows, batch, &rb);
    if (vs != FTQ_OK) return reject(vs);
    vs = validate_bias_spec(epilogue->gate_bias_kind, epilogue->gate_bias.handle != 0u, !execute,
                            epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
                            out_rows, batch, &rgb);
    if (vs != FTQ_OK) return reject(vs);
    if ((rb.row_b / sizeof(float)) > uint64_t(UINT32_MAX) ||
        (rgb.row_b / sizeof(float)) > uint64_t(UINT32_MAX)) {
        return reject(FTQ_ERROR_BAD_SHAPE);
    }

    WGPUBuffer buf_x = op->x.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->x.handle)) : nullptr;
    WGPUBuffer buf_y = op->y.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(op->y.handle)) : nullptr;
    WGPUBuffer buf_bias = eff_bias_buf.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(eff_bias_buf.handle)) : nullptr;
    WGPUBuffer buf_gate_bias = epilogue->gate_bias.handle ? reinterpret_cast<WGPUBuffer>(static_cast<uintptr_t>(epilogue->gate_bias.handle)) : nullptr;
    const size_t off_x = static_cast<size_t>(op->x.offset);
    const size_t off_y = static_cast<size_t>(op->y.offset);
    const size_t off_bias = static_cast<size_t>(eff_bias_buf.offset);
    const size_t off_gate_bias = static_cast<size_t>(epilogue->gate_bias.offset);

    size_t span_x = 0u, span_y = 0u;
    if (batch > 0u) {
        if (!compute_2d_span(batch, cols, sizeof(float), eff_xs, &span_x) ||
            !compute_2d_span(batch, out_rows, sizeof(float), eff_ys, &span_y)) {
            return reject(FTQ_ERROR_BAD_SHAPE);
        }
        if (buf_x) {
            if (!has_storage_usage(buf_x)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((off_x & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            const uint64_t x_sz = wgpuBufferGetSize(buf_x);
            if (off_x > x_sz || span_x > x_sz - off_x || op->x.size < span_x) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
        if (buf_y) {
            if (!has_storage_usage(buf_y)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((off_y & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            if (check_tensor_overlap(w, buf_y) || (dual && check_tensor_overlap(w_gate, buf_y))) {
                return reject(FTQ_ERROR_INVALID_ARG);
            }
            const uint64_t y_sz = wgpuBufferGetSize(buf_y);
            if (off_y > y_sz || span_y > y_sz - off_y || op->y.size < span_y) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
        if (buf_bias) {
            if (!has_storage_usage(buf_bias)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((off_bias & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            const uint64_t b_sz = wgpuBufferGetSize(buf_bias);
            if (off_bias > b_sz || rb.span_b > b_sz - off_bias || eff_bias_buf.size < rb.span_b) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
        if (buf_gate_bias) {
            if (!has_storage_usage(buf_gate_bias)) return reject(FTQ_ERROR_INVALID_ARG);
            if ((off_gate_bias & 3u) != 0u) return reject(FTQ_ERROR_BAD_ALIGNMENT);
            const uint64_t gb_sz = wgpuBufferGetSize(buf_gate_bias);
            if (off_gate_bias > gb_sz || rgb.span_b > gb_sz - off_gate_bias || epilogue->gate_bias.size < rgb.span_b) {
                return reject(FTQ_ERROR_BUFFER_TOO_SMALL);
            }
        }
    }

    const bool bias_is_y_overlap =
        (batch > 0u) && buf_bias && buf_y && (buf_bias == buf_y) &&
        ftq_internal::byte_ranges_overlap(off_bias, rb.span_b, off_y, span_y);
    if (bias_is_y_overlap) {
        if (!(off_bias == off_y && rb.kind == FTQ_BIAS_FULL && (is_ext_up ? FTQ_GLU_NONE : glu_op) == FTQ_GLU_NONE &&
              rb.row_b == uint64_t(eff_ys))) {
            return reject(FTQ_ERROR_INVALID_ARG);
        }
    }
    if (batch > 0u && buf_gate_bias && buf_y && (buf_gate_bias == buf_y) &&
        ftq_internal::byte_ranges_overlap(off_gate_bias, rgb.span_b, off_y, span_y)) {
        return reject(FTQ_ERROR_INVALID_ARG);
    }

    if (out_req) {
        ftq_op_requirements_init(out_req);
        out_req->supported = 1u;
        out_req->reject_reason = FTQ_OK;
        out_req->selected_path = FTQ_PATH_F32;
        out_req->scratch_bytes = 0u;
        out_req->scratch_align = ctx->limits.minStorageBufferOffsetAlignment;
    }

    if (!execute) return FTQ_OK;
    if (batch == 0u) return FTQ_OK;
    if (!buf_x || !buf_y) return FTQ_ERROR_INVALID_ARG;

    if (!glu && !is_ext_up && rb.kind == FTQ_BIAS_NONE) {
        return encode_webgpu_gemm_f32(
            ctx, w, enc, batch,
            buf_x, off_x, static_cast<ptrdiff_t>(op->x_row_stride_bytes),
            buf_y, off_y, static_cast<ptrdiff_t>(op->y_row_stride_bytes),
            op->prec_flags);
    }

    const uint64_t y_sz = wgpuBufferGetSize(buf_y);
    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    const uint64_t branch_bytes = uint64_t(batch) * uint64_t(out_rows) * sizeof(float);
    if (branch_bytes > max_lim) return FTQ_ERROR_BUFFER_TOO_SMALL;

    WGPUBuffer u_tmp = nullptr;
    WGPUBuffer g_tmp = nullptr;
    WGPUBuffer bias_scratch = nullptr;
    WGPUBuffer gbias_scratch = nullptr;
    size_t u_off = 0u, g_off = 0u;
    uint32_t ld_u_elems = out_rows, ld_g_elems = out_rows;

    ftq_status st = FTQ_OK;
    if (is_packed) {
        const bool fast_slice = !w->signs_out && ((out_rows % 16u) == 0u);
        if (fast_slice) {
            u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
            g_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
            if (!u_tmp || !g_tmp) {
                if (u_tmp) wgpuBufferRelease(u_tmp);
                if (g_tmp) wgpuBufferRelease(g_tmp);
                return FTQ_ERROR_OUT_OF_MEMORY;
            }
            const uint32_t half_tiles = out_rows / 16u;
            const uint32_t u_tr_off = is_swapped ? 0u : half_tiles;
            const uint32_t g_tr_off = is_swapped ? half_tiles : 0u;
            st = encode_gemm_f32_slice(ctx, w, enc, batch, u_tr_off, out_rows,
                                       buf_x, off_x, eff_xs, u_tmp, 0u, 0, op->prec_flags, false);
            if (st == FTQ_OK) {
                st = encode_gemm_f32_slice(ctx, w, enc, batch, g_tr_off, out_rows,
                                           buf_x, off_x, eff_xs, g_tmp, 0u, 0, op->prec_flags, false);
            }
        } else {
            const uint64_t full_bytes = uint64_t(batch) * uint64_t(w->fmt.rows) * sizeof(float);
            if (full_bytes > max_lim) return FTQ_ERROR_BUFFER_TOO_SMALL;
            u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, full_bytes, nullptr);
            if (!u_tmp) return FTQ_ERROR_OUT_OF_MEMORY;
            st = encode_gemm_f32_slice(ctx, w, enc, batch, 0u, w->fmt.rows,
                                       buf_x, off_x, eff_xs, u_tmp, 0u, 0, op->prec_flags, false);
            g_tmp = u_tmp;
            wgpuBufferAddRef(g_tmp);
            ld_u_elems = w->fmt.rows;
            ld_g_elems = w->fmt.rows;
            const size_t half_b = size_t(out_rows) * sizeof(float);
            u_off = is_swapped ? 0u : half_b;
            g_off = is_swapped ? half_b : 0u;
        }
    } else if (dual) {
        u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
        g_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
        if (!u_tmp || !g_tmp) {
            if (u_tmp) wgpuBufferRelease(u_tmp);
            if (g_tmp) wgpuBufferRelease(g_tmp);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        st = encode_gemm_f32_slice(ctx, w, enc, batch, 0u, out_rows,
                                   buf_x, off_x, eff_xs, u_tmp, 0u, 0, op->prec_flags, false);
        if (st == FTQ_OK) {
            st = encode_gemm_f32_slice(ctx, w_gate, enc, batch, 0u, out_rows,
                                       buf_x, off_x, eff_xs, g_tmp, 0u, 0, op->prec_flags, false);
        }
    } else {
        u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
        if (!u_tmp) return FTQ_ERROR_OUT_OF_MEMORY;
        st = encode_gemm_f32_slice(ctx, w, enc, batch, 0u, out_rows,
                                   buf_x, off_x, eff_xs, u_tmp, 0u, 0, op->prec_flags, false);
    }

    WGPUBuffer bias_bind = (buf_bias && !bias_is_y_overlap) ? buf_bias : ctx->dummy_u32;
    WGPUBuffer gbias_bind = buf_gate_bias ? buf_gate_bias : ctx->dummy_u32;
    uint32_t bias_row_elems = uint32_t(rb.row_b / sizeof(float));
    uint32_t gbias_row_elems = uint32_t(rgb.row_b / sizeof(float));

    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    AlignedBinding ab_u{}, ab_g{0ull, 16ull, 0u}, ab_b{0ull, 16ull, 0u}, ab_gb{0ull, 16ull, 0u}, ab_y{};

    // Stage non-overlapping same-WGPUBuffer bias/gate_bias into scratch to avoid RO+RW conflict on buf_y.
    if (st == FTQ_OK && buf_bias && !bias_is_y_overlap && buf_bias == buf_y) {
        const uint32_t b_rows = (rb.kind == FTQ_BIAS_BCAST) ? 1u : batch;
        const uint64_t b_tight = uint64_t(b_rows) * uint64_t(out_rows) * sizeof(float);
        if (b_tight > max_lim) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        } else {
            bias_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, b_tight, nullptr);
            if (!bias_scratch) {
                st = FTQ_ERROR_OUT_OF_MEMORY;
            } else {
                const uint32_t src_ld = (rb.kind == FTQ_BIAS_BCAST) ? out_rows : bias_row_elems;
                st = encode_f32_strided_pad(ctx, enc, buf_bias, off_bias, src_ld,
                                            bias_scratch, 0u, out_rows, b_rows, out_rows, out_rows);
                bias_bind = bias_scratch;
                bias_row_elems = out_rows;
                ab_b = AlignedBinding{0ull, b_tight, 0u};
            }
        }
    }
    if (st == FTQ_OK && buf_gate_bias && buf_gate_bias == buf_y) {
        const uint32_t gb_rows = (rgb.kind == FTQ_BIAS_BCAST) ? 1u : batch;
        const uint64_t gb_tight = uint64_t(gb_rows) * uint64_t(out_rows) * sizeof(float);
        if (gb_tight > max_lim) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        } else {
            gbias_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, gb_tight, nullptr);
            if (!gbias_scratch) {
                st = FTQ_ERROR_OUT_OF_MEMORY;
            } else {
                const uint32_t src_ld = (rgb.kind == FTQ_BIAS_BCAST) ? out_rows : gbias_row_elems;
                st = encode_f32_strided_pad(ctx, enc, buf_gate_bias, off_gate_bias, src_ld,
                                            gbias_scratch, 0u, out_rows, gb_rows, out_rows, out_rows);
                gbias_bind = gbias_scratch;
                gbias_row_elems = out_rows;
                ab_gb = AlignedBinding{0ull, gb_tight, 0u};
            }
        }
    }

    if (st == FTQ_OK) {
        const uint64_t u_span = uint64_t(batch - 1u) * uint64_t(ld_u_elems) * 4ull + uint64_t(out_rows) * 4ull;
        if (!make_aligned_binding(u_off, u_span, wgpuBufferGetSize(u_tmp), align, 4u, max_bind, &ab_u) ||
            !make_aligned_binding(off_y, span_y, y_sz, align, 4u, max_bind, &ab_y)) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (st == FTQ_OK && g_tmp) {
            const uint64_t g_span = uint64_t(batch - 1u) * uint64_t(ld_g_elems) * 4ull + uint64_t(out_rows) * 4ull;
            if (!make_aligned_binding(g_off, g_span, wgpuBufferGetSize(g_tmp), align, 4u, max_bind, &ab_g)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }
        if (st == FTQ_OK && buf_bias && !bias_is_y_overlap && !bias_scratch) {
            if (!make_aligned_binding(off_bias, rb.span_b, wgpuBufferGetSize(buf_bias), align, 4u, max_bind, &ab_b)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }
        if (st == FTQ_OK && buf_gate_bias && !gbias_scratch) {
            if (!make_aligned_binding(off_gate_bias, rgb.span_b, wgpuBufferGetSize(buf_gate_bias), align, 4u, max_bind, &ab_gb)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }

        if (st == FTQ_OK) {
            UniformEpilogueCfg ecfg{};
            ecfg.glu_op = glu_op;
            ecfg.glu_alpha = resolved_alpha(epilogue);
            ecfg.glu_limit = resolved_limit(epilogue);
            ecfg.bias_kind = rb.kind;
            ecfg.gbias_kind = rgb.kind;
            ecfg.out_rows = out_rows;
            ecfg.batch = batch;
            ecfg.has_gate = glu ? 1u : 0u;
            ecfg.ld_u_elems = ld_u_elems;
            ecfg.ld_g_elems = ld_g_elems;
            ecfg.ld_y_elems = uint32_t(eff_ys / ptrdiff_t(sizeof(float)));
            ecfg.bias_row_elems = bias_row_elems;
            ecfg.gbias_row_elems = gbias_row_elems;
            ecfg.u_word_shift = ab_u.elem_shift;
            ecfg.g_word_shift = ab_g.elem_shift;
            ecfg.bias_word_shift = ab_b.elem_shift;
            ecfg.gbias_word_shift = ab_gb.elem_shift;
            ecfg.y_word_shift = ab_y.elem_shift;
            ecfg.u_from_y = 0u;
            ecfg.ext_up = is_ext_up ? 1u : 0u;

            const uint32_t kind = bias_is_y_overlap ? kPipeEpilogueInplace : kPipeEpilogueApply;
            CachedPipeline cp{};
            st = get_pipeline(ctx, PipelineKey{kind, 0, 0, 0, 0, 0, 0}, &cp);
            if (st == FTQ_OK) {
                WGPUBuffer ubuf = create_uniform_buffer(ctx, ecfg);
                if (!ubuf) {
                    st = FTQ_ERROR_OUT_OF_MEMORY;
                } else {
                    uint32_t gy = 1u, gz = 1u;
                    if (!plan_grid_1d((uint64_t(batch) + 3ull) / 4ull,
                                      ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
                        st = FTQ_ERROR_BAD_SHAPE;
                    } else {
                        WGPUBuffer bufs[6] = {
                            u_tmp,
                            g_tmp ? g_tmp : ctx->dummy_u32,
                            bias_bind,
                            gbias_bind,
                            buf_y,
                            ubuf,
                        };
                        uint64_t offs[6] = {ab_u.offset, ab_g.offset, ab_b.offset, ab_gb.offset, ab_y.offset, 0ull};
                        uint64_t szs[6] = {ab_u.size, ab_g.size, ab_b.size, ab_gb.size, ab_y.size, sizeof(ecfg)};
                        st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 6u,
                                              (out_rows + 63u) / 64u, gy, gz);
                    }
                    wgpuBufferRelease(ubuf);
                }
            }
        }
    }

    if (bias_scratch) wgpuBufferRelease(bias_scratch);
    if (gbias_scratch) wgpuBufferRelease(gbias_scratch);
    if (u_tmp) wgpuBufferRelease(u_tmp);
    if (g_tmp) wgpuBufferRelease(g_tmp);
    return st;
}

} // namespace ftq_webgpu_internal
