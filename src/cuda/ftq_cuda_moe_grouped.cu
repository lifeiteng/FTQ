// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace ftq_cuda_internal;

namespace {

constexpr unsigned kGroupedWarps = 4u;
constexpr unsigned kGroupedThreads = kGroupedWarps * 32u;
constexpr unsigned kEntryTile = 8u;

__device__ __forceinline__ uint16_t ld_le16_u8(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

__device__ __forceinline__ uint32_t ld_le32_u8(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ uint64_t ld_le64_u8(const uint8_t *p) {
    return uint64_t(ld_le32_u8(p)) | (uint64_t(ld_le32_u8(p + 4)) << 32);
}

__device__ __forceinline__ float apply_grouped_glu_f32(
    uint32_t glu_op, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g *
                   (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f)) * u;
        case FTQ_GLU_SWIGLU_OAI: {
            g = fminf(g, limit);
            u = fmaxf(fminf(u, limit), -limit);
            return (g / (1.0f + expf(-g * alpha))) * (1.0f + u);
        }
        case FTQ_GLU_SWIGLU_CLAMP: {
            g = fminf(g, limit);
            u = fmaxf(fminf(u, limit), -limit);
            return (g / (1.0f + expf(-g))) * u;
        }
        case FTQ_GLU_SITU: {
            float act = (alpha * tanhf(g * (1.0f / alpha))) * (1.0f / (1.0f + expf(-g)));
            float lin = (limit > 0.0f) ? (limit * tanhf(u * (1.0f / limit))) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

__device__ __forceinline__ uint32_t parse_and_check_ftq1_header(
    const uint8_t *base,
    uint32_t cls_rows, uint32_t cls_cols, uint32_t cls_flags,
    uint16_t cls_rate_q3, uint8_t cls_lut_kind, uint8_t cls_scale_kind,
    uint16_t cls_lut_id, uint16_t cls_lut_version,
    uint64_t need_payload_bytes, uint64_t need_scales_bytes, float default_delta,
    const uint8_t **out_payload, const uint8_t **out_scales, float *out_fine_delta) {
    if ((reinterpret_cast<uintptr_t>(base) & 3u) != 0u) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 0u) != FTQ_MAGIC_U32) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 4u) != FTQ_FORMAT_VERSION) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 8u) != FTQ1_WIRE_FORMAT_SIZE) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 12u) != FTQ1_WIRE_FORMAT_ABI_VERSION) return FTQ_MOE_STATUS_BAD_HEADER;

    uint32_t rows = ld_le32_u8(base + 16u);
    uint32_t cols = ld_le32_u8(base + 20u);
    uint32_t flags = ld_le32_u8(base + 24u);
    uint16_t rate_q3 = ld_le16_u8(base + 28u);
    uint8_t lut_kind = base[30u];
    uint8_t scale_kind = base[31u];
    uint32_t fd_bits = ld_le32_u8(base + 32u);
    uint16_t lut_id = ld_le16_u8(base + 36u);
    uint16_t lut_ver = ld_le16_u8(base + 38u);
    uint64_t payload_bytes = ld_le64_u8(base + 40u);
    uint64_t scales_bytes = ld_le64_u8(base + 48u);
    uint32_t flags_ext = ld_le32_u8(base + 60u);

    if (rows != cls_rows || cols != cls_cols || flags != cls_flags ||
        rate_q3 != cls_rate_q3 || lut_kind != cls_lut_kind || scale_kind != cls_scale_kind ||
        lut_id != cls_lut_id || lut_ver != cls_lut_version || flags_ext != 0u) {
        return FTQ_MOE_STATUS_CLASS_MISMATCH;
    }
    if (payload_bytes != need_payload_bytes || scales_bytes != need_scales_bytes) {
        return FTQ_MOE_STATUS_BAD_HEADER;
    }
    const bool fd_bad = ((fd_bits & 0x7f800000u) == 0x7f800000u) ||
                        ((fd_bits & 0x80000000u) != 0u && (fd_bits & 0x7fffffffu) != 0u);
    if (fd_bad) return FTQ_MOE_STATUS_BAD_HEADER;

    *out_payload = base + FTQ1_WIRE_HEADER_SIZE;
    *out_scales = base + FTQ1_WIRE_HEADER_SIZE + ((need_payload_bytes + 15ull) & ~15ull);
    *out_fine_delta = ((fd_bits & 0x7fffffffu) != 0u) ? __uint_as_float(fd_bits) : default_delta;
    return 0u;
}

template<int NC_STATIC, int FB_STATIC>
__device__ __forceinline__ void accumulate_tile_warp(
    const uint8_t *payload_base, size_t tr_byte_offset, unsigned tc, unsigned tile_bytes,
    unsigned nc, unsigned n_coarse, unsigned fb, float fine_delta, float half_range,
    const uint32_t *lut_sm, unsigned lut_shift, unsigned lut_mask,
    unsigned lane, unsigned r0, unsigned i,
    const float (&x_sm)[kEntryTile][64], unsigned tc_rel, unsigned cnt,
    float (&acc)[4][kEntryTile]) {
    const uint32_t *words = reinterpret_cast<const uint32_t *>(
        payload_base + tr_byte_offset + size_t(tc) * size_t(tile_bytes));
    uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
    FineWarpWords fw = fb ? load_fine_warp_t<FB_STATIC>(words + n_coarse, fb, lane) : FineWarpWords{};
    const unsigned x_off = tc_rel * 16u + 2u * i;
    #pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
        unsigned r = r0 + 4u * k;
        unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc, n_coarse, 8u * r + i);
        unsigned ca = 0u, cb = 0u;
        if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
        float2 w2 = emit_smem_f32(lut_sm, s, lut_shift, lut_mask);
        if (fb) {
            w2.x = fmaf(fine_delta, float(ca) - half_range, w2.x);
            w2.y = fmaf(fine_delta, float(cb) - half_range, w2.y);
        }
        #pragma unroll
        for (unsigned m = 0u; m < kEntryTile; ++m) {
            if (m < cnt) {
                acc[k][m] = fmaf(w2.x, x_sm[m][x_off], fmaf(w2.y, x_sm[m][x_off + 1u], acc[k][m]));
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC, bool SCALE_FP16, int GLU_OP>
__global__ void __launch_bounds__(128) moe_grouped_blobs_f32_kernel(
    const void *const *d_group_ptrs,
    const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts,
    const int32_t *d_n_groups,
    const int32_t *d_entry_tok,
    const int32_t *d_entry_dst,
    const float *d_x,
    void *d_y_raw,
    uint32_t *d_status,
    const uint32_t *d_lut_h2,
    unsigned lut_shift,
    unsigned lut_mask,
    uint32_t max_groups,
    uint32_t max_entries,
    uint32_t x_rows,
    uint32_t y_rows,
    uint32_t skip_missing,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_begin,
    uint32_t row_end,
    float beta,
    bool y_is_f16,
    float glu_alpha,
    float glu_limit,
    uint32_t pr,
    uint32_t pc,
    uint32_t nc_dyn,
    uint32_t fb_dyn,
    uint32_t tile_bytes,
    float default_delta,
    uint16_t rate_q3,
    uint8_t lut_kind,
    uint8_t scale_kind,
    uint16_t lut_id,
    uint16_t lut_version,
    uint64_t blob_offset_bytes,
    uint64_t gate_blob_offset_bytes,
    uint64_t need_payload_bytes,
    uint64_t need_scales_bytes,
    size_t x_stride_floats,
    size_t y_stride_elems) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float x_sm[kEntryTile][64];
    __shared__ int32_t sm_tok[kEntryTile];
    __shared__ int32_t sm_dst[kEntryTile];
    __shared__ const uint8_t *sm_pl[2];
    __shared__ const uint8_t *sm_sc[2];
    __shared__ float sm_fd[2];
    __shared__ uint32_t sm_hdr_err;
    __shared__ uint32_t sm_zero_only;
    __shared__ int32_t sm_start;
    __shared__ int32_t sm_end;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned r0 = lane >> 3;
    const unsigned i = lane & 7u;

    {
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(d_lut_h2);
        uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
        const unsigned n_vec = (lut_mask + 1u) >> 2;
        for (unsigned idx = tid; idx < n_vec; idx += kGroupedThreads) {
            dst_lut[idx] = src_lut[idx];
        }
    }
    __syncthreads();

    uint32_t n_groups = max_groups;
    if (d_n_groups) {
        int32_t raw_ng = *d_n_groups;
        n_groups = (raw_ng <= 0) ? 0u : min(uint32_t(raw_ng), max_groups);
    }
    if (n_groups == 0u) return;

    const unsigned tr = blockIdx.y * kGroupedWarps + warp;
    const unsigned tr_total = pr >> 4;
    const bool active_warp = (tr < tr_total);
    const unsigned tpr = pc >> 4;
    const unsigned nc = (NC_STATIC > 0) ? unsigned(NC_STATIC) : nc_dyn;
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    const unsigned n_coarse = nc >> 1;
    const float half_range = fb ? (0.5f * float((1u << fb) - 1u)) : 0.0f;
    const size_t tr_byte_offset = size_t(tr) * size_t(tpr) * size_t(tile_bytes);

    for (uint64_t g = blockIdx.x; g < uint64_t(n_groups); g += uint64_t(gridDim.x)) {
        __syncthreads();
        if (tid == 0u) {
            sm_hdr_err = 0u;
            sm_zero_only = 0u;
            sm_start = 0;
            sm_end = 0;
            int32_t st = d_group_starts[g];
            int32_t en = d_group_starts[g + 1u];
            if (st < 0 || en < st || uint32_t(en) > max_entries) {
                if (d_status) atomicOr(d_status, FTQ_MOE_STATUS_OOB_INDEX);
                sm_hdr_err = FTQ_MOE_STATUS_OOB_INDEX;
            } else if (en > st) {
                const void *gp = d_group_ptrs[g];
                const void *ggp = (GLU_OP != FTQ_GLU_NONE)
                    ? (d_gate_group_ptrs ? d_gate_group_ptrs[g] : gp)
                    : nullptr;
                if (gp == nullptr || (GLU_OP != FTQ_GLU_NONE && ggp == nullptr)) {
                    if (!skip_missing) {
                        sm_zero_only = 1u;
                        sm_start = st;
                        sm_end = en;
                    }
                } else {
                    const uint8_t *base_u = reinterpret_cast<const uint8_t *>(gp) + blob_offset_bytes;
                    uint32_t err = parse_and_check_ftq1_header(
                        base_u, rows, cols, 0u, rate_q3, lut_kind, scale_kind, lut_id, lut_version,
                        need_payload_bytes, need_scales_bytes, default_delta,
                        &sm_pl[0], &sm_sc[0], &sm_fd[0]);
                    if (GLU_OP != FTQ_GLU_NONE && err == 0u) {
                        const uint8_t *base_g = reinterpret_cast<const uint8_t *>(ggp) + gate_blob_offset_bytes;
                        err = parse_and_check_ftq1_header(
                            base_g, rows, cols, 0u, rate_q3, lut_kind, scale_kind, lut_id, lut_version,
                            need_payload_bytes, need_scales_bytes, default_delta,
                            &sm_pl[1], &sm_sc[1], &sm_fd[1]);
                    }
                    if (err != 0u) {
                        if (d_status) atomicOr(d_status, err);
                        sm_hdr_err = err;
                        if (!skip_missing) {
                            sm_zero_only = 1u;
                            sm_start = st;
                            sm_end = en;
                        }
                    } else {
                        sm_start = st;
                        sm_end = en;
                    }
                }
            }
        }
        __syncthreads();
        if (sm_end <= sm_start) continue;

        for (int32_t e0 = sm_start; e0 < sm_end; e0 += int32_t(kEntryTile)) {
            const unsigned cnt = min(kEntryTile, unsigned(sm_end - e0));
            __syncthreads();
            if (tid < cnt) {
                int32_t eid = e0 + int32_t(tid);
                int32_t tok = d_entry_tok ? d_entry_tok[eid] : eid;
                int32_t dst = d_entry_dst ? d_entry_dst[eid] : eid;
                bool tok_bad = (tok < 0) || (x_rows > 0u && uint32_t(tok) >= x_rows);
                bool dst_bad = (dst < 0) || (y_rows > 0u && uint32_t(dst) >= y_rows);
                if (tok_bad || dst_bad) {
                    if (d_status) atomicOr(d_status, FTQ_MOE_STATUS_OOB_INDEX);
                }
                sm_tok[tid] = (sm_zero_only != 0u || tok_bad || dst_bad) ? -1 : tok;
                sm_dst[tid] = (!dst_bad && ((sm_zero_only == 0u && !tok_bad) || !skip_missing)) ? dst : -1;
            }
            __syncthreads();

            if (sm_zero_only != 0u) {
                if (active_warp && i == 0u) {
                    #pragma unroll
                    for (unsigned k = 0u; k < 4u; ++k) {
                        unsigned row = tr * 16u + r0 + 4u * k;
                        if (row >= row_begin && row < row_end) {
                            const size_t col_out = size_t(row - row_begin);
                            #pragma unroll
                            for (unsigned m = 0u; m < kEntryTile; ++m) {
                                if (m < cnt && sm_dst[m] >= 0) {
                                    if (y_is_f16) {
                                        uint16_t *dst_p = static_cast<uint16_t *>(d_y_raw) +
                                                          size_t(sm_dst[m]) * y_stride_elems + col_out;
                                        float out_v = (beta != 0.0f) ? (beta * read_value(*dst_p)) : 0.0f;
                                        write_value(dst_p, out_v);
                                    } else {
                                        float *dst_p = static_cast<float *>(d_y_raw) +
                                                       size_t(sm_dst[m]) * y_stride_elems + col_out;
                                        *dst_p = (beta != 0.0f) ? (beta * (*dst_p)) : 0.0f;
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            const uint8_t *pl_up = sm_pl[0];
            const uint8_t *sc_up = sm_sc[0];
            const float fd_up = sm_fd[0];
            const uint8_t *pl_gate = (GLU_OP != FTQ_GLU_NONE) ? sm_pl[1] : nullptr;
            const uint8_t *sc_gate = (GLU_OP != FTQ_GLU_NONE) ? sm_sc[1] : nullptr;
            const float fd_gate = (GLU_OP != FTQ_GLU_NONE) ? sm_fd[1] : 0.0f;

            float acc_up[4][kEntryTile];
            float acc_gate[4][kEntryTile];
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                #pragma unroll
                for (unsigned m = 0u; m < kEntryTile; ++m) {
                    acc_up[k][m] = 0.0f;
                    if constexpr (GLU_OP != FTQ_GLU_NONE) acc_gate[k][m] = 0.0f;
                }
            }

            for (uint64_t k0 = 0u; k0 < uint64_t(pc); k0 += 64u) {
                __syncthreads();
                for (unsigned idx = tid; idx < cnt * 64u; idx += kGroupedThreads) {
                    unsigned m = idx >> 6;
                    unsigned c_loc = idx & 63u;
                    uint64_t col = k0 + uint64_t(c_loc);
                    int32_t tok = sm_tok[m];
                    x_sm[m][c_loc] = (tok >= 0 && col < uint64_t(cols)) ? d_x[size_t(tok) * x_stride_floats + size_t(col)] : 0.0f;
                }
                __syncthreads();

                if (active_warp) {
                    const unsigned tc_base = unsigned(k0 >> 4);
                    #pragma unroll
                    for (unsigned tc_rel = 0u; tc_rel < 4u; ++tc_rel) {
                        unsigned tc = tc_base + tc_rel;
                        if (tc < tpr) {
                            accumulate_tile_warp<NC_STATIC, FB_STATIC>(
                                pl_up, tr_byte_offset, tc, tile_bytes,
                                nc, n_coarse, fb, fd_up, half_range,
                                lut_sm, lut_shift, lut_mask, lane, r0, i,
                                x_sm, tc_rel, cnt, acc_up);
                            if constexpr (GLU_OP != FTQ_GLU_NONE) {
                                accumulate_tile_warp<NC_STATIC, FB_STATIC>(
                                    pl_gate, tr_byte_offset, tc, tile_bytes,
                                    nc, n_coarse, fb, fd_gate, half_range,
                                    lut_sm, lut_shift, lut_mask, lane, r0, i,
                                    x_sm, tc_rel, cnt, acc_gate);
                            }
                        }
                    }
                }
            }

            if (active_warp) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    unsigned row = tr * 16u + r0 + 4u * k;
                    float sc_u = 0.0f;
                    float sc_g = 0.0f;
                    if (i == 0u && row < rows) {
                        sc_u = SCALE_FP16
                            ? read_value(reinterpret_cast<const uint16_t *>(sc_up)[row])
                            : reinterpret_cast<const float *>(sc_up)[row];
                        if constexpr (GLU_OP != FTQ_GLU_NONE) {
                            sc_g = SCALE_FP16
                                ? read_value(reinterpret_cast<const uint16_t *>(sc_gate)[row])
                                : reinterpret_cast<const float *>(sc_gate)[row];
                        }
                    }
                    #pragma unroll
                    for (unsigned m = 0u; m < kEntryTile; ++m) {
                        if (m < cnt) {
                            float vu = acc_up[k][m];
                            #pragma unroll
                            for (int d = 4; d >= 1; d >>= 1) {
                                vu += __shfl_xor_sync(full, vu, d);
                            }
                            float vg = 0.0f;
                            if constexpr (GLU_OP != FTQ_GLU_NONE) {
                                vg = acc_gate[k][m];
                                #pragma unroll
                                for (int d = 4; d >= 1; d >>= 1) {
                                    vg += __shfl_xor_sync(full, vg, d);
                                }
                            }
                            if (i == 0u && row >= row_begin && row < row_end) {
                                int32_t dst = sm_dst[m];
                                if (dst >= 0) {
                                    float out_v = 0.0f;
                                    if (sm_tok[m] >= 0) {
                                        float u_scaled = vu * sc_u;
                                        out_v = u_scaled;
                                        if constexpr (GLU_OP != FTQ_GLU_NONE) {
                                            float g_scaled = vg * sc_g;
                                            out_v = apply_grouped_glu_f32(
                                                unsigned(GLU_OP), g_scaled, u_scaled, glu_alpha, glu_limit);
                                        }
                                    }
                                    const size_t col_out = size_t(row - row_begin);
                                    if (y_is_f16) {
                                        uint16_t *dst_p = static_cast<uint16_t *>(d_y_raw) +
                                                          size_t(dst) * y_stride_elems + col_out;
                                        if (beta != 0.0f) out_v += beta * read_value(*dst_p);
                                        write_value(dst_p, out_v);
                                    } else {
                                        float *dst_p = static_cast<float *>(d_y_raw) +
                                                       size_t(dst) * y_stride_elems + col_out;
                                        if (beta != 0.0f) out_v += beta * (*dst_p);
                                        *dst_p = out_v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

ftq_status check_unknown_tail_zero(const void *p, size_t base_sz, size_t max_sz, uint32_t declared_sz) {
    if (declared_sz < base_sz || declared_sz > max_sz) return FTQ_ERROR_ABI_MISMATCH;
    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(p);
    for (size_t i = base_sz; i < declared_sz; ++i) {
        if (bytes[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

struct GroupedResolved {
    ftq_rate_spec spec{};
    uint32_t glu_op = FTQ_GLU_NONE;
    float glu_alpha = 1.702f;
    float glu_limit = 7.0f;
    uint32_t eff_groups = 0u;
    uint32_t x_rows_eff = 0u;
    uint32_t y_rows_eff = 0u;
    uint32_t row_begin = 0u;
    uint32_t row_end = 0u;
    uint32_t n_slice = 0u;
    uint32_t pr = 0u;
    uint32_t pc = 0u;
    uint32_t row_blocks = 0u;
    uint64_t need_payload_bytes = 0ull;
    uint64_t need_scales_bytes = 0ull;
    size_t x_row_stride_bytes = 0u;
    size_t y_row_stride_bytes = 0u;
    size_t scratch_bytes = 0u;
};

ftq_status validate_grouped_args(
    const ::ftq_cuda_ctx *ctx,
    const ftq_moe_grouped_op *op,
    GroupedResolved *out) {
    if (!ctx || !op || !out) return FTQ_ERROR_INVALID_ARG;
    *out = GroupedResolved{};
    if ((op->prec_flags & ~(FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_STRICT_I8)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return ((op->prec_flags & FTQ_PREC_ALLOW_W8A8) == 0u) ? FTQ_ERROR_INVALID_ARG : FTQ_ERROR_UNSUPPORTED;
    }
    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if ((op->flags & ~FTQ_MOE_SKIP_MISSING) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->route_mem_domain != FTQ_ROUTE_DOMAIN_DEVICE_CSR) return FTQ_ERROR_UNSUPPORTED;
    if (op->is_scattered != 0u || op->x_ptrs != nullptr || op->y_ptrs != nullptr) {
        return (op->is_scattered != 0u) ? FTQ_ERROR_UNSUPPORTED : FTQ_ERROR_INVALID_ARG;
    }
    if (!std::isfinite(op->beta)) return FTQ_ERROR_INVALID_ARG;
    if (op->max_entries > uint32_t(INT32_MAX - 8)) return FTQ_ERROR_INVALID_ARG;
    if ((op->blob_offset_bytes & 7u) != 0u || (op->gate_blob_offset_bytes & 7u) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const ftq_moe_class_desc &wc = op->weight_class;
    if (wc.struct_size != sizeof(ftq_moe_class_desc)) return FTQ_ERROR_ABI_MISMATCH;
    if (wc.reserved[0] != 0u || wc.reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (wc.flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (wc.rows == 0u || wc.cols == 0u) return FTQ_ERROR_BAD_SHAPE;
    FTQ_RETURN_IF_ERROR(ftq_rate_info(wc.rate_q3, &out->spec));
    if (wc.lut_kind > 3u || wc.lut_id != FTQ_LUT_ID_GAUSS_FIB || wc.lut_version != FTQ_LUT_VER_V1) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (wc.scale_kind != FTQ_SCALE_FP16 && wc.scale_kind != FTQ_SCALE_FP32) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    if (op->row_begin == 0u && op->row_end == 0u) {
        out->row_begin = 0u;
        out->row_end = wc.rows;
    } else {
        if (op->row_begin >= op->row_end || op->row_end > wc.rows) return FTQ_ERROR_BAD_SHAPE;
        out->row_begin = op->row_begin;
        out->row_end = op->row_end;
    }
    out->n_slice = out->row_end - out->row_begin;

    if (op->d_n_groups.handle == 0u) {
        out->eff_groups = op->host_n_groups ? op->host_n_groups : op->max_groups;
        if (out->eff_groups > op->max_groups) return FTQ_ERROR_INVALID_ARG;
    } else {
        out->eff_groups = op->max_groups;
    }

    const ftq_epilogue *epi = op->epilogue;
    uint32_t glu_op = FTQ_GLU_NONE;
    if (epi) {
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            epi, epi->struct_size, uint32_t(sizeof(ftq_epilogue)), 4096u));
        const uint32_t known_epi = FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        if ((epi->flags & ~known_epi) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if (epi->bias_kind != FTQ_BIAS_NONE || epi->gate_bias_kind != FTQ_BIAS_NONE ||
            epi->bias.handle != 0u || epi->gate_bias.handle != 0u ||
            epi->external_up.handle != 0u || epi->gate_proj.table != nullptr) {
            return (epi->bias_kind > FTQ_BIAS_NONE || epi->gate_bias_kind > FTQ_BIAS_NONE)
                ? FTQ_ERROR_UNSUPPORTED
                : FTQ_ERROR_INVALID_ARG;
        }
        if (epi->bias_dtype != 0u && epi->bias_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
        if (epi->bias_row_stride_bytes != 0u || epi->bias_token_stride_bytes != 0u ||
            epi->gate_bias_row_stride_bytes != 0u || epi->gate_bias_token_stride_bytes != 0u ||
            epi->external_up_row_stride_bytes != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
        glu_op = epi->glu_op;
        if (glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
        if (glu_op == FTQ_GLU_SITU) {
            if ((epi->flags & (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) !=
                (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (!(std::isfinite(epi->glu_alpha) && epi->glu_alpha > 0.0f &&
                  std::isfinite(epi->glu_limit) && epi->glu_limit >= 0.0f)) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
        if ((epi->flags & FTQ_EPI_CUSTOM_ALPHA) != 0u) {
            if (!std::isfinite(epi->glu_alpha)) return FTQ_ERROR_INVALID_ARG;
            out->glu_alpha = epi->glu_alpha;
        }
        if ((epi->flags & FTQ_EPI_CUSTOM_LIMIT) != 0u) {
            if (!std::isfinite(epi->glu_limit)) return FTQ_ERROR_INVALID_ARG;
            out->glu_limit = epi->glu_limit;
        }
    }
    if (glu_op == FTQ_GLU_NONE &&
        (op->gate_blob_offset_bytes != 0u || op->gate_group_ptrs.handle != 0u)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    out->glu_op = glu_op;

    const uint32_t x_rows_eff = (op->x_rows > 0u) ? op->x_rows : op->max_entries;
    const uint32_t y_rows_eff = (op->y_rows > 0u) ? op->y_rows : op->max_entries;
    out->x_rows_eff = x_rows_eff;
    out->y_rows_eff = y_rows_eff;

    uint64_t eff_xs = 0ull;
    if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        const ftq_act_block_i8_desc *b = op->act_block_i8;
        if (!b) return FTQ_ERROR_INVALID_ARG;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            b, b->struct_size, uint32_t(sizeof(ftq_act_block_i8_desc)), 4096u));
        if (b->block_elems == 0u || (wc.cols % b->block_elems) != 0u) return FTQ_ERROR_BAD_SHAPE;
        if (b->scale_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
        if (b->block_bytes < b->block_elems + 2u ||
            b->scale_offset + 2u > b->block_bytes ||
            b->data_offset + b->block_elems > b->block_bytes ||
            ftq_internal::byte_ranges_overlap(b->scale_offset, 2u, b->data_offset, b->block_elems)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        const uint64_t n_blk = uint64_t(wc.cols / b->block_elems);
        uint64_t min_xs = 0ull;
        if (!ftq_internal::safe_mul_u64(n_blk, uint64_t(b->block_bytes), &min_xs)) return FTQ_ERROR_BAD_SHAPE;
        eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : min_xs;
        if (eff_xs < min_xs || eff_xs > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_INVALID_ARG;
    } else {
        const size_t x_elem = (op->x_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
        const uint64_t min_xs = uint64_t(wc.cols) * x_elem;
        eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : min_xs;
        if (eff_xs > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(
            ptrdiff_t(eff_xs), x_elem, wc.cols, x_rows_eff ? x_rows_eff : 1u));
    }
    out->x_row_stride_bytes = size_t(eff_xs);

    const size_t y_elem = (op->y_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const uint64_t min_ys = uint64_t(out->n_slice) * y_elem;
    const uint64_t eff_ys = op->y_row_stride_bytes ? op->y_row_stride_bytes : min_ys;
    if (eff_ys > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(
        ptrdiff_t(eff_ys), y_elem, out->n_slice, y_rows_eff ? y_rows_eff : 1u));
    out->y_row_stride_bytes = size_t(eff_ys);

    ftq_format cls_fmt{};
    cls_fmt.rows = wc.rows;
    cls_fmt.cols = wc.cols;
    cls_fmt.flags = wc.flags;
    out->pr = ftq_internal::padded_rows_for(cls_fmt);
    out->pc = ftq_internal::padded_cols_for(cls_fmt);
    if (out->pr == 0u || out->pc == 0u) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t tr_total = out->pr >> 4;
    out->row_blocks = (tr_total + kGroupedWarps - 1u) / kGroupedWarps;
    if (out->row_blocks == 0u || out->row_blocks > 65535u) return FTQ_ERROR_BAD_SHAPE;

    out->need_payload_bytes = uint64_t(out->pr / 16u) * uint64_t(out->pc / 16u) * uint64_t(out->spec.tile_bytes);
    out->need_scales_bytes = uint64_t(out->pr) * uint64_t(wc.scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    const uint64_t need_min_blob = uint64_t(FTQ1_WIRE_HEADER_SIZE) + out->need_payload_bytes + out->need_scales_bytes;
    if (op->blob_offset_bytes > UINT64_MAX - need_min_blob) return FTQ_ERROR_INVALID_ARG;
    if (glu_op != FTQ_GLU_NONE && op->gate_blob_offset_bytes > UINT64_MAX - need_min_blob) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (out->eff_groups > 0u && op->max_entries > 0u && op->x_dtype != FTQ_DTYPE_F32 && x_rows_eff > 0u) {
        size_t x_f32_elems = 0u, x_f32_bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(x_rows_eff), size_t(wc.cols), &x_f32_elems) ||
            !ftq_internal::safe_mul_size(x_f32_elems, sizeof(float), &x_f32_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->scratch_bytes = (x_f32_bytes + 255u) & ~size_t(255u);
    }
    return FTQ_OK;
}

template<int NC_STATIC, int FB_STATIC, bool SCALE_FP16, int GLU_OP>
void launch_grouped_kernel(
    dim3 grid, cudaStream_t stream,
    const void *const *d_group_ptrs, const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts, const int32_t *d_n_groups,
    const int32_t *d_entry_tok, const int32_t *d_entry_dst,
    const float *d_x, void *d_y_raw, uint32_t *d_status,
    const BuiltinLutCacheEntry *lut,
    const ftq_moe_grouped_op *op, const GroupedResolved &res,
    size_t x_stride_floats, size_t y_stride_elems) {
    const ftq_moe_class_desc &wc = op->weight_class;
    const uint32_t skip_missing = (op->flags & FTQ_MOE_SKIP_MISSING) ? 1u : 0u;
    const bool y_is_f16 = (op->y_dtype == FTQ_DTYPE_F16);
    moe_grouped_blobs_f32_kernel<NC_STATIC, FB_STATIC, SCALE_FP16, GLU_OP><<<grid, kGroupedThreads, 0, stream>>>(
        d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
        d_x, d_y_raw, d_status, lut->lut_h2.p, lut->lut_shift, lut->lut_mask,
        res.eff_groups, op->max_entries, res.x_rows_eff, res.y_rows_eff, skip_missing,
        wc.rows, wc.cols, res.row_begin, res.row_end, op->beta, y_is_f16, res.glu_alpha, res.glu_limit,
        res.pr, res.pc,
        res.spec.nc, res.spec.fine_bits, res.spec.tile_bytes, res.spec.default_delta,
        wc.rate_q3, wc.lut_kind, wc.scale_kind, wc.lut_id, wc.lut_version,
        op->blob_offset_bytes, op->gate_blob_offset_bytes,
        res.need_payload_bytes, res.need_scales_bytes, x_stride_floats, y_stride_elems);
}

template<bool SCALE_FP16, int GLU_OP>
void dispatch_grouped_rate(
    dim3 grid, cudaStream_t stream,
    const void *const *d_group_ptrs, const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts, const int32_t *d_n_groups,
    const int32_t *d_entry_tok, const int32_t *d_entry_dst,
    const float *d_x, void *d_y_raw, uint32_t *d_status,
    const BuiltinLutCacheEntry *lut,
    const ftq_moe_grouped_op *op, const GroupedResolved &res,
    size_t x_stride_floats, size_t y_stride_elems) {
    if (res.spec.nc == 32u && res.spec.fine_bits == 0u) {
        launch_grouped_kernel<32, 0, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
    } else if (res.spec.nc == 34u && res.spec.fine_bits == 0u) {
        launch_grouped_kernel<34, 0, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
    } else if (res.spec.nc == 32u && res.spec.fine_bits == 1u) {
        launch_grouped_kernel<32, 1, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
    } else if (res.spec.nc == 32u && res.spec.fine_bits == 2u) {
        launch_grouped_kernel<32, 2, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
    } else {
        launch_grouped_kernel<0, -1, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
    }
}

template<bool SCALE_FP16>
void dispatch_grouped_glu(
    dim3 grid, cudaStream_t stream,
    const void *const *d_group_ptrs, const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts, const int32_t *d_n_groups,
    const int32_t *d_entry_tok, const int32_t *d_entry_dst,
    const float *d_x, void *d_y_raw, uint32_t *d_status,
    const BuiltinLutCacheEntry *lut,
    const ftq_moe_grouped_op *op, const GroupedResolved &res,
    size_t x_stride_floats, size_t y_stride_elems) {
    switch (res.glu_op) {
        case FTQ_GLU_NONE:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_NONE>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
        case FTQ_GLU_SWIGLU:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_SWIGLU>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
        case FTQ_GLU_GEGLU:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_GEGLU>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
        case FTQ_GLU_GEGLU_ERF:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_GEGLU_ERF>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
        case FTQ_GLU_SWIGLU_OAI:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_SWIGLU_OAI>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
        case FTQ_GLU_SWIGLU_CLAMP:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_SWIGLU_CLAMP>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
        default:
            dispatch_grouped_rate<SCALE_FP16, FTQ_GLU_SITU>(
                grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y_raw, d_status, lut, op, res, x_stride_floats, y_stride_elems);
            break;
    }
}

} // namespace

namespace ftq_cuda_internal {

ftq_status cuda_moe_grouped_check(const ::ftq_cuda_ctx *ctx, const ftq_moe_grouped_op *op,
                                  ftq_op_requirements *out_req) {
    if (!ctx || !op || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    GroupedResolved res{};
    ftq_status st = validate_grouped_args(ctx, op, &res);
    if (st != FTQ_OK) {
        out_req->supported = 0u;
        out_req->reject_reason = st;
        return FTQ_OK;
    }
    out_req->supported = 1u;
    out_req->reject_reason = FTQ_OK;
    out_req->selected_path = FTQ_PATH_F32;
    out_req->capturable = (ctx->mempool_supported || res.scratch_bytes == 0u) ? 1u : 0u;
    out_req->extra_launches = (op->x_dtype != FTQ_DTYPE_F32) ? 1u : 0u;
    out_req->scratch_bytes = uint64_t(res.scratch_bytes);
    out_req->scratch_align = 256u;
    out_req->internal_scratch_bytes = ctx->mempool_supported ? uint64_t(res.scratch_bytes) : 0ull;
    return FTQ_OK;
}

ftq_status cuda_moe_grouped_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd,
                                 const ftq_moe_grouped_op *op) {
    cudaStream_t stream = nullptr;
    bool dbg_graph = false;
    FTQ_RETURN_IF_ERROR(validate_cuda_cmd(ctx, cmd, &stream, &dbg_graph));

    GroupedResolved res{};
    FTQ_RETURN_IF_ERROR(validate_grouped_args(ctx, op, &res));

    const void *const *d_group_ptrs = cuda_buf_ptr<const void *const>(op->group_ptrs);
    const void *const *d_gate_group_ptrs = cuda_buf_ptr<const void *const>(op->gate_group_ptrs);
    const int32_t *d_group_starts = cuda_buf_ptr<const int32_t>(op->group_starts);
    const int32_t *d_n_groups = cuda_buf_ptr<const int32_t>(op->d_n_groups);
    const int32_t *d_entry_tok = cuda_buf_ptr<const int32_t>(op->entry_tok);
    const int32_t *d_entry_dst = cuda_buf_ptr<const int32_t>(op->entry_dst);
    const void *d_x_raw = cuda_buf_ptr<const void>(op->x);
    void *d_y_raw = cuda_buf_ptr<void>(op->y);
    uint32_t *d_status = cuda_buf_ptr<uint32_t>(op->status);

    if (d_status && (reinterpret_cast<uintptr_t>(d_status) & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (d_n_groups && (reinterpret_cast<uintptr_t>(d_n_groups) & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (res.glu_op == FTQ_GLU_NONE && d_gate_group_ptrs != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (res.glu_op != FTQ_GLU_NONE &&
        (d_gate_group_ptrs == nullptr || d_gate_group_ptrs == d_group_ptrs) &&
        op->gate_blob_offset_bytes == op->blob_offset_bytes) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (res.eff_groups == 0u || op->max_entries == 0u) return FTQ_OK;
    if (d_entry_tok != nullptr && op->x_rows == 0u) return FTQ_ERROR_INVALID_ARG;
    if (d_entry_dst != nullptr && op->y_rows == 0u) return FTQ_ERROR_INVALID_ARG;
    if (!d_group_ptrs || !d_group_starts || !d_x_raw || !d_y_raw) return FTQ_ERROR_INVALID_ARG;

    if (dbg_graph && res.scratch_bytes > 0u && cmd->scratch.handle == 0u && !ctx->mempool_supported) {
        return FTQ_ERROR_CAPTURE_UNSAFE;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    const BuiltinLutCacheEntry *lut = nullptr;
    const ftq_moe_class_desc &wc = op->weight_class;
    FTQ_RETURN_IF_ERROR(get_builtin_lut_entry_nocapture(
        ctx, wc.lut_kind, wc.lut_id, wc.lut_version, stream, &lut));

    CudaScratchArena arena(ctx, cmd, stream);
    const float *d_x_f32 = static_cast<const float *>(d_x_raw);
    size_t x_stride_floats = res.x_row_stride_bytes / sizeof(float);

    if (op->x_dtype == FTQ_DTYPE_F16) {
        float *x_tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(res.x_rows_eff) * size_t(wc.cols), &x_tmp));
        FTQ_RETURN_IF_ERROR(launch_convert_f16_to_f32_2d(
            static_cast<const uint16_t *>(d_x_raw),
            ptrdiff_t(res.x_row_stride_bytes / sizeof(uint16_t)),
            res.x_rows_eff, wc.cols, x_tmp, ptrdiff_t(wc.cols), stream));
        d_x_f32 = x_tmp;
        x_stride_floats = wc.cols;
    } else if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        float *x_tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(res.x_rows_eff) * size_t(wc.cols), &x_tmp));
        const ftq_act_block_i8_desc *b = op->act_block_i8;
        FTQ_RETURN_IF_ERROR(launch_dequant_block_i8_to_f32_2d(
            static_cast<const uint8_t *>(d_x_raw), res.x_row_stride_bytes,
            b->block_elems, b->block_bytes, b->scale_offset, b->data_offset,
            res.x_rows_eff, wc.cols, x_tmp, ptrdiff_t(wc.cols), stream));
        d_x_f32 = x_tmp;
        x_stride_floats = wc.cols;
    }

    const size_t y_elem = (op->y_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const size_t y_stride_elems = res.y_row_stride_bytes / y_elem;
    const uint32_t grid_x = (op->grid_groups > 0u) ? std::min(op->grid_groups, res.eff_groups) : res.eff_groups;
    dim3 grid(grid_x, res.row_blocks, 1u);

    if (wc.scale_kind == FTQ_SCALE_FP16) {
        dispatch_grouped_glu<true>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
            d_entry_tok, d_entry_dst, d_x_f32, d_y_raw, d_status, lut, op, res,
            x_stride_floats, y_stride_elems);
    } else {
        dispatch_grouped_glu<false>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
            d_entry_tok, d_entry_dst, d_x_f32, d_y_raw, d_status, lut, op, res,
            x_stride_floats, y_stride_elems);
    }
    ftq_status kst = status(cudaGetLastError());
    ftq_status fst = arena.release();
    return (kst != FTQ_OK) ? kst : fst;
}

} // namespace ftq_cuda_internal
