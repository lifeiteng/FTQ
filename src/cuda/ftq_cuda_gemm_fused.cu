// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"
#include "ftq_cuda_gemv_splitk.cuh"
#include "ftq_cuda_moe_prefill_fast.cuh"

using namespace ftq_cuda_internal;

namespace {

// Below 65504 / sqrt(128), with headroom for rounding in the normalized FWHT.
constexpr float kFp16FwhtInputLimit = 5789.0f;

/* ---------- Host Validation & Descriptor Helpers ---------- */

struct ResolvedBias {
    uint32_t kind = FTQ_BIAS_NONE;
    const float *ptr = nullptr;
    uint64_t row_stride_bytes = 0ull;
    uint64_t tok_stride_bytes = 0ull;
    ptrdiff_t row_stride_elems = 0;
    ptrdiff_t tok_stride_elems = 0;
    uint64_t span_bytes = 0ull;
};

static inline void resolve_glu_params(const ftq_epilogue *ep, float *out_alpha, float *out_limit) {
    float alpha = 0.0f;
    float limit = 0.0f;
    if (ep) {
        if (ep->glu_op == FTQ_GLU_SWIGLU_OAI) {
            alpha = 1.702f;
            limit = 7.0f;
        } else if (ep->glu_op == FTQ_GLU_SWIGLU_CLAMP) {
            limit = 7.0f;
        }
        if ((ep->flags & FTQ_EPI_CUSTOM_ALPHA) != 0u) alpha = ep->glu_alpha;
        if ((ep->flags & FTQ_EPI_CUSTOM_LIMIT) != 0u) limit = ep->glu_limit;
    }
    *out_alpha = alpha;
    *out_limit = limit;
}

static inline ftq_status validate_epilogue_header(const ftq_epilogue *ep, bool is_moe) {
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
        ep, ep->struct_size, uint32_t(sizeof(ftq_epilogue)), 4096u));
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
            ep->glu_op == FTQ_GLU_NONE ||
            ep->bias_kind != FTQ_BIAS_NONE || ep->gate_bias_kind != FTQ_BIAS_NONE ||
            ep->bias.handle != 0u || ep->bias.offset != 0u || ep->bias.size != 0u ||
            ep->gate_bias.handle != 0u || ep->gate_bias.offset != 0u || ep->gate_bias.size != 0u ||
            ep->bias_row_stride_bytes != 0ull || ep->bias_token_stride_bytes != 0ull ||
            ep->gate_bias_row_stride_bytes != 0ull || ep->gate_bias_token_stride_bytes != 0ull ||
            ep->external_up.handle == 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (ep->external_up.handle != 0u || ep->external_up.offset != 0u ||
               ep->external_up.size != 0u || ep->external_up_row_stride_bytes != 0ull) {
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
    if (ep->gate_proj.table != nullptr && !is_moe) return FTQ_ERROR_INVALID_ARG;
    return FTQ_OK;
}

static inline ftq_status validate_bias_spec(
    uint32_t kind, const void *ptr, uint64_t row_stride, uint64_t tok_stride,
    uint32_t out_rows, uint32_t n_tokens, uint32_t top_k, uint32_t n_expert_entries,
    bool is_moe, ResolvedBias *out) {
    *out = ResolvedBias{};
    out->kind = kind;
    if (kind == FTQ_BIAS_NONE) {
        if (ptr != nullptr || row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (ptr == nullptr) return FTQ_ERROR_INVALID_ARG;
    out->ptr = static_cast<const float *>(ptr);
    const uint64_t min_row_b = uint64_t(out_rows) * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->span_bytes = min_row_b;
        return FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull || (tok_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t eff_row_b = (row_stride == 0ull) ? min_row_b : row_stride;
    if (eff_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_row_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->row_stride_bytes = eff_row_b;
    out->row_stride_elems = ptrdiff_t(eff_row_b / sizeof(float));

    if (kind == FTQ_BIAS_EXPERT) {
        if (!is_moe) return FTQ_ERROR_UNSUPPORTED;
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        if (n_expert_entries > 1u && uint64_t(n_expert_entries - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_bytes = (n_expert_entries > 1u ? uint64_t(n_expert_entries - 1u) * eff_row_b : 0ull) + min_row_b;
        return ((out->span_bytes / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
    }

    /* FTQ_BIAS_FULL */
    if (!is_moe) {
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_bytes = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * eff_row_b : 0ull) + min_row_b;
        return ((out->span_bytes / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
    }
    if (uint64_t(top_k) > UINT64_MAX / eff_row_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t min_tok_b = uint64_t(top_k) * eff_row_b;
    const uint64_t eff_tok_b = (tok_stride == 0ull) ? min_tok_b : tok_stride;
    if (eff_tok_b < min_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_tok_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->tok_stride_bytes = eff_tok_b;
    out->tok_stride_elems = ptrdiff_t(eff_tok_b / sizeof(float));
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    const uint64_t tail_b = uint64_t(top_k - 1u) * eff_row_b + min_row_b;
    if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_b) / eff_tok_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->span_bytes = uint64_t(n_tokens - 1u) * eff_tok_b + tail_b;
    return ((out->span_bytes / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
}

static inline ftq_status check_bias_y_aliasing(
    const ResolvedBias &b, const ResolvedBias &gb, uint32_t glu_op,
    const float *d_y, uint64_t span_y_b, uint64_t y_row_stride_b, uint64_t y_tok_stride_b,
    bool is_moe) {
    if (b.ptr != nullptr && ftq_internal::ranges_overlap(b.ptr, b.span_bytes, d_y, span_y_b)) {
        const bool stride_ok = is_moe
            ? (b.row_stride_bytes == y_row_stride_b && b.tok_stride_bytes == y_tok_stride_b)
            : (b.row_stride_bytes == y_row_stride_b);
        if (!(b.ptr == d_y && b.kind == FTQ_BIAS_FULL && glu_op == FTQ_GLU_NONE && stride_ok)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (gb.ptr != nullptr && ftq_internal::ranges_overlap(gb.ptr, gb.span_bytes, d_y, span_y_b)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    return FTQ_OK;
}

/* ---------- Device Activation & Tile Helpers ---------- */

static __device__ __forceinline__ float apply_glu_f32(
    uint32_t glu_op, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g * (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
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

static __device__ __forceinline__ float load_dense_bias(
    const float *d_bias, uint32_t kind, ptrdiff_t row_s, uint32_t m, unsigned row) {
    if (kind == FTQ_BIAS_NONE) return 0.0f;
    if (kind == FTQ_BIAS_BCAST) return d_bias[row];
    return d_bias[ptrdiff_t(m) * row_s + ptrdiff_t(row)];
}

static __device__ __forceinline__ float load_moe_bias(
    const float *d_bias, uint32_t kind, ptrdiff_t row_s, ptrdiff_t tok_s,
    uint32_t t, uint32_t s, int32_t raw_id, unsigned row) {
    if (kind == FTQ_BIAS_NONE) return 0.0f;
    if (kind == FTQ_BIAS_BCAST) return d_bias[row];
    if (kind == FTQ_BIAS_EXPERT) return d_bias[ptrdiff_t(raw_id) * row_s + ptrdiff_t(row)];
    return d_bias[ptrdiff_t(t) * tok_s + ptrdiff_t(s) * row_s + ptrdiff_t(row)];
}

template<bool FullTile>
static __device__ __forceinline__ void load_x2_tile(
    const float *x, unsigned valid, float2 (&x2)[8]) {
    if constexpr (FullTile) {
        const float4 *v = reinterpret_cast<const float4 *>(x);
        float4 a = v[0], b = v[1], c = v[2], d = v[3];
        x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
        x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
        x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
        x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
    } else if (valid >= 16u && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        const float4 *v = reinterpret_cast<const float4 *>(x);
        float4 a = v[0], b = v[1], c = v[2], d = v[3];
        x2[0] = {a.x, a.y}; x2[1] = {a.z, a.w};
        x2[2] = {b.x, b.y}; x2[3] = {b.z, b.w};
        x2[4] = {c.x, c.y}; x2[5] = {c.z, c.w};
        x2[6] = {d.x, d.y}; x2[7] = {d.z, d.w};
    } else {
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            x2[i] = {
                (2u * i < valid) ? x[2u * i] : 0.0f,
                (2u * i + 1u < valid) ? x[2u * i + 1u] : 0.0f
            };
        }
    }
}

// Unified tile_sum_x2 / prepare_tile_x2 / dot_tile_x2_prepared live in ftq_cuda_internal.cuh.

template<int NC_STATIC, int FB_STATIC, bool FullTile>
static __device__ __forceinline__ void load_tile_states_planes(
    const uint32_t *base, unsigned tw, unsigned first, unsigned tc, unsigned tiles,
    unsigned lane, unsigned r, unsigned nc, unsigned fb,
    unsigned (&states)[8], Planes &planes) {
    if constexpr (FullTile && NC_STATIC > 0 && FB_STATIC >= 0) {
        load_tile_pair_coalesced<NC_STATIC, FB_STATIC>(base, first, lane, r, nullptr, states, planes);
    } else {
        if (FullTile || tc < tiles) {
            planes = load_planes(base + size_t(tc) * tw + (nc >> 1), fb, r);
        }
        load_states_halfwarp<NC_STATIC, FullTile>(base, tw, first, tiles, r, nc, states);
    }
}

/* ---------- Dense Fast Path A: Fused GEMV + Bias / Inplace Residual ---------- */

template<int NC, int FB, int LutBits, bool FullTile, bool SplitK, int H2_WARPS>
__global__ void __launch_bounds__(H2_WARPS * 32) gemv_h2_bias_kernel(
    Weights w, const float *x, unsigned nx, const float *d_bias,
    uint32_t ext_glu_op, float glu_alpha, float glu_limit,
    float *y, unsigned ny, float *splitk_partials, uint32_t *splitk_counters) {
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vectors);
    __shared__ float partials[H2_WARPS][16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const bool tr_valid = (tr * 16u < ny);

    TileRowRate rate{};
    if constexpr (FullTile) {
        rate = w.fixed;
        rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
        if constexpr (LutBits > 0) {
            w.lut_shift = 31u - unsigned(LutBits);
            w.lut_mask = (1u << LutBits) - 1u;
        }
    } else if (tr_valid) {
        rate = tile_row_rate(w, tr);
    }
    const unsigned fb = (FB < 0) ? rate.fine_bits : unsigned(FB);
    const unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
    const unsigned tw = (FB < 0 || NC == 0) ? (rate.tile_bytes / 4u) : unsigned(NC / 2 + 8 * FB);

    const uint4 *src = reinterpret_cast<const uint4 *>(w.lut_h2);
    const unsigned vectors = (w.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
    for (unsigned i = tid; i < vectors; i += unsigned(H2_WARPS) * 32u) lut_vectors[i] = src[i];
    __syncthreads();

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    const unsigned tiles = w.pc / 16u;
    unsigned first_beg = warp * 2u;
    unsigned first_end = tiles;
    if constexpr (SplitK) {
        const unsigned pairs = tiles >> 1u;
        const unsigned pair_beg = (pairs * blockIdx.y) / gridDim.y;
        const unsigned pair_end = (pairs * (blockIdx.y + 1u)) / gridDim.y;
        first_beg = (pair_beg << 1u) + warp * 2u;
        first_end = pair_end << 1u;
    }

    float coarse = 0.0f, low = 0.0f, high = 0.0f;
    if (tr_valid) {
        for (unsigned first = first_beg; first < first_end; first += unsigned(H2_WARPS) * 2u) {
            const unsigned tc = first + (lane >> 4);
            unsigned states[8];
            Planes planes{};
            load_tile_states_planes<NC, FB, FullTile>(base, tw, first, tc, tiles, lane, r, nc, fb, states, planes);
            if (FullTile || (tc < tiles && tc * 16u < nx)) {
                float2 x2[8];
                load_x2_tile<FullTile>(x + tc * 16u, FullTile ? 16u : (nx - tc * 16u), x2);
                dot_tile_x2_fast<FB>(x2, lut, states, planes, fb, w.lut_shift, w.lut_mask, coarse, low, high);
            }
        }
        if (fb) coarse += 0.5f * rate.fine_delta * (low + (fb >= 4u ? 16.0f : 4.0f) * high);
        coarse += __shfl_xor_sync(full, coarse, 16);
    }
    if (lane < 16u) partials[warp][r] = tr_valid ? coarse : 0.0f;
    __syncthreads();

    if constexpr (SplitK) {
        if (splitk_partials && splitk_counters) {
            __shared__ unsigned is_last_cta;
            if (warp == 0u && lane < 16u) {
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
                splitk_partials[(size_t(tr) * gridDim.y + blockIdx.y) * 16u + r] = sum;
            }
            __syncthreads();
            if (tid == 0u) {
                unsigned old = atomic_inc_acq_rel_gpu(&splitk_counters[tr]);
                bool last = (old == gridDim.y - 1u);
                if (last) atomicExch(&splitk_counters[tr], 0u);
                is_last_cta = last ? 1u : 0u;
            }
            __syncthreads();
            if (is_last_cta && warp == 0u && lane < 16u) {
                unsigned row = tr * 16u + r;
                if (row < ny) {
                    const float *p_tr = splitk_partials + size_t(tr) * gridDim.y * 16u + r;
                    float total = 0.0f;
                    for (unsigned sk = 0u; sk < gridDim.y; ++sk) total += __ldcg(p_tr + size_t(sk) * 16u);
                    float val = total * w.scales[row];
                    if (ext_glu_op != FTQ_GLU_NONE) {
                        val = apply_glu_f32(ext_glu_op, val, d_bias[row], glu_alpha, glu_limit);
                    } else if (d_bias) {
                        val += d_bias[row];
                    }
                    y[row] = val;
                }
            }
        }
        return;
    }

    if (tr_valid && warp == 0u && lane < 16u) {
        unsigned row = tr * 16u + r;
        if (row < ny) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
            float val = sum * w.scales[row];
            if (ext_glu_op != FTQ_GLU_NONE) {
                val = apply_glu_f32(ext_glu_op, val, d_bias[row], glu_alpha, glu_limit);
            } else if (d_bias) {
                val += d_bias[row];
            }
            y[row] = val;
        }
    }
}

/* ---------- Dense Fast Path B: Fused GEMV + Dual/Packed GLU ---------- */

template<int NC, int FB, bool SameRate, int LutBits, bool FullTile, bool SplitK, int H2_WARPS, bool SameLut>
__global__ void __launch_bounds__(H2_WARPS * 32) gemv_h2_glu_kernel(
    Weights w_g, Weights w_u, bool is_packed, bool packed_swapped,
    unsigned out_tr, const float *x, unsigned nx,
    const float *d_gate_bias, const float *d_bias,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *y, float *splitk_partials, uint32_t *splitk_counters) {
    __shared__ uint4 lut_g_vec[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    __shared__ uint4 lut_u_vec[SameLut ? 1u : (FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4))];
    __shared__ float partials_g[H2_WARPS][16];
    __shared__ float partials_u[H2_WARPS][16];

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const unsigned tr_g = is_packed ? (packed_swapped ? (tr + out_tr) : tr) : tr;
    const unsigned tr_u = is_packed ? (packed_swapped ? tr : (tr + out_tr)) : tr;
    const bool same_lut = SameLut || (w_g.lut_h2 == w_u.lut_h2);

    const uint4 *src_g = reinterpret_cast<const uint4 *>(w_g.lut_h2);
    const unsigned vec_g = (w_g.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
    for (unsigned i = tid; i < vec_g; i += unsigned(H2_WARPS) * 32u) lut_g_vec[i] = src_g[i];
    if constexpr (!SameLut) {
        if (!same_lut) {
            const uint4 *src_u = reinterpret_cast<const uint4 *>(w_u.lut_h2);
            const unsigned vec_u = (w_u.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
            for (unsigned i = tid; i < vec_u; i += unsigned(H2_WARPS) * 32u) lut_u_vec[i] = src_u[i];
        }
    }
    __syncthreads();

    const uint32_t *lut_g = reinterpret_cast<const uint32_t *>(lut_g_vec);
    const uint32_t *lut_u = SameLut ? lut_g : (same_lut ? lut_g : reinterpret_cast<const uint32_t *>(lut_u_vec));

    TileRowRate rate_g{}, rate_u{};
    if constexpr (SameRate && FullTile) {
        rate_g = w_g.fixed;
        rate_g.byte_offset = size_t(tr_g) * w_g.tile_row_pitch_bytes;
        rate_u = w_u.fixed;
        rate_u.byte_offset = size_t(tr_u) * w_u.tile_row_pitch_bytes;
        if constexpr (LutBits > 0) {
            w_g.lut_shift = 31u - unsigned(LutBits);
            w_g.lut_mask = (1u << LutBits) - 1u;
            w_u.lut_shift = w_g.lut_shift;
            w_u.lut_mask = w_g.lut_mask;
        }
    } else {
        rate_g = tile_row_rate(w_g, tr_g);
        rate_u = tile_row_rate(w_u, tr_u);
    }

    const unsigned fb_g = (SameRate && FB >= 0) ? unsigned(FB) : rate_g.fine_bits;
    const unsigned nc_g = (SameRate && NC > 0) ? unsigned(NC) : rate_g.nc;
    const unsigned tw_g = (SameRate && NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : (rate_g.tile_bytes / 4u);
    const unsigned fb_u = (SameRate && FB >= 0) ? unsigned(FB) : rate_u.fine_bits;
    const unsigned nc_u = (SameRate && NC > 0) ? unsigned(NC) : rate_u.nc;
    const unsigned tw_u = (SameRate && NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : (rate_u.tile_bytes / 4u);

    const uint32_t *base_g = reinterpret_cast<const uint32_t *>(w_g.payload + rate_g.byte_offset);
    const uint32_t *base_u = reinterpret_cast<const uint32_t *>(w_u.payload + rate_u.byte_offset);
    const unsigned tiles = w_g.pc / 16u;
    unsigned first_beg = warp * 2u;
    unsigned first_end = tiles;
    if constexpr (SplitK) {
        const unsigned pairs = tiles >> 1u;
        const unsigned pair_beg = (pairs * blockIdx.y) / gridDim.y;
        const unsigned pair_end = (pairs * (blockIdx.y + 1u)) / gridDim.y;
        first_beg = (pair_beg << 1u) + warp * 2u;
        first_end = pair_end << 1u;
    }

    float coarse_g = 0.0f, low_g = 0.0f, high_g = 0.0f;
    float coarse_u = 0.0f, low_u = 0.0f, high_u = 0.0f;
    for (unsigned first = first_beg; first < first_end; first += unsigned(H2_WARPS) * 2u) {
        const unsigned tc = first + (lane >> 4);
        unsigned states_g[8], states_u[8];
        Planes planes_g{}, planes_u{};
        load_tile_states_planes<SameRate ? NC : 0, SameRate ? FB : -1, FullTile>(
            base_g, tw_g, first, tc, tiles, lane, r, nc_g, fb_g, states_g, planes_g);
        load_tile_states_planes<SameRate ? NC : 0, SameRate ? FB : -1, FullTile>(
            base_u, tw_u, first, tc, tiles, lane, r, nc_u, fb_u, states_u, planes_u);
        if (FullTile || (tc < tiles && tc * 16u < nx)) {
            float2 x2[8];
            load_x2_tile<FullTile>(x + tc * 16u, FullTile ? 16u : (nx - tc * 16u), x2);
            const bool use_sx = (SameRate && FB >= 2) || (!SameRate && (fb_g >= 2u || fb_u >= 2u));
            const float sx = use_sx ? tile_sum_x2(x2) : 0.0f;
            dot_tile_x2_fast<SameRate ? FB : -1>(
                x2, lut_g, states_g, planes_g, fb_g, w_g.lut_shift, w_g.lut_mask, coarse_g, low_g, high_g, use_sx, sx);
            dot_tile_x2_fast<SameRate ? FB : -1>(
                x2, lut_u, states_u, planes_u, fb_u, w_u.lut_shift, w_u.lut_mask, coarse_u, low_u, high_u, use_sx, sx);
        }
    }
    if (fb_g) coarse_g += 0.5f * rate_g.fine_delta * (low_g + (fb_g >= 4u ? 16.0f : 4.0f) * high_g);
    if (fb_u) coarse_u += 0.5f * rate_u.fine_delta * (low_u + (fb_u >= 4u ? 16.0f : 4.0f) * high_u);
    coarse_g += __shfl_xor_sync(full, coarse_g, 16);
    coarse_u += __shfl_xor_sync(full, coarse_u, 16);
    if (lane < 16u) {
        partials_g[warp][r] = coarse_g;
        partials_u[warp][r] = coarse_u;
    }
    __syncthreads();

    const unsigned row = tr * 16u + r;
    const unsigned row_g = tr_g * 16u + r;
    const unsigned row_u = tr_u * 16u + r;

    if constexpr (SplitK) {
        __shared__ unsigned is_last_cta;
        if (warp == 0u && lane < 16u) {
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (int k = 0; k < H2_WARPS; ++k) {
                sg += partials_g[k][r];
                su += partials_u[k][r];
            }
            const size_t p_off = (size_t(tr) * gridDim.y + blockIdx.y) * 32u + r;
            splitk_partials[p_off] = sg;
            splitk_partials[p_off + 16u] = su;
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned old = atomic_inc_acq_rel_gpu(&splitk_counters[tr]);
            bool last = (old == gridDim.y - 1u);
            if (last) atomicExch(&splitk_counters[tr], 0u);
            is_last_cta = last ? 1u : 0u;
        }
        __syncthreads();
        if (is_last_cta && warp == 0u && lane < 16u) {
            const float *p_tr = splitk_partials + size_t(tr) * gridDim.y * 32u + r;
            float tot_g = 0.0f, tot_u = 0.0f;
            for (unsigned sk = 0u; sk < gridDim.y; ++sk) {
                tot_g += __ldcg(p_tr + size_t(sk) * 32u);
                tot_u += __ldcg(p_tr + size_t(sk) * 32u + 16u);
            }
            float vg = tot_g * w_g.scales[row_g] + (d_gate_bias ? d_gate_bias[row] : 0.0f);
            float vu = tot_u * w_u.scales[row_u] + (d_bias ? d_bias[row] : 0.0f);
            y[row] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
        }
        return;
    }

    if (warp == 0u && lane < 16u) {
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int k = 0; k < H2_WARPS; ++k) {
            sg += partials_g[k][r];
            su += partials_u[k][r];
        }
        float vg = sg * w_g.scales[row_g] + (d_gate_bias ? d_gate_bias[row] : 0.0f);
        float vu = su * w_u.scales[row_u] + (d_bias ? d_bias[row] : 0.0f);
        y[row] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
    }
}

/* ---------- MoE Fast Path Kernels (n_tokens <= 8, unrotated) ---------- */

template<int NC, int FB, int LutBits, bool FullTile, int H2_WARPS>
__global__ void __launch_bounds__(H2_WARPS * 32) moe_gemv_h2_bias_kernel(
    uint32_t top_k, uint32_t n_x_slots, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const uint32_t *uniform_lut_h2,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, unsigned cols,
    uint32_t bias_kind, const float *d_bias, ptrdiff_t bias_row_s, ptrdiff_t bias_tok_s,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    unsigned rows, bool skip_missing) {
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    __shared__ float partials[H2_WARPS][16];
    __shared__ Weights sm_we;
    __shared__ const float *sm_x_ptr;
    __shared__ float *sm_y_dst;
    __shared__ int32_t sm_slot;
    __shared__ int32_t sm_raw_id;
    __shared__ uint32_t sm_t, sm_s;

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const uint32_t pair = blockIdx.y;

    if constexpr (FullTile && NC > 0 && FB >= 0 && LutBits > 0) {
        constexpr unsigned n_lut_vec = (1u << LutBits) * sizeof(uint32_t) / sizeof(uint4);
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(uniform_lut_h2);
        for (unsigned i = tid; i < n_lut_vec; i += unsigned(H2_WARPS) * 32u) lut_vectors[i] = src_lut[i];
    }
    if (tid == 0u) {
        const uint32_t t = pair / top_k;
        const uint32_t s = pair - t * top_k;
        const int32_t raw_id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
        const int32_t slot = resolve_moe_slot(raw_id, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        sm_t = t;
        sm_s = s;
        sm_raw_id = raw_id;
        sm_slot = slot;
        sm_y_dst = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
        if (slot >= 0) {
            sm_we = d_experts[slot];
            sm_x_ptr = d_x + ptrdiff_t(t) * x_tok_s + ptrdiff_t(s % n_x_slots) * x_slot_s;
        }
    }
    __syncthreads();

    float *y_dst = sm_y_dst;
    if (sm_slot < 0) {
        if (!skip_missing && tid < 16u) {
            const unsigned row = tr * 16u + tid;
            if (row < rows) y_dst[row] = 0.0f;
        }
        return;
    }
    if constexpr (!(FullTile && NC > 0 && FB >= 0 && LutBits > 0)) {
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(sm_we.lut_h2);
        const unsigned n_lut_vec = (sm_we.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
        for (unsigned i = tid; i < n_lut_vec; i += unsigned(H2_WARPS) * 32u) lut_vectors[i] = src_lut[i];
        __syncthreads();
    }

    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vectors);
    const TileRowRate rate = (FullTile && NC > 0 && FB >= 0)
        ? TileRowRate{size_t(tr) * sm_we.tile_row_pitch_bytes, unsigned(NC), unsigned(FB),
                      unsigned(NC / 2 + 8 * FB) * 4u, sm_we.fixed.fine_delta}
        : tile_row_rate(sm_we, tr);
    const unsigned fb = (FB >= 0) ? unsigned(FB) : rate.fine_bits;
    const unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
    const unsigned tw = (NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : (rate.tile_bytes / 4u);
    const unsigned lut_shift = (LutBits > 0) ? (31u - unsigned(LutBits)) : sm_we.lut_shift;
    const unsigned lut_mask = (LutBits > 0) ? ((1u << LutBits) - 1u) : sm_we.lut_mask;
    const unsigned tiles = sm_we.pc / 16u;
    const unsigned nx = FullTile ? sm_we.pc : cols;
    const uint32_t *base = reinterpret_cast<const uint32_t *>(sm_we.payload + rate.byte_offset);

    float coarse = 0.0f, low = 0.0f, high = 0.0f;
    for (unsigned first = warp * 2u; first < tiles; first += unsigned(H2_WARPS) * 2u) {
        const unsigned tc = first + (lane >> 4);
        unsigned states[8];
        Planes planes{};
        load_tile_states_planes<NC, FB, FullTile>(base, tw, first, tc, tiles, lane, r, nc, fb, states, planes);
        if (FullTile || (tc < tiles && tc * 16u < nx)) {
            float2 x2[8];
            load_x2_tile<FullTile>(sm_x_ptr + tc * 16u, FullTile ? 16u : (nx - tc * 16u), x2);
            dot_tile_x2_fast<FB>(x2, lut, states, planes, fb, lut_shift, lut_mask, coarse, low, high);
        }
    }
    if (fb) coarse += 0.5f * rate.fine_delta * (low + (fb >= 4u ? 16.0f : 4.0f) * high);
    coarse += __shfl_xor_sync(full, coarse, 16);
    if (lane < 16u) partials[warp][r] = coarse;
    __syncthreads();
    if (warp == 0u && lane < 16u) {
        const unsigned row = tr * 16u + r;
        if (row < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
            float val = sum * sm_we.scales[row];
            if (bias_kind != FTQ_BIAS_NONE) {
                val += load_moe_bias(d_bias, bias_kind, bias_row_s, bias_tok_s, sm_t, sm_s, sm_raw_id, row);
            }
            y_dst[row] = val;
        }
    }
}

template<int NC, int FB, bool SameRate, int LutBits, bool FullTile, int H2_WARPS, bool SameLut, bool SplitK = false>
__global__ void __launch_bounds__(H2_WARPS * 32) moe_gemv_h2_glu_kernel(
    uint32_t top_k, uint32_t n_x_slots, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts_g, const Weights *d_experts_u,
    const uint32_t *uniform_lut_g, const uint32_t *uniform_lut_u,
    bool is_packed, bool packed_swapped, unsigned out_tr,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, unsigned cols,
    uint32_t gate_bias_kind, const float *d_gate_bias, ptrdiff_t gbias_row_s, ptrdiff_t gbias_tok_s,
    uint32_t bias_kind, const float *d_bias, ptrdiff_t bias_row_s, ptrdiff_t bias_tok_s,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, bool skip_missing,
    float *splitk_partials = nullptr, uint32_t *splitk_counters = nullptr) {
    __shared__ uint4 lut_g_vec[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    __shared__ uint4 lut_u_vec[SameLut ? 1u : (FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4))];
    __shared__ float partials_g[H2_WARPS][16];
    __shared__ float partials_u[H2_WARPS][16];
    __shared__ Weights sm_wg, sm_wu;
    __shared__ const float *sm_x_ptr;
    __shared__ float *sm_y_dst;
    __shared__ int32_t sm_slot;
    __shared__ int32_t sm_raw_id;
    __shared__ uint32_t sm_t, sm_s;
    __shared__ int sm_same_lut;

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const unsigned tr_g = is_packed ? (packed_swapped ? (tr + out_tr) : tr) : tr;
    const unsigned tr_u = is_packed ? (packed_swapped ? tr : (tr + out_tr)) : tr;
    const uint32_t pair = blockIdx.y;

    if constexpr (SameRate && FullTile && NC > 0 && FB >= 0 && LutBits > 0) {
        constexpr unsigned n_lut_vec = (1u << LutBits) * sizeof(uint32_t) / sizeof(uint4);
        const uint4 *src_g = reinterpret_cast<const uint4 *>(uniform_lut_g);
        for (unsigned i = tid; i < n_lut_vec; i += unsigned(H2_WARPS) * 32u) lut_g_vec[i] = src_g[i];
        if constexpr (!SameLut) {
            if (uniform_lut_u != uniform_lut_g) {
                const uint4 *src_u = reinterpret_cast<const uint4 *>(uniform_lut_u);
                for (unsigned i = tid; i < n_lut_vec; i += unsigned(H2_WARPS) * 32u) lut_u_vec[i] = src_u[i];
            }
        }
    }
    if (tid == 0u) {
        const uint32_t t = pair / top_k;
        const uint32_t s = pair - t * top_k;
        const int32_t raw_id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
        const int32_t slot = resolve_moe_slot(raw_id, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        sm_t = t;
        sm_s = s;
        sm_raw_id = raw_id;
        sm_slot = slot;
        sm_y_dst = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
        if (slot >= 0) {
            sm_wg = d_experts_g[slot];
            sm_wu = d_experts_u[slot];
            sm_same_lut = (SameLut || (sm_wg.lut_h2 == sm_wu.lut_h2)) ? 1 : 0;
            sm_x_ptr = d_x + ptrdiff_t(t) * x_tok_s + ptrdiff_t(s % n_x_slots) * x_slot_s;
        }
    }
    __syncthreads();

    float *y_dst = sm_y_dst;
    if (sm_slot < 0) {
        if constexpr (SplitK) {
            if (blockIdx.z == 0u && !skip_missing && tid < 16u) y_dst[tr * 16u + tid] = 0.0f;
        } else {
            if (!skip_missing && tid < 16u) y_dst[tr * 16u + tid] = 0.0f;
        }
        return;
    }
    if constexpr (!(SameRate && FullTile && NC > 0 && FB >= 0 && LutBits > 0)) {
        const uint4 *src_g = reinterpret_cast<const uint4 *>(sm_wg.lut_h2);
        const unsigned vec_g = (sm_wg.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
        for (unsigned i = tid; i < vec_g; i += unsigned(H2_WARPS) * 32u) lut_g_vec[i] = src_g[i];
        if constexpr (!SameLut) {
            if (!sm_same_lut) {
                const uint4 *src_u = reinterpret_cast<const uint4 *>(sm_wu.lut_h2);
                const unsigned vec_u = (sm_wu.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
                for (unsigned i = tid; i < vec_u; i += unsigned(H2_WARPS) * 32u) lut_u_vec[i] = src_u[i];
            }
        }
        __syncthreads();
    }

    const uint32_t *lut_g = reinterpret_cast<const uint32_t *>(lut_g_vec);
    const uint32_t *lut_u = SameLut ? lut_g : (sm_same_lut ? lut_g : reinterpret_cast<const uint32_t *>(lut_u_vec));

    const TileRowRate rate_g = (SameRate && FullTile && NC > 0 && FB >= 0)
        ? TileRowRate{size_t(tr_g) * sm_wg.tile_row_pitch_bytes, unsigned(NC), unsigned(FB),
                      unsigned(NC / 2 + 8 * FB) * 4u, sm_wg.fixed.fine_delta}
        : tile_row_rate(sm_wg, tr_g);
    const TileRowRate rate_u = (SameRate && FullTile && NC > 0 && FB >= 0)
        ? TileRowRate{size_t(tr_u) * sm_wu.tile_row_pitch_bytes, unsigned(NC), unsigned(FB),
                      unsigned(NC / 2 + 8 * FB) * 4u, sm_wu.fixed.fine_delta}
        : tile_row_rate(sm_wu, tr_u);

    const unsigned fb_g = (SameRate && FB >= 0) ? unsigned(FB) : rate_g.fine_bits;
    const unsigned nc_g = (SameRate && NC > 0) ? unsigned(NC) : rate_g.nc;
    const unsigned tw_g = (SameRate && NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : (rate_g.tile_bytes / 4u);
    const unsigned fb_u = (SameRate && FB >= 0) ? unsigned(FB) : rate_u.fine_bits;
    const unsigned nc_u = (SameRate && NC > 0) ? unsigned(NC) : rate_u.nc;
    const unsigned tw_u = (SameRate && NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : (rate_u.tile_bytes / 4u);

    const unsigned lshift_g = (LutBits > 0) ? (31u - unsigned(LutBits)) : sm_wg.lut_shift;
    const unsigned lmask_g = (LutBits > 0) ? ((1u << LutBits) - 1u) : sm_wg.lut_mask;
    const unsigned lshift_u = (LutBits > 0) ? (31u - unsigned(LutBits)) : sm_wu.lut_shift;
    const unsigned lmask_u = (LutBits > 0) ? ((1u << LutBits) - 1u) : sm_wu.lut_mask;

    const uint32_t *base_g = reinterpret_cast<const uint32_t *>(sm_wg.payload + rate_g.byte_offset);
    const uint32_t *base_u = reinterpret_cast<const uint32_t *>(sm_wu.payload + rate_u.byte_offset);
    const unsigned tiles = sm_wg.pc / 16u;
    const unsigned nx = FullTile ? sm_wg.pc : cols;

    unsigned first_beg = warp * 2u;
    unsigned first_end = tiles;
    if constexpr (SplitK) {
        const unsigned pairs = tiles >> 1u;
        const unsigned pair_beg = (pairs * blockIdx.z) / gridDim.z;
        const unsigned pair_end = (pairs * (blockIdx.z + 1u)) / gridDim.z;
        first_beg = (pair_beg << 1u) + warp * 2u;
        first_end = pair_end << 1u;
    }

    float coarse_g = 0.0f, low_g = 0.0f, high_g = 0.0f;
    float coarse_u = 0.0f, low_u = 0.0f, high_u = 0.0f;
    for (unsigned first = first_beg; first < first_end; first += unsigned(H2_WARPS) * 2u) {
        const unsigned tc = first + (lane >> 4);
        unsigned states_g[8], states_u[8];
        Planes planes_g{}, planes_u{};
        load_tile_states_planes<SameRate ? NC : 0, SameRate ? FB : -1, FullTile>(
            base_g, tw_g, first, tc, tiles, lane, r, nc_g, fb_g, states_g, planes_g);
        load_tile_states_planes<SameRate ? NC : 0, SameRate ? FB : -1, FullTile>(
            base_u, tw_u, first, tc, tiles, lane, r, nc_u, fb_u, states_u, planes_u);
        if (FullTile || (tc < tiles && tc * 16u < nx)) {
            float2 x2[8];
            load_x2_tile<FullTile>(sm_x_ptr + tc * 16u, FullTile ? 16u : (nx - tc * 16u), x2);
            const bool use_sx = (SameRate && FB >= 2) || (!SameRate && (fb_g >= 2u || fb_u >= 2u));
            const float sx = use_sx ? tile_sum_x2(x2) : 0.0f;
            dot_tile_x2_fast<SameRate ? FB : -1>(
                x2, lut_g, states_g, planes_g, fb_g, lshift_g, lmask_g, coarse_g, low_g, high_g, use_sx, sx);
            dot_tile_x2_fast<SameRate ? FB : -1>(
                x2, lut_u, states_u, planes_u, fb_u, lshift_u, lmask_u, coarse_u, low_u, high_u, use_sx, sx);
        }
    }
    if (fb_g) coarse_g += 0.5f * rate_g.fine_delta * (low_g + (fb_g >= 4u ? 16.0f : 4.0f) * high_g);
    if (fb_u) coarse_u += 0.5f * rate_u.fine_delta * (low_u + (fb_u >= 4u ? 16.0f : 4.0f) * high_u);
    coarse_g += __shfl_xor_sync(full, coarse_g, 16);
    coarse_u += __shfl_xor_sync(full, coarse_u, 16);
    if (lane < 16u) {
        partials_g[warp][r] = coarse_g;
        partials_u[warp][r] = coarse_u;
    }
    __syncthreads();

    if constexpr (SplitK) {
        __shared__ unsigned is_last_cta;
        const size_t group_idx = size_t(pair) * size_t(out_tr) + size_t(tr);
        if (warp == 0u && lane < 16u) {
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (int k = 0; k < H2_WARPS; ++k) {
                sg += partials_g[k][r];
                su += partials_u[k][r];
            }
            const size_t p_off = (group_idx * size_t(gridDim.z) + size_t(blockIdx.z)) * 32u + r;
            splitk_partials[p_off] = sg;
            splitk_partials[p_off + 16u] = su;
        }
        __syncthreads();
        if (tid == 0u) {
            const unsigned old = atomic_inc_acq_rel_gpu(&splitk_counters[group_idx]);
            const bool last = (old == gridDim.z - 1u);
            if (last) atomicExch(&splitk_counters[group_idx], 0u);
            is_last_cta = last ? 1u : 0u;
        }
        __syncthreads();
        if (is_last_cta && warp == 0u && lane < 16u) {
            const float *p_grp = splitk_partials + group_idx * size_t(gridDim.z) * 32u + r;
            float tot_g = 0.0f, tot_u = 0.0f;
            for (unsigned sk = 0u; sk < gridDim.z; ++sk) {
                tot_g += __ldcg(p_grp + size_t(sk) * 32u);
                tot_u += __ldcg(p_grp + size_t(sk) * 32u + 16u);
            }
            const unsigned row = tr * 16u + r;
            const unsigned row_g = tr_g * 16u + r;
            const unsigned row_u = tr_u * 16u + r;
            float vg = tot_g * sm_wg.scales[row_g] +
                       load_moe_bias(d_gate_bias, gate_bias_kind, gbias_row_s, gbias_tok_s, sm_t, sm_s, sm_raw_id, row);
            float vu = tot_u * sm_wu.scales[row_u] +
                       load_moe_bias(d_bias, bias_kind, bias_row_s, bias_tok_s, sm_t, sm_s, sm_raw_id, row);
            y_dst[row] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
        }
        return;
    }

    if (warp == 0u && lane < 16u) {
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int k = 0; k < H2_WARPS; ++k) {
            sg += partials_g[k][r];
            su += partials_u[k][r];
        }
        const unsigned row = tr * 16u + r;
        const unsigned row_g = tr_g * 16u + r;
        const unsigned row_u = tr_u * 16u + r;
        float vg = sg * sm_wg.scales[row_g] +
                   load_moe_bias(d_gate_bias, gate_bias_kind, gbias_row_s, gbias_tok_s, sm_t, sm_s, sm_raw_id, row);
        float vu = su * sm_wu.scales[row_u] +
                   load_moe_bias(d_bias, bias_kind, bias_row_s, bias_tok_s, sm_t, sm_s, sm_raw_id, row);
        y_dst[row] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
    }
}

/* ---------- MoE Weighted Top-K Reduction + Optional Residual Add ---------- */

static __device__ __noinline__ double moe_reduce_wide_dot(
    const uint32_t *base, const float *x, const uint32_t *lut,
    unsigned nc, unsigned fb, unsigned tile_words, unsigned tiles, unsigned cols,
    unsigned k_begin, unsigned k_stride, unsigned lut_shift, unsigned lut_mask, float fine_delta) {
    const unsigned lane = threadIdx.x & 31u;
    const double delta = f32_to_f64_ieee(fine_delta);
    const double center = 0.5 * double((1u << fb) - 1u);
    double sum = 0.0;
    for (unsigned first = k_begin; first < tiles; first += k_stride) {
        const unsigned tc = first + (lane >> 4);
        unsigned states[8];
        Planes planes{};
        load_tile_states_planes<0, -1, false>(base, tile_words, first, tc, tiles, lane, lane & 15u, nc, fb, states, planes);
        if (tc >= tiles || tc * 16u >= cols) continue;
        float2 x2[8];
        load_x2_tile<false>(x + tc * 16u, cols - tc * 16u, x2);
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            const float2 w2 = __half22float2(emit(lut, states[i], lut_shift, lut_mask));
            const double w0 = double(w2.x) + delta * (double(fine_code(planes, fb, 2u * i)) - center);
            const double w1 = double(w2.y) + delta * (double(fine_code(planes, fb, 2u * i + 1u)) - center);
            sum = fma(w0, f32_to_f64_ieee(x2[i].x), sum);
            sum = fma(w1, f32_to_f64_ieee(x2[i].y), sum);
        }
    }
    return sum + __shfl_xor_sync(full, sum, 16);
}

template<int NC, int FB, int LutBits, bool FullTile>
static __device__ __forceinline__ double moe_reduce_slot_dot(
    unsigned tr, uint32_t t, uint32_t s, uint32_t ks, uint32_t n_ks,
    unsigned lane, unsigned r, unsigned rows, unsigned cols,
    uint32_t n_x_slots, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const uint32_t *lut,
    unsigned uniform_lut_shift, unsigned uniform_lut_mask,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *&row_scales, float &prob) {
    row_scales = nullptr;
    prob = 0.0f;
    const int32_t raw_id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
    const int32_t slot = resolve_moe_slot(raw_id, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
    if (slot < 0) return 0.0;
    prob = d_probs[ptrdiff_t(t) * probs_tok_s + ptrdiff_t(s) * probs_slot_s];
    if ((__float_as_uint(prob) << 1u) == 0u) return 0.0;

    const Weights we = d_experts[slot];
    row_scales = we.scales;
    const float *x_ptr = d_x + ptrdiff_t(t) * x_tok_s + ptrdiff_t(s % n_x_slots) * x_slot_s;
    const TileRowRate rate = (FullTile && NC > 0 && FB >= 0)
        ? TileRowRate{size_t(tr) * we.tile_row_pitch_bytes, unsigned(NC), unsigned(FB),
                      unsigned(NC / 2 + 8 * FB) * 4u, we.fixed.fine_delta}
        : tile_row_rate(we, tr);
    const unsigned fb = (FB >= 0) ? unsigned(FB) : rate.fine_bits;
    const unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
    const unsigned tw = (NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : (rate.tile_bytes / 4u);
    const unsigned lut_shift = (LutBits > 0) ? (31u - unsigned(LutBits)) : uniform_lut_shift;
    const unsigned lut_mask = (LutBits > 0) ? ((1u << LutBits) - 1u) : uniform_lut_mask;
    const unsigned tiles = we.pc / 16u;
    const unsigned nx = FullTile ? we.pc : cols;
    const uint32_t *base = reinterpret_cast<const uint32_t *>(we.payload + rate.byte_offset);
    const unsigned row = tr * 16u + r;
    float coarse = 0.0f, low = 0.0f, high = 0.0f;
    for (unsigned first = ks * 2u; first < tiles; first += n_ks * 2u) {
        const unsigned tc = first + (lane >> 4);
        unsigned states[8];
        Planes planes{};
        load_tile_states_planes<NC, FB, FullTile>(base, tw, first, tc, tiles, lane, r, nc, fb, states, planes);
        if (FullTile || (tc < tiles && tc * 16u < nx)) {
            float2 x2[8];
            load_x2_tile<FullTile>(x_ptr + tc * 16u, FullTile ? 16u : (nx - tc * 16u), x2);
            dot_tile_x2_fast<FB>(x2, lut, states, planes, fb, lut_shift, lut_mask, coarse, low, high);
        }
    }
    if (fb) coarse += 0.5f * rate.fine_delta * (low + (fb >= 4u ? 16.0f : 4.0f) * high);
    coarse += __shfl_xor_sync(full, coarse, 16);
    if (!__any_sync(full, row < rows && !isfinite(coarse))) return double(coarse);

    // The factored fine term (and occasionally the unscaled dot) can overflow for finite activations.
    // Replay this K slice with centered weights and wider accumulation only for the affected warp.
    return moe_reduce_wide_dot(base, x_ptr, lut, nc, fb, tw, tiles, nx,
                               ks * 2u, n_ks * 2u, lut_shift, lut_mask, rate.fine_delta);
}

static __device__ __forceinline__ double apply_moe_slot_weight(
    double value, const float *scales, float prob, unsigned row) {
    return value * (f32_to_f64_ieee(scales[row]) * f32_to_f64_ieee(prob));
}

template<int H2_WARPS>
static __device__ __forceinline__ double reduce_weighted_warps(
    unsigned r, unsigned row, unsigned slot_count,
    const double (&partials)[H2_WARPS][16],
    const float *const (&slot_scales)[H2_WARPS], const float (&slot_probs)[H2_WARPS]) {
    double sum = 0.0;
    if (slot_count <= unsigned(H2_WARPS)) {
        // Partial dots for a slot must cancel across K before multiplying by its row scale and probability.
        for (unsigned s = 0u; s < slot_count; ++s) {
            if (!slot_scales[s]) continue;
            double value = 0.0;
            for (unsigned k = s; k < unsigned(H2_WARPS); k += slot_count) value += partials[k][r];
            sum += apply_moe_slot_weight(value, slot_scales[s], slot_probs[s], row);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
    }
    return sum;
}

template<int NC, int FB, int LutBits, bool FullTile, int H2_WARPS, bool SplitZ = false>
__global__ void __launch_bounds__(H2_WARPS * 32) moe_gemv_h2_weighted_reduce_kernel(
    uint32_t top_k, uint32_t n_x_slots, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const uint32_t *uniform_lut_h2, unsigned uniform_lut_bits,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, unsigned cols,
    const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *d_residual, ptrdiff_t res_row_s,
    float *d_y, ptrdiff_t y_row_s, unsigned rows,
    double *splitk_partials = nullptr, uint32_t *splitk_counters = nullptr) {
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    __shared__ double partials[H2_WARPS][16];
    __shared__ const float *slot_scales[H2_WARPS];
    __shared__ float slot_probs[H2_WARPS];

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const unsigned row = tr * 16u + r;
    const uint32_t t = blockIdx.y;

    const unsigned eff_lut_bits = (LutBits > 0) ? unsigned(LutBits) : uniform_lut_bits;
    const unsigned n_lut_vec = (1u << eff_lut_bits) * sizeof(uint32_t) / sizeof(uint4);
    const uint4 *src_lut = reinterpret_cast<const uint4 *>(uniform_lut_h2);
    for (unsigned i = tid; i < n_lut_vec; i += unsigned(H2_WARPS) * 32u) lut_vectors[i] = src_lut[i];
    __syncthreads();

    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vectors);
    const unsigned u_lut_mask = (1u << eff_lut_bits) - 1u;
    const unsigned u_lut_shift = 31u - eff_lut_bits;

    const uint32_t s_beg = SplitZ ? uint32_t(uint64_t(top_k) * blockIdx.z / gridDim.z) : 0u;
    const uint32_t s_end = SplitZ ? uint32_t(uint64_t(top_k) * (blockIdx.z + 1u) / gridDim.z) : top_k;
    const uint32_t s_cnt = s_end - s_beg;
    auto dot = [&](uint32_t s, uint32_t ks, uint32_t n_ks, const float *&scales, float &prob) {
        return moe_reduce_slot_dot<NC, FB, LutBits, FullTile>(
            tr, t, s, ks, n_ks, lane, r, rows, cols,
            n_x_slots, max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, d_slot_valid,
            d_experts, lut, u_lut_shift, u_lut_mask,
            d_x, x_slot_s, x_tok_s, d_probs, probs_slot_s, probs_tok_s, scales, prob);
    };

    double warp_sum = 0.0;
    if (s_cnt > 0u) {
        if (s_cnt <= unsigned(H2_WARPS)) {
            const uint32_t local_s = warp % s_cnt;
            const uint32_t ks = warp / s_cnt;
            const uint32_t n_ks = (unsigned(H2_WARPS) - 1u - local_s) / s_cnt + 1u;
            const float *scales = nullptr;
            float prob = 0.0f;
            warp_sum = dot(s_beg + local_s, ks, n_ks, scales, prob);
            if (lane == 0u && ks == 0u) {
                slot_scales[local_s] = scales;
                slot_probs[local_s] = prob;
            }
        } else {
            for (uint64_t s = uint64_t(s_beg) + warp; s < s_end; s += unsigned(H2_WARPS)) {
                const float *scales = nullptr;
                float prob = 0.0f;
                const double value = dot(uint32_t(s), 0u, 1u, scales, prob);
                if (lane < 16u && row < rows && scales) warp_sum += apply_moe_slot_weight(value, scales, prob, row);
            }
        }
    }
    if (lane < 16u) partials[warp][r] = warp_sum;
    __syncthreads();

    const bool write_row = warp == 0u && lane < 16u && row < rows;
    const double sum = write_row ? reduce_weighted_warps(r, row, s_cnt, partials, slot_scales, slot_probs) : 0.0;
    if constexpr (SplitZ) {
        const size_t group_idx = size_t(t) * size_t(gridDim.x) + size_t(tr);
        __shared__ unsigned is_last_cta;
        if (write_row) splitk_partials[(group_idx * size_t(gridDim.z) + size_t(blockIdx.z)) * 16u + r] = sum;
        __syncthreads();
        if (tid == 0u) {
            const unsigned old = atomic_inc_acq_rel_gpu(&splitk_counters[group_idx]);
            const bool last = (old == gridDim.z - 1u);
            if (last) atomicExch(&splitk_counters[group_idx], 0u);
            is_last_cta = last ? 1u : 0u;
        }
        __syncthreads();
        if (is_last_cta && write_row) {
            const double *p_grp = splitk_partials + group_idx * size_t(gridDim.z) * 16u + r;
            double total = 0.0;
            for (unsigned sk = 0u; sk < gridDim.z; ++sk) total += __ldcg(p_grp + size_t(sk) * 16u);
            const double residual = d_residual ? f32_to_f64_ieee(d_residual[ptrdiff_t(t) * res_row_s + ptrdiff_t(row)]) : 0.0;
            d_y[ptrdiff_t(t) * y_row_s + ptrdiff_t(row)] = f64_to_f32_ieee(total + residual);
        }
        return;
    }

    if (write_row) {
        const double residual = d_residual ? f32_to_f64_ieee(d_residual[ptrdiff_t(t) * res_row_s + ptrdiff_t(row)]) : 0.0;
        d_y[ptrdiff_t(t) * y_row_s + ptrdiff_t(row)] = f64_to_f32_ieee(sum + residual);
    }
}

/* ---------- General Fallback Epilogue Kernels ---------- */

__global__ void dense_epilogue_f32_kernel(
    uint32_t batch, unsigned row_begin, unsigned n_slice,
    uint32_t glu_op, float glu_alpha, float glu_limit, bool is_ext_up,
    uint32_t bias_kind, const float *d_bias, ptrdiff_t bias_row_s,
    uint32_t gbias_kind, const float *d_gbias, ptrdiff_t gbias_row_s,
    const float *src_g, ptrdiff_t ld_g, const float *src_u, ptrdiff_t ld_u,
    float *d_y, ptrdiff_t ld_y) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_slice) return;
    const unsigned src_r = row_begin + r;
    for (uint32_t m = blockIdx.y; m < batch; m += gridDim.y) {
        const float base = src_u ? src_u[ptrdiff_t(m) * ld_u + src_r] : d_y[ptrdiff_t(m) * ld_y + r];
        const float b = load_dense_bias(d_bias, bias_kind, bias_row_s, m, r);
        if (is_ext_up) {
            d_y[ptrdiff_t(m) * ld_y + r] = apply_glu_f32(glu_op, base, b, glu_alpha, glu_limit);
        } else if (glu_op == FTQ_GLU_NONE) {
            d_y[ptrdiff_t(m) * ld_y + r] = base + b;
        } else {
            const float g = src_g[ptrdiff_t(m) * ld_g + src_r] +
                            load_dense_bias(d_gbias, gbias_kind, gbias_row_s, m, r);
            d_y[ptrdiff_t(m) * ld_y + r] = apply_glu_f32(glu_op, g, base + b, glu_alpha, glu_limit);
        }
    }
}

__global__ void moe_epilogue_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    unsigned out_rows, bool skip_missing,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    uint32_t bias_kind, const float *d_bias, ptrdiff_t bias_row_s, ptrdiff_t bias_tok_s,
    uint32_t gbias_kind, const float *d_gbias, ptrdiff_t gbias_row_s, ptrdiff_t gbias_tok_s,
    const float *src_g, ptrdiff_t src_g_pair_s, const float *src_u, ptrdiff_t src_u_pair_s,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= out_rows) return;
    for (uint64_t pair = blockIdx.y; pair < uint64_t(n_pairs); pair += uint64_t(gridDim.y)) {
        const uint32_t t = uint32_t(pair / top_k);
        const uint32_t s = uint32_t(pair - uint64_t(t) * top_k);
        const int32_t raw_id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
        const int32_t slot = resolve_moe_slot(raw_id, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        float *y_dst = d_y + ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s;
        if (slot < 0) {
            if (!skip_missing) y_dst[r] = 0.0f;
            continue;
        }
        const float u_base = src_u ? src_u[size_t(pair) * size_t(src_u_pair_s) + r] : y_dst[r];
        const float u = u_base + load_moe_bias(d_bias, bias_kind, bias_row_s, bias_tok_s, t, s, raw_id, r);
        if (glu_op == FTQ_GLU_NONE) {
            y_dst[r] = u;
        } else {
            const float g = src_g[size_t(pair) * size_t(src_g_pair_s) + r] +
                            load_moe_bias(d_gbias, gbias_kind, gbias_row_s, gbias_tok_s, t, s, raw_id, r);
            y_dst[r] = apply_glu_f32(glu_op, g, u, glu_alpha, glu_limit);
        }
    }
}

/* ---------- Host Dispatch Helpers ---------- */

template<bool SplitK, int H2_WARPS>
static ftq_status dispatch_gemv_h2_bias_rate(
    Weights v, dim3 g, const float *x, unsigned nx, const float *d_bias,
    uint32_t ext_glu_op, float glu_alpha, float glu_limit,
    float *y, unsigned ny, cudaStream_t stream,
    float *splitk_p = nullptr, uint32_t *splitk_c = nullptr) {
    if (v.fixed.nc == 32u && v.fixed.fine_bits > 6u) return FTQ_ERROR_UNSUPPORTED;
    auto launch = [&](auto rate, auto lb) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        constexpr int LB = decltype(lb)::value;
        gemv_h2_bias_kernel<NC, FB, LB, true, SplitK, H2_WARPS><<<g, unsigned(H2_WARPS) * 32u, 0, stream>>>(
            v, x, nx, d_bias, ext_glu_op, glu_alpha, glu_limit, y, ny, splitk_p, splitk_c);
    };
    const bool matched = dispatch_rate<Rate20>(v.fixed.nc, v.fixed.fine_bits, [&](auto rate) {
        dispatch_lut_bits(v.lut_mask == 511u, [&](auto lb) { launch(rate, lb); });
    });
    if (!matched) {
        if (v.fixed.fine_bits == 0u) launch(RateTag<0, 0>{}, std::integral_constant<int, 0>{});
        else launch(RateTag<0, -1>{}, std::integral_constant<int, 0>{});
    }
    return status(cudaGetLastError());
}

static ftq_status launch_dense_gemv_bias(
    ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
    const float *d_x, const float *d_bias,
    uint32_t ext_glu_op, float glu_alpha, float glu_limit,
    float *d_y, cudaStream_t stream, bool allow_splitk = true) {
    const Weights v = w->view();
    const unsigned tr_count = w->pr / 16u;
    const bool full_aligned = !v.rates && w->fmt.cols == v.pc && (v.pc % 32u == 0u) &&
                              ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
    if (!full_aligned) {
        gemv_h2_bias_kernel<0, -1, 0, false, false, 4><<<tr_count, 128u, 0, stream>>>(
            v, d_x, w->fmt.cols, d_bias, ext_glu_op, glu_alpha, glu_limit, d_y, w->fmt.rows, nullptr, nullptr);
        return status(cudaGetLastError());
    }
    const unsigned pairs = v.pc / 32u;
    const unsigned rem = (ctx->sm_count > 0u) ? (tr_count % ctx->sm_count) : 0u;
    const bool bad_tail = (ctx->sm_count > 0u) && (tr_count > ctx->sm_count) &&
                          (rem > 0u) && (rem <= ctx->sm_count / 3u) && (pairs >= 64u);
    const bool pool_ok = allow_splitk && ctx && (ctx->splitk_pool != nullptr) && (tr_count <= 512u);
    if (pool_ok && ctx->sm_count > 0u &&
        (((tr_count <= ctx->sm_count || bad_tail) && pairs >= 32u) || (tr_count <= ctx->sm_count && pairs >= 16u))) {
        const unsigned want = (tr_count < ctx->sm_count * 2u) ? ((ctx->sm_count * 4u + tr_count - 1u) / tr_count) : 2u;
        const unsigned max_sk = (tr_count <= ctx->sm_count / 2u) ? 8u : 4u;
        const unsigned k_cap = (pairs < 32u) ? (pairs / 4u) : (pairs / 8u);
        const unsigned split_k = std::min<unsigned>({want, k_cap, max_sk});
        if (split_k >= 2u) {
            SplitKScratch sk{};
            bool acquired = false;
            FTQ_RETURN_IF_ERROR(try_acquire_splitk_slot(ctx, tr_count, split_k, 16u, &sk, &acquired, stream));
            if (acquired) {
                const bool use_sk_w8 = (pairs >= split_k * 8u) &&
                                       (uint64_t(tr_count) * uint64_t(split_k) <= uint64_t(ctx->sm_count) * 4ull);
                return use_sk_w8
                    ? dispatch_gemv_h2_bias_rate<true, 8>(
                          v, dim3(tr_count, split_k), d_x, w->fmt.cols, d_bias,
                          ext_glu_op, glu_alpha, glu_limit, d_y, w->fmt.rows, stream, sk.partials, sk.counters)
                    : dispatch_gemv_h2_bias_rate<true, 4>(
                          v, dim3(tr_count, split_k), d_x, w->fmt.cols, d_bias,
                          ext_glu_op, glu_alpha, glu_limit, d_y, w->fmt.rows, stream, sk.partials, sk.counters);
            }
        }
    }
    if (v.pc >= 1024u) {
        if (ctx->sm_count > 0u && tr_count <= ctx->sm_count * 2u) {
            return dispatch_gemv_h2_bias_rate<false, 16>(
                v, dim3(tr_count), d_x, w->fmt.cols, d_bias, ext_glu_op, glu_alpha, glu_limit, d_y, w->fmt.rows, stream);
        }
        if (ctx->sm_count == 0u || tr_count <= ctx->sm_count * 6u) {
            return dispatch_gemv_h2_bias_rate<false, 8>(
                v, dim3(tr_count), d_x, w->fmt.cols, d_bias, ext_glu_op, glu_alpha, glu_limit, d_y, w->fmt.rows, stream);
        }
    }
    return dispatch_gemv_h2_bias_rate<false, 4>(
        v, dim3(tr_count), d_x, w->fmt.cols, d_bias, ext_glu_op, glu_alpha, glu_limit, d_y, w->fmt.rows, stream);
}

template<bool SplitK, int H2_WARPS>
static ftq_status dispatch_gemv_h2_glu_rate(
    Weights vg, Weights vu, bool is_packed, bool packed_swapped, unsigned out_tr, dim3 g,
    const float *x, unsigned nx, const float *d_gbias, const float *d_bias,
    uint32_t glu_op, float glu_alpha, float glu_limit, float *y, cudaStream_t stream,
    float *splitk_p = nullptr, uint32_t *splitk_c = nullptr) {
    const bool same_rate = !vg.rates && !vu.rates &&
                           (vg.fixed.nc == vu.fixed.nc) && (vg.fixed.fine_bits == vu.fixed.fine_bits);
    const bool same_lut = (vg.lut_h2 == vu.lut_h2);
    const bool full_aligned = (nx == vg.pc) && (vg.pc % 32u == 0u) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    if (!same_lut || !same_rate || !full_aligned) {
        gemv_h2_glu_kernel<0, -1, false, 0, false, SplitK, H2_WARPS, false><<<g, unsigned(H2_WARPS) * 32u, 0, stream>>>(
            vg, vu, is_packed, packed_swapped, out_tr, x, nx, d_gbias, d_bias,
            glu_op, glu_alpha, glu_limit, y, splitk_p, splitk_c);
        return status(cudaGetLastError());
    }
    if (vg.fixed.nc == 32u && vg.fixed.fine_bits > 6u) return FTQ_ERROR_UNSUPPORTED;
    const bool same_mask = (vg.lut_mask == vu.lut_mask);
    auto launch = [&](auto rate, auto lb) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        constexpr int LB = decltype(lb)::value;
        gemv_h2_glu_kernel<NC, FB, true, LB, true, SplitK, H2_WARPS, true><<<g, unsigned(H2_WARPS) * 32u, 0, stream>>>(
            vg, vu, is_packed, packed_swapped, out_tr, x, nx, d_gbias, d_bias,
            glu_op, glu_alpha, glu_limit, y, splitk_p, splitk_c);
    };
    const bool matched = dispatch_rate<Rate20>(vg.fixed.nc, vg.fixed.fine_bits, [&](auto rate) {
        if (same_mask && vg.lut_mask == 511u) launch(rate, std::integral_constant<int, 9>{});
        else if (same_mask && vg.lut_mask == 1023u) launch(rate, std::integral_constant<int, 10>{});
        else launch(rate, std::integral_constant<int, 0>{});
    });
    if (!matched) {
        gemv_h2_glu_kernel<0, -1, false, 0, false, SplitK, H2_WARPS, false><<<g, unsigned(H2_WARPS) * 32u, 0, stream>>>(
            vg, vu, is_packed, packed_swapped, out_tr, x, nx, d_gbias, d_bias,
            glu_op, glu_alpha, glu_limit, y, splitk_p, splitk_c);
    }
    return status(cudaGetLastError());
}

static ftq_status launch_dense_gemv_glu(
    ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w, const ftq_cuda_tensor *w_gate,
    bool is_packed, bool packed_swapped, uint32_t out_rows,
    const float *d_x, const float *d_gbias, const float *d_bias,
    uint32_t glu_op, float glu_alpha, float glu_limit, float *d_y, cudaStream_t stream,
    bool allow_splitk = true) {
    const Weights vg = is_packed ? w->view() : w_gate->view();
    const Weights vu = w->view();
    const unsigned out_tr = out_rows / 16u;
    const unsigned pairs = vg.pc / 32u;
    const bool pool_ok = allow_splitk && ctx && (ctx->splitk_pool != nullptr) && (out_tr <= 512u);
    if (pool_ok && ctx->sm_count > 0u && (vg.pc % 32u == 0u) &&
        ((out_tr <= ctx->sm_count * 2u && pairs >= 32u) || (out_tr <= ctx->sm_count && pairs >= 16u))) {
        const unsigned want = (ctx->sm_count * 4u + out_tr - 1u) / out_tr;
        const unsigned max_sk = (out_tr <= ctx->sm_count / 2u) ? 8u : 4u;
        const unsigned k_cap = (pairs >= 32u) ? (pairs / 8u) : (pairs / 4u);
        const unsigned split_k = std::min<unsigned>({want, k_cap, max_sk});
        if (split_k >= 2u) {
            SplitKScratch sk{};
            bool acquired = false;
            FTQ_RETURN_IF_ERROR(try_acquire_splitk_slot(ctx, out_tr, split_k, 32u, &sk, &acquired, stream));
            if (acquired) {
                const bool use_sk_w8 = (pairs >= split_k * 8u) &&
                                       (uint64_t(out_tr) * uint64_t(split_k) <= uint64_t(ctx->sm_count) * 4ull);
                return use_sk_w8
                    ? dispatch_gemv_h2_glu_rate<true, 8>(
                          vg, vu, is_packed, packed_swapped, out_tr, dim3(out_tr, split_k),
                          d_x, w->fmt.cols, d_gbias, d_bias, glu_op, glu_alpha, glu_limit, d_y, stream, sk.partials, sk.counters)
                    : dispatch_gemv_h2_glu_rate<true, 4>(
                          vg, vu, is_packed, packed_swapped, out_tr, dim3(out_tr, split_k),
                          d_x, w->fmt.cols, d_gbias, d_bias, glu_op, glu_alpha, glu_limit, d_y, stream, sk.partials, sk.counters);
            }
        }
    }
    if (vg.pc >= 1024u) {
        if (ctx->sm_count > 0u && out_tr <= ctx->sm_count * 2u) {
            return dispatch_gemv_h2_glu_rate<false, 16>(
                vg, vu, is_packed, packed_swapped, out_tr, dim3(out_tr),
                d_x, w->fmt.cols, d_gbias, d_bias, glu_op, glu_alpha, glu_limit, d_y, stream);
        }
        if (ctx->sm_count == 0u || out_tr <= ctx->sm_count * 6u) {
            return dispatch_gemv_h2_glu_rate<false, 8>(
                vg, vu, is_packed, packed_swapped, out_tr, dim3(out_tr),
                d_x, w->fmt.cols, d_gbias, d_bias, glu_op, glu_alpha, glu_limit, d_y, stream);
        }
    }
    return dispatch_gemv_h2_glu_rate<false, 4>(
        vg, vu, is_packed, packed_swapped, out_tr, dim3(out_tr),
        d_x, w->fmt.cols, d_gbias, d_bias, glu_op, glu_alpha, glu_limit, d_y, stream);
}

template<int H2_WARPS>
static ftq_status dispatch_moe_bias_warps(
    const ftq_cuda_moe_table *tbl, unsigned tr_dec, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    const ResolvedBias &b, float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    bool skip_missing, bool full_aligned, cudaStream_t stream) {
    const dim3 g(tr_dec, n_pairs);
    constexpr unsigned bt = unsigned(H2_WARPS) * 32u;
    if (full_aligned && tbl->uniform_lut_h2 != nullptr) {
        const bool matched = dispatch_rate_lut<Rate20>(tbl->uniform_nc, tbl->uniform_fb, tbl->uniform_lut_bits == 9u,
            [&](auto rate, auto lb) {
                constexpr int NC = decltype(rate)::nc;
                constexpr int FB = decltype(rate)::fb;
                constexpr int LB = decltype(lb)::value;
                moe_gemv_h2_bias_kernel<NC, FB, LB, true, H2_WARPS><<<g, bt, 0, stream>>>(
                    top_k, n_x_slots, tbl->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                    d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_experts.p, tbl->uniform_lut_h2,
                    d_x, x_slot_s, x_tok_s, tbl->cols, b.kind, b.ptr, b.row_stride_elems, b.tok_stride_elems,
                    d_y, y_slot_s, y_tok_s, tbl->rows, skip_missing);
            });
        if (matched) return status(cudaGetLastError());
    }
    moe_gemv_h2_bias_kernel<0, -1, 0, false, H2_WARPS><<<g, bt, 0, stream>>>(
        top_k, n_x_slots, tbl->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
        d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_experts.p, nullptr,
        d_x, x_slot_s, x_tok_s, tbl->cols, b.kind, b.ptr, b.row_stride_elems, b.tok_stride_elems,
        d_y, y_slot_s, y_tok_s, tbl->rows, skip_missing);
    return status(cudaGetLastError());
}

template<int H2_WARPS>
static ftq_status dispatch_moe_glu_warps(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl_g, const ftq_cuda_moe_table *tbl_u,
    bool is_packed, bool packed_swapped, unsigned out_tr, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    const ResolvedBias &gb, const ResolvedBias &b,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    bool skip_missing, bool full_aligned, cudaStream_t stream,
    bool allow_splitk = true) {
    const dim3 g(out_tr, n_pairs);
    constexpr unsigned bt = unsigned(H2_WARPS) * 32u;
    const bool same_uniform = full_aligned && tbl_g->uniform_fixed && tbl_u->uniform_fixed &&
                              tbl_g->uniform_lut_h2 != nullptr && tbl_u->uniform_lut_h2 != nullptr &&
                              (tbl_g->uniform_lut_h2 == tbl_u->uniform_lut_h2) &&
                              (tbl_g->uniform_nc == tbl_u->uniform_nc) &&
                              (tbl_g->uniform_fb == tbl_u->uniform_fb) &&
                              (tbl_g->uniform_lut_bits == tbl_u->uniform_lut_bits);
    if (same_uniform) {
        const size_t total_groups = size_t(out_tr) * size_t(n_pairs);
        const unsigned k_pairs = tbl_g->pc_max / 32u;
        const bool pool_ok = allow_splitk && ctx && (ctx->splitk_pool != nullptr) && (total_groups <= 512u);
        if constexpr (H2_WARPS == 4) {
            if (pool_ok && ctx->sm_count > 0u && (tbl_g->pc_max % 32u == 0u) && k_pairs >= 32u &&
                total_groups < size_t(ctx->sm_count) * 2u) {
                const unsigned want = unsigned((size_t(ctx->sm_count) * 4u + total_groups - 1u) / total_groups);
                const unsigned pool_cap = unsigned(2048u / total_groups);
                const unsigned sk_cap = (total_groups < size_t(ctx->sm_count)) ? 4u : 2u;
                const unsigned split_k = std::min<unsigned>({std::max(want, 2u), k_pairs / 8u, pool_cap, sk_cap});
                if (split_k >= 2u) {
                    SplitKScratch sk{};
                    bool acquired = false;
                    FTQ_RETURN_IF_ERROR(try_acquire_splitk_slot(
                        ctx, unsigned(total_groups), split_k, 32u, &sk, &acquired, stream));
                    if (acquired) {
                        const dim3 gsk(out_tr, n_pairs, split_k);
                        const bool matched = dispatch_rate_lut<Rate20>(tbl_g->uniform_nc, tbl_g->uniform_fb, tbl_g->uniform_lut_bits == 9u,
                            [&](auto rate, auto lb) {
                                constexpr int NC = decltype(rate)::nc;
                                constexpr int FB = decltype(rate)::fb;
                                constexpr int LB = decltype(lb)::value;
                                moe_gemv_h2_glu_kernel<NC, FB, true, LB, true, 4, true, true><<<gsk, 128u, 0, stream>>>(
                                    top_k, n_x_slots, tbl_u->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                                    d_expert_to_slot, tbl_u->d_slot_valid.p, tbl_g->d_experts.p, tbl_u->d_experts.p,
                                    tbl_g->uniform_lut_h2, tbl_g->uniform_lut_h2, is_packed, packed_swapped, out_tr,
                                    d_x, x_slot_s, x_tok_s, tbl_u->cols,
                                    gb.kind, gb.ptr, gb.row_stride_elems, gb.tok_stride_elems,
                                    b.kind, b.ptr, b.row_stride_elems, b.tok_stride_elems,
                                    glu_op, glu_alpha, glu_limit, d_y, y_slot_s, y_tok_s, skip_missing,
                                    sk.partials, sk.counters);
                            });
                        if (matched) return status(cudaGetLastError());
                    }
                }
            }
        }
        const bool matched = dispatch_rate_lut<Rate20>(tbl_g->uniform_nc, tbl_g->uniform_fb, tbl_g->uniform_lut_bits == 9u,
            [&](auto rate, auto lb) {
                constexpr int NC = decltype(rate)::nc;
                constexpr int FB = decltype(rate)::fb;
                constexpr int LB = decltype(lb)::value;
                moe_gemv_h2_glu_kernel<NC, FB, true, LB, true, H2_WARPS, true><<<g, bt, 0, stream>>>(
                    top_k, n_x_slots, tbl_u->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                    d_expert_to_slot, tbl_u->d_slot_valid.p, tbl_g->d_experts.p, tbl_u->d_experts.p,
                    tbl_g->uniform_lut_h2, tbl_u->uniform_lut_h2, is_packed, packed_swapped, out_tr,
                    d_x, x_slot_s, x_tok_s, tbl_u->cols,
                    gb.kind, gb.ptr, gb.row_stride_elems, gb.tok_stride_elems,
                    b.kind, b.ptr, b.row_stride_elems, b.tok_stride_elems,
                    glu_op, glu_alpha, glu_limit, d_y, y_slot_s, y_tok_s, skip_missing);
            });
        if (matched) return status(cudaGetLastError());
    }
    moe_gemv_h2_glu_kernel<0, -1, false, 0, false, H2_WARPS, false><<<g, bt, 0, stream>>>(
        top_k, n_x_slots, tbl_u->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
        d_expert_to_slot, tbl_u->d_slot_valid.p, tbl_g->d_experts.p, tbl_u->d_experts.p,
        nullptr, nullptr, is_packed, packed_swapped, out_tr,
        d_x, x_slot_s, x_tok_s, tbl_u->cols,
        gb.kind, gb.ptr, gb.row_stride_elems, gb.tok_stride_elems,
        b.kind, b.ptr, b.row_stride_elems, b.tok_stride_elems,
        glu_op, glu_alpha, glu_limit, d_y, y_slot_s, y_tok_s, skip_missing);
    return status(cudaGetLastError());
}

struct LinearResolved {
    const ::ftq_cuda_tensor *w_gate = nullptr;
    uint32_t out_rows = 0u;
    uint32_t row_begin = 0u;
    uint32_t row_end = 0u;
    uint32_t n_slice = 0u;
    bool is_sliced = false;
    bool has_epi = false;
    bool is_packed = false;
    bool is_swapped = false;
    bool is_ext_up = false;
    bool dual_or_packed_glu = false;
    uint32_t glu_op = FTQ_GLU_NONE;
    float glu_alpha = 0.0f;
    float glu_limit = 0.0f;
    ResolvedBias rb{};
    ResolvedBias rgb{};
    size_t x_elem_sz = sizeof(float);
    size_t y_elem_sz = sizeof(float);
    ptrdiff_t eff_x_stride_bytes = 0;
    ptrdiff_t eff_y_stride_bytes = 0;
    size_t span_x_bytes = 0u;
    size_t span_y_bytes = 0u;
    size_t span_xs_bytes = 0u;
    uint32_t i8_domain = FTQ_DOMAIN_LOGICAL;
    uint32_t selected_path = FTQ_PATH_F32;
    uint32_t extra_launches = 0u;
    size_t scratch_bytes = 0u;
};

static inline size_t align256_up(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static ftq_status validate_linear_op(
    const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
    const ftq_linear_op *op, bool check_ptrs, LinearResolved *out) {
    if (!ctx || !w || !op || !out) return FTQ_ERROR_INVALID_ARG;
    *out = LinearResolved{};
    if (w->owner_ctx != ctx || ctx->device != w->device) return FTQ_ERROR_INVALID_ARG;
    if (w->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;

    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 &&
        op->x_dtype != FTQ_DTYPE_I8 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;

    FTQ_RETURN_IF_ERROR(ftq_internal::validate_exec_and_prec_flags(op->prec_flags, op->x_dtype == FTQ_DTYPE_I8));
    const uint32_t exec_mode = FTQ_EXEC_MODE(op->prec_flags);
    const bool strict_i8 = (op->prec_flags & FTQ_PREC_STRICT_I8) != 0u;
    const bool allow_w8 = (op->prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u;
    const bool allow_fp16 = (op->prec_flags & FTQ_PREC_ALLOW_FP16) != 0u;
    if (strict_i8 && op->x_dtype != FTQ_DTYPE_I8) return FTQ_ERROR_UNSUPPORTED;

    if (op->x_domain > FTQ_DOMAIN_STORED) return FTQ_ERROR_UNSUPPORTED;
    if (op->x_dtype != FTQ_DTYPE_I8 && op->x_domain != FTQ_DOMAIN_LOGICAL) return FTQ_ERROR_UNSUPPORTED;
    if (op->x_dtype != FTQ_DTYPE_I8 && (op->act_i8 != nullptr || op->x_scales.handle != 0u)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (op->is_scattered != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (op->x_ptrs != nullptr || op->y_ptrs != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (!std::isfinite(op->beta)) return FTQ_ERROR_INVALID_ARG;
    if (op->batch > UINT32_MAX - 15u) return FTQ_ERROR_BAD_SHAPE;

    const ::ftq_cuda_tensor *w_gate = nullptr;
    uint32_t out_rows = w->fmt.rows;
    const ftq_epilogue *epi = op->epilogue;
    if (epi != nullptr) {
        FTQ_RETURN_IF_ERROR(validate_epilogue_header(epi, false));
        out->has_epi = true;
        out->glu_op = epi->glu_op;
        out->is_packed = (epi->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
        out->is_swapped = (epi->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
        out->is_ext_up = (epi->flags & FTQ_EPI_EXT_UP) != 0u;
        out->dual_or_packed_glu = (epi->glu_op != FTQ_GLU_NONE) && !out->is_ext_up;
        resolve_glu_params(epi, &out->glu_alpha, &out->glu_limit);

        if (!out->dual_or_packed_glu) {
            if (epi->w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        } else if (out->is_packed) {
            if (epi->w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
            if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
            out_rows = w->fmt.rows / 2u;
        } else {
            if (!epi->w_gate || !epi->w_gate->impl) return FTQ_ERROR_INVALID_ARG;
            w_gate = static_cast<const ::ftq_cuda_tensor *>(epi->w_gate->impl);
            if (w_gate->owner_ctx != ctx || w_gate->device != ctx->device) return FTQ_ERROR_INVALID_ARG;
            if (w_gate->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
            if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
        }
    }
    out->w_gate = w_gate;
    out->out_rows = out_rows;

    if (op->row_begin == 0u && op->row_end == 0u) {
        out->row_begin = 0u;
        out->row_end = out_rows;
    } else {
        if (op->row_begin >= op->row_end || op->row_end > out_rows) return FTQ_ERROR_BAD_SHAPE;
        out->row_begin = op->row_begin;
        out->row_end = op->row_end;
    }
    out->n_slice = out->row_end - out->row_begin;
    out->is_sliced = (out->row_begin != 0u || out->row_end != out_rows);

    const uint32_t eff_batch = op->batch ? op->batch : 1u;
    if (epi != nullptr) {
        static const float kBiasSentinel = 0.0f;
        if (out->is_ext_up) {
            const void *ext_ptr = cuda_buf_ptr<const void>(epi->external_up);
            FTQ_RETURN_IF_ERROR(validate_bias_spec(
                FTQ_BIAS_FULL, ext_ptr, epi->external_up_row_stride_bytes, 0ull,
                out->n_slice, eff_batch, 1u, 0u, false, &out->rb));
            if (epi->external_up.size != FTQ_BUF_UNSIZED && epi->external_up.size < out->rb.span_bytes) {
                return FTQ_ERROR_INVALID_ARG;
            }
        } else {
            const void *b_ptr = (epi->bias.handle != 0u)
                ? cuda_buf_ptr<const void>(epi->bias)
                : ((!check_ptrs && epi->bias_kind != FTQ_BIAS_NONE) ? static_cast<const void *>(&kBiasSentinel) : nullptr);
            FTQ_RETURN_IF_ERROR(validate_bias_spec(
                epi->bias_kind, b_ptr, epi->bias_row_stride_bytes, epi->bias_token_stride_bytes,
                out->n_slice, eff_batch, 1u, 0u, false, &out->rb));
            if (epi->bias.handle != 0u && epi->bias.size != FTQ_BUF_UNSIZED &&
                epi->bias.size < out->rb.span_bytes) {
                return FTQ_ERROR_INVALID_ARG;
            }
            const void *gb_ptr = (epi->gate_bias.handle != 0u)
                ? cuda_buf_ptr<const void>(epi->gate_bias)
                : ((!check_ptrs && epi->gate_bias_kind != FTQ_BIAS_NONE) ? static_cast<const void *>(&kBiasSentinel) : nullptr);
            FTQ_RETURN_IF_ERROR(validate_bias_spec(
                epi->gate_bias_kind, gb_ptr, epi->gate_bias_row_stride_bytes, epi->gate_bias_token_stride_bytes,
                out->n_slice, eff_batch, 1u, 0u, false, &out->rgb));
            if (epi->gate_bias.handle != 0u && epi->gate_bias.size != FTQ_BUF_UNSIZED &&
                epi->gate_bias.size < out->rgb.span_bytes) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
    }

    if (op->x_row_stride_bytes > uint64_t(PTRDIFF_MAX) ||
        op->y_row_stride_bytes > uint64_t(PTRDIFF_MAX)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    const uint64_t k_pad32_u64 = (uint64_t(w->pc) + 31ull) & ~31ull;
    if (op->x_dtype == FTQ_DTYPE_I8) {
        const ftq_act_i8_desc *act = op->act_i8;
        if (!act) return FTQ_ERROR_INVALID_ARG;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            act, act->struct_size, uint32_t(sizeof(ftq_act_i8_desc)), 4096u));
        if (act->domain > FTQ_DOMAIN_STORED || act->group_size != 0u || act->scale_kind != FTQ_SCALE_FP32) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (op->x_domain != FTQ_DOMAIN_LOGICAL && op->x_domain != act->domain) {
            return FTQ_ERROR_INVALID_ARG;
        }
        const uint32_t eff_dom = (act->domain != FTQ_DOMAIN_LOGICAL) ? act->domain : op->x_domain;
        out->i8_domain = eff_dom;
        const bool has_rot_in = (w->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
        const uint32_t domain_cols = (eff_dom == FTQ_DOMAIN_STORED) ? w->pc : w->fmt.cols;
        const uint64_t q_stride = act->q_row_stride_bytes ? act->q_row_stride_bytes
                                                          : (op->x_row_stride_bytes ? op->x_row_stride_bytes : uint64_t(domain_cols));
        if (q_stride < uint64_t(domain_cols) || q_stride > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_INVALID_ARG;
        if ((act->scale_row_stride_bytes & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
        const uint64_t xs_stride = act->scale_row_stride_bytes ? act->scale_row_stride_bytes : uint64_t(sizeof(float));
        if (xs_stride < sizeof(float) || xs_stride > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_INVALID_ARG;
        out->x_elem_sz = sizeof(int8_t);
        out->eff_x_stride_bytes = ptrdiff_t(q_stride);

        size_t span_qx = 0u, span_xs = 0u;
        if (op->batch > 0u) {
            size_t t0 = 0u;
            if (!ftq_internal::safe_mul_size(size_t(op->batch - 1u), size_t(q_stride), &t0) ||
                !ftq_internal::safe_add_size(t0, size_t(domain_cols), &span_qx) ||
                !ftq_internal::safe_mul_size(size_t(op->batch - 1u), size_t(xs_stride), &t0) ||
                !ftq_internal::safe_add_size(t0, sizeof(float), &span_xs)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
        out->span_x_bytes = span_qx;
        out->span_xs_bytes = span_xs;

        const bool domain_matched = (eff_dom == FTQ_DOMAIN_STORED) || !has_rot_in;
        const bool w8_elig = tensor_is_w8a8_eligible(w) && (k_pad32_u64 <= 1048576ull) &&
                             (!w_gate || (tensor_is_w8a8_eligible(w_gate) &&
                                          (w_gate->pc == w->pc) &&
                                          ((eff_dom != FTQ_DOMAIN_STORED || !has_rot_in) ||
                                           ((w_gate->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u))));
        if (strict_i8 && !(w8_elig && domain_matched)) return FTQ_ERROR_UNSUPPORTED;
        if (eff_dom == FTQ_DOMAIN_STORED && has_rot_in && w_gate != nullptr) {
            if ((w_gate->fmt.flags & FTQ_FLAG_ROT_IN_128) == 0u || !w->signs_in_ptr || !w_gate->signs_in_ptr) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (w->signs_in_ptr != w_gate->signs_in_ptr) {
                if (w->h_signs_in.empty() || w_gate->h_signs_in.empty() ||
                    w->h_signs_in != w_gate->h_signs_in) {
                    return FTQ_ERROR_INVALID_ARG;
                }
            }
        }
    } else if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        const ftq_act_block_i8_desc *b = op->act_block_i8;
        if (!b) return FTQ_ERROR_INVALID_ARG;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            b, b->struct_size, uint32_t(sizeof(ftq_act_block_i8_desc)), 4096u));
        if (b->block_elems == 0u || (w->fmt.cols % b->block_elems) != 0u) return FTQ_ERROR_BAD_SHAPE;
        if (b->scale_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
        if (b->block_bytes < b->block_elems + 2u ||
            b->scale_offset + 2u > b->block_bytes ||
            b->data_offset + b->block_elems > b->block_bytes ||
            ftq_internal::byte_ranges_overlap(b->scale_offset, 2u, b->data_offset, b->block_elems)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        const uint64_t n_blk = uint64_t(w->fmt.cols / b->block_elems);
        uint64_t min_xs = 0ull;
        if (!ftq_internal::safe_mul_u64(n_blk, uint64_t(b->block_bytes), &min_xs)) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : min_xs;
        if (eff_xs < min_xs || eff_xs > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_INVALID_ARG;
        out->x_elem_sz = 1u;
        out->eff_x_stride_bytes = ptrdiff_t(eff_xs);
        if (op->batch > 0u) {
            size_t t0 = 0u;
            if (!ftq_internal::safe_mul_size(size_t(op->batch - 1u), size_t(eff_xs), &t0) ||
                !ftq_internal::safe_add_size(t0, size_t(min_xs), &out->span_x_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
    } else {
        out->x_elem_sz = (op->x_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
        const uint64_t min_xs = uint64_t(w->fmt.cols) * out->x_elem_sz;
        const uint64_t eff_xs = op->x_row_stride_bytes ? op->x_row_stride_bytes : min_xs;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(
            ptrdiff_t(eff_xs), out->x_elem_sz, w->fmt.cols, eff_batch));
        out->eff_x_stride_bytes = ptrdiff_t(eff_xs);
        if (op->batch > 0u) {
            size_t t0 = 0u;
            if (!ftq_internal::safe_mul_size(size_t(op->batch - 1u), size_t(eff_xs), &t0) ||
                !ftq_internal::safe_add_size(t0, size_t(min_xs), &out->span_x_bytes)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
    }

    out->y_elem_sz = (op->y_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);
    const uint64_t min_ys = uint64_t(out->n_slice) * out->y_elem_sz;
    const uint64_t eff_ys = op->y_row_stride_bytes ? op->y_row_stride_bytes : min_ys;
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_row_stride_bytes(
        ptrdiff_t(eff_ys), out->y_elem_sz, out->n_slice, eff_batch));
    out->eff_y_stride_bytes = ptrdiff_t(eff_ys);
    if (op->batch > 0u) {
        size_t t0 = 0u;
        if (!ftq_internal::safe_mul_size(size_t(op->batch - 1u), size_t(eff_ys), &t0) ||
            !ftq_internal::safe_add_size(t0, size_t(min_ys), &out->span_y_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    /* Estimate path & scratch requirements consistently with execution. */
    const bool direct_f16 = (op->x_dtype == FTQ_DTYPE_F16 && op->y_dtype == FTQ_DTYPE_F16 &&
                             !out->has_epi && op->beta == 0.0f && !out->is_sliced);
    const bool direct_i8 = (op->x_dtype == FTQ_DTYPE_I8 && op->y_dtype == FTQ_DTYPE_F32 &&
                            !out->has_epi && op->beta == 0.0f && !out->is_sliced);
    const bool w8_batch_ok = (op->x_dtype == FTQ_DTYPE_I8) ||
                             ((exec_mode == FTQ_EXEC_DECODE) ? false
                              : ((exec_mode == FTQ_EXEC_PREFILL) ? (op->batch >= 1u) : (op->batch > 1u)));
    const bool want_w8 = allow_w8 && tensor_is_w8a8_eligible(w) && (k_pad32_u64 <= 1048576ull) && w8_batch_ok;
    const bool want_fp16 = !want_w8 && allow_fp16 && w->fp16_mma_safe &&
                           ((exec_mode == FTQ_EXEC_DECODE) ||
                            (op->batch == 1u && exec_mode != FTQ_EXEC_PREFILL) ||
                            (ctx->prop.major >= 8));
    if (out->is_packed) out->selected_path = FTQ_PATH_PACKED_GLU;
    else if (want_w8) out->selected_path = FTQ_PATH_W8A8_MMA;
    else if (want_fp16) out->selected_path = FTQ_PATH_FP16_MMA;
    else out->selected_path = FTQ_PATH_F32;

    if (op->batch > 0u) {
        size_t est_ws = 0u;
        const size_t x_tmp_b = ((op->x_dtype == FTQ_DTYPE_F16 && !direct_f16) ||
                                op->x_dtype == FTQ_DTYPE_BLOCK_I8)
            ? align256_up(size_t(op->batch) * size_t(w->fmt.cols) * sizeof(float))
            : 0u;
        est_ws += x_tmp_b;
        if (x_tmp_b > 0u) out->extra_launches += 1u;

        auto gemm_ws_for = [&](const ::ftq_cuda_tensor *wt) -> size_t {
            if (!wt) return 0u;
            size_t ws = 0u;
            const uint64_t wt_k32 = (uint64_t(wt->pc) + 31ull) & ~31ull;
            if (op->x_dtype == FTQ_DTYPE_I8) {
                const size_t rot_in_b = align256_up(size_t(op->batch) * size_t(wt->pc) * sizeof(double));
                const size_t w8_b = align256_up(size_t(op->batch) * size_t(wt_k32));
                ws += std::max(rot_in_b, w8_b) + align256_up(size_t(op->batch) * sizeof(float));
                if (wt->signs_out_ptr) ws += align256_up(size_t(op->batch) * size_t(wt->pr) * sizeof(double));
                else ws += align256_up(size_t(op->batch) * size_t(wt->fmt.rows) * sizeof(float));
                return ws;
            }
            if (exec_mode == FTQ_EXEC_DECODE) {
                /* Single-row scratch reused in stream order across m = 0..batch-1. */
                ws += align256_up(size_t(wt->pc) * sizeof(float));
                if (wt->signs_out_ptr) ws += align256_up(size_t(wt->pr) * sizeof(float));
                return ws;
            }
            if (wt->signs_in_ptr) ws += align256_up(size_t(op->batch) * size_t(wt->pc) * sizeof(float));
            if (wt->signs_out_ptr) ws += align256_up(size_t(op->batch) * size_t(wt->pr) * sizeof(double));
            const bool wt_w8 = allow_w8 && tensor_is_w8a8_eligible(wt) &&
                               (wt_k32 <= 1048576ull) &&
                               ((exec_mode == FTQ_EXEC_PREFILL) ? (op->batch >= 1u) : (op->batch > 1u));
            const bool wt_f16 = !wt_w8 && allow_fp16 && wt->fp16_mma_safe &&
                                ((op->batch == 1u && exec_mode != FTQ_EXEC_PREFILL) || (ctx->prop.major >= 8));
            if (wt_w8) {
                ws += align256_up(size_t(op->batch) * size_t(wt_k32)) +
                      align256_up(size_t(op->batch) * sizeof(float));
            } else if (wt_f16 && (exec_mode == FTQ_EXEC_PREFILL || op->batch > 1u)) {
                ws += align256_up(size_t(op->batch) * size_t(wt->pc) * sizeof(uint16_t)) +
                      2u * align256_up(size_t(op->batch) * sizeof(float));
            }
            return ws;
        };
        est_ws += gemm_ws_for(w);
        if (out->dual_or_packed_glu && !out->is_packed && w_gate != nullptr) {
            est_ws += gemm_ws_for(w_gate);
        }

        if (out->dual_or_packed_glu) {
            est_ws += align256_up(size_t(op->batch) * size_t(w->fmt.rows) * sizeof(float));
            if (!out->is_packed) {
                est_ws += align256_up(size_t(op->batch) * size_t(out_rows) * sizeof(float));
            }
            out->extra_launches += 1u;
        } else if (out->has_epi) {
            est_ws += align256_up(size_t(op->batch) * size_t(out_rows) * sizeof(float));
            out->extra_launches += 1u;
        }
        if (op->y_dtype != FTQ_DTYPE_F32 || op->beta != 0.0f || out->is_sliced) {
            if (!direct_f16) {
                est_ws += align256_up(size_t(op->batch) * size_t(out_rows) * sizeof(float));
                out->extra_launches += 1u;
            }
        }
        if ((direct_f16 || (op->x_dtype == FTQ_DTYPE_F32 && op->y_dtype == FTQ_DTYPE_F32 && !out->has_epi)) &&
            op->x.handle != 0u && op->y.handle != 0u &&
            ftq_internal::ranges_overlap(cuda_buf_ptr<const void>(op->x), out->span_x_bytes,
                                         cuda_buf_ptr<const void>(op->y), out->span_y_bytes)) {
            est_ws += align256_up(size_t(op->batch) * size_t(w->pr) * sizeof(float));
        }
        if (direct_f16 && want_fp16 && exec_mode == FTQ_EXEC_AUTO && op->batch == 1u) {
            est_ws = std::max(est_ws, gemv_splitk_bytes(ctx, w->fmt));
        }
        if (direct_f16 && want_fp16 && exec_mode != FTQ_EXEC_DECODE &&
            out->eff_x_stride_bytes == ptrdiff_t(w->fmt.cols * sizeof(uint16_t)) &&
            out->eff_y_stride_bytes == ptrdiff_t(w->fmt.rows * sizeof(uint16_t))) {
            const auto plain = plain_f16_splits(ctx->prop.major, ctx->prop.minor, ctx->sm_count,
                                                 ctx->prop.l2CacheSize, w->fmt, op->batch);
            const auto splits = dual_fwht_splits(ctx->prop.major, ctx->prop.minor, ctx->sm_count,
                                                  ctx->prop.l2CacheSize, w->fmt, op->batch);
            if (plain && op->batch > 1u) {
                est_ws = std::max(est_ws, splitk_partial_bytes(op->batch, plain, w->fmt.rows) +
                                           size_t(op->batch) * w->pc * sizeof(uint16_t));
            } else if (splits > 0u) {
                const size_t split_ws = splitk_partial_bytes(op->batch, splits, w->fmt.rows) +
                    align256_up(size_t(op->batch) * w->pc * sizeof(uint16_t)) +
                    align256_up(size_t(op->batch) * 2u * sizeof(float));
                est_ws = std::max(est_ws, split_ws);
            }
        }
        (void)direct_i8;
        out->scratch_bytes = est_ws;
    }
    return FTQ_OK;
}

/* ---------- Fused Dense Prefill GLU Kernels (W8A8 & FP16 MMA, packed or dual) ---------- */

template<int NC_STATIC, int FB_STATIC, int N_CHUNKS>
__global__ void __launch_bounds__(256, 2) gemm_w8a8_glu_bn128(
    Weights wg, Weights wu, bool is_packed, bool is_swapped, unsigned out_rows, uint32_t batch,
    const int8_t *q_x, size_t qx_row_stride_bytes, const float *x_scales,
    uint32_t bias_kind, const float *d_bias, ptrdiff_t bias_row_s,
    uint32_t gbias_kind, const float *d_gbias, ptrdiff_t gbias_row_s,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *d_y, ptrdiff_t ld_y) {
    static_assert(N_CHUNKS == 4 || N_CHUNKS == 8, "N_CHUNKS must be 4 or 8");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    __shared__ FineI8Storage<FB_STATIC> fi_g;
    __shared__ FineI8Storage<FB_STATIC> fi_u;
    __shared__ uint32_t sm_b[2][BM][17];
    static_assert(sizeof(lut_signed) + sizeof(fi_g) + sizeof(fi_u) + sizeof(sm_b) <= 48u * 1024u,
                  "gemm_w8a8_glu_bn128 shared memory exceeds 48 KB");

    load_lut_i8_signed_smem<gemv_threads>(lut_signed, wu);

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned tr = blockIdx.x * WARPS + warp;
    const unsigned out_tr = (out_rows + 15u) >> 4u;
    const bool active_n = (tr < out_tr);
    const unsigned tr_g = (is_packed && is_swapped) ? (tr + out_tr) : tr;
    const unsigned tr_u = (is_packed && !is_swapped) ? (tr + out_tr) : tr;
    const size_t row_off_g = size_t(tr_g) * wg.tile_row_pitch_bytes;
    const size_t row_off_u = size_t(tr_u) * wu.tile_row_pitch_bytes;
    constexpr unsigned tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
    const unsigned fb = unsigned(FB_STATIC);
    const int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
    const int hs_g = fb ? __float2int_rn(wg.fixed.fine_delta * 32.0f) : 0;
    const int hs_u = fb ? __float2int_rn(wu.fixed.fine_delta * 32.0f) : 0;
    const int fine_base_g = -lf_m1 * hs_g, fine_step_g = 2 * hs_g;
    const int fine_base_u = -lf_m1 * hs_u, fine_step_u = 2 * hs_u;
    init_fine_i8_lut(fi_g, fb, fine_base_g, fine_step_g);
    init_fine_i8_lut(fi_u, fb, fine_base_u, fine_step_u);
    __syncthreads();

    const unsigned row0 = tr * 16u + gid;
    const unsigned row1 = row0 + 8u;
    const float wg0 = (active_n && row0 < out_rows) ? wg.scales[tr_g * 16u + gid] : 0.0f;
    const float wg1 = (active_n && row1 < out_rows) ? wg.scales[tr_g * 16u + gid + 8u] : 0.0f;
    const float wu0 = (active_n && row0 < out_rows) ? wu.scales[tr_u * 16u + gid] : 0.0f;
    const float wu1 = (active_n && row1 < out_rows) ? wu.scales[tr_u * 16u + gid + 8u] : 0.0f;

    const unsigned b_row0 = tid >> 2, b_q4 = tid & 3u;
    auto load_b = [&](unsigned stage, uint64_t m0, unsigned k0) {
        #pragma unroll
        for (unsigned r_off = 0u; r_off < BM; r_off += 64u) {
            const unsigned b_row = b_row0 + r_off;
            if (b_row < BM) {
                const uint64_t m_tok = m0 + b_row;
                uint4 bv = make_uint4(0u, 0u, 0u, 0u);
                if (m_tok < uint64_t(batch)) {
                    bv = *reinterpret_cast<const uint4 *>(
                        q_x + size_t(m_tok) * qx_row_stride_bytes + k0 + b_q4 * 16u);
                }
                sm_b[stage][b_row][b_q4 * 4u + 0u] = bv.x;
                sm_b[stage][b_row][b_q4 * 4u + 1u] = bv.y;
                sm_b[stage][b_row][b_q4 * 4u + 2u] = bv.z;
                sm_b[stage][b_row][b_q4 * 4u + 3u] = bv.w;
            }
        }
    };

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        __syncthreads();
        int32_t cg[N_CHUNKS][4];
        int32_t cu[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            cg[ch][0] = 0; cg[ch][1] = 0; cg[ch][2] = 0; cg[ch][3] = 0;
            cu[ch][0] = 0; cu[ch][1] = 0; cu[ch][2] = 0; cu[ch][3] = 0;
        }
        unsigned cur = 0u;
        load_b(0u, m0, 0u);
        __syncthreads();

        for (unsigned k0 = 0u; k0 < wu.pc; k0 += 64u) {
            const unsigned next = cur ^ 1u;
            if (k0 + 64u < wu.pc) load_b(next, m0, k0 + 64u);
            if (active_n) {
                const unsigned tc_beg = k0 >> 4;
                #pragma unroll
                for (unsigned k_sub = 0u; k_sub < 4u; k_sub += 2u) {
                    const unsigned tc2 = tc_beg + k_sub;
                    const unsigned b_off = (k_sub << 2) + t;
                    {
                        const uint32_t *wg_ptr = reinterpret_cast<const uint32_t *>(wg.payload + row_off_g + size_t(tc2) * tile_bytes);
                        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        decode_w8_tile_pair_2x<NC_STATIC, FB_STATIC>(
                            wg_ptr, lut_signed, fi_g, fb, wg.lut_shift, wg.lut_mask,
                            fine_base_g, fine_step_g, lane, gid, t, a0, a1, a2, a3);
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k32_s8_s32(cg[ch][0], cg[ch][1], cg[ch][2], cg[ch][3],
                                                a0, a1, a2, a3,
                                                sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                        }
                    }
                    {
                        const uint32_t *wu_ptr = reinterpret_cast<const uint32_t *>(wu.payload + row_off_u + size_t(tc2) * tile_bytes);
                        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        decode_w8_tile_pair_2x<NC_STATIC, FB_STATIC>(
                            wu_ptr, lut_signed, fi_u, fb, wu.lut_shift, wu.lut_mask,
                            fine_base_u, fine_step_u, lane, gid, t, a0, a1, a2, a3);
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k32_s8_s32(cu[ch][0], cu[ch][1], cu[ch][2], cu[ch][3],
                                                a0, a1, a2, a3,
                                                sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                        }
                    }
                }
            }
            if (k0 + 64u < wu.pc) {
                __syncthreads();
                cur = next;
            }
        }
        if (active_n) {
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const uint64_t m_even = m0 + uint64_t(ch) * 8u + 2u * t;
                const uint64_t m_odd  = m_even + 1u;
                if (m_even < uint64_t(batch)) {
                    const float sx = x_scales[m_even];
                    if (row0 < out_rows) {
                        const float vg = add_ieee(scale_w8a8_acc(float(cg[ch][0]), wg0, sx),
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_even), row0));
                        const float vu = add_ieee(scale_w8a8_acc(float(cu[ch][0]), wu0, sx),
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_even), row0));
                        d_y[ptrdiff_t(m_even) * ld_y + row0] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                    if (row1 < out_rows) {
                        const float vg = add_ieee(scale_w8a8_acc(float(cg[ch][2]), wg1, sx),
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_even), row1));
                        const float vu = add_ieee(scale_w8a8_acc(float(cu[ch][2]), wu1, sx),
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_even), row1));
                        d_y[ptrdiff_t(m_even) * ld_y + row1] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                }
                if (m_odd < uint64_t(batch)) {
                    const float sx = x_scales[m_odd];
                    if (row0 < out_rows) {
                        const float vg = add_ieee(scale_w8a8_acc(float(cg[ch][1]), wg0, sx),
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_odd), row0));
                        const float vu = add_ieee(scale_w8a8_acc(float(cu[ch][1]), wu0, sx),
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_odd), row0));
                        d_y[ptrdiff_t(m_odd) * ld_y + row0] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                    if (row1 < out_rows) {
                        const float vg = add_ieee(scale_w8a8_acc(float(cg[ch][3]), wg1, sx),
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_odd), row1));
                        const float vu = add_ieee(scale_w8a8_acc(float(cu[ch][3]), wu1, sx),
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_odd), row1));
                        d_y[ptrdiff_t(m_odd) * ld_y + row1] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                }
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC, int N_CHUNKS>
__global__ void __launch_bounds__(256, 2) gemm_f16_glu_bn128(
    Weights wg, Weights wu, bool is_packed, bool is_swapped, unsigned out_rows, uint32_t batch,
    const uint16_t *x, ptrdiff_t ld_x, const float *x_scales,
    uint32_t bias_kind, const float *d_bias, ptrdiff_t bias_row_s,
    uint32_t gbias_kind, const float *d_gbias, ptrdiff_t gbias_row_s,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *d_y, ptrdiff_t ld_y) {
    static_assert(N_CHUNKS == 4 || N_CHUNKS == 8, "N_CHUNKS must be 4 or 8");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    using FineH2Sm = typename std::conditional<(FB_STATIC >= 1 && FB_STATIC <= 3), FineStorageH2<FB_STATIC>, FineStorageH2<0>>::type;
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ FineH2Sm fs_g;
    __shared__ FineH2Sm fs_u;
    __shared__ uint32_t sm_b[2][BM][33];
    static_assert(sizeof(lut_sm) + sizeof(fs_g) + sizeof(fs_u) + sizeof(sm_b) <= 48u * 1024u,
                  "gemm_f16_glu_bn128 shared memory exceeds 48 KB");

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned tr = blockIdx.x * WARPS + warp;
    const unsigned out_tr = (out_rows + 15u) >> 4u;
    const bool active_n = (tr < out_tr);
    const unsigned tr_g = (is_packed && is_swapped) ? (tr + out_tr) : tr;
    const unsigned tr_u = (is_packed && !is_swapped) ? (tr + out_tr) : tr;
    const size_t row_off_g = size_t(tr_g) * wg.tile_row_pitch_bytes;
    const size_t row_off_u = size_t(tr_u) * wu.tile_row_pitch_bytes;
    constexpr unsigned tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
    const unsigned fb = unsigned(FB_STATIC);
    const float fine_delta_g = wg.fixed.fine_delta;
    const float fine_delta_u = wu.fixed.fine_delta;
    const float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
    const unsigned row0 = tr * 16u + gid;
    const unsigned row1 = row0 + 8u;
    const float wg0 = (active_n && row0 < out_rows) ? wg.scales[tr_g * 16u + gid] : 0.0f;
    const float wg1 = (active_n && row1 < out_rows) ? wg.scales[tr_g * 16u + gid + 8u] : 0.0f;
    const float wu0 = (active_n && row0 < out_rows) ? wu.scales[tr_u * 16u + gid] : 0.0f;
    const float wu1 = (active_n && row1 < out_rows) ? wu.scales[tr_u * 16u + gid + 8u] : 0.0f;
    const __half2 delta_h2_g = __float2half2_rn(fine_delta_g);
    const __half2 bias_h2_g = __float2half2_rn(-fine_delta_g * half_range);
    const __half2 delta_h2_u = __float2half2_rn(fine_delta_u);
    const __half2 bias_h2_u = __float2half2_rn(-fine_delta_u * half_range);

    if constexpr (FB_STATIC >= 1 && FB_STATIC <= 3) {
        init_fine_tables_h2(fs_g.ft, fb, tid, fine_delta_g);
        init_fine_tables_h2(fs_u.ft, fb, tid, fine_delta_u);
    }
    load_lut_h2_smem<gemv_threads>(lut_sm, wu);

    const unsigned b_row = tid >> 2, b_seg = tid & 3u;
    auto load_b = [&](unsigned stage, uint64_t m0, unsigned k0) {
        if (b_row < BM) {
            const uint64_t m_tok = m0 + b_row;
            uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
            if (m_tok < uint64_t(batch)) {
                const uint16_t *xp = x + ptrdiff_t(m_tok) * ld_x + k0 + b_seg * 16u;
                bv0 = *reinterpret_cast<const uint4 *>(xp);
                bv1 = *reinterpret_cast<const uint4 *>(xp + 8u);
            }
            sm_b[stage][b_row][b_seg * 8u + 0u] = bv0.x;
            sm_b[stage][b_row][b_seg * 8u + 1u] = bv0.y;
            sm_b[stage][b_row][b_seg * 8u + 2u] = bv0.z;
            sm_b[stage][b_row][b_seg * 8u + 3u] = bv0.w;
            sm_b[stage][b_row][b_seg * 8u + 4u] = bv1.x;
            sm_b[stage][b_row][b_seg * 8u + 5u] = bv1.y;
            sm_b[stage][b_row][b_seg * 8u + 6u] = bv1.z;
            sm_b[stage][b_row][b_seg * 8u + 7u] = bv1.w;
        }
    };

    auto dec_a = [&](const FineH2Sm &fs, unsigned s, FineRowWords fr, unsigned idx,
                     __half2 dh2, __half2 bh2, unsigned lshift, unsigned lmask) -> uint32_t {
        if constexpr (FB_STATIC >= 1 && FB_STATIC <= 3) {
            return decode_mma_a_pair_h2_lut<FB_STATIC>(lut_sm, fs, s, fr, fb, idx, lshift, lmask, dh2, bh2);
        } else {
            return decode_mma_a_pair_h2_fast<FB_STATIC>(lut_sm, s, fr, fb, idx, lshift, lmask, dh2, bh2);
        }
    };

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        __syncthreads();
        float cg[N_CHUNKS][4];
        float cu[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            cg[ch][0] = 0.0f; cg[ch][1] = 0.0f; cg[ch][2] = 0.0f; cg[ch][3] = 0.0f;
            cu[ch][0] = 0.0f; cu[ch][1] = 0.0f; cu[ch][2] = 0.0f; cu[ch][3] = 0.0f;
        }
        unsigned cur = 0u;
        load_b(0u, m0, 0u);
        __syncthreads();

        for (unsigned k0 = 0u; k0 < wu.pc; k0 += 64u) {
            const unsigned next = cur ^ 1u;
            if (k0 + 64u < wu.pc) load_b(next, m0, k0 + 64u);
            if (active_n) {
                const unsigned tc_beg = k0 >> 4;
                #pragma unroll
                for (unsigned k_sub = 0u; k_sub < 4u; ++k_sub) {
                    const unsigned tc = tc_beg + k_sub;
                    const unsigned b_off = k_sub * 8u + t;
                    {
                        const uint32_t *words = reinterpret_cast<const uint32_t *>(wg.payload + row_off_g + size_t(tc) * tile_bytes);
                        uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
                        FineRowWords fr0{}, fr1{};
                        if constexpr (FB_STATIC != 0) {
                            FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
                            fr0 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid);
                            fr1 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid + 8u);
                        }
                        unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + t);
                        unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + t);
                        unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + (t + 4u));
                        unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + (t + 4u));
                        uint32_t a0 = dec_a(fs_g, s0, fr0, t,      delta_h2_g, bias_h2_g, wg.lut_shift, wg.lut_mask);
                        uint32_t a1 = dec_a(fs_g, s1, fr1, t,      delta_h2_g, bias_h2_g, wg.lut_shift, wg.lut_mask);
                        uint32_t a2 = dec_a(fs_g, s2, fr0, t + 4u, delta_h2_g, bias_h2_g, wg.lut_shift, wg.lut_mask);
                        uint32_t a3 = dec_a(fs_g, s3, fr1, t + 4u, delta_h2_g, bias_h2_g, wg.lut_shift, wg.lut_mask);
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k16_f16_f32(cg[ch][0], cg[ch][1], cg[ch][2], cg[ch][3],
                                                 a0, a1, a2, a3,
                                                 sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                        }
                    }
                    {
                        const uint32_t *words = reinterpret_cast<const uint32_t *>(wu.payload + row_off_u + size_t(tc) * tile_bytes);
                        uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
                        FineRowWords fr0{}, fr1{};
                        if constexpr (FB_STATIC != 0) {
                            FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
                            fr0 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid);
                            fr1 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid + 8u);
                        }
                        unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + t);
                        unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + t);
                        unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + (t + 4u));
                        unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + (t + 4u));
                        uint32_t a0 = dec_a(fs_u, s0, fr0, t,      delta_h2_u, bias_h2_u, wu.lut_shift, wu.lut_mask);
                        uint32_t a1 = dec_a(fs_u, s1, fr1, t,      delta_h2_u, bias_h2_u, wu.lut_shift, wu.lut_mask);
                        uint32_t a2 = dec_a(fs_u, s2, fr0, t + 4u, delta_h2_u, bias_h2_u, wu.lut_shift, wu.lut_mask);
                        uint32_t a3 = dec_a(fs_u, s3, fr1, t + 4u, delta_h2_u, bias_h2_u, wu.lut_shift, wu.lut_mask);
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k16_f16_f32(cu[ch][0], cu[ch][1], cu[ch][2], cu[ch][3],
                                                 a0, a1, a2, a3,
                                                 sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                        }
                    }
                }
            }
            if (k0 + 64u < wu.pc) {
                __syncthreads();
                cur = next;
            }
        }
        if (active_n) {
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const uint64_t m_even = m0 + uint64_t(ch) * 8u + 2u * t;
                const uint64_t m_odd  = m_even + 1u;
                if (m_even < uint64_t(batch)) {
                    const float sx = x_scales[m_even];
                    if (row0 < out_rows) {
                        const float vg = add_ieee(cg[ch][0] * wg0 * sx,
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_even), row0));
                        const float vu = add_ieee(cu[ch][0] * wu0 * sx,
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_even), row0));
                        d_y[ptrdiff_t(m_even) * ld_y + row0] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                    if (row1 < out_rows) {
                        const float vg = add_ieee(cg[ch][2] * wg1 * sx,
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_even), row1));
                        const float vu = add_ieee(cu[ch][2] * wu1 * sx,
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_even), row1));
                        d_y[ptrdiff_t(m_even) * ld_y + row1] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                }
                if (m_odd < uint64_t(batch)) {
                    const float sx = x_scales[m_odd];
                    if (row0 < out_rows) {
                        const float vg = add_ieee(cg[ch][1] * wg0 * sx,
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_odd), row0));
                        const float vu = add_ieee(cu[ch][1] * wu0 * sx,
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_odd), row0));
                        d_y[ptrdiff_t(m_odd) * ld_y + row0] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                    if (row1 < out_rows) {
                        const float vg = add_ieee(cg[ch][3] * wg1 * sx,
                                                  load_dense_bias(d_gbias, gbias_kind, gbias_row_s, uint32_t(m_odd), row1));
                        const float vu = add_ieee(cu[ch][3] * wu1 * sx,
                                                  load_dense_bias(d_bias, bias_kind, bias_row_s, uint32_t(m_odd), row1));
                        d_y[ptrdiff_t(m_odd) * ld_y + row1] = apply_glu_f32(glu_op, vg, vu, glu_alpha, glu_limit);
                    }
                }
            }
        }
    }
}

static bool try_launch_gemm_w8a8_glu_bn128(
    const Weights &wg, const Weights &wu, bool is_packed, bool is_swapped,
    unsigned out_rows, uint32_t batch, unsigned sm_count,
    const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, const ResolvedBias &rb, const ResolvedBias &rgb,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *d_y, ptrdiff_t ld_y, cudaStream_t stream, ftq_status *out_status) {
    const uint64_t n_ctas = (uint64_t(out_rows) + 127ull) / 128ull;
    const uint64_t m_ctas_64 = (uint64_t(batch) + 63ull) / 64ull;
    const bool use_bm64 = (batch > 32u) &&
                          ((batch >= 128u) || (n_ctas * m_ctas_64 * 3ull >= uint64_t(sm_count) * 2ull));
    const unsigned bm = use_bm64 ? 64u : 32u;
    const uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + bm - 1u) / bm);
    const dim3 g((out_rows + 127u) / 128u, unsigned(gy));
    return dispatch_rate<Rate20>(wu.fixed.nc, wu.fixed.fine_bits, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        if (use_bm64) {
            gemm_w8a8_glu_bn128<NC, FB, 8><<<g, gemv_threads, 0, stream>>>(
                wg, wu, is_packed, is_swapped, out_rows, batch, q_x, qx_row_stride_bytes, x_scales,
                rb.kind, rb.ptr, rb.row_stride_elems, rgb.kind, rgb.ptr, rgb.row_stride_elems,
                glu_op, glu_alpha, glu_limit, d_y, ld_y);
        } else {
            gemm_w8a8_glu_bn128<NC, FB, 4><<<g, gemv_threads, 0, stream>>>(
                wg, wu, is_packed, is_swapped, out_rows, batch, q_x, qx_row_stride_bytes, x_scales,
                rb.kind, rb.ptr, rb.row_stride_elems, rgb.kind, rgb.ptr, rgb.row_stride_elems,
                glu_op, glu_alpha, glu_limit, d_y, ld_y);
        }
        *out_status = status(cudaGetLastError());
    });
}

static bool try_launch_gemm_f16_glu_bn128(
    const Weights &wg, const Weights &wu, bool is_packed, bool is_swapped,
    unsigned out_rows, uint32_t batch, unsigned sm_count,
    const uint16_t *x16, ptrdiff_t ld_x,
    const float *x_scales, const ResolvedBias &rb, const ResolvedBias &rgb,
    uint32_t glu_op, float glu_alpha, float glu_limit,
    float *d_y, ptrdiff_t ld_y, cudaStream_t stream, ftq_status *out_status) {
    const uint64_t n_ctas = (uint64_t(out_rows) + 127ull) / 128ull;
    const uint64_t m_ctas_64 = (uint64_t(batch) + 63ull) / 64ull;
    const bool use_bm64 = (batch > 32u) &&
                          ((batch >= 128u) || (n_ctas * m_ctas_64 * 3ull >= uint64_t(sm_count) * 2ull));
    const unsigned bm = use_bm64 ? 64u : 32u;
    const uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + bm - 1u) / bm);
    const dim3 g((out_rows + 127u) / 128u, unsigned(gy));
    return dispatch_rate<Rate20>(wu.fixed.nc, wu.fixed.fine_bits, [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        if (use_bm64) {
            gemm_f16_glu_bn128<NC, FB, 8><<<g, gemv_threads, 0, stream>>>(
                wg, wu, is_packed, is_swapped, out_rows, batch, x16, ld_x, x_scales,
                rb.kind, rb.ptr, rb.row_stride_elems, rgb.kind, rgb.ptr, rgb.row_stride_elems,
                glu_op, glu_alpha, glu_limit, d_y, ld_y);
        } else {
            gemm_f16_glu_bn128<NC, FB, 4><<<g, gemv_threads, 0, stream>>>(
                wg, wu, is_packed, is_swapped, out_rows, batch, x16, ld_x, x_scales,
                rb.kind, rb.ptr, rb.row_stride_elems, rgb.kind, rgb.ptr, rgb.row_stride_elems,
                glu_op, glu_alpha, glu_limit, d_y, ld_y);
        }
        *out_status = status(cudaGetLastError());
    });
}

static bool rate_in_rate20(unsigned nc, unsigned fb) {
    return dispatch_rate<Rate20>(nc, fb, [](auto) {});
}

static inline bool dense_glu_fused_pair_ok(
    const ::ftq_cuda_tensor *w, const ::ftq_cuda_tensor *w_gate,
    bool is_packed, uint32_t out_rows) {
    if (w->rates.p != nullptr || (w->pc % 64u) != 0u || w->pc > 65536u || w->signs_out_ptr != nullptr) {
        return false;
    }
    if (!rate_in_rate20(w->fixed.nc, w->fixed.fine_bits)) return false;
    if (is_packed) {
        return (out_rows % 16u) == 0u;
    }
    if (!w_gate || w_gate->rates.p != nullptr || w_gate->pc != w->pc || w_gate->signs_out_ptr != nullptr) {
        return false;
    }
    if (w_gate->fixed.nc != w->fixed.nc || w_gate->fixed.fine_bits != w->fixed.fine_bits) {
        return false;
    }
    if (w_gate->lut_mask != w->lut_mask || w_gate->lut_shift != w->lut_shift ||
        w_gate->lut_h2_ptr != w->lut_h2_ptr || w_gate->lut_i8_u16_ptr != w->lut_i8_u16_ptr) {
        return false;
    }
    const bool r_u = (w->signs_in_ptr != nullptr);
    const bool r_g = (w_gate->signs_in_ptr != nullptr);
    if (r_u != r_g) return false;
    if (r_u && w->signs_in_ptr != w_gate->signs_in_ptr &&
        (w->h_signs_in.empty() || w_gate->h_signs_in.empty() || w->h_signs_in != w_gate->h_signs_in)) {
        return false;
    }
    return true;
}


} // namespace

namespace ftq_cuda_internal {

ftq_status cuda_gemm_f32_device_with_epilogue(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w, const ::ftq_cuda_tensor *w_gate,
    uint32_t batch, const float *d_x, ptrdiff_t x_row_stride_bytes,
    float *d_y, ptrdiff_t y_row_stride_bytes, uint32_t prec_flags,
    const ftq_epilogue *epilogue, cudaStream_t stream, CudaScratchArena *arena) {
    if (epilogue == nullptr) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        return cuda_gemm_f32_device(
            ctx, w, batch, d_x, x_row_stride_bytes, d_y, y_row_stride_bytes, prec_flags, stream, arena);
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if (w->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_exec_and_prec_flags(prec_flags, false));
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    FTQ_RETURN_IF_ERROR(validate_epilogue_header(epilogue, false));

    const bool is_packed = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
    const bool is_ext_up = (epilogue->flags & FTQ_EPI_EXT_UP) != 0u;
    const bool dual_or_packed_glu = (epilogue->glu_op != FTQ_GLU_NONE) && !is_ext_up;
    float glu_alpha = 0.0f, glu_limit = 0.0f;
    resolve_glu_params(epilogue, &glu_alpha, &glu_limit);

    uint32_t out_rows = w->fmt.rows;
    if (!dual_or_packed_glu) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
    } else if (is_packed) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = w->fmt.rows / 2u;
    } else {
        if (w_gate == nullptr || w_gate->device != ctx->device) return FTQ_ERROR_INVALID_ARG;
        if (w_gate->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }

    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_ERROR_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols) : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(out_rows) : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(out_rows)) return FTQ_ERROR_INVALID_ARG;
    if (batch > UINT32_MAX - 15u) return FTQ_ERROR_BAD_SHAPE;

    ResolvedBias rb{}, rgb{};
    const uint32_t eff_b = batch ? batch : 1u;
    if (is_ext_up) {
        const void *ext_ptr = cuda_buf_ptr<const void>(epilogue->external_up);
        FTQ_RETURN_IF_ERROR(validate_bias_spec(
            FTQ_BIAS_FULL, ext_ptr, epilogue->external_up_row_stride_bytes, 0ull,
            out_rows, eff_b, 1u, 0u, false, &rb));
        if (epilogue->external_up.size != FTQ_BUF_UNSIZED && epilogue->external_up.size < rb.span_bytes) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else {
        const void *b_ptr = cuda_buf_ptr<const void>(epilogue->bias);
        const void *gb_ptr = cuda_buf_ptr<const void>(epilogue->gate_bias);
        FTQ_RETURN_IF_ERROR(validate_bias_spec(
            epilogue->bias_kind, b_ptr, epilogue->bias_row_stride_bytes, epilogue->bias_token_stride_bytes,
            out_rows, eff_b, 1u, 0u, false, &rb));
        if (epilogue->bias.handle != 0u && epilogue->bias.size != FTQ_BUF_UNSIZED &&
            epilogue->bias.size < rb.span_bytes) {
            return FTQ_ERROR_INVALID_ARG;
        }
        FTQ_RETURN_IF_ERROR(validate_bias_spec(
            epilogue->gate_bias_kind, gb_ptr, epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
            out_rows, eff_b, 1u, 0u, false, &rgb));
        if (epilogue->gate_bias.handle != 0u && epilogue->gate_bias.size != FTQ_BUF_UNSIZED &&
            epilogue->gate_bias.size < rgb.span_bytes) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }

    if (batch == 0u) return FTQ_OK;
    if (!d_x || !d_y) return FTQ_ERROR_INVALID_ARG;

    size_t span_x_elems = 0u, span_y_elems = 0u;
    if (!ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_x), &span_x_elems) ||
        span_x_elems > SIZE_MAX - size_t(w->fmt.cols) ||
        !ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_y), &span_y_elems) ||
        span_y_elems > SIZE_MAX - size_t(out_rows)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    span_x_elems += size_t(w->fmt.cols);
    span_y_elems += size_t(out_rows);
    if (span_x_elems > UINT64_MAX / sizeof(float) || span_y_elems > UINT64_MAX / sizeof(float)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t span_x_b = uint64_t(span_x_elems) * sizeof(float);
    const uint64_t span_y_b = uint64_t(span_y_elems) * sizeof(float);
    const uint64_t eff_y_stride_b = uint64_t(ld_y) * sizeof(float);
    FTQ_RETURN_IF_ERROR(check_bias_y_aliasing(
        rb, rgb, is_ext_up ? FTQ_GLU_NONE : epilogue->glu_op, d_y, span_y_b, eff_y_stride_b, 0ull, false));

    if (!dual_or_packed_glu && !is_ext_up && rb.kind == FTQ_BIAS_NONE) {
        return cuda_gemm_f32_device(
            ctx, w, batch, d_x, x_row_stride_bytes, d_y, y_row_stride_bytes, prec_flags, stream, arena);
    }

    const bool allow_h2_fast = ((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u);
    const bool xy_overlap = ftq_internal::ranges_overlap(d_x, span_x_b, d_y, span_y_b);
    const bool w_unrot = !w->signs_in_ptr && !w->signs_out_ptr && w->fp16_mma_safe;
    const bool wg_unrot = (w_gate == nullptr) || (!w_gate->signs_in_ptr && !w_gate->signs_out_ptr && w_gate->fp16_mma_safe);

    /* Fast Path A: batch == 1 in AUTO, ALLOW_FP16, bias (incl. exact in-place residual) or external-up GLU, unrotated, no x/y overlap */
    if (exec_mode == FTQ_EXEC_AUTO && allow_h2_fast && batch == 1u && !dual_or_packed_glu && w_unrot && !xy_overlap) {
        return launch_dense_gemv_bias(
            ctx, w, d_x, rb.ptr,
            is_ext_up ? epilogue->glu_op : FTQ_GLU_NONE, glu_alpha, glu_limit,
            d_y, stream);
    }

    /* Fast Path B: batch == 1 in AUTO, ALLOW_FP16, dual/packed GLU, unrotated, out_rows % 16 == 0, no x/y overlap */
    if (exec_mode == FTQ_EXEC_AUTO && allow_h2_fast && batch == 1u && dual_or_packed_glu && w_unrot && wg_unrot && !xy_overlap &&
        (out_rows % 16u == 0u)) {
        return launch_dense_gemv_glu(
            ctx, w, w_gate, is_packed, is_swapped, out_rows, d_x, rgb.ptr, rb.ptr,
            epilogue->glu_op, glu_alpha, glu_limit, d_y, stream);
    }

    CudaScratchArena local_arena(ctx, nullptr, stream);
    CudaScratchArena *eff_arena = arena ? arena : &local_arena;

    if (exec_mode == FTQ_EXEC_DECODE && allow_h2_fast && w_unrot &&
        (!dual_or_packed_glu || (wg_unrot && (out_rows % 16u == 0u)))) {
        const bool any_x_unaligned = ((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
                                     (batch > 1u && ((size_t(ld_x) * sizeof(float)) & 15u) != 0u);
        size_t y_stage_b = 0u, x_align_b = 0u, total_b = 0u;
        if (xy_overlap) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(out_rows), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb)) return FTQ_ERROR_BAD_SHAPE;
            y_stage_b = align256_up(yb);
        }
        if (any_x_unaligned) {
            x_align_b = align256_up(size_t(w->fmt.cols) * sizeof(float));
        }
        if (!ftq_internal::safe_add_size(y_stage_b, x_align_b, &total_b)) return FTQ_ERROR_BAD_SHAPE;
        void *tmp_raw = nullptr;
        if (total_b > 0u) FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_b, &tmp_raw));
        uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
        float *y_stage = y_stage_b ? reinterpret_cast<float *>(cur) : nullptr; cur += y_stage_b;
        float *x_align_1 = x_align_b ? reinterpret_cast<float *>(cur) : nullptr;

        for (uint32_t m = 0u; m < batch; ++m) {
            const float *x_m = d_x + ptrdiff_t(m) * ld_x;
            if ((reinterpret_cast<uintptr_t>(x_m) & 15u) != 0u) {
                FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                    x_m, ptrdiff_t(w->fmt.cols), x_align_1, ptrdiff_t(w->fmt.cols), 1u, w->fmt.cols, stream));
                x_m = x_align_1;
            }
            float *y_m = xy_overlap ? (y_stage + size_t(m) * size_t(out_rows))
                                    : (d_y + ptrdiff_t(m) * ld_y);
            const float *b_m = (rb.kind == FTQ_BIAS_FULL)
                ? (rb.ptr + size_t(m) * size_t(rb.row_stride_elems))
                : rb.ptr;
            if (!dual_or_packed_glu) {
                FTQ_RETURN_IF_ERROR(launch_dense_gemv_bias(
                    ctx, w, x_m, b_m,
                    is_ext_up ? epilogue->glu_op : FTQ_GLU_NONE, glu_alpha, glu_limit,
                    y_m, stream, /*allow_splitk=*/false));
            } else {
                const float *gb_m = (rgb.kind == FTQ_BIAS_FULL)
                    ? (rgb.ptr + size_t(m) * size_t(rgb.row_stride_elems))
                    : rgb.ptr;
                FTQ_RETURN_IF_ERROR(launch_dense_gemv_glu(
                    ctx, w, w_gate, is_packed, is_swapped, out_rows, x_m, gb_m, b_m,
                    epilogue->glu_op, glu_alpha, glu_limit, y_m, stream, /*allow_splitk=*/false));
            }
        }
        if (xy_overlap) {
            return launch_copy_2d_f32(y_stage, ptrdiff_t(out_rows), d_y, ld_y, batch, out_rows, stream);
        }
        return FTQ_OK;
    }

    /* Fused Dense Prefill GLU Fast Path (W8A8 / FP16 MMA, packed or dual) */
    if (dual_or_packed_glu && exec_mode != FTQ_EXEC_DECODE &&
        (batch > 1u || exec_mode == FTQ_EXEC_PREFILL) && !xy_overlap &&
        dense_glu_fused_pair_ok(w, w_gate, is_packed, out_rows)) {
        const ::ftq_cuda_tensor *wg_t = is_packed ? w : w_gate;
        const bool is_w8a8_tier = ((prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u) &&
                                  tensor_is_w8a8_eligible(w) && tensor_is_w8a8_eligible(wg_t);
        const bool w8a8_batch_ok = is_packed ? (batch > 32u && batch <= 96u)
                                             : (batch > 32u && batch <= 256u);
        const bool f16_batch_ok = (batch > 32u);
        const bool want_w8a8 = is_w8a8_tier && w8a8_batch_ok;
        const bool want_f16 = (!is_w8a8_tier) && allow_h2_fast && f16_batch_ok && (ctx->prop.major >= 8) &&
                              w->fp16_mma_safe && wg_t->fp16_mma_safe &&
                              (w->signs_in_ptr != nullptr || w->fmt.cols == w->pc);
        if (want_w8a8) {
            const bool use_fused_rot = (w->signs_in_ptr != nullptr) &&
                                       prefer_fused_rot128_to_i8(w->pc, batch, ctx->sm_count);
            const bool need_packed_rot = (w->signs_in_ptr != nullptr) && !use_fused_rot;
            size_t qx_elems = 0u, qx_aligned = 0u, xsc_bytes = 0u, xsc_aligned = 0u;
            size_t packed_elems = 0u, packed_bytes = 0u, packed_aligned = 0u, total_b = 0u;
            if (ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &qx_elems) &&
                align256_size(qx_elems, &qx_aligned) &&
                ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &xsc_bytes) &&
                align256_size(xsc_bytes, &xsc_aligned) &&
                (!need_packed_rot ||
                 (ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) &&
                  ftq_internal::safe_mul_size(packed_elems, sizeof(float), &packed_bytes) &&
                  align256_size(packed_bytes, &packed_aligned))) &&
                ftq_internal::safe_add_size(qx_aligned, xsc_aligned, &total_b) &&
                ftq_internal::safe_add_size(total_b, packed_aligned, &total_b)) {
                void *tmp_raw = nullptr;
                FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_b, &tmp_raw));
                uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
                int8_t *q_x = reinterpret_cast<int8_t *>(cur); cur += qx_aligned;
                float *x_scales = reinterpret_cast<float *>(cur); cur += xsc_aligned;
                float *packed_f32 = packed_aligned ? reinterpret_cast<float *>(cur) : nullptr;
                if (w->signs_in_ptr) {
                    if (use_fused_rot) {
                        FTQ_RETURN_IF_ERROR(launch_fwht_f32_to_i8_rows(
                            d_x, ld_x, w->fmt.cols, w->pc, w->pc, batch, w->signs_in_ptr, q_x, x_scales, stream));
                    } else {
                        FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                            d_x, ld_x, w->fmt.cols, packed_f32, batch, size_t(w->pc / 128u), w->signs_in_ptr, nullptr, stream));
                        FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                            packed_f32, ptrdiff_t(w->pc), w->pc, w->pc, batch, q_x, x_scales, stream));
                    }
                } else {
                    FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                        d_x, ld_x, w->fmt.cols, w->pc, batch, q_x, x_scales, stream));
                }
                ftq_status fst = FTQ_OK;
                if (try_launch_gemm_w8a8_glu_bn128(
                        wg_t->view(), w->view(), is_packed, is_swapped, out_rows, batch, ctx->sm_count,
                        q_x, size_t(w->pc), x_scales, rb, rgb,
                        epilogue->glu_op, glu_alpha, glu_limit, d_y, ld_y, stream, &fst)) {
                    return fst;
                }
            }
        } else if (want_f16) {
            const unsigned in_cols = w->pc;
            size_t x16_elems = 0u, x16_bytes = 0u, x16_aligned = 0u;
            size_t sc_bytes = 0u, sc_aligned = 0u, total_b = 0u;
            if (ftq_internal::safe_mul_size(size_t(batch), size_t(in_cols), &x16_elems) &&
                ftq_internal::safe_mul_size(x16_elems, sizeof(uint16_t), &x16_bytes) &&
                align256_size(x16_bytes, &x16_aligned) &&
                ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &sc_bytes) &&
                align256_size(sc_bytes, &sc_aligned) &&
                ftq_internal::safe_add_size(x16_aligned, sc_aligned, &total_b) &&
                ftq_internal::safe_add_size(total_b, sc_aligned, &total_b)) {
                void *tmp_raw = nullptr;
                FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_b, &tmp_raw));
                uint16_t *x16 = static_cast<uint16_t *>(tmp_raw);
                float *x_scales = reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + x16_aligned);
                float *x_inv = reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + x16_aligned + sc_aligned);
                if (w->signs_in_ptr) {
                    FTQ_RETURN_IF_ERROR(launch_compute_fp16_row_scales_f32(
                        d_x, ld_x, w->fmt.cols, batch, kFp16FwhtInputLimit, x_scales, x_inv, stream));
                    FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f16(
                        d_x, ld_x, w->fmt.cols, x16, batch, size_t(w->pc / 128u), w->signs_in_ptr, x_inv, stream));
                } else {
                    FTQ_RETURN_IF_ERROR(launch_prep_f32_to_f16_rows(
                        d_x, ld_x, in_cols, batch, 8.0f, x16, x_scales, stream));
                }
                ftq_status fst = FTQ_OK;
                if (try_launch_gemm_f16_glu_bn128(
                        wg_t->view(), w->view(), is_packed, is_swapped, out_rows, batch, ctx->sm_count,
                        x16, ptrdiff_t(in_cols), x_scales, rb, rgb,
                        epilogue->glu_op, glu_alpha, glu_limit, d_y, ld_y, stream, &fst)) {
                    return fst;
                }
            }
        }
    }

    /* General Fallback */
    if (!dual_or_packed_glu) {
        const uint32_t single_glu_op = is_ext_up ? epilogue->glu_op : FTQ_GLU_NONE;
        const bool inplace_bias = (rb.kind == FTQ_BIAS_FULL && rb.ptr == d_y);
        if (!inplace_bias) {
            FTQ_RETURN_IF_ERROR(cuda_gemm_f32_device(
                ctx, w, batch, d_x, x_row_stride_bytes, d_y, y_row_stride_bytes, prec_flags, stream, eff_arena));
            const dim3 g((out_rows + 255u) / 256u, std::min<uint32_t>(batch, 65535u));
            dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
                batch, 0u, out_rows, single_glu_op, glu_alpha, glu_limit, is_ext_up,
                rb.kind, rb.ptr, rb.row_stride_elems, FTQ_BIAS_NONE, nullptr, 0,
                nullptr, 0, nullptr, 0, d_y, ld_y);
            return status(cudaGetLastError());
        }
        size_t tmp_elems = 0u, tmp_bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(out_rows), &tmp_elems) ||
            !ftq_internal::safe_mul_size(tmp_elems, sizeof(float), &tmp_bytes)) return FTQ_ERROR_BAD_SHAPE;
        float *tmp_y = nullptr;
        FTQ_RETURN_IF_ERROR(eff_arena->alloc(tmp_bytes, reinterpret_cast<void **>(&tmp_y)));
        FTQ_RETURN_IF_ERROR(cuda_gemm_f32_device(
            ctx, w, batch, d_x, x_row_stride_bytes, tmp_y, ptrdiff_t(size_t(out_rows) * sizeof(float)),
            prec_flags, stream, eff_arena));
        const dim3 g((out_rows + 255u) / 256u, std::min<uint32_t>(batch, 65535u));
        dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
            batch, 0u, out_rows, single_glu_op, glu_alpha, glu_limit, is_ext_up,
            rb.kind, rb.ptr, rb.row_stride_elems, FTQ_BIAS_NONE, nullptr, 0,
            nullptr, 0, tmp_y, ptrdiff_t(out_rows), d_y, ld_y);
        return status(cudaGetLastError());
    }

    size_t wu_elems = 0u, wu_bytes = 0u, wg_elems = 0u, wg_bytes = 0u, total_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->fmt.rows), &wu_elems) ||
        !ftq_internal::safe_mul_size(wu_elems, sizeof(float), &wu_bytes)) return FTQ_ERROR_BAD_SHAPE;
    if (!is_packed) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(out_rows), &wg_elems) ||
            !ftq_internal::safe_mul_size(wg_elems, sizeof(float), &wg_bytes)) return FTQ_ERROR_BAD_SHAPE;
    }
    if (!ftq_internal::safe_add_size(wu_bytes, wg_bytes, &total_bytes)) return FTQ_ERROR_BAD_SHAPE;
    float *tmp_wu = nullptr;
    FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_bytes, reinterpret_cast<void **>(&tmp_wu)));
    float *tmp_wg = is_packed ? nullptr : (tmp_wu + wu_elems);
    FTQ_RETURN_IF_ERROR(cuda_gemm_f32_device(
        ctx, w, batch, d_x, x_row_stride_bytes, tmp_wu, ptrdiff_t(size_t(w->fmt.rows) * sizeof(float)),
        prec_flags, stream, eff_arena));
    if (!is_packed) {
        FTQ_RETURN_IF_ERROR(cuda_gemm_f32_device(
            ctx, w_gate, batch, d_x, x_row_stride_bytes, tmp_wg, ptrdiff_t(size_t(out_rows) * sizeof(float)),
            prec_flags, stream, eff_arena));
    }
    const float *src_g = is_packed ? (tmp_wu + (is_swapped ? out_rows : 0u)) : tmp_wg;
    const float *src_u = is_packed ? (tmp_wu + (is_swapped ? 0u : out_rows)) : tmp_wu;
    const ptrdiff_t ld_g = is_packed ? ptrdiff_t(w->fmt.rows) : ptrdiff_t(out_rows);
    const ptrdiff_t ld_u = is_packed ? ptrdiff_t(w->fmt.rows) : ptrdiff_t(out_rows);
    const dim3 g((out_rows + 255u) / 256u, std::min<uint32_t>(batch, 65535u));
    dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
        batch, 0u, out_rows, epilogue->glu_op, glu_alpha, glu_limit, false,
        rb.kind, rb.ptr, rb.row_stride_elems, rgb.kind, rgb.ptr, rgb.row_stride_elems,
        src_g, ld_g, src_u, ld_u, d_y, ld_y);
    return status(cudaGetLastError());
}

ftq_status cuda_linear_check(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_tensor *w,
                             const ftq_linear_op *op, ftq_op_requirements *out_req) {
    if (!ctx || !w || !op || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    LinearResolved res{};
    ftq_status st = validate_linear_op(ctx, w, op, false, &res);
    if (st != FTQ_OK) {
        out_req->supported = 0u;
        out_req->reject_reason = st;
        return FTQ_OK;
    }
    out_req->supported = 1u;
    out_req->reject_reason = FTQ_OK;
    out_req->selected_path = res.selected_path;
    out_req->capturable = (ctx->mempool_supported || res.scratch_bytes == 0u) ? 1u : 0u;
    out_req->extra_launches = res.extra_launches;
    out_req->scratch_bytes = uint64_t(res.scratch_bytes);
    out_req->scratch_align = 256u;
    out_req->internal_scratch_bytes = ctx->mempool_supported ? uint64_t(res.scratch_bytes) : 0ull;
    return FTQ_OK;
}

ftq_status cuda_linear_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, const ::ftq_cuda_tensor *w,
                            const ftq_linear_op *op) {
    cudaStream_t stream = nullptr;
    bool dbg_graph = false;
    FTQ_RETURN_IF_ERROR(validate_cuda_cmd(ctx, cmd, &stream, &dbg_graph));

    LinearResolved res{};
    FTQ_RETURN_IF_ERROR(validate_linear_op(ctx, w, op, true, &res));
    if (op->batch == 0u) return FTQ_OK;

    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->x, res.span_x_bytes, res.x_elem_sz));
    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->y, res.span_y_bytes, res.y_elem_sz));
    if (op->x_dtype == FTQ_DTYPE_I8) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(op->x_scales, res.span_xs_bytes, sizeof(float)));
    }
    if (dbg_graph && res.scratch_bytes > 0u && cmd->scratch.handle == 0u && !ctx->mempool_supported) {
        return FTQ_ERROR_CAPTURE_UNSAFE;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    CudaScratchArena arena(ctx, cmd, stream);

    const void *d_x_raw = cuda_buf_ptr<const void>(op->x);
    void *d_y_raw = cuda_buf_ptr<void>(op->y);

    ftq_status st = FTQ_OK;
    if (op->x_dtype == FTQ_DTYPE_F32 && op->y_dtype == FTQ_DTYPE_F32 &&
        op->beta == 0.0f && !res.is_sliced) {
        st = cuda_gemm_f32_device_with_epilogue(
            ctx, w, res.w_gate, op->batch,
            static_cast<const float *>(d_x_raw), res.eff_x_stride_bytes,
            static_cast<float *>(d_y_raw), res.eff_y_stride_bytes,
            op->prec_flags, op->epilogue, stream, &arena);
        ftq_status fst = arena.release();
        return (st != FTQ_OK) ? st : fst;
    }

    if (op->x_dtype == FTQ_DTYPE_F16 && op->y_dtype == FTQ_DTYPE_F16 &&
        op->beta == 0.0f && !res.is_sliced && !res.has_epi) {
        st = cuda_gemm_f16_device(
            ctx, w, op->batch,
            static_cast<const uint16_t *>(d_x_raw), res.eff_x_stride_bytes,
            static_cast<uint16_t *>(d_y_raw), res.eff_y_stride_bytes,
            op->prec_flags, stream, &arena);
        ftq_status fst = arena.release();
        return (st != FTQ_OK) ? st : fst;
    }

    if (op->x_dtype == FTQ_DTYPE_I8 && op->y_dtype == FTQ_DTYPE_F32 &&
        op->beta == 0.0f && !res.is_sliced && !res.has_epi) {
        ftq_act_i8_desc act_eff = *op->act_i8;
        act_eff.struct_size = uint32_t(sizeof(ftq_act_i8_desc));
        act_eff.q_row_stride_bytes = uint64_t(res.eff_x_stride_bytes);
        st = cuda_gemm_i8_device(
            ctx, w, op->batch,
            static_cast<const int8_t *>(d_x_raw), cuda_buf_ptr<const float>(op->x_scales),
            &act_eff, static_cast<float *>(d_y_raw), res.eff_y_stride_bytes,
            op->prec_flags, stream, &arena);
        ftq_status fst = arena.release();
        return (st != FTQ_OK) ? st : fst;
    }

    /* Unified path for BLOCK_I8, cross-dtype F16/F32, I8+epilogue, beta != 0, or row slicing */
    const bool direct_y_f32 = (op->y_dtype == FTQ_DTYPE_F32 && op->beta == 0.0f && !res.is_sliced);
    float *d_y_stage = direct_y_f32 ? static_cast<float *>(d_y_raw) : nullptr;
    ptrdiff_t d_y_stage_stride_b = direct_y_f32 ? res.eff_y_stride_bytes
                                                : ptrdiff_t(size_t(res.out_rows) * sizeof(float));
    if (!direct_y_f32) {
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(op->batch) * size_t(res.out_rows), &d_y_stage));
    }

    if (op->x_dtype == FTQ_DTYPE_I8) {
        ftq_act_i8_desc act_eff = *op->act_i8;
        act_eff.struct_size = uint32_t(sizeof(ftq_act_i8_desc));
        act_eff.q_row_stride_bytes = uint64_t(res.eff_x_stride_bytes);
        const int8_t *d_qx = static_cast<const int8_t *>(d_x_raw);
        const float *d_x_scales = cuda_buf_ptr<const float>(op->x_scales);
        if (!res.has_epi) {
            st = cuda_gemm_i8_device(
                ctx, w, op->batch, d_qx, d_x_scales, &act_eff,
                d_y_stage, d_y_stage_stride_b, op->prec_flags, stream, &arena);
        } else if (!res.dual_or_packed_glu) {
            const uint32_t single_glu_op = res.is_ext_up ? res.glu_op : FTQ_GLU_NONE;
            float *tmp_u = nullptr;
            FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(op->batch) * size_t(res.out_rows), &tmp_u));
            st = cuda_gemm_i8_device(
                ctx, w, op->batch, d_qx, d_x_scales, &act_eff,
                tmp_u, ptrdiff_t(size_t(res.out_rows) * sizeof(float)), op->prec_flags, stream, &arena);
            if (st == FTQ_OK) {
                const dim3 g((res.n_slice + 255u) / 256u, std::min<uint32_t>(op->batch, 65535u));
                dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
                    op->batch, res.row_begin, res.n_slice, single_glu_op, res.glu_alpha, res.glu_limit, res.is_ext_up,
                    res.rb.kind, res.rb.ptr, res.rb.row_stride_elems, FTQ_BIAS_NONE, nullptr, 0,
                    nullptr, 0, tmp_u, ptrdiff_t(res.out_rows),
                    direct_y_f32 ? d_y_stage : d_y_stage,
                    direct_y_f32 ? (res.eff_y_stride_bytes / ptrdiff_t(sizeof(float))) : ptrdiff_t(res.n_slice));
                if (!direct_y_f32) d_y_stage_stride_b = ptrdiff_t(size_t(res.n_slice) * sizeof(float));
                st = status(cudaGetLastError());
            }
        } else {
            float *tmp_wu = nullptr;
            const size_t wu_elems = size_t(op->batch) * size_t(w->fmt.rows);
            FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(
                wu_elems + (res.is_packed ? 0u : size_t(op->batch) * size_t(res.out_rows)), &tmp_wu));
            float *tmp_wg = res.is_packed ? nullptr : (tmp_wu + wu_elems);
            st = cuda_gemm_i8_device(
                ctx, w, op->batch, d_qx, d_x_scales, &act_eff,
                tmp_wu, ptrdiff_t(size_t(w->fmt.rows) * sizeof(float)), op->prec_flags, stream, &arena);
            if (st == FTQ_OK && !res.is_packed) {
                st = cuda_gemm_i8_device(
                    ctx, res.w_gate, op->batch, d_qx, d_x_scales, &act_eff,
                    tmp_wg, ptrdiff_t(size_t(res.out_rows) * sizeof(float)), op->prec_flags, stream, &arena);
            }
            if (st == FTQ_OK) {
                const float *src_g = res.is_packed ? (tmp_wu + (res.is_swapped ? res.out_rows : 0u)) : tmp_wg;
                const float *src_u = res.is_packed ? (tmp_wu + (res.is_swapped ? 0u : res.out_rows)) : tmp_wu;
                const ptrdiff_t ld_g = res.is_packed ? ptrdiff_t(w->fmt.rows) : ptrdiff_t(res.out_rows);
                const ptrdiff_t ld_u = res.is_packed ? ptrdiff_t(w->fmt.rows) : ptrdiff_t(res.out_rows);
                const dim3 g((res.n_slice + 255u) / 256u, std::min<uint32_t>(op->batch, 65535u));
                dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
                    op->batch, res.row_begin, res.n_slice, res.glu_op, res.glu_alpha, res.glu_limit, false,
                    res.rb.kind, res.rb.ptr, res.rb.row_stride_elems,
                    res.rgb.kind, res.rgb.ptr, res.rgb.row_stride_elems,
                    src_g, ld_g, src_u, ld_u, d_y_stage,
                    direct_y_f32 ? (res.eff_y_stride_bytes / ptrdiff_t(sizeof(float))) : ptrdiff_t(res.n_slice));
                if (!direct_y_f32) d_y_stage_stride_b = ptrdiff_t(size_t(res.n_slice) * sizeof(float));
                st = status(cudaGetLastError());
            }
        }
        if (st == FTQ_OK && !direct_y_f32) {
            const ptrdiff_t stage_ld_elems = d_y_stage_stride_b / ptrdiff_t(sizeof(float));
            const float *src_slice = (res.has_epi && res.is_sliced) ? d_y_stage : (d_y_stage + res.row_begin);
            if (op->y_dtype == FTQ_DTYPE_F32) {
                st = launch_beta_add_f32_2d(
                    src_slice, stage_ld_elems, op->batch, res.n_slice, op->beta,
                    static_cast<float *>(d_y_raw), res.eff_y_stride_bytes / ptrdiff_t(sizeof(float)), stream);
            } else {
                st = launch_beta_add_f16_2d(
                    src_slice, stage_ld_elems, op->batch, res.n_slice, op->beta,
                    static_cast<uint16_t *>(d_y_raw), res.eff_y_stride_bytes / ptrdiff_t(sizeof(uint16_t)), stream);
            }
        }
        ftq_status fst = arena.release();
        return (st != FTQ_OK) ? st : fst;
    }

    const float *d_x_f32 = static_cast<const float *>(d_x_raw);
    ptrdiff_t x_f32_stride_b = res.eff_x_stride_bytes;
    if (op->x_dtype == FTQ_DTYPE_F16) {
        float *x_tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(op->batch) * size_t(w->fmt.cols), &x_tmp));
        FTQ_RETURN_IF_ERROR(launch_convert_f16_to_f32_2d(
            static_cast<const uint16_t *>(d_x_raw),
            res.eff_x_stride_bytes / ptrdiff_t(sizeof(uint16_t)),
            op->batch, w->fmt.cols, x_tmp, ptrdiff_t(w->fmt.cols), stream));
        d_x_f32 = x_tmp;
        x_f32_stride_b = ptrdiff_t(size_t(w->fmt.cols) * sizeof(float));
    } else if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        float *x_tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(op->batch) * size_t(w->fmt.cols), &x_tmp));
        const ftq_act_block_i8_desc *b = op->act_block_i8;
        FTQ_RETURN_IF_ERROR(launch_dequant_block_i8_to_f32_2d(
            static_cast<const uint8_t *>(d_x_raw), size_t(res.eff_x_stride_bytes),
            b->block_elems, b->block_bytes, b->scale_offset, b->data_offset,
            op->batch, w->fmt.cols, x_tmp, ptrdiff_t(w->fmt.cols), stream));
        d_x_f32 = x_tmp;
        x_f32_stride_b = ptrdiff_t(size_t(w->fmt.cols) * sizeof(float));
    }

    bool stage_already_sliced = false;
    if (!res.has_epi) {
        st = cuda_gemm_f32_device(
            ctx, w, op->batch, d_x_f32, x_f32_stride_b, d_y_stage, d_y_stage_stride_b,
            op->prec_flags, stream, &arena);
    } else if (!res.is_sliced) {
        st = cuda_gemm_f32_device_with_epilogue(
            ctx, w, res.w_gate, op->batch, d_x_f32, x_f32_stride_b,
            d_y_stage, d_y_stage_stride_b, op->prec_flags, op->epilogue, stream, &arena);
    } else {
        /* Sliced + epilogue: bias / external_up are sized [n_slice], so compute full GEMM(s) then apply epilogue over [row_begin, row_end). */
        stage_already_sliced = true;
        if (!res.dual_or_packed_glu) {
            float *tmp_u = nullptr;
            FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(size_t(op->batch) * size_t(res.out_rows), &tmp_u));
            st = cuda_gemm_f32_device(
                ctx, w, op->batch, d_x_f32, x_f32_stride_b,
                tmp_u, ptrdiff_t(size_t(res.out_rows) * sizeof(float)), op->prec_flags, stream, &arena);
            if (st == FTQ_OK) {
                const uint32_t single_glu_op = res.is_ext_up ? res.glu_op : FTQ_GLU_NONE;
                const dim3 g((res.n_slice + 255u) / 256u, std::min<uint32_t>(op->batch, 65535u));
                dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
                    op->batch, res.row_begin, res.n_slice, single_glu_op, res.glu_alpha, res.glu_limit, res.is_ext_up,
                    res.rb.kind, res.rb.ptr, res.rb.row_stride_elems, FTQ_BIAS_NONE, nullptr, 0,
                    nullptr, 0, tmp_u, ptrdiff_t(res.out_rows), d_y_stage, ptrdiff_t(res.n_slice));
                d_y_stage_stride_b = ptrdiff_t(size_t(res.n_slice) * sizeof(float));
                st = status(cudaGetLastError());
            }
        } else {
            float *tmp_wu = nullptr;
            const size_t wu_elems = size_t(op->batch) * size_t(w->fmt.rows);
            FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(
                wu_elems + (res.is_packed ? 0u : size_t(op->batch) * size_t(res.out_rows)), &tmp_wu));
            float *tmp_wg = res.is_packed ? nullptr : (tmp_wu + wu_elems);
            st = cuda_gemm_f32_device(
                ctx, w, op->batch, d_x_f32, x_f32_stride_b,
                tmp_wu, ptrdiff_t(size_t(w->fmt.rows) * sizeof(float)), op->prec_flags, stream, &arena);
            if (st == FTQ_OK && !res.is_packed) {
                st = cuda_gemm_f32_device(
                    ctx, res.w_gate, op->batch, d_x_f32, x_f32_stride_b,
                    tmp_wg, ptrdiff_t(size_t(res.out_rows) * sizeof(float)), op->prec_flags, stream, &arena);
            }
            if (st == FTQ_OK) {
                const float *src_g = res.is_packed ? (tmp_wu + (res.is_swapped ? res.out_rows : 0u)) : tmp_wg;
                const float *src_u = res.is_packed ? (tmp_wu + (res.is_swapped ? 0u : res.out_rows)) : tmp_wu;
                const ptrdiff_t ld_g = res.is_packed ? ptrdiff_t(w->fmt.rows) : ptrdiff_t(res.out_rows);
                const ptrdiff_t ld_u = res.is_packed ? ptrdiff_t(w->fmt.rows) : ptrdiff_t(res.out_rows);
                const dim3 g((res.n_slice + 255u) / 256u, std::min<uint32_t>(op->batch, 65535u));
                dense_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
                    op->batch, res.row_begin, res.n_slice, res.glu_op, res.glu_alpha, res.glu_limit, false,
                    res.rb.kind, res.rb.ptr, res.rb.row_stride_elems,
                    res.rgb.kind, res.rgb.ptr, res.rgb.row_stride_elems,
                    src_g, ld_g, src_u, ld_u, d_y_stage, ptrdiff_t(res.n_slice));
                d_y_stage_stride_b = ptrdiff_t(size_t(res.n_slice) * sizeof(float));
                st = status(cudaGetLastError());
            }
        }
    }

    if (st == FTQ_OK && !direct_y_f32) {
        const ptrdiff_t stage_ld_elems = d_y_stage_stride_b / ptrdiff_t(sizeof(float));
        const float *src_slice = stage_already_sliced ? d_y_stage : (d_y_stage + res.row_begin);
        if (op->y_dtype == FTQ_DTYPE_F32) {
            st = launch_beta_add_f32_2d(
                src_slice, stage_ld_elems, op->batch, res.n_slice, op->beta,
                static_cast<float *>(d_y_raw), res.eff_y_stride_bytes / ptrdiff_t(sizeof(float)), stream);
        } else {
            st = launch_beta_add_f16_2d(
                src_slice, stage_ld_elems, op->batch, res.n_slice, op->beta,
                static_cast<uint16_t *>(d_y_raw), res.eff_y_stride_bytes / ptrdiff_t(sizeof(uint16_t)), stream);
        }
    }
    ftq_status fst = arena.release();
    return (st != FTQ_OK) ? st : fst;
}

ftq_status cuda_moe_gemm_f32_device_with_epilogue(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, const ::ftq_cuda_moe_table *tbl_gate,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    uint32_t prec_flags, uint32_t moe_flags,
    const int32_t *d_ids, uint64_t ids_slot_stride_bytes, uint64_t ids_token_stride_bytes,
    const int32_t *d_expert_to_slot,
    const float *d_x, uint64_t x_slot_stride_bytes, uint64_t x_token_stride_bytes,
    float *d_y, uint64_t y_slot_stride_bytes, uint64_t y_token_stride_bytes,
    const ftq_epilogue *epilogue, cudaStream_t stream, CudaScratchArena *arena) {
    if (epilogue == nullptr) {
        if (tbl_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        return cuda_moe_gemm_f32_device(
            ctx, tbl, n_tokens, top_k, n_x_slots, n_logical_experts, prec_flags, moe_flags,
            d_ids, ids_slot_stride_bytes, ids_token_stride_bytes, d_expert_to_slot,
            d_x, x_slot_stride_bytes, x_token_stride_bytes,
            d_y, y_slot_stride_bytes, y_token_stride_bytes, stream, arena);
    }

    FTQ_RETURN_IF_ERROR(ftq_internal::validate_exec_and_prec_flags(prec_flags, false));
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    if ((moe_flags & ~FTQ_MOE_SKIP_MISSING) != 0u) return FTQ_ERROR_UNSUPPORTED;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, tbl, guard));
    FTQ_RETURN_IF_ERROR(validate_epilogue_header(epilogue, true));

    if ((d_expert_to_slot != nullptr) != (n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if ((ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (x_token_stride_bytes % sizeof(float)) != 0ull ||
        (y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const bool is_packed = (epilogue->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPI_PACKED_SWAPPED) != 0u;
    float glu_alpha = 0.0f, glu_limit = 0.0f;
    resolve_glu_params(epilogue, &glu_alpha, &glu_limit);

    uint32_t out_rows = tbl->rows;
    if (epilogue->glu_op == FTQ_GLU_NONE) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (tbl_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
    } else if (is_packed) {
        if (tbl_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((tbl->rows & 1u) != 0u || tbl->rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = tbl->rows / 2u;
    } else {
        if (tbl_gate == nullptr || tbl_gate->owner_ctx != ctx || tbl_gate->device != ctx->device) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (tbl_gate->max_slots != tbl->max_slots || tbl_gate->rows != tbl->rows || tbl_gate->cols != tbl->cols) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    const uint32_t n_exp_entries = (n_logical_experts > 0u) ? n_logical_experts : tbl->max_slots;
    const uint32_t eff_tok = n_tokens ? n_tokens : 1u;
    const uint32_t eff_tk = top_k ? top_k : 1u;
    ResolvedBias rb{}, rgb{};
    FTQ_RETURN_IF_ERROR(validate_bias_spec(
        epilogue->bias_kind, cuda_buf_ptr<const void>(epilogue->bias),
        epilogue->bias_row_stride_bytes, epilogue->bias_token_stride_bytes,
        out_rows, eff_tok, eff_tk, n_exp_entries, true, &rb));
    if (epilogue->bias.handle != 0u && epilogue->bias.size != FTQ_BUF_UNSIZED &&
        epilogue->bias.size < rb.span_bytes) {
        return FTQ_ERROR_INVALID_ARG;
    }
    FTQ_RETURN_IF_ERROR(validate_bias_spec(
        epilogue->gate_bias_kind, cuda_buf_ptr<const void>(epilogue->gate_bias),
        epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
        out_rows, eff_tok, eff_tk, n_exp_entries, true, &rgb));
    if (epilogue->gate_bias.handle != 0u && epilogue->gate_bias.size != FTQ_BUF_UNSIZED &&
        epilogue->gate_bias.size < rgb.span_bytes) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!d_ids || !d_x || !d_y) return FTQ_ERROR_INVALID_ARG;

    const uint64_t ids_slot_b = ids_slot_stride_bytes ? ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
    const uint64_t ids_tok_b = ids_token_stride_bytes ? ids_token_stride_bytes : ids_tok_min_b;
    if (ids_tok_b < ids_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = x_slot_stride_bytes ? x_slot_stride_bytes : x_slot_min_b;
    if (x_slot_b < x_slot_min_b) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = x_token_stride_bytes ? x_token_stride_bytes : x_tok_min_b;
    if (x_tok_b < x_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t y_slot_min_b = uint64_t(out_rows) * sizeof(float);
    const uint64_t y_slot_b = y_slot_stride_bytes ? y_slot_stride_bytes : y_slot_min_b;
    if (y_slot_b < y_slot_min_b) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
    const uint64_t y_tok_b = y_token_stride_bytes ? y_token_stride_bytes : y_tok_min_b;
    if (y_tok_b < y_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t ids_slot_e = ids_slot_b / sizeof(int32_t);
    const uint64_t ids_tok_e = ids_tok_b / sizeof(int32_t);
    const uint64_t x_slot_e = x_slot_b / sizeof(float);
    const uint64_t x_tok_e = x_tok_b / sizeof(float);
    const uint64_t y_slot_e = y_slot_b / sizeof(float);
    const uint64_t y_tok_e = y_tok_b / sizeof(float);
    if (ids_slot_e > uint64_t(PTRDIFF_MAX) || ids_tok_e > uint64_t(PTRDIFF_MAX) ||
        x_slot_e > uint64_t(PTRDIFF_MAX) || x_tok_e > uint64_t(PTRDIFF_MAX) ||
        y_slot_e > uint64_t(PTRDIFF_MAX) || y_tok_e > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;

    const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
    const uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
    const uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
    if (n_tokens > 1u &&
        (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
         uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
         uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b)) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
    const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
    if ((uint64_t(n_tokens - 1u) * ids_tok_e + uint64_t(top_k - 1u) * ids_slot_e) > uint64_t(PTRDIFF_MAX) ||
        (span_x_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_y_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) return FTQ_ERROR_BAD_SHAPE;

    FTQ_RETURN_IF_ERROR(check_bias_y_aliasing(rb, rgb, epilogue->glu_op, d_y, span_y_b, y_slot_b, y_tok_b, true));

    if (epilogue->glu_op == FTQ_GLU_NONE && rb.kind == FTQ_BIAS_NONE) {
        return cuda_moe_gemm_f32_device(
            ctx, tbl, n_tokens, top_k, n_x_slots, n_logical_experts, prec_flags, moe_flags,
            d_ids, ids_slot_stride_bytes, ids_token_stride_bytes, d_expert_to_slot,
            d_x, x_slot_stride_bytes, x_token_stride_bytes,
            d_y, y_slot_stride_bytes, y_token_stride_bytes, stream, arena);
    }

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) || n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint32_t n_pairs = uint32_t(n_pairs_sz);
    const ptrdiff_t ids_slot_s = ptrdiff_t(ids_slot_e);
    const ptrdiff_t ids_tok_s = ptrdiff_t(ids_tok_e);
    const ptrdiff_t x_slot_s = ptrdiff_t(x_slot_e);
    const ptrdiff_t x_tok_s = ptrdiff_t(x_tok_e);
    const ptrdiff_t y_slot_s = ptrdiff_t(y_slot_e);
    const ptrdiff_t y_tok_s = ptrdiff_t(y_tok_e);
    const bool overlap = ftq_internal::ranges_overlap(d_x, span_x_b, d_y, span_y_b);
    const bool skip_missing = (moe_flags & FTQ_MOE_SKIP_MISSING) != 0u;
    const bool allow_h2_fast = ((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u);

    const bool any_rot = tbl->has_rot_in || tbl->has_rot_out ||
                         (!is_packed && tbl_gate && (tbl_gate->has_rot_in || tbl_gate->has_rot_out));
    const bool all_h2_safe = tbl->all_fp16_mma_safe && (is_packed || !tbl_gate || tbl_gate->all_fp16_mma_safe);

    CudaScratchArena local_arena(ctx, nullptr, stream);
    CudaScratchArena *eff_arena = arena ? arena : &local_arena;

    /* Fast Path: forced across all n_tokens under FTQ_EXEC_DECODE, or n_tokens <= 8 in AUTO. */
    if ((exec_mode == FTQ_EXEC_DECODE || (exec_mode == FTQ_EXEC_AUTO && n_tokens <= 8u && n_pairs <= 65535u && !overlap)) &&
        allow_h2_fast && !any_rot && all_h2_safe &&
        !(epilogue->glu_op == FTQ_GLU_NONE && rb.kind == FTQ_BIAS_FULL && rb.ptr == d_y) &&
        (epilogue->glu_op == FTQ_GLU_NONE || (out_rows % 16u == 0u))) {
        const size_t n_unique_x = size_t(n_tokens) * size_t(n_x_slots);
        const bool need_x_align_stage = (exec_mode == FTQ_EXEC_DECODE) && ((tbl->cols % 4u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
             (n_x_slots > 1u && (x_slot_s & 3) != 0) ||
             (n_tokens > 1u && (x_tok_s & 3) != 0));
        size_t x_stage_b = 0u, y_stage_b = 0u, total_b = 0u;
        if (need_x_align_stage) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(n_unique_x, size_t(tbl->cols), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb)) return FTQ_ERROR_BAD_SHAPE;
            x_stage_b = align256_up(xb);
        }
        if (overlap) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(out_rows), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb)) return FTQ_ERROR_BAD_SHAPE;
            y_stage_b = align256_up(yb);
        }
        if (!ftq_internal::safe_add_size(x_stage_b, y_stage_b, &total_b)) return FTQ_ERROR_BAD_SHAPE;
        void *tmp_raw = nullptr;
        if (total_b > 0u) FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_b, &tmp_raw));
        uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
        float *x_stage = x_stage_b ? reinterpret_cast<float *>(cur) : nullptr; cur += x_stage_b;
        float *y_stage = y_stage_b ? reinterpret_cast<float *>(cur) : nullptr;

        const float *x_in = d_x;
        ptrdiff_t x_in_slot_s = x_slot_s;
        ptrdiff_t x_in_tok_s = x_tok_s;
        if (need_x_align_stage) {
            if (n_x_slots == 1u) {
                FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                    d_x, x_tok_s, x_stage, ptrdiff_t(tbl->cols), n_tokens, tbl->cols, stream));
            } else {
                const ptrdiff_t dst_tok_s = ptrdiff_t(size_t(n_x_slots) * size_t(tbl->cols));
                for (uint32_t s = 0u; s < n_x_slots; ++s) {
                    FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                        d_x + ptrdiff_t(s) * x_slot_s, x_tok_s,
                        x_stage + size_t(s) * size_t(tbl->cols), dst_tok_s,
                        n_tokens, tbl->cols, stream));
                }
            }
            x_in = x_stage;
            x_in_slot_s = ptrdiff_t(tbl->cols);
            x_in_tok_s = ptrdiff_t(size_t(n_x_slots) * size_t(tbl->cols));
        }
        float *y_out = overlap ? y_stage : d_y;
        const ptrdiff_t y_out_slot_s = overlap ? ptrdiff_t(out_rows) : y_slot_s;
        const ptrdiff_t y_out_tok_s = overlap ? (ptrdiff_t(top_k) * ptrdiff_t(out_rows)) : y_tok_s;
        const bool full_aligned = tbl->uniform_fixed && ((tbl->pc_max % 32u) == 0u) && (tbl->cols == tbl->pc_max) &&
                                  ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u) &&
                                  (n_x_slots == 1u || (x_in_slot_s & 3) == 0) &&
                                  (n_tokens == 1u || (x_in_tok_s & 3) == 0);
        const uint32_t occ_pairs = (exec_mode == FTQ_EXEC_DECODE) ? top_k : n_pairs;
        const bool allow_splitk = (exec_mode != FTQ_EXEC_DECODE);
        const uint32_t tok_cap = std::max<uint32_t>(1u, 65535u / top_k);

        for (uint32_t t0 = 0u; t0 < n_tokens; t0 += tok_cap) {
            const uint32_t tc = std::min<uint32_t>(tok_cap, n_tokens - t0);
            const uint32_t pc = tc * top_k;
            const int32_t *ids_c = d_ids + ptrdiff_t(t0) * ids_tok_s;
            const float *x_c = x_in + ptrdiff_t(t0) * x_in_tok_s;
            float *y_c = y_out + ptrdiff_t(t0) * y_out_tok_s;
            ResolvedBias rb_c = rb;
            if (rb_c.kind == FTQ_BIAS_FULL) rb_c.ptr += size_t(t0) * size_t(rb_c.tok_stride_elems);
            ResolvedBias rgb_c = rgb;
            if (rgb_c.kind == FTQ_BIAS_FULL) rgb_c.ptr += size_t(t0) * size_t(rgb_c.tok_stride_elems);

            if (epilogue->glu_op == FTQ_GLU_NONE) {
                const unsigned tr_dec = (tbl->rows + 15u) / 16u;
                const bool use_w8 = (tbl->pc_max >= 1024u) &&
                                    (uint64_t(tr_dec) * uint64_t(occ_pairs) <= uint64_t(ctx->sm_count) * 6u);
                FTQ_RETURN_IF_ERROR(use_w8
                    ? dispatch_moe_bias_warps<8>(
                          tbl, tr_dec, pc, top_k, n_x_slots, n_logical_experts,
                          ids_c, ids_slot_s, ids_tok_s, d_expert_to_slot,
                          x_c, x_in_slot_s, x_in_tok_s, rb_c, y_c, y_out_slot_s, y_out_tok_s,
                          skip_missing, full_aligned, stream)
                    : dispatch_moe_bias_warps<4>(
                          tbl, tr_dec, pc, top_k, n_x_slots, n_logical_experts,
                          ids_c, ids_slot_s, ids_tok_s, d_expert_to_slot,
                          x_c, x_in_slot_s, x_in_tok_s, rb_c, y_c, y_out_slot_s, y_out_tok_s,
                          skip_missing, full_aligned, stream));
            } else {
                const ::ftq_cuda_moe_table *tbl_g = is_packed ? tbl : tbl_gate;
                const unsigned out_tr = out_rows / 16u;
                const uint64_t occ_glu_ctas = uint64_t(out_tr) * uint64_t(occ_pairs);
                const bool try_glu_splitk = allow_splitk && full_aligned && (ctx->splitk_pool != nullptr) &&
                                            (ctx->sm_count > 0u) && (occ_glu_ctas <= 512u) &&
                                            (tbl->pc_max >= 1024u) && ((tbl->pc_max % 32u) == 0u) &&
                                            (occ_glu_ctas < uint64_t(ctx->sm_count) * 2u);
                const bool use_w16 = !try_glu_splitk && (tbl->pc_max >= 1024u) &&
                                     (ctx->sm_count > 0u) && (occ_glu_ctas <= uint64_t(ctx->sm_count) * 2u);
                const bool use_w8 = !try_glu_splitk && !use_w16 && (tbl->pc_max >= 1024u) &&
                                    (occ_glu_ctas <= uint64_t(ctx->sm_count) * 4u);
                auto launch_glu = [&](auto warps_tag) {
                    return dispatch_moe_glu_warps<decltype(warps_tag)::value>(
                        ctx, tbl_g, tbl, is_packed, is_swapped, out_tr, pc,
                        top_k, n_x_slots, n_logical_experts, ids_c, ids_slot_s, ids_tok_s, d_expert_to_slot,
                        x_c, x_in_slot_s, x_in_tok_s, rgb_c, rb_c, epilogue->glu_op, glu_alpha, glu_limit,
                        y_c, y_out_slot_s, y_out_tok_s, skip_missing, full_aligned, stream, allow_splitk);
                };
                if (use_w16) FTQ_RETURN_IF_ERROR(launch_glu(std::integral_constant<int, 16>{}));
                else if (use_w8) FTQ_RETURN_IF_ERROR(launch_glu(std::integral_constant<int, 8>{}));
                else FTQ_RETURN_IF_ERROR(launch_glu(std::integral_constant<int, 4>{}));
            }
        }
        if (overlap) {
            const dim3 g_ov((out_rows + 255u) / 256u, std::min<uint32_t>(n_pairs, 65535u));
            moe_epilogue_f32_kernel<<<g_ov, 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                out_rows, skip_missing, FTQ_GLU_NONE, 0.0f, 0.0f,
                FTQ_BIAS_NONE, nullptr, 0, 0, FTQ_BIAS_NONE, nullptr, 0, 0,
                nullptr, 0, y_stage, ptrdiff_t(out_rows), d_y, y_slot_s, y_tok_s);
            return status(cudaGetLastError());
        }
        return FTQ_OK;
    }

    /* Fused packed gate/up + GLU grouped Prefill (declines when not applicable) */
    if (exec_mode != FTQ_EXEC_DECODE && (prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u &&
        (exec_mode == FTQ_EXEC_PREFILL || n_tokens > 4u) && is_packed && epilogue->glu_op != FTQ_GLU_NONE) {
        MoePrefillFastGlu pg{};
        pg.glu_op = epilogue->glu_op;
        pg.glu_alpha = glu_alpha;
        pg.glu_limit = glu_limit;
        pg.packed_swapped = is_swapped;
        pg.bias_kind = rb.kind;
        pg.d_bias = rb.ptr;
        pg.bias_row_s = rb.row_stride_elems;
        pg.gate_bias_kind = rgb.kind;
        pg.d_gate_bias = rgb.ptr;
        pg.gate_bias_row_s = rgb.row_stride_elems;
        pg.d_ids = d_ids;
        pg.ids_slot_s = ids_slot_s;
        pg.ids_tok_s = ids_tok_s;
        pg.d_expert_to_slot = d_expert_to_slot;
        pg.n_logical_experts = n_logical_experts;
        pg.d_y = d_y;
        pg.y_slot_s = y_slot_s;
        pg.y_tok_s = y_tok_s;
        pg.skip_missing = skip_missing;
        bool handled = false;
        const ftq_status pg_st = try_launch_moe_prefill_packed_glu(
            ctx, tbl, n_tokens, top_k, n_x_slots, d_x, x_slot_s, x_tok_s, prec_flags, pg, stream, &handled);
        if (handled || pg_st != FTQ_OK) return pg_st;
    }

    /* General Fallback */
    const dim3 g((out_rows + 255u) / 256u, std::min<uint32_t>(n_pairs, 65535u));
    if (epilogue->glu_op == FTQ_GLU_NONE) {
        const bool inplace_bias = (rb.kind == FTQ_BIAS_FULL && rb.ptr == d_y);
        if (!inplace_bias) {
            FTQ_RETURN_IF_ERROR(cuda_moe_gemm_f32_device(
                ctx, tbl, n_tokens, top_k, n_x_slots, n_logical_experts, prec_flags, moe_flags,
                d_ids, ids_slot_stride_bytes, ids_token_stride_bytes, d_expert_to_slot,
                d_x, x_slot_stride_bytes, x_token_stride_bytes,
                d_y, y_slot_stride_bytes, y_token_stride_bytes, stream, eff_arena));
            moe_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                out_rows, skip_missing, FTQ_GLU_NONE, 0.0f, 0.0f,
                rb.kind, rb.ptr, rb.row_stride_elems, rb.tok_stride_elems, FTQ_BIAS_NONE, nullptr, 0, 0,
                nullptr, 0, nullptr, 0, d_y, y_slot_s, y_tok_s);
            return status(cudaGetLastError());
        }
        size_t tmp_elems = 0u, tmp_bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(out_rows), &tmp_elems) ||
            !ftq_internal::safe_mul_size(tmp_elems, sizeof(float), &tmp_bytes)) return FTQ_ERROR_BAD_SHAPE;
        float *tmp_y = nullptr;
        FTQ_RETURN_IF_ERROR(eff_arena->alloc(tmp_bytes, reinterpret_cast<void **>(&tmp_y)));
        FTQ_RETURN_IF_ERROR(cuda_moe_gemm_f32_device(
            ctx, tbl, n_tokens, top_k, n_x_slots, n_logical_experts, prec_flags, moe_flags,
            d_ids, ids_slot_stride_bytes, ids_token_stride_bytes, d_expert_to_slot,
            d_x, x_slot_stride_bytes, x_token_stride_bytes,
            tmp_y, 0ull, 0ull, stream, eff_arena));
        moe_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
            n_pairs, top_k, tbl->max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
            out_rows, skip_missing, FTQ_GLU_NONE, 0.0f, 0.0f,
            rb.kind, rb.ptr, rb.row_stride_elems, rb.tok_stride_elems, FTQ_BIAS_NONE, nullptr, 0, 0,
            nullptr, 0, tmp_y, ptrdiff_t(out_rows), d_y, y_slot_s, y_tok_s);
        return status(cudaGetLastError());
    }

    size_t wu_elems = 0u, wu_bytes = 0u, wg_elems = 0u, wg_bytes = 0u, total_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->rows), &wu_elems) ||
        !ftq_internal::safe_mul_size(wu_elems, sizeof(float), &wu_bytes)) return FTQ_ERROR_BAD_SHAPE;
    if (!is_packed) {
        if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(out_rows), &wg_elems) ||
            !ftq_internal::safe_mul_size(wg_elems, sizeof(float), &wg_bytes)) return FTQ_ERROR_BAD_SHAPE;
    }
    if (!ftq_internal::safe_add_size(wu_bytes, wg_bytes, &total_bytes)) return FTQ_ERROR_BAD_SHAPE;
    float *tmp_wu = nullptr;
    FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_bytes, reinterpret_cast<void **>(&tmp_wu)));
    float *tmp_wg = is_packed ? nullptr : (tmp_wu + wu_elems);
    FTQ_RETURN_IF_ERROR(cuda_moe_gemm_f32_device(
        ctx, tbl, n_tokens, top_k, n_x_slots, n_logical_experts, prec_flags, moe_flags,
        d_ids, ids_slot_stride_bytes, ids_token_stride_bytes, d_expert_to_slot,
        d_x, x_slot_stride_bytes, x_token_stride_bytes,
        tmp_wu, 0ull, 0ull, stream, eff_arena));
    if (!is_packed) {
        FTQ_RETURN_IF_ERROR(cuda_moe_gemm_f32_device(
            ctx, tbl_gate, n_tokens, top_k, n_x_slots, n_logical_experts, prec_flags, moe_flags,
            d_ids, ids_slot_stride_bytes, ids_token_stride_bytes, d_expert_to_slot,
            d_x, x_slot_stride_bytes, x_token_stride_bytes,
            tmp_wg, 0ull, 0ull, stream, eff_arena));
    }
    const float *src_g = is_packed ? (tmp_wu + (is_swapped ? out_rows : 0u)) : tmp_wg;
    const float *src_u = is_packed ? (tmp_wu + (is_swapped ? 0u : out_rows)) : tmp_wu;
    const ptrdiff_t pair_s_g = is_packed ? ptrdiff_t(tbl->rows) : ptrdiff_t(out_rows);
    const ptrdiff_t pair_s_u = is_packed ? ptrdiff_t(tbl->rows) : ptrdiff_t(out_rows);
    moe_epilogue_f32_kernel<<<g, 256u, 0, stream>>>(
        n_pairs, top_k, tbl->max_slots, n_logical_experts,
        d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
        out_rows, skip_missing, epilogue->glu_op, glu_alpha, glu_limit,
        rb.kind, rb.ptr, rb.row_stride_elems, rb.tok_stride_elems,
        rgb.kind, rgb.ptr, rgb.row_stride_elems, rgb.tok_stride_elems,
        src_g, pair_s_g, src_u, pair_s_u, d_y, y_slot_s, y_tok_s);
    return status(cudaGetLastError());
}

template<int W>
static bool launch_weighted_reduce_splitz(
    const ::ftq_cuda_moe_table *tbl, dim3 gsk,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *d_residual, ptrdiff_t res_row_s,
    float *d_y, ptrdiff_t y_row_s, uint32_t out_rows,
    const SplitKScratch &sk, cudaStream_t stream) {
    constexpr unsigned bt = unsigned(W) * 32u;
    return dispatch_rate_lut<Rate20>(tbl->uniform_nc, tbl->uniform_fb, tbl->uniform_lut_bits == 9u,
        [&](auto rate, auto lb) {
            constexpr int NC = decltype(rate)::nc;
            constexpr int FB = decltype(rate)::fb;
            constexpr int LB = decltype(lb)::value;
            moe_gemv_h2_weighted_reduce_kernel<NC, FB, LB, true, W, true><<<gsk, bt, 0, stream>>>(
                top_k, n_x_slots, tbl->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_experts.p, tbl->uniform_lut_h2,
                tbl->uniform_lut_bits, d_x, x_slot_s, x_tok_s, tbl->cols,
                d_probs, probs_slot_s, probs_tok_s, d_residual, res_row_s, d_y, y_row_s, out_rows,
                reinterpret_cast<double *>(sk.partials), sk.counters);
        });
}

template<int W>
static ftq_status launch_weighted_reduce_nosplit(
    const ::ftq_cuda_moe_table *tbl, dim3 g, bool full_aligned,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s, const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    const float *d_probs, ptrdiff_t probs_slot_s, ptrdiff_t probs_tok_s,
    const float *d_residual, ptrdiff_t res_row_s,
    float *d_y, ptrdiff_t y_row_s, uint32_t out_rows,
    cudaStream_t stream) {
    constexpr unsigned bt = unsigned(W) * 32u;
    if (full_aligned) {
        const bool matched = dispatch_rate_lut<Rate20>(tbl->uniform_nc, tbl->uniform_fb, tbl->uniform_lut_bits == 9u,
            [&](auto rate, auto lb) {
                constexpr int NC = decltype(rate)::nc;
                constexpr int FB = decltype(rate)::fb;
                constexpr int LB = decltype(lb)::value;
                moe_gemv_h2_weighted_reduce_kernel<NC, FB, LB, true, W, false><<<g, bt, 0, stream>>>(
                    top_k, n_x_slots, tbl->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                    d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_experts.p, tbl->uniform_lut_h2,
                    tbl->uniform_lut_bits, d_x, x_slot_s, x_tok_s, tbl->cols,
                    d_probs, probs_slot_s, probs_tok_s, d_residual, res_row_s, d_y, y_row_s, out_rows);
            });
        if (matched) return status(cudaGetLastError());
    }
    moe_gemv_h2_weighted_reduce_kernel<0, -1, 0, false, W, false><<<g, bt, 0, stream>>>(
        top_k, n_x_slots, tbl->max_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
        d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_experts.p, tbl->uniform_lut_h2,
        tbl->uniform_lut_bits, d_x, x_slot_s, x_tok_s, tbl->cols,
        d_probs, probs_slot_s, probs_tok_s, d_residual, res_row_s, d_y, y_row_s, out_rows);
    return status(cudaGetLastError());
}

ftq_status cuda_moe_gemm_f32_weighted_reduce(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    uint32_t prec_flags, uint32_t moe_flags,
    const int32_t *d_ids, uint64_t ids_slot_stride_bytes, uint64_t ids_token_stride_bytes,
    const int32_t *d_expert_to_slot,
    const float *d_x, uint64_t x_slot_stride_bytes, uint64_t x_token_stride_bytes,
    const float *d_probs, uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    const float *d_residual, uint64_t residual_row_stride_bytes,
    float *d_y, uint64_t y_token_stride_bytes,
    cudaStream_t stream, CudaScratchArena *arena) {
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_exec_and_prec_flags(prec_flags, false));
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    if (moe_flags != 0u) return FTQ_ERROR_UNSUPPORTED;

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, tbl, guard));

    if ((d_expert_to_slot != nullptr) != (n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if (!d_residual && residual_row_stride_bytes != 0ull) return FTQ_ERROR_INVALID_ARG;
    if ((ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (x_token_stride_bytes % sizeof(float)) != 0ull ||
        (probs_slot_stride_bytes % sizeof(float)) != 0ull ||
        (probs_token_stride_bytes % sizeof(float)) != 0ull ||
        (residual_row_stride_bytes % sizeof(float)) != 0ull ||
        (y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const uint32_t out_rows = tbl->rows;
    if (n_tokens == 0u || out_rows == 0u) return FTQ_OK;
    if (top_k == 0u || n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!d_ids || !d_x || !d_probs || !d_y) return FTQ_ERROR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_ids) & 3u) != 0u ||
        (d_expert_to_slot && (reinterpret_cast<uintptr_t>(d_expert_to_slot) & 3u) != 0u) ||
        (reinterpret_cast<uintptr_t>(d_x) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_probs) & 3u) != 0u ||
        (d_residual && (reinterpret_cast<uintptr_t>(d_residual) & 3u) != 0u) ||
        (reinterpret_cast<uintptr_t>(d_y) & 3u) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    if (tbl->has_rot_in || tbl->has_rot_out || !tbl->all_fp16_mma_safe ||
        !tbl->uniform_lut_h2 || n_tokens > 65535u) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    const uint64_t ids_slot_b = ids_slot_stride_bytes ? ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
    const uint64_t ids_tok_b = ids_token_stride_bytes ? ids_token_stride_bytes : ids_tok_min_b;
    if (ids_tok_b < ids_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = x_slot_stride_bytes ? x_slot_stride_bytes : x_slot_min_b;
    if (x_slot_b < x_slot_min_b) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = x_token_stride_bytes ? x_token_stride_bytes : x_tok_min_b;
    if (x_tok_b < x_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t p_slot_b = probs_slot_stride_bytes ? probs_slot_stride_bytes : uint64_t(sizeof(float));
    if (uint64_t(top_k) > UINT64_MAX / p_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t p_tok_min_b = uint64_t(top_k) * p_slot_b;
    const uint64_t p_tok_b = probs_token_stride_bytes ? probs_token_stride_bytes : p_tok_min_b;
    if (p_tok_b < p_tok_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t y_row_min_b = uint64_t(out_rows) * sizeof(float);
    const uint64_t y_row_b = y_token_stride_bytes ? y_token_stride_bytes : y_row_min_b;
    if (y_row_b < y_row_min_b) return FTQ_ERROR_INVALID_ARG;
    const uint64_t res_row_b = d_residual ? (residual_row_stride_bytes ? residual_row_stride_bytes : y_row_min_b) : 0ull;
    if (d_residual && res_row_b < y_row_min_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
    const uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
    const uint64_t tail_p_b = uint64_t(top_k - 1u) * p_slot_b + sizeof(float);
    if (n_tokens > 1u &&
        (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
         uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
         uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_p_b) / p_tok_b ||
         uint64_t(n_tokens - 1u) > (UINT64_MAX - y_row_min_b) / y_row_b ||
         (d_residual && uint64_t(n_tokens - 1u) > (UINT64_MAX - y_row_min_b) / res_row_b))) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    const uint64_t span_ids_b = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * ids_tok_b : 0ull) + tail_ids_b;
    const uint64_t span_x_b = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * x_tok_b : 0ull) + tail_x_b;
    const uint64_t span_p_b = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * p_tok_b : 0ull) + tail_p_b;
    const uint64_t span_y_b = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * y_row_b : 0ull) + y_row_min_b;
    const uint64_t span_res_b = d_residual ? ((n_tokens > 1u ? uint64_t(n_tokens - 1u) * res_row_b : 0ull) + y_row_min_b) : 0ull;

    const ptrdiff_t ids_slot_s = ptrdiff_t(ids_slot_b / sizeof(int32_t));
    const ptrdiff_t ids_tok_s = ptrdiff_t(ids_tok_b / sizeof(int32_t));
    const ptrdiff_t x_slot_s = ptrdiff_t(x_slot_b / sizeof(float));
    const ptrdiff_t x_tok_s = ptrdiff_t(x_tok_b / sizeof(float));
    const ptrdiff_t probs_slot_s = ptrdiff_t(p_slot_b / sizeof(float));
    const ptrdiff_t probs_tok_s = ptrdiff_t(p_tok_b / sizeof(float));
    const ptrdiff_t res_row_s = ptrdiff_t(res_row_b / sizeof(float));
    const ptrdiff_t y_row_s = ptrdiff_t(y_row_b / sizeof(float));
    if ((span_ids_b / sizeof(int32_t)) > uint64_t(PTRDIFF_MAX) ||
        (span_x_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_p_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_y_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (d_residual && (span_res_b / sizeof(float)) > uint64_t(PTRDIFF_MAX))) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    size_t e2s_bytes = 0u;
    if (d_expert_to_slot) {
        if (!ftq_internal::safe_mul_size(size_t(n_logical_experts), sizeof(int32_t), &e2s_bytes)) return FTQ_ERROR_BAD_SHAPE;
    }
    if (ftq_internal::ranges_overlap(d_y, span_y_b, d_ids, span_ids_b) ||
        (d_expert_to_slot && ftq_internal::ranges_overlap(d_y, span_y_b, d_expert_to_slot, e2s_bytes)) ||
        ftq_internal::ranges_overlap(d_y, span_y_b, d_x, span_x_b) ||
        ftq_internal::ranges_overlap(d_y, span_y_b, d_probs, span_p_b)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (d_residual && ftq_internal::ranges_overlap(d_y, span_y_b, d_residual, span_res_b)) {
        if (!(d_y == d_residual && (n_tokens <= 1u || y_row_b == res_row_b))) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }

    CudaScratchArena local_arena(ctx, nullptr, stream);
    CudaScratchArena *eff_arena = arena ? arena : &local_arena;
    const float *x_in = d_x;
    ptrdiff_t x_in_slot_s = x_slot_s;
    ptrdiff_t x_in_tok_s = x_tok_s;
    if (exec_mode == FTQ_EXEC_DECODE && ((tbl->cols % 4u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
         (n_x_slots > 1u && (x_slot_s & 3) != 0) ||
         (n_tokens > 1u && (x_tok_s & 3) != 0))) {
        size_t n_unique = 0u, xe = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(n_x_slots), &n_unique) ||
            !ftq_internal::safe_mul_size(n_unique, size_t(tbl->cols), &xe)) return FTQ_ERROR_BAD_SHAPE;
        float *x_stage = nullptr;
        FTQ_RETURN_IF_ERROR(eff_arena->alloc_typed<float>(xe, &x_stage));
        if (n_x_slots == 1u) {
            FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                d_x, x_tok_s, x_stage, ptrdiff_t(tbl->cols), n_tokens, tbl->cols, stream));
        } else {
            const ptrdiff_t dst_tok_s = ptrdiff_t(size_t(n_x_slots) * size_t(tbl->cols));
            for (uint32_t s = 0u; s < n_x_slots; ++s) {
                FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                    d_x + ptrdiff_t(s) * x_slot_s, x_tok_s,
                    x_stage + size_t(s) * size_t(tbl->cols), dst_tok_s,
                    n_tokens, tbl->cols, stream));
            }
        }
        x_in = x_stage;
        x_in_slot_s = ptrdiff_t(tbl->cols);
        x_in_tok_s = ptrdiff_t(size_t(n_x_slots) * size_t(tbl->cols));
    }

    const unsigned tr_dec = (out_rows + 15u) / 16u;
    const uint64_t total_ctas = uint64_t(tr_dec) * uint64_t(n_tokens);
    const uint64_t occ_ctas = (exec_mode == FTQ_EXEC_DECODE) ? uint64_t(tr_dec) : total_ctas;
    const bool full_aligned = tbl->uniform_fixed && ((tbl->pc_max % 32u) == 0u) && (tbl->cols == tbl->pc_max) &&
                              ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u) &&
                              (n_x_slots == 1u || (x_in_slot_s & 3) == 0) &&
                              (n_tokens == 1u || (x_in_tok_s & 3) == 0);

    if (exec_mode != FTQ_EXEC_DECODE && full_aligned && ctx->splitk_pool != nullptr && ctx->sm_count > 0u &&
        total_ctas <= 512ull && top_k >= 2u && total_ctas <= uint64_t(ctx->sm_count) * 2ull &&
        dispatch_rate<Rate20>(tbl->uniform_nc, tbl->uniform_fb, [](auto) {})) {
        // The pool counts FP32 words. Each tile-row partial stores 16 doubles.
        const unsigned max_pool_sz = unsigned(std::min<uint64_t>(8ull, 2048ull / total_ctas));
        const unsigned split_z = (top_k >= 8u && (top_k % 8u) == 0u && max_pool_sz >= 8u) ? 8u
                               : ((top_k >= 4u && (top_k % 4u) == 0u && max_pool_sz >= 4u) ? 4u
                               : ((max_pool_sz >= 2u) ? 2u : 1u));
        if (split_z >= 2u) {
            SplitKScratch sk{};
            bool acquired = false;
            FTQ_RETURN_IF_ERROR(try_acquire_splitk_slot(ctx, unsigned(total_ctas), split_z, 32u, &sk, &acquired, stream));
            if (acquired) {
                const dim3 gsk(tr_dec, n_tokens, split_z);
                const bool use_sz_w8 = (total_ctas * uint64_t(split_z) <= uint64_t(ctx->sm_count) * 4ull) && (tbl->pc_max >= 512u);
                const bool matched = use_sz_w8
                    ? launch_weighted_reduce_splitz<8>(
                          tbl, gsk, top_k, n_x_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                          d_expert_to_slot, x_in, x_in_slot_s, x_in_tok_s, d_probs, probs_slot_s, probs_tok_s,
                          d_residual, res_row_s, d_y, y_row_s, out_rows, sk, stream)
                    : launch_weighted_reduce_splitz<4>(
                          tbl, gsk, top_k, n_x_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
                          d_expert_to_slot, x_in, x_in_slot_s, x_in_tok_s, d_probs, probs_slot_s, probs_tok_s,
                          d_residual, res_row_s, d_y, y_row_s, out_rows, sk, stream);
                if (matched) return status(cudaGetLastError());
            }
        }
    }

    const dim3 g(tr_dec, n_tokens);
    const bool use_w16 = (ctx->sm_count == 0u) || (occ_ctas <= uint64_t(ctx->sm_count) * 2u);
    return use_w16
        ? launch_weighted_reduce_nosplit<16>(
              tbl, g, full_aligned, top_k, n_x_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
              d_expert_to_slot, x_in, x_in_slot_s, x_in_tok_s, d_probs, probs_slot_s, probs_tok_s,
              d_residual, res_row_s, d_y, y_row_s, out_rows, stream)
        : launch_weighted_reduce_nosplit<8>(
              tbl, g, full_aligned, top_k, n_x_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s,
              d_expert_to_slot, x_in, x_in_slot_s, x_in_tok_s, d_probs, probs_slot_s, probs_tok_s,
              d_residual, res_row_s, d_y, y_row_s, out_rows, stream);
}

} // namespace ftq_cuda_internal
