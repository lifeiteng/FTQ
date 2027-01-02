// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"
#include "ftq_cuda_gemv_rates.cuh"

using namespace ftq_cuda_internal;

namespace {

__global__ void convert_moe_fp16_scales_kernel(
    uint32_t count, const uint16_t * const *d_src_ptrs, const unsigned *d_src_pr,
    const size_t *d_dst_offs, float *d_all_scales, int *d_corrupt) {
    uint32_t idx = blockIdx.x;
    if (idx >= count) return;
    const uint16_t *src = d_src_ptrs[idx];
    const unsigned pr = d_src_pr[idx];
    float *dst = d_all_scales + d_dst_offs[idx];
    bool bad = false;
    for (size_t r = threadIdx.x; r < size_t(pr); r += blockDim.x) {
        float v = read_value(src[r]);
        if (!isfinite(v) || v < 0.0f) bad = true;
        else dst[r] = v;
    }
    if (__any_sync(full, bad) && (threadIdx.x & 31u) == 0u) atomicOr(d_corrupt, 1);
}

#if defined(FTQ_VERIFY_I8_OVERFLOW)
__global__ void __launch_bounds__(256) check_moe_i8_actual_overflow_kernel(
    uint32_t n_checks, const uint32_t *d_slots, const Weights *d_experts,
    const unsigned *d_ovf_rows, const unsigned *d_ovf_cols, uint8_t *d_slot_w8a8_ok) {
    uint32_t idx = blockIdx.x;
    if (idx >= n_checks) return;
    uint32_t slot = d_slots[idx];
    Weights w = d_experts[slot];
    unsigned rows = d_ovf_rows[idx];
    unsigned cols = d_ovf_cols[idx];
    unsigned total_tr = (rows + 15u) / 16u;
    unsigned tpr_valid = (cols + 15u) / 16u;

    __shared__ uint16_t lut_signed_sm[FTQ_LUT_MAX_ENTRIES * 4u];
    load_lut_i8_signed_smem<256>(lut_signed_sm, w);
    __shared__ int sm_ovf;
    if (threadIdx.x == 0u) sm_ovf = 0;
    __syncthreads();

    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    bool local_ovf = false;
    for (unsigned tr = 0u; tr < total_tr; ++tr) {
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned n_coarse = rate.nc >> 1;
        int half_step = rate.fine_bits ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
        int lf_m1 = rate.fine_bits ? int((1u << rate.fine_bits) - 1u) : 0;
        for (unsigned tc = warp_id; tc < tpr_valid; tc += 8u) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp(words, n_coarse, lane);
            FineWarpWords fw = rate.fine_bits ? load_fine_warp(words + n_coarse, rate.fine_bits, lane) : FineWarpWords{};
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                unsigned r = r0 + 4u * k;
                unsigned row = tr * 16u + r;
                unsigned s = extract_state_warp(w_lane, rate.nc, n_coarse, 8u * r + i);
                unsigned ca = 0u, cb = 0u;
                if (rate.fine_bits) unpack_fine_pair_warp(fw, rate.fine_bits, r, i, ca, cb);
                if (row < rows) {
                    uint32_t h = s * 0x61C88647u;
                    unsigned lidx = (h >> w.lut_shift) & w.lut_mask;
                    unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
                    uint16_t p = lut_signed_sm[(lidx << 2) | sg];
                    int a = int(int8_t(p & 0xFFu));
                    int b = int(int8_t(p >> 8));
                    if (rate.fine_bits) {
                        a += (2 * int(ca) - lf_m1) * half_step;
                        b += (2 * int(cb) - lf_m1) * half_step;
                    }
                    unsigned col0 = tc * 16u + 2u * i;
                    if (col0 < cols && (a < -127 || a > 127)) local_ovf = true;
                    if (col0 + 1u < cols && (b < -127 || b > 127)) local_ovf = true;
                }
            }
        }
    }
    if (__any_sync(full, local_ovf) && lane == 0u) atomicOr(&sm_ovf, 1);
    __syncthreads();
    if (threadIdx.x == 0u && sm_ovf != 0) {
        if (d_slot_w8a8_ok) d_slot_w8a8_ok[slot] = 0u;
    }
}
#endif

template<int NC, int FB, bool FullTile>
__global__ void __launch_bounds__(256) moe_gemv_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t n_x_slots,
    uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    const float *d_x_rot, unsigned pc_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    float *d_y_rot, unsigned pr_max,
    unsigned rows, unsigned cols, bool skip_missing) {
    __shared__ float2 lut_f2[FTQ_LUT_MAX_ENTRIES];
    __shared__ FineStorage<FB> fs;
    __shared__ float partials[2][4][16];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    unsigned sub = warp >> 2, lw = warp & 3u;
    unsigned tr = blockIdx.x * 2u + sub;
    const float2 *prev_lut = nullptr;
    if constexpr (FB > 0) {
        init_fine_tables(fs.ft, unsigned(FB), tid);
    } else if constexpr (FB < 0) {
        init_fine_tables(fs.ft, 1u, tid);
        init_fine_tables(fs.ft, 2u, tid);
        init_fine_tables(fs.ft, 3u, tid);
        init_fine_tables(fs.ft, 4u, tid);
        __syncthreads();
    }

    for (uint64_t pair = blockIdx.y; pair < uint64_t(n_pairs); pair += gridDim.y) {
        uint32_t t = uint32_t(pair / top_k);
        uint32_t s = uint32_t(pair - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) {
            if (!skip_missing && !d_y_rot && tid < 32u) {
                unsigned row = blockIdx.x * 32u + tid;
                if (row < rows) d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = 0.0f;
            }
            continue;
        }
        unsigned ny = d_y_rot ? d_expert_pr[slot] : rows;
        if (blockIdx.x * 32u >= ny) continue;

        Weights w = d_experts[slot];
        if (w.precise != prev_lut) {
            unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
            const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
            uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_f2);
            for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
            prev_lut = w.precise;
            __syncthreads();
        }

        const bool warp_active = (tr * 16u < ny);
        if (warp_active) {
            TileRowRate rate;
            if constexpr (NC > 0 || FB >= 0) {
                rate = w.fixed;
                rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
            } else {
                rate = tile_row_rate(w, tr);
            }
            unsigned fb = (FB < 0) ? rate.fine_bits : unsigned(FB);
            unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
            unsigned tw = (FB < 0 || NC == 0) ? (rate.tile_bytes / 4u) : unsigned(NC / 2 + 8 * FB);

            const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
            unsigned tiles = w.pc / 16u;
            const float *x_ptr = d_x_rot
                ? (d_x_rot + size_t(pair) * pc_max)
                : (d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(s % n_x_slots) * x_slot_stride);
            unsigned nx = FullTile ? w.pc : ((d_x_rot && d_signs_in[slot]) ? w.pc : cols);

            float coarse = 0.0f, low = 0.0f, high = 0.0f;
            for (unsigned first = lw * 2u; first < tiles; first += 8u) {
                unsigned tc = first + (lane >> 4);
                const uint32_t *tile = base + size_t(tc) * tw;
                unsigned states[8];
                Planes planes{};
                if constexpr (FullTile) {
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
                    if constexpr (NC == 32 && FB == 4) {
                        const uint32_t *pair_w = base + size_t(first) * tw + lane;
                        uint32_t a = pair_w[0], b = pair_w[32], c = pair_w[64];
                        uint32_t curr = (lane < 16u) ? a : b;
                        planes.lo = __shfl_xor_sync(full, (lane < 16u) ? c : a, 16);
                        planes.hi = (lane < 16u) ? b : c;
                        unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
                        uint32_t prev = __shfl_sync(full, curr, prev_lane);
                        #pragma unroll
                        for (unsigned i = 0u; i < 8u; ++i)
                            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
                    } else
#endif
                    {
                        planes = load_planes(tile + nc / 2u, fb, r);
                        load_states_halfwarp<NC, true>(base, tw, first, tiles, r, nc, states);
                    }
                    dot_tile_f32lut<FB, true>(x_ptr + tc * 16u, 16u, lut_f2, fs,
                                              states, planes, fb, w, coarse, low, high);
                } else {
                    if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
                    load_states_halfwarp<NC, false>(base, tw, first, tiles, r, nc, states);
                    if (tc < tiles && tc * 16u < nx) {
                        dot_tile_f32lut<FB, false>(x_ptr + tc * 16u, nx - tc * 16u, lut_f2, fs,
                                                   states, planes, fb, w, coarse, low, high);
                    }
                }
            }
            if (fb) coarse += rate.fine_delta * (low + (fb >= 4u ? 16.0f : 4.0f) * high);
            coarse += __shfl_xor_sync(full, coarse, 16);
            if (lane < 16u) partials[sub][lw][r] = coarse;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned s_out = tid >> 4;
            unsigned r_out = tid & 15u;
            unsigned row = (blockIdx.x * 2u + s_out) * 16u + r_out;
            if (row < ny) {
                float sum = partials[s_out][0][r_out] + partials[s_out][1][r_out] +
                            partials[s_out][2][r_out] + partials[s_out][3][r_out];
                float out_v = sum * w.scales[row];
                if (d_y_rot) {
                    d_y_rot[size_t(pair) * pr_max + row] = out_v;
                } else {
                    d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = out_v;
                }
            }
        }
        __syncthreads();
    }
}

template<int NC, int FB, bool FullTile, int H2_WARPS = 4>
__global__ void __launch_bounds__(H2_WARPS * 32) moe_gemv_h2_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t n_x_slots,
    uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    const float *d_x_rot, unsigned pc_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    float *d_y_rot, unsigned pr_max,
    unsigned rows, unsigned cols, bool skip_missing, unsigned rows_per_cta) {
    __shared__ uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
    constexpr bool need_tile_sm = false;
    __shared__ TileSmStorage<H2_WARPS, need_tile_sm> tile_sm;
    __shared__ float partials[H2_WARPS][16];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const uint32_t *prev_lut = nullptr;

    for (uint64_t pair = blockIdx.y; pair < uint64_t(n_pairs); pair += gridDim.y) {
        uint32_t t = uint32_t(pair / top_k);
        uint32_t s = uint32_t(pair - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) {
            if (!skip_missing && !d_y_rot && tid < 32u) {
                for (unsigned sub = 0u; sub < rows_per_cta; ++sub) {
                    unsigned row = (blockIdx.x * rows_per_cta + sub) * 16u + (tid & 15u);
                    if (tid < 16u && row < rows) {
                        d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = 0.0f;
                    }
                }
            }
            continue;
        }
        unsigned ny = d_y_rot ? d_expert_pr[slot] : rows;
        if (blockIdx.x * rows_per_cta * 16u >= ny) continue;

        Weights w = d_experts[slot];
        if (w.lut_h2 != prev_lut) {
            unsigned vectors = (w.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
            const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.lut_h2);
            uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_h2);
            for (unsigned i = tid; i < vectors; i += unsigned(H2_WARPS) * 32u) dst_lut[i] = src_lut[i];
            prev_lut = w.lut_h2;
            __syncthreads();
        }

        const float *x_ptr = d_x_rot
            ? (d_x_rot + size_t(pair) * pc_max)
            : (d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(s % n_x_slots) * x_slot_stride);
        unsigned nx = FullTile ? w.pc : ((d_x_rot && d_signs_in[slot]) ? w.pc : cols);
        unsigned tiles = w.pc / 16u;

        for (unsigned sub = 0u; sub < rows_per_cta; ++sub) {
            unsigned tr = blockIdx.x * rows_per_cta + sub;
            if (tr * 16u >= ny) break;
            TileRowRate rate;
            if constexpr (NC > 0 || FB >= 0) {
                rate = w.fixed;
                rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
            } else {
                rate = tile_row_rate(w, tr);
            }
            unsigned fb = (FB < 0) ? rate.fine_bits : unsigned(FB);
            unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
            unsigned tw = (FB < 0 || NC == 0) ? (rate.tile_bytes / 4u) : unsigned(NC / 2 + 8 * FB);
            const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);

            float coarse = 0.0f, low = 0.0f, high = 0.0f;
            for (unsigned first = warp * 2u; first < tiles; first += unsigned(H2_WARPS) * 2u) {
                unsigned tc = first + (lane >> 4);
                const uint32_t *tile = base + size_t(tc) * tw;
                unsigned states[8];
                Planes planes{};
                if constexpr (FullTile) {
                    if constexpr (NC > 0 && FB >= 0) {
                        load_tile_pair_coalesced<NC, FB>(base, first, lane, r, tile_sm.row(warp), states, planes);
                    } else {
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
                        if constexpr (NC == 32 && FB == 4) {
                            const uint32_t *pair_w = base + size_t(first) * tw + lane;
                            uint32_t a = pair_w[0], b = pair_w[32], c = pair_w[64];
                            uint32_t curr = (lane < 16u) ? a : b;
                            planes.lo = __shfl_xor_sync(full, (lane < 16u) ? c : a, 16);
                            planes.hi = (lane < 16u) ? b : c;
                            unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
                            uint32_t prev = __shfl_sync(full, curr, prev_lane);
                            #pragma unroll
                            for (unsigned i = 0u; i < 8u; ++i)
                                states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
                        } else
#endif
                        {
                            planes = load_planes(tile + nc / 2u, fb, r);
                            load_states_halfwarp<NC, true>(base, tw, first, tiles, r, nc, states);
                        }
                    }
                    dot_tile_f32_fast<FB, true>(x_ptr + tc * 16u, 16u, lut_h2,
                                                states, planes, fb, w, coarse, low, high);
                } else {
                    if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
                    load_states_halfwarp<NC, false>(base, tw, first, tiles, r, nc, states);
                    if (tc < tiles && tc * 16u < nx) {
                        dot_tile_f32_fast<FB, false>(x_ptr + tc * 16u, nx - tc * 16u, lut_h2,
                                                     states, planes, fb, w, coarse, low, high);
                    }
                }
            }
            if (fb) coarse += (0.5f * rate.fine_delta) * (low + (fb >= 4u ? 16.0f : 4.0f) * high);
            coarse += __shfl_xor_sync(full, coarse, 16);
            if (lane < 16u) partials[warp][r] = coarse;
            __syncthreads();
            if (tid < 16u) {
                unsigned row = tr * 16u + r;
                if (row < ny) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < unsigned(H2_WARPS); ++k) sum += partials[k][r];
                    float out_v = sum * w.scales[row];
                    if (d_y_rot) {
                        d_y_rot[size_t(pair) * pr_max + row] = out_v;
                    } else {
                        d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = out_v;
                    }
                }
            }
            if (sub + 1u < rows_per_cta) __syncthreads();
        }
        if (pair + gridDim.y < uint64_t(n_pairs)) __syncthreads();
    }
}

// Fast zero-loop MoE decode kernel for unrotated uniform-fixed uniform-LUT tables.
template<int NC, int FB, int LutBits, int H2_WARPS = 4>
__global__ void __launch_bounds__(H2_WARPS * 32) moe_gemv_h2_fast_kernel(
    uint32_t top_k, uint32_t n_x_slots, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const Weights *d_experts, const uint32_t *uniform_lut_h2,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned rows, bool skip_missing) {
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    __shared__ float partials[H2_WARPS][16];
    __shared__ const uint8_t *sm_payload;
    __shared__ size_t sm_pitch;
    __shared__ const float *sm_scales;
    __shared__ const float *sm_x_ptr;
    __shared__ float *sm_y_dst;
    __shared__ float sm_fine_delta;
    __shared__ unsigned sm_tiles;
    __shared__ int sm_slot_ok;

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const uint32_t pair = blockIdx.y;

    constexpr unsigned n_lut_vec = (1u << LutBits) * sizeof(uint32_t) / sizeof(uint4);
    const uint4 *src_lut = reinterpret_cast<const uint4 *>(uniform_lut_h2);
    for (unsigned i = tid; i < n_lut_vec; i += unsigned(H2_WARPS) * 32u) {
        lut_vectors[i] = src_lut[i];
    }

    if (tid == 0u) {
        const uint32_t t = pair / top_k;
        const uint32_t s = pair - t * top_k;
        const int32_t slot = resolve_moe_slot(
            d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
            d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        sm_y_dst = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        if (slot >= 0) {
            const Weights &we = d_experts[slot];
            sm_payload = we.payload;
            sm_pitch = we.tile_row_pitch_bytes;
            sm_scales = we.scales;
            sm_x_ptr = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(s % n_x_slots) * x_slot_stride;
            sm_fine_delta = we.fixed.fine_delta;
            sm_tiles = we.pc / 16u;
            sm_slot_ok = 1;
        } else {
            sm_slot_ok = 0;
        }
    }
    __syncthreads();

    float *y_dst = sm_y_dst;
    if (!sm_slot_ok) {
        if (!skip_missing && tid < 16u) {
            const unsigned row = tr * 16u + tid;
            if (row < rows) y_dst[row] = 0.0f;
        }
        return;
    }

    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vectors);
    const float *x_src = sm_x_ptr;
    const unsigned tiles = sm_tiles;
    Weights w_lut{};
    w_lut.lut_shift = 31u - unsigned(LutBits);
    w_lut.lut_mask = (1u << LutBits) - 1u;

    const uint32_t *base = reinterpret_cast<const uint32_t *>(sm_payload + size_t(tr) * sm_pitch);
    float coarse = 0.0f, low = 0.0f, high = 0.0f;
    for (unsigned first = warp * 2u; first < tiles; first += unsigned(H2_WARPS) * 2u) {
        const unsigned tc = first + (lane >> 4);
        unsigned states[8];
        Planes planes{};
        load_tile_pair_coalesced<NC, FB>(base, first, lane, r, nullptr, states, planes);
        dot_tile_f32_fast<FB, true>(x_src + tc * 16u, 16u, lut, states, planes, unsigned(FB), w_lut,
                                    coarse, low, high);
    }
    if constexpr (FB != 0) {
        coarse += (0.5f * sm_fine_delta) * (low + (FB >= 4 ? 16.0f : 4.0f) * high);
    }
    coarse += __shfl_xor_sync(full, coarse, 16);
    if (lane < 16u) partials[warp][r] = coarse;
    __syncthreads();
    if (warp == 0u && lane < 16u) {
        const unsigned row = tr * 16u + r;
        if (row < rows) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
            y_dst[row] = sum * sm_scales[row];
        }
    }
}

template<int H2_WARPS>
static bool try_dispatch_moe_gemv_h2_fast(
    const ::ftq_cuda_moe_table *tbl, unsigned tr_dec, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    unsigned eff_rows, bool skip_missing, cudaStream_t stream) {
    if (!tbl->uniform_lut_h2 || tr_dec == 0u || n_pairs == 0u || n_pairs > 65535u) return false;
    const dim3 g(tr_dec, n_pairs);
    constexpr unsigned block_threads = unsigned(H2_WARPS) * 32u;
    return dispatch_rate_lut<HalfGemvRates>(tbl->uniform_nc, tbl->uniform_fb, tbl->uniform_lut_bits == 9u,
        [&](auto rate, auto lb) {
            constexpr int NC = decltype(rate)::nc;
            constexpr int FB = decltype(rate)::fb;
            constexpr int LB = decltype(lb)::value;
            moe_gemv_h2_fast_kernel<NC, FB, LB, H2_WARPS><<<g, block_threads, 0, stream>>>(
                top_k, n_x_slots, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                tbl->d_experts.p, tbl->uniform_lut_h2,
                d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s, eff_rows, skip_missing);
        });
}

template<int H2_WARPS>
static void dispatch_moe_gemv_h2_warps(
    const ::ftq_cuda_moe_table *tbl, dim3 g, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_x_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *d_y_rot,
    unsigned eff_rows, unsigned eff_cols,
    bool skip_missing, unsigned rows_per_cta, bool full_aligned, cudaStream_t stream) {
    constexpr unsigned block_threads = unsigned(H2_WARPS) * 32u;
    auto launch = [&](auto rate, auto ft) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        constexpr bool FT = decltype(ft)::value;
        moe_gemv_h2_kernel<NC, FB, FT, H2_WARPS><<<g, block_threads, 0, stream>>>(
            n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_x, x_slot_s, x_tok_s, d_x_rot, tbl->pc_max,
            d_y, y_slot_s, y_tok_s, d_y_rot, tbl->pr_max,
            eff_rows, eff_cols, skip_missing, rows_per_cta);
    };
    if (!full_aligned) {
        launch(RateTag<0, -1>{}, std::false_type{});
    } else if (!dispatch_rate<HalfGemvRates>(tbl->uniform_nc, tbl->uniform_fb, [&](auto rate) { launch(rate, std::true_type{}); })) {
        if (tbl->uniform_fb == 0u) launch(RateTag<0, 0>{}, std::true_type{});
        else launch(RateTag<0, -1>{}, std::true_type{});
    }
}

__global__ void moe_fwht_pre_pairs_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t n_x_slots,
    uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max, float *d_x_rot) {
    size_t bpr = size_t(pc_max / 128u);
    size_t total_blocks = size_t(n_pairs) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pair = uint32_t(b / bpr);
        size_t sb = b - size_t(pair) * bpr;
        uint32_t t = pair / top_k;
        uint32_t s = pair - t * top_k;
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) continue;
        const uint8_t *signs = d_signs_in[slot];
        unsigned target_pc = signs ? d_experts[slot].pc : ((cols + 15u) & ~15u);
        size_t col_base = sb * 128u;
        if (col_base >= target_pc) continue;
        uint32_t sx = s % n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        float *dst = d_x_rot + size_t(pair) * pc_max + col_base;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * k;
                size_t col = col_base + i;
                if (col < target_pc) dst[i] = (col < cols) ? x_row[col] : 0.0f;
            }
            continue;
        }
        float a[4];
        float local_mx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = (col < cols) ? x_row[col] : 0.0f;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
            local_mx = fmaxf(local_mx, fabsf(a[k]));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        }
        const bool scale_huge = isfinite(local_mx) && (local_mx > 1e30f);
        if (scale_huge) {
            const float pre_sc = ldexpf(1.0f, -8);
            #pragma unroll
            for (int k = 0; k < 4; ++k) a[k] *= pre_sc;
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        const float out_sc = scale_huge ? (ldexpf(1.0f, 8) * 0.08838834764831844f) : 0.08838834764831844f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            dst[i] = a[k] * out_sc;
        }
    }
}

__global__ void moe_fwht_post_pairs_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t * const *d_signs_out,
    const float *d_y_rot, unsigned pr_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned rows, bool skip_missing) {
    size_t bpr = size_t(pr_max / 128u);
    size_t total_blocks = size_t(n_pairs) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pair = uint32_t(b / bpr);
        size_t sb = b - size_t(pair) * bpr;
        size_t row_base = sb * 128u;
        if (row_base >= rows && (!d_signs_out || row_base >= pr_max)) continue;
        uint32_t t = pair / top_k;
        uint32_t s = pair - t * top_k;
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        float *y_slot = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        if (slot < 0) {
            if (!skip_missing) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    size_t row = row_base + lane + 32u * k;
                    if (row < rows) y_slot[row] = 0.0f;
                }
            }
            continue;
        }
        const float *in_blk = d_y_rot + size_t(pair) * pr_max + row_base;
        const uint8_t *signs = d_signs_out[slot];
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                size_t row = row_base + lane + 32u * k;
                if (row < rows) y_slot[row] = in_blk[lane + 32u * k];
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = in_blk[lane + 32u * k];
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t row = row_base + i;
            if (row < rows) {
                bool neg = (signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u;
                y_slot[row] = a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
            }
        }
    }
}

__global__ void moe_fwht_pre_unique_f32_kernel(
    uint32_t n_tokens, uint32_t n_x_slots, const uint8_t *signs,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max, float *d_x_unique_rot) {
    size_t bpr = size_t(pc_max / 128u);
    size_t n_unique = size_t(n_tokens) * size_t(n_x_slots);
    size_t total_blocks = n_unique * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t u = b / bpr;
        size_t sb = b - u * bpr;
        uint32_t t = uint32_t(u / size_t(n_x_slots));
        uint32_t sx = uint32_t(u % size_t(n_x_slots));
        size_t col_base = sb * 128u;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        float *dst = d_x_unique_rot + u * size_t(pc_max) + col_base;
        float a[4];
        float local_mx = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = (col < cols) ? x_row[col] : 0.0f;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
            local_mx = fmaxf(local_mx, fabsf(a[k]));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        }
        const bool scale_huge = isfinite(local_mx) && (local_mx > 1e30f);
        if (scale_huge) {
            const float pre_sc = ldexpf(1.0f, -8);
            #pragma unroll
            for (int k = 0; k < 4; ++k) a[k] *= pre_sc;
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        const float out_sc = scale_huge ? (ldexpf(1.0f, 8) * 0.08838834764831844f) : 0.08838834764831844f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            dst[i] = a[k] * out_sc;
        }
    }
}

__global__ void check_moe_shared_signs_kernel(
    uint32_t n_slots,
    const uint8_t * const *d_sin, size_t sin_bytes,
    const uint8_t * const *d_sout, size_t sout_bytes,
    uint32_t *d_mismatch) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    if (sin_bytes > 0u) {
        const uint8_t *ref_in = d_sin[0];
        const size_t total_in = size_t(n_slots - 1u) * sin_bytes;
        for (size_t idx = tid; idx < total_in; idx += stride) {
            uint32_t e = uint32_t(idx / sin_bytes) + 1u;
            size_t k = idx % sin_bytes;
            if (d_sin[e][k] != ref_in[k]) {
                atomicOr(&d_mismatch[0], 1u);
                break;
            }
        }
    }
    if (sout_bytes > 0u) {
        const uint8_t *ref_out = d_sout[0];
        const size_t total_out = size_t(n_slots - 1u) * sout_bytes;
        for (size_t idx = tid; idx < total_out; idx += stride) {
            uint32_t e = uint32_t(idx / sout_bytes) + 1u;
            size_t k = idx % sout_bytes;
            if (d_sout[e][k] != ref_out[k]) {
                atomicOr(&d_mismatch[1], 1u);
                break;
            }
        }
    }
}

} // namespace

namespace ftq_cuda_internal {

void launch_moe_gemv_f32(
    const ::ftq_cuda_moe_table *tbl, unsigned tr_dec, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_x_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *d_y_rot,
    unsigned eff_rows, unsigned eff_cols,
    bool skip_missing, cudaStream_t stream) {
    const dim3 g((tr_dec + 1u) / 2u, n_pairs);
    const bool rot_in_uniform = (!tbl->has_rot_in) || tbl->uniform_all_rot_in;
    const bool x_aligned16 = (d_x_rot != nullptr) ||
        (((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
         (n_x_slots == 1u || (x_slot_s & 3) == 0) &&
         (n_pairs <= top_k || (x_tok_s & 3) == 0));
    const bool full_aligned = tbl->uniform_fixed && ((tbl->pc_max % 32u) == 0u) &&
                              rot_in_uniform && (tbl->has_rot_in || eff_cols == tbl->pc_max) && x_aligned16;
    auto launch = [&](auto rate, auto ft) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        constexpr bool FT = decltype(ft)::value;
        moe_gemv_f32_kernel<NC, FB, FT><<<g, gemv_threads, 0, stream>>>(
            n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_x, x_slot_s, x_tok_s, d_x_rot, tbl->pc_max,
            d_y, y_slot_s, y_tok_s, d_y_rot, tbl->pr_max,
            eff_rows, eff_cols, skip_missing);
    };
    if (!full_aligned) {
        launch(RateTag<0, -1>{}, std::false_type{});
    } else if (!dispatch_rate<Rate20>(tbl->uniform_nc, tbl->uniform_fb, [&](auto rate) { launch(rate, std::true_type{}); })) {
        if (tbl->uniform_fb == 0u) launch(RateTag<0, 0>{}, std::true_type{});
        else launch(RateTag<0, -1>{}, std::true_type{});
    }
}

void launch_moe_gemv_h2(
    const ::ftq_cuda_moe_table *tbl, unsigned tr_dec, uint32_t n_pairs,
    uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, const float *d_x_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, float *d_y_rot,
    unsigned eff_rows, unsigned eff_cols,
    bool skip_missing, unsigned sm_count, cudaStream_t stream,
    uint32_t pairs_for_occ) {
    const uint32_t occ_pairs = (pairs_for_occ > 0u) ? pairs_for_occ : n_pairs;
    const unsigned rows_per_cta = (tbl->pc_max >= 1024u)
        ? ((tr_dec >= 128u && (tr_dec / 2u) * occ_pairs >= sm_count * 4u) ? 2u : 1u)
        : ((tr_dec >= 64u && (tr_dec / 2u) * occ_pairs >= sm_count * 8u) ? 2u : 1u);
    const unsigned gx = (tr_dec + rows_per_cta - 1u) / rows_per_cta;
    const dim3 g(gx, n_pairs);
    const bool rot_in_uniform = (!tbl->has_rot_in) || tbl->uniform_all_rot_in;
    const bool x_aligned16 = (d_x_rot != nullptr) ||
        (((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
         (n_x_slots == 1u || (x_slot_s & 3) == 0) &&
         (n_pairs <= top_k || (x_tok_s & 3) == 0));
    const bool full_aligned = tbl->uniform_fixed && ((tbl->pc_max % 32u) == 0u) &&
                              rot_in_uniform && (tbl->has_rot_in || eff_cols == tbl->pc_max) && x_aligned16;
    if (!d_x_rot && !d_y_rot && full_aligned && tbl->uniform_lut_h2 != nullptr && n_pairs <= 65535u) {
        const bool fast_w8 = (tbl->pc_max >= 1024u) && (uint64_t(tr_dec) * occ_pairs <= uint64_t(sm_count) * 6u);
        const bool ok = fast_w8
            ? try_dispatch_moe_gemv_h2_fast<8>(
                  tbl, tr_dec, n_pairs, top_k, n_x_slots, n_logical_experts,
                  d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                  d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s,
                  eff_rows, skip_missing, stream)
            : try_dispatch_moe_gemv_h2_fast<4>(
                  tbl, tr_dec, n_pairs, top_k, n_x_slots, n_logical_experts,
                  d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                  d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s,
                  eff_rows, skip_missing, stream);
        if (ok) return;
    }
    const bool use_w8 = (tbl->pc_max >= 1024u) && (uint64_t(gx) * occ_pairs <= uint64_t(sm_count) * 6u);
    if (use_w8) {
        dispatch_moe_gemv_h2_warps<8>(
            tbl, g, n_pairs, top_k, n_x_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
            d_x, x_slot_s, x_tok_s, d_x_rot, d_y, y_slot_s, y_tok_s, d_y_rot,
            eff_rows, eff_cols, skip_missing, rows_per_cta, full_aligned, stream);
    } else {
        dispatch_moe_gemv_h2_warps<4>(
            tbl, g, n_pairs, top_k, n_x_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
            d_x, x_slot_s, x_tok_s, d_x_rot, d_y, y_slot_s, y_tok_s, d_y_rot,
            eff_rows, eff_cols, skip_missing, rows_per_cta, full_aligned, stream);
    }
}

void launch_moe_fwht_pre_pairs_f32(
    const ::ftq_cuda_moe_table *tbl, uint32_t n_pairs, uint32_t top_k,
    uint32_t n_x_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, float *d_x_rot,
    cudaStream_t stream) {
    size_t in_blks = size_t(n_pairs) * size_t(tbl->pc_max / 128u);
    moe_fwht_pre_pairs_f32_kernel<<<grid((in_blks + 3u) / 4u), threads, 0, stream>>>(
        n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
        d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
        tbl->d_signs_in.p, tbl->d_experts.p,
        d_x, x_slot_s, x_tok_s, tbl->cols, tbl->pc_max, d_x_rot);
}

void launch_moe_fwht_pre_unique_f32(
    const ::ftq_cuda_moe_table *tbl, uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, float *d_x_unique_rot,
    cudaStream_t stream) {
    size_t n_unique = size_t(n_tokens) * size_t(n_x_slots);
    size_t in_blks = n_unique * size_t(tbl->pc_max / 128u);
    moe_fwht_pre_unique_f32_kernel<<<grid((in_blks + 3u) / 4u), threads, 0, stream>>>(
        n_tokens, n_x_slots, tbl->shared_signs_in,
        d_x, x_slot_s, x_tok_s, tbl->cols, tbl->pc_max, d_x_unique_rot);
}

void launch_moe_fwht_post_pairs_f32(
    const ::ftq_cuda_moe_table *tbl, uint32_t n_pairs, uint32_t top_k,
    uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const float *d_y_rot,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    bool skip_missing, cudaStream_t stream) {
    size_t out_blks = size_t(n_pairs) * size_t(tbl->pr_max / 128u);
    moe_fwht_post_pairs_f32_kernel<<<grid((out_blks + 3u) / 4u), threads, 0, stream>>>(
        n_pairs, top_k, tbl->max_slots, n_logical_experts,
        d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_signs_out.p,
        d_y_rot, tbl->pr_max, d_y, y_slot_s, y_tok_s, tbl->rows, skip_missing);
}

static ftq_status build_moe_table_part(
    ::ftq_cuda_ctx *ctx, uint32_t n_slots, const uint8_t *host_headers64,
    const uint8_t *d_blobs_base, size_t max_base_bytes, uint64_t blob_stride_bytes,
    const ftq_moe_class_desc *exp_cls, std::unique_ptr<::ftq_cuda_moe_table> *out_table) {
    if (!out_table) return FTQ_ERROR_INVALID_ARG;
    *out_table = nullptr;
    if (!ctx || n_slots == 0u || !d_blobs_base) return FTQ_ERROR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_blobs_base) & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < uint64_t(FTQ1_WIRE_HEADER_SIZE)) return FTQ_ERROR_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    }

    try {
        std::unique_ptr<::ftq_cuda_moe_table> tbl(new(std::nothrow) ::ftq_cuda_moe_table{});
        if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
        tbl->owner_ctx = ctx;
        tbl->device = ctx->device;
        tbl->sm_major = ctx->prop.major;
        tbl->max_slots = n_slots;

        std::vector<Weights> h_experts(n_slots);
        std::vector<unsigned> h_pr(n_slots);
        std::vector<const uint8_t *> h_sin(n_slots, nullptr), h_sout(n_slots, nullptr);
        std::vector<uint8_t> h_valid(n_slots, 1u), h_w8_ok(n_slots, 0u), h_f16_ok(n_slots, 0u);
        std::vector<float> h_max_abs_w(n_slots, 0.0f);
        std::vector<const uint16_t *> fp16_sc_ptrs;
        std::vector<unsigned> fp16_sc_pr;
        std::vector<size_t> fp16_sc_dst_offs;
        std::vector<uint32_t> fp16_sc_slots;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        std::vector<uint32_t> ovf_slots;
        std::vector<unsigned> ovf_rows_v, ovf_cols_v;
#endif
        struct CustomLutDedupEntry {
            uint8_t lut_kind = 0u;
            std::vector<uint8_t> raw;
            ftq_internal::PairLutF32 pr_lut{};
            const float2 *precise = nullptr;
            const uint32_t *lut_h2 = nullptr;
            const uint16_t *lut_i8 = nullptr;
        };
        std::vector<CustomLutDedupEntry> custom_lut_dedup;
        size_t total_fp16_scales = 0u;
        uint64_t running_off_u64 = 0ull;
        bool all_sin_present = (n_slots > 0u);
        bool all_sout_present = (n_slots > 0u);
        uint64_t shared_sin_bytes = 0ull;
        uint64_t shared_sout_bytes = 0ull;
        uint8_t hdr_tmp[FTQ1_WIRE_HEADER_SIZE]{};

        for (uint32_t e = 0u; e < n_slots; ++e) {
            uint64_t blob_off_u64 = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
                blob_off_u64 = uint64_t(e) * blob_stride_bytes;
            } else {
                blob_off_u64 = running_off_u64;
            }
            if (blob_off_u64 > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
            if (max_base_bytes != size_t(-1) &&
                (blob_off_u64 > max_base_bytes || (max_base_bytes - blob_off_u64) < FTQ1_WIRE_HEADER_SIZE)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            const uint8_t *d_blob = d_blobs_base + size_t(blob_off_u64);
            if ((reinterpret_cast<uintptr_t>(d_blob) & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

            const uint8_t *hdr_ptr = nullptr;
            if (host_headers64 != nullptr) {
                hdr_ptr = host_headers64 + size_t(e) * FTQ1_WIRE_HEADER_SIZE;
            } else {
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(hdr_tmp, d_blob, FTQ1_WIRE_HEADER_SIZE, cudaMemcpyDeviceToHost));
                hdr_ptr = hdr_tmp;
            }

            ftq_blob_layout lay{};
            const uint64_t avail_bytes = (max_base_bytes == size_t(-1))
                ? UINT64_MAX
                : uint64_t(max_base_bytes - blob_off_u64);
            const uint64_t hdr_bound = (blob_stride_bytes > 0ull)
                ? std::min(blob_stride_bytes, avail_bytes)
                : avail_bytes;
            FTQ_RETURN_IF_ERROR(ftq_internal::parse_blob_header_bounded(
                hdr_ptr, hdr_bound, &lay));
            if ((lay.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
                return FTQ_ERROR_UNSUPPORTED;
            }
            if ((lay.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;
            if (max_base_bytes != size_t(-1) && lay.blob_bytes > (max_base_bytes - blob_off_u64)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (blob_stride_bytes == 0ull) {
                if (lay.blob_bytes > UINT64_MAX - running_off_u64) return FTQ_ERROR_BAD_SHAPE;
                running_off_u64 += lay.blob_bytes;
            }
            if (exp_cls != nullptr) {
                if (lay.fmt.rows != exp_cls->rows || lay.fmt.cols != exp_cls->cols ||
                    lay.fmt.flags != exp_cls->flags || lay.fmt.rate_q3 != exp_cls->rate_q3 ||
                    lay.fmt.lut_kind != exp_cls->lut_kind || lay.fmt.scale_kind != exp_cls->scale_kind ||
                    lay.fmt.lut_id != exp_cls->lut_id || lay.fmt.lut_version != exp_cls->lut_version) {
                    return FTQ_ERROR_INVALID_ARG;
                }
            }

            if (e == 0u) {
                tbl->rows = lay.fmt.rows;
                tbl->cols = lay.fmt.cols;
            } else if (lay.fmt.rows != tbl->rows || lay.fmt.cols != tbl->cols) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            unsigned pr = ftq_internal::padded_rows_for(lay.fmt);
            unsigned pc = ftq_internal::padded_cols_for(lay.fmt);
            if (!pr || !pc) return FTQ_ERROR_BAD_SHAPE;
            h_pr[e] = pr;
            tbl->pr_max = std::max(tbl->pr_max, pr);
            tbl->pc_max = std::max(tbl->pc_max, pc);
            if (lay.signs_in_bytes > 0u && (lay.fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u) {
                tbl->has_rot_in = true;
                h_sin[e] = d_blob + lay.signs_in_offset;
                if (e == 0u) shared_sin_bytes = lay.signs_in_bytes;
                else if (lay.signs_in_bytes != shared_sin_bytes) all_sin_present = false;
            } else {
                all_sin_present = false;
            }
            if (lay.signs_out_bytes > 0u && (lay.fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u) {
                tbl->has_rot_out = true;
                h_sout[e] = d_blob + lay.signs_out_offset;
                if (e == 0u) shared_sout_bytes = lay.signs_out_bytes;
                else if (lay.signs_out_bytes != shared_sout_bytes) all_sout_present = false;
            } else {
                all_sout_present = false;
            }

            Weights &w = h_experts[e];
            w.payload = d_blob + lay.payload_offset;
            w.pc = pc;
            unsigned nr = pr / 16u;
            std::unique_ptr<TileRowRate[]> h_var;
            uint8_t grid_mode = i8_grid_none_eligible;
            if (lay.fmt.flags & FTQ_FLAG_VAR_RATE) {
                if (lay.row_meta_bytes != uint64_t(nr) * sizeof(ftq_row_meta)) return FTQ_ERROR_CORRUPT;
                std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
                h_var.reset(new(std::nothrow) TileRowRate[nr]);
                if (!h_rm || !h_var) return FTQ_ERROR_OUT_OF_MEMORY;
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), d_blob + lay.row_meta_offset,
                                                    size_t(lay.row_meta_bytes), cudaMemcpyDeviceToHost));
                uint64_t expect_off = 0u;
                unsigned n_elig = 0u;
                for (unsigned r = 0u; r < nr; ++r) {
                    const auto &m = h_rm[r];
                    if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                        return FTQ_ERROR_CORRUPT;
                    if (m.byte_offset != expect_off) return FTQ_ERROR_CORRUPT;
                    FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var[r]));
                    if (ftq_internal::is_tile_row_i8_grid_eligible(lay.fmt.lut_kind, uint8_t(h_var[r].fine_bits), h_var[r].fine_delta))
                        ++n_elig;
                    expect_off += uint64_t(pc / 16u) * h_var[r].tile_bytes;
                }
                if (lay.payload_bytes < expect_off) return FTQ_ERROR_CORRUPT;
                grid_mode = (n_elig == nr) ? i8_grid_all_eligible : i8_grid_none_eligible;
                Buffer<TileRowRate> dbuf;
                FTQ_RETURN_IF_ERROR(dbuf.upload(h_var.get(), nr));
                w.rates = dbuf.p;
                tbl->var_rates_bufs.push_back(std::move(dbuf));
            } else {
                FTQ_RETURN_IF_ERROR(make_tile_row_rate(lay.fmt.rate_q3, lay.fmt.fine_delta, 0u, w.fixed));
                grid_mode = ftq_internal::is_tile_row_i8_grid_eligible(
                    lay.fmt.lut_kind, uint8_t(w.fixed.fine_bits), w.fixed.fine_delta)
                    ? i8_grid_all_eligible : i8_grid_none_eligible;
                size_t row_w = 0u;
                if (!ftq_internal::safe_mul_size(size_t(pc / 16u), size_t(w.fixed.tile_bytes), &row_w)) return FTQ_ERROR_BAD_SHAPE;
                w.tile_row_pitch_bytes = row_w;
            }

            const void *h_custom_ptr = nullptr;
            std::unique_ptr<uint8_t[]> h_custom_buf;
            ftq_internal::PairLutF32 pr_lut{};
            if (lay.fmt.flags & FTQ_FLAG_CUSTOM_LUT) {
                size_t lb = ftq_lut_byte_size(lay.fmt.lut_kind);
                if (!lb || lay.lut_bytes != lb) return FTQ_ERROR_CORRUPT;
                h_custom_buf.reset(new(std::nothrow) uint8_t[lb]);
                if (!h_custom_buf) return FTQ_ERROR_OUT_OF_MEMORY;
#ifdef FTQ_TEST_COUNTERS
                ftq_test_add(FTQ_TEST_DOWNLOAD, lb);
#endif
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_custom_buf.get(), d_blob + lay.lut_offset, lb, cudaMemcpyDeviceToHost));
                FTQ_RETURN_IF_ERROR(validate_custom_lut_host(lay.fmt.lut_kind, h_custom_buf.get(), lb));
                h_custom_ptr = h_custom_buf.get();

                const CustomLutDedupEntry *hit = nullptr;
                for (const auto &ce : custom_lut_dedup) {
                    if (ce.lut_kind == lay.fmt.lut_kind && ce.raw.size() == lb &&
                        std::memcmp(ce.raw.data(), h_custom_ptr, lb) == 0) {
                        hit = &ce;
                        break;
                    }
                }
                if (hit) {
                    pr_lut = hit->pr_lut;
                    w.precise = hit->precise;
                    w.lut_h2 = hit->lut_h2;
                    w.lut_i8 = hit->lut_i8;
                    w.lut_shift = pr_lut.shift;
                    w.lut_mask = pr_lut.mask;
                } else {
                    ftq_internal::resolve_lut_f32_from_raw(
                        lay.fmt.lut_kind, h_custom_ptr, pr_lut, lay.fmt.lut_id, lay.fmt.lut_version);
                    float2 pairs[FTQ_LUT_MAX_ENTRIES];
                    for (unsigned i = 0; i < pr_lut.entries; ++i) pairs[i] = {pr_lut.a[i], pr_lut.b[i]};
                    Buffer<float2> pbuf; FTQ_RETURN_IF_ERROR(pbuf.upload(pairs, pr_lut.entries));
                    w.precise = pbuf.p; tbl->custom_precise_bufs.push_back(std::move(pbuf));
                    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], h2_e = 0u;
                    ftq_internal::resolve_lut_half2_u32(
                        lay.fmt.lut_kind, h_custom_ptr, lut_h2, &h2_e, lay.fmt.lut_id, lay.fmt.lut_version);
                    Buffer<uint32_t> hbuf; FTQ_RETURN_IF_ERROR(hbuf.upload(lut_h2, h2_e));
                    w.lut_h2 = hbuf.p; tbl->custom_lut_h2_bufs.push_back(std::move(hbuf));
                    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES]; uint32_t i8_e = 0u;
                    FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(
                        lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, h_custom_ptr, lut_i8, &i8_e));
                    if (i8_e > 0u) {
                        Buffer<uint16_t> ibuf; FTQ_RETURN_IF_ERROR(ibuf.upload(lut_i8, i8_e));
                        w.lut_i8 = ibuf.p; tbl->custom_lut_i8_bufs.push_back(std::move(ibuf));
                    }
                    w.lut_shift = pr_lut.shift;
                    w.lut_mask = pr_lut.mask;

                    CustomLutDedupEntry ce{};
                    ce.lut_kind = lay.fmt.lut_kind;
                    ce.raw.assign(h_custom_buf.get(), h_custom_buf.get() + lb);
                    ce.pr_lut = pr_lut;
                    ce.precise = w.precise;
                    ce.lut_h2 = w.lut_h2;
                    ce.lut_i8 = w.lut_i8;
                    custom_lut_dedup.push_back(std::move(ce));
                }
            } else {
                const BuiltinLutCacheEntry *be = nullptr;
                FTQ_RETURN_IF_ERROR(get_builtin_lut_entry(ctx, lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, &be));
                if (!be) return FTQ_ERROR_UNSUPPORTED;
                w.precise = be->precise.p;
                w.lut_h2 = be->lut_h2.p;
                w.lut_i8 = be->lut_i8_u16.p;
                w.lut_shift = be->lut_shift;
                w.lut_mask = be->lut_mask;
                if (const auto *bl = ftq_internal::builtin_pair_lut(lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version)) {
                    pr_lut = *bl;
                } else {
                    ftq_internal::resolve_lut_f32_from_raw(
                        lay.fmt.lut_kind, nullptr, pr_lut, lay.fmt.lut_id, lay.fmt.lut_version);
                }
            }

            float slot_max_abs_w = 0.0f;
            const bool f16_ok = (ctx->prop.major >= 8 &&
                                 check_fp16_mma_safe(pr_lut, h_var.get(), nr, w.fixed, &slot_max_abs_w));
            h_f16_ok[e] = f16_ok ? 1u : 0u;
            h_max_abs_w[e] = slot_max_abs_w;
            bool i8_elig = (ctx->prop.major >= 8 && grid_mode == i8_grid_all_eligible && w.lut_i8 != nullptr);
            h_w8_ok[e] = i8_elig ? 1u : 0u;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            if (i8_elig) {
                const uint32_t max_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
                    lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, h_custom_ptr);
                bool may_ovf = false;
                if (h_var) {
                    for (unsigned r = 0u; r < nr; ++r) {
                        if (ftq_internal::classify_tile_row_i8_grid(
                                lay.fmt.lut_kind, uint8_t(h_var[r].fine_bits), h_var[r].fine_delta, max_abs_i8) ==
                            ftq_internal::I8GridClass::grid_may_overflow) {
                            may_ovf = true; break;
                        }
                    }
                } else {
                    may_ovf = (ftq_internal::classify_tile_row_i8_grid(
                        lay.fmt.lut_kind, uint8_t(w.fixed.fine_bits), w.fixed.fine_delta, max_abs_i8) ==
                        ftq_internal::I8GridClass::grid_may_overflow);
                }
                if (may_ovf) {
                    ovf_slots.push_back(e);
                    ovf_rows_v.push_back(h_sout[e] ? pr : lay.fmt.rows);
                    ovf_cols_v.push_back(h_sin[e] ? pc : lay.fmt.cols);
                }
            }
#endif

            if (lay.fmt.scale_kind == FTQ_SCALE_FP32) {
                w.scales = reinterpret_cast<const float *>(d_blob + lay.scales_offset);
            } else {
                fp16_sc_ptrs.push_back(reinterpret_cast<const uint16_t *>(d_blob + lay.scales_offset));
                fp16_sc_pr.push_back(pr);
                fp16_sc_dst_offs.push_back(total_fp16_scales);
                fp16_sc_slots.push_back(e);
                total_fp16_scales += size_t(pr);
            }
        }

        if (total_fp16_scales > 0u) {
            FTQ_RETURN_IF_ERROR(tbl->d_all_scales.alloc(total_fp16_scales));
            for (size_t i = 0; i < fp16_sc_slots.size(); ++i) {
                h_experts[fp16_sc_slots[i]].scales = tbl->d_all_scales.p + fp16_sc_dst_offs[i];
            }
            Buffer<const uint16_t *> d_ptrs;
            Buffer<unsigned> d_prs;
            Buffer<size_t> d_offs;
            Buffer<int> d_bad;
            FTQ_RETURN_IF_ERROR(d_ptrs.upload(fp16_sc_ptrs.data(), fp16_sc_ptrs.size()));
            FTQ_RETURN_IF_ERROR(d_prs.upload(fp16_sc_pr.data(), fp16_sc_pr.size()));
            FTQ_RETURN_IF_ERROR(d_offs.upload(fp16_sc_dst_offs.data(), fp16_sc_dst_offs.size()));
            FTQ_RETURN_IF_ERROR(d_bad.alloc(1));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_bad.p, 0, sizeof(int)));
            convert_moe_fp16_scales_kernel<<<uint32_t(fp16_sc_slots.size()), 256u>>>(
                uint32_t(fp16_sc_slots.size()), d_ptrs.p, d_prs.p, d_offs.p, tbl->d_all_scales.p, d_bad.p);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            int h_bad = 0;
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(&h_bad, d_bad.p, sizeof(int), cudaMemcpyDeviceToHost));
            if (h_bad != 0) return FTQ_ERROR_CORRUPT;
        }

        FTQ_RETURN_IF_ERROR(tbl->d_experts.upload(h_experts.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_expert_pr.upload(h_pr.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_signs_in.upload(h_sin.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_signs_out.upload(h_sout.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_valid.upload(h_valid.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_fp16_mma_ok.upload(h_f16_ok.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_w8a8_ok.upload(h_w8_ok.data(), n_slots));

        if (n_slots == 1u) {
            tbl->shared_rot_in = all_sin_present;
            tbl->shared_rot_out = all_sout_present;
        } else if (all_sin_present || all_sout_present) {
            Buffer<uint32_t> d_mismatch;
            FTQ_RETURN_IF_ERROR(d_mismatch.alloc(2u));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_mismatch.p, 0, 2u * sizeof(uint32_t)));
            const size_t sin_cmp = all_sin_present ? size_t(shared_sin_bytes) : 0u;
            const size_t sout_cmp = all_sout_present ? size_t(shared_sout_bytes) : 0u;
            const size_t max_work = size_t(n_slots - 1u) * std::max(sin_cmp, sout_cmp);
            const unsigned nblk = std::min<unsigned>(256u, std::max<unsigned>(1u, unsigned((max_work + 255u) / 256u)));
            check_moe_shared_signs_kernel<<<nblk, 256u>>>(
                n_slots, tbl->d_signs_in.p, sin_cmp, tbl->d_signs_out.p, sout_cmp, d_mismatch.p);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            uint32_t h_mismatch[2] = {0u, 0u};
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_mismatch, d_mismatch.p, sizeof(h_mismatch), cudaMemcpyDeviceToHost));
            tbl->shared_rot_in = all_sin_present && (h_mismatch[0] == 0u);
            tbl->shared_rot_out = all_sout_present && (h_mismatch[1] == 0u);
        }
        tbl->shared_signs_in = tbl->shared_rot_in ? h_sin[0] : nullptr;
        tbl->shared_signs_out = tbl->shared_rot_out ? h_sout[0] : nullptr;

#if defined(FTQ_VERIFY_I8_OVERFLOW)
        if (!ovf_slots.empty()) {
            Buffer<uint32_t> d_ovf_slots;
            Buffer<unsigned> d_ovf_r, d_ovf_c;
            FTQ_RETURN_IF_ERROR(d_ovf_slots.upload(ovf_slots.data(), ovf_slots.size()));
            FTQ_RETURN_IF_ERROR(d_ovf_r.upload(ovf_rows_v.data(), ovf_rows_v.size()));
            FTQ_RETURN_IF_ERROR(d_ovf_c.upload(ovf_cols_v.data(), ovf_cols_v.size()));
            check_moe_i8_actual_overflow_kernel<<<uint32_t(ovf_slots.size()), 256u>>>(
                uint32_t(ovf_slots.size()), d_ovf_slots.p, tbl->d_experts.p,
                d_ovf_r.p, d_ovf_c.p, tbl->d_slot_w8a8_ok.p);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_w8_ok.data(), tbl->d_slot_w8a8_ok.p, n_slots, cudaMemcpyDeviceToHost));
        }
#endif

        const unsigned accum_k = std::min(256u, tbl->pc_max);
        constexpr double x_f16_cap = 8.0;
        bool all_f16 = true, any_f16 = false, all_f16_acc = true, all_w8 = true, any_w8 = false;
        for (uint32_t e = 0u; e < n_slots; ++e) {
            const bool f16_slot = (h_f16_ok[e] != 0u);
            all_f16 = all_f16 && f16_slot;
            any_f16 = any_f16 || f16_slot;
            if (f16_slot) {
                all_f16_acc = all_f16_acc &&
                    (double(accum_k) * double(h_max_abs_w[e]) * x_f16_cap <= 65000.0);
            }
            all_w8  = all_w8  && (h_w8_ok[e]  != 0u);
            any_w8  = any_w8  || (h_w8_ok[e]  != 0u);
        }
        tbl->all_fp16_mma_safe = all_f16;
        tbl->any_fp16_mma_safe = any_f16;
        tbl->all_f16_acc_safe = !tbl->has_rot_in && any_f16 && all_f16_acc;
        tbl->all_w8a8_eligible = all_w8;
        tbl->any_w8a8_eligible = any_w8;

        bool ufixed = (n_slots > 0u) && (h_experts[0].rates == nullptr);
        bool all_rot_in = (h_sin[0] != nullptr);
        const unsigned unc = h_experts[0].fixed.nc;
        const unsigned ufb = h_experts[0].fixed.fine_bits;
        const unsigned umask = h_experts[0].lut_mask;
        const unsigned upc = h_experts[0].pc;
        for (uint32_t e = 1u; ufixed && e < n_slots; ++e) {
            const Weights &we = h_experts[e];
            if (we.rates != nullptr || we.fixed.nc != unc || we.fixed.fine_bits != ufb ||
                we.lut_mask != umask || we.pc != upc || ((h_sin[e] != nullptr) != all_rot_in)) {
                ufixed = false;
            }
        }
        tbl->uniform_fixed = ufixed;
        tbl->uniform_all_rot_in = ufixed && all_rot_in;
        tbl->uniform_nc = ufixed ? uint8_t(unc) : 0u;
        tbl->uniform_fb = ufixed ? uint8_t(ufb) : 0u;
        tbl->uniform_lut_bits = ufixed ? ((umask == 511u) ? 9u : 10u) : 0u;
        const uint32_t *ulut_h2 = (ufixed && n_slots > 0u) ? h_experts[0].lut_h2 : nullptr;
        for (uint32_t e = 1u; ulut_h2 && e < n_slots; ++e) {
            if (h_experts[e].lut_h2 != ulut_h2) ulut_h2 = nullptr;
        }
        tbl->uniform_lut_h2 = ulut_h2;
        FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
        *out_table = std::move(tbl);
        return FTQ_OK;
    } catch (const std::bad_alloc &) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
}

static void fill_cuda_moe_part_info(const ::ftq_cuda_moe_bundle *b, uint32_t part,
                                    ftq_moe_table_info *out_info) {
    ftq_moe_table_info_init(out_info);
    const ::ftq_cuda_moe_table *p = b->parts[part].get();
    out_info->n_slots = b->n_slots;
    out_info->n_parts = b->n_parts;
    out_info->is_dynamic = 0u;
    uint32_t caps = 0u;
    if (p->all_w8a8_eligible) caps |= FTQ_MOE_CAP_W8A8_ELIGIBLE;
    if (p->shared_rot_in)     caps |= FTQ_MOE_CAP_SHARED_ROT_IN;
    if (p->shared_rot_out)    caps |= FTQ_MOE_CAP_SHARED_ROT_OUT;
    if (!p->has_rot_in && !p->has_rot_out && p->all_fp16_mma_safe && p->uniform_lut_h2 != nullptr) {
        caps |= FTQ_MOE_CAP_WEIGHTED_REDUCE;
    }
    if (moe_table_is_packed_glu_prefill_eligible(p)) {
        caps |= FTQ_MOE_CAP_PACKED_GLU_PREFILL;
    }
    out_info->caps = caps;
    out_info->rows = p->rows;
    out_info->cols = p->cols;
    out_info->generation = b->generation;
    if (p->shared_rot_in && p->shared_signs_in) {
        out_info->shared_signs_in = ftq_buf{
            uint64_t(reinterpret_cast<uintptr_t>(p->shared_signs_in)), 0u, uint64_t(p->pc_max / 8u)
        };
    }
    if (p->shared_rot_out && p->shared_signs_out) {
        out_info->shared_signs_out = ftq_buf{
            uint64_t(reinterpret_cast<uintptr_t>(p->shared_signs_out)), 0u, uint64_t(p->pr_max / 8u)
        };
    }
}

ftq_status cuda_moe_table_create(::ftq_cuda_ctx *ctx, const ftq_moe_table_desc *desc,
                                 ::ftq_cuda_moe_bundle **out_bundle, ftq_moe_table_info *out_info) {
    if (!out_bundle || !out_info) return FTQ_ERROR_INVALID_ARG;
    *out_bundle = nullptr;
    if (!ctx || !desc) return FTQ_ERROR_INVALID_ARG;
    if (desc->mode == FTQ_MOE_TABLE_DYNAMIC) return FTQ_ERROR_UNSUPPORTED;
    if (desc->mode != FTQ_MOE_TABLE_STATIC || desc->flags != 0u || desc->n_chunks != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->n_slots == 0u || desc->n_parts == 0u || desc->n_parts > FTQ_MAX_BUNDLE_PARTS || !desc->parts) {
        return FTQ_ERROR_INVALID_ARG;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    std::unique_ptr<::ftq_cuda_moe_bundle> bundle(new (std::nothrow) ::ftq_cuda_moe_bundle{});
    if (!bundle) return FTQ_ERROR_OUT_OF_MEMORY;
    bundle->owner_ctx = ctx;
    bundle->mode = desc->mode;
    bundle->n_slots = desc->n_slots;
    bundle->n_parts = desc->n_parts;
    bundle->generation = desc->generation;

    for (uint32_t p = 0u; p < desc->n_parts; ++p) {
        const ftq_moe_part_desc &pd = desc->parts[p];
        if (pd.base.handle == 0u) return FTQ_ERROR_INVALID_ARG;
        if (pd.offset > uint64_t(SIZE_MAX)) return FTQ_ERROR_BAD_SHAPE;
        if (pd.base.size != FTQ_BUF_UNSIZED && pd.offset > pd.base.size) return FTQ_ERROR_INVALID_ARG;
        const size_t max_base_bytes = (pd.base.size == FTQ_BUF_UNSIZED)
            ? size_t(-1)
            : size_t(pd.base.size - pd.offset);
        const uint8_t *d_base = cuda_buf_ptr<const uint8_t>(pd.base) + size_t(pd.offset);
        const uint8_t *hdrs = desc->host_headers64
            ? (desc->host_headers64 + (size_t(p) * size_t(desc->n_slots)) * FTQ1_WIRE_HEADER_SIZE)
            : nullptr;
        if ((pd.cls.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        const ftq_moe_class_desc *exp_cls = (pd.cls.rows != 0u) ? &pd.cls : nullptr;
        if (exp_cls) {
            if (exp_cls->struct_size != sizeof(ftq_moe_class_desc)) return FTQ_ERROR_ABI_MISMATCH;
            if (exp_cls->reserved[0] != 0u || exp_cls->reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
        }
        FTQ_RETURN_IF_ERROR(build_moe_table_part(
            ctx, desc->n_slots, hdrs, d_base, max_base_bytes, pd.stride_bytes, exp_cls, &bundle->parts[p]));
    }

    fill_cuda_moe_part_info(bundle.get(), 0u, out_info);
    *out_bundle = bundle.release();
    return FTQ_OK;
}

ftq_status cuda_moe_table_get_info(const ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_bundle *bundle,
                                   uint32_t part, ftq_moe_table_info *out_info) {
    if (!ctx || !bundle || bundle->owner_ctx != ctx || !out_info || part >= bundle->n_parts || !bundle->parts[part]) {
        return FTQ_ERROR_INVALID_ARG;
    }
    fill_cuda_moe_part_info(bundle, part, out_info);
    return FTQ_OK;
}

void cuda_moe_table_destroy(::ftq_cuda_ctx *ctx, ::ftq_cuda_moe_bundle *bundle) {
    (void)ctx;
    if (!bundle) return;
    DeviceGuard guard;
    if (bundle->n_parts > 0u && bundle->parts[0]) {
        (void)guard.enter(bundle->parts[0]->device);
    }
    delete bundle;
}

} // namespace ftq_cuda_internal
