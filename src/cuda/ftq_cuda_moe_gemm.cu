// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

struct MoeTileDesc {
    uint32_t slot;
    uint32_t pair_begin;
    uint32_t count;
    uint32_t pad;
};

__device__ __forceinline__ int32_t resolve_moe_slot(
    int32_t raw_id, const int32_t *d_expert_to_slot, uint32_t n_logical_experts,
    uint32_t max_slots, const uint8_t *d_slot_valid) {
    if (raw_id < 0) return -1;
    int32_t s = raw_id;
    if (d_expert_to_slot) {
        if (uint32_t(raw_id) >= n_logical_experts) return -1;
        s = d_expert_to_slot[raw_id];
        if (s < 0) return -1;
    }
    if (uint32_t(s) >= max_slots || !d_slot_valid[s]) return -1;
    return s;
}

/* ---------- MoE Decode Path (n_tokens <= 4) ---------- */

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
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = (col < cols) ? x_row[col] : 0.0f;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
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
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            dst[i] = a[k] * 0.08838834764831844f;
        }
    }
}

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
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][16];
    const FineTables dummy_ft{};
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    unsigned tr = blockIdx.x;

    for (uint64_t pair = blockIdx.y; pair < uint64_t(n_pairs); pair += gridDim.y) {
        uint32_t t = uint32_t(pair / top_k);
        uint32_t s = uint32_t(pair - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) {
            if (!skip_missing && !d_y_rot && tid < 16u) {
                unsigned row = tr * 16u + tid;
                if (row < rows) d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = 0.0f;
            }
            continue;
        }
        unsigned ny = d_y_rot ? d_expert_pr[slot] : rows;
        if (tr * 16u >= ny) continue;

        Weights w = d_experts[slot];
        unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
        uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
        for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, tr);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned tw = rate.tile_bytes / 4u;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
        unsigned tiles = w.pc / 16u;
        const float *x_ptr = d_x_rot
            ? (d_x_rot + size_t(pair) * pc_max)
            : (d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(s % n_x_slots) * x_slot_stride);
        unsigned nx = (d_x_rot && d_signs_in[slot]) ? w.pc : cols;

        float coarse = 0.0f, dummy_lo = 0.0f, dummy_hi = 0.0f;
        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<0, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16u < nx) {
                dot_tile<false>(x_ptr + tc * 16u, nx - tc * 16u, lut_sm, dummy_ft,
                                states, planes, fb, w, coarse, dummy_lo, dummy_hi, rate.fine_delta);
            }
        }
        coarse += __shfl_xor_sync(full, coarse, 16);
        if (lane < 16u) partials[warp][r] = coarse;
        __syncthreads();
        unsigned row = tr * 16u + r;
        if (tid < 16u && row < ny) {
            float sum = 0.0f;
            #pragma unroll
            for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][r];
            float out_v = sum * w.scales[row];
            if (d_y_rot) {
                d_y_rot[size_t(pair) * pr_max + row] = out_v;
            } else {
                d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = out_v;
            }
        }
        __syncthreads();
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

/* ---------- MoE Prefill Grouped Planner & Kernels ---------- */

__device__ __forceinline__ uint8_t select_slot_bucket(
    uint32_t slot, uint32_t count, bool want_w8a8, bool allow_f16_mma,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok) {
    if (want_w8a8 && d_slot_w8a8_ok[slot] && count >= 16u) return 0u;
    if (allow_f16_mma && d_slot_fp16_mma_ok[slot] && count >= 5u) return 1u;
    return 2u;
}

__device__ __forceinline__ uint32_t bucket_tile_m(uint8_t b) {
    return (b == 0u) ? 64u : ((b == 1u) ? 32u : 16u);
}

/* Fast single-CTA histogram + exclusive scan + pair scatter + tile emission for max_slots <= 1024. */
__global__ void __launch_bounds__(256) moe_plan_tiles_small_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma,
    uint32_t *d_pair_ids, uint32_t *d_pair_slots,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    __shared__ uint32_t sm_counts[1024];
    __shared__ uint32_t sm_offs[1024];
    __shared__ uint32_t sm_tile_offs[1024];
    __shared__ uint8_t sm_bucket[1024];
    __shared__ uint32_t sm_b_beg[3];
    unsigned tid = threadIdx.x;

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        sm_counts[e] = 0u;
    }
    __syncthreads();

    for (uint64_t p = tid; p < uint64_t(n_pairs); p += 256u) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) atomicAdd(&sm_counts[slot], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t p_acc = 0u;
        uint32_t bt[3] = {0u, 0u, 0u};
        for (uint32_t e = 0u; e < max_slots; ++e) {
            uint32_t c = sm_counts[e];
            sm_offs[e] = p_acc;
            p_acc += c;
            uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, d_slot_w8a8_ok, d_slot_fp16_mma_ok);
            sm_bucket[e] = b;
            uint32_t tm = bucket_tile_m(b);
            uint32_t nt = c ? ((c + tm - 1u) / tm) : 0u;
            sm_tile_offs[e] = bt[b];
            bt[b] += nt;
        }
        *d_num_valid = p_acc;
        sm_b_beg[0] = 0u;
        sm_b_beg[1] = bt[0];
        sm_b_beg[2] = bt[0] + bt[1];
        for (int b = 0; b < 3; ++b) {
            d_bucket_begin[b] = sm_b_beg[b];
            d_bucket_count[b] = bt[b];
        }
    }
    __syncthreads();

    /* Temporarily reuse sm_offs as atomic scatter cursors, keeping sm_counts intact! */
    for (uint64_t p = tid; p < uint64_t(n_pairs); p += 256u) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&sm_offs[slot], 1u);
            d_pair_ids[pos] = uint32_t(p);
            d_pair_slots[pos] = uint32_t(slot);
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        uint32_t c = sm_counts[e];
        if (!c) continue;
        uint8_t b = sm_bucket[e];
        uint32_t tm = bucket_tile_m(b);
        uint32_t nt = (c + tm - 1u) / tm;
        uint32_t p_base = sm_offs[e] - c;
        uint32_t t_base = sm_b_beg[b] + sm_tile_offs[e];
        for (uint32_t k = 0u; k < nt; ++k) {
            uint32_t cnt = min(tm, c - k * tm);
            d_tiles[t_base + k] = {e, p_base + k * tm, cnt, 0u};
        }
    }
}

/* General multi-CTA fallback planner for max_slots > 1024 */
__global__ void moe_hist_large_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid, uint32_t *d_counts) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < uint64_t(n_pairs);
         p += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) atomicAdd(&d_counts[slot], 1u);
    }
}

__global__ void moe_scan_emit_large_kernel(
    uint32_t max_slots, const uint32_t *d_counts,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma,
    uint32_t *d_offs, uint32_t *d_cursors,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t bt[3] = {0u, 0u, 0u};
    uint32_t p_acc = 0u;
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        d_offs[e] = p_acc;
        d_cursors[e] = p_acc;
        p_acc += c;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        uint32_t tm = bucket_tile_m(b);
        bt[b] += c ? ((c + tm - 1u) / tm) : 0u;
    }
    *d_num_valid = p_acc;
    uint32_t b_beg[3] = {0u, bt[0], bt[0] + bt[1]};
    uint32_t b_cur[3] = {b_beg[0], b_beg[1], b_beg[2]};
    for (int b = 0; b < 3; ++b) {
        d_bucket_begin[b] = b_beg[b];
        d_bucket_count[b] = bt[b];
    }
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        if (!c) continue;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        uint32_t tm = bucket_tile_m(b);
        uint32_t nt = (c + tm - 1u) / tm;
        uint32_t p_base = d_offs[e];
        for (uint32_t k = 0u; k < nt; ++k) {
            uint32_t cnt = min(tm, c - k * tm);
            d_tiles[b_cur[b]++] = {e, p_base + k * tm, cnt, 0u};
        }
    }
}

__global__ void moe_scatter_large_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    uint32_t *d_cursors, uint32_t *d_pair_ids, uint32_t *d_pair_slots) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < uint64_t(n_pairs);
         p += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&d_cursors[slot], 1u);
            d_pair_ids[pos] = uint32_t(p);
            d_pair_slots[pos] = uint32_t(slot);
        }
    }
}

__global__ void moe_zero_skipped_f32_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    for (uint64_t p = blockIdx.x; p < uint64_t(n_pairs); p += gridDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) continue;
        float *y_slot = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) y_slot[r] = 0.0f;
    }
}

/* Activation preparation kernels (unique unrotated OR sorted rotated-in) */
__global__ void __launch_bounds__(256) moe_compute_fp16_scales_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, float safe_limit,
    float *d_scales, float *d_inv_scales) {
    if (d_bucket_count[1] == 0u) return;
    uint64_t n_rows = uint64_t(n_tokens) * uint64_t(n_x_slots);
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    for (uint64_t row_id = blockIdx.x; row_id < n_rows; row_id += gridDim.x) {
        uint64_t t = row_id / n_x_slots;
        uint64_t sx = row_id - t * n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        float local_mx = 0.0f;
        bool local_nf = false;
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            float v = x_row[c];
            if (!isfinite(v)) local_nf = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(mx, safe_limit, sc, inv);
                d_scales[row_id] = sc;
                d_inv_scales[row_id] = inv;
            }
        }
        __syncthreads();
    }
}

__global__ void moe_prep_unique_f16_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, const float *d_inv_scales, uint16_t *d_x16) {
    if (d_bucket_count[1] == 0u) return;
    size_t total = size_t(n_tokens) * n_x_slots * cols;
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t row_id = idx / cols;
        size_t c = idx - row_id * cols;
        uint32_t t = uint32_t(row_id / n_x_slots);
        uint32_t sx = uint32_t(row_id - size_t(t) * n_x_slots);
        float v = d_x[ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride + c];
        if (d_inv_scales) v *= d_inv_scales[row_id];
        write_value(d_x16 + idx, v);
    }
}

__global__ void __launch_bounds__(256) moe_prep_unique_i8_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned k_pad32, int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t row_id = blockIdx.x;
    uint32_t n_rows = n_tokens * n_x_slots;
    if (row_id >= n_rows) return;
    uint32_t t = row_id / n_x_slots;
    uint32_t sx = row_id - t * n_x_slots;
    const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    float local_mx = 0.0f;
    bool local_nan = false;
    for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
        float v = x_row[c];
        if (isnan(v)) local_nan = true;
        else local_mx = fmaxf(local_mx, fabsf(v));
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
    int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_inv;
    __shared__ int sm_has_nan;
    if (lane == 0u) {
        sm_warp_mx[warp] = local_mx;
        sm_warp_nan[warp] = warp_nan;
    }
    __syncthreads();
    if (tid < 32u) {
        float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
        int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            any_nan |= __shfl_xor_sync(full, any_nan, d);
        }
        if (tid == 0u) {
            sm_has_nan = any_nan;
            if (any_nan) {
                x_scales[row_id] = __uint_as_float(0x7fc00000u);
                sm_inv = 0.0f;
            } else {
                float scale = __fdiv_rn(mx, 127.0f);
                x_scales[row_id] = scale;
                sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
            }
        }
    }
    __syncthreads();
    const float inv = sm_has_nan ? 0.0f : sm_inv;
    int8_t *q_row = q_x + size_t(row_id) * k_pad32;
    for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
        uint32_t packed = 0u;
        if (!sm_has_nan) {
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                size_t col = c4 + k;
                int q = 0;
                if (col < size_t(cols)) {
                    q = __float2int_rn(x_row[col] * inv);
                    q = max(-127, min(127, q));
                }
                packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
            }
        }
        *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
    }
}

__global__ void moe_prep_sorted_rot_in_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, uint32_t top_k, uint32_t n_x_slots,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max,
    const float *d_f16_scales, const float *d_f16_inv_scales, float *d_x_rot_f32, uint16_t *d_x_rot_f16) {
    uint32_t n_valid = *d_num_valid;
    const bool write_f32 = (d_x_rot_f32 != nullptr) && ((d_bucket_count[0] | d_bucket_count[2]) != 0u);
    const bool write_f16 = (d_x_rot_f16 != nullptr) && (d_bucket_count[1] != 0u);
    if (!write_f32 && !write_f16) return;
    size_t bpr = size_t(pc_max / 128u);
    size_t total_blocks = size_t(n_valid) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pos = uint32_t(b / bpr);
        size_t sb = b - size_t(pos) * bpr;
        size_t col_base = sb * 128u;
        uint32_t slot = d_pair_slots[pos];
        const uint8_t *signs = d_signs_in[slot];
        unsigned target_pc = signs ? d_experts[slot].pc : ((cols + 15u) & ~15u);
        if (col_base >= target_pc) continue;

        uint32_t p = d_pair_ids[pos];
        uint32_t t = p / top_k;
        uint32_t s = p - t * top_k;
        uint32_t sx = s % n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        const bool pre_scale = write_f16 && (d_f16_inv_scales != nullptr);
        const size_t xr_in = size_t(t) * n_x_slots + size_t(sx);
        const float f16_inv = pre_scale ? d_f16_inv_scales[xr_in] : 1.0f;
        const float f16_sc = pre_scale ? d_f16_scales[xr_in] : 1.0f;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * k;
                size_t col = col_base + i;
                if (col < target_pc) {
                    float v = (col < cols) ? x_row[col] : 0.0f;
                    if (write_f32) d_x_rot_f32[size_t(pos) * pc_max + col] = v;
                    if (write_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col, v * f16_inv);
                }
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = ((col < cols) ? x_row[col] : 0.0f) * f16_inv;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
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
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            float val = a[k] * 0.08838834764831844f;
            if (write_f32) d_x_rot_f32[size_t(pos) * pc_max + col_base + i] = val * f16_sc;
            if (write_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col_base + i, val);
        }
    }
}

__global__ void __launch_bounds__(256) moe_quantize_sorted_i8_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x_rot_f32, unsigned pc_max, unsigned cols, unsigned k_pad32,
    int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t n_valid = *d_num_valid;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint64_t pos = blockIdx.x; pos < uint64_t(n_valid); pos += gridDim.x) {
        uint32_t slot = d_pair_slots[pos];
        unsigned vcols = d_signs_in[slot] ? d_experts[slot].pc : cols;
        const float *x_row = d_x_rot_f32 + size_t(pos) * pc_max;
        float local_mx = 0.0f;
        bool local_nan = false;
        for (size_t c = tid; c < size_t(vcols); c += gemv_threads) {
            float v = x_row[c];
            if (isnan(v)) local_nan = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        __shared__ float sm_warp_mx[WARPS];
        __shared__ int sm_warp_nan[WARPS];
        __shared__ float sm_inv;
        __shared__ int sm_has_nan;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[pos] = __uint_as_float(0x7fc00000u);
                    sm_inv = 0.0f;
                } else {
                    float scale = __fdiv_rn(mx, 127.0f);
                    x_scales[pos] = scale;
                    sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
                }
            }
        }
        __syncthreads();
        const float inv = sm_has_nan ? 0.0f : sm_inv;
        int8_t *q_row = q_x + size_t(pos) * k_pad32;
        for (unsigned c4 = tid * 4u; c4 < k_pad32; c4 += gemv_threads * 4u) {
            uint32_t packed = 0u;
            if (!sm_has_nan) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    unsigned col = c4 + k;
                    int q = 0;
                    if (col < vcols) {
                        q = __float2int_rn(x_row[col] * inv);
                        q = max(-127, min(127, q));
                    }
                    packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
                }
            }
            *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ size_t moe_x_row_index(
    uint32_t pos, uint32_t p, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted) {
    if (x_is_sorted) return size_t(pos);
    uint32_t t = p / top_k;
    uint32_t s = p - t * top_k;
    return size_t(t) * n_x_slots + size_t(s % n_x_slots);
}

__device__ __forceinline__ void moe_write_y_f32(
    uint32_t pos, uint32_t p, uint32_t top_k,
    unsigned row, unsigned pr_max, float val,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride) {
    if (d_y_rot) {
        d_y_rot[size_t(pos) * pr_max + row] = val;
        return;
    }
    uint32_t t = p / top_k;
    uint32_t s = p - t * top_k;
    d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = val;
}

__global__ void __launch_bounds__(256) moe_grouped_f16_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, unsigned cols, const float *d_x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr int N_CHUNKS = 4; /* BM = 32 */
    constexpr unsigned PARTIAL_M = 16u;
    constexpr unsigned CH_STEP = 2u;
    constexpr unsigned PASSES = 2u;
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][16][PARTIAL_M];
    __shared__ uint32_t sm_pids[32];

    uint32_t num_tiles = d_bucket_count[1];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[1];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            load_lut_h2_smem<gemv_threads>(lut_sm, w);
            prev_slot = td.slot;
        }
        if (tid < td.count) sm_pids[tid] = d_pair_ids[td.pair_begin + tid];
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned n_coarse = nc >> 1;
        float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
        unsigned tiles = w.pc / 16u;
        unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;

        float c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
        }

        for (unsigned tc = warp; tc < tiles; tc += WARPS) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc) * rate.tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<0>(words, n_coarse, lane);
            FineWarpWords fw = fb ? load_fine_warp_t<-1>(words + n_coarse, fb, lane) : FineWarpWords{};
            unsigned s0 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * gid + t);
            unsigned s1 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * (gid + 8u) + t);
            unsigned s2 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * gid + (t + 4u));
            unsigned s3 = extract_state_warp_t<0>(w_lane, nc, n_coarse, 8u * (gid + 8u) + (t + 4u));

            uint32_t a0 = decode_mma_a_pair_h2<-1>(lut_sm, s0, fw, fb, gid, t, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);
            uint32_t a1 = decode_mma_a_pair_h2<-1>(lut_sm, s1, fw, fb, gid + 8u, t, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);
            uint32_t a2 = decode_mma_a_pair_h2<-1>(lut_sm, s2, fw, fb, gid, t + 4u, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);
            uint32_t a3 = decode_mma_a_pair_h2<-1>(lut_sm, s3, fw, fb, gid + 8u, t + 4u, w.lut_shift, w.lut_mask, rate.fine_delta, half_range);

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                unsigned m_loc = unsigned(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_loc < td.count) {
                    size_t xr = moe_x_row_index(td.pair_begin + m_loc, sm_pids[m_loc], top_k, n_x_slots, x_is_sorted);
                    const uint16_t *xm = d_x16 + xr * x16_stride;
                    b0 = load_h2_guarded(xm, tc * 16u + 2u * t, nx_row);
                    b1 = load_h2_guarded(xm, tc * 16u + 2u * t + 8u, nx_row);
                }
                mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (unsigned pass = 0u; pass < PASSES; ++pass) {
            __syncthreads();
            #pragma unroll
            for (unsigned sub = 0u; sub < CH_STEP; ++sub) {
                unsigned ch = pass * CH_STEP + sub;
                unsigned m_off = sub * 8u;
                partials[warp][gid][m_off + 2u * t] = c[ch][0];
                partials[warp][gid][m_off + 2u * t + 1u] = c[ch][1];
                partials[warp][gid + 8u][m_off + 2u * t] = c[ch][2];
                partials[warp][gid + 8u][m_off + 2u * t + 1u] = c[ch][3];
            }
            __syncthreads();
            if (tid < 16u * PARTIAL_M) {
                unsigned r_loc = tid / PARTIAL_M;
                unsigned m_loc = tid % PARTIAL_M;
                unsigned m_glob = pass * 16u + m_loc;
                unsigned row = blockIdx.x * 16u + r_loc;
                if (m_glob < td.count && row < ny) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][r_loc][m_loc];
                    uint32_t p = sm_pids[m_glob];
                    uint32_t t_idx = p / top_k;
                    uint32_t s_idx = p - t_idx * top_k;
                    size_t xr_in = size_t(t_idx) * n_x_slots + size_t(s_idx % n_x_slots);
                    float xs = d_x_scales ? d_x_scales[xr_in] : 1.0f;
                    moe_write_y_f32(td.pair_begin + m_glob, p, top_k,
                                    row, pr_max, sum * w.scales[row] * xs, d_y_rot, d_y, y_slot_stride, y_token_stride);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) moe_grouped_w8a8_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr int N_CHUNKS = 8; /* BM = 64 */
    constexpr unsigned PARTIAL_M = 16u;
    constexpr unsigned CH_STEP = 2u;
    constexpr unsigned PASSES = 4u;
    __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    __shared__ int32_t partials[WARPS][16][PARTIAL_M];
    __shared__ uint32_t sm_pids[64];

    uint32_t num_tiles = d_bucket_count[0];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[0];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            load_lut_i8_signed_smem<gemv_threads>(lut_signed, w);
            prev_slot = td.slot;
        }
        if (tid < td.count) sm_pids[tid] = d_pair_ids[td.pair_begin + tid];
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned n_coarse = nc >> 1;
        int half_step = fb ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
        int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
        unsigned tiles = w.pc / 16u;

        int32_t c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0;
        }

        for (unsigned tc2 = warp * 2u; tc2 < tiles; tc2 += WARPS * 2u) {
            const uint32_t *words0 = reinterpret_cast<const uint32_t *>(
                w.payload + rate.byte_offset + size_t(tc2) * rate.tile_bytes);
            uint32_t w_lane0 = load_coarse_word_warp_t<0>(words0, n_coarse, lane);
            FineWarpWords fw0 = fb ? load_fine_warp_t<-1>(words0 + n_coarse, fb, lane) : FineWarpWords{};
            unsigned s0_lo = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * gid + 2u * t);
            unsigned s0_hi = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * gid + 2u * t + 1u);
            unsigned s1_lo = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * (gid + 8u) + 2u * t);
            unsigned s1_hi = extract_state_warp_t<0>(w_lane0, nc, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

            uint16_t p0_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s0_lo, fw0, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p0_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s0_hi, fw0, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p1_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s1_lo, fw0, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p1_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s1_hi, fw0, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint32_t a0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
            uint32_t a1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);

            uint32_t a2 = 0u, a3 = 0u;
            if (tc2 + 1u < tiles) {
                const uint32_t *words1 = reinterpret_cast<const uint32_t *>(
                    w.payload + rate.byte_offset + size_t(tc2 + 1u) * rate.tile_bytes);
                uint32_t w_lane1 = load_coarse_word_warp_t<0>(words1, n_coarse, lane);
                FineWarpWords fw1 = fb ? load_fine_warp_t<-1>(words1 + n_coarse, fb, lane) : FineWarpWords{};
                unsigned s2_lo = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * gid + 2u * t);
                unsigned s2_hi = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * gid + 2u * t + 1u);
                unsigned s3_lo = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * (gid + 8u) + 2u * t);
                unsigned s3_hi = extract_state_warp_t<0>(w_lane1, nc, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

                uint16_t p2_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s2_lo, fw1, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p2_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s2_hi, fw1, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p3_lo = decode_mma_i8_pair_u16<-1>(lut_signed, s3_lo, fw1, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p3_hi = decode_mma_i8_pair_u16<-1>(lut_signed, s3_hi, fw1, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
                a2 = uint32_t(p2_lo) | (uint32_t(p2_hi) << 16);
                a3 = uint32_t(p3_lo) | (uint32_t(p3_hi) << 16);
            }

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                unsigned m_loc = unsigned(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_loc < td.count) {
                    size_t xr = moe_x_row_index(td.pair_begin + m_loc, sm_pids[m_loc], top_k, n_x_slots, x_is_sorted);
                    const int8_t *qm = q_x + xr * k_pad32 + tc2 * 16u + 4u * t;
                    b0 = *reinterpret_cast<const uint32_t *>(qm);
                    b1 = *reinterpret_cast<const uint32_t *>(qm + 16u);
                }
                mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (unsigned pass = 0u; pass < PASSES; ++pass) {
            __syncthreads();
            #pragma unroll
            for (unsigned sub = 0u; sub < CH_STEP; ++sub) {
                unsigned ch = pass * CH_STEP + sub;
                unsigned m_off = sub * 8u;
                partials[warp][gid][m_off + 2u * t] = c[ch][0];
                partials[warp][gid][m_off + 2u * t + 1u] = c[ch][1];
                partials[warp][gid + 8u][m_off + 2u * t] = c[ch][2];
                partials[warp][gid + 8u][m_off + 2u * t + 1u] = c[ch][3];
            }
            __syncthreads();
            if (tid < 16u * PARTIAL_M) {
                unsigned r_loc = tid / PARTIAL_M;
                unsigned m_loc = tid % PARTIAL_M;
                unsigned m_glob = pass * 16u + m_loc;
                unsigned row = blockIdx.x * 16u + r_loc;
                if (m_glob < td.count && row < ny) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += float(partials[k][r_loc][m_loc]);
                    size_t xr = moe_x_row_index(td.pair_begin + m_glob, sm_pids[m_glob], top_k, n_x_slots, x_is_sorted);
                    float row_scale = w.scales[row] * ftq_internal::FTQ_INT8_DYADIC_SCALE;
                    moe_write_y_f32(td.pair_begin + m_glob, sm_pids[m_glob], top_k,
                                    row, pr_max, sum * row_scale * x_scales[xr],
                                    d_y_rot, d_y, y_slot_stride, y_token_stride);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) moe_grouped_simt_f32_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride, unsigned cols,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr unsigned BM = 16u;
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][BM][16];
    __shared__ uint32_t sm_pids[BM];
    __shared__ size_t sm_x_offs[BM];

    uint32_t num_tiles = d_bucket_count[2];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[2];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
            const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
            uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
            for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
            prev_slot = td.slot;
        }
        if (tid < td.count) {
            uint32_t p = d_pair_ids[td.pair_begin + tid];
            sm_pids[tid] = p;
            if (x_is_sorted) {
                sm_x_offs[tid] = size_t(td.pair_begin + tid) * size_t(x_token_stride);
            } else {
                uint32_t t = p / top_k;
                uint32_t s = p - t * top_k;
                uint32_t sx = s % n_x_slots;
                sm_x_offs[tid] = size_t(ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride);
            }
        }
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned tw = rate.tile_bytes / 4u;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
        unsigned tiles = w.pc / 16u;
        unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;
        float center = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;

        float acc[BM];
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] = 0.0f;

        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<0, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16u < nx_row) {
                unsigned valid = min(16u, nx_row - tc * 16u);
                float2 w2[8];
                #pragma unroll
                for (unsigned i = 0u; i < 8u; ++i) {
                    w2[i] = emit(lut_sm, states[i], w.lut_shift, w.lut_mask);
                    if (fb) {
                        w2[i].x += rate.fine_delta * (float(fine_code(planes, fb, 2u * i)) - center);
                        w2[i].y += rate.fine_delta * (float(fine_code(planes, fb, 2u * i + 1u)) - center);
                    }
                }
                #pragma unroll
                for (unsigned m = 0u; m < BM; ++m) {
                    if (m < td.count) {
                        const float *xm = d_x + sm_x_offs[m] + tc * 16u;
                        #pragma unroll
                        for (unsigned i = 0u; i < 8u; ++i) {
                            if (2u * i < valid) acc[m] = fmaf(w2[i].x, xm[2u * i], acc[m]);
                            if (2u * i + 1u < valid) acc[m] = fmaf(w2[i].y, xm[2u * i + 1u], acc[m]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] += __shfl_xor_sync(full, acc[m], 16);
        __syncthreads();
        if (lane < 16u) {
            #pragma unroll
            for (unsigned m = 0u; m < BM; ++m) partials[warp][m][r] = acc[m];
        }
        __syncthreads();
        if (tid < BM * 16u) {
            unsigned m = tid >> 4;
            unsigned r_out = tid & 15u;
            unsigned row = blockIdx.x * 16u + r_out;
            if (m < td.count && row < ny) {
                float sum = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][m][r_out];
                moe_write_y_f32(td.pair_begin + m, sm_pids[m], top_k,
                                row, pr_max, sum * w.scales[row],
                                d_y_rot, d_y, y_slot_stride, y_token_stride);
            }
        }
    }
}

__global__ void moe_fwht_post_sorted_f32_kernel(
    const uint32_t *d_num_valid, uint32_t top_k,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_out,
    const float *d_y_rot, unsigned pr_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    uint32_t n_valid = *d_num_valid;
    size_t bpr = (size_t(pr_max) + 127u) / 128u;
    size_t total_blocks = size_t(n_valid) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pos = uint32_t(b / bpr);
        size_t sb = b - size_t(pos) * bpr;
        size_t row_base = sb * 128u;
        uint32_t slot = d_pair_slots[pos];
        const uint8_t *signs = d_signs_out[slot];
        if (row_base >= rows && !signs) continue;
        uint32_t p = d_pair_ids[pos];
        float *y_slot = d_y + ptrdiff_t(p / top_k) * y_token_stride + ptrdiff_t(p % top_k) * y_slot_stride;
        const float *in_blk = d_y_rot + size_t(pos) * pr_max + row_base;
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

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32, cudaStream_t stream);


static_assert(sizeof(ftq_moe_gemm_desc) == 72u, "ftq_moe_gemm_desc v1 layout must remain 72 bytes");

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32, cudaStream_t stream) {
    float *d_x_rot_f32 = x_pre_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += x_pre_aligned;
    int8_t *d_qx = qx_aligned ? reinterpret_cast<int8_t *>(work_cursor) : nullptr; work_cursor += qx_aligned;
    float *d_xsc = xsc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += xsc_aligned;
    uint16_t *d_x16 = x16_aligned ? reinterpret_cast<uint16_t *>(work_cursor) : nullptr; work_cursor += x16_aligned;
    float *d_f16_sc = f16_sc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_sc_aligned;
    float *d_f16_inv = f16_inv_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_inv_aligned;
    float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr;

    const bool write_rot_out = (tbl->has_rot_out || overlap);
    const bool x_is_sorted = tbl->has_rot_in;

    if (need_f16_mma) {
        size_t n_x_rows = size_t(n_tokens) * size_t(n_x_slots);
        const float safe_limit = tbl->has_rot_in ? 5789.0f : 65504.0f;
        moe_compute_fp16_scales_kernel<<<grid(n_x_rows), gemv_threads, 0, stream>>>(
            d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride,
            tbl->cols, safe_limit, d_f16_sc, d_f16_inv);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (tbl->has_rot_in) {
        size_t total_blks = size_t(n_max_active) * size_t(tbl->pc_max / 128u);
        moe_prep_sorted_rot_in_kernel<<<grid((total_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, d_bucket_count, top_k, n_x_slots,
            d_pair_ids, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
            d_x, x_slot_stride, x_token_stride, tbl->cols, tbl->pc_max,
            d_f16_sc, d_f16_inv, d_x_rot_f32, d_x16);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (want_w8a8) {
            unsigned qblocks = std::min<unsigned>(n_max_active, 65535u);
            moe_quantize_sorted_i8_kernel<<<qblocks, gemv_threads, 0, stream>>>(
                d_num_valid, d_bucket_count, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
                d_x_rot_f32, tbl->pc_max, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    } else {
        uint32_t n_u = n_tokens * n_x_slots;
        if (want_w8a8) {
            moe_prep_unique_i8_kernel<<<dim3(n_u), gemv_threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        if (need_f16_mma) {
            size_t elems = size_t(n_u) * tbl->cols;
            moe_prep_unique_f16_kernel<<<grid((elems + threads - 1u) / threads), threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, tbl->cols, d_f16_inv, d_x16);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    }

    const unsigned tr_out = (write_rot_out ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
    const unsigned gy_cap = std::max<unsigned>(1u, uint32_t(ctx->sm_count) * 4u);
    const unsigned gy_tiles = std::max(1u, std::min<unsigned>(max_tiles_bound, std::min<unsigned>(gy_cap, 65535u)));
    const dim3 g_tiles(tr_out, gy_tiles);

    if (want_w8a8) {
        moe_grouped_w8a8_mma_kernel<<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_qx, k_pad32, d_xsc,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_f16_mma) {
        moe_grouped_f16_mma_kernel<<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_x16, x_is_sorted ? tbl->pc_max : tbl->cols, tbl->cols, d_f16_sc,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_simt) {
        const float *simt_x = x_is_sorted ? d_x_rot_f32 : d_x;
        ptrdiff_t simt_x_slot_s = x_is_sorted ? ptrdiff_t(tbl->pc_max) : x_slot_stride;
        ptrdiff_t simt_x_tok_s = x_is_sorted ? ptrdiff_t(tbl->pc_max) : x_token_stride;
        moe_grouped_simt_f32_kernel<<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            simt_x, simt_x_slot_s, simt_x_tok_s, tbl->cols,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (write_rot_out) {
        size_t total_out_blks = size_t(n_max_active) * ((size_t(tbl->pr_max) + 127u) / 128u);
        moe_fwht_post_sorted_f32_kernel<<<grid((total_out_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, top_k,
            d_pair_ids, d_pair_slots, tbl->d_signs_out.p,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

} // namespace

extern "C" {

ftq_status ftq_cuda_moe_gemm_f32_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    const int32_t *d_ids, const int32_t *d_expert_to_slot,
    const float *d_x, float *d_y, void *cuda_stream) {
    if (!desc) return FTQ_E_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_E_ABI_MISMATCH;
    }
    const uint8_t *raw_desc = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = sizeof(ftq_moe_gemm_desc); i < desc->struct_size; ++i) {
        if (raw_desc[i] != 0u) return FTQ_E_UNSUPPORTED;
    }
    const uint32_t flags = desc->flags;
    if ((flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_MOE_SKIP_MISSING | FTQ_GEMM_ALLOW_FP16)) != 0u) {
        return FTQ_E_UNSUPPORTED;
    }
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, tbl, guard));

    if ((d_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_E_INVALID_ARG;
    if ((desc->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_E_BAD_ALIGNMENT;
    }

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical_experts = desc->n_logical_experts;
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_E_INVALID_ARG;
    if (!d_ids || !d_x || !d_y) return FTQ_E_INVALID_ARG;

    const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
    const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
    if (ids_tok_b < ids_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
    if (x_slot_b < x_slot_min_b) return FTQ_E_INVALID_ARG;
    if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
    if (x_tok_b < x_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t y_slot_min_b = uint64_t(tbl->rows) * sizeof(float);
    const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : y_slot_min_b;
    if (y_slot_b < y_slot_min_b) return FTQ_E_INVALID_ARG;
    if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
    const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : y_tok_min_b;
    if (y_tok_b < y_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t ids_slot_e = ids_slot_b / sizeof(int32_t);
    const uint64_t ids_tok_e = ids_tok_b / sizeof(int32_t);
    const uint64_t x_slot_e = x_slot_b / sizeof(float);
    const uint64_t x_tok_e = x_tok_b / sizeof(float);
    const uint64_t y_slot_e = y_slot_b / sizeof(float);
    const uint64_t y_tok_e = y_tok_b / sizeof(float);
    if (ids_slot_e > uint64_t(PTRDIFF_MAX) || ids_tok_e > uint64_t(PTRDIFF_MAX) ||
        x_slot_e > uint64_t(PTRDIFF_MAX) || x_tok_e > uint64_t(PTRDIFF_MAX) ||
        y_slot_e > uint64_t(PTRDIFF_MAX) || y_tok_e > uint64_t(PTRDIFF_MAX)) {
        return FTQ_E_BAD_SHAPE;
    }

    uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
    uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
    uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
    if ((n_tokens > 1u &&
         (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b))) {
        return FTQ_E_BAD_SHAPE;
    }
    const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
    const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
    if ((uint64_t(n_tokens - 1u) * ids_tok_e + uint64_t(top_k - 1u) * ids_slot_e) > uint64_t(PTRDIFF_MAX) ||
        (span_x_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_y_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) {
        return FTQ_E_BAD_SHAPE;
    }

    const ptrdiff_t ids_slot_s = ptrdiff_t(ids_slot_e);
    const ptrdiff_t ids_tok_s = ptrdiff_t(ids_tok_e);
    const ptrdiff_t x_slot_s = ptrdiff_t(x_slot_e);
    const ptrdiff_t x_tok_s = ptrdiff_t(x_tok_e);
    const ptrdiff_t y_slot_s = ptrdiff_t(y_slot_e);
    const ptrdiff_t y_tok_s = ptrdiff_t(y_tok_e);

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) || n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_E_BAD_SHAPE;
    }
    const uint32_t n_pairs = uint32_t(n_pairs_sz);
    const bool overlap = ftq_internal::ranges_overlap(d_x, span_x_b, d_y, span_y_b);
    const bool skip_missing = (flags & FTQ_MOE_SKIP_MISSING) != 0u;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    /* Fast Decode Path (n_tokens <= 4, n_pairs <= 64, non-overlapping): pure-F32 direct fused GEMV. */
    if (n_tokens <= 4u && n_pairs <= 64u && !overlap) {
        size_t x_rot_aligned = 0u, y_rot_aligned = 0u;
        if (tbl->has_rot_in) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb) ||
                !align256_size(xb, &x_rot_aligned)) return FTQ_E_BAD_SHAPE;
        }
        if (tbl->has_rot_out) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb) ||
                !align256_size(yb, &y_rot_aligned)) return FTQ_E_BAD_SHAPE;
        }
        size_t total_b = 0u;
        if (!ftq_internal::safe_add_size(x_rot_aligned, y_rot_aligned, &total_b)) return FTQ_E_BAD_SHAPE;
        void *tmp_raw = nullptr;
        if (total_b > 0u) FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_b, stream));
        float *d_x_rot = x_rot_aligned ? static_cast<float *>(tmp_raw) : nullptr;
        float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + x_rot_aligned) : nullptr;

        auto enqueue_dec = [&]() -> ftq_status {
            if (tbl->has_rot_in) {
                size_t in_blks = size_t(n_pairs) * size_t(tbl->pc_max / 128u);
                moe_fwht_pre_pairs_f32_kernel<<<grid((in_blks + 3u) / 4u), threads, 0, stream>>>(
                    n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                    tbl->d_signs_in.p, tbl->d_experts.p,
                    d_x, x_slot_s, x_tok_s, tbl->cols, tbl->pc_max, d_x_rot);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            unsigned tr_dec = (tbl->has_rot_out ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
            moe_gemv_f32_kernel<<<dim3(tr_dec, n_pairs), gemv_threads, 0, stream>>>(
                n_pairs, top_k, n_x_slots, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
                d_x, x_slot_s, x_tok_s, d_x_rot, tbl->pc_max,
                d_y, y_slot_s, y_tok_s, d_y_rot, tbl->pr_max,
                tbl->rows, tbl->cols, skip_missing);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            if (tbl->has_rot_out) {
                size_t out_blks = size_t(n_pairs) * size_t(tbl->pr_max / 128u);
                moe_fwht_post_pairs_f32_kernel<<<grid((out_blks + 3u) / 4u), threads, 0, stream>>>(
                    n_pairs, top_k, tbl->max_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, tbl->d_signs_out.p,
                    d_y_rot, tbl->pr_max, d_y, y_slot_s, y_tok_s, tbl->rows, skip_missing);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            return FTQ_OK;
        };
        ftq_status res = enqueue_dec();
        ftq_status cl = tmp_raw ? free_scratch_async(ctx, tmp_raw, stream) : FTQ_OK;
        return res == FTQ_OK ? cl : res;
    }

    /* Prefill Grouped Path (zero host sync): 3-tier W8A8 -> FP16 MMA -> F32 SIMT per slot */
    const unsigned k_pad32 = (tbl->pc_max + 31u) & ~31u;
    if (k_pad32 < tbl->pc_max) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((flags & FTQ_GEMM_ALLOW_W8A8) != 0u) && (tbl->sm_major >= 8) &&
                           (k_pad32 <= 1048576u) && tbl->any_w8a8_eligible && (n_pairs >= 16u);
    const bool allow_f16_mma = ((flags & FTQ_GEMM_ALLOW_FP16) != 0u) && (tbl->sm_major >= 8) &&
                               tbl->any_fp16_mma_safe && (n_pairs >= 5u);
    const bool need_f16_mma = allow_f16_mma;
    const bool need_simt = true;
    const bool large_slots = (tbl->max_slots > 1024u);
    const uint64_t max_tiles_u64 = std::min<uint64_t>(
        uint64_t(n_pairs),
        uint64_t(n_pairs / 16u) + uint64_t(std::min<uint32_t>(tbl->max_slots, n_pairs)));
    const uint32_t max_tiles = uint32_t(std::max<uint64_t>(1ull, max_tiles_u64));

    size_t meta_aligned = 0u, pids_aligned = 0u, pslots_aligned = 0u, tiles_aligned = 0u, lg_aux_aligned = 0u;
    size_t x_pre_aligned = 0u, qx_aligned = 0u, xsc_aligned = 0u, x16_aligned = 0u;
    size_t f16_sc_aligned = 0u, f16_inv_aligned = 0u, y_rot_aligned = 0u;
    if (!align256_size(8u * sizeof(uint32_t), &meta_aligned) ||
        !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pids_aligned) ||
        !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pslots_aligned) ||
        !align256_size(size_t(max_tiles) * sizeof(MoeTileDesc), &tiles_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    if (large_slots && !align256_size(size_t(tbl->max_slots) * 3u * sizeof(uint32_t), &lg_aux_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    const size_t x_rows_cap = tbl->has_rot_in ? size_t(n_pairs) : (size_t(n_tokens) * size_t(n_x_slots));
    const unsigned x16_stride = tbl->has_rot_in ? tbl->pc_max : tbl->cols;
    if (tbl->has_rot_in && (want_w8a8 || need_simt)) {
        size_t xb = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(tbl->pc_max) * sizeof(float), &xb) ||
            !align256_size(xb, &x_pre_aligned)) return FTQ_E_BAD_SHAPE;
    }
    if (want_w8a8) {
        size_t qxe = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(k_pad32), &qxe) ||
            !align256_size(qxe, &qx_aligned) ||
            !align256_size(x_rows_cap * sizeof(float), &xsc_aligned)) return FTQ_E_BAD_SHAPE;
    }
    if (need_f16_mma) {
        size_t x16e = 0u, f16_sc_b = 0u;
        const size_t n_x_rows_u = size_t(n_tokens) * size_t(n_x_slots);
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(x16_stride) * sizeof(uint16_t), &x16e) ||
            !align256_size(x16e, &x16_aligned) ||
            !ftq_internal::safe_mul_size(n_x_rows_u, sizeof(float), &f16_sc_b) ||
            !align256_size(f16_sc_b, &f16_sc_aligned)) return FTQ_E_BAD_SHAPE;
        f16_inv_aligned = f16_sc_aligned;
    }
    if (tbl->has_rot_out || overlap) {
        size_t yrb = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max) * sizeof(float), &yrb) ||
            !align256_size(yrb, &y_rot_aligned)) return FTQ_E_BAD_SHAPE;
    }

    size_t total_b = 0u;
    size_t parts[] = {meta_aligned, pids_aligned, pslots_aligned, tiles_aligned, lg_aux_aligned,
                      x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned, y_rot_aligned};
    for (size_t sz : parts) {
        if (!ftq_internal::safe_add_size(total_b, sz, &total_b)) return FTQ_E_BAD_SHAPE;
    }
    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_b, stream));
    uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
    uint32_t *d_meta = reinterpret_cast<uint32_t *>(cur); cur += meta_aligned;
    uint32_t *d_bucket_begin = d_meta;
    uint32_t *d_bucket_count = d_meta + 3;
    uint32_t *d_num_valid = d_meta + 6;
    uint32_t *d_pair_ids = reinterpret_cast<uint32_t *>(cur); cur += pids_aligned;
    uint32_t *d_pair_slots = reinterpret_cast<uint32_t *>(cur); cur += pslots_aligned;
    MoeTileDesc *d_tiles = reinterpret_cast<MoeTileDesc *>(cur); cur += tiles_aligned;
    uint32_t *d_lg_aux = lg_aux_aligned ? reinterpret_cast<uint32_t *>(cur) : nullptr; cur += lg_aux_aligned;

    auto enqueue_grp = [&]() -> ftq_status {
        if (!large_slots) {
            moe_plan_tiles_small_kernel<<<1u, 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
                want_w8a8, allow_f16_mma,
                d_pair_ids, d_pair_slots, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
        } else {
            uint32_t *d_cnt = d_lg_aux;
            uint32_t *d_offs = d_lg_aux + tbl->max_slots;
            uint32_t *d_curs = d_lg_aux + size_t(tbl->max_slots) * 2u;
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_cnt, 0, size_t(tbl->max_slots) * sizeof(uint32_t), stream));
            moe_hist_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_cnt);
            moe_scan_emit_large_kernel<<<1u, 1u, 0, stream>>>(
                tbl->max_slots, d_cnt, tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
                want_w8a8, allow_f16_mma, d_offs, d_curs, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
            moe_scatter_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_curs, d_pair_ids, d_pair_slots);
        }
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

        FTQ_RETURN_IF_ERROR(run_moe_grouped_dispatch(
            ctx, tbl, n_pairs, max_tiles, top_k, n_x_slots, n_tokens, overlap,
            d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s,
            want_w8a8, need_f16_mma, need_simt, d_tiles, d_bucket_begin, d_bucket_count,
            d_num_valid, d_pair_ids, d_pair_slots,
            cur, x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned,
            y_rot_aligned, k_pad32, stream));

        if (!skip_missing) {
            moe_zero_skipped_f32_kernel<<<grid(n_pairs), threads, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                d_y, y_slot_s, y_tok_s, tbl->rows);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        return FTQ_OK;
    };
    ftq_status res = enqueue_grp();
    ftq_status cl = free_scratch_async(ctx, tmp_raw, stream);
    return res == FTQ_OK ? cl : res;
}

} // extern "C"
