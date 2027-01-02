// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"
#include "ftq_cuda_gemv_rates.cuh"
#include "ftq_cuda_moe_prefill_fast.cuh"

using namespace ftq_cuda_internal;

namespace {

using MoeTileDesc = ftq_cuda_internal::MoePrefillFastTile;

/* ---------- MoE Prefill Grouped Planner & Kernels ---------- */

__device__ __forceinline__ uint8_t select_slot_bucket(
    uint32_t slot, uint32_t count, bool want_w8a8, bool allow_f16_mma,
    bool all_w8_fast, bool all_f16_fast, bool force_prefill,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok) {
    if (all_w8_fast) return 0u;
    if (all_f16_fast) return 1u;
    if (want_w8a8 && d_slot_w8a8_ok[slot] && count >= (force_prefill ? 1u : 8u)) return 0u;
    if (allow_f16_mma && d_slot_fp16_mma_ok[slot] && count >= (force_prefill ? 1u : 5u)) return 1u;
    return 2u;
}

__device__ __forceinline__ uint32_t bucket_tile_m(uint8_t b, uint32_t mma_tile_m) {
    return (b == 2u) ? 16u : mma_tile_m;
}

__device__ __forceinline__ uint32_t block_inclusive_scan_256(
    uint32_t val, uint32_t *sm_warp, unsigned warp, unsigned lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= unsigned(off)) val += n;
    }
    if (lane == 31u) sm_warp[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wt = (lane < 8u) ? sm_warp[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= unsigned(off)) wt += n;
        }
        if (lane < 8u) sm_warp[lane] = wt;
    }
    __syncthreads();
    return ((warp > 0u) ? sm_warp[warp - 1u] : 0u) + val;
}

__device__ __forceinline__ uint64_t block_inclusive_scan_256_u64(
    uint64_t val, uint64_t *sm_warp, unsigned warp, unsigned lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint64_t n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= unsigned(off)) val += n;
    }
    if (lane == 31u) sm_warp[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        uint64_t wt = (lane < 8u) ? sm_warp[lane] : 0ull;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint64_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= unsigned(off)) wt += n;
        }
        if (lane < 8u) sm_warp[lane] = wt;
    }
    __syncthreads();
    return ((warp > 0u) ? sm_warp[warp - 1u] : 0ull) + val;
}

/* Fast single-CTA histogram + parallel exclusive scan + pair scatter + tile emission for max_slots <= 1024. */
__global__ void __launch_bounds__(256) moe_plan_tiles_small_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts, uint32_t mma_tile_m,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma, bool all_w8_fast, bool all_f16_fast, bool force_prefill,
    uint8_t *d_slot_bucket,
    uint32_t *d_pair_ids, uint32_t *d_pair_slots,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    __shared__ uint32_t sm_counts[1024];
    __shared__ uint32_t sm_offs[1024];
    __shared__ uint32_t sm_tile_offs[1024];
    __shared__ uint8_t sm_bucket[1024];
    __shared__ uint32_t sm_b_beg[3];
    __shared__ uint32_t sm_warp[8];
    __shared__ uint64_t sm_warp64[8];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool ids_contig = (ids_tok_stride == ptrdiff_t(top_k) * ids_slot_stride);

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        sm_counts[e] = 0u;
    }
    __syncthreads();

    int16_t my_slots[16];
    unsigned my_n = 0u;
    for (uint32_t p = tid; p < n_pairs; p += 256u) {
        int32_t id_val = ids_contig
            ? d_ids[ptrdiff_t(p) * ids_slot_stride]
            : d_ids[ptrdiff_t(p / top_k) * ids_tok_stride + ptrdiff_t(p % top_k) * ids_slot_stride];
        int32_t slot = resolve_moe_slot(id_val, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (n_pairs <= 4096u) my_slots[my_n++] = int16_t(slot);
        if (slot >= 0) atomicAdd(&sm_counts[slot], 1u);
    }
    __syncthreads();

    uint32_t p_acc = 0u;
    uint32_t bt[3] = {0u, 0u, 0u};
    const bool fast_single_bucket = all_w8_fast || all_f16_fast;
    const uint8_t fast_b = all_w8_fast ? 0u : 1u;
    const uint32_t fast_tm = bucket_tile_m(fast_b, mma_tile_m);
    for (uint32_t base = 0u; base < max_slots; base += 256u) {
        uint32_t e = base + tid;
        bool act = (e < max_slots);
        uint32_t c = act ? sm_counts[e] : 0u;
        if (fast_single_bucket) {
            uint32_t nt = (act && c) ? ((c + fast_tm - 1u) / fast_tm) : 0u;
            uint64_t packed = (uint64_t(nt) << 32) | uint64_t(c);
            uint64_t inc_p = block_inclusive_scan_256_u64(packed, sm_warp64, warp, lane);
            uint64_t chunk_p = sm_warp64[7];
            __syncthreads();
            uint32_t inc_c = uint32_t(inc_p);
            uint32_t inc_t = uint32_t(inc_p >> 32);
            if (act) {
                sm_offs[e] = p_acc + inc_c - c;
                sm_bucket[e] = fast_b;
                sm_tile_offs[e] = bt[fast_b] + inc_t - nt;
            }
            p_acc += uint32_t(chunk_p);
            bt[fast_b] += uint32_t(chunk_p >> 32);
        } else {
            uint8_t b = act ? select_slot_bucket(e, c, want_w8a8, allow_f16_mma, false, false, force_prefill,
                                                 d_slot_w8a8_ok, d_slot_fp16_mma_ok) : 0u;
            uint32_t tm = bucket_tile_m(b, mma_tile_m);
            uint32_t nt = (act && c) ? ((c + tm - 1u) / tm) : 0u;

            uint32_t inc_c = block_inclusive_scan_256(c, sm_warp, warp, lane);
            uint32_t chunk_c = sm_warp[7];
            __syncthreads();
            uint32_t inc_0 = block_inclusive_scan_256((b == 0u) ? nt : 0u, sm_warp, warp, lane);
            uint32_t chunk_0 = sm_warp[7];
            __syncthreads();
            uint32_t inc_1 = block_inclusive_scan_256((b == 1u) ? nt : 0u, sm_warp, warp, lane);
            uint32_t chunk_1 = sm_warp[7];
            __syncthreads();
            uint32_t inc_2 = block_inclusive_scan_256((b == 2u) ? nt : 0u, sm_warp, warp, lane);
            uint32_t chunk_2 = sm_warp[7];
            __syncthreads();

            if (act) {
                sm_offs[e] = p_acc + inc_c - c;
                sm_bucket[e] = b;
                uint32_t t_off = (b == 0u) ? (bt[0] + inc_0 - nt)
                                           : ((b == 1u) ? (bt[1] + inc_1 - nt) : (bt[2] + inc_2 - nt));
                sm_tile_offs[e] = t_off;
            }
            p_acc += chunk_c;
            bt[0] += chunk_0;
            bt[1] += chunk_1;
            bt[2] += chunk_2;
        }
    }
    if (tid == 0u) {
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
    my_n = 0u;
    for (uint32_t p = tid; p < n_pairs; p += 256u) {
        int32_t slot;
        if (n_pairs <= 4096u) {
            slot = int32_t(my_slots[my_n++]);
        } else {
            int32_t id_val = ids_contig
                ? d_ids[ptrdiff_t(p) * ids_slot_stride]
                : d_ids[ptrdiff_t(p / top_k) * ids_tok_stride + ptrdiff_t(p % top_k) * ids_slot_stride];
            slot = resolve_moe_slot(id_val, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        }
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&sm_offs[slot], 1u);
            d_pair_ids[pos] = p;
            if (d_pair_slots) d_pair_slots[pos] = uint32_t(slot);
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        d_slot_bucket[e] = sm_bucket[e];
        uint32_t c = sm_counts[e];
        if (!c) continue;
        uint8_t b = sm_bucket[e];
        uint32_t tm = bucket_tile_m(b, mma_tile_m);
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
    uint32_t max_slots, uint32_t mma_tile_m, const uint32_t *d_counts,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma, bool all_w8_fast, bool all_f16_fast, bool force_prefill,
    uint32_t *d_offs, uint32_t *d_cursors,
    uint8_t *d_slot_bucket,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t bt[3] = {0u, 0u, 0u};
    uint32_t p_acc = 0u;
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        d_offs[e] = p_acc;
        d_cursors[e] = p_acc;
        p_acc += c;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast, force_prefill,
                                       d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        d_slot_bucket[e] = b;
        uint32_t tm = bucket_tile_m(b, mma_tile_m);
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
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast, force_prefill,
                                       d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        uint32_t tm = bucket_tile_m(b, mma_tile_m);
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
            if (d_pair_slots) d_pair_slots[pos] = uint32_t(slot);
        }
    }
}

__global__ void moe_zero_skipped_f32_kernel(
    const uint32_t *d_num_valid, uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    if (*d_num_valid == n_pairs) return;
    for (uint64_t p = blockIdx.x; p < uint64_t(n_pairs); p += gridDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) continue;
        float *y_slot = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        for (size_t r = threadIdx.x; r < size_t(rows); r += blockDim.x) y_slot[r] = 0.0f;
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
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    for (uint64_t row_id = blockIdx.x; row_id < n_rows; row_id += gridDim.x) {
        uint64_t t = row_id / n_x_slots;
        uint64_t sx = row_id - t * n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        unsigned local_mx_bits = 0u;
        bool local_nf = false;
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            float v = x_row[c];
            if (!isfinite(v)) local_nf = true;
            else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(__uint_as_float(mx_bits), safe_limit, sc, inv);
                d_scales[row_id] = sc;
                d_inv_scales[row_id] = inv;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) moe_prep_unique_f16_fused_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, float safe_limit, float *d_scales, uint16_t *d_x16) {
    if (d_bucket_count[1] == 0u) return;
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    __shared__ float sm_inv;
    const uint64_t n_rows = uint64_t(n_tokens) * uint64_t(n_x_slots);
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint64_t row_id = blockIdx.x; row_id < n_rows; row_id += gridDim.x) {
        uint32_t t = uint32_t(row_id / n_x_slots);
        uint32_t sx = uint32_t(row_id - uint64_t(t) * n_x_slots);
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        const bool vec4 = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);

        unsigned local_mx_bits = 0u;
        bool local_nf = false;
        if (vec4) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
            const size_t n4 = cols >> 2;
            for (size_t i = tid; i < n4; i += gemv_threads) {
                float4 v = x4[i];
                if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) local_nf = true;
                else {
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.x);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.y);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.z);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.w);
                }
            }
        } else {
            for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
                float v = x_row[c];
                if (!isfinite(v)) local_nf = true;
                else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(__uint_as_float(mx_bits), safe_limit, sc, inv);
                d_scales[row_id] = sc;
                sm_inv = inv;
            }
        }
        __syncthreads();
        const float inv = sm_inv;
        uint16_t *dst_row = d_x16 + size_t(row_id) * cols;
        if (vec4 && ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u)) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
            uint2 *dst4 = reinterpret_cast<uint2 *>(dst_row);
            const size_t n4 = cols >> 2;
            for (size_t i = tid; i < n4; i += gemv_threads) {
                float4 v = x4[i];
                dst4[i] = make_uint2(pack_pair(v.x * inv, v.y * inv), pack_pair(v.z * inv, v.w * inv));
            }
        } else {
            for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
                write_value(dst_row + c, x_row[c] * inv);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) moe_prep_unique_i8_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned k_pad32, int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    __shared__ unsigned sm_warp_mx_bits[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_mx;
    __shared__ int sm_has_nan;
    const uint64_t n_rows = uint64_t(n_tokens) * uint64_t(n_x_slots);
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint64_t row_id = blockIdx.x; row_id < n_rows; row_id += gridDim.x) {
        uint32_t t = uint32_t(row_id / n_x_slots);
        uint32_t sx = uint32_t(row_id - uint64_t(t) * n_x_slots);
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        const bool vec4 = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);

        unsigned local_mx_bits = 0u;
        bool local_nan = false;
        if (vec4) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
            const size_t n4 = cols >> 2;
            for (size_t i = tid; i < n4; i += gemv_threads) {
                float4 v = x4[i];
                if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) local_nan = true;
                else {
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.x);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.y);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.z);
                    local_mx_bits = max_f32_abs_bits(local_mx_bits, v.w);
                }
            }
        } else {
            for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
                float v = x_row[c];
                if (isnan(v)) local_nan = true;
                else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                float mx = __uint_as_float(mx_bits);
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[row_id] = __uint_as_float(0x7fc00000u);
                    sm_mx = 0.0f;
                } else {
                    float scale = sym_i8_scale_from_amax(mx);
                    x_scales[row_id] = scale;
                    sm_mx = mx;
                }
            }
        }
        __syncthreads();
        const float amax = sm_has_nan ? 0.0f : sm_mx;
        int8_t *q_row = q_x + size_t(row_id) * k_pad32;
        if (vec4 && !sm_has_nan) {
            const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
            const size_t n4 = cols >> 2;
            for (size_t i = tid; i < size_t(k_pad32 >> 2); i += gemv_threads) {
                uint32_t packed = 0u;
                if (i < n4) {
                    float4 v = x4[i];
                    int8_t q0 = quantize_sym_i8(v.x, amax);
                    int8_t q1 = quantize_sym_i8(v.y, amax);
                    int8_t q2 = quantize_sym_i8(v.z, amax);
                    int8_t q3 = quantize_sym_i8(v.w, amax);
                    packed = uint32_t(uint8_t(q0)) |
                             (uint32_t(uint8_t(q1)) << 8) |
                             (uint32_t(uint8_t(q2)) << 16) |
                             (uint32_t(uint8_t(q3)) << 24);
                }
                reinterpret_cast<uint32_t *>(q_row)[i] = packed;
            }
        } else {
            for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
                uint32_t packed = 0u;
                if (!sm_has_nan) {
                    #pragma unroll
                    for (unsigned k = 0u; k < 4u; ++k) {
                        size_t col = c4 + k;
                        int8_t q = 0;
                        if (col < size_t(cols)) {
                            q = quantize_sym_i8(x_row[col], amax);
                        }
                        packed |= uint32_t(uint8_t(q)) << (8u * k);
                    }
                }
                *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
            }
        }
        __syncthreads();
    }
}

__global__ void moe_prep_sorted_rot_in_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, const uint8_t *d_slot_bucket,
    uint32_t top_k, uint32_t n_x_slots,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max,
    const float *d_f16_inv_scales, float *d_x_rot_f32, uint16_t *d_x_rot_f16) {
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
        const uint8_t bucket = d_slot_bucket[slot];
        const bool need_f32 = write_f32 && (bucket != 1u);
        const bool need_f16 = write_f16 && (bucket == 1u);
        if (!need_f32 && !need_f16) continue;
        const uint8_t *signs = d_signs_in[slot];
        unsigned target_pc = signs ? d_experts[slot].pc : ((cols + 15u) & ~15u);
        if (col_base >= target_pc) continue;

        uint32_t p = d_pair_ids[pos];
        uint32_t t = p / top_k;
        uint32_t s = p - t * top_k;
        uint32_t sx = s % n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        const size_t xr_in = size_t(t) * n_x_slots + size_t(sx);
        const float f16_inv = (need_f16 && d_f16_inv_scales) ? d_f16_inv_scales[xr_in] : 1.0f;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * k;
                size_t col = col_base + i;
                if (col < target_pc) {
                    float v = (col < cols) ? x_row[col] : 0.0f;
                    if (need_f32) d_x_rot_f32[size_t(pos) * pc_max + col] = v;
                    if (need_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col, v * f16_inv);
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
            if (need_f32) d_x_rot_f32[size_t(pos) * pc_max + col_base + i] = val;
            if (need_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col_base + i, val);
        }
    }
}

__global__ void __launch_bounds__(256) moe_quantize_sorted_i8_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, const uint8_t *d_slot_bucket,
    const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x_rot_f32, unsigned pc_max, unsigned cols, unsigned k_pad32,
    int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t n_valid = *d_num_valid;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint64_t pos = blockIdx.x; pos < uint64_t(n_valid); pos += gridDim.x) {
        uint32_t slot = d_pair_slots[pos];
        if (d_slot_bucket[slot] != 0u) continue;
        unsigned vcols = d_signs_in[slot] ? d_experts[slot].pc : cols;
        const float *x_row = d_x_rot_f32 + size_t(pos) * pc_max;
        unsigned local_mx_bits = 0u;
        bool local_nan = false;
        for (size_t c = tid; c < size_t(vcols); c += gemv_threads) {
            float v = x_row[c];
            if (isnan(v)) local_nan = true;
            else local_mx_bits = max_f32_abs_bits(local_mx_bits, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx_bits = max_u32_bits(local_mx_bits, __shfl_xor_sync(full, local_mx_bits, d));
        int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        __shared__ unsigned sm_warp_mx_bits[WARPS];
        __shared__ int sm_warp_nan[WARPS];
        __shared__ float sm_mx;
        __shared__ int sm_has_nan;
        if (lane == 0u) {
            sm_warp_mx_bits[warp] = local_mx_bits;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();
        if (tid < 32u) {
            unsigned mx_bits = (tid < WARPS) ? sm_warp_mx_bits[tid] : 0u;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx_bits = max_u32_bits(mx_bits, __shfl_xor_sync(full, mx_bits, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                float mx = __uint_as_float(mx_bits);
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[pos] = __uint_as_float(0x7fc00000u);
                    sm_mx = 0.0f;
                } else {
                    float scale = sym_i8_scale_from_amax(mx);
                    x_scales[pos] = scale;
                    sm_mx = mx;
                }
            }
        }
        __syncthreads();
        const float amax = sm_has_nan ? 0.0f : sm_mx;
        int8_t *q_row = q_x + size_t(pos) * k_pad32;
        for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
            uint32_t packed = 0u;
            if (!sm_has_nan) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    size_t col = c4 + k;
                    int8_t q = 0;
                    if (col < size_t(vcols)) {
                        q = quantize_sym_i8(x_row[col], amax);
                    }
                    packed |= uint32_t(uint8_t(q)) << (8u * k);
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

__device__ __forceinline__ void f16_cp_async_cg_16(void *smem_dst, const void *gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(gmem_src);
#endif
}

__device__ __forceinline__ void f16_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void f16_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template<int NC, int FB, int M_TILE>
__global__ void __launch_bounds__(256, (M_TILE <= 32) ? 3 : 2) moe_grouped_f16_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted, bool f16_acc_safe,
    const uint16_t *d_x16, unsigned x16_stride, unsigned cols, const float *d_x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    // A partial tag can silently turn the runtime tile stride into zero.
    static_assert((NC > 0 && FB >= 0) || (NC == 0 && FB == -1),
                  "Grouped FP16 MoE requires a complete or fully dynamic rate");
    constexpr int N_CHUNKS = M_TILE / 8;
    using FineH2Sm = typename std::conditional<(FB >= 1 && FB <= 4), FineStorageH2<FB>, FineStorageH2<0>>::type;
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ FineH2Sm fs_h2;
    alignas(16) __shared__ uint32_t sm_b[2][M_TILE][32];
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];
    __shared__ size_t sm_x_rows[M_TILE];

    uint32_t num_tiles = d_bucket_count[1];
    if (blockIdx.x >= num_tiles) return;
    uint32_t beg = d_bucket_begin[1];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    unsigned tr = blockIdx.y * WARPS + warp;

    MoeTileDesc td = d_tiles[beg + blockIdx.x];
    unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
    if (blockIdx.y * 128u >= ny) return;

    Weights w = d_experts[td.slot];
    {
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.lut_h2);
        uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
        const unsigned n_vec = (w.lut_mask + 1u) >> 2;
        for (unsigned i = tid; i < n_vec; i += gemv_threads) dst_lut[i] = src_lut[i];
        if constexpr (FB >= 1 && FB <= 4) {
            init_fine_tables_h2(fs_h2.ft, unsigned(FB), tid, w.fixed.fine_delta);
        }
    }
    if (tid < td.count) {
        uint32_t p = d_pair_ids[td.pair_begin + tid];
        uint32_t t_idx = p / top_k;
        uint32_t s_idx = p - t_idx * top_k;
        sm_x_rows[tid] = moe_x_row_index(td.pair_begin + tid, p, top_k, n_x_slots, x_is_sorted);
        size_t xr_in = size_t(t_idx) * n_x_slots + size_t(s_idx % n_x_slots);
        sm_x_scales[tid] = d_x_scales ? d_x_scales[xr_in] : 1.0f;
        sm_y_ptrs[tid] = d_y_rot ? (d_y_rot + size_t(td.pair_begin + tid) * pr_max)
                                 : (d_y + ptrdiff_t(t_idx) * y_token_stride + ptrdiff_t(s_idx) * y_slot_stride);
    }
    __syncthreads();

    const unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;
    const bool fast_x16 = (nx_row == w.pc) && ((x16_stride & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(d_x16) & 15u) == 0u);
    auto load_x16_to_smem = [&](uint32_t *dst, size_t x_row_idx, unsigned col_off) {
        if (col_off >= nx_row) {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const uint16_t *xp = d_x16 + x_row_idx * x16_stride + col_off;
        if (fast_x16 || (col_off + 8u <= nx_row && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u)) {
            f16_cp_async_cg_16(dst, xp);
            return;
        }
        uint16_t arr[8];
        #pragma unroll
        for (unsigned q = 0u; q < 8u; ++q) arr[q] = (col_off + q < nx_row) ? xp[q] : 0u;
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(arr);
    };
    auto load_b = [&](unsigned stage, unsigned k0) {
        if constexpr (M_TILE == 32) {
            const unsigned b_row = tid >> 3;
            const unsigned b_seg = tid & 7u;
            uint32_t *dst = &sm_b[stage][b_row][(b_seg ^ (b_row & 7u)) * 4u];
            if (b_row < td.count) {
                load_x16_to_smem(dst, sm_x_rows[b_row], k0 + b_seg * 8u);
            } else {
                *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const unsigned b_row = tid >> 2;
            const unsigned b_seg = tid & 3u;
            uint32_t *dst0 = &sm_b[stage][b_row][((b_seg * 2u) ^ (b_row & 7u)) * 4u];
            uint32_t *dst1 = &sm_b[stage][b_row][((b_seg * 2u + 1u) ^ (b_row & 7u)) * 4u];
            if (b_row < td.count) {
                const size_t x_row_idx = sm_x_rows[b_row];
                const unsigned col0 = k0 + b_seg * 16u;
                load_x16_to_smem(dst0, x_row_idx, col0);
                load_x16_to_smem(dst1, x_row_idx, col0 + 8u);
            } else {
                *reinterpret_cast<uint4 *>(dst0) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(dst1) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        f16_cp_async_commit();
    };

    unsigned cur = 0u;
    load_b(0u, 0u);
    f16_cp_async_wait_all();
    __syncthreads();

    const bool active_n = (tr * 16u < ny);
    TileRowRate rate{};
    unsigned fb = (FB >= 0) ? unsigned(FB) : 0u;
    unsigned nc = (NC > 0) ? unsigned(NC) : 0u;
    unsigned n_coarse = nc >> 1;
    unsigned tw = (NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : 0u;
    __half2 delta_h2 = __float2half2_rn(w.fixed.fine_delta);
    __half2 bias_h2 = __float2half2_rn(-w.fixed.fine_delta * (fb ? 0.5f * float((1u << fb) - 1u) : 0.0f));
    const uint32_t *row_words = nullptr;
    if (active_n) {
        if constexpr (NC > 0 && FB >= 0) {
            rate = w.fixed;
            rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
        } else {
            rate = tile_row_rate(w, tr);
            fb = rate.fine_bits;
            nc = rate.nc;
            n_coarse = nc >> 1;
            tw = rate.tile_bytes / 4u;
            float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
            delta_h2 = __float2half2_rn(rate.fine_delta);
            bias_h2 = __float2half2_rn(-rate.fine_delta * half_range);
        }
        row_words = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    }

    const unsigned tiles = w.pc / 16u;
    const unsigned active_chunks = (td.count + 7u) >> 3;
    const unsigned b_sw = gid << 2;
    auto dec_a = [&](unsigned s, FineRowWords fr, unsigned idx) -> uint32_t {
        if constexpr (FB >= 1 && FB <= 4) {
            return decode_mma_a_pair_h2_lut<FB>(lut_sm, fs_h2, s, fr, fb, idx, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
        } else {
            return decode_mma_a_pair_h2_fast<FB>(lut_sm, s, fr, fb, idx, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
        }
    };
    float c[N_CHUNKS][4];
    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
    }

    auto run_k_loop = [&](auto f16_acc_tag) {
        constexpr bool F16Acc = decltype(f16_acc_tag)::value;
        uint32_t h0[N_CHUNKS], h1[N_CHUNKS];
        if constexpr (F16Acc) {
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) { h0[ch] = 0u; h1[ch] = 0u; }
        }
        for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
            const unsigned next = cur ^ 1u;
            if (k0 + 64u < w.pc) load_b(next, k0 + 64u);
            if (active_n) {
                const unsigned tc_beg = k0 >> 4;
                const unsigned tc_k_end = min(tiles, tc_beg + 4u);
                auto run_mma_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, unsigned tc_rel) {
                    const unsigned b_c0 = ((tc_rel * 8u) ^ b_sw) + t;
                    const unsigned b_c1 = ((tc_rel * 8u + 4u) ^ b_sw) + t;
                    #pragma unroll
                    for (int ch = 0; ch < N_CHUNKS; ++ch) {
                        if (unsigned(ch) >= active_chunks) break;
                        const unsigned m_loc = unsigned(ch) * 8u + gid;
                        const uint32_t b0 = sm_b[cur][m_loc][b_c0];
                        const uint32_t b1 = sm_b[cur][m_loc][b_c1];
                        if constexpr (F16Acc) {
                            mma_m16n8k16_f16_f16(h0[ch], h1[ch], a0, a1, a2, a3, b0, b1);
                        } else {
                            mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                };
                for (unsigned tc2 = tc_beg; tc2 < tc_k_end; tc2 += 2u) {
                    if constexpr (NC > 0 && FB >= 0) {
                        constexpr unsigned N_C = unsigned(NC >> 1);
                        constexpr unsigned TW = N_C + 8u * unsigned(FB);
                        constexpr unsigned TW2 = TW * 2u;
                        static_assert(TW2 <= 128u, "Tile pair exceeds register 4-load capacity");
                        if (tc2 + 1u < tiles) {
                            const uint32_t *words0 = row_words + size_t(tc2) * tw;
                            const uint32_t v0 = (TW2 >= 32u || lane < TW2) ? words0[lane] : 0u;
                            uint32_t v1 = 0u, v2 = 0u, v3 = 0u;
                            if constexpr (TW2 > 32u) v1 = (TW2 >= 64u || (32u + lane) < TW2) ? words0[32u + lane] : 0u;
                            if constexpr (TW2 > 64u) v2 = (TW2 >= 96u || (64u + lane) < TW2) ? words0[64u + lane] : 0u;
                            if constexpr (TW2 > 96u) v3 = (TW2 >= 128u || (96u + lane) < TW2) ? words0[96u + lane] : 0u;
                            auto fetch_span = [&](auto lo_tag, auto hi_tag, unsigned idx) -> uint32_t {
                                constexpr unsigned LO = decltype(lo_tag)::value;
                                constexpr unsigned HI = decltype(hi_tag)::value;
                                constexpr unsigned B0 = LO >> 5;
                                constexpr unsigned B1 = (HI - 1u) >> 5;
                                if constexpr (B0 == B1) {
                                    if constexpr (B0 == 0u) return __shfl_sync(full, v0, idx & 31u);
                                    else if constexpr (B0 == 1u) return __shfl_sync(full, v1, idx & 31u);
                                    else if constexpr (B0 == 2u) return __shfl_sync(full, v2, idx & 31u);
                                    else return __shfl_sync(full, v3, idx & 31u);
                                } else if constexpr (B0 == 0u && B1 == 1u) {
                                    const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    return (idx < 32u) ? r0 : r1;
                                } else if constexpr (B0 == 1u && B1 == 2u) {
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                                    return (idx < 64u) ? r1 : r2;
                                } else if constexpr (B0 == 2u && B1 == 3u) {
                                    const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                                    const uint32_t r3 = __shfl_sync(full, v3, idx & 31u);
                                    return (idx < 96u) ? r2 : r3;
                                } else if constexpr (B0 == 0u && B1 == 2u) {
                                    const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                                    return (idx < 32u) ? r0 : ((idx < 64u) ? r1 : r2);
                                } else {
                                    const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                                    const uint32_t r3 = __shfl_sync(full, v3, idx & 31u);
                                    if (idx < 64u) return (idx < 32u) ? r0 : r1;
                                    return (idx < 96u) ? r2 : r3;
                                }
                            };
                            auto emit_tile = [&](auto f_base_tag, uint32_t w_lane, unsigned tc_rel) {
                                constexpr unsigned F_BASE = decltype(f_base_tag)::value;
                                constexpr unsigned F2_BASE = F_BASE + ((FB & 4) ? 32u : 0u);
                                [[maybe_unused]] constexpr unsigned F1_BASE = F2_BASE + ((FB & 2) ? 16u : 0u);
                                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                                {
                                    FineRowWords fr0{};
                                    if constexpr (FB != 0) {
                                        if constexpr ((FB & 4) != 0) {
                                            fr0.lh_lo = fetch_span(
                                                std::integral_constant<unsigned, F_BASE>{},
                                                std::integral_constant<unsigned, F_BASE + 8u>{}, F_BASE + gid);
                                            fr0.lh_hi = fetch_span(
                                                std::integral_constant<unsigned, F_BASE + 16u>{},
                                                std::integral_constant<unsigned, F_BASE + 24u>{}, F_BASE + 16u + gid);
                                        }
                                        if constexpr ((FB & 2) != 0) {
                                            fr0.two = fetch_span(
                                                std::integral_constant<unsigned, F2_BASE>{},
                                                std::integral_constant<unsigned, F2_BASE + 8u>{}, F2_BASE + gid);
                                        }
                                        if constexpr ((FB & 1) != 0) {
                                            const uint32_t ow0 = fetch_span(
                                                std::integral_constant<unsigned, F1_BASE>{},
                                                std::integral_constant<unsigned, F1_BASE + 4u>{}, F1_BASE + (gid >> 1));
                                            fr0.one = (gid & 1u) ? (ow0 >> 16) : (ow0 & 0xffffu);
                                        }
                                    }
                                    a0 = dec_a(extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + t), fr0, t);
                                    a2 = dec_a(extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + (t + 4u)), fr0, t + 4u);
                                }
                                {
                                    FineRowWords fr1{};
                                    if constexpr (FB != 0) {
                                        if constexpr ((FB & 4) != 0) {
                                            fr1.lh_lo = fetch_span(
                                                std::integral_constant<unsigned, F_BASE + 8u>{},
                                                std::integral_constant<unsigned, F_BASE + 16u>{}, F_BASE + 8u + gid);
                                            fr1.lh_hi = fetch_span(
                                                std::integral_constant<unsigned, F_BASE + 24u>{},
                                                std::integral_constant<unsigned, F_BASE + 32u>{}, F_BASE + 24u + gid);
                                        }
                                        if constexpr ((FB & 2) != 0) {
                                            fr1.two = fetch_span(
                                                std::integral_constant<unsigned, F2_BASE + 8u>{},
                                                std::integral_constant<unsigned, F2_BASE + 16u>{}, F2_BASE + 8u + gid);
                                        }
                                        if constexpr ((FB & 1) != 0) {
                                            const uint32_t ow1 = fetch_span(
                                                std::integral_constant<unsigned, F1_BASE + 4u>{},
                                                std::integral_constant<unsigned, F1_BASE + 8u>{}, F1_BASE + ((gid + 8u) >> 1));
                                            fr1.one = (gid & 1u) ? (ow1 >> 16) : (ow1 & 0xffffu);
                                        }
                                    }
                                    a1 = dec_a(extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + t), fr1, t);
                                    a3 = dec_a(extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + (t + 4u)), fr1, t + 4u);
                                }
                                run_mma_tile(a0, a1, a2, a3, tc_rel);
                            };
                            emit_tile(std::integral_constant<unsigned, N_C>{}, v0, tc2 - tc_beg);
                            uint32_t w_lane1 = 0u;
                            if constexpr (TW == 32u && N_C <= 32u) {
                                w_lane1 = v1;
                            } else if constexpr (TW == 64u && N_C <= 32u) {
                                w_lane1 = v2;
                            } else {
                                w_lane1 = fetch_span(
                                    std::integral_constant<unsigned, TW>{}, std::integral_constant<unsigned, TW + N_C>{},
                                    min(TW + lane, TW + N_C - 1u));
                            }
                            emit_tile(std::integral_constant<unsigned, TW + N_C>{}, w_lane1, tc2 - tc_beg + 1u);
                            continue;
                        }
                    }
                    const unsigned tc_pair_end = min(tiles, tc2 + 2u);
                    for (unsigned tc = tc2; tc < tc_pair_end; ++tc) {
                        const uint32_t *words = row_words + size_t(tc) * tw;
                        uint32_t w_lane = load_coarse_word_warp_t<NC>(words, n_coarse, lane);
                        FineRowWords fr0{}, fr1{};
                        if constexpr (FB != 0) {
                            if (fb) {
                                FineWarpWords fw = load_fine_warp_t<FB>(words + n_coarse, fb, lane);
                                fr0 = load_fine_row_warp_t<FB, true>(fw, fb, gid);
                                fr1 = load_fine_row_warp_t<FB, true>(fw, fb, gid + 8u);
                            }
                        }
                        unsigned s0 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + t);
                        unsigned s1 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + t);
                        unsigned s2 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + (t + 4u));
                        unsigned s3 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + (t + 4u));
                        uint32_t a0 = dec_a(s0, fr0, t);
                        uint32_t a1 = dec_a(s1, fr1, t);
                        uint32_t a2 = dec_a(s2, fr0, t + 4u);
                        uint32_t a3 = dec_a(s3, fr1, t + 4u);
                        run_mma_tile(a0, a1, a2, a3, tc - tc_beg);
                    }
                }
                if constexpr (F16Acc) {
                    // Widen every eight MMA steps. A 256-wide half sum can pass
                    // the overflow guard but lose precision before the GLU.
                    if ((k0 & 64u) != 0u || k0 + 64u >= w.pc) {
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            if (unsigned(ch) >= active_chunks) break;
                            float2 p0 = __half22float2(as_half2(h0[ch]));
                            float2 p1 = __half22float2(as_half2(h1[ch]));
                            c[ch][0] += p0.x; c[ch][1] += p0.y;
                            c[ch][2] += p1.x; c[ch][3] += p1.y;
                            h0[ch] = 0u; h1[ch] = 0u;
                        }
                    }
                }
            }
            if (k0 + 64u < w.pc) {
                f16_cp_async_wait_all();
                __syncthreads();
                cur = next;
            }
        }
    };

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    if (!x_is_sorted && f16_acc_safe) run_k_loop(std::true_type{});
    else run_k_loop(std::false_type{});
#else
    (void)f16_acc_safe;
    run_k_loop(std::false_type{});
#endif
    if (active_n) {
        const unsigned row0 = tr * 16u + gid;
        const unsigned row1 = row0 + 8u;
        const float ws0 = (row0 < ny) ? w.scales[row0] : 0.0f;
        const float ws1 = (row1 < ny) ? w.scales[row1] : 0.0f;
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            if (unsigned(ch) >= active_chunks) break;
            const unsigned m_even = unsigned(ch) * 8u + 2u * t;
            const unsigned m_odd = m_even + 1u;
            if (m_even < td.count) {
                const float xs = sm_x_scales[m_even];
                float *yp = sm_y_ptrs[m_even];
                if (row0 < ny) yp[row0] = c[ch][0] * ws0 * xs;
                if (row1 < ny) yp[row1] = c[ch][2] * ws1 * xs;
            }
            if (m_odd < td.count) {
                const float xs = sm_x_scales[m_odd];
                float *yp = sm_y_ptrs[m_odd];
                if (row0 < ny) yp[row0] = c[ch][1] * ws0 * xs;
                if (row1 < ny) yp[row1] = c[ch][3] * ws1 * xs;
            }
        }
    }
}

template<int M_TILE>
void launch_moe_grouped_f16_m(
    const ftq_cuda_moe_table *tbl, dim3 g_tiles,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, unsigned eff_cols, const float *d_f16_sc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned eff_rows, cudaStream_t stream) {
    auto launch = [&](auto rate) {
        constexpr int NC = decltype(rate)::nc;
        constexpr int FB = decltype(rate)::fb;
        moe_grouped_f16_mma_kernel<NC, FB, M_TILE><<<g_tiles, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids, top_k, n_x_slots, x_is_sorted, tbl->all_f16_acc_safe,
            d_x16, x16_stride, eff_cols, d_f16_sc,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, eff_rows);
    };
    if (!tbl->uniform_fixed || !dispatch_rate<HalfGemvRates>(tbl->uniform_nc, tbl->uniform_fb, launch)) {
        launch(RateTag<0, -1>{});
    }
}

void launch_moe_grouped_f16(
    const ftq_cuda_moe_table *tbl, uint32_t mma_tile_m, dim3 g_tiles,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, unsigned eff_cols, const float *d_f16_sc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned eff_rows, cudaStream_t stream) {
    if (mma_tile_m <= 32u) {
        launch_moe_grouped_f16_m<32>(tbl, g_tiles, d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids,
                                     top_k, n_x_slots, x_is_sorted, d_x16, x16_stride, eff_cols, d_f16_sc,
                                     d_y_rot, d_y, y_slot_stride, y_token_stride, eff_rows, stream);
    } else {
        launch_moe_grouped_f16_m<64>(tbl, g_tiles, d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids,
                                     top_k, n_x_slots, x_is_sorted, d_x16, x16_stride, eff_cols, d_f16_sc,
                                     d_y_rot, d_y, y_slot_stride, y_token_stride, eff_rows, stream);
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
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    unsigned rows, bool keep_rot_out) {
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
        const uint8_t *signs = keep_rot_out ? nullptr : d_signs_out[slot];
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

__global__ void moe_check_missing_slots_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid, uint32_t *d_status) {
    for (uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x; pair < n_pairs;
         pair += gridDim.x * blockDim.x) {
        const uint32_t t = pair / top_k;
        const uint32_t s = pair - t * top_k;
        const int32_t raw_id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
        const int32_t slot = resolve_moe_slot(raw_id, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0) atomicOr(d_status, FTQ_MOE_STATUS_MISSING_SLOT);
    }
}

__global__ void moe_y_slots_post_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const float *src, uint32_t src_row_elems, uint32_t row_begin, uint32_t n_slice,
    float beta, bool y_is_f16, void *d_y_raw, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s,
    bool skip_missing) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_slice) return;
    for (uint64_t pair = blockIdx.y; pair < uint64_t(n_pairs); pair += uint64_t(gridDim.y)) {
        const uint32_t t = uint32_t(pair / top_k);
        const uint32_t s = uint32_t(pair - uint64_t(t) * top_k);
        const int32_t raw_id = d_ids[ptrdiff_t(t) * ids_tok_s + ptrdiff_t(s) * ids_slot_s];
        const int32_t slot = resolve_moe_slot(raw_id, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot < 0 && skip_missing) continue;
        const float v = (slot < 0) ? 0.0f : src[size_t(pair) * size_t(src_row_elems) + size_t(row_begin + r)];
        const ptrdiff_t out_off = ptrdiff_t(t) * y_tok_s + ptrdiff_t(s) * y_slot_s + ptrdiff_t(r);
        if (y_is_f16) {
            uint16_t *dp = static_cast<uint16_t *>(d_y_raw) + out_off;
            float out_v = (beta != 0.0f) ? (v + beta * read_value(*dp)) : v;
            write_value(dp, out_v);
        } else {
            float *dp = static_cast<float *>(d_y_raw) + out_off;
            *dp = (beta != 0.0f) ? (v + beta * (*dp)) : v;
        }
    }
}

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound, uint32_t mma_tile_m,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap, bool keep_rot_out, bool use_shared_rot_in,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint8_t *d_slot_bucket,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32,
    const MoePrefillFastGlu *glu, bool *glu_handled, cudaStream_t stream) {
    float *d_x_rot_f32 = x_pre_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += x_pre_aligned;
    int8_t *d_qx = qx_aligned ? reinterpret_cast<int8_t *>(work_cursor) : nullptr; work_cursor += qx_aligned;
    float *d_xsc = xsc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += xsc_aligned;
    uint16_t *d_x16 = x16_aligned ? reinterpret_cast<uint16_t *>(work_cursor) : nullptr; work_cursor += x16_aligned;
    float *d_f16_sc = f16_sc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_sc_aligned;
    float *d_f16_inv = f16_inv_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_inv_aligned;
    float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr;

    const bool write_rot_out = (tbl->has_rot_out && !keep_rot_out) || overlap;
    const bool x_is_sorted = tbl->has_rot_in && !use_shared_rot_in;
    const unsigned eff_cols = use_shared_rot_in ? tbl->pc_max : tbl->cols;
    const unsigned eff_rows = keep_rot_out ? tbl->pr_max : tbl->rows;

    if (use_shared_rot_in) {
        launch_moe_fwht_pre_unique_f32(
            tbl, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, d_x_rot_f32, stream);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (need_f16_mma && x_is_sorted) {
        size_t n_x_rows = size_t(n_tokens) * size_t(n_x_slots);
        moe_compute_fp16_scales_kernel<<<grid(n_x_rows), gemv_threads, 0, stream>>>(
            d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride,
            tbl->cols, 5789.0f, d_f16_sc, d_f16_inv);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (x_is_sorted) {
        size_t total_blks = size_t(n_max_active) * size_t(tbl->pc_max / 128u);
        moe_prep_sorted_rot_in_kernel<<<grid((total_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, d_bucket_count, d_slot_bucket, top_k, n_x_slots,
            d_pair_ids, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
            d_x, x_slot_stride, x_token_stride, tbl->cols, tbl->pc_max,
            d_f16_inv, d_x_rot_f32, d_x16);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (want_w8a8) {
            unsigned qblocks = std::min<unsigned>(n_max_active, 65535u);
            moe_quantize_sorted_i8_kernel<<<qblocks, gemv_threads, 0, stream>>>(
                d_num_valid, d_bucket_count, d_slot_bucket, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
                d_x_rot_f32, tbl->pc_max, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    } else {
        const float *u_x = use_shared_rot_in ? d_x_rot_f32 : d_x;
        const ptrdiff_t u_x_slot_s = use_shared_rot_in ? ptrdiff_t(tbl->pc_max) : x_slot_stride;
        const ptrdiff_t u_x_tok_s = use_shared_rot_in ? (ptrdiff_t(n_x_slots) * ptrdiff_t(tbl->pc_max)) : x_token_stride;
        const uint64_t n_u64 = uint64_t(n_tokens) * uint64_t(n_x_slots);
        const unsigned u_blocks = unsigned(std::min<uint64_t>(n_u64, 262144ull));
        if (want_w8a8) {
            moe_prep_unique_i8_kernel<<<dim3(u_blocks), gemv_threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, u_x, u_x_slot_s, u_x_tok_s, eff_cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        if (need_f16_mma) {
            moe_prep_unique_f16_fused_kernel<<<dim3(u_blocks), gemv_threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, u_x, u_x_slot_s, u_x_tok_s, eff_cols,
                8.0f, d_f16_sc, d_x16);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    }

    if (glu) {
        /* Fused packed gate/up + GLU: the planned tiles and prepared activations feed the fast kernels. */
        MoePrefillFastPlan plan{};
        plan.d_tiles = d_tiles;
        plan.d_bucket_begin = d_bucket_begin;
        plan.d_bucket_count = d_bucket_count;
        plan.d_num_valid = d_num_valid;
        plan.d_pair_ids = d_pair_ids;
        plan.max_tiles = max_tiles_bound;
        plan.mma_tile_m = mma_tile_m;
        plan.n_pairs = n_max_active;
        plan.top_k = top_k;
        plan.n_x_slots = n_x_slots;
        plan.x_is_sorted = x_is_sorted;
        plan.want_w8a8 = want_w8a8;
        plan.need_f16_mma = need_f16_mma;
        plan.need_simt = need_simt;
        const MoePrefillFastActs acts{d_qx, k_pad32, d_xsc, d_x16, tbl->has_rot_in ? tbl->pc_max : tbl->cols, d_f16_sc};
        return launch_moe_grouped_packed_glu_prefill(tbl, plan, acts, *glu, glu_handled, stream);
    }

    const unsigned tr_out = ((write_rot_out || keep_rot_out) ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
    const unsigned gy_cap_simt = std::max<unsigned>(1u, uint32_t(ctx->sm_count) * 4u);
    const unsigned gy_tiles_simt = std::max(1u, std::min<unsigned>(max_tiles_bound, std::min<unsigned>(gy_cap_simt, 65535u)));
    const dim3 g_tiles_simt(tr_out, gy_tiles_simt);

    const unsigned nr_blocks = std::max(1u, (tr_out + 7u) / 8u);
    const dim3 g_tiles_w8(max_tiles_bound, std::min<unsigned>(65535u, nr_blocks));
    const dim3 g_tiles_f16(max_tiles_bound, nr_blocks);

    if (want_w8a8) {
        FTQ_RETURN_IF_ERROR(launch_moe_grouped_w8a8_fast(
            tbl, mma_tile_m, g_tiles_w8, d_tiles,
            d_bucket_begin, d_bucket_count, d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_qx, k_pad32, d_xsc, d_y_rot, d_y, y_slot_stride, y_token_stride, eff_rows, stream));
    }
    if (need_f16_mma) {
        launch_moe_grouped_f16(
            tbl, mma_tile_m, g_tiles_f16, d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_x16, tbl->has_rot_in ? tbl->pc_max : tbl->cols, eff_cols, d_f16_sc,
            d_y_rot, d_y, y_slot_stride, y_token_stride, eff_rows, stream);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_simt) {
        const float *simt_x = (x_is_sorted || use_shared_rot_in) ? d_x_rot_f32 : d_x;
        ptrdiff_t simt_x_slot_s = x_is_sorted
            ? ptrdiff_t(tbl->pc_max)
            : (use_shared_rot_in ? ptrdiff_t(tbl->pc_max) : x_slot_stride);
        ptrdiff_t simt_x_tok_s = x_is_sorted
            ? ptrdiff_t(tbl->pc_max)
            : (use_shared_rot_in ? (ptrdiff_t(n_x_slots) * ptrdiff_t(tbl->pc_max)) : x_token_stride);
        moe_grouped_simt_f32_kernel<<<g_tiles_simt, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            simt_x, simt_x_slot_s, simt_x_tok_s, eff_cols,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, eff_rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (write_rot_out) {
        size_t total_out_blks = size_t(n_max_active) * ((size_t(tbl->pr_max) + 127u) / 128u);
        moe_fwht_post_sorted_f32_kernel<<<grid((total_out_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, top_k,
            d_pair_ids, d_pair_slots, tbl->d_signs_out.p,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, eff_rows, keep_rot_out);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

ftq_status moe_grouped_prefill(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_logical_experts, const int32_t *d_ids, ptrdiff_t ids_slot_s, ptrdiff_t ids_tok_s,
    const int32_t *d_expert_to_slot, const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s,
    float *d_y, ptrdiff_t y_slot_s, ptrdiff_t y_tok_s, bool overlap, uint32_t prec_flags, uint32_t moe_flags,
    const MoePrefillFastGlu *glu, bool *glu_handled, cudaStream_t stream, CudaScratchArena *arena) {
    *glu_handled = false;
    const uint32_t n_pairs = n_tokens * top_k;
    const size_t n_unique_x = size_t(n_tokens) * size_t(n_x_slots);
    const bool skip_missing = (moe_flags & FTQ_MOE_SKIP_MISSING) != 0u;
    if (glu && (moe_flags & FTQ_MOE_KEEP_ROT_OUT) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot_out = (moe_flags & FTQ_MOE_KEEP_ROT_OUT) != 0u;
    const bool use_shared_rot_in = tbl->shared_rot_in && (size_t(n_pairs) > n_unique_x);
    const bool need_sorted_rot_in = tbl->has_rot_in && !use_shared_rot_in;
    const bool write_rot_out = (tbl->has_rot_out && !keep_rot_out) || overlap;
    /* Prefill Grouped Path (zero host sync): 3-tier W8A8 -> FP16 MMA -> F32 SIMT per slot */
    const bool force_prefill = (FTQ_EXEC_MODE(prec_flags) == FTQ_EXEC_PREFILL);
    const unsigned k_pad32 = (tbl->pc_max + 31u) & ~31u;
    if (k_pad32 < tbl->pc_max) return FTQ_ERROR_BAD_SHAPE;
    const bool want_w8a8 = ((prec_flags & FTQ_PREC_ALLOW_W8A8) != 0u) && (tbl->sm_major >= 8) &&
                           (k_pad32 <= kMaxMoEW8A8KPad32) && tbl->any_w8a8_eligible &&
                           (force_prefill ? (n_pairs >= 1u) : (n_pairs >= 16u));
    const unsigned tr_out_check =
        (write_rot_out || keep_rot_out) ? tbl->pr_max : (tbl->rows / 16u * 16u + ((tbl->rows % 16u) != 0u ? 16u : 0u));
    const unsigned tr_out_divs = tr_out_check / 16u;
    const bool allow_f16_mma = ((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u) && (tbl->sm_major >= 8) &&
                               ((tr_out_divs / 8u + ((tr_out_divs % 8u) != 0u ? 1u : 0u)) <= 65535u) &&
                               tbl->any_fp16_mma_safe &&
                               (force_prefill ? (n_pairs >= 1u) : (n_pairs >= 5u));
    const bool all_w8_fast = want_w8a8 && tbl->all_w8a8_eligible;
    const bool all_f16_fast = (!want_w8a8) && allow_f16_mma && tbl->all_fp16_mma_safe;
    const bool need_f16_mma = allow_f16_mma && !all_w8_fast;
    const bool need_simt = !(all_w8_fast || all_f16_fast);
    const bool large_slots = (tbl->max_slots > 1024u);
    // Only a homogeneous W8A8 bucket can use wide tiles. Mixed buckets and
    // packed GLU share the 32/64-row planner with the FP16 kernels.
    const bool wide = !glu && all_w8_fast && tbl->uniform_fixed && tbl->uniform_fb == 2 &&
                      (tbl->uniform_nc == 32 || tbl->uniform_nc == 34) &&
                      ctx->prop.major == 8 && ctx->prop.minor == 9 &&
                      uint64_t(n_pairs) >= uint64_t(tbl->max_slots) * 128u;
    const uint32_t mma_tile_m = wide ? 128u : (uint64_t(n_pairs) <= uint64_t(tbl->max_slots) * 22u ? 32u : 64u);
    const uint32_t min_tile_m = (all_w8_fast || all_f16_fast) ? mma_tile_m : 16u;
    const uint64_t max_tiles_u64 = std::min<uint64_t>(
        uint64_t(n_pairs),
        uint64_t(n_pairs / min_tile_m) + uint64_t(std::min<uint32_t>(tbl->max_slots, n_pairs)));
    const uint32_t max_tiles = uint32_t(std::max<uint64_t>(1ull, max_tiles_u64));
    if (glu && !moe_packed_glu_prefill_supported(tbl, want_w8a8, need_f16_mma, need_simt, glu->glu_op,
                                                 glu->bias_kind, glu->gate_bias_kind)) {
        return FTQ_OK; /* *glu_handled stays false: the caller runs its unfused route */
    }

    const bool need_pair_slots = need_sorted_rot_in || write_rot_out;
    size_t meta_aligned = 0u, slot_bucket_aligned = 0u, pids_aligned = 0u, pslots_aligned = 0u, tiles_aligned = 0u, lg_aux_aligned = 0u;
    size_t x_pre_aligned = 0u, qx_aligned = 0u, xsc_aligned = 0u, x16_aligned = 0u;
    size_t f16_sc_aligned = 0u, f16_inv_aligned = 0u, y_rot_aligned = 0u;
    if (!align256_size(8u * sizeof(uint32_t), &meta_aligned) ||
        !align256_size(size_t(tbl->max_slots), &slot_bucket_aligned) ||
        !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pids_aligned) ||
        (need_pair_slots && !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pslots_aligned)) ||
        !align256_size(size_t(max_tiles) * sizeof(MoeTileDesc), &tiles_aligned)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (large_slots && !align256_size(size_t(tbl->max_slots) * 3u * sizeof(uint32_t), &lg_aux_aligned)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const size_t x_rows_cap = need_sorted_rot_in ? size_t(n_pairs) : n_unique_x;
    const unsigned x16_stride = tbl->has_rot_in ? tbl->pc_max : tbl->cols;
    if (use_shared_rot_in || (need_sorted_rot_in && (want_w8a8 || need_simt))) {
        size_t xb = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(tbl->pc_max) * sizeof(float), &xb) ||
            !align256_size(xb, &x_pre_aligned)) return FTQ_ERROR_BAD_SHAPE;
    }
    if (want_w8a8) {
        size_t qxe = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(k_pad32), &qxe) ||
            !align256_size(qxe, &qx_aligned) ||
            !align256_size(x_rows_cap * sizeof(float), &xsc_aligned)) return FTQ_ERROR_BAD_SHAPE;
    }
    if (need_f16_mma) {
        size_t x16e = 0u, f16_sc_b = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(x16_stride) * sizeof(uint16_t), &x16e) ||
            !align256_size(x16e, &x16_aligned) ||
            !ftq_internal::safe_mul_size(n_unique_x, sizeof(float), &f16_sc_b) ||
            !align256_size(f16_sc_b, &f16_sc_aligned)) return FTQ_ERROR_BAD_SHAPE;
        if (need_sorted_rot_in) f16_inv_aligned = f16_sc_aligned;
    }
    if (write_rot_out) {
        size_t yrb = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max) * sizeof(float), &yrb) ||
            !align256_size(yrb, &y_rot_aligned)) return FTQ_ERROR_BAD_SHAPE;
    }

    size_t total_b = 0u;
    size_t parts[] = {meta_aligned, slot_bucket_aligned, pids_aligned, pslots_aligned, tiles_aligned, lg_aux_aligned,
                      x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned, y_rot_aligned};
    for (size_t sz : parts) {
        if (!ftq_internal::safe_add_size(total_b, sz, &total_b)) return FTQ_ERROR_BAD_SHAPE;
    }
    CudaScratchArena local_arena(ctx, nullptr, stream);
    CudaScratchArena *eff_arena = arena ? arena : &local_arena;
    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_b, &tmp_raw));
    uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
    uint32_t *d_meta = reinterpret_cast<uint32_t *>(cur); cur += meta_aligned;
    uint32_t *d_bucket_begin = d_meta;
    uint32_t *d_bucket_count = d_meta + 3;
    uint32_t *d_num_valid = d_meta + 6;
    uint8_t *d_slot_bucket = cur; cur += slot_bucket_aligned;
    uint32_t *d_pair_ids = reinterpret_cast<uint32_t *>(cur); cur += pids_aligned;
    uint32_t *d_pair_slots = pslots_aligned ? reinterpret_cast<uint32_t *>(cur) : nullptr; cur += pslots_aligned;
    MoeTileDesc *d_tiles = reinterpret_cast<MoeTileDesc *>(cur); cur += tiles_aligned;
    uint32_t *d_lg_aux = lg_aux_aligned ? reinterpret_cast<uint32_t *>(cur) : nullptr; cur += lg_aux_aligned;

    if (!large_slots) {
        moe_plan_tiles_small_kernel<<<1u, 256u, 0, stream>>>(
            n_pairs, top_k, tbl->max_slots, n_logical_experts, mma_tile_m,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
            tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
            want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast, force_prefill,
            d_slot_bucket, d_pair_ids, d_pair_slots, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
    } else {
        uint32_t *d_cnt = d_lg_aux;
        uint32_t *d_offs = d_lg_aux + tbl->max_slots;
        uint32_t *d_curs = d_lg_aux + size_t(tbl->max_slots) * 2u;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_cnt, 0, size_t(tbl->max_slots) * sizeof(uint32_t), stream));
        moe_hist_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
            n_pairs, top_k, tbl->max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_cnt);
        moe_scan_emit_large_kernel<<<1u, 1u, 0, stream>>>(
            tbl->max_slots, mma_tile_m, d_cnt, tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
            want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast, force_prefill,
            d_offs, d_curs, d_slot_bucket, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
        moe_scatter_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
            n_pairs, top_k, tbl->max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_curs, d_pair_ids, d_pair_slots);
    }
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

    FTQ_RETURN_IF_ERROR(run_moe_grouped_dispatch(
        ctx, tbl, n_pairs, max_tiles, mma_tile_m, top_k, n_x_slots, n_tokens, overlap, keep_rot_out, use_shared_rot_in,
        d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s,
        want_w8a8, need_f16_mma, need_simt, d_tiles, d_bucket_begin, d_bucket_count,
        d_num_valid, d_slot_bucket, d_pair_ids, d_pair_slots,
        cur, x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned,
        y_rot_aligned, k_pad32, glu, glu_handled, stream));

    if (!glu && !skip_missing) {
        const unsigned z_blocks = std::max<unsigned>(1u, std::min<unsigned>(n_pairs, uint32_t(ctx->sm_count) * 2u));
        moe_zero_skipped_f32_kernel<<<z_blocks, threads, 0, stream>>>(
            d_num_valid, n_pairs, top_k, tbl->max_slots, n_logical_experts,
            d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
            d_y, y_slot_s, y_tok_s, keep_rot_out ? tbl->pr_max : tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

} // namespace

namespace ftq_cuda_internal {

ftq_status try_launch_moe_prefill_packed_glu(
    ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, uint32_t prec_flags,
    const MoePrefillFastGlu &glu, cudaStream_t stream, bool *handled) {
    if (!handled) return FTQ_ERROR_INVALID_ARG;
    *handled = false;
    if (!ctx || !tbl || !d_x || !glu.d_y || !glu.d_ids || n_tokens == 0u || top_k == 0u || n_x_slots == 0u) {
        return FTQ_OK;
    }
    const uint32_t eff_prec = prec_flags & (FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16 | FTQ_EXEC_MODE_MASK);
    const uint32_t eff_moe = glu.skip_missing ? uint32_t(FTQ_MOE_SKIP_MISSING) : 0u;
    return moe_grouped_prefill(
        ctx, tbl, n_tokens, top_k, n_x_slots, glu.n_logical_experts, glu.d_ids, glu.ids_slot_s, glu.ids_tok_s,
        glu.d_expert_to_slot, d_x, x_slot_s, x_tok_s, glu.d_y, glu.y_slot_s, glu.y_tok_s, false, eff_prec, eff_moe,
        &glu, handled, stream, nullptr);
}

ftq_status cuda_moe_gemm_f32_device(
    ::ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl,
    uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots, uint32_t n_logical_experts,
    uint32_t prec_flags, uint32_t moe_flags,
    const int32_t *d_ids, uint64_t ids_slot_stride_bytes, uint64_t ids_token_stride_bytes,
    const int32_t *d_expert_to_slot,
    const float *d_x, uint64_t x_slot_stride_bytes, uint64_t x_token_stride_bytes,
    float *d_y, uint64_t y_slot_stride_bytes, uint64_t y_token_stride_bytes,
    cudaStream_t stream, CudaScratchArena *arena) {
    FTQ_RETURN_IF_ERROR(ftq_internal::validate_exec_and_prec_flags(prec_flags, false));
    if ((prec_flags & FTQ_PREC_STRICT_I8) != 0u) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t exec_mode = FTQ_EXEC_MODE(prec_flags);
    if ((moe_flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, tbl, guard));
    const bool keep_rot_out = (moe_flags & FTQ_MOE_KEEP_ROT_OUT) != 0u;
    if (keep_rot_out && !tbl->shared_rot_out) return FTQ_ERROR_UNSUPPORTED;

    if ((d_expert_to_slot != nullptr) != (n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;
    if ((ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (x_token_stride_bytes % sizeof(float)) != 0ull ||
        (y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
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

    const uint64_t y_slot_min_b = uint64_t(keep_rot_out ? tbl->pr_max : tbl->rows) * sizeof(float);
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
        y_slot_e > uint64_t(PTRDIFF_MAX) || y_tok_e > uint64_t(PTRDIFF_MAX)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
    uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
    uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
    if ((n_tokens > 1u &&
         (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b))) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
    const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
    if ((uint64_t(n_tokens - 1u) * ids_tok_e + uint64_t(top_k - 1u) * ids_slot_e) > uint64_t(PTRDIFF_MAX) ||
        (span_x_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_y_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    const ptrdiff_t ids_slot_s = ptrdiff_t(ids_slot_e);
    const ptrdiff_t ids_tok_s = ptrdiff_t(ids_tok_e);
    const ptrdiff_t x_slot_s = ptrdiff_t(x_slot_e);
    const ptrdiff_t x_tok_s = ptrdiff_t(x_tok_e);
    const ptrdiff_t y_slot_s = ptrdiff_t(y_slot_e);
    const ptrdiff_t y_tok_s = ptrdiff_t(y_tok_e);

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) || n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint32_t n_pairs = uint32_t(n_pairs_sz);
    const bool overlap = ftq_internal::ranges_overlap(d_x, span_x_b, d_y, span_y_b);
    const bool skip_missing = (moe_flags & FTQ_MOE_SKIP_MISSING) != 0u;

    CudaScratchArena local_arena(ctx, nullptr, stream);
    CudaScratchArena *eff_arena = arena ? arena : &local_arena;

    /* Fast Decode Path: forced across all n_tokens under FTQ_EXEC_DECODE, or n_tokens <= 4 in AUTO. */
    if (exec_mode == FTQ_EXEC_DECODE || (exec_mode == FTQ_EXEC_AUTO && n_tokens <= 4u && n_pairs <= 64u && !overlap)) {
        const size_t n_unique_x = size_t(n_tokens) * size_t(n_x_slots);
        const bool use_shared_rot_in = tbl->shared_rot_in && (size_t(n_pairs) > n_unique_x);
        const bool need_y_rot_dec = tbl->has_rot_out && !keep_rot_out;
        const unsigned eff_rows = keep_rot_out ? tbl->pr_max : tbl->rows;
        const unsigned eff_cols = use_shared_rot_in ? tbl->pc_max : tbl->cols;
        const bool need_x_align_stage = (exec_mode == FTQ_EXEC_DECODE) && !tbl->has_rot_in &&
            ((tbl->cols % 4u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) ||
             (n_x_slots > 1u && (x_slot_s & 3) != 0) ||
             (n_tokens > 1u && (x_tok_s & 3) != 0));
        size_t x_stage_aligned = 0u, y_stage_aligned = 0u, x_rot_aligned = 0u, y_rot_aligned = 0u;
        if (need_x_align_stage) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(n_unique_x, size_t(tbl->cols), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb) ||
                !align256_size(xb, &x_stage_aligned)) return FTQ_ERROR_BAD_SHAPE;
        }
        if (overlap) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(eff_rows), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb) ||
                !align256_size(yb, &y_stage_aligned)) return FTQ_ERROR_BAD_SHAPE;
        }
        if (tbl->has_rot_in) {
            size_t x_rows = use_shared_rot_in ? n_unique_x : size_t(n_pairs);
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(x_rows, size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb) ||
                !align256_size(xb, &x_rot_aligned)) return FTQ_ERROR_BAD_SHAPE;
        }
        if (need_y_rot_dec) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb) ||
                !align256_size(yb, &y_rot_aligned)) return FTQ_ERROR_BAD_SHAPE;
        }
        size_t total_b = 0u;
        if (!ftq_internal::safe_add_size(x_stage_aligned, y_stage_aligned, &total_b) ||
            !ftq_internal::safe_add_size(total_b, x_rot_aligned, &total_b) ||
            !ftq_internal::safe_add_size(total_b, y_rot_aligned, &total_b)) return FTQ_ERROR_BAD_SHAPE;
        void *tmp_raw = nullptr;
        if (total_b > 0u) FTQ_RETURN_IF_ERROR(eff_arena->alloc(total_b, &tmp_raw));
        uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
        float *d_x_stage = x_stage_aligned ? reinterpret_cast<float *>(cur) : nullptr; cur += x_stage_aligned;
        float *d_y_stage = y_stage_aligned ? reinterpret_cast<float *>(cur) : nullptr; cur += y_stage_aligned;
        float *d_x_buf = x_rot_aligned ? reinterpret_cast<float *>(cur) : nullptr; cur += x_rot_aligned;
        float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(cur) : nullptr;

        const float *x_in = d_x;
        ptrdiff_t x_in_slot_s = x_slot_s;
        ptrdiff_t x_in_tok_s = x_tok_s;
        if (need_x_align_stage) {
            if (n_x_slots == 1u) {
                FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                    d_x, x_tok_s, d_x_stage, ptrdiff_t(tbl->cols), n_tokens, tbl->cols, stream));
            } else {
                const ptrdiff_t dst_tok_s = ptrdiff_t(size_t(n_x_slots) * size_t(tbl->cols));
                for (uint32_t s = 0u; s < n_x_slots; ++s) {
                    FTQ_RETURN_IF_ERROR(launch_copy_2d_f32(
                        d_x + ptrdiff_t(s) * x_slot_s, x_tok_s,
                        d_x_stage + size_t(s) * size_t(tbl->cols), dst_tok_s,
                        n_tokens, tbl->cols, stream));
                }
            }
            x_in = d_x_stage;
            x_in_slot_s = ptrdiff_t(tbl->cols);
            x_in_tok_s = ptrdiff_t(size_t(n_x_slots) * size_t(tbl->cols));
        }

        if (use_shared_rot_in) {
            launch_moe_fwht_pre_unique_f32(
                tbl, n_tokens, n_x_slots, x_in, x_in_slot_s, x_in_tok_s, d_x_buf, stream);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        } else if (tbl->has_rot_in) {
            launch_moe_fwht_pre_pairs_f32(
                tbl, n_pairs, top_k, n_x_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                x_in, x_in_slot_s, x_in_tok_s, d_x_buf, stream);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        const float *gemv_x = use_shared_rot_in ? d_x_buf : x_in;
        const ptrdiff_t gemv_x_slot_s = use_shared_rot_in ? ptrdiff_t(tbl->pc_max) : x_in_slot_s;
        const ptrdiff_t gemv_x_tok_s = use_shared_rot_in ? (ptrdiff_t(n_x_slots) * ptrdiff_t(tbl->pc_max)) : x_in_tok_s;
        const float *gemv_x_rot = (tbl->has_rot_in && !use_shared_rot_in) ? d_x_buf : nullptr;
        float *gemv_y = overlap ? d_y_stage : d_y;
        const ptrdiff_t gemv_y_slot_s = overlap ? ptrdiff_t(eff_rows) : y_slot_s;
        const ptrdiff_t gemv_y_tok_s = overlap ? (ptrdiff_t(top_k) * ptrdiff_t(eff_rows)) : y_tok_s;
        unsigned tr_dec = ((need_y_rot_dec || keep_rot_out) ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
        const uint32_t tok_cap = std::max<uint32_t>(1u, 65535u / top_k);
        const uint32_t occ_pairs = (exec_mode == FTQ_EXEC_DECODE) ? top_k : 0u;
        for (uint32_t t0 = 0u; t0 < n_tokens; t0 += tok_cap) {
            const uint32_t tc = std::min<uint32_t>(tok_cap, n_tokens - t0);
            const uint32_t pc = tc * top_k;
            const size_t p0 = size_t(t0) * size_t(top_k);
            const int32_t *ids_c = d_ids + ptrdiff_t(t0) * ids_tok_s;
            const float *gx_c = gemv_x ? (gemv_x + ptrdiff_t(t0) * gemv_x_tok_s) : nullptr;
            const float *gxr_c = gemv_x_rot ? (gemv_x_rot + p0 * size_t(tbl->pc_max)) : nullptr;
            float *gy_c = gemv_y + ptrdiff_t(t0) * gemv_y_tok_s;
            float *gyr_c = d_y_rot ? (d_y_rot + p0 * size_t(tbl->pr_max)) : nullptr;
            if (((prec_flags & FTQ_PREC_ALLOW_FP16) != 0u) && tbl->all_fp16_mma_safe) {
                launch_moe_gemv_h2(
                    tbl, tr_dec, pc, top_k, n_x_slots, n_logical_experts,
                    ids_c, ids_slot_s, ids_tok_s, d_expert_to_slot,
                    gx_c, gemv_x_slot_s, gemv_x_tok_s, gxr_c,
                    gy_c, gemv_y_slot_s, gemv_y_tok_s, gyr_c,
                    eff_rows, eff_cols, skip_missing, uint32_t(ctx->sm_count), stream, occ_pairs);
            } else {
                launch_moe_gemv_f32(
                    tbl, tr_dec, pc, top_k, n_x_slots, n_logical_experts,
                    ids_c, ids_slot_s, ids_tok_s, d_expert_to_slot,
                    gx_c, gemv_x_slot_s, gemv_x_tok_s, gxr_c,
                    gy_c, gemv_y_slot_s, gemv_y_tok_s, gyr_c,
                    eff_rows, eff_cols, skip_missing, stream);
            }
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        if (need_y_rot_dec) {
            launch_moe_fwht_post_pairs_f32(
                tbl, n_pairs, top_k, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                d_y_rot, gemv_y, gemv_y_slot_s, gemv_y_tok_s, skip_missing, stream);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        if (overlap) {
            const dim3 gp((eff_rows + 255u) / 256u, std::min<uint32_t>(n_pairs, 65535u));
            moe_y_slots_post_kernel<<<gp, 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                d_y_stage, eff_rows, 0u, eff_rows, 0.0f, false, d_y, y_slot_s, y_tok_s, skip_missing);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        return FTQ_OK;
    }

    const uint32_t eff_prec = prec_flags & (FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16 | FTQ_EXEC_MODE_MASK);
    const uint32_t eff_moe = moe_flags & (FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT);
    bool unused_handled = false;
    return moe_grouped_prefill(
        ctx, tbl, n_tokens, top_k, n_x_slots, n_logical_experts, d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
        d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s, overlap, eff_prec, eff_moe, nullptr, &unused_handled, stream, eff_arena);
}

struct MoeRoutedResolved {
    const ::ftq_cuda_moe_table *tbl = nullptr;
    const ::ftq_cuda_moe_table *tbl_gate = nullptr;
    bool has_epi = false;
    bool is_packed = false;
    bool keep_rot_out = false;
    uint32_t full_out_rows = 0u;
    uint32_t y_full_rows = 0u;
    uint32_t row_begin = 0u;
    uint32_t row_end = 0u;
    uint32_t n_slice = 0u;
    bool is_sliced = false;
    size_t x_elem_sz = sizeof(float);
    size_t y_elem_sz = sizeof(float);
    uint64_t ids_slot_b = 0ull, ids_tok_b = 0ull, span_ids_b = 0ull;
    uint64_t x_slot_b = 0ull, x_tok_b = 0ull, span_x_b = 0ull;
    uint64_t y_slot_b = 0ull, y_tok_b = 0ull, span_y_b = 0ull;
    uint64_t p_slot_b = 0ull, p_tok_b = 0ull, span_p_b = 0ull;
    uint64_t res_row_b = 0ull, span_res_b = 0ull;
    uint32_t selected_path = FTQ_PATH_F32;
    uint32_t extra_launches = 0u;
    size_t scratch_bytes = 0u;
};

static ftq_status validate_moe_routed_op(
    const ::ftq_cuda_ctx *ctx, ftq_projection proj,
    const ftq_moe_routed_op *op, MoeRoutedResolved *out) {
    if (!ctx || !op || !out) return FTQ_ERROR_INVALID_ARG;
    *out = MoeRoutedResolved{};
    const ::ftq_cuda_moe_table *tbl = nullptr;
    FTQ_RETURN_IF_ERROR(resolve_moe_part(ctx, proj, &tbl));
    out->tbl = tbl;

    if (op->x_dtype != FTQ_DTYPE_F32 && op->x_dtype != FTQ_DTYPE_F16 && op->x_dtype != FTQ_DTYPE_BLOCK_I8) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->y_dtype != FTQ_DTYPE_F32 && op->y_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
    if (op->output_mode != FTQ_MOE_OUT_SLOTS && op->output_mode != FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    FTQ_RETURN_IF_ERROR(ftq_internal::validate_exec_and_prec_flags(op->prec_flags, false));
    const uint32_t exec_mode = FTQ_EXEC_MODE(op->prec_flags);
    if ((op->prec_flags & FTQ_PREC_STRICT_I8) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (op->x_dtype != FTQ_DTYPE_BLOCK_I8 && op->act_block_i8 != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (!std::isfinite(op->beta)) return FTQ_ERROR_INVALID_ARG;

    if ((op->flags & ~(FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT | FTQ_MOE_MISSING_IS_ERROR)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((op->flags & FTQ_MOE_MISSING_IS_ERROR) != 0u && op->status.handle == 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (op->status.handle != 0u) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(op->status, sizeof(uint32_t), sizeof(uint32_t)));
    }
    if ((op->expert_to_slot.handle != 0u) != (op->n_logical_experts != 0u)) return FTQ_ERROR_INVALID_ARG;

    const bool keep_rot_out = (op->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u;
    out->keep_rot_out = keep_rot_out;

    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        if (op->epilogue != nullptr || keep_rot_out || (op->flags & FTQ_MOE_SKIP_MISSING) != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (tbl->has_rot_in || tbl->has_rot_out || !tbl->all_fp16_mma_safe ||
            !tbl->uniform_lut_h2 || op->n_tokens > 65535u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    } else {
        if (op->probs.handle != 0u || op->probs.offset != 0u || op->probs.size != 0u ||
            op->residual.handle != 0u || op->residual.offset != 0u || op->residual.size != 0u ||
            op->probs_slot_stride_bytes != 0ull || op->probs_token_stride_bytes != 0ull ||
            op->residual_row_stride_bytes != 0ull) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (keep_rot_out && (!tbl->shared_rot_out || op->epilogue != nullptr ||
                             op->row_begin != 0u || op->row_end != 0u)) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    }

    uint32_t out_rows = tbl->rows;
    const ::ftq_cuda_moe_table *tbl_gate = nullptr;
    const ftq_epilogue *epi = op->epilogue;
    if (epi != nullptr) {
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            epi, epi->struct_size, uint32_t(sizeof(ftq_epilogue)), 4096u));
        const uint32_t known_epi = FTQ_EPI_PACKED_GATE_UP | FTQ_EPI_PACKED_SWAPPED |
                                   FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT;
        if ((epi->flags & ~known_epi) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if ((epi->flags & FTQ_EPI_PACKED_SWAPPED) && !(epi->flags & FTQ_EPI_PACKED_GATE_UP)) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if ((epi->flags & FTQ_EPI_CUSTOM_ALPHA) && !std::isfinite(epi->glu_alpha)) return FTQ_ERROR_INVALID_ARG;
        if ((epi->flags & FTQ_EPI_CUSTOM_LIMIT) && !std::isfinite(epi->glu_limit)) return FTQ_ERROR_INVALID_ARG;
        if (epi->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
        if (epi->glu_op == FTQ_GLU_SITU) {
            if ((epi->flags & (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) !=
                (FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT)) {
                return FTQ_ERROR_INVALID_ARG;
            }
            if (!(std::isfinite(epi->glu_alpha) && epi->glu_alpha > 0.0f &&
                  std::isfinite(epi->glu_limit) && epi->glu_limit >= 0.0f)) {
                return FTQ_ERROR_INVALID_ARG;
            }
        }
        if (epi->bias_dtype != 0u && epi->bias_dtype != FTQ_DTYPE_F32) return FTQ_ERROR_UNSUPPORTED;
        if (epi->bias_kind > FTQ_BIAS_EXPERT || epi->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
        if (epi->external_up.handle != 0u || epi->external_up_row_stride_bytes != 0ull ||
            epi->w_gate != nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }

        out->has_epi = true;
        out->is_packed = (epi->flags & FTQ_EPI_PACKED_GATE_UP) != 0u;
        if (epi->glu_op == FTQ_GLU_NONE) {
            if (out->is_packed) return FTQ_ERROR_UNSUPPORTED;
            if (epi->gate_proj.table != nullptr || epi->gate_bias_kind != FTQ_BIAS_NONE ||
                epi->gate_bias.handle != 0u) {
                return FTQ_ERROR_INVALID_ARG;
            }
        } else if (out->is_packed) {
            if (epi->gate_proj.table != nullptr) return FTQ_ERROR_INVALID_ARG;
            if ((tbl->rows & 1u) != 0u || tbl->rows < 2u) return FTQ_ERROR_BAD_SHAPE;
            out_rows = tbl->rows / 2u;
        } else {
            FTQ_RETURN_IF_ERROR(resolve_moe_part(ctx, epi->gate_proj, &tbl_gate));
            if (tbl_gate->max_slots != tbl->max_slots ||
                tbl_gate->rows != tbl->rows || tbl_gate->cols != tbl->cols) {
                return FTQ_ERROR_BAD_SHAPE;
            }
        }
    }
    out->tbl_gate = tbl_gate;
    out->full_out_rows = out_rows;
    out->y_full_rows = keep_rot_out ? tbl->pr_max : out_rows;

    if (op->row_begin == 0u && op->row_end == 0u) {
        out->row_begin = 0u;
        out->row_end = out->y_full_rows;
    } else {
        if (op->row_begin >= op->row_end || op->row_end > out->y_full_rows) return FTQ_ERROR_BAD_SHAPE;
        out->row_begin = op->row_begin;
        out->row_end = op->row_end;
    }
    out->n_slice = out->row_end - out->row_begin;
    out->is_sliced = (out->row_begin != 0u || out->row_end != out->y_full_rows);
    if (out->is_sliced && epi != nullptr &&
        (epi->bias_kind != FTQ_BIAS_NONE || epi->gate_bias_kind != FTQ_BIAS_NONE)) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    if (op->n_tokens == 0u || op->top_k == 0u) {
        out->selected_path = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) ? FTQ_PATH_WEIGHTED_REDUCE
                           : (out->is_packed ? FTQ_PATH_PACKED_GLU : FTQ_PATH_F32);
        return FTQ_OK;
    }
    if (op->n_x_slots == 0u || (op->top_k % op->n_x_slots) != 0u) return FTQ_ERROR_INVALID_ARG;

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(op->n_tokens), size_t(op->top_k), &n_pairs_sz) ||
        n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    out->x_elem_sz = (op->x_dtype == FTQ_DTYPE_F32) ? sizeof(float)
                   : ((op->x_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : 1u);
    out->y_elem_sz = (op->y_dtype == FTQ_DTYPE_F16) ? sizeof(uint16_t) : sizeof(float);

    if ((op->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (op->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (op->y_slot_stride_bytes % out->y_elem_sz) != 0ull ||
        (op->y_token_stride_bytes % out->y_elem_sz) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    out->ids_slot_b = op->ids_slot_stride_bytes ? op->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(op->top_k) > UINT64_MAX / out->ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t ids_tok_min = uint64_t(op->top_k) * out->ids_slot_b;
    out->ids_tok_b = op->ids_token_stride_bytes ? op->ids_token_stride_bytes : ids_tok_min;
    if (out->ids_tok_b < ids_tok_min) return FTQ_ERROR_INVALID_ARG;
    const uint64_t tail_ids = uint64_t(op->top_k - 1u) * out->ids_slot_b + sizeof(int32_t);
    if (op->n_tokens > 1u && uint64_t(op->n_tokens - 1u) > (UINT64_MAX - tail_ids) / out->ids_tok_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->span_ids_b = (op->n_tokens > 1u ? uint64_t(op->n_tokens - 1u) * out->ids_tok_b : 0ull) + tail_ids;

    uint64_t x_slot_min = 0ull;
    if (op->x_dtype == FTQ_DTYPE_BLOCK_I8) {
        const ftq_act_block_i8_desc *b = op->act_block_i8;
        if (!b) return FTQ_ERROR_INVALID_ARG;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            b, b->struct_size, uint32_t(sizeof(ftq_act_block_i8_desc)), 4096u));
        if (b->block_elems == 0u || (tbl->cols % b->block_elems) != 0u) return FTQ_ERROR_BAD_SHAPE;
        if (b->scale_dtype != FTQ_DTYPE_F16) return FTQ_ERROR_UNSUPPORTED;
        if (b->block_bytes < b->block_elems + 2u ||
            b->scale_offset + 2u > b->block_bytes ||
            b->data_offset + b->block_elems > b->block_bytes ||
            ftq_internal::byte_ranges_overlap(b->scale_offset, 2u, b->data_offset, b->block_elems)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        x_slot_min = uint64_t(tbl->cols / b->block_elems) * uint64_t(b->block_bytes);
    } else {
        if ((op->x_slot_stride_bytes % out->x_elem_sz) != 0ull ||
            (op->x_token_stride_bytes % out->x_elem_sz) != 0ull) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        x_slot_min = uint64_t(tbl->cols) * out->x_elem_sz;
    }
    out->x_slot_b = op->x_slot_stride_bytes ? op->x_slot_stride_bytes : x_slot_min;
    if (out->x_slot_b < x_slot_min) return FTQ_ERROR_INVALID_ARG;
    if (uint64_t(op->n_x_slots) > UINT64_MAX / out->x_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t x_tok_min = uint64_t(op->n_x_slots) * out->x_slot_b;
    out->x_tok_b = op->x_token_stride_bytes ? op->x_token_stride_bytes : x_tok_min;
    if (out->x_tok_b < x_tok_min) return FTQ_ERROR_INVALID_ARG;
    const uint64_t tail_x = uint64_t(op->n_x_slots - 1u) * out->x_slot_b + x_slot_min;
    if (op->n_tokens > 1u && uint64_t(op->n_tokens - 1u) > (UINT64_MAX - tail_x) / out->x_tok_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->span_x_b = (op->n_tokens > 1u ? uint64_t(op->n_tokens - 1u) * out->x_tok_b : 0ull) + tail_x;

    const uint64_t y_slot_min = uint64_t(out->n_slice) * out->y_elem_sz;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        if (op->y_slot_stride_bytes != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->y_slot_b = y_slot_min;
        out->y_tok_b = op->y_token_stride_bytes ? op->y_token_stride_bytes : y_slot_min;
        if (out->y_tok_b < y_slot_min) return FTQ_ERROR_INVALID_ARG;
        if (op->n_tokens > 1u && uint64_t(op->n_tokens - 1u) > (UINT64_MAX - y_slot_min) / out->y_tok_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_y_b = (op->n_tokens > 1u ? uint64_t(op->n_tokens - 1u) * out->y_tok_b : 0ull) + y_slot_min;

        if ((op->probs_slot_stride_bytes % sizeof(float)) != 0ull ||
            (op->probs_token_stride_bytes % sizeof(float)) != 0ull ||
            (op->residual_row_stride_bytes % sizeof(float)) != 0ull) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        if (op->residual.handle == 0u && op->residual_row_stride_bytes != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->p_slot_b = op->probs_slot_stride_bytes ? op->probs_slot_stride_bytes : uint64_t(sizeof(float));
        if (uint64_t(op->top_k) > UINT64_MAX / out->p_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t p_tok_min = uint64_t(op->top_k) * out->p_slot_b;
        out->p_tok_b = op->probs_token_stride_bytes ? op->probs_token_stride_bytes : p_tok_min;
        if (out->p_tok_b < p_tok_min) return FTQ_ERROR_INVALID_ARG;
        const uint64_t tail_p = uint64_t(op->top_k - 1u) * out->p_slot_b + sizeof(float);
        if (op->n_tokens > 1u && uint64_t(op->n_tokens - 1u) > (UINT64_MAX - tail_p) / out->p_tok_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_p_b = (op->n_tokens > 1u ? uint64_t(op->n_tokens - 1u) * out->p_tok_b : 0ull) + tail_p;

        if (op->residual.handle != 0u) {
            const uint64_t res_min = uint64_t(out->full_out_rows) * sizeof(float);
            out->res_row_b = op->residual_row_stride_bytes ? op->residual_row_stride_bytes : res_min;
            if (out->res_row_b < res_min) return FTQ_ERROR_INVALID_ARG;
            if (op->n_tokens > 1u && uint64_t(op->n_tokens - 1u) > (UINT64_MAX - res_min) / out->res_row_b) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            out->span_res_b = (op->n_tokens > 1u ? uint64_t(op->n_tokens - 1u) * out->res_row_b : 0ull) + res_min;
        }
    } else {
        out->y_slot_b = op->y_slot_stride_bytes ? op->y_slot_stride_bytes : y_slot_min;
        if (out->y_slot_b < y_slot_min) return FTQ_ERROR_INVALID_ARG;
        if (uint64_t(op->top_k) > UINT64_MAX / out->y_slot_b) return FTQ_ERROR_BAD_SHAPE;
        const uint64_t y_tok_min = uint64_t(op->top_k) * out->y_slot_b;
        out->y_tok_b = op->y_token_stride_bytes ? op->y_token_stride_bytes : y_tok_min;
        if (out->y_tok_b < y_tok_min) return FTQ_ERROR_INVALID_ARG;
        const uint64_t tail_y = uint64_t(op->top_k - 1u) * out->y_slot_b + y_slot_min;
        if (op->n_tokens > 1u && uint64_t(op->n_tokens - 1u) > (UINT64_MAX - tail_y) / out->y_tok_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_y_b = (op->n_tokens > 1u ? uint64_t(op->n_tokens - 1u) * out->y_tok_b : 0ull) + tail_y;
    }

    const size_t n_unique_x = size_t(op->n_tokens) * size_t(op->n_x_slots);
    const size_t n_pairs = n_pairs_sz;
    const bool direct_f32_y = (op->y_dtype == FTQ_DTYPE_F32 && op->beta == 0.0f && !out->is_sliced);

    const bool prefill_force = (exec_mode == FTQ_EXEC_PREFILL);
    // In-place AUTO runs grouped prefill even for small batches. When the
    // caller has not bound buffers yet, cover the aliased case as well.
    const bool overlap = direct_f32_y && op->x_dtype == FTQ_DTYPE_F32 &&
        (!op->x.handle || !op->y.handle ||
         ftq_internal::byte_ranges_overlap(op->x.handle + op->x.offset, out->span_x_b,
                                          op->y.handle + op->y.offset, out->span_y_b));
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        out->selected_path = FTQ_PATH_WEIGHTED_REDUCE;
    } else if (exec_mode == FTQ_EXEC_DECODE) {
        out->selected_path = ((op->prec_flags & FTQ_PREC_ALLOW_FP16) && tbl->all_fp16_mma_safe &&
                              (!tbl_gate || tbl_gate->all_fp16_mma_safe))
            ? FTQ_PATH_FP16_MMA
            : FTQ_PATH_F32;
    } else if (out->is_packed && (prefill_force || op->n_tokens > 4u) &&
               (op->prec_flags & (FTQ_PREC_ALLOW_FP16 | FTQ_PREC_ALLOW_W8A8))) {
        out->selected_path = FTQ_PATH_PACKED_GLU;
    } else if ((op->prec_flags & FTQ_PREC_ALLOW_W8A8) && tbl->sm_major >= 8 && tbl->any_w8a8_eligible &&
               (prefill_force ? (n_pairs >= 1u) : (n_pairs >= 16u))) {
        out->selected_path = FTQ_PATH_W8A8_MMA;
    } else if ((op->prec_flags & FTQ_PREC_ALLOW_FP16) &&
               (prefill_force ? (tbl->sm_major >= 8 && tbl->any_fp16_mma_safe)
                              : (tbl->all_fp16_mma_safe && (op->n_tokens <= 8u || tbl->sm_major >= 8)))) {
        out->selected_path = FTQ_PATH_FP16_MMA;
    } else {
        out->selected_path = FTQ_PATH_F32;
    }

    size_t est_ws = 0u;
    if (op->x_dtype != FTQ_DTYPE_F32) {
        size_t x_tmp_b = 0u;
        if (!align256_size(n_unique_x * size_t(tbl->cols) * sizeof(float), &x_tmp_b)) return FTQ_ERROR_BAD_SHAPE;
        est_ws += x_tmp_b;
        out->extra_launches += op->n_x_slots;
    }
    if (!direct_f32_y) {
        size_t y_cnt = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE)
            ? (size_t(op->n_tokens) * size_t(out->y_full_rows))
            : (n_pairs * size_t(out->y_full_rows));
        size_t y_tmp_b = 0u;
        if (!align256_size(y_cnt * sizeof(float), &y_tmp_b)) return FTQ_ERROR_BAD_SHAPE;
        est_ws += y_tmp_b;
        out->extra_launches += 1u;
    }
    if (exec_mode == FTQ_EXEC_DECODE) {
        size_t x_st_b = 0u;
        if (!align256_size(n_unique_x * size_t(tbl->cols) * sizeof(float), &x_st_b)) return FTQ_ERROR_BAD_SHAPE;
        est_ws += x_st_b;
        if (op->output_mode == FTQ_MOE_OUT_SLOTS) {
            size_t y_ov_b = 0u;
            if (!align256_size(n_pairs * size_t(out->y_full_rows) * sizeof(float), &y_ov_b)) return FTQ_ERROR_BAD_SHAPE;
            est_ws += y_ov_b;
            auto rot_ws_for = [&](const ::ftq_cuda_moe_table *mt) -> ftq_status {
                if (!mt) return FTQ_OK;
                size_t xr = 0u, yr = 0u;
                if (mt->has_rot_in && !align256_size(n_pairs * size_t(mt->pc_max) * sizeof(float), &xr)) return FTQ_ERROR_BAD_SHAPE;
                if (mt->has_rot_out && !align256_size(n_pairs * size_t(mt->pr_max) * sizeof(float), &yr)) return FTQ_ERROR_BAD_SHAPE;
                est_ws += xr + yr;
                return FTQ_OK;
            };
            FTQ_RETURN_IF_ERROR(rot_ws_for(tbl));
            if (out->has_epi && epi->glu_op != FTQ_GLU_NONE) {
                FTQ_RETURN_IF_ERROR(rot_ws_for(tbl_gate));
                size_t glu_b = 0u;
                if (!align256_size(n_pairs * size_t(tbl->rows) * (out->is_packed ? 1u : 2u) * sizeof(float), &glu_b)) {
                    return FTQ_ERROR_BAD_SHAPE;
                }
                est_ws += glu_b;
            }
        }
    } else if (prefill_force || overlap || op->n_tokens > 4u || n_pairs > 64u || out->has_epi) {
        auto add_buffer = [](size_t &total, size_t count, size_t width) {
            size_t bytes;
            return ftq_internal::safe_mul_size(count, width, &bytes) && align256_size(bytes, &bytes) &&
                   ftq_internal::safe_add_size(total, bytes, &total);
        };
        // Bound the planner for both pair arrays, the smallest tile and large-slot scans.
        const size_t slots = tbl->max_slots;
        const size_t tiles = std::min(n_pairs, n_pairs / 16 + std::min(slots, n_pairs));
        size_t planner = 0;
        auto reserve = [&](size_t count, size_t width) {
            return add_buffer(planner, count, width);
        };
        if (!reserve(8, sizeof(uint32_t)) || !reserve(slots, 1) ||
            !reserve(n_pairs, sizeof(uint32_t)) || !reserve(n_pairs, sizeof(uint32_t)) ||
            !reserve(tiles, sizeof(MoeTileDesc)) || (slots > 1024 && !reserve(slots, 3 * sizeof(uint32_t))))
            return FTQ_ERROR_BAD_SHAPE;
        // Match moe_grouped_prefill: mixed buckets keep rotated FP32, W8A8
        // and FP16 activations live together, including both FP16 scale arrays.
        size_t base_prefill = 0;
        if (!add_buffer(base_prefill, n_pairs, size_t(tbl->pc_max) * sizeof(float)))
            return FTQ_ERROR_BAD_SHAPE;
        size_t all_inputs = 0;
        auto add_inputs = [&](const ::ftq_cuda_moe_table *mt) -> ftq_status {
            if (!mt) return FTQ_OK;
            const bool shared = mt->shared_rot_in && n_pairs > n_unique_x;
            const bool sorted = mt->has_rot_in && !shared;
            const size_t rows = sorted ? n_pairs : n_unique_x;
            const size_t k = (size_t(mt->pc_max) + 31u) & ~size_t(31u);
            const bool w8 = (op->prec_flags & FTQ_PREC_ALLOW_W8A8) && mt->sm_major >= 8 &&
                mt->any_w8a8_eligible && (prefill_force || n_pairs >= 16) && k <= kMaxMoEW8A8KPad32;
            const bool f16 = (op->prec_flags & FTQ_PREC_ALLOW_FP16) && mt->sm_major >= 8 &&
                mt->any_fp16_mma_safe && (prefill_force || n_pairs >= 5) && !(w8 && mt->all_w8a8_eligible);
            const size_t stride = mt->has_rot_in ? mt->pc_max : mt->cols;
            size_t inputs = 0;
            if ((shared || (sorted && (w8 || !f16 || !mt->all_fp16_mma_safe))) &&
                !add_buffer(inputs, rows, size_t(mt->pc_max) * sizeof(float))) return FTQ_ERROR_BAD_SHAPE;
            if (w8 && (!add_buffer(inputs, rows, k) || !add_buffer(inputs, rows, sizeof(float))))
                return FTQ_ERROR_BAD_SHAPE;
            if (f16 && (!add_buffer(inputs, rows, stride * sizeof(uint16_t)) ||
                        !add_buffer(inputs, n_unique_x, sizeof(float)) ||
                        (sorted && !add_buffer(inputs, n_unique_x, sizeof(float)))))
                return FTQ_ERROR_BAD_SHAPE;
            // Unpacked GLU launches both projections in the same bump arena.
            if (!ftq_internal::safe_add_size(all_inputs, inputs, &all_inputs) ||
                !ftq_internal::safe_add_size(est_ws, std::max<size_t>(planner, 65536), &est_ws) ||
                ((mt->has_rot_out || overlap) && !add_buffer(est_ws, n_pairs, size_t(mt->pr_max) * sizeof(float))))
                return FTQ_ERROR_BAD_SHAPE;
            return FTQ_OK;
        };
        FTQ_RETURN_IF_ERROR(add_inputs(tbl));
        FTQ_RETURN_IF_ERROR(add_inputs(tbl_gate));
        if (!ftq_internal::safe_add_size(est_ws, std::max(base_prefill, all_inputs), &est_ws)) return FTQ_ERROR_BAD_SHAPE;
        if (out->has_epi && epi->glu_op != FTQ_GLU_NONE) {
            size_t glu_b = 0u;
            if (!align256_size(n_pairs * size_t(tbl->rows) * (out->is_packed ? 1u : 2u) * sizeof(float), &glu_b)) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            est_ws += glu_b;
        }
    }
    out->scratch_bytes = est_ws;
    return FTQ_OK;
}

ftq_status cuda_moe_routed_check(const ::ftq_cuda_ctx *ctx, ftq_projection proj,
                                 const ftq_moe_routed_op *op, ftq_op_requirements *out_req) {
    if (!ctx || !op || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    MoeRoutedResolved res{};
    ftq_status st = validate_moe_routed_op(ctx, proj, op, &res);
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

ftq_status cuda_moe_routed_exec(::ftq_cuda_ctx *ctx, const ftq_cmd *cmd, ftq_projection proj,
                                const ftq_moe_routed_op *op) {
    cudaStream_t stream = nullptr;
    bool dbg_graph = false;
    FTQ_RETURN_IF_ERROR(validate_cuda_cmd(ctx, cmd, &stream, &dbg_graph));

    MoeRoutedResolved res{};
    FTQ_RETURN_IF_ERROR(validate_moe_routed_op(ctx, proj, op, &res));
    if (op->n_tokens == 0u || op->top_k == 0u) return FTQ_OK;

    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->ids, size_t(res.span_ids_b), sizeof(int32_t)));
    if (op->expert_to_slot.handle != 0u) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(
            op->expert_to_slot, size_t(op->n_logical_experts) * sizeof(int32_t), sizeof(int32_t)));
    }
    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->x, size_t(res.span_x_b), res.x_elem_sz));
    FTQ_RETURN_IF_ERROR(check_buf_bytes(op->y, size_t(res.span_y_b), res.y_elem_sz));
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        FTQ_RETURN_IF_ERROR(check_buf_bytes(op->probs, size_t(res.span_p_b), sizeof(float)));
        if (op->residual.handle != 0u) {
            FTQ_RETURN_IF_ERROR(check_buf_bytes(op->residual, size_t(res.span_res_b), sizeof(float)));
        }
    }
    if (dbg_graph && res.scratch_bytes > 0u && cmd->scratch.handle == 0u && !ctx->mempool_supported) {
        return FTQ_ERROR_CAPTURE_UNSAFE;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, res.tbl, guard));
    CudaScratchArena arena(ctx, cmd, stream);

    const int32_t *d_ids = cuda_buf_ptr<const int32_t>(op->ids);
    const int32_t *d_e2s = cuda_buf_ptr<const int32_t>(op->expert_to_slot);

    if ((op->flags & FTQ_MOE_MISSING_IS_ERROR) != 0u) {
        const uint32_t n_pairs = op->n_tokens * op->top_k;
        uint32_t *d_status = cuda_buf_ptr<uint32_t>(op->status);
        moe_check_missing_slots_kernel<<<grid((size_t(n_pairs) + 127u) / 128u), 128u, 0, stream>>>(
            n_pairs, op->top_k, res.tbl->max_slots, op->n_logical_experts,
            d_ids, ptrdiff_t(res.ids_slot_b / sizeof(int32_t)), ptrdiff_t(res.ids_tok_b / sizeof(int32_t)),
            d_e2s, res.tbl->d_slot_valid.p, d_status);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    const float *d_x_f32 = cuda_buf_ptr<const float>(op->x);
    uint64_t eff_x_slot_b = op->x_slot_stride_bytes;
    uint64_t eff_x_tok_b = op->x_token_stride_bytes;
    if (op->x_dtype != FTQ_DTYPE_F32) {
        const uint32_t cols = res.tbl->cols;
        const size_t n_unique = size_t(op->n_tokens) * size_t(op->n_x_slots);
        float *x_tmp = nullptr;
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(n_unique * size_t(cols), &x_tmp));
        const uint8_t *x_base = cuda_buf_ptr<const uint8_t>(op->x);
        const ptrdiff_t dst_tok_elems = ptrdiff_t(size_t(op->n_x_slots) * size_t(cols));
        for (uint32_t s = 0u; s < op->n_x_slots; ++s) {
            const uint8_t *src_s = x_base + size_t(s) * size_t(res.x_slot_b);
            float *dst_s = x_tmp + size_t(s) * size_t(cols);
            if (op->x_dtype == FTQ_DTYPE_F16) {
                FTQ_RETURN_IF_ERROR(launch_convert_f16_to_f32_2d(
                    reinterpret_cast<const uint16_t *>(src_s),
                    ptrdiff_t(res.x_tok_b / sizeof(uint16_t)),
                    op->n_tokens, cols, dst_s, dst_tok_elems, stream));
            } else {
                const ftq_act_block_i8_desc *b = op->act_block_i8;
                FTQ_RETURN_IF_ERROR(launch_dequant_block_i8_to_f32_2d(
                    src_s, size_t(res.x_tok_b),
                    b->block_elems, b->block_bytes, b->scale_offset, b->data_offset,
                    op->n_tokens, cols, dst_s, dst_tok_elems, stream));
            }
        }
        d_x_f32 = x_tmp;
        eff_x_slot_b = 0ull;
        eff_x_tok_b = 0ull;
    }

    const bool direct_y_f32 = (op->y_dtype == FTQ_DTYPE_F32 && op->beta == 0.0f && !res.is_sliced);
    void *d_y_raw = cuda_buf_ptr<void>(op->y);
    float *d_y_stage = direct_y_f32 ? static_cast<float *>(d_y_raw) : nullptr;
    uint64_t eff_y_slot_b = direct_y_f32 ? op->y_slot_stride_bytes : 0ull;
    uint64_t eff_y_tok_b = direct_y_f32 ? op->y_token_stride_bytes : 0ull;
    if (!direct_y_f32) {
        const size_t n_stage_rows = (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE)
            ? size_t(op->n_tokens)
            : size_t(op->n_tokens) * size_t(op->top_k);
        FTQ_RETURN_IF_ERROR(arena.alloc_typed<float>(n_stage_rows * size_t(res.y_full_rows), &d_y_stage));
    }

    ftq_status st = FTQ_OK;
    if (op->output_mode == FTQ_MOE_OUT_WEIGHTED_REDUCE) {
        st = cuda_moe_gemm_f32_weighted_reduce(
            ctx, res.tbl, op->n_tokens, op->top_k, op->n_x_slots, op->n_logical_experts,
            op->prec_flags, op->flags & ~FTQ_MOE_MISSING_IS_ERROR,
            d_ids, op->ids_slot_stride_bytes, op->ids_token_stride_bytes, d_e2s,
            d_x_f32, eff_x_slot_b, eff_x_tok_b,
            cuda_buf_ptr<const float>(op->probs), op->probs_slot_stride_bytes, op->probs_token_stride_bytes,
            cuda_buf_ptr<const float>(op->residual), op->residual_row_stride_bytes,
            d_y_stage, eff_y_tok_b, stream, &arena);
        if (st == FTQ_OK && !direct_y_f32) {
            const float *src_slice = d_y_stage + res.row_begin;
            if (op->y_dtype == FTQ_DTYPE_F32) {
                st = launch_beta_add_f32_2d(
                    src_slice, ptrdiff_t(res.y_full_rows), op->n_tokens, res.n_slice, op->beta,
                    static_cast<float *>(d_y_raw), ptrdiff_t(res.y_tok_b / sizeof(float)), stream);
            } else {
                st = launch_beta_add_f16_2d(
                    src_slice, ptrdiff_t(res.y_full_rows), op->n_tokens, res.n_slice, op->beta,
                    static_cast<uint16_t *>(d_y_raw), ptrdiff_t(res.y_tok_b / sizeof(uint16_t)), stream);
            }
        }
    } else {
        st = cuda_moe_gemm_f32_device_with_epilogue(
            ctx, res.tbl, res.tbl_gate, op->n_tokens, op->top_k, op->n_x_slots, op->n_logical_experts,
            op->prec_flags, op->flags & ~FTQ_MOE_MISSING_IS_ERROR,
            d_ids, op->ids_slot_stride_bytes, op->ids_token_stride_bytes, d_e2s,
            d_x_f32, eff_x_slot_b, eff_x_tok_b,
            d_y_stage, eff_y_slot_b, eff_y_tok_b,
            op->epilogue, stream, &arena);
        if (st == FTQ_OK && !direct_y_f32) {
            const uint32_t n_pairs = op->n_tokens * op->top_k;
            const dim3 gp((res.n_slice + 255u) / 256u, std::min<uint32_t>(n_pairs, 65535u));
            const bool skip_missing = (op->flags & FTQ_MOE_SKIP_MISSING) != 0u;
            moe_y_slots_post_kernel<<<gp, 256u, 0, stream>>>(
                n_pairs, op->top_k, res.tbl->max_slots, op->n_logical_experts,
                d_ids, ptrdiff_t(res.ids_slot_b / sizeof(int32_t)), ptrdiff_t(res.ids_tok_b / sizeof(int32_t)),
                d_e2s, res.tbl->d_slot_valid.p,
                d_y_stage, res.y_full_rows, res.row_begin, res.n_slice,
                op->beta, (op->y_dtype == FTQ_DTYPE_F16), d_y_raw,
                ptrdiff_t(res.y_slot_b / res.y_elem_sz), ptrdiff_t(res.y_tok_b / res.y_elem_sz),
                skip_missing);
            st = status(cudaGetLastError());
        }
    }
    ftq_status fst = arena.release();
    return (st != FTQ_OK) ? st : fst;
}

} // namespace ftq_cuda_internal
