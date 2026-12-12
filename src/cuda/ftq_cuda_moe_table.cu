// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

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
    for (unsigned r = threadIdx.x; r < pr; r += blockDim.x) {
        float v = read_value(src[r]);
        if (!isfinite(v) || v < 0.0f) bad = true;
        else dst[r] = v;
    }
    if (__any_sync(full, bad) && (threadIdx.x & 31u) == 0u) atomicOr(d_corrupt, 1);
}

__global__ void __launch_bounds__(256) check_moe_i8_actual_overflow_kernel(
    uint32_t n_checks, const uint32_t *d_slots, const Weights *d_experts,
    const unsigned *d_ovf_rows, const unsigned *d_ovf_cols, int *d_any_ovf, uint8_t *d_slot_w8a8_ok) {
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
        if (d_any_ovf) atomicOr(d_any_ovf, 1);
        if (d_slot_w8a8_ok) d_slot_w8a8_ok[slot] = 0u;
    }
}

} // namespace

extern "C" {

ftq_status ftq_cuda_moe_table_from_device_blobs(
    ftq_cuda_ctx *ctx, uint32_t n_slots, const uint8_t *host_headers64,
    const uint8_t *d_blobs_base, uint64_t blob_stride_bytes,
    ftq_cuda_moe_table **out_table) {
    if (!out_table) return FTQ_E_INVALID_ARG;
    *out_table = nullptr;
    if (!ctx || n_slots == 0u || !host_headers64 || !d_blobs_base) return FTQ_E_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_blobs_base) & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_E_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_E_BAD_ALIGNMENT;
    }

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    try {
        std::unique_ptr<ftq_cuda_moe_table> tbl(new(std::nothrow) ftq_cuda_moe_table{});
        if (!tbl) return FTQ_E_OUT_OF_MEMORY;
        tbl->owner_ctx = ctx;
        tbl->device = ctx->device;
        tbl->sm_major = ctx->prop.major;
        tbl->max_slots = n_slots;

        std::vector<Weights> h_experts(n_slots);
        std::vector<unsigned> h_pr(n_slots);
        std::vector<const uint8_t *> h_sin(n_slots, nullptr), h_sout(n_slots, nullptr);
        std::vector<uint8_t> h_valid(n_slots, 1u), h_w8_ok(n_slots, 0u), h_f16_ok(n_slots, 0u);
        std::vector<const uint16_t *> fp16_sc_ptrs;
        std::vector<unsigned> fp16_sc_pr;
        std::vector<size_t> fp16_sc_dst_offs;
        std::vector<uint32_t> fp16_sc_slots;
        std::vector<uint32_t> ovf_slots;
        std::vector<unsigned> ovf_rows_v, ovf_cols_v;
        size_t total_fp16_scales = 0u;
        uint64_t running_off_u64 = 0ull;

        for (uint32_t e = 0u; e < n_slots; ++e) {
            ftq_blob_layout lay{};
            FTQ_RETURN_IF_ERROR(ftq_internal::parse_blob_header_bounded(
                host_headers64 + size_t(e) * 64u, blob_stride_bytes, &lay));
            uint64_t blob_off_u64 = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_E_BAD_SHAPE;
                blob_off_u64 = uint64_t(e) * blob_stride_bytes;
            } else {
                blob_off_u64 = running_off_u64;
                if (lay.blob_bytes > UINT64_MAX - running_off_u64) return FTQ_E_BAD_SHAPE;
                running_off_u64 += lay.blob_bytes;
            }
            if (blob_off_u64 > size_t(-1)) return FTQ_E_BAD_SHAPE;
            const uint8_t *d_blob = d_blobs_base + size_t(blob_off_u64);
            if ((reinterpret_cast<uintptr_t>(d_blob) & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;

            if (e == 0u) {
                tbl->rows = lay.fmt.rows;
                tbl->cols = lay.fmt.cols;
            } else if (lay.fmt.rows != tbl->rows || lay.fmt.cols != tbl->cols) {
                return FTQ_E_BAD_SHAPE;
            }
            unsigned pr = ftq_internal::padded_rows_for(lay.fmt);
            unsigned pc = ftq_internal::padded_cols_for(lay.fmt);
            if (!pr || !pc) return FTQ_E_BAD_SHAPE;
            h_pr[e] = pr;
            tbl->pr_max = std::max(tbl->pr_max, pr);
            tbl->pc_max = std::max(tbl->pc_max, pc);
            if (lay.signs_in_bytes > 0u) {
                tbl->has_rot_in = true;
                h_sin[e] = d_blob + lay.signs_in_offset;
            }
            if (lay.signs_out_bytes > 0u) {
                tbl->has_rot_out = true;
                h_sout[e] = d_blob + lay.signs_out_offset;
            }

            Weights &w = h_experts[e];
            w.payload = d_blob + lay.payload_offset;
            w.pc = pc;
            unsigned nr = pr / 16u;
            std::unique_ptr<TileRowRate[]> h_var;
            uint8_t grid_mode = i8_grid_none_eligible;
            if (lay.fmt.flags & FTQ_F_VAR_RATE) {
                if (lay.row_meta_bytes != uint64_t(nr) * sizeof(ftq_row_meta)) return FTQ_E_CORRUPT;
                std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
                h_var.reset(new(std::nothrow) TileRowRate[nr]);
                if (!h_rm || !h_var) return FTQ_E_OUT_OF_MEMORY;
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), d_blob + lay.row_meta_offset,
                                                    size_t(lay.row_meta_bytes), cudaMemcpyDeviceToHost));
                uint64_t expect_off = 0u;
                unsigned n_elig = 0u;
                for (unsigned r = 0u; r < nr; ++r) {
                    const auto &m = h_rm[r];
                    if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                        return FTQ_E_CORRUPT;
                    if (m.byte_offset != expect_off) return FTQ_E_CORRUPT;
                    FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var[r]));
                    if (ftq_internal::is_tile_row_i8_grid_eligible(lay.fmt.lut_kind, uint8_t(h_var[r].fine_bits), h_var[r].fine_delta))
                        ++n_elig;
                    expect_off += uint64_t(pc / 16u) * h_var[r].tile_bytes;
                }
                if (lay.payload_bytes < expect_off) return FTQ_E_CORRUPT;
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
                if (!ftq_internal::safe_mul_size(size_t(pc / 16u), size_t(w.fixed.tile_bytes), &row_w)) return FTQ_E_BAD_SHAPE;
                w.tile_row_pitch_bytes = row_w;
            }

            const void *h_custom_ptr = nullptr;
            std::unique_ptr<uint8_t[]> h_custom_buf;
            ftq_internal::PairLutF32 pr_lut{};
            if (lay.fmt.flags & FTQ_F_CUSTOM_LUT) {
                size_t lb = ftq_lut_byte_size(lay.fmt.lut_kind);
                if (!lb || lay.lut_bytes != lb) return FTQ_E_CORRUPT;
                h_custom_buf.reset(new(std::nothrow) uint8_t[lb]);
                if (!h_custom_buf) return FTQ_E_OUT_OF_MEMORY;
                FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_custom_buf.get(), d_blob + lay.lut_offset, lb, cudaMemcpyDeviceToHost));
                if (ftq_internal::is_lut_int8(lay.fmt.lut_kind)) {
                    const int8_t *p = reinterpret_cast<const int8_t *>(h_custom_buf.get());
                    for (size_t i = 0; i < lb; ++i) if (p[i] < 0) return FTQ_E_CORRUPT;
                } else {
                    for (size_t i = 0; i < lb; i += 2) {
                        float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(h_custom_buf.get() + i));
                        if (!std::isfinite(v)) return FTQ_E_CORRUPT;
                    }
                }
                h_custom_ptr = h_custom_buf.get();
                ftq_internal::resolve_lut_f32_from_raw(lay.fmt.lut_kind, h_custom_ptr, pr_lut);
                float2 pairs[FTQ_LUT_MAX_ENTRIES];
                for (unsigned i = 0; i < pr_lut.entries; ++i) pairs[i] = {pr_lut.a[i], pr_lut.b[i]};
                Buffer<float2> pbuf; FTQ_RETURN_IF_ERROR(pbuf.upload(pairs, pr_lut.entries));
                w.precise = pbuf.p; tbl->custom_precise_bufs.push_back(std::move(pbuf));
                uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], h2_e = 0u;
                ftq_internal::resolve_lut_half2_u32(lay.fmt.lut_kind, h_custom_ptr, lut_h2, &h2_e);
                Buffer<uint32_t> hbuf; FTQ_RETURN_IF_ERROR(hbuf.upload(lut_h2, h2_e));
                w.lut_h2 = hbuf.p; tbl->custom_lut_h2_bufs.push_back(std::move(hbuf));
                uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES]; uint32_t i8_e = 0u;
                FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, h_custom_ptr, lut_i8, &i8_e));
                if (i8_e > 0u) {
                    Buffer<uint16_t> ibuf; FTQ_RETURN_IF_ERROR(ibuf.upload(lut_i8, i8_e));
                    w.lut_i8 = ibuf.p; tbl->custom_lut_i8_bufs.push_back(std::move(ibuf));
                }
                w.lut_shift = pr_lut.shift;
                w.lut_mask = pr_lut.mask;
            } else {
                const BuiltinLutCacheEntry *be = nullptr;
                FTQ_RETURN_IF_ERROR(get_builtin_lut_entry(ctx, lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version, &be));
                if (!be) return FTQ_E_UNSUPPORTED;
                w.precise = be->precise.p;
                w.lut_h2 = be->lut_h2.p;
                w.lut_i8 = be->lut_i8_u16.p;
                w.lut_shift = be->lut_shift;
                w.lut_mask = be->lut_mask;
                ftq_internal::resolve_lut_f32_from_raw(lay.fmt.lut_kind, nullptr, pr_lut);
            }

            h_f16_ok[e] = (ctx->prop.major >= 8 && check_fp16_mma_safe(pr_lut, h_var.get(), nr, w.fixed)) ? 1u : 0u;
            bool i8_elig = (ctx->prop.major >= 8 && grid_mode == i8_grid_all_eligible && w.lut_i8 != nullptr);
            h_w8_ok[e] = i8_elig ? 1u : 0u;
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
            if (h_bad != 0) return FTQ_E_CORRUPT;
        }

        FTQ_RETURN_IF_ERROR(tbl->d_experts.upload(h_experts.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_expert_pr.upload(h_pr.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_signs_in.upload(h_sin.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_signs_out.upload(h_sout.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_valid.upload(h_valid.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_fp16_mma_ok.upload(h_f16_ok.data(), n_slots));
        FTQ_RETURN_IF_ERROR(tbl->d_slot_w8a8_ok.upload(h_w8_ok.data(), n_slots));

        if (!ovf_slots.empty()) {
            Buffer<uint32_t> d_ovf_slots;
            Buffer<unsigned> d_ovf_r, d_ovf_c;
            Buffer<int> d_any_ovf;
            FTQ_RETURN_IF_ERROR(d_ovf_slots.upload(ovf_slots.data(), ovf_slots.size()));
            FTQ_RETURN_IF_ERROR(d_ovf_r.upload(ovf_rows_v.data(), ovf_rows_v.size()));
            FTQ_RETURN_IF_ERROR(d_ovf_c.upload(ovf_cols_v.data(), ovf_cols_v.size()));
            FTQ_RETURN_IF_ERROR(d_any_ovf.alloc(1));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_any_ovf.p, 0, sizeof(int)));
            check_moe_i8_actual_overflow_kernel<<<uint32_t(ovf_slots.size()), 256u>>>(
                uint32_t(ovf_slots.size()), d_ovf_slots.p, tbl->d_experts.p,
                d_ovf_r.p, d_ovf_c.p, d_any_ovf.p, tbl->d_slot_w8a8_ok.p);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_w8_ok.data(), tbl->d_slot_w8a8_ok.p, n_slots, cudaMemcpyDeviceToHost));
        }

        bool all_f16 = true, any_f16 = false, all_w8 = true, any_w8 = false;
        for (uint32_t e = 0u; e < n_slots; ++e) {
            all_f16 = all_f16 && (h_f16_ok[e] != 0u);
            any_f16 = any_f16 || (h_f16_ok[e] != 0u);
            all_w8  = all_w8  && (h_w8_ok[e]  != 0u);
            any_w8  = any_w8  || (h_w8_ok[e]  != 0u);
        }
        tbl->all_fp16_mma_safe = all_f16;
        tbl->any_fp16_mma_safe = any_f16;
        tbl->all_w8a8_eligible = all_w8;
        tbl->any_w8a8_eligible = any_w8;
        FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
        *out_table = tbl.release();
        return FTQ_OK;
    } catch (const std::bad_alloc &) {
        return FTQ_E_OUT_OF_MEMORY;
    }
}

void ftq_cuda_moe_table_destroy(ftq_cuda_moe_table *tbl) {
    if (!tbl) return;
    DeviceGuard guard;
    (void)guard.enter(tbl->device);
    delete tbl;
}

} // extern "C"
