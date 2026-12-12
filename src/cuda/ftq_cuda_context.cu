// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

__global__ void __launch_bounds__(256) check_i8_actual_overflow_kernel(
    Weights w, unsigned total_tr, unsigned rows, unsigned cols, int *d_ovf) {
    __shared__ uint16_t lut_signed_sm[FTQ_LUT_MAX_ENTRIES * 4u];
    load_lut_i8_signed_smem<256>(lut_signed_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    unsigned tpr_valid = (cols + 15u) / 16u;
    for (unsigned tr = blockIdx.x; tr < total_tr; tr += gridDim.x) {
        TileRowRate rate = tile_row_rate(w, tr);
        unsigned n_coarse = rate.nc >> 1;
        int half_step = rate.fine_bits ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
        int lf_m1 = rate.fine_bits ? int((1u << rate.fine_bits) - 1u) : 0;
        bool local_ovf = false;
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
                    unsigned idx = (h >> w.lut_shift) & w.lut_mask;
                    unsigned sg = ((h >> 15) & 1u) | ((h >> 30) & 2u);
                    uint16_t p = lut_signed_sm[(idx << 2) | sg];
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
        if (__any_sync(full, local_ovf) && lane == 0u) {
            atomicOr(d_ovf, 1);
        }
    }
}

// Tensor Core (mma.sync.m16n8k32.s32.s8.s8.s32) 融合 W8A8 GEMM：寄存器内解包 INT8 权重并复用 N_CHUNKS 个 8-token 片段。

} // namespace

namespace ftq_cuda_internal {

ftq_status resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                              const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                              uint32_t *out_entries) {
    if (!ftq_internal::is_lut_int8(lut_kind)) {
        if (out_entries) *out_entries = 0u;
        return FTQ_OK;
    }
    const uint32_t M = ftq_internal::lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u || M > FTQ_LUT_MAX_ENTRIES) return FTQ_E_UNSUPPORTED;
    const int8_t *p = static_cast<const int8_t *>(src);
    for (uint32_t m = 0u; m < M; ++m) {
        int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
        int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
        out[m] = uint16_t(uint8_t(qa)) | (uint16_t(uint8_t(qb)) << 8);
    }
    if (out_entries) *out_entries = M;
    return FTQ_OK;
}

bool probe_cpu_decode_uses_fma() {
    static const bool fused = [] {
        ftq_format fmt{};
        ftq_format_init(&fmt, 16u, 16u, 32u); /* nc=32, fb=2 */
        fmt.flags = FTQ_F_CUSTOM_LUT;
        fmt.lut_kind = FTQ_LUT_FP16_1024;
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        fmt.scale_kind = FTQ_SCALE_FP32;
        fmt.fine_delta = 1.f + std::numeric_limits<float>::epsilon();
        alignas(4) uint8_t tile[128]{};
        uint16_t lut[FTQ_LUT_FIB1024 * 2]{};
        lut[0] = 0x3E00u; /* 1.5 in IEEE FP16 */
        float scales[16];
        for (float &s : scales) s = 1.0f;
        ftq_tensor t{};
        t.fmt = fmt;
        t.payload = tile;
        t.payload_bytes = sizeof(tile);
        t.scales = scales;
        t.scales_bytes = sizeof(scales);
        t.lut = lut;
        float out[256]{};
        if (ftq_decode_f32(&t, 0u, 1u, out, 16 * (ptrdiff_t)sizeof(float), FTQ_DECODE_KEEP_ROTATED, nullptr) != FTQ_OK)
            return false;
        return out[0] == -1.5f * std::numeric_limits<float>::epsilon();
    }();
    return fused;
}

ftq_status alloc_scratch_async(ftq_cuda_ctx *ctx, void **ptr, size_t bytes, cudaStream_t stream) {
    if (ctx && ctx->scratch_pool) {
        return status(cudaMallocFromPoolAsync(ptr, bytes, ctx->scratch_pool, stream));
    }
    if (ctx && ctx->mempool_supported) {
        return status(cudaMallocAsync(ptr, bytes, stream));
    }
    return status(cudaMalloc(ptr, bytes));
}

ftq_status free_scratch_async(ftq_cuda_ctx *ctx, void *ptr, cudaStream_t stream) {
    if (!ptr) return FTQ_OK;
    if (ctx && (ctx->scratch_pool || ctx->mempool_supported)) {
        return status(cudaFreeAsync(ptr, stream));
    }
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    cudaError_t free_err = cudaFree(ptr);
    return status(sync_err != cudaSuccess ? sync_err : free_err);
}

bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &precise, const TileRowRate *rates, unsigned nr,
                         const TileRowRate &fixed) {
    float max_lut = 0.0f;
    for (unsigned i = 0; i < precise.entries; ++i) {
        if (!std::isfinite(precise.a[i]) || !std::isfinite(precise.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(precise.a[i]), std::fabs(precise.b[i])));
    }
    auto row_safe = [&](const TileRowRate &r) -> bool {
        if (r.fine_bits == 0u || r.fine_delta == 0.0f) return max_lut <= 65504.0f;
        if (!std::isfinite(r.fine_delta) || r.fine_delta < 6.103515625e-5f) return false;
        float half_range = 0.5f * float((1u << r.fine_bits) - 1u);
        float max_w = max_lut + half_range * r.fine_delta;
        return std::isfinite(max_w) && max_w <= 65504.0f;
    };
    if (rates) {
        for (unsigned r = 0; r < nr; ++r) {
            if (!row_safe(rates[r])) return false;
        }
        return true;
    }
    return row_safe(fixed);
}

ftq_status probe_actual_i8_overflow(const ftq_cuda_tensor &w, bool *out_ovf) {
    *out_ovf = false;
    if (w.i8_grid_mode != i8_grid_all_eligible || !w.lut_i8_u16.p || !w.may_have_i8_grid_overflow) {
        return FTQ_OK;
    }
    Buffer<int> d_ovf;
    FTQ_RETURN_IF_ERROR(d_ovf.alloc(1));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_ovf.p, 0, sizeof(int)));
    const unsigned ovf_rows = w.signs_out_ptr ? w.pr : w.fmt.rows;
    const unsigned ovf_cols = w.signs_in_ptr ? w.pc : w.fmt.cols;
    const unsigned total_tr = (ovf_rows + 15u) / 16u;
    const unsigned blocks = std::max(1u, std::min(total_tr, 1024u));
    check_i8_actual_overflow_kernel<<<blocks, 256>>>(w.view(), total_tr, ovf_rows, ovf_cols, d_ovf.p);
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    int h_ovf = 0;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(&h_ovf, d_ovf.p, sizeof(int), cudaMemcpyDeviceToHost));
    *out_ovf = (h_ovf != 0);
    return FTQ_OK;
}

ftq_status ensure_builtin_lut_cache(ftq_cuda_ctx *ctx) {
    if (!ctx) return FTQ_E_INVALID_ARG;
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    if (ctx->builtin_luts.empty()) {
        static constexpr uint8_t kKinds[4] = {
            FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512
        };
        std::vector<std::unique_ptr<BuiltinLutCacheEntry>> created;
        created.reserve(4);
        for (uint32_t k = 0; k < 4u; ++k) {
            uint8_t lk = kKinds[k];
            const void *raw = ftq_builtin_lut_resolve(lk, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1);
            if (!raw) return FTQ_E_UNSUPPORTED;
            std::unique_ptr<BuiltinLutCacheEntry> e(new(std::nothrow) BuiltinLutCacheEntry{});
            if (!e) return FTQ_E_OUT_OF_MEMORY;
            e->lut_kind = lk;
            e->lut_id = FTQ_LUT_ID_GAUSS_FIB;
            e->lut_version = FTQ_LUT_VER_V1;
            ftq_internal::PairLutF32 pr{};
            ftq_internal::resolve_lut_f32_from_raw(lk, raw, pr);
            e->entries = pr.entries;
            e->lut_shift = pr.shift;
            e->lut_mask = pr.mask;
            e->max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(lk, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1, raw);
            float mx = 0.0f;
            float2 pairs[FTQ_LUT_MAX_ENTRIES];
            for (uint32_t i = 0; i < pr.entries; ++i) {
                pairs[i] = {pr.a[i], pr.b[i]};
                mx = std::max(mx, std::max(std::fabs(pr.a[i]), std::fabs(pr.b[i])));
            }
            e->max_lut_f32 = mx;
            FTQ_RETURN_IF_ERROR(e->precise.upload(pairs, pr.entries));
            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], h2_entries = 0u;
            ftq_internal::resolve_lut_half2_u32(lk, raw, lut_h2, &h2_entries);
            FTQ_RETURN_IF_ERROR(e->lut_h2.upload(lut_h2, h2_entries));
            uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
            uint32_t i8_entries = 0u;
            FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(lk, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1, raw, lut_i8, &i8_entries));
            if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(e->lut_i8_u16.upload(lut_i8, i8_entries));
            created.push_back(std::move(e));
        }
        ctx->builtin_luts = std::move(created);
    }
    return FTQ_OK;
}

ftq_status get_builtin_lut_entry(ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version,
                                        const BuiltinLutCacheEntry **out_entry) {
    *out_entry = nullptr;
    if (lut_id != FTQ_LUT_ID_GAUSS_FIB || lut_version != FTQ_LUT_VER_V1 || lut_kind > 3u) return FTQ_OK;
    FTQ_RETURN_IF_ERROR(ensure_builtin_lut_cache(ctx));
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    *out_entry = ctx->builtin_luts[lut_kind].get();
    return FTQ_OK;
}

} // namespace ftq_cuda_internal

extern "C" {
ftq_status ftq_cuda_create(int device_id, ftq_cuda_ctx **out_ctx) {
    if (!out_ctx) return FTQ_E_INVALID_ARG;
    *out_ctx = nullptr;
    if (device_id < 0) return FTQ_E_INVALID_ARG;
    std::unique_ptr<ftq_cuda_ctx> ctx(new(std::nothrow) ftq_cuda_ctx{});
    if (!ctx) return FTQ_E_OUT_OF_MEMORY;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(device_id));
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetDeviceProperties(&ctx->prop, device_id));
    ctx->device = device_id;
    ctx->sm_count = (ctx->prop.multiProcessorCount > 0) ? unsigned(ctx->prop.multiProcessorCount) : 1u;
    int mempool_supported = 0;
    if (cudaDeviceGetAttribute(&mempool_supported, cudaDevAttrMemoryPoolsSupported, device_id) == cudaSuccess &&
        mempool_supported) {
        ctx->mempool_supported = true;
        cudaMemPoolProps props{};
        props.allocType = cudaMemAllocationTypePinned;
        props.handleTypes = cudaMemHandleTypeNone;
        props.location.type = cudaMemLocationTypeDevice;
        props.location.id = device_id;
        if (cudaMemPoolCreate(&ctx->scratch_pool, &props) == cudaSuccess && ctx->scratch_pool) {
            uint64_t threshold = 256ULL << 20;
            (void)cudaMemPoolSetAttribute(ctx->scratch_pool, cudaMemPoolAttrReleaseThreshold, &threshold);
        } else {
            ctx->scratch_pool = nullptr;
            (void)cudaGetLastError();
        }
    }
    *out_ctx = ctx.release();
    return FTQ_OK;
}
void ftq_cuda_destroy(ftq_cuda_ctx *ctx) {
    if (!ctx) return;
    DeviceGuard guard;
    (void)guard.enter(ctx->device);
    if (ctx->scratch_pool) {
        (void)cudaMemPoolDestroy(ctx->scratch_pool);
        ctx->scratch_pool = nullptr;
    }
    delete ctx;
}
const char *ftq_cuda_device_name(const ftq_cuda_ctx *ctx) {
    return ctx ? ctx->prop.name : nullptr;
}
ftq_status ftq_cuda_tensor_create(ftq_cuda_ctx *ctx, const ftq_tensor *t, ftq_cuda_tensor **out) {
    if (!out) return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !t) return FTQ_E_INVALID_ARG;
    FTQ_RETURN_IF_ERROR(ftq_tensor_validate(t));
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    std::unique_ptr<ftq_cuda_tensor> w(new(std::nothrow) ftq_cuda_tensor{});
    if (!w) return FTQ_E_OUT_OF_MEMORY;
    w->fmt = t->fmt;
    w->device = ctx->device;
    w->sm_major = ctx->prop.major;
    w->pr = ftq_internal::padded_rows_for(t->fmt);
    w->pc = ftq_internal::padded_cols_for(t->fmt);
    if (!w->pr || !w->pc) return FTQ_E_BAD_SHAPE;
    unsigned nr = w->pr / 16;
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
    w->may_have_i8_grid_overflow = false;
    std::unique_ptr<TileRowRate[]> h_var_rows;
    if (t->fmt.flags & FTQ_F_VAR_RATE) {
        h_var_rows.reset(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_var_rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = t->row_meta[r];
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var_rows[r]));
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[r] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr) ? i8_grid_all_eligible
                        : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        if (w->i8_grid_mode == i8_grid_mixed) {
            FTQ_RETURN_IF_ERROR(w->tile_row_i8_grid_eligible.upload(host_tile_row_i8_grid_eligible.get(), nr));
        }
        w->packed_payload_bytes = h_var_rows[nr - 1].byte_offset + size_t(w->pc / 16) * h_var_rows[nr - 1].tile_bytes;
        FTQ_RETURN_IF_ERROR(w->rates.upload(h_var_rows.get(), nr));
    } else {
        FTQ_RETURN_IF_ERROR(make_tile_row_rate(t->fmt.rate_q3, t->fmt.fine_delta, 0, w->fixed));
        auto cls = ftq_internal::classify_tile_row_i8_grid(
            t->fmt.lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta, max_lut_abs_i8);
        w->i8_grid_mode = (cls != ftq_internal::I8GridClass::off_grid) ? i8_grid_all_eligible : i8_grid_none_eligible;
        w->may_have_i8_grid_overflow = (cls == ftq_internal::I8GridClass::grid_may_overflow);
        w->packed_payload_bytes = size_t(nr) * (w->pc / 16) * w->fixed.tile_bytes;
    }
    w->readable_payload_bytes = w->packed_payload_bytes;
    w->payload_storage_bytes = w->packed_payload_bytes;
    if (!w->rates.p) {
        w->tile_row_width_bytes = w->packed_payload_bytes / nr;
        w->tile_row_pitch_bytes = w->tile_row_width_bytes;
    }
    if (ctx->prop.major == 8 && ctx->prop.minor == 9 && !w->rates.p && w->fixed.fine_bits == 4 &&
        w->fixed.nc == 32 && w->tile_row_pitch_bytes % 4096 == 0 &&
        w->tile_row_pitch_bytes <= ctx->prop.memPitch - 128) {
        // Offset successive tile rows within a page on Ada. The 192-byte
        // tile otherwise starts every CTA at the same page-relative offset.
        size_t width = w->tile_row_pitch_bytes;
        w->tile_row_pitch_bytes += 128;
        if (w->tile_row_pitch_bytes > SIZE_MAX / nr) return FTQ_E_OUT_OF_MEMORY;
        w->payload_storage_bytes = size_t(nr) * w->tile_row_pitch_bytes;
        w->readable_payload_bytes = w->payload_storage_bytes;
        FTQ_RETURN_IF_ERROR(w->payload.alloc(w->payload_storage_bytes));
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy2D(w->payload.p, w->tile_row_pitch_bytes, t->payload, width,
                                              width, nr, cudaMemcpyHostToDevice));
    } else {
        FTQ_RETURN_IF_ERROR(w->payload.upload(t->payload, w->packed_payload_bytes));
    }
    std::unique_ptr<float[]> scales(new(std::nothrow) float[w->pr]);
    if (!scales) return FTQ_E_OUT_OF_MEMORY;
    for (unsigned r = 0; r < w->pr; ++r) scales[r] = ftq_internal::load_row_scale(t, r);
    FTQ_RETURN_IF_ERROR(w->scales.upload(scales.get(), w->pr));
    ftq_internal::PairLutF32 precise;
    ftq_internal::resolve_lut_f32(t, precise);
    w->fp16_mma_safe = check_fp16_mma_safe(precise, h_var_rows.get(), nr, w->fixed);
    float2 pairs[FTQ_LUT_MAX_ENTRIES];
    for (unsigned i = 0; i < precise.entries; ++i) pairs[i] = {precise.a[i], precise.b[i]};
    FTQ_RETURN_IF_ERROR(w->precise.upload(pairs, precise.entries));
    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], entries;
    ftq_internal::resolve_lut_half2_u32(t->fmt.lut_kind, t->lut, lut_h2, &entries);
    FTQ_RETURN_IF_ERROR(w->lut_h2.upload(lut_h2, entries));
    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_entries = 0u;
    FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut, lut_i8, &i8_entries));
    if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(w->lut_i8_u16.upload(lut_i8, i8_entries));
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;
    if (t->fmt.flags & FTQ_F_ROT_IN_128) FTQ_RETURN_IF_ERROR(w->signs_in.upload(t->signs_in, w->pc / 8));
    if (t->fmt.flags & FTQ_F_ROT_OUT_128) FTQ_RETURN_IF_ERROR(w->signs_out.upload(t->signs_out, w->pr / 8));
    w->payload_ptr = w->payload.p;
    w->scales_ptr = w->scales.p;
    w->signs_in_ptr = w->signs_in.p;
    w->signs_out_ptr = w->signs_out.p;
    FTQ_RETURN_IF_ERROR(probe_actual_i8_overflow(*w, &w->has_actual_i8_overflow));
    if (w->i8_grid_mode != i8_grid_all_eligible || w->may_have_i8_grid_overflow) {
        const unsigned total_tr = w->pr / 16u;
        const unsigned tpr_log = (w->fmt.cols + 15u) / 16u;
        const bool fused = probe_cpu_decode_uses_fma();
        const uint8_t *eligible_ptr = (w->i8_grid_mode == i8_grid_mixed) ? w->tile_row_i8_grid_eligible.p : nullptr;
        FTQ_RETURN_IF_ERROR(w->i8_logical_scales.alloc(w->fmt.rows));
        FTQ_RETURN_IF_ERROR(w->i8_logical_inv.alloc(w->fmt.rows));
        FTQ_RETURN_IF_ERROR(launch_precompute_i8_row_params(
            w->view(), total_tr, tpr_log, w->fmt.rows, w->fmt.cols,
            w->i8_logical_scales.p, w->i8_logical_inv.p, fused, w->i8_grid_mode, eligible_ptr));
        if (w->pr != w->fmt.rows || w->pc != w->fmt.cols) {
            FTQ_RETURN_IF_ERROR(w->i8_padded_scales.alloc(w->pr));
            FTQ_RETURN_IF_ERROR(w->i8_padded_inv.alloc(w->pr));
            FTQ_RETURN_IF_ERROR(launch_precompute_i8_row_params(
                w->view(), total_tr, w->pc / 16u, w->pr, w->pc,
                w->i8_padded_scales.p, w->i8_padded_inv.p, fused, w->i8_grid_mode, eligible_ptr));
        }
        w->has_i8_cache = true;
    }
    // Publish only after pageable host uploads are visible to nonblocking streams.
    FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
    *out = w.release();
    return FTQ_OK;
}

ftq_status ftq_cuda_tensor_from_device_ptrs(ftq_cuda_ctx *ctx, const ftq_format *fmt,
                                            const ftq_cuda_device_spans *sp,
                                            ftq_cuda_tensor **out) {
    if (!out) return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !fmt || !sp || !sp->d_payload || !sp->d_scales) return FTQ_E_INVALID_ARG;
    FTQ_RETURN_IF_ERROR(ftq_format_validate(fmt));
    if ((reinterpret_cast<uintptr_t>(sp->d_payload) & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    const uintptr_t sc_align = (fmt->scale_kind == FTQ_SCALE_FP32) ? 3u : 1u;
    if ((reinterpret_cast<uintptr_t>(sp->d_scales) & sc_align) != 0u) return FTQ_E_BAD_ALIGNMENT;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));

    std::unique_ptr<ftq_cuda_tensor> w(new(std::nothrow) ftq_cuda_tensor{});
    if (!w) return FTQ_E_OUT_OF_MEMORY;
    w->fmt = *fmt;
    w->device = ctx->device;
    w->sm_major = ctx->prop.major;
    w->pr = ftq_internal::padded_rows_for(*fmt);
    w->pc = ftq_internal::padded_cols_for(*fmt);
    if (!w->pr || !w->pc) return FTQ_E_BAD_SHAPE;
    unsigned nr = w->pr / 16;

    const uint64_t need_scales = uint64_t(w->pr) * (fmt->scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (sp->scales_bytes != need_scales) return FTQ_E_CORRUPT;

    std::unique_ptr<TileRowRate[]> h_var_rows;
    w->may_have_i8_grid_overflow = false;
    if (fmt->flags & FTQ_F_VAR_RATE) {
        if (sp->tile_row_pitch_bytes != 0u) return FTQ_E_INVALID_ARG;
        uint64_t need_rm = uint64_t(nr) * sizeof(ftq_row_meta);
        if (!sp->d_row_meta || sp->row_meta_bytes != need_rm) return FTQ_E_CORRUPT;
        std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
        h_var_rows.reset(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_rm || !h_var_rows || !host_tile_row_i8_grid_eligible) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), sp->d_row_meta, size_t(need_rm), cudaMemcpyDeviceToHost));
        uint64_t expect_off = 0;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = h_rm[r];
            if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                return FTQ_E_CORRUPT;
            if (m.byte_offset != expect_off) return FTQ_E_CORRUPT;
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var_rows[r]));
            host_tile_row_i8_grid_eligible[r] = ftq_internal::is_tile_row_i8_grid_eligible(
                fmt->lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta) ? 1u : 0u;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
            uint64_t row_b = uint64_t(w->pc / 16) * h_var_rows[r].tile_bytes;
            if (row_b > UINT64_MAX - expect_off) return FTQ_E_BAD_SHAPE;
            expect_off += row_b;
        }
        if (expect_off > SIZE_MAX || sp->payload_bytes < expect_off) return FTQ_E_CORRUPT;
        w->i8_grid_mode = (num_eligible_tile_rows == nr) ? i8_grid_all_eligible
                        : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        if (w->i8_grid_mode == i8_grid_mixed) {
            FTQ_RETURN_IF_ERROR(w->tile_row_i8_grid_eligible.upload(host_tile_row_i8_grid_eligible.get(), nr));
        }
        w->packed_payload_bytes = size_t(expect_off);
        w->readable_payload_bytes = w->packed_payload_bytes;
        w->payload_storage_bytes = w->packed_payload_bytes;
        FTQ_RETURN_IF_ERROR(w->rates.upload(h_var_rows.get(), nr));
    } else {
        FTQ_RETURN_IF_ERROR(make_tile_row_rate(fmt->rate_q3, fmt->fine_delta, 0, w->fixed));
        w->i8_grid_mode = ftq_internal::is_tile_row_i8_grid_eligible(
            fmt->lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta)
            ? i8_grid_all_eligible : i8_grid_none_eligible;
        size_t row_w = 0, tight_bytes = 0, span_prev = 0, min_bytes = 0, stor_bytes = 0;
        if (!ftq_internal::safe_mul_size(size_t(w->pc / 16), size_t(w->fixed.tile_bytes), &row_w) ||
            !ftq_internal::safe_mul_size(size_t(nr), row_w, &tight_bytes))
            return FTQ_E_BAD_SHAPE;
        if (sp->tile_row_pitch_bytes > SIZE_MAX) return FTQ_E_BAD_SHAPE;
        size_t pitch = sp->tile_row_pitch_bytes ? size_t(sp->tile_row_pitch_bytes) : row_w;
        if (pitch < row_w || (pitch & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;
        if (!ftq_internal::safe_mul_size(size_t(nr - 1), pitch, &span_prev) ||
            !ftq_internal::safe_add_size(span_prev, row_w, &min_bytes) ||
            !ftq_internal::safe_mul_size(size_t(nr), pitch, &stor_bytes))
            return FTQ_E_BAD_SHAPE;
        if (sp->payload_bytes < min_bytes) return FTQ_E_CORRUPT;
        w->tile_row_width_bytes = row_w;
        w->tile_row_pitch_bytes = pitch;
        w->packed_payload_bytes = tight_bytes;
        w->readable_payload_bytes = min_bytes;
        w->payload_storage_bytes = stor_bytes;
    }
    /* Borrow caller's device payload zero-copy (never repack or free). */
    w->payload_ptr = sp->d_payload;

    /* Scales: borrow directly if FP32, or convert tiny FP16 scales into FP32 sidecar. */
    if (fmt->scale_kind == FTQ_SCALE_FP32) {
        w->scales_ptr = reinterpret_cast<const float *>(sp->d_scales);
    } else {
        std::unique_ptr<uint16_t[]> h_sc16(new(std::nothrow) uint16_t[w->pr]);
        std::unique_ptr<float[]> h_sc32(new(std::nothrow) float[w->pr]);
        if (!h_sc16 || !h_sc32) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_sc16.get(), sp->d_scales, size_t(need_scales), cudaMemcpyDeviceToHost));
        for (unsigned r = 0; r < w->pr; ++r) {
            float sc = ftq_internal::fp16_to_fp32(h_sc16[r]);
            if (!std::isfinite(sc) || sc < 0.0f) return FTQ_E_CORRUPT;
            h_sc32[r] = sc;
        }
        FTQ_RETURN_IF_ERROR(w->scales.upload(h_sc32.get(), w->pr));
        w->scales_ptr = w->scales.p;
    }

    /* LUT sidecars (tiny: <= 8 KB): resolve built-in or copy custom LUT from device. */
    const void *h_lut_ptr = nullptr;
    std::unique_ptr<uint8_t[]> h_lut_buf;
    if (fmt->flags & FTQ_F_CUSTOM_LUT) {
        size_t lb = ftq_lut_byte_size(fmt->lut_kind);
        if (!sp->d_lut || sp->lut_bytes != lb) return FTQ_E_CORRUPT;
        h_lut_buf.reset(new(std::nothrow) uint8_t[lb]);
        if (!h_lut_buf) return FTQ_E_OUT_OF_MEMORY;
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_lut_buf.get(), sp->d_lut, lb, cudaMemcpyDeviceToHost));
        if (ftq_internal::is_lut_int8(fmt->lut_kind)) {
            const int8_t *p = reinterpret_cast<const int8_t *>(h_lut_buf.get());
            for (size_t i = 0; i < lb; ++i) if (p[i] < 0) return FTQ_E_CORRUPT;
        } else {
            for (size_t i = 0; i < lb; i += 2) {
                float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(h_lut_buf.get() + i));
                if (!std::isfinite(v)) return FTQ_E_CORRUPT;
            }
        }
        h_lut_ptr = h_lut_buf.get();
    } else {
        h_lut_ptr = ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
        if (!h_lut_ptr) return FTQ_E_UNSUPPORTED;
    }
    ftq_internal::PairLutF32 precise;
    ftq_internal::resolve_lut_f32_from_raw(fmt->lut_kind, h_lut_ptr, precise);
    w->fp16_mma_safe = check_fp16_mma_safe(precise, h_var_rows.get(), nr, w->fixed);
    float2 pairs[FTQ_LUT_MAX_ENTRIES];
    for (unsigned i = 0; i < precise.entries; ++i) pairs[i] = {precise.a[i], precise.b[i]};
    FTQ_RETURN_IF_ERROR(w->precise.upload(pairs, precise.entries));
    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], entries;
    ftq_internal::resolve_lut_half2_u32(fmt->lut_kind, h_lut_ptr, lut_h2, &entries);
    FTQ_RETURN_IF_ERROR(w->lut_h2.upload(lut_h2, entries));
    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_entries = 0u;
    FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(fmt->lut_kind, fmt->lut_id, fmt->lut_version, h_lut_ptr, lut_i8, &i8_entries));
    if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(w->lut_i8_u16.upload(lut_i8, i8_entries));
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;
    if (w->i8_grid_mode != i8_grid_none_eligible) {
        const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
            fmt->lut_kind, fmt->lut_id, fmt->lut_version, h_lut_ptr);
        if (h_var_rows) {
            for (unsigned r = 0; r < nr; ++r) {
                if (ftq_internal::classify_tile_row_i8_grid(
                        fmt->lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta, max_lut_abs_i8) ==
                    ftq_internal::I8GridClass::grid_may_overflow) {
                    w->may_have_i8_grid_overflow = true;
                    break;
                }
            }
        } else {
            w->may_have_i8_grid_overflow = (ftq_internal::classify_tile_row_i8_grid(
                fmt->lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta, max_lut_abs_i8) ==
                ftq_internal::I8GridClass::grid_may_overflow);
        }
    }

    /* Borrow signs_in / signs_out directly on device (zero copy). */
    if (fmt->flags & FTQ_F_ROT_IN_128) {
        if (!sp->d_signs_in || sp->signs_in_bytes != uint64_t(w->pc / 8)) return FTQ_E_CORRUPT;
        w->signs_in_ptr = sp->d_signs_in;
    }
    if (fmt->flags & FTQ_F_ROT_OUT_128) {
        if (!sp->d_signs_out || sp->signs_out_bytes != uint64_t(w->pr / 8)) return FTQ_E_CORRUPT;
        w->signs_out_ptr = sp->d_signs_out;
    }
    FTQ_RETURN_IF_ERROR(probe_actual_i8_overflow(*w, &w->has_actual_i8_overflow));
    FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
    *out = w.release();
    return FTQ_OK;
}

ftq_status ftq_cuda_tensor_from_device_blob(ftq_cuda_ctx *ctx, const uint8_t hdr64[64],
                                            const uint8_t *d_blob, uint64_t blob_bytes,
                                            ftq_cuda_tensor **out) {
    if (!out) return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !hdr64 || !d_blob) return FTQ_E_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_blob) & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    ftq_blob_layout lay{};
    FTQ_RETURN_IF_ERROR(ftq_blob_parse_header(hdr64, blob_bytes, &lay));
    ftq_cuda_device_spans sp{};
    sp.d_payload = d_blob + lay.payload_offset;
    sp.payload_bytes = lay.payload_bytes;
    sp.d_scales = d_blob + lay.scales_offset;
    sp.scales_bytes = lay.scales_bytes;
    if (lay.lut_bytes) {
        sp.d_lut = d_blob + lay.lut_offset;
        sp.lut_bytes = lay.lut_bytes;
    }
    if (lay.signs_in_bytes) {
        sp.d_signs_in = d_blob + lay.signs_in_offset;
        sp.signs_in_bytes = lay.signs_in_bytes;
    }
    if (lay.signs_out_bytes) {
        sp.d_signs_out = d_blob + lay.signs_out_offset;
        sp.signs_out_bytes = lay.signs_out_bytes;
    }
    if (lay.row_meta_bytes) {
        sp.d_row_meta = d_blob + lay.row_meta_offset;
        sp.row_meta_bytes = lay.row_meta_bytes;
    }
    return ftq_cuda_tensor_from_device_ptrs(ctx, &lay.fmt, &sp, out);
}

void ftq_cuda_tensor_destroy(ftq_cuda_tensor *w) {
    if (w) {
        DeviceGuard guard;
        (void)guard.enter(w->device);
        delete w;
    }
}

int ftq_cuda_tensor_is_w8a8_eligible(const ftq_cuda_tensor *w) {
    return (w && w->sm_major >= 8 && w->i8_grid_mode == i8_grid_all_eligible &&
            w->lut_i8_u16.p != nullptr && !w->has_actual_i8_overflow) ? 1 : 0;
}

} // extern "C"
