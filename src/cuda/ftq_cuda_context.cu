// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"
#include <cstring>

using namespace ftq_cuda_internal;

namespace {

#if defined(FTQ_VERIFY_I8_OVERFLOW)
__global__ void __launch_bounds__(256) check_i8_actual_overflow_kernel(
    Weights w, unsigned total_tr, unsigned rows, unsigned cols,
    const uint8_t *tile_row_i8_grid_eligible, int *d_ovf) {
    __shared__ uint16_t lut_signed_sm[FTQ_LUT_MAX_ENTRIES * 4u];
    load_lut_i8_signed_smem<256>(lut_signed_sm, w);
    unsigned warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned r0 = lane >> 3, i = lane & 7u;
    unsigned tpr_valid = (cols + 15u) / 16u;
    for (unsigned tr = blockIdx.x; tr < total_tr; tr += gridDim.x) {
        if (tile_row_i8_grid_eligible && tile_row_i8_grid_eligible[tr] == 0u) continue;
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
#endif

// Tensor Core (mma.sync.m16n8k32.s32.s8.s8.s32) fused W8A8 GEMM: unpack INT8 weights in registers and reuse N_CHUNKS 8-token slices.

} // namespace

namespace ftq_cuda_internal {

ftq_status resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                              const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                              uint32_t *out_entries) {
    if (!ftq_internal::is_lut_dyadic_i8_grid(lut_kind)) {
        if (out_entries) *out_entries = 0u;
        return FTQ_OK;
    }
    const uint32_t M = ftq_internal::lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u || M > FTQ_LUT_MAX_ENTRIES) return FTQ_ERROR_UNSUPPORTED;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_LUT, 1);
#endif
    if (ftq_internal::is_lut_e2m1(lut_kind)) {
        const uint8_t *p = static_cast<const uint8_t *>(src);
        for (uint32_t m = 0u; m < M; ++m) {
            const uint8_t b = p[m];
            const uint8_t qa = uint8_t(ftq_internal::kE2M1DyadicLevelsI8[b & 7u]);
            const uint8_t qb = uint8_t(ftq_internal::kE2M1DyadicLevelsI8[(b >> 4u) & 7u]);
            out[m] = uint16_t(qa) | (uint16_t(qb) << 8u);
        }
    } else {
        const int8_t *p = static_cast<const int8_t *>(src);
        for (uint32_t m = 0u; m < M; ++m) {
            int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
            int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
            out[m] = uint16_t(uint8_t(qa)) | (uint16_t(uint8_t(qb)) << 8u);
        }
    }
    if (out_entries) *out_entries = M;
    return FTQ_OK;
}

bool probe_cpu_decode_uses_fma() {
    static const bool fused = [] {
        ftq_format fmt{};
        ftq_format_init(&fmt, 16u, 16u, 32u); /* nc=32, fb=2 */
        fmt.flags = FTQ_FLAG_CUSTOM_LUT;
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
        ftq_ctx *cpu_ctx = nullptr;
        if (ftq_ctx_create_cpu(nullptr, &cpu_ctx) != FTQ_OK || !cpu_ctx) return false;
        ftq_sections sec{};
        ftq_sections_init(&sec);
        sec.payload = ftq_buf_ptr(tile, sizeof(tile));
        sec.scales = ftq_buf_ptr(scales, sizeof(scales));
        sec.lut = ftq_buf_ptr(lut, sizeof(lut));
        ftq_weight_bind_desc bd{};
        ftq_weight_bind_desc_init(&bd);
        bd.flags = FTQ_BIND_FROM_SECTIONS;
        bd.fmt = &fmt;
        bd.sections = &sec;
        ftq_weight *w = nullptr;
        if (ftq_weight_bind(cpu_ctx, &bd, &w) != FTQ_OK) {
            ftq_ctx_destroy(cpu_ctx);
            return false;
        }
        float out[256]{};
        ftq_decode_op op{};
        ftq_decode_op_init(&op);
        op.tile_row_begin = 0u;
        op.tile_row_end = 1u;
        op.dst_dtype = FTQ_DTYPE_F32;
        op.domain = FTQ_DOMAIN_STORED;
        op.flags = FTQ_DECODE_KEEP_ROTATED;
        op.dst = ftq_buf_ptr(out, sizeof(out));
        op.dst_row_stride_bytes = 16u * sizeof(float);
        ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 1u, ftq_buf_null());
        const ftq_status st = ftq_decode(cpu_ctx, &cmd, w, &op);
        ftq_weight_destroy(w);
        ftq_ctx_destroy(cpu_ctx);
        if (st != FTQ_OK) return false;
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

struct SplitKPool {
    static constexpr size_t kMaxStreamSlots = 16u;
    static constexpr size_t kSlotPartialsBytes = size_t(256u) * 8u * 32u * sizeof(float);
    static constexpr size_t kSlotCounterBytes = size_t(512u) * sizeof(uint32_t);
    static constexpr size_t kSlotStrideBytes = kSlotPartialsBytes + kSlotCounterBytes;
    static_assert((kSlotPartialsBytes % 256u) == 0u, "SplitK partials slice must be 256-byte aligned");
    static_assert((kSlotStrideBytes % 256u) == 0u, "SplitK slot stride must be 256-byte aligned");

    int device = 0;
    std::mutex mtx;
    uint8_t *base = nullptr;
    size_t slot_count = 0u;
    size_t next_slot = 0u;
    uint64_t slot_keys[kMaxStreamSlots] = {};

    ~SplitKPool() {
        if (base) {
            DeviceGuard guard;
            (void)guard.enter(device);
            (void)cudaFree(base);
            base = nullptr;
        }
    }
};

static void preallocate_splitk_pool(SplitKPool *pool, int device) {
    pool->device = device;
    const size_t total = SplitKPool::kMaxStreamSlots * SplitKPool::kSlotStrideBytes;
    void *raw = nullptr;
    if (cudaMalloc(&raw, total) != cudaSuccess || !raw) {
        (void)cudaGetLastError();
        return;
    }
    cudaStream_t init_st = nullptr;
    if (cudaStreamCreateWithFlags(&init_st, cudaStreamNonBlocking) != cudaSuccess || !init_st) {
        (void)cudaGetLastError();
        (void)cudaFree(raw);
        return;
    }
    const cudaError_t memset_err = cudaMemsetAsync(raw, 0, total, init_st);
    const cudaError_t sync_err = (memset_err == cudaSuccess) ? cudaStreamSynchronize(init_st) : memset_err;
    (void)cudaStreamDestroy(init_st);
    if (sync_err != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(raw);
        return;
    }
    pool->base = static_cast<uint8_t *>(raw);
    pool->slot_count = SplitKPool::kMaxStreamSlots;
}

ftq_status try_acquire_splitk_slot(
    ftq_cuda_ctx *ctx, unsigned tr_count, unsigned split_k, unsigned partials_per_tr_sk,
    SplitKScratch *out, bool *out_acquired, cudaStream_t stream) {
    if (!out || !out_acquired) return FTQ_ERROR_INVALID_ARG;
    *out = SplitKScratch{};
    *out_acquired = false;
    if (!ctx || !ctx->splitk_pool) return FTQ_ERROR_UNSUPPORTED;
    if (tr_count == 0u || split_k < 2u || partials_per_tr_sk == 0u) return FTQ_ERROR_INVALID_ARG;
    size_t p_elems = 0u, p_bytes = 0u, p_aligned = 0u, c_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(tr_count), size_t(split_k), &p_elems) ||
        !ftq_internal::safe_mul_size(p_elems, size_t(partials_per_tr_sk), &p_elems) ||
        !ftq_internal::safe_mul_size(p_elems, sizeof(float), &p_bytes) ||
        !align256_size(p_bytes, &p_aligned) ||
        !ftq_internal::safe_mul_size(size_t(tr_count), sizeof(uint32_t), &c_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    SplitKPool *pool = ctx->splitk_pool.get();
    if (!pool->base || pool->slot_count == 0u ||
        p_aligned > SplitKPool::kSlotPartialsBytes || c_bytes > SplitKPool::kSlotCounterBytes) {
        return FTQ_OK;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err != cudaSuccess) {
        return status(cap_err);
    }
    if (cap_status == cudaStreamCaptureStatusInvalidated) {
        return status(cudaErrorStreamCaptureInvalidated);
    }
    if (cap_status == cudaStreamCaptureStatusActive) {
        // Bypass persistent scratch during CUDA Graph capture so concurrent clones of the
        // same instantiated graph never share partials/counters.
        return FTQ_OK;
    }

    uint64_t stream_key = 0u;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    unsigned long long sid = 0ull;
    if (cudaStreamGetId(stream, &sid) != cudaSuccess) {
        (void)cudaGetLastError();
        return FTQ_OK;
    }
    stream_key = uint64_t(sid);
#else
    if (stream == nullptr || stream == cudaStreamPerThread) {
        return FTQ_OK;
    }
    stream_key = uint64_t(reinterpret_cast<uintptr_t>(stream));
#endif

    std::lock_guard<std::mutex> lk(pool->mtx);
    size_t slot_idx = pool->next_slot;
    for (size_t i = 0u; i < pool->next_slot; ++i) {
        if (pool->slot_keys[i] == stream_key) {
            slot_idx = i;
            break;
        }
    }
    if (slot_idx == pool->next_slot) {
        if (pool->next_slot >= pool->slot_count) {
            return FTQ_OK;
        }
        pool->slot_keys[slot_idx] = stream_key;
        pool->next_slot = slot_idx + 1u;
    }
    uint8_t *slot_ptr = pool->base + slot_idx * SplitKPool::kSlotStrideBytes;
    out->partials = reinterpret_cast<float *>(slot_ptr);
    out->counters = reinterpret_cast<uint32_t *>(slot_ptr + SplitKPool::kSlotPartialsBytes);
    *out_acquired = true;
    return FTQ_OK;
}

bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &precise, const TileRowRate *rates, unsigned nr,
                         const TileRowRate &fixed, float *out_max_abs_w) {
    if (out_max_abs_w) *out_max_abs_w = std::numeric_limits<float>::infinity();
    float max_lut = 0.0f;
    for (unsigned i = 0; i < precise.entries; ++i) {
        if (!std::isfinite(precise.a[i]) || !std::isfinite(precise.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(precise.a[i]), std::fabs(precise.b[i])));
    }
    if (max_lut > 65504.0f) return false;
    const uint16_t max_lut_bits = ftq_internal::fp32_to_fp16(max_lut);
    if ((max_lut_bits & 0x7C00u) == 0x7C00u) return false;
    const float max_lut_h = ftq_internal::fp16_to_fp32(max_lut_bits);

    float max_abs_w = 0.0f;
    bool safe = true;
    auto is_f16_inf = [](uint16_t bits) constexpr -> bool {
        return (bits & 0x7C00u) == 0x7C00u;
    };
    auto row_safe = [&](const TileRowRate &r) -> bool {
        if (r.fine_bits == 0u || r.fine_delta == 0.0f) {
            max_abs_w = std::max(max_abs_w, std::max(max_lut, max_lut_h));
            return max_lut <= 65504.0f;
        }
        if (!std::isfinite(r.fine_delta) || r.fine_delta < 6.103515625e-5f || r.fine_delta > 65504.0f) return false;
        const uint16_t h_delta_bits = ftq_internal::fp32_to_fp16(r.fine_delta);
        if (is_f16_inf(h_delta_bits) || (h_delta_bits & 0x7FFFu) < 0x0400u) return false;
        const float h_delta = ftq_internal::fp16_to_fp32(h_delta_bits);
        const float max_c = float((1u << r.fine_bits) - 1u);
        const float half_range = 0.5f * max_c;

        const uint16_t bias_mag_bits = ftq_internal::fp32_to_fp16(half_range * r.fine_delta);
        const uint16_t fine_prod_bits = ftq_internal::fp32_to_fp16(half_range * h_delta);
        if (is_f16_inf(bias_mag_bits) || is_f16_inf(fine_prod_bits)) return false;
        const float bias_mag_h = ftq_internal::fp16_to_fp32(bias_mag_bits);
        const float fine_prod_h = ftq_internal::fp16_to_fp32(fine_prod_bits);

        const float max_w_f32 = max_lut + half_range * r.fine_delta;
        if (!std::isfinite(max_w_f32) || max_w_f32 > 65504.0f) return false;

        const uint16_t p1_bits = ftq_internal::fp32_to_fp16(std::fma(r.fine_delta, half_range, max_lut_h));
        const uint16_t p2_bits = ftq_internal::fp32_to_fp16(max_lut_h + bias_mag_h);
        const uint16_t p2b_bits = ftq_internal::fp32_to_fp16(max_lut_h + fine_prod_h);
        const uint16_t sh_pos_bits = ftq_internal::fp32_to_fp16(max_lut_h - bias_mag_h);
        if (is_f16_inf(p1_bits) || is_f16_inf(p2_bits) || is_f16_inf(p2b_bits) || is_f16_inf(sh_pos_bits)) {
            return false;
        }
        const float sh_pos_h = ftq_internal::fp16_to_fp32(sh_pos_bits);
        const uint16_t p3_bits = ftq_internal::fp32_to_fp16(std::fma(max_c, h_delta, sh_pos_h));
        const uint16_t fused_h_bits = ftq_internal::fp32_to_fp16(std::fma(half_range, h_delta, max_lut_h));
        if (is_f16_inf(p3_bits) || is_f16_inf(fused_h_bits)) return false;

        float row_max = max_w_f32;
        row_max = std::max(row_max, ftq_internal::fp16_to_fp32(p1_bits & 0x7FFFu));
        row_max = std::max(row_max, ftq_internal::fp16_to_fp32(p2_bits & 0x7FFFu));
        row_max = std::max(row_max, ftq_internal::fp16_to_fp32(p2b_bits & 0x7FFFu));
        row_max = std::max(row_max, ftq_internal::fp16_to_fp32(p3_bits & 0x7FFFu));
        row_max = std::max(row_max, ftq_internal::fp16_to_fp32(fused_h_bits & 0x7FFFu));
        max_abs_w = std::max(max_abs_w, row_max);
        return row_max <= 65504.0f;
    };
    if (rates) {
        for (unsigned r = 0; r < nr; ++r) {
            if (!row_safe(rates[r])) safe = false;
        }
    } else {
        if (!row_safe(fixed)) safe = false;
    }
    if (out_max_abs_w) *out_max_abs_w = safe ? max_abs_w : std::numeric_limits<float>::infinity();
    return safe;
}

#if defined(FTQ_VERIFY_I8_OVERFLOW)
ftq_status probe_actual_i8_overflow(const ftq_cuda_tensor &w, bool *out_ovf) {
    *out_ovf = false;
    if (w.i8_grid_mode == i8_grid_none_eligible || !w.lut_i8_u16_ptr || !w.may_have_i8_grid_overflow) {
        return FTQ_OK;
    }
    Buffer<int> d_ovf;
    FTQ_RETURN_IF_ERROR(d_ovf.alloc(1));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(d_ovf.p, 0, sizeof(int)));
    const unsigned ovf_rows = w.signs_out_ptr ? w.pr : w.fmt.rows;
    const unsigned ovf_cols = w.signs_in_ptr ? w.pc : w.fmt.cols;
    const unsigned total_tr = (ovf_rows + 15u) / 16u;
    const unsigned blocks = std::max(1u, std::min(total_tr, 1024u));
    const uint8_t *eligible_ptr = (w.i8_grid_mode == i8_grid_mixed) ? w.tile_row_i8_grid_eligible.p : nullptr;
    check_i8_actual_overflow_kernel<<<blocks, 256>>>(w.view(), total_tr, ovf_rows, ovf_cols, eligible_ptr, d_ovf.p);
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    int h_ovf = 0;
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(&h_ovf, d_ovf.p, sizeof(int), cudaMemcpyDeviceToHost));
    *out_ovf = (h_ovf != 0);
    return FTQ_OK;
}
#endif

ftq_status ensure_builtin_lut_cache(ftq_cuda_ctx *ctx) {
    if (!ctx) return FTQ_ERROR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    if (ctx->builtin_luts.empty()) {
        struct BuiltinSpec {
            uint8_t kind;
            uint16_t id;
        };
        static constexpr BuiltinSpec kSpecs[10] = {
            {FTQ_LUT_INT8_1024, FTQ_LUT_ID_GAUSS_FIB},
            {FTQ_LUT_INT8_512,  FTQ_LUT_ID_GAUSS_FIB},
            {FTQ_LUT_FP16_1024, FTQ_LUT_ID_GAUSS_FIB},
            {FTQ_LUT_FP16_512,  FTQ_LUT_ID_GAUSS_FIB},
            {FTQ_LUT_E2M1_1024, FTQ_LUT_ID_GAUSS_FIB},
            {FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_S150},
            {FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_R165},
            {FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_P1_ROT},
            {FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_P1_UNROT},
            {FTQ_LUT_E2M1_1024, FTQ_LUT_ID_E2M1_P1_ROT_LO},
        };
        std::vector<std::shared_ptr<BuiltinLutCacheEntry>> created;
        created.reserve(10);
        for (uint32_t k = 0; k < 10u; ++k) {
            const uint8_t lk = kSpecs[k].kind;
            const uint16_t lid = kSpecs[k].id;
            const void *raw = ftq_builtin_lut_resolve(lk, lid, FTQ_LUT_VER_V1);
            if (!raw) return FTQ_ERROR_UNSUPPORTED;
            std::shared_ptr<BuiltinLutCacheEntry> e(new(std::nothrow) BuiltinLutCacheEntry{});
            if (!e) return FTQ_ERROR_OUT_OF_MEMORY;
            e->lut_kind = lk;
            e->lut_id = lid;
            e->lut_version = FTQ_LUT_VER_V1;
            ftq_internal::PairLutF32 pr{};
            ftq_internal::resolve_lut_f32_from_raw(lk, raw, pr, lid, FTQ_LUT_VER_V1);
            e->entries = pr.entries;
            e->lut_shift = pr.shift;
            e->lut_mask = pr.mask;
            e->max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(lk, lid, FTQ_LUT_VER_V1, raw);
            float mx = 0.0f;
            float2 pairs[FTQ_LUT_MAX_ENTRIES];
            for (uint32_t i = 0; i < pr.entries; ++i) {
                pairs[i] = {pr.a[i], pr.b[i]};
                mx = std::max(mx, std::max(std::fabs(pr.a[i]), std::fabs(pr.b[i])));
            }
            e->max_lut_f32 = mx;
            FTQ_RETURN_IF_ERROR(e->precise.upload(pairs, pr.entries));
            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], h2_entries = 0u;
            ftq_internal::resolve_lut_half2_u32(lk, raw, lut_h2, &h2_entries, lid, FTQ_LUT_VER_V1);
            FTQ_RETURN_IF_ERROR(e->lut_h2.upload(lut_h2, h2_entries));
            uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
            uint32_t i8_entries = 0u;
            FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(lk, lid, FTQ_LUT_VER_V1, raw, lut_i8, &i8_entries));
            if (i8_entries > 0u) FTQ_RETURN_IF_ERROR(e->lut_i8_u16.upload(lut_i8, i8_entries));
            created.push_back(std::move(e));
        }
        FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
        ctx->builtin_luts = std::move(created);
    }
    return FTQ_OK;
}

ftq_status get_builtin_lut_entry(ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version,
                                 const BuiltinLutCacheEntry **out_entry) {
    *out_entry = nullptr;
    const int idx = builtin_lut_cache_index(lut_kind, lut_id, lut_version);
    if (idx < 0) return FTQ_OK;
    FTQ_RETURN_IF_ERROR(ensure_builtin_lut_cache(ctx));
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    *out_entry = ctx->builtin_luts[size_t(idx)].get();
    return FTQ_OK;
}

ftq_status get_builtin_lut_entry_nocapture(ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version,
                                           cudaStream_t stream, const BuiltinLutCacheEntry **out_entry) {
    if (!out_entry) return FTQ_ERROR_INVALID_ARG;
    *out_entry = nullptr;
    const int idx = builtin_lut_cache_index(lut_kind, lut_id, lut_version);
    if (!ctx || idx < 0) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    {
        std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
        if (!ctx->builtin_luts.empty()) {
            *out_entry = ctx->builtin_luts[size_t(idx)].get();
            return *out_entry ? FTQ_OK : FTQ_ERROR_UNSUPPORTED;
        }
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_status);
    if (cap_err != cudaSuccess) return status(cap_err);
    if (cap_status != cudaStreamCaptureStatusNone) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    FTQ_RETURN_IF_ERROR(ensure_builtin_lut_cache(ctx));
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    *out_entry = ctx->builtin_luts[size_t(idx)].get();
    return *out_entry ? FTQ_OK : FTQ_ERROR_UNSUPPORTED;
}

ftq_status get_builtin_lut_entry_shared(ftq_cuda_ctx *ctx, uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version,
                                        std::shared_ptr<const BuiltinLutCacheEntry> *out_entry) {
    out_entry->reset();
    const int idx = builtin_lut_cache_index(lut_kind, lut_id, lut_version);
    if (idx < 0) return FTQ_OK;
    FTQ_RETURN_IF_ERROR(ensure_builtin_lut_cache(ctx));
    std::lock_guard<std::mutex> lock(ctx->lut_cache_mtx);
    *out_entry = ctx->builtin_luts[size_t(idx)];
    return FTQ_OK;
}

static ftq_status populate_tensor_luts(ftq_cuda_ctx *ctx, const ftq_format *fmt, const void *raw_lut,
                                       const ftq_internal::PairLutF32 &precise, ftq_cuda_tensor *w,
                                       const float *custom_scales = nullptr, bool mirror = false) {
    if (!(fmt->flags & FTQ_FLAG_CUSTOM_LUT)) {
        std::shared_ptr<const BuiltinLutCacheEntry> be;
        FTQ_RETURN_IF_ERROR(get_builtin_lut_entry_shared(ctx, fmt->lut_kind, fmt->lut_id, fmt->lut_version, &be));
        if (be != nullptr) {
            w->builtin_lut = std::move(be);
            w->precise_ptr = w->builtin_lut->precise.p;
            w->lut_h2_ptr = w->builtin_lut->lut_h2.p;
            w->lut_i8_u16_ptr = w->builtin_lut->lut_i8_u16.p;
            w->lut_shift = w->builtin_lut->lut_shift;
            w->lut_mask = w->builtin_lut->lut_mask;
            return FTQ_OK;
        }
    }
    float2 pairs[FTQ_LUT_MAX_ENTRIES];
    for (unsigned i = 0; i < precise.entries; ++i) pairs[i] = {precise.a[i], precise.b[i]};
    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES], entries;
    ftq_internal::resolve_lut_half2_u32(fmt->lut_kind, raw_lut, lut_h2, &entries, fmt->lut_id, fmt->lut_version);
    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_entries = 0u;
    FTQ_RETURN_IF_ERROR(resolve_lut_i8_u16(fmt->lut_kind, fmt->lut_id, fmt->lut_version, raw_lut, lut_i8, &i8_entries));
    // Keep the most strictly aligned table first. One allocation and H2D
    // transfer cover every derived table and optional converted row scales.
    const size_t half_off = sizeof(float2) * precise.entries;
    const size_t scale_off = half_off + sizeof(uint32_t) * entries;
    const size_t scale_count = custom_scales ? w->pr : 0u;
    const size_t i8_bytes = sizeof(uint16_t) * i8_entries;
    if (scale_count > (SIZE_MAX - scale_off - i8_bytes) / sizeof(float)) return FTQ_ERROR_BAD_SHAPE;
    const size_t i8_off = scale_off + sizeof(float) * scale_count;
    const size_t bytes = i8_off + i8_bytes;
    std::unique_ptr<uint8_t[]> packed(new(std::nothrow) uint8_t[bytes]);
    if (!packed) return FTQ_ERROR_OUT_OF_MEMORY;
    std::memcpy(packed.get(), pairs, half_off);
    std::memcpy(packed.get() + half_off, lut_h2, scale_off - half_off);
    if (custom_scales) std::memcpy(packed.get() + scale_off, custom_scales, i8_off - scale_off);
    if (i8_bytes) std::memcpy(packed.get() + i8_off, lut_i8, i8_bytes);
    if (mirror) {
        // Share the caller's upload fence. Do not serialize with unrelated
        // work on the legacy default stream. Wait before releasing staging.
        auto &buf = w->packed_metadata;
        if (ctx->mempool_supported) {
            FTQ_CUDA_RETURN_IF_ERROR(cudaMallocAsync(reinterpret_cast<void **>(&buf.p), bytes, cudaStreamPerThread));
        } else {
            FTQ_RETURN_IF_ERROR(buf.alloc(bytes));
        }
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, bytes);
#endif
        const auto copy = cudaMemcpyAsync(buf.p, packed.get(), bytes, cudaMemcpyHostToDevice, cudaStreamPerThread);
        const auto fence = cudaStreamSynchronize(cudaStreamPerThread);
        FTQ_CUDA_RETURN_IF_ERROR(copy);
        FTQ_CUDA_RETURN_IF_ERROR(fence);
    } else {
        FTQ_RETURN_IF_ERROR(w->packed_metadata.upload(packed.get(), bytes));
    }
    const auto *base = w->packed_metadata.p;
    w->precise_ptr = reinterpret_cast<const float2 *>(base);
    w->lut_h2_ptr = reinterpret_cast<const uint32_t *>(base + half_off);
    if (custom_scales) w->scales_ptr = reinterpret_cast<const float *>(base + scale_off);
    w->lut_i8_u16_ptr = i8_bytes ? reinterpret_cast<const uint16_t *>(base + i8_off) : nullptr;
    w->lut_shift = precise.shift;
    w->lut_mask = precise.mask;
    return FTQ_OK;
}

ftq_status cuda_ctx_create_internal(int device_id, ::ftq_cuda_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    if (device_id < 0) return FTQ_ERROR_INVALID_ARG;
    std::unique_ptr<::ftq_cuda_ctx> ctx(new(std::nothrow) ::ftq_cuda_ctx{});
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(device_id));
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetDeviceProperties(&ctx->prop, device_id));
    ctx->device = device_id;
    ctx->sm_count = (ctx->prop.multiProcessorCount > 0) ? unsigned(ctx->prop.multiProcessorCount) : 1u;
    try {
        ctx->splitk_pool = std::make_shared<SplitKPool>();
        preallocate_splitk_pool(ctx->splitk_pool.get(), device_id);
    } catch (...) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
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
void cuda_ctx_destroy_internal(::ftq_cuda_ctx *ctx) {
    if (!ctx) return;
    DeviceGuard guard;
    (void)guard.enter(ctx->device);
    if (ctx->scratch_pool) {
        (void)cudaMemPoolDestroy(ctx->scratch_pool);
        ctx->scratch_pool = nullptr;
    }
    ctx->splitk_pool.reset();
    delete ctx;
}
ftq_status cuda_tensor_create(::ftq_cuda_ctx *ctx, const ftq_tensor *t, ::ftq_cuda_tensor **out) {
    if (!out) return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !t) return FTQ_ERROR_INVALID_ARG;
    if ((t->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    FTQ_RETURN_IF_ERROR(ftq_tensor_validate(t));
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    std::unique_ptr<::ftq_cuda_tensor> w(new(std::nothrow) ::ftq_cuda_tensor{});
    if (!w) return FTQ_ERROR_OUT_OF_MEMORY;
    w->owner_ctx = ctx;
    w->fmt = t->fmt;
    w->device = ctx->device;
    w->sm_major = ctx->prop.major;
    w->pr = ftq_internal::padded_rows_for(t->fmt);
    w->pc = ftq_internal::padded_cols_for(t->fmt);
    if (!w->pr || !w->pc) return FTQ_ERROR_BAD_SHAPE;
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    unsigned nr = row_tile ? w->pr : (w->pr / 16u);
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
#endif
    w->may_have_i8_grid_overflow = false;
    w->has_actual_i8_overflow = false;
    std::unique_ptr<TileRowRate[]> h_var_rows;
    if (row_tile) {
        FTQ_RETURN_IF_ERROR(make_tile_row_rate(t->fmt.rate_q3, t->fmt.fine_delta, 0, w->fixed));
        w->fixed.tile_bytes = 2u * uint32_t(t->fmt.rate_q3);
        w->i8_grid_mode = i8_grid_none_eligible;
        size_t row_w = 0;
        if (!ftq_internal::safe_mul_size(size_t(w->pc / FTQ_ROW_TILE_COLS), size_t(w->fixed.tile_bytes), &row_w) ||
            !ftq_internal::safe_mul_size(size_t(nr), row_w, &w->packed_payload_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    } else if (t->fmt.flags & FTQ_FLAG_VAR_RATE) {
        h_var_rows.reset(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_var_rows || !host_tile_row_i8_grid_eligible) return FTQ_ERROR_OUT_OF_MEMORY;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = t->row_meta[r];
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var_rows[r]));
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[r] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
#else
            host_tile_row_i8_grid_eligible[r] = ftq_internal::is_tile_row_i8_grid_eligible(
                t->fmt.lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta) ? 1u : 0u;
#endif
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
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        auto cls = ftq_internal::classify_tile_row_i8_grid(
            t->fmt.lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta, max_lut_abs_i8);
        w->i8_grid_mode = (cls != ftq_internal::I8GridClass::off_grid) ? i8_grid_all_eligible : i8_grid_none_eligible;
        w->may_have_i8_grid_overflow = (cls == ftq_internal::I8GridClass::grid_may_overflow);
#else
        w->i8_grid_mode = ftq_internal::is_tile_row_i8_grid_eligible(
            t->fmt.lut_kind, (uint8_t)w->fixed.fine_bits, w->fixed.fine_delta)
            ? i8_grid_all_eligible : i8_grid_none_eligible;
#endif
        w->packed_payload_bytes = size_t(nr) * (w->pc / 16) * w->fixed.tile_bytes;
    }
    w->readable_payload_bytes = w->packed_payload_bytes;
    w->payload_storage_bytes = w->packed_payload_bytes;
    if (!w->rates.p) {
        w->tile_row_width_bytes = w->packed_payload_bytes / nr;
        w->tile_row_pitch_bytes = w->tile_row_width_bytes;
    }
    if (!row_tile && ctx->prop.major == 8 && ctx->prop.minor == 9 && !w->rates.p && w->fixed.fine_bits == 4 &&
        w->fixed.nc == 32 && w->tile_row_pitch_bytes % 4096 == 0 &&
        w->tile_row_pitch_bytes <= ctx->prop.memPitch - 128) {
        // Offset successive tile rows within a page on Ada. The 192-byte
        // tile otherwise starts every CTA at the same page-relative offset.
        size_t width = w->tile_row_pitch_bytes;
        w->tile_row_pitch_bytes += 128;
        if (w->tile_row_pitch_bytes > SIZE_MAX / nr) return FTQ_ERROR_OUT_OF_MEMORY;
        w->payload_storage_bytes = size_t(nr) * w->tile_row_pitch_bytes;
        w->readable_payload_bytes = w->payload_storage_bytes;
        FTQ_RETURN_IF_ERROR(w->payload.alloc(w->payload_storage_bytes));
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_UPLOAD, width * nr);
#endif
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy2D(w->payload.p, w->tile_row_pitch_bytes, t->payload, width,
                                              width, nr, cudaMemcpyHostToDevice));
    } else {
        FTQ_RETURN_IF_ERROR(w->payload.upload(t->payload, w->packed_payload_bytes));
    }
    std::unique_ptr<float[]> scales(new(std::nothrow) float[w->pr]);
    if (!scales) return FTQ_ERROR_OUT_OF_MEMORY;
    for (unsigned r = 0; r < w->pr; ++r) scales[r] = ftq_internal::load_row_scale(t, r);
    FTQ_RETURN_IF_ERROR(w->scales.upload(scales.get(), w->pr));
    ftq_internal::PairLutF32 precise;
    ftq_internal::resolve_lut_f32(t, precise);
    w->fp16_mma_safe = row_tile ? false : check_fp16_mma_safe(precise, h_var_rows.get(), nr, w->fixed, &w->max_abs_w);
    FTQ_RETURN_IF_ERROR(populate_tensor_luts(ctx, &t->fmt, t->lut, precise, w.get()));
    if (t->fmt.flags & FTQ_FLAG_ROT_IN_128) {
        FTQ_RETURN_IF_ERROR(w->signs_in.upload(t->signs_in, w->pc / 8));
        const uint8_t *sin_u8 = static_cast<const uint8_t *>(t->signs_in);
        w->h_signs_in.assign(sin_u8, sin_u8 + size_t(w->pc / 8));
    }
    if (t->fmt.flags & FTQ_FLAG_ROT_OUT_128) FTQ_RETURN_IF_ERROR(w->signs_out.upload(t->signs_out, w->pr / 8));
    w->payload_ptr = w->payload.p;
    w->scales_ptr = w->scales.p;
    w->signs_in_ptr = w->signs_in.p;
    w->signs_out_ptr = w->signs_out.p;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    if (!row_tile) {
        FTQ_RETURN_IF_ERROR(probe_actual_i8_overflow(*w, &w->has_actual_i8_overflow));
    }
#else
    w->may_have_i8_grid_overflow = false;
    w->has_actual_i8_overflow = false;
#endif
    if (!row_tile && (w->i8_grid_mode != i8_grid_all_eligible || w->has_actual_i8_overflow)) {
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

ftq_status cuda_tensor_from_device_ptrs(::ftq_cuda_ctx *ctx, ftq_format fmt_val,
                                        const CudaDeviceSpans *sp, bool copy_to_owned,
                                        ::ftq_cuda_tensor **out) {
    if (!out) return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !sp || !sp->payload || !sp->scales) return FTQ_ERROR_INVALID_ARG;
    const ftq_format *fmt = &fmt_val;
    if ((fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    FTQ_RETURN_IF_ERROR(ftq_format_validate(fmt));
    if ((reinterpret_cast<uintptr_t>(sp->payload) & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    const uintptr_t sc_align = (fmt->scale_kind == FTQ_SCALE_FP32) ? 3u : 1u;
    if ((reinterpret_cast<uintptr_t>(sp->scales) & sc_align) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));

    std::unique_ptr<::ftq_cuda_tensor> w(new(std::nothrow) ::ftq_cuda_tensor{});
    if (!w) return FTQ_ERROR_OUT_OF_MEMORY;
    w->owner_ctx = ctx;
    w->fmt = *fmt;
    w->device = ctx->device;
    w->sm_major = ctx->prop.major;
    w->pr = ftq_internal::padded_rows_for(*fmt);
    w->pc = ftq_internal::padded_cols_for(*fmt);
    if (!w->pr || !w->pc) return FTQ_ERROR_BAD_SHAPE;
    const bool row_tile = (fmt->flags & FTQ_FLAG_ROW_TILE) != 0u;
    unsigned nr = row_tile ? w->pr : (w->pr / 16u);

    const uint64_t need_scales = uint64_t(w->pr) * (fmt->scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    if (sp->scales_bytes != size_t(FTQ_BUF_UNSIZED) && sp->scales_bytes != need_scales) return FTQ_ERROR_CORRUPT;

    std::unique_ptr<TileRowRate[]> h_var_rows;
    w->may_have_i8_grid_overflow = false;
    if (row_tile) {
        FTQ_RETURN_IF_ERROR(make_tile_row_rate(fmt->rate_q3, fmt->fine_delta, 0, w->fixed));
        w->fixed.tile_bytes = 2u * uint32_t(fmt->rate_q3);
        w->i8_grid_mode = i8_grid_none_eligible;
        size_t row_w = 0, tight_bytes = 0, span_prev = 0, min_bytes = 0, stor_bytes = 0;
        if (!ftq_internal::safe_mul_size(size_t(w->pc / FTQ_ROW_TILE_COLS), size_t(w->fixed.tile_bytes), &row_w) ||
            !ftq_internal::safe_mul_size(size_t(nr), row_w, &tight_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        if (sp->tile_row_pitch_bytes > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        size_t pitch = sp->tile_row_pitch_bytes ? size_t(sp->tile_row_pitch_bytes) : row_w;
        if (pitch < row_w || (pitch & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!ftq_internal::safe_mul_size(size_t(nr - 1), pitch, &span_prev) ||
            !ftq_internal::safe_add_size(span_prev, row_w, &min_bytes) ||
            !ftq_internal::safe_mul_size(size_t(nr), pitch, &stor_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        if (sp->payload_bytes != size_t(FTQ_BUF_UNSIZED) && sp->payload_bytes < min_bytes) return FTQ_ERROR_CORRUPT;
        w->tile_row_width_bytes = row_w;
        w->tile_row_pitch_bytes = pitch;
        w->packed_payload_bytes = tight_bytes;
        w->readable_payload_bytes = min_bytes;
        w->payload_storage_bytes = stor_bytes;
    } else if (fmt->flags & FTQ_FLAG_VAR_RATE) {
        if (sp->tile_row_pitch_bytes != 0u) return FTQ_ERROR_INVALID_ARG;
        uint64_t need_rm = uint64_t(nr) * sizeof(ftq_row_meta);
        if (!sp->row_meta || (sp->row_meta_bytes != size_t(FTQ_BUF_UNSIZED) && sp->row_meta_bytes != need_rm))
            return FTQ_ERROR_CORRUPT;
        std::unique_ptr<ftq_row_meta[]> h_rm(new(std::nothrow) ftq_row_meta[nr]);
        h_var_rows.reset(new(std::nothrow) TileRowRate[nr]);
        std::unique_ptr<uint8_t[]> host_tile_row_i8_grid_eligible(new(std::nothrow) uint8_t[nr]);
        if (!h_rm || !h_var_rows || !host_tile_row_i8_grid_eligible) return FTQ_ERROR_OUT_OF_MEMORY;
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_DOWNLOAD, need_rm);
#endif
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_rm.get(), sp->row_meta, size_t(need_rm), cudaMemcpyDeviceToHost));
        uint64_t expect_off = 0;
        unsigned num_eligible_tile_rows = 0;
        for (unsigned r = 0; r < nr; ++r) {
            const auto &m = h_rm[r];
            if (m.reserved[0] || m.reserved[1] || !std::isfinite(m.fine_delta) || m.fine_delta < 0.0f)
                return FTQ_ERROR_CORRUPT;
            if (m.byte_offset != expect_off) return FTQ_ERROR_CORRUPT;
            FTQ_RETURN_IF_ERROR(make_tile_row_rate(m.rate_q3, m.fine_delta, m.byte_offset, h_var_rows[r]));
            host_tile_row_i8_grid_eligible[r] = ftq_internal::is_tile_row_i8_grid_eligible(
                fmt->lut_kind, (uint8_t)h_var_rows[r].fine_bits, h_var_rows[r].fine_delta) ? 1u : 0u;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[r];
            uint64_t row_b = uint64_t(w->pc / 16) * h_var_rows[r].tile_bytes;
            if (row_b > UINT64_MAX - expect_off) return FTQ_ERROR_BAD_SHAPE;
            expect_off += row_b;
        }
        if (expect_off > SIZE_MAX ||
            (sp->payload_bytes != size_t(FTQ_BUF_UNSIZED) && sp->payload_bytes < expect_off))
            return FTQ_ERROR_CORRUPT;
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
            return FTQ_ERROR_BAD_SHAPE;
        if (sp->tile_row_pitch_bytes > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        size_t pitch = sp->tile_row_pitch_bytes ? size_t(sp->tile_row_pitch_bytes) : row_w;
        if (pitch < row_w || (pitch & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!ftq_internal::safe_mul_size(size_t(nr - 1), pitch, &span_prev) ||
            !ftq_internal::safe_add_size(span_prev, row_w, &min_bytes) ||
            !ftq_internal::safe_mul_size(size_t(nr), pitch, &stor_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        if (sp->payload_bytes != size_t(FTQ_BUF_UNSIZED) && sp->payload_bytes < min_bytes) return FTQ_ERROR_CORRUPT;
        w->tile_row_width_bytes = row_w;
        w->tile_row_pitch_bytes = pitch;
        w->packed_payload_bytes = tight_bytes;
        w->readable_payload_bytes = min_bytes;
        w->payload_storage_bytes = stor_bytes;
    }
    if (copy_to_owned) {
        if (w->readable_payload_bytes > 0u) {
            FTQ_RETURN_IF_ERROR(w->payload.alloc(w->readable_payload_bytes));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(w->payload.p, sp->payload, w->readable_payload_bytes,
                                                cudaMemcpyDeviceToDevice));
            w->payload_ptr = w->payload.p;
            if (row_tile || !(fmt->flags & FTQ_FLAG_VAR_RATE)) {
                w->payload_storage_bytes = w->readable_payload_bytes;
            }
        } else {
            w->payload_ptr = nullptr;
        }
    } else {
        /* Borrow caller's device payload zero-copy (never repack or free). */
        w->payload_ptr = reinterpret_cast<const uint8_t *>(sp->payload);
    }

    std::unique_ptr<float[]> h_sc32;
    /* Scales: borrow directly if FP32, or convert tiny FP16 scales into FP32 sidecar. */
    if (fmt->scale_kind == FTQ_SCALE_FP32) {
        if (copy_to_owned) {
            FTQ_RETURN_IF_ERROR(w->scales.alloc(w->pr));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(w->scales.p, sp->scales, size_t(need_scales),
                                                cudaMemcpyDeviceToDevice));
            w->scales_ptr = w->scales.p;
        } else {
            w->scales_ptr = reinterpret_cast<const float *>(sp->scales);
        }
    } else {
        std::unique_ptr<uint16_t[]> h_sc16(new(std::nothrow) uint16_t[w->pr]);
        h_sc32.reset(new(std::nothrow) float[w->pr]);
        if (!h_sc16 || !h_sc32) return FTQ_ERROR_OUT_OF_MEMORY;
        if (sp->host_scales) {
            std::memcpy(h_sc16.get(), sp->host_scales, size_t(need_scales));
        } else {
#ifdef FTQ_TEST_COUNTERS
            ftq_test_add(FTQ_TEST_DOWNLOAD, need_scales);
#endif
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_sc16.get(), sp->scales, size_t(need_scales), cudaMemcpyDeviceToHost));
        }
        for (unsigned r = 0; r < w->pr; ++r) {
            float sc = ftq_internal::fp16_to_fp32(h_sc16[r]);
            if (!std::isfinite(sc) || sc < 0.0f) return FTQ_ERROR_CORRUPT;
            h_sc32[r] = sc;
        }
        if (!(fmt->flags & FTQ_FLAG_CUSTOM_LUT)) {
            FTQ_RETURN_IF_ERROR(w->scales.upload(h_sc32.get(), w->pr));
            w->scales_ptr = w->scales.p;
            h_sc32.reset();
        }
    }

    /* LUT sidecars (tiny: <= 8 KB): resolve built-in or copy custom LUT from device. */
    const void *h_lut_ptr = nullptr;
    std::unique_ptr<uint8_t[]> h_lut_buf;
    ftq_internal::PairLutF32 precise{};
    if (fmt->flags & FTQ_FLAG_CUSTOM_LUT) {
        size_t lb = ftq_lut_byte_size(fmt->lut_kind);
        if (!sp->custom_lut ||
            (sp->custom_lut_bytes != size_t(FTQ_BUF_UNSIZED) && sp->custom_lut_bytes != lb))
            return FTQ_ERROR_CORRUPT;
        h_lut_buf.reset(new(std::nothrow) uint8_t[lb]);
        if (!h_lut_buf) return FTQ_ERROR_OUT_OF_MEMORY;
        if (sp->host_lut) {
            std::memcpy(h_lut_buf.get(), sp->host_lut, lb);
        } else {
#ifdef FTQ_TEST_COUNTERS
            ftq_test_add(FTQ_TEST_DOWNLOAD, lb);
#endif
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_lut_buf.get(), sp->custom_lut, lb, cudaMemcpyDeviceToHost));
        }
        FTQ_RETURN_IF_ERROR(validate_custom_lut_host(fmt->lut_kind, h_lut_buf.get(), lb));
        h_lut_ptr = h_lut_buf.get();
        ftq_internal::resolve_lut_f32_from_raw(fmt->lut_kind, h_lut_ptr, precise, fmt->lut_id, fmt->lut_version);
    } else {
        h_lut_ptr = ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
        if (!h_lut_ptr) return FTQ_ERROR_UNSUPPORTED;
        if (const auto *bl = ftq_internal::builtin_pair_lut(fmt->lut_kind, fmt->lut_id, fmt->lut_version)) {
            precise = *bl;
        } else {
            ftq_internal::resolve_lut_f32_from_raw(fmt->lut_kind, h_lut_ptr, precise, fmt->lut_id, fmt->lut_version);
        }
    }
    w->fp16_mma_safe = row_tile ? false : check_fp16_mma_safe(precise, h_var_rows.get(), nr, w->fixed, &w->max_abs_w);
    const bool shared_fence = sp->host_scales && (fmt->flags & FTQ_FLAG_CUSTOM_LUT);
    FTQ_RETURN_IF_ERROR(populate_tensor_luts(ctx, fmt, h_lut_ptr, precise, w.get(), h_sc32.get(), shared_fence));
    w->may_have_i8_grid_overflow = false;
    w->has_actual_i8_overflow = false;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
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
#endif

    /* Borrow signs_in / signs_out directly on device (or copy if requested). */
    if (fmt->flags & FTQ_FLAG_ROT_IN_128) {
        const uint64_t need_si = uint64_t(w->pc / 8u);
        if (!sp->signs_in ||
            (sp->signs_in_bytes != size_t(FTQ_BUF_UNSIZED) && sp->signs_in_bytes != need_si))
            return FTQ_ERROR_CORRUPT;
        w->h_signs_in.resize(size_t(need_si));
        if (sp->host_signs_in) {
            std::memcpy(w->h_signs_in.data(), sp->host_signs_in, size_t(need_si));
        } else {
#ifdef FTQ_TEST_COUNTERS
            ftq_test_add(FTQ_TEST_DOWNLOAD, need_si);
#endif
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(w->h_signs_in.data(), sp->signs_in, size_t(need_si),
                                                cudaMemcpyDeviceToHost));
        }
        if (copy_to_owned) {
            FTQ_RETURN_IF_ERROR(w->signs_in.alloc(size_t(need_si)));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(w->signs_in.p, sp->signs_in, size_t(need_si),
                                                cudaMemcpyDeviceToDevice));
            w->signs_in_ptr = w->signs_in.p;
        } else {
            w->signs_in_ptr = reinterpret_cast<const uint8_t *>(sp->signs_in);
        }
    }
    if (fmt->flags & FTQ_FLAG_ROT_OUT_128) {
        const uint64_t need_so = uint64_t(w->pr / 8u);
        if (!sp->signs_out ||
            (sp->signs_out_bytes != size_t(FTQ_BUF_UNSIZED) && sp->signs_out_bytes != need_so))
            return FTQ_ERROR_CORRUPT;
        if (copy_to_owned) {
            FTQ_RETURN_IF_ERROR(w->signs_out.alloc(size_t(need_so)));
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(w->signs_out.p, sp->signs_out, size_t(need_so),
                                                cudaMemcpyDeviceToDevice));
            w->signs_out_ptr = w->signs_out.p;
        } else {
            w->signs_out_ptr = reinterpret_cast<const uint8_t *>(sp->signs_out);
        }
    }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    if (!row_tile) {
        FTQ_RETURN_IF_ERROR(probe_actual_i8_overflow(*w, &w->has_actual_i8_overflow));
    }
#endif
    if (!shared_fence) {
        FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(nullptr));
        if (sp->host_scales) FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
    }
    *out = w.release();
    return FTQ_OK;
}

ftq_status cuda_tensor_from_device_blob(::ftq_cuda_ctx *ctx, const void *d_blob, size_t blob_bytes,
                                        const void *host_hdr64, bool verify_crc, bool copy_to_owned, bool mirror,
                                        ::ftq_cuda_tensor **out) {
    if (!out) return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!ctx || !d_blob) return FTQ_ERROR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_blob) & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    const bool unsized = (blob_bytes == size_t(FTQ_BUF_UNSIZED));
    if (!unsized && blob_bytes < FTQ1_WIRE_HEADER_SIZE) return FTQ_ERROR_BUFFER_TOO_SMALL;

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));

    const uint8_t *blob_u8 = static_cast<const uint8_t *>(d_blob);
    uint8_t local_hdr[FTQ1_WIRE_HEADER_SIZE];
    const uint8_t *hdr = static_cast<const uint8_t *>(host_hdr64);
    if (!hdr) {
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_DOWNLOAD, FTQ1_WIRE_HEADER_SIZE);
#endif
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(local_hdr, blob_u8, FTQ1_WIRE_HEADER_SIZE, cudaMemcpyDeviceToHost));
        hdr = local_hdr;
    }

    ftq_blob_layout lay{};
    FTQ_RETURN_IF_ERROR(ftq_blob_parse_header_bounded(
        hdr, unsized ? UINT64_MAX : uint64_t(blob_bytes), &lay));
    if ((lay.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    if (verify_crc) {
        if (lay.blob_bytes < FTQ1_WIRE_HEADER_SIZE || lay.blob_bytes > SIZE_MAX) return FTQ_ERROR_CORRUPT;
        const size_t body_bytes = size_t(lay.blob_bytes - FTQ1_WIRE_HEADER_SIZE);
        static constexpr uint8_t zero4[4] = {0u, 0u, 0u, 0u};
        uint32_t actual = ftq_internal::crc32_update(0u, hdr, 56u);
        actual = ftq_internal::crc32_update(actual, zero4, 4u);
        actual = ftq_internal::crc32_update(actual, hdr + 60u, 4u);
        if (body_bytes > 0u) {
            std::unique_ptr<uint8_t[]> h_body(new(std::nothrow) uint8_t[body_bytes]);
            if (!h_body) return FTQ_ERROR_OUT_OF_MEMORY;
#ifdef FTQ_TEST_COUNTERS
            ftq_test_add(FTQ_TEST_DOWNLOAD, body_bytes);
#endif
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(h_body.get(), blob_u8 + FTQ1_WIRE_HEADER_SIZE,
                                                body_bytes, cudaMemcpyDeviceToHost));
            actual = ftq_internal::crc32_update(actual, h_body.get(), body_bytes);
        }
        if (actual != lay.crc32) return FTQ_ERROR_CORRUPT;
    }

    Buffer<uint8_t> owned_blob_tmp;
    const uint8_t *effective_blob = blob_u8;
    if (copy_to_owned) {
        if (lay.blob_bytes > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        FTQ_RETURN_IF_ERROR(owned_blob_tmp.alloc(size_t(lay.blob_bytes)));
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(owned_blob_tmp.p, blob_u8,
                                            size_t(lay.blob_bytes), cudaMemcpyDeviceToDevice));
        effective_blob = owned_blob_tmp.p;
    }

    CudaDeviceSpans sp{};
    if (mirror) {
        if (lay.fmt.flags & (FTQ_FLAG_VAR_RATE | FTQ_FLAG_ROW_TILE)) return FTQ_ERROR_UNSUPPORTED;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        FTQ_CUDA_RETURN_IF_ERROR(cudaStreamSynchronize(cudaStreamPerThread));
#endif
        if (lay.blob_bytes != blob_bytes) return FTQ_ERROR_INVALID_ARG;
        sp.host_scales = hdr + lay.scales_offset;
        if (lay.lut_bytes) sp.host_lut = hdr + lay.lut_offset;
        if (lay.signs_in_bytes) sp.host_signs_in = hdr + lay.signs_in_offset;
    }
    sp.payload = effective_blob + lay.payload_offset;
    sp.payload_bytes = size_t(lay.payload_bytes);
    sp.scales = effective_blob + lay.scales_offset;
    sp.scales_bytes = size_t(lay.scales_bytes);
    if (lay.lut_bytes) {
        sp.custom_lut = effective_blob + lay.lut_offset;
        sp.custom_lut_bytes = size_t(lay.lut_bytes);
    }
    if (lay.signs_in_bytes) {
        sp.signs_in = effective_blob + lay.signs_in_offset;
        sp.signs_in_bytes = size_t(lay.signs_in_bytes);
    }
    if (lay.signs_out_bytes) {
        sp.signs_out = effective_blob + lay.signs_out_offset;
        sp.signs_out_bytes = size_t(lay.signs_out_bytes);
    }
    if (lay.row_meta_bytes) {
        sp.row_meta = effective_blob + lay.row_meta_offset;
        sp.row_meta_bytes = size_t(lay.row_meta_bytes);
    }
    FTQ_RETURN_IF_ERROR(cuda_tensor_from_device_ptrs(ctx, lay.fmt, &sp, false, out));
    if (copy_to_owned && *out) {
        (*out)->owned_blob = std::move(owned_blob_tmp);
    }
    return FTQ_OK;
}

void cuda_tensor_destroy(::ftq_cuda_tensor *w) {
    if (w) {
        DeviceGuard guard;
        (void)guard.enter(w->device);
        delete w;
    }
}

void fill_weight_info_cuda(const ::ftq_cuda_tensor *w, uint64_t generation, ftq_weight_info *out) {
    if (!w || !out) return;
    ftq_weight_info_init(out);
    out->backend = FTQ_BACKEND_CUDA;
    out->padded_rows = w->pr;
    out->padded_cols = w->pc;
    uint32_t caps = 0u;
    if (tensor_is_w8a8_eligible(w)) caps |= FTQ_WEIGHT_CAP_W8A8_ELIGIBLE;
    if (w->fp16_mma_safe) caps |= FTQ_WEIGHT_CAP_FP16_SAFE;
    if ((w->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) caps |= FTQ_WEIGHT_CAP_ROW_TILE;
    out->caps = caps;
    out->generation = generation;
    out->fmt = w->fmt;
    out->signs_in = w->signs_in_ptr
        ? ftq_buf_slice(uint64_t(reinterpret_cast<uintptr_t>(w->signs_in_ptr)), 0u, uint64_t(w->pc / 8u))
        : ftq_buf_null();
    out->signs_out = w->signs_out_ptr
        ? ftq_buf_slice(uint64_t(reinterpret_cast<uintptr_t>(w->signs_out_ptr)), 0u, uint64_t(w->pr / 8u))
        : ftq_buf_null();
}

} // namespace ftq_cuda_internal

namespace {

using namespace ftq_cuda_internal;

void cuda_ctx_destroy_cb(void *impl) {
    cuda_ctx_destroy_internal(static_cast<::ftq_cuda_ctx *>(impl));
}

ftq_status cuda_ctx_get_info_cb(const void *impl, ftq_ctx_info *out_info) {
    const auto *c = static_cast<const ::ftq_cuda_ctx *>(impl);
    if (!c || !out_info) return FTQ_ERROR_INVALID_ARG;
    ftq_ctx_info_init(out_info);
    out_info->backend = FTQ_BACKEND_CUDA;
    uint32_t caps = FTQ_CAP_FP16_MMA | FTQ_CAP_MOE_GROUPED | FTQ_CAP_MOE_WEIGHTED_REDUCE | FTQ_CAP_EPILOGUE;
    if (c->prop.major >= 8) caps |= FTQ_CAP_W8A8;
    if (c->scratch_pool || c->mempool_supported) caps |= FTQ_CAP_GRAPH_CAPTURE_SAFE;
    out_info->caps = caps;
    out_info->cpu_simd = 0u;
    out_info->min_buf_align = 4u;
    out_info->max_buf_range = uint64_t(c->prop.totalGlobalMem);
    std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", c->prop.name);
    return FTQ_OK;
}

ftq_status cuda_ctx_warmup_cb(void *impl) {
    auto *c = static_cast<::ftq_cuda_ctx *>(impl);
    if (!c) return FTQ_ERROR_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(c->device));
    return ensure_builtin_lut_cache(c);
}

ftq_status cuda_weight_bind_cb(void *ctx_impl, const ftq_weight_bind_desc *desc,
                               void **out_w_impl, ftq_weight_info *out_info) {
    auto *c = static_cast<::ftq_cuda_ctx *>(ctx_impl);
    if (!c || !desc || !out_w_impl || !out_info) return FTQ_ERROR_INVALID_ARG;
    *out_w_impl = nullptr;
    constexpr uint32_t kKnownFlags =
        FTQ_BIND_VERIFY_CRC | FTQ_BIND_COPY | FTQ_BIND_FROM_SECTIONS | FTQ_BIND_FROM_HOST_TENSOR | FTQ_BIND_CUDA_HOST_MIRROR;
    if ((desc->flags & ~kKnownFlags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((desc->flags & FTQ_BIND_FROM_HOST_TENSOR) && (desc->flags & FTQ_BIND_FROM_SECTIONS)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    const bool verify_crc = (desc->flags & FTQ_BIND_VERIFY_CRC) != 0u;
    const bool copy_bufs = (desc->flags & FTQ_BIND_COPY) != 0u;

    ::ftq_cuda_tensor *w = nullptr;
    ftq_status st = FTQ_OK;
    if (desc->flags & FTQ_BIND_FROM_HOST_TENSOR) {
        if (!desc->host_tensor) return FTQ_ERROR_INVALID_ARG;
        st = cuda_tensor_create(c, desc->host_tensor, &w);
    } else if (desc->flags & FTQ_BIND_FROM_SECTIONS) {
        const ftq_sections *sec = desc->sections;
        if (!desc->fmt || !sec) return FTQ_ERROR_INVALID_ARG;
        FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
            sec, sec->struct_size, uint32_t(sizeof(ftq_sections)), 4096u));
        if (sec->payload.handle == 0u || sec->scales.handle == 0u) return FTQ_ERROR_INVALID_ARG;
        auto buf_bytes = [](ftq_buf b, size_t *out_sz) -> ftq_status {
            if (b.handle == 0u) {
                *out_sz = 0u;
                return FTQ_OK;
            }
            if (b.size == FTQ_BUF_UNSIZED) {
                *out_sz = size_t(FTQ_BUF_UNSIZED);
                return FTQ_OK;
            }
            if (b.size > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
            *out_sz = size_t(b.size);
            return FTQ_OK;
        };
        CudaDeviceSpans sp{};
        sp.payload = cuda_buf_ptr<const void>(sec->payload);
        FTQ_RETURN_IF_ERROR(buf_bytes(sec->payload, &sp.payload_bytes));
        if (sec->tile_row_pitch_bytes > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        sp.tile_row_pitch_bytes = size_t(sec->tile_row_pitch_bytes);
        sp.scales = cuda_buf_ptr<const void>(sec->scales);
        FTQ_RETURN_IF_ERROR(buf_bytes(sec->scales, &sp.scales_bytes));
        sp.custom_lut = cuda_buf_ptr<const void>(sec->lut);
        FTQ_RETURN_IF_ERROR(buf_bytes(sec->lut, &sp.custom_lut_bytes));
        sp.signs_in = cuda_buf_ptr<const void>(sec->signs_in);
        FTQ_RETURN_IF_ERROR(buf_bytes(sec->signs_in, &sp.signs_in_bytes));
        sp.signs_out = cuda_buf_ptr<const void>(sec->signs_out);
        FTQ_RETURN_IF_ERROR(buf_bytes(sec->signs_out, &sp.signs_out_bytes));
        sp.row_meta = cuda_buf_ptr<const void>(sec->row_meta);
        FTQ_RETURN_IF_ERROR(buf_bytes(sec->row_meta, &sp.row_meta_bytes));
        st = cuda_tensor_from_device_ptrs(c, *desc->fmt, &sp, copy_bufs, &w);
    } else {
        if (desc->blob.handle == 0u || desc->blob.size == 0u) return FTQ_ERROR_INVALID_ARG;
        if (desc->blob.size != FTQ_BUF_UNSIZED && desc->blob.size > SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        const size_t blob_sz = (desc->blob.size == FTQ_BUF_UNSIZED)
            ? size_t(FTQ_BUF_UNSIZED)
            : size_t(desc->blob.size);
        st = cuda_tensor_from_device_blob(
            c, cuda_buf_ptr<const void>(desc->blob), blob_sz,
            desc->host_hdr64, verify_crc, copy_bufs, (desc->flags & FTQ_BIND_CUDA_HOST_MIRROR) != 0u, &w);
    }
    if (st != FTQ_OK || !w) return (st != FTQ_OK) ? st : FTQ_ERROR_BACKEND;
    fill_weight_info_cuda(w, desc->generation, out_info);
    *out_w_impl = w;
    return FTQ_OK;
}

void cuda_weight_destroy_cb(void *ctx_impl, void *w_impl) {
    (void)ctx_impl;
    cuda_tensor_destroy(static_cast<::ftq_cuda_tensor *>(w_impl));
}

ftq_status cuda_moe_table_create_cb(void *ctx_impl, const ftq_moe_table_desc *desc,
                                    void **out_tbl_impl, ftq_moe_table_info *out_info) {
    auto *c = static_cast<::ftq_cuda_ctx *>(ctx_impl);
    if (!c || !desc || !out_tbl_impl || !out_info) return FTQ_ERROR_INVALID_ARG;
    *out_tbl_impl = nullptr;
    ::ftq_cuda_moe_bundle *bundle = nullptr;
    FTQ_RETURN_IF_ERROR(cuda_moe_table_create(c, desc, &bundle, out_info));
    *out_tbl_impl = bundle;
    return FTQ_OK;
}

ftq_status cuda_moe_table_get_info_cb(const void *ctx_impl, const void *tbl_impl,
                                      uint32_t part, ftq_moe_table_info *out_info) {
    return cuda_moe_table_get_info(
        static_cast<const ::ftq_cuda_ctx *>(ctx_impl),
        static_cast<const ::ftq_cuda_moe_bundle *>(tbl_impl),
        part, out_info);
}

void cuda_moe_table_destroy_cb(void *ctx_impl, void *tbl_impl) {
    cuda_moe_table_destroy(
        static_cast<::ftq_cuda_ctx *>(ctx_impl),
        static_cast<::ftq_cuda_moe_bundle *>(tbl_impl));
}

ftq_status cuda_op_check_cb(const void *ctx_impl, const ftq_op_check_arg *arg,
                            ftq_op_requirements *out_req) {
    const auto *c = static_cast<const ::ftq_cuda_ctx *>(ctx_impl);
    if (!c || !arg || !out_req) return FTQ_ERROR_INVALID_ARG;
    ftq_op_requirements_init(out_req);
    switch (arg->op_kind) {
        case FTQ_OP_LINEAR: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_linear_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_linear_op)), 4096u));
            return cuda_linear_check(c, static_cast<const ::ftq_cuda_tensor *>(arg->weight->impl), op, out_req);
        }
        case FTQ_OP_MOE_ROUTED: {
            if (!arg->moe_proj.table || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_moe_routed_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_moe_routed_op)), 4096u));
            return cuda_moe_routed_check(c, arg->moe_proj, op, out_req);
        }
        case FTQ_OP_MOE_GROUPED: {
            if (!arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_moe_grouped_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_moe_grouped_op)), 4096u));
            return cuda_moe_grouped_check(c, op, out_req);
        }
        case FTQ_OP_GET_ROWS: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_get_rows_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_get_rows_op)), 4096u));
            return cuda_get_rows_check(c, static_cast<const ::ftq_cuda_tensor *>(arg->weight->impl), op, out_req);
        }
        case FTQ_OP_DECODE: {
            if (!arg->weight || !arg->weight->impl || !arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_decode_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_decode_op)), 4096u));
            return cuda_decode_check(c, static_cast<const ::ftq_cuda_tensor *>(arg->weight->impl), op, out_req);
        }
        case FTQ_OP_FWHT128: {
            if (!arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_fwht128_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_fwht128_op)), 4096u));
            return cuda_fwht128_check(c, op, out_req);
        }
        case FTQ_OP_QUANTIZE_ACT: {
            if (!arg->op_desc) return FTQ_ERROR_INVALID_ARG;
            const auto *op = static_cast<const ftq_quantize_act_op *>(arg->op_desc);
            FTQ_RETURN_IF_ERROR(ftq_internal::validate_ext_struct(
                op, op->struct_size, uint32_t(sizeof(ftq_quantize_act_op)), 4096u));
            const ftq_weight *w_ref_h = op->w_rot_ref ? op->w_rot_ref : arg->weight;
            const ::ftq_cuda_tensor *w_ref = nullptr;
            if (w_ref_h) {
                if (w_ref_h->magic != FTQ_WEIGHT_MAGIC || w_ref_h->backend != FTQ_BACKEND_CUDA || !w_ref_h->impl) {
                    return FTQ_ERROR_INVALID_ARG;
                }
                w_ref = static_cast<const ::ftq_cuda_tensor *>(w_ref_h->impl);
            }
            return cuda_quantize_act_check(c, w_ref, op, out_req);
        }
        default:
            out_req->supported = 0u;
            out_req->reject_reason = FTQ_ERROR_UNSUPPORTED;
            return FTQ_OK;
    }
}

ftq_status cuda_linear_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_weight *w, const ftq_linear_op *op) {
    if (!ctx_impl || !w || !w->impl || !op) return FTQ_ERROR_INVALID_ARG;
    return cuda_linear_exec(
        static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd,
        static_cast<const ::ftq_cuda_tensor *>(w->impl), op);
}

ftq_status cuda_moe_routed_cb(void *ctx_impl, const ftq_cmd *cmd, ftq_projection proj, const ftq_moe_routed_op *op) {
    return cuda_moe_routed_exec(static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd, proj, op);
}

ftq_status cuda_moe_grouped_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_moe_grouped_op *op) {
    return cuda_moe_grouped_exec(static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd, op);
}

ftq_status cuda_get_rows_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_weight *w, const ftq_get_rows_op *op) {
    if (!ctx_impl || !w || !w->impl || !op) return FTQ_ERROR_INVALID_ARG;
    return cuda_get_rows_exec(
        static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd,
        static_cast<const ::ftq_cuda_tensor *>(w->impl), op);
}

ftq_status cuda_decode_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_weight *w, const ftq_decode_op *op) {
    if (!ctx_impl || !w || !w->impl || !op) return FTQ_ERROR_INVALID_ARG;
    return cuda_decode_exec(
        static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd,
        static_cast<const ::ftq_cuda_tensor *>(w->impl), op);
}

ftq_status cuda_fwht128_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_fwht128_op *op) {
    return cuda_fwht128_exec(static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd, op);
}

ftq_status cuda_quantize_act_cb(void *ctx_impl, const ftq_cmd *cmd, const ftq_quantize_act_op *op) {
    if (!ctx_impl || !op) return FTQ_ERROR_INVALID_ARG;
    const ::ftq_cuda_tensor *w_ref = nullptr;
    if (op->w_rot_ref) {
        if (op->w_rot_ref->magic != FTQ_WEIGHT_MAGIC ||
            op->w_rot_ref->backend != FTQ_BACKEND_CUDA ||
            !op->w_rot_ref->impl) {
            return FTQ_ERROR_INVALID_ARG;
        }
        w_ref = static_cast<const ::ftq_cuda_tensor *>(op->w_rot_ref->impl);
    }
    return cuda_quantize_act_exec(static_cast<::ftq_cuda_ctx *>(ctx_impl), cmd, w_ref, op);
}

const ftq_backend_vtable g_cuda_vtable = {
    uint32_t(sizeof(ftq_backend_vtable)),
    FTQ_INTERNAL_VTABLE_ABI,
    FTQ_BUILD_ID_U64,
    FTQ_BACKEND_CUDA,
    0u, /* supports_passthrough */
    cuda_ctx_destroy_cb,
    cuda_ctx_get_info_cb,
    cuda_ctx_warmup_cb,
    cuda_weight_bind_cb,
    cuda_weight_destroy_cb,
    cuda_moe_table_create_cb,
    nullptr,
    nullptr,
    cuda_moe_table_get_info_cb,
    cuda_moe_table_destroy_cb,
    cuda_op_check_cb,
    cuda_linear_cb,
    cuda_moe_routed_cb,
    cuda_moe_grouped_cb,
    cuda_get_rows_cb,
    cuda_decode_cb,
    cuda_fwht128_cb,
    cuda_quantize_act_cb
};

} // namespace

extern "C" {
FTQ_CUDA_API ftq_status ftq_ctx_create_cuda(int device_id, ftq_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    ::ftq_cuda_ctx *impl = nullptr;
    FTQ_RETURN_IF_ERROR(ftq_cuda_internal::cuda_ctx_create_internal(device_id, &impl));
    ftq_ctx *ctx = nullptr;
    ftq_status st = ftq_internal_wrap_ctx(
        FTQ_INTERNAL_VTABLE_ABI, FTQ_BUILD_ID_U64, &g_cuda_vtable, impl, &ctx);
    if (st != FTQ_OK) {
        ftq_cuda_internal::cuda_ctx_destroy_internal(impl);
        return st;
    }
    *out_ctx = ctx;
    return FTQ_OK;
}
} // extern "C"
