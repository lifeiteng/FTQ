// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — NVIDIA CUDA Backend Public C API (sm_80 / sm_86 / sm_89 / sm_120)
 */
#ifndef FTQ_CUDA_H
#define FTQ_CUDA_H

#include "ftq.h"

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_CUDA_DLL)
#    define FTQ_CUDA_API __declspec(dllexport)
#  elif defined(FTQ_USING_CUDA_DLL)
#    define FTQ_CUDA_API __declspec(dllimport)
#  else
#    define FTQ_CUDA_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_CUDA_API __attribute__((visibility("default")))
#  else
#    define FTQ_CUDA_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ftq_cuda_ctx    ftq_cuda_ctx;
typedef struct ftq_cuda_tensor ftq_cuda_tensor;

/* Create a CUDA context bound to `device_id` (0 = default GPU). */
FTQ_CUDA_API ftq_status  ftq_cuda_create(int device_id, ftq_cuda_ctx **out_ctx);
FTQ_CUDA_API void        ftq_cuda_destroy(ftq_cuda_ctx *ctx);
FTQ_CUDA_API const char *ftq_cuda_device_name(const ftq_cuda_ctx *ctx);

/* Device-pointer section spans for zero-copy CUDA tensor wrapping (caller retains ownership).
 * payload, signs_in, signs_out (and FP32 scales) are borrowed directly without copying.
 * Tiny FP16 scales / LUT / var-rate metadata are converted once into lightweight device sidecars. */
typedef struct ftq_cuda_device_spans {
    const uint8_t *d_payload;        uint64_t payload_bytes;
    uint64_t       tile_row_pitch_bytes; /* 0 = tightly packed; else byte stride between tile rows */
    const void    *d_scales;         uint64_t scales_bytes;   /* Device pointer (FP16 or FP32 per fmt.scale_kind) */
    const void    *d_lut;            uint64_t lut_bytes;      /* Device pointer iff FTQ_F_CUSTOM_LUT; else NULL/0 */
    const uint8_t *d_signs_in;       uint64_t signs_in_bytes; /* Device pointer iff FTQ_F_ROT_IN_128 */
    const uint8_t *d_signs_out;      uint64_t signs_out_bytes;/* Device pointer iff FTQ_F_ROT_OUT_128 */
    const void    *d_row_meta;       uint64_t row_meta_bytes; /* Device pointer iff FTQ_F_VAR_RATE */
} ftq_cuda_device_spans;

/* Upload a host ftq_tensor to CUDA device memory (FTQ owns the device copies). */
FTQ_CUDA_API ftq_status ftq_cuda_tensor_create(ftq_cuda_ctx *ctx, const ftq_tensor *host_tensor,
                                               ftq_cuda_tensor **out_tensor);

/* Zero-copy wrap of caller-owned device section pointers (for PyTorch/vLLM/TRT-LLM).
 * Contracts:
 *   - Caller must keep all borrowed device buffers immutable and alive until after all consumer
 *     streams finish and ftq_cuda_tensor_destroy() returns (in-place overwrite requires destroy + recreate).
 *   - Any non-default producer stream writing borrowed buffers (including d_payload for the +159
 *     overflow scan, d_row_meta, FP16 d_scales, or custom d_lut) must have completed before calling
 *     this function (constructor inspects d_payload and metadata sidecars on the default stream).
 *   - Borrowed FP32 d_scales are not read back to host and must contain finite, non-negative values. */
FTQ_CUDA_API ftq_status ftq_cuda_tensor_from_device_ptrs(ftq_cuda_ctx *ctx, const ftq_format *fmt,
                                                         const ftq_cuda_device_spans *spans,
                                                         ftq_cuda_tensor **out_tensor);

/* Zero-copy wrap of a device-resident .ftq blob using its 64-byte CPU header (for llama.cpp / custom runtimes).
 * Contracts: same lifetime/immutability/producer-sync guarantees as ftq_cuda_tensor_from_device_ptrs().
 * Note: Parses hdr64 only and does NOT recompute full-blob CRC32 or re-read the header from device memory;
 * use ftq_blob_read() on host if full-blob integrity verification is required. */
FTQ_CUDA_API ftq_status ftq_cuda_tensor_from_device_blob(ftq_cuda_ctx *ctx, const uint8_t hdr64[64],
                                                         const uint8_t *d_blob, uint64_t blob_bytes,
                                                         ftq_cuda_tensor **out_tensor);

FTQ_CUDA_API void       ftq_cuda_tensor_destroy(ftq_cuda_tensor *tensor);

/* Device-pointer GEMV: d_y[rows] = W * d_x[cols] (FP16 activations, FP16 output, optional cudaStream_t). */
FTQ_CUDA_API ftq_status ftq_cuda_gemv_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                                 const uint16_t *d_x, uint16_t *d_y, void *cuda_stream);

/* Device-pointer batched FP16 GEMM: d_y[m, rows] = d_x[m, cols] * W^T for m in [0, batch)
 * (row-major FP16 activations/outputs with BYTE strides >= cols*2 and rows*2; pass 0 for tight).
 * gemm_flags: FTQ_GEMM_DEFAULT or FTQ_GEMM_ALLOW_W8A8 (FTQ_GEMM_ALLOW_FP16 is implied and ignored).
 * Handles FWHT-128 rotations, arbitrary batch sizes, and falls back cleanly on W8A8-ineligible tensors. */
FTQ_CUDA_API ftq_status ftq_cuda_gemm_f16_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w, uint32_t batch,
    const uint16_t *d_x, ptrdiff_t x_row_stride_bytes,
    uint16_t *d_y,       ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags, void *cuda_stream);

/* Returns 1 if `w` uses an INT8 LUT with INT8-grid-aligned tile rows (eligible for fused W8A8 INT8 MMA),
 * or 0 otherwise (e.g., FP16 LUT, off-grid fine_delta, or mixed var-rate with off-grid rows). */
FTQ_CUDA_API int ftq_cuda_tensor_is_w8a8_eligible(const ftq_cuda_tensor *w);

/* Host-pointer convenience GEMV: y[rows] = W * x[cols] (FP32, handles FWHT-128 automatically). */
FTQ_CUDA_API ftq_status ftq_cuda_gemv_f32(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                          const float *x, float *y);

/* Decode to host FP32: logical [rows, cols], or [padded_rows, padded_cols] when
 * FTQ_DECODE_PADDED is set (must be combined with FTQ_DECODE_KEEP_ROTATED). */
FTQ_CUDA_API ftq_status ftq_cuda_decode_f32(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                            float *dst, uint32_t decode_flags);

/* Async device-side INT8 dequantization on caller cudaStream_t (zero D2H copy, for W8A8 prefill GEMM).
 * decode_flags: FTQ_DECODE_DEFAULT ([rows, cols]) or FTQ_DECODE_PADDED ([padded_rows, padded_cols],
 * optionally combined with FTQ_DECODE_KEEP_ROTATED). Output is always in the stored rotated domain. */
FTQ_CUDA_API ftq_status ftq_cuda_dequant_i8_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                                   int8_t *d_q8, ptrdiff_t dst_row_stride_bytes,
                                                   float *d_row_scales, uint32_t decode_flags,
                                                   void *cuda_stream);

/* Async device-side FP16 decode on caller cudaStream_t (zero D2H copy, for FP16 prefill GEMM).
 * decode_flags: FTQ_DECODE_DEFAULT, FTQ_DECODE_KEEP_ROTATED, and/or FTQ_DECODE_PADDED (with KEEP_ROTATED). */
FTQ_CUDA_API ftq_status ftq_cuda_decode_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                                   uint16_t *d_f16, ptrdiff_t dst_row_stride_bytes,
                                                   uint32_t decode_flags, void *cuda_stream);

/* Dequantize on GPU to host INT8 [rows, cols] + FP32 row scales [rows] (stored domain).
 * Eligible INT8-grid rows without [-127, 127] overflow keep stored_row_scale / 64; off-grid
 * tile-rows and overflowing rows fall back to per-row absmax requantization. */
FTQ_CUDA_API ftq_status ftq_cuda_dequant_i8(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                            int8_t *dst_q8, float *dst_row_scales);

/* Batched device-pointer in-place FWHT-128 over [batch, padded_width] reusing d_packed_signs[padded_width/8]
 * for every batch row (for prefill activation rotation). padded_width must be a multiple of 128. */
FTQ_CUDA_API ftq_status ftq_cuda_fwht128_batch_f32_device(float *d_data, uint32_t batch, uint32_t padded_width,
                                                          const uint8_t *d_packed_signs, int pre_sign,
                                                          void *cuda_stream);
FTQ_CUDA_API ftq_status ftq_cuda_fwht128_batch_f16_device(uint16_t *d_data, uint32_t batch, uint32_t padded_width,
                                                          const uint8_t *d_packed_signs, int pre_sign,
                                                          void *cuda_stream);

/* Cold-weight CUDA GEMV benchmark (rotates across L2-evicting buffer copies).
 * Reports minimum kernel time (us) and decimal payload read bandwidth (payload_bytes / (best_us * 1000) GB/s). */
FTQ_CUDA_API ftq_status ftq_cuda_bench_gemv(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                            uint32_t iters, double *out_best_us,
                                            double *out_payload_gbytes_per_sec);

/* Direct-F32 batched dense GEMM on device pointers (no FP16 input/output buffer staging by caller).
 * gemm_flags == 0 keeps activations and accumulation in pure F32 at every batch size (matches ftq_gemm_f32).
 * FTQ_GEMM_ALLOW_FP16 / FTQ_GEMM_ALLOW_W8A8 opt into Tensor Core paths for batch > 1 as defined in ftq.h;
 * if both are set on a W8A8-ineligible tensor, falls back to FP16 MMA (else F32).
 * Row strides are BYTE strides (0 = tight cols*4 / rows*4; non-zero must be 4-byte aligned). */
FTQ_CUDA_API ftq_status ftq_cuda_gemm_f32_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w, uint32_t batch,
    const float *d_x, ptrdiff_t x_row_stride_bytes,
    float *d_y,       ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags, void *cuda_stream);

/* ---------- Mixture-of-Experts (MoE) ---------- */

typedef struct ftq_cuda_moe_table ftq_cuda_moe_table;

/* Immutable table over n_slots device-resident .ftq blobs starting at d_blobs_base.
 * host_headers64: n_slots * 64 consecutive header bytes on host (one FTQ1 header per slot).
 * Each blob's exact serialized length is derived from its own header:
 *   - blob_stride_bytes > 0: non-zero, >= 64, 8B-aligned; blob e starts at d_blobs_base + e * blob_stride_bytes
 *     with derived exact size <= blob_stride_bytes (unused tail bytes ignored).
 *   - blob_stride_bytes == 0: blobs are tightly packed sequentially using each blob's exact derived size
 *     (all valid FTQ1 blobs are 16B-aligned).
 * All experts must share identical logical (rows, cols); rate, LUT kind, and rotation flags may differ per slot.
 * Host-blocking: producer streams must have completed before this call; performs internal default-stream
 * synchronization and D2H copies for custom-LUT / var-rate metadata.
 * Borrowed device blobs are immutable and must outlive the table, which must not outlive ctx. */
FTQ_CUDA_API ftq_status ftq_cuda_moe_table_from_device_blobs(
    ftq_cuda_ctx *ctx,
    uint32_t n_slots,
    const uint8_t *host_headers64,
    const uint8_t *d_blobs_base,
    uint64_t blob_stride_bytes,
    ftq_cuda_moe_table **out_table);

FTQ_CUDA_API void ftq_cuda_moe_table_destroy(ftq_cuda_moe_table *tbl);

/* Routing-driven MoE GEMM with zero host sync after table construction (when CUDA stream-ordered
 * memory pools are supported) and direct F32 I/O.
 *   desc:             Layout descriptor (zero-initialized with struct_size = sizeof(ftq_moe_gemm_desc); byte strides).
 *                     flags == 0 runs F32 math across all slots; ALLOW_FP16 / ALLOW_W8A8 permit per-slot fast paths.
 *   d_ids:            [n_tokens, top_k] int32 expert/slot indices on device.
 *   d_expert_to_slot: Optional device lookup table [desc->n_logical_experts] mapping logical id -> slot [0, n_slots) or < 0.
 *                     Must be NULL iff desc->n_logical_experts == 0 (d_ids used directly as physical slots).
 *   d_x:              [n_tokens, n_x_slots, cols] F32 on device (n_x_slots >= 1 and top_k % n_x_slots == 0).
 *   d_y:              [n_tokens, top_k, rows] F32 on device. */
FTQ_CUDA_API ftq_status ftq_cuda_moe_gemm_f32_device(
    ftq_cuda_ctx *ctx,
    const ftq_cuda_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    const int32_t *d_ids,
    const int32_t *d_expert_to_slot,
    const float *d_x,
    float *d_y,
    void *cuda_stream);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_CUDA_H */
