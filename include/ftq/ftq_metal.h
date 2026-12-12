// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Apple Metal Backend Public C API
 */
#ifndef FTQ_METAL_H
#define FTQ_METAL_H

#include "ftq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ftq_metal_ctx    ftq_metal_ctx;
typedef struct ftq_metal_tensor ftq_metal_tensor;

/* Create a Metal execution context on the default system GPU device. */
FTQ_API ftq_status ftq_metal_create(ftq_metal_ctx **out_ctx);
/* Create a Metal execution context bound to a caller-owned id<MTLDevice> (retained until destroy). */
FTQ_API ftq_status ftq_metal_create_with_device(void *mtl_device, ftq_metal_ctx **out_ctx);
FTQ_API void       ftq_metal_destroy(ftq_metal_ctx *ctx);
FTQ_API const char *ftq_metal_device_name(const ftq_metal_ctx *ctx);
/* Borrow the underlying id<MTLDevice> (as void*) owned by ctx. */
FTQ_API void       *ftq_metal_device(const ftq_metal_ctx *ctx);

/* Upload a host ftq_tensor into Metal GPU buffers (copies into MTLStorageModeShared buffers). */
FTQ_API ftq_status ftq_metal_tensor_create(ftq_metal_ctx *ctx, const ftq_tensor *host_tensor,
                                           ftq_metal_tensor **out_tensor);

/* Zero-copy wrap of a caller-owned shared MTLBuffer containing a serialized .ftq blob
 * (payload and rotation signs are borrowed with zero copy; retains mtl_buf until destroy).
 * Note: Parses hdr64 and section metadata only; does NOT recompute full-blob CRC32.
 * Use ftq_blob_read() on host if full-blob CRC32 integrity verification is required. */
FTQ_API ftq_status ftq_metal_tensor_from_blob_buffer(ftq_metal_ctx *ctx, const uint8_t hdr64[64],
                                                     void *mtl_buf, size_t byte_offset,
                                                     uint64_t blob_bytes,
                                                     ftq_metal_tensor **out_tensor);

FTQ_API void       ftq_metal_tensor_destroy(ftq_metal_tensor *tensor);

/* Execute m=1 fused GEMV: y[rows] = W * x[cols] (true FP32 accumulation on GPU).
 * Includes FWHT-128 rotation on x/y automatically when tensor flags specify rotation. */
FTQ_API ftq_status ftq_metal_gemv_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                      const float *x, float *y);

/* Execute m=1 fused GEMV with FP16 host I/O and overflow-safe FP32 tile accumulation. */
FTQ_API ftq_status ftq_metal_gemv_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                      const uint16_t *x, uint16_t *y);

/* Async command-buffer encoding APIs (do NOT commit or wait; caller owns mtl_cmd_buf).
 * Contract: mtl_cmd_buf must retain buffer references (standard [queue commandBuffer], NOT
 * commandBufferWithUnretainedReferences) because rotated/fallback paths allocate temporary scratch.
 *   - ftq_metal_encode_gemv_f16: FP16 [cols] -> FP16 [rows] in caller MTLBuffers (validates bounds,
 *     alignment, device match, and overlap including offset 0; handles rotation automatically).
 *   - ftq_metal_encode_dequant_i8: INT8 [out_rows, out_cols] + FP32 scales [out_rows] into MTLBuffers.
 *   - ftq_metal_encode_decode_f16 (compat alias: ftq_metal_encode_dequant_f16): FP16 [out_rows, out_cols] into MTLBuffer. */
FTQ_API ftq_status ftq_metal_encode_gemv_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                             void *mtl_cmd_buf,
                                             void *mtl_buf_x, size_t off_x,
                                             void *mtl_buf_y, size_t off_y);
FTQ_API ftq_status ftq_metal_encode_dequant_i8(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                               void *mtl_cmd_buf,
                                               void *mtl_buf_q8, size_t off_q8,
                                               ptrdiff_t dst_row_stride_bytes,
                                               void *mtl_buf_scales, size_t off_scales,
                                               uint32_t decode_flags);
FTQ_API ftq_status ftq_metal_encode_decode_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                               void *mtl_cmd_buf,
                                               void *mtl_buf_f16, size_t off_f16,
                                               ptrdiff_t dst_row_stride_bytes,
                                               uint32_t decode_flags);
/* Backward-compatible alias for ftq_metal_encode_decode_f16. */
FTQ_API ftq_status ftq_metal_encode_dequant_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                                void *mtl_cmd_buf,
                                                void *mtl_buf_f16, size_t off_f16,
                                                ptrdiff_t dst_row_stride_bytes,
                                                uint32_t decode_flags);

/* Async batched in-place FWHT-128 over [batch, padded_width] in caller MTLBuffers (does NOT commit/wait).
 * padded_width must be a non-zero multiple of 128. mtl_buf_signs may be NULL (omits sign flip);
 * otherwise it must hold at least padded_width / 8 bytes at off_signs and not overlap data. */
FTQ_API ftq_status ftq_metal_encode_fwht128_batch_f32(ftq_metal_ctx *ctx, void *mtl_cmd_buf,
                                                      void *mtl_buf_data, size_t off_data,
                                                      uint32_t batch, uint32_t padded_width,
                                                      void *mtl_buf_signs, size_t off_signs,
                                                      int pre_sign);
FTQ_API ftq_status ftq_metal_encode_fwht128_batch_f16(ftq_metal_ctx *ctx, void *mtl_cmd_buf,
                                                      void *mtl_buf_data, size_t off_data,
                                                      uint32_t batch, uint32_t padded_width,
                                                      void *mtl_buf_signs, size_t off_signs,
                                                      int pre_sign);

/* Execute Metal decode of all tiles into FP32: logical [rows, cols], or [padded_rows, padded_cols]
 * when FTQ_DECODE_PADDED is set (must be combined with FTQ_DECODE_KEEP_ROTATED). */
FTQ_API ftq_status ftq_metal_decode_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                        float *dst, uint32_t decode_flags);

/* Execute Metal dequantize to host INT8 [rows, cols] + FP32 row scales [rows] (stored domain).
 * Eligible INT8-grid rows without [-127, 127] overflow keep stored_row_scale / 64; off-grid
 * tile-rows and overflowing rows fall back to per-row absmax requantization. */
FTQ_API ftq_status ftq_metal_dequant_i8(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                        int8_t *dst_q8, float *dst_row_scales);

/* Benchmark helper: runs `iters` cold-rotated Metal GEMV dispatches and reports min GPU time (us)
 * and decimal payload read bandwidth (payload_bytes / (best_us * 1000) GB/s). */
FTQ_API ftq_status ftq_metal_bench_gemv(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                        uint32_t iters, double *out_best_us,
                                        double *out_payload_gbytes_per_sec);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_METAL_H */
