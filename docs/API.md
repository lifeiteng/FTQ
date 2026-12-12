# FTQ Public API Reference

## 1. C11 Core API ([include/ftq/ftq.h](../include/ftq/ftq.h))

### Introspection & Format Helpers
- `uint32_t ftq_abi_version(void)` — Returns `FTQ_ABI_VERSION` (`1`).
- `const char *ftq_version_string(void)` — Returns `"1.0.0"`.
- `uint32_t ftq_cpu_features(void)` — Bitmask of active runtime CPU ISAs (`FTQ_CPU_SCALAR`, `FTQ_CPU_NEON`, `FTQ_CPU_AVX2`, `FTQ_CPU_AVX512`).
- `ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec)` — Decomposes any `rate_q3 ∈ [8, 64]` (`1.000..8.000 bpw` @ `0.125` step) into `(nc, fine_bits, coarse_words, fine_words, tile_bytes, default_delta)`.
- `void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3)`
- `void ftq_encode_opts_init(ftq_encode_opts *opts)`
- `ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3, ftq_buffer_sizes *out_sizes)`
- `ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt, const ftq_encode_opts *opts, uint32_t n_workers, size_t *out_bytes, size_t *out_align)`
- `size_t ftq_lut_byte_size(uint8_t lut_kind)` — Returns `2048` (`FTQ_LUT_INT8_1024`, default `< 5.500 bpw`), `1024` (`FTQ_LUT_INT8_512`), `4096` (`FTQ_LUT_FP16_1024`, default `>= 5.500 bpw`), or `2048` (`FTQ_LUT_FP16_512`). Callers passing a custom INT8 LUT at `rate_q3 >= 44` after `ftq_format_init` must set `fmt.lut_kind` explicitly (`ftq_format_init` selects default from `rate_q3`, including `FTQ_F_VAR_RATE` tensors via base `fmt.rate_q3`).
- `const void *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version)` — Resolves a versioned built-in codebook pointer (e.g., `FTQ_LUT_ID_GAUSS_FIB`, `FTQ_LUT_VER_V1`); `ftq_tensor.lut` is always non-NULL in memory.

### Encode / Decode / Inference / Serialization
- `ftq_status ftq_encode_f32(const ftq_format *fmt, const ftq_encode_opts *opts, const float *src, ptrdiff_t src_row_stride_bytes, ftq_encode_out *out, const ftq_exec *exec)`
- `ftq_status ftq_decode_f32(const ftq_tensor *tensor, uint32_t tile_row_begin, uint32_t tile_row_end, float *dst, ptrdiff_t dst_row_stride_bytes, uint32_t decode_flags, const ftq_exec *exec)`
- `ftq_status ftq_decode_f16(...)` — Decodes directly to IEEE binary16 (`uint16_t`).
- `ftq_status ftq_dequant_i8(const ftq_tensor *tensor, uint32_t tile_row_begin, uint32_t tile_row_end, int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes, float *dst_row_scales, uint32_t decode_flags, const ftq_exec *exec)` — Materializes stored-domain `int8_t` codes + FP32 `dst_row_scales` (`FTQ_DECODE_DEFAULT` for logical `[rows, cols]`, or `FTQ_DECODE_PADDED` for full `[padded_rows, padded_cols]` rotated prefill GEMM). Uses `stored_row_scale / 64` for exact-grid eligible tile-rows without per-row `[-127, 127]` overflow, and falls back per row to `absmax / 127` for off-grid tile-rows or overflowing rows.
- `ftq_status ftq_gemv_f32(const ftq_tensor *tensor, const float *x, float *y, const ftq_exec *exec)`
- `ftq_status ftq_gemm_f32(const ftq_tensor *tensor, uint32_t batch, const float *x, ptrdiff_t x_row_stride_bytes, float *y, ptrdiff_t y_row_stride_bytes, const ftq_exec *exec)`
- `void ftq_fwht128_f32(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign)`
- `ftq_status ftq_tensor_from_sections(const ftq_format *fmt, const ftq_section_spans *spans, ftq_tensor *out_tensor)` — Length-checked zero-copy view constructor for Safetensors / GGUF / custom loaders.
- `ftq_status ftq_blob_parse_header(const uint8_t hdr64[64], uint64_t blob_bytes, ftq_blob_layout *out_layout)` — Header-only offset parser enabling zero-copy GPU wrapping of device-resident `.ftq` blobs.
- `ftq_status ftq_blob_size / ftq_blob_write / ftq_blob_read(...)`

### Caller-Owned Execution Context (`ftq_exec`)
- Pass `exec = NULL` for single-threaded execution with automatic scratch allocation.
- Pass a caller-owned `ws` buffer (sized via `ftq_workspace_size`) + `pfor` callback (or built-in `ftq_pool_create` / `ftq_pool_parallel_for`).

---

## 2. Apple Metal Backend ([include/ftq/ftq_metal.h](../include/ftq/ftq_metal.h))
- `ftq_metal_create` / `ftq_metal_create_with_device` (bind caller `id<MTLDevice>`) / `ftq_metal_destroy` / `ftq_metal_device_name` / `ftq_metal_device`
- `ftq_metal_tensor_create` / `ftq_metal_tensor_from_blob_buffer` (zero-copy `MTLBuffer` borrow) / `ftq_metal_tensor_destroy`
- `ftq_metal_gemv_f32` — True FP32-accumulated GPU GEMV with on-GPU warp-shuffle FWHT-128.
- `ftq_metal_gemv_f16` — Overflow-safe FP32-accumulated `S=16` (512 threads/TG, 32 K-streams) FP16 host GEMV.
- `ftq_metal_encode_gemv_f16` / `ftq_metal_encode_dequant_i8` / `ftq_metal_encode_decode_f16` / `ftq_metal_encode_fwht128_batch_f32` / `ftq_metal_encode_fwht128_batch_f16` — Asynchronous encoding onto a caller-owned `MTLCommandBuffer` (no forced wait).
- `ftq_metal_decode_f32` / `ftq_metal_dequant_i8` (logical `[rows, cols]`) / `ftq_metal_bench_gemv`.

---

## 3. NVIDIA CUDA Backend ([include/ftq/ftq_cuda.h](../include/ftq/ftq_cuda.h))
- `ftq_cuda_create` / `ftq_cuda_destroy` / `ftq_cuda_device_name`
- `ftq_cuda_tensor_create` / `ftq_cuda_tensor_from_device_ptrs` / `ftq_cuda_tensor_from_device_blob` (zero-copy external GPU memory borrow) / `ftq_cuda_tensor_destroy`
- `ftq_cuda_gemv_f16_device` — Zero-copy device-pointer FP16 GEMV with FP32 accumulation on caller `cudaStream_t` (`WARPS=8`, `sm_80/86/89/120`).
- `ftq_cuda_dequant_i8_device` / `ftq_cuda_decode_f16_device` — Async device-side FP16 decode (`FTQ_DECODE_DEFAULT` vs `FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED`) and W8A8 INT8 materialization on caller `cudaStream_t` with zero D2H copy.
- `ftq_cuda_fwht128_batch_f32_device` / `ftq_cuda_fwht128_batch_f16_device` — Batched device FWHT-128 reusing feature signs across rows.
- `ftq_cuda_gemv_f32` / `ftq_cuda_decode_f32` / `ftq_cuda_dequant_i8` / `ftq_cuda_bench_gemv`.

---

## 4. Python & Rust Bindings
- **Python (`bindings/python/ftq`)**: `ftq.encode(W, bpw=..., lut_kind=..., custom_lut=...)`, `ftq.encode_torch(W_torch, bpw=..., custom_lut=...)` (optional `torch>=2.10` extra; PyTorch + Triton CUDA / MPS GPU encoder supporting FP32/BF16/FP16/FP8/MXFP4/NVFP4), `t.decode()`, `t.gemv(x)`, `t.dequant_i8(padded=...)`, `ftq.SafetensorsWriter` / `ftq.FtqBlobWriter` / unified `ftq.open_reader(path)`, and reference `ftq.nn.FTQLinear`. Automatically releases the Python GIL during C calls.
- **Rust (`bindings/rust/ftq` & `ftq-sys`)**: `OwnedTensor::encode_f32(...)`, `OwnedTensor::to_blob()` (`Vec<u64>`, 8-byte aligned), `TensorView::from_blob_u64(...)`, `view.decode_f32(...)`, `view.decode_f16(...)`, `view.dequant_i8(decode_flags)`, `view.gemv_f32(...)`.
