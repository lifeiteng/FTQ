# Changelog

All notable changes to **FTQ (Flexible Trellis Quantization)** are documented in this file.

## [Unreleased]

### Added
- CPU codec views (`FTQ_HAS_CPU_CODEC_VIEW`) allow synchronous `ftq_cpu_get_rows_view` and `ftq_cpu_decode_view` calls without temporary bindings. ROW_TILE gather checks only the requested scales.
- Metal `ftq_linear` and F32 GEMV/GEMM accept `FTQ_FLAG_ROW_TILE` weights (query with `ftq_op_check`), so a tied token embedding can be used for both lookup and the output head.

### Changed
- Metal uses the system pipeline cache by default to avoid synchronous archive creation on first use. Set `FTQ_METAL_CACHE=1` to persist an additional binary archive, optionally under `FTQ_METAL_CACHE_DIR`.
- CPU gather and decode reject misaligned typed buffers. Align row IDs and FP32 outputs to four bytes and FP16 outputs to two bytes.
- Rust tensor operations reuse successful CPU bindings. Python and C++ can read mutable row tiles without binding the full table.
- **Public API naming (source- and link-breaking, no aliases; numeric values and struct layouts are unchanged, but the five renamed functions are new exported symbols, so callers must be recompiled and relinked)**:
  - Status codes: `FTQ_E_*` → `FTQ_ERROR_*` (e.g. `FTQ_ERROR_INVALID_ARG`, `FTQ_ERROR_UNSUPPORTED`).
  - Format flags (`ftq_format.flags`): `FTQ_F_*` → `FTQ_FLAG_*` (e.g. `FTQ_FLAG_ROT_IN_128`, `FTQ_FLAG_VAR_RATE`, `FTQ_FLAG_CUSTOM_LUT`).
  - Fused-epilogue GEMM entry points: `*_ex` → `*_with_epilogue` (`ftq_gemm_f32_with_epilogue`, `ftq_cuda_gemm_f32_device_with_epilogue`, `ftq_cuda_moe_gemm_f32_device_with_epilogue`, `ftq_metal_encode_gemm_f32_with_epilogue`, `ftq_metal_encode_moe_gemm_f32_with_epilogue`).

## [2.1.0] - 2026-12-12

### Added
- **Pre-quantized INT8 activation CUDA API (`libftq_cuda.so` `VERSION 2.1.0 / SOVERSION 2`, `FTQ_HAS_GEMM_I8=1u`; core C ABI remains `FTQ_ABI_VERSION=1`)**:
  - Added `ftq_act_i8_desc`, `ftq_act_i8_desc_init()`, `FTQ_ACT_DTYPE_FP32` (`0x100u`), `FTQ_ACT_DTYPE_FP16` (`0x101u`), `FTQ_ACT_DOMAIN_LOGICAL` (`0u`), `FTQ_ACT_DOMAIN_STORED` (`1u`), and `FTQ_GEMM_STRICT_INT8` (`1u << 3`) to [include/ftq/ftq.h](include/ftq/ftq.h).
  - Added `ftq_cuda_quantize_x_i8_device` and `ftq_cuda_gemm_i8_device` in [include/ftq/ftq_cuda.h](include/ftq/ftq_cuda.h) / [src/cuda/ftq_cuda_gemm_i8.cu](src/cuda/ftq_cuda_gemm_i8.cu): IEEE binary64 non-FTZ reduction and unnormalized 7-stage `ROT_IN` FWHT-128, `int64_t` W8A8 cross-warp reduction (also inherited by existing `ftq_cuda_gemm_f32_device` / `ftq_cuda_gemm_f16_device` W8A8 paths), non-clobbering grid-stride shared-memory structs up to `UINT32_MAX - 15`, strided zero-copy `{scale, q[]}` / byte-repack / 3-tier fallbacks, and IEEE binary64 `ROT_OUT` output transform.
- **Python**: Updated `custom_lut` type hints to accept `memoryview` in `blob_size_for_format()`, `encode()`, `_infer_custom_lut_kind()`, and `_normalize_custom_lut_np()`.

## [2.0.0] - 2026-12-11

### Added
- **Modular CUDA library (`libftq_cuda.so` `VERSION 2.0.0 / SOVERSION 2`), Direct-F32 GEMM, and MoE API**:
  - Split the CUDA backend into modular translation units under `src/cuda/` and bumped `ftq_cuda` SONAME to `2`.
  - Added batched Direct-F32 GEMM (`ftq_cuda_gemm_f32_device`), routing-driven MoE weights/GEMM (`ftq_cuda_moe_table_*`, `ftq_cuda_moe_gemm_f32_device`), and device-borrowed tensor constructors (`ftq_cuda_tensor_from_device_ptrs`, `ftq_cuda_tensor_from_device_blob`).

## [1.0.0] - 2026-12-05

### Added
- **Core C11 ABI (`include/ftq/ftq.h`) & C++17 RAII wrapper (`include/ftq/ftq.hpp`)**:
  - Complete `1.000–8.000 bpw` rate ladder (`rate_q3 = 8..64`, `0.125 bpw` steps) with `16×16` tail-biting split-trellis tiles, static and per-tile-row variable rates (`FTQ_FLAG_VAR_RATE`), and optional dual-sided FWHT-128 rotation.
  - Four symmetric built-in Gaussian pair codebooks (`FTQ_LUT_INT8_1024` default for `< 5.500 bpw`, `FTQ_LUT_INT8_512`, `FTQ_LUT_FP16_1024` default for `>= 5.500 bpw`, `FTQ_LUT_FP16_512`) with explicit `(lut_id, lut_version)` provenance and per-tensor custom LUT support.
  - Exact 2-pass 65,536-state tail-biting Viterbi encoder plus `BALANCED` (Beam-2048) and `FAST` (Beam-512) presets, diagonal importance weighting (`FTQ_WEIGHT_DIAG`), and reverse-Cholesky block-LDLQ (`FTQ_WEIGHT_LDLQ`).
  - Zero-copy `.ftq` blob serialization with full-blob IEEE CRC32 (`ftq_blob_read`), header-only parser (`ftq_blob_parse_header`), section-span constructor (`ftq_tensor_from_sections`), and logical/padded decode & INT8 dequantization (`FTQ_DECODE_PADDED`).
- **CPU SIMD Backends**: Runtime-dispatched ARM64 NEON, x86_64 AVX2+FMA+BMI2, and x86_64 AVX-512 kernels.
- **GPU Backends**:
  - Apple Metal (`include/ftq/ftq_metal.h`, `src/metal/ftq_metal.mm`) with zero-copy `MTLBuffer` blob borrowing and async `MTLCommandBuffer` encoding (`ftq_metal_encode_{gemv_f16,dequant_i8,decode_f16,fwht128_batch_f32,fwht128_batch_f16}`).
  - NVIDIA CUDA (`include/ftq/ftq_cuda.h`, `src/cuda/ftq_cuda_*.cu`, `sm_80/86/89/120`) with zero-copy device-pointer/blob borrowing (`ftq_cuda_tensor_from_device_{ptrs,blob}`), stream-ordered async `dequant_i8_device` / `decode_f16_device`, and batched GPU FWHT-128 (`ftq_cuda_fwht128_batch_{f32,f16}_device`).
- **Python Bindings (`bindings/python/`)**:
  - Zero-copy ctypes + NumPy runtime, `FtqBlobWriter`, HuggingFace Safetensors v1 `SafetensorsWriter`, unified mmap `FtqReader` (`ftq.open_reader`), optional PyTorch (`>=2.10`) + Triton/MPS GPU encoder (`ftq.encode_torch`), and reference `ftq.nn.FTQLinear`.
- **Rust Bindings (`bindings/rust/`)**: `ftq-sys` raw FFI crate and safe zero-copy `ftq` wrapper crate.
- **Packaging & CI**: `cmake --install` (`ftqConfig.cmake`), `ftq-cli`, and GitHub Actions CI across macOS, Linux, and Windows.
