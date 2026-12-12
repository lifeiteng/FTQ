# Changelog

All notable changes to **FTQ (Flexible Trellis Quantization)** are documented in this file.

## [1.0.0] - 2026-12-05

### Added
- **Core C11 ABI (`include/ftq/ftq.h`) & C++17 RAII wrapper (`include/ftq/ftq.hpp`)**:
  - Complete `1.000–8.000 bpw` rate ladder (`rate_q3 = 8..64`, `0.125 bpw` steps) with `16×16` tail-biting split-trellis tiles, static and per-tile-row variable rates (`FTQ_F_VAR_RATE`), and optional dual-sided FWHT-128 rotation.
  - Four symmetric built-in Gaussian pair codebooks (`FTQ_LUT_INT8_1024` default for `< 5.500 bpw`, `FTQ_LUT_INT8_512`, `FTQ_LUT_FP16_1024` default for `>= 5.500 bpw`, `FTQ_LUT_FP16_512`) with explicit `(lut_id, lut_version)` provenance and per-tensor custom LUT support.
  - Exact 2-pass 65,536-state tail-biting Viterbi encoder plus `BALANCED` (Beam-2048) and `FAST` (Beam-512) presets, diagonal importance weighting (`FTQ_WEIGHT_DIAG`), and reverse-Cholesky block-LDLQ (`FTQ_WEIGHT_LDLQ`).
  - Zero-copy `.ftq` blob serialization with full-blob IEEE CRC32 (`ftq_blob_read`), header-only parser (`ftq_blob_parse_header`), section-span constructor (`ftq_tensor_from_sections`), and logical/padded decode & INT8 dequantization (`FTQ_DECODE_PADDED`).
- **CPU SIMD Backends**: Runtime-dispatched ARM64 NEON, x86_64 AVX2+FMA+BMI2, and x86_64 AVX-512 kernels.
- **GPU Backends**:
  - Apple Metal (`include/ftq/ftq_metal.h`, `src/metal/ftq_metal.mm`) with zero-copy `MTLBuffer` blob borrowing and async `MTLCommandBuffer` encoding (`ftq_metal_encode_{gemv_f16,dequant_i8,decode_f16,fwht128_batch_f32,fwht128_batch_f16}`).
  - NVIDIA CUDA (`include/ftq/ftq_cuda.h`, `src/cuda/ftq_cuda.cu`, `sm_80/86/89/120`) with zero-copy device-pointer/blob borrowing (`ftq_cuda_tensor_from_device_{ptrs,blob}`), stream-ordered async `dequant_i8_device` / `decode_f16_device`, and batched GPU FWHT-128 (`ftq_cuda_fwht128_batch_{f32,f16}_device`).
- **Python Bindings (`bindings/python/`)**:
  - Zero-copy ctypes + NumPy runtime, `FtqBlobWriter`, HuggingFace Safetensors v1 `SafetensorsWriter`, unified mmap `FtqReader` (`ftq.open_reader`), optional PyTorch (`>=2.10`) + Triton/MPS GPU encoder (`ftq.encode_torch`), and reference `ftq.nn.FTQLinear`.
- **Rust Bindings (`bindings/rust/`)**: `ftq-sys` raw FFI crate and safe zero-copy `ftq` wrapper crate.
- **Packaging & CI**: `cmake --install` (`ftqConfig.cmake`), `ftq-cli`, and GitHub Actions CI across macOS, Linux, and Windows.
