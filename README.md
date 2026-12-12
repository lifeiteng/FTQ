# FTQ — Flexible Trellis Quantization (v1.0)

**FTQ** is a cross-platform **1.000 – 8.000 bpw** trellis quantization engine for LLMs and diffusion transformers, built around a stable C11 ABI with native **macOS (Apple Silicon NEON + Metal)**, **Linux (x86_64 AVX2/AVX-512 + NVIDIA CUDA Blackwell/Ada/Ampere)**, and **Windows (MSVC x64 AVX2/AVX-512 + NVIDIA CUDA)** backends.

---

## Highlights

- **Complete 1.000 – 8.000 bpw Rate Coverage (`0.125 bpw` granularity)**:
  - All 57 fixed-point rates (`rate_q3 = 8..64`, `bpw = rate_q3 / 8.0`) are selectable in exact `0.125 bpw` steps across the entire `1.000–8.000 bpw` range.
  - Unified split-trellis schedule: `16×16` tiles, `V = 2` weights/step, `L = 16`-bit **tail-biting ring**, `nc = 32` (1 coarse `uint32_t` word per 16-weight row) for every integer rate `2..8 bpw` + `0..6` plane-major coalesced fine bits (`4 * rate_q3` bytes/tile, zero padding).
  - Supports both **static-rate** tensors and **per-tile-row variable-rate** mixed precision (`FTQ_F_VAR_RATE`).
- **Four Symmetric Codebooks (`INT8` Exact Grid + `FP16` High-Precision)**:
  - `FTQ_LUT_INT8_1024` (default `< 5.500 bpw`, 2 KB) & `FTQ_LUT_INT8_512` (1 KB): positive integer magnitudes $q \in [0, 127]$ scaled by $2^{-6}$, mapped losslessly into `half2` at GPU load time so Decode GEMV and Prefill share identical coarse codebooks; `dequant_i8` produces exact `stored_row_scale / 64` weights on eligible tile rows without `[-127, 127]` overflow, falling back per row to `absmax / 127` when off-grid or overflowing.
  - `FTQ_LUT_FP16_1024` (default `>= 5.500 bpw` / `rate_q3 >= 44`, 4 KB) & `FTQ_LUT_FP16_512` (2 KB): closed-form Gaussian quantile `half2` codebooks for high-precision `5.5–8.0 bpw` or FP16/BF16 Prefill. Note for raw C callers: variable-rate tensors pick default LUT from `fmt.rate_q3`, and supplying an INT8 custom LUT at `rate_q3 >= 44` requires setting `fmt.lut_kind` explicitly after `ftq_format_init`.
  - Optional per-tensor **empirical quantile custom LUTs** (`fit_custom_lut = 1`) for unrotated heavy-tail matrices without runtime Hadamard overhead.
- **Exact & Fast Encoders + PyTorch / Triton GPU Encoder**:
  - 2-pass full-65,536-state tail-biting Viterbi (`FTQ_QUALITY_EXACT`), plus deterministic Beam-2048 (`BALANCED`) and Beam-512 (`FAST`) presets. Note: CPU `FTQ_QUALITY_EXACT` is exhaustive (`2^16` states/step) and intended for offline quantization or small matrices; use `FTQ_QUALITY_FAST`/`BALANCED` on CPU or `ftq.encode_torch` (Triton/CUDA) for full LLM layers (e.g., `256×2304` BF16 @ 4.0 bpw exact 2-iter encodes in `~0.39 s` on RTX PRO 6000 Blackwell).
  - **PyTorch (`>=2.10`) + Triton / MPS GPU encoder** (`ftq.encode_torch`) supporting `FP32` / `BF16` / `FP16` / `FP8 (E4M3/E5M2 + block-scale)` / `MXFP4` / `NVFP4`, GPU FWHT-128, and reverse-Cholesky block-LDLQ.
  - Optional dual-sided or single-sided **FWHT-128** orthonormal Hadamard rotation (`FTQ_F_ROT_IN_128`, `FTQ_F_ROT_OUT_128`).
  - Optional diagonal importance (`FTQ_WEIGHT_DIAG`, imatrix / Hessian diagonal, block-mean rotated under `ROT_IN_128`) and reverse-Cholesky block-LDLQ error feedback (`FTQ_WEIGHT_LDLQ`).
- **Clean C11 ABI & Multi-Language Bindings**:
  - Stable **C11 public ABI** ([include/ftq/ftq.h](include/ftq/ftq.h)) + **C++17 RAII wrapper** ([include/ftq/ftq.hpp](include/ftq/ftq.hpp)).
  - Per-ISA runtime-dispatched CPU SIMD: **ARM64 NEON**, **x86_64 AVX2+FMA+BMI2**, **x86_64 AVX-512**.
  - Native **Apple Metal** ([include/ftq/ftq_metal.h](include/ftq/ftq_metal.h)) and **NVIDIA CUDA** ([include/ftq/ftq_cuda.h](include/ftq/ftq_cuda.h)) backends (synthetic `4096×4096` stored-domain Metal GEMV on Apple M5 Ultra: `421 / 541 / 599 GB/s` at `2.0 / 3.0 / 4.0 bpw`).
  - Zero-copy **Python** (`bindings/python/`) and **Rust** (`bindings/rust/`) bindings.
- **Self-Contained `.ftq` & Model-Level Safetensors I/O + Zero-Copy Engine Integration**:
  - Single-tensor `.ftq` blobs with explicit `(lut_id, lut_version)` provenance: `ftq_blob_read` verifies full-blob IEEE CRC32 on host, while `ftq_blob_parse_header` parses the 64-byte header only for zero-copy GPU loading.
  - HuggingFace **Safetensors v1** writer (`SafetensorsWriter`, strictly contiguous offsets verified with official `safetensors`) and unified zero-copy mmap reader (`ftq.open_reader`) bound via C11 `ftq_tensor_from_sections`.
  - Zero-copy GPU external memory borrowing (`ftq_cuda_tensor_from_device_ptrs`, `ftq_cuda_tensor_from_device_blob`, `ftq_metal_tensor_from_blob_buffer`) and async device-side prefill materialization (`ftq_cuda_dequant_i8_device`, `ftq_cuda_decode_f16_device`, `ftq_metal_encode_dequant_i8`, `ftq_metal_encode_decode_f16`) designed for integrating FTQ into inference runtimes (vLLM, SGLang, TensorRT-LLM, MLX, Candle, llama.cpp).

---

## Quick Start

> **Toolchain Requirements**: CMake `>=3.25` for presets (`>=3.22` without presets), C++17 compiler, and **CUDA Toolkit `>=12.8`** when targeting Blackwell `sm_120` (for older CUDA toolkits, override `-DCMAKE_CUDA_ARCHITECTURES="80;86;89"`).

### Build on macOS (Apple Silicon NEON + Metal)
```bash
cmake --preset macos-arm64
cmake --build --preset macos-arm64 -j 4
./build/macos-arm64/test_ftq
```

### Build on Ubuntu Linux (x86_64 AVX2/AVX-512 + Optional CUDA)
```bash
# CPU (AVX2 + AVX-512 runtime dispatch)
cmake --preset linux-x64
cmake --build --preset linux-x64 -j 4
./build/linux-x64/test_ftq

# With NVIDIA CUDA (Ampere / Ada / Blackwell: sm_80, sm_86, sm_89, sm_120)
cmake --preset linux-x64-cuda
cmake --build --preset linux-x64-cuda -j 4
./build/linux-x64-cuda/test_ftq
```

### Build on Windows (x64 MSVC AVX2/AVX-512 + Optional CUDA)
```powershell
# From "x64 Native Tools Command Prompt for VS" (with CUDA Toolkit on PATH for CUDA preset)
cmake --preset windows-msvc-cuda
cmake --build --preset windows-msvc-cuda -j 4
.\build\windows-msvc-cuda\Release\test_ftq.exe
```

### CLI Tool (`ftq-cli`)
```bash
./build/macos-arm64/ftq-cli info
./build/macos-arm64/ftq-cli bench 128 256 4.0
```

### C11 / C++17 Example
```cpp
#include "ftq/ftq.hpp"
#include <vector>

std::vector<float> W(128 * 256), x(256), y(128);
ftq::ThreadPool pool(4);
auto encoded = ftq::encode_f32(W.data(), 128, 256, FTQ_BPW_4_000,
                               FTQ_F_ROT_BOTH_128, FTQ_QUALITY_EXACT, &pool);
auto tv = encoded.view();
ftq::check(ftq_gemv_f32(&tv, x.data(), y.data(), nullptr));
```

### Python Setup & Example (NumPy / PyTorch + Triton + Safetensors)
First build `libftq` (above), install the Python bindings, and point `FTQ_LIB_PATH` to the built shared library if running outside the repository tree:
```bash
pip install ./bindings/python              # NumPy runtime + Safetensors I/O
pip install "./bindings/python[torch]"     # Optional PyTorch >= 2.10 GPU encoder & FTQLinear
export FTQ_LIB_PATH=$PWD/build/macos-arm64/libftq.dylib  # or libftq.so / ftq.dll
```
```python
import numpy as np
import ftq

W = np.random.randn(128, 256).astype(np.float32)
x = np.random.randn(256).astype(np.float32)
pool = ftq.ThreadPool(4)
t = ftq.encode(W, bpw=4.0, hadamard=True, pool=pool)
y = t.gemv(x)

# Multi-writer (.ftq or HuggingFace Safetensors v1) + unified zero-copy reader:
writer = ftq.SafetensorsWriter()
writer.add_tensor("model.layers.0.self_attn.q_proj", t)
writer.write("model.safetensors")
with ftq.open_reader("model.safetensors") as r:
    t2 = r.get_tensor("model.layers.0.self_attn.q_proj")

# Optional PyTorch >= 2.10 + Triton CUDA / MPS GPU encoder & reference FTQLinear:
# import torch
# from ftq.nn import FTQLinear
# t_gpu = ftq.encode_torch(torch.randn(256, 2304, dtype=torch.bfloat16, device="cuda"), bpw=4.0)
# layer = FTQLinear.from_ftq_tensor(t_gpu, device="cuda")
```

### Rust Setup & Example
After building `libftq`, run from the repository root (set `FTQ_LIB_DIR` when linking outside the source tree):
```bash
FTQ_LIB_DIR=$PWD/build/macos-arm64 cargo test --manifest-path bindings/rust/Cargo.toml --workspace
```
```rust
use ftq::{EncodeOptions, OwnedTensor, TensorView};

let mut opts = EncodeOptions::default();
opts.rate_q3 = 32; // 4.000 bpw
let tensor = OwnedTensor::encode_f32(&w, 128, 256, &opts, None)?;
let blob = tensor.to_blob()?; // Vec<u64>, 8-byte aligned
let view = TensorView::from_blob_u64(&blob)?;
let y = view.gemv_f32(&x)?;
```

---

## Documentation
- [docs/FORMAT.md](docs/FORMAT.md) — Bit-exact `.ftq` wire format, tail-biting ring, emitter formula, plane-major fine sub-planes, FWHT-128 contract, and Safetensors v1 schema.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Language choice analysis (C11/C++17/Rust/Python) and hardware co-design.
- [docs/API.md](docs/API.md) — Complete C11, C++17, Metal, CUDA, Python, and Rust API reference.
- [CONTRIBUTING.md](CONTRIBUTING.md) & [SECURITY.md](SECURITY.md) — Contribution workflow (including [CLA.md](CLA.md)) and security reporting policy.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License
Dual-licensed under **GNU AGPL-3.0-only** (with `NOTICE`) or a **Commercial License**. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [LICENSING.md](LICENSING.md).
