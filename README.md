# FTQ — Flexible Trellis Quantization

[![C11 ABI](https://img.shields.io/badge/ABI-C11_stable-2563eb)](#platform--integration-matrix)
[![License](https://img.shields.io/badge/License-AGPL--3.0--only_%7C_Commercial-0d9488)](#license)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ftq-dark.png">
    <img src="docs/assets/ftq-light.png" width="680" alt="FTQ — Flexible Trellis Quantization, 1–8 bpw in 0.125 bpw steps">
  </picture>
</p>

Fine-grained **1.000 – 8.000 bpw** trellis quantization for LLMs and diffusion transformers — **57 bitrates in `0.125 bpw` steps**, per-row mixed precision, and native CPU, Apple Metal, and NVIDIA CUDA kernels behind a stable C11 ABI.

FTQ originated as a quantization format developed for [**ccv**](https://github.com/liuliu/ccv) to power [**Draw Things**](https://drawthings.ai/) and [**Local Code**](https://getlocalcode.app/), and has since been iterated on and optimized into this standalone repository.

[Benchmarks](#quality--compression) · [Why FTQ?](#why-ftq) · [Inference](#inference-engine-support) · [Hugging Face](https://huggingface.co/collections/FIT17/ftq) · [Quick Start](#quick-start) · [Platforms](#platform--integration-matrix) · [Docs](#documentation) · [License](#license)

---

## Why FTQ?

**How many bitrates fit a row of 1,152 weights?** FTQ supports all **57** payload rates. Of the 17 GGUF types tested here, four fit that width natively. They offer **three** storage costs because Q4_0 and IQ4_NL both use 4.5 bpw. At 2,048 weights per row, those 17 types offer 13 distinct rates.

- **Mixed precision within a tensor** · Choose a different rate for each 16-row tile band. For example, use 2.000, 2.375 and 3.500 bpw in the same weight matrix.
- **Encoder inputs** · The PyTorch encoder accepts FP32, FP16, BF16, FP8, MXFP4 and NVFP4. FTQ stores weights using INT8 or FP16 codebooks with 512 or 1,024 entries and FP16 or FP32 row scales.
- **Weight reconstruction**: [Compare FTQ with native GGUF types](#quality--compression) at their effective storage costs, including per-row scales. Types that require fallback are excluded.
- **Native Irregular Tensor Shapes**: `16×16` tiles support any multiple of `16` (and `128` with FWHT-128), avoiding the `QK_K=256` format fallbacks that bloat GGUF on shapes such as `K=1152`.
- **Direct Compressed Inference & Open Container**: Native **NEON / AVX2 / AVX-512**, **Apple Metal**, and **NVIDIA CUDA** (plus `W8A8` Tensor Core prefill), packaged as CRC-checked `.ftq` blobs or mmap-friendly **HuggingFace Safetensors v1**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bitrates-coverage-dark.svg">
  <img alt="57 FTQ payload rates from 1 to 8 bpw and measured storage costs for GGUF IQ, K and legacy types on Qwen4." src="docs/assets/bitrates-coverage-light.svg" width="100%">
</picture>

---

## Quality & Compression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quality-mse-bpw-dark.svg">
  <img alt="Qwen4-35B-A3B real-weight NMSE versus effective bits per weight across 4 FTQ FWHT-128 rotation modes and 17 native GGUF types (full model and dense projections)" src="docs/assets/quality-mse-bpw-light.svg" width="100%">
</picture>

<!-- quality-summary -->
The [Qwen4-35B-A3B real-weight benchmark](benchmarks/README.md#recorded-baseline-snapshot-readme-charts) measures **13 FTQ rates across 4 FWHT-128 rotation modes** (`no rot`, `rot_out`, `rot_in`, `rot_in+out`) and **17 native GGUF types** on real BF16 checkpoint weights (L19/L20 dense projections and L0/L20/L39 MoE experts) using 32 refinement passes.
<!-- /quality-summary -->

The horizontal axis includes scales, rotation metadata, and block overhead. The vertical axis shows **normalized mean squared error (NMSE)** on a logarithmic scale (lower is better). The left panel weights all projections by the full `Qwen4-35B-A3B` core schedule (`95.8%` routed MoE experts); the right panel isolates the dense projections (Attention, DeltaNet, and Shared Expert) where channel outliers dominate. Each GGUF marker shows a native type at its own storage cost.

---

## Inference Performance

Each row shows the measured storage cost and latency of one native format. These synthetic core-layer graphs use the earlier **two-pass** encoder and are scaled to each model’s layer schedule. Timings are in milliseconds. End-to-end generation speed depends on the full model and runtime.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup-vs-gguf-dark.svg">
  <img alt="Qwen4 core-layer timings on RTX 4090 and M5 Ultra, with historical PRO 6000 results" src="docs/assets/speedup-vs-gguf-light.svg" width="100%">
</picture>

**Timing scope.** Decode uses M=1. Prefill uses M=512 and has timing data only. Both Metal runs are shown to make run-to-run variation visible.

<details>
<summary>Inkling-2-Mini · 13 FTQ rates and 4 native GGUF types</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup-vs-gguf-inkling2-dark.svg">
  <img alt="Inkling-2-Mini timings for 13 FTQ rates and 4 native GGUF types" src="docs/assets/speedup-vs-gguf-inkling2-light.svg" width="100%">
</picture>

</details>

[Raw results, build versions and methodology](benchmarks/README.md#recorded-baseline-snapshot-readme-charts) · RTX 4090 and M5 Ultra use a 256 MiB cold cache and the minimum of 20 iterations. The PRO 6000 column uses an older build and 10 iterations.

---

## Inference Engine Support

We maintain the [**`ftq` branch of llama.cpp**](https://github.com/lifeiteng/llama.cpp/tree/ftq) to run FTQ-quantized GGUF models on CPU, Apple Metal, and NVIDIA CUDA. The branch adds the FTQ tensor type and fused operations for inference.

We plan to support more inference engines and work with their maintainers to make FTQ an officially supported format. We expect upstream adoption in `llama.cpp` to be particularly challenging, so we will continue to maintain our dedicated branch.

### Build llama-server

From the root of this FTQ checkout, clone the fork alongside it and point CMake at the local FTQ sources. For NVIDIA GPUs, add `-DGGML_CUDA=ON` to the configure command.

```bash
git clone --branch ftq --single-branch https://github.com/lifeiteng/llama.cpp.git ../llama-ftq
cmake -S ../llama-ftq -B ../llama-ftq/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_FTQ=ON -DGGML_FTQ_DIR="$PWD"
cmake --build ../llama-ftq/build --target llama-server -j 4
```

### FTQ Models on Hugging Face

[Browse the FTQ collection on Hugging Face](https://huggingface.co/collections/FIT17/ftq). Each model card provides download links and launch instructions for the supported inference engine.

| Model | Files | Inference notes |
| :--- | :--- | :--- |
| [Qwen4-35B-A3B](https://huggingface.co/FIT17/Qwen4-35B-A3B-FTQ-GGUF) | [FTQ GGUF](https://huggingface.co/FIT17/Qwen4-35B-A3B-FTQ-GGUF/tree/main) | Load the main GGUF with `-m` and the n-gram file with `--ple`. For image input, add `--mmproj`. |

### Tuned `llama-server` Inference Configurations

The launch presets below were tuned on **Apple M5 Ultra (80-core GPU, Metal)** with `Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf` + `--ple ngram-Qwen4-35B-A3B-IQ4_NL.gguf` (text-only serving, omitting `--mmproj`). Replace the relative model paths with your local checkout directory.

**1. Interactive / Single-Stream Low Latency (`-np 1`)**

Uses `q8_0` KV cache for minimal memory footprint (`~11.2 GiB` RSS at `64K` context) and Flash Attention.

```bash
llama-server \
  -m ./Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf \
  --ple ./ngram-Qwen4-35B-A3B-IQ4_NL.gguf \
  -ngl 99 -c 65536 -np 1 -kvu -cb \
  -b 4096 -ub 1024 -fa on \
  -ctk q8_0 -ctv q8_0 -t 12 -tb 16 -cram 32768 \
  --host 127.0.0.1 --port 8080
```

**2. High-Throughput Multi-Slot Serving (`-np 24`, Structured Generation / Batch)**

Sizing `-c` to match active slot demand (`~4K` tokens/slot × `24` = `98304`) and enabling `--spec-type draft-mtp --spec-draft-n-max 5` turns FTQ decoding into multi-token batched verification, lifting aggregate throughput by **`+71.4%`** over the non-MTP baseline while staying under **`19.1 GiB` RSS**.

```bash
llama-server \
  -m ./Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf \
  --ple ./ngram-Qwen4-35B-A3B-IQ4_NL.gguf \
  --spec-type draft-mtp --spec-draft-n-max 5 \
  -ngl 99 -c 98304 -np 24 -kvu -cb \
  -b 4096 -ub 1024 -fa on \
  -ctk q8_0 -ctv q8_0 -t 12 -tb 16 -cram 32768 \
  --host 127.0.0.1 --port 8080
```

**Measured Apple M5 Ultra (Metal) Scaling — `Qwen4-35B-A3B-FTQ-10GiB-MTP`**

Workload: shared-prefix JSON generation (`enable_thinking=false`, `cache_prompt=true`, `response_format={"type":"json_object"}`). Rows with `max_tokens=512` show lower `json_ok` counts due to output-length truncation; the `draft-mtp` peak sweep used `max_tokens=768` (`100%` valid JSON).

| Configuration | `-np` | `-c` | KV | Speculative Decoding | Conc | `max_tok` | Slot tok/s | Aggregate tok/s | Valid JSON | RSS |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `np1_f16kv_nomtp` | 1 | 65,536 | `f16` | off | 1 | 512 | 87.6 | 85.6 | 0/1 | 12.0 GiB |
| `np1_q8kv_nomtp` | 1 | 65,536 | `q8_0` | off | 1 | 512 | 86.7 | 84.6 | 1/1 | 11.2 GiB |
| `np1_f16kv_mtp3` | 1 | 65,536 | `f16` | `draft-mtp (n=3)` | 1 | 512 | 85.8 | 83.7 | 1/1 | 13.0 GiB |
| `np1_f16kv_mtp5` | 1 | 65,536 | `f16` | `draft-mtp (n=5)` | 1 | 512 | 68.6 | 67.3 | 0/1 | 13.0 GiB |
| `np16_q8kv` | 16 | 65,536 | `q8_0` | off | 8 | 512 | 20.9 | 134.4 | 7/8 | 13.2 GiB |
| `np16_q8kv` | 16 | 65,536 | `q8_0` | off | 16 | 512 | 14.6 | 206.5 | 9/16 | 14.7 GiB |
| `np16_f16kv` | 16 | 65,536 | `f16` | off | 16 | 512 | 14.6 | 206.3 | 11/16 | 15.4 GiB |
| `np16_q8kv_w8a8` (`GGML_METAL_FTQ_W8A8=1`) | 16 | 65,536 | `q8_0` | off | 16 | 512 | 14.0 | 190.9 | 13/16 | 14.4 GiB |
| `np16_q8kv_mtp2` | 16 | 65,536 | `q8_0` | `draft-mtp (n=2)` | 16 | 768 | 18.0 | 212.7 | 16/16 | 15.8 GiB |
| `np16_q8kv_mtp3` | 16 | 65,536 | `q8_0` | `draft-mtp (n=3)` | 16 | 512 | 22.7 | 286.1 | 13/16 | 16.1 GiB |
| `np16_f16kv_mtp3` | 16 | 65,536 | `f16` | `draft-mtp (n=3)` | 16 | 768 | 22.1 | 258.0 | 16/16 | 16.8 GiB |
| `np16_q8kv_mtp5` | 16 | 65,536 | `q8_0` | `draft-mtp (n=5)` | 16 | 768 | 20.3 | 260.2 | 16/16 | 16.4 GiB |
| `np24_q8kv` | 24 | 98,304 | `q8_0` | off | 24 | 512 | 10.3 | 212.4 | 18/24 | 16.9 GiB |
| `np24_q8kv_mtp3` | 24 | 98,304 | `q8_0` | `draft-mtp (n=3)` | 24 | 768 | 17.5 | 344.3 | 24/24 | 18.9 GiB |
| **`np24_q8kv_mtp5`** | **24** | **98,304** | **`q8_0`** | **`draft-mtp (n=5)`** | **24** | **768** | **19.2** | **364.0** | **24/24** | **19.1 GiB** |

**Key tuning takeaways on Apple M5 Ultra (Metal):**
- **MTP helps FTQ at high concurrency, not just `M=1`:** With `draft-mtp`, FTQ jumps from `206.5` to `286.1 tok/s` (`+38.5%`) at `conc=16` (`n=3`) and from `212.4` to **`364.0 tok/s` (`+71.4%`)** at `conc=24` (`n=5`). In contrast, at `conc=1` on this short JSON task, `nomtp` (`87.6 tok/s`) and `mtp3` (`85.8 tok/s`) are effectively tied while `mtp5` drops to `68.6 tok/s`.
- **Prefer `q8_0` KV cache (`-ctk q8_0 -ctv q8_0`) for multi-slot serving:** It saves ~`0.7 GiB` RSS at `-np 16` with identical non-MTP throughput (`206.5` vs `206.3 tok/s`) and outperforms `f16` KV under `draft-mtp (n=3)` (`286.1` vs `258.0 tok/s`).
- **Keep `GGML_METAL_FTQ_W8A8` disabled by default for decode-bound serving:** On this workload `GGML_METAL_FTQ_W8A8=1` measured `190.9 tok/s` vs `206.5 tok/s` (`-7.6%`) at `conc=16`. Reserve W8A8 for prefill-heavy workloads after separate numerical verification.
- **Avoid two competing 35B instances on one host and omit `--mmproj` for text-only serving:** Consolidating onto a single tuned FTQ-10GiB instance with compact `-c` keeps memory at `19.1 GiB` RSS (full-context dual-instance setups easily exceed `100 GiB` RSS while competing for Metal bandwidth).

---

## Native Support for Irregular Tensor Shapes

**Why does a row of 1,152 weights matter?** Each row of Inkling-2-Mini’s `experts.w2` must contain a whole number of quantization blocks.

| Format | How one row splits | Native support |
| --- | --- | --- |
| FTQ · 16 columns per tile | 1,152 = 72 × 16 | All 57 rates fit |
| 13 of the 17 tested GGUF types · 256 weights per block | 1,152 = 4 × 256 **+ 128 left over** | Unsupported at this width |
| Q4_0, IQ4_NL, Q5_0, Q8_0 · 32 weights per block | 1,152 = 36 × 32 | All four fit |

For the 13 unsupported types, llama.cpp substitutes another type on this projection. This changes the storage cost. We exclude those substitutions from both quality and timing charts.

<details>
<summary>Which GGUF types require a fallback at K=1152?</summary>

<!-- irregular-table -->
| Requested GGUF type | Native at `K=1152` | llama.cpp fallback | Fallback bpw on this tensor |
| :--- | :--- | :--- | ---: |
| `IQ1_M`, `IQ1_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS` | Unsupported | `IQ4_NL` | 4.500 |
| `Q2_K`, `Q3_K` | Unsupported | `Q4_0` | 4.500 |
| `Q4_K` | Unsupported | `Q5_0` | 5.500 |
| `Q5_K` | Unsupported | `Q5_1` | 6.000 |
| `Q6_K` | Unsupported | `Q8_0` | 8.500 |
<!-- /irregular-table -->

</details>

---

## Quick Start

FTQ defaults to **32 refinement passes** during offline encoding. Use `refine_iters=2` with `ftq.encode` or `ftq.encode_torch` for the previous, faster two-pass setting. See [encoder options](docs/API.md#scale-and-fine-step-refinement) for C, C++ and Rust.

```bash
# 1. Build (presets: macos-arm64 | linux-x64 | linux-x64-cuda | windows-msvc-cuda)
# CUDA requires compute capability >= 5.3 (__hfma2) and defaults to -DFTQ_CUDA_LINEINFO=OFF
# for smaller binaries; pass -DFTQ_CUDA_LINEINFO=ON when profiling with Nsight Compute.
# On CUDA >= 12.8, pass -DFTQ_CUDA_COMPRESSION_MODE=size (default: speed) for ZSTD-compressed
# fatbinaries (smaller libs; requires an NVIDIA driver supporting CUDA 12.4+).
cmake --preset macos-arm64
cmake --build --preset macos-arm64 -j 4
./build/macos-arm64/ftq-cli info

# 2. Install Python runtime (+ optional PyTorch >= 2.10 Triton/MPS GPU encoder)
pip install ./bindings/python              # or: pip install "./bindings/python[torch]"
export FTQ_LIB_PATH=$PWD/build/macos-arm64/libftq.dylib
```

```python
import numpy as np, ftq

W = np.random.randn(128, 256).astype(np.float32)
t = ftq.encode(W, bpw=4.0, pool=ftq.ThreadPool(4))  # hadamard=True enables FWHT-128
y = t.gemv(np.random.randn(256).astype(np.float32))

# Container I/O via HuggingFace Safetensors v1 (zero-copy mmap reader)
w = ftq.SafetensorsWriter(); w.add_tensor("proj.weight", t); w.write("model.safetensors")
with ftq.open_reader("model.safetensors") as r:
    t2 = r.get_tensor("proj.weight")
```

<details>
<summary>Linux / Windows build presets, C++17 & Rust examples</summary>

- **Linux CPU / CUDA**: `cmake --preset linux-x64-cuda && cmake --build --preset linux-x64-cuda -j 4 && ctest --preset linux-x64-cuda`
- **Windows MSVC + CUDA**: `cmake --preset windows-msvc-cuda && cmake --build --preset windows-msvc-cuda -j 4`
- **C11 / C++17 & Rust**: see [docs/API.md](docs/API.md) and [`bindings/rust`](bindings/rust/Cargo.toml).
- **Security note**: when loading untrusted custom-quantized `3.0–5.375 bpw` blobs, configure with `-DFTQ_VERIFY_I8_OVERFLOW=ON` (see [docs/FORMAT.md](docs/FORMAT.md)).

</details>

---

## Platform & Integration Matrix

| Backend / Binding | Key Capabilities | Status |
| :--- | :--- | :--- |
| **CPU** (ARM64 NEON, x86 AVX2 / AVX-512) | Encode (`FAST`/`BALANCED`/`EXACT`), F32/F16 GEMV/GEMM, runtime ISA dispatch | Production |
| **Apple Metal** (`macOS arm64` / M-series) | Decode GEMV, Prefill GEMM (`F16` + M5 `W8A8`), MoE grouped GEMM, zero-copy buffer | Production |
| **NVIDIA CUDA** (Ampere / Ada / Blackwell `sm_120`) | Decode GEMV, Prefill (`F16` + `W8A8` Tensor Core), MoE + fused epilogues (`bias`, GLU) | Production |
| **Python / PyTorch & Rust** | NumPy + Safetensors I/O, PyTorch Triton/MPS GPU encoder + `FTQLinear`, Rust crate | Production |
| **Inference Engine Integrations** | Full GGUF type (`202`) + fused graphs in `llama.cpp` ([`ftq` branch](https://github.com/lifeiteng/llama.cpp/tree/ftq)); zero-copy C/CUDA/Metal device APIs ready for vLLM, SGLang, TensorRT-LLM, MLX, Candle | `llama.cpp` verified; C APIs for external engines |

---

## Documentation

- [benchmarks/README.md](benchmarks/README.md) — Benchmark methodology, metric formulas, raw results ([`benchmarks/results/`](benchmarks/results/)), and reproduction scripts.
- [docs/FORMAT.md](docs/FORMAT.md) — Bit-exact `.ftq` wire layout, tail-biting ring, plane-major fine bits, FWHT-128, and Safetensors v1 schema.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware co-design and multi-language architecture overview.
- [docs/API.md](docs/API.md) — C11, C++17, Metal, CUDA, Python, and Rust API reference.
- [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md).

## License

Dual-licensed under **GNU AGPL-3.0-only** (with [NOTICE](NOTICE)) or a **Commercial License**. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).
