# FTQ Architecture & Language Design

## 1. Language Choice: C11 Public ABI + C++17 Restricted-Subset Core + Zero-Copy Bindings

A key design question for a cross-platform quantization library is whether to write the core in **C**, **C++**, or **Rust**. FTQ adopts a layered architecture designed to expose a single native C/GPU runtime with thin bindings across languages:

| Layer | Implementation Language | Rationale |
|---|---|---|
| **Public ABI (`include/ftq/ftq_format.h`, `ftq.h`)** | Pure **C11** (`extern "C"`, fixed POD structs, `struct_size` + `abi_version`) | Universal FFI target across C, C++, Rust, Python, Go, Swift, Zig, llama.cpp, PyTorch, and TensorRT-LLM with zero name mangling and stable ABI (`FTQ_ABI_VERSION = 1` over `"FTQ1"` wire format). |
| **Core Engine (`src/core/`)** | **C++17** restricted subset (`-fno-exceptions -fno-rtti`) | Enables compile-time template specialization and clean RAII internals with C-equivalent binary footprint and zero runtime overhead. |
| **CPU SIMD (`src/simd/`)** | Per-ISA C++17 translation units (**NEON**, **AVX2+FMA**, **AVX-512**) | Separate compilation units prevent COMDAT ISA instruction bleed; runtime CPUID/feature dispatch selects the fastest kernel safely on every host. |
| **GPU Backends (`src/metal/`, `src/cuda/`, `src/vulkan/`, `src/webgpu/`)** | **Objective-C++ / MSL**, **CUDA C++17**, **Vulkan / SPIR-V**, & **WebGPU / WGSL** | Unified runtime dispatch (`ftq_ctx`, stateless `ftq_cmd`, `ftq_buf`) with direct native access to Metal simdgroup shuffles, CUDA `__hfma2` / `__shfl_sync`, Vulkan subgroups, and zero-copy device buffers. |
| **High-Level Wrappers** | **C++17 (`ftq.hpp`)**, **Python (`ctypes` + NumPy)**, **Rust (`ftq-sys` + safe `ftq`)** | Zero-copy views over caller-owned buffers and `.ftq` blobs; Python releases the GIL automatically around all C calls. |

Why not pure Rust for the core? Both **CUDA** (`nvcc`) and **Apple Metal** (`Objective-C++`) are native C/C++ ecosystems, and major inference engines (`llama.cpp`, `ccv`, `vLLM`/`PyTorch`, `TensorRT-LLM`) link directly against C/C++ static/shared libraries. Writing the core in C11/C++17 with thin idiomatic Rust (`ftq-sys` + `ftq`) and Python bindings gives **100% native speed in every ecosystem** from a single source of truth.

### Metal library loading on macOS

With Python 3.8+ and the Xcode Metal compiler available at configure time, CMake builds and embeds the supported shader libraries in `libftq_metal`. The configure log lists each supported MSL version. Core and epilogue kernels have separate safe/precise and fast variants. Tensor and FP4 libraries require MSL 4.0 and 4.1 respectively. No external shader files are required.

The build reads the same raw MSL literals used by the runtime compiler. Keep the extraction in `cmake/backends/metal_library.py` in sync when changing their layout. Builds without the tools and devices that reject an embedded library use the original runtime compiler for that library.

Native arm64 macOS builds also run `ftq_archive_builder` on the build GPU when available. It harvests the context pipelines and common uniform FTQ4 specializations (1024-entry LUT, 768 and 3072 columns) into an `MTLBinaryArchive`. The default development build embeds only the native slice. Keep the descriptor list in `cmake/backends/metal_archive.mm` aligned with the runtime when adding kernels. Headless builds and cross-compilation retain the portable libraries.

For macOS distribution, `-DFTQ_METAL_UNIVERSAL=ON` requires an arm64 Mac with a GPU and a Metal toolchain supporting all targets through macOS 27. The builder exports the shared pipeline plan, preserves the matching native slice and uses `metal-tt` for portable core and epilogue pipelines on the other architectures. Tensor specializations unsupported by offline translation use normal pipeline creation. `metal-lipo` assembles a separate fat archive for each OS generation. The macOS 27 archive is `ftq-msl/universal.metallib`, alongside `universal-{14,15,26}.metallib`. They cover 3, 5, 7 and 8 architectures in chronological order. macOS 15 and 26 on the same M4 can both open a binary yet require different pipeline records. The linked binary contains separately compressed slices, so only one matching OS/GPU slice is inflated. Run `tests/metal/check_universal.py` with the archive and the final linked product to detect missing or stale data. This verifies packaging. Runtime hit counts still depend on the driver and workload.

#### Importing a verified native slice

Some drivers accept an offline archive but miss all specialized functions, including functions specialized with an empty constant set. A device harvest can cover these and the optional tensor pipelines. The harvest needs the exact release IR. It does not require the model. On the target Mac, use the same revision of `cmake/backends/metal_archive.mm` and the release build’s `core_safe`, `core_fast`, `ep_fast`, `tensor_safe` and `ep_tensor_safe` metallibs. In an isolated directory containing those files, run the following from the FTQ checkout with `IR` set to the absolute directory.

```sh
set -e
xcrun clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation cmake/backends/metal_archive.mm -o "$IR/harvest"
arch=$("$IR/harvest" "$IR" --universal)
os=$(sw_vers -productVersion | cut -d. -f1)
xcrun metal-lipo "$IR/device.bin" -thin "$arch" -output "$IR/$os-$arch.bin"
shasum -a 256 "$IR/$os-$arch.bin"
PYTHONPATH=cmake/backends python3 -c 'import sys,pathlib,metal_universal as m; print(m.input_digest(pathlib.Path(sys.argv[1])))' "$IR"
```

Configure with `-DFTQ_METAL_UNIVERSAL=ON -DFTQ_METAL_NATIVE_MANIFEST=/absolute/path/manifest.json`. This JSON array contains one object per validated slice, e.g. `[{"os":15,"arch":"applegpu_g16g","inputs":"<input_digest>","sha256":"<slice digest>"}]`. Keep the corresponding `15-applegpu_g16g.bin` beside it. Use trusted artifacts and compare hashes after transfer. An explicit manifest fails closed on stale IR, an incompatible harvesting plan, a missing or corrupt file, or an unexpected architecture. Other targets retain the normal compilation path. Pass the same manifest to `check_universal.py` via `--native-manifest` to verify the actual embedded slices. Verify strict hit counts and outputs on the target OS before claiming coverage.

On matching GPU architectures, the default path opens the embedded archive once through a private temporary file and immediately unlinks it. Metal checks each specialized function for a binary match. An unreadable archive, an incompatible GPU or an uncovered specialization falls back to normal pipeline creation. No device archive is rebuilt on a default inference request. `FTQ_METAL_CACHE=0` disables archive use and `FTQ_METAL_CACHE=1` explicitly selects the separate writable cache. `FTQ_METAL_CACHE_LOG=1` reports archive hits and misses. For embedded archives, sum all flush intervals and check that additions stay at zero.

---

## 2. Core Algorithmic & Hardware Co-Design

1. **Unified Split-Trellis (1.000 – 8.000 bpw @ 0.125 step)**:
   - Low bitrates (`1.000–2.875 bpw`) use a pure 16-bit state (65,536 states) tail-biting trellis.
   - Mid-to-high bitrates (`3.000–8.000 bpw`) pair a fixed fast coarse trellis (`nc = 32` for all integer rates `3..8 bpw`) with `1..6` plane-major fine bits.
   - Two-pass tail-biting Viterbi encoder with exact predecessor-group minima over 65,536 states per step with alternating closed-form `(scale, fine_delta)` refinement, plus optional diagonal importance / block-LDLQ curvature weighting and beam-2048 / beam-512 fast presets.
2. **Single-Load Folded `half2` Emitter & Four Symmetric Versioned Codebooks**:
   - One 32-bit multiply (`0x61C88647u`), one 32-bit `half2` LUT read (from shared/threadgroup memory), and one sign XOR (`^ (h & 0x80008000u)`) decode two weights simultaneously.
   - Four symmetric built-in Gaussian pair tables explicitly versioned by `(lut_id, lut_version)`: `FTQ_LUT_INT8_1024` (default `< 5.500 bpw`, 2 KB) & `FTQ_LUT_INT8_512` (1 KB) with exact dyadic $2^{-6}$ integer magnitudes for exact INT8 grid `dequant_i8` (with default saturation, per-row `absmax / 127` for off-grid rows, and the same fallback on overflow when `FTQ_VERIFY_I8_OVERFLOW=ON`) + zero-overhead `half2` decode; `FTQ_LUT_FP16_1024` (default `>= 5.500 bpw`, 4 KB) & `FTQ_LUT_FP16_512` (2 KB) for high-precision `5.5–8.0 bpw` or FP16/BF16 prefill (with raw C `fmt.rate_q3 >= 44` custom-INT8 callers setting `fmt.lut_kind` explicitly).
   - Supports per-tensor custom empirical or externally learned LUTs (`FTQ_FLAG_CUSTOM_LUT`, `lut_id = 0`) for unrotated heavy-tail weight distributions.
3. **Zero-I2F High-Occupancy GPU Kernels**:
   - **Coalesced 16-lane row-per-lane mapping**: 16 consecutive lanes decode the 16 rows of one tile in lockstep; row `r` obtains row `(r - 1) & 15`'s coarse word via 1-cycle warp shuffle (`simd_shuffle` / `__shfl_sync`) with zero redundant global memory reads.
   - **Half2 fused coarse + fine dot**: fine sub-planes decompose algebraically via tiny shared-memory `half4`/`half2` LUTs (`f1[16]` 128 B, `f2[16]` 64 B, `f4[256]` 1 KB), eliminating scalar int-to-float conversions and bit-merging.
   - **On-GPU warp-shuffle FWHT-128**: 32 lanes × 4 floats/lane, 5 XOR shuffle stages + 2 register butterfly stages, zero shared memory.
4. **Caller-Owned Scratch & Stateless Command Dispatch**:
   - Unified compute verbs (`ftq_linear`, `ftq_moe_routed`, `ftq_moe_grouped`, `ftq_get_rows`, `ftq_decode`, `ftq_fwht128`, `ftq_quantize_act`) accept a stateless per-call `ftq_cmd` carrying the backend stream/encoder, caller-owned scratch slice (sized cold via `ftq_op_check`), and pluggable CPU `parallel_for` callback (or built-in `ftq_pool`). Host offline encoding (`ftq_encode_f32`) uses `ftq_exec` + `ftq_workspace_size`.
5. **PyTorch + Triton / MPS Offline Encoder (`bindings/python/ftq/torch_encode.py`)**:
   - Offline model quantization runs directly on GPU in PyTorch `>=2.10` (with fused Triton kernels on CUDA and vectorized PyTorch fallback on Apple Silicon MPS), natively consuming `FP32`, `BF16`, `FP16`, block-scaled `FP8`, `MXFP4`, and `NVFP4` tensors and emitting bit-exact `FTQ1` blobs consumed directly by the C/Metal/CUDA runtime.
