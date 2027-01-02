# AGENTS.md — FTQ

FTQ is a trellis-coded weight quantization library (1.000–8.000 bpw in 0.125 steps) with a C11 core,
CPU SIMD (NEON / AVX2 / AVX-512), Apple Metal, NVIDIA CUDA, and Vulkan backends. This file lists invariants
and footguns that are not obvious from the code. Format and API details live in `docs/`.

## Repo map
- `include/ftq/` — public C11 ABI: `ftq.h` (core), `ftq_format.h`, `ftq_cuda.h`, `ftq_metal.h`, `ftq_vulkan.h`, `ftq_webgpu.h`.
- `src/core/` — encoder/decoder, rate tables, FWHT, thread pool. `src/simd/{neon,avx2,avx512}/` — per-ISA TUs.
- `src/metal/` — Objective-C++ host code with embedded MSL. `src/cuda/` — CUDA C++17 kernels (`ftq_cuda_internal.cuh` holds shared device helpers). `src/vulkan/` — Vulkan compute backend.
- `tests/{cpu,cuda,metal,vulkan,common}/`, `tests/test_metal_interop.mm`, `tests/test_ftq.cpp`, `tests/check_llama_parity.py` — CTest suites and downstream parity gate.
- `bindings/python/`, `bindings/rust/` — FFI consumers of the public ABI.
- `benchmarks/` — GGUF comparison harness, blob prep, chart generation. `tools/ftq_cli.cpp` — CLI.
- `docs/ARCHITECTURE.md`, `docs/API.md`, `docs/FORMAT.md` — design, API, and on-disk format references.

## Build & test
Dev presets use Ninja + ccache, `FTQ_BUILD_STATIC=OFF`, and 4 jobs. Full-test presets bind to the dev build dirs.

```bash
# macOS (Metal)
cmake --preset macos-arm64-dev && cmake --build --preset macos-arm64-dev
ctest --preset macos-arm64-smoke      # cpu_codec + Metal section 15f; inner-loop only
ctest --preset macos-arm64-full       # required before committing kernel changes

# Linux (CUDA, sm_120 only: CMAKE_CUDA_ARCHITECTURES=120-real)
cmake --preset linux-x64-cuda-dev && cmake --build --preset linux-x64-cuda-dev
ctest --preset linux-x64-cuda-smoke   # cpu_codec + cuda_core
ctest --preset linux-x64-cuda-full
```

- Other GPUs (e.g. `sm_89`): use the multi-arch release preset (`linux-x64-cuda`), then `ctest --test-dir build/linux-x64-cuda -L '^full$'`. A `120-real` binary does not run on `sm_89`, and vice versa.
- For M3–M5 macOS distribution, configure a native arm64 build with `-DFTQ_ENABLE_METAL=ON -DFTQ_METAL_UNIVERSAL=ON`. Require all 23 OS/GPU combinations across the eight GPU architectures and run `python3 tests/metal/check_universal.py <build>/ftq-msl/universal.metallib <linked-product>`. Keep offline constants aligned with native harvesting and check actual pipeline hits on available devices.
- For harvested foreign GPU slices, use the exact release IR and the manifest workflow in `docs/ARCHITECTURE.md`. Verify the linked product with `--native-manifest`. Confirm strict hits on hardware without redirecting the archive URL.
- Before a full run, unset `FTQ_METAL_SECTION` and `FTQ_ALLOW_NO_GPU`. CI sets `FTQ_ALLOW_NO_GPU=1`, so a green CI run is **not** GPU coverage. Never report GPU tests as passing when they were skipped.
- Install: build the default `all` target, then `cmake --install <build-dir> --prefix <stage>`. Release presets default `FTQ_BUILD_STATIC=ON`, so building only the GPU and CLI targets leaves `ftq_static` missing at install time.

## Public ABI (`include/ftq/*.h`)
- C11 headers consumed through FFI (Python, Rust, llama.cpp). Status codes, flags, GLU ops, and capability probes (`FTQ_HAS_*`) are `#define` constants on `int32_t` / `uint32_t` fields, not C enums. Keep them that way.
- Never renumber or repurpose a constant, reorder or resize a struct (`ftq_*_desc` layouts are size-checked via `struct_size`), or rename or remove an exported function such as `ftq_cuda_gemm_i8_device`. Renames break binary compatibility even when layouts are unchanged. After any header change, check `bindings/python`, `bindings/rust`, and downstream link targets.
- Unknown or inapplicable flag bits must return `FTQ_ERROR_UNSUPPORTED`. Non-zero descriptor tail bytes are rejected.
- Symbols are hidden by default (`*_VISIBILITY_PRESET hidden`). Keep internal ObjC classes (e.g. `FTQEpilogueState`) and C++ helpers hidden, so `libftq_metal` / `libftq_cuda` never re-export core `ftq_*` symbols.
- Every public `FTQ_OP_*`, `FTQ_GLU_*`, `FTQ_PREC_*`, `FTQ_MOE_OUT_*`, `FTQ_FLAG_*`, and `FTQ_API` / `FTQ_{CUDA,METAL,VULKAN}_API` symbol must be classified in `tests/check_llama_parity.py` (`REQUIRED_IN_BACKENDS` or `EXEMPT_SYMBOLS` with a concise rationale).
- When adding or changing an inference op, GLU activation, precision contract, layout flag, or MoE/epilogue feature, wire all applicable `../llama.cpp` backends (**CPU, Metal, CUDA, Vulkan**) and enforce parity in `llama.cpp/tests/test-ftq.cpp` (no silent GPU `[SKIP]` or `fused=0`). Run `python3 tests/check_llama_parity.py` and `python3 tests/check_llama_parity.py ../llama.cpp` before committing.

## Rate ladder & test-matrix coverage
- Valid rates are `rate_q3 = 8..64`, decomposed by `ftq_rate_info()`. `nc` is even, from 16 to 46:
  - `rate_q3 < 24`: `fine_bits = 0`, `nc = 16..46` (only regime where `nc < 32` occurs).
  - `rate_q3 >= 24`: `fine_bits = 1..6`, `nc = 32..46`; `fine_bits = 6` exists only at `nc = 32` (8.000 bpw).
  Do not test impossible `(nc, fine_bits)` pairs; sweep `rate_q3` instead.
- Rate-dependent kernel changes must cover every `fine_bits` bucket `0..6`, both `nc == 32` and `nc != 32` (below and above 32), static and `FTQ_FLAG_VAR_RATE`, rotation off / `FTQ_FLAG_ROT_IN_128` / `FTQ_FLAG_ROT_OUT_128` / `FTQ_FLAG_ROT_BOTH_128`, dense (`M = 1`, small batch, large prefill), and MoE (`T = 1`, `T > 1`, `id < 0` slots, plain output vs. fused GLU + bias epilogue).
- When adding a specialization tag (e.g. Metal `kEpFbFactored` / `kEpFbFactored1`), audit every dense and MoE dispatch site: `sum_x` terms, signed 1-bit fine planes, and the non-factored fallback must not drop fine terms.

## Numerical invariants
- **CUDA builds with `--use_fast_math` (FTZ).** The INT8 dequant row cache encodes three states in `inv` bits: exact `-1.0f` means the grid path; sign bit set with a non-zero magnitude means a tiny-amax sentinel whose magnitude is the (possibly subnormal) amax; `>= 0` means the absmax reciprocal. Create and decode the sentinel only through integer bit tests and the PTX bit helpers (`make_neg_bits_ieee`, `make_abs_bits_ieee`, `max_f32_abs_bits`). Ordinary float compares, `fabsf`, or negation flush it to zero. Tiny-amax scale math goes through `f64` (`sym_i8_scale_from_amax`). Keep tie-break and rounding aligned across CPU, Metal, and CUDA.
- **INT8 overflow has two build modes; test both.** With `FTQ_VERIFY_I8_OVERFLOW=OFF` (default), grid rows saturate to `[-127, 127]` (`sat127`). With `ON`, the payload is scanned at load and overflowing rows fall back to per-row absmax requantization. `FTQ_GEMM_STRICT_INT8` forbids dequant/requant fallbacks but does not enable the scan.
- **FP16 eligibility is a safety decision, not a speed decision.** FP16 activation or accumulation paths must prove headroom below 65504 (see `fp16_mma_safe` / `f16_acc_safe`) and otherwise fall back to F32 or per-row power-of-two scaling. Tests must cover very large and very small `fine_delta`, mixed scales, and accumulation overflow.
- **Metal half tile decode**: keep `fma(half2(u) - h_bias, h_delta, v_packed)`. Folding `h_bias` into `v_packed` breaks full-suite tolerances.
- **Metal activations**: the epilogue library compiles with `MTLMathModeSafe` + precise functions where available and logs any fallback. Keep `precise::exp` / `precise::tanh` inside GLU activations. `ep_erf` is a polynomial approximation, so do not expect bit-equality with CPU or CUDA; compare against suite tolerances.
- **GLU parameters**: `glu_alpha` / `glu_limit == 0.0f` select defaults (`1.702` / `7.0` for `FTQ_GLU_SWIGLU_OAI` and `FTQ_GLU_SWIGLU_CLAMP`). `FTQ_GLU_SITU` requires finite `alpha > 0` and `limit >= 0`. Validate before launch.
- **Untrusted blobs**: parse headers with `ftq_blob_parse_header_bounded`. Check every batch, stride, and allocation size computation for overflow. MoE missing slots are zeroed by default; `FTQ_MOE_SKIP_MISSING` leaves `y` untouched.

## Dispatch & lifetime contracts
- MoE packed-GLU prefill eligibility has exactly one predicate (`moe_table_is_packed_glu_prefill_eligible`), shared by the public query and the dispatcher: `sm >= 80`, no `FTQ_FLAG_ROT_OUT_128`, all slots W8A8-eligible, `rows % 32 == 0`, `k_pad32 <= kMaxMoEW8A8KPad32`. Never duplicate or diverge from it.
- Enable low-precision tensor paths (e.g. Metal 4 INT8 `matmul2d`) only on shapes where hardware measurements show both accuracy within tolerance and a latency win over the FP16 path.
- CUDA borrowed pointers (`ftq_cuda_tensor_from_device_ptrs` / `ftq_cuda_tensor_from_device_blob`) must stay alive and immutable until consumer streams finish and the tensor is destroyed. Producer streams must complete before the wrap call.
- Metal async `ftq_metal_encode_*` APIs never commit or wait on the caller's command buffer. That buffer must retain references (not `commandBufferWithUnretainedReferences`). Concurrent encoders keep `memoryBarrierWithResources` between internal stages.

## Backend code style
- CUDA C++17 / MSL: express specialization with templates, `constexpr`, and `inline` helpers, not `#define` generators. If a local macro is unavoidable, `#undef` it right after use.

## Build hygiene & downstream
- Never commit machine-specific absolute paths, usernames, or private hostnames in CMake, presets, scripts, or docs. Derive paths from `${sourceDir}`, `${CMAKE_CURRENT_SOURCE_DIR}`, `find_program()`, or `Path(__file__).resolve()`. Keep `CMakeUserPresets.json` and ccache storage settings local.
- `cmake/FTQCompilerCache.cmake` sets compiler launchers and automatically skips if global `RULE_LAUNCH_COMPILE` is already set. When integrating with a parent project using compiler-launcher presets (e.g. llama.cpp), disable the parent's global wrapper (`GGML_CCACHE=OFF`).
- Downstream package mode (llama.cpp `GGML_FTQ_USE_PACKAGE=ON`, if supported by your llama.cpp revision): install a full FTQ build, link `ftq::ftq` alongside `ftq::ftq_metal` / `ftq::ftq_cuda`, and verify a single `libftq` in `otool -L` / `ldd`.

## Benchmarks & reporting
- Multi-GPU: set `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id>`. For M=1 decode, use an idle machine and `--iters 10..20` (min).
- `F-Err%` in `bench_vs_gguf` reflects decode only, at 2 decimals. Prefill accuracy (W8A8, FP16, fused MoE) needs separate numerical validation. Never publish speedups without matching accuracy.
- For performance changes, define the numerical reference and tolerances before tuning. Compare baseline and candidate on identical weights, inputs, precision and settings. Check finite outputs and per-case error against the reference, including fused outputs. Record the worst case and any fallback. A claim covering all fixed rates requires results for all 57 rates per claimed LUT and path.
- For M5 Ultra rotated dense decode, run `FTQ_METAL_SECTION=decode-rates build/macos-arm64-dev/test_ftq_metal` with `FTQ_ALLOW_NO_GPU` unset. Require the coverage summary for 342 projections and 114 fused SwiGLU cases. Run the full suite separately with both variables unset.
- For bit-exact Metal decode changes, save the two complete `decode-rates` logs on the same device, using the same test executable with each backend library. Check the loaded library paths and run `python3 tests/metal/compare_decode.py baseline.log candidate.log`. Batch parity alone can miss a change shared by both dispatches.
- For whole-model speed claims, also compare teacher-forced logits (relative L2, top-1 agreement and KL), perplexity and a fixed task sample on the same evaluation set. Report sample counts, changed answers and regressions per model and rate. Check prefill and single-token decode separately when both are affected. Investigate regressions before accepting an optimization. Distinguish weight reconstruction error, numerical parity and task quality.
- `prep_exact_gpu.py` cache keys hash the script and Python module but not the native `libftq`. Pass `--force` after encoder changes.
- Keep raw results, `generate_charts.py`, `docs/assets/*.svg`, and README tables in sync. Show `< 1.0x` results and call out outliers instead of folding them into a geomean.

## Git
- English commit messages. Never discard others' uncommitted work (`git stash` / `reset --hard` / `clean` / `checkout --`). Never push without explicit maintainer approval.

## Inference work and cache lifetime

- Validate untrusted blobs, layout, scales and LUTs at load or bind. Reuse an immutable bound weight for its owner’s lifetime. Borrowed mutable views must still check the accessed data on every call. Never cache by address alone or skip validation to reduce counters.
- Keep context creation, full scans, LUT expansion, binds, MoE table construction and weight transfers out of resident execution. Count work at the primitive that actually performs it, including fallback paths. Exclude changing inputs and output transfers from weight counters.
- For new operators, backends or bindings, add a cold positive control, numeric checks and 100 warm repetitions. Vary row IDs and table size at fixed request size, and expert count at fixed top-k. Test writes, destruction, address reuse and bounded eviction where applicable. Keep malformed-input tests.
- Reproduce regressions before changing code. Use an isolated test build with `-DFTQ_TEST_COUNTERS=ON -DFTQ_BUILD_TESTS=ON`. Run `python3 tests/check_hot_paths.py`, `python3 tests/check_llama_parity.py`, `test_ftq_work`, the affected backend suite and binding checks in `.github/workflows/ftq-work.yml`. The injected revalidation must fail for the expected reason. Keep counters off in release builds and out of the public ABI.
- For shared changes also run `python3 tests/check_llama_parity.py ../llama.cpp` and the llama.cpp fork’s `test-ftq-work` and `test-ftq` against this checkout. Report hardware skips explicitly. Measure throughput separately on matching hardware, model and settings.
- `CLAUDE.md` is a symlink to `AGENTS.md`; maintain instructions only in `AGENTS.md`.
