# FTQ vs GGUF Benchmarks

Concise benchmark suite comparing FTQ against GGUF quantization formats at their measured effective bpw across full core-layer forward-pass graphs for **Qwen4-35B-A3B (`qwen4`)** and **Inkling-2-Mini (`inkling2-mini`)** on `ggml-cuda` and Apple `ggml-metal`:

## Metric Definitions

- **Weight NMSE** is the sum of squared reconstruction errors divided by the sum of squared reference weights, weighted by the schedule. The chart converts the logged weight SQNR to `NMSE = 10^(-SQNR/10)` and plots the ratio on a logarithmic scale.
- **Layer Output Error (`G-Err%` / `F-Err%`)**: `M=1` relative $L_2$ error (%) of the quantized core layer graph against the identical `F32` layer graph on GPU ($\|\hat{y} - y\|_2 / \|y\|_2 \times 100\%$).
- **Schedule-scaled core-layer latency (`GGUF Decode` / `FTQ Decode` / `GGUF Prefill` / `FTQ Prefill`)**: synthetic graph time in milliseconds (`ms`), min of `--iters` runs after flushing `--cold-mb` of GPU cache, scaled by the active layer schedule (`30x` DeltaNet+MoE + `10x` Full-Attention+MoE for Qwen4-35B-A3B; `48x` layer visits for Inkling-2-Mini with looped layers `6..17`).

## Recorded Baseline Snapshot (README Charts)

**Eligibility.** Only native GGUF types are measured. A type must fit every projection without substitution. All 17 types fit Qwen4. Inkling accepts four (`Q4_0`, `IQ4_NL`, `Q5_0`, `Q8_0`). The 13 FTQ rates are measured independently on both models. Archived timing logs have paired columns. The chart reader retains the independent FTQ measurements, discards substituted GGUF values and ignores archived ratios and aggregates.

**Rate coverage.** The top row shows the 57 nominal FTQ payload rates from `ftq-cli info`. The other rows show measured effective bpw for the 17 native GGUF types on Qwen4. Types sharing a cost within a row share a marker.

**Quality and compression.** The README plots real BF16 weights from **Qwen4-35B-A3B** ([snapshot](results/quality32_real_qwen4.txt)), comparing 13 FTQ rates across **4 FWHT-128 rotation modes** (`no rot`, `rot_out`, `rot_in`, `rot_in+out`) against all 17 native GGUF types at their measured effective bpw (including quantization metadata and rotation sign bits). The stratified 21-tensor sample (`74,448,896` actual weights) covers the L19 Full-Attention and L20 DeltaNet/Shared dense projections (`at19_o` shares shape `(2048, 4096)` with `dn20_out`, which carries multiplier `40`) plus 6 routed MoE expert pairs across layers `0`, `20`, and `39` (experts `0` and `128`). Two panels share the same log-NMSE scale: **Full model** (`33,617,346,560` schedule-weighted elements, `95.8%` MoE experts) and **Dense projections** (`1,405,091,840` elements). Both FTQ (32 refinement passes) and GGUF (uniform imatrix for types requiring one) are evaluated in FP64 against the original BF16-cast-to-F32 weights via [bench_real_qwen4_quality.py](bench_real_qwen4_quality.py). The earlier synthetic Gaussian snapshots ([Qwen4 on RTX 4090](results/quality32_4090_qwen4.txt) and [Inkling on RTX 4090](results/quality32_4090_inkling2.txt)) are retained for historical reference.

**Inference performance (2 refinement passes).** The charts report milliseconds for each format at its effective bpw. Each link opens the raw measurements used for that column.

| Run | Qwen4 | Inkling |
| --- | --- | --- |
| RTX 4090 | [Log](results/cuda_4090_qwen4.txt) | [Log](results/cuda_4090_inkling2.txt) |
| M5 Ultra run 1 | [Log](results/metal_m5ultra_qwen4.txt) | [Log](results/metal_m5ultra_inkling2.txt) |
| M5 Ultra run 2 | [Log](results/metal_m5ultra_repeat_qwen4.txt) | [Log](results/metal_m5ultra_repeat_inkling2.txt) |
| RTX PRO 6000 | [Log](results/cuda_pro6000_qwen4.txt) | [Log](results/cuda_pro6000_inkling2.txt) |

**Timing setup.** Both NVIDIA devices use FTQ `5a2598e` with llama.cpp `4e8364014`. M5 Ultra uses FTQ `66882c3` with llama.cpp `e37a0d101`. Each run uses one process, four host threads and the original two-pass GPU-EXACT Gaussian blobs with Hadamard disabled. The tables show minimum latency over 20 iterations with a 256 MiB target for the active weight set. The harness limits weight copies to 16 for decode and 3 for prefill, subject to available memory. CUDA uses `GGML_CUDA_FTQ_W8A8=1`. Both Metal runs are shown to expose timing variation.

**Metal prefill.** The FP16 tensor kernels now keep fixed rates constant across the tail-row check. A separate four-pair check swapped only the Metal library between FTQ `c11d825` and `66882c3`. At 5.5 bpw and M=512, the median paired change in minimum latency over 100 iterations was −11.1% for Qwen4 and −6.3% for Inkling. All four pairs improved on both models. The 20-iteration pairs varied in both directions. At M=1 the 100-iteration changes were +0.01% and +1.32%. A separate readback matched the previous Metal output byte for byte for all 13 rates and both batch sizes on both models.

**Metal variability.** The two complete 20-iteration runs retain all outliers, including Qwen4 at 2.25 bpw (4.07 and 7.94 ms decode) and Inkling at 8 bpw (10.85 and 14.61 ms). Independent 100-iteration checks measured 3.98 and 9.62 ms respectively. Latency also varied across consecutive 20-iteration windows in a single process. The longer checks do not replace table entries.

**Qwen4 prefill outlier.** Native GGUF IQ1_M takes 335.6 ms on RTX 4090 and 415.1 ms on RTX PRO 6000. In a separate RTX 4090 trace, IQ1_M repeatedly dequantized expert weights to FP16 and launched small GEMMs. IQ1_S used the quantized matrix kernel. The CUDA backend at this revision has no IQ1_M case in its grouped MMQ dispatch. Both measurements remain in the table. Profiling runs are excluded from the timings.

These synthetic workloads use M=1 and M=512. The earlier logs used different builds of both libraries. Timing differences across snapshots cannot isolate a kernel change.

**Accuracy scope.** The reported M=1 error is measured against the F32 reference for the DeltaNet block on Qwen4 and the loop block on Inkling. Qwen4 latency also includes attention blocks. No matching M=512 error was recorded, so prefill timings alone cannot establish a quality-matched speedup.

Regenerate both themes and refresh the quality figures in the main README.

```bash
python3 benchmarks/generate_charts.py --results-dir benchmarks/results --out-dir docs/assets --update-readme README.md
```

## Reproduce the Metal server table

Use a Release build of llama.cpp `e37a0d101` with FTQ `66882c3` on the M5 Ultra. The model directory must contain `Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf` and `ngram-Qwen4-35B-A3B-IQ4_NL.gguf`. No vision projector is loaded. Start from the FTQ checkout with a fresh output directory.

```sh
python3 -B benchmarks/bench_server.py /path/to/llama-server /path/to/models /path/to/new-run
```

The [client](bench_server.py) starts a fresh local server per batch, checks readiness, warms it with one 16-token request and releases the concurrent requests together. The shared prefix asks for six inventory rows in JSON. Each request uses different quantities, greedy decoding, seed 42, `cache_prompt=true`, `enable_thinking=false`, JSON object mode and a 768-token cap. The run uses 12 decode threads and 16 batch threads. Each case has one batch, with a second pass in reverse order at 24 slots.

The [recorded data](results/server_m5ultra.jsonl) contain the request counters, individual timings, batch wall time and post-batch RSS. Slot throughput is the median of server-reported generation rates. Aggregate throughput divides total completion tokens by client wall time including prompt evaluation, scheduling and HTTP overhead. JSON validity checks only that the returned content parses as an object. It does not grade the inventory decisions. The previous table used different output caps and its exact prompts were unavailable, so cross-snapshot changes cannot isolate the kernel update.

## Build

CUDA (Linux):
```bash
cmake -S benchmarks -B benchmarks/build -DCMAKE_BUILD_TYPE=Release \
  -DFTQ_BUILD_DIR=./build \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_BUILD_DIR=../llama.cpp/build-ftq

cmake --build benchmarks/build -j 8
```

Apple Metal (macOS arm64):
```bash
cmake -S benchmarks -B benchmarks/build -DCMAKE_BUILD_TYPE=Release \
  -DFTQ_BENCH_BACKEND=METAL \
  -DFTQ_BUILD_DIR=./build/macos-arm64 \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_BUILD_DIR=../llama.cpp/build

cmake --build benchmarks/build -j 4
```

## Quick Standalone Run (CPU-encoded)

```bash
# CUDA:
./benchmarks/build/bench_vs_gguf --gpu 0 --model all --prefill 128 --cold-mb 128 --iters 2

# Apple Metal (Unified Memory / SLC flush):
./benchmarks/build/bench_vs_gguf --model all --prefill 128 --cold-mb 256 --iters 3 --threads 4
```

## Full GPU-EXACT Model Comparison

The commands below use the current 32-pass default. To reproduce the earlier timing setup, add `--refine-iters 2` to both preparation commands. The benchmark's `--iters` controls timing repetitions independently. Add `--hadamard` to enable FWHT-128.

```bash
# On the recorded CUDA host, select device 1 for RTX 4090 or 0 for RTX PRO 6000. Omit these exports on Metal.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 GGML_CUDA_FTQ_W8A8=1
PYTHONPATH=bindings/python python benchmarks/prep_exact_gpu.py --force \
  --model qwen4 --out-dir benchmarks/.cache/qwen4_exact --dist gaussian

PYTHONPATH=bindings/python python benchmarks/prep_exact_gpu.py --force \
  --model inkling2-mini --out-dir benchmarks/.cache/inkling2_exact --dist gaussian

# Decode (M=1) + Prefill (M=512)
./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --blobs-dir benchmarks/.cache/qwen4_exact --prefill 512 --cold-mb 256 --iters 20 --threads 4
./benchmarks/build/bench_vs_gguf --gpu 0 --model inkling2-mini --blobs-dir benchmarks/.cache/inkling2_exact --prefill 512 --cold-mb 256 --iters 20 --threads 4

# Optional: disable W8A8 MMA (or pass --hadamard for FWHT-128 standalone CPU runs)
GGML_CUDA_FTQ_W8A8=0 ./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --blobs-dir benchmarks/.cache/qwen4_exact --prefill 512 --cold-mb 256 --iters 20 --threads 4
./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --hadamard --prefill 128 --iters 2
```

## Row-Trellis (`1×128`) & MoE Shared Hidden-Side Rotation vs GGUF

`bench_rowtile_moe_vs_gguf` extends the same cold-VRAM speed + GPU-EXACT fitting-error harness (`SQNR`, `dSQNR`, geometric-mean `MSE Red%`) to:

- **`embed`**: `token_embd.weight` (`[151936, 2048]`, `RotIn=OFF`) comparing `1×128` row-tile vs `16×16` tile vs GGUF (`M=1` and `M=512` `get_rows`).
- **`ngram`**: N-gram embedding table (`[262144, 512]`, `RotIn=OFF`) comparing `1×128` row-tile vs `16×16` tile vs GGUF (`M=1` and `M=512` `get_rows`).
- **`moe`**: `E=64, top_k=8` routed MoE (`gate/up` `[1024, 2048]` with shared `ROT_IN`, `down` `[2048, 1024]` with shared `ROT_OUT + KEEP_ROT_OUT`) comparing shared rotation vs per-expert rotation vs GGUF (`M=1` and `M=256`, `w8a8`).

```bash
# Generate GPU-EXACT blobs for all 13 rates
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=bindings/python python benchmarks/prep_rowtile_exact_gpu.py \
  --preset all --out-root benchmarks/.cache --dist gaussian

# Run standalone GPU + CPU comparison
./benchmarks/build/bench_rowtile_moe_vs_gguf --gpu 0 --preset embed --blobs-dir benchmarks/.cache/embed_exact --dist gaussian
./benchmarks/build/bench_rowtile_moe_vs_gguf --gpu 0 --preset ngram --blobs-dir benchmarks/.cache/ngram_exact --dist gaussian
./benchmarks/build/bench_rowtile_moe_vs_gguf --gpu 0 --preset moe   --blobs-dir benchmarks/.cache/moe_exact   --dist gaussian --prefill 256
```

Captured GPU-EXACT results (`gaussian`, `17` GGUF types):

| Hardware (Backend) | Suite | Mean `dSQNR` vs GGUF (MSE Red%) | vs Baseline (`16×16` / `per-expert`) | Result File |
| :--- | :--- | :--- | :--- | :--- |
| RTX PRO 6000 Blackwell (CUDA) | Row-Tile Embed `[151936, 2048]` | `+3.07 dB` (`-50.7%`, `2.03×` lower) | Quality `-0.28 dB`, `M=512` speed `1.56×` | [`cuda_pro6000_rowtile_embed.txt`](results/cuda_pro6000_rowtile_embed.txt) |
| RTX PRO 6000 Blackwell (CUDA) | Row-Tile N-gram `[262144, 512]` | `+3.09 dB` (`-50.9%`, `2.04×` lower) | Quality `-0.31 dB`, `M=512` speed `1.49×` | [`cuda_pro6000_rowtile_ngram.txt`](results/cuda_pro6000_rowtile_ngram.txt) |
| RTX PRO 6000 Blackwell (CUDA) | MoE Shared `ROT_IN` / `ROT_OUT+KRO` | `+3.35` / `+3.39 dB` (`-53.7%` / `-54.2%`) | `M=1` speed `1.12×` / `1.47×`, `M=256` `1.08×` / `1.09×` | [`cuda_pro6000_moe_shared_rot.txt`](results/cuda_pro6000_moe_shared_rot.txt) |
| Apple M5 Ultra (Metal) | Row-Tile Embed `[151936, 2048]` | `+3.07 dB` (`-50.7%`, `2.03×` lower) | Quality `-0.28 dB`, `M=512` speed `1.33×` | [`metal_m5ultra_rowtile_embed.txt`](results/metal_m5ultra_rowtile_embed.txt) |
| Apple M5 Ultra (Metal) | Row-Tile N-gram `[262144, 512]` | `+3.09 dB` (`-50.9%`, `2.04×` lower) | Quality `-0.31 dB`, `M=512` speed `1.20×` | [`metal_m5ultra_rowtile_ngram.txt`](results/metal_m5ultra_rowtile_ngram.txt) |
| Apple M5 Ultra (Metal) | MoE Shared `ROT_IN` / `ROT_OUT+KRO` | `+3.35` / `+3.39 dB` (`-53.7%` / `-54.2%`) | `M=1` speed `1.41×` / `1.18×`, `M=256` `1.04×` / `1.08×` | [`metal_m5ultra_moe_shared_rot.txt`](results/metal_m5ultra_moe_shared_rot.txt) |

