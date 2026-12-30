# FTQ retained-pass search and SM89 dispatch

Qwen3-4B BF16 snapshot `1cfa9a7208912126459214e8b04321603b3df60c`, with full Q, K, V, O, gate, up and down matrices in blocks 0, 17 and 35. Block 15 Q is a separate control and the timed operator. No calibration text, Hessian, or activation weighting. This is an offline weight fit and resident linear benchmark. It measures neither language quality nor model throughput.

## P0 encoder

Use `ftq.encode_torch` with dual rotation, FP16 scales and the following overrides. Existing defaults are unchanged. The reference uses four passes for continuity with the fixed-budget experiments. The library default for `refine_iters` is 32.

| Arm | Built-in LUT | Passes | final_cuts | refit_fine_delta | Macro NMSE 3 / 4 | Paired time ratio 3 / 4 |
|---|---|---:|---:|---|---|---|
| base | INT8 1024 | 4 | 1 | true | 0.0185450 / 0.0049089 | 1 / 1 |
| fast | FP16 1024 | 2 | 2 | false | 0.0180384 / 0.0046002 | 0.648 / 0.648 |
| new | FP16 1024 | 2 | 4 | false | 0.0178368 / 0.0045443 | 1.034 / 1.032 |

Each candidate improves 21/21 matrices at both rates. Each matrix counts once in macro NMSE. The [summary](results/accuracy.txt) also gives the reduction in total squared error. Rate includes the serialized blob, 3.005474 or 4.005474 bits per weight. The reference-to-candidate comparison changes the table, step adaptation, refinement count and last-pass search together. Only fast versus new isolates final_cuts. The encoder scores each possible start after reconstructing the residual and restoring row scale. Earlier passes still use one start.

CUDA trials use one RTX 4090, Torch 2.14.1+cu130, CUDA Toolkit 12.9.86, GCC 10.5, SM89, and the SMEM Viterbi helper from FTQStar revision `70e1256e52b2a5cc8bac3fd8d3cde2108ccdc61f`. The helper is held at one cut unless explicitly testing all4. The timer starts with a GPU-resident FP32 tensor, includes host serialization and synchronization, and excludes file access, decode and scoring. One randomized observation per arm per matrix and bit rate. Ratios are medians of the 21 within-matrix time ratios. CPU load on the shared host can affect individual timings.

## Reproduction

Use Bash. Set FTQ to the candidate tree, WORK to an empty directory and INPUT to the directory of raw BF16 uint16 NPY files. Set SPEED to the FTQ-bench `bench/first_batch/speed` directory at a1c08b6. Select only the 4090 in CUDA_VISIBLE_DEVICES. The scripts create new CSV files exclusively.

```bash
cd "$WORK"
B="$FTQ/benchmarks/p01"
mkdir before
git -C "$FTQ" archive bcd9a13 | tar -xf - -C before
bash "$SPEED/native.sh" before base 89-real
bash "$SPEED/native.sh" "$FTQ" opt 89-real
bash "$B/isolate.sh" .
export FTQ_LIB_PATH="$WORK/base/libftq.so" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
helper="$FTQSTAR/src/ftqstar/quant"
q=("$INPUT"/w{17,15}_q_proj.npy)
PYTHONPATH="$WORK/before/bindings/python:$helper" python "$B/encode.py" pre.csv "${q[@]}" --device cuda --smem --arms base
export PYTHONPATH="$FTQ/bindings/python:$helper:$SPEED"
python "$B/encode.py" q.csv "${q[@]}" --device cuda --smem --arms base new fast quality --save weights
files=()
for f in "$INPUT"/w{0,17,35}_*_proj.npy; do
  [[ "$f" == */w17_q_proj.npy ]] || files+=("$f")
done
python "$B/encode.py" history.csv "${files[@]}" --device cuda --smem --arms base new fast
python "$B/report.py" accuracy .
```

The four pre-change blobs are byte-identical to re-encoded base blobs. Source and blob SHA-256 values are in the CSVs.

## Apple M5 Ultra

The [MPS pilot](results/local_mps.csv) uses only the leading 128 by 128 block of block 15 Q, three trials, during local testing. The [Metal timings](results/metal.txt) instead use the complete 4096 by 2560 CUDA-encoded matrix. FP32 I/O, FP16 allowed, one queue, 20 calls per command buffer, two warmup and 30 measured rounds per arm. GPU timestamps exclude submission. The CPU reference decodes each blob then multiplies in FP32. Maximum relative L2 is below 0.00035. There is no consistent Metal latency gain. The 3-bit M=64 duplicate control differs by 3.13%.

```bash
cd "$FTQ"
lib="$FTQ/build/macos-arm64-dev"
export FTQ_LIB_PATH="$lib/libftq.dylib" PYTHONPATH="$FTQ/bindings/python"
python "$B/encode.py" "$WORK/local_mps.csv" "$INPUT/w15_q_proj.npy" --device mps --crop 128 --arms base new fast --repeats 3
clang++ -std=c++17 -O3 -fobjc-arc -Iinclude "$B/metal.mm" -L"$lib" -lftq -lftq_metal \
  -framework Foundation -framework Metal -Wl,-rpath,"$lib" -o "$WORK/metal"
"$WORK/metal" "$WORK/weights" > "$WORK/metal.csv"
python "$B/metal_report.py" "$WORK/weights" "$WORK/metal.csv"
```

## Extra controls on block 15 Q

[Single observations](results/controls.csv), using the same 4090, SMEM backend, dual rotation and 4096-tile batch. The default32 arm takes the library's default number of refinement iterations while retaining the experiment's rotation and backend. It is not the zero-argument API configuration. All eight repeated blobs shared with q.csv matched by SHA-256.

| Arm | 3-bit NMSE | 4-bit NMSE | 3-bit s | 4-bit s |
|---|---:|---:|---:|---:|
| default32 | 0.0181690 | 0.00468761 | 15.09 | 14.82 |
| base | 0.0182217 | 0.00473509 | 2.02 | 1.97 |
| fixed (one final start) | 0.0181628 | 0.00464664 | 1.11 | 1.04 |
| fast (two) | 0.0177482 | 0.00447509 | 1.31 | 1.55 |
| new (four) | 0.0175477 | 0.00442130 | 2.42 | 2.14 |
| quality (four passes, adaptive step, four final starts) | 0.0175279 | 0.00441837 | 2.80 | 2.81 |
| all4 (four passes, adaptive step, SMEM four starts throughout) | 0.0175338 | 0.00441905 | 6.33 | 6.13 |

The last five rows use the built-in FP16 1024 table. The fixed, fast and new rows vary only the number of final starts. All4 also changes which implementation chooses among starts.

## P1 native dispatch

The only CUDA production change in this trial is a dispatcher preference for existing generic MMA over BN128/BM64 when the loaded device has SM89, 128 SMs and 72 MiB L2, N=4096, K=2560 and 65 through 128 input rows. The tested configuration has packed FP16 I/O, both FWHT rotations, a fixed 3 or 4 bit rate and built-in INT8 or FP16 1024 LUT. The opt-in encoder changes are independent. Native core and shim binaries match across builds. Before SONAME isolation the two CUDA SHA-256 values were
`21625b14a241f17495db910f2964c1fd68dbf97b576299f68b547f50eac903de`
and `cc3120cae8d97d0b9f54010b706c680b3c53a196f48dbb58cf3b882e7fa6dfbc`.

[Kernel traces](results/routes.txt) cover both formats and rates at M=64, 65, 128 and 129 in a separate process. [Timing summary](results/inference.txt) uses three processes per working set, 30 randomized rounds per process and median of process medians. CUDA events time one stream of resident CUDA Graph calls. Hot graphs contain 20 calls. Rotating graphs use 77 or 58 copies, exceeding four times the 4090 L2 capacity. Different graph lengths limit cross-mode comparisons. Five arms share identical activation values and both builds bind the same device weight pointers for each recipe. Base and repeat use original code and weights, p1 changes only the CUDA library, p0 changes only the blob, and both changes the library and blob. P1 intervals use paired resampling of processes and rounds. P90 change is positive for slower execution. Full validation checks output against each blob's CPU decode and FP32 matmul. Across 18,000 groups all relative L2 values are below 0.0004.

| Bits | M | Hot base µs | Hot P1 µs | Hot P0+P1 µs | Ring base µs | Ring P1 µs | Ring P0+P1 µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 65 | 77.31 | 52.40 | 51.89 | 91.56 | 52.62 | 52.64 |
| 3 | 128 | 78.54 | 63.74 | 63.80 | 97.50 | 63.56 | 63.58 |
| 4 | 65 | 76.54 | 50.07 | 49.51 | 91.49 | 50.70 | 50.86 |
| 4 | 128 | 77.88 | 60.65 | 60.42 | 97.21 | 61.93 | 62.00 |

```bash
cd "$WORK"
python "$B/encode.py" controls.csv "$INPUT/w15_q_proj.npy" --device cuda --smem --arms base default32 new fast quality all4 fixed
bash "$B/speed.sh" times
cp q.csv times/
python "$B/report.py" inference times
```

For offline reporting extract [inference.tar.gz](results/inference.tar.gz) into an empty directory, copy [q.csv](results/q.csv) into the same directory and pass its path to `report.py inference`.

P1 alone reduces hot median latency by 18.12–34.59% and rotating median latency by 34.07–44.59% over the tested in-range M values (65, 96, 97, 127, 128). All 40 baseline duplicate checks differ by at most 0.21%. The largest change outside this range is at M=1 on hot weights. P1 alone there takes 5.88% longer at 3 bits and 4.97% longer at 4 bits, while P0+P1 changes by 0.00% and +0.47%. M=1 does not take the new route. Treat this as an observed difference in the five-arm replay, without assigning causality to a kernel change.

## M=1 follow-up

With both libraries loaded, the P1-only difference persists across capture
positions, load order and 20 vs 200 calls per graph. Over the controls
passing the 2% duplicate check, P1 alone takes 5.88–6.21% longer at 3 bits
and 4.75–5.62% longer at 4 bits. One 4-bit cyclic permutation has 2.74%
duplicate spread. The combined arm stays within 0.6% across these trials.

We then loaded just one backend per process and preserved the five graph
slots. Slots base, repeat and p1 use the original weights, p0 and both use
the new weights. Four process pairs alternate the order in which the two
builds run. Output and input blob hashes must match across builds for each
seed and recipe. On original weights, the median of the four base-slot
medians is 7.82 versus 7.78 µs at 3 bits and 9.05 versus 9.17 µs at 4 bits.
The second 4-bit baseline pair has a 2.48% duplicate spread. The isolated
runs do not reproduce a 5% regression. The source of the difference in
the co-loaded benchmark remains unresolved. No single-row performance
claim is made.

[Capture checks](results/decode.txt) · [Isolated processes](results/single.txt) · [Raw records](results/decode.tar.gz)

```bash
cd "$WORK"
bash "$B/decode.sh" decode
bash "$B/single.sh" single
python "$B/check_decode.py" decode
python "$B/check_single.py" single
```

Validation used the full macOS CPU/Metal suite (6/6) on M5 Ultra and the
full Release Linux CPU/CUDA suite (11/11) targeting 89-real on the 4090.
The CUDA Triton versus PyTorch byte-parity checks include the two new
search budgets. The baseline code is bcd9a13, P0 is 0bc0f7d and P1 is
853adca. The public C ABI and on-disk format are unchanged.
