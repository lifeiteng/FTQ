# FTQ Python Bindings

Zero-copy Python bindings and optional PyTorch / Triton / MPS GPU encoder for **Flexible Trellis Quantization (FTQ C11 ABI, `"FTQ1"` wire format)**.

## Installation

1. **Build the native `libftq` shared library** from the repository root:

```bash
cmake --preset macos-arm64   # or: linux-x64, linux-x64-cuda, windows-msvc, windows-msvc-cuda
cmake --build build/macos-arm64 -j 4
```

2. **Install the Python package**. Linux CPython installations on x86-64
and AArch64 (Python 3.10+ on AArch64) require Triton. The PyTorch encoder
requires the `torch` extra. CPU and MPS execution do not import Triton.
CUDA kernel import errors propagate to the caller. Use `use_triton=False`
to select the pure PyTorch implementation explicitly.

```bash
pip install ./bindings/python
# Optional PyTorch + Triton/MPS GPU encoder & reference FTQLinear:
pip install "./bindings/python[torch]"
```

3. **Locate the native shared library** (if installed outside the source tree):

```bash
export FTQ_LIB_PATH=/path/to/libftq.dylib   # macOS (or libftq.so on Linux, ftq.dll on Windows)
```

## Quick Example

```python
import numpy as np
import ftq

w = np.random.default_rng(0).standard_normal((256, 256), dtype=np.float32) * 0.02
t = ftq.encode(w, bpw=4.0)

# Save & load via unified zero-copy mmap reader (.ftq or FTQ .safetensors v1)
writer = ftq.SafetensorsWriter()
writer.add_tensor("layer0.weight", t)
writer.write("model.ftq.safetensors")

with ftq.open_reader("model.ftq.safetensors") as r:
    t2 = r.get_tensor("layer0.weight")
    y = t2.gemv(np.ones(256, dtype=np.float32))
```

## Offline fitting for native 16 × 16 weights

`ftq.encode_native_fit` accepts a floating point PyTorch matrix with both
dimensions divisible by 16 at 3 or 4 bpw. It uses FP16 row scales and the
FP16 pair table with 1024 entries. It leaves both rotations off. The existing
`encode` and `encode_torch` defaults are unchanged.

```python
import torch
import ftq

w = torch.randn(32, 64)
t = ftq.encode_native_fit(w, 4, cuts=2, rounds=2)
decoded = ftq.from_bytes(t.to_bytes()).decode()
```

The search starts from a two-pass FP16-table encoding, tries cyclic starts
per tile, alternates trellis search with rounded row-scale fitting, and
selects a single fine step for the matrix. With the default settings, the
step candidates include a least-squares estimate and factors 0.995 and
1.005 times the nominal step. Set `delta_factors=()` to disable the step
search. The original two-pass encoding wins any tie in decoded squared error.

Use `tune_lut=True` to try a signed least-squares update of the table.
If selected, the usual custom-table section adds 4096 bytes and may affect
backend selection or table sharing across projections. The encoder runs on
the input device unless `device` is specified. Final verification uses the
native CPU decoder. Extra search and verification increase offline cost.

For a more expensive offline search, use
`ftq.encode_native_fit(w, 4, tune_lut=True, polish_rounds=5)`. This retains
the original candidates and tries a second FP16 pair table. It estimates
row scales from the distribution of energy in groups of 16, then adjusts
the table for isolated peaks or for large values that occur in pairs.
The first pass tries 16 cyclic starts. Subsequent passes try two each.
Each pass also refits the table and rounded scales up to three times.
The second search uses its own initial fine step. An empty
`delta_factors` disables subsequent step updates in both searches.

`polish_rounds` accepts 0 (off, the default) through 32 and requires
`tune_lut=True` when enabled. Selection compares native CPU decodes.
The output still uses a single table, one scale per row and fixed-rate
16 × 16 tiles. No extra table, rotation or inference operation is needed.

To continue training the pair table on the winning tensor, use
`ftq.encode_native_fit(w, 4, tune_lut=True, polish_rounds=5, tensor_rounds=6)`.
Each additional pass learns from the signed assignments and fine residuals of
that matrix. It accumulates updates in FP32, quantizes the table to FP16 for
path search, moves the cyclic start, and refits scales and the optional step.
The CPU decoder compares the best candidate with the previous winner.
`tensor_rounds` accepts 0 (default) through 32 and requires `tune_lut=True`
when enabled. A built-in table can become a custom table, with the same
4096-byte cost described above. An existing custom table is replaced in place
within the new blob.

## Licensing

Dual-licensed under **GNU AGPL-3.0-only** (with the additional attribution requirement in `NOTICE`) or a **Commercial License**. See `LICENSE` and `NOTICE` included in this distribution.
