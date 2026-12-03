# FTQ Python Bindings

Zero-copy Python bindings and optional PyTorch / Triton / MPS GPU encoder for **Flexible Trellis Quantization (FTQ v1.0)**.

## Installation

1. **Build the native `libftq` shared library** from the repository root:

```bash
cmake --preset macos-arm64   # or: linux-x64, linux-x64-cuda, windows-msvc, windows-msvc-cuda
cmake --build build/macos-arm64 -j 4
```

2. **Install the Python package** (NumPy-only runtime, or with optional PyTorch `>=2.10` GPU encoder):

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

## Licensing

Dual-licensed under **GNU AGPL-3.0-only** (with the additional attribution requirement in `NOTICE`) or a **Commercial License**. See `LICENSE` and `NOTICE` included in this distribution.
