# SPDX-License-Identifier: AGPL-3.0-only
"""Check emitted CUDA kernels, including the batch and LUT variants."""
import itertools
import re
import subprocess
import sys

cuobjdump = sys.argv[2] if len(sys.argv) > 2 else "cuobjdump"
symbols = subprocess.check_output([cuobjdump, "-symbols", sys.argv[1]], text=True)
failed = False
for kernel, suffixes in [
    ("gemm_f16_mma", [f"Lb1ELi{n}EtLb0E" for n in (1, 2, 4)]),
    ("gemm_w8a8_mma", [f"Lb1ELi{n}EtE" for n in (1, 2, 4, 8)]),
    ("moe_gemv_h2_fast_kernel", [f"Li{b}ELi{w}E" for b, w in itertools.product((9, 10), (4, 8))]),
    ("moe_grouped_f16_mma_kernel", [f"Li{m}E" for m in (32, 64)]),
    ("moe_grouped_w8a8_mma_fast_kernel", [f"Li{m}ELb{g}E" for m, g in itertools.product((32, 64), (0, 1))]),
]:
    for suffix in suffixes:
        pairs = {(int(nc), int(fb)) for nc, fb in re.findall(
            kernel + r"ILi(\d+)ELi(\d+)E" + suffix, symbols)}
        missing = [q for q in range(8, 65)
                   if (2*q if q < 24 else 32 + 2*(q % 8), max(0, q//8 - 2)) not in pairs]
        print(kernel, suffix, "missing rate_q3:", missing)
        failed |= bool(missing)
sys.exit(int(failed))
