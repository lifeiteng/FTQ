#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare two FTQ_METAL_SECTION=decode-rates logs from the same device and test build."""

import argparse
from pathlib import Path
import re
import sys


def read_sweep(path):
    lines = path.read_text().splitlines()
    devices = [line.removeprefix("[INFO] Metal GPU: ") for line in lines if line.startswith("[INFO] Metal GPU: ")]
    if len(devices) != 1 or not any(line.startswith("[PASS] 342 rotated projections, 114 SwiGLU,") for line in lines):
        raise ValueError(f"{path}: missing device or incomplete decode sweep")
    if any("[SKIP]" in line or "[FAIL]" in line for line in lines):
        raise ValueError(f"{path}: skipped or failed cases")
    outputs = {}
    for line in lines:
        if line.startswith("[BITS] "):
            key, _, digest = line[7:].rpartition(" ")
            if key in outputs or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"{path}: duplicate or invalid output {key}")
            outputs[key] = digest

    expected = set()
    for lut in (0, 2):
        for rate in range(8, 65):
            for n, k in ((6144, 2560), (9728, 2560), (2560, 9728)):
                ops = ["linear0", "linear1"]
                if n == 9728:
                    ops.append("swiglu")
                    if devices[0] == "Apple M5 Ultra":
                        ops.append("swiglu-distinct")
                for op in ops:
                    expected.add(f"{op} N={n} K={k} rate_q3={rate} LUT={lut}")
    if outputs.keys() != expected:
        raise ValueError(f"{path}: {len(expected - outputs.keys())} missing, {len(outputs.keys() - expected)} unexpected outputs")
    return devices[0], outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        device, baseline = read_sweep(args.baseline)
        other, candidate = read_sweep(args.candidate)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if device != other:
        parser.error(f"device mismatch: {device} vs {other}")
    changed = [key for key in baseline if baseline[key] != candidate[key]]
    if changed:
        print(f"{len(changed)} changed outputs, first mismatch: {changed[0]}", file=sys.stderr)
        return 1
    print(f"{device}: all {len(baseline)} output fingerprints match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
