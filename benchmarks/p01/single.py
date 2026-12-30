"""Measure the same M=1 inputs with only one CUDA backend loaded per process."""
import csv
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from infer import bind_library, measure, prepare, SCRATCH_BYTES


def run(build, seed, output):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    lib = bind_library(Path("ab") / build / "libftq_bench_shim.so")
    maps = Path("/proc/self/maps").read_text()
    other = "base" if build == "opt" else "opt"
    if f"libftq_cuda_{build}.so" not in maps or f"libftq_cuda_{other}.so" in maps:
        raise RuntimeError("expected a single CUDA backend")
    # All slots use the same build, preserving the five-arm graph and input layout.
    aliases = {"base": lib, "opt": lib}
    args = SimpleNamespace(seed=seed, min_calls=200, trace=False, rounds=30, offset=0, reverse_capture=False)
    stream = torch.cuda.Stream()
    with output.open("x") as f, torch.cuda.stream(stream):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("bits M arm round order us copies calls rel max_abs blob_sha output_sha".split())
        scratch = torch.empty(SCRATCH_BYTES, dtype=torch.uint8, device="cuda")
        for bits in (4, 3):
            with ExitStack() as stack:
                weights = {a: prepare(aliases, stack, Path("weights") / a / f"w15_q_proj-{bits}.ftq", 0)
                           for a in ("base", "new")}
                measure(args, aliases, bits, 1, stream, scratch, weights, writer)
                stream.synchronize()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
