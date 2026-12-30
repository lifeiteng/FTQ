"""Measure end-to-end FTQ Torch encoding on frozen uint16 BF16 projections."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import random
import time

import numpy as np
import torch
import ftq
import ftq.torch_encode as te

# (use native FP16 table, refinement passes, cuts on last pass, adapt step)
ARMS = {
    "base": (False, 4, 1, True),
    "new": (True, 2, 4, False),
    "fast": (True, 2, 2, False),
    "quality": (True, 4, 4, True),
    "fixed": (True, 2, 1, False),
    "fp16": (True, 4, 1, True),
    "int4cuts": (False, 4, 4, True),
    "default32": (False, 32, 1, True),
    "all4": (True, 4, 1, True),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=["base", "new", "fast"])
    p.add_argument("--smem", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--save", type=Path)
    p.add_argument("--crop", type=int)
    args = p.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 8)
    if args.smem:
        import os
        import ftq_viterbi_cuda as smem
        os.environ["FTQSTAR_FTQ_BACKEND"] = "smem"
        if args.device != "cuda" or not smem.install_fast_viterbi(te):
            raise RuntimeError("CUDA SMEM backend unavailable")
    elif "all4" in args.arms:
        p.error("all4 requires --smem")
    pool = ftq.ThreadPool(8)
    rng = random.Random(892)
    hashes = {}

    def encode(w, b, arm):
        fp, passes, cuts, adapt = ARMS[arm]
        config = dict(bpw=b, hadamard=True, refine_iters=passes, device=args.device,
                      lut_kind=ftq.FTQ_LUT_FP16_1024 if fp else ftq.FTQ_LUT_INT8_1024,
                      tile_batch_size=4096 if args.smem else 16)
        if cuts != 1 or not adapt:
            config.update(final_cuts=cuts, refit_fine_delta=adapt)
        if args.smem:
            with smem.ftq_gpu_cuts_override(4 if arm == "all4" else 1):
                return te.encode_torch(w, **config)
        return te.encode_torch(w, **config)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
        elif args.device == "mps":
            torch.mps.synchronize()

    print(torch.__version__, args.device, torch.cuda.get_device_name() if args.device == "cuda" else "", flush=True)
    if args.device == "cuda":
        warm = torch.ones((128, 128), device=args.device)
        for a in args.arms:
            encode(warm, 4, a)
    with args.output.open("x") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("matrix bits trial arm seconds bytes sse energy nmse source_sha blob_sha".split())
        for path in args.files:
            src = np.load(path)
            if src.dtype != np.uint16:
                raise ValueError(path)
            if args.crop:
                src = src[:args.crop, :args.crop].copy()
            digest = sha256(src.tobytes()).hexdigest()
            x = (src.astype("u4") << 16).view("f4")
            energy = np.square(x, dtype="d").sum()
            w = torch.from_numpy(x).to(args.device)
            for b in (4, 3):
                for i in range(args.repeats):
                    arms = args.arms.copy()
                    rng.shuffle(arms)
                    for a in arms:
                        sync()
                        start = time.perf_counter()
                        tensor = encode(w, b, a)
                        blob = tensor.to_bytes()
                        sync()
                        elapsed = time.perf_counter() - start
                        fingerprint = sha256(blob).hexdigest()
                        if hashes.setdefault((path, b, a), fingerprint) != fingerprint:
                            raise RuntimeError("unstable blob")
                        rec = tensor.decode(pool=pool)
                        sse = np.square(x - rec, dtype="d").sum()
                        if not np.isfinite(sse):
                            raise RuntimeError("invalid reconstruction")
                        if args.save and i == 0:
                            folder = args.save / a
                            folder.mkdir(exist_ok=True, parents=True)
                            with (folder / f"{path.stem}-{b}.ftq").open("xb") as f:
                                f.write(blob)
                        writer.writerow((path.name, b, i, a, elapsed, len(blob), sse, energy,
                                         sse / energy, digest, fingerprint))
                        out.flush()
                        print(path.name, b, i, a, elapsed, sse / energy, flush=True)


if __name__ == "__main__":
    main()
