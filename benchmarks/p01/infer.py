"""Compare two native CUDA dispatchers on the same original and optimized weights."""
import argparse
from contextlib import ExitStack
import csv
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
import torch
from recipes import bind_arm
from run import bind_library, check_status, SCRATCH_BYTES

ARMS = {"base": ("base", "base"), "repeat": ("base", "base"), "p0": ("base", "new"),
        "p1": ("opt", "base"), "both": ("opt", "new")}


def capture_order(reverse, offset=0):
    order = list(reversed(ARMS)) if reverse else list(ARMS)
    return order[offset:] + order[:offset]


def kernel_label(kernel):
    return kernel[kernel.index("gemm_f16_mma"):].split("(")[0]


def prepare(libs, stack, path, l2):
    base, blobs, w, digest = bind_arm(libs["base"], stack, path, l2)
    # The two CUDA contexts require separate handles, bound to identical device pointers.
    raw = np.fromfile(path, dtype=np.uint8)
    opt = []
    for blob in blobs:
        handle = ct.c_void_p()
        check_status(libs["opt"].bind_blob(blob.data_ptr(), raw.nbytes, raw.ctypes.data, ct.byref(handle)))
        stack.callback(libs["opt"].release_blob, handle)
        opt.append(handle)
    return {"base": base, "opt": opt}, blobs, w, digest


def measure(args, libs, bits, m, stream, scratch, weights, writer):
    torch.manual_seed(args.seed + m + bits * 1000)
    rng = random.Random(args.seed + m)
    n, k = weights["base"][2].shape
    x = torch.randn(m, k, device="cuda").bfloat16().half()
    refs = {a: x.float() @ t[2].T for a, t in weights.items()}
    outputs, graphs, metrics = {}, {}, {}
    for a in capture_order(args.reverse_capture, args.offset):
        build, recipe = ARMS[a]
        lib = libs[build]
        bound, _, _, digest = weights[recipe]
        handles = bound[build]
        copies = len(handles)
        calls = max(copies, args.min_calls)
        y = torch.empty((m, n), device="cuda", dtype=torch.float16)
        outputs[a] = y

        def launch(i):
            actual = ct.c_int()
            check_status(lib.linear(handles[i], n, k, m, x.data_ptr(), y.data_ptr(),
                                    scratch.data_ptr(), SCRATCH_BYTES, stream.cuda_stream,
                                    0, ct.byref(actual)))

        for _ in range(5):
            launch(0)
        target = refs[recipe]
        err = y.float() - target
        rel = (err.norm() / target.norm()).item()
        if not 0 <= rel <= .001:
            raise RuntimeError((bits, m, a, rel))
        saved = y.clone()
        metrics[a] = (rel, err.abs().max().item(), digest, sha256(y.cpu().numpy()).hexdigest())
        if args.trace and m in (64, 65, 128, 129) and a != "repeat":
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                launch(0)
                stream.synchronize()
            kernel, = [e.name for e in p.events() if "gemm_f16_mma" in e.name]
            label = kernel_label(kernel)
            expected = "gemm_f16_mma_bn128_bm64" if m > 64 and (build == "base" or m > 128) else "gemm_f16_mma"
            if label.split("<")[0] != expected:
                raise RuntimeError((bits, m, a, label, expected))
            print("trace", bits, m, a, label, flush=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(calls):
                launch(i % copies)
        graph.replay()
        if not torch.equal(saved, y):
            raise RuntimeError("unstable graph")
        graphs[a] = graph
    if metrics["base"] != metrics["repeat"]:
        raise RuntimeError("A/A outputs differ")
    for x1, x2 in (("base", "p1"), ("p0", "both")):
        if not 65 <= m <= 128 and not torch.equal(outputs[x1], outputs[x2]):
            raise RuntimeError("unexpected fallback change")
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(args.rounds):
        order = list(ARMS)
        rng.shuffle(order)
        for j, a in enumerate(order):
            start.record(stream)
            graphs[a].replay()
            end.record(stream)
            end.synchronize()
            writer.writerow((bits, m, a, i, j, start.elapsed_time(end) * 1000 / calls,
                             copies, calls, *metrics[a]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=6701)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--ring", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--offset", type=int, default=0, choices=range(len(ARMS)))
    p.add_argument("--reverse-load", action="store_true")
    p.add_argument("--reverse-capture", action="store_true")
    p.add_argument("--min-calls", type=int, default=20)
    p.add_argument("--rows", type=int, nargs="+", default=(1, 64, 65, 96, 97, 127, 128, 129, 256, 512))
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    builds = ("opt", "base") if args.reverse_load else ("base", "opt")
    libs = {b: bind_library(args.root / "ab" / b / "libftq_bench_shim.so") for b in builds}
    if len({
            ct.cast(lib.ftq_ctx_create_cuda, ct.c_void_p).value for lib in libs.values()}) != 2:
        raise RuntimeError("expected two independent CUDA backends")
    props = torch.cuda.get_device_properties(0)
    print(props.name, props.multi_processor_count, props.L2_cache_size, flush=True)
    l2 = props.L2_cache_size / 2**20 if args.ring else 0
    stream = torch.cuda.Stream()
    with args.output.open("x") as out, torch.cuda.stream(stream):
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("bits M arm round order us copies calls rel max_abs blob_sha output_sha".split())
        scratch = torch.empty(SCRATCH_BYTES, device="cuda", dtype=torch.uint8)
        for bits in (4, 3):
            with ExitStack() as stack:
                weights = {a: prepare(libs, stack,
                           args.root / "weights" / a / f"w15_q_proj-{bits}.ftq", l2) for a in ("base", "new")}
                for m in args.rows:
                    measure(args, libs, bits, m, stream, scratch, weights, writer)
                    out.flush()
                stream.synchronize()


if __name__ == "__main__":
    main()
