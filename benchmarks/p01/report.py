"""Audit and aggregate paired encoder and CUDA runs. Requires NumPy."""
import csv
from pathlib import Path
import sys
from statistics import median, mean

import numpy as np


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def accuracy(root):
    rows = load(root / "q.csv") + load(root / "history.csv")
    data = {(r["matrix"], int(r["bits"]), r["arm"]): r for r in rows}
    check(len(data) == len(rows), "duplicate matrix")
    old = load(root / "pre.csv")
    expected = {(f"w{i}_q_proj.npy", b, "base") for i in (15, 17) for b in (3, 4)}
    check(len(old) == 4 and {(r["matrix"], int(r["bits"]), r["arm"]) for r in old} == expected,
          "baseline coverage")
    for pre in old:
        current = data[pre["matrix"], int(pre["bits"]), "base"]
        check(all(pre[k] == current[k] for k in ("source_sha", "bytes", "blob_sha")),
              "changed baseline blob")
    names = [f"w{i}_{role}_proj.npy" for i in (0, 17, 35)
             for role in ("q", "k", "v", "o", "gate", "up", "down")]
    print("bits arm count macro_nmse gain_pct pooled_gain_pct wins time_ratio median_seconds effective_bpw")
    for b in (3, 4):
        base = [data[name, b, "base"] for name in names]
        for arm in ("base", "fast", "new"):
            trial = [data[name, b, arm] for name in names]
            for u, v in zip(base, trial):
                check(all(u[k] == v[k] for k in ("bytes", "source_sha", "energy")), "unpaired")
                check(np.isclose(float(v["nmse"]), float(v["sse"]) / float(v["energy"])), "nmse")
            def values(group, key):
                return np.array([float(r[key]) for r in group])
            ref, alt = values(base, "nmse"), values(trial, "nmse")
            pooled = 1 - values(trial, "sse").sum() / values(base, "sse").sum()
            ratio = median(values(trial, "seconds") / values(base, "seconds"))
            size = values(trial, "bytes").sum() * 8 / (3 * 100925440)
            print(b, arm, len(trial), f"{mean(alt):.9f} {100*(1-mean(alt)/mean(ref)):.3f}",
                  f"{100*pooled:.3f}", sum(alt < ref), f"{ratio:.4f}",
                  f"{median(values(trial, 'seconds')):.5f} {size:.6f}")


def inference(root):
    expected = {(int(r["bits"]), r["arm"]): r["blob_sha"] for r in load(root / "q.csv")
                if r["matrix"] == "w15_q_proj.npy"}
    arms = ("base", "repeat", "p1", "p0", "both")
    rng = np.random.default_rng(387)
    print("mode bits M base_us p1_us p0_us both_us AA_pct P1_gain_pct lo95 hi95 P1_p90_change_pct both_gain_pct max_rel")
    hashes = {}
    for mode in ("hot", "ring"):
        runs = []
        for i in range(1, 4):
            rows = load(root / f"{mode}{i}.csv")
            run = {(int(r['bits']), int(r['M']), r['arm'], int(r['round'])): r for r in rows}
            check(len(run) == len(rows) == 3000, "incomplete timing")
            for key, r in run.items():
                b, m, a, j = key
                check(0 < float(r["us"]) < np.inf and 0 <= float(r["rel"]) <= .001, "numeric")
                check(expected[b, "new" if a in ("p0", "both") else "base"] == r["blob_sha"], key)
                check(int(r["copies"]) == (1 if mode == "hot" else {3: 77, 4: 58}[b]), "copies")
                check(hashes.setdefault((i, b, m, a), r["output_sha"]) == r["output_sha"], "output")
                if a == "base":
                    check({int(run[b, m, x, j]["order"]) for x in arms} == set(range(5)), "order")
                    check(run[b, m, "repeat", j]["output_sha"] == r["output_sha"], "A/A")
            runs.append(run)
        for b in (3, 4):
            for m in (1, 64, 65, 96, 97, 127, 128, 129, 256, 512):
                x = np.array([[[float(run[b, m, a, j]["us"]) for j in range(30)] for run in runs] for a in arms])
                p50 = np.median(x, axis=2)
                mids = np.median(p50, axis=1)
                aa = 100 * max(abs(p50[1] / p50[0] - 1))
                p90 = np.median(np.percentile(x, 90, axis=2), axis=1)
                idx = (rng.integers(3, size=(5000, 3, 1)), rng.integers(30, size=(5000, 3, 30)))
                def draw(samples):
                    return np.median(np.median(samples[idx], axis=2), axis=1)
                lo, hi = np.percentile(100 * (1 - draw(x[2]) / draw(x[0])), (2.5, 97.5))
                err = max(float(run[b, m, a, 0]["rel"]) for run in runs for a in arms)
                print(mode, b, m, *(f"{mids[i]:.3f}" for i in (0, 2, 3, 4)),
                      f"{aa:.2f} {100*(1-mids[2]/mids[0]):.2f} {lo:.2f} {hi:.2f}",
                      f"{100*(p90[2]/p90[0]-1):.2f} {100*(1-mids[4]/mids[0]):.2f} {err:.7f}")


if __name__ == "__main__":
    {"accuracy": accuracy, "inference": inference}[sys.argv[1]](Path(sys.argv[2]))
