"""Report per-slot medians for each backend in isolated processes."""
import csv
from pathlib import Path
from statistics import median
import sys


def main(root):
    print("bits build seed base_us repeat_us p1_slot_us p0_slot_us both_slot_us")
    hashes = {}
    for bits in (3, 4):
        for build in ("base", "opt"):
            for seed in range(1, 5):
                with (root / f"{build}-{seed}.csv").open() as f:
                    rows = [r for r in csv.DictReader(f) if int(r["bits"]) == bits]
                run = {(r["arm"], int(r["round"])): r for r in rows}
                if len(rows) != 150 or len(run) != 150:
                    raise ValueError("missing or duplicate measurements")
                for (arm, j), r in run.items():
                    key = bits, seed, arm in ("p0", "both")
                    digest = r["output_sha"], r["blob_sha"]
                    if (hashes.setdefault(key, digest) != digest or not 0 <= float(r["rel"]) < .001
                            or not 0 < float(r["us"]) < float("inf") or int(r["calls"]) != 200):
                        raise ValueError((key, j))
                values = [median(float(run[a, j]["us"]) for j in range(30))
                          for a in ("base", "repeat", "p1", "p0", "both")]
                print(bits, build, seed, *(f"{x:.3f}" for x in values))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
