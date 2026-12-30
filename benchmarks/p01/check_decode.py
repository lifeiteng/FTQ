"""Compare M=1 graphs with different loading orders, capture positions and graph lengths."""
import csv
from pathlib import Path
from statistics import median
import sys


def main(root):
    print("bits calls capture base_us repeat_us p1_us p0_us both_us p1_change_pct both_change_pct aa_pct")
    for bits in (3, 4):
        reference = {}
        for length in (20, 200):
            orders = ["normal", "reverse"]
            if length == 200:
                orders.extend(["load", "shift1", "shift2", "shift3", "shift4"])
            for order in orders:
                trials = []
                for i in (1, 2, 3):
                    with (root / f"{order}-{length}-{i}.csv").open() as f:
                        rows = [r for r in csv.DictReader(f) if int(r["bits"]) == bits]
                    run = {(r["arm"], int(r["round"])): r for r in rows}
                    if len(rows) != 150 or len(run) != 150:
                        raise ValueError("incomplete M=1 replay")
                    for (arm, j), r in run.items():
                        if (int(r["M"]) != 1 or int(r["calls"]) != length or float(r["rel"]) >= .001 or
                                not 0 < float(r["us"]) < float("inf")):
                            raise ValueError((arm, j))
                        key = (i, arm in ("p0", "both"))
                        if reference.setdefault(key, r["output_sha"]) != r["output_sha"]:
                            raise ValueError("M=1 output drift")
                    trials.append([median(float(run[a, j]["us"]) for j in range(30))
                                   for a in ("base", "repeat", "p1", "p0", "both")])
                v = [median(col) for col in zip(*trials)]
                print(bits, length, order, *(f"{x:.3f}" for x in v),
                      *(f"{100*(v[i]/v[0]-1):.2f}" for i in (2, 4)),
                      f"{100*max(abs(row[1]/row[0]-1) for row in trials):.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
