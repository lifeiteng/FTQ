"""Check every Metal shape against the CPU decoder and report per-arm medians."""
import csv
from pathlib import Path
import sys

import ftq
import numpy as np


def main(root, csv_path):
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    times = {(int(r['bits']), int(r['M']), int(r['arm']), int(r['round'])): float(r['us']) for r in rows}
    if len(times) != len(rows) or len(rows) != 720:
        raise ValueError("incomplete Metal timings")
    x = np.fromfile(root / 'input.bin', dtype='<f4').reshape(512, 2560)
    pool = ftq.ThreadPool(8)
    print('bits M base_us new_us AA_pct reduction_pct max_rel_l2')
    for b in (3, 4):
        refs = []
        for name in ('base', 'new'):
            w = ftq.from_bytes((root / name / f'w15_q_proj-{b}.ftq').read_bytes()).decode(pool=pool)
            refs.append(x @ w.T)
        for m in (1, 64, 128, 512):
            rel = []
            for a, ref in enumerate(refs):
                y = np.fromfile(root / f'{b}-{m}-{a}.bin', dtype='<f4').reshape(512, 4096)[:m]
                rel.append(np.linalg.norm(y - ref[:m]) / np.linalg.norm(ref[:m]))
            if not all(0 <= r <= .002 for r in rel):
                raise ValueError((b, m, rel))
            old, new, repeat = [np.median([times[b, m, a, r] for r in range(30)]) for a in range(3)]
            print(b, m, f'{old:.3f} {new:.3f} {abs(1-repeat/old)*100:.2f}',
                  f'{(1-new/old)*100:.2f} {max(rel):.7f}')


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
