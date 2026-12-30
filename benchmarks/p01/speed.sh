#!/usr/bin/env bash
# Run from a directory containing ab/ and weights/ with the benchmark helpers on PYTHONPATH.
set -euo pipefail
runner=$(dirname "$0")/infer.py
out=$1
mkdir -p "$out"
python -B "$runner" . "$out/probe.csv" --trace --rounds 1 >"$out/probe.log"
grep '^trace ' "$out/probe.log" >"$out/routes.txt"
for i in 1 2 3; do
    python -B "$runner" . "$out/hot$i.csv" --seed "$((6700+i))"
    python -B "$runner" . "$out/ring$i.csv" --seed "$((6700+i))" --ring
done
