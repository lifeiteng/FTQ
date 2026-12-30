#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$1"
for i in 1 2 3 4; do
    builds=(base opt)
    if (( i % 2 == 0 )); then builds=(opt base); fi
    for build in "${builds[@]}"; do
        python -B "$(dirname "$0")/single.py" "$build" "$((6700+i))" "$1/$build-$i.csv"
    done
done
