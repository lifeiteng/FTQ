#!/usr/bin/env bash
set -euo pipefail
runner=$(dirname "$0")/infer.py
mkdir -p "$1"
for i in 1 2 3; do
    for length in 20 200; do
        for order in normal reverse; do
            flags=()
            if [[ $order == reverse ]]; then flags+=(--reverse-capture); fi
            python -B "$runner" . "$1/$order-$length-$i.csv" --seed "$((6700+i))" \
                --rows 1 --min-calls "$length" "${flags[@]}"
        done
    done
done
for i in 1 2 3; do
    for offset in 1 2 3 4; do
        python -B "$runner" . "$1/shift$offset-200-$i.csv" --seed "$((6700+i))" \
            --rows 1 --min-calls 200 --offset "$offset"
    done
done
for i in 1 2 3; do
    python -B "$runner" . "$1/load-200-$i.csv" --seed "$((6700+i))" \
        --rows 1 --min-calls 200 --reverse-load
done
