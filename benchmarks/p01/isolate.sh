#!/usr/bin/env bash
# Copy separate CUDA builds so the dynamic linker resolves each shim to its own backend.
set -euo pipefail
root=$(realpath "$1")
cmp "$root/base/libftq.so" "$root/opt/libftq.so"
if cmp -s "$root/base/libftq_cuda.so" "$root/opt/libftq_cuda.so"; then
  echo "Identical backend libraries. Rebuild changed sources before measuring." >&2
  exit 1
fi
for name in base opt; do
  dir="$root/ab/$name"
  mkdir -p "$dir"
  lib="libftq_cuda_$name.so"
  cp -L "$root/$name/libftq_cuda.so" "$dir/$lib"
  cp -L "$root/$name/libftq.so" "$dir/libftq.so.1"
  cp "$root/$name/libftq_bench_shim.so" "$dir/"
  patchelf --set-soname "$lib" "$dir/$lib"
  patchelf --replace-needed libftq_cuda.so.1 "$lib" "$dir/libftq_bench_shim.so"
  ldd "$dir/libftq_bench_shim.so" | grep -F "$dir/$lib"
done
