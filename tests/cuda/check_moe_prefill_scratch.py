# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the op_check-sized caller workspace for each MoE rotation layout."""
import subprocess
import sys

subprocess.run([
    sys.argv[1], "--backend", "cuda", "--suite", "moe-rot", "--mode", "w8a8",
    "--experts", "8", "--topk", "4", "--rows", "1024", "--cols", "2048",
    "--tokens", "16,128,2048", "--moe-rates", "32,33", "--cold-mb", "0",
    "--warmup", "1", "--iters", "1",
], check=True)
