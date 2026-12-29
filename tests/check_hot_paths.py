# SPDX-License-Identifier: AGPL-3.0-only
"""Flag direct cold API calls in operator bodies. Runtime counters cover helpers."""
from pathlib import Path
import re
import sys

CORE = {
    "src/core/ftq_dispatch.cpp": r"ftq_(?:linear|moe_routed|moe_grouped|get_rows|decode)",
    "src/core/ftq_cpu_backend.cpp": r"cpu_(?:linear|moe_routed|moe_grouped|get_rows|decode)",
}
GGML = {
    "ggml/src/ggml-cpu/ftq.cpp": r"ggml_cpu_ftq_(?:mul_mat\w*|get_rows)",
    "ggml/src/ggml-cuda/ftq.cu": r"ggml_cuda_ftq_(?:mul_mat\w*|get_rows)",
    "ggml/src/ggml-metal/ggml-metal-ftq.mm": r"ggml_metal_ftq_encode\w*",
    "ggml/src/ggml-vulkan/ggml-vulkan-ftq.cpp": r"ggml_vk_ftq_(?:mul_mat\w*|get_rows)",
}
COLD = re.compile(r"\bftq_(?:weight_bind(?:_blob)?|tensor_validate|blob_read\w*|ctx_create_\w+|moe_table_create)\s*\(")


def check(path, names):
    source = path.read_text()
    # These entry points have a column-zero closing brace and no nested functions.
    bodies = re.compile(rf"^\w[\w ]*\s+({names})\s*\([^;{{}}]*\)\s*{{(.*?)^}}", re.M | re.S)
    found = list(bodies.finditer(source))
    if not found:
        raise SystemExit(f"No operator definitions matched in {path}")
    print(f"{path} checked {len(found)} operators")
    for body in found:
        for call in COLD.finditer(body[2]):
            line = source.count("\n", 0, body.start(2) + call.start()) + 1
            yield f"{path}:{line} {body[1]} directly calls {call[0]}"


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    files = GGML if (root / "ggml").is_dir() else CORE
    errors = [error for file, names in files.items() for error in check(root / file, names)]
    if errors:
        raise SystemExit("\n".join(errors))
