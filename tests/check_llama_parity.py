# SPDX-License-Identifier: AGPL-3.0-only
"""Check FTQ public API parity across all four llama.cpp backends.

Standalone mode (inside FTQ):
    python3 tests/check_llama_parity.py

Cross-repo mode (checks header classification + llama.cpp backend wiring + tests):
    python3 tests/check_llama_parity.py ../llama.cpp
    python3 ../FTQ/tests/check_llama_parity.py .
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ALL_BACKENDS = ("cpu", "metal", "cuda", "vulkan")
GPU_BACKENDS = ("metal", "cuda", "vulkan")

# Every public symbol matched by HEADER_SPECS must appear in exactly one of
# REQUIRED_IN_BACKENDS or EXEMPT_SYMBOLS. Adding a new public FTQ API/flag/op
# fails this check until it is either wired into llama.cpp or explicitly
# exempted with a rationale.
REQUIRED_IN_BACKENDS: dict[str, set[str]] = {
    # Core precision, flags, weight lifecycle, and dense/row ops (all 4 backends)
    "FTQ_PREC_F32": set(ALL_BACKENDS),
    "FTQ_FLAG_ROT_OUT_128": set(ALL_BACKENDS),
    "FTQ_FLAG_ROW_TILE": set(ALL_BACKENDS),
    "ftq_weight_bind": set(ALL_BACKENDS),
    "ftq_weight_get_info": set(ALL_BACKENDS),
    "ftq_weight_destroy": set(ALL_BACKENDS),
    "ftq_linear": set(ALL_BACKENDS),
    "ftq_get_rows": set(ALL_BACKENDS),
    "ftq_decode": set(ALL_BACKENDS),
    # GPU epilogue / precision / MoE APIs (Metal, CUDA, Vulkan)
    "FTQ_GLU_NONE": set(GPU_BACKENDS),
    "FTQ_GLU_SWIGLU": set(GPU_BACKENDS),
    "FTQ_GLU_GEGLU": set(GPU_BACKENDS),
    "FTQ_GLU_GEGLU_ERF": set(GPU_BACKENDS),
    "FTQ_GLU_SWIGLU_OAI": set(GPU_BACKENDS),
    "FTQ_GLU_SWIGLU_CLAMP": set(GPU_BACKENDS),
    "FTQ_GLU_SITU": set(GPU_BACKENDS),
    "FTQ_MOE_OUT_SLOTS": set(GPU_BACKENDS),
    "FTQ_MOE_OUT_WEIGHTED_REDUCE": set(GPU_BACKENDS),
    "FTQ_PREC_ALLOW_FP16": set(GPU_BACKENDS),
    "FTQ_PREC_ALLOW_W8A8": set(GPU_BACKENDS),
    "ftq_moe_table_create": set(GPU_BACKENDS),
    "ftq_moe_table_get_info": set(GPU_BACKENDS),
    "ftq_moe_table_destroy": set(GPU_BACKENDS),
    "ftq_moe_routed": set(GPU_BACKENDS),
    # Backend-specific interop APIs
    "ftq_ctx_create_cuda": {"cuda"},
    "ftq_ctx_create_metal": {"metal"},
    "ftq_ctx_create_vulkan_with_device": {"vulkan"},
    "ftq_vk_encoder_create": {"vulkan"},
    "ftq_vk_encoder_destroy": {"vulkan"},
    "ftq_vk_encoder_begin": {"vulkan"},
    "ftq_vk_encoder_set_scratch": {"vulkan"},
    "ftq_vk_encoder_end": {"vulkan"},
    "ftq_vk_encoder_retire": {"vulkan"},
}

EXEMPT_SYMBOLS: dict[str, str] = {
    # Scratch-query op codes (used by Vulkan dynamic scratch sizing; CPU/Metal/CUDA manage scratch directly)
    "FTQ_OP_LINEAR": "scratch-query op code; only Vulkan calls ftq_op_check",
    "FTQ_OP_MOE_ROUTED": "scratch-query op code; only Vulkan calls ftq_op_check",
    "FTQ_OP_GET_ROWS": "scratch-query op code; only Vulkan calls ftq_op_check",
    "FTQ_OP_DECODE": "scratch-query op code; only Vulkan calls ftq_op_check",
    "ftq_op_check": "dynamic scratch-size query; only Vulkan uses it directly",
    # Unmapped / internal / offline ops
    "FTQ_OP_MOE_GROUPED": "grouped MoE batch API not mapped to a ggml op",
    "ftq_moe_grouped": "grouped MoE batch API not mapped to a ggml op",
    "FTQ_OP_FWHT128": "low-level primitive invoked internally by FTQ kernels",
    "ftq_fwht128": "low-level primitive invoked internally by FTQ kernels",
    "ftq_fwht128_f32": "low-level primitive invoked internally by FTQ kernels",
    "FTQ_OP_QUANTIZE_ACT": "low-level primitive invoked internally by FTQ kernels",
    "ftq_quantize_act": "low-level primitive invoked internally by FTQ kernels",
    "FTQ_OP_ENCODE": "offline quantization/encoding only",
    "ftq_encode_f32": "offline quantization/encoding only",
    # Diagnostic flag
    "FTQ_PREC_STRICT_I8": "strict-INT8 diagnostic/test flag forbidding fallback",
    # Layout flags handled transparently inside FTQ bind/kernels
    "FTQ_FLAG_ROT_IN_128": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_ROT_BOTH_128": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_VAR_RATE": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_CUSTOM_LUT": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_PASSTHROUGH": "handled transparently inside FTQ bind/kernels",
    # Backend-specific context lifecycle / optional warmup
    "ftq_ctx_create_cpu": "backend-specific context creation (used by CPU and Vulkan host fallback)",
    "ftq_ctx_destroy": "backend-specific context teardown",
    "ftq_ctx_get_info": "backend-specific capability query",
    "ftq_ctx_warmup": "optional warmup helper",
    # Dynamic MoE eviction APIs (llama.cpp uses static MoE tables)
    "ftq_moe_table_update_slot": "dynamic MoE eviction API; llama.cpp uses static MoE tables",
    "ftq_moe_table_evict_slot": "dynamic MoE eviction API; llama.cpp uses static MoE tables",
    # Offline blob/format/FFI view/thread-pool helpers
    "ftq_cpu_get_rows_view": "host FFI view helper",
    "ftq_cpu_decode_view": "host FFI view helper",
    "ftq_cpu_linear_view": "host FFI view helper",
    "ftq_workspace_size": "offline workspace sizing helper",
    "ftq_builtin_lut_int8_scale": "offline/FFI LUT helper",
    "ftq_lut_byte_size": "offline/FFI LUT helper",
    "ftq_tensor_validate": "offline validation helper (FTQ validates on bind)",
    "ftq_tensor_from_sections": "offline tensor constructor",
    "ftq_blob_size": "offline blob serialization helper",
    "ftq_blob_write": "offline blob serialization helper",
    "ftq_blob_read": "offline blob deserialization helper",
    "ftq_blob_read_nocrc": "offline blob deserialization helper",
    "ftq_pool_create": "CPU thread-pool lifecycle helper",
    "ftq_pool_destroy": "CPU thread-pool lifecycle helper",
    "ftq_pool_parallel_for": "CPU thread-pool dispatch helper",
    # Standalone host/mmap interop helpers (llama.cpp owns backend device and buffer handles)
    "ftq_metal_device": "standalone Metal helper; llama.cpp owns MTLDevice",
    "ftq_metal_buffer_from_mmap_file": "standalone Metal mmap helper; llama.cpp owns MTLBuffer",
    "ftq_metal_buffer_from_host_nocopy": "standalone Metal nocopy helper; llama.cpp owns MTLBuffer",
    "ftq_metal_buffer_release": "standalone Metal release helper; llama.cpp owns MTLBuffer",
    "ftq_ctx_create_vulkan": "standalone Vulkan context creator; llama.cpp passes external device",
    "ftq_ctx_create_vulkan_by_uuid": "standalone Vulkan context creator; llama.cpp passes external device",
    "ftq_vulkan_get_device_info": "standalone Vulkan device info query",
}

HEADER_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "include/ftq/ftq.h",
        (
            r"^#define\s+(FTQ_(?:OP|GLU|PREC|MOE_OUT)_\w+)\b",
            r"^FTQ_API\s+\w+\s*\*?\s*(ftq_\w+)\s*\(",
        ),
    ),
    (
        "include/ftq/ftq_format.h",
        (r"^#define\s+(FTQ_FLAG_\w+)\b",),
    ),
    (
        "include/ftq/ftq_cuda.h",
        (r"^FTQ_CUDA_API\s+\w+\s*\*?\s*(ftq_\w+)\s*\(",),
    ),
    (
        "include/ftq/ftq_metal.h",
        (r"^FTQ_METAL_API\s+\w+\s*\*?\s*(ftq_\w+)\s*\(",),
    ),
    (
        "include/ftq/ftq_vulkan.h",
        (r"^FTQ_VULKAN_API\s+\w+\s*\*?\s*(ftq_\w+)\s*\(",),
    ),
)

LLAMA_BACKEND_FILES: dict[str, tuple[str, ...]] = {
    "cpu": ("ggml/src/ggml-cpu/ftq.cpp",),
    "metal": (
        "ggml/src/ggml-metal/ggml-metal-ftq.mm",
        "ggml/src/ggml-metal/ggml-metal-ops.cpp",
        "ggml/src/ggml-metal/ggml-metal-ftq.h",
    ),
    "cuda": (
        "ggml/src/ggml-cuda/ftq.cu",
        "ggml/src/ggml-cuda/fusion.cu",
        "ggml/src/ggml-cuda/ggml-cuda.cu",
        "ggml/src/ggml-cuda/ftq.cuh",
    ),
    "vulkan": (
        "ggml/src/ggml-vulkan/ggml-vulkan-ftq.cpp",
        "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "ggml/src/ggml-vulkan/ggml-vulkan-ftq.h",
    ),
}

GGML_REQUIRED_IN_BACKENDS: dict[str, set[str]] = {
    "GGML_OP_MUL_MAT": set(ALL_BACKENDS),
    "GGML_OP_MUL_MAT_ID": set(ALL_BACKENDS),
    "GGML_OP_GET_ROWS": set(ALL_BACKENDS),
    "GGML_PREC_F32": set(GPU_BACKENDS),
}

REQUIRED_TEST_MARKERS: tuple[str, ...] = (
    "test_get_rows",
    "test_gpu_f32_prec_contract",
    "VIEW+SITU",
    "VIEW+SWIGLU_SPLIT",
    "test_vk_ftq_fusion_contracts",
)


def extract_public_symbols(ftq_root: Path) -> tuple[set[str], list[str]]:
    symbols: set[str] = set()
    errors: list[str] = []
    for rel_path, patterns in HEADER_SPECS:
        header = ftq_root / rel_path
        if not header.is_file():
            errors.append(f"Missing FTQ header: {header}")
            continue
        text = header.read_text(encoding="utf-8")
        for pat in patterns:
            for match in re.finditer(pat, text, re.M):
                symbols.add(match.group(1))
    return symbols, errors


def check_classification(symbols: set[str]) -> list[str]:
    errors: list[str] = []
    overlap = sorted(REQUIRED_IN_BACKENDS.keys() & EXEMPT_SYMBOLS.keys())
    if overlap:
        errors.append(f"Symbols in both REQUIRED_IN_BACKENDS and EXEMPT_SYMBOLS: {', '.join(overlap)}")

    for sym, reason in sorted(EXEMPT_SYMBOLS.items()):
        if not reason.strip():
            errors.append(f"Empty exemption rationale for {sym}")

    classified = REQUIRED_IN_BACKENDS.keys() | EXEMPT_SYMBOLS.keys()
    unclassified = sorted(symbols - classified)
    stale = sorted(classified - symbols)

    if unclassified:
        for sym in unclassified:
            errors.append(
                f"Unclassified public FTQ symbol: {sym} "
                f"(add to REQUIRED_IN_BACKENDS or EXEMPT_SYMBOLS in tests/check_llama_parity.py)"
            )
    if stale:
        for sym in stale:
            errors.append(
                f"Stale symbol in tests/check_llama_parity.py not found in headers: {sym}"
            )
    return errors


_COMMENT_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|(\'(?:\\.|[^\'\\])*\')|(//[^\n]*|/\*[\s\S]*?\*/)'
)


def strip_cpp_comments(text: str) -> str:
    return _COMMENT_RE.sub(lambda m: m.group(1) or m.group(2) or " ", text)


def check_llama_repo(llama_root: Path) -> list[str]:
    errors: list[str] = []
    backend_text: dict[str, str] = {}
    for backend, rel_paths in LLAMA_BACKEND_FILES.items():
        chunks: list[str] = []
        for rel_path in rel_paths:
            path = llama_root / rel_path
            if not path.is_file():
                errors.append(f"Missing llama.cpp backend file: {path}")
                continue
            chunks.append(strip_cpp_comments(path.read_text(encoding="utf-8", errors="replace")))
        backend_text[backend] = "\n".join(chunks)

    for sym, backends in sorted(REQUIRED_IN_BACKENDS.items()):
        pat = re.compile(rf"\b{re.escape(sym)}\b")
        for backend in sorted(backends):
            if not pat.search(backend_text.get(backend, "")):
                errors.append(f"Missing FTQ symbol {sym} in llama.cpp backend '{backend}'")

    for sym, backends in sorted(GGML_REQUIRED_IN_BACKENDS.items()):
        pat = re.compile(rf"\b{re.escape(sym)}\b")
        for backend in sorted(backends):
            if not pat.search(backend_text.get(backend, "")):
                errors.append(f"Missing ggml invariant {sym} in llama.cpp backend '{backend}'")

    test_file = llama_root / "tests/test-ftq.cpp"
    if not test_file.is_file():
        errors.append(f"Missing llama.cpp FTQ test file: {test_file}")
    else:
        test_text = test_file.read_text(encoding="utf-8", errors="replace")
        for marker in REQUIRED_TEST_MARKERS:
            if marker not in test_text:
                errors.append(f"Missing parity test marker '{marker}' in tests/test-ftq.cpp")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check FTQ public API parity with llama.cpp.")
    parser.add_argument(
        "llama_root",
        nargs="?",
        type=Path,
        help="Optional path to llama.cpp checkout to verify all 4 backends and tests.",
    )
    parser.add_argument(
        "--ftq-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to FTQ checkout (defaults to parent of tests/).",
    )
    args = parser.parse_args(argv)

    ftq_root = args.ftq_root.resolve()
    symbols, errors = extract_public_symbols(ftq_root)
    errors.extend(check_classification(symbols))

    if args.llama_root is not None:
        llama_root = args.llama_root.resolve()
        errors.extend(check_llama_repo(llama_root))

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1

    msg = f"FTQ API parity OK: {len(symbols)} public symbols classified"
    if args.llama_root is not None:
        msg += f" ({len(REQUIRED_IN_BACKENDS)} required across backends checked in {args.llama_root})"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
