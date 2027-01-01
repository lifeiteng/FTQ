# SPDX-License-Identifier: AGPL-3.0-only
"""Check FTQ public API parity across all four llama.cpp backends.

Standalone mode (inside FTQ):
    python3 tests/check_llama_parity.py
    python3 tests/check_llama_parity.py --self-test

Cross-repo mode (checks header classification + llama.cpp backend wiring + tests):
    python3 tests/check_llama_parity.py ../llama.cpp
    python3 ../FTQ/tests/check_llama_parity.py .
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import tempfile

ALL_BACKENDS = ("cpu", "metal", "cuda", "vulkan")
GPU_BACKENDS = ("metal", "cuda", "vulkan")

# Every public symbol matched by HEADER_FILES must appear in exactly one of
# REQUIRED_IN_BACKENDS or EXEMPT_SYMBOLS. Adding a new public FTQ API/flag/op
# fails this check until it is either wired into llama.cpp or explicitly
# exempted with a rationale.
REQUIRED_IN_BACKENDS: dict[str, set[str]] = {
    # Core precision, flags, weight lifecycle, diagnostics, and dense/row ops (all 4 backends)
    "FTQ_PREC_F32": set(ALL_BACKENDS),
    "FTQ_FLAG_ROT_OUT_128": set(ALL_BACKENDS),
    "FTQ_FLAG_ROW_TILE": set(ALL_BACKENDS),
    "ftq_weight_bind": set(ALL_BACKENDS),
    "ftq_weight_get_info": set(ALL_BACKENDS),
    "ftq_weight_destroy": set(ALL_BACKENDS),
    "ftq_linear": set(ALL_BACKENDS),
    "ftq_get_rows": set(ALL_BACKENDS),
    "ftq_decode": set(ALL_BACKENDS),
    "ftq_strerror": set(ALL_BACKENDS),
    "ftq_blob_parse_header_bounded": set(ALL_BACKENDS),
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
    # Backend-specific flags, context & scratch interop APIs
    "FTQ_FLAG_ROT_IN_128": {"vulkan"},
    "ftq_ctx_create_cpu": {"cpu", "vulkan"},
    "ftq_ctx_create_cuda": {"cuda"},
    "ftq_ctx_create_metal": {"metal"},
    "ftq_ctx_create_vulkan_with_device": {"vulkan"},
    "ftq_vk_encoder_create": {"vulkan"},
    "ftq_vk_encoder_destroy": {"vulkan"},
    "ftq_vk_encoder_begin": {"vulkan"},
    "ftq_vk_encoder_set_scratch": {"vulkan"},
    "ftq_vk_encoder_end": {"vulkan"},
    "ftq_vk_encoder_retire": {"vulkan"},
    "FTQ_OP_LINEAR": {"vulkan"},
    "FTQ_OP_MOE_ROUTED": {"vulkan"},
    "FTQ_OP_DECODE": {"vulkan"},
    "ftq_op_check": {"vulkan"},
}

EXEMPT_SYMBOLS: dict[str, str] = {
    # Scratch-query op code not queried by llama.cpp
    "FTQ_OP_GET_ROWS": "scratch-query op code not queried by llama.cpp backends",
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
    "FTQ_FLAG_ROT_BOTH_128": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_VAR_RATE": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_CUSTOM_LUT": "handled transparently inside FTQ bind/kernels",
    "FTQ_FLAG_PASSTHROUGH": "handled transparently inside FTQ bind/kernels",
    # Backend-specific context lifecycle / optional warmup
    "ftq_ctx_destroy": "backend-specific context teardown",
    "ftq_ctx_get_info": "backend-specific capability query",
    "ftq_ctx_warmup": "optional warmup helper",
    # Dynamic MoE eviction APIs (llama.cpp uses static MoE tables)
    "ftq_moe_table_update_slot": "dynamic MoE eviction API; llama.cpp uses static MoE tables",
    "ftq_moe_table_evict_slot": "dynamic MoE eviction API; llama.cpp uses static MoE tables",
    # Offline blob/format/FFI view/builtin-LUT/thread-pool helpers
    "ftq_cpu_get_rows_view": "host FFI view helper",
    "ftq_cpu_decode_view": "host FFI view helper",
    "ftq_cpu_linear_view": "host FFI view helper",
    "ftq_workspace_size": "offline workspace sizing helper",
    "ftq_builtin_lut_int8_scale": "offline/FFI LUT helper",
    "ftq_builtin_lut_int8_1024": "offline/FFI builtin LUT helper",
    "ftq_builtin_lut_int8_512": "offline/FFI builtin LUT helper",
    "ftq_builtin_lut_fp16_1024": "offline/FFI builtin LUT helper",
    "ftq_builtin_lut_fp16_512": "offline/FFI builtin LUT helper",
    "ftq_builtin_lut_e2m1_1024": "offline/FFI builtin LUT helper",
    "ftq_builtin_lut_resolve": "offline/FFI builtin LUT resolver",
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
    # ftq_format.h metadata/inspection/encoding helpers
    "ftq_abi_version": "library version query (header macro FTQ_ABI_VERSION is checked)",
    "ftq_version_string": "library version query helper",
    "ftq_cpu_features": "standalone CPU feature query helper",
    "ftq_format_init": "offline format descriptor initializer",
    "ftq_rate_info": "offline rate-table inspection helper",
    "ftq_pt_class_validate": "offline PT class validation helper",
    "ftq_format_validate": "offline format validation helper",
    "ftq_encode_sizes": "offline encoding size helper",
    "ftq_blob_parse_header": "unbounded header parser (backends use ftq_blob_parse_header_bounded)",
    "ftq_moe_class_desc_from_header": "offline MoE class descriptor helper",
    "ftq_inspect_blob": "offline blob inspection helper",
    "ftq_inspect_span": "offline span inspection helper",
    "ftq_inspect_bundle": "offline bundle inspection helper",
    # Standalone host/mmap interop helpers (llama.cpp owns backend device and buffer handles)
    "ftq_metal_device": "standalone Metal helper; llama.cpp owns MTLDevice",
    "ftq_metal_buffer_from_mmap_file": "standalone Metal mmap helper; llama.cpp owns MTLBuffer",
    "ftq_metal_buffer_from_host_nocopy": "standalone Metal nocopy helper; llama.cpp owns MTLBuffer",
    "ftq_metal_buffer_release": "standalone Metal release helper; llama.cpp owns MTLBuffer",
    "ftq_ctx_create_vulkan": "standalone Vulkan context creator; llama.cpp passes external device",
    "ftq_ctx_create_vulkan_by_uuid": "standalone Vulkan context creator; llama.cpp passes external device",
    "ftq_vulkan_get_device_info": "standalone Vulkan device info query",
    # WebGPU backend is outside llama.cpp's 4-backend scope (CPU/Metal/CUDA/Vulkan)
    "ftq_ctx_create_webgpu": "WebGPU backend outside llama.cpp 4-backend scope",
    "ftq_ctx_create_webgpu_selected": "WebGPU backend outside llama.cpp 4-backend scope",
    "ftq_ctx_create_webgpu_with_device": "WebGPU backend outside llama.cpp 4-backend scope",
    "ftq_webgpu_device": "WebGPU backend outside llama.cpp 4-backend scope",
    "ftq_webgpu_queue": "WebGPU backend outside llama.cpp 4-backend scope",
    "ftq_webgpu_features": "WebGPU backend outside llama.cpp 4-backend scope",
}

HEADER_FILES: tuple[str, ...] = (
    "include/ftq/ftq.h",
    "include/ftq/ftq_format.h",
    "include/ftq/ftq_cuda.h",
    "include/ftq/ftq_metal.h",
    "include/ftq/ftq_vulkan.h",
    "include/ftq/ftq_webgpu.h",
)

MACRO_RE = re.compile(r"^\s*#\s*define\s+(FTQ_(?:OP|GLU|PREC|MOE_OUT|FLAG)_\w+)\b", re.M)
PP_DEFINE_LINE_RE = re.compile(r"^\s*#\s*define\b[^\n]*", re.M)
API_DECL_RE = re.compile(r"\bFTQ(?:_(?:CUDA|METAL|VULKAN|WEBGPU))?_API\b([^;]+);")
FN_NAME_RE = re.compile(r"\b(ftq_\w+)\s*\(")
RAW_STR_PREFIX_RE = re.compile(r'(?:u8|u|U|L)?R"([^\s()\\]{0,16})\(')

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

REQUIRED_TEST_CALLS: tuple[str, ...] = (
    "test_get_rows",
    "test_gpu_f32_prec_contract",
    "test_vk_ftq_fusion_contracts",
    "test_ftq_fused_situ",
    "test_ftq_fused_view_glu",
)

REQUIRED_TEST_LABELS: tuple[str, ...] = (
    "VIEW+SITU",
    "VIEW+SWIGLU_SPLIT",
)

_LINE_SPLICE_RE = re.compile(r"\\\r?\n")
_DELETER_APIS = frozenset({"ftq_weight_destroy", "ftq_moe_table_destroy"})
_STR_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"')
_VK_DEVICE_API_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ftq_get_rows(fctx, ...)", re.compile(r"\bftq_get_rows\s*\(\s*fctx\s*,")),
    ("ftq_decode(fctx, ...)", re.compile(r"\bftq_decode\s*\(\s*fctx\s*,")),
    ("ftq_weight_bind(ds->ftq_ctx_handle, ...)", re.compile(r"\bftq_weight_bind\s*\(\s*ds->ftq_ctx_handle\s*,")),
)
E2M1_SUPPORTED_GPU_FILES: tuple[str, ...] = (
    "src/vulkan/ftq_vulkan_tensor.cpp",
    "src/vulkan/ftq_vulkan_moe.cpp",
    "src/webgpu/ftq_webgpu_context.cpp",
)
NON_E2M1_GPU_GUARD_FILES: tuple[str, ...] = ()
_PT_IF_RE = re.compile(r"if\s*\(([^;{]*?\bFTQ_FLAG_PASSTHROUGH\b[^;{]*)\)")


def scan_cpp(text: str, strip_strings: bool) -> str:
    """Linear C/C++ scanner that folds line splices and strips comments (and optionally strings/chars)."""
    s = _LINE_SPLICE_RE.sub("", text)
    n = len(s)
    i = 0
    out: list[str] = []
    while i < n:
        ch = s[i]
        nxt = s[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and s[i] != "\n":
                i += 1
            out.append(" ")
            if i < n:
                out.append("\n")
                i += 1
            continue

        # Block comment
        if ch == "/" and nxt == "*":
            end = s.find("*/", i + 2)
            out.append(" ")
            i = n if end == -1 else end + 2
            continue

        # C++ raw string literal: [u8|u|U|L]R"delim(...)delim"
        if ch in ("R", "u", "U", "L"):
            m = RAW_STR_PREFIX_RE.match(s, i)
            if m and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_")):
                delim = m.group(1)
                close_tok = ")" + delim + '"'
                end = s.find(close_tok, m.end())
                lit_end = n if end == -1 else end + len(close_tok)
                if strip_strings:
                    out.append(" ")
                else:
                    out.append(s[i:lit_end])
                i = lit_end
                continue

        # Regular string or char literal
        if ch == '"' or ch == "'":
            quote = ch
            j = i + 1
            while j < n:
                cj = s[j]
                if cj == "\\" and j + 1 < n:
                    j += 2
                    continue
                if cj == quote:
                    j += 1
                    break
                j += 1
            if strip_strings:
                out.append(" ")
            else:
                out.append(s[i:j])
            i = j
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def strip_cpp_comments(text: str) -> str:
    return scan_cpp(text, strip_strings=False)


def strip_cpp_code_only(text: str) -> str:
    return scan_cpp(text, strip_strings=True)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def extract_public_symbols(ftq_root: Path) -> tuple[set[str], list[str]]:
    symbols: set[str] = set()
    errors: list[str] = []
    for rel_path in HEADER_FILES:
        header = ftq_root / rel_path
        if not header.is_file():
            errors.append(f"Missing FTQ header: {header}")
            continue
        clean = strip_cpp_comments(header.read_text(encoding="utf-8"))
        for match in MACRO_RE.finditer(clean):
            symbols.add(match.group(1))
        no_defines = PP_DEFINE_LINE_RE.sub("", clean)
        for match in API_DECL_RE.finditer(no_defines):
            decl_body = match.group(1)
            for declarator in _split_top_level_commas(decl_body):
                declarator = declarator.strip()
                if not declarator:
                    continue
                fn_match = FN_NAME_RE.search(declarator)
                if not fn_match:
                    errors.append(f"Unparseable FTQ API declarator in {rel_path}: {declarator}")
                    continue
                symbols.add(fn_match.group(1))
    return symbols, errors


def check_classification(
    symbols: set[str],
    required_map: dict[str, set[str]] = REQUIRED_IN_BACKENDS,
    exempt_map: dict[str, str] = EXEMPT_SYMBOLS,
) -> list[str]:
    errors: list[str] = []
    overlap = sorted(required_map.keys() & exempt_map.keys())
    if overlap:
        errors.append(f"Symbols in both REQUIRED_IN_BACKENDS and EXEMPT_SYMBOLS: {', '.join(overlap)}")

    for sym, backends in sorted(required_map.items()):
        if not backends:
            errors.append(f"Empty backend set in REQUIRED_IN_BACKENDS for {sym}")
        invalid = sorted(backends - set(ALL_BACKENDS))
        if invalid:
            errors.append(f"Unknown backends for {sym}: {', '.join(invalid)}")

    for sym, reason in sorted(exempt_map.items()):
        if not reason.strip():
            errors.append(f"Empty exemption rationale for {sym}")

    classified = required_map.keys() | exempt_map.keys()
    unclassified = sorted(symbols - classified)
    stale = sorted(classified - symbols)

    for sym in unclassified:
        errors.append(
            f"Unclassified public FTQ symbol: {sym} "
            f"(add to REQUIRED_IN_BACKENDS or EXEMPT_SYMBOLS in tests/check_llama_parity.py)"
        )
    for sym in stale:
        errors.append(
            f"Stale symbol in tests/check_llama_parity.py not found in headers: {sym}"
        )
    return errors


def _symbol_present(sym: str, code: str) -> bool:
    if sym in _DELETER_APIS:
        return re.search(rf"\b{re.escape(sym)}\b", code) is not None
    if sym.startswith("ftq_"):
        return re.search(rf"\b{re.escape(sym)}\s*\(", code) is not None
    return re.search(rf"\b{re.escape(sym)}\b", code) is not None


def _has_test_call(fn: str, test_code: str) -> bool:
    def_re = re.compile(rf"\b(?:static\s+)?(?:bool|void|int|auto)\s+{re.escape(fn)}\s*\(")
    stripped = def_re.sub(" ", test_code)
    return re.search(rf"\b{re.escape(fn)}\s*\(", stripped) is not None


def check_llama_repo(llama_root: Path) -> list[str]:
    errors: list[str] = []
    backend_code: dict[str, str] = {}
    file_code: dict[str, str] = {}
    for backend, rel_paths in LLAMA_BACKEND_FILES.items():
        chunks: list[str] = []
        for rel_path in rel_paths:
            path = llama_root / rel_path
            if not path.is_file():
                errors.append(f"Missing llama.cpp backend file: {path}")
                continue
            cleaned = strip_cpp_code_only(path.read_text(encoding="utf-8", errors="replace"))
            file_code[rel_path] = cleaned
            chunks.append(cleaned)
        backend_code[backend] = "\n".join(chunks)

    for sym, backends in sorted(REQUIRED_IN_BACKENDS.items()):
        for backend in sorted(backends):
            if not _symbol_present(sym, backend_code.get(backend, "")):
                errors.append(f"Missing FTQ symbol {sym} in llama.cpp backend '{backend}'")

    # Ensure Vulkan retains device-side calls (not only host/CPU fallback contexts).
    vk_ftq_code = file_code.get("ggml/src/ggml-vulkan/ggml-vulkan-ftq.cpp", "")
    if vk_ftq_code:
        for label, pat in _VK_DEVICE_API_PATTERNS:
            if pat.search(vk_ftq_code) is None:
                errors.append(f"Missing device-side {label} call in ggml/src/ggml-vulkan/ggml-vulkan-ftq.cpp")

    for sym, backends in sorted(GGML_REQUIRED_IN_BACKENDS.items()):
        for backend in sorted(backends):
            if not _symbol_present(sym, backend_code.get(backend, "")):
                errors.append(f"Missing ggml invariant {sym} in llama.cpp backend '{backend}'")

    test_file = llama_root / "tests/test-ftq.cpp"
    if not test_file.is_file():
        errors.append(f"Missing llama.cpp FTQ test file: {test_file}")
    else:
        raw_test = test_file.read_text(encoding="utf-8", errors="replace")
        test_code = strip_cpp_code_only(raw_test)
        test_no_comments = strip_cpp_comments(raw_test)
        test_strings = [m.group(0) for m in _STR_LITERAL_RE.finditer(test_no_comments)]
        for fn in REQUIRED_TEST_CALLS:
            if not _has_test_call(fn, test_code):
                errors.append(f"Missing parity test call '{fn}(' in tests/test-ftq.cpp")
        for label in REQUIRED_TEST_LABELS:
            if not any(label in lit for lit in test_strings):
                errors.append(f"Missing parity test label '\"{label}\"' in tests/test-ftq.cpp")

    return errors


def check_ftq_backend_guards(ftq_root: Path) -> list[str]:
    """Ensure E2M1-supported GPU backends do not reject FTQ_LUT_E2M1_1024 alongside FTQ_FLAG_PASSTHROUGH."""
    errors: list[str] = []
    disp_path = ftq_root / "src/core/ftq_dispatch.cpp"
    if disp_path.is_file():
        disp_code = strip_cpp_code_only(disp_path.read_text(encoding="utf-8", errors="replace"))
        if "supports_e2m1_lut" not in disp_code or "hdr64_has_e2m1_lut" not in disp_code:
            errors.append("Missing supports_e2m1_lut / hdr64_has_e2m1_lut guards in src/core/ftq_dispatch.cpp")
    for rel_path in E2M1_SUPPORTED_GPU_FILES:
        path = ftq_root / rel_path
        if not path.is_file():
            continue
        code = strip_cpp_code_only(path.read_text(encoding="utf-8", errors="replace"))
        pt_ifs = list(_PT_IF_RE.finditer(code))
        if not pt_ifs:
            errors.append(f"Expected FTQ_FLAG_PASSTHROUGH guard in {rel_path}")
            continue
        for m in pt_ifs:
            if "is_lut_e2m1" in m.group(1):
                line = code.count("\n", 0, m.start()) + 1
                errors.append(
                    f"Stale is_lut_e2m1 rejection guard alongside FTQ_FLAG_PASSTHROUGH at {rel_path}:{line}"
                )
    for rel_path in NON_E2M1_GPU_GUARD_FILES:
        path = ftq_root / rel_path
        if not path.is_file():
            continue
        code = strip_cpp_code_only(path.read_text(encoding="utf-8", errors="replace"))
        pt_ifs = list(_PT_IF_RE.finditer(code))
        if not pt_ifs:
            errors.append(f"Expected FTQ_FLAG_PASSTHROUGH guard in {rel_path}")
            continue
        for m in pt_ifs:
            if "is_lut_e2m1" not in m.group(1):
                line = code.count("\n", 0, m.start()) + 1
                errors.append(
                    f"Missing is_lut_e2m1 guard alongside FTQ_FLAG_PASSTHROUGH at {rel_path}:{line}"
                )
    return errors


def _run_self_test() -> int:
    failures: list[str] = []

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    with tempfile.TemporaryDirectory(prefix="ftq_parity_selftest_") as td:
        tmp = Path(td)
        hdr_dir = tmp / "ftq" / "include" / "ftq"
        hdr_dir.mkdir(parents=True)
        for rel_path in HEADER_FILES:
            (tmp / "ftq" / rel_path).write_text("", encoding="utf-8")

        # 1. Unclassified const-qualified API in ftq.h must fail
        (hdr_dir / "ftq.h").write_text("  FTQ_API const char *ftq_fake_const_api(void);\n", encoding="utf-8")
        syms, errs = extract_public_symbols(tmp / "ftq")
        expect(not errs, f"unexpected parse errors (const API): {errs}")
        expect("ftq_fake_const_api" in syms, f"const API missed: {syms}")
        cls_errs = check_classification(syms)
        expect(any("ftq_fake_const_api" in e for e in cls_errs), f"unclassified const API passed: {cls_errs}")

        # 2. Unclassified API in ftq_format.h must fail
        (hdr_dir / "ftq.h").write_text("", encoding="utf-8")
        (hdr_dir / "ftq_format.h").write_text("FTQ_API void ftq_fake_fmt_api(void);\n", encoding="utf-8")
        syms, errs = extract_public_symbols(tmp / "ftq")
        expect(not errs and "ftq_fake_fmt_api" in syms, f"ftq_format API missed: {syms} {errs}")
        cls_errs = check_classification(syms)
        expect(any("ftq_fake_fmt_api" in e for e in cls_errs), f"unclassified fmt API passed: {cls_errs}")

        # 3. extern-qualified API & comma-separated declarators must be extracted
        (hdr_dir / "ftq_format.h").write_text("", encoding="utf-8")
        (hdr_dir / "ftq.h").write_text(
            "extern FTQ_API int ftq_extern_api(void);\n"
            "FTQ_API void ftq_weight_destroy(ftq_weight *), ftq_comma_api(void);\n",
            encoding="utf-8",
        )
        syms, errs = extract_public_symbols(tmp / "ftq")
        expect(not errs, f"unexpected parse errors (extern/comma): {errs}")
        expect("ftq_extern_api" in syms, f"extern FTQ_API missed: {syms}")
        expect("ftq_comma_api" in syms, f"comma declarator missed: {syms}")

        # 4. String literal, C++ raw string, and line-spliced comment must NOT satisfy backend checks
        llama_dir = tmp / "llama"
        for rel_paths in LLAMA_BACKEND_FILES.values():
            for rel_path in rel_paths:
                p = llama_dir / rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("", encoding="utf-8")
        (llama_dir / "ggml/src/ggml-metal/ggml-metal-ftq.mm").write_text(
            'const char *s = "ftq_get_rows()";\n'
            'const char *r = R"msg("ftq_get_rows()" failed)msg";\n'
            '// removed \\\nftq_get_rows();\n',
            encoding="utf-8",
        )
        # 5. Vulkan host fallback alone (get_host_cpu_ctx() / cpu_ctx / host_ctx) must NOT satisfy device-side calls
        (llama_dir / "ggml/src/ggml-vulkan/ggml-vulkan-ftq.cpp").write_text(
            "ftq_get_rows(get_host_cpu_ctx(), &cpu_cmd, host_w, &gop);\n"
            "ftq_decode(cpu_ctx, &cpu_cmd, host_w, &dop);\n"
            "ftq_weight_bind(host_ctx, &bd, &raw);\n",
            encoding="utf-8",
        )
        # 6. Function definitions alone (including auto trailing return, and commented labels) must NOT satisfy test calls
        test_path = llama_dir / "tests/test-ftq.cpp"
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_text(
            'static auto test_get_rows(int x) -> bool { return x == 0; }\n'
            '// "VIEW+SITU"\n'
            'static bool test_gpu_f32_prec_contract(int x) { return x == 0; }\n'
            '// "VIEW+SWIGLU_SPLIT"\n'
            'static bool test_vk_ftq_fusion_contracts(int x) { return x == 0; }\n'
            'static bool test_ftq_fused_situ(int x) { return x == 0; }\n'
            'static bool test_ftq_fused_view_glu(int x) { return x == 0; }\n',
            encoding="utf-8",
        )
        l_errs = check_llama_repo(llama_dir)
        expect(any("ftq_get_rows" in e and "'metal'" in e for e in l_errs), f"string/raw/splice bypass: {l_errs}")
        expect(any("device-side ftq_get_rows(fctx, ...)" in e for e in l_errs), f"vulkan host get_rows masked device path: {l_errs}")
        expect(any("device-side ftq_decode(fctx, ...)" in e for e in l_errs), f"vulkan host decode masked device path: {l_errs}")
        expect(any("device-side ftq_weight_bind(ds->ftq_ctx_handle, ...)" in e for e in l_errs), f"vulkan host bind masked device path: {l_errs}")
        expect(any("test_get_rows(" in e for e in l_errs), f"auto test definition satisfied call check: {l_errs}")
        expect(any("test_ftq_fused_situ(" in e for e in l_errs), f"test_ftq_fused_situ definition satisfied call check: {l_errs}")
        expect(any('"VIEW+SITU"' in e for e in l_errs), f"commented test label passed: {l_errs}")

        # 7. Empty backend set must fail
        e_errs = check_classification({"ftq_x"}, required_map={"ftq_x": set()}, exempt_map={})
        expect(any("Empty backend set" in e for e in e_errs), f"empty backend set passed: {e_errs}")

        # 8. Stale is_lut_e2m1 rejection guard alongside FTQ_FLAG_PASSTHROUGH in E2M1-supported GPU backend must fail
        vk_file = tmp / "ftq" / "src/vulkan/ftq_vulkan_tensor.cpp"
        vk_file.parent.mkdir(parents=True, exist_ok=True)
        vk_file.write_text(
            "int bind() { if ((layout.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u || is_lut_e2m1(k)) return -8; return 0; }\n",
            encoding="utf-8",
        )
        g_errs = check_ftq_backend_guards(tmp / "ftq")
        expect(
            any("Stale is_lut_e2m1 rejection guard" in e and "ftq_vulkan_tensor.cpp" in e for e in g_errs),
            f"stale E2M1 backend rejection guard passed: {g_errs}",
        )

    if failures:
        for msg in failures:
            print(f"SELF-TEST FAIL: {msg}", file=sys.stderr)
        return 1
    print("check_llama_parity.py --self-test OK (8/8 negative invariants enforced)")
    return 0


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
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in negative invariant checks and exit.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    ftq_root = args.ftq_root.resolve()
    symbols, errors = extract_public_symbols(ftq_root)
    errors.extend(check_classification(symbols))
    errors.extend(check_ftq_backend_guards(ftq_root))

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
