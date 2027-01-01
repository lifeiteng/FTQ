# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""
FTQ — Flexible Trellis Quantization (Python Bindings over libftq C11 ABI + PyTorch/Triton GPU Encoder)

Zero-copy buffer protocol for NumPy arrays (GIL released across native C calls via ctypes.CDLL),
plus optional PyTorch + Triton/MPS accelerated GPU encoder (`ftq.encode_torch`).
"""

from __future__ import annotations

import ctypes
import operator
import os
import platform
import threading
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Literal, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Constants matching include/ftq/ftq.h
# ---------------------------------------------------------------------------

FTQ_ABI_VERSION = 1
FTQ_FORMAT_VERSION = 1
FTQ_VERSION_MAJOR = 0
FTQ_VERSION_MINOR = 1
FTQ_VERSION_PATCH = 0
FTQ1_WIRE_HEADER_SIZE = 64
FTQ1_WIRE_FORMAT_SIZE = 32

FTQ_TILE_DIM = 16
FTQ_TILE_WEIGHTS = 256
FTQ_ROW_TILE_COLS = 128
FTQ_TRELLIS_L = 16
FTQ_TRELLIS_V = 2
FTQ_FIB_HASH = 0x61C88647
FTQ_LUT_MAX_ENTRIES = 1024
FTQ_LUT_FIB1024 = 1024
FTQ_LUT_FIB512 = 512
FTQ_FWHT_BLOCK = 128

FTQ_RATE_Q3_MIN = 8
FTQ_RATE_Q3_MAX = 64
FTQ_FINE_BITS_MAX = 6
FTQ_MAGIC_U32 = 0x31515446

FTQ_OK = 0
FTQ_ERROR_INVALID_ARG = -1
FTQ_ERROR_ABI_MISMATCH = -2
FTQ_ERROR_BAD_RATE = -3
FTQ_ERROR_BAD_SHAPE = -4
FTQ_ERROR_BUFFER_TOO_SMALL = -5
FTQ_ERROR_BAD_ALIGNMENT = -6
FTQ_ERROR_CORRUPT = -7
FTQ_ERROR_UNSUPPORTED = -8
FTQ_ERROR_OUT_OF_MEMORY = -9
FTQ_ERROR_BACKEND = -10
FTQ_ERROR_IO = -11
FTQ_ERROR_CAPTURE_UNSAFE = -12
FTQ_ERROR_SCRATCH_TOO_SMALL = -13
FTQ_ERROR_STALE_GENERATION = -14
FTQ_ERROR_CLASS_MISMATCH = -15

FTQ_BACKEND_CPU = 1
FTQ_BACKEND_CUDA = 2
FTQ_BACKEND_METAL = 3
FTQ_BACKEND_VULKAN = 4
FTQ_BACKEND_WEBGPU = 5

FTQ_DTYPE_NONE = 0
FTQ_DTYPE_F32 = 1
FTQ_DTYPE_F16 = 2
FTQ_DTYPE_I8 = 3
FTQ_DTYPE_BLOCK_I8 = 4
FTQ_DTYPE_I32 = 5
FTQ_DTYPE_U32 = 6

FTQ_DOMAIN_LOGICAL = 0
FTQ_DOMAIN_STORED = 1

FTQ_PREC_F32 = 0
FTQ_PREC_ALLOW_FP16 = 1 << 0
FTQ_PREC_ALLOW_W8A8 = 1 << 1
FTQ_PREC_STRICT_I8 = 1 << 2

FTQ_EXEC_MODE_SHIFT = 4
FTQ_EXEC_MODE_MASK = 3 << FTQ_EXEC_MODE_SHIFT
FTQ_EXEC_AUTO = 0 << FTQ_EXEC_MODE_SHIFT
FTQ_EXEC_DECODE = 1 << FTQ_EXEC_MODE_SHIFT
FTQ_EXEC_PREFILL = 2 << FTQ_EXEC_MODE_SHIFT

FTQ_BUF_UNSIZED = 0xFFFFFFFFFFFFFFFF

FTQ_CMD_DEFAULT = 0
FTQ_CMD_MTL_CONCURRENT = 1 << 0
FTQ_CMD_DEBUG_ASSERT_GRAPH = 1 << 1

FTQ_CAP_W8A8 = 1 << 0
FTQ_CAP_FP16_MMA = 1 << 1
FTQ_CAP_UMA = 1 << 2
FTQ_CAP_MOE_DYNAMIC = 1 << 3
FTQ_CAP_MOE_GROUPED = 1 << 4
FTQ_CAP_MOE_WEIGHTED_REDUCE = 1 << 5
FTQ_CAP_EPILOGUE = 1 << 6
FTQ_CAP_GRAPH_CAPTURE_SAFE = 1 << 7

FTQ_CPU_SCALAR = 1 << 0
FTQ_CPU_NEON = 1 << 1
FTQ_CPU_AVX2 = 1 << 2
FTQ_CPU_AVX512 = 1 << 3
FTQ_CPU_F16C = 1 << 4

FTQ_BIND_DEFAULT = 0
FTQ_BIND_VERIFY_CRC = 1 << 0
FTQ_BIND_COPY = 1 << 1
FTQ_BIND_FROM_SECTIONS = 1 << 2
FTQ_BIND_FROM_HOST_TENSOR = 1 << 3

FTQ_WEIGHT_CAP_W8A8_ELIGIBLE = 1 << 0
FTQ_WEIGHT_CAP_FP16_SAFE = 1 << 1
FTQ_WEIGHT_CAP_ROW_TILE = 1 << 2
FTQ_WEIGHT_CAP_PASSTHROUGH = 1 << 3
FTQ_WEIGHT_CAP_PT_EXACT_I8 = 1 << 4
FTQ_WEIGHT_CAP_PT_APPROX_W8A8 = 1 << 5

FTQ_MOE_TABLE_STATIC = 0
FTQ_MOE_TABLE_DYNAMIC = 1
FTQ_MOE_TABLE_OPT_PT_W8A8 = 1 << 0

FTQ_MOE_CAP_W8A8_ELIGIBLE = 1 << 0
FTQ_MOE_CAP_PACKED_GLU_PREFILL = 1 << 1
FTQ_MOE_CAP_SHARED_ROT_IN = 1 << 2
FTQ_MOE_CAP_SHARED_ROT_OUT = 1 << 3
FTQ_MOE_CAP_WEIGHTED_REDUCE = 1 << 4
FTQ_MOE_CAP_DYNAMIC = 1 << 5

FTQ_MAX_BUNDLE_PARTS = 8

FTQ_INSPECT_DEFAULT = 0
FTQ_INSPECT_VERIFY_CRC = 1 << 0
FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE = 1 << 1
FTQ_INSPECT_REQUIRE_UNIFORM_CLASS = 1 << 2

FTQ_GLU_NONE = 0
FTQ_GLU_SWIGLU = 1
FTQ_GLU_GEGLU = 2
FTQ_GLU_GEGLU_ERF = 3
FTQ_GLU_SWIGLU_OAI = 4
FTQ_GLU_SWIGLU_CLAMP = 5
FTQ_GLU_SITU = 6

FTQ_EPI_DEFAULT = 0
FTQ_EPI_PACKED_GATE_UP = 1 << 0
FTQ_EPI_PACKED_SWAPPED = 1 << 1
FTQ_EPI_EXT_UP = 1 << 2
FTQ_EPI_CUSTOM_ALPHA = 1 << 3
FTQ_EPI_CUSTOM_LIMIT = 1 << 4

FTQ_BIAS_NONE = 0
FTQ_BIAS_BCAST = 1
FTQ_BIAS_FULL = 2
FTQ_BIAS_EXPERT = 3

FTQ_MOE_OUT_SLOTS = 0
FTQ_MOE_OUT_WEIGHTED_REDUCE = 1

FTQ_MOE_DEFAULT = 0
FTQ_MOE_SKIP_MISSING = 1 << 0
FTQ_MOE_KEEP_ROT_OUT = 1 << 1
FTQ_MOE_MISSING_IS_ERROR = 1 << 2

FTQ_MOE_STATUS_BAD_HEADER = 1 << 0
FTQ_MOE_STATUS_CLASS_MISMATCH = 1 << 1
FTQ_MOE_STATUS_OOB_INDEX = 1 << 2
FTQ_MOE_STATUS_MISSING_SLOT = 1 << 3

FTQ_ROUTE_DOMAIN_DEVICE_CSR = 0
FTQ_ROUTE_DOMAIN_HOST_CSR = 1

FTQ_GET_ROWS_DEFAULT = 0
FTQ_GET_ROWS_STRICT_OOB = 1 << 0

FTQ_PATH_F32 = 1
FTQ_PATH_FP16_MMA = 2
FTQ_PATH_W8A8_MMA = 3
FTQ_PATH_PACKED_GLU = 4
FTQ_PATH_WEIGHTED_REDUCE = 5
FTQ_PATH_GROUPED_CSR = 6
FTQ_PATH_ROW_TILE = 7
FTQ_PATH_PASSTHROUGH_F32 = 8
FTQ_PATH_PASSTHROUGH_FP16_MMA = 9
FTQ_PATH_PASSTHROUGH_W8A8_MMA = 10
FTQ_PATH_PASSTHROUGH_NATIVE = 11

FTQ_FLAG_ROT_IN_128 = 1 << 0
FTQ_FLAG_ROT_OUT_128 = 1 << 1
FTQ_FLAG_ROT_BOTH_128 = FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128
FTQ_FLAG_VAR_RATE = 1 << 2
FTQ_FLAG_CUSTOM_LUT = 1 << 3
FTQ_FLAG_ROW_TILE = 1 << 4
FTQ_FLAG_PASSTHROUGH = 1 << 5
FTQ_HAS_ROW_TILE = 1
FTQ_HAS_PASSTHROUGH = 1
FTQ_HAS_PACKED_E2M1_LUT = 1

FTQ_PT_E2M1_MXFP4 = 0x10
FTQ_PT_E2M1_NVFP4_MUL = 0x11
FTQ_PT_E2M1_NVFP4_DIV = 0x12
FTQ_PT_E4M3_FP8 = 0x20

FTQ_LUT_INT8_1024 = 0
FTQ_LUT_INT8_512 = 1
FTQ_LUT_FP16_1024 = 2
FTQ_LUT_FP16_512 = 3
FTQ_LUT_E2M1_1024 = 4
FTQ_LUT_DEFAULT = 0xFF
FTQ_DEFAULT_REFINE_ITERS = 32
FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 = 44  # >= 5.500 bpw defaults to FTQ_LUT_FP16_1024
FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3 = 19  # unrotated <= 2.375 bpw defaults to FTQ_LUT_E2M1_1024
FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3 = 0     # rotated defaults stay INT8_1024 below 5.5 bpw


def default_lut_kind_for(flags: int, rate_q3: int) -> int:
    """Return canonical default built-in LUT kind for `(flags, rate_q3)` matching C `ftq_default_lut_kind_for`."""
    rq = int(rate_q3)
    if rq >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3:
        return FTQ_LUT_FP16_1024
    e2m1_max = (
        FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3
        if (int(flags) & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128))
        else FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3
    )
    return FTQ_LUT_E2M1_1024 if FTQ_RATE_Q3_MIN <= rq <= e2m1_max else FTQ_LUT_INT8_1024


def default_lut_kind(rate_q3: int) -> int:
    """Return canonical default built-in LUT kind for unrotated `rate_q3` matching C `ftq_default_lut_kind`."""
    return default_lut_kind_for(0, rate_q3)


def _infer_custom_lut_kind(custom_lut: Union[np.ndarray, memoryview]) -> int:
    cl_arr = np.asarray(custom_lut)
    if cl_arr.dtype == np.uint8 and cl_arr.shape == (FTQ_LUT_FIB1024,):
        return FTQ_LUT_E2M1_1024
    if cl_arr.dtype == np.float16:
        return FTQ_LUT_FP16_512 if cl_arr.ndim >= 1 and cl_arr.shape[0] == FTQ_LUT_FIB512 else FTQ_LUT_FP16_1024
    return FTQ_LUT_INT8_512 if cl_arr.ndim >= 1 and cl_arr.shape[0] == FTQ_LUT_FIB512 else FTQ_LUT_INT8_1024

FTQ_LUT_ID_CUSTOM = 0
FTQ_LUT_ID_GAUSS_FIB = 1
FTQ_LUT_ID_E2M1_S150 = 2
FTQ_LUT_ID_E2M1_R165 = 3
FTQ_LUT_ID_E2M1_P1_ROT = 4
FTQ_LUT_ID_E2M1_P1_UNROT = 5
FTQ_LUT_ID_E2M1_P1_ROT_LO = 6

FTQ_LUT_VER_CUSTOM = 0
FTQ_LUT_VER_V1 = 1


def ftq_default_lut_id(lut_kind: int, flags: int, rate_q3: int) -> int:
    """Return basis- and rate-aware canonical built-in LUT ID matching C `ftq_default_lut_id`."""
    fl = int(flags)
    if fl & FTQ_FLAG_CUSTOM_LUT:
        return FTQ_LUT_ID_CUSTOM
    if int(lut_kind) == FTQ_LUT_E2M1_1024:
        if fl & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128):
            rq = int(rate_q3)
            return FTQ_LUT_ID_E2M1_P1_ROT_LO if (0 < rq <= 18) else FTQ_LUT_ID_E2M1_P1_ROT
        return FTQ_LUT_ID_E2M1_P1_UNROT
    return FTQ_LUT_ID_GAUSS_FIB


def _validate_lut_id(lut_id: int) -> int:
    if isinstance(lut_id, (bool, np.bool_)):
        raise ValueError("lut_id must be a uint16 integer")
    try:
        lid = operator.index(lut_id)
    except TypeError as exc:
        raise ValueError("lut_id must be a uint16 integer") from exc
    if not 0 <= lid <= 0xFFFF:
        raise ValueError(f"lut_id must be in [0, 65535], got {lid}")
    return lid

FTQ_SCALE_FP16 = 0
FTQ_SCALE_FP32 = 1
FTQ_SCALE_E8M0 = 2
FTQ_SCALE_FP8_E4M3 = 3


def _is_passthrough(fmt: "FtqFormat") -> bool:
    return bool(int(fmt.flags) & FTQ_FLAG_PASSTHROUGH)


def _scale_elem_bytes(scale_kind: int) -> int:
    sk = int(scale_kind)
    if sk == FTQ_SCALE_FP16:
        return 2
    if sk == FTQ_SCALE_FP32:
        return 4
    if sk in (FTQ_SCALE_E8M0, FTQ_SCALE_FP8_E4M3):
        return 1
    return 0


def _pt_effective_block_size(fmt: "FtqFormat") -> Tuple[int, int]:
    br = int(fmt.lut_id)
    bc = int(fmt.lut_version)
    return (int(fmt.rows) if br == 0 else br, int(fmt.cols) if bc == 0 else bc)

FTQ_QUALITY_ADAPTIVE_6 = 0x10006
FTQ_QUALITY_ADAPTIVE_32 = 0x10020
FTQ_QUALITY_EXACT = 0
FTQ_QUALITY_BALANCED = 1
FTQ_QUALITY_FAST = 2

FTQ_WEIGHT_NONE = 0
FTQ_WEIGHT_DIAG = 1
FTQ_WEIGHT_LDLQ = 2

FTQ_OP_LINEAR = 1
FTQ_OP_MOE_ROUTED = 2
FTQ_OP_MOE_GROUPED = 3
FTQ_OP_GET_ROWS = 4
FTQ_OP_DECODE = 5
FTQ_OP_FWHT128 = 6
FTQ_OP_QUANTIZE_ACT = 7
FTQ_OP_ENCODE = 8

FTQ_DECODE_DEFAULT = 0
FTQ_DECODE_KEEP_ROTATED = 1 << 0
FTQ_DECODE_PADDED = 1 << 1


# ---------------------------------------------------------------------------
# C11 ABI Struct Mirrors
# ---------------------------------------------------------------------------

class FtqRateSpec(ctypes.Structure):
    _fields_ = [
        ("rate_q3", ctypes.c_uint16),
        ("nc", ctypes.c_uint8),
        ("fine_bits", ctypes.c_uint8),
        ("coarse_words", ctypes.c_uint32),
        ("fine_words", ctypes.c_uint32),
        ("tile_bytes", ctypes.c_uint32),
        ("default_delta", ctypes.c_float),
    ]


class FtqFormat(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("rate_q3", ctypes.c_uint16),
        ("lut_kind", ctypes.c_uint8),
        ("scale_kind", ctypes.c_uint8),
        ("fine_delta", ctypes.c_float),
        ("lut_id", ctypes.c_uint16),
        ("lut_version", ctypes.c_uint16),
    ]


class FtqRowMeta(ctypes.Structure):
    _fields_ = [
        ("byte_offset", ctypes.c_uint64),
        ("fine_delta", ctypes.c_float),
        ("rate_q3", ctypes.c_uint16),
        ("reserved", ctypes.c_uint8 * 2),
    ]


class FtqSectionSpans(ctypes.Structure):
    _fields_ = [
        ("payload", ctypes.c_void_p),
        ("payload_bytes", ctypes.c_uint64),
        ("scales", ctypes.c_void_p),
        ("scales_bytes", ctypes.c_uint64),
        ("lut", ctypes.c_void_p),
        ("lut_bytes", ctypes.c_uint64),
        ("signs_in", ctypes.c_void_p),
        ("signs_in_bytes", ctypes.c_uint64),
        ("signs_out", ctypes.c_void_p),
        ("signs_out_bytes", ctypes.c_uint64),
        ("row_meta", ctypes.c_void_p),
        ("row_meta_bytes", ctypes.c_uint64),
    ]


class FtqTensorC(ctypes.Structure):
    _fields_ = [
        ("fmt", FtqFormat),
        ("payload", ctypes.c_void_p),
        ("payload_bytes", ctypes.c_uint64),
        ("scales", ctypes.c_void_p),
        ("scales_bytes", ctypes.c_uint64),
        ("lut", ctypes.c_void_p),
        ("signs_in", ctypes.c_void_p),
        ("signs_out", ctypes.c_void_p),
        ("row_meta", ctypes.c_void_p),
    ]


class FtqExec(ctypes.Structure):
    _fields_ = [
        ("ws", ctypes.c_void_p),
        ("ws_bytes", ctypes.c_size_t),
        ("pfor", ctypes.c_void_p),
        ("pfor_ctx", ctypes.c_void_p),
        ("n_workers", ctypes.c_uint32),
    ]


class FtqEncodeOpts(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("quality", ctypes.c_uint32),
        ("weight_kind", ctypes.c_uint32),
        ("fit_custom_lut", ctypes.c_uint32),
        ("weights_imp", ctypes.c_void_p),
        ("row_rates_q3", ctypes.c_void_p),
        ("sign_seed", ctypes.c_uint64),
        ("refine_iters", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class FtqEncodeOut(ctypes.Structure):
    _fields_ = [
        ("payload", ctypes.c_void_p),
        ("payload_cap", ctypes.c_uint64),
        ("payload_bytes", ctypes.c_uint64),
        ("scales", ctypes.c_void_p),
        ("scales_cap", ctypes.c_uint64),
        ("scales_bytes", ctypes.c_uint64),
        ("lut_out", ctypes.c_void_p),
        ("lut_cap", ctypes.c_uint64),
        ("signs_in", ctypes.c_void_p),
        ("signs_in_cap", ctypes.c_uint64),
        ("signs_out", ctypes.c_void_p),
        ("signs_out_cap", ctypes.c_uint64),
        ("row_meta", ctypes.c_void_p),
        ("row_meta_cap", ctypes.c_uint64),
        ("fitted_fine_delta", ctypes.c_float),
    ]


class FtqBufferSizes(ctypes.Structure):
    _fields_ = [
        ("payload_bytes", ctypes.c_uint64),
        ("scales_bytes", ctypes.c_uint64),
        ("lut_bytes", ctypes.c_uint64),
        ("signs_in_bytes", ctypes.c_uint64),
        ("signs_out_bytes", ctypes.c_uint64),
        ("row_meta_entries", ctypes.c_uint64),
        ("padded_rows", ctypes.c_uint32),
        ("padded_cols", ctypes.c_uint32),
    ]


class FtqBlobLayout(ctypes.Structure):
    _fields_ = [
        ("fmt", FtqFormat),
        ("blob_bytes", ctypes.c_uint64),
        ("payload_offset", ctypes.c_uint64),
        ("payload_bytes", ctypes.c_uint64),
        ("scales_offset", ctypes.c_uint64),
        ("scales_bytes", ctypes.c_uint64),
        ("lut_offset", ctypes.c_uint64),
        ("lut_bytes", ctypes.c_uint64),
        ("signs_in_offset", ctypes.c_uint64),
        ("signs_in_bytes", ctypes.c_uint64),
        ("signs_out_offset", ctypes.c_uint64),
        ("signs_out_bytes", ctypes.c_uint64),
        ("row_meta_offset", ctypes.c_uint64),
        ("row_meta_bytes", ctypes.c_uint64),
        ("crc32", ctypes.c_uint32),
        ("flags_ext", ctypes.c_uint32),
    ]


class FtqBuf(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]

    @classmethod
    def null(cls) -> "FtqBuf":
        return cls(0, 0, 0)

    @classmethod
    def from_array(cls, arr: Optional[np.ndarray]) -> "FtqBuf":
        if arr is None or arr.nbytes == 0:
            return cls(0, 0, 0)
        return cls(arr.ctypes.data, 0, arr.nbytes)


class FtqCmd(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_workers", ctypes.c_uint32),
        ("stream", ctypes.c_uint64),
        ("encoder", ctypes.c_uint64),
        ("scratch", FtqBuf),
        ("pfor", ctypes.c_void_p),
        ("pfor_ctx", ctypes.c_void_p),
    ]

    @classmethod
    def cpu(cls, ex: Optional[FtqExec] = None) -> "FtqCmd":
        return cls(
            struct_size=ctypes.sizeof(cls),
            backend=FTQ_BACKEND_CPU,
            flags=FTQ_CMD_DEFAULT,
            n_workers=ex.n_workers if ex is not None else 1,
            stream=0,
            encoder=0,
            scratch=FtqBuf.null(),
            pfor=ex.pfor if ex is not None else None,
            pfor_ctx=ex.pfor_ctx if ex is not None else None,
        )


class FtqCpuCfg(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_threads", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class FtqCtxInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("backend", ctypes.c_uint32),
        ("caps", ctypes.c_uint32),
        ("cpu_simd", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("min_buf_align", ctypes.c_uint64),
        ("max_buf_range", ctypes.c_uint64),
        ("device_name", ctypes.c_char * 128),
    ]


class FtqMoeClassDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("rate_q3", ctypes.c_uint16),
        ("lut_kind", ctypes.c_uint8),
        ("scale_kind", ctypes.c_uint8),
        ("lut_id", ctypes.c_uint16),
        ("lut_version", ctypes.c_uint16),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class _FtqReaderC(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("base", ctypes.c_void_p),
        ("byte_len", ctypes.c_uint64),
        ("read_at", ctypes.c_void_p),
        ("read_ctx", ctypes.c_void_p),
    ]


class FtqSpanInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_matrices", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("is_uniform_stride", ctypes.c_uint32),
        ("is_uniform_class", ctypes.c_uint32),
        ("uniform_stride", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint64),
        ("common_class", FtqMoeClassDesc),
    ]


class FtqPartShape(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
    ]


class FtqBundleInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_parts", ctypes.c_uint32),
        ("uniform_class_mask", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint64),
        ("part_offsets", ctypes.c_uint64 * FTQ_MAX_BUNDLE_PARTS),
        ("part_layouts", FtqBlobLayout * FTQ_MAX_BUNDLE_PARTS),
        ("part_classes", FtqMoeClassDesc * FTQ_MAX_BUNDLE_PARTS),
    ]


class FtqSections(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("payload", FtqBuf),
        ("tile_row_pitch_bytes", ctypes.c_uint64),
        ("scales", FtqBuf),
        ("lut", FtqBuf),
        ("signs_in", FtqBuf),
        ("signs_out", FtqBuf),
        ("row_meta", FtqBuf),
    ]


class FtqWeightBindDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("blob", FtqBuf),
        ("host_hdr64", ctypes.c_void_p),
        ("fmt", ctypes.POINTER(FtqFormat)),
        ("sections", ctypes.POINTER(FtqSections)),
        ("host_tensor", ctypes.POINTER(FtqTensorC)),
        ("generation", ctypes.c_uint64),
    ]


class FtqWeightInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_uint32),
        ("padded_rows", ctypes.c_uint32),
        ("padded_cols", ctypes.c_uint32),
        ("caps", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("fmt", FtqFormat),
        ("signs_in", FtqBuf),
        ("signs_out", FtqBuf),
    ]


class FtqProjection(ctypes.Structure):
    _fields_ = [
        ("table", ctypes.c_void_p),
        ("part", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class FtqMoePartDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("base", FtqBuf),
        ("offset", ctypes.c_uint64),
        ("stride_bytes", ctypes.c_uint64),
        ("cls", FtqMoeClassDesc),
    ]


class FtqMoeTableDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("n_slots", ctypes.c_uint32),
        ("n_parts", ctypes.c_uint32),
        ("n_chunks", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("parts", ctypes.POINTER(FtqMoePartDesc)),
        ("host_headers64", ctypes.c_void_p),
        ("chunks", ctypes.POINTER(FtqBuf)),
        ("generation", ctypes.c_uint64),
    ]


class FtqSlotPartSpan(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("chunk_index", ctypes.c_uint32),
        ("byte_offset", ctypes.c_uint64),
        ("max_blob_bytes", ctypes.c_uint64),
        ("hdr64", ctypes.c_void_p),
    ]


class FtqSlotUpdateReport(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("failed_part_index", ctypes.c_uint32),
        ("part_status", ctypes.c_int32 * FTQ_MAX_BUNDLE_PARTS),
        ("slot_quarantined", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class FtqMoeTableInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_slots", ctypes.c_uint32),
        ("n_parts", ctypes.c_uint32),
        ("is_dynamic", ctypes.c_uint32),
        ("caps", ctypes.c_uint32),
        ("rows", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("generation", ctypes.c_uint64),
        ("shared_signs_in", FtqBuf),
        ("shared_signs_out", FtqBuf),
    ]


class FtqActI8Desc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("domain", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("scale_kind", ctypes.c_uint32),
        ("q_row_stride_bytes", ctypes.c_uint64),
        ("scale_row_stride_bytes", ctypes.c_uint64),
    ]


class FtqActBlockI8Desc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("block_elems", ctypes.c_uint32),
        ("block_bytes", ctypes.c_uint32),
        ("scale_offset", ctypes.c_uint32),
        ("scale_dtype", ctypes.c_uint32),
        ("data_offset", ctypes.c_uint32),
    ]


class FtqEpilogue(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("glu_op", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("bias_kind", ctypes.c_uint32),
        ("gate_bias_kind", ctypes.c_uint32),
        ("bias_dtype", ctypes.c_uint32),
        ("glu_alpha", ctypes.c_float),
        ("glu_limit", ctypes.c_float),
        ("w_gate", ctypes.c_void_p),
        ("gate_proj", FtqProjection),
        ("bias", FtqBuf),
        ("gate_bias", FtqBuf),
        ("external_up", FtqBuf),
        ("bias_row_stride_bytes", ctypes.c_uint64),
        ("bias_token_stride_bytes", ctypes.c_uint64),
        ("gate_bias_row_stride_bytes", ctypes.c_uint64),
        ("gate_bias_token_stride_bytes", ctypes.c_uint64),
        ("external_up_row_stride_bytes", ctypes.c_uint64),
    ]


class FtqLinearOp(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("batch", ctypes.c_uint32),
        ("x_dtype", ctypes.c_uint32),
        ("y_dtype", ctypes.c_uint32),
        ("prec_flags", ctypes.c_uint32),
        ("x_domain", ctypes.c_uint32),
        ("row_begin", ctypes.c_uint32),
        ("row_end", ctypes.c_uint32),
        ("is_scattered", ctypes.c_uint32),
        ("beta", ctypes.c_float),
        ("x", FtqBuf),
        ("x_scales", FtqBuf),
        ("y", FtqBuf),
        ("act_i8", ctypes.POINTER(FtqActI8Desc)),
        ("act_block_i8", ctypes.POINTER(FtqActBlockI8Desc)),
        ("x_ptrs", ctypes.c_void_p),
        ("y_ptrs", ctypes.c_void_p),
        ("x_row_stride_bytes", ctypes.c_uint64),
        ("y_row_stride_bytes", ctypes.c_uint64),
        ("epilogue", ctypes.POINTER(FtqEpilogue)),
    ]


class FtqMoeRoutedOp(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_tokens", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("n_x_slots", ctypes.c_uint32),
        ("n_logical_experts", ctypes.c_uint32),
        ("x_dtype", ctypes.c_uint32),
        ("y_dtype", ctypes.c_uint32),
        ("prec_flags", ctypes.c_uint32),
        ("output_mode", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("row_begin", ctypes.c_uint32),
        ("row_end", ctypes.c_uint32),
        ("beta", ctypes.c_float),
        ("reserved", ctypes.c_uint32),
        ("ids", FtqBuf),
        ("expert_to_slot", FtqBuf),
        ("x", FtqBuf),
        ("y", FtqBuf),
        ("probs", FtqBuf),
        ("residual", FtqBuf),
        ("status", FtqBuf),
        ("act_block_i8", ctypes.POINTER(FtqActBlockI8Desc)),
        ("ids_slot_stride_bytes", ctypes.c_uint64),
        ("ids_token_stride_bytes", ctypes.c_uint64),
        ("x_slot_stride_bytes", ctypes.c_uint64),
        ("x_token_stride_bytes", ctypes.c_uint64),
        ("y_slot_stride_bytes", ctypes.c_uint64),
        ("y_token_stride_bytes", ctypes.c_uint64),
        ("probs_slot_stride_bytes", ctypes.c_uint64),
        ("probs_token_stride_bytes", ctypes.c_uint64),
        ("residual_row_stride_bytes", ctypes.c_uint64),
        ("epilogue", ctypes.POINTER(FtqEpilogue)),
    ]


class FtqMoeGroupedOp(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_groups", ctypes.c_uint32),
        ("max_entries", ctypes.c_uint32),
        ("grid_groups", ctypes.c_uint32),
        ("host_n_groups", ctypes.c_uint32),
        ("x_rows", ctypes.c_uint32),
        ("y_rows", ctypes.c_uint32),
        ("x_dtype", ctypes.c_uint32),
        ("y_dtype", ctypes.c_uint32),
        ("prec_flags", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("route_mem_domain", ctypes.c_uint32),
        ("row_begin", ctypes.c_uint32),
        ("row_end", ctypes.c_uint32),
        ("is_scattered", ctypes.c_uint32),
        ("beta", ctypes.c_float),
        ("weight_class", FtqMoeClassDesc),
        ("blob_offset_bytes", ctypes.c_uint64),
        ("gate_blob_offset_bytes", ctypes.c_uint64),
        ("group_ptrs", FtqBuf),
        ("gate_group_ptrs", FtqBuf),
        ("group_starts", FtqBuf),
        ("d_n_groups", FtqBuf),
        ("entry_tok", FtqBuf),
        ("entry_dst", FtqBuf),
        ("x", FtqBuf),
        ("y", FtqBuf),
        ("status", FtqBuf),
        ("act_block_i8", ctypes.POINTER(FtqActBlockI8Desc)),
        ("x_ptrs", ctypes.c_void_p),
        ("y_ptrs", ctypes.c_void_p),
        ("x_row_stride_bytes", ctypes.c_uint64),
        ("y_row_stride_bytes", ctypes.c_uint64),
        ("epilogue", ctypes.POINTER(FtqEpilogue)),
    ]


class FtqGetRowsOp(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_rows", ctypes.c_uint32),
        ("dst_dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("row_ids", FtqBuf),
        ("dst", FtqBuf),
        ("status", FtqBuf),
        ("dst_row_stride_bytes", ctypes.c_uint64),
    ]


class FtqDecodeOp(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("tile_row_begin", ctypes.c_uint32),
        ("tile_row_end", ctypes.c_uint32),
        ("dst_dtype", ctypes.c_uint32),
        ("domain", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dst", FtqBuf),
        ("dst_scales", FtqBuf),
        ("dst_row_stride_bytes", ctypes.c_uint64),
    ]


class FtqFwht128Op(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32),
        ("batch", ctypes.c_uint32),
        ("padded_width", ctypes.c_uint32),
        ("pre_sign", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
        ("data", FtqBuf),
        ("signs", FtqBuf),
    ]


class FtqQuantizeActOp(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("batch", ctypes.c_uint32),
        ("cols", ctypes.c_uint32),
        ("x_dtype", ctypes.c_uint32),
        ("w_rot_ref", ctypes.c_void_p),
        ("x", FtqBuf),
        ("out_qx", FtqBuf),
        ("out_scales", FtqBuf),
        ("x_row_stride_bytes", ctypes.c_uint64),
        ("out_act_desc", ctypes.POINTER(FtqActI8Desc)),
    ]


class FtqOpCheckArg(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("op_kind", ctypes.c_uint32),
        ("weight", ctypes.c_void_p),
        ("moe_proj", FtqProjection),
        ("op_desc", ctypes.c_void_p),
        ("is_concurrent", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class FtqOpRequirements(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("supported", ctypes.c_uint32),
        ("reject_reason", ctypes.c_int32),
        ("selected_path", ctypes.c_uint32),
        ("capturable", ctypes.c_uint32),
        ("extra_launches", ctypes.c_uint32),
        ("scratch_bytes", ctypes.c_uint64),
        ("scratch_align", ctypes.c_uint64),
        ("internal_scratch_bytes", ctypes.c_uint64),
    ]


def _verify_abi_struct_sizes() -> None:
    expected = (
        (FtqFormat, 32),
        (FtqRowMeta, 16),
        (FtqMoeClassDesc, 32),
        (FtqPartShape, 8),
        (FtqBuf, 24),
        (FtqCmd, 72),
        (_FtqReaderC, 40),
        (FtqActI8Desc, 32),
        (FtqActBlockI8Desc, 24),
    )
    for cls, sz in expected:
        actual = ctypes.sizeof(cls)
        if actual != sz:
            raise AssertionError(f"{cls.__name__} size {actual} != expected C11 ABI {sz}")


_verify_abi_struct_sizes()


class FtqError(RuntimeError):
    def __init__(self, code: int, msg: str):
        super().__init__(f"FTQ error {code}: {msg}")
        self.code = code


# ---------------------------------------------------------------------------
# Shared Library Loader
# ---------------------------------------------------------------------------

def _find_library() -> Path:
    for env_key in ("FTQ_LIB_PATH", "FTQ_LIBRARY_PATH", "FTQ_LIB"):
        env_path = os.environ.get(env_key)
        if env_path:
            p = Path(env_path)
            if not p.is_file():
                raise OSError(
                    f"{env_key}={env_path!r} does not point to an existing FTQ shared library file."
                )
            return p
    sys_name = platform.system()
    if sys_name == "Darwin":
        lib_names = ("libftq.dylib", "libftq.3.dylib")
    elif sys_name == "Windows":
        lib_names = ("ftq.dll",)
    else:
        lib_names = ("libftq.so", "libftq.so.3")
    here = Path(__file__).resolve()
    candidates = [here.parent / ln for ln in lib_names]
    if len(here.parents) > 3:
        repo_root = here.parents[3]  # bindings/python/ftq/__init__.py -> repo root
        for sub in (
            Path("build") / "macos-arm64",
            Path("build") / "linux-x64-cuda",
            Path("build") / "linux-x64",
            Path("build") / "windows-msvc-cuda",
            Path("build") / "windows-msvc-cuda" / "Release",
            Path("build") / "windows-msvc",
            Path("build") / "windows-msvc" / "Release",
            Path("build"),
        ):
            for ln in lib_names:
                candidates.append(repo_root / sub / ln)
    if sys_name == "Darwin":
        for d in (Path("/usr/local/lib"), Path("/opt/homebrew/lib")):
            for ln in lib_names:
                candidates.append(d / ln)
    for p in candidates:
        if p.is_file():
            return p
    if sys_name == "Darwin":
        # Avoid bare-filename dlopen on macOS, which searches the current working directory.
        raise OSError(
            f"Could not locate {lib_names[0]}. "
            "Build libftq with CMake (`cmake --preset macos-arm64 && cmake --build build/macos-arm64 -j 4`) "
            "and set FTQ_LIB_PATH=/path/to/libftq.dylib."
        )
    return Path(lib_names[0])


_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_CPU_CTX: Optional[ctypes.c_void_p] = None
_DEFAULT_CPU_CTX_LOCK = threading.Lock()


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib_path = _find_library()
        try:
            lib = ctypes.CDLL(str(lib_path))
        except OSError as exc:
            raise OSError(
                f"Failed to load FTQ native library ({lib_path}): {exc}. "
                "Build libftq with CMake (`cmake --preset <preset> && cmake --build build/<preset> -j 4`) "
                "and set FTQ_LIB_PATH=/path/to/libftq.{dylib,so,dll}."
            ) from exc
        lib.ftq_abi_version.restype = ctypes.c_uint32
        if int(lib.ftq_abi_version()) != FTQ_ABI_VERSION:
            raise RuntimeError(
                f"libftq ABI mismatch: library reports {int(lib.ftq_abi_version())}, expected {FTQ_ABI_VERSION}"
            )
        lib.ftq_version_string.restype = ctypes.c_char_p
        lib.ftq_cpu_features.restype = ctypes.c_uint32
        lib.ftq_strerror.argtypes = [ctypes.c_int32]
        lib.ftq_strerror.restype = ctypes.c_char_p

        lib.ftq_format_init.argtypes = [ctypes.POINTER(FtqFormat), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16]
        lib.ftq_rate_info.argtypes = [ctypes.c_uint16, ctypes.POINTER(FtqRateSpec)]
        lib.ftq_rate_info.restype = ctypes.c_int32
        lib.ftq_format_validate.argtypes = [ctypes.POINTER(FtqFormat)]
        lib.ftq_format_validate.restype = ctypes.c_int32

        lib.ftq_encode_sizes.argtypes = [ctypes.POINTER(FtqFormat), ctypes.c_void_p, ctypes.POINTER(FtqBufferSizes)]
        lib.ftq_encode_sizes.restype = ctypes.c_int32

        lib.ftq_builtin_lut_resolve.argtypes = [ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16]
        lib.ftq_builtin_lut_resolve.restype = ctypes.c_void_p
        lib.ftq_builtin_lut_int8_1024.argtypes = []
        lib.ftq_builtin_lut_int8_1024.restype = ctypes.POINTER(ctypes.c_int8)
        lib.ftq_builtin_lut_int8_512.argtypes = []
        lib.ftq_builtin_lut_int8_512.restype = ctypes.POINTER(ctypes.c_int8)
        lib.ftq_builtin_lut_fp16_1024.argtypes = []
        lib.ftq_builtin_lut_fp16_1024.restype = ctypes.POINTER(ctypes.c_uint16)
        lib.ftq_builtin_lut_fp16_512.argtypes = []
        lib.ftq_builtin_lut_fp16_512.restype = ctypes.POINTER(ctypes.c_uint16)
        lib.ftq_builtin_lut_e2m1_1024.argtypes = []
        lib.ftq_builtin_lut_e2m1_1024.restype = ctypes.POINTER(ctypes.c_uint8)
        lib.ftq_builtin_lut_int8_scale.argtypes = []
        lib.ftq_builtin_lut_int8_scale.restype = ctypes.c_float
        lib.ftq_lut_byte_size.argtypes = [ctypes.c_uint8]
        lib.ftq_lut_byte_size.restype = ctypes.c_size_t

        lib.ftq_pool_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        lib.ftq_pool_create.restype = ctypes.c_int32
        lib.ftq_pool_destroy.argtypes = [ctypes.c_void_p]

        lib.ftq_workspace_size.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(FtqFormat), ctypes.POINTER(FtqEncodeOpts),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.ftq_workspace_size.restype = ctypes.c_int32

        lib.ftq_encode_f32.argtypes = [
            ctypes.POINTER(FtqFormat), ctypes.POINTER(FtqEncodeOpts),
            ctypes.c_void_p, ctypes.c_ssize_t,
            ctypes.POINTER(FtqEncodeOut), ctypes.POINTER(FtqExec),
        ]
        lib.ftq_encode_f32.restype = ctypes.c_int32

        # v2 Context, Weight, MoE Table & Compute Verbs
        lib.ftq_ctx_create_cpu.argtypes = [ctypes.POINTER(FtqCpuCfg), ctypes.POINTER(ctypes.c_void_p)]
        lib.ftq_ctx_create_cpu.restype = ctypes.c_int32
        lib.ftq_ctx_destroy.argtypes = [ctypes.c_void_p]
        lib.ftq_ctx_destroy.restype = None
        lib.ftq_ctx_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(FtqCtxInfo)]
        lib.ftq_ctx_get_info.restype = ctypes.c_int32
        lib.ftq_ctx_warmup.argtypes = [ctypes.c_void_p]
        lib.ftq_ctx_warmup.restype = ctypes.c_int32

        lib.ftq_weight_bind.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqWeightBindDesc), ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.ftq_weight_bind.restype = ctypes.c_int32
        lib.ftq_weight_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(FtqWeightInfo)]
        lib.ftq_weight_get_info.restype = ctypes.c_int32
        lib.ftq_weight_destroy.argtypes = [ctypes.c_void_p]
        lib.ftq_weight_destroy.restype = None

        lib.ftq_moe_table_create.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqMoeTableDesc), ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.ftq_moe_table_create.restype = ctypes.c_int32
        lib.ftq_moe_table_update_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.POINTER(FtqSlotPartSpan), ctypes.c_uint32, ctypes.POINTER(FtqSlotUpdateReport),
        ]
        lib.ftq_moe_table_update_slot.restype = ctypes.c_int32
        lib.ftq_moe_table_evict_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(FtqSlotUpdateReport),
        ]
        lib.ftq_moe_table_evict_slot.restype = ctypes.c_int32
        lib.ftq_moe_table_get_info.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(FtqMoeTableInfo),
        ]
        lib.ftq_moe_table_get_info.restype = ctypes.c_int32
        lib.ftq_moe_table_destroy.argtypes = [ctypes.c_void_p]
        lib.ftq_moe_table_destroy.restype = None

        lib.ftq_op_check.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqOpCheckArg), ctypes.POINTER(FtqOpRequirements),
        ]
        lib.ftq_op_check.restype = ctypes.c_int32

        lib.ftq_linear.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), ctypes.c_void_p, ctypes.POINTER(FtqLinearOp),
        ]
        lib.ftq_linear.restype = ctypes.c_int32
        lib.ftq_moe_routed.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), FtqProjection, ctypes.POINTER(FtqMoeRoutedOp),
        ]
        lib.ftq_moe_routed.restype = ctypes.c_int32
        lib.ftq_moe_grouped.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), ctypes.POINTER(FtqMoeGroupedOp),
        ]
        lib.ftq_moe_grouped.restype = ctypes.c_int32
        lib.ftq_get_rows.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), ctypes.c_void_p, ctypes.POINTER(FtqGetRowsOp),
        ]
        lib.ftq_get_rows.restype = ctypes.c_int32
        lib.ftq_decode.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), ctypes.c_void_p, ctypes.POINTER(FtqDecodeOp),
        ]
        lib.ftq_decode.restype = ctypes.c_int32
        lib.ftq_fwht128.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), ctypes.POINTER(FtqFwht128Op),
        ]
        lib.ftq_fwht128.restype = ctypes.c_int32
        lib.ftq_quantize_act.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqCmd), ctypes.POINTER(FtqQuantizeActOp),
        ]
        lib.ftq_quantize_act.restype = ctypes.c_int32
        for name, op_type in (("ftq_cpu_get_rows_view", FtqGetRowsOp), ("ftq_cpu_decode_view", FtqDecodeOp)):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = [ctypes.POINTER(FtqTensorC), ctypes.POINTER(op_type), ctypes.POINTER(FtqCmd)]
                fn.restype = ctypes.c_int32

        lib.ftq_cpu_linear_view.argtypes = [
            ctypes.POINTER(FtqTensorC), ctypes.POINTER(FtqTensorC),
            ctypes.POINTER(FtqLinearOp), ctypes.POINTER(FtqCmd),
        ]
        lib.ftq_cpu_linear_view.restype = ctypes.c_int32

        lib.ftq_tensor_validate.argtypes = [ctypes.POINTER(FtqTensorC)]
        lib.ftq_tensor_validate.restype = ctypes.c_int32
        lib.ftq_tensor_from_sections.argtypes = [
            ctypes.POINTER(FtqFormat), ctypes.POINTER(FtqSectionSpans), ctypes.POINTER(FtqTensorC),
        ]
        lib.ftq_tensor_from_sections.restype = ctypes.c_int32

        lib.ftq_fwht128_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]

        lib.ftq_blob_parse_header.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(FtqBlobLayout),
        ]
        lib.ftq_blob_parse_header.restype = ctypes.c_int32
        lib.ftq_blob_parse_header_bounded.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(FtqBlobLayout),
        ]
        lib.ftq_blob_parse_header_bounded.restype = ctypes.c_int32
        lib.ftq_moe_class_desc_from_header.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FtqMoeClassDesc),
        ]
        lib.ftq_moe_class_desc_from_header.restype = ctypes.c_int32

        lib.ftq_inspect_blob.argtypes = [
            ctypes.POINTER(_FtqReaderC), ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(FtqBlobLayout), ctypes.c_void_p,
        ]
        lib.ftq_inspect_blob.restype = ctypes.c_int32
        lib.ftq_inspect_span.argtypes = [
            ctypes.POINTER(_FtqReaderC), ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint32,
            ctypes.POINTER(FtqSpanInfo),
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_uint64,
        ]
        lib.ftq_inspect_span.restype = ctypes.c_int32
        lib.ftq_inspect_bundle.argtypes = [
            ctypes.POINTER(_FtqReaderC), ctypes.c_uint64,
            ctypes.c_uint32, ctypes.POINTER(FtqPartShape),
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(FtqBundleInfo),
            ctypes.c_void_p, ctypes.c_uint64,
        ]
        lib.ftq_inspect_bundle.restype = ctypes.c_int32

        lib.ftq_blob_size.argtypes = [ctypes.POINTER(FtqTensorC), ctypes.POINTER(ctypes.c_uint64)]
        lib.ftq_blob_size.restype = ctypes.c_int32
        lib.ftq_blob_write.argtypes = [ctypes.POINTER(FtqTensorC), ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        lib.ftq_blob_write.restype = ctypes.c_int32
        lib.ftq_blob_read.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(FtqTensorC)]
        lib.ftq_blob_read.restype = ctypes.c_int32
        lib.ftq_blob_read_nocrc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(FtqTensorC)]
        lib.ftq_blob_read_nocrc.restype = ctypes.c_int32

        _LIB = lib
    return _LIB


def _default_cpu_ctx() -> ctypes.c_void_p:
    global _DEFAULT_CPU_CTX
    if _DEFAULT_CPU_CTX is None:
        with _DEFAULT_CPU_CTX_LOCK:
            if _DEFAULT_CPU_CTX is None:
                ptr = ctypes.c_void_p()
                _check(_lib().ftq_ctx_create_cpu(None, ctypes.byref(ptr)))
                _DEFAULT_CPU_CTX = ptr
    return _DEFAULT_CPU_CTX


def _cpu_codec_view(tv: FtqTensorC, op, cmd: FtqCmd) -> None:
    lib = _lib()
    name = "get_rows" if isinstance(op, FtqGetRowsOp) else "decode"
    fn = getattr(lib, f"ftq_cpu_{name}_view", None)
    if fn is not None:
        _check(fn(ctypes.byref(tv), ctypes.byref(op), ctypes.byref(cmd)))
        return
    # Older ABI v1 libraries expose only the bound codec entry points.
    ctx = _default_cpu_ctx()
    desc = FtqWeightBindDesc(struct_size=ctypes.sizeof(FtqWeightBindDesc),
                             flags=FTQ_BIND_FROM_HOST_TENSOR, host_tensor=ctypes.pointer(tv))
    weight = ctypes.c_void_p()
    _check(lib.ftq_weight_bind(ctx, ctypes.byref(desc), ctypes.byref(weight)))
    try:
        _check(getattr(lib, f"ftq_{name}")(ctx, ctypes.byref(cmd), weight, ctypes.byref(op)))
    finally:
        lib.ftq_weight_destroy(weight)


def _check(code: int) -> None:
    if code != FTQ_OK:
        msg = _lib().ftq_strerror(code).decode("utf-8", "replace")
        raise FtqError(code, msg)


def version() -> str:
    return _lib().ftq_version_string().decode("utf-8")


def cpu_features() -> int:
    return int(_lib().ftq_cpu_features())


def _rate_q3(bpw=None, rate_q3=None) -> int:
    if (bpw is None) == (rate_q3 is None):
        raise ValueError("supply exactly one of bpw and rate_q3")
    if bpw is not None:
        if not 1 <= bpw <= 8 or int(bpw * 8) != bpw * 8:
            raise ValueError("bpw must be in [1, 8] in increments of 1/8")
        return int(bpw * 8)
    try:
        rate = operator.index(rate_q3)
    except TypeError as exc:
        raise ValueError("rate_q3 must be an integer") from exc
    if not 8 <= rate <= 64:
        raise ValueError("rate_q3 must be in [8, 64]")
    return rate


def _row_col_alignments(fmt: FtqFormat) -> Tuple[int, int]:
    if _is_passthrough(fmt):
        return (1, 1)
    if fmt.flags & FTQ_FLAG_ROW_TILE:
        return (1, 128)
    rmult = 128 if (fmt.flags & FTQ_FLAG_ROT_OUT_128) else 16
    cmult = 128 if (fmt.flags & FTQ_FLAG_ROT_IN_128) else 16
    return (rmult, cmult)


def _tile_rows(fmt: FtqFormat) -> int:
    if _is_passthrough(fmt):
        return 0
    if fmt.flags & FTQ_FLAG_ROW_TILE:
        return int(fmt.rows)
    alignment = 128 if fmt.flags & FTQ_FLAG_ROT_OUT_128 else 16
    return ((fmt.rows + alignment - 1) // alignment) * (alignment // 16)


def rate_info(bpw: Optional[float] = None, *, rate_q3: Optional[int] = None) -> FtqRateSpec:
    q3 = _rate_q3(bpw, rate_q3)
    spec = FtqRateSpec()
    _check(_lib().ftq_rate_info(q3, ctypes.byref(spec)))
    return spec


class ThreadPool:
    def __init__(self, n_threads: int = 4):
        self._lock = threading.Lock()
        self._busy = False
        self._ptr = ctypes.c_void_p()
        self._n_threads = max(1, int(n_threads))
        _check(_lib().ftq_pool_create(self._n_threads, ctypes.byref(self._ptr)))
        self._pfor_fn = ctypes.cast(_lib().ftq_pool_parallel_for, ctypes.c_void_p).value

    @property
    def n_threads(self) -> int:
        return self._n_threads

    def as_exec(self) -> FtqExec:
        """Borrow the pool while the returned native executor is alive."""
        with self._lock:
            if not self._ptr or self._busy:
                raise RuntimeError("thread pool is closed or in use")
            ex = FtqExec(ws=None, ws_bytes=0, pfor=self._pfor_fn,
                         pfor_ctx=self._ptr.value, n_workers=self._n_threads)
            ex._release = weakref.finalize(ex, self._release)
            self._busy = True
            return ex

    def _release(self):
        with self._lock:
            self._busy = False

    @contextmanager
    def _use(self):
        ex = self.as_exec()
        try:
            yield ex
        finally:
            ex._release()

    def close(self) -> None:
        with self._lock:
            if self._busy:
                raise RuntimeError("thread pool is in use")
            if self._ptr:
                _lib().ftq_pool_destroy(self._ptr)
                self._ptr = ctypes.c_void_p()

    def __del__(self):
        self.close()

    def __enter__(self) -> "ThreadPool":
        return self

    def __exit__(self, *args):
        self.close()


def _builtin_lut_snapshot(lut_kind: int, lut_id: int, lut_version: int) -> np.ndarray:
    """Return an owned read-only snapshot of libftq's static built-in LUT.

    Copying avoids exposing process-global C static storage through mutable ctypes buffers.
    """
    ptr = _lib().ftq_builtin_lut_resolve(int(lut_kind), int(lut_id), int(lut_version))
    nbytes = int(_lib().ftq_lut_byte_size(int(lut_kind)))
    if not ptr or nbytes == 0:
        raise ValueError(
            f"unsupported built-in LUT (lut_kind={lut_kind}, lut_id={lut_id}, lut_version={lut_version})"
        )
    buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
    arr = np.ctypeslib.as_array(buf).copy()
    arr.setflags(write=False)
    return arr


def builtin_lut_resolve(lut_kind: int, lut_id: int, lut_version: int = FTQ_LUT_VER_V1) -> np.ndarray:
    """Return an owned read-only uint8 snapshot of a canonical built-in LUT from libftq."""
    if (
        isinstance(lut_kind, (bool, np.bool_))
        or isinstance(lut_id, (bool, np.bool_))
        or isinstance(lut_version, (bool, np.bool_))
    ):
        raise ValueError("lut_kind, lut_id, and lut_version must be integers")
    lk = operator.index(lut_kind)
    lid = operator.index(lut_id)
    lver = operator.index(lut_version)
    if not (0 <= lk <= 0xFF and 0 <= lid <= 0xFFFF and 0 <= lver <= 0xFFFF):
        raise ValueError(f"built-in LUT identifiers out of wire range: ({lk}, {lid}, {lver})")
    return _builtin_lut_snapshot(lk, lid, lver)


def builtin_lut_e2m1_1024(
    lut_id: int = FTQ_LUT_ID_GAUSS_FIB, lut_version: int = FTQ_LUT_VER_V1
) -> np.ndarray:
    """Return an owned read-only 1024-byte uint8 snapshot of a built-in Packed E2M1 LUT (IDs 1..6)."""
    return builtin_lut_resolve(FTQ_LUT_E2M1_1024, lut_id, lut_version)


def _normalize_custom_lut_np(custom_lut: Union[np.ndarray, memoryview], lut_kind: int) -> np.ndarray:
    """Validate and normalize an externally provided custom LUT to canonical raw uint8 bytes."""
    arr = np.asarray(custom_lut)
    if lut_kind == FTQ_LUT_E2M1_1024:
        if arr.dtype != np.uint8 or arr.shape != (FTQ_LUT_FIB1024,):
            raise ValueError(f"custom_lut for E2M1 lut_kind={lut_kind} must have dtype uint8 and shape (1024,), got {arr.dtype} {arr.shape}")
        if bool((arr & np.uint8(0x88)).any()):
            raise ValueError("custom_lut E2M1 positive-quadrant bytes must satisfy (b & 0x88) == 0")
        return np.ascontiguousarray(arr, dtype=np.uint8).copy()
    M = FTQ_LUT_FIB1024 if lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_FP16_1024) else FTQ_LUT_FIB512
    if arr.shape != (M, 2):
        raise ValueError(f"custom_lut for lut_kind={lut_kind} must have shape ({M}, 2), got {arr.shape}")
    if lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512):
        if arr.dtype != np.int8:
            raise ValueError(f"custom_lut for INT8 lut_kind={lut_kind} must have dtype int8, got {arr.dtype}")
        if int(arr.min()) < 0:
            raise ValueError("custom_lut INT8 positive-quadrant magnitudes must be in [0, 127]")
        return np.ascontiguousarray(arr, dtype=np.int8).view(np.uint8).reshape(-1).copy()
    if arr.dtype != np.float16:
        raise ValueError(f"custom_lut for FP16 lut_kind={lut_kind} must have dtype float16, got {arr.dtype}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("custom_lut FP16 entries must be finite")
    if bool((arr < 0).any()):
        raise ValueError("custom_lut FP16 positive-quadrant magnitudes must be non-negative")
    u16 = (np.ascontiguousarray(arr, dtype="<f2").view("<u2") & np.uint16(0x7FFF)).astype("<u2", copy=False)
    return u16.view(np.uint8).reshape(-1).copy()


class Tensor:
    """Zero-copy Python wrapper holding backing NumPy buffers for an FTQ tensor."""

    def __init__(
        self,
        fmt: FtqFormat,
        payload: np.ndarray,
        scales: np.ndarray,
        lut: Optional[np.ndarray] = None,
        signs_in: Optional[np.ndarray] = None,
        signs_out: Optional[np.ndarray] = None,
        row_meta: Optional[np.ndarray] = None,
        _owner_blob: Optional[np.ndarray] = None,
    ):
        self.fmt = fmt
        self.payload = payload
        self.scales = scales
        if _is_passthrough(fmt):
            if lut is not None:
                raise ValueError("pass-through tensors must have lut=None")
        elif lut is None and not (fmt.flags & FTQ_FLAG_CUSTOM_LUT):
            lut = _builtin_lut_snapshot(fmt.lut_kind, fmt.lut_id, fmt.lut_version)
        self.lut = lut
        self.signs_in = signs_in
        self.signs_out = signs_out
        self.row_meta = row_meta
        self._owner_blob = _owner_blob
        self._validate_buffers()

    def _snapshot_and_validate(self, *, native_validation=False):
        fmt = FtqFormat.from_buffer_copy(self.fmt)
        payload = self.payload
        scales = self.scales
        lut = self.lut
        signs_in = self.signs_in
        signs_out = self.signs_out
        row_meta = self.row_meta
        owner = self._owner_blob

        def require(name, arr, minimum, alignment=1):
            if arr is None and minimum == 0:
                return
            if not isinstance(arr, np.ndarray) or not arr.flags.c_contiguous or arr.dtype.hasobject:
                raise ValueError(f"{name} must be a C-contiguous numeric buffer")
            if arr.nbytes < minimum or arr.ctypes.data % alignment:
                raise ValueError(f"{name} needs {minimum} bytes and {alignment}-byte alignment")

        is_pt = _is_passthrough(fmt)
        count = _tile_rows(fmt) if (not is_pt and (fmt.flags & FTQ_FLAG_VAR_RATE)) else 0
        stride = ctypes.sizeof(FtqRowMeta)
        require("row_meta", row_meta, count * stride, 8)
        rates = None
        if count:
            row_meta = row_meta.copy()
            rates = np.ndarray((count,), dtype=np.uint16, buffer=row_meta,
                               offset=FtqRowMeta.rate_q3.offset, strides=(stride,)).copy()
        sz = FtqBufferSizes()
        _check(_lib().ftq_format_validate(ctypes.byref(fmt)))
        _check(_lib().ftq_encode_sizes(ctypes.byref(fmt),
                                       rates.ctypes.data if rates is not None else None,
                                       ctypes.byref(sz)))
        if is_pt:
            if lut is not None:
                raise ValueError("pass-through tensors must have lut=None")
            if signs_in is not None or signs_out is not None or row_meta is not None:
                raise ValueError("pass-through tensors must have signs_in=signs_out=row_meta=None")
            if int(sz.lut_bytes) != 0:
                raise ValueError(f"unexpected non-zero lut_bytes={int(sz.lut_bytes)} for pass-through format")
            scale_align = _scale_elem_bytes(fmt.scale_kind)
            if scale_align == 0:
                raise ValueError(f"unsupported pass-through scale_kind={int(fmt.scale_kind)}")
            require("payload", payload, sz.payload_bytes, 1)
            require("scales", scales, sz.scales_bytes, scale_align)
        else:
            require("payload", payload, sz.payload_bytes, 4)
            scale_align = _scale_elem_bytes(fmt.scale_kind)
            if scale_align == 0:
                raise ValueError(f"unsupported scale_kind={int(fmt.scale_kind)}")
            require("scales", scales, sz.scales_bytes, scale_align)
            lut_align = 1 if fmt.lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_E2M1_1024) else 2
            require("lut", lut, sz.lut_bytes, lut_align)
        require("signs_in", signs_in, sz.signs_in_bytes)
        require("signs_out", signs_out, sz.signs_out_bytes)

        tv = FtqTensorC(
            fmt=fmt,
            payload=payload.ctypes.data,
            payload_bytes=payload.nbytes,
            scales=scales.ctypes.data,
            scales_bytes=scales.nbytes,
            lut=lut.ctypes.data if lut is not None else None,
            signs_in=signs_in.ctypes.data if signs_in is not None else None,
            signs_out=signs_out.ctypes.data if signs_out is not None else None,
            row_meta=row_meta.ctypes.data if row_meta is not None else None,
        )
        if not native_validation:
            # Validate scale values and custom/built-in LUT invariants on wrap, add_tensor, and write.
            _check(_lib().ftq_tensor_validate(ctypes.byref(tv)))
        pinned = tuple(a for a in (payload, scales, lut, signs_in, signs_out, row_meta, owner) if a is not None)
        return tv, pinned

    def _validate_buffers(self) -> None:
        self._snapshot_and_validate()

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.fmt.rows), int(self.fmt.cols))

    @property
    def bpw(self) -> float:
        return float(self.fmt.rate_q3) / 8.0

    @property
    def lut_kind(self) -> int:
        return int(self.fmt.lut_kind)

    @property
    def lut_id(self) -> int:
        return int(self.fmt.lut_id)

    @property
    def lut_version(self) -> int:
        return int(self.fmt.lut_version)

    def with_scales(self, new_scales: np.ndarray) -> "Tensor":
        """Return a new `Tensor` sharing payload/signs/LUT with updated per-row scales."""
        if _is_passthrough(self.fmt):
            raise ValueError("with_scales() is not supported on pass-through tensors")
        rmult, _ = _row_col_alignments(self.fmt)
        padded_rows = ((int(self.fmt.rows) + rmult - 1) // rmult) * rmult
        sc = np.asarray(new_scales, dtype=np.float32)
        if sc.ndim != 1 or sc.shape[0] != padded_rows:
            raise ValueError(f"new_scales must be 1D of length {padded_rows}, got {sc.shape}")
        if not bool(np.isfinite(sc).all()):
            raise ValueError("new_scales must be finite")
        if int(self.fmt.scale_kind) == FTQ_SCALE_FP32:
            scales_u8 = np.ascontiguousarray(sc, dtype="<f4").view(np.uint8).copy()
        else:
            scales_u8 = np.clip(sc, -65504.0, 65504.0).astype("<f2").view(np.uint8).copy()
        fmt = FtqFormat.from_buffer_copy(self.fmt)
        return Tensor(
            fmt=fmt,
            payload=self.payload,
            scales=scales_u8,
            lut=self.lut,
            signs_in=self.signs_in,
            signs_out=self.signs_out,
            row_meta=self.row_meta,
            _owner_blob=self._owner_blob,
        )

    def _c_view(self) -> FtqTensorC:
        tv, _ = self._snapshot_and_validate()
        return tv

    @staticmethod
    def _reject_overlap(out: np.ndarray, pinned: Tuple[object, ...]) -> None:
        for buf in pinned:
            if isinstance(buf, np.ndarray) and np.shares_memory(out, buf):
                raise ValueError("out buffer must not overlap tensor storage")

    def decode(
        self,
        out: Optional[np.ndarray] = None,
        keep_rotated: bool = False,
        pool: Optional[ThreadPool] = None,
        *,
        padded: bool = False,
    ) -> np.ndarray:
        tv, pinned = self._snapshot_and_validate(native_validation=True)
        if padded and not keep_rotated:
            raise ValueError("padded=True requires keep_rotated=True")
        if padded:
            rmult, cmult = _row_col_alignments(tv.fmt)
            rows = ((int(tv.fmt.rows) + rmult - 1) // rmult) * rmult
            cols = ((int(tv.fmt.cols) + cmult - 1) // cmult) * cmult
        else:
            rows, cols = int(tv.fmt.rows), int(tv.fmt.cols)
        if out is None:
            out = np.empty((rows, cols), dtype=np.float32)
        if not out.flags.writeable:
            raise ValueError("out must be writeable")
        if out.dtype != np.float32 or not out.flags["C_CONTIGUOUS"] or out.shape != (rows, cols):
            raise ValueError(f"out must be C-contiguous float32 of shape {(rows, cols)}")
        self._reject_overlap(out, pinned)
        flags = (FTQ_DECODE_KEEP_ROTATED if keep_rotated else FTQ_DECODE_DEFAULT) | (
            FTQ_DECODE_PADDED if padded else 0
        )
        dop = FtqDecodeOp(
            struct_size=ctypes.sizeof(FtqDecodeOp),
            tile_row_begin=0,
            tile_row_end=0,
            dst_dtype=FTQ_DTYPE_F32,
            domain=FTQ_DOMAIN_STORED if keep_rotated else FTQ_DOMAIN_LOGICAL,
            flags=flags,
            dst=FtqBuf.from_array(out),
            dst_scales=FtqBuf.null(),
            dst_row_stride_bytes=out.strides[0],
        )
        with pool._use() if pool is not None else nullcontext() as ex:
            cmd = FtqCmd.cpu(ex)
            _cpu_codec_view(tv, dop, cmd)
        return out

    def get_rows(
        self,
        row_ids: Union[Sequence[int], np.ndarray],
        *,
        dtype: str = "f32",
        out: Optional[np.ndarray] = None,
        pool: Optional[ThreadPool] = None,
        strict_oob: bool = True,
    ) -> np.ndarray:
        """Gather-decode requested logical `row_ids` into dense FP32 or FP16 rows."""
        tv, pinned = self._snapshot_and_validate(native_validation=True)
        ids_in = np.asarray(row_ids)
        if ids_in.ndim != 1:
            raise ValueError(f"row_ids must be 1D, got shape {ids_in.shape}")
        if ids_in.shape[0] > 0xFFFFFFFF:
            raise ValueError(f"row_ids length {ids_in.shape[0]} exceeds uint32 maximum")
        if ids_in.size > 0:
            if not np.issubdtype(ids_in.dtype, np.integer):
                raise ValueError(f"row_ids must have an integer dtype, got {ids_in.dtype}")
            if int(ids_in.min()) < -(1 << 31) or int(ids_in.max()) > (1 << 31) - 1:
                raise ValueError("row_ids values must fit in signed 32-bit int")
        ids = np.ascontiguousarray(ids_in, dtype=np.int32)
        n_rows = int(ids.shape[0])
        cols = int(tv.fmt.cols)

        dt_key = str(dtype).lower()
        if dt_key in ("f32", "float32"):
            np_dtype = np.float32
            c_dtype = FTQ_DTYPE_F32
        elif dt_key in ("f16", "float16"):
            np_dtype = np.float16
            c_dtype = FTQ_DTYPE_F16
        else:
            raise ValueError(f"unsupported dtype {dtype!r}; expected 'f32' or 'f16'")

        if out is None:
            out = np.empty((n_rows, cols), dtype=np_dtype)
        if not out.flags.writeable:
            raise ValueError("out must be writeable")
        if out.dtype != np_dtype or not out.flags["C_CONTIGUOUS"] or out.shape != (n_rows, cols):
            raise ValueError(f"out must be C-contiguous {np_dtype.__name__} of shape {(n_rows, cols)}")
        self._reject_overlap(out, pinned)
        self._reject_overlap(out, (ids,))
        op = FtqGetRowsOp(
            struct_size=ctypes.sizeof(FtqGetRowsOp),
            n_rows=n_rows,
            dst_dtype=c_dtype,
            flags=FTQ_GET_ROWS_STRICT_OOB if strict_oob else FTQ_GET_ROWS_DEFAULT,
            row_ids=FtqBuf.from_array(ids) if n_rows > 0 else FtqBuf.null(),
            dst=FtqBuf.from_array(out) if n_rows > 0 else FtqBuf.null(),
            status=FtqBuf.null(),
            dst_row_stride_bytes=out.strides[0],
        )
        with pool._use() if pool is not None else nullcontext() as ex:
            cmd = FtqCmd.cpu(ex)
            _cpu_codec_view(tv, op, cmd)
        return out

    def dequant_i8(
        self,
        pool: Optional[ThreadPool] = None,
        *,
        padded: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Decode into stored-domain INT8 codes and FP32 dst_row_scales.

        For tile rows eligible for the exact INT8 grid path without per-row overflow ([-127, 127]),
        outputs stored_row_scale / 64; off-grid tile rows and any row with an overflowing element
        fall back to per-row absmax INT8 quantization (absmax / 127).

        By default returns logical [rows, cols] + dst_row_scales [rows].
        Pass `padded=True` for rotated prefill GEMM to get full stored [padded_rows, padded_cols].
        """
        tv, pinned = self._snapshot_and_validate(native_validation=True)
        if _is_passthrough(tv.fmt):
            if padded:
                raise ValueError("padded=True is not supported on pass-through tensors")
            rows, cols = int(tv.fmt.rows), int(tv.fmt.cols)
            dq_flags = FTQ_DECODE_DEFAULT
        elif padded:
            rmult, cmult = _row_col_alignments(tv.fmt)
            rows = ((int(tv.fmt.rows) + rmult - 1) // rmult) * rmult
            cols = ((int(tv.fmt.cols) + cmult - 1) // cmult) * cmult
            dq_flags = FTQ_DECODE_PADDED | FTQ_DECODE_KEEP_ROTATED
        else:
            rows, cols = int(tv.fmt.rows), int(tv.fmt.cols)
            dq_flags = FTQ_DECODE_KEEP_ROTATED
        q8 = np.empty((rows, cols), dtype=np.int8)
        scales = np.empty((rows,), dtype=np.float32)
        dop = FtqDecodeOp(
            struct_size=ctypes.sizeof(FtqDecodeOp),
            tile_row_begin=0,
            tile_row_end=0,
            dst_dtype=FTQ_DTYPE_I8,
            domain=FTQ_DOMAIN_STORED,
            flags=dq_flags,
            dst=FtqBuf.from_array(q8),
            dst_scales=FtqBuf.from_array(scales),
            dst_row_stride_bytes=q8.strides[0],
        )
        with pool._use() if pool is not None else nullcontext() as ex:
            cmd = FtqCmd.cpu(ex)
            _cpu_codec_view(tv, dop, cmd)
        _ = pinned
        return q8, scales

    def gemv(
        self,
        x: np.ndarray,
        out: Optional[np.ndarray] = None,
        pool: Optional[ThreadPool] = None,
    ) -> np.ndarray:
        tv, pinned = self._snapshot_and_validate(native_validation=True)
        rows, cols = int(tv.fmt.rows), int(tv.fmt.cols)
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 1 or x.shape[0] != cols:
            raise ValueError(f"x must be 1D float32 of length {cols}")
        if out is None:
            out = np.empty((rows,), dtype=np.float32)
        if not out.flags.writeable:
            raise ValueError("out must be writeable")
        if out.dtype != np.float32 or not out.flags["C_CONTIGUOUS"] or out.shape != (rows,):
            raise ValueError(f"out must be C-contiguous float32 of shape {(rows,)}")
        self._reject_overlap(out, pinned)
        if np.shares_memory(x, out):
            x = x.copy()
        lop = FtqLinearOp(
            struct_size=ctypes.sizeof(FtqLinearOp),
            batch=1,
            x_dtype=FTQ_DTYPE_F32,
            y_dtype=FTQ_DTYPE_F32,
            prec_flags=FTQ_PREC_F32,
            x=FtqBuf.from_array(x),
            y=FtqBuf.from_array(out),
        )
        with pool._use() if pool is not None else nullcontext() as ex:
            cmd = FtqCmd.cpu(ex)
            _check(_lib().ftq_cpu_linear_view(ctypes.byref(tv), None, ctypes.byref(lop), ctypes.byref(cmd)))
        return out

    def linear(
        self,
        x: np.ndarray,
        *,
        out: Optional[np.ndarray] = None,
        pool: Optional[ThreadPool] = None,
        prec_flags: int = FTQ_PREC_F32,
        beta: float = 0.0,
    ) -> np.ndarray:
        """Compute `Y = W * X + beta * Y_old` for 1D `[cols]` or 2D `[batch, cols]` FP32/FP16 inputs."""
        tv, pinned = self._snapshot_and_validate(native_validation=True)
        rows, cols = int(tv.fmt.rows), int(tv.fmt.cols)
        x_arr = np.ascontiguousarray(x)
        if x_arr.dtype == np.float32:
            x_dt = FTQ_DTYPE_F32
        elif x_arr.dtype == np.float16:
            x_dt = FTQ_DTYPE_F16
        else:
            x_arr = np.ascontiguousarray(x_arr, dtype=np.float32)
            x_dt = FTQ_DTYPE_F32
        is_1d = x_arr.ndim == 1
        if is_1d:
            if x_arr.shape[0] != cols:
                raise ValueError(f"x must have length {cols}")
            x2d = x_arr.reshape(1, cols)
        elif x_arr.ndim == 2 and x_arr.shape[1] == cols:
            x2d = x_arr
        else:
            raise ValueError(f"x must have shape ({cols},) or (batch, {cols}), got {x_arr.shape}")
        batch = int(x2d.shape[0])
        out_shape = (rows,) if is_1d else (batch, rows)
        if out is None:
            out = np.empty(out_shape, dtype=x_arr.dtype)
        if not out.flags.writeable:
            raise ValueError("out must be writeable")
        if out.dtype not in (np.float32, np.float16) or not out.flags["C_CONTIGUOUS"] or out.shape != out_shape:
            raise ValueError(f"out must be C-contiguous float32/float16 of shape {out_shape}")
        y_dt = FTQ_DTYPE_F32 if out.dtype == np.float32 else FTQ_DTYPE_F16
        self._reject_overlap(out, pinned)
        if np.shares_memory(x2d, out):
            x2d = x2d.copy()
        lop = FtqLinearOp(
            struct_size=ctypes.sizeof(FtqLinearOp),
            batch=batch,
            x_dtype=x_dt,
            y_dtype=y_dt,
            prec_flags=int(prec_flags),
            beta=float(beta),
            x=FtqBuf.from_array(x2d) if batch > 0 else FtqBuf.null(),
            y=FtqBuf.from_array(out) if batch > 0 else FtqBuf.null(),
            x_row_stride_bytes=x2d.strides[0],
            y_row_stride_bytes=out.strides[0] if not is_1d else rows * out.itemsize,
        )
        with pool._use() if pool is not None else nullcontext() as ex:
            cmd = FtqCmd.cpu(ex)
            _check(_lib().ftq_cpu_linear_view(ctypes.byref(tv), None, ctypes.byref(lop), ctypes.byref(cmd)))
        return out

    def to_bytes(self) -> bytes:
        tv, pinned = self._snapshot_and_validate()
        sz = ctypes.c_uint64(0)
        _check(_lib().ftq_blob_size(ctypes.byref(tv), ctypes.byref(sz)))
        buf = np.empty(sz.value, dtype=np.uint8)
        written = ctypes.c_uint64(0)
        _check(_lib().ftq_blob_write(ctypes.byref(tv), buf.ctypes.data, sz.value, ctypes.byref(written)))
        _ = pinned
        return buf.tobytes()

    @classmethod
    def from_buffer(cls, data: Union[bytes, bytearray, memoryview, np.ndarray]) -> "Tensor":
        arr = np.frombuffer(data, dtype=np.uint8)
        if (arr.ctypes.data & 7) != 0:
            arr = arr.copy()
        tv = FtqTensorC()
        _check(_lib().ftq_blob_read(arr.ctypes.data, arr.nbytes, ctypes.byref(tv)))
        base = arr.ctypes.data
        def _slice(ptr: Optional[int], nbytes: int) -> Optional[np.ndarray]:
            if not ptr or nbytes == 0:
                return None
            off = ptr - base
            return arr[off : off + nbytes]

        sz = FtqBufferSizes()
        # Variable-rate blobs may only specify rates in row_meta. The payload
        # length is already in tv, so use a valid nominal rate for section sizes.
        layout = FtqFormat.from_buffer_copy(tv.fmt)
        if layout.flags & FTQ_FLAG_VAR_RATE:
            layout.rate_q3 = 8
        _check(_lib().ftq_encode_sizes(ctypes.byref(layout), None, ctypes.byref(sz)))
        if layout.flags & FTQ_FLAG_PASSTHROUGH:
            lut_arr = None
        elif tv.fmt.flags & FTQ_FLAG_CUSTOM_LUT:
            lut_arr = _slice(tv.lut, sz.lut_bytes)
        else:
            lut_arr = _builtin_lut_snapshot(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version)
        return cls(
            fmt=tv.fmt,
            payload=_slice(tv.payload, tv.payload_bytes),
            scales=_slice(tv.scales, tv.scales_bytes),
            lut=lut_arr,
            signs_in=_slice(tv.signs_in, sz.signs_in_bytes) if tv.signs_in else None,
            signs_out=_slice(tv.signs_out, sz.signs_out_bytes) if tv.signs_out else None,
            row_meta=_slice(tv.row_meta, sz.row_meta_entries * ctypes.sizeof(FtqRowMeta)) if tv.row_meta else None,
            _owner_blob=arr,
        )


class Weight:
    """Bound FTQ weight handle owned by a `Context`."""

    def __init__(self, ctx: "Context", raw_ptr: ctypes.c_void_p, owner_refs: Tuple[object, ...] = ()):
        self._ctx = ctx
        self._ptr = raw_ptr
        self._owner_refs = owner_refs
        if ctx is not None and hasattr(ctx, "_weights"):
            ctx._weights.add(self)

    @property
    def raw(self) -> ctypes.c_void_p:
        if not self._ptr:
            raise RuntimeError("Weight is closed")
        return self._ptr

    def info(self) -> FtqWeightInfo:
        wi = FtqWeightInfo(struct_size=ctypes.sizeof(FtqWeightInfo))
        _check(_lib().ftq_weight_get_info(self.raw, ctypes.byref(wi)))
        return wi

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            _lib().ftq_weight_destroy(self._ptr)
            self._ptr = ctypes.c_void_p()
            self._owner_refs = ()
        ctx = getattr(self, "_ctx", None)
        if ctx is not None and hasattr(ctx, "_weights"):
            ctx._weights.discard(self)

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "Weight":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class Context:
    """FTQ execution context (`ftq_ctx`) for CPU inference and cold inspection."""

    def __init__(self, n_threads: int = 0):
        cfg = FtqCpuCfg(struct_size=ctypes.sizeof(FtqCpuCfg), n_threads=max(0, int(n_threads)), flags=0, reserved=0)
        ptr = ctypes.c_void_p()
        _check(_lib().ftq_ctx_create_cpu(ctypes.byref(cfg), ctypes.byref(ptr)))
        self._ptr = ptr
        self._n_threads = max(1, int(n_threads)) if int(n_threads) > 0 else 1
        self._weights: "weakref.WeakSet[Weight]" = weakref.WeakSet()

    @property
    def raw(self) -> ctypes.c_void_p:
        if not self._ptr:
            raise RuntimeError("Context is closed")
        return self._ptr

    def info(self) -> FtqCtxInfo:
        ci = FtqCtxInfo(struct_size=ctypes.sizeof(FtqCtxInfo), abi_version=FTQ_ABI_VERSION)
        _check(_lib().ftq_ctx_get_info(self.raw, ctypes.byref(ci)))
        return ci

    def warmup(self) -> None:
        _check(_lib().ftq_ctx_warmup(self.raw))

    def bind_tensor(self, tensor: Tensor, *, copy: bool = False, generation: int = 0) -> Weight:
        tv, pinned = tensor._snapshot_and_validate(native_validation=True)
        flags = FTQ_BIND_FROM_HOST_TENSOR | (FTQ_BIND_COPY if copy else 0)
        bdesc = FtqWeightBindDesc(
            struct_size=ctypes.sizeof(FtqWeightBindDesc),
            flags=flags,
            host_tensor=ctypes.pointer(tv),
            generation=int(generation),
        )
        w_ptr = ctypes.c_void_p()
        _check(_lib().ftq_weight_bind(self.raw, ctypes.byref(bdesc), ctypes.byref(w_ptr)))
        return Weight(self, w_ptr, owner_refs=() if copy else (tensor, tv, pinned))

    def bind_blob(
        self,
        data: Union[bytes, bytearray, memoryview, np.ndarray],
        *,
        verify_crc: bool = True,
        copy: bool = False,
        generation: int = 0,
    ) -> Weight:
        arr = np.frombuffer(data, dtype=np.uint8)
        if not copy and (arr.ctypes.data & 7) != 0:
            arr = arr.copy()
        flags = (FTQ_BIND_VERIFY_CRC if verify_crc else 0) | (FTQ_BIND_COPY if copy else 0)
        bdesc = FtqWeightBindDesc(
            struct_size=ctypes.sizeof(FtqWeightBindDesc),
            flags=flags,
            blob=FtqBuf.from_array(arr),
            generation=int(generation),
        )
        w_ptr = ctypes.c_void_p()
        _check(_lib().ftq_weight_bind(self.raw, ctypes.byref(bdesc), ctypes.byref(w_ptr)))
        return Weight(self, w_ptr, owner_refs=() if copy else (arr,))

    def op_check_linear(
        self,
        weight: Weight,
        batch: int,
        *,
        x_dtype: int = FTQ_DTYPE_F32,
        y_dtype: int = FTQ_DTYPE_F32,
        prec_flags: int = FTQ_PREC_F32,
        beta: float = 0.0,
    ) -> FtqOpRequirements:
        wi = weight.info()
        x_dummy = FtqBuf(0x1000, 0, max(1, int(batch)) * int(wi.fmt.cols) * 4)
        y_dummy = FtqBuf(0x200000, 0, max(1, int(batch)) * int(wi.fmt.rows) * 4)
        lop = FtqLinearOp(
            struct_size=ctypes.sizeof(FtqLinearOp),
            batch=int(batch),
            x_dtype=int(x_dtype),
            y_dtype=int(y_dtype),
            prec_flags=int(prec_flags),
            beta=float(beta),
            x=x_dummy,
            y=y_dummy,
        )
        carg = FtqOpCheckArg(
            struct_size=ctypes.sizeof(FtqOpCheckArg),
            op_kind=FTQ_OP_LINEAR,
            weight=weight.raw.value,
            op_desc=ctypes.addressof(lop),
        )
        req = FtqOpRequirements(struct_size=ctypes.sizeof(FtqOpRequirements))
        _check(_lib().ftq_op_check(self.raw, ctypes.byref(carg), ctypes.byref(req)))
        return req

    def linear(
        self,
        weight: Weight,
        x: np.ndarray,
        *,
        out: Optional[np.ndarray] = None,
        prec_flags: int = FTQ_PREC_F32,
        beta: float = 0.0,
        epilogue: Optional[FtqEpilogue] = None,
    ) -> np.ndarray:
        wi = weight.info()
        rows = int(wi.fmt.rows) // 2 if (epilogue is not None and (epilogue.flags & FTQ_EPI_PACKED_GATE_UP)) else int(wi.fmt.rows)
        cols = int(wi.fmt.cols)
        x_arr = np.ascontiguousarray(x)
        if x_arr.dtype == np.float32:
            x_dt = FTQ_DTYPE_F32
        elif x_arr.dtype == np.float16:
            x_dt = FTQ_DTYPE_F16
        else:
            x_arr = np.ascontiguousarray(x_arr, dtype=np.float32)
            x_dt = FTQ_DTYPE_F32
        is_1d = x_arr.ndim == 1
        x2d = x_arr.reshape(1, cols) if is_1d else x_arr
        if x2d.ndim != 2 or x2d.shape[1] != cols:
            raise ValueError(f"x must have shape ({cols},) or (batch, {cols}), got {x_arr.shape}")
        batch = int(x2d.shape[0])
        out_shape = (rows,) if is_1d else (batch, rows)
        if out is None:
            out = np.empty(out_shape, dtype=x_arr.dtype)
        if not out.flags.writeable or not out.flags["C_CONTIGUOUS"] or out.shape != out_shape:
            raise ValueError(f"out must be writeable C-contiguous of shape {out_shape}")
        if out.dtype not in (np.float32, np.float16):
            raise ValueError("out dtype must be float32 or float16")
        y_dt = FTQ_DTYPE_F32 if out.dtype == np.float32 else FTQ_DTYPE_F16
        if np.shares_memory(x2d, out):
            x2d = x2d.copy()
        lop = FtqLinearOp(
            struct_size=ctypes.sizeof(FtqLinearOp),
            batch=batch,
            x_dtype=x_dt,
            y_dtype=y_dt,
            prec_flags=int(prec_flags),
            beta=float(beta),
            x=FtqBuf.from_array(x2d) if batch > 0 else FtqBuf.null(),
            y=FtqBuf.from_array(out) if batch > 0 else FtqBuf.null(),
            x_row_stride_bytes=x2d.strides[0],
            y_row_stride_bytes=out.strides[0] if not is_1d else rows * out.itemsize,
            epilogue=ctypes.pointer(epilogue) if epilogue is not None else None,
        )
        _check(_lib().ftq_linear(self.raw, None, weight.raw, ctypes.byref(lop)))
        return out

    def decode(
        self,
        weight: Weight,
        *,
        out: Optional[np.ndarray] = None,
        keep_rotated: bool = False,
        padded: bool = False,
    ) -> np.ndarray:
        wi = weight.info()
        if padded and not keep_rotated:
            raise ValueError("padded=True requires keep_rotated=True")
        rows = int(wi.padded_rows if padded else wi.fmt.rows)
        cols = int(wi.padded_cols if padded else wi.fmt.cols)
        if out is None:
            out = np.empty((rows, cols), dtype=np.float32)
        if not out.flags.writeable or out.dtype != np.float32 or not out.flags["C_CONTIGUOUS"] or out.shape != (rows, cols):
            raise ValueError(f"out must be writeable C-contiguous float32 of shape {(rows, cols)}")
        flags = (FTQ_DECODE_KEEP_ROTATED if keep_rotated else FTQ_DECODE_DEFAULT) | (
            FTQ_DECODE_PADDED if padded else 0
        )
        dop = FtqDecodeOp(
            struct_size=ctypes.sizeof(FtqDecodeOp),
            dst_dtype=FTQ_DTYPE_F32,
            domain=FTQ_DOMAIN_STORED if keep_rotated else FTQ_DOMAIN_LOGICAL,
            flags=flags,
            dst=FtqBuf.from_array(out),
            dst_scales=FtqBuf.null(),
            dst_row_stride_bytes=out.strides[0],
        )
        _check(_lib().ftq_decode(self.raw, None, weight.raw, ctypes.byref(dop)))
        return out

    def get_rows(
        self,
        weight: Weight,
        row_ids: Union[Sequence[int], np.ndarray],
        *,
        dtype: str = "f32",
        out: Optional[np.ndarray] = None,
        strict_oob: bool = True,
    ) -> np.ndarray:
        wi = weight.info()
        ids = np.ascontiguousarray(row_ids, dtype=np.int32)
        if ids.ndim != 1:
            raise ValueError("row_ids must be 1D")
        n_rows = int(ids.shape[0])
        cols = int(wi.fmt.cols)
        dt_key = str(dtype).lower()
        if dt_key in ("f32", "float32"):
            np_dtype, c_dtype = np.float32, FTQ_DTYPE_F32
        elif dt_key in ("f16", "float16"):
            np_dtype, c_dtype = np.float16, FTQ_DTYPE_F16
        else:
            raise ValueError(f"unsupported dtype {dtype!r}")
        if out is None:
            out = np.empty((n_rows, cols), dtype=np_dtype)
        op = FtqGetRowsOp(
            struct_size=ctypes.sizeof(FtqGetRowsOp),
            n_rows=n_rows,
            dst_dtype=c_dtype,
            flags=FTQ_GET_ROWS_STRICT_OOB if strict_oob else FTQ_GET_ROWS_DEFAULT,
            row_ids=FtqBuf.from_array(ids) if n_rows > 0 else FtqBuf.null(),
            dst=FtqBuf.from_array(out) if n_rows > 0 else FtqBuf.null(),
            status=FtqBuf.null(),
            dst_row_stride_bytes=out.strides[0],
        )
        _check(_lib().ftq_get_rows(self.raw, None, weight.raw, ctypes.byref(op)))
        return out

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            for w in list(getattr(self, "_weights", ())):
                w.close()
            _lib().ftq_ctx_destroy(self._ptr)
            self._ptr = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "Context":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def inspect_blob(
    data: Union[bytes, bytearray, memoryview, np.ndarray],
    *,
    base_offset: int = 0,
    verify_crc: bool = False,
) -> Tuple[FtqBlobLayout, bytes]:
    """Inspect a single FTQ blob from a bounded byte buffer via `ftq_inspect_blob`."""
    arr = np.frombuffer(data, dtype=np.uint8)
    rd = _FtqReaderC(
        struct_size=ctypes.sizeof(_FtqReaderC),
        reserved=0,
        base=arr.ctypes.data if arr.nbytes > 0 else None,
        byte_len=arr.nbytes,
    )
    lay = FtqBlobLayout()
    hdr64 = np.empty((64,), dtype=np.uint8)
    flags = FTQ_INSPECT_VERIFY_CRC if verify_crc else FTQ_INSPECT_DEFAULT
    _check(_lib().ftq_inspect_blob(ctypes.byref(rd), int(base_offset), flags, ctypes.byref(lay), hdr64.ctypes.data))
    return lay, hdr64.tobytes()


def inspect_span(
    data: Union[bytes, bytearray, memoryview, np.ndarray],
    n_matrices: int,
    *,
    base_offset: int = 0,
    expected_rows: int = 0,
    expected_cols: int = 0,
    fixed_stride_bytes: int = 0,
    inspect_flags: int = FTQ_INSPECT_DEFAULT,
    return_offsets: bool = True,
    return_headers: bool = False,
) -> Tuple[FtqSpanInfo, Optional[np.ndarray], Optional[np.ndarray]]:
    """Inspect a contiguous/strided span of `n_matrices` blobs via `ftq_inspect_span`.

    Passes byte capacities (`offsets_cap_bytes` and `hdrs_cap_bytes`) per FTQ C11 ABI.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    rd = _FtqReaderC(
        struct_size=ctypes.sizeof(_FtqReaderC),
        reserved=0,
        base=arr.ctypes.data if arr.nbytes > 0 else None,
        byte_len=arr.nbytes,
    )
    info = FtqSpanInfo(struct_size=ctypes.sizeof(FtqSpanInfo))
    offsets = np.empty((int(n_matrices) + 1,), dtype=np.uint64) if return_offsets else None
    hdrs = np.empty((int(n_matrices), 64), dtype=np.uint8) if return_headers else None
    _check(
        _lib().ftq_inspect_span(
            ctypes.byref(rd),
            int(base_offset),
            int(n_matrices),
            int(expected_rows),
            int(expected_cols),
            int(fixed_stride_bytes),
            int(inspect_flags),
            ctypes.byref(info),
            offsets.ctypes.data if offsets is not None else None,
            offsets.nbytes if offsets is not None else 0,
            hdrs.ctypes.data if hdrs is not None else None,
            hdrs.nbytes if hdrs is not None else 0,
        )
    )
    return info, offsets, hdrs


def inspect_bundle(
    data: Union[bytes, bytearray, memoryview, np.ndarray],
    expected_shapes: Optional[Sequence[Tuple[int, int]]] = None,
    *,
    n_parts: Optional[int] = None,
    base_offset: int = 0,
    require_same_class_mask: int = 0,
    inspect_flags: int = FTQ_INSPECT_DEFAULT,
    return_headers: bool = False,
) -> Tuple[FtqBundleInfo, Optional[np.ndarray]]:
    """Inspect a multi-part MoE bundle via `ftq_inspect_bundle`."""
    arr = np.frombuffer(data, dtype=np.uint8)
    rd = _FtqReaderC(
        struct_size=ctypes.sizeof(_FtqReaderC),
        reserved=0,
        base=arr.ctypes.data if arr.nbytes > 0 else None,
        byte_len=arr.nbytes,
    )
    shapes_arr = None
    if expected_shapes is not None:
        shapes_list = list(expected_shapes)
        if n_parts is None:
            n_parts = len(shapes_list)
        shapes_arr = (FtqPartShape * len(shapes_list))(
            *(FtqPartShape(int(r), int(c)) for r, c in shapes_list)
        )
    if n_parts is None:
        raise ValueError("supply expected_shapes or n_parts")
    info = FtqBundleInfo(struct_size=ctypes.sizeof(FtqBundleInfo))
    hdrs = np.empty((int(n_parts), 64), dtype=np.uint8) if return_headers else None
    _check(
        _lib().ftq_inspect_bundle(
            ctypes.byref(rd),
            int(base_offset),
            int(n_parts),
            shapes_arr,
            int(require_same_class_mask),
            int(inspect_flags),
            ctypes.byref(info),
            hdrs.ctypes.data if hdrs is not None else None,
            hdrs.nbytes if hdrs is not None else 0,
        )
    )
    return info, hdrs


def from_bytes(data: Union[bytes, bytearray, memoryview, np.ndarray]) -> Tensor:
    """Deserialize a `.ftq` blob into a `Tensor` (zero-copy when 8-byte aligned; copies unaligned input)."""
    return Tensor.from_buffer(data)


def parse_blob_header(
    data: Union[bytes, bytearray, memoryview, np.ndarray],
    blob_bytes: Optional[int] = None,
) -> FtqBlobLayout:
    """Parse only the 64-byte `.ftq` header via C `ftq_blob_parse_header`."""
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.nbytes < 64:
        raise ValueError("FTQ header requires at least 64 bytes")
    total_bytes = arr.nbytes if blob_bytes is None else int(blob_bytes)
    hdr = np.ascontiguousarray(arr[:64], dtype=np.uint8)
    layout = FtqBlobLayout()
    _check(_lib().ftq_blob_parse_header(hdr.ctypes.data, total_bytes, ctypes.byref(layout)))
    return layout


def blob_size_for_format(
    rows: int,
    cols: int,
    *,
    bpw: Optional[float] = None,
    rate_q3: Optional[int] = None,
    hadamard: bool = False,
    rot_in: Optional[bool] = None,
    rot_out: Optional[bool] = None,
    row_tile: bool = False,
    lut_kind: Optional[int] = None,
    lut_id: int = 0,
    scale_kind: int = FTQ_SCALE_FP16,
    custom_lut: Union[bool, np.ndarray, memoryview] = False,
    row_rates_q3: Optional[Sequence[int]] = None,
    row_bpws: Optional[Sequence[float]] = None,
) -> int:
    """Compute exact `.ftq` serialized blob byte length via C `ftq_encode_sizes`.

    Pass ``custom_lut=<ndarray>`` (or explicit ``lut_kind=...``) to match ``encode()``'s exact
    section sizing; ``custom_lut=True`` without ``lut_kind`` uses ``default_lut_kind_for(flags, rate_q3)``.
    """
    if isinstance(rows, (bool, np.bool_)) or isinstance(cols, (bool, np.bool_)):
        raise ValueError("rows and cols must be positive uint32 integers")
    try:
        rows = operator.index(rows)
        cols = operator.index(cols)
    except TypeError as exc:
        raise ValueError("rows and cols must be positive uint32 integers") from exc
    if not (1 <= rows <= 0xFFFFFFFF and 1 <= cols <= 0xFFFFFFFF):
        raise ValueError("rows and cols must be positive uint32 integers")
    if row_bpws is not None and row_rates_q3 is not None:
        raise ValueError("supply only one of row_bpws and row_rates_q3")
    lid = _validate_lut_id(lut_id)
    rq = 16 if (bpw is None and rate_q3 is None) else _rate_q3(bpw, rate_q3)
    is_custom_bool = custom_lut is None or isinstance(custom_lut, (bool, np.bool_))
    is_custom_arr = not is_custom_bool
    has_custom_lut = is_custom_arr or bool(custom_lut)
    if has_custom_lut and lid != 0:
        raise ValueError("lut_id must be 0 when custom_lut is used")
    use_rot_in = hadamard if rot_in is None else bool(rot_in)
    use_rot_out = (False if row_tile else hadamard) if rot_out is None else bool(rot_out)
    if row_tile and use_rot_out:
        raise ValueError("row_tile=True is incompatible with rot_out=True")
    flags = 0
    if use_rot_in:
        flags |= FTQ_FLAG_ROT_IN_128
    if use_rot_out:
        flags |= FTQ_FLAG_ROT_OUT_128
    if row_tile:
        flags |= FTQ_FLAG_ROW_TILE
    row_rates = row_bpws if row_bpws is not None else row_rates_q3
    if row_rates is not None:
        if row_tile:
            raise ValueError("row_tile=True is incompatible with var-rate row_bpws/row_rates_q3")
        flags |= FTQ_FLAG_VAR_RATE
    if has_custom_lut:
        flags |= FTQ_FLAG_CUSTOM_LUT

    fmt = FtqFormat()
    _lib().ftq_format_init(ctypes.byref(fmt), rows, cols, rq)
    fmt.flags = flags
    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        fmt.lut_kind = _infer_custom_lut_kind(np.asarray(custom_lut)) if is_custom_arr else default_lut_kind_for(flags, rq)
    else:
        fmt.lut_kind = int(lut_kind)
    fmt.scale_kind = int(scale_kind)
    if has_custom_lut:
        fmt.lut_id = FTQ_LUT_ID_CUSTOM
        fmt.lut_version = FTQ_LUT_VER_CUSTOM
    else:
        fmt.lut_id = ftq_default_lut_id(int(fmt.lut_kind), int(fmt.flags), int(fmt.rate_q3)) if lid == 0 else lid
        fmt.lut_version = FTQ_LUT_VER_V1

    rr_arr = None
    if row_rates is not None:
        rates = (
            [_rate_q3(bpw=r) for r in row_rates]
            if row_bpws is not None
            else [_rate_q3(rate_q3=r) for r in row_rates]
        )
        if len(rates) != _tile_rows(fmt):
            raise ValueError(f"expected {_tile_rows(fmt)} tile-row rates, got {len(rates)}")
        rr_arr = np.array(rates, dtype=np.uint16)

    sz = FtqBufferSizes()
    _check(
        _lib().ftq_encode_sizes(
            ctypes.byref(fmt),
            rr_arr.ctypes.data if rr_arr is not None else None,
            ctypes.byref(sz),
        )
    )

    def _align16(n: int) -> int:
        return (n + 15) & ~15

    total = 64
    for section_bytes in (
        int(sz.payload_bytes),
        int(sz.scales_bytes),
        int(sz.lut_bytes) if has_custom_lut else 0,
        int(sz.signs_in_bytes),
        int(sz.signs_out_bytes),
        int(sz.row_meta_entries) * ctypes.sizeof(FtqRowMeta),
    ):
        if section_bytes:
            total += _align16(section_bytes)
    return total


def fwht128_rows(
    data: np.ndarray,
    signs: Optional[np.ndarray] = None,
    *,
    pre_sign: int = 0,
) -> np.ndarray:
    """Apply orthonormal 128-point FWHT along each row via C `ftq_fwht128_f32`."""
    out = np.array(data, dtype=np.float32, copy=True, order="C")
    if out.ndim != 2 or out.shape[0] < 1 or out.shape[1] < 128 or (out.shape[1] % 128) != 0:
        raise ValueError(f"data must be 2D with cols a positive multiple of 128, got {out.shape}")
    rows, cols = out.shape
    n_blocks = cols // 128
    signs_arr = None
    signs_ptr = None
    if signs is not None:
        signs_arr = np.ascontiguousarray(signs, dtype=np.uint8)
        if signs_arr.ndim != 1 or signs_arr.nbytes < cols // 8:
            raise ValueError(f"signs must be 1D uint8 with at least {cols // 8} bytes")
        signs_ptr = signs_arr.ctypes.data
    fn = _lib().ftq_fwht128_f32
    for r in range(rows):
        fn(out[r].ctypes.data, n_blocks, signs_ptr, int(pre_sign))
    _ = signs_arr
    return out


def _refine_passes(value: int) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or not 0 <= value <= 0xFFFFFFFF:
        raise ValueError("refine_iters must be a non-negative uint32 integer")
    return int(value) or FTQ_DEFAULT_REFINE_ITERS


def encode(
    weights: np.ndarray,
    bpw: Optional[float] = None,
    *,
    rate_q3: Optional[int] = None,
    row_rates_q3: Optional[Sequence[int]] = None,
    hadamard: bool = False,
    rot_in: Optional[bool] = None,
    rot_out: Optional[bool] = None,
    row_tile: bool = False,
    quality: int = FTQ_QUALITY_EXACT,
    refine_iters: int = FTQ_DEFAULT_REFINE_ITERS,
    closure_budget: int = 0,
    lut_kind: Optional[int] = None,
    lut_id: int = 0,
    scale_kind: int = FTQ_SCALE_FP16,
    fit_custom_lut: bool = False,
    custom_lut: Optional[Union[np.ndarray, memoryview]] = None,
    importance: Optional[np.ndarray] = None,
    row_bpws: Optional[Sequence[float]] = None,
    pool: Optional[ThreadPool] = None,
    sign_seed: int = 0x243F6A8885A308D3,
) -> Tensor:
    if (not isinstance(closure_budget, (int, np.integer)) or isinstance(closure_budget, bool)
            or (closure_budget != 0 and not 2 <= closure_budget <= 32)):
        raise ValueError("closure_budget must be 0 or an integer from 2 through 32")
    if closure_budget:
        if quality != FTQ_QUALITY_EXACT:
            raise ValueError("closure_budget requires FTQ_QUALITY_EXACT")
        quality = 0x10000 + int(closure_budget)
    if fit_custom_lut and custom_lut is not None:
        raise ValueError("fit_custom_lut=True and custom_lut=... are mutually exclusive")
    lid = _validate_lut_id(lut_id)
    w = np.ascontiguousarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("weights must be a 2D float32 array")
    rows, cols = w.shape
    rate_q3 = 16 if bpw is None and rate_q3 is None else _rate_q3(bpw, rate_q3)
    use_rot_in = hadamard if rot_in is None else bool(rot_in)
    use_rot_out = (False if row_tile else hadamard) if rot_out is None else bool(rot_out)
    if row_tile and use_rot_out:
        raise ValueError("row_tile=True is incompatible with rot_out=True")
    if row_bpws is not None and row_rates_q3 is not None:
        raise ValueError("supply only one of row_bpws and row_rates_q3")
    row_rates = row_bpws if row_bpws is not None else row_rates_q3
    if row_rates is not None and row_tile:
        raise ValueError("row_tile=True is incompatible with var-rate row_bpws/row_rates_q3")

    flags = 0
    if use_rot_in:
        flags |= FTQ_FLAG_ROT_IN_128
    if use_rot_out:
        flags |= FTQ_FLAG_ROT_OUT_128
    if row_tile:
        flags |= FTQ_FLAG_ROW_TILE
    if row_rates is not None:
        flags |= FTQ_FLAG_VAR_RATE
    use_custom_lut = fit_custom_lut or (custom_lut is not None)
    if use_custom_lut:
        if lid != 0:
            raise ValueError("lut_id must be 0 when fit_custom_lut=True or custom_lut is provided")
        flags |= FTQ_FLAG_CUSTOM_LUT

    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        resolved_lut = _infer_custom_lut_kind(custom_lut) if custom_lut is not None else default_lut_kind_for(flags, rate_q3)
    else:
        resolved_lut = int(lut_kind)

    fmt = FtqFormat()
    _lib().ftq_format_init(ctypes.byref(fmt), rows, cols, rate_q3)
    fmt.flags = flags
    fmt.lut_kind = resolved_lut
    fmt.scale_kind = int(scale_kind)
    if use_custom_lut:
        fmt.lut_id = FTQ_LUT_ID_CUSTOM
        fmt.lut_version = FTQ_LUT_VER_CUSTOM
    else:
        fmt.lut_id = ftq_default_lut_id(resolved_lut, int(fmt.flags), int(fmt.rate_q3)) if lid == 0 else lid
        fmt.lut_version = FTQ_LUT_VER_V1

    opts = FtqEncodeOpts()
    opts.struct_size = ctypes.sizeof(FtqEncodeOpts)
    opts.quality = FTQ_QUALITY_EXACT
    opts.weight_kind = FTQ_WEIGHT_NONE
    opts.refine_iters = _refine_passes(refine_iters)
    opts.quality = quality
    opts.fit_custom_lut = 1 if fit_custom_lut else 0
    opts.sign_seed = sign_seed

    imp_arr = None
    if importance is not None:
        imp_arr = np.ascontiguousarray(importance, dtype=np.float32)
        if imp_arr.ndim == 1 and imp_arr.shape[0] == cols:
            opts.weight_kind = FTQ_WEIGHT_DIAG
            opts.weights_imp = imp_arr.ctypes.data
        elif imp_arr.ndim == 2 and imp_arr.shape == (cols, cols):
            opts.weight_kind = FTQ_WEIGHT_LDLQ
            opts.weights_imp = imp_arr.ctypes.data
        else:
            raise ValueError("importance must have shape (cols,) or (cols, cols)")

    rr_arr = None
    if row_rates is not None:
        rates = ([_rate_q3(bpw=r) for r in row_rates] if row_bpws is not None else
                 [_rate_q3(rate_q3=r) for r in row_rates])
        if len(rates) != _tile_rows(fmt):
            raise ValueError(f"expected {_tile_rows(fmt)} tile-row rates, got {len(rates)}")
        rr_arr = np.array(rates, dtype=np.uint16)
        opts.row_rates_q3 = rr_arr.ctypes.data

    sz = FtqBufferSizes()
    _check(_lib().ftq_encode_sizes(ctypes.byref(fmt), rr_arr.ctypes.data if rr_arr is not None else None, ctypes.byref(sz)))

    payload = np.empty(sz.payload_bytes, dtype=np.uint8)
    scales = np.empty(sz.scales_bytes, dtype=np.uint8)
    if custom_lut is not None:
        lut = _normalize_custom_lut_np(custom_lut, resolved_lut)
    elif fit_custom_lut:
        lut = np.empty(sz.lut_bytes, dtype=np.uint8)
    else:
        lut = None
    signs_in = np.empty(sz.signs_in_bytes, dtype=np.uint8) if sz.signs_in_bytes else None
    signs_out = np.empty(sz.signs_out_bytes, dtype=np.uint8) if sz.signs_out_bytes else None
    row_meta = np.empty(sz.row_meta_entries * ctypes.sizeof(FtqRowMeta), dtype=np.uint8) if sz.row_meta_entries else None

    eo = FtqEncodeOut(
        payload=payload.ctypes.data, payload_cap=payload.nbytes,
        scales=scales.ctypes.data, scales_cap=scales.nbytes,
        lut_out=lut.ctypes.data if lut is not None else None, lut_cap=lut.nbytes if lut is not None else 0,
        signs_in=signs_in.ctypes.data if signs_in is not None else None, signs_in_cap=signs_in.nbytes if signs_in is not None else 0,
        signs_out=signs_out.ctypes.data if signs_out is not None else None, signs_out_cap=signs_out.nbytes if signs_out is not None else 0,
        row_meta=row_meta.ctypes.data if row_meta is not None else None, row_meta_cap=sz.row_meta_entries,
    )
    with pool._use() if pool is not None else nullcontext() as ex:
        _check(
            _lib().ftq_encode_f32(
                ctypes.byref(fmt), ctypes.byref(opts), w.ctypes.data, w.strides[0],
                ctypes.byref(eo), ctypes.byref(ex) if ex is not None else None,
            )
        )
    fmt.fine_delta = eo.fitted_fine_delta
    return Tensor(fmt, payload, scales, lut=lut, signs_in=signs_in, signs_out=signs_out, row_meta=row_meta)


def encode_native_fit(*args, **kwargs) -> Tensor:
    """Offline multi-start fitting for unrotated 16x16 FTQ1 tensors at 3 or 4 bpw."""
    from .native_fit import encode_native_fit as _encode

    return _encode(*args, **kwargs)


def encode_torch(*args, **kwargs) -> Tensor:
    """Lazy wrapper around `ftq.torch_encode.encode_torch` (PyTorch + Triton/MPS GPU encoder)."""
    from .torch_encode import encode_torch as _encode_torch

    return _encode_torch(*args, **kwargs)


def _require_pt_array(name: str, arr: object, allowed_dtypes: Tuple[np.dtype, ...]) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray")
    if arr.dtype.hasobject or not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be a C-contiguous non-object numpy.ndarray")
    if arr.dtype not in allowed_dtypes:
        expected = ", ".join(str(d) for d in allowed_dtypes)
        raise ValueError(f"{name} must have dtype in ({expected}), got {arr.dtype}")
    return arr


def _validate_pt_global_scale(global_scale: object) -> float:
    import math
    import struct

    if isinstance(global_scale, (bool, np.bool_)):
        raise ValueError("global_scale must be a finite positive float32 scalar")
    if isinstance(global_scale, np.ndarray):
        if global_scale.size != 1 or global_scale.dtype.hasobject or not np.issubdtype(global_scale.dtype, np.number):
            raise ValueError("global_scale array must be a single real numeric scalar")
        if np.issubdtype(global_scale.dtype, np.complexfloating):
            raise ValueError("global_scale must be real, not complex")
        val = float(global_scale.reshape(-1)[0])
    elif isinstance(global_scale, (int, float, np.integer, np.floating)):
        val = float(global_scale)
    else:
        raise ValueError(f"global_scale must be a finite positive float32 scalar, got {type(global_scale).__name__}")
    if not math.isfinite(val):
        raise ValueError(f"global_scale must be finite, got {val!r}")
    try:
        packed = struct.pack("<f", val)
    except OverflowError as exc:
        raise ValueError(f"global_scale overflows float32: {val!r}") from exc
    bits = struct.unpack("<I", packed)[0]
    f32_val = struct.unpack("<f", packed)[0]
    if bits == 0x80000000 or not math.isfinite(f32_val) or f32_val <= 0.0:
        raise ValueError(f"global_scale must be strictly positive finite float32 (got {val!r}, bits=0x{bits:08X})")
    return f32_val


def _make_pt_format(
    rows: int,
    cols: int,
    rate_q3: int,
    pt_kind: int,
    scale_kind: int,
    block_rows: int,
    block_cols: int,
    fine_delta: float = 0.0,
) -> FtqFormat:
    return FtqFormat(
        struct_size=FTQ1_WIRE_FORMAT_SIZE,
        abi_version=FTQ_ABI_VERSION,
        rows=int(rows),
        cols=int(cols),
        flags=FTQ_FLAG_PASSTHROUGH,
        rate_q3=int(rate_q3),
        lut_kind=int(pt_kind),
        scale_kind=int(scale_kind),
        fine_delta=float(fine_delta),
        lut_id=int(block_rows),
        lut_version=int(block_cols),
    )


def _resolve_fp4_cols(packed_cols: int, cols: Optional[int]) -> int:
    if packed_cols <= 0:
        raise ValueError("weight_packed must have positive column count")
    expected_cols = packed_cols * 2
    if cols is None:
        return expected_cols
    if isinstance(cols, (bool, np.bool_)):
        raise ValueError("cols must be a positive even integer")
    try:
        c = operator.index(cols)
    except TypeError as exc:
        raise ValueError("cols must be a positive even integer") from exc
    if c <= 0 or (c & 1) != 0 or c != expected_cols:
        raise ValueError(f"cols must equal packed_cols * 2 ({expected_cols}), got {c}")
    return c


def wrap_mxfp4(
    weight_packed: np.ndarray,
    scales_e8m0: np.ndarray,
    *,
    cols: Optional[int] = None,
) -> Tensor:
    """Wrap native packed E2M1 MXFP4 weights and E8M0 block-(1, 32) scales with zero copy."""
    w = _require_pt_array("weight_packed", weight_packed, (np.dtype(np.uint8), np.dtype(np.int8)))
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"weight_packed must be 2D with positive dimensions, got {w.shape}")
    rows, packed_cols = int(w.shape[0]), int(w.shape[1])
    logical_cols = _resolve_fp4_cols(packed_cols, cols)
    exp_sc_shape = (rows, (logical_cols + 31) // 32)
    sc = _require_pt_array("scales_e8m0", scales_e8m0, (np.dtype(np.uint8),))
    if sc.shape != exp_sc_shape:
        raise ValueError(f"scales_e8m0 must have shape {exp_sc_shape}, got {sc.shape}")
    payload_u8 = w.view(np.uint8) if w.dtype != np.dtype(np.uint8) else w
    fmt = _make_pt_format(rows, logical_cols, 32, FTQ_PT_E2M1_MXFP4, FTQ_SCALE_E8M0, 1, 32, 0.0)
    return Tensor(fmt=fmt, payload=payload_u8, scales=sc, lut=None)


def wrap_nvfp4(
    weight_packed: np.ndarray,
    scales_e4m3: np.ndarray,
    global_scale: Union[float, np.floating, np.ndarray],
    *,
    scale_mode: Literal["mul", "div"],
    cols: Optional[int] = None,
) -> Tensor:
    """Wrap native packed E2M1 NVFP4 weights, FP8 E4M3 block-(1, 16) scales, and global_scale.

    `scale_mode` is required and must be either `"mul"` (global multiplier) or `"div"` (global divisor).
    """
    if scale_mode == "mul":
        pt_kind = FTQ_PT_E2M1_NVFP4_MUL
    elif scale_mode == "div":
        pt_kind = FTQ_PT_E2M1_NVFP4_DIV
    else:
        raise ValueError(f"scale_mode must be 'mul' or 'div', got {scale_mode!r}")
    w = _require_pt_array("weight_packed", weight_packed, (np.dtype(np.uint8), np.dtype(np.int8)))
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"weight_packed must be 2D with positive dimensions, got {w.shape}")
    rows, packed_cols = int(w.shape[0]), int(w.shape[1])
    logical_cols = _resolve_fp4_cols(packed_cols, cols)
    exp_sc_shape = (rows, (logical_cols + 15) // 16)
    sc = _require_pt_array("scales_e4m3", scales_e4m3, (np.dtype(np.uint8),))
    if sc.shape != exp_sc_shape:
        raise ValueError(f"scales_e4m3 must have shape {exp_sc_shape}, got {sc.shape}")
    gs_f32 = _validate_pt_global_scale(global_scale)
    payload_u8 = w.view(np.uint8) if w.dtype != np.dtype(np.uint8) else w
    fmt = _make_pt_format(rows, logical_cols, 32, pt_kind, FTQ_SCALE_FP8_E4M3, 1, 16, gs_f32)
    return Tensor(fmt=fmt, payload=payload_u8, scales=sc, lut=None)


_FP8_E8M0_ALLOWED_BLOCKS = frozenset({(1, 32), (32, 32), (128, 128)})
_FP8_FLOAT_ALLOWED_BLOCKS = frozenset({(128, 128), (32, 32), (1, 128), (1, 0), (0, 0)})


def wrap_fp8(
    weight_e4m3: np.ndarray,
    scales: np.ndarray,
    *,
    block_size: Tuple[int, int] = (128, 128),
    scale_kind: Union[str, int] = "auto",
) -> Tensor:
    """Wrap native float8_e4m3fn weights and FP32/FP16/E8M0 block scales with zero copy."""
    w = _require_pt_array("weight_e4m3", weight_e4m3, (np.dtype(np.uint8),))
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0:
        raise ValueError(f"weight_e4m3 must be 2D uint8 with positive dimensions, got {w.shape}")
    rows, cols = int(w.shape[0]), int(w.shape[1])

    if not isinstance(block_size, Sequence) or len(block_size) != 2:
        raise ValueError(f"block_size must be a 2-tuple (block_rows, block_cols), got {block_size!r}")
    br_raw, bc_raw = block_size
    if isinstance(br_raw, (bool, np.bool_)) or isinstance(bc_raw, (bool, np.bool_)):
        raise ValueError("block_size entries must be non-negative integers")
    br = operator.index(br_raw)
    bc = operator.index(bc_raw)
    if br < 0 or bc < 0 or br > 0xFFFF or bc > 0xFFFF:
        raise ValueError(f"block_size entries out of uint16 range: ({br}, {bc})")

    if not isinstance(scales, np.ndarray) or scales.dtype.hasobject or not scales.flags.c_contiguous:
        raise ValueError("scales must be a C-contiguous non-object numpy.ndarray")

    if scale_kind == "auto":
        if scales.dtype == np.dtype(np.float32):
            resolved_sk = FTQ_SCALE_FP32
        elif scales.dtype == np.dtype(np.float16):
            resolved_sk = FTQ_SCALE_FP16
        elif scales.dtype == np.dtype(np.uint8):
            resolved_sk = FTQ_SCALE_E8M0
        else:
            raise ValueError(
                f"cannot infer FP8 scale_kind from dtype {scales.dtype}; expected float32, float16, or uint8"
            )
    elif isinstance(scale_kind, str):
        sk_key = scale_kind.lower()
        if sk_key in ("fp32", "f32"):
            resolved_sk = FTQ_SCALE_FP32
        elif sk_key in ("fp16", "f16"):
            resolved_sk = FTQ_SCALE_FP16
        elif sk_key in ("e8m0", "u8", "f8_e8m0"):
            resolved_sk = FTQ_SCALE_E8M0
        else:
            raise ValueError(f"unsupported FP8 scale_kind={scale_kind!r}")
    elif isinstance(scale_kind, (int, np.integer)) and not isinstance(scale_kind, (bool, np.bool_)):
        resolved_sk = int(scale_kind)
    else:
        raise ValueError(f"unsupported FP8 scale_kind={scale_kind!r}")

    if resolved_sk == FTQ_SCALE_E8M0:
        expected_dtype = np.dtype(np.uint8)
        allowed_blocks = _FP8_E8M0_ALLOWED_BLOCKS
    elif resolved_sk == FTQ_SCALE_FP32:
        expected_dtype = np.dtype(np.float32)
        allowed_blocks = _FP8_FLOAT_ALLOWED_BLOCKS
    elif resolved_sk == FTQ_SCALE_FP16:
        expected_dtype = np.dtype(np.float16)
        allowed_blocks = _FP8_FLOAT_ALLOWED_BLOCKS
    else:
        raise ValueError(f"unsupported FP8 scale_kind={resolved_sk}")

    if (br, bc) not in allowed_blocks:
        raise ValueError(f"block_size={(br, bc)} is not allowed for FP8 scale_kind={resolved_sk}")
    if scales.dtype != expected_dtype:
        raise ValueError(f"scales must have dtype {expected_dtype} for scale_kind={resolved_sk}, got {scales.dtype}")

    eff_br = rows if br == 0 else br
    eff_bc = cols if bc == 0 else bc
    exp_sc_shape = ((rows + eff_br - 1) // eff_br, (cols + eff_bc - 1) // eff_bc)
    if scales.shape == exp_sc_shape:
        sc_arr = scales
    elif br == 0 and bc == 0 and scales.shape in ((), (1,)):
        sc_arr = scales.reshape((1, 1))
    elif br == 1 and bc == 0 and scales.shape == (rows,):
        sc_arr = scales.reshape((rows, 1))
    else:
        raise ValueError(f"scales must have shape {exp_sc_shape}, got {scales.shape}")

    fmt = _make_pt_format(rows, cols, 64, FTQ_PT_E4M3_FP8, resolved_sk, br, bc, 0.0)
    return Tensor(fmt=fmt, payload=w, scales=sc_arr, lut=None)


def wrap_mxfp8(
    weight_e4m3: np.ndarray,
    scales_e8m0: np.ndarray,
) -> Tensor:
    """Wrap native float8_e4m3fn MXFP8 weights and E8M0 block-(1, 32) scales with zero copy."""
    return wrap_fp8(weight_e4m3, scales_e8m0, block_size=(1, 32), scale_kind=FTQ_SCALE_E8M0)


from .io import (  # noqa: E402
    FTQ_SAFETENSORS_HEADER_ALIGNMENT,
    FTQ_SAFETENSORS_SCHEMA_VERSION,
    FtqBlobWriter,
    FtqReader,
    RawSafetensorsReader,
    SafetensorsWriter,
    open_reader,
    open_safetensors_raw,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FTQ_ABI_VERSION",
    "FTQ_FORMAT_VERSION",
    "FTQ_VERSION_MAJOR",
    "FTQ_VERSION_MINOR",
    "FTQ_VERSION_PATCH",
    "FTQ1_WIRE_HEADER_SIZE",
    "FTQ1_WIRE_FORMAT_SIZE",
    "FTQ_TILE_DIM",
    "FTQ_TILE_WEIGHTS",
    "FTQ_ROW_TILE_COLS",
    "FTQ_TRELLIS_L",
    "FTQ_TRELLIS_V",
    "FTQ_FIB_HASH",
    "FTQ_LUT_MAX_ENTRIES",
    "FTQ_LUT_FIB1024",
    "FTQ_LUT_FIB512",
    "FTQ_FWHT_BLOCK",
    "FTQ_RATE_Q3_MIN",
    "FTQ_RATE_Q3_MAX",
    "FTQ_FINE_BITS_MAX",
    "FTQ_MAGIC_U32",
    "FTQ_OK",
    "FTQ_ERROR_INVALID_ARG",
    "FTQ_ERROR_ABI_MISMATCH",
    "FTQ_ERROR_BAD_RATE",
    "FTQ_ERROR_BAD_SHAPE",
    "FTQ_ERROR_BUFFER_TOO_SMALL",
    "FTQ_ERROR_BAD_ALIGNMENT",
    "FTQ_ERROR_CORRUPT",
    "FTQ_ERROR_UNSUPPORTED",
    "FTQ_ERROR_OUT_OF_MEMORY",
    "FTQ_ERROR_BACKEND",
    "FTQ_ERROR_IO",
    "FTQ_ERROR_CAPTURE_UNSAFE",
    "FTQ_ERROR_SCRATCH_TOO_SMALL",
    "FTQ_ERROR_STALE_GENERATION",
    "FTQ_ERROR_CLASS_MISMATCH",
    "FTQ_BACKEND_CPU",
    "FTQ_BACKEND_CUDA",
    "FTQ_BACKEND_METAL",
    "FTQ_BACKEND_VULKAN",
    "FTQ_BACKEND_WEBGPU",
    "FTQ_DTYPE_NONE",
    "FTQ_DTYPE_F32",
    "FTQ_DTYPE_F16",
    "FTQ_DTYPE_I8",
    "FTQ_DTYPE_BLOCK_I8",
    "FTQ_DTYPE_I32",
    "FTQ_DTYPE_U32",
    "FTQ_DOMAIN_LOGICAL",
    "FTQ_DOMAIN_STORED",
    "FTQ_PREC_F32",
    "FTQ_PREC_ALLOW_FP16",
    "FTQ_PREC_ALLOW_W8A8",
    "FTQ_PREC_STRICT_I8",
    "FTQ_BUF_UNSIZED",
    "FTQ_CMD_DEFAULT",
    "FTQ_CMD_MTL_CONCURRENT",
    "FTQ_CMD_DEBUG_ASSERT_GRAPH",
    "FTQ_CAP_W8A8",
    "FTQ_CAP_FP16_MMA",
    "FTQ_CAP_UMA",
    "FTQ_CAP_MOE_DYNAMIC",
    "FTQ_CAP_MOE_GROUPED",
    "FTQ_CAP_MOE_WEIGHTED_REDUCE",
    "FTQ_CAP_EPILOGUE",
    "FTQ_CAP_GRAPH_CAPTURE_SAFE",
    "FTQ_CPU_SCALAR",
    "FTQ_CPU_NEON",
    "FTQ_CPU_AVX2",
    "FTQ_CPU_AVX512",
    "FTQ_CPU_F16C",
    "FTQ_BIND_DEFAULT",
    "FTQ_BIND_VERIFY_CRC",
    "FTQ_BIND_COPY",
    "FTQ_BIND_FROM_SECTIONS",
    "FTQ_BIND_FROM_HOST_TENSOR",
    "FTQ_WEIGHT_CAP_W8A8_ELIGIBLE",
    "FTQ_WEIGHT_CAP_FP16_SAFE",
    "FTQ_WEIGHT_CAP_ROW_TILE",
    "FTQ_WEIGHT_CAP_PASSTHROUGH",
    "FTQ_WEIGHT_CAP_PT_EXACT_I8",
    "FTQ_WEIGHT_CAP_PT_APPROX_W8A8",
    "FTQ_MOE_TABLE_STATIC",
    "FTQ_MOE_TABLE_DYNAMIC",
    "FTQ_MOE_TABLE_OPT_PT_W8A8",
    "FTQ_MOE_CAP_W8A8_ELIGIBLE",
    "FTQ_MOE_CAP_PACKED_GLU_PREFILL",
    "FTQ_MOE_CAP_SHARED_ROT_IN",
    "FTQ_MOE_CAP_SHARED_ROT_OUT",
    "FTQ_MOE_CAP_WEIGHTED_REDUCE",
    "FTQ_MOE_CAP_DYNAMIC",
    "FTQ_MAX_BUNDLE_PARTS",
    "FTQ_INSPECT_DEFAULT",
    "FTQ_INSPECT_VERIFY_CRC",
    "FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE",
    "FTQ_INSPECT_REQUIRE_UNIFORM_CLASS",
    "FTQ_GLU_NONE",
    "FTQ_GLU_SWIGLU",
    "FTQ_GLU_GEGLU",
    "FTQ_GLU_GEGLU_ERF",
    "FTQ_GLU_SWIGLU_OAI",
    "FTQ_GLU_SWIGLU_CLAMP",
    "FTQ_GLU_SITU",
    "FTQ_EPI_DEFAULT",
    "FTQ_EPI_PACKED_GATE_UP",
    "FTQ_EPI_PACKED_SWAPPED",
    "FTQ_EPI_EXT_UP",
    "FTQ_EPI_CUSTOM_ALPHA",
    "FTQ_EPI_CUSTOM_LIMIT",
    "FTQ_BIAS_NONE",
    "FTQ_BIAS_BCAST",
    "FTQ_BIAS_FULL",
    "FTQ_BIAS_EXPERT",
    "FTQ_MOE_OUT_SLOTS",
    "FTQ_MOE_OUT_WEIGHTED_REDUCE",
    "FTQ_MOE_DEFAULT",
    "FTQ_MOE_SKIP_MISSING",
    "FTQ_MOE_KEEP_ROT_OUT",
    "FTQ_MOE_MISSING_IS_ERROR",
    "FTQ_MOE_STATUS_BAD_HEADER",
    "FTQ_MOE_STATUS_CLASS_MISMATCH",
    "FTQ_MOE_STATUS_OOB_INDEX",
    "FTQ_MOE_STATUS_MISSING_SLOT",
    "FTQ_ROUTE_DOMAIN_DEVICE_CSR",
    "FTQ_ROUTE_DOMAIN_HOST_CSR",
    "FTQ_GET_ROWS_DEFAULT",
    "FTQ_GET_ROWS_STRICT_OOB",
    "FTQ_PATH_F32",
    "FTQ_PATH_FP16_MMA",
    "FTQ_PATH_W8A8_MMA",
    "FTQ_PATH_PACKED_GLU",
    "FTQ_PATH_WEIGHTED_REDUCE",
    "FTQ_PATH_GROUPED_CSR",
    "FTQ_PATH_ROW_TILE",
    "FTQ_PATH_PASSTHROUGH_F32",
    "FTQ_PATH_PASSTHROUGH_FP16_MMA",
    "FTQ_PATH_PASSTHROUGH_W8A8_MMA",
    "FTQ_PATH_PASSTHROUGH_NATIVE",
    "FTQ_LUT_INT8_1024",
    "FTQ_LUT_INT8_512",
    "FTQ_LUT_FP16_1024",
    "FTQ_LUT_FP16_512",
    "FTQ_LUT_E2M1_1024",
    "FTQ_LUT_DEFAULT",
    "FTQ_DEFAULT_REFINE_ITERS",
    "FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3",
    "FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3",
    "FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3",
    "default_lut_kind_for",
    "default_lut_kind",
    "ftq_default_lut_id",
    "builtin_lut_e2m1_1024",
    "builtin_lut_resolve",
    "FTQ_LUT_ID_CUSTOM",
    "FTQ_LUT_ID_GAUSS_FIB",
    "FTQ_LUT_ID_E2M1_S150",
    "FTQ_LUT_ID_E2M1_R165",
    "FTQ_LUT_ID_E2M1_P1_ROT",
    "FTQ_LUT_ID_E2M1_P1_UNROT",
    "FTQ_LUT_ID_E2M1_P1_ROT_LO",
    "FTQ_LUT_VER_CUSTOM",
    "FTQ_LUT_VER_V1",
    "FTQ_SCALE_FP16",
    "FTQ_SCALE_FP32",
    "FTQ_SCALE_E8M0",
    "FTQ_SCALE_FP8_E4M3",
    "FTQ_FLAG_ROT_IN_128",
    "FTQ_FLAG_ROT_OUT_128",
    "FTQ_FLAG_ROT_BOTH_128",
    "FTQ_FLAG_CUSTOM_LUT",
    "FTQ_FLAG_VAR_RATE",
    "FTQ_FLAG_ROW_TILE",
    "FTQ_FLAG_PASSTHROUGH",
    "FTQ_HAS_ROW_TILE",
    "FTQ_HAS_PASSTHROUGH",
    "FTQ_HAS_PACKED_E2M1_LUT",
    "FTQ_PT_E2M1_MXFP4",
    "FTQ_PT_E2M1_NVFP4_MUL",
    "FTQ_PT_E2M1_NVFP4_DIV",
    "FTQ_PT_E4M3_FP8",
    "FTQ_QUALITY_FAST",
    "FTQ_QUALITY_BALANCED",
    "FTQ_QUALITY_EXACT",
    "FTQ_QUALITY_ADAPTIVE_6",
    "FTQ_QUALITY_ADAPTIVE_32",
    "FTQ_WEIGHT_NONE",
    "FTQ_WEIGHT_DIAG",
    "FTQ_WEIGHT_LDLQ",
    "FTQ_OP_LINEAR",
    "FTQ_OP_MOE_ROUTED",
    "FTQ_OP_MOE_GROUPED",
    "FTQ_OP_GET_ROWS",
    "FTQ_OP_DECODE",
    "FTQ_OP_FWHT128",
    "FTQ_OP_QUANTIZE_ACT",
    "FTQ_OP_ENCODE",
    "FTQ_DECODE_DEFAULT",
    "FTQ_DECODE_KEEP_ROTATED",
    "FTQ_DECODE_PADDED",
    "FTQ_SAFETENSORS_HEADER_ALIGNMENT",
    "FTQ_SAFETENSORS_SCHEMA_VERSION",
    "FTQ_EXEC_MODE_SHIFT",
    "FTQ_EXEC_MODE_MASK",
    "FTQ_EXEC_AUTO",
    "FTQ_EXEC_DECODE",
    "FTQ_EXEC_PREFILL",
    "FtqError",
    "FtqFormat",
    "FtqBlobLayout",
    "FtqRateSpec",
    "FtqRowMeta",
    "FtqSectionSpans",
    "FtqTensorC",
    "FtqBuf",
    "FtqCmd",
    "FtqCpuCfg",
    "FtqCtxInfo",
    "FtqMoeClassDesc",
    "FtqReader",
    "FtqSpanInfo",
    "FtqPartShape",
    "FtqBundleInfo",
    "FtqSections",
    "FtqWeightBindDesc",
    "FtqWeightInfo",
    "FtqProjection",
    "FtqMoePartDesc",
    "FtqMoeTableDesc",
    "FtqSlotPartSpan",
    "FtqSlotUpdateReport",
    "FtqMoeTableInfo",
    "FtqActI8Desc",
    "FtqActBlockI8Desc",
    "FtqEpilogue",
    "FtqLinearOp",
    "FtqMoeRoutedOp",
    "FtqMoeGroupedOp",
    "FtqGetRowsOp",
    "FtqDecodeOp",
    "FtqFwht128Op",
    "FtqQuantizeActOp",
    "FtqOpCheckArg",
    "FtqOpRequirements",
    "ThreadPool",
    "Context",
    "Weight",
    "Tensor",
    "FtqBlobWriter",
    "SafetensorsWriter",
    "FtqReader",
    "RawSafetensorsReader",
    "open_reader",
    "open_safetensors_raw",
    "wrap_mxfp4",
    "wrap_nvfp4",
    "wrap_fp8",
    "wrap_mxfp8",
    "version",
    "cpu_features",
    "rate_info",
    "parse_blob_header",
    "blob_size_for_format",
    "inspect_blob",
    "inspect_span",
    "inspect_bundle",
    "fwht128_rows",
    "from_bytes",
    "encode",
    "encode_torch",
    "encode_native_fit",
]


