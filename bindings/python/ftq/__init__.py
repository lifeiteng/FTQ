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
from typing import Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Constants matching include/ftq/ftq.h
# ---------------------------------------------------------------------------

FTQ_ABI_VERSION = 1
FTQ_FORMAT_VERSION = 1
FTQ_TILE_DIM = 16
FTQ_LUT_MAX_ENTRIES = 1024
FTQ_LUT_FIB1024 = 1024
FTQ_LUT_FIB512 = 512

FTQ_OK = 0

FTQ_F_ROT_IN_128 = 1 << 0
FTQ_F_ROT_OUT_128 = 1 << 1
FTQ_F_ROT_BOTH_128 = FTQ_F_ROT_IN_128 | FTQ_F_ROT_OUT_128
FTQ_F_VAR_RATE = 1 << 2
FTQ_F_CUSTOM_LUT = 1 << 3

FTQ_LUT_INT8_1024 = 0
FTQ_LUT_INT8_512 = 1
FTQ_LUT_FP16_1024 = 2
FTQ_LUT_FP16_512 = 3
FTQ_LUT_DEFAULT = 0xFF
FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 = 44  # >= 5.500 bpw defaults to FTQ_LUT_FP16_1024


def default_lut_kind(rate_q3: int) -> int:
    """Return canonical default built-in LUT kind (FP16_1024 at >= 5.5 bpw, else INT8_1024)."""
    return FTQ_LUT_FP16_1024 if int(rate_q3) >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 else FTQ_LUT_INT8_1024


def _infer_custom_lut_kind(custom_lut: np.ndarray) -> int:
    cl_arr = np.asarray(custom_lut)
    if cl_arr.dtype == np.float16:
        return FTQ_LUT_FP16_512 if cl_arr.ndim >= 1 and cl_arr.shape[0] == FTQ_LUT_FIB512 else FTQ_LUT_FP16_1024
    return FTQ_LUT_INT8_512 if cl_arr.ndim >= 1 and cl_arr.shape[0] == FTQ_LUT_FIB512 else FTQ_LUT_INT8_1024

FTQ_LUT_ID_CUSTOM = 0
FTQ_LUT_ID_GAUSS_FIB = 1

FTQ_LUT_VER_CUSTOM = 0
FTQ_LUT_VER_V1 = 1

FTQ_SCALE_FP16 = 0
FTQ_SCALE_FP32 = 1

FTQ_QUALITY_EXACT = 0
FTQ_QUALITY_BALANCED = 1
FTQ_QUALITY_FAST = 2

FTQ_WEIGHT_NONE = 0
FTQ_WEIGHT_DIAG = 1
FTQ_WEIGHT_LDLQ = 2

FTQ_OP_ENCODE = 0
FTQ_OP_DECODE = 1
FTQ_OP_GEMV = 2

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


class FtqError(RuntimeError):
    def __init__(self, code: int, msg: str):
        super().__init__(f"FTQ error {code}: {msg}")
        self.code = code


# ---------------------------------------------------------------------------
# Shared Library Loader
# ---------------------------------------------------------------------------

def _find_library() -> Path:
    for env_key in ("FTQ_LIB_PATH", "FTQ_LIB"):
        env_path = os.environ.get(env_key)
        if env_path:
            p = Path(env_path)
            if not p.is_file():
                raise OSError(
                    f"{env_key}={env_path!r} does not point to an existing FTQ shared library file."
                )
            return p
    sys_name = platform.system()
    lib_name = "libftq.dylib" if sys_name == "Darwin" else ("ftq.dll" if sys_name == "Windows" else "libftq.so")
    here = Path(__file__).resolve()
    candidates = [here.parent / lib_name]
    if len(here.parents) > 3:
        repo_root = here.parents[3]  # bindings/python/ftq/__init__.py -> repo root
        candidates.extend([
            repo_root / "build" / "macos-arm64" / lib_name,
            repo_root / "build" / "linux-x64-cuda" / lib_name,
            repo_root / "build" / "linux-x64" / lib_name,
            repo_root / "build" / "windows-msvc-cuda" / lib_name,
            repo_root / "build" / "windows-msvc-cuda" / "Release" / lib_name,
            repo_root / "build" / "windows-msvc" / lib_name,
            repo_root / "build" / "windows-msvc" / "Release" / lib_name,
            repo_root / "build" / lib_name,
        ])
    if sys_name == "Darwin":
        candidates.extend([
            Path("/usr/local/lib") / lib_name,
            Path("/opt/homebrew/lib") / lib_name,
        ])
    for p in candidates:
        if p.is_file():
            return p
    if sys_name == "Darwin":
        # Avoid bare-filename dlopen on macOS, which searches the current working directory.
        raise OSError(
            f"Could not locate {lib_name}. "
            "Build libftq with CMake (`cmake --preset macos-arm64 && cmake --build build/macos-arm64 -j 4`) "
            "and set FTQ_LIB_PATH=/path/to/libftq.dylib."
        )
    return Path(lib_name)


_LIB: Optional[ctypes.CDLL] = None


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
        lib.ftq_encode_opts_init.argtypes = [ctypes.POINTER(FtqEncodeOpts)]
        lib.ftq_rate_info.argtypes = [ctypes.c_uint16, ctypes.POINTER(FtqRateSpec)]
        lib.ftq_rate_info.restype = ctypes.c_int32

        lib.ftq_encode_sizes.argtypes = [ctypes.POINTER(FtqFormat), ctypes.c_void_p, ctypes.POINTER(FtqBufferSizes)]
        lib.ftq_encode_sizes.restype = ctypes.c_int32

        lib.ftq_builtin_lut_resolve.argtypes = [ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16]
        lib.ftq_builtin_lut_resolve.restype = ctypes.c_void_p
        lib.ftq_lut_byte_size.argtypes = [ctypes.c_uint8]
        lib.ftq_lut_byte_size.restype = ctypes.c_size_t

        lib.ftq_pool_create.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        lib.ftq_pool_create.restype = ctypes.c_int32
        lib.ftq_pool_destroy.argtypes = [ctypes.c_void_p]

        lib.ftq_encode_f32.argtypes = [
            ctypes.POINTER(FtqFormat), ctypes.POINTER(FtqEncodeOpts),
            ctypes.c_void_p, ctypes.c_ssize_t,
            ctypes.POINTER(FtqEncodeOut), ctypes.POINTER(FtqExec),
        ]
        lib.ftq_encode_f32.restype = ctypes.c_int32

        lib.ftq_decode_f32.argtypes = [
            ctypes.POINTER(FtqTensorC), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_uint32, ctypes.POINTER(FtqExec),
        ]
        lib.ftq_decode_f32.restype = ctypes.c_int32

        lib.ftq_gemv_f32.argtypes = [
            ctypes.POINTER(FtqTensorC), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(FtqExec),
        ]
        lib.ftq_gemv_f32.restype = ctypes.c_int32

        lib.ftq_dequant_i8.argtypes = [
            ctypes.POINTER(FtqTensorC), ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(FtqExec),
        ]
        lib.ftq_dequant_i8.restype = ctypes.c_int32

        lib.ftq_tensor_from_sections.argtypes = [
            ctypes.POINTER(FtqFormat), ctypes.POINTER(FtqSectionSpans), ctypes.POINTER(FtqTensorC),
        ]
        lib.ftq_tensor_from_sections.restype = ctypes.c_int32

        lib.ftq_fwht128_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int]

        lib.ftq_blob_parse_header.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(FtqBlobLayout),
        ]
        lib.ftq_blob_parse_header.restype = ctypes.c_int32

        lib.ftq_blob_size.argtypes = [ctypes.POINTER(FtqTensorC), ctypes.POINTER(ctypes.c_uint64)]
        lib.ftq_blob_size.restype = ctypes.c_int32
        lib.ftq_blob_write.argtypes = [ctypes.POINTER(FtqTensorC), ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        lib.ftq_blob_write.restype = ctypes.c_int32
        lib.ftq_blob_read.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(FtqTensorC)]
        lib.ftq_blob_read.restype = ctypes.c_int32

        _LIB = lib
    return _LIB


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


def _tile_rows(fmt: FtqFormat) -> int:
    alignment = 128 if fmt.flags & FTQ_F_ROT_OUT_128 else 16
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


def _normalize_custom_lut_np(custom_lut: np.ndarray, lut_kind: int) -> np.ndarray:
    """Validate and normalize an externally provided [M, 2] custom LUT to canonical raw uint8 bytes."""
    M = FTQ_LUT_FIB1024 if lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_FP16_1024) else FTQ_LUT_FIB512
    arr = np.asarray(custom_lut)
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
        if lut is None and not (fmt.flags & FTQ_F_CUSTOM_LUT):
            lut = _builtin_lut_snapshot(fmt.lut_kind, fmt.lut_id, fmt.lut_version)
        self.lut = lut
        self.signs_in = signs_in
        self.signs_out = signs_out
        self.row_meta = row_meta
        self._owner_blob = _owner_blob
        self._validate_buffers()

    def _snapshot_and_validate(self):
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

        count = _tile_rows(fmt) if fmt.flags & FTQ_F_VAR_RATE else 0
        stride = ctypes.sizeof(FtqRowMeta)
        require("row_meta", row_meta, count * stride, 8)
        rates = None
        if count:
            row_meta = row_meta.copy()
            rates = np.ndarray((count,), dtype=np.uint16, buffer=row_meta,
                               offset=FtqRowMeta.rate_q3.offset, strides=(stride,)).copy()
        sz = FtqBufferSizes()
        _check(_lib().ftq_encode_sizes(ctypes.byref(fmt),
                                       rates.ctypes.data if rates is not None else None,
                                       ctypes.byref(sz)))
        require("payload", payload, sz.payload_bytes, 4)
        require("scales", scales, sz.scales_bytes, 4 if fmt.scale_kind == FTQ_SCALE_FP32 else 2)
        lut_align = 1 if fmt.lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512) else 2
        require("lut", lut, sz.lut_bytes, lut_align)
        require("signs_in", signs_in, sz.signs_in_bytes)
        require("signs_out", signs_out, sz.signs_out_bytes)

        tv = FtqTensorC(
            fmt=fmt,
            payload=payload.ctypes.data,
            payload_bytes=payload.nbytes,
            scales=scales.ctypes.data,
            scales_bytes=scales.nbytes,
            lut=lut.ctypes.data,
            signs_in=signs_in.ctypes.data if signs_in is not None else None,
            signs_out=signs_out.ctypes.data if signs_out is not None else None,
            row_meta=row_meta.ctypes.data if row_meta is not None else None,
        )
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
        rmult = 128 if (self.fmt.flags & FTQ_F_ROT_OUT_128) else 16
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
        tv, pinned = self._snapshot_and_validate()
        if padded and not keep_rotated:
            raise ValueError("padded=True requires keep_rotated=True")
        if padded:
            rmult = 128 if (tv.fmt.flags & FTQ_F_ROT_OUT_128) else 16
            cmult = 128 if (tv.fmt.flags & FTQ_F_ROT_IN_128) else 16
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
        with pool._use() if pool is not None else nullcontext() as ex:
            _check(
                _lib().ftq_decode_f32(
                    ctypes.byref(tv), 0, 0, out.ctypes.data, out.strides[0], flags,
                    ctypes.byref(ex) if ex is not None else None,
                )
            )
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
        tv, pinned = self._snapshot_and_validate()
        if padded:
            rmult = 128 if (tv.fmt.flags & FTQ_F_ROT_OUT_128) else 16
            cmult = 128 if (tv.fmt.flags & FTQ_F_ROT_IN_128) else 16
            rows = ((int(tv.fmt.rows) + rmult - 1) // rmult) * rmult
            cols = ((int(tv.fmt.cols) + cmult - 1) // cmult) * cmult
            dq_flags = FTQ_DECODE_PADDED
        else:
            rows, cols = int(tv.fmt.rows), int(tv.fmt.cols)
            dq_flags = FTQ_DECODE_DEFAULT
        q8 = np.empty((rows, cols), dtype=np.int8)
        scales = np.empty((rows,), dtype=np.float32)
        with pool._use() if pool is not None else nullcontext() as ex:
            _check(
                _lib().ftq_dequant_i8(
                    ctypes.byref(tv), 0, 0, q8.ctypes.data, q8.strides[0], scales.ctypes.data,
                    dq_flags, ctypes.byref(ex) if ex is not None else None,
                )
            )
        _ = pinned
        return q8, scales

    def gemv(
        self,
        x: np.ndarray,
        out: Optional[np.ndarray] = None,
        pool: Optional[ThreadPool] = None,
    ) -> np.ndarray:
        tv, pinned = self._snapshot_and_validate()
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
        with pool._use() if pool is not None else nullcontext() as ex:
            _check(
                _lib().ftq_gemv_f32(
                    ctypes.byref(tv), x.ctypes.data, out.ctypes.data,
                    ctypes.byref(ex) if ex is not None else None,
                )
            )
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
        if layout.flags & FTQ_F_VAR_RATE:
            layout.rate_q3 = 8
        _check(_lib().ftq_encode_sizes(ctypes.byref(layout), None, ctypes.byref(sz)))
        lut_arr = (
            _slice(tv.lut, sz.lut_bytes)
            if (tv.fmt.flags & FTQ_F_CUSTOM_LUT)
            else _builtin_lut_snapshot(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version)
        )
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
    hadamard: bool = True,
    rot_in: Optional[bool] = None,
    rot_out: Optional[bool] = None,
    lut_kind: Optional[int] = None,
    scale_kind: int = FTQ_SCALE_FP16,
    custom_lut: Union[bool, np.ndarray] = False,
    row_rates_q3: Optional[Sequence[int]] = None,
    row_bpws: Optional[Sequence[float]] = None,
) -> int:
    """Compute exact `.ftq` serialized blob byte length via C `ftq_encode_sizes`.

    Pass ``custom_lut=<ndarray>`` (or explicit ``lut_kind=...``) to match ``encode()``'s exact
    section sizing; ``custom_lut=True`` without ``lut_kind`` uses ``default_lut_kind(rate_q3)``.
    """
    if int(rows) < 1 or int(cols) < 1:
        raise ValueError("rows and cols must be positive integers")
    if row_bpws is not None and row_rates_q3 is not None:
        raise ValueError("supply only one of row_bpws and row_rates_q3")
    rq = 16 if (bpw is None and rate_q3 is None) else _rate_q3(bpw, rate_q3)
    is_custom_arr = not isinstance(custom_lut, bool) and custom_lut is not None
    has_custom_lut = is_custom_arr or bool(custom_lut)
    fmt = FtqFormat()
    _lib().ftq_format_init(ctypes.byref(fmt), int(rows), int(cols), rq)
    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        fmt.lut_kind = _infer_custom_lut_kind(np.asarray(custom_lut)) if is_custom_arr else default_lut_kind(rq)
    else:
        fmt.lut_kind = int(lut_kind)
    fmt.scale_kind = int(scale_kind)
    use_rot_in = hadamard if rot_in is None else bool(rot_in)
    use_rot_out = hadamard if rot_out is None else bool(rot_out)
    if use_rot_in:
        fmt.flags |= FTQ_F_ROT_IN_128
    if use_rot_out:
        fmt.flags |= FTQ_F_ROT_OUT_128
    row_rates = row_bpws if row_bpws is not None else row_rates_q3
    if row_rates is not None:
        fmt.flags |= FTQ_F_VAR_RATE
    if has_custom_lut:
        fmt.flags |= FTQ_F_CUSTOM_LUT
        fmt.lut_id = FTQ_LUT_ID_CUSTOM
        fmt.lut_version = FTQ_LUT_VER_CUSTOM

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


def encode(
    weights: np.ndarray,
    bpw: Optional[float] = None,
    *,
    rate_q3: Optional[int] = None,
    row_rates_q3: Optional[Sequence[int]] = None,
    hadamard: bool = True,
    quality: int = FTQ_QUALITY_EXACT,
    lut_kind: Optional[int] = None,
    scale_kind: int = FTQ_SCALE_FP16,
    fit_custom_lut: bool = False,
    custom_lut: Optional[np.ndarray] = None,
    importance: Optional[np.ndarray] = None,
    row_bpws: Optional[Sequence[float]] = None,
    pool: Optional[ThreadPool] = None,
    sign_seed: int = 0x243F6A8885A308D3,
) -> Tensor:
    if fit_custom_lut and custom_lut is not None:
        raise ValueError("fit_custom_lut=True and custom_lut=... are mutually exclusive")
    w = np.ascontiguousarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("weights must be a 2D float32 array")
    rows, cols = w.shape
    rate_q3 = 16 if bpw is None and rate_q3 is None else _rate_q3(bpw, rate_q3)
    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        resolved_lut = _infer_custom_lut_kind(custom_lut) if custom_lut is not None else default_lut_kind(rate_q3)
    else:
        resolved_lut = int(lut_kind)

    fmt = FtqFormat()
    _lib().ftq_format_init(ctypes.byref(fmt), rows, cols, rate_q3)
    fmt.lut_kind = resolved_lut
    fmt.scale_kind = int(scale_kind)
    if hadamard:
        fmt.flags |= FTQ_F_ROT_BOTH_128
    if row_bpws is not None and row_rates_q3 is not None:
        raise ValueError("supply only one of row_bpws and row_rates_q3")
    row_rates = row_bpws if row_bpws is not None else row_rates_q3
    if row_rates is not None:
        fmt.flags |= FTQ_F_VAR_RATE
    use_custom_lut = fit_custom_lut or (custom_lut is not None)
    if use_custom_lut:
        fmt.flags |= FTQ_F_CUSTOM_LUT
        fmt.lut_id = FTQ_LUT_ID_CUSTOM
        fmt.lut_version = FTQ_LUT_VER_CUSTOM

    opts = FtqEncodeOpts()
    _lib().ftq_encode_opts_init(ctypes.byref(opts))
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


def encode_torch(*args, **kwargs) -> Tensor:
    """Lazy wrapper around `ftq.torch_encode.encode_torch` (PyTorch + Triton/MPS GPU encoder)."""
    from .torch_encode import encode_torch as _encode_torch

    return _encode_torch(*args, **kwargs)


from .io import (  # noqa: E402
    FTQ_SAFETENSORS_SCHEMA_VERSION,
    FtqBlobWriter,
    FtqReader,
    SafetensorsWriter,
    open_reader,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FTQ_ABI_VERSION",
    "FTQ_FORMAT_VERSION",
    "FTQ_TILE_DIM",
    "FTQ_LUT_MAX_ENTRIES",
    "FTQ_LUT_FIB1024",
    "FTQ_LUT_FIB512",
    "FTQ_OK",
    "FTQ_LUT_INT8_1024",
    "FTQ_LUT_INT8_512",
    "FTQ_LUT_FP16_1024",
    "FTQ_LUT_FP16_512",
    "FTQ_LUT_DEFAULT",
    "FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3",
    "default_lut_kind",
    "FTQ_LUT_ID_CUSTOM",
    "FTQ_LUT_ID_GAUSS_FIB",
    "FTQ_LUT_VER_CUSTOM",
    "FTQ_LUT_VER_V1",
    "FTQ_SCALE_FP16",
    "FTQ_SCALE_FP32",
    "FTQ_F_ROT_IN_128",
    "FTQ_F_ROT_OUT_128",
    "FTQ_F_ROT_BOTH_128",
    "FTQ_F_CUSTOM_LUT",
    "FTQ_F_VAR_RATE",
    "FTQ_QUALITY_FAST",
    "FTQ_QUALITY_BALANCED",
    "FTQ_QUALITY_EXACT",
    "FTQ_WEIGHT_NONE",
    "FTQ_WEIGHT_DIAG",
    "FTQ_WEIGHT_LDLQ",
    "FTQ_OP_ENCODE",
    "FTQ_OP_DECODE",
    "FTQ_OP_GEMV",
    "FTQ_DECODE_DEFAULT",
    "FTQ_DECODE_KEEP_ROTATED",
    "FTQ_DECODE_PADDED",
    "FTQ_SAFETENSORS_SCHEMA_VERSION",
    "FtqError",
    "FtqFormat",
    "FtqBlobLayout",
    "FtqRateSpec",
    "FtqRowMeta",
    "FtqSectionSpans",
    "FtqTensorC",
    "ThreadPool",
    "Tensor",
    "FtqBlobWriter",
    "SafetensorsWriter",
    "FtqReader",
    "open_reader",
    "version",
    "cpu_features",
    "rate_info",
    "parse_blob_header",
    "blob_size_for_format",
    "fwht128_rows",
    "from_bytes",
    "encode",
    "encode_torch",
]


