# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""
FTQ — Multi-Writer (`.ftq` Blob & HuggingFace Safetensors v1) + Unified Reader

Provides clean model-level serialization for inference engines:
  - `FtqBlobWriter`: writes self-contained `.ftq` single-tensor blobs (CRC32-protected).
  - `SafetensorsWriter`: writes standard HuggingFace Safetensors v1 files with the
    FTQ schema (`__metadata__["ftq.schema"] = "1"`, `__metadata__["ftq.manifest"]` JSON,
    and canonical sub-tensors `<name>.ftq.{payload,scales,lut?,signs_in?,signs_out?,row_meta?}`).
  - `FtqReader` / `open_reader(path)`: unified zero-copy mmap reader transparently opening
    either `.ftq` files or FTQ `.safetensors` files and returning validated `ftq.Tensor` objects
    bound through C `ftq_tensor_from_sections()`.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import (
    FTQ_FLAG_CUSTOM_LUT,
    FTQ_FLAG_PASSTHROUGH,
    FTQ_FLAG_ROT_IN_128,
    FTQ_FLAG_ROT_OUT_128,
    FTQ_FLAG_ROW_TILE,
    FTQ_FLAG_VAR_RATE,
    FTQ_FORMAT_VERSION,
    FTQ_LUT_E2M1_1024,
    FTQ_LUT_FIB1024,
    FTQ_LUT_FP16_512,
    FTQ_LUT_FP16_1024,
    FTQ_LUT_INT8_512,
    FTQ_LUT_INT8_1024,
    FTQ_PT_E2M1_MXFP4,
    FTQ_PT_E2M1_NVFP4_DIV,
    FTQ_PT_E2M1_NVFP4_MUL,
    FTQ_PT_E4M3_FP8,
    FTQ_SCALE_E8M0,
    FTQ_SCALE_FP8_E4M3,
    FTQ_SCALE_FP16,
    FTQ_SCALE_FP32,
    FtqFormat,
    FtqRowMeta,
    FtqSectionSpans,
    FtqTensorC,
    Tensor,
    _builtin_lut_snapshot,
    _check,
    _is_passthrough,
    _lib,
    _pt_effective_block_size,
    _scale_elem_bytes,
    _tile_rows,
    rate_info,
)

FTQ_SAFETENSORS_SCHEMA_VERSION = "1"
FTQ_SAFETENSORS_HEADER_ALIGNMENT = 16384

_MAX_ST_HEADER_BYTES = 100 * 1024 * 1024
_ST_DTYPE_SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
_DTYPE_TO_NP = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "F8_E5M2": np.dtype("<u1"),
    "F8_E4M3": np.dtype("<u1"),
    "F8_E8M0": np.dtype("<u1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "F32": np.dtype("<f4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "F64": np.dtype("<f8"),
}
_NP_TO_ST_DTYPE = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.float64): "F64",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint8): "U8",
    np.dtype(np.int16): "I16",
    np.dtype(np.uint16): "U16",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint32): "U32",
    np.dtype(np.int64): "I64",
    np.dtype(np.uint64): "U64",
}


def _f32_to_u32_bits(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _u32_bits_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0])


class FtqBlobWriter:
    """Writer for native single-tensor `.ftq` files (64B header + CRC32 + 16B aligned sections)."""

    @staticmethod
    def write(path: Union[str, os.PathLike], tensor: Tensor) -> int:
        blob = tensor.to_bytes()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
        return len(blob)


class SafetensorsWriter:
    """Zero-dependency HuggingFace Safetensors v1 writer implementing the FTQ v1 model schema.

    Compatible with vLLM, SGLang, MLX, Candle/mistral.rs, HuggingFace Hub, and `FtqReader`.
    """

    def __init__(self) -> None:
        self._entries: Dict[str, Tuple[Tensor, Optional[dict], Optional[str], Optional[str], Optional[str]]] = {}
        self._raw_entries: Dict[str, Tuple[str, List[int], bytes]] = {}
        self._shared_signs: Dict[str, Tuple[str, bytes]] = {}
        self._phys_keys: set[str] = set()

    def add_tensor(
        self,
        name: str,
        tensor: Tensor,
        *,
        shard: Optional[dict] = None,
        shared_signs_in: Optional[str] = None,
        shared_signs_out: Optional[str] = None,
        rotation_group: Optional[str] = None,
    ) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("tensor name must be a non-empty string")
        if name in self._entries:
            raise ValueError(f"duplicate tensor name: {name!r}")
        # Validate via C before accepting
        tv, _ = tensor._snapshot_and_validate()
        fmt = tv.fmt
        flags = int(fmt.flags)

        def _exact_sign_bytes(arr: Optional[np.ndarray], count: int) -> bytes:
            raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            need = count // 8
            if raw.nbytes < need:
                raise ValueError(f"signs buffer too small: have {raw.nbytes} B, need {need} B")
            return raw[:need].tobytes()

        if shared_signs_in is not None:
            if not isinstance(shared_signs_in, str) or not shared_signs_in or shared_signs_in == "__metadata__":
                raise ValueError(f"invalid shared_signs_in key: {shared_signs_in!r}")
            if not (flags & FTQ_FLAG_ROT_IN_128) or tensor.signs_in is None:
                raise ValueError(f"shared_signs_in requires FTQ_FLAG_ROT_IN_128 for {name!r}")
            pc = ((int(fmt.cols) + 127) // 128) * 128
            sin_bytes = _exact_sign_bytes(tensor.signs_in, pc)
            if shared_signs_in in self._shared_signs:
                kind, prev = self._shared_signs[shared_signs_in]
                if kind != "in":
                    raise ValueError(f"shared key {shared_signs_in!r} already used as signs_out")
                if prev != sin_bytes:
                    raise ValueError(f"shared_signs_in key {shared_signs_in!r} bytes differ from earlier tensor")
            elif shared_signs_in in self._phys_keys:
                raise ValueError(f"physical safetensors key collision: {shared_signs_in!r}")

        if shared_signs_out is not None:
            if not isinstance(shared_signs_out, str) or not shared_signs_out or shared_signs_out == "__metadata__":
                raise ValueError(f"invalid shared_signs_out key: {shared_signs_out!r}")
            if not (flags & FTQ_FLAG_ROT_OUT_128) or tensor.signs_out is None:
                raise ValueError(f"shared_signs_out requires FTQ_FLAG_ROT_OUT_128 for {name!r}")
            pr = ((int(fmt.rows) + 127) // 128) * 128
            sout_bytes = _exact_sign_bytes(tensor.signs_out, pr)
            if shared_signs_out == shared_signs_in:
                raise ValueError(f"shared_signs_in and shared_signs_out cannot share key {shared_signs_in!r}")
            if shared_signs_out in self._shared_signs:
                kind, prev = self._shared_signs[shared_signs_out]
                if kind != "out":
                    raise ValueError(f"shared key {shared_signs_out!r} already used as signs_in")
                if prev != sout_bytes:
                    raise ValueError(f"shared_signs_out key {shared_signs_out!r} bytes differ from earlier tensor")
            elif shared_signs_out in self._phys_keys:
                raise ValueError(f"physical safetensors key collision: {shared_signs_out!r}")

        is_pt = _is_passthrough(fmt)
        if not is_pt and (flags & FTQ_FLAG_CUSTOM_LUT) and int(fmt.lut_kind) == FTQ_LUT_E2M1_1024:
            lut_raw = np.ascontiguousarray(tensor.lut).view(np.uint8).reshape(-1)[:FTQ_LUT_FIB1024]
            if bool((lut_raw & np.uint8(0x88)).any()):
                raise ValueError(f"corrupt custom E2M1 LUT for {name!r}: sign bits 0x88 must be zero")
        local_suffixes = ["payload", "scales"] if is_pt else ["payload", "scales", "lut", "row_meta"]
        if not is_pt:
            if shared_signs_in is None:
                local_suffixes.append("signs_in")
            if shared_signs_out is None:
                local_suffixes.append("signs_out")
        for suffix in local_suffixes:
            k = f"{name}.ftq.{suffix}"
            if k in self._phys_keys or k == shared_signs_in or k == shared_signs_out:
                raise ValueError(f"physical safetensors key collision: {k!r}")

        for suffix in local_suffixes:
            self._phys_keys.add(f"{name}.ftq.{suffix}")
        if shared_signs_in is not None and shared_signs_in not in self._shared_signs:
            pc = ((int(fmt.cols) + 127) // 128) * 128
            self._shared_signs[shared_signs_in] = ("in", _exact_sign_bytes(tensor.signs_in, pc))
            self._phys_keys.add(shared_signs_in)
        if shared_signs_out is not None and shared_signs_out not in self._shared_signs:
            pr = ((int(fmt.rows) + 127) // 128) * 128
            self._shared_signs[shared_signs_out] = ("out", _exact_sign_bytes(tensor.signs_out, pr))
            self._phys_keys.add(shared_signs_out)
        self._entries[name] = (tensor, shard, shared_signs_in, shared_signs_out, rotation_group)

    def add_raw_tensor(
        self,
        name: str,
        array: np.ndarray,
        *,
        dtype_override: Optional[str] = None,
    ) -> None:
        """Add an unquantized / auxiliary tensor directly to the Safetensors file."""
        if not name or not isinstance(name, str) or name == "__metadata__":
            raise ValueError(f"invalid raw tensor name: {name!r}")
        if name in self._phys_keys:
            raise ValueError(f"physical safetensors key collision: {name!r}")
        arr = np.asarray(array)
        if dtype_override is not None:
            if dtype_override not in _DTYPE_TO_NP:
                raise ValueError(f"unsupported dtype_override: {dtype_override!r}")
            expected_np = _DTYPE_TO_NP[dtype_override]
            if arr.dtype.itemsize != expected_np.itemsize:
                raise ValueError(
                    f"array itemsize {arr.dtype.itemsize} incompatible with {dtype_override}"
                )
            st_dtype = dtype_override
            raw = arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        else:
            dt = np.dtype(arr.dtype)
            if dt.newbyteorder("=") not in _NP_TO_ST_DTYPE:
                raise ValueError(f"unsupported numpy dtype for safetensors: {arr.dtype!r}")
            st_dtype = _NP_TO_ST_DTYPE[dt.newbyteorder("=")]
            raw = arr.astype(_DTYPE_TO_NP[st_dtype], copy=False).tobytes()
        self._phys_keys.add(name)
        self._raw_entries[name] = (st_dtype, list(arr.shape), raw)

    def write(
        self,
        path: Union[str, os.PathLike],
        *,
        extra_metadata: Optional[Dict[str, str]] = None,
        header_align: int = FTQ_SAFETENSORS_HEADER_ALIGNMENT,
    ) -> int:
        if (
            isinstance(header_align, bool)
            or not isinstance(header_align, int)
            or header_align < 16
            or header_align > (1 << 20)
            or (header_align & (header_align - 1)) != 0
        ):
            raise ValueError(
                f"header_align must be a power-of-two integer in [16, 1048576], got {header_align!r}"
            )
        header: Dict[str, object] = {}
        manifest: Dict[str, dict] = {}
        pending_chunks: List[Tuple[int, int, int, str, str, List[int], bytes]] = []
        seq = 0

        def queue_chunk(key: str, dtype_str: str, shape: List[int], raw_bytes: bytes, req_align: int) -> None:
            nonlocal seq
            # Sort strictly by required alignment descending (8 -> 4 -> 2 -> 1), then
            # prefer lengths divisible by req_align so subsequent items in the bucket stay aligned.
            align_rank = {8: 0, 4: 1, 2: 2}.get(int(req_align), 3)
            mod_rank = 0 if (req_align <= 1 or (len(raw_bytes) % req_align) == 0) else 1
            pending_chunks.append((align_rank, mod_rank, seq, key, dtype_str, shape, raw_bytes))
            seq += 1

        def raw_exact_bytes(arr: np.ndarray, nbytes: int) -> bytes:
            raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            if raw.nbytes < nbytes:
                raise ValueError(f"section buffer too small: have {raw.nbytes} B, need {nbytes} B")
            return raw[:nbytes].tobytes()

        emitted_shared: set[str] = set()

        for name, (t, shard, shared_sin, shared_sout, rot_group) in self._entries.items():
            # Re-validate live tensor right before serializing and compute exact C section byte lengths.
            tv, _ = t._snapshot_and_validate()
            fmt = tv.fmt
            flags = int(fmt.flags)
            comps: Dict[str, str] = {}

            if _is_passthrough(fmt):
                rows, cols = int(fmt.rows), int(fmt.cols)
                pt_kind = int(fmt.lut_kind)
                sk = int(fmt.scale_kind)
                eff_br, eff_bc = _pt_effective_block_size(fmt)
                sr = (rows + eff_br - 1) // eff_br
                sc = (cols + eff_bc - 1) // eff_bc

                k_pl = f"{name}.ftq.payload"
                if pt_kind == FTQ_PT_E4M3_FP8:
                    pl_shape = [rows, cols]
                    pl_dtype = "F8_E4M3"
                    pl_nbytes = rows * cols
                else:
                    pl_shape = [rows, cols // 2]
                    pl_dtype = "U8"
                    pl_nbytes = rows * (cols // 2)
                pl_bytes = raw_exact_bytes(t.payload, pl_nbytes)
                queue_chunk(k_pl, pl_dtype, pl_shape, pl_bytes, req_align=1)
                comps["payload"] = k_pl

                k_sc = f"{name}.ftq.scales"
                sc_elem = _scale_elem_bytes(sk)
                if sc_elem == 0:
                    raise ValueError(f"unsupported pass-through scale_kind={sk} for {name!r}")
                sc_bytes = raw_exact_bytes(t.scales, sr * sc * sc_elem)
                if sk == FTQ_SCALE_E8M0:
                    sc_dtype = "U8"
                elif sk == FTQ_SCALE_FP8_E4M3:
                    sc_dtype = "F8_E4M3"
                elif sk == FTQ_SCALE_FP32:
                    sc_dtype = "F32"
                else:
                    sc_dtype = "F16"
                queue_chunk(k_sc, sc_dtype, [sr, sc], sc_bytes, req_align=sc_elem)
                comps["scales"] = k_sc
            else:
                is_row_tile = bool(flags & FTQ_FLAG_ROW_TILE)
                rmult = 1 if is_row_tile else (128 if (flags & FTQ_FLAG_ROT_OUT_128) else 16)
                cmult = 128 if (is_row_tile or (flags & FTQ_FLAG_ROT_IN_128)) else 16
                pr = ((int(fmt.rows) + rmult - 1) // rmult) * rmult
                pc = ((int(fmt.cols) + cmult - 1) // cmult) * cmult
                nr = pr if is_row_tile else (pr // 16)
                tpr = pc // (128 if is_row_tile else 16)

                if is_row_tile:
                    rm_raw = None
                    exact_pl_bytes = nr * tpr * 2 * int(fmt.rate_q3)
                elif flags & FTQ_FLAG_VAR_RATE:
                    rm_raw = raw_exact_bytes(t.row_meta, nr * ctypes.sizeof(FtqRowMeta))
                    rm_arr = (FtqRowMeta * nr).from_buffer_copy(rm_raw)
                    exact_pl_bytes = 0
                    for ri in range(nr):
                        exact_pl_bytes += tpr * int(rate_info(rate_q3=int(rm_arr[ri].rate_q3)).tile_bytes)
                else:
                    rm_raw = None
                    exact_pl_bytes = nr * tpr * int(rate_info(rate_q3=int(fmt.rate_q3)).tile_bytes)

                k_pl = f"{name}.ftq.payload"
                pl_bytes = raw_exact_bytes(t.payload, exact_pl_bytes)
                queue_chunk(k_pl, "U8", [exact_pl_bytes], pl_bytes, req_align=4)
                comps["payload"] = k_pl

                k_sc = f"{name}.ftq.scales"
                if int(fmt.scale_kind) == FTQ_SCALE_FP32:
                    sc_bytes = raw_exact_bytes(t.scales, pr * 4)
                    queue_chunk(k_sc, "F32", [pr], sc_bytes, req_align=4)
                else:
                    sc_bytes = raw_exact_bytes(t.scales, pr * 2)
                    queue_chunk(k_sc, "F16", [pr], sc_bytes, req_align=2)
                comps["scales"] = k_sc

                if flags & FTQ_FLAG_CUSTOM_LUT:
                    k_lut = f"{name}.ftq.lut"
                    lk = int(fmt.lut_kind)
                    if lk == FTQ_LUT_E2M1_1024:
                        lut_bytes = raw_exact_bytes(t.lut, FTQ_LUT_FIB1024)
                        if bool((np.frombuffer(lut_bytes, dtype=np.uint8) & np.uint8(0x88)).any()):
                            raise ValueError(
                                f"corrupt custom E2M1 LUT for {name!r}: sign bits 0x88 must be zero"
                            )
                        queue_chunk(k_lut, "U8", [FTQ_LUT_FIB1024], lut_bytes, req_align=1)
                    elif lk in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512):
                        M = 1024 if lk == FTQ_LUT_INT8_1024 else 512
                        lut_bytes = raw_exact_bytes(t.lut, M * 2)
                        queue_chunk(k_lut, "I8", [M, 2], lut_bytes, req_align=1)
                    elif lk in (FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512):
                        M = 1024 if lk == FTQ_LUT_FP16_1024 else 512
                        lut_bytes = raw_exact_bytes(t.lut, M * 4)
                        queue_chunk(k_lut, "F16", [M, 2], lut_bytes, req_align=2)
                    else:
                        raise ValueError(f"unsupported custom lut_kind={lk} for {name!r}")
                    comps["lut"] = k_lut

                if flags & FTQ_FLAG_ROT_IN_128:
                    k_sin = shared_sin if shared_sin is not None else f"{name}.ftq.signs_in"
                    sin_bytes = raw_exact_bytes(t.signs_in, pc // 8)
                    if shared_sin is None:
                        queue_chunk(k_sin, "U8", [pc // 8], sin_bytes, req_align=1)
                    else:
                        if sin_bytes != self._shared_signs[shared_sin][1]:
                            raise ValueError(f"shared_signs_in buffer for {name!r} mutated after add_tensor()")
                        if shared_sin not in emitted_shared:
                            queue_chunk(k_sin, "U8", [pc // 8], sin_bytes, req_align=1)
                            emitted_shared.add(shared_sin)
                    comps["signs_in"] = k_sin

                if flags & FTQ_FLAG_ROT_OUT_128:
                    k_sout = shared_sout if shared_sout is not None else f"{name}.ftq.signs_out"
                    sout_bytes = raw_exact_bytes(t.signs_out, pr // 8)
                    if shared_sout is None:
                        queue_chunk(k_sout, "U8", [pr // 8], sout_bytes, req_align=1)
                    else:
                        if sout_bytes != self._shared_signs[shared_sout][1]:
                            raise ValueError(f"shared_signs_out buffer for {name!r} mutated after add_tensor()")
                        if shared_sout not in emitted_shared:
                            queue_chunk(k_sout, "U8", [pr // 8], sout_bytes, req_align=1)
                            emitted_shared.add(shared_sout)
                    comps["signs_out"] = k_sout

                if flags & FTQ_FLAG_VAR_RATE:
                    k_rm = f"{name}.ftq.row_meta"
                    assert rm_raw is not None
                    queue_chunk(k_rm, "U8", [nr, ctypes.sizeof(FtqRowMeta)], rm_raw, req_align=8)
                    comps["row_meta"] = k_rm

            entry_meta: dict = {
                "format_version": FTQ_FORMAT_VERSION,
                "logical_shape": [int(fmt.rows), int(fmt.cols)],
                "flags": flags,
                "rate_q3": int(fmt.rate_q3),
                "scale_kind": int(fmt.scale_kind),
                "lut_kind": int(fmt.lut_kind),
                "lut_id": int(fmt.lut_id),
                "lut_version": int(fmt.lut_version),
                "fine_delta_bits": _f32_to_u32_bits(fmt.fine_delta),
                "components": comps,
            }
            if shared_sin is not None:
                entry_meta["signs_in_key"] = shared_sin
            if shared_sout is not None:
                entry_meta["signs_out_key"] = shared_sout
            if rot_group is not None:
                entry_meta["rotation_group"] = str(rot_group)
            if shard is not None:
                entry_meta["shard"] = shard
            manifest[name] = entry_meta

        for raw_name, (st_dtype, raw_shape, raw_bytes) in self._raw_entries.items():
            raw_align = _ST_DTYPE_SIZES[st_dtype]
            queue_chunk(raw_name, st_dtype, raw_shape, raw_bytes, req_align=raw_align)

        # Schedule strictly contiguous data_offsets while honoring required alignment
        # (8 -> 4 -> 2 -> 1), inserting compatible 2B/1B chunks as zero-gap spacers
        # after any odd-length 4B chunk (e.g. ROW_TILE payloads) so later 4B/8B chunks
        # remain naturally aligned.
        buckets_aligned: Dict[int, List[tuple]] = {8: [], 4: [], 2: [], 1: []}
        buckets_unaligned: Dict[int, List[tuple]] = {8: [], 4: [], 2: [], 1: []}
        for item in pending_chunks:
            align_rank, mod_rank = item[0], item[1]
            req = {0: 8, 1: 4, 2: 2}.get(align_rank, 1)
            if mod_rank == 0:
                buckets_aligned[req].append(item)
            else:
                buckets_unaligned[req].append(item)

        def _pop_exact_spacer(req_align: int, cur_off: int, allowed_reqs: Tuple[int, ...]) -> Optional[tuple]:
            for sr in allowed_reqs:
                if sr > 1 and (cur_off % sr) != 0:
                    continue
                for pool in (buckets_aligned[sr], buckets_unaligned[sr]):
                    for idx, cand in enumerate(pool):
                        if (cur_off + len(cand[6])) % req_align == 0:
                            return pool.pop(idx)
            return None

        def _pop_any_spacer(cur_off: int, allowed_reqs: Tuple[int, ...]) -> Optional[tuple]:
            for sr in allowed_reqs:
                if sr > 1 and (cur_off % sr) != 0:
                    continue
                for pool in (buckets_aligned[sr], buckets_unaligned[sr]):
                    if pool:
                        return pool.pop(0)
            return None

        scheduled: List[tuple] = []
        cursor = 0
        pad_idx = 0

        def _emit(item: tuple) -> None:
            nonlocal cursor
            scheduled.append(item)
            cursor += len(item[6])

        def _emit_pad_to(req_align: int) -> None:
            nonlocal pad_idx
            rem = cursor % req_align
            if rem == 0:
                return
            pad_bytes = req_align - rem
            while True:
                pad_key = f"__ftq_align_pad_{pad_idx}__"
                pad_idx += 1
                if pad_key not in self._phys_keys:
                    break
            _emit((3, 0, -1, pad_key, "U8", [pad_bytes], b"\x00" * pad_bytes))

        # 1. Drain 8B-aligned-length chunks first, then any unusual unaligned 8B chunks.
        while buckets_aligned[8]:
            _emit(buckets_aligned[8].pop(0))
        while buckets_unaligned[8]:
            if (cursor % 8) != 0:
                sp = _pop_exact_spacer(8, cursor, (4, 2, 1)) or _pop_any_spacer(cursor, (4, 2, 1))
                if sp is not None:
                    _emit(sp)
                    continue
                _emit_pad_to(8)
            _emit(buckets_unaligned[8].pop(0))

        # 2. Drain 4B-aligned-length chunks while cursor % 4 == 0.
        while buckets_aligned[4]:
            if (cursor % 4) != 0:
                sp = _pop_exact_spacer(4, cursor, (2, 1)) or _pop_any_spacer(cursor, (2, 1))
                if sp is not None:
                    _emit(sp)
                    continue
                _emit_pad_to(4)
            _emit(buckets_aligned[4].pop(0))

        # 3. Drain non-4B-multiple 4B chunks, using 2B/1B chunks (or explicit zero-byte pad) to realign.
        while buckets_unaligned[4]:
            if (cursor % 4) != 0:
                sp = _pop_exact_spacer(4, cursor, (2, 1)) or _pop_any_spacer(cursor, (2, 1))
                if sp is not None:
                    _emit(sp)
                    continue
                _emit_pad_to(4)
            _emit(buckets_unaligned[4].pop(0))

        # 4. Drain remaining 2B chunks, realigning with 1B spacers (or explicit zero-byte pad) if needed.
        for pool in (buckets_aligned[2], buckets_unaligned[2]):
            while pool:
                if (cursor % 2) != 0:
                    sp = _pop_exact_spacer(2, cursor, (1,)) or _pop_any_spacer(cursor, (1,))
                    if sp is not None:
                        _emit(sp)
                        continue
                    _emit_pad_to(2)
                _emit(pool.pop(0))

        # 5. Drain remaining 1B chunks in insertion order.
        for item in buckets_aligned[1]:
            _emit(item)
        for item in buckets_unaligned[1]:
            _emit(item)

        chunks: List[bytes] = []
        offset = 0
        for _, _, _, key, dtype_str, shape, raw_bytes in scheduled:
            start = offset
            end = start + len(raw_bytes)
            chunks.append(raw_bytes)
            offset = end
            header[key] = {
                "dtype": dtype_str,
                "shape": shape,
                "data_offsets": [start, end],
            }

        meta: Dict[str, str] = {}
        if extra_metadata:
            for k, v in extra_metadata.items():
                meta[str(k)] = str(v)
        meta["ftq.schema"] = FTQ_SAFETENSORS_SCHEMA_VERSION
        meta["ftq.manifest"] = json.dumps(manifest, separators=(",", ":"), sort_keys=True)
        header["__metadata__"] = meta

        # Pad JSON header with ASCII spaces (0x20) so the data section starts on a page/SIMD-aligned
        # file offset (default 16 KiB = 16,384 B; zero trailing file padding).
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        hdr_pad = (-(8 + len(hdr_bytes))) & (header_align - 1)
        if hdr_pad:
            hdr_bytes += b" " * hdr_pad

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for c in chunks:
                f.write(c)
            return f.tell()


class _MmapOwner:
    """Keeps the mmap alive for as long as any zero-copy Tensor view references it."""

    def __init__(self, path: Path) -> None:
        with open(path, "rb") as fp:
            self._mm: Optional[mmap.mmap] = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)

    def try_close(self) -> bool:
        """Close the mmap immediately if no exported buffer views remain; otherwise defer until GC."""
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                return False
            self._mm = None
        return True

    def __del__(self) -> None:
        try:
            self.try_close()
        except Exception:
            pass


class FtqReader:
    """Unified zero-copy mmap reader supporting both native `.ftq` blobs and FTQ `.safetensors` files."""

    def __init__(self, path: Union[str, os.PathLike]) -> None:
        self.path = Path(path)
        self._owner: Optional[_MmapOwner] = _MmapOwner(self.path)
        self._view: Optional[np.ndarray] = np.frombuffer(self._owner._mm, dtype=np.uint8)
        self._kind: str = ""
        self._manifest: Dict[str, dict] = {}
        self._st_header: Dict[str, dict] = {}
        self._data_base: int = 0

        try:
            raw = self._view
            assert raw is not None
            if raw.nbytes >= 4 and bytes(raw[:4]) == b"FTQ1":
                self._kind = "ftq"
                self._names = [self.path.stem]
            else:
                self._parse_safetensors(raw)
        except Exception:
            self.close()
            raise

    _MAX_ST_HEADER_BYTES = _MAX_ST_HEADER_BYTES
    _ST_DTYPE_SIZES = _ST_DTYPE_SIZES

    @staticmethod
    def _json_loads_no_dups(text: str):
        def _hook(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError(f"duplicate JSON key {k!r}")
                obj[k] = v
            return obj

        return json.loads(text, object_pairs_hook=_hook)

    def _parse_safetensors(self, raw: np.ndarray) -> None:
        if raw.nbytes < 8:
            raise ValueError(f"file too small to be .ftq or .safetensors: {self.path}")
        hdr_len = int(struct.unpack("<Q", bytes(raw[:8]))[0])
        if hdr_len == 0 or hdr_len > self._MAX_ST_HEADER_BYTES or 8 + hdr_len > raw.nbytes:
            raise ValueError(f"invalid safetensors header length {hdr_len} in {self.path}")
        try:
            hdr = self._json_loads_no_dups(bytes(raw[8 : 8 + hdr_len]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"invalid safetensors JSON header in {self.path}: {exc}") from exc
        if not isinstance(hdr, dict) or "__metadata__" not in hdr:
            raise ValueError(f"missing __metadata__ in safetensors file: {self.path}")
        meta = hdr["__metadata__"]
        if not isinstance(meta, dict):
            raise ValueError(f"invalid __metadata__ in safetensors file: {self.path}")
        schema = meta.get("ftq.schema")
        if schema != FTQ_SAFETENSORS_SCHEMA_VERSION:
            raise ValueError(f"unsupported ftq.schema {schema!r} (expected {FTQ_SAFETENSORS_SCHEMA_VERSION!r})")
        if "ftq.manifest" not in meta or not isinstance(meta["ftq.manifest"], str):
            raise ValueError("missing or non-string ftq.manifest in __metadata__")
        try:
            manifest = self._json_loads_no_dups(meta["ftq.manifest"])
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"invalid ftq.manifest JSON in {self.path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError("invalid ftq.manifest JSON")

        # Validate complete safetensors table: dtype, shape vs byte span, no overlaps, no gaps.
        data_len = raw.nbytes - (8 + hdr_len)
        spans: List[Tuple[int, int, str]] = []
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ValueError(f"invalid tensor header entry for {key!r}")
            dtype_str = info.get("dtype")
            if dtype_str not in self._ST_DTYPE_SIZES:
                raise ValueError(f"unsupported safetensors dtype {dtype_str!r} for {key!r}")
            shape = info.get("shape")
            if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
                raise ValueError(f"invalid shape {shape!r} for {key!r}")
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
            ):
                raise ValueError(f"invalid data_offsets {offsets!r} for {key!r}")
            lo, hi = offsets[0], offsets[1]
            expected_bytes = self._ST_DTYPE_SIZES[dtype_str]
            for d in shape:
                expected_bytes *= d
            if lo < 0 or hi < lo or hi > data_len or (hi - lo) != expected_bytes:
                raise ValueError(f"invalid byte range [{lo}, {hi}) for {key!r} (expected {expected_bytes} B)")
            spans.append((lo, hi, key))
        spans.sort(key=lambda s: (s[0], s[1]))
        cursor = 0
        for lo, hi, key in spans:
            if lo != cursor:
                raise ValueError(f"non-contiguous or overlapping safetensors offset for {key!r}: got {lo}, expected {cursor}")
            cursor = hi
        if cursor != data_len:
            raise ValueError(f"safetensors data size mismatch: tensor spans end at {cursor}, file data is {data_len}")

        self._kind = "safetensors"
        self._st_header = hdr
        self._manifest = manifest
        self._data_base = 8 + hdr_len
        self._names = list(manifest.keys())
        ftq_phys_keys: set[str] = set()
        for ent in manifest.values():
            if isinstance(ent, dict):
                if isinstance(ent.get("components"), dict):
                    for comp_key in ent["components"].values():
                        if isinstance(comp_key, str):
                            ftq_phys_keys.add(comp_key)
                for sk in ("signs_in_key", "signs_out_key"):
                    v = ent.get(sk)
                    if isinstance(v, str):
                        ftq_phys_keys.add(v)
        self._raw_names = sorted(
            k for k in hdr.keys()
            if k != "__metadata__" and k not in ftq_phys_keys and not k.startswith("__ftq_align_pad_")
        )

    @property
    def raw_tensor_names(self) -> List[str]:
        return list(getattr(self, "_raw_names", ()))

    def get_raw_tensor_dtype(self, name: str) -> str:
        if self._kind != "safetensors" or name not in self._raw_names:
            raise KeyError(name)
        return str(self._st_header[name]["dtype"])

    def get_raw_tensor(self, name: str) -> np.ndarray:
        if self._view is None or self._owner is None:
            raise ValueError("FtqReader is closed")
        if self._kind != "safetensors" or name not in self._raw_names:
            raise KeyError(name)
        info = self._st_header[name]
        dtype_str = info["dtype"]
        if dtype_str not in _DTYPE_TO_NP:
            raise ValueError(f"unsupported raw safetensors dtype {dtype_str!r} for {name!r}")
        shape = list(info["shape"])
        lo, hi = info["data_offsets"]
        raw = self._view[self._data_base + int(lo) : self._data_base + int(hi)]
        return np.array(raw, copy=True).view(_DTYPE_TO_NP[dtype_str]).reshape(shape)

    @property
    def kind(self) -> str:
        return self._kind

    def keys(self) -> List[str]:
        return list(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def _slice_st(
        self,
        key: object,
        expect_dtype: Union[str, Tuple[str, ...]],
        align: int,
        expect_shape: Optional[List[int]] = None,
        *,
        zero_copy: bool = False,
    ) -> np.ndarray:
        if self._view is None or self._owner is None:
            raise ValueError("FtqReader is closed")
        if not isinstance(key, str) or key == "__metadata__" or key not in self._st_header:
            raise ValueError(f"missing or invalid safetensors component {key!r}")
        info = self._st_header[key]
        allowed = (expect_dtype,) if isinstance(expect_dtype, str) else tuple(expect_dtype)
        if info.get("dtype") not in allowed:
            raise ValueError(
                f"component {key!r} has dtype {info.get('dtype')!r}, expected {expect_dtype!r}"
            )
        if expect_shape is not None and info.get("shape") != expect_shape:
            raise ValueError(f"component {key!r} has shape {info.get('shape')!r}, expected {expect_shape!r}")
        lo, hi = info["data_offsets"]
        abs_lo = self._data_base + int(lo)
        abs_hi = self._data_base + int(hi)
        if lo < 0 or hi < lo or abs_hi > self._view.nbytes:
            raise ValueError(f"component {key!r} offsets out of range")
        arr = self._view[abs_lo:abs_hi]
        if align > 1 and (arr.ctypes.data % align) != 0:
            if zero_copy:
                raise ValueError(
                    f"component {key!r} is misaligned for zero_copy=True "
                    f"(addr=0x{arr.ctypes.data:x}, required align={align})"
                )
            arr = arr.copy()
        return arr

    @staticmethod
    def _req_int_range(val: object, name: str, lo: int, hi: int) -> int:
        if not isinstance(val, int) or isinstance(val, bool) or val < lo or val > hi:
            raise ValueError(f"manifest field {name!r} out of range [{lo}, {hi}]: {val!r}")
        return int(val)

    def get_tensor(self, name: Optional[str] = None, zero_copy: bool = False) -> Tensor:
        if self._view is None or self._owner is None:
            raise ValueError("FtqReader is closed")
        if self._kind == "ftq":
            if name is not None and name != self._names[0]:
                raise KeyError(name)
            if zero_copy and (self._view.ctypes.data & 7) != 0:
                raise ValueError(
                    f"ftq mmap buffer is misaligned for zero_copy=True (addr=0x{self._view.ctypes.data:x})"
                )
            t = Tensor.from_buffer(self._view)
            t._owner_blob = (t._owner_blob, self._owner)
            return t

        if name is None:
            if len(self._names) != 1:
                raise ValueError("safetensors archive contains multiple tensors; specify name=")
            name = self._names[0]
        if name not in self._manifest:
            raise KeyError(name)

        ent = self._manifest[name]
        if not isinstance(ent, dict):
            raise ValueError(f"invalid manifest entry for {name!r}")
        if self._req_int_range(ent.get("format_version"), "format_version", 0, 0xFFFF) != FTQ_FORMAT_VERSION:
            raise ValueError(f"unsupported format_version {ent.get('format_version')} for {name!r}")
        ls = ent.get("logical_shape")
        if not isinstance(ls, list) or len(ls) != 2:
            raise ValueError(f"invalid logical_shape {ls!r} for {name!r}")
        rows = self._req_int_range(ls[0], "logical_shape[0]", 1, 0xFFFFFFFF)
        cols = self._req_int_range(ls[1], "logical_shape[1]", 1, 0xFFFFFFFF)
        rate_q3 = self._req_int_range(ent.get("rate_q3"), "rate_q3", 0, 0xFFFF)
        flags = self._req_int_range(ent.get("flags"), "flags", 0, 0xFFFFFFFF)
        scale_kind = self._req_int_range(ent.get("scale_kind"), "scale_kind", 0, 0xFF)
        lut_kind = self._req_int_range(ent.get("lut_kind"), "lut_kind", 0, 0xFF)
        lut_id = self._req_int_range(ent.get("lut_id"), "lut_id", 0, 0xFFFF)
        lut_version = self._req_int_range(ent.get("lut_version"), "lut_version", 0, 0xFFFF)
        fine_delta_bits = self._req_int_range(ent.get("fine_delta_bits"), "fine_delta_bits", 0, 0xFFFFFFFF)

        fmt = FtqFormat()
        _lib().ftq_format_init(ctypes.byref(fmt), rows, cols, rate_q3)
        fmt.flags = flags
        fmt.scale_kind = scale_kind
        fmt.lut_kind = lut_kind
        fmt.lut_id = lut_id
        fmt.lut_version = lut_version
        fmt.fine_delta = _u32_bits_to_f32(fine_delta_bits)

        is_pt = _is_passthrough(fmt)
        comps = ent.get("components")
        if not isinstance(comps, dict):
            raise ValueError(f"invalid components dict for {name!r}")

        def _req_comp(field: str) -> str:
            key = comps.get(field)
            if not isinstance(key, str) or not key:
                raise ValueError(f"missing or invalid component {field!r} for {name!r}")
            return key

        def _req_sign_comp(field: str, meta_field: str) -> str:
            key = comps.get(field)
            if isinstance(key, str) and key:
                return key
            mkey = ent.get(meta_field)
            if isinstance(mkey, str) and mkey:
                return mkey
            for cand in (f"{name}.ftq.{field}", f"{name}.{field}"):
                if cand in self._st_header:
                    return cand
            raise ValueError(f"missing or invalid component {field!r} for {name!r}")

        if is_pt:
            if flags != FTQ_FLAG_PASSTHROUGH:
                raise ValueError(f"pass-through tensor {name!r} cannot combine trellis flags (flags=0x{flags:x})")
            pl_key = _req_comp("payload")
            if lut_kind == FTQ_PT_E4M3_FP8:
                payload = self._slice_st(pl_key, "F8_E4M3", 1, expect_shape=[rows, cols], zero_copy=zero_copy)
            elif lut_kind == FTQ_PT_E2M1_MXFP4:
                if (cols & 1) != 0:
                    raise ValueError(f"MXFP4 tensor {name!r} requires even cols, got {cols}")
                payload = self._slice_st(pl_key, ("U8", "I8"), 1, expect_shape=[rows, cols // 2], zero_copy=zero_copy)
            elif lut_kind in (FTQ_PT_E2M1_NVFP4_MUL, FTQ_PT_E2M1_NVFP4_DIV):
                if (cols & 1) != 0:
                    raise ValueError(f"NVFP4 tensor {name!r} requires even cols, got {cols}")
                payload = self._slice_st(pl_key, "U8", 1, expect_shape=[rows, cols // 2], zero_copy=zero_copy)
            else:
                raise ValueError(f"unsupported pass-through lut_kind=0x{lut_kind:x} for {name!r}")

            eff_br, eff_bc = _pt_effective_block_size(fmt)
            if eff_br <= 0 or eff_bc <= 0:
                raise ValueError(f"invalid pass-through block size ({eff_br}, {eff_bc}) for {name!r}")
            sr = (rows + eff_br - 1) // eff_br
            sc = (cols + eff_bc - 1) // eff_bc
            sc_key = _req_comp("scales")
            if scale_kind == FTQ_SCALE_E8M0:
                scales = self._slice_st(sc_key, ("U8", "F8_E8M0"), 1, expect_shape=[sr, sc], zero_copy=zero_copy)
            elif scale_kind == FTQ_SCALE_FP8_E4M3:
                scales = self._slice_st(sc_key, "F8_E4M3", 1, expect_shape=[sr, sc], zero_copy=zero_copy)
            elif scale_kind == FTQ_SCALE_FP32:
                scales = self._slice_st(sc_key, "F32", 4, expect_shape=[sr, sc], zero_copy=zero_copy)
            elif scale_kind == FTQ_SCALE_FP16:
                scales = self._slice_st(sc_key, "F16", 2, expect_shape=[sr, sc], zero_copy=zero_copy)
            else:
                raise ValueError(f"unsupported pass-through scale_kind={scale_kind} for {name!r}")
            lut = None
            signs_in = None
            signs_out = None
            row_meta = None
        else:
            is_row_tile = bool(flags & FTQ_FLAG_ROW_TILE)
            rmult = 1 if is_row_tile else (128 if (flags & FTQ_FLAG_ROT_OUT_128) else 16)
            cmult = 128 if (is_row_tile or (flags & FTQ_FLAG_ROT_IN_128)) else 16
            pr = ((rows + rmult - 1) // rmult) * rmult
            pc = ((cols + cmult - 1) // cmult) * cmult

            pl_key = _req_comp("payload")
            payload = self._slice_st(pl_key, "U8", 4, zero_copy=zero_copy)
            if len(self._st_header[pl_key]["shape"]) != 1:
                raise ValueError(f"component {pl_key!r} must be 1D U8")
            sc_dtype = "F32" if fmt.scale_kind == FTQ_SCALE_FP32 else "F16"
            sc_align = 4 if fmt.scale_kind == FTQ_SCALE_FP32 else 2
            scales = self._slice_st(_req_comp("scales"), sc_dtype, sc_align, expect_shape=[pr], zero_copy=zero_copy)

            lut = None
            if fmt.flags & FTQ_FLAG_CUSTOM_LUT:
                if fmt.lut_kind == FTQ_LUT_E2M1_1024:
                    lut = self._slice_st(
                        _req_comp("lut"), "U8", 1, expect_shape=[FTQ_LUT_FIB1024], zero_copy=zero_copy
                    )
                    if bool((lut & np.uint8(0x88)).any()):
                        raise ValueError(
                            f"corrupt custom E2M1 LUT for {name!r}: sign bits 0x88 must be zero"
                        )
                elif fmt.lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512):
                    M = 1024 if fmt.lut_kind == FTQ_LUT_INT8_1024 else 512
                    lut = self._slice_st(_req_comp("lut"), "I8", 1, expect_shape=[M, 2], zero_copy=zero_copy)
                elif fmt.lut_kind in (FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512):
                    M = 1024 if fmt.lut_kind == FTQ_LUT_FP16_1024 else 512
                    lut = self._slice_st(_req_comp("lut"), "F16", 2, expect_shape=[M, 2], zero_copy=zero_copy)
                else:
                    raise ValueError(f"unsupported custom lut_kind={int(fmt.lut_kind)} for {name!r}")

            signs_in = self._slice_st(
                _req_sign_comp("signs_in", "signs_in_key"), "U8", 1, expect_shape=[pc // 8], zero_copy=zero_copy
            ) if (fmt.flags & FTQ_FLAG_ROT_IN_128) else None
            signs_out = self._slice_st(
                _req_sign_comp("signs_out", "signs_out_key"), "U8", 1, expect_shape=[pr // 8], zero_copy=zero_copy
            ) if (fmt.flags & FTQ_FLAG_ROT_OUT_128) else None
            row_meta = (
                self._slice_st(
                    _req_comp("row_meta"), "U8", 8, expect_shape=[pr // 16, ctypes.sizeof(FtqRowMeta)], zero_copy=zero_copy
                )
                if (fmt.flags & FTQ_FLAG_VAR_RATE)
                else None
            )

        # Validate every section's exact length, alignment & provenance via C ftq_tensor_from_sections!
        spans = FtqSectionSpans(
            payload=payload.ctypes.data, payload_bytes=payload.nbytes,
            scales=scales.ctypes.data, scales_bytes=scales.nbytes,
            lut=lut.ctypes.data if lut is not None else None, lut_bytes=lut.nbytes if lut is not None else 0,
            signs_in=signs_in.ctypes.data if signs_in is not None else None,
            signs_in_bytes=signs_in.nbytes if signs_in is not None else 0,
            signs_out=signs_out.ctypes.data if signs_out is not None else None,
            signs_out_bytes=signs_out.nbytes if signs_out is not None else 0,
            row_meta=row_meta.ctypes.data if row_meta is not None else None,
            row_meta_bytes=row_meta.nbytes if row_meta is not None else 0,
        )
        tv = FtqTensorC()
        _check(_lib().ftq_tensor_from_sections(ctypes.byref(fmt), ctypes.byref(spans), ctypes.byref(tv)))

        if not is_pt and lut is None:
            lut = _builtin_lut_snapshot(fmt.lut_kind, fmt.lut_id, fmt.lut_version)

        return Tensor(
            fmt=fmt,
            payload=payload,
            scales=scales,
            lut=lut,
            signs_in=signs_in,
            signs_out=signs_out,
            row_meta=row_meta,
            _owner_blob=self._owner,
        )

    def get_shard_info(self, name: str) -> Optional[dict]:
        if self._kind != "safetensors":
            return None
        return self._manifest[name].get("shard")

    def get_rotation_info(self, name: str) -> dict:
        """Return optional shared-rotation metadata (`signs_in_key`, `signs_out_key`, `rotation_group`)."""
        if self._kind != "safetensors":
            return {}
        ent = self._manifest[name]
        out = {}
        for k in ("signs_in_key", "signs_out_key", "rotation_group"):
            if k in ent:
                out[k] = ent[k]
        return out

    def close(self) -> None:
        self._view = None
        if self._owner is not None:
            self._owner.try_close()
            self._owner = None

    def __enter__(self) -> "FtqReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class RawSafetensorsReader:
    """Zero-copy mmap reader for raw upstream Safetensors v1 shards (no ftq.manifest required)."""

    def __init__(self, path: Union[str, os.PathLike]) -> None:
        self.path = Path(path)
        self._owner: Optional[_MmapOwner] = _MmapOwner(self.path)
        self._view: Optional[np.ndarray] = np.frombuffer(self._owner._mm, dtype=np.uint8)
        self._st_header: Dict[str, dict] = {}
        self._metadata: Dict[str, object] = {}
        self._data_base: int = 0
        self._names: List[str] = []

        try:
            raw = self._view
            assert raw is not None
            self._parse_raw_safetensors(raw)
        except Exception:
            self.close()
            raise

    def _parse_raw_safetensors(self, raw: np.ndarray) -> None:
        if raw.nbytes < 8:
            raise ValueError(f"file too small to be a safetensors shard: {self.path}")
        hdr_len = int(struct.unpack("<Q", bytes(raw[:8]))[0])
        if hdr_len == 0 or hdr_len > _MAX_ST_HEADER_BYTES or 8 + hdr_len > raw.nbytes:
            raise ValueError(f"invalid safetensors header length {hdr_len} in {self.path}")
        try:
            hdr = FtqReader._json_loads_no_dups(bytes(raw[8 : 8 + hdr_len]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"invalid safetensors JSON header in {self.path}: {exc}") from exc
        if not isinstance(hdr, dict):
            raise ValueError(f"invalid safetensors header object in {self.path}")

        meta = hdr.get("__metadata__")
        if meta is not None:
            if not isinstance(meta, dict):
                raise ValueError(f"invalid __metadata__ in safetensors file: {self.path}")
            self._metadata = dict(meta)

        data_len = raw.nbytes - (8 + hdr_len)
        spans: List[Tuple[int, int, str]] = []
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ValueError(f"invalid tensor header entry for {key!r}")
            dtype_str = info.get("dtype")
            if dtype_str not in _ST_DTYPE_SIZES:
                raise ValueError(f"unsupported safetensors dtype {dtype_str!r} for {key!r}")
            shape = info.get("shape")
            if not isinstance(shape, list) or not all(
                isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
            ):
                raise ValueError(f"invalid shape {shape!r} for {key!r}")
            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
            ):
                raise ValueError(f"invalid data_offsets {offsets!r} for {key!r}")
            lo, hi = offsets[0], offsets[1]
            expected_bytes = _ST_DTYPE_SIZES[dtype_str]
            for d in shape:
                expected_bytes *= d
            if lo < 0 or hi < lo or hi > data_len or (hi - lo) != expected_bytes:
                raise ValueError(f"invalid byte range [{lo}, {hi}) for {key!r} (expected {expected_bytes} B)")
            spans.append((lo, hi, key))
        spans.sort(key=lambda s: (s[0], s[1]))
        cursor = 0
        for lo, hi, key in spans:
            if lo != cursor:
                raise ValueError(
                    f"non-contiguous or overlapping safetensors offset for {key!r}: got {lo}, expected {cursor}"
                )
            cursor = hi
        if cursor != data_len:
            raise ValueError(
                f"safetensors data size mismatch: tensor spans end at {cursor}, file data is {data_len}"
            )

        self._st_header = hdr
        self._data_base = 8 + hdr_len
        self._names = [k for k in hdr.keys() if k != "__metadata__"]

    @property
    def metadata(self) -> Dict[str, object]:
        return dict(self._metadata)

    def keys(self) -> List[str]:
        return list(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def __iter__(self) -> Iterator[str]:
        return iter(self._names)

    def get_dtype(self, name: str) -> str:
        if name not in self._names:
            raise KeyError(name)
        return str(self._st_header[name]["dtype"])

    def get_shape(self, name: str) -> List[int]:
        if name not in self._names:
            raise KeyError(name)
        return list(self._st_header[name]["shape"])

    def get_tensor(self, name: str, *, zero_copy: bool = True) -> np.ndarray:
        """Return a read-only numpy view over the mmap shard (zero-copy by default)."""
        if self._view is None or self._owner is None:
            raise ValueError("RawSafetensorsReader is closed")
        if name not in self._names:
            raise KeyError(name)
        info = self._st_header[name]
        dtype_str = info["dtype"]
        if dtype_str not in _DTYPE_TO_NP:
            raise ValueError(f"unsupported safetensors dtype {dtype_str!r} for {name!r}")
        np_dt = _DTYPE_TO_NP[dtype_str]
        shape = list(info["shape"])
        lo, hi = info["data_offsets"]
        raw = self._view[self._data_base + int(lo) : self._data_base + int(hi)]
        align = int(np_dt.alignment)
        if align > 1 and (raw.ctypes.data % align) != 0:
            if zero_copy:
                raise ValueError(
                    f"tensor {name!r} is misaligned for zero_copy=True "
                    f"(addr=0x{raw.ctypes.data:x}, required align={align})"
                )
            arr = np.array(raw, copy=True).view(np_dt).reshape(shape)
            arr.flags.writeable = False
            return arr
        return raw.view(np_dt).reshape(shape)

    def close(self) -> None:
        self._view = None
        if self._owner is not None:
            self._owner.try_close()
            self._owner = None

    def __enter__(self) -> "RawSafetensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def open_reader(path: Union[str, os.PathLike]) -> FtqReader:
    """Open a `.ftq` single-tensor file or FTQ `.safetensors` archive with the unified reader."""
    return FtqReader(path)


def open_safetensors_raw(path: Union[str, os.PathLike]) -> RawSafetensorsReader:
    """Open a raw upstream `.safetensors` shard (no `ftq.manifest`) for zero-copy `wrap_*` ingestion."""
    return RawSafetensorsReader(path)
