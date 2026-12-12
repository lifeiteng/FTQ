# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""
FTQ — PyTorch + Triton/MPS Accelerated Offline Quantization Encoder

Supports native PyTorch weight tensors across:
  - FP32, FP16, BF16
  - FP8 (float8_e4m3fn, float8_e5m2) with scalar, per-row, or 2D block-wise scales (e.g. DeepSeek 128x128)
  - Packed FP4 ("mxfp4" E2M1 + E8M0 block-32 scale, "nvfp4" E2M1 + FP8 E4M3 block-16 scale + tensor scale)

Produces 100% bit-compatible `ftq.Tensor` objects (`FTQ1` binary format) directly consumable by
CPU SIMD (`libftq`), Apple Metal (`libftq_metal`), and NVIDIA CUDA (`libftq_cuda`).
"""

from __future__ import annotations

import ctypes
import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch

from . import (
    FTQ_F_CUSTOM_LUT,
    FTQ_LUT_ID_CUSTOM,
    FTQ_LUT_ID_GAUSS_FIB,
    FTQ_LUT_VER_CUSTOM,
    FTQ_LUT_VER_V1,
    FTQ_F_ROT_BOTH_128,
    FTQ_F_ROT_IN_128,
    FTQ_F_ROT_OUT_128,
    FTQ_F_VAR_RATE,
    FTQ_LUT_FIB512,
    FTQ_LUT_FIB1024,
    FTQ_LUT_FP16_512,
    FTQ_LUT_FP16_1024,
    FTQ_LUT_INT8_512,
    FTQ_LUT_INT8_1024,
    FTQ_LUT_DEFAULT,
    FTQ_SCALE_FP16,
    FTQ_SCALE_FP32,
    FtqFormat,
    FtqRowMeta,
    Tensor,
    _lib,
    _normalize_custom_lut_np,
    _rate_q3,
    rate_info,
    default_lut_kind,
)
from .triton_viterbi import (
    _DYADIC_SCALE,
    _FTQ_FIB_HASH,
    _quant_fine_torch,
    pair_end_bits,
    pair_fresh_bits,
    triton_available,
    viterbi_exact_batch,
)

# ---------------------------------------------------------------------------
# Multi-Dtype Dequantization (FP32 / FP16 / BF16 / FP8 / MXFP4 / NVFP4 -> FP32)
# ---------------------------------------------------------------------------

_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def dequantize_input_to_f32(
    weights: torch.Tensor,
    *,
    input_scale: Optional[torch.Tensor] = None,
    input_format: Optional[str] = None,
    block_size: Optional[Tuple[int, int]] = None,
    tensor_scale: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Convert FP32/FP16/BF16/FP8/MXFP4/NVFP4 weight tensor into contiguous FP32 [rows, cols]."""
    if input_format is not None:
        fmt = input_format.lower()
        if fmt not in ("mxfp4", "nvfp4"):
            raise ValueError(f"unsupported input_format={input_format!r}; expected 'mxfp4' or 'nvfp4'")
        if weights.dtype != torch.uint8 or weights.ndim != 2:
            raise ValueError(f"{fmt} requires 2D uint8 packed nibble tensor [rows, cols // 2]")
        rows, packed_cols = weights.shape
        cols = packed_cols * 2
        lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=weights.device)
        lo = lut[(weights & 0x0F).to(torch.int64)]
        hi = lut[((weights >> 4) & 0x0F).to(torch.int64)]
        w = torch.stack((lo, hi), dim=-1).reshape(rows, cols)
        if fmt == "mxfp4":
            if input_scale is None:
                raise ValueError("mxfp4 requires E8M0 uint8 block-32 input_scale [rows, ceil(cols/32)]")
            # IEEE E8M0 exponent-only scale: 2^(e - 127)
            e8m0 = input_scale.to(device=weights.device, dtype=torch.int32)
            sc = torch.ldexp(torch.ones(e8m0.shape, dtype=torch.float32, device=weights.device), e8m0 - 127)
            sc = sc.repeat_interleave(32, dim=-1)[:, :cols]
            return (w * sc).contiguous()
        else:  # nvfp4
            if input_scale is None:
                raise ValueError("nvfp4 requires block-16 input_scale [rows, ceil(cols/16)]")
            sc = input_scale.to(device=weights.device, dtype=torch.float32)
            sc = sc.repeat_interleave(16, dim=-1)[:, :cols]
            w = w * sc
            if tensor_scale is not None:
                ts = tensor_scale.to(device=weights.device, dtype=torch.float32) if isinstance(tensor_scale, torch.Tensor) else float(tensor_scale)
                w = w * ts
            return w.contiguous()

    if weights.ndim != 2:
        raise ValueError("weights must be a 2D tensor [rows, cols]")

    w = weights.to(torch.float32)
    if input_scale is not None:
        sc = input_scale.to(device=w.device, dtype=torch.float32)
        if sc.ndim == 0:
            w = w * sc
        elif sc.ndim == 1 and sc.shape[0] == w.shape[0]:
            w = w * sc[:, None]
        elif sc.ndim == 2:
            if sc.shape == w.shape:
                w = w * sc
            elif sc.shape[1] == 1 and sc.shape[0] == w.shape[0]:
                w = w * sc
            else:
                if block_size is None:
                    if (w.shape[0] % sc.shape[0] != 0) or (w.shape[1] % sc.shape[1] != 0):
                        raise ValueError(
                            f"Ambiguous 2D block scale {tuple(sc.shape)} for non-divisible weights "
                            f"{tuple(w.shape)}; pass block_size=(br, bc) explicitly."
                        )
                    br = w.shape[0] // sc.shape[0]
                    bc = w.shape[1] // sc.shape[1]
                else:
                    br, bc = int(block_size[0]), int(block_size[1])
                    if br <= 0 or bc <= 0:
                        raise ValueError(f"block_size must be positive, got {block_size}")
                    exp_sr = math.ceil(w.shape[0] / br)
                    exp_sc = math.ceil(w.shape[1] / bc)
                    if sc.shape != (exp_sr, exp_sc):
                        raise ValueError(
                            f"input_scale shape {tuple(sc.shape)} does not match ceil(weights/block_size) "
                            f"= {(exp_sr, exp_sc)} for weights {tuple(w.shape)} and block_size {(br, bc)}"
                        )
                sc_exp = sc.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[: w.shape[0], : w.shape[1]]
                w = w * sc_exp
        else:
            raise ValueError(f"unsupported input_scale shape {tuple(sc.shape)} for weights {tuple(w.shape)}")
    return w.contiguous()


# ---------------------------------------------------------------------------
# Deterministic SplitMix64 Signs & Orthonormal FWHT-128 (Matches C Core)
# ---------------------------------------------------------------------------

def _generate_packed_signs(seed: int, count: int) -> Tuple[np.ndarray, torch.Tensor]:
    nbytes = count // 8
    out = np.zeros(nbytes, dtype=np.uint8)
    signs = np.ones(count, dtype=np.float32)
    st = seed & 0xFFFFFFFFFFFFFFFF
    mask64 = 0xFFFFFFFFFFFFFFFF
    for i in range(count):
        st = (st + 0x9E3779B97F4A7C15) & mask64
        z = ((st ^ (st >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = z ^ (z >> 31)
        if (z >> 63) & 1:
            out[i >> 3] |= (1 << (i & 7))
            signs[i] = -1.0
    return out, torch.from_numpy(signs)


_H128_CACHE = {}


def _get_h128(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _H128_CACHE.get(key)
    if cached is not None:
        return cached
    H = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        H = torch.cat((torch.cat((H, H), dim=1), torch.cat((H, -H), dim=1)), dim=0)
    H = (H * (1.0 / math.sqrt(128.0))).to(device=device).contiguous()
    _H128_CACHE[key] = H
    return H


def _fwht128_rows(W: torch.Tensor, signs_in: torch.Tensor) -> torch.Tensor:
    R, C = W.shape
    H = _get_h128(W.device)
    X = (W * signs_in.to(W.device)[None, :]).reshape(R, C // 128, 128)
    return torch.matmul(X, H).reshape(R, C)


def _fwht128_cols(W: torch.Tensor, signs_out: torch.Tensor) -> torch.Tensor:
    R, C = W.shape
    H = _get_h128(W.device)
    X = (W * signs_out.to(W.device)[:, None]).reshape(R // 128, 128, C)
    return torch.matmul(H, X).reshape(R, C)


# ---------------------------------------------------------------------------
# Built-in & Empirical LUTs + Reverse-Cholesky LDLQ
# ---------------------------------------------------------------------------

def _is_lut_int8(lut_kind: int) -> bool:
    return lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512)


def _lut_entries(lut_kind: int) -> int:
    if lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_FP16_1024):
        return FTQ_LUT_FIB1024
    if lut_kind in (FTQ_LUT_INT8_512, FTQ_LUT_FP16_512):
        return FTQ_LUT_FIB512
    raise ValueError(f"unsupported lut_kind={lut_kind}")


def _snap_int8_fine_delta(d_dyadic: float) -> float:
    hs = max(1, min(63, int(round(d_dyadic * 32.0))))
    return float(2 * hs) * _DYADIC_SCALE


def _get_builtin_lut(lut_kind: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read canonical built-in LUT directly from libftq so CPU/GPU/Torch stay 100% identical."""
    lib = _lib()
    M = _lut_entries(lut_kind)
    if lut_kind == FTQ_LUT_INT8_1024:
        fn = lib.ftq_builtin_lut_int8_1024
        fn.restype = ctypes.POINTER(ctypes.c_int8)
        raw = np.ctypeslib.as_array(fn(), shape=(M, 2)).copy()
        a = raw[:, 0].astype(np.float32) * _DYADIC_SCALE
        b = raw[:, 1].astype(np.float32) * _DYADIC_SCALE
        return a, b, raw[:, 0], raw[:, 1]
    if lut_kind == FTQ_LUT_INT8_512:
        fn = lib.ftq_builtin_lut_int8_512
        fn.restype = ctypes.POINTER(ctypes.c_int8)
        raw = np.ctypeslib.as_array(fn(), shape=(M, 2)).copy()
        a = raw[:, 0].astype(np.float32) * _DYADIC_SCALE
        b = raw[:, 1].astype(np.float32) * _DYADIC_SCALE
        return a, b, raw[:, 0], raw[:, 1]
    if lut_kind == FTQ_LUT_FP16_1024:
        fn = lib.ftq_builtin_lut_fp16_1024
    else:
        fn = lib.ftq_builtin_lut_fp16_512
    fn.restype = ctypes.POINTER(ctypes.c_uint16)
    raw = np.ctypeslib.as_array(fn(), shape=(M, 2)).copy()
    f16 = raw.view(np.float16).astype(np.float32)
    a, b = np.abs(f16[:, 0]), np.abs(f16[:, 1])
    qa = np.clip(np.rint(a * 64.0), 0, 127).astype(np.int8)
    qb = np.clip(np.rint(b * 64.0), 0, 127).astype(np.int8)
    return a, b, qa, qb


def _fit_custom_lut_torch(
    stored_weights: torch.Tensor,
    valid_r: int,
    valid_c: int,
    row_scales: torch.Tensor,
    lut_kind: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit empirical positive-quadrant pair LUT on GPU and return (a, b, qa, qb, raw_bytes)."""
    M = _lut_entries(lut_kind)
    sub = stored_weights[:valid_r, :valid_c]
    sc = row_scales[:valid_r, None]
    valid_mask = sc > 0
    normed = torch.where(valid_mask, sub.abs() / torch.where(valid_mask, sc, torch.ones_like(sc)), torch.zeros_like(sub))
    flat = normed.reshape(-1)
    max_samples = 262144
    if flat.numel() > max_samples:
        stride = flat.numel() // max_samples
        flat = flat[::stride][:max_samples]
    samp = torch.sort(flat)[0].cpu().numpy()
    ns = len(samp)
    phi = 0.61803398874989484820458683436564
    u = (np.arange(M, dtype=np.float64) + 0.5) / M
    v = np.mod(np.arange(M, dtype=np.float64) * phi + 0.5 / M, 1.0)
    raw_a = np.interp(u * (ns - 1), np.arange(ns), samp)
    raw_b = np.interp(v * (ns - 1), np.arange(ns), samp)

    if _is_lut_int8(lut_kind):
        mx = float(max(raw_a.max(), raw_b.max(), 1e-12))
        qa = np.clip(np.rint(raw_a * (127.0 / mx)), 0, 127).astype(np.int8)
        qb = np.clip(np.rint(raw_b * (127.0 / mx)), 0, 127).astype(np.int8)
        raw_i8 = np.stack((qa, qb), axis=-1).astype(np.int8).reshape(-1)
        a = qa.astype(np.float32) * _DYADIC_SCALE
        b = qb.astype(np.float32) * _DYADIC_SCALE
        return a, b, qa, qb, raw_i8.view(np.uint8).copy()
    else:
        ha = np.abs(raw_a.astype(np.float16)).view(np.uint16) & np.uint16(0x7FFF)
        hb = np.abs(raw_b.astype(np.float16)).view(np.uint16) & np.uint16(0x7FFF)
        raw_h = np.stack((ha, hb), axis=-1).astype(np.uint16)
        a = ha.view(np.float16).astype(np.float32)
        b = hb.view(np.float16).astype(np.float32)
        qa = np.clip(np.rint(a * 64.0), 0, 127).astype(np.int8)
        qb = np.clip(np.rint(b * 64.0), 0, 127).astype(np.int8)
        return a, b, qa, qb, raw_h.view(np.uint8).reshape(-1).copy()


def _factor_ldlq_torch(H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reverse-index Cholesky H = U D U^T in FP64 with descending 16-column tile-column trace order."""
    orig_dev = H.device
    calc_dev = torch.device("cpu") if orig_dev.type == "mps" else orig_dev
    pc = H.shape[0]
    tiles_per_row = pc // 16
    # Two-step cast: MPS rejects direct .to(device="cpu", dtype=torch.float64) with "Undefined type Double".
    Hd = H.to(device=calc_dev).to(dtype=torch.float64)
    Hd = 0.5 * (Hd + Hd.T)
    diag = Hd.diagonal()
    diag_mean = float(diag.mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        diag_mean = 1.0
    damp = 1e-2 * diag_mean
    # Order 16-column tile columns by descending Hessian diagonal trace before reverse Cholesky
    tile_col_trace = diag.reshape(tiles_per_row, 16).sum(dim=1)
    tile_col_order_cpu = torch.argsort(tile_col_trace.to("cpu"), descending=True, stable=True)
    tile_col_order_calc = tile_col_order_cpu.to(device=calc_dev, dtype=torch.long)
    col_perm_calc = (
        tile_col_order_calc[:, None] * 16 + torch.arange(16, device=calc_dev, dtype=torch.long)[None, :]
    ).reshape(pc)
    Hd = Hd.index_select(0, col_perm_calc).index_select(1, col_perm_calc)
    Hd = Hd + torch.eye(pc, dtype=torch.float64, device=calc_dev) * damp
    H_rev = torch.flip(Hd, dims=(0, 1))
    L_chol = torch.linalg.cholesky(H_rev)
    d_chol = L_chol.diagonal()
    D_rev = d_chol * d_chol
    L_unit = L_chol / d_chol[None, :]
    D_ord = torch.flip(D_rev, dims=(0,)).to(device=orig_dev, dtype=torch.float32)
    col_perm = col_perm_calc.to(device=orig_dev)
    D = torch.empty_like(D_ord)
    D.scatter_(0, col_perm, D_ord)
    # U_ord[oi, oj] = L_unit[pc-1-oi, pc-1-oj] for oi <= oj (unit upper-triangular in ordered coords)
    U_ord = torch.flip(L_unit, dims=(0, 1)).to(device=orig_dev, dtype=torch.float32)
    tile_col_order = tile_col_order_cpu.to(device=orig_dev, dtype=torch.long)
    return D, U_ord, tile_col_order, col_perm


# ---------------------------------------------------------------------------
# Bit-Exact Tile Bitstream Packing (Coarse MSB-First + Plane-Major Fine)
# ---------------------------------------------------------------------------

def _pack_tiles_numpy(
    states_np: np.ndarray,  # int32 [B, 128]
    u_np: Optional[np.ndarray],  # uint8 [B, 16, 16] or None
    nc: int,
    fb: int,
) -> np.ndarray:
    """Pack B tiles into exact FTQ1 wire layout [B, tile_bytes] uint8."""
    B = states_np.shape[0]
    coarse_words = nc // 2
    tile_bytes = 4 * (coarse_words + 8 * fb)
    out = np.zeros((B, tile_bytes), dtype=np.uint8)

    # 1. Pack coarse MSB-first bitstream across 128 steps
    cw = np.zeros((B, coarse_words), dtype=np.uint32)
    ends = pair_end_bits(nc)
    prev_end = 0
    bit_pos = 0
    for j in range(128):
        f = ends[j] - prev_end
        prev_end = ends[j]
        fresh = (states_np[:, j].astype(np.uint32)) & np.uint32((1 << f) - 1)
        for b in range(f - 1, -1, -1):
            bit = (fresh >> np.uint32(b)) & np.uint32(1)
            cw[:, bit_pos >> 5] |= bit << np.uint32(31 - (bit_pos & 31))
            bit_pos += 1
    out[:, : 4 * coarse_words] = cw.astype("<u4", copy=False).view(np.uint8).reshape(B, 4 * coarse_words)

    # 2. Pack plane-major fine sub-planes (matches ftq_pack_fine_row16 bit-for-bit)
    if fb > 0 and u_np is not None:
        u = u_np.astype(np.uint32)  # [B, 16, 16]
        off = 4 * coarse_words
        if fb == 1:
            shifts = np.arange(16, dtype=np.uint32)
            b1 = np.bitwise_or.reduce((u & 1) << shifts[None, None, :], axis=-1).astype("<u2")
            out[:, off : off + 32] = b1.view(np.uint8).reshape(B, 32)
        elif fb == 2:
            shifts = (2 * np.arange(16, dtype=np.uint32))
            b2 = np.bitwise_or.reduce((u & 3) << shifts[None, None, :], axis=-1).astype("<u4")
            out[:, off : off + 64] = b2.view(np.uint8).reshape(B, 64)
        elif fb == 3:
            s2 = 2 * np.arange(16, dtype=np.uint32)
            s1 = np.arange(16, dtype=np.uint32)
            b2 = np.bitwise_or.reduce((u & 3) << s2[None, None, :], axis=-1).astype("<u4")
            b1 = np.bitwise_or.reduce(((u >> 2) & 1) << s1[None, None, :], axis=-1).astype("<u2")
            out[:, off : off + 64] = b2.view(np.uint8).reshape(B, 64)
            out[:, off + 64 : off + 96] = b1.view(np.uint8).reshape(B, 32)
        elif fb == 4:
            s4 = 4 * np.arange(8, dtype=np.uint32)
            lo = np.bitwise_or.reduce((u[:, :, :8] & 15) << s4[None, None, :], axis=-1).astype("<u4")
            hi = np.bitwise_or.reduce((u[:, :, 8:] & 15) << s4[None, None, :], axis=-1).astype("<u4")
            out[:, off : off + 64] = lo.view(np.uint8).reshape(B, 64)
            out[:, off + 64 : off + 128] = hi.view(np.uint8).reshape(B, 64)
        elif fb == 5:
            s4 = 4 * np.arange(8, dtype=np.uint32)
            s1 = np.arange(16, dtype=np.uint32)
            lo = np.bitwise_or.reduce((u[:, :, :8] & 15) << s4[None, None, :], axis=-1).astype("<u4")
            hi = np.bitwise_or.reduce((u[:, :, 8:] & 15) << s4[None, None, :], axis=-1).astype("<u4")
            b1 = np.bitwise_or.reduce(((u >> 4) & 1) << s1[None, None, :], axis=-1).astype("<u2")
            out[:, off : off + 64] = lo.view(np.uint8).reshape(B, 64)
            out[:, off + 64 : off + 128] = hi.view(np.uint8).reshape(B, 64)
            out[:, off + 128 : off + 160] = b1.view(np.uint8).reshape(B, 32)
        else:  # fb == 6
            s4 = 4 * np.arange(8, dtype=np.uint32)
            s2 = 2 * np.arange(16, dtype=np.uint32)
            lo = np.bitwise_or.reduce((u[:, :, :8] & 15) << s4[None, None, :], axis=-1).astype("<u4")
            hi = np.bitwise_or.reduce((u[:, :, 8:] & 15) << s4[None, None, :], axis=-1).astype("<u4")
            b2 = np.bitwise_or.reduce(((u >> 4) & 3) << s2[None, None, :], axis=-1).astype("<u4")
            out[:, off : off + 64] = lo.view(np.uint8).reshape(B, 64)
            out[:, off + 64 : off + 128] = hi.view(np.uint8).reshape(B, 64)
            out[:, off + 128 : off + 192] = b2.view(np.uint8).reshape(B, 64)
    return out


# ---------------------------------------------------------------------------
# Main PyTorch + Triton/MPS Encoder Entrypoint
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_torch(
    weights: torch.Tensor,
    bpw: Optional[float] = None,
    *,
    rate_q3: Optional[int] = None,
    hadamard: bool = True,
    rot_in: Optional[bool] = None,
    rot_out: Optional[bool] = None,
    lut_kind: Optional[int] = None,
    scale_kind: int = FTQ_SCALE_FP16,
    fit_custom_lut: bool = False,
    custom_lut: Optional[Union[np.ndarray, torch.Tensor]] = None,
    importance: Optional[torch.Tensor] = None,
    refine_iters: int = 2,
    sign_seed: int = 0x243F6A8885A308D3,
    input_scale: Optional[torch.Tensor] = None,
    input_format: Optional[str] = None,
    block_size: Optional[Tuple[int, int]] = None,
    tensor_scale: Optional[Union[float, torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    tile_batch_size: int = 256,
    use_triton: Optional[bool] = None,
) -> Tensor:
    """Encode a PyTorch weight matrix (FP32/FP16/BF16/FP8/MXFP4/NVFP4) into a bit-exact `ftq.Tensor`.

    Automatically uses fused Triton CUDA kernels on NVIDIA GPUs when Triton is installed,
    and vectorized PyTorch GPU kernels on Apple Silicon MPS (or CPU fallback).
    """
    if device is None:
        if weights.device.type in ("cuda", "mps"):
            dev = weights.device
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    W_in = dequantize_input_to_f32(
        weights.to(dev),
        input_scale=input_scale,
        input_format=input_format,
        block_size=block_size,
        tensor_scale=tensor_scale,
    )
    if not bool(torch.isfinite(W_in).all()):
        raise ValueError("weights contain non-finite (NaN/Inf) values")

    rows, cols = int(W_in.shape[0]), int(W_in.shape[1])
    rq = 16 if (bpw is None and rate_q3 is None) else _rate_q3(bpw, rate_q3)
    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        if custom_lut is not None:
            is_f16 = (custom_lut.dtype == torch.float16) if isinstance(custom_lut, torch.Tensor) else (np.asarray(custom_lut).dtype == np.float16)
            m0 = custom_lut.shape[0] if len(custom_lut.shape) >= 1 else FTQ_LUT_FIB1024
            if is_f16:
                lut_kind = FTQ_LUT_FP16_512 if m0 == FTQ_LUT_FIB512 else FTQ_LUT_FP16_1024
            else:
                lut_kind = FTQ_LUT_INT8_512 if m0 == FTQ_LUT_FIB512 else FTQ_LUT_INT8_1024
        else:
            lut_kind = default_lut_kind(rq)
    else:
        lut_kind = int(lut_kind)
    spec = rate_info(rate_q3=rq)
    nc, fb = int(spec.nc), int(spec.fine_bits)

    if fit_custom_lut and custom_lut is not None:
        raise ValueError("fit_custom_lut=True and custom_lut=... are mutually exclusive")
    use_custom_lut = fit_custom_lut or (custom_lut is not None)
    use_rot_in = hadamard if rot_in is None else bool(rot_in)
    use_rot_out = hadamard if rot_out is None else bool(rot_out)
    flags = 0
    if use_rot_in:
        flags |= FTQ_F_ROT_IN_128
    if use_rot_out:
        flags |= FTQ_F_ROT_OUT_128
    if use_custom_lut:
        flags |= FTQ_F_CUSTOM_LUT

    rmult = 128 if use_rot_out else 16
    cmult = 128 if use_rot_in else 16
    pr = ((rows + rmult - 1) // rmult) * rmult
    pc = ((cols + cmult - 1) // cmult) * cmult
    tile_rows = pr // 16
    tiles_per_row = pc // 16

    stored_weights = torch.zeros((pr, pc), dtype=torch.float32, device=dev)
    stored_weights[:rows, :cols] = W_in

    signs_in_np: Optional[np.ndarray] = None
    signs_out_np: Optional[np.ndarray] = None
    signs_in_t: Optional[torch.Tensor] = None
    if use_rot_in:
        signs_in_np, signs_in_t = _generate_packed_signs(sign_seed ^ 0xA5A5A5A5A5A5A5A5, pc)
        stored_weights[:rows, :] = _fwht128_rows(stored_weights[:rows, :], signs_in_t)
    if use_rot_out:
        signs_out_np, signs_out_t = _generate_packed_signs(sign_seed ^ 0x5A5A5A5A5A5A5A5A, pr)
        stored_weights = _fwht128_cols(stored_weights, signs_out_t)

    # Curvature / importance weights (with proper rotated-basis handling & zero-weight unrotated padding)
    col_imp = torch.ones((pc,), dtype=torch.float32, device=dev)
    if not use_rot_in and pc > cols:
        col_imp[cols:] = 0.0
    U_ldlq: Optional[torch.Tensor] = None
    ldlq_tile_col_order: Optional[torch.Tensor] = None
    ldlq_col_perm: Optional[torch.Tensor] = None

    if importance is not None:
        imp_t = importance.to(device=dev, dtype=torch.float32)
        if not bool(torch.isfinite(imp_t).all()):
            raise ValueError("importance contains non-finite values")
        if imp_t.ndim == 1 and imp_t.shape[0] == cols:
            if bool((imp_t < 0).any()):
                raise ValueError("diagonal importance must be non-negative")
            col_imp[:cols] = torch.clamp(imp_t, min=1e-6)
            if use_rot_in:
                col_imp[cols:] = 1e-6
                col_imp = col_imp.reshape(pc // 128, 128).mean(dim=1, keepdim=True).expand(-1, 128).reshape(pc).clone()
        elif imp_t.ndim == 2 and imp_t.shape == (cols, cols):
            H_use = torch.zeros((pc, pc), dtype=torch.float32, device=dev)
            H_use[:cols, :cols] = imp_t
            if use_rot_in:
                H_use = _fwht128_rows(H_use, signs_in_t)
                H_use = _fwht128_cols(H_use, signs_in_t)
            col_imp, U_ldlq, ldlq_tile_col_order, ldlq_col_perm = _factor_ldlq_torch(H_use)
            if not use_rot_in and pc > cols:
                col_imp[cols:] = 0.0
        else:
            raise ValueError("importance must have shape (cols,) or (cols, cols)")

    row_valid_mask = torch.ones((pr,), dtype=torch.float32, device=dev)
    if not use_rot_out and pr > rows:
        row_valid_mask[rows:] = 0.0

    # Initial RMS for LUT fitting
    valid_r = pr if use_rot_out else rows
    valid_c = pc if use_rot_in else cols
    init_rms = torch.zeros((pr,), dtype=torch.float32, device=dev)
    init_rms[:valid_r] = torch.sqrt((stored_weights[:valid_r, :valid_c] ** 2).mean(dim=1))

    use_i8_lut = _is_lut_int8(lut_kind)
    custom_lut_np: Optional[np.ndarray] = None
    if custom_lut is not None:
        raw_in = custom_lut.detach().cpu().numpy() if isinstance(custom_lut, torch.Tensor) else custom_lut
        custom_lut_np = _normalize_custom_lut_np(raw_in, int(lut_kind))
        M_c = _lut_entries(lut_kind)
        if use_i8_lut:
            q_pairs = custom_lut_np.view(np.int8).reshape(M_c, 2)
            lqa = q_pairs[:, 0].copy()
            lqb = q_pairs[:, 1].copy()
            la = lqa.astype(np.float32) * _DYADIC_SCALE
            lb = lqb.astype(np.float32) * _DYADIC_SCALE
        else:
            f_pairs = custom_lut_np.view("<f2").reshape(M_c, 2).astype(np.float32)
            la = f_pairs[:, 0].copy()
            lb = f_pairs[:, 1].copy()
            lqa = np.clip(np.rint(la * 64.0), 0, 127).astype(np.int8)
            lqb = np.clip(np.rint(lb * 64.0), 0, 127).astype(np.int8)
    elif fit_custom_lut:
        la, lb, lqa, lqb, custom_lut_np = _fit_custom_lut_torch(stored_weights, valid_r, valid_c, init_rms, lut_kind)
    else:
        la, lb, lqa, lqb = _get_builtin_lut(lut_kind)

    lut_a = torch.from_numpy(la).to(dev)
    lut_b = torch.from_numpy(lb).to(dev)
    lut_a_i8 = torch.from_numpy(lqa).to(dev)
    lut_b_i8 = torch.from_numpy(lqb).to(dev)

    # Compute exact codebook RMS & max_abs
    M = lut_a.shape[0]
    lut_shift = 21 if M == 1024 else 22
    lut_mask = M - 1
    s_all = torch.arange(65536, dtype=torch.int64, device=dev)
    h_all = (s_all * _FTQ_FIB_HASH) & 0xFFFFFFFF
    m_all = ((h_all >> lut_shift) & lut_mask)
    s0_all = ((h_all >> 15) & 1).bool()
    s1_all = ((h_all >> 31) & 1).bool()
    v0_all = torch.where(s0_all, -lut_a[m_all], lut_a[m_all])
    v1_all = torch.where(s1_all, -lut_b[m_all], lut_b[m_all])
    q0_all = torch.where(s0_all, -lut_a_i8[m_all].to(torch.int32), lut_a_i8[m_all].to(torch.int32))
    q1_all = torch.where(s1_all, -lut_b_i8[m_all].to(torch.int32), lut_b_i8[m_all].to(torch.int32))
    lut_rms = float(torch.sqrt(0.5 * (v0_all.square().mean() + v1_all.square().mean())).item())
    lut_max = float(max(lut_a.max().item(), lut_b.max().item(), 1e-6))

    def_delta = float(spec.default_delta)
    if use_i8_lut and fb > 0:
        def_delta = _snap_int8_fine_delta(def_delta * lut_rms)
    delta = def_delta

    # Initial row scales
    w_sum = float(col_imp.sum().item())
    row_scales = torch.sqrt(((stored_weights * stored_weights) * col_imp[None, :]).sum(dim=1) / max(w_sum, 1e-12)) / max(lut_rms, 1e-12)
    row_scales = row_scales * row_valid_mask
    if flags & FTQ_F_ROT_BOTH_128 == 0:
        max_span = lut_max + (0.5 * ((1 << fb) - 1) * delta if fb > 0 else 0.0)
        amax = stored_weights.abs().max(dim=1).values
        need_prot = (amax > 2.0 * max_span * row_scales) & (row_valid_mask > 0)
        if max_span > 0.0:
            row_scales = torch.where(need_prot, amax / (1.5 * max_span), row_scales)
    if scale_kind == FTQ_SCALE_FP16:
        row_scales = row_scales.clamp(max=65504.0).to(torch.float16).to(torch.float32)

    tile_batch_size = int(tile_batch_size)
    if tile_batch_size <= 0:
        raise ValueError(f"tile_batch_size must be >= 1, got {tile_batch_size}")

    def encode_tiles_chunked(y_tiles: torch.Tensor, w_tiles: torch.Tensor, cur_delta: float):
        B_tot = y_tiles.shape[0]
        all_states = torch.empty((B_tot, 128), dtype=torch.int32, device=dev)
        for s0 in range(0, B_tot, tile_batch_size):
            s1 = min(B_tot, s0 + tile_batch_size)
            all_states[s0:s1] = viterbi_exact_batch(
                y_tiles[s0:s1], w_tiles[s0:s1],
                lut_a, lut_b, lut_a_i8, lut_b_i8,
                nc, fb, cur_delta, use_i8_lut, use_triton=use_triton,
            )
        st_l = all_states.to(torch.int64)
        c0 = v0_all[st_l]
        c1 = v1_all[st_l]
        coarse = torch.stack((c0, c1), dim=-1).reshape(B_tot, 256)
        if fb > 0:
            qc = torch.stack((q0_all[st_l], q1_all[st_l]), dim=-1).reshape(B_tot, 256)
            recon, u_codes = _quant_fine_torch(coarse, y_tiles, fb, cur_delta, use_i8_lut, qc)
        else:
            recon, u_codes = coarse, None
        return all_states, coarse, recon, u_codes

    iters = max(1, int(refine_iters))
    final_states = None
    final_u = None

    for it in range(iters):
        inv_sc = torch.where(row_scales > 0, 1.0 / torch.where(row_scales > 0, row_scales, torch.ones_like(row_scales)), torch.zeros_like(row_scales))
        w_mat = col_imp[None, :].expand(pr, pc) * row_valid_mask[:, None]

        if U_ldlq is None:
            # All tile columns independent -> batch ALL tiles across the whole matrix!
            y_full = stored_weights * inv_sc[:, None]
            y_tiles = y_full.reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)
            w_tiles = w_mat.reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)
            st_all, coarse_all, recon_all, u_all = encode_tiles_chunked(y_tiles, w_tiles, delta)
            W_recon = recon_all.reshape(tile_rows, tiles_per_row, 16, 16).permute(0, 2, 1, 3).reshape(pr, pc)
            W_target_ref = stored_weights
            final_states = st_all
            final_u = u_all
        else:
            # Tile-column reverse-Cholesky LDLQ (descending 16-col trace order) with GPU addmm_ error feedback
            assert ldlq_tile_col_order is not None and ldlq_col_perm is not None
            inv_col_perm = torch.argsort(ldlq_col_perm)
            stored_weights_ordered = stored_weights.index_select(1, ldlq_col_perm)
            W_work_ord = stored_weights_ordered.clone()
            st_grid = torch.empty((tile_rows, tiles_per_row, 128), dtype=torch.int32, device=dev)
            u_grid = torch.empty((tile_rows, tiles_per_row, 256), dtype=torch.int32, device=dev) if fb > 0 else None
            coarse_grid = torch.empty((tile_rows, tiles_per_row, 256), dtype=torch.float32, device=dev)
            W_recon = torch.empty((pr, pc), dtype=torch.float32, device=dev)
            for pos, tc in enumerate(ldlq_tile_col_order.tolist()):
                p0, p1 = pos * 16, (pos + 1) * 16
                c0, c1 = tc * 16, (tc + 1) * 16
                y_strip = (W_work_ord[:, p0:p1] * inv_sc[:, None]).reshape(tile_rows, 256)
                w_strip = w_mat[:, c0:c1].reshape(tile_rows, 256)
                st_s, c_s, rec_s, u_s = encode_tiles_chunked(y_strip, w_strip, delta)
                st_grid[:, tc, :] = st_s
                if u_grid is not None:
                    u_grid[:, tc, :] = u_s
                coarse_grid[:, tc, :] = c_s
                rec_2d = rec_s.reshape(pr, 16)
                W_recon[:, c0:c1] = rec_2d
                if p1 < pc:
                    err = stored_weights_ordered[:, p0:p1] - rec_2d * row_scales[:, None]
                    W_work_ord[:, p1:].addmm_(err, U_ldlq[p0:p1, p1:])
            W_target_ref = W_work_ord.index_select(1, inv_col_perm)
            final_states = st_grid.reshape(-1, 128)
            final_u = u_grid.reshape(-1, 256) if u_grid is not None else None
            coarse_all = coarse_grid.reshape(-1, 256)
            y_tiles = (W_target_ref * inv_sc[:, None]).reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)
            w_tiles = w_mat.reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)

        if it + 1 < iters:
            # Closed-form optimal row scale refit (FP32 on MPS which lacks FP64, FP64 on CUDA/CPU)
            acc_dtype = torch.float32 if dev.type == "mps" else torch.float64
            q_d = W_recon.to(acc_dtype)
            t_d = W_target_ref.to(acc_dtype)
            wi_d = w_mat.to(acc_dtype)
            num = (wi_d * q_d * t_d).sum(dim=1)
            den = (wi_d * q_d * q_d).sum(dim=1)
            valid_sc = (den > 1e-18) & (num > 0)
            new_sc = torch.where(valid_sc, (num / torch.where(valid_sc, den, torch.ones_like(den))).to(torch.float32), row_scales)
            if scale_kind == FTQ_SCALE_FP16:
                new_sc = new_sc.clamp(max=65504.0).to(torch.float16).to(torch.float32)
            row_scales = torch.where(torch.isfinite(new_sc) & (new_sc > 0), new_sc, row_scales) * row_valid_mask

            if fb > 0 and final_u is not None:
                fhalf = 0.5 * ((1 << fb) - 1)
                tf = (final_u.to(acc_dtype) - fhalf)
                dnum = float((w_tiles.to(acc_dtype) * tf * (y_tiles.to(acc_dtype) - coarse_all.to(acc_dtype))).sum().item())
                dden = float((w_tiles.to(acc_dtype) * tf * tf).sum().item())
                if dden > 1e-12 and dnum > 0.0:
                    nd = max(0.50 * def_delta, min(2.00 * def_delta, dnum / dden))
                    delta = _snap_int8_fine_delta(nd) if use_i8_lut else nd

    # Pack tiles into exact FTQ1 wire layout
    states_np = final_states.cpu().numpy()
    u_np = final_u.reshape(-1, 16, 16).to(torch.uint8).cpu().numpy() if (fb > 0 and final_u is not None) else None
    payload = _pack_tiles_numpy(states_np, u_np, nc, fb).reshape(-1)

    sc_cpu = row_scales.cpu().numpy().astype(np.float32)
    if scale_kind == FTQ_SCALE_FP32:
        scales_buf = sc_cpu.astype("<f4").view(np.uint8).copy()
    else:
        scales_buf = np.clip(sc_cpu, 0.0, 65504.0).astype("<f2").view(np.uint8).copy()

    fmt = FtqFormat()
    _lib().ftq_format_init(ctypes.byref(fmt), rows, cols, rq)
    fmt.flags = flags
    fmt.lut_kind = int(lut_kind)
    fmt.scale_kind = int(scale_kind)
    fmt.fine_delta = float(delta) if fb > 0 else 0.0
    if use_custom_lut:
        fmt.lut_id = FTQ_LUT_ID_CUSTOM
        fmt.lut_version = FTQ_LUT_VER_CUSTOM
    else:
        fmt.lut_id = FTQ_LUT_ID_GAUSS_FIB
        fmt.lut_version = FTQ_LUT_VER_V1

    return Tensor(
        fmt=fmt,
        payload=payload,
        scales=scales_buf,
        lut=custom_lut_np,
        signs_in=signs_in_np,
        signs_out=signs_out_np,
        row_meta=None,
    )
