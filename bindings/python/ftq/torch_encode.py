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
    FTQ_DEFAULT_REFINE_ITERS,
    _refine_passes,
    FTQ_FLAG_CUSTOM_LUT,
    FTQ_LUT_ID_CUSTOM,
    FTQ_LUT_ID_GAUSS_FIB,
    FTQ_LUT_VER_CUSTOM,
    FTQ_LUT_VER_V1,
    FTQ_FLAG_ROT_BOTH_128,
    FTQ_FLAG_ROT_IN_128,
    FTQ_FLAG_ROT_OUT_128,
    FTQ_FLAG_ROW_TILE,
    FTQ_FLAG_VAR_RATE,
    FTQ_LUT_E2M1_1024,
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
    _builtin_lut_snapshot,
    _infer_custom_lut_kind,
    _lib,
    _normalize_custom_lut_np,
    _rate_q3,
    _validate_lut_id,
    ftq_default_lut_id,
    rate_info,
    default_lut_kind,
    default_lut_kind_for,
)
from .triton_viterbi import (
    _DYADIC_SCALE,
    _FTQ_FIB_HASH,
    _quant_fine_torch,
    pair_end_bits,
    pair_fresh_bits,
    viterbi_exact_batch,
)

# ---------------------------------------------------------------------------
# Multi-Dtype Dequantization (FP32 / FP16 / BF16 / FP8 / MXFP4 / NVFP4 -> FP32)
# ---------------------------------------------------------------------------

_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _to_f32_on(t: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
    if target_dev.type == "mps" and t.device.type != "mps" and t.is_floating_point() and t.element_size() == 1:
        return t.to(dtype=torch.float32).to(device=target_dev)
    return t.to(device=target_dev, dtype=torch.float32)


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
        block = 32 if fmt == "mxfp4" else 16
        scale_shape = (rows, (cols + block - 1) // block)
        if not isinstance(input_scale, torch.Tensor) or tuple(input_scale.shape) != scale_shape:
            raise ValueError(f"{fmt} requires block-{block} input_scale with shape {scale_shape}")
        if fmt == "mxfp4":
            if input_scale.dtype != torch.uint8:
                raise ValueError("mxfp4 requires E8M0 uint8 input_scale")
            if tensor_scale is not None:
                raise ValueError("mxfp4 does not accept tensor_scale")
        elif not input_scale.is_floating_point():
            raise ValueError("nvfp4 requires floating-point input_scale")
        if isinstance(tensor_scale, torch.Tensor) and tensor_scale.numel() != 1:
            raise ValueError("tensor_scale must be scalar")

        lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=weights.device)
        lo = lut[(weights & 0x0F).to(torch.int64)]
        hi = lut[((weights >> 4) & 0x0F).to(torch.int64)]
        w = torch.stack((lo, hi), dim=-1).reshape(rows, cols)
        if fmt == "mxfp4":
            # IEEE E8M0 exponent-only scale: 2^(e - 127)
            e8m0 = input_scale.to(device=weights.device, dtype=torch.int32)
            sc = torch.ldexp(torch.ones(e8m0.shape, dtype=torch.float32, device=weights.device), e8m0 - 127)
        else:
            sc = _to_f32_on(input_scale, weights.device)
        w = w * sc.repeat_interleave(block, dim=-1)[:, :cols]
        if isinstance(tensor_scale, torch.Tensor):
            w = w * _to_f32_on(tensor_scale, weights.device).reshape(())
        elif tensor_scale is not None:
            w = w * float(tensor_scale)
        return w.contiguous()

    if weights.ndim != 2:
        raise ValueError("weights must be a 2D tensor [rows, cols]")

    w = weights.to(torch.float32)
    if input_scale is not None:
        sc = _to_f32_on(input_scale, w.device)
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

_E2M1_DYADIC_I8 = np.array([0, 8, 16, 24, 32, 48, 64, 96], dtype=np.int8)
_E2M1_DYADIC_F32 = np.array([0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5], dtype=np.float32)


def _is_lut_int8(lut_kind: int) -> bool:
    return lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512)


def _is_lut_e2m1(lut_kind: int) -> bool:
    return lut_kind == FTQ_LUT_E2M1_1024


def _is_lut_dyadic_i8_grid(lut_kind: int) -> bool:
    return _is_lut_int8(lut_kind) or _is_lut_e2m1(lut_kind)


def _lut_entries(lut_kind: int) -> int:
    if lut_kind in (FTQ_LUT_INT8_1024, FTQ_LUT_FP16_1024, FTQ_LUT_E2M1_1024):
        return FTQ_LUT_FIB1024
    if lut_kind in (FTQ_LUT_INT8_512, FTQ_LUT_FP16_512):
        return FTQ_LUT_FIB512
    raise ValueError(f"unsupported lut_kind={lut_kind}")


def _snap_to_e2m1_dyadic_code_np(x: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy mirror of C `ftq_internal::snap_to_e2m1_dyadic_code`."""
    xf = np.asarray(x, dtype=np.float32)
    pos = xf > np.float32(0.0625)
    return (
        pos.astype(np.uint8)
        + (pos & (xf >= np.float32(0.1875))).astype(np.uint8)
        + (pos & (xf >= np.float32(0.3125))).astype(np.uint8)
        + (pos & (xf >= np.float32(0.4375))).astype(np.uint8)
        + (pos & (xf >= np.float32(0.6250))).astype(np.uint8)
        + (pos & (xf >= np.float32(0.8750))).astype(np.uint8)
        + (pos & (xf >= np.float32(1.2500))).astype(np.uint8)
    )


def _unpack_lut_bytes(
    raw_u8: np.ndarray, lut_kind: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack canonical raw uint8 LUT bytes into (a_f32, b_f32, qa_i8, qb_i8)."""
    M = _lut_entries(lut_kind)
    if _is_lut_e2m1(lut_kind):
        u8 = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(M)
        ca = u8 & np.uint8(0x07)
        cb = (u8 >> np.uint8(4)) & np.uint8(0x07)
        qa = _E2M1_DYADIC_I8[ca].copy()
        qb = _E2M1_DYADIC_I8[cb].copy()
        a = _E2M1_DYADIC_F32[ca].copy()
        b = _E2M1_DYADIC_F32[cb].copy()
        return a, b, qa, qb
    if _is_lut_int8(lut_kind):
        pairs = np.ascontiguousarray(raw_u8, dtype=np.uint8).view(np.int8).reshape(M, 2)
        qa = pairs[:, 0].copy()
        qb = pairs[:, 1].copy()
        a = qa.astype(np.float32) * _DYADIC_SCALE
        b = qb.astype(np.float32) * _DYADIC_SCALE
        return a, b, qa, qb
    f16 = np.ascontiguousarray(raw_u8, dtype=np.uint8).view("<f2").reshape(M, 2).astype(np.float32)
    a, b = np.abs(f16[:, 0]).copy(), np.abs(f16[:, 1]).copy()
    qa = np.clip(np.rint(a * 64.0), 0, 127).astype(np.int8)
    qb = np.clip(np.rint(b * 64.0), 0, 127).astype(np.int8)
    return a, b, qa, qb


def _snap_int8_fine_delta(d_dyadic: float) -> float:
    hs = max(1, min(63, int(round(d_dyadic * 32.0))))
    return float(2 * hs) * _DYADIC_SCALE


def _get_builtin_lut(
    lut_kind: int,
    lut_id: int = 0,
    lut_version: int = FTQ_LUT_VER_V1,
    *,
    flags: int = 0,
    rate_q3: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read canonical built-in LUT directly from libftq so CPU/GPU/Torch stay 100% identical."""
    _ = _lut_entries(lut_kind)
    resolved_id = ftq_default_lut_id(lut_kind, flags, rate_q3) if int(lut_id) == 0 else int(lut_id)
    raw_u8 = _builtin_lut_snapshot(int(lut_kind), resolved_id, int(lut_version))
    return _unpack_lut_bytes(raw_u8, int(lut_kind))


def _row_rms(
    weights: torch.Tensor,
    amax: torch.Tensor,
    importance: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rescale extreme rows before squaring to keep FP32 sums representable."""
    extreme = (amax > 2.0**40) | ((amax > 0) & (amax < 2.0**-60))
    normalizer = None
    if bool(extreme.any()):
        normalizer = torch.where(extreme, amax, 1.0)
        weights = weights / normalizer[:, None]
    squared = weights.square()
    if importance is None:
        mean_squared = squared.mean(dim=1)
    else:
        mean_squared = (squared * importance[None, :]).sum(dim=1) / importance.sum().clamp_min(1e-12)
    rms = mean_squared.sqrt()
    return rms if normalizer is None else rms * normalizer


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

    if _is_lut_e2m1(lut_kind):
        mx = float(max(float(raw_a.max()), float(raw_b.max())))
        ss = float(np.sum(raw_a.astype(np.float64) ** 2) + np.sum(raw_b.astype(np.float64) ** 2))
        raw_rms = math.sqrt(ss / float(2 * M)) if (M > 0 and ss > 0.0) else 1.0
        gauss_e2m1_scale = 0.25 * 2.053386
        inv_q = np.float32(max(1.5 / mx, gauss_e2m1_scale / raw_rms)) if mx > 0.0 else np.float32(0.0)
        ca = _snap_to_e2m1_dyadic_code_np(raw_a.astype(np.float32) * inv_q)
        cb = _snap_to_e2m1_dyadic_code_np(raw_b.astype(np.float32) * inv_q)
        raw_u8 = (ca | (cb << np.uint8(4))).astype(np.uint8).copy()
        a, b, qa, qb = _unpack_lut_bytes(raw_u8, lut_kind)
        return a, b, qa, qb, raw_u8
    elif _is_lut_int8(lut_kind):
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


def _resolve_encode_lut(
    *,
    lut_kind: Optional[int],
    lut_id: int = 0,
    flags: int = 0,
    rate_q3: int = 16,
    fit_custom_lut: bool = False,
    custom_lut: Optional[Union[np.ndarray, torch.Tensor]] = None,
    stored_weights: Optional[torch.Tensor] = None,
    valid_r: int = 0,
    valid_c: int = 0,
    amax: Optional[torch.Tensor] = None,
) -> Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Resolve `(lut_kind, lut_id, lut_version, a, b, qa, qb, custom_lut_np)` for `encode_torch`."""
    if fit_custom_lut and custom_lut is not None:
        raise ValueError("fit_custom_lut=True and custom_lut=... are mutually exclusive")
    lid = _validate_lut_id(lut_id)
    raw_custom_in = (
        custom_lut.detach().cpu().numpy() if isinstance(custom_lut, torch.Tensor) else custom_lut
    )
    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        resolved_kind = (
            _infer_custom_lut_kind(raw_custom_in) if raw_custom_in is not None else default_lut_kind_for(flags, rate_q3)
        )
    else:
        resolved_kind = int(lut_kind)
    _ = _lut_entries(resolved_kind)

    use_custom = fit_custom_lut or (raw_custom_in is not None)
    if use_custom:
        if lid != 0:
            raise ValueError("lut_id must be 0 when fit_custom_lut=True or custom_lut is provided")
        if raw_custom_in is not None:
            custom_lut_np = _normalize_custom_lut_np(raw_custom_in, resolved_kind)
            la, lb, lqa, lqb = _unpack_lut_bytes(custom_lut_np, resolved_kind)
        else:
            if stored_weights is None or amax is None:
                raise ValueError("stored_weights and amax are required when fit_custom_lut=True")
            valid_weights = stored_weights[:valid_r, :valid_c]
            init_rms = _row_rms(valid_weights, amax[:valid_r])
            la, lb, lqa, lqb, custom_lut_np = _fit_custom_lut_torch(
                stored_weights, valid_r, valid_c, init_rms, resolved_kind
            )
        return resolved_kind, FTQ_LUT_ID_CUSTOM, FTQ_LUT_VER_CUSTOM, la, lb, lqa, lqb, custom_lut_np

    eff_flags = int(flags) & ~FTQ_FLAG_CUSTOM_LUT
    resolved_id = ftq_default_lut_id(resolved_kind, eff_flags, rate_q3) if lid == 0 else lid
    resolved_ver = FTQ_LUT_VER_V1
    la, lb, lqa, lqb = _get_builtin_lut(
        resolved_kind, resolved_id, resolved_ver, flags=eff_flags, rate_q3=rate_q3
    )
    return resolved_kind, resolved_id, resolved_ver, la, lb, lqa, lqb, None


def _factor_ldlq_torch(
    H: torch.Tensor, tile_cols: int = 16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reverse-index Cholesky H = U D U^T in FP64 with descending tile-column trace order."""
    orig_dev = H.device
    calc_dev = torch.device("cpu") if orig_dev.type == "mps" else orig_dev
    pc = H.shape[0]
    tiles_per_row = pc // tile_cols
    # Two-step cast: MPS rejects direct .to(device="cpu", dtype=torch.float64) with "Undefined type Double".
    Hd = H.to(device=calc_dev).to(dtype=torch.float64)
    Hd = 0.5 * (Hd + Hd.T)
    diag = Hd.diagonal()
    diag_mean = float(diag.mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        diag_mean = 1.0
    damp = 1e-2 * diag_mean
    # Order tile columns by descending Hessian diagonal trace before reverse Cholesky
    tile_col_trace = diag.reshape(tiles_per_row, tile_cols).sum(dim=1)
    tile_col_order_cpu = torch.argsort(tile_col_trace.to("cpu"), descending=True, stable=True)
    tile_col_order_calc = tile_col_order_cpu.to(device=calc_dev, dtype=torch.long)
    col_perm_calc = (
        tile_col_order_calc[:, None] * tile_cols + torch.arange(tile_cols, device=calc_dev, dtype=torch.long)[None, :]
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

def _pack_fine_planes_numpy(
    out: np.ndarray,
    off: int,
    u_np: np.ndarray,  # uint8 [B, G, 16]
    fb: int,
) -> None:
    """Pack plane-major fine sub-planes into `out[:, off:]` (works for G=16 or G=8 groups)."""
    B, n_groups, _ = u_np.shape
    u = u_np.astype(np.uint32)
    n2 = n_groups * 2
    n4 = n_groups * 4
    if fb == 1:
        shifts = np.arange(16, dtype=np.uint32)
        b1 = np.bitwise_or.reduce((u & 1) << shifts[None, None, :], axis=-1).astype("<u2")
        out[:, off : off + n2] = b1.view(np.uint8).reshape(B, n2)
    elif fb == 2:
        shifts = 2 * np.arange(16, dtype=np.uint32)
        b2 = np.bitwise_or.reduce((u & 3) << shifts[None, None, :], axis=-1).astype("<u4")
        out[:, off : off + n4] = b2.view(np.uint8).reshape(B, n4)
    elif fb == 3:
        s2 = 2 * np.arange(16, dtype=np.uint32)
        s1 = np.arange(16, dtype=np.uint32)
        b2 = np.bitwise_or.reduce((u & 3) << s2[None, None, :], axis=-1).astype("<u4")
        b1 = np.bitwise_or.reduce(((u >> 2) & 1) << s1[None, None, :], axis=-1).astype("<u2")
        out[:, off : off + n4] = b2.view(np.uint8).reshape(B, n4)
        out[:, off + n4 : off + n4 + n2] = b1.view(np.uint8).reshape(B, n2)
    elif fb == 4:
        s4 = 4 * np.arange(8, dtype=np.uint32)
        lo = np.bitwise_or.reduce((u[:, :, :8] & 15) << s4[None, None, :], axis=-1).astype("<u4")
        hi = np.bitwise_or.reduce((u[:, :, 8:] & 15) << s4[None, None, :], axis=-1).astype("<u4")
        out[:, off : off + n4] = lo.view(np.uint8).reshape(B, n4)
        out[:, off + n4 : off + 2 * n4] = hi.view(np.uint8).reshape(B, n4)
    elif fb == 5:
        s4 = 4 * np.arange(8, dtype=np.uint32)
        s1 = np.arange(16, dtype=np.uint32)
        lo = np.bitwise_or.reduce((u[:, :, :8] & 15) << s4[None, None, :], axis=-1).astype("<u4")
        hi = np.bitwise_or.reduce((u[:, :, 8:] & 15) << s4[None, None, :], axis=-1).astype("<u4")
        b1 = np.bitwise_or.reduce(((u >> 4) & 1) << s1[None, None, :], axis=-1).astype("<u2")
        out[:, off : off + n4] = lo.view(np.uint8).reshape(B, n4)
        out[:, off + n4 : off + 2 * n4] = hi.view(np.uint8).reshape(B, n4)
        out[:, off + 2 * n4 : off + 2 * n4 + n2] = b1.view(np.uint8).reshape(B, n2)
    else:  # fb == 6
        s4 = 4 * np.arange(8, dtype=np.uint32)
        s2 = 2 * np.arange(16, dtype=np.uint32)
        lo = np.bitwise_or.reduce((u[:, :, :8] & 15) << s4[None, None, :], axis=-1).astype("<u4")
        hi = np.bitwise_or.reduce((u[:, :, 8:] & 15) << s4[None, None, :], axis=-1).astype("<u4")
        b2 = np.bitwise_or.reduce(((u >> 4) & 3) << s2[None, None, :], axis=-1).astype("<u4")
        out[:, off : off + n4] = lo.view(np.uint8).reshape(B, n4)
        out[:, off + n4 : off + 2 * n4] = hi.view(np.uint8).reshape(B, n4)
        out[:, off + 2 * n4 : off + 3 * n4] = b2.view(np.uint8).reshape(B, n4)


def _pack_tiles_numpy(
    states_np: np.ndarray,  # int32 [B, 128]
    u_np: Optional[np.ndarray],  # uint8 [B, 16, 16] or None
    nc: int,
    fb: int,
) -> np.ndarray:
    """Pack B 16x16 tiles into exact FTQ1 wire layout [B, tile_bytes] uint8."""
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
        _pack_fine_planes_numpy(out, 4 * coarse_words, u_np, fb)
    return out


def _pack_row_tiles_numpy(
    states_np: np.ndarray,  # int32 [B, 64]
    u_np: Optional[np.ndarray],  # uint8 [B, 8, 16] or None
    nc: int,
    fb: int,
) -> np.ndarray:
    """Pack B 1x128 row-trellis tiles into exact FTQ1 wire layout [B, nc + 16*fb] uint8."""
    B = states_np.shape[0]
    tile_bytes = nc + 16 * fb
    out = np.zeros((B, tile_bytes), dtype=np.uint8)

    # 1. Pack coarse MSB-first bitstream across 64 steps into nc bytes
    ends = pair_end_bits(nc, n_pairs=64)
    prev_end = 0
    bit_pos = 0
    for j in range(64):
        f = ends[j] - prev_end
        prev_end = ends[j]
        fresh = (states_np[:, j].astype(np.uint32)) & np.uint32((1 << f) - 1)
        for b in range(f - 1, -1, -1):
            bit = ((fresh >> np.uint32(b)) & np.uint32(1)).astype(np.uint8)
            out[:, bit_pos >> 3] |= bit << np.uint8(7 - (bit_pos & 7))
            bit_pos += 1

    # 2. Pack plane-major fine sub-planes across 8 groups of 16 columns
    if fb > 0 and u_np is not None:
        _pack_fine_planes_numpy(out, nc, u_np, fb)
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
    hadamard: bool = False,
    rot_in: Optional[bool] = None,
    rot_out: Optional[bool] = None,
    row_tile: bool = False,
    lut_kind: Optional[int] = None,
    lut_id: int = 0,
    scale_kind: int = FTQ_SCALE_FP16,
    fit_custom_lut: bool = False,
    custom_lut: Optional[Union[np.ndarray, torch.Tensor]] = None,
    importance: Optional[torch.Tensor] = None,
    refine_iters: int = FTQ_DEFAULT_REFINE_ITERS,
    sign_seed: int = 0x243F6A8885A308D3,
    input_scale: Optional[torch.Tensor] = None,
    input_format: Optional[str] = None,
    block_size: Optional[Tuple[int, int]] = None,
    tensor_scale: Optional[Union[float, torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    tile_batch_size: int = 256,
    final_cuts: int = 1,
    refit_fine_delta: bool = True,
    use_triton: Optional[bool] = None,
) -> Tensor:
    """Encode a PyTorch weight matrix (FP32/FP16/BF16/FP8/MXFP4/NVFP4) into a bit-exact `ftq.Tensor`.

    Automatically uses fused Triton CUDA kernels on NVIDIA GPUs when Triton is installed,
    and vectorized PyTorch GPU kernels on Apple Silicon MPS (or CPU fallback).

    final_cuts searches 1, 2 or 4 phase-aligned starts only on the retained
    pass, keeping scale fitting single-cut. The tile with the smallest
    weighted reconstruction error wins. Set refit_fine_delta=False to keep
    the initial step of the selected LUT throughout scale fitting.
    """
    if type(final_cuts) is not int or final_cuts not in (1, 2, 4):
        raise ValueError("final_cuts must be 1, 2 or 4")
    if not isinstance(refit_fine_delta, bool):
        raise ValueError("refit_fine_delta must be a bool")
    iters = _refine_passes(refine_iters)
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

    w_dev = (
        _to_f32_on(weights, dev)
        if (dev.type == "mps" and input_format is None and weights.device.type != "mps"
            and weights.is_floating_point() and weights.element_size() == 1)
        else weights.to(dev)
    )
    W_in = dequantize_input_to_f32(
        w_dev,
        input_scale=input_scale,
        input_format=input_format,
        block_size=block_size,
        tensor_scale=tensor_scale,
    )
    if not bool(torch.isfinite(W_in).all()):
        raise ValueError("weights contain non-finite (NaN/Inf) values")

    rows, cols = int(W_in.shape[0]), int(W_in.shape[1])
    if rows == 0 or cols == 0:
        raise ValueError("weights must have positive dimensions")
    rq = 16 if (bpw is None and rate_q3 is None) else _rate_q3(bpw, rate_q3)
    if fit_custom_lut and custom_lut is not None:
        raise ValueError("fit_custom_lut=True and custom_lut=... are mutually exclusive")
    lid = _validate_lut_id(lut_id)
    use_custom_lut = fit_custom_lut or (custom_lut is not None)
    if use_custom_lut and lid != 0:
        raise ValueError("lut_id must be 0 when fit_custom_lut=True or custom_lut is provided")
    spec = rate_info(rate_q3=rq)
    nc, fb = int(spec.nc), int(spec.fine_bits)
    use_rot_in = hadamard if rot_in is None else bool(rot_in)
    use_rot_out = (False if row_tile else hadamard) if rot_out is None else bool(rot_out)
    if row_tile and use_rot_out:
        raise ValueError("row_tile=True is incompatible with rot_out=True")
    flags = 0
    if use_rot_in:
        flags |= FTQ_FLAG_ROT_IN_128
    if use_rot_out:
        flags |= FTQ_FLAG_ROT_OUT_128
    if use_custom_lut:
        flags |= FTQ_FLAG_CUSTOM_LUT
    if row_tile:
        flags |= FTQ_FLAG_ROW_TILE
    raw_custom_probe = (
        custom_lut.detach().cpu().numpy() if isinstance(custom_lut, torch.Tensor) else custom_lut
    )
    if lut_kind is None or int(lut_kind) == FTQ_LUT_DEFAULT:
        lut_kind = (
            _infer_custom_lut_kind(raw_custom_probe) if raw_custom_probe is not None else default_lut_kind_for(flags, rq)
        )
    else:
        lut_kind = int(lut_kind)
    _ = _lut_entries(lut_kind)

    rmult = 1 if row_tile else (128 if use_rot_out else 16)
    cmult = 128 if (row_tile or use_rot_in) else 16
    pr = ((rows + rmult - 1) // rmult) * rmult
    pc = ((cols + cmult - 1) // cmult) * cmult
    tile_rows = pr if row_tile else (pr // 16)
    tile_col_dim = 128 if row_tile else 16
    tiles_per_row = pc // tile_col_dim
    n_pairs = 64 if row_tile else 128
    tile_elems = 2 * n_pairs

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
        if importance.shape not in ((cols,), (cols, cols)):
            raise ValueError("importance must have shape (cols,) or (cols, cols)")
        # MPS can flush subnormals before the peak reduction. Normalize the
        # diagonal on CPU before upload, and only move a dense GPU Hessian
        # back to CPU if its diagonal peak is itself subnormal.
        imp_t = importance.to(dtype=torch.float32)
        if not bool(torch.isfinite(imp_t).all()):
            raise ValueError("importance contains non-finite values")
        diag = imp_t if imp_t.ndim == 1 else imp_t.diagonal()
        if imp_t.device.type == "mps":
            diag = diag.cpu()
        if bool((diag < 0).any()):
            raise ValueError("diagonal importance must be non-negative")
        peak = float(diag.amax().item())
        if imp_t.ndim == 1:
            imp_t = diag
        elif 0.0 < peak < torch.finfo(torch.float32).tiny:
            imp_t = imp_t.cpu()
        if peak >= 2.0 or 0.0 < peak < 1.0:
            imp_t = imp_t / math.ldexp(1.0, math.frexp(peak)[1] - 1)
        if imp_t.ndim == 1:
            col_imp[:cols] = torch.where(diag == 0, 1e-6, imp_t.clamp_min(torch.finfo(imp_t.dtype).tiny)).to(dev)
            if use_rot_in:
                col_imp[cols:] = 1e-6
                col_imp = col_imp.reshape(pc // 128, 128).mean(dim=1, keepdim=True).expand(-1, 128).reshape(pc).clone()
        else:
            H_use = torch.zeros((pc, pc), dtype=torch.float32, device=dev)
            H_use[:cols, :cols] = imp_t.to(dev)
            if use_rot_in:
                H_use = _fwht128_rows(H_use, signs_in_t)
                H_use = _fwht128_cols(H_use, signs_in_t)
            col_imp, U_ldlq, ldlq_tile_col_order, ldlq_col_perm = _factor_ldlq_torch(H_use, tile_cols=tile_col_dim)
            if not use_rot_in and pc > cols:
                col_imp[cols:] = 0.0

    row_valid_mask = torch.ones((pr,), dtype=torch.float32, device=dev)
    if not use_rot_out and pr > rows:
        row_valid_mask[rows:] = 0.0

    valid_r = pr if use_rot_out else rows
    valid_c = pc if use_rot_in else cols
    amax = stored_weights.abs().amax(dim=1)
    if not bool(torch.isfinite(amax).all()):
        raise ValueError("rotated weights contain non-finite values")

    lut_kind, resolved_lut_id, resolved_lut_ver, la, lb, lqa, lqb, custom_lut_np = _resolve_encode_lut(
        lut_kind=lut_kind,
        lut_id=lid,
        flags=flags,
        rate_q3=rq,
        fit_custom_lut=fit_custom_lut,
        custom_lut=custom_lut,
        stored_weights=stored_weights,
        valid_r=valid_r,
        valid_c=valid_c,
        amax=amax,
    )
    use_i8_lut = _is_lut_dyadic_i8_grid(lut_kind)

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
    if use_i8_lut and fb:
        q0_all = torch.where(s0_all, -lut_a_i8[m_all].to(torch.int32), lut_a_i8[m_all].to(torch.int32))
        q1_all = torch.where(s1_all, -lut_b_i8[m_all].to(torch.int32), lut_b_i8[m_all].to(torch.int32))
    lut_rms = float(torch.sqrt(0.5 * (v0_all.square().mean() + v1_all.square().mean())).item())
    lut_max = float(max(lut_a.max().item(), lut_b.max().item(), 1e-6))

    def_delta = float(spec.default_delta)
    if fb > 0:
        if use_i8_lut:
            def_delta = _snap_int8_fine_delta(def_delta * lut_rms)
        elif use_custom_lut and lut_rms > 0.0:
            def_delta = def_delta * lut_rms
    delta = def_delta

    # Initial row scales
    row_scales = _row_rms(stored_weights, amax, col_imp) / max(lut_rms, 1e-12)
    row_scales = row_scales * row_valid_mask
    if flags & FTQ_FLAG_ROT_BOTH_128 == 0:
        max_span = lut_max + (0.5 * ((1 << fb) - 1) * delta if fb > 0 else 0.0)
        need_prot = (amax > 2.0 * max_span * row_scales) & (row_valid_mask > 0)
        if max_span > 0.0:
            row_scales = torch.where(need_prot, amax / (1.5 * max_span), row_scales)
    if scale_kind == FTQ_SCALE_FP16:
        row_scales = row_scales.clamp(max=65504.0).to(torch.float16).to(torch.float32)
    if not bool(torch.isfinite(row_scales).all()):
        raise ValueError("weights produce non-finite row scales")

    tile_batch_size = int(tile_batch_size)
    if tile_batch_size <= 0:
        raise ValueError(f"tile_batch_size must be >= 1, got {tile_batch_size}")

    def reconstruct(states, y, step):
        idx = states.to(torch.int64)
        coarse = torch.stack((v0_all[idx], v1_all[idx]), dim=-1).reshape_as(y)
        if not fb:
            return coarse, coarse, None
        # FP16 LUTs do not use integer bounds or require an integer gather.
        qc = torch.stack((q0_all[idx], q1_all[idx]), dim=-1).reshape_as(y) if use_i8_lut else None
        recon, codes = _quant_fine_torch(coarse, y, fb, step, use_i8_lut, qc)
        return coarse, recon, codes

    def encode_tiles_chunked(y_tiles: torch.Tensor, w_tiles: torch.Tensor, cur_delta: float,
                             band_scales: torch.Tensor):
        total = y_tiles.shape[0]
        all_states = torch.empty((total, n_pairs), dtype=torch.int32, device=dev)
        cuts = final_cuts if it + 1 == iters else 1
        for start in range(0, total, tile_batch_size):
            stop = min(total, start + tile_batch_size)
            y, w = y_tiles[start:stop], w_tiles[start:stop]
            if cuts > 1:
                # A strip contains one tile per row group. A dense batch
                # contains tiles_per_row consecutive tiles per row group.
                per_group = tiles_per_row if U_ldlq is None else 1
                groups = torch.arange(start, stop, device=dev) // per_group
                scales = band_scales.reshape(-1, 1 if row_tile else 16)[groups].unsqueeze(-1)
            for cut in range(cuts):
                # Fresh-bit widths repeat every eight pairs at all rates.
                offset = cut * (n_pairs // cuts)
                states = viterbi_exact_batch(
                    y.roll(-2 * offset, 1) if offset else y,
                    w.roll(-2 * offset, 1) if offset else w,
                    lut_a, lut_b, lut_a_i8, lut_b_i8,
                    nc, fb, cur_delta, use_i8_lut, use_triton=use_triton, n_pairs=n_pairs,
                )
                if offset:
                    states = states.roll(offset, 1)
                if cuts > 1:
                    _, approx, _ = reconstruct(states, y, cur_delta)
                    err = (y - approx).reshape(stop - start, -1, tile_col_dim) * scales
                    score = (err.square().reshape_as(w) * w).sum(dim=1)
                    if cut:
                        take = score < best_score
                        states = torch.where(take[:, None], states, best_states)
                        score = torch.where(take, score, best_score)
                    best_score = score
                best_states = states
            all_states[start:stop] = best_states
        return (all_states, *reconstruct(all_states, y_tiles, cur_delta))

    final_states = None
    final_u = None

    for it in range(iters):
        positive_scales = row_scales > 0
        tiny_scales = positive_scales & (row_scales < torch.finfo(torch.float32).tiny)
        reciprocal_scales = positive_scales & ~tiny_scales
        inv_sc = torch.where(reciprocal_scales, torch.where(reciprocal_scales, row_scales, 1.0).reciprocal(), 0.0)
        # A subnormal scale can be representable even when its reciprocal overflows.
        divisor = torch.where(tiny_scales, row_scales, 1.0) if bool(tiny_scales.any()) else None

        def normalize_rows(weights: torch.Tensor) -> torch.Tensor:
            norm = weights * inv_sc[:, None]
            if divisor is not None:
                norm = torch.where(tiny_scales[:, None], weights / divisor[:, None], norm)
            return norm

        w_mat = col_imp[None, :].expand(pr, pc) * row_valid_mask[:, None]

        if U_ldlq is None:
            # All tile columns independent -> batch ALL tiles across the whole matrix!
            y_full = normalize_rows(stored_weights)
            if row_tile:
                y_tiles = y_full.reshape(pr, tiles_per_row, 128).reshape(-1, 128)
                w_tiles = w_mat.reshape(pr, tiles_per_row, 128).reshape(-1, 128)
                st_all, coarse_all, recon_all, u_all = encode_tiles_chunked(y_tiles, w_tiles, delta, row_scales)
                W_recon = recon_all.reshape(pr, tiles_per_row, 128).reshape(pr, pc)
            else:
                y_tiles = y_full.reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)
                w_tiles = w_mat.reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)
                st_all, coarse_all, recon_all, u_all = encode_tiles_chunked(y_tiles, w_tiles, delta, row_scales)
                W_recon = recon_all.reshape(tile_rows, tiles_per_row, 16, 16).permute(0, 2, 1, 3).reshape(pr, pc)
            W_target_ref = stored_weights
            final_states = st_all
            final_u = u_all
        else:
            # Tile-column reverse-Cholesky LDLQ (descending tile-col trace order) with GPU addmm_ error feedback
            assert ldlq_tile_col_order is not None and ldlq_col_perm is not None
            inv_col_perm = torch.argsort(ldlq_col_perm)
            stored_weights_ordered = stored_weights.index_select(1, ldlq_col_perm)
            W_work_ord = stored_weights_ordered.clone()
            st_grid = torch.empty((tile_rows, tiles_per_row, n_pairs), dtype=torch.int32, device=dev)
            u_grid = torch.empty((tile_rows, tiles_per_row, tile_elems), dtype=torch.int32, device=dev) if fb > 0 else None
            coarse_grid = torch.empty((tile_rows, tiles_per_row, tile_elems), dtype=torch.float32, device=dev)
            W_recon = torch.empty((pr, pc), dtype=torch.float32, device=dev)
            for pos, tc in enumerate(ldlq_tile_col_order.tolist()):
                p0, p1 = pos * tile_col_dim, (pos + 1) * tile_col_dim
                c0, c1 = tc * tile_col_dim, (tc + 1) * tile_col_dim
                y_strip = normalize_rows(W_work_ord[:, p0:p1]).reshape(tile_rows, tile_elems)
                w_strip = w_mat[:, c0:c1].reshape(tile_rows, tile_elems)
                st_s, c_s, rec_s, u_s = encode_tiles_chunked(y_strip, w_strip, delta, row_scales)
                st_grid[:, tc, :] = st_s
                if u_grid is not None:
                    u_grid[:, tc, :] = u_s
                coarse_grid[:, tc, :] = c_s
                rec_2d = rec_s.reshape(pr, tile_col_dim)
                W_recon[:, c0:c1] = rec_2d
                if p1 < pc:
                    err = stored_weights_ordered[:, p0:p1] - rec_2d * row_scales[:, None]
                    W_work_ord[:, p1:].addmm_(err, U_ldlq[p0:p1, p1:])
            W_target_ref = W_work_ord.index_select(1, inv_col_perm)
            final_states = st_grid.reshape(-1, n_pairs)
            final_u = u_grid.reshape(-1, tile_elems) if u_grid is not None else None
            coarse_all = coarse_grid.reshape(-1, tile_elems)
            if row_tile:
                y_tiles = normalize_rows(W_target_ref).reshape(pr, tiles_per_row, 128).reshape(-1, 128)
                w_tiles = w_mat.reshape(pr, tiles_per_row, 128).reshape(-1, 128)
            else:
                y_tiles = normalize_rows(W_target_ref).reshape(tile_rows, 16, tiles_per_row, 16).permute(0, 2, 1, 3).reshape(-1, 256)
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

            if refit_fine_delta and fb > 0 and final_u is not None:
                fhalf = 0.5 * ((1 << fb) - 1)
                tf = (final_u.to(acc_dtype) - fhalf)
                dnum = float((w_tiles.to(acc_dtype) * tf * (y_tiles.to(acc_dtype) - coarse_all.to(acc_dtype))).sum().item())
                dden = float((w_tiles.to(acc_dtype) * tf * tf).sum().item())
                if dden > 1e-12 and dnum > 0.0:
                    nd = max(0.50 * def_delta, min(2.00 * def_delta, dnum / dden))
                    delta = _snap_int8_fine_delta(nd) if use_i8_lut else nd

    # A single clipped peak barely affects a wide row's least-squares fit.
    # Retry only affected bands, accepting a complete band (including codes
    # and scales) only if the physical weighted reconstruction improves.
    if U_ldlq is None and not row_tile and tiles_per_row > 16 and iters > 2:
        loss = ((stored_weights - W_recon * row_scales[:, None]) * w_mat.sqrt()).square()
        peak = torch.where(w_mat > 0, stored_weights.abs(), 0.0).amax(dim=1)
        span = lut_max + 0.5 * ((1 << fb) - 1) * delta
        wider = 1.125 * (peak / span)
        if scale_kind == FTQ_SCALE_FP16:
            wider = wider.clamp(max=65504.0).half().float()
        retry = (loss.amax(dim=1) > 0.25 * loss.sum(dim=1)) & (wider > row_scales) & wider.isfinite()
        bands = retry.view(-1, 16).any(dim=1).nonzero().flatten()
        if bands.numel():
            trial = torch.where(retry, wider, row_scales).view(-1, 16)[bands]
            target = stored_weights.view(-1, 16, pc)[bands]
            weights = w_mat.reshape(-1, 16, pc)[bands]
            norm = target / torch.where(trial > 0, trial, 1.0).unsqueeze(-1)

            def tiled(x):
                return x.reshape(-1, 16, tiles_per_row, 16).transpose(1, 2).reshape(-1, 256)

            states, _, rec, codes = encode_tiles_chunked(tiled(norm), tiled(weights), delta, trial)
            rec = rec.reshape(-1, tiles_per_row, 16, 16).transpose(1, 2).reshape_as(target)
            new_loss = ((target - rec * trial.unsqueeze(-1)) * weights.sqrt()).square().sum((1, 2))
            take = new_loss < loss.view(-1, 16, pc)[bands].sum((1, 2))
            ids = bands[take]
            row_scales.view(-1, 16)[ids] = trial[take]
            final_states.view(tile_rows, -1)[ids] = states.reshape(len(bands), -1)[take]
            if final_u is not None:
                final_u.view(tile_rows, -1)[ids] = codes.reshape(len(bands), -1)[take]

    # Pack tiles into exact FTQ1 wire layout
    states_np = final_states.cpu().numpy()
    if row_tile:
        u_np = final_u.reshape(-1, 8, 16).to(torch.uint8).cpu().numpy() if (fb > 0 and final_u is not None) else None
        payload = _pack_row_tiles_numpy(states_np, u_np, nc, fb).reshape(-1)
    else:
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
        fmt.lut_id = int(resolved_lut_id)
        fmt.lut_version = int(resolved_lut_ver)

    return Tensor(
        fmt=fmt,
        payload=payload,
        scales=scales_buf,
        lut=custom_lut_np,
        signs_in=signs_in_np,
        signs_out=signs_out_np,
        row_meta=None,
    )
