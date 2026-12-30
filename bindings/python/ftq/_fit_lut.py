# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""Offline least-squares refinement for the FP16 pair table."""

import math

import torch

from .triton_viterbi import _FTQ_FIB_HASH


@torch.no_grad()
def refine_lut(
    weights: torch.Tensor,
    scales: torch.Tensor,
    states: torch.Tensor,
    fine: torch.Tensor,
    delta: float,
    lut: torch.Tensor,
    *,
    fine_bits: int,
    round_to_half: bool = True,
) -> torch.Tensor:
    """Fit a candidate FP16_1024 LUT from fixed native tile assignments.

    Inputs use the stored matrix orientation, row-major 16×16 tiles,
    and no padding. The caller can re-encode with the candidate LUT and
    compare decoded error with the original wire. Iterative optimizers may
    keep an FP32 master copy and round only when constructing a wire.
    """
    if weights.ndim != 2 or any(dim == 0 or dim % 16 for dim in weights.shape):
        raise ValueError("LUT refinement requires nonempty 16×16-aligned weights")
    n_rows, n_cols = weights.shape
    tile_rows, tile_cols = n_rows // 16, n_cols // 16
    n_tiles = tile_rows * tile_cols
    if (
        scales.shape != (n_rows,)
        or states.shape != (n_tiles, 128)
        or fine.shape != (n_tiles, 256)
        or lut.shape != (1024, 2)
    ):
        raise ValueError("LUT refinement inputs do not match the native tile layout")
    if fine_bits not in (1, 2) or not math.isfinite(delta) or delta <= 0:
        raise ValueError("LUT refinement requires one or two fine bits and a positive finite step")

    device = weights.device
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    original = lut.to(dtype=acc_dtype)
    row_scales = scales.to(dtype=acc_dtype)
    numerator = torch.zeros_like(original)
    denominator = torch.zeros(1024, dtype=acc_dtype, device=device)
    fine_half = ((1 << fine_bits) - 1) * 0.5
    # Bound temporary memory by processing contiguous tile rows.
    rows_per_batch = max(1, 4096 // tile_cols)
    for start in range(0, tile_rows, rows_per_batch):
        end = min(start + rows_per_batch, tile_rows)
        block = slice(start * tile_cols, end * tile_cols)
        h = (states[block].to(torch.int64) * _FTQ_FIB_HASH) & 0xFFFFFFFF
        indices = (h >> 21) & 1023
        signs = torch.stack(((h >> 15) & 1, (h >> 31) & 1), dim=-1).to(acc_dtype)
        signs = 1.0 - 2.0 * signs

        original_rows = slice(16 * start, 16 * end)
        target = weights[original_rows].reshape(-1, 16, tile_cols, 16)
        target = target.permute(0, 2, 1, 3).reshape(-1, 128, 2).to(acc_dtype)
        s = row_scales[original_rows].reshape(-1, 1, 16, 1)
        s = s.expand(-1, tile_cols, -1, 8).reshape(-1, 128)
        fine_term = (fine[block].reshape(-1, 128, 2).to(acc_dtype) - fine_half) * delta
        # A coefficient p predicts W = scale * (sign * p + fine_term).
        # Accumulate its normal equation in the original weight units.
        adjusted_target = target - s[..., None] * fine_term
        contributions = s[..., None] * signs * adjusted_target
        numerator.index_add_(0, indices.reshape(-1), contributions.reshape(-1, 2))
        denominator.index_add_(0, indices.reshape(-1), s.square().reshape(-1))

    # Eight pseudo-observations at the mean scale stabilize sparse entries
    # while keeping the update invariant to rescaling the input matrix.
    penalty = 8.0 * row_scales.square().mean()
    divisor = denominator[:, None] + penalty
    fitted = (numerator + penalty * original) / divisor.clamp_min(torch.finfo(acc_dtype).tiny)
    fitted = torch.where((denominator[:, None] > 0) & torch.isfinite(fitted), fitted, original)
    dtype = torch.float16 if round_to_half else torch.float32
    return fitted.clamp(0, torch.finfo(torch.float16).max).to(dtype)
