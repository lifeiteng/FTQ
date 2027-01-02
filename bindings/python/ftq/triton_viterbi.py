# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""
FTQ — Triton CUDA & Pure-PyTorch Vectorized Batched 2-Pass Tail-Biting Viterbi Kernels

Implements the exact state-reduced O(2^16) predecessor-group-min recurrence matching
`src/core/ftq_encode.cpp` bit-for-bit across all 57 FTQ rates (nc in 16..46, fb in 0..6)
and all 4 symmetric LUT kinds (FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512, FTQ_LUT_FP16_1024, FTQ_LUT_FP16_512).

Key optimizations:
  1. Compact emission error table `step_err[B, 4*M]` (M <= 1024 positive-quadrant pairs -> 4096 floats),
     eliminating 32x redundant fine quantizations inside the 65,536-state trellis.
  2. State-reduced `gmin[B, G]` recurrence (G = 2^(16-f) <= 16,384; for all integer rates nc==32, G=4096!),
     cutting DP state traffic and backpointer memory by 4x-16x and keeping working sets L2-resident.
  3. Inline Fibonacci hash (`s * 0x61C88647u`) inside the Triton step kernel: zero `signed_pair_index[65536]` DRAM reads.
  4. Single fused traceback + coarse MSB-first word packing + plane-major fine packing kernel.
"""

from __future__ import annotations

import sys
import threading
from importlib.util import find_spec
from typing import Tuple

import torch

_LAUNCH_LOCK = threading.Lock()
_FTQ_FIB_HASH = 0x61C88647
_DYADIC_SCALE = 1.0 / 64.0


def triton_available() -> bool:
    # Linux CUDA installations require Triton. Other platforms may supply
    # their own build. Never suppress a broken installation at kernel launch.
    return torch.cuda.is_available() and (sys.platform == "linux" or find_spec("triton") is not None)


# Two groups of eight preserve the fresh-bit phase at every rate.
_RING_LOOKAHEAD = 16


def pair_end_bits(nc: int, n_pairs: int = 128) -> Tuple[int, ...]:
    return tuple(((j + 1) * nc) >> 3 for j in range(n_pairs))


def pair_fresh_bits(nc: int, n_pairs: int = 128) -> Tuple[int, ...]:
    ends = pair_end_bits(nc, n_pairs)
    out = []
    prev = 0
    for e in ends:
        out.append(e - prev)
        prev = e
    return tuple(out)


def _viterbi_exact_batch_triton(
    y: torch.Tensor,
    w_imp: torch.Tensor,
    lut_a: torch.Tensor,
    lut_b: torch.Tensor,
    lut_a_i8: torch.Tensor,
    lut_b_i8: torch.Tensor,
    nc: int,
    fb: int,
    fine_delta: float,
    use_i8_lut: bool,
    n_pairs: int = 128,
) -> torch.Tensor:
    """Exact 2-pass tail-biting Viterbi on CUDA via Triton. Returns states int32 [B, n_pairs]."""
    from ._triton_kernels import (
        _ftq_final_argmin_kernel,
        _ftq_step_err_kernel,
        _ftq_traceback_kernel,
        _ftq_viterbi_step_kernel,
    )

    B = int(y.shape[0])
    if B <= 0:
        return torch.empty((0, n_pairs), dtype=torch.int32, device=y.device)
    device = y.device
    M = lut_a.shape[0]
    lut_shift = 21 if M == 1024 else 22
    lut_mask = M - 1
    n_elems = 2 * n_pairs
    fresh = pair_fresh_bits(nc, n_pairs)
    max_g = max(1 << (16 - f) for f in fresh)
    # Cap per-launch batch so n_pairs * B * max_g stays < 2^30 (<= 1 GiB traceback, no int32 offset overflow).
    max_b = max(1, (1 << 30) // (n_pairs * max_g))
    if B > max_b:
        out = torch.empty((B, n_pairs), dtype=torch.int32, device=device)
        for s0 in range(0, B, max_b):
            s1 = min(B, s0 + max_b)
            out[s0:s1] = _viterbi_exact_batch_triton(
                y[s0:s1], w_imp[s0:s1], lut_a, lut_b, lut_a_i8, lut_b_i8,
                nc, fb, fine_delta, use_i8_lut, n_pairs=n_pairs,
            )
        return out
    inv_d = (1.0 / fine_delta) if (fb > 0 and fine_delta > 0.0) else 0.0
    half_step = int(round(fine_delta * 32.0)) if (use_i8_lut and fb > 0) else 0

    gmin_a = torch.empty((B, max_g), dtype=torch.float32, device=device)
    gmin_b = torch.empty((B, max_g), dtype=torch.float32, device=device)
    step_err = torch.empty((B, 4 * M), dtype=torch.float32, device=device)
    garg = torch.empty((n_pairs, B, max_g), dtype=torch.uint8, device=device)
    ring_s = torch.empty((B,), dtype=torch.int32, device=device)
    fresh_t = torch.tensor(fresh, dtype=torch.int32, device=device)
    states_out = torch.empty((B, n_pairs), dtype=torch.int32, device=device)

    block_g = 256
    with _LAUNCH_LOCK:
        # ---- Pass 1: free start (all states cost 0) -> find optimal ring_s[B] ----
        gmin_a.zero_()
        _ftq_step_err_kernel[(B,)](
            y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
            0, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, N_ELEMS=n_elems, num_warps=4,
        )
        cur_in, cur_out = gmin_a, gmin_b
        for step in range(1, n_pairs + _RING_LOOKAHEAD):
            j = step % n_pairs
            f_prev, f_cur = fresh[j - 1], fresh[j]
            g_cur = 1 << (16 - f_cur)
            _ftq_viterbi_step_kernel[(B, g_cur // block_g)](
                cur_in, step_err, cur_out, garg,
                j, B, MAX_G=max_g, F_PREV=f_prev, F_CUR=f_cur, M=M,
                LUT_SHIFT=lut_shift, LUT_MASK=lut_mask, RECORD_BP=step >= n_pairs, BLOCK_G=block_g, num_warps=4,
            )
            _ftq_step_err_kernel[(B,)](
                y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
                j, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, N_ELEMS=n_elems, num_warps=4,
            )
            cur_in, cur_out = cur_out, cur_in

        _ftq_final_argmin_kernel[(B,)](
            cur_in, step_err, ring_s,
            MAX_G=max_g, F_LAST=fresh[n_pairs - 1], M=M,
            LUT_SHIFT=lut_shift, LUT_MASK=lut_mask, BLOCK_S=1024, num_warps=4,
        )

        # Reuse the first history rows for the wrapped prefix. Backtrack
        # to the actual seam before anchoring the fixed-boundary pass.
        _ftq_traceback_kernel[(B,)](
            garg, ring_s, fresh_t, states_out, B, MAX_G=max_g,
            N_PAIRS=_RING_LOOKAHEAD, SEAM_ONLY=True, num_warps=1,
        )

        # ---- Pass 2: anchored at ring_s[B] -> record garg[0..n_pairs-1] ----
        f0 = fresh[0]
        g0 = 1 << (16 - f0)
        gmin_a.fill_(1e30)
        g_start = (ring_s & (g0 - 1)).to(torch.int64)
        h_start = (ring_s >> (16 - f0)).to(torch.uint8)
        b_idx = torch.arange(B, device=device, dtype=torch.int64)
        gmin_a[b_idx, g_start] = 0.0
        garg[0].zero_()
        garg[0, b_idx, g_start] = h_start

        _ftq_step_err_kernel[(B,)](
            y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
            0, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, N_ELEMS=n_elems, num_warps=4,
        )
        cur_in, cur_out = gmin_a, gmin_b
        for j in range(1, n_pairs):
            f_prev, f_cur = fresh[j - 1], fresh[j]
            g_cur = 1 << (16 - f_cur)
            _ftq_viterbi_step_kernel[(B, g_cur // block_g)](
                cur_in, step_err, cur_out, garg,
                j, B, MAX_G=max_g, F_PREV=f_prev, F_CUR=f_cur, M=M,
                LUT_SHIFT=lut_shift, LUT_MASK=lut_mask, RECORD_BP=True, BLOCK_G=block_g, num_warps=4,
            )
            _ftq_step_err_kernel[(B,)](
                y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
                j, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, N_ELEMS=n_elems, num_warps=4,
            )
            cur_in, cur_out = cur_out, cur_in

        _ftq_traceback_kernel[(B,)](garg, ring_s, fresh_t, states_out, B, MAX_G=max_g, N_PAIRS=n_pairs, num_warps=1)

    return states_out


# ---------------------------------------------------------------------------
# Pure-PyTorch Vectorized Fallback (Apple Silicon MPS / CUDA without Triton / CPU)
# ---------------------------------------------------------------------------

_SIGNED_PAIR_INDEX_CACHE = {}


def _get_signed_pair_index(M: int, device: torch.device) -> torch.Tensor:
    key = (M, str(device))
    cached = _SIGNED_PAIR_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    s = torch.arange(65536, dtype=torch.int64)
    h = (s * _FTQ_FIB_HASH) & 0xFFFFFFFF
    shift = 21 if M == 1024 else 22
    m = (h >> shift) & (M - 1)
    s0 = (h >> 15) & 1
    s1 = (h >> 31) & 1
    idx = ((m << 2) | (s0 << 1) | s1).to(torch.int64).to(device)
    _SIGNED_PAIR_INDEX_CACHE[key] = idx
    return idx


def _quant_fine_torch(
    c: torch.Tensor,
    yv: torch.Tensor,
    fb: int,
    fine_delta: float,
    use_i8_lut: bool,
    q_c: torch.Tensor | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if fb == 0 or fine_delta <= 0.0:
        return c, torch.zeros_like(c, dtype=torch.int32)
    lf_m1 = (1 << fb) - 1
    fhalf = 0.5 * lf_m1
    fi = torch.round((yv - c) * (1.0 / fine_delta) + fhalf)
    u = torch.clamp(torch.nan_to_num(fi, nan=0.0), 0.0, float(lf_m1)).to(torch.int32)
    if use_i8_lut:
        if q_c is None:
            raise ValueError('integer reconstruction requires coarse codes')
        half_step = int(round(fine_delta * 32.0))
        step2 = 2 * half_step
        num_lo = -127 - q_c + lf_m1 * half_step
        num_hi = 127 - q_c + lf_m1 * half_step
        u_lo = torch.clamp(torch.div(num_lo + step2 - 1, step2, rounding_mode="floor"), min=0)
        u_hi = torch.clamp(torch.div(num_hi, step2, rounding_mode="floor"), max=lf_m1)
        u = torch.minimum(torch.maximum(u, u_lo), u_hi)
        q = q_c + (2 * u - lf_m1) * half_step
        return q.to(torch.float32) * _DYADIC_SCALE, u
    rec = c + (u.to(torch.float32) - fhalf) * fine_delta
    return rec, u


def _step_err_torch(
    y0: torch.Tensor,
    y1: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    lut_a: torch.Tensor,
    lut_b: torch.Tensor,
    lut_a_i8: torch.Tensor,
    lut_b_i8: torch.Tensor,
    fb: int,
    fine_delta: float,
    use_i8_lut: bool,
) -> torch.Tensor:
    # y0, y1, w0, w1: [B, 1]; lut_a, lut_b: [1, M]
    a = lut_a.unsqueeze(0)
    b = lut_b.unsqueeze(0)
    if fb == 0:
        d0p = a - y0
        d0n = -a - y0
        d1p = b - y1
        d1n = -b - y1
    else:
        qa = lut_a_i8.to(torch.int32).unsqueeze(0)
        qb = lut_b_i8.to(torch.int32).unsqueeze(0)
        r0p, _ = _quant_fine_torch(a, y0, fb, fine_delta, use_i8_lut, qa)
        r0n, _ = _quant_fine_torch(-a, y0, fb, fine_delta, use_i8_lut, -qa)
        r1p, _ = _quant_fine_torch(b, y1, fb, fine_delta, use_i8_lut, qb)
        r1n, _ = _quant_fine_torch(-b, y1, fb, fine_delta, use_i8_lut, -qb)
        d0p, d0n = r0p - y0, r0n - y0
        d1p, d1n = r1p - y1, r1n - y1
    e0p, e0n = w0 * d0p * d0p, w0 * d0n * d0n
    e1p, e1n = w1 * d1p * d1p, w1 * d1n * d1n
    return torch.stack((e0p + e1p, e0p + e1n, e0n + e1p, e0n + e1n), dim=-1).reshape(y0.shape[0], -1)


def _viterbi_exact_batch_torch(
    y: torch.Tensor,
    w_imp: torch.Tensor,
    lut_a: torch.Tensor,
    lut_b: torch.Tensor,
    lut_a_i8: torch.Tensor,
    lut_b_i8: torch.Tensor,
    nc: int,
    fb: int,
    fine_delta: float,
    use_i8_lut: bool,
    n_pairs: int = 128,
) -> torch.Tensor:
    """Pure-PyTorch vectorized exact 2-pass tail-biting Viterbi (MPS / CUDA / CPU). Returns int32 [B, n_pairs]."""
    B = y.shape[0]
    device = y.device
    M = lut_a.shape[0]
    fresh = pair_fresh_bits(nc, n_pairs)
    signed_pair_index = _get_signed_pair_index(M, device)

    def run_pass(start_states: torch.Tensor | None):
        f0 = fresh[0]
        g0 = 1 << (16 - f0)
        if start_states is None:
            gmin = torch.zeros((B, g0), dtype=torch.float32, device=device)
            garg_list = []
        else:
            gmin = torch.full((B, g0), 1e30, dtype=torch.float32, device=device)
            g_start = (start_states & (g0 - 1)).to(torch.int64)
            h_start = (start_states >> (16 - f0)).to(torch.uint8)
            b_idx = torch.arange(B, device=device, dtype=torch.int64)
            gmin[b_idx, g_start] = 0.0
            garg0 = torch.zeros((B, g0), dtype=torch.uint8, device=device)
            garg0[b_idx, g_start] = h_start
            garg_list = [garg0]

        err = _step_err_torch(
            y[:, 0:1], y[:, 1:2], w_imp[:, 0:1], w_imp[:, 1:2],
            lut_a, lut_b, lut_a_i8, lut_b_i8, fb, fine_delta, use_i8_lut,
        )
        extra = _RING_LOOKAHEAD if start_states is None else 0
        for step in range(1, n_pairs + extra):
            j = step % n_pairs
            f_prev, f_cur = fresh[j - 1], fresh[j]
            h_prev = 1 << f_prev
            h_cur = 1 << f_cur
            g_cur = 1 << (16 - f_cur)
            # Materialize [B, 65536] = gmin[:, s >> f_prev] + err[:, signed_pair_index] -> view [B, H_cur, G_cur] -> min over H_cur
            cost = gmin.repeat_interleave(h_prev, dim=1) + err[:, signed_pair_index]
            cost_view = cost.view(B, h_cur, g_cur)
            gmin, best_h = cost_view.min(dim=1)
            if start_states is not None or step >= n_pairs:
                garg_list.append(best_h.to(torch.uint8))
            err = _step_err_torch(
                y[:, 2 * j : 2 * j + 1], y[:, 2 * j + 1 : 2 * j + 2],
                w_imp[:, 2 * j : 2 * j + 1], w_imp[:, 2 * j + 1 : 2 * j + 2],
                lut_a, lut_b, lut_a_i8, lut_b_i8, fb, fine_delta, use_i8_lut,
            )

        if start_states is None:
            f_last = fresh[n_pairs - 1]
            cost_final = gmin.repeat_interleave(1 << f_last, dim=1) + err[:, signed_pair_index]
            cur = cost_final.argmin(dim=1).to(torch.int32)
            batch = torch.arange(B, device=device)
            for j in reversed(range(_RING_LOOKAHEAD)):
                f = fresh[j]
                g = cur >> f
                top = garg_list[j][batch, g.long()].to(torch.int32)
                cur = g | (top << (16 - f))
            return cur, None
        return start_states, garg_list

    ring_s, _ = run_pass(None)
    _, garg_list = run_pass(ring_s)

    states = torch.empty((B, n_pairs), dtype=torch.int32, device=device)
    cur = ring_s.clone()
    b_idx = torch.arange(B, device=device, dtype=torch.int64)
    for j in range(n_pairs - 1, -1, -1):
        states[:, j] = cur
        f = fresh[j]
        g = (cur >> f).to(torch.int64)
        top = garg_list[j][b_idx, g].to(torch.int32)
        cur = g.to(torch.int32) | (top << (16 - f))
    return states


def viterbi_exact_batch(
    y: torch.Tensor,
    w_imp: torch.Tensor,
    lut_a: torch.Tensor,
    lut_b: torch.Tensor,
    lut_a_i8: torch.Tensor,
    lut_b_i8: torch.Tensor,
    nc: int,
    fb: int,
    fine_delta: float,
    int8_grid: bool,
    use_triton: bool | None = None,
    n_pairs: int = 128,
) -> torch.Tensor:
    """Dispatch exact 2-pass tail-biting Viterbi to Triton (CUDA) or vectorized PyTorch (MPS/CUDA/CPU)."""
    if y.ndim != 2 or y.shape[1] != 2 * n_pairs:
        raise ValueError(f"expected y shape [B, {2 * n_pairs}], got {tuple(y.shape)}")
    if y.is_cuda and (triton_available() if use_triton is None else use_triton):
        return _viterbi_exact_batch_triton(
            y.contiguous(), w_imp.contiguous(),
            lut_a.contiguous(), lut_b.contiguous(),
            lut_a_i8.contiguous(), lut_b_i8.contiguous(),
            nc, fb, float(fine_delta), int8_grid, n_pairs=n_pairs,
        )
    return _viterbi_exact_batch_torch(
        y.contiguous(), w_imp.contiguous(),
        lut_a.contiguous(), lut_b.contiguous(),
        lut_a_i8.contiguous(), lut_b_i8.contiguous(),
        nc, fb, float(fine_delta), int8_grid, n_pairs=n_pairs,
    )
