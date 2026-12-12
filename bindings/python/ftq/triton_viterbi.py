# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""
FTQ — Triton CUDA & Pure-PyTorch Vectorized Batched 2-Pass Tail-Biting Viterbi Kernels

Implements the exact state-reduced O(2^16) predecessor-group-min recurrence matching
`src/core/ftq_encode.cpp` bit-for-bit across all 57 FTQ v1.0 rates (nc in 16..46, fb in 0..6)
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

import threading
from typing import Tuple

import torch

_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _tl_libdevice

    _TRITON_AVAILABLE = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    _tl_libdevice = None  # type: ignore

_LAUNCH_LOCK = threading.Lock()
_FTQ_FIB_HASH = 0x61C88647
_DYADIC_SCALE = 1.0 / 64.0


def triton_available() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


def pair_end_bits(nc: int) -> Tuple[int, ...]:
    return tuple(((j + 1) * nc) >> 3 for j in range(128))


def pair_fresh_bits(nc: int) -> Tuple[int, ...]:
    ends = pair_end_bits(nc)
    out = []
    prev = 0
    for e in ends:
        out.append(e - prev)
        prev = e
    return tuple(out)


if _TRITON_AVAILABLE:

    @triton.jit
    def _quant_fine_triton(
        c,
        yv,
        inv_d,
        fine_delta,
        fhalf,
        max_f,
        q_c,
        half_step,
        FB: tl.constexpr,
        USE_I8_LUT: tl.constexpr,
    ):
        if FB == 0:
            return c, tl.zeros_like(q_c)
        fi = _tl_libdevice.rint((yv - c) * inv_d + fhalf)
        u = tl.where(fi >= 0.0, tl.minimum(fi, max_f), 0.0).to(tl.int32)
        if USE_I8_LUT:
            lf_m1: tl.constexpr = (1 << FB) - 1
            q = q_c + (2 * u - lf_m1) * half_step
            # Clamp u so exact integer q stays strictly in [-127, 127] (at most a few steps)
            # Closed-form valid u bounds:
            #   -127 <= q_c + (2*u - lf_m1) * half_step <= 127
            #   u_lo = ceil((-127 - q_c) / (2*half_step) + lf_m1/2)
            #   u_hi = floor((127 - q_c) / (2*half_step) + lf_m1/2)
            step2 = 2 * half_step
            bias = 1024 * step2
            num_lo = -127 - q_c + lf_m1 * half_step
            num_hi = 127 - q_c + lf_m1 * half_step
            # Shift dividends strictly positive so floor & truncating division agree identically.
            u_lo = ((num_lo + step2 - 1 + bias) // step2) - 1024
            u_hi = ((num_hi + bias) // step2) - 1024
            u_lo = tl.maximum(u_lo, 0)
            u_hi = tl.minimum(u_hi, lf_m1)
            u = tl.minimum(tl.maximum(u, u_lo), u_hi)
            q = q_c + (2 * u - lf_m1) * half_step
            return q.to(tl.float32) * 0.015625, u
        rec = c + (u.to(tl.float32) - fhalf) * fine_delta
        return rec, u

    @triton.jit
    def _ftq_step_err_kernel(
        Y_PTR,
        W_PTR,
        LUT_A_PTR,
        LUT_B_PTR,
        LUT_A_I8_PTR,
        LUT_B_I8_PTR,
        ERR_PTR,
        step_j,
        fine_delta,
        inv_d,
        half_step,
        M: tl.constexpr,
        FB: tl.constexpr,
        USE_I8_LUT: tl.constexpr,
    ):
        b = tl.program_id(0)
        m = tl.arange(0, M)

        y0 = tl.load(Y_PTR + b * 256 + 2 * step_j)
        y1 = tl.load(Y_PTR + b * 256 + 2 * step_j + 1)
        w0 = tl.load(W_PTR + b * 256 + 2 * step_j)
        w1 = tl.load(W_PTR + b * 256 + 2 * step_j + 1)

        a = tl.load(LUT_A_PTR + m)
        bv = tl.load(LUT_B_PTR + m)

        if FB == 0:
            d0p = a - y0
            d0n = -a - y0
            d1p = bv - y1
            d1n = -bv - y1
        else:
            fhalf: tl.constexpr = 0.5 * ((1 << FB) - 1)
            max_f: tl.constexpr = float((1 << FB) - 1)
            qa = tl.load(LUT_A_I8_PTR + m).to(tl.int32)
            qb = tl.load(LUT_B_I8_PTR + m).to(tl.int32)
            r0p, _ = _quant_fine_triton(a, y0, inv_d, fine_delta, fhalf, max_f, qa, half_step, FB, USE_I8_LUT)
            r0n, _ = _quant_fine_triton(-a, y0, inv_d, fine_delta, fhalf, max_f, -qa, half_step, FB, USE_I8_LUT)
            r1p, _ = _quant_fine_triton(bv, y1, inv_d, fine_delta, fhalf, max_f, qb, half_step, FB, USE_I8_LUT)
            r1n, _ = _quant_fine_triton(-bv, y1, inv_d, fine_delta, fhalf, max_f, -qb, half_step, FB, USE_I8_LUT)
            d0p = r0p - y0
            d0n = r0n - y0
            d1p = r1p - y1
            d1n = r1n - y1

        e0p = w0 * d0p * d0p
        e0n = w0 * d0n * d0n
        e1p = w1 * d1p * d1p
        e1n = w1 * d1n * d1n

        base = ERR_PTR + b * (4 * M)
        tl.store(base + 4 * m + 0, e0p + e1p)
        tl.store(base + 4 * m + 1, e0p + e1n)
        tl.store(base + 4 * m + 2, e0n + e1p)
        tl.store(base + 4 * m + 3, e0n + e1n)

    @triton.jit
    def _ftq_viterbi_step_kernel(
        GMIN_PREV_PTR,
        ERR_PREV_PTR,
        GMIN_CUR_PTR,
        GARG_PTR,
        step_j,
        B,
        MAX_G: tl.constexpr,
        F_PREV: tl.constexpr,
        F_CUR: tl.constexpr,
        M: tl.constexpr,
        LUT_SHIFT: tl.constexpr,
        LUT_MASK: tl.constexpr,
        RECORD_BP: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        b = tl.program_id(0)
        g = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)

        H_CUR: tl.constexpr = 1 << F_CUR
        SHIFT_H: tl.constexpr = 16 - F_CUR
        G_PREV: tl.constexpr = 1 << (16 - F_PREV)
        G_CUR: tl.constexpr = 1 << (16 - F_CUR)

        best_c = tl.full((BLOCK_G,), 1e30, tl.float32)
        best_h = tl.zeros((BLOCK_G,), tl.int32)

        gprev_base = GMIN_PREV_PTR + b * MAX_G
        err_base = ERR_PREV_PTR + b * (4 * M)

        for h in tl.static_range(0, H_CUR):
            s = g | (h << SHIFT_H)
            gp = s >> F_PREV
            pc = tl.load(gprev_base + gp)
            hashed = s.to(tl.uint32) * tl.full((), 0x61C88647, tl.uint32)
            em = (hashed >> LUT_SHIFT) & LUT_MASK
            s0 = (hashed >> 15) & 1
            s1 = (hashed >> 31) & 1
            idx = ((em << 2) | (s0 << 1) | s1).to(tl.int32)
            ev = tl.load(err_base + idx)
            cand = pc + ev
            better = cand < best_c
            best_c = tl.where(better, cand, best_c)
            best_h = tl.where(better, h, best_h)

        tl.store(GMIN_CUR_PTR + b * MAX_G + g, best_c)
        if RECORD_BP:
            tl.store(GARG_PTR + (step_j * B + b) * MAX_G + g, best_h.to(tl.uint8))

    @triton.jit
    def _ftq_final_argmin_kernel(
        GMIN_LAST_PTR,
        ERR_LAST_PTR,
        RING_S_PTR,
        MAX_G: tl.constexpr,
        F_LAST: tl.constexpr,
        M: tl.constexpr,
        LUT_SHIFT: tl.constexpr,
        LUT_MASK: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        b = tl.program_id(0)
        gbase = GMIN_LAST_PTR + b * MAX_G
        ebase = ERR_LAST_PTR + b * (4 * M)
        offs = tl.arange(0, BLOCK_S)

        best_c = tl.full((BLOCK_S,), 1e30, tl.float32)
        best_s = tl.zeros((BLOCK_S,), tl.int32)

        for base_s in range(0, 65536, BLOCK_S):
            s = base_s + offs
            pc = tl.load(gbase + (s >> F_LAST))
            hashed = s.to(tl.uint32) * tl.full((), 0x61C88647, tl.uint32)
            em = (hashed >> LUT_SHIFT) & LUT_MASK
            s0 = (hashed >> 15) & 1
            s1 = (hashed >> 31) & 1
            idx = ((em << 2) | (s0 << 1) | s1).to(tl.int32)
            cand = pc + tl.load(ebase + idx)
            better = cand < best_c
            best_c = tl.where(better, cand, best_c)
            best_s = tl.where(better, s, best_s)

        # Reduce across BLOCK_S lanes with lowest-state tie-break via uint64 key
        # All costs are finite non-negative -> IEEE float bits preserve order
        key = (best_c.to(tl.uint32, bitcast=True).to(tl.uint64) << 16) | best_s.to(tl.uint64)
        min_key = tl.min(key, axis=0)
        ring_s = (min_key & 0xFFFF).to(tl.int32)
        tl.store(RING_S_PTR + b, ring_s)

    @triton.jit
    def _ftq_traceback_kernel(
        GARG_PTR,
        RING_S_PTR,
        FRESH_PTR,
        STATES_OUT_PTR,
        B,
        MAX_G: tl.constexpr,
    ):
        b = tl.program_id(0)
        cur = tl.load(RING_S_PTR + b).to(tl.int32)
        for rev in range(0, 128):
            j = 127 - rev
            tl.store(STATES_OUT_PTR + b * 128 + j, cur.to(tl.int32))
            f = tl.load(FRESH_PTR + j).to(tl.int32)
            g = cur >> f
            top = tl.load(GARG_PTR + (j * B + b) * MAX_G + g).to(tl.int32)
            cur = g | (top << (16 - f))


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
) -> torch.Tensor:
    """Exact 2-pass tail-biting Viterbi on CUDA via Triton. Returns states int32 [B, 128]."""
    B = int(y.shape[0])
    if B <= 0:
        return torch.empty((0, 128), dtype=torch.int32, device=y.device)
    device = y.device
    M = lut_a.shape[0]
    lut_shift = 21 if M == 1024 else 22
    lut_mask = M - 1
    fresh = pair_fresh_bits(nc)
    max_g = max(1 << (16 - f) for f in fresh)
    # Cap per-launch batch so 128 * B * max_g stays < 2^30 (<= 1 GiB traceback, no int32 offset overflow).
    max_b = max(1, (1 << 30) // (128 * max_g))
    if B > max_b:
        out = torch.empty((B, 128), dtype=torch.int32, device=device)
        for s0 in range(0, B, max_b):
            s1 = min(B, s0 + max_b)
            out[s0:s1] = _viterbi_exact_batch_triton(
                y[s0:s1], w_imp[s0:s1], lut_a, lut_b, lut_a_i8, lut_b_i8, nc, fb, fine_delta, use_i8_lut
            )
        return out
    inv_d = (1.0 / fine_delta) if (fb > 0 and fine_delta > 0.0) else 0.0
    half_step = int(round(fine_delta * 32.0)) if (use_i8_lut and fb > 0) else 0

    gmin_a = torch.empty((B, max_g), dtype=torch.float32, device=device)
    gmin_b = torch.empty((B, max_g), dtype=torch.float32, device=device)
    step_err = torch.empty((B, 4 * M), dtype=torch.float32, device=device)
    garg = torch.empty((128, B, max_g), dtype=torch.uint8, device=device)
    ring_s = torch.empty((B,), dtype=torch.int32, device=device)
    fresh_t = torch.tensor(fresh, dtype=torch.int32, device=device)
    states_out = torch.empty((B, 128), dtype=torch.int32, device=device)

    block_g = 256
    with _LAUNCH_LOCK:
        # ---- Pass 1: free start (all states cost 0) -> find optimal ring_s[B] ----
        gmin_a.zero_()
        _ftq_step_err_kernel[(B,)](
            y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
            0, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, num_warps=4,
        )
        cur_in, cur_out = gmin_a, gmin_b
        for j in range(1, 128):
            f_prev, f_cur = fresh[j - 1], fresh[j]
            g_cur = 1 << (16 - f_cur)
            _ftq_viterbi_step_kernel[(B, g_cur // block_g)](
                cur_in, step_err, cur_out, garg,
                j, B, MAX_G=max_g, F_PREV=f_prev, F_CUR=f_cur, M=M,
                LUT_SHIFT=lut_shift, LUT_MASK=lut_mask, RECORD_BP=False, BLOCK_G=block_g, num_warps=4,
            )
            _ftq_step_err_kernel[(B,)](
                y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
                j, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, num_warps=4,
            )
            cur_in, cur_out = cur_out, cur_in

        _ftq_final_argmin_kernel[(B,)](
            cur_in, step_err, ring_s,
            MAX_G=max_g, F_LAST=fresh[127], M=M,
            LUT_SHIFT=lut_shift, LUT_MASK=lut_mask, BLOCK_S=1024, num_warps=4,
        )

        # ---- Pass 2: anchored at ring_s[B] -> record garg[0..127] ----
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
            0, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, num_warps=4,
        )
        cur_in, cur_out = gmin_a, gmin_b
        for j in range(1, 128):
            f_prev, f_cur = fresh[j - 1], fresh[j]
            g_cur = 1 << (16 - f_cur)
            _ftq_viterbi_step_kernel[(B, g_cur // block_g)](
                cur_in, step_err, cur_out, garg,
                j, B, MAX_G=max_g, F_PREV=f_prev, F_CUR=f_cur, M=M,
                LUT_SHIFT=lut_shift, LUT_MASK=lut_mask, RECORD_BP=True, BLOCK_G=block_g, num_warps=4,
            )
            _ftq_step_err_kernel[(B,)](
                y, w_imp, lut_a, lut_b, lut_a_i8, lut_b_i8, step_err,
                j, fine_delta, inv_d, half_step, M=M, FB=fb, USE_I8_LUT=use_i8_lut, num_warps=4,
            )
            cur_in, cur_out = cur_out, cur_in

        _ftq_traceback_kernel[(B,)](garg, ring_s, fresh_t, states_out, B, MAX_G=max_g, num_warps=1)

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
    q_c: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if fb == 0 or fine_delta <= 0.0:
        return c, torch.zeros_like(c, dtype=torch.int32)
    lf_m1 = (1 << fb) - 1
    fhalf = 0.5 * lf_m1
    fi = torch.round((yv - c) * (1.0 / fine_delta) + fhalf)
    u = torch.clamp(torch.nan_to_num(fi, nan=0.0), 0.0, float(lf_m1)).to(torch.int32)
    if use_i8_lut:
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
) -> torch.Tensor:
    """Pure-PyTorch vectorized exact 2-pass tail-biting Viterbi (MPS / CUDA / CPU). Returns int32 [B, 128]."""
    B = y.shape[0]
    device = y.device
    M = lut_a.shape[0]
    fresh = pair_fresh_bits(nc)
    signed_pair_index = _get_signed_pair_index(M, device)

    def run_pass(start_states: torch.Tensor | None, record_bp: bool):
        f0 = fresh[0]
        g0 = 1 << (16 - f0)
        if start_states is None:
            gmin = torch.zeros((B, g0), dtype=torch.float32, device=device)
            garg_list = None
        else:
            gmin = torch.full((B, g0), 1e30, dtype=torch.float32, device=device)
            g_start = (start_states & (g0 - 1)).to(torch.int64)
            h_start = (start_states >> (16 - f0)).to(torch.uint8)
            b_idx = torch.arange(B, device=device, dtype=torch.int64)
            gmin[b_idx, g_start] = 0.0
            garg0 = torch.zeros((B, g0), dtype=torch.uint8, device=device)
            garg0[b_idx, g_start] = h_start
            garg_list = [garg0] if record_bp else None

        err = _step_err_torch(
            y[:, 0:1], y[:, 1:2], w_imp[:, 0:1], w_imp[:, 1:2],
            lut_a, lut_b, lut_a_i8, lut_b_i8, fb, fine_delta, use_i8_lut,
        )
        for j in range(1, 128):
            f_prev, f_cur = fresh[j - 1], fresh[j]
            h_prev = 1 << f_prev
            h_cur = 1 << f_cur
            g_cur = 1 << (16 - f_cur)
            # Materialize [B, 65536] = gmin[:, s >> f_prev] + err[:, signed_pair_index] -> view [B, H_cur, G_cur] -> min over H_cur
            cost = gmin.repeat_interleave(h_prev, dim=1) + err[:, signed_pair_index]
            cost_view = cost.view(B, h_cur, g_cur)
            gmin, best_h = cost_view.min(dim=1)
            if record_bp:
                garg_list.append(best_h.to(torch.uint8))
            err = _step_err_torch(
                y[:, 2 * j : 2 * j + 1], y[:, 2 * j + 1 : 2 * j + 2],
                w_imp[:, 2 * j : 2 * j + 1], w_imp[:, 2 * j + 1 : 2 * j + 2],
                lut_a, lut_b, lut_a_i8, lut_b_i8, fb, fine_delta, use_i8_lut,
            )

        if start_states is None:
            f_last = fresh[127]
            cost_final = gmin.repeat_interleave(1 << f_last, dim=1) + err[:, signed_pair_index]
            return cost_final.argmin(dim=1).to(torch.int32), None
        return start_states, garg_list

    ring_s, _ = run_pass(None, False)
    _, garg_list = run_pass(ring_s, True)

    states = torch.empty((B, 128), dtype=torch.int32, device=device)
    cur = ring_s.clone()
    b_idx = torch.arange(B, device=device, dtype=torch.int64)
    for j in range(127, -1, -1):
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
) -> torch.Tensor:
    """Dispatch exact 2-pass tail-biting Viterbi to Triton (CUDA) or vectorized PyTorch (MPS/CUDA/CPU)."""
    want_triton = triton_available() if use_triton is None else (use_triton and triton_available())
    if want_triton and y.is_cuda:
        return _viterbi_exact_batch_triton(
            y.contiguous(), w_imp.contiguous(),
            lut_a.contiguous(), lut_b.contiguous(),
            lut_a_i8.contiguous(), lut_b_i8.contiguous(),
            nc, fb, float(fine_delta), int8_grid,
        )
    return _viterbi_exact_batch_torch(
        y.contiguous(), w_imp.contiguous(),
        lut_a.contiguous(), lut_b.contiguous(),
        lut_a_i8.contiguous(), lut_b_i8.contiguous(),
        nc, fb, float(fine_delta), int8_grid,
    )
