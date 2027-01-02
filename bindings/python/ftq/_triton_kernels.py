# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""CUDA Viterbi kernels, loaded only by the Triton execution path."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice as _tl_libdevice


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
    N_ELEMS: tl.constexpr,
):
    b = tl.program_id(0)
    m = tl.arange(0, M)

    y0 = tl.load(Y_PTR + b * N_ELEMS + 2 * step_j)
    y1 = tl.load(Y_PTR + b * N_ELEMS + 2 * step_j + 1)
    w0 = tl.load(W_PTR + b * N_ELEMS + 2 * step_j)
    w1 = tl.load(W_PTR + b * N_ELEMS + 2 * step_j + 1)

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
    N_PAIRS: tl.constexpr,
    SEAM_ONLY: tl.constexpr = False,
):
    b = tl.program_id(0)
    cur = tl.load(RING_S_PTR + b).to(tl.int32)
    for rev in range(0, N_PAIRS):
        j = (N_PAIRS - 1) - rev
        if not SEAM_ONLY:
            tl.store(STATES_OUT_PTR + b * N_PAIRS + j, cur.to(tl.int32))
        f = tl.load(FRESH_PTR + j).to(tl.int32)
        g = cur >> f
        top = tl.load(GARG_PTR + (j * B + b) * MAX_G + g).to(tl.int32)
        cur = g | (top << (16 - f))
    if SEAM_ONLY:
        tl.store(RING_S_PTR + b, cur)
