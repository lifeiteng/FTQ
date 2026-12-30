# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""Offline search for fixed 3/4-bit, unrotated 16x16 tensors."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import torch_encode as te
from ._fit_lut import refine_lut


def _tiles(x):
    n, k = x.shape
    return x.reshape(n // 16, 16, k // 16, 16).transpose(1, 2).reshape(-1, 256)


def _rows(x, shape):
    n, k = shape
    return x.reshape(n // 16, k // 16, 16, 16).transpose(1, 2).reshape(n, k)


@dataclass
class _Candidate:
    states: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    delta: float
    lut: torch.Tensor
    error: float
    custom: bool = False


def _table(lut):
    s = torch.arange(65536, device=lut.device, dtype=torch.long)
    h = s * te._FTQ_FIB_HASH
    sign = torch.stack(((h >> 15) & 1, (h >> 31) & 1), dim=1)
    return lut[(h >> 21) & 1023] * (1 - 2 * sign.float())


def _project(x, q, scales):
    # Fit the original units, then compare the actual rounded scales.
    dtype = torch.float32 if x.device.type == "mps" else torch.float64
    qd = q.to(dtype)
    denom = qd.square().sum(1)
    fitted = (x * qd).sum(1) / denom.clamp_min(torch.finfo(dtype).tiny)
    rounded = fitted.clamp(0, 65504).half().float()
    old = (x - q * scales[:, None]).to(dtype).square().sum(1)
    new = (x - q * rounded[:, None]).to(dtype).square().sum(1)
    take = (new < old) & (rounded > 0)
    return torch.where(take, rounded, scales), torch.where(take, new, old).sum().item()


def _quantize(x, scales, states, table, delta, fb, lut, custom=False):
    y = _tiles(x / torch.where(scales > 0, scales, 1.0)[:, None])
    coarse = table[states.long()].reshape_as(y)
    recon, codes = te._quant_fine_torch(coarse, y, fb, delta, False, None)
    fitted, error = _project(x, _rows(recon, x.shape), scales)
    return _Candidate(states, codes, fitted, delta, lut, error, custom)


def _initial_states(base, device):
    # Each 3/4-bit tile has 16 little-endian words with MSB-first nibbles.
    # Rebuild cyclic 16-bit windows, including the wrap into the first pair.
    fb = base.fmt.rate_q3 // 8 - 2
    words = base.payload.reshape(-1, 64 + 32 * fb)[:, :64]
    stream = words.reshape(-1, 16, 4)[:, :, ::-1].reshape(-1, 64)
    data = torch.as_tensor(stream.copy(), device=device, dtype=torch.int32)
    odd = data | (data.roll(1, 1) << 8)
    even = (odd >> 4) | ((data.roll(2, 1) & 15) << 12)
    return torch.stack((even, odd), dim=-1).reshape(-1, 128)


def _step(x, seed, table, fb):
    # Minimize squared error in weight units with fixed fine indices.
    coarse = _rows(table[seed.states.long()].reshape(-1, 256), x.shape)
    centered = _rows(seed.codes.float(), x.shape) - ((1 << fb) - 1) * 0.5
    scale = seed.scales[:, None]
    slope = centered * scale
    dtype = torch.float32 if x.device.type == "mps" else torch.float64
    den = slope.square().sum(dtype=dtype).item()
    if not den:
        return seed.delta
    step = (slope * (x - coarse * scale)).sum(dtype=dtype).item() / den
    return float(np.float32(max(0.5 * seed.delta, min(2 * seed.delta, step))))


def _paths(x, scales, lut, table, delta, fb, cuts, batch, use_triton, previous, observe=None):
    safe = torch.where(scales > 0, scales, 1.0)
    y = _tiles(x / safe[:, None])
    # Relative scale squared converts normalized path cost to weight SSE.
    # One normalizer per tile preserves its minimizer.
    groups = scales.reshape(-1, 16)
    denom = groups.amax(1, keepdim=True).clamp_min(1e-12)
    metric = (
        (groups / denom)
        .square()
        .reshape(-1, 1, 16, 1)
        .expand(-1, x.shape[1] // 16, -1, 16)
        .reshape_as(y)
    )
    a, b = lut.T.contiguous()
    qa, qb = (lut.T * 64).round().clamp(0, 127).to(torch.int8).contiguous()
    all_states = previous.clone()
    for cut in range(cuts):
        offset = cut * (128 // cuts)
        for start in range(0, len(y), batch):
            region = slice(start, start + batch)
            target, weight = y[region], metric[region]
            states = te.viterbi_exact_batch(
                target.roll(-2 * offset, 1) if offset else target,
                weight.roll(-2 * offset, 1) if offset else weight,
                a,
                b,
                qa,
                qb,
                32,
                fb,
                delta,
                False,
                use_triton=use_triton,
                n_pairs=128,
            )
            if offset:
                states = states.roll(offset, 1)

            def score(path):
                coarse = table[path.long()].reshape_as(target)
                recon, _ = te._quant_fine_torch(coarse, target, fb, delta, False, None)
                return ((target - recon).square() * weight).sum(1)

            old = all_states[region]
            take = score(states) < score(old)
            old.copy_(torch.where(take[:, None], states, old))
        if observe is not None and cut == 0:
            observe(all_states.clone())
    return all_states


def _pack(candidate, base, fb):
    fmt = type(base.fmt).from_buffer_copy(base.fmt)
    fmt.fine_delta = candidate.delta
    lut = None
    if candidate.custom:
        fmt.flags |= te.FTQ_FLAG_CUSTOM_LUT
        fmt.lut_id = te.FTQ_LUT_ID_CUSTOM
        fmt.lut_version = te.FTQ_LUT_VER_CUSTOM
        lut = te._normalize_custom_lut_np(candidate.lut.half().cpu().numpy(), fmt.lut_kind)
    fine = candidate.codes.byte().reshape(-1, 16, 16).cpu().numpy()
    # Exactly four fresh bits per pair. Adjacent nibbles are already
    # present in the low byte of the second state of each pair of states.
    tiles = np.empty((len(fine), 64 + 32 * fb), dtype="u1")
    stream = candidate.states[:, 1::2].byte().cpu().numpy()
    tiles[:, :64] = stream.reshape(-1, 16, 4)[:, :, ::-1].reshape(-1, 64)
    te._pack_fine_planes_numpy(tiles, 64, fine, fb)
    scales = candidate.scales.half().cpu().numpy().astype("<f2").view("u1")
    return te.Tensor(fmt, tiles.reshape(-1), scales, lut=lut)


def _search(x, base, cuts, rounds, factors, tune_lut, batch, use_triton, trace=None):
    fb = base.fmt.rate_q3 // 8 - 2
    delta = float(te.rate_info(rate_q3=base.fmt.rate_q3).default_delta)
    lut = torch.as_tensor(
        np.stack(te._get_builtin_lut(base.fmt.lut_kind)[:2], axis=1), device=x.device
    )
    table = _table(lut)
    scales = torch.as_tensor(base.scales.view("<f2"), device=x.device, dtype=torch.float32)
    original = _initial_states(base, x.device)
    best = _quantize(x, scales, original, table, delta, fb, lut)

    def consider(name, candidate):
        nonlocal best
        if trace is not None:
            trace(name, _pack(candidate, base, fb))
        if candidate.error < best.error:
            best = candidate

    for i in range(rounds):

        def single(states):
            trace("single", _pack(_quantize(x, scales, states, table, delta, fb, lut), base, fb))

        states = _paths(
            x,
            scales,
            lut,
            table,
            delta,
            fb,
            cuts,
            batch,
            use_triton,
            best.states,
            single if trace is not None and not i else None,
        )
        trial = _quantize(x, scales, states, table, delta, fb, lut)
        consider(f"round{i+1}", trial)
        scales = best.scales

    # Scan the fine grid on identical coarse paths. Each trial refits its own
    # integer codes and rounded scales. Never mix steps within a tensor.
    seed = best
    if factors:
        fitted_step = _step(x, seed, table, fb)
        consider("fitted_step", _quantize(x, seed.scales, seed.states, table, fitted_step, fb, lut))
    for factor in factors:
        step = float(np.float32(delta * factor))
        if step != delta:
            consider(
                f"delta_{factor}", _quantize(x, seed.scales, seed.states, table, step, fb, lut)
            )
    if trace is not None:
        trace("stock", _pack(best, base, fb))
    if tune_lut:
        seed = best
        fitted = refine_lut(
            x, seed.scales, seed.states, seed.codes, seed.delta, lut, fine_bits=fb
        ).float()
        fitted_table = _table(fitted)
        consider(
            "lut",
            _quantize(x, seed.scales, seed.states, fitted_table, seed.delta, fb, fitted, True),
        )
    return _pack(best, base, fb)


@torch.no_grad()
def encode_native_fit(
    weights,
    bpw,
    *,
    cuts=2,
    rounds=2,
    delta_factors=(0.995, 1.005),
    tune_lut=False,
    device=None,
    tile_batch_size=256,
    use_triton=None,
):
    """Search unrotated, aligned 3/4-bit FTQ1 weights offline.

    Compare against a two-pass FP16_1024 encoding by decoded squared error.
    Increase cuts for more cyclic starts and rounds for path/scale alternation.
    Fit a least-squares step and scan factors relative to the default.
    An empty tuple disables step fitting. Optional per-matrix FP16
    table fitting costs 4096 bytes if selected. The normal decoder is unchanged.
    """
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point():
        raise TypeError("expected a floating point torch.Tensor")
    if weights.ndim != 2 or any(not d or d % 16 for d in weights.shape):
        raise ValueError("weights must be nonempty with both dimensions divisible by 16")
    if bpw not in (3, 4):
        raise ValueError("bpw must be 3 or 4")
    if type(cuts) is not int or cuts not in (1, 2, 4, 8):
        raise ValueError("cuts must be 1, 2, 4 or 8")
    if type(rounds) is not int or not 1 <= rounds <= 8:
        raise ValueError("rounds must be an integer from 1 to 8")
    if type(tile_batch_size) is not int or tile_batch_size < 1:
        raise ValueError("tile_batch_size must be positive")
    if not isinstance(tune_lut, bool):
        raise TypeError("tune_lut must be a bool")
    factors = tuple(delta_factors)
    if any(isinstance(f, bool) or not 0 < f <= 2 or not math.isfinite(f) for f in factors):
        raise ValueError("delta_factors must be in (0, 2]")
    # A zero wire step selects the default. Keep all candidates inside
    # the normal FP16 step range accepted by the native GPU backends.
    default = float(te.rate_info(bpw).default_delta)
    if any(f * default < 2**-14 for f in factors):
        raise ValueError("delta_factors produce a subnormal or zero FP16 step")
    x = weights.to(device=device or weights.device, dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(x).all()):
        raise ValueError("weights must be finite")
    base = te.encode_torch(
        x,
        bpw,
        device=x.device,
        lut_kind=te.FTQ_LUT_FP16_1024,
        refine_iters=2,
        tile_batch_size=tile_batch_size,
        use_triton=use_triton,
    )
    if not bool(x.any()):
        return base
    trial = _search(x, base, cuts, rounds, factors, tune_lut, tile_batch_size, use_triton)
    source = x.cpu().numpy()

    def error(tensor):
        return np.square(np.subtract(source, tensor.decode(), dtype=np.float64)).sum()

    return trial if error(trial) < error(base) else base
