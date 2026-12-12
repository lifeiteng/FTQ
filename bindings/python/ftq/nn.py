# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""
FTQ — Thin Reference PyTorch `FTQLinear` Inference Module

Demonstrates the Decode (m = 1) and Rotated Prefill (m > 1) execution contracts:
  - Stored padded INT8 weights (`dequant_i8(padded=True)`) + per-row FP32 scales + optional
    input/output FWHT-128 signs are cached on the target PyTorch device once at load time.
    For tile rows eligible for the exact INT8 grid path without per-row overflow (`[-127, 127]`),
    weights use `stored_row_scale / 64`; off-grid tile rows and overflowing rows fall back to
    per-row absmax INT8 quantization (`absmax / 127`).
  - Decode (`batch == 1` on CPU): executes directly via native `ftq.Tensor.gemv`.
  - Prefill (`batch > 1`, or GPU): pads activations `X[M, K]` -> `[M, padded_K]`, applies input
    FWHT-128 (if `FTQ_F_ROT_IN_128`), executes stored-domain GEMM against the FULL padded stored
    weight matrix (`[padded_N, padded_K]`), applies output inverse FWHT-128 (if `FTQ_F_ROT_OUT_128`),
    and crops back to `[M, N]` — matching Decode GEMV even on non-128-multiple shapes (e.g. 17x19).
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn

from . import FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, Tensor
from .torch_encode import _fwht128_rows


def _unpack_packed_signs(packed: np.ndarray, count: int) -> torch.Tensor:
    bits = np.unpackbits(np.ascontiguousarray(packed, dtype=np.uint8), bitorder="little")[:count]
    return torch.from_numpy(np.where(bits != 0, -1.0, 1.0).astype(np.float32))


class FTQLinear(nn.Module):
    """Reference PyTorch linear layer backed by an encoded `ftq.Tensor`."""

    def __init__(
        self,
        ftq_tensor: Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.ftq_tensor = ftq_tensor
        self.out_features, self.in_features = ftq_tensor.shape
        flags = int(ftq_tensor.fmt.flags)
        self.rot_in = bool(flags & FTQ_F_ROT_IN_128)
        self.rot_out = bool(flags & FTQ_F_ROT_OUT_128)

        # Dequantize FULL stored padded INT8 matrix into stored-domain INT8 codes + dst_row_scales (`w_scales_padded`).
        q8_pad, sc_pad = ftq_tensor.dequant_i8(padded=True)
        self.padded_out, self.padded_in = int(q8_pad.shape[0]), int(q8_pad.shape[1])

        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.register_buffer("w_q8_padded", torch.from_numpy(q8_pad.copy()).to(dev))
        self.register_buffer("w_scales_padded", torch.from_numpy(sc_pad.copy()).to(dev))

        if self.rot_in:
            self.register_buffer("signs_in", _unpack_packed_signs(ftq_tensor.signs_in, self.padded_in).to(dev))
        else:
            self.signs_in = None

        if self.rot_out:
            self.register_buffer("signs_out", _unpack_packed_signs(ftq_tensor.signs_out, self.padded_out).to(dev))
        else:
            self.signs_out = None

        if bias is not None:
            if bias.ndim != 1 or bias.shape[0] != self.out_features:
                raise ValueError(f"bias must have shape ({self.out_features},), got {tuple(bias.shape)}")
            self.register_buffer("bias", bias.detach().to(device=dev, dtype=torch.float32).clone())
        else:
            self.bias = None

    @classmethod
    def from_ftq_tensor(
        cls,
        ftq_tensor: Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "FTQLinear":
        return cls(ftq_tensor, bias=bias, device=device)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Buffers were overwritten from state_dict; drop the stale original ftq_tensor handle so
        # M == 1 and M > 1 both evaluate against the restored weights.
        self.ftq_tensor = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dim {self.in_features}, got {x.shape[-1]}")
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        dev = self.w_q8_padded.device
        x2d = x.reshape(-1, self.in_features).to(device=dev, dtype=torch.float32)
        M = x2d.shape[0]

        if M == 1 and dev.type == "cpu" and self.ftq_tensor is not None:
            y_np = self.ftq_tensor.gemv(x2d[0].contiguous().numpy())
            y = torch.from_numpy(y_np).unsqueeze(0)
            if self.bias is not None:
                y = y + self.bias[None, :]
            return y.reshape(*orig_shape, self.out_features).to(dtype=orig_dtype)

        # Pad input activations to padded_in and apply forward input FWHT-128: R_in x = H_128 diag(s_in) x
        if self.padded_in != self.in_features:
            x_pad = torch.zeros((M, self.padded_in), dtype=torch.float32, device=dev)
            x_pad[:, : self.in_features] = x2d
        else:
            x_pad = x2d
        if self.signs_in is not None:
            x_pad = _fwht128_rows(x_pad, self.signs_in)

        # Stored-domain GEMM against full [padded_out, padded_in] weights
        # For CUDA W8A8 integer Tensor Cores, x_pad can be dynamically quantized per-token to int8
        # and multiplied with w_q8_padded via torch._int_mm, then scaled before inverse FWHT_out.
        w_f32 = self.w_q8_padded.to(torch.float32)
        y_pad = torch.matmul(x_pad, w_f32.T) * self.w_scales_padded[None, :]

        # Output inverse FWHT-128: R_out^T y' = diag(s_out) H_128 y'
        if self.signs_out is not None:
            # H_128 without pre-sign, then post-sign multiply by signs_out
            ones = torch.ones((self.padded_out,), dtype=torch.float32, device=dev)
            y_pad = _fwht128_rows(y_pad, ones) * self.signs_out[None, :]

        y = y_pad[:, : self.out_features]
        if self.bias is not None:
            y = y + self.bias[None, :]
        return y.reshape(*orig_shape, self.out_features).to(dtype=orig_dtype)
