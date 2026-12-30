# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""Tests for fitting an FP16 lookup table to native tile assignments."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch not installed")
class FitLut(unittest.TestCase):
    def test_weighted_signed_centroids(self):
        import torch
        from ftq._fit_lut import refine_lut

        # States 1 and 5169 share entry 782 with opposite first-coordinate signs.
        # State 0 uses entry 0. Three tile rows distinguish tiling from a
        # plain matrix reshape and a zero scale must make its row irrelevant.
        states = torch.ones((6, 128), dtype=torch.int32)
        states[1::2] = 5169
        states[2, 5:] = 0
        scales = np.linspace(0.5, 2.0, 48, dtype=np.float32)
        scales[0] = 0
        lut = torch.full((1024, 2), 0.75, dtype=torch.float32)
        rng = np.random.default_rng(173)
        for bits in (1, 2):
            with self.subTest(fine_bits=bits):
                fine = rng.integers(0, 1 << bits, size=(6, 256), dtype=np.int32)
                weights = np.empty((48, 32), dtype=np.float32)
                numerator = np.zeros((1024, 2))
                denominator = np.zeros(1024)
                delta = 0.125
                fhalf = ((1 << bits) - 1) * 0.5
                for tile, stream in enumerate(states.numpy()):
                    for pair, state in enumerate(stream):
                        h = (int(state) * 0x61C88647) & 0xFFFFFFFF
                        entry = h >> 21 & 1023
                        scale = float(scales[tile // 2 * 16 + pair // 8])
                        denominator[entry] += scale * scale
                        for side, sign_bit in enumerate((15, 31)):
                            sign = 1 - 2 * (h >> sign_bit & 1)
                            row = tile // 2 * 16 + pair // 8
                            col = tile % 2 * 16 + 2 * (pair % 8) + side
                            correction = delta * (int(fine[tile, 2 * pair + side]) - fhalf)
                            value = (0.35 if side == 0 else 1.3) + 0.2 * np.sin(row + col)
                            weights[row, col] = scale * (sign * value + correction)
                            if not scale:
                                weights[row, col] = 500
                            residual = float(weights[row, col]) - scale * correction
                            numerator[entry, side] += scale * sign * residual

                penalty = 8.0 * np.square(scales.astype(np.float64)).mean()
                expected = (numerator + penalty * lut.numpy()) / (denominator[:, None] + penalty)
                got = refine_lut(
                    torch.from_numpy(weights), torch.from_numpy(scales), states,
                    torch.from_numpy(fine), delta, lut, fine_bits=bits,
                )
                self.assertEqual(got.dtype, torch.float16)
                np.testing.assert_array_equal(got.numpy(), expected.astype(np.float16))
                np.testing.assert_array_equal(got[1023].numpy(), np.full(2, 0.75))

    def test_all_zero_scales_keep_prior(self):
        import torch
        from ftq._fit_lut import refine_lut

        lut = torch.full((1024, 2), 0.625)
        result = refine_lut(
            torch.zeros((16, 16)), torch.zeros(16), torch.zeros((1, 128), dtype=torch.int32),
            torch.zeros((1, 256), dtype=torch.int32), 0.125, lut, fine_bits=1,
        )
        torch.testing.assert_close(result, lut.half(), rtol=0, atol=0)

    def test_invalid_shapes_and_fine_bits(self):
        import torch
        from ftq._fit_lut import refine_lut

        w = torch.zeros((16, 16))
        scales = torch.ones(16)
        states = torch.zeros((1, 128), dtype=torch.int32)
        fine = torch.zeros((1, 256), dtype=torch.int32)
        lut = torch.ones((1024, 2))
        for data in ((w[:-1], scales, states, fine, 1, lut),
                     (w, scales, states, fine, 3, lut),
                     (w, scales, states[:, :-1], fine, 1, lut),
                     (w, scales, states, fine[:, :-1], 1, lut)):
            w1, sc1, st1, fi1, bits, table = data
            with self.assertRaises(ValueError):
                refine_lut(w1, sc1, st1, fi1, 0.125, table, fine_bits=bits)

    def test_fit_round_trip_through_native_wire(self):
        import ctypes

        import ftq
        import torch
        from ftq._fit_lut import refine_lut
        from ftq.torch_encode import _pack_tiles_numpy

        rng = np.random.default_rng(19)
        scales = np.linspace(0.5, 1.5, 32, dtype="<f2")
        nibbles = rng.integers(0, 16, size=(4, 128), dtype=np.int32)
        states = nibbles.copy()
        for lag in (1, 2, 3):
            states |= np.roll(nibbles, lag, axis=1) << (4 * lag)
        start = np.full((1024, 2), 0.75, dtype=np.float16)
        target = np.full((1024, 2), [0.25, 1.25], dtype=np.float16)
        for bpw in (3, 4):
            with self.subTest(bpw=bpw):
                bits = bpw - 2
                codes = rng.integers(0, 1 << bits, size=(4, 16, 16), dtype=np.uint8)
                payload = _pack_tiles_numpy(states, codes, nc=32, fb=bits).ravel()
                fmt = ftq.FtqFormat()
                ftq._lib().ftq_format_init(ctypes.byref(fmt), 32, 32, bpw * 8)
                fmt.flags = ftq.FTQ_FLAG_CUSTOM_LUT
                fmt.lut_kind = ftq.FTQ_LUT_FP16_1024
                fmt.lut_id = ftq.FTQ_LUT_ID_CUSTOM
                fmt.lut_version = ftq.FTQ_LUT_VER_CUSTOM
                fmt.fine_delta = 0.125

                def decode(lut):
                    raw_lut = ftq._normalize_custom_lut_np(lut, fmt.lut_kind)
                    tensor = ftq.Tensor(fmt, payload, scales.view(np.uint8), lut=raw_lut)
                    wire = tensor.to_bytes()
                    return ftq.from_bytes(wire).decode(), len(wire)

                expected, _ = decode(target)
                base, length = decode(start)
                updated = refine_lut(
                    torch.from_numpy(expected.copy()), torch.from_numpy(scales.astype(np.float32)),
                    torch.from_numpy(states), torch.from_numpy(codes.reshape(4, 256)),
                    fmt.fine_delta, torch.from_numpy(start), fine_bits=bits,
                )
                recon, updated_length = decode(updated.numpy())
                self.assertEqual(length, updated_length)
                self.assertLess(np.square(recon - expected).sum(), np.square(base - expected).sum())
