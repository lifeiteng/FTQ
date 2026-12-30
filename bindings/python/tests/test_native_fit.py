# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""Regression coverage for offline search in the native fixed-rate format."""

from importlib.util import find_spec
import unittest

import ftq
import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch not installed")
class NativeFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.previous_threads))

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def weights(self):
        rng = np.random.default_rng(2026)
        w = rng.standard_normal((32, 32), dtype=np.float32)
        w *= np.geomspace(0.125, 4.0, 32, dtype=np.float32)[:, None]
        w[4, 17] *= 8
        w[0] = 0
        return self.torch.from_numpy(w)

    def assert_native_wire(self, blob, w, bits, custom_allowed=False):
        self.assertEqual(blob[:4], b"FTQ1")
        restored = ftq.from_bytes(blob)
        fmt = restored.fmt
        self.assertEqual((fmt.rows, fmt.cols), tuple(w.shape))
        self.assertEqual(fmt.rate_q3, 8 * bits)
        self.assertEqual(fmt.scale_kind, ftq.FTQ_SCALE_FP16)
        self.assertEqual(fmt.lut_kind, ftq.FTQ_LUT_FP16_1024)
        allowed_flags = (0, ftq.FTQ_FLAG_CUSTOM_LUT) if custom_allowed else (0,)
        self.assertIn(fmt.flags, allowed_flags)
        self.assertEqual(restored.payload.nbytes, w.numel() * bits // 8)
        self.assertEqual(restored.scales.nbytes, w.shape[0] * 2)
        overhead = 4096 if fmt.flags & ftq.FTQ_FLAG_CUSTOM_LUT else 0
        self.assertEqual(
            len(blob), 64 + restored.payload.nbytes + restored.scales.nbytes + overhead
        )
        self.assertIsNone(restored.row_meta)
        self.assertEqual(restored.to_bytes(), blob)
        decoded = restored.decode()
        self.assertTrue(np.isfinite(decoded).all())
        x = np.linspace(-1.0, 1.0, w.shape[1], dtype=np.float32)
        np.testing.assert_allclose(restored.gemv(x), decoded @ x, rtol=1e-5, atol=2e-6)
        return np.square(decoded.astype(np.float64) - w.numpy()).sum()

    def test_search_and_scale_fit_keep_or_improve_resident_wire(self):
        w = self.weights()
        for bits in (3, 4):
            with self.subTest(bits=bits):
                base = ftq.encode_torch(
                    w, bits, refine_iters=2, lut_kind=ftq.FTQ_LUT_FP16_1024, device="cpu"
                )
                base_sse = self.assert_native_wire(base.to_bytes(), w, bits)
                optimized = ftq.encode_native_fit(
                    w, bits, cuts=4, rounds=2, delta_factors=(), device="cpu", tile_batch_size=1
                )
                sse = self.assert_native_wire(optimized.to_bytes(), w, bits)
                self.assertLessEqual(sse, base_sse * (1 + 1e-6))
                unchunked = ftq.encode_native_fit(
                    w, bits, cuts=4, rounds=2, delta_factors=(), device="cpu", tile_batch_size=3
                )
                self.assertEqual(optimized.to_bytes(), unchunked.to_bytes())

    def test_fine_delta_selection_and_optional_lut_use_native_reader(self):
        w = self.weights()
        for bits in (3, 4):
            with self.subTest(bits=bits):
                base = ftq.encode_torch(
                    w, bits, refine_iters=2, lut_kind=ftq.FTQ_LUT_FP16_1024, device="cpu"
                )
                base_sse = self.assert_native_wire(base.to_bytes(), w, bits)
                candidate = ftq.encode_native_fit(
                    w,
                    bits,
                    cuts=2,
                    rounds=1,
                    delta_factors=(0.9, 1.1),
                    tune_lut=True,
                    device="cpu",
                )
                sse = self.assert_native_wire(candidate.to_bytes(), w, bits, custom_allowed=True)
                self.assertLessEqual(sse, base_sse * (1 + 1e-6))

    def test_polish_scores_the_stored_lut_and_preserves_the_incumbent(self):
        w = self.weights()[:16].clone()
        w[1, 8:12] *= 12
        for bits in (3, 4):
            opts = dict(device="cpu", tune_lut=True, cuts=1, rounds=1)
            previous = ftq.encode_native_fit(w, bits, **opts)
            polished = ftq.encode_native_fit(w, bits, polish_rounds=2, **opts)
            old = self.assert_native_wire(previous.to_bytes(), w, bits, custom_allowed=True)
            new = self.assert_native_wire(polished.to_bytes(), w, bits, custom_allowed=True)
            self.assertLessEqual(new, old)
            np.testing.assert_array_equal(polished.decode()[0], 0)

    def test_tensor_training_retains_native_incumbent(self):
        w = self.weights()[:16].clone()
        w[1, 8:12] *= 12
        for bits in (3, 4):
            opts = dict(device="cpu", tune_lut=True, cuts=1, rounds=1, polish_rounds=1)
            previous = ftq.encode_native_fit(w, bits, **opts)
            learned = ftq.encode_native_fit(w, bits, tensor_rounds=3, **opts)
            old = self.assert_native_wire(previous.to_bytes(), w, bits, custom_allowed=True)
            new = self.assert_native_wire(learned.to_bytes(), w, bits, custom_allowed=True)
            self.assertLessEqual(new, old)
            np.testing.assert_array_equal(learned.decode()[0], 0)
            self.assertTrue(learned.fmt.flags & ftq.FTQ_FLAG_CUSTOM_LUT)
            self.assertLess(new, old)

    def test_tensor_training_options(self):
        w = self.weights()
        for n in (-1, 33, True, 1.5):
            with self.assertRaisesRegex(ValueError, "tensor_rounds"):
                ftq.encode_native_fit(w, 3, tune_lut=True, tensor_rounds=n)
        with self.assertRaisesRegex(ValueError, "tune_lut"):
            ftq.encode_native_fit(w, 3, tensor_rounds=1)

    def test_seed_handles_correlated_pairs_and_isolated_peaks(self):
        from ftq.native_fit import _shape_seed

        torch = self.torch
        lut = torch.linspace(0.01, 3.5, 2048).reshape(1024, 2)
        separate = torch.zeros((16, 256))
        separate[1:, 0::2] = 1
        separate[1, 0] = 32
        paired = separate.clone()
        paired[:, 1::2] = paired[:, 0::2]
        for fb in (1, 2):
            seeds = []
            for x in (separate, paired):
                t, scales, step = _shape_seed(x, lut, fb)
                self.assertEqual(t.shape, (1024, 2))
                self.assertTrue(torch.equal(t, t.half().float()))
                self.assertTrue(torch.equal(scales, scales.half().float()))
                self.assertTrue(torch.isfinite(t).all() and (t >= 0).all())
                self.assertTrue(torch.isfinite(scales).all() and (scales[1:] > 0).all())
                self.assertEqual(scales[0], 0)
                t2, scales2, step2 = _shape_seed(x * 2, lut, fb)
                self.assertTrue(torch.equal(t, t2))
                self.assertTrue(torch.equal(scales * 2, scales2))
                self.assertEqual(step, step2)
                seeds.append(t)
            self.assertFalse(torch.equal(*seeds))

    def test_polish_options(self):
        for options in (dict(polish_rounds=1), dict(polish_rounds=True, tune_lut=True),
                        dict(polish_rounds=-1, tune_lut=True), dict(polish_rounds=33, tune_lut=True)):
            with self.assertRaisesRegex(ValueError, "polish_rounds"):
                ftq.encode_native_fit(self.weights(), 3, device="cpu", **options)

    def test_zero_matrix_preserves_zero_and_native_format(self):
        w = self.torch.zeros((16, 16))
        candidate = ftq.encode_native_fit(w, 3, cuts=2, rounds=2, device="cpu")
        self.assertEqual(self.assert_native_wire(candidate.to_bytes(), w, 3), 0)

    def test_incumbent_cyclic_windows_match_native_decoder(self):
        import ftq.torch_encode as te
        from ftq.native_fit import _initial_states, _table, _rows

        w = self.weights()
        for bits in (3, 4):
            t = ftq.encode_torch(
                w, bits, refine_iters=1, device="cpu", lut_kind=ftq.FTQ_LUT_FP16_1024
            )
            st = _initial_states(t, w.device)
            lut = self.torch.tensor(np.stack(te._get_builtin_lut(t.fmt.lut_kind)[:2], axis=1))
            q = _rows(_table(lut)[st.long()].reshape(-1, 256), w.shape)
            actual = (
                t.decode()
                / np.where(t.scales.view("<f2") > 0, t.scales.view("<f2"), 1).astype("f")[:, None]
            )
            steps = (actual - q.numpy()) / t.fmt.fine_delta + ((1 << (bits - 2)) - 1) * 0.5
            steps = steps[t.scales.view("<f2") > 0]
            np.testing.assert_allclose(steps, np.rint(steps), atol=2e-5)
            self.assertGreaterEqual(np.rint(steps).min(), 0)
            self.assertLess(np.rint(steps).max(), 1 << (bits - 2))

    def test_packed_candidates_match_generic_packer(self):
        import ftq.torch_encode as te
        from ftq.native_fit import _Candidate, _initial_states, _pack

        w = self.weights()
        for bits in (3, 4):
            t = ftq.encode_torch(
                w, bits, refine_iters=1, device="cpu", lut_kind=ftq.FTQ_LUT_FP16_1024
            )
            states = _initial_states(t, w.device)
            codes = self.torch.arange(len(states) * 256).reshape(-1, 256) % (1 << (bits - 2))
            candidate = _Candidate(
                states, codes, self.torch.ones(len(w)), t.fmt.fine_delta, None, 0.0
            )
            expected = te._pack_tiles_numpy(
                states.numpy(), codes.byte().numpy().reshape(-1, 16, 16), 32, bits - 2
            )
            np.testing.assert_array_equal(_pack(candidate, t, bits - 2).payload, expected.ravel())

    def test_tiny_step_cannot_alias_default_delta(self):
        with self.assertRaisesRegex(ValueError, "delta"):
            ftq.encode_native_fit(
                self.weights(), 3, device="cpu", cuts=1, rounds=1, delta_factors=(1e-300,)
            )

    def test_extreme_candidate_scores_stay_finite(self):
        from ftq.native_fit import _project

        x = self.torch.full((16, 32), 1e30)
        _, score = _project(x, self.torch.ones_like(x), self.torch.ones(16))
        self.assertTrue(np.isfinite(score))

    def test_invalid_options_and_inputs_are_rejected(self):
        w = self.weights()
        for kw in (
            dict(cuts=3),
            dict(cuts=True),
            dict(rounds=0),
            dict(rounds=9),
            dict(delta_factors=(0,)),
            dict(delta_factors=(float("nan"),)),
            dict(delta_factors=(2.01,)),
            dict(tile_batch_size=0),
        ):
            with self.subTest(options=kw), self.assertRaises((TypeError, ValueError)):
                ftq.encode_native_fit(w, 3, device="cpu", **kw)
        for x in (
            w[:, :17],
            w[:0],
            w[0],
            w.unsqueeze(0),
            w.to(self.torch.int8),
            w.clone().fill_(float("nan")),
        ):
            with self.subTest(shape=x.shape, dtype=x.dtype), self.assertRaises(
                (TypeError, ValueError)
            ):
                ftq.encode_native_fit(x, 4, device="cpu")
        with self.assertRaises((TypeError, ValueError)):
            ftq.encode_native_fit(w, 3.125, device="cpu")


if __name__ == "__main__":
    unittest.main()
