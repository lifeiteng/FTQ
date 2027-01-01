"""Budgeted CPU search must improve real decoded errors with frozen scales."""
import unittest

import numpy as np

import ftq


class AdaptiveTest(unittest.TestCase):
    def test_budget(self):
        w = np.random.default_rng(0).standard_normal((5, 128), dtype=np.float32)
        for budget in (1, 33, -1, 2.5, True):
            with self.assertRaises(ValueError):
                ftq.encode(w, row_tile=True, closure_budget=budget)
        with self.assertRaises(ValueError):
            ftq.encode(w, quality=ftq.FTQ_QUALITY_FAST, closure_budget=6)
        base = ftq.encode(w, row_tile=True)
        np.testing.assert_array_equal(base.decode(), ftq.encode(w, row_tile=True, closure_budget=0).decode())
        for mat, lk in (
            (w, ftq.FTQ_LUT_INT8_1024),
            (np.random.default_rng(0).standard_normal((32, 128), dtype=np.float32), ftq.FTQ_LUT_DEFAULT),
        ):
            errors = []
            for budget in (0, 2, 6, 32):
                t = ftq.encode(mat, row_tile=True, lut_kind=lk, closure_budget=budget)
                errors.append(np.sum((t.decode().astype(np.float64) - mat) ** 2, axis=1))
            for prev, curr in zip(errors, errors[1:]):
                np.testing.assert_array_less(curr, prev + 1e-10)
            self.assertLess(errors[2].sum(), errors[0].sum())
            self.assertLess(errors[3].sum(), errors[2].sum())

    def test_tile_guard(self):
        rng = np.random.default_rng(42)
        w = rng.standard_normal((31, 29), dtype=np.float32)
        w *= np.geomspace(0.01, 10, 31).astype(np.float32)[:, None]
        for kwargs in (dict(rate_q3=17), dict(rate_q3=48),
                       dict(row_rates_q3=[8, 64]), dict(rate_q3=24, fit_custom_lut=True)):
            base = ftq.encode(w, **kwargs)
            improved = ftq.encode(w, closure_budget=6, **kwargs)
            for t in (base, improved):
                self.assertTrue(np.isfinite(t.decode()).all())
            def errors(t):
                e = np.pad((t.decode().astype(np.float64) - w) ** 2, ((0, 1), (0, 3)))
                return e.reshape(2, 16, 2, 16).sum(axis=(1, 3))
            np.testing.assert_array_less(errors(improved), errors(base) + 1e-10)

    def test_feedback_and_rotation(self):
        rng = np.random.default_rng(11)
        w = rng.standard_normal((16, 32), dtype=np.float32)
        h = np.eye(32, dtype=np.float32) + np.float32(0.01)
        for kwargs in (dict(importance=h), dict(rot_in=True), dict(rot_out=True)):
            base = ftq.encode(w, rate_q3=16, **kwargs)
            t = ftq.encode(w, rate_q3=16, closure_budget=6, **kwargs)
            np.testing.assert_array_equal(t.scales, base.scales)
            self.assertTrue(np.isfinite(t.decode()).all())
            self.assertEqual(t.decode().shape, w.shape)
            if "importance" not in kwargs:
                # The padded transform preserves the full squared norm.
                def loss(enc):
                    stored = enc.decode(keep_rotated=True, padded=True).astype(np.float64)
                    logical = enc.decode().astype(np.float64)
                    return np.sum(stored**2) - 2 * np.sum(w * logical)
                self.assertLessEqual(loss(t), loss(base) + 1e-4)
