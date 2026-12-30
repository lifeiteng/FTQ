# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
"""Tests for phase-aligned search on the retained pass."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import ftq
import numpy as np


@unittest.skipUnless(find_spec("torch"), "PyTorch not installed")
class FinalCuts(unittest.TestCase):
    def setUp(self):
        import torch
        self.w = torch.from_numpy(np.random.default_rng(17).standard_normal((16, 32), dtype=np.float32))

    def test_invalid(self):
        for count in (0, -1, 1.5, 3, 8, True):
            with self.assertRaisesRegex(ValueError, "final_cuts"):
                ftq.encode_torch(self.w, bpw=3, final_cuts=count, device="cpu")

    def test_retained_pass_and_compatibility(self):
        import ftq.torch_encode as te
        kw = dict(bpw=4, device="cpu", refine_iters=2, tile_batch_size=1, lut_kind=ftq.FTQ_LUT_FP16_1024)
        base = ftq.encode_torch(self.w, **kw)
        self.assertEqual(base.to_bytes(), ftq.encode_torch(self.w, final_cuts=1, **kw).to_bytes())
        with patch.object(te, "viterbi_exact_batch", wraps=te.viterbi_exact_batch) as search:
            improved = ftq.encode_torch(self.w, final_cuts=4, **kw)
        self.assertEqual(search.call_count, 2 * (1 + 4))
        self.assertEqual(len(base.to_bytes()), len(improved.to_bytes()))
        self.assertEqual(base.fmt.fine_delta, improved.fmt.fine_delta)
        self.assertLess(np.linalg.norm(improved.decode() - self.w.numpy()),
                        np.linalg.norm(base.decode() - self.w.numpy()))

    def test_row_tile_fractional_and_dense(self):
        for row, rate in [(True, 3.125), (False, 2.0), (False, 4.25)]:
            w = self.w[:1] if row else self.w
            kw = dict(bpw=rate, row_tile=row, device="cpu", refine_iters=1)
            losses = []
            for cuts in (1, 2, 4):
                tensor = ftq.encode_torch(w, final_cuts=cuts, **kw)
                restored = ftq.from_bytes(tensor.to_bytes()).decode()
                losses.append(float(np.linalg.norm(restored - w.numpy())))
            self.assertLessEqual(losses[1], losses[0] + 1e-6)
            self.assertLessEqual(losses[2], losses[1] + 1e-6)

    def test_native_step_and_chunk_boundaries(self):
        import torch
        kw = dict(device="cpu", bpw=4, refine_iters=2, final_cuts=2, refit_fine_delta=False,
                  lut_kind=ftq.FTQ_LUT_FP16_1024, importance=torch.arange(32, dtype=torch.float32))
        w = self.w.repeat(2, 1)
        a = ftq.encode_torch(w, tile_batch_size=3, **kw)
        b = ftq.encode_torch(w, tile_batch_size=1, **kw)
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(a.fmt.fine_delta, ftq.rate_info(rate_q3=32).default_delta)
        with self.assertRaisesRegex(ValueError, "refit_fine_delta"):
            ftq.encode_torch(w, bpw=4, device="cpu", refit_fine_delta="no")

    def test_dense_importance_strips(self):
        import torch
        kw = dict(device="cpu", bpw=3, refine_iters=1, final_cuts=2, tile_batch_size=1)
        regular = ftq.encode_torch(self.w, **kw)
        dense = ftq.encode_torch(self.w, importance=torch.eye(32), **kw)
        np.testing.assert_allclose(dense.decode(), regular.decode(), atol=1e-6)

    def test_cuda_final_pass_triton_parity(self):
        import torch
        from ftq.triton_viterbi import triton_available
        if not triton_available():
            self.skipTest("CUDA + Triton not available")
        weights = self.w.cuda()
        for bits, cuts in ((3, 2), (4, 4)):
            with self.subTest(bits=bits, cuts=cuts):
                config = dict(bpw=bits, refine_iters=2, hadamard=True, device="cuda",
                              refit_fine_delta=False, final_cuts=cuts,
                              lut_kind=ftq.FTQ_LUT_FP16_1024)
                triton = ftq.encode_torch(weights, use_triton=True, **config)
                fallback = ftq.encode_torch(weights, use_triton=False, **config)
                self.assertEqual(triton.to_bytes(), fallback.to_bytes())
