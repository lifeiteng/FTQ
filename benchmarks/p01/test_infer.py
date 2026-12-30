"""Regression coverage for profiler output on Linux CUDA builds."""
import unittest

from infer import kernel_label


class KernelNames(unittest.TestCase):
    def test_anonymous_namespace(self):
        for suffix in ("", "_bn128_bm64"):
            name = f"gemm_f16_mma{suffix}<32, 2, false, float>"
            self.assertEqual(kernel_label(f"void (anonymous namespace)::{name}(int, float*)"), name)


class ReplayControl(unittest.TestCase):
    def test_crosses_capture_order_without_changing_arms(self):
        from infer import ARMS, capture_order
        normal = capture_order(False)
        self.assertEqual(normal, list(ARMS))
        self.assertEqual(capture_order(True), normal[::-1])
        self.assertEqual(capture_order(False), normal)
