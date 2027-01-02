#!/usr/bin/env python3
"""Regression tests for the hardware efficiency acceptance gate."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from check_efficiency import compare, parse_rows, validate


class EfficiencyGateTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(backend="cpu", device="cpu-test", rows=128, cols=256,
                           tokens=[1, 16], moe_rates=[32], experts=4, topk=2,
                           iters=10, warmup=2, threads=1, mode="f32",
                           gpu=None, vk_device=None)
        self.rows = [dict(kind="copy", hardware="host", bytes=134217728, samples_us=[100] * 10)]
        for tokens, dense_kind in [(1, "decode"), (16, "prefill")]:
            for kind, topk in [(dense_kind, 1), ("moe", 2)]:
                self.rows.append(dict(kind=kind, backend="cpu", tokens=tokens, q3=32,
                                      rows=128, cols=256, topk=topk, active=topk,
                                      path=1, scratch=0, bytes=20000, rel_l2=0.0001,
                                      samples_us=[10] * 10))

    def test_requires_every_case(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            validate(self.config, self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "missing"):
            validate(self.config, self.rows[1:])

    def test_detects_duplicates_and_wrong_backend(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.config, self.rows + [self.rows[-1]])
        self.rows[1]["backend"] = "cuda"
        with self.assertRaisesRegex(ValueError, "backend"):
            validate(self.config, self.rows)

    def test_rejects_bad_numbers(self):
        for field, bad in [
            ("rel_l2", 0.003), ("rel_l2", float("nan")), ("rel_l2", -0.01),
            ("samples_us", []), ("samples_us", [0] * 10),
            ("samples_us", [float("inf")] * 10),
        ]:
            with self.subTest(field=field, bad=bad):
                rows = copy.deepcopy(self.rows)
                rows[1][field] = bad
                with self.assertRaisesRegex(ValueError, field):
                    validate(self.config, rows)

    def test_rejects_skips_and_malformed_output(self):
        logs = "\n".join("FTQ_HW " + json.dumps(row) for row in self.rows)
        self.assertEqual(parse_rows(logs), self.rows)
        for text in ("[SKIP] device not available", "FTQ_HW {malformed",
                     "FTQ_HW null"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_rows(logs + "\n" + text)

    def test_baseline_must_match_configuration(self):
        before = validate(self.config, self.rows)
        for option, new_value in [("device", "different"), ("threads", 8)]:
            with self.subTest(option=option):
                after = validate({**self.config, option: new_value}, self.rows)
                with self.assertRaisesRegex(ValueError, option):
                    compare(before, after, .1, .2)

    def test_rejects_hidden_path_and_scratch_regressions(self):
        before = validate(self.config, copy.deepcopy(self.rows))
        self.rows[1]["path"] = 2
        self.rows[2]["scratch"] = 4096
        failures = compare(before, validate(self.config, self.rows), .1, .2)
        self.assertTrue(any("path" in f for f in failures))
        self.assertTrue(any("scratch" in f for f in failures))

    def test_rejects_hardware_mismatch(self):
        baseline = validate(self.config, copy.deepcopy(self.rows))
        self.rows[0]["hardware"] = "different"
        with self.assertRaisesRegex(ValueError, "hardware"):
            compare(baseline, validate(self.config, self.rows), .1, .2)

    def test_no_implicit_fp_fallback(self):
        self.config.update(mode="w8a8", require_w8a8_prefill=True)
        with self.assertRaisesRegex(ValueError, "W8A8"):
            validate(self.config, self.rows)
        for row in self.rows:
            if row.get("tokens", 0) >= 16:
                row["path"] = 3
        validate(self.config, self.rows)

    def test_detects_unstable_copy_reference(self):
        before = validate(self.config, copy.deepcopy(self.rows))
        self.rows[0]["samples_us"] = [500] * 10
        failures = compare(before, validate(self.config, self.rows), .1, .2)
        self.assertTrue(any("copy" in f for f in failures))

    def test_correctness_and_timing_regressions(self):
        before = validate(self.config, self.rows)
        self.assertEqual(compare(before, before, .1, .2), [])
        self.rows[1]["samples_us"] = [12] * 10
        self.rows[2]["samples_us"] = [10] * 8 + [14, 14]
        after = validate(self.config, self.rows)
        failures = compare(before, after, .1, .2)
        self.assertTrue(any("decode" in fail and "p50" in fail for fail in failures))
        self.assertTrue(any("moe" in fail and "p90" in fail for fail in failures))

    def test_bandwidth_and_flops_units(self):
        report = validate(self.config, self.rows)
        self.assertAlmostEqual(report["cases"][0]["copy_gb_s"], 1342.17728)
        self.assertAlmostEqual(report["cases"][1]["useful_gb_s"], 2)
        self.assertAlmostEqual(report["cases"][1]["useful_tops"], 0.0065536)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--bench":
        cmd = [str(Path(sys.argv[2]).resolve()), "--backend", "cpu", "--rows", "128",
               "--cols", "256", "--tokens", "1,16", "--moe-rates", "32",
               "--experts", "4", "--topk", "2", "--mode", "f32", "--warmup", "1",
               "--iters", "2", "--cold-mb", "0", "--threads", "1"]
        dense = subprocess.run([*cmd, "--suite", "dense"], capture_output=True, text=True)
        kinds = {row["kind"] for row in parse_rows(dense.stdout)}
        if dense.returncode or not {"decode", "prefill"} <= kinds:
            sys.exit("CPU dense did not run decode and prefill:\n" + dense.stdout + dense.stderr)
        moe = subprocess.run([*cmd, "--suite", "moe-rot"], capture_output=True, text=True)
        if not moe.returncode:
            sys.exit("CPU moe-rot exited successfully:\n" + moe.stdout)
        del sys.argv[1:]
    unittest.main()
