# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""Tests for Packed E2M1 1024B LUT (`FTQ_LUT_E2M1_1024`) across Python FFI, Safetensors I/O, and PyTorch encoder."""

import gc
import json
import os
import struct
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import ftq

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch


class PackedE2M1LutBindingTests(unittest.TestCase):
    def _snr_db(self, ref: np.ndarray, rec: np.ndarray) -> float:
        sig = float(np.sum(ref.astype(np.float64) ** 2))
        err = float(np.sum((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
        return 10.0 * np.log10(sig / (err + 1e-30))

    def test_exports_library_env_and_default_lut_id(self):
        required_exports = (
            "FTQ_HAS_PACKED_E2M1_LUT",
            "FTQ_LUT_E2M1_1024",
            "FTQ_LUT_ID_E2M1_S150",
            "FTQ_LUT_ID_E2M1_R165",
            "FTQ_LUT_ID_E2M1_P1_ROT",
            "FTQ_LUT_ID_E2M1_P1_UNROT",
            "FTQ_LUT_ID_E2M1_P1_ROT_LO",
            "ftq_default_lut_id",
            "builtin_lut_e2m1_1024",
        )
        for sym in required_exports:
            self.assertTrue(hasattr(ftq, sym), f"missing ftq.{sym}")
            self.assertIn(sym, ftq.__all__, f"{sym} missing from ftq.__all__")

        self.assertEqual(ftq.FTQ_HAS_PACKED_E2M1_LUT, 1)
        self.assertEqual(ftq.FTQ_LUT_E2M1_1024, 4)
        self.assertEqual(ftq.FTQ_LUT_ID_E2M1_S150, 2)
        self.assertEqual(ftq.FTQ_LUT_ID_E2M1_R165, 3)
        self.assertEqual(ftq.FTQ_LUT_ID_E2M1_P1_ROT, 4)
        self.assertEqual(ftq.FTQ_LUT_ID_E2M1_P1_UNROT, 5)
        self.assertEqual(ftq.FTQ_LUT_ID_E2M1_P1_ROT_LO, 6)

        # Verify FTQ_LIBRARY_PATH environment variable is honored by _find_library()
        cur_lib = ftq._find_library()
        with patch.dict(os.environ, {"FTQ_LIB_PATH": "", "FTQ_LIB": "", "FTQ_LIBRARY_PATH": str(cur_lib)}):
            self.assertEqual(ftq._find_library(), cur_lib)

        # Exhaustively verify ftq_default_lut_id parity with include/ftq/ftq_format.h
        for lk in (
            ftq.FTQ_LUT_INT8_1024,
            ftq.FTQ_LUT_INT8_512,
            ftq.FTQ_LUT_FP16_1024,
            ftq.FTQ_LUT_FP16_512,
            ftq.FTQ_LUT_E2M1_1024,
        ):
            for fl in (0, ftq.FTQ_FLAG_ROT_IN_128, ftq.FTQ_FLAG_ROT_OUT_128, ftq.FTQ_FLAG_ROT_BOTH_128):
                self.assertEqual(
                    ftq.ftq_default_lut_id(lk, fl | ftq.FTQ_FLAG_CUSTOM_LUT, 16),
                    ftq.FTQ_LUT_ID_CUSTOM,
                )

        # E2M1 unrotated -> P1_UNROT (5) across all rates
        for rq in (0, 8, 12, 16, 18, 19, 20, 24, 32):
            for fl in (0, ftq.FTQ_FLAG_ROW_TILE, ftq.FTQ_FLAG_VAR_RATE):
                self.assertEqual(
                    ftq.ftq_default_lut_id(ftq.FTQ_LUT_E2M1_1024, fl, rq),
                    ftq.FTQ_LUT_ID_E2M1_P1_UNROT,
                )

        # E2M1 rotated -> P1_ROT_LO (6) when 0 < rate_q3 <= 18, else P1_ROT (4)
        for fl in (
            ftq.FTQ_FLAG_ROT_IN_128,
            ftq.FTQ_FLAG_ROT_OUT_128,
            ftq.FTQ_FLAG_ROT_BOTH_128,
            ftq.FTQ_FLAG_ROT_IN_128 | ftq.FTQ_FLAG_ROW_TILE,
        ):
            for rq in (8, 12, 16, 18):
                self.assertEqual(
                    ftq.ftq_default_lut_id(ftq.FTQ_LUT_E2M1_1024, fl, rq),
                    ftq.FTQ_LUT_ID_E2M1_P1_ROT_LO,
                )
            for rq in (0, 19, 20, 22, 24, 32):
                self.assertEqual(
                    ftq.ftq_default_lut_id(ftq.FTQ_LUT_E2M1_1024, fl, rq),
                    ftq.FTQ_LUT_ID_E2M1_P1_ROT,
                )

        # Non-E2M1 built-in -> GAUSS_FIB (1)
        for lk in (ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_INT8_512, ftq.FTQ_LUT_FP16_1024, ftq.FTQ_LUT_FP16_512):
            for fl in (0, ftq.FTQ_FLAG_ROT_BOTH_128):
                self.assertEqual(ftq.ftq_default_lut_id(lk, fl, 16), ftq.FTQ_LUT_ID_GAUSS_FIB)

        # Built-in E2M1 LUT resolution across all IDs 1..6
        lut_default = ftq.builtin_lut_e2m1_1024()
        self.assertEqual(lut_default.dtype, np.uint8)
        self.assertEqual(lut_default.shape, (1024,))
        self.assertFalse(lut_default.flags.writeable)
        self.assertFalse(bool((lut_default & np.uint8(0x88)).any()))

        for lid in range(1, 7):
            lut_i = ftq.builtin_lut_e2m1_1024(lid)
            self.assertEqual(lut_i.dtype, np.uint8)
            self.assertEqual(lut_i.shape, (1024,))
            self.assertFalse(lut_i.flags.writeable)
            self.assertFalse(bool((lut_i & np.uint8(0x88)).any()))
            if hasattr(ftq, "builtin_lut_resolve"):
                np.testing.assert_array_equal(
                    lut_i, ftq.builtin_lut_resolve(ftq.FTQ_LUT_E2M1_1024, lid)
                )
        np.testing.assert_array_equal(lut_default, ftq.builtin_lut_e2m1_1024(ftq.FTQ_LUT_ID_GAUSS_FIB))

        for bad_id in (0, 7, 99):
            with self.assertRaises(ValueError):
                ftq.builtin_lut_e2m1_1024(bad_id)

    def test_cpu_encode_e2m1_auto_and_explicit_lut_id(self):
        rng = np.random.default_rng(1234)
        W = rng.standard_normal((128, 128), dtype=np.float32)

        # Auto-selected lut_id when lut_id=0 (default)
        t_rot_lo = ftq.encode(
            W, bpw=2.0, hadamard=True, lut_kind=ftq.FTQ_LUT_E2M1_1024,
            quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
        )
        self.assertEqual(t_rot_lo.lut_kind, ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(t_rot_lo.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_ROT_LO)
        self.assertEqual(t_rot_lo.lut_version, ftq.FTQ_LUT_VER_V1)

        t_rot_q18 = ftq.encode(
            W, rate_q3=18, rot_in=True, lut_kind=ftq.FTQ_LUT_E2M1_1024,
            quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
        )
        self.assertEqual(t_rot_q18.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_ROT_LO)

        t_rot_hi = ftq.encode(
            W, rate_q3=19, hadamard=True, lut_kind=ftq.FTQ_LUT_E2M1_1024,
            quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
        )
        self.assertEqual(t_rot_hi.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_ROT)

        t_unrot = ftq.encode(
            W, bpw=2.5, hadamard=False, lut_kind=ftq.FTQ_LUT_E2M1_1024,
            quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
        )
        self.assertEqual(t_unrot.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_UNROT)

        # Explicit lut_id 1..6 round-trips through .ftq wire format
        for lid in range(1, 7):
            t = ftq.encode(
                W, bpw=2.5, hadamard=(lid in (3, 4, 6)),
                lut_kind=ftq.FTQ_LUT_E2M1_1024, lut_id=lid,
                quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
            )
            self.assertEqual(t.lut_id, lid)
            np.testing.assert_array_equal(t.lut, ftq.builtin_lut_e2m1_1024(lid))
            t2 = ftq.from_bytes(t.to_bytes())
            self.assertEqual(t2.lut_id, lid)
            np.testing.assert_array_equal(t2.decode(), t.decode())

        # Custom LUT conflicts with non-zero lut_id
        custom_u8 = (rng.integers(0, 8, size=(1024,), dtype=np.uint8) |
                     (rng.integers(0, 8, size=(1024,), dtype=np.uint8) << 4))
        with self.assertRaises(ValueError):
            ftq.encode(W, bpw=2.5, lut_kind=ftq.FTQ_LUT_E2M1_1024, fit_custom_lut=True, lut_id=4)
        with self.assertRaises(ValueError):
            ftq.encode(W, bpw=2.5, custom_lut=custom_u8, lut_id=5)

        # TDD Regression (#114 #1 / #115 #1): ADAPTIVE_n closure must never degrade SSE vs EXACT on ROW_TILE
        for cols_rt in (128, 115):
            w_rt = np.random.default_rng(21).standard_normal((1, cols_rt), dtype=np.float32)
            t_ex = ftq.encode(
                w_rt, rate_q3=8, lut_kind=ftq.FTQ_LUT_E2M1_1024, row_tile=True,
                quality=ftq.FTQ_QUALITY_EXACT, refine_iters=32,
            )
            t_ad = ftq.encode(
                w_rt, rate_q3=8, lut_kind=ftq.FTQ_LUT_E2M1_1024, row_tile=True,
                quality=ftq.FTQ_QUALITY_EXACT, closure_budget=2, refine_iters=32,
            )
            sse_ex = float(np.sum((w_rt.astype(np.float64) - t_ex.decode().astype(np.float64)) ** 2))
            sse_ad = float(np.sum((w_rt.astype(np.float64) - t_ad.decode().astype(np.float64)) ** 2))
            self.assertLessEqual(sse_ad, sse_ex + 1e-10)

    def test_safetensors_e2m1_custom_and_builtin_roundtrip_zero_copy_and_corrupt_bits(self):
        rng = np.random.default_rng(2027)
        W = rng.standard_normal((32, 128), dtype=np.float32)

        # Custom fitted E2M1 LUT + explicit custom E2M1 LUT
        t_fit = ftq.encode(
            W, bpw=2.5, hadamard=False, lut_kind=ftq.FTQ_LUT_E2M1_1024,
            fit_custom_lut=True, quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
        )
        self.assertEqual(t_fit.lut.shape, (1024,))
        self.assertEqual(t_fit.lut.dtype, np.uint8)
        self.assertFalse(bool((t_fit.lut & np.uint8(0x88)).any()))

        custom_u8 = ((np.arange(1024, dtype=np.uint8) & 0x07) |
                     (((np.arange(1024, dtype=np.uint8) >> 3) & 0x07) << 4))
        t_ext = ftq.encode(
            W, bpw=3.0, rot_in=True, custom_lut=custom_u8,
            quality=ftq.FTQ_QUALITY_FAST, refine_iters=2,
        )
        self.assertEqual(t_ext.lut_kind, ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(t_ext.lut_id, ftq.FTQ_LUT_ID_CUSTOM)

        # Odd-length 1B raw tensor spacer to force 1-byte alignment on custom E2M1 LUT
        odd_spacer = np.array([1, 2, 3], dtype=np.uint8)

        # Built-in E2M1 tensors across all IDs 1..6
        builtins = {
            f"builtin_{lid}": ftq.encode(
                W, bpw=2.0 if lid == 6 else 2.5,
                rot_in=(lid in (3, 4, 6)),
                lut_kind=ftq.FTQ_LUT_E2M1_1024,
                lut_id=lid,
                quality=ftq.FTQ_QUALITY_FAST,
                refine_iters=2,
            )
            for lid in range(1, 7)
        }

        with tempfile.TemporaryDirectory() as td:
            st_path = Path(td) / "e2m1_archive.safetensors"
            sw = ftq.SafetensorsWriter()
            sw.add_raw_tensor("odd_spacer", odd_spacer)
            sw.add_tensor("custom_fit", t_fit)
            sw.add_tensor("custom_ext", t_ext)
            for k, t_b in builtins.items():
                sw.add_tensor(k, t_b)
            sw.write(st_path)

            raw = st_path.read_bytes()
            hdr_len = struct.unpack("<Q", raw[:8])[0]
            data_base = 8 + hdr_len
            hdr = json.loads(raw[8:data_base].decode("utf-8"))
            manifest = json.loads(hdr["__metadata__"]["ftq.manifest"])

            for cname in ("custom_fit", "custom_ext"):
                lut_key = f"{cname}.ftq.lut"
                self.assertIn(lut_key, hdr)
                self.assertEqual(hdr[lut_key]["dtype"], "U8")
                self.assertEqual(hdr[lut_key]["shape"], [1024])
                lo, hi = hdr[lut_key]["data_offsets"]
                self.assertEqual(hi - lo, 1024)
                self.assertEqual(manifest[cname]["lut_kind"], ftq.FTQ_LUT_E2M1_1024)
                self.assertEqual(manifest[cname]["lut_id"], ftq.FTQ_LUT_ID_CUSTOM)

            for lid in range(1, 7):
                bname = f"builtin_{lid}"
                self.assertNotIn(f"{bname}.ftq.lut", hdr)
                self.assertNotIn("lut", manifest[bname]["components"])
                self.assertEqual(manifest[bname]["lut_kind"], ftq.FTQ_LUT_E2M1_1024)
                self.assertEqual(manifest[bname]["lut_id"], lid)

            with ftq.open_reader(st_path) as reader:
                for zc in (False, True):
                    got_fit = reader.get_tensor("custom_fit", zero_copy=zc)
                    got_ext = reader.get_tensor("custom_ext", zero_copy=zc)
                    if zc:
                        self.assertTrue(np.shares_memory(got_fit.lut, reader._view))
                        self.assertTrue(np.shares_memory(got_ext.lut, reader._view))
                        self.assertTrue(np.shares_memory(got_fit.payload, reader._view))
                    np.testing.assert_array_equal(got_fit.lut, t_fit.lut)
                    np.testing.assert_array_equal(got_ext.lut, custom_u8)
                    np.testing.assert_array_equal(got_fit.decode(), t_fit.decode())
                    np.testing.assert_array_equal(got_ext.decode(), t_ext.decode())
                    del got_fit, got_ext

                    for lid in range(1, 7):
                        bname = f"builtin_{lid}"
                        got_b = reader.get_tensor(bname, zero_copy=zc)
                        if zc:
                            self.assertTrue(np.shares_memory(got_b.payload, reader._view))
                            self.assertTrue(np.shares_memory(got_b.scales, reader._view))
                        self.assertEqual(got_b.lut_id, lid)
                        np.testing.assert_array_equal(got_b.decode(), builtins[bname].decode())
                        del got_b
            gc.collect()

            # Corrupt low-nibble sign bit (0x08) or high-nibble sign bit (0x80) in on-disk safetensors must be rejected
            lo, _ = hdr["custom_ext.ftq.lut"]["data_offsets"]
            for bad_bit in (0x08, 0x80):
                corrupt_bytes = bytearray(raw)
                corrupt_bytes[data_base + lo + 17] |= bad_bit
                corrupt_path = Path(td) / f"corrupt_{bad_bit:02x}.safetensors"
                corrupt_path.write_bytes(bytes(corrupt_bytes))
                with ftq.open_reader(corrupt_path) as bad_reader:
                    for zc in (False, True):
                        with self.assertRaises((ValueError, ftq.FtqError)):
                            bad_reader.get_tensor("custom_ext", zero_copy=zc)
            gc.collect()

            # In-place mutation of custom E2M1 LUT sign bit before SafetensorsWriter.write() must also reject
            t_mut = ftq.encode(
                W, bpw=2.5, custom_lut=custom_u8, quality=ftq.FTQ_QUALITY_FAST, refine_iters=2
            )
            sw_mut = ftq.SafetensorsWriter()
            sw_mut.add_tensor("mut", t_mut)
            t_mut.lut[5] |= np.uint8(0x08)
            with self.assertRaises((ValueError, ftq.FtqError)):
                sw_mut.write(Path(td) / "mut_corrupt.safetensors")

            # Malformed safetensors header claiming shape [512, 2] or dtype I8 for custom E2M1 LUT must reject
            for bad_hdr_patch in (
                {"dtype": "U8", "shape": [512, 2]},
                {"dtype": "I8", "shape": [1024]},
            ):
                bad_hdr = json.loads(raw[8:data_base].decode("utf-8"))
                bad_hdr["custom_ext.ftq.lut"].update(bad_hdr_patch)
                bad_hdr_bytes = json.dumps(bad_hdr, separators=(",", ":")).encode("utf-8")
                bad_st_path = Path(td) / f"bad_hdr_{bad_hdr_patch['dtype']}.safetensors"
                bad_st_path.write_bytes(struct.pack("<Q", len(bad_hdr_bytes)) + bad_hdr_bytes + raw[data_base:])
                with ftq.open_reader(bad_st_path) as bad_r:
                    with self.assertRaises(ValueError):
                        bad_r.get_tensor("custom_ext")

            # TDD Regression (#96 #2): Wrapping or writing a Tensor with lut_id=0 without FTQ_FLAG_CUSTOM_LUT
            # (or FTQ_FLAG_CUSTOM_LUT with non-zero lut_id) must fail validation instead of silently writing corrupt metadata.
            bad_fmt_missing_flag = ftq.FtqFormat.from_buffer_copy(t_fit.fmt)
            bad_fmt_missing_flag.flags &= ~ftq.FTQ_FLAG_CUSTOM_LUT
            bad_fmt_missing_flag.lut_id = 0
            bad_fmt_missing_flag.lut_version = ftq.FTQ_LUT_VER_V1
            with self.assertRaises((ValueError, ftq.FtqError)):
                ftq.Tensor(
                    fmt=bad_fmt_missing_flag,
                    payload=t_fit.payload.copy(),
                    scales=t_fit.scales.copy(),
                    lut=custom_u8.copy(),
                )
            bad_fmt_nonzero_custom = ftq.FtqFormat.from_buffer_copy(t_fit.fmt)
            bad_fmt_nonzero_custom.flags |= ftq.FTQ_FLAG_CUSTOM_LUT
            bad_fmt_nonzero_custom.lut_id = 4
            with self.assertRaises((ValueError, ftq.FtqError)):
                ftq.Tensor(
                    fmt=bad_fmt_nonzero_custom,
                    payload=t_fit.payload.copy(),
                    scales=t_fit.scales.copy(),
                    lut=custom_u8.copy(),
                )
            # TDD Regression (#115 #2): Built-in LUT Tensor with mismatched (lut_id=4, lut=lid5_bytes) must also reject
            t_b5 = builtins["builtin_5"]
            bad_fmt_mismatch_builtin = ftq.FtqFormat.from_buffer_copy(t_b5.fmt)
            bad_fmt_mismatch_builtin.lut_id = ftq.FTQ_LUT_ID_E2M1_P1_ROT
            with self.assertRaises((ValueError, ftq.FtqError)):
                ftq.Tensor(
                    fmt=bad_fmt_mismatch_builtin,
                    payload=t_b5.payload.copy(),
                    scales=t_b5.scales.copy(),
                    lut=t_b5.lut.copy(),
                )

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_encode_e2m1_builtin_custom_fit_and_safetensors(self):
        from ftq import torch_encode

        # Direct unit check of _snap_to_e2m1_dyadic_code_np boundaries and _resolve_encode_lut
        probe = np.array(
            [-1.0, np.nan, 0.0, 0.0625, 0.0626, 0.1874, 0.1875, 0.3125, 0.4375, 0.625, 0.875, 1.25, 9.0],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(
            torch_encode._snap_to_e2m1_dyadic_code_np(probe),
            np.array([0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 7], dtype=np.uint8),
        )
        rk, rid, rver, la, lb, lqa, lqb, cl_np = torch_encode._resolve_encode_lut(
            lut_kind=ftq.FTQ_LUT_E2M1_1024,
            lut_id=0,
            flags=ftq.FTQ_FLAG_ROT_IN_128,
            rate_q3=18,
            fit_custom_lut=False,
            custom_lut=None,
        )
        self.assertEqual((rk, rid, rver), (ftq.FTQ_LUT_E2M1_1024, ftq.FTQ_LUT_ID_E2M1_P1_ROT_LO, ftq.FTQ_LUT_VER_V1))
        self.assertIsNone(cl_np)
        self.assertEqual(la.shape, (1024,))
        np.testing.assert_allclose(la, lqa.astype(np.float32) / 64.0, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(lb, lqb.astype(np.float32) / 64.0, rtol=0.0, atol=0.0)

        rng = np.random.default_rng(9001)
        w_np = rng.standard_normal((32, 128)).astype(np.float32)
        w_t = torch.from_numpy(w_np)
        x_np = rng.standard_normal((128,)).astype(np.float32)

        # 1. Auto-selected lut_id in encode_torch (ROT_LO at <=18, ROT at >18, UNROT when unrotated)
        t_rot_lo = ftq.encode_torch(
            w_t, bpw=2.0, hadamard=True, lut_kind=ftq.FTQ_LUT_E2M1_1024, refine_iters=2, device="cpu"
        )
        self.assertTrue(hasattr(torch_encode, "_resolve_encode_lut"))
        self.assertEqual(t_rot_lo.lut_kind, ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(t_rot_lo.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_ROT_LO)
        self.assertGreater(self._snr_db(w_np, t_rot_lo.decode()), 8.0)

        t_rot_hi = ftq.encode_torch(
            w_t, bpw=2.5, rot_in=True, lut_kind=ftq.FTQ_LUT_E2M1_1024, refine_iters=2, device="cpu"
        )
        self.assertEqual(t_rot_hi.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_ROT)
        self.assertGreater(self._snr_db(w_np, t_rot_hi.decode()), 11.5)

        t_unrot = ftq.encode_torch(
            w_t, bpw=3.0, hadamard=False, lut_kind=ftq.FTQ_LUT_E2M1_1024, refine_iters=2, device="cpu"
        )
        self.assertEqual(t_unrot.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_UNROT)
        w_rec3 = ftq.from_bytes(t_unrot.to_bytes()).decode()
        self.assertGreater(self._snr_db(w_np, w_rec3), 14.5)
        # At 3.0 bpw (fb=1), E2M1 uses the exact 1/64 dyadic INT8 grid so dequant_i8 matches decode
        q8, sc8 = t_unrot.dequant_i8()
        np.testing.assert_allclose(q8.astype(np.float32) * sc8[:, None], w_rec3, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(t_unrot.gemv(x_np), w_rec3 @ x_np, atol=1e-4, rtol=1e-4)

        # 2. Explicit lut_id 1..6 in encode_torch
        for lid in range(1, 7):
            t_exp = ftq.encode_torch(
                w_t, bpw=2.5, rot_in=(lid in (3, 4, 6)),
                lut_kind=ftq.FTQ_LUT_E2M1_1024, lut_id=lid,
                refine_iters=1, device="cpu",
            )
            self.assertEqual(t_exp.lut_id, lid)
            np.testing.assert_array_equal(t_exp.lut, ftq.builtin_lut_e2m1_1024(lid))
            self.assertEqual(ftq.from_bytes(t_exp.to_bytes()).to_bytes(), t_exp.to_bytes())

        # 3. fit_custom_lut=True in encode_torch snaps to 1024B packed E2M1 ((b & 0x88) == 0)
        t_fit = ftq.encode_torch(
            w_t, bpw=2.5, hadamard=False, lut_kind=ftq.FTQ_LUT_E2M1_1024,
            fit_custom_lut=True, refine_iters=2, device="cpu",
        )
        self.assertEqual(t_fit.lut_kind, ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(t_fit.lut_id, ftq.FTQ_LUT_ID_CUSTOM)
        self.assertEqual(t_fit.lut.dtype, np.uint8)
        self.assertEqual(t_fit.lut.shape, (1024,))
        self.assertFalse(bool((t_fit.lut & np.uint8(0x88)).any()))
        self.assertGreater(self._snr_db(w_np, ftq.from_bytes(t_fit.to_bytes()).decode()), 10.5)

        # 4. External custom_lut (both np.ndarray and torch.Tensor uint8[1024]) infers FTQ_LUT_E2M1_1024
        custom_u8 = ftq.builtin_lut_e2m1_1024(ftq.FTQ_LUT_ID_E2M1_P1_UNROT).copy()
        for cl_in in (custom_u8, torch.from_numpy(custom_u8)):
            t_cl = ftq.encode_torch(w_t, bpw=2.5, custom_lut=cl_in, refine_iters=1, device="cpu")
            self.assertEqual(t_cl.lut_kind, ftq.FTQ_LUT_E2M1_1024)
            self.assertEqual(t_cl.lut_id, ftq.FTQ_LUT_ID_CUSTOM)
            np.testing.assert_array_equal(t_cl.lut, custom_u8)

        bad_u8 = custom_u8.copy()
        bad_u8[0] |= np.uint8(0x80)
        with self.assertRaises(ValueError):
            ftq.encode_torch(w_t, bpw=2.5, custom_lut=torch.from_numpy(bad_u8), refine_iters=1, device="cpu")
        with self.assertRaises(ValueError):
            ftq.encode_torch(w_t, bpw=2.5, lut_kind=ftq.FTQ_LUT_E2M1_1024, fit_custom_lut=True, lut_id=4, device="cpu")

        # 5. Apple Silicon MPS / CUDA GPU encode parity check when accelerator is available
        if torch.cuda.is_available() or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            accel = "cuda" if torch.cuda.is_available() else "mps"
            t_gpu = ftq.encode_torch(
                w_t.to(accel), bpw=2.5, rot_in=True, lut_kind=ftq.FTQ_LUT_E2M1_1024,
                fit_custom_lut=True, refine_iters=2, device=accel,
            )
            self.assertEqual(t_gpu.lut_kind, ftq.FTQ_LUT_E2M1_1024)
            self.assertEqual(t_gpu.lut.shape, (1024,))
            self.assertFalse(bool((t_gpu.lut & np.uint8(0x88)).any()))
            self.assertGreater(self._snr_db(w_np, ftq.from_bytes(t_gpu.to_bytes()).decode()), 11.0)

        # 6. End-to-end encode_torch -> SafetensorsWriter -> open_reader(zero_copy=True)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "torch_e2m1.safetensors"
            sw = ftq.SafetensorsWriter()
            sw.add_tensor("fit", t_fit)
            sw.add_tensor("rot_lo", t_rot_lo)
            sw.write(p)
            with ftq.open_reader(p) as r:
                np.testing.assert_array_equal(r.get_tensor("fit", zero_copy=True).decode(), t_fit.decode())
                np.testing.assert_array_equal(r.get_tensor("rot_lo", zero_copy=True).decode(), t_rot_lo.decode())
            gc.collect()


if __name__ == "__main__":
    unittest.main()
