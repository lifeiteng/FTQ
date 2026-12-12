# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

import gc
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import ftq

def main():
    print("Python FTQ version:", ftq.version(), "CPU features:", hex(ftq.cpu_features()))
    rng = np.random.default_rng(42)
    W = rng.standard_normal((128, 256), dtype=np.float32)
    x = rng.standard_normal((256,), dtype=np.float32)

    with ftq.ThreadPool(4) as pool:
        for bpw in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]:
            t = ftq.encode(W, bpw=bpw, hadamard=True, quality=ftq.FTQ_QUALITY_FAST, pool=pool)
            blob = t.to_bytes()
            t2 = ftq.Tensor.from_buffer(blob)
            Wrec = t2.decode(pool=pool)
            y_gemv = t2.gemv(x, pool=pool)
            y_ref = Wrec @ x
            snr = 10.0 * np.log10(np.sum(W**2) / np.sum((W - Wrec)**2))
            rel = np.linalg.norm(y_gemv - y_ref) / np.linalg.norm(y_ref)
            assert rel < 1e-4, f"GEMV mismatch {rel}"
            print(f"  Python bpw={bpw:4.2f} | SNR={snr:6.3f} dB | GEMV rel={rel:.2e} | blob={len(blob)} B")
    print("PYTHON BINDING TESTS PASSED!")


class BindingSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = np.random.default_rng(17).standard_normal((17, 17), dtype=np.float32)
        cls.tensor = ftq.encode(cls.w, rate_q3=32, row_rates_q3=[8, 16] * 4,
                                fit_custom_lut=True, quality=ftq.FTQ_QUALITY_FAST)

    def test_rate_validation(self):
        for kwargs in ({"bpw": 8193}, {"bpw": -8191}, {"bpw": 1.01},
                       {"bpw": float("inf")}, {"bpw": float("nan")},
                       {"rate_q3": 7}, {"rate_q3": 65}, {"rate_q3": 65544},
                       {"rate_q3": 8.5}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ftq.rate_info(**kwargs)
                with self.assertRaises(ValueError):
                    ftq.encode(self.w, **kwargs)
        for rate in (8, 9, 64):
            self.assertEqual(ftq.rate_info(rate / 8).rate_q3, rate)
            self.assertEqual(ftq.rate_info(rate_q3=np.uint16(rate)).rate_q3, rate)

    def test_tile_row_rates(self):
        for rotated, count in ((True, 8), (False, 2)):
            for key, value in (("row_bpws", 2), ("row_rates_q3", 16)):
                for length in (0, count - 1, count + 1):
                    with self.subTest(rotated=rotated, key=key, length=length):
                        with self.assertRaises(ValueError):
                            ftq.encode(self.w, hadamard=rotated, **{key: [value] * length})
            t = ftq.encode(self.w, hadamard=rotated, row_bpws=[1, 8] * (count // 2),
                           quality=ftq.FTQ_QUALITY_FAST)
            self.assertEqual(t.decode().shape, self.w.shape)
        for key, value in (("row_rates_q3", 7), ("row_rates_q3", 65),
                           ("row_rates_q3", 65544), ("row_rates_q3", 8.5),
                           ("row_bpws", 8193)):
            with self.assertRaises(ValueError):
                ftq.encode(self.w, **{key: [value] * 8})

    def test_constructor_rejects_invalid_sections(self):
        sections = {k: getattr(self.tensor, k) for k in
                    ("payload", "scales", "lut", "signs_in", "signs_out", "row_meta")}
        for name, arr in sections.items():
            strided = np.empty(2 * arr.size, dtype=np.uint8)[::2]
            strided[:] = arr
            for invalid in (strided, arr[:-1], None):
                with self.subTest(section=name, missing=invalid is None):
                    with self.assertRaisesRegex(ValueError, name):
                        ftq.Tensor(self.tensor.fmt, **{**sections, name: invalid})
        fixed = ftq.encode(self.w, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        with self.assertRaisesRegex(ValueError, "payload"):
            ftq.Tensor(fixed.fmt, fixed.payload[:-1], fixed.scales)
        with self.assertRaisesRegex(ValueError, "lut"):
            ftq.Tensor(fixed.fmt, fixed.payload, fixed.scales, lut=np.zeros(1, np.uint8))

    def test_outputs(self):
        x = np.arange(17, dtype=np.float32)
        expected = self.tensor.gemv(x)
        dst = np.empty_like(self.w)
        dst.flags.writeable = False
        with self.assertRaisesRegex(ValueError, "writeable"):
            self.tensor.decode(out=dst)
        with self.assertRaisesRegex(ValueError, "writeable"):
            self.tensor.gemv(x, out=dst[0])
        np.testing.assert_array_equal(self.tensor.gemv(x, out=x), expected)
        overlap = np.arange(18, dtype=np.float32)
        np.testing.assert_array_equal(self.tensor.gemv(overlap[:-1], out=overlap[1:]), expected)

    def test_blob_alignment(self):
        blob = self.tensor.to_bytes()
        storage = np.empty(len(blob) + 8, dtype=np.uint8)
        for alignment in (0, 1, 4, 7):
            start = (alignment - storage.ctypes.data) % 8
            src = storage[start:start + len(blob)]
            src[:] = np.frombuffer(blob, dtype=np.uint8)
            tensor = ftq.Tensor.from_buffer(memoryview(src))
            self.assertEqual(tensor._owner_blob.ctypes.data % 8, 0)
            self.assertEqual(np.shares_memory(src, tensor.payload), alignment == 0)
            self.assertEqual(tensor.to_bytes(), blob)

    def test_raw_executor_holds_pool(self):
        pool = ftq.ThreadPool(1)
        executor = pool.as_exec()
        self.assertIsInstance(executor, ftq.FtqExec)
        with self.assertRaisesRegex(RuntimeError, "in use"):
            pool.close()
        del executor
        gc.collect()
        pool.close()

    def test_pool_lifetime(self):
        lib = ftq._lib()
        x = np.ones(17, dtype=np.float32)
        for name, invoke in (
            ("ftq_encode_f32", lambda pool: ftq.encode(self.w, pool=pool)),
            ("ftq_decode_f32", lambda pool: self.tensor.decode(pool=pool)),
            ("ftq_gemv_f32", lambda pool: self.tensor.gemv(x, pool=pool)),
        ):
            pool = ftq.ThreadPool(2)
            entered, resume = threading.Event(), threading.Event()
            native = getattr(lib, name)

            def hold(*args):
                entered.set()
                if not resume.wait(10):
                    raise TimeoutError("native call was not released")
                return native(*args)

            with ThreadPoolExecutor(max_workers=2) as threads:
                with patch.object(lib, name, side_effect=hold):
                    future = threads.submit(invoke, pool)
                    try:
                        self.assertTrue(entered.wait(10))
                        with self.assertRaisesRegex(RuntimeError, "in use"):
                            pool.close()
                    finally:
                        resume.set()
                    future.result(timeout=30)
                with patch.object(lib, "ftq_pool_destroy", wraps=lib.ftq_pool_destroy) as destroy:
                    barrier = threading.Barrier(2)
                    def close():
                        barrier.wait(timeout=10)
                        pool.close()
                    futures = [threads.submit(close) for _ in range(2)]
                    for future in futures:
                        future.result(timeout=10)
                    destroy.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                invoke(pool)

    def test_four_luts_dequant_i8_and_readonly_pool(self):
        rng = np.random.default_rng(99)
        W = rng.standard_normal((50, 70), dtype=np.float32)
        for lk in (ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_INT8_512,
                   ftq.FTQ_LUT_FP16_1024, ftq.FTQ_LUT_FP16_512):
            t = ftq.encode(W, bpw=3.0, hadamard=False, lut_kind=lk, quality=ftq.FTQ_QUALITY_FAST)
            self.assertIsNotNone(t.lut)
            self.assertEqual(t.lut_id, ftq.FTQ_LUT_ID_GAUSS_FIB)
            self.assertEqual(t.lut_version, ftq.FTQ_LUT_VER_V1)
            blob = t.to_bytes()
            t2 = ftq.from_bytes(blob)
            self.assertIsNotNone(t2.lut)
            self.assertEqual(t2.lut_id, ftq.FTQ_LUT_ID_GAUSS_FIB)
            self.assertEqual(t2.lut_version, ftq.FTQ_LUT_VER_V1)
            self.assertEqual(self.tensor.lut_id, ftq.FTQ_LUT_ID_CUSTOM)
            self.assertEqual(self.tensor.lut_version, ftq.FTQ_LUT_VER_CUSTOM)
            q8, sc8 = t2.dequant_i8()
            self.assertEqual(q8.shape, W.shape)
            self.assertEqual(sc8.shape, (W.shape[0],))
            w_rot = t2.decode(keep_rotated=True)
            if lk in (ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_INT8_512):
                np.testing.assert_allclose(q8.astype(np.float32) * sc8[:, None], w_rot, atol=1e-5, rtol=1e-5)
        with ftq.ThreadPool(2) as p:
            with self.assertRaises(AttributeError):
                p.n_threads = 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            bad_out = np.frombuffer(self.tensor.payload[:4 * 17], dtype=np.float32)
            self.tensor.gemv(np.ones(17, dtype=np.float32), out=bad_out)
        w_tiny = rng.standard_normal((16, 16), dtype=np.float32)
        t_lo = ftq.encode(w_tiny, bpw=5.375, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        t_hi = ftq.encode(w_tiny, bpw=5.5, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        self.assertEqual(t_lo.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_hi.lut_kind, ftq.FTQ_LUT_FP16_1024)
        int8_lut = rng.integers(0, 128, size=(1024, 2), dtype=np.int8)
        fp16_lut = np.abs(rng.standard_normal((1024, 2))).astype(np.float16)
        self.assertEqual(
            ftq.blob_size_for_format(16, 16, rate_q3=44, hadamard=False, custom_lut=int8_lut),
            len(ftq.encode(w_tiny, rate_q3=44, hadamard=False, custom_lut=int8_lut, quality=ftq.FTQ_QUALITY_FAST).to_bytes()),
        )
        self.assertEqual(
            ftq.blob_size_for_format(16, 16, rate_q3=43, hadamard=False, custom_lut=fp16_lut),
            len(ftq.encode(w_tiny, rate_q3=43, hadamard=False, custom_lut=fp16_lut, quality=ftq.FTQ_QUALITY_FAST).to_bytes()),
        )
        self.assertEqual(
            ftq.blob_size_for_format(16, 16, rate_q3=44, hadamard=False, custom_lut=np.bool_(True)),
            ftq.blob_size_for_format(16, 16, rate_q3=44, hadamard=False, custom_lut=True),
        )
        self.assertEqual(
            ftq.blob_size_for_format(16, 16, rate_q3=44, hadamard=False, custom_lut=np.bool_(False)),
            ftq.blob_size_for_format(16, 16, rate_q3=44, hadamard=False, custom_lut=False),
        )

    def test_custom_lut_and_safetensors_unified_reader(self):
        import tempfile
        from pathlib import Path

        rng = np.random.default_rng(2026)
        W1 = rng.standard_normal((17, 19), dtype=np.float32)
        W2 = rng.standard_normal((32, 48), dtype=np.float32)

        # 1. Built-in LUT snapshot cannot corrupt process-wide canonical table
        t_bi = ftq.encode(W1, bpw=3.0, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        orig_lut_bytes = bytes(t_bi.lut)
        t_bi.lut.setflags(write=True)
        t_bi.lut[0] ^= 0x55
        t_bi2 = ftq.encode(W1, bpw=3.0, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        self.assertEqual(bytes(t_bi2.lut), orig_lut_bytes)

        # 2. Externally supplied custom_lut= (INT8)
        ext_i8 = np.linspace(0, 127, 1024 * 2, dtype=np.float32).round().astype(np.int8).reshape(1024, 2)
        t_ext = ftq.encode(W2, bpw=3.0, hadamard=False, lut_kind=ftq.FTQ_LUT_INT8_1024,
                           custom_lut=ext_i8, quality=ftq.FTQ_QUALITY_FAST)
        self.assertEqual(t_ext.lut_id, ftq.FTQ_LUT_ID_CUSTOM)
        self.assertEqual(t_ext.lut_version, ftq.FTQ_LUT_VER_CUSTOM)
        self.assertEqual(bytes(t_ext.lut), ext_i8.tobytes())
        t_ext_rt = ftq.from_bytes(t_ext.to_bytes())
        np.testing.assert_array_equal(t_ext.decode(), t_ext_rt.decode())
        with self.assertRaises(ValueError):
            ftq.encode(W2, bpw=3.0, fit_custom_lut=True, custom_lut=ext_i8)

        # 3. Multi-Writer (SafetensorsWriter + FtqBlobWriter) & Unified FtqReader
        # Include an unrotated 16x16 @ 1.125 bpw (rate_q3=9, payload=36 B, non-16B-multiple!)
        # tensor to verify zero inter-tensor gaps and full compatibility with official safetensors.
        W_unrot = np.random.default_rng(77).standard_normal((16, 16), dtype=np.float32) * 0.4
        t_unrot_9 = ftq.encode(W_unrot, rate_q3=9, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        t_var = ftq.encode(W1, rate_q3=32, row_rates_q3=[16, 24] * 4,
                           hadamard=True, fit_custom_lut=True, quality=ftq.FTQ_QUALITY_FAST)
        with tempfile.TemporaryDirectory() as td:
            p_ftq = Path(td) / "layer0.ftq"
            p_st = Path(td) / "model.safetensors"
            ftq.FtqBlobWriter.write(p_ftq, t_bi2)

            sw = ftq.SafetensorsWriter()
            sw.add_tensor("model.layers.0.proj", t_bi2,
                          shard={"global_shape": [17, 19], "offset": [0, 0], "rotation_scope": "shard"})
            sw.add_tensor("model.layers.1.var_custom", t_var)
            sw.add_tensor("model.layers.2.ext_lut", t_ext)
            sw.add_tensor("model.layers.3.unrot_q9", t_unrot_9)
            sw.write(p_st)

            # Verify with official safetensors library whenever installed!
            try:
                from safetensors.numpy import load_file as st_load_file
            except ImportError:
                st_load_file = None
            if st_load_file is not None:
                raw_st = st_load_file(str(p_st))
                self.assertIn("model.layers.3.unrot_q9.ftq.payload", raw_st)
                self.assertIn("model.layers.3.unrot_q9.ftq.scales", raw_st)

            with ftq.open_reader(p_ftq) as r_ftq:
                self.assertEqual(r_ftq.kind, "ftq")
                t_r = r_ftq.get_tensor()
                np.testing.assert_array_equal(t_r.decode(), t_bi2.decode())
            # Release zero-copy mmap view before TemporaryDirectory cleanup (required on Windows).
            del t_r

            with ftq.open_reader(p_st) as r_st:
                self.assertEqual(r_st.kind, "safetensors")
                self.assertEqual(len(r_st), 4)
                for key, orig in (
                    ("model.layers.0.proj", t_bi2),
                    ("model.layers.1.var_custom", t_var),
                    ("model.layers.2.ext_lut", t_ext),
                    ("model.layers.3.unrot_q9", t_unrot_9),
                ):
                    loaded = r_st.get_tensor(key)
                    np.testing.assert_array_equal(loaded.decode(), orig.decode())
                    self.assertEqual(loaded.to_bytes(), orig.to_bytes())
                    del loaded
                self.assertEqual(r_st.get_shard_info("model.layers.0.proj")["rotation_scope"], "shard")
            gc.collect()

        # 4. Padded stored dequant_i8(padded=True) & decode(keep_rotated=True, padded=True)
        q8_pad, sc_pad = t_bi2.dequant_i8(padded=True)
        self.assertEqual(q8_pad.shape, (128, 128))
        self.assertEqual(sc_pad.shape, (128,))
        sentinel = np.full((128, 128), np.nan, dtype=np.float32)
        w_pad = t_bi2.decode(out=sentinel, keep_rotated=True, padded=True)
        self.assertFalse(np.isnan(w_pad).any())
        np.testing.assert_allclose(w_pad, q8_pad.astype(np.float32) * sc_pad[:, None], rtol=1e-5, atol=1e-5)
        with self.assertRaises(ValueError):
            t_bi2.decode(keep_rotated=False, padded=True)

    def test_cross_rate_roundtrip_and_public_exports(self):
        # Ensure __all__ is clean (no leaked numpy/ctypes/os) and EVERY exported symbol resolves cleanly.
        self.assertIn("SafetensorsWriter", ftq.__all__)
        self.assertNotIn("np", ftq.__all__)
        self.assertNotIn("ctypes", ftq.__all__)
        for sym in ftq.__all__:
            self.assertTrue(hasattr(ftq, sym), f"ftq.__all__ exports missing symbol {sym!r}")

        # Explicit non-existent FTQ_LIB_PATH must fail immediately with OSError (never silently fall back).
        import subprocess
        env = os.environ.copy()
        env["FTQ_LIB_PATH"] = "/nonexistent/ftq_missing_lib.so"
        proc = subprocess.run(
            [sys.executable, "-c", "import ftq; ftq.version()"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("OSError", proc.stderr)

        rng = np.random.default_rng(42)
        W = rng.standard_normal((128, 128), dtype=np.float32)
        x = rng.standard_normal((128,), dtype=np.float32)
        with ftq.ThreadPool(2) as pool:
            for bpw in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
                t = ftq.encode(W, bpw=bpw, hadamard=True, quality=ftq.FTQ_QUALITY_FAST, pool=pool)
                t2 = ftq.Tensor.from_buffer(t.to_bytes())
                Wrec = t2.decode(pool=pool)
                y_gemv = t2.gemv(x, pool=pool)
                y_ref = Wrec @ x
                rel = np.linalg.norm(y_gemv - y_ref) / np.linalg.norm(y_ref)
                self.assertLess(rel, 1e-4)

    def test_safetensors_writer_non_u8_views_and_reader_validation(self):
        import json
        import struct

        rng = np.random.default_rng(314)
        W = rng.standard_normal((16, 16), dtype=np.float32)
        t_orig = ftq.encode(W, rate_q3=24, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)

        # Build a Tensor whose payload is a uint32 view and whose scales array is over-provisioned (+4 bytes).
        pl_u32 = t_orig.payload.view(np.uint32)
        sc_over = np.concatenate([t_orig.scales, np.zeros(2, dtype=t_orig.scales.dtype)])
        t_view = ftq.Tensor(
            fmt=t_orig.fmt,
            payload=pl_u32,
            scales=sc_over,
            lut=t_orig.lut,
            signs_in=t_orig.signs_in,
            signs_out=t_orig.signs_out,
            row_meta=t_orig.row_meta,
        )

        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "view_roundtrip.safetensors"
            sw = ftq.SafetensorsWriter()
            sw.add_tensor("layer.w", t_view)
            sw.write(p_ok)

            try:
                from safetensors.numpy import load_file as st_load_file
            except ImportError:
                st_load_file = None
            if st_load_file is not None:
                raw_st = st_load_file(str(p_ok))
                self.assertEqual(raw_st["layer.w.ftq.payload"].nbytes, t_orig.payload.nbytes)
                self.assertEqual(raw_st["layer.w.ftq.scales"].shape, (16,))

            with ftq.open_reader(p_ok) as r:
                t_rt = r.get_tensor("layer.w")
                np.testing.assert_array_equal(t_rt.decode(), t_orig.decode())
                self.assertEqual(t_rt.to_bytes(), t_orig.to_bytes())
                del t_rt
            gc.collect()

            def write_raw_st(fname: str, hdr_bytes: bytes, data: bytes) -> Path:
                p = Path(td) / fname
                p.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + data)
                return p

            # 1. Duplicate JSON key rejected
            p_dup = write_raw_st(
                "dup.safetensors",
                b'{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"__metadata__":{"ftq.schema":"1","ftq.manifest":"{}"}}',
                b"\x00" * 4,
            )
            with self.assertRaises(ValueError):
                ftq.open_reader(p_dup)

            # 2. Gap in data_offsets rejected
            p_gap = write_raw_st(
                "gap.safetensors",
                json.dumps({
                    "a": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]},
                    "__metadata__": {"ftq.schema": "1", "ftq.manifest": "{}"},
                }).encode("utf-8"),
                b"\x00" * 8,
            )
            with self.assertRaises(ValueError):
                ftq.open_reader(p_gap)

            # 3. Spoofed "__metadata__" as a tensor component key rejected
            p_meta_spoof = write_raw_st(
                "spoof.safetensors",
                json.dumps({
                    "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                    "__metadata__": {
                        "ftq.schema": "1",
                        "ftq.manifest": json.dumps({
                            "x": {
                                "format_version": 1,
                                "logical_shape": [16, 16],
                                "flags": 0,
                                "rate_q3": 24,
                                "scale_kind": 0,
                                "lut_kind": 0,
                                "lut_id": 1,
                                "lut_version": 1,
                                "fine_delta_bits": 0,
                                "components": {"payload": "__metadata__", "scales": "a"},
                            }
                        }),
                    },
                }).encode("utf-8"),
                b"\x00" * 4,
            )
            with ftq.open_reader(p_meta_spoof) as r_spoof:
                with self.assertRaises(ValueError):
                    r_spoof.get_tensor("x")

            # 4. Missing component key raises ValueError (not KeyError)
            p_miss = write_raw_st(
                "missing_comp.safetensors",
                json.dumps({
                    "a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
                    "__metadata__": {
                        "ftq.schema": "1",
                        "ftq.manifest": json.dumps({
                            "x": {
                                "format_version": 1,
                                "logical_shape": [16, 16],
                                "flags": 0,
                                "rate_q3": 24,
                                "scale_kind": 0,
                                "lut_kind": 0,
                                "lut_id": 1,
                                "lut_version": 1,
                                "fine_delta_bits": 0,
                                "components": {"payload": "a"},
                            }
                        }),
                    },
                }).encode("utf-8"),
                b"\x00" * 4,
            )
            with ftq.open_reader(p_miss) as r_miss:
                with self.assertRaises(ValueError):
                    r_miss.get_tensor("x")

            # 5. Oversized header (> 100 MiB) rejected
            p_huge = Path(td) / "huge_hdr.safetensors"
            p_huge.write_bytes(struct.pack("<Q", 101 * 1024 * 1024) + b"{}")
            with self.assertRaises(ValueError):
                ftq.open_reader(p_huge)
            gc.collect()

    def test_blob_size_parse_header_with_scales_fwht_and_raw_safetensors(self):
        rng = np.random.default_rng(2026)
        W = rng.standard_normal((50, 70), dtype=np.float32)

        # 1. blob_size_for_format matches actual serialized .ftq length across all 57 rates
        with ftq.ThreadPool(4) as pool:
            for rate_q3 in range(8, 65):
                for hadamard in (True, False):
                    expected = ftq.blob_size_for_format(
                        50, 70, rate_q3=rate_q3, hadamard=hadamard
                    )
                    if rate_q3 in (8, 16, 24, 32, 48, 64):
                        t = ftq.encode(
                            W,
                            rate_q3=rate_q3,
                            hadamard=hadamard,
                            quality=ftq.FTQ_QUALITY_FAST,
                            pool=pool,
                        )
                        blob = t.to_bytes()
                        self.assertEqual(expected, len(blob))
                        layout = ftq.parse_blob_header(blob[:64], len(blob))
                        self.assertEqual(int(layout.fmt.rows), 50)
                        self.assertEqual(int(layout.fmt.cols), 70)
                        self.assertEqual(int(layout.fmt.rate_q3), rate_q3)
                        self.assertEqual(int(layout.blob_bytes), len(blob))
                    else:
                        self.assertGreater(expected, 64)

        with self.assertRaises(ftq.FtqError):
            ftq.parse_blob_header(b"BAD!" + b"\x00" * 60, 64)

        # 2. Tensor.with_scales freezes payload/signs and scales decode linearly
        t_rot = ftq.encode(W, rate_q3=24, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        scales_f16 = t_rot.scales.view("<f2").astype(np.float32)
        t_scaled = t_rot.with_scales(scales_f16 * 2.0)
        self.assertEqual(t_scaled.payload.tobytes(), t_rot.payload.tobytes())
        self.assertEqual(t_scaled.signs_in.tobytes(), t_rot.signs_in.tobytes())
        self.assertEqual(t_scaled.signs_out.tobytes(), t_rot.signs_out.tobytes())
        np.testing.assert_allclose(t_scaled.decode(), t_rot.decode() * 2.0, rtol=1e-5, atol=1e-5)

        # 3. fwht128_rows matches exact orthonormal involution (pre_sign=1 followed by pre_sign=0)
        M = rng.standard_normal((5, 128), dtype=np.float32)
        rotated = ftq.fwht128_rows(M, t_rot.signs_in, pre_sign=1)
        restored = ftq.fwht128_rows(rotated, t_rot.signs_in, pre_sign=0)
        np.testing.assert_allclose(restored, M, rtol=1e-5, atol=1e-5)

        # 4. SafetensorsWriter.add_raw_tensor + FtqReader raw tensor roundtrip (including BF16)
        with tempfile.TemporaryDirectory() as td:
            p_mix = Path(td) / "mixed.safetensors"
            norm_w = rng.standard_normal((70,), dtype=np.float32)
            bf16_u16 = rng.integers(0, 65535, size=(4, 8), dtype=np.uint16)
            sw = ftq.SafetensorsWriter()
            sw.add_tensor("layer.0.weight", t_rot)
            sw.add_raw_tensor("layer.0.norm.weight", norm_w)
            sw.add_raw_tensor("lm_head.weight", bf16_u16, dtype_override="BF16")
            sw.write(p_mix)

            with ftq.open_reader(p_mix) as r:
                self.assertEqual(r.keys(), ["layer.0.weight"])
                self.assertEqual(
                    r.raw_tensor_names, ["layer.0.norm.weight", "lm_head.weight"]
                )
                self.assertEqual(r.get_raw_tensor_dtype("layer.0.norm.weight"), "F32")
                self.assertEqual(r.get_raw_tensor_dtype("lm_head.weight"), "BF16")
                np.testing.assert_array_equal(r.get_raw_tensor("layer.0.norm.weight"), norm_w)
                np.testing.assert_array_equal(r.get_raw_tensor("lm_head.weight"), bf16_u16)
                np.testing.assert_array_equal(r.get_tensor("layer.0.weight").decode(), t_rot.decode())
            gc.collect()


if __name__ == "__main__":
    main()
    unittest.main()
