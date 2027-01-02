# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

import ctypes
import gc
import json
import os
import struct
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
                                hadamard=True, fit_custom_lut=True, quality=ftq.FTQ_QUALITY_FAST)

    def test_no_transient_bind(self):
        t = ftq.encode(np.ones((7, 128), dtype=np.float32), bpw=2, row_tile=True, hadamard=False)
        lib = ftq._lib()
        with patch.object(lib, "ftq_weight_bind", wraps=lib.ftq_weight_bind) as bind:
            for _ in range(2):
                np.testing.assert_array_equal(t.get_rows([1]), t.decode()[[1]])
                self.tensor.dequant_i8()
            self.assertEqual(bind.call_count, 0)
        t.scales.view(np.uint8).reshape(-1)[:2] = 255
        t.get_rows([1])
        self.assertEqual(t.get_rows(np.empty(0, dtype=np.int32)).shape, (0, 128))
        with self.assertRaises(ftq.FtqError):
            t.get_rows([0])

    @unittest.skipUnless(os.getenv("FTQ_TEST_COUNTERS") == "1", "requires instrumented FTQ")
    def test_native_row_work(self):
        read = ftq._lib().ftq_test_read
        read.argtypes = [ctypes.c_int]
        read.restype = ctypes.c_uint64
        # Preparation events and FTQ_TEST_ROW_LOAD from ftq_test_event.
        def snapshot():
            return [read(i) for i in (*range(6), 9)]

        t = ftq.encode(self.w, bpw=2, row_tile=True, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        ref = t.decode()
        before = snapshot()
        for i in range(100):
            row = 16 if i % 2 else 0
            np.testing.assert_array_equal(t.get_rows([row]), ref[[row]])
        self.assertEqual([a - b for a, b in zip(snapshot(), before)], [0, 0, 0, 0, 100, 0, 200])
        t.lut = t.lut.copy()
        t.lut[0] ^= 1
        with self.assertRaises(ftq.FtqError):
            t.get_rows([0])
        t.lut[0] ^= 1
        t.scales.view(np.uint8).reshape(-1)[:2] = 255
        with self.assertRaises(ftq.FtqError):
            t.get_rows([0])

    def test_refinement_default(self):
        default = ftq.encode(self.w, bpw=2).to_bytes()
        for passes in (0, 32):
            self.assertEqual(default, ftq.encode(self.w, bpw=2, refine_iters=passes).to_bytes())
        self.assertNotEqual(default, ftq.encode(self.w, bpw=2, refine_iters=2).to_bytes())
        for invalid in (-1, 2**32, 1.5, True):
            with self.assertRaises(ValueError):
                ftq.encode(self.w, bpw=2, refine_iters=invalid)

    def test_wide_scale_peak(self):
        # The peak in tile 97 is missed by both strided scale probes.
        rng = np.random.default_rng(8675309)
        w = rng.standard_normal((32, 2048), dtype=np.float32)[16:]
        decoded = ftq.encode(w, bpw=8).decode()
        mse = np.mean((decoded.astype(np.float64) - w) ** 2, axis=1)
        self.assertLess(mse.max(), 4 * np.median(mse))
        self.assertLess(abs(decoded[13, 1565] - w[13, 1565]), 0.1)

    def test_fast_ring_boundary(self):
        rng = np.random.default_rng(8675309)
        w = rng.standard_normal((96, 2048), dtype=np.float32)[80:, 1600:1728].copy()
        t = ftq.encode(w, bpw=7.875, quality=ftq.FTQ_QUALITY_FAST, refine_iters=1)
        mse = np.mean((t.decode().astype(np.float64) - w) ** 2, axis=1)
        self.assertLess(mse[0], 4 * np.median(mse))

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
                ftq.encode(self.w, hadamard=True, **{key: [value] * 8})
        t_default = ftq.encode(self.w, quality=ftq.FTQ_QUALITY_FAST)
        self.assertEqual(int(t_default.fmt.flags) & ftq.FTQ_FLAG_ROT_BOTH_128, 0)
        self.assertIsNone(t_default.signs_in)
        self.assertIsNone(t_default.signs_out)
        self.assertEqual(ftq.blob_size_for_format(17, 17), len(t_default.to_bytes()))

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
            ("ftq_cpu_decode_view", lambda pool: self.tensor.decode(pool=pool)),
            ("ftq_cpu_linear_view", lambda pool: self.tensor.gemv(x, pool=pool)),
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
        t_u_e2m1 = ftq.encode(w_tiny, rate_q3=19, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        t_u_int8 = ftq.encode(w_tiny, rate_q3=20, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        w_rot128 = rng.standard_normal((128, 128), dtype=np.float32)
        t_rot_lo = ftq.encode(w_rot128, rate_q3=16, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        t_lo = ftq.encode(w_tiny, bpw=5.375, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        t_hi = ftq.encode(w_tiny, bpw=5.5, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
        self.assertEqual(t_u_e2m1.lut_kind, ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(t_u_e2m1.fmt.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_UNROT)
        self.assertEqual(t_u_int8.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_u_int8.fmt.lut_id, ftq.FTQ_LUT_ID_GAUSS_FIB)
        self.assertEqual(t_rot_lo.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_rot_lo.fmt.lut_id, ftq.FTQ_LUT_ID_GAUSS_FIB)
        self.assertEqual(t_lo.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_hi.lut_kind, ftq.FTQ_LUT_FP16_1024)
        self.assertEqual(ftq.default_lut_kind_for(0, 19), ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(ftq.default_lut_kind_for(0, 20), ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(ftq.default_lut_kind_for(ftq.FTQ_FLAG_ROT_BOTH_128, 16), ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(ftq.blob_size_for_format(16, 16, rate_q3=19, hadamard=False), len(t_u_e2m1.to_bytes()))
        self.assertEqual(ftq.blob_size_for_format(128, 128, rate_q3=16, hadamard=True), len(t_rot_lo.to_bytes()))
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

        # 2. Externally supplied custom_lut= (INT8) + memoryview blob_size parity
        ext_i8 = np.linspace(0, 127, 1024 * 2, dtype=np.float32).round().astype(np.int8).reshape(1024, 2)
        lut_i8_512 = np.linspace(0, 127, 512 * 2, dtype=np.float32).round().astype(np.int8).reshape(512, 2)
        lut_f16_1024 = np.linspace(0.0, 2.0, 1024 * 2, dtype=np.float16).reshape(1024, 2)
        for rq_mv, lut_arr in ((44, lut_i8_512), (16, lut_f16_1024)):
            mv = memoryview(lut_arr)
            pred_sz = ftq.blob_size_for_format(16, 16, rate_q3=rq_mv, hadamard=False, custom_lut=mv)
            enc_sz = len(ftq.encode(W2[:16, :16], rate_q3=rq_mv, hadamard=False, custom_lut=mv, quality=ftq.FTQ_QUALITY_FAST).to_bytes())
            self.assertEqual(pred_sz, enc_sz)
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

    def test_blob_size_rejects_invalid_dimensions(self):
        for invalid in (0, -1, 1.75, (1 << 32) + 1, True, np.bool_(True)):
            for shape in ((invalid, 16), (16, invalid)):
                with self.subTest(shape=shape), self.assertRaises(ValueError):
                    ftq.blob_size_for_format(*shape)
        self.assertEqual(ftq.blob_size_for_format(np.int64(1), 16),
                         ftq.blob_size_for_format(1, 16))

    def test_safetensors_writer_preserves_scalar_shape(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "scalar.safetensors"
            writer = ftq.SafetensorsWriter()
            scalar = np.array(2.0, dtype=np.float32)
            writer.add_raw_tensor("scale", scalar)
            writer.add_raw_tensor("vector", scalar.reshape(1))
            strided = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
            writer.add_raw_tensor("strided", strided)
            writer.write(path)
            with ftq.open_reader(path) as reader:
                np.testing.assert_array_equal(reader.get_raw_tensor("scale"), scalar)
                self.assertEqual(reader.get_raw_tensor("scale").shape, ())
                self.assertEqual(reader.get_raw_tensor("vector").shape, (1,))
                np.testing.assert_array_equal(reader.get_raw_tensor("strided"), strided)

    def test_row_tile_get_rows_and_shared_rot_safetensors(self):
        rng = np.random.default_rng(31415)
        W = rng.standard_normal((7, 200), dtype=np.float32)

        with self.assertRaises(ValueError):
            ftq.encode(W, bpw=2.0, row_tile=True, rot_out=True)
        with self.assertRaises(ValueError):
            ftq.blob_size_for_format(7, 200, bpw=2.0, row_tile=True, rot_out=True)
        with self.assertRaises(ValueError):
            ftq.encode(W, bpw=2.0, row_tile=True, row_bpws=[2.0] * 7)

        for rq in (9, 16, 32):
            for had in (False, True):
                t = ftq.encode(
                    W, rate_q3=rq, row_tile=True, hadamard=had, quality=ftq.FTQ_QUALITY_EXACT
                )
                self.assertTrue(bool(t.fmt.flags & ftq.FTQ_FLAG_ROW_TILE))
                self.assertFalse(bool(t.fmt.flags & ftq.FTQ_FLAG_ROT_OUT_128))
                self.assertEqual(bool(t.fmt.flags & ftq.FTQ_FLAG_ROT_IN_128), had)
                self.assertIsNone(t.signs_out)
                self.assertEqual(len(t.scales.view(np.float16)), 7)
                expected_blob_sz = ftq.blob_size_for_format(7, 200, rate_q3=rq, row_tile=True, hadamard=had)
                self.assertEqual(len(t.to_bytes()), expected_blob_sz)

                dec = t.decode()
                ids = [5, 0, 6, 2, 0]
                gr32 = t.get_rows(ids, dtype="f32")
                self.assertEqual(gr32.dtype, np.float32)
                np.testing.assert_array_equal(gr32, dec[ids])

                gr16 = t.get_rows(ids, dtype="f16")
                self.assertEqual(gr16.dtype, np.float16)
                np.testing.assert_allclose(gr16.astype(np.float32), dec[ids], rtol=2e-3, atol=2e-3)

                gr_empty = t.get_rows([], dtype="f32")
                self.assertEqual(gr_empty.shape, (0, 200))

                with self.assertRaises(ftq.FtqError):
                    t.get_rows([-1])
                with self.assertRaises(ftq.FtqError):
                    t.get_rows([7])
                with self.assertRaises(ValueError):
                    t.get_rows([1 << 32])
                with self.assertRaises(ValueError):
                    t.get_rows([-(1 << 31) - 1])
                with self.assertRaises(ftq.FtqError):
                    t.dequant_i8()
                with self.assertRaises(ftq.FtqError):
                    t.gemv(np.ones((200,), dtype=np.float32))

        # get_rows on standard 16x16 with ROT_BOTH_128 (dot-product order may differ by ~1-3e-7 from 128-row FWHT butterfly)
        W16 = rng.standard_normal((19, 135), dtype=np.float32)
        t16 = ftq.encode(W16, bpw=3.0, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        ids16 = [18, 0, 15, 3]
        np.testing.assert_allclose(t16.get_rows(ids16), t16.decode()[ids16], rtol=1e-5, atol=1e-6)

        # Safetensors shared_signs_in / shared_signs_out deduplication + row_tile archive
        We = [rng.standard_normal((128, 128), dtype=np.float32) for _ in range(3)]
        experts = [
            ftq.encode(w, bpw=3.0, hadamard=True, sign_seed=0xBEEF1234, quality=ftq.FTQ_QUALITY_FAST)
            for w in We
        ]
        expert_diff = ftq.encode(
            We[0], bpw=3.0, hadamard=True, sign_seed=0xBEEF1235, quality=ftq.FTQ_QUALITY_FAST
        )
        t_emb = ftq.encode(W, bpw=2.0, row_tile=True, rot_in=True, quality=ftq.FTQ_QUALITY_FAST)

        with tempfile.TemporaryDirectory() as td:
            sw_bad = ftq.SafetensorsWriter()
            sw_bad.add_tensor(
                "e0", experts[0],
                shared_signs_in="layer0.moe.shared_signs_in",
                shared_signs_out="layer0.moe.shared_signs_out",
            )
            with self.assertRaises(ValueError):
                sw_bad.add_tensor(
                    "e_bad", expert_diff,
                    shared_signs_in="layer0.moe.shared_signs_in",
                )

            p_sh = Path(td) / "shared_moe.safetensors"
            sw = ftq.SafetensorsWriter()
            sw.add_tensor("tok_emb", t_emb)
            for idx, ex in enumerate(experts):
                sw.add_tensor(
                    f"layer0.expert.{idx}",
                    ex,
                    shared_signs_in="layer0.moe.shared_signs_in",
                    shared_signs_out="layer0.moe.shared_signs_out",
                    rotation_group="layer0.moe",
                )
            sw.write(p_sh)

            raw_bytes = p_sh.read_bytes()
            hdr_len = struct.unpack("<Q", raw_bytes[:8])[0]
            hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
            self.assertIn("layer0.moe.shared_signs_in", hdr)
            self.assertIn("layer0.moe.shared_signs_out", hdr)
            for idx in range(3):
                self.assertNotIn(f"layer0.expert.{idx}.ftq.signs_in", hdr)
                self.assertNotIn(f"layer0.expert.{idx}.ftq.signs_out", hdr)

            with ftq.open_reader(p_sh) as r:
                self.assertEqual(r.raw_tensor_names, [])
                for idx, ex in enumerate(experts):
                    got = r.get_tensor(f"layer0.expert.{idx}")
                    np.testing.assert_array_equal(got.decode(), ex.decode())
                    self.assertEqual(
                        r.get_rotation_info(f"layer0.expert.{idx}"),
                        {
                            "signs_in_key": "layer0.moe.shared_signs_in",
                            "signs_out_key": "layer0.moe.shared_signs_out",
                            "rotation_group": "layer0.moe",
                        },
                    )
                    del got
                got_emb = r.get_tensor("tok_emb")
                self.assertTrue(bool(got_emb.fmt.flags & ftq.FTQ_FLAG_ROW_TILE))
                np.testing.assert_array_equal(got_emb.get_rows([4, 1, 6]), t_emb.get_rows([4, 1, 6]))
                del got_emb
            gc.collect()

            # Multi-tensor ROW_TILE archive where first tensor leaves second payload at 2 (mod 4) offset (offset=18)
            W_odd = rng.standard_normal((1, 128), dtype=np.float32)
            t_odd0 = ftq.encode(W_odd, rate_q3=8, row_tile=True, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
            t_odd1 = ftq.encode(W_odd, rate_q3=9, row_tile=True, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
            p_odd = Path(td) / "row_tile_offset18.safetensors"
            sw_odd = ftq.SafetensorsWriter()
            sw_odd.add_tensor("r0", t_odd0)
            sw_odd.add_tensor("r1", t_odd1)
            sw_odd.write(p_odd)
            with ftq.open_reader(p_odd) as r_odd:
                np.testing.assert_array_equal(r_odd.get_tensor("r0").decode(), t_odd0.decode())
                np.testing.assert_array_equal(r_odd.get_tensor("r1").decode(), t_odd1.decode())

            # Mutating shared signs after add_tensor() must be rejected at write() time
            sw_mut = ftq.SafetensorsWriter()
            ex_mut = ftq.encode(We[0], bpw=3.0, hadamard=True, sign_seed=0xBEEF1234, quality=ftq.FTQ_QUALITY_FAST)
            sw_mut.add_tensor("e_mut", ex_mut, shared_signs_in="mut.signs_in")
            ex_mut.signs_in[0] ^= 0x01
            with self.assertRaises(ValueError):
                sw_mut.write(Path(td) / "mut_fail.safetensors")
            gc.collect()

    def test_abi_struct_sizes_and_context_inspect(self):
        import ctypes

        self.assertEqual(ftq.FTQ_ABI_VERSION, 1)
        self.assertEqual(ctypes.sizeof(ftq.FtqBuf), 24)
        self.assertEqual(ctypes.sizeof(ftq.FtqCmd), 72)
        self.assertEqual(ctypes.sizeof(ftq._FtqReaderC), 40)
        self.assertEqual(ctypes.sizeof(ftq.FtqActI8Desc), 32)
        self.assertEqual(ctypes.sizeof(ftq.FtqActBlockI8Desc), 24)
        self.assertEqual(ctypes.sizeof(ftq.FtqFormat), 32)
        self.assertEqual(ctypes.sizeof(ftq.FtqRowMeta), 16)
        self.assertEqual(ctypes.sizeof(ftq.FtqMoeClassDesc), 32)
        self.assertEqual(ctypes.sizeof(ftq.FtqPartShape), 8)

        rng = np.random.default_rng(777)
        W = rng.standard_normal((32, 128), dtype=np.float32)
        t0 = ftq.encode(W, bpw=2.0, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        t1 = ftq.encode(W, bpw=3.0, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        b0 = t0.to_bytes()
        b1 = t1.to_bytes()
        span_buf = b0 + b1

        lay, hdr = ftq.inspect_blob(b0, verify_crc=True)
        self.assertEqual(int(lay.blob_bytes), len(b0))
        self.assertEqual(hdr, b0[:64])

        sinfo, offsets, hdrs = ftq.inspect_span(
            span_buf, 2, expected_rows=32, expected_cols=128,
            inspect_flags=ftq.FTQ_INSPECT_VERIFY_CRC, return_headers=True,
        )
        self.assertEqual(int(sinfo.n_matrices), 2)
        self.assertEqual(int(sinfo.total_bytes), len(span_buf))
        self.assertEqual(int(sinfo.is_uniform_stride), 0)
        self.assertEqual(int(sinfo.is_uniform_class), 0)
        self.assertEqual(offsets.tolist(), [0, len(b0), len(span_buf)])
        self.assertEqual(hdrs.shape, (2, 64))

        binfo, bhdrs = ftq.inspect_bundle(span_buf, [(32, 128), (32, 128)], return_headers=True)
        self.assertEqual(int(binfo.n_parts), 2)
        self.assertEqual(int(binfo.total_bytes), len(span_buf))
        self.assertEqual(bhdrs.shape, (2, 64))

        with ftq.Context(n_threads=2) as ctx:
            ci = ctx.info()
            self.assertEqual(int(ci.abi_version), ftq.FTQ_ABI_VERSION)
            self.assertEqual(int(ci.backend), ftq.FTQ_BACKEND_CPU)
            ctx.warmup()
            with ctx.bind_blob(b0, verify_crc=True) as w:
                wi = w.info()
                self.assertEqual((int(wi.fmt.rows), int(wi.fmt.cols)), (32, 128))
                req = ctx.op_check_linear(w, 4)
                self.assertEqual(int(req.supported), 1)
                self.assertEqual(int(req.reject_reason), ftq.FTQ_OK)
                x_batch = rng.standard_normal((4, 128), dtype=np.float32)
                y_batch = ctx.linear(w, x_batch)
                w_dec = ctx.decode(w)
                np.testing.assert_allclose(y_batch, x_batch @ w_dec.T, rtol=1e-4, atol=1e-4)

                # FTQ_EPI_EXT_UP + FTQ_GLU_SITU smoke check
                ext_up = rng.standard_normal((4, 32), dtype=np.float32)
                epi = ftq.FtqEpilogue(
                    struct_size=ctypes.sizeof(ftq.FtqEpilogue),
                    glu_op=ftq.FTQ_GLU_SITU,
                    flags=ftq.FTQ_EPI_EXT_UP | ftq.FTQ_EPI_CUSTOM_ALPHA | ftq.FTQ_EPI_CUSTOM_LIMIT,
                    bias_kind=ftq.FTQ_BIAS_NONE,
                    gate_bias_kind=ftq.FTQ_BIAS_NONE,
                    bias_dtype=ftq.FTQ_DTYPE_F32,
                    glu_alpha=1.0,
                    glu_limit=5.0,
                    external_up=ftq.FtqBuf.from_array(ext_up),
                    external_up_row_stride_bytes=ext_up.strides[0],
                )
                y_situ = ctx.linear(w, x_batch, epilogue=epi)
                self.assertEqual(y_situ.shape, (4, 32))
                self.assertTrue(np.isfinite(y_situ).all())

        # Regression: closing Context before Weight must not trigger UAF in Weight.close()
        with ftq.Context() as ctx_early:
            w_dangling = ctx_early.bind_tensor(t0)
            w_dangling_blob = ctx_early.bind_blob(b0, verify_crc=True)
        w_dangling.close()
        w_dangling_blob.close()
        with self.assertRaises(RuntimeError):
            _ = w_dangling.info()

    def test_safetensors_16kib_header_alignment_and_legacy_compat(self):
        import json
        import struct
        import tempfile
        from pathlib import Path

        self.assertEqual(ftq.FTQ_SAFETENSORS_HEADER_ALIGNMENT, 16384)
        self.assertIn("FTQ_SAFETENSORS_HEADER_ALIGNMENT", ftq.__all__)

        rng = np.random.default_rng(16384)
        W = rng.standard_normal((32, 64), dtype=np.float32)
        t_tr = ftq.encode(W, bpw=3.0, hadamard=True, quality=ftq.FTQ_QUALITY_FAST)
        p_mx = rng.integers(0, 256, size=(3, 17), dtype=np.uint8)  # 51 B odd tail
        sc_mx = rng.integers(120, 132, size=(3, 2), dtype=np.uint8)
        t_mx = ftq.wrap_mxfp4(p_mx, sc_mx)

        try:
            from safetensors.numpy import load_file as st_load_file
        except ImportError:
            st_load_file = None

        page_sz = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

        with tempfile.TemporaryDirectory() as td:
            # 1. Default writer aligns (8 + hdr_len) to 16 KiB with zero trailing file padding
            p_16k = Path(td) / "default_16k.safetensors"
            sw = ftq.SafetensorsWriter()
            sw.add_tensor("layer0.trellis", t_tr)
            sw.add_tensor("layer0.mxfp4", t_mx)
            written = sw.write(p_16k)

            raw = p_16k.read_bytes()
            self.assertEqual(len(raw), written)
            hdr_len = struct.unpack("<Q", raw[:8])[0]
            data_base = 8 + hdr_len
            self.assertEqual(data_base % 16384, 0)
            hdr = json.loads(raw[8:data_base].decode("utf-8"))
            max_end = max(
                info["data_offsets"][1]
                for k, info in hdr.items()
                if k != "__metadata__"
            )
            # No trailing file padding allowed by official safetensors spec
            self.assertEqual(len(raw), data_base + max_end)
            self.assertNotEqual(len(raw) % 16384, 0)

            if st_load_file is not None:
                st_loaded = st_load_file(str(p_16k))
                self.assertIn("layer0.trellis.ftq.payload", st_loaded)
                self.assertIn("layer0.mxfp4.ftq.payload", st_loaded)

            with ftq.open_reader(p_16k) as r:
                got_tr = r.get_tensor("layer0.trellis", zero_copy=True)
                got_mx = r.get_tensor("layer0.mxfp4", zero_copy=True)
                if page_sz in (4096, 16384):
                    # First emitted chunk (4B-aligned trellis payload at data_offsets[0] == 0) sits on an exact OS page boundary
                    self.assertEqual(got_tr.payload.ctypes.data % page_sz, 0)
                np.testing.assert_array_equal(got_tr.decode(), t_tr.decode())
                np.testing.assert_array_equal(got_mx.decode(), t_mx.decode())
                del got_tr, got_mx
            gc.collect()

            # 2. Explicit header_align=16 produces compact 16-byte header padding & loads identically
            p_16b = Path(td) / "compact_16b.safetensors"
            sw16 = ftq.SafetensorsWriter()
            sw16.add_tensor("layer0.trellis", t_tr)
            sw16.write(p_16b, header_align=16)
            raw16 = p_16b.read_bytes()
            hdr_len16 = struct.unpack("<Q", raw16[:8])[0]
            self.assertEqual((8 + hdr_len16) % 16, 0)
            self.assertLess(8 + hdr_len16, 16384)
            if st_load_file is not None:
                self.assertIn("layer0.trellis.ftq.payload", st_load_file(str(p_16b)))
            with ftq.open_reader(p_16b) as r16:
                got16 = r16.get_tensor("layer0.trellis", zero_copy=True)
                np.testing.assert_array_equal(got16.decode(), t_tr.decode())
                del got16
            gc.collect()

            # 3. Invalid header_align values rejected (non-power-of-two, < 16, > 1 MiB, bool, non-int)
            for bad_align in (0, 8, 15, 24, 1000, -16, True, False, (1 << 20) * 2, "16384", 16.0):
                with self.subTest(bad_align=bad_align), self.assertRaises(ValueError):
                    sw16.write(Path(td) / "bad.safetensors", header_align=bad_align)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
    unittest.main()
