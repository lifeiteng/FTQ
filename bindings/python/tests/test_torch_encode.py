# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""Tests for FTQ PyTorch + Triton/MPS GPU encoder (`ftq.encode_torch`)."""

import sys
import time
import unittest
from importlib.util import find_spec

import numpy as np
import ftq

HAS_TORCH = find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from ftq.triton_viterbi import triton_available


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TorchEncodeTests(unittest.TestCase):
    def test_ring_seam(self):
        rng = np.random.default_rng(8675309)
        w = rng.standard_normal((96, 2048), dtype=np.float32)[80:, 1600:1728].copy()
        for triton in ([False, True] if self.device.type == "cuda" and triton_available() else [False]):
            with self.subTest(triton=triton):
                t = ftq.encode_torch(torch.from_numpy(w).to(self.device), bpw=7.875,
                                     refine_iters=1, use_triton=triton)
                mse = np.mean((t.decode().astype(np.float64) - w) ** 2, axis=1)
                self.assertLess(mse[0], 4 * np.median(mse))

    def test_wide_peak(self):
        rng = np.random.default_rng(34)
        w = rng.standard_normal((16, 512), dtype=np.float32)
        w[9, 315] = 8.0
        t = ftq.encode_torch(torch.from_numpy(w).to(self.device), bpw=8, refine_iters=3)
        self.assertLess(abs(t.decode()[9, 315] - 8.0), 0.1)

    @classmethod
    def setUpClass(cls):
        if torch.cuda.is_available():
            cls.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            cls.device = torch.device("mps")
        else:
            cls.device = torch.device("cpu")
        print(f"\n[TorchEncodeTests] device={cls.device}, triton={triton_available()}")

    def _snr_db(self, ref: np.ndarray, rec: np.ndarray) -> float:
        sig = float(np.sum(ref.astype(np.float64) ** 2))
        err = float(np.sum((ref.astype(np.float64) - rec.astype(np.float64)) ** 2))
        return 10.0 * np.log10(sig / (err + 1e-30))

    def test_refinement_default(self):
        w = torch.from_numpy(np.random.default_rng(42).standard_normal((16, 16), dtype=np.float32))
        default = ftq.encode_torch(w, bpw=2, device=self.device).to_bytes()
        for passes in (0, 32):
            explicit = ftq.encode_torch(w, bpw=2, device=self.device, refine_iters=passes)
            self.assertEqual(default, explicit.to_bytes())
        short = ftq.encode_torch(w, bpw=2, device=self.device, refine_iters=2)
        self.assertNotEqual(default, short.to_bytes())

    def test_triton_import_failure_is_visible(self):
        import builtins
        from unittest.mock import Mock, patch
        from ftq.triton_viterbi import viterbi_exact_batch

        real_import = builtins.__import__

        def broken_import(name, *args, **kwargs):
            if name == "triton":
                raise RuntimeError("broken Triton installation")
            return real_import(name, *args, **kwargs)

        y = Mock(ndim=2, shape=(1, 256), is_cuda=True)
        with patch("builtins.__import__", side_effect=broken_import), \
             patch.dict(sys.modules):
            sys.modules.pop("ftq._triton_kernels", None)
            with self.assertRaisesRegex(RuntimeError, "broken Triton installation"):
                viterbi_exact_batch(y, y, y, y, y, y, 32, 0, 0.0, False, use_triton=True)

    def test_importance_common_exponent(self):
        weights = torch.randn((16, 16), generator=torch.Generator().manual_seed(17))
        diag = torch.arange(16, dtype=torch.float32) / 8
        for imp in (diag, torch.diag(diag)):
            def encode(factor):
                return ftq.encode_torch(weights, bpw=2, importance=imp * factor, device="cpu").to_bytes()

            baseline = encode(1.)
            for exponent in (-100, 100, -30, -32, 32):
                with self.subTest(rank=imp.ndim, exponent=exponent):
                    self.assertEqual(encode(2. ** exponent), baseline)

    def test_tiny_positive_importance_and_padded_lut_fit(self):
        from unittest.mock import patch
        from ftq import torch_encode

        w = torch.randn((17, 19), generator=torch.Generator().manual_seed(38))
        diag = torch.ones(19)
        diag[0], diag[1] = 0., 1e-9
        with patch.object(torch_encode, "_row_rms", wraps=torch_encode._row_rms) as rms:
            tensor = ftq.encode_torch(w, bpw=2, importance=diag, fit_custom_lut=True,
                                      hadamard=False, device="cpu")
        self.assertEqual(tensor.decode().shape, (17, 19))
        applied = rms.call_args.args[2]
        torch.testing.assert_close(applied[:2], torch.tensor([1e-6, 1e-9]), atol=0., rtol=0.)
        self.assertTrue((applied[19:] == 0).all())
        diag[0], diag[1] = 2.0**100, 2.0**-60
        with patch.object(torch_encode, "_row_rms", wraps=torch_encode._row_rms) as rms:
            ftq.encode_torch(w, bpw=2, importance=diag, hadamard=False, device="cpu")
        self.assertEqual(rms.call_args.args[2][1].item(), torch.finfo(torch.float32).tiny)

    def test_importance_validation_and_subnormal_peak(self):
        w = torch.randn((16, 16), generator=torch.Generator().manual_seed(3))
        diag = torch.arange(16, dtype=torch.float32) / 8
        for dev in {torch.device("cpu"), self.device}:
            with self.subTest(device=dev):
                ref = ftq.encode_torch(w, bpw=2, importance=diag, device=dev)
                small = ftq.encode_torch(w, bpw=2, importance=diag * 2.0**-130, device=dev)
                self.assertEqual(small.to_bytes(), ref.to_bytes())
        diag[1] = -1
        with self.assertRaisesRegex(ValueError, "non-negative"):
            ftq.encode_torch(w, bpw=2, importance=torch.diag(diag), device="cpu")

    def test_fp4_validates_block_scale_shapes(self):
        from ftq.torch_encode import dequantize_input_to_f32

        for fmt, block in (("mxfp4", 32), ("nvfp4", 16)):
            packed = torch.full((1, block // 2 + 1), 0x22, dtype=torch.uint8)
            units = 127 if fmt == "mxfp4" else 1
            dtype = torch.uint8 if fmt == "mxfp4" else torch.float32
            for shape in ((3, 2), (1, 3), (1, 1), (2,)):
                with self.subTest(fmt=fmt, shape=shape), self.assertRaises(ValueError):
                    dequantize_input_to_f32(packed, input_format=fmt,
                                            input_scale=torch.full(shape, units, dtype=dtype))
            restored = dequantize_input_to_f32(
                packed, input_format=fmt, input_scale=torch.full((1, 2), units, dtype=dtype)
            )
            torch.testing.assert_close(restored, torch.ones(1, block + 2))

        with self.assertRaisesRegex(ValueError, "tensor_scale"):
            dequantize_input_to_f32(packed, input_format="nvfp4", input_scale=torch.ones(1, 2),
                                    tensor_scale=torch.ones(3, 1))
        with self.assertRaisesRegex(ValueError, "uint8"):
            dequantize_input_to_f32(packed, input_format="mxfp4", input_scale=torch.full((1, 1), 127.5))
        with self.assertRaisesRegex(ValueError, "floating-point"):
            dequantize_input_to_f32(packed, input_format="nvfp4",
                                    input_scale=torch.ones((1, 2), dtype=torch.uint8))

    def test_fp32_scale_encoding_handles_large_and_small_weights(self):
        weights = torch.ones((16, 16), dtype=torch.float32)
        unit_weights = weights.numpy()
        devices = {torch.device("cpu"): (1e20, 1e-26, 1e-40)}
        if self.device.type != "cpu":
            devices[self.device] = (1e20, 1e-26)
        for dev, factors in devices.items():
            for fit_lut in (False, True):
                def encode(w):
                    return ftq.encode_torch(w, bpw=2, scale_kind=ftq.FTQ_SCALE_FP32,
                                            fit_custom_lut=fit_lut, device=dev)

                ref = encode(weights).decode()
                ref_error = np.linalg.norm(ref - unit_weights)
                for factor in factors:
                    with self.subTest(device=dev, fit_lut=fit_lut, factor=factor):
                        decoded = encode(weights * factor).decode() / factor
                        # Uniform input admits different trellis paths with similar error.
                        self.assertLessEqual(np.linalg.norm(decoded - unit_weights), ref_error + 0.1)

    def test_ftq_linear_fp16_lut_uses_same_weights_for_batch_and_checkpoint(self):
        import io
        from ftq.nn import FTQLinear

        rng = np.random.default_rng(0)
        weights = rng.standard_normal((16, 16), dtype=np.float32)
        src = ftq.encode(weights, bpw=8, quality=ftq.FTQ_QUALITY_FAST)
        dst = ftq.encode(weights * 2, bpw=8, quality=ftq.FTQ_QUALITY_FAST)
        x = torch.ones(1, 16)
        ref = torch.from_numpy(src.gemv(x.numpy()[0])).unsqueeze(0)
        layer = FTQLinear(src)
        torch.testing.assert_close(layer(x), ref)
        with self.subTest("batched"):
            torch.testing.assert_close(layer(x.repeat(2, 1)), ref.repeat(2, 1))
        with self.subTest("compact"):
            self.assertEqual(set(layer.state_dict()), {"_extra_state"})
            self.assertIsNone(layer.w_q8_padded)
        with self.subTest("uncached"):
            uncached = FTQLinear.from_ftq_tensor(src, cache_decoded=False)
            torch.testing.assert_close(uncached(x.repeat(2, 1)), ref.repeat(2, 1))
            self.assertIsNone(uncached._decoded_weight)
        with self.subTest("restored"):
            data = io.BytesIO()
            torch.save(layer.state_dict(), data)
            data.seek(0)
            loaded = FTQLinear(dst)
            self.assertFalse(torch.allclose(loaded(x.repeat(2, 1)), ref.repeat(2, 1)))
            loaded.load_state_dict(torch.load(data, weights_only=True))
            torch.testing.assert_close(loaded(x), ref)
            torch.testing.assert_close(loaded(x.repeat(2, 1)), ref.repeat(2, 1))
            self.assertNotIn("_decoded_weight", loaded.state_dict())
            torch.testing.assert_close(loaded.half()(x.half().repeat(2, 1)), ref.half().repeat(2, 1))
        with self.subTest("legacy"):
            codes, scales = src.dequant_i8(padded=True)
            legacy_state = {"w_q8_padded": torch.from_numpy(codes), "w_scales_padded": torch.from_numpy(scales)}
            with self.assertRaisesRegex(RuntimeError, "incomplete legacy"):
                FTQLinear(dst).load_state_dict({"w_q8_padded": legacy_state["w_q8_padded"]}, strict=False)
            with self.assertRaisesRegex(RuntimeError, "rotation"):
                FTQLinear(dst).load_state_dict(dict(legacy_state, signs_in=torch.ones(128)), strict=False)
            rotated = ftq.encode(weights, bpw=8, rot_in=True, quality=ftq.FTQ_QUALITY_FAST)
            with self.assertRaisesRegex(RuntimeError, "rotation"):
                FTQLinear(rotated).load_state_dict(legacy_state, strict=False)
            legacy = FTQLinear(dst)
            legacy.load_state_dict(legacy_state, strict=True)
            self.assertIsNone(legacy.ftq_tensor)
            torch.testing.assert_close(legacy(x).repeat(2, 1), legacy(x.repeat(2, 1)))
            self.assertFalse(torch.allclose(legacy(x), ref))
            restored = FTQLinear(dst)
            restored.load_state_dict(legacy.state_dict())
            torch.testing.assert_close(restored(x), legacy(x))
            restored.load_state_dict(layer.state_dict())
            torch.testing.assert_close(restored(x), ref)
            self.assertIsNone(restored.w_q8_padded)

    def test_multi_dtype_fp32_fp16_bf16_fp8_mxfp4_nvfp4(self):
        rng = np.random.default_rng(2026)
        w_np = rng.standard_normal((64, 128)).astype(np.float32)
        w_f32 = torch.from_numpy(w_np).to(self.device)

        # 1. FP32, FP16, BF16 (rotation off by default unless hadamard=True)
        t_default = ftq.encode_torch(w_f32, bpw=4.0, device=self.device)
        self.assertEqual(int(t_default.fmt.flags) & ftq.FTQ_FLAG_ROT_BOTH_128, 0)
        self.assertIsNone(t_default.signs_in)
        self.assertIsNone(t_default.signs_out)

        for dt in (torch.float32, torch.float16, torch.bfloat16):
            t = ftq.encode_torch(w_f32.to(dt), bpw=4.0, hadamard=True, device=self.device)
            blob = t.to_bytes()
            t2 = ftq.from_bytes(blob)
            w_rec = t2.decode()
            snr = self._snr_db(w_np, w_rec)
            self.assertGreater(snr, 22.5, f"dtype={dt} snr={snr:.2f}")
            # INT8 reconstruction for this encoded sample matches stored-domain FP32 within tolerance.
            q8, sc8 = t2.dequant_i8()
            w_rot = t2.decode(keep_rotated=True)
            np.testing.assert_allclose(q8.astype(np.float32) * sc8[:, None], w_rot, atol=1e-5, rtol=1e-5)

        # 2. FP8 E4M3 with 2D block-wise scales (e.g. DeepSeek-style 32x32 blocks)
        if hasattr(torch, "float8_e4m3fn"):
            blk = w_f32.reshape(2, 32, 4, 32)
            bmax = blk.abs().amax(dim=(1, 3)).clamp(min=1e-6)
            bscale = (bmax / 448.0).contiguous()
            fp8_src = w_f32 / bscale.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
            w_fp8 = (fp8_src.cpu() if self.device.type == "mps" else fp8_src).to(torch.float8_e4m3fn)
            t_fp8 = ftq.encode_torch(w_fp8, bpw=4.0, input_scale=bscale, block_size=(32, 32), device=self.device)
            snr_fp8 = self._snr_db(w_np, t_fp8.decode())
            self.assertGreater(snr_fp8, 21.5, f"FP8 snr={snr_fp8:.2f}")

        # 3. MXFP4 (E2M1 packed uint8 + E8M0 block-32 scale)
        w_blk = w_f32.reshape(64, 4, 32)
        amax = w_blk.abs().amax(dim=-1).clamp(min=1e-6)
        exp = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32)
        e8m0 = torch.clamp(exp + 127, 1, 254).to(torch.uint8)
        sc = torch.ldexp(torch.ones_like(amax), e8m0.to(torch.int32) - 127)
        vals = (w_blk / sc.unsqueeze(-1)).reshape(64, 128)
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=self.device)
        sign = (vals < 0).to(torch.uint8) << 3
        mag_idx = (vals.abs().unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
        nib = sign | mag_idx
        packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
        t_mx = ftq.encode_torch(packed, bpw=4.0, input_format="mxfp4", input_scale=e8m0, device=self.device)
        self.assertGreater(self._snr_db(w_np, t_mx.decode()), 14.0)

        # 4. NVFP4 (E2M1 packed uint8 + block-16 scale + tensor_scale)
        sc16 = torch.ones((64, 8), dtype=torch.float32, device=self.device) * 0.25
        t_nv = ftq.encode_torch(packed, bpw=3.0, input_format="nvfp4", input_scale=sc16, tensor_scale=2.0, device=self.device)
        self.assertEqual(t_nv.shape, (64, 128))

    def test_mps_fp8_cpu_cast_before_device_upload(self):
        if self.device.type != "mps" or not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("MPS + float8_e4m3fn regression test")
        import unittest.mock as mock

        orig_to = torch.Tensor.to

        def guarded_to(tensor, *args, **kwargs):
            # Reproduce PyTorch < 2.15 MPS rejecting direct float8 -> MPS device transfer.
            if tensor.is_floating_point() and tensor.element_size() == 1:
                target_dev = kwargs.get("device", None)
                for a in args:
                    if isinstance(a, (torch.device, str)):
                        target_dev = a
                if target_dev is not None and torch.device(target_dev).type == "mps":
                    raise TypeError(
                        "Trying to convert Float8_e4m3fn to the MPS backend but it does not have support for that dtype."
                    )
            return orig_to(tensor, *args, **kwargs)

        w_cpu = torch.randn((16, 32), dtype=torch.float32).clamp(-6.0, 6.0)
        w_fp8 = w_cpu.to(torch.float8_e4m3fn)
        bscale = torch.ones((1, 1), dtype=torch.float32) * 0.5
        packed_nv = torch.full((16, 16), 0x22, dtype=torch.uint8)
        sc_nv_fp8 = (torch.ones((16, 2), dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)

        with mock.patch.object(torch.Tensor, "to", guarded_to):
            t_fp8 = ftq.encode_torch(
                w_fp8, bpw=4.0, input_scale=bscale, block_size=(16, 32), refine_iters=1, device="mps"
            )
            self.assertEqual(t_fp8.shape, (16, 32))
            t_nv = ftq.encode_torch(
                packed_nv, bpw=3.0, input_format="nvfp4", input_scale=sc_nv_fp8,
                tensor_scale=torch.tensor(1.0).to(torch.float8_e4m3fn), refine_iters=1, device="mps",
            )
            self.assertEqual(t_nv.shape, (16, 32))

    def test_four_luts_odd_shape_custom_lut_and_parity_with_c(self):
        rng = np.random.default_rng(77)
        w_np = rng.standard_normal((50, 70)).astype(np.float32)
        w_t = torch.from_numpy(w_np).to(self.device)
        x_np = rng.standard_normal((70,)).astype(np.float32)

        for lk in (ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_INT8_512,
                   ftq.FTQ_LUT_FP16_1024, ftq.FTQ_LUT_FP16_512):
            t = ftq.encode_torch(w_t, bpw=3.0, hadamard=False, lut_kind=lk,
                                 fit_custom_lut=(lk == ftq.FTQ_LUT_FP16_1024), device=self.device)
            t2 = ftq.from_bytes(t.to_bytes())
            w_rec = t2.decode()
            self.assertEqual(w_rec.shape, (50, 70))
            self.assertGreater(self._snr_db(w_np, w_rec), 16.5)
            y_g = t2.gemv(x_np)
            y_r = w_rec @ x_np
            rel = np.linalg.norm(y_g - y_r) / (np.linalg.norm(y_r) + 1e-12)
            self.assertLess(rel, 1e-4)
        w_tiny = torch.randn((128, 128), dtype=torch.float32, device=self.device)
        t_u_e2m1 = ftq.encode_torch(w_tiny, rate_q3=19, hadamard=False, device=self.device)
        t_u_int8 = ftq.encode_torch(w_tiny, rate_q3=20, hadamard=False, device=self.device)
        t_rot_lo = ftq.encode_torch(w_tiny, rate_q3=16, hadamard=True, device=self.device)
        t_lo = ftq.encode_torch(w_tiny, bpw=5.375, hadamard=False, device=self.device)
        t_hi = ftq.encode_torch(w_tiny, bpw=5.5, hadamard=False, device=self.device)
        self.assertEqual(t_u_e2m1.lut_kind, ftq.FTQ_LUT_E2M1_1024)
        self.assertEqual(t_u_e2m1.fmt.lut_id, ftq.FTQ_LUT_ID_E2M1_P1_UNROT)
        self.assertEqual(t_u_int8.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_u_int8.fmt.lut_id, ftq.FTQ_LUT_ID_GAUSS_FIB)
        self.assertEqual(t_rot_lo.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_rot_lo.fmt.lut_id, ftq.FTQ_LUT_ID_GAUSS_FIB)
        self.assertEqual(t_lo.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_hi.lut_kind, ftq.FTQ_LUT_FP16_1024)

    def test_ldlq_asymmetric_hessian_on_gpu(self):
        rng = np.random.default_rng(123)
        w_np = rng.standard_normal((128, 32)).astype(np.float32)
        w_t = torch.from_numpy(w_np).to(self.device)
        for lk, delta_frac in ((ftq.FTQ_LUT_INT8_1024, 0.02), (ftq.FTQ_LUT_DEFAULT, 0.05)):
            t_none = ftq.encode_torch(w_t, bpw=2.0, hadamard=False, lut_kind=lk, device=self.device)
            w_none = t_none.decode()

            for a, c, b, max_ratio in ((1.0, 9.0, 2.7, 0.65), (9.0, 1.0, 2.7, 0.65)):
                H = np.zeros((32, 32), dtype=np.float32)
                for i in range(16):
                    H[i, i] = a
                    H[i + 16, i + 16] = c
                    H[i, i + 16] = b
                    H[i + 16, i] = b
                t_ldlq = ftq.encode_torch(
                    w_t, bpw=2.0, hadamard=False, lut_kind=lk,
                    importance=torch.from_numpy(H).to(self.device), device=self.device,
                )
                w_ldlq = t_ldlq.decode()
                # Also verify close parity with C++ encoder's reverse-Cholesky LDLQ
                t_c = ftq.encode(w_np, bpw=2.0, hadamard=False, lut_kind=lk, importance=H)
                w_c = t_c.decode()
                e_n = w_np - w_none
                e_l = w_np - w_ldlq
                e_c = w_np - w_c
                pn = float(np.sum((e_n @ H) * e_n))
                pl = float(np.sum((e_l @ H) * e_l))
                pc_loss = float(np.sum((e_c @ H) * e_c))
                self.assertLess(pl, pn * max_ratio, f"(lk={lk},a={a},c={c}): pl={pl:.3f} vs pn={pn:.3f}")
                self.assertAlmostEqual(
                    pl, pc_loss, delta=delta_frac * pn,
                    msg=f"lk={lk} GPU vs C++ LDLQ mismatch: pl={pl:.3f}, pc={pc_loss:.3f}",
                )

    @unittest.skipUnless(HAS_TORCH and triton_available(), "CUDA + Triton not available")
    def test_triton_vs_torch_exact_parity_and_speed(self):
        rng = np.random.default_rng(999)
        w_np = rng.standard_normal((64, 128)).astype(np.float32)
        w_cuda = torch.from_numpy(w_np).cuda()
        for bpw in (1.5, 2.0, 3.0, 4.0, 6.0):
            t_tr = ftq.encode_torch(w_cuda, bpw=bpw, refine_iters=1, use_triton=True, device="cuda")
            t_pt = ftq.encode_torch(w_cuda, bpw=bpw, refine_iters=1, use_triton=False, device="cuda")
            # Exact bitstream/scale/delta parity between Triton CUDA and PyTorch fallback
            self.assertEqual(t_tr.to_bytes(), t_pt.to_bytes(), msg=f"bpw={bpw}: Triton vs PyTorch blob mismatch")

        # Exact bit-exact parity for row_tile=True (n_pairs=64) across fb=0..6 & nc!=32
        w_rt_cuda = torch.randn((7, 128), dtype=torch.float32, device="cuda")
        for rq in (8, 9, 24, 25, 32, 40, 48, 56, 64):
            t_rt_tr = ftq.encode_torch(w_rt_cuda, rate_q3=rq, row_tile=True, hadamard=True,
                                       refine_iters=1, use_triton=True, device="cuda")
            t_rt_pt = ftq.encode_torch(w_rt_cuda, rate_q3=rq, row_tile=True, hadamard=True,
                                       refine_iters=1, use_triton=False, device="cuda")
            self.assertEqual(t_rt_tr.to_bytes(), t_rt_pt.to_bytes(), msg=f"row_tile q3={rq}: Triton vs PyTorch mismatch")

        # Exercise B > max_b chunking branch in _viterbi_exact_batch_triton (at nc=24, max_g=32768 -> max_b=256)
        from ftq.triton_viterbi import _viterbi_exact_batch_triton
        lut_i8 = np.frombuffer(ftq._builtin_lut_snapshot(ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_ID_GAUSS_FIB, ftq.FTQ_LUT_VER_V1), dtype=np.int8).reshape(1024, 2)
        lut_a_i8 = torch.from_numpy(lut_i8[:, 0].copy()).to(device="cuda", dtype=torch.int32)
        lut_b_i8 = torch.from_numpy(lut_i8[:, 1].copy()).to(device="cuda", dtype=torch.int32)
        lut_a = lut_a_i8.to(torch.float32) * (1.0 / 64.0)
        lut_b = lut_b_i8.to(torch.float32) * (1.0 / 64.0)
        y_ch = torch.randn((260, 256), dtype=torch.float32, device="cuda")
        w_ch = torch.ones((260, 256), dtype=torch.float32, device="cuda")
        st_chunked = _viterbi_exact_batch_triton(y_ch, w_ch, lut_a, lut_b, lut_a_i8, lut_b_i8, 24, 0, 0.0, False)
        self.assertEqual(st_chunked.shape, (260, 128))
        st_head = _viterbi_exact_batch_triton(y_ch[:4], w_ch[:4], lut_a, lut_b, lut_a_i8, lut_b_i8, 24, 0, 0.0, False)
        self.assertTrue(torch.equal(st_chunked[:4], st_head))

        # Quick throughput sanity check on 256 x 2304 BF16 (2304 tiles)
        w_big = torch.randn((256, 2304), dtype=torch.bfloat16, device="cuda")
        # Warmup
        _ = ftq.encode_torch(w_big[:32, :256], bpw=4.0, refine_iters=1, use_triton=True, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        t_big = ftq.encode_torch(w_big, bpw=4.0, refine_iters=2, use_triton=True, device="cuda")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        snr_big = self._snr_db(w_big.float().cpu().numpy(), t_big.decode())
        print(f"  [Triton CUDA] 256x2304 BF16 @ 4.0 bpw (2-iter exact): {dt:.3f}s | SNR={snr_big:.3f} dB")
        self.assertGreater(snr_big, 23.0)

    def test_fp8_non_divisible_block_scale_custom_lut_and_ftq_linear_prefill(self):
        from ftq.nn import FTQLinear

        # 1. Ambiguous 2D FP8 block scale on 129 cols with 2 scales must reject unless block_size=(128,128) is given
        w129 = torch.randn((16, 129), dtype=torch.float32)
        sc_bad = torch.ones((1, 2), dtype=torch.float32)
        with self.assertRaises(ValueError):
            ftq.encode_torch(w129, bpw=3.0, input_scale=sc_bad, refine_iters=1, device="cpu")
        t129 = ftq.encode_torch(w129, bpw=3.0, input_scale=sc_bad, block_size=(128, 128), refine_iters=1, device="cpu")
        self.assertEqual(t129.shape, (16, 129))

        # 2. External custom_lut= roundtrip between encode_torch and C reader
        rng = np.random.default_rng(77)
        W_np = rng.standard_normal((32, 32)).astype(np.float32)
        ext_lut = np.linspace(0, 127, 512 * 2, dtype=np.float32).round().astype(np.int8).reshape(512, 2)
        t_ext = ftq.encode_torch(torch.from_numpy(W_np).to(self.device), bpw=3.0, hadamard=False,
                                 lut_kind=ftq.FTQ_LUT_INT8_512, custom_lut=ext_lut, refine_iters=1, device=self.device)
        self.assertEqual(t_ext.lut_id, ftq.FTQ_LUT_ID_CUSTOM)
        self.assertEqual(bytes(t_ext.lut), ext_lut.tobytes())
        self.assertEqual(ftq.from_bytes(t_ext.to_bytes()).to_bytes(), t_ext.to_bytes())

        # 3. Rotated prefill parity on non-128-multiple 17x19 via FTQLinear (logical FP32) vs Decode GEMV!
        W17 = rng.standard_normal((17, 19)).astype(np.float32)
        X_batch = rng.standard_normal((5, 19)).astype(np.float32)
        bias_np = rng.standard_normal((17,)).astype(np.float32)
        for rot_in, rot_out in ((True, True), (True, False), (False, True), (False, False)):
            t17 = ftq.encode_torch(torch.from_numpy(W17).to(self.device), bpw=4.0,
                                   rot_in=rot_in, rot_out=rot_out, refine_iters=1, device=self.device)
            lin = FTQLinear.from_ftq_tensor(t17, bias=torch.from_numpy(bias_np), device=self.device)
            y_prefill = lin(torch.from_numpy(X_batch).to(self.device)).cpu().numpy()
            for m in range(5):
                y_gemv = t17.gemv(X_batch[m]) + bias_np
                rel = np.linalg.norm(y_prefill[m] - y_gemv) / (np.linalg.norm(y_gemv) + 1e-8)
                self.assertLess(rel, 1e-4, f"rot=({rot_in},{rot_out}) prefill vs gemv rel={rel}")

        # 4. Loading state replaces the original encoded weights.
        t_a = ftq.encode_torch(torch.from_numpy(rng.standard_normal((17, 19)).astype(np.float32)), bpw=4.0, refine_iters=1, device="cpu")
        t_b = ftq.encode_torch(torch.from_numpy(rng.standard_normal((17, 19)).astype(np.float32)), bpw=4.0, refine_iters=1, device="cpu")
        lin_src = FTQLinear.from_ftq_tensor(t_a, bias=torch.from_numpy(bias_np), device="cpu")
        lin_dst = FTQLinear.from_ftq_tensor(t_b, bias=torch.zeros(17), device="cpu")
        lin_dst.load_state_dict(lin_src.state_dict())
        self.assertIsNotNone(lin_dst.ftq_tensor)
        x1 = torch.from_numpy(X_batch[:1])
        x2 = torch.from_numpy(X_batch[:2])
        np.testing.assert_allclose(lin_dst(x1).numpy(), lin_src(x1).numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(lin_dst(x2).numpy(), lin_src(x2).numpy(), atol=1e-4, rtol=1e-4)

    def test_torch_encode_row_tile(self):
        rng = np.random.default_rng(271828)
        for cols in (128, 200):
            W_np = rng.standard_normal((7, cols)).astype(np.float32)
            W_t = torch.from_numpy(W_np).to(self.device)
            with self.assertRaises(ValueError):
                ftq.encode_torch(W_t, bpw=2.0, row_tile=True, rot_out=True, device=self.device)
            for rq, min_snr in ((8, 4.0), (9, 5.0), (16, 10.0), (24, 16.0), (25, 16.5),
                                (32, 21.0), (40, 27.0), (48, 30.0), (56, 36.0), (64, 41.0)):
                for had in (False, True):
                    t = ftq.encode_torch(
                        W_t, rate_q3=rq, row_tile=True, hadamard=had, refine_iters=2, device=self.device
                    )
                    self.assertTrue(bool(t.fmt.flags & ftq.FTQ_FLAG_ROW_TILE))
                    self.assertFalse(bool(t.fmt.flags & ftq.FTQ_FLAG_ROT_OUT_128))
                    self.assertEqual(bool(t.fmt.flags & ftq.FTQ_FLAG_ROT_IN_128), had)
                    dec = ftq.from_bytes(t.to_bytes()).decode()
                    snr = self._snr_db(W_np, dec)
                    self.assertGreater(snr, min_snr, f"cols={cols} q3={rq} had={had} snr={snr:.2f}")
                    np.testing.assert_array_equal(t.get_rows([5, 0, 6]), dec[[5, 0, 6]])

        # Also exercise row_tile + 1D diagonal importance & 2D LDLQ importance
        W128 = rng.standard_normal((5, 128)).astype(np.float32)
        imp1d = torch.linspace(1.0, 4.0, 128, device=self.device)
        t_diag = ftq.encode_torch(
            torch.from_numpy(W128).to(self.device), bpw=2.0, row_tile=True, importance=imp1d,
            refine_iters=1, device=self.device,
        )
        self.assertGreater(self._snr_db(W128, t_diag.decode()), 9.5)
        H128 = torch.diag(imp1d)
        t_ldlq = ftq.encode_torch(
            torch.from_numpy(W128).to(self.device), bpw=2.0, row_tile=True, rot_in=True,
            importance=H128, refine_iters=1, device=self.device,
        )
        self.assertGreater(self._snr_db(W128, t_ldlq.decode()), 9.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
