# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""Tests for FTQ PyTorch + Triton/MPS GPU encoder (`ftq.encode_torch`)."""

import time
import unittest

import numpy as np
import ftq

try:
    import torch
    from ftq.triton_viterbi import triton_available
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TorchEncodeTests(unittest.TestCase):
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

    def test_multi_dtype_fp32_fp16_bf16_fp8_mxfp4_nvfp4(self):
        rng = np.random.default_rng(2026)
        w_np = rng.standard_normal((64, 128)).astype(np.float32)
        w_f32 = torch.from_numpy(w_np).to(self.device)

        # 1. FP32, FP16, BF16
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
            w_fp8 = (w_f32 / bscale.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)).to(torch.float8_e4m3fn)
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
        w_tiny = torch.randn((16, 16), dtype=torch.float32, device=self.device)
        t_lo = ftq.encode_torch(w_tiny, bpw=5.375, hadamard=False, device=self.device)
        t_hi = ftq.encode_torch(w_tiny, bpw=5.5, hadamard=False, device=self.device)
        self.assertEqual(t_lo.lut_kind, ftq.FTQ_LUT_INT8_1024)
        self.assertEqual(t_hi.lut_kind, ftq.FTQ_LUT_FP16_1024)

    def test_ldlq_asymmetric_hessian_on_gpu(self):
        rng = np.random.default_rng(123)
        w_np = rng.standard_normal((128, 32)).astype(np.float32)
        w_t = torch.from_numpy(w_np).to(self.device)
        t_none = ftq.encode_torch(w_t, bpw=2.0, hadamard=False, device=self.device)
        w_none = t_none.decode()

        for a, c, b, max_ratio in ((1.0, 9.0, 2.7, 0.65), (9.0, 1.0, 2.7, 0.65)):
            H = np.zeros((32, 32), dtype=np.float32)
            for i in range(16):
                H[i, i] = a
                H[i + 16, i + 16] = c
                H[i, i + 16] = b
                H[i + 16, i] = b
            t_ldlq = ftq.encode_torch(w_t, bpw=2.0, hadamard=False,
                                      importance=torch.from_numpy(H).to(self.device), device=self.device)
            w_ldlq = t_ldlq.decode()
            # Also verify bit-close parity with C++ encoder's reverse-Cholesky LDLQ
            t_c = ftq.encode(w_np, bpw=2.0, hadamard=False, importance=H)
            w_c = t_c.decode()
            e_n = w_np - w_none
            e_l = w_np - w_ldlq
            e_c = w_np - w_c
            pn = float(np.sum((e_n @ H) * e_n))
            pl = float(np.sum((e_l @ H) * e_l))
            pc_loss = float(np.sum((e_c @ H) * e_c))
            self.assertLess(pl, pn * max_ratio, f"(a={a},c={c}): pl={pl:.3f} vs pn={pn:.3f}")
            self.assertAlmostEqual(pl, pc_loss, delta=0.02 * pn,
                                   msg=f"GPU vs C++ LDLQ mismatch: pl={pl:.3f}, pc={pc_loss:.3f}")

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

        # 3. Rotated prefill parity on non-128-multiple 17x19 via FTQLinear (padded stored INT8) vs Decode GEMV!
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

        # 4. FTQLinear.load_state_dict() must invalidate cached ftq_tensor so CPU M=1 matches M=2!
        t_a = ftq.encode_torch(torch.from_numpy(rng.standard_normal((17, 19)).astype(np.float32)), bpw=4.0, refine_iters=1, device="cpu")
        t_b = ftq.encode_torch(torch.from_numpy(rng.standard_normal((17, 19)).astype(np.float32)), bpw=4.0, refine_iters=1, device="cpu")
        lin_src = FTQLinear.from_ftq_tensor(t_a, bias=torch.from_numpy(bias_np), device="cpu")
        lin_dst = FTQLinear.from_ftq_tensor(t_b, bias=torch.zeros(17), device="cpu")
        lin_dst.load_state_dict(lin_src.state_dict())
        self.assertIsNone(lin_dst.ftq_tensor)
        x1 = torch.from_numpy(X_batch[:1])
        x2 = torch.from_numpy(X_batch[:2])
        np.testing.assert_allclose(lin_dst(x1).numpy(), lin_src(x1).numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(lin_dst(x2).numpy(), lin_src(x2).numpy(), atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
