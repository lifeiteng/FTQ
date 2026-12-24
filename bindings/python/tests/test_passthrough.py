# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

"""Tests for FTQ v3 native FP4/FP8 pass-through Python bindings and hybrid Safetensors v1 I/O."""

from __future__ import annotations

import ctypes
import gc
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ftq


E2M1_TABLE = np.array(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=np.float32,
)


def _decode_e8m0_byte(e: int) -> np.float32:
    if e == 0xFF:
        return np.float32(0.0)
    bits = 0x00400000 if e == 0 else (int(e) << 23)
    return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]


def _decode_e4m3fn_byte(b: int) -> np.float32:
    b &= 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0x0F and mant == 0x07:
        return np.float32(0.0)
    if exp == 0:
        val = (mant / 8.0) * (2.0 ** -6)
    else:
        val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return np.float32(sign * val)


def _u32_to_f32(bits: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0])


def _f32_to_u32(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def _ref_mxfp4(packed: np.ndarray, scales_e8m0: np.ndarray, cols: int) -> np.ndarray:
    p = packed.view(np.uint8)
    rows = p.shape[0]
    out = np.empty((rows, cols), dtype=np.float32)
    sc_f = np.vectorize(_decode_e8m0_byte, otypes=[np.float32])(scales_e8m0)
    for r in range(rows):
        for c in range(cols):
            byte = int(p[r, c >> 1])
            nib = (byte & 0x0F) if ((c & 1) == 0) else ((byte >> 4) & 0x0F)
            out[r, c] = np.float32(E2M1_TABLE[nib] * sc_f[r, c >> 5])
    return out


def _ref_nvfp4(
    packed: np.ndarray,
    scales_e4m3: np.ndarray,
    global_scale_bits: int,
    *,
    is_div: bool,
    cols: int,
) -> np.ndarray:
    p = packed.view(np.uint8)
    rows = p.shape[0]
    gs = np.float32(_u32_to_f32(global_scale_bits))
    out = np.empty((rows, cols), dtype=np.float32)
    sc_f = np.vectorize(_decode_e4m3fn_byte, otypes=[np.float32])(scales_e4m3)
    for r in range(rows):
        for c in range(cols):
            byte = int(p[r, c >> 1])
            nib = (byte & 0x0F) if ((c & 1) == 0) else ((byte >> 4) & 0x0F)
            base = np.float32(E2M1_TABLE[nib] * sc_f[r, c >> 4])
            out[r, c] = np.float32(base / gs) if is_div else np.float32(base * gs)
    return out


def _ref_fp8(
    weight_e4m3: np.ndarray,
    scales: np.ndarray,
    *,
    block_size: tuple[int, int],
    scale_kind: int,
) -> np.ndarray:
    rows, cols = weight_e4m3.shape
    br, bc = block_size
    eff_br = rows if br == 0 else br
    eff_bc = cols if bc == 0 else bc
    if scale_kind == ftq.FTQ_SCALE_E8M0:
        sc_f = np.vectorize(_decode_e8m0_byte, otypes=[np.float32])(scales)
    else:
        sc_f = scales.astype(np.float32)
    w_f = np.vectorize(_decode_e4m3fn_byte, otypes=[np.float32])(weight_e4m3)
    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            out[r, c] = np.float32(w_f[r, c] * sc_f[r // eff_br, c // eff_bc])
    return out


def _write_raw_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata=None,
    *,
    align_data_base: bool = True,
) -> None:
    hdr: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for key, (dtype_str, shape, raw) in tensors.items():
        hdr[key] = {"dtype": dtype_str, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    if metadata is not None:
        hdr["__metadata__"] = metadata
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    if align_data_base:
        pad = (-(8 + len(hdr_bytes))) & 15
        if pad:
            hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


class PassThroughBindingTests(unittest.TestCase):
    def test_constants_and_abi_mirrors(self):
        self.assertEqual(ftq.FTQ_FLAG_PASSTHROUGH, 1 << 5)
        self.assertEqual(ftq.FTQ_HAS_PASSTHROUGH, 1)
        self.assertEqual(ftq.FTQ_SCALE_E8M0, 2)
        self.assertEqual(ftq.FTQ_SCALE_FP8_E4M3, 3)
        self.assertEqual(ftq.FTQ_PT_E2M1_MXFP4, 0x10)
        self.assertEqual(ftq.FTQ_PT_E2M1_NVFP4_MUL, 0x11)
        self.assertEqual(ftq.FTQ_PT_E2M1_NVFP4_DIV, 0x12)
        self.assertEqual(ftq.FTQ_PT_E4M3_FP8, 0x20)
        self.assertEqual(ftq.FTQ_MOE_TABLE_OPT_PT_W8A8, 1 << 0)
        self.assertEqual(ftq.FTQ_PATH_PASSTHROUGH_F32, 8)
        self.assertEqual(ftq.FTQ_PATH_PASSTHROUGH_FP16_MMA, 9)
        self.assertEqual(ftq.FTQ_PATH_PASSTHROUGH_W8A8_MMA, 10)
        self.assertEqual(ftq.FTQ_PATH_PASSTHROUGH_NATIVE, 11)
        self.assertEqual(ftq.FTQ_WEIGHT_CAP_PASSTHROUGH, 1 << 3)
        self.assertEqual(ftq.FTQ_WEIGHT_CAP_PT_EXACT_I8, 1 << 4)
        self.assertEqual(ftq.FTQ_WEIGHT_CAP_PT_APPROX_W8A8, 1 << 5)
        self.assertEqual(ctypes.sizeof(ftq.FtqFormat), 32)
        self.assertEqual(ctypes.sizeof(ftq.FtqMoeClassDesc), 32)

    def test_wrap_constructors_validation_and_exact_bits(self):
        rng = np.random.default_rng(1234)
        rows, cols = 3, 34

        # MXFP4 accepts uint8 and int8 zero-copy
        p_u8 = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        p_i8 = p_u8.view(np.int8)
        sc_e8m0 = rng.integers(120, 134, size=(rows, (cols + 31) // 32), dtype=np.uint8)

        t_mx_u8 = ftq.wrap_mxfp4(p_u8, sc_e8m0)
        t_mx_i8 = ftq.wrap_mxfp4(p_i8, sc_e8m0, cols=cols)
        self.assertIsNone(t_mx_u8.lut)
        self.assertTrue(np.shares_memory(t_mx_u8.payload, p_u8))
        self.assertTrue(np.shares_memory(t_mx_u8.scales, sc_e8m0))
        self.assertTrue(np.shares_memory(t_mx_i8.payload, p_i8))
        self.assertEqual(t_mx_u8.fmt.flags, ftq.FTQ_FLAG_PASSTHROUGH)
        self.assertEqual(t_mx_u8.fmt.rate_q3, 32)
        self.assertEqual(t_mx_u8.fmt.lut_kind, ftq.FTQ_PT_E2M1_MXFP4)
        self.assertEqual(t_mx_u8.fmt.scale_kind, ftq.FTQ_SCALE_E8M0)
        self.assertEqual((t_mx_u8.fmt.lut_id, t_mx_u8.fmt.lut_version), (1, 32))
        self.assertEqual(_f32_to_u32(t_mx_u8.fmt.fine_delta), 0)

        with self.assertRaises(ValueError):
            ftq.wrap_mxfp4(p_u8, sc_e8m0, cols=cols - 2)
        with self.assertRaises(ValueError):
            ftq.wrap_mxfp4(p_u8, sc_e8m0.astype(np.int8))

        # NVFP4 requires explicit keyword-only scale_mode
        gs_bits = 0x3FC8F5C3
        gs_val = _u32_to_f32(gs_bits)
        sc_e4m3 = rng.integers(0x01, 0x7E, size=(rows, (cols + 15) // 16), dtype=np.uint8)
        with self.assertRaises(TypeError):
            ftq.wrap_nvfp4(p_u8, sc_e4m3, gs_val)  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            ftq.wrap_nvfp4(p_u8, sc_e4m3, gs_val, scale_mode="invalid")  # type: ignore[arg-type]

        for bad_gs in (0.0, -0.0, -1.0, float("nan"), float("inf"), 1e-50, 1e50, True):
            with self.subTest(bad_gs=bad_gs), self.assertRaises(ValueError):
                ftq.wrap_nvfp4(p_u8, sc_e4m3, bad_gs, scale_mode="mul")

        t_mul = ftq.wrap_nvfp4(p_u8, sc_e4m3, np.float32(gs_val), scale_mode="mul")
        t_div = ftq.wrap_nvfp4(p_u8, sc_e4m3, np.array(gs_val, dtype=np.float32), scale_mode="div")
        self.assertIsNone(t_mul.lut)
        self.assertIsNone(t_div.lut)
        self.assertEqual(t_mul.fmt.lut_kind, ftq.FTQ_PT_E2M1_NVFP4_MUL)
        self.assertEqual(t_div.fmt.lut_kind, ftq.FTQ_PT_E2M1_NVFP4_DIV)
        self.assertEqual(_f32_to_u32(t_mul.fmt.fine_delta), gs_bits)
        self.assertEqual(_f32_to_u32(t_div.fmt.fine_delta), gs_bits)

        # Wire-valid NVFP4_DIV divisor 2^-129 must be accepted
        tiny_div = np.float32(2.0 ** -129)
        t_tiny_div = ftq.wrap_nvfp4(p_u8, sc_e4m3, tiny_div, scale_mode="div")
        self.assertEqual(_f32_to_u32(t_tiny_div.fmt.fine_delta), _f32_to_u32(float(tiny_div)))

        # FP8 / MXFP8
        w_fp8 = np.arange(5 * 130, dtype=np.uint32).reshape(5, 130).astype(np.uint8) & 0x7E
        sc_f32_1x128 = np.array([[0.25, 0.5]] * 5, dtype=np.float32)
        t_fp8_1x128 = ftq.wrap_fp8(w_fp8, sc_f32_1x128, block_size=(1, 128))
        self.assertIsNone(t_fp8_1x128.lut)
        self.assertEqual(t_fp8_1x128.fmt.scale_kind, ftq.FTQ_SCALE_FP32)
        self.assertEqual((t_fp8_1x128.fmt.lut_id, t_fp8_1x128.fmt.lut_version), (1, 128))
        self.assertTrue(np.shares_memory(t_fp8_1x128.payload, w_fp8))
        self.assertTrue(np.shares_memory(t_fp8_1x128.scales, sc_f32_1x128))

        sc_f16_per_row = np.ones((5,), dtype=np.float16)
        t_fp8_row = ftq.wrap_fp8(w_fp8, sc_f16_per_row, block_size=(1, 0), scale_kind="fp16")
        self.assertEqual(t_fp8_row.fmt.scale_kind, ftq.FTQ_SCALE_FP16)
        self.assertEqual((t_fp8_row.fmt.lut_id, t_fp8_row.fmt.lut_version), (1, 0))

        sc_f32_tensor = np.array(0.125, dtype=np.float32)
        t_fp8_per_tensor = ftq.wrap_fp8(w_fp8, sc_f32_tensor, block_size=(0, 0))
        self.assertEqual((t_fp8_per_tensor.fmt.lut_id, t_fp8_per_tensor.fmt.lut_version), (0, 0))

        sc_mx8 = np.full((5, (130 + 31) // 32), 127, dtype=np.uint8)
        t_mx8 = ftq.wrap_mxfp8(w_fp8, sc_mx8)
        self.assertEqual(t_mx8.fmt.scale_kind, ftq.FTQ_SCALE_E8M0)
        self.assertEqual((t_mx8.fmt.lut_id, t_mx8.fmt.lut_version), (1, 32))

        with self.assertRaises(ValueError):
            ftq.wrap_fp8(w_fp8, sc_mx8, block_size=(1, 128), scale_kind="e8m0")
        with self.assertRaises(ValueError):
            ftq.wrap_fp8(w_fp8, sc_f32_1x128, block_size=(1, 16))

        # Reject non-None LUT on pass-through Tensor
        with self.assertRaisesRegex(ValueError, "lut"):
            ftq.Tensor(t_mx_u8.fmt, t_mx_u8.payload, t_mx_u8.scales, lut=np.zeros(4, dtype=np.uint8))

        # Reject with_scales() on all pass-through tensors
        for pt_t in (t_mx_u8, t_mul, t_div, t_fp8_1x128, t_fp8_row, t_mx8):
            with self.assertRaisesRegex(ValueError, "with_scales"):
                pt_t.with_scales(np.ones((pt_t.shape[0],), dtype=np.float32))

        # Relaxed 1-byte payload alignment for PT tensors
        raw_pl = np.empty(p_u8.nbytes + 8, dtype=np.uint8)
        odd_start = (1 - (raw_pl.ctypes.data % 4)) % 4
        odd_pl = raw_pl[odd_start : odd_start + p_u8.nbytes].reshape(p_u8.shape)
        odd_pl[:] = p_u8
        self.assertNotEqual(odd_pl.ctypes.data % 4, 0)
        t_odd_pt = ftq.wrap_mxfp4(odd_pl, sc_e8m0)
        self.assertTrue(np.shares_memory(t_odd_pt.payload, odd_pl))

    def test_decode_gemv_dequant_and_blob_null_lut_roundtrip(self):
        rng = np.random.default_rng(7)
        gs_bits = 0x3FC8F5C3
        gs_val = _u32_to_f32(gs_bits)

        # 1. MXFP4 covering all 16 E2M1 nibbles and E8M0 exponents {0, 1, 127, 254}
        all_bytes = np.array([((2 * i + 1) << 4) | (2 * i) for i in range(8)], dtype=np.uint8)
        p_mx = np.tile(all_bytes, (4, 4))  # [4, 32] packed -> logical [4, 64]
        sc_mx = np.array([[0, 127], [1, 127], [127, 127], [254, 127]], dtype=np.uint8)
        t_mx = ftq.wrap_mxfp4(p_mx, sc_mx)
        ref_mx = _ref_mxfp4(p_mx, sc_mx, 64)
        np.testing.assert_array_equal(t_mx.decode(), ref_mx)

        # Blob round-trip (aligned and unaligned input buffers), NULL LUT preserved
        blob_mx = t_mx.to_bytes()
        t_mx_rt = ftq.Tensor.from_buffer(blob_mx)
        self.assertIsNone(t_mx_rt.lut)
        self.assertEqual(t_mx_rt.to_bytes(), blob_mx)
        np.testing.assert_array_equal(t_mx_rt.decode(), ref_mx)

        # GEMV on finite rows (use row 2 only via slice check on finite tensor)
        sc_mx_fin = np.full((4, 2), 127, dtype=np.uint8)
        t_mx_fin = ftq.wrap_mxfp4(p_mx, sc_mx_fin)
        x64 = rng.standard_normal((64,), dtype=np.float32)
        ref_mx_fin = _ref_mxfp4(p_mx, sc_mx_fin, 64)
        np.testing.assert_allclose(t_mx_fin.gemv(x64), ref_mx_fin @ x64, rtol=1e-5, atol=1e-5)

        # Exact INT8 decode for MXFP4 with e_max in {0, 254}
        p_exact = np.full((2, 16), 0x22, dtype=np.uint8)  # +/- 1.0 -> exact on shift grid
        sc_exact = np.array([[0], [254]], dtype=np.uint8)
        t_exact = ftq.wrap_mxfp4(p_exact, sc_exact)
        q8_ex, sc8_ex = t_exact.dequant_i8()
        np.testing.assert_allclose(q8_ex.astype(np.float32) * sc8_ex[:, None], t_exact.decode(), rtol=0.0, atol=0.0)
        self.assertEqual(_f32_to_u32(float(sc8_ex[0])), 0x00040000)

        # 2. NVFP4 MUL vs DIV exact bits (0x3FC8F5C3) + wire-valid 2^-129 DIV
        p_nv = rng.integers(0, 256, size=(3, 17), dtype=np.uint8)  # logical [3, 34]
        sc_nv = rng.integers(0x10, 0x70, size=(3, 3), dtype=np.uint8)
        t_mul = ftq.wrap_nvfp4(p_nv, sc_nv, np.float32(gs_val), scale_mode="mul")
        t_div = ftq.wrap_nvfp4(p_nv, sc_nv, np.float32(gs_val), scale_mode="div")
        ref_mul = _ref_nvfp4(p_nv, sc_nv, gs_bits, is_div=False, cols=34)
        ref_div = _ref_nvfp4(p_nv, sc_nv, gs_bits, is_div=True, cols=34)
        self.assertFalse(np.array_equal(ref_mul, ref_div))
        np.testing.assert_array_equal(t_mul.decode(), ref_mul)
        np.testing.assert_array_equal(t_div.decode(), ref_div)

        for orig, ref in ((t_mul, ref_mul), (t_div, ref_div)):
            blob = orig.to_bytes()
            rt = ftq.Tensor.from_buffer(blob)
            self.assertIsNone(rt.lut)
            self.assertEqual(_f32_to_u32(rt.fmt.fine_delta), gs_bits)
            self.assertEqual(rt.fmt.lut_kind, orig.fmt.lut_kind)
            np.testing.assert_array_equal(rt.decode(), ref)

        tiny_div_bits = _f32_to_u32(2.0 ** -129)
        t_tiny = ftq.wrap_nvfp4(p_nv, sc_nv, np.float32(2.0 ** -129), scale_mode="div")
        t_tiny_rt = ftq.Tensor.from_buffer(t_tiny.to_bytes())
        self.assertIsNone(t_tiny_rt.lut)
        self.assertEqual(_f32_to_u32(t_tiny_rt.fmt.fine_delta), tiny_div_bits)

        # 3. FP8 (all 254 finite bytes, (1, 128) tail K=130) & MXFP8
        finite_bytes = np.array([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=np.uint8)
        w_fp8 = np.pad(finite_bytes, (0, 260 - finite_bytes.size), mode="wrap").reshape(2, 130)
        sc_fp8 = np.array([[0.25, 1.5], [0.5, 2.0]], dtype=np.float32)
        t_fp8 = ftq.wrap_fp8(w_fp8, sc_fp8, block_size=(1, 128))
        ref_fp8 = _ref_fp8(w_fp8, sc_fp8, block_size=(1, 128), scale_kind=ftq.FTQ_SCALE_FP32)
        np.testing.assert_array_equal(t_fp8.decode(), ref_fp8)
        x130 = rng.standard_normal((130,), dtype=np.float32)
        np.testing.assert_allclose(t_fp8.gemv(x130), ref_fp8 @ x130, rtol=1e-5, atol=1e-5)

        sc_mx8 = np.full((2, (130 + 31) // 32), 125, dtype=np.uint8)
        t_mx8 = ftq.wrap_mxfp8(w_fp8, sc_mx8)
        ref_mx8 = _ref_fp8(w_fp8, sc_mx8, block_size=(1, 32), scale_kind=ftq.FTQ_SCALE_E8M0)
        np.testing.assert_array_equal(t_mx8.decode(), ref_mx8)

        # 4. Tiny-amax (2^-149) exact bitwise INT8 decode & Layer-2 Inf rejection
        # E4M3FN bytes: 0x38=+1.0, 0xB8=-1.0, 0x4E=+7.0, 0xCE=-7.0
        w_tiny = np.array([[0x38, 0xB8, 0x4E, 0xCE]], dtype=np.uint8)
        sc_tiny = np.array([[_u32_to_f32(0x00000001)]], dtype=np.float32)  # 2^-149
        t_tiny_fp8 = ftq.wrap_fp8(w_tiny, sc_tiny, block_size=(1, 128))
        q8_t, sc8_t = t_tiny_fp8.dequant_i8()
        self.assertEqual(_f32_to_u32(float(sc8_t[0])), 0x00000001)
        np.testing.assert_array_equal(q8_t, np.array([[1, -1, 7, -7]], dtype=np.int8))

        w_inf = np.array([[0x7E, 0x00]], dtype=np.uint8)  # 448.0
        sc_inf = np.array([[_u32_to_f32(0x7F000000)]], dtype=np.float32)  # 2^127 -> Inf
        t_inf = ftq.wrap_fp8(w_inf, sc_inf, block_size=(1, 128))
        self.assertTrue(np.isinf(t_inf.decode()[0, 0]))
        with self.assertRaises(ftq.FtqError) as exc_info:
            t_inf.dequant_i8()
        self.assertEqual(exc_info.exception.code, ftq.FTQ_ERROR_UNSUPPORTED)

    def test_hybrid_safetensors_alignment_and_zero_copy(self):
        rng = np.random.default_rng(202612)
        gs_bits = 0x3FC8F5C3
        gs_val = _u32_to_f32(gs_bits)

        # Mix trellis var-rate (row_meta 8B + payload 4B + F32 scales 4B + signs 1B),
        # trellis fixed-rate (payload 4B + F16 scales 2B + custom LUT), raw F64 (8B),
        # odd-sized MXFP4 (payload 51B!), NVFP4 MUL/DIV, FP8 F32, FP8 F16, and MXFP8.
        W_tr = rng.standard_normal((17, 17), dtype=np.float32)
        t_var = ftq.encode(
            W_tr, rate_q3=32, row_rates_q3=[8, 16] * 4,
            hadamard=True, scale_kind=ftq.FTQ_SCALE_FP32, quality=ftq.FTQ_QUALITY_FAST,
        )
        t_fix = ftq.encode(
            W_tr, rate_q3=24, hadamard=False, scale_kind=ftq.FTQ_SCALE_FP16,
            fit_custom_lut=True, quality=ftq.FTQ_QUALITY_FAST,
        )
        raw_f64 = rng.standard_normal((3, 5)).astype(np.float64)

        p_mx = rng.integers(0, 256, size=(3, 17), dtype=np.uint8)  # 51 B odd!
        sc_mx = rng.integers(120, 134, size=(3, 2), dtype=np.uint8)
        t_mx = ftq.wrap_mxfp4(p_mx, sc_mx)

        p_nv = rng.integers(0, 256, size=(3, 17), dtype=np.uint8)
        sc_nv = rng.integers(0x08, 0x70, size=(3, 3), dtype=np.uint8)
        t_mul = ftq.wrap_nvfp4(p_nv, sc_nv, np.float32(gs_val), scale_mode="mul")
        t_div = ftq.wrap_nvfp4(p_nv, sc_nv, np.float32(gs_val), scale_mode="div")

        w_fp8 = rng.integers(0, 0x7E, size=(5, 130), dtype=np.uint8)
        sc_fp8_f32 = rng.uniform(0.1, 2.0, size=(5, 2)).astype(np.float32)
        t_fp8_f32 = ftq.wrap_fp8(w_fp8, sc_fp8_f32, block_size=(1, 128))

        sc_fp8_f16 = rng.uniform(0.1, 2.0, size=(5, 1)).astype(np.float16)
        t_fp8_f16 = ftq.wrap_fp8(w_fp8, sc_fp8_f16, block_size=(1, 0), scale_kind="fp16")

        sc_mx8 = rng.integers(120, 134, size=(5, 5), dtype=np.uint8)
        t_mx8 = ftq.wrap_mxfp8(w_fp8, sc_mx8)

        with tempfile.TemporaryDirectory() as td:
            p_hyb = Path(td) / "hybrid.safetensors"
            sw = ftq.SafetensorsWriter()
            # Intentionally insert 1B PT tensor BEFORE 8B/4B/2B tensors to prove writer sorts by required alignment!
            sw.add_tensor("pt.mxfp4", t_mx)
            sw.add_tensor("pt.nvfp4_mul", t_mul)
            sw.add_tensor("pt.nvfp4_div", t_div)
            sw.add_tensor("pt.fp8_f32", t_fp8_f32)
            sw.add_tensor("pt.fp8_f16", t_fp8_f16)
            sw.add_tensor("pt.mxfp8", t_mx8)
            sw.add_tensor("trellis.var", t_var)
            sw.add_tensor("trellis.fix", t_fix)
            sw.add_raw_tensor("aux.f64", raw_f64)
            sw.write(p_hyb)

            raw_bytes = p_hyb.read_bytes()
            hdr_len = struct.unpack("<Q", raw_bytes[:8])[0]
            self.assertEqual((8 + hdr_len) % 16, 0)
            hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))

            # Verify emitted dtypes & shapes
            self.assertEqual(hdr["pt.mxfp4.ftq.payload"]["dtype"], "U8")
            self.assertEqual(hdr["pt.mxfp4.ftq.payload"]["shape"], [3, 17])
            self.assertEqual(hdr["pt.mxfp4.ftq.scales"]["dtype"], "U8")
            self.assertEqual(hdr["pt.mxfp4.ftq.scales"]["shape"], [3, 2])
            self.assertEqual(hdr["pt.nvfp4_mul.ftq.scales"]["dtype"], "F8_E4M3")
            self.assertEqual(hdr["pt.fp8_f32.ftq.payload"]["dtype"], "F8_E4M3")
            self.assertEqual(hdr["pt.mxfp8.ftq.scales"]["dtype"], "U8")

            # Verify alignment-descending order: 8B -> 4B -> 2B -> 1B
            def _off(k: str) -> int:
                return int(hdr[k]["data_offsets"][0])

            self.assertEqual(_off("trellis.var.ftq.row_meta") % 8, 0)
            self.assertEqual(_off("aux.f64") % 8, 0)
            self.assertEqual(_off("trellis.var.ftq.payload") % 4, 0)
            self.assertEqual(_off("trellis.fix.ftq.payload") % 4, 0)
            self.assertEqual(_off("trellis.var.ftq.scales") % 4, 0)
            self.assertEqual(_off("pt.fp8_f32.ftq.scales") % 4, 0)
            self.assertEqual(_off("trellis.fix.ftq.scales") % 2, 0)
            self.assertEqual(_off("pt.fp8_f16.ftq.scales") % 2, 0)
            self.assertLess(_off("trellis.var.ftq.row_meta"), _off("trellis.var.ftq.payload"))
            self.assertLess(_off("aux.f64"), _off("trellis.var.ftq.payload"))
            self.assertLess(_off("trellis.var.ftq.payload"), _off("trellis.fix.ftq.scales"))
            self.assertLess(_off("trellis.fix.ftq.scales"), _off("pt.mxfp4.ftq.payload"))

            # Zero-copy round-trip for ALL tensors in the hybrid archive
            with ftq.open_reader(p_hyb) as r:
                for key, orig in (
                    ("trellis.var", t_var),
                    ("trellis.fix", t_fix),
                    ("pt.mxfp4", t_mx),
                    ("pt.nvfp4_mul", t_mul),
                    ("pt.nvfp4_div", t_div),
                    ("pt.fp8_f32", t_fp8_f32),
                    ("pt.fp8_f16", t_fp8_f16),
                    ("pt.mxfp8", t_mx8),
                ):
                    got = r.get_tensor(key, zero_copy=True)
                    self.assertTrue(np.shares_memory(got.payload, r._view), f"{key} payload copied")
                    self.assertTrue(np.shares_memory(got.scales, r._view), f"{key} scales copied")
                    if key.startswith("pt."):
                        self.assertIsNone(got.lut)
                    np.testing.assert_array_equal(got.decode(), orig.decode())
                    self.assertEqual(_f32_to_u32(got.fmt.fine_delta), _f32_to_u32(orig.fmt.fine_delta))
                    del got
                np.testing.assert_array_equal(r.get_raw_tensor("aux.f64"), raw_f64)
            gc.collect()

            # Upstream F8_E8M0 & I8 dtypes inside FtqReader bundle + odd-offset PT zero-copy + misaligned trellis rejection
            p_e8m0 = Path(td) / "upstream_dtypes.safetensors"
            manifest = {
                "mx": {
                    "format_version": 1,
                    "logical_shape": [3, 34],
                    "flags": ftq.FTQ_FLAG_PASSTHROUGH,
                    "rate_q3": 32,
                    "scale_kind": ftq.FTQ_SCALE_E8M0,
                    "lut_kind": ftq.FTQ_PT_E2M1_MXFP4,
                    "lut_id": 1,
                    "lut_version": 32,
                    "fine_delta_bits": 0,
                    "components": {"payload": "mx.w", "scales": "mx.s"},
                },
                "tr": {
                    "format_version": 1,
                    "logical_shape": [17, 17],
                    "flags": int(t_fix.fmt.flags),
                    "rate_q3": int(t_fix.fmt.rate_q3),
                    "scale_kind": int(t_fix.fmt.scale_kind),
                    "lut_kind": int(t_fix.fmt.lut_kind),
                    "lut_id": int(t_fix.fmt.lut_id),
                    "lut_version": int(t_fix.fmt.lut_version),
                    "fine_delta_bits": _f32_to_u32(t_fix.fmt.fine_delta),
                    "components": {
                        "payload": "tr.p",
                        "scales": "tr.s",
                        "lut": "tr.l",
                    },
                },
            }
            # Put 1-byte pad tensor first so mx.w and tr.p start at odd offset (1 mod 4)!
            _write_raw_safetensors(
                p_e8m0,
                {
                    "pad1": ("U8", [1], b"\x00"),
                    "mx.w": ("I8", [3, 17], p_mx.tobytes()),
                    "mx.s": ("F8_E8M0", [3, 2], sc_mx.tobytes()),
                    "tr.p": ("U8", [t_fix.payload.nbytes], t_fix.payload.tobytes()),
                    "tr.s": ("F16", [32], t_fix.scales.tobytes()),
                    "tr.l": (
                        "I8" if t_fix.fmt.lut_kind in (ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_INT8_512) else "F16",
                        [1024 if t_fix.fmt.lut_kind in (ftq.FTQ_LUT_INT8_1024, ftq.FTQ_LUT_FP16_1024) else 512, 2],
                        t_fix.lut.tobytes(),
                    ),
                },
                metadata={"ftq.schema": "1", "ftq.manifest": json.dumps(manifest)},
            )
            with ftq.open_reader(p_e8m0) as r:
                # PT payload at odd offset still zero-copy!
                mx_got = r.get_tensor("mx", zero_copy=True)
                self.assertIsNone(mx_got.lut)
                self.assertTrue(np.shares_memory(mx_got.payload, r._view))
                self.assertTrue(np.shares_memory(mx_got.scales, r._view))
                np.testing.assert_array_equal(mx_got.decode(), t_mx.decode())
                del mx_got

                # Misaligned trellis payload MUST raise with zero_copy=True, and copy with zero_copy=False!
                with self.assertRaisesRegex(ValueError, "zero_copy=True"):
                    r.get_tensor("tr", zero_copy=True)
                tr_copy = r.get_tensor("tr", zero_copy=False)
                self.assertFalse(np.shares_memory(tr_copy.payload, r._view))
                np.testing.assert_array_equal(tr_copy.decode(), t_fix.decode())
                del tr_copy
            gc.collect()

    def test_open_safetensors_raw_adapter(self):
        rng = np.random.default_rng(999)
        p_mx = rng.integers(0, 256, size=(2, 16), dtype=np.uint8)
        sc_e8m0 = rng.integers(124, 130, size=(2, 1), dtype=np.uint8)
        w_fp8 = rng.integers(0, 0x7E, size=(2, 32), dtype=np.uint8)
        sc_nv = rng.integers(0x10, 0x60, size=(2, 2), dtype=np.uint8)
        gs_bits = 0x3FC8F5C3
        gs_f32 = np.array(_u32_to_f32(gs_bits), dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            p_raw = Path(td) / "hf_shard.safetensors"
            # No __metadata__ / no ftq.manifest at all! Place F32 at offset 0 (aligned) before 1B tensors.
            _write_raw_safetensors(
                p_raw,
                {
                    "model.layers.0.nv.weight_global_scale": ("F32", [], gs_f32.tobytes()),
                    "model.layers.0.mx.weight": ("I8", [2, 16], p_mx.tobytes()),
                    "model.layers.0.mx.weight_scale_inv": ("F8_E8M0", [2, 1], sc_e8m0.tobytes()),
                    "model.layers.0.nv.weight": ("U8", [2, 16], p_mx.tobytes()),
                    "model.layers.0.nv.weight_scale": ("F8_E4M3", [2, 2], sc_nv.tobytes()),
                    "model.layers.0.fp8.weight": ("F8_E4M3", [2, 32], w_fp8.tobytes()),
                    "model.layers.0.fp8.scale": ("F8_E8M0", [2, 1], sc_e8m0.tobytes()),
                },
            )
            # FtqReader must reject raw shards lacking ftq.manifest
            with self.assertRaises(ValueError):
                ftq.open_reader(p_raw)

            with ftq.open_safetensors_raw(p_raw) as r:
                self.assertEqual(len(r), 7)
                self.assertEqual(r.get_dtype("model.layers.0.mx.weight"), "I8")
                self.assertEqual(r.get_dtype("model.layers.0.mx.weight_scale_inv"), "F8_E8M0")
                self.assertEqual(r.get_dtype("model.layers.0.nv.weight_scale"), "F8_E4M3")
                self.assertEqual(r.get_shape("model.layers.0.nv.weight_global_scale"), [])

                mw = r.get_tensor("model.layers.0.mx.weight")
                ms = r.get_tensor("model.layers.0.mx.weight_scale_inv")
                nw = r.get_tensor("model.layers.0.nv.weight")
                ns = r.get_tensor("model.layers.0.nv.weight_scale")
                ng = r.get_tensor("model.layers.0.nv.weight_global_scale")
                fw = r.get_tensor("model.layers.0.fp8.weight")
                fs = r.get_tensor("model.layers.0.fp8.scale")

                self.assertEqual(mw.dtype, np.int8)
                self.assertEqual(ms.dtype, np.uint8)
                self.assertEqual(ns.dtype, np.uint8)
                self.assertEqual(ng.dtype, np.float32)
                self.assertEqual(fw.dtype, np.uint8)
                self.assertTrue(np.shares_memory(mw, r._view))
                self.assertTrue(np.shares_memory(ms, r._view))
                self.assertTrue(np.shares_memory(fw, r._view))

                t_mx = ftq.wrap_mxfp4(mw, ms)
                t_nv = ftq.wrap_nvfp4(nw, ns, ng, scale_mode="div")
                t_mx8 = ftq.wrap_mxfp8(fw, fs)

            # Wrapped tensors remain readable and valid after context exit (mmap deferred close)
            np.testing.assert_array_equal(t_mx.decode(), _ref_mxfp4(p_mx, sc_e8m0, 32))
            np.testing.assert_array_equal(
                t_nv.decode(), _ref_nvfp4(p_mx, sc_nv, gs_bits, is_div=True, cols=32)
            )
            np.testing.assert_array_equal(
                t_mx8.decode(), _ref_fp8(w_fp8, sc_e8m0, block_size=(1, 32), scale_kind=ftq.FTQ_SCALE_E8M0)
            )
            del t_mx, t_nv, t_mx8, mw, ms, nw, ns, ng, fw, fs
            gc.collect()

            # Misaligned F32 in raw shard rejected when zero_copy=True, succeeds when zero_copy=False
            p_mis = Path(td) / "misaligned_raw.safetensors"
            _write_raw_safetensors(
                p_mis,
                {
                    "pad1": ("U8", [1], b"\x00"),
                    "f32": ("F32", [1], gs_f32.tobytes()),
                },
            )
            with ftq.open_safetensors_raw(p_mis) as r_mis:
                with self.assertRaisesRegex(ValueError, "zero_copy=True"):
                    r_mis.get_tensor("f32", zero_copy=True)
                got_f32 = r_mis.get_tensor("f32", zero_copy=False)
                self.assertFalse(got_f32.flags.writeable)
                self.assertEqual(_f32_to_u32(float(got_f32[0])), gs_bits)

    def test_round2_scale_validation_raw_dtypes_and_row_tile_alignment(self):
        # 1. Invalid PT scales rejected at wrap time AND after post-wrap mutation before write (Codex M8)
        w_mx = np.zeros((1, 16), dtype=np.uint8)
        s_bad_e8m0 = np.array([[255]], dtype=np.uint8)
        with self.assertRaises(ftq.FtqError) as ctx_err:
            ftq.wrap_mxfp4(w_mx, s_bad_e8m0)
        self.assertEqual(ctx_err.exception.code, ftq.FTQ_ERROR_CORRUPT)

        s_bad_nv = np.array([[0x7F, 0x00]], dtype=np.uint8)
        with self.assertRaises(ftq.FtqError) as ctx_err:
            ftq.wrap_nvfp4(w_mx, s_bad_nv, 1.0, scale_mode="mul")
        self.assertEqual(ctx_err.exception.code, ftq.FTQ_ERROR_CORRUPT)

        s_bad_fp8 = np.array([[float("nan")]], dtype=np.float32)
        with self.assertRaises(ftq.FtqError) as ctx_err:
            ftq.wrap_fp8(np.zeros((1, 16), dtype=np.uint8), s_bad_fp8, block_size=(1, 128))
        self.assertEqual(ctx_err.exception.code, ftq.FTQ_ERROR_CORRUPT)

        # Post-wrap zero-copy mutation must be rejected by both add_tensor() and write()
        s_ok = np.array([[127]], dtype=np.uint8)
        t_mut = ftq.wrap_mxfp4(w_mx, s_ok)
        s_ok[0, 0] = 255
        with self.assertRaises(ftq.FtqError) as ctx_err:
            ftq.SafetensorsWriter().add_tensor("mx_mut", t_mut)
        self.assertEqual(ctx_err.exception.code, ftq.FTQ_ERROR_CORRUPT)

        s_ok[0, 0] = 127
        sw_mut = ftq.SafetensorsWriter()
        sw_mut.add_tensor("mx_mut", t_mut)
        s_ok[0, 0] = 255
        with tempfile.TemporaryDirectory() as td:
            p_mut = Path(td) / "mut.safetensors"
            with self.assertRaises(ftq.FtqError) as ctx_err:
                sw_mut.write(p_mut)
            self.assertEqual(ctx_err.exception.code, ftq.FTQ_ERROR_CORRUPT)
            self.assertFalse(p_mut.exists())

            # 2. RawSafetensorsReader supports BOOL and F8_E5M2 dtypes (Codex L2 / Carbon L1)
            bool_raw = np.array([True, False, True], dtype=np.bool_)
            e5m2_raw = np.array([0x00, 0x3C, 0x7C], dtype=np.uint8)
            p_dtypes = Path(td) / "bool_e5m2.safetensors"
            _write_raw_safetensors(
                p_dtypes,
                {
                    "flag": ("BOOL", [3], bool_raw.tobytes()),
                    "fp8_e5m2": ("F8_E5M2", [3], e5m2_raw.tobytes()),
                },
            )
            with ftq.open_safetensors_raw(p_dtypes) as r_dt:
                got_bool = r_dt.get_tensor("flag")
                got_e5m2 = r_dt.get_tensor("fp8_e5m2")
                self.assertEqual(got_bool.dtype, np.dtype("?"))
                self.assertEqual(got_e5m2.dtype, np.dtype("<u1"))
                self.assertFalse(got_bool.flags.writeable)
                self.assertFalse(got_e5m2.flags.writeable)
                np.testing.assert_array_equal(got_bool, bool_raw)
                np.testing.assert_array_equal(got_e5m2, e5m2_raw)
                del got_bool, got_e5m2

            # 3. Multiple odd-length (2 mod 4) ROW_TILE payloads remain 4B-aligned using 2B F16 spacers
            rng = np.random.default_rng(4242)
            w_row = rng.standard_normal((1, 128), dtype=np.float32)
            t_rt0 = ftq.encode(w_row, rate_q3=9, row_tile=True, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
            t_rt1 = ftq.encode(w_row, rate_q3=9, row_tile=True, hadamard=False, quality=ftq.FTQ_QUALITY_FAST)
            self.assertEqual(t_rt0.payload.nbytes % 4, 2)
            self.assertEqual(t_rt1.payload.nbytes % 4, 2)
            p_rt = Path(td) / "row_tile_odd_pair.safetensors"
            sw_rt = ftq.SafetensorsWriter()
            sw_rt.add_tensor("rt0", t_rt0)
            sw_rt.add_tensor("rt1", t_rt1)
            sw_rt.add_raw_tensor("aux.f32", np.array([1.0, 2.0], dtype=np.float32))
            sw_rt.add_raw_tensor("aux.f64", np.array([3.0], dtype=np.float64))
            sw_rt.write(p_rt)

            raw_rt = p_rt.read_bytes()
            hdr_len = struct.unpack("<Q", raw_rt[:8])[0]
            hdr_rt = json.loads(raw_rt[8 : 8 + hdr_len].decode("utf-8"))
            self.assertEqual(hdr_rt["aux.f64"]["data_offsets"][0] % 8, 0)
            self.assertEqual(hdr_rt["aux.f32"]["data_offsets"][0] % 4, 0)
            self.assertEqual(hdr_rt["rt0.ftq.payload"]["data_offsets"][0] % 4, 0)
            self.assertEqual(hdr_rt["rt1.ftq.payload"]["data_offsets"][0] % 4, 0)
            self.assertEqual(hdr_rt["rt0.ftq.scales"]["data_offsets"][0] % 2, 0)
            self.assertEqual(hdr_rt["rt1.ftq.scales"]["data_offsets"][0] % 2, 0)

            with ftq.open_reader(p_rt) as r_rt:
                for key, orig in (("rt0", t_rt0), ("rt1", t_rt1)):
                    got = r_rt.get_tensor(key, zero_copy=True)
                    self.assertTrue(np.shares_memory(got.payload, r_rt._view))
                    self.assertTrue(np.shares_memory(got.scales, r_rt._view))
                    np.testing.assert_array_equal(got.decode(), orig.decode())
                    del got
            gc.collect()

    def test_row_tile_fp32_odd_pair_inserts_align_pad(self):
        # Two 1x128 rate_q3=9 ROW_TILE tensors with FP32 scales have 18B payloads (2 mod 4)
        # and no natural 1B/2B spacers; writer must emit explicit __ftq_align_pad_<n>__.
        rng = np.random.default_rng(7373)
        w_row = rng.standard_normal((1, 128), dtype=np.float32)
        t0 = ftq.encode(
            w_row, rate_q3=9, row_tile=True, hadamard=False,
            scale_kind=ftq.FTQ_SCALE_FP32, quality=ftq.FTQ_QUALITY_FAST,
        )
        t1 = ftq.encode(
            w_row * 0.5, rate_q3=9, row_tile=True, hadamard=False,
            scale_kind=ftq.FTQ_SCALE_FP32, quality=ftq.FTQ_QUALITY_FAST,
        )
        self.assertEqual(t0.payload.nbytes % 4, 2)
        self.assertEqual(t1.payload.nbytes % 4, 2)
        self.assertEqual(t0.scales.nbytes % 4, 0)
        self.assertEqual(t1.scales.nbytes % 4, 0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "row_tile_fp32_odd_pair.safetensors"
            sw = ftq.SafetensorsWriter()
            sw.add_tensor("rt0", t0)
            sw.add_tensor("rt1", t1)
            sw.write(p)

            raw = p.read_bytes()
            hdr_len = struct.unpack("<Q", raw[:8])[0]
            hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
            self.assertIn("__ftq_align_pad_0__", hdr)
            self.assertEqual(hdr["__ftq_align_pad_0__"]["dtype"], "U8")
            self.assertEqual(hdr["__ftq_align_pad_0__"]["shape"], [2])
            self.assertEqual(hdr["rt0.ftq.payload"]["data_offsets"][0] % 4, 0)
            self.assertEqual(hdr["rt1.ftq.payload"]["data_offsets"][0] % 4, 0)
            self.assertEqual(hdr["rt0.ftq.scales"]["data_offsets"][0] % 4, 0)
            self.assertEqual(hdr["rt1.ftq.scales"]["data_offsets"][0] % 4, 0)

            with ftq.open_reader(p) as r:
                self.assertEqual(sorted(r.keys()), ["rt0", "rt1"])
                self.assertFalse(any(k.startswith("__ftq_align_pad_") for k in r.raw_tensor_names))
                for key, orig in (("rt0", t0), ("rt1", t1)):
                    got = r.get_tensor(key, zero_copy=True)
                    self.assertTrue(np.shares_memory(got.payload, r._view))
                    self.assertTrue(np.shares_memory(got.scales, r._view))
                    np.testing.assert_array_equal(got.decode(), orig.decode())
                    del got
            gc.collect()

    def test_exec_mode_contract_constants_and_cpu_dispatch(self):
        self.assertEqual(ftq.FTQ_EXEC_MODE_SHIFT, 4)
        self.assertEqual(ftq.FTQ_EXEC_MODE_MASK, 3 << 4)
        self.assertEqual(ftq.FTQ_EXEC_AUTO, 0)
        self.assertEqual(ftq.FTQ_EXEC_DECODE, 1 << 4)
        self.assertEqual(ftq.FTQ_EXEC_PREFILL, 2 << 4)

        lib = ftq._lib()
        rng = np.random.default_rng(20261223)
        w_np = rng.standard_normal((32, 64), dtype=np.float32) * 0.3
        t_tr = ftq.encode(w_np, bpw=3.0, quality=ftq.FTQ_QUALITY_FAST)
        t_mx = ftq.wrap_mxfp4(
            np.full((32, 32), 0x23, dtype=np.uint8),
            np.full((32, 2), 127, dtype=np.uint8),
        )
        x16 = np.ascontiguousarray(rng.standard_normal((16, 64), dtype=np.float32))

        ctx_ptr = ftq._default_cpu_ctx()
        cmd = ftq.FtqCmd.cpu(None)

        for t in (t_tr, t_mx):
            tv, _pinned = t._snapshot_and_validate()
            bdesc = ftq.FtqWeightBindDesc(
                struct_size=ctypes.sizeof(ftq.FtqWeightBindDesc),
                flags=ftq.FTQ_BIND_FROM_HOST_TENSOR,
                host_tensor=ctypes.pointer(tv),
            )
            w_ptr = ctypes.c_void_p()
            ftq._check(lib.ftq_weight_bind(ctx_ptr, ctypes.byref(bdesc), ctypes.byref(w_ptr)))
            try:
                lop = ftq.FtqLinearOp()
                lop.struct_size = ctypes.sizeof(ftq.FtqLinearOp)
                lop.batch = 4
                lop.x_dtype = ftq.FTQ_DTYPE_F32
                lop.y_dtype = ftq.FTQ_DTYPE_F32
                y4 = np.zeros((4, 32), dtype=np.float32)
                lop.x = ftq.FtqBuf(x16.ctypes.data, 0, 4 * 64 * 4)
                lop.y = ftq.FtqBuf(y4.ctypes.data, 0, y4.nbytes)

                chk = ftq.FtqOpCheckArg()
                chk.struct_size = ctypes.sizeof(ftq.FtqOpCheckArg)
                chk.op_kind = ftq.FTQ_OP_LINEAR
                chk.weight = w_ptr
                chk.op_desc = ctypes.cast(ctypes.byref(lop), ctypes.c_void_p)
                req = ftq.FtqOpRequirements()
                req.struct_size = ctypes.sizeof(ftq.FtqOpRequirements)

                # Reserved mode 3 << 4 -> FTQ_ERROR_UNSUPPORTED
                lop.prec_flags = ftq.FTQ_EXEC_MODE_MASK
                self.assertEqual(lib.ftq_op_check(ctx_ptr, ctypes.byref(chk), ctypes.byref(req)), ftq.FTQ_OK)
                self.assertEqual(req.supported, 0)
                self.assertEqual(req.reject_reason, ftq.FTQ_ERROR_UNSUPPORTED)
                self.assertEqual(
                    lib.ftq_linear(ctx_ptr, ctypes.byref(cmd), w_ptr, ctypes.byref(lop)),
                    ftq.FTQ_ERROR_UNSUPPORTED,
                )

                # Contradictory FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8 -> INVALID_ARG
                lop.prec_flags = ftq.FTQ_EXEC_DECODE | ftq.FTQ_PREC_STRICT_I8 | ftq.FTQ_PREC_ALLOW_W8A8
                self.assertEqual(lib.ftq_op_check(ctx_ptr, ctypes.byref(chk), ctypes.byref(req)), ftq.FTQ_OK)
                self.assertEqual(req.supported, 0)
                self.assertEqual(req.reject_reason, ftq.FTQ_ERROR_INVALID_ARG)
                self.assertEqual(
                    lib.ftq_linear(ctx_ptr, ctypes.byref(cmd), w_ptr, ctypes.byref(lop)),
                    ftq.FTQ_ERROR_INVALID_ARG,
                )

                # Valid FTQ_EXEC_DECODE -> 0-ULP bit-exact across M=1 vs M=2,5,8,16
                lop.prec_flags = ftq.FTQ_EXEC_DECODE | ftq.FTQ_PREC_ALLOW_FP16 | ftq.FTQ_PREC_ALLOW_W8A8
                self.assertEqual(lib.ftq_op_check(ctx_ptr, ctypes.byref(chk), ctypes.byref(req)), ftq.FTQ_OK)
                self.assertEqual(req.supported, 1)

                y_ref = np.zeros((16, 32), dtype=np.float32)
                for m in range(16):
                    lop.batch = 1
                    lop.x = ftq.FtqBuf(x16[m].ctypes.data, 0, 64 * 4)
                    lop.y = ftq.FtqBuf(y_ref[m].ctypes.data, 0, 32 * 4)
                    self.assertEqual(
                        lib.ftq_linear(ctx_ptr, ctypes.byref(cmd), w_ptr, ctypes.byref(lop)),
                        ftq.FTQ_OK,
                    )
                for M in (2, 5, 8, 16):
                    yb = np.full((M, 32), -7.0, dtype=np.float32)
                    lop.batch = M
                    lop.x = ftq.FtqBuf(x16.ctypes.data, 0, M * 64 * 4)
                    lop.y = ftq.FtqBuf(yb.ctypes.data, 0, yb.nbytes)
                    self.assertEqual(
                        lib.ftq_linear(ctx_ptr, ctypes.byref(cmd), w_ptr, ctypes.byref(lop)),
                        ftq.FTQ_OK,
                    )
                    np.testing.assert_array_equal(yb.view(np.uint32), y_ref[:M].view(np.uint32))
            finally:
                lib.ftq_weight_destroy(w_ptr)


if __name__ == "__main__":
    unittest.main()
