// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

//! Safe, zero-copy Rust wrapper over `libftq` (Flexible Trellis Quantization v1.0).

use core::ffi::{c_void, CStr};
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr;
pub use ftq_sys as sys;
use std::borrow::Cow;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub code: i32,
    pub message: Cow<'static, str>,
}

#[allow(non_upper_case_globals)]
impl Error {
    pub const InvalidArg: Self = Self { code: -1, message: Cow::Borrowed("invalid argument") };
    pub const AbiMismatch: Self = Self { code: -2, message: Cow::Borrowed("ABI version mismatch") };
    pub const BadShape: Self = Self { code: -4, message: Cow::Borrowed("invalid tensor shape") };
    pub const BadAlignment: Self = Self { code: -6, message: Cow::Borrowed("buffer alignment error") };
}

fn ensure_abi() -> Result<(), Error> {
    let runtime_abi = unsafe { sys::ftq_abi_version() };
    if runtime_abi != sys::FTQ_ABI_VERSION {
        return Err(Error::AbiMismatch);
    }
    Ok(())
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ftq error ({}): {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

fn check(code: sys::ftq_status) -> Result<(), Error> {
    if code == sys::FTQ_OK {
        Ok(())
    } else {
        let msg = unsafe {
            let p = sys::ftq_strerror(code);
            if p.is_null() {
                "unknown error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(Error { code, message: msg.into() })
    }
}

pub fn version() -> String {
    unsafe { CStr::from_ptr(sys::ftq_version_string()).to_string_lossy().into_owned() }
}

pub fn cpu_features() -> u32 {
    unsafe { sys::ftq_cpu_features() }
}

pub fn rate_info(rate_q3: u16) -> Result<sys::ftq_rate_spec, Error> {
    ensure_abi()?;
    let mut spec = sys::ftq_rate_spec::default();
    check(unsafe { sys::ftq_rate_info(rate_q3, &mut spec) })?;
    Ok(spec)
}

pub const FTQ_LUT_DEFAULT: u8 = 0xFF;
pub const FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3: u16 = 44;

pub fn default_lut_kind(rate_q3: u16) -> u8 {
    if rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 {
        sys::FTQ_LUT_FP16_1024 as u8
    } else {
        sys::FTQ_LUT_INT8_1024 as u8
    }
}

#[derive(Clone, Debug)]
pub struct EncodeOptions {
    pub rate_q3: u16,
    pub rot_in: bool,
    pub rot_out: bool,
    pub lut_kind: u8,
    pub scale_kind: u8,
    pub quality: u32,
    pub fit_custom_lut: bool,
    pub refine_iters: u32,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            rate_q3: 32, // 4.000 bpw
            rot_in: true,
            rot_out: true,
            lut_kind: FTQ_LUT_DEFAULT,
            scale_kind: sys::FTQ_SCALE_FP16,
            quality: sys::FTQ_QUALITY_EXACT,
            fit_custom_lut: false,
            refine_iters: 2,
        }
    }
}

/// Owned FTQ quantized tensor backed by aligned Rust vectors.
///
/// ```compile_fail
/// fn replace_lut(t: &mut ftq::OwnedTensor) {
///     t.fmt.lut_kind = ftq::sys::FTQ_LUT_INT8_1024;
/// }
/// ```
pub struct OwnedTensor {
    fmt: sys::ftq_format,
    payload: Vec<u32>, // 4-byte aligned backing storage
    payload_bytes: u64,
    scales: Vec<u32>,
    scales_bytes: u64,
    lut: Option<Vec<u32>>,
    signs_in: Vec<u8>,
    signs_out: Vec<u8>,
    row_meta: Vec<sys::ftq_row_meta>,
}

/// Borrowed zero-copy view of an FTQ tensor (e.g., parsed directly from a `.ftq` mmap/slice).
pub struct TensorView<'a> {
    raw: sys::ftq_tensor,
    _marker: PhantomData<&'a [u8]>,
}

impl OwnedTensor {
    pub fn fmt(&self) -> &sys::ftq_format {
        &self.fmt
    }

    pub fn rows(&self) -> u32 {
        self.fmt.rows
    }

    pub fn cols(&self) -> u32 {
        self.fmt.cols
    }

    pub fn rate_q3(&self) -> u16 {
        self.fmt.rate_q3
    }

    /// Import a blob from any byte address. The returned tensor owns its sections.
    pub fn from_blob_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut aligned;
        let input = if bytes.as_ptr() as usize % 8 == 0 {
            bytes
        } else {
            aligned = vec![0u64; bytes.len().div_ceil(8)];
            // The allocation has at least bytes.len() initialized bytes.
            let dst = unsafe {
                core::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast(), bytes.len())
            };
            dst.copy_from_slice(bytes);
            dst
        };
        let view = TensorView::from_blob_bytes(input)?;
        let raw = &view.raw;
        let mut sizes = sys::ftq_buffer_sizes::default();
        let mut fmt = raw.fmt;
        if fmt.flags & sys::FTQ_F_VAR_RATE != 0 {
            // Only the non-payload section sizes are needed here.
            fmt.rate_q3 = sys::FTQ_RATE_Q3_MIN;
        }
        check(unsafe { sys::ftq_encode_sizes(&fmt, ptr::null(), &mut sizes) })?;

        // blob_read validated all section extents. Copy the exact byte count,
        // including when a scale section ends within its last storage word.
        let words = |src: *const u8, len: u64| {
            let mut dst = vec![0u32; (len as usize).div_ceil(4)];
            unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr().cast(), len as usize) };
            dst
        };
        let signs = |src: *const u8, len: u64| {
            if src.is_null() { Vec::new() }
            else { unsafe { core::slice::from_raw_parts(src, len as usize) }.to_vec() }
        };
        Ok(Self {
            fmt: raw.fmt,
            payload: words(raw.payload, raw.payload_bytes),
            payload_bytes: raw.payload_bytes,
            scales: words(raw.scales.cast(), raw.scales_bytes),
            scales_bytes: raw.scales_bytes,
            lut: (raw.fmt.flags & sys::FTQ_F_CUSTOM_LUT != 0)
                .then(|| words(raw.lut.cast(), sizes.lut_bytes)),
            signs_in: signs(raw.signs_in, sizes.signs_in_bytes),
            signs_out: signs(raw.signs_out, sizes.signs_out_bytes),
            row_meta: if raw.row_meta.is_null() {
                Vec::new()
            } else {
                unsafe { core::slice::from_raw_parts(raw.row_meta, sizes.row_meta_entries as usize) }.to_vec()
            },
        })
    }

    pub fn as_view(&self) -> TensorView<'_> {
        let raw = sys::ftq_tensor {
            fmt: self.fmt,
            payload: self.payload.as_ptr() as *const u8,
            payload_bytes: self.payload_bytes,
            scales: self.scales.as_ptr() as *const c_void,
            scales_bytes: self.scales_bytes,
            lut: self.lut.as_ref().map_or_else(
                || unsafe {
                    sys::ftq_builtin_lut_resolve(
                        self.fmt.lut_kind,
                        self.fmt.lut_id,
                        self.fmt.lut_version,
                    )
                },
                |v| v.as_ptr() as *const c_void,
            ),
            signs_in: if self.signs_in.is_empty() {
                ptr::null()
            } else {
                self.signs_in.as_ptr()
            },
            signs_out: if self.signs_out.is_empty() {
                ptr::null()
            } else {
                self.signs_out.as_ptr()
            },
            row_meta: if self.row_meta.is_empty() {
                ptr::null()
            } else {
                self.row_meta.as_ptr()
            },
        };
        TensorView {
            raw,
            _marker: PhantomData,
        }
    }

    pub fn encode_f32(
        weights: &[f32],
        rows: u32,
        cols: u32,
        opts: &EncodeOptions,
        tile_row_rates_q3: Option<&[u16]>,
    ) -> Result<Self, Error> {
        ensure_abi()?;
        let elems = (rows as usize)
            .checked_mul(cols as usize)
            .ok_or(Error::BadShape)?;
        if weights.len() < elems {
            return Err(Error {
                code: -1,
                message: "weights slice smaller than rows * cols".into(),
            });
        }
        let mut fmt = sys::ftq_format::default();
        unsafe { sys::ftq_format_init(&mut fmt, rows, cols, opts.rate_q3) };
        if opts.rot_in {
            fmt.flags |= sys::FTQ_F_ROT_IN_128;
        }
        if opts.rot_out {
            fmt.flags |= sys::FTQ_F_ROT_OUT_128;
        }
        if tile_row_rates_q3.is_some() {
            fmt.flags |= sys::FTQ_F_VAR_RATE;
        }
        if opts.fit_custom_lut {
            fmt.flags |= sys::FTQ_F_CUSTOM_LUT;
            fmt.lut_id = sys::FTQ_LUT_ID_CUSTOM;
            fmt.lut_version = sys::FTQ_LUT_VER_CUSTOM;
        }
        fmt.lut_kind = if opts.lut_kind == FTQ_LUT_DEFAULT {
            default_lut_kind(opts.rate_q3)
        } else {
            opts.lut_kind
        };
        fmt.scale_kind = opts.scale_kind;

        let mut eopts = MaybeUninit::<sys::ftq_encode_opts>::uninit();
        unsafe { sys::ftq_encode_opts_init(eopts.as_mut_ptr()) };
        let mut eopts = unsafe { eopts.assume_init() };
        eopts.quality = opts.quality;
        eopts.fit_custom_lut = u32::from(opts.fit_custom_lut);
        eopts.refine_iters = opts.refine_iters;
        if let Some(rr) = tile_row_rates_q3 {
            let alignment = if opts.rot_out { 128 } else { 16 };
            let padded_rows = u64::from(rows).div_ceil(alignment) * alignment;
            if rr.len() != (padded_rows / 16) as usize {
                return Err(Error::InvalidArg);
            }
            eopts.row_rates_q3 = rr.as_ptr();
        }

        let mut sz = sys::ftq_buffer_sizes::default();
        check(unsafe { sys::ftq_encode_sizes(&fmt, eopts.row_rates_q3, &mut sz) })?;

        let mut payload = vec![0u32; ((sz.payload_bytes + 3) / 4) as usize];
        let mut scales = vec![0u32; ((sz.scales_bytes + 3) / 4) as usize];
        let mut lut = if opts.fit_custom_lut {
            Some(vec![0u32; ((sz.lut_bytes + 3) / 4) as usize])
        } else {
            None
        };
        let mut signs_in = vec![0u8; sz.signs_in_bytes as usize];
        let mut signs_out = vec![0u8; sz.signs_out_bytes as usize];
        let mut row_meta = vec![sys::ftq_row_meta::default(); sz.row_meta_entries as usize];

        let mut out = sys::ftq_encode_out {
            payload: payload.as_mut_ptr() as *mut u8,
            payload_cap: sz.payload_bytes,
            payload_bytes: 0,
            scales: scales.as_mut_ptr() as *mut c_void,
            scales_cap: sz.scales_bytes,
            scales_bytes: 0,
            lut_out: lut
                .as_mut()
                .map_or(ptr::null_mut(), |v| v.as_mut_ptr() as *mut c_void),
            lut_cap: if lut.is_some() { sz.lut_bytes } else { 0 },
            signs_in: if signs_in.is_empty() {
                ptr::null_mut()
            } else {
                signs_in.as_mut_ptr()
            },
            signs_in_cap: sz.signs_in_bytes,
            signs_out: if signs_out.is_empty() {
                ptr::null_mut()
            } else {
                signs_out.as_mut_ptr()
            },
            signs_out_cap: sz.signs_out_bytes,
            row_meta: if row_meta.is_empty() {
                ptr::null_mut()
            } else {
                row_meta.as_mut_ptr()
            },
            row_meta_cap: sz.row_meta_entries,
            fitted_fine_delta: 0.0,
        };

        check(unsafe {
            sys::ftq_encode_f32(
                &fmt,
                &eopts,
                weights.as_ptr(),
                (cols as isize) * 4,
                &mut out,
                ptr::null(),
            )
        })?;
        fmt.fine_delta = out.fitted_fine_delta;

        Ok(Self {
            fmt,
            payload,
            payload_bytes: out.payload_bytes,
            scales,
            scales_bytes: out.scales_bytes,
            lut,
            signs_in,
            signs_out,
            row_meta,
        })
    }

    pub fn decode_f32(&self) -> Result<Vec<f32>, Error> {
        self.as_view().decode_f32(sys::FTQ_DECODE_DEFAULT)
    }

    pub fn decode_f16(&self, decode_flags: u32) -> Result<Vec<u16>, Error> {
        self.as_view().decode_f16(decode_flags)
    }

    pub fn dequant_i8(&self, decode_flags: u32) -> Result<(Vec<i8>, Vec<f32>), Error> {
        self.as_view().dequant_i8(decode_flags)
    }

    pub fn gemv_f32(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        self.as_view().gemv_f32(x)
    }

    pub fn to_blob(&self) -> Result<Vec<u64>, Error> {
        self.as_view().to_blob()
    }
}

impl<'a> TensorView<'a> {
    /// Zero-copy parse from an 8-byte aligned `.ftq` blob (validates header + full-blob CRC32).
    pub fn from_blob_u64(blob: &'a [u64]) -> Result<Self, Error> {
        let bytes = unsafe { core::slice::from_raw_parts(blob.as_ptr() as *const u8, blob.len() * 8) };
        Self::from_blob_bytes(bytes)
    }

    /// Zero-copy parse from an 8-byte aligned `u32` slice (checks runtime 8-byte alignment).
    pub fn from_blob_u32(blob: &'a [u32]) -> Result<Self, Error> {
        let bytes = unsafe { core::slice::from_raw_parts(blob.as_ptr() as *const u8, blob.len() * 4) };
        Self::from_blob_bytes(bytes)
    }

    pub fn from_blob_bytes(blob: &'a [u8]) -> Result<Self, Error> {
        ensure_abi()?;
        if blob.as_ptr() as usize % 8 != 0 {
            return Err(Error::BadAlignment);
        }
        let mut raw = MaybeUninit::<sys::ftq_tensor>::uninit();
        check(unsafe { sys::ftq_blob_read(blob.as_ptr(), blob.len() as u64, raw.as_mut_ptr()) })?;
        Ok(Self {
            raw: unsafe { raw.assume_init() },
            _marker: PhantomData,
        })
    }

    pub fn rows(&self) -> u32 {
        self.raw.fmt.rows
    }

    pub fn cols(&self) -> u32 {
        self.raw.fmt.cols
    }

    fn float_decode_dims(&self, decode_flags: u32) -> Result<(usize, usize), Error> {
        let padded = (decode_flags & sys::FTQ_DECODE_PADDED) != 0;
        let keep_rot = (decode_flags & sys::FTQ_DECODE_KEEP_ROTATED) != 0;
        if padded && !keep_rot {
            return Err(Error::InvalidArg);
        }
        if padded {
            let rm = if (self.raw.fmt.flags & sys::FTQ_F_ROT_OUT_128) != 0 { 128usize } else { 16usize };
            let cm = if (self.raw.fmt.flags & sys::FTQ_F_ROT_IN_128) != 0 { 128usize } else { 16usize };
            Ok((
                (self.raw.fmt.rows as usize).div_ceil(rm) * rm,
                (self.raw.fmt.cols as usize).div_ceil(cm) * cm,
            ))
        } else {
            Ok((self.raw.fmt.rows as usize, self.raw.fmt.cols as usize))
        }
    }

    pub fn decode_f32(&self, decode_flags: u32) -> Result<Vec<f32>, Error> {
        let (rows, cols) = self.float_decode_dims(decode_flags)?;
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut dst = vec![0.0f32; elems];
        check(unsafe {
            sys::ftq_decode_f32(
                &self.raw,
                0,
                0,
                dst.as_mut_ptr(),
                (cols as isize) * 4,
                decode_flags,
                ptr::null(),
            )
        })?;
        Ok(dst)
    }

    pub fn decode_f16(&self, decode_flags: u32) -> Result<Vec<u16>, Error> {
        let (rows, cols) = self.float_decode_dims(decode_flags)?;
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut dst = vec![0u16; elems];
        check(unsafe {
            sys::ftq_decode_f16(
                &self.raw,
                0,
                0,
                dst.as_mut_ptr(),
                (cols as isize) * 2,
                decode_flags,
                ptr::null(),
            )
        })?;
        Ok(dst)
    }

    pub fn dequant_i8(&self, decode_flags: u32) -> Result<(Vec<i8>, Vec<f32>), Error> {
        let padded = (decode_flags & sys::FTQ_DECODE_PADDED) != 0;
        let (rows, cols) = if padded {
            let rm = if (self.raw.fmt.flags & sys::FTQ_F_ROT_OUT_128) != 0 { 128usize } else { 16usize };
            let cm = if (self.raw.fmt.flags & sys::FTQ_F_ROT_IN_128) != 0 { 128usize } else { 16usize };
            (
                (self.raw.fmt.rows as usize).div_ceil(rm) * rm,
                (self.raw.fmt.cols as usize).div_ceil(cm) * cm,
            )
        } else {
            (self.raw.fmt.rows as usize, self.raw.fmt.cols as usize)
        };
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut q8 = vec![0i8; elems];
        let mut scales = vec![0.0f32; rows];
        check(unsafe {
            sys::ftq_dequant_i8(
                &self.raw,
                0,
                0,
                q8.as_mut_ptr(),
                cols as isize,
                scales.as_mut_ptr(),
                decode_flags,
                ptr::null(),
            )
        })?;
        Ok((q8, scales))
    }

    pub fn gemv_f32(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        if x.len() < self.raw.fmt.cols as usize {
            return Err(Error {
                code: -1,
                message: "input x shorter than tensor cols".into(),
            });
        }
        let mut y = vec![0.0f32; self.raw.fmt.rows as usize];
        check(unsafe { sys::ftq_gemv_f32(&self.raw, x.as_ptr(), y.as_mut_ptr(), ptr::null()) })?;
        Ok(y)
    }

    pub fn to_blob(&self) -> Result<Vec<u64>, Error> {
        let mut sz: u64 = 0;
        check(unsafe { sys::ftq_blob_size(&self.raw, &mut sz) })?;
        let words = ((sz + 7) / 8) as usize;
        let mut buf = vec![0u64; words];
        let mut written: u64 = 0;
        check(unsafe {
            sys::ftq_blob_write(
                &self.raw,
                buf.as_mut_ptr() as *mut u8,
                (buf.len() * 8) as u64,
                &mut written,
            )
        })?;
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen_normal(n: usize, mut seed: u64) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((seed >> 11) as f64) + 0.5) / (1u64 << 53) as f64;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = (((seed >> 11) as f64) + 0.5) / (1u64 << 53) as f64;
            let z = (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos();
            out.push(z as f32);
        }
        out
    }

    #[test]
    fn variable_rates_follow_padded_output_rows() {
        let weights = gen_normal(17 * 16, 17);
        for (rot_out, count) in [(false, 2), (true, 8)] {
            let opts = EncodeOptions {
                rot_in: !rot_out,
                rot_out,
                quality: sys::FTQ_QUALITY_FAST,
                ..Default::default()
            };
            for len in [0, count - 1, count + 1] {
                let result = OwnedTensor::encode_f32(&weights, 17, 16, &opts, Some(&vec![16; len]));
                assert_eq!(result.err(), Some(Error::InvalidArg));
            }
            let t = OwnedTensor::encode_f32(&weights, 17, 16, &opts, Some(&vec![16; count])).unwrap();
            let format: &sys::ftq_format = t.fmt();
            assert_eq!((t.rows(), t.cols(), t.rate_q3()), (17, 16, opts.rate_q3));
            assert_eq!(format.flags & sys::FTQ_F_VAR_RATE, sys::FTQ_F_VAR_RATE);
        }
    }

    #[test]
    fn owned_blob_accepts_any_alignment_and_outlives_input() {
        let w = gen_normal(17 * 16, 123);
        let opts = EncodeOptions {
            fit_custom_lut: true,
            lut_kind: sys::FTQ_LUT_FP16_512,
            quality: sys::FTQ_QUALITY_FAST,
            ..Default::default()
        };
        let rates = [8, 16, 24, 32, 40, 48, 56, 64];
        let t = OwnedTensor::encode_f32(&w, 17, 16, &opts, Some(&rates)).unwrap();
        let view = t.as_view();
        let (q8, sc8) = view.dequant_i8(sys::FTQ_DECODE_DEFAULT).unwrap();
        assert_eq!(q8.len(), 17 * 16);
        assert_eq!(sc8.len(), 17);
        let (q8p, sc8p) = view.dequant_i8(sys::FTQ_DECODE_PADDED).unwrap();
        assert_eq!(q8p.len(), 128 * 128);
        assert_eq!(sc8p.len(), 128);
        let f16 = view.decode_f16(sys::FTQ_DECODE_KEEP_ROTATED).unwrap();
        assert_eq!(f16.len(), 17 * 16);
        let f32_pad = view.decode_f32(sys::FTQ_DECODE_KEEP_ROTATED | sys::FTQ_DECODE_PADDED).unwrap();
        assert_eq!(f32_pad.len(), 128 * 128);
        let f16_pad = view.decode_f16(sys::FTQ_DECODE_KEEP_ROTATED | sys::FTQ_DECODE_PADDED).unwrap();
        assert_eq!(f16_pad.len(), 128 * 128);
        assert_eq!(view.decode_f32(sys::FTQ_DECODE_PADDED).err(), Some(Error::InvalidArg));
        let blob = t.to_blob().unwrap();
        let bytes = unsafe {
            core::slice::from_raw_parts(blob.as_ptr().cast::<u8>(), core::mem::size_of_val(&blob[..]))
        };
        for offset in 0..8 {
            let imported = {
                let mut aligned = vec![0u64; (bytes.len() + offset).div_ceil(8)];
                let storage = unsafe {
                    core::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast::<u8>(), aligned.len() * 8)
                };
                let src = &mut storage[offset..offset + bytes.len()];
                src.copy_from_slice(bytes);
                let view = TensorView::from_blob_bytes(src);
                if offset == 0 {
                    assert_eq!(view.unwrap().rows(), 17);
                } else {
                    assert_eq!(view.err(), Some(Error::BadAlignment));
                }
                OwnedTensor::from_blob_bytes(src).unwrap()
            };
            assert_eq!(imported.to_blob().unwrap(), blob);
            assert_eq!(imported.decode_f32().unwrap(), t.decode_f32().unwrap());
        }
    }

    #[test]
    fn test_roundtrip_blob_and_gemv() {
        let rows = 128u32;
        let cols = 128u32;
        let w = gen_normal((rows * cols) as usize, 12345);
        let x = gen_normal(cols as usize, 67890);

        for &q3 in &[16u16, 24u16, 32u16, 48u16, 64u16] {
            let mut opts = EncodeOptions::default();
            opts.rate_q3 = q3;
            let t = OwnedTensor::encode_f32(&w, rows, cols, &opts, None).unwrap();
            let blob = t.to_blob().unwrap();
            let view = TensorView::from_blob_u64(&blob).unwrap();
            let wd = view.decode_f32(sys::FTQ_DECODE_DEFAULT).unwrap();

            // SNR check
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for i in 0..w.len() {
                sig += (w[i] as f64).powi(2);
                err += ((w[i] - wd[i]) as f64).powi(2);
            }
            let snr = 10.0 * (sig / err).log10();
            let expected_min = if q3 == 64 { 38.0 } else { (q3 as f64 / 8.0) * 5.4 };
            assert!(snr > expected_min, "rate_q3={} snr={:.2} dB < {:.2}", q3, snr, expected_min);

            // GEMV parity vs W_decoded * x
            let y_gemv = view.gemv_f32(&x).unwrap();
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for r in 0..rows as usize {
                let mut acc = 0.0f64;
                for c in 0..cols as usize {
                    acc += (wd[r * cols as usize + c] as f64) * (x[c] as f64);
                }
                num += ((y_gemv[r] as f64) - acc).powi(2);
                den += acc * acc;
            }
            let rel = (num / (den + 1e-12)).sqrt();
            assert!(rel < 1e-5, "GEMV parity failed: rel={:.3e}", rel);
            let expected_lut = if q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 {
                sys::FTQ_LUT_FP16_1024 as u8
            } else {
                sys::FTQ_LUT_INT8_1024 as u8
            };
            assert_eq!(view.raw.fmt.lut_kind, expected_lut);
        }
    }

    #[test]
    fn default_lut_kind_switches_at_55_bpw() {
        assert_eq!(default_lut_kind(43), sys::FTQ_LUT_INT8_1024 as u8);
        assert_eq!(default_lut_kind(44), sys::FTQ_LUT_FP16_1024 as u8);
        let w = gen_normal(16 * 16, 77);
        for &(q3, expected) in &[(43u16, sys::FTQ_LUT_INT8_1024 as u8), (44u16, sys::FTQ_LUT_FP16_1024 as u8)] {
            let mut opts = EncodeOptions::default();
            opts.rate_q3 = q3;
            opts.quality = sys::FTQ_QUALITY_FAST;
            let t = OwnedTensor::encode_f32(&w, 16, 16, &opts, None).unwrap();
            assert_eq!(t.as_view().raw.fmt.lut_kind, expected);
        }
        let mut opts = EncodeOptions::default();
        opts.rate_q3 = 44;
        opts.lut_kind = sys::FTQ_LUT_INT8_1024 as u8;
        opts.quality = sys::FTQ_QUALITY_FAST;
        let t_override = OwnedTensor::encode_f32(&w, 16, 16, &opts, None).unwrap();
        assert_eq!(t_override.as_view().raw.fmt.lut_kind, sys::FTQ_LUT_INT8_1024 as u8);
    }
}
