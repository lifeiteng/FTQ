// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

//! Safe, zero-copy Rust wrapper over `libftq` (Flexible Trellis Quantization C11 ABI).

use core::ffi::{c_void, CStr};
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr;
pub use ftq_sys as sys;
use std::borrow::Cow;
use std::sync::OnceLock;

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
pub const FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3: u16 = 19;
pub const FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3: u16 = 0;

pub fn default_lut_kind_for(flags: u32, rate_q3: u16) -> u8 {
    sys::ftq_default_lut_kind_for(flags, rate_q3)
}

pub fn default_lut_kind(rate_q3: u16) -> u8 {
    default_lut_kind_for(0, rate_q3)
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
            rot_in: false,
            rot_out: false,
            lut_kind: FTQ_LUT_DEFAULT,
            scale_kind: sys::FTQ_SCALE_FP16,
            quality: sys::FTQ_QUALITY_EXACT,
            fit_custom_lut: false,
            refine_iters: sys::FTQ_DEFAULT_REFINE_ITERS,
        }
    }
}

/// Safe RAII wrapper over an `ftq_ctx` execution context.
pub struct Context {
    raw: *mut sys::ftq_ctx,
}

impl Drop for Context {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sys::ftq_ctx_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

#[cfg(test)]
thread_local! { static FAIL_BIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
#[cfg(test)]
thread_local! { static BINDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

impl Context {
    pub fn create_cpu(n_threads: u32) -> Result<Self, Error> {
        ensure_abi()?;
        let cfg = sys::ftq_cpu_cfg {
            n_threads,
            ..Default::default()
        };
        let mut raw = ptr::null_mut();
        check(unsafe { sys::ftq_ctx_create_cpu(&cfg, &mut raw) })?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> *mut sys::ftq_ctx {
        self.raw
    }

    pub fn info(&self) -> Result<sys::ftq_ctx_info, Error> {
        let mut out = sys::ftq_ctx_info::default();
        check(unsafe { sys::ftq_ctx_get_info(self.raw, &mut out) })?;
        Ok(out)
    }

    pub fn warmup(&mut self) -> Result<(), Error> {
        check(unsafe { sys::ftq_ctx_warmup(self.raw) })
    }

    /// Bind a host `TensorView` without copying (`FTQ_BIND_FROM_HOST_TENSOR`).
    pub fn bind_view<'a>(&'a self, view: &'a TensorView<'a>, generation: u64) -> Result<Weight<'a>, Error> {
        let raw = self.bind_view_raw(view, generation)?;
        Ok(Weight { raw, _marker: PhantomData })
    }

    fn bind_view_raw(&self, view: &TensorView<'_>, generation: u64) -> Result<*mut sys::ftq_weight, Error> {
        let mut desc = sys::ftq_weight_bind_desc::default();
        #[cfg(test)]
        BINDS.with(|n| n.set(n.get() + 1));
        #[cfg(test)]
        if FAIL_BIND.with(|v| v.replace(false)) {
            return Err(Error::InvalidArg);
        }
        desc.flags = sys::FTQ_BIND_FROM_HOST_TENSOR;
        desc.host_tensor = &view.raw;
        desc.generation = generation;
        let mut w = ptr::null_mut();
        check(unsafe { sys::ftq_weight_bind(self.raw, &desc, &mut w) })?;
        Ok(w)
    }

    /// Bind an 8-byte aligned `.ftq` blob slice (`FTQ_BIND_VERIFY_CRC` optional; `copy=true` owns copy).
    pub fn bind_blob<'a>(
        &'a self,
        blob: &'a [u8],
        verify_crc: bool,
        copy: bool,
        generation: u64,
    ) -> Result<Weight<'a>, Error> {
        if !copy && (blob.as_ptr() as usize % 8 != 0) {
            return Err(Error::BadAlignment);
        }
        let mut desc = sys::ftq_weight_bind_desc::default();
        desc.flags = (if verify_crc { sys::FTQ_BIND_VERIFY_CRC } else { 0 })
            | (if copy { sys::FTQ_BIND_COPY } else { 0 });
        desc.blob = sys::ftq_buf_ptr(blob.as_ptr().cast(), blob.len() as u64);
        desc.generation = generation;
        let mut w = ptr::null_mut();
        check(unsafe { sys::ftq_weight_bind(self.raw, &desc, &mut w) })?;
        Ok(Weight { raw: w, _marker: PhantomData })
    }

    pub fn op_check_linear(
        &self,
        weight: &Weight<'_>,
        batch: u32,
        x_dtype: u32,
        y_dtype: u32,
        prec_flags: u32,
        beta: f32,
    ) -> Result<sys::ftq_op_requirements, Error> {
        let lop = sys::ftq_linear_op {
            batch,
            x_dtype,
            y_dtype,
            prec_flags,
            beta,
            ..Default::default()
        };
        let arg = sys::ftq_op_check_arg {
            op_kind: sys::FTQ_OP_LINEAR,
            weight: weight.raw,
            op_desc: (&lop as *const sys::ftq_linear_op).cast(),
            ..Default::default()
        };
        let mut req = sys::ftq_op_requirements::default();
        check(unsafe { sys::ftq_op_check(self.raw, &arg, &mut req) })?;
        Ok(req)
    }

    pub fn linear_f32(
        &self,
        weight: &Weight<'_>,
        batch: u32,
        x: &[f32],
        y: &mut [f32],
        prec_flags: u32,
        beta: f32,
    ) -> Result<(), Error> {
        let wi = weight.info()?;
        let rows = wi.fmt.rows as usize;
        let cols = wi.fmt.cols as usize;
        let need_x = (batch as usize).checked_mul(cols).ok_or(Error::BadShape)?;
        let need_y = (batch as usize).checked_mul(rows).ok_or(Error::BadShape)?;
        if x.len() < need_x || y.len() < need_y {
            return Err(Error::InvalidArg);
        }
        let op = sys::ftq_linear_op {
            batch,
            x_dtype: sys::FTQ_DTYPE_F32,
            y_dtype: sys::FTQ_DTYPE_F32,
            prec_flags,
            beta,
            x: if batch > 0 {
                sys::ftq_buf_ptr(x.as_ptr().cast(), (need_x * 4) as u64)
            } else {
                sys::ftq_buf_null()
            },
            y: if batch > 0 {
                sys::ftq_buf_ptr(y.as_mut_ptr().cast(), (need_y * 4) as u64)
            } else {
                sys::ftq_buf_null()
            },
            x_row_stride_bytes: (cols * 4) as u64,
            y_row_stride_bytes: (rows * 4) as u64,
            ..Default::default()
        };
        check(unsafe { sys::ftq_linear(self.raw, ptr::null(), weight.raw, &op) })
    }

    pub fn decode_f32(&self, weight: &Weight<'_>, decode_flags: u32) -> Result<Vec<f32>, Error> {
        let wi = weight.info()?;
        let padded = (decode_flags & sys::FTQ_DECODE_PADDED) != 0;
        let keep_rot = (decode_flags & sys::FTQ_DECODE_KEEP_ROTATED) != 0;
        if padded && !keep_rot {
            return Err(Error::InvalidArg);
        }
        let (rows, cols) = if padded {
            (wi.padded_rows as usize, wi.padded_cols as usize)
        } else {
            (wi.fmt.rows as usize, wi.fmt.cols as usize)
        };
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut dst = vec![0.0f32; elems];
        let op = sys::ftq_decode_op {
            dst_dtype: sys::FTQ_DTYPE_F32,
            domain: if keep_rot { sys::FTQ_DOMAIN_STORED } else { sys::FTQ_DOMAIN_LOGICAL },
            flags: decode_flags,
            dst: sys::ftq_buf_ptr(dst.as_mut_ptr().cast(), (elems * 4) as u64),
            dst_row_stride_bytes: (cols * 4) as u64,
            ..Default::default()
        };
        check(unsafe { sys::ftq_decode(self.raw, ptr::null(), weight.raw, &op) })?;
        Ok(dst)
    }

    pub fn get_rows_f32(
        &self,
        weight: &Weight<'_>,
        row_ids: &[i32],
        strict_oob: bool,
    ) -> Result<Vec<f32>, Error> {
        Self::gather(weight.info()?.fmt.cols, row_ids, strict_oob, |op| unsafe {
            sys::ftq_get_rows(self.raw, ptr::null(), weight.raw, op)
        })
    }

    fn gather(cols: u32, row_ids: &[i32], strict_oob: bool,
              run: impl FnOnce(&sys::ftq_get_rows_op) -> sys::ftq_status) -> Result<Vec<f32>, Error> {
        let n_rows = u32::try_from(row_ids.len()).map_err(|_| Error::InvalidArg)?;
        let cols = cols as usize;
        let elems = (n_rows as usize).checked_mul(cols).ok_or(Error::BadShape)?;
        let mut dst = vec![0.0f32; elems];
        let op = sys::ftq_get_rows_op {
            n_rows,
            dst_dtype: sys::FTQ_DTYPE_F32,
            flags: if strict_oob { sys::FTQ_GET_ROWS_STRICT_OOB } else { sys::FTQ_GET_ROWS_DEFAULT },
            row_ids: if n_rows > 0 {
                sys::ftq_buf_ptr(row_ids.as_ptr().cast(), (n_rows as u64) * 4)
            } else {
                sys::ftq_buf_null()
            },
            dst: if n_rows > 0 {
                sys::ftq_buf_ptr(dst.as_mut_ptr().cast(), (elems as u64) * 4)
            } else {
                sys::ftq_buf_null()
            },
            dst_row_stride_bytes: (cols * 4) as u64,
            ..Default::default()
        };
        check(run(&op))?;
        Ok(dst)
    }
}

/// Bound FTQ weight handle owned by a `Context`.
pub struct Weight<'a> {
    raw: *mut sys::ftq_weight,
    _marker: PhantomData<&'a ()>,
}

impl Drop for Weight<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sys::ftq_weight_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

impl Weight<'_> {
    pub fn raw(&self) -> *const sys::ftq_weight {
        self.raw
    }

    pub fn info(&self) -> Result<sys::ftq_weight_info, Error> {
        let mut out = sys::ftq_weight_info::default();
        check(unsafe { sys::ftq_weight_get_info(self.raw, &mut out) })?;
        Ok(out)
    }
}

/// Bounded inspection of a single `.ftq` blob via `ftq_inspect_blob`.
pub fn inspect_blob(
    bytes: &[u8],
    base_offset: u64,
    verify_crc: bool,
) -> Result<(sys::ftq_blob_layout, [u8; 64]), Error> {
    ensure_abi()?;
    let reader = sys::ftq_reader_mem(bytes);
    let mut layout = sys::ftq_blob_layout::default();
    let mut hdr64 = [0u8; 64];
    let flags = if verify_crc { sys::FTQ_INSPECT_VERIFY_CRC } else { sys::FTQ_INSPECT_DEFAULT };
    check(unsafe {
        sys::ftq_inspect_blob(&reader, base_offset, flags, &mut layout, hdr64.as_mut_ptr())
    })?;
    Ok((layout, hdr64))
}

/// Bounded inspection of a span of `n_matrices` blobs via `ftq_inspect_span` (passing byte capacities).
pub fn inspect_span(
    bytes: &[u8],
    base_offset: u64,
    n_matrices: u32,
    expected_rows: u32,
    expected_cols: u32,
    fixed_stride_bytes: u64,
    inspect_flags: u32,
) -> Result<(sys::ftq_span_info, Vec<u64>, Vec<[u8; 64]>), Error> {
    ensure_abi()?;
    if n_matrices == 0 {
        return Err(Error::InvalidArg);
    }
    let reader = sys::ftq_reader_mem(bytes);
    let mut info = sys::ftq_span_info::default();
    let mut offsets = vec![0u64; (n_matrices as usize) + 1];
    let mut hdrs = vec![[0u8; 64]; n_matrices as usize];
    check(unsafe {
        sys::ftq_inspect_span(
            &reader,
            base_offset,
            n_matrices,
            expected_rows,
            expected_cols,
            fixed_stride_bytes,
            inspect_flags,
            &mut info,
            offsets.as_mut_ptr(),
            (offsets.len() * core::mem::size_of::<u64>()) as u64,
            hdrs.as_mut_ptr().cast(),
            (hdrs.len() * 64) as u64,
        )
    })?;
    Ok((info, offsets, hdrs))
}

// The private binding never escapes its cache. Drop the weight before its
// context and the cache before the backing vectors. Moving a Vec preserves
// its allocation; borrowed blobs remain pinned by TensorView's lifetime.
struct CpuBinding {
    raw: *mut sys::ftq_weight,
    ctx: Context,
}

impl Drop for CpuBinding {
    fn drop(&mut self) {
        unsafe { sys::ftq_weight_destroy(self.raw) };
    }
}

// SAFETY: only immutable CPU operations use this private serial context.
// Each call has independent scratch and output. No mutable handle escapes.
unsafe impl Send for CpuBinding {}
unsafe impl Sync for CpuBinding {}

#[derive(Default)]
struct CpuCache {
    binding: OnceLock<CpuBinding>,
    init: std::sync::Mutex<()>,
}

enum ViewCache<'a> {
    Borrowed(&'a CpuCache),
    Local(CpuCache),
}

/// Owned FTQ quantized tensor backed by aligned Rust vectors.
///
/// ```compile_fail
/// fn replace_lut(t: &mut ftq::OwnedTensor) {
///     t.fmt.lut_kind = ftq::sys::FTQ_LUT_INT8_1024;
/// }
/// ```
pub struct OwnedTensor {
    cpu: CpuCache,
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
    cpu: ViewCache<'a>,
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
        if fmt.flags & sys::FTQ_FLAG_VAR_RATE != 0 {
            // Only the non-payload section sizes are needed here.
            fmt.rate_q3 = sys::FTQ_RATE_Q3_MIN;
        }
        check(unsafe { sys::ftq_encode_sizes(&fmt, ptr::null(), &mut sizes) })?;

        // blob_read validated all section extents. Copy the exact byte count,
        // including when a scale section ends within its last storage word.
        let words = |src: *const u8, len: u64| {
            if src.is_null() || len == 0 {
                return Vec::new();
            }
            let mut dst = vec![0u32; (len as usize).div_ceil(4)];
            unsafe { ptr::copy_nonoverlapping(src, dst.as_mut_ptr().cast(), len as usize) };
            dst
        };
        let signs = |src: *const u8, len: u64| {
            if src.is_null() { Vec::new() }
            else { unsafe { core::slice::from_raw_parts(src, len as usize) }.to_vec() }
        };
        Ok(Self {
            cpu: CpuCache::default(),
            fmt: raw.fmt,
            payload: words(raw.payload, raw.payload_bytes),
            payload_bytes: raw.payload_bytes,
            scales: words(raw.scales.cast(), raw.scales_bytes),
            scales_bytes: raw.scales_bytes,
            lut: (raw.fmt.flags & sys::FTQ_FLAG_CUSTOM_LUT != 0)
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
            lut: if sys::ftq_format_is_passthrough(&self.fmt) {
                ptr::null()
            } else {
                self.lut.as_ref().map_or_else(
                    || unsafe {
                        sys::ftq_builtin_lut_resolve(
                            self.fmt.lut_kind,
                            self.fmt.lut_id,
                            self.fmt.lut_version,
                        )
                    },
                    |v| v.as_ptr() as *const c_void,
                )
            },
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
            cpu: ViewCache::Borrowed(&self.cpu),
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
        let mut flags = 0u32;
        if opts.rot_in {
            flags |= sys::FTQ_FLAG_ROT_IN_128;
        }
        if opts.rot_out {
            flags |= sys::FTQ_FLAG_ROT_OUT_128;
        }
        if tile_row_rates_q3.is_some() {
            flags |= sys::FTQ_FLAG_VAR_RATE;
        }
        if opts.fit_custom_lut {
            flags |= sys::FTQ_FLAG_CUSTOM_LUT;
        }
        sys::ftq_format_set_flags(&mut fmt, flags);
        let resolved_lut_kind = if opts.lut_kind == FTQ_LUT_DEFAULT {
            default_lut_kind_for(flags, opts.rate_q3)
        } else {
            opts.lut_kind
        };
        sys::ftq_format_set_lut_kind(&mut fmt, resolved_lut_kind);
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
            cpu: CpuCache::default(),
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
            cpu: ViewCache::Local(CpuCache::default()),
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

    fn cache(&self) -> &CpuCache {
        match &self.cpu {
            ViewCache::Borrowed(cache) => cache,
            ViewCache::Local(cache) => cache,
        }
    }

    fn cpu(&self) -> Result<&CpuBinding, Error> {
        let cache = self.cache();
        if let Some(binding) = cache.binding.get() {
            return Ok(binding);
        }
        // Serialize cold starts only. A failed allocation must remain retryable.
        let _guard = cache.init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(binding) = cache.binding.get() {
            return Ok(binding);
        }
        let ctx = Context::create_cpu(0)?;
        let raw = ctx.bind_view_raw(self, 0)?;
        Ok(cache.binding.get_or_init(|| CpuBinding { raw, ctx }))
    }

    fn float_decode_dims(&self, decode_flags: u32) -> Result<(usize, usize), Error> {
        let padded = (decode_flags & sys::FTQ_DECODE_PADDED) != 0;
        let keep_rot = (decode_flags & sys::FTQ_DECODE_KEEP_ROTATED) != 0;
        if padded && !keep_rot {
            return Err(Error::InvalidArg);
        }
        if padded {
            self.padded_dims()
        } else {
            Ok((self.raw.fmt.rows as usize, self.raw.fmt.cols as usize))
        }
    }

    fn padded_dims(&self) -> Result<(usize, usize), Error> {
        let mut fmt = self.raw.fmt;
        if fmt.flags & sys::FTQ_FLAG_VAR_RATE != 0 {
            // Rates affect payload bytes, while padding depends on shape and layout.
            fmt.flags &= !sys::FTQ_FLAG_VAR_RATE;
            fmt.rate_q3 = sys::FTQ_RATE_Q3_MIN;
        }
        let mut sizes = sys::ftq_buffer_sizes::default();
        check(unsafe { sys::ftq_encode_sizes(&fmt, ptr::null(), &mut sizes) })?;
        Ok((sizes.padded_rows as usize, sizes.padded_cols as usize))
    }

    pub fn decode_f32(&self, decode_flags: u32) -> Result<Vec<f32>, Error> {
        let (rows, cols) = self.float_decode_dims(decode_flags)?;
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut dst = vec![0.0f32; elems];
        let cpu = self.cpu()?;
        let op = sys::ftq_decode_op {
            dst_dtype: sys::FTQ_DTYPE_F32,
            domain: if (decode_flags & sys::FTQ_DECODE_KEEP_ROTATED) != 0 {
                sys::FTQ_DOMAIN_STORED
            } else {
                sys::FTQ_DOMAIN_LOGICAL
            },
            flags: decode_flags,
            dst: sys::ftq_buf_ptr(dst.as_mut_ptr().cast(), (elems * 4) as u64),
            dst_row_stride_bytes: (cols * 4) as u64,
            ..Default::default()
        };
        check(unsafe { sys::ftq_decode(cpu.ctx.raw(), ptr::null(), cpu.raw, &op) })?;
        Ok(dst)
    }

    pub fn decode_f16(&self, decode_flags: u32) -> Result<Vec<u16>, Error> {
        let (rows, cols) = self.float_decode_dims(decode_flags)?;
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut dst = vec![0u16; elems];
        let cpu = self.cpu()?;
        let op = sys::ftq_decode_op {
            dst_dtype: sys::FTQ_DTYPE_F16,
            domain: if (decode_flags & sys::FTQ_DECODE_KEEP_ROTATED) != 0 {
                sys::FTQ_DOMAIN_STORED
            } else {
                sys::FTQ_DOMAIN_LOGICAL
            },
            flags: decode_flags,
            dst: sys::ftq_buf_ptr(dst.as_mut_ptr().cast(), (elems * 2) as u64),
            dst_row_stride_bytes: (cols * 2) as u64,
            ..Default::default()
        };
        check(unsafe { sys::ftq_decode(cpu.ctx.raw(), ptr::null(), cpu.raw, &op) })?;
        Ok(dst)
    }

    pub fn dequant_i8(&self, decode_flags: u32) -> Result<(Vec<i8>, Vec<f32>), Error> {
        let padded = (decode_flags & sys::FTQ_DECODE_PADDED) != 0;
        let (rows, cols) = if padded {
            self.padded_dims()?
        } else {
            (self.raw.fmt.rows as usize, self.raw.fmt.cols as usize)
        };
        let elems = rows.checked_mul(cols).ok_or(Error::BadShape)?;
        let mut q8 = vec![0i8; elems];
        let mut scales = vec![0.0f32; rows];
        let cpu = self.cpu()?;
        let effective_flags = if sys::ftq_format_is_passthrough(&self.raw.fmt) {
            decode_flags
        } else {
            decode_flags | sys::FTQ_DECODE_KEEP_ROTATED
        };
        let op = sys::ftq_decode_op {
            dst_dtype: sys::FTQ_DTYPE_I8,
            domain: sys::FTQ_DOMAIN_STORED,
            flags: effective_flags,
            dst: sys::ftq_buf_ptr(q8.as_mut_ptr().cast(), elems as u64),
            dst_scales: sys::ftq_buf_ptr(scales.as_mut_ptr().cast(), (rows * 4) as u64),
            dst_row_stride_bytes: cols as u64,
            ..Default::default()
        };
        check(unsafe { sys::ftq_decode(cpu.ctx.raw(), ptr::null(), cpu.raw, &op) })?;
        Ok((q8, scales))
    }

    pub fn get_rows_f32(&self, row_ids: &[i32], strict_oob: bool) -> Result<Vec<f32>, Error> {
        if self.raw.fmt.flags & sys::FTQ_FLAG_ROW_TILE != 0 && self.cache().binding.get().is_none() {
            return Context::gather(self.cols(), row_ids, strict_oob, |op| unsafe {
                sys::ftq_cpu_get_rows_view(&self.raw, op, ptr::null())
            });
        }
        let cpu = self.cpu()?;
        Context::gather(self.cols(), row_ids, strict_oob, |op| unsafe {
            sys::ftq_get_rows(cpu.ctx.raw(), ptr::null(), cpu.raw, op)
        })
    }

    pub fn gemv_f32(&self, x: &[f32]) -> Result<Vec<f32>, Error> {
        if x.len() < self.raw.fmt.cols as usize {
            return Err(Error {
                code: -1,
                message: "input x shorter than tensor cols".into(),
            });
        }
        let mut y = vec![0.0f32; self.raw.fmt.rows as usize];
        let op = sys::ftq_linear_op {
            batch: 1,
            x_dtype: sys::FTQ_DTYPE_F32,
            y_dtype: sys::FTQ_DTYPE_F32,
            prec_flags: sys::FTQ_PREC_F32,
            x: sys::ftq_buf_ptr(x.as_ptr().cast(), (self.raw.fmt.cols as u64) * 4),
            y: sys::ftq_buf_ptr(y.as_mut_ptr().cast(), (self.raw.fmt.rows as u64) * 4),
            ..Default::default()
        };
        let cmd = sys::ftq_cmd_cpu(None, ptr::null_mut(), 1, sys::ftq_buf_null());
        let cpu = self.cpu()?;
        check(unsafe { sys::ftq_linear(cpu.ctx.raw(), &cmd, cpu.raw, &op) })?;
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

    fn row_tile_blob(rot_in: bool) -> Vec<u64> {
        // An all-zero row tile is a valid trellis ring. Use unit FP16 scales.
        let payload = [0u32; 24];
        let scales = [0x3c00u16; 3];
        let signs = [0x55u8; 16];
        let mut fmt = sys::ftq_format::default();
        unsafe { sys::ftq_format_init(&mut fmt, 3, 19, 16) };
        fmt.flags = sys::FTQ_FLAG_ROW_TILE | if rot_in { sys::FTQ_FLAG_ROT_IN_128 } else { 0 };
        let view = TensorView {
            cpu: ViewCache::Local(CpuCache::default()),
            raw: sys::ftq_tensor {
                fmt,
                payload: payload.as_ptr().cast(),
                payload_bytes: core::mem::size_of_val(&payload) as u64,
                scales: scales.as_ptr().cast(),
                scales_bytes: core::mem::size_of_val(&scales) as u64,
                lut: unsafe { sys::ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version) },
                signs_in: if rot_in { signs.as_ptr() } else { ptr::null() },
                signs_out: ptr::null(),
                row_meta: ptr::null(),
            },
            _marker: PhantomData,
        };
        view.to_blob().unwrap()
    }

    #[test]
    fn row_tile_blob_padded_decode_uses_format_dimensions() {
        let flags = sys::FTQ_DECODE_KEEP_ROTATED | sys::FTQ_DECODE_PADDED;
        for rot_in in [false, true] {
            let blob = row_tile_blob(rot_in);
            let imported = TensorView::from_blob_u64(&blob).unwrap();
            BINDS.with(|n| n.set(0));
            assert_eq!(imported.get_rows_f32(&[1], true).unwrap().len(), 19);
            assert_eq!(BINDS.with(|n| n.get()), 0, "cold ROW_TILE gather bound the entire table");
            let f32 = imported.decode_f32(flags).unwrap();
            let f16 = imported.decode_f16(flags).unwrap();
            assert_eq!(f32.len(), 3 * 128);
            assert_eq!(f16.len(), 3 * 128);
            let logical = imported.decode_f32(sys::FTQ_DECODE_KEEP_ROTATED).unwrap();
            for (padded, cropped) in f32.chunks_exact(128).zip(logical.chunks_exact(19)) {
                assert_eq!(&padded[..19], cropped);
            }
        }
    }

    #[test]
    fn adaptive_quality_roundtrip() {
        let w = gen_normal(16 * 16, 17);
        for budget in [0, 1, 2, 6, 32, 33] {
            let opts = EncodeOptions {
                quality: sys::ftq_quality_adaptive(budget),
                ..Default::default()
            };
            let result = OwnedTensor::encode_f32(&w, 16, 16, &opts, None);
            if budget == 1 || budget == 33 {
                assert_eq!(result.err(), Some(Error::InvalidArg));
            } else {
                let decoded = result.unwrap().decode_f32().unwrap();
                assert!(decoded.iter().all(|x| x.is_finite()));
            }
        }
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
            assert_eq!(format.flags & sys::FTQ_FLAG_VAR_RATE, sys::FTQ_FLAG_VAR_RATE);
        }
    }

    #[test]
    fn owned_blob_accepts_any_alignment_and_outlives_input() {
        let w = gen_normal(17 * 16, 123);
        let default_opts = EncodeOptions::default();
        assert_eq!(default_opts.refine_iters, 32);
        assert!(!default_opts.rot_in && !default_opts.rot_out);
        let t_default = OwnedTensor::encode_f32(&w, 17, 16, &default_opts, None).unwrap();
        assert_eq!(t_default.fmt().flags & sys::FTQ_FLAG_ROT_BOTH_128, 0);

        let opts = EncodeOptions {
            rot_in: true,
            rot_out: true,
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
    fn retry_cpu_binding() {
        let t = OwnedTensor::encode_f32(&[1.0; 256], 16, 16, &Default::default(), None).unwrap();
        FAIL_BIND.with(|v| v.set(true));
        assert!(t.decode_f32().is_err());
        assert!(t.decode_f32().is_ok());
    }

    #[test]
    fn concurrent_cpu_binding() {
        fn require_send_sync<T: Send + Sync>() {}
        require_send_sync::<OwnedTensor>();
        let t = OwnedTensor::encode_f32(&[1.0; 256], 16, 16, &Default::default(), None).unwrap();
        let barrier = std::sync::Barrier::new(4);
        let outputs = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4).map(|_| scope.spawn(|| {
                barrier.wait();
                (t.decode_f32().unwrap(), BINDS.with(|n| n.get()))
            })).collect();
            threads.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(outputs.iter().map(|(_, binds)| binds).sum::<usize>(), 1);
        let moved = Box::new(t);
        let expected = moved.decode_f32().unwrap();
        assert!(outputs.iter().all(|(v, _)| v == &expected));
    }

    // Run alone because native counters include all threads in the process.
    #[cfg(ftq_test_counters)]
    #[test]
    #[ignore]
    fn native_cpu_work() {
        extern "C" {
            fn ftq_test_read(event: i32) -> u64;
        }
        // First six entries of ftq_test_event.
        let snapshot = || -> [u64; 6] {
            std::array::from_fn(|i| unsafe { ftq_test_read(i as i32) })
        };
        let loads = || unsafe { ftq_test_read(9) }; // FTQ_TEST_ROW_LOAD
        let blob = row_tile_blob(false);
        let view = TensorView::from_blob_u64(&blob).unwrap();
        let reference = TensorView::from_blob_u64(&blob).unwrap().decode_f32(0).unwrap();
        let mut borrowed = snapshot();
        let start = loads();
        for i in 0..100 {
            let row = i % 3;
            let out = view.get_rows_f32(&[row as i32], true).unwrap();
            assert_eq!(out, &reference[row * 19..(row + 1) * 19]);
        }
        borrowed[4] += 100;
        assert_eq!(snapshot(), borrowed);
        assert_eq!(loads() - start, 200); // Selected scale validation plus decode.

        let t = OwnedTensor::encode_f32(&[1.0; 256], 16, 16, &Default::default(), None).unwrap();
        let before = snapshot();
        let expected = t.decode_f32().unwrap();
        let warm = snapshot();
        assert_eq!(warm[1] - before[1], 1);
        for i in 0..100 {
            let row = i % 16;
            let start = loads();
            let out = t.as_view().get_rows_f32(&[row as i32], true).unwrap();
            // A dense 16-row tile decodes through the requested row.
            assert!((1..=row as u64 + 1).contains(&(loads() - start)));
            assert_eq!(out, &expected[row * 16..(row + 1) * 16]);
            t.gemv_f32(&[1.0; 16]).unwrap();
        }
        assert_eq!(snapshot(), warm);
    }

    #[test]
    fn repeated_cpu_binding() {
        let t = OwnedTensor::encode_f32(&[1.0; 256], 16, 16, &Default::default(), None).unwrap();
        let blob = t.to_blob().unwrap();
        let view = TensorView::from_blob_u64(&blob).unwrap();
        BINDS.with(|n| n.set(0));
        for _ in 0..3 {
            t.decode_f32().unwrap();
            t.gemv_f32(&[1.0; 16]).unwrap();
            t.as_view().get_rows_f32(&[0], true).unwrap();
            view.decode_f16(0).unwrap();
            view.get_rows_f32(&[1], true).unwrap();
            view.gemv_f32(&[1.0; 16]).unwrap();
        }
        assert_eq!(BINDS.with(|n| n.get()), 2);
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
            let expected_lut = default_lut_kind(q3);
            assert_eq!(view.raw.fmt.lut_kind, expected_lut);
        }
    }

    #[test]
    fn default_lut_kind_switches_at_cutoff_and_55_bpw() {
        assert_eq!(default_lut_kind(19), sys::FTQ_LUT_E2M1_1024 as u8);
        assert_eq!(default_lut_kind(20), sys::FTQ_LUT_INT8_1024 as u8);
        assert_eq!(default_lut_kind(43), sys::FTQ_LUT_INT8_1024 as u8);
        assert_eq!(default_lut_kind(44), sys::FTQ_LUT_FP16_1024 as u8);
        assert_eq!(
            default_lut_kind_for(sys::FTQ_FLAG_ROT_BOTH_128, 16),
            sys::FTQ_LUT_INT8_1024 as u8
        );
        let w = gen_normal(128 * 128, 77);
        for &(rot, q3, expected, expected_id) in &[
            (false, 19u16, sys::FTQ_LUT_E2M1_1024 as u8, sys::FTQ_LUT_ID_E2M1_P1_UNROT),
            (false, 20u16, sys::FTQ_LUT_INT8_1024 as u8, sys::FTQ_LUT_ID_GAUSS_FIB),
            (true, 16u16, sys::FTQ_LUT_INT8_1024 as u8, sys::FTQ_LUT_ID_GAUSS_FIB),
            (false, 43u16, sys::FTQ_LUT_INT8_1024 as u8, sys::FTQ_LUT_ID_GAUSS_FIB),
            (false, 44u16, sys::FTQ_LUT_FP16_1024 as u8, sys::FTQ_LUT_ID_GAUSS_FIB),
        ] {
            let mut opts = EncodeOptions::default();
            opts.rate_q3 = q3;
            opts.rot_in = rot;
            opts.rot_out = rot;
            opts.quality = sys::FTQ_QUALITY_FAST;
            let t = OwnedTensor::encode_f32(&w, 128, 128, &opts, None).unwrap();
            assert_eq!(t.as_view().raw.fmt.lut_kind, expected);
            assert_eq!(t.as_view().raw.fmt.lut_id, expected_id);
        }
        let mut opts = EncodeOptions::default();
        opts.rate_q3 = 44;
        opts.lut_kind = sys::FTQ_LUT_INT8_1024 as u8;
        opts.quality = sys::FTQ_QUALITY_FAST;
        let t_override = OwnedTensor::encode_f32(&w, 16, 16, &opts, None).unwrap();
        assert_eq!(t_override.as_view().raw.fmt.lut_kind, sys::FTQ_LUT_INT8_1024 as u8);
    }

    #[test]
    fn abi_layout_sizes() {
        assert_eq!(std::mem::size_of::<sys::ftq_buf>(), 24);
        assert_eq!(std::mem::size_of::<sys::ftq_cmd>(), 72);
        assert_eq!(std::mem::size_of::<sys::ftq_reader>(), 40);
        assert_eq!(std::mem::size_of::<sys::ftq_act_i8_desc>(), 32);
        assert_eq!(std::mem::size_of::<sys::ftq_act_block_i8_desc>(), 24);
    }

    #[test]
    fn context_weight_op_check_linear_get_rows_and_inspect_span() {
        let w = gen_normal(32 * 128, 901);
        let opts0 = EncodeOptions {
            rate_q3: 16,
            rot_in: true,
            rot_out: true,
            quality: sys::FTQ_QUALITY_FAST,
            ..Default::default()
        };
        let opts1 = EncodeOptions {
            rate_q3: 24,
            rot_in: true,
            rot_out: true,
            quality: sys::FTQ_QUALITY_FAST,
            ..Default::default()
        };
        let t0 = OwnedTensor::encode_f32(&w, 32, 128, &opts0, None).unwrap();
        let t1 = OwnedTensor::encode_f32(&w, 32, 128, &opts1, None).unwrap();
        let b0 = t0.to_blob().unwrap();
        let b1 = t1.to_blob().unwrap();
        let mut span = Vec::new();
        let b0_bytes = unsafe {
            core::slice::from_raw_parts(b0.as_ptr().cast::<u8>(), b0.len() * 8)
        };
        let b1_bytes = unsafe {
            core::slice::from_raw_parts(b1.as_ptr().cast::<u8>(), b1.len() * 8)
        };
        span.extend_from_slice(b0_bytes);
        span.extend_from_slice(b1_bytes);

        let (lay, hdr) = inspect_blob(b0_bytes, 0, true).unwrap();
        assert_eq!(lay.blob_bytes as usize, b0_bytes.len());
        assert_eq!(&hdr[..], &b0_bytes[..64]);

        let (sinfo, offsets, hdrs) = inspect_span(
            &span,
            0,
            2,
            32,
            128,
            0,
            sys::FTQ_INSPECT_VERIFY_CRC,
        )
        .unwrap();
        assert_eq!(sinfo.n_matrices, 2);
        assert_eq!(sinfo.total_bytes as usize, span.len());
        assert_eq!(offsets, vec![0, b0_bytes.len() as u64, span.len() as u64]);
        assert_eq!(hdrs.len(), 2);

        let mut ctx = Context::create_cpu(2).unwrap();
        let ci = ctx.info().unwrap();
        assert_eq!(ci.abi_version, sys::FTQ_ABI_VERSION);
        assert_eq!(ci.backend, sys::FTQ_BACKEND_CPU);
        ctx.warmup().unwrap();

        let weight = ctx.bind_blob(b0_bytes, true, false, 1).unwrap();
        let wi = weight.info().unwrap();
        assert_eq!((wi.fmt.rows, wi.fmt.cols), (32, 128));
        let req = ctx
            .op_check_linear(&weight, 3, sys::FTQ_DTYPE_F32, sys::FTQ_DTYPE_F32, sys::FTQ_PREC_F32, 0.0)
            .unwrap();
        assert_eq!(req.supported, 1);
        assert_eq!(req.reject_reason, sys::FTQ_OK);

        let x = gen_normal(3 * 128, 902);
        let mut y = vec![0.0f32; 3 * 32];
        ctx.linear_f32(&weight, 3, &x, &mut y, sys::FTQ_PREC_F32, 0.0).unwrap();
        let wd = ctx.decode_f32(&weight, sys::FTQ_DECODE_DEFAULT).unwrap();
        for b in 0..3 {
            for r in 0..32 {
                let mut acc = 0.0f64;
                for c in 0..128 {
                    acc += (wd[r * 128 + c] as f64) * (x[b * 128 + c] as f64);
                }
                assert!((y[b * 32 + r] as f64 - acc).abs() < 1e-4);
            }
        }
        let rows = ctx.get_rows_f32(&weight, &[5, 0, 31], true).unwrap();
        assert_eq!(rows.len(), 3 * 128);
        assert!((rows[..128].iter().zip(&wd[5 * 128..6 * 128]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)) < 1e-4);
    }

    #[test]
    fn passthrough_roundtrip_null_lut() {
        let g_bits: u32 = 0x3FC8_F5C3; // 1.5700000524520874
        let g_f32 = f32::from_bits(g_bits);
        let g_2_m129 = f32::from_bits(0x0010_0000); // 2^-129 (subnormal: 2^20 * 2^-149)
        assert_eq!(g_2_m129.to_bits(), 0x0010_0000);
        assert_eq!(g_2_m129 as f64, 2.0f64.powi(-129));

        struct Case {
            name: &'static str,
            fmt: sys::ftq_format,
            payload: Vec<u8>,
            scales: Vec<u8>,
            expected_scale_bytes: u64,
            expect_i8_ok: bool,
            expected_w0: f32,
        }

        let mut fmt_mxfp4 = sys::ftq_format::default();
        sys::ftq_format_init_mxfp4(&mut fmt_mxfp4, 4, 34); // cols not multiple of 32
        // Row 0 col 0: nibble 0x7 = +6.0, col 1: nibble 0x2 = +1.0; scale E8M0=127 -> 1.0
        let mut p_mxfp4 = vec![0u8; 4 * 17];
        p_mxfp4[0] = 0x27;
        let s_mxfp4 = vec![127u8; 4 * 2];

        let mut fmt_nvfp4_mul = sys::ftq_format::default();
        sys::ftq_format_init_nvfp4_mul(&mut fmt_nvfp4_mul, 4, 32, g_f32);
        let mut p_nvfp4 = vec![0u8; 4 * 16];
        p_nvfp4[0] = 0x03; // lo=0x3 (+1.5), hi=0x0 (+0.0)
        // E4M3FN 0x38 = 1.0
        let s_nvfp4 = vec![0x38u8; 4 * 2];

        let mut fmt_nvfp4_div = sys::ftq_format::default();
        sys::ftq_format_init_nvfp4_div(&mut fmt_nvfp4_div, 4, 32, g_f32);

        let mut fmt_nvfp4_div_tiny = sys::ftq_format::default();
        sys::ftq_format_init_nvfp4_div(&mut fmt_nvfp4_div_tiny, 2, 16, g_2_m129);
        let mut p_nvfp4_tiny = vec![0u8; 2 * 8];
        p_nvfp4_tiny[0] = 0x02; // lo=0x2 (+1.0)
        let s_nvfp4_tiny = vec![0x38u8; 2];

        let mut fmt_mxfp8 = sys::ftq_format::default();
        sys::ftq_format_init_mxfp8(&mut fmt_mxfp8, 4, 33);
        let mut p_mxfp8 = vec![0u8; 4 * 33];
        p_mxfp8[0] = 0x38; // 1.0
        let s_mxfp8 = vec![128u8; 4 * 2]; // 2.0

        let mut fmt_fp8_f32 = sys::ftq_format::default();
        sys::ftq_format_init_fp8(&mut fmt_fp8_f32, 4, 32, sys::FTQ_SCALE_FP32, 128, 128);
        let mut p_fp8 = vec![0u8; 4 * 32];
        p_fp8[0] = 0x40; // 2.0
        let s_fp8_f32 = 1.5f32.to_le_bytes().to_vec();

        let mut fmt_fp8_f16 = sys::ftq_format::default();
        sys::ftq_format_init_fp8(&mut fmt_fp8_f16, 4, 130, sys::FTQ_SCALE_FP16, 1, 128);
        let mut p_fp8_130 = vec![0u8; 4 * 130];
        p_fp8_130[0] = 0x38; // 1.0
        let s_fp8_f16: Vec<u8> = [0x4000u16; 4 * 2] // 2.0f16
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let cases = [
            Case {
                name: "mxfp4",
                fmt: fmt_mxfp4,
                payload: p_mxfp4,
                scales: s_mxfp4,
                expected_scale_bytes: 8,
                expect_i8_ok: true,
                expected_w0: 6.0,
            },
            Case {
                name: "nvfp4_mul",
                fmt: fmt_nvfp4_mul,
                payload: p_nvfp4.clone(),
                scales: s_nvfp4.clone(),
                expected_scale_bytes: 8,
                expect_i8_ok: true,
                expected_w0: (1.5f32 * 1.0f32) * g_f32,
            },
            Case {
                name: "nvfp4_div",
                fmt: fmt_nvfp4_div,
                payload: p_nvfp4,
                scales: s_nvfp4,
                expected_scale_bytes: 8,
                expect_i8_ok: true,
                expected_w0: (1.5f32 * 1.0f32) / g_f32,
            },
            Case {
                name: "nvfp4_div_tiny",
                fmt: fmt_nvfp4_div_tiny,
                payload: p_nvfp4_tiny,
                scales: s_nvfp4_tiny,
                expected_scale_bytes: 2,
                expect_i8_ok: false, // 1.0 / 2^-129 overflows to +Inf in Layer-2
                expected_w0: f32::INFINITY,
            },
            Case {
                name: "mxfp8",
                fmt: fmt_mxfp8,
                payload: p_mxfp8,
                scales: s_mxfp8,
                expected_scale_bytes: 8,
                expect_i8_ok: true,
                expected_w0: 2.0,
            },
            Case {
                name: "fp8_f32_128x128",
                fmt: fmt_fp8_f32,
                payload: p_fp8,
                scales: s_fp8_f32,
                expected_scale_bytes: 4,
                expect_i8_ok: true,
                expected_w0: 3.0,
            },
            Case {
                name: "fp8_f16_1x128",
                fmt: fmt_fp8_f16,
                payload: p_fp8_130,
                scales: s_fp8_f16,
                expected_scale_bytes: 16,
                expect_i8_ok: true,
                expected_w0: 2.0,
            },
        ];

        let ctx = Context::create_cpu(1).unwrap();
        for c in &cases {
            // Verify ftq_pt_class_validate and exact ftq_encode_sizes sizing.
            let cls_st = unsafe {
                sys::ftq_pt_class_validate(
                    c.fmt.rows,
                    c.fmt.cols,
                    c.fmt.flags,
                    c.fmt.rate_q3,
                    sys::ftq_format_pt_kind(&c.fmt),
                    c.fmt.scale_kind,
                    sys::ftq_format_pt_block_rows(&c.fmt),
                    sys::ftq_format_pt_block_cols(&c.fmt),
                )
            };
            assert_eq!(cls_st, sys::FTQ_OK, "{}", c.name);

            let mut sz = sys::ftq_buffer_sizes::default();
            check(unsafe { sys::ftq_encode_sizes(&c.fmt, ptr::null(), &mut sz) }).unwrap();
            assert_eq!(sz.padded_rows, c.fmt.rows, "{}", c.name);
            assert_eq!(sz.padded_cols, c.fmt.cols, "{}", c.name);
            assert_eq!(sz.payload_bytes, c.payload.len() as u64, "{}", c.name);
            assert_eq!(sz.scales_bytes, c.expected_scale_bytes, "{}", c.name);
            assert_eq!(sz.lut_bytes, 0, "{}", c.name);
            assert_eq!(sz.signs_in_bytes, 0, "{}", c.name);
            assert_eq!(sz.signs_out_bytes, 0, "{}", c.name);
            assert_eq!(sz.row_meta_entries, 0, "{}", c.name);

            let mut cls = sys::ftq_moe_class_desc::default();
            sys::ftq_moe_class_desc_init_passthrough(
                &mut cls,
                c.fmt.rows,
                c.fmt.cols,
                sys::ftq_format_pt_kind(&c.fmt),
                c.fmt.scale_kind,
                sys::ftq_format_pt_block_rows(&c.fmt),
                sys::ftq_format_pt_block_cols(&c.fmt),
            );
            assert_eq!(cls.flags, sys::FTQ_FLAG_PASSTHROUGH, "{}", c.name);
            assert_eq!(cls.reserved, [0, 0], "{}", c.name);

            // Build ftq_tensor with lut == NULL via ftq_tensor_from_sections.
            // Keep scales aligned to 4 bytes for FP32/FP16 cases.
            let mut scales_aligned = vec![0u32; c.scales.len().div_ceil(4)];
            unsafe {
                ptr::copy_nonoverlapping(
                    c.scales.as_ptr(),
                    scales_aligned.as_mut_ptr().cast::<u8>(),
                    c.scales.len(),
                );
            }
            let spans = sys::ftq_section_spans {
                payload: c.payload.as_ptr().cast(),
                payload_bytes: c.payload.len() as u64,
                scales: scales_aligned.as_ptr().cast(),
                scales_bytes: c.scales.len() as u64,
                lut: ptr::null(),
                lut_bytes: 0,
                signs_in: ptr::null(),
                signs_in_bytes: 0,
                signs_out: ptr::null(),
                signs_out_bytes: 0,
                row_meta: ptr::null(),
                row_meta_bytes: 0,
            };
            let mut raw = MaybeUninit::<sys::ftq_tensor>::uninit();
            check(unsafe { sys::ftq_tensor_from_sections(&c.fmt, &spans, raw.as_mut_ptr()) })
                .unwrap();
            let view = TensorView {
                cpu: ViewCache::Local(CpuCache::default()),
                raw: unsafe { raw.assume_init() },
                _marker: PhantomData,
            };
            assert!(view.raw.lut.is_null(), "{}", c.name);

            // Round-trip through blob -> TensorView -> OwnedTensor -> TensorView.
            let blob = view.to_blob().unwrap();
            let blob_bytes = unsafe {
                core::slice::from_raw_parts(blob.as_ptr().cast::<u8>(), blob.len() * 8)
            };
            let bv = TensorView::from_blob_u64(&blob).unwrap();
            assert!(bv.raw.lut.is_null(), "{}", c.name);
            assert_eq!(bv.raw.fmt.fine_delta.to_bits(), c.fmt.fine_delta.to_bits(), "{}", c.name);

            let owned = OwnedTensor::from_blob_bytes(blob_bytes).unwrap();
            assert!(owned.lut.is_none(), "{}", c.name);
            let ov = owned.as_view();
            assert!(ov.raw.lut.is_null(), "{}", c.name);
            assert_eq!(owned.to_blob().unwrap(), blob, "{}", c.name);

            // Bind and verify capabilities & decode/get_rows/gemv.
            let w = ctx.bind_view(&ov, 7).unwrap();
            let wi = w.info().unwrap();
            assert_ne!(wi.caps & sys::FTQ_WEIGHT_CAP_PASSTHROUGH, 0, "{}", c.name);
            if c.name == "nvfp4_div_tiny" {
                assert_eq!(wi.caps & sys::FTQ_WEIGHT_CAP_FP16_SAFE, 0, "{}", c.name);
            } else {
                assert_ne!(wi.caps & sys::FTQ_WEIGHT_CAP_FP16_SAFE, 0, "{}", c.name);
            }

            let wd = ov.decode_f32(sys::FTQ_DECODE_DEFAULT).unwrap();
            assert_eq!(wd.len(), (c.fmt.rows * c.fmt.cols) as usize, "{}", c.name);
            assert_eq!(wd[0].to_bits(), c.expected_w0.to_bits(), "{}", c.name);

            let wd16 = ov.decode_f16(sys::FTQ_DECODE_DEFAULT).unwrap();
            assert_eq!(wd16.len(), wd.len(), "{}", c.name);

            let i8_res = ov.dequant_i8(sys::FTQ_DECODE_DEFAULT);
            if c.expect_i8_ok {
                let (q8, sc8) = i8_res.unwrap();
                assert_eq!(q8.len(), wd.len(), "{}", c.name);
                assert_eq!(sc8.len(), c.fmt.rows as usize, "{}", c.name);
            } else {
                assert_eq!(i8_res.err().map(|e| e.code), Some(sys::FTQ_ERROR_UNSUPPORTED), "{}", c.name);
            }

            if c.expected_w0.is_finite() {
                let x = vec![1.0f32; c.fmt.cols as usize];
                let y = ov.gemv_f32(&x).unwrap();
                assert_eq!(y.len(), c.fmt.rows as usize, "{}", c.name);
                assert!(y.iter().all(|v| v.is_finite()), "{}", c.name);
                let row0 = ov.get_rows_f32(&[0], true).unwrap();
                assert_eq!(row0.len(), c.fmt.cols as usize, "{}", c.name);
                assert_eq!(row0[0].to_bits(), c.expected_w0.to_bits(), "{}", c.name);
            }
        }
    }

    #[test]
    fn test_exec_mode_contract_and_batch_invariance() {
        assert_eq!(sys::FTQ_EXEC_AUTO, 0);
        assert_eq!(sys::FTQ_EXEC_DECODE, 1 << 4);
        assert_eq!(sys::FTQ_EXEC_PREFILL, 2 << 4);
        assert_eq!(
            sys::ftq_exec_mode(sys::FTQ_EXEC_DECODE | sys::FTQ_PREC_ALLOW_FP16 | sys::FTQ_PREC_ALLOW_W8A8),
            sys::FTQ_EXEC_DECODE
        );

        let ctx = Context::create_cpu(1).unwrap();
        let rows = 32u32;
        let cols = 64u32;
        let w_host: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();
        let mut opts = EncodeOptions::default();
        opts.rate_q3 = 24;
        opts.quality = sys::FTQ_QUALITY_FAST;
        opts.refine_iters = 1;
        let owned = OwnedTensor::encode_f32(&w_host, rows, cols, &opts, None).unwrap();
        let view = owned.as_view();
        let w = ctx.bind_view(&view, 1).unwrap();

        let batch = 5u32;
        let x_batch: Vec<f32> = (0..(batch * cols))
            .map(|i| ((i as f32) * 0.17 + 0.3).cos() * 0.9)
            .collect();
        let mut y_batch = vec![0.0f32; (batch * rows) as usize];

        let mut lop = sys::ftq_linear_op::default();
        lop.batch = batch;
        lop.x_dtype = sys::FTQ_DTYPE_F32;
        lop.y_dtype = sys::FTQ_DTYPE_F32;
        lop.x = sys::ftq_buf_ptr(x_batch.as_ptr().cast(), (x_batch.len() * 4) as u64);
        lop.y = sys::ftq_buf_ptr(y_batch.as_mut_ptr().cast(), (y_batch.len() * 4) as u64);

        // Reserved mode (3 << 4) must be rejected with FTQ_ERROR_UNSUPPORTED.
        lop.prec_flags = sys::FTQ_EXEC_MODE_MASK;
        let mut chk = sys::ftq_op_check_arg::default();
        chk.op_kind = sys::FTQ_OP_LINEAR;
        chk.weight = w.raw();
        chk.op_desc = (&lop as *const sys::ftq_linear_op).cast();
        let mut req = sys::ftq_op_requirements::default();
        assert_eq!(unsafe { sys::ftq_op_check(ctx.raw(), &chk, &mut req) }, sys::FTQ_OK);
        assert_eq!(req.supported, 0);
        assert_eq!(req.reject_reason, sys::FTQ_ERROR_UNSUPPORTED);
        let cmd = sys::ftq_cmd_cpu(None, ptr::null_mut(), 1, sys::ftq_buf_null());
        assert_eq!(
            unsafe { sys::ftq_linear(ctx.raw(), &cmd, w.raw(), &lop) },
            sys::FTQ_ERROR_UNSUPPORTED
        );

        // Contradictory FTQ_EXEC_DECODE | FTQ_PREC_STRICT_I8 | FTQ_PREC_ALLOW_W8A8 on F32 -> INVALID_ARG.
        lop.prec_flags = sys::FTQ_EXEC_DECODE | sys::FTQ_PREC_STRICT_I8 | sys::FTQ_PREC_ALLOW_W8A8;
        assert_eq!(unsafe { sys::ftq_op_check(ctx.raw(), &chk, &mut req) }, sys::FTQ_OK);
        assert_eq!(req.supported, 0);
        assert_eq!(req.reject_reason, sys::FTQ_ERROR_INVALID_ARG);
        assert_eq!(
            unsafe { sys::ftq_linear(ctx.raw(), &cmd, w.raw(), &lop) },
            sys::FTQ_ERROR_INVALID_ARG
        );

        // Valid FTQ_EXEC_DECODE | ALLOW_FP16 | ALLOW_W8A8 must be 0-ULP bit-identical to M=1 per row.
        lop.prec_flags = sys::FTQ_EXEC_DECODE | sys::FTQ_PREC_ALLOW_FP16 | sys::FTQ_PREC_ALLOW_W8A8;
        assert_eq!(unsafe { sys::ftq_op_check(ctx.raw(), &chk, &mut req) }, sys::FTQ_OK);
        assert_eq!(req.supported, 1);
        assert_eq!(unsafe { sys::ftq_linear(ctx.raw(), &cmd, w.raw(), &lop) }, sys::FTQ_OK);

        for m in 0..batch {
            let xm = &x_batch[(m * cols) as usize..((m + 1) * cols) as usize];
            let mut y1 = vec![0.0f32; rows as usize];
            let mut lop1 = lop;
            lop1.batch = 1;
            lop1.x = sys::ftq_buf_ptr(xm.as_ptr().cast(), (cols * 4) as u64);
            lop1.y = sys::ftq_buf_ptr(y1.as_mut_ptr().cast(), (rows * 4) as u64);
            assert_eq!(unsafe { sys::ftq_linear(ctx.raw(), &cmd, w.raw(), &lop1) }, sys::FTQ_OK);
            for r in 0..(rows as usize) {
                assert_eq!(
                    y_batch[(m as usize) * (rows as usize) + r].to_bits(),
                    y1[r].to_bits()
                );
            }
        }
    }

    #[test]
    fn test_e2m1_safe_encode_default_lut_routing() {
        let rows = 128u32;
        let cols = 128u32;
        let w_host: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.11).sin() * 0.5)
            .collect();

        let mut opts_unrot = EncodeOptions::default();
        opts_unrot.rate_q3 = 16;
        opts_unrot.lut_kind = sys::FTQ_LUT_E2M1_1024;
        opts_unrot.quality = sys::FTQ_QUALITY_FAST;
        opts_unrot.refine_iters = 1;
        let t_unrot = OwnedTensor::encode_f32(&w_host, rows, cols, &opts_unrot, None).unwrap();
        assert_eq!(t_unrot.fmt().lut_id, sys::FTQ_LUT_ID_E2M1_P1_UNROT);

        let mut opts_rot_lo = opts_unrot.clone();
        opts_rot_lo.rot_in = true;
        opts_rot_lo.rot_out = true;
        let t_rot_lo = OwnedTensor::encode_f32(&w_host, rows, cols, &opts_rot_lo, None).unwrap();
        assert_eq!(t_rot_lo.fmt().lut_id, sys::FTQ_LUT_ID_E2M1_P1_ROT_LO);

        let mut opts_rot_hi = opts_rot_lo.clone();
        opts_rot_hi.rate_q3 = 20;
        let t_rot_hi = OwnedTensor::encode_f32(&w_host, rows, cols, &opts_rot_hi, None).unwrap();
        assert_eq!(t_rot_hi.fmt().lut_id, sys::FTQ_LUT_ID_E2M1_P1_ROT);
    }
}
