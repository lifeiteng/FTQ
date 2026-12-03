// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

//! Raw C11 ABI bindings for `libftq` (FTQ v1.0).

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int, c_void};

pub type ftq_status = i32;

pub const FTQ_ABI_VERSION: u32 = 1;
pub const FTQ_FORMAT_VERSION: u32 = 1;
pub const FTQ_TILE_DIM: u32 = 16;
pub const FTQ_RATE_Q3_MIN: u16 = 8;
pub const FTQ_RATE_Q3_MAX: u16 = 64;

pub const FTQ_OK: ftq_status = 0;

pub const FTQ_F_ROT_IN_128: u32 = 1 << 0;
pub const FTQ_F_ROT_OUT_128: u32 = 1 << 1;
pub const FTQ_F_ROT_BOTH_128: u32 = FTQ_F_ROT_IN_128 | FTQ_F_ROT_OUT_128;
pub const FTQ_F_VAR_RATE: u32 = 1 << 2;
pub const FTQ_F_CUSTOM_LUT: u32 = 1 << 3;

pub const FTQ_LUT_INT8_1024: u8 = 0;
pub const FTQ_LUT_INT8_512: u8 = 1;
pub const FTQ_LUT_FP16_1024: u8 = 2;
pub const FTQ_LUT_FP16_512: u8 = 3;

pub const FTQ_LUT_ID_CUSTOM: u16 = 0;
pub const FTQ_LUT_ID_GAUSS_FIB: u16 = 1;

pub const FTQ_LUT_VER_CUSTOM: u16 = 0;
pub const FTQ_LUT_VER_V1: u16 = 1;

pub const FTQ_SCALE_FP16: u8 = 0;
pub const FTQ_SCALE_FP32: u8 = 1;

pub const FTQ_QUALITY_EXACT: u32 = 0;
pub const FTQ_QUALITY_BALANCED: u32 = 1;
pub const FTQ_QUALITY_FAST: u32 = 2;

pub const FTQ_WEIGHT_NONE: u32 = 0;
pub const FTQ_WEIGHT_DIAG: u32 = 1;
pub const FTQ_WEIGHT_LDLQ: u32 = 2;

pub const FTQ_DECODE_DEFAULT: u32 = 0;
pub const FTQ_DECODE_KEEP_ROTATED: u32 = 1 << 0;
pub const FTQ_DECODE_PADDED: u32 = 1 << 1;

pub const FTQ_DEQUANT_LOGICAL: u32 = 0;
pub const FTQ_DEQUANT_PADDED: u32 = 1 << 0;

pub const FTQ_CPU_SCALAR: u32 = 1 << 0;
pub const FTQ_CPU_NEON: u32 = 1 << 1;
pub const FTQ_CPU_AVX2: u32 = 1 << 2;
pub const FTQ_CPU_AVX512: u32 = 1 << 3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ftq_rate_spec {
    pub rate_q3: u16,
    pub nc: u8,
    pub fine_bits: u8,
    pub coarse_words: u32,
    pub fine_words: u32,
    pub tile_bytes: u32,
    pub default_delta: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ftq_format {
    pub struct_size: u32,
    pub abi_version: u32,
    pub rows: u32,
    pub cols: u32,
    pub flags: u32,
    pub rate_q3: u16,
    pub lut_kind: u8,
    pub scale_kind: u8,
    pub fine_delta: f32,
    pub lut_id: u16,
    pub lut_version: u16,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ftq_row_meta {
    pub byte_offset: u64,
    pub fine_delta: f32,
    pub rate_q3: u16,
    pub reserved: [u8; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_tensor {
    pub fmt: ftq_format,
    pub payload: *const u8,
    pub payload_bytes: u64,
    pub scales: *const c_void,
    pub scales_bytes: u64,
    pub lut: *const c_void,
    pub signs_in: *const u8,
    pub signs_out: *const u8,
    pub row_meta: *const ftq_row_meta,
}

pub type ftq_task_fn = Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32)>;
pub type ftq_parallel_for_fn = Option<unsafe extern "C" fn(*mut c_void, ftq_task_fn, *mut c_void, u32)>;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ftq_exec {
    pub ws: *mut c_void,
    pub ws_bytes: usize,
    pub pfor: ftq_parallel_for_fn,
    pub pfor_ctx: *mut c_void,
    pub n_workers: u32,
}

#[repr(C)]
pub struct ftq_pool {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_encode_opts {
    pub struct_size: u32,
    pub quality: u32,
    pub weight_kind: u32,
    pub fit_custom_lut: u32,
    pub weights_imp: *const f32,
    pub row_rates_q3: *const u16,
    pub sign_seed: u64,
    pub refine_iters: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_encode_out {
    pub payload: *mut u8,
    pub payload_cap: u64,
    pub payload_bytes: u64,
    pub scales: *mut c_void,
    pub scales_cap: u64,
    pub scales_bytes: u64,
    pub lut_out: *mut c_void,
    pub lut_cap: u64,
    pub signs_in: *mut u8,
    pub signs_in_cap: u64,
    pub signs_out: *mut u8,
    pub signs_out_cap: u64,
    pub row_meta: *mut ftq_row_meta,
    pub row_meta_cap: u64,
    pub fitted_fine_delta: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ftq_buffer_sizes {
    pub payload_bytes: u64,
    pub scales_bytes: u64,
    pub lut_bytes: u64,
    pub signs_in_bytes: u64,
    pub signs_out_bytes: u64,
    pub row_meta_entries: u64,
    pub padded_rows: u32,
    pub padded_cols: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_section_spans {
    pub payload: *const c_void,
    pub payload_bytes: u64,
    pub scales: *const c_void,
    pub scales_bytes: u64,
    pub lut: *const c_void,
    pub lut_bytes: u64,
    pub signs_in: *const c_void,
    pub signs_in_bytes: u64,
    pub signs_out: *const c_void,
    pub signs_out_bytes: u64,
    pub row_meta: *const c_void,
    pub row_meta_bytes: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ftq_blob_layout {
    pub fmt: ftq_format,
    pub blob_bytes: u64,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub scales_offset: u64,
    pub scales_bytes: u64,
    pub lut_offset: u64,
    pub lut_bytes: u64,
    pub signs_in_offset: u64,
    pub signs_in_bytes: u64,
    pub signs_out_offset: u64,
    pub signs_out_bytes: u64,
    pub row_meta_offset: u64,
    pub row_meta_bytes: u64,
    pub crc32: u32,
    pub flags_ext: u32,
}

extern "C" {
    pub fn ftq_abi_version() -> u32;
    pub fn ftq_version_string() -> *const c_char;
    pub fn ftq_cpu_features() -> u32;
    pub fn ftq_strerror(status: ftq_status) -> *const c_char;

    pub fn ftq_format_init(fmt: *mut ftq_format, rows: u32, cols: u32, rate_q3: u16);
    pub fn ftq_encode_opts_init(opts: *mut ftq_encode_opts);
    pub fn ftq_rate_info(rate_q3: u16, out_spec: *mut ftq_rate_spec) -> ftq_status;
    pub fn ftq_encode_sizes(
        fmt: *const ftq_format,
        row_rates_q3: *const u16,
        out_sizes: *mut ftq_buffer_sizes,
    ) -> ftq_status;
    pub fn ftq_builtin_lut_resolve(lut_kind: u8, lut_id: u16, lut_version: u16) -> *const c_void;

    pub fn ftq_pool_create(n_threads: u32, out_pool: *mut *mut ftq_pool) -> ftq_status;
    pub fn ftq_pool_destroy(pool: *mut ftq_pool);
    pub fn ftq_pool_parallel_for(
        pool: *mut c_void,
        fn_: ftq_task_fn,
        task_ctx: *mut c_void,
        n_items: u32,
    );

    pub fn ftq_encode_f32(
        fmt: *const ftq_format,
        opts: *const ftq_encode_opts,
        src: *const f32,
        src_row_stride_bytes: isize,
        out: *mut ftq_encode_out,
        exec: *const ftq_exec,
    ) -> ftq_status;

    pub fn ftq_decode_f32(
        tensor: *const ftq_tensor,
        tile_row_begin: u32,
        tile_row_end: u32,
        dst: *mut f32,
        dst_row_stride_bytes: isize,
        decode_flags: u32,
        exec: *const ftq_exec,
    ) -> ftq_status;

    pub fn ftq_decode_f16(
        tensor: *const ftq_tensor,
        tile_row_begin: u32,
        tile_row_end: u32,
        dst: *mut u16,
        dst_row_stride_bytes: isize,
        decode_flags: u32,
        exec: *const ftq_exec,
    ) -> ftq_status;

    pub fn ftq_dequant_i8(
        tensor: *const ftq_tensor,
        tile_row_begin: u32,
        tile_row_end: u32,
        dst_q8: *mut i8,
        dst_row_stride_bytes: isize,
        dst_row_scales: *mut f32,
        exec: *const ftq_exec,
    ) -> ftq_status;

    pub fn ftq_dequant_i8_ex(
        tensor: *const ftq_tensor,
        tile_row_begin: u32,
        tile_row_end: u32,
        dst_q8: *mut i8,
        dst_row_stride_bytes: isize,
        dst_row_scales: *mut f32,
        dequant_flags: u32,
        exec: *const ftq_exec,
    ) -> ftq_status;

    pub fn ftq_tensor_from_sections(
        fmt: *const ftq_format,
        spans: *const ftq_section_spans,
        out_tensor: *mut ftq_tensor,
    ) -> ftq_status;

    pub fn ftq_blob_parse_header(
        hdr64: *const u8,
        blob_bytes: u64,
        out_layout: *mut ftq_blob_layout,
    ) -> ftq_status;

    pub fn ftq_gemv_f32(
        tensor: *const ftq_tensor,
        x: *const f32,
        y: *mut f32,
        exec: *const ftq_exec,
    ) -> ftq_status;

    pub fn ftq_fwht128_f32(data: *mut f32, n_blocks: usize, packed_signs: *const u8, pre_sign: c_int);

    pub fn ftq_blob_size(tensor: *const ftq_tensor, out_bytes: *mut u64) -> ftq_status;
    pub fn ftq_blob_write(
        tensor: *const ftq_tensor,
        dst: *mut u8,
        dst_cap: u64,
        out_bytes: *mut u64,
    ) -> ftq_status;
    pub fn ftq_blob_read(blob: *const u8, blob_bytes: u64, out_tensor: *mut ftq_tensor) -> ftq_status;
}
