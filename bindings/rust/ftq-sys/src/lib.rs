// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

//! Raw C11 ABI bindings for `libftq` (FTQ C11 ABI / FTQ1 Wire Format).

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_int, c_void};

pub type ftq_status = i32;
pub type ftq_rate_q3 = u16;

/* ========================================================================= */
/* Runtime ABI & FTQ1 Wire Constants                                         */
/* ========================================================================= */

pub const FTQ_ABI_VERSION: u32 = 1;
pub const FTQ_FORMAT_VERSION: u32 = 1;
pub const FTQ_VERSION_MAJOR: u32 = 0;
pub const FTQ_VERSION_MINOR: u32 = 1;
pub const FTQ_VERSION_PATCH: u32 = 0;

pub const FTQ1_WIRE_HEADER_SIZE: u32 = 64;
pub const FTQ1_WIRE_FORMAT_SIZE: u32 = 32;

pub const FTQ_TILE_DIM: u32 = 16;
pub const FTQ_TILE_WEIGHTS: u32 = 256;
pub const FTQ_ROW_TILE_COLS: u32 = 128;
pub const FTQ_TRELLIS_L: u32 = 16;
pub const FTQ_TRELLIS_V: u32 = 2;
pub const FTQ_FIB_HASH: u32 = 0x61C88647;
pub const FTQ_LUT_MAX_ENTRIES: u32 = 1024;
pub const FTQ_LUT_FIB1024: u32 = 1024;
pub const FTQ_LUT_FIB512: u32 = 512;
pub const FTQ_FWHT_BLOCK: u32 = 128;

pub const FTQ_RATE_Q3_MIN: u16 = 8;
pub const FTQ_RATE_Q3_MAX: u16 = 64;
pub const FTQ_FINE_BITS_MAX: u32 = 6;
pub const FTQ_MAGIC_U32: u32 = 0x31515446;

/* ========================================================================= */
/* Status / Error Codes                                                      */
/* ========================================================================= */

pub const FTQ_OK: ftq_status = 0;
pub const FTQ_ERROR_INVALID_ARG: ftq_status = -1;
pub const FTQ_ERROR_ABI_MISMATCH: ftq_status = -2;
pub const FTQ_ERROR_BAD_RATE: ftq_status = -3;
pub const FTQ_ERROR_BAD_SHAPE: ftq_status = -4;
pub const FTQ_ERROR_BUFFER_TOO_SMALL: ftq_status = -5;
pub const FTQ_ERROR_BAD_ALIGNMENT: ftq_status = -6;
pub const FTQ_ERROR_CORRUPT: ftq_status = -7;
pub const FTQ_ERROR_UNSUPPORTED: ftq_status = -8;
pub const FTQ_ERROR_OUT_OF_MEMORY: ftq_status = -9;
pub const FTQ_ERROR_BACKEND: ftq_status = -10;
pub const FTQ_ERROR_IO: ftq_status = -11;
pub const FTQ_ERROR_CAPTURE_UNSAFE: ftq_status = -12;
pub const FTQ_ERROR_SCRATCH_TOO_SMALL: ftq_status = -13;
pub const FTQ_ERROR_STALE_GENERATION: ftq_status = -14;
pub const FTQ_ERROR_CLASS_MISMATCH: ftq_status = -15;

/* ========================================================================= */
/* Wire Format Constants & Flags                                             */
/* ========================================================================= */

pub const FTQ_FLAG_ROT_IN_128: u32 = 1 << 0;
pub const FTQ_FLAG_ROT_OUT_128: u32 = 1 << 1;
pub const FTQ_FLAG_ROT_BOTH_128: u32 = FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128;
pub const FTQ_FLAG_VAR_RATE: u32 = 1 << 2;
pub const FTQ_FLAG_CUSTOM_LUT: u32 = 1 << 3;
pub const FTQ_FLAG_ROW_TILE: u32 = 1 << 4;
pub const FTQ_FLAG_PASSTHROUGH: u32 = 1 << 5;
pub const FTQ_HAS_ROW_TILE: u32 = 1;
pub const FTQ_HAS_PASSTHROUGH: u32 = 1;
pub const FTQ_HAS_PACKED_E2M1_LUT: u32 = 1;

pub const FTQ_LUT_INT8_1024: u8 = 0;
pub const FTQ_LUT_INT8_512: u8 = 1;
pub const FTQ_LUT_FP16_1024: u8 = 2;
pub const FTQ_LUT_FP16_512: u8 = 3;
pub const FTQ_LUT_E2M1_1024: u8 = 4;
pub const FTQ_LUT_DEFAULT: u8 = 0xFF;
pub const FTQ_DEFAULT_REFINE_ITERS: u32 = 32;
pub const FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3: u16 = 44;
pub const FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3: u16 = 19;
pub const FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3: u16 = 0;

pub const fn ftq_default_lut_kind_for(flags: u32, rate_q3: u16) -> u8 {
    if rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 {
        return FTQ_LUT_FP16_1024;
    }
    let e2m1_max = if (flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) != 0 {
        FTQ_DEFAULT_E2M1_ROT_MAX_RATE_Q3
    } else {
        FTQ_DEFAULT_E2M1_UNROT_MAX_RATE_Q3
    };
    if rate_q3 >= FTQ_RATE_Q3_MIN && rate_q3 <= e2m1_max {
        FTQ_LUT_E2M1_1024
    } else {
        FTQ_LUT_INT8_1024
    }
}

pub const fn ftq_default_lut_kind(rate_q3: u16) -> u8 {
    ftq_default_lut_kind_for(0, rate_q3)
}

pub const FTQ_LUT_ID_CUSTOM: u16 = 0;
pub const FTQ_LUT_ID_GAUSS_FIB: u16 = 1;
pub const FTQ_LUT_ID_E2M1_S150: u16 = 2;
pub const FTQ_LUT_ID_E2M1_R165: u16 = 3;
pub const FTQ_LUT_ID_E2M1_P1_ROT: u16 = 4;
pub const FTQ_LUT_ID_E2M1_P1_UNROT: u16 = 5;
pub const FTQ_LUT_ID_E2M1_P1_ROT_LO: u16 = 6;

pub const FTQ_LUT_VER_CUSTOM: u16 = 0;
pub const FTQ_LUT_VER_V1: u16 = 1;

pub const fn ftq_default_lut_id(lut_kind: u8, flags: u32, rate_q3: u16) -> u16 {
    if (flags & FTQ_FLAG_CUSTOM_LUT) != 0 {
        return FTQ_LUT_ID_CUSTOM;
    }
    if lut_kind == FTQ_LUT_E2M1_1024 {
        if (flags & (FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_ROT_OUT_128)) != 0 {
            return if rate_q3 > 0 && rate_q3 <= 18 {
                FTQ_LUT_ID_E2M1_P1_ROT_LO
            } else {
                FTQ_LUT_ID_E2M1_P1_ROT
            };
        }
        return FTQ_LUT_ID_E2M1_P1_UNROT;
    }
    FTQ_LUT_ID_GAUSS_FIB
}

#[inline]
pub fn ftq_format_set_flags(fmt: &mut ftq_format, flags: u32) {
    if (fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0 || (flags & FTQ_FLAG_PASSTHROUGH) != 0 {
        return;
    }
    let on_default_kind = fmt.lut_kind == ftq_default_lut_kind_for(fmt.flags, fmt.rate_q3);
    let on_default_id = fmt.lut_id == FTQ_LUT_ID_CUSTOM
        || fmt.lut_id == ftq_default_lut_id(fmt.lut_kind, fmt.flags, fmt.rate_q3);
    fmt.flags = flags;
    if on_default_kind && on_default_id {
        fmt.lut_kind = ftq_default_lut_kind_for(flags, fmt.rate_q3);
    }
    if (flags & FTQ_FLAG_CUSTOM_LUT) != 0 {
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    } else if on_default_id || (fmt.lut_kind != FTQ_LUT_E2M1_1024 && fmt.lut_id > FTQ_LUT_ID_GAUSS_FIB) {
        fmt.lut_id = ftq_default_lut_id(fmt.lut_kind, flags, fmt.rate_q3);
        fmt.lut_version = FTQ_LUT_VER_V1;
    }
}

#[inline]
pub fn ftq_format_set_lut_kind(fmt: &mut ftq_format, lut_kind: u8) {
    if (fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0 {
        return;
    }
    fmt.lut_kind = lut_kind;
    if (fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0 {
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
    } else {
        fmt.lut_id = ftq_default_lut_id(lut_kind, fmt.flags, fmt.rate_q3);
        fmt.lut_version = FTQ_LUT_VER_V1;
    }
}

pub const FTQ_SCALE_FP16: u8 = 0;
pub const FTQ_SCALE_FP32: u8 = 1;
pub const FTQ_SCALE_E8M0: u8 = 2;
pub const FTQ_SCALE_FP8_E4M3: u8 = 3;

pub const FTQ_PT_E2M1_MXFP4: u8 = 0x10;
pub const FTQ_PT_E2M1_NVFP4_MUL: u8 = 0x11;
pub const FTQ_PT_E2M1_NVFP4_DIV: u8 = 0x12;
pub const FTQ_PT_E4M3_FP8: u8 = 0x20;

pub const FTQ_QUALITY_EXACT: u32 = 0;
pub const FTQ_QUALITY_BALANCED: u32 = 1;
pub const FTQ_QUALITY_FAST: u32 = 2;
pub const FTQ_QUALITY_ADAPTIVE_6: u32 = 0x10006;
pub const FTQ_QUALITY_ADAPTIVE_32: u32 = 0x10020;

pub const fn ftq_quality_adaptive(budget: u32) -> u32 {
    match budget {
        0 => FTQ_QUALITY_EXACT,
        2..=32 => 0x10000 + budget,
        _ => u32::MAX,
    }
}

pub const FTQ_WEIGHT_NONE: u32 = 0;
pub const FTQ_WEIGHT_DIAG: u32 = 1;
pub const FTQ_WEIGHT_LDLQ: u32 = 2;

pub const FTQ_CPU_SCALAR: u32 = 1 << 0;
pub const FTQ_CPU_NEON: u32 = 1 << 1;
pub const FTQ_CPU_AVX2: u32 = 1 << 2;
pub const FTQ_CPU_AVX512: u32 = 1 << 3;
pub const FTQ_CPU_F16C: u32 = 1 << 4;

/* ========================================================================= */
/* Backends, Dtypes, Domains, Precision & Ops                                */
/* ========================================================================= */

pub const FTQ_BACKEND_CPU: u32 = 1;
pub const FTQ_BACKEND_CUDA: u32 = 2;
pub const FTQ_BACKEND_METAL: u32 = 3;
pub const FTQ_BACKEND_VULKAN: u32 = 4;
pub const FTQ_BACKEND_WEBGPU: u32 = 5;

pub const FTQ_DTYPE_NONE: u32 = 0;
pub const FTQ_DTYPE_F32: u32 = 1;
pub const FTQ_DTYPE_F16: u32 = 2;
pub const FTQ_DTYPE_I8: u32 = 3;
pub const FTQ_DTYPE_BLOCK_I8: u32 = 4;
pub const FTQ_DTYPE_I32: u32 = 5;
pub const FTQ_DTYPE_U32: u32 = 6;

pub const FTQ_DOMAIN_LOGICAL: u32 = 0;
pub const FTQ_DOMAIN_STORED: u32 = 1;

pub const FTQ_PREC_F32: u32 = 0;
pub const FTQ_PREC_ALLOW_FP16: u32 = 1 << 0;
pub const FTQ_PREC_ALLOW_W8A8: u32 = 1 << 1;
pub const FTQ_PREC_STRICT_I8: u32 = 1 << 2;

pub const FTQ_EXEC_MODE_SHIFT: u32 = 4;
pub const FTQ_EXEC_MODE_MASK: u32 = 3 << FTQ_EXEC_MODE_SHIFT;
pub const FTQ_EXEC_AUTO: u32 = 0 << FTQ_EXEC_MODE_SHIFT;
pub const FTQ_EXEC_DECODE: u32 = 1 << FTQ_EXEC_MODE_SHIFT;
pub const FTQ_EXEC_PREFILL: u32 = 2 << FTQ_EXEC_MODE_SHIFT;

pub const fn ftq_exec_mode(prec_flags: u32) -> u32 {
    prec_flags & FTQ_EXEC_MODE_MASK
}

pub const FTQ_OP_LINEAR: u32 = 1;
pub const FTQ_OP_MOE_ROUTED: u32 = 2;
pub const FTQ_OP_MOE_GROUPED: u32 = 3;
pub const FTQ_OP_GET_ROWS: u32 = 4;
pub const FTQ_OP_DECODE: u32 = 5;
pub const FTQ_OP_FWHT128: u32 = 6;
pub const FTQ_OP_QUANTIZE_ACT: u32 = 7;
pub const FTQ_OP_ENCODE: u32 = 8;

pub const FTQ_BUF_UNSIZED: u64 = u64::MAX;

pub const FTQ_CMD_DEFAULT: u32 = 0;
pub const FTQ_CMD_MTL_CONCURRENT: u32 = 1 << 0;
pub const FTQ_CMD_DEBUG_ASSERT_GRAPH: u32 = 1 << 1;

pub const FTQ_CAP_W8A8: u32 = 1 << 0;
pub const FTQ_CAP_FP16_MMA: u32 = 1 << 1;
pub const FTQ_CAP_UMA: u32 = 1 << 2;
pub const FTQ_CAP_MOE_DYNAMIC: u32 = 1 << 3;
pub const FTQ_CAP_MOE_GROUPED: u32 = 1 << 4;
pub const FTQ_CAP_MOE_WEIGHTED_REDUCE: u32 = 1 << 5;
pub const FTQ_CAP_EPILOGUE: u32 = 1 << 6;
pub const FTQ_CAP_GRAPH_CAPTURE_SAFE: u32 = 1 << 7;

pub const FTQ_BIND_DEFAULT: u32 = 0;
pub const FTQ_BIND_VERIFY_CRC: u32 = 1 << 0;
pub const FTQ_BIND_COPY: u32 = 1 << 1;
pub const FTQ_BIND_FROM_SECTIONS: u32 = 1 << 2;
pub const FTQ_BIND_FROM_HOST_TENSOR: u32 = 1 << 3;

pub const FTQ_WEIGHT_CAP_W8A8_ELIGIBLE: u32 = 1 << 0;
pub const FTQ_WEIGHT_CAP_FP16_SAFE: u32 = 1 << 1;
pub const FTQ_WEIGHT_CAP_ROW_TILE: u32 = 1 << 2;
pub const FTQ_WEIGHT_CAP_PASSTHROUGH: u32 = 1 << 3;
pub const FTQ_WEIGHT_CAP_PT_EXACT_I8: u32 = 1 << 4;
pub const FTQ_WEIGHT_CAP_PT_APPROX_W8A8: u32 = 1 << 5;

pub const FTQ_MOE_TABLE_STATIC: u32 = 0;
pub const FTQ_MOE_TABLE_DYNAMIC: u32 = 1;

pub const FTQ_MOE_TABLE_OPT_PT_W8A8: u32 = 1 << 0;

pub const FTQ_MOE_CAP_W8A8_ELIGIBLE: u32 = 1 << 0;
pub const FTQ_MOE_CAP_PACKED_GLU_PREFILL: u32 = 1 << 1;
pub const FTQ_MOE_CAP_SHARED_ROT_IN: u32 = 1 << 2;
pub const FTQ_MOE_CAP_SHARED_ROT_OUT: u32 = 1 << 3;
pub const FTQ_MOE_CAP_WEIGHTED_REDUCE: u32 = 1 << 4;
pub const FTQ_MOE_CAP_DYNAMIC: u32 = 1 << 5;

pub const FTQ_MAX_BUNDLE_PARTS: usize = 8;

pub const FTQ_INSPECT_DEFAULT: u32 = 0;
pub const FTQ_INSPECT_VERIFY_CRC: u32 = 1 << 0;
pub const FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE: u32 = 1 << 1;
pub const FTQ_INSPECT_REQUIRE_UNIFORM_CLASS: u32 = 1 << 2;

pub const FTQ_GLU_NONE: u32 = 0;
pub const FTQ_GLU_SWIGLU: u32 = 1;
pub const FTQ_GLU_GEGLU: u32 = 2;
pub const FTQ_GLU_GEGLU_ERF: u32 = 3;
pub const FTQ_GLU_SWIGLU_OAI: u32 = 4;
pub const FTQ_GLU_SWIGLU_CLAMP: u32 = 5;
pub const FTQ_GLU_SITU: u32 = 6;

pub const FTQ_EPI_DEFAULT: u32 = 0;
pub const FTQ_EPI_PACKED_GATE_UP: u32 = 1 << 0;
pub const FTQ_EPI_PACKED_SWAPPED: u32 = 1 << 1;
pub const FTQ_EPI_EXT_UP: u32 = 1 << 2;
pub const FTQ_EPI_CUSTOM_ALPHA: u32 = 1 << 3;
pub const FTQ_EPI_CUSTOM_LIMIT: u32 = 1 << 4;

pub const FTQ_BIAS_NONE: u32 = 0;
pub const FTQ_BIAS_BCAST: u32 = 1;
pub const FTQ_BIAS_FULL: u32 = 2;
pub const FTQ_BIAS_EXPERT: u32 = 3;

pub const FTQ_MOE_OUT_SLOTS: u32 = 0;
pub const FTQ_MOE_OUT_WEIGHTED_REDUCE: u32 = 1;

pub const FTQ_MOE_DEFAULT: u32 = 0;
pub const FTQ_MOE_SKIP_MISSING: u32 = 1 << 0;
pub const FTQ_MOE_KEEP_ROT_OUT: u32 = 1 << 1;
pub const FTQ_MOE_MISSING_IS_ERROR: u32 = 1 << 2;

pub const FTQ_MOE_STATUS_BAD_HEADER: u32 = 1 << 0;
pub const FTQ_MOE_STATUS_CLASS_MISMATCH: u32 = 1 << 1;
pub const FTQ_MOE_STATUS_OOB_INDEX: u32 = 1 << 2;
pub const FTQ_MOE_STATUS_MISSING_SLOT: u32 = 1 << 3;

pub const FTQ_ROUTE_DOMAIN_DEVICE_CSR: u32 = 0;
pub const FTQ_ROUTE_DOMAIN_HOST_CSR: u32 = 1;

pub const FTQ_GET_ROWS_DEFAULT: u32 = 0;
pub const FTQ_GET_ROWS_STRICT_OOB: u32 = 1 << 0;

pub const FTQ_DECODE_DEFAULT: u32 = 0;
pub const FTQ_DECODE_KEEP_ROTATED: u32 = 1 << 0;
pub const FTQ_DECODE_PADDED: u32 = 1 << 1;

pub const FTQ_PATH_F32: u32 = 1;
pub const FTQ_PATH_FP16_MMA: u32 = 2;
pub const FTQ_PATH_W8A8_MMA: u32 = 3;
pub const FTQ_PATH_PACKED_GLU: u32 = 4;
pub const FTQ_PATH_WEIGHTED_REDUCE: u32 = 5;
pub const FTQ_PATH_GROUPED_CSR: u32 = 6;
pub const FTQ_PATH_ROW_TILE: u32 = 7;
pub const FTQ_PATH_PASSTHROUGH_F32: u32 = 8;
pub const FTQ_PATH_PASSTHROUGH_FP16_MMA: u32 = 9;
pub const FTQ_PATH_PASSTHROUGH_W8A8_MMA: u32 = 10;
pub const FTQ_PATH_PASSTHROUGH_NATIVE: u32 = 11;

/* ========================================================================= */
/* Opaque Handles                                                            */
/* ========================================================================= */

#[repr(C)]
pub struct ftq_ctx {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ftq_weight {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ftq_moe_table {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ftq_pool {
    _private: [u8; 0],
}

/* ========================================================================= */
/* Core Value Types & Wire POD Structures                                    */
/* ========================================================================= */

pub type ftq_task_fn = Option<unsafe extern "C" fn(*mut c_void, u32, u32, u32)>;
pub type ftq_parallel_for_fn = Option<unsafe extern "C" fn(*mut c_void, ftq_task_fn, *mut c_void, u32)>;
pub type ftq_read_at_fn = Option<unsafe extern "C" fn(*mut c_void, u64, *mut c_void, u64) -> ftq_status>;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ftq_buf {
    pub handle: u64,
    pub offset: u64,
    pub size: u64,
}

pub const fn ftq_buf_null() -> ftq_buf {
    ftq_buf { handle: 0, offset: 0, size: 0 }
}

#[inline]
pub fn ftq_buf_ptr(p: *const c_void, size_bytes: u64) -> ftq_buf {
    if p.is_null() {
        ftq_buf_null()
    } else {
        ftq_buf { handle: p as usize as u64, offset: 0, size: size_bytes }
    }
}

pub const fn ftq_buf_slice(handle: u64, offset: u64, size_bytes: u64) -> ftq_buf {
    if handle == 0 {
        ftq_buf_null()
    } else {
        ftq_buf { handle, offset, size: size_bytes }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ftq_cmd {
    pub struct_size: u32,
    pub backend: u32,
    pub flags: u32,
    pub n_workers: u32,
    pub stream: u64,
    pub encoder: u64,
    pub scratch: ftq_buf,
    pub pfor: ftq_parallel_for_fn,
    pub pfor_ctx: *mut c_void,
}

impl Default for ftq_cmd {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            backend: 0,
            flags: 0,
            n_workers: 0,
            stream: 0,
            encoder: 0,
            scratch: ftq_buf_null(),
            pfor: None,
            pfor_ctx: core::ptr::null_mut(),
        }
    }
}

#[inline]
pub fn ftq_cmd_cpu(
    pfor: ftq_parallel_for_fn,
    pfor_ctx: *mut c_void,
    n_workers: u32,
    scratch: ftq_buf,
) -> ftq_cmd {
    ftq_cmd {
        struct_size: core::mem::size_of::<ftq_cmd>() as u32,
        backend: FTQ_BACKEND_CPU,
        flags: FTQ_CMD_DEFAULT,
        n_workers: if n_workers == 0 { 1 } else { n_workers },
        stream: 0,
        encoder: 0,
        scratch,
        pfor,
        pfor_ctx,
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_cpu_cfg {
    pub struct_size: u32,
    pub n_threads: u32,
    pub flags: u32,
    pub reserved: u32,
}

impl Default for ftq_cpu_cfg {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            n_threads: 0,
            flags: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_ctx_info {
    pub struct_size: u32,
    pub abi_version: u32,
    pub backend: u32,
    pub caps: u32,
    pub cpu_simd: u32,
    pub reserved: u32,
    pub min_buf_align: u64,
    pub max_buf_range: u64,
    pub device_name: [c_char; 128],
}

impl Default for ftq_ctx_info {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            abi_version: FTQ_ABI_VERSION,
            backend: 0,
            caps: 0,
            cpu_simd: 0,
            reserved: 0,
            min_buf_align: 0,
            max_buf_range: 0,
            device_name: [0; 128],
        }
    }
}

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

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ftq_moe_class_desc {
    pub struct_size: u32,
    pub rows: u32,
    pub cols: u32,
    pub flags: u32,
    pub rate_q3: u16,
    pub lut_kind: u8,
    pub scale_kind: u8,
    pub lut_id: u16,
    pub lut_version: u16,
    pub reserved: [u32; 2],
}

impl Default for ftq_moe_class_desc {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            rows: 0,
            cols: 0,
            flags: 0,
            rate_q3: 32,
            lut_kind: FTQ_LUT_INT8_1024,
            scale_kind: FTQ_SCALE_FP16,
            lut_id: FTQ_LUT_ID_GAUSS_FIB,
            lut_version: FTQ_LUT_VER_V1,
            reserved: [0; 2],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ftq_reader {
    pub struct_size: u32,
    pub reserved: u32,
    pub base: *const u8,
    pub byte_len: u64,
    pub read_at: ftq_read_at_fn,
    pub read_ctx: *mut c_void,
}

impl Default for ftq_reader {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            reserved: 0,
            base: core::ptr::null(),
            byte_len: 0,
            read_at: None,
            read_ctx: core::ptr::null_mut(),
        }
    }
}

#[inline]
pub fn ftq_reader_mem(bytes: &[u8]) -> ftq_reader {
    ftq_reader {
        struct_size: core::mem::size_of::<ftq_reader>() as u32,
        reserved: 0,
        base: bytes.as_ptr(),
        byte_len: bytes.len() as u64,
        read_at: None,
        read_ctx: core::ptr::null_mut(),
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_span_info {
    pub struct_size: u32,
    pub n_matrices: u32,
    pub rows: u32,
    pub cols: u32,
    pub is_uniform_stride: u32,
    pub is_uniform_class: u32,
    pub uniform_stride: u64,
    pub total_bytes: u64,
    pub common_class: ftq_moe_class_desc,
}

impl Default for ftq_span_info {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            n_matrices: 0,
            rows: 0,
            cols: 0,
            is_uniform_stride: 0,
            is_uniform_class: 0,
            uniform_stride: 0,
            total_bytes: 0,
            common_class: ftq_moe_class_desc::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ftq_part_shape {
    pub rows: u32,
    pub cols: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_bundle_info {
    pub struct_size: u32,
    pub n_parts: u32,
    pub uniform_class_mask: u32,
    pub reserved: u32,
    pub total_bytes: u64,
    pub part_offsets: [u64; FTQ_MAX_BUNDLE_PARTS],
    pub part_layouts: [ftq_blob_layout; FTQ_MAX_BUNDLE_PARTS],
    pub part_classes: [ftq_moe_class_desc; FTQ_MAX_BUNDLE_PARTS],
}

impl Default for ftq_bundle_info {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            n_parts: 0,
            uniform_class_mask: 0,
            reserved: 0,
            total_bytes: 0,
            part_offsets: [0; FTQ_MAX_BUNDLE_PARTS],
            part_layouts: [ftq_blob_layout::default(); FTQ_MAX_BUNDLE_PARTS],
            part_classes: [ftq_moe_class_desc::default(); FTQ_MAX_BUNDLE_PARTS],
        }
    }
}

/* ========================================================================= */
/* Weight Binding, MoE Tables & Op Descriptors                               */
/* ========================================================================= */

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_sections {
    pub struct_size: u32,
    pub reserved: u32,
    pub payload: ftq_buf,
    pub tile_row_pitch_bytes: u64,
    pub scales: ftq_buf,
    pub lut: ftq_buf,
    pub signs_in: ftq_buf,
    pub signs_out: ftq_buf,
    pub row_meta: ftq_buf,
}

impl Default for ftq_sections {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            reserved: 0,
            payload: ftq_buf_null(),
            tile_row_pitch_bytes: 0,
            scales: ftq_buf_null(),
            lut: ftq_buf_null(),
            signs_in: ftq_buf_null(),
            signs_out: ftq_buf_null(),
            row_meta: ftq_buf_null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_weight_bind_desc {
    pub struct_size: u32,
    pub flags: u32,
    pub blob: ftq_buf,
    pub host_hdr64: *const u8,
    pub fmt: *const ftq_format,
    pub sections: *const ftq_sections,
    pub host_tensor: *const ftq_tensor,
    pub generation: u64,
}

impl Default for ftq_weight_bind_desc {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            flags: FTQ_BIND_DEFAULT,
            blob: ftq_buf_null(),
            host_hdr64: core::ptr::null(),
            fmt: core::ptr::null(),
            sections: core::ptr::null(),
            host_tensor: core::ptr::null(),
            generation: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_weight_info {
    pub struct_size: u32,
    pub backend: u32,
    pub padded_rows: u32,
    pub padded_cols: u32,
    pub caps: u32,
    pub reserved: u32,
    pub generation: u64,
    pub fmt: ftq_format,
    pub signs_in: ftq_buf,
    pub signs_out: ftq_buf,
}

impl Default for ftq_weight_info {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            backend: 0,
            padded_rows: 0,
            padded_cols: 0,
            caps: 0,
            reserved: 0,
            generation: 0,
            fmt: ftq_format::default(),
            signs_in: ftq_buf_null(),
            signs_out: ftq_buf_null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_projection {
    pub table: *const ftq_moe_table,
    pub part: u32,
    pub reserved: u32,
}

impl Default for ftq_projection {
    fn default() -> Self {
        Self { table: core::ptr::null(), part: 0, reserved: 0 }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_moe_part_desc {
    pub struct_size: u32,
    pub reserved: u32,
    pub base: ftq_buf,
    pub offset: u64,
    pub stride_bytes: u64,
    pub cls: ftq_moe_class_desc,
}

impl Default for ftq_moe_part_desc {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            reserved: 0,
            base: ftq_buf_null(),
            offset: 0,
            stride_bytes: 0,
            cls: ftq_moe_class_desc::default(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_moe_table_desc {
    pub struct_size: u32,
    pub mode: u32,
    pub n_slots: u32,
    pub n_parts: u32,
    pub n_chunks: u32,
    pub flags: u32,
    pub parts: *const ftq_moe_part_desc,
    pub host_headers64: *const u8,
    pub chunks: *const ftq_buf,
    pub generation: u64,
}

impl Default for ftq_moe_table_desc {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            mode: FTQ_MOE_TABLE_STATIC,
            n_slots: 0,
            n_parts: 1,
            n_chunks: 0,
            flags: 0,
            parts: core::ptr::null(),
            host_headers64: core::ptr::null(),
            chunks: core::ptr::null(),
            generation: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_slot_part_span {
    pub struct_size: u32,
    pub chunk_index: u32,
    pub byte_offset: u64,
    pub max_blob_bytes: u64,
    pub hdr64: *const u8,
}

impl Default for ftq_slot_part_span {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            chunk_index: 0,
            byte_offset: 0,
            max_blob_bytes: 0,
            hdr64: core::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_slot_update_report {
    pub struct_size: u32,
    pub failed_part_index: u32,
    pub part_status: [ftq_status; FTQ_MAX_BUNDLE_PARTS],
    pub slot_quarantined: u32,
    pub reserved: u32,
}

impl Default for ftq_slot_update_report {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            failed_part_index: u32::MAX,
            part_status: [0; FTQ_MAX_BUNDLE_PARTS],
            slot_quarantined: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_moe_table_info {
    pub struct_size: u32,
    pub n_slots: u32,
    pub n_parts: u32,
    pub is_dynamic: u32,
    pub caps: u32,
    pub rows: u32,
    pub cols: u32,
    pub reserved: u32,
    pub generation: u64,
    pub shared_signs_in: ftq_buf,
    pub shared_signs_out: ftq_buf,
}

impl Default for ftq_moe_table_info {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            n_slots: 0,
            n_parts: 0,
            is_dynamic: 0,
            caps: 0,
            rows: 0,
            cols: 0,
            reserved: 0,
            generation: 0,
            shared_signs_in: ftq_buf_null(),
            shared_signs_out: ftq_buf_null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_act_i8_desc {
    pub struct_size: u32,
    pub domain: u32,
    pub group_size: u32,
    pub scale_kind: u32,
    pub q_row_stride_bytes: u64,
    pub scale_row_stride_bytes: u64,
}

impl Default for ftq_act_i8_desc {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            domain: FTQ_DOMAIN_LOGICAL,
            group_size: 0,
            scale_kind: FTQ_SCALE_FP32 as u32,
            q_row_stride_bytes: 0,
            scale_row_stride_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_act_block_i8_desc {
    pub struct_size: u32,
    pub block_elems: u32,
    pub block_bytes: u32,
    pub scale_offset: u32,
    pub scale_dtype: u32,
    pub data_offset: u32,
}

impl Default for ftq_act_block_i8_desc {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            block_elems: 32,
            block_bytes: 36,
            scale_offset: 0,
            scale_dtype: FTQ_DTYPE_F16,
            data_offset: 4,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_epilogue {
    pub struct_size: u32,
    pub glu_op: u32,
    pub flags: u32,
    pub bias_kind: u32,
    pub gate_bias_kind: u32,
    pub bias_dtype: u32,
    pub glu_alpha: f32,
    pub glu_limit: f32,
    pub w_gate: *const ftq_weight,
    pub gate_proj: ftq_projection,
    pub bias: ftq_buf,
    pub gate_bias: ftq_buf,
    pub external_up: ftq_buf,
    pub bias_row_stride_bytes: u64,
    pub bias_token_stride_bytes: u64,
    pub gate_bias_row_stride_bytes: u64,
    pub gate_bias_token_stride_bytes: u64,
    pub external_up_row_stride_bytes: u64,
}

impl Default for ftq_epilogue {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            glu_op: FTQ_GLU_NONE,
            flags: FTQ_EPI_DEFAULT,
            bias_kind: FTQ_BIAS_NONE,
            gate_bias_kind: FTQ_BIAS_NONE,
            bias_dtype: FTQ_DTYPE_F32,
            glu_alpha: 0.0,
            glu_limit: 0.0,
            w_gate: core::ptr::null(),
            gate_proj: ftq_projection::default(),
            bias: ftq_buf_null(),
            gate_bias: ftq_buf_null(),
            external_up: ftq_buf_null(),
            bias_row_stride_bytes: 0,
            bias_token_stride_bytes: 0,
            gate_bias_row_stride_bytes: 0,
            gate_bias_token_stride_bytes: 0,
            external_up_row_stride_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_linear_op {
    pub struct_size: u32,
    pub batch: u32,
    pub x_dtype: u32,
    pub y_dtype: u32,
    pub prec_flags: u32,
    pub x_domain: u32,
    pub row_begin: u32,
    pub row_end: u32,
    pub is_scattered: u32,
    pub beta: f32,
    pub x: ftq_buf,
    pub x_scales: ftq_buf,
    pub y: ftq_buf,
    pub act_i8: *const ftq_act_i8_desc,
    pub act_block_i8: *const ftq_act_block_i8_desc,
    pub x_ptrs: *const *const f32,
    pub y_ptrs: *const *mut f32,
    pub x_row_stride_bytes: u64,
    pub y_row_stride_bytes: u64,
    pub epilogue: *const ftq_epilogue,
}

impl Default for ftq_linear_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            batch: 0,
            x_dtype: FTQ_DTYPE_F32,
            y_dtype: FTQ_DTYPE_F32,
            prec_flags: FTQ_PREC_F32,
            x_domain: FTQ_DOMAIN_LOGICAL,
            row_begin: 0,
            row_end: 0,
            is_scattered: 0,
            beta: 0.0,
            x: ftq_buf_null(),
            x_scales: ftq_buf_null(),
            y: ftq_buf_null(),
            act_i8: core::ptr::null(),
            act_block_i8: core::ptr::null(),
            x_ptrs: core::ptr::null(),
            y_ptrs: core::ptr::null(),
            x_row_stride_bytes: 0,
            y_row_stride_bytes: 0,
            epilogue: core::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_moe_routed_op {
    pub struct_size: u32,
    pub n_tokens: u32,
    pub top_k: u32,
    pub n_x_slots: u32,
    pub n_logical_experts: u32,
    pub x_dtype: u32,
    pub y_dtype: u32,
    pub prec_flags: u32,
    pub output_mode: u32,
    pub flags: u32,
    pub row_begin: u32,
    pub row_end: u32,
    pub beta: f32,
    pub reserved: u32,
    pub ids: ftq_buf,
    pub expert_to_slot: ftq_buf,
    pub x: ftq_buf,
    pub y: ftq_buf,
    pub probs: ftq_buf,
    pub residual: ftq_buf,
    pub status: ftq_buf,
    pub act_block_i8: *const ftq_act_block_i8_desc,
    pub ids_slot_stride_bytes: u64,
    pub ids_token_stride_bytes: u64,
    pub x_slot_stride_bytes: u64,
    pub x_token_stride_bytes: u64,
    pub y_slot_stride_bytes: u64,
    pub y_token_stride_bytes: u64,
    pub probs_slot_stride_bytes: u64,
    pub probs_token_stride_bytes: u64,
    pub residual_row_stride_bytes: u64,
    pub epilogue: *const ftq_epilogue,
}

impl Default for ftq_moe_routed_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            n_tokens: 0,
            top_k: 0,
            n_x_slots: 1,
            n_logical_experts: 0,
            x_dtype: FTQ_DTYPE_F32,
            y_dtype: FTQ_DTYPE_F32,
            prec_flags: FTQ_PREC_F32,
            output_mode: FTQ_MOE_OUT_SLOTS,
            flags: FTQ_MOE_DEFAULT,
            row_begin: 0,
            row_end: 0,
            beta: 0.0,
            reserved: 0,
            ids: ftq_buf_null(),
            expert_to_slot: ftq_buf_null(),
            x: ftq_buf_null(),
            y: ftq_buf_null(),
            probs: ftq_buf_null(),
            residual: ftq_buf_null(),
            status: ftq_buf_null(),
            act_block_i8: core::ptr::null(),
            ids_slot_stride_bytes: 0,
            ids_token_stride_bytes: 0,
            x_slot_stride_bytes: 0,
            x_token_stride_bytes: 0,
            y_slot_stride_bytes: 0,
            y_token_stride_bytes: 0,
            probs_slot_stride_bytes: 0,
            probs_token_stride_bytes: 0,
            residual_row_stride_bytes: 0,
            epilogue: core::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_moe_grouped_op {
    pub struct_size: u32,
    pub max_groups: u32,
    pub max_entries: u32,
    pub grid_groups: u32,
    pub host_n_groups: u32,
    pub x_rows: u32,
    pub y_rows: u32,
    pub x_dtype: u32,
    pub y_dtype: u32,
    pub prec_flags: u32,
    pub flags: u32,
    pub route_mem_domain: u32,
    pub row_begin: u32,
    pub row_end: u32,
    pub is_scattered: u32,
    pub beta: f32,
    pub weight_class: ftq_moe_class_desc,
    pub blob_offset_bytes: u64,
    pub gate_blob_offset_bytes: u64,
    pub group_ptrs: ftq_buf,
    pub gate_group_ptrs: ftq_buf,
    pub group_starts: ftq_buf,
    pub d_n_groups: ftq_buf,
    pub entry_tok: ftq_buf,
    pub entry_dst: ftq_buf,
    pub x: ftq_buf,
    pub y: ftq_buf,
    pub status: ftq_buf,
    pub act_block_i8: *const ftq_act_block_i8_desc,
    pub x_ptrs: *const *const f32,
    pub y_ptrs: *const *mut f32,
    pub x_row_stride_bytes: u64,
    pub y_row_stride_bytes: u64,
    pub epilogue: *const ftq_epilogue,
}

impl Default for ftq_moe_grouped_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            max_groups: 0,
            max_entries: 0,
            grid_groups: 0,
            host_n_groups: 0,
            x_rows: 0,
            y_rows: 0,
            x_dtype: FTQ_DTYPE_F32,
            y_dtype: FTQ_DTYPE_F32,
            prec_flags: FTQ_PREC_F32,
            flags: FTQ_MOE_DEFAULT,
            route_mem_domain: FTQ_ROUTE_DOMAIN_DEVICE_CSR,
            row_begin: 0,
            row_end: 0,
            is_scattered: 0,
            beta: 0.0,
            weight_class: ftq_moe_class_desc::default(),
            blob_offset_bytes: 0,
            gate_blob_offset_bytes: 0,
            group_ptrs: ftq_buf_null(),
            gate_group_ptrs: ftq_buf_null(),
            group_starts: ftq_buf_null(),
            d_n_groups: ftq_buf_null(),
            entry_tok: ftq_buf_null(),
            entry_dst: ftq_buf_null(),
            x: ftq_buf_null(),
            y: ftq_buf_null(),
            status: ftq_buf_null(),
            act_block_i8: core::ptr::null(),
            x_ptrs: core::ptr::null(),
            y_ptrs: core::ptr::null(),
            x_row_stride_bytes: 0,
            y_row_stride_bytes: 0,
            epilogue: core::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_get_rows_op {
    pub struct_size: u32,
    pub n_rows: u32,
    pub dst_dtype: u32,
    pub flags: u32,
    pub row_ids: ftq_buf,
    pub dst: ftq_buf,
    pub status: ftq_buf,
    pub dst_row_stride_bytes: u64,
}

impl Default for ftq_get_rows_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            n_rows: 0,
            dst_dtype: FTQ_DTYPE_F32,
            flags: FTQ_GET_ROWS_DEFAULT,
            row_ids: ftq_buf_null(),
            dst: ftq_buf_null(),
            status: ftq_buf_null(),
            dst_row_stride_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_decode_op {
    pub struct_size: u32,
    pub tile_row_begin: u32,
    pub tile_row_end: u32,
    pub dst_dtype: u32,
    pub domain: u32,
    pub flags: u32,
    pub dst: ftq_buf,
    pub dst_scales: ftq_buf,
    pub dst_row_stride_bytes: u64,
}

impl Default for ftq_decode_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            tile_row_begin: 0,
            tile_row_end: 0,
            dst_dtype: FTQ_DTYPE_F32,
            domain: FTQ_DOMAIN_LOGICAL,
            flags: FTQ_DECODE_DEFAULT,
            dst: ftq_buf_null(),
            dst_scales: ftq_buf_null(),
            dst_row_stride_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_fwht128_op {
    pub struct_size: u32,
    pub dtype: u32,
    pub batch: u32,
    pub padded_width: u32,
    pub pre_sign: i32,
    pub reserved: u32,
    pub data: ftq_buf,
    pub signs: ftq_buf,
}

impl Default for ftq_fwht128_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            dtype: FTQ_DTYPE_F32,
            batch: 0,
            padded_width: 0,
            pre_sign: 0,
            reserved: 0,
            data: ftq_buf_null(),
            signs: ftq_buf_null(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_quantize_act_op {
    pub struct_size: u32,
    pub batch: u32,
    pub cols: u32,
    pub x_dtype: u32,
    pub w_rot_ref: *const ftq_weight,
    pub x: ftq_buf,
    pub out_qx: ftq_buf,
    pub out_scales: ftq_buf,
    pub x_row_stride_bytes: u64,
    pub out_act_desc: *mut ftq_act_i8_desc,
}

impl Default for ftq_quantize_act_op {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            batch: 0,
            cols: 0,
            x_dtype: FTQ_DTYPE_F32,
            w_rot_ref: core::ptr::null(),
            x: ftq_buf_null(),
            out_qx: ftq_buf_null(),
            out_scales: ftq_buf_null(),
            x_row_stride_bytes: 0,
            out_act_desc: core::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_op_check_arg {
    pub struct_size: u32,
    pub op_kind: u32,
    pub weight: *const ftq_weight,
    pub moe_proj: ftq_projection,
    pub op_desc: *const c_void,
    pub is_concurrent: u32,
    pub reserved: u32,
}

impl Default for ftq_op_check_arg {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            op_kind: 0,
            weight: core::ptr::null(),
            moe_proj: ftq_projection::default(),
            op_desc: core::ptr::null(),
            is_concurrent: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct ftq_op_requirements {
    pub struct_size: u32,
    pub supported: u32,
    pub reject_reason: ftq_status,
    pub selected_path: u32,
    pub capturable: u32,
    pub extra_launches: u32,
    pub scratch_bytes: u64,
    pub scratch_align: u64,
    pub internal_scratch_bytes: u64,
}

impl Default for ftq_op_requirements {
    fn default() -> Self {
        Self {
            struct_size: core::mem::size_of::<Self>() as u32,
            supported: 0,
            reject_reason: FTQ_OK,
            selected_path: 0,
            capturable: 0,
            extra_launches: 0,
            scratch_bytes: 0,
            scratch_align: 0,
            internal_scratch_bytes: 0,
        }
    }
}

/* ========================================================================= */
/* Compile-Time C11 ABI Layout Assertions                                    */
/* ========================================================================= */

const _: () = {
    assert!(core::mem::size_of::<ftq_format>() == 32);
    assert!(core::mem::size_of::<ftq_row_meta>() == 16);
    assert!(core::mem::size_of::<ftq_moe_class_desc>() == 32);
    assert!(core::mem::size_of::<ftq_reader>() == 40);
    assert!(core::mem::size_of::<ftq_part_shape>() == 8);
    assert!(core::mem::size_of::<ftq_buf>() == 24);
    assert!(core::mem::size_of::<ftq_cmd>() == 72);
    assert!(core::mem::size_of::<ftq_act_i8_desc>() == 32);
    assert!(core::mem::size_of::<ftq_act_block_i8_desc>() == 24);
};

/* ========================================================================= */
/* C11 ABI Extern Entry Points                                               */
/* ========================================================================= */

pub unsafe fn ftq_encode_opts_init(opts: *mut ftq_encode_opts) {
    if opts.is_null() {
        return;
    }
    *opts = ftq_encode_opts {
        struct_size: core::mem::size_of::<ftq_encode_opts>() as u32,
        quality: FTQ_QUALITY_EXACT,
        weight_kind: FTQ_WEIGHT_NONE,
        fit_custom_lut: 0,
        weights_imp: core::ptr::null(),
        row_rates_q3: core::ptr::null(),
        sign_seed: 0x243F6A8885A308D3u64,
        refine_iters: FTQ_DEFAULT_REFINE_ITERS,
        reserved: 0,
    };
}

#[inline]
pub const fn ftq_format_is_passthrough(fmt: &ftq_format) -> bool {
    (fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0
}

#[inline]
pub const fn ftq_format_resolve_lut(fmt: &mut ftq_format) {
    if ftq_format_is_passthrough(fmt) {
        return;
    }
    if (fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0 {
        fmt.lut_id = FTQ_LUT_ID_CUSTOM;
        fmt.lut_version = FTQ_LUT_VER_CUSTOM;
        return;
    }
    if fmt.lut_id == FTQ_LUT_ID_CUSTOM {
        fmt.lut_id = ftq_default_lut_id(fmt.lut_kind, fmt.flags, fmt.rate_q3);
    }
    if fmt.lut_version == FTQ_LUT_VER_CUSTOM {
        fmt.lut_version = FTQ_LUT_VER_V1;
    }
}

#[inline]
pub fn ftq_format_pt_kind(fmt: &ftq_format) -> u8 {
    if ftq_format_is_passthrough(fmt) { fmt.lut_kind } else { 0 }
}

#[inline]
pub fn ftq_format_pt_block_rows(fmt: &ftq_format) -> u16 {
    if ftq_format_is_passthrough(fmt) { fmt.lut_id } else { 0 }
}

#[inline]
pub fn ftq_format_pt_block_cols(fmt: &ftq_format) -> u16 {
    if ftq_format_is_passthrough(fmt) { fmt.lut_version } else { 0 }
}

#[inline]
pub fn ftq_format_pt_global_scale(fmt: &ftq_format) -> f32 {
    if ftq_format_is_passthrough(fmt) { fmt.fine_delta } else { 0.0 }
}

#[inline]
pub fn ftq_format_init_mxfp4(fmt: &mut ftq_format, rows: u32, cols: u32) {
    *fmt = ftq_format {
        struct_size: FTQ1_WIRE_FORMAT_SIZE,
        abi_version: FTQ_ABI_VERSION,
        rows,
        cols,
        flags: FTQ_FLAG_PASSTHROUGH,
        rate_q3: 32,
        lut_kind: FTQ_PT_E2M1_MXFP4,
        scale_kind: FTQ_SCALE_E8M0,
        fine_delta: 0.0,
        lut_id: 1,
        lut_version: 32,
    };
}

#[inline]
pub fn ftq_format_init_nvfp4_mul(fmt: &mut ftq_format, rows: u32, cols: u32, global_mul: f32) {
    *fmt = ftq_format {
        struct_size: FTQ1_WIRE_FORMAT_SIZE,
        abi_version: FTQ_ABI_VERSION,
        rows,
        cols,
        flags: FTQ_FLAG_PASSTHROUGH,
        rate_q3: 32,
        lut_kind: FTQ_PT_E2M1_NVFP4_MUL,
        scale_kind: FTQ_SCALE_FP8_E4M3,
        fine_delta: global_mul,
        lut_id: 1,
        lut_version: 16,
    };
}

#[inline]
pub fn ftq_format_init_nvfp4_div(fmt: &mut ftq_format, rows: u32, cols: u32, global_div: f32) {
    *fmt = ftq_format {
        struct_size: FTQ1_WIRE_FORMAT_SIZE,
        abi_version: FTQ_ABI_VERSION,
        rows,
        cols,
        flags: FTQ_FLAG_PASSTHROUGH,
        rate_q3: 32,
        lut_kind: FTQ_PT_E2M1_NVFP4_DIV,
        scale_kind: FTQ_SCALE_FP8_E4M3,
        fine_delta: global_div,
        lut_id: 1,
        lut_version: 16,
    };
}

#[inline]
pub fn ftq_format_init_mxfp8(fmt: &mut ftq_format, rows: u32, cols: u32) {
    *fmt = ftq_format {
        struct_size: FTQ1_WIRE_FORMAT_SIZE,
        abi_version: FTQ_ABI_VERSION,
        rows,
        cols,
        flags: FTQ_FLAG_PASSTHROUGH,
        rate_q3: 64,
        lut_kind: FTQ_PT_E4M3_FP8,
        scale_kind: FTQ_SCALE_E8M0,
        fine_delta: 0.0,
        lut_id: 1,
        lut_version: 32,
    };
}

#[inline]
pub fn ftq_format_init_fp8(
    fmt: &mut ftq_format,
    rows: u32,
    cols: u32,
    scale_kind: u8,
    block_rows: u16,
    block_cols: u16,
) {
    *fmt = ftq_format {
        struct_size: FTQ1_WIRE_FORMAT_SIZE,
        abi_version: FTQ_ABI_VERSION,
        rows,
        cols,
        flags: FTQ_FLAG_PASSTHROUGH,
        rate_q3: 64,
        lut_kind: FTQ_PT_E4M3_FP8,
        scale_kind,
        fine_delta: 0.0,
        lut_id: block_rows,
        lut_version: block_cols,
    };
}

#[inline]
pub fn ftq_moe_class_desc_init_passthrough(
    desc: &mut ftq_moe_class_desc,
    rows: u32,
    cols: u32,
    pt_kind: u8,
    scale_kind: u8,
    block_rows: u16,
    block_cols: u16,
) {
    *desc = ftq_moe_class_desc {
        struct_size: core::mem::size_of::<ftq_moe_class_desc>() as u32,
        rows,
        cols,
        flags: FTQ_FLAG_PASSTHROUGH,
        rate_q3: if pt_kind == FTQ_PT_E4M3_FP8 { 64 } else { 32 },
        lut_kind: pt_kind,
        scale_kind,
        lut_id: block_rows,
        lut_version: block_cols,
        reserved: [0; 2],
    };
}

extern "C" {
    pub fn ftq_abi_version() -> u32;
    pub fn ftq_version_string() -> *const c_char;
    pub fn ftq_cpu_features() -> u32;
    pub fn ftq_strerror(status: ftq_status) -> *const c_char;

    pub fn ftq_format_init(fmt: *mut ftq_format, rows: u32, cols: u32, rate_q3: u16);
    pub fn ftq_rate_info(rate_q3: u16, out_spec: *mut ftq_rate_spec) -> ftq_status;
    pub fn ftq_pt_class_validate(
        rows: u32,
        cols: u32,
        flags: u32,
        rate_q3: u16,
        pt_kind: u8,
        scale_kind: u8,
        block_rows: u16,
        block_cols: u16,
    ) -> ftq_status;
    pub fn ftq_format_validate(fmt: *const ftq_format) -> ftq_status;
    pub fn ftq_encode_sizes(
        fmt: *const ftq_format,
        row_rates_q3: *const u16,
        out_sizes: *mut ftq_buffer_sizes,
    ) -> ftq_status;

    pub fn ftq_ctx_create_cpu(cfg: *const ftq_cpu_cfg, out_ctx: *mut *mut ftq_ctx) -> ftq_status;
    pub fn ftq_ctx_destroy(ctx: *mut ftq_ctx);
    pub fn ftq_ctx_get_info(ctx: *const ftq_ctx, out_info: *mut ftq_ctx_info) -> ftq_status;
    pub fn ftq_ctx_warmup(ctx: *mut ftq_ctx) -> ftq_status;

    pub fn ftq_weight_bind(
        ctx: *mut ftq_ctx,
        desc: *const ftq_weight_bind_desc,
        out_w: *mut *mut ftq_weight,
    ) -> ftq_status;
    pub fn ftq_weight_get_info(w: *const ftq_weight, out_info: *mut ftq_weight_info) -> ftq_status;
    pub fn ftq_weight_destroy(w: *mut ftq_weight);

    pub fn ftq_moe_table_create(
        ctx: *mut ftq_ctx,
        desc: *const ftq_moe_table_desc,
        out_tbl: *mut *mut ftq_moe_table,
    ) -> ftq_status;
    pub fn ftq_moe_table_update_slot(
        tbl: *mut ftq_moe_table,
        slot: u32,
        generation: u64,
        parts: *const ftq_slot_part_span,
        n_parts: u32,
        out_report: *mut ftq_slot_update_report,
    ) -> ftq_status;
    pub fn ftq_moe_table_evict_slot(
        tbl: *mut ftq_moe_table,
        slot: u32,
        generation: u64,
        out_report: *mut ftq_slot_update_report,
    ) -> ftq_status;
    pub fn ftq_moe_table_get_info(
        tbl: *const ftq_moe_table,
        part: u32,
        out_info: *mut ftq_moe_table_info,
    ) -> ftq_status;
    pub fn ftq_moe_table_destroy(tbl: *mut ftq_moe_table);

    pub fn ftq_op_check(
        ctx: *const ftq_ctx,
        arg: *const ftq_op_check_arg,
        out_req: *mut ftq_op_requirements,
    ) -> ftq_status;

    pub fn ftq_linear(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        w: *const ftq_weight,
        op: *const ftq_linear_op,
    ) -> ftq_status;
    pub fn ftq_moe_routed(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        proj: ftq_projection,
        op: *const ftq_moe_routed_op,
    ) -> ftq_status;
    pub fn ftq_moe_grouped(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        op: *const ftq_moe_grouped_op,
    ) -> ftq_status;
    pub fn ftq_get_rows(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        w: *const ftq_weight,
        op: *const ftq_get_rows_op,
    ) -> ftq_status;
    pub fn ftq_decode(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        w: *const ftq_weight,
        op: *const ftq_decode_op,
    ) -> ftq_status;
    pub fn ftq_fwht128(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        op: *const ftq_fwht128_op,
    ) -> ftq_status;
    pub fn ftq_quantize_act(
        ctx: *mut ftq_ctx,
        cmd: *const ftq_cmd,
        op: *const ftq_quantize_act_op,
    ) -> ftq_status;
    pub fn ftq_cpu_get_rows_view(w: *const ftq_tensor, op: *const ftq_get_rows_op, cmd: *const ftq_cmd) -> ftq_status;
    pub fn ftq_cpu_decode_view(w: *const ftq_tensor, op: *const ftq_decode_op, cmd: *const ftq_cmd) -> ftq_status;
    pub fn ftq_cpu_linear_view(
        w: *const ftq_tensor,
        w_gate: *const ftq_tensor,
        op: *const ftq_linear_op,
        cmd: *const ftq_cmd,
    ) -> ftq_status;

    pub fn ftq_workspace_size(
        op: u32,
        fmt: *const ftq_format,
        opts: *const ftq_encode_opts,
        n_workers: u32,
        out_bytes: *mut usize,
        out_align: *mut usize,
    ) -> ftq_status;

    pub fn ftq_builtin_lut_int8_1024() -> *const i8;
    pub fn ftq_builtin_lut_int8_512() -> *const i8;
    pub fn ftq_builtin_lut_fp16_1024() -> *const u16;
    pub fn ftq_builtin_lut_fp16_512() -> *const u16;
    pub fn ftq_builtin_lut_e2m1_1024() -> *const u8;
    pub fn ftq_builtin_lut_resolve(lut_kind: u8, lut_id: u16, lut_version: u16) -> *const c_void;
    pub fn ftq_builtin_lut_int8_scale() -> f32;
    pub fn ftq_lut_byte_size(lut_kind: u8) -> usize;

    pub fn ftq_tensor_validate(tensor: *const ftq_tensor) -> ftq_status;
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
    pub fn ftq_blob_parse_header_bounded(
        hdr64: *const c_void,
        max_bytes: u64,
        out_layout: *mut ftq_blob_layout,
    ) -> ftq_status;
    pub fn ftq_moe_class_desc_from_header(
        hdr64: *const u8,
        out_desc: *mut ftq_moe_class_desc,
    ) -> ftq_status;

    pub fn ftq_inspect_blob(
        reader: *const ftq_reader,
        base_offset: u64,
        inspect_flags: u32,
        out_layout: *mut ftq_blob_layout,
        out_hdr64: *mut u8,
    ) -> ftq_status;
    pub fn ftq_inspect_span(
        reader: *const ftq_reader,
        base_offset: u64,
        n_matrices: u32,
        expected_rows: u32,
        expected_cols: u32,
        fixed_stride_bytes: u64,
        inspect_flags: u32,
        out_info: *mut ftq_span_info,
        out_offsets: *mut u64,
        offsets_cap_bytes: u64,
        out_hdrs64: *mut u8,
        hdrs_cap_bytes: u64,
    ) -> ftq_status;
    pub fn ftq_inspect_bundle(
        reader: *const ftq_reader,
        base_offset: u64,
        n_parts: u32,
        expected_shapes: *const ftq_part_shape,
        require_same_class_mask: u32,
        inspect_flags: u32,
        out_info: *mut ftq_bundle_info,
        out_hdrs64: *mut u8,
        hdrs_cap_bytes: u64,
    ) -> ftq_status;

    pub fn ftq_blob_size(tensor: *const ftq_tensor, out_bytes: *mut u64) -> ftq_status;
    pub fn ftq_blob_write(
        tensor: *const ftq_tensor,
        dst: *mut u8,
        dst_cap: u64,
        out_bytes: *mut u64,
    ) -> ftq_status;
    pub fn ftq_blob_read(blob: *const u8, blob_bytes: u64, out_tensor: *mut ftq_tensor) -> ftq_status;
    pub fn ftq_blob_read_nocrc(blob: *const u8, blob_bytes: u64, out_tensor: *mut ftq_tensor) -> ftq_status;

    pub fn ftq_encode_f32(
        fmt: *const ftq_format,
        opts: *const ftq_encode_opts,
        src: *const f32,
        src_row_stride_bytes: isize,
        out: *mut ftq_encode_out,
        exec: *const ftq_exec,
    ) -> ftq_status;
    pub fn ftq_fwht128_f32(data: *mut f32, n_blocks: usize, packed_signs: *const u8, pre_sign: c_int);

    pub fn ftq_pool_create(n_threads: u32, out_pool: *mut *mut ftq_pool) -> ftq_status;
    pub fn ftq_pool_destroy(pool: *mut ftq_pool);
    pub fn ftq_pool_parallel_for(
        pool: *mut c_void,
        fn_: ftq_task_fn,
        task_ctx: *mut c_void,
        n_items: u32,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn c11_abi_layout_sizes() {
        assert_eq!(size_of::<ftq_buf>(), 24);
        assert_eq!(size_of::<ftq_cmd>(), 72);
        assert_eq!(size_of::<ftq_reader>(), 40);
        assert_eq!(size_of::<ftq_act_i8_desc>(), 32);
        assert_eq!(size_of::<ftq_act_block_i8_desc>(), 24);
        assert_eq!(size_of::<ftq_format>(), 32);
        assert_eq!(size_of::<ftq_row_meta>(), 16);
        assert_eq!(size_of::<ftq_moe_class_desc>(), 32);
        assert_eq!(size_of::<ftq_part_shape>(), 8);
    }

    #[test]
    fn e2m1_lut_constants_and_resolution() {
        assert_eq!(FTQ_HAS_PACKED_E2M1_LUT, 1);
        assert_eq!(FTQ_LUT_E2M1_1024, 4);
        assert_eq!(FTQ_LUT_ID_E2M1_S150, 2);
        assert_eq!(FTQ_LUT_ID_E2M1_R165, 3);
        assert_eq!(FTQ_LUT_ID_E2M1_P1_ROT, 4);
        assert_eq!(FTQ_LUT_ID_E2M1_P1_UNROT, 5);
        assert_eq!(FTQ_LUT_ID_E2M1_P1_ROT_LO, 6);

        assert_eq!(
            ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_CUSTOM_LUT | FTQ_FLAG_ROT_IN_128, 16),
            FTQ_LUT_ID_CUSTOM
        );
        assert_eq!(ftq_default_lut_id(FTQ_LUT_E2M1_1024, 0, 16), FTQ_LUT_ID_E2M1_P1_UNROT);
        assert_eq!(
            ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_IN_128, 18),
            FTQ_LUT_ID_E2M1_P1_ROT_LO
        );
        assert_eq!(
            ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_OUT_128, 19),
            FTQ_LUT_ID_E2M1_P1_ROT
        );
        assert_eq!(
            ftq_default_lut_id(FTQ_LUT_E2M1_1024, FTQ_FLAG_ROT_BOTH_128, 0),
            FTQ_LUT_ID_E2M1_P1_ROT
        );
        assert_eq!(ftq_default_lut_id(FTQ_LUT_INT8_1024, FTQ_FLAG_ROT_IN_128, 16), FTQ_LUT_ID_GAUSS_FIB);

        const RESOLVED_LO: ftq_format = {
            let mut f = ftq_format {
                struct_size: FTQ1_WIRE_FORMAT_SIZE,
                abi_version: FTQ_ABI_VERSION,
                rows: 128,
                cols: 128,
                flags: FTQ_FLAG_ROT_IN_128,
                rate_q3: 16,
                lut_kind: FTQ_LUT_E2M1_1024,
                scale_kind: FTQ_SCALE_FP16,
                fine_delta: 0.0,
                lut_id: 0,
                lut_version: 0,
            };
            ftq_format_resolve_lut(&mut f);
            f
        };
        assert_eq!(RESOLVED_LO.lut_id, FTQ_LUT_ID_E2M1_P1_ROT_LO);
        assert_eq!(RESOLVED_LO.lut_version, FTQ_LUT_VER_V1);

        let mut custom = RESOLVED_LO;
        custom.flags |= FTQ_FLAG_CUSTOM_LUT;
        ftq_format_resolve_lut(&mut custom);
        assert_eq!(custom.lut_id, FTQ_LUT_ID_CUSTOM);
        assert_eq!(custom.lut_version, FTQ_LUT_VER_CUSTOM);

        unsafe {
            assert_eq!(ftq_lut_byte_size(FTQ_LUT_E2M1_1024), 1024);
            let p_default = ftq_builtin_lut_e2m1_1024();
            assert!(!p_default.is_null());
            let p_id1 = ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, FTQ_LUT_ID_GAUSS_FIB, FTQ_LUT_VER_V1)
                as *const u8;
            assert_eq!(p_default, p_id1);
            for lid in FTQ_LUT_ID_GAUSS_FIB..=FTQ_LUT_ID_E2M1_P1_ROT_LO {
                let p = ftq_builtin_lut_resolve(FTQ_LUT_E2M1_1024, lid, FTQ_LUT_VER_V1) as *const u8;
                assert!(!p.is_null(), "lut_id {} returned null", lid);
                let slice = core::slice::from_raw_parts(p, 1024);
                assert!(slice.iter().all(|&b| (b & 0x88) == 0));
            }
        }
    }
}
