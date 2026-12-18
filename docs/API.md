# FTQ Public API Reference

## 1. C11 Core & Format API ([include/ftq/ftq_format.h](../include/ftq/ftq_format.h), [include/ftq/ftq.h](../include/ftq/ftq.h))

### Introspection, Format & Container Inspection (`ftq_format.h`)
- `uint32_t ftq_abi_version(void)` — Returns `FTQ_ABI_VERSION` (`2`). On-disk `"FTQ1"` wire artifacts remain frozen at `FTQ_FORMAT_VERSION` (`1`) with `FTQ1_WIRE_FORMAT_ABI_VERSION == 1`.
- `const char *ftq_version_string(void)` — Returns `"3.0.0"`.
- `uint32_t ftq_cpu_features(void)` — Bitmask of active runtime CPU ISAs (`FTQ_CPU_SCALAR`, `FTQ_CPU_NEON`, `FTQ_CPU_AVX2`, `FTQ_CPU_AVX512`, `FTQ_CPU_F16C`).
- `const char *ftq_strerror(ftq_status status)` — Human-readable error string for `FTQ_OK` and `FTQ_ERROR_*` codes.
- `ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec)` — Decomposes any `rate_q3 ∈ [8, 64]` (`1.000..8.000 bpw` @ `0.125` step) into `(nc, fine_bits, coarse_words, fine_words, tile_bytes, default_delta)`.
- `void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3)`
- `ftq_status ftq_format_validate(const ftq_format *fmt)`
- `ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3, ftq_buffer_sizes *out_sizes)` — A NULL schedule uses the nominal rate for every tile row, matching the encoder. Supply the actual schedule for exact variable-rate sizes.
- `ftq_encode_sizes_upper_bound(fmt, out_sizes)` — Header-only allocation helper. For an unknown variable-rate schedule, reserves payload capacity at 8 bpw for every tile row. Static sizes are unchanged.
- `ftq_blob_parse_header` / `ftq_blob_parse_header_bounded` / `ftq_moe_class_desc_from_header` — Header-only offset and MoE class parsers enabling zero-copy GPU wrapping of device-resident `.ftq` blobs.
- Bounded container inspection (`ftq_reader`, initialized via `ftq_reader_init_mem` or `ftq_reader_init_cb`):
  - `ftq_inspect_blob(reader, base_offset, inspect_flags, out_layout, out_hdr64)`
  - `ftq_inspect_span(reader, base_offset, n_matrices, expected_rows, expected_cols, fixed_stride_bytes, inspect_flags, out_info, out_offsets, offsets_cap_bytes, out_hdrs64, hdrs_cap_bytes)`
  - `ftq_inspect_bundle(reader, base_offset, n_parts, expected_shapes, require_same_class_mask, inspect_flags, out_info, out_hdrs64, hdrs_cap_bytes)`

### Unified Runtime Lifecycle, Buffers & Stateless Commands (`ftq.h`)
- **Contexts**: `ftq_ctx_create_cpu(cfg, &ctx)` (plus backend constructors below), `ftq_ctx_get_info(ctx, &info)`, `ftq_ctx_warmup(ctx)`, `ftq_ctx_destroy(ctx)`.
- **Buffer slices (`ftq_buf`)**: `ftq_buf_null()`, `ftq_buf_ptr(ptr, size_bytes)` (supports `FTQ_BUF_UNSIZED` on trusted CPU/CUDA raw pointers), `ftq_buf_slice(handle, offset, size_bytes)`, plus backend helpers (`ftq_buf_mtl`, `ftq_buf_vk`, `ftq_buf_wgpu`).
- **Stateless per-call commands (`ftq_cmd`)**: `ftq_cmd_cpu(pfor, pfor_ctx, n_workers, scratch)`, `ftq_cmd_cuda(...)`, `ftq_cmd_metal(...)`, `ftq_cmd_vulkan(...)`, `ftq_cmd_webgpu(...)`.
- **Cold weight & MoE table binding**:
  - `ftq_weight_bind(ctx, &desc, &w)` (or inline `ftq_weight_bind_blob`), `ftq_weight_get_info(w, &info)`, `ftq_weight_destroy(w)`.
  - `ftq_moe_table_create(ctx, &desc, &tbl)` (`FTQ_MOE_TABLE_STATIC` or multi-chunk `FTQ_MOE_TABLE_DYNAMIC`), `ftq_moe_table_update_slot`, `ftq_moe_table_evict_slot`, `ftq_moe_table_get_info(tbl, part, &info)`, `ftq_moe_table_destroy(tbl)`, and projection handle `ftq_proj(tbl, part)`.
- **Cold operation check & scratch sizing**:
  - `ftq_op_check(ctx, &arg, &req)` — Validates support using the same internal dispatch predicate, reports `selected_path` (`FTQ_PATH_*`), `capturable`, `extra_launches`, and exact `scratch_bytes` / `scratch_align`.

### 7 Unified Compute Verbs + CPU View Fast Path
1. `ftq_linear(ctx, cmd, w, op)` — Dense GEMV/GEMM (`FTQ_DTYPE_F32 | F16 | I8 | BLOCK_I8` inputs, `FTQ_DTYPE_F32 | F16` outputs, `prec_flags` `FTQ_PREC_F32` / `FTQ_PREC_ALLOW_FP16` / `FTQ_PREC_ALLOW_W8A8` / `FTQ_PREC_STRICT_I8`, optional `[row_begin, row_end)` slice, CPU scattered pointers, and optional `ftq_epilogue`).
2. `ftq_moe_routed(ctx, cmd, proj, op)` — Slot-indexed routed MoE (`FTQ_MOE_OUT_SLOTS` or `FTQ_MOE_OUT_WEIGHTED_REDUCE`, optional `expert_to_slot`, `FTQ_MOE_SKIP_MISSING`, `FTQ_MOE_KEEP_ROT_OUT`, `FTQ_MOE_MISSING_IS_ERROR`, optional sticky `status`, optional `ftq_epilogue`).
3. `ftq_moe_grouped(ctx, cmd, op)` — Pointer-driven CSR grouped MoE (`FTQ_ROUTE_DOMAIN_DEVICE_CSR` / `FTQ_ROUTE_DOMAIN_HOST_CSR`, `group_ptrs`, optional `gate_group_ptrs`, `group_starts`, `d_n_groups`, `entry_tok`, `entry_dst`, `weight_class`, optional `ftq_epilogue`).
4. `ftq_get_rows(ctx, cmd, w, op)` — Gather-decodes arbitrary `row_ids` into dense `F32`/`F16` rows for both `FTQ_FLAG_ROW_TILE` (`1×128`) and standard `16×16` tensors (default OOB zero-fill; `FTQ_GET_ROWS_STRICT_OOB` for strict OOB error/status).
5. `ftq_decode(ctx, cmd, w, op)` — Tile-range dequantization to `FTQ_DTYPE_F32`, `FTQ_DTYPE_F16`, or `FTQ_DTYPE_I8` (with explicit `FTQ_DOMAIN_LOGICAL` or `FTQ_DOMAIN_STORED`, `FTQ_DECODE_KEEP_ROTATED`, `FTQ_DECODE_PADDED`, and `dst_scales` for `I8`). Grid rows use `stored_row_scale / 64` and saturate to `[-127, 127]` by default; with `FTQ_VERIFY_I8_OVERFLOW=ON`, overflowing rows use `absmax / 127` (off-grid rows use that fallback in both builds).
6. `ftq_fwht128(ctx, cmd, op)` — Batched in-place 128-point FWHT (`FTQ_DTYPE_F32 | F16`, optional packed `signs` bits and `pre_sign`).
7. `ftq_quantize_act(ctx, cmd, op)` — Dynamic per-token symmetric INT8 activation quantization (`FTQ_DTYPE_F32 | F16` to `out_qx` + `out_scales`, optional `w_rot_ref` stored-domain rotation, populates `ftq_act_i8_desc`).
- `ftq_cpu_linear_view(w, w_gate, op, cmd)` — Direct CPU linear/dual-GLU path over borrowed `ftq_tensor` views without binding an `ftq_weight` (uses `cmd->scratch` when large enough, otherwise falls back to temporary host allocation).

### Epilogue Semantics (`ftq_epilogue`)
All backends enforce `Y = epilogue(W * X) + beta * Y_old` (`Y_old` is never read when `beta == 0.0f`).
- Dense and MoE epilogues support `FTQ_GLU_SWIGLU`, `FTQ_GLU_GEGLU`, `FTQ_GLU_GEGLU_ERF`, `FTQ_GLU_SWIGLU_OAI`, `FTQ_GLU_SWIGLU_CLAMP`, and `FTQ_GLU_SITU` (requires `FTQ_EPI_CUSTOM_ALPHA | FTQ_EPI_CUSTOM_LIMIT`), plus `FTQ_EPI_PACKED_GATE_UP` / `FTQ_EPI_PACKED_SWAPPED`, `FTQ_BIAS_BCAST` / `FTQ_BIAS_FULL` / `FTQ_BIAS_EXPERT`, and `FTQ_EPI_EXT_UP`.
- With `FTQ_EPI_EXT_UP`, the matrix computes the gate, `external_up` supplies the external up tensor (`bias_kind == FTQ_BIAS_NONE`, `gate_bias_kind == FTQ_BIAS_NONE`, `w_gate == NULL`, GLU enabled, and `FTQ_EPI_PACKED_GATE_UP` disabled). `external_up` uses FULL `[batch, rows]` layout and can alias the output at the same offset and stride.

### Host Codec, LUTs, Serialization & Thread Pool
- `void ftq_encode_opts_init(ftq_encode_opts *opts)`
- `ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt, const ftq_encode_opts *opts, uint32_t n_workers, size_t *out_bytes, size_t *out_align)`
- `size_t ftq_lut_byte_size(uint8_t lut_kind)` — Returns `2048` (`FTQ_LUT_INT8_1024`, default `< 5.500 bpw`), `1024` (`FTQ_LUT_INT8_512`), `4096` (`FTQ_LUT_FP16_1024`, default `>= 5.500 bpw`), or `2048` (`FTQ_LUT_FP16_512`). Callers passing a custom INT8 LUT at `rate_q3 >= 44` after `ftq_format_init` must set `fmt.lut_kind` explicitly (`ftq_format_init` selects default from `rate_q3`, including `FTQ_FLAG_VAR_RATE` tensors via base `fmt.rate_q3`).
- `const void *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version)` — Resolves a versioned built-in codebook pointer (e.g., `FTQ_LUT_ID_GAUSS_FIB`, `FTQ_LUT_VER_V1`); `ftq_tensor.lut` is always non-NULL in memory.
- `ftq_status ftq_encode_f32(const ftq_format *fmt, const ftq_encode_opts *opts, const float *src, ptrdiff_t src_row_stride_bytes, ftq_encode_out *out, const ftq_exec *exec)`
- `void ftq_fwht128_f32(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign)`
- `ftq_status ftq_tensor_validate` / `ftq_tensor_from_sections` — Length-checked zero-copy view constructor for Safetensors / GGUF / custom loaders.
- `ftq_status ftq_blob_size` / `ftq_blob_write` / `ftq_blob_read` / `ftq_blob_read_nocrc`
- `ftq_pool_create` / `ftq_pool_destroy` / `ftq_pool_parallel_for`

### Scale and fine-step refinement

The native encoder and both Python encoders default to **32 passes**. Set
`ftq_encode_opts.refine_iters` in C/C++, `EncodeOptions.refine_iters` in Rust,
or pass `refine_iters=2` to `ftq.encode` or `ftq.encode_torch` to reproduce
the former two-pass setting. Zero selects the current default. More passes
increase offline encoding time. The wire format and decoder are unchanged.

### Budgeted adaptive closure (CPU encoder)

Set `opts.quality = ftq_quality_adaptive(6)` before querying workspace and encoding.
C++ callers can pass the same value as the quality argument. Rust exposes
`sys::ftq_quality_adaptive(6)`. Presets `FTQ_QUALITY_ADAPTIVE_6` and
`FTQ_QUALITY_ADAPTIVE_32` select the same budgets. In Python use
`ftq.encode(weights, bpw=2, closure_budget=6)` with the default EXACT quality.
This option applies to the native CPU encoder only. The separate
`encode_torch` implementation does not use the CPU closure budget.

Budget zero selects unchanged EXACT. Values 2 through 32 cap extra passes per
tile after scale and fine-step refinement. Other budgets are invalid. One
reverse pass and one bounded forward pass are mandatory for nontrivial
searches. Every additional subset or fixed-state retry consumes one pass.
The encoder can stop early when the lower bounds cannot improve the best
closed cost. Workspace grows by 256 KiB per worker. The payload format,
decoder, and existing quality values are unchanged.

The solver searches the normalized, importance-weighted objective with pair
costs rounded down to multiples of 2^-40. Extreme costs outside its integer
range retain the EXACT path. A candidate must also improve the scaled,
weighted reconstruction error for this tile in the stored domain. With
rotations this includes transformed padding. With LDLQ the target includes
local error feedback, so this check does not guarantee a lower end-to-end
loss. Exhausting the budget provides no global optimality guarantee.

Importance values must be finite. Diagonal weights and the diagonal of an LDLQ Hessian must be nonnegative. The native and Torch encoders normalize the vector by a common power of two before substituting `1e-6` for exactly zero entries. Positive entries retain their normalized value down to the smallest normal FP32 value, which also serves as the lower bound on underflow. Unrotated padding has zero weight.

---

## 2. Backend Interop Headers

All GPU backends share the unified `ftq_weight`, `ftq_moe_table`, `ftq_op_check`, and 7 compute verbs in `ftq.h`; each backend header only exports context constructors, native handle queries, and inline `ftq_buf_*` / `ftq_cmd_*` helpers.

### Apple Metal ([include/ftq/ftq_metal.h](../include/ftq/ftq_metal.h))
- `ftq_ctx_create_metal(void *mtl_device, ftq_ctx **out_ctx)` (`NULL` uses default system `MTLDevice`)
- `ftq_metal_device(const ftq_ctx *ctx)` — Borrows `id<MTLDevice>`.
- Inline helpers: `ftq_buf_mtl(mtl_buf, offset, size_bytes)`, `ftq_cmd_metal(mtl_cmd_buf, mtl_compute_encoder, scratch, flags)` (pass `FTQ_CMD_MTL_CONCURRENT` for `MTLDispatchTypeConcurrent` encoders).

### NVIDIA CUDA ([include/ftq/ftq_cuda.h](../include/ftq/ftq_cuda.h))
- `ftq_ctx_create_cuda(int device_id, ftq_ctx **out_ctx)`
- Inline helper: `ftq_cmd_cuda(cuda_stream, scratch, flags)` (supports `FTQ_CMD_DEBUG_ASSERT_GRAPH` for CUDA Graph capture checks; device pointers are wrapped via `ftq_buf_ptr`).

### Cross-Platform Vulkan ([include/ftq/ftq_vulkan.h](../include/ftq/ftq_vulkan.h))
- `ftq_ctx_create_vulkan`, `ftq_ctx_create_vulkan_by_uuid`, `ftq_ctx_create_vulkan_with_device`, `ftq_vulkan_get_device_info`
- Reusable command-buffer encoder: `ftq_vk_encoder_create`, `ftq_vk_encoder_destroy`, `ftq_vk_encoder_begin`, `ftq_vk_encoder_set_scratch`, `ftq_vk_encoder_end`, `ftq_vk_encoder_retire`.
- Inline helpers: `ftq_buf_vk(vk_buf, offset, size_bytes)`, `ftq_cmd_vulkan(enc, scratch)`.

### WebGPU ([include/ftq/ftq_webgpu.h](../include/ftq/ftq_webgpu.h))
- `ftq_ctx_create_webgpu`, `ftq_ctx_create_webgpu_selected`, `ftq_ctx_create_webgpu_with_device`, `ftq_webgpu_device`, `ftq_webgpu_queue`, `ftq_webgpu_features`
- Inline helpers: `ftq_buf_wgpu(wgpu_buf, offset, size_bytes)`, `ftq_cmd_webgpu(enc, scratch)`.

### MoE Shared Hidden-Side Rotation & Weighted Reduction
- `ftq_moe_table_get_info` reports `FTQ_MOE_CAP_SHARED_ROT_IN` / `FTQ_MOE_CAP_SHARED_ROT_OUT` and exposes borrowed `shared_signs_in` / `shared_signs_out` buffers when expert rotation masks are byte-identical. `ftq_moe_routed` and `ftq_moe_grouped` run a single unique FWHT-128 per token when `shared_rot_in` is active, and `FTQ_MOE_KEEP_ROT_OUT` skips per-expert post-FWHT when `shared_rot_out` holds so callers can apply one post-combine FWHT.
- `FTQ_MOE_OUT_WEIGHTED_REDUCE` in `ftq_moe_routed` writes one row per token (`y_slot_stride_bytes == 0`, row stride in `y_token_stride_bytes`). Missing slots contribute zero, so an all-missing token receives the residual or zero. `FTQ_MOE_SKIP_MISSING` returns `FTQ_ERROR_UNSUPPORTED` with weighted reduce.
- Both Metal and CUDA weighted reduce require unrotated experts at one fixed rate. CUDA also requires at most 65,535 tokens, FP16 MMA eligibility, and a common device half2 LUT pointer across experts. Metal requires uniform LUT size, a half2 LUT pool of at most 65,536 bytes, and for 2, 3, 5, or 6 fine bits, a single built-in LUT. On `FTQ_ERROR_UNSUPPORTED`, use `FTQ_MOE_OUT_SLOTS` and reduce separately with missing slots zeroed.

---

## 3. C++17, Python & Rust Bindings
- **C++17 (`include/ftq/ftq.hpp`)**: Header-only RAII wrappers `ftq::Context`, `ftq::Weight`, `ftq::MoeTable`, `ftq::OwnedTensor`, `ftq::ThreadPool`, `ftq::Workspace`, and `ftq::Error`.
- **Python (`bindings/python/ftq`)**: `ftq.encode(W, bpw=..., row_tile=..., lut_kind=..., custom_lut=...)`, `ftq.encode_torch(W_torch, bpw=..., row_tile=..., custom_lut=...)` (optional `torch>=2.10` extra; PyTorch + Triton CUDA / MPS GPU encoder supporting FP32/BF16/FP16/FP8/MXFP4/NVFP4), `t.decode()`, `t.get_rows(row_ids, dtype="f32"|"f16")`, `t.gemv(x)`, `t.dequant_i8(padded=...)`, `ftq.SafetensorsWriter` (including `shared_signs_in`, `shared_signs_out`, `rotation_group` deduplication) / `ftq.FtqBlobWriter` / unified `ftq.open_reader(path)`, and reference `ftq.nn.FTQLinear`. Automatically releases the Python GIL during C calls.
  - `FTQLinear` checkpoints retain the original FTQ blob and optional bias. Legacy INT8-only checkpoints require the matching padded layout and rotation flags. A single CPU input uses native GEMV. Batch and GPU calls decode the logical matrix to FP32 and cache it by default (4 bytes per logical weight). Pass `cache_decoded=False` to release that matrix after each call. The cache is excluded from checkpoints.
  - FP4 inputs require one scale per packed block, with matching leading dimensions. The block size is 32 for MXFP4 and 16 for NVFP4. `blob_size_for_format` requires integer dimensions in the positive uint32 range.
- **Rust (`bindings/rust/ftq` & `ftq-sys`)**: `Context::cpu(...)`, `Weight`, `OwnedTensor::encode_f32(...)`, `OwnedTensor::to_blob()` (`Vec<u64>`, 8-byte aligned), `TensorView::from_blob_u64(...)`, `view.decode_f32(...)`, `view.decode_f16(...)`, `view.dequant_i8(decode_flags)`, `view.gemv_f32(...)`.
