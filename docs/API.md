# FTQ Public API Reference

## 1. C11 Core & Format API ([include/ftq/ftq_format.h](../include/ftq/ftq_format.h), [include/ftq/ftq.h](../include/ftq/ftq.h))

### Introspection, Format & Container Inspection (`ftq_format.h`)
- `uint32_t ftq_abi_version(void)` — Returns `FTQ_ABI_VERSION` (`1`). On-disk `"FTQ1"` wire artifacts use `FTQ_FORMAT_VERSION` (`1`).
- `const char *ftq_version_string(void)` — Returns `"0.1.0"`.
- `uint32_t ftq_cpu_features(void)` — Bitmask of active runtime CPU ISAs (`FTQ_CPU_SCALAR`, `FTQ_CPU_NEON`, `FTQ_CPU_AVX2`, `FTQ_CPU_AVX512`, `FTQ_CPU_F16C`).
- `const char *ftq_strerror(ftq_status status)` — Human-readable error string for `FTQ_OK` and `FTQ_ERROR_*` codes.
- `ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec)` — Decomposes any `rate_q3 ∈ [8, 64]` (`1.000..8.000 bpw` @ `0.125` step) into `(nc, fine_bits, coarse_words, fine_words, tile_bytes, default_delta)`.
- `void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3)`
- `ftq_status ftq_pt_class_validate(uint32_t rows, uint32_t cols, uint32_t flags, uint16_t rate_q3, uint8_t pt_kind, uint8_t scale_kind, uint16_t block_rows, uint16_t block_cols)` — Validates a pass-through class tuple without inspecting `fine_delta` (used by MoE class validation and `ftq_format_validate`).
- Pass-through inline helpers in `ftq_format.h`: `ftq_format_is_passthrough`, `ftq_format_pt_kind`, `ftq_format_pt_block_rows`, `ftq_format_pt_block_cols`, `ftq_format_pt_global_scale`, `ftq_format_init_mxfp4`, `ftq_format_init_nvfp4_mul`, `ftq_format_init_nvfp4_div`, `ftq_format_init_mxfp8`, `ftq_format_init_fp8`, and `ftq_moe_class_desc_init_passthrough`.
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
  - Pass-through weight capability bits (`ftq_weight_info.caps`): `FTQ_WEIGHT_CAP_PASSTHROUGH (1u << 3)`, `FTQ_WEIGHT_CAP_PT_EXACT_I8 (1u << 4)` (lossless MXFP4 3-bit right-shift INT8 grid eligible), and `FTQ_WEIGHT_CAP_PT_APPROX_W8A8 (1u << 5)` (NVFP4 u8-multiplier approximate INT8 sidecar ready; on Metal gated by the bind-time Policy C weight-error check below).
  - `ftq_moe_table_create(ctx, &desc, &tbl)` (`FTQ_MOE_TABLE_STATIC` or multi-chunk `FTQ_MOE_TABLE_DYNAMIC`; additive flag `FTQ_MOE_TABLE_OPT_PT_W8A8 (1u << 0)` opts dynamic Metal exact-`MXFP4` pass-through parts into upfront W8A8 sidecar pool preallocation and slot quarantine on non-conforming slots — rejected with `FTQ_ERROR_UNSUPPORTED` on CPU, static tables, non-PT-capable backends, and dynamic `NVFP4`), `ftq_moe_table_update_slot`, `ftq_moe_table_evict_slot`, `ftq_moe_table_get_info(tbl, part, &info)`, `ftq_moe_table_destroy(tbl)`, and projection handle `ftq_proj(tbl, part)`.
- **Cold operation check & scratch sizing**:
  - `ftq_op_check(ctx, &arg, &req)` — Validates support using the same internal dispatch predicate, reports `selected_path` (`FTQ_PATH_*`, including `FTQ_PATH_PASSTHROUGH_F32 (8u)`, `FTQ_PATH_PASSTHROUGH_FP16_MMA (9u)`, `FTQ_PATH_PASSTHROUGH_W8A8_MMA (10u)`, and reserved `FTQ_PATH_PASSTHROUGH_NATIVE (11u)`), `capturable`, `extra_launches`, and exact `scratch_bytes` / `scratch_align`.

### 7 Unified Compute Verbs + CPU View Fast Path
1. `ftq_linear(ctx, cmd, w, op)` — Dense GEMV/GEMM (`FTQ_DTYPE_F32 | F16 | I8 | BLOCK_I8` inputs, `FTQ_DTYPE_F32 | F16` outputs, `prec_flags` `FTQ_PREC_F32` / `FTQ_PREC_ALLOW_FP16` / `FTQ_PREC_ALLOW_W8A8` / `FTQ_PREC_STRICT_I8` combined with execution phase `FTQ_EXEC_AUTO` / `FTQ_EXEC_DECODE` / `FTQ_EXEC_PREFILL` in bits `4..5` across `ftq_linear`, `ftq_moe_routed`, and `ftq_moe_grouped`, optional `[row_begin, row_end)` slice, CPU scattered pointers, and optional `ftq_epilogue`).
2. `ftq_moe_routed(ctx, cmd, proj, op)` — Slot-indexed routed MoE (`FTQ_MOE_OUT_SLOTS` or `FTQ_MOE_OUT_WEIGHTED_REDUCE`, optional `expert_to_slot`, `FTQ_MOE_SKIP_MISSING`, `FTQ_MOE_KEEP_ROT_OUT`, `FTQ_MOE_MISSING_IS_ERROR`, optional sticky `status`, optional `ftq_epilogue`).
3. `ftq_moe_grouped(ctx, cmd, op)` — Pointer-driven CSR grouped MoE (`FTQ_ROUTE_DOMAIN_DEVICE_CSR` / `FTQ_ROUTE_DOMAIN_HOST_CSR`, `group_ptrs`, optional `gate_group_ptrs`, `group_starts`, `d_n_groups`, `entry_tok`, `entry_dst`, `weight_class`, optional `ftq_epilogue`).
4. `ftq_get_rows(ctx, cmd, w, op)` — Gather-decodes arbitrary `row_ids` into dense `F32`/`F16` rows for both `FTQ_FLAG_ROW_TILE` (`1×128`) and standard `16×16` tensors (default OOB zero-fill; `FTQ_GET_ROWS_STRICT_OOB` for strict OOB error/status).
5. `ftq_decode(ctx, cmd, w, op)` — Tile-range dequantization to `FTQ_DTYPE_F32`, `FTQ_DTYPE_F16`, or `FTQ_DTYPE_I8` (with explicit `FTQ_DOMAIN_LOGICAL` or `FTQ_DOMAIN_STORED`, `FTQ_DECODE_KEEP_ROTATED`, `FTQ_DECODE_PADDED`, and `dst_scales` for `I8`). Grid rows use `stored_row_scale / 64` and saturate to `[-127, 127]` by default; with `FTQ_VERIFY_I8_OVERFLOW=ON`, overflowing rows use `absmax / 127` (off-grid rows use that fallback in both builds).
6. `ftq_fwht128(ctx, cmd, op)` — Batched in-place 128-point FWHT (`FTQ_DTYPE_F32 | F16`, optional packed `signs` bits and `pre_sign`).
7. `ftq_quantize_act(ctx, cmd, op)` — Dynamic per-token symmetric INT8 activation quantization (`FTQ_DTYPE_F32 | F16` to `out_qx` + `out_scales`, optional `w_rot_ref` stored-domain rotation, populates `ftq_act_i8_desc`).
- `ftq_cpu_get_rows_view(w, op, cmd)` and `ftq_cpu_decode_view(w, op, cmd)` run synchronously on borrowed CPU tensors when `FTQ_HAS_CPU_CODEC_VIEW` is defined. Keep all sections stable until return. Neither function retains a binding. Decode validates the tensor. ROW_TILE gather validates the layout and only the requested scales, including no scales for an empty selection. Use `ftq_tensor_validate(w)` for a full scan of untrusted data.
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
- Zero-copy mmap & page-aligned host `MTLBuffer` helpers (`+1` retained; release with `ftq_metal_buffer_release`, while bound `ftq_weight` handles and in-flight command buffers retain the buffer independently):
  - `ftq_metal_buffer_from_mmap_file(ctx, path, file_offset, length, &mtl_buf, &mapped_bytes)` — Read-only `mmap` (`file_offset` OS-page-aligned, `length == 0` maps through EOF; rounds `MTLBuffer` span up to VM page multiples internally without trailing file padding and writes exact unpadded `mapped_bytes`).
  - `ftq_metal_buffer_from_host_nocopy(ctx, page_aligned_ptr, page_aligned_bytes, deallocator, user, &mtl_buf)` — Wraps an existing page-aligned VM region via `newBufferWithBytesNoCopy:` with optional C `ftq_metal_deallocator_fn`.
  - `ftq_metal_buffer_release(mtl_buf)` — Releases `+1` retained `id<MTLBuffer>` handle (`NULL`-safe).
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
- **Python (`bindings/python/ftq`)**: `ftq.encode(W, bpw=..., row_tile=..., lut_kind=..., custom_lut=...)`, `ftq.encode_torch(W_torch, bpw=..., row_tile=..., custom_lut=...)` (optional `torch>=2.10` extra; PyTorch + Triton CUDA / MPS GPU encoder supporting FP32/BF16/FP16/FP8/MXFP4/NVFP4), `t.decode()`, `t.get_rows(row_ids, dtype="f32"|"f16")`, `t.gemv(x)`, `t.dequant_i8(padded=...)`, `ftq.SafetensorsWriter` (including `shared_signs_in`, `shared_signs_out`, `rotation_group` deduplication, and `header_align=FTQ_SAFETENSORS_HEADER_ALIGNMENT` defaulting to `16384` B) / `ftq.FtqBlobWriter` / unified `ftq.open_reader(path)`, and reference `ftq.nn.FTQLinear`. Automatically releases the Python GIL during C calls.
  - **Pass-through wrappers (`lut=None`)**:
    - `ftq.wrap_mxfp4(weight_packed, scales_e8m0, *, cols=None)` — Zero-copy wrapper for packed E2M1 (`uint8`/`int8`) + E8M0 `(1, 32)` scales.
    - `ftq.wrap_nvfp4(weight_packed, scales_e4m3, global_scale, *, scale_mode, cols=None)` — Zero-copy wrapper for packed E2M1 + FP8 E4M3 `(1, 16)` scales + finite positive `global_scale`; `scale_mode` is required and must be `"mul"` or `"div"`.
    - `ftq.wrap_fp8(weight_e4m3, scales, *, block_size=(128, 128), scale_kind="auto")` — Zero-copy wrapper for `float8_e4m3fn` (`uint8`) with FP32, FP16, or E8M0 scales.
    - `ftq.wrap_mxfp8(weight_e4m3, scales_e8m0)` — Shorthand for `wrap_fp8(..., block_size=(1, 32), scale_kind=FTQ_SCALE_E8M0)`.
    - `ftq.open_safetensors_raw(path)` — Opens raw upstream `.safetensors` shards (no `ftq.manifest`) via `RawSafetensorsReader` (`get_tensor(name, *, zero_copy=True)`) returning zero-copy NumPy views suitable for `wrap_*`.
    - `FtqReader.get_tensor(name=None, zero_copy=False)` — Supports `zero_copy=True` to raise on component misalignment instead of copying. `with_scales()` rejects pass-through tensors with `ValueError`.
  - `FTQLinear` checkpoints retain the original FTQ blob and optional bias. Legacy INT8-only checkpoints require the matching padded layout and rotation flags. A single CPU input uses native GEMV. Batch and GPU calls decode the logical matrix to FP32 and cache it by default (4 bytes per logical weight). Pass `cache_decoded=False` to release that matrix after each call. The cache is excluded from checkpoints.
  - FP4 inputs require one scale per packed block, with matching leading dimensions. The block size is 32 for MXFP4 and 16 for NVFP4. `blob_size_for_format` requires integer dimensions in the positive uint32 range.
- **Rust (`bindings/rust/ftq` & `ftq-sys`)**: `Context::cpu(...)`, `Weight`, `OwnedTensor::encode_f32(...)`, `OwnedTensor::to_blob()` (`Vec<u64>`, 8-byte aligned), `TensorView::from_blob_u64(...)`, `view.decode_f32(...)`, `view.decode_f16(...)`, `view.dequant_i8(decode_flags)`, `view.gemv_f32(...)`. Pass-through parity in `ftq-sys` exports `FTQ_FLAG_PASSTHROUGH`, `FTQ_HAS_PASSTHROUGH`, `FTQ_SCALE_E8M0`, `FTQ_SCALE_FP8_E4M3`, `FTQ_PT_*`, `FTQ_WEIGHT_CAP_PASSTHROUGH`, `FTQ_WEIGHT_CAP_PT_*`, `FTQ_MOE_TABLE_OPT_PT_W8A8`, `FTQ_PATH_PASSTHROUGH_*`, and the `ftq_format_*` / `ftq_moe_class_desc_init_passthrough` helpers, with `lut == NULL` support in `ftq`.

---

## 4. Native FP4 / FP8 Pass-Through Contract & Phase 1 Matrix

Wire and container rules are specified in [FORMAT.md](FORMAT.md#7-native-fp4--fp8-pass-through-layout-ftq_flag_passthrough). `ftq_encode_f32` and `ftq_workspace_size(FTQ_OP_ENCODE, ...)` reject `FTQ_FLAG_PASSTHROUGH` with `FTQ_ERROR_UNSUPPORTED`.

### 4.1 Six-Layer Numerical Contract
1. **Layer 1 (Wire / Storage)**: Bit-exact preservation of native E2M1/E4M3FN payloads, block scales, and exact IEEE F32 `global_scale` (`MUL` or `DIV`) bits.
2. **Layer 2 (Normative F32 Decode)**: Strict left-to-right IEEE F32 reconstruction (`MXFP4`: `E2M1 * E8M0`; `NVFP4_MUL`: `(E2M1 * E4M3) * g`; `NVFP4_DIV`: `(E2M1 * E4M3) / g`; `FP8`: `E4M3 * scale`). Extreme exponents may overflow to IEEE `±Inf`.
3. **Layer 3 (F16 Decode)**: IEEE round-to-nearest-even from Layer-2 F32 decode.
4. **Layer 4 (`FTQ_PREC_F32`)**: Computes directly in FP32 from Layer-2 decoded weights (including batched FP32 Metal kernel for `batch > 8`). Forbids FP16 activation downcasting and approximate INT8 sidecars.
5. **Layer 5 (`FTQ_PREC_ALLOW_FP16`)**: Authorizes FP16 MMA only when bind-time `pt_fp16_safe` is true (always true for MXFP4 and validated FP8; for NVFP4, checks every folded scale is finite and non-zero for non-zero inputs). Uses `scale_dot` per-block flush on Metal to avoid intermediate overflow.
6. **Layer 6 (`ftq_decode` to `FTQ_DTYPE_I8`)**: Strictly requires `FTQ_DOMAIN_STORED` and is independent of Metal W8A8 sidecars.
   - **MXFP4 exact-I8**: Exact lossless integer decode up to `e_max <= 254` (when every non-zero element is Layer-2 F32 finite — e.g. `e_max == 254` with `±6` overflows to `±Inf` and returns `FTQ_ERROR_UNSUPPORTED` — and every non-zero block satisfies `d = e_max - e_b <= 6` and exact divisibility). `e_max == 0` emits exact subnormal `2^-131` bits (`0x00040000u`).
   - **Layer-2 non-finite rejection**: Rows not taking the exact MXFP4 path that contain `±Inf` fail with `FTQ_ERROR_UNSUPPORTED` (checked synchronously on CPU for the requested `[tile_row_begin, tile_row_end)` range, and conservatively checked in `O(scales)` at bind time with lazy payload check + atomic cache on Metal when `max_scale * 448.0 > FLT_MAX`, so `ftq_op_check` and `ftq_decode` reject before dispatch).
   - **Tiny-amax subnormal handling**: When `amax > 0.0` and `(float)(amax / 127.0) == 0.0f` (e.g., `amax = 2^-149`), both CPU and Metal write `dst_scales[r] = 0x00000001u` (`2^-149`, stored as raw `uint32_t` bits on Metal to avoid FTZ) and extract exact signed subnormal significands directly into `q_i8` with zero division.

### 4.2 Normative `FTQ_PREC_*` Dispatch Table (Shared by `ftq_op_check` & Execution)

| `prec_flags` | Pass-Through Dispatch Behavior |
|---|---|
| `FTQ_PREC_F32` (`0`) | Exact Layer-4 F32 |
| `FTQ_PREC_ALLOW_FP16` | Safe FP16 MMA when `pt_fp16_safe && pipeline_ok` (and batch threshold is met), else F32 |
| `FTQ_PREC_ALLOW_W8A8` | Eligible W8A8 (`FTQ_WEIGHT_CAP_PT_EXACT_I8`, or `FTQ_WEIGHT_CAP_PT_APPROX_W8A8` when enabled by policy, and batch threshold is met), **else F32** (`ALLOW_W8A8` never implies FP16) |
| `FTQ_PREC_ALLOW_W8A8 \| FTQ_PREC_ALLOW_FP16` | Eligible W8A8, else safe FP16 MMA (`pt_fp16_safe`), else F32 |
| `FTQ_PREC_STRICT_I8` alone | `FTQ_ERROR_INVALID_ARG` |
| `FTQ_PREC_STRICT_I8 \| FTQ_PREC_ALLOW_W8A8` | Accepted **only** for lossless native INT8 (`FTQ_WEIGHT_CAP_PT_EXACT_I8` MXFP4); rejects FP8, non-exact MXFP4, and approximate NVFP4 with `FTQ_ERROR_UNSUPPORTED` |
| Unknown / inapplicable flags (incl. `KEEP_ROTATED`, `PADDED`) | `FTQ_ERROR_UNSUPPORTED` |

Metal pass-through batch thresholds (default execution mode): dense W8A8 requires `batch >= 16`, dense FP16 MMA requires `batch > 8`, and routed MoE (`OUT_SLOTS`, not `WEIGHTED_REDUCE`) uses grouped W8A8/FP16 MMA when `n_tokens * top_k > max_slots || n_tokens >= 16`; smaller batches execute the exact Layer-4 F32 path (unless `STRICT_I8` is set, which requires an eligible W8A8 pipeline directly).

### 4.3 Phase 1 Backend Capability Matrix

| Operation / Feature | CPU | Apple Metal | CUDA / Vulkan / WebGPU |
|---|---|---|---|
| `ftq_weight_bind` (blob & sections) | Full (zero-copy or `FTQ_BIND_COPY`) | Full (shared `MTLBuffer` zero-copy for blobs & `FTQ_BIND_FROM_SECTIONS` when `!FTQ_BIND_COPY`; copies into owned Metal buffers under `FTQ_BIND_COPY` or `FTQ_BIND_FROM_HOST_TENSOR`) | `FTQ_ERROR_UNSUPPORTED` (central gate + first-line guards) |
| `ftq_linear` `F32 → F32` | Full (`beta`, slices, scattered, `GLU_*`, `EXT_UP`, `PACKED_GATE_UP`, `BIAS_BCAST` / `BIAS_FULL`; excludes `FTQ_BIAS_EXPERT`) | Full (`beta == 0`, full rows, non-scattered, `GLU_*`, `PACKED_GATE_UP`, `EXT_UP`, `BIAS_BCAST` / `BIAS_FULL`; excludes `FTQ_BIAS_EXPERT`; batched FP32 for `batch > 8`; `TM=32 × TN=64` FP16 `matmul2d` with `scale_dot` flush) | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_linear` `F16 → F16` | Full | `batch == 1`, `epilogue == NULL` | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_linear` `I8` / `BLOCK_I8` inputs | Supported | `FTQ_ERROR_UNSUPPORTED` | `FTQ_ERROR_UNSUPPORTED` |
| Metal W8A8 sidecars (`hasTensor` only) | N/A | Zero-payload-copy `MXFP4-I8` (`e_max <= 252`, `pad_k_i8 = align_up(cols, 64) <= 133120`); **`NVFP4-I8` Policy C adaptive bind-time gate** (`kMetalPtEnableNvfp4ApproxW8A8 = true`, `kMetalPtNvfp4MaxTensorRelL2 = 0.012`, `kMetalPtNvfp4MaxRowRelL2 = 0.025` in `src/metal/ftq_metal_pt_helpers.hpp`): enables dense `FTQ_WEIGHT_CAP_PT_APPROX_W8A8` (and static MoE `FTQ_MOE_CAP_W8A8_ELIGIBLE`) under `FTQ_PREC_ALLOW_W8A8` only when `weight_rel_l2 <= 0.012 && max_row_w_rel <= 0.025` (computed inside the existing `f64` refit loop at zero extra memory pass); outlier tensors automatically stay on FP16/F32, and dynamic `FTQ_MOE_TABLE_OPT_PT_W8A8` remains disallowed for NVFP4 | N/A |
| `ftq_moe_table` (static & dynamic, blob-backed) | Full (PT wildcard locks on slot 0; rejects `FTQ_MOE_TABLE_OPT_PT_W8A8` with `FTQ_ERROR_UNSUPPORTED`) | Full (80-byte `MetalMoePtSlot` with 3-way mirrors + layout-agnostic `slot_valid_buf` + `MTLBarrierScopeBuffers`; dynamic PT defaults to FP16/F32 unless `FTQ_MOE_TABLE_OPT_PT_W8A8` is set for exact `MXFP4`; dynamic `NVFP4` rejects `OPT_PT_W8A8` with `FTQ_ERROR_UNSUPPORTED`) | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_moe_routed` `OUT_SLOTS` | Full (`F32` / `F16` / `BLOCK_I8`) | `F32`, `beta == 0`, full rows, epilogue supported (no `EXT_UP`, no sticky `status`) | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_moe_routed` `WEIGHTED_REDUCE` | Full | `F32`, `beta == 0`, full rows, **no epilogue, no `FTQ_MOE_SKIP_MISSING`, no `FTQ_MOE_KEEP_ROT_OUT`, `y_slot_stride_bytes == 0`** | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_moe_grouped` | Full (no-scan view; per-expert class check) | `FTQ_ERROR_UNSUPPORTED` (`moe_grouped == nullptr` in `g_metal_vtable`) | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_decode` (`F32`, `F16`, `I8`) | Full (partial rows; Layer-6 checks) | Full tensor (`tile_row_begin == 0`, `tile_row_end == 0 \|\| rows`; `I8` requires `FTQ_DOMAIN_STORED` and `pt_decode_i8_safe`) | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_get_rows` | `F32`, `F16` (OOB zero-fill + `FTQ_GET_ROWS_STRICT_OOB`) | **`F32` only**, OOB zero-fill only (`FTQ_GET_ROWS_STRICT_OOB` and non-null `status` return `FTQ_ERROR_UNSUPPORTED`) | `FTQ_ERROR_UNSUPPORTED` |
| `ftq_op_check` | Shared predicate with execution | Shared predicate with execution | Returns `FTQ_OK` (`supported = 0`, `reject_reason = FTQ_ERROR_UNSUPPORTED`) via handle-free `FTQ_OP_MOE_GROUPED`; handle-based ops cannot bind a PT handle on these backends |

### 4.4 Standalone Pass-Through CTest Targets

Fast standalone test suites carry the CTest label `passthrough` (also included in `smoke` and `full`):
- `test_ftq_cpu_passthrough` (`tests/cpu/test_passthrough.cpp`, CPU)
- `test_ftq_metal_passthrough` (`tests/metal/test_metal_passthrough_main.cpp` + `tests/metal/test_metal_passthrough.mm`, Metal, `RESOURCE_LOCK gpu`)
- `test_ftq_cuda_passthrough` (`tests/cuda/test_cuda_passthrough.cu`, CUDA fail-closed guard suite, built when `ftq_cuda` target is enabled, `RESOURCE_LOCK gpu`)

Run them with `ctest --test-dir <build_dir> -L passthrough --output-on-failure`.
