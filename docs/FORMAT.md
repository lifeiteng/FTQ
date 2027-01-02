# FTQ Binary Format Specification (`.ftq`)

This document specifies the exact bit-level representation of **FTQ** (`FTQ_FORMAT_VERSION = 1`, `FTQ_ABI_VERSION = 1`) tensors so that any conforming decoder in C, C++, Rust, Python, Metal, or CUDA produces **bit-identical** decoded weights in the stored domain.

---

## 1. Tensor Geometry & Padding

- Logical tensor shape: `rows (N) × cols (K)`.
- Base tile size: **`16 × 16`** (`256` weights per tile), stored in **row-major tile order** (`tile_rows = padded_rows / 16`, `tiles_per_row = padded_cols / 16`).
- Alignment / padding:
  - `padded_rows = align_up(rows, (flags & FTQ_FLAG_ROT_OUT_128) ? 128 : 16)`
  - `padded_cols = align_up(cols, (flags & FTQ_FLAG_ROT_IN_128)  ? 128 : 16)`
  - Out-of-bounds logical rows/cols are zero-padded prior to optional FWHT-128 rotation.

---

## 2. Unified 1.000 – 8.000 bpw Split-Trellis Rate Schedule

Every rate is encoded as an exact fixed-point integer **`rate_q3 ∈ [8, 64]`** where `bpw = rate_q3 / 8.0` (exact `0.125` bpw granularity across all 57 rates):

```c
fine_bits    = (rate_q3 < 24) ? 0 : (rate_q3 - 16) / 8;   // 0..6
nc           = (rate_q3 - 8 * fine_bits) * 2;              // 16..46 (always even)
coarse_words = nc / 2;                                     // uint32_t words per tile
fine_words   = 8 * fine_bits;                              // uint32_t words per tile
tile_bytes   = 4 * rate_q3;                                // EXACT, zero padding!
```

| Rate Range (bpw) | `rate_q3` | `nc` | `fine_bits` | Tile Size | Notes |
|---:|---:|---:|---:|---:|---|
| 1.000 – 2.875 | 8 – 23 | 16 – 46 | 0 | 32 – 92 B | Pure tail-biting trellis |
| **2.000** | **16** | **32** | **0** | **64 B** | Fast path (`nc == 32`: 1 coarse word/row) |
| **3.000** | **24** | **32** | **1** | **96 B** | Fast path (`nc == 32` + 1-bit plane) |
| **4.000** | **32** | **32** | **2** | **128 B** | Fast path (`nc == 32` + 2-bit plane) |
| **5.000** | **40** | **32** | **3** | **160 B** | Fast path (`nc == 32` + 2b + 1b planes) |
| **6.000** | **48** | **32** | **4** | **192 B** | Fast path (`nc == 32` + 4b lo/hi planes) |
| **7.000** | **56** | **32** | **5** | **224 B** | Fast path (`nc == 32` + 4b + 1b planes) |
| **8.000** | **64** | **32** | **6** | **256 B** | Fast path (`nc == 32` + 4b + 2b planes) |

All integer rates `2, 3, 4, 5, 6, 7, 8 bpw` share `nc == 32` (exactly **1 `uint32_t` coarse word per 16-weight row**, zero cross-word bit-funneling, 16-branch Viterbi).

`FTQ_QUALITY_EXACT` searches all 65,536 states at each step. The first pass allows any initial state and chooses a terminal state. The second pass finds the minimum-cost path with that state fixed at both ends for the current scales and fine step. The boundary is an estimate, so another closed path with a different boundary can have lower error.

---

## 3. Tile Bitstream Layout

Each `16 × 16` tile consists of two contiguous little-endian sections:

### 3.1 Coarse Tail-Biting Trellis Stream (`4 * coarse_words` bytes)
- `V = 2` weights per trellis step (`128` pairs per tile, indexed `j = r * 8 + i` for row `r ∈ [0, 15]`, pair `i ∈ [0, 7]`).
- `L = 16`-bit shift register over a **tail-biting circular ring** of `B_c = 16 * nc` bits stored MSB-first in `coarse_words = nc / 2` little-endian `uint32_t` words (`bit 0` is bit 31 of `cw[0]`).
- Pair `j` ends at bit `end_bit = ((j + 1) * nc) >> 3`. Its 16-bit state `s` is the 16-bit window `[end_bit - 16, end_bit)` modulo `B_c`.
- At `nc == 32` (`16` words `cw[0..15]`):
  ```c
  uint32_t prev = cw[(r - 1) & 15];
  uint32_t curr = cw[r];
  uint64_t bits = ((uint64_t)(prev & 0xFFFFu) << 32) | curr;
  uint16_t s_i  = (uint16_t)((bits >> (28 - 4 * i)) & 0xFFFFu); // i = 0..7
  ```
  On GPU warps/simdgroups with 16 lanes = 16 rows, `prev` is fetched via a single warp shuffle (`simd_shuffle` / `__shfl_sync`) with **zero extra global loads**.

### 3.2 Single-Load Fibonacci-Quadrant Folded Emitter
Each 16-bit state `s` emits a pair `(w0_c, w1_c)` from a positive-quadrant magnitude pair LUT (`a[m], b[m] >= 0`):
```c
uint32_t h   = (uint32_t)s * 0x61C88647u;
uint32_t idx = (h >> shift) & mask;   // shift=21, mask=1023 (*_1024); shift=22, mask=511 (*_512)
// Sign bits folded directly into IEEE binary16 half2 sign bits (1 load + 1 mul + 1 XOR):
uint32_t pair_h2 = lut_half2[idx] ^ (h & 0x80008000u);
```
Four symmetric canonical built-in Gaussian pair tables (`M = 1024` or `512`):
- `u_m = 0.5 + 0.5 * (m + 0.5) / M`
- `v_m = 0.5 + 0.5 * frac(m * phi + 0.5 / M)`, where `phi = (sqrt(5) - 1) / 2`
- `FTQ_LUT_INT8_1024` (default `< 5.500 bpw`, 2 KB) and `FTQ_LUT_INT8_512` (1 KB): quantized to exact integer magnitudes `q_i8 ∈ [0..127]`, mapped losslessly into FP16/FP32 by exact dyadic factor `2^-6` (`1/64`) so Decode `half2` GEMV runs with zero extra instructions and `dequant_i8` can use the exact INT8 grid path when tile-row eligible (with saturation by default or per-row `absmax / 127` fallback on overflow with `FTQ_VERIFY_I8_OVERFLOW=ON`).
- `FTQ_LUT_FP16_1024` (default `>= 5.500 bpw`, 4 KB) and `FTQ_LUT_FP16_512` (2 KB): `(Phi^-1(u_m), Phi^-1(v_m))` rounded to IEEE binary16 with sign bit cleared (ideal for `5.5–8.0 bpw` or FP16/BF16 Prefill; raw C callers passing a custom INT8 LUT at `rate_q3 >= 44` must set `fmt.lut_kind` explicitly after `ftq_format_init`).

### 3.3 Plane-Major Coalesced Fine Sub-Planes (`32 * fine_bits` bytes)
Immediately following the coarse words, fine quantization codes `u[r][c] ∈ [0, 2^fb - 1]` are packed **plane-major across the 16 rows** (`r = 0..15`), ensuring every sub-plane is unit-stride coalesced across 16 GPU lanes:

| `fine_bits` | Sub-Plane Sequence (contiguous bytes) | Total Fine Bytes | Reconstruction `u[r][c]` |
|---:|---|---:|---|
| 0 | *(none)* | 0 B | `0` |
| 1 | `u16 b1[16]` | 32 B | `(b1[r] >> c) & 1` |
| 2 | `u32 b2[16]` | 64 B | `(b2[r] >> (2*c)) & 3` |
| 3 | `u32 b2[16]`, `u16 b1[16]` | 96 B | `b2 \| (b1 << 2)` |
| 4 | `u32 b4_lo[16]`, `u32 b4_hi[16]` | 128 B | `c<8 ? (lo>>(4*c))&15 : (hi>>(4*(c-8)))&15` |
| 5 | `u32 b4_lo[16]`, `u32 b4_hi[16]`, `u16 b1[16]` | 160 B | `b4 \| (b1 << 4)` |
| 6 | `u32 b4_lo[16]`, `u32 b4_hi[16]`, `u32 b2[16]` | 192 B | `b4 \| (b2 << 4)` |

Final reconstructed weight in stored domain:
```c
w[r][c] = row_scale[row0 + r] * (w_coarse + fine_delta * ((float)u[r][c] - 0.5f * ((1 << fb) - 1)));
```

---

## 4. Optional Orthonormal FWHT-128 Rotation

When `FTQ_FLAG_ROT_IN_128` and/or `FTQ_FLAG_ROT_OUT_128` are set:
- Forward transform: $R = H_{128} \operatorname{diag}(s)$, where $H_{128}$ is the normalized Sylvester Hadamard matrix ($H_{128}^2 = I$) and $s_i \in \{+1, -1\}$ is packed as 1 bit per element (`bit == 1` $\Rightarrow -1$).
- Stored matrix: $W' = R_{\text{out}} W R_{\text{in}}^T$.
- Fused GEMV: $y = R_{\text{out}}^T (W' (R_{\text{in}} x))$ where $R^T = \operatorname{diag}(s) H_{128}$.

---

## 5. Self-Contained `.ftq` Blob Container

64-byte little-endian header followed by 16-byte-aligned sections:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | Magic `"FTQ1"` (`0x31515446`) |
| 4 | 4 | `format_version` (`FTQ_FORMAT_VERSION = 1`) |
| 8 | 32 | `ftq_format` fields (explicit little-endian serialization): `struct_size(4)`, `abi_version(4)`, `rows(4)`, `cols(4)`, `flags(4)`, `rate_q3(2)`, `lut_kind(1)`, `scale_kind(1)`, `fine_delta(4)`, `lut_id(2)` at offset 36, `lut_version(2)` at offset 38 |
| 40 | 8 | `payload_bytes` (exact section length) |
| 48 | 8 | `scales_bytes` (exact section length) |
| 56 | 4 | IEEE 802.3 CRC32 over the entire `[0 .. blob_bytes)` blob with bytes `[56..60)` zeroed |
| 60 | 4 | `flags_ext` (bit 0 = has embedded custom `[lut]` section; all upper bits must be 0) |

**Explicit Codebook Provenance & Backward Compatibility**:
- Built-in codebooks always record explicit `(lut_kind, lut_id, lut_version)` in the 64-byte header (e.g., `lut_id = FTQ_LUT_ID_GAUSS_FIB (1)`, `lut_version = FTQ_LUT_VER_V1 (1)`) with `flags_ext = 0` (zero embedded table bytes). Decoders preserve immutable historical built-in tables by `(lut_id, lut_version)`, reject unknown revisions with `FTQ_ERROR_UNSUPPORTED`, and always bind `ftq_tensor.lut` to the resolved non-NULL table pointer in memory (`ftq_builtin_lut_resolve`).
- Custom / empirical / learned codebooks set `FTQ_FLAG_CUSTOM_LUT`, `lut_id = FTQ_LUT_ID_CUSTOM (0)`, `lut_version = 0`, `flags_ext = 1`, and embed the raw positive-quadrant pair table in the `[lut]` section (`1024/2048/4096 B` per `lut_kind`).

Sections (each padded to 16-byte boundary; zero-copy `ftq_blob_read` requires the blob base pointer to be at least 8-byte aligned):
`[payload] [scales] [lut?] [signs_in?] [signs_out?] [row_meta?]`

- **`row_meta` binary layout** (`padded_rows / 16` contiguous 16-byte little-endian records, present iff `FTQ_FLAG_VAR_RATE`):
  - Offset `0..7`: `uint64_t byte_offset` (monotonically contiguous from `0`; final row end must equal `payload_bytes`)
  - Offset `8..11`: `float fine_delta` (finite `>= 0.0f`)
  - Offset `12..13`: `uint16_t rate_q3` (`8..64`)
  - Offset `14..15`: `uint8_t reserved[2]` (must be `0, 0`)
- **Exact INT8 Grid Eligibility & Per-Row Overflow Fallback (`dequant_i8`)**:
  - **Tile-row eligibility (`i8_grid_eligible`)**: A tile-row is eligible for the exact INT8 grid path iff `lut_kind ∈ {FTQ_LUT_INT8_1024, FTQ_LUT_INT8_512}` AND (`fine_bits == 0` OR effective `fine_delta` is finite in `[0.0, 256.0]` with `fine_delta * 64` within `1e-4` of a non-negative even integer `2 * half_step`).
  - **Per-row overflow (`i8_grid_overflow`) & per-row absmax fallback (`row_absmax` / `requantize`)**: Within an eligible tile-row, each matrix row decodes directly onto the INT8 grid with output scale `dst_row_scales[r] = stored_row_scale[r] / 64`. Every row of an ineligible (off-grid) tile-row always falls back per row to `absmax / 127` requantization over the requested column extent (writing `0` codes and `0.0f` scale when `absmax == 0`). When `fine_bits >= 1` permits theoretical overflow (`max_lut_abs_i8 + max_fine > 127`):
    - **Default (`FTQ_VERIFY_I8_OVERFLOW=OFF`)**: Standard FTQ encoders guarantee reconstructed codes stay in `[-127, 127]`, so load-time GPU payload scans and D2H syncs are omitted; all structurally eligible `fine_bits >= 1` (`3.000–5.375 bpw`) tensors qualify directly for zero-scan load, fast `dequant_i8`, and Metal M5 / CUDA W8A8 (clamping any hypothetical outlier to `[-127, 127]`).
    - **Opt-in (`-DFTQ_VERIFY_I8_OVERFLOW=ON`)**: GPU tensor/MoE-table loaders scan payloads to verify every logical element lies in `[-127, 127]` (`-128` counts as overflow), disabling W8A8 only when actual overflow is observed, and `dequant_i8` falls back per row to `absmax / 127` on any overflowing row across CPU, Metal, and CUDA identically.
- **Rotated Prefill GEMM Contract (`FTQ_DECODE_PADDED`)**:
  - For non-128-multiple matrices with `FTQ_FLAG_ROT_IN_128` or `FTQ_FLAG_ROT_OUT_128`, stored rotated weights are non-zero in the padded region `[padded_rows, padded_cols]`. Prefill GEMM MUST request `FTQ_DECODE_PADDED` (combined with `FTQ_DECODE_KEEP_ROTATED` for FP32/FP16, optional for INT8): zero-pad `X[M, K]` to `[M, padded_cols]` → input FWHT-128 → GEMM against full `[padded_rows, padded_cols]` stored weights (applying row & token scales before output rotation) → inverse output FWHT-128 → crop to `[M, rows]`.

---

## 6. Model-Level HuggingFace Safetensors v1 Schema

To store multi-layer models natively for **vLLM, SGLang, TensorRT-LLM, MLX, Candle/mistral.rs**, and `ftq.open_reader`:

- `__metadata__["ftq.schema"] = "1"`
- `__metadata__["ftq.manifest"]` = UTF-8 JSON string mapping each logical weight name `<name>` to:
  - `format_version` (`1`), `logical_shape: [rows, cols]`, `flags`, `rate_q3`, `scale_kind`, `lut_kind`, `lut_id`, `lut_version`, `fine_delta_bits` (exact IEEE-754 `uint32` bit pattern of `fine_delta`), `components` (map of section role to exact safetensors key), and optional `shard` (`{global_shape, offset, rotation_scope}`).
- Physical safetensors components (packed contiguously with zero inter-tensor gaps and zero trailing file padding per the official Safetensors specification; `SafetensorsWriter` space-pads (`0x20`) the UTF-8 JSON header to `header_align=16384` by default—configurable to any power-of-two in `[16, 1048576]`, passing `16` for legacy 16-byte layout—so `data_base = 8 + header_len` is **16 KiB (`16,384`-byte)** page-aligned for zero-copy `mmap`, while conforming readers accept any valid `header_len`):
  - `<name>.ftq.payload` (`U8[payload_bytes]`)
  - `<name>.ftq.scales` (`F16[padded_rows]` or `F32[padded_rows]`)
  - `<name>.ftq.lut` (`I8[M, 2]` or `F16[M, 2]`, present iff `FTQ_FLAG_CUSTOM_LUT`)
  - `<name>.ftq.signs_in` (`U8[padded_cols / 8]`, present iff `FTQ_FLAG_ROT_IN_128`)
  - `<name>.ftq.signs_out` (`U8[padded_rows / 8]`, present iff `FTQ_FLAG_ROT_OUT_128`)
  - `<name>.ftq.row_meta` (`U8[padded_rows / 16, 16]`, present iff `FTQ_FLAG_VAR_RATE`)
- Readers bind external spans via C11 `ftq_tensor_from_sections()` so `.ftq` blobs and `.safetensors` models share identical validation and zero-copy semantics.
- **Shared Hidden-Side Rotation Keys**: Weights in the same layer or MoE block that share byte-identical `signs_in` or `signs_out` bitmasks can point `"components": {"signs_in": "<shared_key>", ...}` (and optional manifest fields `"signs_in_key"`, `"signs_out_key"`, `"rotation_group"`) to a single deduplicated `U8` tensor rather than duplicating `{name}.ftq.signs_in` / `{name}.ftq.signs_out` per tensor. `FtqReader` resolves `"components"` first, then `"signs_in_key"` / `"signs_out_key"`, with fallback to `{name}.ftq.signs_*` / `{name}.signs_*`.

## Row-Trellis (`1 × 128`, `FTQ_FLAG_ROW_TILE`) Layout

Intended for sparse row-lookup tables (such as `token_embd` and large n-gram tables) where single-row extraction must decode without decompressing neighboring rows:

- **Flag**: `FTQ_FLAG_ROW_TILE = (1u << 4)` (`16`). Incompatible with `FTQ_FLAG_ROT_OUT_128` (`2`) and `FTQ_FLAG_VAR_RATE` (`4`); compatible with `FTQ_FLAG_ROT_IN_128` (`1`) and `FTQ_FLAG_CUSTOM_LUT` (`8`).
- **Dimensions & Zero Row Padding**: `padded_rows = rows` (no 16-row or 128-row padding), `padded_cols = align_up(cols, 128)`.
- **Tile Geometry**: Each tile covers `1 × 128` weights (`64` pairs `j ∈ [0, 63]`). `tiles_per_row = padded_cols / 128`; total tile payload size is `rows × tiles_per_row × tile_bytes`, where `tile_bytes = 2 * rate_q3 = nc + 16 * fine_bits` (`16..128` bytes across `rate_q3 ∈ [8, 64]`).
- **Coarse Stream (`bytes [0, nc)`)**: `64` tail-biting Viterbi steps packed MSB-first across an `8 * nc`-bit ring (`nc` bytes, `end_b(j) = ((j + 1) * nc) >> 3`). State extraction uses a circular 24-bit window across `(i0, (i0 + 1) % nc, (i0 + 2) % nc)`.
- **Fine Stream (`bytes [nc, nc + 16 * fine_bits)`)**: `8` groups (`g ∈ [0, 7]`) of `16` columns encoded in the same plane-major sub-planes (`b1` `u16[8]` = 16 B, `b2` `u32[8]` = 32 B, `b4_lo`/`b4_hi` `u32[8]` = 32 B each) as standard `16 × 16` tiles.
- **Row Gather APIs**: `ftq_get_rows_f32` / `ftq_get_rows_f16` (CPU), `ftq_metal_encode_get_rows_f32` (Metal), and `ftq_cuda_get_rows_f32_device` (CUDA) gather requested `row_ids` cleanly.
- **Linear**: Metal `ftq_linear` and the `gemv`/`gemm` F32 entry points multiply row tiles directly (F32 `x`/`y`, any batch, optional `ROT_IN_128`, no epilogue; probe with `FTQ_METAL_HAS_ROW_TILE_LINEAR`), so a tied `token_embd` can also serve as the output head. Cost grows with the batch; decode once to F16 for batches above about 16. Other backends, F16 GEMV, fused epilogues, `dequant_i8` and MoE paths still reject `FTQ_FLAG_ROW_TILE` with `FTQ_ERROR_UNSUPPORTED`.

---

## 7. Native FP4 / FP8 Pass-Through Layout (`FTQ_FLAG_PASSTHROUGH`)

Pass-through mode stores native row-major microscaling FP4 and FP8 payloads and block scales losslessly inside the existing `FTQ1` wire format (`FTQ_FORMAT_VERSION = 1`, `FTQ_ABI_VERSION = 1`, 32-byte `ftq_format`, 32-byte `ftq_moe_class_desc`), with zero offline re-quantization and zero logical-matrix padding (`padded_rows == rows`, `padded_cols == cols`); `FTQ1` blob sections remain 16-byte aligned.

### 7.1 Wire Constants

Defined in [include/ftq/ftq_format.h](../include/ftq/ftq_format.h):

- **Flag & compile-time probe**: `FTQ_FLAG_PASSTHROUGH = (1u << 5)` (`32`), `FTQ_HAS_PASSTHROUGH = 1u`.
  - **Mutual exclusion**: `FTQ_FLAG_PASSTHROUGH` is mutually exclusive with all trellis flags (bits `0..4`: `FTQ_FLAG_ROT_IN_128`, `FTQ_FLAG_ROT_OUT_128`, `FTQ_FLAG_VAR_RATE`, `FTQ_FLAG_CUSTOM_LUT`, `FTQ_FLAG_ROW_TILE`). `flags` must equal `FTQ_FLAG_PASSTHROUGH` exactly.
- **Scale storage dtypes** (append-only; trellis tensors continue to allow only `FTQ_SCALE_FP16` / `FTQ_SCALE_FP32`):
  - `FTQ_SCALE_E8M0 = 2u` — 1 byte/scale, unsigned 8-bit exponent-only scale (`2^(e - 127)`, `0x00 = 2^-127`, `0xFF = NaN`).
  - `FTQ_SCALE_FP8_E4M3 = 3u` — 1 byte/scale, non-negative `float8_e4m3fn` block scale (`0x00..0x7E`).
- **Pass-through payload kinds** (stored in `ftq_format.lut_kind`; disjoint from trellis LUT kinds `0..3`; `ftq_lut_byte_size()` returns `0` for all `FTQ_PT_*` values):
  - `FTQ_PT_E2M1_MXFP4 = 0x10u` — Packed E2M1 (`2` weights/byte, low nibble = even column), `FTQ_SCALE_E8M0`, block `(1, 32)`.
  - `FTQ_PT_E2M1_NVFP4_MUL = 0x11u` — Packed E2M1 (`2` weights/byte, low nibble = even column), `FTQ_SCALE_FP8_E4M3`, block `(1, 16)`, `fine_delta` = F32 multiplier `s`.
  - `FTQ_PT_E2M1_NVFP4_DIV = 0x12u` — Packed E2M1 (`2` weights/byte, low nibble = even column), `FTQ_SCALE_FP8_E4M3`, block `(1, 16)`, `fine_delta` = F32 divisor `g`.
  - `FTQ_PT_E4M3_FP8 = 0x20u` — Row-major `float8_e4m3fn` (`1` weight/byte), `scale_kind ∈ {FTQ_SCALE_E8M0, FTQ_SCALE_FP32, FTQ_SCALE_FP16}`.

### 7.2 Frozen 32-Byte `ftq_format` & `ftq_moe_class_desc` Field Mapping

Both `ftq_format` and `ftq_moe_class_desc` remain 32 bytes (`reserved[2] == {0, 0}` in `ftq_moe_class_desc`). When `(flags & FTQ_FLAG_PASSTHROUGH) != 0u`:

| Field | Semantics under `FTQ_FLAG_PASSTHROUGH` | Present in `ftq_moe_class_desc` |
|---|---|---|
| `rows`, `cols` | Logical matrix dimensions (`rows > 0`, `cols > 0`; FP4 requires `cols % 2 == 0`) | Yes |
| `flags` | Must equal `FTQ_FLAG_PASSTHROUGH` exactly | Yes |
| `rate_q3` | Nominal element bits in q3: `32` (`FTQ_PT_E2M1_*`) or `64` (`FTQ_PT_E4M3_FP8`) | Yes |
| `lut_kind` | `FTQ_PT_*` (`0x10`, `0x11`, `0x12`, `0x20`) | Yes |
| `scale_kind` | `FTQ_SCALE_E8M0`, `FTQ_SCALE_FP8_E4M3`, `FTQ_SCALE_FP32`, or `FTQ_SCALE_FP16` | Yes |
| `fine_delta` | `NVFP4_MUL`: exact IEEE F32 multiplier `s > 0` (finite). `NVFP4_DIV`: exact IEEE F32 divisor `g > 0` (finite). `MXFP4` / `FP8`: exact `+0.0f` (`bits == 0`). | **No** (allows per-expert distinct `global_scale` in one homogeneous MoE class) |
| `lut_id` | `block_rows` (`uint16_t`; `0` means full `rows`) | Yes |
| `lut_version` | `block_cols` (`uint16_t`; `0` means full `cols`) | Yes |

### 7.3 Class Validation vs. Tensor Validation

1. **Class-level validation (`ftq_pt_class_validate`)** — checks `(rows, cols, flags, rate_q3, pt_kind, scale_kind, block_rows, block_cols)` without inspecting `fine_delta`:

| `pt_kind` | `rate_q3` | Allowed `scale_kind` | Allowed `(block_rows, block_cols)` | Shape Constraint |
|---|---:|---|---|---|
| `FTQ_PT_E2M1_MXFP4` | `32` | `FTQ_SCALE_E8M0` | `(1, 32)` | `cols % 2 == 0` |
| `FTQ_PT_E2M1_NVFP4_MUL` / `_DIV` | `32` | `FTQ_SCALE_FP8_E4M3` | `(1, 16)` | `cols % 2 == 0` |
| `FTQ_PT_E4M3_FP8` | `64` | `FTQ_SCALE_E8M0` | `(1, 32)`, `(32, 32)`, `(128, 128)` | `rows > 0, cols > 0` |
| `FTQ_PT_E4M3_FP8` | `64` | `FTQ_SCALE_FP32` or `FTQ_SCALE_FP16` | `(128, 128)`, `(32, 32)`, `(1, 128)`, `(1, 0)`, `(0, 0)` | `rows > 0, cols > 0` |

2. **Tensor-level validation (`ftq_format_validate`)** — runs `ftq_pt_class_validate` and then checks `fine_delta`:
   - `FTQ_PT_E2M1_NVFP4_MUL` / `FTQ_PT_E2M1_NVFP4_DIV`: wire validity requires **only** `isfinite(fine_delta) && fine_delta > 0.0f` (rejects `-0.0`, `0.0`, negative, NaN, and `±Inf` with `FTQ_ERROR_INVALID_ARG`). Wire validity does **not** require `1.0 / g` to be representable in FP32; fast paths that precompute an FP32 reciprocal `inv_g` must independently guard `isfinite(inv_g) && inv_g > 0.0f`.
   - `FTQ_PT_E2M1_MXFP4` / `FTQ_PT_E4M3_FP8`: `fine_delta` must be exact `+0.0f` (all 32 IEEE bits equal `0`).

### 7.4 Section Layout & Alignment Rules

All geometry uses overflow-checked `uint64_t` arithmetic (`<= SIZE_MAX` and row stride `<= PTRDIFF_MAX`) and total `scale_elem_bytes()` (`FP16 → 2`, `FP32 → 4`, `E8M0 → 1`, `FP8_E4M3 → 1`):

- `padded_rows = rows`, `padded_cols = cols` (zero on-disk row/column padding).
- `payload_bytes = rows * ((pt_kind == FTQ_PT_E4M3_FP8) ? cols : (cols / 2))`.
- `eff_br = (block_rows == 0) ? rows : block_rows`, `eff_bc = (block_cols == 0) ? cols : block_cols`.
- `scale_rows = ceil_div(rows, eff_br)`, `scale_cols = ceil_div(cols, eff_bc)`.
- `scales_bytes = scale_rows * scale_cols * scale_elem_bytes(scale_kind)`.
- `lut_bytes = 0`, `signs_in_bytes = 0`, `signs_out_bytes = 0`, `row_meta_entries = 0`, and blob header `flags_ext = 0`.
- In memory (`ftq_tensor` and `ftq_section_spans`): `lut == NULL` (`lut_bytes == 0`), `signs_in == NULL`, `signs_out == NULL`, `row_meta == NULL`.
- **Alignment**:
  - `.ftq` blobs retain 8-byte minimum base pointer alignment and 16-byte section boundaries (`[payload] [scales]`).
  - Independent `ftq_section_spans` require `scales` aligned to `scale_elem_bytes` (`1`, `2`, or `4` bytes) and `payload` 1-byte aligned on CPU.

### 7.5 Bit-Level Decoding

- **FP4 E2M1** (packed 2 weights per byte: low nibble `byte & 0x0F` = even column `2c`, high nibble `byte >> 4` = odd column `2c + 1`):
  - Table `E2M1[0..15] = { +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 }`.
  - Doubled integer magnitudes `E2M1_MAG_X2[0..7] = { 0, 1, 2, 3, 4, 6, 8, 12 }`, sign bit `(code >> 3) & 1`.
- **FP8 E4M3FN**:
  - 256-entry exact table covering finite values `0x00..0x7E` and `0x80..0xFE` (all 254 finite values convert losslessly to normal IEEE binary16).
  - NaN encodings `0x7F` and `0xFF` are rejected by CRC-verified reads and map deterministically to `+0.0f` in total decoders.
- **OCP MX v1.0 E8M0 (`FTQ_SCALE_E8M0`)**:
  - `e ∈ [1..254]` → IEEE F32 bits `((uint32_t)e << 23)` = `2^(e - 127)`.
  - `e == 0x00` → IEEE F32 subnormal bits `0x00400000u` = `2^-127` (not `0.0f`).
  - `e == 0xFF` → OCP NaN (rejected during scale validation; maps to `+0.0f` in total decoders).
- **Normative element reconstruction** (strict left-to-right IEEE F32):
  - `MXFP4`: `E2M1(code) * decode_e8m0(scale)` (extreme `e_max == 254` with `±6` overflows to `±Inf`; exact `MXFP4` `decode(I8)` requires Layer-2 F32 finiteness on every non-zero element and rejects `±Inf` rows with `FTQ_ERROR_UNSUPPORTED`).
  - `NVFP4_MUL`: `(E2M1(code) * decode_e4m3(scale)) * fine_delta` (total decoders map NVFP4 block scales `>= 0x7F` to `+0.0f`).
  - `NVFP4_DIV`: `(E2M1(code) * decode_e4m3(scale)) / fine_delta`
  - `FP8`: `decode_e4m3(byte) * decode_scale(scale)`

### 7.6 Tiered Validation Boundary

| Entry Point | Header & Checked Geometry | Scale Content Scan (`O(scales)`) | Full FP8 Payload NaN Scan (`O(R×C)`) |
|---|---|---|---|
| `ftq_inspect_blob` / `span` / `bundle` | Yes (+ optional CRC32) | No | No |
| `ftq_blob_read` | Yes + CRC32 | **Yes** (rejects E8M0 `0xFF`, NVFP4 `>= 0x7F`, non-finite/negative FP16/FP32) | **Yes** (rejects `0x7F` / `0xFF` with `FTQ_ERROR_CORRUPT`) |
| `ftq_blob_read_nocrc` | Yes (no CRC) | **Yes** | No |
| `ftq_tensor_validate` / `ftq_tensor_from_sections` | Yes | **Yes** | No |
| `ftq_weight_bind` (blob) | Yes (+ CRC if `FTQ_BIND_VERIFY_CRC`) | **Yes** | **Yes** when `FTQ_BIND_VERIFY_CRC` is set |
| `ftq_weight_bind` (`FROM_SECTIONS` / `FROM_HOST_TENSOR`) | Yes (`FTQ_BIND_VERIFY_CRC` → `FTQ_ERROR_UNSUPPORTED`) | **Yes** | No |
| `ftq_moe_table_create` / `update_slot` | Yes | **Yes** (failure quarantines slot) | No (total decode tables map `0x7F` / `0xFF` to `+0.0f`) |
| `ftq_moe_grouped` (CPU hot path) | Header + geometry + class via internal no-scan view | No (pre-validated caller-trusted blobs) | No |

### 7.7 Safetensors v1 Hybrid Schema & Requirement-Based Ordering

Pass-through tensors coexist with trellis tensors inside the same Safetensors v1 container (`__metadata__["ftq.schema"] = "1"` and `ftq.manifest`):

- **Component dtypes & 2D shapes**:
  - `MXFP4`: `payload` `U8` (or upstream `I8`) `[rows, cols // 2]`; `scales` `U8` (writer) or `F8_E8M0` (upstream reader) `[rows, ceil(cols / 32)]`.
  - `NVFP4_MUL` / `NVFP4_DIV`: `payload` `U8` `[rows, cols // 2]`; `scales` `F8_E4M3` `[rows, ceil(cols / 16)]`; exact F32 bits stored in manifest `fine_delta_bits`.
  - `FP8` / `MXFP8`: `payload` `F8_E4M3` `[rows, cols]`; `scales` `F32` / `F16` / `U8` / `F8_E8M0` `[scale_rows, scale_cols]`.
- **Requirement-based tensor ordering (`8 B → 4 B → 2 B → 1 B`)**: Because Safetensors packs tensors contiguously with zero inter-tensor gaps, `SafetensorsWriter` schedules components by **required runtime alignment descending** rather than dtype name, inserting compatible `2 B`/`1 B` chunks as zero-gap spacers after non-4B-multiple `4 B` chunks (e.g., odd-length `ROW_TILE` payloads) so subsequent `4 B`/`8 B` tensors stay naturally aligned:
  1. **8 B**: `row_meta` (even though stored as `U8`), `F64` / `I64` / `U64`.
  2. **4 B**: trellis `payload` (even though stored as `U8`), `F32` / `I32` / `U32`.
  3. **2 B**: `F16` / `BF16` / `I16` / `U16` (including `F16` custom LUTs).
  4. **1 B**: pass-through `payload`, 1-byte pass-through `scales` (`E8M0` / `FP8_E4M3`), `I8` custom LUTs, `signs_in`, `signs_out`.
- `FtqReader` enforces 1-byte alignment on pass-through payloads while preserving 4-byte alignment on trellis payloads and 8-byte alignment on `row_meta`, and recognizes `"F8_E8M0"` and `"F8_E4M3"` (plus `"F8_E5M2"` and `"BOOL"` in `open_safetensors_raw()`) as read-only zero-copy NumPy views.
