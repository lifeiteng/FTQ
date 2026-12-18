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
- Physical safetensors components (packed contiguously with zero inter-tensor gaps per the official Safetensors specification; the JSON header is space-padded so the data section starts on a 16-byte file offset):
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
- **Row Gather APIs**: `ftq_get_rows_f32` / `ftq_get_rows_f16` (CPU), `ftq_metal_encode_get_rows_f32` (Metal), and `ftq_cuda_get_rows_f32_device` (CUDA) gather requested `row_ids` cleanly; matrix multiplication / `dequant_i8` / MoE paths reject `FTQ_FLAG_ROW_TILE` with `FTQ_ERROR_UNSUPPORTED`.
