// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_LUT_LOAD_GLSL
#define FTQ_LUT_LOAD_GLSL

// Expects in including shader:
//   BlobBuf { uint blob[]; };
//   LutBuf  { uint lut_words[]; };
//   shared uint sm_lut_h2[1024];
void ftq_load_lut_h2_to_smem(uint tid, uint nthr, uint flags, uint lut_kind,
                             uint blob_lut_byte_off, uint builtin_lut_u32_off,
                             uint lut_entries) {
    bool is_custom = (flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
    bool is_i8 = (lut_kind == FTQ_LUT_INT8_1024 || lut_kind == FTQ_LUT_INT8_512);
    if (is_custom) {
        uint base_w = blob_lut_byte_off >> 2u;
        if (lut_kind == FTQ_LUT_E2M1_1024) {
            for (uint i = tid; i < lut_entries; i += nthr) {
                uint raw = blob[base_w + (i >> 2u)];
                uint b = (raw >> (8u * (i & 3u))) & 0xFFu;
                sm_lut_h2[i] = custom_e2m1_byte_to_half2_u32(b);
            }
        } else if (is_i8) {
            for (uint i = tid; i < lut_entries; i += nthr) {
                uint raw = blob[base_w + (i >> 1u)];
                uint pair16 = ((i & 1u) != 0u) ? (raw >> 16u) : (raw & 0xFFFFu);
                sm_lut_h2[i] = custom_i8_pair_to_half2_u32(pair16);
            }
        } else {
            for (uint i = tid; i < lut_entries; i += nthr) {
                sm_lut_h2[i] = blob[base_w + i];
            }
        }
    } else {
        for (uint i = tid; i < lut_entries; i += nthr) {
            sm_lut_h2[i] = lut_words[builtin_lut_u32_off + i];
        }
    }
    barrier();
}

#endif // FTQ_LUT_LOAD_GLSL
