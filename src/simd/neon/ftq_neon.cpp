// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ ARM64 NEON kernels.
#include "ftq_internal.hpp"
#include <arm_neon.h>
#include <array>
#include <cmath>
#include <cstring>

namespace ftq_internal {
namespace {

using Vec = float32x4_t;
constexpr unsigned lanes = 4;
struct Row {
    Vec part[16 / lanes];
};

inline Vec multiply_add(Vec acc, Vec a, Vec b) { return vfmaq_f32(acc, a, b); }
inline float sum(Vec v) { return vaddvq_f32(v); }

struct CpuRingRowPlan {
    uint8_t w0_idx, w1_idx, w2_idx;
    uint8_t use_bc_mask;
    uint8_t shifts[8];
};

constexpr CpuRingRowPlan make_cpu_ring_row_plan(unsigned r, unsigned nc) {
    CpuRingRowPlan p{};
    const unsigned words = nc >> 1;
    const int start_bit = int(r * nc + (nc >> 3)) - 16;
    const unsigned first_bit = (start_bit < 0) ? unsigned(start_bit + int(words * 32u)) : unsigned(start_bit);
    p.w0_idx = static_cast<uint8_t>(first_bit >> 5);
    unsigned w1 = p.w0_idx + 1u;
    if (w1 >= words) w1 -= words;
    unsigned w2 = p.w0_idx + 2u;
    if (w2 >= words) w2 -= words;
    p.w1_idx = static_cast<uint8_t>(w1);
    p.w2_idx = static_cast<uint8_t>(w2);
    const int origin = (start_bit < 0) ? -32 : int(unsigned(p.w0_idx) * 32u);
    p.use_bc_mask = 0u;
    for (unsigned i = 0; i < 8u; ++i) {
        const int sbit = int(((8u * r + i + 1u) * nc) >> 3) - 16;
        const unsigned pos = unsigned(sbit - origin);
        if (pos > 48u) {
            p.use_bc_mask |= static_cast<uint8_t>(1u << i);
            p.shifts[i] = static_cast<uint8_t>(80u - pos);
        } else {
            p.shifts[i] = static_cast<uint8_t>(48u - pos);
        }
    }
    return p;
}

template <unsigned Nc>
constexpr std::array<CpuRingRowPlan, 16> make_ring_table() {
    std::array<CpuRingRowPlan, 16> tbl{};
    for (unsigned r = 0; r < 16u; ++r) tbl[r] = make_cpu_ring_row_plan(r, Nc);
    return tbl;
}

constexpr auto kRingPlan16 = make_ring_table<16>();
constexpr auto kRingPlan18 = make_ring_table<18>();
constexpr auto kRingPlan20 = make_ring_table<20>();
constexpr auto kRingPlan22 = make_ring_table<22>();
constexpr auto kRingPlan24 = make_ring_table<24>();
constexpr auto kRingPlan26 = make_ring_table<26>();
constexpr auto kRingPlan28 = make_ring_table<28>();
constexpr auto kRingPlan30 = make_ring_table<30>();
constexpr auto kRingPlan34 = make_ring_table<34>();
constexpr auto kRingPlan36 = make_ring_table<36>();
constexpr auto kRingPlan38 = make_ring_table<38>();
constexpr auto kRingPlan40 = make_ring_table<40>();
constexpr auto kRingPlan42 = make_ring_table<42>();
constexpr auto kRingPlan44 = make_ring_table<44>();
constexpr auto kRingPlan46 = make_ring_table<46>();

inline const CpuRingRowPlan *ring_plans_for_nc(unsigned nc) {
    switch (nc) {
        case 40u: return kRingPlan40.data();
        case 44u: return kRingPlan44.data();
        case 36u: return kRingPlan36.data();
        case 24u: return kRingPlan24.data();
        case 28u: return kRingPlan28.data();
        case 20u: return kRingPlan20.data();
        case 16u: return kRingPlan16.data();
        case 18u: return kRingPlan18.data();
        case 22u: return kRingPlan22.data();
        case 26u: return kRingPlan26.data();
        case 30u: return kRingPlan30.data();
        case 34u: return kRingPlan34.data();
        case 38u: return kRingPlan38.data();
        case 42u: return kRingPlan42.data();
        case 46u: return kRingPlan46.data();
        default: return nullptr;
    }
}

enum class RingMode { Nc32, Plans, Generic };

template <bool Nc32>
inline void extract_row_states_from_tile(const uint8_t *tile, unsigned nc, unsigned row,
                                         const CpuRingRowPlan *plans, uint32_t states[8]) {
    if constexpr (Nc32) {
        const uint32_t prev_lo = load_le32(tile + 4u * ((row - 1u) & 15u)) & 0xFFFFu;
        const uint64_t bits = (uint64_t(prev_lo) << 32) | load_le32(tile + 4u * row);
        for (unsigned i = 0; i < 8u; ++i) states[i] = uint16_t(bits >> (28u - 4u * i));
    } else if (plans != nullptr) {
        const CpuRingRowPlan &rp = plans[row];
        const uint64_t ab =
            (uint64_t(load_le32(tile + 4u * rp.w0_idx)) << 32) | load_le32(tile + 4u * rp.w1_idx);
        const uint64_t bc = (ab << 32) | load_le32(tile + 4u * rp.w2_idx);
        for (unsigned p = 0; p < 8u; ++p) {
            const uint64_t src = ((rp.use_bc_mask >> p) & 1u) ? bc : ab;
            states[p] = uint16_t(src >> rp.shifts[p]);
        }
    } else {
        uint32_t cw[32];
        const unsigned words = nc >> 1;
        for (unsigned w = 0; w < words; ++w) cw[w] = load_le32(tile + 4u * w);
        for (unsigned i = 0; i < 8u; ++i)
            states[i] = ftq_extract_state_tb(cw, ftq_pair_end_bit(row * 8u + i, nc), nc);
    }
}

inline uint64_t lookup_pair_bits(uint32_t s, const PairLutF32 &lut) {
    const uint32_t h = s * FTQ_FIB_HASH;
    const uint32_t idx = (h >> lut.shift) & lut.mask;
    uint64_t ab;
    std::memcpy(&ab, lut.ab + 2u * idx, sizeof(ab));
    const uint64_t smask =
        (uint64_t(h & 0x00008000u) << 16) | (uint64_t(h & 0x80000000u) << 32);
    return ab ^ smask;
}

template <RingMode Mode>
inline Row coarse_row_lut(const uint8_t *tile, unsigned nc, unsigned row,
                          const CpuRingRowPlan *plans, const PairLutF32 &lut) {
    Row result;
    if constexpr (Mode == RingMode::Nc32) {
        const uint32_t prev_lo = load_le32(tile + 4u * ((row - 1u) & 15u)) & 0xFFFFu;
        const uint64_t bits = (uint64_t(prev_lo) << 32) | load_le32(tile + 4u * row);
        for (unsigned i = 0; i < 4u; ++i) {
            const uint64_t p0 = lookup_pair_bits(uint16_t(bits >> (28u - 8u * i)), lut);
            const uint64_t p1 = lookup_pair_bits(uint16_t(bits >> (24u - 8u * i)), lut);
            result.part[i] = vreinterpretq_f32_u64(vcombine_u64(vcreate_u64(p0), vcreate_u64(p1)));
        }
    } else if constexpr (Mode == RingMode::Plans) {
        uint32_t states[8];
        extract_row_states_from_tile<false>(tile, nc, row, plans, states);
        const int32x4_t shift = vdupq_n_s32(-static_cast<int>(lut.shift));
        const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
        const uint32x4_t mask_v = vdupq_n_u32(lut.mask);
        const uint32x4_t fib_v = vdupq_n_u32(FTQ_FIB_HASH);
        for (unsigned i = 0; i < 8u; i += 4u) {
            const uint32x4_t h = vmulq_u32(vld1q_u32(states + i), fib_v);
            const uint32x4_t idx = vandq_u32(vshlq_u32(h, shift), mask_v);
            const uint16x8_t h16 = vreinterpretq_u16_u32(h);
            const uint32x4_t s01 = vandq_u32(vshll_n_u16(vget_low_u16(h16), 16), sign_mask);
            const uint32x4_t s23 = vandq_u32(vshll_high_n_u16(h16, 16), sign_mask);
            const float32x4_t p01 = vcombine_f32(vld1_f32(lut.ab + 2u * vgetq_lane_u32(idx, 0)),
                                                 vld1_f32(lut.ab + 2u * vgetq_lane_u32(idx, 1)));
            const float32x4_t p23 = vcombine_f32(vld1_f32(lut.ab + 2u * vgetq_lane_u32(idx, 2)),
                                                 vld1_f32(lut.ab + 2u * vgetq_lane_u32(idx, 3)));
            result.part[i / 2u + 0u] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(p01), s01));
            result.part[i / 2u + 1u] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(p23), s23));
        }
    } else {
        uint32_t states[8];
        extract_row_states_from_tile<false>(tile, nc, row, nullptr, states);
        for (unsigned i = 0; i < 4u; ++i) {
            const uint64_t p0 = lookup_pair_bits(states[2u * i], lut);
            const uint64_t p1 = lookup_pair_bits(states[2u * i + 1u], lut);
            result.part[i] = vreinterpretq_f32_u64(vcombine_u64(vcreate_u64(p0), vcreate_u64(p1)));
        }
    }
    return result;
}

inline uint8x16_t unpack_fine_1bit(const uint8_t *p1, unsigned r) {
    static const uint8x16_t kTbl1 = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const int8x16_t kSh1 = {0, -1, -2, -3, -4, -5, -6, -7, 0, -1, -2, -3, -4, -5, -6, -7};
    const uint16_t b1 = load_le16(p1 + 2u * r);
    const uint8x16_t v = vreinterpretq_u8_u16(vdupq_n_u16(b1));
    return vandq_u8(vshlq_u8(vqtbl1q_u8(v, kTbl1), kSh1), vdupq_n_u8(1));
}

inline uint8x16_t unpack_fine_2bit(const uint8_t *p2, unsigned r) {
    static const uint8x16_t kTbl2 = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    static const int8x16_t kSh2 = {0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6};
    const uint32_t b2 = load_le32(p2 + 4u * r);
    const uint8x16_t v = vreinterpretq_u8_u32(vdupq_n_u32(b2));
    return vandq_u8(vshlq_u8(vqtbl1q_u8(v, kTbl2), kSh2), vdupq_n_u8(3));
}

inline uint8x16_t unpack_fine_4bit(const uint8_t *p4, unsigned r) {
    const uint32_t lo = load_le32(p4 + 4u * r);
    const uint32_t hi = load_le32(p4 + 64u + 4u * r);
    const uint8x8_t v = vreinterpret_u8_u32(vcreate_u32(uint64_t(lo) | (uint64_t(hi) << 32)));
    const uint8x8_t even = vand_u8(v, vdup_n_u8(0x0Fu));
    const uint8x8_t odd = vshr_n_u8(v, 4);
    return vcombine_u8(vzip1_u8(even, odd), vzip2_u8(even, odd));
}

template <unsigned Fb>
inline uint8x16_t unpack_fine_u8_static(const uint8_t *fine_base, unsigned r) {
    if constexpr (Fb == 0u) {
        return vdupq_n_u8(0);
    } else if constexpr (Fb == 1u) {
        return unpack_fine_1bit(fine_base, r);
    } else if constexpr (Fb == 2u) {
        return unpack_fine_2bit(fine_base, r);
    } else if constexpr (Fb == 3u) {
        const uint8x16_t u2 = unpack_fine_2bit(fine_base, r);
        const uint8x16_t u1 = unpack_fine_1bit(fine_base + 64u, r);
        return vorrq_u8(u2, vshlq_n_u8(u1, 2));
    } else if constexpr (Fb == 4u) {
        return unpack_fine_4bit(fine_base, r);
    } else if constexpr (Fb == 5u) {
        const uint8x16_t u4 = unpack_fine_4bit(fine_base, r);
        const uint8x16_t u1 = unpack_fine_1bit(fine_base + 128u, r);
        return vorrq_u8(u4, vshlq_n_u8(u1, 4));
    } else {
        const uint8x16_t u4 = unpack_fine_4bit(fine_base, r);
        const uint8x16_t u2 = unpack_fine_2bit(fine_base + 128u, r);
        return vorrq_u8(u4, vshlq_n_u8(u2, 4));
    }
}

inline uint8x16_t unpack_fine_u8_dyn(const uint8_t *fine_base, unsigned fb, unsigned r) {
    switch (fb) {
        case 0u: return vdupq_n_u8(0);
        case 1u: return unpack_fine_u8_static<1u>(fine_base, r);
        case 2u: return unpack_fine_u8_static<2u>(fine_base, r);
        case 3u: return unpack_fine_u8_static<3u>(fine_base, r);
        case 4u: return unpack_fine_u8_static<4u>(fine_base, r);
        case 5u: return unpack_fine_u8_static<5u>(fine_base, r);
        default: return unpack_fine_u8_static<6u>(fine_base, r);
    }
}

inline Row u8_to_row_f32(uint8x16_t bytes) {
    const uint16x8_t lo = vmovl_u8(vget_low_u8(bytes));
    const uint16x8_t hi = vmovl_high_u8(bytes);
    return {{vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), vcvtq_f32_u32(vmovl_high_u16(lo)),
             vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), vcvtq_f32_u32(vmovl_high_u16(hi))}};
}

inline uint8x16_t e2m1_states_to_codes16(const uint32_t states[8], const uint8_t *e2m1_packed) {
    uint8_t sb[8];
    for (unsigned i = 0; i < 8u; ++i) {
        const uint32_t h = states[i] * FTQ_FIB_HASH;
        const uint8_t raw = e2m1_packed[(h >> 21) & 1023u];
        const uint8_t signs = static_cast<uint8_t>(((h >> 12) & 0x08u) | ((h >> 24) & 0x80u));
        sb[i] = static_cast<uint8_t>(raw | signs);
    }
    uint64_t p64 = 0;
    std::memcpy(&p64, sb, sizeof(p64));
    const uint8x8_t raw8 = vcreate_u8(p64);
    const uint8x8_t lo_nib = vand_u8(raw8, vdup_n_u8(0x0Fu));
    const uint8x8_t hi_nib = vshr_n_u8(raw8, 4);
    return vcombine_u8(vzip1_u8(lo_nib, hi_nib), vzip2_u8(lo_nib, hi_nib));
}

inline int8x16_t e2m1_states_to_s8(const uint32_t states[8], const uint8_t *e2m1_packed) {
    static const int8x16_t kE2M1SignedI8 = {
        0, 8, 16, 24, 32, 48, 64, 96,
        0, -8, -16, -24, -32, -48, -64, -96
    };
    return vqtbl1q_s8(kE2M1SignedI8, e2m1_states_to_codes16(states, e2m1_packed));
}

void decode_tile_f32_neon(const uint8_t *tile, uint32_t nc, uint32_t fb, float delta,
                          const PairLutF32 &lut, const float *scales, float *dst, ptrdiff_t stride,
                          uint32_t rows, uint32_t cols) {
    const unsigned words = nc >> 1;
    const CpuRingRowPlan *plans = ring_plans_for_nc(nc);
    const uint8_t *fine_base = tile + 4u * words;
    const Vec half = vdupq_n_f32(0.5f * ((1u << fb) - 1u));
    const bool nc32 = (nc == 32u);
    for (unsigned r = 0; r < rows; ++r) {
        Row weights = nc32 ? coarse_row_lut<RingMode::Nc32>(tile, nc, r, nullptr, lut)
                           : (plans ? coarse_row_lut<RingMode::Plans>(tile, nc, r, plans, lut)
                                    : coarse_row_lut<RingMode::Generic>(tile, nc, r, nullptr, lut));
        if (fb) {
            const Row fine = u8_to_row_f32(unpack_fine_u8_dyn(fine_base, fb, r));
            for (unsigned p = 0; p < 16u / lanes; ++p) {
                const Vec offset = vsubq_f32(fine.part[p], half);
                weights.part[p] = vaddq_f32(weights.part[p], vmulq_n_f32(offset, delta));
            }
        }
        float tail[16];
        float *out = dst + ptrdiff_t(r) * stride;
        float *full = cols == 16u ? out : tail;
        const Vec sc = vdupq_n_f32(scales[r]);
        for (unsigned p = 0; p < 16u / lanes; ++p)
            vst1q_f32(full + p * lanes, vmulq_f32(weights.part[p], sc));
        if (cols != 16u) std::memcpy(out, tail, cols * sizeof(float));
    }
}

inline void fma_row4(Vec &acc, const Row &v, const Vec &x0, const Vec &x1,
                     const Vec &x2, const Vec &x3) {
    acc = multiply_add(acc, v.part[0], x0);
    acc = multiply_add(acc, v.part[1], x1);
    acc = multiply_add(acc, v.part[2], x2);
    acc = multiply_add(acc, v.part[3], x3);
}

template <RingMode Mode, unsigned Fb, unsigned NB>
void gemm_tile_row_spec(const uint8_t *tiles, uint32_t count, uint32_t nc, float delta,
                        const PairLutF32 &lut, const float *scales,
                        const float *const *x_ptrs, float *const *y_ptrs, uint32_t rows) {
    const unsigned words = nc >> 1;
    const size_t tile_bytes = size_t(4u * words) + size_t(32u * Fb);
    const CpuRingRowPlan *plans = (Mode == RingMode::Plans) ? ring_plans_for_nc(nc) : nullptr;
    constexpr uint32_t K_BLK = 64u;

    if constexpr (Fb == 0u) {
        Vec coarse_all[NB][16]{};
        for (uint32_t t0 = 0; t0 < count; t0 += K_BLK) {
            const uint32_t t1 = (t0 + K_BLK < count) ? (t0 + K_BLK) : count;
            if constexpr (Mode == RingMode::Nc32) {
                if (rows == 16u) {
                    if constexpr (NB == 1u) {
                        for (uint32_t r0 = 0; r0 < 16u; r0 += 4u) {
                            Vec a0{}, a1{}, a2{}, a3{};
                            for (uint32_t t = t0; t < t1; ++t) {
                                const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                                const float *xp = x_ptrs[0] + size_t(t) * 16u;
                                const Vec x0 = vld1q_f32(xp + 0), x1 = vld1q_f32(xp + 4);
                                const Vec x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
                                fma_row4(a0, coarse_row_lut<Mode>(tile, nc, r0 + 0u, plans, lut), x0, x1, x2, x3);
                                fma_row4(a1, coarse_row_lut<Mode>(tile, nc, r0 + 1u, plans, lut), x0, x1, x2, x3);
                                fma_row4(a2, coarse_row_lut<Mode>(tile, nc, r0 + 2u, plans, lut), x0, x1, x2, x3);
                                fma_row4(a3, coarse_row_lut<Mode>(tile, nc, r0 + 3u, plans, lut), x0, x1, x2, x3);
                            }
                            coarse_all[0][r0 + 0u] = vaddq_f32(coarse_all[0][r0 + 0u], a0);
                            coarse_all[0][r0 + 1u] = vaddq_f32(coarse_all[0][r0 + 1u], a1);
                            coarse_all[0][r0 + 2u] = vaddq_f32(coarse_all[0][r0 + 2u], a2);
                            coarse_all[0][r0 + 3u] = vaddq_f32(coarse_all[0][r0 + 3u], a3);
                        }
                    } else {
                        for (uint32_t r0 = 0; r0 < 16u; r0 += 2u) {
                            Vec a0[NB]{}, a1[NB]{};
                            for (uint32_t t = t0; t < t1; ++t) {
                                const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                                const Row w0 = coarse_row_lut<Mode>(tile, nc, r0 + 0u, plans, lut);
                                const Row w1 = coarse_row_lut<Mode>(tile, nc, r0 + 1u, plans, lut);
                                for (unsigned b = 0; b < NB; ++b) {
                                    const float *xp = x_ptrs[b] + size_t(t) * 16u;
                                    const Vec x0 = vld1q_f32(xp + 0), x1 = vld1q_f32(xp + 4);
                                    const Vec x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
                                    fma_row4(a0[b], w0, x0, x1, x2, x3);
                                    fma_row4(a1[b], w1, x0, x1, x2, x3);
                                }
                            }
                            for (unsigned b = 0; b < NB; ++b) {
                                coarse_all[b][r0 + 0u] = vaddq_f32(coarse_all[b][r0 + 0u], a0[b]);
                                coarse_all[b][r0 + 1u] = vaddq_f32(coarse_all[b][r0 + 1u], a1[b]);
                            }
                        }
                    }
                } else {
                    for (uint32_t t = t0; t < t1; ++t) {
                        const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                        for (uint32_t r = 0; r < rows; ++r) {
                            const Row w = coarse_row_lut<Mode>(tile, nc, r, plans, lut);
                            for (unsigned b = 0; b < NB; ++b) {
                                const float *xp = x_ptrs[b] + size_t(t) * 16u;
                                fma_row4(coarse_all[b][r], w,
                                         vld1q_f32(xp + 0), vld1q_f32(xp + 4),
                                         vld1q_f32(xp + 8), vld1q_f32(xp + 12));
                            }
                        }
                    }
                }
            } else {
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                    for (uint32_t r = 0; r < rows; ++r) {
                        const Row w = coarse_row_lut<Mode>(tile, nc, r, plans, lut);
                        for (unsigned b = 0; b < NB; ++b) {
                            const float *xp = x_ptrs[b] + size_t(t) * 16u;
                            fma_row4(coarse_all[b][r], w,
                                     vld1q_f32(xp + 0), vld1q_f32(xp + 4),
                                     vld1q_f32(xp + 8), vld1q_f32(xp + 12));
                        }
                    }
                }
            }
        }
        for (unsigned b = 0; b < NB; ++b) {
            for (unsigned r = 0; r < rows; ++r) {
                y_ptrs[b][r] = scales[r] * sum(coarse_all[b][r]);
            }
        }
    } else {
        Vec coarse_all[NB][16]{}, fine_all[NB][16]{};
        Vec xsum[NB]{};
        for (unsigned b = 0; b < NB; ++b) xsum[b] = vdupq_n_f32(0.0f);
        for (uint32_t t0 = 0; t0 < count; t0 += K_BLK) {
            const uint32_t t1 = (t0 + K_BLK < count) ? (t0 + K_BLK) : count;
            if constexpr (Mode == RingMode::Nc32) {
                if (rows == 16u) {
                    if constexpr (NB == 1u) {
                        for (uint32_t r0 = 0; r0 < 16u; r0 += 4u) {
                            Vec c0{}, c1{}, c2{}, c3{};
                            Vec f0{}, f1{}, f2{}, f3{};
                            for (uint32_t t = t0; t < t1; ++t) {
                                const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                                const uint8_t *fine_base = tile + 4u * words;
                                const float *xp = x_ptrs[0] + size_t(t) * 16u;
                                const Vec x0 = vld1q_f32(xp + 0), x1 = vld1q_f32(xp + 4);
                                const Vec x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
                                if (r0 == 0u) {
                                    xsum[0] = vaddq_f32(xsum[0], vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
                                }
                                fma_row4(c0, coarse_row_lut<Mode>(tile, nc, r0 + 0u, plans, lut), x0, x1, x2, x3);
                                fma_row4(f0, u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r0 + 0u)), x0, x1, x2, x3);
                                fma_row4(c1, coarse_row_lut<Mode>(tile, nc, r0 + 1u, plans, lut), x0, x1, x2, x3);
                                fma_row4(f1, u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r0 + 1u)), x0, x1, x2, x3);
                                fma_row4(c2, coarse_row_lut<Mode>(tile, nc, r0 + 2u, plans, lut), x0, x1, x2, x3);
                                fma_row4(f2, u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r0 + 2u)), x0, x1, x2, x3);
                                fma_row4(c3, coarse_row_lut<Mode>(tile, nc, r0 + 3u, plans, lut), x0, x1, x2, x3);
                                fma_row4(f3, u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r0 + 3u)), x0, x1, x2, x3);
                            }
                            coarse_all[0][r0 + 0u] = vaddq_f32(coarse_all[0][r0 + 0u], c0);
                            coarse_all[0][r0 + 1u] = vaddq_f32(coarse_all[0][r0 + 1u], c1);
                            coarse_all[0][r0 + 2u] = vaddq_f32(coarse_all[0][r0 + 2u], c2);
                            coarse_all[0][r0 + 3u] = vaddq_f32(coarse_all[0][r0 + 3u], c3);
                            fine_all[0][r0 + 0u] = vaddq_f32(fine_all[0][r0 + 0u], f0);
                            fine_all[0][r0 + 1u] = vaddq_f32(fine_all[0][r0 + 1u], f1);
                            fine_all[0][r0 + 2u] = vaddq_f32(fine_all[0][r0 + 2u], f2);
                            fine_all[0][r0 + 3u] = vaddq_f32(fine_all[0][r0 + 3u], f3);
                        }
                    } else {
                        for (uint32_t r = 0; r < 16u; ++r) {
                            Vec cb[NB]{}, fb_acc[NB]{};
                            for (uint32_t t = t0; t < t1; ++t) {
                                const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                                const uint8_t *fine_base = tile + 4u * words;
                                const Row wc = coarse_row_lut<Mode>(tile, nc, r, plans, lut);
                                const Row wf = u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r));
                                for (unsigned b = 0; b < NB; ++b) {
                                    const float *xp = x_ptrs[b] + size_t(t) * 16u;
                                    const Vec x0 = vld1q_f32(xp + 0), x1 = vld1q_f32(xp + 4);
                                    const Vec x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
                                    if (r == 0u) {
                                        xsum[b] = vaddq_f32(xsum[b], vaddq_f32(vaddq_f32(x0, x1), vaddq_f32(x2, x3)));
                                    }
                                    fma_row4(cb[b], wc, x0, x1, x2, x3);
                                    fma_row4(fb_acc[b], wf, x0, x1, x2, x3);
                                }
                            }
                            for (unsigned b = 0; b < NB; ++b) {
                                coarse_all[b][r] = vaddq_f32(coarse_all[b][r], cb[b]);
                                fine_all[b][r] = vaddq_f32(fine_all[b][r], fb_acc[b]);
                            }
                        }
                    }
                } else {
                    for (uint32_t t = t0; t < t1; ++t) {
                        const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                        const uint8_t *fine_base = tile + 4u * words;
                        for (unsigned b = 0; b < NB; ++b) {
                            const float *xp = x_ptrs[b] + size_t(t) * 16u;
                            xsum[b] = vaddq_f32(xsum[b], vaddq_f32(
                                vaddq_f32(vld1q_f32(xp + 0), vld1q_f32(xp + 4)),
                                vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12))));
                        }
                        for (uint32_t r = 0; r < rows; ++r) {
                            const Row wc = coarse_row_lut<Mode>(tile, nc, r, plans, lut);
                            const Row wf = u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r));
                            for (unsigned b = 0; b < NB; ++b) {
                                const float *xp = x_ptrs[b] + size_t(t) * 16u;
                                const Vec x0 = vld1q_f32(xp + 0), x1 = vld1q_f32(xp + 4);
                                const Vec x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
                                fma_row4(coarse_all[b][r], wc, x0, x1, x2, x3);
                                fma_row4(fine_all[b][r], wf, x0, x1, x2, x3);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint8_t *tile = tiles + size_t(t) * tile_bytes;
                    const uint8_t *fine_base = tile + 4u * words;
                    for (unsigned b = 0; b < NB; ++b) {
                        const float *xp = x_ptrs[b] + size_t(t) * 16u;
                        xsum[b] = vaddq_f32(xsum[b], vaddq_f32(
                            vaddq_f32(vld1q_f32(xp + 0), vld1q_f32(xp + 4)),
                            vaddq_f32(vld1q_f32(xp + 8), vld1q_f32(xp + 12))));
                    }
                    for (uint32_t r = 0; r < rows; ++r) {
                        const Row wc = coarse_row_lut<Mode>(tile, nc, r, plans, lut);
                        const Row wf = u8_to_row_f32(unpack_fine_u8_static<Fb>(fine_base, r));
                        for (unsigned b = 0; b < NB; ++b) {
                            const float *xp = x_ptrs[b] + size_t(t) * 16u;
                            const Vec x0 = vld1q_f32(xp + 0), x1 = vld1q_f32(xp + 4);
                            const Vec x2 = vld1q_f32(xp + 8), x3 = vld1q_f32(xp + 12);
                            fma_row4(coarse_all[b][r], wc, x0, x1, x2, x3);
                            fma_row4(fine_all[b][r], wf, x0, x1, x2, x3);
                        }
                    }
                }
            }
        }
        const float half_f = 0.5f * float((1u << Fb) - 1u);
        for (unsigned b = 0; b < NB; ++b) {
            const float bias = half_f * sum(xsum[b]);
            for (unsigned r = 0; r < rows; ++r) {
                const float dot = sum(coarse_all[b][r]) + delta * (sum(fine_all[b][r]) - bias);
                y_ptrs[b][r] = scales[r] * dot;
            }
        }
    }
}

template <RingMode Mode, unsigned NB>
void gemm_dispatch_fb(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                      float delta, const PairLutF32 &lut, const float *scales,
                      const float *const *x_ptrs, float *const *y_ptrs, uint32_t rows) {
    switch (fb) {
        case 0u: gemm_tile_row_spec<Mode, 0u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
        case 1u: gemm_tile_row_spec<Mode, 1u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
        case 2u: gemm_tile_row_spec<Mode, 2u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
        case 3u: gemm_tile_row_spec<Mode, 3u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
        case 4u: gemm_tile_row_spec<Mode, 4u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
        case 5u: gemm_tile_row_spec<Mode, 5u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
        default: gemm_tile_row_spec<Mode, 6u, NB>(tiles, count, nc, delta, lut, scales, x_ptrs, y_ptrs, rows); break;
    }
}

template <unsigned NB>
void gemm_dispatch_mode(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                        float delta, const PairLutF32 &lut, const float *scales,
                        const float *const *x_ptrs, float *const *y_ptrs, uint32_t rows) {
    if (nc == 32u) {
        gemm_dispatch_fb<RingMode::Nc32, NB>(tiles, count, nc, fb, delta, lut, scales, x_ptrs, y_ptrs, rows);
    } else if (ring_plans_for_nc(nc) != nullptr) {
        gemm_dispatch_fb<RingMode::Plans, NB>(tiles, count, nc, fb, delta, lut, scales, x_ptrs, y_ptrs, rows);
    } else {
        gemm_dispatch_fb<RingMode::Generic, NB>(tiles, count, nc, fb, delta, lut, scales, x_ptrs, y_ptrs, rows);
    }
}

void gemv_tile_row_f32_neon(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                            float delta, const PairLutF32 &lut, const float *scales, const float *x,
                            float *y, uint32_t rows) {
    const float *x1[1] = {x};
    float *y1[1] = {y};
    gemm_dispatch_mode<1u>(tiles, count, nc, fb, delta, lut, scales, x1, y1, rows);
}

void f32_to_f16_row_neon(const float *src, uint16_t *dst, uint32_t count) {
    uint32_t c = 0u;
    for (; c + 8u <= count; c += 8u) {
        const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + c));
        const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + c + 4u));
        vst1q_u16(dst + c, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    }
    for (; c < count; ++c) dst[c] = fp32_to_fp16(src[c]);
}

void quantize_row_absmax_i8_neon(const float *src, int8_t *dst, uint32_t cols, float *out_scale) {
    Vec vmx0 = vdupq_n_f32(0.0f), vmx1 = vdupq_n_f32(0.0f);
    uint32_t c = 0u;
    for (; c + 8u <= cols; c += 8u) {
        vmx0 = vmaxnmq_f32(vmx0, vabsq_f32(vld1q_f32(src + c)));
        vmx1 = vmaxnmq_f32(vmx1, vabsq_f32(vld1q_f32(src + c + 4u)));
    }
    float mx = vmaxnmvq_f32(vmaxnmq_f32(vmx0, vmx1));
    for (; c < cols; ++c) {
        float a = std::fabs(src[c]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0f) || mx < 0x1.0p-116f || !std::isfinite(127.0f / mx)) {
        quantize_row_absmax_i8_from_absmax_scalar(src, dst, cols, mx, out_scale);
        return;
    }
    const float sc = mx / 127.0f;
    const float inv_sc = 127.0f / mx;
    *out_scale = sc;

    const float32x4_t vinv = vdupq_n_f32(inv_sc);
    const int32x4_t vmin = vdupq_n_s32(-127);
    const int32x4_t vmax = vdupq_n_s32(127);
    c = 0u;
    for (; c + 16u <= cols; c += 16u) {
        const int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c), vinv)), vmin), vmax);
        const int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c + 4u), vinv)), vmin), vmax);
        const int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c + 8u), vinv)), vmin), vmax);
        const int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + c + 12u), vinv)), vmin), vmax);
        const int16x8_t q01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        const int16x8_t q23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + c, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
    }
    for (; c < cols; ++c) {
        long q = std::lrintf(src[c] * inv_sc);
        if (q < -127L) q = -127L;
        else if (q > 127L) q = 127L;
        dst[c] = (int8_t)q;
    }
}

inline uint32_t lookup_pair_i16_packed(uint32_t s, const int8_t *lut_a, const int8_t *lut_b,
                                       uint32_t i8_shift, uint32_t i8_mask) {
    const uint32_t h = s * FTQ_FIB_HASH;
    const uint32_t m = (h >> i8_shift) & i8_mask;
    const int32_t va = (h & 0x00008000u) ? -int32_t(lut_a[m]) : int32_t(lut_a[m]);
    const int32_t vb = (h & 0x80000000u) ? -int32_t(lut_b[m]) : int32_t(lut_b[m]);
    return uint32_t(uint16_t(int16_t(va))) | (uint32_t(uint16_t(int16_t(vb))) << 16);
}

inline uint64_t lookup_pair_i32_packed(uint32_t s, const int8_t *lut_a, const int8_t *lut_b,
                                       uint32_t i8_shift, uint32_t i8_mask) {
    const uint32_t h = s * FTQ_FIB_HASH;
    const uint32_t m = (h >> i8_shift) & i8_mask;
    const int32_t va = (h & 0x00008000u) ? -int32_t(lut_a[m]) : int32_t(lut_a[m]);
    const int32_t vb = (h & 0x80000000u) ? -int32_t(lut_b[m]) : int32_t(lut_b[m]);
    return uint64_t(uint32_t(va)) | (uint64_t(uint32_t(vb)) << 32);
}

template <bool Nc32, bool UseI16>
void dequant_i8_grid_impl(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                          uint32_t nc, uint32_t fb, int half_step,
                          const int8_t lut_a[FTQ_LUT_MAX_ENTRIES],
                          const int8_t lut_b[FTQ_LUT_MAX_ENTRIES],
                          uint32_t i8_shift, uint32_t i8_mask,
                          int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                          uint32_t valid_rows, uint32_t valid_cols,
                          uint16_t *out_absmax_mask,
                          const uint8_t *e2m1_packed) {
    const uint32_t words = nc >> 1;
    const uint32_t tile_bytes = 4u * words + 32u * fb;
    const int Lf_m1 = (1 << fb) - 1;
    const CpuRingRowPlan *plans = Nc32 ? nullptr : ring_plans_for_nc(nc);

    if (e2m1_packed && fb == 0u) {
        for (uint32_t tc = 0; tc < tiles_per_row; ++tc) {
            const uint32_t col0 = tc * 16u;
            if (col0 >= valid_cols) break;
            const uint32_t vcols = (valid_cols - col0 < 16u) ? (valid_cols - col0) : 16u;
            const uint8_t *tb = tile_row_bytes + (size_t)tc * tile_bytes;
            for (uint32_t r = 0; r < valid_rows; ++r) {
                uint32_t states[8];
                extract_row_states_from_tile<Nc32>(tb, nc, r, plans, states);
                const int8x16_t q8 = e2m1_states_to_s8(states, e2m1_packed);
                int8_t *out_r = dst_q8 + (ptrdiff_t)r * dst_row_stride_bytes + col0;
                if (vcols == 16u) {
                    vst1q_s8(out_r, q8);
                } else {
                    int8_t tmp[16];
                    vst1q_s8(tmp, q8);
                    std::memcpy(out_r, tmp, vcols);
                }
            }
        }
        *out_absmax_mask = 0u;
        return;
    }

    const int16x8_t lf16_v = vdupq_n_s16(static_cast<int16_t>(Lf_m1));
    const int16x8_t vmin16 = vdupq_n_s16(-127);
    const int16x8_t vmax16 = vdupq_n_s16(127);
    const int16_t hs16 = static_cast<int16_t>(half_step);
    const int32x4_t lf32_v = vdupq_n_s32(Lf_m1);
    const int32x4_t vmin32 = vdupq_n_s32(-127);
    const int32x4_t vmax32 = vdupq_n_s32(127);

    uint16_t absmax_mask = 0u;
    for (uint32_t tc = 0; tc < tiles_per_row; ++tc) {
        const uint32_t col0 = tc * 16u;
        if (col0 >= valid_cols) break;
        const uint32_t vcols = (valid_cols - col0 < 16u) ? (valid_cols - col0) : 16u;
        const uint8_t *tb = tile_row_bytes + (size_t)tc * tile_bytes;
        const uint8_t *fine_base = tb + 4u * words;

        for (uint32_t r = 0; r < valid_rows; ++r) {
            uint32_t states[8];
            extract_row_states_from_tile<Nc32>(tb, nc, r, plans, states);

            int8_t *out_r = dst_q8 + (ptrdiff_t)r * dst_row_stride_bytes + col0;
            if constexpr (UseI16) {
                int16x8_t q0, q1;
                if (e2m1_packed) {
                    const int8x16_t q8 = e2m1_states_to_s8(states, e2m1_packed);
                    q0 = vmovl_s8(vget_low_s8(q8));
                    q1 = vmovl_high_s8(q8);
                } else {
                    uint64_t pack[4];
                    for (unsigned i = 0; i < 4u; ++i) {
                        const uint32_t p0 = lookup_pair_i16_packed(states[2u * i], lut_a, lut_b, i8_shift, i8_mask);
                        const uint32_t p1 = lookup_pair_i16_packed(states[2u * i + 1u], lut_a, lut_b, i8_shift, i8_mask);
                        pack[i] = uint64_t(p0) | (uint64_t(p1) << 32);
                    }
                    q0 = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(pack[0]), vcreate_u64(pack[1])));
                    q1 = vreinterpretq_s16_u64(vcombine_u64(vcreate_u64(pack[2]), vcreate_u64(pack[3])));
                }

                if (fb) {
                    const uint8x16_t ub = unpack_fine_u8_dyn(fine_base, fb, r);
                    const int16x8_t f0 =
                        vsubq_s16(vshlq_n_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ub))), 1), lf16_v);
                    const int16x8_t f1 =
                        vsubq_s16(vshlq_n_s16(vreinterpretq_s16_u16(vmovl_high_u8(ub)), 1), lf16_v);
                    q0 = vmlaq_n_s16(q0, f0, hs16);
                    q1 = vmlaq_n_s16(q1, f1, hs16);
                }

                if (vcols == 16u) {
                    const int16x8_t mx = vmaxq_s16(vabsq_s16(q0), vabsq_s16(q1));
                    if (vmaxvq_s16(mx) > 127) absmax_mask |= static_cast<uint16_t>(1u << r);
                    const int8x8_t s0 = vqmovn_s16(vminq_s16(vmaxq_s16(q0, vmin16), vmax16));
                    const int8x8_t s1 = vqmovn_s16(vminq_s16(vmaxq_s16(q1, vmin16), vmax16));
                    vst1q_s8(out_r, vcombine_s8(s0, s1));
                } else {
                    int16_t tmp[16];
                    vst1q_s16(tmp + 0, q0);
                    vst1q_s16(tmp + 8, q1);
                    for (uint32_t c = 0; c < vcols; ++c) {
                        int32_t q = tmp[c];
                        if (q < -127 || q > 127) {
                            absmax_mask |= static_cast<uint16_t>(1u << r);
                            q = (q < -127) ? -127 : 127;
                        }
                        out_r[c] = (int8_t)q;
                    }
                }
            } else {
                int32x4_t qv[4];
                for (unsigned i = 0; i < 4u; ++i) {
                    const uint64_t p0 = lookup_pair_i32_packed(states[2u * i], lut_a, lut_b, i8_shift, i8_mask);
                    const uint64_t p1 = lookup_pair_i32_packed(states[2u * i + 1u], lut_a, lut_b, i8_shift, i8_mask);
                    qv[i] = vreinterpretq_s32_u64(vcombine_u64(vcreate_u64(p0), vcreate_u64(p1)));
                }

                if (fb) {
                    const uint8x16_t ub = unpack_fine_u8_dyn(fine_base, fb, r);
                    const uint16x8_t lo16 = vmovl_u8(vget_low_u8(ub));
                    const uint16x8_t hi16 = vmovl_high_u8(ub);
                    const int32x4_t f0 =
                        vsubq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))), 1), lf32_v);
                    const int32x4_t f1 =
                        vsubq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_high_u16(lo16)), 1), lf32_v);
                    const int32x4_t f2 =
                        vsubq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))), 1), lf32_v);
                    const int32x4_t f3 =
                        vsubq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_high_u16(hi16)), 1), lf32_v);
                    qv[0] = vmlaq_n_s32(qv[0], f0, half_step);
                    qv[1] = vmlaq_n_s32(qv[1], f1, half_step);
                    qv[2] = vmlaq_n_s32(qv[2], f2, half_step);
                    qv[3] = vmlaq_n_s32(qv[3], f3, half_step);
                }

                if (vcols == 16u) {
                    const int32x4_t mx = vmaxq_s32(vmaxq_s32(vabsq_s32(qv[0]), vabsq_s32(qv[1])),
                                                   vmaxq_s32(vabsq_s32(qv[2]), vabsq_s32(qv[3])));
                    if (vmaxvq_s32(mx) > 127) absmax_mask |= static_cast<uint16_t>(1u << r);
                    const int16x8_t q01 = vcombine_s16(vqmovn_s32(vminq_s32(vmaxq_s32(qv[0], vmin32), vmax32)),
                                                       vqmovn_s32(vminq_s32(vmaxq_s32(qv[1], vmin32), vmax32)));
                    const int16x8_t q23 = vcombine_s16(vqmovn_s32(vminq_s32(vmaxq_s32(qv[2], vmin32), vmax32)),
                                                       vqmovn_s32(vminq_s32(vmaxq_s32(qv[3], vmin32), vmax32)));
                    vst1q_s8(out_r, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
                } else {
                    int32_t tmp[16];
                    vst1q_s32(tmp + 0, qv[0]);
                    vst1q_s32(tmp + 4, qv[1]);
                    vst1q_s32(tmp + 8, qv[2]);
                    vst1q_s32(tmp + 12, qv[3]);
                    for (uint32_t c = 0; c < vcols; ++c) {
                        int32_t q = tmp[c];
                        if (q < -127 || q > 127) {
                            absmax_mask |= static_cast<uint16_t>(1u << r);
                            q = (q < -127) ? -127 : 127;
                        }
                        out_r[c] = (int8_t)q;
                    }
                }
            }
        }
    }
    *out_absmax_mask = absmax_mask;
}

void dequant_i8_tile_row_grid_neon(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                                   uint32_t nc, uint32_t fb, int half_step,
                                   const int8_t lut_a[FTQ_LUT_MAX_ENTRIES],
                                   const int8_t lut_b[FTQ_LUT_MAX_ENTRIES],
                                   uint32_t i8_shift, uint32_t i8_mask,
                                   int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                   uint32_t valid_rows, uint32_t valid_cols,
                                   uint16_t *out_absmax_mask,
                                   const uint8_t *e2m1_packed) {
    const bool use_i16 = (half_step >= -128 && half_step <= 128 && fb <= 7u);
    if (nc == 32u) {
        if (use_i16) {
            dequant_i8_grid_impl<true, true>(tile_row_bytes, tiles_per_row, nc, fb, half_step,
                                             lut_a, lut_b, i8_shift, i8_mask, dst_q8,
                                             dst_row_stride_bytes, valid_rows, valid_cols,
                                             out_absmax_mask, e2m1_packed);
        } else {
            dequant_i8_grid_impl<true, false>(tile_row_bytes, tiles_per_row, nc, fb, half_step,
                                              lut_a, lut_b, i8_shift, i8_mask, dst_q8,
                                              dst_row_stride_bytes, valid_rows, valid_cols,
                                              out_absmax_mask, e2m1_packed);
        }
    } else if (use_i16) {
        dequant_i8_grid_impl<false, true>(tile_row_bytes, tiles_per_row, nc, fb, half_step,
                                          lut_a, lut_b, i8_shift, i8_mask, dst_q8,
                                          dst_row_stride_bytes, valid_rows, valid_cols,
                                          out_absmax_mask, e2m1_packed);
    } else {
        dequant_i8_grid_impl<false, false>(tile_row_bytes, tiles_per_row, nc, fb, half_step,
                                           lut_a, lut_b, i8_shift, i8_mask, dst_q8,
                                           dst_row_stride_bytes, valid_rows, valid_cols,
                                           out_absmax_mask, e2m1_packed);
    }
}

inline Vec apply_signs(Vec v, const uint8_t *bits, unsigned i) {
    const int32x4_t shifts = {31, 30, 29, 28};
    const uint32_t nibble = bits[i / 8u] >> (i % 8u);
    const uint32x4_t mask = vandq_u32(vshlq_u32(vdupq_n_u32(nibble), shifts),
                                      vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), mask));
}

inline Vec local_butterflies(Vec v) {
    const float32x2_t even = vget_low_f32(vuzp1q_f32(v, v));
    const float32x2_t odd = vget_low_f32(vuzp2q_f32(v, v));
    const float32x2x2_t pairs = vzip_f32(vadd_f32(even, odd), vsub_f32(even, odd));
    return vcombine_f32(vadd_f32(pairs.val[0], pairs.val[1]),
                        vsub_f32(pairs.val[0], pairs.val[1]));
}

inline void fwht32_chunk_inplace(Vec w[8]) {
    for (unsigned k = 0; k < 8u; k += 2u) {
        Vec a = w[k], b = w[k + 1u];
        w[k] = vaddq_f32(a, b);
        w[k + 1u] = vsubq_f32(a, b);
    }
    for (unsigned k = 0; k < 8u; k += 4u) {
        for (unsigned j = 0; j < 2u; ++j) {
            Vec a = w[k + j], b = w[k + j + 2u];
            w[k + j] = vaddq_f32(a, b);
            w[k + j + 2u] = vsubq_f32(a, b);
        }
    }
    for (unsigned j = 0; j < 4u; ++j) {
        Vec a = w[j], b = w[j + 4u];
        w[j] = vaddq_f32(a, b);
        w[j + 4u] = vsubq_f32(a, b);
    }
}

void fwht128_f32_neon(float *data, size_t blocks, const uint8_t *signs, int pre_sign) {
    constexpr float kScale = 0.08838834764831844f;
    alignas(16) float tmp[128];
    for (size_t b = 0; b < blocks; ++b) {
        float *a = data + 128u * b;
        const uint8_t *bits = signs ? signs + 16u * b : nullptr;
        for (unsigned c = 0; c < 4u; ++c) {
            const unsigned off = c * 32u;
            Vec w[8];
            for (unsigned k = 0; k < 8u; ++k) {
                Vec v = vld1q_f32(a + off + 4u * k);
                if (bits && pre_sign) v = apply_signs(v, bits, off + 4u * k);
                w[k] = local_butterflies(v);
            }
            fwht32_chunk_inplace(w);
            for (unsigned k = 0; k < 8u; ++k) vst1q_f32(tmp + off + 4u * k, w[k]);
        }
        const Vec vscale = vdupq_n_f32(kScale);
        for (unsigned j = 0; j < 32u; j += 4u) {
            const Vec v0 = vld1q_f32(tmp + j + 0u);
            const Vec v1 = vld1q_f32(tmp + j + 32u);
            const Vec v2 = vld1q_f32(tmp + j + 64u);
            const Vec v3 = vld1q_f32(tmp + j + 96u);
            const Vec t0 = vaddq_f32(v0, v1), t1 = vsubq_f32(v0, v1);
            const Vec t2 = vaddq_f32(v2, v3), t3 = vsubq_f32(v2, v3);
            Vec o0 = vmulq_f32(vaddq_f32(t0, t2), vscale);
            Vec o1 = vmulq_f32(vaddq_f32(t1, t3), vscale);
            Vec o2 = vmulq_f32(vsubq_f32(t0, t2), vscale);
            Vec o3 = vmulq_f32(vsubq_f32(t1, t3), vscale);
            if (bits && !pre_sign) {
                o0 = apply_signs(o0, bits, j + 0u);
                o1 = apply_signs(o1, bits, j + 32u);
                o2 = apply_signs(o2, bits, j + 64u);
                o3 = apply_signs(o3, bits, j + 96u);
            }
            vst1q_f32(a + j + 0u, o0);
            vst1q_f32(a + j + 32u, o1);
            vst1q_f32(a + j + 64u, o2);
            vst1q_f32(a + j + 96u, o3);
        }
    }
}

template <unsigned Group4Cols>
inline void fwht128_col_groups(float *blk, size_t row_stride_floats, const uint8_t *s_ptr, int pre_sign) {
    constexpr float kScale = 0.08838834764831844f;
    alignas(16) Vec buf[Group4Cols][128];
    for (unsigned chunk = 0; chunk < 4u; ++chunk) {
        const unsigned off = chunk * 32u;
        for (unsigned i = 0; i < 32u; ++i) {
            const unsigned r = off + i;
            const float *rp = blk + size_t(r) * row_stride_floats;
            const bool neg = s_ptr && pre_sign && ((s_ptr[r >> 3] >> (r & 7u)) & 1u);
            for (unsigned g = 0; g < Group4Cols; ++g) {
                Vec v = vld1q_f32(rp + 4u * g);
                if (neg) v = vnegq_f32(v);
                buf[g][r] = v;
            }
        }
    }
    for (unsigned g = 0; g < Group4Cols; ++g) {
        for (unsigned chunk = 0; chunk < 4u; ++chunk) {
            const unsigned base = chunk * 32u;
            for (unsigned h = 1u; h < 32u; h <<= 1) {
                for (unsigned j = 0u; j < 32u; j += 2u * h) {
                    for (unsigned k = 0u; k < h; ++k) {
                        const Vec lo = buf[g][base + j + k];
                        const Vec hi = buf[g][base + j + k + h];
                        buf[g][base + j + k] = vaddq_f32(lo, hi);
                        buf[g][base + j + k + h] = vsubq_f32(lo, hi);
                    }
                }
            }
        }
    }
    for (unsigned i = 0; i < 32u; ++i) {
        const float s0 = (s_ptr && !pre_sign && ((s_ptr[(i + 0u) >> 3] >> ((i + 0u) & 7u)) & 1u)) ? -kScale : kScale;
        const float s1 = (s_ptr && !pre_sign && ((s_ptr[(i + 32u) >> 3] >> ((i + 32u) & 7u)) & 1u)) ? -kScale : kScale;
        const float s2 = (s_ptr && !pre_sign && ((s_ptr[(i + 64u) >> 3] >> ((i + 64u) & 7u)) & 1u)) ? -kScale : kScale;
        const float s3 = (s_ptr && !pre_sign && ((s_ptr[(i + 96u) >> 3] >> ((i + 96u) & 7u)) & 1u)) ? -kScale : kScale;
        float *p0 = blk + size_t(i + 0u) * row_stride_floats;
        float *p1 = blk + size_t(i + 32u) * row_stride_floats;
        float *p2 = blk + size_t(i + 64u) * row_stride_floats;
        float *p3 = blk + size_t(i + 96u) * row_stride_floats;
        for (unsigned g = 0; g < Group4Cols; ++g) {
            const Vec v0 = buf[g][i + 0u], v1 = buf[g][i + 32u], v2 = buf[g][i + 64u], v3 = buf[g][i + 96u];
            const Vec t0 = vaddq_f32(v0, v1), t1 = vsubq_f32(v0, v1);
            const Vec t2 = vaddq_f32(v2, v3), t3 = vsubq_f32(v2, v3);
            vst1q_f32(p0 + 4u * g, vmulq_n_f32(vaddq_f32(t0, t2), s0));
            vst1q_f32(p1 + 4u * g, vmulq_n_f32(vaddq_f32(t1, t3), s1));
            vst1q_f32(p2 + 4u * g, vmulq_n_f32(vsubq_f32(t0, t2), s2));
            vst1q_f32(p3 + 4u * g, vmulq_n_f32(vsubq_f32(t1, t3), s3));
        }
    }
}

void fwht128_cols_f32_neon(float *data, uint32_t n_row_blocks, uint32_t col_begin, uint32_t col_end,
                           size_t row_stride_floats, const uint8_t *packed_signs, int pre_sign) {
    uint32_t c = col_begin;
    for (; c + 16u <= col_end; c += 16u) {
        for (uint32_t rb = 0; rb < n_row_blocks; ++rb) {
            float *blk = data + size_t(rb) * FTQ_FWHT_BLOCK * row_stride_floats + c;
            const uint8_t *s_ptr = packed_signs ? (packed_signs + size_t(rb) * 16u) : nullptr;
            fwht128_col_groups<4u>(blk, row_stride_floats, s_ptr, pre_sign);
        }
    }
    for (; c + 4u <= col_end; c += 4u) {
        for (uint32_t rb = 0; rb < n_row_blocks; ++rb) {
            float *blk = data + size_t(rb) * FTQ_FWHT_BLOCK * row_stride_floats + c;
            const uint8_t *s_ptr = packed_signs ? (packed_signs + size_t(rb) * 16u) : nullptr;
            fwht128_col_groups<1u>(blk, row_stride_floats, s_ptr, pre_sign);
        }
    }
    if (c < col_end) {
        float col_buf[FTQ_FWHT_BLOCK];
        for (; c < col_end; ++c) {
            for (uint32_t rb = 0; rb < n_row_blocks; ++rb) {
                float *blk = data + size_t(rb) * FTQ_FWHT_BLOCK * row_stride_floats + c;
                const uint8_t *s_ptr = packed_signs ? (packed_signs + size_t(rb) * 16u) : nullptr;
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; ++i) col_buf[i] = blk[size_t(i) * row_stride_floats];
                fwht128_f32_neon(col_buf, 1u, s_ptr, pre_sign);
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; ++i) blk[size_t(i) * row_stride_floats] = col_buf[i];
            }
        }
    }
}

} // namespace

void gemm_tile_row_f32_neon(const uint8_t *tiles, uint32_t count, uint32_t nc, uint32_t fb,
                            float delta, const PairLutF32 &lut, const float *scales,
                            uint32_t n_batch, const float *const *x_ptrs,
                            float *const *y_ptrs, uint32_t rows) {
    uint32_t b = 0u;
    for (; b + 4u <= n_batch; b += 4u) {
        gemm_dispatch_mode<4u>(tiles, count, nc, fb, delta, lut, scales, x_ptrs + b, y_ptrs + b, rows);
    }
    for (; b + 2u <= n_batch; b += 2u) {
        gemm_dispatch_mode<2u>(tiles, count, nc, fb, delta, lut, scales, x_ptrs + b, y_ptrs + b, rows);
    }
    for (; b < n_batch; ++b) {
        gemm_dispatch_mode<1u>(tiles, count, nc, fb, delta, lut, scales, x_ptrs + b, y_ptrs + b, rows);
    }
}

void register_neon_kernels(KernelTable &kt) {
    kt.isa_bits |= FTQ_CPU_NEON;
    kt.decode_tile_f32 = decode_tile_f32_neon;
    kt.gemv_tile_row_f32 = gemv_tile_row_f32_neon;
    kt.fwht128_f32 = fwht128_f32_neon;
    kt.f32_to_f16_row = f32_to_f16_row_neon;
    kt.dequant_i8_tile_row_grid = dequant_i8_tile_row_grid_neon;
    kt.quantize_row_absmax_i8 = quantize_row_absmax_i8_neon;
    kt.fwht128_cols_f32 = fwht128_cols_f32_neon;
}

} // namespace ftq_internal
