// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include <cmath>
#include <cstring>

namespace {

/* Acklam's inverse normal CDF (|err| < 1.2e-9) for canonical N(0,1) positive-quadrant pair LUTs. */
double invphi(double p) {
    static const double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549671010422493e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    if (p < 1e-12) p = 1e-12;
    if (p > 1.0 - 1e-12) p = 1.0 - 1e-12;
    if (p < 0.02425) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p > 1.0 - 0.02425) return -invphi(1.0 - p);
    double q = p - 0.5, r = q * q;
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
}

/* Closed-form canonical positive-quadrant golden-ratio Gaussian pair codebooks:
 *   u_m = 0.5 + 0.5 * (m + 0.5) / M
 *   v_m = 0.5 + 0.5 * frac(m * phi + 0.5 / M)
 *   (a_m, b_m) = (Phi^-1(u_m), Phi^-1(v_m)) >= 0
 *
 * Four symmetric LUT kinds:
 *   - FTQ_LUT_INT8_1024 (default < 5.500 bpw): 1024 x int8[2] in [0..127], scaled by exact 2^-6 in FP16/FP32
 *   - FTQ_LUT_INT8_512:                        512 x int8[2] in [0..127], scaled by exact 2^-6 in FP16/FP32
 *   - FTQ_LUT_FP16_1024 (default >= 5.500 bpw): 1024 x half2 in unit-RMS Gaussian coordinates
 *   - FTQ_LUT_FP16_512:                         512 x half2 in unit-RMS Gaussian coordinates
 */
alignas(16) static constexpr uint8_t kBuiltinLutE2M1_S150[1024] = {
    0x61u, 0x20u, 0x10u, 0x40u, 0x40u, 0x00u, 0x31u, 0x32u, 0x42u, 0x03u, 0x11u, 0x51u, 0x11u, 0x34u, 0x21u, 0x12u,
    0x41u, 0x11u, 0x01u, 0x20u, 0x10u, 0x50u, 0x32u, 0x10u, 0x40u, 0x01u, 0x00u, 0x31u, 0x10u, 0x51u, 0x10u, 0x10u,
    0x40u, 0x10u, 0x00u, 0x20u, 0x20u, 0x23u, 0x20u, 0x00u, 0x30u, 0x10u, 0x50u, 0x31u, 0x11u, 0x40u, 0x44u, 0x00u,
    0x31u, 0x11u, 0x41u, 0x02u, 0x00u, 0x40u, 0x31u, 0x20u, 0x10u, 0x10u, 0x41u, 0x20u, 0x01u, 0x11u, 0x10u, 0x51u,
    0x21u, 0x10u, 0x41u, 0x11u, 0x21u, 0x30u, 0x10u, 0x10u, 0x20u, 0x00u, 0x11u, 0x20u, 0x35u, 0x20u, 0x10u, 0x30u,
    0x11u, 0x11u, 0x30u, 0x40u, 0x51u, 0x20u, 0x12u, 0x40u, 0x10u, 0x00u, 0x20u, 0x30u, 0x31u, 0x13u, 0x00u, 0x20u,
    0x10u, 0x41u, 0x20u, 0x10u, 0x41u, 0x21u, 0x32u, 0x23u, 0x13u, 0x40u, 0x21u, 0x00u, 0x30u, 0x21u, 0x10u, 0x21u,
    0x10u, 0x20u, 0x21u, 0x01u, 0x20u, 0x10u, 0x11u, 0x11u, 0x10u, 0x40u, 0x12u, 0x20u, 0x20u, 0x21u, 0x35u, 0x11u,
    0x11u, 0x30u, 0x10u, 0x50u, 0x20u, 0x20u, 0x30u, 0x24u, 0x00u, 0x33u, 0x10u, 0x23u, 0x21u, 0x00u, 0x21u, 0x20u,
    0x40u, 0x31u, 0x21u, 0x30u, 0x20u, 0x00u, 0x10u, 0x20u, 0x51u, 0x21u, 0x12u, 0x31u, 0x21u, 0x55u, 0x10u, 0x21u,
    0x41u, 0x32u, 0x01u, 0x30u, 0x12u, 0x52u, 0x10u, 0x11u, 0x11u, 0x01u, 0x22u, 0x31u, 0x21u, 0x21u, 0x21u, 0x01u,
    0x43u, 0x11u, 0x01u, 0x21u, 0x11u, 0x51u, 0x11u, 0x01u, 0x21u, 0x11u, 0x51u, 0x21u, 0x11u, 0x41u, 0x21u, 0x11u,
    0x31u, 0x02u, 0x41u, 0x55u, 0x01u, 0x11u, 0x14u, 0x45u, 0x20u, 0x12u, 0x50u, 0x21u, 0x01u, 0x31u, 0x11u, 0x60u,
    0x31u, 0x01u, 0x41u, 0x11u, 0x01u, 0x23u, 0x30u, 0x40u, 0x20u, 0x11u, 0x44u, 0x25u, 0x52u, 0x31u, 0x11u, 0x32u,
    0x21u, 0x62u, 0x60u, 0x11u, 0x41u, 0x21u, 0x00u, 0x32u, 0x11u, 0x45u, 0x21u, 0x21u, 0x40u, 0x11u, 0x00u, 0x51u,
    0x26u, 0x62u, 0x12u, 0x11u, 0x40u, 0x06u, 0x01u, 0x12u, 0x11u, 0x51u, 0x32u, 0x11u, 0x31u, 0x51u, 0x51u, 0x21u,
    0x20u, 0x41u, 0x21u, 0x11u, 0x41u, 0x05u, 0x50u, 0x20u, 0x12u, 0x30u, 0x31u, 0x01u, 0x11u, 0x12u, 0x41u, 0x11u,
    0x11u, 0x31u, 0x02u, 0x51u, 0x11u, 0x10u, 0x30u, 0x11u, 0x01u, 0x25u, 0x41u, 0x41u, 0x21u, 0x21u, 0x31u, 0x04u,
    0x20u, 0x21u, 0x11u, 0x41u, 0x21u, 0x01u, 0x22u, 0x11u, 0x40u, 0x30u, 0x10u, 0x41u, 0x02u, 0x01u, 0x22u, 0x54u,
    0x40u, 0x55u, 0x02u, 0x41u, 0x11u, 0x51u, 0x21u, 0x20u, 0x30u, 0x11u, 0x21u, 0x31u, 0x30u, 0x46u, 0x12u, 0x01u,
    0x31u, 0x40u, 0x01u, 0x21u, 0x11u, 0x41u, 0x20u, 0x01u, 0x01u, 0x10u, 0x50u, 0x22u, 0x21u, 0x41u, 0x01u, 0x01u,
    0x41u, 0x41u, 0x41u, 0x11u, 0x02u, 0x31u, 0x10u, 0x61u, 0x10u, 0x00u, 0x40u, 0x21u, 0x01u, 0x42u, 0x22u, 0x50u,
    0x20u, 0x21u, 0x11u, 0x11u, 0x01u, 0x11u, 0x11u, 0x41u, 0x11u, 0x30u, 0x31u, 0x41u, 0x52u, 0x21u, 0x12u, 0x31u,
    0x11u, 0x01u, 0x25u, 0x42u, 0x41u, 0x21u, 0x11u, 0x10u, 0x31u, 0x00u, 0x21u, 0x22u, 0x11u, 0x21u, 0x01u, 0x31u,
    0x10u, 0x46u, 0x21u, 0x03u, 0x40u, 0x11u, 0x62u, 0x62u, 0x10u, 0x60u, 0x12u, 0x32u, 0x31u, 0x05u, 0x30u, 0x10u,
    0x11u, 0x32u, 0x32u, 0x20u, 0x21u, 0x41u, 0x42u, 0x11u, 0x17u, 0x40u, 0x12u, 0x12u, 0x21u, 0x02u, 0x21u, 0x22u,
    0x11u, 0x02u, 0x02u, 0x02u, 0x01u, 0x11u, 0x42u, 0x42u, 0x02u, 0x11u, 0x24u, 0x50u, 0x01u, 0x01u, 0x10u, 0x12u,
    0x05u, 0x01u, 0x20u, 0x53u, 0x52u, 0x41u, 0x32u, 0x12u, 0x52u, 0x22u, 0x22u, 0x42u, 0x11u, 0x01u, 0x35u, 0x42u,
    0x43u, 0x02u, 0x02u, 0x22u, 0x12u, 0x14u, 0x52u, 0x12u, 0x42u, 0x03u, 0x12u, 0x21u, 0x12u, 0x51u, 0x54u, 0x22u,
    0x21u, 0x12u, 0x12u, 0x53u, 0x33u, 0x42u, 0x22u, 0x21u, 0x44u, 0x22u, 0x43u, 0x24u, 0x22u, 0x42u, 0x22u, 0x11u,
    0x12u, 0x26u, 0x51u, 0x12u, 0x01u, 0x22u, 0x64u, 0x12u, 0x23u, 0x22u, 0x13u, 0x46u, 0x24u, 0x33u, 0x23u, 0x03u,
    0x03u, 0x11u, 0x32u, 0x01u, 0x20u, 0x32u, 0x23u, 0x42u, 0x12u, 0x12u, 0x21u, 0x22u, 0x52u, 0x22u, 0x12u, 0x42u,
    0x13u, 0x12u, 0x32u, 0x23u, 0x14u, 0x11u, 0x14u, 0x32u, 0x12u, 0x11u, 0x11u, 0x22u, 0x33u, 0x23u, 0x02u, 0x41u,
    0x41u, 0x21u, 0x21u, 0x13u, 0x24u, 0x24u, 0x22u, 0x63u, 0x02u, 0x23u, 0x42u, 0x33u, 0x12u, 0x13u, 0x52u, 0x22u,
    0x31u, 0x41u, 0x11u, 0x23u, 0x33u, 0x11u, 0x22u, 0x12u, 0x11u, 0x42u, 0x32u, 0x12u, 0x22u, 0x02u, 0x43u, 0x43u,
    0x02u, 0x02u, 0x12u, 0x32u, 0x42u, 0x31u, 0x42u, 0x31u, 0x02u, 0x32u, 0x22u, 0x22u, 0x21u, 0x01u, 0x04u, 0x11u,
    0x03u, 0x34u, 0x23u, 0x31u, 0x11u, 0x13u, 0x12u, 0x12u, 0x52u, 0x02u, 0x22u, 0x41u, 0x32u, 0x11u, 0x11u, 0x11u,
    0x42u, 0x43u, 0x03u, 0x14u, 0x12u, 0x14u, 0x23u, 0x02u, 0x41u, 0x32u, 0x02u, 0x04u, 0x11u, 0x00u, 0x22u, 0x12u,
    0x05u, 0x12u, 0x14u, 0x04u, 0x04u, 0x42u, 0x42u, 0x13u, 0x32u, 0x31u, 0x31u, 0x15u, 0x15u, 0x14u, 0x04u, 0x45u,
    0x25u, 0x14u, 0x42u, 0x23u, 0x03u, 0x54u, 0x22u, 0x32u, 0x22u, 0x02u, 0x43u, 0x15u, 0x02u, 0x15u, 0x00u, 0x44u,
    0x25u, 0x12u, 0x22u, 0x14u, 0x14u, 0x21u, 0x25u, 0x32u, 0x20u, 0x30u, 0x31u, 0x43u, 0x44u, 0x50u, 0x65u, 0x43u,
    0x14u, 0x02u, 0x12u, 0x14u, 0x35u, 0x14u, 0x14u, 0x04u, 0x13u, 0x02u, 0x32u, 0x22u, 0x44u, 0x44u, 0x13u, 0x24u,
    0x24u, 0x13u, 0x07u, 0x05u, 0x33u, 0x24u, 0x14u, 0x23u, 0x13u, 0x42u, 0x22u, 0x12u, 0x61u, 0x15u, 0x74u, 0x13u,
    0x02u, 0x43u, 0x16u, 0x03u, 0x13u, 0x13u, 0x14u, 0x22u, 0x14u, 0x00u, 0x13u, 0x13u, 0x64u, 0x06u, 0x52u, 0x14u,
    0x23u, 0x33u, 0x13u, 0x54u, 0x34u, 0x34u, 0x34u, 0x12u, 0x04u, 0x24u, 0x13u, 0x14u, 0x23u, 0x32u, 0x33u, 0x22u,
    0x53u, 0x56u, 0x12u, 0x43u, 0x42u, 0x05u, 0x24u, 0x13u, 0x24u, 0x32u, 0x24u, 0x43u, 0x22u, 0x03u, 0x11u, 0x11u,
    0x44u, 0x23u, 0x03u, 0x45u, 0x12u, 0x53u, 0x23u, 0x02u, 0x43u, 0x23u, 0x23u, 0x33u, 0x12u, 0x33u, 0x23u, 0x13u,
    0x04u, 0x13u, 0x32u, 0x42u, 0x24u, 0x43u, 0x22u, 0x12u, 0x13u, 0x52u, 0x05u, 0x22u, 0x22u, 0x33u, 0x34u, 0x04u,
    0x14u, 0x03u, 0x43u, 0x34u, 0x13u, 0x63u, 0x12u, 0x53u, 0x24u, 0x40u, 0x41u, 0x23u, 0x14u, 0x03u, 0x02u, 0x15u,
    0x15u, 0x35u, 0x42u, 0x12u, 0x13u, 0x13u, 0x21u, 0x44u, 0x34u, 0x10u, 0x34u, 0x22u, 0x53u, 0x53u, 0x43u, 0x44u,
    0x23u, 0x52u, 0x24u, 0x02u, 0x22u, 0x42u, 0x44u, 0x32u, 0x31u, 0x50u, 0x42u, 0x12u, 0x33u, 0x34u, 0x15u, 0x03u,
    0x14u, 0x04u, 0x04u, 0x12u, 0x44u, 0x24u, 0x23u, 0x14u, 0x23u, 0x44u, 0x44u, 0x11u, 0x42u, 0x27u, 0x16u, 0x34u,
    0x34u, 0x34u, 0x24u, 0x13u, 0x13u, 0x12u, 0x54u, 0x51u, 0x55u, 0x33u, 0x02u, 0x13u, 0x42u, 0x14u, 0x44u, 0x23u,
    0x43u, 0x43u, 0x03u, 0x54u, 0x14u, 0x13u, 0x24u, 0x04u, 0x04u, 0x23u, 0x35u, 0x42u, 0x26u, 0x04u, 0x51u, 0x13u,
    0x64u, 0x32u, 0x72u, 0x44u, 0x24u, 0x23u, 0x22u, 0x51u, 0x54u, 0x24u, 0x24u, 0x32u, 0x22u, 0x00u, 0x16u, 0x02u,
    0x12u, 0x22u, 0x03u, 0x26u, 0x04u, 0x52u, 0x44u, 0x23u, 0x34u, 0x24u, 0x04u, 0x13u, 0x03u, 0x43u, 0x31u, 0x45u,
    0x14u, 0x32u, 0x34u, 0x71u, 0x14u, 0x43u, 0x23u, 0x44u, 0x24u, 0x14u, 0x22u, 0x33u, 0x01u, 0x44u, 0x42u, 0x03u,
    0x13u, 0x02u, 0x44u, 0x34u, 0x35u, 0x14u, 0x12u, 0x13u, 0x14u, 0x14u, 0x24u, 0x33u, 0x23u, 0x15u, 0x14u, 0x54u,
    0x04u, 0x41u, 0x34u, 0x22u, 0x15u, 0x14u, 0x14u, 0x45u, 0x55u, 0x22u, 0x41u, 0x16u, 0x04u, 0x36u, 0x02u, 0x43u,
    0x32u, 0x12u, 0x14u, 0x12u, 0x45u, 0x54u, 0x05u, 0x25u, 0x24u, 0x33u, 0x24u, 0x15u, 0x52u, 0x25u, 0x05u, 0x12u,
    0x15u, 0x04u, 0x35u, 0x24u, 0x34u, 0x15u, 0x32u, 0x05u, 0x53u, 0x53u, 0x24u, 0x61u, 0x22u, 0x03u, 0x12u, 0x13u,
    0x45u, 0x45u, 0x25u, 0x15u, 0x31u, 0x22u, 0x25u, 0x25u, 0x15u, 0x25u, 0x13u, 0x70u, 0x43u, 0x34u, 0x41u, 0x06u,
    0x24u, 0x14u, 0x12u, 0x01u, 0x25u, 0x15u, 0x35u, 0x21u, 0x23u, 0x61u, 0x15u, 0x16u, 0x35u, 0x34u, 0x34u, 0x21u,
    0x21u, 0x14u, 0x24u, 0x34u, 0x02u, 0x04u, 0x25u, 0x00u, 0x52u, 0x53u, 0x25u, 0x36u, 0x15u, 0x00u, 0x31u, 0x21u,
};

alignas(16) static constexpr uint8_t kBuiltinLutE2M1_R165[1024] = {
    0x20u, 0x30u, 0x11u, 0x42u, 0x20u, 0x00u, 0x30u, 0x10u, 0x50u, 0x20u, 0x10u, 0x40u, 0x62u, 0x00u, 0x21u, 0x26u,
    0x60u, 0x20u, 0x35u, 0x41u, 0x10u, 0x60u, 0x31u, 0x11u, 0x41u, 0x21u, 0x11u, 0x11u, 0x01u, 0x51u, 0x31u, 0x20u,
    0x40u, 0x21u, 0x00u, 0x30u, 0x14u, 0x50u, 0x31u, 0x44u, 0x40u, 0x01u, 0x50u, 0x30u, 0x11u, 0x40u, 0x00u, 0x52u,
    0x32u, 0x41u, 0x50u, 0x11u, 0x00u, 0x31u, 0x51u, 0x60u, 0x52u, 0x10u, 0x40u, 0x74u, 0x11u, 0x30u, 0x31u, 0x51u,
    0x20u, 0x01u, 0x40u, 0x20u, 0x10u, 0x31u, 0x21u, 0x40u, 0x20u, 0x24u, 0x41u, 0x22u, 0x52u, 0x31u, 0x10u, 0x41u,
    0x20u, 0x20u, 0x21u, 0x11u, 0x50u, 0x20u, 0x10u, 0x40u, 0x20u, 0x00u, 0x30u, 0x21u, 0x40u, 0x01u, 0x13u, 0x41u,
    0x10u, 0x52u, 0x20u, 0x10u, 0x40u, 0x40u, 0x00u, 0x51u, 0x10u, 0x50u, 0x10u, 0x01u, 0x31u, 0x10u, 0x21u, 0x30u,
    0x30u, 0x41u, 0x21u, 0x00u, 0x41u, 0x10u, 0x11u, 0x11u, 0x10u, 0x40u, 0x10u, 0x00u, 0x00u, 0x10u, 0x31u, 0x32u,
    0x00u, 0x40u, 0x10u, 0x50u, 0x21u, 0x21u, 0x41u, 0x11u, 0x00u, 0x31u, 0x11u, 0x51u, 0x11u, 0x20u, 0x43u, 0x12u,
    0x62u, 0x31u, 0x21u, 0x32u, 0x21u, 0x11u, 0x31u, 0x00u, 0x51u, 0x20u, 0x01u, 0x21u, 0x11u, 0x02u, 0x31u, 0x12u,
    0x46u, 0x22u, 0x21u, 0x31u, 0x20u, 0x61u, 0x21u, 0x11u, 0x41u, 0x11u, 0x00u, 0x30u, 0x11u, 0x51u, 0x21u, 0x11u,
    0x41u, 0x11u, 0x01u, 0x31u, 0x03u, 0x41u, 0x21u, 0x01u, 0x34u, 0x02u, 0x51u, 0x50u, 0x11u, 0x41u, 0x31u, 0x01u,
    0x21u, 0x30u, 0x51u, 0x25u, 0x11u, 0x41u, 0x21u, 0x61u, 0x31u, 0x02u, 0x64u, 0x12u, 0x01u, 0x54u, 0x22u, 0x54u,
    0x21u, 0x11u, 0x41u, 0x15u, 0x01u, 0x44u, 0x22u, 0x51u, 0x24u, 0x22u, 0x40u, 0x01u, 0x02u, 0x35u, 0x11u, 0x21u,
    0x22u, 0x01u, 0x45u, 0x20u, 0x51u, 0x20u, 0x21u, 0x40u, 0x21u, 0x13u, 0x32u, 0x32u, 0x41u, 0x21u, 0x02u, 0x11u,
    0x22u, 0x20u, 0x20u, 0x21u, 0x41u, 0x11u, 0x01u, 0x34u, 0x31u, 0x41u, 0x20u, 0x11u, 0x40u, 0x31u, 0x61u, 0x21u,
    0x12u, 0x41u, 0x21u, 0x01u, 0x30u, 0x10u, 0x51u, 0x12u, 0x22u, 0x31u, 0x10u, 0x01u, 0x31u, 0x32u, 0x42u, 0x21u,
    0x01u, 0x41u, 0x11u, 0x51u, 0x21u, 0x11u, 0x40u, 0x11u, 0x01u, 0x01u, 0x20u, 0x51u, 0x10u, 0x11u, 0x31u, 0x11u,
    0x51u, 0x40u, 0x22u, 0x40u, 0x31u, 0x01u, 0x41u, 0x00u, 0x51u, 0x11u, 0x00u, 0x41u, 0x21u, 0x00u, 0x21u, 0x50u,
    0x51u, 0x11u, 0x72u, 0x31u, 0x42u, 0x42u, 0x64u, 0x20u, 0x41u, 0x12u, 0x11u, 0x21u, 0x10u, 0x51u, 0x20u, 0x11u,
    0x30u, 0x21u, 0x11u, 0x10u, 0x11u, 0x31u, 0x22u, 0x11u, 0x31u, 0x14u, 0x52u, 0x20u, 0x00u, 0x41u, 0x26u, 0x00u,
    0x31u, 0x23u, 0x51u, 0x21u, 0x10u, 0x41u, 0x10u, 0x61u, 0x34u, 0x11u, 0x41u, 0x21u, 0x11u, 0x41u, 0x10u, 0x41u,
    0x21u, 0x21u, 0x40u, 0x23u, 0x22u, 0x32u, 0x20u, 0x31u, 0x21u, 0x10u, 0x43u, 0x11u, 0x50u, 0x32u, 0x32u, 0x41u,
    0x21u, 0x01u, 0x12u, 0x12u, 0x31u, 0x22u, 0x11u, 0x41u, 0x22u, 0x32u, 0x62u, 0x14u, 0x24u, 0x51u, 0x02u, 0x53u,
    0x12u, 0x61u, 0x22u, 0x12u, 0x14u, 0x22u, 0x32u, 0x11u, 0x52u, 0x52u, 0x12u, 0x22u, 0x41u, 0x30u, 0x42u, 0x35u,
    0x05u, 0x40u, 0x31u, 0x01u, 0x20u, 0x12u, 0x10u, 0x22u, 0x32u, 0x42u, 0x02u, 0x01u, 0x12u, 0x36u, 0x22u, 0x12u,
    0x02u, 0x41u, 0x12u, 0x13u, 0x22u, 0x52u, 0x32u, 0x22u, 0x03u, 0x32u, 0x24u, 0x43u, 0x10u, 0x13u, 0x41u, 0x02u,
    0x12u, 0x12u, 0x12u, 0x42u, 0x32u, 0x02u, 0x33u, 0x33u, 0x22u, 0x24u, 0x11u, 0x11u, 0x11u, 0x02u, 0x14u, 0x42u,
    0x44u, 0x44u, 0x23u, 0x04u, 0x23u, 0x01u, 0x03u, 0x02u, 0x65u, 0x22u, 0x13u, 0x32u, 0x04u, 0x62u, 0x11u, 0x11u,
    0x21u, 0x12u, 0x12u, 0x42u, 0x21u, 0x32u, 0x12u, 0x42u, 0x32u, 0x43u, 0x05u, 0x34u, 0x21u, 0x04u, 0x11u, 0x21u,
    0x12u, 0x11u, 0x52u, 0x23u, 0x22u, 0x22u, 0x21u, 0x12u, 0x43u, 0x22u, 0x42u, 0x12u, 0x35u, 0x43u, 0x55u, 0x03u,
    0x12u, 0x13u, 0x42u, 0x22u, 0x13u, 0x01u, 0x40u, 0x14u, 0x16u, 0x22u, 0x07u, 0x06u, 0x30u, 0x51u, 0x04u, 0x42u,
    0x12u, 0x11u, 0x01u, 0x12u, 0x13u, 0x22u, 0x14u, 0x42u, 0x32u, 0x24u, 0x21u, 0x10u, 0x52u, 0x14u, 0x12u, 0x32u,
    0x14u, 0x25u, 0x21u, 0x12u, 0x11u, 0x12u, 0x31u, 0x32u, 0x12u, 0x24u, 0x22u, 0x45u, 0x42u, 0x14u, 0x04u, 0x33u,
    0x12u, 0x53u, 0x13u, 0x13u, 0x12u, 0x13u, 0x14u, 0x23u, 0x12u, 0x42u, 0x25u, 0x02u, 0x14u, 0x14u, 0x25u, 0x35u,
    0x02u, 0x02u, 0x12u, 0x23u, 0x12u, 0x13u, 0x53u, 0x22u, 0x34u, 0x22u, 0x12u, 0x14u, 0x21u, 0x12u, 0x42u, 0x01u,
    0x14u, 0x34u, 0x05u, 0x43u, 0x33u, 0x45u, 0x32u, 0x21u, 0x00u, 0x22u, 0x11u, 0x42u, 0x22u, 0x22u, 0x32u, 0x41u,
    0x42u, 0x05u, 0x15u, 0x43u, 0x24u, 0x54u, 0x43u, 0x01u, 0x43u, 0x24u, 0x14u, 0x34u, 0x52u, 0x24u, 0x23u, 0x12u,
    0x24u, 0x12u, 0x03u, 0x42u, 0x23u, 0x33u, 0x33u, 0x42u, 0x27u, 0x15u, 0x14u, 0x25u, 0x14u, 0x43u, 0x24u, 0x14u,
    0x03u, 0x13u, 0x53u, 0x05u, 0x14u, 0x43u, 0x23u, 0x63u, 0x33u, 0x02u, 0x44u, 0x22u, 0x13u, 0x33u, 0x23u, 0x53u,
    0x14u, 0x24u, 0x43u, 0x23u, 0x12u, 0x71u, 0x25u, 0x32u, 0x32u, 0x03u, 0x31u, 0x33u, 0x23u, 0x23u, 0x13u, 0x44u,
    0x23u, 0x15u, 0x24u, 0x13u, 0x50u, 0x43u, 0x44u, 0x43u, 0x52u, 0x24u, 0x33u, 0x21u, 0x13u, 0x23u, 0x03u, 0x42u,
    0x43u, 0x04u, 0x34u, 0x44u, 0x43u, 0x02u, 0x03u, 0x42u, 0x33u, 0x34u, 0x15u, 0x47u, 0x43u, 0x23u, 0x61u, 0x33u,
    0x23u, 0x43u, 0x33u, 0x02u, 0x14u, 0x14u, 0x53u, 0x23u, 0x14u, 0x43u, 0x32u, 0x15u, 0x36u, 0x04u, 0x04u, 0x24u,
    0x53u, 0x23u, 0x15u, 0x15u, 0x03u, 0x13u, 0x43u, 0x22u, 0x02u, 0x33u, 0x13u, 0x64u, 0x55u, 0x05u, 0x25u, 0x12u,
    0x63u, 0x25u, 0x12u, 0x42u, 0x14u, 0x12u, 0x05u, 0x02u, 0x12u, 0x23u, 0x12u, 0x03u, 0x15u, 0x04u, 0x22u, 0x46u,
    0x23u, 0x23u, 0x03u, 0x44u, 0x11u, 0x54u, 0x45u, 0x14u, 0x63u, 0x24u, 0x35u, 0x42u, 0x16u, 0x65u, 0x24u, 0x11u,
    0x44u, 0x30u, 0x35u, 0x36u, 0x02u, 0x45u, 0x16u, 0x35u, 0x24u, 0x13u, 0x54u, 0x24u, 0x14u, 0x41u, 0x54u, 0x15u,
    0x15u, 0x24u, 0x53u, 0x13u, 0x42u, 0x44u, 0x34u, 0x22u, 0x13u, 0x03u, 0x44u, 0x44u, 0x03u, 0x26u, 0x14u, 0x24u,
    0x24u, 0x15u, 0x15u, 0x63u, 0x04u, 0x04u, 0x16u, 0x44u, 0x21u, 0x04u, 0x44u, 0x35u, 0x64u, 0x24u, 0x14u, 0x34u,
    0x13u, 0x22u, 0x34u, 0x13u, 0x52u, 0x24u, 0x45u, 0x53u, 0x13u, 0x51u, 0x31u, 0x14u, 0x16u, 0x22u, 0x06u, 0x25u,
    0x12u, 0x54u, 0x24u, 0x02u, 0x44u, 0x41u, 0x14u, 0x04u, 0x14u, 0x54u, 0x22u, 0x02u, 0x42u, 0x03u, 0x06u, 0x41u,
    0x14u, 0x34u, 0x34u, 0x34u, 0x34u, 0x25u, 0x45u, 0x56u, 0x34u, 0x34u, 0x24u, 0x04u, 0x05u, 0x56u, 0x52u, 0x24u,
    0x04u, 0x15u, 0x26u, 0x44u, 0x23u, 0x04u, 0x44u, 0x24u, 0x44u, 0x24u, 0x45u, 0x61u, 0x24u, 0x12u, 0x66u, 0x53u,
    0x21u, 0x32u, 0x13u, 0x23u, 0x24u, 0x15u, 0x44u, 0x42u, 0x54u, 0x24u, 0x25u, 0x15u, 0x13u, 0x22u, 0x32u, 0x23u,
    0x05u, 0x13u, 0x14u, 0x33u, 0x13u, 0x13u, 0x55u, 0x22u, 0x52u, 0x14u, 0x04u, 0x65u, 0x14u, 0x23u, 0x42u, 0x32u,
    0x43u, 0x52u, 0x62u, 0x23u, 0x22u, 0x23u, 0x34u, 0x02u, 0x36u, 0x15u, 0x14u, 0x25u, 0x12u, 0x52u, 0x46u, 0x45u,
    0x42u, 0x25u, 0x23u, 0x22u, 0x45u, 0x43u, 0x44u, 0x45u, 0x02u, 0x17u, 0x45u, 0x64u, 0x25u, 0x41u, 0x12u, 0x53u,
    0x42u, 0x12u, 0x22u, 0x03u, 0x21u, 0x55u, 0x42u, 0x25u, 0x35u, 0x45u, 0x44u, 0x34u, 0x52u, 0x15u, 0x21u, 0x24u,
    0x03u, 0x33u, 0x32u, 0x15u, 0x55u, 0x04u, 0x13u, 0x34u, 0x04u, 0x54u, 0x55u, 0x13u, 0x45u, 0x35u, 0x01u, 0x25u,
    0x15u, 0x26u, 0x12u, 0x44u, 0x25u, 0x25u, 0x05u, 0x60u, 0x54u, 0x30u, 0x52u, 0x54u, 0x14u, 0x15u, 0x54u, 0x14u,
    0x12u, 0x30u, 0x42u, 0x01u, 0x16u, 0x10u, 0x54u, 0x41u, 0x42u, 0x33u, 0x44u, 0x43u, 0x55u, 0x13u, 0x46u, 0x34u,
    0x06u, 0x25u, 0x16u, 0x62u, 0x26u, 0x04u, 0x24u, 0x15u, 0x44u, 0x44u, 0x05u, 0x20u, 0x02u, 0x02u, 0x46u, 0x21u,
    0x12u, 0x55u, 0x04u, 0x35u, 0x45u, 0x04u, 0x34u, 0x44u, 0x54u, 0x56u, 0x44u, 0x42u, 0x53u, 0x02u, 0x34u, 0x11u,
};

alignas(64) static constexpr uint8_t kBuiltinLutE2M1_P1Rot[1024] = {
    0x01u, 0x52u, 0x10u, 0x44u, 0x61u, 0x00u, 0x40u, 0x26u, 0x63u, 0x51u, 0x21u, 0x41u, 0x10u, 0x00u, 0x63u, 0x20u,
    0x50u, 0x01u, 0x00u, 0x40u, 0x23u, 0x53u, 0x20u, 0x20u, 0x30u, 0x30u, 0x10u, 0x41u, 0x00u, 0x41u, 0x52u, 0x13u,
    0x40u, 0x03u, 0x00u, 0x21u, 0x10u, 0x51u, 0x01u, 0x12u, 0x22u, 0x02u, 0x46u, 0x23u, 0x31u, 0x40u, 0x31u, 0x05u,
    0x55u, 0x20u, 0x50u, 0x55u, 0x46u, 0x25u, 0x22u, 0x21u, 0x31u, 0x41u, 0x41u, 0x12u, 0x00u, 0x41u, 0x04u, 0x64u,
    0x43u, 0x11u, 0x41u, 0x20u, 0x11u, 0x42u, 0x13u, 0x51u, 0x16u, 0x12u, 0x40u, 0x41u, 0x64u, 0x30u, 0x22u, 0x41u,
    0x15u, 0x10u, 0x22u, 0x20u, 0x12u, 0x30u, 0x00u, 0x10u, 0x11u, 0x00u, 0x40u, 0x22u, 0x50u, 0x22u, 0x12u, 0x40u,
    0x40u, 0x62u, 0x31u, 0x55u, 0x30u, 0x20u, 0x31u, 0x05u, 0x10u, 0x51u, 0x22u, 0x41u, 0x24u, 0x20u, 0x25u, 0x41u,
    0x31u, 0x44u, 0x21u, 0x00u, 0x30u, 0x20u, 0x52u, 0x30u, 0x55u, 0x41u, 0x21u, 0x31u, 0x40u, 0x11u, 0x51u, 0x01u,
    0x10u, 0x31u, 0x22u, 0x25u, 0x20u, 0x20u, 0x30u, 0x20u, 0x01u, 0x41u, 0x35u, 0x52u, 0x31u, 0x11u, 0x11u, 0x21u,
    0x42u, 0x44u, 0x42u, 0x14u, 0x22u, 0x01u, 0x40u, 0x42u, 0x52u, 0x31u, 0x10u, 0x25u, 0x13u, 0x41u, 0x45u, 0x35u,
    0x51u, 0x11u, 0x11u, 0x02u, 0x22u, 0x61u, 0x21u, 0x11u, 0x11u, 0x40u, 0x02u, 0x32u, 0x22u, 0x45u, 0x40u, 0x11u,
    0x31u, 0x21u, 0x12u, 0x41u, 0x10u, 0x50u, 0x20u, 0x01u, 0x41u, 0x21u, 0x51u, 0x06u, 0x10u, 0x35u, 0x02u, 0x01u,
    0x55u, 0x20u, 0x31u, 0x53u, 0x21u, 0x40u, 0x41u, 0x52u, 0x32u, 0x52u, 0x50u, 0x62u, 0x01u, 0x31u, 0x41u, 0x51u,
    0x21u, 0x11u, 0x10u, 0x22u, 0x00u, 0x11u, 0x20u, 0x51u, 0x20u, 0x11u, 0x32u, 0x04u, 0x42u, 0x31u, 0x30u, 0x41u,
    0x22u, 0x11u, 0x11u, 0x30u, 0x51u, 0x21u, 0x21u, 0x12u, 0x10u, 0x12u, 0x40u, 0x14u, 0x50u, 0x13u, 0x02u, 0x00u,
    0x20u, 0x45u, 0x21u, 0x11u, 0x10u, 0x21u, 0x10u, 0x14u, 0x42u, 0x52u, 0x12u, 0x54u, 0x41u, 0x21u, 0x50u, 0x42u,
    0x15u, 0x41u, 0x21u, 0x51u, 0x54u, 0x16u, 0x26u, 0x53u, 0x65u, 0x21u, 0x22u, 0x11u, 0x42u, 0x45u, 0x45u, 0x12u,
    0x01u, 0x31u, 0x11u, 0x60u, 0x40u, 0x20u, 0x40u, 0x22u, 0x00u, 0x40u, 0x30u, 0x52u, 0x22u, 0x22u, 0x31u, 0x11u,
    0x62u, 0x52u, 0x41u, 0x50u, 0x01u, 0x00u, 0x41u, 0x42u, 0x53u, 0x41u, 0x04u, 0x41u, 0x43u, 0x10u, 0x54u, 0x12u,
    0x51u, 0x21u, 0x10u, 0x41u, 0x20u, 0x61u, 0x44u, 0x51u, 0x50u, 0x11u, 0x02u, 0x41u, 0x32u, 0x46u, 0x54u, 0x23u,
    0x32u, 0x32u, 0x01u, 0x62u, 0x03u, 0x51u, 0x12u, 0x03u, 0x43u, 0x45u, 0x65u, 0x20u, 0x21u, 0x21u, 0x01u, 0x12u,
    0x32u, 0x31u, 0x12u, 0x22u, 0x12u, 0x34u, 0x23u, 0x61u, 0x42u, 0x36u, 0x31u, 0x21u, 0x32u, 0x42u, 0x31u, 0x51u,
    0x51u, 0x21u, 0x11u, 0x65u, 0x15u, 0x50u, 0x13u, 0x51u, 0x42u, 0x22u, 0x22u, 0x32u, 0x60u, 0x32u, 0x12u, 0x43u,
    0x11u, 0x02u, 0x31u, 0x62u, 0x03u, 0x02u, 0x12u, 0x10u, 0x42u, 0x33u, 0x44u, 0x16u, 0x23u, 0x32u, 0x13u, 0x44u,
    0x23u, 0x52u, 0x25u, 0x10u, 0x12u, 0x11u, 0x02u, 0x34u, 0x12u, 0x02u, 0x33u, 0x32u, 0x42u, 0x32u, 0x45u, 0x32u,
    0x42u, 0x32u, 0x12u, 0x12u, 0x21u, 0x41u, 0x52u, 0x02u, 0x12u, 0x31u, 0x32u, 0x11u, 0x42u, 0x47u, 0x45u, 0x02u,
    0x33u, 0x44u, 0x12u, 0x61u, 0x12u, 0x24u, 0x42u, 0x12u, 0x12u, 0x12u, 0x42u, 0x54u, 0x32u, 0x05u, 0x46u, 0x22u,
    0x22u, 0x02u, 0x02u, 0x52u, 0x62u, 0x04u, 0x01u, 0x44u, 0x53u, 0x11u, 0x24u, 0x42u, 0x21u, 0x34u, 0x54u, 0x24u,
    0x24u, 0x32u, 0x14u, 0x42u, 0x33u, 0x61u, 0x14u, 0x01u, 0x20u, 0x42u, 0x21u, 0x32u, 0x30u, 0x31u, 0x34u, 0x54u,
    0x22u, 0x12u, 0x01u, 0x54u, 0x24u, 0x53u, 0x04u, 0x11u, 0x20u, 0x42u, 0x01u, 0x56u, 0x11u, 0x21u, 0x22u, 0x22u,
    0x24u, 0x23u, 0x22u, 0x21u, 0x14u, 0x13u, 0x12u, 0x14u, 0x03u, 0x13u, 0x33u, 0x41u, 0x22u, 0x42u, 0x42u, 0x04u,
    0x44u, 0x56u, 0x41u, 0x11u, 0x64u, 0x64u, 0x51u, 0x53u, 0x42u, 0x21u, 0x43u, 0x22u, 0x21u, 0x23u, 0x22u, 0x15u,
    0x13u, 0x13u, 0x30u, 0x51u, 0x52u, 0x40u, 0x25u, 0x33u, 0x22u, 0x64u, 0x22u, 0x41u, 0x52u, 0x42u, 0x01u, 0x43u,
    0x02u, 0x60u, 0x51u, 0x03u, 0x61u, 0x11u, 0x21u, 0x43u, 0x11u, 0x52u, 0x63u, 0x64u, 0x21u, 0x23u, 0x04u, 0x33u,
    0x24u, 0x43u, 0x34u, 0x45u, 0x41u, 0x13u, 0x10u, 0x01u, 0x13u, 0x20u, 0x34u, 0x02u, 0x15u, 0x03u, 0x54u, 0x25u,
    0x12u, 0x13u, 0x12u, 0x63u, 0x23u, 0x24u, 0x52u, 0x23u, 0x22u, 0x23u, 0x22u, 0x12u, 0x22u, 0x23u, 0x50u, 0x24u,
    0x54u, 0x01u, 0x24u, 0x42u, 0x12u, 0x27u, 0x32u, 0x04u, 0x05u, 0x44u, 0x14u, 0x21u, 0x31u, 0x11u, 0x43u, 0x12u,
    0x54u, 0x44u, 0x33u, 0x33u, 0x11u, 0x63u, 0x33u, 0x44u, 0x53u, 0x23u, 0x22u, 0x43u, 0x33u, 0x44u, 0x44u, 0x02u,
    0x44u, 0x44u, 0x42u, 0x15u, 0x35u, 0x53u, 0x04u, 0x44u, 0x42u, 0x24u, 0x24u, 0x34u, 0x24u, 0x43u, 0x23u, 0x25u,
    0x26u, 0x13u, 0x43u, 0x44u, 0x23u, 0x12u, 0x22u, 0x51u, 0x34u, 0x14u, 0x55u, 0x13u, 0x04u, 0x14u, 0x05u, 0x54u,
    0x21u, 0x14u, 0x43u, 0x65u, 0x35u, 0x42u, 0x42u, 0x52u, 0x25u, 0x25u, 0x55u, 0x14u, 0x14u, 0x21u, 0x11u, 0x53u,
    0x34u, 0x34u, 0x32u, 0x13u, 0x25u, 0x14u, 0x26u, 0x26u, 0x12u, 0x14u, 0x44u, 0x14u, 0x55u, 0x24u, 0x13u, 0x32u,
    0x30u, 0x57u, 0x35u, 0x11u, 0x43u, 0x12u, 0x04u, 0x13u, 0x13u, 0x54u, 0x23u, 0x15u, 0x44u, 0x23u, 0x15u, 0x43u,
    0x25u, 0x12u, 0x22u, 0x03u, 0x41u, 0x43u, 0x44u, 0x34u, 0x24u, 0x24u, 0x24u, 0x05u, 0x04u, 0x36u, 0x54u, 0x05u,
    0x05u, 0x20u, 0x44u, 0x55u, 0x26u, 0x37u, 0x34u, 0x25u, 0x02u, 0x32u, 0x24u, 0x43u, 0x34u, 0x23u, 0x43u, 0x01u,
    0x02u, 0x43u, 0x25u, 0x43u, 0x24u, 0x04u, 0x14u, 0x62u, 0x03u, 0x04u, 0x12u, 0x03u, 0x15u, 0x04u, 0x15u, 0x00u,
    0x15u, 0x13u, 0x24u, 0x61u, 0x12u, 0x56u, 0x56u, 0x22u, 0x33u, 0x44u, 0x10u, 0x16u, 0x35u, 0x40u, 0x15u, 0x15u,
    0x30u, 0x16u, 0x05u, 0x36u, 0x02u, 0x44u, 0x42u, 0x44u, 0x44u, 0x14u, 0x54u, 0x14u, 0x24u, 0x14u, 0x03u, 0x46u,
    0x52u, 0x35u, 0x24u, 0x43u, 0x24u, 0x34u, 0x34u, 0x44u, 0x33u, 0x34u, 0x44u, 0x24u, 0x61u, 0x43u, 0x43u, 0x54u,
    0x24u, 0x72u, 0x02u, 0x14u, 0x53u, 0x34u, 0x13u, 0x54u, 0x24u, 0x41u, 0x26u, 0x21u, 0x23u, 0x33u, 0x23u, 0x34u,
    0x13u, 0x20u, 0x23u, 0x60u, 0x54u, 0x34u, 0x44u, 0x33u, 0x32u, 0x06u, 0x41u, 0x14u, 0x54u, 0x23u, 0x26u, 0x03u,
    0x04u, 0x61u, 0x14u, 0x14u, 0x04u, 0x14u, 0x14u, 0x42u, 0x50u, 0x65u, 0x22u, 0x13u, 0x55u, 0x14u, 0x56u, 0x45u,
    0x11u, 0x52u, 0x21u, 0x11u, 0x22u, 0x13u, 0x43u, 0x34u, 0x03u, 0x14u, 0x15u, 0x06u, 0x45u, 0x45u, 0x63u, 0x24u,
    0x04u, 0x15u, 0x06u, 0x64u, 0x15u, 0x24u, 0x35u, 0x35u, 0x23u, 0x42u, 0x04u, 0x13u, 0x74u, 0x12u, 0x62u, 0x25u,
    0x25u, 0x42u, 0x21u, 0x50u, 0x41u, 0x70u, 0x40u, 0x54u, 0x66u, 0x25u, 0x15u, 0x11u, 0x23u, 0x16u, 0x15u, 0x12u,
    0x24u, 0x24u, 0x02u, 0x03u, 0x45u, 0x55u, 0x45u, 0x55u, 0x16u, 0x45u, 0x35u, 0x52u, 0x64u, 0x64u, 0x14u, 0x22u,
    0x45u, 0x56u, 0x53u, 0x41u, 0x25u, 0x52u, 0x24u, 0x73u, 0x42u, 0x35u, 0x45u, 0x46u, 0x71u, 0x03u, 0x02u, 0x25u,
    0x25u, 0x21u, 0x34u, 0x25u, 0x05u, 0x36u, 0x36u, 0x35u, 0x42u, 0x51u, 0x45u, 0x31u, 0x22u, 0x42u, 0x60u, 0x75u,
    0x24u, 0x41u, 0x25u, 0x40u, 0x11u, 0x54u, 0x10u, 0x35u, 0x35u, 0x01u, 0x52u, 0x16u, 0x10u, 0x14u, 0x15u, 0x01u,
    0x24u, 0x02u, 0x46u, 0x15u, 0x55u, 0x34u, 0x34u, 0x35u, 0x41u, 0x46u, 0x34u, 0x53u, 0x44u, 0x14u, 0x24u, 0x62u,
    0x24u, 0x44u, 0x15u, 0x66u, 0x45u, 0x15u, 0x05u, 0x26u, 0x21u, 0x32u, 0x65u, 0x06u, 0x32u, 0x06u, 0x45u, 0x25u,
    0x04u, 0x44u, 0x60u, 0x16u, 0x16u, 0x42u, 0x44u, 0x31u, 0x21u, 0x25u, 0x17u, 0x21u, 0x14u, 0x14u, 0x14u, 0x46u,
    0x54u, 0x53u, 0x45u, 0x53u, 0x36u, 0x11u, 0x05u, 0x02u, 0x14u, 0x52u, 0x53u, 0x14u, 0x26u, 0x15u, 0x62u, 0x04u,
    0x40u, 0x24u, 0x51u, 0x44u, 0x24u, 0x14u, 0x45u, 0x05u, 0x15u, 0x14u, 0x04u, 0x14u, 0x23u, 0x07u, 0x51u, 0x24u,
};

alignas(64) static constexpr uint8_t kBuiltinLutE2M1_P1Unrot[1024] = {
    0x61u, 0x20u, 0x10u, 0x40u, 0x40u, 0x00u, 0x31u, 0x32u, 0x42u, 0x03u, 0x11u, 0x51u, 0x11u, 0x34u, 0x21u, 0x12u,
    0x41u, 0x11u, 0x01u, 0x20u, 0x10u, 0x50u, 0x32u, 0x10u, 0x40u, 0x01u, 0x00u, 0x31u, 0x10u, 0x51u, 0x10u, 0x10u,
    0x40u, 0x10u, 0x00u, 0x20u, 0x20u, 0x23u, 0x20u, 0x00u, 0x30u, 0x10u, 0x50u, 0x31u, 0x11u, 0x40u, 0x44u, 0x00u,
    0x31u, 0x11u, 0x41u, 0x02u, 0x00u, 0x40u, 0x31u, 0x20u, 0x10u, 0x10u, 0x41u, 0x20u, 0x01u, 0x11u, 0x10u, 0x51u,
    0x21u, 0x10u, 0x41u, 0x11u, 0x21u, 0x30u, 0x10u, 0x10u, 0x20u, 0x00u, 0x11u, 0x20u, 0x35u, 0x20u, 0x10u, 0x30u,
    0x11u, 0x11u, 0x30u, 0x40u, 0x51u, 0x20u, 0x12u, 0x40u, 0x10u, 0x00u, 0x20u, 0x30u, 0x31u, 0x13u, 0x00u, 0x20u,
    0x10u, 0x41u, 0x20u, 0x10u, 0x41u, 0x21u, 0x32u, 0x23u, 0x13u, 0x40u, 0x21u, 0x00u, 0x30u, 0x21u, 0x10u, 0x21u,
    0x10u, 0x20u, 0x21u, 0x01u, 0x20u, 0x10u, 0x11u, 0x11u, 0x10u, 0x40u, 0x12u, 0x20u, 0x20u, 0x21u, 0x35u, 0x11u,
    0x11u, 0x30u, 0x10u, 0x50u, 0x20u, 0x20u, 0x30u, 0x24u, 0x00u, 0x33u, 0x10u, 0x23u, 0x21u, 0x00u, 0x21u, 0x20u,
    0x40u, 0x31u, 0x21u, 0x30u, 0x20u, 0x00u, 0x10u, 0x20u, 0x51u, 0x21u, 0x12u, 0x31u, 0x21u, 0x55u, 0x10u, 0x21u,
    0x41u, 0x32u, 0x01u, 0x30u, 0x12u, 0x52u, 0x10u, 0x11u, 0x11u, 0x01u, 0x22u, 0x31u, 0x21u, 0x21u, 0x21u, 0x01u,
    0x43u, 0x11u, 0x01u, 0x21u, 0x11u, 0x51u, 0x11u, 0x01u, 0x21u, 0x11u, 0x51u, 0x21u, 0x11u, 0x41u, 0x21u, 0x11u,
    0x31u, 0x02u, 0x41u, 0x55u, 0x01u, 0x11u, 0x14u, 0x45u, 0x20u, 0x12u, 0x50u, 0x21u, 0x01u, 0x31u, 0x11u, 0x60u,
    0x31u, 0x01u, 0x41u, 0x11u, 0x01u, 0x23u, 0x30u, 0x40u, 0x20u, 0x11u, 0x44u, 0x25u, 0x52u, 0x31u, 0x11u, 0x32u,
    0x21u, 0x62u, 0x60u, 0x11u, 0x41u, 0x21u, 0x00u, 0x32u, 0x11u, 0x45u, 0x21u, 0x21u, 0x40u, 0x11u, 0x00u, 0x51u,
    0x26u, 0x62u, 0x12u, 0x11u, 0x40u, 0x06u, 0x01u, 0x12u, 0x11u, 0x51u, 0x32u, 0x11u, 0x31u, 0x51u, 0x51u, 0x21u,
    0x20u, 0x41u, 0x21u, 0x11u, 0x41u, 0x05u, 0x50u, 0x20u, 0x12u, 0x30u, 0x31u, 0x01u, 0x11u, 0x12u, 0x41u, 0x11u,
    0x11u, 0x31u, 0x02u, 0x51u, 0x11u, 0x10u, 0x30u, 0x11u, 0x01u, 0x25u, 0x41u, 0x41u, 0x21u, 0x21u, 0x31u, 0x04u,
    0x20u, 0x21u, 0x11u, 0x41u, 0x21u, 0x01u, 0x22u, 0x11u, 0x40u, 0x30u, 0x10u, 0x41u, 0x02u, 0x01u, 0x22u, 0x54u,
    0x40u, 0x55u, 0x02u, 0x41u, 0x11u, 0x51u, 0x21u, 0x20u, 0x30u, 0x11u, 0x21u, 0x31u, 0x30u, 0x46u, 0x12u, 0x01u,
    0x31u, 0x40u, 0x01u, 0x21u, 0x11u, 0x41u, 0x20u, 0x01u, 0x01u, 0x10u, 0x50u, 0x22u, 0x21u, 0x41u, 0x01u, 0x01u,
    0x41u, 0x41u, 0x41u, 0x11u, 0x02u, 0x31u, 0x10u, 0x61u, 0x10u, 0x00u, 0x40u, 0x21u, 0x01u, 0x42u, 0x22u, 0x50u,
    0x20u, 0x21u, 0x11u, 0x11u, 0x01u, 0x11u, 0x11u, 0x41u, 0x11u, 0x30u, 0x31u, 0x41u, 0x52u, 0x21u, 0x12u, 0x31u,
    0x11u, 0x01u, 0x25u, 0x42u, 0x41u, 0x21u, 0x11u, 0x10u, 0x31u, 0x00u, 0x21u, 0x22u, 0x11u, 0x21u, 0x01u, 0x31u,
    0x10u, 0x46u, 0x21u, 0x03u, 0x40u, 0x11u, 0x62u, 0x62u, 0x10u, 0x60u, 0x12u, 0x32u, 0x31u, 0x05u, 0x30u, 0x10u,
    0x11u, 0x32u, 0x32u, 0x20u, 0x21u, 0x41u, 0x42u, 0x11u, 0x17u, 0x40u, 0x12u, 0x12u, 0x21u, 0x02u, 0x21u, 0x22u,
    0x11u, 0x02u, 0x02u, 0x02u, 0x01u, 0x11u, 0x42u, 0x42u, 0x02u, 0x11u, 0x24u, 0x50u, 0x01u, 0x01u, 0x10u, 0x12u,
    0x05u, 0x01u, 0x20u, 0x53u, 0x52u, 0x41u, 0x32u, 0x12u, 0x52u, 0x22u, 0x22u, 0x42u, 0x11u, 0x01u, 0x35u, 0x42u,
    0x43u, 0x02u, 0x02u, 0x22u, 0x12u, 0x14u, 0x52u, 0x12u, 0x42u, 0x03u, 0x12u, 0x21u, 0x12u, 0x51u, 0x54u, 0x22u,
    0x21u, 0x12u, 0x12u, 0x53u, 0x33u, 0x42u, 0x22u, 0x21u, 0x44u, 0x22u, 0x43u, 0x24u, 0x22u, 0x42u, 0x22u, 0x11u,
    0x12u, 0x26u, 0x51u, 0x12u, 0x01u, 0x22u, 0x64u, 0x12u, 0x23u, 0x22u, 0x13u, 0x46u, 0x24u, 0x33u, 0x23u, 0x03u,
    0x03u, 0x11u, 0x32u, 0x01u, 0x20u, 0x32u, 0x23u, 0x42u, 0x12u, 0x12u, 0x21u, 0x22u, 0x52u, 0x22u, 0x12u, 0x42u,
    0x13u, 0x12u, 0x32u, 0x23u, 0x14u, 0x11u, 0x14u, 0x32u, 0x12u, 0x11u, 0x11u, 0x22u, 0x33u, 0x23u, 0x02u, 0x41u,
    0x41u, 0x21u, 0x21u, 0x13u, 0x24u, 0x24u, 0x22u, 0x63u, 0x02u, 0x23u, 0x42u, 0x33u, 0x12u, 0x13u, 0x52u, 0x22u,
    0x31u, 0x41u, 0x11u, 0x23u, 0x33u, 0x11u, 0x22u, 0x12u, 0x11u, 0x42u, 0x32u, 0x12u, 0x22u, 0x02u, 0x43u, 0x43u,
    0x02u, 0x02u, 0x12u, 0x32u, 0x42u, 0x31u, 0x42u, 0x31u, 0x02u, 0x32u, 0x22u, 0x22u, 0x21u, 0x01u, 0x04u, 0x11u,
    0x03u, 0x34u, 0x23u, 0x31u, 0x11u, 0x13u, 0x12u, 0x12u, 0x52u, 0x02u, 0x22u, 0x41u, 0x32u, 0x11u, 0x11u, 0x11u,
    0x42u, 0x43u, 0x03u, 0x14u, 0x12u, 0x14u, 0x23u, 0x02u, 0x41u, 0x32u, 0x02u, 0x04u, 0x11u, 0x00u, 0x22u, 0x12u,
    0x05u, 0x12u, 0x14u, 0x04u, 0x04u, 0x42u, 0x42u, 0x13u, 0x32u, 0x31u, 0x31u, 0x15u, 0x15u, 0x14u, 0x04u, 0x45u,
    0x25u, 0x14u, 0x42u, 0x23u, 0x03u, 0x54u, 0x22u, 0x32u, 0x22u, 0x02u, 0x43u, 0x15u, 0x02u, 0x15u, 0x00u, 0x44u,
    0x25u, 0x12u, 0x22u, 0x14u, 0x14u, 0x21u, 0x25u, 0x32u, 0x20u, 0x30u, 0x31u, 0x43u, 0x44u, 0x50u, 0x65u, 0x43u,
    0x14u, 0x02u, 0x12u, 0x14u, 0x35u, 0x14u, 0x14u, 0x04u, 0x13u, 0x02u, 0x32u, 0x22u, 0x44u, 0x44u, 0x13u, 0x24u,
    0x24u, 0x13u, 0x47u, 0x05u, 0x33u, 0x24u, 0x14u, 0x23u, 0x13u, 0x42u, 0x22u, 0x12u, 0x61u, 0x15u, 0x74u, 0x13u,
    0x02u, 0x43u, 0x16u, 0x03u, 0x13u, 0x13u, 0x14u, 0x22u, 0x14u, 0x00u, 0x13u, 0x13u, 0x64u, 0x06u, 0x52u, 0x14u,
    0x23u, 0x33u, 0x13u, 0x54u, 0x34u, 0x34u, 0x34u, 0x12u, 0x04u, 0x24u, 0x13u, 0x14u, 0x23u, 0x32u, 0x33u, 0x22u,
    0x53u, 0x56u, 0x12u, 0x43u, 0x42u, 0x05u, 0x24u, 0x13u, 0x24u, 0x32u, 0x24u, 0x43u, 0x22u, 0x03u, 0x11u, 0x11u,
    0x44u, 0x23u, 0x03u, 0x45u, 0x12u, 0x53u, 0x23u, 0x02u, 0x43u, 0x23u, 0x23u, 0x33u, 0x12u, 0x33u, 0x23u, 0x13u,
    0x04u, 0x13u, 0x32u, 0x42u, 0x24u, 0x43u, 0x22u, 0x12u, 0x13u, 0x52u, 0x05u, 0x22u, 0x22u, 0x33u, 0x34u, 0x04u,
    0x14u, 0x03u, 0x43u, 0x34u, 0x13u, 0x63u, 0x12u, 0x53u, 0x24u, 0x40u, 0x41u, 0x23u, 0x14u, 0x03u, 0x02u, 0x15u,
    0x15u, 0x35u, 0x42u, 0x12u, 0x13u, 0x13u, 0x21u, 0x44u, 0x34u, 0x10u, 0x34u, 0x22u, 0x53u, 0x53u, 0x43u, 0x44u,
    0x23u, 0x52u, 0x24u, 0x02u, 0x22u, 0x42u, 0x44u, 0x32u, 0x31u, 0x50u, 0x42u, 0x12u, 0x33u, 0x34u, 0x15u, 0x03u,
    0x14u, 0x04u, 0x04u, 0x12u, 0x44u, 0x24u, 0x23u, 0x14u, 0x23u, 0x44u, 0x44u, 0x11u, 0x42u, 0x37u, 0x16u, 0x34u,
    0x34u, 0x34u, 0x24u, 0x13u, 0x13u, 0x12u, 0x54u, 0x51u, 0x55u, 0x33u, 0x02u, 0x13u, 0x42u, 0x14u, 0x44u, 0x23u,
    0x43u, 0x43u, 0x03u, 0x54u, 0x14u, 0x13u, 0x24u, 0x04u, 0x04u, 0x23u, 0x35u, 0x42u, 0x26u, 0x04u, 0x51u, 0x13u,
    0x64u, 0x32u, 0x72u, 0x44u, 0x24u, 0x23u, 0x22u, 0x51u, 0x54u, 0x24u, 0x24u, 0x32u, 0x22u, 0x00u, 0x16u, 0x02u,
    0x12u, 0x22u, 0x03u, 0x26u, 0x04u, 0x52u, 0x44u, 0x23u, 0x34u, 0x24u, 0x04u, 0x13u, 0x03u, 0x43u, 0x31u, 0x45u,
    0x14u, 0x32u, 0x34u, 0x71u, 0x14u, 0x43u, 0x23u, 0x44u, 0x24u, 0x14u, 0x22u, 0x33u, 0x01u, 0x44u, 0x42u, 0x03u,
    0x13u, 0x02u, 0x44u, 0x34u, 0x35u, 0x14u, 0x12u, 0x13u, 0x14u, 0x14u, 0x24u, 0x33u, 0x23u, 0x15u, 0x14u, 0x54u,
    0x04u, 0x41u, 0x34u, 0x22u, 0x15u, 0x14u, 0x14u, 0x45u, 0x55u, 0x22u, 0x41u, 0x16u, 0x04u, 0x36u, 0x02u, 0x43u,
    0x32u, 0x12u, 0x14u, 0x12u, 0x45u, 0x54u, 0x05u, 0x25u, 0x24u, 0x33u, 0x24u, 0x15u, 0x52u, 0x25u, 0x05u, 0x12u,
    0x15u, 0x04u, 0x35u, 0x24u, 0x34u, 0x15u, 0x32u, 0x05u, 0x53u, 0x53u, 0x24u, 0x61u, 0x22u, 0x03u, 0x12u, 0x13u,
    0x45u, 0x45u, 0x25u, 0x15u, 0x31u, 0x22u, 0x25u, 0x25u, 0x15u, 0x25u, 0x13u, 0x70u, 0x43u, 0x34u, 0x41u, 0x06u,
    0x24u, 0x14u, 0x12u, 0x01u, 0x25u, 0x15u, 0x35u, 0x21u, 0x23u, 0x61u, 0x15u, 0x16u, 0x35u, 0x34u, 0x34u, 0x21u,
    0x21u, 0x14u, 0x24u, 0x34u, 0x02u, 0x04u, 0x25u, 0x00u, 0x52u, 0x53u, 0x25u, 0x36u, 0x15u, 0x00u, 0x31u, 0x21u,
};

struct CanonicalTables {
    int8_t   fib1024_i8[FTQ_LUT_FIB1024 * 2u];
    int8_t   mag1024_a[FTQ_LUT_FIB1024], mag1024_b[FTQ_LUT_FIB1024];
    int8_t   fib512_i8[FTQ_LUT_FIB512 * 2u];
    int8_t   mag512_a[FTQ_LUT_FIB512], mag512_b[FTQ_LUT_FIB512];
    uint16_t fib1024_fp16[FTQ_LUT_FIB1024 * 2u];
    uint16_t fib512_fp16[FTQ_LUT_FIB512 * 2u];
    uint8_t  fib1024_e2m1[FTQ_LUT_FIB1024];
    int8_t   e2m1_gauss_a[FTQ_LUT_FIB1024], e2m1_gauss_b[FTQ_LUT_FIB1024];
    int8_t   e2m1_s150_a[FTQ_LUT_FIB1024], e2m1_s150_b[FTQ_LUT_FIB1024];
    int8_t   e2m1_r165_a[FTQ_LUT_FIB1024], e2m1_r165_b[FTQ_LUT_FIB1024];
    int8_t   e2m1_p1_rot_a[FTQ_LUT_FIB1024], e2m1_p1_rot_b[FTQ_LUT_FIB1024];
    int8_t   e2m1_p1_unrot_a[FTQ_LUT_FIB1024], e2m1_p1_unrot_b[FTQ_LUT_FIB1024];
    float    fib1024_i8_a[FTQ_LUT_FIB1024];
    float    fib1024_i8_b[FTQ_LUT_FIB1024];
    float    fib512_i8_a[FTQ_LUT_FIB512];
    float    fib512_i8_b[FTQ_LUT_FIB512];
    float    fib1024_a[FTQ_LUT_FIB1024];
    float    fib1024_b[FTQ_LUT_FIB1024];
    float    fib512_a[FTQ_LUT_FIB512];
    float    fib512_b[FTQ_LUT_FIB512];

    CanonicalTables() {
        const double phi = 0.61803398874989484820458683436564;
        const float dyadic = ftq_internal::FTQ_INT8_DYADIC_SCALE;

        double raw1024_a[FTQ_LUT_FIB1024], raw1024_b[FTQ_LUT_FIB1024];
        double mx1024 = 0.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB1024; m++) {
            double u = 0.5 + 0.5 * ((double)m + 0.5) / (double)FTQ_LUT_FIB1024;
            double v = 0.5 + 0.5 * std::fmod((double)m * phi + 0.5 / (double)FTQ_LUT_FIB1024, 1.0);
            raw1024_a[m] = invphi(u);
            raw1024_b[m] = invphi(v);
            if (raw1024_a[m] > mx1024) mx1024 = raw1024_a[m];
            if (raw1024_b[m] > mx1024) mx1024 = raw1024_b[m];
        }
        double sc1024 = mx1024 / 127.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB1024; m++) {
            uint16_t ha = ftq_internal::fp32_to_fp16((float)raw1024_a[m]) & 0x7FFFu;
            uint16_t hb = ftq_internal::fp32_to_fp16((float)raw1024_b[m]) & 0x7FFFu;
            fib1024_fp16[2u * m + 0u] = ha;
            fib1024_fp16[2u * m + 1u] = hb;
            fib1024_a[m] = ftq_internal::fp16_to_fp32(ha);
            fib1024_b[m] = ftq_internal::fp16_to_fp32(hb);

            int qa = (int)std::floor(raw1024_a[m] / sc1024 + 0.5);
            int qb = (int)std::floor(raw1024_b[m] / sc1024 + 0.5);
            if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
            if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
            fib1024_i8[2u * m + 0u] = mag1024_a[m] = (int8_t)qa;
            fib1024_i8[2u * m + 1u] = mag1024_b[m] = (int8_t)qb;
            fib1024_i8_a[m] = (float)qa * dyadic;
            fib1024_i8_b[m] = (float)qb * dyadic;

            /* Canonical Gaussian Packed E2M1 codebook snapped at 1D Lloyd-Max Gaussian scale (0.25 / 2.0534). */
            constexpr double kGaussE2M1Scale = 0.25 / 2.053386;
            uint8_t ca = ftq_internal::snap_to_e2m1_dyadic_code((float)(raw1024_a[m] * kGaussE2M1Scale));
            uint8_t cb = ftq_internal::snap_to_e2m1_dyadic_code((float)(raw1024_b[m] * kGaussE2M1Scale));
            fib1024_e2m1[m] = (uint8_t)(ca | (cb << 4u));
            e2m1_gauss_a[m] = ftq_internal::kE2M1DyadicLevelsI8[ca];
            e2m1_gauss_b[m] = ftq_internal::kE2M1DyadicLevelsI8[cb];
            e2m1_s150_a[m]  = ftq_internal::kE2M1DyadicLevelsI8[kBuiltinLutE2M1_S150[m] & 7u];
            e2m1_s150_b[m]  = ftq_internal::kE2M1DyadicLevelsI8[(kBuiltinLutE2M1_S150[m] >> 4u) & 7u];
            e2m1_r165_a[m]  = ftq_internal::kE2M1DyadicLevelsI8[kBuiltinLutE2M1_R165[m] & 7u];
            e2m1_r165_b[m]  = ftq_internal::kE2M1DyadicLevelsI8[(kBuiltinLutE2M1_R165[m] >> 4u) & 7u];
            e2m1_p1_rot_a[m] = ftq_internal::kE2M1DyadicLevelsI8[kBuiltinLutE2M1_P1Rot[m] & 7u];
            e2m1_p1_rot_b[m] = ftq_internal::kE2M1DyadicLevelsI8[(kBuiltinLutE2M1_P1Rot[m] >> 4u) & 7u];
            e2m1_p1_unrot_a[m] = ftq_internal::kE2M1DyadicLevelsI8[kBuiltinLutE2M1_P1Unrot[m] & 7u];
            e2m1_p1_unrot_b[m] = ftq_internal::kE2M1DyadicLevelsI8[(kBuiltinLutE2M1_P1Unrot[m] >> 4u) & 7u];
        }

        double raw512_a[FTQ_LUT_FIB512], raw512_b[FTQ_LUT_FIB512];
        double mx512 = 0.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB512; m++) {
            double u = 0.5 + 0.5 * ((double)m + 0.5) / (double)FTQ_LUT_FIB512;
            double v = 0.5 + 0.5 * std::fmod((double)m * phi + 0.5 / (double)FTQ_LUT_FIB512, 1.0);
            raw512_a[m] = invphi(u);
            raw512_b[m] = invphi(v);
            if (raw512_a[m] > mx512) mx512 = raw512_a[m];
            if (raw512_b[m] > mx512) mx512 = raw512_b[m];
        }
        double sc512 = mx512 / 127.0;
        for (uint32_t m = 0; m < FTQ_LUT_FIB512; m++) {
            uint16_t ha = ftq_internal::fp32_to_fp16((float)raw512_a[m]) & 0x7FFFu;
            uint16_t hb = ftq_internal::fp32_to_fp16((float)raw512_b[m]) & 0x7FFFu;
            fib512_fp16[2u * m + 0u] = ha;
            fib512_fp16[2u * m + 1u] = hb;
            fib512_a[m] = ftq_internal::fp16_to_fp32(ha);
            fib512_b[m] = ftq_internal::fp16_to_fp32(hb);

            int qa = (int)std::floor(raw512_a[m] / sc512 + 0.5);
            int qb = (int)std::floor(raw512_b[m] / sc512 + 0.5);
            if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
            if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
            fib512_i8[2u * m + 0u] = mag512_a[m] = (int8_t)qa;
            fib512_i8[2u * m + 1u] = mag512_b[m] = (int8_t)qb;
            fib512_i8_a[m] = (float)qa * dyadic;
            fib512_i8_b[m] = (float)qb * dyadic;
        }
    }
};

const CanonicalTables &canonical_tables() {
    static const CanonicalTables inst;
    return inst;
}

float default_fine_delta_for(uint8_t nc, uint8_t fb) {
    if (fb == 0u) return 0.0f;
    float S;
    if (nc <= 32u)      S = (fb == 1u) ? 1.90f : (fb == 2u) ? 1.85f : (fb == 3u) ? 2.25f : (fb == 4u) ? 2.65f : (fb == 5u) ? 3.00f : 3.30f;
    else if (nc <= 40u) S = (fb == 1u) ? 1.55f : (fb == 2u) ? 1.65f : (fb == 3u) ? 1.95f : (fb == 4u) ? 2.25f : (fb == 5u) ? 2.50f : 2.75f;
    else                S = (fb == 1u) ? 1.25f : (fb == 2u) ? 1.40f : (fb == 3u) ? 1.65f : (fb == 4u) ? 1.85f : (fb == 5u) ? 2.05f : 2.25f;
    return S / (float)(1u << fb);
}

/* Explicit field-by-field little-endian serialization for the 32-byte ftq_format header block. */
void serialize_format_le(const ftq_format &fmt, uint8_t dst[32]) {
    uint32_t fd_bits = 0;
    std::memcpy(&fd_bits, &fmt.fine_delta, sizeof(fd_bits));
    ftq_internal::store_le32(dst + 0,  FTQ1_WIRE_FORMAT_SIZE);
    ftq_internal::store_le32(dst + 4,  FTQ_ABI_VERSION);
    ftq_internal::store_le32(dst + 8,  fmt.rows);
    ftq_internal::store_le32(dst + 12, fmt.cols);
    ftq_internal::store_le32(dst + 16, fmt.flags);
    ftq_internal::store_le16(dst + 20, fmt.rate_q3);
    dst[22] = fmt.lut_kind;
    dst[23] = fmt.scale_kind;
    ftq_internal::store_le32(dst + 24, fd_bits);
    ftq_internal::store_le16(dst + 28, fmt.lut_id);
    ftq_internal::store_le16(dst + 30, fmt.lut_version);
}

} // namespace

namespace ftq_internal {

void resolve_lut_i8(const ftq_tensor *t, int8_t out_a[FTQ_LUT_MAX_ENTRIES],
                    int8_t out_b[FTQ_LUT_MAX_ENTRIES], uint32_t *out_shift, uint32_t *out_mask) {
    const auto &ct = canonical_tables();
    if (is_lut_e2m1(t->fmt.lut_kind)) {
        if (out_shift) *out_shift = 21u;
        if (out_mask)  *out_mask  = FTQ_LUT_FIB1024 - 1u;
        if (!(t->fmt.flags & FTQ_FLAG_CUSTOM_LUT) && t->fmt.lut_version == FTQ_LUT_VER_V1) {
            if (t->fmt.lut_id == FTQ_LUT_ID_GAUSS_FIB) {
                std::memcpy(out_a, ct.e2m1_gauss_a, FTQ_LUT_FIB1024);
                std::memcpy(out_b, ct.e2m1_gauss_b, FTQ_LUT_FIB1024);
                return;
            }
            if (t->fmt.lut_id == FTQ_LUT_ID_E2M1_S150) {
                std::memcpy(out_a, ct.e2m1_s150_a, FTQ_LUT_FIB1024);
                std::memcpy(out_b, ct.e2m1_s150_b, FTQ_LUT_FIB1024);
                return;
            }
            if (t->fmt.lut_id == FTQ_LUT_ID_E2M1_R165) {
                std::memcpy(out_a, ct.e2m1_r165_a, FTQ_LUT_FIB1024);
                std::memcpy(out_b, ct.e2m1_r165_b, FTQ_LUT_FIB1024);
                return;
            }
            if (t->fmt.lut_id == FTQ_LUT_ID_E2M1_P1_ROT) {
                std::memcpy(out_a, ct.e2m1_p1_rot_a, FTQ_LUT_FIB1024);
                std::memcpy(out_b, ct.e2m1_p1_rot_b, FTQ_LUT_FIB1024);
                return;
            }
            if (t->fmt.lut_id == FTQ_LUT_ID_E2M1_P1_UNROT) {
                std::memcpy(out_a, ct.e2m1_p1_unrot_a, FTQ_LUT_FIB1024);
                std::memcpy(out_b, ct.e2m1_p1_unrot_b, FTQ_LUT_FIB1024);
                return;
            }
        }
        const uint8_t *p = t->lut ? static_cast<const uint8_t *>(t->lut) : ct.fib1024_e2m1;
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_LUT, 1);
#endif
        for (uint32_t m = 0; m < FTQ_LUT_FIB1024; m++) {
            out_a[m] = kE2M1DyadicLevelsI8[p[m] & 7u];
            out_b[m] = kE2M1DyadicLevelsI8[(p[m] >> 4u) & 7u];
        }
        return;
    }
    const uint32_t M = (t->fmt.lut_kind == FTQ_LUT_INT8_1024) ? FTQ_LUT_FIB1024 : FTQ_LUT_FIB512;
    if (out_shift) *out_shift = (M == FTQ_LUT_FIB1024) ? 21u : 22u;
    if (out_mask)  *out_mask  = M - 1u;
    if (!(t->fmt.flags & FTQ_FLAG_CUSTOM_LUT)) {
        const bool large = M == FTQ_LUT_FIB1024;
        std::memcpy(out_a, large ? ct.mag1024_a : ct.mag512_a, M);
        std::memcpy(out_b, large ? ct.mag1024_b : ct.mag512_b, M);
        return;
    }
    const int8_t *p = t->lut ? static_cast<const int8_t *>(t->lut)
                             : ((M == FTQ_LUT_FIB1024) ? ct.fib1024_i8 : ct.fib512_i8);
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_LUT, 1);
#endif
    for (uint32_t m = 0; m < M; m++) {
        int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
        int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
        out_a[m] = (int8_t)qa;
        out_b[m] = (int8_t)qb;
    }
}

} // namespace ftq_internal

extern "C" {

#ifndef FTQ_VERSION_STRING
#  define FTQ_VERSION_STRING "0.1.0"
#endif

FTQ_API uint32_t ftq_abi_version(void) { return FTQ_ABI_VERSION; }
FTQ_API const char *ftq_version_string(void) { return FTQ_VERSION_STRING; }

FTQ_API const char *ftq_strerror(ftq_status s) {
    switch (s) {
        case FTQ_OK:                       return "ok";
        case FTQ_ERROR_INVALID_ARG:        return "invalid argument";
        case FTQ_ERROR_ABI_MISMATCH:       return "ABI version or struct_size mismatch";
        case FTQ_ERROR_BAD_RATE:           return "unsupported rate_q3 (must be 8..64)";
        case FTQ_ERROR_BAD_SHAPE:          return "invalid tensor shape";
        case FTQ_ERROR_BUFFER_TOO_SMALL:   return "buffer too small";
        case FTQ_ERROR_BAD_ALIGNMENT:      return "buffer alignment error";
        case FTQ_ERROR_CORRUPT:            return "corrupt or inconsistent FTQ payload";
        case FTQ_ERROR_UNSUPPORTED:        return "unsupported option or backend";
        case FTQ_ERROR_OUT_OF_MEMORY:      return "out of memory";
        case FTQ_ERROR_BACKEND:            return "GPU backend error";
        case FTQ_ERROR_IO:                 return "container reader I/O failure";
        case FTQ_ERROR_CAPTURE_UNSAFE:     return "operation is not safe during graph capture";
        case FTQ_ERROR_SCRATCH_TOO_SMALL:  return "caller scratch buffer too small";
        case FTQ_ERROR_STALE_GENERATION:   return "stale slot or weight generation";
        case FTQ_ERROR_CLASS_MISMATCH:     return "expert blob class mismatch";
        default:                           return "unknown error";
    }
}

FTQ_API const int8_t   *ftq_builtin_lut_int8_1024(void) { return canonical_tables().fib1024_i8; }
FTQ_API const int8_t   *ftq_builtin_lut_int8_512(void)  { return canonical_tables().fib512_i8; }
FTQ_API const uint16_t *ftq_builtin_lut_fp16_1024(void) { return canonical_tables().fib1024_fp16; }
FTQ_API const uint16_t *ftq_builtin_lut_fp16_512(void)  { return canonical_tables().fib512_fp16; }
FTQ_API const uint8_t  *ftq_builtin_lut_e2m1_1024(void) { return canonical_tables().fib1024_e2m1; }
FTQ_API float           ftq_builtin_lut_int8_scale(void){ return ftq_internal::FTQ_INT8_DYADIC_SCALE; }

FTQ_API const void *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version) {
    if (lut_version == FTQ_LUT_VER_V1) {
        const auto &ct = canonical_tables();
        if (lut_id == FTQ_LUT_ID_GAUSS_FIB) {
            switch (lut_kind) {
                case FTQ_LUT_INT8_1024: return ct.fib1024_i8;
                case FTQ_LUT_INT8_512:  return ct.fib512_i8;
                case FTQ_LUT_FP16_1024: return ct.fib1024_fp16;
                case FTQ_LUT_FP16_512:  return ct.fib512_fp16;
                case FTQ_LUT_E2M1_1024: return ct.fib1024_e2m1;
                default:                return nullptr;
            }
        }
        if (lut_kind == FTQ_LUT_E2M1_1024) {
            if (lut_id == FTQ_LUT_ID_E2M1_S150) return kBuiltinLutE2M1_S150;
            if (lut_id == FTQ_LUT_ID_E2M1_R165) return kBuiltinLutE2M1_R165;
            if (lut_id == FTQ_LUT_ID_E2M1_P1_ROT) return kBuiltinLutE2M1_P1Rot;
            if (lut_id == FTQ_LUT_ID_E2M1_P1_UNROT) return kBuiltinLutE2M1_P1Unrot;
        }
    }
    return nullptr;
}

FTQ_API size_t ftq_lut_byte_size(uint8_t lut_kind) {
    /* Pass-through kinds (FTQ_PT_*) carry no LUT and always return 0. */
    switch (lut_kind) {
        case FTQ_LUT_INT8_1024: return FTQ_LUT_FIB1024 * 2u; /* 2048 B */
        case FTQ_LUT_INT8_512:  return FTQ_LUT_FIB512  * 2u; /* 1024 B */
        case FTQ_LUT_FP16_1024: return FTQ_LUT_FIB1024 * 4u; /* 4096 B */
        case FTQ_LUT_FP16_512:  return FTQ_LUT_FIB512  * 4u; /* 2048 B */
        case FTQ_LUT_E2M1_1024: return FTQ_LUT_FIB1024;      /* 1024 B */
        default:                return 0u;
    }
}

FTQ_API void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3) {
    if (!fmt) return;
    std::memset(fmt, 0, sizeof(*fmt));
    fmt->struct_size = FTQ1_WIRE_FORMAT_SIZE;
    fmt->abi_version = FTQ_ABI_VERSION;
    fmt->rows = rows;
    fmt->cols = cols;
    fmt->flags = 0u;
    fmt->rate_q3 = rate_q3;
    fmt->lut_kind = ftq_default_lut_kind(rate_q3);
    fmt->scale_kind = FTQ_SCALE_FP16;
    fmt->fine_delta = 0.0f;
    fmt->lut_id = FTQ_LUT_ID_GAUSS_FIB;
    fmt->lut_version = FTQ_LUT_VER_V1;
}

FTQ_API ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec) {
    if (!out_spec) return FTQ_ERROR_INVALID_ARG;
    if (rate_q3 < FTQ_RATE_Q3_MIN || rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_ERROR_BAD_RATE;
    uint8_t fb = (rate_q3 < 24u) ? 0u : (uint8_t)((rate_q3 - 16u) / 8u);
    uint8_t nc = (uint8_t)((rate_q3 - 8u * fb) * 2u);
    out_spec->rate_q3 = rate_q3;
    out_spec->nc = nc;
    out_spec->fine_bits = fb;
    out_spec->coarse_words = (uint32_t)(nc >> 1);
    out_spec->fine_words = 8u * (uint32_t)fb;
    out_spec->tile_bytes = 4u * (uint32_t)rate_q3;
    out_spec->default_delta = default_fine_delta_for(nc, fb);
    return FTQ_OK;
}

FTQ_API ftq_status ftq_pt_class_validate(uint32_t rows, uint32_t cols, uint32_t flags,
                                         uint16_t rate_q3, uint8_t pt_kind, uint8_t scale_kind,
                                         uint16_t block_rows, uint16_t block_cols) {
    if (rows == 0u || cols == 0u) return FTQ_ERROR_BAD_SHAPE;
    if (flags != FTQ_FLAG_PASSTHROUGH) return FTQ_ERROR_UNSUPPORTED;

    switch (pt_kind) {
        case FTQ_PT_E2M1_MXFP4:
            if (rate_q3 != 32u) return FTQ_ERROR_BAD_RATE;
            if (scale_kind != FTQ_SCALE_E8M0) return FTQ_ERROR_UNSUPPORTED;
            if (block_rows != 1u || block_cols != 32u) return FTQ_ERROR_UNSUPPORTED;
            if ((cols & 1u) != 0u) return FTQ_ERROR_BAD_SHAPE;
            return FTQ_OK;

        case FTQ_PT_E2M1_NVFP4_MUL:
        case FTQ_PT_E2M1_NVFP4_DIV:
            if (rate_q3 != 32u) return FTQ_ERROR_BAD_RATE;
            if (scale_kind != FTQ_SCALE_FP8_E4M3) return FTQ_ERROR_UNSUPPORTED;
            if (block_rows != 1u || block_cols != 16u) return FTQ_ERROR_UNSUPPORTED;
            if ((cols & 1u) != 0u) return FTQ_ERROR_BAD_SHAPE;
            return FTQ_OK;

        case FTQ_PT_E4M3_FP8:
            if (rate_q3 != 64u) return FTQ_ERROR_BAD_RATE;
            if (scale_kind == FTQ_SCALE_E8M0) {
                const bool ok_blk = (block_rows == 1u && block_cols == 32u) ||
                                    (block_rows == 32u && block_cols == 32u) ||
                                    (block_rows == 128u && block_cols == 128u);
                return ok_blk ? FTQ_OK : FTQ_ERROR_UNSUPPORTED;
            }
            if (scale_kind == FTQ_SCALE_FP32 || scale_kind == FTQ_SCALE_FP16) {
                const bool ok_blk = (block_rows == 128u && block_cols == 128u) ||
                                    (block_rows == 32u && block_cols == 32u) ||
                                    (block_rows == 1u && block_cols == 128u) ||
                                    (block_rows == 1u && block_cols == 0u) ||
                                    (block_rows == 0u && block_cols == 0u);
                return ok_blk ? FTQ_OK : FTQ_ERROR_UNSUPPORTED;
            }
            return FTQ_ERROR_UNSUPPORTED;

        default:
            return FTQ_ERROR_UNSUPPORTED;
    }
}

FTQ_API ftq_status ftq_format_validate(const ftq_format *fmt) {
    if (!fmt) return FTQ_ERROR_INVALID_ARG;
    if (fmt->struct_size != FTQ1_WIRE_FORMAT_SIZE || fmt->abi_version != FTQ_ABI_VERSION)
        return FTQ_ERROR_ABI_MISMATCH;
    if (fmt->rows == 0u || fmt->cols == 0u) return FTQ_ERROR_BAD_SHAPE;
    if ((fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        ftq_status st = ftq_pt_class_validate(fmt->rows, fmt->cols, fmt->flags, fmt->rate_q3,
                                              fmt->lut_kind, fmt->scale_kind,
                                              fmt->lut_id, fmt->lut_version);
        if (st != FTQ_OK) return st;
        if (fmt->lut_kind == FTQ_PT_E2M1_NVFP4_MUL || fmt->lut_kind == FTQ_PT_E2M1_NVFP4_DIV) {
            /* Wire validity requires only finite positive global scale (no F32 reciprocal check). */
            if (!std::isfinite(fmt->fine_delta) || !(fmt->fine_delta > 0.0f)) {
                return FTQ_ERROR_INVALID_ARG;
            }
        } else {
            uint32_t fd_bits = 0u;
            std::memcpy(&fd_bits, &fmt->fine_delta, sizeof(fd_bits));
            if (fd_bits != 0u) return FTQ_ERROR_INVALID_ARG;
        }
        return FTQ_OK;
    }
    if ((fmt->flags & ~(FTQ_FLAG_ROT_BOTH_128 | FTQ_FLAG_VAR_RATE | FTQ_FLAG_CUSTOM_LUT | FTQ_FLAG_ROW_TILE)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    if ((fmt->flags & FTQ_FLAG_ROW_TILE) != 0u &&
        (fmt->flags & (FTQ_FLAG_ROT_OUT_128 | FTQ_FLAG_VAR_RATE)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;
    if (ftq_lut_byte_size(fmt->lut_kind) == 0u) return FTQ_ERROR_UNSUPPORTED;
    if (fmt->flags & FTQ_FLAG_CUSTOM_LUT) {
        if (fmt->lut_id != FTQ_LUT_ID_CUSTOM || fmt->lut_version != FTQ_LUT_VER_CUSTOM)
            return FTQ_ERROR_INVALID_ARG;
    } else {
        if (fmt->lut_id == FTQ_LUT_ID_CUSTOM || fmt->lut_version == 0u)
            return FTQ_ERROR_INVALID_ARG;
        if (!ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version))
            return FTQ_ERROR_UNSUPPORTED;
    }
    if (fmt->scale_kind != FTQ_SCALE_FP16 && fmt->scale_kind != FTQ_SCALE_FP32) return FTQ_ERROR_UNSUPPORTED;
    if (!(fmt->flags & FTQ_FLAG_VAR_RATE)) {
        if (fmt->rate_q3 < FTQ_RATE_Q3_MIN || fmt->rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_ERROR_BAD_RATE;
    }
    if (!std::isfinite(fmt->fine_delta) || fmt->fine_delta < 0.0f) return FTQ_ERROR_INVALID_ARG;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3,
                                    ftq_buffer_sizes *out_sizes) {
    if (!fmt) return FTQ_ERROR_INVALID_ARG;
    return ftq_internal::compute_section_sizes(*fmt, row_rates_q3, out_sizes);
}

} // extern "C"

static ftq_status validate_tensor_impl(const ftq_tensor *t, const int32_t *ids, uint32_t count, bool gather) {
    if (!t) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_format_validate(&t->fmt);
    if (st != FTQ_OK) return st;
    if (!t->payload || !t->scales) return FTQ_ERROR_INVALID_ARG;

    if ((t->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        if (t->lut != nullptr || t->signs_in != nullptr || t->signs_out != nullptr || t->row_meta != nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }
        ftq_buffer_sizes sz{};
        st = ftq_internal::compute_section_sizes(t->fmt, nullptr, &sz);
        if (st != FTQ_OK) return st;
        const uint64_t se = ftq_internal::scale_elem_bytes(t->fmt.scale_kind);
        if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
        if (se > 1u && (((uintptr_t)t->scales & (uintptr_t)(se - 1u)) != 0u)) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        if (t->payload_bytes < sz.payload_bytes || t->scales_bytes < sz.scales_bytes) {
            return FTQ_ERROR_CORRUPT;
        }
        return ftq_internal::pt_validate_scales(t->fmt, t->scales, sz.scales_bytes);
    }

    if (((uintptr_t)t->payload & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    const uint64_t se = ftq_internal::scale_elem_bytes(t->fmt.scale_kind);
    if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
    if (se > 1u && (((uintptr_t)t->scales & (uintptr_t)(se - 1u)) != 0u)) return FTQ_ERROR_BAD_ALIGNMENT;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    uint32_t tile_rows = row_tile ? pr : (pr / FTQ_TILE_DIM);
    uint32_t tiles_per_row = row_tile ? (pc / FTQ_ROW_TILE_COLS) : (pc / FTQ_TILE_DIM);

    uint64_t min_scales = 0u;
    if (!ftq_internal::safe_mul_u64((uint64_t)pr, se, &min_scales) || t->scales_bytes < min_scales) {
        return FTQ_ERROR_CORRUPT;
    }
    // Other layouts may consume neighbouring scales during inverse rotation.
    const bool selected = row_tile && gather;
#ifdef FTQ_TEST_COUNTERS
    ftq_test_add(FTQ_TEST_VALIDATE, selected ? 0 : 1);
#endif
    for (uint32_t i = 0; i < (selected ? count : pr); ++i) {
        const uint32_t r = selected ? static_cast<uint32_t>(ids[i]) : i;
        if (r >= pr) continue; // The gather applies the requested OOB policy.
#ifdef FTQ_TEST_COUNTERS
        ftq_test_add(FTQ_TEST_SCALES, 1);
#endif
        float sc = ftq_internal::load_row_scale(t, r);
        if (!std::isfinite(sc) || sc < 0.0f) return FTQ_ERROR_CORRUPT;
    }
    if ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) && !t->signs_in) return FTQ_ERROR_CORRUPT;
    if ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) && !t->signs_out) return FTQ_ERROR_CORRUPT;
    if (!t->lut) return FTQ_ERROR_INVALID_ARG;

    if (t->fmt.flags & FTQ_FLAG_CUSTOM_LUT) {
        if (ftq_internal::is_lut_e2m1(t->fmt.lut_kind)) {
            uint32_t M = ftq_internal::lut_entry_count(t->fmt.lut_kind);
            const uint8_t *p = static_cast<const uint8_t *>(t->lut);
            for (uint32_t i = 0; i < M; i++) {
                if ((p[i] & 0x88u) != 0u) return FTQ_ERROR_CORRUPT; /* Sign bits 3 & 7 must be zero in positive-quadrant E2M1 */
            }
        } else if (!ftq_internal::is_lut_int8(t->fmt.lut_kind)) {
            if (((uintptr_t)t->lut & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
            uint32_t M = ftq_internal::lut_entry_count(t->fmt.lut_kind);
            const uint8_t *raw = static_cast<const uint8_t *>(t->lut);
            for (uint32_t i = 0; i < 2u * M; i++) {
                float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(raw + 2u * i));
                if (!std::isfinite(v)) return FTQ_ERROR_CORRUPT;
            }
        } else {
            uint32_t M = ftq_internal::lut_entry_count(t->fmt.lut_kind);
            const int8_t *p = static_cast<const int8_t *>(t->lut);
            for (uint32_t i = 0; i < 2u * M; i++) {
                if (p[i] < 0) return FTQ_ERROR_CORRUPT; /* Positive-quadrant INT8 magnitudes must be in [0..127] */
            }
        }
    } else {
        const void *expected = ftq_builtin_lut_resolve(t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version);
        if (!expected) return FTQ_ERROR_UNSUPPORTED;
        size_t lb = ftq_lut_byte_size(t->fmt.lut_kind);
        if (!ftq_internal::is_lut_1byte_aligned(t->fmt.lut_kind) && (((uintptr_t)t->lut & 1u) != 0u))
            return FTQ_ERROR_BAD_ALIGNMENT;
        if (t->lut != expected && std::memcmp(t->lut, expected, lb) != 0)
            return FTQ_ERROR_CORRUPT;
    }

    if (t->fmt.flags & FTQ_FLAG_VAR_RATE) {
        if (!t->row_meta) return FTQ_ERROR_CORRUPT;
        if (((uintptr_t)t->row_meta & (alignof(ftq_row_meta) - 1u)) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        uint64_t expect_off = 0;
        for (uint32_t tr = 0; tr < tile_rows; tr++) {
            ftq_row_meta rm{};
            std::memcpy(&rm, reinterpret_cast<const uint8_t *>(t->row_meta) + (size_t)tr * sizeof(ftq_row_meta),
                        sizeof(ftq_row_meta));
            if (rm.reserved[0] != 0u || rm.reserved[1] != 0u) return FTQ_ERROR_CORRUPT;
            if (rm.rate_q3 < FTQ_RATE_Q3_MIN || rm.rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_ERROR_CORRUPT;
            if (!std::isfinite(rm.fine_delta) || rm.fine_delta < 0.0f) return FTQ_ERROR_CORRUPT;
            if (rm.byte_offset != expect_off) return FTQ_ERROR_CORRUPT;
            expect_off += (uint64_t)tiles_per_row * 4u * (uint64_t)rm.rate_q3;
        }
        if (t->payload_bytes < expect_off) return FTQ_ERROR_CORRUPT;
    } else {
        uint64_t tile_bytes = row_tile ? (2u * (uint64_t)t->fmt.rate_q3) : (4u * (uint64_t)t->fmt.rate_q3);
        uint64_t need = (uint64_t)tile_rows * (uint64_t)tiles_per_row * tile_bytes;
        if (t->payload_bytes < need) return FTQ_ERROR_CORRUPT;
    }
    return FTQ_OK;
}

ftq_status ftq_internal::validate_gather_tensor(const ftq_tensor *t, const int32_t *ids, uint32_t count) {
    if (count && !ids) return FTQ_ERROR_INVALID_ARG;
    return validate_tensor_impl(t, ids, count, true);
}

extern "C" {

FTQ_API ftq_status ftq_tensor_validate(const ftq_tensor *t) {
    return validate_tensor_impl(t, nullptr, 0, false);
}

static inline bool add_align16_u64(uint64_t &off, uint64_t len) {
    if (len > UINT64_MAX - off) return false;
    uint64_t end = off + len;
    if (end > UINT64_MAX - 15ull) return false;
    off = (end + 15ull) & ~15ull;
    return true;
}

static uint64_t exact_payload_bytes(const ftq_tensor *t) {
    if ((t->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        ftq_buffer_sizes sz{};
        if (ftq_internal::compute_section_sizes(t->fmt, nullptr, &sz) != FTQ_OK) return 0u;
        return sz.payload_bytes;
    }
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    uint32_t tile_rows = row_tile ? pr : (pr / FTQ_TILE_DIM);
    uint32_t tiles_per_row = row_tile ? (pc / FTQ_ROW_TILE_COLS) : (pc / FTQ_TILE_DIM);
    if (t->fmt.flags & FTQ_FLAG_VAR_RATE) {
        uint64_t total = 0;
        for (uint32_t tr = 0; tr < tile_rows; tr++)
            total += (uint64_t)tiles_per_row * 4u * (uint64_t)t->row_meta[tr].rate_q3;
        return total;
    }
    uint64_t tile_bytes = row_tile ? (2u * (uint64_t)t->fmt.rate_q3) : (4u * (uint64_t)t->fmt.rate_q3);
    return (uint64_t)tile_rows * (uint64_t)tiles_per_row * tile_bytes;
}

static uint64_t exact_scales_bytes(const ftq_tensor *t) {
    if ((t->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        ftq_buffer_sizes sz{};
        if (ftq_internal::compute_section_sizes(t->fmt, nullptr, &sz) != FTQ_OK) return 0u;
        return sz.scales_bytes;
    }
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    return (uint64_t)pr * ftq_internal::scale_elem_bytes(t->fmt.scale_kind);
}

FTQ_API ftq_status ftq_blob_size(const ftq_tensor *t, uint64_t *out_bytes) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!out_bytes) return FTQ_ERROR_INVALID_ARG;
    if ((t->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        ftq_buffer_sizes sz{};
        st = ftq_internal::compute_section_sizes(t->fmt, nullptr, &sz);
        if (st != FTQ_OK) return st;
        uint64_t off = 64u;
        if (!add_align16_u64(off, sz.payload_bytes)) return FTQ_ERROR_BAD_SHAPE;
        if (!add_align16_u64(off, sz.scales_bytes)) return FTQ_ERROR_BAD_SHAPE;
        if (off > (uint64_t)SIZE_MAX) return FTQ_ERROR_BAD_SHAPE;
        *out_bytes = off;
        return FTQ_OK;
    }
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint64_t pb = exact_payload_bytes(t);
    uint64_t sb = exact_scales_bytes(t);
    uint64_t off = 64u;
    if (!add_align16_u64(off, pb)) return FTQ_ERROR_BAD_SHAPE;
    if (!add_align16_u64(off, sb)) return FTQ_ERROR_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_FLAG_CUSTOM_LUT) && !add_align16_u64(off, ftq_lut_byte_size(t->fmt.lut_kind)))
        return FTQ_ERROR_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) && !add_align16_u64(off, pc / 8u)) return FTQ_ERROR_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) && !add_align16_u64(off, pr / 8u)) return FTQ_ERROR_BAD_SHAPE;
    if ((t->fmt.flags & FTQ_FLAG_VAR_RATE) && !add_align16_u64(off, (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta)))
        return FTQ_ERROR_BAD_SHAPE;
    *out_bytes = off;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_blob_write(const ftq_tensor *t, uint8_t *dst, uint64_t dst_cap, uint64_t *out_bytes) {
    uint64_t need = 0;
    ftq_status st = ftq_blob_size(t, &need);
    if (st != FTQ_OK) return st;
    if (!dst || dst_cap < need) return FTQ_ERROR_BUFFER_TOO_SMALL;

    if ((t->fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        ftq_buffer_sizes sz{};
        st = ftq_internal::compute_section_sizes(t->fmt, nullptr, &sz);
        if (st != FTQ_OK) return st;
        if (ftq_internal::ranges_overlap(dst, need, t->payload, sz.payload_bytes) ||
            ftq_internal::ranges_overlap(dst, need, t->scales, sz.scales_bytes)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        std::memset(dst, 0, (size_t)need);
        ftq_internal::store_le32(dst + 0, FTQ_MAGIC_U32);
        ftq_internal::store_le32(dst + 4, FTQ_FORMAT_VERSION);
        serialize_format_le(t->fmt, dst + 8);
        ftq_internal::store_le64(dst + 40, sz.payload_bytes);
        ftq_internal::store_le64(dst + 48, sz.scales_bytes);
        ftq_internal::store_le32(dst + 56, 0u);
        ftq_internal::store_le32(dst + 60, 0u);
        uint64_t off = 64u;
        std::memcpy(dst + off, t->payload, (size_t)sz.payload_bytes);
        add_align16_u64(off, sz.payload_bytes);
        std::memcpy(dst + off, t->scales, (size_t)sz.scales_bytes);
        uint32_t crc = ftq_internal::crc32_update(0u, dst, (size_t)need);
        ftq_internal::store_le32(dst + 56, crc);
        if (out_bytes) *out_bytes = need;
        return FTQ_OK;
    }

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint64_t pb = exact_payload_bytes(t);
    uint64_t sb = exact_scales_bytes(t);
    const bool has_custom_lut = (t->fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
    size_t lb = has_custom_lut ? ftq_lut_byte_size(t->fmt.lut_kind) : 0u;
    uint64_t sin_b  = (t->fmt.flags & FTQ_FLAG_ROT_IN_128)  ? (pc / 8u) : 0u;
    uint64_t sout_b = (t->fmt.flags & FTQ_FLAG_ROT_OUT_128) ? (pr / 8u) : 0u;
    uint64_t rm_b   = (t->fmt.flags & FTQ_FLAG_VAR_RATE)    ? (uint64_t)(pr / FTQ_TILE_DIM) * sizeof(ftq_row_meta) : 0u;

    /* Reject destination aliasing with any source segment before zeroing dst */
    if (ftq_internal::ranges_overlap(dst, need, t->payload, pb) ||
        ftq_internal::ranges_overlap(dst, need, t->scales, sb) ||
        (lb && ftq_internal::ranges_overlap(dst, need, t->lut, lb)) ||
        (sin_b && ftq_internal::ranges_overlap(dst, need, t->signs_in, sin_b)) ||
        (sout_b && ftq_internal::ranges_overlap(dst, need, t->signs_out, sout_b)) ||
        (rm_b && ftq_internal::ranges_overlap(dst, need, t->row_meta, rm_b))) {
        return FTQ_ERROR_INVALID_ARG;
    }

    std::memset(dst, 0, (size_t)need);

    /* Explicit little-endian 64-byte header (CRC at offset 56 zeroed while computing CRC) */
    ftq_internal::store_le32(dst + 0, FTQ_MAGIC_U32);
    ftq_internal::store_le32(dst + 4, FTQ_FORMAT_VERSION);
    serialize_format_le(t->fmt, dst + 8);
    ftq_internal::store_le64(dst + 40, pb);
    ftq_internal::store_le64(dst + 48, sb);
    ftq_internal::store_le32(dst + 56, 0u);
    ftq_internal::store_le32(dst + 60, has_custom_lut ? 1u : 0u);

    uint64_t off = 64u;
    std::memcpy(dst + off, t->payload, (size_t)pb);
    add_align16_u64(off, pb);
    std::memcpy(dst + off, t->scales, (size_t)sb);
    add_align16_u64(off, sb);
    if (lb) {
        std::memcpy(dst + off, t->lut, lb);
        add_align16_u64(off, lb);
    }
    if (sin_b) {
        std::memcpy(dst + off, t->signs_in, (size_t)sin_b);
        add_align16_u64(off, sin_b);
    }
    if (sout_b) {
        std::memcpy(dst + off, t->signs_out, (size_t)sout_b);
        add_align16_u64(off, sout_b);
    }
    if (rm_b) {
        std::memcpy(dst + off, t->row_meta, (size_t)rm_b);
        add_align16_u64(off, rm_b);
    }

    /* Full-blob CRC32 covering header [0..56) + zeroed CRC [56..60) + [60..need) */
    uint32_t crc = ftq_internal::crc32_update(0u, dst, (size_t)need);
    ftq_internal::store_le32(dst + 56, crc);

    if (out_bytes) *out_bytes = need;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_tensor_from_sections(const ftq_format *fmt,
                                            const ftq_section_spans *spans,
                                            ftq_tensor *out) {
    if (!fmt || !spans || !out) return FTQ_ERROR_INVALID_ARG;
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;

    if ((fmt->flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        if (!spans->payload || !spans->scales) return FTQ_ERROR_INVALID_ARG;
        if (spans->lut != nullptr || spans->lut_bytes != 0u ||
            spans->signs_in != nullptr || spans->signs_in_bytes != 0u ||
            spans->signs_out != nullptr || spans->signs_out_bytes != 0u ||
            spans->row_meta != nullptr || spans->row_meta_bytes != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
        ftq_buffer_sizes sz{};
        st = ftq_internal::compute_section_sizes(*fmt, nullptr, &sz);
        if (st != FTQ_OK) return st;
        if (spans->payload_bytes != sz.payload_bytes || spans->scales_bytes != sz.scales_bytes) {
            return FTQ_ERROR_CORRUPT;
        }
        std::memset(out, 0, sizeof(*out));
        out->fmt = *fmt;
        out->payload = static_cast<const uint8_t *>(spans->payload);
        out->payload_bytes = spans->payload_bytes;
        out->scales = spans->scales;
        out->scales_bytes = spans->scales_bytes;
        st = ftq_tensor_validate(out);
        if (st != FTQ_OK) {
            std::memset(out, 0, sizeof(*out));
            return st;
        }
        return FTQ_OK;
    }

    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    uint32_t tile_rows = pr / FTQ_TILE_DIM;
    const uint64_t se = ftq_internal::scale_elem_bytes(fmt->scale_kind);
    if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
    uint64_t need_scales = 0u;
    if (!ftq_internal::safe_mul_u64((uint64_t)pr, se, &need_scales)) return FTQ_ERROR_BAD_SHAPE;
    if (!spans->payload || !spans->scales) return FTQ_ERROR_INVALID_ARG;
    if (spans->scales_bytes != need_scales) return FTQ_ERROR_CORRUPT;

    std::memset(out, 0, sizeof(*out));
    out->fmt = *fmt;
    out->payload = static_cast<const uint8_t *>(spans->payload);
    out->payload_bytes = spans->payload_bytes;
    out->scales = spans->scales;
    out->scales_bytes = spans->scales_bytes;

    if (fmt->flags & FTQ_FLAG_CUSTOM_LUT) {
        size_t lb = ftq_lut_byte_size(fmt->lut_kind);
        if (!spans->lut || spans->lut_bytes != lb) return FTQ_ERROR_CORRUPT;
        out->lut = spans->lut;
    } else {
        const void *builtin = ftq_builtin_lut_resolve(fmt->lut_kind, fmt->lut_id, fmt->lut_version);
        if (!builtin) return FTQ_ERROR_UNSUPPORTED;
        if (spans->lut || spans->lut_bytes != 0u) {
            size_t lb = ftq_lut_byte_size(fmt->lut_kind);
            if (!spans->lut || spans->lut_bytes != lb) return FTQ_ERROR_CORRUPT;
            out->lut = spans->lut;
        } else {
            out->lut = builtin;
        }
    }

    if (fmt->flags & FTQ_FLAG_ROT_IN_128) {
        if (!spans->signs_in || spans->signs_in_bytes != (uint64_t)(pc / 8u)) return FTQ_ERROR_CORRUPT;
        out->signs_in = static_cast<const uint8_t *>(spans->signs_in);
    } else if (spans->signs_in || spans->signs_in_bytes != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (fmt->flags & FTQ_FLAG_ROT_OUT_128) {
        if (!spans->signs_out || spans->signs_out_bytes != (uint64_t)(pr / 8u)) return FTQ_ERROR_CORRUPT;
        out->signs_out = static_cast<const uint8_t *>(spans->signs_out);
    } else if (spans->signs_out || spans->signs_out_bytes != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (fmt->flags & FTQ_FLAG_VAR_RATE) {
        uint64_t need_rm = (uint64_t)tile_rows * sizeof(ftq_row_meta);
        if (!spans->row_meta || spans->row_meta_bytes != need_rm) return FTQ_ERROR_CORRUPT;
        out->row_meta = static_cast<const ftq_row_meta *>(spans->row_meta);
    } else if (spans->row_meta || spans->row_meta_bytes != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }

    st = ftq_tensor_validate(out);
    if (st != FTQ_OK) {
        std::memset(out, 0, sizeof(*out));
        return st;
    }
    if (out->payload_bytes != exact_payload_bytes(out)) {
        std::memset(out, 0, sizeof(*out));
        return FTQ_ERROR_CORRUPT;
    }
    return FTQ_OK;
}

FTQ_API ftq_status ftq_blob_parse_header(const uint8_t hdr64[64], uint64_t blob_bytes,
                                         ftq_blob_layout *out) {
    if (!hdr64 || !out || blob_bytes < 64u) return FTQ_ERROR_CORRUPT;
    ftq_status st = ftq_internal::parse_blob_header_bounded(hdr64, blob_bytes, out, true);
    if (st != FTQ_OK) return st;
    if (out->blob_bytes != blob_bytes) return FTQ_ERROR_CORRUPT;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_blob_parse_header_bounded(const void *hdr64, uint64_t max_bytes,
                                                 ftq_blob_layout *out) {
    if (!hdr64 || !out) return FTQ_ERROR_INVALID_ARG;
    if (max_bytes < 64u) return FTQ_ERROR_BUFFER_TOO_SMALL;
    return ftq_internal::parse_blob_header_bounded(static_cast<const uint8_t *>(hdr64), max_bytes, out, true);
}

FTQ_API ftq_status ftq_blob_read(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out) {
    if (!blob || !out || blob_bytes < 64u) return FTQ_ERROR_CORRUPT;
    if (((uintptr_t)blob & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    ftq_blob_layout lay{};
    ftq_status st = ftq_blob_parse_header(blob, blob_bytes, &lay);
    if (st != FTQ_OK) return st;

    /* Verify full-blob CRC32 covering header [0..56) + zeroed [56..60) + [60..blob_bytes) */
    static const uint8_t zero4[4] = {0, 0, 0, 0};
    uint32_t actual_crc = ftq_internal::crc32_update(0u, blob, 56u);
    actual_crc = ftq_internal::crc32_update(actual_crc, zero4, 4u);
    actual_crc = ftq_internal::crc32_update(actual_crc, blob + 60u, (size_t)(blob_bytes - 60u));
    if (lay.crc32 != actual_crc) return FTQ_ERROR_CORRUPT;

    if ((lay.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        ftq_section_spans sp{};
        sp.payload = blob + lay.payload_offset;
        sp.payload_bytes = lay.payload_bytes;
        sp.scales = blob + lay.scales_offset;
        sp.scales_bytes = lay.scales_bytes;
        st = ftq_tensor_from_sections(&lay.fmt, &sp, out);
        if (st != FTQ_OK) return st;
        if (lay.fmt.lut_kind == FTQ_PT_E4M3_FP8) {
            st = ftq_internal::pt_validate_fp8_payload_nan(lay.fmt, out->payload, out->payload_bytes);
            if (st != FTQ_OK) {
                std::memset(out, 0, sizeof(*out));
                return st;
            }
        }
        return FTQ_OK;
    }

    ftq_section_spans sp{};
    sp.payload = blob + lay.payload_offset;
    sp.payload_bytes = lay.payload_bytes;
    sp.scales = blob + lay.scales_offset;
    sp.scales_bytes = lay.scales_bytes;
    if (lay.lut_bytes) {
        sp.lut = blob + lay.lut_offset;
        sp.lut_bytes = lay.lut_bytes;
    }
    if (lay.signs_in_bytes) {
        sp.signs_in = blob + lay.signs_in_offset;
        sp.signs_in_bytes = lay.signs_in_bytes;
    }
    if (lay.signs_out_bytes) {
        sp.signs_out = blob + lay.signs_out_offset;
        sp.signs_out_bytes = lay.signs_out_bytes;
    }
    if (lay.row_meta_bytes) {
        sp.row_meta = blob + lay.row_meta_offset;
        sp.row_meta_bytes = lay.row_meta_bytes;
    }
    return ftq_tensor_from_sections(&lay.fmt, &sp, out);
}

FTQ_API ftq_status ftq_blob_read_nocrc(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out) {
    if (!out) return FTQ_ERROR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    if (!blob || blob_bytes < 64u) return FTQ_ERROR_CORRUPT;
    if (((uintptr_t)blob & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    ftq_blob_layout lay{};
    ftq_status st = ftq_blob_parse_header(blob, blob_bytes, &lay);
    if (st != FTQ_OK) return st;

    if ((lay.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        const uint64_t se = ftq_internal::scale_elem_bytes(lay.fmt.scale_kind);
        if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
        const void *scales_ptr = blob + lay.scales_offset;
        if (se > 1u && (((uintptr_t)scales_ptr & (uintptr_t)(se - 1u)) != 0u)) {
            return FTQ_ERROR_BAD_ALIGNMENT;
        }
        /* Nocrc path runs O(scales) validation only (skips O(R*C) FP8 NaN payload scan). */
        st = ftq_internal::pt_validate_scales(lay.fmt, scales_ptr, lay.scales_bytes);
        if (st != FTQ_OK) return st;
        out->fmt = lay.fmt;
        out->payload = blob + lay.payload_offset;
        out->payload_bytes = lay.payload_bytes;
        out->scales = scales_ptr;
        out->scales_bytes = lay.scales_bytes;
        out->lut = nullptr;
        out->signs_in = nullptr;
        out->signs_out = nullptr;
        out->row_meta = nullptr;
        return FTQ_OK;
    }

    const void *lut_ptr = nullptr;
    if (lay.fmt.flags & FTQ_FLAG_CUSTOM_LUT) {
        size_t lb = ftq_lut_byte_size(lay.fmt.lut_kind);
        if (lay.lut_bytes != lb) return FTQ_ERROR_CORRUPT;
        lut_ptr = blob + lay.lut_offset;
        if (ftq_internal::is_lut_e2m1(lay.fmt.lut_kind)) {
            uint32_t M = ftq_internal::lut_entry_count(lay.fmt.lut_kind);
            const uint8_t *p = static_cast<const uint8_t *>(lut_ptr);
            for (uint32_t i = 0u; i < M; ++i) {
                if ((p[i] & 0x88u) != 0u) return FTQ_ERROR_CORRUPT;
            }
        } else if (!ftq_internal::is_lut_int8(lay.fmt.lut_kind)) {
            if (((uintptr_t)lut_ptr & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
            uint32_t M = ftq_internal::lut_entry_count(lay.fmt.lut_kind);
            const uint8_t *raw = static_cast<const uint8_t *>(lut_ptr);
            for (uint32_t i = 0u; i < 2u * M; ++i) {
                float v = ftq_internal::fp16_to_fp32(ftq_internal::load_le16(raw + 2u * i));
                if (!std::isfinite(v)) return FTQ_ERROR_CORRUPT;
            }
        } else {
            uint32_t M = ftq_internal::lut_entry_count(lay.fmt.lut_kind);
            const int8_t *p = static_cast<const int8_t *>(lut_ptr);
            for (uint32_t i = 0u; i < 2u * M; ++i) {
                if (p[i] < 0) return FTQ_ERROR_CORRUPT;
            }
        }
    } else {
        lut_ptr = ftq_builtin_lut_resolve(lay.fmt.lut_kind, lay.fmt.lut_id, lay.fmt.lut_version);
        if (!lut_ptr) return FTQ_ERROR_UNSUPPORTED;
    }

    const ftq_row_meta *rm_ptr = nullptr;
    if (lay.fmt.flags & FTQ_FLAG_VAR_RATE) {
        uint32_t pr = ftq_internal::padded_rows_for(lay.fmt);
        uint32_t pc = ftq_internal::padded_cols_for(lay.fmt);
        uint32_t tile_rows = pr / FTQ_TILE_DIM;
        uint32_t tiles_per_row = pc / FTQ_TILE_DIM;
        uint64_t need_rm = (uint64_t)tile_rows * sizeof(ftq_row_meta);
        if (lay.row_meta_bytes != need_rm) return FTQ_ERROR_CORRUPT;
        rm_ptr = reinterpret_cast<const ftq_row_meta *>(blob + lay.row_meta_offset);
        if (((uintptr_t)rm_ptr & (alignof(ftq_row_meta) - 1u)) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        uint64_t expect_off = 0u;
        for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
            ftq_row_meta rm{};
            std::memcpy(&rm, reinterpret_cast<const uint8_t *>(rm_ptr) + (size_t)tr * sizeof(ftq_row_meta),
                        sizeof(ftq_row_meta));
            if (rm.reserved[0] != 0u || rm.reserved[1] != 0u) return FTQ_ERROR_CORRUPT;
            if (rm.rate_q3 < FTQ_RATE_Q3_MIN || rm.rate_q3 > FTQ_RATE_Q3_MAX) return FTQ_ERROR_CORRUPT;
            if (!std::isfinite(rm.fine_delta) || rm.fine_delta < 0.0f) return FTQ_ERROR_CORRUPT;
            if (rm.byte_offset != expect_off) return FTQ_ERROR_CORRUPT;
            expect_off += (uint64_t)tiles_per_row * 4u * (uint64_t)rm.rate_q3;
        }
        if (lay.payload_bytes != expect_off) return FTQ_ERROR_CORRUPT;
    }

    out->fmt = lay.fmt;
    out->payload = blob + lay.payload_offset;
    out->payload_bytes = lay.payload_bytes;
    out->scales = blob + lay.scales_offset;
    out->scales_bytes = lay.scales_bytes;
    out->lut = lut_ptr;
    out->signs_in = lay.signs_in_bytes ? (blob + lay.signs_in_offset) : nullptr;
    out->signs_out = lay.signs_out_bytes ? (blob + lay.signs_out_offset) : nullptr;
    out->row_meta = rm_ptr;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_moe_class_desc_from_header(const uint8_t hdr64[64], ftq_moe_class_desc *out_desc) {
    if (!hdr64 || !out_desc) return FTQ_ERROR_INVALID_ARG;
    ftq_blob_layout lay{};
    ftq_status st = ftq_blob_parse_header_bounded(hdr64, UINT64_MAX, &lay);
    if (st != FTQ_OK) return st;
    ftq_moe_class_desc_init(out_desc);
    out_desc->rows = lay.fmt.rows;
    out_desc->cols = lay.fmt.cols;
    out_desc->flags = lay.fmt.flags;
    out_desc->rate_q3 = lay.fmt.rate_q3;
    out_desc->lut_kind = lay.fmt.lut_kind;
    out_desc->scale_kind = lay.fmt.scale_kind;
    out_desc->lut_id = lay.fmt.lut_id;
    out_desc->lut_version = lay.fmt.lut_version;
    return FTQ_OK;
}

} // extern "C"

namespace ftq_internal {

ftq_status blob_view_nocrc_noscan(const uint8_t *blob, uint64_t blob_bytes, ftq_tensor *out) {
    if (!out) return FTQ_ERROR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    if (!blob || blob_bytes < FTQ1_WIRE_HEADER_SIZE) return FTQ_ERROR_CORRUPT;
    if (((uintptr_t)blob & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

    ftq_blob_layout lay{};
    ftq_status st = parse_blob_header_bounded(blob, blob_bytes, &lay, true);
    if (st != FTQ_OK) return st;
    if (lay.blob_bytes != blob_bytes) return FTQ_ERROR_CORRUPT;

    const uint64_t se = scale_elem_bytes(lay.fmt.scale_kind);
    if (se == 0u) return FTQ_ERROR_UNSUPPORTED;
    const void *scales_ptr = blob + lay.scales_offset;
    if (se > 1u && (((uintptr_t)scales_ptr & (uintptr_t)(se - 1u)) != 0u)) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    if ((lay.fmt.flags & FTQ_FLAG_PASSTHROUGH) != 0u) {
        out->fmt = lay.fmt;
        out->payload = blob + lay.payload_offset;
        out->payload_bytes = lay.payload_bytes;
        out->scales = scales_ptr;
        out->scales_bytes = lay.scales_bytes;
        out->lut = nullptr;
        out->signs_in = nullptr;
        out->signs_out = nullptr;
        out->row_meta = nullptr;
        return FTQ_OK;
    }

    return ftq_blob_read_nocrc(blob, blob_bytes, out);
}

} // namespace ftq_internal

namespace {

static inline ftq_status validate_reader(const ftq_reader *r) {
    if (!r) return FTQ_ERROR_INVALID_ARG;
    if (r->struct_size != sizeof(ftq_reader)) return FTQ_ERROR_ABI_MISMATCH;
    if (r->reserved != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (!r->base && !r->read_at) return FTQ_ERROR_INVALID_ARG;
    return FTQ_OK;
}

static inline ftq_status reader_read_exact(const ftq_reader *r, uint64_t off, void *dst, uint64_t len) {
    if (off > r->byte_len || len > r->byte_len - off) return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (len == 0u) return FTQ_OK;
    if (r->base) {
        std::memcpy(dst, r->base + off, (size_t)len);
        return FTQ_OK;
    }
    return r->read_at(r->read_ctx, off, dst, len);
}

static inline ftq_status verify_blob_crc_reader(const ftq_reader *r, uint64_t base_off,
                                                const uint8_t hdr64[64], const ftq_blob_layout &lay) {
    if (lay.blob_bytes < 64u) return FTQ_ERROR_CORRUPT;
    static const uint8_t zero4[4] = { 0u, 0u, 0u, 0u };
    uint32_t actual = ftq_internal::crc32_update(0u, hdr64, 56u);
    actual = ftq_internal::crc32_update(actual, zero4, 4u);
    actual = ftq_internal::crc32_update(actual, hdr64 + 60u, 4u);
    if (r->base) {
        if (base_off > r->byte_len || lay.blob_bytes > r->byte_len - base_off) return FTQ_ERROR_BUFFER_TOO_SMALL;
        actual = ftq_internal::crc32_update(actual, r->base + base_off + 64u, (size_t)(lay.blob_bytes - 64u));
    } else {
        uint8_t chunk[16384];
        uint64_t pos = 64u;
        while (pos < lay.blob_bytes) {
            uint64_t n = lay.blob_bytes - pos;
            if (n > sizeof(chunk)) n = sizeof(chunk);
            ftq_status st = reader_read_exact(r, base_off + pos, chunk, n);
            if (st != FTQ_OK) return st;
            actual = ftq_internal::crc32_update(actual, chunk, (size_t)n);
            pos += n;
        }
    }
    return (actual == lay.crc32) ? FTQ_OK : FTQ_ERROR_CORRUPT;
}

static inline void class_from_format(const ftq_format &fmt, ftq_moe_class_desc &out_cls) {
    ftq_moe_class_desc_init(&out_cls);
    out_cls.rows = fmt.rows;
    out_cls.cols = fmt.cols;
    out_cls.flags = fmt.flags;
    out_cls.rate_q3 = fmt.rate_q3;
    out_cls.lut_kind = fmt.lut_kind;
    out_cls.scale_kind = fmt.scale_kind;
    out_cls.lut_id = fmt.lut_id;
    out_cls.lut_version = fmt.lut_version;
}

} // namespace

extern "C" {

FTQ_API ftq_status ftq_inspect_blob(
    const ftq_reader *reader, uint64_t base_offset, uint32_t inspect_flags,
    ftq_blob_layout *out_layout, uint8_t out_hdr64[64]) {
    ftq_status st = validate_reader(reader);
    if (st != FTQ_OK) return st;
    if (!out_layout) return FTQ_ERROR_INVALID_ARG;
    if ((inspect_flags & ~FTQ_INSPECT_VERIFY_CRC) != 0u) return FTQ_ERROR_UNSUPPORTED;

    uint8_t hdr[64];
    st = reader_read_exact(reader, base_offset, hdr, 64u);
    if (st != FTQ_OK) return st;

    const uint64_t avail = reader->byte_len - base_offset;
    ftq_blob_layout lay{};
    st = ftq_blob_parse_header_bounded(hdr, avail, &lay);
    if (st != FTQ_OK) return st;

    if (inspect_flags & FTQ_INSPECT_VERIFY_CRC) {
        st = verify_blob_crc_reader(reader, base_offset, hdr, lay);
        if (st != FTQ_OK) return st;
    }

    *out_layout = lay;
    if (out_hdr64) std::memcpy(out_hdr64, hdr, 64u);
    return FTQ_OK;
}

FTQ_API ftq_status ftq_inspect_span(
    const ftq_reader *reader, uint64_t base_offset,
    uint32_t n_matrices, uint32_t expected_rows, uint32_t expected_cols,
    uint64_t fixed_stride_bytes, uint32_t inspect_flags,
    ftq_span_info *out_info,
    uint64_t *out_offsets, uint64_t offsets_cap_bytes,
    uint8_t *out_hdrs64, uint64_t hdrs_cap_bytes) {
    ftq_status st = validate_reader(reader);
    if (st != FTQ_OK) return st;
    if (!out_info || n_matrices == 0u) return FTQ_ERROR_INVALID_ARG;
    if (out_info->struct_size < sizeof(ftq_span_info) || out_info->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    const uint32_t known_flags = FTQ_INSPECT_VERIFY_CRC | FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE |
                                 FTQ_INSPECT_REQUIRE_UNIFORM_CLASS;
    if ((inspect_flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (base_offset > reader->byte_len) return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (fixed_stride_bytes != 0u) {
        if (fixed_stride_bytes < 64u || (fixed_stride_bytes & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    }
    uint64_t need_off_bytes = 0u;
    if (!ftq_internal::safe_mul_u64((uint64_t)n_matrices + 1u, sizeof(uint64_t), &need_off_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (out_offsets && offsets_cap_bytes < need_off_bytes) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    if (out_hdrs64) {
        uint64_t need_hdr_bytes = 0u;
        if (!ftq_internal::safe_mul_u64((uint64_t)n_matrices, 64u, &need_hdr_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (hdrs_cap_bytes < need_hdr_bytes) return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    auto clear_outputs_on_err = [&]() {
        if (out_offsets && offsets_cap_bytes >= need_off_bytes) {
            std::memset(out_offsets, 0, (size_t)need_off_bytes);
        }
        if (out_hdrs64) {
            std::memset(out_hdrs64, 0, (size_t)((uint64_t)n_matrices * 64u));
        }
    };

    uint64_t cur_rel = 0u;
    uint32_t common_rows = 0u, common_cols = 0u;
    uint64_t first_blob_bytes = 0u;
    bool uniform_stride = true;
    bool uniform_class = true;
    ftq_moe_class_desc first_cls{};
    ftq_moe_class_desc_init(&first_cls);

    if (out_offsets) out_offsets[0] = 0u;

    for (uint32_t i = 0u; i < n_matrices; ++i) {
        uint64_t abs_off = 0u;
        if (!ftq_internal::safe_add_u64(base_offset, cur_rel, &abs_off) || abs_off > reader->byte_len) {
            clear_outputs_on_err();
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        const uint64_t rem = reader->byte_len - abs_off;
        const uint64_t max_b = (fixed_stride_bytes != 0u && fixed_stride_bytes < rem) ? fixed_stride_bytes : rem;

        uint8_t hdr[64];
        st = reader_read_exact(reader, abs_off, hdr, 64u);
        if (st != FTQ_OK) { clear_outputs_on_err(); return st; }

        ftq_blob_layout lay{};
        st = ftq_blob_parse_header_bounded(hdr, max_b, &lay);
        if (st != FTQ_OK) { clear_outputs_on_err(); return st; }

        if (inspect_flags & FTQ_INSPECT_VERIFY_CRC) {
            st = verify_blob_crc_reader(reader, abs_off, hdr, lay);
            if (st != FTQ_OK) { clear_outputs_on_err(); return st; }
        }
        if ((expected_rows != 0u && lay.fmt.rows != expected_rows) ||
            (expected_cols != 0u && lay.fmt.cols != expected_cols)) {
            clear_outputs_on_err();
            return FTQ_ERROR_BAD_SHAPE;
        }

        ftq_moe_class_desc cls{};
        class_from_format(lay.fmt, cls);

        if (i == 0u) {
            common_rows = lay.fmt.rows;
            common_cols = lay.fmt.cols;
            first_blob_bytes = lay.blob_bytes;
            first_cls = cls;
        } else {
            if (lay.fmt.rows != common_rows || lay.fmt.cols != common_cols) {
                clear_outputs_on_err();
                return FTQ_ERROR_BAD_SHAPE;
            }
            if (lay.blob_bytes != first_blob_bytes) uniform_stride = false;
            if (!ftq_moe_class_equal(&cls, &first_cls)) uniform_class = false;
        }

        if ((inspect_flags & FTQ_INSPECT_REQUIRE_UNIFORM_STRIDE) && !uniform_stride) {
            clear_outputs_on_err();
            return FTQ_ERROR_BAD_SHAPE;
        }
        if ((inspect_flags & FTQ_INSPECT_REQUIRE_UNIFORM_CLASS) && !uniform_class) {
            clear_outputs_on_err();
            return FTQ_ERROR_CLASS_MISMATCH;
        }

        if (out_hdrs64) std::memcpy(out_hdrs64 + (size_t)i * 64u, hdr, 64u);

        const uint64_t step = (fixed_stride_bytes != 0u) ? fixed_stride_bytes : lay.blob_bytes;
        if (fixed_stride_bytes != 0u && step > rem) {
            clear_outputs_on_err();
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (!ftq_internal::safe_add_u64(cur_rel, step, &cur_rel)) {
            clear_outputs_on_err();
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (out_offsets) out_offsets[i + 1u] = cur_rel;
    }

    const uint32_t saved_sz = out_info->struct_size;
    std::memset(out_info, 0, saved_sz);
    out_info->struct_size = saved_sz;
    out_info->n_matrices = n_matrices;
    out_info->rows = common_rows;
    out_info->cols = common_cols;
    out_info->is_uniform_stride = (fixed_stride_bytes != 0u || uniform_stride) ? 1u : 0u;
    out_info->is_uniform_class = uniform_class ? 1u : 0u;
    out_info->uniform_stride = (fixed_stride_bytes != 0u) ? fixed_stride_bytes : (uniform_stride ? first_blob_bytes : 0u);
    out_info->total_bytes = cur_rel;
    out_info->common_class = first_cls;
    return FTQ_OK;
}

FTQ_API ftq_status ftq_inspect_bundle(
    const ftq_reader *reader, uint64_t base_offset,
    uint32_t n_parts, const ftq_part_shape *expected_shapes,
    uint32_t require_same_class_mask, uint32_t inspect_flags,
    ftq_bundle_info *out_info,
    uint8_t *out_hdrs64, uint64_t hdrs_cap) {
    ftq_status st = validate_reader(reader);
    if (st != FTQ_OK) return st;
    if (!out_info || n_parts == 0u || n_parts > FTQ_MAX_BUNDLE_PARTS) return FTQ_ERROR_INVALID_ARG;
    if (out_info->struct_size < sizeof(ftq_bundle_info) || out_info->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if ((inspect_flags & ~FTQ_INSPECT_VERIFY_CRC) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (base_offset > reader->byte_len) return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (out_hdrs64 && hdrs_cap < (uint64_t)n_parts * 64u) return FTQ_ERROR_BUFFER_TOO_SMALL;

    ftq_bundle_info tmp{};
    tmp.struct_size = out_info->struct_size;
    tmp.n_parts = n_parts;

    uint64_t cur_rel = 0u;
    int ref_same_idx = -1;
    uint32_t ref_mask_bit = 1u;
    for (uint32_t p = 0u; p < n_parts; ++p, ref_mask_bit <<= 1u) {
        uint64_t abs_off = 0u;
        if (!ftq_internal::safe_add_u64(base_offset, cur_rel, &abs_off) || abs_off > reader->byte_len) {
            if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        uint8_t hdr[64];
        st = reader_read_exact(reader, abs_off, hdr, 64u);
        if (st != FTQ_OK) {
            if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
            return st;
        }
        ftq_blob_layout lay{};
        st = ftq_blob_parse_header_bounded(hdr, reader->byte_len - abs_off, &lay);
        if (st != FTQ_OK) {
            if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
            return st;
        }
        if (inspect_flags & FTQ_INSPECT_VERIFY_CRC) {
            st = verify_blob_crc_reader(reader, abs_off, hdr, lay);
            if (st != FTQ_OK) {
                if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
                return st;
            }
        }
        if (expected_shapes) {
            if ((expected_shapes[p].rows != 0u && lay.fmt.rows != expected_shapes[p].rows) ||
                (expected_shapes[p].cols != 0u && lay.fmt.cols != expected_shapes[p].cols)) {
                if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
                return FTQ_ERROR_BAD_SHAPE;
            }
        }

        tmp.part_offsets[p] = cur_rel;
        tmp.part_layouts[p] = lay;
        class_from_format(lay.fmt, tmp.part_classes[p]);

        if (ftq_moe_class_equal(&tmp.part_classes[p], &tmp.part_classes[0])) {
            tmp.uniform_class_mask |= (1u << p);
        }
        if (require_same_class_mask & ref_mask_bit) {
            if (ref_same_idx < 0) {
                ref_same_idx = (int)p;
            } else if (!ftq_moe_class_equal(&tmp.part_classes[p], &tmp.part_classes[ref_same_idx])) {
                if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
                return FTQ_ERROR_CLASS_MISMATCH;
            }
        }

        if (out_hdrs64) std::memcpy(out_hdrs64 + (size_t)p * 64u, hdr, 64u);
        if (!ftq_internal::safe_add_u64(cur_rel, lay.blob_bytes, &cur_rel)) {
            if (out_hdrs64) std::memset(out_hdrs64, 0, (size_t)n_parts * 64u);
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    tmp.total_bytes = cur_rel;
    const uint32_t saved_sz = out_info->struct_size;
    std::memset(out_info, 0, saved_sz);
    std::memcpy(out_info, &tmp, sizeof(tmp));
    out_info->struct_size = saved_sz;
    return FTQ_OK;
}

} // extern "C"
