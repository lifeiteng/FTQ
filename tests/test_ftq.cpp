// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include <cstdio>

extern int ftq_test_cpu_codec(void);
extern int ftq_test_cpu_security_ldlq(void);

#if defined(FTQ_WITH_METAL)
extern int ftq_test_metal_suite(void);
#endif

#if defined(FTQ_WITH_CUDA)
extern int ftq_test_cuda_core(void);
extern int ftq_test_cuda_gemm_matrix(void);
extern int ftq_test_cuda_gemm_f32(void);
extern int ftq_test_cuda_moe(void);
#endif

int main(void) {
    if (ftq_test_cpu_codec() != 0) return 1;
#if defined(FTQ_WITH_METAL)
    if (ftq_test_metal_suite() != 0) return 1;
#endif
#if defined(FTQ_WITH_CUDA)
    if (ftq_test_cuda_core() != 0) return 1;
    if (ftq_test_cuda_gemm_matrix() != 0) return 1;
    if (ftq_test_cuda_gemm_f32() != 0) return 1;
    if (ftq_test_cuda_moe() != 0) return 1;
#endif
    if (ftq_test_cpu_security_ldlq() != 0) return 1;
    std::printf("\nALL FTQ TESTS PASSED!\n");
    return 0;
}
