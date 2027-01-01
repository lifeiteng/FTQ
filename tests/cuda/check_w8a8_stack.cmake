# The 64x64 INT8 tile is shared-memory limited on Ada. Catch register spills
# in the fixed 4 bpw specialization without a noisy wall-clock threshold.
execute_process(COMMAND "${CUOBJDUMP}" -arch sm_89 -res-usage "${LIBRARY}"
                OUTPUT_VARIABLE usage RESULT_VARIABLE status)
if(NOT status EQUAL 0)
    message(FATAL_ERROR "cuobjdump failed with status ${status}")
endif()
string(REGEX MATCH "gemm_w8a8_mma_bn64_bm64ILi32ELi2E[^\n]*\n[ \t]*REG:[0-9]+ STACK:([0-9]+)" kernel "${usage}")
if(NOT kernel)
    message(FATAL_ERROR "Missing sm_89 4 bpw W8A8 kernel")
endif()
if(NOT CMAKE_MATCH_1 STREQUAL "0")
    message(FATAL_ERROR "sm_89 4 bpw W8A8 stack frame: ${CMAKE_MATCH_1} bytes per thread")
endif()
