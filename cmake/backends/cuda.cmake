# Optional NVIDIA CUDA Backend
set(FTQ_CUDA_SOURCES
    src/cuda/ftq_cuda_context.cu
    src/cuda/ftq_cuda_fwht.cu
    src/cuda/ftq_cuda_gemm.cu
    src/cuda/ftq_cuda_gemm_i8.cu
    src/cuda/ftq_cuda_gemm_fused.cu
    src/cuda/ftq_cuda_decode.cu
    src/cuda/ftq_cuda_moe_table.cu
    src/cuda/ftq_cuda_moe_gemm.cu
    src/cuda/ftq_cuda_moe_grouped.cu
    src/cuda/ftq_cuda_moe_prefill_fast.cu
)

if(FTQ_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/ftq_cuda_context.cu")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89;120")
    endif()
    enable_language(CUDA)
    add_library(ftq_cuda SHARED ${FTQ_CUDA_SOURCES})
    set_target_properties(ftq_cuda PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${FTQ_SOVERSION}
        CUDA_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_cuda
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(ftq_cuda
        PRIVATE
            FTQ_BUILDING_CUDA_DLL
            FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64}
            FTQ_VERSION_STRING="${PROJECT_VERSION}"
        INTERFACE
            $<$<BOOL:${WIN32}>:FTQ_USING_CUDA_DLL>
    )
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(ftq_cuda PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
    target_compile_options(ftq_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${FTQ_CUDA_LINEINFO}>>:-lineinfo>
    )
    target_link_libraries(ftq_cuda PRIVATE ${FTQ_GPU_LINK_TARGET})
endif()
