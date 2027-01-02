# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

cmake_minimum_required(VERSION 3.22)
project(ftq VERSION 0.1.0 LANGUAGES C CXX)
set(FTQ_SOVERSION 1)
set(FTQ_BUILD_ID_U64 "0x4654513030313030ull")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FTQCompilerCache)

if(APPLE)
    set(FTQ_DEFAULT_METAL ON)
else()
    set(FTQ_DEFAULT_METAL OFF)
endif()

option(FTQ_BUILD_SHARED "Build libftq as a shared library" ON)
option(FTQ_BUILD_STATIC "Build libftq_static as a static library" ON)
option(FTQ_TEST_COUNTERS "Instrument inference work in test builds" OFF)
if(FTQ_TEST_COUNTERS)
    # Keep one counter bank for the test executable and all backend libraries.
    if(FTQ_BUILD_SHARED AND FTQ_BUILD_STATIC)
        message(STATUS "FTQ counter tests use only the shared core")
        set(FTQ_BUILD_STATIC OFF)
    endif()
    add_compile_definitions(FTQ_TEST_COUNTERS)
endif()
option(FTQ_BUILD_TESTS  "Build unit tests" ON)
option(FTQ_BUILD_TOOLS  "Build ftq-cli tool" ON)
option(FTQ_ENABLE_METAL "Build Metal backend (macOS Apple Silicon)" ${FTQ_DEFAULT_METAL})
option(FTQ_ENABLE_CUDA  "Build CUDA backend (NVIDIA GPU)" OFF)
option(FTQ_ENABLE_WEBGPU "Build WebGPU backend (wgpu-native / Dawn)" OFF)
set(FTQ_WEBGPU_PROVIDER "wgpu-native" CACHE STRING "WebGPU C ABI provider (wgpu-native)")
set(FTQ_WEBGPU_ROOT "" CACHE PATH "Root directory of the WebGPU SDK (include/webgpu, lib)")
option(FTQ_ENABLE_VULKAN "Build Vulkan backend (cross-platform GPU)" OFF)
option(FTQ_VERIFY_I8_OVERFLOW "Scan tensor payloads on load to verify reconstructed INT8 values fit in [-127, 127] when fine_bits >= 1 permits theoretical overflow" OFF)
option(FTQ_CUDA_LINEINFO "Generate CUDA device line info (-lineinfo)" OFF)
set(FTQ_CUDA_COMPRESSION_MODE "speed" CACHE STRING "CUDA fatbinary compression mode for NVCC >= 12.8 (none, speed, balance, size, default)")
set_property(CACHE FTQ_CUDA_COMPRESSION_MODE PROPERTY STRINGS "none;speed;balance;size;default")

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(APPLE)
    set(FTQ_LIB_INSTALL_RPATH "@loader_path")
    set(FTQ_BIN_INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
    set(FTQ_LIB_INSTALL_RPATH "$ORIGIN")
    set(FTQ_BIN_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

function(ftq_apply_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /O2 /W4 /EHsc- /GR- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti -ffp-contract=off)
    endif()
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(${target} PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
endfunction()

function(ftq_apply_warn_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/O2 /W4 /fp:precise>)
    else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-O3 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off>)
    endif()
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(${target} PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
endfunction()

set(FTQ_CORE_SOURCES
    src/core/ftq_tables.cpp
    src/core/ftq_fwht.cpp
    src/core/ftq_decode.cpp
    src/core/ftq_encode.cpp
    src/core/ftq_pool.cpp
    src/core/ftq_dispatch.cpp
    src/core/ftq_cpu_backend.cpp
    src/core/ftq_passthrough.cpp
)

add_library(ftq_core OBJECT ${FTQ_CORE_SOURCES})
target_include_directories(ftq_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
)
target_compile_definitions(ftq_core PRIVATE
    FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64}
    FTQ_VERSION_STRING="${PROJECT_VERSION}"
)
ftq_apply_flags(ftq_core)

set(FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_core>)

# Per-ISA SIMD translation units (each compiled with its own ISA flags to avoid COMDAT bleed)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/neon/ftq_neon.cpp")
        add_library(ftq_neon OBJECT src/simd/neon/ftq_neon.cpp)
        target_include_directories(ftq_neon PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
        ftq_apply_flags(ftq_neon)
        target_compile_definitions(ftq_core PRIVATE FTQ_HAVE_NEON=1)
        list(APPEND FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_neon>)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/avx2/ftq_avx2.cpp")
        add_library(ftq_avx2 OBJECT src/simd/avx2/ftq_avx2.cpp)
        target_include_directories(ftq_avx2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
        ftq_apply_flags(ftq_avx2)
        if(MSVC)
            target_compile_options(ftq_avx2 PRIVATE /arch:AVX2)
        else()
            target_compile_options(ftq_avx2 PRIVATE -mavx2 -mfma -mbmi2)
        endif()
        target_compile_definitions(ftq_core PRIVATE FTQ_HAVE_AVX2=1)
        list(APPEND FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_avx2>)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/avx512/ftq_avx512.cpp")
        add_library(ftq_avx512 OBJECT src/simd/avx512/ftq_avx512.cpp)
        target_include_directories(ftq_avx512 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
        ftq_apply_flags(ftq_avx512)
        if(MSVC)
            target_compile_options(ftq_avx512 PRIVATE /arch:AVX512)
        else()
            target_compile_options(ftq_avx512 PRIVATE -mavx512f -mavx512bw -mavx512vl -mavx512dq)
        endif()
        target_compile_definitions(ftq_core PRIVATE FTQ_HAVE_AVX512=1)
        list(APPEND FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_avx512>)
    endif()
endif()

find_package(Threads REQUIRED)

if(FTQ_BUILD_SHARED)
    if(WIN32)
        # Compile core sources directly with FTQ_BUILDING_DLL so __declspec(dllexport) is applied on MSVC/MinGW
        set(FTQ_SIMD_OBJS ${FTQ_OBJECT_LIBS})
        list(REMOVE_ITEM FTQ_SIMD_OBJS $<TARGET_OBJECTS:ftq_core>)
        add_library(ftq SHARED ${FTQ_CORE_SOURCES} ${FTQ_SIMD_OBJS})
        ftq_apply_flags(ftq)
        if(TARGET ftq_neon)
            target_compile_definitions(ftq PRIVATE FTQ_HAVE_NEON=1)
        endif()
        if(TARGET ftq_avx2)
            target_compile_definitions(ftq PRIVATE FTQ_HAVE_AVX2=1)
        endif()
        if(TARGET ftq_avx512)
            target_compile_definitions(ftq PRIVATE FTQ_HAVE_AVX512=1)
        endif()
    else()
        add_library(ftq SHARED ${FTQ_OBJECT_LIBS})
    endif()
    target_include_directories(ftq
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(ftq PRIVATE
        FTQ_BUILDING_DLL
        FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64}
        FTQ_VERSION_STRING="${PROJECT_VERSION}"
        INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_DLL>)
    set_target_properties(ftq PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${FTQ_SOVERSION})
    target_link_libraries(ftq PRIVATE Threads::Threads)
    if(UNIX AND NOT APPLE)
        target_link_libraries(ftq PRIVATE m)
    endif()
endif()

if(FTQ_BUILD_STATIC)
    add_library(ftq_static STATIC ${FTQ_OBJECT_LIBS})
    target_include_directories(ftq_static PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(ftq_static PUBLIC Threads::Threads)
    if(UNIX AND NOT APPLE)
        target_link_libraries(ftq_static PUBLIC m)
    endif()
endif()

# Prefer linking GPU backends and tools against shared `ftq` when built so GPU shared libs
# never re-export duplicate core `_ftq_*` symbols and shared-only builds link cleanly.
if(FTQ_BUILD_SHARED)
    set(FTQ_GPU_LINK_TARGET ftq)
    set(FTQ_LINK_TARGET ftq)
elseif(FTQ_BUILD_STATIC)
    set(FTQ_GPU_LINK_TARGET ftq_static)
    set(FTQ_LINK_TARGET ftq_static)
else()
    message(FATAL_ERROR "At least one of FTQ_BUILD_SHARED or FTQ_BUILD_STATIC must be ON")
endif()

if(FTQ_TEST_COUNTERS)
    target_compile_definitions(${FTQ_LINK_TARGET} INTERFACE $<BUILD_INTERFACE:FTQ_TEST_COUNTERS>)
    target_include_directories(${FTQ_LINK_TARGET} INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/internal>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/tests/common>)
endif()

# Backend modular builds
include(cmake/backends/metal.cmake)
include(cmake/backends/cuda.cmake)
include(cmake/backends/webgpu.cmake)
include(cmake/backends/vulkan.cmake)

if(FTQ_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_cli.cpp")
    add_executable(ftq-cli tools/ftq_cli.cpp)
    ftq_apply_warn_flags(ftq-cli)
    if(DEFINED FTQ_BIN_INSTALL_RPATH)
        set_target_properties(ftq-cli PROPERTIES INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH}")
    endif()
    target_link_libraries(ftq-cli PRIVATE ${FTQ_LINK_TARGET})
endif()

if(FTQ_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench.cpp")
    set(FTQ_BENCH_SOURCES tools/ftq_bench.cpp)
    if(TARGET ftq_metal AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_metal.mm")
        list(APPEND FTQ_BENCH_SOURCES tools/ftq_bench_metal.mm)
    endif()
    if(TARGET ftq_cuda AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_cuda.cu")
        list(APPEND FTQ_BENCH_SOURCES tools/ftq_bench_cuda.cu)
    endif()
    if(TARGET ftq_vulkan AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_vulkan.cpp")
        list(APPEND FTQ_BENCH_SOURCES tools/ftq_bench_vulkan.cpp)
    endif()
    add_executable(ftq-bench ${FTQ_BENCH_SOURCES})
    ftq_apply_warn_flags(ftq-bench)
    if(DEFINED FTQ_BIN_INSTALL_RPATH)
        set_target_properties(ftq-bench PROPERTIES INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH}")
    endif()
    target_include_directories(ftq-bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(ftq-bench PRIVATE ${FTQ_LINK_TARGET} Threads::Threads)
    if(TARGET ftq_metal)
        target_compile_definitions(ftq-bench PRIVATE FTQ_BENCH_HAS_METAL=1)
        target_compile_options(ftq-bench PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(ftq-bench PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        target_compile_definitions(ftq-bench PRIVATE FTQ_BENCH_HAS_CUDA=1)
        target_compile_options(ftq-bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
        target_link_libraries(ftq-bench PRIVATE ftq_cuda)
    endif()
    if(TARGET ftq_vulkan)
        target_compile_definitions(ftq-bench PRIVATE FTQ_BENCH_HAS_VULKAN=1)
        target_link_libraries(ftq-bench PRIVATE ftq_vulkan Vulkan::Vulkan)
    endif()
endif()

if(FTQ_BUILD_TOOLS AND TARGET ftq_webgpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_webgpu.cpp")
    set(FTQ_BENCH_WEBGPU_SOURCES tools/ftq_bench_webgpu.cpp)
    if(TARGET ftq_metal AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_webgpu_metal.mm")
        list(APPEND FTQ_BENCH_WEBGPU_SOURCES tools/ftq_bench_webgpu_metal.mm)
    endif()
    if(TARGET ftq_cuda AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_webgpu_cuda.cu")
        list(APPEND FTQ_BENCH_WEBGPU_SOURCES tools/ftq_bench_webgpu_cuda.cu)
    endif()
    add_executable(ftq-bench-webgpu ${FTQ_BENCH_WEBGPU_SOURCES})
    ftq_apply_warn_flags(ftq-bench-webgpu)
    set_target_properties(ftq-bench-webgpu PROPERTIES
        BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH};${FTQ_WEBGPU_LIB_DIR}"
    )
    target_include_directories(ftq-bench-webgpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(ftq-bench-webgpu PRIVATE ${FTQ_LINK_TARGET} ftq_webgpu "${FTQ_WEBGPU_LIBRARY}" Threads::Threads)
    if(TARGET ftq_metal)
        target_compile_definitions(ftq-bench-webgpu PRIVATE FTQ_BENCH_HAS_METAL=1)
        target_compile_options(ftq-bench-webgpu PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(ftq-bench-webgpu PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        target_compile_definitions(ftq-bench-webgpu PRIVATE FTQ_BENCH_HAS_CUDA=1)
        target_compile_options(ftq-bench-webgpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
        target_link_libraries(ftq-bench-webgpu PRIVATE ftq_cuda)
    endif()
endif()

if(FTQ_BUILD_TESTS)
    enable_testing()
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND AND TARGET ftq-bench)
        add_executable(test_ftq_efficiency_reference tests/test_efficiency_reference.cpp)
        target_include_directories(test_ftq_efficiency_reference PRIVATE tools)
        target_link_libraries(test_ftq_efficiency_reference PRIVATE ${FTQ_LINK_TARGET})
        add_test(NAME test_ftq_efficiency_reference COMMAND test_ftq_efficiency_reference)
        add_test(NAME test_ftq_efficiency_gate COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_efficiency.py" --bench "$<TARGET_FILE:ftq-bench>")
        add_test(NAME test_ftq_efficiency_cpu COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_efficiency.py" "$<TARGET_FILE:ftq-bench>"
            --backend cpu --device ctest-cpu)
        set_tests_properties(test_ftq_efficiency_gate test_ftq_efficiency_cpu test_ftq_efficiency_reference PROPERTIES LABELS "cpu;smoke;full")
    endif()
    if(FTQ_TEST_COUNTERS)
        add_executable(test_ftq_work tests/cpu/test_work.cpp)
        target_link_libraries(test_ftq_work PRIVATE ${FTQ_LINK_TARGET})
        add_test(NAME test_ftq_work COMMAND test_ftq_work)
        set_tests_properties(test_ftq_work PROPERTIES LABELS "cpu;work;full")
    endif()

    function(ftq_add_test_suite_obj obj_target)
        add_library(${obj_target} OBJECT ${ARGN})
        ftq_apply_warn_flags(${obj_target})
        target_link_libraries(${obj_target} PRIVATE ${FTQ_LINK_TARGET})
        target_include_directories(${obj_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda
        )
    endfunction()

    function(ftq_add_ctest_suite test_name entry_symbol obj_target)
        add_executable(${test_name} tests/common/test_runner_main.cpp $<TARGET_OBJECTS:${obj_target}>)
        ftq_apply_warn_flags(${test_name})
        target_compile_definitions(${test_name} PRIVATE FTQ_TEST_ENTRY=${entry_symbol})
        target_link_libraries(${test_name} PRIVATE ${FTQ_LINK_TARGET} Threads::Threads ${ARGN})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    ftq_add_test_suite_obj(ftq_test_cpu_codec_obj tests/cpu/test_cpu_codec.cpp)
    ftq_add_test_suite_obj(ftq_test_cpu_security_obj tests/cpu/test_cpu_security_ldlq.cpp)
    ftq_add_test_suite_obj(ftq_test_cpu_wire_obj tests/cpu/test_wire_format.cpp)
    ftq_add_test_suite_obj(ftq_test_cpu_passthrough_obj tests/cpu/test_passthrough.cpp)
    target_include_directories(ftq_test_cpu_wire_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/internal)
    target_compile_definitions(ftq_test_cpu_wire_obj PRIVATE FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64})
    ftq_add_ctest_suite(test_ftq_cpu_codec ftq_test_cpu_codec ftq_test_cpu_codec_obj)
    ftq_add_ctest_suite(test_ftq_cpu_security ftq_test_cpu_security_ldlq ftq_test_cpu_security_obj)
    ftq_add_ctest_suite(test_ftq_cpu_wire ftq_test_cpu_wire ftq_test_cpu_wire_obj)
    ftq_add_ctest_suite(test_ftq_cpu_passthrough ftq_test_cpu_passthrough ftq_test_cpu_passthrough_obj)

    set(FTQ_TEST_OBJECTS
        $<TARGET_OBJECTS:ftq_test_cpu_codec_obj>
        $<TARGET_OBJECTS:ftq_test_cpu_security_obj>
        $<TARGET_OBJECTS:ftq_test_cpu_wire_obj>
        $<TARGET_OBJECTS:ftq_test_cpu_passthrough_obj>
    )

    add_executable(test_ftq tests/test_ftq.cpp)
    ftq_apply_warn_flags(test_ftq)
    target_link_libraries(test_ftq PRIVATE ${FTQ_LINK_TARGET} Threads::Threads)

    if(TARGET ftq_metal)
        ftq_add_test_suite_obj(ftq_test_metal_obj tests/metal/test_metal_runner.cpp tests/test_metal_interop.mm tests/metal/test_metal_moe_dynamic.mm tests/metal/test_metal_passthrough.mm)
        set_source_files_properties(tests/test_metal_interop.mm tests/metal/test_metal_moe_dynamic.mm tests/metal/test_metal_passthrough.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        ftq_add_ctest_suite(test_ftq_metal ftq_test_metal_suite ftq_test_metal_obj ftq_metal "-framework Foundation" "-framework Metal")
        add_executable(test_ftq_metal_passthrough tests/metal/test_metal_passthrough_main.cpp tests/metal/test_metal_passthrough.mm)
        ftq_apply_warn_flags(test_ftq_metal_passthrough)
        target_include_directories(test_ftq_metal_passthrough PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
        )
        target_link_libraries(test_ftq_metal_passthrough PRIVATE ${FTQ_LINK_TARGET} ftq_metal "-framework Foundation" "-framework Metal" Threads::Threads)
        add_test(NAME test_ftq_metal_passthrough COMMAND test_ftq_metal_passthrough)
        add_executable(test_ftq_metal_cache tests/metal/test_metal_pipeline_cache.mm)
        set_source_files_properties(tests/metal/test_metal_pipeline_cache.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        if(FTQ_METAL_EMBEDDED AND NOT CMAKE_CROSSCOMPILING)
            target_compile_definitions(test_ftq_metal_cache PRIVATE FTQ_TEST_METALLIB)
        endif()
        if(FTQ_ARCHIVE_DIR)
            target_include_directories(test_ftq_metal_cache PRIVATE "${FTQ_ARCHIVE_DIR}")
            target_compile_definitions(test_ftq_metal_cache PRIVATE FTQ_DEVICE_ARCHIVE)
        endif()
        ftq_apply_warn_flags(test_ftq_metal_cache)
        target_include_directories(test_ftq_metal_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_link_libraries(test_ftq_metal_cache PRIVATE ${FTQ_LINK_TARGET} ftq_metal "-framework Foundation" "-framework Metal" Threads::Threads)
        add_test(NAME test_ftq_metal_cache COMMAND test_ftq_metal_cache)
        set_tests_properties(test_ftq_metal_cache PROPERTIES LABELS "metal;smoke;full" TIMEOUT 180
            SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu)
        list(APPEND FTQ_TEST_OBJECTS $<TARGET_OBJECTS:ftq_test_metal_obj>)
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_METAL=1)
        target_link_libraries(test_ftq PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        if(Python3_Interpreter_FOUND AND TARGET ftq-bench)
            add_test(NAME test_ftq_cuda_moe_prefill_scratch COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/check_moe_prefill_scratch.py" "$<TARGET_FILE:ftq-bench>")
            set_tests_properties(test_ftq_cuda_moe_prefill_scratch PROPERTIES
                LABELS "cuda;smoke;full" ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID" RESOURCE_LOCK gpu)
        endif()
        find_program(FTQ_CUOBJDUMP cuobjdump HINTS "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}/bin")
        # The symbol check uses NVCC's Itanium ABI template names.
        if(Python3_Interpreter_FOUND AND FTQ_CUOBJDUMP AND NOT WIN32 AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            add_test(NAME test_ftq_cuda_rate_coverage COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/check_rate_coverage.py"
                "$<TARGET_FILE:ftq_cuda>" "${FTQ_CUOBJDUMP}")
            set_tests_properties(test_ftq_cuda_rate_coverage PROPERTIES LABELS "cuda;smoke;full")
        endif()
        if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)89(-real)?(;|$)" AND
           CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_BUILD_TYPE STREQUAL "Release")
            if(FTQ_CUOBJDUMP)
                add_test(NAME test_ftq_cuda_w8a8_stack COMMAND "${CMAKE_COMMAND}"
                    "-DCUOBJDUMP=${FTQ_CUOBJDUMP}" "-DLIBRARY=$<TARGET_FILE:ftq_cuda>"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/check_w8a8_stack.cmake")
                set_tests_properties(test_ftq_cuda_w8a8_stack PROPERTIES LABELS "cuda;full")
            endif()
        endif()
        ftq_add_test_suite_obj(ftq_test_cuda_core_obj tests/cuda/test_cuda_core.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_passthrough_obj tests/cuda/test_cuda_passthrough.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_matrix_obj tests/cuda/test_cuda_gemm_matrix.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_f32_obj tests/cuda/test_cuda_gemm_f32.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_i8_obj tests/cuda/test_cuda_gemm_i8.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_moe_obj tests/cuda/test_cuda_moe.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_moe_grouped_obj tests/cuda/test_cuda_moe_grouped.cu)
        foreach(cuda_obj IN ITEMS
                ftq_test_cuda_core_obj ftq_test_cuda_passthrough_obj ftq_test_cuda_gemm_matrix_obj
                ftq_test_cuda_gemm_f32_obj ftq_test_cuda_gemm_i8_obj ftq_test_cuda_moe_obj
                ftq_test_cuda_moe_grouped_obj)
            target_link_libraries(${cuda_obj} PRIVATE ftq_cuda)
        endforeach()
        ftq_add_ctest_suite(test_ftq_cuda_core ftq_test_cuda_core ftq_test_cuda_core_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_passthrough ftq_test_cuda_passthrough ftq_test_cuda_passthrough_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_matrix ftq_test_cuda_gemm_matrix ftq_test_cuda_gemm_matrix_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_f32 ftq_test_cuda_gemm_f32 ftq_test_cuda_gemm_f32_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_i8 ftq_test_cuda_gemm_i8 ftq_test_cuda_gemm_i8_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_moe ftq_test_cuda_moe ftq_test_cuda_moe_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_moe_grouped ftq_test_cuda_moe_grouped ftq_test_cuda_moe_grouped_obj ftq_cuda)
        list(APPEND FTQ_TEST_OBJECTS
            $<TARGET_OBJECTS:ftq_test_cuda_core_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_matrix_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_f32_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_i8_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_moe_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_moe_grouped_obj>
        )
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_CUDA=1)
        target_link_libraries(test_ftq PRIVATE ftq_cuda)
    endif()
    if(TARGET ftq_webgpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/test_webgpu.cpp")
        ftq_add_test_suite_obj(ftq_test_webgpu_obj tests/webgpu/test_webgpu.cpp)
        target_link_libraries(ftq_test_webgpu_obj PRIVATE ftq_webgpu)
        ftq_add_ctest_suite(test_ftq_webgpu ftq_test_webgpu_suite ftq_test_webgpu_obj ftq_webgpu "${FTQ_WEBGPU_LIBRARY}")
        set_target_properties(test_ftq_webgpu PROPERTIES
            BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        )
        list(APPEND FTQ_TEST_OBJECTS $<TARGET_OBJECTS:ftq_test_webgpu_obj>)
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_WEBGPU=1)
        target_link_libraries(test_ftq PRIVATE ftq_webgpu "${FTQ_WEBGPU_LIBRARY}")
        set_target_properties(test_ftq PROPERTIES
            BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        )
    endif()
    if(TARGET ftq_vulkan)
        ftq_add_test_suite_obj(ftq_test_vulkan_core_obj tests/vulkan/test_vulkan_core.cpp)
        ftq_add_test_suite_obj(ftq_test_vulkan_gemm_obj tests/vulkan/test_vulkan_gemm.cpp)
        ftq_add_test_suite_obj(ftq_test_vulkan_moe_obj tests/vulkan/test_vulkan_moe.cpp)
        foreach(vk_obj IN ITEMS
                ftq_test_vulkan_core_obj ftq_test_vulkan_gemm_obj ftq_test_vulkan_moe_obj)
            target_link_libraries(${vk_obj} PRIVATE ftq_vulkan Vulkan::Vulkan)
        endforeach()
        ftq_add_ctest_suite(test_ftq_vulkan_core ftq_test_vulkan_core ftq_test_vulkan_core_obj ftq_vulkan Vulkan::Vulkan)
        ftq_add_ctest_suite(test_ftq_vulkan_gemm ftq_test_vulkan_gemm ftq_test_vulkan_gemm_obj ftq_vulkan Vulkan::Vulkan)
        ftq_add_ctest_suite(test_ftq_vulkan_moe ftq_test_vulkan_moe ftq_test_vulkan_moe_obj ftq_vulkan Vulkan::Vulkan)
        set_tests_properties(
            test_ftq_vulkan_core test_ftq_vulkan_gemm test_ftq_vulkan_moe
            PROPERTIES
                LABELS "vulkan;full"
                RESOURCE_LOCK gpu
        )
        set_property(TEST test_ftq_vulkan_core APPEND PROPERTY LABELS "smoke")
        list(APPEND FTQ_TEST_OBJECTS
            $<TARGET_OBJECTS:ftq_test_vulkan_core_obj>
            $<TARGET_OBJECTS:ftq_test_vulkan_gemm_obj>
            $<TARGET_OBJECTS:ftq_test_vulkan_moe_obj>
        )
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_VULKAN=1)
        target_link_libraries(test_ftq PRIVATE ftq_vulkan Vulkan::Vulkan)
    endif()
    target_sources(test_ftq PRIVATE ${FTQ_TEST_OBJECTS})

    set_tests_properties(test_ftq_cpu_codec PROPERTIES LABELS "cpu;smoke;full")
    set_tests_properties(test_ftq_cpu_security PROPERTIES LABELS "cpu;full")
    set_tests_properties(test_ftq_cpu_wire PROPERTIES LABELS "cpu;smoke;full")
    set_tests_properties(test_ftq_cpu_passthrough PROPERTIES LABELS "cpu;passthrough;smoke;full")

    if(TARGET ftq_cuda)
        set_tests_properties(test_ftq_cuda_core PROPERTIES
            LABELS "cuda;smoke;full"
            ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
            RESOURCE_LOCK gpu
        )
        set_tests_properties(test_ftq_cuda_passthrough PROPERTIES
            LABELS "cuda;passthrough;smoke;full"
            ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
            RESOURCE_LOCK gpu
        )
        set_tests_properties(
            test_ftq_cuda_gemm_matrix
            test_ftq_cuda_gemm_f32
            test_ftq_cuda_gemm_i8
            test_ftq_cuda_moe
            test_ftq_cuda_moe_grouped
            PROPERTIES
                LABELS "cuda;full"
                ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
                RESOURCE_LOCK gpu
        )
    endif()

    if(TARGET ftq_metal)
        set_tests_properties(test_ftq_metal PROPERTIES
            LABELS "metal;full"
            RESOURCE_LOCK gpu
        )
        set_tests_properties(test_ftq_metal_passthrough PROPERTIES
            LABELS "metal;passthrough;smoke;full"
            RESOURCE_LOCK gpu
        )
        add_test(NAME test_ftq_metal_smoke COMMAND test_ftq_metal)
        set_tests_properties(test_ftq_metal_smoke PROPERTIES
            LABELS "metal;smoke"
            ENVIRONMENT "FTQ_METAL_SECTION=15f"
            RESOURCE_LOCK gpu
        )
    endif()

    if(TARGET test_ftq_webgpu)
        set_tests_properties(test_ftq_webgpu PROPERTIES
            LABELS "webgpu;full"
            RESOURCE_LOCK gpu
        )
        add_test(NAME test_ftq_webgpu_smoke COMMAND test_ftq_webgpu)
        set_tests_properties(test_ftq_webgpu_smoke PROPERTIES
            LABELS "webgpu;smoke"
            ENVIRONMENT "FTQ_WEBGPU_SECTION=smoke"
            RESOURCE_LOCK gpu
        )
    endif()

    add_custom_target(ftq_smoke DEPENDS test_ftq_cpu_codec test_ftq_cpu_wire test_ftq_cpu_passthrough)
    if(TEST test_ftq_efficiency_cpu)
        add_dependencies(ftq_smoke ftq-bench test_ftq_efficiency_reference)
    endif()
    if(TARGET test_ftq_cuda_core)
        add_dependencies(ftq_smoke test_ftq_cuda_core)
    endif()
    if(TARGET test_ftq_metal)
        add_dependencies(ftq_smoke test_ftq_metal)
    endif()
    if(TARGET test_ftq_webgpu)
        add_dependencies(ftq_smoke test_ftq_webgpu)
    endif()
    if(TARGET test_ftq_vulkan_core)
        add_dependencies(ftq_smoke test_ftq_vulkan_core)
    endif()
endif()

set(FTQ_INSTALL_TARGETS)
if(TARGET ftq)
    list(APPEND FTQ_INSTALL_TARGETS ftq)
endif()
if(TARGET ftq_static)
    list(APPEND FTQ_INSTALL_TARGETS ftq_static)
endif()
if(TARGET ftq_metal)
    list(APPEND FTQ_INSTALL_TARGETS ftq_metal)
endif()
if(TARGET ftq_cuda)
    list(APPEND FTQ_INSTALL_TARGETS ftq_cuda)
endif()
if(TARGET ftq_webgpu)
    list(APPEND FTQ_INSTALL_TARGETS ftq_webgpu)
endif()
if(TARGET ftq_vulkan)
    list(APPEND FTQ_INSTALL_TARGETS ftq_vulkan)
endif()
if(TARGET ftq-cli)
    list(APPEND FTQ_INSTALL_TARGETS ftq-cli)
endif()

if(FTQ_INSTALL_TARGETS)
    install(TARGETS ${FTQ_INSTALL_TARGETS}
        EXPORT ftqTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    install(DIRECTORY include/ftq DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES LICENSE NOTICE LICENSING.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
    install(EXPORT ftqTargets
        FILE ftqTargets.cmake
        NAMESPACE ftq::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftq
    )
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ftqConfig.cmake"
        "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\nif(${FTQ_ENABLE_VULKAN})\n    find_dependency(Vulkan)\nendif()\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/ftqTargets.cmake\")\n")
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/ftqConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/ftqConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/ftqConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftq
    )
endif()
