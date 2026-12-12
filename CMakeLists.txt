# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

cmake_minimum_required(VERSION 3.22)
project(ftq VERSION 1.0.0 LANGUAGES C CXX)

if(APPLE)
    set(FTQ_DEFAULT_METAL ON)
else()
    set(FTQ_DEFAULT_METAL OFF)
endif()

option(FTQ_BUILD_SHARED "Build libftq as a shared library" ON)
option(FTQ_BUILD_STATIC "Build libftq_static as a static library" ON)
option(FTQ_BUILD_TESTS  "Build unit tests" ON)
option(FTQ_BUILD_TOOLS  "Build ftq-cli tool" ON)
option(FTQ_ENABLE_METAL "Build Metal backend (macOS Apple Silicon)" ${FTQ_DEFAULT_METAL})
option(FTQ_ENABLE_CUDA  "Build CUDA backend (NVIDIA GPU)" OFF)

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
endfunction()

function(ftq_apply_warn_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/O2 /W4 /fp:precise>)
    else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-O3 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off>)
    endif()
endfunction()

set(FTQ_CORE_SOURCES
    src/core/ftq_tables.cpp
    src/core/ftq_fwht.cpp
    src/core/ftq_decode.cpp
    src/core/ftq_encode.cpp
    src/core/ftq_pool.cpp
)

add_library(ftq_core OBJECT ${FTQ_CORE_SOURCES})
target_include_directories(ftq_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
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
    target_include_directories(ftq PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_definitions(ftq PRIVATE FTQ_BUILDING_DLL INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_DLL>)
    set_target_properties(ftq PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 1)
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

# Optional Apple Metal Backend
if(FTQ_ENABLE_METAL AND APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ftq_metal.mm")
    enable_language(OBJCXX)
    add_library(ftq_metal SHARED src/metal/ftq_metal.mm)
    set_target_properties(ftq_metal PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_metal PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_include_directories(ftq_metal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
    target_compile_options(ftq_metal PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(ftq_metal PRIVATE ${FTQ_GPU_LINK_TARGET} "-framework Foundation" "-framework Metal")
endif()

# Optional NVIDIA CUDA Backend
set(FTQ_CUDA_SOURCES
    src/cuda/ftq_cuda_context.cu
    src/cuda/ftq_cuda_fwht.cu
    src/cuda/ftq_cuda_gemm.cu
    src/cuda/ftq_cuda_decode.cu
    src/cuda/ftq_cuda_moe_table.cu
    src/cuda/ftq_cuda_moe_gemm.cu
)
if(FTQ_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/ftq_cuda_context.cu")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89;120")
    endif()
    enable_language(CUDA)
    add_library(ftq_cuda SHARED ${FTQ_CUDA_SOURCES})
    set_target_properties(ftq_cuda PROPERTIES
        VERSION 2.0.0
        SOVERSION 2
        CUDA_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_include_directories(ftq_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
    target_compile_definitions(ftq_cuda PRIVATE FTQ_BUILDING_CUDA_DLL INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_CUDA_DLL>)
    target_compile_options(ftq_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>)
    target_link_libraries(ftq_cuda PRIVATE ${FTQ_GPU_LINK_TARGET})
endif()

if(FTQ_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_cli.cpp")
    add_executable(ftq-cli tools/ftq_cli.cpp)
    ftq_apply_warn_flags(ftq-cli)
    if(DEFINED FTQ_BIN_INSTALL_RPATH)
        set_target_properties(ftq-cli PROPERTIES INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH}")
    endif()
    target_link_libraries(ftq-cli PRIVATE ${FTQ_LINK_TARGET})
    if(TARGET ftq_metal)
        target_compile_definitions(ftq-cli PRIVATE FTQ_WITH_METAL=1)
        target_link_libraries(ftq-cli PRIVATE ftq_metal)
    endif()
    if(TARGET ftq_cuda)
        target_compile_definitions(ftq-cli PRIVATE FTQ_WITH_CUDA=1)
        target_link_libraries(ftq-cli PRIVATE ftq_cuda)
    endif()
endif()

if(FTQ_BUILD_TESTS)
    enable_testing()

    function(ftq_add_test_suite_obj obj_target)
        add_library(${obj_target} OBJECT ${ARGN})
        ftq_apply_warn_flags(${obj_target})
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
    ftq_add_ctest_suite(test_ftq_cpu_codec ftq_test_cpu_codec ftq_test_cpu_codec_obj)
    ftq_add_ctest_suite(test_ftq_cpu_security ftq_test_cpu_security_ldlq ftq_test_cpu_security_obj)

    set(FTQ_TEST_OBJECTS
        $<TARGET_OBJECTS:ftq_test_cpu_codec_obj>
        $<TARGET_OBJECTS:ftq_test_cpu_security_obj>
    )

    add_executable(test_ftq tests/test_ftq.cpp)
    ftq_apply_warn_flags(test_ftq)
    target_link_libraries(test_ftq PRIVATE ${FTQ_LINK_TARGET} Threads::Threads)

    if(TARGET ftq_metal)
        ftq_add_test_suite_obj(ftq_test_metal_obj tests/metal/test_metal_runner.cpp tests/test_metal_interop.mm)
        set_source_files_properties(tests/test_metal_interop.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        ftq_add_ctest_suite(test_ftq_metal ftq_test_metal_suite ftq_test_metal_obj ftq_metal "-framework Foundation" "-framework Metal")
        list(APPEND FTQ_TEST_OBJECTS $<TARGET_OBJECTS:ftq_test_metal_obj>)
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_METAL=1)
        target_link_libraries(test_ftq PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        ftq_add_test_suite_obj(ftq_test_cuda_core_obj tests/cuda/test_cuda_core.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_matrix_obj tests/cuda/test_cuda_gemm_matrix.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_f32_obj tests/cuda/test_cuda_gemm_f32.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_moe_obj tests/cuda/test_cuda_moe.cu)
        ftq_add_ctest_suite(test_ftq_cuda_core ftq_test_cuda_core ftq_test_cuda_core_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_matrix ftq_test_cuda_gemm_matrix ftq_test_cuda_gemm_matrix_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_f32 ftq_test_cuda_gemm_f32 ftq_test_cuda_gemm_f32_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_moe ftq_test_cuda_moe ftq_test_cuda_moe_obj ftq_cuda)
        list(APPEND FTQ_TEST_OBJECTS
            $<TARGET_OBJECTS:ftq_test_cuda_core_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_matrix_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_f32_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_moe_obj>
        )
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_CUDA=1)
        target_link_libraries(test_ftq PRIVATE ftq_cuda)
    endif()
    target_sources(test_ftq PRIVATE ${FTQ_TEST_OBJECTS})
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
        "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/ftqTargets.cmake\")\n")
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
