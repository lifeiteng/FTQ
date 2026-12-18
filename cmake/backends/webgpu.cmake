# Optional WebGPU Backend
if(FTQ_ENABLE_WEBGPU AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/ftq_webgpu_context.cpp")
    if(NOT FTQ_WEBGPU_PROVIDER STREQUAL "wgpu-native")
        message(FATAL_ERROR "Unsupported FTQ_WEBGPU_PROVIDER='${FTQ_WEBGPU_PROVIDER}' (expected 'wgpu-native')")
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    set(_ftq_webgpu_hints)
    if(FTQ_WEBGPU_ROOT)
        list(APPEND _ftq_webgpu_hints "${FTQ_WEBGPU_ROOT}")
    endif()
    if(DEFINED ENV{FTQ_WEBGPU_ROOT} AND NOT "$ENV{FTQ_WEBGPU_ROOT}" STREQUAL "")
        list(APPEND _ftq_webgpu_hints "$ENV{FTQ_WEBGPU_ROOT}")
    endif()
    if(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
        list(APPEND _ftq_webgpu_hints
            "$ENV{HOME}/.local/wgpu-native/v29.0.1.1"
            "$ENV{HOME}/.local/wgpu-native")
    endif()

    find_path(FTQ_WEBGPU_INCLUDE_DIR
        NAMES webgpu/webgpu.h
        HINTS ${_ftq_webgpu_hints}
        PATH_SUFFIXES include
    )
    find_library(FTQ_WEBGPU_LIBRARY
        NAMES wgpu_native
        HINTS ${_ftq_webgpu_hints}
        PATH_SUFFIXES lib lib64
    )
    if(NOT FTQ_WEBGPU_INCLUDE_DIR OR NOT FTQ_WEBGPU_LIBRARY)
        message(FATAL_ERROR "FTQ_ENABLE_WEBGPU=ON but wgpu-native was not found. Set -DFTQ_WEBGPU_ROOT=<sdk-dir>.")
    endif()
    get_filename_component(FTQ_WEBGPU_LIB_DIR "${FTQ_WEBGPU_LIBRARY}" DIRECTORY)

    set(FTQ_WGSL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/shaders")
    set(FTQ_WGSL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/webgpu_generated")
    set(FTQ_WGSL_HEADER "${FTQ_WGSL_GEN_DIR}/ftq_wgsl_shaders.hpp")
    file(GLOB FTQ_WGSL_FILES CONFIGURE_DEPENDS "${FTQ_WGSL_DIR}/*.wgsl")
    add_custom_command(
        OUTPUT "${FTQ_WGSL_HEADER}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${FTQ_WGSL_GEN_DIR}"
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/embed_wgsl.py"
            --input_dir "${FTQ_WGSL_DIR}"
            --output_file "${FTQ_WGSL_HEADER}"
        DEPENDS ${FTQ_WGSL_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/embed_wgsl.py"
        COMMENT "Embedding FTQ WGSL shaders into ftq_wgsl_shaders.hpp"
        VERBATIM
    )
    add_custom_target(ftq_webgpu_shaders DEPENDS "${FTQ_WGSL_HEADER}")

    set(FTQ_WEBGPU_SOURCES
        src/webgpu/ftq_webgpu_provider_wgpu.cpp
        src/webgpu/ftq_webgpu_context.cpp
        src/webgpu/ftq_webgpu_decode.cpp
        src/webgpu/ftq_webgpu_gemm.cpp
        src/webgpu/ftq_webgpu_epilogue.cpp
        "${FTQ_WGSL_HEADER}"
    )
    add_library(ftq_webgpu SHARED ${FTQ_WEBGPU_SOURCES})
    add_dependencies(ftq_webgpu ftq_webgpu_shaders)
    set_target_properties(ftq_webgpu PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${FTQ_SOVERSION}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH};${FTQ_WEBGPU_LIB_DIR}"
    )
    ftq_apply_warn_flags(ftq_webgpu)
    target_include_directories(ftq_webgpu
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
            "${FTQ_WEBGPU_INCLUDE_DIR}"
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
            "${FTQ_WGSL_GEN_DIR}"
    )
    target_compile_definitions(ftq_webgpu
        PRIVATE
            FTQ_BUILDING_WEBGPU_DLL
            FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64}
            FTQ_VERSION_STRING="${PROJECT_VERSION}"
        INTERFACE
            $<$<BOOL:${WIN32}>:FTQ_USING_WEBGPU_DLL>
    )
    target_link_libraries(ftq_webgpu PRIVATE ${FTQ_GPU_LINK_TARGET} Threads::Threads "${FTQ_WEBGPU_LIBRARY}")
    if(APPLE)
        target_link_libraries(ftq_webgpu PRIVATE "-framework Foundation" "-framework Metal" "-framework QuartzCore")
    endif()
endif()
