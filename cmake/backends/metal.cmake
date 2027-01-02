# Optional Apple Metal Backend
set(FTQ_METAL_SOURCES
    src/metal/ftq_metal_shaders_core.mm
    src/metal/ftq_metal_shaders_gemm.mm
    src/metal/ftq_metal_context.mm
    src/metal/ftq_metal_gemm.mm
    src/metal/ftq_metal_decode.mm
    src/metal/ftq_metal_moe_table.mm
    src/metal/ftq_metal_moe_gemm.mm
    src/metal/ftq_metal_epilogue.mm
)

if(FTQ_ENABLE_METAL AND APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ftq_metal_context.mm")
    enable_language(OBJCXX)
    add_library(ftq_metal SHARED ${FTQ_METAL_SOURCES})
    set_target_properties(ftq_metal PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${FTQ_SOVERSION}
        OBJCXX_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_metal
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    )
    target_compile_definitions(ftq_metal
        PRIVATE
            FTQ_BUILDING_METAL_DLL
            FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64}
            FTQ_VERSION_STRING="${PROJECT_VERSION}"
        INTERFACE
            $<$<BOOL:${WIN32}>:FTQ_USING_METAL_DLL>
    )
    target_compile_options(ftq_metal PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(ftq_metal PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
    target_link_libraries(ftq_metal PRIVATE ${FTQ_GPU_LINK_TARGET} "-framework Foundation" "-framework Metal" "-framework IOKit")
endif()

# A stock Command Line Tools install may lack the optional Metal compiler.
# Probe each language level independently so older SDKs can still ship core MSL.
option(FTQ_METAL_UNIVERSAL "Require an embedded M3 through M5 binary archive" OFF)
set(FTQ_METAL_NATIVE_MANIFEST "" CACHE FILEPATH "Verified native Metal slices for universal builds")
function(ftq_embed_metal target)
    if(FTQ_METAL_UNIVERSAL)
        find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
        if(CMAKE_CROSSCOMPILING OR NOT CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "arm64")
            message(FATAL_ERROR "FTQ_METAL_UNIVERSAL requires a native arm64 Mac build")
        endif()
    endif()
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(NOT Python3_Interpreter_FOUND)
        return()
    endif()
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/ftq-msl")
    if(FTQ_VERIFY_I8_OVERFLOW)
        string(APPEND dir "-verify")
    endif()
    file(MAKE_DIRECTORY "${dir}")
    file(WRITE "${dir}/probe.metal" "#include <metal_stdlib>\nkernel void probe() {}\n")
    set(generator "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/metal_library.py")
    set(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../src/metal")
    foreach(version IN ITEMS 3.1 4.0 4.1)
        execute_process(COMMAND xcrun -sdk macosx metal -std=metal${version}
            -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise
            "${dir}/probe.metal" -o "${dir}/probe.metallib"
            RESULT_VARIABLE status OUTPUT_QUIET ERROR_QUIET)
        if(NOT status STREQUAL "0")
            break()
        endif()
        message(STATUS "FTQ: embedding Metal ${version} libraries")
        if(version STREQUAL "3.1")
            set(variants core_safe core_fast ep_safe ep_fast)
            set(FTQ_METAL_EMBEDDED ON PARENT_SCOPE)
        elseif(version STREQUAL "4.0")
            set(variants tensor_safe ep_tensor_safe)
        else()
            set(variants fp4_safe ep_fp4_safe)
        endif()
        foreach(name IN LISTS variants)
            string(REGEX REPLACE "_(safe|fast)$" "" group "${name}")
            string(REGEX REPLACE "^.*_" "" mode "${name}")
            set(out "${dir}/${name}.inc")
            add_custom_command(OUTPUT "${out}"
                COMMAND Python3::Interpreter "${generator}" "${src}" "${out}"
                        ${group} ${mode} ${version} $<BOOL:${FTQ_VERIFY_I8_OVERFLOW}> $<BOOL:${FTQ_METAL_UNIVERSAL}>
                DEPENDS "${generator}" "${src}/ftq_metal_shaders_core.mm"
                    "${src}/ftq_metal_shaders_gemm.mm" "${src}/ftq_metal_epilogue.mm"
                VERBATIM)
            target_sources(${target} PRIVATE "${out}")
            list(APPEND libraries "${out}")
            string(APPEND blobs "static const char ${name}[] =\n#include \"${name}.inc\"\n;\n")
            string(APPEND lookup "if (!strcmp(key, \"${name}\")) return blob(${name});\n")
        endforeach()
    endforeach()
    if(FTQ_METAL_UNIVERSAL AND NOT blobs)
        message(FATAL_ERROR "Missing Metal compiler for universal FTQ archive")
    endif()
    if(blobs)
        file(GENERATE OUTPUT "${dir}/libraries.inc" CONTENT "${blobs}${lookup}")
        target_include_directories(${target} PRIVATE "${dir}")
        target_compile_definitions(${target} PRIVATE FTQ_METAL_EMBEDDED)
        if(NOT CMAKE_CROSSCOMPILING AND CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "arm64")
            add_executable(ftq_archive_builder EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/metal_archive.mm")
            target_compile_options(ftq_archive_builder PRIVATE -fobjc-arc)
            target_link_libraries(ftq_archive_builder PRIVATE "-framework Metal" "-framework Foundation")
            set(pack "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/metal_archive.py")
            if(FTQ_METAL_UNIVERSAL)
                set(mode_arg --universal)
                if(FTQ_METAL_NATIVE_MANIFEST)
                    get_filename_component(native_dir "${FTQ_METAL_NATIVE_MANIFEST}" DIRECTORY)
                    file(GLOB native_bins CONFIGURE_DEPENDS "${native_dir}/*-applegpu_*.bin")
                    set(verify_args --native-manifest "${FTQ_METAL_NATIVE_MANIFEST}")
                    list(APPEND mode_arg "${FTQ_METAL_NATIVE_MANIFEST}")
                    list(APPEND libraries "${FTQ_METAL_NATIVE_MANIFEST}" ${native_bins})
                endif()
                set(archive_output "${dir}/universal.metallib" "${dir}/universal-26.metallib"
                    "${dir}/universal-15.metallib" "${dir}/universal-14.metallib")
                target_compile_definitions(${target} PRIVATE FTQ_METAL_UNIVERSAL)
            endif()
            add_custom_command(OUTPUT "${dir}/device.inc" "${dir}/device.h" ${archive_output}
                COMMAND Python3::Interpreter "${pack}" "$<TARGET_FILE:ftq_archive_builder>" "${dir}" ${mode_arg}
                DEPENDS ftq_archive_builder "${pack}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/metal_universal.py" ${libraries}
                VERBATIM)
            target_sources(${target} PRIVATE "${dir}/device.inc" "${dir}/device.h")
            target_compile_definitions(${target} PRIVATE FTQ_DEVICE_ARCHIVE)
            if(FTQ_METAL_UNIVERSAL)
                add_custom_command(TARGET ${target} POST_BUILD
                    COMMAND Python3::Interpreter "${src}/../../tests/metal/test_native_slices.py"
                    COMMAND Python3::Interpreter "${src}/../../tests/metal/check_universal.py"
                        "${dir}/universal.metallib" "$<TARGET_FILE:${target}>" ${verify_args} VERBATIM)
            endif()
            set(FTQ_ARCHIVE_DIR "${dir}" PARENT_SCOPE)
        endif()
    endif()
endfunction()

if(TARGET ftq_metal AND CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    ftq_embed_metal(ftq_metal)
endif()
