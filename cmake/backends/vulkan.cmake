# Optional Cross-Platform Vulkan Backend
set(FTQ_VULKAN_SOURCES
    src/vulkan/ftq_vulkan_context.cpp
    src/vulkan/ftq_vulkan_encoder.cpp
    src/vulkan/ftq_vulkan_tensor.cpp
    src/vulkan/ftq_vulkan_fwht.cpp
    src/vulkan/ftq_vulkan_decode.cpp
    src/vulkan/ftq_vulkan_gemm.cpp
    src/vulkan/ftq_vulkan_moe.cpp
)
set(FTQ_VULKAN_SHADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128_cols.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128_cols_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/decode_f32.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/decode_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/precompute_i8_row_params.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/decode_i8.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/check_i8_overflow.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/get_rows.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/copy_pad_2d.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/copy_pad_2d_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/gemv.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/gemv_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/gemm_tiled.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/epilogue.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_route_map.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_fwht_pre.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_fwht_post.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_gemv.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_gemm.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_weighted_reduce.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_check_shared_signs.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_zero_missing.comp
)

if(FTQ_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/ftq_vulkan_context.cpp")
    find_package(Vulkan REQUIRED)
    include(FTQVulkanShaders)
    ftq_vulkan_compile_shaders(
        FTQ_VULKAN_SPV_CPP
        "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/common"
        ${FTQ_VULKAN_SHADERS}
    )
    add_library(ftq_vulkan SHARED ${FTQ_VULKAN_SOURCES} ${FTQ_VULKAN_SPV_CPP})
    set_target_properties(ftq_vulkan PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${FTQ_SOVERSION}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_vulkan
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core
            ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
            ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan
            ${CMAKE_CURRENT_BINARY_DIR}/vulkan_spv
    )
    target_compile_definitions(ftq_vulkan
        PRIVATE
            FTQ_BUILDING_VULKAN_DLL
            FTQ_BUILD_ID_U64=${FTQ_BUILD_ID_U64}
            FTQ_VERSION_STRING="${PROJECT_VERSION}"
        INTERFACE
            $<$<BOOL:${WIN32}>:FTQ_USING_VULKAN_DLL>
    )
    ftq_apply_flags(ftq_vulkan)
    target_link_libraries(ftq_vulkan PRIVATE ${FTQ_GPU_LINK_TARGET} Vulkan::Vulkan)
endif()
