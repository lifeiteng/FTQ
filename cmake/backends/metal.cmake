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
