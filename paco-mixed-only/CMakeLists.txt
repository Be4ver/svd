cmake_minimum_required(VERSION 3.16)
project(paco_mixed_only LANGUAGES CXX)
# CANN's device object merger expects a nonempty build type.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(SOC_VERSION "ascend910b3")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH} CACHE PATH "CANN package")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(blocked_fused STATIC src/blocked_jacobi_fused.cpp)
ascendc_compile_options(blocked_fused PRIVATE "-Wno-deprecated-declarations")
foreach(feature IN ITEMS
    SVD_SKIP_EMPTY_CROSS_RUNS
    SVD_MASKED_REFINEMENT
    SVD_REUSE_GRAM_DIAGONAL
    SVD_ANTIDIAGONAL_PAIRS
    SVD_INPLACE_BASIS_QR
    SVD_SINGLE_PANEL_QR
    SVD_STREAM_WY
    SVD_REUSE_OUTPUT_NORMS
    SVD_ROTATE_PAIR_SLOTS
    SVD_ALIGNED_QR_IO
    SVD_COMPACT_PAIR_CACHE
    SVD_ROW_GENERATIONS
    SVD_PARALLEL_TAIL
    SVD_REUSE_STAGE_STORAGE
    SVD_FUSED_SKIP
    SVD_TRIM_REFINEMENT
    SVD_INTERLEAVE_LONG_PAIRS)
    set(${feature} ON)
endforeach()

set(SVD_FUSE_GRAM_REFINEMENT ON)
add_compile_definitions(SVD_REUSE_STAGE_STORAGE=1 SVD_PARALLEL_TAIL=1)
foreach(task_option SVD_FUSE_GRAM_REFINEMENT SVD_PROFILE_GRAM_REFINEMENT SVD_PROFILE_STAGE3
                    SVD_SKIP_EMPTY_CROSS_RUNS SVD_MASKED_REFINEMENT SVD_TRIM_REFINEMENT SVD_REUSE_GRAM_DIAGONAL
                    SVD_ANTIDIAGONAL_PAIRS SVD_ROTATE_PAIR_SLOTS SVD_INTERLEAVE_LONG_PAIRS SVD_INPLACE_BASIS_QR
                    SVD_REUSE_OUTPUT_NORMS SVD_ALIGNED_QR_IO SVD_COMPACT_PAIR_CACHE SVD_FUSED_SKIP
                    SVD_STREAM_WY SVD_ROW_GENERATIONS SVD_JOIN_SHORT_Q)
    if(${task_option})
        set(task_value 1)
    else()
        set(task_value 0)
    endif()
    ascendc_compile_options(blocked_fused PRIVATE "-D${task_option}=${task_value}")
    add_compile_definitions(${task_option}=${task_value})
endforeach()
ascendc_include_directories(blocked_fused PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
if(SVD_SINGLE_PANEL_QR)
    add_compile_definitions(SVD_SINGLE_PANEL_QR=1)
    ascendc_library(mp_panel_qr STATIC src/mp_panel_qr_kernel.cpp)
    if(SVD_STREAM_WY)
        ascendc_compile_options(mp_panel_qr PRIVATE "-DSVD_STREAM_WY=1")
    endif()
    ascendc_compile_options(mp_panel_qr PRIVATE "-Wno-deprecated-declarations")
    ascendc_include_directories(mp_panel_qr PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()
if(SVD_INPLACE_BASIS_QR)
    ascendc_library(mp_basis_qr STATIC src/mp_basis_qr_kernel.cpp)
    if(SVD_STREAM_WY)
        ascendc_compile_options(mp_basis_qr PRIVATE "-DSVD_STREAM_WY=1")
    endif()
    ascendc_compile_options(mp_basis_qr PRIVATE "-Wno-deprecated-declarations")
    ascendc_include_directories(mp_basis_qr PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
endif()
ascendc_library(mp_projection STATIC src/mp_projection_kernel.cpp)
ascendc_compile_options(mp_projection PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(mp_projection PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
ascendc_library(mp_reorder STATIC src/mp_reorder_kernel.cpp)
ascendc_compile_options(mp_reorder PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(mp_reorder PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
ascendc_library(mp_vlow STATIC src/mp_vlow_kernel.cpp)
ascendc_compile_options(mp_vlow PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(mp_vlow PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
ascendc_library(mp_prepare STATIC src/mp_prepare_kernel.cpp)
ascendc_compile_options(mp_prepare PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(mp_prepare PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
ascendc_library(mp_micro STATIC src/mp_micro_kernel.cpp)
ascendc_compile_options(mp_micro PRIVATE "-DSVD_MICRO_MANUAL=1" "--cce-auto-sync=off")
ascendc_include_directories(mp_micro PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
# Keep one entry per translation unit for CANN 8.2 kernel registration.
ascendc_library(mp_basis_product STATIC src/mp_basis_mm.cpp src/mp_basis_encode.cpp src/mp_basis_mirror.cpp)
ascendc_compile_options(mp_basis_product PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(mp_basis_product PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
add_executable(jacobi_svd_main src/main.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(jacobi_svd_main PRIVATE -Werror=address)
endif()
function(svd_link_runtime target)
    target_include_directories(${target} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/blocked_fused)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_projection)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_reorder)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_vlow)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_prepare)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_micro)
    if(SVD_SINGLE_PANEL_QR)
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_panel_qr)
        target_link_libraries(${target} PRIVATE mp_panel_qr)
    endif()
    if(SVD_INPLACE_BASIS_QR)
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_basis_qr)
        target_link_libraries(${target} PRIVATE mp_basis_qr)
    endif()
    target_link_directories(${target} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include/mp_basis_product)
    target_link_libraries(${target} PRIVATE mp_basis_product blocked_fused mp_projection mp_reorder mp_vlow mp_prepare mp_micro ascendcl nnopbase opapi pthread)
endfunction()
svd_link_runtime(jacobi_svd_main)

option(PACO_BUILD_TESTS "Build direct triangular Gram correctness check" OFF)
if(PACO_BUILD_TESTS)
    add_executable(check_triangular_gram tests/check_triangular_gram.cpp)
    svd_link_runtime(check_triangular_gram)
endif()
