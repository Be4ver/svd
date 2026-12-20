cmake_minimum_required(VERSION 3.16)
project(rank_probe LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(SOC_VERSION "ascend910b3")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(rank_probe STATIC kernel.cpp)
ascendc_compile_options(rank_probe PRIVATE "-Wno-deprecated-declarations"
    "-DSVD_TILED_SQUARE=1" "-DSVD_REUSE_OUTPUT_NORMS=1")
ascendc_include_directories(rank_probe PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../src)
