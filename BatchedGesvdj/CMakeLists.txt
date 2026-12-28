cmake_minimum_required(VERSION 3.16)
project(batched_gesvdj LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SOC_VERSION "ascend910b3")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH} CACHE PATH "CANN package")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(batched_gesvdj_square_kernel STATIC square_kernel.cpp)
ascendc_compile_options(batched_gesvdj_square_kernel PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(batched_gesvdj_square_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR})

ascendc_library(batched_gesvdj_resident_kernel STATIC resident_kernel.cpp)
ascendc_compile_options(batched_gesvdj_resident_kernel PRIVATE "-Wno-deprecated-declarations")
ascendc_include_directories(batched_gesvdj_resident_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(batched_gesvdj_main main.cpp)
target_include_directories(batched_gesvdj_main PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_directories(batched_gesvdj_main PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(batched_gesvdj_main PRIVATE batched_gesvdj_square_kernel
    batched_gesvdj_resident_kernel ascendcl pthread)
