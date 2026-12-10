cmake_minimum_required(VERSION 3.16)
project(reduction_microbench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SOC_VERSION "ascend910b3")
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH} CACHE PATH "CANN package")
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(reduction_microbench_kernel STATIC reduction_microbench_kernel.cpp)
ascendc_include_directories(reduction_microbench_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(reduction_microbench main.cpp)
target_include_directories(reduction_microbench PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_BINARY_DIR}/include/reduction_microbench_kernel)
target_link_directories(reduction_microbench PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(reduction_microbench PRIVATE reduction_microbench_kernel ascendcl)
