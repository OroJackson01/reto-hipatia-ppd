cmake_minimum_required(VERSION 3.20)
project(hipatia_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_CUDA "Enable CUDA GPU acceleration for View and Rad kernels" ON)

include(CheckLanguage)
if (USE_CUDA)
    check_language(CUDA)
endif()

find_package(OpenMP)

set(SOURCES
    src/hipatia_lib.cpp
    src/view_kernel.cpp
    src/rad_kernel.cpp
    src/thermal_kernel.cpp
)

if (USE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 14)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND SOURCES src/cuda_kernels.cu)
    add_library(hipatia_native SHARED ${SOURCES})
    target_compile_definitions(hipatia_native PRIVATE USE_CUDA=1)
    # Soporte nativo Ada (RTX 4060, sm_89) + PTX compatible con Blackwell (RTX 5060)
    set_target_properties(hipatia_native PROPERTIES CUDA_ARCHITECTURES "89")
    target_link_libraries(hipatia_native PRIVATE CUDA::cublas CUDA::cudart)
else()
    add_library(hipatia_native SHARED ${SOURCES})
    target_compile_definitions(hipatia_native PRIVATE USE_CUDA=0)
endif()

target_include_directories(hipatia_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if (MSVC)
    target_compile_options(hipatia_native PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc>)
else()
    target_compile_options(hipatia_native PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>)
endif()

if (OpenMP_CXX_FOUND)
    target_link_libraries(hipatia_native PRIVATE OpenMP::OpenMP_CXX)
elseif(NOT MSVC)
    target_compile_options(hipatia_native PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
    target_link_options(hipatia_native PRIVATE -fopenmp)
endif()

set_target_properties(hipatia_native PROPERTIES
    OUTPUT_NAME "hipatia_native"
    PREFIX "lib"
)
