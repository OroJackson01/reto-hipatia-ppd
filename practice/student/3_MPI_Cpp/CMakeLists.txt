cmake_minimum_required(VERSION 3.20)
project(hipatia_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP)

if (WIN32)
    set(MSMPI_INC_DIR "C:/Program Files (x86)/Microsoft SDKs/MPI/Include")
    set(MSMPI_LIB_FILE "C:/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64/msmpi.lib")
else()
    find_package(MPI REQUIRED)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
if (WIN32)
    include_directories("${MSMPI_INC_DIR}")
endif()

set(SOURCES
    src/view_kernel.cpp
    src/thermal_kernel.cpp
    src/rad_kernel.cpp
    src/hipatia_lib.cpp
)

add_library(hipatia_native SHARED ${SOURCES})
target_compile_definitions(hipatia_native PRIVATE HIPATIA_BUILD_DLL)

# DIRECTIVA OBLIGATORIA DEL PROFESOR:
# No utilizar flags agresivas (-O3, -march=native, -ffast-math).
# Nivel de optimización estándar por defecto (-O2).
if (MSVC)
    target_compile_options(hipatia_native PRIVATE /O2)
else()
    target_compile_options(hipatia_native PRIVATE -O2 -Wall -Wextra)
endif()

if (OpenMP_CXX_FOUND)
    target_link_libraries(hipatia_native PRIVATE OpenMP::OpenMP_CXX)
elseif(NOT MSVC)
    target_compile_options(hipatia_native PRIVATE -fopenmp)
    target_link_options(hipatia_native PRIVATE -fopenmp)
endif()

if (WIN32)
    target_link_libraries(hipatia_native PRIVATE "${MSMPI_LIB_FILE}")
else()
    target_link_libraries(hipatia_native PRIVATE MPI::MPI_CXX)
endif()

# Generar libhipatia_native.dll directamente dentro de 3_MPI_Cpp/
set_target_properties(hipatia_native PROPERTIES
    OUTPUT_NAME "hipatia_native"
    PREFIX "lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}"
)
