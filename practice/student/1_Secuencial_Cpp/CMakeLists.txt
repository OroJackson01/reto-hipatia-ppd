cmake_minimum_required(VERSION 3.20)
project(hipatia_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

set(SOURCES
    src/view_kernel.cpp
    src/thermal_kernel.cpp
    src/rad_kernel.cpp
    src/hipatia_lib.cpp
)

add_library(hipatia_native SHARED ${SOURCES})

# DIRECTIVA OBLIGATORIA DEL PROFESOR:
# No utilizar flags agresivas (-O3, -march=native, -ffast-math).
# Nivel de optimización estándar por defecto (-O2).
if (MSVC)
    target_compile_options(hipatia_native PRIVATE /O2)
else()
    target_compile_options(hipatia_native PRIVATE -O2 -Wall -Wextra)
    if (WIN32)
        target_link_options(hipatia_native PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()

# Generar libhipatia_native.dll directamente dentro de 1_Secuencial_Cpp/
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
