#ifndef HIPATIA_TYPES_H
#define HIPATIA_TYPES_H

#include <cstddef>
#include <cstdint>

#ifdef _WIN32
  #define HIPATIA_EXPORT extern "C" __declspec(dllexport)
#else
  #define HIPATIA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

// Telemetría desglosada PCIe (Host <-> Device) vs cómputo neto de kernels GPU (Bloque 4)
struct HipatiaGpuStats {
    int32_t cuda_compiled;      // 1 si se compiló con nvcc (-DUSE_CUDA=1), 0 si fallback CPU
    int32_t cuda_runtime_ok;    // 1 si hay GPU CUDA activa en tiempo de ejecución
    double view_h2d_ms;
    double view_kernel_ms;
    double view_d2h_ms;
    double rad_h2d_ms;
    double rad_kernel_ms;
    double rad_d2h_ms;
};

// Parámetros y matrices planas contiguas row-major para Hipatia Thermal
struct ThermalInputsPlanar {
    int32_t number_cells;          // N_th
    int32_t number_steps;          // T (8761)
    int32_t number_roots;          // ej. 100
    int32_t number_coeff;          // ej. 101

    // Coeficientes CTF (matrices planas row-major de tamaño number_coeff x number_cells)
    const double* coeff_a_ctf_flip;
    const double* coeff_b_ctf_flip;
    const double* coeff_c_ctf_flip;
    const double* coeff_d_ctf_flip;

    // Coeficientes escalares por celda (longitud number_cells)
    const double* coeff_a0;
    const double* coeff_b0;
    const double* coeff_c0;
    const double* emissivity;

    // Matriz de factores de visión (number_cells x number_cells)
    const double* view_factor_matrix;

    // Series temporales de radiación (number_steps x number_cells)
    const double* solar_global_irradiance;
    const double* sky_irradiance_eps;
    const double* ground_irradiance_eps;

    // Series meteorológicas (longitud number_steps)
    const double* outdoor_air_temperature;
    const double* indoor_air_temperature;

    // Coeficientes convectivos escalares
    double indoor_convective_coeff;
    double outdoor_convective_coeff;
};

// Matrices de salida planas contiguas row-major para Hipatia Thermal
struct ThermalOutputsPlanar {
    double* temperature_indoor;       // number_steps x number_cells
    double* temperature_outdoor;      // number_steps x number_cells
    double* heat_flux_indoor;         // number_steps x number_cells
    double* heat_flux_outdoor;        // number_steps x number_cells
    double* radiant_heat_flux;        // number_steps x number_cells
    double* long_radiant_heat_flux;   // number_steps x number_cells
    double* radiosity;                // number_steps x number_cells
    int32_t* number_iterations;       // number_steps
    uint8_t* convergence_indoor;      // number_steps
    uint8_t* convergence_outdoor;     // number_steps
};

#endif // HIPATIA_TYPES_H
