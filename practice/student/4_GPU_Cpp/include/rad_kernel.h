#ifndef RAD_KERNEL_H
#define RAD_KERNEL_H

#include "hipatia_types.h"

// Cálculo de irradiancia reflejada mediante acoplamiento óptico precalculado O(N^3 + N^2 * T)
int run_reflected_irradiance_c(
    int32_t N,
    int32_t T,
    const float* reflectivities,
    const float* view_factors,      // N x N row-major
    const float* beam_irradiance,    // N x T row-major
    const float* diffuse_irradiance, // N x T row-major
    float* reflected_irradiance      // N x T row-major salida
);

// Cálculo de irradiancia difusa isótropa
int run_diffuse_isotropic_c(
    int32_t N,
    int32_t P,
    int32_t T,
    const float* cell_normals,       // N x 3
    const float* patch_dirs,         // P x 3
    const float* tau_matrix,         // N x P
    const float* omega_vec,          // P
    const uint8_t* sky_mask,         // P
    const float* diffuse_horiz_used, // T
    float* diffuse_irradiance,       // N x T salida
    float* unoccluded_diffuse        // N x T salida
);

// Consulta de métricas de offloading GPU de la última ejecución (PCIe vs Kernel)
void get_rad_gpu_timings_c(double* t_pcie_s, double* t_kernel_s, int32_t* used_gpu);

#endif // RAD_KERNEL_H
