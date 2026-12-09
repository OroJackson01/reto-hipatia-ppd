#ifndef RAD_KERNEL_H
#define RAD_KERNEL_H

#include "hipatia_types.h"

// Cálculo híbrido CPU+GPU (CUDA FP64 + fallback OpenMP) de irradiancia reflejada O(N^3 + N^2 * T_day)
int run_reflected_irradiance_c(
    int32_t N,
    int32_t T,
    const float* reflectivities,
    const float* view_factors,       // N x N row-major
    const float* beam_irradiance,    // N x T row-major
    const float* diffuse_irradiance, // N x T row-major
    float* reflected_irradiance      // N x T row-major salida
);

// Cálculo híbrido CPU+GPU de irradiancia difusa isótropa en FP64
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

// Cálculo híbrido CPU+GPU de irradiancia difusa de cielo anisótropo en FP64
int run_diffuse_anisotropic_c(
    int32_t N,
    int32_t P,
    int32_t T,
    const float* cell_normals_enu,    // N x 3 (E, N, U)
    const double* patch_az_rad,       // P
    const double* patch_elev_rad,     // P
    const double* patch_area_fraction,// P
    const float* tau_matrix,          // N x P
    const float* diffuse_horiz,       // T
    const float* direct_horiz,        // T
    const float* solar_az_deg,        // T
    const float* solar_elev_deg,      // T
    double min_solar_elevation,
    float* diffuse_irradiance,        // N x T salida
    float* unoccluded_diffuse         // N x T salida
);

#endif // RAD_KERNEL_H
