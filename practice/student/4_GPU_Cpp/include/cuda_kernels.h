#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

#include <cstddef>
#include <cstdint>
#include "hipatia_types.h"
#include "view_kernel.h"

#ifndef USE_CUDA
#define USE_CUDA 0
#endif

// Reinicia e inspecciona contadores de telemetría PCIe vs Kernel (con cudaEventSynchronize)
void gpu_reset_stats();
void gpu_get_stats(HipatiaGpuStats* out);
const char* gpu_get_device_name();

#if USE_CUDA
// Devuelve true si hay al menos una GPU CUDA operativa y no se desactivó con HIPATIA_GPU_DISABLE=1
bool gpu_is_available();

// Descarga a GPU: M = VF * A_inv (FP64) + out_day = M * rhs_day (FP64) + volcado final a float
// Devuelve 0 si tuvo éxito verificado en GPU; != 0 si debe delegar en el fallback OpenMP CPU.
int cuda_rad_matmul_and_propagate(
    int32_t N,
    int32_t T,
    int32_t T_day,
    const float* h_view_factors,      // N x N row-major (float32)
    const double* h_A_inv,            // N x N row-major (float64)
    const double* h_rhs_day,          // N x T_day row-major (float64)
    const int32_t* h_day_idx,         // T_day (int32)
    float* h_reflected_out            // N x T row-major (float32)
);

// Descarga a GPU: irradiancia difusa isótropa con reducción de parches en double (FP64)
int cuda_diffuse_isotropic(
    int32_t N,
    int32_t P,
    int32_t T,
    const float* h_cell_normals,       // N x 3
    const float* h_patch_dirs,         // P x 3
    const float* h_tau_matrix,         // N x P
    const float* h_omega_vec,          // P
    const uint8_t* h_sky_mask,         // P
    const float* h_diffuse_horiz_used, // T
    float* h_diffuse_irradiance,       // N x T salida
    float* h_unoccluded_diffuse        // N x T salida
);

// Descarga a GPU: irradiancia difusa de cielo anisótropo en double (FP64)
int cuda_diffuse_anisotropic(
    int32_t N,
    int32_t P,
    int32_t T,
    int32_t T_act,
    const double* h_cell_normals_ezs,  // N x 3 (double)
    const double* h_patch_dirs,        // P x 3 (double)
    const double* h_omega_vec,         // P (double)
    const uint8_t* h_sky_mask,         // P (uint8)
    const float* h_tau_matrix,         // N x P (float32)
    const double* h_l_vi,              // P x T_act (double)
    const double* h_K_vec,             // T_act (double)
    const int32_t* h_active_t,         // T_act (int32)
    float* h_diffuse_irradiance,       // N x T salida (float32)
    float* h_unoccluded_diffuse        // N x T salida (float32)
);

// Descarga a GPU: trazado de rayos por (celda origen, parche) en precisión doble IEEE-754
int cuda_view_ray_tracing(
    const ViewRayTracingInputs* in,
    const int32_t* sorted_cand_cells,
    const double* sorted_cand_min_inc,
    const double* sorted_cand_max_inc,
    const double* sorted_cand_az_min,
    const double* sorted_cand_az_max,
    const uint8_t* sorted_cand_az_wrap,
    int32_t* h_out_labels,
    double* h_out_tau
);

// Descarga a GPU: cálculo de factores de visión y reducción de parches Sky/Sink en double (FP64)
int cuda_view_factors(
    int32_t n_cells,
    int32_t n_patches,
    const double* h_a_all,
    const double* h_patch_area_fraction,
    const double* h_cell_normals,
    const int32_t* h_vf_targets,
    float* h_out_view_factors
);
#endif // USE_CUDA

#endif // CUDA_KERNELS_H
