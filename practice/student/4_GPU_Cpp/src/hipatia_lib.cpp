#include "hipatia_types.h"
#include "thermal_kernel.h"
#include "rad_kernel.h"

HIPATIA_EXPORT int hipatia_thermal_run(const ThermalInputsPlanar* in, ThermalOutputsPlanar* out) {
    return run_thermal_model_c(in, out);
}

HIPATIA_EXPORT int hipatia_reflected_irradiance_run(
    int32_t N,
    int32_t T,
    const float* reflectivities,
    const float* view_factors,
    const float* beam_irradiance,
    const float* diffuse_irradiance,
    float* reflected_irradiance
) {
    return run_reflected_irradiance_c(N, T, reflectivities, view_factors, beam_irradiance, diffuse_irradiance, reflected_irradiance);
}

HIPATIA_EXPORT int hipatia_diffuse_isotropic_run(
    int32_t N,
    int32_t P,
    int32_t T,
    const float* cell_normals,
    const float* patch_dirs,
    const float* tau_matrix,
    const float* omega_vec,
    const uint8_t* sky_mask,
    const float* diffuse_horiz_used,
    float* diffuse_irradiance,
    float* unoccluded_diffuse
) {
    return run_diffuse_isotropic_c(N, P, T, cell_normals, patch_dirs, tau_matrix, omega_vec, sky_mask, diffuse_horiz_used, diffuse_irradiance, unoccluded_diffuse);
}

HIPATIA_EXPORT void hipatia_gpu_get_last_timings(double* t_pcie_s, double* t_kernel_s, int32_t* used_gpu) {
    get_rad_gpu_timings_c(t_pcie_s, t_kernel_s, used_gpu);
}
