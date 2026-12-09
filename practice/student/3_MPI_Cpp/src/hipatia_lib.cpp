#include "hipatia_types.h"
#include "../include/hipatia_mpi.h"
#include "thermal_kernel.h"
#include "rad_kernel.h"
#include "view_kernel.h"

HIPATIA_EXPORT int hipatia_view_ray_tracing_run(
    const ViewRayTracingInputs* in,
    int32_t* out_labels,
    double* out_tau
) {
    return run_view_ray_tracing_c(in, out_labels, out_tau);
}

HIPATIA_EXPORT int hipatia_view_factors_run(
    int32_t n_cells,
    int32_t n_patches,
    const double* a_all,
    const double* patch_area_fraction,
    const double* cell_normals,
    const int32_t* vf_targets,
    float* out_view_factors
) {
    return run_view_factors_c(n_cells, n_patches, a_all, patch_area_fraction, cell_normals, vf_targets, out_view_factors);
}

HIPATIA_EXPORT int hipatia_thermal_run(const ThermalInputsPlanar* in, ThermalOutputsPlanar* out) {
    int rank = 0, world_size = 1;
    hipatia_mpi::ensure_initialized(rank, world_size);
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
    int rank = 0, world_size = 1;
    hipatia_mpi::ensure_initialized(rank, world_size);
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
    int rank = 0, world_size = 1;
    hipatia_mpi::ensure_initialized(rank, world_size);
    return run_diffuse_isotropic_c(N, P, T, cell_normals, patch_dirs, tau_matrix, omega_vec, sky_mask, diffuse_horiz_used, diffuse_irradiance, unoccluded_diffuse);
}

HIPATIA_EXPORT int hipatia_diffuse_anisotropic_run(
    int32_t N,
    int32_t P,
    int32_t T,
    const float* cell_normals_enu,
    const double* patch_az_rad,
    const double* patch_elev_rad,
    const double* patch_area_fraction,
    const float* tau_matrix,
    const float* diffuse_horiz,
    const float* direct_horiz,
    const float* solar_az_deg,
    const float* solar_elev_deg,
    double min_solar_elevation,
    float* diffuse_irradiance,
    float* unoccluded_diffuse
) {
    int rank = 0, world_size = 1;
    hipatia_mpi::ensure_initialized(rank, world_size);
    return run_diffuse_anisotropic_c(
        N, P, T,
        cell_normals_enu, patch_az_rad, patch_elev_rad, patch_area_fraction,
        tau_matrix, diffuse_horiz, direct_horiz, solar_az_deg, solar_elev_deg,
        min_solar_elevation, diffuse_irradiance, unoccluded_diffuse
    );
}

HIPATIA_EXPORT int hipatia_mpi_finalize(void) {
    int i = 0, f = 0;
    MPI_Initialized(&i);
    MPI_Finalized(&f);
    if (i && !f) MPI_Finalize();
    return 0;
}
