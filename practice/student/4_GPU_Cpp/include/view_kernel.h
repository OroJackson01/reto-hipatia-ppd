#ifndef VIEW_KERNEL_H
#define VIEW_KERNEL_H

#include <cstdint>

struct ViewRayTracingInputs {
    int32_t n_cells;
    int32_t n_patches;
    int32_t n_surfaces;
    int32_t n_bands;
    int32_t n_tri_max;

    const double* a_all;              // n_patches * 3
    const int32_t* patch_order;       // n_patches
    const int32_t* band_start;        // n_bands
    const int32_t* band_end;          // n_bands
    const double* band_elevation;     // n_bands
    const double* band_key;           // n_patches

    const int32_t* cell_surface;      // n_cells
    const double* surface_normals;    // n_surfaces * 3
    const double* plane_offset;       // n_surfaces
    const double* cell_tau;           // n_cells
    const double* cell_origins;       // n_cells * 3
    const uint8_t* shared_wall_cells; // n_cells
    const int32_t* contact_cell;      // n_cells
    const uint8_t* is_front;          // n_cells * n_patches

    const double* tri_vertex;         // n_cells * n_tri_max * 3
    const double* tri_edge_u;         // n_cells * n_tri_max * 3
    const double* tri_edge_v;         // n_cells * n_tri_max * 3
    const double* tri_uu;             // n_cells * n_tri_max
    const double* tri_uv;             // n_cells * n_tri_max
    const double* tri_vv;             // n_cells * n_tri_max
    const double* tri_denominator;    // n_cells * n_tri_max
    const uint8_t* tri_valid;         // n_cells * n_tri_max

    const int32_t* cand_offsets;      // n_cells + 1
    const int32_t* cand_cells;        // total_cands
    const double* cand_min_inc;       // total_cands
    const double* cand_max_inc;       // total_cands
    const double* cand_az_min;        // total_cands
    const double* cand_az_max;        // total_cands
    const uint8_t* cand_az_wrap;      // total_cands
};

int run_view_ray_tracing_c(
    const ViewRayTracingInputs* in,
    int32_t* out_labels,
    double* out_tau
);

int run_view_factors_c(
    int32_t n_cells,
    int32_t n_patches,
    const double* a_all,
    const double* patch_area_fraction,
    const double* cell_normals,
    const int32_t* vf_targets,
    float* out_view_factors
);

#endif // VIEW_KERNEL_H
