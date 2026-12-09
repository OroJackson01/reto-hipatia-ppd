#include "view_kernel.h"
#include "cuda_kernels.h"
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

#if !defined(_OPENMP) && !defined(_MSC_VER)
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

namespace {
struct RayHit {
    int32_t patch;
    int32_t surf;
    int32_t cand_idx;
    int32_t obs;
    double t;
};
} // namespace

int run_view_ray_tracing_c(
    const ViewRayTracingInputs* in,
    int32_t* out_labels,
    double* out_tau
) {
    if (!in || !out_labels || !out_tau) return -1;

#if USE_CUDA
    if (gpu_is_available()) {
        const int32_t n_cells_rt = in->n_cells;
        const int32_t total_cands = in->cand_offsets[n_cells_rt];
        bool already_sorted = true;
        for (int32_t i = 0; i < n_cells_rt && already_sorted; ++i) {
            const int32_t cs = in->cand_offsets[i];
            const int32_t ce = in->cand_offsets[i + 1];
            for (int32_t c = cs + 1; c < ce; ++c) {
                if (in->cell_surface[in->cand_cells[c]] < in->cell_surface[in->cand_cells[c - 1]]) {
                    already_sorted = false;
                    break;
                }
            }
        }

        int rc_gpu = -1;
        if (already_sorted || total_cands <= 0) {
            rc_gpu = cuda_view_ray_tracing(
                in,
                in->cand_cells,
                in->cand_min_inc,
                in->cand_max_inc,
                in->cand_az_min,
                in->cand_az_max,
                in->cand_az_wrap,
                out_labels,
                out_tau
            );
        } else {
            const size_t tc = static_cast<size_t>(total_cands);
            std::vector<int32_t> perm(tc);
            std::iota(perm.begin(), perm.end(), 0);
#pragma omp parallel for schedule(dynamic, 16)
            for (int32_t i = 0; i < n_cells_rt; ++i) {
                const int32_t cs = in->cand_offsets[i];
                const int32_t ce = in->cand_offsets[i + 1];
                std::stable_sort(perm.begin() + cs, perm.begin() + ce, [&](int32_t a, int32_t b) {
                    return in->cell_surface[in->cand_cells[a]] < in->cell_surface[in->cand_cells[b]];
                });
            }
            std::vector<int32_t> s_cells(tc);
            std::vector<double> s_min_inc(tc), s_max_inc(tc), s_az_min(tc), s_az_max(tc);
            std::vector<uint8_t> s_wrap(tc);
            for (size_t k = 0; k < tc; ++k) {
                const int32_t p_idx = perm[k];
                s_cells[k] = in->cand_cells[p_idx];
                s_min_inc[k] = in->cand_min_inc[p_idx];
                s_max_inc[k] = in->cand_max_inc[p_idx];
                s_az_min[k] = in->cand_az_min[p_idx];
                s_az_max[k] = in->cand_az_max[p_idx];
                s_wrap[k] = in->cand_az_wrap[p_idx];
            }
            rc_gpu = cuda_view_ray_tracing(
                in,
                s_cells.data(),
                s_min_inc.data(),
                s_max_inc.data(),
                s_az_min.data(),
                s_az_max.data(),
                s_wrap.data(),
                out_labels,
                out_tau
            );
        }
        if (rc_gpu == 0) {
            return 0;
        }
    }
#endif

    // Fallback en CPU OpenMP en precisión doble (FP64)
    const int32_t n_cells = in->n_cells;
    const int32_t n_patches = in->n_patches;
    const int32_t n_bands = in->n_bands;
    const int32_t n_tri_max = in->n_tri_max;

    const double tol = 1e-6;
    const double tri_tol = 1e-7;

#pragma omp parallel
    {
        std::vector<RayHit> hits;
        hits.reserve(256);

#pragma omp for schedule(dynamic, 16)
        for (int32_t origin_idx = 0; origin_idx < n_cells; ++origin_idx) {
            int32_t* labels = out_labels + (size_t)origin_idx * n_patches;
            double* tau = out_tau + (size_t)origin_idx * n_patches;
            const uint8_t* front = in->is_front + (size_t)origin_idx * n_patches;

            if (in->shared_wall_cells[origin_idx]) {
                for (int32_t p = 0; p < n_patches; ++p) {
                    labels[p] = -2;
                    tau[p] = 0.0;
                }
                continue;
            }

            const int32_t touching = in->contact_cell[origin_idx];
            const bool has_contact = (touching >= 0);
            if (has_contact) {
                const double tau_touch = in->cell_tau[touching];
                for (int32_t p = 0; p < n_patches; ++p) {
                    if (front[p]) {
                        labels[p] = touching;
                        tau[p] *= tau_touch;
                    }
                }
            }

            const int32_t c_start = in->cand_offsets[origin_idx];
            const int32_t c_end = in->cand_offsets[origin_idx + 1];
            if (c_start >= c_end) continue;

            const double ox = in->cell_origins[(size_t)origin_idx * 3 + 0];
            const double oy = in->cell_origins[(size_t)origin_idx * 3 + 1];
            const double oz = in->cell_origins[(size_t)origin_idx * 3 + 2];

            hits.clear();

            for (int32_t c = c_start; c < c_end; ++c) {
                const int32_t obs = in->cand_cells[c];
                const int32_t surf = in->cell_surface[obs];
                const double nx = in->surface_normals[(size_t)surf * 3 + 0];
                const double ny = in->surface_normals[(size_t)surf * 3 + 1];
                const double nz = in->surface_normals[(size_t)surf * 3 + 2];
                const double h = nx * ox + ny * oy + nz * oz - in->plane_offset[surf];

                const double min_inc = in->cand_min_inc[c];
                const double max_inc = in->cand_max_inc[c];
                const double az_min = in->cand_az_min[c];
                const double az_max = in->cand_az_max[c];
                const bool wrap = (in->cand_az_wrap[c] != 0);

                const int32_t b0 = (int32_t)(std::lower_bound(in->band_elevation, in->band_elevation + n_bands, min_inc - tol) - in->band_elevation);
                const int32_t b1 = (int32_t)(std::upper_bound(in->band_elevation, in->band_elevation + n_bands, max_inc + tol) - in->band_elevation);

                for (int32_t b = b0; b < b1; ++b) {
                    const int32_t bs = in->band_start[b];
                    const int32_t be = in->band_end[b];
                    const double kmin = (double)b * 10.0 + az_min;
                    const double kmax = (double)b * 10.0 + az_max;

                    int32_t r1_s, r1_e, r2_s, r2_e;
                    if (wrap) {
                        r1_s = bs;
                        r1_e = (int32_t)(std::upper_bound(in->band_key + bs, in->band_key + be, kmin + tol) - in->band_key);
                        r2_s = (int32_t)(std::lower_bound(in->band_key + r1_e, in->band_key + be, kmax - tol) - in->band_key);
                        r2_e = be;
                    } else {
                        r1_s = (int32_t)(std::lower_bound(in->band_key + bs, in->band_key + be, kmin - tol) - in->band_key);
                        r1_e = (int32_t)(std::upper_bound(in->band_key + bs, in->band_key + be, kmax + tol) - in->band_key);
                        r2_s = 0;
                        r2_e = 0;
                    }

                    auto check_run = [&](int32_t rs, int32_t re) {
                        for (int32_t q = rs; q < re; ++q) {
                            const int32_t p = in->patch_order[q];
                            if (!front[p]) continue;
                            const double ax = in->a_all[(size_t)p * 3 + 0];
                            const double ay = in->a_all[(size_t)p * 3 + 1];
                            const double az = in->a_all[(size_t)p * 3 + 2];
                            const double a_dot_n = ax * nx + ay * ny + az * nz;
                            if (a_dot_n >= -1e-10) continue;

                            const double t = h / (-a_dot_n);
                            const double px = ox + t * ax;
                            const double py = oy + t * ay;
                            const double pz = oz + t * az;

                            bool hit = false;
                            const size_t tri_base = (size_t)obs * n_tri_max;
                            for (int32_t tr = 0; tr < n_tri_max; ++tr) {
                                const size_t idx = tri_base + tr;
                                if (!in->tri_valid[idx]) continue;
                                const double wx = px - in->tri_vertex[idx * 3 + 0];
                                const double wy = py - in->tri_vertex[idx * 3 + 1];
                                const double wz = pz - in->tri_vertex[idx * 3 + 2];
                                const double ux = in->tri_edge_u[idx * 3 + 0];
                                const double uy = in->tri_edge_u[idx * 3 + 1];
                                const double uz = in->tri_edge_u[idx * 3 + 2];
                                const double vx = in->tri_edge_v[idx * 3 + 0];
                                const double vy = in->tri_edge_v[idx * 3 + 1];
                                const double vz = in->tri_edge_v[idx * 3 + 2];
                                const double wu = wx * ux + wy * uy + wz * uz;
                                const double wv = wx * vx + wy * vy + wz * vz;
                                const double denom = in->tri_denominator[idx];
                                const double r = (in->tri_vv[idx] * wu - in->tri_uv[idx] * wv) / denom;
                                const double s = (in->tri_uu[idx] * wv - in->tri_uv[idx] * wu) / denom;
                                if (r >= -tri_tol && s >= -tri_tol && (r + s) <= 1.0 + tri_tol) {
                                    hit = true;
                                    break;
                                }
                            }
                            if (hit) {
                                hits.push_back({p, surf, c, obs, t});
                            }
                        }
                    };

                    check_run(r1_s, r1_e);
                    if (r2_e > r2_s) check_run(r2_s, r2_e);
                }
            }

            if (hits.empty()) continue;

            std::sort(hits.begin(), hits.end(), [](const RayHit& a, const RayHit& b) {
                if (a.patch != b.patch) return a.patch < b.patch;
                if (a.surf != b.surf) return a.surf < b.surf;
                return a.cand_idx < b.cand_idx;
            });

            int32_t prev_p = -1;
            int32_t prev_s = -1;
            int32_t best_obs = -1;
            double best_t = 0.0;
            for (size_t hi = 0; hi < hits.size(); ++hi) {
                const RayHit& ht = hits[hi];
                if (ht.patch == prev_p && ht.surf == prev_s) continue;
                tau[ht.patch] *= in->cell_tau[ht.obs];
                if (!has_contact) {
                    if (ht.patch != prev_p) {
                        if (prev_p >= 0) labels[prev_p] = best_obs;
                        best_obs = ht.obs;
                        best_t = ht.t;
                    } else if (ht.t < best_t) {
                        best_obs = ht.obs;
                        best_t = ht.t;
                    }
                }
                prev_p = ht.patch;
                prev_s = ht.surf;
            }
            if (!has_contact && prev_p >= 0) {
                labels[prev_p] = best_obs;
            }
        }
    }

    return 0;
}

int run_view_factors_c(
    int32_t n_cells,
    int32_t n_patches,
    const double* a_all,
    const double* patch_area_fraction,
    const double* cell_normals,
    const int32_t* vf_targets,
    float* out_view_factors
) {
    if (!a_all || !patch_area_fraction || !cell_normals || !vf_targets || !out_view_factors || n_cells <= 0) {
        return -1;
    }

#if USE_CUDA
    if (gpu_is_available()) {
        if (cuda_view_factors(n_cells, n_patches, a_all, patch_area_fraction, cell_normals, vf_targets, out_view_factors) == 0) {
            return 0;
        }
    }
#endif

    // Fallback en CPU OpenMP: contribuciones y reducción Sky/Sink en double (FP64)
    // y acumulación celda-celda idéntica a np.add.at de 0_Secuencial_Python.
    const int32_t cols = n_cells + 2;

#pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_cells; ++i) {
        const double nx = cell_normals[(size_t)i * 3 + 0];
        const double ny = cell_normals[(size_t)i * 3 + 1];
        const double nz = cell_normals[(size_t)i * 3 + 2];
        const int32_t* __restrict tgt_row = vf_targets + (size_t)i * n_patches;
        float* __restrict vf_row = out_view_factors + (size_t)i * cols;
        std::fill(vf_row, vf_row + cols, 0.0f);
        double sum_sink = 0.0;
        double sum_sky = 0.0;

        for (int32_t p = 0; p < n_patches; ++p) {
            const int32_t tgt = tgt_row[p];
            if (tgt < 0) continue;
            const double dot = a_all[(size_t)p * 3 + 0] * nx
                             + a_all[(size_t)p * 3 + 1] * ny
                             + a_all[(size_t)p * 3 + 2] * nz;
            if (dot > 0.0) {
                const double contrib = 4.0 * patch_area_fraction[p] * dot;
                if (tgt == n_cells) {
                    sum_sink += contrib;
                } else if (tgt == n_cells + 1) {
                    sum_sky += contrib;
                } else if (tgt < n_cells) {
                    vf_row[tgt] += static_cast<float>(contrib);
                }
            }
        }

        vf_row[n_cells] = static_cast<float>(sum_sink);
        vf_row[n_cells + 1] = static_cast<float>(sum_sky);
    }

    return 0;
}
