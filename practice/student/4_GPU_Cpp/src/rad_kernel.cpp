#include "rad_kernel.h"
#include "cuda_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if !defined(_OPENMP) && !defined(_MSC_VER)
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

/**
 * Inversión Gauss-Jordan con pivoteo parcial en precisión doble (double) para máxima estabilidad.
 * Sin saltos `break` fuera de constructos OpenMP para compatibilidad estricta con GCC y MSVC /openmp.
 */
static bool invert_double_matrix(int n, const double* A, double* inv) {
    const size_t w = 2 * (size_t)n;
    std::vector<double> aug((size_t)n * w);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[(size_t)i * w + j] = A[(size_t)i * n + j];
            aug[(size_t)i * w + (n + j)] = (i == j) ? 1.0 : 0.0;
        }
    }

    const int w_i = (int)w;
    bool singular = false;

#pragma omp parallel if(n >= 512)
    {
        for (int col = 0; col < n; ++col) {
#pragma omp single
            {
                if (!singular) {
                    int pivot_row = col;
                    double max_val = std::fabs(aug[(size_t)col * w + col]);
                    for (int r = col + 1; r < n; ++r) {
                        double val = std::fabs(aug[(size_t)r * w + col]);
                        if (val > max_val) {
                            max_val = val;
                            pivot_row = r;
                        }
                    }

                    if (max_val < 1e-15) {
                        singular = true;
                    } else {
                        if (pivot_row != col) {
                            for (int k = 0; k < w_i; ++k) {
                                std::swap(aug[(size_t)col * w + k], aug[(size_t)pivot_row * w + k]);
                            }
                        }

                        double* row_p = &aug[(size_t)col * w];
                        const double inv_pivot = 1.0 / row_p[col];
                        for (int k = col; k < w_i; ++k) {
                            row_p[k] *= inv_pivot;
                        }
                    }
                }
            } // barrera implícita al final de single

            const double* row_c = &aug[(size_t)col * w];

#pragma omp for schedule(static)
            for (int r = 0; r < n; ++r) {
                if (singular || r == col) continue;
                double* __restrict row_r = &aug[(size_t)r * w];
                const double factor = row_r[col];
                if (std::fabs(factor) > 1e-18) {
                    const double* __restrict pc = row_c;
                    for (int k = col; k < w_i; ++k) {
                        row_r[k] -= factor * pc[k];
                    }
                }
            } // barrera implícita al final de for
        }
    }

    if (singular) return false;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inv[(size_t)i * n + j] = aug[(size_t)i * w + (n + j)];
        }
    }

    return true;
}

int run_reflected_irradiance_c(
    int32_t N,
    int32_t T,
    const float* reflectivities,
    const float* view_factors,
    const float* beam_irradiance,
    const float* diffuse_irradiance,
    float* reflected_irradiance
) {
    if (!reflectivities || !view_factors || !beam_irradiance || !diffuse_irradiance || !reflected_irradiance) {
        return -1;
    }

    const size_t Nz = (size_t)N;
    const size_t Tz = (size_t)T;

    // 1. Construir matriz A = I - diag(rho) * VF en double (row-major contiguo)
    std::vector<double> A(Nz * Nz);
#pragma omp parallel for schedule(static) if(N >= 256)
    for (int i = 0; i < N; ++i) {
        const double rho_i = reflectivities[i];
        const float* __restrict vf_row = &view_factors[(size_t)i * N];
        double* __restrict a_row = &A[(size_t)i * N];
        for (int j = 0; j < N; ++j) {
            a_row[j] = ((i == j) ? 1.0 : 0.0) - rho_i * (double)vf_row[j];
        }
    }

    // 2. Invertir A una sola vez O(N^3) en precisión doble
    std::vector<double> A_inv(Nz * Nz);
    if (!invert_double_matrix(N, A.data(), A_inv.data())) {
        return -2;
    }
    std::vector<double>().swap(A);

    // 3. Detectar pasos horarios diurnos (RHS(k,t) = (beam+diffuse)*rho(k) > 0) y compactar rhs_day en double
    std::vector<uint8_t> has_rad(Tz, 0);
    for (int k = 0; k < N; ++k) {
        const float* b_row = &beam_irradiance[(size_t)k * T];
        const float* d_row = &diffuse_irradiance[(size_t)k * T];
        const double rho_k = (double)reflectivities[k];
        for (int t = 0; t < T; ++t) {
            double r = ((double)b_row[t] + (double)d_row[t]) * rho_k;
            if (r > 0.0) has_rad[t] = 1;
        }
    }

    std::vector<int32_t> day_idx;
    day_idx.reserve(Tz);
    for (int32_t t = 0; t < T; ++t) {
        if (has_rad[t]) day_idx.push_back(t);
    }
    const size_t T_day = day_idx.size();

    std::fill(reflected_irradiance, reflected_irradiance + Nz * Tz, 0.0f);
    if (T_day == 0) {
        return 0;
    }

    std::vector<double> rhs_day(Nz * T_day);
#pragma omp parallel for schedule(static) if(N >= 256)
    for (int k = 0; k < N; ++k) {
        const float* __restrict b_row = &beam_irradiance[(size_t)k * T];
        const float* __restrict d_row = &diffuse_irradiance[(size_t)k * T];
        const float rho_k = reflectivities[k];
        double* __restrict rd_row = &rhs_day[(size_t)k * T_day];
        for (size_t td = 0; td < T_day; ++td) {
            const int32_t t = day_idx[td];
            rd_row[td] = (double)((b_row[t] + d_row[t]) * rho_k);
        }
    }

    // 4. Camino acelerado GPU CUDA: M = VF * A_inv (FP64) + out_day = M * rhs_day (FP64)
#if USE_CUDA
    if (gpu_is_available()) {
        const int rc_gpu = cuda_rad_matmul_and_propagate(
            N,
            T,
            static_cast<int32_t>(T_day),
            view_factors,
            A_inv.data(),
            rhs_day.data(),
            day_idx.data(),
            reflected_irradiance
        );
        if (rc_gpu == 0) {
            return 0;
        }
        // Si fallara en GPU, limpiar buffer de salida antes de ejecutar el fallback CPU OpenMP
        std::fill(reflected_irradiance, reflected_irradiance + Nz * Tz, 0.0f);
    }
#endif

    // 5. Fallback CPU OpenMP: M = VF * A_inv (FP64) + SAXPY x4 (FP64) antes del cast final a float
    std::vector<double> M(Nz * Nz, 0.0);
#pragma omp parallel for schedule(dynamic, 16) if(N >= 256)
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double vf_ik = (double)view_factors[(size_t)i * N + k];
            if (std::fabs(vf_ik) > 1e-12) {
                const double* a_row = &A_inv[(size_t)k * N];
                double* m_row = &M[(size_t)i * N];
                for (int j = 0; j < N; ++j) {
                    m_row[j] += vf_ik * a_row[j];
                }
            }
        }
    }
    std::vector<double>().swap(A_inv);

#pragma omp parallel
    {
        std::vector<double> out_i(T_day, 0.0);

#pragma omp for schedule(guided)
        for (int i = 0; i < N; ++i) {
            double* __restrict o = out_i.data();
            std::fill(out_i.begin(), out_i.end(), 0.0);
            const double* m_row = &M[(size_t)i * N];

            int k = 0;
            for (; k + 4 <= N; k += 4) {
                const double m0 = m_row[k + 0];
                const double m1 = m_row[k + 1];
                const double m2 = m_row[k + 2];
                const double m3 = m_row[k + 3];
                const double* __restrict r0 = &rhs_day[(size_t)(k + 0) * T_day];
                const double* __restrict r1 = &rhs_day[(size_t)(k + 1) * T_day];
                const double* __restrict r2 = &rhs_day[(size_t)(k + 2) * T_day];
                const double* __restrict r3 = &rhs_day[(size_t)(k + 3) * T_day];
                for (size_t td = 0; td < T_day; ++td) {
                    o[td] += m0 * r0[td] + m1 * r1[td]
                           + m2 * r2[td] + m3 * r3[td];
                }
            }
            for (; k < N; ++k) {
                const double m0 = m_row[k];
                const double* __restrict r0 = &rhs_day[(size_t)k * T_day];
                for (size_t td = 0; td < T_day; ++td) {
                    o[td] += m0 * r0[td];
                }
            }

            float* dst = &reflected_irradiance[(size_t)i * T];
            for (size_t td = 0; td < T_day; ++td) {
                dst[day_idx[td]] = (float)o[td];
            }
        }
    }

    return 0;
}

int run_diffuse_isotropic_c(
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
    if (!cell_normals || !patch_dirs || !tau_matrix || !omega_vec || !sky_mask ||
        !diffuse_horiz_used || !diffuse_irradiance || !unoccluded_diffuse) {
        return -1;
    }

#if USE_CUDA
    if (gpu_is_available()) {
        if (cuda_diffuse_isotropic(
                N, P, T,
                cell_normals, patch_dirs, tau_matrix, omega_vec, sky_mask,
                diffuse_horiz_used, diffuse_irradiance, unoccluded_diffuse
            ) == 0) {
            return 0;
        }
    }
#endif

    std::vector<double> vf_sky_occ(N, 0.0);
    std::vector<double> vf_sky_unocc(N, 0.0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double nx = (double)cell_normals[(size_t)i * 3 + 0];
        double ny = (double)cell_normals[(size_t)i * 3 + 1];
        double nz = (double)cell_normals[(size_t)i * 3 + 2];

        double sum_occ = 0.0;
        double sum_unocc = 0.0;

        for (int p = 0; p < P; ++p) {
            double px = (double)patch_dirs[(size_t)p * 3 + 0];
            double py = (double)patch_dirs[(size_t)p * 3 + 1];
            double pz = (double)patch_dirs[(size_t)p * 3 + 2];

            double dot = nx * px + ny * py + nz * pz;
            double cos_theta = (dot > 0.0) ? dot : 0.0;

            double w = (double)omega_vec[p];
            double tau = (double)tau_matrix[(size_t)i * P + p];

            sum_occ += cos_theta * tau * w;
            if (sky_mask[p]) {
                sum_unocc += cos_theta * w;
            }
        }

        vf_sky_occ[i] = sum_occ;
        vf_sky_unocc[i] = sum_unocc;
    }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double vocc = vf_sky_occ[i];
        double vunocc = vf_sky_unocc[i];
        float* diff_row = &diffuse_irradiance[(size_t)i * T];
        float* unocc_row = &unoccluded_diffuse[(size_t)i * T];

        for (int t = 0; t < T; ++t) {
            double d_horiz = (double)diffuse_horiz_used[t];
            diff_row[t] = (float)(vocc * d_horiz);
            unocc_row[t] = (float)(vunocc * d_horiz);
        }
    }

    return 0;
}
