#include "rad_kernel.h"
#include <cmath>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#  include <omp.h>
#endif

/**
 * Inversión Gauss-Jordan con pivoteo parcial en precisión doble (double) para máxima estabilidad.
 */
static bool invert_double_matrix(int n, const double* A, double* inv) {
    std::vector<double> aug(n * 2 * n);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[i * 2 * n + j] = A[i * n + j];
            aug[i * 2 * n + (n + j)] = (i == j) ? 1.0 : 0.0;
        }
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double max_val = std::fabs(aug[col * 2 * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double val = std::fabs(aug[r * 2 * n + col]);
            if (val > max_val) {
                max_val = val;
                pivot_row = r;
            }
        }

        if (max_val < 1e-15) {
            return false;
        }

        if (pivot_row != col) {
            for (int k = 0; k < 2 * n; ++k) {
                std::swap(aug[col * 2 * n + k], aug[pivot_row * 2 * n + k]);
            }
        }

        double pivot = aug[col * 2 * n + col];
        double inv_pivot = 1.0 / pivot;
        for (int k = 0; k < 2 * n; ++k) {
            aug[col * 2 * n + k] *= inv_pivot;
        }

        for (int r = 0; r < n; ++r) {
            if (r != col) {
                double factor = aug[r * 2 * n + col];
                if (std::fabs(factor) > 1e-18) {
                    for (int k = 0; k < 2 * n; ++k) {
                        aug[r * 2 * n + k] -= factor * aug[col * 2 * n + k];
                    }
                }
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inv[i * n + j] = aug[i * 2 * n + (n + j)];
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

    // 1. Construir matriz A = I - diag(rho) * VF en double
    std::vector<double> A(N * N);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double rho_i = reflectivities[i];
        for (int j = 0; j < N; ++j) {
            double vf_val = view_factors[i * N + j];
            A[i * N + j] = ((i == j) ? 1.0 : 0.0) - rho_i * vf_val;
        }
    }

    // 2. Invertir A una sola vez O(N^3)
    std::vector<double> A_inv(N * N);
    if (!invert_double_matrix(N, A.data(), A_inv.data())) {
        return -2;
    }

    // 3. Precomputar matriz de acoplamiento óptico M = VF * A_inv (N x N)
    std::vector<double> M(N * N, 0.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            double vf_ik = view_factors[i * N + k];
            if (std::fabs(vf_ik) > 1e-12) {
                const double* a_row = &A_inv[k * N];
                for (int j = 0; j < N; ++j) {
                    M[i * N + j] += vf_ik * a_row[j];
                }
            }
        }
    }

    // 4. Precalcular RHS(k, t) = (beam(k,t) + diffuse(k,t)) * rho(k) para todos los t
    //    y detectar qué timesteps tienen radiación (máscara booleana)
    std::vector<double> rhs_all((size_t)N * T, 0.0);
    std::vector<bool> has_rad(T, false);

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        bool any = false;
        for (int k = 0; k < N; ++k) {
            float b = beam_irradiance[k * T + t];
            float d = diffuse_irradiance[k * T + t];
            double r = (double)(b + d) * (double)reflectivities[k];
            rhs_all[(size_t)k * T + t] = r;
            if (r > 1e-7) any = true;
        }
        has_rad[t] = any;
    }

    // 5. Producto matricial M * RHS por timestep, en paralelo sobre t
    //    reflected(i, t) = sum_k M(i, k) * rhs(k, t)
    // Cada hilo trabaja en un subconjunto de t → sin condiciones de carrera
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t) {
        if (!has_rad[t]) {
            for (int i = 0; i < N; ++i)
                reflected_irradiance[i * T + t] = 0.0f;
            continue;
        }
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            const double* m_row = &M[i * N];
            for (int k = 0; k < N; ++k) {
                sum += m_row[k] * rhs_all[(size_t)k * T + t];
            }
            reflected_irradiance[i * T + t] = (float)sum;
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

    std::vector<float> vf_sky_occ(N, 0.0f);
    std::vector<float> vf_sky_unocc(N, 0.0f);

    // Calcular factores de visión hacia el cielo por celda
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float nx = cell_normals[i * 3 + 0];
        float ny = cell_normals[i * 3 + 1];
        float nz = cell_normals[i * 3 + 2];

        double sum_occ = 0.0;
        double sum_unocc = 0.0;

        for (int p = 0; p < P; ++p) {
            float px = patch_dirs[p * 3 + 0];
            float py = patch_dirs[p * 3 + 1];
            float pz = patch_dirs[p * 3 + 2];

            float dot = nx * px + ny * py + nz * pz;
            float cos_theta = (dot > 0.0f) ? dot : 0.0f;

            float w = omega_vec[p];
            float tau = tau_matrix[i * P + p];

            sum_occ += (double)(cos_theta * tau * w);
            if (sky_mask[p]) {
                sum_unocc += (double)(cos_theta * w);
            }
        }

        vf_sky_occ[i] = (float)sum_occ;
        vf_sky_unocc[i] = (float)sum_unocc;
    }

    // Difusión horaria = vf * diffuse_horiz_used
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float vocc = vf_sky_occ[i];
        float vunocc = vf_sky_unocc[i];
        float* diff_row = &diffuse_irradiance[i * T];
        float* unocc_row = &unoccluded_diffuse[i * T];

        for (int t = 0; t < T; ++t) {
            float d_horiz = diffuse_horiz_used[t];
            diff_row[t] = vocc * d_horiz;
            unocc_row[t] = vunocc * d_horiz;
        }
    }

    return 0;
}
