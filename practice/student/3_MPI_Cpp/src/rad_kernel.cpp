#include "rad_kernel.h"
#include "hipatia_mpi.h"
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

    int rank = 0, world_size = 1;
    hipatia_mpi::ensure_initialized(rank, world_size);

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

    // 4. Reparto híbrido MPI del dominio temporal [t_start, t_end)
    int base_T = T / world_size;
    int rem_T = T % world_size;
    int t_start = rank * base_T + std::min(rank, rem_T);
    int local_T = base_T + (rank < rem_T ? 1 : 0);

    // Precalcular RHS(t_local, k) = (beam(k,t) + diffuse(k,t)) * rho(k) solo para [t_start, t_end)
    std::vector<double> rhs_local((size_t)local_T * N, 0.0);
    std::vector<uint8_t> has_rad_local(local_T, 0);

    #pragma omp parallel for schedule(static)
    for (int lt = 0; lt < local_T; ++lt) {
        int t = t_start + lt;
        bool any = false;
        double* rhs_row = &rhs_local[(size_t)lt * N];
        for (int k = 0; k < N; ++k) {
            float b = beam_irradiance[(size_t)k * T + t];
            float d = diffuse_irradiance[(size_t)k * T + t];
            double r = (double)(b + d) * (double)reflectivities[k];
            rhs_row[k] = r;
            if (r > 1e-7) any = true;
        }
        has_rad_local[lt] = any ? 1 : 0;
    }

    if (world_size == 1) {
        // Sin sobrecoste MPI: escribir directamente en layout (N x T)
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
            if (!has_rad_local[t]) {
                for (int i = 0; i < N; ++i)
                    reflected_irradiance[(size_t)i * T + t] = 0.0f;
                continue;
            }
            const double* rhs_row = &rhs_local[(size_t)t * N];
            for (int i = 0; i < N; ++i) {
                double sum = 0.0;
                const double* m_row = &M[i * N];
                for (int k = 0; k < N; ++k) {
                    sum += m_row[k] * rhs_row[k];
                }
                reflected_irradiance[(size_t)i * T + t] = (float)sum;
            }
        }
        return 0;
    }

    // 5. Con MPI: calcular en buffer contiguo local (local_T x N) con OpenMP
    std::vector<float> local_out((size_t)local_T * N, 0.0f);

    #pragma omp parallel for schedule(static)
    for (int lt = 0; lt < local_T; ++lt) {
        if (!has_rad_local[lt]) continue;
        const double* rhs_row = &rhs_local[(size_t)lt * N];
        float* out_row = &local_out[(size_t)lt * N];
        for (int i = 0; i < N; ++i) {
            double sum = 0.0;
            const double* m_row = &M[i * N];
            for (int k = 0; k < N; ++k) {
                sum += m_row[k] * rhs_row[k];
            }
            out_row[i] = (float)sum;
        }
    }

    // 6. Reunir todos los bloques temporales (T x N) en todos los procesos con MPI_Allgatherv
    std::vector<int> recvcounts(world_size);
    std::vector<int> displs(world_size);
    int offset = 0;
    for (int r = 0; r < world_size; ++r) {
        int r_T = base_T + (r < rem_T ? 1 : 0);
        recvcounts[r] = r_T * N;
        displs[r] = offset;
        offset += recvcounts[r];
    }

    std::vector<float> all_out((size_t)T * N);
    MPI_Allgatherv(
        local_out.data(),
        local_T * N,
        MPI_FLOAT,
        all_out.data(),
        recvcounts.data(),
        displs.data(),
        MPI_FLOAT,
        MPI_COMM_WORLD
    );

    // 7. Transponer (T x N) -> (N x T) en paralelo para cumplir el contrato de salida
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float* dst_row = &reflected_irradiance[(size_t)i * T];
        for (int t = 0; t < T; ++t) {
            dst_row[t] = all_out[(size_t)t * N + i];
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
