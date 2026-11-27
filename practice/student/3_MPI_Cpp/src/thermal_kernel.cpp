#include "thermal_kernel.h"
#include "hipatia_mpi.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#  include <omp.h>
#endif

// Constantes físicas del simulador Hipatia
static const double CTE_SIGMA = 5.67e-8;
static const double CTE_KELVIN = 273.15;

/**
 * Inversión de matriz general N x N mediante eliminación de Gauss-Jordan con pivoteo parcial.
 * Complejidad: O(N^3). Se ejecuta una sola vez al inicio de la simulación.
 */
static bool invert_matrix_gauss_jordan(int n, const double* A, double* inv) {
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

int run_thermal_model_c(const ThermalInputsPlanar* in, ThermalOutputsPlanar* out) {
    if (!in || !out) return -1;

    int rank = 0, world_size = 1;
    hipatia_mpi::ensure_initialized(rank, world_size);

    const int N = in->number_cells;
    const int T = in->number_steps;
    const int num_roots = in->number_roots;
    const int num_coeff = in->number_coeff;

    const double hc_i = in->indoor_convective_coeff;
    const double hc_o = in->outdoor_convective_coeff;

    // Control de crossover híbrido: solo distribuir por MPI si world_size > 1 y N >= 64
    const bool use_mpi = (world_size > 1 && N >= 64);

    int j_start = 0;
    int j_end = N;
    int local_N = N;
    std::vector<int> counts(world_size, 0);
    std::vector<int> displs(world_size, 0);

    if (use_mpi) {
        int base_N = N / world_size;
        int rem_N = N % world_size;
        int off = 0;
        for (int r = 0; r < world_size; ++r) {
            counts[r] = base_N + (r < rem_N ? 1 : 0);
            displs[r] = off;
            off += counts[r];
        }
        j_start = displs[rank];
        local_N = counts[rank];
        j_end = j_start + local_N;
    }

    // 1. Precomputar matriz F = FF * (eps[:, None] - 1.0) + I
    std::vector<double> F(N * N);
    std::vector<double> FF_row_sums(N, 0.0);

    #pragma omp parallel for schedule(static) if(N >= 64)
    for (int i = 0; i < N; ++i) {
        double eps_minus_1 = in->emissivity[i] - 1.0;
        double row_sum = 0.0;
        for (int j = 0; j < N; ++j) {
            double ff_val = in->view_factor_matrix[i * N + j];
            row_sum += ff_val;
            F[i * N + j] = ff_val * eps_minus_1 + ((i == j) ? 1.0 : 0.0);
        }
        FF_row_sums[i] = row_sum;
    }

    // Invertir F una única vez O(N^3)
    std::vector<double> F_inv(N * N);
    if (!invert_matrix_gauss_jordan(N, F.data(), F_inv.data())) {
        return -2;
    }

    // Buffers temporales reutilizados en cada paso horario
    std::vector<double> history_indoor(N, 0.0);
    std::vector<double> history_outdoor(N, 0.0);
    std::vector<double> old_outdoor_iter(N, 0.0);
    std::vector<double> old_indoor_iter(N, 0.0);
    std::vector<double> relative_error_outdoor(N, 0.0);
    std::vector<double> relative_error_indoor(N, 0.0);

    std::vector<double> Ebs_o(N, 0.0);
    std::vector<double> J(N, 0.0);
    std::vector<double> FF_J(N, 0.0);

    // Estados previos para los predictores de temperatura
    std::vector<double> temp_old(N, in->outdoor_air_temperature[0]);
    std::vector<double> temp_old_old(N, in->outdoor_air_temperature[0]);
    std::vector<double> temp_indoor_old(N, in->indoor_air_temperature[0]);
    std::vector<double> temp_indoor_old_old(N, in->indoor_air_temperature[0]);

    // Buffers para empaquetado de sincronización MPI al final de cada step
    std::vector<double> send_step_buf;
    std::vector<double> recv_step_buf;
    std::vector<int> step_counts;
    std::vector<int> step_displs;
    if (use_mpi) {
        send_step_buf.resize(7 * local_N);
        recv_step_buf.resize(7 * N);
        step_counts.resize(world_size);
        step_displs.resize(world_size);
        int off = 0;
        for (int r = 0; r < world_size; ++r) {
            step_counts[r] = 7 * counts[r];
            step_displs[r] = off;
            off += step_counts[r];
        }
    }

    // Bucle anual de simulación (T = 8761 pasos, dependencia secuencial estricta)
    for (int step = 0; step < T; ++step) {
        const double Tinf_o = in->outdoor_air_temperature[step];
        const double Tinf_i = in->indoor_air_temperature[step];

        // 1) Convolución CTF sobre el rango espacial asignado
        int h = (step < num_roots) ? step : num_roots;
        #pragma omp parallel for schedule(static) if(local_N >= 64)
        for (int j = j_start; j < j_end; ++j) {
            double sum_hi = 0.0;
            double sum_ho = 0.0;
            for (int k = 0; k < h; ++k) {
                int coeff_row = num_coeff - h + k;
                int hist_step = step - h + k;

                int c_idx = coeff_row * N + j;
                int h_idx = hist_step * N + j;

                double ca = in->coeff_a_ctf_flip[c_idx];
                double cb = in->coeff_b_ctf_flip[c_idx];
                double cc = in->coeff_c_ctf_flip[c_idx];
                double cd = in->coeff_d_ctf_flip[c_idx];

                double ti = out->temperature_indoor[h_idx];
                double to = out->temperature_outdoor[h_idx];
                double qi = out->heat_flux_indoor[h_idx];
                double qo = out->heat_flux_outdoor[h_idx];

                sum_hi += ca * ti - cb * to - cd * qi;
                sum_ho += cb * ti + cc * to - cd * qo;
            }
            history_indoor[j] = sum_hi;
            history_outdoor[j] = sum_ho;
        }

        // 2) Predictor lineal
        double* cur_temp_out = &out->temperature_outdoor[step * N];
        double* cur_temp_in = &out->temperature_indoor[step * N];
        double* cur_flux_out = &out->heat_flux_outdoor[step * N];
        double* cur_flux_in = &out->heat_flux_indoor[step * N];
        double* cur_rad_flux = &out->radiant_heat_flux[step * N];
        double* cur_long_rad = &out->long_radiant_heat_flux[step * N];
        double* cur_radiosity = &out->radiosity[step * N];

        #pragma omp parallel for schedule(static) if(local_N >= 64)
        for (int j = j_start; j < j_end; ++j) {
            cur_temp_out[j] = 2.0 * temp_old[j] - temp_old_old[j];
            old_outdoor_iter[j] = cur_temp_out[j];
            cur_temp_in[j] = 2.0 * temp_indoor_old[j] - temp_indoor_old_old[j];
            old_indoor_iter[j] = cur_temp_in[j];
        }

        bool converged = false;
        int iter_count = 0;

        // Bucle iterativo de punto fijo (hasta 100 iteraciones)
        for (int iter = 0; iter < 100; ++iter) {
            iter_count = iter + 1;

            // 3) Radiosidad de onda larga
            #pragma omp parallel for schedule(static) if(local_N >= 64)
            for (int j = j_start; j < j_end; ++j) {
                double Ts_o_K = cur_temp_out[j] + CTE_KELVIN;
                double Ts_o_K2 = Ts_o_K * Ts_o_K;
                double Ts_o_K4 = Ts_o_K2 * Ts_o_K2;
                Ebs_o[j] = CTE_SIGMA * in->emissivity[j] * Ts_o_K4
                         + in->sky_irradiance_eps[step * N + j]
                         + in->ground_irradiance_eps[step * N + j];
            }

            if (use_mpi) {
                MPI_Allgatherv(
                    MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                    Ebs_o.data(), counts.data(), displs.data(), MPI_DOUBLE,
                    MPI_COMM_WORLD
                );
            }

            // J = F_inv * Ebs_o
            #pragma omp parallel for schedule(static) if(local_N >= 64)
            for (int i = j_start; i < j_end; ++i) {
                double sum_J = 0.0;
                const double* row_ptr = &F_inv[i * N];
                for (int j = 0; j < N; ++j) {
                    sum_J += row_ptr[j] * Ebs_o[j];
                }
                J[i] = sum_J;
                cur_radiosity[i] = sum_J;
            }

            if (use_mpi) {
                MPI_Allgatherv(
                    MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
                    J.data(), counts.data(), displs.data(), MPI_DOUBLE,
                    MPI_COMM_WORLD
                );
            }

            // FF_J = FF * J
            #pragma omp parallel for schedule(static) if(local_N >= 64)
            for (int i = j_start; i < j_end; ++i) {
                double sum_ff = 0.0;
                const double* ff_row = &in->view_factor_matrix[i * N];
                for (int j = 0; j < N; ++j) {
                    sum_ff += ff_row[j] * J[j];
                }
                FF_J[i] = sum_ff;
                double qrdl = -(J[i] * FF_row_sums[i] - sum_ff);
                cur_long_rad[i] = qrdl;
                cur_rad_flux[i] = in->solar_global_irradiance[step * N + i] + qrdl;
            }

            // 4) Balance convectivo-radiativo y conducción CTF
            #pragma omp parallel for schedule(static) if(local_N >= 64)
            for (int j = j_start; j < j_end; ++j) {
                double ca0 = in->coeff_a0[j];
                double cb0 = in->coeff_b0[j];
                double cc0 = in->coeff_c0[j];

                double det = (ca0 + hc_i) * (cc0 - hc_o) + (cb0 * cb0);
                double A_val = cc0 - hc_o;
                double B_val = cb0;
                double C_val = -B_val;
                double D_val = ca0 + hc_i;

                double Tcr_o = Tinf_o + cur_rad_flux[j] / hc_o;
                double E_val = hc_i * Tinf_i - history_indoor[j];
                double F_val = -hc_o * Tcr_o - history_outdoor[j];

                double inv_det = 1.0 / det;
                double Ts_i = inv_det * (A_val * E_val + B_val * F_val);
                double Ts_o = inv_det * (C_val * E_val + D_val * F_val);

                cur_temp_in[j] = Ts_i;
                cur_temp_out[j] = Ts_o;
                cur_flux_in[j] = ca0 * Ts_i - cb0 * Ts_o + history_indoor[j];
                cur_flux_out[j] = cb0 * Ts_i + cc0 * Ts_o + history_outdoor[j];
            }

            // 5) Criterio de parada: error relativo < 0.05%
            bool local_all_converged = true;
            #pragma omp parallel for schedule(static) reduction(&:local_all_converged) if(local_N >= 64)
            for (int j = j_start; j < j_end; ++j) {
                double den_o = std::fabs(cur_temp_out[j]);
                if (den_o < 1e-10) den_o = 1e-10;
                double den_i = std::fabs(cur_temp_in[j]);
                if (den_i < 1e-10) den_i = 1e-10;

                double err_o = std::fabs(cur_temp_out[j] / den_o - old_outdoor_iter[j] / den_o) * 100.0;
                double err_i = std::fabs(cur_temp_in[j] / den_i - old_indoor_iter[j] / den_i) * 100.0;

                relative_error_outdoor[j] = err_o;
                relative_error_indoor[j] = err_i;

                if (err_o >= 0.05 || err_i >= 0.05) {
                    local_all_converged = false;
                }
            }

            int global_conv_flag = local_all_converged ? 1 : 0;
            if (use_mpi) {
                int local_flag = global_conv_flag;
                MPI_Allreduce(&local_flag, &global_conv_flag, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            }

            if (global_conv_flag) {
                converged = true;
                break;
            }

            for (int j = j_start; j < j_end; ++j) {
                old_outdoor_iter[j] = cur_temp_out[j];
                old_indoor_iter[j] = cur_temp_in[j];
            }
        }

        // Sincronizar las 7 salidas del paso horario entre todos los rangos para la historia CTF
        if (use_mpi) {
            for (int idx = 0; idx < local_N; ++idx) {
                int j = j_start + idx;
                send_step_buf[idx * 7 + 0] = cur_temp_in[j];
                send_step_buf[idx * 7 + 1] = cur_temp_out[j];
                send_step_buf[idx * 7 + 2] = cur_flux_in[j];
                send_step_buf[idx * 7 + 3] = cur_flux_out[j];
                send_step_buf[idx * 7 + 4] = cur_rad_flux[j];
                send_step_buf[idx * 7 + 5] = cur_long_rad[j];
                send_step_buf[idx * 7 + 6] = cur_radiosity[j];
            }
            MPI_Allgatherv(
                send_step_buf.data(), 7 * local_N, MPI_DOUBLE,
                recv_step_buf.data(), step_counts.data(), step_displs.data(), MPI_DOUBLE,
                MPI_COMM_WORLD
            );
            for (int j = 0; j < N; ++j) {
                cur_temp_in[j]   = recv_step_buf[j * 7 + 0];
                cur_temp_out[j]  = recv_step_buf[j * 7 + 1];
                cur_flux_in[j]   = recv_step_buf[j * 7 + 2];
                cur_flux_out[j]  = recv_step_buf[j * 7 + 3];
                cur_rad_flux[j]  = recv_step_buf[j * 7 + 4];
                cur_long_rad[j]  = recv_step_buf[j * 7 + 5];
                cur_radiosity[j] = recv_step_buf[j * 7 + 6];
            }
        }

        out->number_iterations[step] = iter_count;
        if (converged) {
            out->convergence_indoor[step] = 1;
            out->convergence_outdoor[step] = 1;
        } else {
            int local_in = 1, local_out = 1;
            for (int j = j_start; j < j_end; ++j) {
                if (relative_error_indoor[j] >= 0.05) local_in = 0;
                if (relative_error_outdoor[j] >= 0.05) local_out = 0;
            }
            int global_in = local_in, global_out = local_out;
            if (use_mpi) {
                MPI_Allreduce(&local_in, &global_in, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                MPI_Allreduce(&local_out, &global_out, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            }
            out->convergence_indoor[step] = global_in ? 1 : 0;
            out->convergence_outdoor[step] = global_out ? 1 : 0;
        }

        // Desplazar estados previos para el siguiente paso horario
        #pragma omp parallel for schedule(static) if(N >= 64)
        for (int j = 0; j < N; ++j) {
            temp_old_old[j] = temp_old[j];
            temp_old[j] = cur_temp_out[j];
            temp_indoor_old_old[j] = temp_indoor_old[j];
            temp_indoor_old[j] = cur_temp_in[j];
        }
    }

    return 0;
}
