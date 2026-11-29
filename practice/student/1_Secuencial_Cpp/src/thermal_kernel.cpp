#include "thermal_kernel.h"
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

// Constantes físicas del simulador Hipatia
static const double CTE_SIGMA = 5.67e-8;
static const double CTE_KELVIN = 273.15;

/**
 * Inversión de matriz general N x N mediante eliminación de Gauss-Jordan con pivoteo parcial.
 * Complejidad: O(N^3). Se ejecuta una sola vez al inicio de la simulación.
 *
 * Optimización: normalización y eliminación empiezan en k = col (las columnas < col de la parte
 * izquierda ya son cero y no se vuelven a leer). La mitad derecha recibe las mismas operaciones
 * que antes, por lo que la inversa es idéntica bit a bit.
 */
static bool invert_matrix_gauss_jordan(int n, const double* A, double* inv) {
    const size_t w = 2 * (size_t)n;
    std::vector<double> aug((size_t)n * w);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[(size_t)i * w + j] = A[(size_t)i * n + j];
            aug[(size_t)i * w + (n + j)] = (i == j) ? 1.0 : 0.0;
        }
    }

    const int w_i = (int)w;

    for (int col = 0; col < n; ++col) {
        // Búsqueda del pivote máximo en la columna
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
            return false; // Matriz singular o mal condicionada
        }

        // Intercambio de filas
        if (pivot_row != col) {
            for (int k = 0; k < w_i; ++k) {
                std::swap(aug[(size_t)col * w + k], aug[(size_t)pivot_row * w + k]);
            }
        }

        double* row_c = &aug[(size_t)col * w];

        // Normalización de la fila pivote (solo k >= col)
        const double inv_pivot = 1.0 / row_c[col];
        for (int k = col; k < w_i; ++k) {
            row_c[k] *= inv_pivot;
        }

        // Eliminación en las demás filas (solo k >= col)
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double* __restrict row_r = &aug[(size_t)r * w];
            const double factor = row_r[col];
            if (std::fabs(factor) > 1e-18) {
                const double* __restrict pc = row_c;
                for (int k = col; k < w_i; ++k) {
                    row_r[k] -= factor * pc[k];
                }
            }
        }
    }

    // Copiar la parte derecha a la matriz inversa
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inv[(size_t)i * n + j] = aug[(size_t)i * w + (n + j)];
        }
    }

    return true;
}

/**
 * Producto escalar con 4 acumuladores independientes para ocultar la latencia de la suma FP64.
 * (Cambia el orden de suma respecto al bucle secuencial: diferencias ~1e-16 relativas.)
 */
static inline double dot_unrolled4(const double* __restrict a, const double* __restrict b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        s0 += a[j + 0] * b[j + 0];
        s1 += a[j + 1] * b[j + 1];
        s2 += a[j + 2] * b[j + 2];
        s3 += a[j + 3] * b[j + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; j < n; ++j) {
        s += a[j] * b[j];
    }
    return s;
}

int run_thermal_model_c(const ThermalInputsPlanar* in, ThermalOutputsPlanar* out) {
    if (!in || !out) return -1;

    const int N = in->number_cells;
    const int T = in->number_steps;
    const int num_roots = in->number_roots;
    const int num_coeff = in->number_coeff;

    const double hc_i = in->indoor_convective_coeff;
    const double hc_o = in->outdoor_convective_coeff;

    // 1. Precomputar matriz F = FF * (eps[:, None] - 1.0) + I
    // F(i, j) = FF(i, j) * (emissivity[i] - 1.0) + (i == j ? 1.0 : 0.0)
    std::vector<double> F((size_t)N * N);
    std::vector<double> FF_row_sums(N, 0.0);

    for (int i = 0; i < N; ++i) {
        double eps_minus_1 = in->emissivity[i] - 1.0;
        double row_sum = 0.0;
        for (int j = 0; j < N; ++j) {
            double ff_val = in->view_factor_matrix[(size_t)i * N + j];
            row_sum += ff_val;
            F[(size_t)i * N + j] = ff_val * eps_minus_1 + ((i == j) ? 1.0 : 0.0);
        }
        FF_row_sums[i] = row_sum;
    }

    // Invertir F una única vez O(N^3)
    std::vector<double> F_inv((size_t)N * N);
    if (!invert_matrix_gauss_jordan(N, F.data(), F_inv.data())) {
        return -2; // Fallo de inversión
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

    // Bucle anual de simulación (T = 8761 pasos)
    for (int step = 0; step < T; ++step) {
        const double Tinf_o = in->outdoor_air_temperature[step];
        const double Tinf_i = in->indoor_air_temperature[step];

        // 1) Convolución CTF: memoria térmica de horas anteriores.
        //    k fuera, j dentro (stride-1 sobre celdas). Para cada celda j el orden de suma
        //    sobre k es el mismo que antes -> resultado idéntico bit a bit.
        const int h = (step < num_roots) ? step : num_roots;
        {
            double* __restrict hi = history_indoor.data();
            double* __restrict ho = history_outdoor.data();
            for (int j = 0; j < N; ++j) {
                hi[j] = 0.0;
                ho[j] = 0.0;
            }
            for (int k = 0; k < h; ++k) {
                const size_t coeff_off = (size_t)(num_coeff - h + k) * N;
                const size_t hist_off = (size_t)(step - h + k) * N;

                const double* __restrict ca = in->coeff_a_ctf_flip + coeff_off;
                const double* __restrict cb = in->coeff_b_ctf_flip + coeff_off;
                const double* __restrict cc = in->coeff_c_ctf_flip + coeff_off;
                const double* __restrict cd = in->coeff_d_ctf_flip + coeff_off;

                const double* __restrict ti = out->temperature_indoor + hist_off;
                const double* __restrict to = out->temperature_outdoor + hist_off;
                const double* __restrict qi = out->heat_flux_indoor + hist_off;
                const double* __restrict qo = out->heat_flux_outdoor + hist_off;

                for (int j = 0; j < N; ++j) {
                    hi[j] += ca[j] * ti[j] - cb[j] * to[j] - cd[j] * qi[j];
                    ho[j] += cb[j] * ti[j] + cc[j] * to[j] - cd[j] * qo[j];
                }
            }
        }

        // 2) Predictor lineal para la primera estimación
        double* cur_temp_out = &out->temperature_outdoor[(size_t)step * N];
        double* cur_temp_in = &out->temperature_indoor[(size_t)step * N];
        double* cur_flux_out = &out->heat_flux_outdoor[(size_t)step * N];
        double* cur_flux_in = &out->heat_flux_indoor[(size_t)step * N];
        double* cur_rad_flux = &out->radiant_heat_flux[(size_t)step * N];
        double* cur_long_rad = &out->long_radiant_heat_flux[(size_t)step * N];
        double* cur_radiosity = &out->radiosity[(size_t)step * N];

        for (int j = 0; j < N; ++j) {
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
            for (int j = 0; j < N; ++j) {
                double Ts_o_K = cur_temp_out[j] + CTE_KELVIN;
                double Ts_o_K2 = Ts_o_K * Ts_o_K;
                double Ts_o_K4 = Ts_o_K2 * Ts_o_K2;
                Ebs_o[j] = CTE_SIGMA * in->emissivity[j] * Ts_o_K4
                         + in->sky_irradiance_eps[(size_t)step * N + j]
                         + in->ground_irradiance_eps[(size_t)step * N + j];
            }

            // J = F_inv * Ebs_o  (producto escalar con 4 acumuladores)
            for (int i = 0; i < N; ++i) {
                const double sum_J = dot_unrolled4(&F_inv[(size_t)i * N], Ebs_o.data(), N);
                J[i] = sum_J;
                cur_radiosity[i] = sum_J;
            }

            // FF_J = FF * J  (producto escalar con 4 acumuladores)
            for (int i = 0; i < N; ++i) {
                FF_J[i] = dot_unrolled4(&in->view_factor_matrix[(size_t)i * N], J.data(), N);
            }

            for (int i = 0; i < N; ++i) {
                // qrdl_o = -( J[i] * FF_row_sums[i] - FF_J[i] )
                double qrdl = -(J[i] * FF_row_sums[i] - FF_J[i]);
                cur_long_rad[i] = qrdl;
                cur_rad_flux[i] = in->solar_global_irradiance[(size_t)step * N + i] + qrdl;
            }

            // 4) Balance convectivo-radiativo y conducción CTF
            for (int j = 0; j < N; ++j) {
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
            bool all_converged = true;
            for (int j = 0; j < N; ++j) {
                double den_o = std::fabs(cur_temp_out[j]);
                if (den_o < 1e-10) den_o = 1e-10;
                double den_i = std::fabs(cur_temp_in[j]);
                if (den_i < 1e-10) den_i = 1e-10;

                double err_o = std::fabs(cur_temp_out[j] / den_o - old_outdoor_iter[j] / den_o) * 100.0;
                double err_i = std::fabs(cur_temp_in[j] / den_i - old_indoor_iter[j] / den_i) * 100.0;

                relative_error_outdoor[j] = err_o;
                relative_error_indoor[j] = err_i;

                if (err_o >= 0.05 || err_i >= 0.05) {
                    all_converged = false;
                }
            }

            if (all_converged) {
                converged = true;
                break;
            }

            for (int j = 0; j < N; ++j) {
                old_outdoor_iter[j] = cur_temp_out[j];
                old_indoor_iter[j] = cur_temp_in[j];
            }
        }

        out->number_iterations[step] = iter_count;
        if (converged) {
            out->convergence_indoor[step] = 1;
            out->convergence_outdoor[step] = 1;
        } else {
            bool conv_in = true;
            bool conv_out = true;
            for (int j = 0; j < N; ++j) {
                if (relative_error_indoor[j] >= 0.05) conv_in = false;
                if (relative_error_outdoor[j] >= 0.05) conv_out = false;
            }
            out->convergence_indoor[step] = conv_in ? 1 : 0;
            out->convergence_outdoor[step] = conv_out ? 1 : 0;
        }

        // Desplazar estados previos para el siguiente paso horario
        for (int j = 0; j < N; ++j) {
            temp_old_old[j] = temp_old[j];
            temp_old[j] = cur_temp_out[j];
            temp_indoor_old_old[j] = temp_indoor_old[j];
            temp_indoor_old[j] = cur_temp_in[j];
        }
    }

    return 0;
}
