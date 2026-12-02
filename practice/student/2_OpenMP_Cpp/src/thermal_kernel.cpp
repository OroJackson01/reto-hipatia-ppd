#include "thermal_kernel.h"
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

// Sin -fopenmp los pragmas `omp` se ignoran a propósito: el código funciona en secuencial.
#ifdef _OPENMP
#include <omp.h>
#else
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
static inline int omp_get_max_threads() { return 1; }
#endif

// Constantes físicas del simulador Hipatia
static const double CTE_SIGMA = 5.67e-8;
static const double CTE_KELVIN = 273.15;

// Máximo de iteraciones del punto fijo por paso horario
static const int MAX_FIXED_POINT_ITERS = 100;

// Valor por defecto del umbral de crossover (nº de celdas a partir del cual se paraleliza el paso horario)
static const int DEFAULT_OMP_MIN_N = 512 ; //Umbral antiguo: 128 Razon:Así base ($61$) y medium ($305$) mantienen Thermal en ~0,08 s y ~1,6 s, mientras que large ($1.220$) y xlarge ($3.050$) sí activan OpenMP.

/**
 * Lee HIPATIA_THERMAL_OMP_MIN_N. Devuelve DEFAULT_OMP_MIN_N si no está definida o no es un
 * entero >= 0 válido. Con 0 se fuerza la ejecución paralela para cualquier N.
 */
static int read_omp_min_n() {
    const char* s = std::getenv("HIPATIA_THERMAL_OMP_MIN_N");
    if (!s || !*s) return DEFAULT_OMP_MIN_N;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || errno == ERANGE) return DEFAULT_OMP_MIN_N;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' || v < 0 || v > INT_MAX) return DEFAULT_OMP_MIN_N;
    return (int)v;
}

/**
 * Lee HIPATIA_THERMAL_THREADS.
 * - No definida o <= 0 (salvo "auto"/"max") -> 1 (Thermal en secuencial para evitar contención
 *   con Hipatia View y Rad).
 * - "auto" / "max" -> omp_get_max_threads().
 * - Entero k >= 1 -> k.
 */
static int read_thermal_threads() {
    const char* s = std::getenv("HIPATIA_THERMAL_THREADS");
    if (!s || !*s) return 1;
    std::string val;
    for (const char* p = s; *p; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
            val.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    if (val.empty()) return 1;
    if (val == "auto" || val == "max") {
        const int m = omp_get_max_threads();
        return (m > 0) ? m : 1;
    }
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(val.c_str(), &end, 10);
    if (end == val.c_str() || errno == ERANGE || *end != '\0' || v <= 0 || v > INT_MAX) {
        return 1;
    }
    return (int)v;
}

/**
 * Inversión de matriz general N x N mediante eliminación de Gauss-Jordan con pivoteo parcial.
 * Complejidad: O(N^3). Se ejecuta una sola vez al inicio de la simulación.
 *
 * Optimización: normalización y eliminación empiezan en k = col (las columnas < col de la parte
 * izquierda ya son cero y no se vuelven a leer). La mitad derecha recibe las mismas operaciones
 * que antes, por lo que la inversa es idéntica bit a bit.
 *
 * OpenMP: una única región paralela (if n >= 512) fuera del bucle `col`. Pivoteo, intercambio de
 * filas y normalización en `single`; eliminación de filas r != col con `omp for schedule(static)`.
 */
static bool invert_matrix_gauss_jordan(int n, const double* A, double* inv, int thermal_threads) {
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

#pragma omp parallel if(thermal_threads > 1 && n >= 512) num_threads(thermal_threads)
    {
        for (int col = 0; col < n; ++col) {
#pragma omp single
            {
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
                    singular = true; // Matriz singular o mal condicionada
                } else {
                    // Intercambio de filas
                    if (pivot_row != col) {
                        for (int k = 0; k < w_i; ++k) {
                            std::swap(aug[(size_t)col * w + k], aug[(size_t)pivot_row * w + k]);
                        }
                    }

                    double* row_p = &aug[(size_t)col * w];

                    // Normalización de la fila pivote (solo k >= col)
                    const double inv_pivot = 1.0 / row_p[col];
                    for (int k = col; k < w_i; ++k) {
                        row_p[k] *= inv_pivot;
                    }
                }
            } // barrera implícita

            if (singular) break; // decisión uniforme para todos los hilos

            const double* row_c = &aug[(size_t)col * w];

            // Eliminación en las demás filas (solo k >= col)
#pragma omp for schedule(static)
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
    }

    if (singular) return false;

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

    // Punto de cruce espacial: por debajo de este N las barreras de OpenMP cuestan más que el trabajo.
    // Configurable con HIPATIA_THERMAL_OMP_MIN_N (0 = paralelo siempre, p. ej. para medir la
    // penalización de las barreras en el tamaño base) y HIPATIA_THERMAL_THREADS (por defecto 1).
    const int min_n = read_omp_min_n();
    const int thermal_threads = read_thermal_threads();
    const bool par = (thermal_threads > 1 && N >= min_n);
    (void)thermal_threads; // sin -fopenmp los pragmas se ignoran
    (void)par; // sin -fopenmp los pragmas se ignoran y `par` quedaría sin usar

    // 1. Precomputar matriz F = FF * (eps[:, None] - 1.0) + I
    // F(i, j) = FF(i, j) * (emissivity[i] - 1.0) + (i == j ? 1.0 : 0.0)
    std::vector<double> F((size_t)N * N);
    std::vector<double> FF_row_sums(N, 0.0);

#pragma omp parallel for schedule(static) if(par) num_threads(thermal_threads)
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
    if (!invert_matrix_gauss_jordan(N, F.data(), F_inv.data(), thermal_threads)) {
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

    // Bandera de convergencia POR ITERACIÓN (1 = todas las celdas convergen). Cada iteración usa su
    // propio elemento, así no hace falta resetearla ni una barrera extra entre la lectura de la
    // iteración i y la escritura de la i+1 (con una única variable compartida, un hilo rápido podría
    // reiniciarla antes de que otro la leyera y el equipo se desincronizaría en las barreras).
    std::vector<int> conv_flags(MAX_FIXED_POINT_ITERS, 1);

    // Estados previos para los predictores de temperatura
    std::vector<double> temp_old(N, in->outdoor_air_temperature[0]);
    std::vector<double> temp_old_old(N, in->outdoor_air_temperature[0]);
    std::vector<double> temp_indoor_old(N, in->indoor_air_temperature[0]);
    std::vector<double> temp_indoor_old_old(N, in->indoor_air_temperature[0]);

    // Bucle anual de simulación (T = 8761 pasos). SECUENCIAL: dependencia temporal estricta
    // (ventana CTF y predictores). Solo se paralelizan los bucles espaciales dentro de cada paso.
    for (int step = 0; step < T; ++step) {
        const double Tinf_o = in->outdoor_air_temperature[step];
        const double Tinf_i = in->indoor_air_temperature[step];
        const int h = (step < num_roots) ? step : num_roots;

        double* cur_temp_out = &out->temperature_outdoor[(size_t)step * N];
        double* cur_temp_in = &out->temperature_indoor[(size_t)step * N];
        double* cur_flux_out = &out->heat_flux_outdoor[(size_t)step * N];
        double* cur_flux_in = &out->heat_flux_indoor[(size_t)step * N];
        double* cur_rad_flux = &out->radiant_heat_flux[(size_t)step * N];
        double* cur_long_rad = &out->long_radiant_heat_flux[(size_t)step * N];
        double* cur_radiosity = &out->radiosity[(size_t)step * N];

        // Estado compartido entre los hilos de la región del paso horario
        std::fill(conv_flags.begin(), conv_flags.end(), 1);
        int* const cf = conv_flags.data();
        int iter_count = 0;

        // Una única región paralela por paso horario (equipo de 1 hilo si N < 128).
        // Todos los hilos recorren los bucles escalares (k, iter) de forma idéntica; el trabajo
        // espacial se reparte con `omp for schedule(static)` (barrera implícita al final).
#pragma omp parallel if(par) num_threads(thermal_threads)
        {
            // 1) Convolución CTF: memoria térmica de horas anteriores.
            //    k fuera, j dentro (stride-1 sobre celdas). Para cada celda j el orden de suma
            //    sobre k es el mismo que en secuencial -> resultado idéntico bit a bit.
            //    schedule(static) asigna el mismo j al mismo hilo en todos los bucles de la región,
            //    por lo que no hacen falta barreras entre los distintos k (nowait).
            {
                double* __restrict hi = history_indoor.data();
                double* __restrict ho = history_outdoor.data();

#pragma omp for schedule(static) nowait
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

#pragma omp for schedule(static) nowait
                    for (int j = 0; j < N; ++j) {
                        hi[j] += ca[j] * ti[j] - cb[j] * to[j] - cd[j] * qi[j];
                        ho[j] += cb[j] * ti[j] + cc[j] * to[j] - cd[j] * qo[j];
                    }
                }
            }

            // 2) Predictor lineal para la primera estimación
            //    (su barrera final también garantiza que la convolución CTF ha terminado)
#pragma omp for schedule(static)
            for (int j = 0; j < N; ++j) {
                cur_temp_out[j] = 2.0 * temp_old[j] - temp_old_old[j];
                old_outdoor_iter[j] = cur_temp_out[j];
                cur_temp_in[j] = 2.0 * temp_indoor_old[j] - temp_indoor_old_old[j];
                old_indoor_iter[j] = cur_temp_in[j];
            }

            // Bucle iterativo de punto fijo (hasta MAX_FIXED_POINT_ITERS iteraciones)
            for (int iter = 0; iter < MAX_FIXED_POINT_ITERS; ++iter) {
#pragma omp master
                iter_count = iter + 1; // solo se lee tras la región paralela (sin barrera aquí)

                // 3) Radiosidad de onda larga
#pragma omp for schedule(static)
                for (int j = 0; j < N; ++j) {
                    double Ts_o_K = cur_temp_out[j] + CTE_KELVIN;
                    double Ts_o_K2 = Ts_o_K * Ts_o_K;
                    double Ts_o_K4 = Ts_o_K2 * Ts_o_K2;
                    Ebs_o[j] = CTE_SIGMA * in->emissivity[j] * Ts_o_K4
                             + in->sky_irradiance_eps[(size_t)step * N + j]
                             + in->ground_irradiance_eps[(size_t)step * N + j];
                }

                // J = F_inv * Ebs_o  (producto escalar con 4 acumuladores)
#pragma omp for schedule(static)
                for (int i = 0; i < N; ++i) {
                    const double sum_J = dot_unrolled4(&F_inv[(size_t)i * N], Ebs_o.data(), N);
                    J[i] = sum_J;
                    cur_radiosity[i] = sum_J;
                }

                // Bucle fusionado por celda i. Cada celda solo usa su propio índice y vectores ya
                // completos tras la barrera anterior (J, history_*), así que se fusionan: FF_J,
                // flujo radiante, balance convectivo-radiativo + conducción CTF, error relativo y
                // copia a old_*_iter. El orden de operaciones por celda es el mismo que antes.
                // Barreras por iteración del punto fijo: 3 (Ebs_o, J y la que cierra este bucle).
                int local_ok = 1; // privado de cada hilo
#pragma omp for schedule(static) nowait
                for (int i = 0; i < N; ++i) {
                    // FF_J = FF * J  (producto escalar con 4 acumuladores)
                    const double ff_j = dot_unrolled4(&in->view_factor_matrix[(size_t)i * N], J.data(), N);

                    // qrdl_o = -( J[i] * FF_row_sums[i] - FF_J[i] )
                    const double qrdl = -(J[i] * FF_row_sums[i] - ff_j);
                    cur_long_rad[i] = qrdl;
                    cur_rad_flux[i] = in->solar_global_irradiance[(size_t)step * N + i] + qrdl;

                    // 4) Balance convectivo-radiativo y conducción CTF
                    const double ca0 = in->coeff_a0[i];
                    const double cb0 = in->coeff_b0[i];
                    const double cc0 = in->coeff_c0[i];

                    const double det = (ca0 + hc_i) * (cc0 - hc_o) + (cb0 * cb0);
                    const double A_val = cc0 - hc_o;
                    const double B_val = cb0;
                    const double C_val = -B_val;
                    const double D_val = ca0 + hc_i;

                    const double Tcr_o = Tinf_o + cur_rad_flux[i] / hc_o;
                    const double E_val = hc_i * Tinf_i - history_indoor[i];
                    const double F_val = -hc_o * Tcr_o - history_outdoor[i];

                    const double inv_det = 1.0 / det;
                    const double Ts_i = inv_det * (A_val * E_val + B_val * F_val);
                    const double Ts_o = inv_det * (C_val * E_val + D_val * F_val);

                    cur_temp_in[i] = Ts_i;
                    cur_temp_out[i] = Ts_o;
                    cur_flux_in[i] = ca0 * Ts_i - cb0 * Ts_o + history_indoor[i];
                    cur_flux_out[i] = cb0 * Ts_i + cc0 * Ts_o + history_outdoor[i];

                    // 5) Criterio de parada: error relativo < 0.05% (reducción AND sin carreras)
                    double den_o = std::fabs(cur_temp_out[i]);
                    if (den_o < 1e-10) den_o = 1e-10;
                    double den_i = std::fabs(cur_temp_in[i]);
                    if (den_i < 1e-10) den_i = 1e-10;

                    const double err_o = std::fabs(cur_temp_out[i] / den_o - old_outdoor_iter[i] / den_o) * 100.0;
                    const double err_i = std::fabs(cur_temp_in[i] / den_i - old_indoor_iter[i] / den_i) * 100.0;

                    relative_error_outdoor[i] = err_o;
                    relative_error_indoor[i] = err_i;

                    if (err_o >= 0.05 || err_i >= 0.05) {
                        local_ok = 0;
                    }

                    // Copia a old_*_iter (si converge se hace break y estos buffers no se vuelven a
                    // leer: el predictor los reinicializa en el paso siguiente)
                    old_outdoor_iter[i] = cur_temp_out[i];
                    old_indoor_iter[i] = cur_temp_in[i];
                }

                // Reducción AND sin carreras: cada hilo anota su resultado (todos escriben el mismo 0)
                if (!local_ok) {
#pragma omp atomic write
                    cf[iter] = 0;
                }
#pragma omp barrier
                // Tras la barrera todos ven la misma bandera; nadie la vuelve a escribir (elemento propio)
                if (cf[iter] != 0) {
                    break; // decisión uniforme para todos los hilos
                }
            }

            // Desplazar estados previos para el siguiente paso horario
#pragma omp for schedule(static)
            for (int j = 0; j < N; ++j) {
                temp_old_old[j] = temp_old[j];
                temp_old[j] = cur_temp_out[j];
                temp_indoor_old_old[j] = temp_indoor_old[j];
                temp_indoor_old[j] = cur_temp_in[j];
            }
        } // fin de la región paralela del paso horario

        // Si el bucle terminó por break, la bandera de la última iteración vale 1; si agotó las
        // iteraciones sin converger, vale 0.
        const bool converged = (cf[iter_count - 1] != 0);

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
    }

    return 0;
}
