#include "thermal_kernel.h"
#include "../include/hipatia_mpi.h"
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

// Valor por defecto del umbral de crossover (nº de celdas locales a partir del cual se paraleliza el paso horario)
static const int DEFAULT_OMP_MIN_N = 512 ; //Umbral antiguo: 128 Razon:Así base ($61$) y medium ($305$) mantienen Thermal en ~0,08 s y ~1,6 s, mientras que large ($1.220$) y xlarge ($3.050$) sí activan OpenMP.

// ---------------------------------------------------------------------------------------------
// Utilidades MPI
// ---------------------------------------------------------------------------------------------

/** Reparto en bloques contiguos de n elementos entre ws rangos; el resto n % ws se reparte
 *  entre los primeros rangos. */
struct Partition {
    std::vector<int> start; // primer elemento de cada rango
    std::vector<int> cnt;   // nº de elementos de cada rango
};

static Partition make_partition(int n, int ws) {
    Partition p;
    p.start.assign((size_t)ws, 0);
    p.cnt.assign((size_t)ws, 0);
    const int base = n / ws;
    const int rem = n % ws;
    for (int r = 0; r < ws; ++r) {
        p.cnt[(size_t)r] = base + (r < rem ? 1 : 0);
        p.start[(size_t)r] = r * base + std::min(r, rem);
    }
    return p;
}

/** counts[r] = cnt[r] * mult, displs[r] = start[r] * mult (para MPI_Allgatherv). */
static void make_gather_layout(const Partition& p, size_t mult,
                               std::vector<int>& counts, std::vector<int>& displs) {
    const size_t ws = p.cnt.size();
    counts.assign(ws, 0);
    displs.assign(ws, 0);
    for (size_t r = 0; r < ws; ++r) {
        counts[r] = (int)((size_t)p.cnt[r] * mult);
        displs[r] = (int)((size_t)p.start[r] * mult);
    }
}

/**
 * Transposición por bloques: src es rows x cols (fila-mayor), dst resulta cols x rows:
 * dst[c * rows + r] = src[r * cols + c]. Cada hilo escribe filas c distintas de dst.
 */
static void transpose_copy(const double* src, int rows, int cols, double* dst, int thermal_threads) {
    const int B = 32;
    const int n_col_blocks = (cols + B - 1) / B;
    (void)thermal_threads;
#pragma omp parallel for schedule(static) if(thermal_threads > 1) num_threads(thermal_threads)
    for (int bc = 0; bc < n_col_blocks; ++bc) {
        const int c0 = bc * B;
        const int c1 = std::min(cols, c0 + B);
        for (int r0 = 0; r0 < rows; r0 += B) {
            const int r1 = std::min(rows, r0 + B);
            for (int c = c0; c < c1; ++c) {
                for (int r = r0; r < r1; ++r) {
                    dst[(size_t)c * (size_t)rows + (size_t)r] = src[(size_t)r * (size_t)cols + (size_t)c];
                }
            }
        }
    }
}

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
    (void)thermal_threads;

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

    // --- Reparto MPI de celdas en bloques contiguos [i_start, i_end) ---
    int rank = 0, world_size = 1;
    if (hipatia_mpi_ensure(rank, world_size) != 0) return -4;
    const bool use_mpi = (world_size > 1);

    const Partition part = make_partition(N, world_size);
    const int i_start = part.start[(size_t)rank];
    const int local_N = part.cnt[(size_t)rank];

    // Los Allgatherv usan contadores int: comprobación uniforme en todos los rangos.
    if (use_mpi && ((size_t)N * (size_t)T > (size_t)INT_MAX)) {
        return -3;
    }

    // Layouts de Allgatherv (en elementos): vectores de N y salidas finales (N x T)
    std::vector<int> counts_vec, displs_vec;
    std::vector<int> counts_out, displs_out;
    if (use_mpi) {
        make_gather_layout(part, 1, counts_vec, displs_vec);
        make_gather_layout(part, (size_t)T, counts_out, displs_out);
    }

    // Punto de cruce espacial: por debajo de este nº de celdas LOCALES las barreras de OpenMP
    // cuestan más que el trabajo. Configurable con HIPATIA_THERMAL_OMP_MIN_N (0 = paralelo
    // siempre, p. ej. para medir la penalización de las barreras en el tamaño base) y
    // HIPATIA_THERMAL_THREADS (por defecto 1).
    const int min_n = read_omp_min_n();
    const int thermal_threads = read_thermal_threads();
    const bool par = (thermal_threads > 1 && local_N >= min_n);
    (void)thermal_threads;
    (void)par; // sin -fopenmp los pragmas se ignoran y `par` quedaría sin usar

    // 1. Construir F = FF * (eps[:, None] - 1.0) + I COMPLETA en cada rango (cada rango la necesita
    //    entera para invertirla). Es O(N^2), más barato que ensamblarla con un Allgatherv de N^2
    //    doubles. F(i, j) = FF(i, j) * (emissivity[i] - 1.0) + (i == j ? 1.0 : 0.0).
    //    FF_row_sums solo se guarda para las filas locales (índice local).
    std::vector<double> F((size_t)N * N);
    std::vector<double> FF_row_sums((size_t)local_N, 0.0); // solo filas locales (índice local)

#pragma omp parallel for schedule(static) if(thermal_threads > 1 && N >= min_n) num_threads(thermal_threads)
    for (int i = 0; i < N; ++i) {
        const double eps_minus_1 = in->emissivity[i] - 1.0;
        double row_sum = 0.0;
        for (int j = 0; j < N; ++j) {
            const double ff_val = in->view_factor_matrix[(size_t)i * N + j];
            row_sum += ff_val;
            F[(size_t)i * N + j] = ff_val * eps_minus_1 + ((i == j) ? 1.0 : 0.0);
        }
        if (i >= i_start && i < i_start + local_N) FF_row_sums[(size_t)(i - i_start)] = row_sum;
    }

    // Invertir F una única vez O(N^3) (redundante en cada rango, sin comunicación)
    std::vector<double> F_inv((size_t)N * N);
    if (!invert_matrix_gauss_jordan(N, F.data(), F_inv.data(), thermal_threads)) {
        return -2; // Fallo de inversión (uniforme en todos los rangos: F es idéntica)
    }

    // Buffers de salida por paso. Con world_size == 1 se escribe directamente en `out`
    // (layout [T][N] == [T][local_N]); con más rangos se usan buffers locales [T][local_N]
    // que se ensamblan una sola vez al final.
    std::vector<double> buf_ti, buf_to, buf_qi, buf_qo, buf_rf, buf_lr, buf_rd;
    double* ti_l = out->temperature_indoor;
    double* to_l = out->temperature_outdoor;
    double* qi_l = out->heat_flux_indoor;
    double* qo_l = out->heat_flux_outdoor;
    double* rf_l = out->radiant_heat_flux;
    double* lr_l = out->long_radiant_heat_flux;
    double* rd_l = out->radiosity;
    if (use_mpi) {
        const size_t sz = (size_t)T * (size_t)local_N;
        buf_ti.assign(sz, 0.0);
        buf_to.assign(sz, 0.0);
        buf_qi.assign(sz, 0.0);
        buf_qo.assign(sz, 0.0);
        buf_rf.assign(sz, 0.0);
        buf_lr.assign(sz, 0.0);
        buf_rd.assign(sz, 0.0);
        ti_l = buf_ti.data();
        to_l = buf_to.data();
        qi_l = buf_qi.data();
        qo_l = buf_qo.data();
        rf_l = buf_rf.data();
        lr_l = buf_lr.data();
        rd_l = buf_rd.data();
    }

    // Buffers temporales reutilizados en cada paso horario (estado local: local_N elementos)
    std::vector<double> history_indoor((size_t)local_N, 0.0);
    std::vector<double> history_outdoor((size_t)local_N, 0.0);
    std::vector<double> old_outdoor_iter((size_t)local_N, 0.0);
    std::vector<double> old_indoor_iter((size_t)local_N, 0.0);
    std::vector<double> relative_error_outdoor((size_t)local_N, 0.0);
    std::vector<double> relative_error_indoor((size_t)local_N, 0.0);

    // Vectores globales (N elementos): se ensamblan con Allgatherv en cada iteración del punto fijo
    std::vector<double> Ebs_o((size_t)N, 0.0);
    std::vector<double> J((size_t)N, 0.0);

    // Bandera de convergencia POR ITERACIÓN (1 = todas las celdas locales convergen). Cada
    // iteración usa su propio elemento, así no hace falta resetearla ni una barrera extra entre
    // la lectura de la iteración i y la escritura de la i+1 (con una única variable compartida,
    // un hilo rápido podría reiniciarla antes de que otro la leyera y el equipo se
    // desincronizaría en las barreras).
    std::vector<int> conv_flags(MAX_FIXED_POINT_ITERS, 1);
    // Bandera global por iteración (resultado del MPI_Allreduce, solo con world_size > 1)
    std::vector<int> glob_flags(MAX_FIXED_POINT_ITERS, 1);

    // Estados previos para los predictores de temperatura (solo celdas locales)
    std::vector<double> temp_old((size_t)local_N, in->outdoor_air_temperature[0]);
    std::vector<double> temp_old_old((size_t)local_N, in->outdoor_air_temperature[0]);
    std::vector<double> temp_indoor_old((size_t)local_N, in->indoor_air_temperature[0]);
    std::vector<double> temp_indoor_old_old((size_t)local_N, in->indoor_air_temperature[0]);

    // Bucle anual de simulación (T = 8761 pasos). SECUENCIAL: dependencia temporal estricta
    // (ventana CTF y predictores). Todos los rangos avanzan en lockstep; solo se paralelizan los
    // bucles espaciales dentro de cada paso. La convolución CTF solo depende de la propia celda,
    // por lo que no hay que intercambiar históricos entre rangos.
    for (int step = 0; step < T; ++step) {
        const double Tinf_o = in->outdoor_air_temperature[step];
        const double Tinf_i = in->indoor_air_temperature[step];
        const int h = (step < num_roots) ? step : num_roots;

        const size_t step_off = (size_t)step * (size_t)local_N;
        double* cur_temp_out = to_l + step_off;
        double* cur_temp_in = ti_l + step_off;
        double* cur_flux_out = qo_l + step_off;
        double* cur_flux_in = qi_l + step_off;
        double* cur_rad_flux = rf_l + step_off;
        double* cur_long_rad = lr_l + step_off;
        double* cur_radiosity = rd_l + step_off;

        // Estado compartido entre los hilos de la región del paso horario
        std::fill(conv_flags.begin(), conv_flags.end(), 1);
        int* const cf = conv_flags.data();
        int* const gf = glob_flags.data();
        int iter_count = 0;

        // Una única región paralela por paso horario (equipo de 1 hilo si local_N < min_n).
        // Todos los hilos recorren los bucles escalares (k, iter) de forma idéntica; el trabajo
        // espacial se reparte con `omp for schedule(static)` (barrera implícita al final).
        // Las llamadas MPI las hace solo el hilo maestro (MPI_THREAD_FUNNELED), entre barreras.
#pragma omp parallel if(par) num_threads(thermal_threads)
        {
            // 1) Convolución CTF: memoria térmica de horas anteriores.
            //    k fuera, j dentro (stride-1 sobre celdas locales). Para cada celda j el orden de
            //    suma sobre k es el mismo que en secuencial -> resultado idéntico bit a bit.
            //    schedule(static) asigna el mismo j al mismo hilo en todos los bucles de la región,
            //    por lo que no hacen falta barreras entre los distintos k (nowait).
            {
                double* __restrict hi = history_indoor.data();
                double* __restrict ho = history_outdoor.data();

#pragma omp for schedule(static) nowait
                for (int j = 0; j < local_N; ++j) {
                    hi[j] = 0.0;
                    ho[j] = 0.0;
                }

                for (int k = 0; k < h; ++k) {
                    // Coeficientes: layout [num_coeff][N] con índice global de celda (i_start + j)
                    const size_t coeff_off = (size_t)(num_coeff - h + k) * N + (size_t)i_start;
                    // Históricos: layout local [T][local_N]
                    const size_t hist_off = (size_t)(step - h + k) * (size_t)local_N;

                    const double* __restrict ca = in->coeff_a_ctf_flip + coeff_off;
                    const double* __restrict cb = in->coeff_b_ctf_flip + coeff_off;
                    const double* __restrict cc = in->coeff_c_ctf_flip + coeff_off;
                    const double* __restrict cd = in->coeff_d_ctf_flip + coeff_off;

                    const double* __restrict ti = ti_l + hist_off;
                    const double* __restrict to = to_l + hist_off;
                    const double* __restrict qi = qi_l + hist_off;
                    const double* __restrict qo = qo_l + hist_off;

#pragma omp for schedule(static) nowait
                    for (int j = 0; j < local_N; ++j) {
                        hi[j] += ca[j] * ti[j] - cb[j] * to[j] - cd[j] * qi[j];
                        ho[j] += cb[j] * ti[j] + cc[j] * to[j] - cd[j] * qo[j];
                    }
                }
            }

            // 2) Predictor lineal para la primera estimación
            //    (su barrera final también garantiza que la convolución CTF ha terminado)
#pragma omp for schedule(static)
            for (int j = 0; j < local_N; ++j) {
                cur_temp_out[j] = 2.0 * temp_old[j] - temp_old_old[j];
                old_outdoor_iter[j] = cur_temp_out[j];
                cur_temp_in[j] = 2.0 * temp_indoor_old[j] - temp_indoor_old_old[j];
                old_indoor_iter[j] = cur_temp_in[j];
            }

            // Bucle iterativo de punto fijo (hasta MAX_FIXED_POINT_ITERS iteraciones)
            for (int iter = 0; iter < MAX_FIXED_POINT_ITERS; ++iter) {
#pragma omp master
                iter_count = iter + 1; // solo se lee tras la región paralela (sin barrera aquí)

                // 3) Radiosidad de onda larga: Ebs_o de las celdas locales, escrito en su
                //    posición global de Ebs_o (listo para Allgatherv in-place)
#pragma omp for schedule(static)
                for (int j = 0; j < local_N; ++j) {
                    const int gj = i_start + j;
                    double Ts_o_K = cur_temp_out[j] + CTE_KELVIN;
                    double Ts_o_K2 = Ts_o_K * Ts_o_K;
                    double Ts_o_K4 = Ts_o_K2 * Ts_o_K2;
                    Ebs_o[(size_t)gj] = CTE_SIGMA * in->emissivity[gj] * Ts_o_K4
                                      + in->sky_irradiance_eps[(size_t)step * N + gj]
                                      + in->ground_irradiance_eps[(size_t)step * N + gj];
                }

                // Sincronización de Ebs_o (N elementos). La barrera del `omp for` anterior
                // garantiza que todos los hilos han escrito su parte.
                if (use_mpi) {
#pragma omp master
                    {
                        MPI_Allgatherv(MPI_IN_PLACE, counts_vec[(size_t)rank], MPI_DOUBLE,
                                       Ebs_o.data(), counts_vec.data(), displs_vec.data(),
                                       MPI_DOUBLE, MPI_COMM_WORLD);
                    }
#pragma omp barrier
                }

                // J_local = F_inv[filas locales] * Ebs_o  (producto escalar con 4 acumuladores)
#pragma omp for schedule(static)
                for (int i = 0; i < local_N; ++i) {
                    const int gi = i_start + i;
                    const double sum_J = dot_unrolled4(&F_inv[(size_t)gi * N], Ebs_o.data(), N);
                    J[(size_t)gi] = sum_J;
                    cur_radiosity[i] = sum_J;
                }

                // Sincronización de J (N elementos)
                if (use_mpi) {
#pragma omp master
                    {
                        MPI_Allgatherv(MPI_IN_PLACE, counts_vec[(size_t)rank], MPI_DOUBLE,
                                       J.data(), counts_vec.data(), displs_vec.data(),
                                       MPI_DOUBLE, MPI_COMM_WORLD);
                    }
#pragma omp barrier
                }

                // Bucle fusionado por celda local i. Cada celda solo usa su propio índice y
                // vectores ya completos tras la barrera anterior (J, history_*), así que se
                // fusionan: FF_J, flujo radiante, balance convectivo-radiativo + conducción CTF,
                // error relativo y copia a old_*_iter. El orden de operaciones por celda es el
                // mismo que antes.
                int local_ok = 1; // privado de cada hilo
#pragma omp for schedule(static) nowait
                for (int i = 0; i < local_N; ++i) {
                    const int gi = i_start + i;

                    // FF_J = FF * J  (producto escalar con 4 acumuladores)
                    const double ff_j = dot_unrolled4(&in->view_factor_matrix[(size_t)gi * N], J.data(), N);

                    // qrdl_o = -( J[i] * FF_row_sums[i] - FF_J[i] )
                    const double qrdl = -(J[(size_t)gi] * FF_row_sums[(size_t)i] - ff_j);
                    cur_long_rad[i] = qrdl;
                    cur_rad_flux[i] = in->solar_global_irradiance[(size_t)step * N + gi] + qrdl;

                    // 4) Balance convectivo-radiativo y conducción CTF
                    const double ca0 = in->coeff_a0[gi];
                    const double cb0 = in->coeff_b0[gi];
                    const double cc0 = in->coeff_c0[gi];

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

                    relative_error_outdoor[(size_t)i] = err_o;
                    relative_error_indoor[(size_t)i] = err_i;

                    if (err_o >= 0.05 || err_i >= 0.05) {
                        local_ok = 0;
                    }

                    // Copia a old_*_iter (si converge se hace break y estos buffers no se vuelven a
                    // leer: el predictor los reinicializa en el paso siguiente)
                    old_outdoor_iter[i] = cur_temp_out[i];
                    old_indoor_iter[i] = cur_temp_in[i];
                }

                // Reducción AND intra-rango sin carreras: cada hilo anota su resultado (todos
                // escriben el mismo 0)
                if (!local_ok) {
#pragma omp atomic write
                    cf[iter] = 0;
                }
#pragma omp barrier
                // Tras la barrera todos ven la misma bandera local; nadie la vuelve a escribir.
                if (use_mpi) {
                    // Convergencia global: todos los rangos salen del punto fijo en la misma
                    // iteración exacta.
#pragma omp master
                    {
                        int local_all_conv = cf[iter];
                        int global_all_conv = 1;
                        MPI_Allreduce(&local_all_conv, &global_all_conv, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                        gf[iter] = global_all_conv;
                    }
#pragma omp barrier
                    if (gf[iter] != 0) {
                        break; // decisión uniforme para todos los hilos y rangos
                    }
                } else {
                    if (cf[iter] != 0) {
                        break; // decisión uniforme para todos los hilos
                    }
                }
            }

            // Desplazar estados previos para el siguiente paso horario
#pragma omp for schedule(static)
            for (int j = 0; j < local_N; ++j) {
                temp_old_old[j] = temp_old[j];
                temp_old[j] = cur_temp_out[j];
                temp_indoor_old_old[j] = temp_indoor_old[j];
                temp_indoor_old[j] = cur_temp_in[j];
            }
        } // fin de la región paralela del paso horario

        // Si el bucle terminó por break, la bandera de la última iteración vale 1; si agotó las
        // iteraciones sin converger, vale 0 (global con MPI, local sin MPI).
        const bool converged = use_mpi ? (gf[iter_count - 1] != 0) : (cf[iter_count - 1] != 0);

        out->number_iterations[step] = iter_count;
        if (converged) {
            out->convergence_indoor[step] = 1;
            out->convergence_outdoor[step] = 1;
        } else {
            int conv_in = 1;
            int conv_out = 1;
            for (int j = 0; j < local_N; ++j) {
                if (relative_error_indoor[(size_t)j] >= 0.05) conv_in = 0;
                if (relative_error_outdoor[(size_t)j] >= 0.05) conv_out = 0;
            }
            if (use_mpi) {
                // `converged` es uniforme en todos los rangos, así que todos entran aquí a la vez
                int loc[2] = {conv_in, conv_out};
                int glob[2] = {1, 1};
                MPI_Allreduce(loc, glob, 2, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
                conv_in = glob[0];
                conv_out = glob[1];
            }
            out->convergence_indoor[step] = conv_in ? 1 : 0;
            out->convergence_outdoor[step] = conv_out ? 1 : 0;
        }
    }

    // Ensamblado final único: [T][local_N] -> [local_N][T] -> Allgatherv -> [N][T] -> [T][N].
    // Con world_size == 1 los resultados ya están en `out` en su disposición definitiva.
    if (use_mpi) {
        std::vector<double> G((size_t)N * (size_t)T); // matriz global [N][T]

        auto gather_one = [&](std::vector<double>& local_buf, double* dst) {
            // Bloque propio [local_N][T] colocado en su posición global de G
            transpose_copy(local_buf.data(), T, local_N, G.data() + (size_t)i_start * (size_t)T, thermal_threads);
            std::vector<double>().swap(local_buf); // liberar el buffer local ya consumido
            MPI_Allgatherv(MPI_IN_PLACE, counts_out[(size_t)rank], MPI_DOUBLE,
                           G.data(), counts_out.data(), displs_out.data(),
                           MPI_DOUBLE, MPI_COMM_WORLD);
            // [N][T] -> [T][N]
            transpose_copy(G.data(), N, T, dst, thermal_threads);
        };

        gather_one(buf_ti, out->temperature_indoor);
        gather_one(buf_to, out->temperature_outdoor);
        gather_one(buf_qi, out->heat_flux_indoor);
        gather_one(buf_qo, out->heat_flux_outdoor);
        gather_one(buf_rf, out->radiant_heat_flux);
        gather_one(buf_lr, out->long_radiant_heat_flux);
        gather_one(buf_rd, out->radiosity);
    }

    return 0;
}
