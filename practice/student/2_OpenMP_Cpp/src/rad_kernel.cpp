#include "rad_kernel.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <algorithm>

/**
 * Inversión Gauss-Jordan con pivoteo parcial en precisión doble (double) para máxima estabilidad.
 *
 * Optimización: tras procesar la columna `col`, las columnas < col de la parte izquierda de la
 * matriz aumentada ya son (numéricamente) cero y nunca se vuelven a leer como pivote ni como
 * factor, por lo que normalización y eliminación empiezan en k = col. La mitad derecha (la
 * inversa) recibe exactamente las mismas operaciones que antes -> resultado idéntico bit a bit.
 *
 * OpenMP: una única región paralela fuera del bucle `col`. El pivoteo, el intercambio de filas y
 * la normalización de la fila pivote se hacen en `single` (barrera implícita al final); la
 * eliminación de las filas r != col se reparte con `omp for schedule(static)`. Cada fila recibe
 * exactamente las mismas operaciones en el mismo orden -> resultado idéntico bit a bit.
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
                    singular = true;
                } else {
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
            } // barrera implícita: todos los hilos ven `singular` y la fila pivote lista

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

    // 1. Construir matriz A = I - diag(rho) * VF en double
    std::vector<double> A(Nz * Nz);
    for (int i = 0; i < N; ++i) {
        double rho_i = reflectivities[i];
        for (int j = 0; j < N; ++j) {
            double vf_val = view_factors[(size_t)i * N + j];
            A[(size_t)i * N + j] = ((i == j) ? 1.0 : 0.0) - rho_i * vf_val;
        }
    }

    // 2. Invertir A una sola vez O(N^3)
    std::vector<double> A_inv(Nz * Nz);
    if (!invert_double_matrix(N, A.data(), A_inv.data())) {
        return -2;
    }

    // 3. Precomputar matriz de acoplamiento óptico M = VF * A_inv (N x N) en double
    //    y convertirla a float para el bucle horario.
    std::vector<float> M_f(Nz * Nz);
    {
        std::vector<double> M(Nz * Nz, 0.0);

        // Cada hilo escribe filas i distintas de M -> sin carreras; orden de suma por fila intacto.
        // schedule(dynamic, 16): el coste por fila depende de cuántos |vf_ik| > 1e-12 hay (VF dispersa).
#pragma omp parallel for schedule(dynamic, 16) if(N >= 256)
        for (int i = 0; i < N; ++i) {
            for (int k = 0; k < N; ++k) {
                double vf_ik = view_factors[(size_t)i * N + k];
                if (std::fabs(vf_ik) > 1e-12) {
                    const double* a_row = &A_inv[(size_t)k * N];
                    double* m_row = &M[(size_t)i * N];
                    for (int j = 0; j < N; ++j) {
                        m_row[j] += vf_ik * a_row[j];
                    }
                }
            }
        }
        for (size_t idx = 0; idx < Nz * Nz; ++idx) {
            M_f[idx] = (float)M[idx];
        }
    }

    // 4. Detectar timesteps con radiación (RHS(k,t) = (beam+diffuse)*rho(k) > 0 para algún k;
    //    sin umbral: solo se descartan las horas estrictamente nulas) y compactar RHS solo para
    //    esos T_day pasos: rhs_day[k * T_day + td]
    std::vector<uint8_t> has_rad(Tz, 0);
    for (int k = 0; k < N; ++k) {
        const float* b_row = &beam_irradiance[(size_t)k * T];
        const float* d_row = &diffuse_irradiance[(size_t)k * T];
        const double rho_k = (double)reflectivities[k];
        for (int t = 0; t < T; ++t) {
            double r = (double)(b_row[t] + d_row[t]) * rho_k;
            if (r > 0.0) has_rad[t] = 1;
        }
    }

    std::vector<int> day_idx;
    day_idx.reserve(Tz);
    for (int t = 0; t < T; ++t) {
        if (has_rad[t]) day_idx.push_back(t);
    }
    const size_t T_day = day_idx.size();

    // Todo a cero (horas nocturnas incluidas); las diurnas se sobrescriben al final
    std::fill(reflected_irradiance, reflected_irradiance + Nz * Tz, 0.0f);

    if (T_day == 0) {
        return 0;
    }

    std::vector<float> rhs_day(Nz * T_day);
    for (int k = 0; k < N; ++k) {
        const float* b_row = &beam_irradiance[(size_t)k * T];
        const float* d_row = &diffuse_irradiance[(size_t)k * T];
        const double rho_k = (double)reflectivities[k];
        float* rd_row = &rhs_day[(size_t)k * T_day];
        for (size_t td = 0; td < T_day; ++td) {
            const int t = day_idx[td];
            rd_row[td] = (float)((double)(b_row[t] + d_row[t]) * rho_k);
        }
    }

    // 5. reflected(i, td) = sum_k M(i, k) * rhs(k, td)
    //    SAXPY: i fuera, k desenrollado x4, td (contiguo) dentro. M_f y rhs_day siguen en float
    //    (ancho de banda), pero el acumulador por fila es double; un único cast a float al final.
    //
    //    OpenMP: el bucle exterior `i` se reparte entre hilos. El acumulador double `out_i` es
    //    privado de cada hilo (declarado dentro de la región paralela) y se reutiliza entre las
    //    iteraciones `i` de ese hilo con std::fill (sin reasignaciones dinámicas). Cada fila `i`
    //    se acumula con el mismo orden que en secuencial -> resultado idéntico.
#pragma omp parallel
    {
        std::vector<double> out_i(T_day, 0.0);

#pragma omp for schedule(static)
        for (int i = 0; i < N; ++i) {
            double* __restrict o = out_i.data();
            std::fill(out_i.begin(), out_i.end(), 0.0);
            const float* m_row = &M_f[(size_t)i * N];

            int k = 0;
            for (; k + 4 <= N; k += 4) {
                const double m0 = (double)m_row[k + 0];
                const double m1 = (double)m_row[k + 1];
                const double m2 = (double)m_row[k + 2];
                const double m3 = (double)m_row[k + 3];
                const float* __restrict r0 = &rhs_day[(size_t)(k + 0) * T_day];
                const float* __restrict r1 = &rhs_day[(size_t)(k + 1) * T_day];
                const float* __restrict r2 = &rhs_day[(size_t)(k + 2) * T_day];
                const float* __restrict r3 = &rhs_day[(size_t)(k + 3) * T_day];
                for (size_t td = 0; td < T_day; ++td) {
                    o[td] += m0 * (double)r0[td] + m1 * (double)r1[td]
                           + m2 * (double)r2[td] + m3 * (double)r3[td];
                }
            }
            for (; k < N; ++k) {
                const double m0 = (double)m_row[k];
                const float* __restrict r0 = &rhs_day[(size_t)k * T_day];
                for (size_t td = 0; td < T_day; ++td) {
                    o[td] += m0 * (double)r0[td];
                }
            }

            // Volcado a las columnas activas (las nocturnas ya están a 0.0f): único cast a float.
            // Cada fila `i` es exclusiva de un hilo -> sin carreras.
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

    std::vector<float> vf_sky_occ(N, 0.0f);
    std::vector<float> vf_sky_unocc(N, 0.0f);

    // Calcular factores de visión hacia el cielo por celda (cada hilo escribe su propia celda i)
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float nx = cell_normals[(size_t)i * 3 + 0];
        float ny = cell_normals[(size_t)i * 3 + 1];
        float nz = cell_normals[(size_t)i * 3 + 2];

        double sum_occ = 0.0;
        double sum_unocc = 0.0;

        for (int p = 0; p < P; ++p) {
            float px = patch_dirs[(size_t)p * 3 + 0];
            float py = patch_dirs[(size_t)p * 3 + 1];
            float pz = patch_dirs[(size_t)p * 3 + 2];

            float dot = nx * px + ny * py + nz * pz;
            float cos_theta = (dot > 0.0f) ? dot : 0.0f;

            float w = omega_vec[p];
            float tau = tau_matrix[(size_t)i * P + p];

            sum_occ += (double)(cos_theta * tau * w);
            if (sky_mask[p]) {
                sum_unocc += (double)(cos_theta * w);
            }
        }

        vf_sky_occ[i] = (float)sum_occ;
        vf_sky_unocc[i] = (float)sum_unocc;
    }

    // Difusión horaria = vf * diffuse_horiz_used (filas i independientes)
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        float vocc = vf_sky_occ[i];
        float vunocc = vf_sky_unocc[i];
        float* diff_row = &diffuse_irradiance[(size_t)i * T];
        float* unocc_row = &unoccluded_diffuse[(size_t)i * T];

        for (int t = 0; t < T; ++t) {
            float d_horiz = diffuse_horiz_used[t];
            diff_row[t] = vocc * d_horiz;
            unocc_row[t] = vunocc * d_horiz;
        }
    }

    return 0;
}
