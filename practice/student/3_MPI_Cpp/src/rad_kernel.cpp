#include "rad_kernel.h"
#include "hipatia_mpi.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#ifndef _OPENMP
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

namespace {

const double RAD_PI = 3.14159265358979323846;
const double SOLAR_CONSTANT = 1367.0;

// Intervalos de claridad celeste y tabla empírica de coeficientes del modelo de cielo anisótropo
const double ANISO_EPS_BINS[8] = {
    1.0, 1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2
};

const double ANISO_COEFFS[8][20] = {
    { 1.3525,  -0.2576,  -0.2690,  -1.4366,  -0.7670,   0.0007,   1.2734,  -0.1233,
      2.8000,   0.6004,   1.2375,   1.0000,   1.8734,   0.6297,   0.9738,   0.2809,
      0.0356,  -0.1246,  -0.5718,   0.9938},
    {-1.2219,  -0.7730,   1.4148,   1.1016,  -0.2054,   0.0367,  -3.9128,   0.9156,
      6.9750,   0.1774,   6.4477,  -0.1239,  -1.5798,  -0.5081,  -1.7812,   0.1080,
      0.2624,   0.0672,  -0.2190,  -0.4285},
    {-1.1000,  -0.2515,   0.8952,   0.0156,   0.2782,  -0.1812,  -4.5000,   1.1766,
     24.7219, -13.0812, -37.7000,  34.8438,  -5.0000,   1.5218,   3.9229,  -2.6204,
     -0.0156,   0.1597,   0.4199,  -0.5562},
    {-0.5484,  -0.6654,  -0.2672,   0.7117,   0.7234,  -0.6219,  -5.6812,   2.6297,
     33.3389, -18.3000, -62.2500,  52.0781,  -3.5000,   0.0016,   1.1477,   0.1062,
      0.4659,  -0.3296,  -0.0876,  -0.0329},
    {-0.6000,  -0.3566,  -2.5000,   2.3250,   0.2937,   0.0496,  -5.6812,   1.8415,
     21.0000,  -4.7656, -21.5906,   7.2492,  -3.5000,  -0.1554,   1.4062,   0.3988,
      0.0032,   0.0766,  -0.0656,  -0.1294},
    {-1.0156,  -0.3670,   1.0078,   1.4051,   0.2875,  -0.5328,  -3.8500,   3.3750,
     14.0000,  -0.9999,  -7.1406,   7.5469,  -3.4000,  -0.1078,  -1.0750,   1.5702,
     -0.0672,   0.4016,   0.3017,  -0.4844},
    {-1.0000,   0.0211,   0.5025,  -0.5119,  -0.3000,   0.1922,   0.7023,  -1.6317,
     19.0000,  -5.0000,   1.2438,  -1.9094,  -4.0000,   0.0250,   0.3844,   0.2656,
      1.0468,  -0.3788,  -2.4517,   1.4656},
    {-1.0500,   0.0289,   0.4260,   0.3590,  -0.3250,   0.1156,   0.7781,   0.0025,
     31.0625, -14.5000, -46.1148,  55.3750,  -7.2312,   0.4050,  13.3500,   0.6234,
      1.5000,  -0.6426,   1.8564,   0.5636}
};

inline double clamp_fp64(double v, double lo, double hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline double aniso_linear_coeff(const double* cf, int i0, double Z, double delta_eff) {
    return cf[i0] + cf[i0 + 1] * Z + delta_eff * (cf[i0 + 2] + cf[i0 + 3] * Z);
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Utilidades MPI
// ---------------------------------------------------------------------------------------------

struct Partition {
    std::vector<int> start;
    std::vector<int> cnt;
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
            } // barrera implícita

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

    int rank = 0, world_size = 1;
    if (hipatia_mpi_ensure(rank, world_size) != 0) return -4;
    const bool use_mpi = (world_size > 1);

    const Partition part = make_partition((int)N, world_size);
    const int i_start = part.start[(size_t)rank];
    const int local_N = part.cnt[(size_t)rank];
    const size_t local_Nz = (size_t)local_N;

    // 1. Construir matriz A = I - diag(rho) * VF en double
    std::vector<double> A(Nz * Nz);
#pragma omp parallel for schedule(static) if(N >= 256)
    for (int i = 0; i < N; ++i) {
        const double rho_i = static_cast<double>(reflectivities[i]);
        const float* __restrict vf_row = &view_factors[(size_t)i * N];
        double* __restrict a_row = &A[(size_t)i * N];
        for (int j = 0; j < N; ++j) {
            a_row[j] = ((i == j) ? 1.0 : 0.0) - rho_i * static_cast<double>(vf_row[j]);
        }
    }

    // 2. Invertir A una sola vez O(N^3) en double
    std::vector<double> A_inv(Nz * Nz);
    if (!invert_double_matrix(N, A.data(), A_inv.data())) {
        return -2;
    }
    std::vector<double>().swap(A);

    // 3. Precomputar SOLO las filas locales de M = VF * A_inv (local_N x N) en double
    std::vector<double> M(local_Nz * Nz, 0.0);

#pragma omp parallel for schedule(dynamic, 16) if(N >= 256)
    for (int il = 0; il < local_N; ++il) {
        const int i = i_start + il;
        double* m_row = &M[(size_t)il * N];
        for (int k = 0; k < N; ++k) {
            const double vf_ik = static_cast<double>(view_factors[(size_t)i * N + k]);
            if (vf_ik != 0.0) {
                const double* a_row = &A_inv[(size_t)k * N];
                for (int j = 0; j < N; ++j) {
                    m_row[j] += vf_ik * a_row[j];
                }
            }
        }
    }
    std::vector<double>().swap(A_inv);

    // 4. Detectar timesteps activos en double y compactar rhs_day en double
    std::vector<uint8_t> has_rad(Tz, 0);
    for (int k = 0; k < N; ++k) {
        const float* b_row = &beam_irradiance[(size_t)k * T];
        const float* d_row = &diffuse_irradiance[(size_t)k * T];
        const double rho_k = static_cast<double>(reflectivities[k]);
        for (int t = 0; t < T; ++t) {
            const double r = (static_cast<double>(b_row[t]) + static_cast<double>(d_row[t])) * rho_k;
            if (r > 0.0) has_rad[t] = 1;
        }
    }

    std::vector<int> day_idx;
    day_idx.reserve(Tz);
    for (int t = 0; t < T; ++t) {
        if (has_rad[t]) day_idx.push_back(t);
    }
    const size_t T_day = day_idx.size();

    if (T_day == 0) {
        std::fill(reflected_irradiance, reflected_irradiance + Nz * Tz, 0.0f);
        return 0;
    }

    if (use_mpi && (Nz * T_day > (size_t)INT_MAX)) {
        return -3;
    }

    std::vector<float> packed;
    if (use_mpi) {
        packed.resize(Nz * T_day);
    } else {
        std::fill(reflected_irradiance, reflected_irradiance + Nz * Tz, 0.0f);
    }

    std::vector<double> rhs_day(Nz * T_day);
#pragma omp parallel for schedule(static) if(N >= 256)
    for (int k = 0; k < N; ++k) {
        const float* __restrict b_row = &beam_irradiance[(size_t)k * T];
        const float* __restrict d_row = &diffuse_irradiance[(size_t)k * T];
        const double rho_k = static_cast<double>(reflectivities[k]);
        double* __restrict rd_row = &rhs_day[(size_t)k * T_day];
        for (size_t td = 0; td < T_day; ++td) {
            const int t = day_idx[td];
            rd_row[td] = (static_cast<double>(b_row[t]) + static_cast<double>(d_row[t])) * rho_k;
        }
    }

    // 5. reflected(i, td) = sum_k M(i, k) * rhs(k, td) en double (FP64)
#pragma omp parallel
    {
        std::vector<double> out_i(T_day, 0.0);

#pragma omp for schedule(guided)
        for (int il = 0; il < local_N; ++il) {
            double* __restrict o = out_i.data();
            std::fill(out_i.begin(), out_i.end(), 0.0);
            const double* m_row = &M[(size_t)il * N];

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

            const size_t gi = (size_t)i_start + (size_t)il;
            if (use_mpi) {
                float* dst = &packed[gi * T_day];
                for (size_t td = 0; td < T_day; ++td) dst[td] = static_cast<float>(o[td]);
            } else {
                float* dst = &reflected_irradiance[gi * Tz];
                for (size_t td = 0; td < T_day; ++td) dst[day_idx[td]] = static_cast<float>(o[td]);
            }
        }
    }

    // 6. Único Allgatherv final (solo columnas diurnas) y desempaquetado local
    if (use_mpi) {
        std::vector<int> counts, displs;
        make_gather_layout(part, T_day, counts, displs);
        MPI_Allgatherv(MPI_IN_PLACE, counts[(size_t)rank], MPI_FLOAT,
                       packed.data(), counts.data(), displs.data(),
                       MPI_FLOAT, MPI_COMM_WORLD);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float* __restrict dst = &reflected_irradiance[(size_t)i * Tz];
            const float* __restrict src = &packed[(size_t)i * T_day];
            std::fill(dst, dst + Tz, 0.0f);
            for (size_t td = 0; td < T_day; ++td) dst[day_idx[td]] = src[td];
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

    int rank = 0, world_size = 1;
    if (hipatia_mpi_ensure(rank, world_size) != 0) return -4;
    const bool use_mpi = (world_size > 1);

    const Partition part = make_partition((int)N, world_size);
    const int i_start = part.start[(size_t)rank];
    const int local_N = part.cnt[(size_t)rank];

    std::vector<double> vf_pair((size_t)N * 2, 0.0);

#pragma omp parallel for schedule(static)
    for (int il = 0; il < local_N; ++il) {
        const int i = i_start + il;
        const double nx = static_cast<double>(cell_normals[(size_t)i * 3 + 0]);
        const double ny = static_cast<double>(cell_normals[(size_t)i * 3 + 1]);
        const double nz = static_cast<double>(cell_normals[(size_t)i * 3 + 2]);

        double sum_occ = 0.0;
        double sum_unocc = 0.0;

        for (int p = 0; p < P; ++p) {
            const double px = static_cast<double>(patch_dirs[(size_t)p * 3 + 0]);
            const double py = static_cast<double>(patch_dirs[(size_t)p * 3 + 1]);
            const double pz = static_cast<double>(patch_dirs[(size_t)p * 3 + 2]);

            const double dot = nx * px + ny * py + nz * pz;
            const double cos_theta = (dot > 0.0) ? dot : 0.0;

            const double w = static_cast<double>(omega_vec[p]);
            const double tau = static_cast<double>(tau_matrix[(size_t)i * P + p]);

            sum_occ += cos_theta * tau * w;
            if (sky_mask[p]) {
                sum_unocc += cos_theta * w;
            }
        }

        vf_pair[(size_t)i * 2 + 0] = sum_occ;
        vf_pair[(size_t)i * 2 + 1] = sum_unocc;
    }

    if (use_mpi) {
        std::vector<int> counts, displs;
        make_gather_layout(part, 2, counts, displs);
        MPI_Allgatherv(MPI_IN_PLACE, counts[(size_t)rank], MPI_DOUBLE,
                       vf_pair.data(), counts.data(), displs.data(),
                       MPI_DOUBLE, MPI_COMM_WORLD);
    }

#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const double vocc = vf_pair[(size_t)i * 2 + 0];
        const double vunocc = vf_pair[(size_t)i * 2 + 1];
        float* diff_row = &diffuse_irradiance[(size_t)i * (size_t)T];
        float* unocc_row = &unoccluded_diffuse[(size_t)i * (size_t)T];

        for (int t = 0; t < T; ++t) {
            const double d_horiz = static_cast<double>(diffuse_horiz_used[t]);
            diff_row[t] = static_cast<float>(vocc * d_horiz);
            unocc_row[t] = static_cast<float>(vunocc * d_horiz);
        }
    }

    return 0;
}

int run_diffuse_anisotropic_c(
    int32_t N,
    int32_t P,
    int32_t T,
    const float* cell_normals_enu,
    const double* patch_az_rad,
    const double* patch_elev_rad,
    const double* patch_area_fraction,
    const float* tau_matrix,
    const float* diffuse_horiz,
    const float* direct_horiz,
    const float* solar_az_deg,
    const float* solar_elev_deg,
    double min_solar_elevation,
    float* diffuse_irradiance,
    float* unoccluded_diffuse
) {
    if (!cell_normals_enu || !patch_az_rad || !patch_elev_rad || !patch_area_fraction ||
        !tau_matrix || !diffuse_horiz || !direct_horiz || !solar_az_deg || !solar_elev_deg ||
        !diffuse_irradiance || !unoccluded_diffuse || N <= 0 || P <= 0 || T <= 0) {
        return -1;
    }

    int rank = 0, world_size = 1;
    if (hipatia_mpi_ensure(rank, world_size) != 0) return -4;
    const bool use_mpi = (world_size > 1);

    const Partition part = make_partition((int)N, world_size);
    const int i_start = part.start[(size_t)rank];
    const int local_N = part.cnt[(size_t)rank];

    const size_t Nz = (size_t)N;
    const size_t Pz = (size_t)P;
    const size_t Tz = (size_t)T;

    std::vector<double> eps0(Tz, 1.0);
    if (T == 8760) {
        for (int t = 0; t < T; ++t) {
            const int day_of_year = (t / 24) + 1;
            const double gamma_doy = 2.0 * RAD_PI * static_cast<double>(day_of_year - 1) / 365.0;
            eps0[(size_t)t] = 1.000110
                            + 0.034221 * std::cos(gamma_doy)
                            + 0.001280 * std::sin(gamma_doy)
                            + 0.000719 * std::cos(2.0 * gamma_doy)
                            + 0.000077 * std::sin(2.0 * gamma_doy);
        }
    }

    std::vector<double> cell_normals(Nz * 3);
    for (int i = 0; i < N; ++i) {
        cell_normals[(size_t)i * 3 + 0] = static_cast<double>(cell_normals_enu[(size_t)i * 3 + 0]);
        cell_normals[(size_t)i * 3 + 1] = static_cast<double>(cell_normals_enu[(size_t)i * 3 + 2]);
        cell_normals[(size_t)i * 3 + 2] = -static_cast<double>(cell_normals_enu[(size_t)i * 3 + 1]);
    }

    double af_sum = 0.0;
    for (int p = 0; p < P; ++p) {
        af_sum += patch_area_fraction[p];
    }

    std::vector<uint8_t> sky_mask(Pz, 0);
    std::vector<double> cos_zeta(Pz);
    std::vector<double> cos_zeta_safe(Pz);
    std::vector<double> patch_dirs(Pz * 3);
    std::vector<double> omega_vec(Pz);

    for (int p = 0; p < P; ++p) {
        const double elev = patch_elev_rad[p];
        const double az = patch_az_rad[p];
        sky_mask[(size_t)p] = (elev > 0.0) ? 1 : 0;
        const double zenith = RAD_PI * 0.5 - elev;
        const double cz = std::cos(zenith);
        cos_zeta[(size_t)p] = cz;
        cos_zeta_safe[(size_t)p] = (cz > 0.017) ? cz : 0.017;
        patch_dirs[(size_t)p * 3 + 0] = std::cos(elev) * std::sin(az);
        patch_dirs[(size_t)p * 3 + 1] = std::sin(elev);
        patch_dirs[(size_t)p * 3 + 2] = -std::cos(elev) * std::cos(az);
        omega_vec[(size_t)p] = (af_sum > 0.0)
            ? (4.0 * RAD_PI * (patch_area_fraction[p] / af_sum))
            : (4.0 * RAD_PI / static_cast<double>(P));
    }

    std::vector<int> active_t;
    active_t.reserve(Tz);
    for (int t = 0; t < T; ++t) {
        if (static_cast<double>(solar_elev_deg[t]) >= min_solar_elevation) {
            active_t.push_back(t);
        }
    }

    const size_t T_act = active_t.size();
    if (T_act == 0) {
        std::fill(diffuse_irradiance, diffuse_irradiance + Nz * Tz, 0.0f);
        std::fill(unoccluded_diffuse, unoccluded_diffuse + Nz * Tz, 0.0f);
        return 0;
    }

    if (use_mpi && (Nz * T_act > (size_t)INT_MAX)) {
        return -3;
    }

    const int T_act_i = static_cast<int>(T_act);
    std::vector<double> l_vi(Pz * T_act, 0.0);
    std::vector<double> K_vec(T_act, 0.0);

#pragma omp parallel for schedule(static)
    for (int td_i = 0; td_i < T_act_i; ++td_i) {
        const size_t td = static_cast<size_t>(td_i);
        const int t = active_t[td];
        const double s_elev_deg = static_cast<double>(solar_elev_deg[t]);
        const double s_az_deg = static_cast<double>(solar_az_deg[t]);
        const double dhi = static_cast<double>(diffuse_horiz[t]);
        const double bhi = static_cast<double>(direct_horiz[t]);

        const double s_elev_rad = s_elev_deg * (RAD_PI / 180.0);
        const double s_zen_deg = 90.0 - s_elev_deg;
        const double Z = s_zen_deg * (RAD_PI / 180.0);
        const double sin_elev = std::sin(s_elev_rad);
        const double dni = (std::fabs(sin_elev) > 1e-12) ? (bhi / sin_elev) : 0.0;

        const double cos_z_ky = std::cos(Z);
        const double am = (s_zen_deg < 90.0)
            ? (1.0 / (cos_z_ky + 0.50572 * std::pow(96.07995 - s_zen_deg, -1.6364)))
            : 0.0;

        const double ktz3 = 1.041 * Z * Z * Z;
        const double epsilon = (dhi > 1e-3)
            ? (((dhi + dni) / dhi + ktz3) / (1.0 + ktz3))
            : 1.0;
        const double delta = dhi * am / (SOLAR_CONSTANT * eps0[(size_t)t]);

        int bin_idx = static_cast<int>(std::upper_bound(ANISO_EPS_BINS, ANISO_EPS_BINS + 8, epsilon) - ANISO_EPS_BINS) - 1;
        if (bin_idx < 0) bin_idx = 0;
        if (bin_idx > 7) bin_idx = 7;

        const double* cf = ANISO_COEFFS[bin_idx];
        const double delta_eff = ((epsilon > 1.065) && (epsilon < 2.8))
            ? ((delta < 0.2) ? 0.2 : delta)
            : delta;

        const double a_c = aniso_linear_coeff(cf, 0, Z, delta_eff);
        const double b_c = aniso_linear_coeff(cf, 4, Z, delta_eff);
        const double e_c = aniso_linear_coeff(cf, 16, Z, delta_eff);

        double c_c = 0.0;
        double d_c = 0.0;
        if (bin_idx == 0) {
            const double c_base = delta_eff * (cf[8] + cf[9] * Z);
            c_c = std::exp(std::pow(c_base, cf[10])) - cf[11];
            d_c = -std::exp(delta_eff * (cf[12] + cf[13] * Z)) + cf[14] + delta_eff * cf[15];
        } else {
            c_c = aniso_linear_coeff(cf, 8, Z, delta_eff);
            d_c = aniso_linear_coeff(cf, 12, Z, delta_eff);
        }

        const double s_az_rad = s_az_deg * (RAD_PI / 180.0);
        const double sx = std::cos(s_elev_rad) * std::sin(s_az_rad);
        const double sy = std::sin(s_elev_rad);
        const double sz = -std::cos(s_elev_rad) * std::cos(s_az_rad);

        double norm_sum = 0.0;
        for (int p = 0; p < P; ++p) {
            const double cos_g = clamp_fp64(
                patch_dirs[(size_t)p * 3 + 0] * sx +
                patch_dirs[(size_t)p * 3 + 1] * sy +
                patch_dirs[(size_t)p * 3 + 2] * sz,
                -1.0, 1.0
            );
            const double gamma = std::acos(cos_g);
            const double exp_arg = clamp_fp64(b_c / cos_zeta_safe[(size_t)p], -50.0, 50.0);
            double phi = 1.0 + a_c * std::exp(exp_arg);
            if (phi < 0.0) phi = 0.0;
            double psi = 1.0 + c_c * std::exp(d_c * gamma) + e_c * cos_g * cos_g;
            if (psi < 0.0) psi = 0.0;
            const double rad = phi * psi;
            l_vi[(size_t)p * T_act + td] = rad;
            if (sky_mask[(size_t)p]) {
                norm_sum += rad * cos_zeta[(size_t)p] * omega_vec[(size_t)p];
            }
        }
        K_vec[td] = (norm_sum > 1e-6) ? (dhi / norm_sum) : 0.0;
    }

    std::vector<float> packed_occ;
    std::vector<float> packed_unocc;
    if (use_mpi) {
        packed_occ.resize(Nz * T_act);
        packed_unocc.resize(Nz * T_act);
    } else {
        std::fill(diffuse_irradiance, diffuse_irradiance + Nz * Tz, 0.0f);
        std::fill(unoccluded_diffuse, unoccluded_diffuse + Nz * Tz, 0.0f);
    }

#pragma omp parallel
    {
        std::vector<double> sum_occ(T_act);
        std::vector<double> sum_unocc(T_act);

#pragma omp for schedule(guided)
        for (int il = 0; il < local_N; ++il) {
            const int i = i_start + il;
            std::fill(sum_occ.begin(), sum_occ.end(), 0.0);
            std::fill(sum_unocc.begin(), sum_unocc.end(), 0.0);

            const double nx = cell_normals[(size_t)i * 3 + 0];
            const double ny = cell_normals[(size_t)i * 3 + 1];
            const double nz = cell_normals[(size_t)i * 3 + 2];
            const float* tau_row = &tau_matrix[(size_t)i * P];
            double* __restrict occ_ptr = sum_occ.data();
            double* __restrict unocc_ptr = sum_unocc.data();

            for (int p = 0; p < P; ++p) {
                const double dot = nx * patch_dirs[(size_t)p * 3 + 0]
                                 + ny * patch_dirs[(size_t)p * 3 + 1]
                                 + nz * patch_dirs[(size_t)p * 3 + 2];
                if (dot <= 0.0) continue;

                const double w_base = dot * omega_vec[(size_t)p];
                const double w_occ = w_base * static_cast<double>(tau_row[p]);
                const bool is_sky = (sky_mask[(size_t)p] != 0);
                const double* __restrict l_row = &l_vi[(size_t)p * T_act];

                if (w_occ > 0.0 && is_sky) {
                    for (size_t td = 0; td < T_act; ++td) {
                        const double lv = l_row[td];
                        occ_ptr[td] += w_occ * lv;
                        unocc_ptr[td] += w_base * lv;
                    }
                } else if (w_occ > 0.0) {
                    for (size_t td = 0; td < T_act; ++td) {
                        occ_ptr[td] += w_occ * l_row[td];
                    }
                } else if (is_sky) {
                    for (size_t td = 0; td < T_act; ++td) {
                        unocc_ptr[td] += w_base * l_row[td];
                    }
                }
            }

            const size_t gi = (size_t)i;
            if (use_mpi) {
                float* dst_occ = &packed_occ[gi * T_act];
                float* dst_unocc = &packed_unocc[gi * T_act];
                for (size_t td = 0; td < T_act; ++td) {
                    const double k_val = K_vec[td];
                    const double val_occ = occ_ptr[td] * k_val;
                    const double val_unocc = unocc_ptr[td] * k_val;
                    dst_occ[td] = static_cast<float>((val_occ > 0.0) ? val_occ : 0.0);
                    dst_unocc[td] = static_cast<float>((val_unocc > 0.0) ? val_unocc : 0.0);
                }
            } else {
                float* dst_occ = &diffuse_irradiance[gi * Tz];
                float* dst_unocc = &unoccluded_diffuse[gi * Tz];
                for (size_t td = 0; td < T_act; ++td) {
                    const int t = active_t[td];
                    const double k_val = K_vec[td];
                    const double val_occ = occ_ptr[td] * k_val;
                    const double val_unocc = unocc_ptr[td] * k_val;
                    dst_occ[t] = static_cast<float>((val_occ > 0.0) ? val_occ : 0.0);
                    dst_unocc[t] = static_cast<float>((val_unocc > 0.0) ? val_unocc : 0.0);
                }
            }
        }
    }

    if (use_mpi) {
        std::vector<int> counts, displs;
        make_gather_layout(part, T_act, counts, displs);
        MPI_Allgatherv(MPI_IN_PLACE, counts[(size_t)rank], MPI_FLOAT,
                       packed_occ.data(), counts.data(), displs.data(),
                       MPI_FLOAT, MPI_COMM_WORLD);
        MPI_Allgatherv(MPI_IN_PLACE, counts[(size_t)rank], MPI_FLOAT,
                       packed_unocc.data(), counts.data(), displs.data(),
                       MPI_FLOAT, MPI_COMM_WORLD);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float* __restrict dst_occ = &diffuse_irradiance[(size_t)i * Tz];
            float* __restrict dst_unocc = &unoccluded_diffuse[(size_t)i * Tz];
            const float* __restrict src_occ = &packed_occ[(size_t)i * T_act];
            const float* __restrict src_unocc = &packed_unocc[(size_t)i * T_act];
            std::fill(dst_occ, dst_occ + Tz, 0.0f);
            std::fill(dst_unocc, dst_unocc + Tz, 0.0f);
            for (size_t td = 0; td < T_act; ++td) {
                const int t = active_t[td];
                dst_occ[t] = src_occ[td];
                dst_unocc[t] = src_unocc[td];
            }
        }
    }

    return 0;
}
