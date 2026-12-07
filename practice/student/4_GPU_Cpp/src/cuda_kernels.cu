#include "cuda_kernels.h"

#if USE_CUDA

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

std::mutex g_stats_mtx;
HipatiaGpuStats g_stats = {1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
char g_device_name[256] = "CUDA Device (uninitialized)";
int g_device_checked = -1; // -1 = no comprobado, 0 = no disponible, 1 = disponible

bool profile_verbose() {
    const char* s = std::getenv("HIPATIA_GPU_PROFILE");
    return s && (std::strcmp(s, "1") == 0 || std::strcmp(s, "true") == 0);
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)) != cudaSuccess) {
            ptr = nullptr;
            count = 0;
            return false;
        }
        count = n;
        return true;
    }

    bool zero() {
        if (!ptr || count == 0) return true;
        return cudaMemset(ptr, 0, count * sizeof(T)) == cudaSuccess;
    }

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

struct CudaTimer {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    bool valid = false;

    CudaTimer() {
        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            valid = true;
        }
    }
    ~CudaTimer() {
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }

    void tic() {
        if (valid) cudaEventRecord(ev0, 0);
    }

    double toc_ms() {
        if (!valid) {
            cudaDeviceSynchronize();
            return 0.0;
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        return static_cast<double>(ms);
    }
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)
__device__ inline double atomic_add_double(double* address, double val) {
    unsigned long long int* addr_as_ull = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *addr_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(
            addr_as_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    } while (assumed != old);
    return __longlong_as_double(old);
}
#else
__device__ inline double atomic_add_double(double* address, double val) {
    return atomicAdd(address, val);
}
#endif

// =============================================================================
// Kernels CUDA auxiliares y fallback tiled GEMM en memoria compartida (FP64)
// =============================================================================
__global__ void cast_vf_float_to_double_kernel(size_t n, const float* __restrict src, double* __restrict dst) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const double v = static_cast<double>(src[idx]);
        dst[idx] = (fabs(v) > 1e-12) ? v : 0.0;
    }
}

__global__ void cast_double_to_float_kernel(size_t n, const double* __restrict src, float* __restrict dst) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<float>(src[idx]);
    }
}

constexpr int TILE_DIM = 16;

// Fallback GEMM row-major en FP64 con tiles 16x16 en memoria compartida: C[M x N] = A[M x K] * B[K x N]
__global__ void dgemm_rowmajor_tiled_kernel(
    int M_rows,
    int N_cols,
    int K_dim,
    const double* __restrict A,
    const double* __restrict B,
    double* __restrict C
) {
    __shared__ double sA[TILE_DIM][TILE_DIM];
    __shared__ double sB[TILE_DIM][TILE_DIM];

    const int row = blockIdx.y * TILE_DIM + threadIdx.y;
    const int col = blockIdx.x * TILE_DIM + threadIdx.x;
    double acc = 0.0;

    const int num_tiles = (K_dim + TILE_DIM - 1) / TILE_DIM;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * TILE_DIM + threadIdx.x;
        const int b_row = t * TILE_DIM + threadIdx.y;

        sA[threadIdx.y][threadIdx.x] = (row < M_rows && a_col < K_dim)
            ? A[static_cast<size_t>(row) * K_dim + a_col] : 0.0;
        sB[threadIdx.y][threadIdx.x] = (b_row < K_dim && col < N_cols)
            ? B[static_cast<size_t>(b_row) * N_cols + col] : 0.0;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_DIM; ++k) {
            acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M_rows && col < N_cols) {
        C[static_cast<size_t>(row) * N_cols + col] = acc;
    }
}

// =============================================================================
// Kernel CUDA 1: Factores de visión + reducción Sky/Sink en precisión doble (FP64)
// =============================================================================
__global__ void view_factors_fp64_kernel(
    int32_t n_cells,
    int32_t n_patches,
    const double* __restrict a_all,
    const double* __restrict patch_area_fraction,
    const double* __restrict cell_normals,
    const int32_t* __restrict vf_targets,
    double* __restrict vf_accum_fp64
) {
    __shared__ double s_sink[256];
    __shared__ double s_sky[256];

    const int32_t i = static_cast<int32_t>(blockIdx.x);
    if (i >= n_cells) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t cols = n_cells + 2;

    const double nx = cell_normals[static_cast<size_t>(i) * 3 + 0];
    const double ny = cell_normals[static_cast<size_t>(i) * 3 + 1];
    const double nz = cell_normals[static_cast<size_t>(i) * 3 + 2];

    const int32_t* __restrict tgt_row = vf_targets + static_cast<size_t>(i) * n_patches;
    double* __restrict row_out = vf_accum_fp64 + static_cast<size_t>(i) * cols;

    double local_sink = 0.0;
    double local_sky = 0.0;

    for (int32_t p = tid; p < n_patches; p += static_cast<int32_t>(blockDim.x)) {
        const int32_t tgt = tgt_row[p];
        if (tgt < 0) continue;

        const double dot = a_all[static_cast<size_t>(p) * 3 + 0] * nx
                         + a_all[static_cast<size_t>(p) * 3 + 1] * ny
                         + a_all[static_cast<size_t>(p) * 3 + 2] * nz;
        if (dot > 0.0) {
            const double contrib = 4.0 * patch_area_fraction[p] * dot;
            if (tgt == n_cells) {
                local_sink += contrib;
            } else if (tgt == n_cells + 1) {
                local_sky += contrib;
            } else if (tgt < n_cells) {
                atomic_add_double(&row_out[tgt], contrib);
            }
        }
    }

    s_sink[tid] = local_sink;
    s_sky[tid] = local_sky;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sink[tid] += s_sink[tid + stride];
            s_sky[tid] += s_sky[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        row_out[n_cells] = s_sink[0];
        row_out[n_cells + 1] = s_sky[0];
    }
}

// =============================================================================
// Kernel CUDA 2: Trazado de rayos por (celda origen, parche ordenado q) en FP64
// =============================================================================
__global__ void view_ray_tracing_kernel(
    int32_t n_cells,
    int32_t n_patches,
    int32_t n_tri_max,
    const double* __restrict a_all,
    const int32_t* __restrict patch_order,
    const int32_t* __restrict q_band,
    const double* __restrict band_elevation,
    const double* __restrict band_key,
    const int32_t* __restrict cell_surface,
    const double* __restrict surface_normals,
    const double* __restrict plane_offset,
    const double* __restrict cell_tau,
    const double* __restrict cell_origins,
    const uint8_t* __restrict shared_wall_cells,
    const int32_t* __restrict contact_cell,
    const uint8_t* __restrict is_front,
    const double* __restrict tri_vertex,
    const double* __restrict tri_edge_u,
    const double* __restrict tri_edge_v,
    const double* __restrict tri_uu,
    const double* __restrict tri_uv,
    const double* __restrict tri_vv,
    const double* __restrict tri_denominator,
    const uint8_t* __restrict tri_valid,
    const int32_t* __restrict cand_offsets,
    const int32_t* __restrict cand_cells,
    const double* __restrict cand_min_inc,
    const double* __restrict cand_max_inc,
    const double* __restrict cand_az_min,
    const double* __restrict cand_az_max,
    const uint8_t* __restrict cand_az_wrap,
    int32_t* __restrict out_labels,
    double* __restrict out_tau
) {
    const int32_t origin_idx = static_cast<int32_t>(blockIdx.x);
    if (origin_idx >= n_cells) return;

    const double tol = 1e-6;
    const double tri_tol = 1e-7;

    int32_t* labels = out_labels + static_cast<size_t>(origin_idx) * n_patches;
    double* tau = out_tau + static_cast<size_t>(origin_idx) * n_patches;
    const uint8_t* front = is_front + static_cast<size_t>(origin_idx) * n_patches;

    if (shared_wall_cells[origin_idx]) {
        for (int32_t p = static_cast<int32_t>(threadIdx.x); p < n_patches; p += static_cast<int32_t>(blockDim.x)) {
            labels[p] = -2;
            tau[p] = 0.0;
        }
        return;
    }

    const int32_t touching = contact_cell[origin_idx];
    const bool has_contact = (touching >= 0);
    const double tau_touch = has_contact ? cell_tau[touching] : 1.0;

    const int32_t c_start = cand_offsets[origin_idx];
    const int32_t c_end = cand_offsets[origin_idx + 1];

    const double ox = cell_origins[static_cast<size_t>(origin_idx) * 3 + 0];
    const double oy = cell_origins[static_cast<size_t>(origin_idx) * 3 + 1];
    const double oz = cell_origins[static_cast<size_t>(origin_idx) * 3 + 2];

    for (int32_t q = static_cast<int32_t>(threadIdx.x); q < n_patches; q += static_cast<int32_t>(blockDim.x)) {
        const int32_t p = patch_order[q];
        const bool p_front = (front[p] != 0);

        int32_t lbl = labels[p];
        double tau_val = tau[p];

        if (has_contact && p_front) {
            lbl = touching;
            tau_val *= tau_touch;
        }

        if (!p_front || c_start >= c_end) {
            labels[p] = lbl;
            tau[p] = tau_val;
            continue;
        }

        const int32_t b = q_band[q];
        const double elev = band_elevation[b];
        const double key = band_key[q];
        const double band_base = static_cast<double>(b) * 10.0;

        const double ax = a_all[static_cast<size_t>(p) * 3 + 0];
        const double ay = a_all[static_cast<size_t>(p) * 3 + 1];
        const double az = a_all[static_cast<size_t>(p) * 3 + 2];

        int32_t prev_hit_surf = -1;
        int32_t best_obs = -1;
        double best_t = 0.0;

        for (int32_t c = c_start; c < c_end; ++c) {
            const int32_t obs = cand_cells[c];
            const int32_t surf = cell_surface[obs];
            if (surf == prev_hit_surf) continue;

            if (elev < cand_min_inc[c] - tol || elev > cand_max_inc[c] + tol) continue;

            const double kmin = band_base + cand_az_min[c];
            const double kmax = band_base + cand_az_max[c];
            const bool in_az = (cand_az_wrap[c] != 0)
                ? (key <= kmin + tol || key >= kmax - tol)
                : (key >= kmin - tol && key <= kmax + tol);
            if (!in_az) continue;

            const double nx = surface_normals[static_cast<size_t>(surf) * 3 + 0];
            const double ny = surface_normals[static_cast<size_t>(surf) * 3 + 1];
            const double nz = surface_normals[static_cast<size_t>(surf) * 3 + 2];

            const double a_dot_n = ax * nx + ay * ny + az * nz;
            if (a_dot_n >= -1e-10) continue;

            const double h = nx * ox + ny * oy + nz * oz - plane_offset[surf];
            const double t = h / (-a_dot_n);
            const double px = ox + t * ax;
            const double py = oy + t * ay;
            const double pz = oz + t * az;

            bool hit = false;
            const size_t tri_base = static_cast<size_t>(obs) * n_tri_max;
            for (int32_t tr = 0; tr < n_tri_max; ++tr) {
                const size_t idx = tri_base + tr;
                if (!tri_valid[idx]) continue;
                const double wx = px - tri_vertex[idx * 3 + 0];
                const double wy = py - tri_vertex[idx * 3 + 1];
                const double wz = pz - tri_vertex[idx * 3 + 2];
                const double ux = tri_edge_u[idx * 3 + 0];
                const double uy = tri_edge_u[idx * 3 + 1];
                const double uz = tri_edge_u[idx * 3 + 2];
                const double vx = tri_edge_v[idx * 3 + 0];
                const double vy = tri_edge_v[idx * 3 + 1];
                const double vz = tri_edge_v[idx * 3 + 2];
                const double wu = wx * ux + wy * uy + wz * uz;
                const double wv = wx * vx + wy * vy + wz * vz;
                const double inv_d = 1.0 / tri_denominator[idx];
                const double r = (tri_vv[idx] * wu - tri_uv[idx] * wv) * inv_d;
                const double s = (tri_uu[idx] * wv - tri_uv[idx] * wu) * inv_d;
                if (r >= -tri_tol && s >= -tri_tol && (r + s) <= 1.0 + tri_tol) {
                    hit = true;
                    break;
                }
            }

            if (hit) {
                tau_val *= cell_tau[obs];
                if (!has_contact) {
                    if (best_obs < 0 || t < best_t) {
                        best_obs = obs;
                        best_t = t;
                    }
                }
                prev_hit_surf = surf;
            }
        }

        if (!has_contact && best_obs >= 0) {
            lbl = best_obs;
        }
        labels[p] = lbl;
        tau[p] = tau_val;
    }
}

} // namespace

// =============================================================================
// API pública de gestión de GPU y telemetría
// =============================================================================
bool gpu_is_available() {
    const char* disable = std::getenv("HIPATIA_GPU_DISABLE");
    if (disable && (std::strcmp(disable, "1") == 0 || std::strcmp(disable, "true") == 0)) {
        return false;
    }

    std::lock_guard<std::mutex> lk(g_stats_mtx);
    if (g_device_checked >= 0) {
        return g_device_checked == 1;
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        g_device_checked = 0;
        g_stats.cuda_runtime_ok = 0;
        std::snprintf(g_device_name, sizeof(g_device_name), "No CUDA GPU detected (CPU OpenMP fallback)");
        return false;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        std::snprintf(
            g_device_name,
            sizeof(g_device_name),
            "%s (SM %d.%d, %.1f GB VRAM)",
            prop.name,
            prop.major,
            prop.minor,
            static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    g_device_checked = 1;
    g_stats.cuda_runtime_ok = 1;
    return true;
}

void gpu_reset_stats() {
    std::lock_guard<std::mutex> lk(g_stats_mtx);
    g_stats.view_h2d_ms = 0.0;
    g_stats.view_kernel_ms = 0.0;
    g_stats.view_d2h_ms = 0.0;
    g_stats.rad_h2d_ms = 0.0;
    g_stats.rad_kernel_ms = 0.0;
    g_stats.rad_d2h_ms = 0.0;
}

void gpu_get_stats(HipatiaGpuStats* out) {
    if (!out) return;
    gpu_is_available();
    std::lock_guard<std::mutex> lk(g_stats_mtx);
    *out = g_stats;
}

const char* gpu_get_device_name() {
    gpu_is_available();
    return g_device_name;
}

// =============================================================================
// Descarga CUDA para Rad: M = VF * A_inv (FP64) + out_day = M * rhs_day (FP64)
// =============================================================================
int cuda_rad_matmul_and_propagate(
    int32_t N,
    int32_t T,
    int32_t T_day,
    const float* h_view_factors,
    const double* h_A_inv,
    const double* h_rhs_day,
    const int32_t* h_day_idx,
    float* h_reflected_out
) {
    if (!gpu_is_available()) return -1;

    const size_t Nz = static_cast<size_t>(N);
    const size_t Tdz = static_cast<size_t>(T_day);
    const size_t NN = Nz * Nz;
    const size_t NTd = Nz * Tdz;

    CudaTimer timer;
    double h2d_ms = 0.0;
    double kern_ms = 0.0;
    double d2h_ms = 0.0;

    // 1) Preparar matriz M = VF * A_inv en FP64 en VRAM
    DevBuf<float> d_vf_f32;
    DevBuf<double> d_VF;
    DevBuf<double> d_A_inv;
    DevBuf<double> d_M;

    if (!d_vf_f32.alloc(NN) || !d_VF.alloc(NN) || !d_A_inv.alloc(NN) || !d_M.alloc(NN)) {
        return -2;
    }

    timer.tic();
    if (cudaMemcpy(d_vf_f32.ptr, h_view_factors, NN * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_A_inv.ptr, h_A_inv, NN * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        return -3;
    }
    h2d_ms += timer.toc_ms();

    cublasHandle_t cublas = nullptr;
    const bool has_cublas = (cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS);
    const char* force_tiled = std::getenv("HIPATIA_RAD_TILED_KERNEL");
    const bool use_cublas = has_cublas && !(force_tiled && std::strcmp(force_tiled, "1") == 0);

    timer.tic();
    {
        const unsigned int blk = 256;
        const unsigned int grd = static_cast<unsigned int>((NN + blk - 1) / blk);
        cast_vf_float_to_double_kernel<<<grd, blk>>>(NN, d_vf_f32.ptr, d_VF.ptr);
    }

    const double alpha = 1.0;
    const double beta = 0.0;
    bool gemm1_ok = false;

    if (use_cublas) {
        // Identidad row-major: M_row = VF_row * Ainv_row  <=>  M_col^T = Ainv_col^T * VF_col^T
        if (cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_A_inv.ptr, N, d_VF.ptr, N, &beta, d_M.ptr, N)
            == CUBLAS_STATUS_SUCCESS) {
            gemm1_ok = true;
        }
    }
    if (!gemm1_ok) {
        dim3 block(TILE_DIM, TILE_DIM);
        dim3 grid((N + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);
        dgemm_rowmajor_tiled_kernel<<<grid, block>>>(N, N, N, d_VF.ptr, d_A_inv.ptr, d_M.ptr);
        gemm1_ok = (cudaGetLastError() == cudaSuccess);
    }
    kern_ms += timer.toc_ms();

    // Liberar de inmediato buffers intermedios antes de alojar rhs_day / out_day
    d_vf_f32.reset();
    d_VF.reset();
    d_A_inv.reset();

    if (!gemm1_ok) {
        if (has_cublas) cublasDestroy(cublas);
        return -4;
    }

    // 2) Propagación horaria diurna en FP64: out_day[N x T_day] = M[N x N] * rhs_day[N x T_day]
    DevBuf<double> d_rhs_day;
    DevBuf<double> d_out_day;
    if (!d_rhs_day.alloc(NTd) || !d_out_day.alloc(NTd)) {
        if (has_cublas) cublasDestroy(cublas);
        return -5;
    }

    timer.tic();
    if (cudaMemcpy(d_rhs_day.ptr, h_rhs_day, NTd * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (has_cublas) cublasDestroy(cublas);
        return -6;
    }
    h2d_ms += timer.toc_ms();

    timer.tic();
    bool gemm2_ok = false;
    if (use_cublas) {
        // out_day_row (N x T_day) = M_row (N x N) * rhs_day_row (N x T_day)
        if (cublasDgemm(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                T_day, N, N,
                &alpha,
                d_rhs_day.ptr, T_day,
                d_M.ptr, N,
                &beta,
                d_out_day.ptr, T_day
            ) == CUBLAS_STATUS_SUCCESS) {
            gemm2_ok = true;
        }
    }
    if (!gemm2_ok) {
        dim3 block(TILE_DIM, TILE_DIM);
        dim3 grid((T_day + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);
        dgemm_rowmajor_tiled_kernel<<<grid, block>>>(N, T_day, N, d_M.ptr, d_rhs_day.ptr, d_out_day.ptr);
        gemm2_ok = (cudaGetLastError() == cudaSuccess);
    }
    kern_ms += timer.toc_ms();

    if (has_cublas) cublasDestroy(cublas);
    d_M.reset();
    d_rhs_day.reset();

    if (!gemm2_ok) {
        return -7;
    }

    // 3) Cast único FP64 -> FP32 en GPU para reducir a la mitad el ancho de banda PCIe D2H
    DevBuf<float> d_out_day_f32;
    if (!d_out_day_f32.alloc(NTd)) {
        return -8;
    }

    timer.tic();
    {
        const unsigned int blk = 256;
        const unsigned int grd = static_cast<unsigned int>((NTd + blk - 1) / blk);
        cast_double_to_float_kernel<<<grd, blk>>>(NTd, d_out_day.ptr, d_out_day_f32.ptr);
    }
    kern_ms += timer.toc_ms();
    d_out_day.reset();

    std::vector<float> h_out_day_f32(NTd);
    timer.tic();
    if (cudaMemcpy(h_out_day_f32.data(), d_out_day_f32.ptr, NTd * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -9;
    }
    cudaDeviceSynchronize();
    d2h_ms += timer.toc_ms();
    d_out_day_f32.reset();

    // Volcado paralelo sin carreras a las columnas diurnas (las nocturnas ya son 0.0f)
#pragma omp parallel for schedule(static) if(N >= 128)
    for (int i = 0; i < N; ++i) {
        const float* __restrict src = &h_out_day_f32[static_cast<size_t>(i) * Tdz];
        float* __restrict dst = &h_reflected_out[static_cast<size_t>(i) * static_cast<size_t>(T)];
        for (int td = 0; td < T_day; ++td) {
            dst[h_day_idx[td]] = src[td];
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_stats_mtx);
        g_stats.rad_h2d_ms += h2d_ms;
        g_stats.rad_kernel_ms += kern_ms;
        g_stats.rad_d2h_ms += d2h_ms;
    }

    if (profile_verbose()) {
        std::fprintf(
            stderr,
            "[CUDA Rad] N=%d T_day=%d | PCIe H2D=%.2f ms | Kernel(FP64)=%.2f ms | PCIe D2H=%.2f ms\n",
            N, T_day, h2d_ms, kern_ms, d2h_ms
        );
    }
    return 0;
}

// =============================================================================
// Descarga CUDA para View Factors: acumulación y reducción Sky/Sink en FP64
// =============================================================================
int cuda_view_factors(
    int32_t n_cells,
    int32_t n_patches,
    const double* h_a_all,
    const double* h_patch_area_fraction,
    const double* h_cell_normals,
    const int32_t* h_vf_targets,
    float* h_out_view_factors
) {
    if (!gpu_is_available() || n_cells <= 0 || n_patches <= 0) return -1;

    const size_t n_c = static_cast<size_t>(n_cells);
    const size_t n_p = static_cast<size_t>(n_patches);
    const size_t cols = n_c + 2;
    const size_t total_vf = n_c * cols;

    DevBuf<double> d_a_all;
    DevBuf<double> d_area_frac;
    DevBuf<double> d_normals;
    DevBuf<int32_t> d_targets;
    DevBuf<double> d_vf_fp64;
    DevBuf<float> d_vf_f32;

    if (!d_a_all.alloc(n_p * 3) || !d_area_frac.alloc(n_p) || !d_normals.alloc(n_c * 3) ||
        !d_targets.alloc(n_c * n_p) || !d_vf_fp64.alloc(total_vf) || !d_vf_f32.alloc(total_vf)) {
        return -2;
    }

    CudaTimer timer;
    timer.tic();
    if (cudaMemcpy(d_a_all.ptr, h_a_all, n_p * 3 * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_area_frac.ptr, h_patch_area_fraction, n_p * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_normals.ptr, h_cell_normals, n_c * 3 * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_targets.ptr, h_vf_targets, n_c * n_p * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        !d_vf_fp64.zero()) {
        return -3;
    }
    const double h2d_ms = timer.toc_ms();

    timer.tic();
    view_factors_fp64_kernel<<<static_cast<unsigned int>(n_cells), 256>>>(
        n_cells, n_patches,
        d_a_all.ptr, d_area_frac.ptr, d_normals.ptr, d_targets.ptr,
        d_vf_fp64.ptr
    );
    {
        const unsigned int blk = 256;
        const unsigned int grd = static_cast<unsigned int>((total_vf + blk - 1) / blk);
        cast_double_to_float_kernel<<<grd, blk>>>(total_vf, d_vf_fp64.ptr, d_vf_f32.ptr);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return -4;
    }
    const double kern_ms = timer.toc_ms();

    timer.tic();
    if (cudaMemcpy(h_out_view_factors, d_vf_f32.ptr, total_vf * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -5;
    }
    cudaDeviceSynchronize();
    const double d2h_ms = timer.toc_ms();

    {
        std::lock_guard<std::mutex> lk(g_stats_mtx);
        g_stats.view_h2d_ms += h2d_ms;
        g_stats.view_kernel_ms += kern_ms;
        g_stats.view_d2h_ms += d2h_ms;
    }

    if (profile_verbose()) {
        std::fprintf(
            stderr,
            "[CUDA ViewFactors] N=%d P=%d | PCIe H2D=%.2f ms | Kernel(FP64)=%.2f ms | PCIe D2H=%.2f ms\n",
            n_cells, n_patches, h2d_ms, kern_ms, d2h_ms
        );
    }
    return 0;
}

// =============================================================================
// Descarga CUDA para Ray Tracing en precisión doble IEEE-754
// =============================================================================
int cuda_view_ray_tracing(
    const ViewRayTracingInputs* in,
    const int32_t* sorted_cand_cells,
    const double* sorted_cand_min_inc,
    const double* sorted_cand_max_inc,
    const double* sorted_cand_az_min,
    const double* sorted_cand_az_max,
    const uint8_t* sorted_cand_az_wrap,
    int32_t* h_out_labels,
    double* h_out_tau
) {
    if (!gpu_is_available() || !in || in->n_cells <= 0 || in->n_patches <= 0) return -1;

    const size_t n_c = static_cast<size_t>(in->n_cells);
    const size_t n_p = static_cast<size_t>(in->n_patches);
    const size_t n_s = static_cast<size_t>(in->n_surfaces);
    const size_t n_b = static_cast<size_t>(in->n_bands);
    const size_t n_tri = n_c * static_cast<size_t>(in->n_tri_max);
    const size_t n_cp = n_c * n_p;
    const size_t total_cands = static_cast<size_t>(in->cand_offsets[in->n_cells]);
    const size_t cand_len = (total_cands > 0) ? total_cands : 1;

    std::vector<int32_t> h_q_band(n_p, 0);
    for (int32_t b = 0; b < in->n_bands; ++b) {
        for (int32_t q = in->band_start[b]; q < in->band_end[b]; ++q) {
            h_q_band[q] = b;
        }
    }

    DevBuf<double> d_a_all, d_band_elev, d_band_key, d_surf_norm, d_plane_off;
    DevBuf<double> d_cell_tau, d_cell_orig, d_tri_v, d_tri_eu, d_tri_ev;
    DevBuf<double> d_tri_uu, d_tri_uv, d_tri_vv, d_tri_den;
    DevBuf<double> d_cmin_inc, d_cmax_inc, d_caz_min, d_caz_max, d_out_tau;
    DevBuf<int32_t> d_patch_ord, d_q_band, d_cell_surf, d_contact, d_coff, d_ccells, d_out_lbl;
    DevBuf<uint8_t> d_shared, d_front, d_tri_val, d_cwrap;

    if (!d_a_all.alloc(n_p * 3) || !d_patch_ord.alloc(n_p) || !d_q_band.alloc(n_p) ||
        !d_band_elev.alloc(n_b) || !d_band_key.alloc(n_p) || !d_cell_surf.alloc(n_c) ||
        !d_surf_norm.alloc(n_s * 3) || !d_plane_off.alloc(n_s) || !d_cell_tau.alloc(n_c) ||
        !d_cell_orig.alloc(n_c * 3) || !d_shared.alloc(n_c) || !d_contact.alloc(n_c) ||
        !d_front.alloc(n_cp) || !d_tri_v.alloc(n_tri * 3) || !d_tri_eu.alloc(n_tri * 3) ||
        !d_tri_ev.alloc(n_tri * 3) || !d_tri_uu.alloc(n_tri) || !d_tri_uv.alloc(n_tri) ||
        !d_tri_vv.alloc(n_tri) || !d_tri_den.alloc(n_tri) || !d_tri_val.alloc(n_tri) ||
        !d_coff.alloc(n_c + 1) || !d_ccells.alloc(cand_len) || !d_cmin_inc.alloc(cand_len) ||
        !d_cmax_inc.alloc(cand_len) || !d_caz_min.alloc(cand_len) || !d_caz_max.alloc(cand_len) ||
        !d_cwrap.alloc(cand_len) || !d_out_lbl.alloc(n_cp) || !d_out_tau.alloc(n_cp)) {
        return -2;
    }

    CudaTimer timer;
    timer.tic();
    bool copy_ok =
        cudaMemcpy(d_a_all.ptr, in->a_all, n_p * 3 * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_patch_ord.ptr, in->patch_order, n_p * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_q_band.ptr, h_q_band.data(), n_p * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_band_elev.ptr, in->band_elevation, n_b * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_band_key.ptr, in->band_key, n_p * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_cell_surf.ptr, in->cell_surface, n_c * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_surf_norm.ptr, in->surface_normals, n_s * 3 * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_plane_off.ptr, in->plane_offset, n_s * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_cell_tau.ptr, in->cell_tau, n_c * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_cell_orig.ptr, in->cell_origins, n_c * 3 * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_shared.ptr, in->shared_wall_cells, n_c * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_contact.ptr, in->contact_cell, n_c * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_front.ptr, in->is_front, n_cp * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_v.ptr, in->tri_vertex, n_tri * 3 * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_eu.ptr, in->tri_edge_u, n_tri * 3 * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_ev.ptr, in->tri_edge_v, n_tri * 3 * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_uu.ptr, in->tri_uu, n_tri * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_uv.ptr, in->tri_uv, n_tri * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_vv.ptr, in->tri_vv, n_tri * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_den.ptr, in->tri_denominator, n_tri * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tri_val.ptr, in->tri_valid, n_tri * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_coff.ptr, in->cand_offsets, (n_c + 1) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_out_lbl.ptr, h_out_labels, n_cp * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_out_tau.ptr, h_out_tau, n_cp * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;

    if (copy_ok && total_cands > 0) {
        copy_ok =
            cudaMemcpy(d_ccells.ptr, sorted_cand_cells, total_cands * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_cmin_inc.ptr, sorted_cand_min_inc, total_cands * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_cmax_inc.ptr, sorted_cand_max_inc, total_cands * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_caz_min.ptr, sorted_cand_az_min, total_cands * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_caz_max.ptr, sorted_cand_az_max, total_cands * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(d_cwrap.ptr, sorted_cand_az_wrap, total_cands * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (!copy_ok) return -3;
    const double h2d_ms = timer.toc_ms();

    timer.tic();
    view_ray_tracing_kernel<<<static_cast<unsigned int>(in->n_cells), 256>>>(
        in->n_cells, in->n_patches, in->n_tri_max,
        d_a_all.ptr, d_patch_ord.ptr, d_q_band.ptr, d_band_elev.ptr, d_band_key.ptr,
        d_cell_surf.ptr, d_surf_norm.ptr, d_plane_off.ptr, d_cell_tau.ptr, d_cell_orig.ptr,
        d_shared.ptr, d_contact.ptr, d_front.ptr,
        d_tri_v.ptr, d_tri_eu.ptr, d_tri_ev.ptr, d_tri_uu.ptr, d_tri_uv.ptr, d_tri_vv.ptr,
        d_tri_den.ptr, d_tri_val.ptr,
        d_coff.ptr, d_ccells.ptr, d_cmin_inc.ptr, d_cmax_inc.ptr, d_caz_min.ptr, d_caz_max.ptr, d_cwrap.ptr,
        d_out_lbl.ptr, d_out_tau.ptr
    );
    if (cudaGetLastError() != cudaSuccess) {
        return -4;
    }
    const double kern_ms = timer.toc_ms();

    timer.tic();
    if (cudaMemcpy(h_out_labels, d_out_lbl.ptr, n_cp * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_out_tau, d_out_tau.ptr, n_cp * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -5;
    }
    cudaDeviceSynchronize();
    const double d2h_ms = timer.toc_ms();

    {
        std::lock_guard<std::mutex> lk(g_stats_mtx);
        g_stats.view_h2d_ms += h2d_ms;
        g_stats.view_kernel_ms += kern_ms;
        g_stats.view_d2h_ms += d2h_ms;
    }

    if (profile_verbose()) {
        std::fprintf(
            stderr,
            "[CUDA RayTracing] N=%d P=%d | PCIe H2D=%.2f ms | Kernel(FP64)=%.2f ms | PCIe D2H=%.2f ms\n",
            in->n_cells, in->n_patches, h2d_ms, kern_ms, d2h_ms
        );
    }
    return 0;
}

#endif // USE_CUDA
