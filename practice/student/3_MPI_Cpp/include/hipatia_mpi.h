#ifndef HIPATIA_MPI_H
#define HIPATIA_MPI_H

#include <mpi.h>
#include <cstdlib>
#include <algorithm>
#ifdef _OPENMP
#  include <omp.h>
#endif

namespace hipatia_mpi {

inline void finalize_at_exit() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (!finalized) {
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (initialized) {
            MPI_Finalize();
        }
    }
}

/**
 * Inicializa MPI de forma idempotente (seguro ante múltiples llamadas desde Python/ctypes)
 * y ajusta el número de hilos OpenMP para evitar sobresuscripción si world_size > 1.
 */
inline void ensure_initialized(int& rank, int& world_size) {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
        int provided = 0;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
    }

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

#ifdef _OPENMP
    if (world_size > 1 && std::getenv("OMP_NUM_THREADS") == nullptr) {
        int procs = omp_get_num_procs();
        int target_threads = std::max(1, procs / world_size);
        omp_set_num_threads(target_threads);
    }
#endif
}

} // namespace hipatia_mpi

#endif // HIPATIA_MPI_H
