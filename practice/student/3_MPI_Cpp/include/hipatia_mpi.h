// =============================================================================================
// hipatia_mpi.h -- ciclo de vida MPI compartido por rad_kernel.cpp, thermal_kernel.cpp y
// hipatia_lib.cpp (versión 3_MPI_Cpp, MPI + OpenMP).
//
//  * HIPATIA_BUILD_DLL definido (build de libhipatia_native.dll/.so cargada desde Python):
//    NO se registra ningún std::atexit. Registrar MPI_Finalize en una DLL de Windows lo ejecutaría
//    en DLL_PROCESS_DETACH, con el loader lock tomado (riesgo de cuelgue). La finalización la
//    hace Python llamando a hipatia_mpi_finalize() en TODOS los rangos (atexit.register o
//    try/finally), desde el mismo hilo que usó los kernels.
//  * HIPATIA_BUILD_DLL sin definir (ejecutable normal): se registra atexit, que corre en el
//    exit() del CRT, fuera del loader lock. Ese ejecutable debe enlazar la definición de
//    hipatia_mpi_finalize() (la de hipatia_lib.cpp).
//
// Códigos de retorno nuevos en los kernels: -4 = MPI ya finalizado o nivel de hilos < FUNNELED.
// =============================================================================================
#pragma once

#include <mpi.h>
#include <cstdlib>

#ifndef HIPATIA_EXPORT
#  ifdef _WIN32
#    define HIPATIA_EXPORT extern "C" __declspec(dllexport)
#  else
#    define HIPATIA_EXPORT extern "C"
#  endif
#endif

/** MPI_Finalize idempotente (definida en hipatia_lib.cpp). */
HIPATIA_EXPORT int hipatia_mpi_finalize(void);

#ifndef HIPATIA_BUILD_DLL
static inline void hipatia_atexit_finalize() { hipatia_mpi_finalize(); }
#endif

/** Inicializa MPI si hace falta (MPI_THREAD_FUNNELED: solo el hilo principal llama a MPI) y
 *  devuelve rango y tamaño de MPI_COMM_WORLD. Devuelve 0 si todo es correcto y -4 si MPI ya se
 *  finalizó o el nivel de hilos proporcionado es inferior a FUNNELED. Debe llamarse siempre desde
 *  el mismo hilo (el que hizo MPI_Init_thread). */
static inline int hipatia_mpi_ensure(int& rank, int& world_size) {
    int finalized = 0, flag = 0;
    MPI_Finalized(&finalized);
    if (finalized) return -4;
    MPI_Initialized(&flag);
    if (!flag) {
        int provided_init = 0;
        if (MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided_init) != MPI_SUCCESS) {
            return -4;
        }
#ifndef HIPATIA_BUILD_DLL
        std::atexit(hipatia_atexit_finalize);
#endif
    }
    int provided = 0;
    MPI_Query_thread(&provided);
    if (provided < MPI_THREAD_FUNNELED) return -4;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Compatibilidad con el API anterior usado por hipatia_lib.cpp:
//     hipatia_mpi::ensure_initialized(rank, world_size);
// Inicializa MPI si hace falta y devuelve rango y tamaño. Si MPI ya se finalizó (o el nivel de
// hilos es insuficiente) deja rank = 0 y world_size = 1 y el kernel que se llame a continuación
// devolverá -4 por sí mismo.
// ---------------------------------------------------------------------------------------------
namespace hipatia_mpi {
inline void ensure_initialized(int& rank, int& world_size) {
    rank = 0;
    world_size = 1;
    (void)hipatia_mpi_ensure(rank, world_size);
}
} // namespace hipatia_mpi