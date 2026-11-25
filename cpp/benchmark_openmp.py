"""
Benchmark de speedup OpenMP para Hipatia Thermal y Hipatia Rad.

Mide tiempos con 1, 2, 4 y N_MAX hilos (donde N_MAX = os.cpu_count()).
Imprime tabla con speedup relativo a 1 hilo y eficiencia paralela.

Uso:
    python cpp/benchmark_openmp.py [base|medium|large] [isotropic|anisotropic]

Restricción del profesor: NO usar -O3 / -march=native / -ffast-math.
La DLL debe estar compilada con -O2 -fopenmp.
"""

import os
import sys
import time
import ctypes
import numpy as np

# ── Configuración ──────────────────────────────────────────────────────────────
PROBLEM_SIZE = sys.argv[1] if len(sys.argv) > 1 else "base"
SKY_MODEL    = sys.argv[2] if len(sys.argv) > 2 else "isotropic"
N_REPS       = 3   # repeticiones por configuración de hilos
N_MAX        = os.cpu_count() or 4

# Conjuntos de hilos a probar
THREAD_COUNTS = sorted(set([1, 2, 4, N_MAX]))

# ── Ruta del proyecto ──────────────────────────────────────────────────────────
PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from practice.infrastructure.input_loader import load_practice_inputs

# ── Cargar inputs una sola vez ─────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Benchmark OpenMP  |  size={PROBLEM_SIZE}  sky={SKY_MODEL}")
print(f"  CPU cores: {N_MAX}  |  Reps/config: {N_REPS}")
print(f"{'='*60}\n")

print("Cargando inputs...", flush=True)
inputs = load_practice_inputs(sky_model=SKY_MODEL, problem_size=PROBLEM_SIZE)
print("Inputs cargados.\n")

# ── Importar adaptadores student ───────────────────────────────────────────────
from practice.student.thermal_model  import run_thermal_model
from practice.student.radiation_model import run_radiation_model

# ── Funciones de medición ──────────────────────────────────────────────────────
def measure(fn, inp, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(inp)
        times.append(time.perf_counter() - t0)
    return min(times)   # mejor de N para reducir ruido del SO

# ── Benchmark principal ────────────────────────────────────────────────────────
results = {}  # {model: {n_threads: time_s}}

for model_name, fn, inp in [
    ("Thermal", run_thermal_model,   inputs.thermal),
    ("Rad",     run_radiation_model, inputs.geometry_radiation),
]:
    results[model_name] = {}
    baseline = None
    print(f"  {'Hilos':>5}  {'Tiempo (ms)':>12}  {'Speedup':>8}  {'Eficiencia':>10}")
    print(f"  {'─'*5}  {'─'*12}  {'─'*8}  {'─'*10}")
    for n in THREAD_COUNTS:
        os.environ["OMP_NUM_THREADS"] = str(n)
        t = measure(fn, inp, N_REPS)
        results[model_name][n] = t
        if baseline is None:
            baseline = t
        speedup = baseline / t
        eff     = speedup / n * 100
        print(f"  {n:>5}  {t*1000:>12.1f}  {speedup:>8.2f}x  {eff:>9.1f}%")
    print()
    # Restaurar para el siguiente modelo
    os.environ["OMP_NUM_THREADS"] = "1"

# ── Resumen Amdahl ─────────────────────────────────────────────────────────────
print(f"\n{'─'*60}")
print("  RESUMEN (mejor speedup por modelo)")
for model, data in results.items():
    t1 = data.get(1, None)
    best_n  = max(data, key=lambda n: (data[t1]/data[n] if t1 else 1))
    best_sp = t1 / data[best_n] if t1 else 1.0
    print(f"    {model:10s}: {best_sp:.2f}x con {best_n} hilos")

print(f"\nBenchmark completado. Ajusta OMP_NUM_THREADS manualmente para experimentos.")
