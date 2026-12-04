#!/usr/bin/env python3
"""Suite de benchmarks estadísticos para Reto Hipatia (Bloque 5).

Ejecuta mediciones aisladas sobre `execute_models(inputs)` en subprocesos limpios,
aplicando 1 warm-up descartado y N repeticiones (por defecto 3).

Implementaciones medidas:
  0_Secuencial_Python  -> Python tal cual (NumPy puede paralelizar por debajo en sus matmul)
  1_Secuencial_Cpp     -> C++ secuencial (1 hilo)
  2_OpenMP_Cpp         -> C++ + OpenMP con OMP_NUM_THREADS = nº de CPUs detectado
  3_MPI_Cpp            -> C++ + MPI + OpenMP (hilos por rank = CPUs // ranks)
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import json
import importlib
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import time

# =============================================================================
# CONFIGURACIÓN: rutas y nombres dependientes de la máquina/repositorio.
# Si algo cambia (otra instalación de MinGW, otra carpeta...), se edita SOLO aquí.
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parents[2]
STUDENT_DIR = REPO_ROOT / "practice" / "student"      # contiene 1_Secuencial_Cpp/, 2_OpenMP_Cpp/, ...
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
RAW_CSV_NAME = "raw_benchmarks.csv"
SUMMARY_CSV_NAME = "summary_benchmarks.csv"

# Librería nativa (nombre sin extensión) y carpetas a ignorar al buscarla
NATIVE_LIB_NAME = "libhipatia_native"
NATIVE_LIB_SUFFIXES = (".dll", ".so", ".dylib")
SEARCH_SKIP_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__"}

# Compiladores / runtimes en Windows (los *_BIN se registran como directorios de DLL)
MINGW64_BIN = r"C:\mingw64\bin"          # 64 bits: el que debe usarse con Python de 64 bits
MINGW32_BIN = r"C:\mingw32\bin"          # 32 bits
MINGW_OLD_BIN = r"C:\MinGW\bin"          # mingw.org, 32 bits
MSYS2_UCRT64_BIN = r"C:\msys64\ucrt64\bin"
MSYS2_MINGW64_BIN = r"C:\msys64\mingw64\bin"
MSMPI_BIN = r"C:\Program Files\Microsoft MPI\Bin"
DLL_DIRS_PYTHON_64 = [MINGW64_BIN, MSYS2_UCRT64_BIN, MSYS2_MINGW64_BIN, MSMPI_BIN]
DLL_DIRS_PYTHON_32 = [MINGW32_BIN, MINGW_OLD_BIN, MSMPI_BIN]

# Ejecutables (nombre o ruta completa)
MPIEXEC = "mpiexec"
GXX = "g++"

# Módulos Python del proyecto que importa el worker
MODULE_INPUT_LOADER = "practice.infrastructure.input_loader"
MODULE_EXECUTION = "practice.student.execution"
MODULE_RADIATION = "practice.student.radiation_model"
MODULE_THERMAL = "practice.student.thermal_model"

if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

# =============================================================================

IMPL_PY = "0_Secuencial_Python"
IMPL_CPP = "1_Secuencial_Cpp"
IMPL_OMP = "2_OpenMP_Cpp"
IMPL_MPI = "3_MPI_Cpp"
IMPL_GPU = "4_GPU_Cpp"
ALL_IMPLS = (IMPL_PY, IMPL_CPP, IMPL_OMP, IMPL_MPI, IMPL_GPU)
PY_IMPLS = (IMPL_PY,)
DEFAULT_REPS = 3

RAW_FIELDS = [
  "timestamp",
  "suite",
  "impl",
  "sky_model",
  "problem_size",
  "mpi_ranks",
  "omp_threads",
  "rep_id",
  "t_total_s",
  "t_view_s",
  "t_rad_s",
  "t_thermal_s",
]

SUMMARY_FIELDS = [
  "suite",
  "impl",
  "sky_model",
  "problem_size",
  "mpi_ranks",
  "omp_threads",
  "n_reps",
  "t_total_mean",
  "t_total_median",
  "t_total_std",
  "t_total_min",
  "t_total_max",
  "t_total_iqr",
  "t_view_mean",
  "t_rad_mean",
  "t_thermal_mean",
  "language_gain",
  "speedup_parallel",
  "efficiency",
]


def detect_cpu_count() -> int:
  """Procesadores lógicos disponibles para este proceso (respeta la afinidad si Python >= 3.13)."""
  fn = getattr(os, "process_cpu_count", None)
  n = fn() if fn else None
  return n or os.cpu_count() or 1


def detect_total_ram_gb() -> float | None:
  """Detecta la RAM física total en GiB (Windows via GlobalMemoryStatusEx, Linux via /proc/meminfo)."""
  if os.name == "nt":
    class MEMORYSTATUSEX(ctypes.Structure):
      _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("sullAvailExtendedVirtual", ctypes.c_uint64),
      ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
      return stat.ullTotalPhys / (1024 ** 3)
    return None

  meminfo = Path("/proc/meminfo")
  if meminfo.is_file():
    try:
      for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
          parts = line.split()
          if len(parts) >= 2:
            return int(parts[1]) / (1024 ** 2)
    except OSError:
      return None
  return None


def _dll_search_dirs() -> list[str]:
  """Directorios de DLL coherentes con la arquitectura del Python en uso (incluye g++ del PATH y MS-MPI)."""
  dirs = list(DLL_DIRS_PYTHON_64 if struct.calcsize("P") * 8 == 64 else DLL_DIRS_PYTHON_32)
  gxx = shutil.which(GXX)
  if gxx:
    gxx_dir = str(Path(gxx).resolve().parent)
    if gxx_dir not in dirs:
      dirs.insert(0, gxx_dir)
  if os.path.isdir(MSMPI_BIN) and MSMPI_BIN not in dirs:
    dirs.append(MSMPI_BIN)
  return [d for d in dirs if os.path.isdir(d)]


def register_dll_dirs(extra: list[str] | None = None) -> list[str]:
  """Registra directorios de DLL (Windows, Python >= 3.8). Devuelve los registrados."""
  registered: list[str] = []
  if not hasattr(os, "add_dll_directory"):
    return registered
  for d in _dll_search_dirs() + (extra or []):
    if os.path.isdir(d):
      os.add_dll_directory(d)
      registered.append(d)
  return registered


def _pe_machine(path: Path) -> str:
  """Arquitectura de una DLL de Windows leyendo su cabecera PE."""
  try:
    with path.open("rb") as f:
      f.seek(0x3C)
      pe_off = struct.unpack("<I", f.read(4))[0]
      f.seek(pe_off)
      if f.read(4) != b"PE\0\0":
        return "desconocida"
      machine = struct.unpack("<H", f.read(2))[0]
    return {0x8664: "x64 (64 bits)", 0x14C: "x86 (32 bits)", 0xAA64: "arm64"}.get(machine, hex(machine))
  except OSError:
    return "no legible"


def native_library_for(impl: str) -> Path | None:
  """DLL/.so de una implementación: STUDENT_DIR/<impl>/<lib>; si no está, la primera del repo."""
  for suffix in NATIVE_LIB_SUFFIXES:
    cand = STUDENT_DIR / impl / f"{NATIVE_LIB_NAME}{suffix}"
    if cand.is_file():
      return cand
  for p in REPO_ROOT.rglob(f"{NATIVE_LIB_NAME}.*"):
    if p.suffix.lower() in NATIVE_LIB_SUFFIXES and not (SEARCH_SKIP_DIRS & set(p.parts)):
      return p
  return None


_LOAD_PROBE = (
  "import os, sys, ctypes\n"
  "if hasattr(os, 'add_dll_directory'):\n"
  "  for d in sys.argv[2:]:\n"
  "    os.add_dll_directory(d)\n"
  "ctypes.CDLL(sys.argv[1])\n"
)


def preflight_native(native_impls: list[str]) -> set[str]:
  """Diagnostica la carga de la librería de cada implementación nativa.

  Devuelve el conjunto de implementaciones cuya librería NO carga (se omiten sus trabajos).
  Cada DLL se prueba en un subproceso: Windows reutiliza un módulo ya cargado con el mismo
  nombre, así que probarlas en el mismo proceso daría falsos positivos.
  """
  bad: set[str] = set()
  py_bits = struct.calcsize("P") * 8
  print(f"[preflight] Python: {sys.version.split()[0]} de {py_bits} bits ({sys.executable})")

  gxx = shutil.which(GXX)
  if gxx:
    try:
      target = subprocess.run(
        [gxx, "-dumpmachine"], capture_output=True, text=True, timeout=15
      ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
      target = "?"
    print(f"[preflight] {GXX} en PATH: {gxx}  (target: {target})")
    if py_bits == 64 and target and not target.startswith("x86_64"):
      print(f"[preflight] AVISO: el {GXX} del PATH no es de 64 bits; pon {MINGW64_BIN} el primero en PATH y recompila.")
  else:
    print(f"[preflight] {GXX} no está en PATH (solo importa si vas a recompilar).")

  for impl in native_impls:
    dll = native_library_for(impl)
    if dll is None:
      print(f"[preflight] {impl}: ERROR, no encuentro {NATIVE_LIB_NAME}.* en {STUDENT_DIR / impl} ni en el repo. Compila con make.")
      bad.add(impl)
      continue

    arch = _pe_machine(dll) if dll.suffix.lower() == ".dll" else "n/a"
    print(f"[preflight] {impl}: {dll}  (arquitectura: {arch})")
    if dll.suffix.lower() == ".dll" and py_bits == 64 and "32" in arch:
      print(f"[preflight] {impl}: ERROR, DLL de 32 bits con Python de 64 bits. Recompila con {MINGW64_BIN}.")
      bad.add(impl)
      continue

    dirs = _dll_search_dirs() + [str(dll.parent)]
    probe = subprocess.run(
      [sys.executable, "-c", _LOAD_PROBE, str(dll), *dirs], capture_output=True, text=True
    )
    if probe.returncode == 0:
      print(f"[preflight] {impl}: la librería carga correctamente.")
    else:
      last = (probe.stderr.strip().splitlines() or ["(sin mensaje)"])[-1]
      print(f"[preflight] {impl}: ERROR al cargar la librería: {last}")
      print("[preflight]   WinError 193 = arquitectura distinta; WinError 126 = falta una DLL dependiente "
            f"(libstdc++-6, libgcc_s_seh-1, libwinpthread-1) en {MINGW64_BIN}.")
      bad.add(impl)
  return bad


def _run_worker(args: argparse.Namespace) -> int:
  """Modo worker: ejecuta warm-up + repeticiones en un proceso aislado."""
  register_dll_dirs()

  load_practice_inputs = importlib.import_module(MODULE_INPUT_LOADER).load_practice_inputs
  exec_mod = importlib.import_module(MODULE_EXECUTION)
  rad_mod = importlib.import_module(MODULE_RADIATION)
  therm_mod = importlib.import_module(MODULE_THERMAL)

  if args.impl not in PY_IMPLS:
    if rad_mod._lib is None or therm_mod._lib is None:
      raise RuntimeError(
        f"La implementación nativa '{args.impl}' no pudo cargar libhipatia_native.dll/.so"
      )

  rank = int(os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "0")))

  orig_geom = exec_mod.run_geometry_model
  orig_rad = exec_mod.run_radiation_model
  orig_therm = exec_mod.run_thermal_model

  timings = {"view": 0.0, "rad": 0.0, "thermal": 0.0}

  def timed_geom(*g_args, **g_kwargs):
    t0 = time.perf_counter()
    res = orig_geom(*g_args, **g_kwargs)
    timings["view"] = time.perf_counter() - t0
    return res

  def timed_rad(*r_args, **r_kwargs):
    t0 = time.perf_counter()
    res = orig_rad(*r_args, **r_kwargs)
    timings["rad"] = time.perf_counter() - t0
    return res

  def timed_therm(*t_args, **t_kwargs):
    t0 = time.perf_counter()
    res = orig_therm(*t_args, **t_kwargs)
    timings["thermal"] = time.perf_counter() - t0
    return res

  exec_mod.run_geometry_model = timed_geom
  exec_mod.run_radiation_model = timed_rad
  exec_mod.run_thermal_model = timed_therm

  total_iters = args.warmup + args.reps
  for it in range(total_iters):
    # Carga de entradas fuera de la región cronometrada oficial
    inputs = load_practice_inputs(sky_model=args.sky_model, problem_size=args.problem_size)
    timings["view"] = 0.0
    timings["rad"] = 0.0
    timings["thermal"] = 0.0

    t0 = time.perf_counter()
    exec_mod.execute_models(inputs)
    t_total = time.perf_counter() - t0

    if it >= args.warmup and rank == 0:
      row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite,
        "impl": args.impl,
        "sky_model": args.sky_model,
        "problem_size": args.problem_size,
        "mpi_ranks": args.worker_mpi_ranks,
        "omp_threads": args.worker_omp_threads,
        "rep_id": it - args.warmup + 1,
        "t_total_s": round(t_total, 6),
        "t_view_s": round(timings["view"], 6),
        "t_rad_s": round(timings["rad"], 6),
        "t_thermal_s": round(timings["thermal"], 6),
      }
      print(f"BENCH_ROW:{json.dumps(row)}", flush=True)

  return 0


def _quantile_iqr(values: list[float]) -> float:
  if len(values) < 2:
    return 0.0
  s = sorted(values)
  n = len(s)
  mid = n // 2
  lower = s[:mid]
  upper = s[mid:] if n % 2 == 0 else s[mid + 1:]
  q1 = statistics.median(lower) if lower else s[0]
  q3 = statistics.median(upper) if upper else s[-1]
  return q3 - q1


def compute_summary(raw_csv: Path, summary_csv: Path) -> list[dict]:
  """Calcula estadísticas agregadas, Ganancia de Lenguaje, Speedup y Eficiencia."""
  out_rows: list[dict] = []
  if not raw_csv.exists():
    return out_rows

  groups: dict[tuple, list[dict]] = {}
  with raw_csv.open("r", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
      key = (
        row["suite"],
        row["impl"],
        row["sky_model"],
        row["problem_size"],
        int(row["mpi_ranks"]),
        int(row["omp_threads"]),
      )
      groups.setdefault(key, []).append(row)

  stats_by_key: dict[tuple, dict] = {}
  for key, rows in groups.items():
    totals = [float(r["t_total_s"]) for r in rows]
    views = [float(r["t_view_s"]) for r in rows]
    rads = [float(r["t_rad_s"]) for r in rows]
    therms = [float(r["t_thermal_s"]) for r in rows]

    stats_by_key[key] = {
      "n_reps": len(totals),
      "t_total_mean": statistics.mean(totals),
      "t_total_median": statistics.median(totals),
      "t_total_std": statistics.stdev(totals) if len(totals) > 1 else 0.0,
      "t_total_min": min(totals),
      "t_total_max": max(totals),
      "t_total_iqr": _quantile_iqr(totals),
      "t_view_mean": statistics.mean(views),
      "t_rad_mean": statistics.mean(rads),
      "t_thermal_mean": statistics.mean(therms),
    }

  # Referencias por (sky_model, problem_size)
  py_ref: dict[tuple[str, str], float] = {}
  cpp1_ref: dict[tuple[str, str], float] = {}
  omp1_ref: dict[tuple[str, str], float] = {}

  for (suite, impl, sky, size, ranks, threads), st in stats_by_key.items():
    if impl == IMPL_PY:
      py_ref[(sky, size)] = st["t_total_median"]
    elif impl == IMPL_CPP:
      cpp1_ref[(sky, size)] = st["t_total_median"]
    elif impl == IMPL_OMP and threads == 1:
      omp1_ref[(sky, size)] = st["t_total_median"]

  with summary_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
    writer.writeheader()

    for key in sorted(stats_by_key.keys()):
      suite, impl, sky, size, ranks, threads = key
      st = stats_by_key[key]
      t_med = st["t_total_median"]

      # Ganancia de lenguaje (NO es speedup paralelo): T_Python_1h / T_C++_1h
      lang_gain = ""
      t_py = py_ref.get((sky, size))
      t_cpp1 = cpp1_ref.get((sky, size)) or omp1_ref.get((sky, size))
      if t_py and t_cpp1 and t_cpp1 > 0 and impl in (IMPL_CPP, IMPL_OMP, IMPL_MPI):
        lang_gain = f"{t_py / t_cpp1:.4f}" if impl != IMPL_CPP else f"{t_py / t_med:.4f}"

      # Speedup paralelo real: S_N = T_C++_1h / T_C++_Nh (numerador siempre C++ en 1 hilo)
      speedup = ""
      eff = ""
      base_t = cpp1_ref.get((sky, size)) or omp1_ref.get((sky, size))
      if impl == IMPL_CPP:
        speedup = "1.0000"
        eff = "1.0000"
      elif impl in (IMPL_OMP, IMPL_MPI):
        workers = threads if impl == IMPL_OMP else ranks * threads
        if base_t and t_med > 0 and workers > 0:
          s_n = base_t / t_med
          speedup = f"{s_n:.4f}"
          eff = f"{s_n / workers:.4f}"

      row_out = {
        "suite": suite,
        "impl": impl,
        "sky_model": sky,
        "problem_size": size,
        "mpi_ranks": ranks,
        "omp_threads": threads,
        "n_reps": st["n_reps"],
        "t_total_mean": f"{st['t_total_mean']:.6f}",
        "t_total_median": f"{st['t_total_median']:.6f}",
        "t_total_std": f"{st['t_total_std']:.6f}",
        "t_total_min": f"{st['t_total_min']:.6f}",
        "t_total_max": f"{st['t_total_max']:.6f}",
        "t_total_iqr": f"{st['t_total_iqr']:.6f}",
        "t_view_mean": f"{st['t_view_mean']:.6f}",
        "t_rad_mean": f"{st['t_rad_mean']:.6f}",
        "t_thermal_mean": f"{st['t_thermal_mean']:.6f}",
        "language_gain": lang_gain,
        "speedup_parallel": speedup,
        "efficiency": eff,
      }
      writer.writerow(row_out)
      out_rows.append(row_out)

  return out_rows


def _build_jobs(args: argparse.Namespace) -> list[dict]:
  jobs: list[dict] = []
  max_cpus = detect_cpu_count()
  # Por defecto OpenMP usa TODOS los procesadores detectados; --omp-threads permite un barrido.
  omp_counts = args.omp_threads if args.omp_threads else [max_cpus]

  # 4_GPU_Cpp queda excluida por defecto salvo que se pase explícitamente en --impls.
  selected_impls = set(args.impls) if args.impls is not None else {IMPL_PY, IMPL_CPP, IMPL_OMP, IMPL_MPI}

  run_local = args.suite in ("local", "all")
  run_mpi = args.suite in ("mpi", "all")
  py_reps = args.python_reps if args.python_reps else args.reps

  def job(suite, impl, sky, size, ranks, threads, reps):
    return {
      "suite": suite, "impl": impl, "sky_model": sky,
      "problem_size": size, "mpi_ranks": ranks, "omp_threads": threads, "reps": reps,
    }

  for sky in args.sky_models:
    for size in args.sizes:
      if run_local:
        if IMPL_PY in selected_impls and not (args.skip_slow_python and size == "xlarge"):
          jobs.append(job("local", IMPL_PY, sky, size, 1, 1, py_reps))
        if IMPL_CPP in selected_impls:
          jobs.append(job("local", IMPL_CPP, sky, size, 1, 1, args.reps))
        if IMPL_OMP in selected_impls:
          for n_threads in omp_counts:
            jobs.append(job("local", IMPL_OMP, sky, size, 1, n_threads, args.reps))
        if IMPL_GPU in selected_impls:
          jobs.append(job("local", IMPL_GPU, sky, size, 1, max_cpus, args.reps))

      if run_mpi and IMPL_MPI in selected_impls:
        for ranks in args.mpi_ranks:
          omp_per_rank = max(1, max_cpus // ranks)
          jobs.append(job("mpi", IMPL_MPI, sky, size, ranks, omp_per_rank, args.reps))

  return jobs


def _job_env(job: dict) -> dict:
  """Entorno del subproceso (igual que el script original: sin tocar BLAS ni nada más)."""
  env = os.environ.copy()
  env["HIPATIA_IMPL"] = job["impl"]
  env["OMP_NUM_THREADS"] = str(job["omp_threads"])
  env["PYTHONUNBUFFERED"] = "1"
  return env


def _run_orchestrator(args: argparse.Namespace) -> int:
  if args.sizes is None:
    ram_gb = detect_total_ram_gb()
    if ram_gb is not None and ram_gb <= 9.0:
      args.sizes = ["base", "medium"]
      print(
        f"[aviso] RAM física detectada: {ram_gb:.1f} GB (<= 9 GB). "
        "Se limitan los tamaños por defecto a ['base', 'medium']; "
        "ejecuta 'large' y 'xlarge' en las torretas del laboratorio para evitar paginación en disco (swapping).",
        flush=True,
      )
    else:
      args.sizes = ["base", "medium", "large", "xlarge"]

  out_dir: Path = args.output_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  raw_csv = out_dir / RAW_CSV_NAME
  summary_csv = out_dir / SUMMARY_CSV_NAME

  jobs = _build_jobs(args)
  if not jobs:
    print("No hay trabajos que ejecutar.")
    return 0

  print(f"CPUs detectadas: {detect_cpu_count()}  ->  OpenMP usará "
        f"{sorted({j['omp_threads'] for j in jobs if j['impl'] == IMPL_OMP})} hilos")

  failed: list[str] = []
  native_impls = sorted({j["impl"] for j in jobs if j["impl"] not in PY_IMPLS})
  if native_impls:
    bad_impls = preflight_native(native_impls)
    if bad_impls:
      print(f"\n[preflight] Se omiten: {', '.join(sorted(bad_impls))}\n", file=sys.stderr, flush=True)
      failed.extend(f"preflight {i}" for i in sorted(bad_impls))
      jobs = [j for j in jobs if j["impl"] not in bad_impls]
  if any(j["suite"] == "mpi" for j in jobs) and shutil.which(MPIEXEC) is None:
    print(f"ERROR: no encuentro {MPIEXEC} en PATH; se omiten los trabajos MPI.", file=sys.stderr, flush=True)
    failed.append("mpiexec ausente")
    jobs = [j for j in jobs if j["suite"] != "mpi"]
  if not jobs:
    return 1

  write_header = not raw_csv.exists() or args.overwrite
  mode = "w" if args.overwrite else "a"

  with raw_csv.open(mode, newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
    if write_header:
      writer.writeheader()
      f.flush()

    interrupted = False
    for idx, job in enumerate(jobs, start=1):
      print(
        f"[{idx}/{len(jobs)}] suite={job['suite']} impl={job['impl']} "
        f"sky={job['sky_model']} size={job['problem_size']} "
        f"ranks={job['mpi_ranks']} threads={job['omp_threads']} "
        f"(warmup=1, reps={job['reps']})",
        flush=True,
      )

      env = _job_env(job)

      worker_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--suite", job["suite"],
        "--impl", job["impl"],
        "--sky-model", job["sky_model"],
        "--problem-size", job["problem_size"],
        "--worker-mpi-ranks", str(job["mpi_ranks"]),
        "--worker-omp-threads", str(job["omp_threads"]),
        "--reps", str(job["reps"]),
        "--warmup", str(args.warmup),
      ]

      if job["suite"] == "mpi":
        cmd = [MPIEXEC, "-n", str(job["mpi_ranks"])] + worker_cmd
      else:
        cmd = worker_cmd

      proc = None
      try:
        proc = subprocess.Popen(
          cmd,
          cwd=str(REPO_ROOT),
          env=env,
          stdout=subprocess.PIPE,
          stderr=subprocess.STDOUT,
          text=True,
          encoding="utf-8",
          errors="replace",
        )

        assert proc.stdout is not None
        other_lines: list[str] = []
        for raw_line in proc.stdout:
          line = raw_line.strip()
          if line.startswith("BENCH_ROW:"):
            row_data = json.loads(line[len("BENCH_ROW:"):])
            writer.writerow(row_data)
            f.flush()
            print(
              f"   rep {row_data['rep_id']}/{job['reps']}: "
              f"total={row_data['t_total_s']:.3f}s "
              f"(view={row_data['t_view_s']:.3f}s, "
              f"rad={row_data['t_rad_s']:.3f}s, "
              f"thermal={row_data['t_thermal_s']:.3f}s)",
              flush=True,
            )
          elif line:
            other_lines.append(raw_line.rstrip("\r\n"))

        rc = proc.wait()
      except KeyboardInterrupt:
        print("\nInterrumpido por el usuario (Ctrl+C): se detiene el subproceso y se resumen los datos ya guardados.",
              file=sys.stderr, flush=True)
        if proc is not None:
          proc.terminate()
          try:
            proc.wait(timeout=10)
          except subprocess.TimeoutExpired:
            proc.kill()
        interrupted = True
        break
      if rc != 0:
        if other_lines:
          print("\n".join(other_lines), file=sys.stderr, flush=True)
        print(f"ERROR: subproceso terminó con código {rc}", file=sys.stderr, flush=True)
        failed.append(f"{job['impl']} {job['sky_model']} {job['problem_size']}")
        continue  # no abortar toda la suite por un fallo

  rows = compute_summary(raw_csv, summary_csv)
  if rows:
    print("\nResumen (medias en s):")
    print(f"  {'impl':<22}{'sky':<12}{'size':<8}{'rk':>3}{'thr':>5}{'total':>10}{'view':>9}{'rad':>9}{'thermal':>9}")
    for r in rows:
      print(f"  {r['impl']:<22}{r['sky_model']:<12}{r['problem_size']:<8}{r['mpi_ranks']:>3}{r['omp_threads']:>5}"
            f"{float(r['t_total_mean']):>10.3f}{float(r['t_view_mean']):>9.3f}"
            f"{float(r['t_rad_mean']):>9.3f}{float(r['t_thermal_mean']):>9.3f}")
  print(f"\nResultados guardados en:\n  - {raw_csv}\n  - {summary_csv}")
  if interrupted:
    return 130
  if failed:
    print(f"\nTrabajos fallidos u omitidos ({len(failed)}): " + "; ".join(failed), file=sys.stderr)
    return 1
  return 0


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Suite de Benchmarks Hipatia (Bloque 5)")
  parser.add_argument("--suite", choices=("local", "mpi", "all"), default="all")
  parser.add_argument(
    "--sizes", nargs="+", choices=("base", "medium", "large", "xlarge"),
    default=None,
    help="Tamaños a ejecutar (por defecto todos, o base/medium si RAM <= 9 GB).",
  )
  parser.add_argument(
    "--impls", nargs="+", choices=ALL_IMPLS,
    default=None,
    help="Implementaciones a ejecutar (por defecto omite 4_GPU_Cpp).",
  )
  parser.add_argument(
    "--sky-models", nargs="+", choices=("isotropic", "anisotropic"),
    default=["isotropic", "anisotropic"],
  )
  parser.add_argument("--skip-slow-python", action="store_true", help="Omite Python en xlarge (~40 min/rep).")
  parser.add_argument("--python-reps", type=int, default=None, help="Repeticiones solo para Python (por defecto = --reps).")
  parser.add_argument("--omp-threads", nargs="+", type=int, default=None,
                      help="Por defecto un único valor: nº de CPUs detectado. Pasa varios para un barrido.")
  parser.add_argument("--mpi-ranks", nargs="+", type=int, default=[1, 2, 4])
  parser.add_argument("--warmup", type=int, default=1)
  parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help="Repeticiones medidas por configuración.")
  parser.add_argument("--overwrite", action="store_true", help=f"Sobrescribe {RAW_CSV_NAME} en vez de añadir.")
  parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)

  # Argumentos internos del modo worker
  parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
  parser.add_argument("--impl", type=str, default=IMPL_OMP, help=argparse.SUPPRESS)
  parser.add_argument("--sky-model", type=str, default="isotropic", help=argparse.SUPPRESS)
  parser.add_argument("--problem-size", type=str, default="base", help=argparse.SUPPRESS)
  parser.add_argument("--worker-mpi-ranks", type=int, default=1, help=argparse.SUPPRESS)
  parser.add_argument("--worker-omp-threads", type=int, default=1, help=argparse.SUPPRESS)
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  if args.worker:
    return _run_worker(args)
  return _run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())