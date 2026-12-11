#!/usr/bin/env python3
"""Motor común de benchmarks estadísticos para Reto Hipatia (Bloque 5).

Características principales:
- Agrupa trabajos por `(suite, impl, mpi_ranks, omp_threads)` para reutilizar el
  proceso worker y evitar tiempos muertos de arranque/importación/DLL entre tamaños
  y modelos de cielo.
- Carga las entradas estáticas (`load_practice_inputs`) UNA sola vez por
  `(sky_model, problem_size)` dentro del worker y entrega copias aisladas en RAM a
  cada repetición, eliminando recargas redundantes desde disco.
- Realiza un warm-up ligero por proceso worker sobre tamaño `base` (o por caso si se
  indica `--warmup-per-case`), evitando warm-ups pesados repetidos en cada barrido.
- Limpia explícitamente la caché entre configuraciones y entre repeticiones
  (`practice/outputs/`, cachés temporales en disco y `gc.collect()` en memoria),
  siempre fuera de la región cronometrada.
- Persistencia incremental (Merge/Upsert) en `raw_benchmarks.csv` y
  `summary_benchmarks.csv` por clave `(impl, sky_model, problem_size, omp_threads, mpi_ranks)`,
  preservando los resultados de otras implementaciones al ejecutar scripts por separado.
"""

from __future__ import annotations

import argparse
import copy
import csv
import ctypes
from datetime import datetime, timezone
import gc
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
from typing import Sequence

# =============================================================================
# CONFIGURACIÓN: rutas y nombres dependientes de la máquina/repositorio.
# =============================================================================
SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
STUDENT_DIR = REPO_ROOT / "practice" / "student"
PRACTICE_OUTPUTS_DIR = REPO_ROOT / "practice" / "outputs"
EXTRA_CACHE_DIRS = (
  REPO_ROOT / "practice" / ".cache",
  REPO_ROOT / "practice" / "cache",
  REPO_ROOT / "benchmarks" / ".cache",
  REPO_ROOT / ".hipatia_cache",
)
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
RAW_CSV_NAME = "raw_benchmarks.csv"
SUMMARY_CSV_NAME = "summary_benchmarks.csv"
AMDAHL_CSV_NAME = "amdahl_omp.csv"

NATIVE_LIB_NAME = "libhipatia_native"
NATIVE_LIB_SUFFIXES = (".dll", ".so", ".dylib")
SEARCH_SKIP_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__"}

MINGW64_BIN = r"C:\mingw64\bin"
MINGW32_BIN = r"C:\mingw32\bin"
MINGW_OLD_BIN = r"C:\MinGW\bin"
MSYS2_UCRT64_BIN = r"C:\msys64\ucrt64\bin"
MSYS2_MINGW64_BIN = r"C:\msys64\mingw64\bin"
MSMPI_BIN = r"C:\Program Files\Microsoft MPI\Bin"
DLL_DIRS_PYTHON_64 = [MINGW64_BIN, MSYS2_UCRT64_BIN, MSYS2_MINGW64_BIN, MSMPI_BIN]
DLL_DIRS_PYTHON_32 = [MINGW32_BIN, MINGW_OLD_BIN, MSMPI_BIN]

MPIEXEC_DEFAULT = "mpiexec"
GXX = "g++"

MODULE_INPUT_LOADER = "practice.infrastructure.input_loader"
MODULE_EXECUTION = "practice.student.execution"
MODULE_RADIATION = "practice.student.radiation_model"
MODULE_THERMAL = "practice.student.thermal_model"

if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

# =============================================================================
# CONSTANTES DE IMPLEMENTACIONES Y ESQUEMAS CSV
# =============================================================================
IMPL_PY = "0_Secuencial_Python"
IMPL_CPP = "1_Secuencial_Cpp"
IMPL_OMP = "2_OpenMP_Cpp"
IMPL_MPI = "3_MPI_Cpp"
IMPL_GPU = "4_GPU_Cpp"

ALL_IMPLS = (IMPL_PY, IMPL_CPP, IMPL_OMP, IMPL_MPI, IMPL_GPU)
DEFAULT_IMPLS_NO_GPU = (IMPL_PY, IMPL_CPP, IMPL_OMP, IMPL_MPI)
LOCAL_IMPLS = (IMPL_PY, IMPL_CPP, IMPL_OMP)
CPP_LOCAL_IMPLS = (IMPL_CPP, IMPL_OMP)
PY_IMPLS = (IMPL_PY,)

SKY_ORDER = ("isotropic", "anisotropic")
SIZE_ORDER = ("base", "medium", "large", "xlarge")
LOW_RAM_SIZES = ("base", "medium")
LOW_RAM_THRESHOLD_GB = 9.0

DEFAULT_REPS = 3
DEFAULT_OMP_THREADS = (1, 3, 6, 9, 12)
DEFAULT_MPI_RANKS = (1, 2, 4)
DEFAULT_LOCAL_MPI_CONFIGS = ((1, 6), (1, 12), (2, 3), (2, 6))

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

AMDAHL_METRICS = {
  "total": "t_total_s",
  "view": "t_view_s",
  "rad": "t_rad_s",
  "thermal": "t_thermal_s",
}

AMDAHL_FIELDS = [
  "sky_model",
  "problem_size",
  "metric",
  "omp_threads",
  "n_reps",
  "t_median_s",
  "speedup",
  "efficiency",
  "karp_flatt",
  "serial_fraction_fit",
  "speedup_amdahl_fit",
]

# Clave canónica de fusión/actualización: (impl, sky_model, problem_size, threads, mpi_ranks)
ConfigKey = tuple[str, str, str, int, int]

_KEEP_OUTPUT_FILES = {".gitkeep", ".gitignore"}


# =============================================================================
# DETECCIÓN DE HARDWARE Y ENTORNO NATIVO
# =============================================================================
def detect_cpu_count() -> int:
  """Procesadores lógicos disponibles para este proceso."""
  fn = getattr(os, "process_cpu_count", None)
  n = fn() if fn else None
  return n or os.cpu_count() or 1


def detect_total_ram_gb() -> float | None:
  """Detecta la RAM física total en GiB (Windows y Linux)."""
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


def resolve_default_sizes(sizes: Sequence[str] | None) -> list[str]:
  """Acota automáticamente a ['base', 'medium'] si RAM <= 9 GB y no se pasaron --sizes."""
  if sizes is not None:
    return list(sizes)
  ram_gb = detect_total_ram_gb()
  if ram_gb is not None and ram_gb <= LOW_RAM_THRESHOLD_GB:
    print(
      f"[aviso] RAM física detectada: {ram_gb:.1f} GB (<= {LOW_RAM_THRESHOLD_GB:.0f} GB). "
      f"Se acotan los tamaños por defecto a {list(LOW_RAM_SIZES)} para evitar swapping.",
      flush=True,
    )
    return list(LOW_RAM_SIZES)
  return list(SIZE_ORDER)


def _dll_search_dirs() -> list[str]:
  dirs = list(DLL_DIRS_PYTHON_64 if struct.calcsize("P") * 8 == 64 else DLL_DIRS_PYTHON_32)
  gxx = shutil.which(GXX)
  if gxx:
    gxx_dir = str(Path(gxx).resolve().parent)
    if gxx_dir not in dirs:
      dirs.insert(0, gxx_dir)
  cuda_env = os.environ.get("CUDA_PATH")
  if cuda_env:
    for sub in ("bin", os.path.join("bin", "x64")):
      cuda_bin = str(Path(cuda_env) / sub)
      if cuda_bin not in dirs:
        dirs.append(cuda_bin)
  cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
  if cuda_root.is_dir():
    for vdir in sorted(list(cuda_root.glob("v*/bin")) + list(cuda_root.glob("v*/bin/x64")), reverse=True):
      s_vdir = str(vdir)
      if s_vdir not in dirs:
        dirs.append(s_vdir)
  vc_redist = os.environ.get("VCToolsRedistDir")
  if vc_redist and Path(vc_redist).is_dir():
    for omp_dir in Path(vc_redist).glob("x64/Microsoft.VC*.OpenMP"):
      s_omp = str(omp_dir)
      if s_omp not in dirs:
        dirs.append(s_omp)
  if os.path.isdir(MSMPI_BIN) and MSMPI_BIN not in dirs:
    dirs.append(MSMPI_BIN)
  return [d for d in dirs if os.path.isdir(d)]


_DLL_DIR_HANDLES: list[object] = []


def register_dll_dirs(extra: list[str] | None = None) -> list[str]:
  """Registra carpetas de DLL (handles vivos) y las antepone a PATH.

  Python >= 3.8 en Windows ignora PATH para las dependencias de `ctypes.CDLL`, y los procesos
  lanzados por `smpd.exe` en nodos remotos no heredan el PATH interactivo del usuario.
  """
  registered: list[str] = []
  if os.name != "nt":
    return registered
  seen: set[str] = set()
  for d in (extra or []) + _dll_search_dirs():
    key = os.path.normcase(os.path.abspath(d))
    if not d or key in seen or not os.path.isdir(d):
      continue
    seen.add(key)
    if hasattr(os, "add_dll_directory"):
      try:
        _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
      except OSError:
        continue
    registered.append(d)
  if registered:
    cur = os.environ.get("PATH", "")
    cur_keys = {os.path.normcase(os.path.abspath(p)) for p in cur.split(os.pathsep) if p}
    prepend = [d for d in registered if os.path.normcase(os.path.abspath(d)) not in cur_keys]
    if prepend:
      os.environ["PATH"] = os.pathsep.join(prepend) + (os.pathsep + cur if cur else "")
  return registered


def _pe_machine(path: Path) -> str:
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
  """Localiza la librería compilada específica de `STUDENT_DIR/<impl>`."""
  impl_dir = STUDENT_DIR / impl
  for suffix in NATIVE_LIB_SUFFIXES:
    cand = impl_dir / f"{NATIVE_LIB_NAME}{suffix}"
    if cand.is_file():
      return cand
  if impl_dir.is_dir():
    for p in impl_dir.rglob(f"{NATIVE_LIB_NAME}.*"):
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


def preflight_native(native_impls: Sequence[str]) -> set[str]:
  """Verifica en un subproceso rápido que cada librería nativa requerida cargue sin errores."""
  bad: set[str] = set()
  if not native_impls:
    return bad

  py_bits = struct.calcsize("P") * 8
  print(f"[preflight] Python: {sys.version.split()[0]} ({py_bits} bits) - {sys.executable}", flush=True)

  for impl in native_impls:
    dll = native_library_for(impl)
    if dll is None:
      print(
        f"[preflight] {impl}: ERROR, no se encontró {NATIVE_LIB_NAME}.* en {STUDENT_DIR / impl}. Compila con make.",
        flush=True,
      )
      bad.add(impl)
      continue

    arch = _pe_machine(dll) if dll.suffix.lower() == ".dll" else "n/a"
    if dll.suffix.lower() == ".dll" and py_bits == 64 and "32" in arch:
      print(
        f"[preflight] {impl}: ERROR, DLL de 32 bits ({dll}) con Python de 64 bits. Recompila con {MINGW64_BIN}.",
        flush=True,
      )
      bad.add(impl)
      continue

    dirs = _dll_search_dirs() + [str(dll.parent)]
    probe = subprocess.run(
      [sys.executable, "-c", _LOAD_PROBE, str(dll), *dirs],
      capture_output=True,
      text=True,
    )
    if probe.returncode == 0:
      print(f"[preflight] {impl}: OK ({dll.name}, {arch})", flush=True)
    else:
      last = (probe.stderr.strip().splitlines() or ["(sin mensaje)"])[-1]
      print(f"[preflight] {impl}: ERROR al cargar {dll}: {last}", flush=True)
      bad.add(impl)

  if bad:
    gxx = shutil.which(GXX)
    if gxx:
      try:
        target = subprocess.run([gxx, "-dumpmachine"], capture_output=True, text=True, timeout=10).stdout.strip()
      except (OSError, subprocess.SubprocessError):
        target = "?"
      print(f"[preflight] Diagnóstico {GXX}: {gxx} (target: {target})", flush=True)

  return bad


# =============================================================================
# LIMPIEZA EXPLÍCITA DE CACHÉ (MEMORIA + DISCO TEMPORAL)
# =============================================================================
def _clear_directory_contents(directory: Path, keep_names: set[str] | None = None) -> None:
  if not directory.is_dir():
    return
  keep = keep_names or set()
  try:
    entries = list(directory.iterdir())
  except OSError:
    return
  for item in entries:
    if item.name in keep:
      continue
    try:
      if item.is_dir() and not item.is_symlink():
        shutil.rmtree(item, ignore_errors=True)
      else:
        item.unlink(missing_ok=True)
    except OSError:
      pass


def clean_execution_cache(clean_disk: bool = True) -> None:
  """Limpia explícitamente buffers en memoria y archivos temporales/cachés en disco.

  Se invoca siempre fuera de la región cronometrada entre configuraciones y entre
  repeticiones para evitar que una ejecución contamine a la siguiente.
  """
  if clean_disk:
    _clear_directory_contents(PRACTICE_OUTPUTS_DIR, keep_names=_KEEP_OUTPUT_FILES)
    for cache_dir in EXTRA_CACHE_DIRS:
      _clear_directory_contents(cache_dir)
  gc.collect()


# =============================================================================
# MODO WORKER (EJECUCIÓN AISLADA POR LOTE DE TAREAS DE UNA MISMA CONFIGURACIÓN)
# =============================================================================
def _detect_mpi_rank() -> int:
  for var in ("PMI_RANK", "OMPI_COMM_WORLD_RANK", "MV2_COMM_WORLD_RANK", "MSMPI_RANK", "SLURM_PROCID"):
    val = os.environ.get(var)
    if val is not None:
      try:
        return int(val)
      except ValueError:
        pass
  return 0


def _detect_mpi_local_rank() -> int:
  for var in ("MPI_LOCALRANKID", "OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK", "MSMPI_LOCALRANK"):
    val = os.environ.get(var)
    if val is not None:
      try:
        return int(val)
      except ValueError:
        pass
  return _detect_mpi_rank()


def _run_worker(args: argparse.Namespace) -> int:
  """Ejecuta una cola de pares `(sky_model, problem_size)` dentro de un mismo proceso limpio.

  Fija `HIPATIA_IMPL` y `OMP_NUM_THREADS` antes de importar los módulos del proyecto
  para que también surtan efecto en nodos remotos lanzados vía `mpiexec` (ej. Tailscale).
  """
  os.environ["HIPATIA_IMPL"] = args.impl
  os.environ["OMP_NUM_THREADS"] = str(args.worker_omp_threads)

  native = native_library_for(args.impl) if args.impl not in PY_IMPLS else None
  dll_dirs = register_dll_dirs([str(native.parent)] if native else None)

  rank = _detect_mpi_rank()
  is_local_leader = (_detect_mpi_local_rank() == 0)

  clean_execution_cache(clean_disk=is_local_leader)

  load_practice_inputs = importlib.import_module(MODULE_INPUT_LOADER).load_practice_inputs
  exec_mod = importlib.import_module(MODULE_EXECUTION)
  rad_mod = importlib.import_module(MODULE_RADIATION)
  therm_mod = importlib.import_module(MODULE_THERMAL)

  if args.impl not in PY_IMPLS:
    if rad_mod._lib is None or therm_mod._lib is None:
      detail = (
        getattr(rad_mod, "_LIB_ERROR", None) or getattr(therm_mod, "_LIB_ERROR", None) or "sin detalle"
      )
      raise RuntimeError(
        f"La implementación nativa '{args.impl}' no pudo cargar {NATIVE_LIB_NAME}.dll/.so "
        f"(rank {rank}, host {socket.gethostname()}, python {sys.executable}, dll={native}, "
        f"error={detail}, dll_dirs={dll_dirs}). Comprueba que libgomp-1.dll, libstdc++-6.dll, "
        f"libwinpthread-1.dll y libgcc_s_seh-1.dll estén junto a la DLL (make los copia)."
      )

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

  tasks: list[dict] = json.loads(args.worker_tasks) if args.worker_tasks else [{
    "sky_model": args.sky_model,
    "problem_size": args.problem_size,
    "reps": args.reps,
  }]

  # Warm-up ligero único por proceso worker (sobre 'base') salvo que se pida --warmup-per-case.
  cached_first_key: tuple[str, str] | None = None
  cached_first_inputs = None
  if args.warmup > 0 and not args.warmup_per_case and tasks:
    warm_sky = tasks[0]["sky_model"]
    warm_size = "base" if tasks[0]["problem_size"] != "base" else tasks[0]["problem_size"]
    warm_inputs = load_practice_inputs(sky_model=warm_sky, problem_size=warm_size)
    for _ in range(args.warmup):
      run_in = copy.deepcopy(warm_inputs)
      res = exec_mod.execute_models(run_in)
      del res, run_in
      clean_execution_cache(clean_disk=is_local_leader)
    if (warm_sky, warm_size) == (tasks[0]["sky_model"], tasks[0]["problem_size"]):
      cached_first_key = (warm_sky, warm_size)
      cached_first_inputs = warm_inputs
    else:
      del warm_inputs
      clean_execution_cache(clean_disk=is_local_leader)

  for task in tasks:
    sky = task["sky_model"]
    size = task["problem_size"]
    reps = int(task["reps"])

    if rank == 0:
      meta = {
        "suite": args.suite,
        "impl": args.impl,
        "sky_model": sky,
        "problem_size": size,
        "mpi_ranks": args.worker_mpi_ranks,
        "omp_threads": args.worker_omp_threads,
        "reps": reps,
      }
      print(f"BENCH_START:{json.dumps(meta)}", flush=True)

    clean_execution_cache(clean_disk=is_local_leader)

    if cached_first_key == (sky, size) and cached_first_inputs is not None:
      base_inputs = cached_first_inputs
      cached_first_inputs = None
      cached_first_key = None
    else:
      base_inputs = load_practice_inputs(sky_model=sky, problem_size=size)

    case_warmups = args.warmup if args.warmup_per_case else 0
    total_iters = case_warmups + reps

    for it in range(total_iters):
      clean_execution_cache(clean_disk=is_local_leader)
      run_inputs = copy.deepcopy(base_inputs)
      timings["view"] = 0.0
      timings["rad"] = 0.0
      timings["thermal"] = 0.0

      t0 = time.perf_counter()
      res = exec_mod.execute_models(run_inputs)
      t_total = time.perf_counter() - t0

      del res, run_inputs
      clean_execution_cache(clean_disk=is_local_leader)

      if it >= case_warmups and rank == 0:
        row = {
          "timestamp": datetime.now(timezone.utc).isoformat(),
          "suite": args.suite,
          "impl": args.impl,
          "sky_model": sky,
          "problem_size": size,
          "mpi_ranks": args.worker_mpi_ranks,
          "omp_threads": args.worker_omp_threads,
          "rep_id": it - case_warmups + 1,
          "t_total_s": round(t_total, 6),
          "t_view_s": round(timings["view"], 6),
          "t_rad_s": round(timings["rad"], 6),
          "t_thermal_s": round(timings["thermal"], 6),
        }
        print(f"BENCH_ROW:{json.dumps(row)}", flush=True)

    del base_inputs
    clean_execution_cache(clean_disk=is_local_leader)

  return 0


# =============================================================================
# PERSISTENCIA INCREMENTAL (MERGE / UPSERT) Y CÁLCULO DE RESÚMENES
# =============================================================================
def config_key_from_row(row: dict) -> ConfigKey:
  """Clave única `(impl, sky_model, problem_size, threads, mpi_ranks)`."""
  return (
    str(row["impl"]),
    str(row["sky_model"]),
    str(row["problem_size"]),
    int(row["omp_threads"]),
    int(row["mpi_ranks"]),
  )


def _config_sort_key(key: ConfigKey) -> tuple[int, str, int, int, int, int]:
  impl, sky, size, threads, ranks = key
  impl_idx = ALL_IMPLS.index(impl) if impl in ALL_IMPLS else len(ALL_IMPLS)
  sky_idx = SKY_ORDER.index(sky) if sky in SKY_ORDER else len(SKY_ORDER)
  size_idx = SIZE_ORDER.index(size) if size in SIZE_ORDER else len(SIZE_ORDER)
  return (impl_idx, impl, sky_idx, size_idx, ranks, threads)


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + ".tmp")
  try:
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=fieldnames)
      writer.writeheader()
      writer.writerows(rows)
    os.replace(tmp_path, path)
  except PermissionError:
    # Fallback en Windows si otro visor mantiene abierto el CSV en modo lectura
    if tmp_path.exists():
      try:
        tmp_path.unlink()
      except OSError:
        pass
    with path.open("w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=fieldnames)
      writer.writeheader()
      writer.writerows(rows)


def load_raw_by_key(raw_csv: Path) -> dict[ConfigKey, list[dict]]:
  grouped: dict[ConfigKey, list[dict]] = {}
  if not raw_csv.is_file():
    return grouped
  with raw_csv.open("r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
      if not row.get("impl"):
        continue
      grouped.setdefault(config_key_from_row(row), []).append(row)
  return grouped


def save_raw_by_key(raw_csv: Path, raw_by_key: dict[ConfigKey, list[dict]]) -> None:
  flat_rows: list[dict] = []
  for key in sorted(raw_by_key.keys(), key=_config_sort_key):
    rows = sorted(raw_by_key[key], key=lambda r: int(r.get("rep_id", 0)))
    for r in rows:
      flat_rows.append({col: r.get(col, "") for col in RAW_FIELDS})
  _write_csv_atomic(raw_csv, RAW_FIELDS, flat_rows)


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
  """Fusiona/actualiza `summary_benchmarks.csv` a partir de `raw_benchmarks.csv`.

  Conserva además filas previas de `summary_benchmarks.csv` cuya clave no exista en
  `raw_benchmarks.csv`, recalculando Ganancia de Lenguaje, Speedup y Eficiencia globales.
  """
  raw_by_key = load_raw_by_key(raw_csv)

  existing_summary: dict[ConfigKey, dict] = {}
  if summary_csv.is_file():
    with summary_csv.open("r", newline="", encoding="utf-8") as f:
      for row in csv.DictReader(f):
        if not row.get("impl"):
          continue
        existing_summary[config_key_from_row(row)] = row

  stats_by_key: dict[ConfigKey, dict] = {}

  # 1. Filas previas que solo existieran en summary_benchmarks.csv
  for key, row in existing_summary.items():
    if key not in raw_by_key:
      stats_by_key[key] = {
        "suite": row.get("suite", "mpi" if key[0] == IMPL_MPI else "local"),
        "n_reps": int(row["n_reps"]) if str(row.get("n_reps", "")).strip() else 1,
        "t_total_mean": float(row["t_total_mean"]),
        "t_total_median": float(row["t_total_median"]),
        "t_total_std": float(row["t_total_std"]),
        "t_total_min": float(row["t_total_min"]),
        "t_total_max": float(row["t_total_max"]),
        "t_total_iqr": float(row["t_total_iqr"]),
        "t_view_mean": float(row["t_view_mean"]),
        "t_rad_mean": float(row["t_rad_mean"]),
        "t_thermal_mean": float(row["t_thermal_mean"]),
      }

  # 2. Estadísticas frescas desde raw_benchmarks.csv (upsert sobre claves existentes)
  for key, rows in raw_by_key.items():
    totals = [float(r["t_total_s"]) for r in rows]
    views = [float(r["t_view_s"]) for r in rows]
    rads = [float(r["t_rad_s"]) for r in rows]
    therms = [float(r["t_thermal_s"]) for r in rows]
    suite = rows[-1].get("suite") or ("mpi" if key[0] == IMPL_MPI else "local")

    stats_by_key[key] = {
      "suite": suite,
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

  if not stats_by_key:
    return []

  # Referencias por (sky_model, problem_size)
  py_ref: dict[tuple[str, str], float] = {}
  cpp1_ref: dict[tuple[str, str], float] = {}
  omp1_ref: dict[tuple[str, str], float] = {}
  mpi1_ref: dict[tuple[str, str], float] = {}

  for (impl, sky, size, threads, ranks), st in stats_by_key.items():
    if impl == IMPL_PY:
      py_ref[(sky, size)] = st["t_total_median"]
    elif impl == IMPL_CPP:
      cpp1_ref[(sky, size)] = st["t_total_median"]
    elif impl == IMPL_OMP and threads == 1 and ranks == 1:
      omp1_ref[(sky, size)] = st["t_total_median"]
    elif impl == IMPL_MPI and threads == 1 and ranks == 1:
      mpi1_ref[(sky, size)] = st["t_total_median"]

  out_rows: list[dict] = []
  for key in sorted(stats_by_key.keys(), key=_config_sort_key):
    impl, sky, size, threads, ranks = key
    st = stats_by_key[key]
    t_med = st["t_total_median"]

    t_py = py_ref.get((sky, size))
    base_cpp = cpp1_ref.get((sky, size)) or omp1_ref.get((sky, size))

    lang_gain = ""
    if t_py and impl != IMPL_PY:
      if impl == IMPL_CPP and t_med > 0:
        lang_gain = f"{t_py / t_med:.4f}"
      elif base_cpp and base_cpp > 0:
        lang_gain = f"{t_py / base_cpp:.4f}"

    speedup = ""
    eff = ""
    if impl == IMPL_CPP:
      speedup = "1.0000"
      eff = "1.0000"
    elif impl in (IMPL_OMP, IMPL_MPI, IMPL_GPU):
      ref_t = base_cpp or (mpi1_ref.get((sky, size)) if impl == IMPL_MPI else None)
      workers = threads if impl != IMPL_MPI else (ranks * threads)
      if ref_t and t_med > 0 and workers > 0:
        s_n = ref_t / t_med
        speedup = f"{s_n:.4f}"
        eff = f"{s_n / workers:.4f}"

    out_rows.append({
      "suite": st["suite"],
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
    })

  _write_csv_atomic(summary_csv, SUMMARY_FIELDS, out_rows)
  return out_rows


# =============================================================================
# CURVA DE AMDAHL (2_OpenMP_Cpp)
# =============================================================================
def _fit_serial_fraction(points: list[tuple[int, float]]) -> float | None:
  num = 0.0
  den = 0.0
  for n, s in points:
    if n <= 1 or s <= 0:
      continue
    x = 1.0 / n
    y = 1.0 / s
    num += (y - x) * (1.0 - x)
    den += (1.0 - x) ** 2
  if den == 0.0:
    return None
  return min(1.0, max(0.0, num / den))


def compute_amdahl(raw_csv: Path, out_csv: Path) -> list[dict]:
  if not raw_csv.is_file():
    return []

  samples: dict[tuple[str, str, int], dict[str, list[float]]] = {}
  with raw_csv.open("r", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
      if row.get("impl") != IMPL_OMP:
        continue
      key = (row["sky_model"], row["problem_size"], int(row["omp_threads"]))
      bucket = samples.setdefault(key, {m: [] for m in AMDAHL_METRICS})
      for metric, col in AMDAHL_METRICS.items():
        bucket[metric].append(float(row[col]))

  if not samples:
    return []

  medians = {key: {m: statistics.median(v) for m, v in b.items()} for key, b in samples.items()}

  def size_key(pair: tuple[str, str]) -> tuple[str, int]:
    sky, size = pair
    return (sky, SIZE_ORDER.index(size) if size in SIZE_ORDER else len(SIZE_ORDER))

  out_rows: list[dict] = []
  for sky, size in sorted({(k[0], k[1]) for k in medians}, key=size_key):
    threads_list = sorted(k[2] for k in medians if k[0] == sky and k[1] == size)
    if 1 not in threads_list:
      continue

    for metric in AMDAHL_METRICS:
      t1 = medians[(sky, size, 1)][metric]
      if t1 <= 0:
        continue
      speedups = {
        n: t1 / medians[(sky, size, n)][metric]
        for n in threads_list
        if medians[(sky, size, n)][metric] > 0
      }
      f_fit = _fit_serial_fraction(list(speedups.items()))

      for n in threads_list:
        s = speedups.get(n)
        if s is None:
          continue
        out_rows.append({
          "sky_model": sky,
          "problem_size": size,
          "metric": metric,
          "omp_threads": n,
          "n_reps": len(samples[(sky, size, n)][metric]),
          "t_median_s": f"{medians[(sky, size, n)][metric]:.6f}",
          "speedup": f"{s:.4f}",
          "efficiency": f"{s / n:.4f}",
          "karp_flatt": f"{(1.0 / s - 1.0 / n) / (1.0 - 1.0 / n):.4f}" if n > 1 else "",
          "serial_fraction_fit": f"{f_fit:.4f}" if f_fit is not None else "",
          "speedup_amdahl_fit": f"{1.0 / (f_fit + (1.0 - f_fit) / n):.4f}" if f_fit is not None else "",
        })

  if out_rows:
    _write_csv_atomic(out_csv, AMDAHL_FIELDS, out_rows)
  return out_rows


def plot_amdahl(rows: list[dict], out_dir: Path) -> list[Path] | None:
  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
  except ImportError:
    return None

  paths: list[Path] = []
  for sky in sorted({r["sky_model"] for r in rows}):
    sizes = [s for s in SIZE_ORDER if any(r["sky_model"] == sky and r["problem_size"] == s for r in rows)]
    if not sizes:
      continue
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.4 * len(sizes), 4.0), squeeze=False)
    for ax, size in zip(axes[0], sizes):
      sel = [r for r in rows if r["sky_model"] == sky and r["problem_size"] == size]
      threads = sorted({int(r["omp_threads"]) for r in sel})
      for metric in AMDAHL_METRICS:
        pts = sorted((int(r["omp_threads"]), float(r["speedup"])) for r in sel if r["metric"] == metric)
        if pts:
          ax.plot(*zip(*pts), marker="o", label=metric)
      fit = sorted(
        (int(r["omp_threads"]), float(r["speedup_amdahl_fit"]))
        for r in sel if r["metric"] == "total" and r["speedup_amdahl_fit"] != ""
      )
      if fit:
        f_val = next(float(r["serial_fraction_fit"]) for r in sel if r["metric"] == "total" and r["serial_fraction_fit"] != "")
        ax.plot(*zip(*fit), "--", color="black", label=f"Amdahl (f={f_val:.3f})")
      ax.plot(threads, threads, ":", color="gray", label="ideal")
      ax.set_title(f"{sky} - {size}")
      ax.set_xlabel("hilos OpenMP")
      ax.set_ylabel("speedup vs 1 hilo")
      ax.set_xticks(threads)
      ax.grid(alpha=0.3)
      ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / f"amdahl_omp_{sky}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
  return paths


# =============================================================================
# PLANIFICACIÓN DE LOTES DE TRABAJOS Y CONSTRUCCIÓN DE COMANDOS MPI / LOCAL
# =============================================================================
def _is_msmpi(mpiexec_bin: str) -> bool:
  resolved = (shutil.which(mpiexec_bin) or mpiexec_bin).lower()
  if "microsoft mpi" in resolved or "msmpi" in resolved:
    return True
  return os.name == "nt" and os.path.isdir(MSMPI_BIN) and "openmpi" not in resolved and "mpich" not in resolved


def parse_hosts(hosts: str | None) -> list[tuple[str, int | None]]:
  """Parsea 'ip1:1,ip2:2' -> [(ip1, 1), (ip2, 2)] (slots None si no se indican)."""
  parsed: list[tuple[str, int | None]] = []
  for item in (hosts or "").split(","):
    item = item.strip()
    if not item:
      continue
    if ":" in item:
      h_name, h_cnt = item.rsplit(":", 1)
      parsed.append((h_name.strip(), int(h_cnt)))
    else:
      parsed.append((item, None))
  return parsed


def total_host_slots(hosts: str | None) -> int | None:
  """Slots totales declarados en --hosts (None si algún host no declara slots)."""
  parsed = parse_hosts(hosts)
  if not parsed or any(c is None for _, c in parsed):
    return None
  return sum(c for _, c in parsed if c is not None)


def allocate_ranks(parsed_hosts: list[tuple[str, int | None]], mpi_ranks: int) -> list[int]:
  """Reparte `mpi_ranks` entre hosts en round-robin respetando los slots de cada uno.

  Con `ips 1+1` slots: ranks=1 -> [1, 0] (solo el primer nodo), ranks=2 -> [1, 1].
  Lanza ValueError si `mpi_ranks` excede los slots disponibles (evita oversubscribe silencioso).
  """
  caps = [c if c is not None else mpi_ranks for _, c in parsed_hosts]
  if mpi_ranks > sum(caps):
    raise ValueError(
      f"--mpi-ranks {mpi_ranks} excede los slots de --hosts ({sum(caps)}): "
      f"{','.join(f'{h}:{c}' for h, c in parsed_hosts)}"
    )
  counts = [0] * len(parsed_hosts)
  left = mpi_ranks
  while left > 0:
    for i, cap in enumerate(caps):
      if left > 0 and counts[i] < cap:
        counts[i] += 1
        left -= 1
  return counts


def parse_remote_python(spec: str | None) -> tuple[str | None, dict[str, str]]:
  """'C:\\Python312\\python.exe' (para todos) o 'ip1=C:\\...\\python.exe,ip2=D:\\...\\python.exe'."""
  default: str | None = None
  per_host: dict[str, str] = {}
  if not spec:
    return default, per_host
  for item in spec.split(","):
    item = item.strip()
    if not item:
      continue
    if "=" in item:
      h, p = item.split("=", 1)
      per_host[h.strip()] = p.strip().strip("\"'")
    else:
      default = item.strip("\"'")
  return default, per_host


def build_mpiexec_command(
  mpiexec_bin: str,
  mpi_ranks: int,
  omp_threads: int,
  impl: str,
  worker_cmd: list[str],
  hostfile: Path | None = None,
  hosts: str | None = None,
  mpi_extra_args: str = "",
  python_by_host: dict[str, str] | None = None,
) -> list[str]:
  """Construye la línea de comandos de `mpiexec` compatible con MS-MPI y OpenMPI/MPICH (Tailscale).

  Con `hosts` y MS-MPI, los ranks se ajustan a cada `mpi_ranks` (round-robin respetando slots).
  Si `python_by_host` define rutas distintas de python.exe por host, se usan bloques MPMD
  (`-n k -host h python ... : -n k -host h2 python2 ...`).
  """
  msmpi = _is_msmpi(mpiexec_bin)
  cmd: list[str] = [mpiexec_bin]
  parsed_hosts = parse_hosts(hosts)
  python_by_host = python_by_host or {}

  genv: list[str] = []
  if msmpi and (hostfile is not None or parsed_hosts):
    genv = ["-genv", "HIPATIA_IMPL", impl, "-genv", "OMP_NUM_THREADS", str(omp_threads)]

  extra_tokens: list[str] = []
  if mpi_extra_args.strip():
    extra_tokens = shlex.split(mpi_extra_args, posix=(os.name != "nt"))
    if os.name == "nt":
      extra_tokens = [t.strip("\"'") for t in extra_tokens]

  if parsed_hosts:
    counts = allocate_ranks(parsed_hosts, mpi_ranks)
    active = [(h, c) for (h, _), c in zip(parsed_hosts, counts) if c > 0]
  else:
    active = []

  if msmpi and active and python_by_host:
    cmd.extend(genv + extra_tokens)
    for idx, (h_name, cnt) in enumerate(active):
      if idx:
        cmd.append(":")
      block_cmd = list(worker_cmd)
      block_cmd[0] = python_by_host.get(h_name, block_cmd[0])
      cmd.extend(["-n", str(cnt), "-host", h_name, *block_cmd])
    return cmd

  if msmpi and active:
    # En MS-MPI `-hosts k h1 c1 h2 c2` sustituye a `-n`: solo se listan hosts con ranks > 0.
    cmd.extend(["-hosts", str(len(active))])
    for h_name, cnt in active:
      cmd.extend([h_name, str(cnt)])
  else:
    cmd.extend(["-n", str(mpi_ranks)])
    if hostfile is not None:
      cmd.extend(["-machinefile" if msmpi else "-hostfile", str(hostfile)])
    if active:
      cmd.extend(["-host", ",".join(f"{h}:{c}" for h, c in active)])

  cmd.extend(genv)
  cmd.extend(extra_tokens)
  cmd.extend(worker_cmd)
  return cmd

def _build_worker_batches(args: argparse.Namespace) -> list[dict]:
  """Agrupa configuraciones por `(suite, impl, mpi_ranks, omp_threads)` para minimizar subprocesos."""
  max_cpus = detect_cpu_count()
  selected_impls = list(args.impls)
  py_reps = args.python_reps if getattr(args, "python_reps", None) else args.reps
  skip_slow_py = getattr(args, "skip_slow_python", False)

  # Ordenamos tareas poniendo primero tamaños pequeños ('base') para warm-up instantáneo
  ordered_sizes = [s for s in SIZE_ORDER if s in args.sizes] + [s for s in args.sizes if s not in SIZE_ORDER]
  ordered_skies = [s for s in SKY_ORDER if s in args.sky_models] + [s for s in args.sky_models if s not in SKY_ORDER]

  def make_tasks(reps_val: int, is_python: bool = False) -> list[dict]:
    t_list: list[dict] = []
    for size in ordered_sizes:
      if is_python and skip_slow_py and size == "xlarge":
        continue
      for sky in ordered_skies:
        t_list.append({"sky_model": sky, "problem_size": size, "reps": reps_val})
    return t_list

  batches: list[dict] = []

  for impl in selected_impls:
    if impl == IMPL_PY:
      tasks = make_tasks(py_reps, is_python=True)
      if tasks:
        batches.append({
          "suite": "local", "impl": IMPL_PY, "mpi_ranks": 1, "omp_threads": 1, "tasks": tasks,
        })

    elif impl == IMPL_CPP:
      tasks = make_tasks(args.reps)
      if tasks:
        batches.append({
          "suite": "local", "impl": IMPL_CPP, "mpi_ranks": 1, "omp_threads": 1, "tasks": tasks,
        })

    elif impl == IMPL_OMP:
      omp_list = sorted(set(args.omp_threads if args.omp_threads else DEFAULT_OMP_THREADS))
      tasks = make_tasks(args.reps)
      if tasks:
        for n_threads in omp_list:
          batches.append({
            "suite": "local", "impl": IMPL_OMP, "mpi_ranks": 1, "omp_threads": n_threads, "tasks": tasks,
          })

    elif impl == IMPL_GPU:
      gpu_omp_list = sorted(set(args.omp_threads)) if getattr(args, "omp_threads", None) else [max_cpus]
      tasks = make_tasks(args.reps)
      if tasks:
        for n_threads in gpu_omp_list:
          batches.append({
            "suite": "gpu", "impl": IMPL_GPU, "mpi_ranks": 1, "omp_threads": n_threads, "tasks": tasks,
          })

    elif impl == IMPL_MPI:
      explicit_configs = getattr(args, "mpi_configs", None)
      tasks = make_tasks(args.reps)
      if tasks:
        if explicit_configs:
          for ranks, omp_per_rank in dict.fromkeys(explicit_configs):
            batches.append({
              "suite": "mpi", "impl": IMPL_MPI,
              "mpi_ranks": int(ranks), "omp_threads": int(omp_per_rank), "tasks": tasks,
            })
        else:
          ranks_list = list(dict.fromkeys(getattr(args, "mpi_ranks", DEFAULT_MPI_RANKS)))
          explicit_omp = getattr(args, "omp_threads", None)
          for ranks in ranks_list:
            omp_candidates = (
              sorted(set(explicit_omp))
              if explicit_omp is not None
              else [max(1, max_cpus // max(1, ranks))]
            )
            for omp_per_rank in omp_candidates:
              batches.append({
                "suite": "mpi", "impl": IMPL_MPI,
                "mpi_ranks": ranks, "omp_threads": omp_per_rank, "tasks": tasks,
              })

  return batches


def _batch_env(batch: dict) -> dict[str, str]:
  env = os.environ.copy()
  env["HIPATIA_IMPL"] = batch["impl"]
  env["OMP_NUM_THREADS"] = str(batch["omp_threads"])
  env["PYTHONUNBUFFERED"] = "1"
  return env


# =============================================================================
# ORQUESTADOR PRINCIPAL
# =============================================================================
def run_orchestrator(args: argparse.Namespace) -> int:
  max_cpus = detect_cpu_count()
  args.sizes = resolve_default_sizes(args.sizes)
  ram_gb = detect_total_ram_gb()

  if ram_gb is not None and ram_gb <= LOW_RAM_THRESHOLD_GB and any(s in ("large", "xlarge") for s in args.sizes):
    print(
      f"[aviso] RAM física detectada: {ram_gb:.1f} GB (<= {LOW_RAM_THRESHOLD_GB:.0f} GB) con tamaños 'large'/'xlarge': "
      "riesgo alto de paginación en disco (swapping).",
      flush=True,
    )

  batches = _build_worker_batches(args)
  if not batches:
    print("No hay trabajos que ejecutar.")
    return 0

  omp_sweep = sorted({b["omp_threads"] for b in batches if b["impl"] == IMPL_OMP})
  if omp_sweep and max(omp_sweep) > max_cpus:
    print(
      f"[aviso] Se solicitan hasta {max(omp_sweep)} hilos OpenMP en una máquina con {max_cpus} CPUs lógicas.",
      flush=True,
    )

  out_dir: Path = args.output_dir
  out_dir.mkdir(parents=True, exist_ok=True)
  raw_csv = out_dir / RAW_CSV_NAME
  summary_csv = out_dir / SUMMARY_CSV_NAME
  amdahl_csv = out_dir / AMDAHL_CSV_NAME

  failed: list[str] = []
  native_impls = sorted({b["impl"] for b in batches if b["impl"] not in PY_IMPLS})
  if native_impls:
    bad_impls = preflight_native(native_impls)
    if bad_impls:
      print(f"\n[preflight] Se omiten implementaciones con fallo de carga: {', '.join(sorted(bad_impls))}\n",
            file=sys.stderr, flush=True)
      failed.extend(f"preflight {i}" for i in sorted(bad_impls))
      batches = [b for b in batches if b["impl"] not in bad_impls]

  mpiexec_bin = getattr(args, "mpiexec", MPIEXEC_DEFAULT)
  if any(b["suite"] == "mpi" for b in batches) and shutil.which(mpiexec_bin) is None and not Path(mpiexec_bin).is_file():
    print(f"ERROR: no se encontró '{mpiexec_bin}' en PATH; se omiten los trabajos MPI.", file=sys.stderr, flush=True)
    failed.append(f"{mpiexec_bin} ausente")
    batches = [b for b in batches if b["suite"] != "mpi"]

  if not batches:
    return 1

  total_configs = sum(len(b["tasks"]) for b in batches)
  print(
    f"CPUs lógicas: {max_cpus} | Lotes worker: {len(batches)} | Configuraciones totales: {total_configs}",
    flush=True,
  )

  reset_all = getattr(args, "reset", False) or getattr(args, "overwrite", False)
  if reset_all:
    raw_by_key: dict[ConfigKey, list[dict]] = {}
    for p in (raw_csv, summary_csv, amdahl_csv):
      if p.is_file():
        try:
          p.unlink()
        except OSError:
          pass
  else:
    raw_by_key = load_raw_by_key(raw_csv)

  clean_execution_cache(clean_disk=True)

  engine_script = str(Path(__file__).resolve())
  remote_py_default, remote_py_by_host = parse_remote_python(getattr(args, "remote_python", None))
  remote_root = getattr(args, "remote_repo_root", None)
  if remote_root:
    # Misma ruta de script en todos los nodos (el repo local puede estar en otra carpeta/usuario).
    engine_script = str(Path(remote_root) / "benchmarks" / "scripts" / Path(__file__).name)
  config_counter = 0
  interrupted = False
  ran_omp = False

  for batch in batches:
    env = _batch_env(batch)
    worker_cmd = [
      (remote_py_default or sys.executable) if batch["suite"] == "mpi" else sys.executable,
      engine_script,
      "--worker",
      "--suite", batch["suite"],
      "--impl", batch["impl"],
      "--worker-mpi-ranks", str(batch["mpi_ranks"]),
      "--worker-omp-threads", str(batch["omp_threads"]),
      "--warmup", str(args.warmup),
      "--worker-tasks", json.dumps(batch["tasks"]),
    ]
    if getattr(args, "warmup_per_case", False):
      worker_cmd.append("--warmup-per-case")

    if batch["suite"] == "mpi":
      try:
        cmd = build_mpiexec_command(
          mpiexec_bin=mpiexec_bin,
          mpi_ranks=batch["mpi_ranks"],
          omp_threads=batch["omp_threads"],
          impl=batch["impl"],
          worker_cmd=worker_cmd,
          hostfile=getattr(args, "hostfile", None),
          hosts=getattr(args, "hosts", None),
          mpi_extra_args=getattr(args, "mpi_extra_args", ""),
          python_by_host=remote_py_by_host,
        )
      except ValueError as exc:
        print(f"ERROR: se omite el lote MPI ranks={batch['mpi_ranks']}: {exc}", file=sys.stderr, flush=True)
        failed.append(f"mpi ranks={batch['mpi_ranks']} (hosts/slots)")
        continue
      print(f"[mpi] {' '.join(cmd[:14])}{' ...' if len(cmd) > 14 else ''}", flush=True)
    else:
      cmd = worker_cmd

    proc = None
    active_reps_expected = args.reps
    seen_fresh_keys: set[ConfigKey] = set()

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
        if line.startswith("BENCH_START:"):
          meta = json.loads(line[len("BENCH_START:"):])
          config_counter += 1
          active_reps_expected = int(meta["reps"])
          rk_info = f"ranks={meta['mpi_ranks']} " if meta["suite"] == "mpi" else ""
          print(
            f"[{config_counter}/{total_configs}] impl={meta['impl']} "
            f"sky={meta['sky_model']} size={meta['problem_size']} "
            f"{rk_info}threads={meta['omp_threads']} (reps={active_reps_expected})",
            flush=True,
          )
        elif line.startswith("BENCH_ROW:"):
          row_data = json.loads(line[len("BENCH_ROW:"):])
          key = config_key_from_row(row_data)
          if key not in seen_fresh_keys:
            seen_fresh_keys.add(key)
            raw_by_key[key] = []
          raw_by_key[key].append(row_data)
          save_raw_by_key(raw_csv, raw_by_key)
          if row_data["impl"] == IMPL_OMP:
            ran_omp = True
          print(
            f"   rep {row_data['rep_id']}/{active_reps_expected}: "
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
      print(
        "\nInterrumpido por el usuario (Ctrl+C): se detiene el proceso actual y se consolidan los CSV.",
        file=sys.stderr,
        flush=True,
      )
      if proc is not None:
        proc.terminate()
        try:
          proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
          proc.kill()
      interrupted = True
      break
    finally:
      clean_execution_cache(clean_disk=True)

    if rc != 0:
      if other_lines:
        print("\n".join(other_lines), file=sys.stderr, flush=True)
      label = f"{batch['impl']} (ranks={batch['mpi_ranks']}, threads={batch['omp_threads']})"
      print(f"ERROR: lote '{label}' terminó con código {rc}", file=sys.stderr, flush=True)
      failed.append(label)

  rows = compute_summary(raw_csv, summary_csv)
  executed_impls = {b["impl"] for b in batches}
  shown_rows = [r for r in rows if r["impl"] in executed_impls] or rows

  if shown_rows:
    print("\nResumen actualizado (medias en s):")
    print(f"  {'impl':<22}{'sky':<12}{'size':<8}{'rk':>3}{'thr':>5}{'total':>10}{'view':>9}{'rad':>9}{'thermal':>9}{'speedup':>9}")
    for r in shown_rows:
      print(
        f"  {r['impl']:<22}{r['sky_model']:<12}{r['problem_size']:<8}{int(r['mpi_ranks']):>3}{int(r['omp_threads']):>5}"
        f"{float(r['t_total_mean']):>10.3f}{float(r['t_view_mean']):>9.3f}"
        f"{float(r['t_rad_mean']):>9.3f}{float(r['t_thermal_mean']):>9.3f}"
        f"{r['speedup_parallel'] or '-':>9}"
      )

  amdahl_rows: list[dict] = []
  plots: list[Path] | None = []
  if ran_omp or (IMPL_OMP in executed_impls and raw_csv.is_file()):
    amdahl_rows = compute_amdahl(raw_csv, amdahl_csv)
    if amdahl_rows:
      print("\nCurva de Amdahl OpenMP (speedup del total vs OpenMP con 1 hilo):")
      curves: dict[tuple[str, str], list[dict]] = {}
      for r in amdahl_rows:
        if r["metric"] == "total":
          curves.setdefault((r["sky_model"], r["problem_size"]), []).append(r)
      for (sky, size), rs in curves.items():
        curve = "  ".join(f"{r['omp_threads']}h:{float(r['speedup']):.2f}x" for r in rs)
        f_fit = rs[0]["serial_fraction_fit"]
        extra = f"   f_serie={float(f_fit):.3f}" if f_fit != "" else ""
        print(f"  {sky:<12}{size:<8}{curve}{extra}")
      plots = plot_amdahl(amdahl_rows, out_dir)

  print(f"\nResultados consolidados (merge/upsert) en:\n  - {raw_csv}\n  - {summary_csv}")
  if amdahl_rows:
    print(f"  - {amdahl_csv}")
    for p in plots or []:
      print(f"  - {p}")

  if interrupted:
    return 130
  if failed:
    print(f"\nTrabajos fallidos u omitidos ({len(failed)}): " + "; ".join(failed), file=sys.stderr)
    return 1
  return 0


# =============================================================================
# CONSTRUCTOR DE CLI COMPARTIDO PARA LOS SCRIPTS ESPECIALIZADOS
# =============================================================================
def add_common_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument(
    "--sizes",
    nargs="+",
    choices=SIZE_ORDER,
    default=None,
    help="Tamaños del problema (por defecto: todos, o base/medium si RAM física <= 9 GB).",
  )
  parser.add_argument(
    "--sky-models",
    nargs="+",
    choices=SKY_ORDER,
    default=list(SKY_ORDER),
    help="Modelos de cielo a evaluar (por defecto: isotropic anisotropic).",
  )
  parser.add_argument(
    "--warmup",
    type=int,
    default=1,
    help="Iteraciones de warm-up por proceso worker sobre tamaño ligero (por defecto: 1).",
  )
  parser.add_argument(
    "--warmup-per-case",
    action="store_true",
    help="Ejecuta el warm-up antes de cada tamaño/cielo en vez de una sola vez por proceso worker.",
  )
  parser.add_argument(
    "--reps",
    type=int,
    default=DEFAULT_REPS,
    help=f"Repeticiones cronometradas por configuración (por defecto: {DEFAULT_REPS}).",
  )
  parser.add_argument(
    "--reset",
    action="store_true",
    help="Borra por completo los CSV previos antes de medir (por defecto se hace merge/upsert por clave).",
  )
  parser.add_argument(
    "--overwrite",
    action="store_true",
    help=argparse.SUPPRESS,
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=RESULTS_DIR,
    help="Directorio de salida para los CSV de resultados (por defecto: benchmarks/results).",
  )


def add_mpi_arguments(
  parser: argparse.ArgumentParser,
  default_omp_threads: list[int] | None = None,
  default_mpi_ranks: list[int] | None = tuple(DEFAULT_MPI_RANKS),
) -> None:
  parser.add_argument(
    "--mpi-ranks",
    nargs="+",
    type=int,
    default=list(default_mpi_ranks) if default_mpi_ranks is not None else None,
    help="Número de procesos/ranks MPI a barrer (por defecto: 1 2 4 o perfil simétrico local).",
  )
  parser.add_argument(
    "--omp-threads",
    nargs="+",
    type=int,
    default=default_omp_threads,
    help="Hilos OpenMP por rank MPI (por defecto: auto = CPUs_locales // mpi_ranks).",
  )
  parser.add_argument(
    "--hostfile",
    type=Path,
    default=None,
    help="Ruta a hostfile/machinefile con IPs (ej. Tailscale) para ejecución distribuida con mpiexec.",
  )
  parser.add_argument(
    "--hosts",
    type=str,
    default=None,
    help="Lista de nodos/IPs separados por comas (ej. '100.64.0.1,100.64.0.2' o 'pc1:2,pc2:2').",
  )
  parser.add_argument(
    "--mpi-extra-args",
    type=str,
    default="",
    help="Argumentos adicionales para mpiexec (ej. '--mca btl_tcp_if_include tailscale0').",
  )
  parser.add_argument(
    "--mpiexec",
    type=str,
    default=MPIEXEC_DEFAULT,
    help=f"Ejecutable de MPI launcher (por defecto: {MPIEXEC_DEFAULT}).",
  )
  parser.add_argument(
    "--remote-python",
    type=str,
    default=None,
    help=(
      "python.exe para los ranks MPI: una ruta para todos los nodos, o 'ip1=ruta1,ip2=ruta2' "
      "si difiere entre PCs (por defecto: el python local)."
    ),
  )
  parser.add_argument(
    "--remote-repo-root",
    type=str,
    default=None,
    help="Raíz del repo en los nodos (ej. C:\\Reto) si difiere de la ruta local; fija la ruta del script worker.",
  )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Motor común de Benchmarks Hipatia (excluye 4_GPU_Cpp por defecto; merge/upsert incremental)."
  )
  add_common_arguments(parser)
  parser.add_argument(
    "--impls",
    nargs="+",
    choices=ALL_IMPLS,
    default=list(LOCAL_IMPLS),
    help="Implementaciones a ejecutar (por defecto locales: Python, C++ secuencial y OpenMP; 4_GPU_Cpp excluida).",
  )
  parser.add_argument(
    "--skip-slow-python",
    action="store_true",
    help="Omite 0_Secuencial_Python en tamaño xlarge.",
  )
  parser.add_argument(
    "--python-reps",
    type=int,
    default=None,
    help="Repeticiones específicas para 0_Secuencial_Python (por defecto = --reps).",
  )
  parser.add_argument(
    "--omp-threads",
    nargs="+",
    type=int,
    default=None,
    help="Hilos OpenMP (por defecto: 1 3 6 9 12 en 2_OpenMP_Cpp; CPUs // ranks en 3_MPI_Cpp).",
  )
  parser.add_argument("--mpi-ranks", nargs="+", type=int, default=list(DEFAULT_MPI_RANKS))
  parser.add_argument("--hostfile", type=Path, default=None)
  parser.add_argument("--hosts", type=str, default=None)
  parser.add_argument("--mpi-extra-args", type=str, default="")
  parser.add_argument("--mpiexec", type=str, default=MPIEXEC_DEFAULT)

  # Argumentos internos del modo worker
  parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
  parser.add_argument("--suite", type=str, default="local", help=argparse.SUPPRESS)
  parser.add_argument("--impl", type=str, default=IMPL_OMP, help=argparse.SUPPRESS)
  parser.add_argument("--sky-model", type=str, default="isotropic", help=argparse.SUPPRESS)
  parser.add_argument("--problem-size", type=str, default="base", help=argparse.SUPPRESS)
  parser.add_argument("--worker-mpi-ranks", type=int, default=1, help=argparse.SUPPRESS)
  parser.add_argument("--worker-omp-threads", type=int, default=1, help=argparse.SUPPRESS)
  parser.add_argument("--worker-tasks", type=str, default="", help=argparse.SUPPRESS)
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = parse_args(argv)
  if args.worker:
    return _run_worker(args)
  return run_orchestrator(args)


if __name__ == "__main__":
  raise SystemExit(main())
