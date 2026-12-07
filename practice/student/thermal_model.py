"""Editable boundary between the practice harness and the thermal model (Fase 1: 1_Secuencial_Cpp)."""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
from pathlib import Path
import numpy as np

_DLL_DIR_HANDLES: list[object] = []


def _register_native_dll_dirs(student_dir: Path, impl: str) -> None:
  candidates: list[str] = [
    str(student_dir / impl),
    str(student_dir / "4_GPU_Cpp"),
  ]
  cuda_env = os.environ.get("CUDA_PATH")
  if cuda_env:
    candidates.append(os.path.join(cuda_env, "bin", "x64"))
    candidates.append(os.path.join(cuda_env, "bin"))
  cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
  if cuda_root.is_dir():
    for vdir in sorted(cuda_root.glob("v*"), reverse=True):
      candidates.append(str(vdir / "bin" / "x64"))
      candidates.append(str(vdir / "bin"))
  candidates.extend([
    str(student_dir / impl),
    r"C:\mingw64\bin", r"C:\mingw32\bin", r"C:\MinGW\bin",
    r"C:\msys64\ucrt64\bin", r"C:\msys64\mingw64\bin",
    os.environ.get("MSMPI_BIN", "").rstrip("\\/"),
    r"C:\Program Files\Microsoft MPI\Bin",
    os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"),
  ])
  # Procesos lanzados por smpd.exe no heredan el PATH interactivo: se resuelve g++ si es visible.
  _gxx = shutil.which("g++")
  if _gxx:
    candidates.append(str(Path(_gxx).resolve().parent))

  seen: set[str] = set()
  valid_dirs: list[str] = []
  for d in candidates:
    norm = os.path.normcase(os.path.abspath(d))
    if norm not in seen and os.path.isdir(d):
      seen.add(norm)
      valid_dirs.append(d)

  if hasattr(os, "add_dll_directory"):
    for d in valid_dirs:
      try:
        _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
      except OSError:
        pass

  if os.name == "nt" and valid_dirs:
    cur_path = os.environ.get("PATH", "")
    cur_entries = {os.path.normcase(os.path.abspath(p)) for p in cur_path.split(os.pathsep) if p}
    prepend = [d for d in valid_dirs if os.path.normcase(os.path.abspath(d)) not in cur_entries]
    if prepend:
      os.environ["PATH"] = os.pathsep.join(prepend) + (os.pathsep + cur_path if cur_path else "")

from practice.infrastructure.contracts import ThermalInput, ThermalOutput

# Selector dinámico de implementación: 1_Secuencial_Cpp, 2_OpenMP_Cpp, 3_MPI_Cpp (por defecto)
_STUDENT_DIR = Path(__file__).resolve().parent
_IMPL = os.environ.get("HIPATIA_IMPL", "3_MPI_Cpp")
_register_native_dll_dirs(_STUDENT_DIR, _IMPL)
_CANDIDATES = [
  _STUDENT_DIR / _IMPL / "libhipatia_native.so",
  _STUDENT_DIR / _IMPL / "libhipatia_native.dll",
  _STUDENT_DIR / "libhipatia_native.so",
  _STUDENT_DIR / "libhipatia_native.dll",
]
_DLL_PATH = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[1])


class ThermalInputsPlanar(ctypes.Structure):
  _fields_ = [
    ("number_cells", ctypes.c_int32),
    ("number_steps", ctypes.c_int32),
    ("number_roots", ctypes.c_int32),
    ("number_coeff", ctypes.c_int32),
    ("coeff_a_ctf_flip", ctypes.POINTER(ctypes.c_double)),
    ("coeff_b_ctf_flip", ctypes.POINTER(ctypes.c_double)),
    ("coeff_c_ctf_flip", ctypes.POINTER(ctypes.c_double)),
    ("coeff_d_ctf_flip", ctypes.POINTER(ctypes.c_double)),
    ("coeff_a0", ctypes.POINTER(ctypes.c_double)),
    ("coeff_b0", ctypes.POINTER(ctypes.c_double)),
    ("coeff_c0", ctypes.POINTER(ctypes.c_double)),
    ("emissivity", ctypes.POINTER(ctypes.c_double)),
    ("view_factor_matrix", ctypes.POINTER(ctypes.c_double)),
    ("solar_global_irradiance", ctypes.POINTER(ctypes.c_double)),
    ("sky_irradiance_eps", ctypes.POINTER(ctypes.c_double)),
    ("ground_irradiance_eps", ctypes.POINTER(ctypes.c_double)),
    ("outdoor_air_temperature", ctypes.POINTER(ctypes.c_double)),
    ("indoor_air_temperature", ctypes.POINTER(ctypes.c_double)),
    ("indoor_convective_coeff", ctypes.c_double),
    ("outdoor_convective_coeff", ctypes.c_double),
  ]


class ThermalOutputsPlanar(ctypes.Structure):
  _fields_ = [
    ("temperature_indoor", ctypes.POINTER(ctypes.c_double)),
    ("temperature_outdoor", ctypes.POINTER(ctypes.c_double)),
    ("heat_flux_indoor", ctypes.POINTER(ctypes.c_double)),
    ("heat_flux_outdoor", ctypes.POINTER(ctypes.c_double)),
    ("radiant_heat_flux", ctypes.POINTER(ctypes.c_double)),
    ("long_radiant_heat_flux", ctypes.POINTER(ctypes.c_double)),
    ("radiosity", ctypes.POINTER(ctypes.c_double)),
    ("number_iterations", ctypes.POINTER(ctypes.c_int32)),
    ("convergence_indoor", ctypes.POINTER(ctypes.c_uint8)),
    ("convergence_outdoor", ctypes.POINTER(ctypes.c_uint8)),
  ]


_lib = None
_LIB_ERROR = None
if _DLL_PATH.exists():
  try:
    _lib = ctypes.CDLL(str(_DLL_PATH))
    _lib.hipatia_thermal_run.argtypes = [
      ctypes.POINTER(ThermalInputsPlanar),
      ctypes.POINTER(ThermalOutputsPlanar),
    ]
    _lib.hipatia_thermal_run.restype = ctypes.c_int
    if hasattr(_lib, "hipatia_mpi_finalize"):
      _lib.hipatia_mpi_finalize.argtypes = []
      _lib.hipatia_mpi_finalize.restype = None
      atexit.register(_lib.hipatia_mpi_finalize)
  except Exception as exc:
    _lib = None
    _LIB_ERROR = repr(exc)


def _c_ptr_double(arr: np.ndarray):
  return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _c_ptr_int32(arr: np.ndarray):
  return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _c_ptr_uint8(arr: np.ndarray):
  return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def run_thermal_model(data: ThermalInput) -> ThermalOutput:
  """Run the thermal implementation while preserving the practice contract."""
  if _lib is None:
    from modules.hipatia_thermal.hipatia_thermal import run_hipatia_thermal
    return run_hipatia_thermal(data)

  arrays = data.arrays
  N = len(arrays['emissivity'])
  T = len(arrays['outdoor_air_temperature'])
  num_roots = int(arrays['number_roots_maximum'].item())
  num_coeff = int(arrays['number_coefficients_ctf'].item())

  coeff_a = np.ascontiguousarray(arrays['coefficient_a_ctf_flip'], dtype=np.float64)
  coeff_b = np.ascontiguousarray(arrays['coefficient_b_ctf_flip'], dtype=np.float64)
  coeff_c = np.ascontiguousarray(arrays['coefficient_c_ctf_flip'], dtype=np.float64)
  coeff_d = np.ascontiguousarray(arrays['coefficient_d_ctf_flip'], dtype=np.float64)

  coeff_a0 = np.ascontiguousarray(arrays['coefficient_a0'], dtype=np.float64)
  coeff_b0 = np.ascontiguousarray(arrays['coefficient_b0'], dtype=np.float64)
  coeff_c0 = np.ascontiguousarray(arrays['coefficient_c0'], dtype=np.float64)
  emissivity = np.ascontiguousarray(arrays['emissivity'], dtype=np.float64)

  vf_matrix = np.ascontiguousarray(arrays['view_factor_matrix'], dtype=np.float64)

  solar_global = np.ascontiguousarray(arrays['solar_global_irradiance'], dtype=np.float64)
  sky_irr = np.ascontiguousarray(arrays['sky_irradiance_eps'], dtype=np.float64)
  ground_irr = np.ascontiguousarray(arrays['ground_irradiance_eps'], dtype=np.float64)

  outdoor_temp = np.ascontiguousarray(arrays['outdoor_air_temperature'], dtype=np.float64)
  indoor_temp = np.ascontiguousarray(arrays['indoor_air_temperature'], dtype=np.float64)

  hc_i = float(arrays['indoor_convective_coefficient'].item())
  hc_o = float(arrays['outdoor_convective_coefficient'].item())

  in_planar = ThermalInputsPlanar(
    number_cells=N,
    number_steps=T,
    number_roots=num_roots,
    number_coeff=num_coeff,
    coeff_a_ctf_flip=_c_ptr_double(coeff_a),
    coeff_b_ctf_flip=_c_ptr_double(coeff_b),
    coeff_c_ctf_flip=_c_ptr_double(coeff_c),
    coeff_d_ctf_flip=_c_ptr_double(coeff_d),
    coeff_a0=_c_ptr_double(coeff_a0),
    coeff_b0=_c_ptr_double(coeff_b0),
    coeff_c0=_c_ptr_double(coeff_c0),
    emissivity=_c_ptr_double(emissivity),
    view_factor_matrix=_c_ptr_double(vf_matrix),
    solar_global_irradiance=_c_ptr_double(solar_global),
    sky_irradiance_eps=_c_ptr_double(sky_irr),
    ground_irradiance_eps=_c_ptr_double(ground_irr),
    outdoor_air_temperature=_c_ptr_double(outdoor_temp),
    indoor_air_temperature=_c_ptr_double(indoor_temp),
    indoor_convective_coeff=hc_i,
    outdoor_convective_coeff=hc_o,
  )

  temperature_indoor = np.zeros((T, N), dtype=np.float64)
  temperature_outdoor = np.zeros((T, N), dtype=np.float64)
  heat_flux_indoor = np.zeros((T, N), dtype=np.float64)
  heat_flux_outdoor = np.zeros((T, N), dtype=np.float64)
  radiant_heat_flux = np.zeros((T, N), dtype=np.float64)
  long_radiant_heat_flux = np.zeros((T, N), dtype=np.float64)
  radiosity = np.zeros((T, N), dtype=np.float64)
  number_iterations = np.zeros(T, dtype=np.int32)
  conv_in_u8 = np.zeros(T, dtype=np.uint8)
  conv_out_u8 = np.zeros(T, dtype=np.uint8)

  out_planar = ThermalOutputsPlanar(
    temperature_indoor=_c_ptr_double(temperature_indoor),
    temperature_outdoor=_c_ptr_double(temperature_outdoor),
    heat_flux_indoor=_c_ptr_double(heat_flux_indoor),
    heat_flux_outdoor=_c_ptr_double(heat_flux_outdoor),
    radiant_heat_flux=_c_ptr_double(radiant_heat_flux),
    long_radiant_heat_flux=_c_ptr_double(long_radiant_heat_flux),
    radiosity=_c_ptr_double(radiosity),
    number_iterations=_c_ptr_int32(number_iterations),
    convergence_indoor=_c_ptr_uint8(conv_in_u8),
    convergence_outdoor=_c_ptr_uint8(conv_out_u8),
  )

  ret = _lib.hipatia_thermal_run(ctypes.byref(in_planar), ctypes.byref(out_planar))
  if ret != 0:
    raise RuntimeError(f"hipatia_thermal_run fallo con codigo {ret}")

  outputs = {
    'surface_temperature_indoor': temperature_indoor,
    'surface_temperature_outdoor': temperature_outdoor,
    'surface_heat_flux_indoor': heat_flux_indoor,
    'surface_heat_flux_outdoor': heat_flux_outdoor,
    'surface_radiant_heat_flux': radiant_heat_flux,
    'surface_long_radiant_heat_flux': long_radiant_heat_flux,
    'surface_radiosity': radiosity,
    'number_iterations': number_iterations,
    'convergence_indoor': conv_in_u8.astype(bool),
    'convergence_outdoor': conv_out_u8.astype(bool),
  }
  return ThermalOutput(arrays=outputs)


__all__ = ['run_thermal_model']
