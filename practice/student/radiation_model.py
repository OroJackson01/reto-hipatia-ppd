"""Editable boundary of the short-wave radiation model (Fase 1: 1_Secuencial_Cpp)."""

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

from modules.hipatia_rad.beam_irradiance import calculate_beam_irradiance
from modules.hipatia_rad.diffuse_irradiance import (
  calculate_diffuse_irradiance_isotropic,
  calculate_diffuse_irradiance_anisotropic_perez,
)
from modules.hipatia_rad.global_irradiance import calculate_global_irradiance
from modules.hipatia_rad.annual_cell_shading_metrics import calculate_annual_cell_shading_metrics
from modules.hipatia_rad.energy_balance import calculate_energy_balance
from exports_and_plots.rad_outputs import save_global_irradiance_to_csv
from practice.infrastructure.contracts import RadiationConfiguration, RadiationOutput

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

_lib = None
_LIB_ERROR = None
if _DLL_PATH.exists():
  try:
    _lib = ctypes.CDLL(str(_DLL_PATH))
    _lib.hipatia_reflected_irradiance_run.argtypes = [
      ctypes.c_int32,
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_float),
      ctypes.POINTER(ctypes.c_float),
      ctypes.POINTER(ctypes.c_float),
      ctypes.POINTER(ctypes.c_float),
      ctypes.POINTER(ctypes.c_float),
    ]
    _lib.hipatia_reflected_irradiance_run.restype = ctypes.c_int
    if hasattr(_lib, "hipatia_mpi_finalize"):
      _lib.hipatia_mpi_finalize.argtypes = []
      _lib.hipatia_mpi_finalize.restype = None
      atexit.register(_lib.hipatia_mpi_finalize)
  except Exception as exc:
    _lib = None
    _LIB_ERROR = repr(exc)


def _calculate_reflected_irradiance_native(district):
  """Fast native calculation of multiple reflections with single O(N^3) precalculation."""
  view_factors_obj = district.urban_surfaces_view_factors
  view_factors = view_factors_obj.values
  surface_index = view_factors_obj.surface_index

  direct_rows = []
  diffuse_rows = []
  reflectivities = []
  surface_ids = []
  all_cells = []

  for surface in district.urban_surfaces:
    for cell in surface.cells:
      direct_rows.append(cell.beam_irradiance['hour'])
      diffuse_rows.append(cell.diffuse_irradiance['hour'])
      reflectivities.append(cell.short_wave_reflectivity)
      surface_ids.append(cell.id)
      all_cells.append(cell)

  beam_irr = np.ascontiguousarray(direct_rows, dtype=np.float32)
  diff_irr = np.ascontiguousarray(diffuse_rows, dtype=np.float32)
  refl = np.ascontiguousarray(reflectivities, dtype=np.float32)
  N, T = beam_irr.shape

  surface_indices = np.array([surface_index[sid] for sid in surface_ids], dtype=np.int64)
  vf = np.ascontiguousarray(view_factors[np.ix_(surface_indices, surface_indices)], dtype=np.float32)

  reflected_out = np.empty((N, T), dtype=np.float32)

  ptr_refl = refl.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
  ptr_vf = vf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
  ptr_beam = beam_irr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
  ptr_diff = diff_irr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
  ptr_out = reflected_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

  ret = _lib.hipatia_reflected_irradiance_run(
    N, T, ptr_refl, ptr_vf, ptr_beam, ptr_diff, ptr_out
  )
  if ret != 0:
    raise RuntimeError(f"hipatia_reflected_irradiance_run fallo con codigo {ret}")

  for i, cell in enumerate(all_cells):
    cell.reflected_irradiance['hour'] = reflected_out[i]

  terrain_surface = next((s for s in district.urban_surfaces if getattr(s, 'type', None) == 'Terrain'), None)
  terrain_albedos = [float(cell.short_wave_reflectivity) for cell in terrain_surface.cells]
  terrain_reflectivity = float(np.mean(terrain_albedos))
  first_cell = terrain_surface.cells[0]
  terrain_ghi = (np.asarray(first_cell.unoccluded_beam_irradiance, dtype=np.float32)
                 + np.asarray(first_cell.unoccluded_diffuse_irradiance, dtype=np.float32))

  for surface in district.urban_surfaces:
    ground_view_factor = float(0.5 * (1.0 - np.cos(float(surface.normal_zenith_angle))))
    surface_unoccluded_reflected = terrain_reflectivity * terrain_ghi * ground_view_factor
    for cell in surface.cells:
      cell.unoccluded_reflected_irradiance = surface_unoccluded_reflected

  return reflected_out


def _update_energy_balance_float64(district, min_solar_elevation: float) -> None:
  """Recompute annual energy balance sums in float64 to avoid float32 accumulation drift."""
  cells = [cell for surface in district.urban_surfaces for cell in (surface.cells or [])]
  weather = district.boundaries_weather_data
  beam_horiz = np.asarray(weather['beam_horiz']).astype(np.float64)
  diffuse_horiz = np.asarray(weather['diffuse_horiz']).astype(np.float64)
  solar_elev = np.asarray(weather['solar_elev']).astype(np.float64)
  aperture_area = float(district.terrain.perimeter_surface.perimeter_area)

  e_sky = (beam_horiz + diffuse_horiz) * aperture_area
  mask = (solar_elev >= min_solar_elevation) & (e_sky > 0.0)

  vf_obj = district.urban_surfaces_view_factors
  cell_indices = vf_obj.surface_index
  vf_values = np.asarray(vf_obj.values)
  rows = [cell_indices[str(cell.id)] for cell in cells]
  f_sink = vf_values[rows, cell_indices['Sink']].astype(np.float64)
  f_sky = vf_values[rows, cell_indices['Sky']].astype(np.float64)

  areas = np.array([cell.perimeter_polygon.area for cell in cells], dtype=np.float64)
  reflectivities = np.array([cell.short_wave_reflectivity for cell in cells], dtype=np.float64)
  transmissivities = np.array([cell.short_wave_transmissivity for cell in cells], dtype=np.float64)

  w_abs = areas * (1.0 - reflectivities - transmissivities)
  w_sky = areas * reflectivities * f_sky
  w_sink = areas * reflectivities * f_sink
  w_trans = areas * transmissivities

  glob_sum = np.array(
    [np.sum(np.asarray(cell.global_irradiance['hour'])[mask].astype(np.float64)) for cell in cells],
    dtype=np.float64,
  )
  refl_sum = np.array(
    [np.sum(np.asarray(cell.reflected_irradiance['hour'])[mask].astype(np.float64)) for cell in cells],
    dtype=np.float64,
  )

  hour_to_seconds = 3600.0
  annual_input = float(np.sum(e_sky[mask], dtype=np.float64)) * hour_to_seconds
  energy_absorbed = float(np.dot(w_abs, glob_sum)) * hour_to_seconds
  energy_to_sky = float(np.dot(w_sky, glob_sum)) * hour_to_seconds
  energy_to_sink = float(np.dot(w_sink, glob_sum)) * hour_to_seconds
  uncomputed_energy = float(np.dot(w_trans, refl_sum)) * hour_to_seconds
  annual_model = energy_absorbed + energy_to_sky + energy_to_sink + uncomputed_energy

  district.energy_input = annual_input
  district.energy_absorbed = energy_absorbed
  district.energy_to_sky = energy_to_sky
  district.energy_to_sink = energy_to_sink
  district.uncomputed_energy = uncomputed_energy
  district.energy_balance = annual_model - annual_input


def run_radiation_model(district, config: RadiationConfiguration) -> RadiationOutput:
  """Compute short-wave radiation over the geometry-ready District."""
  if _lib is None:
    from modules.hipatia_rad.hipatia_rad import run_hipatia_rad
    run_hipatia_rad(
      district,
      config.beam_rad_mode,
      config.sky_model,
      config.min_solar_elevation,
      config.save_outputs,
      config.output_path,
      config.verbose,
    )
    return RadiationOutput(district=district)

  weather = district.boundaries_weather_data
  solar_az, solar_elev = weather['solar_az'], weather['solar_elev']
  beam_horiz, diffuse_horiz = weather['beam_horiz'], weather['diffuse_horiz']
  patches = district.patches_data['patch_data']

  calculate_beam_irradiance(
    config.beam_rad_mode, district, patches, solar_az, solar_elev, beam_horiz, config.min_solar_elevation
  )

  if config.sky_model == 'anisotropic-perez':
    calculate_diffuse_irradiance_anisotropic_perez(
      district, patches, diffuse_horiz, beam_horiz, solar_az, solar_elev, config.min_solar_elevation
    )
  else:
    calculate_diffuse_irradiance_isotropic(
      district, diffuse_horiz, solar_elev, config.min_solar_elevation
    )

  _calculate_reflected_irradiance_native(district)

  global_irradiance = calculate_global_irradiance(district)

  calculate_annual_cell_shading_metrics(district)

  calculate_energy_balance(district, config.min_solar_elevation, config.verbose)
  _update_energy_balance_float64(district, config.min_solar_elevation)

  if config.save_outputs:
    save_global_irradiance_to_csv(
      config.output_path, weather['hour_year'], district.urban_surfaces, global_irradiance
    )

  return RadiationOutput(district=district)


__all__ = ['run_radiation_model']
