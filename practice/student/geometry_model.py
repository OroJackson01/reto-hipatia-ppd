"""Editable boundary of the geometric model (con ray_tracing paralelo en C++/OpenMP)."""

from __future__ import annotations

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

from central_data_model.urban_radiation.view_factors import ViewFactors
from exports_and_plots import view_outputs
from modules.hipatia_view.calculate_view_factors import calculate_view_factors
from modules.hipatia_view.calculate_weights_sky_patches import calculate_weights_sky_patches
from modules.hipatia_view.create_patches import create_patches
from modules.hipatia_view.hipatia_view import run_hipatia_view
from modules.hipatia_view.obstacles_precalculation import obstacles_precalculation
from modules.hipatia_view.prepare_cells import prepare_cells
from practice.infrastructure.contracts import GeometryConfiguration, GeometryOutput


class ViewRayTracingInputs(ctypes.Structure):
  _fields_ = [
    ("n_cells", ctypes.c_int32),
    ("n_patches", ctypes.c_int32),
    ("n_surfaces", ctypes.c_int32),
    ("n_bands", ctypes.c_int32),
    ("n_tri_max", ctypes.c_int32),
    ("a_all", ctypes.POINTER(ctypes.c_double)),
    ("patch_order", ctypes.POINTER(ctypes.c_int32)),
    ("band_start", ctypes.POINTER(ctypes.c_int32)),
    ("band_end", ctypes.POINTER(ctypes.c_int32)),
    ("band_elevation", ctypes.POINTER(ctypes.c_double)),
    ("band_key", ctypes.POINTER(ctypes.c_double)),
    ("cell_surface", ctypes.POINTER(ctypes.c_int32)),
    ("surface_normals", ctypes.POINTER(ctypes.c_double)),
    ("plane_offset", ctypes.POINTER(ctypes.c_double)),
    ("cell_tau", ctypes.POINTER(ctypes.c_double)),
    ("cell_origins", ctypes.POINTER(ctypes.c_double)),
    ("shared_wall_cells", ctypes.POINTER(ctypes.c_uint8)),
    ("contact_cell", ctypes.POINTER(ctypes.c_int32)),
    ("is_front", ctypes.POINTER(ctypes.c_uint8)),
    ("tri_vertex", ctypes.POINTER(ctypes.c_double)),
    ("tri_edge_u", ctypes.POINTER(ctypes.c_double)),
    ("tri_edge_v", ctypes.POINTER(ctypes.c_double)),
    ("tri_uu", ctypes.POINTER(ctypes.c_double)),
    ("tri_uv", ctypes.POINTER(ctypes.c_double)),
    ("tri_vv", ctypes.POINTER(ctypes.c_double)),
    ("tri_denominator", ctypes.POINTER(ctypes.c_double)),
    ("tri_valid", ctypes.POINTER(ctypes.c_uint8)),
    ("cand_offsets", ctypes.POINTER(ctypes.c_int32)),
    ("cand_cells", ctypes.POINTER(ctypes.c_int32)),
    ("cand_min_inc", ctypes.POINTER(ctypes.c_double)),
    ("cand_max_inc", ctypes.POINTER(ctypes.c_double)),
    ("cand_az_min", ctypes.POINTER(ctypes.c_double)),
    ("cand_az_max", ctypes.POINTER(ctypes.c_double)),
    ("cand_az_wrap", ctypes.POINTER(ctypes.c_uint8)),
  ]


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
if _IMPL not in ("0_Secuencial_Python", "1_Secuencial_Cpp") and _DLL_PATH.exists():
  try:
    _lib = ctypes.CDLL(str(_DLL_PATH))
    if hasattr(_lib, "hipatia_view_ray_tracing_run"):
      _lib.hipatia_view_ray_tracing_run.argtypes = [
        ctypes.POINTER(ViewRayTracingInputs),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
      ]
      _lib.hipatia_view_ray_tracing_run.restype = ctypes.c_int
      if hasattr(_lib, "hipatia_view_factors_run"):
        _lib.hipatia_view_factors_run.argtypes = [
          ctypes.c_int32,
          ctypes.c_int32,
          ctypes.POINTER(ctypes.c_double),
          ctypes.POINTER(ctypes.c_double),
          ctypes.POINTER(ctypes.c_double),
          ctypes.POINTER(ctypes.c_int32),
          ctypes.POINTER(ctypes.c_float),
        ]
        _lib.hipatia_view_factors_run.restype = ctypes.c_int
    else:
      _lib = None
  except Exception as exc:
    _lib = None
    _LIB_ERROR = repr(exc)


def _ray_tracing_native(district, cells, cell_surface, candidates, shared_wall_cells, contact_cell):
  urban_surfaces = district.urban_surfaces
  a_all = np.ascontiguousarray(district.patches_data["a_all"], dtype=np.float64)
  patch_data = district.patches_data["patch_data"]
  n_patches = len(a_all)
  n_cells = len(cells)
  n_surfaces = len(urban_surfaces)

  surface_normals = np.ascontiguousarray([s.normal for s in urban_surfaces], dtype=np.float64)
  surface_centroids = np.asarray([s.centroid for s in urban_surfaces], dtype=np.float64)
  plane_offset = np.ascontiguousarray(np.einsum("kl,kl->k", surface_centroids, surface_normals), dtype=np.float64)
  cell_tau = np.ascontiguousarray([c.short_wave_transmissivity for c in cells], dtype=np.float64)
  cell_origins = np.ascontiguousarray([c.perimeter_polygon.center_of_gravity for c in cells], dtype=np.float64)
  cell_surface_arr = np.ascontiguousarray(cell_surface, dtype=np.int32)
  shared_wall_arr = np.ascontiguousarray(shared_wall_cells, dtype=np.uint8)
  contact_arr = np.ascontiguousarray(contact_cell, dtype=np.int32)

  patch_azimuth = patch_data[:, 1]
  patch_elevation = patch_data[:, 2]
  patch_order = np.ascontiguousarray(np.lexsort((patch_azimuth, patch_elevation)), dtype=np.int32)
  sorted_elevation = patch_elevation[patch_order]
  band_start = np.ascontiguousarray(np.flatnonzero(np.r_[True, np.diff(sorted_elevation) != 0]), dtype=np.int32)
  band_end = np.ascontiguousarray(np.r_[band_start[1:], n_patches], dtype=np.int32)
  band_elevation = np.ascontiguousarray(sorted_elevation[band_start], dtype=np.float64)
  band_key = np.ascontiguousarray(
    np.repeat(np.arange(len(band_start)), band_end - band_start) * 10.0 + patch_azimuth[patch_order],
    dtype=np.float64,
  )

  cell_triangles = [
    np.array([t.coordinates for t in cell.perimeter_polygon.triangles], dtype=np.float64).reshape(-1, 3, 3)
    for cell in cells
  ]
  n_tri_max = max(len(t) for t in cell_triangles)
  tri_vertex = np.zeros((n_cells, n_tri_max, 3), dtype=np.float64)
  tri_edge_u = np.zeros((n_cells, n_tri_max, 3), dtype=np.float64)
  tri_edge_v = np.zeros((n_cells, n_tri_max, 3), dtype=np.float64)
  tri_valid = np.zeros((n_cells, n_tri_max), dtype=np.uint8)
  for k, triangles in enumerate(cell_triangles):
    nt = len(triangles)
    tri_vertex[k, :nt] = triangles[:, 0]
    tri_edge_u[k, :nt] = triangles[:, 1] - triangles[:, 0]
    tri_edge_v[k, :nt] = triangles[:, 2] - triangles[:, 0]
    tri_valid[k, :nt] = 1
  tri_uu = np.ascontiguousarray(np.einsum("ktl,ktl->kt", tri_edge_u, tri_edge_u), dtype=np.float64)
  tri_uv = np.ascontiguousarray(np.einsum("ktl,ktl->kt", tri_edge_u, tri_edge_v), dtype=np.float64)
  tri_vv = np.ascontiguousarray(np.einsum("ktl,ktl->kt", tri_edge_v, tri_edge_v), dtype=np.float64)
  tri_denominator = np.ascontiguousarray(tri_uu * tri_vv - tri_uv * tri_uv, dtype=np.float64)
  tri_valid &= (np.abs(tri_denominator) >= 1e-10).astype(np.uint8)
  tri_denominator[tri_valid == 0] = 1.0

  cand_counts = np.array([len(cc.cells) for cc in candidates], dtype=np.int32)
  cand_offsets = np.zeros(n_cells + 1, dtype=np.int32)
  np.cumsum(cand_counts, out=cand_offsets[1:])
  total_cands = int(cand_offsets[-1])
  if total_cands > 0:
    cand_cells = np.ascontiguousarray(np.concatenate([cc.cells for cc in candidates]), dtype=np.int32)
    cand_min_inc = np.ascontiguousarray(np.concatenate([cc.min_inc for cc in candidates]), dtype=np.float64)
    cand_max_inc = np.ascontiguousarray(np.concatenate([cc.max_inc for cc in candidates]), dtype=np.float64)
    cand_az_min = np.ascontiguousarray(np.concatenate([cc.az_min for cc in candidates]), dtype=np.float64)
    cand_az_max = np.ascontiguousarray(np.concatenate([cc.az_max for cc in candidates]), dtype=np.float64)
    cand_az_wrap = np.ascontiguousarray(np.concatenate([cc.az_wrap for cc in candidates]), dtype=np.uint8)
  else:
    cand_cells = np.zeros(1, dtype=np.int32)
    cand_min_inc = np.zeros(1, dtype=np.float64)
    cand_max_inc = np.zeros(1, dtype=np.float64)
    cand_az_min = np.zeros(1, dtype=np.float64)
    cand_az_max = np.zeros(1, dtype=np.float64)
    cand_az_wrap = np.zeros(1, dtype=np.uint8)

  is_front = np.ascontiguousarray(
    np.vstack([c.viewed_surfaces != "self" for c in cells]), dtype=np.uint8
  )
  out_labels = np.full((n_cells, n_patches), -1, dtype=np.int32)
  # Inicializar objetivos iniciales para view_factors (-1=self/none, n_cells=sink, n_cells+1=sky)
  for idx, cell in enumerate(cells):
    vs = cell.viewed_surfaces
    out_labels[idx, vs == "sink"] = n_cells
    out_labels[idx, vs == "sky"] = n_cells + 1
  out_tau = np.ascontiguousarray(
    np.vstack([c.transmissivity_patches for c in cells]), dtype=np.float64
  )

  inp = ViewRayTracingInputs(
    n_cells=n_cells,
    n_patches=n_patches,
    n_surfaces=n_surfaces,
    n_bands=len(band_elevation),
    n_tri_max=n_tri_max,
    a_all=a_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    patch_order=patch_order.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    band_start=band_start.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    band_end=band_end.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    band_elevation=band_elevation.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    band_key=band_key.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_surface=cell_surface_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    surface_normals=surface_normals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    plane_offset=plane_offset.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_tau=cell_tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_origins=cell_origins.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    shared_wall_cells=shared_wall_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    contact_cell=contact_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    is_front=is_front.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    tri_vertex=tri_vertex.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_edge_u=tri_edge_u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_edge_v=tri_edge_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_uu=tri_uu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_uv=tri_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_vv=tri_vv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_denominator=tri_denominator.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    tri_valid=tri_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    cand_offsets=cand_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    cand_cells=cand_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    cand_min_inc=cand_min_inc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cand_max_inc=cand_max_inc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cand_az_min=cand_az_min.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cand_az_max=cand_az_max.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cand_az_wrap=cand_az_wrap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
  )

  rc = _lib.hipatia_view_ray_tracing_run(
    ctypes.byref(inp),
    out_labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    out_tau.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
  )
  if rc != 0:
    raise RuntimeError(f"hipatia_view_ray_tracing_run failed with code {rc}")

  for idx, cell in enumerate(cells):
    cell.transmissivity_patches[:] = out_tau[idx]
    if shared_wall_cells[idx]:
      cell.is_shared_wall = True
      cell.viewed_surfaces[:] = None
    else:
      row_lbl = out_labels[idx]
      mask = (row_lbl >= 0) & (row_lbl < n_cells)
      if np.any(mask):
        cell.viewed_surfaces[mask] = row_lbl[mask].astype(object)

  return a_all, out_labels


def _calculate_view_factors_native(district, cells, a_all, vf_targets):
  n_cells = len(cells)
  n_patches = len(a_all)
  patch_area_fraction = np.ascontiguousarray(district.patches_data["patch_data"][:, 3], dtype=np.float64)
  cell_normals = np.ascontiguousarray([c.perimeter_polygon.normal for c in cells], dtype=np.float64)
  view_factors = np.zeros((n_cells, n_cells + 2), dtype=np.float32)

  rc = _lib.hipatia_view_factors_run(
    n_cells,
    n_patches,
    a_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    patch_area_fraction.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    cell_normals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    vf_targets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    view_factors.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
  )
  if rc != 0:
    raise RuntimeError(f"hipatia_view_factors_run failed with code {rc}")

  surface_index = {str(cell.id): idx for idx, cell in enumerate(cells)}
  surface_index["Sink"] = n_cells
  surface_index["Sky"] = n_cells + 1
  district.urban_surfaces_view_factors = ViewFactors(surface_index, view_factors)


def run_geometry_model(district, config: GeometryConfiguration) -> GeometryOutput:
  """Compute the geometry state consumed by the radiation model."""
  if _lib is None:
    run_hipatia_view(
      district,
      config.resolution,
      config.max_distance,
      config.dist_tol,
      config.vf_limit,
      config.save_outputs,
      config.output_path,
      config.verbose,
    )
    return GeometryOutput(district=district)

  create_patches(district, config.resolution)
  cells, cell_surface = prepare_cells(district)
  candidates, shared_wall_cells, contact_cell = obstacles_precalculation(
    district, cells, cell_surface, config.max_distance, config.dist_tol, config.vf_limit, config.verbose
  )
  a_all, vf_targets = _ray_tracing_native(district, cells, cell_surface, candidates, shared_wall_cells, contact_cell)
  del candidates
  calculate_weights_sky_patches(district, cells)
  if hasattr(_lib, "hipatia_view_factors_run"):
    _calculate_view_factors_native(district, cells, a_all, vf_targets)
  else:
    calculate_view_factors(district, cells)
  if config.save_outputs:
    view_outputs.save_view_outputs(district, config.output_path)
  return GeometryOutput(district=district)


__all__ = ['run_geometry_model']
