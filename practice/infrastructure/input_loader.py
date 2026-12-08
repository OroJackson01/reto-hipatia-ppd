"""Load the official captures and construct the inputs given to students."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from central_data_model.building_demand.surface import Surface
from helpers.attributes.polygon import Polygon
from practice.infrastructure.contracts import (
  GeometryConfiguration,
  GeometryRadiationInput,
  PracticeInputs,
  RadiationConfiguration,
  ThermalInput,
)
from practice.infrastructure.data_io import (
  load_coupling_inputs,
  load_district_snapshot,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPACT_DATA_ROOT = PROJECT_ROOT / 'data'
DEFAULT_VIEW_STATE = COMPACT_DATA_ROOT / 'geometry' / 'district.before_view.zip'
DEFAULT_THERMAL_ROOT = COMPACT_DATA_ROOT / 'thermal'

PROBLEM_SIZES = {
  'base': {'cell_factor': 1, 'resolution': 'high', 'thermal_factor': 1},
  'medium': {'cell_factor': 2, 'resolution': 'super-high', 'thermal_factor': 5},
  'large': {'cell_factor': 4, 'resolution': 'ultra', 'thermal_factor': 20},
  'xlarge': {'cell_factor': 8, 'resolution': 'extreme', 'thermal_factor': 50},
}


def _split_triangle_longest_edge(tri_coords):
  v0, v1, v2 = [np.asarray(p, dtype=float) for p in tri_coords]
  d01 = np.linalg.norm(v1 - v0)
  d12 = np.linalg.norm(v2 - v1)
  d20 = np.linalg.norm(v0 - v2)
  if d01 >= d12 and d01 >= d20:
    m = 0.5 * (v0 + v1)
    return [[v0, m, v2], [m, v1, v2]]
  if d12 >= d01 and d12 >= d20:
    m = 0.5 * (v1 + v2)
    return [[v0, v1, m], [v0, m, v2]]
  m = 0.5 * (v2 + v0)
  return [[v0, v1, m], [m, v1, v2]]


def _make_triangle_poly(coords, normal):
  pts = [np.asarray(p, dtype=float) for p in coords]
  p = Polygon(pts)
  p._normal = normal.copy()
  p._triangles = [p]
  a_b = pts[1] - pts[0]
  a_c = pts[2] - pts[0]
  p._area = float(np.linalg.norm(np.cross(a_b, a_c)) / 2.0)
  p._vertices = np.asarray(pts, dtype=float)
  p._center_of_gravity = list(np.mean(p._vertices, axis=0))
  return p


def _make_subcell(template_cell, tris_coords, normal, new_id):
  if len(tris_coords) == 1:
    p = _make_triangle_poly(tris_coords[0], normal)
  else:
    sub_tris = [_make_triangle_poly(tc, normal) for tc in tris_coords]
    all_pts = np.vstack(tris_coords)
    _, uniq_idx = np.unique(np.round(all_pts, 8), axis=0, return_index=True)
    uniq_pts = all_pts[np.sort(uniq_idx)]
    center = np.mean(uniq_pts, axis=0)
    u = uniq_pts[0] - center
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(normal, u)
    angles = np.arctan2((uniq_pts - center) @ v, (uniq_pts - center) @ u)
    ordered_pts = [uniq_pts[i] for i in np.argsort(angles)]
    p = Polygon(ordered_pts)
    p._normal = normal.copy()
    p._triangles = sub_tris
    p._area = float(sum(t._area for t in sub_tris))
    tot_a = max(p._area, 1e-12)
    p._center_of_gravity = list(
      sum(t._area * np.asarray(t._center_of_gravity) for t in sub_tris) / tot_a
    )
    p._vertices = np.asarray(ordered_pts, dtype=float)
  sc = Surface(p, p, surface_type=template_cell.type)
  sc.id = new_id
  sc.short_wave_reflectivity = template_cell.short_wave_reflectivity
  sc.short_wave_transmissivity = template_cell.short_wave_transmissivity
  sc.long_wave_emissivity = template_cell.long_wave_emissivity
  sc._azimuth = template_cell._azimuth
  sc._zenith_angle = template_cell._zenith_angle
  return sc


def _subdivide_district_cells(district, factor: int) -> None:
  """Subdivide every urban cell into ``factor`` coplanar sub-cells in place."""
  if factor <= 1:
    return
  for surface in district.urban_surfaces:
    new_cells = []
    for cell in surface.cells:
      normal = np.asarray(cell.perimeter_polygon.normal, dtype=float)
      orig_tris = [
        [np.asarray(pt, dtype=float) for pt in t.coordinates]
        for t in cell.perimeter_polygon.triangles
      ]
      mid = len(orig_tris) // 2
      groups = [orig_tris[:mid], orig_tris[mid:]]
      cur_factor = 2
      while cur_factor < factor:
        next_groups = []
        for g in groups:
          if len(g) >= 2:
            m = len(g) // 2
            next_groups.extend([g[:m], g[m:]])
          else:
            t1, t2 = _split_triangle_longest_edge(g[0])
            next_groups.extend([[t1], [t2]])
        groups = next_groups
        cur_factor *= 2
      for idx, g in enumerate(groups):
        new_cells.append(_make_subcell(cell, g, normal, f'{cell.id}_s{idx}'))
    surface.cells = new_cells


def _scale_thermal_inputs(arrays: dict, metadata: dict, factor: int):
  """Replicate the 61-cell thermal system into ``factor`` coupled blocks."""
  if factor <= 1:
    return arrays, metadata
  scaled = {}
  for k, v in arrays.items():
    if k in ('emissivity', 'coefficient_a0', 'coefficient_b0', 'coefficient_c0'):
      scaled[k] = np.tile(v, factor)
    elif k.endswith('_ctf_flip'):
      scaled[k] = np.tile(v, (1, factor))
    elif k in ('solar_global_irradiance', 'sky_irradiance_eps', 'ground_irradiance_eps'):
      scaled[k] = np.tile(v, (1, factor))
    elif k == 'view_factor_matrix':
      scaled[k] = np.kron(np.eye(factor, dtype=v.dtype), v)
    else:
      scaled[k] = v.copy() if hasattr(v, 'copy') else v
  scaled_meta = dict(metadata)
  if 'cell_ids' in scaled_meta:
    base_ids = list(scaled_meta['cell_ids'])
    scaled_meta['cell_ids'] = [
      f'{cid}_b{b}' for b in range(factor) for cid in base_ids
    ]
  scaled_meta['thermal_factor'] = factor
  return scaled, scaled_meta

# During development inside Hipatia, keep accepting the original capture tree.
# The folder delivered to students always uses the compact paths above.
if not DEFAULT_VIEW_STATE.exists():
  DEFAULT_VIEW_STATE = (
    PROJECT_ROOT / 'test' / 'outputs' / 'recorded_states'
    / 'hipatia_view.before.hipatia-state.zip'
  )
if not DEFAULT_THERMAL_ROOT.exists():
  DEFAULT_THERMAL_ROOT = (
    PROJECT_ROOT / 'test' / 'outputs' / 'recorded_coupling_solver'
  )


def load_practice_inputs(
    *,
    view_state: Path = DEFAULT_VIEW_STATE,
    thermal_root: Path = DEFAULT_THERMAL_ROOT,
    sky_model: str = 'isotropic',
    problem_size: str = 'base',
    runtime_output: Path | None = None,
) -> PracticeInputs:
  """Rebuild both inputs immediately before model execution.

  This function belongs to the fixed infrastructure. Students receive in-memory
  objects and do not need to know capture paths or alter their format. Mapping
  these objects to a C/C++ representation is part of their solution.
  """
  if sky_model not in ('isotropic', 'anisotropic'):
    raise ValueError("sky_model must be 'isotropic' or 'anisotropic'.")
  if problem_size not in PROBLEM_SIZES:
    raise ValueError(f"problem_size must be one of {tuple(PROBLEM_SIZES)}.")
  size_spec = PROBLEM_SIZES[problem_size]

  runtime_output = Path(runtime_output or PROJECT_ROOT / 'practice' / 'outputs').resolve()
  runtime_output.mkdir(parents=True, exist_ok=True)

  # The distribution contains District directly. The legacy pipeline capture is
  # also accepted when developing this harness inside the original Hipatia tree.
  view_state = Path(view_state)
  if view_state.name == 'district.before_view.zip':
    district = load_district_snapshot(view_state, verify=True)
    # Official parameters associated with the validation capture.
    resolution = size_spec['resolution']
    max_distance = 35
    dist_tol = 0.2
    vf_limit = 0
    beam_rad_mode = 'angular'
    min_solar_elevation = 5
    verbose = True
  else:
    # Local import: these modules are not part of the student distribution.
    from record.capture_states import load_pipeline_state
    pipeline = load_pipeline_state(view_state, output_path=runtime_output, verify=True)
    district = pipeline._district
    resolution = size_spec['resolution'] if problem_size != 'base' else pipeline._resolution
    max_distance = pipeline._max_distance
    dist_tol = pipeline._dist_tol
    vf_limit = pipeline._vf_limit
    beam_rad_mode = pipeline._beam_rad_mode
    min_solar_elevation = pipeline._min_solar_elevation
    verbose = pipeline._verbose

  if size_spec['cell_factor'] > 1:
    _subdivide_district_cells(district, size_spec['cell_factor'])

  # Convert configuration into small, explicit contracts so the models do not
  # depend on the full ViewRadPipeline object.
  geometry_config = GeometryConfiguration(
    resolution=resolution,
    max_distance=max_distance,
    dist_tol=dist_tol,
    vf_limit=vf_limit,
    # The validator works in memory; disabling CSV output avoids measuring I/O
    # as though it were part of either mathematical model.
    save_outputs=False,
    output_path=runtime_output / 'hipatia_view',
    verbose=verbose,
  )
  # The public option selects both branches. Rad calls its anisotropic
  # short-wave implementation 'anisotropic-perez'; Thermal uses 'anisotropic'.
  radiation_sky_model = {
    'isotropic': 'isotropic',
    'anisotropic': 'anisotropic-perez',
  }[sky_model]
  radiation_config = RadiationConfiguration(
    beam_rad_mode=beam_rad_mode,
    sky_model=radiation_sky_model,
    min_solar_elevation=min_solar_elevation,
    save_outputs=False,
    output_path=runtime_output / 'hipatia_rad',
    verbose=verbose,
  )

  # Thermal input is already prepared and independent of the geometry-radiation
  # District. This independence allows both branches to execute concurrently.
  thermal_arrays, thermal_metadata = load_coupling_inputs(
    Path(thermal_root) / sky_model / 'input', verify=True)
  if size_spec['thermal_factor'] > 1:
    thermal_arrays, thermal_metadata = _scale_thermal_inputs(
      thermal_arrays, thermal_metadata, size_spec['thermal_factor']
    )
  return PracticeInputs(
    geometry_radiation=GeometryRadiationInput(
      district=district,
      geometry=geometry_config,
      radiation=radiation_config,
    ),
    thermal=ThermalInput(arrays=thermal_arrays, metadata=thermal_metadata),
  )


__all__ = ['PROBLEM_SIZES', 'load_practice_inputs']

