"""Editable boundary of the geometric model.

The supplied version calls the original Python implementation.  Students may
replace the body with a C/C++ bridge, but must preserve the public function and
return a District containing the calculated geometric state.
"""

from __future__ import annotations

from modules.hipatia_view.hipatia_view import run_hipatia_view
from practice.infrastructure.contracts import GeometryConfiguration, GeometryOutput


def run_geometry_model(district, config: GeometryConfiguration) -> GeometryOutput:
  """Compute the geometry state consumed by the radiation model.

  Parameters
  ----------
  district:
    Object built by the fixed infrastructure from the official capture. It
    already contains buildings, surfaces, cells and weather data, but no
    Hipatia View results.
  config:
    Read-only execution parameters. The model does not need to read a
    configuration file again.

  When replacing Python with C/C++, ``district`` may be serialized in any
  suitable format. The function must return a ``GeometryOutput`` whose
  ``district`` exposes the geometry state required by radiation and validation.

  The most relevant data before the model call are:

  - the flat ``district.urban_surfaces`` list and its cells;
  - vertices, triangles, normals and centroids for each cell;
  - reflectivity/transmissivity and vegetation flags;
  - scalar parameters stored in ``config``.

  Afterwards, ``patches_data``, the three per-cell geometry arrays and
  ``urban_surfaces_view_factors`` must be rebuilt. See ``District`` and
  ``Surface`` comments for shapes and conventions.
  """
  # Reference implementation. This call may be replaced by data export, native
  # C/C++ execution and state import.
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
  # Python mutates the object in place, so the same object is returned. A native
  # implementation may instead return a newly reconstructed District.
  return GeometryOutput(district=district)


__all__ = ['run_geometry_model']

