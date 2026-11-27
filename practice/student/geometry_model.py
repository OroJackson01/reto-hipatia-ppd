"""Editable boundary of the geometric model."""

from __future__ import annotations

from modules.hipatia_view.hipatia_view import run_hipatia_view
from practice.infrastructure.contracts import GeometryConfiguration, GeometryOutput


def run_geometry_model(district, config: GeometryConfiguration) -> GeometryOutput:
  """Compute the geometry state consumed by the radiation model."""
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


__all__ = ['run_geometry_model']
