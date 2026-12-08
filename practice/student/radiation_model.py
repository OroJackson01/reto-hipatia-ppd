"""Editable boundary of the short-wave radiation model."""

from __future__ import annotations

from modules.hipatia_rad.hipatia_rad import run_hipatia_rad
from practice.infrastructure.contracts import RadiationConfiguration, RadiationOutput


def run_radiation_model(district, config: RadiationConfiguration) -> RadiationOutput:
  """Compute short-wave radiation over the geometry-ready District.

  ``district`` must be the geometry model output: this calculation consumes its
  view factors, patches, visibility and transmissivity data. The returned
  District must expose irradiances and the energy balance to the validator.

  The current body is the reference Python implementation. It may be replaced
  by a C/C++ bridge without changing the signature or return type.

  For the port, the main inputs can be treated as contiguous matrices: normals
  ``(n_cells, 3)``, transmissivity ``(n_cells, n_patches)``, view factors
  ``(n_cells, n_cells + 2)`` and weather series ``(n_timesteps,)``. Each output
  component has shape ``(n_cells, n_timesteps)`` and must be copied back to
  ``cell.<component>_irradiance['hour']``.
  """
  # Hipatia Rad mutates District cells in place, adding beam, diffuse, reflected
  # and global irradiance, as well as the district energy balance.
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


__all__ = ['run_radiation_model']

