"""Stable contracts between the fixed harness and the student implementation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GeometryConfiguration:
  resolution: str
  max_distance: float
  dist_tol: float
  vf_limit: float
  save_outputs: bool
  output_path: Path
  verbose: bool


@dataclass(frozen=True)
class RadiationConfiguration:
  beam_rad_mode: str
  sky_model: str
  min_solar_elevation: float
  save_outputs: bool
  output_path: Path
  verbose: bool


@dataclass(frozen=True)
class GeometryRadiationInput:
  """District plus the parameters required by the two dependent models."""

  district: Any
  geometry: GeometryConfiguration
  radiation: RadiationConfiguration


@dataclass(frozen=True)
class ThermalInput:
  """Preprocessed arrays consumed by the independent thermal model."""

  arrays: dict[str, Any]
  metadata: dict[str, Any]


@dataclass(frozen=True)
class PracticeInputs:
  geometry_radiation: GeometryRadiationInput
  thermal: ThermalInput


@dataclass(frozen=True)
class GeometryOutput:
  district: Any


@dataclass(frozen=True)
class RadiationOutput:
  district: Any


@dataclass(frozen=True)
class ThermalOutput:
  arrays: dict[str, Any]


@dataclass(frozen=True)
class ExecutionResults:
  geometry: GeometryOutput
  radiation: RadiationOutput
  thermal: ThermalOutput


@dataclass(frozen=True)
class ValidationCheck:
  name: str
  passed: bool
  details: str
  maximum_absolute_error: float | None = None


@dataclass(frozen=True)
class ValidationReport:
  checks: tuple[ValidationCheck, ...]

  @property
  def passed(self) -> bool:
    return bool(self.checks) and all(check.passed for check in self.checks)


@dataclass(frozen=True)
class PracticeRun:
  results: ExecutionResults
  validation: ValidationReport

