"""Student-owned orchestration of the three models (ejecución por fases sin contención)."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from practice.infrastructure.contracts import ExecutionResults, PracticeInputs
from practice.student.geometry_model import run_geometry_model
from practice.student.radiation_model import run_radiation_model
from practice.student.thermal_model import run_thermal_model


def run_geometry_radiation_branch(data):
  """Run the dependent geometry -> radiation branch."""
  geometry = run_geometry_model(data.district, data.geometry)
  radiation = run_radiation_model(geometry.district, data.radiation)
  return geometry, radiation


def execute_models(inputs: PracticeInputs) -> ExecutionResults:
  """Ejecución por fases (View -> Rad -> Thermal) para evitar sobresuscripción de hilos y caché L3."""
  geometry, radiation = run_geometry_radiation_branch(inputs.geometry_radiation)
  thermal = run_thermal_model(inputs.thermal)

  return ExecutionResults(
    geometry=geometry,
    radiation=radiation,
    thermal=thermal,
  )


__all__ = ['execute_models', 'run_geometry_radiation_branch']
