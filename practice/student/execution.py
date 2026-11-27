"""Student-owned orchestration of the three models (Fase 1: Secuencial C++)."""

from __future__ import annotations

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
  """Ejecución secuencial de las dos ramas para validar 1_Secuencial_Cpp."""
  geometry, radiation = run_geometry_radiation_branch(inputs.geometry_radiation)
  thermal = run_thermal_model(inputs.thermal)

  return ExecutionResults(
    geometry=geometry,
    radiation=radiation,
    thermal=thermal,
  )


__all__ = ['execute_models', 'run_geometry_radiation_branch']
