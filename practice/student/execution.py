"""Student-owned orchestration of the three models (concurrencia entre ramas)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
  """Ejecución concurrente de Rama 1 (View -> Rad) y Rama 2 (Thermal)."""
  os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
  os.environ.setdefault("MKL_NUM_THREADS", "1")
  os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

  with ThreadPoolExecutor(max_workers=2) as executor:
    future_geo_rad = executor.submit(run_geometry_radiation_branch, inputs.geometry_radiation)
    future_thermal = executor.submit(run_thermal_model, inputs.thermal)
    geometry, radiation = future_geo_rad.result()
    thermal = future_thermal.result()

  return ExecutionResults(
    geometry=geometry,
    radiation=radiation,
    thermal=thermal,
  )


__all__ = ['execute_models', 'run_geometry_radiation_branch']
