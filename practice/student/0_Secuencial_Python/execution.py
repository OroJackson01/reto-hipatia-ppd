"""Student-owned orchestration of the three models.

This reference implementation is intentionally sequential.  The geometric and
radiation models form one ordered branch; the thermal model is independent and
can be run concurrently or on a different worker.
"""

from __future__ import annotations

from practice.infrastructure.contracts import ExecutionResults, PracticeInputs
from practice.student.geometry_model import run_geometry_model
from practice.student.radiation_model import run_radiation_model
from practice.student.thermal_model import run_thermal_model


def run_geometry_radiation_branch(data):
  """Run the dependent geometry -> radiation branch.

  ``run_geometry_model`` mutates or rebuilds the District with the geometry
  state required by radiation. The calls therefore cannot be reordered or run
  independently without an explicit transfer of geometry results.

  This complete function is independent of the thermal model and is one of the
  two tasks that may be run concurrently or distributed.
  """
  # The geometry result contains the District enriched with patches, visibility,
  # transmissivity and view factors.
  geometry = run_geometry_model(data.district, data.geometry)

  # Radiation must receive that District, not the original unprocessed object.
  # A C/C++ implementation may change the intermediate representation, but must
  # ultimately rebuild the GeometryOutput/RadiationOutput contract.
  radiation = run_radiation_model(geometry.district, data.radiation)
  return geometry, radiation


def execute_models(inputs: PracticeInputs) -> ExecutionResults:
  """Student-editable entry point for executing all models.

  The fixed infrastructure calls only this function. The supplied version is
  sequential to establish a correct baseline. The orchestration task consists
  of overlapping ``run_geometry_radiation_branch`` and ``run_thermal_model``,
  waiting for both, propagating their exceptions and building the same
  ``ExecutionResults``.

  The infrastructure performs no performance measurements. Designing the
  instrumentation and computing performance metrics are part of the assignment.
  """
  # Branch 1: both models have an internal dependency and retain their order.
  geometry, radiation = run_geometry_radiation_branch(inputs.geometry_radiation)

  # Branch 2: its inputs were prepared by the infrastructure, so it does not
  # depend on geometry or radiation results.
  thermal = run_thermal_model(inputs.thermal)

  # The validator does not know the internal implementation. It only requires
  # these three results to satisfy the fixed contract.
  return ExecutionResults(
    geometry=geometry,
    radiation=radiation,
    thermal=thermal,
  )


__all__ = ['execute_models', 'run_geometry_radiation_branch']

