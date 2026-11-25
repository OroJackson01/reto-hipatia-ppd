"""Student-owned orchestration of the three models.

Bloque 2 / Bloque 3 (precursor MPI):
  - Rama 1 (Geo → Rad) y Rama 2 (Thermal) se ejecutan concurrentemente mediante
    ThreadPoolExecutor con 2 workers.
  - Thermal está implementado en C++ (libhipatia_native.dll) y libera el GIL en
    las llamadas ctypes, por lo que el paralelismo real a nivel de CPU es efectivo.
  - Geo y Rad siguen en Python puro (GIL retenido), pero su solapamiento con el
    kernel C++ de Thermal sí produce ganancia real: mientras Thermal trabaja en C++
    sin GIL, Python puede avanzar en la Rama 1.
  - La variable de entorno OMP_NUM_THREADS controla el paralelismo interno de la DLL.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION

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
  """Orchestración paralela de las dos ramas independientes.

  Rama 1: run_geometry_radiation_branch  (Geo → Rad, Python puro + OpenMP en Rad C++)
  Rama 2: run_thermal_model              (Thermal C++ con OpenMP, libera GIL)

  El solapamiento real ocurre porque ctypes libera el GIL durante la ejecución
  de código nativo, permitiendo que Python avance en Rama 1 simultáneamente.
  """
  with ThreadPoolExecutor(max_workers=2) as executor:
    # Lanzar ambas ramas concurrentemente
    future_geo_rad = executor.submit(run_geometry_radiation_branch, inputs.geometry_radiation)
    future_thermal = executor.submit(run_thermal_model, inputs.thermal)

    # Esperar ambas; propagar excepciones inmediatamente si alguna falla
    done, _ = wait([future_geo_rad, future_thermal], return_when=FIRST_EXCEPTION)
    for f in done:
      if f.exception():
        raise f.exception()

    geometry, radiation = future_geo_rad.result()
    thermal = future_thermal.result()

  # The validator does not know the internal implementation. It only requires
  # these three results to satisfy the fixed contract.
  return ExecutionResults(
    geometry=geometry,
    radiation=radiation,
    thermal=thermal,
  )


__all__ = ['execute_models', 'run_geometry_radiation_branch']

