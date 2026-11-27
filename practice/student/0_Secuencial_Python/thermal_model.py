"""Editable boundary between the practice harness and the thermal model.

The numerical implementation lives in ``modules.hipatia_thermal`` together
with the other mathematical models. Students may replace this adapter with a
C/C++ bridge while preserving its public contract.
"""

from __future__ import annotations

from modules.hipatia_thermal.hipatia_thermal import run_hipatia_thermal
from practice.infrastructure.contracts import ThermalInput, ThermalOutput


def run_thermal_model(data: ThermalInput) -> ThermalOutput:
  """Run the thermal implementation while preserving the practice contract."""
  return run_hipatia_thermal(data)


__all__ = ['run_thermal_model']
