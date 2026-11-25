"""Reference implementation of the Hipatia thermal model.

This module contains the complete numerical loop, matching the placement of
Hipatia View and Hipatia Rad under ``modules``. The student-facing adapter in
``practice.student.thermal_model`` only preserves the fixed practice contract.
"""

from __future__ import annotations

import numpy as np
try:
  import scipy.sparse as sp
except ImportError:
  sp = None

from modules.hipatia_thermal.long_wave_radiation import LongWaveRadiation
from modules.hipatia_thermal.surface_balance import SurfaceBalance
from practice.infrastructure.contracts import ThermalInput, ThermalOutput


def run_hipatia_thermal(data: ThermalInput) -> ThermalOutput:
  """Run the thermal model from preprocessed matrices.

  Unlike the other two models, this branch does not receive a ``District``.
  ``data.arrays`` directly contains CTF coefficients, view factors,
  temperatures, irradiances and boundary conditions. ``data.metadata`` stores
  descriptive information such as cell ordering.

  The C/C++ implementation must consume these matrices and return the same
  numeric output dictionary. Validation must not be performed here; it belongs
  to the fixed infrastructure.

  Index and shape convention
  --------------------------
  ``N`` is the number of thermal cells and ``T`` the number of hourly states.
  The supplied case uses ``N=61`` and ``T=8761`` (initial state + 8760 h).

  - coeficientes ``*_ctf_flip``: ``(101, N)``;
  - coeficientes ``a0``, ``b0``, ``c0`` y ``emissivity``: ``(N,)``;
  - ``view_factor_matrix``: ``(N, N)``;
  - irradiances: ``(T, N)`` [W/m²];
  - air temperatures: ``(T,)`` [°C];
  - convective coefficients: scalars [W/(m²·K)].

  NumPy matrices use row-major order. In contiguous C/C++ memory, element
  ``[t, cell]`` is located at ``t * N + cell``.
  """
  arrays = data.arrays
  number_cells = len(arrays['emissivity'])
  number_steps = len(arrays['outdoor_air_temperature'])

  # These objects precompute structures that remain constant for the full year:
  # CTF coefficients and the radiosity LU factorization.
  surface_balance = SurfaceBalance(
    arrays['number_roots_maximum'].item(),
    arrays['number_coefficients_ctf'].item(),
    arrays['coefficient_a_ctf_flip'], arrays['coefficient_b_ctf_flip'],
    arrays['coefficient_c_ctf_flip'], arrays['coefficient_d_ctf_flip'],
    arrays['coefficient_a0'], arrays['coefficient_b0'], arrays['coefficient_c0'])
  long_wave_radiation = LongWaveRadiation(
    number_cells,
    sp.csc_matrix(arrays['view_factor_matrix']) if sp is not None else np.asarray(arrays['view_factor_matrix'], dtype=float),
    arrays['emissivity'])

  # Output matrices: one row per time step and one column per cell.
  temperature_indoor = np.zeros((number_steps, number_cells))
  temperature_outdoor = np.zeros((number_steps, number_cells))
  heat_flux_indoor = np.zeros((number_steps, number_cells))
  heat_flux_outdoor = np.zeros((number_steps, number_cells))
  radiant_heat_flux = np.zeros((number_steps, number_cells))
  long_radiant_heat_flux = np.zeros((number_steps, number_cells))
  radiosity = np.zeros((number_steps, number_cells))
  convergence_outdoor = np.full(number_steps, False)
  convergence_indoor = np.full(number_steps, False)
  number_iterations = np.zeros(number_steps, dtype=np.int32)

  # Temporary vectors reused at every step to avoid allocations inside the
  # inner loop. A native implementation should preserve this pattern.
  history_indoor = np.zeros(number_cells)
  history_outdoor = np.zeros(number_cells)
  old_outdoor_iteration = np.zeros(number_cells)
  old_indoor_iteration = np.zeros(number_cells)
  relative_error_outdoor = np.zeros(number_cells)
  relative_error_indoor = np.zeros(number_cells)

  temperature_old = arrays['outdoor_air_temperature'][0]
  temperature_old_old = arrays['outdoor_air_temperature'][0]
  temperature_indoor_old = arrays['indoor_air_temperature'][0]
  temperature_indoor_old_old = arrays['indoor_air_temperature'][0]

  # Original annual loop. Each hour iterates radiosity and surface balance until
  # every cell meets the 0.05% convergence criterion.
  for step in range(number_steps):
    # 1) CTF convolution: summarize the influence of previous hourly states.
    history_indoor[:], history_outdoor[:] = surface_balance.convolution(
      temperature_indoor, temperature_outdoor,
      heat_flux_indoor, heat_flux_outdoor, step)

    # 2) Linear predictor providing the first temperature estimate.
    temperature_outdoor[step] = 2 * temperature_old - temperature_old_old
    old_outdoor_iteration[:] = temperature_outdoor[step]
    temperature_indoor[step] = (
      2 * temperature_indoor_old - temperature_indoor_old_old)
    old_indoor_iteration[:] = temperature_indoor[step]

    for iteration in range(100):
      number_iterations[step] = iteration + 1
      # 3) Long-wave radiosity using the estimated outdoor temperatures.
      radiosity[step], long_radiant_heat_flux[step] = long_wave_radiation.rad_heat_flux(
        temperature_outdoor[step], arrays['sky_irradiance_eps'][step],
        arrays['ground_irradiance_eps'][step])
      radiant_heat_flux[step] = (
        arrays['solar_global_irradiance'][step] + long_radiant_heat_flux[step])

      # 4) Convective-radiative surface balance and CTF conduction.
      (temperature_indoor[step], temperature_outdoor[step],
       heat_flux_indoor[step], heat_flux_outdoor[step]) = surface_balance.surface_temperatures(
        arrays['indoor_air_temperature'][step], arrays['outdoor_air_temperature'][step],
        arrays['indoor_convective_coefficient'].item(),
        arrays['outdoor_convective_coefficient'].item(),
        radiant_heat_flux[step], history_indoor, history_outdoor)

      # 5) Simultaneous stopping criterion for all cells. The 1E-10 floor avoids
      # division by zero; it is not an additional thermal tolerance.
      denominator_outdoor = np.maximum(np.abs(temperature_outdoor[step]), 1E-10)
      denominator_indoor = np.maximum(np.abs(temperature_indoor[step]), 1E-10)
      relative_error_outdoor[:] = np.abs(
        temperature_outdoor[step] / denominator_outdoor
        - old_outdoor_iteration / denominator_outdoor) * 100
      relative_error_indoor[:] = np.abs(
        temperature_indoor[step] / denominator_indoor
        - old_indoor_iteration / denominator_indoor) * 100
      if np.all(relative_error_outdoor < 0.05) and np.all(relative_error_indoor < 0.05):
        convergence_outdoor[step] = True
        convergence_indoor[step] = True
        break
      old_outdoor_iteration[:] = temperature_outdoor[step]
      old_indoor_iteration[:] = temperature_indoor[step]
    else:
      convergence_outdoor[step] = np.all(relative_error_outdoor < 0.05)
      convergence_indoor[step] = np.all(relative_error_indoor < 0.05)

    # Shift the two states used by the predictor at the next time step.
    temperature_old_old = temperature_old
    temperature_old = temperature_outdoor[step]
    temperature_indoor_old_old = temperature_indoor_old
    temperature_indoor_old = temperature_indoor[step]

  # Dictionary keys and shapes are part of the fixed validator contract; the
  # internal implementation may otherwise change completely.
  outputs = {
    'surface_temperature_indoor': temperature_indoor,
    'surface_temperature_outdoor': temperature_outdoor,
    'surface_heat_flux_indoor': heat_flux_indoor,
    'surface_heat_flux_outdoor': heat_flux_outdoor,
    'surface_radiant_heat_flux': radiant_heat_flux,
    'surface_long_radiant_heat_flux': long_radiant_heat_flux,
    'surface_radiosity': radiosity,
    'number_iterations': number_iterations,
    'convergence_indoor': convergence_indoor,
    'convergence_outdoor': convergence_outdoor,
  }
  return ThermalOutput(arrays=outputs)


__all__ = ['run_hipatia_thermal']

