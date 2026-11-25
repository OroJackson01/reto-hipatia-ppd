"""Fixed whole-model validation against trusted, finite numeric references."""

from pathlib import Path
import json

import numpy as np
try:
  import pandas as pd
except ImportError:
  pd = None

from practice.infrastructure.contracts import ValidationCheck, ValidationReport
from practice.infrastructure.data_io import load_coupling_outputs
from practice.infrastructure.input_loader import PROBLEM_SIZES
from practice.infrastructure.output_reference import (
  METRIC_NAMES, RADIATION_COMPONENTS, cells_and_ids, geometry_details, geometry_patch_details,
  load_numeric_reference, numeric, radiation_metrics, radiation_series,
)
from practice.infrastructure.scaled_reference import cell_blocks, geometry_block, open_reference, radiation_block


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPACT_DATA_ROOT = PROJECT_ROOT / 'data'
DEFAULT_VIEW_REFERENCE = COMPACT_DATA_ROOT / 'references/geometry'
SCALED_REFERENCE_ROOT = COMPACT_DATA_ROOT / 'references'
DEFAULT_RADIATION_REFERENCE = COMPACT_DATA_ROOT / 'references/radiation/global_irradiance.csv'
DEFAULT_THERMAL_REFERENCE = COMPACT_DATA_ROOT / 'thermal'
DEFAULT_RADIATION_REFERENCES = {
  'isotropic': DEFAULT_RADIATION_REFERENCE,
  'anisotropic': DEFAULT_RADIATION_REFERENCE.parent / 'anisotropic/global_irradiance.csv',
}

# Full-precision references separate numerical equivalence from CSV rounding.
RADIATION_ATOL = 1E-4  # W/m2; includes the independently verified float64 solve.
RADIATION_RTOL = 1E-6
CSV_QUANTIZATION_ATOL = 0.05  # half the last decimal stored in legacy CSVs
ENERGY_BALANCE_ATOL_MWH = 0.05
ENERGY_BALANCE_RTOL = 1E-6
THERMAL_ATOL = 1E-8
THERMAL_RTOL = 1E-9
THERMAL_ITERATION_DIFFERENCE = 1
ENERGY_NAMES = (
  'energy_input', 'energy_absorbed', 'energy_to_sky',
  'energy_to_sink', 'uncomputed_energy', 'energy_balance',
)


def _passed(name, details, maximum_error=None):
  return ValidationCheck(name, True, details, maximum_error)


def _failed(name, exc):
  return ValidationCheck(name, False, str(exc), None)


def _compare(actual, expected, *, atol, rtol=0.0, name='array', exact=False):
  right = numeric(expected, name=f'{name}.reference', allow_bool=True)
  left = numeric(actual, right.shape, name, allow_bool=right.dtype.kind == 'b')
  difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
  maximum = float(np.max(difference, initial=0.0))
  if not np.isfinite(maximum):
    raise ValueError(f'{name}: diferencia no finita.')
  equal = np.array_equal(left, right) if exact else np.allclose(left, right, atol=atol, rtol=rtol)
  if not equal:
    raise AssertionError(f'{name}: diferencia máxima {maximum:.3e}; atol={atol:.1e}, rtol={rtol:.1e}.')
  return maximum


def _view_matrix(district, ids, *, verify_finite=True):
  vf = district.urban_surfaces_view_factors
  wanted = {name: i for i, name in enumerate([*ids, 'Sink', 'Sky'])}
  if set(vf.surface_index) != set(wanted):
    raise ValueError('Mapa de factores de vista incompleto o con identificadores adicionales.')
  for name, index in vf.surface_index.items():
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or index != wanted[name]:
      raise ValueError(f'Índice incorrecto de {name}: se esperaba {wanted[name]}.')
  matrix = np.asarray(vf.values)
  if matrix.shape != (len(ids), len(ids) + 2):
    raise ValueError(f'view_factors: forma {matrix.shape}; se esperaba {(len(ids), len(ids) + 2)}.')
  return numeric(matrix, name='view_factors') if verify_finite else matrix


def _read_csv_header_and_matrix(path, sep=',', index_col=None):
  if pd is not None:
    df = pd.read_csv(path, sep=sep, index_col=index_col, dtype=float)
    return list(df.columns), df.to_numpy()
  with open(path, 'r', encoding='utf-8') as f:
    header = f.readline().rstrip('\r\n').split(sep)
    data = np.loadtxt(f, delimiter=sep, dtype=float)
  if index_col is not None:
    idx = header.index(index_col)
    cols = [h for i, h in enumerate(header) if i != idx]
    mat = np.delete(data, idx, axis=1)
    return cols, mat
  return header, data


def _add_comparison(checks, name, compare):
  previous = checks.get(name, 0.0)
  if not isinstance(previous, Exception):
    try:
      checks[name] = max(previous, compare())
    except Exception as exc:
      checks[name] = exc


def _comparison_report(checks):
  return tuple(
    _failed(name, value) if isinstance(value, Exception)
    else _passed(name, 'Salida completa y validada.', value)
    for name, value in checks.items()
  )


def _compare_geometry_details(actual, expected, suffix=''):
  return max(_compare(value, expected[key + suffix], atol=1E-8, rtol=1E-9, name=key + suffix,
                      exact=key in ('viewed_surfaces', 'is_shared_wall')) for key, value in actual.items())


def _validate_scaled_geometry(district, cells, ids, reference_path, size):
  checks = dict.fromkeys(('geometry.view_factors', 'geometry.transmissivity', 'geometry.details'), 0.0)
  with open_reference(reference_path / 'details.npz', model='geometry', problem_size=size, cell_ids=ids) as expected:
    patches, weights = geometry_patch_details(district, len(cells))
    matrix = _view_matrix(district, ids, verify_finite=False)
    n_patches = patches['patch_data'].shape[0]
    _add_comparison(checks, 'geometry.details', lambda: _compare_geometry_details(patches, expected))
    for start, rows in cell_blocks(len(cells)):
      suffix = f'.{start}'
      block = geometry_block(cells[rows], weights[:, rows], matrix[rows], len(cells), n_patches)
      for name, atol in (('view_factors', 1E-4 + 1E-9), ('transmissivity', 1E-6)):
        actual = block.pop(name)
        _add_comparison(checks, f'geometry.{name}', lambda: _compare(
          actual, expected[name + suffix], atol=atol, name=name + suffix))
      _add_comparison(checks, 'geometry.details', lambda: _compare_geometry_details(block, expected, suffix))
  return _comparison_report(checks)


def _validate_geometry(district, reference_path, problem_size='base'):
  checks = []
  try:
    cells, ids = cells_and_ids(district)
  except Exception as exc:
    return (_failed('geometry.structure', exc),)

  if problem_size != 'base':
    return _validate_scaled_geometry(district, cells, ids, reference_path, problem_size)

  try:
    cols, ref_matrix = _read_csv_header_and_matrix(reference_path / 'view_factors_ref.csv')
    if cols != [*ids, 'Sink', 'Sky']:
      raise ValueError('El orden o los identificadores de las celdas no coinciden.')
    matrix = _view_matrix(district, ids)
    error = _compare(np.round(matrix.astype(np.float64), 4), ref_matrix, atol=1E-4 + 1E-9, name='view_factors')
    checks.append(_passed('geometry.view_factors', 'Matriz, índices y valores finitos correctos.', error))
  except Exception as exc:
    checks.append(_failed('geometry.view_factors', exc))
  try:
    cols, ref_matrix = _read_csv_header_and_matrix(reference_path / 'transmissivity_patches_ref.csv', index_col='Patch_ID')
    if cols != ids:
      raise ValueError('El orden o los identificadores de las celdas no coinciden.')
    p = len(ref_matrix)
    actual = np.column_stack([numeric(c.transmissivity_patches, (p,), f'{c.id}.transmissivity') for c in cells])
    if np.any((actual < 0) | (actual > 1)):
      raise ValueError('La transmisividad debe estar entre 0 y 1.')
    error = _compare(actual, ref_matrix, atol=1E-6, name='transmissivity')
    checks.append(_passed('geometry.transmissivity', 'Transmisividad completa y finita correcta.', error))
  except Exception as exc:
    checks.append(_failed('geometry.transmissivity', exc))
  try:
    actual = geometry_details(district)
    expected, info = load_numeric_reference(reference_path / 'details.npz', actual.keys())
    if info['cell_ids'] != ids:
      raise ValueError('Orden de celdas de la referencia geométrica incorrecto.')
    error = _compare_geometry_details(actual, expected)
    checks.append(_passed('geometry.details', 'Parches, visibilidad y pesos de cielo correctos.', error))
  except Exception as exc:
    checks.append(_failed('geometry.details', exc))
  return tuple(checks)


def _energy_values(district):
  return np.array([numeric(getattr(district, name), (), name).item() / 3.6E9 for name in ENERGY_NAMES])


def _energy_inputs(district, ids, t):
  cells, _ = cells_and_ids(district)
  f = _view_matrix(district, ids)
  area = np.array([numeric(c.perimeter_polygon.area, (), 'area') for c in cells], dtype=float)
  rho = np.array([numeric(c.short_wave_reflectivity, (), 'reflectivity') for c in cells], dtype=float)
  tau = np.array([numeric(c.short_wave_transmissivity, (), 'transmissivity') for c in cells], dtype=float)
  aperture = numeric(district.terrain.perimeter_surface.perimeter_area, (), 'aperture_area').item()
  weather = district.boundaries_weather_data
  beam = numeric(weather['beam_horiz'], (t,), 'beam_horiz')
  diffuse = numeric(weather['diffuse_horiz'], (t,), 'diffuse_horiz')
  elev = numeric(weather['solar_elev'], (t,), 'solar_elev')
  mask = (elev >= 5) & ((beam + diffuse) * aperture > 0)
  weights = np.stack((area * (1 - rho - tau), area * rho * f[:, -1], area * rho * f[:, -2], area * tau))
  incoming = float(np.sum(((beam.astype(float) + diffuse) * aperture)[mask]))
  return weights, mask, incoming


def _energy_from_series(district, series, ids):
  """Recompute the supplied short-wave balance from the returned series."""
  t = series['global_irradiance'].shape[1]
  weights, mask, incoming = _energy_inputs(district, ids, t)
  # Match the inherited formula; float64 reductions have a small numerical
  # margin relative to the original float32 reductions, not a new physics test.
  totals = np.zeros(4)
  for start in range(0, t, 256):
    stop = min(start + 256, t)
    selected = mask[start:stop]
    global_ = series['global_irradiance'][:, start:stop].astype(float)
    reflected = series['reflected_irradiance'][:, start:stop].astype(float)
    totals[:3] += np.sum((weights[:3] @ global_)[:, selected], axis=1)
    totals[3] += np.sum((weights[3] @ reflected)[selected])
  return np.array([incoming, *totals, np.sum(totals) - incoming]) / 1E6


def _compare_radiation_fields(actual, expected, suffix=''):
  return max(_compare(value, expected[key + suffix], atol=RADIATION_ATOL, rtol=RADIATION_RTOL,
                      name=key + suffix) for key, value in actual.items())


def _compare_radiation_metrics(actual, expected, suffix=''):
  return max(_compare(value, expected[key + suffix], atol=0.1 if key.endswith('irradiance') else 1E-5,
                      rtol=2E-6, name=key + suffix, exact=key.endswith('beam_sun_hours'))
             for key, value in actual.items())


def _compare_radiation_sum(global_, series):
  summed = sum(series[c + '_irradiance'].astype(float) for c in RADIATION_COMPONENTS[:3])
  return _compare(global_, summed, atol=RADIATION_ATOL, rtol=RADIATION_RTOL,
                  name='global = directa + difusa + reflejada')


def _compare_energy(district, expected, name):
  return _compare(_energy_values(district), expected, atol=ENERGY_BALANCE_ATOL_MWH,
                  rtol=ENERGY_BALANCE_RTOL, name=name)


def _validate_scaled_radiation(district, reference_file, size, sky_model):
  cells, ids = cells_and_ids(district)
  checks = dict.fromkeys((
    'radiation.global_irradiance', 'radiation.components', 'radiation.metrics',
    'radiation.global_sum', 'radiation.energy_balance', 'radiation.energy_consistency',
  ), 0.0)
  with open_reference(reference_file, model='radiation', problem_size=size,
                      cell_ids=ids, sky_model=sky_model) as expected:
    hours = expected['hour_year']
    n_hours = len(hours)
    _add_comparison(checks, 'radiation.global_irradiance', lambda: _compare(
      numeric(district.boundaries_weather_data['hour_year'], (n_hours,), 'hour_year'),
      hours, atol=0, exact=True, name='hour_year'))
    _add_comparison(checks, 'radiation.energy_balance', lambda: _compare_energy(
      district, expected['energy_balance'], 'energy_balance [MWh]'))
    weights, mask, incoming = _energy_inputs(district, ids, n_hours)
    totals = np.zeros(4)

    for start, rows in cell_blocks(len(cells)):
      suffix = f'.{start}'
      block = radiation_block(cells[rows], n_hours)
      metrics = {key: value for key, value in block.items() if key.startswith('metrics.')}
      series = {key: value for key, value in block.items() if key not in metrics}
      global_ = series.pop('global_irradiance')
      _add_comparison(checks, 'radiation.global_irradiance', lambda: _compare_radiation_fields(
        {'global_irradiance': global_}, expected, suffix))
      _add_comparison(checks, 'radiation.components', lambda: _compare_radiation_fields(series, expected, suffix))
      _add_comparison(checks, 'radiation.metrics', lambda: _compare_radiation_metrics(metrics, expected, suffix))
      _add_comparison(checks, 'radiation.global_sum', lambda: _compare_radiation_sum(global_, series))
      totals[:3] += np.sum((weights[:3, rows] @ global_.astype(float))[:, mask], axis=1)
      totals[3] += np.sum((weights[3, rows] @ series['reflected_irradiance'].astype(float))[mask])

    recalculated = np.array([incoming, *totals, np.sum(totals) - incoming]) / 1E6
    _add_comparison(checks, 'radiation.energy_consistency', lambda: _compare_energy(
      district, recalculated, 'energy consistency [MWh]'))
  return _comparison_report(checks)


def _validate_radiation(district, reference_file, problem_size='base', sky_model=None):
  checks = []
  if problem_size != 'base':
    return _validate_scaled_radiation(district, reference_file, problem_size, sky_model)

  try:
    cells, ids = cells_and_ids(district)
    if pd is not None:
      csv_cols = list(pd.read_csv(reference_file, sep=';', nrows=0).columns)
    else:
      with open(reference_file, 'r', encoding='utf-8') as f:
        csv_cols = f.readline().rstrip('\r\n').split(';')
    if csv_cols != ['hour_year', *ids]:
      raise ValueError('El orden o los identificadores de las celdas no coinciden.')
    required = {c + '_irradiance' for c in RADIATION_COMPONENTS}
    required |= {'unoccluded_' + c + '_irradiance' for c in RADIATION_COMPONENTS[:3]}
    required |= {f'metrics.{p}.{k}' for p in ('annual', 'monthly') for k in METRIC_NAMES}
    expected, info = load_numeric_reference(reference_file.with_name('details.npz'), required)
    if info['cell_ids'] != ids:
      raise ValueError('Orden de celdas de la referencia radiativa incorrecto.')
    t = info['n_timesteps']
    if expected['global_irradiance'].shape != (len(cells), t) or not isinstance(t, int) or t <= 0:
      raise ValueError('Dimensiones de referencia radiativa incorrectas.')
  except Exception as exc:
    return (_failed('radiation.reference', exc),)

  try:
    # Check every cell before slicing so extra hours cannot be silently ignored.
    global_ = np.stack([numeric(c.global_irradiance['hour'], (t,), f'{c.id}.global') for c in cells])
    hours = numeric(district.boundaries_weather_data['hour_year'], (t,), 'hour_year')
    error = _compare(global_, expected['global_irradiance'], atol=RADIATION_ATOL, rtol=RADIATION_RTOL, name='global_irradiance')
    if pd is not None:
      start = 0
      with pd.read_csv(reference_file, sep=';', chunksize=256, dtype=float) as reader:
        for chunk in reader:
          stop = start + len(chunk)
          _compare(hours[start:stop], chunk.iloc[:, 0].to_numpy(), atol=0, name='hour_year', exact=True)
          _compare(global_[:, start:stop].T, chunk.iloc[:, 1:].to_numpy(),
                   atol=CSV_QUANTIZATION_ATOL + RADIATION_ATOL, rtol=RADIATION_RTOL, name='CSV irradiance')
          start = stop
      if start != t:
        raise ValueError('Número de horas de referencia incorrecto.')
    else:
      _, csv_mat = _read_csv_header_and_matrix(reference_file, sep=';')
      if len(csv_mat) != t:
        raise ValueError('Número de horas de referencia incorrecto.')
      _compare(hours, csv_mat[:, 0], atol=0, name='hour_year', exact=True)
      _compare(global_.T, csv_mat[:, 1:],
               atol=CSV_QUANTIZATION_ATOL + RADIATION_ATOL, rtol=RADIATION_RTOL, name='CSV irradiance')
    checks.append(_passed('radiation.global_irradiance', 'Series completas, finitas e índice temporal correctos.', error))
  except Exception as exc:
    checks.append(_failed('radiation.global_irradiance', exc))

  series = None
  try:
    series = radiation_series(district, t)
    error = _compare_radiation_fields(series, expected)
    checks.append(_passed('radiation.components', 'Componentes y referencias sin obstáculos correctas.', error))
  except Exception as exc:
    checks.append(_failed('radiation.components', exc))
  try:
    actual = radiation_metrics(district)
    error = _compare_radiation_metrics(actual, expected)
    checks.append(_passed('radiation.metrics', 'Métricas mensuales y anuales correctas.', error))
  except Exception as exc:
    checks.append(_failed('radiation.metrics', exc))
  try:
    if series is None:
      raise ValueError('No se puede comprobar la suma: componentes incompletas o inválidas.')
    error = _compare_radiation_sum(series['global_irradiance'], series)
    checks.append(_passed('radiation.global_sum', 'Suma de componentes coherente.', error))
  except Exception as exc:
    checks.append(_failed('radiation.global_sum', exc))
  try:
    energy = json.loads(reference_file.with_name('energy_balance.json').read_text(encoding='utf-8'))
    if set(energy) != set(ENERGY_NAMES):
      raise ValueError('La referencia debe contener los seis términos del balance en MWh.')
    right = np.array([numeric(energy[k], (), k).item() for k in ENERGY_NAMES])
    error = _compare(_energy_values(district), right, atol=ENERGY_BALANCE_ATOL_MWH,
                     rtol=ENERGY_BALANCE_RTOL, name='energy_balance [MWh]')
    checks.append(_passed('radiation.energy_balance', 'Seis términos anuales correctos.', error))
  except Exception as exc:
    checks.append(_failed('radiation.energy_balance', exc))
  try:
    if series is None:
      raise ValueError('No se puede recalcular el balance: componentes incompletas o inválidas.')
    error = _compare(_energy_values(district), _energy_from_series(district, series, ids),
                     atol=ENERGY_BALANCE_ATOL_MWH, rtol=ENERGY_BALANCE_RTOL, name='energy consistency [MWh]')
    checks.append(_passed('radiation.energy_consistency', 'Balance coherente con las matrices devueltas.', error))
  except Exception as exc:
    checks.append(_failed('radiation.energy_consistency', exc))
  return tuple(checks)


def _compare_thermal_output(left, right, name):
  if name == 'number_iterations':
    if not np.all((left >= 1) & (left <= 100) & (left == np.floor(left))):
      raise ValueError('Los contadores deben ser enteros entre 1 y 100.')
    return _compare(left, right, atol=THERMAL_ITERATION_DIFFERENCE, name=name)
  if name.startswith('convergence_'):
    if not np.all((left == 0) | (left == 1)):
      raise ValueError('La convergencia debe contener booleanos o valores 0/1.')
    return _compare(left, right, atol=0, name=name, exact=True)
  return _compare(left, right, atol=THERMAL_ATOL, rtol=THERMAL_RTOL, name=name)


def _validate_thermal(actual, reference_path, problem_size='base'):
  try:
    expected, _ = load_coupling_outputs(reference_path, verify=True)
  except Exception as exc:
    return (_failed('thermal.reference', exc),)
  if not isinstance(actual, dict) or set(actual) != set(expected):
    return (_failed('thermal.outputs', ValueError('Se requieren exactamente las diez salidas térmicas obligatorias.')),)
  thermal_factor = PROBLEM_SIZES[problem_size]['thermal_factor']
  checks = []
  for name, right in expected.items():
    try:
      if thermal_factor > 1 and right.ndim == 2:
        n_hours, n_cells = right.shape
        left = np.asarray(actual[name])
        if left.shape != (n_hours, n_cells * thermal_factor):
          raise ValueError(f'{name}: forma {left.shape}; se esperaba {(n_hours, n_cells * thermal_factor)}.')
        error = max(_compare_thermal_output(left[:, start:start + n_cells], right, name)
                    for start in range(0, left.shape[1], n_cells))
      else:
        left = numeric(actual[name], right.shape, name, allow_bool=name.startswith('convergence_'))
        error = _compare_thermal_output(left, right, name)
      checks.append(_passed(f'thermal.{name}', 'Salida completa, finita y correcta.', error))
    except Exception as exc:
      checks.append(_failed(f'thermal.{name}', exc))
  return tuple(checks)


def validate_results(results, *, sky_model, problem_size='base', view_reference=None,
                     radiation_reference=None, thermal_reference_root=DEFAULT_THERMAL_REFERENCE):
  if sky_model not in DEFAULT_RADIATION_REFERENCES:
    raise ValueError("sky_model must be 'isotropic' or 'anisotropic'.")
  if problem_size not in PROBLEM_SIZES:
    raise ValueError(f"problem_size must be one of {tuple(PROBLEM_SIZES)}.")
  if problem_size == 'base':
    default_geometry = DEFAULT_VIEW_REFERENCE
    default_radiation = DEFAULT_RADIATION_REFERENCES[sky_model]
  else:
    root = SCALED_REFERENCE_ROOT / problem_size
    default_geometry = root / 'geometry'
    default_radiation = root / 'radiation' / sky_model / 'details.npz'
  checks = []
  # A malformed return in one branch must not suppress checks for other branches.
  for name, validate in (
      ('geometry', lambda: _validate_geometry(
        results.geometry.district, Path(view_reference or default_geometry), problem_size)),
      ('radiation', lambda: _validate_radiation(
        results.radiation.district, Path(radiation_reference or default_radiation), problem_size, sky_model)),
      ('thermal', lambda: _validate_thermal(
        results.thermal.arrays, Path(thermal_reference_root) / sky_model / 'expected', problem_size))):
    try:
      branch_checks = validate()
      if not branch_checks:
        raise ValueError('La rama no ha producido comprobaciones.')
      checks.extend(branch_checks)
    except Exception as exc:
      checks.append(_failed(f'{name}.structure', exc))
  return ValidationReport(checks=tuple(checks))


__all__ = ['validate_results']
