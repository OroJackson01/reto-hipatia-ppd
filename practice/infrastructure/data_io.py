"""Minimal readers for the self-contained teaching distribution."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any
import zipfile

import numpy as np

from practice.infrastructure.output_reference import numeric, cells_and_ids


MANIFEST_NAME = 'manifest.json'
DISTRICT_PAYLOAD = 'district.pkl'
DISTRICT_FORMAT = 'hipatia-district-input'
DISTRICT_VERSION = 1
ARRAY_BUNDLE_FORMAT = 'hipatia-array-bundle'
ARRAY_BUNDLE_VERSION = 1
_CHUNK_SIZE = 8 * 1024 * 1024


class PracticeDataError(ValueError):
  """Raised when an official input or reference is incomplete or corrupt."""


THERMAL_OUTPUT_NAMES = {
  'surface_temperature_indoor', 'surface_temperature_outdoor',
  'surface_heat_flux_indoor', 'surface_heat_flux_outdoor',
  'surface_radiant_heat_flux', 'surface_long_radiant_heat_flux',
  'surface_radiosity', 'number_iterations', 'convergence_indoor', 'convergence_outdoor',
}
THERMAL_INPUT_NAMES = {
  'number_roots_maximum', 'number_coefficients_ctf',
  'coefficient_a_ctf_flip', 'coefficient_b_ctf_flip',
  'coefficient_c_ctf_flip', 'coefficient_d_ctf_flip',
  'coefficient_a0', 'coefficient_b0', 'coefficient_c0', 'emissivity',
  'view_factor_matrix', 'solar_global_irradiance', 'sky_irradiance_eps',
  'ground_irradiance_eps', 'indoor_air_temperature', 'outdoor_air_temperature',
  'indoor_convective_coefficient', 'outdoor_convective_coefficient',
}


def _validate_thermal_bundle(arrays, metadata, kind):
  required = THERMAL_INPUT_NAMES if kind == 'coupling_solver_input' else THERMAL_OUTPUT_NAMES
  if set(arrays) != required:
    raise PracticeDataError(f'Captura incompleta: ausentes {sorted(required - set(arrays))}; adicionales {sorted(set(arrays) - required)}.')
  if kind == 'coupling_solver_input':
    n = arrays['emissivity'].size
    t = arrays['outdoor_air_temperature'].size
    for key in ('emissivity', 'coefficient_a0', 'coefficient_b0', 'coefficient_c0'):
      numeric(arrays[key], (n,), key)
    for key in ('indoor_air_temperature', 'outdoor_air_temperature'):
      numeric(arrays[key], (t,), key)
    numeric(arrays['view_factor_matrix'], (n, n), 'view_factor_matrix')
    for key in ('solar_global_irradiance', 'sky_irradiance_eps', 'ground_irradiance_eps'):
      numeric(arrays[key], (t, n), key)
    count = numeric(arrays['number_coefficients_ctf'], (), 'number_coefficients_ctf').item()
    roots = numeric(arrays['number_roots_maximum'], (), 'number_roots_maximum').item()
    if count < 0 or count != int(count) or roots < 0 or roots != int(roots) or roots > count:
      raise PracticeDataError('Número de coeficientes o raíces CTF inválido.')
    for letter in 'abcd':
      key = f'coefficient_{letter}_ctf_flip'
      numeric(arrays[key], (int(count) + 1, n), key)
    for key in ('indoor_convective_coefficient', 'outdoor_convective_coefficient'):
      if numeric(arrays[key], (), key).item() <= 0:
        raise PracticeDataError(f'{key} debe ser positivo.')
    if np.any((arrays['emissivity'] < 0) | (arrays['emissivity'] > 1)):
      raise PracticeDataError('La emisividad debe estar entre 0 y 1.')
  else:
    first = numeric(arrays['surface_temperature_outdoor'], name='surface_temperature_outdoor')
    if first.ndim != 2:
      raise PracticeDataError('Las salidas térmicas deben tener forma (tiempo, celda).')
    t, n = first.shape
    for key in THERMAL_OUTPUT_NAMES:
      shape = (t,) if key in ('number_iterations', 'convergence_indoor', 'convergence_outdoor') else (t, n)
      value = numeric(arrays[key], shape, key, allow_bool=key.startswith('convergence_'))
      if key == 'number_iterations' and not np.all((value >= 1) & (value <= 100) & (value == np.floor(value))):
        raise PracticeDataError('Referencia de iteraciones inválida: se requieren enteros entre 1 y 100.')
      if key.startswith('convergence_') and not np.all((value == 0) | (value == 1)):
        raise PracticeDataError('Referencia de convergencia inválida.')
  if n <= 0 or t <= 0:
    raise PracticeDataError('La captura no puede estar vacía.')
  if not isinstance(metadata, dict):
    raise PracticeDataError('Los metadatos deben ser un diccionario.')
  if 'cell_ids' in metadata and (len(metadata['cell_ids']) != n or len(set(metadata['cell_ids'])) != n):
    raise PracticeDataError('Identificadores térmicos ausentes, duplicados o de longitud incorrecta.')


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    while chunk := stream.read(_CHUNK_SIZE):
      digest.update(chunk)
  return digest.hexdigest()


def _sha256_stream(stream) -> str:
  digest = hashlib.sha256()
  while chunk := stream.read(_CHUNK_SIZE):
    digest.update(chunk)
  return digest.hexdigest()


def save_district_snapshot(district, path) -> Path:
  """Create the compact geometry input used in the distributed practice."""
  destination = Path(path).resolve()
  destination.parent.mkdir(parents=True, exist_ok=True)
  payload_fd, payload_name = tempfile.mkstemp(
    prefix=f'.{destination.name}.', suffix='.pkl', dir=destination.parent)
  archive_fd, archive_name = tempfile.mkstemp(
    prefix=f'.{destination.name}.', suffix='.zip', dir=destination.parent)
  os.close(archive_fd)
  payload_path, archive_path = Path(payload_name), Path(archive_name)
  try:
    with os.fdopen(payload_fd, 'wb') as stream:
      pickle.dump(district, stream, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = {
      'format': DISTRICT_FORMAT,
      'format_version': DISTRICT_VERSION,
      'created_utc': datetime.now(timezone.utc).isoformat(),
      'payload': DISTRICT_PAYLOAD,
      'payload_bytes': payload_path.stat().st_size,
      'payload_sha256': _sha256_file(payload_path),
    }
    with zipfile.ZipFile(archive_path, 'w', compression=zipfile.ZIP_STORED,
                         allowZip64=True) as archive:
      archive.write(payload_path, DISTRICT_PAYLOAD)
      archive.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2))
    os.replace(archive_path, destination)
    return destination
  finally:
    payload_path.unlink(missing_ok=True)
    archive_path.unlink(missing_ok=True)


def load_district_snapshot(path, *, verify: bool = True):
  """Load a trusted official District capture and verify its checksum."""
  source = Path(path).resolve()
  try:
    with zipfile.ZipFile(source, 'r') as archive:
      manifest = json.loads(archive.read(MANIFEST_NAME))
      if manifest.get('format') != DISTRICT_FORMAT:
        raise PracticeDataError(f'{source} no contiene una entrada District válida.')
      if manifest.get('format_version') != DISTRICT_VERSION:
        raise PracticeDataError('Versión de captura District no compatible.')
      if verify:
        with archive.open(DISTRICT_PAYLOAD) as stream:
          if _sha256_stream(stream) != manifest.get('payload_sha256'):
            raise PracticeDataError(f'Checksum incorrecto en {source}.')
      with archive.open(DISTRICT_PAYLOAD) as stream:
        district = pickle.load(stream)
      cells, _ = cells_and_ids(district)
      weather = district.boundaries_weather_data
      hours = numeric(weather['hour_year'], name='hour_year')
      if hours.ndim != 1 or not hours.size or not np.all(np.diff(hours) == 1):
        raise PracticeDataError('Índice horario inválido.')
      for key in ('month', 'day_month', 'hour_day', 'beam_horiz', 'diffuse_horiz', 'solar_az', 'solar_elev'):
        numeric(weather[key], hours.shape, key)
      for cell in cells:
        numeric(cell.perimeter_polygon.normal, (3,), f'{cell.id}.normal')
        coordinates = numeric(cell.perimeter_polygon.coordinates, name=f'{cell.id}.coordinates')
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or len(coordinates) < 3:
          raise PracticeDataError(f'{cell.id}: polígono inválido.')
        if numeric(cell.perimeter_polygon.area, (), 'area').item() <= 0:
          raise PracticeDataError(f'{cell.id}: área no positiva.')
        for key in ('short_wave_reflectivity', 'short_wave_transmissivity'):
          value = numeric(getattr(cell, key), (), key).item()
          if not 0 <= value <= 1:
            raise PracticeDataError(f'{cell.id}: propiedad óptica inválida.')
      return district
  except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
    raise PracticeDataError(f'No se puede leer la entrada geométrica {source}.') from exc


def load_array_bundle(path, *, expected_kind: str, verify: bool = True):
  """Load named numeric CSV arrays described by an integrity manifest."""
  source = Path(path).resolve()
  try:
    manifest = json.loads((source / MANIFEST_NAME).read_text(encoding='utf-8'))
  except (OSError, json.JSONDecodeError) as exc:
    raise PracticeDataError(f'{source} no contiene un manifiesto válido.') from exc
  if manifest.get('format') != ARRAY_BUNDLE_FORMAT:
    raise PracticeDataError(f'{source} no es un conjunto de matrices Hipatia.')
  if manifest.get('format_version') != ARRAY_BUNDLE_VERSION:
    raise PracticeDataError('Versión de matrices no compatible.')
  if manifest.get('kind') != expected_kind:
    raise PracticeDataError(
      f'Se esperaba {expected_kind!r}, se encontró {manifest.get("kind")!r}.')

  descriptions = manifest.get('arrays')
  required = THERMAL_INPUT_NAMES if expected_kind == 'coupling_solver_input' else THERMAL_OUTPUT_NAMES
  if not isinstance(descriptions, dict) or set(descriptions) != required:
    raise PracticeDataError('El manifiesto no contiene todas las matrices obligatorias.')
  arrays: dict[str, Any] = {}
  for name, description in descriptions.items():
    file_path = (source / description['file']).resolve()
    if not file_path.is_relative_to(source):
      raise PracticeDataError('La matriz debe estar dentro de la carpeta de captura.')
    if verify and _sha256_file(file_path) != description['sha256']:
      raise PracticeDataError(f'Checksum incorrecto en {file_path}.')
    dtype = np.dtype(description['dtype'])
    shape = tuple(description['shape'])
    if dtype.kind not in 'biuf' or any(type(dim) is not int or dim <= 0 for dim in shape):
      raise PracticeDataError(f'{name}: tipo o forma de matriz inválidos.')
    # Read before casting: integer/bool casts must not hide fractional or
    # invalid values in an otherwise checksum-consistent CSV.
    data = np.loadtxt(file_path, delimiter=',', dtype=np.float64, ndmin=2)
    numeric(data, name=name)
    if dtype.kind in 'iu' and not np.all(data == np.floor(data)):
      raise PracticeDataError(f'{name}: se requieren valores enteros.')
    if dtype.kind in 'iu':
      limits = np.iinfo(dtype)
      if np.any(data < limits.min) or np.any(data > limits.max):
        raise PracticeDataError(f'{name}: entero fuera de rango.')
    if dtype.kind == 'b' and not np.all((data == 0) | (data == 1)):
      raise PracticeDataError(f'{name}: se requieren booleanos 0/1.')
    arrays[name] = data.astype(dtype).reshape(shape)
    numeric(arrays[name], name=name, allow_bool=dtype.kind == 'b')
  metadata = manifest.get('metadata', {})
  _validate_thermal_bundle(arrays, metadata, expected_kind)
  return arrays, metadata


def load_coupling_inputs(path, *, verify: bool = True):
  return load_array_bundle(
    path, expected_kind='coupling_solver_input', verify=verify)


def load_coupling_outputs(path, *, verify: bool = True):
  return load_array_bundle(
    path, expected_kind='coupling_solver_output', verify=verify)


__all__ = [
  'PracticeDataError',
  'load_coupling_inputs',
  'load_coupling_outputs',
  'load_district_snapshot',
  'save_district_snapshot',
]

