"""Numeric contracts for whole-model references, without Python object pickles."""

import hashlib
import json
from pathlib import Path

import numpy as np


RADIATION_COMPONENTS = ('beam', 'diffuse', 'reflected', 'global')
METRIC_NAMES = (
  'beam_irradiance', 'diffuse_irradiance', 'reflected_irradiance',
  'global_irradiance', 'BSR', 'DSR', 'GSR', 'RR', 'SSR', 'beam_sun_hours',
)


def numeric(value, shape=None, name='array', allow_bool=False):
  array = np.asarray(value)
  kinds = 'biuf' if allow_bool else 'iuf'
  if array.dtype.kind not in kinds or not np.isfinite(array).all():
    raise ValueError(f'{name}: se requieren valores reales y finitos.')
  if shape is not None and array.shape != tuple(shape):
    raise ValueError(f'{name}: forma {array.shape}; se esperaba {tuple(shape)}.')
  return array


def cells_and_ids(district):
  cells = [c for s in district.urban_surfaces for c in (s.cells or [])]
  ids = [str(c.id) for c in cells]
  if not cells or len(set(ids)) != len(ids) or any(not name for name in ids):
    raise ValueError('Se requieren celdas con identificadores únicos y no vacíos.')
  return cells, ids


def geometry_details(district):
  cells, _ = cells_and_ids(district)
  out, weights = geometry_patch_details(district, len(cells))
  out.update(geometry_cell_details(cells, weights, len(cells), out['patch_data'].shape[0]))
  return out


def geometry_patch_details(district, n_cells):
  patches = district.patches_data
  p, sky = patches['n_patches'], patches['n_sky_patches']
  if not isinstance(p, (int, np.integer)) or not isinstance(sky, (int, np.integer)) or not 0 < sky <= p:
    raise ValueError('Número de parches inválido.')
  weights = np.asarray(patches['weights_sky_patches'])
  if weights.shape != (sky, n_cells):
    raise ValueError(f'weights_sky_patches: se esperaba la forma {(sky, n_cells)}.')
  return {
    'patch_data': numeric(patches['patch_data'], (p, 4), 'patch_data'),
    'a_all': numeric(patches['a_all'], (p, 3), 'a_all'),
    'cosine_zenith_patches': numeric(patches['cosine_zenith_patches'], (p,), 'cosine_zenith_patches'),
  }, weights


def geometry_cell_details(cells, weights, n_cells, n_patches):
  sky = weights.shape[0]
  out = {'weights_sky_patches': numeric(weights, (sky, len(cells)), 'weights_sky_patches')}
  labels = np.empty((len(cells), n_patches), dtype=np.int32)
  special = {'self': -1, 'sky': -2, 'sink': -3, None: -4}
  for i, cell in enumerate(cells):
    viewed = np.asarray(cell.viewed_surfaces)
    if viewed.shape != (n_patches,):
      raise ValueError(f'{cell.id}: forma de viewed_surfaces incorrecta.')
    for j, value in enumerate(viewed):
      if value in special:
        labels[i, j] = special[value]
      elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and 0 <= value < n_cells:
        labels[i, j] = value
      else:
        raise ValueError(f'{cell.id}: etiqueta de visibilidad inválida: {value!r}.')
    numeric(cell.weights_sky_patches, (sky,), f'{cell.id}.weights_sky_patches')
    if not np.allclose(cell.weights_sky_patches, out['weights_sky_patches'][:, i], rtol=1E-9, atol=1E-8):
      raise ValueError(f'{cell.id}: pesos por celda y matriz global incoherentes.')
  out['viewed_surfaces'] = labels
  out['is_shared_wall'] = np.asarray([c.is_shared_wall for c in cells])
  if out['is_shared_wall'].dtype.kind != 'b':
    raise ValueError('is_shared_wall debe contener booleanos.')
  return out


def radiation_series(district, n_hours):
  cells, _ = cells_and_ids(district)
  return radiation_cell_series(cells, n_hours)


def radiation_cell_series(cells, n_hours):
  result = {}
  for component in RADIATION_COMPONENTS:
    name = component + '_irradiance'
    result[name] = np.stack([
      numeric(getattr(c, name)['hour'], (n_hours,), f'{c.id}.{name}') for c in cells
    ])
  for component in RADIATION_COMPONENTS[:3]:
    name = 'unoccluded_' + component + '_irradiance'
    result[name] = np.stack([
      numeric(getattr(c, name), (n_hours,), f'{c.id}.{name}') for c in cells
    ])
  return result


def radiation_metrics(district):
  cells, _ = cells_and_ids(district)
  return radiation_cell_metrics(cells)


def radiation_cell_metrics(cells):
  result = {}
  for period, shape in (('annual', ()), ('monthly', (12,))):
    for cell in cells:
      if set(cell.radiation_metrics) != {'annual', 'monthly'} or set(cell.radiation_metrics[period]) != set(METRIC_NAMES):
        raise ValueError(f'{cell.id}: claves de métricas {period} incompletas o adicionales.')
    for name in METRIC_NAMES:
      result[f'metrics.{period}.{name}'] = np.stack([
        numeric(c.radiation_metrics[period][name], shape, f'{c.id}.{period}.{name}') for c in cells
      ])
  return result


def load_numeric_reference(path, required_names):
  """Verify integrity and require an explicit, complete numeric reference."""
  path = Path(path)
  manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
  if manifest.get('format') != 'hipatia-model-reference' or manifest.get('version') != 1:
    raise ValueError('Formato de referencia numérica no compatible.')
  if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get('sha256'):
    raise ValueError(f'Checksum incorrecto en {path}.')
  with np.load(path, allow_pickle=False) as bundle:
    if set(bundle.files) != set(required_names):
      raise ValueError('Referencia numérica incompleta o con salidas adicionales.')
    arrays = {name: numeric(bundle[name], name=name, allow_bool=True) for name in bundle.files}
  return arrays, manifest
