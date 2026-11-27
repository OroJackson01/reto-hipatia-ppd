"""Numeric references for scaled cases, stored in blocks of complete cell rows."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np

from practice.infrastructure.output_reference import (
  geometry_cell_details, numeric, radiation_cell_metrics, radiation_cell_series,
)


# The row block size is part of the version 1 reference layout.
ROWS_PER_BLOCK = 128


def cell_blocks(n_cells):
  for start in range(0, n_cells, ROWS_PER_BLOCK):
    yield start, slice(start, min(start + ROWS_PER_BLOCK, n_cells))


def geometry_block(cells, weights, view_factors, n_cells, n_patches):
  block = geometry_cell_details(cells, weights, n_cells, n_patches)
  block['view_factors'] = numeric(view_factors, (len(cells), n_cells + 2), 'view_factors')
  tau = np.stack([
    numeric(cell.transmissivity_patches, (n_patches,), f'{cell.id}.transmissivity')
    for cell in cells
  ])
  if np.any((tau < 0) | (tau > 1)):
    raise ValueError('La transmisividad debe estar entre 0 y 1.')
  block['transmissivity'] = tau
  return block


def radiation_block(cells, n_hours):
  return {**radiation_cell_series(cells, n_hours), **radiation_cell_metrics(cells)}


def _sha256(path):
  with path.open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


@contextmanager
def open_reference(path, **case):
  """Verify the case identity and the entire file before exposing its arrays."""
  path = Path(path)
  manifest = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
  for key, value in {'format': 'hipatia-model-reference-blocks', 'version': 1, **case}.items():
    if manifest.get(key) != value:
      raise ValueError(f'{path}: el campo de referencia {key} no coincide con el caso ejecutado.')
  if _sha256(path) != manifest.get('sha256'):
    raise ValueError(f'Checksum incorrecto en {path}.')
  with np.load(path, allow_pickle=False) as reference:
    yield reference
