import numpy as np

from central_data_model.urban_radiation.view_factors import ViewFactors


def calculate_view_factors(district, cells):  # TODO: review possible runtime and memory improvements.
  """
  Calculate view factors between all cells, sink, and sky.
  The viewed_surfaces arrays store flat cell indices for ray-tracing hits.
  Produces a matrix of shape (n_cells, n_cells + 2) where:
    - rows: cells
    - columns: cells + sink + sky
  Stores results in district.urban_surfaces_view_factors.

  :param district: District with patches_data already calculated.
  :param cells:    Flat list of every urban surface's cells, from prepare_cells, with viewed_surfaces already
                   computed by ray_tracing.
  """
  a_all = district.patches_data['a_all']
  patches = district.patches_data['patch_data']

  n_cells = len(cells)

  # Initialize view factor matrix: rows = cells, columns = cells + sink + sky
  view_factors = np.zeros((n_cells, n_cells + 2), dtype=np.float32)

  # Extract patch area fractions for weighted contributions
  # TODO: create_patches rounds the area fractions to 6 decimals. With the exact 1 / n_patches, the sums below give a
  # sky view factor of 1.0008 for an unobstructed horizontal cell at the high resolution (1.0054 at the low one),
  # which the rounding happens to offset at the high resolution only. Normalise the cosine weights (divide by their
  # sum over the patches in front of the cell), then make the area fractions exact and update the regression values.
  patch_area_fraction = patches[:, 3]

  # Normalization factor for spherical patches (simplified from (4*np.pi*1**2)/np.pi)
  factor = 4.0

  # Process each cell as origin
  for origin_idx in range(n_cells):
    # Get viewed surfaces for this origin cell directly from the cell object
    cell_values = cells[origin_idx].viewed_surfaces
    cell_normal = np.asarray(cells[origin_idx].perimeter_polygon.normal, dtype=float)

    # Calculate cosine between cell normal and all patch directions
    cos_angles = np.maximum(np.dot(a_all, cell_normal), 0)

    # Create masks for each view type
    none_mask = cell_values == None
    self_mask = cell_values == "self"
    sink_mask = cell_values == "sink"
    sky_mask = cell_values == "sky"
    numeric_mask = ~(none_mask | self_mask | sink_mask | sky_mask)

    # Calculate contributions from cell-to-cell views
    if np.any(numeric_mask):
      numeric_values = cell_values[numeric_mask].astype(int)
      patch_contributions = factor * patch_area_fraction[numeric_mask] * cos_angles[numeric_mask]
      np.add.at(view_factors[origin_idx], numeric_values, patch_contributions)

    # Calculate sink and sky contributions
    view_factors[origin_idx, n_cells] = np.sum(
      factor * patch_area_fraction[sink_mask] * cos_angles[sink_mask])
    view_factors[origin_idx, n_cells + 1] = np.sum(
      factor * patch_area_fraction[sky_mask] * cos_angles[sky_mask])

  # Row/column of every cell, by its id (its position in cells), and 'Sink' and 'Sky' as the last two entries
  surface_index: dict[str, int] = {str(cell.id): idx for idx, cell in enumerate(cells)}
  surface_index['Sink'] = n_cells
  surface_index['Sky'] = n_cells + 1
  district.urban_surfaces_view_factors = ViewFactors(surface_index, view_factors)
