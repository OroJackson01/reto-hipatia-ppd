import numpy as np


def calculate_weights_sky_patches(district, cells):
  """
  Compute and store, per cell, the weight of every sky patch: how much of that patch each
  cell sees, weighted by its solid angle and the cosine of incidence. Used by the long-wave
  anisotropic sky model (modules.sky_radiation_anisotropic), not by hipatia_rad. Distinct
  from calculate_view_factors, which weighs visibility toward other cells,
  sink and sky as a whole, not toward individual sky patches.

  :param district: District whose patches_data is already calculated.
  :param cells:    Flat list of every urban surface's cells, in a stable order, with
                   viewed_surfaces already computed by ray_tracing.
  """
  patches = district.patches_data['patch_data']
  a_all = district.patches_data['a_all']
  sky_mask = patches[:, 2].astype(float) > 0.0
  sky_indices = np.where(sky_mask)[0]

  patch_dirs = np.column_stack([a_all[:, 0], a_all[:, 2], -a_all[:, 1]])
  area_fraction = patches[:, 3].astype(float)
  omega_vec = area_fraction * 4.0 * np.pi

  cell_normals_enu = np.asarray([cell.perimeter_polygon.normal for cell in cells], dtype=float)
  cell_normals = np.column_stack([
    cell_normals_enu[:, 0],
    cell_normals_enu[:, 2],
    -cell_normals_enu[:, 1],
  ])
  vis_matrix = np.asarray([[v == 'sky' for v in cell.viewed_surfaces] for cell in cells], dtype=bool)

  cos_theta = np.maximum(0.0, cell_normals @ patch_dirs.T)
  sky_vis = vis_matrix & sky_mask[np.newaxis, :]
  weights = cos_theta * sky_vis.astype(float) * omega_vec[np.newaxis, :]
  weights_sky = weights[:, sky_indices].T

  for cell_idx, cell in enumerate(cells):
    cell.weights_sky_patches = weights_sky[:, cell_idx]

  district.patches_data['weights_sky_patches'] = weights_sky
  return weights_sky
