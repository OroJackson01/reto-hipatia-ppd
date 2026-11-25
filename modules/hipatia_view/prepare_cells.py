import numpy as np


def prepare_cells(district):
  """
  Collect the cells of every urban surface into one flat list, and give each cell its two visibility arrays
  (viewed_surfaces and transmissivity_patches), set from the orientation of its surface alone: sky above the
  horizon, sink below it, and self where the surface itself blocks the patch.

  The position of a cell in the list is its index everywhere in the geometric stage: ray tracing writes it in
  viewed_surfaces when a ray hits the cell, and it is the row and column of the cell in the view-factor matrix.

  :param district: District with urban surfaces already divided in cells and with patches_data already calculated.
  :return: cells (flat list of every urban surface's cells, surface by surface) and cell_surface ((n_cells,) int:
           index of the parent surface of each cell)
  """
  urban_surfaces = district.urban_surfaces
  patches = district.patches_data['patch_data']
  beta_patches_rad = patches[:, 2]

  cells = []
  cell_surface = []
  for surface_idx, urban_surface in enumerate(urban_surfaces):
    for cell in urban_surface.cells or []:
      cells.append(cell)
      cell_surface.append(surface_idx)

  n_patches = patches.shape[0]

  # Default patch label/transmissivity, before self-obstruction: sky above the true horizon,
  # sink below it. The same for every cell, since this split depends only on the patch, not
  # on the cell's surface.
  default_viewed = np.empty(n_patches, dtype=object)
  default_viewed[:n_patches // 2] = "sky"
  default_viewed[n_patches // 2:] = "sink"

  default_transmissivity = np.zeros(n_patches, dtype=np.float32)
  default_transmissivity[:n_patches // 2] = 1.0

  # patches[:, 1] and surface.azimuth are both in radians and use the same convention, so the pi - x
  # step below (for the patches and for the surface) has no effect on the maths (it only flips the
  # sign inside a cos()). Keep it anyway: for near-vertical surfaces, tan(theta_n_rad) is huge and
  # blows up tiny floating-point rounding into a visibly different t (and so a different
  # beta_horizon_rad), so removing this step silently changes results.
  az_patches_rad = (np.pi - patches[:, 1]) % (2 * np.pi)

  # Access angle depends only on the parent surface, so compute it once per surface instead of once per cell.
  surface_self_masks = {}
  for surface_idx, surface in enumerate(urban_surfaces):
    az_surface_rad = (np.pi - surface.azimuth) % (2 * np.pi)
    theta_n_rad = surface.normal_zenith_angle
    az_diff_rad = az_patches_rad - az_surface_rad  # phi_p - phi_n

    t = np.tan(theta_n_rad) * np.cos(az_diff_rad)
    h = -t / np.sqrt(1 + t ** 2)
    beta_horizon_rad = np.arcsin(h)

    surface_self_masks[surface_idx] = beta_patches_rad < beta_horizon_rad

  # Build each cell's own viewed_surfaces / transmissivity_patches, starting from
  # the shared sky/sink defaults and overwriting the patches its own surface self-masks.
  for cell_idx, cell in enumerate(cells):
    self_mask = surface_self_masks[cell_surface[cell_idx]]

    cell.viewed_surfaces = default_viewed.copy()
    cell.viewed_surfaces[self_mask] = "self"

    cell.transmissivity_patches = default_transmissivity.copy()
    cell.transmissivity_patches[self_mask] = 0

  return cells, np.array(cell_surface, dtype=int)
