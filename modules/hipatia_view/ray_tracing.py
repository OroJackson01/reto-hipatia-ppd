import numpy as np
from helpers.utils import format_percentage


def ray_tracing(district, cells, cell_surface, candidates, shared_wall_cells, contact_cell, verbose):
  """
  Cast a ray from the centroid of every origin cell along the direction of every patch, and record for the patch what
  the ray hits first (its label: the nearest cell it meets) and how much radiation passes along it (its
  transmissivity: the product of the transmissivities of every surface it crosses). The patches behind the plane of
  the cell (self) are not traced, and a ray that meets nothing keeps the label given by prepare_cells (sky or sink).
  Only the candidate obstacle cells of the origin cell are checked, and for each of them only the patches inside its
  angular window. They are all checked at once, with array operations, so the only loop is over the origin cells.
  Updates cell.viewed_surfaces and cell.transmissivity_patches in place for every cell in cells, and flags the
  shared-wall cells (cell.is_shared_wall).

  Filters: F1 origin cell is a shared wall (not traced), F2 candidate obstacle cells (from obstacles_precalculation,
  filters F2.1 to F2.7), F3 cell windows (only the patches inside the angular window of each candidate cell).

  :param district:          District with urban surfaces and patches_data already calculated.
  :param cells:             Flat list of every urban surface's cells, from prepare_cells.
  :param cell_surface:      (n_cells,) index of the parent surface of each cell, from prepare_cells.
  :param candidates:        (n_cells,) CellCandidates of each origin cell, from obstacles_precalculation.
  :param shared_wall_cells: (n_cells,) bool, from obstacles_precalculation.
  :param contact_cell:      (n_cells,) int32: contact cell of each cell, the cell it lies against under its centroid,
                            -1 if none, from obstacles_precalculation.
  :param verbose:           If True, print the statistics of F3 (those of F1 and F2 are printed by
                            obstacles_precalculation).
  """

  # ── Preparations, shared by all the origin cells ──────────────────────────
  urban_surfaces = district.urban_surfaces
  a_all = district.patches_data['a_all']  # (n_patches, 3) unit direction of every patch
  cell_surface = np.asarray(cell_surface)
  n_patches = len(a_all)
  n_cells = len(cells)
  n_surfaces = len(urban_surfaces)

  # Planes of the surfaces: the points x of the plane of surface j satisfy x . n_j = plane_offset[j], with
  # plane_offset[j] = C_j . n_j. All the cells of a surface lie in its plane, so the crossing of a ray with any of them
  # is computed with that plane.
  surface_normals = np.array([surface.normal for surface in urban_surfaces])  # (n_surfaces, 3)
  plane_offset = np.einsum('kl,kl->k', np.array([surface.centroid for surface in urban_surfaces]), surface_normals)

  # Transmissivity of every cell, gathered once into an array: the transmissivity of a ray is multiplied by that of
  # every cell it crosses
  cell_tau = np.array([cell.short_wave_transmissivity for cell in cells], dtype=float)  # (n_cells,)

  # Patches (their centres, in radians) sorted into bands of equal elevation, and by azimuth inside each band, for the
  # window searches. patch_order[q] is the index, in the patch table, of the patch at sorted position q.
  patch_data = district.patches_data['patch_data']
  patch_azimuth = patch_data[:, 1]
  patch_elevation = patch_data[:, 2]
  patch_order = np.lexsort((patch_azimuth, patch_elevation))
  sorted_elevation = patch_elevation[patch_order]
  band_start = np.flatnonzero(np.r_[True, np.diff(sorted_elevation) != 0])  # first sorted position of each band
  band_end = np.r_[band_start[1:], n_patches]  # first sorted position after each band
  band_elevation = sorted_elevation[band_start]  # increasing
  band_key = np.repeat(np.arange(len(band_start)), band_end - band_start) * 10.0 + patch_azimuth[patch_order]

  # Triangles of every cell, for the point-in-cell check: first vertex a, edges u = b - a and v = c - a, and the
  # barycentric constants uu, uv, vv and D = uu vv - uv², padded to the largest number of triangles (padding invalid)
  cell_triangles = [np.array([t.coordinates for t in cell.perimeter_polygon.triangles], dtype=float).reshape(-1, 3, 3)
                    for cell in cells]
  n_tri_max = max(len(t) for t in cell_triangles)
  tri_vertex = np.zeros((n_cells, n_tri_max, 3))
  tri_edge_u = np.zeros((n_cells, n_tri_max, 3))
  tri_edge_v = np.zeros((n_cells, n_tri_max, 3))
  tri_valid = np.zeros((n_cells, n_tri_max), dtype=bool)
  for k, triangles in enumerate(cell_triangles):
    tri_vertex[k, :len(triangles)] = triangles[:, 0]
    tri_edge_u[k, :len(triangles)] = triangles[:, 1] - triangles[:, 0]
    tri_edge_v[k, :len(triangles)] = triangles[:, 2] - triangles[:, 0]
    tri_valid[k, :len(triangles)] = True
  tri_uu = np.einsum('ktl,ktl->kt', tri_edge_u, tri_edge_u)
  tri_uv = np.einsum('ktl,ktl->kt', tri_edge_u, tri_edge_v)
  tri_vv = np.einsum('ktl,ktl->kt', tri_edge_v, tri_edge_v)
  tri_denominator = tri_uu * tri_vv - tri_uv * tri_uv  # determinant of the system, Cramer's rule
  tri_valid &= np.abs(tri_denominator) >= 1e-10  # degenerate triangles are invalid too
  tri_denominator[~tri_valid] = 1.0

  # Tolerances of the window check (F3) and the point-in-cell check. A ray aimed exactly at an edge shared by two cells
  # gets, through rounding, a coordinate such as -2e-16 instead of 0 in both, and would slip between them. The
  # tolerances only absorb such rounding errors: they are far too small to enlarge the cells or the windows.
  frustum_angular_tolerance = 1e-6  # [rad], above the rounding of the windows stored in single precision (2.4e-7)
  triangle_edge_tolerance = 1e-7  # barycentric, 0.5 micrometre on a 5 m cell, above rounding with large coordinates

  # ── Statistics counters ───────────────────────────────────────────────────
  n_candidates = 0  # candidate (origin cell, obstacle cell) pairs, from obstacles_precalculation
  n_candidates_in_window = 0  # of those, with at least one patch inside the window of the cell (F3)
  n_checks = 0  # (origin cell, obstacle cell, patch) checks: crossing point inside the cell?
  n_hits = 0  # checks that hit, one per ray and surface

  for origin_idx in range(n_cells):
    cell = cells[origin_idx]
    labels = cell.viewed_surfaces
    tau = cell.transmissivity_patches

    # F1 Origin cell is a shared wall: it is not exposed, so it sees nothing
    if shared_wall_cells[origin_idx]:
      cell.is_shared_wall = True
      labels[:] = None
      tau[:] = 0
      continue

    is_front = labels != "self"  # patches in front of the origin cell

    # Contact cells: a surface touching the origin cell, with at least one of the two semi-transparent. Every ray
    # crosses it at once: it is the label of every patch, at distance 0, and multiplies its transmissivity.
    has_contact = contact_cell[origin_idx] >= 0
    if has_contact:
      touching = int(contact_cell[origin_idx])
      labels[is_front] = touching
      tau[is_front] = tau[is_front] * cell_tau[touching]

    # F2 Candidate obstacle cells, from obstacles_precalculation, with their windows
    cell_candidates = candidates[origin_idx]
    n_candidates += len(cell_candidates.cells)
    if len(cell_candidates.cells) == 0:
      continue
    min_inc, max_inc, az_min, az_max, az_wrap = (cell_candidates.min_inc, cell_candidates.max_inc, cell_candidates.az_min,
                                                 cell_candidates.az_max, cell_candidates.az_wrap)

    # F3 Cell windows: the (candidate cell, patch) pairs whose patch lies inside the window of the cell. The elevation
    # window covers a run of consecutive bands; in each of them, the azimuth window covers one run of patches, or two
    # if the window is the arc through North.
    tol = frustum_angular_tolerance
    first_band = np.searchsorted(band_elevation, min_inc - tol, 'left')
    n_bands_in = np.searchsorted(band_elevation, max_inc + tol, 'right') - first_band
    run_row = np.repeat(np.arange(len(cell_candidates.cells)), n_bands_in)  # one run per (candidate, band) pair
    # The bands of each candidate, first_band to first_band + n_bands_in - 1, listed without a loop (same method as
    # for the sorted positions of the runs, below)
    band_offset = np.cumsum(n_bands_in) - n_bands_in
    band = np.repeat(first_band - band_offset, n_bands_in) + np.arange(n_bands_in.sum())
    start, end = band_start[band], band_end[band]
    key_min = band * 10.0 + az_min[run_row]
    key_max = band * 10.0 + az_max[run_row]
    wrap = az_wrap[run_row]
    # Every (candidate, band) pair gets two runs of sorted positions, run 1 and run 2, each [start, end):
    #   plain window [az_min, az_max] (wrap False): run 1 from az_min to az_max; run 2 empty (0 to 0)
    #   arc through North (wrap True): run 1 from the start of the band to az_min, run 2 from az_max to the end of
    #   the band (run 2 starts where run 1 ends at the earliest, so they never overlap)
    run1_start = np.where(wrap, start, np.maximum(np.searchsorted(band_key, key_min - tol, 'left'), start))
    run1_end = np.minimum(np.searchsorted(band_key, np.where(wrap, key_min + tol, key_max + tol), 'right'), end)
    run2_start = np.where(wrap, np.maximum(np.searchsorted(band_key, key_max - tol, 'left'), run1_end), 0)
    run2_end = np.where(wrap, end, 0)
    # All the runs together (an empty run, or one with no patch inside, has length 0)
    run_start = np.r_[run1_start, run2_start]
    run_length = np.maximum(np.r_[run1_end, run2_end] - run_start, 0)
    # Runs expanded into (candidate, patch) pairs, without a loop.
    pair_row = np.repeat(np.r_[run_row, run_row], run_length)  # candidate of each pair
    offset = np.cumsum(run_length) - run_length  # place in the output of the first pair of each run
    sorted_position = np.repeat(run_start - offset, run_length) + np.arange(run_length.sum())
    pair_patch = patch_order[sorted_position]  # patch of each pair
    # Only the patches in front of the origin cell (not self)
    in_front = is_front[pair_patch]
    pair_row, pair_patch = pair_row[in_front], pair_patch[in_front]
    if verbose:
      n_candidates_in_window += np.count_nonzero(np.bincount(pair_row, minlength=len(cell_candidates.cells)))
    if len(pair_row) == 0:
      continue

    # Plane crossing: distance t along the ray to the plane of the surface of the obstacle cell. Only the rays that
    # travel towards the front of the plane (a . n < 0) reach it.
    obstacle = cell_candidates.cells[pair_row]
    surface = cell_surface[obstacle]
    normal = surface_normals[surface]
    a_dot_n = np.einsum('pl,pl->p', a_all[pair_patch], normal)
    towards = a_dot_n < -1e-10
    obstacle, surface, pair_patch = obstacle[towards], surface[towards], pair_patch[towards]
    origin = np.asarray(cell.perimeter_polygon.center_of_gravity, dtype=float)
    h = normal[towards] @ origin - plane_offset[surface]  # distance from the centroid to the plane, > 0 (F2.4)
    t = h / -a_dot_n[towards]
    n_checks += len(t)

    # Point in cell: whether the crossing point lies inside one of the triangles of the obstacle cell
    point = origin + t[:, np.newaxis] * a_all[pair_patch]
    w = point[:, np.newaxis, :] - tri_vertex[obstacle]
    wu = np.einsum('ptl,ptl->pt', w, tri_edge_u[obstacle])
    wv = np.einsum('ptl,ptl->pt', w, tri_edge_v[obstacle])
    r = (tri_vv[obstacle] * wu - tri_uv[obstacle] * wv) / tri_denominator[obstacle]
    s = (tri_uu[obstacle] * wv - tri_uv[obstacle] * wu) / tri_denominator[obstacle]
    inside = (tri_valid[obstacle] & (r >= -triangle_edge_tolerance) & (s >= -triangle_edge_tolerance)
              & (r + s <= 1 + triangle_edge_tolerance)).any(axis=1)
    obstacle, surface, pair_patch, t = obstacle[inside], surface[inside], pair_patch[inside], t[inside]

    # One hit per ray and surface: a ray crosses a flat surface only once, so when two cells of the same surface
    # contain the crossing point (on their shared edge), only the first one is kept
    _, first_hit = np.unique(pair_patch * n_surfaces + surface, return_index=True)
    obstacle, pair_patch, t = obstacle[first_hit], pair_patch[first_hit], t[first_hit]
    n_hits += len(t)

    # Transmissivity: multiplied by that of every surface the ray crosses
    np.multiply.at(tau, pair_patch, cell_tau[obstacle])

    # Label: the nearest hit of each ray (unless the ray starts on a contact cell, which keeps the label)
    if not has_contact and len(t) > 0:
      order = np.lexsort((t, pair_patch))  # by patch, then by distance
      is_nearest = np.r_[True, pair_patch[order][1:] != pair_patch[order][:-1]]
      nearest = order[is_nearest]
      labels[pair_patch[nearest]] = obstacle[nearest]

  # ── Statistics (diagnostics only) ─────────────────────────────────────────
  if verbose:
    n_no_window = n_candidates - n_candidates_in_window
    print(f"    [ray_tracing] Candidate (origin cell, obstacle cell) pairs, from obstacles_precalculation: {n_candidates}")
    print(f"      {'F3':>4}  {'No patch direction inside the window of the cell:':<52}{'-' + str(n_no_window):>12}  "
          f"({format_percentage(n_no_window, n_candidates)})")
    print(f"      {'':>4}  {'Checked:':<52}{n_candidates_in_window:>12}  "
          f"({format_percentage(n_candidates_in_window, n_candidates)})")
    print(f"    [ray_tracing] (origin cell, obstacle cell, patch) checks: {n_checks}, of which hits: {n_hits}")
    print()
