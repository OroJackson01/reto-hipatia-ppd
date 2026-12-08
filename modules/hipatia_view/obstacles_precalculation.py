from typing import NamedTuple

import numpy as np
from helpers.geometry_helper import wn_PnPoly_vectorized, _point_to_triangle_distances, _point_to_segment_distances
from helpers.utils import format_percentage


class CellCandidates(NamedTuple):
  """
  Candidate obstacle cells of one origin cell, each with the angular window (inclination and azimuth) that it
  occupies as seen from the centroid of the origin cell: ray_tracing uses the window to select the patch directions
  that the cell can intercept. All the arrays have one value per candidate cell.
  """
  cells: np.ndarray    # int32: index of each candidate obstacle cell
  min_inc: np.ndarray  # float32: elevation bounds of its window
  max_inc: np.ndarray
  az_min: np.ndarray   # float32: azimuth bounds of its window
  az_max: np.ndarray
  az_wrap: np.ndarray  # bool: the azimuth window is the arc through North, outside [az_min, az_max]


def obstacles_precalculation(district, cells, cell_surface, max_distance, dist_tol, vf_limit, verbose):
  """
  Precompute, before ray tracing, which obstacle cells each origin cell has to be tested against, and the angular
  window of each of them.

  Filters, numbered as in the statistics. On the origin cells: F1 shared walls, which ray tracing does not trace, so
  they get no candidates. On the pairs of cells: F2.1 same surface, F2.2 mutual visibility of the surfaces, F2.3
  distance limit, F2.4 mutual visibility of the cells, F2.5 fully covered shared-wall cells, F2.6 view-factor bound,
  F2.7 touching surfaces and opaque contact cells (the touching surface is not a candidate, and nothing is if the
  contact cell is opaque).
  The candidates are stored per origin cell (see CellCandidates), so memory grows with the candidate pairs, not
  with n_cells². They are returned in a separate list, not stored on the cells: only ray tracing needs them, so
  run_hipatia_view frees the list right after it, while anything stored on the cells would stay in memory until
  the end of the pipeline.

  :param district:     District with urban surfaces already divided in cells.
  :param cells:        Flat list of every urban surface's cells, from prepare_cells.
  :param cell_surface: (n_cells,) index of the parent surface of each cell, from prepare_cells.
  :param max_distance: Obstacle cells farther than this from an origin cell are ignored [m].
  :param dist_tol:     Shared-wall detection tolerance [m], much smaller than max_distance.
  :param vf_limit:     Minimum view-factor upper bound to keep a pair; 0 disables the filter.
  :param verbose:      If True, print filter statistics.
  :return: candidates ((n_cells,) list: CellCandidates of each origin cell, empty for a cell that is not traced),
           shared_wall_cells ((n_cells,) bool) and contact_cell ((n_cells,) int32: cell covering it, -1 if none)
  """

  urban_surfaces = district.urban_surfaces
  n_surfaces = len(urban_surfaces)

  # ── Surface centroids, normals and vertices ─────────────────────────────────────────
  surface_centroids = np.array([surface.centroid for surface in urban_surfaces])  # (n_surfaces, 3)
  surface_normals = np.array([surface.normal for surface in urban_surfaces])  # (n_surfaces, 3)
  surface_vertices = [np.asarray(surface.vertices, dtype=float) for surface in urban_surfaces]

  # ── Collect per-cell centroids, normals and vertices ─────────────────────
  flat_cells = cells
  cell_parent_indices = np.asarray(cell_surface)
  n_cells = len(flat_cells)
  cell_centroids = np.array([c.perimeter_polygon.center_of_gravity for c in flat_cells], dtype=float)
  cell_normals = np.array([c.perimeter_polygon.normal for c in flat_cells], dtype=float)
  cell_vertices = [np.asarray(c.perimeter_polygon.coordinates, dtype=float) for c in flat_cells]

  # Radius of the ball around the centroid that contains the whole cell. It lets a cell be discarded
  # without computing anything else: its nearest point is at least (centroid distance - radius) away.
  cell_radii = np.array([np.linalg.norm(v - o, axis=1).max() for v, o in zip(cell_vertices, cell_centroids)])
  cell_radii = cell_radii * (1 + 1e-9) + 1e-9
  # A cell whose polygon could not be triangulated has no usable centroid: it takes part in no pair.
  cell_is_valid = np.isfinite(cell_centroids).all(axis=1) & np.isfinite(cell_radii)

  # ── F2.1 Same surface: a flat surface cannot block its own cells, so a surface is never paired with itself ──
  self_mask = np.eye(n_surfaces, dtype=bool)  # (n_surfaces, n_surfaces), True on the diagonal

  # ── F2.2 Mutual visibility of the surfaces ────────────────────────────────────
  # The signed distance of a vertex v to the plane of surface k is (v - C_k) . n_k = v . n_k - C_k . n_k.
  # max_side[s, k] / min_side[s, k]: largest / smallest signed distance of a vertex of surface s to the plane of
  # surface k. The signed distance varies linearly along a flat surface, so every point of s lies between the two.
  plane_offset = np.einsum('kl,kl->k', surface_centroids, surface_normals)  # C_k . n_k, (n_surfaces,)
  max_side = np.empty((n_surfaces, n_surfaces))
  min_side = np.empty((n_surfaces, n_surfaces))
  for s, vertices in enumerate(surface_vertices):
    # distance of every vertex of s (rows) to the plane of every surface (columns), largest and smallest per plane
    side = vertices @ surface_normals.T - plane_offset
    max_side[s] = side.max(axis=0)
    min_side[s] = side.min(axis=0)
  # A point is in front of a plane only if it is farther than plane_tol from it. A point that lies on the plane
  # can only be reached by a ray running along it, which carries no radiation.
  plane_tol = 1e-5  # [m]
  # origin_sees_obstacle: True if at least one vertex of the obstacle is in front of the origin's plane
  origin_sees_obstacle = max_side.T > plane_tol  # (n_surfaces, n_surfaces)
  # obstacle_sees_origin: True if at least one vertex of the origin is in front of the obstacle's plane. An obstacle
  # is the face of a closed solid (or the terrain), so a ray can only hit it from the front.
  obstacle_sees_origin = max_side > plane_tol  # (n_surfaces, n_surfaces)
  # Mutual visibility: both surfaces must be able to "see" each other.
  visibility_mask = origin_sees_obstacle & obstacle_sees_origin

  # ── Shared-wall candidates at surface level ────────────────────────────────
  # A shared wall can fail the visibility check (its vertices lie on or just behind the plane of the other
  # surface), but its cell distances are needed to detect it, so the pair must not be filtered out before the
  # cell-to-cell pass. A cell of the origin surface i can only be a shared wall with the obstacle j if j has a
  # nearly opposite normal (dot < -0.99, normals within 8.1 deg of opposite) and some point of j lies closer than
  # dist_tol to the plane of i (where the centroid of the cell lies): neither all of j more than dist_tol
  # behind that plane, nor all of it more than dist_tol in front of it.
  shared_wall_candidate_surfaces = (((surface_normals @ surface_normals.T) < -0.99)
                                    & (max_side.T > -dist_tol) & (min_side.T < dist_tol))  # (n_surfaces, n_surfaces)
  del max_side, min_side

  # ── Surface pairs to compare cell by cell ───────────────────────────────────────
  # Only the cells of these pairs of surfaces are compared in the cell-to-cell pass, so that no time is spent on
  # pairs of cells that cannot matter: two different surfaces (F2.1) that are mutually visible (F2.2), or that may
  # hold a shared wall or a contact (their cells are then compared only to detect it).
  compare_surfaces = ~self_mask & (visibility_mask | shared_wall_candidate_surfaces)  # (n_surfaces, n_surfaces)

  # ── Cell-to-cell pass ───────────────────────────────────────────────────────────
  # For each obstacle cell, the origin cells of the surfaces it is compared with whose centroid lies inside its
  # bounding ball. For each of these pairs, the exact distance from the origin centroid to the nearest point of the
  # obstacle cell, which decides two things:
  #   - whether the origin cell lies against the obstacle cell (shared walls and contact cells, after the pass);
  #   - for the pairs of mutually visible surfaces, whether the obstacle cell is within max_distance (F2.3). Only
  #     these pairs are stored, with the angular window of the obstacle cell and whether it is in front of the origin
  #     cell (F2.4), in the cc_* lists (one value per pair, concatenated after the loops).
  cc_origin, cc_obstacle, cc_in_front = [], [], []
  cc_min_inc, cc_max_inc, cc_az_min, cc_az_max, cc_az_wrap = [], [], [], [], []
  against_origin, against_obstacle, against_distance = [], [], []

  for obs_surf_idx in range(n_surfaces):
    obs_cell_global_indices = np.where(cell_parent_indices == obs_surf_idx)[0]
    if len(obs_cell_global_indices) == 0:
      continue

    # Origin cells of this obstacle surface: those of the surfaces it is compared with
    surface_origins = np.flatnonzero(compare_surfaces[cell_parent_indices, obs_surf_idx] & cell_is_valid)
    if len(surface_origins) == 0:
      continue
    obstacle_normal = surface_normals[obs_surf_idx]

    for obs_global_idx in obs_cell_global_indices:
      if not cell_is_valid[obs_global_idx]:
        continue
      obs_cell_obj = flat_cells[obs_global_idx]
      verts = cell_vertices[obs_global_idx]  # (V, 3)
      verts_xy = verts[:, :2]  # (V, 2)

      # Of those, only the origin cells whose centroid lies inside the bounding ball of the obstacle cell: closer
      # than max_distance + r_k to its centroid. The others cannot have any point of the cell within max_distance.
      to_origin = cell_centroids[surface_origins] - cell_centroids[obs_global_idx]
      centroid_distance = np.sqrt(np.einsum('ij,ij->i', to_origin, to_origin))
      orig_indices = surface_origins[centroid_distance < max_distance + cell_radii[obs_global_idx]]
      if len(orig_indices) == 0:
        continue

      origins = cell_centroids[orig_indices]  # (m, 3)
      origins_xy = origins[:, :2]  # (m, 2)

      # ── Cell-to-cell distance (origin centroid → nearest point on obs cell) ──
      # Vectorised over all m origin cells; minimum taken across triangles.
      min_dist_arr = np.full(len(orig_indices), np.inf, dtype=float)
      for tri in obs_cell_obj.perimeter_polygon.triangles:
        vertex_a = np.asarray(tri.coordinates[0], dtype=float)
        vertex_b = np.asarray(tri.coordinates[1], dtype=float)
        vertex_c = np.asarray(tri.coordinates[2], dtype=float)
        triangle_distances = _point_to_triangle_distances(origins, vertex_a, vertex_b, vertex_c)
        min_dist_arr = np.minimum(min_dist_arr, triangle_distances)

      # ── Origin cells lying against the obstacle cell ──
      # Normals nearly opposite (within 8.1 deg), origin centroid closer than dist_tol to the plane of the obstacle,
      # and the foot of the perpendicular from the centroid on the obstacle cell, so that its distance to the cell
      # equals the gap to the plane. The shared walls and the contact cells are decided from these pairs after the pass.
      plane_gap = np.abs((origins - surface_centroids[obs_surf_idx]) @ obstacle_normal)  # (m,)
      in_plane_offset = np.sqrt(np.maximum(min_dist_arr ** 2 - plane_gap ** 2, 0.0))
      is_against = ((cell_normals[orig_indices] @ obstacle_normal < -0.99) & (plane_gap < dist_tol)
                    & (in_plane_offset < plane_tol))
      if np.any(is_against):
        against_origin.append(orig_indices[is_against])
        against_obstacle.append(np.full(int(is_against.sum()), obs_global_idx))
        against_distance.append(min_dist_arr[is_against])

      # ── Distance limit (F2.3), only for the pairs of mutually visible surfaces (F2.2) ──
      # The other pairs were only compared to detect the shared walls and the contacts.
      within = (min_dist_arr < max_distance) & visibility_mask[cell_parent_indices[orig_indices], obs_surf_idx]
      if not np.any(within):
        continue
      orig_indices, origins, origins_xy = orig_indices[within], origins[within], origins_xy[within]

      obstacle_max_z = verts[:, 2].max()
      obstacle_min_z = verts[:, 2].min()

      # Vertex vectors: (m, V, 3)
      vert_vecs = verts[np.newaxis, :, :] - origins[:, np.newaxis, :]

      # Obstacle cell in front of the origin cell (used by F2.4): at least one of its vertices is in front of the
      # plane of the origin cell, which goes through the origin centroid
      in_front = np.einsum('mvl,ml->mv', vert_vecs, cell_normals[orig_indices]).max(axis=1)
      in_front = in_front > plane_tol  # (m,)

      # Azimuth of each vertex seen from each origin, clockwise from North (methodology: phi_c,v): (m, V)
      vertex_azimuth = (np.pi / 2 - np.arctan2(vert_vecs[..., 1], vert_vecs[..., 0])) % (2 * np.pi)

      # Footprint containment: point-in-polygon test (vectorized). Needed by the elevation bounds below, since the
      # obstacle cell can then be straight above or below the origin
      inside = wn_PnPoly_vectorized(origins_xy, verts_xy)

      # Horizontal distances to the obstacle cell (methodology: d_near, d_far).
      # d_near: on each edge, from V_m to V_m+1, the foot of the perpendicular from the origin P is at position
      # s_m = (P - V_m) . (V_m+1 - V_m) / |V_m+1 - V_m|^2 along it (0 at V_m, 1 at V_m+1); it is limited to [0, 1], so
      # that a foot beyond an end is moved to that end, and the distance to that point is the distance to the edge.
      # d_near is the shortest of these distances over the edges.
      next_verts_xy = np.roll(verts_xy, -1, axis=0)  # V_m+1 of each edge, (V, 2)
      edges_xy = next_verts_xy - verts_xy  # V_m+1 - V_m, (V, 2)
      origin_from_start = origins_xy[:, np.newaxis, :] - verts_xy[np.newaxis, :, :]  # P - V_m, (m, V, 2)
      edge_length_sq = np.maximum(np.sum(edges_xy ** 2, axis=1), 1e-12)  # |V_m+1 - V_m|^2, (V,)
      s_m = np.clip(np.einsum('mvi,vi->mv', origin_from_start, edges_xy) / edge_length_sq, 0.0, 1.0)  # (m, V)
      nearest_xy = verts_xy[np.newaxis, :, :] + s_m[:, :, np.newaxis] * edges_xy[np.newaxis, :, :]  # (m, V, 2)
      edge_distance_xy = np.hypot(origins_xy[:, np.newaxis, 0] - nearest_xy[:, :, 0],
                                  origins_xy[:, np.newaxis, 1] - nearest_xy[:, :, 1])  # (m, V)
      d_near = np.maximum(edge_distance_xy.min(axis=1), 1e-12)  # (m,)
      # d_far: the farthest point of the footprint is always a vertex
      d_far = np.maximum(np.hypot(vert_vecs[..., 0], vert_vecs[..., 1]).max(axis=1), 1e-12)  # (m,)

      # Heights of the top and bottom of the obstacle cell relative to the origin (methodology: dz_top, dz_bot)
      dz_top = obstacle_max_z - origins[:, 2]  # (m,)
      dz_bot = obstacle_min_z - origins[:, 2]  # (m,)

      # Elevation bounds, origin outside the footprint: the nearest or the farthest horizontal distance, depending on
      # whether the top (or bottom) is above or below the origin
      max_inc_out = np.where(dz_top > 0, np.arctan(dz_top / d_near), np.arctan(dz_top / d_far))
      min_inc_out = np.where(dz_bot < 0, np.arctan(dz_bot / d_near), np.arctan(dz_bot / d_far))

      # Elevation bounds, origin inside the footprint: the nearest horizontal distance is zero
      max_inc_in = np.where(dz_top > 0, np.pi / 2, np.arctan(dz_top / d_far))
      min_inc_in = np.where(dz_bot < 0, -np.pi / 2, np.arctan(dz_bot / d_far))

      max_inc_arr = np.where(inside, max_inc_in, max_inc_out)
      min_inc_arr = np.where(inside, min_inc_in, min_inc_out)

      # Azimuth window: the smallest arc that contains the azimuths of all the vertices. It is the rest of the circle
      # once its largest empty part is removed, the largest gap between consecutive vertex azimuths (largest-gap
      # method). Unlike the smallest and largest azimuth, this also works when the vertices straddle North, and for a
      # concave cell, which can be seen under more than half of the circle.
      # 1. Sort the azimuths of the vertices
      sorted_azimuth = np.sort(vertex_azimuth, axis=1)  # (m, V)
      n_v = sorted_azimuth.shape[1]
      # 2. Gaps between consecutive azimuths: the V - 1 between neighbours, and the last one, from the last azimuth back
      #    to the first through North
      gap_through_north = sorted_azimuth[:, 0] + 2 * np.pi - sorted_azimuth[:, -1]  # (m,)
      gaps = np.concatenate([np.diff(sorted_azimuth, axis=1), gap_through_north[:, None]], axis=1)  # (m, V)
      # 3. The largest gap
      rows = np.arange(len(orig_indices))
      largest = np.argmax(gaps, axis=1)  # position of the largest gap, (m,)
      largest_gap = gaps[rows, largest]  # its size, (m,)
      # 4. The window is the rest of the circle:
      largest_through_north = largest == n_v - 1
      gap_start = sorted_azimuth[rows, np.minimum(largest, n_v - 2)]
      gap_end = sorted_azimuth[rows, np.minimum(largest + 1, n_v - 1)]
      #    Full circle if no gap is larger than pi. This already happens when the origin is inside the footprint: every
      #    gap is then crossed by an edge, and an edge covers less than pi. The inside flag, computed for the elevation
      #    bounds, only forces the safe answer when the origin lies exactly on an edge, where rounding decides.
      full_circle = inside | (largest_gap <= np.pi)
      az_min_arr = np.where(full_circle, 0.0, np.where(largest_through_north, sorted_azimuth[:, 0], gap_start))
      az_max_arr = np.where(full_circle, 2 * np.pi, np.where(largest_through_north, sorted_azimuth[:, -1], gap_end))

      cc_origin.append(orig_indices.astype(np.int32))
      cc_obstacle.append(np.full(len(orig_indices), obs_global_idx, dtype=np.int32))
      cc_in_front.append(in_front)

      # Angular windows of these pairs. The wrap flag is decided first, from the float64 bounds: in float32,
      # 2 pi is slightly larger, and the full circle (0, 2 pi) would no longer be recognised.
      cc_az_wrap.append(((az_max_arr - az_min_arr) > np.pi) & ~((az_min_arr == 0.0) & (az_max_arr == 2 * np.pi)))
      cc_az_min.append(az_min_arr.astype(np.float32))
      cc_az_max.append(az_max_arr.astype(np.float32))
      cc_min_inc.append(min_inc_arr.astype(np.float32))
      cc_max_inc.append(max_inc_arr.astype(np.float32))

  cc_origin = np.concatenate(cc_origin + [np.zeros(0, dtype=np.int32)])
  cc_obstacle = np.concatenate(cc_obstacle + [np.zeros(0, dtype=np.int32)])
  cc_in_front = np.concatenate(cc_in_front + [np.zeros(0, dtype=bool)])
  cc_min_inc = np.concatenate(cc_min_inc + [np.zeros(0, dtype=np.float32)])
  cc_max_inc = np.concatenate(cc_max_inc + [np.zeros(0, dtype=np.float32)])
  cc_az_min = np.concatenate(cc_az_min + [np.zeros(0, dtype=np.float32)])
  cc_az_max = np.concatenate(cc_az_max + [np.zeros(0, dtype=np.float32)])
  cc_az_wrap = np.concatenate(cc_az_wrap + [np.zeros(0, dtype=bool)])
  n_cc = len(cc_origin)

  # Sort the cell-cell pairs by origin cell, then by obstacle cell, so that the candidates of each origin cell are
  # consecutive. Cells are numbered surface by surface, so the obstacle cells of each surface are consecutive too.
  order = np.argsort(cc_origin.astype(np.int64) * n_cells + cc_obstacle, kind='stable')
  cc_origin = cc_origin[order]
  cc_obstacle = cc_obstacle[order]
  cc_in_front = cc_in_front[order]
  cc_min_inc = cc_min_inc[order]
  cc_max_inc = cc_max_inc[order]
  cc_az_min = cc_az_min[order]
  cc_az_max = cc_az_max[order]
  cc_az_wrap = cc_az_wrap[order]
  del order
  cc_surface = cell_parent_indices[cc_obstacle]

  # ── Shared walls and contact cells ──────────────────────────────────────────────
  # From the pairs of an origin cell lying against an obstacle cell, found in the cell-to-cell pass. Simplifications:
  # decided at the centroid (a partly covered cell receives no radiation), and gaps narrower than dist_tol are treated
  # as closed.
  # TODO: when two-sided screens are added, two faces of the same screen must never form a shared wall.
  against_origin = np.concatenate(against_origin + [np.zeros(0, dtype=int)])
  against_obstacle = np.concatenate(against_obstacle + [np.zeros(0, dtype=int)])
  against_distance = np.concatenate(against_distance + [np.zeros(0)])
  against_surface = cell_parent_indices[against_obstacle]
  cell_tau = np.array([cell.short_wave_transmissivity for cell in flat_cells], dtype=float)  # (n_cells,)
  surface_is_opaque = np.ones(n_surfaces, dtype=bool)  # every cell of the surface has tau <= 0
  np.logical_and.at(surface_is_opaque, cell_parent_indices, cell_tau <= 0.0)
  is_against_opaque = (cell_tau[against_origin] <= 0.0) & surface_is_opaque[against_surface]

  # Shared-wall cells: lying against an obstacle cell, both opaque. They represent one side of a party wall, so they
  # are not origins (F1).
  shared_wall_cells = np.zeros(n_cells, dtype=bool)
  shared_wall_cells[against_origin[is_against_opaque]] = True

  # Fully covered shared-wall cells: every vertex of the cell lies against the surface it is a shared wall with
  # (closer than dist_tol to its plane, and inside its outline or less than dist_tol outside it). Only these stop
  # being obstacles (F2.5): a partly covered cell, such as a wall cell that reaches above the roof of a lower
  # building, keeps blocking the rays that reach its exposed part.
  fully_covered_cells = np.zeros(n_cells, dtype=bool)
  shared_pairs = np.unique(np.c_[against_origin, against_surface][is_against_opaque], axis=0)  # (cell, surface)
  for cell_idx, surface_idx in shared_pairs:
    normal = surface_normals[surface_idx]
    vertices = cell_vertices[cell_idx]
    is_near_plane = np.all(np.abs((vertices - surface_centroids[surface_idx]) @ normal) < dist_tol)
    # Vertices and outline in 2D, on two axes in the plane of the surface, measured from its centroid
    axis_u = np.cross(normal, [0.0, 0.0, 1.0])
    axis_u = axis_u / np.linalg.norm(axis_u) if np.linalg.norm(axis_u) > 1e-9 else np.array([1.0, 0.0, 0.0])
    axis_w = np.cross(normal, axis_u)
    vertices_2d = (vertices - surface_centroids[surface_idx]) @ np.c_[axis_u, axis_w]  # (V, 2)
    outline_2d = (surface_vertices[surface_idx] - surface_centroids[surface_idx]) @ np.c_[axis_u, axis_w]
    distance_to_outline = np.min([_point_to_segment_distances(vertices_2d, start, end)
                                  for start, end in zip(outline_2d, np.roll(outline_2d, -1, axis=0))], axis=0)
    is_covered = wn_PnPoly_vectorized(vertices_2d, outline_2d) | (distance_to_outline < dist_tol)
    if is_near_plane and np.all(is_covered):
      fully_covered_cells[cell_idx] = True

  # Contact cells. A cell lying against an obstacle cell with at least one of the two semi-transparent is not a shared
  # wall: it receives radiation through the semi-transparent surface. Ray tracing cannot find that surface, which
  # touches the origin (its window is flat and the hit would be at distance 0), so the obstacle cell under the
  # centroid, the nearest one, is stored as the contact cell: ray tracing labels every patch of the origin cell with
  # it, at distance 0, and multiplies their transmissivity by its tau. The whole touching surface is then not a
  # candidate obstacle for the origin cell, so that it is not counted twice when the gap is not zero, and, if the
  # contact cell is opaque, no cell is, since every ray of the origin cell stops at it (F2.7).
  is_contact = ~is_against_opaque
  contact_cell = np.full(n_cells, -1, dtype=np.int32)
  contact = np.flatnonzero(is_contact)
  contact = contact[np.lexsort((-against_obstacle[contact], -against_distance[contact]))]  # the nearest written last
  contact_cell[against_origin[contact]] = against_obstacle[contact]
  contact_surfaces = np.unique(against_origin[contact].astype(np.int64) * n_surfaces + against_surface[contact])
  contact_tau = cell_tau[np.maximum(contact_cell, 0)]
  opaque_contact_cells = (contact_cell >= 0) & (contact_tau <= 0.0) & ~shared_wall_cells  # (n_cells,)

  # ── Selection and storing of the candidates ─────────────────────────────────────
  # The cell-to-cell pass only stored pairs of cells of two different (F2.1), mutually visible (F2.2) surfaces within
  # max_distance (F2.3). A pair is a candidate if it also passes the filters below (numbered as in the statistics and
  # in the methodology).

  # F1 Origin cell is a shared wall: ray tracing does not trace it, so its candidates are not stored either
  passes_f1 = ~shared_wall_cells[cc_origin]

  # F2.4 Mutual visibility of the cells, as F2.2 for the surfaces, but seen from the centroid of the origin cell,
  # where its rays start: the centroid must be in front of the plane of the obstacle (obstacle_sees_origin of F2.2,
  # repeated for the cell), and the obstacle cell must have at least one vertex in front of the plane of the origin
  # cell (cc_in_front, from the cell-to-cell pass). Rays only leave towards the front of the origin cell (the patches
  # behind it are self), so an obstacle cell entirely behind it cannot be hit.
  obstacle_faces_origin = np.einsum('gk,gk->g', cell_centroids[cc_origin] - surface_centroids[cc_surface],
                                    surface_normals[cc_surface]) > plane_tol
  passes_f24 = obstacle_faces_origin & cc_in_front  # (n_cc,)

  # F2.5 Fully covered shared-wall cells are not obstacles (fully_covered_cells, detected above)
  passes_f25 = ~fully_covered_cells[cc_obstacle]  # (n_cc,)

  # F2.6 View-factor bound (only if vf_limit > 0): upper bound of the view factor from the centroid of the origin
  # cell to the whole obstacle surface, over the window of the surface and with cos θ = 1:
  # VF_ub = Δaz / π * (sin(inc_max) - sin(inc_min)). The pairs of an origin cell with the cells of a surface pass if
  # VF_ub >= vf_limit.
  passes_f26 = np.ones(n_cc, dtype=bool)
  if vf_limit > 0 and n_cc > 0:
    # The pairs of each origin cell with the cells of each obstacle surface are consecutive: one group per (origin
    # cell, obstacle surface)
    is_new_group = np.ones(n_cc, dtype=bool)
    is_new_group[1:] = (cc_origin[1:] != cc_origin[:-1]) | (cc_surface[1:] != cc_surface[:-1])
    group_starts = np.flatnonzero(is_new_group)
    group_sizes = np.diff(np.append(group_starts, n_cc))
    group_origin, group_surface = cc_origin[group_starts], cc_surface[group_starts]
    # Window of the obstacle surface seen from the origin centroid. Elevation bounds: the extremes of those of its
    # cells. Azimuth window: the smallest arc that contains the azimuths of all the vertices of the surface, with the
    # same largest-gap method as for the obstacle cells in the cell-to-cell pass.
    group_min_inc = np.minimum.reduceat(cc_min_inc, group_starts)
    group_max_inc = np.maximum.reduceat(cc_max_inc, group_starts)
    group_az_min = np.zeros(len(group_starts), dtype=float)
    group_az_max = np.zeros(len(group_starts), dtype=float)
    groups_by_surface = np.argsort(group_surface, kind='stable')
    surface_bounds = np.searchsorted(group_surface[groups_by_surface], np.arange(n_surfaces + 1))
    for obs_surf_idx in range(n_surfaces):
      groups = groups_by_surface[surface_bounds[obs_surf_idx]:surface_bounds[obs_surf_idx + 1]]  # with this surface
      if len(groups) == 0:
        continue
      surf_verts = surface_vertices[obs_surf_idx]  # (V, 3)
      vert_vecs = surf_verts[np.newaxis, :, :2] - cell_centroids[group_origin[groups]][:, np.newaxis, :2]  # (m, V, 2)
      vertex_azimuth = (np.pi / 2 - np.arctan2(vert_vecs[..., 1], vert_vecs[..., 0])) % (2 * np.pi)  # (m, V)
      n_v = vertex_azimuth.shape[1]
      # Same four steps as for the obstacle cells:
      # 1. Sort the azimuths of the vertices
      sorted_azimuth = np.sort(vertex_azimuth, axis=1)  # (m, V)
      # 2. Gaps between consecutive azimuths, the last one through North
      gap_through_north = sorted_azimuth[:, 0] + 2 * np.pi - sorted_azimuth[:, -1]  # (m,)
      gaps = np.concatenate([np.diff(sorted_azimuth, axis=1), gap_through_north[:, None]], axis=1)  # (m, V)
      # 3. The largest gap
      rows = np.arange(len(groups))
      largest = np.argmax(gaps, axis=1)  # position of the largest gap, (m,)
      largest_gap = gaps[rows, largest]  # its size, (m,)
      # 4. The window is the rest of the circle
      largest_through_north = largest == n_v - 1
      gap_start = sorted_azimuth[rows, np.minimum(largest, n_v - 2)]
      gap_end = sorted_azimuth[rows, np.minimum(largest + 1, n_v - 1)]
      full_circle = largest_gap <= np.pi
      group_az_min[groups] = np.where(full_circle, 0.0, np.where(largest_through_north, sorted_azimuth[:, 0], gap_start))
      group_az_max[groups] = np.where(full_circle, 2 * np.pi, np.where(largest_through_north, sorted_azimuth[:, -1], gap_end))
    # Width of the azimuth window: the full circle, an arc through North if the span exceeds pi, or the span
    az_span = group_az_max - group_az_min
    is_full_circle = (group_az_min == 0.0) & (group_az_max == 2 * np.pi)
    delta_az = np.where(is_full_circle, 2 * np.pi, np.where(az_span > np.pi, 2 * np.pi - az_span, az_span))
    delta_sin_inc = np.sin(group_max_inc.astype(float)) - np.sin(group_min_inc.astype(float))
    vf_upper_bound = np.maximum(delta_sin_inc, 0.0) * delta_az / np.pi
    passes_f26 = np.repeat(~(vf_upper_bound < vf_limit), group_sizes)

  # F2.7 Touching surfaces and opaque contact cells: the surface touching the origin cell is handled through its contact cell, so it is not a candidate;
  # if the contact cell is opaque, no cell is, since every ray of the origin cell stops at it
  passes_f27 = (~np.isin(cc_origin.astype(np.int64) * n_surfaces + cc_surface, contact_surfaces)
                & ~opaque_contact_cells[cc_origin])

  kept_cc = passes_f1 & passes_f24 & passes_f25 & passes_f26 & passes_f27  # (n_cc,)

  # Each candidate obstacle cell: its index and its angular window, already in float32 (it only selects patches).
  # An azimuth window is the interval [az_min, az_max], or, if its wrap flag is True, the arc through North outside it.
  # The kept pairs are sorted by origin cell, so the candidates of each origin cell are consecutive: each array is
  # split into one piece per origin cell, at the position where the next origin cell starts (the pieces are views of
  # the same array, not copies).
  next_origin_start = np.cumsum(np.bincount(cc_origin[kept_cc], minlength=n_cells))[:-1]  # (n_cells - 1,)
  pieces = [np.split(values[kept_cc], next_origin_start)
            for values in (cc_obstacle, cc_min_inc, cc_max_inc, cc_az_min, cc_az_max, cc_az_wrap)]
  candidates = [CellCandidates(*cell_pieces) for cell_pieces in zip(*pieces)]  # (n_cells,)

  # ── Statistics (diagnostics only) ─────────────────────────────────────────────
  # Every (origin cell, obstacle cell) pair of the district is attributed to the first filter that removes it, in the
  # order of the methodology, so that the counts add up to the total number of pairs.
  if verbose:
    other_surface = ~self_mask
    cells_per_surface = np.bincount(cell_parent_indices[~shared_wall_cells], minlength=n_surfaces)  # origin cells
    surface_size = np.bincount(cell_parent_indices, minlength=n_surfaces)  # obstacle cells of each surface
    # F1: every pair of a shared-wall origin cell. F2.1, F2.2: they depend only on the two surfaces.
    removed = [('F1', 'Origin cell is a shared wall', int(np.sum(shared_wall_cells)) * n_cells),
               ('F2.1', 'Same surface', int(cells_per_surface @ surface_size)),
               ('F2.2', 'Surfaces not mutually visible',
                int(cells_per_surface @ ((~visibility_mask & other_surface) @ surface_size)))]
    # F2.3: the pairs of mutually visible surfaces that the cell-to-cell pass did not store
    n_visible = int(cells_per_surface @ ((visibility_mask & other_surface) @ surface_size))
    passed = passes_f1.copy()
    removed.append(('F2.3', 'Obstacle cell beyond max_distance', n_visible - int(np.sum(passed))))
    # F2.4 to F2.7, in order: each counts the pairs that passed the previous ones
    for tag, name, passes in (('F2.4', 'Cells not mutually visible', passes_f24),
                              ('F2.5', 'Fully covered shared-wall cells', passes_f25),
                              ('F2.6', 'View-factor bound below vf_limit', passes_f26),
                              ('F2.7', 'Touching surfaces and opaque contact cells', passes_f27)):
      removed.append((tag, name, int(np.sum(passed & ~passes))))
      passed &= passes
    n_pairs = n_cells * n_cells
    funnel = [('', 'All pairs', n_pairs)] + removed + [('', 'Remaining for ray tracing', int(np.sum(passed)))]
    assert sum(count for _, _, count in removed) + int(np.sum(passed)) == n_pairs

    # A surface made only of shared-wall cells
    shared_wall_surfaces = np.ones(n_surfaces, dtype=bool)
    np.logical_and.at(shared_wall_surfaces, cell_parent_indices, shared_wall_cells)

    patches_data = district.patches_data
    print(f"    [obstacle_precalculation] Surfaces: {n_surfaces} ({int(np.sum(shared_wall_surfaces))} made only of "
          f"shared-wall cells); cells: {n_cells} ({int(np.sum(shared_wall_cells))} shared-wall cells, "
          f"{int(np.sum(fully_covered_cells))} of them fully covered; {int(np.sum(contact_cell >= 0))} cells with a "
          f"contact cell, {int(np.sum(opaque_contact_cells))} of them opaque)")
    print(f"    [obstacle_precalculation] Patches: {patches_data['n_patches']} ({patches_data['n_sky_patches']} sky, "
          f"{patches_data['n_patches'] - patches_data['n_sky_patches']} sink), resolution '{patches_data['resolution']}'")
    if not np.all(cell_is_valid):
      print(f"    [obstacle_precalculation] WARNING: {int(np.sum(~cell_is_valid))} cell(s) have no valid centroid "
            f"(polygon not triangulated) and are excluded from every pair")
    print(f"    [obstacle_precalculation] (origin cell, obstacle cell) pairs removed by each filter, each pair "
          f"attributed to the first one that applies:")
    for tag, name, count in funnel:
      sign = '' if name in ('All pairs', 'Remaining for ray tracing') else '-'
      print(f"      {tag:>4}  {name + ':':<48}{sign + str(count):>16}  ({format_percentage(count, n_pairs):>7})")
    print()

  return candidates, shared_wall_cells, contact_cell
