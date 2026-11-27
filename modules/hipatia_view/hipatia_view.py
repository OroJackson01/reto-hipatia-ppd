"""
Hipatia View module for calculating viewed surfaces and view factors in urban environments.
Copyright © 2026 MMT department-University of Cadiz
Project Coder Laura Romero Rodriguez laura.romero@uca.es
Code contributors: Pilar Monsalvete pilar.monsalvete@uca.es
"""

from modules.hipatia_view.create_patches import create_patches
from modules.hipatia_view.prepare_cells import prepare_cells
from modules.hipatia_view.obstacles_precalculation import obstacles_precalculation
from modules.hipatia_view.ray_tracing import ray_tracing
from modules.hipatia_view.calculate_weights_sky_patches import calculate_weights_sky_patches
from modules.hipatia_view.calculate_view_factors import calculate_view_factors
from exports_and_plots import view_outputs


def run_hipatia_view(district, resolution, max_distance, dist_tol, vf_limit, save_view_outputs, output_path, verbose):
  """
  Geometric stage: for every urban-surface cell, work out what it sees in every patch direction (self, sky, ground
  sink, or another cell) with the transmissivity along that direction, and from that the view factors cell-to-cell,
  cell-to-sky and cell-to-sink. Nothing here depends on the weather, so the result is time-invariant.

  The six steps run in this order, each one a function in its own module:
    1. create_patches                -> district.patches_data (directions of the patches of the sphere)
    2. prepare_cells                 -> flat list of cells and parent surface of each; every cell gets its
                                        viewed_surfaces / transmissivity_patches, labelled self / sky / sink
    3. obstacles_precalculation      -> candidate obstacle cells of every origin cell (with their windows), and the
                                        shared-wall and contact cells
    4. ray_tracing                   -> overwrites the labels where a ray is blocked, and the transmissivities
    5. calculate_weights_sky_patches -> per-cell sky-patch weights, for the long-wave calculation
    6. calculate_view_factors        -> view-factor matrix, stored on district.urban_surfaces_view_factors

  :param district:     District with urban surfaces already divided in cells.
  :param resolution:   Patch resolution, one of create_patches.RESOLUTIONS.
  :param max_distance: Obstacle cells farther than this from an origin cell are ignored [m].
  :param dist_tol:     Shared-wall detection tolerance [m].
  :param vf_limit:     Minimum view-factor upper bound to keep a cell-surface pair; 0 disables the filter.
  :param save_view_outputs: If True, write the view factors, the sky-patch zenith cosines, the sky-patch weights of
                            every cell, and the label and transmissivity of every cell and patch to csv files.
  :param output_path:  Folder the csv files are written to.
  :param verbose:      If True, print the statistics of obstacles_precalculation and ray_tracing.
  """
  create_patches(district, resolution)

  cells, cell_surface = prepare_cells(district)

  candidates, shared_wall_cells, contact_cell = obstacles_precalculation(
    district, cells, cell_surface, max_distance, dist_tol, vf_limit, verbose)

  ray_tracing(district, cells, cell_surface, candidates, shared_wall_cells, contact_cell, verbose)
  del candidates  # only needed by ray tracing: freed before the view factors

  calculate_weights_sky_patches(district, cells)

  calculate_view_factors(district, cells)

  if save_view_outputs:
    view_outputs.save_view_outputs(district, output_path)
