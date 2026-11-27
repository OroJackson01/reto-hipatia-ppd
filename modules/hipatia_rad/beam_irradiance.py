import numpy as np
import helpers.constants as cte


def calculate_beam_irradiance(mode, district, patches, solar_az, solar_elev, direct_horiz,
                                        min_solar_elevation):
    """Compute direct solar irradiance for all cells and time steps.

    Main geometry input:
      ``cell.transmissivity_patches`` with shape ``(n_patches,)`` and each
      polygon normal. The ``patches`` table has shape ``(n_patches, 4)``.
    Time-series input:
      solar azimuth/elevation and direct horizontal irradiance, all with
      ``n_timesteps`` elements.
    Output:
      ``(n_cells, n_timesteps)`` ``float32`` matrix [W/m²], as well as the
      series stored in each cell.

    ``mode`` selects how patches approximate the solar direction. The main
    workload is the product between every normal and solar direction, followed
    by the transmissivity lookup for every active time step.
    """

    # This flattening must preserve the same order used by view factors.
    urban_surfaces = district.urban_surfaces
    all_cells = []
    cell_areas = []
    for surface in urban_surfaces:
        for cell in surface.cells:
            all_cells.append(cell)
            cell_areas.append(cell.perimeter_polygon.area)

    n_cells = len(all_cells)

    # Transpose to (n_patches, n_cells) to select one row per solar time step.
    # transmissivity_patches is always a clean float array (set in hipatia_view).
    transmissivities = np.array([cell.transmissivity_patches for cell in all_cells], dtype=np.float32).T
    n_timesteps = len(direct_horiz)

    # Urban area (also calculated in Hipatia View -> view_factors_calculation.py)


    # Initialize arrays to store results (cells x timesteps)
    beam_irradiance = np.zeros((n_cells, n_timesteps), dtype=np.float32)
    unoccluded_beam_irradiance = np.zeros((n_cells, n_timesteps), dtype=np.float32)

    # Extract azimuth and elevation from patches array (columns 1 and 2), in radians: they are compared with
    # solar_az_rad and solar_elev_rad below
    patch_azimuths, patch_elevations = patches[:, 1], patches[:, 2]

    # Create mask for timesteps with direct_horiz <= 0
    elev_ok = np.asarray(solar_elev, dtype=float) >= min_solar_elevation
    zero_mask = (direct_horiz <= 0) | ~elev_ok
    nonzero_mask = ~zero_mask

    # Set beam_irradiance to zero for timesteps with no direct irradiance (vectorized)
    beam_irradiance[:, zero_mask] = 0

    # --- Vectorized calculation of cos_sun_cell for all cells and timesteps ---
    # Sun direction cosines for all timesteps
    solar_az_rad = np.radians(solar_az)  # (n_timesteps,)
    solar_elev_rad = np.radians(solar_elev)  # (n_timesteps,)
    cos_e_sun = np.cos(solar_elev_rad) * np.sin(solar_az_rad)  # (n_timesteps,)
    cos_z_sun = np.sin(solar_elev_rad)  # (n_timesteps,)
    cos_s_sun = -np.cos(solar_elev_rad) * np.cos(solar_az_rad)  # (n_timesteps,)
    sun_dirs = np.stack([cos_e_sun, cos_z_sun, cos_s_sun],axis=1)  # (n_timesteps, 3)

    # Cell direction cosines for all cells, taken directly from each cell's own
    # polygon normal (same source used by ray tracing and view factors) instead
    # of reconstructing it from the parent surface's azimuth/inclination, so
    # per-cell orientation can never disagree between the two.
    cell_normals_enu = np.array([cell.perimeter_polygon.normal for cell in all_cells], dtype=np.float32)
    cell_dirs = np.column_stack([
        cell_normals_enu[:, 0],
        cell_normals_enu[:, 2],
        -cell_normals_enu[:, 1],
    ])  # (n_cells, 3)

    # Compute cos_sun_cell for all (cell, timestep) pairs
    # Result: (n_cells, n_timesteps)
    cos_sun_cell = np.dot(cell_dirs, sun_dirs.T)
    cos_sun_cell = np.maximum(cos_sun_cell, 0)  # Clamp to [0, inf)

    t_idx = np.where(nonzero_mask)[0]  # active timesteps

    if mode in ('euclidean', 'angular'):
        if mode == 'euclidean':
            d_az = np.abs(patch_azimuths[None, :] - solar_az_rad[t_idx][:, None])
            d_elev = np.abs(patch_elevations[None, :] - solar_elev_rad[t_idx][:, None])
            distances = np.sqrt(d_az**2 + d_elev**2)
            idx_closest = np.argmin(distances, axis=1)  # (T,)
        else:  # 'angular'
            sun_az_rad = solar_az_rad[t_idx][:, None]  # (T, 1)
            sun_el_rad = solar_elev_rad[t_idx][:, None]
            patch_az_rad = patch_azimuths[None, :]  # (1, P)
            patch_el_rad = patch_elevations[None, :]
            cos_theta = np.sin(sun_el_rad) * np.sin(patch_el_rad) + np.cos(
                sun_el_rad) * np.cos(patch_el_rad) * np.cos(sun_az_rad - patch_az_rad)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            theta = np.arccos(cos_theta)
            idx_closest = np.argmin(theta, axis=1)  # (T,)

        occluded_all = transmissivities[idx_closest, :]  # (T, n_cells)
        sin_solar_elev = np.sin(np.radians(solar_elev[t_idx]))  # (T,)

        # Beam irradiance without considering occlusion.
        unoccluded_beam_irradiance[:, t_idx] = cos_sun_cell[:, t_idx] * direct_horiz[t_idx] / sin_solar_elev
        # Beam irradiance considering occlusion.
        beam_irradiance[:, t_idx] = unoccluded_beam_irradiance[:, t_idx] * occluded_all.T

    elif mode == 'average':
        for t in t_idx:
            higher_elev = patch_elevations[patch_elevations >= solar_elev_rad[t]].min() if np.any(
                patch_elevations >= solar_elev_rad[t]) else patch_elevations.max()
            lower_elev = patch_elevations[patch_elevations <= solar_elev_rad[t]].max() if np.any(
                patch_elevations <= solar_elev_rad[t]) else patch_elevations.min()
            patch_idx_lower_elev_higher_az = np.where((patch_elevations == lower_elev) &
                                                      (patch_azimuths >= solar_az_rad[t]))[0][0] if np.any((patch_elevations == lower_elev) &
                                                                                                    (patch_azimuths >= solar_az_rad[t])) else None
            patch_idx_lower_elev_lower_az = np.where((patch_elevations == lower_elev) &
                                                     (patch_azimuths <= solar_az_rad[t]))[0][-1] if np.any((patch_elevations == lower_elev) &
                                                                                                    (patch_azimuths <= solar_az_rad[t])) else None
            patch_idx_higher_elev_higher_az = np.where((patch_elevations == higher_elev) &
                                                       (patch_azimuths >= solar_az_rad[t]))[0][0] if np.any((patch_elevations == higher_elev) &
                                                                                                     (patch_azimuths >= solar_az_rad[t])) else None
            patch_idx_higher_elev_lower_az = np.where((patch_elevations == higher_elev) &
                                                      (patch_azimuths <= solar_az_rad[t]))[0][-1] if np.any((patch_elevations == higher_elev) &
                                                                                                     (patch_azimuths <= solar_az_rad[t])) else None
            # Vectorized occlusion for all cells (average of 4 patches)
            if patch_idx_lower_elev_higher_az is not None:
                occlusion_a = transmissivities[patch_idx_lower_elev_higher_az, :]
            else:
                occlusion_a = np.zeros(n_cells)
            if patch_idx_higher_elev_higher_az is not None:
                occlusion_b = transmissivities[patch_idx_higher_elev_higher_az, :]
            else:
                occlusion_b = np.zeros(n_cells)
            if patch_idx_higher_elev_lower_az is not None:
                occlusion_c = transmissivities[patch_idx_higher_elev_lower_az, :]
            else:
                occlusion_c = np.zeros(n_cells)
            if patch_idx_lower_elev_lower_az is not None:
                occlusion_d = transmissivities[patch_idx_lower_elev_lower_az, :]
            else:
                occlusion_d = np.zeros(n_cells)
            occluded = (occlusion_a + occlusion_b + occlusion_c +
                        occlusion_d) / 4.0  # (n_cells,)

            # Vectorized direct irradiance for all cells at timestep t
            sin_solar_elev = np.sin(np.radians(solar_elev[t]))
            # Beam irradiance without considering occlusion.
            unoccluded_beam_irradiance[:n_cells, t] = cos_sun_cell[:, t] * direct_horiz[t] / sin_solar_elev
            # Beam irradiance considering occlusion.
            beam_irradiance[:n_cells, t] = unoccluded_beam_irradiance[:n_cells, t] * occluded

    # Assign irradiance arrays to each cell object
    for cell_idx, cell in enumerate(all_cells):
        cell.beam_irradiance['hour'] = beam_irradiance[cell_idx]
        cell.unoccluded_beam_irradiance = unoccluded_beam_irradiance[cell_idx]

    return beam_irradiance
