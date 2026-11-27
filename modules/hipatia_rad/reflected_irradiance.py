import numpy as np
import helpers.constants as cte


def calculate_reflected_irradiance(district):
    """Solve multiple reflections among all cells.

    For each time step, solve the linear system

    ``(I - diag(rho) @ VF) @ J = diag(rho) @ (E_beam + E_diffuse)``

    where ``rho`` is reflectivity, ``VF`` contains cell-to-cell view factors and
    ``J`` is reflected radiosity. The irradiance received by surfaces is
    ``VF @ J``. Shapes are ``VF=(N,N)`` and irradiances ``(N,T)``. C/C++ code
    must preserve the exact global cell ordering.
    """
    view_factors_obj = district.urban_surfaces_view_factors
    view_factors = view_factors_obj.values
    surface_index = view_factors_obj.surface_index

    # Build input arrays and reflectivities directly from surface cells
    direct_rows = []
    diffuse_rows = []
    reflectivities = []
    surface_ids = []
    for surface in district.urban_surfaces:
        for cell in surface.cells:
            direct_rows.append(cell.beam_irradiance['hour'])
            diffuse_rows.append(cell.diffuse_irradiance['hour'])
            reflectivities.append(cell.short_wave_reflectivity)
            surface_ids.append(cell.id)

    beam_irradiance = np.array(direct_rows, dtype=np.float32)
    diffuse_irradiance = np.array(diffuse_rows, dtype=np.float32)
    reflectivities = np.array(reflectivities, dtype=np.float32)
    n = len(reflectivities)

    # Map surface indices to get the correct rows and columns (excluding Sink and Sky)
    surface_indices = np.array([surface_index[sid] for sid in surface_ids])

    # Extract view factors matrix, excluding the sky row and column (Sink and Sky)
    vf = view_factors[np.ix_(surface_indices, surface_indices)].astype(np.float32, copy=False)

    # The system is constant across time steps; only the right-hand side changes.
    radiosity_matrix = np.eye(n, dtype=np.float32) - reflectivities[:, None] * vf

    reflected_dirdif = (beam_irradiance + diffuse_irradiance) * reflectivities[:, None]

    # Solve the system for all timesteps at once
    radiosity = np.linalg.solve(radiosity_matrix, reflected_dirdif)

    # Compute reflected irradiance for all timesteps at once
    reflected_irradiance = vf @ radiosity

    # Assign results back to each cell
    cell_idx = 0
    for surface in district.urban_surfaces:
        for cell in surface.cells:
            cell.reflected_irradiance['hour'] = reflected_irradiance[cell_idx]
            cell_idx += 1

    # Calculate unoccluded reflected irradiance from terrain only
    terrain_surface = next((s for s in district.urban_surfaces if getattr(s, 'type', None) == 'Terrain'), None)
    terrain_albedos = [float(cell.short_wave_reflectivity) for cell in terrain_surface.cells]
    terrain_reflectivity = float(np.mean(terrain_albedos))
    # Assuming all terrain cells have the same irradiance values, we take the first
    first_cell = terrain_surface.cells[0]
    terrain_ghi = (np.asarray(first_cell.unoccluded_beam_irradiance, dtype=np.float32)
                   + np.asarray(first_cell.unoccluded_diffuse_irradiance, dtype=np.float32))

    # Assign unoccluded reflected irradiance to each cell based on terrain.
    for surface in district.urban_surfaces:
        ground_view_factor = float(0.5 * (1.0 - np.cos(float(surface.normal_zenith_angle))))
        surface_unoccluded_reflected = terrain_reflectivity * terrain_ghi * ground_view_factor
        for cell in surface.cells:
            cell.unoccluded_reflected_irradiance = surface_unoccluded_reflected

    return reflected_irradiance

