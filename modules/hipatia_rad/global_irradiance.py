import numpy as np


def calculate_global_irradiance(district):
    """
    Sum the beam, diffuse and reflected components already stored in every cell.
    Stores the result in each cell and returns a (n_cells, n_timesteps) float32 array.

    :param district: District whose cells already hold the three components.

    This function introduces no new physical model; it is an element-wise
    reduction. A C/C++ port may merge it with collection of the three components
    provided that the same per-cell output is reconstructed.
    """

    cells = [cell for surface in district.urban_surfaces for cell in surface.cells]
    n_timesteps = len(cells[0].beam_irradiance['hour'])
    global_irradiance = np.zeros((len(cells), n_timesteps), dtype=np.float32)
    for cell_idx, cell in enumerate(cells):
        cell.global_irradiance['hour'] = \
            cell.beam_irradiance['hour'] + cell.diffuse_irradiance['hour'] + cell.reflected_irradiance['hour']
        global_irradiance[cell_idx] = cell.global_irradiance['hour']

    return global_irradiance
