"""
Outputs of the Hipatia Rad results: the global irradiance csv and the per-surface radiation curves.
Copyright © 2026 MMT department-University of Cadiz
Project Coder Laura Romero Rodriguez laura.romero@uca.es
"""

import os
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
from helpers.parallel_csv_writer import savetxt_parallel


def save_global_irradiance_to_csv(output_path, hour_year, urban_surfaces, global_irradiance):
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, 'global_irradiance.csv')

    cell_columns = [str(cell.id) for surface in urban_surfaces for cell in (surface.cells or [])]
    header = ('hour_year;' + ';'.join(cell_columns) + '\n').encode('utf-8')

    data = np.column_stack((hour_year.reshape(-1, 1), global_irradiance.T))

    savetxt_parallel(output_file, data, fmt='%.1f', delimiter=';', header_bytes=header)


def plot_rad_data(district, cell_id):
    """
    Plot the three shortwave components received by one cell over the year. The series are
    read from the cell itself, which is where the models store them.

    :param district: District whose urban surfaces carry the cell, already run by HipatiaRad.
    :param cell_id:  Id of the cell to plot.
    """

    cell = next((c for surface in district.urban_surfaces
                 for c in (surface.cells or []) if str(c.id) == str(cell_id)), None)
    if cell is None:
        raise ValueError(f"Unknown cell id '{cell_id}': no cell of the district carries it.")
    hour_year = district.boundaries_weather_data['hour_year']

    plt.ion()
    plt.figure()
    plt.plot(hour_year, cell.beam_irradiance['hour'], 'b-', label='Beam')
    plt.plot(hour_year, cell.diffuse_irradiance['hour'], 'g-', label='Diffuse')
    plt.plot(hour_year, cell.reflected_irradiance['hour'], 'r-', label='Reflected')
    plt.title(f'Solar Radiation Components for Cell {cell.id}')
    plt.xlabel('Hour of Year')
    plt.ylabel('Radiation (W/m²)')
    plt.grid(True)
    plt.legend()
    plt.ioff()  # Disable interactive mode
    plt.show()  # Block until all figures are closed
