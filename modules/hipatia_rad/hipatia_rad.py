"""
Hipatia Rad module for calculating beam, diffuse, reflected and global irradiance on urban
surfaces, plus their annual shading metrics and the district shortwave energy balance.
Copyright © 2026 MMT department-University of Cadiz
Project Coder Laura Romero Rodriguez laura.romero@uca.es
Code contributors: Pilar Monsalvete pilar.monsalvete@uca.es
"""

from modules.hipatia_rad.beam_irradiance import calculate_beam_irradiance
from modules.hipatia_rad.diffuse_irradiance import (calculate_diffuse_irradiance_isotropic,
                                                    calculate_diffuse_irradiance_anisotropic_perez)
from modules.hipatia_rad.reflected_irradiance import calculate_reflected_irradiance
from modules.hipatia_rad.global_irradiance import calculate_global_irradiance
from modules.hipatia_rad.annual_cell_shading_metrics import calculate_annual_cell_shading_metrics
from modules.hipatia_rad.energy_balance import calculate_energy_balance
from exports_and_plots.rad_outputs import save_global_irradiance_to_csv

BEAM_RADIATION_MODES = ('euclidean', 'angular', 'average')
SKY_MODELS = ('isotropic', 'anisotropic-perez')


def run_hipatia_rad(district, beam_rad_mode, sky_model, min_solar_elevation, save_global_irradiance, output_path,
                    verbose, *, perez_block_size=None, store_luminance=True):
  """
  Radiative stage: for every urban-surface cell and every timestep of the weather file, the beam, diffuse, reflected
  and global irradiance, then the annual shading metrics of every cell and the shortwave energy balance of the
  district. It needs the visibility and the view factors of run_hipatia_view.

  The six steps run in this order, each one a function in its own module, since each one reads what the previous
  ones stored on the cells:
    1. calculate_beam_irradiance             -> cell.beam_irradiance
    2. calculate_diffuse_irradiance          -> cell.diffuse_irradiance (isotropic or anisotropic-perez sky)
    3. calculate_reflected_irradiance        -> cell.reflected_irradiance (needs 1 and 2)
    4. calculate_global_irradiance           -> cell.global_irradiance, the sum of 1 to 3
    5. calculate_annual_cell_shading_metrics -> cell.radiation_metrics
    6. calculate_energy_balance              -> annual energy balance, stored on the district

  :param district:               District with urban surfaces, weather data and the results of run_hipatia_view.
  :param beam_rad_mode:          How a cell is tested against the sun direction, one of BEAM_RADIATION_MODES.
  :param sky_model:              Diffuse sky model, one of SKY_MODELS.
  :param min_solar_elevation:    Timesteps with the sun below this elevation get no beam and no diffuse irradiance [°].
  :param save_global_irradiance: If True, write the global irradiance of every cell to global_irradiance.csv.
  :param output_path:            Folder the csv file is written to.
  :param verbose:                If True, print the energy balance report.
  :param perez_block_size:       Optional hours and cells per Perez calculation block.
  :param store_luminance:        Keep the Perez sky luminance array for visualisation.
  """
  if beam_rad_mode not in BEAM_RADIATION_MODES:
    raise ValueError(f"Unknown beam_rad_mode '{beam_rad_mode}': expected one of {BEAM_RADIATION_MODES}.")
  if sky_model not in SKY_MODELS:
    raise ValueError(f"Unknown sky_model '{sky_model}': expected one of {SKY_MODELS}.")

  weather = district.boundaries_weather_data
  solar_az, solar_elev = weather['solar_az'], weather['solar_elev']
  beam_horiz, diffuse_horiz = weather['beam_horiz'], weather['diffuse_horiz']
  patches = district.patches_data['patch_data']  # (n_patches, >=4): id, azimuth [rad], elevation [rad], area_fraction
  calculate_beam_irradiance(beam_rad_mode, district, patches, solar_az, solar_elev, beam_horiz, min_solar_elevation)

  if sky_model == 'anisotropic-perez':
    calculate_diffuse_irradiance_anisotropic_perez(district, patches, diffuse_horiz, beam_horiz, solar_az, solar_elev,
                                                   min_solar_elevation, block_size=perez_block_size,
                                                   store_luminance=store_luminance)
  else:
    calculate_diffuse_irradiance_isotropic(district, diffuse_horiz, solar_elev, min_solar_elevation)

  calculate_reflected_irradiance(district)

  global_irradiance = calculate_global_irradiance(district)  # (n_cells, n_timesteps)

  calculate_annual_cell_shading_metrics(district)

  calculate_energy_balance(district, min_solar_elevation, verbose)

  if save_global_irradiance:
    save_global_irradiance_to_csv(output_path, weather['hour_year'], district.urban_surfaces, global_irradiance)
