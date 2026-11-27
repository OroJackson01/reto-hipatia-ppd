import numpy as np
import helpers.constants as cte

# Hours in each month of a non-leap year, and their total.
HOURS_PER_MONTH = [744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744]
HOURS_PER_YEAR = sum(HOURS_PER_MONTH) # The total is 8760


def calculate_annual_cell_shading_metrics(district):
    """
    Calculate annual radiation/shading metrics per cell.
    Stores in cell.radiation_metrics as:
      - 'monthly' (only when n_timesteps == HOURS_PER_YEAR)
      - 'annual' (always)

    Components:
      - beam_irradiance, diffuse_irradiance, reflected_irradiance, global_irradiance
      - BSR (Beam Shading Ratio), DSR (Diffuse Shading Ratio),
        GSR ((beam+diffuse) shading ratio), RR (Reflected shading ratio),
        SSR (Shortwave shading ratio using global_irradiance),
        beam_sun_hours
    """

    cells = [cell for surface in district.urban_surfaces for cell in (surface.cells or [])]

    for cell in cells:
        if (not hasattr(cell, 'beam_irradiance') or
                not hasattr(cell, 'diffuse_irradiance') or
                not hasattr(cell, 'reflected_irradiance') or
                not hasattr(cell, 'global_irradiance')):
            raise ValueError(
                f"Cell {cell.id} is missing irradiance arrays. "
                "Run beam, diffuse, reflected and global_irradiance calculations first."
            )

        beam = np.asarray(cell.beam_irradiance['hour'], dtype=np.float32)
        diffuse = np.asarray(cell.diffuse_irradiance['hour'], dtype=np.float32)
        reflected = np.asarray(cell.reflected_irradiance['hour'], dtype=np.float32)
        global_irradiance = np.asarray(cell.global_irradiance['hour'], dtype=np.float32)

        unoccluded_beam = np.asarray(cell.unoccluded_beam_irradiance, dtype=np.float32)
        unoccluded_diffuse = np.asarray(cell.unoccluded_diffuse_irradiance, dtype=np.float32)
        unoccluded_reflected = np.asarray(cell.unoccluded_reflected_irradiance, dtype=np.float32)

        if not (beam.shape == diffuse.shape == reflected.shape == global_irradiance.shape):
            raise ValueError(f"irradiance arrays for cell {cell.id} must have the same shape")

        # Monthly aggregation (only for full-year hourly data)
        n_timesteps = len(beam)
        if n_timesteps == HOURS_PER_YEAR:
            beam_monthly = np.zeros(12, dtype=np.float32)
            diffuse_monthly = np.zeros(12, dtype=np.float32)
            reflected_monthly = np.zeros(12, dtype=np.float32)
            global_monthly = np.zeros(12, dtype=np.float32)
            unoccluded_beam_monthly = np.zeros(12, dtype=np.float32)
            unoccluded_diffuse_monthly = np.zeros(12, dtype=np.float32)
            unoccluded_reflected_monthly = np.zeros(12, dtype=np.float32)
            beam_sun_hours_monthly = np.zeros(12, dtype=np.float32)

            hour_start = 0
            for month_index, n_hours in enumerate(HOURS_PER_MONTH):
                hour_end = hour_start + n_hours
                beam_monthly[month_index] = np.sum(beam[hour_start:hour_end])
                diffuse_monthly[month_index] = np.sum(diffuse[hour_start:hour_end])
                reflected_monthly[month_index] = np.sum(reflected[hour_start:hour_end])
                global_monthly[month_index] = np.sum(global_irradiance[hour_start:hour_end])
                unoccluded_beam_monthly[month_index] = np.sum(unoccluded_beam[hour_start:hour_end])
                unoccluded_diffuse_monthly[month_index] = np.sum(unoccluded_diffuse[hour_start:hour_end])
                unoccluded_reflected_monthly[month_index] = np.sum(unoccluded_reflected[hour_start:hour_end])
                beam_sun_hours_monthly[month_index] = np.count_nonzero(beam[hour_start:hour_end] > 0)
                hour_start = hour_end

            bsr_monthly = np.divide(beam_monthly, unoccluded_beam_monthly, where=unoccluded_beam_monthly > 0, out=np.zeros_like(beam_monthly))
            dsr_monthly = np.divide(diffuse_monthly, unoccluded_diffuse_monthly, where=unoccluded_diffuse_monthly > 0, out=np.zeros_like(diffuse_monthly))
            occluded_global_monthly = beam_monthly + diffuse_monthly
            unoccluded_global_monthly = unoccluded_beam_monthly + unoccluded_diffuse_monthly #Todo: revise how it is later used
            gsr_monthly = np.divide(occluded_global_monthly, unoccluded_global_monthly, where=unoccluded_global_monthly > 0, out=np.zeros_like(occluded_global_monthly))
            rr_monthly = np.divide(reflected_monthly, unoccluded_reflected_monthly, where=unoccluded_reflected_monthly > 0, out=np.zeros_like(reflected_monthly))
            ssr_monthly = np.divide(global_monthly, unoccluded_global_monthly, where=unoccluded_global_monthly > 0, out=np.zeros_like(global_monthly))

            monthly_metrics = {
                'beam_irradiance': beam_monthly,
                'diffuse_irradiance': diffuse_monthly,
                'reflected_irradiance': reflected_monthly,
                'global_irradiance': global_monthly,
                'BSR': bsr_monthly,
                'DSR': dsr_monthly,
                'GSR': gsr_monthly,
                'RR': rr_monthly,
                'SSR': ssr_monthly,
                'beam_sun_hours': beam_sun_hours_monthly,
            }

        # Annual values (always computed using all available timesteps)
        beam_annual = float(np.sum(beam))
        diffuse_annual = float(np.sum(diffuse))
        reflected_annual = float(np.sum(reflected))
        global_annual = float(np.sum(global_irradiance))
        unoccluded_beam_annual = float(np.sum(unoccluded_beam))
        unoccluded_diffuse_annual = float(np.sum(unoccluded_diffuse))
        unoccluded_reflected_annual = float(np.sum(unoccluded_reflected))
        beam_sun_hours_annual = float(np.count_nonzero(beam > 0))

        bsr_annual = beam_annual / unoccluded_beam_annual if unoccluded_beam_annual > 0 else 0.0
        dsr_annual = diffuse_annual / unoccluded_diffuse_annual if unoccluded_diffuse_annual > 0 else 0.0
        occluded_global_annual = beam_annual + diffuse_annual
        unoccluded_global_annual = unoccluded_beam_annual + unoccluded_diffuse_annual
        gsr_annual = occluded_global_annual / unoccluded_global_annual if unoccluded_global_annual > 0 else 0.0
        rr_annual = reflected_annual / unoccluded_reflected_annual if unoccluded_reflected_annual > 0 else 0.0
        ssr_annual = global_annual / unoccluded_global_annual if unoccluded_global_annual > 0 else 0.0

        annual_metrics = {
            'beam_irradiance': beam_annual,
            'diffuse_irradiance': diffuse_annual,
            'reflected_irradiance': reflected_annual,
            'global_irradiance': global_annual,
            'BSR': float(bsr_annual),
            'DSR': float(dsr_annual),
            'GSR': float(gsr_annual),
            'RR': float(rr_annual),
            'SSR': float(ssr_annual),
            'beam_sun_hours': beam_sun_hours_annual,
        }

        if n_timesteps == HOURS_PER_YEAR:
            cell.radiation_metrics = {'monthly': monthly_metrics, 'annual': annual_metrics}
        else:
            cell.radiation_metrics = {'annual': annual_metrics}
