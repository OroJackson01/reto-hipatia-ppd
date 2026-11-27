import warnings
import numpy as np
import helpers.constants as cte


def calculate_energy_balance(district, min_solar_elevation, verbose=False):
    """
    District-level energy balance: (BHI+DHI) * aperture_area == absorbed +
    escaped(sky+sink) + lost(transmissive). Left side from weather + geometry
    only; right side from model outputs only. Requires a large terrain margin
    and ground cells smaller than the buildings to be precise, and beam,
    diffuse, reflected and global irradiance plus view factors to be
    calculated first.

    Stores the annual results on the district in Joules:
      - district.energy_input       sky input over the terrain aperture
      - district.energy_absorbed    absorbed by all cells
      - district.energy_to_sky      reflected back to the sky
      - district.energy_to_sink     reflected past the terrain edge (sink)
      - district.uncomputed_energy  reflected radiation transmitted through
                                    'transmissive' cells and dropped by the model
      - district.energy_balance     (absorbed + to sky + to sink + uncomputed) - input

    Issues warnings (not errors) when the balance quality exceeds any of the fixed
    tolerances defined at the top of the function below.

    :param district:            District with urban surfaces, view factors and weather data.
    :param min_solar_elevation: Timesteps below this solar elevation are left out [°].
    :param verbose:             If True, print the annual balance report.
    """

    annual_tol_pct = 2  # max |annual balance error| [%] - main quality criterion
    hourly_tol_pct = 10  # max |error| tolerated for a single hour [%]
    max_hours_over_tol = 400  # max n. of hours/year allowed to exceed hourly_tol_pct
    max_sink_share_pct = 1  # max energy lost past terrain edge [%] - else terrain too small
    max_mesh_gap_pct = 0.01 # max ghost ground under buildings [% of footprints] - else cells too coarse

    # ==================== READ DATA FROM DISTRICT/CELLS ====================
    cells = [cell for surface in district.urban_surfaces for cell in (surface.cells or [])]
    global_irradiances = np.array([cell.global_irradiance['hour'] for cell in cells], dtype=np.float32)  # (n_cells, n_timesteps)
    reflected_irradiances = np.array([cell.reflected_irradiance['hour'] for cell in cells], dtype=np.float32)
    urban_surfaces_view_factors = district.urban_surfaces_view_factors
    cell_indices = urban_surfaces_view_factors.surface_index
    view_factors = np.asarray(urban_surfaces_view_factors.values, dtype=np.float32)
    rows = [cell_indices[str(cell.id)] for cell in cells]
    f_sink, f_sky = view_factors[rows, cell_indices['Sink']], view_factors[rows, cell_indices['Sky']]

    # ==================== WEATHER ====================
    weather = district.boundaries_weather_data
    beam_horiz = np.asarray(weather['beam_horiz'], dtype=np.float32)
    diffuse_horiz = np.asarray(weather['diffuse_horiz'], dtype=np.float32)
    solar_elev = np.asarray(weather['solar_elev'], dtype=np.float32)

    # ==================== GEOMETRY ====================
    areas = np.array([cell.perimeter_polygon.area for cell in cells], dtype=np.float32)
    reflectivities = np.array([cell.short_wave_reflectivity for cell in cells], dtype=np.float32)
    transmissivities = np.array([cell.short_wave_transmissivity for cell in cells], dtype=np.float32)
    aperture_area = district.terrain.perimeter_surface.perimeter_area

    # ==================== MESH GUARD ====================
    # Terrain cells must tile (aperture - building roofs); any excess is
    # ghost ground under buildings (holes not cut - ground cells too coarse).
    # Vegetation canopies are excluded from this check: the terrain underneath is still meshed, and it receives
    # the radiation attenuated by the canopy, also when the canopy rests on it (a shared wall needs two opaque
    # surfaces, see obstacles_precalculation).
    terrain_cells_area = sum(c.perimeter_polygon.area
                             for s in district.urban_surfaces if s.type == 'Terrain'
                             for c in (s.cells or []))
    roof_area = sum(s.area
                    for s in district.urban_surfaces if s.type == 'Roof' and not s.is_vegetation)

    mesh_gap_pct = (terrain_cells_area - (aperture_area - roof_area)) / roof_area * 100.0

    # ==================== BALANCE ====================
    # NOTE: 'lost(transmissive)' is the share of REFLECTED radiation that reaches a
    # semi-transparent cell and passes through it: view factors are closest-hit
    # only, so the model never forwards that share to whatever is behind the
    # cell, nor does it re-emit it (radiosity only re-emits the reflectivity
    # share) - it is a known limitation of the reflected-radiation model, zero
    # for districts without transmissive surfaces. Transmitted BEAM/DIFFUSE is
    # not part of this loss: it is independently re-traced as the receiving
    # surface's own irradiance and is already in the balance through that cell.

    absorbed = (areas * (1.0 - reflectivities - transmissivities)) @ global_irradiances
    escaped_sky = (areas * reflectivities * f_sky) @ global_irradiances
    escaped_sink = (areas * reflectivities * f_sink) @ global_irradiances
    lost_transmissive = (areas * transmissivities) @ reflected_irradiances
    model_side = absorbed + escaped_sky + escaped_sink + lost_transmissive

    e_sky = (beam_horiz + diffuse_horiz) * aperture_area
    mask = (solar_elev >= min_solar_elevation) & (e_sky > 0.0)

    # Hourly timesteps: summed W are Wh -> J via HOUR_TO_SECONDS.
    annual_input = float(np.sum(e_sky[mask])) * cte.HOUR_TO_SECONDS  # [J]
    annual_model = float(np.sum(model_side[mask])) * cte.HOUR_TO_SECONDS  # [J]
    eta_annual = (annual_model - annual_input) / annual_input * 100.0

    eta_hourly = np.zeros_like(e_sky)
    eta_hourly[mask] = (model_side[mask] - e_sky[mask]) / e_sky[mask] * 100.0
    worst_idx = int(np.argmax(np.abs(eta_hourly)))
    n_hours_over_tol = int(np.sum(np.abs(eta_hourly[mask]) > hourly_tol_pct))

    # ==================== STORE ON DISTRICT [J] ====================
    district.energy_input = annual_input
    district.energy_absorbed = float(np.sum(absorbed[mask])) * cte.HOUR_TO_SECONDS
    district.energy_to_sky = float(np.sum(escaped_sky[mask])) * cte.HOUR_TO_SECONDS
    district.energy_to_sink = float(np.sum(escaped_sink[mask])) * cte.HOUR_TO_SECONDS
    district.uncomputed_energy = float(np.sum(lost_transmissive[mask])) * cte.HOUR_TO_SECONDS
    district.energy_balance = annual_model - annual_input

    sink_share = district.energy_to_sink / max(annual_model, 1e-12) * 100.0
    uncomputed_share = district.uncomputed_energy / max(annual_model, 1e-12) * 100.0

    # ==================== REPORT ====================
    # Stored values are in Joules; report in MWh for readability.
    j_to_mwh = 1 / (1e6 * cte.HOUR_TO_SECONDS)
    if verbose:
        print()
        print(f"[ENERGY BALANCE] Mesh gap: {mesh_gap_pct:+.3f} % of building footprint area "
              f"(still meshed under buildings,double-counts incoming radiation)")
        print(f"[ENERGY BALANCE] Annual: input {district.energy_input * j_to_mwh:,.2f} MWh | absorbed "
              f"{district.energy_absorbed * j_to_mwh:,.2f} | to sky {district.energy_to_sky * j_to_mwh:,.2f} | "
              f"to sink {district.energy_to_sink * j_to_mwh:,.2f} ({sink_share:.2f} %)")
        print(f"[ENERGY BALANCE] Reflected radiation reaching a transmissive element and not "
              f"re-emitted (model limitation): {district.uncomputed_energy * j_to_mwh:,.2f} MWh ({uncomputed_share:.2f} %)")
        print(f"[ENERGY BALANCE] (District absorbed + escaped sky + escaped sink + lost transmitted) - sky input: "
              f"{district.energy_balance * j_to_mwh:+,.2f} MWh ({eta_annual:+.3f} %) | hourly mean |eta| "
              f"{np.mean(np.abs(eta_hourly[mask])):.3f} %, worst {eta_hourly[worst_idx]:+.3f} % "
              f"(elev {solar_elev[worst_idx]:.1f} deg) | hours > {hourly_tol_pct:.0f} %: {n_hours_over_tol}")

    # ==================== WARNINGS ====================
    if abs(mesh_gap_pct) >= max_mesh_gap_pct:
        warnings.warn(f"[ENERGY BALANCE] Ghost ground under buildings: {mesh_gap_pct:+.4f} % "
                      f"exceeds {max_mesh_gap_pct} % - terrain cells too coarse.")
    if sink_share >= max_sink_share_pct:
        warnings.warn(f"[ENERGY BALANCE] Sink share {sink_share:.2f} % exceeds {max_sink_share_pct} % "
                      f"- terrain margin too small for the balance.")
    if abs(eta_annual) >= annual_tol_pct:
        warnings.warn(f"[ENERGY BALANCE] Annual balance error {eta_annual:+.3f} % "
                      f"exceeds {annual_tol_pct:+.2f} %.")
    if n_hours_over_tol > max_hours_over_tol:
        warnings.warn(f"[ENERGY BALANCE] {n_hours_over_tol} hours exceed {hourly_tol_pct} % "
                      f"hourly tolerance (max allowed: {max_hours_over_tol}).")
