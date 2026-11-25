import numpy as np
import warnings
import helpers.constants as cte


def calculate_diffuse_irradiance_isotropic(district, diffuse_horiz, solar_elev, min_solar_elevation):
    """
    Isotropic diffuse irradiance model using the same geometry as calculate_view_factors.

    vf_sky_occ   = Σ_{patches} tau_i · cos(θi) · 4 · AF_i
    vf_sky_unocc = Σ_{sky patches} cos(θi) · 4 · AF_i   (no obstruction mask)

    For opaque scenes tau_matrix is binary (1=sky, 0=blocked) so vf_sky_occ
    is numerically identical to view_factors[-1].

    :param district: District object with urban_surfaces and patches_data.
    :param diffuse_horiz: 1-D array of diffuse horizontal irradiance [W/m²].
    :param solar_elev: 1-D array of solar elevation [°].
    :return: 2-D numpy array (n_cells, n_timesteps).
    """
    diffuse_horiz = np.asarray(diffuse_horiz, dtype=np.float32)
    solar_elev = np.asarray(solar_elev, dtype=np.float32)
    elev_ok = solar_elev >= min_solar_elevation          # (n_timesteps,)
    diffuse_horiz_used = np.where(elev_ok, diffuse_horiz, 0.0)

    a_all               = district.patches_data['a_all']
    patches             = district.patches_data['patch_data']
    patch_area_fraction = patches[:, 3].astype(np.float32)
    factor              = 4.0
    omega_vec           = factor * patch_area_fraction        # (n_patches,)

    # Sky-elevation mask: patches with elevation > 0 (upper hemisphere)
    sky_elev_mask = patches[:, 2].astype(float) > 0.0        # (n_patches,)

    all_cells = []
    for surface in district.urban_surfaces:
        for cell in (surface.cells or []):
            all_cells.append(cell)

    # cos θi — computed per cell with np.dot(a_all, cell_normal), identical to
    # calculate_view_factors, to guarantee bit-exact results.
    cos_angles = np.zeros((len(all_cells), a_all.shape[0]), dtype=np.float32)
    for ci, cell in enumerate(all_cells):
        cell_normal = np.asarray(cell.perimeter_polygon.normal, dtype=np.float32)
        cos_angles[ci] = np.maximum(0.0, np.dot(a_all, cell_normal))

    # Transmittance matrix: 1.0=sky, 0.0=blocked/self/sink, intermediate=partial
    tau_matrix = np.array(
        [cell.transmissivity_patches for cell in all_cells], dtype=np.float32
    )  # (n_cells, n_patches)

    # Occluded SVF
    vf_sky_occ   = np.sum(cos_angles * tau_matrix * omega_vec[np.newaxis, :], axis=1)

    # Unoccluded SVF: sky-elevation patches only, no obstruction — purely geometric
    vf_sky_unocc = np.sum(cos_angles * sky_elev_mask[np.newaxis, :] * omega_vec[np.newaxis, :], axis=1)

    diffuse_irradiance            = np.outer(vf_sky_occ,   diffuse_horiz_used).astype(np.float32)
    unoccluded_diffuse_irradiance = np.outer(vf_sky_unocc, diffuse_horiz_used).astype(np.float32)

    for cell_idx, cell in enumerate(all_cells):
        cell.diffuse_irradiance['hour'] = diffuse_irradiance[cell_idx]
        cell.unoccluded_diffuse_irradiance  = unoccluded_diffuse_irradiance[cell_idx]

    return diffuse_irradiance


def calculate_diffuse_irradiance_anisotropic_perez(district, patches, diffuse_horiz,
                                                  direct_horiz, solar_az, solar_elev,
                                                  min_solar_elevation, *, block_size=None, store_luminance=True):
    """
    Anisotropic diffuse irradiance using the Perez (1993) all-weather sky
    luminance distribution model, with per-patch obstruction visibility.

    The sky dome is discretized into n sky patches (upper hemisphere). The
    relative sky radiance for each patch i is:

        l_vi = [1 + a·exp(b / cos ζi)] · [1 + c·exp(d·γi) + e·cos²γi]

    where ζi is the patch zenith angle and γi is the angular distance to the sun.

    A normalization constant K is derived so that the integrated sky radiance
    over the full sky dome matches the measured horizontal diffuse irradiance DHI:

        K = DHI / Σ(l_vi · cos ζi · Ω)    (sum over all sky patches)

    The diffuse irradiance on a surface is then:

        E_surface = K · Σ(l_vi · cos θi · Ω · Vi)

    where θi is the angle between the patch centroid and the surface normal,
    and Vi = 1 if the patch is visible (unoccluded) for that cell.

    Reference:
      Perez, R., Ineichen, P., Seals, R., & Michalsky, J. (1993).
      All-weather model for sky luminance distribution — preliminary
      configuration and validation. Solar Energy, 50(3), 235–245.
      https://doi.org/10.1016/0038-092X(93)90017-I

    :param district:      District object with urban_surfaces and view factors.
    :param patches:       (n_patches, ≥4) array – columns: [id, azimuth [rad], elevation [rad],
                          area_fraction]. Covers full sphere; sky patches have elev > 0.
    :param diffuse_horiz: (n_timesteps,) DHI [W/m²].
    :param direct_horiz:  (n_timesteps,) beam horizontal irradiance [W/m²].
    :param solar_az:      (n_timesteps,) solar azimuth [°].
    :param solar_elev:    (n_timesteps,) solar elevation [°].
    :return: 2-D numpy array (n_cells, n_timesteps) [W/m²].
    """
    # Solar constant [W/m²]
    i_sc = 1367.0

    # Perez (1993) sky luminance distribution model
    # Reference: Perez, R., Ineichen, P., Seals, R., & Michalsky, J. (1993).
    #   All-weather model for sky luminance distribution — preliminary
    #   configuration and validation. Solar Energy, 50(3), 235–245.
    #   https://doi.org/10.1016/0038-092X(93)90017-I
    #
    # Sky-clearness bins (ε):
    #   [1, 1.065), [1.065, 1.23), [1.23, 1.5), [1.5, 1.95),
    #   [1.95, 2.8), [2.8, 4.5), [4.5, 6.2), [6.2, ∞)
    #
    # Coefficient table columns: a1, a2, a3, a4, b1, b2, b3, b4,
    #                             c1, c2, c3, c4, d1, d2, d3, d4,
    #                             e1, e2, e3, e4
    perez93_eps_bins = np.array([1.0, 1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2])

    perez93_coeffs = np.array([
        # a1        a2        a3        a4       b1        b2        b3        b4
        # c1        c2        c3        c4       d1        d2        d3        d4
        # e1        e2        e3        e4
        [ 1.3525,  -0.2576,  -0.2690,  -1.4366,  -0.7670,   0.0007,   1.2734,  -0.1233,
          2.8000,   0.6004,   1.2375,   1.0000,   1.8734,   0.6297,   0.9738,   0.2809,
          0.0356,  -0.1246,  -0.5718,   0.9938],  # bin 1 (overcast)
        [-1.2219,  -0.7730,   1.4148,   1.1016,  -0.2054,   0.0367,  -3.9128,   0.9156,
          6.9750,   0.1774,   6.4477,  -0.1239,  -1.5798,  -0.5081,  -1.7812,   0.1080,
          0.2624,   0.0672,  -0.2190,  -0.4285],  # bin 2
        [-1.1000,  -0.2515,   0.8952,   0.0156,   0.2782,  -0.1812,  -4.5000,   1.1766,
         24.7219, -13.0812, -37.7000,  34.8438,  -5.0000,   1.5218,   3.9229,  -2.6204,
         -0.0156,   0.1597,   0.4199,  -0.5562],  # bin 3
        [-0.5484,  -0.6654,  -0.2672,   0.7117,   0.7234,  -0.6219,  -5.6812,   2.6297,
         33.3389, -18.3000, -62.2500,  52.0781,  -3.5000,   0.0016,   1.1477,   0.1062,
          0.4659,  -0.3296,  -0.0876,  -0.0329],  # bin 4
        [-0.6000,  -0.3566,  -2.5000,   2.3250,   0.2937,   0.0496,  -5.6812,   1.8415,
         21.0000,  -4.7656, -21.5906,   7.2492,  -3.5000,  -0.1554,   1.4062,   0.3988,
          0.0032,   0.0766,  -0.0656,  -0.1294],  # bin 5
        [-1.0156,  -0.3670,   1.0078,   1.4051,   0.2875,  -0.5328,  -3.8500,   3.3750,
         14.0000,  -0.9999,  -7.1406,   7.5469,  -3.4000,  -0.1078,  -1.0750,   1.5702,
         -0.0672,   0.4016,   0.3017,  -0.4844],  # bin 6
        [-1.0000,   0.0211,   0.5025,  -0.5119,  -0.3000,   0.1922,   0.7023,  -1.6317,
         19.0000,  -5.0000,   1.2438,  -1.9094,  -4.0000,   0.0250,   0.3844,   0.2656,
          1.0468,  -0.3788,  -2.4517,   1.4656],  # bin 7
        [-1.0500,   0.0289,   0.4260,   0.3590,  -0.3250,   0.1156,   0.7781,   0.0025,
         31.0625, -14.5000, -46.1148,  55.3750,  -7.2312,   0.4050,  13.3500,   0.6234,
          1.5000,  -0.6426,   1.8564,   0.5636],  # bin 8
    ])

    diffuse_horiz = np.asarray(diffuse_horiz, dtype=np.float32)
    direct_horiz  = np.asarray(direct_horiz,  dtype=np.float32)
    solar_az      = np.asarray(solar_az,       dtype=np.float32)
    solar_elev    = np.asarray(solar_elev,     dtype=np.float32)
    n_timesteps   = len(diffuse_horiz)

    # ------------------------------------------------------------------ #
    # 0. Eccentricity correction (Spencer 1971 / Perez 1993)             #
    # ------------------------------------------------------------------ #
    if n_timesteps == 8760:
        hours       = np.arange(n_timesteps)
        day_of_year = (hours // 24) + 1                          # (n_timesteps,)
        gamma_doy   = 2.0 * np.pi * (day_of_year - 1) / 365.0
        eps0 = (1.000110
                + 0.034221 * np.cos(gamma_doy)
                + 0.001280 * np.sin(gamma_doy)
                + 0.000719 * np.cos(2 * gamma_doy)
                + 0.000077 * np.sin(2 * gamma_doy))              # (n_timesteps,)
    else:
        warnings.warn(
            f"Input has {n_timesteps} timesteps (expected 8760 for an annual hourly "
            "simulation). Eccentricity correction ε₀ will be set to 1.0 for all "
            "timesteps, which may reduce accuracy of the sky brightness parameter Δ.",
            UserWarning,
            stacklevel=2,
        )
        eps0 = np.ones(n_timesteps)

    # ------------------------------------------------------------------ #
    # 1. Collect cells from district                                      #
    # ------------------------------------------------------------------ #
    all_cells      = []

    for surface in district.urban_surfaces:
        for cell in surface.cells:
            all_cells.append(cell)

    # Cell outward-normal unit vectors in [E, Z, S] convention, taken directly
    # from each cell's own polygon normal (same source used by ray tracing and
    # view factors) instead of reconstructing it from the parent surface's
    # azimuth/inclination, so per-cell orientation can never disagree.
    cell_normals_enu = np.array([cell.perimeter_polygon.normal for cell in all_cells], dtype=np.float32)
    cell_normals = np.column_stack([
        cell_normals_enu[:, 0],   # E
        cell_normals_enu[:, 2],   # Z (up)
       -cell_normals_enu[:, 1],   # S
    ])  # (n_cells, 3)

    # ------------------------------------------------------------------ #
    # 2. Patch geometry                                                   #
    # ------------------------------------------------------------------ #
    _pd             = district.patches_data
    n_patches_total = _pd['n_patches']
    patch_elev_rad   = patches[:, 2].astype(float)
    patch_az_rad     = patches[:, 1].astype(float)

    sky_mask         = patch_elev_rad > 0.0                  # (n_patches,) bool

    patch_zenith_rad = np.pi / 2.0 - patch_elev_rad          # ζi
    cos_zeta         = np.cos(patch_zenith_rad)               # (n_patches,)

    patch_dirs = np.column_stack([
        np.cos(patch_elev_rad) * np.sin(patch_az_rad),
        np.sin(patch_elev_rad),
       -np.cos(patch_elev_rad) * np.cos(patch_az_rad),
    ])  # (n_patches, 3)

    # Use per-patch area fractions when available (column 3, full sphere sum ~= 1).
    if patches.shape[1] > 3:
        area_fraction = patches[:, 3].astype(float)
        af_sum = np.sum(area_fraction)
        if af_sum > 0.0:
            omega_vec = 4.0 * np.pi * (area_fraction / af_sum)  # (n_patches,)
        else:
            omega_vec = np.full(n_patches_total, 4.0 * np.pi / n_patches_total)
    else:
        omega_vec = np.full(n_patches_total, 4.0 * np.pi / n_patches_total)

    # ------------------------------------------------------------------ #
    # 3. Per-timestep atmospheric parameters                              #
    # ------------------------------------------------------------------ #
    solar_elev_rad   = np.radians(solar_elev)
    solar_zenith_deg = 90.0 - solar_elev                     # (n_timesteps,)
    solar_zenith_rad = np.radians(solar_zenith_deg)
    sin_elev         = np.sin(solar_elev_rad)
    elev_ok = solar_elev >= min_solar_elevation   # (n_timesteps,) bool

    # DNI from beam-horizontal
    sin_elev_safe = np.where(elev_ok, sin_elev, 1.0)
    dni = np.where(elev_ok, direct_horiz / sin_elev_safe, 0.0)

    # Air mass — Kasten-Young (1989)
    cos_z_ky = np.cos(solar_zenith_rad)
    am = np.where(
        solar_zenith_deg < 90.0,
        1.0 / (cos_z_ky + 0.50572 * (96.07995 - solar_zenith_deg) ** -1.6364),
        0.0
    )  # (n_timesteps,)

    # Sky clearness ε
    dhi_safe = np.where(diffuse_horiz > 1e-3, diffuse_horiz, 1.0)
    ktz3     = 1.041 * solar_zenith_rad ** 3
    epsilon = np.where(
        (diffuse_horiz > 1e-3) & elev_ok,
        ((diffuse_horiz + dni) / dhi_safe + ktz3) / (1.0 + ktz3),
        1.0
    )

    # Sky brightness Δ (Perez 1993 uses ε₀ in denominator)
    delta = np.where(elev_ok, diffuse_horiz * am / (i_sc * eps0), 0.0)

    epsilon = np.where(
        (diffuse_horiz > 1e-3) & elev_ok,
        ((diffuse_horiz + dni) / dhi_safe + ktz3) / (1.0 + ktz3),
        1.0
    )



    # ------------------------------------------------------------------ #
    # 4. Perez 1993 luminance coefficients per timestep                   #
    # ------------------------------------------------------------------ #
    bin_idx = np.clip(
        np.searchsorted(perez93_eps_bins, epsilon, side='right') - 1, 0, 7
    )  # (n_timesteps,)
    cf = perez93_coeffs[bin_idx]   # (n_timesteps, 20)
    Z  = solar_zenith_rad           # shorthand

    # Erratum (1993): for 1.065 < ε < 2.8 use max(0.2, Δ)
    delta_eff = np.where(
        (epsilon > 1.065) & (epsilon < 2.8),
        np.maximum(0.2, delta),
        delta
    )  # (n_timesteps,)

    # Linear form: x = x1 + x2·Z + Δ·(x3 + x4·Z)
    def _linear(i0):
        return (cf[:, i0] + cf[:, i0+1] * Z
                + delta_eff * (cf[:, i0+2] + cf[:, i0+3] * Z))

    a_coeff = _linear(0)   # (n_timesteps,)
    b_coeff = _linear(4)
    e_coeff = _linear(16)

    # c and d: bin 1 uses exponential forms, bins 2-8 use linear
    c_lin = _linear(8)
    d_lin = _linear(12)

    is_bin1 = (bin_idx == 0)

    c1, c2, c3, c4 = cf[:, 8], cf[:, 9], cf[:, 10], cf[:, 11]
    d1, d2, d3, d4 = cf[:, 12], cf[:, 13], cf[:, 14], cf[:, 15]
    # Exponential forms apply only to bin 1; feed dummy arguments on the other
    # lanes so they cannot overflow (their results are discarded by np.where).
    c3_safe = np.where(is_bin1, c3, 1.0)
    c_base  = np.where(is_bin1, delta_eff * (c1 + c2 * Z), 0.0)
    c_exp   = np.exp(c_base ** c3_safe) - c4
    d_exp   = -np.exp(np.where(is_bin1, delta_eff * (d1 + d2 * Z), 0.0)) + d3 + delta_eff * d4

    c_coeff = np.where(is_bin1, c_exp, c_lin)
    d_coeff = np.where(is_bin1, d_exp, d_lin)

    # ------------------------------------------------------------------ #
    # 5. Sun direction vectors                                            #
    # ------------------------------------------------------------------ #
    solar_az_rad = np.radians(solar_az)
    sun_dirs = np.column_stack([
        np.cos(solar_elev_rad) * np.sin(solar_az_rad),
        np.sin(solar_elev_rad),
       -np.cos(solar_elev_rad) * np.cos(solar_az_rad),
    ])  # (n_timesteps, 3)

    # Batch independent hours and cells when scratch memory is restricted.
    # Keep the original horizon guard in the Perez luminance factors.
    hour_block = block_size or n_timesteps
    cell_block = block_size or len(all_cells)
    cos_zeta_safe = np.maximum(cos_zeta, 0.017)
    l_vi = np.empty((n_patches_total, n_timesteps))
    K = np.empty(n_timesteps)
    for start in range(0, n_timesteps, hour_block):
        hours = slice(start, min(start + hour_block, n_timesteps))
        cos_gamma = np.clip(patch_dirs @ sun_dirs[hours].T, -1.0, 1.0)
        gamma = np.arccos(cos_gamma)
        exp_horizon_arg = np.clip(b_coeff[hours] / cos_zeta_safe[:, None], -50.0, 50.0)
        phi = np.clip(1.0 + a_coeff[hours] * np.exp(exp_horizon_arg), 0.0, None)
        psi = np.clip(
            1.0 + c_coeff[hours] * np.exp(d_coeff[hours] * gamma) + e_coeff[hours] * cos_gamma ** 2,
            0.0, None,
        )
        radiance = phi * psi
        l_vi[:, hours] = radiance
        norm_sum = np.einsum('pt,p,p->t', radiance[sky_mask], cos_zeta[sky_mask], omega_vec[sky_mask])
        K[hours] = np.where(norm_sum > 1e-6, diffuse_horiz[hours] / norm_sum, 0.0)
    del cos_gamma, gamma, exp_horizon_arg, phi, psi, radiance

    def irradiance(weights):
        return np.where(elev_ok, np.maximum(0.0, (weights @ l_vi) * K), 0.0)

    diffuse_irradiance = np.empty((len(all_cells), n_timesteps), dtype=np.float32)
    unoccluded_diffuse_irradiance = np.empty_like(diffuse_irradiance)
    for start in range(0, len(all_cells), cell_block):
        rows = slice(start, min(start + cell_block, len(all_cells)))
        cos_theta_pos = np.maximum(0.0, cell_normals[rows] @ patch_dirs.T)
        tau = np.array([cell.transmissivity_patches for cell in all_cells[rows]], dtype=np.float32)
        diffuse_irradiance[rows] = irradiance(cos_theta_pos * tau * omega_vec)
        unoccluded_diffuse_irradiance[rows] = irradiance(cos_theta_pos * sky_mask * omega_vec)

    # ------------------------------------------------------------------ #
    # Store results on cell objects and return                            #
    # ------------------------------------------------------------------ #
    for cell_idx, cell in enumerate(all_cells):
        cell.diffuse_irradiance['hour'] = diffuse_irradiance[cell_idx]
        cell.unoccluded_diffuse_irradiance = unoccluded_diffuse_irradiance[cell_idx]

    # Store l_vi (n_patches, n_timesteps) on the district for later use
    # (e.g. polar view colouring in the HTML visualisation).
    # Zero out nighttime timesteps (solar_elev ≤ 0): the Perez model does not
    # apply at night and the resulting values are physically meaningless.
    if store_luminance:
        l_vi[:, ~elev_ok] = 0.0
        district.lvi = l_vi              # shape: (n_patches, n_timesteps)

    return diffuse_irradiance
