import numpy as np

# Number of bands per hemisphere (n_bands) and the azimuthal growth step (band_growth) for
# each resolution: band k (k>=1) is split into band_growth*k patches.

RESOLUTIONS = {
  'low': {'n_bands': 8, 'band_growth': 5},          # 282 patches, aspect ratio 0.71-1.48 (~ Tregenza's 290)
  'medium': {'n_bands': 16, 'band_growth': 5},      # 1202 patches, aspect ratio 0.67-1.49 (~ half of 'high')
  'high': {'n_bands': 20, 'band_growth': 6},        # 2282 patches, aspect ratio 0.55-1.16
  'super-high': {'n_bands': 31, 'band_growth': 5},  # 4652 patches, aspect ratio 0.65-1.49 (~ double 'high')
  'ultra': {'n_bands': 40, 'band_growth': 6},       # 9362 patches (~ 4x 'high', for large problem scaling)
  'extreme': {'n_bands': 60, 'band_growth': 6},     # 21242 patches (~ 9.3x 'high', for xlarge problem scaling)
}


def create_patches(district, resolution):
  """
  Discretize the sphere into patches and store the per-patch data the radiation model
  needs in district.patches_data. Returns nothing: the district is the single place the
  rest of the model reads the patches from.

  The sphere is split into n_bands bands per hemisphere, each divided into band_growth*k equal-solid-angle
  patches (k the band index, 1 patch for the pole), so that every patch subtends the same solid angle.
  Patches are ordered northern hemisphere (sky, beta > 0) first, then southern (ground
  sink, beta < 0), each hemisphere contributing exactly half.

  :param district:   District the patch data is stored on.
  :param resolution: One of RESOLUTIONS.
  """
  if resolution not in RESOLUTIONS:
    raise ValueError(f"Unknown resolution '{resolution}': expected one of {tuple(RESOLUTIONS)}.")
  n_bands = RESOLUTIONS[resolution]['n_bands']
  band_growth = RESOLUTIONS[resolution]['band_growth']

  # Band heights, derived from geometric progression, so that every patch (pole cap and
  # every k>0 band) subtends the same solid angle.
  h0 = 1 / (1 + (1/2) * band_growth * n_bands * (n_bands-1))
  hs = [band_growth * k * h0 if k > 0 else h0 for k in range(n_bands)]
  Hs = np.cumsum(hs)
  # Band boundary elevations, pole (betas[0]) down to the horizon (betas[n_bands] == 0)
  betas = [float(np.arcsin(1))]
  for k in range(n_bands):
    betas.append(float(np.arcsin(1 - Hs[k])))

  # Centroid coordinates for each patch (phi, beta) in radians.
  centroids_spherical = []  # (phi, beta) in radians, one per patch
  for hemisphere_sign in (1, -1):  # 1 = northern/sky, -1 = southern/sink
    for k in range(n_bands):
      n_div = band_growth * k if k > 0 else 1
      delta_phi = 2 * np.pi / n_div if k > 0 else 2 * np.pi

      if k == 0:
        centroids_spherical.append((0, hemisphere_sign * np.pi / 2))
        continue

      beta_cen = hemisphere_sign * (betas[k] + betas[k+1]) / 2
      for j in range(1, n_div + 1):
        phi_cen = (j - 1) * delta_phi + (1/2) * delta_phi
        centroids_spherical.append((phi_cen, beta_cen))

  n_patches = len(centroids_spherical)
  n_sky_patches = n_patches // 2  # northern hemisphere, listed first
  AF_patch = 1 / n_patches

  phi_all = np.array([phi_rad for phi_rad, _ in centroids_spherical])
  beta_all = np.array([beta_rad for _, beta_rad in centroids_spherical])

  # Patch direction vectors [East, North, Up]: the same convention, and the same three
  # real-world axes, as Surface.azimuth and every cell/surface normal in the district
  # (Polygon.normal). Phi is the azimuth clockwise from North, in radians, matching Surface.azimuth
  # exactly, so a_all can be dotted directly against any real surface normal (as
  # ray_tracing, calculate_view_factors and the diffuse calculation all do) with no
  # conversion needed.
  a_all = np.column_stack([
    np.sin(phi_all) * np.cos(beta_all),
    np.cos(phi_all) * np.cos(beta_all),
    np.sin(beta_all)
  ])
  cosine_zenith_patches = np.sin(beta_all)  # cos(zenith) per patch centroid

  # Per-patch table [Patch_ID, Phi (rad), Beta (rad), AF_patch]. The angles are exact, in radians like every angle of
  # the calculation: they are only converted to degrees and rounded where they are written to an output file.
  patch_data = np.column_stack([np.arange(1, n_patches + 1), phi_all, beta_all, np.full(n_patches, round(AF_patch, 6))])

  district.patches_data = {
    'patch_data': np.array(patch_data, dtype=float),
    'a_all': a_all,
    'cosine_zenith_patches': cosine_zenith_patches,
    'n_patches': n_patches,
    'n_sky_patches': n_sky_patches,
    'resolution': resolution,
  }
