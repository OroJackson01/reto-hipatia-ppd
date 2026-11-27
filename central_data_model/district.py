"""
District module
SPDX - License - Identifier: LGPL - 3.0 - or -later
Copyright © 2022 Concordia CERC group
Project Coder Guille Gutierrez guillermo.gutierrezmorote@concordia.ca
Code contributors: Peter Yefi peteryefi@gmail.com
                   Pilar Monsalvete Álvarez de Uribarri pilar.monsalvete@uca.es
"""

from __future__ import annotations

import logging
from typing import List, Union

try:
  import pyproj
  from pyproj import Transformer
except ImportError:
  pyproj = None
  Transformer = None

from central_data_model.weather_data import WeatherData
from central_data_model.building import Building
from central_data_model.terrain import Terrain
from central_data_model.vegetation import Vegetation
from helpers.geometry_helper import GeometryHelper
from helpers.location import Location
from helpers.attributes.polygon import Polygon
import numpy as np
from central_data_model.urban_radiation.urban_surface import UrbanSurface
from central_data_model.urban_radiation.view_factors import ViewFactors


class District:
  """Root container of the geometry-radiation branch.

  Serialization guide for this assignment
  ---------------------------------------
  ``District`` is an object graph rather than a single matrix. The hierarchy
  used by the models is::

      District
        ├─ buildings / vegetations / terrain     source geometry
        ├─ urban_surfaces                        flattened surface view
        │    └─ cells                            calculation discretization
        ├─ boundaries_weather_data               weather time series
        ├─ patches_data                          early Hipatia View output
        └─ urban_surfaces_view_factors           final Hipatia View output

  A C/C++ representation does not need to copy every private attribute. It is
  enough to build contiguous structures with the fields consumed by each model
  and explicitly preserve surface, cell, patch and time-step ordering. This
  ordering is part of the contract: matrix indices always refer to these flat
  lists.

  In the supplied capture, ``_patches_data``, ``_view_factors`` and the energy
  balances start as ``None``. Hipatia View fills the first two; Hipatia Rad
  fills per-cell irradiances and the energy balances.
  """

  def __init__(self, srs_name=None, location=None, polygon=None, boundaries_weather_data=None):
    # --- Identity and source geometry (already preprocessed input) ---
    self._city_name = 'Virtual City'  # Administrative label; unused by View/Rad.
    self._srs_name = srs_name  # Spatial reference system of the coordinates.
    self._location = location  # Latitude/longitude/time zone; unused in this assignment.
    self._polygon = polygon  # District boundary, not the calculation mesh.
    # Dictionary of weather vectors; see boundaries_weather_data.
    self._boundaries_weather_data = boundaries_weather_data
    self._srs_name = srs_name
    # Auxiliary name -> position maps. They are not part of the supplied calculations.
    self._buildings_dictionary = {}
    self._open_areas_dictionary = {}
    # Source geometry objects. Their surfaces have already been divided into cells.
    self._buildings = []
    self._vegetations = []
    self._open_areas = []  # General urban-model collection; unused here.
    self._terrain = None  # Terrain bounding the scene and providing ground cells.
    # Lazily computed/loaded bounds and geographic translation; not model matrices.
    self._lower_corner = None
    self._upper_corner = None
    self._reference_coordinates = None

    # --- State used by Hipatia View ---
    # ViewFactors: cell index + matrix [n_cells, n_cells + Sink + Sky].
    self._view_factors = None
    # Stable flat UrbanSurface list. It is materialized lazily.
    self._urban_surfaces = None
    # Perez relative radiance [n_patches, n_timesteps]; unused for isotropic sky.
    self._lvi = None  # (n_patches, n_timesteps) Perez sky radiance; None if not computed
    # Spherical discretization dictionary. See the patches_data property.
    self._patches_data = None

    # --- Aggregate state produced by Hipatia Rad (all values in J) ---
    self._energy_input = None  # [J] annual sky input over the terrain aperture
    self._energy_absorbed = None  # [J] annual energy absorbed by all cells
    self._energy_to_sky = None  # [J] annual energy reflected back to the sky
    self._energy_to_sink = None  # [J] annual energy reflected past the terrain edge (sink)
    self._uncomputed_energy = None  # [J] annual reflected energy transmitted through 'transmissive' cells and dropped
    self._energy_balance = None  # [J] annual (absorbed + to sky + to sink + uncomputed) - input

  def _get_location(self) -> Location:
    if self._location is None:
      gps = pyproj.CRS('EPSG:4326')  # LatLon with WGS84 datum used by GPS units and Google Earth
      try:
        if self._srs_name in GeometryHelper.srs_transformations:
          self._srs_name = GeometryHelper.srs_transformations[self._srs_name]
        input_reference = pyproj.CRS(self._srs_name)  # Projected coordinate system from input data
      except pyproj.exceptions.CRSError as err:
        logging.error('Invalid projection reference system, please check the input data.')
        raise pyproj.exceptions.CRSError from err
      transformer = Transformer.from_crs(input_reference, gps)
      coordinates = transformer.transform(self._boundaries_polygon.center_of_gravity.coordinates[0],
                                          self._boundaries_polygon.center_of_gravity.coordinates[1])
      self._location = GeometryHelper.get_location(coordinates[0], coordinates[1])
    return self._location

  @property
  def country_code(self):
    """
    Get city country code
    :return: str
    """
    return self._get_location().country

  @property
  def region_code(self):
    """
    Get city region name
    :return: str
    """
    return self._get_location().region_code

  @property
  def time_zone(self) -> Union[None, float]:
    """
    Get city time_zone
    :return: None or float
    """
    return self._get_location().time_zone

  @property
  def city_name(self):
    """
    Get name of the city to which the district belongs
    :return: str
    """
    if self._city_name is None:
      return self._get_location().city
    return self._city_name

  @property
  def srs_name(self) -> Union[None, str]:
    """
    Get district's srs name
    :return: None or str
    """
    return self._srs_name

  @property
  def boundaries_weather_data(self) -> Union[dict, List[WeatherData], None]:
    """Weather time series shared by all cells.

    In this assignment it is a dictionary of ``(n_timesteps,)`` vectors:

    - ``hour_year``, ``month``, ``day_month``, ``hour_day``: time indices.
    - ``beam_horiz``: direct horizontal solar irradiance [W/m²].
    - ``diffuse_horiz``: diffuse horizontal solar irradiance [W/m²].
    - ``solar_az``: solar azimuth in degrees, clockwise from North.
    - ``solar_elev``: solar elevation in degrees above the horizon.

    The supplied capture has 8760 steps. All vectors must retain exactly the
    same time index when exported to C/C++.
    """
    return self._boundaries_weather_data

  @boundaries_weather_data.setter
  def boundaries_weather_data(self, value):
    """
    Set the weather data of the boundaries of the district
    :param value: dict with weather arrays or [WeatherData]
    """
    self._boundaries_weather_data = value

  @property
  def buildings(self) -> Union[List[Building], None]:
    """
    Get the buildings belonging to the district
    :return: None or [Building]
    """
    return self._buildings

  def building(self, name) -> Union[Building, None]:
    """
    Retrieve the building with the given name
    :param name:str
    :return: None or Building
    """
    if name in self._buildings_dictionary:
      return self.buildings[self._buildings_dictionary[name]]
    return None

  def add_building(self, new_building):
    """
    Add a new Building to the district
    :param new_building:Building
    :return: None
    """
    self._buildings.append(new_building)
    self._buildings_dictionary[new_building.name] = len(self._buildings) - 1
    return None

  def add_vegetation(self, new_vegetation):
    """
    Add a new Vegetation to the district
    :param new_vegetation:Vegetation
    :return: None
    """
    self._vegetations.append(new_vegetation)
    return None

  def remove_building(self, building):
    """
    Remove a Building from the district
    :param building:Building
    :return: None
    """
    if not self._buildings:
      logging.warning('impossible to remove building, the district does not have any\n')
    else:
      if building in self._buildings:
        self._buildings.remove(building)
        # regenerate hash map
        self._buildings_dictionary = {}
        for i, _building in enumerate(self._buildings):
          self._buildings_dictionary[_building.name] = i

  @property
  def _boundaries_polygon(self) -> Polygon:
    """
    Get boundary foot-print polygon
    :return: Polygon
    """
    return self._polygon

  @_boundaries_polygon.setter
  def _boundaries_polygon(self, value):
    """
    Set boundary foot-print polygon
    :param value: Polygon
    """
    self._polygon = value

  @property
  def terrain(self) -> Terrain:
    """
    Get terrain
    :return: Terrain
    """
    return self._terrain

  @terrain.setter
  def terrain(self, value):
    """
    Set terrain
    :param value: Terrain
    """
    self._terrain = value

  @property
  def vegetations(self) -> List[Vegetation]:
    """
    Get vegetations
    :return: [Vegetation]
    """
    return self._vegetations

  @vegetations.setter
  def vegetations(self, value):
    """
    Set vegetations
    :param value: Vegetation
    """
    self._vegetations = value

  @property
  def lower_corner(self) -> List[float]:
    """
    Get city lower corner
    :return: [x,y,z]
    """
    if self.terrain is not None:
      self._lower_corner = self.terrain.perimeter_surface.lower_corner
    return self._lower_corner

  @property
  def upper_corner(self) -> List[float]:
    """
    Get city upper corner
    :return: [x,y,z]
    """
    if self.terrain is not None:
      self._upper_corner = self.terrain.perimeter_surface.upper_corner
    return self._upper_corner

  @property
  def reference_coordinates(self):
    """
    Get reference coordinates to translate the points to the real geographical point in EPSG:2062
    :return: [x, y, z]
    """
    return self._reference_coordinates

  @reference_coordinates.setter
  def reference_coordinates(self, value):
    """
    Set reference coordinates to translate the points to the real geographical point in EPSG:2062
    :param value: [x, y, z]
    """
    self._reference_coordinates = value

  @property
  def urban_surfaces(self) -> Union[None, List[UrbanSurface]]:
    """Flat list of surfaces participating in View and Rad.

    Ordering is deterministic: building roofs and walls, vegetation surfaces,
    and finally terrain. Each ``UrbanSurface`` stores a list of smaller
    ``Surface`` objects in ``cells``. The concatenation

    ``[cell for surface in district.urban_surfaces for cell in surface.cells]``

    defines the global cell index used by ray tracing, view factors and
    irradiances. It must not be reordered across the Python/C++ boundary.

    This property is lazy: when ``_urban_surfaces`` is ``None`` it builds the
    list; subsequent calls return the same stored list.
    """

    if self._urban_surfaces is None:
      self._urban_surfaces = []
      surface_id = 0
      for building in self.buildings:
        roofs_set = set(building.roofs)
        all_surfaces = building.roofs + building.walls

        for surface in all_surfaces:
          # Cache properties that will be used for multiple surfaces
          surface_name = f'Surface_{surface_id}'
          perimeter_polygon = surface.perimeter_polygon
          azimuth = surface.azimuth % (2 * np.pi)  # [rad]
          normal_zenith_angle = surface.zenith_angle  # [rad]

          if surface in roofs_set:
            surface_type = "Roof"
          else:
            surface_type = "Wall"

          urban_surface = UrbanSurface(
            surface_name,
            surface_type,
            surface.short_wave_reflectivity,
            perimeter_polygon.center_of_gravity,
            azimuth,
            normal_zenith_angle,
            perimeter_polygon.area,
            surface.upper_corner[2],
            perimeter_polygon.normal,
            perimeter_polygon.coordinates,
            perimeter_polygon.triangles,
            surface.cells,
            is_vegetation = False
          )
          self._urban_surfaces.append(urban_surface)
          surface_id += 1

      # ==================== ADD VEGETATION SURFACES ====================
      for vegetation in self.vegetations:
        for surface in vegetation.surfaces:
          surface_name = f'Surface_{surface_id}'
          perimeter_polygon = surface.perimeter_polygon
          azimuth = surface.azimuth % (2 * np.pi)  # [rad]
          normal_zenith_angle = surface.zenith_angle  # [rad]

          surface_type = surface.type

          urban_surface = UrbanSurface(
            surface_name,
            surface_type,
            surface.short_wave_reflectivity,
            perimeter_polygon.center_of_gravity,
            azimuth,
            normal_zenith_angle,
            perimeter_polygon.area,
            surface.upper_corner[2],
            perimeter_polygon.normal,
            perimeter_polygon.coordinates,
            perimeter_polygon.triangles,
            surface.cells,
            is_vegetation=True
          )
          self._urban_surfaces.append(urban_surface)
          surface_id += 1

      # ==================== ADD TERRAIN SURFACES ====================
      if self.terrain is not None:
        for surface in self.terrain.surfaces:
          surface_name = f'Surface_{surface_id}'
          perimeter_polygon = surface.perimeter_polygon
          azimuth = surface.azimuth % (2 * np.pi)  # [rad]
          normal_zenith_angle = surface.zenith_angle  # [rad]

          urban_surface = UrbanSurface(
            surface_name,
            "Terrain",
            surface.short_wave_reflectivity,
            perimeter_polygon.center_of_gravity,
            azimuth,
            normal_zenith_angle,
            perimeter_polygon.area,
            surface.upper_corner[2],
            perimeter_polygon.normal,
            perimeter_polygon.coordinates,
            perimeter_polygon.triangles,
            surface.cells,
            is_vegetation = False
          )
          self._urban_surfaces.append(urban_surface)
          surface_id += 1
          urban_surface.is_obstacle = False

    return self._urban_surfaces

  @property
  def urban_surfaces_view_factors(self) -> Union[None, ViewFactors]:
    """View factors produced by Hipatia View.

    ``None`` before running the geometry model. Afterwards it contains a
    ``ViewFactors`` object with an ``(n_cells, n_cells + 2)`` matrix. The last
    two columns represent ``Sink`` and ``Sky``.
    """
    return self._view_factors

  @urban_surfaces_view_factors.setter
  def urban_surfaces_view_factors(self, value):
    # todo: @Laura, this setter needs to be documented
    self._view_factors = value

  @property
  def patches_data(self):
    """Sphere discretization created by Hipatia View.

    Dictionary keys:

    - ``patch_data``: ``(n_patches, 4)`` containing
      ``[id, azimuth_rad, elevation_rad, area_fraction]``.
    - ``a_all``: ``(n_patches, 3)``, unit vector [East, North, Up].
    - ``cosine_zenith_patches``: ``(n_patches,)``.
    - ``n_patches`` and ``n_sky_patches``: integer sizes.
    - ``resolution``: resolution name.

    Sky patches occupy the first half and sink/ground patches the second. Patch
    indices are shared by every cell.
    """
    return self._patches_data

  @patches_data.setter
  def patches_data(self, value):
    # todo: @Laura, this setter needs to be documented
    self._patches_data = value

  @property
  def lvi(self):
    """
    Perez (1993) relative sky radiance per patch per timestep.
    Shape: (n_patches, n_timesteps). None if not computed (e.g. isotropic model).
    Nighttime timesteps (solar_elev ≤ 0) are set to 0 before storage.
    """
    # todo: @Laura, please, use a clearer name
    return self._lvi

  @lvi.setter
  def lvi(self, value):
    # todo: @Laura, this setter needs to be documented
    self._lvi = value

  @property
  def energy_input(self):
    """
    Get annual sky energy input (beam + diffuse) over the terrain aperture in Joules
    :return: None or float
    """
    return self._energy_input

  @energy_input.setter
  def energy_input(self, value):
    """
    Set annual sky energy input (beam + diffuse) over the terrain aperture in Joules
    :param value: float
    """
    self._energy_input = value

  @property
  def energy_absorbed(self):
    """
    Get annual energy absorbed by all district cells in Joules
    :return: None or float
    """
    return self._energy_absorbed

  @energy_absorbed.setter
  def energy_absorbed(self, value):
    """
    Set annual energy absorbed by all district cells in Joules
    :param value: float
    """
    self._energy_absorbed = value

  @property
  def energy_to_sky(self):
    """
    Get annual energy reflected back to the sky in Joules
    :return: None or float
    """
    return self._energy_to_sky

  @energy_to_sky.setter
  def energy_to_sky(self, value):
    """
    Set annual energy reflected back to the sky in Joules
    :param value: float
    """
    self._energy_to_sky = value

  @property
  def energy_to_sink(self):
    """
    Get annual energy reflected past the terrain edge (sink) in Joules
    :return: None or float
    """
    return self._energy_to_sink

  @energy_to_sink.setter
  def energy_to_sink(self, value):
    """
    Set annual energy reflected past the terrain edge (sink) in Joules
    :param value: float
    """
    self._energy_to_sink = value

  @property
  def uncomputed_energy(self):
    """
    Get annual reflected energy transmitted through 'transmissive' cells and dropped
    by the model (known limitation of the reflected-radiation model) in Joules
    :return: None or float
    """
    return self._uncomputed_energy

  @uncomputed_energy.setter
  def uncomputed_energy(self, value):
    """
    Set annual reflected energy transmitted through 'transmissive' cells and dropped
    by the model in Joules
    :param value: float
    """
    self._uncomputed_energy = value

  @property
  def energy_balance(self):
    """
    Get annual energy balance error in Joules:
    (absorbed + to sky + to sink + uncomputed) - input
    :return: None or float
    """
    return self._energy_balance

  @energy_balance.setter
  def energy_balance(self, value):
    """
    Set annual energy balance error in Joules
    :param value: float
    """
    self._energy_balance = value
