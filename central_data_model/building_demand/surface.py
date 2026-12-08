"""
Surface module
SPDX - License - Identifier: LGPL - 3.0 - or -later
Copyright © 2022 Concordia CERC group
Project Coder Guille Gutierrez guillermo.gutierrezmorote@concordia.ca
Code contributors: Pilar Monsalvete Alvarez de Uribarri pilar.monsalvete@concordia.ca
"""

from __future__ import annotations

import math
import uuid
from typing import List, Union
from helpers.attributes.polygon import Polygon
from central_data_model.building_demand.thermal_boundary import ThermalBoundary
import helpers.constants as cte


class Surface:
  """Physical polygon and, after discretization, a calculation cell.

  The same class appears at two levels in this assignment: building,
  vegetation and terrain surfaces contain ``cells``, and each cell is another
  ``Surface`` with its own polygon. The models primarily iterate over these
  cells rather than over the original surfaces.

  Fields relevant to a C/C++ export
  ---------------------------------
  Geometry input:
    ``id``, ``type``, ``perimeter_polygon``, reflectivity, transmissivity and
    ``is_shared_wall``.
  Hipatia View output:
    ``viewed_surfaces``, ``transmissivity_patches`` and
    ``weights_sky_patches``.
  Hipatia Rad output:
    irradiance dictionaries and ``radiation_metrics``.

  Many other attributes belong to the general urban model and are not consumed
  by this assignment. They do not need to be reproduced in the native structure
  when they are not used by the ported function.
  """
  def __init__(self, solid_polygon, perimeter_polygon, holes_polygons=None, name=None, surface_type=None):
    # --- Identity and static geometry ---
    self._type = surface_type
    self._name = name
    self._id = None
    self._azimuth = None
    self._zenith_angle = None
    self._area = None
    self._lower_corner = None
    self._upper_corner = None
    self._perimeter_polygon = perimeter_polygon
    self._holes_polygons = holes_polygons
    self._solid_polygon = solid_polygon
    # Dimensionless optical properties; absorptivity = 1 - rho - tau.
    self._short_wave_reflectivity = None
    self._short_wave_transmissivity = None
    self._long_wave_emissivity = None
    self._inverse = None
    self._associated_thermal_boundary = None
    self._percentage_shared = None
    self._surface_cells = None
    # --- Per-cell geometry state written by Hipatia View ---
    self._is_shared_wall = False
    self._viewed_surfaces = None
    self._transmissivity_patches = None
    self._weights_sky_patches = None

    # --- Short-wave series written by Hipatia Rad ---
    # Each dictionary uses key 'hour' and an (n_timesteps,) vector [W/m²].
    self._beam_irradiance = {}
    self._diffuse_irradiance = {}
    self._reflected_irradiance = {}
    self._global_irradiance = {}
    self._unoccluded_beam_irradiance = None
    self._unoccluded_diffuse_irradiance = None
    self._unoccluded_reflected_irradiance = None
    self._radiation_metrics = None

    # --- General thermal variables; not part of the captured thermal input ---
    self._temperature = {}
    self._sky_longwave_irradiance = {}
    self._longwave_radiosity = {}
    self._convective_coefficient = None
    self._radiative_coefficient = None

  @property
  def name(self):
    """
    Get the surface name
    :return: str
    """
    if self._name is None:
      self._name = str(uuid.uuid4())
    return self._name

  @property
  def id(self):
    """Stable textual cell identifier.

    In the capture it approximately follows ``x_y_z_azimuth``. It is a label:
    it must not be converted to ``float`` or used to rebuild geometry. Matrices
    use the integer position in the flat cell list; the id is used to verify and
    rebuild that ordering.
    """
    if self._id is None:
      raise ValueError('Undefined surface id')
    return self._id

  @id.setter
  def id(self, value):
    """
    Set the surface id
    :param value: str
    """
    if value is not None:
      self._id = str(value)

  def _max_coord(self, axis):
    if axis == 'x':
      index = 0
    elif axis == 'y':
      index = 1
    elif axis == 'z':
      index = 2
    else:
      raise Exception
    max_coordinate = ''
    for point in self.perimeter_polygon.coordinates:
      if max_coordinate == '':
        max_coordinate = point[index]
      elif max_coordinate < point[index]:
        max_coordinate = point[index]
    return max_coordinate

  def _min_coord(self, axis):
    if axis == 'x':
      index = 0
    elif axis == 'y':
      index = 1
    elif axis == 'z':
      index = 2
    else:
      raise Exception
    min_coordinate = ''
    for point in self.perimeter_polygon.coordinates:
      if min_coordinate == '':
        min_coordinate = point[index]
      elif min_coordinate > point[index]:
        min_coordinate = point[index]
    return min_coordinate

  @property
  def lower_corner(self):
    """
    Get surface's lower corner [x, y, z]
    :return: [float]
    """
    if self._lower_corner is None:
      self._lower_corner = [self._min_coord('x'), self._min_coord('y'), self._min_coord('z')]
    return self._lower_corner

  @property
  def upper_corner(self):
    """
    Get surface's upper corner [x, y, z]
    :return: [float]
    """
    if self._upper_corner is None:
      self._upper_corner = [self._max_coord('x'), self._max_coord('y'), self._max_coord('z')]
    return self._upper_corner

  @property
  def perimeter_area(self):
    """
    Get perimeter surface area in square meters (opaque + transparent)
    :return: float
    """
    self._area = self.perimeter_polygon.area
    return self._area

  @property
  def azimuth(self):
    """
    Get surface azimuth in radians growing clockwise (North = 0, East = pi/2, South = -pi, West = -pi/2)
    A surface with a vertical normal (horizontal surface) has no physical
    azimuth; return the canonical value 0 instead of letting signed zero and
    floating-point noise choose an arbitrary direction.
    :return: float
    """
    if self._azimuth is None:
      normal = self.perimeter_polygon.normal
      if math.hypot(normal[0], normal[1]) < 1e-12:
        self._azimuth = 0.0
      else:
        _azimuth = math.atan2(normal[1], normal[0])   # Returns 0 = East
        self._azimuth = math.pi/2 - _azimuth  # for 0 = North
    return self._azimuth

  @property
  def zenith_angle(self):
    """
    Get surface zenith angle in radians (zenith = 0, horizon = pi/2)
    :return: float
    """
    if self._zenith_angle is None:
      self._zenith_angle = math.acos(self.perimeter_polygon.normal[2])
    return self._zenith_angle

  @property
  def type(self):
    # todo: this had sense when there were only buildings. Rethink to generalize it
    """
    Get surface type Ground, Wall, Roof or Terrain
    If the surface belongs to terrain, it should be defined in the importer, otherwise,
    this function decides whether it is Ground, Wall or Roof
    :return: str
    """
    if self._type is None:
      inclination_cos = math.cos(self.zenith_angle)
      # 170 degrees
      if inclination_cos <= -0.98:
        self._type = 'Ground'
      # between 80 and 100 degrees
      elif abs(inclination_cos) <= 0.17:
        self._type = 'Wall'
      else:
        self._type = 'Roof'
    return self._type

  @property
  def perimeter_polygon(self) -> Polygon:
    """
    Get a polygon surface defined by the perimeter, merging solid and holes
    :return: Polygon
    """
    return self._perimeter_polygon

  @property
  def solid_polygon(self) -> Polygon:
    """
    Get the solid surface
    :return: Polygon
    """
    return self._solid_polygon

  @solid_polygon.setter
  def solid_polygon(self, value):
    """
    Set the solid surface
    :return: Polygon
    """
    self._solid_polygon = value

  @property
  def holes_polygons(self) -> Union[List[Polygon], None]:
    """
    Get hole surfaces, a list of hole polygons found in the surface
    :return: None, [] or [Polygon]
    None -> not known whether holes exist in reality or not due to low level of detail of input data
    [] -> no holes in the surface
    [Polygon] -> one or more holes in the surface
    """
    return self._holes_polygons

  @holes_polygons.setter
  def holes_polygons(self, value):
    """
    Set the hole surfaces
    :param value: [Polygon]
    """
    self._holes_polygons = value

  @property
  def short_wave_reflectivity(self):
    """
    Get the short wave reflectivity, this includes all solar spectrum, visible and not visible
    The absorptivity as an opaque surface, can be calculated as 1-short_wave_reflectivity-short_wave_transmissivity
    :return: float
    """
    return self._short_wave_reflectivity

  @short_wave_reflectivity.setter
  def short_wave_reflectivity(self, value):
    """
    Set the short wave reflectivity, this includes all solar spectrum, visible and not visible
    The absorptivity as an opaque surface, can be calculated as 1-short_wave_reflectivity-short_wave_transmissivity
    :param value: float
    """
    self._short_wave_reflectivity = value

  @property
  def short_wave_transmissivity(self):
    """
    Get the short wave transmissivity, this includes all solar spectrum, visible and not visible
    The absorptivity as an opaque surface, can be calculated as 1-short_wave_reflectivity-short_wave_transmissivity
    :return: float
    """
    return self._short_wave_transmissivity

  @short_wave_transmissivity.setter
  def short_wave_transmissivity(self, value):
    """
    Set the short wave transmissivity, this includes all solar spectrum, visible and not visible
    The absorptivity as an opaque surface, can be calculated as 1-short_wave_reflectivity-short_wave_transmissivity
    :param value: float
    """
    self._short_wave_transmissivity = value

  @property
  def long_wave_emissivity(self):
    """
    Get the long wave emissivity af the surface
    The thermal absorptivity can be calculated as 1-long_wave_emissivity
    :return: float
    """
    return self._long_wave_emissivity

  @long_wave_emissivity.setter
  def long_wave_emissivity(self, value):
    """
    Set the long wave emissivity af the surface
    The thermal absorptivity can be calculated as 1-long_wave_emissivity
    :param value: float
    """
    self._long_wave_emissivity = value

  @property
  def inverse(self) -> Surface:
    """
    Get the inverse surface (the same surface pointing backwards)
    :return: Surface
    """
    if self._inverse is None:
      new_solid_polygon = Polygon(self.solid_polygon.inverse)
      new_perimeter_polygon = Polygon(self.perimeter_polygon.inverse)
      new_holes_polygons = []
      if self.holes_polygons is not None:
        for hole in self.holes_polygons:
          new_holes_polygons.append(Polygon(hole.inverse))
      else:
        new_holes_polygons = None
      self._inverse = Surface(new_solid_polygon, new_perimeter_polygon, new_holes_polygons, cte.VIRTUAL_INTERNAL)
    return self._inverse

  @property
  def associated_thermal_boundary(self) -> Union[None, ThermalBoundary]:
    """
    Get the thermal boundary that has this surface as external face
    :return: None or ThermalBoundary
    """
    return self._associated_thermal_boundary

  @associated_thermal_boundary.setter
  def associated_thermal_boundary(self, value):
    """
    Set the boundary that has this surface as external face
    :param value: None or ThermalBoundary
    """
    self._associated_thermal_boundary = value

  @property
  def percentage_shared(self):
    """
    Get percentage of the wall shared with other walls
    :return: float
    """
    return self._percentage_shared

  @percentage_shared.setter
  def percentage_shared(self, value):
    """
    Set percentage of the wall shared with other walls
    :param value: float
    """
    self._percentage_shared = value

  @property
  def is_shared_wall(self) -> bool:
    """
    Get whether this cell belongs to a shared wall between buildings
    :return: bool
    """
    return self._is_shared_wall

  @is_shared_wall.setter
  def is_shared_wall(self, value: bool):
    """
    Set whether this cell belongs to a shared wall between buildings
    :param value: bool
    """
    self._is_shared_wall = bool(value)

  @property
  def viewed_surfaces(self):
    """
    Get the viewed surfaces array for this cell: 1D array of shape (n_patches,)
    where each entry indicates what each patch direction sees from this cell
    ('sky', 'sink', 'self', a flat cell index integer, or None for every patch of a shared-wall cell).

    For C/C++, replace this ``object`` array with an integer array containing
    reserved codes for sky/sink/self/none and non-negative cell indices. Choosing
    those codes is part of the interface design.
    :return: np.ndarray or None
    """
    return self._viewed_surfaces

  @viewed_surfaces.setter
  def viewed_surfaces(self, value):
    """
    Set the viewed surfaces array for this cell.
    :param value: np.ndarray of shape (n_patches,)
    """
    self._viewed_surfaces = value

  @property
  def transmissivity_patches(self):
    """
    Get the transmissivity_patches array for this cell: 1D array of shape (n_patches,)
    where each entry indicates the transmissivity of each patch direction for this cell.
    Values range from 0 (opaque) to 1 (clear); vegetation may produce intermediate
    values. Patch indices match ``District.patches_data``.
    :return: np.ndarray or None
    """
    return self._transmissivity_patches

  @transmissivity_patches.setter
  def transmissivity_patches(self, value):
    """
    Set the transmissivity_patches array for this cell.
    :param value: np.ndarray of shape (n_patches,)
    """
    self._transmissivity_patches = value

  @property
  def beam_irradiance(self) -> dict:
    """
    Get the beam irradiance on this surface in W/m²
    :return: dict
    """
    return self._beam_irradiance

  @beam_irradiance.setter
  def beam_irradiance(self, value):
    """
    Set the direct irradiance on this surface in W/m2
    :param value: dictionary
    """
    self._beam_irradiance = value

  @property
  def diffuse_irradiance(self) -> dict:
    """
    Get the diffuse irradiance on this surface in W/m²
    :return: dict
    """
    return self._diffuse_irradiance

  @diffuse_irradiance.setter
  def diffuse_irradiance(self, value):
    """
    Set the diffuse irradiance on this surface in W/m²
    :param value: dictionary
    """
    self._diffuse_irradiance = value

  @property
  def reflected_irradiance(self) -> dict:
    """
    Get the reflected irradiance on this surface in W/m²
    :return: dict
    """
    return self._reflected_irradiance

  @reflected_irradiance.setter
  def reflected_irradiance(self, value):
    """
    Set the reflected irradiance on this surface in W/m²
    :param: value: dictionary
    """
    self._reflected_irradiance = value

  @property
  def global_irradiance(self) -> dict:
    """
    Get the global irradiance on this surface in W/m²
    (direct + diffuse + reflected)
    :return: dict
    """
    return self._global_irradiance

  @global_irradiance.setter
  def global_irradiance(self, value):
    """
    Set the global irradiance on this surface in W/m²
    :param value: dictionary
    """
    self._global_irradiance = value

  @property
  def unoccluded_beam_irradiance(self):
    """
    Get the beam irradiance this cell would receive with no obstructions in W/m²,
    i.e. the same cell, with the same orientation, alone on an infinite flat plane.
    Reference used by the shading metrics.
    :return: np.ndarray of shape (n_timesteps,) or None
    """
    return self._unoccluded_beam_irradiance

  @unoccluded_beam_irradiance.setter
  def unoccluded_beam_irradiance(self, value):
    """
    Set the unoccluded beam irradiance on this cell in W/m²
    :param value: np.ndarray of shape (n_timesteps,)
    """
    self._unoccluded_beam_irradiance = value

  @property
  def unoccluded_diffuse_irradiance(self):
    """
    Get the diffuse irradiance this cell would receive with no obstructions in W/m²,
    from its purely geometric sky view factor.
    :return: np.ndarray of shape (n_timesteps,) or None
    """
    return self._unoccluded_diffuse_irradiance

  @unoccluded_diffuse_irradiance.setter
  def unoccluded_diffuse_irradiance(self, value):
    """
    Set the unoccluded diffuse irradiance on this cell in W/m²
    :param value: np.ndarray of shape (n_timesteps,)
    """
    self._unoccluded_diffuse_irradiance = value

  @property
  def unoccluded_reflected_irradiance(self):
    """
    Get the reflected irradiance this cell would receive with no obstructions in W/m²,
    reflected by the terrain only.
    :return: np.ndarray of shape (n_timesteps,) or None
    """
    return self._unoccluded_reflected_irradiance

  @unoccluded_reflected_irradiance.setter
  def unoccluded_reflected_irradiance(self, value):
    """
    Set the unoccluded reflected irradiance on this cell in W/m²
    :param value: np.ndarray of shape (n_timesteps,)
    """
    self._unoccluded_reflected_irradiance = value

  @property
  def radiation_metrics(self):
    """
    Get the radiation metrics dictionary with monthly and annual values
    :return: dict or None
    """
    return self._radiation_metrics

  @radiation_metrics.setter
  def radiation_metrics(self, value):
    """
    Set the radiation metrics dictionary
    :param value: dict with keys 'Month', 'Year'
    """
    self._radiation_metrics = value

  @property
  def temperature(self):
    """
    Get the surface temperature on this surface in °C
    :return: dict
    """
    return self._temperature

  @temperature.setter
  def temperature(self, value):
    """
    Set the surface temperature on this surface in ºC
    :param value: dictionary
    """
    self._temperature = value

  @property
  def cells(self) -> Union[None, List[Surface]]:
    """
    Get surface cells
    :return: [Surface]
    """
    return self._surface_cells

  @cells.setter
  def cells(self, value):
    """
    Set surface cells
    :param value: [Surface]
    """
    self._surface_cells = value

  @property
  def sky_longwave_irradiance(self) -> dict:
    """
    Get the sky irradiance on this surface in W/m2
    :return: dict
    """
    return self._sky_longwave_irradiance

  @sky_longwave_irradiance.setter
  def sky_longwave_irradiance(self, value):
    """
    Set the sky irradiance on this surface in W/m2
    :param value: dictionary
    """
    self._sky_longwave_irradiance = value

  @property
  def longwave_radiosity(self) -> dict:
    """
    Get the outgoing longwave radiosity from the cell in W/m2
    :return: dict
    """
    return self._longwave_radiosity

  @longwave_radiosity.setter
  def longwave_radiosity(self, value):
    """
    Set the outgoing longwave radiosity from the cell in W/m2
    :param value: dictionary
    """
    self._longwave_radiosity = value

  @property
  def weights_sky_patches(self):
    """
    Get the projected solid angle (cos(theta) * delta_omega) for each sky patch for this cell in sr.
    :return: np.ndarray of shape (n_sky_patches,) or None
    """
    return self._weights_sky_patches

  @weights_sky_patches.setter
  def weights_sky_patches(self, value):
    """
    Get the projected solid angle (cos(theta) * delta_omega) for each sky patch for this cell in sr.
    :return: np.ndarray of shape (n_sky_patches,) or None
    """
    self._weights_sky_patches = value

  @property
  def convective_coefficient(self) -> Union[None, float]:
    """
    Get the convective heat transfer coefficient for the cell (W/m2K)
    :return: None or float
    """
    return self._convective_coefficient

  @convective_coefficient.setter
  def convective_coefficient(self, value):
    """
    Set the convective heat transfer coefficient for the cell (W/m2K)
    :param value: float
    """
    if value is not None:
      self._convective_coefficient = value

  @property
  def radiative_coefficient(self) -> Union[None, float]:
    """
    Get the radiative heat transfer coefficient for the cell (W/m2K)
    :return: None or float
    """
    return self._radiative_coefficient

  @radiative_coefficient.setter
  def radiative_coefficient(self, value):
    """
    Set the convective heat transfer coefficient for the cell (W/m2K)
    :param value: float
    """
    if value is not None:
      self._radiative_coefficient = value
