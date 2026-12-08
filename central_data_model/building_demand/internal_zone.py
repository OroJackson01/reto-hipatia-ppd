"""
Layers Archetype module
Copyright © 2026 MMT department-University of Cadiz
Project Coder Pilar Monsalvete pilar.monsalvete@uca.es
"""
import math
import uuid
from typing import Union, TypeVar
from central_data_model.building_demand.usage import Usage
from helpers.attributes.polyhedron import Polyhedron

ThermalBoundary = TypeVar('ThermalBoundary')


class InternalZone:
  """
  InternalZone class
  """
  def __init__(self, surfaces, footprint_area, volume):
    self._surfaces = surfaces
    self._id = None
    self._geometry = None
    self._volume = volume
    self._footprint_area = footprint_area
    self._usages = None
    self._average_storey_height = None
    self._number_of_storeys = None
    self._thermal_boundaries = None
    self._additional_thermal_bridge_u_value = None
    self._effective_thermal_capacity = None
    self._indirectly_heated_area_ratio = None
    self._infiltration_rate_system_on = None
    self._infiltration_rate_system_off = None
    self._total_floor_area = None

  @property
  def id(self):
    """
    Get internal zone id, a universally unique identifier randomly generated
    :return: str
    """
    if self._id is None:
      self._id = uuid.uuid4()
    return self._id

  @property
  def geometry(self) -> Polyhedron:
    """
    Get internal zone geometry
    :return: Polyhedron
    """
    if self._geometry is None:
      polygons = []
      for surface in self.surfaces:
        polygons.append(surface.perimeter_polygon)
      self._geometry = Polyhedron(polygons)
    return self._geometry

  @property
  def surfaces(self):
    """
    Get internal zone surfaces
    :return: [Surface]
    """
    return self._surfaces

  @property
  def volume(self):
    """
    Get internal zone volume in cubic meters
    :return: float
    """
    return self._volume

  @property
  def footprint_area(self):
    """
    Get internal zone area in square meters
    :return: float
    """
    return self._footprint_area

  @property
  def mean_height(self):
    """
    Get internal zone mean height in meters
    :return: float
    """
    return self.volume / self.footprint_area

  @property
  def usages(self) -> [Usage]:
    """
    Get usage archetypes
    :return: [Usage]
    """
    return self._usages

  @usages.setter
  def usages(self, value):
    """
    Set usage archetypes
    :param value: [Usage]
    """
    self._usages = value

  @property
  def thermal_boundaries(self) -> [ThermalBoundary]:
    """
    Get thermal boundaries bounding with the internal zone
    :return: [ThermalBoundary]
    """
    return self._thermal_boundaries

  @thermal_boundaries.setter
  def thermal_boundaries(self, value):
    """
    Set thermal boundaries bounding with the internal zone
    :param value: [ThermalBoundary]
    """
    self._thermal_boundaries = value

  @property
  def additional_thermal_bridge_u_value(self) -> Union[None, float]:
    """
    Get thermal zone additional thermal bridge u value per footprint area W/m2K
    :return: None or float
    """
    return self._additional_thermal_bridge_u_value

  @additional_thermal_bridge_u_value.setter
  def additional_thermal_bridge_u_value(self, value):
    """
    Get thermal zone additional thermal bridge u value per footprint area W/m2K
    :param value: None or float
    """
    self._additional_thermal_bridge_u_value = value

  @property
  def effective_thermal_capacity(self) -> Union[None, float]:
    """
    Get thermal zone effective thermal capacity in J/m3K
    :return: None or float
    """
    return self._effective_thermal_capacity

  @effective_thermal_capacity.setter
  def effective_thermal_capacity(self, value):
    """
    Set thermal zone effective thermal capacity in J/m3K
    :param value: None or float
    """
    self._effective_thermal_capacity = value

  @property
  def indirectly_heated_area_ratio(self) -> Union[None, float]:
    """
    Get thermal zone indirectly heated area ratio
    :return: None or float
    """
    return self._indirectly_heated_area_ratio

  @indirectly_heated_area_ratio.setter
  def indirectly_heated_area_ratio(self, value):
    """
    Set thermal zone indirectly heated area ratio
    :param value: None or float
    """
    self._indirectly_heated_area_ratio = value

  @property
  def infiltration_rate_system_on(self):
    """
    Get thermal zone infiltration rate system on in air changes per second (1/s)
    :return: None or float
    """
    return self._infiltration_rate_system_on

  @infiltration_rate_system_on.setter
  def infiltration_rate_system_on(self, value):
    """
    Set thermal zone infiltration rate system on in air changes per second (1/s)
    :param value: None or float
    """
    self._infiltration_rate_system_on = value

  @property
  def infiltration_rate_system_off(self):
    """
    Get thermal zone infiltration rate system off in air changes per second (1/s)
    :return: None or float
    """
    return self._infiltration_rate_system_off

  @infiltration_rate_system_off.setter
  def infiltration_rate_system_off(self, value):
    """
    Get thermal zone infiltration rate system off in air changes per second (1/s)
    :param value: None or float
    """
    self._infiltration_rate_system_off = value

  @property
  def average_storey_height(self):
    """
    Get mean storey height in m
    :return: float
    """
    return self._average_storey_height

  @average_storey_height.setter
  def average_storey_height(self, value):
    """
    Set mean storey height in m
    :param value: float
    """
    self._average_storey_height = value

  @property
  def number_of_storeys(self) -> Union[None, int]:
    """
    Get building number of storeys above ground
    :return: None or int
    """
    if self.average_storey_height is not None:
      if self.average_storey_height > 0:
        self._number_of_storeys = int(math.floor(self.volume / self.footprint_area / self.average_storey_height))
    return self._number_of_storeys

  @number_of_storeys.setter
  def number_of_storeys(self, value):
    """
    Set building number of storeys above ground
    :param value: int
    """
    if value is not None:
      self._number_of_storeys = int(value)

  @property
  def total_floor_area(self):
    """
    Get the total floor area of this thermal zone in m2
    :return: float
    """
    if self._number_of_storeys is not None:
      self._total_floor_area = self.footprint_area * self._number_of_storeys
    return self._total_floor_area
