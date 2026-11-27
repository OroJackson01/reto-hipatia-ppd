"""
Terrain module
Copyright © 2026 MMT department-University of Cadiz
Project Coder Pilar Monsalvete Alvarez de Uribarri pilar.monsalvete@uca.es
"""
from typing import TypeVar, Union, List

from central_data_model.city_object import CityObject
from central_data_model.building_demand.surface import Surface
from helpers.attributes.polygon import Polygon
from central_data_model.building_demand.layer import Layer

District = TypeVar('District')


class Terrain(CityObject):
  """
  Terrain(CityObject) class
  """
  def __init__(self, name, surfaces, buildings_footprints=None):
    super().__init__(name, surfaces)
    self._aliases = []
    self._type = 'terrain'
    self._buildings_footprints = buildings_footprints
    self._area = None
    self._perimeter_surface = surfaces[0]
    self._perimeter_surface.cells = [self._perimeter_surface]
    self._min_coord = [self._perimeter_surface.lower_corner[0], self._perimeter_surface.lower_corner[1], self._perimeter_surface.lower_corner[2]]
    self._max_coord = [self._perimeter_surface.upper_corner[0], self._perimeter_surface.upper_corner[1], self._perimeter_surface.upper_corner[2]]
    self._soil_composition = None

  @property
  def area(self):
    """
    Get total area as the area of the polygon minus the buildings footprints in m2
    :return: float
    """
    if self._area is None:
      area = self.perimeter_surface.perimeter_polygon.area
      for foot_print in self.perimeter_surface.holes_polygons:
        area -= foot_print.area
      self._area = area
    return self._area

  @property
  def perimeter_surface(self) -> Surface:
    """
    Get the perimeter surface that defines the terrain, including building footprints
    :return: Surface
    """
    self._perimeter_surface.holes_polygons = self.buildings_footprints
    return self._perimeter_surface

  @property
  def buildings_footprints(self) -> Union[None, List[Polygon]]:
    """
    Get the footprints of all buildings inside the terrain
    :return: List[Polygon]
    """
    return self._buildings_footprints

  @buildings_footprints.setter
  def buildings_footprints(self, value):
    """
    Set the footprints of all buildings inside the terrain
    :param value: List[Polygon]
    """
    self._buildings_footprints = value

  @property
  def soil_composition(self) -> List[Layer]:
    """
    Get soil composition, i.e. the layers from top down including whatever construction is on top (streets layers...)
    :return: [Layer]
    """
    return self._soil_composition

  @soil_composition.setter
  def soil_composition(self, value):
    """
    Set soil composition, i.e. the layers from top down including whatever construction is on top (streets layers...)
    :param value: [Layer]
    """
    self._soil_composition = value
