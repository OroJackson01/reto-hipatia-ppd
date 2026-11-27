"""
Vegetation module
Copyright © 2026 MMT department-University of Cadiz
Project Coder Pilar Monsalvete Alvarez de Uribarri pilar.monsalvete@uca.es
"""

import logging
from typing import List

import helpers.constants as cte
from central_data_model.city_object import CityObject
from central_data_model.building_demand.surface import Surface


class Vegetation(CityObject):
  """
  Vegetation(CityObject) class
  """
  def __init__(self, name, surfaces):
    super().__init__(name, surfaces)
    self._type = 'vegetation'
    self._bottom_surfaces = []
    self._vertical_surfaces = []
    self._top_surfaces = []

    for surface_id, surface in enumerate(self.surfaces):
      self._min_x = min(self._min_x, surface.lower_corner[0])
      self._min_y = min(self._min_y, surface.lower_corner[1])
      self._min_z = min(self._min_z, surface.lower_corner[2])
      self._max_x = max(self._max_x, surface.upper_corner[0])
      self._max_y = max(self._max_y, surface.upper_corner[1])
      self._max_z = max(self._max_z, surface.upper_corner[2])
      surface.id = surface_id
      if surface.type == cte.GROUND:
        self._bottom_surfaces.append(surface)
      elif surface.type == cte.WALL:
        self._vertical_surfaces.append(surface)
      elif surface.type == cte.ROOF:
        self._top_surfaces.append(surface)
      else:
        logging.error('Vegetation %s has an unexpected surface type %s.', self.name, surface.type)

  @property
  def vertical_surfaces(self) -> List[Surface]:
    """
    Get list of vertical surfaces that compound the vegetation
    :return: [Surface]
    """
    return self._vertical_surfaces

  @property
  def top_surfaces(self) -> List[Surface]:
    """
    Get list of top surfaces that compound the vegetation
    :return: [Surface]
    """
    return self._top_surfaces

  @property
  def bottom_surfaces(self) -> List[Surface]:
    """
    Get list of bottom surfaces that compound the vegetation
    :return: [Surface]
    """
    return self._bottom_surfaces
