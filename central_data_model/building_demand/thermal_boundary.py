"""
ThermalBoundary module
SPDX - License - Identifier: LGPL - 3.0 - or -later
Copyright © 2022 Concordia CERC group
Project Coder Guille Gutierrez guillermo.gutierrezmorote@concordia.ca
Code contributors: Pilar Monsalvete Alvarez de Uribarri pilar.monsalvete@concordia.ca
"""

import uuid
from typing import List, Union, TypeVar
from central_data_model.building_demand.layer import Layer
from central_data_model.building_demand.thermal_opening import ThermalOpening
from central_data_model.building_demand.internal_zone import InternalZone
from central_data_model.building_demand.conduction_transfer_function_coefficients \
  import ConductionTransferFunctionCoefficients

Surface = TypeVar('Surface')


class ThermalBoundary:
  """
  ThermalBoundary class
  """
  def __init__(self, parent_surface, opaque_area, windows_areas):
    self._parent_surface = parent_surface
    self._opaque_area = opaque_area
    self._windows_areas = windows_areas
    self._id = None
    self._internal_zone = None
    self._thermal_openings = None
    self._layers = None
    self._thickness = None
    self._internal_surface = None
    self._external_surface = None
    self._window_ratio = 0
    self._window_ratio_to_be_calculated = False
    if self._windows_areas is not None:
      self._window_ratio_to_be_calculated = True
    self._internal_heat_flux = None
    self._external_heat_flux = None
    self._conduction_transfer_function_coefficients = None

  @property
  def id(self):
    """
    Get thermal zone id, a universally unique identifier randomly generated
    :return: str
    """
    if self._id is None:
      self._id = uuid.uuid4()
    return self._id

  @property
  def parent_surface(self) -> Surface:
    """
    Get the surface that belongs to the thermal boundary, considered the external surface of that boundary
    :return: Surface
    """
    return self._parent_surface

  @property
  def internal_zone(self) -> InternalZone:
    """
    Get the internal zone delimited by the thermal boundary
    :return: InternalZone
    """
    return self._internal_zone

  @internal_zone.setter
  def internal_zone(self, value):
    """
    Get the internal zone delimited by the thermal boundary
    :param value: InternalZone
    """
    self._internal_zone = value

  @property
  def opaque_area(self):
    """
    Get the thermal boundary area in square meters
    :return: float
    """
    return float(self._opaque_area)

  @property
  def thickness(self):
    """
    Get the thermal boundary thickness in meters
    :return: float
    """
    if self._thickness is None:
      self._thickness = 0.0
      if self.layers is not None:
        for layer in self.layers:
          if not layer.no_mass:
            self._thickness += layer.thickness
    return self._thickness

  @property
  def thermal_openings(self) -> Union[None, List[ThermalOpening]]:
    """
    Get thermal boundary thermal openings
    :return: None or [ThermalOpening]
    """
    if self._thermal_openings is None:
      if self.windows_areas is not None:
        if len(self.windows_areas) > 0:
          self._thermal_openings = []
          for window_area in self.windows_areas:
            thermal_opening = ThermalOpening()
            thermal_opening.area = window_area
            self._thermal_openings.append(thermal_opening)
        else:
          self._thermal_openings = []
      else:
        if self.window_ratio is not None:
          if self.window_ratio == 0:
            self._thermal_openings = []
          else:
            thermal_opening = ThermalOpening()
            if self.window_ratio == 1:
              _area = self.opaque_area
            else:
              _area = self.opaque_area * self.window_ratio / (1-self.window_ratio)
            thermal_opening.area = _area
            self._thermal_openings = [thermal_opening]
        else:
          self._thermal_openings = []
    else:
      if self.windows_areas is not None:
        return self._thermal_openings
      if self.window_ratio is not None:
        if self.window_ratio == 0:
          self._thermal_openings = []
        else:
          if len(self._thermal_openings) == 0:
            thermal_opening = ThermalOpening()
            if self.window_ratio == 1:
              _area = self.opaque_area
            else:
              _area = self.opaque_area * self.window_ratio / (1-self.window_ratio)
            thermal_opening.area = _area
            self._thermal_openings = [thermal_opening]
          else:
            for _thermal_opening in self._thermal_openings:
              if self.window_ratio == 1:
                _area = self.opaque_area
              else:
                _area = self.opaque_area * self.window_ratio / (1-self.window_ratio)
              _thermal_opening.area = _area
              self._thermal_openings = [_thermal_opening]
    return self._thermal_openings

  @property
  def layers(self) -> List[Layer]:
    """
    Get thermal boundary layers
    :return: [Layers]
    """
    return self._layers

  @layers.setter
  def layers(self, value):
    """
    Set thermal boundary layers
    :param value: [Layer]
    """
    self._layers = value

  @property
  def type(self):
    """
    Get thermal boundary surface type
    :return: str
    """
    return self.parent_surface.type

  @property
  def window_ratio(self) -> Union[None, float]:
    """
    Get thermal boundary window ratio
    It returns the window ratio calculated as the total windows' areas in a wall divided by
    the total (opaque + transparent) area of that wall if windows are defined in the geometry imported.
    If not, it returns the window ratio imported from an external source (e.g. construction library, manually assigned).
    If none of those sources are available, it returns None.
    :return: float
    """
    if self._window_ratio_to_be_calculated:
      if len(self.windows_areas) == 0:
        self._window_ratio = 0
      else:
        total_window_area = 0
        for window_area in self.windows_areas:
          total_window_area += window_area
        self._window_ratio = total_window_area / (self.opaque_area + total_window_area)
    return self._window_ratio

  @window_ratio.setter
  def window_ratio(self, value):
    """
    Set thermal boundary window ratio from external source
    :param value: float
    """
    self._window_ratio = value

  @property
  def windows_areas(self) -> [float]:
    """
    Get windows areas
    :return: [float]
    """
    return self._windows_areas

  @property
  def internal_surface(self) -> Surface:
    """
    Get the internal surface of the thermal boundary
    :return: Surface
    """
    if self._internal_surface is None:
      self._internal_surface = self.parent_surface.inverse
      # The agreement is that the layers are defined from outside to inside
      internal_layer = self.layers[len(self.layers) - 1]
      if internal_layer.solar_absorptivity is not None:
        self._internal_surface.short_wave_reflectivity = 1 - internal_layer.solar_absorptivity
        self._internal_surface.long_wave_emissivity = 1 - internal_layer.solar_absorptivity

    return self._internal_surface

  @property
  def external_surface(self) -> Surface:
    if self._external_surface is None:
      # The agreement is that the layers are defined from outside to inside
      self._external_surface = self.parent_surface
      if self.layers[0].solar_absorptivity is not None:
        self._external_surface.short_wave_reflectivity = 1 - self.layers[0].solar_absorptivity
        self._external_surface.long_wave_emissivity = 1 - self.layers[0].solar_absorptivity
    return self._external_surface

  @property
  def internal_heat_flux(self) -> Union[None, float]:
    """
    Get the internal heat flux associated to the thermal boundary (W/m2)
    Positive values indicate flux leaving the interior space (heating load)
    Negative values indicate flux entering the interior space (cooling load)
    :return: None or float
    """
    return self._internal_heat_flux

  @internal_heat_flux.setter
  def internal_heat_flux(self, value):
    """
    Set the internal heat flux associated to the thermal boundary (W/m2)
    Positive values indicate flux leaving the interior space (heating load)
    Negative values indicate flux entering the interior space (cooling load)
    :param value: float
    """
    if value is not None:
      self._internal_heat_flux = value

  @property
  def external_heat_flux(self) -> Union[None, float]:
    """
    Get the external heat flux associated to the thermal boundary (W/m2)
    Positive values indicate outgoing flux from the building (toward the outdoors)
    Negative values indicate incoming flux into the building (toward the indoors)
    :return: None or float
    """
    return self._external_heat_flux

  @external_heat_flux.setter
  def external_heat_flux(self, value):
    """
    Set the external heat flux associated to the thermal boundary (W/m2)
    Positive values indicate outgoing flux from the building (toward the outdoors)
    Negative values indicate incoming flux into the building (toward the indoors)
    :param value: float
    """
    if value is not None:
      self._external_heat_flux = value

  @property
  def conduction_transfer_function_coefficients(self) -> ConductionTransferFunctionCoefficients:
    """
    Get conduction transfer function a, b, c and d coefficients
    :return: ConductionTransferFunctionCoefficients
    """
    return self._conduction_transfer_function_coefficients

  @conduction_transfer_function_coefficients.setter
  def conduction_transfer_function_coefficients(self, value):
    """
    Set conduction transfer function a, b, c and d coefficients
    :param value: ConductionTransferFunctionCoefficients
    """
    self._conduction_transfer_function_coefficients = value
