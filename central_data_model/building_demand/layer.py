"""
Layers module
SPDX - License - Identifier: LGPL - 3.0 - or -later
Copyright © 2022 Concordia CERC group
Project Coder Guille Gutierrez guillermo.gutierrezmorote@concordia.ca
"""

import uuid
from typing import Union


class Layer:
  """
  Layer class
  """
  def __init__(self):
    self._thickness = None
    self._id = None
    self._name = None
    self._conductivity = None
    self._specific_heat = None
    self._density = None
    self._solar_absorptivity = None
    self._thermal_absorptivity = None
    self._visible_absorptivity = None
    self._no_mass = False
    self._thermal_resistance = None

  @property
  def id(self):
    """
    Get layer id, a universally unique identifier randomly generated
    :return: str
    """
    if self._id is None:
      self._id = uuid.uuid4()
    return self._id

  @property
  def thickness(self) -> Union[None, float]:
    """
    Get layer thickness in meters
    :return: None or float
    """
    return self._thickness

  @thickness.setter
  def thickness(self, value):
    """
    Get layer thickness in meters
    :param value: float
    """
    if value is not None:
      self._thickness = float(value)

  @property
  def material_name(self):
    """
    Get material name
    :return: str
    """
    return self._name

  @material_name.setter
  def material_name(self, value):
    """
    Set material name
    :param value: string
    """
    self._name = str(value)

  @property
  def conductivity(self) -> Union[None, float]:
    """
    Get material conductivity in W/mK
    :return: None or float
    """
    return self._conductivity

  @conductivity.setter
  def conductivity(self, value):
    """
    Set material conductivity in W/mK
    :param value: float
    """
    if value is not None:
      self._conductivity = float(value)

  @property
  def specific_heat(self) -> Union[None, float]:
    """
    Get material conductivity in J/kgK
    :return: None or float
    """
    return self._specific_heat

  @specific_heat.setter
  def specific_heat(self, value):
    """
    Get material conductivity in J/kgK
    :param value: float
    """
    if value is not None:
      self._specific_heat = float(value)

  @property
  def density(self) -> Union[None, float]:
    """
    Get material density in kg/m3
    :return: None or float
    """
    return self._density

  @density.setter
  def density(self, value):
    """
    Set material density
    :param value: float
    """
    if value is not None:
      self._density = float(value)

  @property
  def solar_absorptivity(self) -> Union[None, float]:
    """
    Get material solar absorptivity
    :return: None or float
    """
    return self._solar_absorptivity

  @solar_absorptivity.setter
  def solar_absorptivity(self, value):
    """
    Set material solar absorptivity
    :param value: float
    """
    if value is not None:
      self._solar_absorptivity = float(value)

  @property
  def thermal_absorptivity(self) -> Union[None, float]:
    """
    Get material thermal absorptivity
    :return: None or float
    """
    return self._thermal_absorptivity

  @thermal_absorptivity.setter
  def thermal_absorptivity(self, value):
    """
    Set material thermal absorptivity
    :param value: float
    """
    if value is not None:
      self._thermal_absorptivity = float(value)

  @property
  def visible_absorptivity(self) -> Union[None, float]:
    """
    Get material visible absorptivity
    :return: None or float
    """
    return self._visible_absorptivity

  @visible_absorptivity.setter
  def visible_absorptivity(self, value):
    """
    Set material visible absorptivity
    :param value: float
    """
    if value is not None:
      self._visible_absorptivity = float(value)

  @property
  def no_mass(self) -> Union[None, bool]:
    """
    Get material no mass flag
    :return: None or Boolean
    """
    return self._no_mass

  @no_mass.setter
  def no_mass(self, value):
    """
    Set material no mass flag
    :param value: Boolean
    """
    if value is not None:
      self._no_mass = value

  @property
  def thermal_resistance(self) -> Union[None, float]:
    """
    Get material thermal resistance in m2K/W
    :return: None or float
    """
    return self._thermal_resistance

  @thermal_resistance.setter
  def thermal_resistance(self, value):
    """
    Set material thermal resistance in m2K/W
    :param value: float
    """
    if value is not None:
      self._thermal_resistance = float(value)
