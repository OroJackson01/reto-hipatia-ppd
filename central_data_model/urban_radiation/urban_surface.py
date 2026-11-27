"""
Urban Surface module
Copyright © 2025 MMT department-University of Cadiz
Project Coder Pilar Monsalvete pilar.monsalvete@uca.es
"""

from typing import Union, List


class UrbanSurface:
  """Parent surface grouping cells with the same geometry.

  This class is a lightweight representation of a wall, roof, vegetation or
  terrain surface. Hipatia View operates on its ``cells``, not on the parent
  surface itself. For a C/C++ export it is often convenient to store one surface
  table and one flat cell table, linked by ``first_cell``/``cell_count`` or by a
  ``cell_surface`` vector.

  Geometry conventions:

  - coordinates and areas use metres and square metres;
  - angles use radians;
  - normals and vertices use [East, North, Up] axes;
  - ``cells`` preserves the order defining the global cell index.
  """

  def __init__(self, name, surface_type, reflectivity, centroid, azimuth, normal_zenith_angle,
               area, zmax, normal, vertices, triangles, cells, is_vegetation):
    # Local identifier and category: Roof, Wall, Ground/Terrain, etc.
    self._name = name
    self._type = surface_type
    # Dimensionless short-wave optical property in the [0, 1] range.
    self._reflectivity = reflectivity
    # Parent-surface geometry. ``triangles`` is used for intersections.
    self._centroid = centroid
    self._azimuth = azimuth
    self._normal_zenith_angle = normal_zenith_angle
    self._area = area
    self._zmax = zmax
    self._normal = normal
    self._vertices = vertices
    self._triangles = triangles
    # Surface objects acting as calculation cells.
    self._cells = cells
    # Distinguishes semitransparent obstacles from ordinary opaque geometry.
    self._is_vegetation = is_vegetation

  @property
  def name(self):
    return self._name

  @property
  def type(self):
    return self._type

  @property
  def is_vegetation(self):
    return self._is_vegetation

  @property
  def reflectivity(self):
    return self._reflectivity

  @property
  def centroid(self):
    return self._centroid

  @property
  def azimuth(self):
    """
    Azimuth of the normal, clockwise from North, in [0, 2 pi) [rad]
    """
    return self._azimuth

  @property
  def normal_zenith_angle(self):
    """
    Angle between the normal and the vertical: 0 facing up, pi / 2 vertical [rad]
    """
    return self._normal_zenith_angle

  @property
  def area(self):
    return self._area

  @property
  def zmax(self):
    return self._zmax

  @property
  def normal(self):
    return self._normal

  @property
  def vertices(self):
    return self._vertices

  @property
  def triangles(self):
    return self._triangles


  @property
  def cells(self) -> Union[None, List]:
    """Calculation cells belonging to this surface, in stable order."""
    return self._cells

  @cells.setter
  def cells(self, value):
    self._cells = value

