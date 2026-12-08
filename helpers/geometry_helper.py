"""
Geometry helper
SPDX - License - Identifier: LGPL - 3.0 - or -later
Copyright © 2022 Concordia CERC group
Project Coder Guille Gutierrez guillermo.gutierrezmorote@concordia.ca
Code contributors: Pilar Monsalvete Alvarez de Uribarri pilar.monsalvete@concordia.ca
"""

from pathlib import Path
from typing import Dict, Tuple, Union, List
try:
  import shapely.geometry
  from shapely.ops import unary_union, polygonize
except ImportError:
  shapely = None
  unary_union = polygonize = None

try:
  from PIL import Image
except ImportError:
  Image = None

try:
  from trimesh import Trimesh
  from trimesh import intersections
except ImportError:
  Trimesh = intersections = None
import numpy as np
import copy
import math

from helpers.attributes.polygon import Polygon
from helpers.attributes.polyhedron import Polyhedron
from helpers.location import Location
import helpers.constants as cte
from central_data_model.building_demand.surface import Surface


class MapPoint:
  """
  Map point class
  """
  def __init__(self, x, y):
    self._x = int(x)
    self._y = int(y)

  @property
  def x(self):
    """
    Get X Coordinate
    """
    return self._x

  @property
  def y(self):
    """
    Get Y Coordinate
    """
    return self._y

  def __str__(self):
    return f'({self.x}, {self.y})'

  def __len__(self):
    return 1

  def __getitem__(self, index):
    if index == 0:
      return self._x
    if index == 1:
      return self._y
    raise IndexError('Index error')


class GeometryHelper:
  """
  Geometry helper class
  """
  srs_transformations = {
    'urn:adv:crs:ETRS89_UTM32*DE_DHHN92_NH': 'epsg:25832'
  }

  @staticmethod
  def factor():
    """
    Set minimap resolution
    :return: None
    """
    return 0.5

  def __init__(self, delta=0, area_delta=0):
    self._delta = delta
    self._area_delta = area_delta

  @staticmethod
  def coordinate_to_map_point(coordinate, city):
    """
    Transform a real world coordinate to a minimap one
    :param coordinate: real world coordinate
    :param city: current city
    :return: None
    """
    factor = GeometryHelper.factor()
    return MapPoint(
      ((coordinate[0] - city.lower_corner[0]) * factor), ((coordinate[1] - city.lower_corner[1]) * factor)
    )

  @staticmethod
  def city_mapping(city, building_names=None, plot=False) -> Dict:
    """
    :param city: city to be mapped
    :param building_names: list of building names to be mapped or None
    :param plot: True if minimap image should be displayed
    :return: shared_information dictionary
    """
    lines_information = {}
    if building_names is None:
      building_names = [b.name for b in city.buildings]
    factor = GeometryHelper.factor()
    x = math.ceil((city.upper_corner[0] - city.lower_corner[0]) * factor) + 1
    y = math.ceil((city.upper_corner[1] - city.lower_corner[1]) * factor) + 1
    city_map = [['' for _ in range(y + 1)] for _ in range(x + 1)]
    map_info = [[{} for _ in range(y + 1)] for _ in range(x + 1)]
    img = Image.new('RGB', (x + 1, y + 1), "black")  # create a new black image
    city_image = img.load()  # create the pixel map
    for building_name in building_names:
      building = city.city_object(building_name)
      line = 0
      for ground in building.grounds:
        length = len(ground.perimeter_polygon.coordinates) - 1
        for i, coordinate in enumerate(ground.perimeter_polygon.coordinates):

          j = i + 1
          if i == length:
            j = 0
          next_coordinate = ground.perimeter_polygon.coordinates[j]
          distance = GeometryHelper.distance_between_points(coordinate, next_coordinate)
          steps = int(distance * factor * 2)
          if steps == 0:
            continue
          delta_x = (next_coordinate[0] - coordinate[0]) / steps
          delta_y = (next_coordinate[1] - coordinate[1]) / steps

          for k in range(0, steps):
            new_coordinate = (coordinate[0] + (delta_x * k), coordinate[1] + (delta_y * k))
            point = GeometryHelper.coordinate_to_map_point(new_coordinate, city)
            x = point.x
            y = point.y
            if city_map[x][y] == '':
              city_map[x][y] = building.name
              map_info[x][y] = {
                'line_start': (coordinate[0], coordinate[1]),
                'line_end': (next_coordinate[0], next_coordinate[1]),
              }
              city_image[x, y] = (100, 0, 0)
            elif city_map[x][y] != building.name:
              neighbour = city.city_object(city_map[x][y])
              neighbour_info = map_info[x][y]

              # prepare the keys
              neighbour_start_coordinate = f'{GeometryHelper.coordinate_to_map_point(neighbour_info["line_start"], city)}'
              building_start_coordinate = f'{GeometryHelper.coordinate_to_map_point(coordinate, city)}'
              neighbour_key = f'{neighbour.name}_{neighbour_start_coordinate}_{building_start_coordinate}'
              building_key = f'{building.name}_{building_start_coordinate}_{neighbour_start_coordinate}'

              # Add my neighbour info to my shared lines
              if building.name in lines_information and neighbour_key in lines_information[building.name]:
                shared_points = int(lines_information[building.name][neighbour_key]['shared_points'])
                lines_information[building.name][neighbour_key]['shared_points'] = shared_points + 1
              else:
                if building.name not in lines_information:
                  lines_information[building.name] = {}
                lines_information[building.name][neighbour_key] = {
                  'neighbour_name': neighbour.name,
                  'line_start': (coordinate[0], coordinate[1]),
                  'line_end': (next_coordinate[0], next_coordinate[1]),
                  'neighbour_line_start': neighbour_info['line_start'],
                  'neighbour_line_end': neighbour_info['line_end'],
                  'coordinate_start': f"{GeometryHelper.coordinate_to_map_point(coordinate, city)}",
                  'coordinate_end': f"{GeometryHelper.coordinate_to_map_point(next_coordinate, city)}",
                  'neighbour_start': f"{GeometryHelper.coordinate_to_map_point(neighbour_info['line_start'], city)}",
                  'neighbour_end': f"{GeometryHelper.coordinate_to_map_point(neighbour_info['line_end'], city)}",
                  'shared_points': 1
                }

              # Add my info to my neighbour shared lines
              if neighbour.name in lines_information and building_key in lines_information[neighbour.name]:
                shared_points = int(lines_information[neighbour.name][building_key]['shared_points'])
                lines_information[neighbour.name][building_key]['shared_points'] = shared_points + 1
              else:
                if neighbour.name not in lines_information:
                  lines_information[neighbour.name] = {}
                lines_information[neighbour.name][building_key] = {
                  'neighbour_name': building.name,
                  'line_start': neighbour_info['line_start'],
                  'line_end': neighbour_info['line_end'],
                  'neighbour_line_start': (coordinate[0], coordinate[1]),
                  'neighbour_line_end': (next_coordinate[0], next_coordinate[1]),
                  'neighbour_start': f"{GeometryHelper.coordinate_to_map_point(coordinate, city)}",
                  'neighbour_end': f"{GeometryHelper.coordinate_to_map_point(next_coordinate, city)}",
                  'coordinate_start': f"{GeometryHelper.coordinate_to_map_point(neighbour_info['line_start'], city)}",
                  'coordinate_end': f"{GeometryHelper.coordinate_to_map_point(neighbour_info['line_end'], city)}",
                  'shared_points': 1
                }

              if building.neighbours is None:
                building.neighbours = [neighbour]
              elif neighbour not in building.neighbours:
                building.neighbours.append(neighbour)
              if neighbour.neighbours is None:
                neighbour.neighbours = [building]
              elif building not in neighbour.neighbours:
                neighbour.neighbours.append(building)
          line += 1

    if plot:
      img.show()
    return lines_information

  @staticmethod
  def segment_list_to_trimesh(lines) -> Trimesh:
    """
    :param lines: lines
    :return: Transform a list of segments into a Trimesh
    """
    line_points = [lines[0][0], lines[0][1]]
    lines.remove(lines[0])
    while len(lines) > 1:
      i = 0
      for line in lines:
        i += 1
        if GeometryHelper.distance_between_points(line[0], line_points[len(line_points) - 1]) < 1e-8:
          line_points.append(line[1])
          lines.pop(i - 1)
          break
        if GeometryHelper.distance_between_points(line[1], line_points[len(line_points) - 1]) < 1e-8:
          line_points.append(line[0])
          lines.pop(i - 1)
          break
    polyhedron = Polyhedron(Polygon(line_points).triangles)
    trimesh = Trimesh(polyhedron.vertices, polyhedron.faces)
    return trimesh

  @staticmethod
  def _merge_meshes(mesh1, mesh2):
    v_1 = mesh1.vertices
    f_1 = mesh1.faces
    v_2 = mesh2.vertices
    f_2 = mesh2.faces
    length = len(v_1)
    v_merge = np.concatenate((v_1, v_2))
    f_merge = np.asarray(f_1)

    for item in f_2:
      point1 = item.item(0) + length
      point2 = item.item(1) + length
      point3 = item.item(2) + length
      surface = np.asarray([point1, point2, point3])
      f_merge = np.concatenate((f_merge, [surface]))

    mesh_merge = Trimesh(vertices=v_merge, faces=f_merge)
    mesh_merge.fix_normals()

    return mesh_merge

  @staticmethod
  def divide_mesh_by_plane(trimesh, normal_plane, point_plane):
    """
    Divide a mesh by a plane
    :param trimesh: Trimesh
    :param normal_plane: [x, y, z]
    :param point_plane: [x, y, z]
    :return: [Trimesh]
    """
    # The first mesh returns the positive side of the plane and the second the negative side.
    # If the plane does not divide the mesh (i.e. it does not touch it, or it is coplanar with one or more faces),
    # then it returns only the original mesh
    normal_plane_opp = [None] * len(normal_plane)
    for index, normal in enumerate(normal_plane):
      normal_plane_opp[index] = - normal

    section_1 = intersections.slice_mesh_plane(trimesh, normal_plane, point_plane)
    if section_1 is None:
      return [trimesh]
    lines = list(intersections.mesh_plane(trimesh, normal_plane, point_plane))
    cap = GeometryHelper.segment_list_to_trimesh(lines)
    trimesh_1 = GeometryHelper._merge_meshes(section_1, cap)

    section_2 = intersections.slice_mesh_plane(trimesh, normal_plane_opp, point_plane)
    if section_2 is None:
      return [trimesh_1]
    trimesh_2 = GeometryHelper._merge_meshes(section_2, cap)

    return [trimesh_1, trimesh_2]

  @staticmethod
  def get_location(latitude, longitude) -> Location:
    """
    Get Location from latitude and longitude
    :param latitude: Latitude
    :param longitude: Longitude
    :return: Location
    """
    _data_path = Path(Path(__file__).parent.parent / 'data/geolocation/cities15000.txt').resolve()
    latitude = float(latitude)
    longitude = float(longitude)
    distance = math.inf
    country = 'Unknown'
    city = 'Unknown'
    region_code = 'Unknown'
    time_zone = 'Unknown'
    with open(_data_path, 'r', encoding='utf-8') as file:
      for _, line in enumerate(file):
        fields = line.split('\t')
        file_city_name = fields[2]
        file_latitude = float(fields[4])
        file_longitude = float(fields[5])
        file_country_code = fields[8]
        admin1_code = fields[10]
        admin2_code = fields[11]

        new_distance = math.sqrt(pow((latitude - file_latitude), 2) + pow((longitude - file_longitude), 2))
        if distance > new_distance:
          distance = new_distance
          country = file_country_code
          city = file_city_name
          region_code = f'{file_country_code}.{admin1_code}.{admin2_code}'
    return Location(country, city, region_code, time_zone)

  @staticmethod
  def distance_between_points(vertex1, vertex2):
    """
    distance between points in an n-D Euclidean space
    :param vertex1: point or vertex
    :param vertex2: point or vertex
    :return: float
    """
    power = 0
    for dimension, current_vertex in enumerate(vertex1):
      power += math.pow(vertex2[dimension] - current_vertex, 2)
    distance = math.sqrt(power)
    return distance


class CuttingSurfaces:

  @staticmethod
  def _index(axis):
    if axis == 'x':
      index = 0
    elif axis == 'y':
      index = 1
    elif axis == 'z':
      index = 2
    else:
      raise Exception
    return index

  def divide_surface_with_holes_in_cells(self, terrain, length, axis, distance, reference) -> Union[None, List[Surface]]:
    """
    Returns a list of cells (Surface) resulting from dividing surface in direction 'axis'
    with a size of length [m] in that direction
    :param terrain: Surface
    :param length: float
    :param axis: string ('x', 'y')
    :param distance: float
    :param reference: [float]
    :return: List[Surface]
    """
    cells = []

    # calculate number of divisions
    number_of_divisions = math.ceil(distance / length) - 1

    rests = [terrain]
    for i in range(number_of_divisions):
      new_rests = []
      if len(rests) > 0:
        for rest in rests:
          new_cells, _rests = self._divide_with_holes(axis, reference, (i + 1) * length, rest)
          if len(new_cells) > 0:
            for cell in new_cells:
              # Name cells with the cell centroid and azimuth with 2 decimals
              cell.id = f"{cell.perimeter_polygon.center_of_gravity[0]:.2f}_" \
                        f"{cell.perimeter_polygon.center_of_gravity[1]:.2f}_" \
                        f"{cell.perimeter_polygon.center_of_gravity[2]:.2f}_" \
                        f"{(180 / np.pi * cell.azimuth) % 360:.2f}"
              cell.long_wave_emissivity = terrain.long_wave_emissivity
              cell.short_wave_reflectivity = terrain.short_wave_reflectivity
              cell.short_wave_transmissivity = terrain.short_wave_transmissivity
              cells.append(cell)
          if len(_rests) > 0:
            new_rests.extend(_rests)
      rests = new_rests
    if len(rests) > 0:
      for rest in rests:
        rest.id = f"{rest.perimeter_polygon.center_of_gravity[0]:.2f}_" \
                  f"{rest.perimeter_polygon.center_of_gravity[1]:.2f}_" \
                  f"{rest.perimeter_polygon.center_of_gravity[2]:.2f}_" \
                  f"{(180 / np.pi * rest.azimuth) % 360:.2f}"
        rest.long_wave_emissivity = terrain.long_wave_emissivity
        rest.short_wave_reflectivity = terrain.short_wave_reflectivity
        rest.short_wave_transmissivity = terrain.short_wave_transmissivity
        cells.append(rest)
    return cells

  def _is_point_in_convex_polygon(self, point, polygon):
    """Checks if a point is inside a convex polygon using the cross-product method"""
    is_inside = False
    value = self._wn_PnPoly(point, polygon)
    if value != 0:
      is_inside = True
    return is_inside

  @staticmethod
  def _divide_in_polygons(axis_index, coordinates, indices):
    # identify reference index
    reference_index = None
    min_axis = cte.MAX_FLOAT
    for index in indices:
      if coordinates[index][axis_index] < min_axis:
        min_axis = coordinates[index][axis_index]
        reference_index = index
    # identify farther_away index
    farther_away_index = None
    max_axis = cte.MIN_FLOAT
    for index in indices:
      if coordinates[index][axis_index] > max_axis:
        max_axis = coordinates[index][axis_index]
        farther_away_index = index

    polygons_coordinates = []
    if len(indices) > 2:
      if (abs(farther_away_index - reference_index)
          <= 1) or (len(coordinates) - abs(farther_away_index - reference_index)
                    <= 1):
        size = int(len(indices) / 2)
        if indices[1] - indices[0] <= 1:
          for i in range(size - 1):
            new_coordinates = []
            for j in range(indices[i * 2 + 1], indices[i * 2 + 2] + 1):
              new_coordinates.append(coordinates[j])
            polygons_coordinates.append(new_coordinates)
          new_coordinates = []
          for j in range(indices[len(indices) - 1], len(coordinates)):
            new_coordinates.append(coordinates[j])
          for j in range(indices[0] + 1):
            new_coordinates.append(coordinates[j])
          polygons_coordinates.append(new_coordinates)
        else:
          for i in range(size):
            new_coordinates = []
            for j in range(indices[i * 2], indices[i * 2 + 1] + 1):
              new_coordinates.append(coordinates[j])
            polygons_coordinates.append(new_coordinates)
      else:
        polygons_coordinates = [coordinates]
    else:
      polygons_coordinates = [coordinates]

    return polygons_coordinates

  def _divide_with_holes(self, axis, reference, length, rest) -> Tuple[List[Surface], List[Surface]]:
    value = reference + length
    if axis == 'x':
      _comparing_axis = 1
      _cutting_axis = 0
      cell_order = 'minimum'
      rest_order = 'maximum'
    else:
      _comparing_axis = 0
      _cutting_axis = 1
      cell_order = 'maximum'
      rest_order = 'minimum'

    # only terrain
    coordinates = rest.perimeter_polygon.coordinates
    cell_coordinates, rest_coordinates, cell_indices, rest_indices = self._create_lists_of_cells_and_rest_coordinates(coordinates, axis, value)
    cells_coordinates, cells_indices = \
      self._divide_in_polygons_with_holes(_comparing_axis, cell_coordinates, cell_indices)
    rests_coordinates, rests_indices = \
      self._divide_in_polygons_with_holes(_comparing_axis, rest_coordinates, rest_indices)

    starting_cells = [cells_coordinates]
    starting_rests = [rests_coordinates]
    cell_indices = [cells_indices]
    rest_indices = [rests_indices]

    # buildings
    buildings_cell_coordinates = []
    buildings_rest_coordinates = []
    buildings_cell_indices = []
    buildings_rest_indices = []
    if rest.holes_polygons is not None:
      for building_indices in rest.holes_polygons:
        coordinates = building_indices.coordinates
        building_cell_coordinates, building_rest_coordinates, \
          building_cell_indices, building_rest_indices = self._create_lists_of_cells_and_rest_coordinates(coordinates,
                                                                                                          axis,
                                                                                                          value)
        buildings_cell_coordinates.append(building_cell_coordinates)
        buildings_rest_coordinates.append(building_rest_coordinates)
        buildings_cell_indices.append(building_cell_indices)
        buildings_rest_indices.append(building_rest_indices)

    cell_indices.append(buildings_cell_indices)
    rest_indices.append(buildings_rest_indices)
    starting_cells.append(buildings_cell_coordinates)
    starting_rests.append(buildings_rest_coordinates)
    cell_indices, cell_buildings = self._reorder_indices(cell_order, starting_cells, cell_indices, _comparing_axis)
    cells_terrains = self._create_surfaces(starting_cells,
                                           cell_indices,
                                           cell_buildings,
                                           _comparing_axis,
                                           _cutting_axis,
                                           value,
                                           cell_order)

    rest_indices, rest_buildings = self._reorder_indices(rest_order, starting_rests, rest_indices, _comparing_axis)
    rest_terrains = self._create_surfaces(starting_rests,
                                          rest_indices,
                                          rest_buildings,
                                          _comparing_axis,
                                          _cutting_axis,
                                          value,
                                          rest_order)

    return cells_terrains, rest_terrains

  def _create_surfaces(self, starting_list, indices_list, buildings, comparing_axis, cutting_axes, value, order) -> List[Surface]:
    starting_terrains = starting_list[0]
    terrains_coordinates = []
    starting_buildings = starting_list[1]
    indices = indices_list[0]
    buildings_indices = indices_list[1]
    if len(indices[0]) > 0:
      for i_polygon, polygon_indices in enumerate(indices):
        terrain_coordinates = []
        # find all indices in cutting line and order them starting from lower
        starting_terrain = starting_terrains[i_polygon]
        if polygon_indices[0] < polygon_indices[1]:
          for i in range(polygon_indices[1], len(starting_terrain)):
            terrain_coordinates.append(starting_terrain[i])
          # todo: not sure of this change: for i in range(0, polygon_indices[0] + 1):
          for i in range(0, polygon_indices[1]):
            terrain_coordinates.append(starting_terrain[i])
        else:
          for i in range(len(starting_terrain)):
            terrain_coordinates.append(starting_terrain[i])
        _cutting_indices = self._cutting_indices(terrain_coordinates, cutting_axes, value, order, comparing_axis)
        size = int(len(_cutting_indices)/2)
        adding_k = 0
        original_terrain_coordinates = terrain_coordinates[:]
        for k in range(size):
          if order == 'minimum':
            lower_limit = original_terrain_coordinates[_cutting_indices[2 * k]][comparing_axis]
            upper_limit = original_terrain_coordinates[_cutting_indices[2 * k + 1]][comparing_axis]
          else:
            lower_limit = original_terrain_coordinates[_cutting_indices[2 * k + 1]][comparing_axis]
            upper_limit = original_terrain_coordinates[_cutting_indices[2 * k]][comparing_axis]
          adding_i = 0
          for i, index in enumerate(buildings_indices):
            starting_building = starting_buildings[index[0]]
            building_coordinates_indices = index[1]
            it_cuts = False
            if starting_building[building_coordinates_indices[0]][comparing_axis] >= lower_limit:
              if starting_building[building_coordinates_indices[1]][comparing_axis] <= upper_limit:
                it_cuts = True
            if it_cuts:
              if building_coordinates_indices[0] < building_coordinates_indices[1]:
                for j in range(building_coordinates_indices[0], building_coordinates_indices[1] + 1):
                  terrain_coordinates.insert(_cutting_indices[2 * k] + 1 + adding_i + adding_k, starting_building[j])
                  adding_i += 1
              else:
                for j in range(building_coordinates_indices[0], len(starting_building)):
                  terrain_coordinates.insert(_cutting_indices[2 * k] + 1 + adding_i + adding_k, starting_building[j])
                  adding_i += 1
                for j in range(building_coordinates_indices[1] + 1):
                  terrain_coordinates.insert(_cutting_indices[2 * k] + 1 + adding_i + adding_k, starting_building[j])
                  adding_i += 1
          adding_k += adding_i
        terrains_coordinates.append(terrain_coordinates)
    else:
      terrains_coordinates = starting_terrains

    # refine surfaces
    terrain_surfaces = []
    for terrain_coordinates in terrains_coordinates:
      if len(terrain_coordinates) > 2:
        terrain_coordinates = self._detect_and_reduce_collinear_points(terrain_coordinates)
#        terrain_coordinates = self._erase_shared_walls(terrain_coordinates)
        _, terrains, _ = self._separate_surfaces_connected_by_a_line_DEPRECATED(False, terrain_coordinates, [])
        for new_terrain_coordinates in terrains:
          polygon = Polygon(new_terrain_coordinates)
          if polygon.area > 1e-3:
            terrain_surface = Surface(polygon, polygon)
            terrain_surfaces.append(terrain_surface)
#        polygon = Polygon(terrain_coordinates)
#        terrain_surface = Surface(polygon, polygon)
#        terrain_surfaces.append(terrain_surface)

    buildings_coordinates = []
    for building in buildings:
      buildings_coordinates.append(starting_buildings[building])

    buildings_polygons = []
    for coordinates in buildings_coordinates:
      if len(coordinates) > 2:
        polygon = Polygon(coordinates)
        buildings_polygons.append(polygon)

    if len(buildings_polygons) > 0:
      for surface in terrain_surfaces:
        polygon = surface.perimeter_polygon.coordinates
        new_buildings_polygons = []
        for building_polygon in buildings_polygons:
          point = building_polygon.center_of_gravity
          if self._is_point_in_convex_polygon(point, polygon):
            new_buildings_polygons.append(building_polygon)
        surface.holes_polygons = new_buildings_polygons
    return terrain_surfaces

  @staticmethod
  def _cutting_indices(starting_terrain, cutting_axes, value, order, comparing_axis):
    cutting_indices = []
    for i, coordinate in enumerate(starting_terrain):
      if abs(coordinate[cutting_axes] - value) < 1e-6:
        cutting_indices.append(i)
    new_order = []
    first_index = 0
    if order == 'minimum':
      min_coordinate = cte.MAX_FLOAT
      for j, index in enumerate(cutting_indices):
        if starting_terrain[index][comparing_axis] < min_coordinate:
          min_coordinate = starting_terrain[index][comparing_axis]
          first_index = j
    else:
      max_coordinate = cte.MIN_FLOAT
      for j, index in enumerate(cutting_indices):
        if starting_terrain[index][comparing_axis] > max_coordinate:
          max_coordinate = starting_terrain[index][comparing_axis]
          first_index = j

    if first_index == 0:
      new_order = cutting_indices
    else:
      for k in range(first_index, len(cutting_indices)):
        new_order.append(cutting_indices[k])
      for k in range(0, first_index):
        new_order.append(cutting_indices[k])

    return new_order

  @staticmethod
  def _reorder_indices(order, polygons_list, indices, comparing_axis):

    if len(indices[0]) <= 0:
      return indices, []
    if len(indices[0][0]) <= 0:
      new_indices = [[]]
    else:
      new_indices = []
      polygons = polygons_list[0]
      for i, polygon_indices in enumerate(indices[0]):
        polygon = polygons[i]
        new_order = [polygon_indices[0]]
        reorder = False
        if order == 'minimum':
          if polygon[polygon_indices[1]][comparing_axis] >= polygon[polygon_indices[0]][comparing_axis]:
            reorder = True
        else:
          if polygon[polygon_indices[1]][comparing_axis] <= polygon[polygon_indices[0]][comparing_axis]:
            reorder = True
        if reorder:
          new_order.append(polygon_indices[1])
        else:
          new_order.insert(0, polygon_indices[1])
        new_indices.append(new_order)

    new_indices = [new_indices]
    buildings = []
    buildings_polygons = polygons_list[1]
    new_orders = []
    for i, building_indices in enumerate(indices[1]):
      new_order = []
      if len(building_indices) == 0:
        if len(buildings_polygons[i]) > 0:
          buildings.append(i)
      else:
        first_index = 0
        if order == 'minimum':
          min_coordinate = cte.MAX_FLOAT
          for j, index in enumerate(building_indices):
            if len(buildings_polygons[i]) > 0:
              if buildings_polygons[i][index][comparing_axis] < min_coordinate:
                min_coordinate = buildings_polygons[i][index][comparing_axis]
                first_index = j
        else:
          max_coordinate = cte.MIN_FLOAT
          for j, index in enumerate(building_indices):
            if len(buildings_polygons[i]) > 0:
              if buildings_polygons[i][index][comparing_axis] > max_coordinate:
                max_coordinate = buildings_polygons[i][index][comparing_axis]
                first_index = j

        if first_index == 0:
          new_order = building_indices
        else:
          for k in range(first_index, len(building_indices)):
            new_order.append(building_indices[k])
          for k in range(0, first_index):
            new_order.append(building_indices[k])
      new_orders.append(new_order)

    dictionary = {}
    for i, building_index in enumerate(new_orders):
      for j in range(0, int(len(building_index)/2)):
        new_building_index = [building_index[2 * j], building_index[2 * j + 1]]
        dictionary[buildings_polygons[i][building_index[j]][comparing_axis]] = [i, new_building_index]

    sorted_by_keys = dict(sorted(dictionary.items()))
    new_building_indices = []
    for key in sorted_by_keys.keys():
      if order == 'minimum':
        new_building_indices.append(sorted_by_keys[key])
      else:
        new_building_indices.insert(0, sorted_by_keys[key])

    new_indices.append(new_building_indices)
    return new_indices, buildings

  def _create_lists_of_cells_and_rest_coordinates(self, coordinates, axis, value):
    first_coordinate = coordinates[0]
    coordinates.append(first_coordinate)
    complete_coordinates = [first_coordinate]
    indices_list = []
    is_cell = False
    if first_coordinate[self._index(axis)] <= value:
      is_cell = True

    i = 0
    for j, coordinate in enumerate(coordinates):
      if j == 0:
        i += 1
        continue
      if coordinate[self._index(axis)] <= value:
        if not is_cell:
          new_coordinate = self._create_new_coordinate(coordinates[j - 1], coordinate, axis, value)
          complete_coordinates.append(new_coordinate)
          complete_coordinates.append(coordinate)
          indices_list.append(i)
          i += 1
          is_cell = True
        else:
          complete_coordinates.append(coordinate)
      else:
        if is_cell:
          new_coordinate = self._create_new_coordinate(coordinates[j - 1], coordinate, axis, value)
          complete_coordinates.append(new_coordinate)
          complete_coordinates.append(coordinate)
          indices_list.append(i)
          i += 1
          is_cell = False
        else:
          complete_coordinates.append(coordinate)
      i += 1

    cell_coordinates = []
    rest_coordinates = []
    cell_indices = []
    rest_indices = []

    if is_cell:
      i_cell = 0
      i_rest = -1
    else:
      i_cell = -1
      i_rest = 0
    if len(indices_list) > 0:
      indices_list.append(i - 1)
      starting_index = 0
      for value in indices_list:
        end_index = value
        if is_cell:
          for i in range(starting_index, end_index + 1):
            cell_coordinates.append(complete_coordinates[i])
          i_rest += 1
          i_cell = i_cell + end_index - starting_index
          starting_index = end_index
          is_cell = False
        else:
          for i in range(starting_index, end_index + 1):
            rest_coordinates.append(complete_coordinates[i])
          i_cell += 1
          i_rest = i_rest + end_index - starting_index
          starting_index = end_index
          is_cell = True
        cell_indices.append(i_cell)
        rest_indices.append(i_rest)
      cell_indices.pop()
      rest_indices.pop()

      is_cell = not is_cell
      if is_cell:
        if len(cell_coordinates) > 0:
          cell_coordinates.pop()
      else:
        if len(rest_coordinates) > 0:
          rest_coordinates.pop()

    else:
      if is_cell:
        cell_coordinates = coordinates
        cell_coordinates.pop()
      else:
        rest_coordinates = coordinates
        rest_coordinates.pop()

    return cell_coordinates, rest_coordinates, cell_indices, rest_indices

  def _create_new_coordinate(self, coordinate_1, coordinate_2, axis, value):
    angles = self._calculate_angles(coordinate_1, coordinate_2, axis)
    lengths = []
    for angle in angles:
      if angle != math.pi / 2:
        length = (value - coordinate_1[self._index(axis)]) / math.cos(angle)
        lengths.append(length)
      else:
        length = 0
        lengths.append(length)
    value_1 = lengths[0] * math.sin(angles[0])
    value_2 = lengths[1] * math.sin(angles[1])

    if axis == 'x':
      x = value
      y = coordinate_1[1] + value_1
      z = coordinate_1[2] + value_2
    elif axis == 'y':
      y = value
      x = coordinate_1[0] + value_1
      z = coordinate_1[2] + value_2
    else:
      z = value
      x = coordinate_1[0] + value_1
      y = coordinate_1[1] + value_2

    return [x, y, z]

  @staticmethod
  def _calculate_angles(coordinate_1, coordinate_2, axis):
    if axis == 'x':
      index_1 = 0
      index_2 = 1
      index_3 = 2
    elif axis == 'y':
      index_1 = 1
      index_2 = 0
      index_3 = 2
    elif axis == 'z':
      index_1 = 2
      index_2 = 0
      index_3 = 1
    else:
      raise Exception

    angles = []
    base = coordinate_2[index_1] - coordinate_1[index_1]
    if base != 0:
      angle = math.atan((coordinate_2[index_2] - coordinate_1[index_2]) / base)
      angles.append(angle)
      angle = math.atan((coordinate_2[index_3] - coordinate_1[index_3]) / base)
      angles.append(angle)
    else:
      angle = math.pi / 2
      angles.append(angle)
      angles.append(angle)

    return angles

  @staticmethod
  def _distance(point_2d_1, point_2d_2):
    return math.sqrt(math.pow(point_2d_2[0]-point_2d_1[0], 2) + math.pow(point_2d_2[1]-point_2d_1[1], 2))

  def _find_cutting_points_DEPRECATED(self, vertices, length, z_value):
    cutting_points = []
    total_length = self._distance(vertices[0], vertices[1])
    for vertex in range(len(vertices) - 1):
      angle = math.acos((vertices[vertex + 1][0] - vertices[vertex][0]) / total_length)
      if vertices[vertex + 1][1] - vertices[vertex][1] < 0:
        angle = -angle
      base_divisions = int(total_length / length)
      if total_length % length > 0:
        base_divisions += 1
      for i in range(base_divisions - 1):
        ending_point = [vertices[vertex][0] + (i + 1) * length * math.cos(angle),
                        vertices[vertex][1] + (i + 1) * length * math.sin(angle),
                        z_value]
        cutting_points.append(ending_point)
    return cutting_points

  # todo:check this method in surface
  @staticmethod
  def _divide_in_polygons_with_holes(axis_index, coordinates, indices):
    # identify reference index
    reference_index = None
    min_axis = cte.MAX_FLOAT
    for index in indices:
      if coordinates[index][axis_index] < min_axis:
        min_axis = coordinates[index][axis_index]
        reference_index = index
    # identify farther_away index
    farther_away_index = None
    max_axis = cte.MIN_FLOAT
    for index in indices:
      if coordinates[index][axis_index] > max_axis:
        max_axis = coordinates[index][axis_index]
        farther_away_index = index

    polygons_coordinates = []
    polygons_indices = []
    if len(indices) > 2:
      if (abs(farther_away_index - reference_index) <= 1) or (len(coordinates) - abs(farther_away_index - reference_index) <= 1):
        size = int(len(indices) / 2)
        if indices[1] - indices[0] <= 1:
          for i in range(size - 1):
            new_coordinates = []
            for j in range(indices[i * 2 + 1], indices[i * 2 + 2] + 1):
              new_coordinates.append(coordinates[j])
            polygons_coordinates.append(new_coordinates)
            polygons_indices.append([0, len(new_coordinates) - 1])
          new_coordinates = []
          for j in range(indices[len(indices) - 1], len(coordinates)):
            new_coordinates.append(coordinates[j])
          for j in range(indices[0] + 1):
            new_coordinates.append(coordinates[j])
          polygons_coordinates.append(new_coordinates)
          polygons_indices.append([0, len(new_coordinates) - 1])
        else:
          for i in range(size):
            new_coordinates = []
            for j in range(indices[i * 2], indices[i * 2 + 1] + 1):
              new_coordinates.append(coordinates[j])
            polygons_coordinates.append(new_coordinates)
            polygons_indices.append([0, len(new_coordinates) - 1])

      else:
        polygons_coordinates = [coordinates]
        polygons_indices = [indices]
    else:
      polygons_coordinates = [coordinates]
      polygons_indices = [indices]

    return polygons_coordinates, polygons_indices

  @staticmethod
  def _detect_and_reduce_collinear_points(terrain):
    new_terrain = [terrain[0]]
    for i in range(len(terrain) - 2):
      coordinate_1 = terrain[i]
      for j in range(i + 1, len(terrain) - 1):
        coordinate_2 = terrain[j]
        if j == len(terrain):
          coordinate_3 = terrain[0]
        else:
          coordinate_3 = terrain[j + 1]
        collinear = False
        cross_product = (coordinate_2[1] - coordinate_1[1])*(coordinate_3[0] - coordinate_2[0]) - \
                        (coordinate_3[1] - coordinate_2[1])*(coordinate_2[0] - coordinate_1[0])
        if abs(cross_product) < 1e-5:
          collinear = True
        if not collinear:
          new_terrain.append(coordinate_2)
          break
    coordinate_1 = terrain[len(terrain) - 2]
    coordinate_2 = terrain[len(terrain) - 1]
    coordinate_3 = terrain[0]
    collinear = False
    cross_product = (coordinate_2[1] - coordinate_1[1])*(coordinate_3[0] - coordinate_2[0]) - \
                    (coordinate_3[1] - coordinate_2[1])*(coordinate_2[0] - coordinate_1[0])
    if abs(cross_product) < 1e-5:
      collinear = True
    if not collinear:
      new_terrain.append(coordinate_2)

    return new_terrain

  @staticmethod
  def _erase_shared_walls(terrain):
    new_terrain = []
    for i in range(len(terrain) - 1):
      coordinate = terrain[i]
      next_coordinate = terrain[i + 1]
      repeated = False
      if coordinate[0] == next_coordinate[0]:
        if coordinate[1] == next_coordinate[1]:
          repeated = True
      if not repeated:
        new_terrain.append(coordinate)
    new_terrain.append(terrain[len(terrain) - 1])
    terrain = copy.deepcopy(new_terrain)
    new_terrain = []
    i = 0
    for j in range(len(terrain) - 2):
      coordinate = terrain[i]
      next_coordinate = terrain[i + 2]
      repeated = False
      if coordinate[0] == next_coordinate[0]:
        if coordinate[1] == next_coordinate[1]:
          repeated = True
          new_terrain.append(coordinate)
          i += 3
      if not repeated:
        new_terrain.append(coordinate)
        i += 1
      if i >= len(terrain) - 2:
        break
    new_terrain.append(terrain[len(terrain) - 2])
    new_terrain.append(terrain[len(terrain) - 1])
    return new_terrain

  @staticmethod
  def _erase_duplicated_points(terrain):
    new_terrain = []
    for i in range(len(terrain) - 1):
      coordinate = terrain[i]
      next_coordinate = terrain[i + 1]
      if abs(coordinate[0] - next_coordinate[0]) < 1e-3:
        if abs(coordinate[1] - next_coordinate[1]) < 1e-3:
          continue
      new_terrain.append(coordinate)
    new_terrain.append(terrain[len(terrain) - 1])
    return new_terrain

  @staticmethod
  def _separate(terrain):
    auto_intersected_polygon = shapely.geometry.Polygon(terrain)
    boundary_lines = auto_intersected_polygon.boundary
    segmented_lines = unary_union(boundary_lines)
    new_polygons = list(polygonize(segmented_lines))
    terrains = []
    if len(new_polygons) > 1:
      for poly in new_polygons:
        _terrain = []
        for coord in poly.exterior.coords:
          _terrain.append(list(coord))
        _terrain.pop()
        terrains.append(_terrain)
      return False, terrains
    else:
      return True, [terrain]

  @staticmethod
  def _separate_DEPRECATED(terrain):
    separator = []
    extra_points = 0
    for i in range(len(terrain) - 1):
      coordinate = terrain[i]
      for j in range(len(terrain) - 1 - i):
        if coordinate[0] == terrain[len(terrain) - 1 - j][0]:
          if coordinate[1] == terrain[len(terrain) - 1 - j][1]:
            separator = [i, len(terrain) - 1 - j]
            if terrain[i + 1][0] == terrain[len(terrain) - 2 - j][0]:
              if terrain[i + 1][1] == terrain[len(terrain) - 2 - j][1]:
                extra_points = 1
            break
      if len(separator) > 0:
        break
    if len(separator) == 0:
      return True, [terrain]
    new_terrain_1 = []
    new_terrain_2 = []
    for i in range(separator[0] + 1):
      new_terrain_1.append(terrain[i])
    for i in range(separator[0] + extra_points, separator[1] - extra_points):
      new_terrain_2.append(terrain[i])
    for i in range(separator[1] + 1, len(terrain)):
      new_terrain_1.append(terrain[i])
    new_terrains = []
    if len(new_terrain_1) > 2:
      new_terrains.append(new_terrain_1)
    if len(new_terrain_2) > 2:
      new_terrains.append(new_terrain_2)

    return False, new_terrains

  def _separate_surfaces_connected_by_a_line_DEPRECATED(self, done, surface, output):
    if done:
      output.append(surface)
      return done, output, surface

    done, new_surfaces = self._separate_DEPRECATED(surface)
    done_1 = True
    done_2 = True
    if len(new_surfaces) > 0:
      if len(new_surfaces[0]) > 2:
        done_1, output, surface_1 = self._separate_surfaces_connected_by_a_line_DEPRECATED(done, new_surfaces[0], output)
    if len(new_surfaces) > 1:
      if len(new_surfaces[1]) > 2:
        done_2, output, surface_2 = self._separate_surfaces_connected_by_a_line_DEPRECATED(done, new_surfaces[1], output)

    done = done_1 & done_2

    return done, output, surface

  def _separate_surfaces_connected_by_a_line(self, done, surface, output):
    if done:
      output.append(surface)
      return done, output, surface

    done, new_surfaces = self._separate(surface)
    done_1 = True
    done_2 = True
    if len(new_surfaces) > 0:
      if len(new_surfaces[0]) > 2:
        done_1, output, surface_1 = self._separate_surfaces_connected_by_a_line(done, new_surfaces[0], output)
    if len(new_surfaces) > 1:
      if len(new_surfaces[1]) > 2:
        done_2, output, surface_2 = self._separate_surfaces_connected_by_a_line(done, new_surfaces[1], output)

    done = done_1 & done_2

    return done, output, surface

  def _divide_without_holes(self, axis, reference, length, rest) -> Tuple[List[Surface], List[Surface]]:
    value = reference + length
    # TODO: Pilar should review this next line
    coordinates = list(rest.perimeter_polygon.coordinates)

    cell_coordinates, rest_coordinates, cell_indices, rest_indices = self._create_lists_of_cells_and_rest_coordinates(coordinates, axis, value)

    # todo: rethink this if using this method for all 3 axes (x, y and z)
    if axis == 'x':
      _comparing_axis = 1
    else:
      _comparing_axis = 0

    cells_coordinates = \
      self._divide_in_polygons(_comparing_axis, cell_coordinates, cell_indices)
    rests_coordinates = \
      self._divide_in_polygons(_comparing_axis, rest_coordinates, rest_indices)

    cell_surfaces = []
    rest_surfaces = []
    for cell_coordinates in cells_coordinates:
      if len(cell_coordinates) > 2:
        cell_polygon = Polygon(cell_coordinates)
        cell_surface = Surface(cell_polygon, cell_polygon)
        cell_surfaces.append(cell_surface)
    for rest_coordinates in rests_coordinates:
      if len(rest_coordinates) > 2:
        rest_polygon = Polygon(rest_coordinates)
        rest_surface = Surface(rest_polygon, rest_polygon)
        rest_surfaces.append(rest_surface)
    return cell_surfaces, rest_surfaces

  def divide_surface_without_holes_in_cells(self, surface, length, axis, lower_corner, upper_corner) -> Union[None, List[Surface]]:
    """
    Returns a list of cells (Surface) resulting from dividing surface in direction 'axis'
    with a size of length [m] in that direction
    :param surface: Surface
    :param length: float
    :param axis: string ('x', 'y', 'z' or 'base')
    :param lower_corner: [float]
    :param upper_corner: [float]
    :return: List[Surface]
    """
    cells = []

    # calculate number of divisions
    if axis == 'base':
      reference = math.sqrt(math.pow(lower_corner[0], 2) + math.pow(lower_corner[1], 2))
      # todo: this algorith assumes that the coordinates always start at one end of the base projection, what if not??
      distance = cte.MIN_FLOAT
      reference_coordinate = surface.perimeter_polygon.coordinates[0]
      for coordinate in surface.perimeter_polygon.coordinates:
        calculated_distance = self._distance(coordinate, reference_coordinate)
        if calculated_distance > distance:
          distance = calculated_distance
    else:
      reference = lower_corner[self._index(axis)]
      distance = upper_corner[self._index(axis)] - lower_corner[self._index(axis)]

    number_of_divisions = math.ceil(distance / length) - 1

    rests = [surface]
    for i in range(number_of_divisions):
      new_rests = []
      if len(rests) > 0:
        for rest in rests:
          if axis == 'base':
            new_cells, _rests = self._divide_base(length, rest)
          else:
            new_cells, _rests = self._divide_without_holes(axis, reference, (i + 1) * length, rest)
          if len(new_cells) > 0:
            for cell in new_cells:
              # Name cells with the cell centroid and azimuth with 2 decimals
              cell.id = f"{cell.perimeter_polygon.center_of_gravity[0]:.2f}_" \
                        f"{cell.perimeter_polygon.center_of_gravity[1]:.2f}_" \
                        f"{cell.perimeter_polygon.center_of_gravity[2]:.2f}_" \
                        f"{(180 / np.pi * cell.azimuth) % 360:.2f}"
              cell.long_wave_emissivity = surface.long_wave_emissivity
              cell.short_wave_reflectivity = surface.short_wave_reflectivity
              cell.short_wave_transmissivity = surface.short_wave_transmissivity
              cell.associated_thermal_boundary = surface.associated_thermal_boundary
              cells.append(cell)
          if len(_rests) > 0:
            new_rests.extend(_rests)
      rests = new_rests
    if len(rests) > 0:
      for rest in rests:
        rest.id = f"{rest.perimeter_polygon.center_of_gravity[0]:.2f}_" \
                  f"{rest.perimeter_polygon.center_of_gravity[1]:.2f}_" \
                  f"{rest.perimeter_polygon.center_of_gravity[2]:.2f}_" \
                  f"{(180 / np.pi * rest.azimuth) % 360:.2f}"
        rest.long_wave_emissivity = surface.long_wave_emissivity
        rest.short_wave_reflectivity = surface.short_wave_reflectivity
        rest.short_wave_transmissivity = surface.short_wave_transmissivity
        rest.associated_thermal_boundary = surface.associated_thermal_boundary
        cells.append(rest)
    return cells

  def _divide_base(self, length, surface):
    # first coordinate
    reference_coordinate = surface.perimeter_polygon.coordinates[0]
    rest_coordinates = []
    cell_coordinates = [reference_coordinate]
    is_cell = True
    cell_surface = None
    rest_surface = None

    # rest of coordinates
    coordinates = surface.perimeter_polygon.coordinates
    coordinates.append(reference_coordinate)
    new_coordinate = [0, 0, 0]
    for i, coordinate in enumerate(coordinates):
      if i == 0:
        continue
      distance = self._distance(coordinate, reference_coordinate)
      if distance > length:
        if is_cell:
          # create new coordinate and append
          x = reference_coordinate[0] + length / distance * (coordinate[0] - reference_coordinate[0])
          y = reference_coordinate[1] + length / distance * (coordinate[1] - reference_coordinate[1])
          z = coordinate[2]
          new_coordinate = [x, y, z]
          cell_coordinates.append(new_coordinate)
          rest_coordinates.append(new_coordinate)
          rest_coordinates.append(coordinate)
          is_cell = False
        else:
          rest_coordinates.append(coordinate)
      elif distance == 0:
        if coordinate[2] != reference_coordinate[2]:
          if is_cell:
            cell_coordinates.append(coordinate)
          else:
            rest_coordinates.append([new_coordinate[0], new_coordinate[1], coordinate[2]])
            cell_coordinates.append([new_coordinate[0], new_coordinate[1], coordinate[2]])
            cell_coordinates.append(coordinate)
            is_cell = True
        else:
          if coordinate[2] != coordinates[i-1][2]:
            cell_coordinates.append(coordinate)
          else:
            rest_coordinates.append([new_coordinate[0], new_coordinate[1], coordinate[2]])
            cell_coordinates.append([new_coordinate[0], new_coordinate[1], coordinate[2]])
            cell_coordinates.append(coordinate)
            is_cell = True
      else:
        if is_cell:
          cell_coordinates.append(coordinate)
        else:
          # create new coordinate and append
          rest_coordinates.append(coordinate)

    cell_coordinates.pop()

    if len(cell_coordinates) > 2:
      cell_polygon = Polygon(cell_coordinates)
      cell_surface = Surface(cell_polygon, cell_polygon)
    if len(rest_coordinates) > 2:
      rest_polygon = Polygon(rest_coordinates)
      rest_surface = Surface(rest_polygon, rest_polygon)

    return [cell_surface], [rest_surface]

  # Source - https://stackoverflow.com/a/65312501
  # Posted by SosSpinner, modified by community. See post 'Timeline' for change history
  # Retrieved 2026-06-03, License - CC BY-SA 4.0

  #!/usr/bin/env python
  #
  # routine for performing the "point in polygon" inclusion test

  # Copyright 2001, softSurfer (www.softsurfer.com)
  # This code may be freely used and modified for any purpose
  # providing that this copyright notice is included with it.
  # SoftSurfer makes no warranty for this code, and cannot be held
  # liable for any real or imagined damage resulting from its use.
  # Users of this code must verify correctness for their application.

  # translated to Python by Maciej Kalisiak <mac@dgp.toronto.edu>

  #   a Point is represented as a tuple: (x,y)

  #===================================================================

  # is_left(): tests if a point is Left|On|Right of an infinite line.

  #   Input: three points P0, P1, and P2
  #   Return: >0 for P2 left of the line through P0 and P1
  #           =0 for P2 on the line
  #           <0 for P2 right of the line
  #   See: the January 2001 Algorithm "Area of 2D and 3D Triangles and Polygons"
  @staticmethod
  def _is_left(P0, P1, P2):
    return (P1[0] - P0[0]) * (P2[1] - P0[1]) - (P2[0] - P0[0]) * (P1[1] - P0[1])

#===================================================================

# cn_PnPoly(): crossing number test for a point in a polygon
#     Input:  P = a point,
#             V[] = vertex points of a polygon
#     Return: 0 = outside, 1 = inside
# This code is patterned after [Franklin, 2000]

  @staticmethod
  def _cn_PnPoly(P, V):
    cn = 0    # the crossing number counter

    # repeat the first vertex at end
    V = tuple(V[:])+(V[0],)

    # loop through all edges of the polygon
    for i in range(len(V)-1):   # edge from V[i] to V[i+1]
        if ((V[i][1] <= P[1] and V[i+1][1] > P[1])   # an upward crossing
            or (V[i][1] > P[1] and V[i+1][1] <= P[1])):  # a downward crossing
            # compute the actual edge-ray intersect x-coordinate
            vt = (P[1] - V[i][1]) / float(V[i+1][1] - V[i][1])
            if P[0] < V[i][0] + vt * (V[i+1][0] - V[i][0]): # P[0] < intersect
                cn += 1  # a valid crossing of y=P[1] right of P[0]

    return cn % 2   # 0 if even (out), and 1 if odd (in)

#===================================================================

# wn_PnPoly(): winding number test for a point in a polygon
#     Input:  P = a point,
#             V[] = vertex points of a polygon
#     Return: wn = the winding number (=0 only if P is outside V[])

  def _wn_PnPoly(self, P, V):
    wn = 0   # the winding number counter

    # repeat the first vertex at end
    V = tuple(V[:]) + (V[0],)

    # loop through all edges of the polygon
    for i in range(len(V)-1):     # edge from V[i] to V[i+1]
        if V[i][1] <= P[1]:        # start y <= P[1]
            if V[i+1][1] > P[1]:     # an upward crossing
                if self._is_left(V[i], V[i+1], P) > 0: # P left of edge
                    wn += 1           # have a valid up intersect
        else:                      # start y > P[1] (no test needed)
            if V[i+1][1] <= P[1]:    # a downward crossing
                if self._is_left(V[i], V[i+1], P) < 0: # P right of edge
                    wn -= 1           # have a valid down intersect
    return wn


# ===================================================================
def wn_PnPoly_vectorized(origins, verts):
  """
  Vectorized ray-casting/winding number algorithm for point-in-polygon tests.
  Includes exact boundary edge detection with floating-point tolerance.

  Args:
      origins: array of shape (n_points, 2) or (2,) with (x, y) coordinates.
      verts: array of shape (n_verts, 2) with sequential polygon vertices.

  Returns:
      Boolean array of shape (n_points,) indicating if points are inside or on an edge.
  """
  # Ensure inputs are standard NumPy arrays
  origins = np.asarray(origins)
  verts = np.asarray(verts)

  # Safety check: Handle input if only a single point (1D array) is passed
  if origins.ndim == 1:
    origins = origins[np.newaxis, :]

  # Reshape for NumPy broadcasting matrix operations
  P = origins[:, np.newaxis, :]  # Shape: (n_points, 1, 2)
  V0 = verts[np.newaxis, :, :]  # Shape: (1, n_verts, 2)
  V1 = np.roll(V0, -1, axis=1)  # Pairs V[i] with V[i+1]. Shape: (1, n_verts, 2)

  # Compute relative coordinates from every point to every vertex segment
  x0 = V0[:, :, 0] - P[:, :, 0]
  x1 = V1[:, :, 0] - P[:, :, 0]
  y0 = V0[:, :, 1] - P[:, :, 1]
  y1 = V1[:, :, 1] - P[:, :, 1]

  # --- VECTORIZED EDGE DETECTION WITH FLOATING-POINT TOLERANCE ---
  # 1. Collinearity check: Cross product of relative vectors must be practically 0
  cross_product = x0 * y1 - x1 * y0
  collinear = np.abs(cross_product) < 1e-10

  # 2. Bounding box check: Point must reside inside the segment's rectangular boundary
  # A tiny tolerance buffer (1e-10) prevents cell corners from failing due to precision loss
  within_x = (np.minimum(x0, x1) <= 1e-10) & (np.maximum(x0, x1) >= -1e-10)
  within_y = (np.minimum(y0, y1) <= 1e-10) & (np.maximum(y0, y1) >= -1e-10)

  # Determine if a point falls exactly on ANY boundary segment across axis 1
  on_edge = np.any(collinear & within_x & within_y, axis=1)
  # ---------------------------------------------------------------

  # Ray-casting crossing logic
  # Uses inclusive bounds on one side to safely catch rays hitting shared vertices or stacked cells
  crosses = ((y0 <= 0) & (y1 > 0)) | ((y1 <= 0) & (y0 > 0))

  # Compute x-coordinate intersection of the ray crossing
  # Wrap in errstate to cleanly ignore divide-by-zero errors triggered by horizontal cell lines
  with np.errstate(divide='ignore', invalid='ignore'):
    x_cross = cross_product / (y1 - y0)

  # Accumulate all valid crossings to determine inside/outside status (Even-Odd rule)
  winding = np.sum((crosses) & (x_cross > 0), axis=1) % 2
  inside = winding.astype(bool)

  # Final result: Point evaluates to True if it is strictly inside OR directly on an edge
  return inside | on_edge

def _point_to_segment_distances(points, segment_start, segment_end, eps=1e-12):
  """
  Distances from many points to one segment, in 3D.

  The projection of a point on the line of the segment lies at the fraction
  t = (point - segment_start) . segment / |segment|^2 of the way from segment_start to segment_end:
  t < 0 before the start, 0 <= t <= 1 on the segment, and t > 1 beyond the end. Clipping t to [0, 1] gives the
  nearest point of the segment: the projection itself if it falls on the segment, and the nearer end otherwise.

  :param points:        Points, (n, 3).
  :param segment_start: First end of the segment, (3,).
  :param segment_end:   Second end of the segment, (3,).
  :param eps:           A segment whose squared length is below eps is treated as a single point.
  :return:              Distance from each point to the segment, (n,).
  """
  segment = segment_end - segment_start
  segment_length_sq = np.dot(segment, segment)
  if segment_length_sq < eps:  # zero-length segment: distance to its single point
    return np.linalg.norm(points - segment_start, axis=1)

  start_to_point = points - segment_start  # (n, 3)
  fraction = np.clip(np.dot(start_to_point, segment) / segment_length_sq, 0.0, 1.0)  # t clipped to [0, 1], (n,)
  nearest_point = segment_start + fraction[:, np.newaxis] * segment  # (n, 3)
  return np.linalg.norm(points - nearest_point, axis=1)


def _point_to_triangle_edges_distances(points, vertex_a, vertex_b, vertex_c, eps=1e-12):
  """Distances from many points to the boundary of a triangle: the smallest of the distances to its three edges."""
  distance_ab = _point_to_segment_distances(points, vertex_a, vertex_b, eps)
  distance_bc = _point_to_segment_distances(points, vertex_b, vertex_c, eps)
  distance_ca = _point_to_segment_distances(points, vertex_c, vertex_a, eps)
  return np.minimum(np.minimum(distance_ab, distance_bc), distance_ca)


def _point_to_triangle_distances(points, vertex_a, vertex_b, vertex_c, eps=1e-12):
  """
  Distances from many points to one triangle, in 3D.

  For a point p and any point q of the triangle, |p - q|^2 = plane_distance^2 + |foot - q|^2 (Pythagoras), where
  plane_distance is the distance from p to the plane of the triangle and foot is the foot of the perpendicular
  from p to that plane. The point of the triangle nearest to p is therefore the point nearest to the foot:
    - foot inside the triangle: the foot itself is the nearest point, and the distance is plane_distance;
    - foot outside the triangle: the nearest point is on one of the three edges, and the distance is
      edge_distance, the smallest of the distances from p to the three edges.
  The three steps below compute plane_distance and the foot (1), whether the foot is inside (2), and
  edge_distance (3); each point then takes the distance of its case.

  :param points:   Points, (n, 3).
  :param vertex_a: First vertex of the triangle, (3,).
  :param vertex_b: Second vertex of the triangle, (3,).
  :param vertex_c: Third vertex of the triangle, (3,).
  :param eps:      Tolerance for degenerate triangles and edges, and for the inside test.
  :return:         Distance from each point to the triangle, (n,).
  """
  # Step 1: distance to the plane of the triangle and foot of the perpendicular.
  edge_ab = vertex_b - vertex_a
  edge_ac = vertex_c - vertex_a
  normal = np.cross(edge_ab, edge_ac)  # perpendicular to the triangle; its length is twice the area (not unit)
  normal_length_sq = np.dot(normal, normal)
  if normal_length_sq < eps:  # aligned or coincident vertices: there is no plane, only the edges count
    return _point_to_triangle_edges_distances(points, vertex_a, vertex_b, vertex_c, eps)

  a_to_point = points - vertex_a  # (n, 3)
  # Signed distance to the plane times the length of the normal, positive on the side the normal points to, (n,)
  scaled_signed_distance = np.dot(a_to_point, normal)
  plane_distance = np.abs(scaled_signed_distance) / np.sqrt(normal_length_sq)  # (n,)
  # The point moved along the normal back to the plane, (n, 3)
  foot = points - (scaled_signed_distance / normal_length_sq)[:, np.newaxis] * normal

  # Step 2: is the foot inside the triangle?
  a_to_foot = foot - vertex_a  # (n, 3)
  dot_ab_ab = np.dot(edge_ab, edge_ab)
  dot_ab_ac = np.dot(edge_ab, edge_ac)
  dot_ac_ac = np.dot(edge_ac, edge_ac)
  determinant = dot_ab_ab * dot_ac_ac - dot_ab_ac * dot_ab_ac  # equal to normal_length_sq; checked against rounding
  if np.abs(determinant) < eps:
    return _point_to_triangle_edges_distances(points, vertex_a, vertex_b, vertex_c, eps)
  dot_foot_ab = np.dot(a_to_foot, edge_ab)  # (n,)
  dot_foot_ac = np.dot(a_to_foot, edge_ac)  # (n,)
  weight_b = (dot_ac_ac * dot_foot_ab - dot_ab_ac * dot_foot_ac) / determinant
  weight_c = (dot_ab_ab * dot_foot_ac - dot_ab_ac * dot_foot_ab) / determinant
  weight_a = 1.0 - weight_b - weight_c
  foot_inside = (weight_a >= -eps) & (weight_b >= -eps) & (weight_c >= -eps)

  # Step 3: distance to the edges, for the points whose foot falls outside the triangle.
  edge_distance = _point_to_triangle_edges_distances(points, vertex_a, vertex_b, vertex_c, eps)

  return np.where(foot_inside, plane_distance, edge_distance)

