"""
View factors model
Copyright © 2025 MMT department-University of Cadiz
Project Coder Pilar Monsalvete pilar.monsalvete@uca.es
"""


class ViewFactors:
  """Geometry matrix linking each cell index to what that cell can see.

  This is an output of Hipatia View and an input to reflected radiation. For a
  native interface, ``values`` can be transferred as a contiguous ``float32``
  block, with a separate identifier vector if the Python object must be rebuilt.
  """
  def __init__(self, surface_index, values):
    """
    :param surface_index: dict mapping unique cell identifier str(cell.id) to its column/row
                          index in the values matrix. 'Sink' and 'Sky' are also included as
                          the last two entries (indices n_cells and n_cells+1 respectively).
    :param values: 2D numpy array of shape (n_cells, n_cells+2) with view factors between
                   all cells, sink and sky.
    """
    self._surface_index = surface_index
    self._values = values

  @property
  def surface_index(self):
    """
    Dict mapping str(cell.id) -> column/row index in the values matrix.
    Also contains 'Sink' and 'Sky' as the last two entries.
    :return: dict
    """
    return self._surface_index

  @property
  def values(self):
    """``(n_cells, n_cells + 2)`` matrix of dimensionless factors.

    Each row belongs to one origin cell. The first ``n_cells`` columns are
    destination cells; the final two are Sink and Sky. Ordering matches both
    ``surface_index`` and the flat District cell list.
    """
    return self._values
