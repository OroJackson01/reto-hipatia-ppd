"""
CTF coefficients module
Copyright © 2026 MMT department-University of Cadiz
Project Coder Pilar Monsalvete pilar.monsalvete@uca.es
"""

# from modules.ctf import CTF


class ConductionTransferFunctionCoefficients:
  """
  ConductionTransferFunctionCoefficients class
  """
  def __init__(self, layers):
    self._layers = layers
#    ctf = CTF(self._layers)
#    self._a, self._b, self._c = ctf.calculate_abc_coefficients()
#    self._d = ctf.calculate_d_coefficients()

  @property
  def a_coefficients(self):
    """
    Get a coefficients of ctf in W/m2K
    :return: [float]
    """
    return self._a

  @property
  def b_coefficients(self):
    """
    Get b coefficients of ctf in W/m2K
    :return: [float]
    """
    return self._b

  @property
  def c_coefficients(self):
    """
    Get c coefficients of ctf in W/m2K
    :return: [float]
    """
    return self._c

  @property
  def d_coefficients(self):
    """
    Get denominator coefficients of ctf
    :return: [float]
    """
    return self._d
