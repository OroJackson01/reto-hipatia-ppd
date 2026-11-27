import os
import math
import cmath
import time
import numpy as np

##########################################################################################################
#SurfaceBalance calculates the indoor and outdoor surface temperatures from indoor and outdoor boundary
#conditions and heat transfer function coefficients of the wall
########################################################################################################## 

class SurfaceBalance:
    """CTF conduction and convection balance for each thermal cell.

    Coefficients are organized by time lag and cell. Matrices ``Coeff_a`` ...
    ``Coeff_d`` have shape ``(n_coefficients + 1, N)`` and vectors ``Coeff_a0``
    ... ``Coeff_c0`` have shape ``(N,)``. All cells are computed independently
    and vectorized in this module.

    Sign convention inherited from the original model: ``qs_i`` and ``qs_o``
    are conductive heat fluxes at the indoor and outdoor faces. This convention
    must be preserved when porting the equations, even if memory layout changes.
    """

    def __init__(self, NumRoots, NumCoeff, Coeff_a, Coeff_b, Coeff_c, Coeff_d, Coeff_a0, Coeff_b0, Coeff_c0):
        self._NumRoots = NumRoots
        self._NumCoeff = NumCoeff
        self._Coeff_a = Coeff_a
        self._Coeff_b = Coeff_b
        self._Coeff_c = Coeff_c
        self._Coeff_d = Coeff_d
        self._Coeff_a0 = Coeff_a0
        self._Coeff_b0 = Coeff_b0
        self._Coeff_c0 = Coeff_c0 

    def surface_temperatures(self, Tinf_i, Tinf_o, hc_i, hc_o, qrd_o, h_i, h_o):
        """Solve each cell's 2x2 system for the current time step.

        ``Tinf_i`` and ``Tinf_o`` are scalar [°C] values; ``hc_i`` and ``hc_o``
        are scalar [W/(m²·K)] values. ``qrd_o``, ``h_i`` and ``h_o`` are ``(N,)``
        vectors. Returns indoor/outdoor temperatures [°C] and indoor/outdoor
        heat fluxes [W/m²], all with shape ``(N,)``.
        """
    
        # h_i = 0
        # h_o = 0
        # for h in range(int(NumRaices)):
        #     if p-h-1 < 0: break
        #     h_i = h_i + Coeff_a[h+1]*Ts_i[p-h-1] - Coeff_b[h+1]*Ts_o[p-h-1] - Coeff_d[h+1]*qs_i[p-h-1]
        #     h_o = h_o + Coeff_b[h+1]*Ts_i[p-h-1] + Coeff_c[h+1]*Ts_o[p-h-1] - Coeff_d[h+1]*qs_o[p-h-1]

        #detCoeff = np.zeros(NumSup)

        #detCoeff[:] = (Coeff_a0[:] + hc_i)*(Coeff_c0[:] - hc_o) + Coeff_b0[:]**2
        # Determinant of the N independent 2x2 systems, computed element-wise.
        detCoeff = (self._Coeff_a0 + hc_i)*(self._Coeff_c0 - hc_o) + self._Coeff_b0**2

        A = self._Coeff_c0 - hc_o
        B = self._Coeff_b0
        C = -B
        D = self._Coeff_a0 + hc_i

        #Calculate radiant-convective outdoor temperature
        Tcr_o = Tinf_o + qrd_o/hc_o    

        E = hc_i*Tinf_i - h_i
        F = -hc_o*Tcr_o - h_o

        Ts_i = 1/detCoeff * (A*E + B*F)
        Ts_o = 1/detCoeff * (C*E + D*F)

        qs_i = self._Coeff_a0*Ts_i - self._Coeff_b0*Ts_o + h_i
        qs_o = self._Coeff_b0*Ts_i + self._Coeff_c0*Ts_o + h_o

        return Ts_i, Ts_o, qs_i, qs_o

    def convolution(self, Ts_i, Ts_o, qs_i, qs_o, p):
        """Accumulate CTF thermal memory from previous time steps.

        The four history arrays have shape ``(T, N)`` and ``p`` is the current
        step. Only ``min(p, NumRoots)`` previous rows are read. Returns two
        ``(N,)`` vectors consumed by ``surface_temperatures``.

        Coefficients were supplied in reverse order; therefore the selected
        slice is ``NumCoeff-h:NumCoeff`` while history advances over ``p-h:p``.
        """
    
        # h_i = 0
        # h_o = 0
        # for h in range(int(NumRaices)):
        #     if p-h-1 < 0: break
        #     h_i = h_i + Coeff_a[h+1]*Ts_i[p-h-1] - Coeff_b[h+1]*Ts_o[p-h-1] - Coeff_d[h+1]*qs_i[p-h-1]
        #     h_o = h_o + Coeff_b[h+1]*Ts_i[p-h-1] + Coeff_c[h+1]*Ts_o[p-h-1] - Coeff_d[h+1]*qs_o[p-h-1]
        
        # h = min(p, int(NumRaices))
        # h_i = np.dot(Coeff_a[100-h:100],Ts_i[p-h:p]) - np.dot(Coeff_b[100-h:100],Ts_o[p-h:p]) - np.dot(Coeff_d[100-h:100],qs_i[p-h:p])  
        # h_o = np.dot(Coeff_b[100-h:100],Ts_i[p-h:p]) + np.dot(Coeff_c[100-h:100],Ts_o[p-h:p]) - np.dot(Coeff_d[100-h:100],qs_o[p-h:p])
    
        # Column-wise product: each cell column retains its own history.
        h = min(p, int(self._NumRoots))
        h_i = np.einsum('ij,ij->j', self._Coeff_a[self._NumCoeff-h:self._NumCoeff], Ts_i[p-h:p]) - \
              np.einsum('ij,ij->j', self._Coeff_b[self._NumCoeff-h:self._NumCoeff], Ts_o[p-h:p]) - \
              np.einsum('ij,ij->j', self._Coeff_d[self._NumCoeff-h:self._NumCoeff], qs_i[p-h:p])
        h_o = np.einsum('ij,ij->j', self._Coeff_b[self._NumCoeff-h:self._NumCoeff], Ts_i[p-h:p]) + \
              np.einsum('ij,ij->j', self._Coeff_c[self._NumCoeff-h:self._NumCoeff], Ts_o[p-h:p]) - \
              np.einsum('ij,ij->j', self._Coeff_d[self._NumCoeff-h:self._NumCoeff], qs_o[p-h:p])
    
        return h_i, h_o
