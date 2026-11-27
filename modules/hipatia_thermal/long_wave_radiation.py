import os
import math
import cmath
import time
import numpy as np
try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError:
    sp = None
    spla = None
import helpers.constants as cte

##########################################################################################################
#LongWaveRadiation calculates the incoming net long-wave radiation heat flux on every urban outdoor surface 
#from the outdoor surface temperatures by using the radiosity method for gray and diffuse surfaces
########################################################################################################## 

class LongWaveRadiation: 
    """Long-wave radiosity model for gray, diffuse surfaces.

    Constructor parameters
    ----------------------
    ``NumSurf`` / ``N``:
        Number of thermal cells.
    ``FF``:
        Sparse ``(N, N)`` view-factor matrix.
    ``eps``:
        Per-cell long-wave emissivity ``(N,)``.

    The system matrix does not change between hours. The constructor performs a
    single LU factorization and ``rad_heat_flux`` reuses it in every thermal
    iteration. A C/C++ implementation should retain this separation to avoid
    factorizing inside the annual loop.
    """

    def __init__(self, NumSurf, FF, eps):
        self._NumSurf = NumSurf
        self._FF = FF
        self._eps = eps
        #self._F = F

        # Option 1: Matrix inversion
        #self._F_inv = self._view_factor_matrix()
        # Option 2: Sparse LU decomposition
        self._view_factor_matrix()

        #self._FF_row_sums = np.sum(self._FF, axis=1) # row-wise sum
        self._FF_row_sums = np.squeeze(np.asarray(self._FF.sum(axis=1))) # (number_cells,) # row-wise sum

    #def view_factor_matrix(NumSup, FF, eps, F):
    def _view_factor_matrix(self):
        """Build and factorize ``I + diag(eps - 1) @ FF``.

        This method returns no data; it stores the LU solver in
        ``self._lu_solver``. CSC sparse storage is used because view factors
        between distant cells are zero.
        """

        #self._F = np.ones((self._NumSurf,self._NumSurf)) # Assuming planar or convex surfaces (F[i,i] = 0): Diagonal must be 1

        self._eps_colum = self._eps[:,np.newaxis]
        self._eps_colum = self._eps_colum - 1

        if sp is not None and spla is not None and sp.issparse(self._FF):
            self._F = self._FF.multiply(self._eps_colum)
            self._F = self._F + sp.eye(self._NumSurf, format='csc') # Assuming planar or convex surfaces (F[i,i] = 0): Diagonal must be 1
            self._lu_solver = spla.splu(self._F.tocsc())
        else:
            ff_dense = np.asarray(self._FF, dtype=float)
            self._F = ff_dense * self._eps_colum + np.eye(self._NumSurf, dtype=float)
            self._F_inv = np.linalg.inv(self._F)
            self._lu_solver = None

        # Option 1: Matrix inversion
        #return F_inv

    #def rad_heat_flux(NumSup, F, eps, Ts_o, FF):
    def rad_heat_flux(self, Ts_o, sky_heat_flux, ground_heat_flux):
        """Solve radiosity and incoming net flux for one iteration.

        ``(N,)`` inputs:
          ``Ts_o`` [°C], sky and ground terms [W/m²]. The latter two already
          include the ``(1 - emissivity)`` factor from the original formulation.

        Returns ``J`` and ``qrdl_o`` with shape ``(N,)`` [W/m²]. ``J`` is
        outgoing radiosity and ``qrdl_o`` uses a positive-towards-surface sign.
        """

        """Ts_o_Kelvin = np.zeros(self._NumSurf)
        Ebs_o = np.zeros(self._NumSurf)
        J = np.zeros(self._NumSurf)
        J_ = np.zeros((self._NumSurf,self._NumSurf))
        qrdl_o_ = np.zeros(self._NumSurf)"""

        # Self-emitted power plus external sky and ground contributions.
        Ts_o_Kelvin = Ts_o + 273.15
        Ebs_o = cte.SIGMA*self._eps*(Ts_o_Kelvin**4) + sky_heat_flux + ground_heat_flux
    
        # Option 1: Matrix inversion
        #J = np.dot(self._F_inv, Ebs_o) # (numer_cells) (W/m2)
        # Option 2: Sparse LU decomposition
        # Solve the exchange among all surfaces simultaneously.
        if self._lu_solver is not None:
            J = self._lu_solver.solve(Ebs_o)
        else:
            J = self._F_inv @ Ebs_o

        #Ji - Jj
        # J_ = np.subtract.outer(J,J) #Subtract each element of vector J from each element of vector J

        #Incoming net long-wave radiation heat flux of every surface
        # for i in range(NumSup):
        #     for j in range(NumSup):
        #         qrdl_o[i] = qrdl_o[i] + FF[i,j]*(J[i]-J[j])
    
        # for i in range(NumSup):
        #      qrdl_o_[i] = np.dot(FF[i,:],J_[i,:])

        # TODO: Simulate einsum to evaluate time performance
        # qrdl_o_ = np.einsum('ij,ij->i', self._FF, J_) #Einstein summation: row-wise dot product of FF and J_

        #qrdl_o_ = J * self._FF_row_sums - np.dot(self._FF, J)
        # Σ_j F_ij (J_i - J_j), expresado como dos operaciones matriciales.
        qrdl_o_ = J * self._FF_row_sums - self._FF.dot(J)

        qrdl_o_[:] = - qrdl_o_[:] #Incoming
        
        return J, qrdl_o_
