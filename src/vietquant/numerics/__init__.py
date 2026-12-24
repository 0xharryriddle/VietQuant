"""Numerical building blocks shared by the quant-maths modules (standard library only).

Root finding, dense linear algebra, FFT, quadrature, least squares, special functions, a
Crank–Nicolson PDE solver, Sobol/Halton quasi-random points with a Brownian bridge, and
reverse-mode automatic differentiation (:mod:`vietquant.numerics.aad`, used as a module
because its elementary functions shadow :mod:`math`).  Everything is pure Python,
deterministic and sized for model calibration, not bulk data.
"""

from vietquant.numerics import aad
from vietquant.numerics.fft import fft, ifft
from vietquant.numerics.linalg import (
    LinAlgError,
    check_covariance,
    check_psd,
    check_square,
    cho_solve,
    cholesky,
    det,
    dot,
    eigh,
    identity,
    inv,
    inv_spd,
    lstsq,
    matmul,
    matvec,
    outer,
    power_iteration_max,
    quad_form,
    solve,
    solve_tridiagonal,
    submatrix,
    transpose,
)
from vietquant.numerics.optimize import (
    LeastSquaresResult,
    MinimizeResult,
    NelderMeadResult,
    bfgs_minimize,
    levenberg_marquardt,
    nelder_mead,
)
from vietquant.numerics.pde import PDEResult, pde_price
from vietquant.numerics.quadrature import QuadratureError, gauss_legendre, quad
from vietquant.numerics.roots import RootError, bracket_root, brentq, newton
from vietquant.numerics.sobol import (
    MAX_SOBOL_DIM,
    Sobol,
    brownian_bridge,
    halton_points,
    normal_from_uniform,
    sobol_points,
)
from vietquant.numerics.special import (
    dawson,
    erfi,
    normal_cdf,
    normal_pdf,
    normal_ppf,
    normal_sf,
)

__all__ = [
    "MAX_SOBOL_DIM",
    "LeastSquaresResult",
    "LinAlgError",
    "MinimizeResult",
    "NelderMeadResult",
    "PDEResult",
    "QuadratureError",
    "RootError",
    "Sobol",
    "aad",
    "bracket_root",
    "bfgs_minimize",
    "brentq",
    "brownian_bridge",
    "check_covariance",
    "check_psd",
    "check_square",
    "cho_solve",
    "cholesky",
    "dawson",
    "det",
    "dot",
    "eigh",
    "erfi",
    "fft",
    "gauss_legendre",
    "halton_points",
    "identity",
    "ifft",
    "inv",
    "inv_spd",
    "levenberg_marquardt",
    "lstsq",
    "matmul",
    "matvec",
    "nelder_mead",
    "newton",
    "normal_cdf",
    "normal_from_uniform",
    "normal_pdf",
    "normal_ppf",
    "normal_sf",
    "outer",
    "pde_price",
    "power_iteration_max",
    "quad",
    "quad_form",
    "solve",
    "solve_tridiagonal",
    "sobol_points",
    "submatrix",
    "transpose",
]
