"""Metodos Numericos Aplicados II - practical library."""
from .linear_algebra import crout_tridiagonal, jacobi, gauss_seidel, sor
from .ode import euler, euler_system, rk4_system, estimate_order
from .bvp import (
    shooting_linear_dirichlet,
    shooting_linear_robin,
    shooting_nonlinear_secant,
    shooting_nonlinear_newton,
    shooting_nonlinear_newton_general,
    finite_difference_linear_dirichlet,
    finite_difference_linear_robin,
    finite_difference_nonlinear_dirichlet,
)
from .pde import (
    lax_friedrichs,
    ftcs_advection,
    heat_explicit_dirichlet,
    heat_explicit_robin,
    heat_implicit_dirichlet,
    heat_implicit_robin,
    heat_crank_nicolson_dirichlet,
    wave_explicit_dirichlet,
    wave_implicit_dirichlet,
    wave_explicit_reaction,
)
from .elliptic import poisson_5point_dense, poisson_iterative
from .fem import fem1d_rayleigh_ritz_linear, rectangular_mesh, fem2d_poisson_dirichlet

__all__ = [name for name in globals() if not name.startswith('_')]
