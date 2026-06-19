"""Herramientas docentes para EDAs y EDEs.

La librería separa utilidades de probabilidad, procesos estocásticos, ecuaciones
aleatorias y ecuaciones diferenciales estocásticas.
"""

from .processes import simulate_wiener, simulate_poisson_homogeneous, simulate_poisson_nonhomogeneous
from .rde import riccati_solution, riccati_density, sis_solution
from .sde import euler_maruyama, geometric_brownian_exact, vasicek_exact_path, vasicek_moments

__all__ = [
    "simulate_wiener",
    "simulate_poisson_homogeneous",
    "simulate_poisson_nonhomogeneous",
    "riccati_solution",
    "riccati_density",
    "sis_solution",
    "euler_maruyama",
    "geometric_brownian_exact",
    "vasicek_exact_path",
    "vasicek_moments",
]
