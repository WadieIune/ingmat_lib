"""IngMat Optimization Library.

Paquete docente para el modulo de optimizacion: diferencias finitas,
optimizacion 1D, simplex, metodos sin/con restricciones, TSP, algoritmos
geneticos y algoritmos de enjambre.
"""

from .utils import OptimizationResult
from .finite_differences import derivative, second_derivative, gradient, hessian, derivative_from_data
from .one_dimensional import dichotomous_search, golden_section_search, fibonacci_search, quadratic_interpolation, bisection_root, newton_1d
from .line_search import armijo_backtracking, exact_line_search, wolfe_backtracking
from .unconstrained import gradient_descent, newton_nd, bfgs
from .constrained import penalty_method, augmented_lagrangian_equality, bordered_hessian_2d, solve_lagrange_sympy
from .linear_programming import simplex, solve_linprog
from .tsp import route_cost, adjacency_matrix_from_edges, tsp_bruteforce, held_karp_tsp, hamiltonian_paths_bruteforce
from .genetic import genetic_algorithm_binary, knapsack_ga, cycle_crossover, genetic_tsp
from .swarm import pso, ant_colony_tsp, artificial_bee_colony, firefly_algorithm

__all__ = [name for name in globals() if not name.startswith('_')]
