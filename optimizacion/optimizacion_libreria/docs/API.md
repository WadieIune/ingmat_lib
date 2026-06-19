# API resumida

## Python

```python
from optimlib import *
```

Funciones principales:

- `derivative`, `second_derivative`, `gradient`, `hessian`
- `dichotomous_search`, `golden_section_search`, `fibonacci_search`, `quadratic_interpolation`, `newton_1d`
- `armijo_backtracking`, `exact_line_search`, `wolfe_backtracking`
- `gradient_descent`, `newton_nd`, `bfgs`
- `simplex`, `solve_linprog`
- `penalty_method`, `augmented_lagrangian_equality`, `bordered_hessian_2d`, `solve_lagrange_sympy`
- `tsp_bruteforce`, `held_karp_tsp`, `hamiltonian_paths_bruteforce`
- `genetic_algorithm_binary`, `knapsack_ga`, `genetic_tsp`, `cycle_crossover`
- `pso`, `ant_colony_tsp`, `artificial_bee_colony`, `firefly_algorithm`

## MATLAB

```matlab
addpath(genpath('matlab'));
```

Funciones principales en `+optimlib`:

- `diferencias_finitas`, `gradiente_numerico`, `hessiano_numerico`
- `busqueda_dicotomica`, `busqueda_aurea`, `busqueda_fibonacci`, `newton_1d`, `armijo`
- `gradiente_descendente`, `newton_nd`
- `simplex_tablas`, `linprog_solver`
- `lagrange_solve`, `penalizacion`
- `tsp_fuerza_bruta`, `held_karp_tsp`, `route_cost`
- `ga_binario`, `mochila_ga`, `ga_tsp`, `crossover_ciclico`
- `pso`, `aco_tsp`, `abc`, `algoritmo_luciernagas`
