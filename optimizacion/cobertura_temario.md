# Cobertura del temario

| Tema | Contenido | MATLAB | Python |
|---|---|---|---|
| Diferenciacion numerica | Derivadas por diferencias finitas, gradiente y Hessiano numericos | `diferencias_finitas.m`, `gradiente_numerico.m`, `hessiano_numerico.m` | `finite_differences.py` |
| Tema 2 | Busqueda dicotomica, seccion aurea, Fibonacci, Newton 1D, busqueda lineal | `busqueda_dicotomica.m`, `busqueda_aurea.m`, `busqueda_fibonacci.m`, `newton_1d.m`, `armijo.m` | `one_dimensional.py`, `line_search.py` |
| Tema 3 | Programacion lineal y simplex | `simplex_tablas.m`, `linprog_solver.m` | `linear_programming.py` |
| Tema 4 | Gradiente, Newton multidimensional, cuasi-Newton | `gradiente_descendente.m`, `newton_nd.m` | `unconstrained.py` (`gradient_descent`, `newton_nd`, `bfgs`) |
| Tema 5 | Multiplicadores de Lagrange y Hessiano orlado | `lagrange_solve.m` | `constrained.py` (`solve_lagrange_sympy`, `bordered_hessian_2d`) |
| Tema 6 | Penalizacion, Lagrangiano aumentado | `penalizacion.m` | `constrained.py` (`penalty_method`, `augmented_lagrangian_equality`) |
| Tema 7 | TSP, fuerza bruta, Held-Karp, caminos hamiltonianos | `tsp_fuerza_bruta.m`, `held_karp_tsp.m`, `route_cost.m` | `tsp.py` |
| Tema 8 | Algoritmos geneticos, mochila, TSP con GA | `ga_binario.m`, `mochila_ga.m`, `ga_tsp.m`, `crossover_ciclico.m` | `genetic.py` |
| Tema 9 | ACO, PSO, abejas artificiales, luciernagas | `aco_tsp.m`, `pso.m`, `abc.m`, `algoritmo_luciernagas.m` | `swarm.py` |

## Codigos originales incorporados

Los scripts `.m` subidos inicialmente se guardaron sin modificar en:

```text
matlab/originales/m_files/
```

Los archivos `.mlx` adjuntos se extrajeron como scripts `.m` en:

```text
matlab/originales/mlx_convertidos/
```

De esta forma se conserva el material original y, al mismo tiempo, se proporciona una API mas limpia y reutilizable en `+optimlib` y `python/optimlib`.
