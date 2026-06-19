from __future__ import annotations

from itertools import permutations, combinations
from typing import Iterable, List, Tuple
import math
import numpy as np
from .utils import OptimizationResult


def route_cost(D, route, closed: bool = True) -> float:
    """Costo de una ruta. Si closed=True cierra el ciclo si no esta cerrado."""
    D = np.asarray(D, dtype=float)
    r = list(route)
    if closed and r[0] != r[-1]:
        r = r + [r[0]]
    return float(sum(D[r[i], r[i+1]] for i in range(len(r) - 1)))


def adjacency_matrix_from_edges(n: int, edges: Iterable[Tuple[int, int, float]],
                                directed: bool = False, inf: float = math.inf) -> np.ndarray:
    """Construye matriz de distancias desde aristas 0-indexadas."""
    D = np.full((n, n), inf, dtype=float)
    np.fill_diagonal(D, 0.0)
    for i, j, w in edges:
        D[i, j] = min(D[i, j], float(w))
        if not directed:
            D[j, i] = min(D[j, i], float(w))
    return D


def tsp_bruteforce(D, start: int = 0, closed: bool = True) -> OptimizationResult:
    """TSP exacto por fuerza bruta. Recomendado solo para n pequeno."""
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    cities = [i for i in range(n) if i != start]
    best_cost = math.inf
    best_route = None
    history = []
    for perm in permutations(cities):
        route = [start] + list(perm)
        cost = route_cost(D, route, closed=closed)
        history.append((route + ([start] if closed else []), cost))
        if cost < best_cost:
            best_cost = cost
            best_route = route + ([start] if closed else [])
    return OptimizationResult(x=best_route, fun=best_cost, nit=len(history),
                              success=best_route is not None,
                              message="Fuerza bruta finalizada", history=history)


def held_karp_tsp(D, start: int = 0) -> OptimizationResult:
    """TSP exacto por programacion dinamica de Held-Karp."""
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if D.shape[0] != D.shape[1]:
        raise ValueError("D debe ser cuadrada")
    vertices = [i for i in range(n) if i != start]
    # C[(S_mask, j)] = (cost, predecessor), S contiene j y no contiene start.
    C = {}
    index = {v: k for k, v in enumerate(vertices)}
    for j in vertices:
        mask = 1 << index[j]
        C[(mask, j)] = (float(D[start, j]), start)
    for size in range(2, len(vertices) + 1):
        for subset in combinations(vertices, size):
            mask = sum(1 << index[v] for v in subset)
            for j in subset:
                prev_mask = mask & ~(1 << index[j])
                best = (math.inf, None)
                for k in subset:
                    if k == j:
                        continue
                    cand = C[(prev_mask, k)][0] + D[k, j]
                    if cand < best[0]:
                        best = (float(cand), k)
                C[(mask, j)] = best
    full_mask = (1 << len(vertices)) - 1
    best_total = (math.inf, None)
    for j in vertices:
        cost = C[(full_mask, j)][0] + D[j, start]
        if cost < best_total[0]:
            best_total = (float(cost), j)
    # reconstruccion: se guarda el camino hacia atras y luego se invierte
    last = best_total[1]
    mask = full_mask
    if last is None:
        return OptimizationResult(x=None, fun=math.inf, nit=len(C), success=False,
                                  message="No se encontro circuito")
    back_path = []
    while last != start:
        back_path.append(last)
        _, pred = C[(mask, last)]
        mask = mask & ~(1 << index[last])
        last = pred
    route = [start] + list(reversed(back_path)) + [start]
    return OptimizationResult(x=route, fun=best_total[0], nit=len(C), success=True,
                              message="Held-Karp finalizado", extra={"table": C})


def is_hamiltonian_path(adj, path) -> bool:
    """Comprueba si path es camino hamiltoniano en una matriz de adyacencia."""
    A = np.asarray(adj)
    path = list(path)
    n = A.shape[0]
    if len(path) != n or len(set(path)) != n:
        return False
    return all(A[path[i], path[i+1]] != 0 for i in range(n-1))


def hamiltonian_paths_bruteforce(adj, start: int | None = None) -> list[list[int]]:
    """Enumera caminos hamiltonianos en grafos pequenos."""
    A = np.asarray(adj)
    n = A.shape[0]
    vertices = list(range(n))
    paths = []
    if start is None:
        perms = permutations(vertices)
    else:
        perms = ([start] + list(p) for p in permutations([v for v in vertices if v != start]))
    for p in perms:
        if is_hamiltonian_path(A, p):
            paths.append(list(p))
    return paths
