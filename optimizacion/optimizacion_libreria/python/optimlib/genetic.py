from __future__ import annotations

from typing import Callable, Optional, Tuple
import math
import numpy as np
from .utils import OptimizationResult, rng_from_seed
from .tsp import route_cost


def _tournament(pop, scores, rng, k=2, maximize=True):
    idx = rng.choice(len(pop), size=k, replace=False)
    best = idx[np.argmax(scores[idx])] if maximize else idx[np.argmin(scores[idx])]
    return pop[best].copy()


def _one_point(p1, p2, rng):
    n = len(p1)
    cut = rng.integers(1, n)
    return np.r_[p1[:cut], p2[cut:]], np.r_[p2[:cut], p1[cut:]]


def _uniform(p1, p2, rng):
    mask = rng.random(len(p1)) < 0.5
    h1 = np.where(mask, p1, p2)
    h2 = np.where(mask, p2, p1)
    return h1, h2


def genetic_algorithm_binary(fitness: Callable[[np.ndarray], float],
                             n_bits: int,
                             population_size: int = 40,
                             generations: int = 100,
                             mutation_rate: Optional[float] = None,
                             crossover: str = "one_point",
                             tournament_k: int = 2,
                             elitism: int = 1,
                             maximize: bool = True,
                             seed: Optional[int] = None) -> OptimizationResult:
    """Algoritmo genetico para cromosomas binarios."""
    rng = rng_from_seed(seed)
    if mutation_rate is None:
        mutation_rate = 1.0 / n_bits
    pop = rng.integers(0, 2, size=(population_size, n_bits), dtype=int)
    history = []
    best_x, best_score = None, -math.inf if maximize else math.inf
    for gen in range(generations):
        scores = np.array([fitness(ind) for ind in pop], dtype=float)
        order = np.argsort(scores)
        if maximize:
            order = order[::-1]
        if (maximize and scores[order[0]] > best_score) or ((not maximize) and scores[order[0]] < best_score):
            best_score = float(scores[order[0]])
            best_x = pop[order[0]].copy()
        history.append((gen, best_x.copy(), best_score))
        new_pop = [pop[i].copy() for i in order[:elitism]]
        while len(new_pop) < population_size:
            p1 = _tournament(pop, scores, rng, tournament_k, maximize)
            p2 = _tournament(pop, scores, rng, tournament_k, maximize)
            if crossover == "uniform":
                h1, h2 = _uniform(p1, p2, rng)
            else:
                h1, h2 = _one_point(p1, p2, rng)
            for h in (h1, h2):
                mut = rng.random(n_bits) < mutation_rate
                h[mut] = 1 - h[mut]
                new_pop.append(h)
                if len(new_pop) >= population_size:
                    break
        pop = np.asarray(new_pop[:population_size], dtype=int)
    return OptimizationResult(x=best_x, fun=best_score, nit=generations,
                              success=True, message="GA binario finalizado",
                              history=history)


def knapsack_ga(values, weights, capacity: float, penalty: float = 1000.0,
                **kwargs) -> OptimizationResult:
    """GA binario para el problema de la mochila 0-1."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = len(values)
    def fit(bits):
        w = float(np.dot(weights, bits))
        v = float(np.dot(values, bits))
        return v if w <= capacity else v - penalty * (w - capacity)
    res = genetic_algorithm_binary(fit, n, maximize=True, **kwargs)
    res.extra.update({"weight": float(np.dot(weights, res.x)), "capacity": capacity})
    return res


def cycle_crossover(p1, p2, fixed_start: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Cruce ciclico para permutaciones."""
    p1 = np.asarray(p1, dtype=int)
    p2 = np.asarray(p2, dtype=int)
    if len(p1) != len(p2):
        raise ValueError("Padres de distinta longitud")
    n = len(p1)
    child1 = np.empty(n, dtype=int)
    child2 = np.empty(n, dtype=int)
    visited = np.zeros(n, dtype=bool)
    cycle = 0
    while not visited.all():
        start = int(np.where(~visited)[0][0])
        idx = start
        indices = []
        while not visited[idx]:
            visited[idx] = True
            indices.append(idx)
            idx = int(np.where(p1 == p2[idx])[0][0])
        if cycle % 2 == 0:
            child1[indices] = p1[indices]
            child2[indices] = p2[indices]
        else:
            child1[indices] = p2[indices]
            child2[indices] = p1[indices]
        cycle += 1
    if fixed_start:
        # rota para conservar el primer elemento de p1 como inicio.
        s = p1[0]
        child1 = np.r_[s, child1[child1 != s]]
        child2 = np.r_[s, child2[child2 != s]]
    return child1, child2


def _swap_mutation(route, rng, fixed_start=True):
    r = route.copy()
    lo = 1 if fixed_start else 0
    i, j = rng.choice(np.arange(lo, len(r)), size=2, replace=False)
    r[i], r[j] = r[j], r[i]
    return r


def genetic_tsp(D, population_size: int = 60, generations: int = 200,
                mutation_rate: float = 0.2, tournament_k: int = 2,
                elitism: int = 2, start: int = 0, seed: Optional[int] = None) -> OptimizationResult:
    """Algoritmo genetico para TSP con cromosomas-permutacion."""
    rng = rng_from_seed(seed)
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    others = [i for i in range(n) if i != start]
    pop = np.array([[start] + list(rng.permutation(others)) for _ in range(population_size)], dtype=int)
    history = []
    best_route, best_cost = None, math.inf
    for gen in range(generations):
        costs = np.array([route_cost(D, r, closed=True) for r in pop])
        order = np.argsort(costs)
        if costs[order[0]] < best_cost:
            best_cost = float(costs[order[0]])
            best_route = pop[order[0]].copy()
        history.append((gen, best_route.copy(), best_cost))
        new_pop = [pop[i].copy() for i in order[:elitism]]
        while len(new_pop) < population_size:
            p1 = _tournament(pop, costs, rng, tournament_k, maximize=False)
            p2 = _tournament(pop, costs, rng, tournament_k, maximize=False)
            h1, h2 = cycle_crossover(p1, p2, fixed_start=True)
            for h in (h1, h2):
                if rng.random() < mutation_rate:
                    h = _swap_mutation(h, rng, fixed_start=True)
                new_pop.append(h)
                if len(new_pop) >= population_size:
                    break
        pop = np.asarray(new_pop[:population_size], dtype=int)
    final_route = [int(v) for v in best_route] + [int(start)]
    return OptimizationResult(x=final_route, fun=best_cost, nit=generations,
                              success=True, message="GA TSP finalizado", history=history)
