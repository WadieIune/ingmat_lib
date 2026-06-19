from __future__ import annotations

from typing import Callable, Optional
import math
import numpy as np
from .utils import OptimizationResult, rng_from_seed
from .tsp import route_cost


def pso(objective: Callable[[np.ndarray], float], bounds,
        n_particles: int = 50, max_iter: int = 100,
        w: float = 0.7, c1: float = 1.4, c2: float = 1.4,
        maximize: bool = False, seed: Optional[int] = None) -> OptimizationResult:
    """Particle Swarm Optimization para funciones reales."""
    rng = rng_from_seed(seed)
    bounds = np.asarray(bounds, dtype=float)
    lb, ub = bounds[:, 0], bounds[:, 1]
    dim = len(lb)
    x = rng.uniform(lb, ub, size=(n_particles, dim))
    v = rng.uniform(-(ub-lb), ub-lb, size=(n_particles, dim)) * 0.1
    pbest = x.copy()
    vals = np.array([objective(xx) for xx in x], dtype=float)
    pbest_vals = vals.copy()
    idx = np.argmax(vals) if maximize else np.argmin(vals)
    gbest = x[idx].copy()
    gbest_val = float(vals[idx])
    history = []
    for it in range(max_iter):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        x = np.clip(x + v, lb, ub)
        vals = np.array([objective(xx) for xx in x], dtype=float)
        improved = vals > pbest_vals if maximize else vals < pbest_vals
        pbest[improved] = x[improved]
        pbest_vals[improved] = vals[improved]
        idx = np.argmax(pbest_vals) if maximize else np.argmin(pbest_vals)
        if (maximize and pbest_vals[idx] > gbest_val) or ((not maximize) and pbest_vals[idx] < gbest_val):
            gbest = pbest[idx].copy()
            gbest_val = float(pbest_vals[idx])
        history.append((it, gbest.copy(), gbest_val))
    return OptimizationResult(x=gbest, fun=gbest_val, nit=max_iter, success=True,
                              message="PSO finalizado", history=history)


def ant_colony_tsp(D, n_ants: int = 20, n_iter: int = 100,
                   alpha: float = 1.0, beta: float = 2.0,
                   rho: float = 0.5, Q: float = 1.0,
                   start: int = 0, seed: Optional[int] = None) -> OptimizationResult:
    """ACO para TSP/circuito hamiltoniano."""
    rng = rng_from_seed(seed)
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    tau = np.ones((n, n), dtype=float) / (n*n)
    eta = np.zeros_like(D, dtype=float)
    mask = (D > 0) & np.isfinite(D)
    eta[mask] = 1.0 / D[mask]
    best_route = None
    best_cost = math.inf
    history = []
    for it in range(n_iter):
        routes = []
        costs = []
        for _ in range(n_ants):
            route = [start]
            unvisited = set(range(n))
            unvisited.remove(start)
            ok = True
            while unvisited:
                i = route[-1]
                candidates = np.array(sorted(unvisited), dtype=int)
                desirability = (tau[i, candidates] ** alpha) * (eta[i, candidates] ** beta)
                if desirability.sum() <= 0:
                    ok = False
                    break
                probs = desirability / desirability.sum()
                j = int(rng.choice(candidates, p=probs))
                route.append(j)
                unvisited.remove(j)
            if not ok or not np.isfinite(D[route[-1], start]):
                cost = math.inf
                route = route + [start]
            else:
                route = route + [start]
                cost = route_cost(D, route, closed=False)
            routes.append(route)
            costs.append(cost)
            if cost < best_cost:
                best_cost = float(cost)
                best_route = route.copy()
        tau *= (1.0 - rho)
        for route, cost in zip(routes, costs):
            if not math.isfinite(cost) or cost <= 0:
                continue
            deposit = Q / cost
            for a, b in zip(route[:-1], route[1:]):
                tau[a, b] += deposit
                tau[b, a] += deposit
        history.append((it, best_route.copy() if best_route else None, best_cost))
    return OptimizationResult(x=best_route, fun=best_cost, nit=n_iter,
                              success=best_route is not None,
                              message="ACO TSP finalizado", history=history,
                              extra={"pheromone": tau})


def artificial_bee_colony(f: Callable[[np.ndarray], float], bounds,
                          colony_size: int = 40, max_iter: int = 100,
                          limit: int = 20, a: float = 1.0,
                          maximize: bool = False, seed: Optional[int] = None) -> OptimizationResult:
    """Algoritmo de abejas artificiales simplificado."""
    rng = rng_from_seed(seed)
    bounds = np.asarray(bounds, dtype=float)
    lb, ub = bounds[:, 0], bounds[:, 1]
    n_food = max(2, colony_size // 2)
    dim = len(lb)
    x = rng.uniform(lb, ub, size=(n_food, dim))
    vals = np.array([f(xx) for xx in x], dtype=float)
    trials = np.zeros(n_food, dtype=int)

    def better(v1, v2):
        return v1 > v2 if maximize else v1 < v2

    def fitness_value(val):
        if maximize:
            return 1 + val if val >= 0 else 1 / (1 + abs(val))
        return 1 / (1 + val) if val >= 0 else 1 + abs(val)

    idx = np.argmax(vals) if maximize else np.argmin(vals)
    best = x[idx].copy()
    best_val = float(vals[idx])
    history = []
    for it in range(max_iter):
        for phase in ("employed", "onlooker"):
            probs = np.array([fitness_value(v) for v in vals], dtype=float)
            probs = probs / probs.sum()
            indices = range(n_food) if phase == "employed" else rng.choice(n_food, size=n_food, p=probs)
            for i in indices:
                k = int(rng.integers(0, n_food-1))
                if k >= i:
                    k += 1
                phi = rng.uniform(-a, a, size=dim)
                v = np.clip(x[i] + phi * (x[i] - x[k]), lb, ub)
                fv = float(f(v))
                if better(fv, vals[i]):
                    x[i], vals[i], trials[i] = v, fv, 0
                else:
                    trials[i] += 1
        for i in range(n_food):
            if trials[i] >= limit:
                x[i] = rng.uniform(lb, ub)
                vals[i] = float(f(x[i]))
                trials[i] = 0
        idx = np.argmax(vals) if maximize else np.argmin(vals)
        if better(vals[idx], best_val):
            best = x[idx].copy()
            best_val = float(vals[idx])
        history.append((it, best.copy(), best_val))
    return OptimizationResult(x=best, fun=best_val, nit=max_iter, success=True,
                              message="ABC finalizado", history=history)


def firefly_algorithm(f: Callable[[np.ndarray], float], bounds,
                      n_fireflies: int = 40, max_iter: int = 100,
                      alpha: float = 0.2, beta0: float = 1.0, gamma: float = 1.0,
                      maximize: bool = False, seed: Optional[int] = None) -> OptimizationResult:
    """Algoritmo de luciernagas para optimizacion continua."""
    rng = rng_from_seed(seed)
    bounds = np.asarray(bounds, dtype=float)
    lb, ub = bounds[:, 0], bounds[:, 1]
    dim = len(lb)
    x = rng.uniform(lb, ub, size=(n_fireflies, dim))
    vals = np.array([f(xx) for xx in x], dtype=float)

    def is_better(a, b):
        return a > b if maximize else a < b

    history = []
    for it in range(max_iter):
        for i in range(n_fireflies):
            for j in range(n_fireflies):
                if is_better(vals[j], vals[i]):
                    r2 = np.sum((x[i] - x[j])**2)
                    beta = beta0 * math.exp(-gamma * r2)
                    step = beta*(x[j] - x[i]) + alpha*(rng.random(dim) - 0.5)*(ub - lb)
                    candidate = np.clip(x[i] + step, lb, ub)
                    f_candidate = float(f(candidate))
                    if is_better(f_candidate, vals[i]):
                        x[i] = candidate
                        vals[i] = f_candidate
        alpha *= 0.97
        idx = np.argmax(vals) if maximize else np.argmin(vals)
        history.append((it, x[idx].copy(), float(vals[idx])))
    idx = np.argmax(vals) if maximize else np.argmin(vals)
    return OptimizationResult(x=x[idx].copy(), fun=float(vals[idx]), nit=max_iter,
                              success=True, message="Luciérnagas finalizado",
                              history=history)
