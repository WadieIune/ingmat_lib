from __future__ import annotations

from typing import Callable
import numpy as np
from .one_dimensional import golden_section_search


def armijo_backtracking(f: Callable[[np.ndarray], float],
                        grad: Callable[[np.ndarray], np.ndarray],
                        x, d,
                        alpha0: float = 1.0,
                        rho: float = 0.5,
                        c: float = 1e-4,
                        max_iter: int = 50) -> float:
    """Contraccion de paso con condicion de Armijo."""
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    alpha = alpha0
    fx = float(f(x))
    gd = float(np.dot(grad(x), d))
    if gd >= 0:
        raise ValueError("d no es direccion de descenso")
    for _ in range(max_iter):
        if float(f(x + alpha*d)) <= fx + c * alpha * gd:
            return float(alpha)
        alpha *= rho
    return float(alpha)


def exact_line_search(f: Callable[[np.ndarray], float], x, d,
                      a: float = 0.0, b: float = 1.0,
                      tol: float = 1e-6) -> float:
    """Busqueda aurea de t que minimiza f(x+t d) en [a,b]."""
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    phi = lambda t: f(x + t*d)
    return float(golden_section_search(phi, a, b, tol=tol).x)


def wolfe_backtracking(f: Callable[[np.ndarray], float],
                       grad: Callable[[np.ndarray], np.ndarray],
                       x, d,
                       alpha0: float = 1.0,
                       rho: float = 0.5,
                       c1: float = 1e-4,
                       c2: float = 0.9,
                       max_iter: int = 50) -> float:
    """Busqueda simple que intenta cumplir Armijo y curvatura de Wolfe."""
    x = np.asarray(x, dtype=float)
    d = np.asarray(d, dtype=float)
    alpha = alpha0
    fx = float(f(x))
    gd0 = float(np.dot(grad(x), d))
    if gd0 >= 0:
        raise ValueError("d no es direccion de descenso")
    best = alpha
    for _ in range(max_iter):
        xn = x + alpha*d
        armijo = float(f(xn)) <= fx + c1 * alpha * gd0
        curvature = float(np.dot(grad(xn), d)) >= c2 * gd0
        if armijo and curvature:
            return float(alpha)
        best = alpha
        alpha *= rho
    return float(best)
