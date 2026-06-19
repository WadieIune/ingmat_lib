from __future__ import annotations

from typing import Callable, List, Tuple
import math
import numpy as np
from .utils import OptimizationResult


def dichotomous_search(f: Callable[[float], float], a: float, b: float,
                       epsilon: float = 1e-5, tol: float = 1e-6,
                       max_iter: int = 1000) -> OptimizationResult:
    """Busqueda dicotomica para minimizar una funcion unimodal en [a,b]."""
    if not a < b:
        raise ValueError("Se requiere a < b")
    if epsilon <= 0 or tol <= 0:
        raise ValueError("epsilon y tol deben ser positivos")
    history: List[Tuple[float, float, float, float]] = []
    nit = 0
    while (b - a) > tol and nit < max_iter:
        mid = 0.5 * (a + b)
        x1 = mid - epsilon / 2
        x2 = mid + epsilon / 2
        if x1 <= a:
            x1 = a + epsilon / 2
        if x2 >= b:
            x2 = b - epsilon / 2
        f1, f2 = f(x1), f(x2)
        history.append((a, x1, x2, b))
        if f1 <= f2:
            b = x2
        else:
            a = x1
        nit += 1
    x = 0.5 * (a + b)
    return OptimizationResult(x=x, fun=float(f(x)), nit=nit,
                              success=(b-a) <= tol,
                              message="Busqueda dicotomica finalizada",
                              history=history, extra={"interval": (a, b)})


def golden_section_search(f: Callable[[float], float], a: float, b: float,
                          tol: float = 1e-6, max_iter: int = 1000) -> OptimizationResult:
    """Busqueda de la seccion aurea para minimizar en [a,b]."""
    if not a < b:
        raise ValueError("Se requiere a < b")
    tau = (math.sqrt(5) - 1) / 2
    y = a + (1 - tau) * (b - a)
    z = a + tau * (b - a)
    fy, fz = f(y), f(z)
    history = []
    nit = 0
    while (b - a) > tol and nit < max_iter:
        history.append((a, y, z, b))
        if fy > fz:
            a = y
            y = z
            fy = fz
            z = a + tau * (b - a)
            fz = f(z)
        else:
            b = z
            z = y
            fz = fy
            y = a + (1 - tau) * (b - a)
            fy = f(y)
        nit += 1
    x = 0.5 * (a + b)
    return OptimizationResult(x=x, fun=float(f(x)), nit=nit,
                              success=(b-a) <= tol,
                              message="Busqueda aurea finalizada",
                              history=history, extra={"interval": (a, b)})


def _fibonacci_until(value: float) -> list[int]:
    F = [1, 1]
    while F[-1] < value:
        F.append(F[-1] + F[-2])
    return F


def fibonacci_search(f: Callable[[float], float], a: float, b: float,
                     tol: float = 1e-6) -> OptimizationResult:
    """Busqueda de Fibonacci para minimizar una funcion unimodal en [a,b]."""
    if not a < b:
        raise ValueError("Se requiere a < b")
    if tol <= 0:
        raise ValueError("tol debe ser positivo")
    F = _fibonacci_until((b - a) / tol)
    N = len(F)
    if N < 3:
        x = 0.5 * (a + b)
        return OptimizationResult(x=x, fun=float(f(x)), nit=0, success=True)
    w = (F[N-2] / F[N-1]) * (b - a)
    x1 = b - w
    x2 = a + w
    f1, f2 = f(x1), f(x2)
    history = []
    for k in range(1, N-1):
        history.append((a, x1, x2, b))
        if f1 > f2:
            a = x1
            x1, f1 = x2, f2
            ratio = F[N-k-2] / F[N-k-1] if (N-k-1) > 0 else 0.5
            x2 = a + ratio * (b - a)
            f2 = f(x2)
        else:
            b = x2
            x2, f2 = x1, f1
            ratio = F[N-k-2] / F[N-k-1] if (N-k-1) > 0 else 0.5
            x1 = b - ratio * (b - a)
            f1 = f(x1)
        if (b - a) <= tol:
            break
    x = 0.5 * (a + b)
    return OptimizationResult(x=x, fun=float(f(x)), nit=len(history),
                              success=(b-a) <= tol,
                              message="Busqueda de Fibonacci finalizada",
                              history=history, extra={"interval": (a, b), "F": F})


def quadratic_interpolation(f: Callable[[float], float], x1: float, x2: float, x3: float,
                            tol: float = 1e-8, max_iter: int = 100) -> OptimizationResult:
    """Interpolacion cuadratica sucesiva para minimizar."""
    xs = np.array([x1, x2, x3], dtype=float)
    history = []
    last = x2
    for k in range(max_iter):
        fs = np.array([f(float(x)) for x in xs])
        denom = ((xs[1] - xs[2]) * fs[0] +
                 (xs[2] - xs[0]) * fs[1] +
                 (xs[0] - xs[1]) * fs[2])
        if abs(denom) < 1e-15:
            break
        numer = ((xs[1]**2 - xs[2]**2) * fs[0] +
                 (xs[2]**2 - xs[0]**2) * fs[1] +
                 (xs[0]**2 - xs[1]**2) * fs[2])
        x = 0.5 * numer / denom
        history.append((xs.copy(), x, float(f(x))))
        if abs(x - last) < tol:
            return OptimizationResult(x=float(x), fun=float(f(x)), nit=k+1,
                                      success=True, history=history,
                                      message="Interpolacion cuadratica finalizada")
        # reemplaza el peor punto por el vertice calculado
        worst = int(np.argmax(fs))
        xs[worst] = x
        xs.sort()
        last = x
    x = float(xs[np.argmin([f(float(t)) for t in xs])])
    return OptimizationResult(x=x, fun=float(f(x)), nit=len(history), success=False,
                              message="Maximo de iteraciones o degeneracion", history=history)


def bisection_root(g: Callable[[float], float], a: float, b: float,
                   tol: float = 1e-8, max_iter: int = 100) -> OptimizationResult:
    """Biseccion para buscar una raiz de g en [a,b]."""
    fa, fb = g(a), g(b)
    if fa == 0:
        return OptimizationResult(a, 0.0, 0, True)
    if fb == 0:
        return OptimizationResult(b, 0.0, 0, True)
    if fa * fb > 0:
        raise ValueError("g(a) y g(b) deben tener signos opuestos")
    history = []
    for k in range(max_iter):
        c = 0.5 * (a + b)
        fc = g(c)
        history.append((a, c, b, fc))
        if abs(fc) < tol or 0.5 * (b - a) < tol:
            return OptimizationResult(x=c, fun=float(fc), nit=k+1, success=True,
                                      message="Biseccion finalizada", history=history)
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    c = 0.5 * (a + b)
    return OptimizationResult(x=c, fun=float(g(c)), nit=max_iter, success=False,
                              message="Maximo de iteraciones", history=history)


def newton_1d(df: Callable[[float], float], d2f: Callable[[float], float], x0: float,
              f: Callable[[float], float] | None = None,
              tol: float = 1e-10, max_iter: int = 100) -> OptimizationResult:
    """Newton unidimensional aplicado a df(x)=0 para optimizacion."""
    x = float(x0)
    history = []
    for k in range(max_iter):
        g = float(df(x))
        h = float(d2f(x))
        history.append((x, g, h))
        if abs(g) < tol:
            fun = float(f(x)) if f is not None else float(g)
            return OptimizationResult(x=x, fun=fun, nit=k, success=True,
                                      message="Newton 1D convergio", history=history)
        if abs(h) < 1e-15:
            return OptimizationResult(x=x, fun=float(f(x)) if f else float(g), nit=k,
                                      success=False, message="Segunda derivada casi nula",
                                      history=history)
        step = g / h
        x_new = x - step
        if abs(step) < tol:
            fun = float(f(x_new)) if f is not None else float(df(x_new))
            return OptimizationResult(x=x_new, fun=fun, nit=k+1, success=True,
                                      message="Newton 1D convergio por paso", history=history)
        x = x_new
    fun = float(f(x)) if f is not None else float(df(x))
    return OptimizationResult(x=x, fun=fun, nit=max_iter, success=False,
                              message="Maximo de iteraciones", history=history)
