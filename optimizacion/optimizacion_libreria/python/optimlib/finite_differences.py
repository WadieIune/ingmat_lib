from __future__ import annotations

from typing import Callable
import numpy as np


def derivative(f: Callable[[float], float], x: float, h: float = 1e-5,
               method: str = "central", order: int = 2) -> float:
    """Aproxima f'(x) mediante diferencias finitas.

    method: 'forward', 'backward' o 'central'.
    order: 1, 2 o 4 segun la formula disponible.
    """
    if h <= 0:
        raise ValueError("h debe ser positivo")
    if method == "forward":
        if order == 1:
            return (f(x + h) - f(x)) / h
        if order == 2:
            return (-3 * f(x) + 4 * f(x + h) - f(x + 2 * h)) / (2 * h)
    if method == "backward":
        if order == 1:
            return (f(x) - f(x - h)) / h
        if order == 2:
            return (3 * f(x) - 4 * f(x - h) + f(x - 2 * h)) / (2 * h)
    if method == "central":
        if order == 2:
            return (f(x + h) - f(x - h)) / (2 * h)
        if order == 4:
            return (-f(x + 2*h) + 8*f(x + h) - 8*f(x - h) + f(x - 2*h)) / (12*h)
    raise ValueError("Formula no soportada para method/order")


def second_derivative(f: Callable[[float], float], x: float, h: float = 1e-4,
                      method: str = "central", order: int = 2) -> float:
    """Aproxima f''(x) mediante diferencias finitas."""
    if h <= 0:
        raise ValueError("h debe ser positivo")
    if method == "central":
        if order == 2:
            return (f(x + h) - 2*f(x) + f(x - h)) / (h*h)
        if order == 4:
            return (-f(x + 2*h) + 16*f(x + h) - 30*f(x) + 16*f(x - h) - f(x - 2*h)) / (12*h*h)
    if method == "forward" and order == 2:
        return (2*f(x) - 5*f(x + h) + 4*f(x + 2*h) - f(x + 3*h)) / (h*h)
    if method == "backward" and order == 2:
        return (2*f(x) - 5*f(x - h) + 4*f(x - 2*h) - f(x - 3*h)) / (h*h)
    raise ValueError("Formula no soportada para method/order")


def gradient(f: Callable[[np.ndarray], float], x, h: float = 1e-6,
             order: int = 2) -> np.ndarray:
    """Gradiente numerico por diferencias centrales."""
    x = np.asarray(x, dtype=float)
    g = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = 1.0
        if order == 2:
            g[i] = (f(x + h*e) - f(x - h*e)) / (2*h)
        elif order == 4:
            g[i] = (-f(x + 2*h*e) + 8*f(x + h*e) - 8*f(x - h*e) + f(x - 2*h*e)) / (12*h)
        else:
            raise ValueError("order debe ser 2 o 4")
    return g


def hessian(f: Callable[[np.ndarray], float], x, h: float = 1e-4) -> np.ndarray:
    """Hessiano numerico por diferencias centrales de segundo orden."""
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n), dtype=float)
    fx = f(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = 1.0
        H[i, i] = (f(x + h*ei) - 2*fx + f(x - h*ei)) / (h*h)
        for j in range(i+1, n):
            ej = np.zeros(n)
            ej[j] = 1.0
            val = (f(x + h*ei + h*ej) - f(x + h*ei - h*ej)
                   - f(x - h*ei + h*ej) + f(x - h*ei - h*ej)) / (4*h*h)
            H[i, j] = H[j, i] = val
    return H


def derivative_from_data(x, y) -> np.ndarray:
    """Derivada aproximada de datos tabulados con pasos no necesariamente uniformes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x e y deben ser vectores del mismo tamano")
    return np.gradient(y, x)
