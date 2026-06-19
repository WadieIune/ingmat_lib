from __future__ import annotations

from typing import Callable, Tuple
import math
import numpy as np


def trapezoidal(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int) -> float:
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return float((b-a)/n * (0.5*y[0] + y[1:-1].sum() + 0.5*y[-1]))


def simpson(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int) -> float:
    if n % 2 != 0:
        raise ValueError("Simpson requires even n")
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b-a)/n
    return float(h/3 * (y[0] + y[-1] + 4*y[1:-1:2].sum() + 2*y[2:-1:2].sum()))


def midpoint(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int) -> float:
    h = (b-a)/n
    x = a + h*(np.arange(n) + 0.5)
    return float(h * f(x).sum())


def gauss_legendre(n: int, a: float = -1.0, b: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    if n < 1:
        raise ValueError("n must be >= 1")
    k = np.arange(1, n, dtype=float)
    beta = k / np.sqrt(4*k*k - 1)
    T = np.diag(beta, 1) + np.diag(beta, -1)
    vals, vecs = np.linalg.eigh(T)
    idx = np.argsort(vals)
    xi = vals[idx]
    vecs = vecs[:, idx]
    wi = 2 * vecs[0, :]**2
    x = (b-a)/2 * xi + (a+b)/2
    w = (b-a)/2 * wi
    return x, w


def integrate_gauss_legendre(f, a: float, b: float, n: int) -> float:
    x, w = gauss_legendre(n, a, b)
    return float(np.sum(w * f(x)))


def gauss_chebyshev(n: int) -> Tuple[np.ndarray, np.ndarray]:
    k = np.arange(1, n + 1, dtype=float)
    x = np.cos((2*k - 1) * math.pi / (2*n))
    w = np.full(n, math.pi/n)
    return x, w


def integrate_gauss_chebyshev(f, n: int) -> float:
    x, w = gauss_chebyshev(n)
    return float(np.sum(w * f(x)))


def gauss_laguerre(n: int) -> Tuple[np.ndarray, np.ndarray]:
    alpha = 2*np.arange(1, n+1, dtype=float) - 1
    beta = np.arange(1, n, dtype=float)
    T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    vals, vecs = np.linalg.eigh(T)
    idx = np.argsort(vals)
    x = vals[idx]
    vecs = vecs[:, idx]
    w = vecs[0, :]**2
    return x, w


def integrate_gauss_laguerre(f, n: int) -> float:
    x, w = gauss_laguerre(n)
    return float(np.sum(w * f(x)))


def gauss_hermite(n: int) -> Tuple[np.ndarray, np.ndarray]:
    beta = np.sqrt(np.arange(1, n, dtype=float)/2)
    T = np.diag(beta, 1) + np.diag(beta, -1)
    vals, vecs = np.linalg.eigh(T)
    idx = np.argsort(vals)
    x = vals[idx]
    vecs = vecs[:, idx]
    w = math.sqrt(math.pi) * vecs[0, :]**2
    return x, w


def integrate_gauss_hermite(f, n: int) -> float:
    x, w = gauss_hermite(n)
    return float(np.sum(w * f(x)))
