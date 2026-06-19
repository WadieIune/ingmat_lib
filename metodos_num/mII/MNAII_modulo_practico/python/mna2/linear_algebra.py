from __future__ import annotations
from dataclasses import dataclass
import numpy as np

Array = np.ndarray

@dataclass
class IterativeResult:
    x: Array
    iterations: int
    increment: float
    residual: float
    converged: bool
    history: list[float]


def _vec(v) -> Array:
    return np.asarray(v, dtype=float).reshape(-1)


def crout_tridiagonal(a, b, c, d) -> Array:
    """Solve a tridiagonal system using Crout/Thomas factorization.

    Parameters
    ----------
    a : array_like, length n
        Main diagonal.
    b : array_like, length n-1
        Upper diagonal.
    c : array_like, length n-1
        Lower diagonal.
    d : array_like, length n
        Right-hand side.
    """
    a = _vec(a); b = _vec(b); c = _vec(c); d = _vec(d)
    n = a.size
    if n == 0:
        raise ValueError("empty system")
    if n == 1:
        if abs(a[0]) < np.finfo(float).eps:
            raise ZeroDivisionError("zero pivot")
        return d / a
    if b.size != n - 1 or c.size != n - 1 or d.size != n:
        raise ValueError("incompatible diagonal dimensions")
    ell = np.empty(n, dtype=float)
    u = np.empty(n - 1, dtype=float)
    z = np.empty(n, dtype=float)
    ell[0] = a[0]
    if abs(ell[0]) < np.finfo(float).eps:
        raise ZeroDivisionError("zero pivot")
    u[0] = b[0] / ell[0]
    for i in range(1, n - 1):
        ell[i] = a[i] - c[i - 1] * u[i - 1]
        if abs(ell[i]) < np.finfo(float).eps:
            raise ZeroDivisionError("zero pivot")
        u[i] = b[i] / ell[i]
    ell[-1] = a[-1] - c[-1] * u[-1]
    if abs(ell[-1]) < np.finfo(float).eps:
        raise ZeroDivisionError("zero pivot")
    z[0] = d[0] / ell[0]
    for i in range(1, n):
        z[i] = (d[i] - c[i - 1] * z[i - 1]) / ell[i]
    x = np.empty(n, dtype=float)
    x[-1] = z[-1]
    for i in range(n - 2, -1, -1):
        x[i] = z[i] - u[i] * x[i + 1]
    return x


def spectral_radius(A) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, dtype=float)))))


def jacobi(A, b, x0=None, tol=1e-10, max_iter=10_000) -> IterativeResult:
    A = np.asarray(A, dtype=float); b = _vec(b)
    n = b.size
    x = np.zeros(n) if x0 is None else _vec(x0).copy()
    D = np.diag(A)
    if np.any(np.abs(D) < np.finfo(float).eps):
        raise ZeroDivisionError("zero diagonal entry")
    R = A - np.diag(D)
    history: list[float] = []
    inc = float("inf")
    for k in range(1, max_iter + 1):
        xn = (b - R @ x) / D
        inc = float(np.linalg.norm(xn - x, np.inf) / max(1.0, np.linalg.norm(xn, np.inf)))
        history.append(inc)
        x = xn
        if inc <= tol:
            break
    residual = float(np.linalg.norm(b - A @ x, np.inf))
    return IterativeResult(x, k, inc, residual, inc <= tol, history)


def gauss_seidel(A, b, x0=None, tol=1e-10, max_iter=10_000) -> IterativeResult:
    A = np.asarray(A, dtype=float); b = _vec(b)
    n = b.size
    x = np.zeros(n) if x0 is None else _vec(x0).copy()
    history: list[float] = []
    inc = float("inf")
    for k in range(1, max_iter + 1):
        xold = x.copy()
        for i in range(n):
            if abs(A[i, i]) < np.finfo(float).eps:
                raise ZeroDivisionError("zero diagonal entry")
            s1 = A[i, :i] @ x[:i]
            s2 = A[i, i + 1:] @ xold[i + 1:]
            x[i] = (b[i] - s1 - s2) / A[i, i]
        inc = float(np.linalg.norm(x - xold, np.inf) / max(1.0, np.linalg.norm(x, np.inf)))
        history.append(inc)
        if inc <= tol:
            break
    residual = float(np.linalg.norm(b - A @ x, np.inf))
    return IterativeResult(x, k, inc, residual, inc <= tol, history)


def sor(A, b, omega, x0=None, tol=1e-10, max_iter=10_000) -> IterativeResult:
    if not (0.0 < omega < 2.0):
        raise ValueError("omega must be in (0, 2)")
    A = np.asarray(A, dtype=float); b = _vec(b)
    n = b.size
    x = np.zeros(n) if x0 is None else _vec(x0).copy()
    history: list[float] = []
    inc = float("inf")
    for k in range(1, max_iter + 1):
        xold = x.copy()
        for i in range(n):
            if abs(A[i, i]) < np.finfo(float).eps:
                raise ZeroDivisionError("zero diagonal entry")
            sigma = A[i, :i] @ x[:i] + A[i, i + 1:] @ xold[i + 1:]
            x[i] = (1 - omega) * xold[i] + omega * (b[i] - sigma) / A[i, i]
        inc = float(np.linalg.norm(x - xold, np.inf) / max(1.0, np.linalg.norm(x, np.inf)))
        history.append(inc)
        if inc <= tol:
            break
    residual = float(np.linalg.norm(b - A @ x, np.inf))
    return IterativeResult(x, k, inc, residual, inc <= tol, history)
