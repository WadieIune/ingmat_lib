from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .linear_algebra import IterativeResult

@dataclass
class PoissonIterativeResult:
    U: np.ndarray
    x: np.ndarray
    y: np.ndarray
    iterations: int
    increment: float
    converged: bool
    history: list[float]


def poisson_5point_dense(f, bottom, top, left, right, a, b, c, d, nx, ny):
    """Dense five-point solve for Delta u=f on a rectangle with Dirichlet BCs."""
    h = (b - a) / nx; k = (d - c) / ny
    x = np.linspace(a, b, nx + 1); y = np.linspace(c, d, ny + 1)
    mx, my = nx - 1, ny - 1
    N = mx * my
    A = np.zeros((N, N), dtype=float); rhs = np.zeros(N, dtype=float)
    def idx(i, j):
        return i * mx + j
    for i in range(my):
        yi = y[i + 1]
        for j in range(mx):
            xi = x[j + 1]
            row = idx(i, j)
            A[row, row] = 2/(h*h) + 2/(k*k)
            rhs[row] = -f(xi, yi)
            if j > 0:
                A[row, idx(i, j-1)] = -1/(h*h)
            else:
                rhs[row] += left(yi)/(h*h)
            if j < mx - 1:
                A[row, idx(i, j+1)] = -1/(h*h)
            else:
                rhs[row] += right(yi)/(h*h)
            if i > 0:
                A[row, idx(i-1, j)] = -1/(k*k)
            else:
                rhs[row] += bottom(xi)/(k*k)
            if i < my - 1:
                A[row, idx(i+1, j)] = -1/(k*k)
            else:
                rhs[row] += top(xi)/(k*k)
    sol = np.linalg.solve(A, rhs)
    U = np.zeros((ny + 1, nx + 1), dtype=float)
    U[0, :] = bottom(x); U[-1, :] = top(x)
    U[:, 0] = np.asarray(left(y), dtype=float); U[:, -1] = np.asarray(right(y), dtype=float)
    for i in range(my):
        for j in range(mx):
            U[i + 1, j + 1] = sol[idx(i, j)]
    return U, x, y, A, rhs


def poisson_iterative(f, bottom, top, left, right, a, b, c, d, nx, ny, method="gauss-seidel", omega=1.0, tol=1e-10, max_iter=10_000):
    """Iterative solver for Delta u=f with Dirichlet boundary conditions."""
    h = (b - a) / nx; k = (d - c) / ny
    x = np.linspace(a, b, nx + 1); y = np.linspace(c, d, ny + 1)
    U = np.zeros((ny + 1, nx + 1), dtype=float)
    U[0, :] = bottom(x); U[-1, :] = top(x)
    U[:, 0] = np.asarray(left(y), dtype=float); U[:, -1] = np.asarray(right(y), dtype=float)
    lam = h / k
    p = 1.0 / (2.0 * (1.0 + lam*lam))
    q = lam*lam * p
    rcoef = -h*h * p
    method_l = method.lower().replace("_", "-")
    history: list[float] = []
    inc = float("inf")
    for it in range(1, max_iter + 1):
        Uold = U.copy()
        if method_l == "jacobi":
            V = U.copy()
            for i in range(1, ny):
                for j in range(1, nx):
                    V[i, j] = q*(U[i + 1, j] + U[i - 1, j]) + p*(U[i, j + 1] + U[i, j - 1]) + rcoef*f(x[j], y[i])
            U = V
        else:
            for i in range(1, ny):
                for j in range(1, nx):
                    val = q*(U[i + 1, j] + U[i - 1, j]) + p*(U[i, j + 1] + U[i, j - 1]) + rcoef*f(x[j], y[i])
                    if method_l == "sor":
                        U[i, j] = (1 - omega)*U[i, j] + omega*val
                    else:
                        U[i, j] = val
        inc = float(np.max(np.abs(U - Uold)))
        history.append(inc)
        if inc <= tol:
            break
    return PoissonIterativeResult(U, x, y, it, inc, inc <= tol, history)
