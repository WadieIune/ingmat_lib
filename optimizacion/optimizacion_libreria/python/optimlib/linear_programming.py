from __future__ import annotations

from typing import Optional
import numpy as np
from .utils import OptimizationResult


def simplex(c, A, b, maximize: bool = False, tol: float = 1e-10,
            max_iter: int = 1000) -> OptimizationResult:
    """Simplex por tablas para Ax <= b, x >= 0.

    Si maximize=False resuelve min c^T x transformando a max -c^T x.
    Si maximize=True resuelve max c^T x.
    """
    c = np.asarray(c, dtype=float).reshape(-1)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    if A.ndim != 2 or A.shape[0] != b.size or A.shape[1] != c.size:
        raise ValueError("Dimensiones incompatibles")
    # Garantiza b >= 0 multiplicando filas negativas.
    for i in range(b.size):
        if b[i] < 0:
            A[i, :] *= -1
            b[i] *= -1
    m, n = A.shape
    obj = c.copy() if maximize else -c.copy()
    tableau = np.zeros((m + 1, n + m + 1), dtype=float)
    tableau[:m, :n] = A
    tableau[:m, n:n+m] = np.eye(m)
    tableau[:m, -1] = b
    tableau[-1, :n] = -obj
    basis = list(range(n, n + m))
    history = []
    for it in range(max_iter):
        history.append(tableau.copy())
        entering_candidates = np.where(tableau[-1, :-1] < -tol)[0]
        if entering_candidates.size == 0:
            x_full = np.zeros(n + m)
            x_full[basis] = tableau[:m, -1]
            x = x_full[:n]
            fun = float(np.dot(c, x))
            return OptimizationResult(x=x, fun=fun, nit=it, success=True,
                                      message="Optimo encontrado", history=history,
                                      extra={"tableau": tableau, "basis": basis})
        q = int(entering_candidates[np.argmin(tableau[-1, entering_candidates])])
        col = tableau[:m, q]
        if np.all(col <= tol):
            return OptimizationResult(x=None, fun=float("inf"), nit=it, success=False,
                                      message="Problema no acotado", history=history)
        ratios = np.full(m, np.inf)
        positive = col > tol
        ratios[positive] = tableau[:m, -1][positive] / col[positive]
        p = int(np.argmin(ratios))
        pivot = tableau[p, q]
        tableau[p, :] /= pivot
        for r in range(m + 1):
            if r != p:
                tableau[r, :] -= tableau[r, q] * tableau[p, :]
        basis[p] = q
    return OptimizationResult(x=None, fun=float("nan"), nit=max_iter, success=False,
                              message="Maximo de iteraciones", history=history)


def solve_linprog(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None,
                  maximize: bool = False) -> OptimizationResult:
    """Wrapper de scipy.optimize.linprog con fallback a simplex para <=."""
    c = np.asarray(c, dtype=float)
    cc = -c if maximize else c
    try:
        from scipy.optimize import linprog
        res = linprog(cc, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        x = res.x if res.success else None
        fun = float(np.dot(c, res.x)) if res.success else float("nan")
        return OptimizationResult(x=x, fun=fun, nit=getattr(res, "nit", 0),
                                  success=bool(res.success), message=res.message,
                                  extra={"scipy_result": res})
    except Exception:
        if A_eq is not None or bounds is not None:
            raise
        return simplex(c, A_ub, b_ub, maximize=maximize)
