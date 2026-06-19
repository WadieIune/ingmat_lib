from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class IterativeLinearResult:
    x: np.ndarray
    iterations: int
    increment: float
    history: np.ndarray
    residuals: np.ndarray


def spectral_radius(A) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(A, dtype=float)))))


def is_strictly_diagonally_dominant(A) -> bool:
    A = np.asarray(A, dtype=float)
    return bool(np.all(np.abs(np.diag(A)) > np.sum(np.abs(A), axis=1) - np.abs(np.diag(A))))


def _result(x, it, inc, hist, res):
    return IterativeLinearResult(x=x, iterations=it, increment=inc, history=np.vstack(hist), residuals=np.asarray(res))


def jacobi(A, b, x0, tol=1e-8, maxiter=100) -> IterativeLinearResult:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    x = np.asarray(x0, dtype=float).reshape(-1)
    D = np.diag(A)
    if np.any(np.abs(D) < np.finfo(float).eps):
        raise ValueError("zero diagonal entry")
    R = A - np.diagflat(D)
    hist: List[np.ndarray] = [x.copy()]
    res = [np.linalg.norm(b - A@x, ord=np.inf)]
    inc = np.inf
    it = 0
    while it < maxiter and inc > tol:
        xnew = (b - R@x)/D
        inc = np.linalg.norm(xnew-x, ord=np.inf)/max(np.linalg.norm(xnew, ord=np.inf), np.finfo(float).eps)
        x = xnew
        it += 1
        hist.append(x.copy())
        res.append(np.linalg.norm(b - A@x, ord=np.inf))
    return _result(x, it, inc, hist, res)


def gauss_seidel(A, b, x0, tol=1e-8, maxiter=100) -> IterativeLinearResult:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    x = np.asarray(x0, dtype=float).reshape(-1)
    L = np.tril(A)
    U = np.triu(A, 1)
    hist = [x.copy()]
    res = [np.linalg.norm(b - A@x, ord=np.inf)]
    inc = np.inf
    it = 0
    while it < maxiter and inc > tol:
        xnew = np.linalg.solve(L, b - U@x)
        inc = np.linalg.norm(xnew-x, ord=np.inf)/max(np.linalg.norm(xnew, ord=np.inf), np.finfo(float).eps)
        x = xnew
        it += 1
        hist.append(x.copy())
        res.append(np.linalg.norm(b - A@x, ord=np.inf))
    return _result(x, it, inc, hist, res)


def jsor(omega, A, b, x0, tol=1e-8, maxiter=100) -> IterativeLinearResult:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    x = np.asarray(x0, dtype=float).reshape(-1)
    Dinv = np.diag(1/np.diag(A))
    hist = [x.copy()]
    res = [np.linalg.norm(b - A@x, ord=np.inf)]
    inc = np.inf
    it = 0
    while it < maxiter and inc > tol:
        xnew = x + omega*(Dinv@(b-A@x))
        inc = np.linalg.norm(xnew-x, ord=np.inf)/max(np.linalg.norm(xnew, ord=np.inf), np.finfo(float).eps)
        x = xnew
        it += 1
        hist.append(x.copy())
        res.append(np.linalg.norm(b - A@x, ord=np.inf))
    return _result(x, it, inc, hist, res)


def sor(omega, A, b, x0, tol=1e-8, maxiter=100) -> IterativeLinearResult:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    x = np.asarray(x0, dtype=float).reshape(-1)
    D = np.diagflat(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    M = D + omega*L
    N = (1-omega)*D - omega*U
    hist = [x.copy()]
    res = [np.linalg.norm(b - A@x, ord=np.inf)]
    inc = np.inf
    it = 0
    while it < maxiter and inc > tol:
        xnew = np.linalg.solve(M, N@x + omega*b)
        inc = np.linalg.norm(xnew-x, ord=np.inf)/max(np.linalg.norm(xnew, ord=np.inf), np.finfo(float).eps)
        x = xnew
        it += 1
        hist.append(x.copy())
        res.append(np.linalg.norm(b - A@x, ord=np.inf))
    return _result(x, it, inc, hist, res)
