from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple
import numpy as np

Array = np.ndarray
SystemFunc = Callable[[Array], Tuple[Array, Array]]


@dataclass
class SystemRootResult:
    root: Array
    iterations: int
    history: Array
    acoc: Array


def _as_vec(x) -> Array:
    return np.asarray(x, dtype=float).reshape(-1)


def acoc_system(history: Array) -> Array:
    H = np.asarray(history, dtype=float)
    if H.shape[0] < 4:
        return np.array([np.nan])
    d = np.linalg.norm(np.diff(H, axis=0), axis=1)
    return np.log(d[2:]/d[1:-1]) / np.log(d[1:-1]/d[:-2])


def _result(hist, it):
    H = np.vstack(hist)
    return SystemRootResult(root=H[-1].copy(), iterations=it, history=H, acoc=acoc_system(H))


def newton_system(F: SystemFunc, x0, tol=1e-10, maxiter=50) -> SystemRootResult:
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x)
        Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        step = np.linalg.solve(Jx, Fx)
        xnew = x - step
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def traub_system(F: SystemFunc, x0, tol=1e-10, maxiter=50) -> SystemRootResult:
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        y = x - np.linalg.solve(Jx, Fx)
        Fy, _ = F(y)
        xnew = y - np.linalg.solve(Jx, _as_vec(Fy))
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def golden_ratio_system(F: SystemFunc, x0, sign=1, tol=1e-10, maxiter=50) -> SystemRootResult:
    a = (-1 + sign*np.sqrt(5))/2
    b = (3 + sign*np.sqrt(5))/2
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        y = x - a*np.linalg.solve(Jx, Fx)
        Fy, _ = F(y)
        xnew = x - b*np.linalg.solve(Jx, _as_vec(Fy))
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def trapz_system(F: SystemFunc, x0, tol=1e-10, maxiter=50) -> SystemRootResult:
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        y = x - np.linalg.solve(Jx, Fx)
        _, Jy = F(y)
        xnew = x - 2*np.linalg.solve(Jx + np.asarray(Jy, dtype=float), Fx)
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def midpoint_system(F: SystemFunc, x0, tol=1e-10, maxiter=50) -> SystemRootResult:
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        y = x - np.linalg.solve(Jx, Fx)
        _, Jm = F((x+y)/2)
        xnew = x - np.linalg.solve(np.asarray(Jm, dtype=float), Fx)
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def jarratt_system(F: SystemFunc, x0, tol=1e-10, maxiter=50) -> SystemRootResult:
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        s = np.linalg.solve(Jx, Fx)
        y = x - (2/3)*s
        _, Jy = F(y)
        Jy = np.asarray(Jy, dtype=float)
        xnew = x - 0.5*np.linalg.solve(3*Jy - Jx, (3*Jy + Jx)@s)
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def simpson_system(F: SystemFunc, x0, tol=1e-10, maxiter=50) -> SystemRootResult:
    """Multidimensional Simpson method."""
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        y = x - np.linalg.solve(Jx, Fx)
        _, Jm = F((x+y)/2)
        _, Jy = F(y)
        xnew = x - 6*np.linalg.solve(Jx + 4*np.asarray(Jm, dtype=float) + np.asarray(Jy, dtype=float), Fx)
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def na_system(F: SystemFunc, x0, sign=1, tol=1e-10, maxiter=50) -> SystemRootResult:
    """NA method: Golden Ratio composition with frozen Newton step."""
    a = (-1 + sign*np.sqrt(5))/2
    b = (3 + sign*np.sqrt(5))/2
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        y = x - a*np.linalg.solve(Jx, Fx)
        Fy, _ = F(y)
        z = x - b*np.linalg.solve(Jx, _as_vec(Fy))
        Fz, _ = F(z)
        xnew = z - np.linalg.solve(Jx, _as_vec(Fz))
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def rn_system(F: SystemFunc, x0, a=-0.5, b=1.5, tol=1e-10, maxiter=50) -> SystemRootResult:
    """RN method from the Jarratt composition."""
    x = _as_vec(x0)
    hist = [x.copy()]
    for it in range(1, maxiter+1):
        Fx, Jx = F(x); Fx = _as_vec(Fx); Jx = np.asarray(Jx, dtype=float)
        s = np.linalg.solve(Jx, Fx)
        y = x - (2/3)*s
        _, Jy = F(y); Jy = np.asarray(Jy, dtype=float)
        z = x - 0.5*np.linalg.solve(3*Jy - Jx, (3*Jy + Jx)@s)
        Fz, _ = F(z)
        xnew = z - np.linalg.solve(a*Jx + b*Jy, _as_vec(Fz))
        hist.append(xnew.copy())
        Fnew, _ = F(xnew)
        if np.linalg.norm(xnew-x) < tol or np.linalg.norm(Fnew) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)
