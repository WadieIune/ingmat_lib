from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math
import numpy as np


@dataclass
class RootResult:
    root: float
    iterations: int
    history: np.ndarray
    acoc: np.ndarray


def acoc(xs) -> np.ndarray:
    xs = np.asarray(xs, dtype=float)
    if xs.size < 4:
        return np.array([np.nan])
    d = np.abs(np.diff(xs))
    return np.log(d[2:]/d[1:-1]) / np.log(d[1:-1]/d[:-2])


def _result(hist, it):
    hist = np.asarray(hist, dtype=float)
    return RootResult(root=float(hist[-1]), iterations=it, history=hist, acoc=acoc(hist))


def bisection(f: Callable[[float], float], a: float, b: float, tol=1e-10, maxiter=100) -> RootResult:
    fa, fb = f(a), f(b)
    if fa*fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    hist = []
    for it in range(1, maxiter+1):
        c = (a+b)/2
        fc = f(c)
        hist.append(c)
        if abs(fc) < tol or abs(b-a)/2 < tol:
            return _result(hist, it)
        if fa*fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return _result(hist, maxiter)


def newton(f, df, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        dfx = df(x)
        if abs(dfx) < np.finfo(float).eps:
            raise ZeroDivisionError("derivative too small")
        xnew = x - f(x)/dfx
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def secant(f, x0: float, x1: float, tol=1e-10, maxiter=50) -> RootResult:
    hist = [float(x0), float(x1)]
    for it in range(1, maxiter+1):
        f0, f1 = f(x0), f(x1)
        den = f1 - f0
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        x2 = x1 - f1*(x1-x0)/den
        hist.append(x2)
        if abs(x2-x1) < tol or abs(f(x2)) < tol:
            return _result(hist, it)
        x0, x1 = x1, x2
    return _result(hist, maxiter)


def steffensen(f, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx = f(x)
        den = f(x + fx) - fx
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = x - fx*fx/den
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def halley(f, df, d2f, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx, d2fx = f(x), df(x), d2f(x)
        L = fx*d2fx/(dfx*dfx)
        xnew = x - (fx/dfx)*(1 + L/(2-L))
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def chebyshev(f, df, d2f, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx, d2fx = f(x), df(x), d2f(x)
        L = fx*d2fx/(dfx*dfx)
        xnew = x - (fx/dfx)*(1 + L/2)
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def king(f, df, x0: float, beta=0.0, tol=1e-10, maxiter=50) -> RootResult:
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx = f(x), df(x)
        y = x - fx/dfx
        fy = f(y)
        den = fx + (beta-2)*fy
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = y - ((fx + beta*fy)/den)*fy/dfx
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def trapezoid_method(f, df, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    """Quadrature-based trapezoid method."""
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx = f(x), df(x)
        y = x - fx/dfx
        den = df(y) + dfx
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = x - 2*fx/den
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def midpoint_method(f, df, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    """Quadrature-based midpoint method."""
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx = f(x), df(x)
        y = x - fx/dfx
        den = df((x+y)/2)
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = x - fx/den
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def simpson_method(f, df, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    """Quadrature-based Simpson method."""
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx = f(x), df(x)
        y = x - fx/dfx
        den = dfx + 4*df((x+y)/2) + df(y)
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = x - 6*fx/den
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def traub(f, df, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    """Traub/Potra-Ptak method with frozen derivative."""
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx = f(x), df(x)
        y = x - fx/dfx
        xnew = y - f(y)/dfx
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def jarratt(f, df, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    """Jarratt scalar method."""
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx = f(x), df(x)
        y = x - (2/3)*fx/dfx
        dfy = df(y)
        den = 3*dfy - dfx
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = x - 0.5*((3*dfy + dfx)/den)*(fx/dfx)
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)


def super_halley(f, df, d2f, x0: float, tol=1e-10, maxiter=50) -> RootResult:
    """Super-Halley method."""
    x = float(x0)
    hist = [x]
    for it in range(1, maxiter+1):
        fx, dfx, d2fx = f(x), df(x), d2f(x)
        L = fx*d2fx/(dfx*dfx)
        den = 2*(L-1)
        if abs(den) < np.finfo(float).eps:
            raise ZeroDivisionError("denominator too small")
        xnew = x - (fx/dfx)*((L-2)/den)
        hist.append(xnew)
        if abs(xnew-x) < tol or abs(f(xnew)) < tol:
            return _result(hist, it)
        x = xnew
    return _result(hist, maxiter)
