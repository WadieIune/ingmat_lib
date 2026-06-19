from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

Array = np.ndarray


def _as_float_1d(a) -> Array:
    return np.asarray(a, dtype=float).reshape(-1)


def divided_differences(x: Array, y: Array) -> Tuple[Array, Array]:
    """Newton divided differences.

    Returns coefficients and the complete triangular table.
    """
    x = _as_float_1d(x)
    y = _as_float_1d(y)
    if x.size != y.size:
        raise ValueError("x and y must have the same length")
    if np.unique(x).size != x.size:
        raise ValueError("Newton interpolation requires distinct nodes")
    n = x.size
    table = np.zeros((n, n), dtype=float)
    table[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            table[i, j] = (table[i + 1, j - 1] - table[i, j - 1]) / (x[i + j] - x[i])
    return table[0, :].copy(), table


def newton_eval(coef: Array, nodes: Array, xq) -> Array:
    """Evaluate a Newton interpolating polynomial."""
    coef = _as_float_1d(coef)
    nodes = _as_float_1d(nodes)
    xq_arr = np.asarray(xq, dtype=float)
    yq = np.zeros_like(xq_arr, dtype=float) + coef[-1]
    for k in range(coef.size - 2, -1, -1):
        yq = coef[k] + (xq_arr - nodes[k]) * yq
    return yq


def lagrange_eval(x: Array, y: Array, xq) -> Array:
    """Evaluate the Lagrange interpolating polynomial."""
    x = _as_float_1d(x)
    y = _as_float_1d(y)
    xq_arr = np.asarray(xq, dtype=float)
    if x.size != y.size:
        raise ValueError("x and y must have the same length")
    yq = np.zeros_like(xq_arr, dtype=float)
    for i in range(x.size):
        Li = np.ones_like(xq_arr, dtype=float)
        for j in range(x.size):
            if i != j:
                Li *= (xq_arr - x[j]) / (x[i] - x[j])
        yq += y[i] * Li
    return yq


def hermite_eval(x: Array, y: Array, dy: Array, xq) -> Tuple[Array, Array, Array, Array]:
    """Hermite interpolation in Newton form.

    Returns yq, repeated nodes z, coefficients c and divided-difference table Q.
    """
    x = _as_float_1d(x)
    y = _as_float_1d(y)
    dy = _as_float_1d(dy)
    if not (x.size == y.size == dy.size):
        raise ValueError("x, y and dy must have the same length")
    n = x.size
    m = 2 * n
    z = np.zeros(m, dtype=float)
    Q = np.zeros((m, m), dtype=float)
    for i in range(n):
        z[2*i] = x[i]
        z[2*i + 1] = x[i]
        Q[2*i, 0] = y[i]
        Q[2*i + 1, 0] = y[i]
        Q[2*i + 1, 1] = dy[i]
        if i == 0:
            Q[2*i, 1] = dy[i]
        else:
            Q[2*i, 1] = (Q[2*i, 0] - Q[2*i - 1, 0]) / (z[2*i] - z[2*i - 1])
    for j in range(2, m):
        for i in range(j, m):
            Q[i, j] = (Q[i, j-1] - Q[i-1, j-1]) / (z[i] - z[i-j])
    c = np.diag(Q).copy()
    yq = newton_eval(c, z, xq)
    return yq, z, c, Q


@dataclass
class CubicSpline1D:
    """Piecewise cubic spline S_i(x)=a_i+b_i dx+c_i dx^2+d_i dx^3."""

    x: Array
    a: Array
    b: Array
    c: Array
    d: Array
    kind: str = "natural"

    def __call__(self, xq) -> Array:
        xq_arr = np.asarray(xq, dtype=float)
        out = np.empty_like(xq_arr, dtype=float)
        flat = out.reshape(-1)
        qflat = xq_arr.reshape(-1)
        for idx, val in enumerate(qflat):
            i = np.searchsorted(self.x, val, side="right") - 1
            i = min(max(i, 0), self.x.size - 2)
            dx = val - self.x[i]
            flat[idx] = self.a[i] + self.b[i]*dx + self.c[i]*dx**2 + self.d[i]*dx**3
        return out


def natural_cubic_spline(x: Array, y: Array) -> CubicSpline1D:
    x = _as_float_1d(x)
    y = _as_float_1d(y)
    if x.size != y.size or x.size < 2:
        raise ValueError("x and y must have the same length >= 2")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    n = x.size - 1
    h = np.diff(x)
    A = np.zeros((n + 1, n + 1), dtype=float)
    rhs = np.zeros(n + 1, dtype=float)
    A[0, 0] = A[-1, -1] = 1.0
    for i in range(1, n):
        A[i, i-1] = h[i-1]
        A[i, i] = 2 * (h[i-1] + h[i])
        A[i, i+1] = h[i]
        rhs[i] = 3 * ((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
    cfull = np.linalg.solve(A, rhs)
    a = y[:-1].copy()
    b = np.empty(n, dtype=float)
    d = np.empty(n, dtype=float)
    for i in range(n):
        b[i] = (y[i+1]-y[i])/h[i] - h[i]*(2*cfull[i]+cfull[i+1])/3
        d[i] = (cfull[i+1]-cfull[i])/(3*h[i])
    return CubicSpline1D(x=x, a=a, b=b, c=cfull[:-1], d=d, kind="natural")


def clamped_cubic_spline(x: Array, y: Array, dy0: float, dyn: float) -> CubicSpline1D:
    x = _as_float_1d(x)
    y = _as_float_1d(y)
    if x.size != y.size or x.size < 2:
        raise ValueError("x and y must have the same length >= 2")
    if np.any(np.diff(x) <= 0):
        raise ValueError("x must be strictly increasing")
    n = x.size - 1
    h = np.diff(x)
    A = np.zeros((n + 1, n + 1), dtype=float)
    rhs = np.zeros(n + 1, dtype=float)
    A[0, 0] = 2*h[0]
    A[0, 1] = h[0]
    rhs[0] = 3*((y[1]-y[0])/h[0] - dy0)
    A[-1, -2] = h[-1]
    A[-1, -1] = 2*h[-1]
    rhs[-1] = 3*(dyn - (y[-1]-y[-2])/h[-1])
    for i in range(1, n):
        A[i, i-1] = h[i-1]
        A[i, i] = 2*(h[i-1] + h[i])
        A[i, i+1] = h[i]
        rhs[i] = 3*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
    cfull = np.linalg.solve(A, rhs)
    a = y[:-1].copy()
    b = np.empty(n, dtype=float)
    d = np.empty(n, dtype=float)
    for i in range(n):
        b[i] = (y[i+1]-y[i])/h[i] - h[i]*(2*cfull[i]+cfull[i+1])/3
        d[i] = (cfull[i+1]-cfull[i])/(3*h[i])
    return CubicSpline1D(x=x, a=a, b=b, c=cfull[:-1], d=d, kind="clamped")
