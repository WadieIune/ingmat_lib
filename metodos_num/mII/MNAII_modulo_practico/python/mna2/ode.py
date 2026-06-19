from __future__ import annotations
import numpy as np


def euler(f, t0: float, y0: float, t_end: float, n: int):
    h = (t_end - t0) / n
    t = np.linspace(t0, t_end, n + 1)
    y = np.empty(n + 1, dtype=float)
    y[0] = y0
    for k in range(n):
        y[k + 1] = y[k] + h * float(f(t[k], y[k]))
    return t, y


def euler_system(f, t0: float, y0, t_end: float, n: int):
    h = (t_end - t0) / n
    t = np.linspace(t0, t_end, n + 1)
    y0 = np.asarray(y0, dtype=float).reshape(-1)
    y = np.empty((n + 1, y0.size), dtype=float)
    y[0] = y0
    for k in range(n):
        y[k + 1] = y[k] + h * np.asarray(f(t[k], y[k]), dtype=float).reshape(-1)
    return t, y


def rk4_system(f, t0: float, y0, t_end: float, n: int):
    """Classical RK4 for vector ODEs y'=f(t,y)."""
    h = (t_end - t0) / n
    t = np.linspace(t0, t_end, n + 1)
    y0 = np.asarray(y0, dtype=float).reshape(-1)
    y = np.empty((n + 1, y0.size), dtype=float)
    y[0] = y0
    for k in range(n):
        tk = t[k]
        yk = y[k]
        k1 = np.asarray(f(tk, yk), dtype=float).reshape(-1)
        k2 = np.asarray(f(tk + h/2, yk + h*k1/2), dtype=float).reshape(-1)
        k3 = np.asarray(f(tk + h/2, yk + h*k2/2), dtype=float).reshape(-1)
        k4 = np.asarray(f(tk + h, yk + h*k3), dtype=float).reshape(-1)
        y[k + 1] = yk + h*(k1 + 2*k2 + 2*k3 + k4)/6
    return t, y


def estimate_order(values, refinement_factor: float = 2.0):
    """Estimate convergence order from approximations with h, h/r, h/r^2..."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size < 3:
        raise ValueError("at least three approximations are required")
    num = np.abs(values[:-2] - values[1:-1])
    den = np.abs(values[1:-1] - values[2:])
    return np.log(num / den) / np.log(refinement_factor)
