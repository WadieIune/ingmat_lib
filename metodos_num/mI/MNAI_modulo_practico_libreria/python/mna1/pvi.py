from __future__ import annotations

from typing import Callable, Optional, Tuple
import numpy as np

Array = np.ndarray


def _as_vec(y) -> Array:
    return np.asarray(y, dtype=float).reshape(-1)


def euler_explicit(f: Callable[[float, Array], Array], a: float, b: float, y0, n: int) -> Tuple[Array, Array]:
    h = (b-a)/n
    t = np.linspace(a, b, n+1)
    y0 = _as_vec(y0)
    y = np.zeros((n+1, y0.size), dtype=float)
    y[0] = y0
    for k in range(n):
        y[k+1] = y[k] + h * _as_vec(f(t[k], y[k]))
    return t, y.squeeze()


def heun(f: Callable[[float, Array], Array], a: float, b: float, y0, n: int) -> Tuple[Array, Array]:
    h = (b-a)/n
    t = np.linspace(a, b, n+1)
    y0 = _as_vec(y0)
    y = np.zeros((n+1, y0.size), dtype=float)
    y[0] = y0
    for k in range(n):
        k1 = _as_vec(f(t[k], y[k]))
        k2 = _as_vec(f(t[k+1], y[k] + h*k1))
        y[k+1] = y[k] + h*(k1+k2)/2
    return t, y.squeeze()


def rk4(f: Callable[[float, Array], Array], a: float, b: float, y0, n: int) -> Tuple[Array, Array]:
    h = (b-a)/n
    t = np.linspace(a, b, n+1)
    y0 = _as_vec(y0)
    y = np.zeros((n+1, y0.size), dtype=float)
    y[0] = y0
    for k in range(n):
        k1 = _as_vec(f(t[k], y[k]))
        k2 = _as_vec(f(t[k]+h/2, y[k]+h*k1/2))
        k3 = _as_vec(f(t[k]+h/2, y[k]+h*k2/2))
        k4 = _as_vec(f(t[k]+h, y[k]+h*k3))
        y[k+1] = y[k] + h*(k1+2*k2+2*k3+k4)/6
    return t, y.squeeze()


def _num_jac(F, x: Array) -> Array:
    x = _as_vec(x)
    fx = _as_vec(F(x))
    J = np.zeros((fx.size, x.size), dtype=float)
    step = np.sqrt(np.finfo(float).eps)*(1+np.linalg.norm(x, ord=np.inf))
    for j in range(x.size):
        xp = x.copy(); xp[j] += step
        J[:, j] = (_as_vec(F(xp)) - fx) / step
    return J


def implicit_euler(f, a: float, b: float, y0, n: int, dfdy: Optional[Callable[[float, Array], Array]] = None,
                   tol: float = 1e-10, maxiter: int = 20) -> Tuple[Array, Array]:
    h = (b-a)/n
    t = np.linspace(a, b, n+1)
    y0 = _as_vec(y0)
    y = np.zeros((n+1, y0.size), dtype=float)
    y[0] = y0
    I = np.eye(y0.size)
    for k in range(n):
        yp = y[k].copy()
        def G(z):
            return z - y[k] - h*_as_vec(f(t[k+1], z))
        for _ in range(maxiter):
            g = G(yp)
            J = I - h*np.asarray(dfdy(t[k+1], yp), dtype=float) if dfdy else _num_jac(G, yp)
            delta = np.linalg.solve(J, g)
            yp = yp - delta
            if np.linalg.norm(delta, ord=np.inf) < tol or np.linalg.norm(g, ord=np.inf) < tol:
                break
        y[k+1] = yp
    return t, y.squeeze()


def adams_bashforth(f, a: float, b: float, y0, n: int, steps: int = 4) -> Tuple[Array, Array]:
    if steps not in (2, 3, 4):
        raise ValueError("steps must be 2, 3 or 4")
    h = (b-a)/n
    t = np.linspace(a, b, n+1)
    y0 = _as_vec(y0)
    y = np.zeros((n+1, y0.size), dtype=float)
    y[0] = y0
    # RK4 start
    for k in range(steps-1):
        tk = t[k]
        k1 = _as_vec(f(tk, y[k]))
        k2 = _as_vec(f(tk+h/2, y[k]+h*k1/2))
        k3 = _as_vec(f(tk+h/2, y[k]+h*k2/2))
        k4 = _as_vec(f(tk+h, y[k]+h*k3))
        y[k+1] = y[k] + h*(k1+2*k2+2*k3+k4)/6
    for k in range(steps-1, n):
        fk = _as_vec(f(t[k], y[k]))
        if steps == 2:
            f1 = _as_vec(f(t[k-1], y[k-1]))
            y[k+1] = y[k] + h/2*(3*fk - f1)
        elif steps == 3:
            f1 = _as_vec(f(t[k-1], y[k-1])); f2 = _as_vec(f(t[k-2], y[k-2]))
            y[k+1] = y[k] + h/12*(23*fk - 16*f1 + 5*f2)
        else:
            f1 = _as_vec(f(t[k-1], y[k-1])); f2 = _as_vec(f(t[k-2], y[k-2])); f3 = _as_vec(f(t[k-3], y[k-3]))
            y[k+1] = y[k] + h/24*(55*fk - 59*f1 + 37*f2 - 9*f3)
    return t, y.squeeze()


def abm_predictor_corrector(f, a: float, b: float, y0, n: int, order: int = 4) -> Tuple[Array, Array]:
    if order not in (2, 4):
        raise ValueError("order must be 2 or 4")
    h = (b-a)/n
    t = np.linspace(a, b, n+1)
    y0 = _as_vec(y0)
    y = np.zeros((n+1, y0.size), dtype=float)
    y[0] = y0
    for k in range(order-1):
        tk = t[k]
        k1 = _as_vec(f(tk, y[k])); k2 = _as_vec(f(tk+h/2, y[k]+h*k1/2))
        k3 = _as_vec(f(tk+h/2, y[k]+h*k2/2)); k4 = _as_vec(f(tk+h, y[k]+h*k3))
        y[k+1] = y[k] + h*(k1+2*k2+2*k3+k4)/6
    for k in range(order-1, n):
        fk = _as_vec(f(t[k], y[k]))
        if order == 2:
            f1 = _as_vec(f(t[k-1], y[k-1]))
            yp = y[k] + h/2*(3*fk - f1)
            y[k+1] = y[k] + h/2*(_as_vec(f(t[k+1], yp)) + fk)
        else:
            f1 = _as_vec(f(t[k-1], y[k-1])); f2 = _as_vec(f(t[k-2], y[k-2])); f3 = _as_vec(f(t[k-3], y[k-3]))
            yp = y[k] + h/24*(55*fk - 59*f1 + 37*f2 - 9*f3)
            y[k+1] = y[k] + h/24*(f2 - 5*f1 + 19*fk + 9*_as_vec(f(t[k+1], yp)))
    return t, y.squeeze()
