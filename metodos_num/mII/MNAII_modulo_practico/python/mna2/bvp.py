from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .ode import rk4_system
from .linear_algebra import crout_tridiagonal

@dataclass
class ShootingResult:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    parameter: float | np.ndarray
    iterations: int = 0
    increment: float = 0.0


def _eval(fun, x):
    y = fun(x)
    return np.asarray(y, dtype=float)


def shooting_linear_dirichlet(p, q, r, a: float, b: float, alpha: float, beta: float, n: int) -> ShootingResult:
    """Linear shooting for y'' = p(x)y' + q(x)y + r(x), y(a)=alpha, y(b)=beta."""
    def f1(x, u):
        return np.array([u[1], p(x)*u[1] + q(x)*u[0] + r(x)], dtype=float)
    def f2(x, u):
        return np.array([u[1], p(x)*u[1] + q(x)*u[0]], dtype=float)
    x, Y1 = rk4_system(f1, a, [alpha, 0.0], b, n)
    _, Y2 = rk4_system(f2, a, [0.0, 1.0], b, n)
    if abs(Y2[-1, 0]) < np.finfo(float).eps:
        raise ZeroDivisionError("auxiliary solution y2(b) is too close to zero")
    C = (beta - Y1[-1, 0]) / Y2[-1, 0]
    y = Y1[:, 0] + C * Y2[:, 0]
    z = Y1[:, 1] + C * Y2[:, 1]
    return ShootingResult(x, y, z, C)


def shooting_linear_robin(p, q, r, a: float, b: float, left, right, n: int) -> ShootingResult:
    """Linear shooting with boundary A*y+B*y'=C at both endpoints."""
    A0, B0, C0 = left
    A1, B1, C1 = right
    def fp(x, u):
        return np.array([u[1], p(x)*u[1] + q(x)*u[0] + r(x)], dtype=float)
    def fh(x, u):
        return np.array([u[1], p(x)*u[1] + q(x)*u[0]], dtype=float)
    x, Yp = rk4_system(fp, a, [0.0, 0.0], b, n)
    _, YA = rk4_system(fh, a, [1.0, 0.0], b, n)
    _, YB = rk4_system(fh, a, [0.0, 1.0], b, n)
    M = np.array([
        [A0, B0],
        [A1*YA[-1, 0] + B1*YA[-1, 1], A1*YB[-1, 0] + B1*YB[-1, 1]],
    ], dtype=float)
    rhs = np.array([C0, C1 - A1*Yp[-1, 0] - B1*Yp[-1, 1]], dtype=float)
    coeff = np.linalg.solve(M, rhs)
    y = Yp[:, 0] + coeff[0]*YA[:, 0] + coeff[1]*YB[:, 0]
    z = Yp[:, 1] + coeff[0]*YA[:, 1] + coeff[1]*YB[:, 1]
    return ShootingResult(x, y, z, coeff)


def _shoot_dirichlet(f, a, b, alpha, beta, n, s):
    x, Y = rk4_system(lambda x, u: np.array([u[1], f(x, u[0], u[1])], dtype=float), a, [alpha, s], b, n)
    return x, Y, Y[-1, 0] - beta


def shooting_nonlinear_secant(f, a, b, alpha, beta, n, s0, s1, tol=1e-10, max_iter=50) -> ShootingResult:
    _, _, phi0 = _shoot_dirichlet(f, a, b, alpha, beta, n, s0)
    _, _, phi1 = _shoot_dirichlet(f, a, b, alpha, beta, n, s1)
    inc = abs(phi1)
    for it in range(1, max_iter + 1):
        denom = phi1 - phi0
        if abs(denom) < np.finfo(float).eps:
            raise ZeroDivisionError("secant denominator is too small")
        s = s1 - phi1 * (s1 - s0) / denom
        s0, phi0 = s1, phi1
        s1 = s
        x, Y, phi1 = _shoot_dirichlet(f, a, b, alpha, beta, n, s1)
        inc = abs(phi1)
        if inc <= tol:
            return ShootingResult(x, Y[:, 0], Y[:, 1], s1, it, inc)
    return ShootingResult(x, Y[:, 0], Y[:, 1], s1, max_iter, inc)


def shooting_nonlinear_newton(f, fy, fz, a, b, alpha, beta, n, s0, tol=1e-10, max_iter=50) -> ShootingResult:
    s = float(s0)
    inc = float("inf")
    for it in range(1, max_iter + 1):
        def F(x, U):
            y, z, v, w = U
            return np.array([z, f(x, y, z), w, fy(x, y, z)*v + fz(x, y, z)*w], dtype=float)
        x, Y = rk4_system(F, a, [alpha, s, 0.0, 1.0], b, n)
        phi = Y[-1, 0] - beta
        dphi = Y[-1, 2]
        if abs(dphi) < np.finfo(float).eps:
            raise ZeroDivisionError("Newton derivative is too small")
        snew = s - phi / dphi
        inc = abs(snew - s)
        s = snew
        if inc <= tol or abs(phi) <= tol:
            break
    x, Y = rk4_system(lambda x, u: np.array([u[1], f(x, u[0], u[1])], dtype=float), a, [alpha, s], b, n)
    return ShootingResult(x, Y[:, 0], Y[:, 1], s, it, inc)


def shooting_nonlinear_newton_general(f, fy, fz, a, b, left, right, n, s0, tol=1e-10, max_iter=50) -> ShootingResult:
    """Nonlinear shooting with linear boundary conditions A*y+B*y'=C."""
    A0, B0, C0 = left
    A1, B1, C1 = right
    s = float(s0)
    inc = float("inf")
    for it in range(1, max_iter + 1):
        if abs(B0) > np.finfo(float).eps:
            ya, za, vya, vza = s, (C0 - A0*s)/B0, 1.0, -A0/B0
        else:
            ya, za, vya, vza = C0/A0, s, 0.0, 1.0
        def F(x, U):
            y, z, v, w = U
            return np.array([z, f(x, y, z), w, fy(x, y, z)*v + fz(x, y, z)*w], dtype=float)
        x, Y = rk4_system(F, a, [ya, za, vya, vza], b, n)
        phi = A1*Y[-1, 0] + B1*Y[-1, 1] - C1
        dphi = A1*Y[-1, 2] + B1*Y[-1, 3]
        if abs(dphi) < np.finfo(float).eps:
            raise ZeroDivisionError("Newton derivative is too small")
        snew = s - phi / dphi
        inc = abs(snew - s)
        s = snew
        if inc <= tol or abs(phi) <= tol:
            break
    if abs(B0) > np.finfo(float).eps:
        ya, za = s, (C0 - A0*s)/B0
    else:
        ya, za = C0/A0, s
    x, Y = rk4_system(lambda x, u: np.array([u[1], f(x, u[0], u[1])], dtype=float), a, [ya, za], b, n)
    return ShootingResult(x, Y[:, 0], Y[:, 1], s, it, inc)


def finite_difference_linear_dirichlet(p, q, r, a: float, b: float, alpha: float, beta: float, N: int):
    """Finite differences for y''=p y' + q y + r with N interior unknowns."""
    h = (b - a) / (N + 1)
    x = np.linspace(a, b, N + 2)
    X = x[1:-1]
    px = _eval(p, X); qx = _eval(q, X); rx = _eval(r, X)
    dp = 2.0 + h*h*qx
    ds = -1.0 + 0.5*h*px[:-1]
    di = -1.0 - 0.5*h*px[1:]
    d = -h*h*rx
    d[0] += (1.0 + 0.5*h*px[0]) * alpha
    d[-1] += (1.0 - 0.5*h*px[-1]) * beta
    y_inner = crout_tridiagonal(dp, ds, di, d)
    y = np.concatenate(([alpha], y_inner, [beta]))
    return x, y


def finite_difference_linear_robin(p, q, r, a: float, b: float, left, right, M: int):
    """Finite differences with Robin/mixed BCs using M subintervals and dense solve."""
    if M < 2:
        raise ValueError("M must be at least 2")
    h = (b - a) / M
    x = np.linspace(a, b, M + 1)
    n = M + 1
    A = np.zeros((n, n), dtype=float)
    d = np.zeros(n, dtype=float)
    A0, B0, C0 = left
    A1, B1, C1 = right
    A[0, 0] = A0 - 3*B0/(2*h); A[0, 1] = 4*B0/(2*h); A[0, 2] = -B0/(2*h); d[0] = C0
    for idx in range(1, M):
        xi = x[idx]; px = p(xi); qx = q(xi); rx = r(xi)
        A[idx, idx-1] = -(1 + 0.5*h*px)
        A[idx, idx] = 2 + h*h*qx
        A[idx, idx+1] = -(1 - 0.5*h*px)
        d[idx] = -h*h*rx
    A[-1, -1] = A1 + 3*B1/(2*h); A[-1, -2] = -4*B1/(2*h); A[-1, -3] = B1/(2*h); d[-1] = C1
    y = np.linalg.solve(A, d)
    return x, y, A, d


def finite_difference_nonlinear_dirichlet(f, fy, fz, a: float, b: float, alpha: float, beta: float, N: int, tol=1e-10, max_iter=50, y0=None):
    h = (b - a) / (N + 1)
    x = np.linspace(a, b, N + 2)
    y = np.linspace(alpha, beta, N + 2) if y0 is None else np.asarray(y0, dtype=float).copy()
    if y.size != N + 2:
        raise ValueError("initial y0 must have length N+2")
    inc = float("inf")
    for it in range(1, max_iter + 1):
        F = np.zeros(N, dtype=float)
        J = np.zeros((N, N), dtype=float)
        for i in range(N):
            idx = i + 1
            z = (y[idx + 1] - y[idx - 1]) / (2*h)
            F[i] = y[idx + 1] - 2*y[idx] + y[idx - 1] - h*h*f(x[idx], y[idx], z)
            left = 1 + 0.5*h*fz(x[idx], y[idx], z)
            center = -2 - h*h*fy(x[idx], y[idx], z)
            right = 1 - 0.5*h*fz(x[idx], y[idx], z)
            if i > 0:
                J[i, i - 1] = left
            J[i, i] = center
            if i < N - 1:
                J[i, i + 1] = right
        delta = np.linalg.solve(J, -F)
        y[1:-1] += delta
        inc = float(np.linalg.norm(delta, np.inf))
        if inc <= tol:
            break
    return x, y, it, inc
