from __future__ import annotations
import numpy as np
from .linear_algebra import crout_tridiagonal


def _call(fun, arr):
    out = fun(arr)
    return np.asarray(out, dtype=float)


def lax_friedrichs(c, ci, bc_left, bc_right, L, nx, T, nt):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = c * k / h
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x)
    U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    U[0, 0] = 0.5 * (U[0, 0] + ci(0.0)); U[-1, 0] = 0.5 * (U[-1, 0] + ci(L))
    for j in range(nt):
        U[1:-1, j + 1] = 0.5*(U[2:, j] + U[:-2, j]) - 0.5*lam*(U[2:, j] - U[:-2, j])
    return U, x, t, lam


def ftcs_advection(c, ci, bc_left, bc_right, L, nx, T, nt):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = c * k / h
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x); U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    for j in range(nt):
        U[1:-1, j + 1] = U[1:-1, j] - 0.5*lam*(U[2:, j] - U[:-2, j])
    return U, x, t, lam


def heat_explicit_dirichlet(alpha, ci, bc_left, bc_right, L, nx, T, nt, matrix=False):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*alpha*k/(h*h)
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x); U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    U[0, 0] = 0.5 * (U[0, 0] + ci(0.0)); U[-1, 0] = 0.5 * (U[-1, 0] + ci(L))
    if matrix:
        A = np.diag((1 - 2*lam)*np.ones(nx - 1)) + np.diag(lam*np.ones(nx - 2), 1) + np.diag(lam*np.ones(nx - 2), -1)
        for j in range(nt):
            rhs = np.zeros(nx - 1)
            rhs[0] = lam * U[0, j]
            rhs[-1] = lam * U[-1, j]
            U[1:-1, j + 1] = A @ U[1:-1, j] + rhs
    else:
        for j in range(nt):
            U[1:-1, j + 1] = (1 - 2*lam)*U[1:-1, j] + lam*(U[:-2, j] + U[2:, j])
    return U, x, t, lam


def _apply_robin_vector(u, time, left, right, h):
    u = u.copy()
    a0, b0, g0 = left
    a1, b1, g1 = right
    den0 = a0 - b0/h
    den1 = a1 + b1/h
    if abs(den0) < np.finfo(float).eps or abs(den1) < np.finfo(float).eps:
        raise ZeroDivisionError("singular Robin boundary formula")
    u[0] = (g0(time) - b0*u[1]/h) / den0
    u[-1] = (g1(time) + b1*u[-2]/h) / den1
    return u


def heat_explicit_robin(alpha, ci, left, right, L, nx, T, nt):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*alpha*k/(h*h)
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x)
    for j in range(nt):
        U[:, j] = _apply_robin_vector(U[:, j], t[j], left, right, h)
        U[1:-1, j + 1] = (1 - 2*lam)*U[1:-1, j] + lam*(U[:-2, j] + U[2:, j])
        U[:, j + 1] = _apply_robin_vector(U[:, j + 1], t[j + 1], left, right, h)
    return U, x, t, lam


def heat_implicit_dirichlet(alpha, ci, bc_left, bc_right, L, nx, T, nt):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*alpha*k/(h*h)
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x); U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    dp = (1 + 2*lam) * np.ones(nx - 1)
    ds = -lam * np.ones(nx - 2)
    di = ds.copy()
    for j in range(1, nt + 1):
        rhs = U[1:-1, j - 1].copy()
        rhs[0] += lam * U[0, j]
        rhs[-1] += lam * U[-1, j]
        U[1:-1, j] = crout_tridiagonal(dp, ds, di, rhs)
    return U, x, t, lam


def heat_crank_nicolson_dirichlet(alpha, ci, bc_left, bc_right, L, nx, T, nt):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*alpha*k/(h*h)
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x); U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    dpA = (1 + lam) * np.ones(nx - 1)
    dsA = -(lam/2) * np.ones(nx - 2)
    diA = dsA.copy()
    B = np.diag((1 - lam)*np.ones(nx - 1)) + np.diag((lam/2)*np.ones(nx - 2), 1) + np.diag((lam/2)*np.ones(nx - 2), -1)
    for j in range(nt):
        rhs = B @ U[1:-1, j]
        rhs[0] += (lam/2)*(U[0, j] + U[0, j + 1])
        rhs[-1] += (lam/2)*(U[-1, j] + U[-1, j + 1])
        U[1:-1, j + 1] = crout_tridiagonal(dpA, dsA, diA, rhs)
    return U, x, t, lam


def heat_implicit_robin(alpha, ci, left, right, L, nx, T, nt):
    h = L / nx; k = T / nt
    x = np.linspace(0.0, L, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*alpha*k/(h*h)
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    U[:, 0] = _call(ci, x)
    N = nx + 1
    for j in range(1, nt + 1):
        A = np.zeros((N, N), dtype=float)
        rhs = np.zeros(N, dtype=float)
        a0, b0, g0 = left; a1, b1, g1 = right
        A[0, 0] = a0 - b0/h; A[0, 1] = b0/h; rhs[0] = g0(t[j])
        for i in range(1, nx):
            A[i, i-1] = -lam; A[i, i] = 1 + 2*lam; A[i, i+1] = -lam
            rhs[i] = U[i, j-1]
        A[-1, -2] = -b1/h; A[-1, -1] = a1 + b1/h; rhs[-1] = g1(t[j])
        U[:, j] = np.linalg.solve(A, rhs)
    return U, x, t, lam


def wave_explicit_dirichlet(alpha, initial, velocity, bc_left, bc_right, a, b, nx, T, nt):
    h = (b - a) / nx; k = T / nt
    x = np.linspace(a, b, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*k/h; lam2 = lam*lam
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    fx = _call(initial, x); gx = _call(velocity, x)
    U[:, 0] = fx; U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    U[1:-1, 1] = (1 - lam2)*fx[1:-1] + (lam2/2)*(fx[2:] + fx[:-2]) + k*gx[1:-1]
    for j in range(1, nt):
        U[1:-1, j + 1] = 2*(1 - lam2)*U[1:-1, j] + lam2*(U[2:, j] + U[:-2, j]) - U[1:-1, j - 1]
    return U, x, t, lam


def wave_implicit_dirichlet(alpha, initial, velocity, bc_left, bc_right, a, b, nx, T, nt):
    h = (b - a) / nx; k = T / nt
    x = np.linspace(a, b, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam = alpha*k/h; lam2 = lam*lam
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    fx = _call(initial, x); gx = _call(velocity, x)
    U[:, 0] = fx; U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    U[1:-1, 1] = (1 - lam2)*fx[1:-1] + (lam2/2)*(fx[2:] + fx[:-2]) + k*gx[1:-1]
    dpA = (1 + lam2) * np.ones(nx - 1)
    dsA = -(lam2/2) * np.ones(nx - 2)
    diA = dsA.copy()
    B = np.diag(-(1 + lam2)*np.ones(nx - 1)) + np.diag((lam2/2)*np.ones(nx - 2), 1) + np.diag((lam2/2)*np.ones(nx - 2), -1)
    for j in range(1, nt):
        rhs = 2*U[1:-1, j] + B @ U[1:-1, j - 1]
        U[1:-1, j + 1] = crout_tridiagonal(dpA, dsA, diA, rhs)
    return U, x, t, lam


def wave_explicit_reaction(alpha, reaction, source, initial, velocity, bc_left, bc_right, a, b, nx, T, nt):
    """Explicit scheme for u_tt = alpha^2 u_xx + reaction(x,t)u + source(x,t)."""
    h = (b - a) / nx; k = T / nt
    x = np.linspace(a, b, nx + 1); t = np.linspace(0.0, T, nt + 1)
    lam2 = (alpha*k/h)**2
    U = np.zeros((nx + 1, nt + 1), dtype=float)
    fx = _call(initial, x); gx = _call(velocity, x)
    U[:, 0] = fx; U[0, :] = _call(bc_left, t); U[-1, :] = _call(bc_right, t)
    fxx = (fx[2:] - 2*fx[1:-1] + fx[:-2])/(h*h)
    U[1:-1, 1] = fx[1:-1] + k*gx[1:-1] + 0.5*k*k*(alpha*alpha*fxx + np.array([reaction(xi, 0.0) for xi in x[1:-1]])*fx[1:-1] + np.array([source(xi, 0.0) for xi in x[1:-1]]))
    for j in range(1, nt):
        reac = np.array([reaction(xi, t[j]) for xi in x[1:-1]])
        src = np.array([source(xi, t[j]) for xi in x[1:-1]])
        U[1:-1, j + 1] = 2*U[1:-1, j] - U[1:-1, j - 1] + lam2*(U[2:, j] - 2*U[1:-1, j] + U[:-2, j]) + k*k*(reac*U[1:-1, j] + src)
    return U, x, t
