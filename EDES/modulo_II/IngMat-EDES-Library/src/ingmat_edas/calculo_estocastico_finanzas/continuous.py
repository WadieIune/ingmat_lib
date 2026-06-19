"""Procesos continuos: Browniano, puente Browniano y Poisson."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

Array = np.ndarray


def brownian_motion(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    w0: float = 0.0,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simula Browniano por incrementos normales independientes."""
    if T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError('T, n_steps y n_paths deben ser positivos')
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)
    increments = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    paths = np.concatenate([np.full((n_paths, 1), w0), w0 + np.cumsum(increments, axis=1)], axis=1)
    return t_grid, paths


def brownian_motion_from_random_walk(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    w0: float = 0.0,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Aproxima Browniano con paseo aleatorio reescalado."""
    if T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError('T, n_steps y n_paths deben ser positivos')
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)
    increments = np.where(rng.random((n_paths, n_steps)) < 0.5, 1.0, -1.0) * np.sqrt(dt)
    paths = np.concatenate([np.full((n_paths, 1), w0), w0 + np.cumsum(increments, axis=1)], axis=1)
    return t_grid, paths


def brownian_bridge(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    x0: float = 0.0,
    xT: float = 0.0,
    seed: int | None = None,
) -> tuple[Array, Array, Array]:
    """Puente Browniano condicionado por ``B_0=x0`` y ``B_T=xT``.

    Se construye como linea entre extremos mas ``W_t - (t/T)W_T``.
    Devuelve ``(t_grid, bridge_paths, brownian_paths)``.
    """
    t_grid, W = brownian_motion(T, n_steps, n_paths, 0.0, seed)
    linear = x0 + (xT - x0) * (t_grid / T)
    bridge = linear + W - (t_grid / T)[None, :] * W[:, [-1]]
    return t_grid, bridge, W


def brownian_2d(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    rho: float = 0.0,
    seed: int | None = None,
) -> tuple[Array, Array, Array]:
    """Simula dos Brownianos correlacionados con correlacion instantanea ``rho``."""
    if not -1.0 <= rho <= 1.0:
        raise ValueError('rho debe estar entre -1 y 1')
    if T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError('T, n_steps y n_paths deben ser positivos')
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z1 = rng.normal(size=(n_paths, n_steps))
    z2 = rng.normal(size=(n_paths, n_steps))
    e1 = z1
    e2 = rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z2
    dW1 = np.sqrt(dt) * e1
    dW2 = np.sqrt(dt) * e2
    W1 = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW1, axis=1)], axis=1)
    W2 = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW2, axis=1)], axis=1)
    t_grid = np.linspace(0.0, T, n_steps + 1)
    return t_grid, W1, W2


def poisson_process_arrivals(
    lam: float,
    T: float | None = None,
    n_jumps: int | None = None,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simula tiempos de llegada de Poisson mediante interarribos exponenciales."""
    if lam <= 0:
        raise ValueError('lam debe ser positivo')
    if T is None and n_jumps is None:
        raise ValueError('proporciona T o n_jumps')
    rng = np.random.default_rng(seed)
    if n_jumps is not None:
        inter = rng.exponential(scale=1.0 / lam, size=n_jumps)
        arrivals = np.cumsum(inter)
        if T is not None:
            arrivals = arrivals[arrivals <= T]
    else:
        values = []
        total = 0.0
        while total <= float(T):
            total += rng.exponential(scale=1.0 / lam)
            if total <= float(T):
                values.append(total)
        arrivals = np.asarray(values, dtype=float)
    counts = np.arange(1, len(arrivals) + 1)
    return arrivals, counts


def poisson_count_paths(
    lam: float,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simula trayectorias de conteo de Poisson en una malla fija."""
    if lam <= 0 or T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError('parametros positivos requeridos')
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = rng.poisson(lam * dt, size=(n_paths, n_steps))
    paths = np.concatenate([np.zeros((n_paths, 1), dtype=int), np.cumsum(increments, axis=1)], axis=1)
    return np.linspace(0.0, T, n_steps + 1), paths


def brownian_covariance(times: ArrayLike) -> Array:
    """Matriz de covarianzas ``min(t_i,t_j)`` de los niveles Brownianos."""
    t = np.asarray(times, dtype=float)
    if np.any(t < 0):
        raise ValueError('los tiempos deben ser no negativos')
    return np.minimum.outer(t, t)
