"""Integral de Ito y experimentos de verificacion numerica."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .continuous import brownian_motion

Array = np.ndarray


def ito_left_sum(integrand_left: ArrayLike, brownian_path: ArrayLike) -> Array:
    """Suma de Ito con puntos izquierdos ``sum X_tj * Delta W_j``."""
    x = np.asarray(integrand_left, dtype=float)
    w = np.asarray(brownian_path, dtype=float)
    dW = np.diff(w, axis=-1)
    if x.shape[-1] != dW.shape[-1]:
        raise ValueError('el integrando debe tener longitud n_steps')
    return np.sum(x * dW, axis=-1)


def simulate_ito_integrals(
    T: float = 1.0,
    n_steps: int = 1000,
    n_paths: int = 10000,
    seed: int | None = None,
) -> dict[str, Array]:
    """Simula integrales clasicas: ``int t dW`` e ``int W dW``.

    ``int W dW`` se aproxima por puntos izquierdos y se compara con
    ``0.5*(W_T**2 - T)``.
    """
    t_grid, W = brownian_motion(T, n_steps, n_paths, seed=seed)
    t_left = t_grid[:-1]
    W_left = W[:, :-1]
    int_t_dW = ito_left_sum(t_left[None, :], W)
    int_W_dW = ito_left_sum(W_left, W)
    identity = 0.5 * (W[:, -1] ** 2 - T)
    return {
        't_grid': t_grid,
        'W': W,
        'int_t_dW': int_t_dW,
        'int_W_dW_left': int_W_dW,
        'int_W_dW_identity': identity,
        'theoretical_var_int_t_dW': np.asarray(T**3 / 3.0),
    }


def ito_product_integral_w_dt(T: float, W: ArrayLike, t_grid: ArrayLike) -> Array:
    """Aproxima ``int W_t dt`` y usa ``T W_T - int t dW_t`` como control."""
    w = np.asarray(W, dtype=float)
    t = np.asarray(t_grid, dtype=float)
    dt = np.diff(t)
    riemann = np.sum(w[..., :-1] * dt, axis=-1)
    control = t[-1] * w[..., -1] - ito_left_sum(t[:-1][None, :], w)
    return np.stack([riemann, control], axis=-1)
