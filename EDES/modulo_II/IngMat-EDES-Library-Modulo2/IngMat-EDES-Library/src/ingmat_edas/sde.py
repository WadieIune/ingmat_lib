"""Ecuaciones diferenciales estocásticas e integrales de Itô."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize

from .processes import simulate_wiener


Array = np.ndarray


def ito_integral_left(integrand_left: ArrayLike, brownian_path: ArrayLike) -> Array:
    """Aproxima ``int X_t dW_t`` con puntos izquierdos.

    ``integrand_left`` debe tener longitud ``n_steps`` o forma ``(..., n_steps)``;
    ``brownian_path`` debe tener longitud ``n_steps+1`` o forma compatible.
    """
    x = np.asarray(integrand_left, dtype=float)
    w = np.asarray(brownian_path, dtype=float)
    dw = np.diff(w, axis=-1)
    return np.sum(x * dw, axis=-1)


def euler_maruyama(
    drift: Callable[[float, Array], Array],
    diffusion: Callable[[float, Array], Array],
    x0: float | ArrayLike,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array, Array]:
    """Esquema de Euler-Maruyama para ``dX=f(t,X)dt+g(t,X)dW``."""
    if T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError("T, n_steps y n_paths deben ser positivos")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    x0_arr = np.asarray(x0, dtype=float)
    paths[:, 0] = x0_arr if x0_arr.ndim == 0 else x0_arr
    increments = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    for j in range(n_steps):
        tj = t_grid[j]
        xj = paths[:, j]
        paths[:, j + 1] = xj + drift(tj, xj) * dt + diffusion(tj, xj) * increments[:, j]
    w_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return t_grid, paths, w_paths


def geometric_brownian_exact(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array, Array]:
    """Simulación exacta de movimiento Browniano geométrico."""
    t_grid, w_paths = simulate_wiener(T, n_steps, n_paths, seed)
    paths = S0 * np.exp((mu - 0.5 * sigma**2) * t_grid + sigma * w_paths)
    return t_grid, paths, w_paths


def geometric_brownian_moments(S0: float, mu: float, sigma: float, t: ArrayLike) -> tuple[Array, Array]:
    """Media y varianza de ``dS=mu S dt + sigma S dW``."""
    t_arr = np.asarray(t, dtype=float)
    mean = S0 * np.exp(mu * t_arr)
    var = S0**2 * np.exp(2 * mu * t_arr) * (np.exp(sigma**2 * t_arr) - 1.0)
    return mean, var


def vasicek_moments(
    t: ArrayLike,
    alpha: float,
    r_equilibrium: float,
    sigma: float,
    r0: float,
) -> tuple[Array, Array]:
    """Media y varianza del modelo de Vasicek/OU."""
    t_arr = np.asarray(t, dtype=float)
    mean = r_equilibrium + (r0 - r_equilibrium) * np.exp(-alpha * t_arr)
    var = sigma**2 / (2.0 * alpha) * (1.0 - np.exp(-2.0 * alpha * t_arr))
    return mean, var


def vasicek_exact_path(
    alpha: float,
    r_equilibrium: float,
    sigma: float,
    r0: float,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simulación exacta por transiciones gaussianas del modelo de Vasicek."""
    if alpha <= 0 or sigma < 0:
        raise ValueError("alpha debe ser positivo y sigma no negativo")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)
    paths = np.empty((n_paths, n_steps + 1), dtype=float)
    paths[:, 0] = r0
    phi = np.exp(-alpha * dt)
    var_dt = sigma**2 / (2.0 * alpha) * (1.0 - np.exp(-2.0 * alpha * dt))
    for j in range(n_steps):
        mean = r_equilibrium + (paths[:, j] - r_equilibrium) * phi
        paths[:, j + 1] = mean + rng.normal(0.0, np.sqrt(var_dt), size=n_paths)
    return t_grid, paths


def vasicek_transition_neg_loglik(params: ArrayLike, data: ArrayLike, dt: float) -> float:
    """Negativo de la log-verosimilitud de transiciones Vasicek.

    Parameters are ``(alpha, r_equilibrium, sigma)``.
    """
    alpha, r_eq, sigma = np.asarray(params, dtype=float)
    if alpha <= 0 or sigma <= 0 or dt <= 0:
        return np.inf
    x = np.asarray(data, dtype=float)
    prev = x[:-1]
    nxt = x[1:]
    phi = np.exp(-alpha * dt)
    mean = r_eq + (prev - r_eq) * phi
    var = sigma**2 / (2.0 * alpha) * (1.0 - np.exp(-2.0 * alpha * dt))
    if var <= 0:
        return np.inf
    return float(0.5 * np.sum(np.log(2.0 * np.pi * var) + ((nxt - mean) ** 2) / var))


def fit_vasicek_mle(
    data: ArrayLike,
    dt: float,
    initial: tuple[float, float, float] | None = None,
) -> dict[str, float | bool | str]:
    """Ajusta ``alpha, r_equilibrium, sigma`` por máxima verosimilitud."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or len(x) < 3:
        raise ValueError("data debe ser un vector unidimensional con al menos 3 valores")
    if initial is None:
        initial = (0.2, float(np.mean(x)), float(np.std(np.diff(x)) / np.sqrt(dt) + 1e-6))
    bounds = [(1e-8, None), (None, None), (1e-10, None)]
    res = minimize(vasicek_transition_neg_loglik, initial, args=(x, dt), method="L-BFGS-B", bounds=bounds)
    alpha, r_eq, sigma = res.x
    return {
        "alpha": float(alpha),
        "r_equilibrium": float(r_eq),
        "sigma": float(sigma),
        "neg_loglik": float(res.fun),
        "success": bool(res.success),
        "message": str(res.message),
    }
