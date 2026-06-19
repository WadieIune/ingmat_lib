"""Ecuaciones diferenciales aleatorias (EDAs/RDEs)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp


Array = np.ndarray


def linear_decay_solution(t: ArrayLike, c0: ArrayLike, a: float, b: float) -> Array:
    """Solución de ``C'(t)=a-b C(t)``, ``C(0)=C0``."""
    t_arr = np.asarray(t, dtype=float)
    c0_arr = np.asarray(c0, dtype=float)
    if abs(b) < 1e-14:
        return c0_arr[..., None] + a * t_arr if c0_arr.ndim else c0_arr + a * t_arr
    equilibrium = a / b
    return equilibrium + np.expand_dims(c0_arr, axis=-1) * np.exp(-b * t_arr) - equilibrium * np.exp(-b * t_arr)


def monte_carlo_linear_decay(
    t_grid: ArrayLike,
    a: float,
    b: float,
    c0_sampler: Callable[[np.random.Generator, int], Array],
    n_samples: int,
    seed: int | None = None,
) -> dict[str, Array]:
    """Monte Carlo para la EDA lineal ``C'=a-bC`` con ``C0`` aleatoria."""
    rng = np.random.default_rng(seed)
    c0 = np.asarray(c0_sampler(rng, n_samples), dtype=float)
    paths = linear_decay_solution(np.asarray(t_grid, dtype=float), c0, a, b)
    return {
        "t": np.asarray(t_grid, dtype=float),
        "c0": c0,
        "paths": paths,
        "mean": paths.mean(axis=0),
        "var": paths.var(axis=0),
    }


def solve_random_ode_monte_carlo(
    rhs: Callable[[float, Array], Array],
    t_grid: ArrayLike,
    x0_samples: ArrayLike,
) -> Array:
    """Integra numéricamente una EDA por muestreo de condiciones iniciales.

    Esta función es útil cuando no se dispone de solución cerrada.
    """
    t = np.asarray(t_grid, dtype=float)
    x0 = np.asarray(x0_samples, dtype=float)
    paths = []
    for value in x0:
        sol = solve_ivp(rhs, (float(t[0]), float(t[-1])), [float(value)], t_eval=t, rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(sol.message)
        paths.append(sol.y[0])
    return np.asarray(paths)


def riccati_solution(t: ArrayLike, x0: ArrayLike, a: float) -> Array:
    """Solución de ``X'(t)=-a X(t)^2``, ``X(0)=X0``."""
    t_arr = np.asarray(t, dtype=float)
    x0_arr = np.asarray(x0, dtype=float)
    return np.expand_dims(x0_arr, axis=-1) / (1.0 + a * np.expand_dims(x0_arr, axis=-1) * t_arr)


def riccati_density(
    x: ArrayLike,
    t: float,
    a: float,
    x0_pdf: Callable[[ArrayLike], ArrayLike],
) -> Array:
    """1-FDP para ``X'= -aX^2`` con ``X(0)=X0`` por transformación."""
    x_arr = np.asarray(x, dtype=float)
    denom = 1.0 - a * x_arr * t
    out = np.zeros_like(x_arr, dtype=float)
    mask = np.abs(denom) > 1e-14
    x0 = x_arr[mask] / denom[mask]
    out[mask] = np.asarray(x0_pdf(x0), dtype=float) / (denom[mask] ** 2)
    return out


def logistic_solution(t: ArrayLike, y0: ArrayLike, c: float, d: float) -> Array:
    """Solución de ``Y'=Y(c-dY)``, ``Y(0)=Y0``."""
    t_arr = np.asarray(t, dtype=float)
    y0_arr = np.asarray(y0, dtype=float)
    ect = np.exp(c * t_arr)
    return np.expand_dims(y0_arr, axis=-1) * ect / (1.0 + (d / c) * np.expand_dims(y0_arr, axis=-1) * (ect - 1.0))


def logistic_density(
    y: ArrayLike,
    t: float,
    c: float,
    d: float,
    y0_pdf: Callable[[ArrayLike], ArrayLike],
) -> Array:
    """1-FDP de ``Y'=Y(c-dY)`` con condición inicial aleatoria.

    Si ``E=exp(c t)`` y ``k=d/c``, la solución es
    ``y = y0 E / (1 + k y0 (E-1))``. La inversa es
    ``y0 = y / (E - k y (E-1))`` y el jacobiano absoluto es
    ``E / (E - k y (E-1))**2``.
    """
    if abs(c) < 1e-14:
        raise ValueError("c debe ser distinto de cero para esta fórmula")
    y_arr = np.asarray(y, dtype=float)
    exp_ct = np.exp(c * t)
    k = d / c
    denom = exp_ct - k * y_arr * (exp_ct - 1.0)
    out = np.zeros_like(y_arr, dtype=float)
    mask = np.abs(denom) > 1e-14
    y0 = y_arr[mask] / denom[mask]
    out[mask] = np.asarray(y0_pdf(y0), dtype=float) * exp_ct / (denom[mask] ** 2)
    return out


def sis_solution(t: ArrayLike, s0: ArrayLike, gamma: ArrayLike, beta: ArrayLike) -> Array:
    """Solución del modelo SIS reducido para susceptibles.

    ``S' = beta S^2 - (gamma + beta) S + gamma``.
    """
    t_arr = np.asarray(t, dtype=float)
    s0_arr = np.asarray(s0, dtype=float)
    gamma_arr = np.asarray(gamma, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    e = np.exp(np.expand_dims(gamma_arr - beta_arr, axis=-1) * t_arr)
    numerator = np.expand_dims(gamma_arr * (1.0 - s0_arr), axis=-1) + np.expand_dims(s0_arr * beta_arr - gamma_arr, axis=-1) * e
    denominator = np.expand_dims(beta_arr * (1.0 - s0_arr), axis=-1) + np.expand_dims(s0_arr * beta_arr - gamma_arr, axis=-1) * e
    return numerator / denominator


def sis_monte_carlo(
    t_grid: ArrayLike,
    sampler: Callable[[np.random.Generator, int], tuple[Array, Array, Array]],
    n_samples: int,
    seed: int | None = None,
) -> dict[str, Array]:
    """Monte Carlo para el modelo SIS con parámetros aleatorios."""
    rng = np.random.default_rng(seed)
    s0, gamma, beta = sampler(rng, n_samples)
    paths_s = sis_solution(t_grid, s0, gamma, beta)
    paths_i = 1.0 - paths_s
    return {
        "t": np.asarray(t_grid, dtype=float),
        "S": paths_s,
        "I": paths_i,
        "mean_S": paths_s.mean(axis=0),
        "var_S": paths_s.var(axis=0),
        "mean_I": paths_i.mean(axis=0),
        "var_I": paths_i.var(axis=0),
        "R0": beta / gamma,
    }


def basic_reproduction_number(beta: ArrayLike, gamma: ArrayLike) -> Array:
    """Número básico de reproducción ``R0=beta/gamma``."""
    return np.asarray(beta, dtype=float) / np.asarray(gamma, dtype=float)
