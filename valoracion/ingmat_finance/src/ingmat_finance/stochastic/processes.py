from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def _as_1d(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("La muestra no puede estar vacia.")
    return arr


def time_grid(horizon: float, steps: int, include_zero: bool = True) -> np.ndarray:
    """Crea una malla temporal uniforme.

    Parameters
    ----------
    horizon:
        Tiempo final, en las mismas unidades que los parametros anuales del modelo.
    steps:
        Numero de pasos. Si `include_zero=True`, se devuelven `steps + 1` puntos.
    include_zero:
        Si es True incluye t=0.
    """
    if horizon <= 0:
        raise ValueError("horizon debe ser positivo.")
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    n = steps + 1 if include_zero else steps
    start = 0.0 if include_zero else horizon / steps
    return np.linspace(start, horizon, n)


def simulate_wiener_path(horizon: float, steps: int, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Simula una trayectoria de movimiento browniano/Wiener.

    Devuelve `(t, W_t)`, con `W_0=0`.
    """
    rng = np.random.default_rng(seed)
    dt = horizon / steps
    increments = math.sqrt(dt) * rng.standard_normal(steps)
    w = np.concatenate([[0.0], np.cumsum(increments)])
    return time_grid(horizon, steps), w


def simulate_wiener_paths(horizon: float, steps: int, n_paths: int, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Simula varias trayectorias brownianas.

    Returns
    -------
    t:
        Vector de tiempos de tamano `steps + 1`.
    paths:
        Matriz `(n_paths, steps + 1)`.
    """
    if n_paths < 1:
        raise ValueError("n_paths debe ser >= 1.")
    rng = np.random.default_rng(seed)
    dt = horizon / steps
    increments = math.sqrt(dt) * rng.standard_normal((n_paths, steps))
    paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    return time_grid(horizon, steps), paths


def gbm_from_wiener(spot: float, mu: float, sigma: float, t: ArrayLike, w: ArrayLike) -> np.ndarray:
    """Evalua el movimiento browniano geometrico sobre una trayectoria de Wiener.

    Modelo: `S_t = S_0 exp((mu - sigma^2/2)t + sigma W_t)`.
    """
    t_arr = np.asarray(t, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    if t_arr.shape != w_arr.shape:
        raise ValueError("t y w deben tener la misma forma.")
    if spot <= 0 or sigma < 0:
        raise ValueError("spot debe ser positivo y sigma no negativa.")
    return spot * np.exp((mu - 0.5 * sigma**2) * t_arr + sigma * w_arr)


def simulate_gbm_path(
    spot: float,
    mu: float,
    sigma: float,
    horizon: float,
    steps: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simula una trayectoria lognormal y devuelve `(t, W_t, S_t)`."""
    t, w = simulate_wiener_path(horizon, steps, seed=seed)
    s = gbm_from_wiener(spot, mu, sigma, t, w)
    return t, w, s


def simulate_gbm_paths(
    spot: float,
    mu: float,
    sigma: float,
    horizon: float,
    steps: int,
    n_paths: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simula varias trayectorias lognormales.

    Devuelve `(t, W, S)`, donde `W` y `S` tienen forma `(n_paths, steps+1)`.
    """
    t, w = simulate_wiener_paths(horizon, steps, n_paths=n_paths, seed=seed)
    s = spot * np.exp((mu - 0.5 * sigma**2) * t[None, :] + sigma * w)
    return t, w, s


def gbm_terminal(
    spot: float,
    mu: float,
    sigma: float,
    horizon: float,
    n_sims: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simula la distribucion terminal lognormal `S_T`."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_sims)
    return spot * np.exp((mu - 0.5 * sigma**2) * horizon + sigma * math.sqrt(horizon) * z)


def gbm_expectation(spot: float, mu: float, t: ArrayLike) -> np.ndarray:
    """Media teorica del movimiento browniano geometrico: `E[S_t]=S_0 exp(mu t)`."""
    return spot * np.exp(mu * np.asarray(t, dtype=float))


def gbm_variance(spot: float, mu: float, sigma: float, t: ArrayLike) -> np.ndarray:
    """Varianza teorica del movimiento browniano geometrico."""
    t_arr = np.asarray(t, dtype=float)
    return spot**2 * np.exp(2.0 * mu * t_arr) * (np.exp(sigma**2 * t_arr) - 1.0)


def gbm_quantile(spot: float, mu: float, sigma: float, t: ArrayLike, probability: float) -> np.ndarray:
    """Cuantil de `S_t` bajo modelo lognormal."""
    if not 0 < probability < 1:
        raise ValueError("probability debe estar en (0,1).")
    t_arr = np.asarray(t, dtype=float)
    z = stats.norm.ppf(probability)
    return spot * np.exp((mu - 0.5 * sigma**2) * t_arr + sigma * np.sqrt(t_arr) * z)


def gbm_confidence_interval(
    spot: float,
    mu: float,
    sigma: float,
    t: ArrayLike,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo central de confianza para `S_t` bajo modelo lognormal."""
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar en (0,1).")
    alpha = 1.0 - confidence
    lower = gbm_quantile(spot, mu, sigma, t, alpha / 2.0)
    upper = gbm_quantile(spot, mu, sigma, t, 1.0 - alpha / 2.0)
    return lower, upper


@dataclass(frozen=True)
class SimulationSummary:
    mean_terminal: float
    std_terminal: float
    min_terminal: float
    max_terminal: float


def summarize_terminal(values: ArrayLike) -> SimulationSummary:
    """Resumen numerico de una muestra terminal de simulacion."""
    x = _as_1d(values)
    return SimulationSummary(
        mean_terminal=float(np.mean(x)),
        std_terminal=float(np.std(x, ddof=1)),
        min_terminal=float(np.min(x)),
        max_terminal=float(np.max(x)),
    )
