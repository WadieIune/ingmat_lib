"""Simulación de procesos estocásticos básicos."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


Array = np.ndarray


def simulate_wiener(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simula trayectorias del proceso de Wiener estándar.

    Returns
    -------
    t_grid, paths:
        ``t_grid`` tiene longitud ``n_steps + 1`` y ``paths`` forma
        ``(n_paths, n_steps + 1)``.
    """
    if T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError("T, n_steps y n_paths deben ser positivos")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    increments = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)], axis=1)
    t_grid = np.linspace(0.0, T, n_steps + 1)
    return t_grid, paths


def brownian_bridge_from_wiener(t_grid: ArrayLike, w_path: ArrayLike, T: float | None = None) -> Array:
    """Construye un puente browniano a partir de una trayectoria de Wiener."""
    t = np.asarray(t_grid, dtype=float)
    w = np.asarray(w_path, dtype=float)
    if T is None:
        T = float(t[-1])
    return w - (t / T) * w[..., [-1]]


def simulate_poisson_homogeneous(
    rate: float,
    T: float,
    n_paths: int = 1,
    seed: int | None = None,
) -> list[tuple[Array, Array]]:
    """Simula un proceso de Poisson homogéneo mediante tiempos entre llegadas."""
    if rate <= 0 or T <= 0 or n_paths <= 0:
        raise ValueError("rate, T y n_paths deben ser positivos")
    rng = np.random.default_rng(seed)
    paths: list[tuple[Array, Array]] = []
    for _ in range(n_paths):
        times = [0.0]
        counts = [0]
        current_time = 0.0
        count = 0
        while current_time < T:
            current_time += rng.exponential(1.0 / rate)
            if current_time < T:
                count += 1
                times.append(current_time)
                counts.append(count)
        times.append(T)
        counts.append(count)
        paths.append((np.asarray(times), np.asarray(counts)))
    return paths


def simulate_poisson_nonhomogeneous(
    rate_func: Callable[[float], float],
    rate_upper_bound: float,
    T: float,
    n_paths: int = 1,
    seed: int | None = None,
) -> list[Array]:
    """Simula un proceso de Poisson no homogéneo por thinning.

    ``rate_upper_bound`` debe ser una cota superior de ``rate_func`` en ``[0,T]``.
    Devuelve una lista con los tiempos de eventos aceptados de cada trayectoria.
    """
    if rate_upper_bound <= 0 or T <= 0 or n_paths <= 0:
        raise ValueError("rate_upper_bound, T y n_paths deben ser positivos")
    rng = np.random.default_rng(seed)
    all_events: list[Array] = []
    for _ in range(n_paths):
        events: list[float] = []
        current_time = 0.0
        while current_time < T:
            current_time += rng.exponential(1.0 / rate_upper_bound)
            if current_time >= T:
                break
            accept_prob = rate_func(float(current_time)) / rate_upper_bound
            if accept_prob < -1e-12 or accept_prob > 1 + 1e-12:
                raise ValueError("rate_upper_bound no acota a rate_func")
            if rng.uniform() <= max(0.0, min(1.0, accept_prob)):
                events.append(float(current_time))
        all_events.append(np.asarray(events))
    return all_events


def counts_on_grid(event_times: ArrayLike, t_grid: ArrayLike) -> Array:
    """Convierte tiempos de evento en conteos acumulados sobre una rejilla."""
    events = np.asarray(event_times, dtype=float)
    t = np.asarray(t_grid, dtype=float)
    return np.searchsorted(events, t, side="right")
