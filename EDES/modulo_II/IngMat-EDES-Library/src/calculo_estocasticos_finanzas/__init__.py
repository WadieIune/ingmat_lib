"""Modulo 2: calculo estocastico para finanzas.

API publica con el nombre solicitado ``calculo_estocasticos_finanzas``. Agrupa
herramientas para procesos discretos, Browniano, Poisson, integrales de Ito,
Black-Scholes, Heston y Vasicek.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from ingmat_edas.calculo_estocastico_finanzas import (
    black_scholes_price,
    brownian_2d as _brownian_2d,
    brownian_motion as _brownian_motion,
    default_probabilities as _default_probabilities,
    gambler_ruin_probability as _gambler_ruin_probability,
    heston_call_monte_carlo,
    markov_chain_paths as _markov_chain_paths,
    n_step_transition,
    scaled_random_walk as _scaled_random_walk,
    simulate_ito_integrals as _simulate_ito_integrals,
    simple_random_walk as _simple_random_walk,
)
from ingmat_edas.sde import fit_vasicek_mle as _fit_vasicek_mle, vasicek_exact_path, vasicek_moments

Array = np.ndarray


def gambler_ruin_probability(start: int, target: int | None = None, p_up: float = 0.5, N: int | None = None) -> float:
    """Probabilidad de ruina con barreras 0 y target/N."""
    upper = target if target is not None else N
    if upper is None:
        raise ValueError("target o N requerido")
    return _gambler_ruin_probability(int(start), int(upper), p_up=p_up)


def simulate_random_walk(
    n_steps: int,
    n_paths: int = 1,
    p_up: float = 0.5,
    x0: float = 0.0,
    up_step: float = 1.0,
    down_step: float = -1.0,
    seed: int | None = None,
) -> Array:
    """Simula un camino aleatorio con saltos generales."""
    if down_step == -up_step:
        return _simple_random_walk(n_steps, p_up=p_up, x0=x0, step=up_step, n_paths=n_paths, seed=seed)
    rng = np.random.default_rng(seed)
    jumps = np.where(rng.random((n_paths, n_steps)) <= p_up, up_step, down_step)
    return np.concatenate([np.full((n_paths, 1), x0), x0 + np.cumsum(jumps, axis=1)], axis=1)


def simulate_rescaled_random_walk(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    p_up: float = 0.5,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Camino aleatorio reescalado con saltos +-sqrt(dt)."""
    return _scaled_random_walk(T=T, n_steps=n_steps, p_up=p_up, n_paths=n_paths, seed=seed)


def simulate_markov_chain(
    P: ArrayLike,
    initial_state: int | ArrayLike,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> Array:
    """Simula sendas de una cadena de Markov finita."""
    return _markov_chain_paths(P, initial_state, n_steps=n_steps, n_paths=n_paths, seed=seed)


def default_probabilities(
    P: ArrayLike,
    horizon: int | None = None,
    default_state: int = -1,
    initial_distribution: ArrayLike | None = None,
    horizons: int | None = None,
    default_index: int | None = None,
) -> dict[str, Array]:
    """Probabilidades acumuladas y exactas de default."""
    h = horizons if horizons is not None else horizon
    if h is None:
        raise ValueError("horizon requerido")
    d = default_state if default_index is None else default_index
    return _default_probabilities(P, horizons=int(h), default_index=d, initial_distribution=initial_distribution)


def maximum_chain_uniform_transition() -> tuple[Array, Array]:
    """Cadena de X_n=max(Y_1,...,Y_n), con Y_i uniforme en {-1,0,1}."""
    states = np.array([-1, 0, 1], dtype=int)
    P = np.array([[1 / 3, 1 / 3, 1 / 3], [0.0, 2 / 3, 1 / 3], [0.0, 0.0, 1.0]], dtype=float)
    return states, P


def simulate_brownian_motion(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    x0: float = 0.0,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simula movimiento Browniano por incrementos normales."""
    return _brownian_motion(T, n_steps, n_paths=n_paths, w0=x0, seed=seed)


def brownian_bridge_from_motion(t_grid: ArrayLike, w_paths: ArrayLike, T: float | None = None) -> Array:
    """Construye B_t = W_t - (t/T) W_T desde una trayectoria Browniana."""
    t = np.asarray(t_grid, dtype=float)
    w = np.asarray(w_paths, dtype=float)
    if T is None:
        T = float(t[-1])
    return w - (t / T)[None, :] * w[:, [-1]]


def brownian_bridge_midpoint(
    t_left: float,
    x_left: float,
    t_mid: float,
    t_right: float,
    x_right: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Sortea el punto intermedio de un puente Browniano condicionado."""
    if not t_left < t_mid < t_right:
        raise ValueError("se requiere t_left < t_mid < t_right")
    rng = np.random.default_rng() if rng is None else rng
    mean = ((t_right - t_mid) / (t_right - t_left)) * x_left + ((t_mid - t_left) / (t_right - t_left)) * x_right
    var = (t_right - t_mid) * (t_mid - t_left) / (t_right - t_left)
    return float(mean + math.sqrt(var) * rng.normal())


def simulate_correlated_brownian_2d(
    T: float,
    n_steps: int,
    rho: float,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Simula dos Brownianos correlacionados."""
    t, w1, w2 = _brownian_2d(T, n_steps, n_paths=n_paths, rho=rho, seed=seed)
    return t, np.stack([w1, w2], axis=1)


def simulate_poisson_interarrivals(rate: float, T: float, n_paths: int = 1, seed: int | None = None) -> list[Array]:
    """Simula tiempos de salto de Poisson usando esperas exponenciales."""
    rng = np.random.default_rng(seed)
    paths: list[Array] = []
    for _ in range(n_paths):
        jumps: list[float] = []
        current = 0.0
        while True:
            current += float(rng.exponential(1.0 / rate))
            if current > T:
                break
            jumps.append(current)
        paths.append(np.asarray(jumps, dtype=float))
    return paths


def poisson_counts_on_grid(arrivals: ArrayLike, t_grid: ArrayLike) -> Array:
    """Conteo acumulado de llegadas de Poisson sobre una malla."""
    return np.searchsorted(np.asarray(arrivals, dtype=float), np.asarray(t_grid, dtype=float), side="right")


def ito_integral_left(integrand_left: ArrayLike, brownian_paths: ArrayLike) -> Array:
    """Suma de Ito con puntos izquierdos."""
    x = np.asarray(integrand_left, dtype=float)
    w = np.asarray(brownian_paths, dtype=float)
    return np.sum(x * np.diff(w, axis=-1), axis=-1)


def simulate_integral_t_dW(T: float = 1.0, n_steps: int = 1000, n_paths: int = 10000, seed: int | None = None):
    """Simula int_0^T t dW_t y devuelve valores, media teorica, varianza teorica."""
    out = _simulate_ito_integrals(T, n_steps, n_paths, seed)
    return out["int_t_dW"], 0.0, float(out["theoretical_var_int_t_dW"])


def simulate_integral_W_dW(T: float = 1.0, n_steps: int = 1000, n_paths: int = 10000, seed: int | None = None):
    """Simula int W dW y devuelve suma de Ito e identidad 0.5(W_T^2-T)."""
    out = _simulate_ito_integrals(T, n_steps, n_paths, seed)
    return out["int_W_dW_left"], out["int_W_dW_identity"]


def solve_decay_sde_from_brownian(t_grid: ArrayLike, w_paths: ArrayLike) -> Array:
    """Solucion de dX=-Xdt+exp(-t)dW, X0=0: X_t=exp(-t)W_t."""
    return np.exp(-np.asarray(t_grid, dtype=float)) * np.asarray(w_paths, dtype=float)


def integral_w2_minus_t_identity(t: float, w_t: ArrayLike) -> Array:
    """Identidad int_0^t (W_s^2-s)dW_s = W_t^3/3 - t W_t."""
    w = np.asarray(w_t, dtype=float)
    return w**3 / 3.0 - t * w


def black_scholes_call(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    return black_scholes_price(S0, K, T, r, sigma, option="call")


def black_scholes_put(S0: float, K: float, r: float, sigma: float, T: float) -> float:
    return black_scholes_price(S0, K, T, r, sigma, option="put")


def black_scholes_put_time_dependent_vol(S0: float, K: float, r: float, integrated_variance: float, T: float) -> float:
    sigma_eff = math.sqrt(max(integrated_variance, 0.0) / T)
    return black_scholes_put(S0, K, r, sigma_eff, T)


def lognormal_terminal_time_dependent_vol(S0: float, r: float, integrated_variance: float, T: float, n_paths: int = 10000, seed: int | None = None) -> Array:
    rng = np.random.default_rng(seed)
    v = float(integrated_variance)
    z = rng.normal(size=n_paths)
    return S0 * np.exp(r * T - 0.5 * v + math.sqrt(v) * z)


def geometric_brownian_paths(S0: float, mu: float, sigma: float, T: float, n_steps: int, n_paths: int = 1, seed: int | None = None) -> tuple[Array, Array]:
    t, W = simulate_brownian_motion(T, n_steps, n_paths=n_paths, seed=seed)
    S = S0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * W)
    return t, S


def girsanov_density_constant_theta(w_T: ArrayLike, theta: float, T: float) -> Array:
    w = np.asarray(w_T, dtype=float)
    return np.exp(-theta * w - 0.5 * theta**2 * T)


def heston_call_mc(*args, **kwargs) -> dict[str, float]:
    """Wrapper de Heston que expone ``stderr`` ademas de ``standard_error``."""
    out = heston_call_monte_carlo(*args, **kwargs)
    stderr = float(out["standard_error"])
    return {"price": float(out["price"]), "stderr": stderr, "standard_error": stderr, "n_paths": float(kwargs.get("n_paths", 0.0))}


def vasicek_mean_var(t: ArrayLike, alpha: float, r_eq: float | None = None, sigma: float = 0.0, r0: float = 0.0, r_equilibrium: float | None = None) -> tuple[Array, Array]:
    eq = r_equilibrium if r_equilibrium is not None else r_eq
    if eq is None:
        raise ValueError("r_eq o r_equilibrium requerido")
    return vasicek_moments(t, alpha=alpha, r_equilibrium=float(eq), sigma=sigma, r0=r0)


def simulate_vasicek_exact(alpha: float, r_eq: float, sigma: float, r0: float, T: float, n_steps: int, n_paths: int = 1, seed: int | None = None) -> tuple[Array, Array]:
    return vasicek_exact_path(alpha, r_eq, sigma, r0, T, n_steps, n_paths=n_paths, seed=seed)


def fit_vasicek_mle(data: ArrayLike, dt: float, initial: tuple[float, float, float] | None = None):
    """Wrapper que anade la clave r_eq a la estimacion Vasicek."""
    out = _fit_vasicek_mle(data, dt, initial)
    if "r_equilibrium" in out and "r_eq" not in out:
        out = dict(out)
        out["r_eq"] = out["r_equilibrium"]
    return out


__all__ = [name for name in globals() if not name.startswith("_")]
