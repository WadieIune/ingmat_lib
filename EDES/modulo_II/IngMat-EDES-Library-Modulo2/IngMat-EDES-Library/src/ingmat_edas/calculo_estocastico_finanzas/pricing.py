"""Modelos financieros continuos: Black-Scholes, Heston y Vasicek."""

from __future__ import annotations

from math import erf, exp, log, sqrt

import numpy as np
from numpy.typing import ArrayLike

from ingmat_edas.sde import fit_vasicek_mle, vasicek_exact_path

Array = np.ndarray


def _norm_cdf(x: float | Array) -> float | Array:
    x_arr = np.asarray(x, dtype=float)
    out = 0.5 * (1.0 + np.vectorize(erf)(x_arr / np.sqrt(2.0)))
    if np.isscalar(x):
        return float(out)
    return out


def black_scholes_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option: str = 'call',
) -> float:
    """Precio Black-Scholes de una call o put europea sin dividendos."""
    if S0 <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError('S0, K, T y sigma deben ser positivos')
    d1 = (log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    if option.lower() == 'call':
        return float(S0 * _norm_cdf(d1) - K * exp(-r * T) * _norm_cdf(d2))
    if option.lower() == 'put':
        return float(K * exp(-r * T) * _norm_cdf(-d2) - S0 * _norm_cdf(-d1))
    raise ValueError("option debe ser 'call' o 'put'")


def heston_call_monte_carlo(
    S0: float = 100.0,
    V0: float = 0.10,
    K: float = 100.0,
    r: float = 0.01,
    rho: float = 0.50,
    a: float = 0.02,
    b: float = 0.03,
    sigma: float = 0.06,
    T: float = 1.0,
    n_steps: int = 200,
    n_paths: int = 20000,
    seed: int | None = None,
    full_truncation: bool = True,
) -> dict[str, float | Array]:
    """Valora una call europea con un esquema Euler para el modelo de Heston.

    La dinamica utilizada es
    ``dS = r S dt + sqrt(V) S dW1`` y
    ``dV = (a - b V) dt + sigma sqrt(V) dW2`` con correlacion ``rho``.
    """
    if S0 <= 0 or V0 < 0 or K <= 0 or T <= 0 or n_steps <= 0 or n_paths <= 0:
        raise ValueError('parametros positivos requeridos')
    if not -1.0 <= rho <= 1.0:
        raise ValueError('rho debe estar entre -1 y 1')
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    S = np.full(n_paths, S0, dtype=float)
    V = np.full(n_paths, V0, dtype=float)
    sqrt_dt = np.sqrt(dt)
    for _ in range(n_steps):
        z1 = rng.normal(size=n_paths)
        z2 = rng.normal(size=n_paths)
        e1 = z1
        e2 = rho * z1 + np.sqrt(max(0.0, 1.0 - rho**2)) * z2
        V_for_sqrt = np.maximum(V, 0.0) if full_truncation else V
        sqrt_V = np.sqrt(np.maximum(V_for_sqrt, 0.0))
        S = S + r * S * dt + sqrt_V * S * sqrt_dt * e1
        V = V + (a - b * V_for_sqrt) * dt + sigma * sqrt_V * sqrt_dt * e2
        if full_truncation:
            V = np.maximum(V, 0.0)
    payoff = np.maximum(S - K, 0.0)
    discounted = np.exp(-r * T) * payoff
    return {
        'price': float(np.mean(discounted)),
        'standard_error': float(np.std(discounted, ddof=1) / np.sqrt(n_paths)),
        'S_T': S,
        'V_T': V,
        'discounted_payoff': discounted,
    }


def vasicek_exact_path_finance(
    alpha: float,
    r_equilibrium: float,
    sigma: float,
    r0: float,
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Alias financiero de la simulacion exacta de Vasicek/OU."""
    return vasicek_exact_path(alpha, r_equilibrium, sigma, r0, T, n_steps, n_paths, seed)


def vasicek_fit_mle_finance(data: ArrayLike, dt: float, initial: tuple[float, float, float] | None = None):
    """Alias de ajuste Vasicek por maxima verosimilitud."""
    return fit_vasicek_mle(data, dt, initial)
