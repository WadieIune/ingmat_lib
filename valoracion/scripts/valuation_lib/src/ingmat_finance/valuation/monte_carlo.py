from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike
from .payoffs import call_payoff, put_payoff


def simulate_gbm_terminal(
    spot: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    n_sims: int = 10000,
    seed: int | None = None,
) -> np.ndarray:
    """Simula S_T bajo medida neutral al riesgo."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_sims)
    return spot * np.exp((rate - dividend_yield - 0.5 * volatility**2) * expiry + volatility * math.sqrt(expiry) * z)


def price_european_mc(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    n_sims: int = 100000,
    seed: int | None = None,
) -> tuple[float, float]:
    """Precio Monte Carlo y error estandar de una opcion europea."""
    st = simulate_gbm_terminal(spot, rate, expiry, volatility, dividend_yield, n_sims, seed)
    payoff = call_payoff(st, strike) if option_type.lower()[0] == "c" else put_payoff(st, strike)
    discounted = math.exp(-rate * expiry) * payoff
    return float(np.mean(discounted)), float(np.std(discounted, ddof=1) / math.sqrt(n_sims))


def correlated_normals(correlation: ArrayLike, n_sims: int, seed: int | None = None) -> np.ndarray:
    """Genera normales correlacionadas mediante Cholesky."""
    corr = np.asarray(correlation, dtype=float)
    chol = np.linalg.cholesky(corr)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_sims, corr.shape[0]))
    return z @ chol.T


def simulate_normal_returns(vols: ArrayLike, correlation: ArrayLike, horizon_days: int = 1, trading_days: int = 252, n_sims: int = 10000, seed: int | None = None) -> np.ndarray:
    """Simula rendimientos normales correlacionados con volatilidades anuales."""
    vols = np.asarray(vols, dtype=float)
    z = correlated_normals(correlation, n_sims=n_sims, seed=seed)
    return z * vols * math.sqrt(horizon_days / trading_days)
