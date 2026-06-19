from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike


def _as_1d(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} no puede estar vacio.")
    return arr


def _as_square(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} debe ser una matriz cuadrada.")
    return arr


def covariance_from_vol_correlation(vols: ArrayLike, correlation: ArrayLike | None = None) -> np.ndarray:
    """Construye matriz de covarianzas a partir de volatilidades y correlaciones."""
    v = _as_1d(vols, "vols")
    if correlation is None:
        corr = np.eye(v.size)
    else:
        corr = _as_square(correlation, "correlation")
        if corr.shape != (v.size, v.size):
            raise ValueError("Dimensiones incompatibles entre vols y correlation.")
    return np.outer(v, v) * corr


def covariance_from_rho_tuples(vols: ArrayLike, rho: list[tuple[int, int, float]]) -> np.ndarray:
    """Construye covarianzas desde tuplas `(i, j, rho_ij)` como en los notebooks."""
    v = _as_1d(vols, "vols")
    corr = np.eye(v.size)
    for i, j, r in rho:
        corr[i, j] = corr[j, i] = r
    return covariance_from_vol_correlation(v, corr)


def portfolio_return(weights: ArrayLike, expected_returns: ArrayLike) -> float:
    w = _as_1d(weights, "weights")
    m = _as_1d(expected_returns, "expected_returns")
    if w.size != m.size:
        raise ValueError("weights y expected_returns tienen dimensiones incompatibles.")
    return float(w @ m)


def portfolio_variance(weights: ArrayLike, covariance: ArrayLike) -> float:
    w = _as_1d(weights, "weights")
    c = _as_square(covariance, "covariance")
    if c.shape[0] != w.size:
        raise ValueError("weights y covariance tienen dimensiones incompatibles.")
    return float(w @ c @ w.T)


def portfolio_volatility(weights: ArrayLike, covariance: ArrayLike) -> float:
    return math.sqrt(max(portfolio_variance(weights, covariance), 0.0))


def lagrange_quadratic(covariance: ArrayLike, constraints_matrix: ArrayLike, constraints_values: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Resuelve `min x C x'` sujeto a `B x = b`.

    Equivale al codigo general de multiplicadores de Lagrange de los Temas 8-10.
    Devuelve `(x_opt, lambda_opt)`.
    """
    c = _as_square(covariance, "covariance")
    bmat = np.asarray(constraints_matrix, dtype=float)
    bvec = np.asarray(constraints_values, dtype=float).reshape(-1)
    if bmat.ndim != 2 or bmat.shape[1] != c.shape[0] or bmat.shape[0] != bvec.size:
        raise ValueError("Dimensiones incompatibles en B, b y covariance.")
    inv_c = np.linalg.inv(c)
    aux = bmat @ inv_c @ bmat.T
    lambda_star = 2.0 * bvec @ np.linalg.inv(aux)
    x_star = (lambda_star / 2.0) @ bmat @ inv_c
    return np.asarray(x_star, dtype=float).reshape(-1), np.asarray(lambda_star, dtype=float).reshape(-1)


@dataclass(frozen=True)
class PortfolioPoint:
    weights: np.ndarray
    expected_return: float
    volatility: float
    variance: float


def global_minimum_variance(covariance: ArrayLike, expected_returns: ArrayLike | None = None) -> PortfolioPoint:
    """Cartera global de minima varianza con suma de pesos igual a 1."""
    c = _as_square(covariance, "covariance")
    ones = np.ones(c.shape[0])
    inv_c = np.linalg.inv(c)
    weights = ones @ inv_c / (ones @ inv_c @ ones.T)
    variance = portfolio_variance(weights, c)
    ret = float("nan") if expected_returns is None else portfolio_return(weights, expected_returns)
    return PortfolioPoint(weights=weights, expected_return=ret, volatility=math.sqrt(max(variance, 0.0)), variance=variance)


def minimum_variance_for_return(covariance: ArrayLike, expected_returns: ArrayLike, target_return: float) -> PortfolioPoint:
    """Cartera de minima varianza para un rendimiento esperado prefijado."""
    c = _as_square(covariance, "covariance")
    m = _as_1d(expected_returns, "expected_returns")
    if m.size != c.shape[0]:
        raise ValueError("expected_returns y covariance tienen dimensiones incompatibles.")
    bmat = np.vstack([m, np.ones(m.size)])
    bvec = np.array([target_return, 1.0])
    weights, _ = lagrange_quadratic(c, bmat, bvec)
    variance = portfolio_variance(weights, c)
    return PortfolioPoint(weights=weights, expected_return=portfolio_return(weights, m), volatility=math.sqrt(max(variance, 0.0)), variance=variance)


def efficient_frontier(
    covariance: ArrayLike,
    expected_returns: ArrayLike,
    n_points: int = 50,
    return_min: float | None = None,
    return_max: float | None = None,
) -> list[PortfolioPoint]:
    """Frontera eficiente analitica sin restricciones de no-negatividad."""
    m = _as_1d(expected_returns, "expected_returns")
    if n_points < 2:
        raise ValueError("n_points debe ser >= 2.")
    lo = float(np.min(m) if return_min is None else return_min)
    hi = float(np.max(m) if return_max is None else return_max)
    targets = np.linspace(lo, hi, n_points)
    return [minimum_variance_for_return(covariance, m, float(mu)) for mu in targets]


def tangency_portfolio(covariance: ArrayLike, expected_returns: ArrayLike, risk_free_rate: float) -> PortfolioPoint:
    """Cartera tangente/Cartera de Mercado del CAPM.

    Pesos: `(m-r_f 1) C^{-1} / [(m-r_f 1) C^{-1} 1']`.
    """
    c = _as_square(covariance, "covariance")
    m = _as_1d(expected_returns, "expected_returns")
    if m.size != c.shape[0]:
        raise ValueError("expected_returns y covariance tienen dimensiones incompatibles.")
    excess = m - risk_free_rate
    inv_c = np.linalg.inv(c)
    raw = excess @ inv_c
    denom = raw @ np.ones(m.size)
    if abs(denom) < 1e-15:
        raise ValueError("No se puede normalizar la cartera tangente; denominador cercano a cero.")
    weights = raw / denom
    variance = portfolio_variance(weights, c)
    return PortfolioPoint(weights=weights, expected_return=portfolio_return(weights, m), volatility=math.sqrt(max(variance, 0.0)), variance=variance)


def capital_market_line(risk: ArrayLike, risk_free_rate: float, market_return: float, market_volatility: float) -> np.ndarray:
    """Recta de Mercado de Capitales: `mu = r_f + [(mu_M-r_f)/sigma_M] sigma`."""
    if market_volatility <= 0:
        raise ValueError("market_volatility debe ser positivo.")
    sigma = np.asarray(risk, dtype=float)
    return risk_free_rate + ((market_return - risk_free_rate) / market_volatility) * sigma


def capm_expected_return(beta: ArrayLike, risk_free_rate: float, market_return: float) -> np.ndarray:
    """Security Market Line: `E[R_i]=r_f+beta_i(E[R_M]-r_f)`."""
    return risk_free_rate + np.asarray(beta, dtype=float) * (market_return - risk_free_rate)


def beta_from_covariance(asset_market_covariance: ArrayLike, market_variance: float) -> np.ndarray:
    """Beta de activos a partir de covarianza con mercado y varianza del mercado."""
    if market_variance <= 0:
        raise ValueError("market_variance debe ser positiva.")
    return np.asarray(asset_market_covariance, dtype=float) / market_variance
