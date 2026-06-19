from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class PortfolioPoint:
    """Punto de cartera en el plano riesgo-rendimiento."""

    weights: np.ndarray
    expected_return: float
    volatility: float
    variance: float


def _as_vector(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} no puede estar vacio.")
    return arr


def _as_square_matrix(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} debe ser una matriz cuadrada.")
    return arr


def covariance_from_vol_corr(
    volatilities: ArrayLike,
    correlations: list[tuple[int, int, float]] | None = None,
    corr_matrix: ArrayLike | None = None,
) -> np.ndarray:
    """Construye una matriz de covarianzas desde volatilidades y correlaciones.

    ``correlations`` admite tuplas ``(i, j, rho_ij)`` con indices base cero, como en
    los notebooks de cartera. Alternativamente, puede pasarse una matriz completa
    de correlaciones mediante ``corr_matrix``.
    """
    vols = _as_vector(volatilities, "volatilities")
    if np.any(vols < 0):
        raise ValueError("Las volatilidades deben ser no negativas.")
    n = vols.size
    if corr_matrix is None:
        corr = np.eye(n)
        if correlations is not None:
            for i, j, rho in correlations:
                if not (0 <= i < n and 0 <= j < n):
                    raise IndexError("Indice de correlacion fuera de rango.")
                corr[i, j] = corr[j, i] = float(rho)
    else:
        corr = _as_square_matrix(corr_matrix, "corr_matrix")
        if corr.shape != (n, n):
            raise ValueError("corr_matrix debe tener dimension compatible con volatilities.")
    return np.outer(vols, vols) * corr


def portfolio_return(weights: ArrayLike, expected_returns: ArrayLike) -> float:
    """Rendimiento esperado de una cartera."""
    w = _as_vector(weights, "weights")
    m = _as_vector(expected_returns, "expected_returns")
    if w.size != m.size:
        raise ValueError("weights y expected_returns deben tener la misma longitud.")
    return float(w @ m)


def portfolio_variance(weights: ArrayLike, covariance: ArrayLike) -> float:
    """Varianza de una cartera."""
    w = _as_vector(weights, "weights")
    c = _as_square_matrix(covariance, "covariance")
    if c.shape[0] != w.size:
        raise ValueError("Dimension incompatible entre weights y covariance.")
    return float(w @ c @ w.T)


def portfolio_volatility(weights: ArrayLike, covariance: ArrayLike) -> float:
    """Volatilidad/desviacion tipica de una cartera."""
    return math.sqrt(max(portfolio_variance(weights, covariance), 0.0))


def portfolio_point(weights: ArrayLike, expected_returns: ArrayLike, covariance: ArrayLike) -> PortfolioPoint:
    """Resume pesos, rendimiento, varianza y volatilidad."""
    w = _as_vector(weights, "weights")
    var = portfolio_variance(w, covariance)
    return PortfolioPoint(weights=w, expected_return=portfolio_return(w, expected_returns), volatility=math.sqrt(max(var, 0.0)), variance=var)


def lagrange_quadratic(covariance: ArrayLike, constraints_matrix: ArrayLike, constraints_values: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Resuelve ``min 1/2 x'C x`` sujeto a ``B x = b``.

    Devuelve ``(x_opt, lambda_opt)``. Es la version matricial usada en los
    notebooks para problemas cuadraticos con restricciones lineales.
    """
    c = _as_square_matrix(covariance, "covariance")
    bmat = np.asarray(constraints_matrix, dtype=float)
    bvec = np.asarray(constraints_values, dtype=float).reshape(-1, 1)
    if bmat.ndim != 2 or bmat.shape[1] != c.shape[0]:
        raise ValueError("constraints_matrix debe tener forma (k, n).")
    if bvec.shape[0] != bmat.shape[0]:
        raise ValueError("constraints_values debe tener k elementos.")
    k, n = bmat.shape
    system = np.block([[c, bmat.T], [bmat, np.zeros((k, k))]])
    rhs = np.vstack([np.zeros((n, 1)), bvec])
    sol = np.linalg.solve(system, rhs)
    return sol[:n, 0], sol[n:, 0]


def global_minimum_variance(covariance: ArrayLike, expected_returns: ArrayLike | None = None) -> PortfolioPoint | np.ndarray:
    """Cartera global de minima varianza con ``sum(w)=1``.

    Si se proporcionan rendimientos esperados, devuelve un ``PortfolioPoint``;
    en caso contrario devuelve solo el vector de pesos.
    """
    c = _as_square_matrix(covariance, "covariance")
    ones = np.ones(c.shape[0])
    inv_c_ones = np.linalg.solve(c, ones)
    denom = float(ones @ inv_c_ones)
    if abs(denom) < 1e-15:
        raise ValueError("Denominador numericamente nulo.")
    w = inv_c_ones / denom
    if expected_returns is None:
        return w
    return portfolio_point(w, expected_returns, c)


def minimum_variance_for_target_return(
    covariance: ArrayLike,
    expected_returns: ArrayLike,
    target_return: float,
) -> PortfolioPoint:
    """Cartera de minima varianza con rendimiento objetivo y ``sum(w)=1``."""
    c = _as_square_matrix(covariance, "covariance")
    m = _as_vector(expected_returns, "expected_returns")
    if m.size != c.shape[0]:
        raise ValueError("Dimension incompatible entre expected_returns y covariance.")
    bmat = np.vstack([m, np.ones_like(m)])
    bvec = np.array([target_return, 1.0])
    w, _ = lagrange_quadratic(c, bmat, bvec)
    return portfolio_point(w, m, c)


def efficient_frontier(
    covariance: ArrayLike,
    expected_returns: ArrayLike,
    target_returns: ArrayLike | None = None,
    num_points: int = 50,
) -> list[PortfolioPoint]:
    """Frontera eficiente parametricamente por rendimientos objetivo."""
    m = _as_vector(expected_returns, "expected_returns")
    if target_returns is None:
        if num_points < 2:
            raise ValueError("num_points debe ser >= 2.")
        target_returns = np.linspace(float(np.min(m)), float(np.max(m)), int(num_points))
    return [minimum_variance_for_target_return(covariance, m, float(mu)) for mu in np.asarray(target_returns, dtype=float)]


def tangency_portfolio(covariance: ArrayLike, expected_returns: ArrayLike, risk_free_rate: float) -> PortfolioPoint:
    """Cartera tangente/CMP que maximiza la pendiente de la CML.

    Usa ``w proportional C^{-1}(m-r_f 1)`` y normaliza para que ``sum(w)=1``.
    """
    c = _as_square_matrix(covariance, "covariance")
    m = _as_vector(expected_returns, "expected_returns")
    if m.size != c.shape[0]:
        raise ValueError("Dimension incompatible entre expected_returns y covariance.")
    excess = m - float(risk_free_rate)
    raw = np.linalg.solve(c, excess)
    denom = float(np.sum(raw))
    if abs(denom) < 1e-15:
        raise ValueError("No se puede normalizar la cartera tangente: suma nula.")
    w = raw / denom
    return portfolio_point(w, m, c)


def tangency_portfolios(covariance: ArrayLike, expected_returns: ArrayLike, risk_free_rates: ArrayLike) -> list[PortfolioPoint]:
    """Carteras tangentes para varios niveles de tasa libre de riesgo."""
    rates = _as_vector(risk_free_rates, "risk_free_rates")
    return [tangency_portfolio(covariance, expected_returns, float(rf)) for rf in rates]


def capital_market_line(volatility: ArrayLike, market_return: float, market_volatility: float, risk_free_rate: float) -> np.ndarray:
    """Rendimiento de la CML para una volatilidad dada."""
    if market_volatility <= 0:
        raise ValueError("market_volatility debe ser positiva.")
    sigma = np.asarray(volatility, dtype=float)
    return risk_free_rate + (market_return - risk_free_rate) / market_volatility * sigma


def capm_expected_return(beta: ArrayLike, risk_free_rate: float, market_return: float) -> np.ndarray:
    """Security Market Line: ``E[R_i]=r_f+beta_i(E[R_M]-r_f)``."""
    return risk_free_rate + np.asarray(beta, dtype=float) * (market_return - risk_free_rate)


def beta_from_returns(asset_returns: ArrayLike, market_returns: ArrayLike) -> float:
    """Beta empirica de un activo frente al mercado."""
    r = _as_vector(asset_returns, "asset_returns")
    m = _as_vector(market_returns, "market_returns")
    if r.size != m.size:
        raise ValueError("asset_returns y market_returns deben tener la misma longitud.")
    var_m = float(np.var(m, ddof=1))
    if var_m <= 0:
        raise ValueError("La varianza del mercado debe ser positiva.")
    return float(np.cov(r, m, ddof=1)[0, 1] / var_m)


def beta_from_covariance(asset_market_covariance: float, market_variance: float) -> float:
    """Beta a partir de covarianza activo-mercado y varianza de mercado."""
    if market_variance <= 0:
        raise ValueError("market_variance debe ser positiva.")
    return float(asset_market_covariance / market_variance)
