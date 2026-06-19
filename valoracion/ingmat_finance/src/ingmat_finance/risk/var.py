from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def _as_1d(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("La muestra no puede estar vacia.")
    return arr


def returns_from_values(values: ArrayLike, current_value: float | None = None) -> np.ndarray:
    """Convierte valores futuros de cartera en rendimientos simples.

    Si `current_value` es None se calculan rendimientos entre observaciones consecutivas.
    Si se proporciona, se calcula V_future/current_value - 1 para cada escenario.
    """
    v = _as_1d(values)
    if current_value is None:
        return v[1:] / v[:-1] - 1.0
    return v / current_value - 1.0


def historical_var(returns: ArrayLike, alpha: float = 0.95, value: float = 1.0, method: str = "definition") -> tuple[float, float]:
    """VaR historico como perdida positiva.

    Returns
    -------
    (var_return, var_amount)
    """
    r = np.sort(_as_1d(returns))
    tail_prob = 1.0 - alpha
    if method == "definition":
        k = max(0, math.ceil(tail_prob * r.size) - 1)
        q = r[k]
    else:
        q = float(np.quantile(r, tail_prob, method="linear"))
    var_ret = max(-q, 0.0)
    return var_ret, value * var_ret


def historical_expected_shortfall(returns: ArrayLike, alpha: float = 0.95, value: float = 1.0, method: str = "definition") -> tuple[float, float]:
    """Expected Shortfall/TailVaR historico como perdida positiva."""
    r = np.sort(_as_1d(returns))
    tail_prob = 1.0 - alpha
    if method == "definition":
        k = max(1, math.ceil(tail_prob * r.size))
        tail = r[:k]
    else:
        q = float(np.quantile(r, tail_prob, method="linear"))
        tail = r[r <= q]
    es_ret = max(-float(np.mean(tail)), 0.0)
    return es_ret, value * es_ret


def normal_var_es(mu: float, sigma: float, alpha: float = 0.95, value: float = 1.0) -> tuple[float, float, float, float]:
    """VaR y ES para rendimientos N(mu, sigma).

    Devuelve `(var_return, es_return, var_amount, es_amount)`.
    """
    z_left = stats.norm.ppf(1.0 - alpha)
    q = mu + sigma * z_left
    var_ret = max(-q, 0.0)
    es_ret = max(-mu + sigma * stats.norm.pdf(z_left) / (1.0 - alpha), 0.0)
    return var_ret, es_ret, value * var_ret, value * es_ret


def student_t_var_es(mu: float, sigma: float, df: float, alpha: float = 0.95, value: float = 1.0) -> tuple[float, float, float, float]:
    """VaR y ES para una t de Student tipificada con desviacion tipica sigma."""
    if df <= 2:
        raise ValueError("df debe ser > 2 para tener varianza finita.")
    q_raw = stats.t.ppf(1.0 - alpha, df)
    scale = math.sqrt((df - 2.0) / df)
    q = mu + sigma * scale * q_raw
    var_ret = max(-q, 0.0)
    pdf = stats.t.pdf(q_raw, df)
    es_std = scale * (pdf * (df + q_raw**2) / ((df - 1.0) * (1.0 - alpha)))
    es_ret = max(-mu + sigma * es_std, 0.0)
    return var_ret, es_ret, value * var_ret, value * es_ret


def monte_carlo_var_es(pnl: ArrayLike, alpha: float = 0.95, method: str = "definition") -> tuple[float, float]:
    """VaR y ES a partir de una muestra de P&L. Perdidas positivas."""
    pnl = np.sort(_as_1d(pnl))
    tail_prob = 1.0 - alpha
    if method == "definition":
        k = max(1, math.ceil(tail_prob * pnl.size))
        var = max(-pnl[k - 1], 0.0)
        es = max(-float(np.mean(pnl[:k])), 0.0)
    else:
        q = float(np.quantile(pnl, tail_prob, method="linear"))
        var = max(-q, 0.0)
        es = max(-float(np.mean(pnl[pnl <= q])), 0.0)
    return var, es


def ewma_volatility(returns: ArrayLike, lam: float = 0.94, annualization: int | None = None) -> float:
    """Volatilidad EWMA. Si annualization se informa, devuelve volatilidad anualizada."""
    r = _as_1d(returns)
    weights = (1.0 - lam) * lam ** np.arange(r.size - 1, -1, -1)
    weights = weights / weights.sum()
    var = float(np.sum(weights * (r - np.sum(weights * r)) ** 2))
    vol = math.sqrt(var)
    return vol * math.sqrt(annualization) if annualization else vol


def delta_normal_var(position_values: ArrayLike, annual_vols: ArrayLike, correlation: ArrayLike, alpha: float = 0.95, horizon_days: int = 1, trading_days: int = 252) -> float:
    """VaR delta-normal de una cartera lineal.

    `position_values` son exposiciones monetarias firmadas. `annual_vols` son volatilidades anuales de rendimientos.
    """
    values = np.asarray(position_values, dtype=float).reshape(-1)
    vols = np.asarray(annual_vols, dtype=float).reshape(-1)
    corr = np.asarray(correlation, dtype=float)
    if values.size != vols.size or corr.shape != (values.size, values.size):
        raise ValueError("Dimensiones incompatibles entre posiciones, volatilidades y correlacion.")
    vols_h = vols * math.sqrt(horizon_days / trading_days)
    cov = np.outer(vols_h, vols_h) * corr
    pnl_var = float(values @ cov @ values)
    return stats.norm.ppf(alpha) * math.sqrt(max(pnl_var, 0.0))


def delta_gamma_var_one_factor(
    spot: float,
    delta_total: float,
    gamma_total: float,
    annual_vol: float,
    alpha: float = 0.95,
    horizon_days: int = 1,
    trading_days: int = 252,
) -> float:
    """VaR delta-gamma de un derivado sobre un unico subyacente.

    `delta_total` y `gamma_total` deben incluir numero de contratos.
    """
    shock = stats.norm.ppf(alpha) * annual_vol * math.sqrt(horizon_days / trading_days) * spot
    pnl_up = delta_total * shock + 0.5 * gamma_total * shock**2
    pnl_down = delta_total * (-shock) + 0.5 * gamma_total * shock**2
    return max(-min(pnl_up, pnl_down), 0.0)


def component_var_delta_normal(position_values: ArrayLike, annual_vols: ArrayLike, correlation: ArrayLike, alpha: float = 0.95, horizon_days: int = 1, trading_days: int = 252) -> np.ndarray:
    """Component VaR bajo delta-normal por Euler."""
    values = np.asarray(position_values, dtype=float).reshape(-1)
    vols = np.asarray(annual_vols, dtype=float).reshape(-1)
    corr = np.asarray(correlation, dtype=float)
    vols_h = vols * math.sqrt(horizon_days / trading_days)
    cov = np.outer(vols_h, vols_h) * corr
    sigma_p = math.sqrt(float(values @ cov @ values))
    if sigma_p == 0:
        return np.zeros_like(values)
    marginal = (cov @ values) / sigma_p
    return stats.norm.ppf(alpha) * values * marginal
