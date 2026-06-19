from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike


def _returns(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("La muestra no puede estar vacia.")
    return arr


def equity_curve(returns: ArrayLike, initial_value: float = 1.0) -> np.ndarray:
    """Curva de patrimonio acumulando rendimientos simples."""
    r = _returns(returns)
    return initial_value * np.cumprod(1.0 + r)


def annualized_return(returns: ArrayLike, periods_per_year: int = 252) -> float:
    r = _returns(returns)
    total = float(np.prod(1.0 + r))
    years = r.size / periods_per_year
    return total ** (1.0 / years) - 1.0


def annualized_volatility(returns: ArrayLike, periods_per_year: int = 252, ddof: int = 1) -> float:
    return float(np.std(_returns(returns), ddof=ddof) * math.sqrt(periods_per_year))


def sharpe_ratio(returns: ArrayLike, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Ratio de Sharpe anualizado con tipo libre de riesgo anual."""
    r = _returns(returns)
    rf_periodic = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_periodic
    vol = np.std(excess, ddof=1)
    return float(np.mean(excess) / vol * math.sqrt(periods_per_year)) if vol > 0 else float("nan")


def max_drawdown(returns: ArrayLike) -> float:
    """Maximo drawdown como cantidad positiva."""
    curve = equity_curve(returns)
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1.0
    return float(-np.min(dd))


def calmar_ratio(returns: ArrayLike, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    dd = max_drawdown(returns)
    if dd == 0:
        return float("nan")
    return float((annualized_return(returns, periods_per_year) - risk_free_rate) / dd)


def tracking_error(returns: ArrayLike, benchmark_returns: ArrayLike, periods_per_year: int = 252) -> float:
    r = _returns(returns)
    b = _returns(benchmark_returns)
    if r.shape != b.shape:
        raise ValueError("returns y benchmark_returns deben tener la misma forma.")
    return float(np.std(r - b, ddof=1) * math.sqrt(periods_per_year))


def information_ratio(returns: ArrayLike, benchmark_returns: ArrayLike, periods_per_year: int = 252) -> float:
    te = tracking_error(returns, benchmark_returns, periods_per_year)
    if te == 0:
        return float("nan")
    active_ann = annualized_return(returns, periods_per_year) - annualized_return(benchmark_returns, periods_per_year)
    return float(active_ann / te)
