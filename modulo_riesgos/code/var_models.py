"""Value at Risk and Expected Shortfall examples.

The functions in this module are intended for teaching and prototyping:
- log returns,
- historical VaR and ES,
- exponentially weighted historical VaR,
- parametric variance-covariance VaR,
- Monte Carlo VaR with Cholesky/covariance,
- simple backtesting and Basel traffic-light classification.

Conventions
-----------
- P&L is positive for gains and negative for losses.
- VaR and ES are returned as positive loss amounts.
- confidence=0.99 means a 99% VaR, i.e. a 1% left-tail P&L quantile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional
import math

import numpy as np
import pandas as pd
from scipy.stats import norm, chi2


@dataclass(frozen=True)
class BacktestSummary:
    observations: int
    exceptions: int
    expected_exceptions: float
    exception_rate: float
    traffic_light: str
    kupiec_lr: float
    kupiec_pvalue: float


def log_returns(prices: pd.DataFrame | pd.Series, periods: int = 1) -> pd.DataFrame | pd.Series:
    """Continuous returns ln(P_t/P_{t-periods})."""
    if (prices <= 0).any().any() if isinstance(prices, pd.DataFrame) else (prices <= 0).any():
        raise ValueError("All prices must be positive to compute log returns.")
    return np.log(prices / prices.shift(periods)).dropna()


def simple_returns(prices: pd.DataFrame | pd.Series, periods: int = 1) -> pd.DataFrame | pd.Series:
    """Discrete returns P_t/P_{t-periods}-1."""
    return prices.pct_change(periods).dropna()


def _to_series(weights: pd.Series | Dict[str, float] | Iterable[float], columns: Iterable[str]) -> pd.Series:
    columns_list = list(columns)
    if isinstance(weights, pd.Series):
        return weights.reindex(columns_list).astype(float)
    if isinstance(weights, dict):
        return pd.Series(weights, index=columns_list, dtype=float)
    return pd.Series(list(weights), index=columns_list, dtype=float)


def portfolio_pnl_from_returns(
    returns: pd.DataFrame,
    weights: pd.Series | Dict[str, float] | Iterable[float],
    portfolio_value: float = 1.0,
) -> pd.Series:
    """P&L series for a linear portfolio from asset returns and weights."""
    w = _to_series(weights, returns.columns)
    if w.isna().any():
        raise ValueError("Weights must be provided for all return columns.")
    portfolio_returns = returns.dot(w)
    return portfolio_value * portfolio_returns


def historical_var(pnl: pd.Series | np.ndarray, confidence: float = 0.99) -> float:
    """Historical VaR from a P&L vector."""
    arr = np.asarray(pnl, dtype=float)
    losses = -arr
    var = np.quantile(losses, confidence)
    return float(max(0.0, var))


def expected_shortfall(pnl: pd.Series | np.ndarray, confidence: float = 0.99) -> float:
    """Historical Expected Shortfall from a P&L vector."""
    arr = np.asarray(pnl, dtype=float)
    losses = -arr
    var = np.quantile(losses, confidence)
    tail = losses[losses >= var]
    if tail.size == 0:
        return float(max(0.0, var))
    return float(max(0.0, tail.mean()))


def exp_decay_weights(n: int, lambda_decay: float = 0.97) -> np.ndarray:
    """Chronological exponential weights: oldest to newest.

    The newest observation has the largest weight.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if not 0.0 < lambda_decay < 1.0:
        raise ValueError("lambda_decay must be between 0 and 1.")
    powers = np.arange(n - 1, -1, -1, dtype=float)
    weights = (1.0 - lambda_decay) * (lambda_decay ** powers)
    weights /= weights.sum()
    return weights


def weighted_quantile(values: np.ndarray, quantile: float, sample_weight: np.ndarray) -> float:
    """Weighted quantile for one-dimensional arrays."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    if values.ndim != 1 or weights.ndim != 1 or values.size != weights.size:
        raise ValueError("values and sample_weight must be one-dimensional arrays of equal length.")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1.")
    sorter = np.argsort(values)
    sorted_values = values[sorter]
    sorted_weights = weights[sorter]
    cumulative = np.cumsum(sorted_weights)
    cumulative /= cumulative[-1]
    return float(sorted_values[np.searchsorted(cumulative, quantile, side="left")])


def weighted_historical_var(
    pnl: pd.Series | np.ndarray,
    confidence: float = 0.99,
    lambda_decay: float = 0.97,
) -> float:
    """Exponentially weighted historical VaR."""
    arr = np.asarray(pnl, dtype=float)
    losses = -arr
    weights = exp_decay_weights(len(losses), lambda_decay=lambda_decay)
    var = weighted_quantile(losses, confidence, weights)
    return float(max(0.0, var))


def weighted_expected_shortfall(
    pnl: pd.Series | np.ndarray,
    confidence: float = 0.99,
    lambda_decay: float = 0.97,
) -> float:
    """Weighted Expected Shortfall using weighted tail average."""
    arr = np.asarray(pnl, dtype=float)
    losses = -arr
    weights = exp_decay_weights(len(losses), lambda_decay=lambda_decay)
    var = weighted_quantile(losses, confidence, weights)
    mask = losses >= var
    if not np.any(mask):
        return float(max(0.0, var))
    es = np.average(losses[mask], weights=weights[mask])
    return float(max(0.0, es))


def parametric_var_cov(
    returns: pd.DataFrame,
    weights: pd.Series | Dict[str, float] | Iterable[float],
    portfolio_value: float = 1.0,
    confidence: float = 0.99,
    horizon_days: float = 1.0,
    include_mean: bool = True,
) -> float:
    """Variance-covariance VaR for a linear portfolio.

    weights are portfolio weights. Currency exposures are weights*portfolio_value.
    """
    w = _to_series(weights, returns.columns)
    exposures = w.values * portfolio_value
    mu = returns.mean().values
    cov = returns.cov().values
    h = horizon_days
    mean_pnl = float(exposures @ mu * h) if include_mean else 0.0
    std_pnl = float(math.sqrt(exposures @ cov @ exposures * h))
    left_q = mean_pnl + norm.ppf(1.0 - confidence) * std_pnl
    return float(max(0.0, -left_q))


def parametric_var_from_pnl(
    pnl: pd.Series | np.ndarray,
    confidence: float = 0.99,
    horizon_days: float = 1.0,
    include_mean: bool = True,
) -> float:
    """Parametric VaR from a P&L vector assuming normality."""
    arr = np.asarray(pnl, dtype=float)
    mu = float(arr.mean()) * horizon_days if include_mean else 0.0
    sigma = float(arr.std(ddof=1)) * math.sqrt(horizon_days)
    left_q = mu + norm.ppf(1.0 - confidence) * sigma
    return float(max(0.0, -left_q))


def monte_carlo_var(
    returns: pd.DataFrame,
    weights: pd.Series | Dict[str, float] | Iterable[float],
    portfolio_value: float = 1.0,
    confidence: float = 0.99,
    horizon_days: float = 1.0,
    n_sims: int = 100_000,
    seed: Optional[int] = 1234,
    distribution: str = "normal",
    t_df: int = 5,
) -> Dict[str, float]:
    """Monte Carlo VaR/ES for a linear portfolio.

    distribution can be 'normal' or 'student'. Student shocks are scaled to have
    approximately the sample covariance when t_df > 2.
    """
    w = _to_series(weights, returns.columns)
    exposures = w.values * portfolio_value
    mu = returns.mean().values * horizon_days
    cov = returns.cov().values * horizon_days
    rng = np.random.default_rng(seed)

    distribution = distribution.lower()
    if distribution == "normal":
        simulated_returns = rng.multivariate_normal(mu, cov, size=n_sims)
    elif distribution in {"student", "t"}:
        if t_df <= 2:
            raise ValueError("t_df must be greater than 2 for finite variance.")
        z = rng.multivariate_normal(np.zeros(len(mu)), cov, size=n_sims)
        chi = rng.chisquare(t_df, size=n_sims)
        # Standard multivariate t has variance df/(df-2). Rescale to target cov.
        simulated_returns = mu + z / np.sqrt(chi[:, None] / t_df) * math.sqrt((t_df - 2) / t_df)
    else:
        raise ValueError("distribution must be 'normal' or 'student'.")

    pnl = simulated_returns @ exposures
    var = historical_var(pnl, confidence)
    es = expected_shortfall(pnl, confidence)
    return {"VaR": var, "ES": es, "mean_pnl": float(pnl.mean()), "std_pnl": float(pnl.std(ddof=1))}


def basel_traffic_light(exceptions: int) -> str:
    """Basel-style traffic light for 250 observations at 99% VaR."""
    if exceptions <= 4:
        return "green"
    if exceptions <= 9:
        return "yellow"
    return "red"


def kupiec_pof_test(exceptions: int, observations: int, confidence: float = 0.99) -> tuple[float, float]:
    """Kupiec unconditional coverage likelihood-ratio test."""
    if observations <= 0:
        raise ValueError("observations must be positive.")
    x = exceptions
    n = observations
    p = 1.0 - confidence
    phat = min(max(x / n, 1e-12), 1.0 - 1e-12)
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    log_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
    log_alt = (n - x) * math.log(1.0 - phat) + x * math.log(phat)
    lr = -2.0 * (log_null - log_alt)
    pvalue = 1.0 - chi2.cdf(lr, df=1)
    return float(lr), float(pvalue)


def backtest_var(
    pnl_realized: pd.Series,
    var_series: pd.Series | float,
    confidence: float = 0.99,
    shift_var: bool = True,
) -> tuple[pd.DataFrame, BacktestSummary]:
    """Backtest VaR against realized P&L.

    If shift_var=True, VaR estimated at t-1 is compared with loss at t.
    """
    pnl_realized = pnl_realized.astype(float).copy()
    if isinstance(var_series, (int, float)):
        var_aligned = pd.Series(float(var_series), index=pnl_realized.index)
    else:
        var_aligned = var_series.astype(float).reindex(pnl_realized.index)
    if shift_var:
        var_aligned = var_aligned.shift(1)

    df = pd.DataFrame({"pnl": pnl_realized, "loss": -pnl_realized, "VaR": var_aligned}).dropna()
    df["exception"] = df["loss"] > df["VaR"]
    observations = int(len(df))
    exceptions = int(df["exception"].sum())
    lr, pvalue = kupiec_pof_test(exceptions, observations, confidence=confidence)
    summary = BacktestSummary(
        observations=observations,
        exceptions=exceptions,
        expected_exceptions=observations * (1.0 - confidence),
        exception_rate=exceptions / observations if observations else float("nan"),
        traffic_light=basel_traffic_light(exceptions),
        kupiec_lr=lr,
        kupiec_pvalue=pvalue,
    )
    return df, summary


def rolling_historical_var(
    pnl: pd.Series,
    window: int = 250,
    confidence: float = 0.99,
) -> pd.Series:
    """Rolling historical VaR from P&L."""
    return pnl.rolling(window).apply(lambda x: historical_var(x, confidence=confidence), raw=False).dropna()


def rolling_weighted_historical_var(
    pnl: pd.Series,
    window: int = 250,
    confidence: float = 0.99,
    lambda_decay: float = 0.97,
) -> pd.Series:
    """Rolling exponentially weighted historical VaR from P&L."""
    return pnl.rolling(window).apply(
        lambda x: weighted_historical_var(x, confidence=confidence, lambda_decay=lambda_decay), raw=False
    ).dropna()


def make_demo_prices(n_days: int = 750, seed: int = 42) -> pd.DataFrame:
    """Create synthetic price data for examples."""
    rng = np.random.default_rng(seed)
    corr = np.array([[1.0, 0.35, 0.10], [0.35, 1.0, 0.25], [0.10, 0.25, 1.0]])
    vols = np.array([0.012, 0.008, 0.016])
    cov = np.outer(vols, vols) * corr
    mu = np.array([0.0002, 0.0001, 0.00015])
    rets = rng.multivariate_normal(mu, cov, size=n_days)
    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(prices, index=dates, columns=["EQ", "FX", "COM"])


if __name__ == "__main__":
    prices = make_demo_prices()
    returns = log_returns(prices)
    weights = pd.Series({"EQ": 0.50, "FX": 0.30, "COM": 0.20})
    pnl = portfolio_pnl_from_returns(returns, weights, portfolio_value=1_000_000)

    print("Historical VaR:", round(historical_var(pnl), 2))
    print("Weighted Historical VaR:", round(weighted_historical_var(pnl), 2))
    print("Expected Shortfall:", round(expected_shortfall(pnl), 2))
    print("Parametric VaR:", round(parametric_var_cov(returns, weights, 1_000_000), 2))
    print("Monte Carlo VaR:", monte_carlo_var(returns, weights, 1_000_000, n_sims=20_000, seed=7))

    rolling_var = rolling_historical_var(pnl, window=250)
    _, summary = backtest_var(pnl.reindex(rolling_var.index), rolling_var, confidence=0.99, shift_var=True)
    print(summary)
