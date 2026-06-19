from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import ArrayLike


def _prices(prices: ArrayLike) -> np.ndarray:
    s = np.asarray(prices, dtype=float).reshape(-1)
    if s.size < 2:
        raise ValueError("Se necesitan al menos dos precios.")
    if np.any(s <= 0):
        raise ValueError("Los precios deben ser positivos.")
    return s


def log_returns(prices: ArrayLike) -> np.ndarray:
    """Retornos continuos `log(S_i/S_{i-1})`."""
    s = _prices(prices)
    return np.diff(np.log(s))


def simple_returns(prices: ArrayLike) -> np.ndarray:
    """Retornos simples `S_i/S_{i-1}-1`."""
    s = _prices(prices)
    return s[1:] / s[:-1] - 1.0


def absolute_differences(prices: ArrayLike) -> np.ndarray:
    """Diferencias absolutas `S_i-S_{i-1}`."""
    s = _prices(prices)
    return np.diff(s)


@dataclass(frozen=True)
class GBMEstimate:
    mu: float
    sigma: float
    method: str
    dt: float
    n_obs: int


def estimate_gbm_moments(prices: ArrayLike, dt: float = 1.0, ddof: int = 1) -> GBMEstimate:
    """Estimacion por momentos a partir de log-retornos.

    Si `U_i = log(S_i/S_{i-1})`, entonces `E[U_i]=(mu-sigma^2/2)dt` y
    `Var(U_i)=sigma^2 dt`.
    """
    if dt <= 0:
        raise ValueError("dt debe ser positivo.")
    u = log_returns(prices)
    sigma = float(np.std(u, ddof=ddof) / math.sqrt(dt))
    mu = float(np.mean(u) / dt + 0.5 * sigma**2)
    return GBMEstimate(mu=mu, sigma=sigma, method="moments_log_returns", dt=dt, n_obs=u.size)


def estimate_gbm_mle_euler(prices: ArrayLike, dt: float = 1.0) -> GBMEstimate:
    """Estimacion tipo maxima verosimilitud por esquema Euler-Maruyama.

    Aproxima `S_{i+1}/S_i - 1 = mu dt + sigma sqrt(dt) Z_i`.
    """
    if dt <= 0:
        raise ValueError("dt debe ser positivo.")
    r = simple_returns(prices)
    mu = float(np.mean(r) / dt)
    sigma = float(np.sqrt(np.mean((r - mu * dt) ** 2) / dt))
    return GBMEstimate(mu=mu, sigma=sigma, method="mle_euler_simple_returns", dt=dt, n_obs=r.size)


def estimate_gbm_nonparametric(prices: ArrayLike, dt: float = 1.0) -> GBMEstimate:
    """Estimacion no parametrica basada en incrementos absolutos.

    Usa `Delta S_i = mu S_i dt + sigma S_i sqrt(dt) Z_i`.
    """
    if dt <= 0:
        raise ValueError("dt debe ser positivo.")
    s = _prices(prices)
    x = s[:-1]
    ds = np.diff(s)
    mu = float(np.sum(ds) / (np.sum(x) * dt))
    residual = ds - mu * x * dt
    sigma = float(np.sqrt(np.sum(residual**2) / (np.sum(x**2) * dt)))
    return GBMEstimate(mu=mu, sigma=sigma, method="nonparametric_absolute_increments", dt=dt, n_obs=ds.size)


def estimate_all_gbm(prices: ArrayLike, dt: float = 1.0) -> dict[str, GBMEstimate]:
    """Devuelve los tres estimadores usados en el modulo: MME, MMV y MMNP."""
    return {
        "MME": estimate_gbm_moments(prices, dt=dt),
        "MMV": estimate_gbm_mle_euler(prices, dt=dt),
        "MMNP": estimate_gbm_nonparametric(prices, dt=dt),
    }


def rmse(actual: ArrayLike, predicted: ArrayLike) -> float:
    """Raiz del error cuadratico medio."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape:
        raise ValueError("actual y predicted deben tener la misma forma.")
    return float(np.sqrt(np.mean((a - p) ** 2)))


def l2_error(actual: ArrayLike, predicted: ArrayLike) -> float:
    """Norma euclidea del error, usada en los notebooks del modulo."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape:
        raise ValueError("actual y predicted deben tener la misma forma.")
    return float(np.linalg.norm(a - p))


def mape(actual: ArrayLike, predicted: ArrayLike) -> float:
    """Error porcentual absoluto medio en tanto por uno."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.shape != p.shape:
        raise ValueError("actual y predicted deben tener la misma forma.")
    if np.any(a == 0):
        raise ValueError("actual contiene ceros; MAPE no esta definido.")
    return float(np.mean(np.abs((a - p) / a)))


def annualize_volatility(vol_periodic: float, periods_per_year: int = 252) -> float:
    return float(vol_periodic * math.sqrt(periods_per_year))


def deannualize_volatility(vol_annual: float, periods_per_year: int = 252) -> float:
    return float(vol_annual / math.sqrt(periods_per_year))
