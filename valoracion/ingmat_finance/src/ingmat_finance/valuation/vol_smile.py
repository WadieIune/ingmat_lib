from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import interpolate, optimize

from .implied import implied_volatility_bs


@dataclass(frozen=True)
class SVIParameters:
    """Parametros SVI raw: w(k)=a+b*(rho*(k-m)+sqrt((k-m)^2+sigma^2))."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.sigma], dtype=float)


def log_moneyness_from_forward(strike: Sequence[float] | np.ndarray, forward: float) -> np.ndarray:
    """Log-moneyness k = log(K/F)."""
    if forward <= 0.0:
        raise ValueError("forward debe ser positivo.")
    k = np.asarray(strike, dtype=float)
    if np.any(k <= 0.0):
        raise ValueError("strikes deben ser positivos.")
    return np.log(k / forward)


def forward_from_spot(spot: float, rate: float, expiry: float, dividend_yield: float = 0.0) -> float:
    """Forward equity simple: F = S0 exp((r-q)T)."""
    return float(spot * math.exp((rate - dividend_yield) * expiry))


def implied_volatility_smile(
    market_prices: Sequence[float] | np.ndarray,
    strikes: Sequence[float] | np.ndarray,
    spot: float,
    rate: float,
    expiry: float,
    dividend_yield: float = 0.0,
    option_type: str | Sequence[str] = "call",
    low: float = 1e-8,
    high: float = 5.0,
) -> pd.DataFrame:
    """Construye una sonrisa de volatilidad implicita Black-Scholes.

    `option_type` puede ser un string unico o una lista con un tipo por strike.
    """
    prices = np.asarray(market_prices, dtype=float)
    strikes_arr = np.asarray(strikes, dtype=float)
    if prices.shape != strikes_arr.shape:
        raise ValueError("market_prices y strikes deben tener la misma forma.")
    if isinstance(option_type, str):
        types = [option_type] * len(prices)
    else:
        types = list(option_type)
        if len(types) != len(prices):
            raise ValueError("option_type debe tener un elemento por precio.")

    vols: list[float] = []
    for price, strike, opt_type in zip(prices, strikes_arr, types):
        vols.append(
            implied_volatility_bs(
                market_price=float(price),
                spot=spot,
                strike=float(strike),
                rate=rate,
                expiry=expiry,
                dividend_yield=dividend_yield,
                option_type=opt_type,
                low=low,
                high=high,
            )
        )

    forward = forward_from_spot(spot, rate, expiry, dividend_yield)
    k = log_moneyness_from_forward(strikes_arr, forward)
    return pd.DataFrame(
        {
            "strike": strikes_arr,
            "market_price": prices,
            "option_type": types,
            "forward": forward,
            "log_moneyness": k,
            "moneyness": strikes_arr / forward,
            "implied_volatility": np.array(vols, dtype=float),
            "total_variance": np.array(vols, dtype=float) ** 2 * expiry,
        }
    )


def smile_from_model_prices(
    pricer: Callable[[float], float],
    strikes: Sequence[float] | np.ndarray,
    spot: float,
    rate: float,
    expiry: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    low: float = 1e-8,
    high: float = 5.0,
) -> pd.DataFrame:
    """Genera precios por modelo e invierte a volatilidades Black-Scholes."""
    strikes_arr = np.asarray(strikes, dtype=float)
    prices = np.array([pricer(float(k)) for k in strikes_arr], dtype=float)
    return implied_volatility_smile(prices, strikes_arr, spot, rate, expiry, dividend_yield, option_type, low, high)


def svi_total_variance(log_moneyness: Sequence[float] | np.ndarray, params: SVIParameters | Sequence[float]) -> np.ndarray:
    """Varianza total raw SVI para log-moneyness k."""
    k = np.asarray(log_moneyness, dtype=float)
    if isinstance(params, SVIParameters):
        a, b, rho, m, sigma = params.as_array()
    else:
        a, b, rho, m, sigma = np.asarray(params, dtype=float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma**2))


def svi_implied_volatility(log_moneyness: Sequence[float] | np.ndarray, expiry: float, params: SVIParameters | Sequence[float]) -> np.ndarray:
    """Volatilidad implicita a partir de varianza total SVI."""
    if expiry <= 0.0:
        raise ValueError("expiry debe ser positivo.")
    w = np.maximum(svi_total_variance(log_moneyness, params), 0.0)
    return np.sqrt(w / expiry)


def fit_svi_raw(
    log_moneyness: Sequence[float] | np.ndarray,
    implied_volatility: Sequence[float] | np.ndarray,
    expiry: float,
    initial: SVIParameters | Sequence[float] | None = None,
) -> tuple[SVIParameters, pd.DataFrame]:
    """Ajusta una sonrisa SVI raw por minimos cuadrados.

    La calibracion es pedagogica y no impone todas las restricciones de no arbitraje.
    Es adecuada como benchmark inicial de sonrisa/superficie.
    """
    if expiry <= 0.0:
        raise ValueError("expiry debe ser positivo.")
    k = np.asarray(log_moneyness, dtype=float)
    vols = np.asarray(implied_volatility, dtype=float)
    if k.shape != vols.shape:
        raise ValueError("log_moneyness e implied_volatility deben tener la misma forma.")
    if np.any(vols <= 0.0):
        raise ValueError("Las volatilidades implicitas deben ser positivas.")
    target_w = vols * vols * expiry

    if initial is None:
        a0 = max(float(np.min(target_w)) * 0.5, 1e-6)
        b0 = max(float((np.max(target_w) - np.min(target_w)) / (np.ptp(k) + 1e-6)), 1e-3)
        x0 = np.array([a0, b0, 0.0, float(np.mean(k)), 0.2], dtype=float)
    elif isinstance(initial, SVIParameters):
        x0 = initial.as_array()
    else:
        x0 = np.asarray(initial, dtype=float)

    lower = np.array([0.0, 1e-10, -0.999, -np.inf, 1e-8], dtype=float)
    upper = np.array([np.inf, np.inf, 0.999, np.inf, np.inf], dtype=float)

    def residual(x: np.ndarray) -> np.ndarray:
        return svi_total_variance(k, x) - target_w

    result = optimize.least_squares(residual, x0=x0, bounds=(lower, upper), max_nfev=20000)
    params = SVIParameters(*map(float, result.x))
    fitted_w = svi_total_variance(k, params)
    fitted_vol = np.sqrt(np.maximum(fitted_w, 0.0) / expiry)
    table = pd.DataFrame(
        {
            "log_moneyness": k,
            "implied_volatility": vols,
            "target_total_variance": target_w,
            "fitted_total_variance": fitted_w,
            "fitted_implied_volatility": fitted_vol,
            "residual_total_variance": fitted_w - target_w,
        }
    )
    return params, table


def interpolate_smile(
    strikes: Sequence[float] | np.ndarray,
    implied_volatility: Sequence[float] | np.ndarray,
    kind: str = "linear",
    fill_value: str | float = "extrapolate",
) -> Callable[[Iterable[float] | float], np.ndarray]:
    """Interpolador de sonrisa por strike."""
    k = np.asarray(strikes, dtype=float)
    vols = np.asarray(implied_volatility, dtype=float)
    if k.shape != vols.shape:
        raise ValueError("strikes e implied_volatility deben tener la misma forma.")
    order = np.argsort(k)
    interpolator = interpolate.interp1d(k[order], vols[order], kind=kind, fill_value=fill_value, bounds_error=False)
    return interpolator
