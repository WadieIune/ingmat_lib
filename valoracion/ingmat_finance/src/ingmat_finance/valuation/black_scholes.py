from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def _as_array(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _scalarize(x):
    arr = np.asarray(x)
    return float(arr) if arr.shape == () else arr


def norm_cdf(x: ArrayLike) -> np.ndarray:
    return stats.norm.cdf(x)


def norm_pdf(x: ArrayLike) -> np.ndarray:
    return stats.norm.pdf(x)


def d1_d2(spot: ArrayLike, strike: float, rate: float, expiry: float, volatility: float, dividend_yield: float = 0.0):
    """Devuelve d1 y d2 de Black-Scholes con dividend yield continuo q."""
    s = _as_array(spot)
    if expiry <= 0 or volatility <= 0:
        raise ValueError("expiry y volatility deben ser positivos para calcular d1/d2.")
    vol_sqrt_t = volatility * math.sqrt(expiry)
    d1 = (np.log(s / strike) + (rate - dividend_yield + 0.5 * volatility**2) * expiry) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_price(
    spot: ArrayLike,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
):
    """Precio Black-Scholes de una call/put europea.

    Los tipos son continuos anuales. `dividend_yield` es q continuo.
    """
    s = _as_array(spot)
    t = option_type.lower()[0]
    if expiry <= 0:
        intrinsic = np.maximum(s - strike, 0.0) if t == "c" else np.maximum(strike - s, 0.0)
        return _scalarize(intrinsic)
    if volatility <= 0:
        forward = s * np.exp((rate - dividend_yield) * expiry)
        intrinsic_fwd = np.maximum(forward - strike, 0.0) if t == "c" else np.maximum(strike - forward, 0.0)
        return _scalarize(np.exp(-rate * expiry) * intrinsic_fwd)
    d1, d2 = d1_d2(s, strike, rate, expiry, volatility, dividend_yield)
    df_r = math.exp(-rate * expiry)
    df_q = math.exp(-dividend_yield * expiry)
    if t == "c":
        price = s * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)
    elif t == "p":
        price = strike * df_r * norm_cdf(-d2) - s * df_q * norm_cdf(-d1)
    else:
        raise ValueError("option_type debe empezar por 'c' o 'p'.")
    return _scalarize(price)


def bs_delta(spot: ArrayLike, strike: float, rate: float, expiry: float, volatility: float, dividend_yield: float = 0.0, option_type: str = "call"):
    s = _as_array(spot)
    if expiry <= 0 or volatility <= 0:
        if option_type.lower()[0] == "c":
            return _scalarize((s > strike).astype(float))
        return _scalarize(-(s < strike).astype(float))
    d1, _ = d1_d2(s, strike, rate, expiry, volatility, dividend_yield)
    df_q = math.exp(-dividend_yield * expiry)
    if option_type.lower()[0] == "c":
        return _scalarize(df_q * norm_cdf(d1))
    return _scalarize(df_q * (norm_cdf(d1) - 1.0))


def bs_gamma(spot: ArrayLike, strike: float, rate: float, expiry: float, volatility: float, dividend_yield: float = 0.0):
    s = _as_array(spot)
    d1, _ = d1_d2(s, strike, rate, expiry, volatility, dividend_yield)
    gamma = math.exp(-dividend_yield * expiry) * norm_pdf(d1) / (s * volatility * math.sqrt(expiry))
    return _scalarize(gamma)


def bs_vega(spot: ArrayLike, strike: float, rate: float, expiry: float, volatility: float, dividend_yield: float = 0.0):
    s = _as_array(spot)
    d1, _ = d1_d2(s, strike, rate, expiry, volatility, dividend_yield)
    vega = s * math.exp(-dividend_yield * expiry) * norm_pdf(d1) * math.sqrt(expiry)
    return _scalarize(vega)


def bs_theta(spot: ArrayLike, strike: float, rate: float, expiry: float, volatility: float, dividend_yield: float = 0.0, option_type: str = "call"):
    s = _as_array(spot)
    d1, d2 = d1_d2(s, strike, rate, expiry, volatility, dividend_yield)
    df_r = math.exp(-rate * expiry)
    df_q = math.exp(-dividend_yield * expiry)
    common = -s * df_q * norm_pdf(d1) * volatility / (2.0 * math.sqrt(expiry))
    if option_type.lower()[0] == "c":
        theta = common - rate * strike * df_r * norm_cdf(d2) + dividend_yield * s * df_q * norm_cdf(d1)
    else:
        theta = common + rate * strike * df_r * norm_cdf(-d2) - dividend_yield * s * df_q * norm_cdf(-d1)
    return _scalarize(theta)


def bs_rho(spot: ArrayLike, strike: float, rate: float, expiry: float, volatility: float, dividend_yield: float = 0.0, option_type: str = "call"):
    s = _as_array(spot)
    _, d2 = d1_d2(s, strike, rate, expiry, volatility, dividend_yield)
    df_r = math.exp(-rate * expiry)
    if option_type.lower()[0] == "c":
        rho = strike * expiry * df_r * norm_cdf(d2)
    else:
        rho = -strike * expiry * df_r * norm_cdf(-d2)
    return _scalarize(rho)


def bs_cash_binary(
    spot: ArrayLike,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    cash: float = 1.0,
):
    """Opcion binaria cash-or-nothing bajo Black-Scholes.

    La call paga `cash` si S_T > K. La put paga `cash` si S_T < K.
    """
    _, d2 = d1_d2(spot, strike, rate, expiry, volatility, dividend_yield)
    df = math.exp(-rate * expiry)
    if option_type.lower()[0] == "c":
        price = cash * df * norm_cdf(d2)
    else:
        price = cash * df * norm_cdf(-d2)
    return _scalarize(price)


def norm_cdf_simpson_approx(x: ArrayLike):
    """Aproximacion docente de `Phi(x)` por Simpson usada en el Tema 7.

    La expresion es precisa cerca de cero y sirve para comparar con `scipy.stats.norm.cdf`.
    Para calculo profesional debe usarse `norm_cdf`.
    """
    x_arr = _as_array(x)
    approx = 0.5 + (x_arr / (6.0 * math.sqrt(2.0 * math.pi))) * (
        np.exp(-0.5 * x_arr**2) + 4.0 * np.exp(-0.125 * x_arr**2) + 1.0
    )
    return _scalarize(approx)


def put_call_parity_call_from_put(spot: float, put: float, strike: float, rate: float, expiry: float, dividend_yield: float = 0.0) -> float:
    """Call por paridad put-call con dividend yield continuo."""
    return float(put + spot * math.exp(-dividend_yield * expiry) - strike * math.exp(-rate * expiry))


def put_call_parity_put_from_call(spot: float, call: float, strike: float, rate: float, expiry: float, dividend_yield: float = 0.0) -> float:
    """Put por paridad put-call con dividend yield continuo."""
    return float(call - spot * math.exp(-dividend_yield * expiry) + strike * math.exp(-rate * expiry))
