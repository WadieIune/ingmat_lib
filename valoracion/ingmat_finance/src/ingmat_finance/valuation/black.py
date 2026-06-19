from __future__ import annotations

import math
import numpy as np
from scipy import stats


def _option_sign(option_type: str) -> int:
    t = option_type.lower()[0]
    if t == "c":
        return 1
    if t == "p":
        return -1
    raise ValueError("option_type debe empezar por 'c' o 'p'.")


def black76_price(forward: float, strike: float, discount_factor: float, expiry: float, volatility: float, option_type: str = "call") -> float:
    """Formula Black-76 generica: D * E[(F_T-K)+] o D * E[(K-F_T)+]."""
    sign = _option_sign(option_type)
    if expiry <= 0 or volatility <= 0:
        return discount_factor * max(sign * (forward - strike), 0.0)
    vol_sqrt_t = volatility * math.sqrt(expiry)
    d_plus = math.log(forward / strike) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d_minus = d_plus - vol_sqrt_t
    return discount_factor * sign * (forward * stats.norm.cdf(sign * d_plus) - strike * stats.norm.cdf(sign * d_minus))


def bachelier_price(forward: float, strike: float, discount_factor: float, expiry: float, normal_vol: float, option_type: str = "call") -> float:
    """Precio normal/Bachelier para tipos que pueden ser negativos."""
    sign = _option_sign(option_type)
    if expiry <= 0 or normal_vol <= 0:
        return discount_factor * max(sign * (forward - strike), 0.0)
    std = normal_vol * math.sqrt(expiry)
    d = (forward - strike) / std
    return discount_factor * (sign * (forward - strike) * stats.norm.cdf(sign * d) + std * stats.norm.pdf(d))


def shifted_black_price(forward: float, strike: float, discount_factor: float, expiry: float, volatility: float, shift: float, option_type: str = "call") -> float:
    """Black desplazado para subyacentes que pueden ser negativos."""
    return black76_price(forward + shift, strike + shift, discount_factor, expiry, volatility, option_type)


def caplet_black(notional: float, accrual: float, discount_factor_pay: float, forward_rate: float, strike: float, fixing_time: float, volatility: float) -> float:
    return notional * accrual * black76_price(forward_rate, strike, discount_factor_pay, fixing_time, volatility, "call")


def floorlet_black(notional: float, accrual: float, discount_factor_pay: float, forward_rate: float, strike: float, fixing_time: float, volatility: float) -> float:
    return notional * accrual * black76_price(forward_rate, strike, discount_factor_pay, fixing_time, volatility, "put")


def fra_value(notional: float, accrual: float, discount_factor_pay: float, forward_rate: float, strike: float) -> float:
    return notional * accrual * discount_factor_pay * (forward_rate - strike)


def fx_forward(spot_fx_domestic_per_foreign: float, df_foreign: float, df_domestic: float) -> float:
    """Forward FX: spot * P_foreign(0,T) / P_domestic(0,T)."""
    return spot_fx_domestic_per_foreign * df_foreign / df_domestic


def fx_option_black(
    spot_fx_domestic_per_foreign: float,
    strike: float,
    df_foreign: float,
    df_domestic: float,
    expiry: float,
    volatility: float,
    notional_foreign: float = 1.0,
    option_type: str = "call",
) -> float:
    """Opcion sobre FX desde la moneda domestica.

    La call da derecho a comprar moneda extranjera a K unidades domesticas por 1 extranjera.
    """
    fwd = fx_forward(spot_fx_domestic_per_foreign, df_foreign, df_domestic)
    return notional_foreign * black76_price(fwd, strike, df_domestic, expiry, volatility, option_type)
