from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from .payoffs import call_payoff, put_payoff


@dataclass(frozen=True)
class BinomialParameters:
    u: float
    d: float
    p: float
    dt: float


def crr_parameters(rate: float, volatility: float, dt: float, dividend_yield: float = 0.0) -> BinomialParameters:
    """Parametros Cox-Ross-Rubinstein."""
    if dt <= 0 or volatility < 0:
        raise ValueError("dt debe ser positivo y volatility no negativa.")
    u = math.exp(volatility * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((rate - dividend_yield) * dt)
    p = (growth - d) / (u - d)
    if not (0 <= p <= 1):
        raise ValueError("Parametros con arbitraje local: p no pertenece a [0,1].")
    return BinomialParameters(u=u, d=d, p=p, dt=dt)


def jarrow_rudd_parameters(rate: float, volatility: float, dt: float, dividend_yield: float = 0.0) -> BinomialParameters:
    """Parametros Jarrow-Rudd exactos con p=1/2 y ajuste de martingala."""
    if dt <= 0 or volatility < 0:
        raise ValueError("dt debe ser positivo y volatility no negativa.")
    p = 0.5
    a = math.exp((rate - dividend_yield) * dt)
    b = math.exp(volatility * math.sqrt(dt))
    u = a * 2.0 * b / (b + 1.0 / b)
    d = a * 2.0 * (1.0 / b) / (b + 1.0 / b)
    return BinomialParameters(u=u, d=d, p=p, dt=dt)


def terminal_asset_prices(spot: float, steps: int, u: float, d: float) -> np.ndarray:
    """Precios terminales S_N para k=0..N subidas."""
    k = np.arange(steps + 1)
    return spot * (u ** k) * (d ** (steps - k))


def binomial_price(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    steps: int,
    option_type: str = "call",
    style: str = "european",
    dividend_yield: float = 0.0,
    specification: str = "crr",
) -> float:
    """Precio de una opcion vanilla en arbol binomial recombinante."""
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    dt = expiry / steps
    params = crr_parameters(rate, volatility, dt, dividend_yield) if specification.lower() == "crr" else jarrow_rudd_parameters(rate, volatility, dt, dividend_yield)
    u, d, p = params.u, params.d, params.p
    disc = math.exp(-rate * dt)
    st = terminal_asset_prices(spot, steps, u, d)
    if option_type.lower()[0] == "c":
        values = call_payoff(st, strike)
    elif option_type.lower()[0] == "p":
        values = put_payoff(st, strike)
    else:
        raise ValueError("option_type debe empezar por 'c' o 'p'.")
    american = style.lower().startswith("a")
    for j in range(steps - 1, -1, -1):
        values = disc * (p * values[1:j+2] + (1.0 - p) * values[0:j+1])
        if american:
            sj = terminal_asset_prices(spot, j, u, d)
            exercise = call_payoff(sj, strike) if option_type.lower()[0] == "c" else put_payoff(sj, strike)
            values = np.maximum(values, exercise)
    return float(values[0])


def root_delta(spot: float, strike: float, rate: float, expiry: float, volatility: float, steps: int, option_type: str = "call", dividend_yield: float = 0.0) -> float:
    """Delta inicial aproximada a partir de los dos nodos del primer paso."""
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    dt = expiry / steps
    params = crr_parameters(rate, volatility, dt, dividend_yield)
    up_price = binomial_price(spot * params.u, strike, rate, expiry - dt, volatility, max(steps - 1, 1), option_type, dividend_yield=dividend_yield)
    down_price = binomial_price(spot * params.d, strike, rate, expiry - dt, volatility, max(steps - 1, 1), option_type, dividend_yield=dividend_yield)
    return (up_price - down_price) / (spot * params.u - spot * params.d)
