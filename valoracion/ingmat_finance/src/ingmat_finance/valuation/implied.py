from __future__ import annotations

from scipy.optimize import brentq
from .black_scholes import bs_price
from .black import black76_price


def implied_volatility_bs(
    market_price: float,
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    low: float = 1e-8,
    high: float = 5.0,
) -> float:
    """Volatilidad implicita Black-Scholes por biseccion/Brent."""
    def objective(vol: float) -> float:
        return bs_price(spot, strike, rate, expiry, vol, dividend_yield, option_type) - market_price
    return float(brentq(objective, low, high))


def implied_volatility_black76(
    market_price: float,
    forward: float,
    strike: float,
    discount_factor: float,
    expiry: float,
    option_type: str = "call",
    low: float = 1e-8,
    high: float = 5.0,
) -> float:
    """Volatilidad implicita Black-76."""
    def objective(vol: float) -> float:
        return black76_price(forward, strike, discount_factor, expiry, vol, option_type) - market_price
    return float(brentq(objective, low, high))
