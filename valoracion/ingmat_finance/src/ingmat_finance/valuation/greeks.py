from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .black_scholes import bs_delta, bs_gamma, bs_price, bs_rho, bs_theta, bs_vega


@dataclass(frozen=True)
class Greeks:
    """Contenedor de sensibilidades principales."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

    def as_dict(self) -> dict[str, float]:
        return {
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
        }


def bs_greeks(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> Greeks:
    """Greeks analiticas de Black-Scholes."""
    return Greeks(
        delta=float(bs_delta(spot, strike, rate, expiry, volatility, dividend_yield, option_type)),
        gamma=float(bs_gamma(spot, strike, rate, expiry, volatility, dividend_yield)),
        vega=float(bs_vega(spot, strike, rate, expiry, volatility, dividend_yield)),
        theta=float(bs_theta(spot, strike, rate, expiry, volatility, dividend_yield, option_type)),
        rho=float(bs_rho(spot, strike, rate, expiry, volatility, dividend_yield, option_type)),
    )


def numerical_delta(pricer: Callable[[float], float], spot: float, bump: float | None = None) -> float:
    """Delta por diferencias centrales para un pricer que recibe spot."""
    h = bump if bump is not None else max(1e-4 * abs(spot), 1e-4)
    return float((pricer(spot + h) - pricer(spot - h)) / (2.0 * h))


def numerical_gamma(pricer: Callable[[float], float], spot: float, bump: float | None = None) -> float:
    """Gamma por diferencias centrales para un pricer que recibe spot."""
    h = bump if bump is not None else max(1e-4 * abs(spot), 1e-4)
    return float((pricer(spot + h) - 2.0 * pricer(spot) + pricer(spot - h)) / (h * h))


def numerical_vega(pricer: Callable[[float], float], volatility: float, bump: float = 1e-4) -> float:
    """Vega por diferencias centrales para un pricer que recibe volatilidad."""
    h = min(bump, max(volatility * 0.5, 1e-6)) if volatility > 0.0 else bump
    return float((pricer(volatility + h) - pricer(max(volatility - h, 1e-12))) / (2.0 * h))


def numerical_rho(pricer: Callable[[float], float], rate: float, bump: float = 1e-4) -> float:
    """Rho por diferencias centrales para un pricer que recibe tipo de interes."""
    return float((pricer(rate + bump) - pricer(rate - bump)) / (2.0 * bump))


def numerical_theta(pricer: Callable[[float], float], expiry: float, bump: float | None = None) -> float:
    """Theta por diferencias centrales en tiempo a vencimiento.

    Por convencion de mercado theta = dV/dt calendario = -dV/dT, donde T es
    tiempo restante a vencimiento. Por tanto se devuelve el negativo de la
    derivada respecto a expiry.
    """
    h = bump if bump is not None else min(max(1e-4 * expiry, 1e-5), expiry * 0.49 if expiry > 0.0 else 1e-5)
    h = max(h, 1e-8)
    up = pricer(expiry + h)
    down = pricer(max(expiry - h, 1e-12))
    d_price_d_expiry = (up - down) / (2.0 * h)
    return float(-d_price_d_expiry)


def finite_difference_greeks(
    price_function: Callable[..., float],
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    spot_bump: float | None = None,
    vol_bump: float = 1e-4,
    rate_bump: float = 1e-4,
    time_bump: float | None = None,
    **extra_kwargs,
) -> Greeks:
    """Greeks numericas para modelos con firma tipo Black-Scholes.

    `price_function` debe aceptar al menos los argumentos
    (spot, strike, rate, expiry, volatility, dividend_yield, option_type).
    """
    def f_spot(s: float) -> float:
        return float(price_function(s, strike, rate, expiry, volatility, dividend_yield, option_type, **extra_kwargs))

    def f_vol(v: float) -> float:
        return float(price_function(spot, strike, rate, expiry, v, dividend_yield, option_type, **extra_kwargs))

    def f_rate(r: float) -> float:
        return float(price_function(spot, strike, r, expiry, volatility, dividend_yield, option_type, **extra_kwargs))

    def f_time(t: float) -> float:
        return float(price_function(spot, strike, rate, t, volatility, dividend_yield, option_type, **extra_kwargs))

    return Greeks(
        delta=numerical_delta(f_spot, spot, spot_bump),
        gamma=numerical_gamma(f_spot, spot, spot_bump),
        vega=numerical_vega(f_vol, volatility, vol_bump),
        theta=numerical_theta(f_time, expiry, time_bump),
        rho=numerical_rho(f_rate, rate, rate_bump),
    )


def bs_price_signature(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """Adaptador explicito de bs_price para finite_difference_greeks."""
    return float(bs_price(spot, strike, rate, expiry, volatility, dividend_yield, option_type))
