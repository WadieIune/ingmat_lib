from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .black_scholes import bs_price


OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class MertonJumpParameters:
    """Parametros del modelo Merton Jump Diffusion.

    Los saltos son lognormales: J = exp(Y), Y ~ N(jump_mean, jump_vol**2).
    La intensidad de saltos es lambda_jump por unidad anual.
    """

    volatility: float
    lambda_jump: float
    jump_mean: float
    jump_vol: float

    def validate(self) -> None:
        if self.volatility < 0.0:
            raise ValueError("volatility debe ser no negativa.")
        if self.lambda_jump < 0.0:
            raise ValueError("lambda_jump debe ser no negativa.")
        if self.jump_vol < 0.0:
            raise ValueError("jump_vol debe ser no negativa.")

    @property
    def jump_compensator(self) -> float:
        """E[J-1] para J lognormal."""
        return math.exp(self.jump_mean + 0.5 * self.jump_vol**2) - 1.0


def _option_sign(option_type: str) -> int:
    t = option_type.lower()[0]
    if t == "c":
        return 1
    if t == "p":
        return -1
    raise ValueError("option_type debe empezar por 'c' o 'p'.")


def merton_jump_characteristic_function(
    u: complex | np.ndarray,
    spot: float,
    rate: float,
    expiry: float,
    params: MertonJumpParameters,
    dividend_yield: float = 0.0,
) -> complex | np.ndarray:
    """Funcion caracteristica de log(S_T) en Merton Jump Diffusion."""
    if spot <= 0.0:
        raise ValueError("spot debe ser positivo.")
    if expiry < 0.0:
        raise ValueError("expiry debe ser no negativo.")
    params.validate()

    u = np.asarray(u, dtype=complex)
    sigma = params.volatility
    lam = params.lambda_jump
    muj = params.jump_mean
    sigj = params.jump_vol
    kappa_j = params.jump_compensator
    drift = math.log(spot) + (rate - dividend_yield - lam * kappa_j - 0.5 * sigma**2) * expiry
    diffusion = 1j * u * drift - 0.5 * sigma**2 * u * u * expiry
    jump_cf = lam * expiry * (np.exp(1j * u * muj - 0.5 * sigj**2 * u * u) - 1.0)
    value = np.exp(diffusion + jump_cf)
    if value.shape == ():
        return complex(value)
    return value


def _poisson_weights(mean: float, max_jumps: int, tolerance: float) -> list[float]:
    if mean == 0.0:
        return [1.0]
    weights: list[float] = []
    p = math.exp(-mean)
    total = p
    weights.append(p)
    for n in range(1, max_jumps + 1):
        p = p * mean / n
        weights.append(p)
        total += p
        if 1.0 - total <= tolerance and n > mean:
            break
    return weights


def merton_jump_price(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    params: MertonJumpParameters,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    max_jumps: int = 80,
    tolerance: float = 1e-12,
) -> float:
    """Precio de opcion europea en el modelo Merton Jump Diffusion.

    Se calcula como una mezcla de precios Black-Scholes condicionada al numero
    de saltos Poisson. Cuando lambda_jump=0 coincide con Black-Scholes.
    """
    sign = _option_sign(option_type)
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot y strike deben ser positivos.")
    if expiry <= 0.0:
        return max(sign * (spot - strike), 0.0)
    params.validate()

    mean_jumps = params.lambda_jump * expiry
    weights = _poisson_weights(mean_jumps, max_jumps=max_jumps, tolerance=tolerance)
    kappa_j = params.jump_compensator
    price = 0.0
    for n, weight in enumerate(weights):
        total_var = params.volatility**2 + (n * params.jump_vol**2) / expiry
        vol_n = math.sqrt(max(total_var, 0.0))
        spot_n = spot * math.exp(n * params.jump_mean + 0.5 * n * params.jump_vol**2 - params.lambda_jump * kappa_j * expiry)
        price += weight * bs_price(spot_n, strike, rate, expiry, vol_n, dividend_yield, option_type)
    return float(price)


def merton_jump_prices(
    spot: float,
    strikes: np.ndarray,
    rate: float,
    expiry: float,
    params: MertonJumpParameters,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    **kwargs,
) -> np.ndarray:
    """Vector de precios Merton para varios strikes."""
    strikes = np.asarray(strikes, dtype=float)
    return np.array([
        merton_jump_price(spot, float(k), rate, expiry, params, dividend_yield, option_type, **kwargs)
        for k in strikes
    ], dtype=float)
