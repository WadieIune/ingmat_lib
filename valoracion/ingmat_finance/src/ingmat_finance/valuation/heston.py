from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import integrate


OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class HestonParameters:
    """Parametros del modelo Heston bajo medida neutral al riesgo.

    dS_t = (r-q) S_t dt + sqrt(v_t) S_t dW_1
    dv_t = kappa (theta-v_t) dt + vol_of_vol sqrt(v_t) dW_2
    corr(dW_1,dW_2) = rho
    """

    v0: float
    kappa: float
    theta: float
    vol_of_vol: float
    rho: float

    def validate(self) -> None:
        if self.v0 < 0.0:
            raise ValueError("v0 debe ser no negativo.")
        if self.kappa <= 0.0:
            raise ValueError("kappa debe ser positivo.")
        if self.theta <= 0.0:
            raise ValueError("theta debe ser positivo.")
        if self.vol_of_vol <= 0.0:
            raise ValueError("vol_of_vol debe ser positivo.")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("rho debe estar estrictamente entre -1 y 1.")

    @property
    def feller_ratio(self) -> float:
        """Devuelve 2*kappa*theta/vol_of_vol**2.

        La condicion de Feller clasica es que este ratio sea >= 1.
        """
        return 2.0 * self.kappa * self.theta / (self.vol_of_vol**2)

    @property
    def satisfies_feller(self) -> bool:
        return self.feller_ratio >= 1.0


def _option_sign(option_type: str) -> int:
    t = option_type.lower()[0]
    if t == "c":
        return 1
    if t == "p":
        return -1
    raise ValueError("option_type debe empezar por 'c' o 'p'.")


def heston_characteristic_function(
    u: complex | np.ndarray,
    spot: float,
    rate: float,
    expiry: float,
    params: HestonParameters,
    dividend_yield: float = 0.0,
) -> complex | np.ndarray:
    """Funcion caracteristica de log(S_T) en el modelo Heston.

    Implementa la forma exponencial afin habitual. Devuelve
    E[exp(i*u*log(S_T))] bajo la medida neutral al riesgo.
    """
    if spot <= 0.0:
        raise ValueError("spot debe ser positivo.")
    if expiry < 0.0:
        raise ValueError("expiry debe ser no negativo.")
    params.validate()

    if expiry == 0.0:
        return np.exp(1j * u * math.log(spot))

    v0 = params.v0
    kappa = params.kappa
    theta = params.theta
    sigma_v = params.vol_of_vol
    rho = params.rho

    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    a = kappa * theta
    b = kappa - rho * sigma_v * iu
    d = np.sqrt(b * b + sigma_v * sigma_v * (iu + u * u))
    g = (b - d) / (b + d)

    exp_neg_dt = np.exp(-d * expiry)
    one_minus_g_exp = 1.0 - g * exp_neg_dt
    one_minus_g = 1.0 - g

    c = (
        iu * (math.log(spot) + (rate - dividend_yield) * expiry)
        + (a / (sigma_v * sigma_v))
        * ((b - d) * expiry - 2.0 * np.log(one_minus_g_exp / one_minus_g))
    )
    dcoef = ((b - d) / (sigma_v * sigma_v)) * ((1.0 - exp_neg_dt) / one_minus_g_exp)
    value = np.exp(c + dcoef * v0)
    if value.shape == ():
        return complex(value)
    return value


def _probability_from_cf(
    j: int,
    log_strike: float,
    cf,
    integration_limit: float,
    epsabs: float,
    epsrel: float,
    limit: int,
) -> float:
    if j == 2:
        def integrand(u: float) -> float:
            z = np.exp(-1j * u * log_strike) * cf(u) / (1j * u)
            return float(np.real(z))
    elif j == 1:
        phi_minus_i = cf(-1j)
        def integrand(u: float) -> float:
            z = np.exp(-1j * u * log_strike) * cf(u - 1j) / (1j * u * phi_minus_i)
            return float(np.real(z))
    else:
        raise ValueError("j debe ser 1 o 2.")

    integral, _ = integrate.quad(
        integrand,
        0.0,
        integration_limit,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )
    p = 0.5 + integral / math.pi
    return float(min(max(p, 0.0), 1.0))


def heston_probabilities(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    params: HestonParameters,
    dividend_yield: float = 0.0,
    integration_limit: float = 150.0,
    epsabs: float = 1e-8,
    epsrel: float = 1e-8,
    limit: int = 250,
) -> tuple[float, float]:
    """Devuelve las probabilidades P1 y P2 de la formula de Heston."""
    if strike <= 0.0:
        raise ValueError("strike debe ser positivo.")
    log_k = math.log(strike)

    def cf(u):
        return heston_characteristic_function(u, spot, rate, expiry, params, dividend_yield)

    p1 = _probability_from_cf(1, log_k, cf, integration_limit, epsabs, epsrel, limit)
    p2 = _probability_from_cf(2, log_k, cf, integration_limit, epsabs, epsrel, limit)
    return p1, p2


def heston_price(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    params: HestonParameters,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    integration_limit: float = 150.0,
    epsabs: float = 1e-8,
    epsrel: float = 1e-8,
    limit: int = 250,
) -> float:
    """Precio de una opcion europea vanilla con Heston.

    Para puts se utiliza la paridad put-call europea con dividend yield continuo.
    """
    sign = _option_sign(option_type)
    if expiry <= 0.0:
        return max(sign * (spot - strike), 0.0)

    p1, p2 = heston_probabilities(
        spot=spot,
        strike=strike,
        rate=rate,
        expiry=expiry,
        params=params,
        dividend_yield=dividend_yield,
        integration_limit=integration_limit,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=limit,
    )
    call = spot * math.exp(-dividend_yield * expiry) * p1 - strike * math.exp(-rate * expiry) * p2
    call = max(float(call), 0.0)
    if sign == 1:
        return call
    put = call - spot * math.exp(-dividend_yield * expiry) + strike * math.exp(-rate * expiry)
    return max(float(put), 0.0)


def heston_prices(
    spot: float,
    strikes: np.ndarray,
    rate: float,
    expiry: float,
    params: HestonParameters,
    dividend_yield: float = 0.0,
    option_type: str = "call",
    **kwargs,
) -> np.ndarray:
    """Vector de precios Heston para un conjunto de strikes."""
    strikes = np.asarray(strikes, dtype=float)
    return np.array([
        heston_price(spot, float(k), rate, expiry, params, dividend_yield, option_type, **kwargs)
        for k in strikes
    ], dtype=float)
