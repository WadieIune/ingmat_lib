from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


def discount_factor(rate: float, maturity: float, compounding: str = "simple") -> float:
    if compounding == "continuous":
        return math.exp(-rate * maturity)
    return 1.0 / ((1.0 + rate) ** maturity)


def bond_cashflows(face: float, coupon_rate: float, maturity: int, frequency: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Fechas y flujos de un bono bullet de cupon fijo."""
    n = int(round(maturity * frequency))
    times = np.arange(1, n + 1) / frequency
    coupon = face * coupon_rate / frequency
    cfs = np.full(n, coupon, dtype=float)
    cfs[-1] += face
    return times, cfs


def bond_price(face: float, coupon_rate: float, maturity: int, rates: ArrayLike | float, frequency: int = 1, compounding: str = "simple") -> float:
    """Precio de bono por descuento de flujos.

    `rates` puede ser escalar o vector de tipos por plazo.
    """
    times, cfs = bond_cashflows(face, coupon_rate, maturity, frequency)
    if np.isscalar(rates):
        dfs = np.array([discount_factor(float(rates), float(t), compounding) for t in times])
    else:
        r = np.asarray(rates, dtype=float).reshape(-1)
        if r.size < times.size:
            raise ValueError("La curva de tipos no cubre todos los flujos.")
        dfs = np.array([discount_factor(float(r[i]), float(times[i]), compounding) for i in range(times.size)])
    return float(np.sum(cfs * dfs))


def macaulay_duration(face: float, coupon_rate: float, maturity: int, rates: ArrayLike | float, frequency: int = 1, compounding: str = "simple") -> float:
    times, cfs = bond_cashflows(face, coupon_rate, maturity, frequency)
    if np.isscalar(rates):
        dfs = np.array([discount_factor(float(rates), float(t), compounding) for t in times])
    else:
        r = np.asarray(rates, dtype=float).reshape(-1)
        dfs = np.array([discount_factor(float(r[i]), float(times[i]), compounding) for i in range(times.size)])
    pv = cfs * dfs
    price = pv.sum()
    return float(np.sum(times * pv) / price)


def duration_var(price: float, duration: float, annual_yield_vol: float, alpha: float = 0.95, horizon_days: int = 1, trading_days: int = 252) -> float:
    """VaR de un bono por aproximacion de duracion."""
    vol_h = annual_yield_vol * math.sqrt(horizon_days / trading_days)
    return duration * price * vol_h * stats.norm.ppf(alpha)


def key_rate_sensitivities(face: float, coupon_rate: float, maturity: int, rates: ArrayLike, bump: float = 1e-4, frequency: int = 1, compounding: str = "simple") -> np.ndarray:
    """Sensibilidades dV/dr_i por perturbacion de cada nodo de la curva."""
    rates_arr = np.asarray(rates, dtype=float).reshape(-1)
    base = bond_price(face, coupon_rate, maturity, rates_arr, frequency, compounding)
    sens = np.zeros_like(rates_arr)
    for i in range(rates_arr.size):
        bumped = rates_arr.copy()
        bumped[i] += bump
        sens[i] = (bond_price(face, coupon_rate, maturity, bumped, frequency, compounding) - base) / bump
    return sens


def key_rate_var(sensitivities: ArrayLike, annual_vols: ArrayLike, correlation: ArrayLike, alpha: float = 0.95, horizon_days: int = 1, trading_days: int = 252) -> float:
    """VaR por sensibilidades de curva."""
    s = np.asarray(sensitivities, dtype=float).reshape(-1)
    vols = np.asarray(annual_vols, dtype=float).reshape(-1) * math.sqrt(horizon_days / trading_days)
    corr = np.asarray(correlation, dtype=float)
    cov = np.outer(vols, vols) * corr
    variance = float(s @ cov @ s)
    return stats.norm.ppf(alpha) * math.sqrt(max(variance, 0.0))
