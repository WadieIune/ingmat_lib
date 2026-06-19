from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _as_1d(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("La muestra no puede estar vacia.")
    return arr


def prices_to_returns(prices: ArrayLike, log: bool = False) -> np.ndarray:
    """Convierte precios en rendimientos simples o continuos."""
    p = _as_1d(prices)
    if np.any(p <= 0):
        raise ValueError("Los precios deben ser positivos.")
    return np.diff(np.log(p)) if log else p[1:] / p[:-1] - 1.0


def negative_return_reversal_signal(returns: ArrayLike, lag: int = 1) -> np.ndarray:
    """Senal docente: invertir si la rentabilidad observada fue negativa.

    La senal se retrasa `lag` periodos para evitar look-ahead bias.
    """
    r = _as_1d(returns)
    raw = (r < 0).astype(float)
    if lag < 0:
        raise ValueError("lag debe ser >= 0.")
    if lag == 0:
        return raw
    signal = np.zeros_like(raw)
    signal[lag:] = raw[:-lag]
    return signal


def apply_signal_strategy(asset_returns: ArrayLike, signal: ArrayLike, cash_return: float | ArrayLike = 0.0, transaction_cost: float = 0.0) -> np.ndarray:
    """Rentabilidad de una estrategia con exposicion `signal` al activo y resto en liquidez."""
    r = _as_1d(asset_returns)
    s = _as_1d(signal)
    if r.shape != s.shape:
        raise ValueError("asset_returns y signal deben tener la misma forma.")
    if np.isscalar(cash_return):
        cash = np.full_like(r, float(cash_return))
    else:
        cash = _as_1d(cash_return)
        if cash.shape != r.shape:
            raise ValueError("cash_return debe ser escalar o tener la misma forma que asset_returns.")
    turnover = np.abs(np.diff(np.concatenate([[0.0], s])))
    return s * r + (1.0 - s) * cash - transaction_cost * turnover


def buy_and_hold_returns(prices: ArrayLike) -> np.ndarray:
    """Rendimientos simples de comprar y mantener."""
    return prices_to_returns(prices, log=False)
