from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .payoffs import call_payoff, put_payoff, forward_payoff


def intrinsic_value(spot: ArrayLike, strike: float, option_type: str = "call") -> np.ndarray:
    """Valor intrinseco de una call o put."""
    t = option_type.lower()[0]
    if t == "c":
        return call_payoff(spot, strike)
    if t == "p":
        return put_payoff(spot, strike)
    raise ValueError("option_type debe empezar por 'c' o 'p'.")


def time_value(option_price: ArrayLike, spot: ArrayLike, strike: float, option_type: str = "call") -> np.ndarray:
    """Valor temporal: precio de opcion menos valor intrinseco."""
    return np.asarray(option_price, dtype=float) - intrinsic_value(spot, strike, option_type)


def moneyness_label(spot: ArrayLike, strike: float, option_type: str = "call") -> np.ndarray:
    """Clasifica la opcion como ITM, ATM u OTM.

    Replica el criterio de los notebooks: una call esta ITM si ``S>K`` y una put
    esta ITM si ``S<K``. ATM se asigna cuando ``S==K``.
    """
    s = np.asarray(spot, dtype=float)
    t = option_type.lower()[0]
    if t == "c":
        signed = s - strike
    elif t == "p":
        signed = strike - s
    else:
        raise ValueError("option_type debe empezar por 'c' o 'p'.")
    return np.where(signed > 0, "ITM", np.where(signed < 0, "OTM", "ATM"))


def covered_call_future(spot_at_expiry: ArrayLike, strike: float, call_premium: float = 0.0) -> np.ndarray:
    """Futuro largo + call corta.

    Beneficio/perdida: ``S_T - K - max(S_T-K,0) + C``.
    """
    s = np.asarray(spot_at_expiry, dtype=float)
    return forward_payoff(s, strike, long=True) - call_payoff(s, strike) + call_premium


def opposite_covered_call_future(spot_at_expiry: ArrayLike, strike: float, call_premium: float = 0.0) -> np.ndarray:
    """Futuro corto + call larga.

    Beneficio/perdida: ``K - S_T + max(S_T-K,0) - C``.
    """
    s = np.asarray(spot_at_expiry, dtype=float)
    return forward_payoff(s, strike, long=False) + call_payoff(s, strike) - call_premium


def protective_put_long_future(spot_at_expiry: ArrayLike, strike: float, put_premium: float = 0.0) -> np.ndarray:
    """Futuro largo + put larga.

    Beneficio/perdida: ``S_T - K + max(K-S_T,0) - P``.
    """
    s = np.asarray(spot_at_expiry, dtype=float)
    return forward_payoff(s, strike, long=True) + put_payoff(s, strike) - put_premium


def protective_put_short_future(spot_at_expiry: ArrayLike, strike: float, put_premium: float = 0.0) -> np.ndarray:
    """Futuro corto + put corta.

    Beneficio/perdida: ``K - S_T - max(K-S_T,0) + P``.
    """
    s = np.asarray(spot_at_expiry, dtype=float)
    return forward_payoff(s, strike, long=False) - put_payoff(s, strike) + put_premium


def synthetic_forward_from_options(
    spot_at_expiry: ArrayLike,
    strike: float,
    call_premium: float = 0.0,
    put_premium: float = 0.0,
) -> np.ndarray:
    """Call larga + put corta, con primas, equivalente a un forward largo."""
    s = np.asarray(spot_at_expiry, dtype=float)
    return call_payoff(s, strike) - put_payoff(s, strike) - call_premium + put_premium


def put_call_parity_residual(
    call_price: float,
    put_price: float,
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    dividend_yield: float = 0.0,
) -> float:
    """Residuo de paridad put-call europea.

    Debe ser cercano a cero cuando
    ``C - P = S0 exp(-qT) - K exp(-rT)``.
    """
    lhs = call_price - put_price
    rhs = spot * np.exp(-dividend_yield * expiry) - strike * np.exp(-rate * expiry)
    return float(lhs - rhs)


def strategy_table(spot_grid: ArrayLike, strike: float, call_premium: float = 0.0, put_premium: float = 0.0) -> dict[str, np.ndarray]:
    """Devuelve los payoffs de estrategias sinteticas principales en un grid."""
    s = np.asarray(spot_grid, dtype=float)
    return {
        "future_long": forward_payoff(s, strike, long=True),
        "future_short": forward_payoff(s, strike, long=False),
        "call_long": call_payoff(s, strike) - call_premium,
        "put_long": put_payoff(s, strike) - put_premium,
        "covered_call_future": covered_call_future(s, strike, call_premium),
        "opposite_covered_call_future": opposite_covered_call_future(s, strike, call_premium),
        "protective_put_long_future": protective_put_long_future(s, strike, put_premium),
        "protective_put_short_future": protective_put_short_future(s, strike, put_premium),
        "synthetic_forward": synthetic_forward_from_options(s, strike, call_premium, put_premium),
    }
