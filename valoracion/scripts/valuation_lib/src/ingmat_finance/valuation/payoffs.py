from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _as_array(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=float)


def call_payoff(spot_at_expiry: ArrayLike, strike: float) -> np.ndarray:
    """Payoff de una call europea larga: max(S_T - K, 0)."""
    s = _as_array(spot_at_expiry)
    return np.maximum(s - strike, 0.0)


def put_payoff(spot_at_expiry: ArrayLike, strike: float) -> np.ndarray:
    """Payoff de una put europea larga: max(K - S_T, 0)."""
    s = _as_array(spot_at_expiry)
    return np.maximum(strike - s, 0.0)


def forward_payoff(spot_at_expiry: ArrayLike, delivery_price: float, long: bool = True) -> np.ndarray:
    """Payoff de un forward/futuro con entrega K."""
    s = _as_array(spot_at_expiry)
    payoff = s - delivery_price
    return payoff if long else -payoff


def option_payoff(spot_at_expiry: ArrayLike, strike: float, option_type: str = "call", position: float = 1.0) -> np.ndarray:
    """Payoff de una opcion vanilla larga/corta.

    Parameters
    ----------
    position:
        +1 para posicion larga, -1 para posicion corta, o numero de contratos.
    """
    t = option_type.lower()[0]
    if t == "c":
        payoff = call_payoff(spot_at_expiry, strike)
    elif t == "p":
        payoff = put_payoff(spot_at_expiry, strike)
    else:
        raise ValueError("option_type debe empezar por 'c' o 'p'.")
    return position * payoff


def profit_loss(payoff: ArrayLike, premium: float = 0.0, position: float = 1.0) -> np.ndarray:
    """Beneficio/perdida a vencimiento incorporando la prima.

    Para una posicion larga, se resta la prima. Para una posicion corta, la prima se cobra,
    lo que queda capturado con `position` si el payoff ya esta firmado.
    """
    return _as_array(payoff) - position * premium


def covered_call(spot_at_expiry: ArrayLike, strike: float, premium: float = 0.0) -> np.ndarray:
    """Subyacente/forward largo y call corta."""
    s = _as_array(spot_at_expiry)
    return (s - strike) - call_payoff(s, strike) + premium


def protective_put(spot_at_expiry: ArrayLike, strike: float, premium: float = 0.0) -> np.ndarray:
    """Subyacente/forward largo y put larga."""
    s = _as_array(spot_at_expiry)
    return (s - strike) + put_payoff(s, strike) - premium


def arbitrary_piecewise_payoff(spot_at_expiry: ArrayLike, intervals: list[tuple[float | None, float | None, float]]) -> np.ndarray:
    """Payoff definido por tramos constantes.

    `intervals` contiene tuplas `(lower, upper, amount)`. Use `None` para infinito.
    El tramo incluye lower y excluye upper, salvo upper=None.
    """
    s = _as_array(spot_at_expiry)
    out = np.zeros_like(s, dtype=float)
    for lower, upper, amount in intervals:
        mask = np.ones_like(s, dtype=bool)
        if lower is not None:
            mask &= s >= lower
        if upper is not None:
            mask &= s < upper
        out[mask] += amount
    return out
