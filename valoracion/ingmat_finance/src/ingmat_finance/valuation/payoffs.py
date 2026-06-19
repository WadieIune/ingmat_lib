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


def intrinsic_value(spot: ArrayLike, strike: ArrayLike, option_type: str = "call") -> np.ndarray:
    """Valor intrinseco de una call/put para una o varias strikes.

    Es la funcion `VI` de los notebooks del Tema 2 en forma vectorizada.
    """
    s = _as_array(spot)
    k = _as_array(strike)
    if option_type.lower()[0] == "c":
        return np.maximum(s - k, 0.0)
    if option_type.lower()[0] == "p":
        return np.maximum(k - s, 0.0)
    raise ValueError("option_type debe empezar por 'c' o 'p'.")


def time_value(premium: ArrayLike, spot: ArrayLike, strike: ArrayLike, option_type: str = "call") -> np.ndarray:
    """Valor temporal: prima menos valor intrinseco."""
    return _as_array(premium) - intrinsic_value(spot, strike, option_type)


def future_long_short_call(spot_at_expiry: ArrayLike, strike: float, call_premium: float = 0.0) -> np.ndarray:
    """Futuro largo + call corta: estrategia equivalente a put corta.

    Payoff neto: `S_T-K - (S_T-K)^+ + C`.
    """
    s = _as_array(spot_at_expiry)
    return forward_payoff(s, strike, long=True) - call_payoff(s, strike) + call_premium


def future_short_long_call(spot_at_expiry: ArrayLike, strike: float, call_premium: float = 0.0) -> np.ndarray:
    """Futuro corto + call larga: estrategia equivalente a put larga."""
    s = _as_array(spot_at_expiry)
    return forward_payoff(s, strike, long=False) + call_payoff(s, strike) - call_premium


def future_long_long_put(spot_at_expiry: ArrayLike, strike: float, put_premium: float = 0.0) -> np.ndarray:
    """Futuro largo + put larga: estrategia equivalente a call larga."""
    s = _as_array(spot_at_expiry)
    return forward_payoff(s, strike, long=True) + put_payoff(s, strike) - put_premium


def future_short_short_put(spot_at_expiry: ArrayLike, strike: float, put_premium: float = 0.0) -> np.ndarray:
    """Futuro corto + put corta: estrategia equivalente a call corta."""
    s = _as_array(spot_at_expiry)
    return forward_payoff(s, strike, long=False) - put_payoff(s, strike) + put_premium
