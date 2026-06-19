from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike

from .payoffs import call_payoff, put_payoff


@dataclass(frozen=True)
class BinomialParameters:
    u: float
    d: float
    p: float
    dt: float


def risk_neutral_probability(u: float, d: float, rate: float, dt: float = 1.0, dividend_yield: float = 0.0) -> float:
    """Probabilidad neutral al riesgo de un paso binomial.

    `q*=(exp((r-q)dt)-d)/(u-d)`.
    """
    if not (0 < d < u):
        raise ValueError("Debe cumplirse 0 < d < u.")
    growth = math.exp((rate - dividend_yield) * dt)
    q = (growth - d) / (u - d)
    if not (0.0 <= q <= 1.0):
        raise ValueError("Parametros con arbitraje local: q no pertenece a [0, 1].")
    return float(q)


def crr_parameters(rate: float, volatility: float, dt: float, dividend_yield: float = 0.0) -> BinomialParameters:
    """Parametros Cox-Ross-Rubinstein."""
    if dt <= 0 or volatility < 0:
        raise ValueError("dt debe ser positivo y volatility no negativa.")
    u = math.exp(volatility * math.sqrt(dt))
    d = 1.0 / u
    p = risk_neutral_probability(u, d, rate, dt, dividend_yield)
    return BinomialParameters(u=u, d=d, p=p, dt=dt)


def jarrow_rudd_parameters(rate: float, volatility: float, dt: float, dividend_yield: float = 0.0) -> BinomialParameters:
    """Parametros Jarrow-Rudd exactos con p=1/2 y ajuste de martingala."""
    if dt <= 0 or volatility < 0:
        raise ValueError("dt debe ser positivo y volatility no negativa.")
    p = 0.5
    growth = math.exp((rate - dividend_yield) * dt)
    b = math.exp(volatility * math.sqrt(dt))
    u = growth * 2.0 * b / (b + 1.0 / b)
    d = growth * 2.0 * (1.0 / b) / (b + 1.0 / b)
    if not (0 < d < u):
        raise ValueError("Parametros JR invalidos: no se cumple 0 < d < u.")
    return BinomialParameters(u=u, d=d, p=p, dt=dt)


def terminal_asset_prices(spot: float, steps: int, u: float, d: float) -> np.ndarray:
    """Precios terminales `S_N` para `k=0..N` subidas.

    Devuelve precios de menor a mayor: `S0*d^N, ..., S0*u^N`.
    """
    if steps < 0:
        raise ValueError("steps debe ser >= 0.")
    k = np.arange(steps + 1)
    return spot * (u ** k) * (d ** (steps - k))


def build_recombining_tree(spot: float, u: float, d: float, steps: int) -> list[np.ndarray]:
    """Arbol recombinante de precios del subyacente.

    En el nivel `i` se usa la convencion docente `j = numero de bajadas`:
    `S_i(j)=S0*u^(i-j)*d^j`, de arriba a abajo.
    """
    if steps < 0:
        raise ValueError("steps debe ser no negativo.")
    if not (0 < d < u):
        raise ValueError("Debe cumplirse 0 < d < u.")
    tree: list[np.ndarray] = []
    for i in range(steps + 1):
        j = np.arange(i + 1)
        tree.append(spot * (u ** (i - j)) * (d ** j))
    return tree


def binomial_asset_tree(spot: float, steps: int, u: float, d: float) -> list[np.ndarray]:
    """Alias de `build_recombining_tree`."""
    return build_recombining_tree(spot, u, d, steps)


def binomial_j_star_call(spot: float, strike: float, u: float, d: float, steps: int) -> int:
    """Indice maximo de bajadas que puede contribuir al payoff positivo de una call."""
    if steps < 0:
        raise ValueError("steps debe ser no negativo.")
    if spot <= 0 or strike <= 0:
        raise ValueError("spot y strike deben ser positivos.")
    if not (0 < d < u):
        raise ValueError("Debe cumplirse 0 < d < u.")
    raw = math.ceil(math.log(strike / (u**steps * spot)) / math.log(d / u))
    return int(min(max(raw, 0), steps))


def _payoff(st: ArrayLike, strike: float, option_type: str) -> np.ndarray:
    t = option_type.lower()[0]
    if t == "c":
        return call_payoff(st, strike)
    if t == "p":
        return put_payoff(st, strike)
    raise ValueError("option_type debe empezar por 'c' o 'p'.")


def backward_induction_tree(
    asset_tree: list[ArrayLike],
    strike: float,
    rate: float,
    dt: float,
    risk_neutral_prob: float,
    option_type: str = "call",
    american: bool = False,
) -> list[np.ndarray]:
    """Arbol de valor por induccion hacia atras.

    `asset_tree` debe seguir la convencion `j = bajadas` de `build_recombining_tree`.
    """
    if not asset_tree:
        raise ValueError("asset_tree no puede estar vacio.")
    if dt <= 0:
        raise ValueError("dt debe ser positivo.")
    if not (0.0 <= risk_neutral_prob <= 1.0):
        raise ValueError("risk_neutral_prob debe estar en [0, 1].")
    q = risk_neutral_prob
    values = _payoff(np.asarray(asset_tree[-1], dtype=float), strike, option_type)
    tree: list[np.ndarray] = [np.array([], dtype=float) for _ in asset_tree]
    tree[-1] = values
    disc = math.exp(-rate * dt)
    for i in range(len(asset_tree) - 2, -1, -1):
        next_values = tree[i + 1]
        node_values = disc * (q * next_values[:-1] + (1.0 - q) * next_values[1:])
        if american:
            node_values = np.maximum(node_values, _payoff(np.asarray(asset_tree[i], dtype=float), strike, option_type))
        tree[i] = node_values
    return tree


def binomial_value_tree(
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
) -> list[np.ndarray]:
    """Arbol completo de valores del derivado usando CRR o Jarrow-Rudd."""
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    dt = expiry / steps
    params = crr_parameters(rate, volatility, dt, dividend_yield) if specification.lower() == "crr" else jarrow_rudd_parameters(rate, volatility, dt, dividend_yield)
    asset_tree = build_recombining_tree(spot, params.u, params.d, steps)
    return backward_induction_tree(asset_tree, strike, rate, dt, params.p, option_type, american=style.lower().startswith("a"))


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
    return float(binomial_value_tree(spot, strike, rate, expiry, volatility, steps, option_type, style, dividend_yield, specification)[0][0])


def binomial_european_formula(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    steps: int,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    specification: str = "crr",
) -> float:
    """Precio europeo por suma binomial explicita usando CRR o Jarrow-Rudd."""
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    dt = expiry / steps
    params = crr_parameters(rate, volatility, dt, dividend_yield) if specification.lower() == "crr" else jarrow_rudd_parameters(rate, volatility, dt, dividend_yield)
    k = np.arange(steps + 1)
    st = spot * (params.u ** k) * (params.d ** (steps - k))
    payoff = _payoff(st, strike, option_type)
    probs = np.array([math.comb(steps, int(i)) for i in k], dtype=float) * (params.p ** k) * ((1.0 - params.p) ** (steps - k))
    return float(math.exp(-rate * expiry) * np.sum(probs * payoff))


def binomial_european_formula_ud(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    u: float,
    d: float,
    steps: int,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Formula binomial europea cuando `u` y `d` vienen dados.

    Es la version directa del calculo `j*` y `V0` del notebook del Tema 4.
    """
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    dt = expiry / steps
    q = risk_neutral_probability(u, d, rate, dt, dividend_yield)
    j = np.arange(steps + 1)  # numero de bajadas
    st = spot * (u ** (steps - j)) * (d ** j)
    payoff = _payoff(st, strike, option_type)
    probs = np.array([math.comb(steps, int(k)) for k in j], dtype=float) * (q ** (steps - j)) * ((1.0 - q) ** j)
    return float(math.exp(-rate * expiry) * np.sum(probs * payoff))


def root_delta(
    spot: float,
    strike: float,
    rate: float,
    expiry: float,
    volatility: float,
    steps: int,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    specification: str = "crr",
) -> float:
    """Delta inicial del arbol a partir de los dos nodos del primer paso."""
    if steps < 1:
        raise ValueError("steps debe ser >= 1.")
    dt = expiry / steps
    params = crr_parameters(rate, volatility, dt, dividend_yield) if specification.lower() == "crr" else jarrow_rudd_parameters(rate, volatility, dt, dividend_yield)
    if steps == 1:
        up_val = _payoff(np.array([spot * params.u]), strike, option_type)[0]
        down_val = _payoff(np.array([spot * params.d]), strike, option_type)[0]
    else:
        up_val = binomial_price(spot * params.u, strike, rate, expiry - dt, volatility, steps - 1, option_type, "european", dividend_yield, specification)
        down_val = binomial_price(spot * params.d, strike, rate, expiry - dt, volatility, steps - 1, option_type, "european", dividend_yield, specification)
    return float((up_val - down_val) / (spot * params.u - spot * params.d))


def hull_white_ud_from_returns(prices: ArrayLike, ddof: int = 1) -> tuple[float, float, float, float]:
    """Estimacion simple de `u` y `d` a partir de retornos simples.

    Replica la regla docente del notebook de Tema 4: `u=1+mu+sigma`,
    `d=1+mu-sigma`. Devuelve `(u, d, mu, sigma)`.
    """
    s = np.asarray(prices, dtype=float).reshape(-1)
    if s.size < 2 or np.any(s <= 0):
        raise ValueError("Se necesitan al menos dos precios positivos.")
    r = s[1:] / s[:-1] - 1.0
    mu = float(np.mean(r))
    sigma = float(np.std(r, ddof=ddof))
    return float(1.0 + mu + sigma), float(1.0 + mu - sigma), mu, sigma


def simulate_binomial_paths(
    spot: float,
    u: float,
    d: float,
    p: float,
    steps: int,
    n_paths: int = 10000,
    seed: int | None = None,
) -> np.ndarray:
    """Simula sendas del subyacente en un arbol binomial."""
    if steps < 1 or n_paths < 1:
        raise ValueError("steps y n_paths deben ser >= 1.")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p debe estar en [0, 1].")
    rng = np.random.default_rng(seed)
    up = rng.random((int(n_paths), int(steps))) < p
    factors = np.where(up, u, d)
    return np.c_[np.full(int(n_paths), spot), spot * np.cumprod(factors, axis=1)]
