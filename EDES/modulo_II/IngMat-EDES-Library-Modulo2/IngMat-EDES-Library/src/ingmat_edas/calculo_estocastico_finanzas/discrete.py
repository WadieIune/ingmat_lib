"""Procesos discretos usados en calculo estocastico financiero."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

Array = np.ndarray


def simple_random_walk(
    n_steps: int,
    p_up: float = 0.5,
    x0: float = 0.0,
    step: float = 1.0,
    n_paths: int = 1,
    seed: int | None = None,
) -> Array:
    """Simula un camino aleatorio simple.

    El incremento toma el valor ``+step`` con probabilidad ``p_up`` y ``-step``
    con probabilidad ``1-p_up``. Devuelve una matriz ``(n_paths, n_steps+1)``.
    """
    if n_steps <= 0 or n_paths <= 0:
        raise ValueError('n_steps y n_paths deben ser positivos')
    if not 0.0 <= p_up <= 1.0:
        raise ValueError('p_up debe estar entre 0 y 1')
    rng = np.random.default_rng(seed)
    up = rng.random((n_paths, n_steps)) < p_up
    increments = np.where(up, step, -step)
    paths = np.concatenate(
        [np.full((n_paths, 1), float(x0)), float(x0) + np.cumsum(increments, axis=1)],
        axis=1,
    )
    return paths


def scaled_random_walk(
    T: float,
    n_steps: int,
    p_up: float = 0.5,
    x0: float = 0.0,
    n_paths: int = 1,
    seed: int | None = None,
) -> tuple[Array, Array]:
    """Camino aleatorio reescalado con salto espacial ``sqrt(dt)``.

    Es la version que aparece al construir el Browniano como limite del paseo
    aleatorio. Devuelve ``(t_grid, paths)``.
    """
    if T <= 0:
        raise ValueError('T debe ser positivo')
    dt = T / n_steps
    t_grid = np.linspace(0.0, T, n_steps + 1)
    paths = simple_random_walk(n_steps, p_up, x0, np.sqrt(dt), n_paths, seed)
    return t_grid, paths


def gambler_ruin_probability(n: int, N: int, p_up: float = 0.5) -> float:
    """Probabilidad de ruina antes de llegar a ``N`` empezando con fortuna ``n``."""
    if not 0 <= n <= N or N <= 0:
        raise ValueError('se requiere 0 <= n <= N y N > 0')
    if not 0.0 < p_up < 1.0:
        raise ValueError('p_up debe estar en (0,1)')
    if n == 0:
        return 1.0
    if n == N:
        return 0.0
    q = 1.0 - p_up
    if abs(p_up - q) < 1e-14:
        return 1.0 - n / N
    delta = q / p_up
    return float((delta**n - delta**N) / (1.0 - delta**N))


def _validate_transition_matrix(transition: ArrayLike) -> Array:
    P = np.asarray(transition, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError('transition debe ser una matriz cuadrada')
    if np.any(P < -1e-14):
        raise ValueError('transition no puede tener probabilidades negativas')
    row_sums = P.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-8):
        raise ValueError('cada fila de transition debe sumar 1')
    return np.clip(P, 0.0, 1.0)


def n_step_transition(transition: ArrayLike, n: int) -> Array:
    """Matriz de transicion a ``n`` periodos, ``P^n``."""
    if n < 0:
        raise ValueError('n debe ser no negativo')
    P = _validate_transition_matrix(transition)
    return np.linalg.matrix_power(P, n)


def markov_chain_paths(
    transition: ArrayLike,
    initial_state: int | ArrayLike,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> Array:
    """Simula sendas de una cadena de Markov homogenea finita."""
    P = _validate_transition_matrix(transition)
    n_states = P.shape[0]
    if n_steps <= 0 or n_paths <= 0:
        raise ValueError('n_steps y n_paths deben ser positivos')
    rng = np.random.default_rng(seed)
    paths = np.empty((n_paths, n_steps + 1), dtype=int)
    if np.isscalar(initial_state):
        paths[:, 0] = int(initial_state)
    else:
        init = np.asarray(initial_state, dtype=float)
        if init.shape != (n_states,) or not np.isclose(init.sum(), 1.0):
            raise ValueError('initial_state debe ser un entero o una distribucion inicial')
        paths[:, 0] = rng.choice(n_states, size=n_paths, p=init)
    if np.any((paths[:, 0] < 0) | (paths[:, 0] >= n_states)):
        raise ValueError('estado inicial fuera de rango')
    cumulative = np.cumsum(P, axis=1)
    cumulative[:, -1] = 1.0
    for j in range(n_steps):
        u = rng.random(n_paths)
        prev = paths[:, j]
        paths[:, j + 1] = [int(np.searchsorted(cumulative[state], uu, side='right')) for state, uu in zip(prev, u)]
    return paths


def default_probabilities(
    transition: ArrayLike,
    horizons: int,
    default_index: int = -1,
    initial_distribution: ArrayLike | None = None,
) -> dict[str, Array]:
    """Probabilidades acumuladas y exactas de default.

    Si ``initial_distribution`` es ``None``, devuelve una matriz con una fila por
    horizonte y una columna por rating inicial. Si se proporciona, devuelve un
    vector de cartera.
    """
    P = _validate_transition_matrix(transition)
    if horizons <= 0:
        raise ValueError('horizons debe ser positivo')
    d = default_index % P.shape[0]
    cumulative = []
    current = np.eye(P.shape[0])
    init = None if initial_distribution is None else np.asarray(initial_distribution, dtype=float)
    if init is not None and (init.shape != (P.shape[0],) or not np.isclose(init.sum(), 1.0)):
        raise ValueError('initial_distribution debe sumar 1 y tener dimension correcta')
    for _ in range(horizons):
        current = current @ P
        if init is None:
            cumulative.append(current[:, d])
        else:
            cumulative.append((init @ current)[d])
    cumulative_arr = np.asarray(cumulative)
    previous = np.concatenate([np.zeros_like(cumulative_arr[:1]), cumulative_arr[:-1]], axis=0)
    exact = cumulative_arr - previous
    return {'cumulative': cumulative_arr, 'exact': exact}


@dataclass(frozen=True)
class BondRatingPayoffResult:
    paths: Array
    cashflows: Array
    discounted_cashflows: Array
    price: float
    standard_error: float


def simulate_rating_bond_payoff(
    transition: ArrayLike,
    initial_state: int,
    maturity: int,
    coupon_better_or_equal: float = 0.05,
    coupon_worse: float = 0.03,
    recovery: float = 0.10,
    discount_rate: float = 0.01,
    n_paths: int = 10000,
    default_state: int = -1,
    seed: int | None = None,
) -> BondRatingPayoffResult:
    """Bono con cupon dependiente del rating y recovery si entra en default.

    Se asume que los estados estan ordenados de mejor a peor y que el estado de
    default es absorbente. El nominal se devuelve al vencimiento si no hay default.
    """
    P = _validate_transition_matrix(transition)
    d = default_state % P.shape[0]
    paths = markov_chain_paths(P, initial_state, maturity, n_paths, seed)
    cashflows = np.zeros((n_paths, maturity), dtype=float)
    active = np.ones(n_paths, dtype=bool)
    for year in range(1, maturity + 1):
        state = paths[:, year]
        just_default = active & (state == d)
        cashflows[just_default, year - 1] = recovery
        still_active = active & (state != d)
        better_or_equal = state <= initial_state
        cashflows[still_active & better_or_equal, year - 1] = coupon_better_or_equal
        cashflows[still_active & ~better_or_equal, year - 1] = coupon_worse
        active[just_default] = False
    cashflows[active, -1] += 1.0
    discount = np.exp(-discount_rate * np.arange(1, maturity + 1))
    discounted = cashflows * discount
    pv = discounted.sum(axis=1)
    return BondRatingPayoffResult(
        paths=paths,
        cashflows=cashflows,
        discounted_cashflows=discounted,
        price=float(np.mean(pv)),
        standard_error=float(np.std(pv, ddof=1) / np.sqrt(n_paths)),
    )
