"""Modulo 2: calculo estocastico aplicado a finanzas.

Este subpaquete recoge utilidades docentes para traducir a Python los ejemplos
originalmente montados en hojas Excel: caminos aleatorios, cadenas de Markov,
Browniano, Poisson, integrales de Ito, Heston, Vasicek y credito por ratings.
"""

from .continuous import (
    brownian_2d,
    brownian_bridge,
    brownian_motion,
    brownian_motion_from_random_walk,
    poisson_count_paths,
    poisson_process_arrivals,
)
from .discrete import (
    default_probabilities,
    gambler_ruin_probability,
    markov_chain_paths,
    n_step_transition,
    scaled_random_walk,
    simple_random_walk,
    simulate_rating_bond_payoff,
)
from .ito import ito_left_sum, simulate_ito_integrals
from .pricing import (
    black_scholes_price,
    heston_call_monte_carlo,
    vasicek_exact_path_finance,
    vasicek_fit_mle_finance,
)

__all__ = [
    'black_scholes_price',
    'brownian_2d',
    'brownian_bridge',
    'brownian_motion',
    'brownian_motion_from_random_walk',
    'default_probabilities',
    'gambler_ruin_probability',
    'heston_call_monte_carlo',
    'ito_left_sum',
    'markov_chain_paths',
    'n_step_transition',
    'poisson_count_paths',
    'poisson_process_arrivals',
    'scaled_random_walk',
    'simple_random_walk',
    'simulate_ito_integrals',
    'simulate_rating_bond_payoff',
    'vasicek_exact_path_finance',
    'vasicek_fit_mle_finance',
]
