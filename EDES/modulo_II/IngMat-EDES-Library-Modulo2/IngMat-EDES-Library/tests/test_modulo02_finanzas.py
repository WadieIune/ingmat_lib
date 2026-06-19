import numpy as np

from calculo_estocasticos_finanzas import (
    black_scholes_call,
    brownian_bridge_from_motion,
    default_probabilities,
    gambler_ruin_probability,
    maximum_chain_uniform_transition,
    simulate_brownian_motion,
    simulate_correlated_brownian_2d,
    vasicek_mean_var,
)


def test_gambler_ruin_symmetric():
    assert np.isclose(gambler_ruin_probability(5, 10, 0.5), 0.5)


def test_markov_maximum_transition_rows_sum():
    _, P = maximum_chain_uniform_transition()
    np.testing.assert_allclose(P.sum(axis=1), 1.0)


def test_default_absorbing_cumulative():
    P = np.array([[0.9, 0.1], [0.0, 1.0]])
    out = default_probabilities(P, horizon=3, default_state=1)
    np.testing.assert_allclose(out["cumulative"][:, 0], [0.1, 0.19, 0.271])


def test_brownian_bridge_endpoints_zero():
    t, w = simulate_brownian_motion(1.0, 10, n_paths=3, seed=1)
    b = brownian_bridge_from_motion(t, w)
    np.testing.assert_allclose(b[:, 0], 0.0)
    np.testing.assert_allclose(b[:, -1], 0.0)


def test_correlated_brownian_shape():
    t, paths = simulate_correlated_brownian_2d(1.0, 20, rho=0.25, n_paths=4, seed=1)
    assert t.shape == (21,)
    assert paths.shape == (4, 2, 21)


def test_black_scholes_known_positive():
    assert black_scholes_call(100, 100, 0.03, 0.2, 1.0) > 0


def test_vasicek_initial_moments():
    mean, var = vasicek_mean_var([0.0], 0.5, 0.03, 0.01, 0.04)
    np.testing.assert_allclose(mean, [0.04])
    np.testing.assert_allclose(var, [0.0])
