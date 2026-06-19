import numpy as np

from ingmat_edas.calculo_estocastico_finanzas import (
    brownian_2d,
    default_probabilities,
    heston_call_monte_carlo,
    ito_left_sum,
    scaled_random_walk,
)


def test_scaled_random_walk_shape():
    t, paths = scaled_random_walk(1.0, 10, n_paths=3, seed=1)
    assert t.shape == (11,)
    assert paths.shape == (3, 11)


def test_ito_left_sum_constant():
    w = np.array([0.0, 0.2, -0.1, 0.5])
    x = np.ones(3) * 2.0
    assert np.isclose(ito_left_sum(x, w), 2.0 * (w[-1] - w[0]))


def test_default_probabilities_shape():
    P = np.array([[0.8, 0.2, 0.0], [0.1, 0.7, 0.2], [0.0, 0.0, 1.0]])
    out = default_probabilities(P, horizons=4, default_index=2)
    assert out['cumulative'].shape == (4, 3)
    assert out['exact'].shape == (4, 3)
    assert np.all(out['exact'] >= -1e-12)


def test_brownian_2d_shapes():
    t, w1, w2 = brownian_2d(1.0, 20, n_paths=5, rho=0.25, seed=2)
    assert t.shape == (21,)
    assert w1.shape == w2.shape == (5, 21)


def test_heston_price_finite():
    res = heston_call_monte_carlo(n_paths=200, n_steps=20, seed=3)
    assert res['price'] >= 0.0
    assert np.isfinite(res['price'])
