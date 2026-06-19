import numpy as np

from ingmat_finance.stochastic import (
    simulate_wiener_paths,
    simulate_gbm_paths,
    gbm_expectation,
    estimate_gbm_moments,
    estimate_gbm_mle_euler,
    estimate_gbm_nonparametric,
    rmse,
    mape,
)


def test_wiener_paths_shape_and_start():
    times, paths = simulate_wiener_paths(horizon=1.0, steps=10, n_paths=3, seed=123)
    assert times.shape == (11,)
    assert paths.shape == (3, 11)
    assert np.allclose(paths[:, 0], 0.0)


def test_gbm_paths_positive_and_mean_shape():
    times, wiener, paths = simulate_gbm_paths(spot=100.0, mu=0.05, sigma=0.2, horizon=1.0, steps=12, n_paths=2, seed=123)
    assert wiener.shape == (2, 13)
    assert paths.shape == (2, 13)
    assert np.all(paths > 0)
    assert gbm_expectation(100.0, 0.05, times).shape == times.shape


def test_gbm_estimators_on_simulated_data():
    _, _, paths = simulate_gbm_paths(spot=100.0, mu=0.08, sigma=0.15, horizon=2.0, steps=5000, n_paths=1, seed=321)
    prices = paths[0]
    dt = 2.0 / 5000
    est_mom = estimate_gbm_moments(prices, dt=dt)
    est_euler = estimate_gbm_mle_euler(prices, dt=dt)
    est_np = estimate_gbm_nonparametric(prices, dt=dt)
    assert est_mom.sigma > 0
    assert est_euler.sigma > 0
    assert est_np.sigma > 0
    assert abs(est_mom.sigma - 0.15) < 0.02


def test_validation_errors_metrics():
    actual = np.array([1.0, 2.0, 4.0])
    predicted = np.array([1.0, 2.0, 5.0])
    assert rmse(actual, predicted) > 0
    assert mape(actual, predicted) > 0
