import numpy as np

from ingmat_finance.portfolio import (
    covariance_from_rho_tuples,
    global_minimum_variance,
    minimum_variance_for_return,
    tangency_portfolio,
    capm_expected_return,
    beta_from_covariance,
)


def test_covariance_from_rho_tuples():
    cov = covariance_from_rho_tuples([0.2, 0.3], rho=[(0, 1, 0.5)])
    assert np.allclose(cov, [[0.04, 0.03], [0.03, 0.09]])


def test_global_minimum_variance_weights_sum_to_one():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    point = global_minimum_variance(cov, expected_returns=[0.08, 0.12])
    assert np.isclose(np.sum(point.weights), 1.0)
    assert point.variance > 0


def test_minimum_variance_target_return():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    point = minimum_variance_for_return(cov, [0.08, 0.12], 0.10)
    assert np.isclose(np.sum(point.weights), 1.0)
    assert np.isclose(point.expected_return, 0.10)


def test_tangency_portfolio_and_capm():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    point = tangency_portfolio(cov, [0.08, 0.12], 0.02)
    assert np.isclose(np.sum(point.weights), 1.0)
    assert capm_expected_return(1.0, 0.02, 0.10) == 0.10


def test_beta_from_covariance():
    assert np.isclose(beta_from_covariance(0.03, 0.02), 1.5)
