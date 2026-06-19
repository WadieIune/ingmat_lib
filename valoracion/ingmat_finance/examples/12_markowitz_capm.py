"""Carteras de Markowitz, CML y CAPM."""

import numpy as np

from ingmat_finance.portfolio import (
    covariance_from_rho_tuples,
    global_minimum_variance,
    efficient_frontier,
    tangency_portfolio,
    capm_expected_return,
)


if __name__ == "__main__":
    sigma = np.array([0.15, 0.02, 0.30])
    rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.20)]
    cov = covariance_from_rho_tuples(sigma, rho)
    expected = np.array([0.30, 0.20, 0.50])

    gmv = global_minimum_variance(cov, expected)
    print("GMV pesos:", np.round(gmv.weights, 4))
    print("GMV rendimiento/riesgo:", round(gmv.expected_return, 4), round(gmv.volatility, 4))

    frontier = efficient_frontier(cov, expected, n_points=5)
    print("Frontera eficiente:")
    for point in frontier:
        print(round(point.expected_return, 4), round(point.volatility, 4), np.round(point.weights, 3))

    for rf in [0.01, 0.02, 0.03]:
        point = tangency_portfolio(cov, expected, rf)
        print(f"rf={rf:.2%} tangency weights={np.round(point.weights, 3)} return={point.expected_return:.2%} vol={point.volatility:.2%}")

    betas = np.array([0.8, 1.0, 1.3])
    print("CAPM:", np.round(capm_expected_return(betas, 0.02, 0.10), 4))
