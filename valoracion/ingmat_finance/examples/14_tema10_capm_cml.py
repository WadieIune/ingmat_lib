import numpy as np

from ingmat_finance.portfolio import (
    capm_expected_return,
    capital_market_line,
    covariance_from_rho_tuples,
    tangency_portfolio,
)

sigma = np.array([0.15, 0.02, 0.30])
rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.20)]
C = covariance_from_rho_tuples(sigma, rho)
mu = np.array([0.30, 0.20, 0.50])
rf = 0.03

market = tangency_portfolio(C, mu, rf)
print("Cartera tangente pesos:", np.round(market.weights, 6))
print("mu_M, sigma_M:", round(market.expected_return, 6), round(market.volatility, 6))

risks = np.array([0.0, market.volatility / 2, market.volatility])
print("CML:", np.round(capital_market_line(risks, rf, market.expected_return, market.volatility), 6))

betas = np.array([0.65, 1.0, 1.2, -0.2, -0.6])
print("CAPM:", np.round(capm_expected_return(betas, rf, market.expected_return), 6))
