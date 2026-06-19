import numpy as np

from ingmat_finance.portfolio import (
    covariance_from_rho_tuples,
    efficient_frontier,
    global_minimum_variance,
    minimum_variance_for_return,
)

sigma = np.array([0.15, 0.02, 0.30])
rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.20)]
C = covariance_from_rho_tuples(sigma, rho)
mu = np.array([0.30, 0.20, 0.50])

gmv = global_minimum_variance(C, mu)
print("GMV pesos:", np.round(gmv.weights, 6))
print("GMV retorno y riesgo:", round(gmv.expected_return, 6), round(gmv.volatility, 6))

p = minimum_variance_for_return(C, mu, target_return=0.30)
print("min var para retorno 30%:", np.round(p.weights, 6), round(p.volatility, 6))

frontier = efficient_frontier(C, mu, n_points=5)
print("frontera:")
for point in frontier:
    print(round(point.volatility, 6), round(point.expected_return, 6), np.round(point.weights, 4))
