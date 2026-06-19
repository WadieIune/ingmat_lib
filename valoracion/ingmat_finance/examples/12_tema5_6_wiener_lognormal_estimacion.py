import numpy as np

from ingmat_finance.stochastic import (
    estimate_all_gbm,
    gbm_confidence_interval,
    gbm_expectation,
    simulate_gbm_path,
)

# Serie sintetica reproducible para evitar proveedores externos.
t, _, prices = simulate_gbm_path(spot=100, mu=0.08, sigma=0.20, horizon=1.0, steps=252, seed=7)
estimates = estimate_all_gbm(prices, dt=1 / 252)

for label, est in estimates.items():
    print(label, f"mu={est.mu:.4f}", f"sigma={est.sigma:.4f}")

mme = estimates["MME"]
mean_path = gbm_expectation(prices[0], mme.mu, t)
lo, hi = gbm_confidence_interval(prices[0], mme.mu, mme.sigma, t, confidence=0.95)
print("primeros puntos media:", np.round(mean_path[:5], 4))
print("IC final 95%:", round(lo[-1], 4), round(hi[-1], 4))
