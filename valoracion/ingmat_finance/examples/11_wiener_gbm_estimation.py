"""Simulacion de Wiener/GBM y estimacion de parametros lognormales."""

import numpy as np

from ingmat_finance.stochastic import (
    simulate_wiener_paths,
    simulate_gbm_paths,
    estimate_all_gbm,
    gbm_expectation,
    gbm_confidence_interval,
    rmse,
)


if __name__ == "__main__":
    times, wiener = simulate_wiener_paths(horizon=1.0, steps=252, n_paths=3, seed=7)
    print("Primeros puntos Wiener:")
    print(np.round(wiener[:, :5], 4))

    true_mu = 0.08
    true_sigma = 0.20
    times, _, paths = simulate_gbm_paths(100.0, true_mu, true_sigma, horizon=1.0, steps=252, n_paths=1, seed=11)
    prices = paths[0]
    estimates = estimate_all_gbm(prices, dt=1 / 252)

    for name, est in estimates.items():
        fitted = gbm_expectation(prices[0], est.mu, times)
        print(f"{name:6s} mu={est.mu:.4f} sigma={est.sigma:.4f} RMSE={rmse(prices, fitted):.4f}")

    lower, upper = gbm_confidence_interval(prices[0], estimates["MME"].mu, estimates["MME"].sigma, times)
    print("IC 95% final:", round(lower[-1], 2), round(upper[-1], 2))
