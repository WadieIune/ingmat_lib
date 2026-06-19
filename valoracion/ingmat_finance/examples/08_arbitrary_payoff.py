import numpy as np
from ingmat_finance.valuation.payoffs import arbitrary_piecewise_payoff
from ingmat_finance.valuation.monte_carlo import simulate_gbm_terminal

S0, r, T, sigma = 42.0, 0.01, 0.5, 0.20
st = simulate_gbm_terminal(S0, r, T, sigma, n_sims=200000, seed=10)
# paga -3 si S<30, 5 si 40<=S<50, -2 si S>=60
payoff = arbitrary_piecewise_payoff(st, [(None, 30, -3), (40, 50, 5), (60, None, -2)])
price = np.exp(-r*T) * payoff.mean()
print(f"Precio MC payoff arbitrario: {price:.4f}")
