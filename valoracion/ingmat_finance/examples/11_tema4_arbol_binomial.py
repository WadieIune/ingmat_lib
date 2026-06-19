import numpy as np

from ingmat_finance.valuation import (
    backward_induction_tree,
    binomial_european_formula_ud,
    build_recombining_tree,
    hull_white_ud_from_returns,
    risk_neutral_probability,
)

spot = 100.0
strike = 105.0
u = 1.1
d = 0.9
rate = 0.05
steps = 3
expiry = 3.0

dt = expiry / steps
q = risk_neutral_probability(u, d, rate, dt)
asset_tree = build_recombining_tree(spot, u, d, steps)
value_tree = backward_induction_tree(asset_tree, strike, rate, dt, q, option_type="call")
price_formula = binomial_european_formula_ud(spot, strike, rate, expiry, u, d, steps, "call")

print("q* =", round(q, 6))
print("arbol subyacente:", [np.round(x, 4).tolist() for x in asset_tree])
print("arbol opcion:", [np.round(x, 4).tolist() for x in value_tree])
print("precio formula =", round(price_formula, 6))

prices = np.array([29.56, 30.125, 28.56, 27.50, 28.125, 27.44, 27.06, 27.125, 28.69, 27.94, 27.25])
print("u,d desde retornos:", tuple(round(x, 6) for x in hull_white_ud_from_returns(prices)))
