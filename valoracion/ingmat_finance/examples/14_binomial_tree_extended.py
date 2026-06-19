"""Arbol binomial extendido: formula, arbol e induccion hacia atras."""

import numpy as np

from ingmat_finance.valuation import (
    risk_neutral_probability,
    binomial_european_formula_ud,
    build_recombining_tree,
    backward_induction_tree,
)


if __name__ == "__main__":
    spot, strike = 100.0, 105.0
    u, d = 1.1, 0.9
    rate = 0.05
    expiry = 3.0
    steps = 3
    dt = expiry / steps

    q = risk_neutral_probability(u, d, rate, dt)
    price_formula = binomial_european_formula_ud(spot, strike, rate, expiry, u, d, steps, "call")
    asset_tree = build_recombining_tree(spot, u, d, steps)
    value_tree = backward_induction_tree(asset_tree, strike, rate, dt, q, "call")

    print("q*:", round(q, 4))
    print("Precio por formula:", round(price_formula, 4))
    print("Precio por induccion:", round(float(value_tree[0][0]), 4))
    print("Arbol subyacente:")
    for level in asset_tree:
        print(np.round(level, 4))
    print("Arbol opcion:")
    for level in value_tree:
        print(np.round(level, 4))
