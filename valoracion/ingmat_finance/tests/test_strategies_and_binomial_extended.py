import numpy as np

from ingmat_finance.valuation import (
    moneyness_label,
    covered_call_future,
    opposite_covered_call_future,
    protective_put_long_future,
    protective_put_short_future,
    synthetic_forward_from_options,
    forward_payoff,
    call_payoff,
    put_payoff,
    risk_neutral_probability,
    binomial_european_formula_ud,
    build_recombining_tree,
    backward_induction_tree,
)


def test_moneyness_label():
    labels = moneyness_label([90, 100, 110], 100, "call")
    assert labels.tolist() == ["OTM", "ATM", "ITM"]
    labels_put = moneyness_label([90, 100, 110], 100, "put")
    assert labels_put.tolist() == ["ITM", "ATM", "OTM"]


def test_synthetic_strategy_identities_without_premia():
    s = np.linspace(50, 150, 11)
    k = 100.0
    assert np.allclose(synthetic_forward_from_options(s, k), forward_payoff(s, k))
    assert np.allclose(covered_call_future(s, k), -put_payoff(s, k))
    assert np.allclose(opposite_covered_call_future(s, k), put_payoff(s, k))
    assert np.allclose(protective_put_long_future(s, k), call_payoff(s, k))
    assert np.allclose(protective_put_short_future(s, k), -call_payoff(s, k))


def test_binomial_formula_matches_backward_induction():
    spot, strike, u, d, rate, expiry, steps = 100.0, 105.0, 1.1, 0.9, 0.05, 3.0, 3
    dt = expiry / steps
    q = risk_neutral_probability(u, d, rate, dt)
    price_formula = binomial_european_formula_ud(spot, strike, rate, expiry, u, d, steps, "call")
    asset_tree = build_recombining_tree(spot, u, d, steps)
    value_tree = backward_induction_tree(asset_tree, strike, rate, dt, q, "call")
    assert np.isclose(price_formula, value_tree[0][0])
