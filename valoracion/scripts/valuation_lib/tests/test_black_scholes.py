import math
from ingmat_finance.valuation import bs_price, bs_delta


def test_put_call_parity():
    s, k, r, t, vol = 42.0, 40.0, 0.03, 0.5, 0.20
    c = bs_price(s, k, r, t, vol, option_type="call")
    p = bs_price(s, k, r, t, vol, option_type="put")
    assert abs((c - p) - (s - k * math.exp(-r*t))) < 1e-10


def test_delta_range():
    d = bs_delta(42, 40, 0.03, 0.5, 0.2, option_type="call")
    assert 0 < d < 1
