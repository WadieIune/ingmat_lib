from ingmat_finance.valuation import bs_price, binomial_price


def test_binomial_close_to_black_scholes():
    bs = bs_price(100, 100, 0.03, 1.0, 0.2, option_type="call")
    bt = binomial_price(100, 100, 0.03, 1.0, 0.2, 200, option_type="call")
    assert abs(bs - bt) < 0.05
