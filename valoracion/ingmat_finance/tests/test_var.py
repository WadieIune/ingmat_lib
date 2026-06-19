import math
from ingmat_finance.risk import normal_var_es


def test_normal_var_example_order():
    sigma_daily = 0.40 / math.sqrt(252)
    var_ret, es_ret, _, _ = normal_var_es(0.0, sigma_daily, alpha=0.95, value=1.0)
    assert 0.041 < var_ret < 0.042
    assert es_ret > var_ret
