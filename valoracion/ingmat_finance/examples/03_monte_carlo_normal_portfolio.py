import numpy as np
from ingmat_finance.valuation import bs_price
from ingmat_finance.valuation.monte_carlo import simulate_normal_returns
from ingmat_finance.risk import monte_carlo_var_es

quotes = np.array([17.0, 20.0, 20.0, 0.8])
shares = np.array([100.0, -10.0, 50.0, 0.0])
position_values = np.array([17*100, 20*(-10), 20*50*0.8, 0.0])
vols = np.array([0.25, 0.12, 0.17, 0.15])
corr = np.array([
    [1.00, 0.20, 0.38, 0.30],
    [0.20, 1.00, 0.10, 0.25],
    [0.38, 0.10, 1.00, 0.20],
    [0.30, 0.25, 0.20, 1.00],
])
rets = simulate_normal_returns(vols, corr, horizon_days=5, n_sims=50000, seed=3)
# cartera lineal: TEF, BBVA, IBM convertido por FX
pnl_linear = rets @ position_values
# derivado: call corta sobre TEF, revalorada por escenarios de spot
tef_next = quotes[0] * (1 + rets[:, 0])
call_today = bs_price(quotes[0], 20, 0.03, 1.0, 0.25, option_type="call")
call_next = bs_price(tef_next, 20, 0.03, 1.0 - 5/252, 0.25, option_type="call")
pnl_call_short = -150 * (call_next - call_today)
pnl = pnl_linear + pnl_call_short
var, es = monte_carlo_var_es(pnl, alpha=0.95)
print(f"VaR MC 95%: {var:,.2f}")
print(f"TailVaR MC 95%: {es:,.2f}")
