from ingmat_finance.valuation import bs_price, bs_delta, bs_gamma
from ingmat_finance.risk import delta_gamma_var_one_factor

n = 1000
S, K, r, T, sigma, q = 75, 75, 0.03, 5/252, 0.50, 0.0
price = bs_price(S, K, r, T, sigma, q, "call") * n
delta = bs_delta(S, K, r, T, sigma, q, "call") * n
gamma = bs_gamma(S, K, r, T, sigma, q) * n
var_dg = delta_gamma_var_one_factor(S, delta, gamma, sigma, alpha=0.95, horizon_days=1)
print(f"Precio total opcion: {price:,.2f}")
print(f"Delta total: {delta:,.2f}; Gamma total: {gamma:,.4f}")
print(f"VaR delta-gamma: {var_dg:,.2f}")
