from ingmat_finance.valuation import bs_price, bs_delta, bs_gamma
from ingmat_finance.valuation.monte_carlo import price_european_mc

S0, K, r, T, sigma = 42.0, 40.0, 0.03, 0.5, 0.20
call = bs_price(S0, K, r, T, sigma, option_type="call")
put = bs_price(S0, K, r, T, sigma, option_type="put")
mc, se = price_european_mc(S0, K, r, T, sigma, option_type="call", n_sims=100000, seed=7)
print(f"Call BS: {call:.4f}")
print(f"Put BS: {put:.4f}")
print(f"Call MC: {mc:.4f} +/- {1.96*se:.4f}")
print(f"Delta: {bs_delta(S0,K,r,T,sigma):.4f}; Gamma: {bs_gamma(S0,K,r,T,sigma):.6f}")
