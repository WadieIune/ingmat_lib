from ingmat_finance.valuation import bs_cash_binary

spot, r, T, sigma = 10500, 0.0032, 22/365, 0.35
for k in [10000, 10100, 12600, 12700, 14600]:
    put_bin = bs_cash_binary(spot, k, r, T, sigma, option_type="put")
    call_bin = bs_cash_binary(spot, k, r, T, sigma, option_type="call")
    df = __import__('math').exp(-r*T)
    print(f"K={k:5.0f} P(S_T<K)={put_bin/df:.4%} P(S_T>K)={call_bin/df:.4%}")
