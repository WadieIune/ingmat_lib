from ingmat_finance.risk import bond_price, macaulay_duration, duration_var

bonds = [
    (100, 0.05, 10),
    (200, 0.06, 3),
    (150, 0.0425, 12),
    (100, 0.0515, 7),
    (300, 0.08, 20),
]
yield_level = 0.0525
annual_yield_vol = 0.02
for face, coupon, maturity in bonds:
    price = bond_price(face, coupon, maturity, yield_level)
    dur = macaulay_duration(face, coupon, maturity, yield_level)
    var = duration_var(price, dur, annual_yield_vol, alpha=0.95, horizon_days=5)
    print(f"Bono {maturity:2d}Y precio={price:8.2f} dur={dur:5.2f} VaR={var:8.2f}")
