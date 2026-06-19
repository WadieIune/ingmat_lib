import numpy as np

from ingmat_finance.valuation import strategy_table, time_value, intrinsic_value

spot_grid = np.array([80, 90, 100, 110, 120], dtype=float)
strike = 100.0
call_premium = 6.0
put_premium = 5.0

print("Valor intrinseco call:", intrinsic_value(spot_grid, strike, "call"))
print("Valor temporal call:", time_value(call_premium, spot_grid, strike, "call"))

strategies = strategy_table(spot_grid, strike, call_premium, put_premium)
for name, values in strategies.items():
    print(f"{name:32s}", np.round(values, 2))
