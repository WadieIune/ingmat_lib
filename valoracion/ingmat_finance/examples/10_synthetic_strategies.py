"""Estrategias sinteticas con futuros, calls y puts."""

import numpy as np

from ingmat_finance.valuation import strategy_table, moneyness_label, intrinsic_value, time_value


if __name__ == "__main__":
    strike = 90.0
    call_premium = 5.0
    put_premium = 4.0
    spot_grid = np.linspace(50, 130, 9)

    print("Moneyness call:")
    print(list(zip(spot_grid, moneyness_label(spot_grid, strike, "call"))))

    option_prices = np.array([42, 35, 27, 20, 14, 9, 6, 4, 3], dtype=float)
    print("Valor intrinseco call:", intrinsic_value(spot_grid, strike, "call"))
    print("Valor temporal call:", time_value(option_prices, spot_grid, strike, "call"))

    table = strategy_table(spot_grid, strike, call_premium, put_premium)
    for name, values in table.items():
        print(f"{name:32s}", np.round(values, 2))
