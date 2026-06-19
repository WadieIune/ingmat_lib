import numpy as np

from ingmat_finance.portfolio import annualized_return, max_drawdown, sharpe_ratio
from ingmat_finance.timeseries import apply_signal_strategy, negative_return_reversal_signal, prices_to_returns

rng = np.random.default_rng(42)
returns = 0.0002 + 0.01 * rng.standard_normal(500)
prices = 100 * np.cumprod(1 + returns)
asset_returns = prices_to_returns(prices)
signal = negative_return_reversal_signal(asset_returns, lag=1)
strategy_returns = apply_signal_strategy(asset_returns, signal, cash_return=0.0, transaction_cost=0.0001)

print("posicion media:", round(signal.mean(), 4))
print("retorno anualizado estrategia:", round(annualized_return(strategy_returns), 4))
print("sharpe estrategia:", round(sharpe_ratio(strategy_returns), 4))
print("max drawdown estrategia:", round(max_drawdown(strategy_returns), 4))
