import numpy as np
from ingmat_finance.risk.backtesting import kupiec_pof, basel_traffic_light

rng = np.random.default_rng(11)
pnl = rng.normal(0.0, 1.0, size=250)
var_99 = np.full_like(pnl, 2.326)  # VaR 99% para sigma=1
result = kupiec_pof(pnl, var_99, alpha=0.99)
print(result)
print("semaforo:", basel_traffic_light(result.exceptions, observations=result.observations, alpha=0.99))
