import numpy as np
from ingmat_finance.risk import key_rate_sensitivities, key_rate_var

rates = np.array([0.013,0.015,0.017,0.019,0.021,0.023,0.025,0.027,0.029,0.031])
vols = np.array([0.20,0.30,0.20,0.20,0.20,0.10,0.10,0.10,0.10,0.10])
rho = 0.20
corr = np.full((10,10), rho)
np.fill_diagonal(corr, 1.0)
sens = key_rate_sensitivities(face=10000, coupon_rate=0.05, maturity=10, rates=rates, bump=1e-4)
var = key_rate_var(sens, vols, corr, alpha=0.95, horizon_days=5)
print("Sensibilidades por nodo:", np.round(sens, 2))
print(f"VaR por sensibilidades de curva: {var:,.2f}")
