import numpy as np
from ingmat_finance.risk import returns_from_values, historical_var, historical_expected_shortfall, normal_var_es

rng = np.random.default_rng(42)
valor_hoy = 12000.0
valores_futuros = valor_hoy * (1 + rng.normal(0.001, 0.025, size=2052))
r = returns_from_values(valores_futuros, current_value=valor_hoy)

var_pct, var_eur = historical_var(r, alpha=0.95, value=valor_hoy)
es_pct, es_eur = historical_expected_shortfall(r, alpha=0.95, value=valor_hoy)
print(f"VaR historico 95%: {var_pct:.2%} = {var_eur:,.2f} EUR")
print(f"TailVaR historico 95%: {es_pct:.2%} = {es_eur:,.2f} EUR")

var_n, es_n, var_n_eur, es_n_eur = normal_var_es(0.0, 0.25 * np.sqrt(3/252), alpha=0.95, value=20000)
print(f"VaR normal 3 dias: {var_n:.2%} = {var_n_eur:,.2f} EUR")
print(f"ES normal 3 dias: {es_n:.2%} = {es_n_eur:,.2f} EUR")
