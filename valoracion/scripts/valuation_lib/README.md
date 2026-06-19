# IngMat Finance

Libreria Python para el modulo de valoracion de activos financieros y aplicaciones a riesgo de mercado.

El repositorio separa dos capas:

- `ingmat_finance.valuation`: payoffs, estrategias, arboles binomiales, Black-Scholes, Black-76, caplets, FX options, volatilidad implicita y Monte Carlo.
- `ingmat_finance.risk`: VaR, TailVaR/Expected Shortfall, simulacion normal, VaR delta-normal, VaR delta-gamma de opciones, VaR de bonos por duracion, sensibilidades de curva y backtesting.

## Instalacion local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Estructura

```text
docs/modulo_1_2_1.tex             Documento teorico LaTeX del modulo 1.2.1
src/ingmat_finance/valuation      Modelos de valoracion
src/ingmat_finance/risk           Modelos de VaR y riesgo de mercado
examples                          Scripts reproducibles inspirados en las plantillas Excel
```

## Ejemplos principales

```bash
python examples/01_var_rentabilidades.py
python examples/02_black_scholes_monte_carlo.py
python examples/03_monte_carlo_normal_portfolio.py
python examples/04_bond_duration_var.py
python examples/05_bond_key_rate_var.py
python examples/06_delta_gamma_option_var.py
python examples/07_backtesting_var.py
python examples/08_arbitrary_payoff.py
python examples/09_implied_probabilities.py
```

Los ejemplos usan datos sinteticos o parametros de clase para que puedan ejecutarse sin proveedores externos.
