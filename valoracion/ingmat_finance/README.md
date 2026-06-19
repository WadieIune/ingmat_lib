# IngMat Finance

Libreria Python para el modulo de valoracion de activos financieros, carteras y aplicaciones de riesgo de mercado.

La version `0.2.0` integra los notebooks docentes de los temas 2, 4, 5, 6, 7, 8, 9, 10 y el notebook de Empirical Mode Decomposition. Los notebooks originales quedan en `notebooks/originales` y el codigo extraido queda en `notebooks/converted` para trazabilidad.

## Instalacion local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Capas del paquete

```text
src/ingmat_finance/
├── valuation/    # Derivados: payoffs, estrategias, arboles, Black-Scholes, Black-76, MC
├── stochastic/   # Wiener, movimiento browniano geometrico, estimacion lognormal
├── portfolio/    # Lagrange, Markowitz, cartera tangente, CML, SML, CAPM, performance
├── risk/         # VaR, ES/TailVaR, bonos, sensibilidades, delta-gamma, backtesting
└── timeseries/   # EMD, features supervisadas y backtesting simple de estrategias
```

## Documentacion

```text
docs/modulo_1_2_1.tex                  Teoria del modulo 1.2.1
docs/modulo_1_2_2_practico_python.tex  Guia practica Python del modulo 1.2.2
docs/integracion_notebooks.md          Mapa de integracion de notebooks
```

## Ejemplos principales

### Valoracion y VaR ya incluidos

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

### Ampliacion con notebooks docentes

```bash
python examples/10_tema2_estrategias_sinteticas.py
python examples/11_tema4_arbol_binomial.py
python examples/12_tema5_6_wiener_lognormal_estimacion.py
python examples/13_tema8_9_markowitz.py
python examples/14_tema10_capm_cml.py
python examples/15_emd_timeseries_features.py
python examples/16_quant_strategy_backtest.py
```

## Funcionalidades nuevas integradas

- Estrategias sinteticas con futuros, calls y puts.
- Valor intrinseco, valor temporal y tablas de estrategias.
- Arboles binomiales recombinantes, induccion hacia atras, formula explicita y simulacion en arbol.
- Estimacion simple de parametros `u` y `d` desde retornos.
- Simulacion de proceso de Wiener y movimiento browniano geometrico.
- Estimacion lognormal por momentos, maxima verosimilitud tipo Euler y metodo no parametrico.
- Errores de validacion: RMSE, norma L2 y MAPE.
- Black-Scholes, griegas, binarias y aproximacion docente de la normal acumulada.
- Problema cuadratico con Lagrange.
- Cartera global de minima varianza y frontera eficiente de Markowitz.
- Cartera tangente, Capital Market Line, Security Market Line y CAPM.
- Metricas de performance: retorno anualizado, volatilidad, Sharpe, Calmar, max drawdown, tracking error e information ratio.
- Empirical Mode Decomposition ligera con `numpy` y `scipy`, sin depender de `pyhht` ni TensorFlow.
- Backtesting basico de estrategia sistematica con senal de retorno negativo.

## Nota sobre dependencias

La libreria evita dependencias pesadas en el nucleo. Para EMD se usa una implementacion propia ligera basada en `scipy.signal` y `scipy.interpolate`. Para redes neuronales o proveedores de datos externos, los notebooks originales se conservan como referencia, pero no son necesarios para ejecutar los ejemplos incluidos.
