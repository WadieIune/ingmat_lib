# Integracion de notebooks docentes

Este documento registra como se han incorporado los notebooks al repositorio `ingmat-finance`.

## Notebooks incorporados

- `codigos_Python_tema2.ipynb`: payoffs, valor intrinseco, valor temporal y estrategias sinteticas.
- `codigo_tema4.ipynb`: arboles binomiales, formula explicita, induccion hacia atras y estimacion simple de `u` y `d`.
- `codigos_tema5.ipynb` y `Tema5_Sim_Proceso_Wiener.ipynb`: simulacion de Wiener y movimiento browniano geometrico.
- `codigos_tema6_clase9.ipynb`: estimacion MME, MMV, MMNP, errores e intervalos.
- `codigos_tema7.ipynb`: Black-Scholes y aproximacion docente de la normal acumulada.
- `codigos_tema8.ipynb`: problema cuadratico con Lagrange.
- `codigos_tema9.ipynb`: Markowitz, frontera eficiente y bala de carteras.
- `codigos_tema10vf.ipynb`: cartera mixta, CML, SML y CAPM.
- `Semana9_Empirical_Mode_Decomposition.ipynb`: EMD, retardos supervisados y features de serie temporal.

## Capas del paquete

| Capa | Contenido |
|---|---|
| `valuation` | Derivados: payoffs, estrategias, arboles, Black-Scholes, Black-76, Monte Carlo |
| `stochastic` | Wiener, GBM, estimacion lognormal, validacion de estimadores |
| `portfolio` | Lagrange, Markowitz, CML, SML, CAPM, performance |
| `risk` | VaR, TailVaR/ES, bonos, sensibilidades, backtesting |
| `timeseries` | EMD, datasets supervisados, backtesting simple de estrategias |

## Criterios de integracion

1. Los notebooks originales se conservan en `notebooks/originales`.
2. Las versiones `.py` extraidas se conservan en `notebooks/converted`.
3. El codigo reutilizable se ha movido a `src/ingmat_finance`.
4. Los scripts reproducibles se han dejado en `examples`.
5. Las funciones tienen validaciones de dimensiones y docstrings.
6. Se evitan dependencias pesadas en el nucleo; la EMD incluida usa `numpy` y `scipy`.
