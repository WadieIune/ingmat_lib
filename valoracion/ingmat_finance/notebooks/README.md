# Notebooks fuente y versiones convertidas

Esta carpeta conserva la trazabilidad de los notebooks docentes integrados en la libreria `ingmat_finance`.

- `originales/`: notebooks `.ipynb` recibidos como material fuente.
- `converted/`: conversiones `.py` extraidas para auditoria y revision rapida.
- `../docs/integracion_notebooks.md`: mapa de integracion hacia modulos, ejemplos y tests.

## Mapa rapido

| Notebook | Contenido docente | Modulos Python integrados |
|---|---|---|
| `codigos_Python_tema2.ipynb` | Valor intrinseco, moneyness y estrategias sinteticas con futuro, call y put | `valuation.payoffs`, `valuation.strategies` |
| `codigo_tema4.ipynb` | Formula binomial, `j_star`, arbol recombinante, induccion hacia atras y simulacion en arbol | `valuation.binomial` |
| `Tema5_Sim_Proceso_Wiener.ipynb`, `codigos_tema5.ipynb` | Simulacion de Wiener y movimiento browniano geometrico | `stochastic.processes` |
| `codigos_tema6_clase9.ipynb` | Estimacion MME, MMV/Euler, MMNP, validacion, medias teoricas e intervalos | `stochastic.estimation` |
| `codigos_tema7.ipynb` | Black-Scholes y aproximacion docente a la normal acumulada | `valuation.black_scholes` |
| `codigos_tema8.ipynb` | Problema cuadratico con restricciones por Lagrange | `portfolio.markowitz` |
| `codigos_tema9.ipynb` | Cartera de minima varianza y frontera eficiente | `portfolio.markowitz` |
| `codigos_tema10vf.ipynb` | Cartera mixta, CML, SML y CAPM | `portfolio.markowitz` |
| `Semana9_Empirical_Mode_Decomposition.ipynb` | EMD, retardos supervisados y Hilbert | `timeseries.emd`, `timeseries.features` |
