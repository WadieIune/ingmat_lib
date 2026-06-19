# Modulo de Riesgos

Primera salida del modulo:

- `latex/modulo_riesgos.tex`: documento principal LaTeX.
- `latex/sections/`: capitulos por bloque.
- `code/risk_options.py`: Black-Scholes, griegas, P&L Taylor, VaR delta-normal/delta-gamma.
- `code/var_models.py`: VaR historico, ponderado, parametrico, Monte Carlo, ES y backtesting.
- `code/structural_liquidity_risk.py`: gap de reprecio, sensibilidad NII/EVE, LCR y NSFR.
- `code/run_examples.py`: script que ejecuta todos los ejemplos.

## Compilar LaTeX

Desde la carpeta `latex`:

```bash
pdflatex modulo_riesgos.tex
pdflatex modulo_riesgos.tex
```

## Ejecutar ejemplos Python

Desde la carpeta `code`:

```bash
python run_examples.py
```

## Notas

- Las volatilidades se expresan en tanto por uno: 20% = 0.20.
- En los codigos, P&L positivo significa ganancia y VaR/ES se reportan como perdida positiva.
- El material no incluye redes neuronales.
