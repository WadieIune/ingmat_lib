# Ingenieria Matematica - UNIR

Coleccion de librerias y materiales docentes desarrollados para el Master en Ingenieria Matematica (UNIR). Cada subcarpeta es un modulo independiente con su codigo (Python y/o MATLAB), documentacion LaTeX y, cuando aplica, ejemplos y tests.

## Estructura del repositorio

```text
.
├── EDES/                # Ecuaciones diferenciales: modulo I y modulo II
│   ├── modulo_I/IngMat-EDES-Library/
│   └── modulo_II/IngMat-EDES-Library/ (+ Modulo2/Finanzas)
├── metodos_num/         # Metodos Numericos Aplicados
│   ├── mI/              # MNAI - Metodos Numericos I (MATLAB + Python)
│   └── mII/             # MNAII - Metodos Numericos II
├── modulo_riesgos/      # Riesgos de mercado, VaR, ALM, LCR/NSFR
│   ├── code/
│   └── latex/
├── optimizacion/        # Libreria de Optimizacion (MATLAB + Python)
│   └── optimizacion_libreria/
└── valoracion/          # IngMat Finance - valoracion, carteras y riesgo
    └── ingmat_finance/
```

## Modulos

### EDES - Ecuaciones diferenciales (`EDES/`)
Libreria y resumenes de los modulos I y II del bloque de ecuaciones diferenciales, con extension a aplicaciones financieras en el modulo II.

### Metodos Numericos Aplicados (`metodos_num/`)
- **`mI/`**: interpolacion (Newton, Lagrange, Hermite, splines), diferenciacion, integracion (Simpson, Gauss-*), PVI un paso/multipaso, sistemas lineales (Jacobi, Gauss-Seidel, SOR), ecuaciones y sistemas no lineales (Newton, Steffensen, Halley, Traub, Jarratt).
- **`mII/`**: continuacion del temario practico con material teorico en LaTeX.

### Modulo de Riesgos (`modulo_riesgos/`)
Black-Scholes, griegas, P&L Taylor, VaR delta-normal/delta-gamma, VaR historico/parametrico/MC, ES, backtesting, gap de reprecio, NII/EVE, LCR y NSFR. Documento LaTeX y ejemplos ejecutables.

### Optimizacion (`optimizacion/`)
Busqueda unidimensional (Fibonacci, seccion aurea), TSP (Held-Karp), enjambre de particulas (PSO), Lagrange simbolico, programacion lineal. Versiones MATLAB y Python con ejemplos por tema.

### Valoracion - IngMat Finance (`valoracion/`)
Paquete Python para valoracion de derivados (Black-Scholes, Black-76, arboles binomiales, MC), procesos estocasticos (Wiener, GBM), carteras (Markowitz, CAPM, CML, SML), riesgo (VaR, ES, sensibilidades, delta-gamma, backtesting) y series temporales (EMD).

## Uso

Cada modulo es autonomo. Consulta el `README.md` dentro de su carpeta para instrucciones especificas de instalacion y ejecucion. Ejemplos rapidos:

```bash
# Optimizacion (Python)
cd optimizacion/optimizacion_libreria/python
PYTHONPATH=. python examples/demo_tema07_tsp.py

# Valoracion
cd valoracion/ingmat_finance
pip install -e ".[dev]"
pytest

# Metodos Numericos I (Python)
cd metodos_num/mI/MNAI_modulo_practico/python
python -m pip install -e .
python -m pytest tests
```

## Dependencias generales

- Python 3.10+ con `numpy`, `scipy`, `matplotlib`, `pandas`, `sympy` (segun modulo).
- MATLAB R2021+ para los paquetes MATLAB (algunos requieren Optimization Toolbox o Symbolic Math Toolbox).
- LaTeX (TeX Live / MiKTeX) para compilar la documentacion `.tex`.

## Licencia

Material docente con fines academicos. Ver `LICENSE`.
