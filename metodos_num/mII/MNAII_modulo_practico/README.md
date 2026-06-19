# Modulo practico - Metodos Numericos Aplicados II

Este paquete completa la cuarta iteracion del proyecto: scripts MATLAB y adaptacion a Python para el modulo practico de Metodos Numericos II.

La estructura sigue el orden del modulo teorico:

```text
MNAII_modulo_practico/
  matlab/
    comun/
    tema01_introduccion/
    tema02_disparo/
    tema03_diferencias_finitas/
    tema04_edp_intro/
    tema05_parabolicas_explicitas/
    tema06_parabolicas_implicitas/
    tema07_hiperbolicas/
    tema08_elipticas/
    tema09_elementos_finitos_1d/
    tema10_elementos_finitos_2d/
    originales_usuario/
  python/
    mna2/
    examples/
    tests/
```

## MATLAB

Desde la carpeta `MNAII_modulo_practico`, ejecutar:

```matlab
addpath(genpath('matlab'))
```

Los archivos subidos por el usuario estan conservados en `matlab/originales_usuario/`.
Las versiones normalizadas y ampliadas estan ordenadas por tema. Se anadieron funciones que no venian en los scripts aportados, especialmente Crank-Nicolson, condiciones Robin/Neumann basicas, SOR para elipticas y elementos finitos 1D/2D.

## Python

Instalacion local:

```bash
cd python
python -m pip install -e .
```

Uso rapido:

```python
import numpy as np
from mna2.bvp import finite_difference_linear_dirichlet

x, y = finite_difference_linear_dirichlet(
    p=lambda x: 0*x,
    q=lambda x: 0*x,
    r=lambda x: 0*x,
    a=0.0, b=1.0, alpha=0.0, beta=1.0, N=10,
)
print(np.max(np.abs(y - x)))
```

Pruebas basicas:

```bash
cd python
python -m unittest discover -s tests
```
