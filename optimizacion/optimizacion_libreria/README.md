# IngMat - Libreria de Optimizacion

Libreria docente MATLAB/Python para el modulo de **Optimizacion**. Incluye los codigos originales entregados en clase, conversiones `.mlx` -> `.m`, funciones reutilizables y ejemplos por tema.

## Estructura

```text
optimizacion_libreria/
├── matlab/
│   ├── +optimlib/                 # funciones MATLAB reutilizables
│   ├── ejemplos/                  # demos por tema
│   └── originales/
│       ├── m_files/               # scripts .m subidos originalmente
│       └── mlx_convertidos/       # codigo extraido de los .mlx adjuntos
├── python/
│   ├── optimlib/                  # paquete Python equivalente
│   ├── examples/                  # demos por tema
│   └── tests/                     # pruebas basicas
└── docs/
    └── cobertura_temario.md
```

## Uso rapido en Python

Desde la carpeta `python`:

```bash
PYTHONPATH=. python examples/demo_tema07_tsp.py
PYTHONPATH=. python examples/demo_tema09_enjambre.py
```

Ejemplo minimo:

```python
import numpy as np
from optimlib import fibonacci_search, held_karp_tsp, pso

res = fibonacci_search(lambda x: (x - 2)**2, 0, 5)
print(res.x, res.fun)

D = np.array([[0, 10, 15, 20],
              [10, 0, 35, 25],
              [15, 35, 0, 30],
              [20, 25, 30, 0]], dtype=float)
print(held_karp_tsp(D).x)
```

## Uso rapido en MATLAB

Abrir MATLAB en la carpeta `matlab/ejemplos` y ejecutar:

```matlab
addpath(genpath('../'));
demo_tema02_unidimensional
```

O llamar directamente al paquete:

```matlab
addpath(genpath('matlab'));
f = @(x) x.^4 - 0.25;
[xopt,fopt,info] = optimlib.busqueda_fibonacci(f,-0.5,1,1e-6);
```

## Dependencias

Python:

- Requerido: `numpy`.
- Opcional: `scipy` para el wrapper `solve_linprog`; si no esta disponible, la libreria mantiene un simplex basico para problemas `Ax <= b, x >= 0`.
- Opcional: `sympy` para `solve_lagrange_sympy`.

MATLAB:

- Las funciones base no requieren toolboxes especiales.
- `linprog_solver` requiere Optimization Toolbox.
- `lagrange_solve` requiere Symbolic Math Toolbox.

## Validacion rapida

Se incluyeron pruebas basicas del paquete Python:

```bash
cd python
PYTHONPATH=. pytest -q
```

Resultado verificado al generar el paquete: `6 passed`.
