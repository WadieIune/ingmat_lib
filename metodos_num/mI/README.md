# Modulo practico - Metodos Numericos Aplicados I

Este paquete contiene una libreria practica organizada por temas. Incluye versiones MATLAB y una adaptacion a Python para los metodos del modulo teorico.

## Estructura

```text
MNAI_modulo_practico/
  matlab/
    tema02_preliminares/
    tema03_interpolacion/
    tema04_diferenciacion/
    tema05_integracion/
    tema06_pvi_un_paso/
    tema07_pvi_multipaso/
    tema08_sistemas_lineales/
    tema09_ecuaciones_no_lineales/
    tema10_sistemas_no_lineales/
    originales_usuario/
  python/
    mna1/
    examples/
    tests/
```

## Cobertura del temario

- Tema 2: errores, Taylor y diferencias finitas basicas.
- Tema 3: Newton, Lagrange, Hermite, spline cubico natural, spline cubico sujeto/restringido y comparacion con interpoladores por tramos.
- Tema 4: diferenciacion numerica de alta precision y extrapolacion de Richardson.
- Tema 5: trapecios, Simpson, punto medio, Gauss-Legendre, Gauss-Chebyshev, Gauss-Laguerre y Gauss-Hermite.
- Tema 6: Euler explicito, Euler implicito, Heun y Runge-Kutta de orden 4 para PVI escalares y sistemas.
- Tema 7: Adams-Bashforth, Adams-Moulton, predictor-corrector ABM y ejemplo de problema rigido.
- Tema 8: Jacobi, Gauss-Seidel, JSOR, SOR, radio espectral y diagnostico de dominancia diagonal.
- Tema 9: biseccion, Newton, secante, Steffensen, Halley, Chebyshev, King/Ostrowski y ACOC.
- Tema 10: Newton para sistemas, Trapecios, Punto Medio, Simpson, Traub, Golden Ratio, NA, Jarratt y RN para sistemas no lineales.

## MATLAB

Para usar todos los scripts desde MATLAB, situarse en la carpeta `MNAI_modulo_practico` y ejecutar:

```matlab
addpath(genpath('matlab'))
```

El ejemplo pedido de interpolacion esta en:

```matlab
matlab/tema03_interpolacion/demo_interpoladores.m
```

Compara Newton, Lagrange, Hermite, spline natural, spline sujeto y los interpoladores de MATLAB `linear`, `pchip` y `spline`.

## Python

Instalacion local recomendada:

```bash
cd python
python -m pip install -e .
```

Uso rapido:

```python
import numpy as np
from mna1.interpolation import divided_differences, newton_eval

x = np.array([0.0, 1.0, 2.0])
y = np.array([1.0, 2.0, 0.0])
coef, _ = divided_differences(x, y)
print(newton_eval(coef, x, 1.5))
```

Para ejecutar las pruebas basicas:

```bash
cd python
python -m pytest tests
```

Si no se usa `pytest`, se puede ejecutar directamente:

```bash
python tests/test_smoke.py
```

## Scripts originales aportados

Los archivos MATLAB enviados originalmente se conservan en `matlab/originales_usuario/`. En `tema05_integracion` y `tema08_sistemas_lineales` se incluyen versiones normalizadas, vectorizadas y con controles adicionales para su integracion en la libreria.
