# MNAII - Modulo teorico y banco de ejercicios

Este paquete corresponde a la Iteracion 3 de 4 del proyecto IngMat-Library:

1. Modulo teorico Metodos Numericos I
2. Modulo practico Metodos Numericos I
3. Modulo teorico Metodos Numericos II
4. Modulo practico Metodos Numericos II

## Contenido

- `MNAII_modulo_teorico.tex`: fuente LaTeX del modulo teorico.
- `MNAII_modulo_teorico.pdf`: PDF compilado.

## Temas cubiertos

1. Introduccion a Metodos Numericos II.
2. Problemas de frontera unidimensionales: metodos de disparo.
3. Problemas de frontera unidimensionales: diferencias finitas.
4. Introduccion a las ecuaciones en derivadas parciales.
5. EDPs parabolicas I: metodo explicito para la ecuacion del calor.
6. EDPs parabolicas II: metodos implicitos y Crank-Nicolson.
7. EDPs hiperbolicas: ecuacion de ondas.
8. EDPs elipticas y metodos iterativos.
9. Elementos finitos I: Rayleigh-Ritz en una dimension.
10. Elementos finitos II: formulacion multidimensional.
11. Mapa de implementacion para la iteracion practica.

## Compilacion

Desde esta carpeta:

```bash
pdflatex -interaction=nonstopmode MNAII_modulo_teorico.tex
pdflatex -interaction=nonstopmode MNAII_modulo_teorico.tex
```

Se recomienda compilar dos veces para actualizar correctamente el indice.

## Nota

Este modulo es teorico y no incluye scripts MATLAB/Python. Los nombres de funciones sugeridos en el capitulo final son una especificacion para la siguiente iteracion practica.
