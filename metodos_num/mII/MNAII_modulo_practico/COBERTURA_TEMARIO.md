# Cobertura practica por tema - Metodos Numericos II

| Tema | Carpeta MATLAB | Modulo Python | Estado |
|---|---|---|---|
| 1. Introduccion y repaso | `tema01_introduccion` | `mna2.ode`, `mna2.utils` | Generado |
| 2. Problemas de frontera: disparo | `tema02_disparo` | `mna2.bvp` | Adaptado y ampliado |
| 3. Diferencias finitas en frontera | `tema03_diferencias_finitas` | `mna2.bvp`, `mna2.linear_algebra` | Adaptado y ampliado |
| 4. Introduccion a EDPs | `tema04_edp_intro` | `mna2.pde` | Generado con Lax-Friedrichs y FTCS |
| 5. EDPs parabolicas explicitas | `tema05_parabolicas_explicitas` | `mna2.pde` | Adaptado y ampliado |
| 6. EDPs parabolicas implicitas | `tema06_parabolicas_implicitas` | `mna2.pde` | Adaptado y completado con Crank-Nicolson |
| 7. EDPs hiperbolicas | `tema07_hiperbolicas` | `mna2.pde` | Adaptado y ampliado |
| 8. EDPs elipticas | `tema08_elipticas` | `mna2.elliptic`, `mna2.linear_algebra` | Adaptado y ampliado con Jacobi, GS y SOR |
| 9. Elementos finitos I | `tema09_elementos_finitos_1d` | `mna2.fem` | Generado |
| 10. Elementos finitos II | `tema10_elementos_finitos_2d` | `mna2.fem` | Generado |

## Scripts aportados por el usuario

Se han conservado sin alterar en `matlab/originales_usuario/` y se han incorporado en versiones normalizadas: `CalorExplMatricial`, `CalorImpl`, `Crout`, `DiFiLineal`, `Difnolin`, `DisparoLineal2`, `DisparoNewton`, `ElipticaGaussSeidel`, `explicitoOndas`, `implicitoOndas`, `Lax_Fri`, `euler`, `euler_vector`, `jacobi`, `gaussseidel` y utilidades asociadas.

## Puntos completados

- Disparo lineal con Dirichlet y con condiciones Robin/mixtas generales.
- Disparo no lineal con secante, Newton y version general de condicion de frontera lineal.
- Diferencias finitas lineales con Dirichlet y Robin/mixtas.
- Diferencias finitas no lineales con Newton.
- Metodo explicito del calor en version escalar y matricial.
- Metodo implicito del calor y Crank-Nicolson con Dirichlet.
- Metodo implicito del calor con Robin/Neumann basico.
- Ecuacion de ondas explicita, implicita y variante con reaccion/fuente.
- Poisson/Laplace eliptica con Jacobi, Gauss-Seidel y SOR.
- Rayleigh-Ritz/FEM 1D con funciones sombrero.
- FEM 2D P1 triangular sobre malla rectangular con Dirichlet.
