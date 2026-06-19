# %% md 2
# # Estimación de parámetros

# %% cell 3
import numpy as np
from scipy.stats import norm


def d12(s0, t0, k, r, sigma, t):
    """
    Calcula los valores d1 y d2 usados en las fórmulas de Black-Scholes.
    
    Parámetros:
    - s0: Precio actual del activo subyacente.
    - t0: Tiempo inicial (generalmente 0 en cálculos simplificados).
    - k: Precio de ejercicio de la opción.
    - r: Tipo de interés anual libre de riesgo.
    - s: Volatilidad (sigma) del activo subyacente.
    - t: Tiempo de vencimiento de la opción.
    
    Retorna:
    - d1, d2: Valores calculados usados para determinar el precio de opciones.
    """
    # Calcula el denominador común en d1 y d2.
    aux = sigma * np.sqrt(t - t0)
    # Calcula d1 usando la fórmula de Black-Scholes.
    d1 = (np.log(s0 / k) + (r + sigma**2 / 2) * (t - t0)) / aux
    # d2 se deriva de d1 restando el denominador común.
    d2 = d1 - aux
    return d1, d2

def C(s0, t0, k, r, t, d1, d2):
    return s0 * norm.cdf(d1) - k * np.exp(-r * (t - t0)) * norm.cdf(d2)

def P(s0, t0, k, r, t, d1, d2):
    return -s0 * norm.cdf(-d1) + k * np.exp(-r * (t - t0)) * norm.cdf(-d2)

# %% md 4
# # Aplicación de la fórmula de Black Scholes

# %% cell 5
# Asignar los valores de los parámetros proporcionados
s0 = 74.625
k = 100
t0 = 0
t = 1.6
r = 0.05
sigma = 0.375

# Calcular y mostrar d1 y d2
d1, d2 = d12(s0, t0, k, r, sigma, t)
print(f'd1 = {d1:.5f} y d2 = {d2:.5f}')

# Otra opción para mostrar
print(f'El precio de la opción de compra (C) es: {C(s0, t0, k, r, t, d1, d2):.5f}')
print(f'El precio de la opción de venta (P) es: {P(s0, t0, k, r, t, d1, d2):.5f}')

# %% md 6
# # Aproximarción de $N(x)=P(Z\leq x)$ utilizando el método de Simpson

# %% cell 7
import numpy as np

def N(x):
    return 0.5 + (x / (6 * np.sqrt(2 * np.pi))) * (np.exp(-x**2 / 2) + 4 * np.exp(-x**2 / 8) + 1)

# %% cell 8
from scipy.stats import norm

# Asignar los valores de los parámetros proporcionados
s0 = 74.625
k = 100
t0 = 0
t = 1.6
r = 0.05
sigma = 0.375

# Calcular d1 y d2
d1, d2 = d12(s0, t0, k, r, sigma, t)
print(f'd1 = {d1:.5f} y d2 = {d2:.5f}')

# Coparativa N(x) con aprox
print(f'N(d1) = {norm.cdf(d1):.5f}, N(d1) aprox {N(d1):.5f} y |N(d1)-aprox|={abs(norm.cdf(d1)-N(d1)):.5e}')
print(f'N(d2) = {norm.cdf(d2):.5f}, N(d2) aprox {N(d2):.5f} y |N(d2)-aprox|={abs(norm.cdf(d2)-N(d2)):.5e}')



# %% cell 9
def C(s0, t0, k, r, t, funcion, d1, d2):
    return s0 * funcion(d1) - k * np.exp(-r * (t - t0)) * funcion(d2)

def P(s0, t0, k, r, t, funcion, d1, d2):
    return -s0 * funcion(-d1) + k * np.exp(-r * (t - t0)) * funcion(-d2)

# %% cell 10
from scipy.stats import norm

# Calcular y mostrar los precios de las opciones v aprox
C1 =  C(s0, t0, k, r, t, norm.cdf, d1, d2)
C2 = C(s0, t0, k, r, t, N, d1, d2)
print(f'C = {C1:.5f}, aprox C = {C2:.5f} y |C-aprox|={abs(C1-C2):.5e}')

P1 = P(s0, t0, k, r, t, norm.cdf, d1, d2)
P2 = P(s0, t0, k, r, t, N, d1, d2)
print(f'P = {P1:.5f}, aprox P = {P2:.5f} y |P-aprox|={abs(P1-P2):.5e}')



# %% cell 11
import numpy as np

d = np.linspace(0, 4, 20)

for x in d:
    print(f'N({x:.3f}) = {norm.cdf(x):.5f}, N({x:.3f}) aprox {N(x):.5f} y |N({x:.3f})-aprox|={abs(norm.cdf(x) - N(x)):.5e}')
    print(f'N({-x:.3f}) = {norm.cdf(-x):.5f}, N({-x:.3f}) aprox {N(-x):.5f} y |N({-x:.3f})-aprox|={abs(norm.cdf(-x) - N(-x)):.5e}')

# %% md 12
# # Gráfica

# %% cell 13
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# Crear un array de valores
x = np.linspace(0, 1, 100)

# Configurar la figura y los subplots en 1 fila y 3 columnas
plt.figure(figsize=(18, 5))

# Gráfica 1 de 3: P(Z ≤ x)
plt.subplot(1, 3, 1)
plt.plot(x, norm.cdf(x), label=r'$P(Z \leq x)$')
plt.title(r'Gráfica de $P(Z \leq x)$')
plt.xlabel('x')
plt.ylabel(r'$P(Z \leq x)$')
plt.grid(True)
plt.legend()

# Gráfica 2 de 3: Aproximación N(x)
plt.subplot(1, 3, 2)
plt.plot(x, N(x), label=r'$N(x)$', color='orange')
plt.title(r'Gráfica de la aproximación $N(x)$')
plt.xlabel('x')
plt.ylabel(r'$N(x)$')
plt.grid(True)
plt.legend()

# Gráfica 3 de 3: Diferencia absoluta entre P(Z ≤ x) y N(x)
plt.subplot(1, 3, 3)
plt.plot(x, abs(norm.cdf(x) - N(x)), label=r'$|P(Z \leq x) - N(x)|$', color='red')
plt.title(r'Diferencia absoluta entre $P(Z \leq x)$ y $N(x)$')
plt.xlabel('x')
plt.ylabel(r'$|P(Z \leq x) - N(x)|$')
plt.grid(True)
plt.legend()

# Mostrar las gráficas en la misma ventana
plt.tight_layout()
plt.show()


# %% cell 14
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

# Crear un array de valores
x = np.linspace(1, 4, 100)

# Configurar la figura y los subplots en 1 fila y 3 columnas
plt.figure(figsize=(18, 5))

# Gráfica 1 de 3: P(Z ≤ x)
plt.subplot(1, 3, 1)
plt.plot(x, norm.cdf(x), label=r'$P(Z \leq x)$')
plt.title(r'Gráfica de $P(Z \leq x)$')
plt.xlabel('x')
plt.ylabel(r'$P(Z \leq x)$')
plt.grid(True)
plt.legend()

# Gráfica 2 de 3: Aproximación N(x)
plt.subplot(1, 3, 2)
plt.plot(x, N(x), label=r'$N(x)$', color='orange')
plt.title(r'Gráfica de la aproximación $N(x)$')
plt.xlabel('x')
plt.ylabel(r'$N(x)$')
plt.grid(True)
plt.legend()

# Gráfica 3 de 3: Diferencia absoluta entre P(Z ≤ x) y N(x)
plt.subplot(1, 3, 3)
plt.plot(x, abs(norm.cdf(x) - N(x)), label=r'$|P(Z \leq x) - N(x)|$', color='red')
plt.title(r'Diferencia absoluta entre $P(Z \leq x)$ y $N(x)$')
plt.xlabel('x')
plt.ylabel(r'$|P(Z \leq x) - N(x)|$')
plt.grid(True)
plt.legend()

# Mostrar las gráficas en la misma ventana
plt.tight_layout()
plt.show()

# %% cell 15

