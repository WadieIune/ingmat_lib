# %% md 2
# # SImulación proceso de Wiener

# %% cell 3

import numpy as np
import matplotlib.pyplot as plt

# Inicializar los valores
num_steps = 1000       # Número de pasos en cada simulación
delta_t = 0.01         # Tamaño del paso de tiempo

t = np.linspace(0, num_steps * delta_t, num_steps)  # Vector de tiempo
w_values = [0.0]  # Inicialización del proceso de Wiener

# Simular los pasos de tiempo
for _ in range(num_steps - 1):
    # Generar un incremento aleatorio de Wiener
    w_increment = np.sqrt(delta_t) * np.random.normal(0, 1)
    # Calcular el siguiente valor del proceso de Wiener
    w_values.append(w_values[-1] + w_increment)

# Graficar los resultados
plt.plot(t, w_values)
plt.title('Proceso de Wiener Simulado')
plt.xlabel('Tiempo')
plt.ylabel('W(t)')
plt.show()


# %% md 4
# # Modelo Log-Normal con $\mu$ y $\sigma$ datos dados

# %% cell 5
import numpy as np
import matplotlib.pyplot as plt

# Inicializar los valores
num_steps = 1000       # Número de pasos en cada simulación
delta_t = 0.01         # Tamaño del paso de tiempo

t = np.linspace(0, num_steps * delta_t, num_steps)  # Vector de tiempo
w_values = [0.0]  # Inicialización del proceso de Wiener

# Parámetros de S(t)
S0 = 100           # Valor inicial de S
mu = 0.05          # Tasa de retorno
sigma = 0.001      # Volatilidad

# Simular el proceso de Wiener
for _ in range(num_steps - 1):
    # Generar un incremento aleatorio de Wiener
    w_increment = np.sqrt(delta_t) * np.random.normal(0, 1)
    # Calcular el siguiente valor del proceso de Wiener
    w_values.append(w_values[-1] + w_increment)

# Calcular S(t) usando la fórmula
S_values = [S0 * np.exp((mu - 0.5 * sigma**2) * t[i] + sigma * w_values[i]) for i in range(num_steps)]

# Graficar S(t)
plt.plot(t, S_values)
plt.title('Simulación de S(t) usando movimiento Browniano')
plt.xlabel('Tiempo')
plt.ylabel('S(t)')
plt.show()


# %% md 6
# # Modelo Log-Normal con $\mu$ y $\sigma$ estimados desde un conjunto de datos

# %% cell 7
import pandas as pd
import matplotlib.pyplot as plt

# Leer el archivo CSV
n = 100
S = pd.read_csv("datos.csv").iloc[:, 4][-n:].to_numpy() # últimos n datos

# Graficar los datos
plt.plot(S)
plt.title('Últimos n valores de la columna 4')
plt.xlabel('Índice')
plt.ylabel('Valor de S')
plt.show()


# %% cell 8
import pandas as pd
import matplotlib.pyplot as plt

# Leer el archivo CSV y seleccionar la columna 4
S = pd.read_csv("datos.csv").iloc[:, 4].to_numpy() # todos los datos

# Graficar los datos
plt.plot(S)
plt.title('Valores de la columna 4')
plt.xlabel('Índice')
plt.ylabel('Valor de S')
plt.show()


# %% cell 9
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Leer el archivo CSV y seleccionar la columna 4
S = pd.read_csv("datos.csv").iloc[:, 4].to_numpy()

# Inicializar los valores
num_steps = len(S)       # Número de pasos en cada simulación (tamaño de S)
delta_t = 1              # Tamaño del paso de tiempo (puedes ajustarlo si es necesario)

# Calcular los retornos logarítmicos
U = np.log(S[1:] / S[:-1])

# Calcular sigma y mu a partir de los retornos logarítmicos
sigma = np.std(U, ddof=1) / np.sqrt(delta_t)
mu = (np.mean(U) + sigma**2 / 2) / delta_t

# Simular el proceso de Wiener
t = np.linspace(0, num_steps * delta_t, num_steps)  # Vector de tiempo
w_values = [0.0]  # Inicialización del proceso de Wiener

for _ in range(num_steps - 1):
    # Generar un incremento aleatorio de Wiener
    w_increment = np.sqrt(delta_t) * np.random.normal(0, 1)
    # Calcular el siguiente valor del proceso de Wiener
    w_values.append(w_values[-1] + w_increment)

# Calcular S(t) usando la fórmula con los valores calculados de mu y sigma
S0 = S[0]  # Valor inicial de S tomado de los datos originales
S_values = [S0 * np.exp((mu - 0.5 * sigma**2) * t[i] + sigma * w_values[i]) for i in range(num_steps)]

# Calcular la media teórica E(S(t)) = S0 * exp(mu * t)
mu_S_values = [S0 * np.exp(mu * t[i]) for i in range(num_steps)]

# Graficar S(t) simulado, los datos originales y la media teórica
plt.plot(t, S_values, label='S(t) Simulado')
plt.plot(t, mu_S_values, label='E[S(t)] (Media Teórica)', linestyle='-.')
plt.plot(S, label='S Original', linestyle='--')
plt.title('Comparativa de S(t) Simulado, S Original y Media Teórica')
plt.xlabel('Tiempo')
plt.ylabel('S(t)')
plt.legend()
plt.show()


# %% cell 10
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Habilitar renderizado de texto en LaTeX en matplotlib
#plt.rcParams['text.usetex'] = True
#plt.rcParams['font.family'] = 'serif'

# Leer el archivo CSV y seleccionar la columna 4
S = pd.read_csv("datos.csv").iloc[:, 4].to_numpy()

# Inicializar los valores
num_steps = len(S)       # Número de pasos en cada simulación (tamaño de S)
delta_t = 1              # Tamaño del paso de tiempo

# Calcular los retornos logarítmicos
U = np.log(S[1:] / S[:-1])

# Calcular sigma y mu a partir de los retornos logarítmicos
sigma = np.std(U, ddof=1) / np.sqrt(delta_t)
mu = (np.mean(U) + sigma**2 / 2) / delta_t

# Simular el proceso de Wiener usando operaciones vectorizadas
t = np.linspace(0, num_steps * delta_t, num_steps)  # Vector de tiempo
w_increments = np.sqrt(delta_t) * np.random.normal(0, 1, num_steps - 1)  # Incrementos del proceso de Wiener
w_values = np.insert(np.cumsum(w_increments), 0, 0)  # Proceso de Wiener acumulado, con 0 inicial

# Calcular S(t) usando la fórmula con los valores calculados de mu y sigma
S0 = S[0]  # Valor inicial de S tomado de los datos originales
S_values = S0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * w_values)

# Calcular la media teórica E(S(t)) = S0 * exp(mu * t)
mu_S_values = S0 * np.exp(mu * t)

# Graficar S(t) simulado, los datos originales y la media teórica
plt.plot(t, S_values, label=r'$S$ Simulado')
plt.plot(t, mu_S_values, label=r'$\mu_S$ (media teórica)', linestyle='-.')
plt.plot(S, label=r'$S$ Original', linestyle='--')

# Configurar título y etiquetas en formato LaTeX
plt.title(r'Comparativa de $S$ simulado, original y media teórica')
plt.xlabel(r't')
#plt.ylabel(r'$S(t)$')

# Mostrar leyenda y gráfico
plt.legend()
plt.show()


# %% md 11
# # Ejercicio: generar una aproximación utilizando Hulk White y el mejor camino de un árbol binario

# %% cell 12

