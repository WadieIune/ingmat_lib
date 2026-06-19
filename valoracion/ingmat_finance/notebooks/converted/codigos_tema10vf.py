# %% md 1
# ## Problema

# %% md 3
# # Ejemplo

# %% cell 4
import numpy as np

def min_cart_mixta1(C, m, urf):
    """
    Calcula los pesos óptimos, rendimientos esperados y riesgos para una cartera mixta.

    Args:
        C (np.ndarray): Matriz de covarianzas (n × n), describe la relación entre los activos.
        m (np.ndarray): Vector de rendimientos esperados (n,).
        urf (list or np.ndarray): Lista o vector de rendimientos libres de riesgo (nrf,).

    Returns:
        tuple: (w, u, s)
            w (list of np.ndarray): Lista con los pesos óptimos para cada rendimiento libre de riesgo.
            u (list): Lista de rendimientos esperados para cada cartera.
            s (list): Lista de riesgos (desviación estándar) para cada cartera.
    """
    # Número de rendimientos libres de riesgo
    nrf = len(urf)

    # Calcular la inversa de la matriz de covarianzas
    iC = np.linalg.inv(C)

    # Calcular la contribución inicial de cada rendimiento libre de riesgo
    a1 = [(m - urf[i]) @ iC for i in range(nrf)]

    # Normalizar a1 para obtener los pesos óptimos
    w = [a1[i] / np.sum(a1[i]) for i in range(nrf)]

     # Calcular el rendimiento esperado para cada cartera
    u = [m @ w[i].T for i in range(nrf)]

    # Calcular el riesgo (desviación estándar) para cada cartera
    s = [np.sqrt(w[i] @ C @ w[i].T) for i in range(nrf)]

    return w, u, s


# %% md 5
# # Optimizado

# %% cell 6
import numpy as np

def min_cart_mixta2(C, m, urf):
    """
    Calcula los pesos, rendimientos esperados y riesgos para una cartera mixta.

    Args:
        C (np.ndarray): Matriz de covarianzas (n x n).
        m (np.ndarray): Vector de rendimientos esperados (n,).
        urf (np.ndarray): Array de rendimientos libres de riesgo (nrf,).

    Returns:
        tuple: (w, u, s)
            w (np.ndarray): Pesos óptimos de las carteras (nrf, n).
            u (np.ndarray): Rendimientos esperados de las carteras (nrf,).
            s (np.ndarray): Riesgos (desviaciones estándar) de las carteras (nrf,).
    """
    n = len(m)
    nrf = len(urf)
    v1 = np.ones(n)
    iC = np.linalg.inv(C)

    # Calcular los pesos óptimos en forma vectorizada
    w = (urf[:, None] - m) @ iC.T
    w /= np.sum(w, axis=1, keepdims=True)

    # Calcular rendimientos esperados y riesgos, np.einsum(subscripts, *operands, **kwargs), optimize=True
    u = w @ m
    s = np.sqrt(np.einsum('ij,jk,ik->i', w, C, w))

    return w, u, s


# %% cell 7
import numpy as np

# Datos de entrada
sigma = np.array([0.15, 0.02, 0.3])
rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.2)]  # Lista de tuplas (i, j, correlación)
n = len(sigma)

# Construcción de la matriz de covarianza
C = np.diag(sigma**2)
for (i, j, r) in rho:
    C[i, j] = r * sigma[i] * sigma[j]
    C[j, i] = C[i, j]

m = np.array([0.3, 0.2, 0.5])
urf = np.array([0.01, 0.02, 0.03])

wc, u, s = min_cart_mixta1(C, m, urf)

for i in range(len(urf)):
    print(f'\nTasa libre de riesgo urf[{i}] = {urf[i]:.3f}')
    print(f'Vector de pesos = {np.round(wc[i],3)}')
    # {round(w, 3) for w in wc[i]}  # Comentado en original
    print(f'Rendimiento esperado = {u[i]:.3%}')
    print(f'Riesgo mínimo = {s[i]:.3%}')


# %% cell 8
import numpy as np

# Datos de entrada
sigma = np.array([0.15, 0.02, 0.3])
rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.2)]  # Lista de tuplas (i, j, correlación)
n = len(sigma)

# Construcción de la matriz de covarianza
C = np.diag(sigma**2)
for (i, j, r) in rho:
    C[i, j] = r * sigma[i] * sigma[j]
    C[j, i] = C[i, j]

m = np.array([0.3, 0.2, 0.5])
urf = np.array([0.01, 0.02, 0.03])

wc, u, s = min_cart_mixta2(C, m, urf)

for i in range(len(urf)):
    print(f'\nTasa libre de riesgo urf[{i}] = {urf[i]:.3f}')
    print(f'Vector de pesos = {np.round(wc[i],3)}')  # {[round(w, 3) for w in wc[i]]}
    print(f'Rendimiento esperado = {u[i]:.3%}')
    print(f'Riesgo mínimo = {s[i]:.3%}')


# %% md 9
# #Frontera de Markowitz
# #Código general del problema cuadrático

# %% cell 10
import numpy as np

def lagrange_quadratic(C, B, b):
    # Cálculo de las matrices auxiliares
    M1 = B @ np.linalg.inv(C)
    M2 = np.linalg.inv(M1 @ B.T)

    # Cálculo de λ* y x*
    lambda_star = 2 * b.T @ M2
    x_star = (lambda_star / 2) @ M1

    return x_star, lambda_star


# %% cell 11
np.min(m @ wc)
np.max(m @ wc)


# %% cell 12
import numpy as np
import matplotlib.pyplot as plt

wc, uM, sM = min_cart_mixta2(C, m, urf)  # o min_cart_mixta1 si usas esa

def frontera_Markowitz_CML(C, B, m, urf, uM, sM, wc):
    """
    Función para calcular y graficar la frontera eficiente de Markowitz
    y las líneas de mercado de capital (CML).

    Parámetros:
    - C: Matriz de covarianza de los activos.
    - B: Matriz de restricciones (2 x n).
    - m: Vector de medias de rendimientos esperados.
    - urf: Tasa libre de riesgo (escalar).
    - uM: Rendimientos esperados del portafolio de mercado (lista).
    - sM: Riesgos (desviaciones estándar) del portafolio de mercado (lista).
    """
# Intervalo para mu
mu0, mu1 = np.min(m@wc), np.max(m@wc)  # np.min([np.min(m), 0]), np.max(m)  # np.min(uM), 10*np.max(uM)  # np.min([np.min(m), 0]), np.max(m)
num_points = 50
u_values = np.linspace(mu0, mu1, num_points)  # Considerando w_i >= 0

B = np.array([m, np.ones(len(m))])

risks_values = []
returns = []

for u in u_values:
    b = np.array([[u], [1]])  # Vector de restricciones (2 x 1)

    # Llamada a la función (debe estar definida o importar previamente)
    w_opt, lambda_opt = lagrange_quadratic(C, B, b)

    # Calcular rendimiento esperado y riesgo
    expected_return = (m @ w_opt.T).item()  # Convertir a escalar
    portfolio_variance = (w_opt @ C @ w_opt.T).item()  # Convertir a escalar
    portfolio_std_dev = np.sqrt(portfolio_variance)  # Desviación estándar

    # Almacenar resultados
    risks_values.append(portfolio_std_dev)
    returns.append(expected_return)

# Graficar la frontera eficiente
plt.figure(figsize=(10, 6))
plt.plot(risks_values, returns, label="Frontera eficiente")
plt.scatter(
    [risks_values[np.argmin(risks_values)]],
    [returns[np.argmin(risks_values)]],
    color="red",
    label=r"$(\sigma_{\min}, \mu_{\min})$"
)
plt.text(
    risks_values[np.argmin(risks_values)],
    returns[np.argmin(risks_values)],
    f"({risks_values[np.argmin(risks_values)]:.2f}, {returns[np.argmin(risks_values)]:.2f})",
    fontsize=9, color="black", ha="left", va="bottom"
)
plt.xlabel(r'$\sigma$ (Riesgo)')
plt.ylabel(r'$\mu$ (Rendimiento)')
plt.title("Frontera Eficiente de Markowitz y CML")


# Agregar las líneas de mercado de capital (CML) y puntos
s = np.linspace(0, np.max(risks_values))
for i in range(len(uM)):
    plt.scatter(sM[i], uM[i], color="blue", label=f"Portafolio de Mercado {i+1}")
    M = (uM[i] - urf[i]) / sM[i]  # Pendiente de la CML
    print(f'La pendiente: {M}')
    # print(M, sM[i], uM[i])
    cml_line = M * s + urf[i]
    plt.plot(s, cml_line, '--', label=f'CML {i+1}')

plt.legend()
plt.grid()
plt.show()


# %% cell 13
def lagrange_quadratic1(C, B, b):
    # Cálculo de las matrices auxiliares
    M1 = B @ np.linalg.inv(C)
    M2 = np.linalg.inv(M1 @ B.T)

    # Cálculo de λ* y x*
    lambda_star = 2 * b.T @ M2
    x_star = ((lambda_star / 2) @ M1).flatten()  # Aseguramos que sea un vector plano

    return x_star, lambda_star


# %% cell 14
# Definición de la función para resolver el problema cuadrático con restricciones
def lagrange_quadratic(C, B, b):
    """
    Resuelve el problema cuadrático con restricciones lineales:
    min (1/2) x^T C x sujeto a B x = b

    Args:
        C (np.ndarray): Matriz de covarianza (n x n).
        B (np.ndarray): Matriz de restricciones (k x n).
        b (np.ndarray): Vector de restricciones (k x 1).

    Returns:
        tuple: (x_opt, lambda_opt) donde:
            x_opt (np.ndarray): Vector solución óptima (n x 1).
            lambda_opt (np.ndarray): Multiplicadores de Lagrange (k x 1).
    """
    k, n = B.shape
    M = np.block([[C, B.T], [B, np.zeros((k, k))]])
    rhs = np.block([[np.zeros((n, 1))], [b]])
    sol = np.linalg.solve(M, rhs)
    x_opt = sol[:n]
    lambda_opt = sol[n:]
    return x_opt, lambda_opt

# %% cell 15
import numpy as np
import matplotlib.pyplot as plt


# Calcular los pesos óptimos, rendimientos esperados y riesgos
def min_cart_mixtal(C, m, urf):
    """
    Calcula los pesos óptimos, rendimientos esperados y riesgos para una cartera mixta.

    Args:
        C (np.ndarray): Matriz de covarianzas (n x n).
        m (np.ndarray): Vector de rendimientos esperados (n,).
        urf (list or np.ndarray): Rendimientos libres de riesgo.

    Returns:
        tuple: (w, u, s)
    """
    iC = np.linalg.inv(C)
    w = [((m - x) @ iC) / np.sum((m - x) @ iC) for x in urf]
    u = [m @ x for x in w]
    s = [np.sqrt(x @ C @ x.T) for x in w]
    return w, u, s

# Función para calcular la frontera eficiente y la CML
def frontera_Markowitz_CML(C, B, m, urf, uM, sM, wc):
    """
    Función para calcular y graficar la frontera eficiente de Markowitz
    y las líneas de mercado de capital (CML).

    Parámetros:
    - C: Matriz de covarianza de los activos.
    - B: Matriz de restricciones (2 x n).
    - m: Vector de medias de rendimientos esperados.
    - urf: Tasa libre de riesgo (escalar o lista).
    - uM: Rendimientos esperados del portafolio de mercado (lista).
    - sM: Riesgos (desviaciones estándar) del portafolio de mercado (lista).
    """

    # Intervalo para los rendimientos deseados
    mu0, mu1 = np.min(m@wc), np.max(m@wc)  # mu0, mu1 = np.min(m), np.max(m)
    print(f'mu0:{mu0} y mu1:{mu1}')
    num_points = 100
    u_values = np.linspace(mu0, mu1, num_points)

    risks_values = []
    returns = []

    for u in u_values:
        b = np.array([[u], [1]])  # Vector de restricciones (2 x 1)
        w_opt, _ = lagrange_quadratic1(C, B, b)

        # Calcular rendimiento esperado y riesgo
        expected_return = (m @ w_opt).item()
        portfolio_variance = (w_opt.T @ C @ w_opt).item()
        portfolio_std_dev = np.sqrt(portfolio_variance)

        # Almacenar resultados
        risks_values.append(portfolio_std_dev)
        returns.append(expected_return)

    # Graficar la frontera eficiente
    slim = 0.1
    plt.figure(figsize=(10, 6))
    risks_values = np.array(risks_values)
    returns = np.array(returns)
    index = np.where(risks_values <= slim)[0]
    plt.plot(risks_values[index], returns[index], label="Frontera eficiente")
    plt.scatter(sM, uM, color="blue", label="Portafolios de Mercado")

    for i in range(len(uM)):
        M = (uM[i] - urf[i]) / sM[i]  # Pendiente de la CML
        # print(f'La pendiente es: {M}')
        s = np.linspace(0, slim, 100)  # max(risks_values)/10, 100)
        cml_line = urf[i] + M * s
        plt.plot(s, cml_line, '--', label=f'CML {i+1}')

    plt.xlabel(r'$\sigma$ (Riesgo)')
    plt.ylabel(r'$\mu$ (Rendimiento)')
    plt.title("Frontera Eficiente de Markowitz y CML")
    plt.legend()
    plt.grid()
    plt.show()

# Datos de entrada
sigma = np.array([0.15, 0.02, 0.3])
rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.2)]

# Construcción de la matriz de covarianza
C = np.diag(sigma**2)
for (i, j, r) in rho:
    C[i, j] = r * sigma[i] * sigma[j]
    C[j, i] = C[i, j]

# Rendimientos esperados y tasas libres de riesgo
m = np.array([0.3, 0.2, 0.5])
urf = np.array([0.01, 0.02, 0.03])

wc, uM, sM = min_cart_mixtal(C, m, urf)
# print(wc)
print(uM)
print(sM)

B = np.vstack([m.reshape(1, -1), np.ones((1, len(C)))])

# Graficar la frontera eficiente y la línea de mercado de capital
frontera_Markowitz_CML(C, B, m, urf, uM, sM, wc)





# %% cell 16
# Datos de entrada
sigma = np.array([0.15, 0.02, 0.3])
rho = [(0, 1, -0.07), (0, 2, 0.02), (1, 2, 0.2)]  # Lista de tuplas (i, j, correlación)

# Construcción de la matriz de covarianza
C = np.diag(sigma**2)
for (i, j, r) in rho:
    C[i, j] = r * sigma[i] * sigma[j]
    C[j, i] = C[i, j]

# Rendimientos esperados y tasas libres de riesgo
m = np.array([0.3, 0.2, 0.5])
urf = np.array([0.01, 0.02, 0.03])

# Calcular los pesos óptimos, rendimientos esperados y riesgos
wc, uM, sM = min_cart_mixtal(C, m, urf)

print([np.sqrt(x @ C @ x.T) for x in wc])
print(uM)
print(sM)
print(np.min(uM), np.max(uM))

# Rendimiento esperado prefijado y matriz de restricciones
mu = 0.09  # Rendimiento esperado prefijado
B = np.vstack([m.reshape(1, -1), np.ones((1, len(C)))])  # Matriz de restricciones (2 x n)

# Graficar la frontera eficiente y la línea de mercado de capital
frontera_Markowitz_CML(C, B, m, urf, sM, uM, wc)



# %% md 17
# #Determinación del rendimiento esperado de activos a partir de la Recta de Seguridad del Mercado

# %% cell 18
# Parámetros iniciales
mu_rf = 0.03   # Tasa libre de riesgo (3%)
mu_m = 0.12    # Rendimiento del Mercado (12%)
betas = [0.65, 1.00, 1.20, -0.20, -0.60]   # Valores de beta de los activos

# Función para calcular el rendimiento esperado
def calcular_rendimiento(beta, mu_rf, mu_m):
    return beta * (mu_m - mu_rf) + mu_rf

# Cálculo de rendimientos esperados
rendimientos = [calcular_rendimiento(beta, mu_rf, mu_m) for beta in betas]

# Impresión de resultados tabulares
header = f"{'Activo':<10}{'Beta':<10}{'Rendimiento esperado (%)':<30}"
separator = "-" * 50
print(f"{header}\n{separator}")
for i, (beta, rendimiento) in enumerate(zip(betas, rendimientos), start=1):
    print(f"{i:<10}{beta:<10}{rendimiento * 100:<30.2f}")

# Función para interpretar resultados
def interpretar_beta(i, beta, rendimiento, mu_m):
    if beta < 0:
        return f"El activo {i} tiene un beta negativo ({beta}), indicando relación inversa con el Mercado."
    elif beta == 1:
        return f"El activo {i} replica el rendimiento del Mercado, con un rendimiento esperado del {rendimiento * 100:.2f}%."
    elif beta > 1:
        return f"El activo {i} tiene un mayor riesgo que el Mercado (beta = {beta}), y su rendimiento esperado ({rendimiento * 100:.2f}%) es mayor que {mu_m * 100:.2f}%."
    else:  # 0 <= beta < 1
        return f"El activo {i} tiene menor riesgo que el Mercado, y su rendimiento esperado ({rendimiento * 100:.2f}%) es menor que {mu_m * 100:.2f}%."

# Impresión de interpretaciones
print("\nInterpretaciones:")
for i, (beta, rendimiento) in enumerate(zip(betas, rendimientos), start=1):
    print(interpretar_beta(i, beta, rendimiento, mu_m))

