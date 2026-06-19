# %% md 1
# # Problema

# %% md 2
# # Código general del problema cuadrático

# %% cell 3
import numpy as np

def lagrange_quadratic(C, B, b):
    # Cálculo de las matrices auxiliares
    M1 = B @ np.linalg.inv(C)
    M2 = np.linalg.inv(M1 @ B.T)

    # Cálculo de λ* y x*
    lambda_star = 2 * b.T @ M2
    x_star = (lambda_star / 2) @ M1

    return x_star, lambda_star

# %% md 4
# # Ejemplo de Minimización

# %% cell 5
# Definición de matrices y vectores
C = np.array([
    [0.0225, -0.00021, 0.0009],
    [-0.00021, 0.0004, 0.0012],
    [0.0009, 0.0012, 0.09]
])
B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)
m = np.array([0.3, 0.2, 0.5]) # Vector de rendimiento esperado para cada activo

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(C, B, b)

# Resultados
print('λ* =', lambda_opt)
print('w* =', w_opt)
print(f'Riesgo = {np.sqrt(w_opt @ C @ w_opt.T):.2f}')
print(f'Rendimiento = {m @ w_opt.T:.2f}')


# %% cell 6
# Definición de matrices y vectores
C = np.array([
    [0.04, 0.01, 0.02],
    [0.01, 0.09, 0.03],
    [0.02, 0.03, 0.06]
])  # Matriz de covarianzas

B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)
m = np.array([0.08, 0.12, 0.10])  # Vector de rendimiento esperado para cada activo

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(C, B, b)

# Resultados
print('λ* =', lambda_opt)
print('w* =', w_opt)
print(f'Riesgo = {np.sqrt(w_opt @ C @ w_opt.T):.2f}')
print(f'Rendimiento = {m @ w_opt.T:.2f}')


# %% md 7
# # Ejemplo con rendimiento esperado prefijado

# %% cell 9
import numpy as np

# Datos simulados: rendimientos esperados y matriz de covarianzas
C = np.array([
    [0.04, 0.01, 0.02],
    [0.01, 0.09, 0.03],
    [0.02, 0.03, 0.06]
])  # Matriz de covarianzas

mu = 0.09 # Rendimiento esperado prefijado
m = np.array([0.08, 0.12, 0.10])  # Vector de rendimiento esperado para cada activo
B = np.vstack([m.reshape(1, -1), np.ones((1, len(C)))])  # Matriz de restricciones (2 x n)
b = np.array([[mu], [1]]) # Vector de restricciones (2 x 1)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(C, B, b)

# Resultados
print(f'λ* ={np.round(lambda_opt,2)}')
print(f'w* = {np.round(w_opt,2)}')
print(f'Riesgo = {np.round(np.sqrt(w_opt @ C @ w_opt.T),2)}')
print(f'Rendimiento = {m @ w_opt.T}')

# %% cell 10
import numpy as np
import matplotlib.pyplot as plt


# Datos simulados: rendimientos esperados y matriz de covarianzas
C = np.array([
    [0.04, 0.01, 0.02],
    [0.01, 0.09, 0.03],
    [0.02, 0.03, 0.06]
])  # Matriz de covarianzas

mu = 0.09 # Rendimiento esperado prefijado
m = np.array([0.08, 0.12, 0.10])  # Vector de rendimiento esperado para cada activo
B = np.vstack([m.reshape(1, -1), np.ones((1, len(C)))])  # Matriz de restricciones (2 x n)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(C, B, b)

# Intervalo para mu
mu0, mu1 = np.min(m), np.max(m)
num_points = 50
u_values = np.linspace(mu0, mu1, num_points) # Considerando w_i>=0

risks_values = []
returns = []

for u in u_values:
    b = np.array([[u], [1]])  # Vector de restricciones (2 x 1)

    # Llamada a la función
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
plt.scatter([risks_values[np.argmin(risks_values)]], [returns[np.argmin(risks_values)]], color="red", label=r"$(\sigma_{\min}, \mu_{\min})$")
plt.text(
    risks_values[np.argmin(risks_values)], returns[np.argmin(risks_values)],
    f"({risks_values[np.argmin(risks_values)]:.2f}, {returns[np.argmin(risks_values)]:.2f})",
    fontsize=9, color="black", ha="left", va="bottom"
)
plt.xlabel(r'$\sigma$')
plt.ylabel(r'$\mu$')
plt.title("Frontera Eficiente de Markowitz")
plt.legend()
#plt.savefig("f_Markowitz_mu_pf.pdf")
plt.show()






# %% md 11
# # Bala de Markowitz

# %% cell 12
C=np.array([[0.04 , 0.01 , 0.02],[0.01 , 0.09 , 0.03],[0.02 , 0.03 , 0.06]])
iC=np.linalg.inv(C)
# Iterar sobre las filas de la matriz
for f in iC:
    print([f"{x:.2f}&" for x in f])

w = np.ones(3)@iC/(np.ones(3)@iC@np.ones(3).T)

print(f's={np.sqrt(w@C@w.T):.2f}')
print(f'r={np.array([0.08,0.12,0.1])@w.T:.2f}')
print([f"{x:.2f}&" for x in w])
print(f'{np.ones(3)@iC@np.ones(3).T:.2f}')

print(20/33.33)

# %% cell 13
import numpy as np
import matplotlib.pyplot as plt

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(cov_matrix, B, b)

mu0 = mu @ w_opt.T



mu_target = mu @ w_opt.T
# mu*

print('w* =', w_opt)
print(f'Rendimiento = {w_opt @ C @ w_opt.T:.4f}')
print(f'Riesgo = {mu_target:.4f}')


# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 100
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Graficar el plano 3D rotado
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(w1_valid, w2_valid, w3_valid, alpha=0.5, s=10, label="Plano $w_1 + w_2 + w_3 = 1$")
ax.scatter([w_opt[0]], [w_opt[1]], [w_opt[2]], color='red', s=10)
ax.view_init(elev=30, azim=45)  # Rotación del plano (cambiar elevación y ángulo azimutal)
ax.set_xlabel('$w_1$')
ax.set_ylabel('$w_2$')
ax.set_zlabel('$w_3$')
ax.set_title('Plano 3D de pesos con $w_1 + w_2 + w_3 = 1$')
ax.legend()
plt.show()

# Generar muchos pares de puntos en el plano
num_pairs = 200
indices = np.random.choice(len(w1_valid), size=(num_pairs, 2), replace=False)
pairs = [(np.array([w1_valid[i], w2_valid[i], w3_valid[i]]),
          np.array([w1_valid[j], w2_valid[j], w3_valid[j]])) for i, j in indices]

# Calcular sigma^2 para cada par de puntos
risks_values = []
returns_values = []
#mu_target = 0.15  # Rendimiento objetivo
t_values = np.linspace(-100, 100,  4*num_points)

for a, b in pairs:
    #tm=min(t<0:np.sum(a*t+(1-t)*b)==1)
    #tm=min(t>0:np.sum(a*t+(1-t)*b)==1)
    for t in t_values:
        w = a*t+(1-t)*b
        if np.isclose(np.sum(w), 1) and np.all(w >= 0):
            risks_values.append(np.sqrt(w @ cov_matrix @ w.T))
            returns_values.append(m @ w.T)


# Graficar +/-sqrt(sigma^2)
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(risks_values, returns_values, color='blue', s = 10, alpha=0.7)
#ax.scatter(range(len(sigma_negative)), sigma_negative, color='orange', label='-sqrt(sigma^2)', alpha=0.7)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.set_title(r'Gráfica 2D de $(\sigma,\mu)$')
ax.set_xlabel(r'$\sigma$')
ax.set_ylabel(r'$\mu$')
plt.show()


# %% cell 14
import numpy as np
import matplotlib.pyplot as plt

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 100
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Combinar los puntos válidos
w_valid = np.vstack((w1_valid, w2_valid, w3_valid)).T

# Graficar el plano 3D rotado
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(w1_valid, w2_valid, w3_valid, alpha=0.5, s=10, label="Plano $w_1 + w_2 + w_3 = 1$")
ax.view_init(elev=30, azim=45)  # Rotación del plano
ax.set_xlabel('$w_1$')
ax.set_ylabel('$w_2$')
ax.set_zlabel('$w_3$')
ax.set_title('Plano 3D de pesos con $w_1 + w_2 + w_3 = 1$')
ax.legend()
plt.show()

# Calcular sigma^2 para cada par de puntos
risks_values = []
returns_values = []
t_values = np.linspace(-10, 10, num_points)

# Iterar sobre pares de puntos válidos
for i in range(len(w_valid)):
    for j in range(len(w_valid)):
        a = w_valid[i]
        b = w_valid[j]
        for t in t_values:
            w = a * t + (1 - t) * b
            if np.isclose(np.sum(w), 1) and np.all(w >= 0):
                risks_values.append(np.sqrt(w @ cov_matrix @ w.T))
                returns_values.append(mu @ w.T)

# Graficar la frontera eficiente
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(risks_values, returns_values, color='blue', s=10, alpha=0.7)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.set_title(r'Gráfica 2D de $(\sigma,\mu)$')
ax.set_xlabel(r'$\sigma$')
ax.set_ylabel(r'$\mu$')
plt.show()


# %% cell 15
import numpy as np
import matplotlib.pyplot as plt

# Definición de matrices y vectores
C = np.array([
    [0.2, 0, 0],
    [0, 0.4, 0],
    [0, 0, 0.09]
])

m = np.array([0.3, 0.2, 0.5])  # Rendimientos esperados de cada activo

# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 100
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Generar combinaciones válidas de pesos
w_values = np.vstack((w1_valid, w2_valid, w3_valid)).T  # Cada fila es un vector [w1, w2, w3]

# Valores de t
t_values = np.linspace(0, 1, num_points)

# Almacenar resultados para graficar
risks_values = []
u_values = []

# Iterar sobre combinaciones de pesos y valores de t
for w in w_values:
    for t in t_values:
        if w[2] != 1:  # Verificar que w[2] sea distinto de 0 para evitar división por cero
            # Ajustar los pesos con t
            w_t = np.array([(1 - t) * w[0] / (1 - w[2]),
                            (1 - t) * w[1] / (1 - w[2]),
                            w[2]])

            # Verificar que los pesos ajustados sean válidos
            if np.all(w_t >= 0) and np.isclose(w_t.sum(), 1):
                # Calcular rendimiento esperado y riesgo
                expected_return = m @ w_t.T  # Rendimiento esperado
                portfolio_variance = w_t @ C @ w_t.T  # Varianza de la cartera
                portfolio_std_dev = np.sqrt(portfolio_variance)  # Desviación estándar (riesgo)

                # Almacenar resultados
                risks_values.append(portfolio_std_dev)
                u_values.append(expected_return)

# Convertir a arrays para graficar
risks_values = np.array(risks_values)
u_values = np.array(u_values)

# Graficar la frontera eficiente
plt.figure(figsize=(10, 6))
plt.scatter(risks_values, u_values, s=1, label="Frontera eficiente", alpha=0.7)
plt.xlabel("Riesgo (Desviación estándar)")
plt.ylabel("Rendimiento esperado")
plt.title("Frontera Eficiente de Markowitz (con t)")
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.legend()
plt.grid()
plt.show()


# %% cell 16
import numpy as np

C = np.array([
    [0.0225, -0.00021, 0.0009],
    [-0.00021, 0.0004, 0.0012],
    [0.0009, 0.0012, 0.09]
])

mu0=0.5
m = np.array([0.3, 0.2, 0.5]) # Vector de rendimiento esperado para cada activo
B = np.array([[m],[np.ones(len(C))]])
print(B)

# %% cell 17
import numpy as np
import matplotlib.pyplot as plt

# Definición de matrices y vectores
C = np.array([
    [0.2, 0, 0],
    [0, 0.4, 0],
    [0, 0, 0.09]
])

mu0 = 0.2  # Rendimiento objetivo inicial
m = np.array([0.3, 0.2, 0.5])  # Rendimientos esperados por activo
B = np.vstack([m.reshape(1, -1), np.ones((1, len(C)))])  # Matriz de restricciones (2 x n)

# Generar valores de rendimiento objetivo
num_points = 100
u_values = np.linspace(np.min(m), np.max(m), num_points)

# Almacenar resultados para graficar
risks_values = []
returns = []

for u in u_values:
    b = np.array([[u], [1]])  # Vector de restricciones (2 x 1)

    # Llamada a la función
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
plt.scatter([risks_values[np.argmin(risks_values)]], [returns[np.argmin(risks_values)]], color="red", label=r"$(\sigma_{\min}, \mu_{\min})$")
#plt.plot(risks_negative, u_values, label="Frontera eficiente (-)", linestyle="dashed", color="orange")
plt.xlabel(r'$\sigma$')
plt.ylabel(r'$\mu$')
plt.title("Frontera Eficiente de Markowitz")
plt.legend()
plt.grid()
plt.show()


# %% cell 18
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Datos iniciales
C = np.array([
    [0.0225, -0.00021, 0.0009],
    [-0.00021, 0.0004, 0.0012],
    [0.0009, 0.0012, 0.09]
])  # Matriz de covarianza
m = np.array([0.3, 0.2, 0.5])  # Rendimientos esperados
num_assets = len(m)

# Restricciones para la optimización
def portfolio_risk(weights, C):
    """Calcula el riesgo (varianza) de la cartera."""
    return weights.T @ C @ weights

def portfolio_return(weights, m):
    """Calcula el rendimiento esperado de la cartera."""
    return weights @ m

def get_efficient_frontier(C, m, num_points=50):
    """Calcula la frontera eficiente."""
    results = {"risks": [], "returns": [], "weights": []}
    returns_range = np.linspace(np.min(m), np.max(m), num_points)

    for target_return in returns_range:
        # Restricciones
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},  # Pesos suman 1
            {"type": "eq", "fun": lambda w: portfolio_return(w, m) - target_return},  # Rendimiento objetivo
        ]
        bounds = [(0, 1) for _ in range(num_assets)]  # No posiciones cortas

        # Minimizar el riesgo
        result = minimize(portfolio_risk, x0=np.ones(num_assets) / num_assets, args=(C,),
                          bounds=bounds, constraints=constraints, method="SLSQP")

        if result.success:
            results["risks"].append(np.sqrt(result.fun))  # Desviación estándar
            results["returns"].append(target_return)
            results["weights"].append(result.x)

    return results

# Calcular frontera eficiente
frontier = get_efficient_frontier(C, m)

# Graficar frontera eficiente
plt.figure(figsize=(10, 6))
plt.plot(frontier["risks"], frontier["returns"], label="Frontera Eficiente", color="blue")
plt.scatter(np.sqrt(np.diag(C)), m, color="red", label="Activos individuales")
plt.xlabel("Riesgo (Desviación estándar)")
plt.ylabel("Rendimiento esperado")
plt.title("Frontera Eficiente de Markowitz (3 activos)")
plt.legend()
plt.grid()
plt.show()


# %% cell 19
import numpy as np
import matplotlib.pyplot as plt

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(cov_matrix, B, b)
w_opt0 = w_opt

mu0 = mu @ w_opt.T

# Actualizar a
m = np.array([0.3, 0.2, 0.5])  # Rendimientos esperados por activo
B = np.vstack([m.reshape(1, -1), np.ones((1, len(C)))])  # Matriz de restricciones (2 x n)


# Generar valores de rendimiento objetivo
num_points = 100
u_values = np.linspace(mu0, 3 * mu0, num_points)


mu_target = mu @ w_opt.T
# mu*

print('w* =', w_opt)
print(f'Rendimiento = {w_opt @ C @ w_opt.T:.4f}')
print(f'Riesgo = {mu_target:.4f}')


# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 50
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Graficar el plano 3D rotado
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(w1_valid, w2_valid, w3_valid, alpha=0.5, label="Plano $w_1 + w_2 + w_3 = 1$")
ax.scatter([w_opt[0]], [w_opt[1]], [w_opt[2]], color='red', s=30)
ax.view_init(elev=30, azim=45)  # Rotación del plano (cambiar elevación y ángulo azimutal)
ax.set_xlabel('$w_1$')
ax.set_ylabel('$w_2$')
ax.set_zlabel('$w_3$')
ax.set_title('Plano 3D de pesos con $w_1 + w_2 + w_3 = 1$')
ax.legend()
plt.show()

# Almacenar resultados para graficar
risks_positive = []
risks_negative = []
returns = []

for u in u_values:
    b = np.array([[u], [1]])  # Vector de restricciones (2 x 1)

    # Llamada a la función
    w_opt, lambda_opt = lagrange_quadratic(C, B, b)

    # Calcular rendimiento esperado y riesgo
    expected_return = (m @ w_opt.T).item()  # Convertir a escalar
    portfolio_variance = (w_opt @ C @ w_opt.T).item()  # Convertir a escalar
    portfolio_std_dev = np.sqrt(portfolio_variance)  # Desviación estándar

    # Almacenar resultados
    risks_positive.append(portfolio_std_dev)
    risks_negative.append(-portfolio_std_dev)  # Parte negativa
    returns.append(expected_return)

# Graficar la frontera eficiente
plt.figure(figsize=(10, 6))
plt.plot(risks_positive, returns, label="Frontera eficiente")
plt.scatter([np.sqrt(w_opt0 @ C @ w_opt0.T)],  [mu0], color="red", label=r"$(\sigma_{\min}, \mu_{\min})$") # [risks_positive[np.argmin(risks_positive)]], [returns[np.argmin(risks_positive)]]
#plt.plot(risks_negative, u_values, label="Frontera eficiente (-)", linestyle="dashed", color="orange")
plt.xlabel("Riesgo (Desviación estándar)")
plt.ylabel("Rendimiento esperado")
plt.title("Frontera Eficiente de Markowitz")
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.legend()
plt.grid()
plt.show()


# %% cell 20
import numpy as np
import matplotlib.pyplot as plt

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(cov_matrix, B, b)

mu0 = mu @ w_opt.T



mu_target = mu @ w_opt.T
# mu*

print('w* =', w_opt)
print(f'Rendimiento = {w_opt @ C @ w_opt.T:.4f}')
print(f'Riesgo = {mu_target:.4f}')


# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 50
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Graficar el plano 3D rotado
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(w1_valid, w2_valid, w3_valid, alpha=0.5, label="Plano $w_1 + w_2 + w_3 = 1$")
ax.scatter([w_opt[0]], [w_opt[1]], [w_opt[2]], color='red', s=30)
ax.view_init(elev=30, azim=45)  # Rotación del plano (cambiar elevación y ángulo azimutal)
ax.set_xlabel('$w_1$')
ax.set_ylabel('$w_2$')
ax.set_zlabel('$w_3$')
ax.set_title('Plano 3D de pesos con $w_1 + w_2 + w_3 = 1$')
ax.legend()
plt.show()

# Generar muchos pares de puntos en el plano
num_pairs = 200
indices = np.random.choice(len(w1_valid), size=(num_pairs, 2), replace=False)
pairs = [(np.array([w1_valid[i], w2_valid[i], w3_valid[i]]),
          np.array([w1_valid[j], w2_valid[j], w3_valid[j]])) for i, j in indices]

# Calcular sigma^2 para cada par de puntos
sigma_positive = []
sigma_negative = []
returns_values = []
#mu_target = 0.15  # Rendimiento objetivo
t_values = np.linspace(0, 1,  num_points)

for a, b in pairs:
    for t in t_values:
        sigma_squared = (a*t+(1-t)*b).T @ cov_matrix @ (a*t+(1-t)*b)  # Varianza
        if sigma_squared >= 0:  # Solo guardar resultados válidos
            sigma_positive.append(np.sqrt(sigma_squared))
            sigma_negative.append(-np.sqrt(sigma_squared))
            returns_values.append(m @ (a*t+(1-t)*b))


# Graficar +/-sqrt(sigma^2)
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(range(len(sigma_positive)), sigma_positive, color='blue', label='+sqrt(sigma^2)', alpha=0.7)
#ax.scatter(range(len(sigma_negative)), sigma_negative, color='orange', label='-sqrt(sigma^2)', alpha=0.7)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.set_title('Gráfica 2D de +/-sqrt(sigma^2)')
ax.set_xlabel('Ínmu @ w_opt.Tdice de par de puntos')
ax.set_ylabel(r'$\pm \sqrt{\sigma^2}$')
ax.legend()
plt.show()


# %% cell 21
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

# Número de activos
num_assets = len(mu)

# Función objetivo: Minimizar la varianza para un retorno esperado
def portfolio_variance(weights, cov_matrix):
    return weights.T @ cov_matrix @ weights

# Restricciones
def portfolio_return(weights, mu):
    return weights.T @ mu

# Construcción de la bala de Markowitz
def markowitz_bullet(mu, cov_matrix, num_points=100, allow_short_selling=False):
    returns = np.linspace(0.05, 0.25, num_points)  # Rango de rendimientos objetivo
    risks = []
    weights_list = []
    valid_returns = []  # Para almacenar los rendimientos válidos

    for target_return in returns:
        # Restricciones: Suma de pesos = 1 y retorno deseado
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Suma de pesos = 1
            {'type': 'eq', 'fun': lambda w: portfolio_return(w, mu) - target_return}  # Retorno deseado
        ]
        # Limitar o permitir ventas en corto
        bounds = [(-1 if allow_short_selling else 0, 1) for _ in range(num_assets)]
        initial_weights = np.ones(num_assets) / num_assets  # Pesos iniciales

        # Optimización
        result = minimize(portfolio_variance, initial_weights, args=(cov_matrix,),
                          method='SLSQP', bounds=bounds, constraints=constraints)
        if result.success:
            risks.append(np.sqrt(result.fun))  # Desviación estándar (riesgo)
            weights_list.append(result.x)  # Pesos óptimos
            valid_returns.append(target_return)  # Agregar el rendimiento válido

    return valid_returns, risks, weights_list


# Calcular la bala completa y restringida
returns_full, risks_full, weights_full = markowitz_bullet(mu, cov_matrix, allow_short_selling=True)
returns_restricted, risks_restricted, weights_restricted = markowitz_bullet(mu, cov_matrix, allow_short_selling=False)

# Crear gráfica 3D para los pesos
weights_restricted_array = np.array(weights_restricted)

fig = plt.figure(figsize=(15, 7))

# Gráfica del triángulo de pesos
ax1 = fig.add_subplot(121, projection='3d')
#ax1.plot(weights_restricted_array[:, 0], weights_restricted_array[:, 1], weights_restricted_array[:, 2],
#         label='Pesos en la frontera', color='blue', linewidth=2)
ax1.scatter([1, 0, 0], [0, 1, 0], [0, 0, 1], color='black', s=30, label='Vértices (portafolios puros)')
ax1.set_xlabel('$w_1$')
ax1.set_ylabel('$w_2$')
ax1.set_zlabel('$w_3$')
ax1.set_title('Distribución de pesos (Triángulo)')
ax1.legend()

# Gráfica de la bala de Markowitz
ax2 = fig.add_subplot(122)
ax2.plot(risks_full, returns_full, label='Bala completa (ventas cortas)', color='red', linestyle='--')
ax2.plot(risks_restricted, risks_restricted, label='Bala sin ventas cortas', color='green', linewidth=2)
ax2.set_xlabel('Riesgo (Desviación estándar)')
ax2.set_ylabel('Rendimiento esperado')
ax2.set_title('Bala de Markowitz')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()


# %% cell 22
import numpy as np
import matplotlib.pyplot as plt

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(cov_matrix, B, b)

mu_target = mu @ w_opt.T
# mu*

print('w* =', w_opt)
print(f'Rendimiento = {w_opt @ C @ w_opt.T:.4f}')
print(f'Riesgo = {mu_target:.4f}')


# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 50
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Graficar el plano 3D rotado
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(w1_valid, w2_valid, w3_valid, alpha=0.5, label="Plano $w_1 + w_2 + w_3 = 1$")
ax.view_init(elev=30, azim=45)  # Rotación del plano (cambiar elevación y ángulo azimutal)
ax.set_xlabel('$w_1$')
ax.set_ylabel('$w_2$')
ax.set_zlabel('$w_3$')
ax.set_title('Plano 3D de pesos con $w_1 + w_2 + w_3 = 1$')
ax.legend()
plt.show()

# Generar muchos pares de puntos en el plano
num_pairs = 200
indices = np.random.choice(len(w1_valid), size=(num_pairs, 2), replace=False)
pairs = [(np.array([w1_valid[i], w2_valid[i], w3_valid[i]]),
          np.array([w1_valid[j], w2_valid[j], w3_valid[j]])) for i, j in indices]

# Calcular sigma^2 para cada par de puntos
sigma_positive = []
sigma_negative = []
#mu_target = 0.15  # Rendimiento objetivo

for a, b in pairs:
    t = (mu_target - mu @ b) / (mu @ (a - b))  # t óptimo
    portfolio = t * (a - b) + b  # Combinación convexa de a y b
    sigma_squared = portfolio.T @ cov_matrix @ portfolio  # Varianza
    if sigma_squared >= 0:  # Solo guardar resultados válidos
        sigma_positive.append(np.sqrt(sigma_squared))
        sigma_negative.append(-np.sqrt(sigma_squared))


# Graficar +/-sqrt(sigma^2)
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(range(len(sigma_positive)), sigma_positive, color='blue', label='+sqrt(sigma^2)', alpha=0.7)
ax.scatter(range(len(sigma_negative)), sigma_negative, color='orange', label='-sqrt(sigma^2)', alpha=0.7)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.set_title('Gráfica 2D de +/-sqrt(sigma^2)')
ax.set_xlabel('Ínmu @ w_opt.Tdice de par de puntos')
ax.set_ylabel(r'$\pm \sqrt{\sigma^2}$')
ax.legend()
plt.show()


# %% cell 23
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])

# %% cell 24
np.linalg.inv(cov_matrix)

# %% cell 25
import numpy as np
import matplotlib.pyplot as plt

# Datos simulados: rendimientos esperados y matriz de covarianzas
mu = np.array([0.12, 0.18, 0.10])  # Rendimientos esperados
cov_matrix = np.array([
    [0.1, 0, 0],
    [0, 0.12, 0],
    [0, 0, 0.08]
])  # Matriz de covarianzas

B = np.ones((1, len(C)))  # Matriz de restricciones (1 x n)
b = np.array([1])         # Vector de restricciones (1 x 1)

# Llamada a la función
w_opt, lambda_opt = lagrange_quadratic(cov_matrix, B, b)

mu_target = mu @ w_opt.T
# mu*

print('w* =', w_opt)
print(f'Rendimiento = {w_opt @ C @ w_opt.T:.4f}')
print(f'Riesgo = {mu_target:.4f}')


# Generar el plano w_1 + w_2 + w_3 = 1, con w_i >= 0
num_points = 50
w1 = np.linspace(0, 1, num_points)
w2 = np.linspace(0, 1, num_points)
w1, w2 = np.meshgrid(w1, w2)
w3 = 1 - w1 - w2  # Restricción w_1 + w_2 + w_3 = 1
valid = w3 >= 0   # Filtrar combinaciones válidas donde w_i >= 0

w1_valid = w1[valid]
w2_valid = w2[valid]
w3_valid = w3[valid]

# Graficar el plano 3D rotado
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(w1_valid, w2_valid, w3_valid, alpha=0.5, label="Plano $w_1 + w_2 + w_3 = 1$")
ax.view_init(elev=30, azim=45)  # Rotación del plano (cambiar elevación y ángulo azimutal)
ax.set_xlabel('$w_1$')
ax.set_ylabel('$w_2$')
ax.set_zlabel('$w_3$')
ax.set_title('Plano 3D de pesos con $w_1 + w_2 + w_3 = 1$')
ax.legend()
plt.show()

# Generar muchos pares de puntos en el plano
num_pairs = 200
indices = np.random.choice(len(w1_valid), size=(num_pairs, 2), replace=False)
pairs = [(np.array([w1_valid[i], w2_valid[i], w3_valid[i]]),
          np.array([w1_valid[j], w2_valid[j], w3_valid[j]])) for i, j in indices]

# Calcular sigma^2 para cada par de puntos
sigma_positive = []
sigma_negative = []
#mu_target = 0.15  # Rendimiento objetivo

u = np.linspace(mu_target,10*mu_target,20)

for mu_i in u:
    for a, b in pairs:
        if np.isclose(mu @ (a - b), 0):
            continue
        t = (mu_i - mu @ b) / (mu @ (a - b))  # t óptimo
        portfolio = t * (a - b) + b  # Combinación convexa de a y b
        sigma_squared = portfolio.T @ cov_matrix @ portfolio  # Varianza
        if sigma_squared >= 0:  # Solo guardar resultados válidos
            sigma_positive.append(np.sqrt(sigma_squared))
            sigma_negative.append(-np.sqrt(sigma_squared))

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(sigma_positive)
ax1.legend()
plt.show()
print(sigma_positive)

# %% cell 26
# Graficar +/-sqrt(sigma^2)
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(u, sigma_positive, color='blue', label='+sqrt(sigma^2)', alpha=0.7)
ax.scatter(u, sigma_negative, color='orange', label='-sqrt(sigma^2)', alpha=0.7)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.set_title('Gráfica 2D de +/-sqrt(sigma^2)')
ax.set_xlabel('Ínmu @ w_opt.Tdice de par de puntos')
ax.set_ylabel(r'$\pm \sqrt{\sigma^2}$')
ax.legend()
plt.show()


# %% cell 27
# Graficar +/-sqrt(sigma^2)
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(u, sigma_positive, color='blue', label='+sqrt(sigma^2)', alpha=0.7)
ax.scatter(u, sigma_negative, color='orange', label='-sqrt(sigma^2)', alpha=0.7)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.set_title('Gráfica 2D de +/-sqrt(sigma^2)')
ax.set_xlabel('Ínmu @ w_opt.Tdice de par de puntos')
ax.set_ylabel(r'$\pm \sqrt{\sigma^2}$')
ax.legend()
plt.show()


# %% cell 28

