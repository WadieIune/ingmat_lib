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
import numpy as np

# Definición de matrices y vectores
C = np.array([[4, 2], [2, 3]])
B = np.array([[1, 1], [1, -1]])
b = np.array([[1], [0]])

# Llamada a la función
x_opt, lambda_opt = lagrange_quadratic(C, B, b)

print("λ* (minimización):", lambda_opt)
print("x* (minimización):", x_opt)


# %% md 6
# # Ejemplo de Maximización

# %% cell 7
import numpy as np

# Definición de matrices y vectores
C = np.array([[-3, -1], [-1, -4]])
B = np.array([[1, 2], [-1, 1]])
b = np.array([[2], [1]])

# Llamada a la función
x_opt, lambda_opt = lagrange_quadratic(C, B, b)

print("λ* (minimización):", lambda_opt)
print("x* (minimización):", x_opt)


# %% md 8
# # Ejemplo Práctico: Cálculo de inversión en títulos Óptimos

# %% cell 9
import numpy as np

# Definición de matrices y vectores
C = np.array([[2, 0, 0], [0, 1, 0], [0, 0, 3]])
B = np.array([[1, 1, 1], [5, 10, 15]])
b = np.array([[14], [150]])

# Llamada a la función
x_opt, lambda_opt = lagrange_quadratic(C, B, b)

print("λ* (minimización):", lambda_opt)
print("x* (minimización):", x_opt)
print(f'w* (minimización): {(x_opt / np.sum(x_opt) * 100).round(2)}%')
print(f'w* (minimización): {np.round(x_opt / np.sum(x_opt) * 100,2)}%')

# %% cell 10

