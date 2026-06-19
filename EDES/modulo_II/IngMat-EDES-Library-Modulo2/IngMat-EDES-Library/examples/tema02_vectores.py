"""Tema 02 - Vectores aleatorios: suma de exponenciales y covarianza."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma

from ingmat_edas.random_variables import covariance_matrix
from ingmat_edas.plots import save_current_figure

rng = np.random.default_rng(123)
lam = 2.0
n = 20_000
x1 = rng.exponential(1 / lam, size=n)
x2 = rng.exponential(1 / lam, size=n)
suma = x1 + x2

print("Matriz de covarianzas de (X1, X2, X1+X2):")
print(covariance_matrix(np.column_stack([x1, x2, suma])))

grid = np.linspace(0, np.percentile(suma, 99.5), 500)
plt.figure()
plt.hist(suma, bins=70, density=True, alpha=0.4, label="Monte Carlo")
plt.plot(grid, gamma.pdf(grid, a=2, scale=1 / lam), label="Gamma(k=2, rate=lambda)")
plt.xlabel("x")
plt.ylabel("densidad")
plt.legend()
save_current_figure("tema02_suma_exponenciales.png")
print("Figura guardada en outputs/")
