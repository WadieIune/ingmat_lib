"""Tema 06 - 1-FDP de una EDA de Riccati por transformación."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform

from ingmat_edas.rde import riccati_density, riccati_solution
from ingmat_edas.plots import save_current_figure

rng = np.random.default_rng(11)
a = 0.8
t = 1.0
n = 100_000
x0 = rng.uniform(0.2, 1.5, size=n)
x_t = riccati_solution([t], x0, a)[:, 0]

x_grid = np.linspace(x_t.min(), x_t.max(), 600)
f = riccati_density(x_grid, t, a, lambda z: uniform.pdf(z, loc=0.2, scale=1.3))

plt.figure()
plt.hist(x_t, bins=90, density=True, alpha=0.4, label="Monte Carlo")
plt.plot(x_grid, f, label="MTV")
plt.xlabel("x")
plt.ylabel("f_{X(t)}(x)")
plt.title("Densidad de X'= -aX^2")
plt.legend()
save_current_figure("tema06_riccati_density.png")
print("Figura guardada en outputs/")
