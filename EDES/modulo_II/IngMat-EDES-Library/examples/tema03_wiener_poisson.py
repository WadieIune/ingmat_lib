"""Tema 03 - Procesos de Wiener y Poisson."""

import numpy as np
import matplotlib.pyplot as plt

from ingmat_edas.processes import (
    counts_on_grid,
    simulate_poisson_homogeneous,
    simulate_poisson_nonhomogeneous,
    simulate_wiener,
)
from ingmat_edas.plots import save_current_figure

# Wiener
T = 2.0
t, w = simulate_wiener(T=T, n_steps=500, n_paths=5, seed=42)
plt.figure()
for path in w:
    plt.plot(t, path)
plt.xlabel("t")
plt.ylabel("W(t)")
plt.title("Trayectorias del proceso de Wiener")
save_current_figure("tema03_wiener.png")

# Poisson homogéneo
paths = simulate_poisson_homogeneous(rate=2.0, T=10.0, n_paths=3, seed=10)
plt.figure()
for times, counts in paths:
    plt.step(times, counts, where="post")
plt.xlabel("t")
plt.ylabel("N(t)")
plt.title("Proceso de Poisson homogéneo")
save_current_figure("tema03_poisson_homogeneo.png")

# Poisson no homogéneo con lambda(t)=2+sin(t)
rate_func = lambda x: 2.0 + np.sin(x)
events = simulate_poisson_nonhomogeneous(rate_func, rate_upper_bound=3.0, T=10.0, n_paths=1, seed=15)[0]
grid = np.linspace(0, 10, 200)
counts = counts_on_grid(events, grid)
plt.figure()
plt.step(grid, counts, where="post")
plt.xlabel("t")
plt.ylabel("N(t)")
plt.title("Poisson no homogéneo: lambda(t)=2+sin(t)")
save_current_figure("tema03_poisson_no_homogeneo.png")
print("Figuras guardadas en outputs/")
