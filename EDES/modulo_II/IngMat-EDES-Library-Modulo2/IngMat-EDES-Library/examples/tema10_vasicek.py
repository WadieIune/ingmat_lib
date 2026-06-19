"""Tema 10 - Modelo de Vasicek: simulación, momentos y MLE sintético."""

import numpy as np
import matplotlib.pyplot as plt

from ingmat_edas.sde import fit_vasicek_mle, vasicek_exact_path, vasicek_moments
from ingmat_edas.plots import save_current_figure

alpha, r_eq, sigma, r0 = 0.7, 0.04, 0.015, 0.08
T, n_steps = 5.0, 250
t, paths = vasicek_exact_path(alpha, r_eq, sigma, r0, T, n_steps, n_paths=20, seed=202)
mean, var = vasicek_moments(t, alpha, r_eq, sigma, r0)

plt.figure()
for p in paths[:10]:
    plt.plot(t, p, linewidth=0.8)
plt.plot(t, mean, linewidth=2.0, label="media")
plt.plot(t, mean + 2 * np.sqrt(var), linestyle="--", label="media +/- 2 sd")
plt.plot(t, mean - 2 * np.sqrt(var), linestyle="--")
plt.xlabel("t")
plt.ylabel("r(t)")
plt.title("Trayectorias Vasicek")
plt.legend()
save_current_figure("tema10_vasicek_trayectorias.png")

# Ajuste MLE con una trayectoria sintética
fit = fit_vasicek_mle(paths[0], dt=T / n_steps)
print("Parámetros verdaderos:", {"alpha": alpha, "r_equilibrium": r_eq, "sigma": sigma})
print("Estimación MLE:", fit)
