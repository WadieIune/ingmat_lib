"""Tema 09 - Euler-Maruyama para movimiento Browniano geométrico."""

import numpy as np
import matplotlib.pyplot as plt

from ingmat_edas.sde import euler_maruyama, geometric_brownian_moments
from ingmat_edas.plots import save_current_figure

S0, mu, sigma = 1.0, 0.15, 0.35
T, n_steps, n_paths = 2.0, 600, 5_000

drift = lambda t, x: mu * x
diffusion = lambda t, x: sigma * x
t, paths, _ = euler_maruyama(drift, diffusion, S0, T, n_steps, n_paths, seed=77)
mean_exact, var_exact = geometric_brownian_moments(S0, mu, sigma, t)

plt.figure()
plt.plot(t, paths.mean(axis=0), label="media EM")
plt.plot(t, mean_exact, linestyle="--", label="media exacta")
plt.xlabel("t")
plt.ylabel("E[S(t)]")
plt.legend()
save_current_figure("tema09_gbm_media.png")

plt.figure()
plt.plot(t, paths.var(axis=0), label="varianza EM")
plt.plot(t, var_exact, linestyle="--", label="varianza exacta")
plt.xlabel("t")
plt.ylabel("Var[S(t)]")
plt.legend()
save_current_figure("tema09_gbm_varianza.png")
print("Figuras guardadas en outputs/")
