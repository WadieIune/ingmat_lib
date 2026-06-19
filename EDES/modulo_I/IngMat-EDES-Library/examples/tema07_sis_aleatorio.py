"""Tema 07 - Modelo SIS con parámetros aleatorios."""

import matplotlib.pyplot as plt
import numpy as np

from ingmat_edas.rde import sis_monte_carlo
from ingmat_edas.plots import save_current_figure


def sampler(rng, n):
    s0 = rng.beta(20, 18, size=n)                # porcentaje susceptible inicial
    gamma = rng.lognormal(mean=np.log(0.08), sigma=0.08, size=n)
    beta = rng.lognormal(mean=np.log(0.12), sigma=0.12, size=n)
    return s0, gamma, beta


t = np.linspace(0, 50, 250)
res = sis_monte_carlo(t, sampler=sampler, n_samples=5_000, seed=123)

plt.figure()
plt.plot(res["t"], res["mean_S"], label="E[S(t)]")
plt.plot(res["t"], res["mean_I"], label="E[I(t)]")
plt.xlabel("t")
plt.ylabel("proporción")
plt.title("Modelo SIS aleatorio")
plt.legend()
save_current_figure("tema07_sis_medias.png")

print("P(R0 < 1) estimada:", float(np.mean(res["R0"] < 1.0)))
