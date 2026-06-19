"""Tema 04 - Resolución numérica de una EDA por Monte Carlo.

Modelo: C'(t)=a-bC(t), C(0)=C0, C0~U(0,50).
"""

import matplotlib.pyplot as plt
import numpy as np

from ingmat_edas.rde import monte_carlo_linear_decay
from ingmat_edas.plots import save_current_figure


t = np.linspace(0, 100, 300)
result = monte_carlo_linear_decay(
    t_grid=t,
    a=5.0,
    b=0.1,
    c0_sampler=lambda rng, n: rng.uniform(0.0, 50.0, size=n),
    n_samples=2_000,
    seed=7,
)

plt.figure()
plt.plot(result["t"], result["mean"])
plt.xlabel("tiempo")
plt.ylabel("E[C(t)]")
plt.title("Media Monte Carlo")
save_current_figure("tema04_media_monte_carlo.png")

plt.figure()
plt.plot(result["t"], result["var"])
plt.xlabel("tiempo")
plt.ylabel("Var[C(t)]")
plt.title("Varianza Monte Carlo")
save_current_figure("tema04_varianza_monte_carlo.png")
print("Figuras guardadas en outputs/")
