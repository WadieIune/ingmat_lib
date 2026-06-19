"""Tema 08 - Integrales de Itô y verificación del lema de Itô."""

import numpy as np
import matplotlib.pyplot as plt

from ingmat_edas.processes import simulate_wiener
from ingmat_edas.sde import ito_integral_left
from ingmat_edas.plots import save_current_figure

T = 1.0
n_steps = 5_000
n_paths = 4_000
t, W = simulate_wiener(T, n_steps, n_paths, seed=101)

# int_0^T W_s dW_s ~= 0.5*(W_T^2 - T)
ito_num = ito_integral_left(W[:, :-1], W)
ito_exact = 0.5 * (W[:, -1] ** 2 - T)
error = ito_num - ito_exact
print("Error medio:", float(error.mean()))
print("RMSE:", float(np.sqrt(np.mean(error**2))))

plt.figure()
plt.hist(error, bins=70, density=True)
plt.xlabel("error")
plt.ylabel("densidad")
plt.title("Error de la aproximación: int W dW")
save_current_figure("tema08_error_ito_wdw.png")
