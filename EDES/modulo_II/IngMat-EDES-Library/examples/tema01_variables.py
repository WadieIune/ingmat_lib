"""Tema 01 - Variables aleatorias: truncamiento y transformación."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta, uniform

from ingmat_edas.random_variables import beta_truncated_pdf, transform_pdf_1d
from ingmat_edas.plots import save_current_figure


x = np.linspace(0, 1, 500)
trunc = beta_truncated_pdf(x, a=2, b=3, lower=0.0, upper=0.5)

plt.figure()
plt.plot(x, beta.pdf(x, 2, 3), label="Beta(2,3)")
plt.plot(x, trunc, label="Beta(2,3) truncada [0,0.5]")
plt.xlabel("x")
plt.ylabel("densidad")
plt.legend()
save_current_figure("tema01_beta_truncada.png")

# Transformación Y=X^2 con X~U(0,a)
a = 2.0
y = np.linspace(1e-4, a**2, 500)
f_y = transform_pdf_1d(
    y,
    inverse=np.sqrt,
    inverse_derivative_abs=lambda yy: 1.0 / (2.0 * np.sqrt(yy)),
    base_pdf=lambda z: uniform.pdf(z, loc=0, scale=a),
)

plt.figure()
plt.plot(y, f_y)
plt.xlabel("y")
plt.ylabel("f_Y(y)")
plt.title("Transformación Y=X^2, X~U(0,a)")
save_current_figure("tema01_transformacion_y_x2.png")
print("Figuras guardadas en outputs/")
