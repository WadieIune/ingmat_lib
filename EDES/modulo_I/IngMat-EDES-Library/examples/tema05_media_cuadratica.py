"""Tema 05 - Continuidad y diferenciabilidad en media cuadrática.

Ejemplo Z(t)=C t + D con C,D no correlacionadas.
"""

import numpy as np
import matplotlib.pyplot as plt

from ingmat_edas.plots import save_current_figure

m_c, m_d = 1.0, 2.0
var_c, var_d = 0.5, 0.2

def gamma_z(t, s):
    # E[(Ct+D)(Cs+D)] con C,D no correlacionadas
    e_c2 = var_c + m_c**2
    e_d2 = var_d + m_d**2
    return e_c2 * t * s + m_c * m_d * (t + s) + e_d2

# Matriz de correlación sobre rejilla
T = np.linspace(0, 5, 120)
G = np.array([[gamma_z(t, s) for s in T] for t in T])

plt.figure()
plt.imshow(G, origin="lower", extent=[T.min(), T.max(), T.min(), T.max()], aspect="auto")
plt.colorbar(label="Gamma_Z(t,s)")
plt.xlabel("s")
plt.ylabel("t")
plt.title("Función de correlación de Z(t)=Ct+D")
save_current_figure("tema05_correlacion_mc.png")

# Derivada en MC: Z'(t)=C. Verificación por cocientes incrementales simulados.
rng = np.random.default_rng(3)
C = rng.normal(m_c, np.sqrt(var_c), size=10_000)
D = rng.normal(m_d, np.sqrt(var_d), size=10_000)
t0 = 2.0
hs = np.array([1e-1, 5e-2, 1e-2, 5e-3])
errors = []
for h in hs:
    quotient = ((C * (t0 + h) + D) - (C * t0 + D)) / h
    errors.append(np.mean((quotient - C) ** 2))
print("Errores MC del cociente incremental:", dict(zip(hs, errors)))
