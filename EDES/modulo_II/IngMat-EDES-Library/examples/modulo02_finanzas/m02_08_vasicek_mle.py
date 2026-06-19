"""Modulo 2 - Vasicek: simulacion exacta y estimacion por maxima verosimilitud."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt

from calculo_estocasticos_finanzas import fit_vasicek_mle, simulate_vasicek_exact, vasicek_mean_var

OUT = Path("outputs/modulo02_finanzas")
OUT.mkdir(parents=True, exist_ok=True)

alpha, r_eq, sigma, r0 = 0.5, 0.025, 0.015, 0.04
T, n_steps = 20.0, 2000
t, paths = simulate_vasicek_exact(alpha, r_eq, sigma, r0, T, n_steps, n_paths=1, seed=99)
fit = fit_vasicek_mle(paths[0], dt=T / n_steps)
mean, var = vasicek_mean_var(t, alpha, r_eq, sigma, r0)
print("Parametros reales:", {"alpha": alpha, "r_eq": r_eq, "sigma": sigma})
print("Estimacion MLE:", {k: round(v, 6) if isinstance(v, float) else v for k, v in fit.items() if k in ["alpha", "r_eq", "sigma", "success"]})

plt.figure(figsize=(8, 4))
plt.plot(t, paths[0], label="trayectoria")
plt.plot(t, mean, label="media teorica")
plt.title("Vasicek simulado y media teorica")
plt.xlabel("t")
plt.ylabel("r_t")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "m02_08_vasicek_mle.png", dpi=150)
plt.close()
