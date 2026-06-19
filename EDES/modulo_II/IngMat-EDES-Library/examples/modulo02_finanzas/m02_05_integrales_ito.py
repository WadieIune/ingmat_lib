"""Modulo 2 - integrales de Ito usadas en los Excel de integral estocastica."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from calculo_estocasticos_finanzas import simulate_integral_W_dW, simulate_integral_t_dW

OUT = Path("outputs/modulo02_finanzas")
OUT.mkdir(parents=True, exist_ok=True)

values_t, mean_t, var_t = simulate_integral_t_dW(T=1.0, n_steps=1000, n_paths=15000, seed=10)
print(f"int_0^1 t dW_t: media sim={np.mean(values_t):.4f}, var sim={np.var(values_t):.4f}, var teor={var_t:.4f}")
plt.figure(figsize=(7, 4))
plt.hist(values_t, bins=50, density=True)
plt.title("Integral de Ito: int_0^1 t dW_t")
plt.xlabel("valor")
plt.ylabel("densidad")
plt.tight_layout()
plt.savefig(OUT / "m02_05_integral_t_dW.png", dpi=150)
plt.close()

approx, identity = simulate_integral_W_dW(T=1.0, n_steps=1000, n_paths=15000, seed=11)
print(f"int W dW: error medio abs={np.mean(np.abs(approx-identity)):.5f}")
plt.figure(figsize=(7, 4))
plt.scatter(identity, approx, s=3, alpha=0.3)
plt.title("Comparacion int W dW vs 0.5(W_1^2-1)")
plt.xlabel("identidad")
plt.ylabel("suma de Ito")
plt.tight_layout()
plt.savefig(OUT / "m02_05_integral_W_dW_comparacion.png", dpi=150)
plt.close()
