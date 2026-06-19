"""Modulo 2 - puente browniano y equivalencia B_t = W_t - t W_1."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from calculo_estocasticos_finanzas import brownian_bridge_from_motion, simulate_brownian_motion

OUT = Path("outputs/modulo02_finanzas")
OUT.mkdir(parents=True, exist_ok=True)

t, w = simulate_brownian_motion(T=1.0, n_steps=250, n_paths=3000, seed=42)
bridge = brownian_bridge_from_motion(t, w)

plt.figure(figsize=(8, 4))
for path in bridge[:10]:
    plt.plot(t, path, linewidth=1)
plt.title("Trayectorias de puente browniano estandar")
plt.xlabel("t")
plt.ylabel("B_t")
plt.tight_layout()
plt.savefig(OUT / "m02_04_puente_trayectorias.png", dpi=150)
plt.close()

for target in [0.4, 0.8]:
    idx = int(round(target * 250))
    values = bridge[:, idx]
    print(f"t={target:.1f}: media={np.mean(values):.4f}, var sim={np.var(values):.4f}, var teor={target*(1-target):.4f}")
    plt.figure(figsize=(7, 4))
    plt.hist(values, bins=40, density=True)
    plt.title(f"Distribucion del puente en t={target:.1f}")
    plt.xlabel("B_t")
    plt.ylabel("densidad")
    plt.tight_layout()
    plt.savefig(OUT / f"m02_04_puente_hist_t{int(10*target)}.png", dpi=150)
    plt.close()
