"""Modulo 2 - Browniano por normales, camino reescalado y Poisson."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from calculo_estocasticos_finanzas import (
    poisson_counts_on_grid,
    simulate_brownian_motion,
    simulate_poisson_interarrivals,
    simulate_rescaled_random_walk,
)

OUT = Path("outputs/modulo02_finanzas")
OUT.mkdir(parents=True, exist_ok=True)

t_rw, rw = simulate_rescaled_random_walk(T=1.0, n_steps=300, n_paths=3, seed=1)
t_bm, bm = simulate_brownian_motion(T=1.0, n_steps=300, n_paths=3, seed=1)
plt.figure(figsize=(8, 4))
for path in rw:
    plt.plot(t_rw, path, linewidth=1)
plt.title("Camino aleatorio reescalado")
plt.xlabel("t")
plt.ylabel("S_t")
plt.tight_layout()
plt.savefig(OUT / "m02_03_camino_reescalado.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4))
for path in bm:
    plt.plot(t_bm, path, linewidth=1)
plt.title("Browniano simulado con incrementos normales")
plt.xlabel("t")
plt.ylabel("W_t")
plt.tight_layout()
plt.savefig(OUT / "m02_03_browniano_normales.png", dpi=150)
plt.close()

arrivals = simulate_poisson_interarrivals(rate=4.0, T=3.0, n_paths=1, seed=2)[0]
t_grid = np.linspace(0.0, 3.0, 301)
counts = poisson_counts_on_grid(arrivals, t_grid)
plt.figure(figsize=(8, 4))
plt.step(t_grid, counts, where="post")
plt.title("Proceso de Poisson desde tiempos entre saltos")
plt.xlabel("t")
plt.ylabel("N_t")
plt.tight_layout()
plt.savefig(OUT / "m02_03_poisson_interarribos.png", dpi=150)
plt.close()

print(f"Numero de saltos simulado en [0,3]: {len(arrivals)}")
print("Primeros tiempos de llegada:", np.round(arrivals[:5], 4).tolist())
