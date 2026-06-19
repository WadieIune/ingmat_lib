"""Modulo 2 - cadenas de Markov para migracion de ratings y default."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from calculo_estocasticos_finanzas import default_probabilities

OUT = Path("outputs/modulo02_finanzas")
OUT.mkdir(parents=True, exist_ok=True)

ratings = ["Aaa", "Aa", "A", "Baa", "Ba", "B", "Caa", "Ca-C", "Default"]
P = np.array(
    [
        [82.29, 16.75, 0.95, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00],
        [33.10, 34.03, 32.11, 0.75, 0.01, 0.00, 0.00, 0.00, 0.00],
        [0.84, 30.19, 44.79, 22.74, 1.44, 0.00, 0.00, 0.00, 0.00],
        [0.01, 2.44, 28.75, 44.72, 22.75, 1.32, 0.01, 0.00, 0.00],
        [0.00, 0.00, 1.40, 23.69, 48.35, 25.22, 1.32, 0.01, 0.00],
        [0.00, 0.00, 0.00, 1.13, 20.64, 39.16, 37.81, 1.25, 0.01],
        [0.00, 0.00, 0.00, 0.01, 1.69, 11.69, 64.33, 20.21, 2.08],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.86, 14.86, 43.10, 41.18],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 100.00],
    ],
    dtype=float,
) / 100.0
# Pequeno ajuste numerico para asegurar filas que suman 1.
P = P / P.sum(axis=1, keepdims=True)

horizon = 25
out = default_probabilities(P, horizon=horizon, default_state=ratings.index("Default"))
exact = out["exact"]
years = np.arange(1, horizon + 1)

plt.figure(figsize=(8, 4))
for idx, label in enumerate(["Aaa", "A", "Baa", "B", "Caa", "Ca-C"]):
    plt.plot(years, 100 * exact[:, ratings.index(label)], label=label)
plt.title("Default exacto por ano segun rating inicial")
plt.xlabel("ano")
plt.ylabel("probabilidad (%)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "m02_02_default_exacto.png", dpi=150)
plt.close()

portfolio_counts = np.array([136, 694, 1298, 1175, 578, 817, 304, 53, 0], dtype=float)
portfolio_dist = portfolio_counts / portfolio_counts.sum()
portfolio = default_probabilities(P, horizon=horizon, default_state=ratings.index("Default"), initial_distribution=portfolio_dist)
print("Probabilidad esperada de default exacto de cartera por ano:")
for year, prob in zip(years[:10], portfolio["exact"][:10]):
    print(f"  ano {year:2d}: {100*prob:.3f}%")
