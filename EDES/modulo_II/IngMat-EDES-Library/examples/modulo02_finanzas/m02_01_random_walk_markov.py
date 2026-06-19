"""Modulo 2 - procesos discretos: camino aleatorio, ruina y Markov."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from calculo_estocasticos_finanzas import (
    gambler_ruin_probability,
    maximum_chain_uniform_transition,
    simulate_markov_chain,
    simulate_random_walk,
)

OUT = Path("outputs/modulo02_finanzas")
OUT.mkdir(parents=True, exist_ok=True)

paths = simulate_random_walk(n_steps=100, n_paths=5, p_up=0.5, seed=123)
plt.figure(figsize=(8, 4))
for path in paths:
    plt.plot(path, linewidth=1)
plt.title("Caminos aleatorios simetricos")
plt.xlabel("n")
plt.ylabel("S_n")
plt.tight_layout()
plt.savefig(OUT / "m02_01_random_walk.png", dpi=150)
plt.close()

starts = np.arange(0, 21)
ruin = [gambler_ruin_probability(int(s), target=20, p_up=0.5) for s in starts]
plt.figure(figsize=(7, 4))
plt.plot(starts, ruin, marker="o")
plt.title("Probabilidad de ruina del jugador")
plt.xlabel("capital inicial")
plt.ylabel("P(ruina)")
plt.tight_layout()
plt.savefig(OUT / "m02_01_ruina.png", dpi=150)
plt.close()

states, P = maximum_chain_uniform_transition()
chain = simulate_markov_chain(P, initial_state=np.array([1 / 3, 1 / 3, 1 / 3]), n_steps=10, n_paths=5000, seed=321)
terminal_states = states[chain[:, -1]]
print("Estados:", states.tolist())
print("Matriz P:\n", P)
print("Distribucion simulada de X_10=max(Y_1,...,Y_10):")
for state in states:
    print(f"  P(X_10={state}) ~= {np.mean(terminal_states == state):.4f}")
print(f"P_ruina(start=10,target=20,p=0.5) = {gambler_ruin_probability(10,20):.4f}")
