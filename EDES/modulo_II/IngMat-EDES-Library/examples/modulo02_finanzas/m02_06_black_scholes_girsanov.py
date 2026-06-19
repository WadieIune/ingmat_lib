"""Modulo 2 - Black-Scholes y densidad de Girsanov."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from calculo_estocasticos_finanzas import (
    black_scholes_call,
    black_scholes_put,
    girsanov_density_constant_theta,
)

S0, K, r, sigma, T = 100.0, 100.0, 0.03, 0.20, 1.0
print(f"Call BS: {black_scholes_call(S0,K,r,sigma,T):.4f}")
print(f"Put  BS: {black_scholes_put(S0,K,r,sigma,T):.4f}")

rng = np.random.default_rng(7)
w_T = rng.normal(0.0, np.sqrt(T), size=200000)
Z = girsanov_density_constant_theta(w_T, theta=0.35, T=T)
print(f"E[dQ/dP] simulado (debe ser 1): {np.mean(Z):.4f}")
print(f"W_T reponderado: {np.mean(Z*w_T):.4f} (aprox -theta*T)")
