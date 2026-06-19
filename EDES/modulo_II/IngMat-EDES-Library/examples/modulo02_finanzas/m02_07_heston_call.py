"""Modulo 2 - ejercicio continuo: call europea bajo Heston por Monte Carlo."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calculo_estocasticos_finanzas import heston_call_mc

result = heston_call_mc(
    r=0.01,
    rho=0.50,
    a=0.02,
    b=0.03,
    sigma=0.06,
    S0=100.0,
    V0=0.10,
    K=100.0,
    T=1.0,
    n_steps=200,
    n_paths=20000,
    seed=2024,
)
print(f"Precio Heston MC: {result['price']:.4f} +/- {1.96*result['stderr']:.4f} (IC 95%)")
