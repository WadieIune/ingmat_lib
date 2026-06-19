"""Compatibilidad: funciones Brownianas del modulo 2."""

from .continuous import (
    brownian_bridge_from_motion,
    brownian_bridge_midpoint,
    simulate_brownian_motion,
    simulate_correlated_brownian_2d,
)

__all__ = [
    "brownian_bridge_from_motion",
    "brownian_bridge_midpoint",
    "simulate_brownian_motion",
    "simulate_correlated_brownian_2d",
]
