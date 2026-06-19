from __future__ import annotations
import numpy as np


def max_error(numerical, exact):
    return float(np.max(np.abs(np.asarray(numerical, dtype=float) - np.asarray(exact, dtype=float))))


def grid_mesh(x, t):
    return np.meshgrid(np.asarray(x, dtype=float), np.asarray(t, dtype=float), indexing="xy")
