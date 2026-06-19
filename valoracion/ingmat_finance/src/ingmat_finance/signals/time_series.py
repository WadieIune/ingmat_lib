from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import argrelmax, argrelmin, hilbert

from ingmat_finance.timeseries import empirical_mode_decomposition as _emd_result
from ingmat_finance.timeseries import series_to_supervised


def extrema_indices(signal: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices de minimos, maximos y cruces por cero de una senal 1D."""
    x = np.asarray(signal, dtype=float).reshape(-1)
    if x.size < 3:
        raise ValueError("La senal debe tener al menos tres observaciones.")
    maxima = argrelmax(x)[0]
    minima = argrelmin(x)[0]
    zero_cross = np.where(x[:-1] * x[1:] < 0)[0]
    if np.any(x == 0):
        zero_cross = np.unique(np.r_[zero_cross, np.where(x == 0)[0]])
    return minima, maxima, zero_cross


def hilbert_phase(signal: ArrayLike, unwrap: bool = True) -> np.ndarray:
    """Fase instantanea mediante transformada de Hilbert."""
    analytic = hilbert(np.asarray(signal, dtype=float), axis=-1)
    phase = np.angle(analytic)
    return np.unwrap(phase, axis=-1) if unwrap else phase


def instantaneous_frequency(signal: ArrayLike, dt: float = 1.0) -> np.ndarray:
    """Frecuencia instantanea aproximada desde la fase de Hilbert."""
    if dt <= 0:
        raise ValueError("dt debe ser positivo.")
    phase = hilbert_phase(signal, unwrap=True)
    return np.diff(phase, axis=-1) / (2.0 * np.pi * dt)


def empirical_mode_decomposition(signal: ArrayLike, max_imfs: int | None = None) -> np.ndarray:
    """Compatibilidad: devuelve solo la matriz de IMFs del nuevo modulo timeseries."""
    return _emd_result(signal, max_imfs=max_imfs).imfs
