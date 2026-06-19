from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks, hilbert


def _as_1d(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size < 3:
        raise ValueError("Se necesitan al menos tres observaciones.")
    return arr


def _envelope(y: np.ndarray, maxima: bool) -> np.ndarray:
    idx, _ = find_peaks(y if maxima else -y)
    # Incluir extremos para estabilizar interpolacion.
    idx = np.unique(np.concatenate([[0], idx, [len(y) - 1]]))
    vals = y[idx]
    if idx.size < 4:
        return np.interp(np.arange(len(y)), idx, vals)
    return CubicSpline(idx, vals, bc_type="natural")(np.arange(len(y)))


def _zero_crossings(y: np.ndarray) -> int:
    signs = np.signbit(y)
    return int(np.sum(signs[1:] != signs[:-1]))


def is_imf(y: ArrayLike, tolerance: float = 1e-2) -> bool:
    """Comprueba de forma aproximada si una senal cumple condiciones IMF."""
    arr = _as_1d(y)
    n_extrema = find_peaks(arr)[0].size + find_peaks(-arr)[0].size
    n_zero = _zero_crossings(arr)
    if abs(n_extrema - n_zero) > 1:
        return False
    upper = _envelope(arr, maxima=True)
    lower = _envelope(arr, maxima=False)
    mean_env = 0.5 * (upper + lower)
    scale = np.max(np.abs(arr)) or 1.0
    return bool(np.max(np.abs(mean_env)) / scale < tolerance)


@dataclass(frozen=True)
class EMDResult:
    imfs: np.ndarray
    residual: np.ndarray
    n_siftings: list[int]


def empirical_mode_decomposition(
    signal: ArrayLike,
    max_imfs: int | None = None,
    max_siftings: int = 100,
    sd_threshold: float = 0.2,
    envelope_tolerance: float = 1e-3,
) -> EMDResult:
    """Descomposicion modal empirica ligera sin dependencias externas.

    Esta version reproduce la logica del notebook EMD sin requerir `pyhht` ni TensorFlow.
    Es adecuada para ejemplos docentes y prototipos. Para produccion conviene validar
    la configuracion de sifting con datos reales.
    """
    x = _as_1d(signal)
    residual = x.copy()
    imfs: list[np.ndarray] = []
    n_siftings: list[int] = []
    max_imfs = max_imfs if max_imfs is not None else max(1, int(np.log2(x.size)))

    for _ in range(max_imfs):
        if find_peaks(residual)[0].size + find_peaks(-residual)[0].size < 2:
            break
        h = residual.copy()
        used = 0
        for used in range(1, max_siftings + 1):
            upper = _envelope(h, maxima=True)
            lower = _envelope(h, maxima=False)
            mean_env = 0.5 * (upper + lower)
            h_new = h - mean_env
            denom = np.sum(h**2) + 1e-15
            sd = float(np.sum((h - h_new) ** 2) / denom)
            h = h_new
            env_ratio = np.max(np.abs(mean_env)) / (np.max(np.abs(h)) + 1e-15)
            if sd < sd_threshold and env_ratio < envelope_tolerance:
                break
        imfs.append(h)
        n_siftings.append(used)
        residual = residual - h

    return EMDResult(imfs=np.asarray(imfs), residual=residual, n_siftings=n_siftings)


def instantaneous_phase(imfs: ArrayLike) -> np.ndarray:
    """Fase instantanea por transformada de Hilbert."""
    arr = np.asarray(imfs, dtype=float)
    return np.unwrap(np.angle(hilbert(arr, axis=-1)), axis=-1)


def instantaneous_frequency(imfs: ArrayLike, dt: float = 1.0) -> np.ndarray:
    """Frecuencia instantanea aproximada de IMFs."""
    phase = instantaneous_phase(imfs)
    return np.diff(phase, axis=-1) / (2.0 * np.pi * dt)


def emd_features(signal: ArrayLike, lookback: int, max_imfs: int | None = None) -> np.ndarray:
    """Crea caracteristicas supervisadas a partir de IMFs y retardos."""
    from .features import series_to_supervised

    result = empirical_mode_decomposition(signal, max_imfs=max_imfs)
    if result.imfs.size == 0:
        raise ValueError("No se han podido extraer IMFs.")
    features = result.imfs.T
    return series_to_supervised(features, n_in=lookback, n_out=1, dropnan=True).to_numpy(dtype=float)
