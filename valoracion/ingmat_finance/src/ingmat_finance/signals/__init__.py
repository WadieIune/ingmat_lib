"""Compatibilidad con versiones previas: usa `ingmat_finance.timeseries` para nuevo codigo."""

from .time_series import (
    empirical_mode_decomposition,
    extrema_indices,
    hilbert_phase,
    instantaneous_frequency,
    series_to_supervised,
)

__all__ = [
    "series_to_supervised",
    "extrema_indices",
    "hilbert_phase",
    "instantaneous_frequency",
    "empirical_mode_decomposition",
]
