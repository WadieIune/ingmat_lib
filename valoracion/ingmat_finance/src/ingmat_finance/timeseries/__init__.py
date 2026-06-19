"""Herramientas de series temporales, backtesting y EMD."""

from .backtest import (
    apply_signal_strategy,
    buy_and_hold_returns,
    negative_return_reversal_signal,
    prices_to_returns,
)
from .emd import (
    EMDResult,
    emd_features,
    empirical_mode_decomposition,
    instantaneous_frequency,
    instantaneous_phase,
    is_imf,
)
from .features import lag_matrix, series_to_supervised

__all__ = [name for name in globals() if not name.startswith("_")]
