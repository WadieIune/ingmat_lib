from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def series_to_supervised(data: ArrayLike, n_in: int, n_out: int = 1, dropnan: bool = True) -> pd.DataFrame:
    """Transforma una serie temporal en matriz supervisada con retardos.

    Adaptacion de la funcion usada en el notebook de Empirical Mode Decomposition.
    """
    if n_in < 1 or n_out < 1:
        raise ValueError("n_in y n_out deben ser >= 1.")
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_vars = arr.shape[1]
    df = pd.DataFrame(arr)
    cols: list[pd.DataFrame] = []
    names: list[str] = []
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [f"var{j+1}(t-{i})" for j in range(n_vars)]
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [f"var{j+1}(t)" for j in range(n_vars)]
        else:
            names += [f"var{j+1}(t+{i})" for j in range(n_vars)]
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def lag_matrix(data: ArrayLike, lags: int, include_current: bool = False) -> np.ndarray:
    """Matriz numpy de retardos para modelos cuantitativos."""
    supervised = series_to_supervised(data, n_in=lags, n_out=1, dropnan=True)
    arr = supervised.to_numpy(dtype=float)
    return arr if include_current else arr[:, :-1]
