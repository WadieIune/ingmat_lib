"""Utilidades para variables y vectores aleatorios.

Las funciones de este módulo son pequeñas piezas reutilizables para los Temas 1 y 2:
truncamiento, transformaciones unidimensionales y estimación empírica de CDF.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad
from scipy.stats import beta as beta_dist


Array = np.ndarray


def empirical_cdf(samples: ArrayLike, grid: ArrayLike) -> Array:
    """Calcula la CDF empírica en una rejilla.

    Parameters
    ----------
    samples:
        Muestra unidimensional.
    grid:
        Puntos donde se evalúa la CDF.
    """
    x = np.asarray(samples, dtype=float)
    g = np.asarray(grid, dtype=float)
    return np.array([(x <= value).mean() for value in g])


def truncated_pdf(
    x: ArrayLike,
    base_pdf: Callable[[ArrayLike], ArrayLike],
    lower: float,
    upper: float,
    normalizing_constant: float | None = None,
) -> Array:
    """Densidad truncada de una VA continua en ``[lower, upper]``.

    Si ``normalizing_constant`` no se proporciona, se calcula por integración numérica.
    """
    values = np.asarray(x, dtype=float)
    if lower >= upper:
        raise ValueError("lower debe ser menor que upper")
    if normalizing_constant is None:
        normalizing_constant = quad(lambda z: float(np.asarray(base_pdf(z))), lower, upper)[0]
    if normalizing_constant <= 0:
        raise ValueError("La constante de normalización debe ser positiva")
    out = np.zeros_like(values, dtype=float)
    mask = (values >= lower) & (values <= upper)
    out[mask] = np.asarray(base_pdf(values[mask]), dtype=float) / normalizing_constant
    return out


def beta_truncated_pdf(x: ArrayLike, a: float, b: float, lower: float, upper: float) -> Array:
    """Densidad Beta(a,b) truncada en ``[lower, upper]``."""
    norm = beta_dist.cdf(upper, a, b) - beta_dist.cdf(lower, a, b)
    return truncated_pdf(x, lambda z: beta_dist.pdf(z, a, b), lower, upper, norm)


def transform_pdf_1d(
    y: ArrayLike,
    inverse: Callable[[ArrayLike], ArrayLike],
    inverse_derivative_abs: Callable[[ArrayLike], ArrayLike],
    base_pdf: Callable[[ArrayLike], ArrayLike],
) -> Array:
    """Teorema de transformación para una VA continua monótona.

    Para ``Y=g(X)`` y ``x=g^{-1}(y)``:

    ``f_Y(y) = f_X(g^{-1}(y)) |d g^{-1}(y)/dy|``.
    """
    y_arr = np.asarray(y, dtype=float)
    x = inverse(y_arr)
    jac = np.asarray(inverse_derivative_abs(y_arr), dtype=float)
    return np.asarray(base_pdf(x), dtype=float) * jac


def lognormal_pdf_from_normal(y: ArrayLike, mu: float, sigma: float) -> Array:
    """PDF de ``Y=exp(X)`` cuando ``X ~ N(mu, sigma^2)`` usando transformación."""
    y_arr = np.asarray(y, dtype=float)
    out = np.zeros_like(y_arr, dtype=float)
    mask = y_arr > 0
    out[mask] = (
        np.exp(-0.5 * ((np.log(y_arr[mask]) - mu) / sigma) ** 2)
        / (np.sqrt(2 * np.pi) * sigma * y_arr[mask])
    )
    return out


def covariance_matrix(samples: ArrayLike) -> Array:
    """Matriz de varianzas-covarianzas por columnas.

    ``samples`` debe tener forma ``(n_muestras, dimension)``.
    """
    x = np.asarray(samples, dtype=float)
    if x.ndim != 2:
        raise ValueError("samples debe ser una matriz de forma (n_muestras, dimension)")
    return np.cov(x, rowvar=False, ddof=1)
