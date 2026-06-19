from __future__ import annotations

from typing import Callable
import numpy as np


def finite_difference(f: Callable[[float], float], x: float, h: float, derivative: int = 1,
                      scheme: str = "central", order: int = 2) -> float:
    """Finite-difference approximations for derivatives 1, 2 and 3."""
    scheme = scheme.lower()
    if derivative == 1:
        if scheme == "forward" and order == 1:
            return (f(x+h)-f(x))/h
        if scheme == "backward" and order == 1:
            return (f(x)-f(x-h))/h
        if scheme == "central" and order == 2:
            return (f(x+h)-f(x-h))/(2*h)
        if scheme == "forward" and order == 2:
            return (-f(x+2*h)+4*f(x+h)-3*f(x))/(2*h)
        if scheme == "backward" and order == 2:
            return (3*f(x)-4*f(x-h)+f(x-2*h))/(2*h)
        if scheme == "central" and order == 4:
            return (-f(x+2*h)+8*f(x+h)-8*f(x-h)+f(x-2*h))/(12*h)
    if derivative == 2:
        if scheme == "forward" and order == 1:
            return (f(x+2*h)-2*f(x+h)+f(x))/h**2
        if scheme == "backward" and order == 1:
            return (f(x)-2*f(x-h)+f(x-2*h))/h**2
        if scheme == "central" and order == 2:
            return (f(x+h)-2*f(x)+f(x-h))/h**2
        if scheme == "forward" and order == 2:
            return (-f(x+3*h)+4*f(x+2*h)-5*f(x+h)+2*f(x))/h**2
        if scheme == "backward" and order == 2:
            return (2*f(x)-5*f(x-h)+4*f(x-2*h)-f(x-3*h))/h**2
        if scheme == "central" and order == 4:
            return (-f(x+2*h)+16*f(x+h)-30*f(x)+16*f(x-h)-f(x-2*h))/(12*h**2)
    if derivative == 3:
        if scheme == "forward" and order == 1:
            return (f(x+3*h)-3*f(x+2*h)+3*f(x+h)-f(x))/h**3
        if scheme == "backward" and order == 1:
            return (f(x)-3*f(x-h)+3*f(x-2*h)-f(x-3*h))/h**3
        if scheme == "central" and order == 2:
            return (f(x+2*h)-2*f(x+h)+2*f(x-h)-f(x-2*h))/(2*h**3)
        if scheme == "central" and order == 4:
            return (-f(x+3*h)+8*f(x+2*h)-13*f(x+h)+13*f(x-h)-8*f(x-2*h)+f(x-3*h))/(8*h**3)
    raise ValueError("unsupported derivative/scheme/order combination")


def richardson(approx, h: float, levels: int, base_order: int, error_type: str = "all") -> np.ndarray:
    """Richardson extrapolation table.

    approx(h) must return the base approximation with step h.
    error_type='all' eliminates consecutive powers; 'even' eliminates even powers.
    """
    R = np.zeros((levels, levels), dtype=float)
    for i in range(levels):
        R[i, 0] = approx(h / 2**i)
    for j in range(1, levels):
        for i in range(j, levels):
            q = base_order + 2*(j-1) if error_type == "even" else base_order + (j-1)
            R[i, j] = R[i, j-1] + (R[i, j-1] - R[i-1, j-1])/(2**q - 1)
    return R
