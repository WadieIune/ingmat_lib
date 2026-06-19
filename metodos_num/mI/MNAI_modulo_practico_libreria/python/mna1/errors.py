from __future__ import annotations

import math
from typing import List, Tuple


def absolute_relative_error(exact: float, approx: float) -> Tuple[float, float]:
    """Return absolute error and relative percent error."""
    ea = abs(exact - approx)
    er = math.nan if abs(exact) == 0 else 100.0 * ea / abs(exact)
    return ea, er


def taylor_exp(x: float, n: int) -> Tuple[float, List[float]]:
    """Approximate exp(x) with the Maclaurin polynomial of degree n."""
    total = 0.0
    previous = math.nan
    errors: List[float] = []
    for k in range(n + 1):
        total += x**k / math.factorial(k)
        if k == 0:
            errors.append(math.nan)
        else:
            errors.append(100.0 * abs(total - previous) / max(abs(total), float.fromhex('0x1p-1022')))
        previous = total
    return total, errors
