from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class KupiecResult:
    exceptions: int
    observations: int
    expected_exception_probability: float
    lr_stat: float
    p_value: float
    reject: bool


def count_exceptions(pnl: ArrayLike, var: ArrayLike | float) -> int:
    """Cuenta excepciones cuando P&L < -VaR."""
    pnl_arr = np.asarray(pnl, dtype=float).reshape(-1)
    var_arr = np.asarray(var, dtype=float)
    return int(np.sum(pnl_arr < -var_arr))


def kupiec_pof(pnl: ArrayLike, var: ArrayLike | float, alpha: float = 0.99, test_confidence: float = 0.95) -> KupiecResult:
    """Test de Kupiec de proporcion de fallos."""
    pnl_arr = np.asarray(pnl, dtype=float).reshape(-1)
    n = pnl_arr.size
    x = count_exceptions(pnl_arr, var)
    p = 1.0 - alpha
    phat = x / n if n else 0.0
    if x == 0 or x == n:
        log_l_uncond = (n - x) * math.log(max(1.0 - phat, 1e-300)) + x * math.log(max(phat, 1e-300))
    else:
        log_l_uncond = (n - x) * math.log(1.0 - phat) + x * math.log(phat)
    log_l_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
    lr = -2.0 * (log_l_null - log_l_uncond)
    p_value = 1.0 - stats.chi2.cdf(lr, df=1)
    reject = p_value < (1.0 - test_confidence)
    return KupiecResult(x, n, p, float(lr), float(p_value), bool(reject))


def basel_traffic_light(exceptions: int, observations: int = 250, alpha: float = 0.99) -> str:
    """Semaforo tipo Basilea para backtesting de VaR.

    Para el caso estandar 250 observaciones y VaR 99%: verde <=4, amarillo 5-9, rojo >=10.
    Para otros casos se usan cortes binomiales aproximados al 95% y 99.99%.
    """
    if observations == 250 and abs(alpha - 0.99) < 1e-12:
        if exceptions <= 4:
            return "green"
        if exceptions <= 9:
            return "yellow"
        return "red"
    p = 1.0 - alpha
    green_cut = int(stats.binom.ppf(0.95, observations, p))
    yellow_cut = int(stats.binom.ppf(0.9999, observations, p))
    if exceptions <= green_cut:
        return "green"
    if exceptions <= yellow_cut:
        return "yellow"
    return "red"


def christoffersen_independence(exceptions: ArrayLike) -> tuple[float, float]:
    """Test de independencia de excepciones de Christoffersen.

    `exceptions` debe ser una serie booleana/0-1.
    """
    e = np.asarray(exceptions, dtype=int).reshape(-1)
    if e.size < 2:
        raise ValueError("Se necesitan al menos dos observaciones.")
    n00 = int(np.sum((e[:-1] == 0) & (e[1:] == 0)))
    n01 = int(np.sum((e[:-1] == 0) & (e[1:] == 1)))
    n10 = int(np.sum((e[:-1] == 1) & (e[1:] == 0)))
    n11 = int(np.sum((e[:-1] == 1) & (e[1:] == 1)))
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)

    def term(n, p):
        if n == 0:
            return 0.0
        return n * math.log(max(p, 1e-300))

    ll_null = term(n00 + n10, 1 - pi) + term(n01 + n11, pi)
    ll_alt = term(n00, 1 - pi01) + term(n01, pi01) + term(n10, 1 - pi11) + term(n11, pi11)
    lr = -2.0 * (ll_null - ll_alt)
    p_value = 1.0 - stats.chi2.cdf(lr, df=1)
    return float(lr), float(p_value)
