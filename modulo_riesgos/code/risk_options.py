"""Risk tools for vanilla option books.

This module contains a compact, classroom-oriented implementation of:
- generalized/equity Black-Scholes pricing,
- first and selected higher-order Greeks,
- P&L decomposition by Taylor expansion,
- delta-normal and delta-gamma VaR examples,
- simple structured note participation calculations.

Conventions
-----------
- T is expressed in years.
- sigma is annual volatility in decimal form, e.g. 0.20 for 20%.
- q is continuous dividend yield. For FX, q can be interpreted as foreign rate.
- vega is per 1.00 volatility move; multiply by 0.01 for one vol point.
- theta is per year; theta_per_day is also returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional
import math

import numpy as np
from scipy.stats import norm


_EPS = 1e-12


@dataclass(frozen=True)
class VanillaOption:
    """European vanilla option position."""

    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float = 0.0
    option_type: str = "call"
    quantity: float = 1.0
    multiplier: float = 1.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.S <= 0 or self.K <= 0:
            raise ValueError("S and K must be positive.")
        if self.T < 0:
            raise ValueError("T cannot be negative.")
        if self.sigma < 0:
            raise ValueError("sigma cannot be negative.")
        if self.option_type.lower() not in {"call", "put"}:
            raise ValueError("option_type must be 'call' or 'put'.")

    @property
    def scale(self) -> float:
        return self.quantity * self.multiplier


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> tuple[float, float]:
    """Black-Scholes d1, d2 for equity with continuous dividend yield q."""
    T_ = max(T, _EPS)
    sigma_ = max(sigma, _EPS)
    vol_sqrt_t = sigma_ * math.sqrt(T_)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma_ * sigma_) * T_) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2


def bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> float:
    """European Black-Scholes price with continuous dividend yield."""
    option_type = option_type.lower()
    if T <= 0:
        return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    if option_type == "call":
        return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
    if option_type == "put":
        return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)
    raise ValueError("option_type must be 'call' or 'put'.")


def bs_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> Dict[str, float]:
    """Return price and Greeks for one option contract before quantity scaling."""
    option_type = option_type.lower()
    price = bs_price(S, K, T, r, sigma, q, option_type)

    if T <= 0 or sigma <= 0:
        # At expiry or zero vol, Greeks are not smooth. Return finite practical values.
        if option_type == "call":
            delta = 1.0 if S > K else 0.0
        else:
            delta = -1.0 if S < K else 0.0
        return {
            "price": price,
            "delta": delta,
            "gamma": 0.0,
            "vega": 0.0,
            "vega_per_vol_point": 0.0,
            "theta": 0.0,
            "theta_per_day": 0.0,
            "rho": 0.0,
            "vanna": 0.0,
            "vomma": 0.0,
            "speed": 0.0,
            "elasticity": delta * S / price if abs(price) > _EPS else float("nan"),
        }

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    pdf_d1 = norm.pdf(d1)
    df_r = math.exp(-r * T)
    df_q = math.exp(-q * T)
    sqrt_t = math.sqrt(T)

    gamma = df_q * pdf_d1 / (S * sigma * sqrt_t)
    vega = S * df_q * pdf_d1 * sqrt_t

    if option_type == "call":
        delta = df_q * norm.cdf(d1)
        theta = (
            -S * df_q * pdf_d1 * sigma / (2.0 * sqrt_t)
            - r * K * df_r * norm.cdf(d2)
            + q * S * df_q * norm.cdf(d1)
        )
        rho = K * T * df_r * norm.cdf(d2)
    else:
        delta = df_q * (norm.cdf(d1) - 1.0)
        theta = (
            -S * df_q * pdf_d1 * sigma / (2.0 * sqrt_t)
            + r * K * df_r * norm.cdf(-d2)
            - q * S * df_q * norm.cdf(-d1)
        )
        rho = -K * T * df_r * norm.cdf(-d2)

    vanna = -df_q * pdf_d1 * d2 / max(sigma, _EPS)
    vomma = vega * d1 * d2 / max(sigma, _EPS)
    speed = -gamma / S * (d1 / (sigma * sqrt_t) + 1.0)
    elasticity = delta * S / price if abs(price) > _EPS else float("nan")

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "vega_per_vol_point": vega * 0.01,
        "theta": theta,
        "theta_per_day": theta / 365.0,
        "rho": rho,
        "vanna": vanna,
        "vomma": vomma,
        "speed": speed,
        "elasticity": elasticity,
    }


def option_value(option: VanillaOption) -> float:
    """Scaled market value of an option position."""
    return option.scale * bs_price(
        option.S, option.K, option.T, option.r, option.sigma, option.q, option.option_type
    )


def option_greeks(option: VanillaOption) -> Dict[str, float]:
    """Scaled Greeks of an option position."""
    raw = bs_greeks(option.S, option.K, option.T, option.r, option.sigma, option.q, option.option_type)
    return {k: v * option.scale for k, v in raw.items() if k != "elasticity"} | {"elasticity": raw["elasticity"]}


def portfolio_value(book: Iterable[VanillaOption]) -> float:
    """Market value of an option book."""
    return float(sum(option_value(opt) for opt in book))


def portfolio_greeks(book: Iterable[VanillaOption]) -> Dict[str, float]:
    """Aggregate price and Greeks across a book."""
    keys = [
        "price",
        "delta",
        "gamma",
        "vega",
        "vega_per_vol_point",
        "theta",
        "theta_per_day",
        "rho",
        "vanna",
        "vomma",
        "speed",
    ]
    total = {k: 0.0 for k in keys}
    for opt in book:
        g = option_greeks(opt)
        for k in keys:
            total[k] += g[k]
    return total


def taylor_pnl(
    greeks: Dict[str, float],
    dS: float,
    dvol: float = 0.0,
    dt: float = 0.0,
    dr: float = 0.0,
    include_cross_terms: bool = True,
) -> float:
    """Taylor P&L from aggregated Greeks.

    Parameters
    ----------
    dS:
        Absolute spot change.
    dvol:
        Absolute volatility change, e.g. 0.01 for 1 vol point.
    dt:
        Time elapsed in years, e.g. 1/365.
    dr:
        Absolute rate change, e.g. 0.0001 for 1 basis point.
    include_cross_terms:
        If True, add vanna*dS*dvol + 0.5*vomma*dvol^2.
    """
    pnl = (
        greeks.get("delta", 0.0) * dS
        + 0.5 * greeks.get("gamma", 0.0) * dS * dS
        + greeks.get("vega", 0.0) * dvol
        + greeks.get("theta", 0.0) * dt
        + greeks.get("rho", 0.0) * dr
    )
    if include_cross_terms:
        pnl += greeks.get("vanna", 0.0) * dS * dvol
        pnl += 0.5 * greeks.get("vomma", 0.0) * dvol * dvol
    return float(pnl)


def full_revaluation_pnl(
    book: Iterable[VanillaOption],
    spot_return: float = 0.0,
    dvol: float = 0.0,
    dt: float = 0.0,
    dr: float = 0.0,
) -> float:
    """Full revaluation P&L under a common spot return and common vol/rate shift."""
    pnl = 0.0
    for opt in book:
        old_value = option_value(opt)
        shocked = VanillaOption(
            S=opt.S * (1.0 + spot_return),
            K=opt.K,
            T=max(opt.T - dt, 0.0),
            r=opt.r + dr,
            sigma=max(opt.sigma + dvol, _EPS),
            q=opt.q,
            option_type=opt.option_type,
            quantity=opt.quantity,
            multiplier=opt.multiplier,
            name=opt.name,
        )
        pnl += option_value(shocked) - old_value
    return float(pnl)


def _single_option_taylor_pnl(opt: VanillaOption, spot_return: float, dvol: float, dt: float, dr: float) -> float:
    g = option_greeks(opt)
    dS = opt.S * spot_return
    return taylor_pnl(g, dS=dS, dvol=dvol, dt=dt, dr=dr, include_cross_terms=True)


def option_var_delta_normal(
    book: Iterable[VanillaOption],
    confidence: float = 0.99,
    horizon_days: float = 1.0,
    spot_return_vol: float = 0.0126,
    spot_return_mu: float = 0.0,
) -> float:
    """Delta-normal VaR for a one-underlying option book.

    spot_return_vol is the one-day volatility of the underlying return.
    """
    book_list = list(book)
    delta_cash = sum(option_greeks(opt)["delta"] * opt.S for opt in book_list)
    h = horizon_days
    pnl_mu = delta_cash * spot_return_mu * h
    pnl_sigma = abs(delta_cash) * spot_return_vol * math.sqrt(h)
    left_quantile = pnl_mu + norm.ppf(1.0 - confidence) * pnl_sigma
    return float(max(0.0, -left_quantile))


def option_var_delta_gamma_mc(
    book: Iterable[VanillaOption],
    confidence: float = 0.99,
    horizon_days: float = 1.0,
    spot_return_vol: float = 0.0126,
    spot_return_mu: float = 0.0,
    vol_shift_std: float = 0.0,
    corr_spot_vol: float = 0.0,
    n_sims: int = 100_000,
    seed: Optional[int] = 1234,
    method: str = "taylor",
) -> Dict[str, float]:
    """Delta-gamma or full-revaluation VaR by Monte Carlo scenarios.

    method='taylor' uses Greeks per option. method='full' revalues each option.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    if n_sims < 100:
        raise ValueError("n_sims should be at least 100.")
    method = method.lower()
    if method not in {"taylor", "full"}:
        raise ValueError("method must be 'taylor' or 'full'.")

    rng = np.random.default_rng(seed)
    h = horizon_days
    if vol_shift_std > 0:
        cov = np.array(
            [
                [spot_return_vol**2 * h, corr_spot_vol * spot_return_vol * math.sqrt(h) * vol_shift_std * math.sqrt(h)],
                [corr_spot_vol * spot_return_vol * math.sqrt(h) * vol_shift_std * math.sqrt(h), vol_shift_std**2 * h],
            ]
        )
        sims = rng.multivariate_normal(mean=[spot_return_mu * h, 0.0], cov=cov, size=n_sims)
        spot_returns = sims[:, 0]
        dvols = sims[:, 1]
    else:
        spot_returns = rng.normal(spot_return_mu * h, spot_return_vol * math.sqrt(h), size=n_sims)
        dvols = np.zeros(n_sims)

    book_list = list(book)
    dt = horizon_days / 365.0
    pnl = np.empty(n_sims)
    for i, (ret, dvol) in enumerate(zip(spot_returns, dvols)):
        if method == "taylor":
            pnl[i] = sum(_single_option_taylor_pnl(opt, ret, dvol, dt, 0.0) for opt in book_list)
        else:
            pnl[i] = full_revaluation_pnl(book_list, spot_return=ret, dvol=dvol, dt=dt, dr=0.0)

    losses = -pnl
    var = float(np.quantile(losses, confidence))
    es = float(losses[losses >= var].mean())
    return {"VaR": var, "ES": es, "mean_pnl": float(pnl.mean()), "std_pnl": float(pnl.std(ddof=1))}


def guaranteed_note_participation(
    capital: float,
    spot: float,
    option_price: float,
    fixed_rate: float,
    term_years: float,
    guarantee: float = 1.0,
    fee_rate: float = 0.01,
) -> Dict[str, float]:
    """Participation of a guaranteed note funded by a zero-coupon bond plus call.

    The fixed income leg is approximated with annual compounding.
    """
    pv_guarantee = guarantee * capital / ((1.0 + fixed_rate) ** term_years)
    fees = fee_rate * capital
    available_for_options = capital - pv_guarantee - fees
    number_options = capital / spot
    total_option_cost = number_options * option_price
    participation = available_for_options / total_option_cost if total_option_cost > 0 else float("nan")
    return {
        "pv_guarantee": float(pv_guarantee),
        "fees": float(fees),
        "available_for_options": float(available_for_options),
        "number_options": float(number_options),
        "total_option_cost": float(total_option_cost),
        "participation": float(participation),
    }


def example_option_book() -> List[VanillaOption]:
    """Small book used in examples and tests."""
    return [
        VanillaOption(S=100, K=100, T=30 / 365, r=0.02, sigma=0.20, q=0.0, option_type="call", quantity=50),
        VanillaOption(S=100, K=95, T=60 / 365, r=0.02, sigma=0.22, q=0.0, option_type="put", quantity=-30),
    ]


if __name__ == "__main__":
    book = example_option_book()
    print("Portfolio value:", round(portfolio_value(book), 4))
    print("Portfolio Greeks:")
    for key, value in portfolio_greeks(book).items():
        print(f"  {key:20s} {value:,.6f}")
    g = portfolio_greeks(book)
    print("Taylor P&L:", round(taylor_pnl(g, dS=1.5, dvol=0.02, dt=1 / 365, dr=0.0001), 4))
    print("Full revaluation P&L:", round(full_revaluation_pnl(book, spot_return=0.015, dvol=0.02, dt=1 / 365, dr=0.0001), 4))
    print("Delta-normal VaR:", round(option_var_delta_normal(book), 4))
    print("Delta-gamma MC VaR:", option_var_delta_gamma_mc(book, n_sims=20_000, seed=7))
