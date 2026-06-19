"""Run all examples for the risk module."""

from __future__ import annotations

import pandas as pd

from risk_options import (
    example_option_book,
    portfolio_value,
    portfolio_greeks,
    taylor_pnl,
    full_revaluation_pnl,
    option_var_delta_normal,
    option_var_delta_gamma_mc,
    guaranteed_note_participation,
    bs_price,
)
from var_models import (
    make_demo_prices,
    log_returns,
    portfolio_pnl_from_returns,
    historical_var,
    weighted_historical_var,
    expected_shortfall,
    parametric_var_cov,
    monte_carlo_var,
    rolling_historical_var,
    backtest_var,
)
from structural_liquidity_risk import (
    make_demo_balance,
    repricing_gap,
    nii_sensitivity,
    make_demo_cashflows,
    eve_sensitivity,
    lcr_ratio,
    nsfr_ratio,
)


def run_options_example() -> None:
    print("\n=== 1. Option book ===")
    book = example_option_book()
    greeks = portfolio_greeks(book)
    print("Portfolio value:", round(portfolio_value(book), 4))
    print("Greeks:")
    for k, v in greeks.items():
        print(f"  {k:22s}: {v:,.6f}")
    print("Taylor P&L:", round(taylor_pnl(greeks, dS=1.5, dvol=0.02, dt=1 / 365, dr=0.0001), 4))
    print("Full revaluation P&L:", round(full_revaluation_pnl(book, spot_return=0.015, dvol=0.02, dt=1 / 365, dr=0.0001), 4))
    print("Delta-normal VaR:", round(option_var_delta_normal(book), 4))
    print("Delta-gamma MC VaR:", option_var_delta_gamma_mc(book, n_sims=25_000, seed=11))

    call_price = bs_price(S=8000, K=8000, T=3.0, r=0.01, sigma=0.30, q=0.03, option_type="call")
    note = guaranteed_note_participation(
        capital=1_000_000,
        spot=8000,
        option_price=call_price,
        fixed_rate=0.03,
        term_years=3,
        guarantee=1.0,
        fee_rate=0.01,
    )
    print("Guaranteed note example:", {k: round(v, 4) for k, v in note.items()})


def run_var_example() -> None:
    print("\n=== 2. VaR methodologies ===")
    prices = make_demo_prices(n_days=800, seed=123)
    returns = log_returns(prices)
    weights = pd.Series({"EQ": 0.5, "FX": 0.3, "COM": 0.2})
    pnl = portfolio_pnl_from_returns(returns, weights, portfolio_value=1_000_000)
    print("Historical VaR:", round(historical_var(pnl), 2))
    print("Weighted Historical VaR:", round(weighted_historical_var(pnl, lambda_decay=0.97), 2))
    print("Expected Shortfall:", round(expected_shortfall(pnl), 2))
    print("Parametric VaR:", round(parametric_var_cov(returns, weights, portfolio_value=1_000_000), 2))
    print("Monte Carlo normal:", monte_carlo_var(returns, weights, portfolio_value=1_000_000, n_sims=25_000, seed=11))
    print("Monte Carlo Student:", monte_carlo_var(returns, weights, portfolio_value=1_000_000, n_sims=25_000, seed=11, distribution="student", t_df=5))

    rolling_var = rolling_historical_var(pnl, window=250)
    _, summary = backtest_var(pnl.reindex(rolling_var.index), rolling_var, confidence=0.99, shift_var=True)
    print("Backtest summary:", summary)


def run_alm_example() -> None:
    print("\n=== 3. Structural and liquidity risk ===")
    balance = make_demo_balance()
    gap = repricing_gap(balance)
    print(gap)
    print("Delta NII +100bp:", round(nii_sensitivity(gap, shock_col="shock"), 4))
    assets, liabilities = make_demo_cashflows()
    print("EVE sensitivity +100bp:", eve_sensitivity(assets, liabilities, shock=0.01))
    print("LCR:", lcr_ratio(hqla=150, cash_outflows=220, cash_inflows=80))
    print("NSFR:", nsfr_ratio(available_stable_funding=900, required_stable_funding=820))


if __name__ == "__main__":
    run_options_example()
    run_var_example()
    run_alm_example()
