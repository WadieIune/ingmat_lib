"""Structural interest-rate risk and liquidity metrics.

Educational functions for ALM examples:
- repricing gap by bucket,
- NII sensitivity to rate shocks,
- present value and EVE sensitivity,
- LCR and NSFR ratios.

All monetary units are arbitrary but must be consistent.
"""

from __future__ import annotations

from typing import Iterable, Optional
import numpy as np
import pandas as pd


_REQUIRED_GAP_COLUMNS = {"bucket", "assets", "liabilities", "tau"}


def repricing_gap(balance: pd.DataFrame) -> pd.DataFrame:
    """Calculate repricing gap and cumulative repricing gap.

    Expected columns: bucket, assets, liabilities, tau.
    Optional columns such as shock can be kept and reused by nii_sensitivity.
    """
    missing = _REQUIRED_GAP_COLUMNS - set(balance.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = balance.copy()
    out["gap"] = out["assets"].astype(float) - out["liabilities"].astype(float)
    out["gap_cumulative"] = out["gap"].cumsum()
    return out


def nii_sensitivity(
    gap_table: pd.DataFrame,
    shock: Optional[float] = None,
    shock_col: Optional[str] = None,
    gap_col: str = "gap",
    tau_col: str = "tau",
) -> float:
    """Approximate Delta NII = sum_i gap_i * shock_i * tau_i."""
    if gap_col not in gap_table or tau_col not in gap_table:
        raise ValueError("gap_table must contain gap and tau columns.")
    if shock_col is not None:
        if shock_col not in gap_table:
            raise ValueError(f"shock_col '{shock_col}' not found in gap_table.")
        shocks = gap_table[shock_col].astype(float)
    elif shock is not None:
        shocks = float(shock)
    else:
        raise ValueError("Provide either shock or shock_col.")
    delta_nii = gap_table[gap_col].astype(float) * shocks * gap_table[tau_col].astype(float)
    return float(delta_nii.sum())


def present_value_cashflows(cashflows: pd.DataFrame) -> float:
    """Present value of cashflows.

    Expected columns: time, cashflow, rate. Compounded annually:
    PV = sum cashflow/(1+rate)^time.
    """
    required = {"time", "cashflow", "rate"}
    missing = required - set(cashflows.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    t = cashflows["time"].astype(float).values
    cf = cashflows["cashflow"].astype(float).values
    r = cashflows["rate"].astype(float).values
    return float(np.sum(cf / np.power(1.0 + r, t)))


def eve_value(asset_cashflows: pd.DataFrame, liability_cashflows: pd.DataFrame) -> float:
    """Economic value of equity = PV assets - PV liabilities."""
    return present_value_cashflows(asset_cashflows) - present_value_cashflows(liability_cashflows)


def shock_cashflow_rates(cashflows: pd.DataFrame, shock: float | pd.Series | np.ndarray) -> pd.DataFrame:
    """Return a copy of cashflows with rate shocked by a scalar or vector."""
    out = cashflows.copy()
    out["rate"] = out["rate"].astype(float) + shock
    return out


def eve_sensitivity(
    asset_cashflows: pd.DataFrame,
    liability_cashflows: pd.DataFrame,
    shock: float,
) -> dict[str, float]:
    """EVE base, shocked EVE and Delta EVE under a parallel rate shock."""
    base = eve_value(asset_cashflows, liability_cashflows)
    asset_shocked = shock_cashflow_rates(asset_cashflows, shock)
    liability_shocked = shock_cashflow_rates(liability_cashflows, shock)
    shocked = eve_value(asset_shocked, liability_shocked)
    return {"EVE_base": base, "EVE_shocked": shocked, "Delta_EVE": shocked - base}


def lcr_ratio(
    hqla: float,
    cash_outflows: float,
    cash_inflows: float,
    inflow_cap: float = 0.75,
) -> dict[str, float | bool]:
    """Liquidity Coverage Ratio.

    Net outflows = outflows - min(inflows, inflow_cap*outflows).
    """
    if hqla < 0 or cash_outflows < 0 or cash_inflows < 0:
        raise ValueError("Inputs must be non-negative.")
    capped_inflows = min(cash_inflows, inflow_cap * cash_outflows)
    net_outflows = cash_outflows - capped_inflows
    ratio = float("inf") if net_outflows == 0 else hqla / net_outflows
    return {"HQLA": hqla, "net_outflows": net_outflows, "LCR": ratio, "meets_100pct": ratio >= 1.0}


def nsfr_ratio(
    available_stable_funding: float,
    required_stable_funding: float,
) -> dict[str, float | bool]:
    """Net Stable Funding Ratio."""
    if available_stable_funding < 0 or required_stable_funding < 0:
        raise ValueError("Inputs must be non-negative.")
    ratio = float("inf") if required_stable_funding == 0 else available_stable_funding / required_stable_funding
    return {
        "available_stable_funding": available_stable_funding,
        "required_stable_funding": required_stable_funding,
        "NSFR": ratio,
        "meets_100pct": ratio >= 1.0,
    }


def weighted_funding_cost(funding: pd.DataFrame) -> float:
    """Weighted average funding cost.

    Expected columns: amount, cost.
    """
    required = {"amount", "cost"}
    missing = required - set(funding.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    amounts = funding["amount"].astype(float)
    costs = funding["cost"].astype(float)
    total = amounts.sum()
    if total == 0:
        return float("nan")
    return float((amounts * costs).sum() / total)


def make_demo_balance() -> pd.DataFrame:
    """Demo balance for gap and NII examples."""
    return pd.DataFrame(
        {
            "bucket": ["1D", "1M", "3M", "12M", "2Y", "5Y", "10Y"],
            "assets": [80, 120, 150, 300, 250, 180, 90],
            "liabilities": [95, 100, 125, 285, 270, 195, 75],
            "tau": [1 / 365, 1 / 12, 0.25, 1.0, 2.0, 5.0, 10.0],
            "shock": [0.01] * 7,
        }
    )


def make_demo_cashflows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Demo asset/liability cashflows for EVE."""
    assets = pd.DataFrame(
        {
            "time": [0.5, 1, 2, 3, 5],
            "cashflow": [50, 70, 140, 160, 500],
            "rate": [0.025, 0.026, 0.028, 0.030, 0.032],
        }
    )
    liabilities = pd.DataFrame(
        {
            "time": [0.5, 1, 2, 3, 5],
            "cashflow": [40, 80, 130, 170, 430],
            "rate": [0.020, 0.022, 0.024, 0.026, 0.028],
        }
    )
    return assets, liabilities


if __name__ == "__main__":
    balance = make_demo_balance()
    gap = repricing_gap(balance)
    print(gap)
    print("Delta NII +100bp:", round(nii_sensitivity(gap, shock_col="shock"), 4))

    assets, liabilities = make_demo_cashflows()
    print(eve_sensitivity(assets, liabilities, shock=0.01))
    print(lcr_ratio(hqla=150, cash_outflows=220, cash_inflows=80))
    print(nsfr_ratio(available_stable_funding=900, required_stable_funding=820))
