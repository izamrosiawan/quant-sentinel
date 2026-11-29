from typing import Any

import pandas as pd
import requests


def compute_personal_inflation(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute personal basket inflation rate across matched receipt items."""
    if baseline_df.empty or current_df.empty:
        return {
            "baseline_spend": 0.0,
            "current_spend": 0.0,
            "personal_inflation_rate": 0.0,
            "item_deltas": pd.DataFrame(columns=["item", "baseline_price", "current_price", "pct_change"]),
        }

    base_grp = baseline_df.groupby("item", as_index=False)["price"].mean().rename(columns={"price": "baseline_price"})
    curr_grp = current_df.groupby("item", as_index=False)["price"].mean().rename(columns={"price": "current_price"})

    merged = base_grp.merge(curr_grp, on="item", how="inner")
    if merged.empty:
        return {
            "baseline_spend": 0.0,
            "current_spend": 0.0,
            "personal_inflation_rate": 0.0,
            "item_deltas": pd.DataFrame(columns=["item", "baseline_price", "current_price", "pct_change"]),
        }

    merged["pct_change"] = (
        (merged["current_price"] - merged["baseline_price"]) / merged["baseline_price"]
    ).round(4)

    baseline_spend = float(merged["baseline_price"].sum())
    current_spend = float(merged["current_price"].sum())
    rate = (current_spend - baseline_spend) / baseline_spend if baseline_spend > 0 else 0.0

    return {
        "baseline_spend": round(baseline_spend, 2),
        "current_spend": round(current_spend, 2),
        "personal_inflation_rate": round(float(rate), 4),
        "item_deltas": merged.sort_values("pct_change", ascending=False).reset_index(drop=True),
    }


def compare_against_official_cpi(
    personal_rate: float,
    official_cpi_rate: float,
    tolerance_pp: float = 0.5,
) -> dict[str, Any]:
    """Compare personal inflation rate against official CPI in percentage points."""
    spread_pp = round((personal_rate - official_cpi_rate) * 100.0, 2)
    if spread_pp > tolerance_pp:
        status = "Above Official CPI"
    elif spread_pp < -tolerance_pp:
        status = "Below Official CPI"
    else:
        status = "Aligned with Official CPI"

    return {
        "personal_pct": round(personal_rate * 100.0, 2),
        "official_cpi_pct": round(official_cpi_rate * 100.0, 2),
        "spread_pp": spread_pp,
        "status": status,
    }


def fetch_bls_cpi(series_id: str = "CUUR0000SA0") -> list[dict[str, Any]]:
    """Fetch recent monthly CPI observations from the BLS Public Data API v1."""
    resp = requests.get(
        f"https://api.bls.gov/publicAPI/v1/timeseries/data/{series_id}",
        timeout=20,
    )
    resp.raise_for_status()
    series = resp.json().get("Results", {}).get("series", [])
    if not series:
        return []
    return series[0].get("data", [])
