from typing import Any

import numpy as np
import pandas as pd

from src.common.config import SEED
from src.inflation_ocr.cpi_comparator import (
    compare_against_official_cpi,
    compute_personal_inflation,
)


def generate_demo_receipts(seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate reproducible baseline and current grocery basket prices."""
    rng = np.random.default_rng(seed)
    items = [
        ("Milk 1L", 3.20, 1.12),
        ("Eggs 12ct", 3.80, 1.18),
        ("Chicken Breast 1kg", 7.50, 1.07),
        ("Rice 5kg", 8.00, 1.05),
        ("Coffee Beans 250g", 6.50, 1.15),
    ]
    base_rows = []
    curr_rows = []
    for name, base_px, drift in items:
        noise = float(rng.uniform(-0.02, 0.02))
        base_rows.append({"item": name, "price": round(base_px, 2)})
        curr_rows.append({"item": name, "price": round(base_px * (drift + noise), 2)})

    return pd.DataFrame(base_rows), pd.DataFrame(curr_rows)


def run_inflation_pipeline(
    baseline_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    official_cpi_rate: float = 0.032,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute personal basket inflation and compare against official CPI."""
    if baseline_df is None or current_df is None:
        base_df, curr_df = generate_demo_receipts(seed=seed)
    else:
        base_df, curr_df = baseline_df, current_df

    summary = compute_personal_inflation(base_df, curr_df)
    comparison = compare_against_official_cpi(summary["personal_inflation_rate"], official_cpi_rate)
    return {
        "summary": summary,
        "comparison": comparison,
        "item_deltas": summary["item_deltas"],
    }
