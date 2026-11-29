from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import SEED

SKIP_KEYWORDS = {
    "subtotal", "sub total", "tax", "ppn", "total",
    "change", "tunai", "kembali", "cash", "discount",
}
LINE_PRICE_RE = re.compile(r"^(.+?)\s+([0-9][0-9.,]*)\s*$")


def parse_receipt_text(ocr_text: str) -> list[dict[str, Any]]:
    """Parse line-item names and prices from OCR receipt text."""
    items: list[dict[str, Any]] = []
    for raw_line in ocr_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = LINE_PRICE_RE.match(line)
        if not match:
            continue

        item_name = match.group(1).strip()
        if any(k in item_name.lower() for k in SKIP_KEYWORDS):
            continue
        if re.fullmatch(r"[\d\-/:.]+", item_name):
            continue

        try:
            price = float(match.group(2).replace(",", ""))
        except ValueError:
            continue

        if price > 0:
            items.append({"item": item_name, "price": round(price, 2)})
    return items


def extract_text_from_image(image_path: str | Path) -> str:
    """Extract raw text from a receipt image using pytesseract when installed."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract and Pillow are required for image OCR; paste receipt text directly as fallback."
        ) from exc

    return pytesseract.image_to_string(Image.open(image_path))


def compute_personal_inflation(baseline_df: pd.DataFrame, current_df: pd.DataFrame) -> dict[str, Any]:
    """Compute personal basket inflation rate across matched receipt items."""
    empty_deltas = pd.DataFrame(columns=["item", "baseline_price", "current_price", "pct_change"])
    if baseline_df.empty or current_df.empty:
        return {"baseline_spend": 0.0, "current_spend": 0.0, "personal_inflation_rate": 0.0, "item_deltas": empty_deltas}

    base_grp = baseline_df.groupby("item", as_index=False)["price"].mean().rename(columns={"price": "baseline_price"})
    curr_grp = current_df.groupby("item", as_index=False)["price"].mean().rename(columns={"price": "current_price"})
    merged = base_grp.merge(curr_grp, on="item", how="inner")
    if merged.empty:
        return {"baseline_spend": 0.0, "current_spend": 0.0, "personal_inflation_rate": 0.0, "item_deltas": empty_deltas}

    merged["pct_change"] = ((merged["current_price"] - merged["baseline_price"]) / merged["baseline_price"]).round(4)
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
    status = (
        "Above Official CPI" if spread_pp > tolerance_pp
        else "Below Official CPI" if spread_pp < -tolerance_pp
        else "Aligned with Official CPI"
    )
    return {
        "personal_pct": round(personal_rate * 100.0, 2),
        "official_cpi_pct": round(official_cpi_rate * 100.0, 2),
        "spread_pp": spread_pp,
        "status": status,
    }


def fetch_bls_cpi(series_id: str = "CUUR0000SA0") -> list[dict[str, Any]]:
    """Fetch recent monthly CPI observations from the BLS Public Data API v1."""
    resp = requests.get(f"https://api.bls.gov/publicAPI/v1/timeseries/data/{series_id}", timeout=20)
    resp.raise_for_status()
    series = resp.json().get("Results", {}).get("series", [])
    return series[0].get("data", []) if series else []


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
    base_rows, curr_rows = [], []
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
    return {"summary": summary, "comparison": comparison, "item_deltas": summary["item_deltas"]}
