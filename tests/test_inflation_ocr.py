import pandas as pd
import pytest

from src.inflation_ocr.cpi_comparator import (
    compare_against_official_cpi,
    compute_personal_inflation,
)
from src.inflation_ocr.pipeline import run_inflation_pipeline
from src.inflation_ocr.receipt_parser import parse_receipt_text


def test_parse_receipt_text_extracts_items_and_prices():
    sample_receipt = """
    FRESH MART GROCERY
    2026-11-10
    Milk 1L          3.50
    Whole Wheat Bread 2.80
    Eggs 12ct        4.20
    SUBTOTAL        10.50
    TAX              0.84
    TOTAL           11.34
    """
    items = parse_receipt_text(sample_receipt)
    assert len(items) == 3
    assert items[0]["item"] == "Milk 1L"
    assert items[0]["price"] == pytest.approx(3.50)
    assert sum(x["price"] for x in items) == pytest.approx(10.50)


def test_compute_personal_inflation_and_cpi_comparison():
    baseline = pd.DataFrame(
        [
            {"item": "Milk 1L", "price": 3.00},
            {"item": "Eggs 12ct", "price": 4.00},
            {"item": "Bread", "price": 3.00},
        ]
    )
    current = pd.DataFrame(
        [
            {"item": "Milk 1L", "price": 3.60},
            {"item": "Eggs 12ct", "price": 4.40},
            {"item": "Bread", "price": 3.00},
        ]
    )
    summary = compute_personal_inflation(baseline, current)
    assert summary["personal_inflation_rate"] == pytest.approx(0.10)

    comp = compare_against_official_cpi(summary["personal_inflation_rate"], official_cpi_rate=0.032)
    assert comp["spread_pp"] == pytest.approx(6.8)
    assert comp["status"] == "Above Official CPI"


def test_run_inflation_pipeline_demo():
    res = run_inflation_pipeline(official_cpi_rate=0.032, seed=42)
    assert "personal_inflation_rate" in res["summary"]
    assert len(res["item_deltas"]) >= 3
