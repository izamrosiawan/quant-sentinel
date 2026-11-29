from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import DEFAULT_DB_PATH, SEED
from src.insider_radar.edgar_client import fetch_recent_form4_transactions, load_ticker_cik_map
from src.insider_radar.store import InsiderStore


def generate_demo_filings(seed: int = SEED) -> list[dict[str, Any]]:
    """Generate reproducible Form 4 sample transactions for offline verification."""
    rng = np.random.default_rng(seed)
    base_date = date(2026, 11, 1)

    scenarios = [
        ("NVDA", "0001045810", [("Jensen Huang", "CEO", 0, 140.0), ("Colette Kress", "CFO", 3, 142.5), ("Mark Stevens", "Director", 6, 144.0)]),
        ("CRWD", "0001535527", [("George Kurtz", "CEO", 1, 310.0), ("Burt Podbere", "CFO", 4, 312.0), ("Roxanne Austin", "Director", 8, 315.0), ("Sameer Gandhi", "Director", 10, 318.0)]),
        ("AAPL", "0000320193", [("Timothy Cook", "CEO", 2, 222.0), ("Luca Maestri", "Advisor", 25, 224.0)]),
    ]

    records: list[dict[str, Any]] = []
    idx = 1
    for ticker, cik, buyers in scenarios:
        for name, role, offset, base_px in buyers:
            shares = float(int(rng.integers(500, 4500)))
            price = round(base_px + float(rng.uniform(-1.5, 1.5)), 2)
            records.append(
                {
                    "accession_number": f"0000000-26-{idx:06d}",
                    "cik": cik,
                    "ticker": ticker,
                    "insider_name": name,
                    "role": role,
                    "transaction_date": (base_date + timedelta(days=offset)).isoformat(),
                    "transaction_code": "P",
                    "shares": shares,
                    "price_per_share": price,
                    "total_value_usd": round(shares * price, 2),
                }
            )
            idx += 1

    return records


def run_insider_radar(
    tickers: list[str] | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
    min_insiders: int = 3,
    window_days: int = 14,
    demo: bool = False,
) -> tuple[int, pd.DataFrame]:
    """Ingest Form 4 filings into SQLite and return detected cluster-buy alerts."""
    store = InsiderStore(db_path)
    store.init_schema()
    try:
        if demo:
            records = generate_demo_filings(SEED)
        else:
            ticker_map = load_ticker_cik_map()
            records = []
            for t in tickers or ["NVDA", "AAPL", "MSFT"]:
                cik = ticker_map.get(t.upper())
                if cik:
                    records.extend(fetch_recent_form4_transactions(cik, limit=12))

        inserted = store.upsert_transactions(records)
        clusters = store.query_cluster_candidates(
            min_insiders=min_insiders,
            window_days=window_days,
        )
        return inserted, clusters
    finally:
        store.close()
