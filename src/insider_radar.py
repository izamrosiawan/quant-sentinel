from datetime import date, timedelta
from pathlib import Path
import sqlite3
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from src.config import DEFAULT_DB_PATH, SEC_USER_AGENT, SEED, SQL_DIR

CLUSTER_COLUMNS = [
    "ticker",
    "distinct_insiders",
    "tx_count",
    "total_shares",
    "total_value_usd",
    "window_start",
    "window_end",
    "insiders",
]


def _xml_text(parent: ET.Element | None, path: str, default: str = "") -> str:
    if parent is None:
        return default
    node = parent.find(path)
    if node is None or node.text is None:
        return default
    return node.text.strip()


def _to_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _resolve_role(owner_node: ET.Element | None) -> str:
    title = _xml_text(owner_node, "./reportingOwnerRelationship/officerTitle")
    if title:
        return title
    if _xml_text(owner_node, "./reportingOwnerRelationship/isDirector") in {"1", "true", "True"}:
        return "Director"
    if _xml_text(owner_node, "./reportingOwnerRelationship/isTenPercentOwner") in {"1", "true", "True"}:
        return "10% Owner"
    return "Insider"


def parse_form4_xml(xml_text: str, accession_number: str = "") -> list[dict[str, Any]]:
    """Parse SEC Form 4 XML into flat non-derivative transaction records."""
    root = ET.fromstring(xml_text)
    issuer = root.find("issuer")
    cik = _xml_text(issuer, "issuerCik").zfill(10)
    ticker = _xml_text(issuer, "issuerTradingSymbol").upper()

    owner = root.find("reportingOwner")
    insider_name = _xml_text(owner, "./reportingOwnerId/rptOwnerName")
    role = _resolve_role(owner)

    records: list[dict[str, Any]] = []
    for tx in root.findall("./nonDerivativeTable/nonDerivativeTransaction"):
        tx_date = _xml_text(tx, "./transactionDate/value")
        tx_code = _xml_text(tx, "./transactionCoding/transactionCode").upper()
        shares = _to_float(_xml_text(tx, "./transactionAmounts/transactionShares/value"))
        price = _to_float(_xml_text(tx, "./transactionAmounts/transactionPricePerShare/value"))

        if not tx_date or not tx_code:
            continue

        records.append(
            {
                "accession_number": accession_number,
                "cik": cik,
                "ticker": ticker,
                "insider_name": insider_name,
                "role": role,
                "transaction_date": tx_date,
                "transaction_code": tx_code,
                "shares": shares,
                "price_per_share": price,
                "total_value_usd": round(shares * price, 2),
            }
        )

    return records


def load_ticker_cik_map(user_agent: str = SEC_USER_AGENT) -> dict[str, str]:
    """Fetch official SEC ticker-to-CIK mapping (10-digit zero-padded)."""
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers={"User-Agent": user_agent},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    return {
        item["ticker"].upper(): str(item["cik_str"]).zfill(10)
        for item in payload.values()
        if item.get("ticker") and item.get("cik_str") is not None
    }


def fetch_recent_form4_transactions(
    cik: str,
    limit: int = 15,
    user_agent: str = SEC_USER_AGENT,
    sleep_seconds: float = 0.15,
) -> list[dict[str, Any]]:
    """Fetch and parse recent Form 4 XML filings for a given 10-digit CIK."""
    padded_cik = str(cik).zfill(10)
    headers = {"User-Agent": user_agent}
    sub_resp = requests.get(f"https://data.sec.gov/submissions/CIK{padded_cik}.json", headers=headers, timeout=20)
    sub_resp.raise_for_status()
    recent = sub_resp.json().get("filings", {}).get("recent", {})

    cik_int = str(int(padded_cik))
    results: list[dict[str, Any]] = []
    fetched = 0

    for form, acc, doc in zip(
        recent.get("form", []),
        recent.get("accessionNumber", []),
        recent.get("primaryDocument", []),
    ):
        if form != "4" or not doc:
            continue
        raw_doc = doc.split("/")[-1]
        if not raw_doc.lower().endswith(".xml"):
            continue

        xml_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc.replace('-', '')}/{raw_doc}"
        time.sleep(sleep_seconds)
        xml_resp = requests.get(xml_url, headers=headers, timeout=20)
        if xml_resp.status_code != 200:
            continue
        try:
            results.extend(parse_form4_xml(xml_resp.text, accession_number=acc))
        except ET.ParseError:
            continue

        fetched += 1
        if fetched >= limit:
            break

    return results


def filter_open_market_buys(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only open-market purchases (Form 4 code P) with positive shares and value."""
    if df.empty:
        return df.copy()

    mask = (
        df["transaction_code"].astype(str).str.upper().eq("P")
        & (pd.to_numeric(df["shares"], errors="coerce").fillna(0) > 0)
        & (pd.to_numeric(df["total_value_usd"], errors="coerce").fillna(0) > 0)
    )
    return df.loc[mask].copy()


def detect_cluster_buys(
    df: pd.DataFrame,
    min_insiders: int = 3,
    window_days: int = 14,
) -> pd.DataFrame:
    """Identify ticker windows where distinct insiders buy concurrently."""
    buys = filter_open_market_buys(df)
    if buys.empty:
        return pd.DataFrame(columns=CLUSTER_COLUMNS)

    buys["tx_dt"] = pd.to_datetime(buys["transaction_date"], errors="coerce")
    buys = buys.dropna(subset=["tx_dt"]).sort_values(["ticker", "tx_dt"])
    if buys.empty:
        return pd.DataFrame(columns=CLUSTER_COLUMNS)

    delta = pd.Timedelta(days=window_days)
    clusters: list[dict[str, Any]] = []

    for ticker, grp in buys.groupby("ticker", sort=True):
        grp = grp.reset_index(drop=True)
        active_until: pd.Timestamp | None = None

        for start_dt in grp["tx_dt"].to_numpy():
            end_limit = pd.Timestamp(start_dt) + delta
            window_slice = grp[(grp["tx_dt"] >= start_dt) & (grp["tx_dt"] <= end_limit)]
            distinct_names = sorted(window_slice["insider_name"].dropna().unique().tolist())

            if len(distinct_names) < min_insiders:
                continue

            win_start = window_slice["tx_dt"].min()
            win_end = window_slice["tx_dt"].max()
            if active_until is not None and win_start <= active_until:
                continue

            clusters.append(
                {
                    "ticker": ticker,
                    "distinct_insiders": len(distinct_names),
                    "tx_count": int(len(window_slice)),
                    "total_shares": float(window_slice["shares"].sum()),
                    "total_value_usd": float(window_slice["total_value_usd"].sum()),
                    "window_start": win_start.strftime("%Y-%m-%d"),
                    "window_end": win_end.strftime("%Y-%m-%d"),
                    "insiders": ", ".join(distinct_names),
                }
            )
            active_until = win_end

    if not clusters:
        return pd.DataFrame(columns=CLUSTER_COLUMNS)

    return pd.DataFrame(clusters).sort_values(
        ["distinct_insiders", "total_value_usd"],
        ascending=[False, False],
    ).reset_index(drop=True)


class InsiderStore:
    """SQLite persistence layer for Form 4 transactions and cluster queries."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)

    def init_schema(self) -> None:
        schema_sql = (SQL_DIR / "insider_radar.sql").read_text(encoding="utf-8")
        self.conn.executescript(schema_sql)
        self.conn.commit()

    def upsert_transactions(self, records: list[dict[str, Any]]) -> int:
        if not records:
            return 0

        before = self.conn.total_changes
        rows = [
            (
                r.get("accession_number", ""),
                r.get("cik", ""),
                r.get("ticker", ""),
                r.get("insider_name", ""),
                r.get("role", "Insider"),
                r.get("transaction_date", ""),
                r.get("transaction_code", ""),
                float(r.get("shares", 0.0)),
                float(r.get("price_per_share", 0.0)),
                float(r.get("total_value_usd", 0.0)),
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT OR IGNORE INTO insider_transactions (
                accession_number, cik, ticker, insider_name, role,
                transaction_date, transaction_code, shares, price_per_share, total_value_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def load_transactions(self, ticker: str | None = None) -> pd.DataFrame:
        query = """
            SELECT accession_number, cik, ticker, insider_name, role,
                   transaction_date, transaction_code, shares, price_per_share, total_value_usd
            FROM insider_transactions
        """
        params: tuple[Any, ...] = ()
        if ticker:
            query += " WHERE ticker = ?"
            params = (ticker.upper(),)
        query += " ORDER BY transaction_date DESC"
        return pd.read_sql_query(query, self.conn, params=params)

    def query_cluster_candidates(self, min_insiders: int = 3, window_days: int = 14) -> pd.DataFrame:
        sql_prefiltered = pd.read_sql_query(
            """
            SELECT ticker
            FROM insider_transactions
            WHERE transaction_code = 'P' AND shares > 0 AND total_value_usd > 0
            GROUP BY ticker
            HAVING COUNT(DISTINCT insider_name) >= ?
            """,
            self.conn,
            params=(min_insiders,),
        )
        if sql_prefiltered.empty:
            return detect_cluster_buys(pd.DataFrame(), min_insiders=min_insiders, window_days=window_days)

        tickers = sql_prefiltered["ticker"].tolist()
        placeholders = ",".join("?" for _ in tickers)
        tx_df = pd.read_sql_query(
            f"""
            SELECT accession_number, cik, ticker, insider_name, role,
                   transaction_date, transaction_code, shares, price_per_share, total_value_usd
            FROM insider_transactions
            WHERE ticker IN ({placeholders}) AND transaction_code = 'P'
            ORDER BY transaction_date ASC
            """,
            self.conn,
            params=tickers,
        )
        return detect_cluster_buys(tx_df, min_insiders=min_insiders, window_days=window_days)

    def close(self) -> None:
        self.conn.close()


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
        clusters = store.query_cluster_candidates(min_insiders=min_insiders, window_days=window_days)
        return inserted, clusters
    finally:
        store.close()
