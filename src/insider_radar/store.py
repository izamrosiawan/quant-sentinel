import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.config import DEFAULT_DB_PATH, SQL_DIR
from src.insider_radar.detector import detect_cluster_buys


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
                accession_number,
                cik,
                ticker,
                insider_name,
                role,
                transaction_date,
                transaction_code,
                shares,
                price_per_share,
                total_value_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def load_transactions(self, ticker: str | None = None) -> pd.DataFrame:
        query = """
            SELECT
                accession_number,
                cik,
                ticker,
                insider_name,
                role,
                transaction_date,
                transaction_code,
                shares,
                price_per_share,
                total_value_usd
            FROM insider_transactions
        """
        params: tuple[Any, ...] = ()
        if ticker:
            query += " WHERE ticker = ?"
            params = (ticker.upper(),)
        query += " ORDER BY transaction_date DESC"
        return pd.read_sql_query(query, self.conn, params=params)

    def query_cluster_candidates(
        self,
        min_insiders: int = 3,
        window_days: int = 14,
    ) -> pd.DataFrame:
        sql_prefiltered = pd.read_sql_query(
            """
            SELECT ticker
            FROM insider_transactions
            WHERE transaction_code = 'P'
              AND shares > 0
              AND total_value_usd > 0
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
            SELECT
                accession_number,
                cik,
                ticker,
                insider_name,
                role,
                transaction_date,
                transaction_code,
                shares,
                price_per_share,
                total_value_usd
            FROM insider_transactions
            WHERE ticker IN ({placeholders})
              AND transaction_code = 'P'
            ORDER BY transaction_date ASC
            """,
            self.conn,
            params=tickers,
        )
        return detect_cluster_buys(tx_df, min_insiders=min_insiders, window_days=window_days)

    def close(self) -> None:
        self.conn.close()
