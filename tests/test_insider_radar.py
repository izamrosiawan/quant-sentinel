from pathlib import Path
import pandas as pd
import pytest

from src.insider_radar.edgar_client import parse_form4_xml
from src.insider_radar.detector import filter_open_market_buys, detect_cluster_buys
from src.insider_radar.pipeline import run_insider_radar
from src.insider_radar.store import InsiderStore


SAMPLE_FORM4_XML = """<?xml version="1.0"?>
<ownershipDocument>
  <issuer>
    <issuerCik>0000320193</issuerCik>
    <issuerName>Apple Inc.</issuerName>
    <issuerTradingSymbol>AAPL</issuerTradingSymbol>
  </issuer>
  <reportingOwner>
    <reportingOwnerId>
      <rptOwnerCik>0001214156</rptOwnerCik>
      <rptOwnerName>Cook Timothy D</rptOwnerName>
    </reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>1</isDirector>
      <isOfficer>1</isOfficer>
      <officerTitle>Chief Executive Officer</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-11-02</value></transactionDate>
      <transactionCoding>
        <transactionCode>P</transactionCode>
      </transactionCoding>
      <transactionAmounts>
        <transactionShares><value>5000</value></transactionShares>
        <transactionPricePerShare><value>220.50</value></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2026-11-03</value></transactionDate>
      <transactionCoding>
        <transactionCode>S</transactionCode>
      </transactionCoding>
      <transactionAmounts>
        <transactionShares><value>1000</value></transactionShares>
        <transactionPricePerShare><value>225.00</value></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>
"""


def test_parse_form4_xml_extracts_transactions():
    records = parse_form4_xml(SAMPLE_FORM4_XML, accession_number="0001-26-000001")
    assert len(records) == 2

    buy = records[0]
    assert buy["ticker"] == "AAPL"
    assert buy["cik"] == "0000320193"
    assert buy["insider_name"] == "Cook Timothy D"
    assert buy["role"] == "Chief Executive Officer"
    assert buy["transaction_date"] == "2026-11-02"
    assert buy["transaction_code"] == "P"
    assert buy["shares"] == pytest.approx(5000.0)
    assert buy["price_per_share"] == pytest.approx(220.50)
    assert buy["total_value_usd"] == pytest.approx(1102500.0)


def test_filter_open_market_buys_keeps_only_valid_purchases():
    df = pd.DataFrame(
        [
            {"ticker": "AAPL", "insider_name": "A", "transaction_date": "2026-11-01", "transaction_code": "P", "shares": 100, "price_per_share": 10.0, "total_value_usd": 1000.0},
            {"ticker": "AAPL", "insider_name": "B", "transaction_date": "2026-11-02", "transaction_code": "S", "shares": 200, "price_per_share": 10.0, "total_value_usd": 2000.0},
            {"ticker": "AAPL", "insider_name": "C", "transaction_date": "2026-11-03", "transaction_code": "A", "shares": 500, "price_per_share": 0.0, "total_value_usd": 0.0},
            {"ticker": "AAPL", "insider_name": "D", "transaction_date": "2026-11-04", "transaction_code": "P", "shares": 0, "price_per_share": 10.0, "total_value_usd": 0.0},
        ]
    )
    filtered = filter_open_market_buys(df)
    assert len(filtered) == 1
    assert filtered.iloc[0]["insider_name"] == "A"


def test_detect_cluster_buys_requires_distinct_insiders_within_window():
    df = pd.DataFrame(
        [
            # Valid 3-insider cluster for NVDA within 10 days
            {"ticker": "NVDA", "insider_name": "Insider 1", "role": "CEO", "transaction_date": "2026-11-01", "transaction_code": "P", "shares": 1000, "price_per_share": 100.0, "total_value_usd": 100000.0},
            {"ticker": "NVDA", "insider_name": "Insider 2", "role": "CFO", "transaction_date": "2026-11-05", "transaction_code": "P", "shares": 500, "price_per_share": 102.0, "total_value_usd": 51000.0},
            {"ticker": "NVDA", "insider_name": "Insider 3", "role": "Director", "transaction_date": "2026-11-10", "transaction_code": "P", "shares": 300, "price_per_share": 105.0, "total_value_usd": 31500.0},
            # Same insider buying 3 times for MSFT -> NOT a cluster
            {"ticker": "MSFT", "insider_name": "Solo Buyer", "role": "Director", "transaction_date": "2026-11-01", "transaction_code": "P", "shares": 100, "price_per_share": 400.0, "total_value_usd": 40000.0},
            {"ticker": "MSFT", "insider_name": "Solo Buyer", "role": "Director", "transaction_date": "2026-11-02", "transaction_code": "P", "shares": 100, "price_per_share": 400.0, "total_value_usd": 40000.0},
            {"ticker": "MSFT", "insider_name": "Solo Buyer", "role": "Director", "transaction_date": "2026-11-03", "transaction_code": "P", "shares": 100, "price_per_share": 400.0, "total_value_usd": 40000.0},
            # Spread too far apart for AMD (> 14 days) -> NOT a cluster
            {"ticker": "AMD", "insider_name": "X", "role": "CEO", "transaction_date": "2026-09-01", "transaction_code": "P", "shares": 100, "price_per_share": 150.0, "total_value_usd": 15000.0},
            {"ticker": "AMD", "insider_name": "Y", "role": "CFO", "transaction_date": "2026-10-01", "transaction_code": "P", "shares": 100, "price_per_share": 150.0, "total_value_usd": 15000.0},
            {"ticker": "AMD", "insider_name": "Z", "role": "Director", "transaction_date": "2026-11-01", "transaction_code": "P", "shares": 100, "price_per_share": 150.0, "total_value_usd": 15000.0},
        ]
    )

    clusters = detect_cluster_buys(df, min_insiders=3, window_days=14)
    assert len(clusters) == 1
    row = clusters.iloc[0]
    assert row["ticker"] == "NVDA"
    assert row["distinct_insiders"] == 3
    assert row["total_shares"] == pytest.approx(1800.0)
    assert row["total_value_usd"] == pytest.approx(182500.0)
    assert row["window_start"] == "2026-11-01"
    assert row["window_end"] == "2026-11-10"


def test_store_idempotent_upsert_and_sql_cluster_query(tmp_path: Path):
    db_path = tmp_path / "test_insider.db"
    store = InsiderStore(db_path)
    store.init_schema()

    records = [
        {"accession_number": "acc-1", "cik": "0001", "ticker": "ACME", "insider_name": "Alice", "role": "CEO", "transaction_date": "2026-11-01", "transaction_code": "P", "shares": 1000.0, "price_per_share": 20.0, "total_value_usd": 20000.0},
        {"accession_number": "acc-2", "cik": "0001", "ticker": "ACME", "insider_name": "Bob", "role": "CFO", "transaction_date": "2026-11-04", "transaction_code": "P", "shares": 500.0, "price_per_share": 22.0, "total_value_usd": 11000.0},
        {"accession_number": "acc-3", "cik": "0001", "ticker": "ACME", "insider_name": "Carol", "role": "Director", "transaction_date": "2026-11-07", "transaction_code": "P", "shares": 250.0, "price_per_share": 24.0, "total_value_usd": 6000.0},
    ]

    inserted_first = store.upsert_transactions(records)
    inserted_second = store.upsert_transactions(records)
    assert inserted_first == 3
    assert inserted_second == 0

    df_loaded = store.load_transactions()
    assert len(df_loaded) == 3

    sql_clusters = store.query_cluster_candidates(min_insiders=3, window_days=14)
    assert len(sql_clusters) == 1
    assert sql_clusters.iloc[0]["ticker"] == "ACME"
    assert sql_clusters.iloc[0]["distinct_insiders"] == 3
    store.close()


def test_run_insider_radar_demo_pipeline(tmp_path: Path):
    db_path = tmp_path / "demo.db"
    inserted, clusters = run_insider_radar(
        db_path=db_path,
        min_insiders=3,
        window_days=14,
        demo=True,
    )
    assert inserted == 9
    assert len(clusters) == 2
    assert set(clusters["ticker"]) == {"CRWD", "NVDA"}
