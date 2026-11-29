from typing import Any

import requests
import yfinance as yf

from src.common.config import SEC_USER_AGENT
from src.insider_radar.edgar_client import load_ticker_cik_map


def fetch_ticker_snapshot(ticker: str) -> dict[str, Any]:
    """Fetch core market and fundamental metrics via yfinance."""
    symbol = ticker.strip().upper()
    info = yf.Ticker(symbol).info or {}
    return {
        "ticker": symbol,
        "price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "pe_ratio": info.get("trailingPE") or info.get("forwardPE"),
        "revenue_growth": info.get("revenueGrowth"),
        "profit_margin": info.get("profitMargins"),
        "debt_to_equity": info.get("debtToEquity"),
        "market_cap": info.get("marketCap"),
    }


def fetch_recent_sec_filings(
    ticker: str,
    limit: int = 5,
    user_agent: str = SEC_USER_AGENT,
) -> list[dict[str, str]]:
    """Fetch recent 10-K, 10-Q, and 8-K filing metadata from SEC EDGAR."""
    ticker_map = load_ticker_cik_map(user_agent=user_agent)
    cik = ticker_map.get(ticker.strip().upper())
    if not cik:
        return []

    resp = requests.get(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        headers={"User-Agent": user_agent},
        timeout=20,
    )
    resp.raise_for_status()
    recent = resp.json().get("filings", {}).get("recent", {})

    filings: list[dict[str, str]] = []
    for form, fdate, acc in zip(
        recent.get("form", []),
        recent.get("filingDate", []),
        recent.get("accessionNumber", []),
    ):
        if form not in {"10-K", "10-Q", "8-K"}:
            continue
        filings.append({"form": form, "filingDate": fdate, "accessionNumber": acc})
        if len(filings) >= limit:
            break
    return filings


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.1f}%"


def _fmt_num(val: Any) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.2f}"


def build_debate_context(
    ticker: str,
    snapshot: dict[str, Any],
    filings: list[dict[str, str]],
) -> dict[str, Any]:
    """Assemble grounded market and SEC filing evidence for debate agents."""
    symbol = ticker.strip().upper()
    filing_lines = [
        f"- {f['form']} ({f['filingDate']}, accession {f['accessionNumber']})"
        for f in filings
    ] or ["- No recent 10-K/10-Q/8-K filings loaded."]

    summary_text = "\n".join(
        [
            f"Ticker: {symbol}",
            f"Price: {_fmt_num(snapshot.get('price'))}",
            f"P/E Ratio: {_fmt_num(snapshot.get('pe_ratio'))}",
            f"Revenue Growth: {_fmt_pct(snapshot.get('revenue_growth'))}",
            f"Profit Margin: {_fmt_pct(snapshot.get('profit_margin'))}",
            f"Debt/Equity: {_fmt_num(snapshot.get('debt_to_equity'))}",
            "Recent SEC Filings:",
            *filing_lines,
        ]
    )

    return {
        "ticker": symbol,
        "snapshot": snapshot,
        "filings": filings,
        "summary_text": summary_text,
    }
