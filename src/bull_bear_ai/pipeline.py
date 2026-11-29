from typing import Any

from src.bull_bear_ai.agents import DeterministicRuleProvider, GeminiProvider, run_bull_bear_debate
from src.bull_bear_ai.context_builder import (
    build_debate_context,
    fetch_recent_sec_filings,
    fetch_ticker_snapshot,
)


def generate_demo_context(ticker: str = "NVDA") -> dict[str, Any]:
    """Return offline grounded context for reproducible demo execution."""
    return build_debate_context(
        ticker,
        {
            "ticker": ticker.upper(),
            "price": 142.0,
            "pe_ratio": 34.5,
            "revenue_growth": 0.48,
            "profit_margin": 0.51,
            "debt_to_equity": 38.2,
        },
        [
            {"form": "10-Q", "filingDate": "2026-11-18", "accessionNumber": "0001045810-26-000112"},
            {"form": "8-K", "filingDate": "2026-11-02", "accessionNumber": "0001045810-26-000095"},
        ],
    )


def run_debate_pipeline(
    ticker: str = "NVDA",
    demo: bool = True,
    gemini_api_key: str | None = None,
) -> dict[str, Any]:
    """Fetch SEC/market context (or demo) and execute the Bull vs. Bear AI debate."""
    if demo:
        ctx = generate_demo_context(ticker)
    else:
        snap = fetch_ticker_snapshot(ticker)
        filings = fetch_recent_sec_filings(ticker, limit=5)
        ctx = build_debate_context(ticker, snap, filings)

    provider = GeminiProvider(api_key=gemini_api_key) if gemini_api_key else DeterministicRuleProvider()
    debate = run_bull_bear_debate(ctx, provider=provider)
    return {"context": ctx, **debate}
