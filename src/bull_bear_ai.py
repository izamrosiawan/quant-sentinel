from dataclasses import dataclass
import os
from typing import Any, Protocol

import requests
import yfinance as yf

from src.config import SEC_USER_AGENT
from src.insider_radar import load_ticker_cik_map


@dataclass
class DebateArgument:
    stance: str
    thesis: str
    points: list[str]
    raw_text: str


@dataclass
class DebateVerdict:
    winner: str
    bull_score: int
    bear_score: int
    rationale: str


class LLMProvider(Protocol):
    def generate(self, prompt: str) -> str:
        ...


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
    return "N/A" if val is None else f"{float(val) * 100:.1f}%"


def _fmt_num(val: Any) -> str:
    return "N/A" if val is None else f"{float(val):.2f}"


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
    return {"ticker": symbol, "snapshot": snapshot, "filings": filings, "summary_text": summary_text}


class GeminiProvider:
    """Lightweight REST client for Google AI Studio (Gemini API)."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


class DeterministicRuleProvider:
    """Offline rule-based synthesizer grounded strictly in numeric snapshot fields."""

    def synthesize(self, context: dict[str, Any]) -> tuple[DebateArgument, DebateArgument, DebateVerdict]:
        snap = context["snapshot"]
        ticker = context["ticker"]
        rev_g = float(snap.get("revenue_growth") or 0.0)
        margin = float(snap.get("profit_margin") or 0.0)
        pe = float(snap.get("pe_ratio") or 0.0)
        dte = float(snap.get("debt_to_equity") or 0.0)
        n_filings = len(context.get("filings", []))

        bull_points: list[str] = []
        bear_points: list[str] = []
        bull_score, bear_score = 50, 50

        if rev_g >= 0.15:
            bull_points.append(f"Strong top-line momentum with {rev_g * 100:.1f}% revenue growth.")
            bull_score += 20
        elif rev_g < 0:
            bear_points.append(f"Contracting revenue at {rev_g * 100:.1f}% signals demand headwinds.")
            bear_score += 20
        else:
            bull_points.append(f"Stable revenue base ({rev_g * 100:.1f}% growth).")

        if margin >= 0.20:
            bull_points.append(f"Healthy profitability with {margin * 100:.1f}% net margin.")
            bull_score += 15
        elif margin <= 0:
            bear_points.append(f"Negative or zero profit margin ({margin * 100:.1f}%) limits self-funding.")
            bear_score += 20
        else:
            bear_points.append(f"Moderate profit margin ({margin * 100:.1f}%) leaves thin buffer.")

        if 0 < pe <= 30:
            bull_points.append(f"Reasonable earnings multiple at {pe:.1f}x P/E.")
            bull_score += 10
        elif pe > 50 or pe <= 0:
            bear_points.append(f"Elevated or unprofitable valuation ({pe:.1f}x P/E) increases compression risk.")
            bear_score += 15
        else:
            bear_points.append(f"Premium valuation ({pe:.1f}x P/E) prices in continued execution.")
            bear_score += 5

        if dte > 150:
            bear_points.append(f"High leverage with Debt/Equity at {dte:.1f}.")
            bear_score += 15
        else:
            bull_points.append(f"Manageable balance-sheet leverage (Debt/Equity {dte:.1f}).")
            bull_score += 5

        bull_points.append(f"Transparency supported by {n_filings} recent SEC filings.")
        if len(bull_points) < 2:
            bull_points.append("Potential turnaround catalyst if cost discipline stabilizes margins.")
        if len(bear_points) < 2:
            bear_points.append("Macro and sector multiple sensitivity remain key downside risks.")
        if len(bear_points) < 2:
            bear_points.append("High growth expectations leave little room for quarterly execution misses.")

        if bull_score > bear_score:
            winner = "BULL"
            rationale = f"{ticker} bull case leads ({bull_score} vs {bear_score}) on growth, margin, and balance-sheet quality."
        elif bear_score > bull_score:
            winner = "BEAR"
            rationale = f"{ticker} bear case leads ({bear_score} vs {bull_score}) due to valuation, margin, or leverage risks."
        else:
            winner = "NEUTRAL"
            rationale = f"{ticker} scores are balanced ({bull_score} vs {bear_score}); risk-reward appears symmetric."

        return (
            DebateArgument("BULL", f"Constructive case for {ticker}.", bull_points, "\n".join(bull_points)),
            DebateArgument("BEAR", f"Cautionary case for {ticker}.", bear_points, "\n".join(bear_points)),
            DebateVerdict(winner, bull_score, bear_score, rationale),
        )


def _parse_bullets(text: str) -> list[str]:
    return [ln.strip().lstrip("-* ").strip() for ln in text.splitlines() if ln.strip()][:5]


def run_bull_bear_debate(
    context: dict[str, Any],
    provider: LLMProvider | DeterministicRuleProvider | None = None,
) -> dict[str, Any]:
    """Run a 3-role (Bull, Bear, Judge) debate grounded in SEC & market context."""
    active_provider = provider
    if active_provider is None:
        api_key = os.getenv("GEMINI_API_KEY", "")
        active_provider = GeminiProvider(api_key=api_key) if api_key else DeterministicRuleProvider()

    if isinstance(active_provider, DeterministicRuleProvider):
        bull_arg, bear_arg, verdict = active_provider.synthesize(context)
        return {"ticker": context["ticker"], "bull": bull_arg, "bear": bear_arg, "verdict": verdict}

    evidence = context["summary_text"]
    bull_raw = active_provider.generate(
        f"You are the BULL analyst. Using ONLY the facts below, write a 1-line thesis and 3 bullet points.\n\n{evidence}"
    )
    bear_raw = active_provider.generate(
        f"You are the BEAR analyst. Using ONLY the facts below, write a 1-line thesis and 3 bullet points.\n\n{evidence}"
    )
    judge_raw = active_provider.generate(
        f"You are an impartial JUDGE. Compare BULL vs BEAR. First line MUST be 'WINNER: BULL', 'WINNER: BEAR', or 'WINNER: NEUTRAL'. Then explain in 2 sentences.\n\nBULL:\n{bull_raw}\n\nBEAR:\n{bear_raw}"
    )

    first_line = judge_raw.splitlines()[0].upper() if judge_raw else ""
    winner = "BULL" if "BULL" in first_line else "BEAR" if "BEAR" in first_line else "NEUTRAL"
    bull_b, bear_b = _parse_bullets(bull_raw), _parse_bullets(bear_raw)
    return {
        "ticker": context["ticker"],
        "bull": DebateArgument("BULL", bull_b[0] if bull_b else "", bull_b[1:] or bull_b, bull_raw),
        "bear": DebateArgument("BEAR", bear_b[0] if bear_b else "", bear_b[1:] or bear_b, bear_raw),
        "verdict": DebateVerdict(winner, 70 if winner == "BULL" else 55, 70 if winner == "BEAR" else 55, judge_raw),
    }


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
        ctx = build_debate_context(ticker, fetch_ticker_snapshot(ticker), fetch_recent_sec_filings(ticker, limit=5))

    provider = GeminiProvider(api_key=gemini_api_key) if gemini_api_key else DeterministicRuleProvider()
    return {"context": ctx, **run_bull_bear_debate(ctx, provider=provider)}
