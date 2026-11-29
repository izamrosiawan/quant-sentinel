from dataclasses import dataclass
import os
from typing import Any, Protocol

import requests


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


class GeminiProvider:
    """Lightweight REST client for Google AI Studio (Gemini API)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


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

        bull_points = []
        bear_points = []
        bull_score = 50
        bear_score = 50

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
            bear_points.append(f"Elevated or unprofitable valuation ({pe:.1f}x P/E) increases multiple compression risk.")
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

        bull_arg = DebateArgument(
            stance="BULL",
            thesis=f"Constructive case for {ticker} based on fundamentals and filing transparency.",
            points=bull_points,
            raw_text="\n".join(bull_points),
        )
        bear_arg = DebateArgument(
            stance="BEAR",
            thesis=f"Cautionary case for {ticker} highlighting valuation and operational risks.",
            points=bear_points,
            raw_text="\n".join(bear_points),
        )
        verdict = DebateVerdict(
            winner=winner,
            bull_score=bull_score,
            bear_score=bear_score,
            rationale=rationale,
        )
        return bull_arg, bear_arg, verdict


def _parse_bullets(text: str) -> list[str]:
    lines = [ln.strip().lstrip("-* ").strip() for ln in text.splitlines() if ln.strip()]
    return [ln for ln in lines if ln][:5]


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
        f"You are the BULL analyst. Using ONLY the facts below, write a concise 1-line thesis and 3 bullet points.\n\n{evidence}"
    )
    bear_raw = active_provider.generate(
        f"You are the BEAR analyst. Using ONLY the facts below, write a concise 1-line thesis and 3 bullet points.\n\n{evidence}"
    )
    judge_raw = active_provider.generate(
        f"You are an impartial JUDGE. Compare the BULL and BEAR cases below. First line MUST be 'WINNER: BULL', 'WINNER: BEAR', or 'WINNER: NEUTRAL'. Then explain why in 2 sentences.\n\nBULL:\n{bull_raw}\n\nBEAR:\n{bear_raw}"
    )

    first_line = judge_raw.splitlines()[0].upper() if judge_raw else ""
    winner = "BULL" if "BULL" in first_line else "BEAR" if "BEAR" in first_line else "NEUTRAL"
    bull_bullets = _parse_bullets(bull_raw)
    bear_bullets = _parse_bullets(bear_raw)

    return {
        "ticker": context["ticker"],
        "bull": DebateArgument("BULL", bull_bullets[0] if bull_bullets else "", bull_bullets[1:] or bull_bullets, bull_raw),
        "bear": DebateArgument("BEAR", bear_bullets[0] if bear_bullets else "", bear_bullets[1:] or bear_bullets, bear_raw),
        "verdict": DebateVerdict(
            winner=winner,
            bull_score=70 if winner == "BULL" else 55,
            bear_score=70 if winner == "BEAR" else 55,
            rationale=judge_raw,
        ),
    }
