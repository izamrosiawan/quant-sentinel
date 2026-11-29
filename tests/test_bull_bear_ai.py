from unittest.mock import MagicMock, patch

from src.bull_bear_ai.agents import (
    DeterministicRuleProvider,
    GeminiProvider,
    run_bull_bear_debate,
)
from src.bull_bear_ai.context_builder import build_debate_context


def test_build_debate_context_includes_grounded_metrics_and_filings():
    snapshot = {
        "ticker": "NVDA",
        "price": 140.0,
        "pe_ratio": 32.5,
        "revenue_growth": 0.45,
        "profit_margin": 0.52,
        "debt_to_equity": 40.0,
    }
    filings = [
        {"form": "10-Q", "filingDate": "2026-11-15", "accessionNumber": "0001045810-26-000101"},
        {"form": "8-K", "filingDate": "2026-11-01", "accessionNumber": "0001045810-26-000090"},
    ]

    ctx = build_debate_context("NVDA", snapshot, filings)
    assert ctx["ticker"] == "NVDA"
    assert "45.0%" in ctx["summary_text"]
    assert "10-Q" in ctx["summary_text"]
    assert len(ctx["filings"]) == 2


def test_run_bull_bear_debate_deterministic_verdicts():
    strong_ctx = build_debate_context(
        "NVDA",
        {
            "ticker": "NVDA",
            "price": 140.0,
            "pe_ratio": 24.0,
            "revenue_growth": 0.42,
            "profit_margin": 0.48,
            "debt_to_equity": 30.0,
        },
        [{"form": "10-K", "filingDate": "2026-10-20", "accessionNumber": "acc-1"}],
    )
    bull_res = run_bull_bear_debate(strong_ctx, provider=DeterministicRuleProvider())
    assert bull_res["verdict"].winner == "BULL"
    assert bull_res["verdict"].bull_score > bull_res["verdict"].bear_score
    assert len(bull_res["bull"].points) >= 2
    assert len(bull_res["bear"].points) >= 2

    weak_ctx = build_debate_context(
        "WEAK",
        {
            "ticker": "WEAK",
            "price": 18.0,
            "pe_ratio": 85.0,
            "revenue_growth": -0.12,
            "profit_margin": -0.05,
            "debt_to_equity": 240.0,
        },
        [],
    )
    bear_res = run_bull_bear_debate(weak_ctx, provider=DeterministicRuleProvider())
    assert bear_res["verdict"].winner == "BEAR"
    assert bear_res["verdict"].bear_score > bear_res["verdict"].bull_score


def test_gemini_provider_parses_mocked_response():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Thesis: Strong margin expansion.\n- Point 1\n- Point 2"}
                    ]
                }
            }
        ]
    }
    mock_resp.raise_for_status = MagicMock()

    with patch("src.bull_bear_ai.agents.requests.post", return_value=mock_resp) as post_mock:
        provider = GeminiProvider(api_key="test-key")
        out = provider.generate("Evaluate NVDA")

    assert "Strong margin expansion" in out
    post_mock.assert_called_once()
