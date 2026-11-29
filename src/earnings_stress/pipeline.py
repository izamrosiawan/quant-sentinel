from typing import Any

import numpy as np
import pandas as pd

from src.common.config import SEED
from src.earnings_stress.analyzer import (
    compute_composite_stress_index,
    correlate_stress_with_returns,
    extract_acoustic_stress_features,
    score_transcript_hedging,
)


def generate_demo_earnings_calls(seed: int = SEED) -> list[dict[str, Any]]:
    """Generate reproducible synthetic earnings call audio + transcript samples."""
    rng = np.random.default_rng(seed)
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)

    templates = [
        ("NVDA", "Q3 2026", 180.0, 0.05, "We delivered record revenue with strong accelerating demand and expanding margins.", 4.8),
        ("MSFT", "Q3 2026", 210.0, 0.12, "Cloud growth remained robust and resilient across enterprise segments.", 2.1),
        ("META", "Q3 2026", 260.0, 0.25, "Revenue beat expectations though macro conditions may introduce slight pressure.", 0.6),
        ("INTC", "Q3 2026", 340.0, 0.45, "We face uncertain macro headwinds, volatile demand, and potential factory delays.", -5.4),
        ("PYPL", "Q3 2026", 310.0, 0.38, "Cautious outlook amid challenging competition and margin pressure.", -3.1),
    ]

    calls: list[dict[str, Any]] = []
    for ticker, quarter, freq, mod_depth, transcript, ret in templates:
        noise = rng.normal(0, 0.01, size=sr)
        envelope = 0.2 + mod_depth * np.sin(2 * np.pi * 6 * t)
        waveform = envelope * np.sin(2 * np.pi * freq * t) + noise
        calls.append(
            {
                "ticker": ticker,
                "quarter": quarter,
                "sr": sr,
                "waveform": waveform,
                "transcript": transcript,
                "next_day_return_pct": ret,
            }
        )
    return calls


def run_earnings_stress_pipeline(seed: int = SEED) -> dict[str, Any]:
    """Score demo earnings calls and compute stress-vs-return correlation."""
    calls = generate_demo_earnings_calls(seed=seed)
    rows = []
    for c in calls:
        acoustic = extract_acoustic_stress_features(c["waveform"], c["sr"])
        text = score_transcript_hedging(c["transcript"])
        stress = compute_composite_stress_index(acoustic, text)
        rows.append(
            {
                "ticker": c["ticker"],
                "quarter": c["quarter"],
                "rms_cv": acoustic["rms_cv"],
                "spectral_centroid_hz": acoustic["spectral_centroid_hz"],
                "hedging_ratio": text["hedging_ratio"],
                "stress_index": stress,
                "next_day_return_pct": c["next_day_return_pct"],
            }
        )

    events_df = pd.DataFrame(rows).sort_values("stress_index", ascending=False).reset_index(drop=True)
    corr = correlate_stress_with_returns(events_df)
    return {"events": events_df, "correlation": corr}
