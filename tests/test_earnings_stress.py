import numpy as np
import pandas as pd
import pytest

from src.earnings_stress.analyzer import (
    compute_composite_stress_index,
    correlate_stress_with_returns,
    extract_acoustic_stress_features,
    score_transcript_hedging,
)
from src.earnings_stress.pipeline import run_earnings_stress_pipeline


def test_extract_acoustic_stress_features_distinguishes_high_variance_signal():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    calm = 0.1 * np.sin(2 * np.pi * 150 * t)
    tense = (0.1 + 0.35 * np.sin(2 * np.pi * 7 * t)) * np.sin(2 * np.pi * 320 * t)

    calm_feat = extract_acoustic_stress_features(calm, sr)
    tense_feat = extract_acoustic_stress_features(tense, sr)

    assert tense_feat["spectral_centroid_hz"] > calm_feat["spectral_centroid_hz"]
    assert tense_feat["rms_cv"] > calm_feat["rms_cv"]


def test_score_transcript_hedging_and_composite_index():
    confident_txt = "We delivered record revenue with strong expanding margins and accelerating demand."
    hedging_txt = "We face uncertain macro headwinds, volatile supply pressure, and potential project delays."

    conf = score_transcript_hedging(confident_txt)
    hedg = score_transcript_hedging(hedging_txt)
    assert hedg["hedging_ratio"] > conf["hedging_ratio"]

    acoustic = {"rms_cv": 0.65, "zcr": 0.12, "spectral_centroid_hz": 1800.0}
    score = compute_composite_stress_index(acoustic, hedg)
    assert 0.0 <= score <= 100.0
    assert score > 50.0


def test_correlate_stress_with_returns_and_demo_pipeline():
    df = pd.DataFrame(
        [
            {"ticker": "A", "stress_index": 20.0, "next_day_return_pct": 3.5},
            {"ticker": "B", "stress_index": 50.0, "next_day_return_pct": 0.2},
            {"ticker": "C", "stress_index": 85.0, "next_day_return_pct": -4.1},
        ]
    )
    corr = correlate_stress_with_returns(df)
    assert corr < -0.9

    res = run_earnings_stress_pipeline(seed=42)
    assert len(res["events"]) >= 4
    assert "stress_index" in res["events"].columns
