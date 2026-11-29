import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import SEED

HEDGING_TERMS = {
    "uncertain", "uncertainty", "challenging", "headwind", "headwinds",
    "volatile", "volatility", "pressure", "delay", "delays",
    "may", "might", "cautious", "slowdown",
}

CONFIDENT_TERMS = {
    "record", "accelerating", "exceeded", "strong", "expanding",
    "robust", "outperformed", "resilient", "beat",
}


def extract_acoustic_stress_features(y: np.ndarray, sr: int) -> dict[str, float]:
    """Compute vectorized acoustic stress proxies (RMS CV, ZCR, spectral centroid)."""
    signal = np.asarray(y, dtype=float)
    if signal.size == 0:
        return {"rms_cv": 0.0, "zcr": 0.0, "spectral_centroid_hz": 0.0}

    frame_len = max(256, int(0.025 * sr))
    hop = max(128, frame_len // 2)
    frames = [signal[i : i + frame_len] for i in range(0, max(1, len(signal) - frame_len + 1), hop)]
    rms_vals = np.array([np.sqrt(np.mean(f**2)) for f in frames], dtype=float)
    mean_rms = float(np.mean(rms_vals))
    rms_cv = float(np.std(rms_vals) / mean_rms) if mean_rms > 1e-9 else 0.0

    signs = np.signbit(signal)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if len(signal) > 1 else 0.0

    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    mag_sum = float(np.sum(spectrum))
    centroid = float(np.sum(freqs * spectrum) / mag_sum) if mag_sum > 1e-9 else 0.0

    return {"rms_cv": round(rms_cv, 4), "zcr": round(zcr, 4), "spectral_centroid_hz": round(centroid, 2)}


def score_transcript_hedging(transcript_text: str) -> dict[str, float]:
    """Score hedging vs. confident language density in an earnings call transcript."""
    tokens = re.findall(r"[a-z]+", transcript_text.lower())
    total = max(1, len(tokens))
    hedge_hits = sum(1 for tok in tokens if tok in HEDGING_TERMS)
    conf_hits = sum(1 for tok in tokens if tok in CONFIDENT_TERMS)
    return {
        "word_count": float(len(tokens)),
        "hedge_hits": float(hedge_hits),
        "confident_hits": float(conf_hits),
        "hedging_ratio": round(hedge_hits / total, 4),
        "net_tension": round((hedge_hits - conf_hits) / total, 4),
    }


def compute_composite_stress_index(
    acoustic_features: dict[str, float],
    text_features: dict[str, float],
) -> float:
    """Combine acoustic tension and linguistic hedging into a 0-100 stress index."""
    rms_norm = min(1.0, acoustic_features.get("rms_cv", 0.0) / 0.8)
    centroid_norm = min(1.0, acoustic_features.get("spectral_centroid_hz", 0.0) / 2500.0)
    hedge_norm = min(1.0, text_features.get("hedging_ratio", 0.0) / 0.20)
    raw = 100.0 * (0.35 * rms_norm + 0.25 * centroid_norm + 0.40 * hedge_norm)
    return round(float(np.clip(raw, 0.0, 100.0)), 2)


def correlate_stress_with_returns(events_df: pd.DataFrame) -> float:
    """Compute Pearson correlation between stress_index and next-day return."""
    if len(events_df) < 2:
        return 0.0
    corr = events_df["stress_index"].corr(events_df["next_day_return_pct"])
    return round(float(corr), 4) if pd.notna(corr) else 0.0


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
        waveform = (0.2 + mod_depth * np.sin(2 * np.pi * 6 * t)) * np.sin(2 * np.pi * freq * t) + noise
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
    rows = []
    for c in generate_demo_earnings_calls(seed=seed):
        acoustic = extract_acoustic_stress_features(c["waveform"], c["sr"])
        text = score_transcript_hedging(c["transcript"])
        rows.append(
            {
                "ticker": c["ticker"],
                "quarter": c["quarter"],
                "rms_cv": acoustic["rms_cv"],
                "spectral_centroid_hz": acoustic["spectral_centroid_hz"],
                "hedging_ratio": text["hedging_ratio"],
                "stress_index": compute_composite_stress_index(acoustic, text),
                "next_day_return_pct": c["next_day_return_pct"],
            }
        )

    events_df = pd.DataFrame(rows).sort_values("stress_index", ascending=False).reset_index(drop=True)
    return {"events": events_df, "correlation": correlate_stress_with_returns(events_df)}
