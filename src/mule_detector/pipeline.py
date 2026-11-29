from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import SEED
from src.mule_detector.graph_engine import (
    build_transaction_graph,
    detect_mule_rings,
    extract_node_features,
)
from src.mule_detector.model import train_mule_classifier


def generate_aml_demo_data(
    seed: int = SEED,
    n_normal: int = 80,
    n_rings: int = 4,
) -> pd.DataFrame:
    """Generate reproducible synthetic AML transactions with injected mule rings."""
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 11, 1, 9, 0)
    normal_accounts = [f"NORM_{i:03d}" for i in range(1, max(12, n_normal // 2))]

    rows: list[dict[str, Any]] = []
    for i in range(n_normal):
        src, dst = rng.choice(normal_accounts, size=2, replace=False)
        rows.append(
            {
                "source": str(src),
                "target": str(dst),
                "amount": round(float(rng.uniform(50.0, 1200.0)), 2),
                "timestamp": (base_ts + timedelta(hours=i)).isoformat(),
                "is_laundering": 0,
            }
        )

    for r in range(1, n_rings + 1):
        ring_len = int(rng.integers(3, 6))
        ring_nodes = [f"MULE_R{r}_{j}" for j in range(1, ring_len + 1)]
        amount = float(rng.uniform(4000.0, 9500.0))
        for j in range(ring_len):
            src = ring_nodes[j]
            dst = ring_nodes[(j + 1) % ring_len]
            amount = round(amount * float(rng.uniform(0.95, 0.99)), 2)
            rows.append(
                {
                    "source": src,
                    "target": dst,
                    "amount": amount,
                    "timestamp": (base_ts + timedelta(hours=n_normal + r * 10 + j)).isoformat(),
                    "is_laundering": 1,
                }
            )

    return pd.DataFrame(rows)


def run_mule_detector(
    df: pd.DataFrame | None = None,
    min_cycle_len: int = 3,
    max_cycle_len: int = 6,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run graph ring detection and train/evaluate anti-leakage account risk model."""
    tx_df = df.copy() if df is not None else generate_aml_demo_data(seed=seed)
    graph = build_transaction_graph(tx_df)
    rings = detect_mule_rings(graph, min_cycle_len=min_cycle_len, max_cycle_len=max_cycle_len)
    features_df = extract_node_features(graph, max_cycle_len=max_cycle_len)

    laundering_accounts = set(tx_df.loc[tx_df["is_laundering"] == 1, "source"]).union(
        set(tx_df.loc[tx_df["is_laundering"] == 1, "target"])
    )
    labels = features_df["account"].isin(laundering_accounts).astype(int)

    metrics = {}
    if labels.nunique() > 1 and labels.sum() >= 2:
        _, metrics = train_mule_classifier(features_df, labels, seed=seed)

    return {
        "transactions": tx_df,
        "rings": rings,
        "node_features": features_df,
        "metrics": metrics,
    }
