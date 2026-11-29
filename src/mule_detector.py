from datetime import datetime, timedelta
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import SEED

RING_COLUMNS = [
    "ring_id",
    "ring_size",
    "members",
    "cycle_flow_min",
    "cycle_flow_total",
    "bottleneck_ratio",
]

FEATURE_COLUMNS = [
    "in_degree",
    "out_degree",
    "in_amount",
    "out_amount",
    "flow_imbalance",
    "pagerank",
    "in_cycle_count",
]


def normalize_aml_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize IBM AML-Data or generic edge-list DataFrames to standard columns."""
    if df.empty:
        return pd.DataFrame(columns=["source", "target", "amount", "timestamp", "is_laundering"])

    if {"Account", "Account.1"}.issubset(df.columns):
        amount_col = "Amount Paid" if "Amount Paid" in df.columns else "Amount Received"
        return pd.DataFrame(
            {
                "source": df["Account"].astype(str),
                "target": df["Account.1"].astype(str),
                "amount": pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0),
                "timestamp": df["Timestamp"].astype(str) if "Timestamp" in df.columns else "",
                "is_laundering": pd.to_numeric(df.get("Is Laundering", 0), errors="coerce").fillna(0).astype(int),
            }
        )

    return pd.DataFrame(
        {
            "source": df["source"].astype(str),
            "target": df["target"].astype(str),
            "amount": pd.to_numeric(df["amount"], errors="coerce").fillna(0.0),
            "timestamp": df["timestamp"].astype(str) if "timestamp" in df.columns else "",
            "is_laundering": pd.to_numeric(df.get("is_laundering", 0), errors="coerce").fillna(0).astype(int),
        }
    )


def build_transaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Aggregate directed transfers into a weighted DiGraph."""
    norm = normalize_aml_transactions(df)
    graph = nx.DiGraph()
    if norm.empty:
        return graph

    valid = norm[(norm["amount"] > 0) & (norm["source"] != norm["target"])]
    agg = valid.groupby(["source", "target"], as_index=False).agg(
        total_amount=("amount", "sum"),
        tx_count=("amount", "count"),
    )
    for row in agg.itertuples(index=False):
        graph.add_edge(row.source, row.target, total_amount=float(row.total_amount), tx_count=int(row.tx_count))
    return graph


def detect_mule_rings(
    graph: nx.DiGraph,
    min_cycle_len: int = 3,
    max_cycle_len: int = 6,
    min_total_flow: float = 0.0,
) -> pd.DataFrame:
    """Detect directed simple cycles representing potential money mule rings."""
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=RING_COLUMNS)

    rings: list[dict[str, Any]] = []
    seen_sets: set[frozenset[str]] = set()

    for idx, cycle in enumerate(nx.simple_cycles(graph, length_bound=max_cycle_len), start=1):
        if len(cycle) < min_cycle_len:
            continue
        member_key = frozenset(cycle)
        if member_key in seen_sets:
            continue
        seen_sets.add(member_key)

        edge_flows = [
            graph[cycle[i]][cycle[(i + 1) % len(cycle)]]["total_amount"]
            for i in range(len(cycle))
        ]
        flow_min = float(min(edge_flows))
        flow_total = float(sum(edge_flows))
        if flow_total < min_total_flow:
            continue

        flow_max = float(max(edge_flows))
        rings.append(
            {
                "ring_id": f"RING-{idx:04d}",
                "ring_size": len(cycle),
                "members": ", ".join(cycle),
                "cycle_flow_min": round(flow_min, 2),
                "cycle_flow_total": round(flow_total, 2),
                "bottleneck_ratio": round(flow_min / flow_max, 4) if flow_max > 0 else 0.0,
            }
        )

    if not rings:
        return pd.DataFrame(columns=RING_COLUMNS)

    return pd.DataFrame(rings).sort_values("cycle_flow_total", ascending=False).reset_index(drop=True)


def extract_node_features(graph: nx.DiGraph, max_cycle_len: int = 6) -> pd.DataFrame:
    """Compute structural graph features per account for risk modeling."""
    nodes = sorted(graph.nodes())
    if not nodes:
        return pd.DataFrame(columns=["account", *FEATURE_COLUMNS])

    pagerank = nx.pagerank(graph, weight="total_amount")
    cycle_counts = {n: 0 for n in nodes}
    for cycle in nx.simple_cycles(graph, length_bound=max_cycle_len):
        if len(cycle) >= 3:
            for node in cycle:
                cycle_counts[node] += 1

    rows = []
    for n in nodes:
        in_amt = sum(d["total_amount"] for _, _, d in graph.in_edges(n, data=True))
        out_amt = sum(d["total_amount"] for _, _, d in graph.out_edges(n, data=True))
        denom = in_amt + out_amt
        rows.append(
            {
                "account": n,
                "in_degree": int(graph.in_degree(n)),
                "out_degree": int(graph.out_degree(n)),
                "in_amount": float(in_amt),
                "out_amount": float(out_amt),
                "flow_imbalance": float(abs(in_amt - out_amt) / denom) if denom > 0 else 0.0,
                "pagerank": float(pagerank.get(n, 0.0)),
                "in_cycle_count": int(cycle_counts[n]),
            }
        )
    return pd.DataFrame(rows)


def train_mule_classifier(
    node_features_df: pd.DataFrame,
    labels: pd.Series,
    seed: int = SEED,
    test_size: float = 0.25,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Train account-level mule classifier with strict pre-split anti-leakage."""
    X = node_features_df[FEATURE_COLUMNS].astype(float)
    y = labels.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Fit scaler exclusively on training split to prevent distribution leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(random_state=seed, class_weight="balanced", max_iter=1000)
    clf.fit(X_train_scaled, y_train)

    probs = clf.predict_proba(X_test_scaled)[:, 1]
    preds = clf.predict(X_test_scaled)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "pr_auc": float(average_precision_score(y_test, probs)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }
    artifacts = {
        "scaler": scaler,
        "classifier": clf,
        "feature_columns": FEATURE_COLUMNS,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    return artifacts, metrics


def generate_aml_demo_data(seed: int = SEED, n_normal: int = 80, n_rings: int = 4) -> pd.DataFrame:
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

    return {"transactions": tx_df, "rings": rings, "node_features": features_df, "metrics": metrics}
