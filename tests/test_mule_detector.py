import pandas as pd
import pytest

from src.mule_detector.graph_engine import (
    build_transaction_graph,
    detect_mule_rings,
    extract_node_features,
    normalize_aml_transactions,
)
from src.mule_detector.model import train_mule_classifier
from src.mule_detector.pipeline import generate_aml_demo_data


def test_normalize_aml_transactions_handles_ibm_schema():
    ibm_df = pd.DataFrame(
        [
            {
                "Timestamp": "2026/11/01 10:00",
                "From Bank": "001",
                "Account": "ACC_A",
                "To Bank": "002",
                "Account.1": "ACC_B",
                "Amount Paid": 1250.5,
                "Is Laundering": 1,
            }
        ]
    )
    norm = normalize_aml_transactions(ibm_df)
    assert list(norm.columns) == ["source", "target", "amount", "timestamp", "is_laundering"]
    assert norm.iloc[0]["source"] == "ACC_A"
    assert norm.iloc[0]["target"] == "ACC_B"
    assert norm.iloc[0]["amount"] == pytest.approx(1250.5)
    assert norm.iloc[0]["is_laundering"] == 1


def test_detect_mule_rings_finds_cycles_and_ignores_acyclic_chains():
    df = pd.DataFrame(
        [
            # 3-node mule ring: A -> B -> C -> A
            {"source": "A", "target": "B", "amount": 5000.0, "timestamp": "2026-11-01", "is_laundering": 1},
            {"source": "B", "target": "C", "amount": 4900.0, "timestamp": "2026-11-01", "is_laundering": 1},
            {"source": "C", "target": "A", "amount": 4850.0, "timestamp": "2026-11-01", "is_laundering": 1},
            # Acyclic chain: X -> Y -> Z (should NOT be flagged as a ring)
            {"source": "X", "target": "Y", "amount": 1000.0, "timestamp": "2026-11-01", "is_laundering": 0},
            {"source": "Y", "target": "Z", "amount": 900.0, "timestamp": "2026-11-01", "is_laundering": 0},
        ]
    )
    graph = build_transaction_graph(df)
    rings = detect_mule_rings(graph, min_cycle_len=3, max_cycle_len=5)

    assert len(rings) == 1
    row = rings.iloc[0]
    assert row["ring_size"] == 3
    assert set(row["members"].split(", ")) == {"A", "B", "C"}
    assert row["cycle_flow_min"] == pytest.approx(4850.0)


def test_extract_node_features_and_anti_leakage_classifier():
    df = generate_aml_demo_data(seed=42, n_normal=80, n_rings=4)
    graph = build_transaction_graph(df)
    features_df = extract_node_features(graph)

    expected_cols = {
        "account",
        "in_degree",
        "out_degree",
        "in_amount",
        "out_amount",
        "flow_imbalance",
        "pagerank",
        "in_cycle_count",
    }
    assert expected_cols.issubset(set(features_df.columns))

    laundering_accounts = set(df.loc[df["is_laundering"] == 1, "source"]).union(
        set(df.loc[df["is_laundering"] == 1, "target"])
    )
    labels = features_df["account"].isin(laundering_accounts).astype(int)

    model_a, metrics_a = train_mule_classifier(features_df, labels, seed=42)
    model_b, metrics_b = train_mule_classifier(features_df, labels, seed=42)

    assert metrics_a["roc_auc"] == pytest.approx(metrics_b["roc_auc"])
    assert metrics_a["roc_auc"] >= 0.75
    assert hasattr(model_a["scaler"], "mean_")
    assert model_a["train_size"] + model_a["test_size"] == len(features_df)
