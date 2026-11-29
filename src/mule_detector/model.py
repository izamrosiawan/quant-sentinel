from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.common.config import SEED

FEATURE_COLUMNS = [
    "in_degree",
    "out_degree",
    "in_amount",
    "out_amount",
    "flow_imbalance",
    "pagerank",
    "in_cycle_count",
]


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
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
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
