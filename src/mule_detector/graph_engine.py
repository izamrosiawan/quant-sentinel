import networkx as nx
import numpy as np
import pandas as pd

RING_COLUMNS = [
    "ring_id",
    "ring_size",
    "members",
    "cycle_flow_min",
    "cycle_flow_total",
    "bottleneck_ratio",
]


def normalize_aml_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize IBM AML-Data or generic edge-list DataFrames to standard columns."""
    if df.empty:
        return pd.DataFrame(columns=["source", "target", "amount", "timestamp", "is_laundering"])

    if {"Account", "Account.1"}.issubset(df.columns):
        amount_col = "Amount Paid" if "Amount Paid" in df.columns else "Amount Received"
        out = pd.DataFrame(
            {
                "source": df["Account"].astype(str),
                "target": df["Account.1"].astype(str),
                "amount": pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0),
                "timestamp": df["Timestamp"].astype(str) if "Timestamp" in df.columns else "",
                "is_laundering": pd.to_numeric(df.get("Is Laundering", 0), errors="coerce").fillna(0).astype(int),
            }
        )
        return out

    out = pd.DataFrame(
        {
            "source": df["source"].astype(str),
            "target": df["target"].astype(str),
            "amount": pd.to_numeric(df["amount"], errors="coerce").fillna(0.0),
            "timestamp": df["timestamp"].astype(str) if "timestamp" in df.columns else "",
            "is_laundering": pd.to_numeric(df.get("is_laundering", 0), errors="coerce").fillna(0).astype(int),
        }
    )
    return out


def build_transaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Aggregate directed transfers into a weighted DiGraph."""
    norm = normalize_aml_transactions(df)
    graph = nx.DiGraph()
    if norm.empty:
        return graph

    valid = norm[(norm["amount"] > 0) & (norm["source"] != norm["target"])]
    agg = (
        valid.groupby(["source", "target"], as_index=False)
        .agg(total_amount=("amount", "sum"), tx_count=("amount", "count"))
    )

    for row in agg.itertuples(index=False):
        graph.add_edge(
            row.source,
            row.target,
            total_amount=float(row.total_amount),
            tx_count=int(row.tx_count),
        )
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

    rings: list[dict] = []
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
        return pd.DataFrame(
            columns=[
                "account",
                "in_degree",
                "out_degree",
                "in_amount",
                "out_amount",
                "flow_imbalance",
                "pagerank",
                "in_cycle_count",
            ]
        )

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
        imbalance = abs(in_amt - out_amt) / denom if denom > 0 else 0.0
        rows.append(
            {
                "account": n,
                "in_degree": int(graph.in_degree(n)),
                "out_degree": int(graph.out_degree(n)),
                "in_amount": float(in_amt),
                "out_amount": float(out_amt),
                "flow_imbalance": float(imbalance),
                "pagerank": float(pagerank.get(n, 0.0)),
                "in_cycle_count": int(cycle_counts[n]),
            }
        )

    return pd.DataFrame(rows)
