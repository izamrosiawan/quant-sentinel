import pandas as pd

CLUSTER_COLUMNS = [
    "ticker",
    "distinct_insiders",
    "tx_count",
    "total_shares",
    "total_value_usd",
    "window_start",
    "window_end",
    "insiders",
]


def filter_open_market_buys(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only open-market purchases (Form 4 code P) with positive shares and value."""
    if df.empty:
        return df.copy()

    mask = (
        df["transaction_code"].astype(str).str.upper().eq("P")
        & (pd.to_numeric(df["shares"], errors="coerce").fillna(0) > 0)
        & (pd.to_numeric(df["total_value_usd"], errors="coerce").fillna(0) > 0)
    )
    return df.loc[mask].copy()


def detect_cluster_buys(
    df: pd.DataFrame,
    min_insiders: int = 3,
    window_days: int = 14,
) -> pd.DataFrame:
    """Identify ticker windows where distinct insiders buy concurrently."""
    buys = filter_open_market_buys(df)
    if buys.empty:
        return pd.DataFrame(columns=CLUSTER_COLUMNS)

    buys["tx_dt"] = pd.to_datetime(buys["transaction_date"], errors="coerce")
    buys = buys.dropna(subset=["tx_dt"]).sort_values(["ticker", "tx_dt"])
    if buys.empty:
        return pd.DataFrame(columns=CLUSTER_COLUMNS)

    delta = pd.Timedelta(days=window_days)
    clusters: list[dict] = []

    for ticker, grp in buys.groupby("ticker", sort=True):
        grp = grp.reset_index(drop=True)
        dates = grp["tx_dt"].to_numpy()
        active_until: pd.Timestamp | None = None

        for idx, start_dt in enumerate(dates):
            end_limit = pd.Timestamp(start_dt) + delta
            window_slice = grp[(grp["tx_dt"] >= start_dt) & (grp["tx_dt"] <= end_limit)]
            distinct_names = sorted(window_slice["insider_name"].dropna().unique().tolist())

            if len(distinct_names) < min_insiders:
                continue

            win_start = window_slice["tx_dt"].min()
            win_end = window_slice["tx_dt"].max()

            # Skip overlapping sub-windows already captured by an earlier anchor date.
            if active_until is not None and win_start <= active_until:
                continue

            clusters.append(
                {
                    "ticker": ticker,
                    "distinct_insiders": len(distinct_names),
                    "tx_count": int(len(window_slice)),
                    "total_shares": float(window_slice["shares"].sum()),
                    "total_value_usd": float(window_slice["total_value_usd"].sum()),
                    "window_start": win_start.strftime("%Y-%m-%d"),
                    "window_end": win_end.strftime("%Y-%m-%d"),
                    "insiders": ", ".join(distinct_names),
                }
            )
            active_until = win_end

    if not clusters:
        return pd.DataFrame(columns=CLUSTER_COLUMNS)

    return pd.DataFrame(clusters).sort_values(
        ["distinct_insiders", "total_value_usd"],
        ascending=[False, False],
    ).reset_index(drop=True)
