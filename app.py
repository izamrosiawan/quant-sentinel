import pandas as pd
import streamlit as st

from src.common.config import DEFAULT_DB_PATH
from src.insider_radar.pipeline import run_insider_radar
from src.insider_radar.store import InsiderStore
from src.mule_detector.pipeline import run_mule_detector

st.set_page_config(
    page_title="Quant Sentinel",
    layout="wide",
)

st.markdown(
    """
    <style>
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        .stButton > button {
            background-color: #0F766E;
            color: #FFFFFF;
            border: 1px solid #0F766E;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Quant Sentinel")
st.caption("Modular financial anomaly detection and market intelligence pipeline.")

tab_radar, tab_mule, tab_roadmap = st.tabs(
    ["Insider Cluster-Buy Radar", "Money Mule Ring Detector", "Architecture Roadmap"]
)

with tab_radar:
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ticker_input = st.text_input(
            "Tickers (comma-separated for Live SEC EDGAR)",
            value="NVDA, AAPL, MSFT",
        )
    with col2:
        min_insiders = st.number_input("Min distinct insiders", min_value=2, max_value=10, value=3)
    with col3:
        window_days = st.number_input("Window (days)", min_value=3, max_value=60, value=14)

    btn_col1, btn_col2 = st.columns([1, 5])
    with btn_col1:
        run_demo = st.button("Run Demo Scan")
    with btn_col2:
        run_live = st.button("Scan Live SEC EDGAR")

    if run_demo:
        inserted, clusters = run_insider_radar(
            db_path=DEFAULT_DB_PATH,
            min_insiders=int(min_insiders),
            window_days=int(window_days),
            demo=True,
        )
        st.info(f"Demo scan complete. New filings stored: {inserted}.")
        st.dataframe(clusters, use_container_width=True, hide_index=True)
    elif run_live:
        tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
        with st.spinner("Fetching SEC EDGAR Form 4 filings..."):
            inserted, clusters = run_insider_radar(
                tickers=tickers,
                db_path=DEFAULT_DB_PATH,
                min_insiders=int(min_insiders),
                window_days=int(window_days),
                demo=False,
            )
        st.info(f"Live scan complete. New filings stored: {inserted}.")
        st.dataframe(clusters, use_container_width=True, hide_index=True)

    store = InsiderStore(DEFAULT_DB_PATH)
    store.init_schema()
    stored_tx = store.load_transactions()
    store.close()
    if not stored_tx.empty:
        st.subheader("Stored Form 4 Transactions")
        st.dataframe(stored_tx, use_container_width=True, hide_index=True)

with tab_mule:
    m_col1, m_col2, m_col3 = st.columns([2, 1, 1])
    with m_col1:
        uploaded_csv = st.file_uploader("Upload AML CSV (IBM AML-Data or source/target/amount)", type=["csv"])
    with m_col2:
        min_cycle = st.number_input("Min ring size", min_value=3, max_value=8, value=3)
    with m_col3:
        max_cycle = st.number_input("Max ring size", min_value=3, max_value=8, value=6)

    if st.button("Analyze Transaction Graph"):
        input_df = pd.read_csv(uploaded_csv) if uploaded_csv is not None else None
        result = run_mule_detector(
            df=input_df,
            min_cycle_len=int(min_cycle),
            max_cycle_len=int(max_cycle),
        )
        metrics = result["metrics"]
        if metrics:
            k1, k2, k3 = st.columns(3)
            k1.metric("ROC-AUC (Test)", f"{metrics['roc_auc']:.3f}")
            k2.metric("PR-AUC (Test)", f"{metrics['pr_auc']:.3f}")
            k3.metric("F1 Score", f"{metrics['f1']:.3f}")

        st.subheader("Detected Money Mule Rings")
        st.dataframe(result["rings"], use_container_width=True, hide_index=True)

        st.subheader("Account Graph Risk Features")
        st.dataframe(
            result["node_features"].sort_values("in_cycle_count", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

with tab_roadmap:
    st.markdown(
        """
        - **Phase 1 (Implemented):** Insider Cluster-Buy Radar (`SEC EDGAR Form 4` -> `pandas` -> `SQLite/SQL`)
        - **Phase 2 (Implemented):** Money Mule Ring Detector (`NetworkX` + Anti-Leakage Graph Risk Classifier)
        - **Phase 3 (Planned):** Bull vs. Bear AI Debate, Earnings Call Stress Detector, Personal Inflation Tracker
        """
    )
