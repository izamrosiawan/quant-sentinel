import pandas as pd
import streamlit as st

from src.common.config import DEFAULT_DB_PATH
from src.bull_bear_ai.pipeline import run_debate_pipeline
from src.earnings_stress.pipeline import run_earnings_stress_pipeline
from src.inflation_ocr.pipeline import run_inflation_pipeline
from src.inflation_ocr.receipt_parser import parse_receipt_text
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

tab_radar, tab_mule, tab_debate, tab_stress, tab_inflation, tab_roadmap = st.tabs(
    [
        "Insider Cluster-Buy Radar",
        "Money Mule Ring Detector",
        "Bull vs. Bear AI Debate",
        "Earnings Call Stress",
        "Personal Inflation Tracker",
        "Architecture Roadmap",
    ]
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

with tab_debate:
    d_col1, d_col2, d_col3 = st.columns([1, 2, 1])
    with d_col1:
        debate_ticker = st.text_input("Ticker", value="NVDA")
    with d_col2:
        gemini_key = st.text_input("Gemini API Key (optional, blank = deterministic)", type="password")
    with d_col3:
        use_live_debate = st.checkbox("Use Live SEC + yfinance", value=False)

    if st.button("Run Bull vs. Bear Debate"):
        res = run_debate_pipeline(
            ticker=debate_ticker.strip().upper() or "NVDA",
            demo=not use_live_debate,
            gemini_api_key=gemini_key.strip() or None,
        )
        verdict = res["verdict"]
        v1, v2, v3 = st.columns(3)
        v1.metric("Verdict", verdict.winner)
        v2.metric("Bull Score", verdict.bull_score)
        v3.metric("Bear Score", verdict.bear_score)
        st.info(verdict.rationale)

        b_col, r_col = st.columns(2)
        with b_col:
            st.subheader("Bull Case")
            st.write(res["bull"].thesis)
            for pt in res["bull"].points:
                st.write(f"- {pt}")
        with r_col:
            st.subheader("Bear Case")
            st.write(res["bear"].thesis)
            for pt in res["bear"].points:
                st.write(f"- {pt}")

        with st.expander("Grounded Evidence Context"):
            st.text(res["context"]["summary_text"])

with tab_stress:
    if st.button("Run Earnings Stress Demo"):
        stress_res = run_earnings_stress_pipeline()
        st.metric("Stress vs. Next-Day Return Correlation", f"{stress_res['correlation']:.3f}")
        st.dataframe(stress_res["events"], use_container_width=True, hide_index=True)

with tab_inflation:
    cpi_pct = st.number_input("Official CPI (%)", min_value=0.0, max_value=25.0, value=3.2, step=0.1)
    receipt_text = st.text_area(
        "Optional: Paste Current Receipt Text (leave blank for demo basket)",
        height=120,
    )
    if st.button("Compute Personal Inflation"):
        if receipt_text.strip():
            parsed = parse_receipt_text(receipt_text)
            curr_df = pd.DataFrame(parsed)
            inf_res = run_inflation_pipeline(
                baseline_df=curr_df.assign(price=curr_df["price"] * 0.92),
                current_df=curr_df,
                official_cpi_rate=cpi_pct / 100.0,
            )
        else:
            inf_res = run_inflation_pipeline(official_cpi_rate=cpi_pct / 100.0)

        comp = inf_res["comparison"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Personal Inflation", f"{comp['personal_pct']:.2f}%")
        c2.metric("Official CPI", f"{comp['official_cpi_pct']:.2f}%")
        c3.metric("Spread (pp)", f"{comp['spread_pp']:+.2f}", delta=comp["status"])
        st.dataframe(inf_res["item_deltas"], use_container_width=True, hide_index=True)

with tab_roadmap:
    st.markdown(
        """
        - **Phase 1 (Implemented):** Insider Cluster-Buy Radar (`SEC EDGAR Form 4` -> `pandas` -> `SQLite/SQL`)
        - **Phase 2 (Implemented):** Money Mule Ring Detector (`NetworkX` + Anti-Leakage Graph Risk Classifier)
        - **Phase 3 (Implemented):** Bull vs. Bear AI Debate (SEC + `yfinance` grounded multi-agent + Gemini API / Deterministic)
        - **Phase 4 (Implemented):** Earnings Call Stress Detector (Acoustic RMS/Spectral + Transcript Hedging)
        - **Phase 5 (Implemented):** Personal Inflation Tracker (Receipt OCR Parser + Personal vs. Official CPI)
        """
    )
