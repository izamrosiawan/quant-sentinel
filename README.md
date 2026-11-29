# quant-sentinel

Modular FinTech and financial anomaly detection monorepo built with reproducible data pipelines, SQL storage, and test-driven engineering.

## Architecture

```text
quant-sentinel/
├── src/
│   ├── config.py          # Shared config (SEED=42, SEC EDGAR headers, paths)
│   ├── insider_radar.py   # Phase 1: Form 4 XML parser, rolling cluster detector, SQLite store
│   ├── mule_detector.py   # Phase 2: NetworkX ring detector and anti-leakage risk classifier
│   ├── bull_bear_ai.py    # Phase 3: Grounded Bull vs. Bear multi-agent debate + Judge
│   ├── earnings_stress.py # Phase 4: Acoustic energy/spectral + transcript hedging stress index
│   └── inflation_ocr.py   # Phase 5: Receipt text/OCR parser + personal vs. official CPI spread
├── sql/                 # Portable DDL and indexing schemas
├── tests/               # Pytest suite (TDD red-to-green)
├── images/              # 300 DPI analytical figures
├── notebook.ipynb       # Exploratory and evaluation notebook
├── app.py               # Streamlit dashboard
└── requirements.txt
```

## Phase 1: Insider Cluster-Buy Radar

Detects concurrent open-market insider purchases (SEC Form 4 transaction code `P`) where at least `N` distinct insiders buy shares of the same ticker within a rolling `W`-day window.

- **Ingestion:** `src/insider_radar/edgar_client.py` fetches company submissions from `data.sec.gov` and parses raw Form 4 XML filings.
- **Detection:** `src/insider_radar/detector.py` filters non-purchase codes (`S`, `A`, `G`) and aggregates distinct insider clusters without overlapping duplicate windows.
- **Storage:** `src/insider_radar/store.py` + `sql/insider_radar.sql` enforce idempotent `UNIQUE` upserts and SQL pre-filtering.

![Insider Cluster-Buy Signal Overview](images/insider_cluster_overview.png)

## Phase 2: Money Mule Ring Detector

Maps directed payment transfers as a weighted graph to detect multi-hop laundering cycles (fraud rings) and score account-level risk without data leakage.

- **Graph Engine:** `src/mule_detector/graph_engine.py` normalizes `IBM/AML-Data` or edge-list CSVs, builds weighted `NetworkX` DiGraphs, extracts directed simple cycles (`3-6` hops), and computes node structural features (`in_degree`, `out_degree`, `flow_imbalance`, `pagerank`, `in_cycle_count`).
- **Anti-Leakage Classifier:** `src/mule_detector/model.py` performs `train_test_split` (`seed=42`) prior to fitting `StandardScaler` exclusively on `X_train`, then evaluates `LogisticRegression` on held-out test accounts.
- **SQL Schema:** `sql/mule_detector.sql` defines `aml_transactions` and `detected_mule_rings`.

![Detected Money Mule Rings](images/mule_ring_network.png)

## Phase 3: Bull vs. Bear AI Debate

Synthesizes opposing investment theses grounded strictly in `yfinance` fundamentals and recent SEC EDGAR filings (`10-K`, `10-Q`, `8-K`), scored by an impartial Judge agent.

- **Context Grounding:** `src/bull_bear_ai/context_builder.py` pulls live or cached metrics and SEC filing metadata.
- **Agents & Judge:** `src/bull_bear_ai/agents.py` supports Google AI Studio (`GeminiProvider` via `GEMINI_API_KEY`) and a zero-API-key `DeterministicRuleProvider` for reproducible testing.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
streamlit run app.py
```

## Roadmap

1. **Phase 1 (Implemented):** Insider Cluster-Buy Radar (`SEC EDGAR` -> `pandas` -> `SQLite/SQL`)
2. **Phase 2 (Implemented):** Money Mule Ring Detector (`NetworkX` + Anti-Leakage Graph Risk Classifier)
3. **Phase 3 (Implemented):** Bull vs. Bear AI Debate (Grounded Multi-Agent + Gemini API / Deterministic)
4. **Phase 4 (Implemented):** Earnings Call Stress Detector (Acoustic + Transcript Hedging Index)
5. **Phase 5 (Implemented):** Personal Inflation Tracker (Receipt Parser + Personal vs. Official CPI)
