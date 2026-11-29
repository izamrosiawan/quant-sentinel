# quant-sentinel

Modular FinTech and financial anomaly detection monorepo built with reproducible data pipelines, SQL storage, and test-driven engineering.

## Architecture

```text
quant-sentinel/
├── src/
│   ├── common/          # Shared config (SEED=42, SEC EDGAR headers, paths)
│   └── insider_radar/   # Phase 1: Form 4 XML parser, rolling cluster detector, SQLite store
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

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
streamlit run app.py
```

## Roadmap

1. **Phase 1 (Implemented):** Insider Cluster-Buy Radar (`SEC EDGAR` -> `pandas` -> `SQLite/SQL`)
2. **Phase 2 (Planned):** Money Mule Ring Detector (`IBM/AML-Data` + `NetworkX` + `PyTorch Geometric`)
3. **Phase 3 (Planned):** Bull vs. Bear AI Debate, Earnings Call Stress Detector, Personal Inflation Tracker
