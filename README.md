# quant-sentinel

Modular FinTech and financial anomaly detection monorepo built with reproducible data pipelines (`seed=42`), SQLite/SQL persistence, anti-leakage ML, and test-driven engineering (`17/17` pytest passing).

## System Architecture

```mermaid
flowchart LR
    A["SEC EDGAR & yfinance"] --> B["src/insider_radar.py"]
    A --> D["src/bull_bear_ai.py"]
    C["IBM AML-Data / CSV"] --> E["src/mule_detector.py"]
    F["Earnings Audio & Transcripts"] --> G["src/earnings_stress.py"]
    H["Receipt OCR & BLS CPI"] --> I["src/inflation_ocr.py"]
    B --> J[("SQLite / SQL")]
    E --> J
    B & D & E & G & I --> K["Streamlit Dashboard (app.py)"]
```

```text
quant-sentinel/
├── src/
│   ├── config.py          # Shared config (SEED=42, SEC EDGAR headers, paths)
│   ├── insider_radar.py   # Module 1: Form 4 XML parser, rolling cluster detector, SQLite store
│   ├── mule_detector.py   # Module 2: NetworkX ring detector and anti-leakage risk classifier
│   ├── bull_bear_ai.py    # Module 3: Grounded Bull vs. Bear multi-agent debate + Judge
│   ├── earnings_stress.py # Module 4: Acoustic energy/spectral + transcript hedging stress index
│   └── inflation_ocr.py   # Module 5: Receipt text/OCR parser + personal vs. official CPI spread
├── sql/                   # Portable DDL and indexing schemas
├── tests/                 # Pytest suite (TDD red-to-green, 17 passed)
├── images/                # 300 DPI analytical figures
├── notebook.ipynb         # Exploratory notebook
├── app.py                 # Unified 5-tab Streamlit dashboard
└── requirements.txt
```

## Module Overview & Verified Baseline (`seed=42`)

| # | Module | Core Stack | Key Output / Baseline Metric |
|---|---|---|---|
| 1 | **Insider Cluster-Buy Radar** | `SEC EDGAR API`, `pandas`, `SQLite` | Detects 3+ distinct insiders buying within 14 days (demo: 2 clusters `CRWD`, `NVDA`) |
| 2 | **Money Mule Ring Detector** | `NetworkX`, `scikit-learn` | Directed cycle detection (`3-6` hops) + anti-leakage classifier (`ROC-AUC: 1.000`) |
| 3 | **Bull vs. Bear AI Debate** | `yfinance`, `SEC EDGAR`, `Gemini API` | Grounded 3-agent thesis & judge scoring (live Gemini or deterministic fallback) |
| 4 | **Earnings Call Stress Detector** | `NumPy FFT`, `pandas` | Acoustic + hedging stress index (`0-100`) vs. next-day return (`r = -0.805`) |
| 5 | **Personal Inflation Tracker** | `Regex / Tesseract OCR`, `BLS API` | Personal basket inflation (`10.52%`) vs. Official CPI (`3.20%`, `+7.32 pp`) |

---

## Visual Showcase (300 DPI)

### 1. Insider Cluster-Buy Radar
Filters SEC Form 4 open-market purchases (`P`), enforces idempotent SQLite upserts, and flags concurrent distinct-insider accumulation.

![Insider Cluster-Buy Signal Overview](images/insider_cluster_overview.png)

### 2. Money Mule Ring Detector
Maps payment transfers as weighted directed graphs to isolate laundering cycles and trains an account-level risk classifier with `StandardScaler` fit exclusively on `X_train`.

![Detected Money Mule Rings](images/mule_ring_network.png)

### 3. Bull vs. Bear AI Debate
Grounds opposing Bull and Bear arguments in `yfinance` fundamentals and recent `10-K` / `10-Q` / `8-K` filings before scoring via an impartial Judge.

![Bull vs. Bear AI Debate Scorecard](images/bull_bear_scorecard.png)

### 4. Earnings Call Stress Detector
Combines acoustic energy variance and spectral centroid with transcript hedging density into a composite stress score correlated against post-earnings returns.

![Earnings Call Stress vs. Next-Day Return](images/earnings_stress_correlation.png)

### 5. Personal Inflation Tracker
Parses grocery receipt line items and measures personal basket price drift against official CPI benchmarks.

![Personal Basket Inflation vs. Official CPI](images/personal_inflation_spread.png)

---

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
streamlit run app.py
```

Optional environment variables:
- `GEMINI_API_KEY`: enables live Google AI Studio (Gemini) reasoning in Module 3.
- `SEC_USER_AGENT`: custom `User-Agent` string for live SEC EDGAR requests.
