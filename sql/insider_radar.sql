CREATE TABLE IF NOT EXISTS insider_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    accession_number TEXT NOT NULL,
    cik TEXT NOT NULL,
    ticker TEXT NOT NULL,
    insider_name TEXT NOT NULL,
    role TEXT NOT NULL,
    transaction_date TEXT NOT NULL,
    transaction_code TEXT NOT NULL,
    shares REAL NOT NULL,
    price_per_share REAL NOT NULL,
    total_value_usd REAL NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(accession_number, insider_name, transaction_date, transaction_code, shares)
);

CREATE INDEX IF NOT EXISTS idx_insider_tx_ticker_date
    ON insider_transactions (ticker, transaction_date);
