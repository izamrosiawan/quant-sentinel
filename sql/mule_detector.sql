CREATE TABLE IF NOT EXISTS aml_transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    amount REAL NOT NULL,
    timestamp TEXT NOT NULL,
    is_laundering INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS detected_mule_rings (
    ring_id TEXT PRIMARY KEY,
    ring_size INTEGER NOT NULL,
    members TEXT NOT NULL,
    cycle_flow_min REAL NOT NULL,
    cycle_flow_total REAL NOT NULL,
    detected_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_aml_source_target
    ON aml_transactions (source, target);
