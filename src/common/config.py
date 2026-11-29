import os
from pathlib import Path

SEED = 42
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
IMAGES_DIR = ROOT_DIR / "images"
SQL_DIR = ROOT_DIR / "sql"
DEFAULT_DB_PATH = DATA_DIR / "quant_sentinel.db"

SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "QuantSentinelResearch contact@example.com",
)
