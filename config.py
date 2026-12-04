"""
Centralized Configuration and SQLite Connection Manager for FHIRFlow 2.0.
Provides single-source DB_PATH, WAL-mode SQLite connections, and JWT settings.
"""

import os
import sqlite3
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = os.getenv("FHIRFLOW_DB_PATH", str(BASE_DIR / "data" / "claims.db"))

JWT_SECRET = os.getenv("FHIRFLOW_JWT_SECRET", "fhirflow-dev-secret-change-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = int(os.getenv("FHIRFLOW_JWT_EXPIRY_MINUTES", "480"))

OCR_CONFIDENCE_THRESHOLD = float(os.getenv("FHIRFLOW_OCR_CONFIDENCE_THRESHOLD", "0.90"))
GEMINI_OCR_MODEL = os.getenv("GEMINI_OCR_MODEL", "gemini-3.8-flash")
SAFERX_KB_VERSION = os.getenv("SAFERX_KB_VERSION", "kb-2026.1")
OPD_REBALANCE_DELAY_MINS = int(os.getenv("FHIRFLOW_OPD_REBALANCE_DELAY_MINS", "15"))


def get_db(db_path: str | None = None) -> sqlite3.Connection:
    """Return a SQLite connection configured with WAL mode and busy_timeout."""
    target = db_path or DB_PATH
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn

