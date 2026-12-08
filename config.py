"""
Centralized Configuration and SQLite Connection Manager for FHIRFlow 2.0.
Provides single-source DB_PATH, WAL-mode SQLite connections, and JWT settings.
"""

import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = os.getenv("FHIRFLOW_DB_PATH", str(BASE_DIR / "data" / "claims.db"))
UPLOAD_DIR = Path(os.getenv("FHIRFLOW_UPLOAD_DIR", str(BASE_DIR / "uploads")))

# development | production. Production refuses insecure defaults.
FHIRFLOW_ENV = os.getenv("FHIRFLOW_ENV", "development").lower()
IS_PRODUCTION = FHIRFLOW_ENV == "production"

_DEFAULT_JWT_SECRET = "fhirflow-dev-secret-change-in-prod"
JWT_SECRET = os.getenv("FHIRFLOW_JWT_SECRET", _DEFAULT_JWT_SECRET)
if JWT_SECRET == _DEFAULT_JWT_SECRET or len(JWT_SECRET) < 32:
    if IS_PRODUCTION:
        raise RuntimeError("FHIRFLOW_JWT_SECRET must be set to a random value of 32+ characters in production.")
    logging.getLogger("config").warning("Using development JWT secret. Set FHIRFLOW_JWT_SECRET before deploying.")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = int(os.getenv("FHIRFLOW_JWT_EXPIRY_MINUTES", "480"))

# Browser origins allowed to call the API (comma-separated).
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("FHIRFLOW_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001").split(",")
    if o.strip()
]

# Seed demo patients, doctors, queue and records at startup (disable in production).
DEMO_SEED = os.getenv("FHIRFLOW_DEMO_SEED", "0" if IS_PRODUCTION else "1") == "1"
# Development connector key for tenant hosp_a (HMS plug-in). Never used in production.
DEV_CONNECTOR_KEY = os.getenv("FHIRFLOW_DEV_CONNECTOR_KEY", "" if IS_PRODUCTION else "dev-hosp-a-connector-key")

# Hospital local time (OPD queues reset daily on this clock). Default IST (+05:30).
LOCAL_TZ = timezone(timedelta(minutes=int(os.getenv("FHIRFLOW_TZ_OFFSET_MINUTES", "330"))))


def local_now() -> datetime:
    return datetime.now(LOCAL_TZ)


def local_today() -> str:
    return local_now().date().isoformat()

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

