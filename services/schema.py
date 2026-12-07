"""
FHIRFlow 2.0 schema extensions (idempotent migrations).

Adds the shared clinical spine on top of the base tables created in database.init_db():
- patients        -> single patient registry used by OPD, Consent Exchange and SafeRx
- encounters      -> one OPD visit linking token -> consent -> prescription
- consent_requests, opd_rebalance_proposals, connector_keys, tenant_modules
- tenant / encounter columns and a hash-chained audit trail
"""

import sqlite3
from typing import Iterable, Tuple


def _add_columns(cur: sqlite3.Cursor, table: str, cols: Iterable[Tuple[str, str]]) -> None:
    existing = {c[1] for c in cur.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, ddl in cols:
        if name not in existing:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def apply(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()

    _add_columns(cur, "patients", [
        ("tenant_id", "TEXT DEFAULT 'hosp_a'"),
        ("weight_kg", "REAL"),
        ("current_meds", "TEXT DEFAULT '[]'"),
        ("abha_id", "TEXT"),
        ("updated_at", "TEXT"),
    ])
    _add_columns(cur, "opd_tokens", [
        ("tenant_id", "TEXT DEFAULT 'hosp_a'"),
        ("queue_date", "TEXT"),
        ("encounter_id", "TEXT"),
        ("issued_by", "TEXT"),
    ])
    _add_columns(cur, "doctor_opd_state", [
        ("tenant_id", "TEXT DEFAULT 'hosp_a'"),
        ("doctor_name", "TEXT"),
    ])
    _add_columns(cur, "opd_etl_records", [("validated", "INTEGER DEFAULT 1")])
    _add_columns(cur, "prescriptions", [
        ("tenant_id", "TEXT DEFAULT 'hosp_a'"),
        ("encounter_id", "TEXT"),
        ("uploaded_by", "TEXT"),
        ("dispensed_by", "TEXT"),
        ("dispensed_at", "TEXT"),
        ("override_notes", "TEXT"),
    ])
    _add_columns(cur, "patient_reports", [
        ("file_stored_path", "TEXT"),
        ("mime_type", "TEXT"),
    ])
    _add_columns(cur, "consents", [
        ("consent_type", "TEXT DEFAULT 'STANDARD'"),
        ("request_id", "TEXT"),
        ("reason", "TEXT"),
        ("reviewed_by", "TEXT"),
        ("reviewed_at", "TEXT"),
    ])

    cur.execute("""
        CREATE TABLE IF NOT EXISTS encounters (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            token_id TEXT,
            status TEXT NOT NULL DEFAULT 'OPEN',
            opened_at TEXT NOT NULL,
            closed_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS consent_requests (
            id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            requester_id TEXT NOT NULL,
            requester_role TEXT NOT NULL,
            requester_name TEXT,
            requester_tenant TEXT,
            encounter_id TEXT,
            purpose TEXT NOT NULL,
            duration_hours INTEGER NOT NULL DEFAULT 24,
            status TEXT NOT NULL DEFAULT 'PENDING',
            consent_id TEXT,
            created_at TEXT NOT NULL,
            decided_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS opd_rebalance_proposals (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            from_doctor_id TEXT NOT NULL,
            to_doctor_id TEXT NOT NULL,
            delay_mins INTEGER NOT NULL,
            token_ids_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'PENDING',
            created_at TEXT NOT NULL,
            decided_by TEXT,
            decided_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS connector_keys (
            key_hash TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            label TEXT,
            active INTEGER DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS tenant_modules (
            tenant_id TEXT NOT NULL,
            module TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            updated_by TEXT,
            updated_at TEXT,
            PRIMARY KEY (tenant_id, module)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS rx_scanner_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rx_id TEXT NOT NULL,
            item_index INTEGER NOT NULL,
            field TEXT NOT NULL,
            scanned_value TEXT,
            corrected_value TEXT,
            confidence REAL,
            was_corrected INTEGER NOT NULL,
            actor_id TEXT,
            actor_role TEXT,
            created_at TEXT
        )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_tokens_day ON opd_tokens(tenant_id, queue_date, doctor_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_rx_patient ON prescriptions(patient_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_reports_patient ON patient_reports(patient_id)")
    conn.commit()
