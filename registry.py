"""
Hospital-OS Agent Registry & NIST Policy Gateway
Enforces RBAC Permissions & Audit Provenance (FHIR AuditEvent)
"""

import hashlib
import json
import sqlite3
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from config import DB_PATH, get_db

logger = logging.getLogger("agent_registry")

# Role & Scope Permission Matrix (NIST AI RMF Compliant)
ROLE_PERMISSIONS = {
    "DOCTOR": [
        "view_patient_records",
        "view_surgery_readiness",
        "approve_surgery_clearance",
        "review_cpt_adjustments",
        "trigger_claims_agent",
        "search_consented_reports",
        "create_prescription",
        "prescriber_confirm_rx",
        "submit_medicine",
        "view_drug_interactions",
        "manage_opd_queue",
    ],
    "ADMIN": [
        "view_command_center",
        "view_bottleneck_intelligence",
        "view_event_stream",
        "manage_claims_engine",
        "view_escalation_tickets",
        "trigger_claims_agent",
        "view_audit_trail",
        "verify_medicine",
        "prescriber_confirm_rx",
        "manage_opd_queue",
        "rebalance_opd_queue",
    ],
    "LAB_TECH": [
        "view_pending_lab_orders",
        "upload_lab_results",
        "emit_lab_ready_event",
        "trigger_claims_agent",
        "upload_patient_report",
    ],
    "PATIENT": [
        "view_my_claims",
        "interact_voice_agent_5b",
        "view_care_plan",
        "trigger_claims_agent",
        "upload_patient_report",
        "manage_my_consents",
        "view_my_audit_trail",
        "submit_medicine",
        "book_opd_token",
    ],
    "PHARMACIST": [
        "view_pharmacist_queue",
        "verify_prescription",
        "verify_medicine",
        "submit_medicine",
        "view_drug_interactions",
    ],
    "RECEPTIONIST": [
        "manage_opd_queue",
        "book_opd_token",
        "rebalance_opd_queue",
    ],
}

def init_audit_store():
    """Ensure fhir_audit_events table exists (hash-chained, tenant + patient tagged)."""
    try:
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fhir_audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                role TEXT NOT NULL,
                action TEXT NOT NULL,
                target_resource TEXT,
                status TEXT NOT NULL,
                reasoning TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        existing = {c[1] for c in cursor.execute("PRAGMA table_info(fhir_audit_events)").fetchall()}
        for name, ddl in (("patient_id", "TEXT"), ("tenant_id", "TEXT"), ("prev_hash", "TEXT"), ("hash", "TEXT")):
            if name not in existing:
                cursor.execute(f"ALTER TABLE fhir_audit_events ADD COLUMN {name} {ddl}")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_patient ON fhir_audit_events(patient_id)")
        # Append-only: block UPDATE/DELETE at the database level.
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON fhir_audit_events
            BEGIN SELECT RAISE(ABORT, 'fhir_audit_events is append-only'); END
        """)
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON fhir_audit_events
            BEGIN SELECT RAISE(ABORT, 'fhir_audit_events is append-only'); END
        """)
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Failed to initialize audit store: {e}")

# Initialize audit table on import
init_audit_store()

GENESIS_HASH = "0" * 64


def _event_hash(prev_hash: str, fields: Dict[str, Any]) -> str:
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()


def _hash_fields(agent_id, role, action, target_resource, status, reasoning, timestamp, patient_id, tenant_id):
    return {
        "agent_id": agent_id, "role": role, "action": action, "target_resource": target_resource,
        "status": status, "reasoning": reasoning, "timestamp": timestamp,
        "patient_id": patient_id, "tenant_id": tenant_id,
    }


def check_permission(agent_or_role: str, action: str) -> bool:
    """Verify if a role or agent has authorization for a specific action."""
    role_key = agent_or_role.upper()
    allowed_actions = ROLE_PERMISSIONS.get(role_key, [])
    return action in allowed_actions


def log_audit_event(
    agent_id: str,
    role: str,
    action: str,
    target_resource: str,
    status: str = "SUCCESS",
    reasoning: Optional[str] = None,
    patient_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Append a FHIR AuditEvent to the hash-chained, append-only audit store.
    Each row stores sha256(prev_hash + row) so any later edit breaks verify_audit_chain().
    """
    reasoning = reasoning or "Policy gatekeeper approved execution"
    timestamp = datetime.now(timezone.utc).isoformat()
    audit_entry = {
        "agent_id": agent_id, "role": role, "action": action, "target_resource": target_resource,
        "status": status, "reasoning": reasoning, "timestamp": timestamp,
        "patient_id": patient_id, "tenant_id": tenant_id,
    }
    conn = None
    try:
        conn = get_db()
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        last = conn.execute(
            "SELECT hash FROM fhir_audit_events WHERE hash IS NOT NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = last[0] if last else GENESIS_HASH
        row_hash = _event_hash(prev_hash, _hash_fields(agent_id, role, action, target_resource, status,
                                                       reasoning, timestamp, patient_id, tenant_id))
        cur = conn.execute(
            """
            INSERT INTO fhir_audit_events
            (agent_id, role, action, target_resource, status, reasoning, timestamp, patient_id, tenant_id, prev_hash, hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (agent_id, role, action, target_resource, status, reasoning, timestamp, patient_id, tenant_id, prev_hash, row_hash),
        )
        conn.execute("COMMIT")
        audit_entry["id"] = cur.lastrowid
        audit_entry["hash"] = row_hash
    except Exception as e:
        if conn is not None:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
        logger.error(f"Error writing AuditEvent: {e}")
    finally:
        if conn is not None:
            conn.close()

    logger.info(f"[AUDIT EVENT] {agent_id} ({role}) executed {action} -> {status}")
    return audit_entry


_AUDIT_COLS = "id, agent_id, role, action, target_resource, status, reasoning, timestamp, patient_id, tenant_id, hash"


def get_audit_trail(
    limit: int = 50,
    patient_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    target_like: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Fetch FHIR AuditEvents, optionally scoped to one patient, one tenant or one resource."""
    clauses, params = [], []
    if patient_id:
        clauses.append("patient_id = ?")
        params.append(patient_id)
    if tenant_id:
        clauses.append("(tenant_id = ? OR tenant_id IS NULL)")
        params.append(tenant_id)
    if target_like:
        clauses.append("(target_resource LIKE ? OR reasoning LIKE ?)")
        params.extend([f"%{target_like}%", f"%{target_like}%"])
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    try:
        conn = get_db()
        rows = conn.execute(
            f"SELECT {_AUDIT_COLS} FROM fhir_audit_events {where} ORDER BY id DESC LIMIT ?",
            (*params, max(1, min(int(limit), 1000))),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as e:
        logger.error(f"Failed to fetch audit trail: {e}")
        return []


def verify_audit_chain() -> Dict[str, Any]:
    """Recompute the hash chain; reports the first row whose hash or link does not match."""
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT id, agent_id, role, action, target_resource, status, reasoning, timestamp, "
            "patient_id, tenant_id, prev_hash, hash FROM fhir_audit_events WHERE hash IS NOT NULL ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()
    prev = GENESIS_HASH
    for r in rows:
        expected = _event_hash(r["prev_hash"], _hash_fields(r["agent_id"], r["role"], r["action"], r["target_resource"],
                                                           r["status"], r["reasoning"], r["timestamp"],
                                                           r["patient_id"], r["tenant_id"]))
        if r["prev_hash"] != prev or r["hash"] != expected:
            return {"valid": False, "checked": len(rows), "broken_at_id": r["id"]}
        prev = r["hash"]
    return {"valid": True, "checked": len(rows), "head_hash": prev}
