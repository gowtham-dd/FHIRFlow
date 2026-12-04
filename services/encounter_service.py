"""
Encounter = one OPD visit. Links the queue token (PSID-01), the consent request and
consented records (PSID-03) and the prescriptions written in that visit (PSID-02).
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import get_db
import registry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_encounter(encounter_id: str) -> Optional[Dict[str, Any]]:
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM encounters WHERE id = ?", (encounter_id,)).fetchone()
    finally:
        conn.close()
    return dict(row) if row else None


def open_encounter(tenant_id: str, patient_id: str, doctor_id: str, token_id: Optional[str] = None) -> Dict[str, Any]:
    """Open (or return the already-open) encounter for this token / patient-doctor pair."""
    conn = get_db()
    try:
        if token_id:
            row = conn.execute("SELECT * FROM encounters WHERE token_id = ?", (token_id,)).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM encounters WHERE patient_id = ? AND doctor_id = ? AND status = 'OPEN' AND token_id IS NULL",
                (patient_id, doctor_id),
            ).fetchone()
        if row:
            return dict(row)
        eid = f"ENC-{uuid.uuid4().hex[:8].upper()}"
        conn.execute(
            "INSERT INTO encounters (id, tenant_id, patient_id, doctor_id, token_id, status, opened_at) VALUES (?, ?, ?, ?, ?, 'OPEN', ?)",
            (eid, tenant_id, patient_id, doctor_id, token_id, _now()),
        )
        if token_id:
            conn.execute("UPDATE opd_tokens SET encounter_id = ? WHERE id = ?", (eid, token_id))
        conn.commit()
        row = conn.execute("SELECT * FROM encounters WHERE id = ?", (eid,)).fetchone()
    finally:
        conn.close()
    registry.log_audit_event(
        agent_id=doctor_id, role="DOCTOR", action="ENCOUNTER_OPENED", target_resource=f"Encounter/{eid}",
        status="SUCCESS", reasoning=f"Visit opened for {patient_id} (token {token_id or 'none'})",
        patient_id=patient_id, tenant_id=tenant_id,
    )
    return dict(row)


def close_for_token(token_id: str) -> None:
    conn = get_db()
    try:
        conn.execute(
            "UPDATE encounters SET status = 'CLOSED', closed_at = ? WHERE token_id = ? AND status = 'OPEN'",
            (_now(), token_id),
        )
        conn.commit()
    finally:
        conn.close()


def close_encounter(encounter_id: str) -> Dict[str, Any]:
    conn = get_db()
    try:
        conn.execute(
            "UPDATE encounters SET status = 'CLOSED', closed_at = COALESCE(closed_at, ?) WHERE id = ?",
            (_now(), encounter_id),
        )
        conn.commit()
    finally:
        conn.close()
    return get_encounter(encounter_id)


def list_for_doctor(doctor_id: str, status: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        if status:
            rows = conn.execute(
                "SELECT * FROM encounters WHERE doctor_id = ? AND status = ? ORDER BY opened_at DESC LIMIT ?",
                (doctor_id, status, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM encounters WHERE doctor_id = ? ORDER BY opened_at DESC LIMIT ?",
                (doctor_id, limit),
            ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def assert_doctor_owns(encounter: Dict[str, Any], user: Dict[str, Any]) -> None:
    role = str(user.get("role", "")).upper()
    if role == "DOCTOR" and encounter["doctor_id"] != user.get("sub"):
        raise PermissionError("This visit belongs to another doctor")
    if role not in {"DOCTOR", "ADMIN"}:
        raise PermissionError("Only the treating doctor can open this visit")
    if (user.get("tenant_id") or "hosp_a") != encounter["tenant_id"]:
        raise PermissionError("Visit belongs to another hospital")
