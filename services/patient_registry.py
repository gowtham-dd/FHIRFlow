"""
Shared Patient Registry (single source of truth for identity + clinical context).

OPD tokens, consent requests, reports and prescriptions all reference `patients.id`.
SafeRx reads age, weight, allergies and current medicines from here instead of
asking the user to retype them (no silent defaults).
"""

import json
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from config import get_db

STAFF_ROLES = {"DOCTOR", "RECEPTIONIST", "PHARMACIST", "ADMIN", "LAB_TECH"}


def _parse_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        vals = raw
    else:
        text = str(raw).strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                vals = json.loads(text)
            except Exception:
                vals = text.strip("[]").split(",")
        else:
            vals = text.split(",")
    out = []
    for v in vals:
        s = str(v).strip().strip('"')
        if s and s.lower() not in {"none", "nil", "nkda", "n/a", "-"} and s not in out:
            out.append(s)
    return out


def age_from_dob(dob: Optional[str]) -> Optional[int]:
    if not dob:
        return None
    try:
        d = date.fromisoformat(str(dob)[:10])
    except ValueError:
        return None
    today = date.today()
    return today.year - d.year - ((today.month, today.day) < (d.month, d.day))


def _row_to_patient(r) -> Dict[str, Any]:
    keys = r.keys()
    name = f"{r['first_name']} {r['last_name']}".strip()
    return {
        "id": r["id"],
        "tenant_id": (r["tenant_id"] if "tenant_id" in keys else None) or "hosp_a",
        "name": name,
        "first_name": r["first_name"],
        "last_name": r["last_name"],
        "date_of_birth": r["date_of_birth"],
        "age": age_from_dob(r["date_of_birth"]),
        "gender": r["gender"],
        "phone": r["phone"],
        "weight_kg": r["weight_kg"] if "weight_kg" in keys else None,
        "allergies": _parse_list(r["allergies"]),
        # NULL/empty = never asked (unknown), "None" = patient confirmed no known allergies
        "allergies_recorded": bool(str(r["allergies"] or "").strip()),
        "current_meds": _parse_list(r["current_meds"] if "current_meds" in keys else None),
        "abha_id": r["abha_id"] if "abha_id" in keys else None,
        "primary_diagnosis": r["primary_diagnosis"],
    }


def get_patient(patient_id: str) -> Optional[Dict[str, Any]]:
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
    finally:
        conn.close()
    return _row_to_patient(row) if row else None


def require_patient(patient_id: str, tenant_id: Optional[str] = None) -> Dict[str, Any]:
    """Return the patient or raise LookupError (unknown) / PermissionError (other hospital)."""
    p = get_patient(patient_id)
    if not p:
        raise LookupError(f"Patient {patient_id} is not registered")
    if tenant_id and p["tenant_id"] != tenant_id:
        raise PermissionError(f"Patient {patient_id} is not registered at this hospital")
    return p


def can_view_patient(user: Dict[str, Any], patient: Dict[str, Any]) -> bool:
    role = str(user.get("role", "")).upper()
    if role == "PATIENT":
        return user.get("sub") == patient["id"]
    return role in STAFF_ROLES and (user.get("tenant_id") or "hosp_a") == patient["tenant_id"]


def list_patients(tenant_id: str, query: str = "", limit: int = 50) -> List[Dict[str, Any]]:
    q = f"%{query.strip()}%"
    conn = get_db()
    try:
        rows = conn.execute(
            """
            SELECT * FROM patients
            WHERE COALESCE(tenant_id, 'hosp_a') = ?
              AND (? = '%%' OR id LIKE ? OR first_name || ' ' || last_name LIKE ? OR COALESCE(phone, '') LIKE ?)
            ORDER BY first_name, last_name LIMIT ?
            """,
            (tenant_id, q, q, q, q, limit),
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_patient(r) for r in rows]


def register_patient(
    tenant_id: str,
    first_name: str,
    last_name: str,
    phone: Optional[str] = None,
    date_of_birth: Optional[str] = None,
    gender: Optional[str] = None,
    weight_kg: Optional[float] = None,
    allergies: Optional[List[str]] = None,
    current_meds: Optional[List[str]] = None,
    abha_id: Optional[str] = None,
    patient_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create or update a patient. An existing id must belong to the same hospital."""
    pid = patient_id or f"PAT-{uuid.uuid4().hex[:8].upper()}"
    if not first_name.strip():
        raise ValueError("first_name is required")
    if date_of_birth:
        date.fromisoformat(date_of_birth[:10])  # raises ValueError on bad dates
    existing = get_patient(pid)
    if existing and existing["tenant_id"] != tenant_id:
        raise PermissionError(f"Patient id {pid} belongs to another hospital")
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    try:
        if existing:
            conn.execute(
                """
                UPDATE patients SET first_name = ?, last_name = ?, phone = COALESCE(?, phone),
                    date_of_birth = COALESCE(?, date_of_birth), gender = COALESCE(?, gender),
                    weight_kg = COALESCE(?, weight_kg), allergies = COALESCE(?, allergies),
                    current_meds = COALESCE(?, current_meds), abha_id = COALESCE(?, abha_id), updated_at = ?
                WHERE id = ?
                """,
                (first_name, last_name, phone, date_of_birth, gender, weight_kg,
                 ", ".join(allergies) if allergies is not None else None,
                 json.dumps(current_meds) if current_meds is not None else None,
                 abha_id, now, pid),
            )
        else:
            conn.execute(
                """
                INSERT INTO patients (id, first_name, last_name, date_of_birth, gender, phone, allergies,
                                      tenant_id, weight_kg, current_meds, abha_id, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, first_name, last_name, date_of_birth, gender, phone, ", ".join(allergies or []),
                 tenant_id, weight_kg, json.dumps(current_meds or []), abha_id, now),
            )
        if abha_id:
            conn.execute(
                "INSERT OR IGNORE INTO patient_links (global_abha_id, tenant_id, local_patient_id) VALUES (?, ?, ?)",
                (abha_id, tenant_id, pid),
            )
        conn.commit()
    finally:
        conn.close()
    return get_patient(pid)


def update_clinical(
    patient_id: str,
    weight_kg: Optional[float] = None,
    allergies: Optional[List[str]] = None,
    current_meds: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if weight_kg is not None and not (0.5 <= float(weight_kg) <= 400):
        raise ValueError("weight_kg out of range")
    conn = get_db()
    try:
        conn.execute(
            """
            UPDATE patients SET weight_kg = COALESCE(?, weight_kg), allergies = COALESCE(?, allergies),
                current_meds = COALESCE(?, current_meds), updated_at = ?
            WHERE id = ?
            """,
            (weight_kg,
             ", ".join(allergies) if allergies is not None else None,
             json.dumps(current_meds) if current_meds is not None else None,
             datetime.now(timezone.utc).isoformat(), patient_id),
        )
        conn.commit()
    finally:
        conn.close()
    return get_patient(patient_id)


DEMO_PATIENTS = [
    # id, first, last, dob, gender, phone, allergies, weight, meds, abha
    ("pat001", "Robert", "Johnson", "1958-11-30", "M", "+91-9876500001", "Penicillin", 78.0, [], "ABHA-1001"),
    ("pat002", "Mary", "Smith", "1972-07-22", "F", "+91-9876500002", "Latex", 64.0, ["Warfarin"], "ABHA-1002"),
    ("pat003", "David", "Miller", "1965-03-15", "M", "+91-9876500003", "None", 82.0, [], None),
    ("pat004", "Aarav", "Sharma", "1984-02-11", "M", "+91-9876500004", "None", 70.0, [], None),
    ("pat005", "Priya", "Nair", "1991-09-05", "F", "+91-9876500005", "Sulfa", None, [], None),
    ("pat006", "Ananya", "Menon", "2018-05-10", "F", "+91-9876500006", "None", None, [], None),
]


def seed_demo_patients() -> None:
    """Make demo patients consistent across all modules (fills only empty clinical fields)."""
    conn = get_db()
    try:
        for pid, fn, ln, dob, g, phone, allergies, wt, meds, abha in DEMO_PATIENTS:
            conn.execute(
                """
                INSERT OR IGNORE INTO patients (id, first_name, last_name, date_of_birth, gender, phone, allergies,
                                                tenant_id, weight_kg, current_meds, abha_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'hosp_a', ?, ?, ?)
                """,
                (pid, fn, ln, dob, g, phone, allergies, wt, json.dumps(meds), abha),
            )
            conn.execute(
                """
                UPDATE patients SET first_name = ?, last_name = ?, tenant_id = COALESCE(tenant_id, 'hosp_a'),
                    weight_kg = COALESCE(weight_kg, ?),
                    allergies = CASE WHEN allergies IS NULL OR TRIM(allergies) = '' THEN ? ELSE allergies END,
                    current_meds = CASE WHEN current_meds IS NULL OR current_meds = '' OR current_meds = '[]'
                                        THEN ? ELSE current_meds END,
                    abha_id = COALESCE(abha_id, ?)
                WHERE id = ?
                """,
                (fn, ln, wt, allergies, json.dumps(meds), abha, pid),
            )
        conn.commit()
    finally:
        conn.close()
