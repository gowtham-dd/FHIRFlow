"""
PSID-03: Consent-Based Patient Record Exchange Service.
Handles report upload, auto-generated clinical summaries, FTS5 search,
deterministic time-limited/report-scoped consent checks, FHIR R4 mapping,
and immutable AuditEvent logging.
"""

import base64
import json
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage

from ats_guardrails import ATSGuardrails
from auth import get_user
from config import GEMINI_OCR_MODEL, UPLOAD_DIR, get_db
from llm_provider import get_api_key, get_llm
from pii_anonymizer import PIIAnonymizer
import registry
from services import patient_registry
from services.notification_gateway import send_patient_alert


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def extract_report_text_from_image(image_bytes: bytes, mime_type: str = "image/png") -> str:
    """Use LangChain ChatGoogleGenerativeAI (gemini-3.8-flash) multimodal to OCR scanned lab/medical reports."""
    api_key = get_api_key()
    if api_key and image_bytes:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_OCR_MODEL,
                temperature=0.0,
                api_key=api_key,
                max_retries=2,
            )
            b64_img = base64.b64encode(image_bytes).decode("ascii")
            msg = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": "Extract all clinical findings, test names, values, units, and impressions from this medical report image as plain text.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}},
                ]
            )
            res = llm.invoke([msg])
            text = res.content if isinstance(res.content, str) else str(res.content)
            if text.strip():
                return text.strip()
        except Exception:
            pass
    return "Scanned medical report image uploaded (offline OCR fallback — attach notes or configure GEMINI_API_KEY)."


def generate_report_summary(title: str, report_type: str, raw_text: str) -> Dict[str, str]:
    """
    Generate a concise 2-sentence clinical summary and searchable keywords.
    Runs ATSGuardrails and PIIAnonymizer before calling Google Gemini.
    """
    cleaned = " ".join((raw_text or "").split())
    if cleaned:
        is_threat, threat_type, reason = ATSGuardrails.inspect_prompt(cleaned)
        if is_threat:
            raise ValueError(f"Blocked by ATS Guardrails ({threat_type}): {reason}")

    anonymized_text, _ = PIIAnonymizer.anonymize_text(cleaned)
    llm = get_llm(temperature=0.1, max_tokens=220)
    if llm and anonymized_text:
        try:
            prompt = (
                "Summarize this medical report in at most 2 concise clinical sentences "
                "for a doctor, and list 5-8 comma-separated clinical search keywords.\n"
                f"Title: {title}\nType: {report_type}\nContent:\n{anonymized_text[:3000]}\n\n"
                "Return JSON only: {\"summary\": \"...\", \"keywords\": \"k1, k2, ...\"}"
            )
            res = llm.invoke(prompt)
            match = re.search(r"\{.*\}", res.content, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                summary = str(parsed.get("summary", "")).strip()
                keywords = str(parsed.get("keywords", "")).strip()
                if summary:
                    return {"summary": summary, "keywords": keywords or report_type.lower()}
        except Exception:
            pass

    # Deterministic offline fallback (using anonymized text)
    snippet = anonymized_text[:220] + ("..." if len(anonymized_text) > 220 else "")
    if not snippet:
        snippet = f"{report_type} report '{title}' uploaded for clinical review."
    tokens = re.findall(r"[A-Za-z0-9\-]{3,}", f"{title} {report_type} {anonymized_text[:500]}")
    stop = {"the", "and", "for", "with", "this", "that", "from", "patient", "report"}
    uniq: List[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in stop and low not in uniq:
            uniq.append(low)
        if len(uniq) >= 8:
            break
    return {
        "summary": snippet,
        "keywords": ", ".join(uniq) if uniq else report_type.lower(),
    }


def _build_fhir_diagnostic_report(
    report_id: str,
    patient_id: str,
    report_type: str,
    title: str,
    summary: str,
    created_at: str,
) -> Dict[str, Any]:
    return {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "status": "final",
        "category": [{"text": report_type}],
        "code": {"text": title},
        "subject": {"reference": f"Patient/{patient_id}"},
        "effectiveDateTime": created_at,
        "conclusion": summary,
    }


REPORT_FILE_DIR = UPLOAD_DIR / "reports"
_ALLOWED_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".txt"}


def _store_report_file(report_id: str, filename: str, data: bytes) -> Optional[str]:
    """Persist the original report file so permitted viewers can open the real document."""
    ext = Path(filename or "").suffix.lower()
    if ext not in _ALLOWED_EXT or not data:
        return None
    REPORT_FILE_DIR.mkdir(parents=True, exist_ok=True)
    dest = REPORT_FILE_DIR / f"{report_id}{ext}"
    dest.write_bytes(data)
    return str(dest)


def upload_patient_report(
    patient_id: str,
    uploaded_by_id: str,
    uploaded_by_role: str,
    report_type: str,
    title: str,
    raw_text: str,
    file_path: Optional[str] = None,
    tenant_id: str = "hosp_a",
    file_bytes: Optional[bytes] = None,
    mime_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Store a report for a registered patient, auto-summarize, index in FTS5, keep the original file, audit."""
    patient = patient_registry.get_patient(patient_id)
    if not patient:
        raise ValueError(f"Patient {patient_id} is not registered")
    if uploaded_by_role.upper() != "PATIENT" and patient["tenant_id"] != tenant_id:
        raise PermissionError("Staff can only upload reports for patients registered at their hospital")

    report_id = f"RPT-{uuid.uuid4().hex[:8].upper()}"
    created_at = _utc_now().isoformat()
    meta = generate_report_summary(title=title, report_type=report_type, raw_text=raw_text)
    stored = _store_report_file(report_id, file_path or "", file_bytes) if file_bytes else None
    fhir_doc = _build_fhir_diagnostic_report(
        report_id=report_id,
        patient_id=patient_id,
        report_type=report_type,
        title=title,
        summary=meta["summary"],
        created_at=created_at,
    )

    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO patient_reports
            (id, patient_id, tenant_id, uploaded_by_id, uploaded_by_role, report_type,
             title, file_path, raw_text, ai_summary, keywords, fhir_json, created_at, file_stored_path, mime_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_id, patient_id, patient["tenant_id"], uploaded_by_id, uploaded_by_role.upper(),
                report_type.upper(), title, file_path, raw_text, meta["summary"], meta["keywords"],
                json.dumps(fhir_doc), created_at, stored, mime_type,
            ),
        )
        conn.execute(
            "INSERT INTO reports_fts (report_id, patient_id, title, ai_summary, keywords) VALUES (?, ?, ?, ?, ?)",
            (report_id, patient_id, title, meta["summary"], meta["keywords"]),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=uploaded_by_id,
        role=uploaded_by_role.upper(),
        action="REPORT_UPLOADED",
        target_resource=f"DiagnosticReport/{report_id}",
        status="SUCCESS",
        reasoning=f"Uploaded '{title}' for patient {patient_id} with auto-generated summary.",
        patient_id=patient_id,
        tenant_id=patient["tenant_id"],
    )
    if uploaded_by_role.upper() != "PATIENT":
        send_patient_alert(
            patient_id=patient_id,
            phone=patient.get("phone"),
            title="New report added to your record",
            message=f"{title} was uploaded by {uploaded_by_role.title()}. Only doctors you approve can open it.",
            notif_type="RECORDS_REPORT_ADDED",
        )

    return {
        "id": report_id,
        "patient_id": patient_id,
        "tenant_id": patient["tenant_id"],
        "report_type": report_type.upper(),
        "title": title,
        "ai_summary": meta["summary"],
        "keywords": meta["keywords"],
        "has_file": bool(stored),
        "fhir_resource": fhir_doc,
        "created_at": created_at,
    }


def _validate_grantee(grantee_id: str, grantee_role: str) -> Dict[str, Any]:
    grantee = get_user(grantee_id)
    if not grantee:
        raise ValueError(f"Unknown grantee '{grantee_id}'")
    if grantee["role"].upper() != grantee_role.upper():
        raise ValueError(f"{grantee_id} is a {grantee['role']}, not a {grantee_role.upper()}")
    if grantee["role"].upper() not in {"DOCTOR", "LAB_TECH", "PHARMACIST"}:
        raise ValueError("Consent can only be granted to clinical staff")
    return grantee


def _patient_report_ids(patient_id: str) -> List[str]:
    conn = get_db()
    try:
        return [r["id"] for r in conn.execute("SELECT id FROM patient_reports WHERE patient_id = ?", (patient_id,)).fetchall()]
    finally:
        conn.close()


def grant_consent(
    patient_id: str,
    grantee_id: str,
    report_ids: List[str],
    duration_hours: int = 24,
    grantee_role: str = "DOCTOR",
    purpose: str = "Clinical Consultation",
    consent_type: str = "STANDARD",
    request_id: Optional[str] = None,
    reason: Optional[str] = None,
    granted_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a time-limited, report-scoped consent for a verified clinical grantee."""
    grantee = _validate_grantee(grantee_id, grantee_role)
    scoped_ids = [r for r in (report_ids or []) if r] or ["*"]
    if scoped_ids != ["*"]:
        own = set(_patient_report_ids(patient_id))
        foreign = [r for r in scoped_ids if r not in own]
        if foreign:
            raise ValueError(f"Reports not owned by {patient_id}: {', '.join(foreign)}")
    hours = max(1, min(int(duration_hours), 24 * 30))
    consent_id = f"CNS-{uuid.uuid4().hex[:8].upper()}"
    now = _utc_now()
    expires_at = (now + timedelta(hours=hours)).isoformat()

    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO consents
            (id, patient_id, grantee_id, grantee_role, report_ids_json, purpose, status, expires_at, created_at,
             consent_type, request_id, reason)
            VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?)
            """,
            (consent_id, patient_id, grantee_id, grantee["role"].upper(), json.dumps(scoped_ids), purpose,
             expires_at, now.isoformat(), consent_type, request_id, reason),
        )
        conn.commit()
    finally:
        conn.close()

    is_emergency = consent_type == "EMERGENCY"
    registry.log_audit_event(
        agent_id=granted_by or patient_id,
        role="DOCTOR" if is_emergency else "PATIENT",
        action="EMERGENCY_ACCESS_OPENED" if is_emergency else "CONSENT_GRANTED",
        target_resource=f"Consent/{consent_id}",
        status="BREAK_GLASS" if is_emergency else "SUCCESS",
        reasoning=f"{grantee['role']}:{grantee_id} ({grantee['name']}) -> {scoped_ids} until {expires_at}"
        + (f". Reason: {reason}" if reason else ""),
        patient_id=patient_id,
    )
    return {
        "id": consent_id,
        "patient_id": patient_id,
        "grantee_id": grantee_id,
        "grantee_name": grantee["name"],
        "grantee_role": grantee["role"].upper(),
        "report_ids": scoped_ids,
        "purpose": purpose,
        "consent_type": consent_type,
        "status": "ACTIVE",
        "expires_at": expires_at,
        "created_at": now.isoformat(),
    }


def revoke_consent(consent_id: str, actor_id: str, actor_role: str) -> Dict[str, Any]:
    """Revoke an existing consent immediately (patient owner or admin)."""
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM consents WHERE id = ?", (consent_id,)).fetchone()
        if not row:
            raise ValueError(f"Consent {consent_id} not found")
        if actor_role.upper() == "PATIENT" and row["patient_id"] != actor_id:
            raise PermissionError("Patients may only revoke their own consents")
        revoked_at = _utc_now().isoformat()
        conn.execute(
            "UPDATE consents SET status = 'REVOKED', revoked_at = ? WHERE id = ?",
            (revoked_at, consent_id),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=actor_id,
        role=actor_role.upper(),
        action="CONSENT_REVOKED",
        target_resource=f"Consent/{consent_id}",
        status="SUCCESS",
        reasoning=f"Consent {consent_id} revoked by {actor_id}",
        patient_id=row["patient_id"],
    )
    return {"id": consent_id, "status": "REVOKED", "revoked_at": revoked_at}


def _consent_row(r) -> Dict[str, Any]:
    now = _utc_now()
    status_val = r["status"]
    if status_val == "ACTIVE" and _parse_iso(r["expires_at"]) <= now:
        status_val = "EXPIRED"
    grantee = get_user(r["grantee_id"]) or {}
    return {
        "id": r["id"],
        "patient_id": r["patient_id"],
        "grantee_id": r["grantee_id"],
        "grantee_name": grantee.get("name", r["grantee_id"]),
        "grantee_role": r["grantee_role"],
        "report_ids": json.loads(r["report_ids_json"]),
        "purpose": r["purpose"],
        "consent_type": r["consent_type"] or "STANDARD",
        "reason": r["reason"],
        "status": status_val,
        "expires_at": r["expires_at"],
        "created_at": r["created_at"],
        "revoked_at": r["revoked_at"],
        "reviewed_by": r["reviewed_by"],
    }


def list_consents_for_patient(patient_id: str) -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM consents WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,)
        ).fetchall()
    finally:
        conn.close()
    return [_consent_row(r) for r in rows]


def list_consents_for_grantee(grantee_id: str, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        if patient_id:
            rows = conn.execute(
                "SELECT * FROM consents WHERE grantee_id = ? AND patient_id = ? ORDER BY created_at DESC",
                (grantee_id, patient_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM consents WHERE grantee_id = ? ORDER BY created_at DESC", (grantee_id,)
            ).fetchall()
    finally:
        conn.close()
    return [_consent_row(r) for r in rows]


# --------------------------------------------------------------------------------------------
# Consent requests (doctor asks -> patient approves / denies)
# --------------------------------------------------------------------------------------------
def create_access_request(
    requester: Dict[str, Any],
    patient_id: str,
    purpose: str,
    duration_hours: int = 24,
    encounter_id: Optional[str] = None,
) -> Dict[str, Any]:
    patient = patient_registry.get_patient(patient_id)
    if not patient:
        raise ValueError(f"Patient {patient_id} is not registered")
    role = str(requester["role"]).upper()
    if role not in {"DOCTOR", "LAB_TECH", "PHARMACIST"}:
        raise PermissionError("Only clinical staff can request record access")
    conn = get_db()
    try:
        dup = conn.execute(
            "SELECT * FROM consent_requests WHERE patient_id = ? AND requester_id = ? AND status = 'PENDING'",
            (patient_id, requester["sub"]),
        ).fetchone()
        if dup:
            return dict(dup)
        rid = f"REQ-{uuid.uuid4().hex[:8].upper()}"
        conn.execute(
            """
            INSERT INTO consent_requests (id, patient_id, requester_id, requester_role, requester_name, requester_tenant,
                                          encounter_id, purpose, duration_hours, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (rid, patient_id, requester["sub"], role, requester.get("name"), requester.get("tenant_id"),
             encounter_id, purpose, max(1, min(int(duration_hours), 24 * 30)), _utc_now().isoformat()),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM consent_requests WHERE id = ?", (rid,)).fetchone()
    finally:
        conn.close()
    registry.log_audit_event(
        agent_id=requester["sub"], role=role, action="CONSENT_REQUESTED", target_resource=f"ConsentRequest/{rid}",
        status="SUCCESS", reasoning=f"{requester.get('name')} requested access: {purpose}",
        patient_id=patient_id, tenant_id=requester.get("tenant_id"),
    )
    send_patient_alert(
        patient_id=patient_id,
        phone=patient.get("phone"),
        title="Record access request",
        message=f"{requester.get('name')} is asking to view your reports for: {purpose}. Approve or deny in FHIRFlow.",
        action_required="Open FHIRFlow to approve or deny",
        notif_type="RECORDS_ACCESS_REQUEST",
    )
    return dict(row)


def list_requests(patient_id: Optional[str] = None, requester_id: Optional[str] = None,
                  status: Optional[str] = None) -> List[Dict[str, Any]]:
    clauses, params = [], []
    if patient_id:
        clauses.append("patient_id = ?")
        params.append(patient_id)
    if requester_id:
        clauses.append("requester_id = ?")
        params.append(requester_id)
    if status:
        clauses.append("status = ?")
        params.append(status)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    conn = get_db()
    try:
        rows = conn.execute(f"SELECT * FROM consent_requests {where} ORDER BY created_at DESC LIMIT 100", params).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def decide_request(
    request_id: str,
    patient_id: str,
    decision: str,
    report_ids: Optional[List[str]] = None,
    duration_hours: Optional[int] = None,
) -> Dict[str, Any]:
    dec = decision.upper()
    if dec not in {"APPROVE", "DENY"}:
        raise ValueError("decision must be APPROVE or DENY")
    conn = get_db()
    try:
        req = conn.execute("SELECT * FROM consent_requests WHERE id = ?", (request_id,)).fetchone()
    finally:
        conn.close()
    if not req:
        raise LookupError(f"Request {request_id} not found")
    if req["patient_id"] != patient_id:
        raise PermissionError("You can only answer requests for your own records")
    if req["status"] != "PENDING":
        raise ValueError(f"Request already {req['status']}")

    consent = None
    if dec == "APPROVE":
        consent = grant_consent(
            patient_id=patient_id,
            grantee_id=req["requester_id"],
            grantee_role=req["requester_role"],
            report_ids=report_ids or ["*"],
            duration_hours=duration_hours or req["duration_hours"],
            purpose=req["purpose"],
            request_id=request_id,
        )
    conn = get_db()
    try:
        conn.execute(
            "UPDATE consent_requests SET status = ?, consent_id = ?, decided_at = ? WHERE id = ?",
            ("APPROVED" if consent else "DENIED", consent["id"] if consent else None, _utc_now().isoformat(), request_id),
        )
        conn.commit()
    finally:
        conn.close()
    if not consent:
        registry.log_audit_event(
            agent_id=patient_id, role="PATIENT", action="CONSENT_REQUEST_DENIED",
            target_resource=f"ConsentRequest/{request_id}", status="SUCCESS",
            reasoning=f"Denied access request from {req['requester_id']}", patient_id=patient_id,
        )
    return {"request_id": request_id, "status": "APPROVED" if consent else "DENIED", "consent": consent}


# --------------------------------------------------------------------------------------------
# Emergency (break-glass) access: 1 hour, reason mandatory, patient notified, admin reviews
# --------------------------------------------------------------------------------------------
EMERGENCY_HOURS = 1


def emergency_access(doctor: Dict[str, Any], patient_id: str, reason: str) -> Dict[str, Any]:
    if str(doctor.get("role", "")).upper() != "DOCTOR":
        raise PermissionError("Only doctors can use emergency access")
    if len((reason or "").strip()) < 15:
        raise ValueError("Give a clinical reason of at least 15 characters")
    patient = patient_registry.get_patient(patient_id)
    if not patient:
        raise ValueError(f"Patient {patient_id} is not registered")
    consent = grant_consent(
        patient_id=patient_id, grantee_id=doctor["sub"], grantee_role="DOCTOR", report_ids=["*"],
        duration_hours=EMERGENCY_HOURS, purpose="Emergency access", consent_type="EMERGENCY",
        reason=reason.strip(), granted_by=doctor["sub"],
    )
    send_patient_alert(
        patient_id=patient_id, phone=patient.get("phone"),
        title="Emergency access to your records",
        message=f"{doctor.get('name')} opened your records for 1 hour in an emergency. Reason: {reason.strip()}",
        notif_type="RECORDS_EMERGENCY_ACCESS",
    )
    return consent


def list_emergency_access(pending_only: bool = True) -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        q = "SELECT * FROM consents WHERE consent_type = 'EMERGENCY'"
        if pending_only:
            q += " AND reviewed_at IS NULL"
        rows = conn.execute(q + " ORDER BY created_at DESC LIMIT 100").fetchall()
    finally:
        conn.close()
    return [_consent_row(r) for r in rows]


def review_emergency_access(consent_id: str, admin_id: str, outcome: str, notes: str = "") -> Dict[str, Any]:
    out = outcome.upper()
    if out not in {"JUSTIFIED", "NOT_JUSTIFIED"}:
        raise ValueError("outcome must be JUSTIFIED or NOT_JUSTIFIED")
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM consents WHERE id = ? AND consent_type = 'EMERGENCY'", (consent_id,)).fetchone()
        if not row:
            raise LookupError("Emergency access not found")
        conn.execute(
            "UPDATE consents SET reviewed_by = ?, reviewed_at = ?, status = CASE WHEN ? = 'NOT_JUSTIFIED' THEN 'REVOKED' ELSE status END WHERE id = ?",
            (admin_id, _utc_now().isoformat(), out, consent_id),
        )
        conn.commit()
    finally:
        conn.close()
    registry.log_audit_event(
        agent_id=admin_id, role="ADMIN", action="EMERGENCY_ACCESS_REVIEWED", target_resource=f"Consent/{consent_id}",
        status="SUCCESS" if out == "JUSTIFIED" else "FLAGGED", reasoning=f"{out}: {notes}", patient_id=row["patient_id"],
    )
    return {"id": consent_id, "outcome": out}


# --------------------------------------------------------------------------------------------
# Deterministic access gate
# --------------------------------------------------------------------------------------------
def check_access(
    requester_id: str,
    requester_role: str,
    patient_id: str,
    report_id: str,
    now: Optional[datetime] = None,
    uploaded_by_id: Optional[str] = None,
    log: bool = True,
) -> Dict[str, Any]:
    """
    Deterministic consent verification (never delegated to an LLM).
    Allowed: the patient, the uploader of that report, or an ACTIVE, unexpired consent whose
    grantee AND grantee role match the requester and whose scope covers the report.
    """
    role = requester_role.upper()
    current_time = now or _utc_now()

    def _audit(status: str, reason: str):
        if log:
            registry.log_audit_event(
                agent_id=requester_id, role=role, action="RECORD_ACCESS",
                target_resource=f"DiagnosticReport/{report_id}", status=status, reasoning=reason,
                patient_id=patient_id,
            )

    if role == "PATIENT" and requester_id == patient_id:
        _audit("SUCCESS", "Self-access by patient owner")
        return {"allowed": True, "consent_id": "SELF", "reason": "Patient owner"}
    if role != "PATIENT" and uploaded_by_id and uploaded_by_id == requester_id:
        _audit("SUCCESS", "Access by the uploader of this report")
        return {"allowed": True, "consent_id": "UPLOADER", "reason": "Uploaded this report"}

    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM consents WHERE patient_id = ? AND grantee_id = ? AND grantee_role = ? AND status = 'ACTIVE'",
            (patient_id, requester_id, role),
        ).fetchall()
    finally:
        conn.close()

    for row in rows:
        if _parse_iso(row["expires_at"]) <= current_time:
            continue
        allowed_reports = json.loads(row["report_ids_json"])
        if "*" in allowed_reports or report_id in allowed_reports:
            kind = row["consent_type"] or "STANDARD"
            _audit("BREAK_GLASS" if kind == "EMERGENCY" else "SUCCESS", f"Authorized by {kind.lower()} Consent/{row['id']}")
            return {"allowed": True, "consent_id": row["id"], "reason": f"Active {kind.lower()} consent"}

    _audit("DENIED", f"No active, unexpired consent for {requester_id} on {patient_id}/{report_id}")
    return {"allowed": False, "consent_id": None, "reason": "No active consent"}


def _report_summary_row(r, decision) -> Dict[str, Any]:
    return {
        "id": r["id"],
        "patient_id": r["patient_id"],
        "report_type": r["report_type"],
        "title": r["title"],
        "ai_summary": r["ai_summary"],
        "keywords": r["keywords"],
        "has_file": bool(r["file_stored_path"]),
        "uploaded_by_role": r["uploaded_by_role"],
        "consent_id": decision["consent_id"],
        "created_at": r["created_at"],
    }


def search_consented_reports(
    requester_id: str,
    requester_role: str,
    query: str = "",
    patient_id: Optional[str] = None,
    audit: bool = True,
) -> List[Dict[str, Any]]:
    """
    Search ONE patient's reports by AI summary / keywords (FTS5) and return only those the
    requester may view. Per-row checks are not audited; one RECORD_SEARCH event is logged.
    """
    if not patient_id:
        raise ValueError("patient_id is required")
    conn = get_db()
    try:
        q = (query or "").strip()
        safe_q = " ".join(re.findall(r"[A-Za-z0-9_\-]+", q))
        if q and not safe_q:
            rows = []
        elif safe_q:
            rows = conn.execute(
                """
                SELECT pr.* FROM patient_reports pr
                JOIN reports_fts fts ON pr.id = fts.report_id
                WHERE reports_fts MATCH ? AND pr.patient_id = ?
                ORDER BY pr.created_at DESC
                """,
                (safe_q, patient_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM patient_reports WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,)
            ).fetchall()
    finally:
        conn.close()

    results: List[Dict[str, Any]] = []
    for r in rows:
        decision = check_access(requester_id, requester_role, r["patient_id"], r["id"],
                                uploaded_by_id=r["uploaded_by_id"], log=False)
        if decision["allowed"]:
            results.append(_report_summary_row(r, decision))

    if audit and requester_role.upper() != "PATIENT":
        registry.log_audit_event(
            agent_id=requester_id, role=requester_role.upper(), action="RECORD_SEARCH",
            target_resource=f"Patient/{patient_id}", status="SUCCESS" if results else "NO_ACCESS",
            reasoning=f"Searched '{q or '*'}': {len(results)} of {len(rows)} matching reports visible",
            patient_id=patient_id,
        )
    return results


def _load_report_row(report_id: str):
    conn = get_db()
    try:
        return conn.execute("SELECT * FROM patient_reports WHERE id = ?", (report_id,)).fetchone()
    finally:
        conn.close()


def get_report_if_consented(
    requester_id: str, requester_role: str, report_id: str, log: bool = True
) -> Optional[Dict[str, Any]]:
    row = _load_report_row(report_id)
    if not row:
        return None
    decision = check_access(requester_id, requester_role, row["patient_id"], row["id"],
                            uploaded_by_id=row["uploaded_by_id"], log=log)
    if not decision["allowed"]:
        raise PermissionError(decision["reason"])
    return {
        **_report_summary_row(row, decision),
        "raw_text": row["raw_text"],
        "file_name": row["file_path"],
        "mime_type": row["mime_type"],
        "fhir_resource": json.loads(row["fhir_json"]) if row["fhir_json"] else None,
    }


def get_report_file(requester_id: str, requester_role: str, report_id: str) -> Dict[str, Any]:
    """Return the stored original file path after the consent check (audited)."""
    row = _load_report_row(report_id)
    if not row:
        raise LookupError("Report not found")
    decision = check_access(requester_id, requester_role, row["patient_id"], row["id"],
                            uploaded_by_id=row["uploaded_by_id"])
    if not decision["allowed"]:
        raise PermissionError(decision["reason"])
    if not row["file_stored_path"] or not Path(row["file_stored_path"]).exists():
        raise LookupError("No original file stored for this report")
    return {"path": row["file_stored_path"], "mime_type": row["mime_type"] or "application/octet-stream",
            "file_name": row["file_path"] or Path(row["file_stored_path"]).name}


def export_fhir_bundle(requester_id: str, requester_role: str, patient_id: str) -> Dict[str, Any]:
    """
    FHIR R4 collection Bundle: Patient + consented DiagnosticReports + the Consent resources the
    requester may see + (for the patient / admin) the patient's AuditEvents.
    """
    role = requester_role.upper()
    patient = patient_registry.get_patient(patient_id)
    reports = search_consented_reports(requester_id, role, "", patient_id)
    entries: List[Dict[str, Any]] = []

    if patient:
        entries.append({"resource": {
            "resourceType": "Patient",
            "id": patient["id"],
            "name": [{"given": [patient["first_name"]], "family": patient["last_name"]}],
            "gender": {"M": "male", "F": "female"}.get(str(patient["gender"] or "").upper(), "unknown"),
            "birthDate": patient["date_of_birth"],
            "identifier": [{"system": "https://abdm.gov.in/abha", "value": patient["abha_id"]}] if patient["abha_id"] else [],
        }})

    for rep in reports:
        full = get_report_if_consented(requester_id, role, rep["id"], log=False)
        if full and full.get("fhir_resource"):
            entries.append({"resource": full["fhir_resource"]})

    if role == "PATIENT" and requester_id == patient_id:
        consents = list_consents_for_patient(patient_id)
    else:
        consents = list_consents_for_grantee(requester_id, patient_id)
    for c in consents:
        entries.append({"resource": {
            "resourceType": "Consent",
            "id": c["id"],
            "status": {"ACTIVE": "active", "REVOKED": "inactive", "EXPIRED": "inactive"}.get(c["status"], "inactive"),
            "scope": {"text": "patient-privacy"},
            "category": [{"text": c["consent_type"]}],
            "patient": {"reference": f"Patient/{c['patient_id']}"},
            "dateTime": c["created_at"],
            "provision": {
                "period": {"start": c["created_at"], "end": c["expires_at"]},
                "actor": [{"reference": {"reference": f"Practitioner/{c['grantee_id']}"}}],
                "data": [{"reference": {"reference": f"DiagnosticReport/{r}"}} for r in c["report_ids"] if r != "*"],
                "purpose": [{"display": c["purpose"]}],
            },
        }})

    if (role == "PATIENT" and requester_id == patient_id) or role == "ADMIN":
        for ev in registry.get_audit_trail(limit=200, patient_id=patient_id):
            entries.append({"resource": {
                "resourceType": "AuditEvent",
                "id": str(ev["id"]),
                "recorded": ev["timestamp"],
                "action": "R" if ev["action"] in {"RECORD_ACCESS", "RECORD_SEARCH"} else "E",
                "outcome": "0" if ev["status"] in {"SUCCESS", "BREAK_GLASS"} else "4",
                "type": {"code": ev["action"]},
                "agent": [{"who": {"identifier": {"value": ev["agent_id"]}}, "role": [{"text": ev["role"]}]}],
                "entity": [{"what": {"reference": ev["target_resource"]}}],
            }})

    registry.log_audit_event(
        agent_id=requester_id, role=role, action="FHIR_EXPORT", target_resource=f"Patient/{patient_id}",
        status="SUCCESS", reasoning=f"Exported {len(entries)} FHIR resources", patient_id=patient_id,
    )
    return {"resourceType": "Bundle", "type": "collection", "total": len(entries), "entry": entries}


def seed_demo_reports_and_consents() -> None:
    """Seed demo reports + one active consent (startup only, never on request paths)."""
    conn = get_db()
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM patient_reports").fetchone()[0]
    finally:
        conn.close()
    if cnt > 0:
        return
    r1 = upload_patient_report(
        patient_id="pat001", uploaded_by_id="lab001", uploaded_by_role="LAB_TECH", report_type="LAB",
        title="HbA1c & Lipid Profile Panel",
        raw_text="HbA1c 8.4% (elevated, poorly controlled diabetes). LDL Cholesterol 142 mg/dL. Fasting Glucose 168 mg/dL.",
    )
    r2 = upload_patient_report(
        patient_id="pat001", uploaded_by_id="lab001", uploaded_by_role="LAB_TECH", report_type="LAB",
        title="Cardiac Troponin-I & ECG",
        raw_text="Troponin-I 0.42 ng/mL (mildly elevated). Sinus rhythm HR 78 bpm. Recommend cardiology correlation.",
    )
    upload_patient_report(
        patient_id="pat001", uploaded_by_id="pat001", uploaded_by_role="PATIENT", report_type="IMAGING",
        title="Chest X-Ray PA View",
        raw_text="Clear lung fields bilaterally. Normal cardiothoracic ratio. No acute pleural effusion.",
    )
    upload_patient_report(
        patient_id="pat002", uploaded_by_id="lab001", uploaded_by_role="LAB_TECH", report_type="LAB",
        title="INR & Coagulation Profile",
        raw_text="INR 2.6 on warfarin (therapeutic range 2-3). Platelets 210 x10^9/L.",
    )
    grant_consent(
        patient_id="pat001", grantee_id="doc001", report_ids=[r1["id"], r2["id"]], duration_hours=24,
        grantee_role="DOCTOR", purpose="Cardiology OPD Consultation",
    )
