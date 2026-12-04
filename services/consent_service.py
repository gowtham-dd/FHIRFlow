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
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage

from ats_guardrails import ATSGuardrails
from config import GEMINI_OCR_MODEL, get_db
from llm_provider import get_api_key, get_llm
from pii_anonymizer import PIIAnonymizer
import registry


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


def upload_patient_report(
    patient_id: str,
    uploaded_by_id: str,
    uploaded_by_role: str,
    report_type: str,
    title: str,
    raw_text: str,
    file_path: Optional[str] = None,
    tenant_id: str = "hosp_a",
) -> Dict[str, Any]:
    """Store a patient report, auto-generate summary, index in FTS5, and log AuditEvent."""
    report_id = f"RPT-{uuid.uuid4().hex[:8].upper()}"
    created_at = _utc_now().isoformat()
    meta = generate_report_summary(title=title, report_type=report_type, raw_text=raw_text)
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
             title, file_path, raw_text, ai_summary, keywords, fhir_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                patient_id,
                tenant_id,
                uploaded_by_id,
                uploaded_by_role.upper(),
                report_type.upper(),
                title,
                file_path,
                raw_text,
                meta["summary"],
                meta["keywords"],
                json.dumps(fhir_doc),
                created_at,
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
    )

    return {
        "id": report_id,
        "patient_id": patient_id,
        "tenant_id": tenant_id,
        "report_type": report_type.upper(),
        "title": title,
        "ai_summary": meta["summary"],
        "keywords": meta["keywords"],
        "fhir_resource": fhir_doc,
        "created_at": created_at,
    }


def grant_consent(
    patient_id: str,
    grantee_id: str,
    report_ids: List[str],
    duration_hours: int = 24,
    grantee_role: str = "DOCTOR",
    purpose: str = "Clinical Consultation",
) -> Dict[str, Any]:
    """Create a time-limited, report-scoped consent grant."""
    consent_id = f"CNS-{uuid.uuid4().hex[:8].upper()}"
    now = _utc_now()
    expires_at = (now + timedelta(hours=max(1, duration_hours))).isoformat()
    scoped_ids = report_ids if report_ids else ["*"]

    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO consents
            (id, patient_id, grantee_id, grantee_role, report_ids_json, purpose, status, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)
            """,
            (
                consent_id,
                patient_id,
                grantee_id,
                grantee_role.upper(),
                json.dumps(scoped_ids),
                purpose,
                expires_at,
                now.isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=patient_id,
        role="PATIENT",
        action="CONSENT_GRANTED",
        target_resource=f"Consent/{consent_id}",
        status="SUCCESS",
        reasoning=f"Granted {grantee_role}:{grantee_id} access to {scoped_ids} until {expires_at}",
    )

    return {
        "id": consent_id,
        "patient_id": patient_id,
        "grantee_id": grantee_id,
        "grantee_role": grantee_role.upper(),
        "report_ids": scoped_ids,
        "purpose": purpose,
        "status": "ACTIVE",
        "expires_at": expires_at,
        "created_at": now.isoformat(),
    }


def revoke_consent(consent_id: str, actor_id: str, actor_role: str) -> Dict[str, Any]:
    """Revoke an existing consent immediately."""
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
    )
    return {"id": consent_id, "status": "REVOKED", "revoked_at": revoked_at}


def seed_demo_reports_and_consents() -> None:
    """Seed realistic demo reports and an active consent if patient_reports is empty."""
    conn = get_db()
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM patient_reports").fetchone()[0]
    finally:
        conn.close()
    if cnt > 0:
        return

    r1 = upload_patient_report(
        patient_id="pat001",
        uploaded_by_id="lab001",
        uploaded_by_role="LAB_TECH",
        report_type="LAB",
        title="HbA1c & Lipid Profile Panel",
        raw_text="HbA1c 8.4% (elevated, poorly controlled diabetes). LDL Cholesterol 142 mg/dL. Fasting Glucose 168 mg/dL.",
    )
    r2 = upload_patient_report(
        patient_id="pat001",
        uploaded_by_id="lab001",
        uploaded_by_role="LAB_TECH",
        report_type="LAB",
        title="Cardiac Troponin-I & ECG",
        raw_text="Troponin-I 0.42 ng/mL (mildly elevated). Sinus rhythm HR 78 bpm. Recommend cardiology correlation.",
    )
    upload_patient_report(
        patient_id="pat001",
        uploaded_by_id="pat001",
        uploaded_by_role="PATIENT",
        report_type="IMAGING",
        title="Chest X-Ray PA View",
        raw_text="Clear lung fields bilaterally. Normal cardiothoracic ratio. No acute pleural effusion.",
    )
    grant_consent(
        patient_id="pat001",
        grantee_id="doc001",
        report_ids=[r1["id"], r2["id"]],
        duration_hours=24,
        grantee_role="DOCTOR",
        purpose="Cardiology OPD Consultation",
    )


def list_consents_for_patient(patient_id: str) -> List[Dict[str, Any]]:
    seed_demo_reports_and_consents()
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM consents WHERE patient_id = ? ORDER BY created_at DESC",
            (patient_id,),
        ).fetchall()
    finally:
        conn.close()

    now = _utc_now()
    result = []
    for r in rows:
        status_val = r["status"]
        if status_val == "ACTIVE" and _parse_iso(r["expires_at"]) <= now:
            status_val = "EXPIRED"
        result.append(
            {
                "id": r["id"],
                "patient_id": r["patient_id"],
                "grantee_id": r["grantee_id"],
                "grantee_role": r["grantee_role"],
                "report_ids": json.loads(r["report_ids_json"]),
                "purpose": r["purpose"],
                "status": status_val,
                "expires_at": r["expires_at"],
                "created_at": r["created_at"],
                "revoked_at": r["revoked_at"],
            }
        )
    return result


def check_access(
    requester_id: str,
    requester_role: str,
    patient_id: str,
    report_id: str,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Deterministic consent verification.
    Never delegates to an LLM. Logs AuditEvent on both grant and denial.
    """
    role = requester_role.upper()
    current_time = now or _utc_now()

    if role == "PATIENT" and requester_id == patient_id:
        registry.log_audit_event(
            agent_id=requester_id,
            role=role,
            action="RECORD_ACCESS",
            target_resource=f"DiagnosticReport/{report_id}",
            status="SUCCESS",
            reasoning="Self-access by patient owner",
        )
        return {"allowed": True, "consent_id": "SELF", "reason": "Patient owner"}

    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM consents WHERE patient_id = ? AND grantee_id = ? AND status = 'ACTIVE'",
            (patient_id, requester_id),
        ).fetchall()
    finally:
        conn.close()

    for row in rows:
        if _parse_iso(row["expires_at"]) <= current_time:
            continue
        allowed_reports = json.loads(row["report_ids_json"])
        if "*" in allowed_reports or report_id in allowed_reports:
            registry.log_audit_event(
                agent_id=requester_id,
                role=role,
                action="RECORD_ACCESS",
                target_resource=f"DiagnosticReport/{report_id}",
                status="SUCCESS",
                reasoning=f"Authorized by active Consent/{row['id']}",
            )
            return {"allowed": True, "consent_id": row["id"], "reason": "Active consent"}

    registry.log_audit_event(
        agent_id=requester_id,
        role=role,
        action="RECORD_ACCESS",
        target_resource=f"DiagnosticReport/{report_id}",
        status="DENIED",
        reasoning=f"No active, unexpired consent for {requester_id} on {patient_id}/{report_id}",
    )
    return {"allowed": False, "consent_id": None, "reason": "No active consent"}


def search_consented_reports(
    requester_id: str,
    requester_role: str,
    query: str = "",
    patient_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Search reports by auto-generated summary/keywords (via FTS5 when query is set)
    and return only reports the requester is consented to view.
    """
    seed_demo_reports_and_consents()
    conn = get_db()
    try:
        q = (query or "").strip()
        if q:
            safe_q = " ".join(re.findall(r"[A-Za-z0-9_\-]+", q))
            if not safe_q:
                rows = []
            elif patient_id:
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
                    """
                    SELECT pr.* FROM patient_reports pr
                    JOIN reports_fts fts ON pr.id = fts.report_id
                    WHERE reports_fts MATCH ?
                    ORDER BY pr.created_at DESC
                    """,
                    (safe_q,),
                ).fetchall()
        else:
            if patient_id:
                rows = conn.execute(
                    "SELECT * FROM patient_reports WHERE patient_id = ? ORDER BY created_at DESC",
                    (patient_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM patient_reports ORDER BY created_at DESC"
                ).fetchall()
    finally:
        conn.close()

    results: List[Dict[str, Any]] = []
    for r in rows:
        decision = check_access(
            requester_id=requester_id,
            requester_role=requester_role,
            patient_id=r["patient_id"],
            report_id=r["id"],
        )
        if decision["allowed"]:
            results.append(
                {
                    "id": r["id"],
                    "patient_id": r["patient_id"],
                    "report_type": r["report_type"],
                    "title": r["title"],
                    "ai_summary": r["ai_summary"],
                    "keywords": r["keywords"],
                    "consent_id": decision["consent_id"],
                    "created_at": r["created_at"],
                }
            )
    return results


def get_report_if_consented(
    requester_id: str, requester_role: str, report_id: str
) -> Optional[Dict[str, Any]]:
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM patient_reports WHERE id = ?", (report_id,)).fetchone()
    finally:
        conn.close()
    if not row:
        return None

    decision = check_access(
        requester_id=requester_id,
        requester_role=requester_role,
        patient_id=row["patient_id"],
        report_id=row["id"],
    )
    if not decision["allowed"]:
        raise PermissionError(decision["reason"])

    return {
        "id": row["id"],
        "patient_id": row["patient_id"],
        "report_type": row["report_type"],
        "title": row["title"],
        "raw_text": row["raw_text"],
        "ai_summary": row["ai_summary"],
        "keywords": row["keywords"],
        "fhir_resource": json.loads(row["fhir_json"]) if row["fhir_json"] else None,
        "consent_id": decision["consent_id"],
        "created_at": row["created_at"],
    }


def export_fhir_bundle(
    requester_id: str, requester_role: str, patient_id: str
) -> Dict[str, Any]:
    """Export a FHIR R4 Bundle of consented DiagnosticReports for a patient."""
    reports = search_consented_reports(
        requester_id=requester_id,
        requester_role=requester_role,
        query="",
        patient_id=patient_id,
    )
    entries = []
    for rep in reports:
        full = get_report_if_consented(requester_id, requester_role, rep["id"])
        if full and full.get("fhir_resource"):
            entries.append({"resource": full["fhir_resource"]})

    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(entries),
        "entry": entries,
    }

