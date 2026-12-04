"""PSID-03: Consent-Based Patient Record Exchange Router."""

from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel

from auth import get_current_user, require_role
import registry
from services import consent_service

router = APIRouter(tags=["psid03-records"])


class ReportCreateRequest(BaseModel):
    patient_id: str
    report_type: str = "LAB"
    title: str
    raw_text: str


class ConsentGrantRequest(BaseModel):
    grantee_id: str
    grantee_role: str = "DOCTOR"
    report_ids: List[str] = ["*"]
    duration_hours: int = 24
    purpose: str = "Clinical Consultation"


@router.post("/api/reports/upload")
async def upload_report_json(
    payload: ReportCreateRequest,
    user: dict = Depends(require_role(["PATIENT", "LAB_TECH", "DOCTOR", "ADMIN"])),
):
    if user["role"] == "PATIENT" and user["sub"] != payload.patient_id:
        raise HTTPException(status_code=403, detail="Patients can only upload their own reports.")
    try:
        return consent_service.upload_patient_report(
            patient_id=payload.patient_id,
            uploaded_by_id=user["sub"],
            uploaded_by_role=user["role"],
            report_type=payload.report_type,
            title=payload.title,
            raw_text=payload.raw_text,
            tenant_id=user.get("tenant_id", "hosp_a"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/reports/upload-file")
async def upload_report_file(
    patient_id: str = Form(...),
    report_type: str = Form("LAB"),
    title: str = Form(...),
    notes: str = Form(""),
    file: UploadFile = File(...),
    user: dict = Depends(require_role(["PATIENT", "LAB_TECH", "DOCTOR", "ADMIN"])),
):
    if user["role"] == "PATIENT" and user["sub"] != patient_id:
        raise HTTPException(status_code=403, detail="Patients can only upload their own reports.")
    raw_bytes = await file.read()
    extracted_text = notes
    fname = (file.filename or "").lower()
    if fname.endswith(".pdf"):
        try:
            import io
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            extracted_text = notes or f"Uploaded PDF: {file.filename}"
    elif fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
        ocr_text = consent_service.extract_report_text_from_image(
            raw_bytes, mime_type=file.content_type or "image/png"
        )
        extracted_text = f"{notes}\n{ocr_text}".strip() if notes else ocr_text
    elif not extracted_text:
        try:
            extracted_text = raw_bytes.decode("utf-8", errors="ignore")[:4000]
        except Exception:
            extracted_text = f"Uploaded file: {file.filename}"

    try:
        return consent_service.upload_patient_report(
            patient_id=patient_id,
            uploaded_by_id=user["sub"],
            uploaded_by_role=user["role"],
            report_type=report_type,
            title=title,
            raw_text=extracted_text,
            file_path=file.filename,
            tenant_id=user.get("tenant_id", "hosp_a"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/reports/search")
async def search_reports(
    q: str = "",
    patient_id: Optional[str] = None,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "LAB_TECH", "ADMIN"])),
):
    target_patient = user["sub"] if user["role"] == "PATIENT" else patient_id
    reports = consent_service.search_consented_reports(
        requester_id=user["sub"],
        requester_role=user["role"],
        query=q,
        patient_id=target_patient,
    )
    return {"reports": reports, "count": len(reports)}


@router.get("/api/reports/{report_id}")
async def get_report_detail(
    report_id: str,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "LAB_TECH", "ADMIN"])),
):
    try:
        report = consent_service.get_report_if_consented(
            requester_id=user["sub"],
            requester_role=user["role"],
            report_id=report_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@router.post("/api/consents")
async def grant_consent(
    payload: ConsentGrantRequest,
    user: dict = Depends(require_role(["PATIENT"])),
):
    return consent_service.grant_consent(
        patient_id=user["sub"],
        grantee_id=payload.grantee_id,
        report_ids=payload.report_ids,
        duration_hours=payload.duration_hours,
        grantee_role=payload.grantee_role,
        purpose=payload.purpose,
    )


@router.get("/api/consents")
async def list_consents(
    patient_id: Optional[str] = None,
    user: dict = Depends(get_current_user),
):
    target_patient = user["sub"] if user["role"] == "PATIENT" else (patient_id or "pat001")
    return {"consents": consent_service.list_consents_for_patient(target_patient)}


@router.post("/api/consents/{consent_id}/revoke")
async def revoke_consent(
    consent_id: str,
    user: dict = Depends(require_role(["PATIENT", "ADMIN"])),
):
    try:
        return consent_service.revoke_consent(
            consent_id=consent_id,
            actor_id=user["sub"],
            actor_role=user["role"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/api/fhir/Patient/{patient_id}/$everything")
async def fhir_patient_everything(
    patient_id: str,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "ADMIN"])),
):
    return consent_service.export_fhir_bundle(
        requester_id=user["sub"],
        requester_role=user["role"],
        patient_id=patient_id,
    )


@router.get("/api/records/audit")
async def get_records_audit(
    limit: int = 50,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "ADMIN", "PHARMACIST"])),
):
    events = registry.get_audit_trail(limit=limit)
    if user["role"] == "PATIENT":
        events = [
            e
            for e in events
            if e.get("agent_id") == user["sub"]
            or user["sub"] in str(e.get("reasoning", ""))
        ]
    return {"audit_events": events}


@router.get("/api/patients/mpi/{abha_id}")
async def resolve_patient_mpi(
    abha_id: str,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "LAB_TECH", "ADMIN"])),
):
    """Cross-hospital Master Patient Index lookup mapping ABHA ID to per-tenant local IDs."""
    from config import get_db

    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT global_abha_id, tenant_id, local_patient_id FROM patient_links WHERE global_abha_id = ?",
            (abha_id,),
        ).fetchall()
    finally:
        conn.close()
    return {"global_abha_id": abha_id, "links": [dict(r) for r in rows]}

