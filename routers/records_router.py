"""PSID-03: Consent-Based Patient Record Exchange Router."""

from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from auth import get_current_user, require_role, tenant_of
import registry
from routers.deps import http_errors, require_module
from services import consent_service, patient_registry

router = APIRouter(tags=["psid03-records"], dependencies=[Depends(require_module("CONSENT"))])

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class ReportCreateRequest(BaseModel):
    patient_id: str
    report_type: str = "LAB"
    title: str
    raw_text: str


class ConsentGrantRequest(BaseModel):
    grantee_id: str
    grantee_role: str = "DOCTOR"
    report_ids: List[str] = ["*"]
    duration_hours: int = Field(24, ge=1, le=720)
    purpose: str = "Clinical Consultation"


class AccessRequestCreate(BaseModel):
    patient_id: str
    purpose: str = Field(..., min_length=3)
    duration_hours: int = Field(24, ge=1, le=720)
    encounter_id: Optional[str] = None


class AccessRequestDecision(BaseModel):
    decision: str  # APPROVE | DENY
    report_ids: List[str] = ["*"]
    duration_hours: Optional[int] = Field(None, ge=1, le=720)


class EmergencyAccessRequest(BaseModel):
    patient_id: str
    reason: str


class EmergencyReview(BaseModel):
    outcome: str  # JUSTIFIED | NOT_JUSTIFIED
    notes: str = ""


def _assert_can_upload_for(user: dict, patient_id: str) -> None:
    if user["role"] == "PATIENT" and user["sub"] != patient_id:
        raise HTTPException(status_code=403, detail="Patients can only upload their own reports.")


@router.post("/api/reports/upload")
async def upload_report_json(
    payload: ReportCreateRequest,
    user: dict = Depends(require_role(["PATIENT", "LAB_TECH", "DOCTOR"])),
):
    _assert_can_upload_for(user, payload.patient_id)
    with http_errors():
        return consent_service.upload_patient_report(
            patient_id=payload.patient_id, uploaded_by_id=user["sub"], uploaded_by_role=user["role"],
            report_type=payload.report_type, title=payload.title, raw_text=payload.raw_text, tenant_id=tenant_of(user),
        )


@router.post("/api/reports/upload-file")
async def upload_report_file(
    patient_id: str = Form(...),
    report_type: str = Form("LAB"),
    title: str = Form(...),
    notes: str = Form(""),
    file: UploadFile = File(...),
    user: dict = Depends(require_role(["PATIENT", "LAB_TECH", "DOCTOR"])),
):
    _assert_can_upload_for(user, patient_id)
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File larger than 15 MB")
    extracted_text = notes
    fname = (file.filename or "").lower()
    if fname.endswith(".pdf"):
        try:
            import io
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages) or notes
        except Exception:
            extracted_text = notes or f"Uploaded PDF: {file.filename}"
    elif fname.endswith((".png", ".jpg", ".jpeg", ".webp")):
        ocr_text = consent_service.extract_report_text_from_image(raw_bytes, mime_type=file.content_type or "image/png")
        extracted_text = f"{notes}\n{ocr_text}".strip() if notes else ocr_text
    elif not extracted_text:
        extracted_text = raw_bytes.decode("utf-8", errors="ignore")[:4000]

    with http_errors():
        return consent_service.upload_patient_report(
            patient_id=patient_id, uploaded_by_id=user["sub"], uploaded_by_role=user["role"], report_type=report_type,
            title=title, raw_text=extracted_text, file_path=file.filename, tenant_id=tenant_of(user),
            file_bytes=raw_bytes, mime_type=file.content_type,
        )


@router.get("/api/reports/search")
async def search_reports(
    q: str = "",
    patient_id: Optional[str] = None,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "LAB_TECH", "PHARMACIST"])),
):
    """Search ONE patient's reports. Clinicians must name the patient (no fishing across patients)."""
    target_patient = user["sub"] if user["role"] == "PATIENT" else patient_id
    if not target_patient:
        raise HTTPException(status_code=400, detail="patient_id is required")
    with http_errors():
        reports = consent_service.search_consented_reports(user["sub"], user["role"], q, target_patient)
    return {"reports": reports, "count": len(reports)}


@router.get("/api/reports/{report_id}")
async def get_report_detail(
    report_id: str,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "LAB_TECH", "PHARMACIST"])),
):
    with http_errors():
        report = consent_service.get_report_if_consented(user["sub"], user["role"], report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@router.get("/api/reports/{report_id}/file")
async def get_report_file(
    report_id: str,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "LAB_TECH", "PHARMACIST"])),
):
    """Stream the original uploaded document after the consent check (audited)."""
    with http_errors():
        f = consent_service.get_report_file(user["sub"], user["role"], report_id)
    return FileResponse(f["path"], media_type=f["mime_type"], filename=f["file_name"],
                        headers={"Cache-Control": "no-store"})


# ----------------------------- consents ---------------------------------------------
@router.post("/api/consents")
async def grant_consent(payload: ConsentGrantRequest, user: dict = Depends(require_role(["PATIENT"]))):
    with http_errors():
        return consent_service.grant_consent(
            patient_id=user["sub"], grantee_id=payload.grantee_id, report_ids=payload.report_ids,
            duration_hours=payload.duration_hours, grantee_role=payload.grantee_role, purpose=payload.purpose,
        )


@router.get("/api/consents")
async def list_consents(patient_id: Optional[str] = None, user: dict = Depends(get_current_user)):
    """Patients: their own consents. Clinicians: consents granted TO them. Admin: one named patient."""
    role = user["role"]
    if role == "PATIENT":
        return {"consents": consent_service.list_consents_for_patient(user["sub"])}
    if role in {"DOCTOR", "LAB_TECH", "PHARMACIST"}:
        return {"consents": consent_service.list_consents_for_grantee(user["sub"], patient_id)}
    if role == "ADMIN":
        if not patient_id:
            raise HTTPException(status_code=400, detail="patient_id is required")
        with http_errors():
            patient_registry.require_patient(patient_id, tenant_of(user))
        return {"consents": consent_service.list_consents_for_patient(patient_id)}
    raise HTTPException(status_code=403, detail="Not allowed")


@router.post("/api/consents/{consent_id}/revoke")
async def revoke_consent(consent_id: str, user: dict = Depends(require_role(["PATIENT", "ADMIN"]))):
    with http_errors():
        return consent_service.revoke_consent(consent_id=consent_id, actor_id=user["sub"], actor_role=user["role"])


# ----------------------------- access requests -------------------------------------
@router.post("/api/consent-requests")
async def request_access(payload: AccessRequestCreate, user: dict = Depends(require_role(["DOCTOR", "LAB_TECH", "PHARMACIST"]))):
    with http_errors():
        return consent_service.create_access_request(user, payload.patient_id, payload.purpose,
                                                     payload.duration_hours, payload.encounter_id)


@router.get("/api/consent-requests")
async def list_access_requests(status: Optional[str] = None, patient_id: Optional[str] = None,
                               user: dict = Depends(get_current_user)):
    if user["role"] == "PATIENT":
        return {"requests": consent_service.list_requests(patient_id=user["sub"], status=status)}
    return {"requests": consent_service.list_requests(requester_id=user["sub"], patient_id=patient_id, status=status)}


@router.post("/api/consent-requests/{request_id}/decide")
async def decide_access_request(request_id: str, payload: AccessRequestDecision, user: dict = Depends(require_role(["PATIENT"]))):
    with http_errors():
        return consent_service.decide_request(request_id, user["sub"], payload.decision, payload.report_ids, payload.duration_hours)


# ----------------------------- emergency access ------------------------------------
@router.post("/api/consents/emergency")
async def emergency_access(payload: EmergencyAccessRequest, user: dict = Depends(require_role(["DOCTOR"]))):
    with http_errors():
        return consent_service.emergency_access(user, payload.patient_id, payload.reason)


@router.get("/api/consents/emergency")
async def list_emergency(pending_only: bool = True, user: dict = Depends(require_role(["ADMIN"]))):
    return {"emergency_access": consent_service.list_emergency_access(pending_only)}


@router.post("/api/consents/emergency/{consent_id}/review")
async def review_emergency(consent_id: str, payload: EmergencyReview, user: dict = Depends(require_role(["ADMIN"]))):
    with http_errors():
        return consent_service.review_emergency_access(consent_id, user["sub"], payload.outcome, payload.notes)


# ----------------------------- FHIR + audit ----------------------------------------
@router.get("/api/fhir/Patient/{patient_id}/$everything")
async def fhir_patient_everything(patient_id: str, user: dict = Depends(require_role(["PATIENT", "DOCTOR", "ADMIN"]))):
    if user["role"] == "PATIENT" and user["sub"] != patient_id:
        raise HTTPException(status_code=403, detail="Patients can only export their own record")
    if user["role"] == "ADMIN":
        with http_errors():
            patient_registry.require_patient(patient_id, tenant_of(user))
    with http_errors():
        return consent_service.export_fhir_bundle(user["sub"], user["role"], patient_id)


@router.get("/api/records/audit")
async def get_records_audit(
    limit: int = 100,
    patient_id: Optional[str] = None,
    user: dict = Depends(require_role(["PATIENT", "ADMIN"])),
):
    """Patients: every event about their own record. Admin: hospital-wide or one patient."""
    if user["role"] == "PATIENT":
        return {"audit_events": registry.get_audit_trail(limit=limit, patient_id=user["sub"])}
    return {"audit_events": registry.get_audit_trail(limit=limit, patient_id=patient_id, tenant_id=tenant_of(user))}


@router.get("/api/records/audit/verify")
async def verify_audit(user: dict = Depends(require_role(["ADMIN"]))):
    return registry.verify_audit_chain()


@router.get("/api/patients/mpi/{abha_id}")
async def resolve_patient_mpi(abha_id: str, user: dict = Depends(require_role(["PATIENT", "DOCTOR", "ADMIN"]))):
    """ABHA -> per-hospital local IDs. Patients may only resolve their own ABHA."""
    if user["role"] == "PATIENT":
        me = patient_registry.get_patient(user["sub"]) or {}
        if me.get("abha_id") != abha_id:
            raise HTTPException(status_code=403, detail="You can only look up your own ABHA ID")
    from config import get_db

    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT global_abha_id, tenant_id, local_patient_id FROM patient_links WHERE global_abha_id = ?", (abha_id,)
        ).fetchall()
    finally:
        conn.close()
    registry.log_audit_event(agent_id=user["sub"], role=user["role"], action="MPI_LOOKUP",
                             target_resource=f"ABHA/{abha_id}", status="SUCCESS",
                             reasoning=f"{len(rows)} links", tenant_id=tenant_of(user))
    return {"global_abha_id": abha_id, "links": [dict(r) for r in rows]}
