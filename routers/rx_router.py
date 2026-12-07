"""PSID-02: SafeRx Prescription Digitizer, Medicine KB & Safety Router."""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from auth import get_current_user, get_user, require_role, tenant_of
import registry
from routers.deps import http_errors, require_module
from services import encounter_service, medicine_kb, rx_safety

router = APIRouter(tags=["psid02-saferx"], dependencies=[Depends(require_module("SAFERX"))])


class RxItemInput(BaseModel):
    raw_text: Optional[str] = None
    drug_name: str
    strength: str = ""
    formulation: str = "Tablet"
    dose: str = "1 tablet"
    dose_mg: Optional[float] = None
    route: str = "oral"
    frequency: str = ""
    frequency_per_day: int = 2
    duration_days: int = 5
    confidence: Any = 1.0


class RxDigitizeRequest(BaseModel):
    patient_id: str
    prescriber_id: Optional[str] = None  # required when a pharmacist enters a paper Rx
    encounter_id: Optional[str] = None
    weight_kg: Optional[float] = None  # only if missing in the registry
    extra_allergies: List[str] = []
    extra_current_meds: List[str] = []
    notes_text: str = ""
    items: List[RxItemInput]


class RxReviewRequest(BaseModel):
    decision: str  # CONFIRMED | VERIFIED | DISPENSED | REJECTED
    notes: str = ""
    corrected_items: Optional[List[Dict[str, Any]]] = None


class RxAmendRequest(BaseModel):
    corrected_items: List[Dict[str, Any]]
    notes: str = ""


class MedicineSubmitRequest(BaseModel):
    brand_name: str
    generic_name: str
    strength: str
    strength_mg: float = 0.0
    formulation: str = "Tablet"
    route: str = "oral"
    manufacturer: str = "User Submitted"


class MedicineVerifyRequest(BaseModel):
    decision: str  # VERIFIED or REJECTED
    notes: str = ""


def _resolve_prescriber(user: dict, prescriber_id: Optional[str], encounter_id: Optional[str], patient_id: str) -> str:
    """Prescriber = the logged-in doctor, or (for a pharmacist entering paper) a named doctor of this hospital."""
    if encounter_id:
        enc = encounter_service.get_encounter(encounter_id)
        if not enc:
            raise HTTPException(status_code=404, detail="Encounter not found")
        if enc["patient_id"] != patient_id:
            raise HTTPException(status_code=400, detail="Encounter belongs to another patient")
        if user["role"] == "DOCTOR":
            with http_errors():
                encounter_service.assert_doctor_owns(enc, user)
    if user["role"] == "DOCTOR":
        return user["sub"]
    if not prescriber_id:
        raise HTTPException(status_code=400, detail="prescriber_id (the doctor who wrote the prescription) is required")
    doc = get_user(prescriber_id)
    if not doc or doc["role"] != "DOCTOR" or doc["tenant_id"] != tenant_of(user):
        raise HTTPException(status_code=400, detail=f"{prescriber_id} is not a doctor at this hospital")
    return prescriber_id


@router.post("/api/prescriptions/digitize")
async def digitize_structured_rx(payload: RxDigitizeRequest, user: dict = Depends(require_role(["DOCTOR", "PHARMACIST"]))):
    prescriber = _resolve_prescriber(user, payload.prescriber_id, payload.encounter_id, payload.patient_id)
    with http_errors():
        return rx_safety.run_saferx_pipeline(
            patient_id=payload.patient_id, prescriber_id=prescriber, tenant_id=tenant_of(user), uploaded_by=user["sub"],
            encounter_id=payload.encounter_id, weight_override_kg=payload.weight_kg,
            extra_allergies=payload.extra_allergies, extra_current_meds=payload.extra_current_meds,
            raw_items=[item.model_dump() for item in payload.items], notes_text=payload.notes_text,
        )


@router.post("/api/prescriptions/upload")
async def upload_rx_image(
    patient_id: str = Form(...),
    prescriber_id: Optional[str] = Form(None),
    encounter_id: Optional[str] = Form(None),
    weight_kg: Optional[float] = Form(None),
    extra_allergies: str = Form(""),
    extra_current_meds: str = Form(""),
    notes_text: str = Form(""),
    file: UploadFile = File(...),
    user: dict = Depends(require_role(["DOCTOR", "PHARMACIST", "PATIENT"])),
):
    effective_patient = user["sub"] if user["role"] == "PATIENT" else patient_id
    effective_prescriber = prescriber_id or ("doc001" if user["role"] == "PATIENT" else None)
    prescriber = _resolve_prescriber(user, effective_prescriber, encounter_id or None, effective_patient)
    raw_bytes = await file.read()
    mime = (file.content_type or "image/png").lower()
    if not mime.startswith("image/"):
        raise HTTPException(status_code=400, detail="Unsupported file type. Please upload a JPG, PNG, or WEBP prescription image.")
    if len(raw_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File larger than 15 MB")
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    try:
        import asyncio
        with http_errors():
            return await asyncio.to_thread(
                rx_safety.run_saferx_pipeline,
                patient_id=effective_patient, prescriber_id=prescriber, tenant_id=tenant_of(user), uploaded_by=user["sub"],
                encounter_id=encounter_id or None, weight_override_kg=weight_kg,
                extra_allergies=split(extra_allergies), extra_current_meds=split(extra_current_meds),
                image_bytes=raw_bytes, mime_type=mime, image_path=file.filename,
                notes_text=notes_text,
            )
    except rx_safety.ScannerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/api/saferx/scanner-metrics")
async def scanner_metrics(user: dict = Depends(require_role(["PHARMACIST", "ADMIN", "DOCTOR"]))):
    """Scanner accuracy measured from human corrections, per field, split by the 90% gate."""
    return rx_safety.scanner_metrics(tenant_of(user))


@router.get("/api/prescriptions")
async def list_prescriptions(status: Optional[str] = None, patient_id: Optional[str] = None,
                             encounter_id: Optional[str] = None, user: dict = Depends(get_current_user)):
    rx = rx_safety.list_prescriptions(user, status, patient_id, encounter_id)
    return {"prescriptions": rx, "count": len(rx)}


@router.get("/api/pharmacist/queue")
async def pharmacist_queue(status: Optional[str] = None, user: dict = Depends(require_role(["PHARMACIST", "ADMIN"]))):
    queue = rx_safety.list_prescriptions(user, status)
    return {"queue": queue, "count": len(queue)}


@router.get("/api/prescriptions/drugs")
async def get_drug_catalog():
    return {"drugs": rx_safety.list_drugs()}


@router.get("/api/prescriptions/{rx_id}")
async def get_rx(rx_id: str, user: dict = Depends(get_current_user)):
    with http_errors():
        rx = rx_safety.get_prescription(rx_id)
    if not rx_safety.can_view(rx, user):
        raise HTTPException(status_code=403, detail="Not allowed to view this prescription")
    return rx


@router.post("/api/prescriptions/{rx_id}/review")
async def review_rx(rx_id: str, payload: RxReviewRequest, user: dict = Depends(require_role(["DOCTOR", "PHARMACIST", "ADMIN"]))):
    if payload.corrected_items:
        raise HTTPException(status_code=400, detail="Use POST /api/prescriptions/{id}/amend to correct fields; safety checks re-run there")
    with http_errors():
        return rx_safety.review_prescription(rx_id, user, payload.decision, payload.notes)


@router.post("/api/pharmacist/prescriptions/{rx_id}/verify")
async def verify_rx_compat(rx_id: str, payload: RxReviewRequest, user: dict = Depends(require_role(["PHARMACIST", "ADMIN", "DOCTOR"]))):
    return await review_rx(rx_id=rx_id, payload=payload, user=user)


@router.post("/api/prescriptions/{rx_id}/amend")
async def amend_rx(rx_id: str, payload: RxAmendRequest, user: dict = Depends(require_role(["DOCTOR", "PHARMACIST"]))):
    with http_errors():
        return rx_safety.amend_prescription(rx_id, user, payload.corrected_items, payload.notes)


@router.get("/api/prescriptions/{rx_id}/audit")
async def get_rx_audit(rx_id: str, user: dict = Depends(get_current_user)):
    with http_errors():
        rx = rx_safety.get_prescription(rx_id)
    if not rx_safety.can_view(rx, user):
        raise HTTPException(status_code=403, detail="Not allowed to view this prescription")
    return {"rx_id": rx_id, "audit_events": registry.get_audit_trail(limit=200, target_like=rx_id)}


@router.get("/api/medicines/search")
async def search_medicines(q: str = "", limit: int = 200):
    items = medicine_kb.search_verified_medicines(query=q, limit=min(limit, 500))
    return {"medicines": items, "count": len(items)}


@router.post("/api/medicines/extract-label")
async def extract_medicine_label(file: UploadFile = File(...), user: dict = Depends(require_role(["PATIENT", "DOCTOR", "PHARMACIST", "ADMIN"]))):
    """Use Gemini multimodal to pre-fill Add-Medicine fields from a packaging photo."""
    raw_bytes = await file.read()
    return {"extracted": medicine_kb.extract_medicine_label_with_gemini(raw_bytes, mime_type=file.content_type or "image/png")}


@router.post("/api/medicines/submit-image")
async def submit_medicine_image(file: UploadFile = File(...), user: dict = Depends(require_role(["PATIENT", "DOCTOR", "PHARMACIST", "ADMIN"]))):
    """Extract packaging label with Gemini and submit as PENDING_VERIFICATION."""
    raw_bytes = await file.read()
    ext = medicine_kb.extract_medicine_label_with_gemini(raw_bytes, mime_type=file.content_type or "image/png")
    result = medicine_kb.submit_new_medicine(
        brand_name=ext["brand_name"], generic_name=ext["generic_name"], strength=ext["strength"] or "0 mg",
        strength_mg=ext["strength_mg"], formulation=ext["formulation"], route=ext["route"],
        manufacturer=ext["manufacturer"], submitted_by=user["sub"], submitted_role=user["role"],
    )
    return {**result, "extracted": ext}


@router.post("/api/medicines/submit")
async def submit_medicine(payload: MedicineSubmitRequest, user: dict = Depends(require_role(["PATIENT", "DOCTOR", "PHARMACIST", "ADMIN"]))):
    return medicine_kb.submit_new_medicine(
        brand_name=payload.brand_name, generic_name=payload.generic_name, strength=payload.strength,
        strength_mg=payload.strength_mg, formulation=payload.formulation, route=payload.route,
        manufacturer=payload.manufacturer, submitted_by=user["sub"], submitted_role=user["role"],
    )


@router.get("/api/medicines/pending-verification")
async def pending_medicines(user: dict = Depends(require_role(["PHARMACIST", "ADMIN", "DOCTOR"]))):
    items = medicine_kb.list_pending_medicines()
    return {"pending": items, "count": len(items)}


@router.post("/api/medicines/{med_id}/verify")
async def verify_medicine(med_id: str, payload: MedicineVerifyRequest, user: dict = Depends(require_role(["PHARMACIST", "ADMIN"]))):
    with http_errors():
        return medicine_kb.verify_new_medicine(med_id=med_id, actor_id=user["sub"], actor_role=user["role"],
                                               decision=payload.decision, notes=payload.notes)


@router.get("/api/interactions/check")
async def check_interactions(drugs: str, user: dict = Depends(get_current_user)):
    names = [d.strip() for d in drugs.split(",") if d.strip()]
    return medicine_kb.check_interactions_for_generics(names)
