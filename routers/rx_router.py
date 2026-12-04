"""PSID-02: SafeRx Prescription Digitizer, Medicine KB & Safety Router."""

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from auth import get_current_user, require_role
import registry
from services import medicine_kb, rx_safety

router = APIRouter(tags=["psid02-saferx"])


class RxItemInput(BaseModel):
    raw_text: Optional[str] = None
    drug_name: str
    strength: str = ""
    formulation: str = "Tablet"
    dose: str = "1 tablet"
    dose_mg: Optional[float] = None
    route: str = "oral"
    frequency: str = "twice daily"
    frequency_per_day: int = 2
    duration_days: int = 5
    confidence: Any = 1.0


class RxDigitizeRequest(BaseModel):
    patient_id: str
    patient_age: int = 35
    patient_weight_kg: Optional[float] = 65.0
    patient_allergies: List[str] = []
    current_meds: List[str] = []
    notes_text: str = ""
    items: List[RxItemInput]


class RxReviewRequest(BaseModel):
    decision: str  # CONFIRMED, VERIFIED, APPROVED, REJECTED
    notes: str = ""
    corrected_items: Optional[List[Dict[str, Any]]] = None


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


@router.post("/api/prescriptions/digitize")
async def digitize_structured_rx(
    payload: RxDigitizeRequest,
    user: dict = Depends(require_role(["DOCTOR", "PHARMACIST", "ADMIN", "PATIENT"])),
):
    try:
        return rx_safety.run_saferx_pipeline(
            patient_id=payload.patient_id,
            doctor_id=user["sub"],
            patient_age=payload.patient_age,
            patient_weight_kg=payload.patient_weight_kg,
            patient_allergies=payload.patient_allergies,
            current_meds=payload.current_meds,
            raw_items=[item.model_dump() for item in payload.items],
            notes_text=payload.notes_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/prescriptions/upload")
async def upload_rx_image(
    patient_id: str = Form(...),
    patient_age: int = Form(35),
    patient_weight_kg: Optional[float] = Form(65.0),
    patient_allergies: str = Form(""),
    current_meds: str = Form(""),
    notes_text: str = Form(""),
    file: UploadFile = File(...),
    user: dict = Depends(require_role(["DOCTOR", "PHARMACIST", "ADMIN", "PATIENT"])),
):
    raw_bytes = await file.read()
    mime = file.content_type or "image/png"
    allergy_list = [a.strip() for a in patient_allergies.split(",") if a.strip()]
    med_list = [m.strip() for m in current_meds.split(",") if m.strip()]
    try:
        return rx_safety.run_saferx_pipeline(
            patient_id=patient_id,
            doctor_id=user["sub"],
            patient_age=patient_age,
            patient_weight_kg=patient_weight_kg,
            patient_allergies=allergy_list,
            current_meds=med_list,
            image_bytes=raw_bytes,
            mime_type=mime,
            image_path=file.filename,
            notes_text=notes_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/pharmacist/queue")
async def pharmacist_queue(
    status: Optional[str] = None,
    include_all: bool = True,
    user: dict = Depends(require_role(["PHARMACIST", "ADMIN", "DOCTOR", "PATIENT"])),
):
    filter_val = status if status else (None if include_all else "NEEDS_PHARMACIST_REVIEW")
    queue = rx_safety.list_prescriptions(status_filter=filter_val)
    if user["role"] == "PATIENT":
        queue = [q for q in queue if q["patient_id"] == user["sub"]]
    return {"queue": queue, "count": len(queue)}


@router.post("/api/prescriptions/{rx_id}/review")
async def review_rx(
    rx_id: str,
    payload: RxReviewRequest,
    user: dict = Depends(require_role(["DOCTOR", "PHARMACIST", "ADMIN"])),
):
    try:
        return rx_safety.review_prescription(
            rx_id=rx_id,
            actor_id=user["sub"],
            actor_role=user["role"],
            decision=payload.decision,
            notes=payload.notes,
            corrected_items=payload.corrected_items,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/pharmacist/prescriptions/{rx_id}/verify")
async def verify_rx_compat(
    rx_id: str,
    payload: RxReviewRequest,
    user: dict = Depends(require_role(["PHARMACIST", "ADMIN", "DOCTOR"])),
):
    return await review_rx(rx_id=rx_id, payload=payload, user=user)


@router.get("/api/prescriptions/{rx_id}/audit")
async def get_rx_audit(
    rx_id: str,
    user: dict = Depends(get_current_user),
):
    events = [
        e for e in registry.get_audit_trail(limit=100)
        if rx_id in str(e.get("target_resource", "")) or rx_id in str(e.get("reasoning", ""))
    ]
    return {"rx_id": rx_id, "audit_events": events}


@router.get("/api/prescriptions/drugs")
async def get_drug_catalog():
    return {"drugs": rx_safety.list_drugs()}


@router.get("/api/medicines/search")
async def search_medicines(q: str = "", limit: int = 200):
    items = medicine_kb.search_verified_medicines(query=q, limit=limit)
    return {"medicines": items, "count": len(items)}


@router.post("/api/medicines/extract-label")
async def extract_medicine_label(
    file: UploadFile = File(...),
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "PHARMACIST", "ADMIN"])),
):
    """Use Gemini 3.8 Flash multimodal to pre-fill Add-Medicine fields from a packaging photo."""
    raw_bytes = await file.read()
    mime = file.content_type or "image/png"
    extracted = medicine_kb.extract_medicine_label_with_gemini(raw_bytes, mime_type=mime)
    return {"extracted": extracted}


@router.post("/api/medicines/submit-image")
async def submit_medicine_image(
    file: UploadFile = File(...),
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "PHARMACIST", "ADMIN"])),
):
    """Extract packaging label with Gemini 3.8 Flash and submit as PENDING_VERIFICATION."""
    raw_bytes = await file.read()
    mime = file.content_type or "image/png"
    ext = medicine_kb.extract_medicine_label_with_gemini(raw_bytes, mime_type=mime)
    result = medicine_kb.submit_new_medicine(
        brand_name=ext["brand_name"],
        generic_name=ext["generic_name"],
        strength=ext["strength"] or "0 mg",
        strength_mg=ext["strength_mg"],
        formulation=ext["formulation"],
        route=ext["route"],
        manufacturer=ext["manufacturer"],
        submitted_by=user["sub"],
        submitted_role=user["role"],
    )
    return {**result, "extracted": ext}


@router.post("/api/medicines/submit")
async def submit_medicine(
    payload: MedicineSubmitRequest,
    user: dict = Depends(require_role(["PATIENT", "DOCTOR", "PHARMACIST", "ADMIN"])),
):
    return medicine_kb.submit_new_medicine(
        brand_name=payload.brand_name,
        generic_name=payload.generic_name,
        strength=payload.strength,
        strength_mg=payload.strength_mg,
        formulation=payload.formulation,
        route=payload.route,
        manufacturer=payload.manufacturer,
        submitted_by=user["sub"],
        submitted_role=user["role"],
    )


@router.get("/api/medicines/pending-verification")
async def pending_medicines(
    user: dict = Depends(require_role(["PHARMACIST", "ADMIN", "DOCTOR"])),
):
    items = medicine_kb.list_pending_medicines()
    return {"pending": items, "count": len(items)}


@router.post("/api/medicines/{med_id}/verify")
async def verify_medicine(
    med_id: str,
    payload: MedicineVerifyRequest,
    user: dict = Depends(require_role(["PHARMACIST", "ADMIN"])),
):
    try:
        return medicine_kb.verify_new_medicine(
            med_id=med_id,
            actor_id=user["sub"],
            actor_role=user["role"],
            decision=payload.decision,
            notes=payload.notes,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/interactions/check")
async def check_interactions(
    drugs: str,
    user: dict = Depends(get_current_user),
):
    names = [d.strip() for d in drugs.split(",") if d.strip()]
    return medicine_kb.check_interactions_for_generics(names)
