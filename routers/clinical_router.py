"""
Shared clinical spine: patient registry, the visit (Encounter) that links all three modules,
patient self-service views, and hospital admin settings for the plug-in model.
"""

import hashlib
import secrets
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from auth import get_current_user, require_role, tenant_of
from config import get_db
from routers.deps import http_errors
from services import consent_service, encounter_service, modules, opd_service, patient_registry, rx_safety

router = APIRouter(tags=["clinical-spine"])
STAFF = ["DOCTOR", "RECEPTIONIST", "PHARMACIST", "ADMIN", "LAB_TECH"]


class PatientRegisterRequest(BaseModel):
    first_name: str = Field(..., min_length=1)
    last_name: str = ""
    phone: Optional[str] = None
    date_of_birth: Optional[str] = None  # YYYY-MM-DD
    gender: Optional[str] = None
    weight_kg: Optional[float] = Field(None, gt=0, le=400)
    allergies: List[str] = []
    current_meds: List[str] = []
    abha_id: Optional[str] = None


class ClinicalUpdate(BaseModel):
    weight_kg: Optional[float] = Field(None, gt=0, le=400)
    allergies: Optional[List[str]] = None
    current_meds: Optional[List[str]] = None


class EncounterCreate(BaseModel):
    patient_id: str


class ModuleSwitch(BaseModel):
    enabled: bool


class ConnectorKeyCreate(BaseModel):
    label: str = "HMS connector"


# ----------------------------- patient registry -------------------------------------
@router.get("/api/registry/patients")
async def search_patients(q: str = "", user: dict = Depends(require_role(STAFF))):
    return {"patients": patient_registry.list_patients(tenant_of(user), q)}


@router.post("/api/registry/patients")
async def register_patient(payload: PatientRegisterRequest, user: dict = Depends(require_role(["RECEPTIONIST", "ADMIN", "DOCTOR"]))):
    with http_errors():
        return patient_registry.register_patient(tenant_id=tenant_of(user), **payload.model_dump())


@router.get("/api/registry/patients/{patient_id}")
async def get_patient(patient_id: str, user: dict = Depends(get_current_user)):
    p = patient_registry.get_patient(patient_id)
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    if not patient_registry.can_view_patient(user, p):
        raise HTTPException(status_code=403, detail="Not allowed to view this patient")
    return p


@router.patch("/api/registry/patients/{patient_id}/clinical")
async def update_clinical(patient_id: str, payload: ClinicalUpdate, user: dict = Depends(get_current_user)):
    """Weight, allergies and current medicines (staff of the hospital, or the patient for themselves)."""
    p = patient_registry.get_patient(patient_id)
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    if not patient_registry.can_view_patient(user, p) or user["role"] in {"RECEPTIONIST", "LAB_TECH"}:
        raise HTTPException(status_code=403, detail="Not allowed to change clinical details")
    with http_errors():
        updated = patient_registry.update_clinical(patient_id, payload.weight_kg, payload.allergies, payload.current_meds)
    import registry
    registry.log_audit_event(agent_id=user["sub"], role=user["role"], action="PATIENT_CLINICAL_UPDATED",
                             target_resource=f"Patient/{patient_id}", status="SUCCESS",
                             reasoning=str(payload.model_dump(exclude_none=True)), patient_id=patient_id,
                             tenant_id=p["tenant_id"])
    return updated


# ----------------------------- patient self-service ---------------------------------
@router.get("/api/me/patient")
async def my_profile(user: dict = Depends(require_role(["PATIENT"]))):
    p = patient_registry.get_patient(user["sub"])
    if not p:
        raise HTTPException(status_code=404, detail="Patient profile not found")
    return p


@router.get("/api/me/prescriptions")
async def my_prescriptions(user: dict = Depends(require_role(["PATIENT"]))):
    return {"prescriptions": rx_safety.list_prescriptions(user)}


@router.get("/api/me/overview")
async def my_overview(user: dict = Depends(require_role(["PATIENT"]))):
    """Everything the patient needs on one screen: today's token, pending requests, consents, Rx."""
    pid = user["sub"]
    return {
        "patient": patient_registry.get_patient(pid),
        "tokens": opd_service.get_patient_tokens(pid),
        "pending_requests": consent_service.list_requests(patient_id=pid, status="PENDING"),
        "consents": consent_service.list_consents_for_patient(pid),
        "prescriptions": rx_safety.list_prescriptions(user),
        "reports": consent_service.search_consented_reports(pid, "PATIENT", "", pid),
    }


# ----------------------------- encounters (the visit) -------------------------------
@router.post("/api/encounters")
async def start_encounter(payload: EncounterCreate, user: dict = Depends(require_role(["DOCTOR"]))):
    """Ad-hoc visit (no OPD token), e.g. ward round or teleconsult."""
    with http_errors():
        patient_registry.require_patient(payload.patient_id, tenant_of(user))
        return encounter_service.open_encounter(tenant_of(user), payload.patient_id, user["sub"])


@router.get("/api/encounters")
async def my_encounters(status: Optional[str] = None, user: dict = Depends(require_role(["DOCTOR"]))):
    return {"encounters": encounter_service.list_for_doctor(user["sub"], status)}


@router.get("/api/encounters/{encounter_id}")
async def encounter_view(encounter_id: str, user: dict = Depends(require_role(["DOCTOR", "ADMIN"]))):
    """One visit: patient context + token + record access state + visible reports + prescriptions."""
    enc = encounter_service.get_encounter(encounter_id)
    if not enc:
        raise HTTPException(status_code=404, detail="Encounter not found")
    with http_errors():
        encounter_service.assert_doctor_owns(enc, user)
    pid = enc["patient_id"]
    token = opd_service.get_token(enc["token_id"]) if enc["token_id"] else None
    consents = [c for c in consent_service.list_consents_for_grantee(user["sub"], pid) if c["status"] == "ACTIVE"]
    pending = consent_service.list_requests(patient_id=pid, requester_id=user["sub"], status="PENDING")
    reports = consent_service.search_consented_reports(user["sub"], user["role"], "", pid, audit=False)
    return {
        "encounter": enc,
        "patient": patient_registry.get_patient(pid),
        "token": token,
        "record_access": {"active_consents": consents, "pending_request": pending[0] if pending else None},
        "reports": reports,
        "prescriptions": rx_safety.list_prescriptions(user, encounter_id=encounter_id),
    }


@router.post("/api/encounters/{encounter_id}/close")
async def close_encounter(encounter_id: str, user: dict = Depends(require_role(["DOCTOR"]))):
    enc = encounter_service.get_encounter(encounter_id)
    if not enc:
        raise HTTPException(status_code=404, detail="Encounter not found")
    with http_errors():
        encounter_service.assert_doctor_owns(enc, user)
    return encounter_service.close_encounter(encounter_id)


# ----------------------------- hospital admin (plug-in) -----------------------------
@router.get("/api/admin/modules")
async def get_modules(user: dict = Depends(require_role(["ADMIN"]))):
    return {"tenant_id": tenant_of(user), "modules": modules.list_modules(tenant_of(user))}


@router.put("/api/admin/modules/{module}")
async def switch_module(module: str, payload: ModuleSwitch, user: dict = Depends(require_role(["ADMIN"]))):
    with http_errors():
        return modules.set_module(tenant_of(user), module, payload.enabled, user["sub"])


@router.post("/api/admin/connector-keys")
async def create_connector_key(payload: ConnectorKeyCreate, user: dict = Depends(require_role(["ADMIN"]))):
    """Issue an HMS connector API key for this hospital. The plaintext key is shown only once."""
    key = f"ffc_{secrets.token_urlsafe(32)}"
    conn = get_db()
    try:
        conn.execute("INSERT INTO connector_keys (key_hash, tenant_id, label) VALUES (?, ?, ?)",
                     (hashlib.sha256(key.encode()).hexdigest(), tenant_of(user), payload.label))
        conn.commit()
    finally:
        conn.close()
    import registry
    registry.log_audit_event(agent_id=user["sub"], role="ADMIN", action="CONNECTOR_KEY_CREATED",
                             target_resource="ConnectorKey", status="SUCCESS", reasoning=payload.label,
                             tenant_id=tenant_of(user))
    return {"api_key": key, "tenant_id": tenant_of(user), "label": payload.label}
