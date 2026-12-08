"""PSID-01: Smart OPD Queue & Wait-Time Prediction Router."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from auth import get_current_user, require_role, tenant_of
from routers.deps import http_errors, require_module
from services import opd_service

router = APIRouter(tags=["psid01-opd"], dependencies=[Depends(require_module("OPD"))])
STAFF = ["RECEPTIONIST", "DOCTOR", "ADMIN"]


class IssueTokenRequest(BaseModel):
    patient_id: Optional[str] = None  # ignored for patients (always themselves)
    doctor_id: str
    visit_type: str = "WALK_IN"  # BOOKED or WALK_IN
    scheduled_time: Optional[str] = None  # HH:MM (hospital time) or ISO, required for BOOKED


class UpdateTokenStatusRequest(BaseModel):
    status: str  # CALLED, IN_CONSULTATION, COMPLETED, NO_SHOW, WAITING


class DoctorDelayRequest(BaseModel):
    delay_mins: int = Field(..., ge=0, le=480)


class AvailabilityRequest(BaseModel):
    available: bool


class WaitPredictRequest(BaseModel):
    booked_ahead: int = 2
    walkin_ahead: int = 3
    avg_consult_mins: float = 10.0
    doctor_delay_mins: int = 0


class EtlSimulateRequest(BaseModel):
    batch_size: int = Field(8, ge=1, le=200)


class TestSmsRequest(BaseModel):
    phone: str
    patient_name: str = "Aarav Sharma"
    token_number: str = "CARD-105"
    doctor_name: str = "Dr. Sarah Jenkins"
    department: str = "Cardiology"
    estimated_wait_mins: int = 15


@router.get("/api/opd/queue")
async def get_opd_queue(department: Optional[str] = None, user: dict = Depends(require_role(STAFF + ["PHARMACIST"]))):
    """Full hospital queue (names, statuses) for staff only."""
    return opd_service.get_live_queue(tenant_of(user), department=department)


@router.get("/api/opd/doctors")
async def opd_doctors(user: dict = Depends(get_current_user)):
    """Doctor directory for booking (no patient data)."""
    q = opd_service.get_live_queue(tenant_of(user))
    return {"doctors": [{k: d[k] for k in ("doctor_id", "doctor_name", "department", "available", "delay_mins")}
                        for d in q["doctors"]]}


@router.get("/api/opd/my-tokens")
async def my_tokens(user: dict = Depends(require_role(["PATIENT"]))):
    """Patient view: own tokens today with people ahead and live wait."""
    return {"tokens": opd_service.get_patient_tokens(user["sub"])}


@router.get("/api/opd/doctor-queue")
async def doctor_queue(doctor_id: Optional[str] = None, user: dict = Depends(require_role(STAFF))):
    target = user["sub"] if user["role"] == "DOCTOR" else doctor_id
    if not target:
        raise HTTPException(status_code=400, detail="doctor_id is required")
    return opd_service.get_doctor_queue(tenant_of(user), target)


@router.post("/api/opd/tokens")
async def issue_opd_token(payload: IssueTokenRequest, user: dict = Depends(require_role(["PATIENT", "RECEPTIONIST", "ADMIN"]))):
    patient_id = user["sub"] if user["role"] == "PATIENT" else payload.patient_id
    if not patient_id:
        raise HTTPException(status_code=400, detail="patient_id is required")
    with http_errors():
        return opd_service.issue_token(
            tenant_id=tenant_of(user), patient_id=patient_id, doctor_id=payload.doctor_id,
            visit_type=payload.visit_type, scheduled_time=payload.scheduled_time, issued_by=user["sub"],
        )


@router.post("/api/opd/tokens/{token_id}/status")
async def update_opd_token_status(token_id: str, payload: UpdateTokenStatusRequest, user: dict = Depends(require_role(STAFF))):
    with http_errors():
        return opd_service.update_token_status(token_id=token_id, new_status=payload.status, user=user)


@router.post("/api/opd/tokens/{token_id}/call-alert")
async def call_patient_wait_alert(token_id: str, user: dict = Depends(require_role(STAFF))):
    with http_errors():
        return opd_service.call_patient_wait_alert(token_id=token_id, user=user)


@router.post("/api/opd/doctors/{doctor_id}/delay")
async def report_doctor_delay(doctor_id: str, payload: DoctorDelayRequest, user: dict = Depends(require_role(STAFF))):
    if user["role"] == "DOCTOR" and user["sub"] != doctor_id:
        raise HTTPException(status_code=403, detail="Doctors can only report their own delay")
    with http_errors():
        return opd_service.report_doctor_delay(tenant_of(user), doctor_id, payload.delay_mins, user["sub"])


@router.post("/api/opd/doctors/{doctor_id}/availability")
async def set_availability(doctor_id: str, payload: AvailabilityRequest, user: dict = Depends(require_role(["RECEPTIONIST", "ADMIN"]))):
    with http_errors():
        return opd_service.set_doctor_availability(tenant_of(user), doctor_id, payload.available)


@router.get("/api/opd/rebalance-proposals")
async def list_proposals(user: dict = Depends(require_role(["RECEPTIONIST", "ADMIN"]))):
    return {"proposals": opd_service.list_proposals(tenant_of(user))}


@router.post("/api/opd/rebalance-proposals/{proposal_id}/approve")
async def approve_proposal(proposal_id: str, user: dict = Depends(require_role(["RECEPTIONIST", "ADMIN"]))):
    with http_errors():
        return opd_service.decide_proposal(tenant_of(user), proposal_id, True, user["sub"])


@router.post("/api/opd/rebalance-proposals/{proposal_id}/reject")
async def reject_proposal(proposal_id: str, user: dict = Depends(require_role(["RECEPTIONIST", "ADMIN"]))):
    with http_errors():
        return opd_service.decide_proposal(tenant_of(user), proposal_id, False, user["sub"])


@router.post("/api/opd/etl/simulate")
async def simulate_hms_etl(payload: EtlSimulateRequest, user: dict = Depends(require_role(["ADMIN"]))):
    """Demo only: synthetic HMS visits through the real ingestion path. Real hospitals use /api/connector/v1."""
    return opd_service.simulate_hms_etl_batch(tenant_of(user), batch_size=payload.batch_size)


@router.get("/api/opd/notifications")
async def get_opd_notifications(limit: int = 12, user: dict = Depends(get_current_user)):
    if user["role"] == "PATIENT":
        return {"notifications": opd_service.get_opd_notifications(tenant_of(user), limit, patient_id=user["sub"])}
    if user["role"] not in {"RECEPTIONIST", "DOCTOR", "ADMIN"}:
        raise HTTPException(status_code=403, detail="Not allowed")
    return {"notifications": opd_service.get_opd_notifications(tenant_of(user), limit)}


@router.post("/api/opd/notifications/test-sms")
async def send_test_opd_sms(
    payload: TestSmsRequest,
    user: dict = Depends(require_role(["RECEPTIONIST", "DOCTOR", "ADMIN", "PATIENT"])),
):
    """Send an OPD wait-time SMS via Twilio (falls back to DEMO_LOG if Twilio env vars are unset)."""
    from services.notification_gateway import send_patient_alert

    return send_patient_alert(
        patient_id=user["sub"] if user["role"] == "PATIENT" else "pat001",
        phone=payload.phone,
        channel="SMS",
        title=f"Hospital-OS · OPD Token {payload.token_number}",
        message=(
            f"Hello {payload.patient_name}, your OPD token {payload.token_number} with "
            f"{payload.doctor_name} ({payload.department}) is confirmed. "
            f"Estimated wait time: ~{payload.estimated_wait_mins} mins."
        ),
        action_required="Please arrive 10 minutes before your turn.",
    )


@router.get("/api/opd/model-card")
async def model_card(user: dict = Depends(get_current_user)):
    """Accuracy, data and selection reasons of the active wait-time model."""
    from services import wait_model
    return wait_model.card() or {"model": "baseline_formula", "note": "No trained model file found"}


@router.post("/api/opd/predict-wait")
async def predict_wait(payload: WaitPredictRequest):
    """Public what-if estimator (no patient data)."""
    mins = opd_service.predict_wait_minutes(
        booked_ahead=payload.booked_ahead, walkin_ahead=payload.walkin_ahead,
        avg_consult_mins=payload.avg_consult_mins, doctor_delay_mins=payload.doctor_delay_mins,
    )
    return {"predicted_wait_mins": mins, "model_source": opd_service.wait_model_source()}
