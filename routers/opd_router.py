"""PSID-01: Smart OPD Queue & Wait-Time Prediction Router."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from auth import get_current_user, require_role
from services import opd_service

router = APIRouter(tags=["psid01-opd"])


class IssueTokenRequest(BaseModel):
    patient_id: str
    patient_name: str
    doctor_id: str = "doc001"
    department: str = "Cardiology"
    visit_type: str = "WALK_IN"  # BOOKED or WALK_IN
    patient_phone: Optional[str] = None
    scheduled_time: Optional[str] = None


class UpdateTokenStatusRequest(BaseModel):
    status: str  # WAITING, CALLED, IN_CONSULTATION, COMPLETED, NO_SHOW


class DoctorDelayRequest(BaseModel):
    delay_mins: int


class WaitPredictRequest(BaseModel):
    booked_ahead: int = 2
    walkin_ahead: int = 3
    avg_consult_mins: float = 10.0
    doctor_delay_mins: int = 0


class EtlSimulateRequest(BaseModel):
    batch_size: int = 8


@router.get("/api/opd/queue")
async def get_opd_queue(
    department: Optional[str] = None,
    user: dict = Depends(get_current_user),
):
    return opd_service.get_live_queue(department=department)


@router.post("/api/opd/tokens")
async def issue_opd_token(
    payload: IssueTokenRequest,
    user: dict = Depends(require_role(["PATIENT", "RECEPTIONIST", "DOCTOR", "ADMIN"])),
):
    return opd_service.issue_token(
        patient_id=payload.patient_id,
        patient_name=payload.patient_name,
        doctor_id=payload.doctor_id,
        department=payload.department,
        visit_type=payload.visit_type,
        patient_phone=payload.patient_phone,
        scheduled_time=payload.scheduled_time,
    )


@router.post("/api/opd/tokens/{token_id}/status")
async def update_opd_token_status(
    token_id: str,
    payload: UpdateTokenStatusRequest,
    user: dict = Depends(require_role(["DOCTOR", "RECEPTIONIST", "ADMIN"])),
):
    try:
        return opd_service.update_token_status(token_id=token_id, new_status=payload.status)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/opd/doctors/{doctor_id}/delay")
async def report_doctor_delay(
    doctor_id: str,
    payload: DoctorDelayRequest,
    user: dict = Depends(require_role(["DOCTOR", "RECEPTIONIST", "ADMIN"])),
):
    try:
        return opd_service.report_doctor_delay_and_rebalance(
            doctor_id=doctor_id,
            delay_mins=payload.delay_mins,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/opd/etl/simulate")
async def simulate_hms_etl(
    payload: EtlSimulateRequest,
    user: dict = Depends(require_role(["RECEPTIONIST", "DOCTOR", "ADMIN"])),
):
    return opd_service.simulate_hms_etl_batch(batch_size=payload.batch_size)


@router.get("/api/opd/notifications")
async def get_opd_notifications(
    limit: int = 12,
    user: dict = Depends(get_current_user),
):
    return {"notifications": opd_service.get_opd_notifications(limit=limit)}


@router.post("/api/opd/predict-wait")
async def predict_wait(payload: WaitPredictRequest):
    mins = opd_service.predict_wait_minutes(
        booked_ahead=payload.booked_ahead,
        walkin_ahead=payload.walkin_ahead,
        avg_consult_mins=payload.avg_consult_mins,
        doctor_delay_mins=payload.doctor_delay_mins,
    )
    return {
        "predicted_wait_mins": mins,
        "model_source": "ml_wait_time_stub",
    }
