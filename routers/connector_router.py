"""
HMS Connector API (Mode A plug-in): lets an existing hospital system push data into FHIRFlow
and read the live queue back, authenticated with a per-hospital API key (X-Connector-Key).

  POST /api/connector/v1/patients      upsert patients (HMS ids are namespaced per hospital)
  POST /api/connector/v1/doctors       upsert doctors on OPD duty
  POST /api/connector/v1/checkins      HMS check-in -> FHIRFlow token + WhatsApp alert
  POST /api/connector/v1/visits        completed visits (JSON) -> validated learning data
  POST /api/connector/v1/visits/csv    same, as a CSV export upload
  GET  /api/connector/v1/queue         today's live queue + ETAs for HMS display boards
"""

import csv
import hashlib
import io
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from config import DEV_CONNECTOR_KEY, get_db
import registry
from routers.deps import http_errors
from services import modules, opd_service, patient_registry

router = APIRouter(prefix="/api/connector/v1", tags=["hms-connector"])


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def ensure_dev_connector_key() -> None:
    if not DEV_CONNECTOR_KEY:
        return
    conn = get_db()
    try:
        conn.execute("INSERT OR IGNORE INTO connector_keys (key_hash, tenant_id, label) VALUES (?, 'hosp_a', 'dev key')",
                     (_hash(DEV_CONNECTOR_KEY),))
        conn.commit()
    finally:
        conn.close()


async def connector_tenant(x_connector_key: Optional[str] = Header(None)) -> str:
    if not x_connector_key:
        raise HTTPException(status_code=401, detail="Missing X-Connector-Key header")
    conn = get_db()
    try:
        row = conn.execute("SELECT tenant_id FROM connector_keys WHERE key_hash = ? AND active = 1",
                           (_hash(x_connector_key),)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=401, detail="Invalid connector key")
    return row["tenant_id"]


def _require_opd(tenant_id: str) -> None:
    if not modules.is_enabled(tenant_id, "OPD"):
        raise HTTPException(status_code=403, detail="OPD module is switched off for this hospital")


def _local_id(tenant_id: str, hms_patient_id: str) -> str:
    return f"{tenant_id}-{hms_patient_id}"


class HmsPatient(BaseModel):
    hms_patient_id: str = Field(..., min_length=1)
    first_name: str
    last_name: str = ""
    phone: Optional[str] = None
    date_of_birth: Optional[str] = None
    gender: Optional[str] = None
    weight_kg: Optional[float] = None
    allergies: List[str] = []
    current_meds: List[str] = []
    abha_id: Optional[str] = None


class HmsDoctor(BaseModel):
    doctor_id: str
    name: str
    department: str
    avg_consult_mins: float = Field(10.0, gt=0, le=120)
    available: bool = True


class HmsCheckin(BaseModel):
    hms_patient_id: str
    doctor_id: str
    visit_type: str = "WALK_IN"
    scheduled_time: Optional[str] = None


class HmsVisit(BaseModel):
    doctor_id: str
    department: str
    visit_type: str = "WALK_IN"
    service_type: str = "CONSULTATION"
    arrival_time: str
    service_start: str
    service_end: str


@router.post("/patients")
async def upsert_patients(patients: List[HmsPatient], tenant_id: str = Depends(connector_tenant)):
    out, errors = [], []
    for p in patients[:1000]:
        data = p.model_dump()
        hms_id = data.pop("hms_patient_id")
        try:
            rec = patient_registry.register_patient(tenant_id=tenant_id, patient_id=_local_id(tenant_id, hms_id), **data)
            out.append({"hms_patient_id": hms_id, "fhirflow_patient_id": rec["id"]})
        except (ValueError, PermissionError) as exc:
            errors.append({"hms_patient_id": hms_id, "error": str(exc)})
    registry.log_audit_event(agent_id=f"connector:{tenant_id}", role="SYSTEM", action="CONNECTOR_PATIENTS_UPSERT",
                             target_resource="Patient", status="SUCCESS" if not errors else "PARTIAL",
                             reasoning=f"{len(out)} upserted, {len(errors)} errors", tenant_id=tenant_id)
    return {"upserted": out, "errors": errors}


@router.post("/doctors")
async def upsert_doctors(doctors: List[HmsDoctor], tenant_id: str = Depends(connector_tenant)):
    conn = get_db()
    try:
        for d in doctors[:500]:
            other = conn.execute("SELECT tenant_id FROM doctor_opd_state WHERE doctor_id = ?", (d.doctor_id,)).fetchone()
            if other and (other["tenant_id"] or "hosp_a") != tenant_id:
                raise HTTPException(status_code=409, detail=f"doctor_id {d.doctor_id} is used by another hospital")
            conn.execute(
                """
                INSERT INTO doctor_opd_state (doctor_id, department, avg_consult_mins, delay_mins, available, tenant_id, doctor_name)
                VALUES (?, ?, ?, 0, ?, ?, ?)
                ON CONFLICT(doctor_id) DO UPDATE SET department = excluded.department, avg_consult_mins = excluded.avg_consult_mins,
                    available = excluded.available, doctor_name = excluded.doctor_name, updated_at = CURRENT_TIMESTAMP
                """,
                (d.doctor_id, d.department, d.avg_consult_mins, 1 if d.available else 0, tenant_id, d.name),
            )
        conn.commit()
    finally:
        conn.close()
    return {"upserted": len(doctors)}


@router.post("/checkins")
async def checkin(payload: HmsCheckin, tenant_id: str = Depends(connector_tenant)):
    _require_opd(tenant_id)
    pid = _local_id(tenant_id, payload.hms_patient_id)
    if not patient_registry.get_patient(pid) and patient_registry.get_patient(payload.hms_patient_id):
        pid = payload.hms_patient_id  # already a FHIRFlow id
    with http_errors():
        tok = opd_service.issue_token(tenant_id, pid, payload.doctor_id, payload.visit_type, payload.scheduled_time,
                                      issued_by=f"connector:{tenant_id}")
    return {"token_id": tok["id"], "token_number": tok["token_number"], "predicted_wait_mins": tok["predicted_wait_mins"]}


@router.post("/visits")
async def ingest_visits(visits: List[HmsVisit], tenant_id: str = Depends(connector_tenant)):
    _require_opd(tenant_id)
    result = opd_service.ingest_visit_rows(tenant_id, [v.model_dump() for v in visits[:5000]])
    opd_service.refresh_consult_averages(tenant_id)
    return result


@router.post("/visits/csv")
async def ingest_visits_csv(file: UploadFile = File(...), tenant_id: str = Depends(connector_tenant)):
    """CSV columns: doctor_id, department, visit_type, arrival_time, service_start, service_end (ISO times)."""
    _require_opd(tenant_id)
    text = (await file.read()).decode("utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))[:20000]
    required = {"doctor_id", "department", "arrival_time", "service_start", "service_end"}
    if rows and not required.issubset(rows[0].keys()):
        raise HTTPException(status_code=400, detail=f"CSV must have columns: {', '.join(sorted(required))}")
    result = opd_service.ingest_visit_rows(tenant_id, rows, source_mode="HMS_CSV")
    opd_service.refresh_consult_averages(tenant_id)
    return result


@router.get("/queue")
async def queue(department: Optional[str] = None, tenant_id: str = Depends(connector_tenant)):
    _require_opd(tenant_id)
    q = opd_service.get_live_queue(tenant_id, department)
    return {
        "queue_date": q["queue_date"],
        "doctors": [{k: d[k] for k in ("doctor_id", "doctor_name", "department", "delay_mins", "available")} for d in q["doctors"]],
        "tokens": [{k: t[k] for k in ("token_number", "doctor_id", "department", "status", "predicted_wait_mins", "visit_type")}
                   for t in q["tokens"]],
    }
