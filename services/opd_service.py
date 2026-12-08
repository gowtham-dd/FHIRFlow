"""
PSID-01: Smart OPD Queue Intelligence Service.

- Daily, per-hospital queues (tokens reset every local day; numbers per department per day)
- Booked appointments are served by slot time; walk-ins by arrival
- Wait prediction counts the patient currently with the doctor (remaining time) + doctor delay
- Strict status transitions; IN_CONSULTATION opens the visit (Encounter), COMPLETED closes it
- Completed visits record the REAL wait (start - check-in) and consult duration for learning
- Late-doctor rebalancing creates a proposal that front-desk staff approve before patients move
"""

import json
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from config import LOCAL_TZ, OPD_REBALANCE_DELAY_MINS, get_db, local_now, local_today
import events
import registry
from services import encounter_service, patient_registry, wait_model
from services.notification_gateway import send_patient_alert

BOOKED_GRACE_MINS = 15
VALID_TRANSITIONS = {
    "WAITING": {"CALLED", "IN_CONSULTATION", "NO_SHOW"},
    "CALLED": {"IN_CONSULTATION", "WAITING", "NO_SHOW"},
    "IN_CONSULTATION": {"COMPLETED"},
    "COMPLETED": set(),
    "NO_SHOW": set(),
}


# ---------------------------------------------------------------------------
# Wait-time prediction: trained model (services/wait_model.py) with formula fallback
# ---------------------------------------------------------------------------
def predict_wait_minutes(
    booked_ahead: int,
    walkin_ahead: int,
    avg_consult_mins: float = 10.0,
    doctor_delay_mins: int = 0,
    hour_of_day: Optional[int] = None,
    doctor_busy: bool = False,
    current_remaining_mins: float = 0.0,
) -> int:
    """
    Minutes until consultation starts for a patient in ONE doctor's queue.
    = max(model estimate for the people ahead, time left for the patient now with the doctor)
      + the doctor's reported delay.
    The model is trained offline by ml/train_wait_model.py (see models/wait_model_card.json).
    """
    learned = wait_model.predict(booked_ahead + walkin_ahead, avg_consult_mins, doctor_busy, hour=hour_of_day)
    if learned is not None:
        est = max(learned[0], float(current_remaining_mins))
        min_floor = 3 if doctor_busy else 2
        return max(min_floor, int(round(est + float(doctor_delay_mins))))
    return baseline_wait_minutes(booked_ahead, walkin_ahead, avg_consult_mins,
                                 int(round(doctor_delay_mins + current_remaining_mins)), hour_of_day)


def _format_wait_window(eta_mins: int) -> str:
    eta = max(0, int(round(eta_mins or 0)))
    if eta <= 0:
        return "0 min (Next up — please stay near the consultation room)"
    c = wait_model.card()
    margin = 4
    if c:
        m_name = c.get("model", "")
        mae = c.get("test_metrics", {}).get(m_name, {}).get("mae_min")
        if mae:
            margin = max(2, int(round(float(mae))))
    low = max(1, eta - margin)
    high = eta + margin
    return f"{low}–{high} min"


def wait_model_source() -> str:
    c = wait_model.card()
    return c["version"] if c else "baseline_formula"


def baseline_wait_minutes(
    booked_ahead: int,
    walkin_ahead: int,
    avg_consult_mins: float = 10.0,
    doctor_delay_mins: int = 0,
    hour_of_day: Optional[int] = None,
) -> int:
    """Original hand-written formula (fallback when no trained model is available)."""
    hr = hour_of_day if hour_of_day is not None else datetime.now().hour
    peak_buffer = 4.0 if 10 <= hr <= 13 else 0.0
    estimated = (
        (booked_ahead * float(avg_consult_mins) * 0.95)
        + (walkin_ahead * float(avg_consult_mins) * 1.15)
        + float(doctor_delay_mins)
        + peak_buffer
    )
    return max(2, int(round(estimated)))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _normalize_scheduled(scheduled_time: Optional[str]) -> Optional[str]:
    """Accept 'HH:MM' (today, hospital local time) or ISO; store as UTC ISO."""
    if not scheduled_time:
        return None
    s = scheduled_time.strip()
    if len(s) <= 5 and ":" in s:
        hh, mm = s.split(":")
        local = local_now().replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)
        return local.astimezone(timezone.utc).isoformat()
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if not dt.tzinfo:
        dt = dt.replace(tzinfo=LOCAL_TZ)
    return dt.astimezone(timezone.utc).isoformat()


def _queue_key(tok) -> datetime:
    """Booked patients who arrive within the grace window are served by slot; everyone else by arrival."""
    check_in = _parse(tok["check_in_time"])
    sched = _parse(tok["scheduled_time"]) if tok["visit_type"] == "BOOKED" else None
    if sched and check_in and check_in <= sched + timedelta(minutes=BOOKED_GRACE_MINS):
        return sched
    return check_in


# ---------------------------------------------------------------------------
# Reference data (doctors on OPD duty)
# ---------------------------------------------------------------------------
DEMO_DOCTORS = [
    ("doc001", "Dr. Sarah Jenkins", "Cardiology", 10.0),
    ("doc005", "Dr. Arjun Rao", "Cardiology", 9.0),
    ("doc003", "Dr. Elena Rostova", "General Medicine", 8.0),
    ("doc004", "Dr. James Wilson", "General Medicine", 9.0),
    ("doc006", "Dr. Kavya Iyer", "Orthopedics", 12.0),
]


def ensure_opd_doctors_seeded() -> None:
    """Seed hosp_a OPD doctors (ids match login accounts) and the baseline model registry row."""
    conn = get_db()
    try:
        for doc_id, name, dept, avg in DEMO_DOCTORS:
            conn.execute(
                """
                INSERT OR IGNORE INTO doctor_opd_state (doctor_id, department, avg_consult_mins, delay_mins, available, tenant_id, doctor_name)
                VALUES (?, ?, ?, 0, 1, 'hosp_a', ?)
                """,
                (doc_id, dept, avg, name),
            )
            conn.execute(
                "UPDATE doctor_opd_state SET doctor_name = COALESCE(doctor_name, ?), tenant_id = COALESCE(tenant_id, 'hosp_a') WHERE doctor_id = ?",
                (name, doc_id),
            )
        card = wait_model.card()
        if card:
            m = card["test_metrics"][card["model"]]
            exists = conn.execute("SELECT 1 FROM opd_model_versions WHERE version = ?", (card["version"],)).fetchone()
            if not exists:
                conn.execute("UPDATE opd_model_versions SET status = 'ARCHIVED' WHERE status = 'ACTIVE'")
                conn.execute(
                    "INSERT INTO opd_model_versions (version, model_type, training_rows, val_rmse_mins, status, notes) "
                    "VALUES (?, ?, ?, ?, 'ACTIVE', ?)",
                    (card["version"], card["model"], card["data"]["rows"], m["rmse_min"],
                     f"MAE {m['mae_min']} min; MAE for waits >5 min {m['mae_waited_over_5min']}; {card['rolling_wins']}"),
                )
        elif conn.execute("SELECT COUNT(*) FROM opd_model_versions").fetchone()[0] == 0:
            conn.execute(
                """
                INSERT INTO opd_model_versions (version, model_type, training_rows, val_rmse_mins, status, notes)
                VALUES ('v1.0-baseline', 'Deterministic baseline', 0, 3.8, 'ACTIVE', 'Baseline formula; no trained model file')
                """
            )
        conn.commit()
    finally:
        conn.close()


def _doctor(conn, doctor_id: str, tenant_id: str):
    return conn.execute(
        "SELECT * FROM doctor_opd_state WHERE doctor_id = ? AND COALESCE(tenant_id, 'hosp_a') = ?",
        (doctor_id, tenant_id),
    ).fetchone()


def _recompute_doctor_wait_times(conn, doctor_id: str, queue_date: Optional[str] = None) -> None:
    doc = conn.execute("SELECT * FROM doctor_opd_state WHERE doctor_id = ?", (doctor_id,)).fetchone()
    if not doc:
        return
    day = queue_date or local_today()
    avg = float(doc["avg_consult_mins"] or 10.0)
    current = conn.execute(
        "SELECT started_at FROM opd_tokens WHERE doctor_id = ? AND queue_date = ? AND status = 'IN_CONSULTATION'",
        (doctor_id, day),
    ).fetchone()
    remaining_current = 0.0
    if current and current["started_at"]:
        elapsed = (_utcnow() - _parse(current["started_at"])).total_seconds() / 60.0
        remaining_current = max(0.0, avg - elapsed)

    rows = conn.execute(
        "SELECT * FROM opd_tokens WHERE doctor_id = ? AND queue_date = ? AND status IN ('CALLED', 'WAITING')",
        (doctor_id, day),
    ).fetchall()
    called = [r for r in rows if r["status"] == "CALLED"]
    waiting = sorted((r for r in rows if r["status"] == "WAITING"), key=_queue_key)
    booked_ahead = sum(1 for r in called if r["visit_type"] == "BOOKED")
    walkin_ahead = len(called) - booked_ahead
    for row in waiting:
        pred = predict_wait_minutes(
            booked_ahead=booked_ahead,
            walkin_ahead=walkin_ahead,
            avg_consult_mins=avg,
            doctor_delay_mins=int(doc["delay_mins"] or 0),
            doctor_busy=bool(current),
            current_remaining_mins=remaining_current,
        )
        conn.execute("UPDATE opd_tokens SET predicted_wait_mins = ? WHERE id = ?", (pred, row["id"]))
        if row["visit_type"] == "BOOKED":
            booked_ahead += 1
        else:
            walkin_ahead += 1


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
def issue_token(
    tenant_id: str,
    patient_id: str,
    doctor_id: str,
    visit_type: str = "WALK_IN",
    scheduled_time: Optional[str] = None,
    issued_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Issue today's token for a REGISTERED patient with a doctor on duty at this hospital."""
    ensure_opd_doctors_seeded()
    patient = patient_registry.require_patient(patient_id, tenant_id)
    vtype = visit_type.upper()
    if vtype not in {"BOOKED", "WALK_IN"}:
        raise ValueError("visit_type must be BOOKED or WALK_IN")
    sched = _normalize_scheduled(scheduled_time) if vtype == "BOOKED" else None
    if vtype == "BOOKED" and not sched:
        raise ValueError("BOOKED tokens need scheduled_time (HH:MM or ISO)")

    day = local_today()
    conn = get_db()
    try:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        doc = _doctor(conn, doctor_id, tenant_id)
        if not doc:
            conn.execute("ROLLBACK")
            raise LookupError(f"Doctor {doctor_id} is not on OPD duty at this hospital")
        if not doc["available"]:
            conn.execute("ROLLBACK")
            raise ValueError(f"{doc['doctor_name'] or doctor_id} is not available today")
        dup = conn.execute(
            """
            SELECT token_number FROM opd_tokens WHERE patient_id = ? AND doctor_id = ? AND queue_date = ?
            AND status IN ('WAITING', 'CALLED', 'IN_CONSULTATION')
            """,
            (patient_id, doctor_id, day),
        ).fetchone()
        if dup:
            conn.execute("ROLLBACK")
            raise ValueError(f"Patient already holds active token {dup['token_number']} for this doctor today")
        department = doc["department"]
        n = conn.execute(
            "SELECT COUNT(*) FROM opd_tokens WHERE tenant_id = ? AND department = ? AND queue_date = ?",
            (tenant_id, department, day),
        ).fetchone()[0]
        prefix = "".join(c for c in department.upper() if c.isalpha())[:4] or "OPD"
        token_number = f"{prefix}-{n + 101}"
        token_id = f"TOK-{uuid.uuid4().hex[:8].upper()}"
        conn.execute(
            """
            INSERT INTO opd_tokens
            (id, token_number, patient_id, patient_name, patient_phone, doctor_id, department, visit_type,
             scheduled_time, status, predicted_wait_mins, check_in_time, tenant_id, queue_date, issued_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'WAITING', 0, ?, ?, ?, ?)
            """,
            (token_id, token_number, patient_id, patient["name"], patient["phone"], doctor_id, department, vtype,
             sched, _utcnow().isoformat(), tenant_id, day, issued_by),
        )
        _recompute_doctor_wait_times(conn, doctor_id, day)
        conn.execute("COMMIT")
        row = dict(conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (token_id,)).fetchone())
    finally:
        conn.close()

    events.publish(
        "OPD_TOKEN_ISSUED",
        {"token_id": token_id, "token_number": token_number, "doctor_id": doctor_id, "predicted_wait_mins": row["predicted_wait_mins"]},
        source_agent="OPDQueueManager",
    )
    wait_text = _format_wait_window(row["predicted_wait_mins"])
    delay_note = f" (includes +{int(doc['delay_mins'])}m doctor delay)" if (doc["delay_mins"] or 0) > 0 else ""
    send_patient_alert(
        patient_id=patient_id,
        phone=patient["phone"],
        title=f"OPD Token {token_number} Issued",
        message=f"You are in queue for {doc['doctor_name'] or doctor_id} ({department}). Estimated wait: {wait_text}{delay_note}.",
        action_required="We will alert you before your turn.",
    )
    registry.log_audit_event(
        agent_id=issued_by or patient_id, role="RECEPTIONIST" if issued_by and issued_by != patient_id else "PATIENT",
        action="OPD_TOKEN_ISSUED", target_resource=f"Appointment/{token_id}", status="SUCCESS",
        reasoning=f"{token_number} with {doctor_id} ({vtype})", patient_id=patient_id, tenant_id=tenant_id,
    )
    return row


def _get_token(conn, token_id: str):
    return conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (token_id,)).fetchone()


def assert_token_access(token: Dict[str, Any], user: Dict[str, Any]) -> None:
    role = str(user.get("role", "")).upper()
    if (user.get("tenant_id") or "hosp_a") != (token.get("tenant_id") or "hosp_a"):
        raise PermissionError("Token belongs to another hospital")
    if role == "DOCTOR" and token["doctor_id"] != user.get("sub"):
        raise PermissionError("Doctors can only update their own queue")
    if role not in {"DOCTOR", "RECEPTIONIST", "ADMIN"}:
        raise PermissionError("Not allowed to update tokens")


def get_token(token_id: str) -> Optional[Dict[str, Any]]:
    conn = get_db()
    try:
        row = _get_token(conn, token_id)
    finally:
        conn.close()
    return dict(row) if row else None


def update_token_status(token_id: str, new_status: str, user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    status_norm = new_status.upper()
    if status_norm not in VALID_TRANSITIONS:
        raise ValueError(f"Invalid status: {new_status}")
    now = _utcnow()
    now_iso = now.isoformat()
    conn = get_db()
    try:
        row = _get_token(conn, token_id)
        if not row:
            raise LookupError(f"Token {token_id} not found")
        if user:
            assert_token_access(dict(row), user)
        current = row["status"]
        if status_norm not in VALID_TRANSITIONS.get(current, set()):
            raise ValueError(f"Cannot move token from {current} to {status_norm}")
        if status_norm == "IN_CONSULTATION":
            busy = conn.execute(
                "SELECT token_number FROM opd_tokens WHERE doctor_id = ? AND queue_date = ? AND status = 'IN_CONSULTATION'",
                (row["doctor_id"], row["queue_date"]),
            ).fetchone()
            if busy:
                raise ValueError(f"Doctor is still with {busy['token_number']}; complete it first")
            conn.execute("UPDATE opd_tokens SET status = ?, started_at = ? WHERE id = ?", (status_norm, now_iso, token_id))
        elif status_norm == "COMPLETED":
            started = _parse(row["started_at"])
            checked_in = _parse(row["check_in_time"])
            actual_wait = round(max(0.0, (started - checked_in).total_seconds() / 60.0), 1)
            actual_consult = round(max(0.5, (now - started).total_seconds() / 60.0), 1)
            conn.execute("UPDATE opd_tokens SET status = ?, completed_at = ? WHERE id = ?", (status_norm, now_iso, token_id))
            conn.execute(
                """
                INSERT INTO opd_etl_records
                (id, tenant_id, source_mode, doctor_id, department, service_type, visit_type,
                 arrival_time, service_start, service_end, actual_wait_mins, actual_consult_mins)
                VALUES (?, ?, 'LIVE_OPD', ?, ?, 'CONSULTATION', ?, ?, ?, ?, ?, ?)
                """,
                (f"ETL-{uuid.uuid4().hex[:8].upper()}", row["tenant_id"] or "hosp_a", row["doctor_id"], row["department"],
                 row["visit_type"], row["check_in_time"], row["started_at"], now_iso, actual_wait, actual_consult),
            )
            doc_row = conn.execute("SELECT avg_consult_mins FROM doctor_opd_state WHERE doctor_id = ?", (row["doctor_id"],)).fetchone()
            if doc_row:
                new_avg = round(0.8 * float(doc_row["avg_consult_mins"]) + 0.2 * actual_consult, 1)
                conn.execute("UPDATE doctor_opd_state SET avg_consult_mins = ? WHERE doctor_id = ?", (new_avg, row["doctor_id"]))
        else:
            conn.execute("UPDATE opd_tokens SET status = ? WHERE id = ?", (status_norm, token_id))
        _recompute_doctor_wait_times(conn, row["doctor_id"], row["queue_date"])
        conn.commit()
    finally:
        conn.close()

    if status_norm == "IN_CONSULTATION":
        encounter_service.open_encounter(row["tenant_id"] or "hosp_a", row["patient_id"], row["doctor_id"], token_id)
    elif status_norm == "COMPLETED":
        encounter_service.close_for_token(token_id)

    updated = get_token(token_id)
    events.publish(
        "OPD_TOKEN_STATUS_UPDATED",
        {"token_id": token_id, "token_number": updated["token_number"], "status": status_norm, "doctor_id": updated["doctor_id"]},
        source_agent="OPDQueueManager",
    )
    if status_norm == "CALLED":
        send_patient_alert(
            patient_id=updated["patient_id"],
            phone=updated["patient_phone"],
            title=f"Token {updated['token_number']} Called",
            message=f"Please proceed to {updated['doctor_id']} ({updated['department']}) consultation room now.",
        )
    return updated


# ---------------------------------------------------------------------------
# Late doctor -> rebalance proposal -> staff approval
# ---------------------------------------------------------------------------
def report_doctor_delay(tenant_id: str, doctor_id: str, delay_mins: int, actor_id: str) -> Dict[str, Any]:
    """
    Record a doctor's delay. Above the threshold, propose moving WALK_IN patients (back of the
    queue first, they gain the most) to the least-loaded on-time doctor in the same department,
    only while it actually shortens their wait. Nothing moves until staff approve.
    """
    if delay_mins < 0 or delay_mins > 480:
        raise ValueError("delay_mins must be between 0 and 480")
    ensure_opd_doctors_seeded()
    day = local_today()
    proposal = None
    conn = get_db()
    try:
        doc = _doctor(conn, doctor_id, tenant_id)
        if not doc:
            raise LookupError(f"Doctor {doctor_id} not found in OPD state")
        conn.execute(
            "UPDATE doctor_opd_state SET delay_mins = ?, updated_at = CURRENT_TIMESTAMP WHERE doctor_id = ?",
            (delay_mins, doctor_id),
        )
        conn.execute(
            "UPDATE opd_rebalance_proposals SET status = 'SUPERSEDED' WHERE from_doctor_id = ? AND status = 'PENDING'",
            (doctor_id,),
        )
        _recompute_doctor_wait_times(conn, doctor_id, day)

        if delay_mins > OPD_REBALANCE_DELAY_MINS:
            peers = conn.execute(
                """
                SELECT d.*, (SELECT COUNT(*) FROM opd_tokens t WHERE t.doctor_id = d.doctor_id AND t.queue_date = ?
                             AND t.status IN ('WAITING', 'CALLED')) AS queue_len
                FROM doctor_opd_state d
                WHERE d.department = ? AND d.doctor_id != ? AND d.available = 1 AND d.delay_mins <= ?
                  AND COALESCE(d.tenant_id, 'hosp_a') = ?
                """,
                (day, doc["department"], doctor_id, OPD_REBALANCE_DELAY_MINS, tenant_id),
            ).fetchall()
            if peers:
                avg = float(doc["avg_consult_mins"] or 10.0)
                target = min(peers, key=lambda p: p["queue_len"] * float(p["avg_consult_mins"] or 10.0) + float(p["delay_mins"] or 0))
                t_avg = float(target["avg_consult_mins"] or 10.0)
                waiting = sorted(
                    conn.execute(
                        "SELECT * FROM opd_tokens WHERE doctor_id = ? AND queue_date = ? AND status = 'WAITING'",
                        (doctor_id, day),
                    ).fetchall(),
                    key=_queue_key,
                )
                late_load = delay_mins + len(waiting) * avg
                target_load = float(target["delay_mins"] or 0) + target["queue_len"] * t_avg
                moves = []
                for tok in reversed(waiting):
                    if tok["visit_type"] != "WALK_IN":
                        continue
                    if target_load + t_avg >= late_load - avg:
                        break  # moving more would not shorten anyone's wait
                    moves.append(tok)
                    late_load -= avg
                    target_load += t_avg
                if moves:
                    pid = f"RBL-{uuid.uuid4().hex[:8].upper()}"
                    conn.execute(
                        """
                        INSERT INTO opd_rebalance_proposals (id, tenant_id, from_doctor_id, to_doctor_id, delay_mins, token_ids_json, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?)
                        """,
                        (pid, tenant_id, doctor_id, target["doctor_id"], delay_mins, json.dumps([m["id"] for m in moves]), _utcnow().isoformat()),
                    )
                    proposal = {
                        "id": pid,
                        "from_doctor": doctor_id,
                        "to_doctor": target["doctor_id"],
                        "to_doctor_name": target["doctor_name"],
                        "delay_mins": delay_mins,
                        "status": "PENDING",
                        "tokens": [{"token_id": m["id"], "token_number": m["token_number"], "patient_name": m["patient_name"],
                                    "current_wait_mins": m["predicted_wait_mins"]} for m in moves],
                    }
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=actor_id, role="STAFF", action="OPD_DOCTOR_DELAY", target_resource=f"Doctor/{doctor_id}",
        status="SUCCESS", reasoning=f"Delay={delay_mins}m; proposal={proposal['id'] if proposal else 'none'}",
        tenant_id=tenant_id,
    )
    return {"doctor_id": doctor_id, "delay_mins": delay_mins, "proposal": proposal}


def list_proposals(tenant_id: str, status: str = "PENDING") -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM opd_rebalance_proposals WHERE tenant_id = ? AND status = ? ORDER BY created_at DESC",
            (tenant_id, status),
        ).fetchall()
        out = []
        for r in rows:
            ids = json.loads(r["token_ids_json"])
            toks = [dict(t) for t in (conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (i,)).fetchone() for i in ids) if t]
            names = {d["doctor_id"]: d["doctor_name"] for d in conn.execute("SELECT doctor_id, doctor_name FROM doctor_opd_state").fetchall()}
            out.append({
                **dict(r),
                "from_doctor_name": names.get(r["from_doctor_id"]),
                "to_doctor_name": names.get(r["to_doctor_id"]),
                "tokens": [{"token_id": t["id"], "token_number": t["token_number"], "patient_name": t["patient_name"],
                            "current_wait_mins": t["predicted_wait_mins"], "status": t["status"]} for t in toks],
            })
    finally:
        conn.close()
    return out


def decide_proposal(tenant_id: str, proposal_id: str, approve: bool, actor_id: str) -> Dict[str, Any]:
    moved: List[Dict[str, Any]] = []
    conn = get_db()
    try:
        prop = conn.execute(
            "SELECT * FROM opd_rebalance_proposals WHERE id = ? AND tenant_id = ?", (proposal_id, tenant_id)
        ).fetchone()
        if not prop:
            raise LookupError("Proposal not found")
        if prop["status"] != "PENDING":
            raise ValueError(f"Proposal already {prop['status']}")
        if approve:
            for tid in json.loads(prop["token_ids_json"]):
                tok = conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (tid,)).fetchone()
                # Skip tokens that changed since the proposal (called, cancelled, already moved)
                if not tok or tok["status"] != "WAITING" or tok["doctor_id"] != prop["from_doctor_id"]:
                    continue
                conn.execute(
                    "UPDATE opd_tokens SET doctor_id = ?, reassigned_from_doctor_id = ? WHERE id = ?",
                    (prop["to_doctor_id"], prop["from_doctor_id"], tid),
                )
                moved.append(dict(tok))
            _recompute_doctor_wait_times(conn, prop["to_doctor_id"])
            _recompute_doctor_wait_times(conn, prop["from_doctor_id"])
        conn.execute(
            "UPDATE opd_rebalance_proposals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
            ("APPROVED" if approve else "REJECTED", actor_id, _utcnow().isoformat(), proposal_id),
        )
        conn.commit()
        to_name = (conn.execute("SELECT doctor_name FROM doctor_opd_state WHERE doctor_id = ?", (prop["to_doctor_id"],)).fetchone() or [prop["to_doctor_id"]])[0]
    finally:
        conn.close()

    for tok in moved:
        new = get_token(tok["id"])
        events.publish("OPD_TOKEN_REBALANCED", {"token_id": tok["id"], "from": prop["from_doctor_id"], "to": prop["to_doctor_id"]},
                       source_agent="OPDRebalancer")
        send_patient_alert(
            patient_id=tok["patient_id"],
            phone=tok["patient_phone"],
            title=f"Token {tok['token_number']} moved to a free doctor",
            message=f"Your doctor is running {prop['delay_mins']} min late. You now see {to_name}; new wait: {_format_wait_window(new['predicted_wait_mins'])}.",
        )
    registry.log_audit_event(
        agent_id=actor_id, role="STAFF", action="OPD_REBALANCE_APPROVED" if approve else "OPD_REBALANCE_REJECTED",
        target_resource=f"RebalanceProposal/{proposal_id}", status="SUCCESS",
        reasoning=f"Moved {len(moved)} tokens {prop['from_doctor_id']} -> {prop['to_doctor_id']}", tenant_id=tenant_id,
    )
    return {"id": proposal_id, "status": "APPROVED" if approve else "REJECTED", "moved_count": len(moved),
            "moved_tokens": [t["token_number"] for t in moved]}


def call_patient_wait_alert(token_id: str, user: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Place a live Twilio Voice call announcing this specific patient's current wait-time window."""
    import os
    conn = get_db()
    try:
        row = _get_token(conn, token_id)
        if not row:
            raise LookupError(f"Token {token_id} not found")
        if user:
            assert_token_access(dict(row), user)
        doc = conn.execute(
            "SELECT doctor_name, delay_mins FROM doctor_opd_state WHERE doctor_id = ?",
            (row["doctor_id"],),
        ).fetchone()
    finally:
        conn.close()

    doc_name = (doc["doctor_name"] if doc and doc["doctor_name"] else row["doctor_id"])
    delay_mins = int(doc["delay_mins"] or 0) if doc else 0
    eta = int(row["predicted_wait_mins"] or 0)
    wait_text = _format_wait_window(eta)
    delay_text = f" Note that the doctor is running {delay_mins} minutes late." if delay_mins > 0 else ""
    if row["status"] == "CALLED" or eta <= 0:
        msg = f"Hello {row['patient_name']}. Your OPD token {row['token_number']} with {doc_name} in {row['department']} is ready now. Please proceed to the consultation room."
    else:
        msg = f"Hello {row['patient_name']}. Your OPD token is {row['token_number']} with {doc_name} in {row['department']}. Your estimated wait time is {wait_text}.{delay_text}"

    target_phone = (os.getenv("TWILIO_DEFAULT_TO_NUMBER") or "").strip() or row["patient_phone"]
    return send_patient_alert(
        patient_id=row["patient_id"],
        phone=target_phone,
        title=f"OPD Token {row['token_number']} Update",
        message=msg,
        channel="VOICE",
    )


def set_doctor_availability(tenant_id: str, doctor_id: str, available: bool) -> Dict[str, Any]:
    conn = get_db()
    try:
        if not _doctor(conn, doctor_id, tenant_id):
            raise LookupError("Doctor not found")
        conn.execute("UPDATE doctor_opd_state SET available = ?, updated_at = CURRENT_TIMESTAMP WHERE doctor_id = ?",
                     (1 if available else 0, doctor_id))
        conn.commit()
    finally:
        conn.close()
    return {"doctor_id": doctor_id, "available": available}


# ---------------------------------------------------------------------------
# Mode A: HMS ingestion (simulation + real connector rows)
# ---------------------------------------------------------------------------
def ingest_visit_rows(tenant_id: str, rows: List[Dict[str, Any]], source_mode: str = "HMS_CONNECTOR") -> Dict[str, Any]:
    """Validate and load completed-visit events from a hospital HMS (connector JSON or CSV)."""
    accepted, rejected = 0, []
    conn = get_db()
    try:
        for idx, r in enumerate(rows):
            try:
                arr, start, end = _parse(r["arrival_time"]), _parse(r["service_start"]), _parse(r["service_end"])
                if not (arr and start and end) or not (arr <= start < end):
                    raise ValueError("times must satisfy arrival_time <= service_start < service_end")
                doctor_id, dept = str(r["doctor_id"]).strip(), str(r["department"]).strip()
                if not doctor_id or not dept:
                    raise ValueError("doctor_id and department are required")
                vtype = str(r.get("visit_type") or "WALK_IN").upper()
                if vtype not in {"BOOKED", "WALK_IN"}:
                    raise ValueError("visit_type must be BOOKED or WALK_IN")
                wait = round((start - arr).total_seconds() / 60.0, 1)
                consult = round((end - start).total_seconds() / 60.0, 1)
                if consult > 240 or wait > 720:
                    raise ValueError("implausible duration")
                conn.execute(
                    """
                    INSERT INTO opd_etl_records
                    (id, tenant_id, source_mode, doctor_id, department, service_type, visit_type,
                     arrival_time, service_start, service_end, actual_wait_mins, actual_consult_mins)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"ETL-{uuid.uuid4().hex[:8].upper()}", tenant_id, source_mode, doctor_id, dept,
                     str(r.get("service_type") or "CONSULTATION").upper(), vtype,
                     arr.isoformat(), start.isoformat(), end.isoformat(), wait, consult),
                )
                accepted += 1
            except (KeyError, ValueError, TypeError) as exc:
                rejected.append({"row": idx + 1, "error": str(exc)})
        conn.commit()
    finally:
        conn.close()
    registry.log_audit_event(
        agent_id=f"connector:{tenant_id}", role="SYSTEM", action="OPD_VISITS_INGESTED", target_resource="opd_etl_records",
        status="SUCCESS" if not rejected else "PARTIAL", reasoning=f"accepted={accepted} rejected={len(rejected)} via {source_mode}",
        tenant_id=tenant_id,
    )
    return {"accepted": accepted, "rejected": rejected}


def simulate_hms_etl_batch(tenant_id: str = "hosp_a", batch_size: int = 8) -> Dict[str, Any]:
    """Demo only: generate synthetic completed HMS visits and push them through the real ingestion path."""
    ensure_opd_doctors_seeded()
    rng = random.Random()
    now = _utcnow()
    conn = get_db()
    try:
        docs = conn.execute(
            "SELECT doctor_id, department, avg_consult_mins FROM doctor_opd_state WHERE COALESCE(tenant_id, 'hosp_a') = ?",
            (tenant_id,),
        ).fetchall()
    finally:
        conn.close()
    rows = []
    for i in range(max(1, min(batch_size, 200))):
        doc = rng.choice(docs)
        arr = now - timedelta(minutes=90 + i * 10)
        start = arr + timedelta(minutes=round(rng.uniform(6.0, 28.0), 1))
        end = start + timedelta(minutes=round(max(5.0, float(doc["avg_consult_mins"]) + rng.uniform(-2.0, 2.5)), 1))
        rows.append({"doctor_id": doc["doctor_id"], "department": doc["department"],
                     "visit_type": "BOOKED" if i % 2 == 0 else "WALK_IN",
                     "arrival_time": arr.isoformat(), "service_start": start.isoformat(), "service_end": end.isoformat()})
    result = ingest_visit_rows(tenant_id, rows, source_mode="HMS_SIMULATION")
    refresh_consult_averages(tenant_id)
    return {"ingested_rows": result["accepted"], "rejected": result["rejected"]}


def refresh_consult_averages(tenant_id: str) -> None:
    """Update each doctor's rolling consult duration from validated history and refresh ETAs."""
    conn = get_db()
    try:
        for doc in conn.execute("SELECT doctor_id FROM doctor_opd_state WHERE COALESCE(tenant_id, 'hosp_a') = ?", (tenant_id,)).fetchall():
            avg_row = conn.execute(
                "SELECT AVG(actual_consult_mins) AS avg_c FROM (SELECT actual_consult_mins FROM opd_etl_records "
                "WHERE doctor_id = ? AND tenant_id = ? ORDER BY service_end DESC LIMIT 200)",
                (doc["doctor_id"], tenant_id),
            ).fetchone()
            if avg_row and avg_row["avg_c"]:
                conn.execute("UPDATE doctor_opd_state SET avg_consult_mins = ? WHERE doctor_id = ?",
                             (round(float(avg_row["avg_c"]), 1), doc["doctor_id"]))
            _recompute_doctor_wait_times(conn, doc["doctor_id"])
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Read models
# ---------------------------------------------------------------------------
def get_opd_notifications(tenant_id: str, limit: int = 12, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        if patient_id:
            rows = conn.execute(
                "SELECT id, patient_id, title, message, type, created_at FROM patient_notifications "
                "WHERE patient_id = ? ORDER BY created_at DESC LIMIT ?",
                (patient_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT n.id, n.patient_id, n.title, n.message, n.type, n.created_at
                FROM patient_notifications n JOIN patients p ON p.id = n.patient_id
                WHERE n.type LIKE 'OPD_%' AND COALESCE(p.tenant_id, 'hosp_a') = ?
                ORDER BY n.created_at DESC LIMIT ?
                """,
                (tenant_id, limit),
            ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def _today_tokens(conn, tenant_id: str, department: Optional[str] = None, doctor_id: Optional[str] = None):
    q = "SELECT * FROM opd_tokens WHERE COALESCE(tenant_id, 'hosp_a') = ? AND queue_date = ?"
    params: List[Any] = [tenant_id, local_today()]
    if department:
        q += " AND department = ?"
        params.append(department)
    if doctor_id:
        q += " AND doctor_id = ?"
        params.append(doctor_id)
    rows = [dict(r) for r in conn.execute(q, params).fetchall()]
    order = {"IN_CONSULTATION": 0, "CALLED": 1, "WAITING": 2, "COMPLETED": 3, "NO_SHOW": 4}
    return sorted(rows, key=lambda r: (order.get(r["status"], 9), _queue_key(r)))


def get_live_queue(tenant_id: str, department: Optional[str] = None) -> Dict[str, Any]:
    ensure_opd_doctors_seeded()
    seed_today_demo_queue(tenant_id)
    conn = get_db()
    try:
        doctors = conn.execute(
            "SELECT * FROM doctor_opd_state WHERE COALESCE(tenant_id, 'hosp_a') = ? ORDER BY department, doctor_id",
            (tenant_id,),
        ).fetchall()
        tokens = _today_tokens(conn, tenant_id, department)
        doc_map = {d["doctor_id"]: dict(d) for d in doctors}
        in_consult = {t["doctor_id"] for t in tokens if t["status"] == "IN_CONSULTATION"}
        ahead_counter: Dict[str, int] = {}
        for t in tokens:
            if t["status"] == "WAITING":
                did = t["doctor_id"]
                ahead = ahead_counter.get(did, 0)
                ahead_counter[did] = ahead + 1
                doc = doc_map.get(did, {})
                t["people_ahead"] = ahead
                t["doctor_delay_mins"] = int(doc.get("delay_mins") or 0)
                t["wait_factors"] = wait_model.explain(
                    people_ahead=ahead,
                    avg_consult_mins=float(doc.get("avg_consult_mins") or 10.0),
                    doctor_busy=(did in in_consult),
                    delay_mins=float(doc.get("delay_mins") or 0.0),
                )
            else:
                t["people_ahead"] = 0
                t["doctor_delay_mins"] = 0
                t["wait_factors"] = []
        etl_stats_row = conn.execute(
            """
            SELECT COUNT(*) AS total_visits, ROUND(AVG(actual_wait_mins), 1) AS avg_actual_wait,
                   ROUND(AVG(actual_consult_mins), 1) AS avg_actual_consult
            FROM opd_etl_records WHERE tenant_id = ?
            """,
            (tenant_id,),
        ).fetchone()
        active_model = conn.execute(
            "SELECT * FROM opd_model_versions WHERE status = 'ACTIVE' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()
    return {
        "queue_date": local_today(),
        "model_info": dict(active_model) if active_model else {"version": "v1.0-baseline", "val_rmse_mins": 3.8, "training_rows": 0},
        "model_card": _card_summary(),
        "etl_stats": dict(etl_stats_row) if etl_stats_row else {"total_visits": 0, "avg_actual_wait": 0, "avg_actual_consult": 0},
        "doctors": [dict(d) for d in doctors],
        "tokens": tokens,
        "proposals": list_proposals(tenant_id),
        "recent_alerts": get_opd_notifications(tenant_id, limit=10),
    }


def _card_summary() -> Optional[Dict[str, Any]]:
    c = wait_model.card()
    if not c:
        return None
    m = c["test_metrics"][c["model"]]
    base = c["test_metrics"]["BaselineFormula"]
    return {"version": c["version"], "model": c["model"], "synthetic_data": c["data"]["synthetic"],
            "mae_min": m["mae_min"], "mae_waited_over_5min": m["mae_waited_over_5min"],
            "within_5min_pct": m["within_5min_pct"], "baseline_mae_waited_over_5min": base["mae_waited_over_5min"],
            "rolling_wins": c["rolling_wins"]}


def get_doctor_queue(tenant_id: str, doctor_id: str) -> Dict[str, Any]:
    conn = get_db()
    try:
        doc = _doctor(conn, doctor_id, tenant_id)
        tokens = _today_tokens(conn, tenant_id, doctor_id=doctor_id)
    finally:
        conn.close()
    return {"queue_date": local_today(), "doctor": dict(doc) if doc else None, "tokens": tokens}


def get_patient_tokens(patient_id: str) -> List[Dict[str, Any]]:
    """Patient view: today's tokens with position, people ahead and live wait (no other patients' data)."""
    if patient_id == "pat001":
        seed_today_demo_queue("hosp_a")
    conn = get_db()
    try:
        mine = conn.execute(
            "SELECT * FROM opd_tokens WHERE patient_id = ? AND queue_date = ? ORDER BY check_in_time",
            (patient_id, local_today()),
        ).fetchall()
        out = []
        for t in mine:
            same = conn.execute(
                "SELECT * FROM opd_tokens WHERE doctor_id = ? AND queue_date = ? AND status IN ('CALLED', 'WAITING')",
                (t["doctor_id"], t["queue_date"]),
            ).fetchall()
            ordered = [r for r in same if r["status"] == "CALLED"] + sorted((r for r in same if r["status"] == "WAITING"), key=_queue_key)
            ahead = next((i for i, r in enumerate(ordered) if r["id"] == t["id"]), None)
            doc = conn.execute("SELECT doctor_name, delay_mins, avg_consult_mins FROM doctor_opd_state WHERE doctor_id = ?", (t["doctor_id"],)).fetchone()
            busy = conn.execute(
                "SELECT 1 FROM opd_tokens WHERE doctor_id = ? AND queue_date = ? AND status = 'IN_CONSULTATION' LIMIT 1",
                (t["doctor_id"], t["queue_date"]),
            ).fetchone() is not None
            people_ahead = ahead if t["status"] == "WAITING" else 0
            doc_delay = doc["delay_mins"] if doc else 0
            doc_avg = float(doc["avg_consult_mins"]) if doc and doc["avg_consult_mins"] else 10.0
            factors = (
                wait_model.explain(
                    people_ahead=people_ahead,
                    avg_consult_mins=doc_avg,
                    doctor_busy=busy,
                    delay_mins=float(doc_delay or 0.0),
                )
                if t["status"] == "WAITING"
                else []
            )
            out.append({
                "id": t["id"], "token_number": t["token_number"], "status": t["status"],
                "doctor_id": t["doctor_id"], "doctor_name": doc["doctor_name"] if doc else t["doctor_id"],
                "doctor_delay_mins": doc_delay, "department": t["department"],
                "visit_type": t["visit_type"], "scheduled_time": t["scheduled_time"],
                "people_ahead": people_ahead,
                "predicted_wait_mins": t["predicted_wait_mins"] if t["status"] == "WAITING" else 0,
                "wait_factors": factors,
                "reassigned_from_doctor_id": t["reassigned_from_doctor_id"], "encounter_id": t["encounter_id"],
                "check_in_time": t["check_in_time"],
            })
    finally:
        conn.close()
    return out


def seed_today_demo_queue(tenant_id: str = "hosp_a") -> None:
    """Demo convenience: if today's queue is empty, check in a few registered patients."""
    ensure_opd_doctors_seeded()
    conn = get_db()
    try:
        has = conn.execute("SELECT COUNT(*) FROM opd_tokens WHERE tenant_id = ? AND queue_date = ?",
                           (tenant_id, local_today())).fetchone()[0]
    finally:
        conn.close()
    if has:
        return
    slot = (local_now() + timedelta(minutes=10)).strftime("%H:%M")
    plan = [("pat001", "doc001", "BOOKED", slot), ("pat002", "doc001", "WALK_IN", None),
            ("pat003", "doc001", "WALK_IN", None), ("pat004", "doc005", "BOOKED", slot),
            ("pat005", "doc006", "WALK_IN", None)]
    for pid, did, vt, st in plan:
        try:
            issue_token(tenant_id, pid, did, vt, st, issued_by="recep001")
        except Exception:
            pass
