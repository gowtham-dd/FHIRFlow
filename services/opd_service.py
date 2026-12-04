"""
PSID-01: Smart OPD Queue Intelligence Service.
Connects Data Level (SQLite tokens, ETL records, model versions, notifications),
Backend Level (ML wait-time stub, HMS ETL simulation, late-doctor rebalancing),
and UI Level (live queue, workload, and SMS/WhatsApp alert feed).
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
import random
import uuid

from config import OPD_REBALANCE_DELAY_MINS, get_db
import events
import registry
from services.notification_gateway import send_patient_alert


# ---------------------------------------------------------------------------
# ML Wait-Time Prediction Stub (Drop-in Interface for Real scikit-learn/XGBoost)
# ---------------------------------------------------------------------------
def predict_wait_minutes(
    booked_ahead: int,
    walkin_ahead: int,
    avg_consult_mins: float = 10.0,
    doctor_delay_mins: int = 0,
    hour_of_day: Optional[int] = None,
) -> int:
    """
    ML Model Stub for wait-time prediction.
    Replace this body with a trained scikit-learn/XGBoost regressor when wired.
    """
    hr = hour_of_day if hour_of_day is not None else datetime.now().hour
    peak_buffer = 4.0 if 10 <= hr <= 13 else 0.0
    estimated = (
        (booked_ahead * float(avg_consult_mins) * 0.95)
        + (walkin_ahead * float(avg_consult_mins) * 1.15)
        + float(doctor_delay_mins)
        + peak_buffer
    )
    return max(2, int(round(estimated)))


def ensure_opd_doctors_seeded() -> None:
    """Seed doctors, initial model stub version, simulated ETL history, and live OPD queue if empty."""
    conn = get_db()
    try:
        doc_count = conn.execute("SELECT COUNT(*) FROM doctor_opd_state").fetchone()[0]
        if doc_count == 0:
            seeds = [
                ("doc001", "Cardiology", 10.0, 0, 1),
                ("doc005", "Cardiology", 9.0, 0, 1),
                ("doc002", "Orthopedics", 12.0, 0, 1),
                ("doc003", "General Medicine", 8.0, 0, 1),
                ("doc004", "General Medicine", 9.0, 0, 1),
            ]
            conn.executemany(
                "INSERT OR IGNORE INTO doctor_opd_state (doctor_id, department, avg_consult_mins, delay_mins, available) VALUES (?, ?, ?, ?, ?)",
                seeds,
            )

        model_count = conn.execute("SELECT COUNT(*) FROM opd_model_versions").fetchone()[0]
        if model_count == 0:
            conn.execute(
                """
                INSERT INTO opd_model_versions (version, model_type, training_rows, val_rmse_mins, status, notes)
                VALUES ('v1.0-stub', 'Deterministic+BaselineStub', 250, 3.8, 'ACTIVE', 'Initial baseline stub ready for real ML swap')
                """
            )

        etl_count = conn.execute("SELECT COUNT(*) FROM opd_etl_records").fetchone()[0]
        if etl_count == 0:
            now = datetime.now(timezone.utc)
            etl_rows = []
            for idx, (doc_id, dept, avg_c) in enumerate(
                [
                    ("doc001", "Cardiology", 10.5),
                    ("doc001", "Cardiology", 9.5),
                    ("doc005", "Cardiology", 8.8),
                    ("doc002", "Orthopedics", 12.2),
                    ("doc003", "General Medicine", 8.1),
                ]
            ):
                arr = now - timedelta(minutes=60 + idx * 15)
                start = arr + timedelta(minutes=12 + idx * 2)
                end = start + timedelta(minutes=avg_c)
                etl_rows.append(
                    (
                        f"ETL-SEED-{idx+1}",
                        "hosp_a",
                        "HMS_SIMULATION",
                        doc_id,
                        dept,
                        "CONSULTATION",
                        "BOOKED" if idx % 2 == 0 else "WALK_IN",
                        arr.isoformat(),
                        start.isoformat(),
                        end.isoformat(),
                        round(12 + idx * 2, 1),
                        avg_c,
                    )
                )
            conn.executemany(
                """
                INSERT INTO opd_etl_records
                (id, tenant_id, source_mode, doctor_id, department, service_type, visit_type,
                 arrival_time, service_start, service_end, actual_wait_mins, actual_consult_mins)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                etl_rows,
            )

        tok_count = conn.execute("SELECT COUNT(*) FROM opd_tokens").fetchone()[0]
        if tok_count == 0:
            now = datetime.now(timezone.utc)
            seed_tokens = [
                ("TOK-SEED-1", "CARD-101", "pat001", "Robert Johnson", "+91-9876500001", "doc001", "Cardiology", "BOOKED", "IN_CONSULTATION", (now - timedelta(minutes=20)).isoformat()),
                ("TOK-SEED-2", "CARD-102", "pat002", "Mary Smith", "+91-9876500002", "doc001", "Cardiology", "WALK_IN", "WAITING", (now - timedelta(minutes=12)).isoformat()),
                ("TOK-SEED-3", "CARD-103", "pat003", "David Miller", "+91-9876500003", "doc001", "Cardiology", "WALK_IN", "WAITING", (now - timedelta(minutes=6)).isoformat()),
                ("TOK-SEED-4", "CARD-104", "pat001", "Aarav Sharma", "+91-9876500004", "doc005", "Cardiology", "BOOKED", "WAITING", (now - timedelta(minutes=5)).isoformat()),
                ("TOK-SEED-5", "ORTH-101", "pat002", "Priya Nair", "+91-9876500005", "doc002", "Orthopedics", "WALK_IN", "WAITING", (now - timedelta(minutes=4)).isoformat()),
            ]
            for tid, tnum, pid, pname, phone, doc_id, dept, vtype, st, checkin in seed_tokens:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO opd_tokens
                    (id, token_number, patient_id, patient_name, patient_phone, doctor_id, department,
                     visit_type, status, predicted_wait_mins, check_in_time)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (tid, tnum, pid, pname, phone, doc_id, dept, vtype, st, checkin),
                )
            for doc_id in ("doc001", "doc005", "doc002", "doc003", "doc004"):
                _recompute_doctor_wait_times(conn, doc_id)

        conn.commit()
    finally:
        conn.close()


def _recompute_doctor_wait_times(conn, doctor_id: str) -> None:
    doc = conn.execute("SELECT * FROM doctor_opd_state WHERE doctor_id = ?", (doctor_id,)).fetchone()
    if not doc:
        return
    waiting = conn.execute(
        "SELECT id, visit_type FROM opd_tokens WHERE doctor_id = ? AND status = 'WAITING' ORDER BY check_in_time ASC",
        (doctor_id,),
    ).fetchall()

    booked_ahead = 0
    walkin_ahead = 0
    for row in waiting:
        pred = predict_wait_minutes(
            booked_ahead=booked_ahead,
            walkin_ahead=walkin_ahead,
            avg_consult_mins=doc["avg_consult_mins"],
            doctor_delay_mins=doc["delay_mins"],
        )
        conn.execute("UPDATE opd_tokens SET predicted_wait_mins = ? WHERE id = ?", (pred, row["id"]))
        if row["visit_type"] == "BOOKED":
            booked_ahead += 1
        else:
            walkin_ahead += 1


def issue_token(
    patient_id: str,
    patient_name: str,
    doctor_id: str,
    department: str,
    visit_type: str = "WALK_IN",
    patient_phone: Optional[str] = None,
    scheduled_time: Optional[str] = None,
) -> Dict[str, Any]:
    ensure_opd_doctors_seeded()
    vtype = visit_type.upper()
    if vtype not in {"BOOKED", "WALK_IN"}:
        vtype = "WALK_IN"

    conn = get_db()
    try:
        doc = conn.execute("SELECT * FROM doctor_opd_state WHERE doctor_id = ?", (doctor_id,)).fetchone()
        if not doc:
            conn.execute(
                "INSERT INTO doctor_opd_state (doctor_id, department, avg_consult_mins, delay_mins, available) VALUES (?, ?, 10.0, 0, 1)",
                (doctor_id, department),
            )

        total_existing = conn.execute("SELECT COUNT(*) FROM opd_tokens WHERE department = ?", (department,)).fetchone()[0]
        prefix = "".join(c for c in department.upper() if c.isalpha())[:4] or "OPD"
        token_number = f"{prefix}-{total_existing + 101}"
        token_id = f"TOK-{uuid.uuid4().hex[:8].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO opd_tokens
            (id, token_number, patient_id, patient_name, patient_phone, doctor_id, department,
             visit_type, scheduled_time, status, predicted_wait_mins, check_in_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'WAITING', 0, ?)
            """,
            (token_id, token_number, patient_id, patient_name, patient_phone, doctor_id, department, vtype, scheduled_time, now_iso),
        )
        _recompute_doctor_wait_times(conn, doctor_id)
        conn.commit()

        row = conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (token_id,)).fetchone()
    finally:
        conn.close()

    events.publish(
        "OPD_TOKEN_ISSUED",
        {"token_id": token_id, "token_number": token_number, "doctor_id": doctor_id, "predicted_wait_mins": row["predicted_wait_mins"]},
        source_agent="OPDQueueManager",
    )
    send_patient_alert(
        patient_id=patient_id,
        phone=patient_phone,
        title=f"OPD Token {token_number} Issued",
        message=f"You are in queue for {doctor_id} ({department}). Estimated wait: ~{row['predicted_wait_mins']} mins.",
        action_required="Please arrive 10 minutes before your turn.",
    )

    return dict(row)


def update_token_status(token_id: str, new_status: str) -> Dict[str, Any]:
    status_norm = new_status.upper()
    if status_norm not in {"WAITING", "CALLED", "IN_CONSULTATION", "COMPLETED", "NO_SHOW"}:
        raise ValueError(f"Invalid status: {new_status}")

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (token_id,)).fetchone()
        if not row:
            raise ValueError(f"Token {token_id} not found")

        if status_norm == "IN_CONSULTATION":
            conn.execute("UPDATE opd_tokens SET status = ?, started_at = ? WHERE id = ?", (status_norm, now_iso, token_id))
        elif status_norm == "COMPLETED":
            started_iso = row["started_at"] or (now - timedelta(minutes=9)).isoformat()
            conn.execute(
                "UPDATE opd_tokens SET status = ?, started_at = COALESCE(started_at, ?), completed_at = ? WHERE id = ?",
                (status_norm, started_iso, now_iso, token_id),
            )
            # Feed completed visit into continuous ETL table & update rolling avg_consult_mins
            actual_consult = max(4.0, round((now - datetime.fromisoformat(started_iso.replace("Z", "+00:00"))).total_seconds() / 60.0, 1))
            actual_wait = max(1.0, float(row["predicted_wait_mins"] or 8.0))
            conn.execute(
                """
                INSERT INTO opd_etl_records
                (id, tenant_id, source_mode, doctor_id, department, service_type, visit_type,
                 arrival_time, service_start, service_end, actual_wait_mins, actual_consult_mins)
                VALUES (?, 'hosp_a', 'LIVE_OPD', ?, ?, 'CONSULTATION', ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"ETL-{uuid.uuid4().hex[:8].upper()}",
                    row["doctor_id"],
                    row["department"],
                    row["visit_type"],
                    row["check_in_time"],
                    started_iso,
                    now_iso,
                    actual_wait,
                    actual_consult,
                ),
            )
            doc_row = conn.execute("SELECT avg_consult_mins FROM doctor_opd_state WHERE doctor_id = ?", (row["doctor_id"],)).fetchone()
            if doc_row:
                new_avg = round(0.8 * float(doc_row["avg_consult_mins"]) + 0.2 * actual_consult, 1)
                conn.execute("UPDATE doctor_opd_state SET avg_consult_mins = ? WHERE doctor_id = ?", (new_avg, row["doctor_id"]))
        else:
            conn.execute("UPDATE opd_tokens SET status = ? WHERE id = ?", (status_norm, token_id))

        _recompute_doctor_wait_times(conn, row["doctor_id"])
        conn.commit()
        updated = conn.execute("SELECT * FROM opd_tokens WHERE id = ?", (token_id,)).fetchone()
    finally:
        conn.close()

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
    return dict(updated)


def simulate_hms_etl_batch(batch_size: int = 8) -> Dict[str, Any]:
    """
    Mode A HMS Plugin Simulation + ML Stub Retraining Trigger.
    Simulates continuous ingestion of completed HMS OPD visits, updates doctor
    consultation durations, logs a validated stub model version, and refreshes live queue ETAs.
    """
    ensure_opd_doctors_seeded()
    rng = random.Random()
    now = datetime.now(timezone.utc)

    conn = get_db()
    try:
        docs = conn.execute("SELECT doctor_id, department, avg_consult_mins FROM doctor_opd_state").fetchall()
        inserted = 0
        for i in range(max(1, batch_size)):
            doc = rng.choice(docs)
            wait_m = round(rng.uniform(6.0, 28.0), 1)
            consult_m = round(max(5.0, float(doc["avg_consult_mins"]) + rng.uniform(-2.0, 2.5)), 1)
            arr = now - timedelta(minutes=90 + i * 10)
            start = arr + timedelta(minutes=wait_m)
            end = start + timedelta(minutes=consult_m)
            vtype = "BOOKED" if i % 2 == 0 else "WALK_IN"
            conn.execute(
                """
                INSERT INTO opd_etl_records
                (id, tenant_id, source_mode, doctor_id, department, service_type, visit_type,
                 arrival_time, service_start, service_end, actual_wait_mins, actual_consult_mins)
                VALUES (?, 'hosp_a', 'HMS_SIMULATION', ?, ?, 'CONSULTATION', ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"ETL-{uuid.uuid4().hex[:8].upper()}",
                    doc["doctor_id"],
                    doc["department"],
                    vtype,
                    arr.isoformat(),
                    start.isoformat(),
                    end.isoformat(),
                    wait_m,
                    consult_m,
                ),
            )
            inserted += 1

        # Update doctor average consult durations from ETL history
        for doc in docs:
            avg_row = conn.execute(
                "SELECT AVG(actual_consult_mins) AS avg_c FROM opd_etl_records WHERE doctor_id = ?",
                (doc["doctor_id"],),
            ).fetchone()
            if avg_row and avg_row["avg_c"]:
                conn.execute(
                    "UPDATE doctor_opd_state SET avg_consult_mins = ?, updated_at = CURRENT_TIMESTAMP WHERE doctor_id = ?",
                    (round(float(avg_row["avg_c"]), 1), doc["doctor_id"]),
                )
            _recompute_doctor_wait_times(conn, doc["doctor_id"])

        total_etl = conn.execute("SELECT COUNT(*) FROM opd_etl_records").fetchone()[0]
        ver_num = conn.execute("SELECT COUNT(*) FROM opd_model_versions").fetchone()[0] + 1
        new_version = f"v1.{ver_num}-stub"
        # Simulated validation RMSE improves slightly as more hospital data accumulates
        new_rmse = round(max(2.1, 3.8 - min(1.4, total_etl * 0.02)), 2)

        conn.execute("UPDATE opd_model_versions SET status = 'ARCHIVED' WHERE status = 'ACTIVE'")
        conn.execute(
            """
            INSERT INTO opd_model_versions (version, model_type, training_rows, val_rmse_mins, status, notes)
            VALUES (?, 'Deterministic+BaselineStub', ?, ?, 'ACTIVE', ?)
            """,
            (
                new_version,
                total_etl,
                new_rmse,
                f"Promoted after ingesting {inserted} simulated HMS visits (total {total_etl}).",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    events.publish(
        "OPD_ETL_RETRAINED",
        {"ingested": inserted, "total_etl_rows": total_etl, "model_version": new_version, "val_rmse_mins": new_rmse},
        source_agent="OPDETLPipeline",
    )
    registry.log_audit_event(
        agent_id="OPDETLPipeline",
        role="ADMIN",
        action="OPD_ETL_SIMULATE_RETRAIN",
        target_resource=f"Model/{new_version}",
        status="SUCCESS",
        reasoning=f"Ingested {inserted} HMS visits; promoted {new_version} (val RMSE {new_rmse}m).",
    )

    return {
        "ingested_rows": inserted,
        "total_etl_rows": total_etl,
        "promoted_model": new_version,
        "val_rmse_mins": new_rmse,
    }


def report_doctor_delay_and_rebalance(doctor_id: str, delay_mins: int) -> Dict[str, Any]:
    """
    Update doctor delay and automatically rebalance eligible WAITING WALK_IN tokens
    to the least-loaded available doctor in the same department when delay > threshold.
    """
    ensure_opd_doctors_seeded()
    reassigned: List[Dict[str, Any]] = []

    conn = get_db()
    try:
        doc = conn.execute("SELECT * FROM doctor_opd_state WHERE doctor_id = ?", (doctor_id,)).fetchone()
        if not doc:
            raise ValueError(f"Doctor {doctor_id} not found in OPD state")

        conn.execute(
            "UPDATE doctor_opd_state SET delay_mins = ?, updated_at = CURRENT_TIMESTAMP WHERE doctor_id = ?",
            (delay_mins, doctor_id),
        )

        if delay_mins > OPD_REBALANCE_DELAY_MINS:
            peers = conn.execute(
                """
                SELECT d.doctor_id, d.delay_mins,
                       (SELECT COUNT(*) FROM opd_tokens t WHERE t.doctor_id = d.doctor_id AND t.status = 'WAITING') AS queue_len
                FROM doctor_opd_state d
                WHERE d.department = ? AND d.doctor_id != ? AND d.available = 1 AND d.delay_mins <= ?
                ORDER BY queue_len ASC
                """,
                (doc["department"], doctor_id, OPD_REBALANCE_DELAY_MINS),
            ).fetchall()

            if peers:
                target_doc = peers[0]["doctor_id"]
                candidates = conn.execute(
                    """
                    SELECT * FROM opd_tokens
                    WHERE doctor_id = ? AND status = 'WAITING' AND visit_type = 'WALK_IN'
                    ORDER BY check_in_time DESC
                    LIMIT 2
                    """,
                    (doctor_id,),
                ).fetchall()

                for tok in candidates:
                    conn.execute(
                        "UPDATE opd_tokens SET doctor_id = ?, reassigned_from_doctor_id = ? WHERE id = ?",
                        (target_doc, doctor_id, tok["id"]),
                    )
                    reassigned.append(
                        {
                            "token_id": tok["id"],
                            "token_number": tok["token_number"],
                            "patient_id": tok["patient_id"],
                            "patient_phone": tok["patient_phone"],
                            "from_doctor": doctor_id,
                            "to_doctor": target_doc,
                        }
                    )
                _recompute_doctor_wait_times(conn, target_doc)

        _recompute_doctor_wait_times(conn, doctor_id)
        conn.commit()
    finally:
        conn.close()

    for item in reassigned:
        events.publish("OPD_TOKEN_REBALANCED", item, source_agent="OPDRebalancer")
        send_patient_alert(
            patient_id=item["patient_id"],
            phone=item["patient_phone"],
            title=f"Token {item['token_number']} Reassigned (Faster Consultation)",
            message=f"{item['from_doctor']} is delayed by {delay_mins} mins. Your token was moved to {item['to_doctor']} to reduce your wait.",
        )

    registry.log_audit_event(
        agent_id="OPDRebalancer",
        role="ADMIN",
        action="OPD_DELAY_REBALANCE",
        target_resource=f"Doctor/{doctor_id}",
        status="SUCCESS",
        reasoning=f"Delay={delay_mins}m; reassigned {len(reassigned)} tokens.",
    )

    return {
        "doctor_id": doctor_id,
        "delay_mins": delay_mins,
        "rebalanced_count": len(reassigned),
        "reassigned_tokens": reassigned,
    }


def get_opd_notifications(limit: int = 12) -> List[Dict[str, Any]]:
    conn = get_db()
    try:
        rows = conn.execute(
            """
            SELECT id, patient_id, title, message, type, created_at
            FROM patient_notifications
            WHERE type LIKE 'OPD_%'
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def get_live_queue(department: Optional[str] = None) -> Dict[str, Any]:
    ensure_opd_doctors_seeded()
    conn = get_db()
    try:
        doctors = conn.execute("SELECT * FROM doctor_opd_state ORDER BY department, doctor_id").fetchall()
        if department:
            tokens = conn.execute(
                "SELECT * FROM opd_tokens WHERE department = ? ORDER BY check_in_time ASC",
                (department,),
            ).fetchall()
        else:
            tokens = conn.execute("SELECT * FROM opd_tokens ORDER BY check_in_time ASC").fetchall()

        etl_stats_row = conn.execute(
            """
            SELECT COUNT(*) AS total_visits,
                   ROUND(AVG(actual_wait_mins), 1) AS avg_actual_wait,
                   ROUND(AVG(actual_consult_mins), 1) AS avg_actual_consult
            FROM opd_etl_records
            """
        ).fetchone()
        active_model = conn.execute(
            "SELECT * FROM opd_model_versions WHERE status = 'ACTIVE' ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    return {
        "model_note": "ML Wait-Time Stub active (swap predict_wait_minutes() with trained scikit-learn/XGBoost model).",
        "model_info": dict(active_model) if active_model else {"version": "v1.0-stub", "val_rmse_mins": 3.8, "training_rows": 0},
        "etl_stats": dict(etl_stats_row) if etl_stats_row else {"total_visits": 0, "avg_actual_wait": 0, "avg_actual_consult": 0},
        "doctors": [dict(d) for d in doctors],
        "tokens": [dict(t) for t in tokens],
        "recent_alerts": get_opd_notifications(limit=10),
    }
