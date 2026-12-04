"""
Notification Gateway for PSID-01 (SMS / WhatsApp + In-App SQLite Fallback).
Sends via Twilio REST API if TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN are configured;
otherwise records in `patient_notifications` and logs for offline/demo reliability.
"""

import logging
import os
import uuid
from typing import Any, Dict, Optional

import httpx

from config import get_db

logger = logging.getLogger("notification_gateway")


def send_patient_alert(
    patient_id: str,
    title: str,
    message: str,
    phone: Optional[str] = None,
    channel: str = "WHATSAPP",
    action_required: Optional[str] = None,
    notif_type: Optional[str] = None,
) -> Dict[str, Any]:
    notif_id = f"NTF-{uuid.uuid4().hex[:8].upper()}"
    conn = get_db()
    try:
        # Ensure patient exists in patients table or insert lightweight record if needed
        existing = conn.execute("SELECT id FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if existing:
            conn.execute(
                """
                INSERT INTO patient_notifications (id, patient_id, title, message, type, action_required)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (notif_id, patient_id, title, message, notif_type or f"OPD_{channel}", action_required or ""),
            )
            conn.commit()
    finally:
        conn.close()

    delivery_mode = "DEMO_LOG"
    tw_sid = os.getenv("TWILIO_ACCOUNT_SID")
    tw_tok = os.getenv("TWILIO_AUTH_TOKEN")
    tw_from = os.getenv("TWILIO_FROM_NUMBER")

    if tw_sid and tw_tok and tw_from and phone:
        try:
            to_addr = f"whatsapp:{phone}" if channel.upper() == "WHATSAPP" and not phone.startswith("whatsapp:") else phone
            from_addr = f"whatsapp:{tw_from}" if channel.upper() == "WHATSAPP" and not tw_from.startswith("whatsapp:") else tw_from
            resp = httpx.post(
                f"https://api.twilio.com/2010-04-01/Accounts/{tw_sid}/Messages.json",
                data={"From": from_addr, "To": to_addr, "Body": f"{title}: {message}"},
                auth=(tw_sid, tw_tok),
                timeout=5.0,
            )
            if resp.status_code in (200, 201):
                delivery_mode = f"TWILIO_{channel.upper()}"
        except Exception as exc:
            logger.warning(f"Twilio dispatch fell back to local log: {exc}")

    logger.info(f"📲 [{delivery_mode}] To {patient_id} ({phone or 'no-phone'}): {title} — {message}")
    return {
        "notification_id": notif_id,
        "patient_id": patient_id,
        "channel": channel.upper(),
        "delivery_mode": delivery_mode,
        "title": title,
        "message": message,
    }

