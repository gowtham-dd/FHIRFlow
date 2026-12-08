"""
Twilio SMS Notification Gateway for OPD Queue Updates.
Sends real SMS via Twilio REST API when TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN,
and TWILIO_FROM_NUMBER (or TWILIO_PHONE_NUMBER) are set in .env; otherwise logs
to `patient_notifications` so demos remain reliable offline.
"""

import html
import logging
import os
import uuid
from typing import Any, Dict, Optional
from urllib.parse import quote_plus

import httpx

from config import get_db

logger = logging.getLogger("notification_gateway")


def _normalize_phone(phone: str) -> str:
    p = (phone or "").strip()
    if not p:
        return ""
    if p.startswith("+"):
        return p
    digits = "".join(ch for ch in p if ch.isdigit())
    if len(digits) == 10:
        return f"+91{digits}"
    return f"+{digits}" if digits else p


def send_patient_alert(
    patient_id: str,
    title: str,
    message: str,
    phone: Optional[str] = None,
    channel: str = "SMS",
    action_required: Optional[str] = None,
) -> Dict[str, Any]:
    notif_id = f"NTF-{uuid.uuid4().hex[:8].upper()}"
    conn = get_db()
    try:
        existing = conn.execute("SELECT id, phone FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if not phone and existing and existing["phone"]:
            phone = existing["phone"]
        if existing:
            conn.execute(
                """
                INSERT INTO patient_notifications (id, patient_id, title, message, type, action_required)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (notif_id, patient_id, title, message, f"OPD_{channel.upper()}", action_required or ""),
            )
            conn.commit()
    finally:
        conn.close()

    delivery_mode = "DEMO_LOG"
    provider_ref: Optional[str] = None
    provider_error: Optional[str] = None

    brevo_key = (os.getenv("BREVO_API_KEY") or "").strip()
    brevo_sender = (os.getenv("BREVO_SMS_SENDER") or "FHIRFlow").strip()[:11]
    brevo_wp_sender = (os.getenv("BREVO_WHATSAPP_SENDER") or "").strip()

    tw_sid = (os.getenv("TWILIO_ACCOUNT_SID") or "").strip()
    tw_tok = (os.getenv("TWILIO_AUTH_TOKEN") or "").strip()
    tw_from = (os.getenv("TWILIO_FROM_NUMBER") or os.getenv("TWILIO_PHONE_NUMBER") or "").strip()
    target_phone = _normalize_phone(phone or os.getenv("BREVO_DEFAULT_TO_NUMBER") or os.getenv("TWILIO_DEFAULT_TO_NUMBER", ""))
    sms_body = f"{title}\n{message}" + (f"\nNote: {action_required}" if action_required else "")

    if brevo_key and target_phone:
        try:
            headers = {"api-key": brevo_key, "Content-Type": "application/json", "Accept": "application/json"}
            if channel.upper() == "WHATSAPP" and brevo_wp_sender:
                resp = httpx.post(
                    "https://api.brevo.com/v3/whatsapp/sendMessage",
                    headers=headers,
                    json={
                        "senderNumber": brevo_wp_sender,
                        "contactNumbers": [target_phone.lstrip("+")],
                        "text": sms_body,
                    },
                    timeout=8.0,
                )
                if resp.status_code in (200, 201, 202):
                    delivery_mode = "BREVO_WHATSAPP"
                    provider_ref = str(resp.json().get("messageId") or resp.json().get("reference") or "")
                else:
                    provider_error = f"Brevo WhatsApp HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.warning(provider_error)
            else:
                resp = httpx.post(
                    "https://api.brevo.com/v3/transactionalSMS/send",
                    headers=headers,
                    json={
                        "sender": brevo_sender,
                        "recipient": target_phone,
                        "content": sms_body[:320],
                        "type": "transactional",
                    },
                    timeout=8.0,
                )
                if resp.status_code in (200, 201, 202):
                    delivery_mode = "BREVO_SMS"
                    provider_ref = str(resp.json().get("messageId") or resp.json().get("reference") or "")
                else:
                    provider_error = f"Brevo SMS HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.warning(provider_error)
        except Exception as exc:
            provider_error = str(exc)
            logger.warning(f"Brevo dispatch fell back: {exc}")

    if delivery_mode == "DEMO_LOG" and tw_sid and tw_tok and tw_from and target_phone:
        voice_fallback = (os.getenv("TWILIO_VOICE_FALLBACK", "1").strip() == "1")
        try:
            if channel.upper() != "VOICE":
                to_addr = f"whatsapp:{target_phone}" if channel.upper() == "WHATSAPP" and not target_phone.startswith("whatsapp:") else target_phone
                from_addr = f"whatsapp:{tw_from}" if channel.upper() == "WHATSAPP" and not tw_from.startswith("whatsapp:") else tw_from
                resp = httpx.post(
                    f"https://api.twilio.com/2010-04-01/Accounts/{tw_sid}/Messages.json",
                    data={"From": from_addr, "To": to_addr, "Body": sms_body},
                    auth=(tw_sid, tw_tok),
                    timeout=8.0,
                )
                if resp.status_code in (200, 201):
                    delivery_mode = f"TWILIO_{channel.upper()}"
                    provider_ref = resp.json().get("sid")
                else:
                    provider_error = f"Twilio HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.warning(provider_error)

            if delivery_mode == "DEMO_LOG" and (channel.upper() == "VOICE" or (voice_fallback and ("572006" in (provider_error or "") or channel.upper() == "SMS"))):
                plain_text = f"{title}. {message}"
                spoken = html.escape(plain_text)
                voice_base = (os.getenv("TWILIO_VOICE_BASE_URL") or "").strip().rstrip("/")
                if voice_base:
                    call_payload = {"From": tw_from, "To": target_phone, "Url": f"{voice_base}/api/opd/twiml?text={quote_plus(plain_text)}"}
                else:
                    call_payload = {"From": tw_from, "To": target_phone, "Twiml": f"<Response><Say voice=\"alice\">{spoken}</Say></Response>"}
                call_resp = httpx.post(
                    f"https://api.twilio.com/2010-04-01/Accounts/{tw_sid}/Calls.json",
                    data=call_payload,
                    auth=(tw_sid, tw_tok),
                    timeout=8.0,
                )
                if call_resp.status_code == 400 and "Twiml" in call_payload:
                    call_resp = httpx.post(
                        f"https://api.twilio.com/2010-04-01/Accounts/{tw_sid}/Calls.json",
                        data={"From": tw_from, "To": target_phone, "Url": f"https://twimlets.com/message?Message%5B0%5D={quote_plus(plain_text)}"},
                        auth=(tw_sid, tw_tok),
                        timeout=8.0,
                    )
                if call_resp.status_code in (200, 201):
                    delivery_mode = "TWILIO_VOICE"
                    provider_ref = call_resp.json().get("sid")
                    provider_error = None
                else:
                    provider_error = f"Twilio Voice HTTP {call_resp.status_code}: {call_resp.text[:200]}"
                    logger.warning(provider_error)
        except Exception as exc:
            provider_error = str(exc)
            logger.warning(f"Twilio dispatch fell back to local log: {exc}")

    logger.info(f"📲 [{delivery_mode}] To {patient_id} ({target_phone or 'no-phone'}): {title} — {message}")
    return {
        "notification_id": notif_id,
        "patient_id": patient_id,
        "phone": target_phone,
        "channel": channel.upper(),
        "delivery_mode": delivery_mode,
        "provider_ref": provider_ref,
        "twilio_sid": provider_ref,
        "provider_error": provider_error,
        "twilio_error": provider_error,
        "title": title,
        "message": message,
    }
