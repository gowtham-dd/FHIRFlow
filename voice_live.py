"""
Gemini Live realtime voice bridge for the claims voice agent (Agent 5B).

Browser  <──WebSocket──>  FastAPI (/ws/voice/{workflow_id})  <──Live API──>  Gemini

Wire protocol with the browser:
  browser -> server  binary frames : raw PCM16 mono 16 kHz microphone audio
                     text frames   : {"type": "end"}  (hang up)
  server -> browser  binary frames : raw PCM16 mono 24 kHz agent speech
                     text frames   : {"type": "ready" | "transcript" | "interrupted"
                                       | "turn_complete" | "decision" | "error" | "ended", ...}

The API key never reaches the browser. When the model calls the
`record_patient_decision` tool, the decision is written to voice_store, which
releases the waiting LangGraph workflow (Agent 5B).
"""

import asyncio
import json
import logging
import sqlite3
from typing import Any, Dict, Optional

from fastapi import WebSocket, WebSocketDisconnect

import voice_store
from llm_provider import GEMINI_LIVE_MODEL, get_genai_client

logger = logging.getLogger("voice_live")

DB_PATH = "data/claims.db"
INPUT_MIME = "audio/pcm;rate=16000"

DECISION_TOOL = {
    "function_declarations": [
        {
            "name": "record_patient_decision",
            "description": (
                "Record the patient's final decision about the rejected claim. Call this exactly once, "
                "only after the patient has clearly said whether they want the claim corrected and resubmitted."
            ),
            "parameters_json_schema": {
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["YES", "NO"],
                        "description": "YES = patient agrees to correct & resubmit with the alternative code. NO = patient declines; escalate to manual review.",
                    },
                    "notes": {"type": "string", "description": "One-sentence summary of what the patient said."},
                },
                "required": ["decision"],
            },
        }
    ]
}


def _claim_from_db(claim_id: str) -> Dict[str, Any]:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,)).fetchone()
        conn.close()
        return dict(row) if row else {}
    except Exception:
        return {}


def _build_context(workflow_id: str) -> Dict[str, Any]:
    call = voice_store.get_call(workflow_id)
    if call:
        return call
    claim = _claim_from_db(workflow_id)
    return {
        "workflow_id": workflow_id,
        "claim_id": claim.get("id", workflow_id),
        "patient_id": claim.get("patient_id", ""),
        "patient_name": claim.get("patient_name", ""),
        "procedure_code": claim.get("procedure_code", ""),
        "reasoning": claim.get("reasoning", "") or "the submitted procedure needs additional authorization",
        "suggested_alternatives": [],
    }


def _system_instruction(ctx: Dict[str, Any], lang: str) -> str:
    alts = ctx.get("suggested_alternatives") or []
    alts_txt = ", ".join(str(a.get("code", a) if isinstance(a, dict) else a) for a in alts[:3]) or "a covered alternative code"
    language = {"hi": "Hindi", "ta": "Tamil"}.get(lang, "English")
    return f"""You are the Hospital-OS claims assistant calling a patient on a live phone call.
Speak {language}. Be warm, calm, brief and plain-spoken — one or two short sentences per turn.
Never read out internal IDs digit by digit unless asked.

Call facts:
- Patient: {ctx.get('patient_name') or 'the patient'}
- Claim: {ctx.get('claim_id')} (procedure code {ctx.get('procedure_code') or 'on file'})
- Why it was rejected: {ctx.get('reasoning')}
- What we can do: resubmit the claim using {alts_txt}, which the policy covers.

Goal:
1. Greet the patient, say who you are and why you are calling.
2. Explain the rejection in simple words and offer to correct and resubmit the claim.
3. Answer their questions honestly. Do not give medical advice or promise approval.
4. Once they clearly agree or decline, call record_patient_decision (YES or NO), then confirm
   what happens next in one sentence and say goodbye.
If they are unsure, it is fine to give them a moment; do not pressure them."""


async def handle_voice_socket(ws: WebSocket, workflow_id: str, lang: str = "en") -> None:
    await ws.accept()
    ctx = _build_context(workflow_id)

    try:
        client = get_genai_client()
    except Exception as e:
        await ws.send_text(json.dumps({"type": "error", "message": str(e)}))
        await ws.close()
        return

    config = {
        "response_modalities": ["AUDIO"],
        "system_instruction": _system_instruction(ctx, lang),
        "tools": [DECISION_TOOL],
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": "Kore"}}},
    }

    decided: Dict[str, Optional[str]] = {"decision": None}

    try:
        async with client.aio.live.connect(model=GEMINI_LIVE_MODEL, config=config) as session:
            voice_store.mark_connected(workflow_id)
            await ws.send_text(json.dumps({"type": "ready", "model": GEMINI_LIVE_MODEL, "context": {
                "claim_id": ctx.get("claim_id"), "patient_name": ctx.get("patient_name"),
                "reasoning": ctx.get("reasoning"),
            }}))
            # Have the agent open the call.
            await session.send_realtime_input(text="The patient has just answered the phone. Begin the call.")

            async def browser_to_gemini():
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return
                    if msg.get("bytes"):
                        await session.send_realtime_input(
                            audio={"data": msg["bytes"], "mime_type": INPUT_MIME}
                        )
                    elif msg.get("text"):
                        try:
                            data = json.loads(msg["text"])
                        except Exception:
                            continue
                        if data.get("type") == "end":
                            return
                        if data.get("type") == "text" and data.get("text"):
                            await session.send_realtime_input(text=data["text"])

            async def gemini_to_browser():
                while True:
                    async for message in session.receive():
                        sc = message.server_content
                        if sc:
                            if sc.model_turn and sc.model_turn.parts:
                                for part in sc.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        await ws.send_bytes(part.inline_data.data)
                            if sc.input_transcription and sc.input_transcription.text:
                                await ws.send_text(json.dumps({"type": "transcript", "role": "patient", "text": sc.input_transcription.text}))
                            if sc.output_transcription and sc.output_transcription.text:
                                await ws.send_text(json.dumps({"type": "transcript", "role": "agent", "text": sc.output_transcription.text}))
                            if sc.interrupted:
                                await ws.send_text(json.dumps({"type": "interrupted"}))
                            if sc.turn_complete:
                                await ws.send_text(json.dumps({"type": "turn_complete"}))

                        if message.tool_call and message.tool_call.function_calls:
                            responses = []
                            for fc in message.tool_call.function_calls:
                                if fc.name == "record_patient_decision":
                                    args = fc.args or {}
                                    decision = str(args.get("decision", "")).upper()
                                    notes = str(args.get("notes", ""))
                                    try:
                                        voice_store.set_decision(workflow_id, decision, notes, source="gemini-live")
                                        decided["decision"] = decision
                                        await ws.send_text(json.dumps({"type": "decision", "decision": decision, "notes": notes}))
                                        result = {"ok": True, "recorded": decision}
                                    except ValueError as e:
                                        result = {"ok": False, "error": str(e)}
                                else:
                                    result = {"ok": False, "error": f"unknown tool {fc.name}"}
                                responses.append({"id": fc.id, "name": fc.name, "response": result})
                            await session.send_tool_response(function_responses=responses)

            up = asyncio.create_task(browser_to_gemini())
            down = asyncio.create_task(gemini_to_browser())
            done, pending = await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    raise exc
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.exception("Live voice session failed")
        try:
            await ws.send_text(json.dumps({"type": "error", "message": f"Live voice error: {e}"}))
        except Exception:
            pass
    finally:
        try:
            await ws.send_text(json.dumps({"type": "ended", "decision": decided["decision"]}))
            await ws.close()
        except Exception:
            pass
