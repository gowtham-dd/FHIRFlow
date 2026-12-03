"""
Agentic Studio — one consolidated, role-aware assistant for every portal.

The user types a request; Gemini plans and calls tools; every tool is a thin
wrapper over an existing Hospital-OS REST endpoint (so all existing side effects —
events, notifications, emails, audit — still happen). Progress is streamed to
the browser as Server-Sent Events so the UI can show each step live.

Tool access is scoped by role. For the PATIENT role the patient id is injected
by the server and cannot be chosen by the model.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

import httpx

from llm_provider import GEMINI_MODEL, get_genai_client

logger = logging.getLogger("studio_agent")

API_BASE = os.getenv("STUDIO_API_BASE", f"http://127.0.0.1:{os.getenv('PORT', '5000')}")
MAX_STEPS = 8
RESULT_CHAR_LIMIT = 6000


@dataclass
class Tool:
    name: str
    description: str
    method: str
    path: str  # may contain {placeholders} filled from args
    params: Dict[str, Any] = field(default_factory=dict)  # JSON-schema properties
    required: List[str] = field(default_factory=list)
    roles: tuple = ("ADMIN", "DOCTOR", "LAB_TECH", "PATIENT")
    writes: bool = False
    query_args: tuple = ()  # args sent as query string (GET)
    fixed: Dict[str, Any] = field(default_factory=dict)  # always-sent body fields


def s(desc: str, **extra) -> Dict[str, Any]:
    return {"type": "string", "description": desc, **extra}


def n(desc: str) -> Dict[str, Any]:
    return {"type": "number", "description": desc}


STAFF = ("ADMIN", "DOCTOR", "LAB_TECH")
CLINICAL = ("ADMIN", "DOCTOR")

TOOLS: List[Tool] = [
    # ── Shared read tools ───────────────────────────────────────────────────
    Tool("get_dashboard_stats", "Counts of claims (approved/rejected), open tickets and recent policy changes.",
         "GET", "/api/stats", roles=("ADMIN", "DOCTOR")),
    Tool("list_claims", "Recent insurance claims with decision, reasoning and confidence.",
         "GET", "/api/claims", roles=CLINICAL),
    Tool("list_patients", "Registered patient directory.", "GET", "/api/patients", roles=STAFF),
    Tool("get_patient_profile", "Full profile, insurance policy and cash threshold for one patient.",
         "GET", "/api/patient/profile/{patient_id}", {"patient_id": s("Patient id, e.g. pat001")}, ["patient_id"], roles=STAFF),
    Tool("list_doctors", "Doctor roster with live duty status and location.", "GET", "/api/doctors", roles=STAFF),
    Tool("list_surgeries", "Upcoming surgeries (optionally for one doctor).", "GET", "/api/surgeries",
         {"doctor_id": s("Optional doctor id, e.g. DOC001")}, roles=CLINICAL, query_args=("doctor_id",)),
    Tool("list_scans", "Diagnostic scan / lab work orders.", "GET", "/api/scans",
         {"status": s("Optional filter", enum=["PENDING", "COMPLETED"])}, roles=STAFF, query_args=("status",)),
    Tool("get_surgery_readiness", "5-domain pre-op readiness scorecard for a surgical claim.",
         "GET", "/api/surgery-readiness/{claim_id}", {"claim_id": s("Claim id, e.g. CLM001")}, ["claim_id"], roles=STAFF),
    Tool("list_hospital_events", "Latest events from the hospital event bus.", "GET", "/api/events",
         {"limit": n("How many events (default 20)")}, roles=STAFF, query_args=("limit",)),
    Tool("get_audit_trail", "Recent FHIR AuditEvent compliance records.", "GET", "/api/audit-trail",
         {"limit": n("How many records (default 20)")}, roles=("ADMIN",), query_args=("limit",)),

    # ── Admin ───────────────────────────────────────────────────────────────
    Tool("get_hospital_capacity", "Bed and operating-theatre capacity right now.", "GET", "/api/admin/hospital-capacity", roles=("ADMIN", "DOCTOR")),
    Tool("list_ot_requests", "Operating-theatre booking requests from doctors.", "GET", "/api/admin/ot-requests",
         {"status": s("Optional filter", enum=["PENDING", "APPROVED", "REJECTED"])}, roles=("ADMIN",), query_args=("status",)),
    Tool("decide_ot_request", "Approve or decline a doctor's OT booking request; the doctor is notified.",
         "POST", "/api/admin/ot-requests/{request_id}/decision",
         {"request_id": s("OT request id"), "decision": s("Decision", enum=["APPROVED", "REJECTED"]), "admin_notes": s("Optional note")},
         ["request_id", "decision"], roles=("ADMIN",), writes=True),
    Tool("create_operation", "Schedule an operation, assign a doctor and OT, and notify the doctor.",
         "POST", "/api/admin/operations/create",
         {"patient_name": s("Patient full name"), "doctor_id": s("Doctor id"), "doctor_name": s("Doctor name"),
          "procedure_name": s("Procedure"), "operating_theater": s("e.g. OT #1"), "scheduled_time": s("e.g. Dec 5, 2026 at 10:30 AM")},
         ["patient_name", "doctor_id", "doctor_name", "procedure_name", "operating_theater", "scheduled_time"], roles=("ADMIN",), writes=True),
    Tool("approve_insurance_preauth", "Approve insurance pre-authorization for a surgical claim (unlocks readiness).",
         "POST", "/api/admin/insurance/approve", {"claim_id": s("Claim id")}, ["claim_id"], roles=("ADMIN",), writes=True),
    Tool("run_operation_claims_agent", "Run the operation-claims pre-approval agent over surgical patients.",
         "POST", "/api/admin/agent/operation-claims", roles=("ADMIN",)),
    Tool("run_resource_optimizer_agent", "Run the OT & bed resource optimisation agent.",
         "POST", "/api/admin/agent/resource-optimizer", roles=("ADMIN",)),
    Tool("trace_bottleneck", "Explain why a patient is waiting: stage-by-stage delay trace.",
         "GET", "/api/bottleneck/trace", {"patient_id": s("Patient id")}, ["patient_id"], roles=("ADMIN",), query_args=("patient_id",)),
    Tool("list_policy_updates", "Payer policy changes detected by the policy agent.", "GET", "/api/policy-updates", roles=("ADMIN",)),
    Tool("list_tickets", "Claim escalation tickets.", "GET", "/api/tickets", roles=("ADMIN",)),
    Tool("list_workflows", "Recent claims-processing workflow runs.", "GET", "/api/workflows", roles=("ADMIN",)),
    Tool("get_workflow_messages", "Step-by-step log of one claims workflow run.", "GET", "/api/workflow/{workflow_id}/messages",
         {"workflow_id": s("Workflow id")}, ["workflow_id"], roles=("ADMIN",)),
    Tool("run_claims_workflow", "Start the full multi-agent claims validation workflow on a claim.",
         "POST", "/api/admin/run-test-claim", roles=("ADMIN",), writes=True),
    Tool("add_patient", "Register a new patient.", "POST", "/api/patients/add",
         {"first_name": s("First name"), "last_name": s("Last name"), "date_of_birth": s("YYYY-MM-DD"),
          "gender": s("M/F/O"), "phone": s("Phone"), "email": s("Email"), "primary_diagnosis": s("Optional diagnosis")},
         ["first_name", "last_name"], roles=("ADMIN",), writes=True),
    Tool("ingest_intake_document", "Parse a pasted nurse intake note / form text into a new patient record.",
         "POST", "/api/patients/ingest-document", {"document_text": s("Full text of the intake note")},
         ["document_text"], roles=("ADMIN",), writes=True),

    # ── Doctor ──────────────────────────────────────────────────────────────
    Tool("get_my_notifications", "Notifications for the signed-in doctor.", "GET", "/api/doctor/{doctor_id}/notifications",
         roles=("DOCTOR",)),
    Tool("book_surgery", "Book a surgery; the patient is notified and emailed.", "POST", "/api/surgeries/book",
         {"patient_id": s("Patient id"), "patient_name": s("Patient name"), "procedure_name": s("Procedure"),
          "operating_theater": s("e.g. OT #1"), "scheduled_time": s("e.g. Tomorrow 10:30 AM")},
         ["patient_id", "patient_name", "procedure_name", "scheduled_time"], roles=("DOCTOR",), writes=True),
    Tool("order_scan", "Order a diagnostic scan; the lab and patient are notified.", "POST", "/api/scans/order",
         {"patient_id": s("Patient id"), "patient_name": s("Patient name"), "scan_name": s("Scan / test name"),
          "priority": s("Priority", enum=["ROUTINE", "URGENT", "EMERGENCY"])},
         ["patient_id", "patient_name", "scan_name"], roles=("DOCTOR",), writes=True),
    Tool("request_ot_booking", "Ask admin to approve an operating-theatre booking.", "POST", "/api/admin/ot-requests/create",
         {"patient_name": s("Patient name"), "procedure_name": s("Procedure"), "ot_room": s("e.g. OT #2"),
          "scheduled_time": s("When"), "urgency": s("Urgency", enum=["ROUTINE", "URGENT", "EMERGENCY"])},
         ["patient_name", "procedure_name", "ot_room", "scheduled_time"], roles=("DOCTOR",), writes=True),
    Tool("run_readiness_agent", "Run the surgery-readiness coordinator agent for a claim.", "POST", "/api/doctor/agent/readiness",
         {"claim_id": s("Claim id")}, ["claim_id"], roles=("DOCTOR",)),
    Tool("run_clearance_agent", "Run the pre-op clinical clearance agent (ASA risk) for a patient.", "POST", "/api/doctor/agent/clearance",
         {"patient_id": s("Patient id"), "asa_class": s("ASA class", enum=["ASA_I", "ASA_II", "ASA_III", "ASA_IV"])},
         ["patient_id"], roles=("DOCTOR",)),
    Tool("update_my_schedule", "Change the doctor's calendar in natural language (e.g. 'free up Aug 22 morning').",
         "POST", "/api/doctor/chat", {"prompt": s("The schedule change, in plain words")}, ["prompt"], roles=("DOCTOR",), writes=True),

    # ── Lab ─────────────────────────────────────────────────────────────────
    Tool("complete_scan", "Mark a scan order complete with its findings; updates the doctor's scorecard.",
         "POST", "/api/scans/complete", {"scan_id": s("Scan id"), "result_summary": s("Findings")},
         ["scan_id", "result_summary"], roles=("LAB_TECH",), writes=True),
    Tool("submit_lab_result", "Submit a pre-op lab result for a claim and emit LAB_RESULT_READY.", "POST", "/api/lab/submit",
         {"claim_id": s("Claim id"), "test_name": s("Test name"), "result_value": s("Result")},
         ["claim_id", "test_name", "result_value"], roles=("LAB_TECH",), writes=True),

    # ── Patient (patient_id always injected by the server) ──────────────────
    Tool("get_my_profile", "My profile, insurance policy, coverage limit and cash threshold.", "GET",
         "/api/patient/profile/{patient_id}", roles=("PATIENT",)),
    Tool("get_my_care_updates", "My hospital visit, surgery and scan notifications.", "GET",
         "/api/patient/{patient_id}/notifications", roles=("PATIENT",)),
    Tool("set_cash_threshold", "Set the amount (₹) below which I prefer to pay cash instead of claiming insurance.",
         "POST", "/api/patient/threshold/update", {"cash_threshold": n("Amount in rupees")}, ["cash_threshold"],
         roles=("PATIENT",), writes=True),
    Tool("ask_care_navigator", "Symptom triage, cost-vs-coverage advice and plain-language explanations.",
         "POST", "/api/patient/chat", {"message": s("The question to ask"), "lang": s("Language", enum=["en", "hi", "ta"])},
         ["message"], roles=("PATIENT",)),
    Tool("get_my_voice_calls", "Pending calls from the claims voice agent about a rejected claim.",
         "GET", "/api/voice/pending", roles=("PATIENT",), query_args=("patient_id",)),
]

TOOL_INDEX = {t.name: t for t in TOOLS}

ROLE_PROMPTS = {
    "ADMIN": "You support the hospital administrator: capacity, OT approvals, scheduling, claims, policies, tickets, patient intake and the audit trail.",
    "DOCTOR": "You support a surgeon: their schedule, surgery readiness, pre-op clearance, ordering scans, booking surgeries and OT requests.",
    "LAB_TECH": "You support a lab technician: the scan/work-order queue, completing scans and submitting lab results.",
    "PATIENT": "You support a patient. Use simple, kind, jargon-free language. Never diagnose; for urgent symptoms tell them to go to the Emergency Department.",
}


def tools_for_role(role: str) -> List[Tool]:
    return [t for t in TOOLS if role in t.roles]


def capabilities(role: str) -> List[Dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "writes": t.writes} for t in tools_for_role(role)]


def _declarations(role: str) -> List[Dict[str, Any]]:
    decls = []
    for t in tools_for_role(role):
        d = {"name": t.name, "description": t.description + (" (CHANGES DATA)" if t.writes else "")}
        props = {k: v for k, v in t.params.items()}
        if props:
            d["parameters_json_schema"] = {"type": "object", "properties": props, "required": t.required}
        decls.append(d)
    return [{"function_declarations": decls}]


def _system_prompt(role: str, ctx: Dict[str, str]) -> str:
    who = {
        "ADMIN": "the hospital administrator",
        "DOCTOR": f"{ctx.get('doctor_name', 'the doctor')} (doctor id {ctx.get('doctor_id', 'DOC001')})",
        "LAB_TECH": f"lab technician {ctx.get('tech_id', 'LAB_TECH_01')}",
        "PATIENT": f"patient id {ctx.get('patient_id', 'pat001')}",
    }[role]
    return f"""You are the Hospital-OS Agentic Studio — an assistant that gets work done, not just answers.
You are working for {who}. {ROLE_PROMPTS[role]}

How to work:
- Use tools to look things up before answering. Never invent data, ids, names or numbers.
- For actions marked CHANGES DATA: if the request clearly asks for it and you have every required
  detail, do it. If a required detail is missing or ambiguous, ask one short question first.
- You may chain several tools (e.g. look up a doctor's id, then schedule).
- Clinical, consent and approval decisions stay with people: you can execute an approval the user
  asks for, but don't decide one on your own initiative.
- Answer in concise Markdown: a one-line summary first, then short bullets or a small table.
  End with a one-line "Next:" suggestion only when there is an obvious follow-up.
Today is {ctx.get('today', '')}."""


async def _call_tool(tool: Tool, args: Dict[str, Any], role: str, ctx: Dict[str, str]) -> Dict[str, Any]:
    args = dict(args or {})
    # Server-controlled identity — the model cannot override these.
    if role == "PATIENT":
        args["patient_id"] = ctx.get("patient_id", "pat001")
    if role == "DOCTOR":
        args.setdefault("doctor_id", ctx.get("doctor_id", "DOC001"))
        if tool.name in ("book_surgery", "order_scan", "request_ot_booking"):
            args["doctor_id"] = ctx.get("doctor_id", "DOC001")
            args["doctor_name"] = ctx.get("doctor_name", "Dr. Sarah Jenkins")
            if tool.name == "order_scan":
                args["uploaded_by"] = ctx.get("doctor_name", "Dr. Sarah Jenkins")
    if role == "LAB_TECH":
        args["tech_id"] = ctx.get("tech_id", "LAB_TECH_01")

    path = tool.path
    for key in list(args.keys()):
        token = "{" + key + "}"
        if token in path:
            path = path.replace(token, str(args.pop(key) if tool.method == "GET" else args[key]))
    if "{" in path:
        return {"ok": False, "error": f"missing path argument in {tool.path}"}

    if tool.name == "ask_care_navigator":
        args.setdefault("cash_threshold", ctx.get("cash_threshold", 100000))

    url = API_BASE + path
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            if tool.method == "GET":
                params = {k: v for k, v in args.items() if k in tool.query_args and v not in (None, "")}
                r = await client.get(url, params=params)
            else:
                r = await client.post(url, json={**tool.fixed, **args})
        try:
            data = r.json()
        except Exception:
            data = {"text": r.text[:2000]}
        return {"ok": r.status_code < 400, "status": r.status_code, "data": data}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _summarise(data: Any) -> str:
    """One-line human preview of a tool result for the UI trace."""
    if isinstance(data, dict):
        for key in ("message", "summary", "status_label", "recommendation", "reply", "response"):
            if isinstance(data.get(key), str):
                return data[key][:160]
        for key, val in data.items():
            if isinstance(val, list):
                return f"{len(val)} {key}"
        return ", ".join(list(data.keys())[:5])
    if isinstance(data, list):
        return f"{len(data)} items"
    return str(data)[:160]


def _sse(obj: Dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, default=str)}\n\n"


async def run_studio(role: str, history: List[Dict[str, str]], message: str,
                     ctx: Dict[str, str]) -> AsyncIterator[str]:
    """Yield SSE frames: step / tool_result / message / done / error."""
    from google.genai import types

    role = role.upper()
    if role not in ROLE_PROMPTS:
        yield _sse({"type": "error", "message": f"Unknown role {role}"})
        return

    try:
        client = get_genai_client()
    except Exception as e:
        yield _sse({"type": "error", "message": f"Gemini is not configured: {e}"})
        return

    contents: List[Any] = []
    for turn in history[-12:]:
        r = "model" if turn.get("role") in ("assistant", "model") else "user"
        if turn.get("text"):
            contents.append(types.Content(role=r, parts=[types.Part(text=turn["text"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))

    config = types.GenerateContentConfig(
        system_instruction=_system_prompt(role, ctx),
        tools=_declarations(role),
        temperature=0.2,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    for step in range(MAX_STEPS):
        try:
            resp = await client.aio.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
        except Exception as e:
            logger.exception("Studio Gemini call failed")
            yield _sse({"type": "error", "message": f"Gemini request failed: {e}"})
            return

        cand = resp.candidates[0] if resp.candidates else None
        if not cand or not cand.content:
            yield _sse({"type": "message", "text": "I couldn't produce an answer for that. Try rephrasing?"})
            yield _sse({"type": "done"})
            return

        contents.append(cand.content)
        calls = [p.function_call for p in (cand.content.parts or []) if p.function_call]
        if not calls:
            text = "".join(p.text for p in (cand.content.parts or []) if p.text and not getattr(p, "thought", False))
            yield _sse({"type": "message", "text": text.strip() or "Done."})
            yield _sse({"type": "done"})
            return

        response_parts = []
        for fc in calls:
            tool = TOOL_INDEX.get(fc.name)
            args = dict(fc.args or {})
            if not tool or role not in tool.roles:
                result = {"ok": False, "error": f"Tool {fc.name} is not available to {role}"}
            else:
                yield _sse({"type": "step", "tool": fc.name, "args": args, "writes": tool.writes,
                            "label": tool.description})
                result = await _call_tool(tool, args, role, ctx)
                yield _sse({"type": "tool_result", "tool": fc.name, "ok": result.get("ok", False),
                            "preview": _summarise(result.get("data", result.get("error")))})
            payload = json.dumps(result, default=str)
            if len(payload) > RESULT_CHAR_LIMIT:
                payload = payload[:RESULT_CHAR_LIMIT] + "…(truncated)"
            response_parts.append(types.Part.from_function_response(name=fc.name, response={"result": payload}))
        contents.append(types.Content(role="user", parts=response_parts))

    yield _sse({"type": "message", "text": "I stopped after several steps without finishing. Could you narrow the request?"})
    yield _sse({"type": "done"})
