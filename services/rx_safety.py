"""
PSID-02: SafeRx — LangGraph + Gemini 3.8 Flash Multimodal + Deterministic Safety Engine.
- Guardrails: ATSGuardrails + PIIAnonymizer before any LLM call
- Extraction: LangChain ChatGoogleGenerativeAI (gemini-3.8-flash) multimodal Vision
- Per-field 90% confidence gate -> PRESCRIBER_CONFIRMATION_REQUIRED
- Resolution: Universal Medicine KB (Brand -> Generic -> Strength -> Formulation)
- Deterministic Safety: Interactions, Duplicate Ingredients, Allergies, Age/Weight/Missing Weight
- Provenance + FHIR R4 Bundle (MedicationRequest, Medication, Task, AuditEvent)
"""

import base64
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

from ats_guardrails import ATSGuardrails
from config import GEMINI_OCR_MODEL, OCR_CONFIDENCE_THRESHOLD, SAFERX_KB_VERSION, get_db
from llm_provider import get_api_key
from pii_anonymizer import PIIAnonymizer
import registry
from services import medicine_kb


class SafeRxState(TypedDict, total=False):
    patient_id: str
    doctor_id: Optional[str]
    patient_age: int
    patient_weight_kg: Optional[float]
    patient_allergies: List[str]
    current_meds: List[str]
    image_bytes: Optional[bytes]
    mime_type: str
    image_path: Optional[str]
    notes_text: str
    raw_items: List[Dict[str, Any]]
    normalized_items: List[Dict[str, Any]]
    resolved_items: List[Dict[str, Any]]
    safety_flags: List[Dict[str, Any]]
    interaction_status: str
    min_confidence: float
    workflow_status: str
    rx_id: str
    fhir_bundle: Dict[str, Any]
    guardrail_blocked: bool
    guardrail_reason: str


def _parse_freq_per_day(freq_val: Any) -> int:
    if isinstance(freq_val, (int, float)):
        return max(1, int(freq_val))
    s = str(freq_val or "").lower()
    if "thrice" in s or "tds" in s or "3" in s:
        return 3
    if "twice" in s or "bd" in s or "2" in s:
        return 2
    if "four" in s or "qid" in s or "4" in s:
        return 4
    return 1


def _parse_strength_mg(strength_str: Any, fallback_dose_mg: Any = 0.0) -> float:
    if fallback_dose_mg and float(fallback_dose_mg) > 0:
        return float(fallback_dose_mg)
    m = re.search(r"(\d+(?:\.\d+)?)", str(strength_str or ""))
    return float(m.group(1)) if m else 0.0


def _guardrail_node(state: SafeRxState) -> SafeRxState:
    """Run ATSGuardrails & PIIAnonymizer on any text notes before LLM invocation."""
    notes = state.get("notes_text", "") or ""
    if notes:
        is_threat, threat_type, reason = ATSGuardrails.inspect_prompt(notes)
        if is_threat:
            registry.log_audit_event(
                agent_id=state.get("doctor_id") or "SafeRxGuardrail",
                role="SYSTEM",
                action="ATS_GUARDRAIL_BLOCK",
                target_resource="PrescriptionInput",
                status="DENIED",
                reasoning=f"{threat_type}: {reason}",
            )
            return {
                **state,
                "guardrail_blocked": True,
                "guardrail_reason": f"Blocked by ATS Guardrails ({threat_type}): {reason}",
            }
        anonymized, _ = PIIAnonymizer.anonymize_text(notes)
        state["notes_text"] = anonymized
    return {**state, "guardrail_blocked": False, "guardrail_reason": ""}


def _extract_node(state: SafeRxState) -> SafeRxState:
    """
    Use LangChain ChatGoogleGenerativeAI (gemini-3.8-flash) multimodal for image extraction
    when raw_items are not already supplied. Never guesses illegible handwriting.
    """
    if state.get("guardrail_blocked"):
        return state
    if state.get("raw_items"):
        return state

    image_bytes = state.get("image_bytes")
    api_key = get_api_key()
    if image_bytes and api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_OCR_MODEL,
                temperature=0.0,
                api_key=api_key,
                max_retries=2,
            )
            b64_img = base64.b64encode(image_bytes).decode("ascii")
            mime = state.get("mime_type") or "image/png"
            prompt_text = (
                "You are a clinical prescription reader. Extract every medicine line item from this prescription image. "
                "Do NOT guess unclear handwriting. Return ONLY valid JSON with key 'items': a list of objects with: "
                "raw_text (string), drug_name (string), strength (string e.g. '650 mg'), dose (string e.g. '1 tablet'), "
                "route (string e.g. 'oral'), frequency (string e.g. 'twice daily'), frequency_per_day (int), "
                "duration_days (int), confidence (object with keys drug_name, strength, dose, route, frequency, duration as floats 0.0-1.0), "
                "uncertain_fields (list of field names < 0.90)."
            )
            msg = HumanMessage(
                content=[
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64_img}"}},
                ]
            )
            res = llm.invoke([msg])
            content = res.content if isinstance(res.content, str) else str(res.content)
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                items = parsed.get("items", [])
                if isinstance(items, list) and items:
                    return {**state, "raw_items": items}
        except Exception:
            pass

    # Safe low-confidence fallback when offline or API key unset
    return {
        **state,
        "raw_items": [
            {
                "raw_text": "Illegible / Offline Prescription Image",
                "drug_name": "Unknown-Handwritten-Rx",
                "strength": "",
                "dose": "1 unit",
                "route": "oral",
                "frequency": "unreadable",
                "frequency_per_day": 1,
                "duration_days": 5,
                "confidence": {
                    "drug_name": 0.45,
                    "strength": 0.40,
                    "dose": 0.50,
                    "route": 0.85,
                    "frequency": 0.35,
                    "duration": 0.60,
                },
                "uncertain_fields": ["drug_name", "strength", "dose", "route", "frequency", "duration"],
            }
        ],
    }


def _confidence_gate_node(state: SafeRxState) -> SafeRxState:
    """Enforce 90% per-field confidence threshold across every extracted line item."""
    if state.get("guardrail_blocked"):
        return state

    raw_items = state.get("raw_items", [])
    normalized: List[Dict[str, Any]] = []
    flags: List[Dict[str, Any]] = list(state.get("safety_flags", []))
    min_conf = 1.0

    for item in raw_items:
        conf_obj = item.get("confidence")
        if isinstance(conf_obj, dict):
            field_confs = {
                "drug_name": float(conf_obj.get("drug_name", 1.0)),
                "strength": float(conf_obj.get("strength", 1.0)),
                "dose": float(conf_obj.get("dose", 1.0)),
                "route": float(conf_obj.get("route", 1.0)),
                "frequency": float(conf_obj.get("frequency", 1.0)),
                "duration": float(conf_obj.get("duration", 1.0)),
            }
        else:
            scalar = float(conf_obj if conf_obj is not None else 1.0)
            field_confs = {k: scalar for k in ("drug_name", "strength", "dose", "route", "frequency", "duration")}

        uncertain = [k for k, v in field_confs.items() if v < OCR_CONFIDENCE_THRESHOLD]
        item_min = min(field_confs.values())
        min_conf = min(min_conf, item_min)

        freq_int = int(item.get("frequency_per_day") or _parse_freq_per_day(item.get("frequency")))
        strength_str = str(item.get("strength") or (f"{item.get('dose_mg')} mg" if item.get("dose_mg") else ""))
        strength_mg = _parse_strength_mg(strength_str, item.get("dose_mg"))

        norm_item = {
            "raw_text": item.get("raw_text") or item.get("drug_name", ""),
            "drug_name": str(item.get("drug_name", "")).strip(),
            "strength": strength_str,
            "strength_mg": strength_mg,
            "formulation": str(item.get("formulation") or "Tablet"),
            "dose": str(item.get("dose") or "1 tablet"),
            "route": str(item.get("route") or "oral"),
            "frequency": str(item.get("frequency") or f"{freq_int}x daily"),
            "frequency_per_day": freq_int,
            "duration_days": int(item.get("duration_days") or 5),
            "field_confidence": field_confs,
            "uncertain_fields": uncertain,
        }
        normalized.append(norm_item)

        if uncertain:
            flags.append(
                {
                    "type": "LOW_FIELD_CONFIDENCE",
                    "severity": "PRESCRIBER_CONFIRMATION_REQUIRED",
                    "drug": norm_item["drug_name"] or norm_item["raw_text"],
                    "detail": (
                        f"Fields below {int(OCR_CONFIDENCE_THRESHOLD * 100)}% threshold: "
                        + ", ".join(f"{f} ({int(field_confs[f]*100)}%)" for f in uncertain)
                        + ". Prescriber confirmation required."
                    ),
                }
            )

    return {
        **state,
        "normalized_items": normalized,
        "safety_flags": flags,
        "min_confidence": round(min_conf, 2),
    }


def _resolve_node(state: SafeRxState) -> SafeRxState:
    """Resolve Brand -> Generic -> Strength -> Formulation against VERIFIED master KB."""
    if state.get("guardrail_blocked"):
        return state

    resolved: List[Dict[str, Any]] = []
    flags: List[Dict[str, Any]] = list(state.get("safety_flags", []))

    for item in state.get("normalized_items", []):
        res = medicine_kb.resolve_medicine_line(
            drug_name=item["drug_name"],
            strength=item["strength"],
            formulation=item["formulation"],
        )
        entry = {
            **item,
            "resolved": res["resolved"],
            "ambiguous": res["ambiguous"],
            "matched_medicine": res["match"],
            "alternatives": res["alternatives"],
        }
        resolved.append(entry)

        if not res["resolved"]:
            flags.append(
                {
                    "type": "AMBIGUOUS_STRENGTH_OR_FORMULATION" if res["ambiguous"] else "UNRESOLVED_MEDICINE",
                    "severity": "PHARMACIST_REVIEW_REQUIRED",
                    "drug": item["drug_name"],
                    "detail": res["reason"],
                }
            )

    return {**state, "resolved_items": resolved, "safety_flags": flags}


def _safety_node(state: SafeRxState) -> SafeRxState:
    """
    Deterministic clinical safety engine:
    - Duplicate active ingredients
    - Drug-drug interactions (INTERACTION_FOUND vs NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE)
    - Patient allergies
    - Age, weight & missing patient weight checks
    """
    if state.get("guardrail_blocked"):
        return state

    flags: List[Dict[str, Any]] = list(state.get("safety_flags", []))
    resolved_items = state.get("resolved_items", [])
    age = int(state.get("patient_age") or 35)
    weight = state.get("patient_weight_kg")
    allergies = [a.strip().lower() for a in (state.get("patient_allergies") or []) if a.strip()]
    current_meds = state.get("current_meds") or []

    # 1. Missing patient weight check for pediatric/elderly
    if (age < 18 or age >= 65) and (weight is None or float(weight) <= 0):
        flags.append(
            {
                "type": "MISSING_PATIENT_WEIGHT",
                "severity": "HIGH",
                "drug": "Patient Profile",
                "detail": f"Patient weight is missing for age {age}; safe weight-based dosing cannot be verified.",
            }
        )

    conn = get_db()
    try:
        dosage_rows = {r["generic_name"].lower(): dict(r) for r in conn.execute("SELECT * FROM dosage_rules").fetchall()}
    finally:
        conn.close()

    prescribed_generics: List[str] = []
    seen_generics: Dict[str, List[str]] = {}

    for item in resolved_items:
        med = item.get("matched_medicine")
        if not med:
            continue
        generic = med["generic_name"]
        prescribed_generics.append(generic)

        # Track individual active ingredients for duplicate detection
        for part in generic.split("+"):
            ing = part.strip()
            ing_low = ing.lower()
            seen_generics.setdefault(ing_low, []).append(f"{med['brand_name']} {med['strength']}")

            # Allergy check
            for al in allergies:
                if al in ing_low or (al == "penicillin" and "amoxicillin" in ing_low):
                    flags.append(
                        {
                            "type": "ALLERGY_CONFLICT",
                            "severity": "CRITICAL",
                            "drug": med["brand_name"],
                            "detail": f"Active ingredient '{ing}' conflicts with documented patient allergy '{al}'.",
                        }
                    )

        # Dosage & pediatric check
        rule = dosage_rows.get(generic.lower())
        if rule:
            if age < 12 and not bool(rule["pediatric_allowed"]):
                flags.append(
                    {
                        "type": "PEDIATRIC_CONTRAINDICATION",
                        "severity": "CRITICAL",
                        "drug": generic,
                        "detail": f"{generic} is contraindicated for pediatric age {age}. {rule.get('renal_caution', '')}",
                    }
                )
            daily_mg = float(med.get("strength_mg") or item["strength_mg"]) * int(item["frequency_per_day"])
            max_adult = float(rule["max_daily_mg_adult"])
            eff_max = max_adult
            if weight and float(weight) > 0 and (age < 18 or float(weight) < 50):
                eff_max = min(max_adult, round(float(rule["max_daily_mg_per_kg"]) * float(weight), 2))
            if daily_mg > eff_max and eff_max > 0:
                flags.append(
                    {
                        "type": "UNSAFE_DOSAGE",
                        "severity": "HIGH",
                        "drug": generic,
                        "detail": f"Daily dose {daily_mg} mg exceeds configured limit {eff_max} mg (age={age}, weight={weight}kg).",
                    }
                )

    # Duplicate active ingredients
    for ing_low, sources in seen_generics.items():
        if len(sources) > 1:
            flags.append(
                {
                    "type": "DUPLICATE_INGREDIENT",
                    "severity": "HIGH",
                    "drug": ing_low.title(),
                    "detail": f"Duplicate active ingredient '{ing_low.title()}' across: {', '.join(sources)}.",
                }
            )

    # Resolve current_meds through KB as well
    all_generics = list(prescribed_generics)
    for cm in current_meds:
        cm_res = medicine_kb.resolve_medicine_line(cm)
        if cm_res["resolved"] and cm_res["match"]:
            g = cm_res["match"]["generic_name"]
            if g not in all_generics:
                all_generics.append(g)
        elif cm_res.get("alternatives"):
            g = cm_res["alternatives"][0]["generic_name"]
            if g not in all_generics:
                all_generics.append(g)
        elif cm.strip() and cm.strip() not in all_generics:
            all_generics.append(cm.strip())

    inter_res = medicine_kb.check_interactions_for_generics(all_generics)
    flags.extend(inter_res["flags"])

    # Determine workflow status (never auto-authorizes dispensing)
    flag_types = {f["type"] for f in flags}
    if "LOW_FIELD_CONFIDENCE" in flag_types:
        wf_status = "PRESCRIBER_CONFIRMATION_REQUIRED"
    elif flags:
        wf_status = "NEEDS_PHARMACIST_REVIEW"
    else:
        wf_status = "REVIEW_READY"

    return {
        **state,
        "safety_flags": flags,
        "interaction_status": inter_res["interaction_status"],
        "workflow_status": wf_status,
    }


def _persist_fhir_node(state: SafeRxState) -> SafeRxState:
    if state.get("guardrail_blocked"):
        return state

    rx_id = f"RX-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()
    resolved_items = state.get("resolved_items", [])
    flags = state.get("safety_flags", [])
    wf_status = state.get("workflow_status", "NEEDS_PHARMACIST_REVIEW")

    # Build FHIR R4 Bundle (MedicationRequest + Medication + Task)
    entries = []
    for idx, item in enumerate(resolved_items):
        med = item.get("matched_medicine")
        med_id = med["id"] if med else f"UNRESOLVED-{idx+1}"
        if med:
            entries.append(
                {
                    "resource": {
                        "resourceType": "Medication",
                        "id": med_id,
                        "code": {"text": f"{med['brand_name']} ({med['generic_name']} {med['strength']})"},
                        "form": {"text": med["formulation"]},
                    }
                }
            )
        entries.append(
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "id": f"{rx_id}-ITEM-{idx+1}",
                    "status": "draft" if wf_status != "REVIEW_READY" else "active",
                    "intent": "order",
                    "medicationReference": {"reference": f"Medication/{med_id}"},
                    "subject": {"reference": f"Patient/{state['patient_id']}"},
                    "dosageInstruction": [
                        {
                            "text": f"{item['dose']} {item['route']} {item['frequency']} for {item['duration_days']} days"
                        }
                    ],
                }
            }
        )

    entries.append(
        {
            "resource": {
                "resourceType": "Task",
                "id": f"TASK-{rx_id}",
                "status": "requested" if wf_status != "REVIEW_READY" else "ready",
                "intent": "order",
                "description": f"SafeRx workflow state: {wf_status} ({len(flags)} flags)",
                "for": {"reference": f"Patient/{state['patient_id']}"},
            }
        }
    )

    fhir_bundle = {
        "resourceType": "Bundle",
        "type": "collection",
        "id": f"BUNDLE-{rx_id}",
        "timestamp": created_at,
        "entry": entries,
    }

    conn = get_db()
    try:
        conn.execute(
            """
            INSERT INTO prescriptions
            (id, patient_id, doctor_id, patient_age, patient_weight_kg, patient_allergies_json,
             current_meds_json, image_path, raw_extraction_json, extracted_items_json,
             resolved_items_json, safety_flags_json, interaction_status, kb_version,
             fhir_bundle_json, min_confidence, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rx_id,
                state["patient_id"],
                state.get("doctor_id"),
                int(state.get("patient_age") or 35),
                state.get("patient_weight_kg"),
                json.dumps(state.get("patient_allergies") or []),
                json.dumps(state.get("current_meds") or []),
                state.get("image_path"),
                json.dumps(state.get("raw_items") or []),
                json.dumps(state.get("normalized_items") or []),
                json.dumps(resolved_items),
                json.dumps(flags),
                state.get("interaction_status", "NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE"),
                SAFERX_KB_VERSION,
                json.dumps(fhir_bundle),
                float(state.get("min_confidence", 1.0)),
                wf_status,
                created_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=state.get("doctor_id") or "SafeRxLangGraph",
        role="DOCTOR" if state.get("doctor_id") else "SYSTEM",
        action="SAFERX_PRESCRIPTION_EVALUATED",
        target_resource=f"MedicationRequest/{rx_id}",
        status="FLAGGED" if flags else "SUCCESS",
        reasoning=f"Status={wf_status}, kb={SAFERX_KB_VERSION}, flags={len(flags)}, min_conf={state.get('min_confidence')}",
    )

    return {**state, "rx_id": rx_id, "fhir_bundle": fhir_bundle}


def _build_saferx_graph():
    g = StateGraph(SafeRxState)
    g.add_node("guardrail", _guardrail_node)
    g.add_node("extract", _extract_node)
    g.add_node("confidence_gate", _confidence_gate_node)
    g.add_node("resolve", _resolve_node)
    g.add_node("safety", _safety_node)
    g.add_node("persist_fhir", _persist_fhir_node)

    g.set_entry_point("guardrail")
    g.add_edge("guardrail", "extract")
    g.add_edge("extract", "confidence_gate")
    g.add_edge("confidence_gate", "resolve")
    g.add_edge("resolve", "safety")
    g.add_edge("safety", "persist_fhir")
    g.add_edge("persist_fhir", END)
    return g.compile()


_SAFERX_GRAPH = _build_saferx_graph()


def run_saferx_pipeline(
    patient_id: str,
    doctor_id: Optional[str] = None,
    patient_age: int = 35,
    patient_weight_kg: Optional[float] = 65.0,
    patient_allergies: Optional[List[str]] = None,
    current_meds: Optional[List[str]] = None,
    raw_items: Optional[List[Dict[str, Any]]] = None,
    image_bytes: Optional[bytes] = None,
    mime_type: str = "image/png",
    image_path: Optional[str] = None,
    notes_text: str = "",
) -> Dict[str, Any]:
    medicine_kb.ensure_medicine_kb_seeded()
    result = _SAFERX_GRAPH.invoke(
        {
            "patient_id": patient_id,
            "doctor_id": doctor_id,
            "patient_age": patient_age,
            "patient_weight_kg": patient_weight_kg,
            "patient_allergies": patient_allergies or [],
            "current_meds": current_meds or [],
            "raw_items": raw_items or [],
            "image_bytes": image_bytes,
            "mime_type": mime_type,
            "image_path": image_path,
            "notes_text": notes_text,
        }
    )

    if result.get("guardrail_blocked"):
        raise ValueError(result.get("guardrail_reason", "Blocked by ATS Guardrails"))

    return {
        "id": result["rx_id"],
        "patient_id": patient_id,
        "status": result["workflow_status"],
        "min_confidence": result["min_confidence"],
        "interaction_status": result["interaction_status"],
        "kb_version": SAFERX_KB_VERSION,
        "items": result["resolved_items"],
        "safety_flags": result["safety_flags"],
        "fhir_bundle": result["fhir_bundle"],
    }


def seed_demo_prescriptions() -> None:
    """Seed realistic SafeRx demo prescriptions if table is empty."""
    medicine_kb.ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM prescriptions").fetchone()[0]
    finally:
        conn.close()
    if cnt > 0:
        return

    # Demo 1: 98% name confidence, 67% frequency confidence -> PRESCRIBER_CONFIRMATION_REQUIRED
    run_saferx_pipeline(
        patient_id="pat001",
        doctor_id="doc001",
        patient_age=42,
        patient_weight_kg=68.0,
        patient_allergies=["Penicillin"],
        raw_items=[
            {
                "raw_text": "Dolo 650 1 tab ?? daily x 3d",
                "drug_name": "Dolo",
                "strength": "650 mg",
                "formulation": "Tablet",
                "dose": "1 tablet",
                "route": "oral",
                "frequency": "unclear (67%)",
                "frequency_per_day": 2,
                "duration_days": 3,
                "confidence": {
                    "drug_name": 0.98,
                    "strength": 0.95,
                    "dose": 0.94,
                    "route": 0.96,
                    "frequency": 0.67,
                    "duration": 0.93,
                },
            }
        ],
    )

    # Demo 2: Duplicate Paracetamol + Warfarin/Ecosprin interaction -> NEEDS_PHARMACIST_REVIEW
    run_saferx_pipeline(
        patient_id="pat002",
        doctor_id="doc001",
        patient_age=58,
        patient_weight_kg=72.0,
        current_meds=["Warf"],
        raw_items=[
            {
                "raw_text": "Ecosprin 150 mg OD",
                "drug_name": "Ecosprin",
                "strength": "150 mg",
                "formulation": "Tablet",
                "dose": "1 tablet",
                "route": "oral",
                "frequency": "once daily",
                "frequency_per_day": 1,
                "duration_days": 30,
                "confidence": {
                    "drug_name": 0.96,
                    "strength": 0.95,
                    "dose": 0.95,
                    "route": 0.97,
                    "frequency": 0.94,
                    "duration": 0.92,
                },
            },
            {
                "raw_text": "Dolo 650 + Crocin 500",
                "drug_name": "Dolo",
                "strength": "650 mg",
                "formulation": "Tablet",
                "dose": "1 tablet",
                "route": "oral",
                "frequency": "twice daily",
                "frequency_per_day": 2,
                "duration_days": 5,
                "confidence": {
                    "drug_name": 0.95,
                    "strength": 0.94,
                    "dose": 0.95,
                    "route": 0.96,
                    "frequency": 0.92,
                    "duration": 0.91,
                },
            },
            {
                "raw_text": "Crocin 500",
                "drug_name": "Crocin",
                "strength": "500 mg",
                "formulation": "Tablet",
                "dose": "1 tablet",
                "route": "oral",
                "frequency": "twice daily",
                "frequency_per_day": 2,
                "duration_days": 5,
                "confidence": {
                    "drug_name": 0.94,
                    "strength": 0.93,
                    "dose": 0.95,
                    "route": 0.95,
                    "frequency": 0.91,
                    "duration": 0.90,
                },
            },
        ],
    )


def list_prescriptions(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    seed_demo_prescriptions()
    conn = get_db()
    try:
        if status_filter and status_filter != "ALL":
            rows = conn.execute(
                "SELECT * FROM prescriptions WHERE status = ? ORDER BY created_at DESC",
                (status_filter,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM prescriptions ORDER BY created_at DESC").fetchall()
    finally:
        conn.close()

    return [
        {
            "id": r["id"],
            "patient_id": r["patient_id"],
            "doctor_id": r["doctor_id"],
            "patient_age": r["patient_age"],
            "patient_weight_kg": r["patient_weight_kg"],
            "patient_allergies": json.loads(r["patient_allergies_json"] or "[]"),
            "current_meds": json.loads(r["current_meds_json"] or "[]"),
            "items": json.loads(r["resolved_items_json"] or r["extracted_items_json"] or "[]"),
            "safety_flags": json.loads(r["safety_flags_json"] or "[]"),
            "interaction_status": r["interaction_status"],
            "kb_version": r["kb_version"],
            "fhir_bundle": json.loads(r["fhir_bundle_json"] or "{}"),
            "min_confidence": r["min_confidence"],
            "status": r["status"],
            "pharmacist_notes": r["pharmacist_notes"],
            "verified_by": r["verified_by"],
            "verified_role": r["verified_role"],
            "verified_at": r["verified_at"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def review_prescription(
    rx_id: str,
    actor_id: str,
    actor_role: str,
    decision: str,
    notes: str = "",
    corrected_items: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Role-gated review:
    - PRESCRIBER_CONFIRMATION_REQUIRED: DOCTOR or ADMIN confirms unclear instructions.
    - NEEDS_PHARMACIST_REVIEW / REVIEW_READY: PHARMACIST or ADMIN verifies before dispensing.
    """
    role = actor_role.upper()
    dec = decision.upper()
    if dec not in {"VERIFIED", "APPROVED", "REJECTED", "CONFIRMED"}:
        raise ValueError("Invalid review decision")

    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (rx_id,)).fetchone()
        if not row:
            raise ValueError(f"Prescription {rx_id} not found")

        current_status = row["status"]
        if current_status == "PRESCRIBER_CONFIRMATION_REQUIRED" and role not in {"DOCTOR", "ADMIN"}:
            raise PermissionError("Prescriber confirmation requires DOCTOR or ADMIN role.")
        if current_status in {"NEEDS_PHARMACIST_REVIEW", "REVIEW_READY"} and role not in {"PHARMACIST", "ADMIN"}:
            raise PermissionError("Pharmacist verification requires PHARMACIST or ADMIN role.")

        if dec == "REJECTED":
            next_status = "REJECTED"
        elif current_status == "PRESCRIBER_CONFIRMATION_REQUIRED" and dec in {"CONFIRMED", "APPROVED"}:
            # After doctor confirms unclear field, route to pharmacist final verification
            next_status = "NEEDS_PHARMACIST_REVIEW"
        else:
            next_status = "PHARMACIST_VERIFIED"

        verified_at = datetime.now(timezone.utc).isoformat()
        items_json = json.dumps(corrected_items) if corrected_items is not None else row["resolved_items_json"]

        conn.execute(
            """
            UPDATE prescriptions
            SET status = ?, pharmacist_notes = ?, verified_by = ?, verified_role = ?, verified_at = ?, resolved_items_json = ?
            WHERE id = ?
            """,
            (next_status, notes, actor_id, role, verified_at, items_json, rx_id),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=actor_id,
        role=role,
        action="SAFERX_PRESCRIPTION_REVIEWED",
        target_resource=f"MedicationRequest/{rx_id}",
        status="SUCCESS",
        reasoning=f"{role} {dec} -> {next_status}: {notes or 'Verified'}",
    )

    return {
        "id": rx_id,
        "status": next_status,
        "verified_by": actor_id,
        "verified_role": role,
        "verified_at": verified_at,
        "notes": notes,
    }


def list_drugs() -> List[Dict[str, Any]]:
    return medicine_kb.search_verified_medicines(limit=100)
