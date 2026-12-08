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
from services import medicine_kb, patient_registry
from services.notification_gateway import send_patient_alert

# Allergy classes -> active ingredients (deterministic, extendable via KB later)
ALLERGY_CLASSES: Dict[str, List[str]] = {
    "penicillin": ["penicillin", "amoxicillin", "ampicillin", "cloxacillin", "piperacillin", "flucloxacillin"],
    "cephalosporin": ["cefixime", "cefuroxime", "ceftriaxone", "cephalexin", "cefpodoxime", "cefadroxil"],
    "sulfa": ["sulfamethoxazole", "sulfasalazine", "sulfadiazine", "cotrimoxazole"],
    "nsaid": ["ibuprofen", "diclofenac", "naproxen", "aspirin", "aceclofenac", "mefenamic acid", "ketorolac", "etoricoxib"],
    "macrolide": ["azithromycin", "clarithromycin", "erythromycin"],
    "fluoroquinolone": ["ciprofloxacin", "levofloxacin", "ofloxacin", "moxifloxacin", "norfloxacin"],
    "statin": ["atorvastatin", "rosuvastatin", "simvastatin"],
}
_ALLERGY_ALIASES = {"sulpha": "sulfa", "sulfonamide": "sulfa", "nsaids": "nsaid", "penicillins": "penicillin",
                    "cephalosporins": "cephalosporin", "macrolides": "macrolide", "quinolone": "fluoroquinolone"}


def _allergy_matches(allergy: str, ingredient: str) -> bool:
    a = _ALLERGY_ALIASES.get(allergy.strip().lower(), allergy.strip().lower())
    ing = ingredient.strip().lower()
    if not a or not ing:
        return False
    if a == ing or ing.startswith(a) or a in ing.split():
        return True
    return ing in ALLERGY_CLASSES.get(a, [])


class SafeRxState(TypedDict, total=False):
    patient_id: str
    doctor_id: Optional[str]
    patient_age: Optional[int]
    tenant_id: str
    encounter_id: Optional[str]
    uploaded_by: Optional[str]
    patient_weight_kg: Optional[float]
    patient_allergies: List[str]
    allergies_recorded: bool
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


RX_FIELDS = ("drug_name", "strength", "dose", "route", "frequency", "duration")


class ScannerUnavailable(RuntimeError):
    """Raised when an image cannot be read (no API key, API error, or nothing legible)."""


def check_prescription_guardrail(content: str) -> Optional[str]:
    """Return rejection reason if Gemini classified the image as NOT a medical prescription."""
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and parsed.get("is_medical_prescription") is False:
        reason = str(parsed.get("rejection_reason") or "This image does not appear to be a valid medical prescription.").strip()
        return reason
    return None


def _extract_text_content(raw_content: Any) -> str:
    """Normalize LangChain AIMessage.content (str or list of content blocks) to plain text."""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: List[str] = []
        for block in raw_content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(raw_content or "")


def parse_extraction(content: str) -> List[Dict[str, Any]]:
    """
    Validate Gemini's JSON. Every item needs a drug name; confidences are clamped to [0, 1] and any
    missing confidence is treated as 0 (unknown = must be confirmed), never as 1.
    """
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = parsed.get("items") if isinstance(parsed, dict) else None
    clean: List[Dict[str, Any]] = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not str(it.get("drug_name") or "").strip():
            continue
        conf_in = it.get("confidence") if isinstance(it.get("confidence"), dict) else {}
        conf = {}
        for f in RX_FIELDS:
            try:
                conf[f] = min(1.0, max(0.0, float(conf_in.get(f, 0.0))))
            except (TypeError, ValueError):
                conf[f] = 0.0
        clean.append({
            "raw_text": str(it.get("raw_text") or it.get("drug_name"))[:200],
            "drug_name": str(it["drug_name"]).strip()[:120],
            "strength": str(it.get("strength") or "")[:40],
            "dose": str(it.get("dose") or "")[:40],
            "route": str(it.get("route") or "")[:40],
            "frequency": str(it.get("frequency") or "")[:60],
            "frequency_per_day": it.get("frequency_per_day") if isinstance(it.get("frequency_per_day"), int) else None,
            "duration_days": it.get("duration_days") if isinstance(it.get("duration_days"), int) else None,
            "food_timing": str(it.get("food_timing") or "Not Specified")[:40],
            "timing_slots": str(it.get("timing_slots") or "")[:60],
            "confidence": conf,
        })
    return clean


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
            from google import genai
            from google.genai import types

            mime = state.get("mime_type") or "image/png"
            prompt_text = (
                "First, verify whether this image is a genuine medical prescription (handwritten or printed). "
                "If it is NOT a medical prescription (e.g. a selfie, landscape, food, random object, meme, or unrelated document), "
                "return ONLY JSON: {\"is_medical_prescription\": false, \"rejection_reason\": \"Brief explanation why it is not a prescription\", \"items\": []}. "
                "If it IS a medical prescription, extract every medicine line item strictly from what is written or ticked in the image. "
                "NEVER guess or recommend unprinted instructions. Look carefully for printed checkboxes, tick marks (✓), circles, or handwritten notes indicating meal timing (Before Food / After Food / With Food / Empty Stomach) and morning/afternoon/night schedules (e.g. 1-0-1). "
                "Return ONLY valid JSON with keys 'is_medical_prescription': true and 'items': a list of objects with: "
                "raw_text (string), drug_name (string), strength (string e.g. '650 mg'), dose (string e.g. '1 tablet'), "
                "route (string e.g. 'oral'), frequency (string e.g. 'twice daily'), frequency_per_day (int), "
                "duration_days (int), food_timing (string: 'Before Food', 'After Food', 'With Food', 'Empty Stomach', or 'Not Specified' strictly based on image ticks/text), "
                "timing_slots (string e.g. 'Morning, Night' or '1-0-1' if marked, else ''), "
                "confidence (object with keys drug_name, strength, dose, route, frequency, duration as floats 0.0-1.0), "
                "uncertain_fields (list of field names < 0.90)."
            )
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))
            candidate_models = list(dict.fromkeys([GEMINI_OCR_MODEL, "gemini-3.6-flash", "gemini-3.5-flash"]))
            content = ""
            last_exc = None
            for model_name in candidate_models:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[
                            types.Part.from_bytes(data=image_bytes, mime_type=mime),
                            prompt_text,
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            thinking_config=types.ThinkingConfig(thinking_budget=0),
                        ),
                    )
                    content = resp.text or ""
                    if content:
                        break
                except Exception as model_exc:
                    last_exc = model_exc
                    err_s = str(model_exc).lower()
                    if any(k in err_s for k in ("503", "unavailable", "high demand", "504", "deadline_exceeded", "timeout", "429", "resource_exhausted", "not found", "404")):
                        continue
                    raise
            if not content:
                raise last_exc or RuntimeError("All vision models failed")
            rejection = check_prescription_guardrail(content)
            if rejection:
                registry.log_audit_event(
                    agent_id=state.get("uploaded_by") or state.get("prescriber_id") or "SafeRxGuardrail",
                    role="SYSTEM",
                    action="IMAGE_GUARDRAIL_REJECTED",
                    target_resource="PrescriptionUpload",
                    status="DENIED",
                    reasoning=rejection,
                )
                raise ValueError(f"Image rejected by safety guardrail: {rejection}")
            items = parse_extraction(content)
            if items:
                return {**state, "raw_items": items}
            raise ScannerUnavailable("No legible medicine lines were found in the image. Please upload a clearer prescription photo.")
        except (ScannerUnavailable, ValueError):
            raise
        except Exception as exc:
            err_lower = str(exc).lower()
            if "deadline_exceeded" in err_lower or "504" in err_lower or "timeout" in err_lower or "timed out" in err_lower:
                raise ScannerUnavailable("The prescription scan took too long to complete. Please try again with a clearer or smaller photo.") from exc
            if "503" in err_lower or "unavailable" in err_lower or "high demand" in err_lower or "429" in err_lower or "quota" in err_lower or "resource_exhausted" in err_lower:
                raise ScannerUnavailable("The prescription scanner is temporarily busy due to high demand. Please wait a few seconds and try again.") from exc
            raise ScannerUnavailable("We could not read this prescription photo right now. Please try a clearer, well-lit image.") from exc
    if image_bytes and not api_key:
        raise ScannerUnavailable("Prescription scanner is not configured (GEMINI_API_KEY missing). Enter the items manually.")

    # Never invent a placeholder drug: without an image or items there is nothing to evaluate.
    raise ScannerUnavailable("No prescription items supplied.")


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
            "food_timing": str(item.get("food_timing") or "Not Specified"),
            "timing_slots": str(item.get("timing_slots") or ""),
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

        if res.get("fuzzy_match"):
            flags.append(
                {
                    "type": "FUZZY_NAME_MATCH",
                    "severity": "PRESCRIBER_CONFIRMATION_REQUIRED",
                    "drug": item["drug_name"],
                    "detail": res["reason"],
                }
            )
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
    age_raw = state.get("patient_age")
    age_known = age_raw is not None
    age = int(age_raw) if age_known else 30  # adult limits only; pediatric checks need a known age
    weight = state.get("patient_weight_kg")
    allergies = [a.strip().lower() for a in (state.get("patient_allergies") or []) if a.strip()]
    current_meds = state.get("current_meds") or []

    if state.get("allergies_recorded") is False and not allergies:
        flags.append(
            {
                "type": "ALLERGY_STATUS_UNKNOWN",
                "severity": "PHARMACIST_REVIEW_REQUIRED",
                "drug": "Patient Profile",
                "detail": "Allergies were never recorded for this patient; ask before dispensing and update the registry.",
            }
        )

    if not age_known:
        flags.append(
            {
                "type": "MISSING_PATIENT_AGE",
                "severity": "HIGH",
                "drug": "Patient Profile",
                "detail": "Date of birth is missing in the patient registry; pediatric and geriatric checks could not run.",
            }
        )

    # 1. Missing patient weight check for pediatric/elderly
    if age_known and (age < 18 or age >= 65) and (weight is None or float(weight) <= 0):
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
                if _allergy_matches(al, ing_low):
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
            if age_known and age < 12 and not bool(rule["pediatric_allowed"]):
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
    if flag_types & {"LOW_FIELD_CONFIDENCE", "FUZZY_NAME_MATCH"}:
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
                    "requester": {"reference": f"Practitioner/{state.get('doctor_id')}"},
                    **({"encounter": {"reference": f"Encounter/{state['encounter_id']}"}} if state.get("encounter_id") else {}),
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
             fhir_bundle_json, min_confidence, status, created_at, tenant_id, encounter_id, uploaded_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rx_id,
                state["patient_id"],
                state.get("doctor_id"),
                state.get("patient_age"),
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
                state.get("tenant_id") or "hosp_a",
                state.get("encounter_id"),
                state.get("uploaded_by"),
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
        patient_id=state["patient_id"],
        tenant_id=state.get("tenant_id"),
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


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------
def _patient_context(patient_id: str, tenant_id: str, weight_override: Optional[float],
                     extra_allergies: Optional[List[str]], extra_meds: Optional[List[str]]) -> Dict[str, Any]:
    """Age, weight, allergies and current medicines come from the shared registry (no defaults)."""
    patient = patient_registry.require_patient(patient_id, tenant_id)
    weight = weight_override if weight_override is not None else patient["weight_kg"]
    allergies = list(dict.fromkeys(patient["allergies"] + [a for a in (extra_allergies or []) if a.strip()]))
    meds = list(dict.fromkeys(patient["current_meds"] + [m for m in (extra_meds or []) if m.strip()]))
    return {"patient": patient, "age": patient["age"], "weight": weight, "allergies": allergies, "meds": meds,
            "allergies_recorded": patient["allergies_recorded"] or bool(extra_allergies)}


def run_saferx_pipeline(
    patient_id: str,
    prescriber_id: str,
    tenant_id: str = "hosp_a",
    uploaded_by: Optional[str] = None,
    encounter_id: Optional[str] = None,
    weight_override_kg: Optional[float] = None,
    extra_allergies: Optional[List[str]] = None,
    extra_current_meds: Optional[List[str]] = None,
    raw_items: Optional[List[Dict[str, Any]]] = None,
    image_bytes: Optional[bytes] = None,
    mime_type: str = "image/png",
    image_path: Optional[str] = None,
    notes_text: str = "",
) -> Dict[str, Any]:
    medicine_kb.ensure_medicine_kb_seeded()
    ctx = _patient_context(patient_id, tenant_id, weight_override_kg, extra_allergies, extra_current_meds)
    if weight_override_kg is not None and ctx["patient"]["weight_kg"] is None:
        patient_registry.update_clinical(patient_id, weight_kg=weight_override_kg)
    result = _SAFERX_GRAPH.invoke(
        {
            "patient_id": patient_id,
            "doctor_id": prescriber_id,
            "tenant_id": tenant_id,
            "encounter_id": encounter_id,
            "uploaded_by": uploaded_by or prescriber_id,
            "patient_age": ctx["age"],
            "patient_weight_kg": ctx["weight"],
            "patient_allergies": ctx["allergies"],
            "allergies_recorded": ctx["allergies_recorded"],
            "current_meds": ctx["meds"],
            "raw_items": raw_items or [],
            "image_bytes": image_bytes,
            "mime_type": mime_type,
            "image_path": image_path,
            "notes_text": notes_text,
        }
    )
    if result.get("guardrail_blocked"):
        raise ValueError(result.get("guardrail_reason", "Blocked by ATS Guardrails"))
    return get_prescription(result["rx_id"])


def _recheck(row, items: List[Dict[str, Any]], human_confirmed: bool) -> Dict[str, Any]:
    """Re-run KB resolution + every deterministic safety rule on (possibly corrected) items."""
    patient = patient_registry.get_patient(row["patient_id"]) or {}
    normalized = []
    for it in items:
        strength = str(it.get("strength") or "")
        freq = int(it.get("frequency_per_day") or _parse_freq_per_day(it.get("frequency")))
        conf = {k: 1.0 for k in ("drug_name", "strength", "dose", "route", "frequency", "duration")} if human_confirmed \
            else (it.get("field_confidence") or {})
        normalized.append({
            "raw_text": it.get("raw_text") or it.get("drug_name", ""),
            "drug_name": str(it.get("drug_name", "")).strip(),
            "strength": strength,
            "strength_mg": _parse_strength_mg(strength, it.get("strength_mg")),
            "formulation": str(it.get("formulation") or "Tablet"),
            "dose": str(it.get("dose") or "1 tablet"),
            "route": str(it.get("route") or "oral"),
            "frequency": str(it.get("frequency") or f"{freq}x daily"),
            "frequency_per_day": freq,
            "duration_days": int(it.get("duration_days") or 5),
            "field_confidence": conf,
            "uncertain_fields": [] if human_confirmed else list(it.get("uncertain_fields") or []),
        })
        if not normalized[-1]["drug_name"]:
            raise ValueError("Every item needs a drug_name")
    state: SafeRxState = {
        "patient_id": row["patient_id"],
        "patient_age": patient.get("age"),
        "patient_weight_kg": patient.get("weight_kg"),
        "patient_allergies": patient.get("allergies", []),
        "allergies_recorded": patient.get("allergies_recorded", True),
        "current_meds": patient.get("current_meds", []),
        "normalized_items": normalized,
        "safety_flags": [],
    }
    state = _resolve_node(state)
    state = _safety_node(state)
    if human_confirmed:
        # The prescriber has looked at the resolved drug names: fuzzy-match warnings are answered.
        state["safety_flags"] = [f for f in state["safety_flags"] if f["type"] != "FUZZY_NAME_MATCH"]
    return state


TERMINAL = {"REJECTED", "DISPENSED"}
SERIOUS = {"HIGH", "CRITICAL"}


def _load_rx(conn, rx_id: str):
    row = conn.execute("SELECT * FROM prescriptions WHERE id = ?", (rx_id,)).fetchone()
    if not row:
        raise LookupError(f"Prescription {rx_id} not found")
    return row


def _same_tenant(row, user: Dict[str, Any]) -> None:
    if (row["tenant_id"] or "hosp_a") != (user.get("tenant_id") or "hosp_a"):
        raise PermissionError("Prescription belongs to another hospital")


def can_view(row: Dict[str, Any], user: Dict[str, Any]) -> bool:
    role = str(user.get("role", "")).upper()
    if role == "PATIENT":
        return row["patient_id"] == user.get("sub")
    if (row.get("tenant_id") or "hosp_a") != (user.get("tenant_id") or "hosp_a"):
        return False
    if role == "DOCTOR":
        return row["doctor_id"] == user.get("sub")
    return role in {"PHARMACIST", "ADMIN"}


def _save(conn, rx_id: str, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE prescriptions SET {cols} WHERE id = ?", (*fields.values(), rx_id))


def _audit(user, action, rx_id, reasoning, patient_id, status="SUCCESS"):
    registry.log_audit_event(
        agent_id=user["sub"], role=str(user["role"]).upper(), action=action,
        target_resource=f"MedicationRequest/{rx_id}", status=status, reasoning=reasoning,
        patient_id=patient_id, tenant_id=user.get("tenant_id"),
    )


def amend_prescription(rx_id: str, user: Dict[str, Any], corrected_items: List[Dict[str, Any]], notes: str = "") -> Dict[str, Any]:
    """
    Correct misread fields, then RE-RUN every safety rule on the corrected items.
    - Prescribing doctor: corrections count as confirmation -> pharmacist review.
    - Pharmacist: corrections change the order, so the prescriber must confirm them.
    """
    role = str(user["role"]).upper()
    if not corrected_items:
        raise ValueError("corrected_items is required")
    conn = get_db()
    try:
        row = _load_rx(conn, rx_id)
        _same_tenant(row, user)
        if row["status"] in TERMINAL or row["status"] == "PHARMACIST_VERIFIED":
            raise ValueError(f"Prescription is {row['status']}; it can no longer be edited")
        if role == "DOCTOR":
            if row["doctor_id"] != user["sub"]:
                raise PermissionError("Only the prescribing doctor can amend this prescription")
        elif role != "PHARMACIST":
            raise PermissionError("Only the prescriber or a pharmacist can amend")
        before = json.loads(row["resolved_items_json"] or row["extracted_items_json"] or "[]")
        # Re-check first (it reads the KB on its own connection), then write in this transaction.
        state = _recheck(row, corrected_items, human_confirmed=True)
        _log_corrections(conn, row, before, corrected_items, user)
        flags = state["safety_flags"]
        if role == "PHARMACIST":
            flags = flags + [{
                "type": "PHARMACIST_CORRECTION", "severity": "PRESCRIBER_CONFIRMATION_REQUIRED",
                "drug": "Prescription", "detail": f"Pharmacist {user['sub']} corrected fields; prescriber must confirm. {notes}".strip(),
            }]
            status = "PRESCRIBER_CONFIRMATION_REQUIRED"
        else:
            status = "NEEDS_PHARMACIST_REVIEW" if flags else "REVIEW_READY"
        _save(conn, rx_id, resolved_items_json=json.dumps(state["resolved_items"]), safety_flags_json=json.dumps(flags),
              interaction_status=state["interaction_status"], status=status, min_confidence=1.0,
              pharmacist_notes=notes or row["pharmacist_notes"])
        conn.commit()
    finally:
        conn.close()
    _audit(user, "SAFERX_PRESCRIPTION_AMENDED", rx_id,
           f"{role} amended {len(corrected_items)} items; safety re-run -> {status} ({len(flags)} flags)", row["patient_id"])
    return get_prescription(rx_id)


CORRECTABLE = {"drug_name": "drug_name", "strength": "strength", "dose": "dose", "route": "route",
               "frequency": "frequency_per_day", "duration": "duration_days"}


def _log_corrections(conn, row, before: List[Dict[str, Any]], after: List[Dict[str, Any]], user: Dict[str, Any]) -> None:
    """Every human correction of a scanned field is a free accuracy label for the scanner."""
    if not row["image_path"]:
        return  # typed prescriptions are not scanner output
    norm = lambda v: str(v if v is not None else "").strip().lower()
    for idx, old in enumerate(before):
        new = after[idx] if idx < len(after) else {}
        conf = old.get("field_confidence") or {}
        for field, key in CORRECTABLE.items():
            changed = norm(old.get(key)) != norm(new.get(key)) if new else True
            conn.execute(
                "INSERT INTO rx_scanner_feedback (rx_id, item_index, field, scanned_value, corrected_value, "
                "confidence, was_corrected, actor_id, actor_role, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (row["id"], idx, field, str(old.get(key) or ""), str(new.get(key) or "") if new else "",
                 float(conf.get(field, 0.0)), 1 if changed else 0, user["sub"], str(user["role"]).upper(),
                 datetime.now(timezone.utc).isoformat()),
            )


def scanner_metrics(tenant_id: str) -> Dict[str, Any]:
    """Field-level accuracy of the scanner, measured from human corrections (production evaluation)."""
    conn = get_db()
    try:
        scanned = conn.execute(
            "SELECT COUNT(*) FROM prescriptions WHERE image_path IS NOT NULL AND COALESCE(tenant_id, 'hosp_a') = ?",
            (tenant_id,),
        ).fetchone()[0]
        rows = conn.execute(
            """
            SELECT f.field, f.confidence, f.was_corrected FROM rx_scanner_feedback f
            JOIN prescriptions p ON p.id = f.rx_id WHERE COALESCE(p.tenant_id, 'hosp_a') = ?
            """,
            (tenant_id,),
        ).fetchall()
    finally:
        conn.close()
    per_field: Dict[str, Dict[str, Any]] = {}
    for f in CORRECTABLE:
        r = [x for x in rows if x["field"] == f]
        hi = [x for x in r if x["confidence"] >= OCR_CONFIDENCE_THRESHOLD]
        lo = [x for x in r if x["confidence"] < OCR_CONFIDENCE_THRESHOLD]
        rate = lambda xs: round(100 * sum(x["was_corrected"] for x in xs) / len(xs), 1) if xs else None
        per_field[f] = {"reviewed": len(r), "accuracy_pct": None if not r else round(100 - rate(r), 1),
                        "error_rate_when_confident_pct": rate(hi), "error_rate_when_flagged_pct": rate(lo)}
    return {
        "scanned_prescriptions": scanned,
        "reviewed_fields": len(rows),
        "threshold": OCR_CONFIDENCE_THRESHOLD,
        "per_field": per_field,
        "how_to_read": ("accuracy = fields not changed by a human reviewer. If 'error rate when confident' is high, "
                        "the 90% gate is letting errors through and the threshold must be raised."),
        "has_data": bool(rows),
    }


def review_prescription(rx_id: str, user: Dict[str, Any], decision: str, notes: str = "") -> Dict[str, Any]:
    """
    Strict workflow:
      PRESCRIBER_CONFIRMATION_REQUIRED --CONFIRMED (prescribing doctor)--> NEEDS_PHARMACIST_REVIEW | REVIEW_READY
      NEEDS_PHARMACIST_REVIEW | REVIEW_READY --VERIFIED (pharmacist; override note if HIGH/CRITICAL)--> PHARMACIST_VERIFIED
      PHARMACIST_VERIFIED --DISPENSED (pharmacist)--> DISPENSED
      any non-terminal --REJECTED (prescriber, pharmacist, admin)--> REJECTED
    """
    role = str(user["role"]).upper()
    dec = decision.upper()
    if dec == "APPROVED":
        dec = "VERIFIED"
    if dec not in {"CONFIRMED", "VERIFIED", "DISPENSED", "REJECTED"}:
        raise ValueError("decision must be CONFIRMED, VERIFIED, DISPENSED or REJECTED")
    now = datetime.now(timezone.utc).isoformat()
    conn = get_db()
    try:
        row = _load_rx(conn, rx_id)
        _same_tenant(row, user)
        cur = row["status"]
        if cur in TERMINAL:
            raise ValueError(f"Prescription is already {cur}")
        flags = json.loads(row["safety_flags_json"] or "[]")

        if dec == "REJECTED":
            if role == "DOCTOR" and row["doctor_id"] != user["sub"]:
                raise PermissionError("Only the prescribing doctor can reject as prescriber")
            if role not in {"DOCTOR", "PHARMACIST", "ADMIN"}:
                raise PermissionError("Not allowed")
            if not notes.strip():
                raise ValueError("A reason is required to reject")
            _save(conn, rx_id, status="REJECTED", pharmacist_notes=notes, verified_by=user["sub"], verified_role=role, verified_at=now)
            nxt = "REJECTED"
        elif dec == "CONFIRMED":
            if cur != "PRESCRIBER_CONFIRMATION_REQUIRED":
                raise ValueError(f"Nothing to confirm (status {cur})")
            if role != "DOCTOR" or row["doctor_id"] != user["sub"]:
                raise PermissionError("Only the prescribing doctor can confirm unclear fields")
            items = json.loads(row["resolved_items_json"] or row["extracted_items_json"] or "[]")
            state = _recheck(row, items, human_confirmed=True)
            flags = state["safety_flags"]
            nxt = "NEEDS_PHARMACIST_REVIEW" if flags else "REVIEW_READY"
            _save(conn, rx_id, status=nxt, safety_flags_json=json.dumps(flags), resolved_items_json=json.dumps(state["resolved_items"]),
                  interaction_status=state["interaction_status"], min_confidence=1.0,
                  pharmacist_notes=notes.strip() or row["pharmacist_notes"],
                  override_notes=notes.strip() or row["override_notes"])
        elif dec == "VERIFIED":
            if cur not in {"NEEDS_PHARMACIST_REVIEW", "REVIEW_READY"}:
                raise ValueError(f"Cannot verify a prescription in status {cur}")
            if role != "PHARMACIST":
                raise PermissionError("Only a pharmacist can verify")
            serious = [f for f in flags if f.get("severity") in SERIOUS]
            if serious and len(notes.strip()) < 10:
                raise ValueError(f"{len(serious)} HIGH/CRITICAL flags: write an override justification (10+ characters) or reject")
            nxt = "PHARMACIST_VERIFIED"
            _save(conn, rx_id, status=nxt, pharmacist_notes=notes, verified_by=user["sub"], verified_role=role, verified_at=now,
                  override_notes=notes if serious else None)
        else:  # DISPENSED
            if cur != "PHARMACIST_VERIFIED":
                raise ValueError("Only pharmacist-verified prescriptions can be dispensed")
            if role != "PHARMACIST":
                raise PermissionError("Only a pharmacist can dispense")
            nxt = "DISPENSED"
            _save(conn, rx_id, status=nxt, dispensed_by=user["sub"], dispensed_at=now)
        conn.commit()
    finally:
        conn.close()

    _audit(user, "SAFERX_PRESCRIPTION_REVIEWED", rx_id, f"{role} {dec}: {cur} -> {nxt}. {notes}".strip(), row["patient_id"])
    if nxt in {"PHARMACIST_VERIFIED", "DISPENSED", "REJECTED"}:
        patient = patient_registry.get_patient(row["patient_id"]) or {}
        msg = {
            "PHARMACIST_VERIFIED": "Your prescription was checked by the pharmacist and is ready to collect.",
            "DISPENSED": "Your medicines were dispensed. Open FHIRFlow to see dose instructions.",
            "REJECTED": "Your prescription needs changes; the hospital will contact you.",
        }[nxt]
        send_patient_alert(patient_id=row["patient_id"], phone=patient.get("phone"), title=f"Prescription {rx_id}",
                           message=msg, notif_type="SAFERX_STATUS")
    return get_prescription(rx_id)


def _rx_dict(r) -> Dict[str, Any]:
    return {
        "id": r["id"],
        "patient_id": r["patient_id"],
        "doctor_id": r["doctor_id"],
        "tenant_id": r["tenant_id"],
        "encounter_id": r["encounter_id"],
        "uploaded_by": r["uploaded_by"],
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
        "override_notes": r["override_notes"],
        "verified_by": r["verified_by"],
        "verified_role": r["verified_role"],
        "verified_at": r["verified_at"],
        "dispensed_by": r["dispensed_by"],
        "dispensed_at": r["dispensed_at"],
        "created_at": r["created_at"],
    }


def get_prescription(rx_id: str) -> Dict[str, Any]:
    conn = get_db()
    try:
        return _rx_dict(_load_rx(conn, rx_id))
    finally:
        conn.close()


def list_prescriptions(user: Dict[str, Any], status_filter: Optional[str] = None,
                       patient_id: Optional[str] = None, encounter_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Patients see their own; doctors their own orders; pharmacists/admins their hospital's queue."""
    role = str(user.get("role", "")).upper()
    clauses, params = [], []
    if role == "PATIENT":
        clauses.append("patient_id = ?")
        params.append(user["sub"])
    else:
        clauses.append("COALESCE(tenant_id, 'hosp_a') = ?")
        params.append(user.get("tenant_id") or "hosp_a")
        if role == "DOCTOR":
            clauses.append("doctor_id = ?")
            params.append(user["sub"])
        elif role not in {"PHARMACIST", "ADMIN"}:
            return []
    if status_filter and status_filter != "ALL":
        clauses.append("status = ?")
        params.append(status_filter)
    if patient_id:
        clauses.append("patient_id = ?")
        params.append(patient_id)
    if encounter_id:
        clauses.append("encounter_id = ?")
        params.append(encounter_id)
    conn = get_db()
    try:
        rows = conn.execute(
            f"SELECT * FROM prescriptions WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT 200", params
        ).fetchall()
    finally:
        conn.close()
    return [_rx_dict(r) for r in rows]


def seed_demo_prescriptions() -> None:
    """Seed demo SafeRx prescriptions once (startup only)."""
    medicine_kb.ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM prescriptions").fetchone()[0]
    finally:
        conn.close()
    if cnt > 0:
        return
    full = lambda d, s, do, r, f, du: {"drug_name": d, "strength": s, "dose": do, "route": r, "frequency": f, "duration": du}
    # 1. Unclear frequency (67%) -> prescriber must confirm (pat001: Penicillin allergy)
    run_saferx_pipeline(
        patient_id="pat001", prescriber_id="doc001",
        raw_items=[{"raw_text": "Dolo 650 1 tab ?? daily x 3d", "drug_name": "Dolo", "strength": "650 mg", "formulation": "Tablet",
                    "dose": "1 tablet", "route": "oral", "frequency": "unclear", "frequency_per_day": 2, "duration_days": 3,
                    "confidence": full(0.98, 0.95, 0.94, 0.96, 0.67, 0.93)}],
    )
    # 2. pat002 takes Warfarin (registry) + Ecosprin, duplicate Paracetamol -> pharmacist review
    run_saferx_pipeline(
        patient_id="pat002", prescriber_id="doc001",
        raw_items=[
            {"raw_text": "Ecosprin 150 mg OD", "drug_name": "Ecosprin", "strength": "150 mg", "formulation": "Tablet", "dose": "1 tablet",
             "route": "oral", "frequency": "once daily", "frequency_per_day": 1, "duration_days": 30,
             "confidence": full(0.96, 0.95, 0.95, 0.97, 0.94, 0.92)},
            {"raw_text": "Dolo 650 BD", "drug_name": "Dolo", "strength": "650 mg", "formulation": "Tablet", "dose": "1 tablet",
             "route": "oral", "frequency": "twice daily", "frequency_per_day": 2, "duration_days": 5,
             "confidence": full(0.95, 0.94, 0.95, 0.96, 0.92, 0.91)},
            {"raw_text": "Crocin 500 BD", "drug_name": "Crocin", "strength": "500 mg", "formulation": "Tablet", "dose": "1 tablet",
             "route": "oral", "frequency": "twice daily", "frequency_per_day": 2, "duration_days": 5,
             "confidence": full(0.94, 0.93, 0.95, 0.95, 0.91, 0.90)},
        ],
    )


def list_drugs() -> List[Dict[str, Any]]:
    return medicine_kb.search_verified_medicines(limit=100)


def scan_image(image_bytes: bytes, mime_type: str = "image/png") -> List[Dict[str, Any]]:
    """Run only the Gemini extraction step (used by the offline evaluation script)."""
    return _extract_node({"image_bytes": image_bytes, "mime_type": mime_type, "raw_items": []})["raw_items"]
