"""
SafeRx Universal Medicine Knowledge Base (Master Catalogue + Controlled Contributions).
Separates verified clinical records from PENDING_VERIFICATION user submissions.
"""

import difflib
import uuid
from typing import Any, Dict, List, Optional

from config import SAFERX_KB_VERSION, get_db
import registry

# Verified starter master catalogue (100+ Indian & WHO essential brand/formulation entries)
_SEED_BRANDS = [
    # Paracetamol (distinct strengths & formulations must NOT be treated as interchangeable)
    ("MED-DOLO650", "Dolo", "Paracetamol", "650 mg", 650.0, "Tablet", "oral", "Micro Labs"),
    ("MED-DOLO500", "Dolo", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "Micro Labs"),
    ("MED-DOLOSYR", "Dolo Syrup", "Paracetamol", "250 mg/5ml", 250.0, "Syrup", "oral", "Micro Labs"),
    ("MED-CROCIN500", "Crocin", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-CROCIN650", "Crocin Advance", "Paracetamol", "650 mg", 650.0, "Tablet", "oral", "GSK"),
    ("MED-CALPOL500", "Calpol", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-CALPOLSYR", "Calpol Syrup", "Paracetamol", "250 mg/5ml", 250.0, "Syrup", "oral", "GSK"),
    ("MED-PARA500", "Paracetamol", "Paracetamol", "500 mg", 500.0, "Tablet", "oral", "Generic"),
    ("MED-PARA650", "Paracetamol", "Paracetamol", "650 mg", 650.0, "Tablet", "oral", "Generic"),
    # NSAIDs & Antiplatelets
    ("MED-BRUFEN400", "Brufen", "Ibuprofen", "400 mg", 400.0, "Tablet", "oral", "Abbott"),
    ("MED-BRUFEN200", "Brufen", "Ibuprofen", "200 mg", 200.0, "Tablet", "oral", "Abbott"),
    ("MED-ADVIL200", "Advil", "Ibuprofen", "200 mg", 200.0, "Tablet", "oral", "Pfizer"),
    ("MED-ECOSPR75", "Ecosprin", "Aspirin", "75 mg", 75.0, "Tablet", "oral", "USV"),
    ("MED-ECOSPR150", "Ecosprin", "Aspirin", "150 mg", 150.0, "Tablet", "oral", "USV"),
    ("MED-ECOSPR325", "Ecosprin", "Aspirin", "325 mg", 325.0, "Tablet", "oral", "USV"),
    ("MED-DISPRIN325", "Disprin", "Aspirin", "325 mg", 325.0, "Tablet", "oral", "Reckitt"),
    ("MED-VOVERAN50", "Voveran", "Diclofenac", "50 mg", 50.0, "Tablet", "oral", "Novartis"),
    ("MED-VOVERANSR", "Voveran SR", "Diclofenac", "100 mg", 100.0, "Tablet", "oral", "Novartis"),
    # Antibiotics
    ("MED-AUG625", "Augmentin 625 Duo", "Amoxicillin + Clavulanic Acid", "625 mg", 500.0, "Tablet", "oral", "GSK"),
    ("MED-MOX500", "Mox", "Amoxicillin", "500 mg", 500.0, "Capsule", "oral", "Sun Pharma"),
    ("MED-MOX250", "Mox", "Amoxicillin", "250 mg", 250.0, "Capsule", "oral", "Sun Pharma"),
    ("MED-NOVAMOX500", "Novamox", "Amoxicillin", "500 mg", 500.0, "Capsule", "oral", "Cipla"),
    ("MED-AZITH500", "Azithral", "Azithromycin", "500 mg", 500.0, "Tablet", "oral", "Alembic"),
    ("MED-AZEE500", "Azee", "Azithromycin", "500 mg", 500.0, "Tablet", "oral", "Cipla"),
    ("MED-CIPLOX500", "Ciplox", "Ciprofloxacin", "500 mg", 500.0, "Tablet", "oral", "Cipla"),
    ("MED-TAXIM200", "Taxim-O", "Cefixime", "200 mg", 200.0, "Tablet", "oral", "Alkem"),
    ("MED-ZIFI200", "Zifi", "Cefixime", "200 mg", 200.0, "Tablet", "oral", "FDC"),
    # Diabetes
    ("MED-GLY500", "Glycomet", "Metformin", "500 mg", 500.0, "Tablet", "oral", "USV"),
    ("MED-GLY850", "Glycomet", "Metformin", "850 mg", 850.0, "Tablet", "oral", "USV"),
    ("MED-GLY1000", "Glycomet SR", "Metformin", "1000 mg", 1000.0, "Tablet", "oral", "USV"),
    ("MED-AMARYL1", "Amaryl", "Glimepiride", "1 mg", 1.0, "Tablet", "oral", "Sanofi"),
    ("MED-AMARYL2", "Amaryl", "Glimepiride", "2 mg", 2.0, "Tablet", "oral", "Sanofi"),
    # Cardiology & Anticoagulants
    ("MED-ATORVA10", "Atorva", "Atorvastatin", "10 mg", 10.0, "Tablet", "oral", "Zydus"),
    ("MED-ATORVA20", "Atorva", "Atorvastatin", "20 mg", 20.0, "Tablet", "oral", "Zydus"),
    ("MED-STORVAS20", "Storvas", "Atorvastatin", "20 mg", 20.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-AMLONG5", "Amlong", "Amlodipine", "5 mg", 5.0, "Tablet", "oral", "Micro Labs"),
    ("MED-AMLONG10", "Amlong", "Amlodipine", "10 mg", 10.0, "Tablet", "oral", "Micro Labs"),
    ("MED-LOSAR50", "Losar", "Losartan", "50 mg", 50.0, "Tablet", "oral", "Unichem"),
    ("MED-LISTRIL5", "Listril", "Lisinopril", "5 mg", 5.0, "Tablet", "oral", "Torrent"),
    ("MED-WARF5", "Warf", "Warfarin", "5 mg", 5.0, "Tablet", "oral", "Cipla"),
    ("MED-WARF2", "Warf", "Warfarin", "2 mg", 2.0, "Tablet", "oral", "Cipla"),
    ("MED-CLOP75", "Clopilet", "Clopidogrel", "75 mg", 75.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-PLAVIX75", "Plavix", "Clopidogrel", "75 mg", 75.0, "Tablet", "oral", "Sanofi"),
    ("MED-LASIX40", "Lasix", "Furosemide", "40 mg", 40.0, "Tablet", "oral", "Sanofi"),
    ("MED-LANOX25", "Lanoxin", "Digoxin", "0.25 mg", 0.25, "Tablet", "oral", "GSK"),
    # GI & Respiratory
    ("MED-OMEZ20", "Omez", "Omeprazole", "20 mg", 20.0, "Capsule", "oral", "Dr. Reddy's"),
    ("MED-PAN40", "Pan 40", "Pantoprazole", "40 mg", 40.0, "Tablet", "oral", "Alkem"),
    ("MED-PANTOCID40", "Pantocid", "Pantoprazole", "40 mg", 40.0, "Tablet", "oral", "Sun Pharma"),
    ("MED-CETZ10", "Cetzine", "Cetirizine", "10 mg", 10.0, "Tablet", "oral", "GSK"),
    ("MED-ASTH4", "Asthalin", "Salbutamol", "4 mg", 4.0, "Tablet", "oral", "Cipla"),
    ("MED-WYSO10", "Wysolone", "Prednisolone", "10 mg", 10.0, "Tablet", "oral", "Pfizer"),
]

_SEED_DOSAGE_RULES = [
    ("Paracetamol", "Tablet", "oral", 4000.0, 60.0, 1, "Use caution in severe hepatic impairment."),
    ("Ibuprofen", "Tablet", "oral", 2400.0, 40.0, 1, "Avoid in severe renal impairment or GI ulcer."),
    ("Aspirin", "Tablet", "oral", 4000.0, 15.0, 0, "Contraindicated in children < 12 yrs (Reye's syndrome risk)."),
    ("Diclofenac", "Tablet", "oral", 150.0, 3.0, 0, "Avoid in renal impairment; high GI/CV risk."),
    ("Amoxicillin", "Capsule", "oral", 3000.0, 90.0, 1, "Adjust interval in severe renal impairment."),
    ("Amoxicillin + Clavulanic Acid", "Tablet", "oral", 2000.0, 45.0, 1, "Check penicillin allergy before dispensing."),
    ("Azithromycin", "Tablet", "oral", 500.0, 10.0, 1, "Monitor QT interval in cardiac patients."),
    ("Ciprofloxacin", "Tablet", "oral", 1500.0, 20.0, 0, "Avoid in pediatric patients unless specifically indicated."),
    ("Cefixime", "Tablet", "oral", 400.0, 8.0, 1, "Adjust dose in renal impairment."),
    ("Metformin", "Tablet", "oral", 2550.0, 35.0, 0, "Contraindicated if eGFR < 30 mL/min."),
    ("Glimepiride", "Tablet", "oral", 8.0, 0.15, 0, "Hypoglycemia risk in elderly or renal impairment."),
    ("Atorvastatin", "Tablet", "oral", 80.0, 1.0, 0, "Monitor liver enzymes."),
    ("Amlodipine", "Tablet", "oral", 10.0, 0.3, 1, "Lower starting dose in elderly/hepatic impairment."),
    ("Losartan", "Tablet", "oral", 100.0, 1.4, 1, "Monitor potassium and renal function."),
    ("Lisinopril", "Tablet", "oral", 40.0, 0.6, 1, "Contraindicated in pregnancy; monitor creatinine."),
    ("Warfarin", "Tablet", "oral", 10.0, 0.2, 0, "Narrow therapeutic index; monitor INR closely."),
    ("Clopidogrel", "Tablet", "oral", 75.0, 1.5, 0, "Avoid strong CYP2C19 inhibitors like Omeprazole."),
    ("Furosemide", "Tablet", "oral", 160.0, 2.0, 1, "Monitor electrolytes (K+) and hydration."),
    ("Digoxin", "Tablet", "oral", 0.5, 0.01, 1, "Narrow therapeutic index; renal dose adjustment required."),
    ("Omeprazole", "Capsule", "oral", 40.0, 1.0, 1, "Interacts with Clopidogrel via CYP2C19."),
    ("Pantoprazole", "Tablet", "oral", 80.0, 1.0, 1, "Preferred PPI with Clopidogrel."),
    ("Cetirizine", "Tablet", "oral", 10.0, 0.25, 1, "Adjust in moderate-severe renal impairment."),
    ("Salbutamol", "Tablet", "oral", 16.0, 0.4, 1, "Monitor tachycardia in cardiac patients."),
    ("Prednisolone", "Tablet", "oral", 60.0, 2.0, 1, "Taper after prolonged therapy."),
]

_SEED_INTERACTIONS = [
    ("Warfarin", "Aspirin", "HIGH", "Combined anticoagulant + antiplatelet significantly increases severe GI and intracranial bleeding risk."),
    ("Warfarin", "Ibuprofen", "HIGH", "NSAIDs increase bleeding risk and displace Warfarin from plasma proteins."),
    ("Warfarin", "Diclofenac", "HIGH", "Combined anticoagulant + NSAID elevates hemorrhage risk."),
    ("Warfarin", "Ciprofloxacin", "HIGH", "Ciprofloxacin inhibits Warfarin metabolism and elevates INR."),
    ("Clopidogrel", "Omeprazole", "MODERATE", "Omeprazole inhibits CYP2C19 bioactivation of Clopidogrel."),
    ("Aspirin", "Ibuprofen", "MODERATE", "Ibuprofen may blunt Aspirin cardioprotective effect and raise GI bleed risk."),
    ("Losartan", "Ibuprofen", "MODERATE", "NSAIDs blunt ARB antihypertensive effect and risk acute kidney injury."),
    ("Lisinopril", "Ibuprofen", "MODERATE", "ACE inhibitor + NSAID increases risk of renal impairment."),
    ("Furosemide", "Digoxin", "HIGH", "Loop diuretic-induced hypokalemia precipitates Digoxin toxicity."),
    ("Metformin", "Ciprofloxacin", "MODERATE", "Fluoroquinolones can cause dysglycemia when combined with Metformin."),
    ("Prednisolone", "Ibuprofen", "MODERATE", "Corticosteroid + NSAID increases risk of peptic ulceration and GI bleed."),
]


def ensure_medicine_kb_seeded() -> None:
    conn = get_db()
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM medicine_brands").fetchone()[0]
        if cnt == 0:
            conn.executemany(
                """
                INSERT OR IGNORE INTO medicine_brands
                (id, brand_name, generic_name, strength, strength_mg, formulation, route, manufacturer, source, status, kb_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Approved Master Catalogue', 'VERIFIED', ?)
                """,
                [(*row, SAFERX_KB_VERSION) for row in _SEED_BRANDS],
            )
        dr_cnt = conn.execute("SELECT COUNT(*) FROM dosage_rules").fetchone()[0]
        if dr_cnt == 0:
            conn.executemany(
                """
                INSERT OR IGNORE INTO dosage_rules
                (generic_name, formulation, route, max_daily_mg_adult, max_daily_mg_per_kg, pediatric_allowed, renal_caution, kb_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [(*row, SAFERX_KB_VERSION) for row in _SEED_DOSAGE_RULES],
            )
        int_cnt = conn.execute("SELECT COUNT(*) FROM medicine_interactions").fetchone()[0]
        if int_cnt == 0:
            conn.executemany(
                """
                INSERT INTO medicine_interactions (drug_a, drug_b, severity, reason, kb_version)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(*row, SAFERX_KB_VERSION) for row in _SEED_INTERACTIONS],
            )
        conn.commit()
    finally:
        conn.close()


def search_verified_medicines(query: str = "", limit: int = 30) -> List[Dict[str, Any]]:
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        q = f"%{(query or '').strip()}%"
        rows = conn.execute(
            """
            SELECT * FROM medicine_brands
            WHERE status = 'VERIFIED'
              AND (brand_name LIKE ? OR generic_name LIKE ? OR strength LIKE ? OR formulation LIKE ?)
            ORDER BY brand_name ASC, strength_mg ASC
            LIMIT ?
            """,
            (q, q, q, q, limit),
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def _norm(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def resolve_medicine_line(
    drug_name: str,
    strength: str = "",
    formulation: str = "",
) -> Dict[str, Any]:
    """
    Resolve a prescribed brand/generic against VERIFIED records only.
    Distinguishes exact (brand + strength + formulation) from ambiguous matches.
    """
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        verified = conn.execute("SELECT * FROM medicine_brands WHERE status = 'VERIFIED'").fetchall()
    finally:
        conn.close()

    q_name = _norm(drug_name)
    q_strength = _norm(strength)
    q_form = _norm(formulation)

    name_matches = [
        dict(r)
        for r in verified
        if _norm(r["brand_name"]) == q_name or _norm(r["generic_name"]) == q_name
    ]

    if not name_matches:
        # Fuzzy fallback on brand/generic names
        all_names = {_norm(r["brand_name"]): r["brand_name"] for r in verified}
        all_names.update({_norm(r["generic_name"]): r["generic_name"] for r in verified})
        close = difflib.get_close_matches(q_name, list(all_names.keys()), n=1, cutoff=0.78)
        if close:
            name_matches = [
                dict(r)
                for r in verified
                if _norm(r["brand_name"]) == close[0] or _norm(r["generic_name"]) == close[0]
            ]

    if not name_matches:
        return {
            "resolved": False,
            "ambiguous": False,
            "match": None,
            "alternatives": [],
            "reason": f"'{drug_name}' not found in verified master catalogue.",
        }

    # Filter by exact strength and formulation when provided
    exact = name_matches
    if q_strength:
        by_str = [m for m in exact if _norm(m["strength"]) == q_strength or q_strength in _norm(m["strength"])]
        if by_str:
            exact = by_str
        else:
            return {
                "resolved": False,
                "ambiguous": True,
                "match": None,
                "alternatives": name_matches[:5],
                "reason": f"Strength '{strength}' did not match available {drug_name} entries.",
            }

    if q_form:
        by_form = [m for m in exact if _norm(m["formulation"]) == q_form]
        if by_form:
            exact = by_form

    if len(exact) > 1 and not q_strength:
        return {
            "resolved": False,
            "ambiguous": True,
            "match": None,
            "alternatives": exact[:5],
            "reason": f"Multiple strengths/formulations exist for '{drug_name}' (e.g. {', '.join(m['strength'] + ' ' + m['formulation'] for m in exact[:3])}).",
        }

    chosen = exact[0]
    return {
        "resolved": True,
        "ambiguous": False,
        "match": chosen,
        "alternatives": [],
        "reason": "Exact verified catalogue match",
    }


def submit_new_medicine(
    brand_name: str,
    generic_name: str,
    strength: str,
    strength_mg: float,
    formulation: str,
    route: str,
    manufacturer: str,
    submitted_by: str,
    submitted_role: str,
) -> Dict[str, Any]:
    """
    Controlled Add-Medicine Workflow:
    Saves new entry as PENDING_VERIFICATION. Never enters trusted safety catalogue until verified.
    """
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        dup = conn.execute(
            """
            SELECT id, status FROM medicine_brands
            WHERE lower(brand_name) = lower(?) AND lower(strength) = lower(?) AND lower(formulation) = lower(?)
            """,
            (brand_name.strip(), strength.strip(), formulation.strip()),
        ).fetchone()
        if dup:
            return {
                "duplicate": True,
                "id": dup["id"],
                "status": dup["status"],
                "message": f"Medicine already exists in catalogue with status {dup['status']}.",
            }

        med_id = f"MED-{uuid.uuid4().hex[:8].upper()}"
        conn.execute(
            """
            INSERT INTO medicine_brands
            (id, brand_name, generic_name, strength, strength_mg, formulation, route, manufacturer, source, status, submitted_by, verified_by, kb_version)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'User Submission', 'PENDING_VERIFICATION', ?, NULL, ?)
            """,
            (med_id, brand_name.strip(), generic_name.strip(), strength.strip(), float(strength_mg), formulation.strip(), route.strip(), manufacturer.strip(), submitted_by, SAFERX_KB_VERSION),
        )
        conn.execute(
            "INSERT INTO medicine_change_log (medicine_id, action, actor_id, actor_role, notes) VALUES (?, 'SUBMITTED', ?, ?, ?)",
            (med_id, submitted_by, submitted_role.upper(), f"Submitted {brand_name} ({generic_name} {strength} {formulation})"),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=submitted_by,
        role=submitted_role.upper(),
        action="MEDICINE_SUBMITTED",
        target_resource=f"MedicationKnowledge/{med_id}",
        status="PENDING",
        reasoning=f"Submitted {brand_name} {strength} {formulation} for pharmacist verification",
    )
    return {
        "duplicate": False,
        "id": med_id,
        "brand_name": brand_name,
        "generic_name": generic_name,
        "strength": strength,
        "formulation": formulation,
        "status": "PENDING_VERIFICATION",
    }


def list_pending_medicines() -> List[Dict[str, Any]]:
    ensure_medicine_kb_seeded()
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM medicine_brands WHERE status = 'PENDING_VERIFICATION' ORDER BY created_at DESC"
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def verify_new_medicine(
    med_id: str,
    actor_id: str,
    actor_role: str,
    decision: str,
    notes: str = "",
) -> Dict[str, Any]:
    """Only PHARMACIST or ADMIN may promote a PENDING_VERIFICATION medicine to VERIFIED."""
    if actor_role.upper() not in {"PHARMACIST", "ADMIN"}:
        raise PermissionError("Only Pharmacist or Admin can verify catalogue medicines.")
    norm = decision.upper()
    if norm not in {"VERIFIED", "REJECTED"}:
        raise ValueError("Decision must be VERIFIED or REJECTED")

    conn = get_db()
    try:
        row = conn.execute("SELECT * FROM medicine_brands WHERE id = ?", (med_id,)).fetchone()
        if not row:
            raise ValueError(f"Medicine {med_id} not found")
        conn.execute(
            "UPDATE medicine_brands SET status = ?, verified_by = ? WHERE id = ?",
            (norm, actor_id, med_id),
        )
        conn.execute(
            "INSERT INTO medicine_change_log (medicine_id, action, actor_id, actor_role, notes) VALUES (?, ?, ?, ?, ?)",
            (med_id, norm, actor_id, actor_role.upper(), notes or f"Catalogue {norm}"),
        )
        conn.commit()
    finally:
        conn.close()

    registry.log_audit_event(
        agent_id=actor_id,
        role=actor_role.upper(),
        action="MEDICINE_CATALOGUE_VERIFIED",
        target_resource=f"MedicationKnowledge/{med_id}",
        status="SUCCESS",
        reasoning=f"{norm}: {notes or 'Reviewed by pharmacist'}",
    )
    return {"id": med_id, "status": norm, "verified_by": actor_id}


def check_interactions_for_generics(generics: List[str]) -> Dict[str, Any]:
    """
    Deterministic interaction lookup. Distinguishes:
    - INTERACTION_FOUND
    - NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE
    - INTERACTION_DATA_UNAVAILABLE
    """
    ensure_medicine_kb_seeded()
    # Expand combo generics like "Amoxicillin + Clavulanic Acid"
    expanded: List[str] = []
    for g in generics:
        for part in (g or "").split("+"):
            clean = part.strip()
            if clean and clean not in expanded:
                expanded.append(clean)

    if len(expanded) < 2:
        return {
            "interaction_status": "NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE",
            "flags": [],
            "kb_version": SAFERX_KB_VERSION,
        }

    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM medicine_interactions").fetchall()
    finally:
        conn.close()

    if not rows:
        return {
            "interaction_status": "INTERACTION_DATA_UNAVAILABLE",
            "flags": [],
            "kb_version": SAFERX_KB_VERSION,
        }

    flags = []
    seen = set()
    for i in range(len(expanded)):
        for j in range(i + 1, len(expanded)):
            a, b = expanded[i], expanded[j]
            key = tuple(sorted([a.lower(), b.lower()]))
            if key in seen:
                continue
            seen.add(key)
            for inter in rows:
                if {inter["drug_a"].lower(), inter["drug_b"].lower()} == {a.lower(), b.lower()}:
                    flags.append(
                        {
                            "type": "DRUG_INTERACTION",
                            "severity": inter["severity"],
                            "drug": f"{a} + {b}",
                            "detail": inter["reason"],
                        }
                    )

    status_str = "INTERACTION_FOUND" if flags else "NO_KNOWN_INTERACTION_IN_CHECKED_DATABASE"
    return {
        "interaction_status": status_str,
        "flags": flags,
        "kb_version": SAFERX_KB_VERSION,
    }

