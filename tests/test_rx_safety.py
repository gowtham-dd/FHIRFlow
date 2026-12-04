from tests.conftest import auth_headers

CONF = lambda f: {"drug_name": 0.97, "strength": 0.95, "dose": 0.95, "route": 0.96, "frequency": f, "duration": 0.93}


def _digitize(client, headers, **body):
    res = client.post("/api/prescriptions/digitize", headers=headers, json=body)
    assert res.status_code == 200, res.text
    return res.json()


def test_patient_context_comes_from_registry(client):
    doc = auth_headers(client, "doc001")
    # pat001 has a Penicillin allergy in the registry: Augmentin (amoxicillin) must be caught
    rx = _digitize(client, doc, patient_id="pat001",
                   items=[{"drug_name": "Augmentin 625 Duo", "strength": "625 mg", "frequency_per_day": 2}])
    assert "ALLERGY_CONFLICT" in {f["type"] for f in rx["safety_flags"]}
    # pat002 takes Warfarin (registry): Brufen must raise the interaction without retyping meds
    rx2 = _digitize(client, doc, patient_id="pat002", items=[{"drug_name": "Brufen", "strength": "400 mg"}])
    assert "DRUG_INTERACTION" in {f["type"] for f in rx2["safety_flags"]}
    # pat006 is 8 years old with no recorded weight: weight + pediatric checks fire
    rx3 = _digitize(client, doc, patient_id="pat006", items=[{"drug_name": "Ecosprin", "strength": "150 mg", "frequency_per_day": 1}])
    types = {f["type"] for f in rx3["safety_flags"]}
    assert {"MISSING_PATIENT_WEIGHT", "PEDIATRIC_CONTRAINDICATION"} <= types


def test_strict_workflow_confirm_verify_dispense(client):
    doc = auth_headers(client, "doc001")
    other_doc = auth_headers(client, "doc005")
    pharm = auth_headers(client, "pharm001")

    rx = _digitize(client, doc, patient_id="pat002",
                   items=[{"drug_name": "Ecosprin", "strength": "150 mg", "frequency_per_day": 1, "confidence": CONF(0.67)}])
    assert rx["status"] == "PRESCRIBER_CONFIRMATION_REQUIRED"
    rid = rx["id"]

    # Only the prescribing doctor can confirm
    assert client.post(f"/api/prescriptions/{rid}/review", headers=pharm, json={"decision": "CONFIRMED"}).status_code == 403
    assert client.post(f"/api/prescriptions/{rid}/review", headers=other_doc, json={"decision": "CONFIRMED"}).status_code == 403
    conf = client.post(f"/api/prescriptions/{rid}/review", headers=doc, json={"decision": "CONFIRMED"})
    assert conf.json()["status"] == "NEEDS_PHARMACIST_REVIEW"  # Warfarin + Aspirin still flagged

    # HIGH flags need an override justification
    assert client.post(f"/api/prescriptions/{rid}/review", headers=pharm, json={"decision": "VERIFIED"}).status_code == 400
    ver = client.post(f"/api/prescriptions/{rid}/review", headers=pharm,
                      json={"decision": "VERIFIED", "notes": "Cardiology advised; INR monitored weekly"})
    assert ver.json()["status"] == "PHARMACIST_VERIFIED"
    disp = client.post(f"/api/prescriptions/{rid}/review", headers=pharm, json={"decision": "DISPENSED"})
    assert disp.json()["status"] == "DISPENSED"
    # Terminal: no further changes
    assert client.post(f"/api/prescriptions/{rid}/review", headers=pharm, json={"decision": "REJECTED", "notes": "x"}).status_code == 400

    # Patient sees their own prescription, other patients cannot
    assert any(p["id"] == rid for p in client.get("/api/me/prescriptions", headers=auth_headers(client, "pat002")).json()["prescriptions"])
    assert client.get(f"/api/prescriptions/{rid}", headers=auth_headers(client, "pat001")).status_code == 403


def test_amend_reruns_safety_and_rejected_cannot_be_revived(client):
    doc = auth_headers(client, "doc001")
    pharm = auth_headers(client, "pharm001")
    rx = _digitize(client, doc, patient_id="pat001", items=[{"drug_name": "Dolo", "strength": "650 mg", "frequency_per_day": 2}])
    assert rx["status"] == "REVIEW_READY"

    # Pharmacist "corrects" to Augmentin: safety re-runs (allergy) and prescriber must confirm
    am = client.post(f"/api/prescriptions/{rx['id']}/amend", headers=pharm,
                     json={"corrected_items": [{"drug_name": "Augmentin 625 Duo", "strength": "625 mg", "frequency_per_day": 2}]})
    assert am.status_code == 200, am.text
    assert am.json()["status"] == "PRESCRIBER_CONFIRMATION_REQUIRED"
    assert "ALLERGY_CONFLICT" in {f["type"] for f in am.json()["safety_flags"]}
    # Old trick: corrected_items on /review is refused
    assert client.post(f"/api/prescriptions/{rx['id']}/review", headers=pharm,
                       json={"decision": "VERIFIED", "corrected_items": [{"drug_name": "Dolo"}]}).status_code == 400

    rej = client.post(f"/api/prescriptions/{rx['id']}/review", headers=doc, json={"decision": "REJECTED", "notes": "Allergy"})
    assert rej.json()["status"] == "REJECTED"
    assert client.post(f"/api/prescriptions/{rx['id']}/review", headers=pharm,
                       json={"decision": "VERIFIED", "notes": "override please"}).status_code == 400


def test_pharmacist_entry_needs_a_real_prescriber(client):
    pharm = auth_headers(client, "pharm001")
    body = {"patient_id": "pat003", "items": [{"drug_name": "Dolo", "strength": "650 mg"}]}
    assert client.post("/api/prescriptions/digitize", headers=pharm, json=body).status_code == 400
    assert client.post("/api/prescriptions/digitize", headers=pharm, json={**body, "prescriber_id": "doc002"}).status_code == 400  # other hospital
    ok = client.post("/api/prescriptions/digitize", headers=pharm, json={**body, "prescriber_id": "doc003"})
    assert ok.status_code == 200 and ok.json()["doctor_id"] == "doc003"
    # patients cannot create prescriptions
    assert client.post("/api/prescriptions/digitize", headers=auth_headers(client, "pat003"), json=body).status_code == 403


def test_unrecorded_allergies_are_unknown_not_none(client):
    recep = auth_headers(client, "recep001")
    p = client.post("/api/registry/patients", headers=recep, json={"first_name": "New", "last_name": "Walkin", "date_of_birth": "1990-01-01"})
    assert p.status_code == 200 and p.json()["allergies_recorded"] is False
    doc = auth_headers(client, "doc001")
    rx = _digitize(client, doc, patient_id=p.json()["id"], items=[{"drug_name": "Dolo", "strength": "650 mg"}])
    assert "ALLERGY_STATUS_UNKNOWN" in {f["type"] for f in rx["safety_flags"]}
    assert rx["status"] == "NEEDS_PHARMACIST_REVIEW"
    # Doctor records "None" -> known, no flag next time
    client.patch(f"/api/registry/patients/{p.json()['id']}/clinical", headers=doc, json={"allergies": ["None"]})
    rx2 = _digitize(client, doc, patient_id=p.json()["id"], items=[{"drug_name": "Dolo", "strength": "650 mg"}])
    assert "ALLERGY_STATUS_UNKNOWN" not in {f["type"] for f in rx2["safety_flags"]}
