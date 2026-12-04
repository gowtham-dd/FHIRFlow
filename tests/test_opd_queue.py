from tests.conftest import auth_headers


def _issue(client, headers, **body):
    return client.post("/api/opd/tokens", headers=headers, json=body)


def test_daily_queue_priority_privacy_and_transitions(client):
    recep = auth_headers(client, "recep001")

    assert client.post("/api/opd/predict-wait", json={"booked_ahead": 3, "walkin_ahead": 4}).json()["predicted_wait_mins"] >= 2
    assert _issue(client, recep, patient_id="nobody", doctor_id="doc001").status_code == 404
    assert _issue(client, recep, patient_id="pat001", doctor_id="doc001", visit_type="BOOKED").status_code == 400  # slot needed

    w1 = _issue(client, recep, patient_id="pat002", doctor_id="doc001")
    assert w1.status_code == 200, w1.text
    assert w1.json()["patient_name"] == "Mary Smith"  # name comes from the registry
    assert _issue(client, recep, patient_id="pat002", doctor_id="doc001").status_code == 400  # duplicate today

    # Booked patient with an earlier slot is served before the earlier walk-in
    from config import local_now
    from datetime import timedelta
    slot = (local_now() - timedelta(minutes=5)).strftime("%H:%M")
    b1 = _issue(client, recep, patient_id="pat001", doctor_id="doc001", visit_type="BOOKED", scheduled_time=slot)
    assert b1.status_code == 200, b1.text

    pat1 = auth_headers(client, "pat001")
    mine = client.get("/api/opd/my-tokens", headers=pat1).json()["tokens"]
    assert mine[0]["people_ahead"] == 0
    pat2 = client.get("/api/opd/my-tokens", headers=auth_headers(client, "pat002")).json()["tokens"]
    assert pat2[0]["people_ahead"] == 1

    # Strict transitions; doctors only touch their own queue
    tid = b1.json()["id"]
    assert client.post(f"/api/opd/tokens/{tid}/status", headers=recep, json={"status": "COMPLETED"}).status_code == 400
    other_doc = auth_headers(client, "doc005")
    assert client.post(f"/api/opd/tokens/{tid}/status", headers=other_doc, json={"status": "CALLED"}).status_code == 403
    doc = auth_headers(client, "doc001")
    started = client.post(f"/api/opd/tokens/{tid}/status", headers=doc, json={"status": "IN_CONSULTATION"})
    assert started.status_code == 200 and started.json()["encounter_id"]
    done = client.post(f"/api/opd/tokens/{tid}/status", headers=doc, json={"status": "COMPLETED"})
    assert done.json()["status"] == "COMPLETED"

    # Real (not predicted) wait was recorded for learning
    import config, sqlite3
    conn = sqlite3.connect(config.DB_PATH)
    row = conn.execute("SELECT source_mode, actual_wait_mins FROM opd_etl_records WHERE source_mode = 'LIVE_OPD'").fetchone()
    conn.close()
    assert row is not None and row[1] < 5


def test_late_doctor_rebalance_needs_staff_approval(client):
    recep = auth_headers(client, "recep001")
    for pid in ("pat002", "pat003", "pat004", "pat005"):
        assert _issue(client, recep, patient_id=pid, doctor_id="doc001").status_code == 200

    delay = client.post("/api/opd/doctors/doc001/delay", headers=recep, json={"delay_mins": 25})
    prop = delay.json()["proposal"]
    assert prop and prop["to_doctor"] == "doc005" and prop["tokens"]
    # Nothing has moved yet
    q = client.get("/api/opd/doctor-queue?doctor_id=doc001", headers=recep).json()["tokens"]
    assert len([t for t in q if t["status"] == "WAITING"]) == 4

    ok = client.post(f"/api/opd/rebalance-proposals/{prop['id']}/approve", headers=recep)
    assert ok.status_code == 200 and ok.json()["moved_count"] == len(prop["tokens"])
    assert client.post(f"/api/opd/rebalance-proposals/{prop['id']}/approve", headers=recep).status_code == 400
    moved = client.get("/api/opd/doctor-queue?doctor_id=doc005", headers=recep).json()["tokens"]
    assert len(moved) == len(prop["tokens"])


def test_visit_links_queue_consent_and_prescription(client):
    recep = auth_headers(client, "recep001")
    doc = auth_headers(client, "doc005")
    pat = auth_headers(client, "pat004")

    tok = _issue(client, recep, patient_id="pat004", doctor_id="doc005").json()
    started = client.post(f"/api/opd/tokens/{tok['id']}/status", headers=doc, json={"status": "IN_CONSULTATION"}).json()
    enc_id = started["encounter_id"]

    client.post("/api/reports/upload", headers=auth_headers(client, "lab001"),
                json={"patient_id": "pat004", "title": "Lipid Panel", "raw_text": "LDL 160 mg/dL"})
    view = client.get(f"/api/encounters/{enc_id}", headers=doc).json()
    assert view["patient"]["name"] == "Aarav Sharma" and view["reports"] == []

    req = client.post("/api/consent-requests", headers=doc,
                      json={"patient_id": "pat004", "purpose": "OPD visit", "encounter_id": enc_id}).json()
    client.post(f"/api/consent-requests/{req['id']}/decide", headers=pat, json={"decision": "APPROVE"})
    rx = client.post("/api/prescriptions/digitize", headers=doc,
                     json={"patient_id": "pat004", "encounter_id": enc_id, "items": [{"drug_name": "Dolo", "strength": "650 mg"}]})
    assert rx.status_code == 200, rx.text

    view = client.get(f"/api/encounters/{enc_id}", headers=doc).json()
    assert len(view["reports"]) == 1
    assert [p["id"] for p in view["prescriptions"]] == [rx.json()["id"]]
    assert client.get(f"/api/encounters/{enc_id}", headers=auth_headers(client, "doc001")).status_code == 403

    overview = client.get("/api/me/overview", headers=pat).json()
    assert overview["tokens"][0]["status"] == "IN_CONSULTATION"
    assert overview["prescriptions"][0]["id"] == rx.json()["id"]


def test_hms_connector_and_module_switch(client):
    key = {"X-Connector-Key": "dev-hosp-a-connector-key"}
    assert client.get("/api/connector/v1/queue", headers={"X-Connector-Key": "wrong"}).status_code == 401

    up = client.post("/api/connector/v1/patients", headers=key,
                     json=[{"hms_patient_id": "778", "first_name": "Lakshmi", "last_name": "Rao", "phone": "+91-9000000778",
                            "date_of_birth": "1970-01-01", "allergies": ["Sulfa"]}])
    assert up.json()["upserted"][0]["fhirflow_patient_id"] == "hosp_a-778"
    chk = client.post("/api/connector/v1/checkins", headers=key, json={"hms_patient_id": "778", "doctor_id": "doc003"})
    assert chk.status_code == 200, chk.text

    csv_body = ("doctor_id,department,visit_type,arrival_time,service_start,service_end\n"
                "doc003,General Medicine,WALK_IN,2026-12-01T09:00:00+05:30,2026-12-01T09:20:00+05:30,2026-12-01T09:31:00+05:30\n"
                "doc003,General Medicine,WALK_IN,2026-12-01T10:00:00+05:30,2026-12-01T09:20:00+05:30,2026-12-01T09:31:00+05:30\n")
    res = client.post("/api/connector/v1/visits/csv", headers=key, files={"file": ("visits.csv", csv_body, "text/csv")})
    assert res.json()["accepted"] == 1 and len(res.json()["rejected"]) == 1

    admin = auth_headers(client, "admin001")
    assert client.put("/api/admin/modules/OPD", headers=admin, json={"enabled": False}).status_code == 200
    assert client.get("/api/opd/queue", headers=auth_headers(client, "recep001")).status_code == 403
    assert client.get("/api/connector/v1/queue", headers=key).status_code == 403
    client.put("/api/admin/modules/OPD", headers=admin, json={"enabled": True})
    assert client.get("/api/opd/queue", headers=auth_headers(client, "recep001")).status_code == 200
