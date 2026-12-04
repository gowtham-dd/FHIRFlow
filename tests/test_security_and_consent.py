from tests.conftest import auth_headers


def test_unauthenticated_and_role_denial(client):
    assert client.get("/api/consents").status_code == 401
    assert client.get("/api/pharmacist/queue").status_code == 401
    assert client.get("/api/opd/queue").status_code == 401

    pat = auth_headers(client, "pat001")
    assert client.get("/api/pharmacist/queue", headers=pat).status_code == 403
    assert client.get("/api/opd/queue", headers=pat).status_code == 403  # patients never see other patients
    assert client.get("/api/records/audit", headers=auth_headers(client, "doc001")).status_code == 403
    # patient cannot read another patient's registry profile or ABHA links
    assert client.get("/api/registry/patients/pat002", headers=pat).status_code == 403
    assert client.get("/api/patients/mpi/ABHA-1002", headers=pat).status_code == 403


def test_consent_request_approve_search_file_revoke_and_audit(client):
    pat = auth_headers(client, "pat001")
    lab = auth_headers(client, "lab001")
    doc = auth_headers(client, "doc005")

    # Lab uploads the original PDF-like file for a registered patient; it is stored
    up = client.post(
        "/api/reports/upload-file", headers=lab,
        data={"patient_id": "pat001", "report_type": "LAB", "title": "Troponin Panel",
              "notes": "Troponin I elevated at 0.42 ng/mL"},
        files={"file": ("troponin.txt", b"Troponin I elevated at 0.42 ng/mL", "text/plain")},
    )
    assert up.status_code == 200, up.text
    report_id = up.json()["id"]
    assert up.json()["has_file"] is True

    # Unknown patients are rejected
    bad = client.post("/api/reports/upload", headers=lab,
                      json={"patient_id": "nobody", "title": "x", "raw_text": "y"})
    assert bad.status_code == 400

    # Clinicians must name the patient; without consent they see nothing
    assert client.get("/api/reports/search?q=Troponin", headers=doc).status_code == 400
    s0 = client.get("/api/reports/search?q=Troponin&patient_id=pat001", headers=doc)
    assert s0.json()["count"] == 0
    assert client.get(f"/api/reports/{report_id}", headers=doc).status_code == 403

    # Doctor requests access -> patient sees it -> approves only this report for 12h
    req = client.post("/api/consent-requests", headers=doc, json={"patient_id": "pat001", "purpose": "Chest pain review"})
    assert req.status_code == 200, req.text
    pending = client.get("/api/consent-requests?status=PENDING", headers=pat).json()["requests"]
    assert [r["id"] for r in pending] == [req.json()["id"]]
    dec = client.post(f"/api/consent-requests/{req.json()['id']}/decide", headers=pat,
                      json={"decision": "APPROVE", "report_ids": [report_id], "duration_hours": 12})
    assert dec.status_code == 200, dec.text
    consent_id = dec.json()["consent"]["id"]

    s1 = client.get("/api/reports/search?q=Troponin&patient_id=pat001", headers=doc)
    assert s1.json()["count"] == 1
    f = client.get(f"/api/reports/{report_id}/file", headers=doc)
    assert f.status_code == 200 and b"Troponin" in f.content

    bundle = client.get("/api/fhir/Patient/pat001/$everything", headers=doc).json()
    kinds = {e["resource"]["resourceType"] for e in bundle["entry"]}
    assert {"Patient", "DiagnosticReport", "Consent"} <= kinds

    # Revoke -> immediate loss of access
    assert client.post(f"/api/consents/{consent_id}/revoke", headers=pat).json()["status"] == "REVOKED"
    assert client.get(f"/api/reports/{report_id}", headers=doc).status_code == 403

    # Patient audit: own events only, both SUCCESS and DENIED, and search does not spam DENIED rows
    events = client.get("/api/records/audit", headers=pat).json()["audit_events"]
    assert all(e["patient_id"] == "pat001" for e in events)
    statuses = {e["status"] for e in events}
    assert "SUCCESS" in statuses and "DENIED" in statuses
    denied = [e for e in events if e["status"] == "DENIED"]
    assert len(denied) == 2  # the two direct report opens, not one per searched row


def test_consent_validation_and_emergency_access(client):
    pat = auth_headers(client, "pat001")
    # unknown grantee / role mismatch / foreign report are refused
    assert client.post("/api/consents", headers=pat, json={"grantee_id": "ghost"}).status_code == 400
    assert client.post("/api/consents", headers=pat, json={"grantee_id": "pharm001", "grantee_role": "DOCTOR"}).status_code == 400

    doc = auth_headers(client, "doc003")
    short = client.post("/api/consents/emergency", headers=doc, json={"patient_id": "pat002", "reason": "urgent"})
    assert short.status_code == 400
    ok = client.post("/api/consents/emergency", headers=doc,
                     json={"patient_id": "pat002", "reason": "Unconscious in ER, need anticoagulation history"})
    assert ok.status_code == 200 and ok.json()["consent_type"] == "EMERGENCY"

    admin = auth_headers(client, "admin001")
    review = client.get("/api/consents/emergency", headers=admin).json()["emergency_access"]
    assert review and review[0]["id"] == ok.json()["id"]
    assert client.post(f"/api/consents/emergency/{ok.json()['id']}/review", headers=admin,
                       json={"outcome": "JUSTIFIED"}).status_code == 200


def test_audit_chain_is_tamper_evident(client):
    import sqlite3
    import config
    import registry

    client.post("/api/consents", headers=auth_headers(client, "pat001"), json={"grantee_id": "doc001"})
    assert registry.verify_audit_chain()["valid"] is True
    conn = sqlite3.connect(config.DB_PATH)
    try:
        conn.execute("UPDATE fhir_audit_events SET status = 'X'")
        raised = False
    except sqlite3.DatabaseError:
        raised = True
    finally:
        conn.close()
    assert raised, "audit rows must be append-only"
