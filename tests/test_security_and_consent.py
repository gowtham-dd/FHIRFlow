from tests.conftest import get_token


def test_unauthenticated_and_role_denial(client):
    # Unauthenticated requests must be rejected
    assert client.get("/api/consents").status_code == 401
    assert client.get("/api/pharmacist/queue").status_code == 401
    assert client.get("/api/opd/queue").status_code == 401

    # Patient cannot access pharmacist queue
    pat_tok = get_token(client, "pat001")
    res = client.get("/api/pharmacist/queue", headers={"Authorization": f"Bearer {pat_tok}"})
    assert res.status_code == 403


def test_psid03_consent_search_revoke_and_audit(client):
    pat_tok = get_token(client, "pat001")
    doc1_tok = get_token(client, "doc001")
    doc2_tok = get_token(client, "doc002")

    # 1. Patient uploads a report (auto-summarized & FTS5 indexed)
    up = client.post(
        "/api/reports/upload",
        headers={"Authorization": f"Bearer {pat_tok}"},
        json={
            "patient_id": "pat001",
            "report_type": "LAB",
            "title": "Cardiac Troponin & HbA1c Panel",
            "raw_text": "Troponin I elevated at 0.42 ng/mL. HbA1c 8.4% indicating poor glycemic control.",
        },
    )
    assert up.status_code == 200, up.text
    report_id = up.json()["id"]
    assert up.json()["ai_summary"]

    # 2. Unconsented doctor cannot search or view the report
    s_unauth = client.get(
        "/api/reports/search?q=Troponin",
        headers={"Authorization": f"Bearer {doc2_tok}"},
    )
    assert s_unauth.status_code == 200
    assert s_unauth.json()["count"] == 0

    d_unauth = client.get(
        f"/api/reports/{report_id}",
        headers={"Authorization": f"Bearer {doc2_tok}"},
    )
    assert d_unauth.status_code == 403

    # 3. Patient grants time-limited consent to doc001 for this specific report
    grant = client.post(
        "/api/consents",
        headers={"Authorization": f"Bearer {pat_tok}"},
        json={
            "grantee_id": "doc001",
            "grantee_role": "DOCTOR",
            "report_ids": [report_id],
            "duration_hours": 12,
        },
    )
    assert grant.status_code == 200, grant.text
    consent_id = grant.json()["id"]

    # 4. Consented doc001 can search by summary & export FHIR bundle
    s_ok = client.get(
        "/api/reports/search?q=Troponin",
        headers={"Authorization": f"Bearer {doc1_tok}"},
    )
    assert s_ok.status_code == 200
    assert s_ok.json()["count"] == 1
    assert s_ok.json()["reports"][0]["id"] == report_id

    fhir = client.get(
        "/api/fhir/Patient/pat001/$everything",
        headers={"Authorization": f"Bearer {doc1_tok}"},
    )
    assert fhir.status_code == 200
    assert fhir.json()["resourceType"] == "Bundle"
    assert fhir.json()["total"] == 1

    # 5. Patient revokes consent -> doc001 immediately loses access
    rev = client.post(
        f"/api/consents/{consent_id}/revoke",
        headers={"Authorization": f"Bearer {pat_tok}"},
    )
    assert rev.status_code == 200
    assert rev.json()["status"] == "REVOKED"

    after_rev = client.get(
        f"/api/reports/{report_id}",
        headers={"Authorization": f"Bearer {doc1_tok}"},
    )
    assert after_rev.status_code == 403

    # 6. Audit trail contains both SUCCESS and DENIED events
    audit = client.get(
        "/api/records/audit?limit=20",
        headers={"Authorization": f"Bearer {pat_tok}"},
    )
    assert audit.status_code == 200
    statuses = {e["status"] for e in audit.json()["audit_events"]}
    assert "SUCCESS" in statuses
    assert "DENIED" in statuses

