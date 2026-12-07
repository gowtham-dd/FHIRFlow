from tests.conftest import auth_headers


def test_wait_model_is_used_and_monotonic(client):
    from services import opd_service, wait_model

    assert wait_model.card() is not None, "models/wait_model.joblib should be committed with the app"
    waits = [opd_service.predict_wait_minutes(n, 0, 9.0, 0, hour_of_day=11, doctor_busy=n > 0) for n in (0, 2, 5, 12, 30)]
    assert waits == sorted(waits) and waits[0] <= 2 and waits[-1] > 150  # grows with queue, incl. beyond training range
    # delay and time left for the current patient are respected
    assert opd_service.predict_wait_minutes(0, 0, 9.0, 20, doctor_busy=True, current_remaining_mins=6) >= 26
    card = client.get("/api/opd/model-card", headers=auth_headers(client, "recep001")).json()
    assert card["model"] in {"Ridge", "RandomForest", "HistGradientBoosting"} and "test_metrics" in card


def test_wait_model_falls_back_to_formula(client, monkeypatch, tmp_path):
    from services import opd_service, wait_model

    monkeypatch.setattr(wait_model, "MODEL_PATH", tmp_path / "missing.joblib")
    wait_model.reload()
    try:
        assert opd_service.wait_model_source() == "baseline_formula"
        assert opd_service.predict_wait_minutes(3, 0, 10.0, 0) == opd_service.baseline_wait_minutes(3, 0, 10.0, 0)
    finally:
        monkeypatch.undo()
        wait_model.reload()


def test_fuzzy_drug_name_needs_prescriber_confirmation(client):
    doc = auth_headers(client, "doc001")
    rx = client.post("/api/prescriptions/digitize", headers=doc, json={
        "patient_id": "pat003", "items": [{"drug_name": "Augmenten 625 Duo", "strength": "625 mg"}]}).json()
    assert rx["status"] == "PRESCRIBER_CONFIRMATION_REQUIRED"
    assert "FUZZY_NAME_MATCH" in {f["type"] for f in rx["safety_flags"]}
    conf = client.post(f"/api/prescriptions/{rx['id']}/review", headers=doc, json={"decision": "CONFIRMED"}).json()
    assert "FUZZY_NAME_MATCH" not in {f["type"] for f in conf["safety_flags"]}


def test_scanner_output_is_validated():
    from services.rx_safety import parse_extraction

    raw = ('Sure! {"items": [{"drug_name": "Dolo", "strength": "650 mg", "confidence": {"drug_name": 1.7, "frequency": "x"}},'
           ' {"drug_name": ""}, "junk"]}')
    items = parse_extraction(raw)
    assert len(items) == 1
    c = items[0]["confidence"]
    assert c["drug_name"] == 1.0 and c["frequency"] == 0.0 and c["duration"] == 0.0  # missing/invalid => must confirm
    assert parse_extraction("not json") == []


def test_scanner_unavailable_returns_503_not_a_fake_drug(client, monkeypatch):
    from services import rx_safety

    monkeypatch.setattr(rx_safety, "get_api_key", lambda: "")
    res = client.post("/api/prescriptions/upload", headers=auth_headers(client, "doc001"),
                      data={"patient_id": "pat003"}, files={"file": ("rx.jpg", b"\xff\xd8fake", "image/jpeg")})
    assert res.status_code == 503 and "GEMINI_API_KEY" in res.json()["detail"]


def test_corrections_become_scanner_accuracy(client):
    from services import rx_safety

    pharm = auth_headers(client, "pharm001")
    conf = {"drug_name": 0.97, "strength": 0.95, "dose": 0.95, "route": 0.96, "frequency": 0.95, "duration": 0.93}
    rx = rx_safety.run_saferx_pipeline(
        patient_id="pat003", prescriber_id="doc001", image_path="scan.jpg",
        raw_items=[{"drug_name": "Dolo", "strength": "650 mg", "dose": "1 tablet", "route": "oral",
                    "frequency_per_day": 2, "duration_days": 5, "confidence": conf}])
    fixed = [{**rx["items"][0], "frequency_per_day": 3}]
    assert client.post(f"/api/prescriptions/{rx['id']}/amend", headers=pharm, json={"corrected_items": fixed}).status_code == 200
    m = client.get("/api/saferx/scanner-metrics", headers=pharm).json()
    assert m["has_data"] and m["per_field"]["frequency"]["accuracy_pct"] == 0.0
    assert m["per_field"]["drug_name"]["accuracy_pct"] == 100.0
    assert m["per_field"]["frequency"]["error_rate_when_confident_pct"] == 100.0  # confident and wrong -> gate missed it
