from tests.conftest import get_token


def test_psid01_opd_tokens_prediction_and_rebalance(client):
    recep_tok = get_token(client, "recep001")

    # 1. Wait-time prediction endpoint
    pred = client.post(
        "/api/opd/predict-wait",
        json={"booked_ahead": 3, "walkin_ahead": 4, "avg_consult_mins": 10.0, "doctor_delay_mins": 5},
    )
    assert pred.status_code == 200
    assert pred.json()["predicted_wait_mins"] >= 2

    # 2. Issue booked + walk-in tokens for doc001 (Cardiology)
    t1 = client.post(
        "/api/opd/tokens",
        headers={"Authorization": f"Bearer {recep_tok}"},
        json={
            "patient_id": "pat001",
            "patient_name": "Aarav Sharma",
            "doctor_id": "doc001",
            "department": "Cardiology",
            "visit_type": "BOOKED",
        },
    )
    assert t1.status_code == 200, t1.text

    t2 = client.post(
        "/api/opd/tokens",
        headers={"Authorization": f"Bearer {recep_tok}"},
        json={
            "patient_id": "pat001",
            "patient_name": "Walk-in Patient",
            "doctor_id": "doc001",
            "department": "Cardiology",
            "visit_type": "WALK_IN",
        },
    )
    assert t2.status_code == 200, t2.text
    assert t2.json()["predicted_wait_mins"] > t1.json()["predicted_wait_mins"]

    # 3. Report doc001 delayed by 25 mins -> auto-rebalances walk-in token to doc005
    reb = client.post(
        "/api/opd/doctors/doc001/delay",
        headers={"Authorization": f"Bearer {recep_tok}"},
        json={"delay_mins": 25},
    )
    assert reb.status_code == 200, reb.text
    assert reb.json()["rebalanced_count"] >= 1
    assert reb.json()["reassigned_tokens"][0]["to_doctor"] == "doc005"

    # 4. Update token status
    tok_id = t1.json()["id"]
    upd = client.post(
        f"/api/opd/tokens/{tok_id}/status",
        headers={"Authorization": f"Bearer {recep_tok}"},
        json={"status": "CALLED"},
    )
    assert upd.status_code == 200
    assert upd.json()["status"] == "CALLED"

