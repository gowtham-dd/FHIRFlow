from tests.conftest import get_token


def test_psid02_low_confidence_and_safety_flags(client):
    doc_tok = get_token(client, "doc001")
    pharm_tok = get_token(client, "pharm001")

    # 1. Low OCR confidence + pediatric contraindication + Warfarin/Aspirin interaction
    res = client.post(
        "/api/prescriptions/digitize",
        headers={"Authorization": f"Bearer {doc_tok}"},
        json={
            "patient_id": "pat001",
            "patient_age": 8,
            "patient_weight_kg": 24.0,
            "current_meds": ["Warfarin"],
            "items": [
                {
                    "drug_name": "Ecosprin",  # brand alias for Aspirin
                    "dose_mg": 500,
                    "frequency_per_day": 2,
                    "duration_days": 5,
                    "confidence": 0.60,
                }
            ],
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["status"] == "NEEDS_PHARMACIST_REVIEW"
    flag_types = {f["type"] for f in data["safety_flags"]}
    assert "LOW_OCR_CONFIDENCE" in flag_types
    assert "PEDIATRIC_CONTRAINDICATION" in flag_types
    assert "UNSAFE_DOSAGE" in flag_types
    assert "DRUG_INTERACTION" in flag_types

    # 2. Clean adult prescription passes automatically
    clean = client.post(
        "/api/prescriptions/digitize",
        headers={"Authorization": f"Bearer {doc_tok}"},
        json={
            "patient_id": "pat001",
            "patient_age": 35,
            "patient_weight_kg": 70.0,
            "current_meds": [],
            "items": [
                {
                    "drug_name": "Dolo",  # alias for Paracetamol
                    "dose_mg": 500,
                    "frequency_per_day": 3,
                    "duration_days": 3,
                    "confidence": 0.96,
                }
            ],
        },
    )
    assert clean.status_code == 200
    assert clean.json()["status"] == "APPROVED"
    assert clean.json()["items"][0]["matched_generic"] == "Paracetamol"

    # 3. Pharmacist reviews and rejects the unsafe prescription
    rx_id = data["id"]
    ver = client.post(
        f"/api/pharmacist/prescriptions/{rx_id}/verify",
        headers={"Authorization": f"Bearer {pharm_tok}"},
        json={"decision": "REJECTED", "notes": "Unsafe pediatric Aspirin + Warfarin"},
    )
    assert ver.status_code == 200
    assert ver.json()["status"] == "REJECTED"

