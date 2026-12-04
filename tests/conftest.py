import os
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_fhirflow.db")
    monkeypatch.setenv("FHIRFLOW_DB_PATH", db_file)

    import config
    monkeypatch.setattr(config, "DB_PATH", db_file)

    import database
    monkeypatch.setattr(database, "DB_PATH", db_file)

    import registry
    monkeypatch.setattr(registry, "DB_PATH", db_file)

    import events
    monkeypatch.setattr(events, "DB_PATH", db_file)

    from services import consent_service
    monkeypatch.setattr(consent_service, "REPORT_FILE_DIR", tmp_path / "reports")

    database.init_db()
    registry.init_audit_store()
    events.init_event_store()

    import auth
    from services import opd_service, patient_registry
    from routers.connector_router import ensure_dev_connector_key

    auth.ensure_users_seeded()
    patient_registry.seed_demo_patients()
    opd_service.ensure_opd_doctors_seeded()
    ensure_dev_connector_key()

    from fastapi import FastAPI
    from routers.auth_router import router as auth_router
    from routers.records_router import router as records_router
    from routers.rx_router import router as rx_router
    from routers.opd_router import router as opd_router
    from routers.clinical_router import router as clinical_router
    from routers.connector_router import router as connector_router

    test_app = FastAPI()
    for r in (auth_router, records_router, rx_router, opd_router, clinical_router, connector_router):
        test_app.include_router(r)

    with TestClient(test_app) as tc:
        yield tc


def get_token(client: TestClient, user_id: str) -> str:
    res = client.post("/api/auth/login", json={"user_id": user_id, "password": "demo"})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def auth_headers(client: TestClient, user_id: str) -> dict:
    return {"Authorization": f"Bearer {get_token(client, user_id)}"}
