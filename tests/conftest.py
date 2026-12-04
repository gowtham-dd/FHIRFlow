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

    database.init_db()
    registry.init_audit_store()
    events.init_event_store()

    from fastapi import FastAPI
    from routers.auth_router import router as auth_router
    from routers.records_router import router as records_router
    from routers.rx_router import router as rx_router
    from routers.opd_router import router as opd_router

    test_app = FastAPI()
    test_app.include_router(auth_router)
    test_app.include_router(records_router)
    test_app.include_router(rx_router)
    test_app.include_router(opd_router)

    with TestClient(test_app) as tc:
        yield tc


def get_token(client: TestClient, user_id: str) -> str:
    res = client.post("/api/auth/login", json={"user_id": user_id, "password": "demo"})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]

