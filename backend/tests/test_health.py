"""Tests for the GET /health endpoint."""

from fastapi.testclient import TestClient

from app.api import health as health_module
from app.main import app


def test_health_returns_ok_when_db_connected(monkeypatch) -> None:
    """GET /health returns 200 with status 'ok' when Postgres is reachable."""

    async def fake_check_database() -> str:
        return "connected"

    monkeypatch.setattr(health_module, "_check_database", fake_check_database)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "fax-backend",
        "database": "connected",
    }


def test_health_returns_ok_when_db_unavailable(monkeypatch) -> None:
    """GET /health still returns 200 with status 'ok' if Postgres is offline."""

    def failing_engine():
        raise RuntimeError("db offline")

    monkeypatch.setattr(health_module, "get_engine", failing_engine)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "fax-backend",
        "database": "unavailable",
    }
