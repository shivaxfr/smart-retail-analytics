# tests/test_health.py
# ─────────────────────────────────────────────────────────────────
# Unit tests for the liveness/readiness probes.
#
# There are two implementations:
#   app/main.py            → the /health route the app actually serves
#   app/routers/health.py  → a router-based probe (not registered on the
#                            app today, so it is mounted here explicitly)
# ─────────────────────────────────────────────────────────────────

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.main as main_module
from app.database import get_db
from app.routers import health as health_router


class BrokenSession:
    """Session whose queries always fail, to drive the degraded branch."""

    def execute(self, *args, **kwargs):
        raise RuntimeError("database is locked")

    def close(self):
        pass


class TestAppHealthEndpoint:

    def test_reports_ok_when_database_is_reachable(self, client):
        resp = client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["service_status"] == "ok"
        assert body["database_status"] == "connected"
        assert body["last_updated"].endswith("+00:00")

    def test_reports_degraded_when_database_fails(self, client, monkeypatch):
        monkeypatch.setattr(main_module, "_get_db", BrokenSession)

        resp = client.get("/health")

        assert resp.status_code == 503
        body = resp.json()
        assert body["service_status"] == "degraded"
        assert "database is locked" in body["database_status"]

    def test_root_endpoint_reports_service_metadata(self, client):
        assert client.get("/").json() == {
            "service": "Store Intelligence API",
            "version": "1.0.0",
            "status": "running",
        }

    def test_unhandled_errors_become_500_json(self):
        response = asyncio.run(
            main_module.unhandled(request=None, exc=RuntimeError("kaboom"))
        )

        assert response.status_code == 500
        assert json.loads(response.body) == {
            "error": "Internal server error",
            "detail": "kaboom",
        }


class TestHealthRouter:
    """Covers app/routers/health.py, which is not mounted on the main app."""

    @pytest.fixture()
    def router_client(self, client):
        probe_app = FastAPI()
        probe_app.include_router(health_router.router)
        probe_app.dependency_overrides[get_db] = (
            main_module.app.dependency_overrides[get_db]
        )
        return TestClient(probe_app)

    def test_ok_when_database_is_reachable(self, router_client):
        resp = router_client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["db"] == "connected"
        assert body["timestamp"].endswith("+00:00")

    def test_degraded_when_database_fails(self):
        response = health_router.health_check(db=BrokenSession())

        assert response.status_code == 503
        body = json.loads(response.body)
        assert body["status"] == "degraded"
        assert "database is locked" in body["db"]
