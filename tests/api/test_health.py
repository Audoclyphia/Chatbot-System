"""
Test 46: GET /health/ → 200
"""
import os
import pytest
from fastapi.testclient import TestClient

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"


@pytest.fixture(scope="module")
def health_client():
    """A TestClient wired to only the health router — no lifespan complexity."""
    from fastapi import FastAPI
    from app.api.routes.health import router

    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


# ── Test 46 ──────────────────────────────────────────────────────────────────
def test_health_returns_200(health_client):
    """GET /health/ returns 200 with status=ok."""
    response = health_client.get("/health/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
