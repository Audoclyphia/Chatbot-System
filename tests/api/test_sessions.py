"""
Tests 52-55: api/routes/sessions.py
"""
import os
import pytest
from unittest.mock import MagicMock
from fastapi import FastAPI
from fastapi.testclient import TestClient

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"
os.environ["JWT_ISSUER"] = "platform-backend"
os.environ["JWT_AUDIENCE"] = "platform-backend-client"

from tests.conftest import make_jwt, FakeSessionService, FakeDB
from app.core.exceptions import ChatbotException, chatbot_exception_handler


def _build_sessions_app(fake_session=None, fake_db=None, bypass_auth=True):
    """Build a FastAPI app with the sessions router and overridden dependencies."""
    from app.api.routes.sessions import router
    from app.api import dependencies
    from app.core.validators import validate_chat_request
    from app.core.auth import get_current_user
    from app.models.request import SessionRequest
    from fastapi import Request as FastAPIRequest

    if fake_session is None:
        fake_session = FakeSessionService()
    if fake_db is None:
        fake_db = FakeDB()

    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ChatbotException, chatbot_exception_handler)

    app.dependency_overrides[dependencies.get_session_service] = lambda: fake_session
    app.dependency_overrides[dependencies.get_postgresql_db] = lambda: fake_db

    if bypass_auth:
        # validate_chat_request normally needs ChatRequest body, but POST /sessions/
        # uses SessionRequest body — bypass entirely with no body dependency
        async def _bypass_validator():
            return {"sub": "user-1"}

        app.dependency_overrides[validate_chat_request] = _bypass_validator

        async def _fake_current_user(request: FastAPIRequest):
            return {"sub": "user-1"}

        app.dependency_overrides[get_current_user] = _fake_current_user

    return app, fake_session, fake_db


# ── Test 52 ──────────────────────────────────────────────────────────────────
def test_post_sessions_creates_session():
    """POST /sessions/ creates a session and returns session data."""
    app, fake_session, fake_db = _build_sessions_app()
    client = TestClient(app)
    token = make_jwt("user-1")

    # When multiple Pydantic body models exist in the same route (route body +
    # dependency body), FastAPI wraps each in their parameter name as a key.
    payload = {
        "session_request": {
            "user_id": "user-1",
            "project_id": "proj-1",
            "repo_id": "repo-1",
        }
    }
    response = client.post(
        "/sessions/",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "session_id" in data
    assert data["user_id"] == "user-1"


# ── Test 53 ──────────────────────────────────────────────────────────────────
def test_get_sessions_by_user_lists_sessions():
    """GET /sessions/user lists sessions for the authenticated user."""
    fake_db = FakeDB()
    fake_db.save_session("session:s1", "user-1", "proj-1")
    fake_db.save_session("session:s2", "user-1", "proj-1")
    fake_db._sessions["session:s1"]["title"] = "Chat 1"

    app, _, _ = _build_sessions_app(fake_db=fake_db)
    client = TestClient(app)
    token = make_jwt("user-1")

    response = client.get(
        "/sessions/user",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    sessions = response.json()
    assert isinstance(sessions, list)
    assert len(sessions) >= 2


# ── Test 54 ──────────────────────────────────────────────────────────────────
def test_get_session_by_id_returns_metadata():
    """GET /sessions/{id} returns the session metadata."""
    fake_session = FakeSessionService()
    fake_session._sessions["session:meta-1"] = {
        "session_id": "session:meta-1",
        "user_id": "user-1",
        "project_id": "proj-1",
    }

    app, _, _ = _build_sessions_app(fake_session=fake_session)
    client = TestClient(app)
    token = make_jwt("user-1")

    response = client.get(
        "/sessions/session:meta-1",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "session:meta-1"
    assert data["user_id"] == "user-1"


# ── Test 55 ──────────────────────────────────────────────────────────────────
def test_access_another_users_session_returns_404():
    """Accessing another user's session → 404 (IDOR guard via SessionNotFound)."""
    fake_session = FakeSessionService()
    # Session belongs to 'other-user'
    fake_session._sessions["session:idor-1"] = {
        "session_id": "session:idor-1",
        "user_id": "other-user",
        "project_id": "proj-1",
    }

    # Build app where authenticated user is 'user-1'
    from app.api.routes.sessions import router
    from app.api import dependencies
    from app.core.auth import get_current_user
    from app.core.exceptions import SessionNotFound

    app = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ChatbotException, chatbot_exception_handler)

    app.dependency_overrides[dependencies.get_session_service] = lambda: fake_session
    app.dependency_overrides[dependencies.get_postgresql_db] = lambda: FakeDB()

    async def _current_user_1():
        return {"sub": "user-1"}

    app.dependency_overrides[get_current_user] = _current_user_1

    client = TestClient(app, raise_server_exceptions=False)
    token = make_jwt("user-1")

    response = client.get(
        "/sessions/session:idor-1",
        headers={"Authorization": f"Bearer {token}"},
    )
    # Should be 404 (SessionNotFound) due to ForbiddenException → SessionNotFound guard
    assert response.status_code == 404
