"""
Tests 63-65 — Full-stack E2E.

These tests start the real FastAPI lifespan (MCP subprocess, session sweeper)
and exercise the full HTTP → auth → pipeline → persistence flow.
All external infra (Redis, DB, KG) is replaced with in-process fakes.

Run:
    pytest tests/e2e -m e2e -v
"""
import os
import json
import pytest

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"
os.environ["JWT_ISSUER"] = "platform-backend"
os.environ["JWT_AUDIENCE"] = "platform-backend-client"
os.environ["ENABLE_RATE_LIMIT"] = "false"

from tests.conftest import make_jwt
from tests.e2e.conftest import E2E_USER_ID, E2E_PROJECT_ID, E2E_REPO_ID

pytestmark = pytest.mark.e2e

# ── Shared helpers ────────────────────────────────────────────────────────────

def _auth_headers():
    return {"Authorization": f"Bearer {make_jwt(E2E_USER_ID)}"}


def _chat_payload(**overrides):
    base = {
        "query": "What does the login function do?",
        "user_id": E2E_USER_ID,
        "project_id": E2E_PROJECT_ID,
        "repo_id": E2E_REPO_ID,
        "think": False,
        "return_context": False,
    }
    base.update(overrides)
    return base


def _parse_ndjson(text: str) -> list:
    """Parse a newline-delimited JSON stream into a list of dicts."""
    return [json.loads(line) for line in text.strip().splitlines() if line.strip()]


# ── Test 63 ───────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_e2e_chat_stream_full_pipeline(e2e_client):
    """
    POST /chat/stream → real lifespan → guardrail → vector search → MCP tools
    → MockLLM stream → NDJSON with 'text' + 'done' chunks.

    Covers: full chat pipeline end-to-end without dependency_overrides.
    """
    response = await e2e_client.post(
        "/chat/stream",
        json=_chat_payload(session_id=None),
        headers=_auth_headers(),
    )
    assert response.status_code == 200

    chunks = _parse_ndjson(response.text)
    types = [c.get("type") for c in chunks]

    # Must contain at least one text chunk and a done sentinel
    assert "text" in types, f"Expected 'text' chunk. Got: {types}"
    assert "done" in types, f"Expected 'done' chunk. Got: {types}"


# ── Test 64 ───────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_e2e_session_create_chat_then_history(e2e_client):
    """
    POST /sessions/ → POST /chat/stream → GET /chat/session/{id}/history
    returns the saved turn (Redis + FakeDB persistence).

    Covers: session lifecycle; Redis add_turn + get_history; DB persist.
    """
    # Step 1 — Create session
    session_resp = await e2e_client.post(
        "/sessions/",
        json={"session_request": {
            "user_id": E2E_USER_ID,
            "project_id": E2E_PROJECT_ID,
            "repo_id": E2E_REPO_ID,
        }},
        headers=_auth_headers(),
    )
    assert session_resp.status_code == 200, session_resp.text
    session_data = session_resp.json()
    session_id = session_data.get("session_id")
    assert session_id, "Expected session_id in response"

    # Step 2 — Chat with the session
    chat_resp = await e2e_client.post(
        "/chat/stream",
        json=_chat_payload(session_id=session_id),
        headers=_auth_headers(),
    )
    assert chat_resp.status_code == 200, chat_resp.text

    # Drain the stream
    chunks = _parse_ndjson(chat_resp.text)
    assert any(c.get("type") == "done" for c in chunks), \
        f"Stream did not complete. Chunks: {chunks}"

    # Step 3 — Retrieve history
    # Strip "session:" prefix for the URL path since the route prepends it
    sid_for_url = session_id.removeprefix("session:")
    history_resp = await e2e_client.get(
        f"/chat/session/{sid_for_url}/history",
        headers=_auth_headers(),
    )
    assert history_resp.status_code == 200, history_resp.text
    history = history_resp.json().get("history", [])

    assert len(history) >= 2, f"Expected at least 2 history messages, got: {history}"
    roles = [m.get("role") for m in history]
    assert "user" in roles, "Missing user turn in history"
    assert "assistant" in roles, "Missing assistant turn in history"


# ── Test 65 ───────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_e2e_chat_without_session_id_auto_creates(e2e_client):
    """
    POST /chat/stream without session_id → route auto-creates a new session;
    response chunks include the new session_id.

    Covers: api/routes/chat.py auto-create session branch.
    """
    response = await e2e_client.post(
        "/chat/stream",
        json=_chat_payload(session_id=None),   # no session_id provided
        headers=_auth_headers(),
    )
    assert response.status_code == 200, response.text

    chunks = _parse_ndjson(response.text)
    assert chunks, "Expected at least one chunk"

    # At least one chunk should carry a session_id
    session_ids = [c.get("session_id") for c in chunks if c.get("session_id")]
    assert session_ids, \
        "Expected at least one chunk to carry a session_id after auto-create"

    # The session_id must look valid
    first_sid = session_ids[0]
    assert first_sid.startswith("session:"), \
        f"session_id should start with 'session:' but got: {first_sid}"
