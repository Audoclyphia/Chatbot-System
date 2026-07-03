"""
Shared fakes, fixtures, and helpers for the entire test suite.
"""
import os
import json
import asyncio
from typing import Any, AsyncIterator, Dict, List, Optional
from datetime import datetime, timezone, timedelta

import pytest
import pytest_asyncio
from jose import jwt

# ── Load .env before any app import so DATABASE_URL etc. are visible ────────
from dotenv import load_dotenv as _load_dotenv
_load_dotenv(override=False)   # system env vars take precedence

# ── Env setup before any app import ────────────────────────────────────────
os.environ.setdefault("MOCK_LLM", "true")
os.environ.setdefault("JWT_ACCESS_SECRET", "test-secret-key-for-tests")
os.environ.setdefault("JWT_ISSUER", "platform-backend")
os.environ.setdefault("JWT_AUDIENCE", "platform-backend-client")

# ── JWT helper ──────────────────────────────────────────────────────────────
_JWT_SECRET = "test-secret-key-for-tests"
_JWT_ALGORITHM = "HS256"
_JWT_ISSUER = "platform-backend"
_JWT_AUDIENCE = "platform-backend-client"


def make_jwt(sub: str, expired: bool = False, bad_signature: bool = False) -> str:
    """Create an HS256 JWT for tests."""
    now = datetime.now(timezone.utc)
    if expired:
        exp = now - timedelta(hours=1)
    else:
        exp = now + timedelta(hours=1)

    payload = {
        "sub": sub,
        "iss": _JWT_ISSUER,
        "aud": _JWT_AUDIENCE,
        "iat": now,
        "exp": exp,
    }
    secret = "wrong-secret" if bad_signature else _JWT_SECRET
    return jwt.encode(payload, secret, algorithm=_JWT_ALGORITHM)


# ── FakeLLM ────────────────────────────────────────────────────────────────
class FakeLLM:
    """Yields fixed stream chunks; call_json returns canned JSON."""

    def __init__(self, chunks: List[str] = None, json_response: str = None):
        self._chunks = chunks or ["Hello", " world", "!"]
        self._json = json_response or '{"title": "Test Chat"}'

    def call(self, prompt: str) -> str:
        return "".join(self._chunks)

    def call_json(self, prompt: str) -> str:
        return self._json

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        for chunk in self._chunks:
            yield chunk


# ── FakeMCPClient ──────────────────────────────────────────────────────────
class FakeMCPClient:
    """Returns scripted call_tool / get_prompt responses."""

    def __init__(self, tool_responses: Dict[str, Any] = None, prompt_responses: Dict[str, Any] = None):
        self._tool_responses = tool_responses or {}
        self._prompt_responses = prompt_responses or {}

    async def connect_stdio(self, command: str = None, args=None, env=None):
        """No-op stub so lifespan doesn't spawn a subprocess."""
        pass

    async def connect_sse(self, url: str = None):
        """No-op stub."""
        pass

    async def call_tool(self, name: str, arguments: dict = None) -> dict:
        if name in self._tool_responses:
            resp = self._tool_responses[name]
            return resp() if callable(resp) else resp
        return {"status": "pass", "results": [], "rewritten_query": arguments.get("query", "") if arguments else ""}

    async def get_prompt(self, name: str, arguments: dict = None) -> list:
        if name in self._prompt_responses:
            return self._prompt_responses[name]

        # Default: return a minimal prompt message object
        class _TextContent:
            text = "You are a helpful assistant."

        class _Msg:
            content = _TextContent()

        return [_Msg()]

    async def disconnect(self):
        """No-op stub."""
        pass


# ── FakeDB ─────────────────────────────────────────────────────────────────
class FakeDB:
    """In-memory sessions/messages/projects/repos tables."""

    def __init__(self):
        self._sessions: Dict[str, dict] = {}
        self._messages: Dict[str, List[dict]] = {}
        self._projects: Dict[str, dict] = {}
        self._repos: Dict[str, dict] = {}

    # Session
    def save_session(self, session_id, user_id, project_id, repo_id=None, title=None):
        self._sessions[session_id] = {
            "session_id": session_id,
            "user_id": user_id,
            "project_id": project_id,
            "repo_id": repo_id,
            "title": title,
        }

    def get_session(self, session_id: str) -> Optional[dict]:
        return self._sessions.get(session_id)

    def update_session_title(self, session_id: str, title: str):
        if session_id in self._sessions:
            self._sessions[session_id]["title"] = title

    def delete_chat(self, session_id: str):
        self._sessions.pop(session_id, None)
        self._messages.pop(session_id, None)

    def get_chat_sessions(self, user_id: str) -> List[dict]:
        return [s for s in self._sessions.values() if s.get("user_id") == user_id]

    def get_chat_sessions_by_project(self, user_id, project_id, repo_id=None):
        return [
            s for s in self._sessions.values()
            if s.get("user_id") == user_id and s.get("project_id") == project_id
        ]

    # Messages
    def save_message(self, session_id, role, content, created_at=None, metadata=None):
        if session_id not in self._messages:
            self._messages[session_id] = []
        self._messages[session_id].append({
            "role": role,
            "content": content,
            "created_at": created_at or datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        })

    def get_history_messages(self, session_id: str, limit: int = None) -> List[dict]:
        msgs = self._messages.get(session_id, [])
        if limit:
            return msgs[-limit:]
        return msgs

    # Projects
    def seed_project(self, project_id: str, owner_id: str):
        self._projects[project_id] = {"id": project_id, "owner_id": owner_id}

    def table(self, name: str):
        return _FakeQueryBuilder(self, name)

    # Repos
    def seed_repo(self, repo_id: str, project_id: str):
        self._repos[repo_id] = {"id": repo_id, "project_id": project_id}

    def get_repo_fullname(self, repo_id: str) -> str:
        repo = self._repos.get(repo_id, {})
        return repo.get("full_name", repo_id)


class _FakeQueryResult:
    def __init__(self, data):
        self.data = data

    def execute(self):
        return self


class _FakeQueryBuilder:
    """Mimics the supabase query builder interface used by validators."""

    def __init__(self, db: FakeDB, table_name: str):
        self._db = db
        self._table = table_name
        self._filters: Dict[str, str] = {}

    def select(self, *args):
        return self

    def eq(self, col: str, val):
        self._filters[col] = val
        return self

    def maybe_single(self):
        return self

    def execute(self):
        if self._table == "projects":
            pid = self._filters.get("id")
            data = self._db._projects.get(pid)
            return _FakeQueryResult(data)
        elif self._table == "repositories":
            rid = self._filters.get("id")
            data = self._db._repos.get(rid)
            return _FakeQueryResult(data)
        return _FakeQueryResult(None)


# ── FakeSessionService ──────────────────────────────────────────────────────
class FakeSessionService:
    """In-memory session service — no Redis needed."""

    def __init__(self):
        self._sessions: Dict[str, dict] = {}
        self._history: Dict[str, List[dict]] = {}

    async def create_session(self, user_id: str, project_id: str, repo_id: str = None):
        import uuid
        session_id = f"session:{uuid.uuid4()}"
        data = {
            "session_id": session_id,
            "user_id": user_id,
            "project_id": project_id,
            "repo_id": repo_id,
        }
        self._sessions[session_id] = data
        self._history[session_id] = []
        return data

    async def get_session(self, session_id: str) -> Optional[dict]:
        return self._sessions.get(session_id)

    async def get_session_data(self, session_id: str) -> dict:
        data = self._sessions.get(session_id, {})
        data["history"] = self._history.get(session_id, [])
        return data

    async def get_history(self, session_id: str, limit_messages: int = None) -> List[dict]:
        history = self._history.get(session_id, [])
        if limit_messages:
            return history[-limit_messages:]
        return history

    async def add_turn(self, session_id: str, user_msg: str, assistant_msg: str):
        if not session_id:
            return
        if session_id not in self._history:
            self._history[session_id] = []
        self._history[session_id].append({"role": "user", "content": user_msg})
        self._history[session_id].append({"role": "assistant", "content": assistant_msg})

    async def rehydrate_session(self, session_id, user_id, project_id, db, limit=None):
        data = {
            "session_id": session_id,
            "user_id": user_id,
            "project_id": project_id,
        }
        self._sessions[session_id] = data
        db_history = db.get_history_messages(session_id, limit=limit)
        self._history[session_id] = db_history or []

    async def persist_session(self, session_id: str, db):
        session_data = self._sessions.get(session_id)
        if session_data and not db.get_session(session_id):
            db.save_session(
                session_id,
                user_id=session_data.get("user_id"),
                project_id=session_data.get("project_id"),
                repo_id=session_data.get("repo_id"),
            )
        for msg in self._history.get(session_id, []):
            db.save_message(session_id, msg.get("role"), msg.get("content"))

    async def set_session_title(self, session_id, title, db=None):
        if session_id in self._sessions:
            self._sessions[session_id]["title"] = title
        if db:
            db.update_session_title(session_id, title)

    async def delete_session(self, session_id, user_id=None, db=None):
        self._sessions.pop(session_id, None)
        self._history.pop(session_id, None)

    async def delete_chat(self, session_id, user_id=None, db=None):
        self._sessions.pop(session_id, None)
        self._history.pop(session_id, None)
        if db:
            db.delete_chat(session_id)

    async def get_sessions_by_user(self, user_id: str) -> List[dict]:
        return [s for s in self._sessions.values() if s.get("user_id") == user_id]


# ── Pytest fixtures ─────────────────────────────────────────────────────────
@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_mcp():
    return FakeMCPClient()


@pytest.fixture
def fake_db():
    return FakeDB()


@pytest.fixture
def fake_session():
    return FakeSessionService()


@pytest.fixture
def jwt_token():
    """A valid JWT for user 'user-123'."""
    return make_jwt("user-123")


@pytest.fixture
def expired_jwt():
    return make_jwt("user-123", expired=True)


@pytest.fixture
def bad_sig_jwt():
    return make_jwt("user-123", bad_signature=True)
