"""
Coverage boost for db/relational_db/postgresql.py
Uses a mock Supabase client — no live DB needed.
"""
import os
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"


def _make_db_with_mock_client():
    """Return a PostgreSQLDB instance whose get_client() returns a MagicMock."""
    from app.db.relational_db.postgresql import PostgreSQLDB

    mock_client = MagicMock()
    # Reset singleton so each test gets a fresh mock
    PostgreSQLDB._instance = mock_client
    db = PostgreSQLDB()
    return db, mock_client


def _chain(data=None, single=None):
    """Build a Supabase-style fluent query mock that returns data on .execute()."""
    result = MagicMock()
    result.data = data if data is not None else []
    execute_result = MagicMock()
    execute_result.data = data if data is not None else []

    # Build the chainable mock
    chain = MagicMock()
    chain.select.return_value = chain
    chain.insert.return_value = chain
    chain.update.return_value = chain
    chain.delete.return_value = chain
    chain.eq.return_value = chain
    chain.order.return_value = chain
    chain.limit.return_value = chain
    chain.maybe_single.return_value = chain
    chain.execute.return_value = execute_result
    return chain


# ── _normalize_session_id ─────────────────────────────────────────────────────
def test_normalize_with_prefix():
    from app.db.relational_db.postgresql import PostgreSQLDB
    assert PostgreSQLDB._normalize_session_id("session:abc") == "abc"


def test_normalize_without_prefix():
    from app.db.relational_db.postgresql import PostgreSQLDB
    assert PostgreSQLDB._normalize_session_id("plain-id") == "plain-id"


# ── get_session ───────────────────────────────────────────────────────────────
def test_get_session_found():
    db, mock_client = _make_db_with_mock_client()
    row = {"id": "abc", "user_id": "u1", "project_id": "p1"}
    tbl = _chain(data=[row])
    mock_client.table.return_value = tbl

    result = db.get_session("session:abc")
    assert result["user_id"] == "u1"


def test_get_session_not_found():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain(data=[])
    mock_client.table.return_value = tbl

    result = db.get_session("session:missing")
    assert result is None


# ── get_history_messages ──────────────────────────────────────────────────────
def test_get_history_messages_no_limit():
    db, mock_client = _make_db_with_mock_client()
    rows = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    tbl = _chain(data=rows)
    mock_client.table.return_value = tbl

    result = db.get_history_messages("session:abc")
    assert len(result) == 2


def test_get_history_messages_with_limit():
    db, mock_client = _make_db_with_mock_client()
    rows = [{"role": "user", "content": "hi"}]
    tbl = _chain(data=rows)
    mock_client.table.return_value = tbl

    result = db.get_history_messages("session:abc", limit=1)
    assert isinstance(result, list)


# ── save_message ──────────────────────────────────────────────────────────────
def test_save_message():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain()
    mock_client.table.return_value = tbl

    db.save_message("session:abc", "user", "hello")
    mock_client.table.assert_called_with("chatbot_messages")


def test_save_message_with_metadata():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain()
    mock_client.table.return_value = tbl

    db.save_message("session:abc", "user", "hello",
                    created_at="2024-01-01", metadata={"id": "msg-1"})
    mock_client.table.assert_called_with("chatbot_messages")


# ── save_session ──────────────────────────────────────────────────────────────
def test_save_session():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain()
    mock_client.table.return_value = tbl

    db.save_session("session:abc", user_id="u1", project_id="p1",
                    repo_id="r1", title="My Chat")
    mock_client.table.assert_called_with("chatbot_sessions")


# ── update_session_title ──────────────────────────────────────────────────────
def test_update_session_title():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain()
    mock_client.table.return_value = tbl

    db.update_session_title("session:abc", "New Title")
    mock_client.table.assert_called_with("chatbot_sessions")


# ── delete_chat ───────────────────────────────────────────────────────────────
def test_delete_chat():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain()
    mock_client.table.return_value = tbl

    db.delete_chat("session:abc")
    assert mock_client.table.call_count >= 2  # messages + sessions


# ── get_chat_sessions ─────────────────────────────────────────────────────────
def test_get_chat_sessions():
    db, mock_client = _make_db_with_mock_client()
    rows = [{"id": "s1", "user_id": "u1"}, {"id": "s2", "user_id": "u1"}]
    tbl = _chain(data=rows)
    mock_client.table.return_value = tbl

    result = db.get_chat_sessions("u1")
    assert len(result) == 2


def test_get_chat_sessions_empty():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain(data=[])
    mock_client.table.return_value = tbl

    result = db.get_chat_sessions("u1")
    assert result == []


# ── get_chat_sessions_by_project ──────────────────────────────────────────────
def test_get_chat_sessions_by_project_no_repo():
    db, mock_client = _make_db_with_mock_client()
    rows = [{"id": "s1", "user_id": "u1", "project_id": "p1"}]
    tbl = _chain(data=rows)
    mock_client.table.return_value = tbl

    result = db.get_chat_sessions_by_project("u1", "p1")
    assert len(result) == 1


def test_get_chat_sessions_by_project_with_repo():
    db, mock_client = _make_db_with_mock_client()
    rows = [{"id": "s1", "user_id": "u1", "project_id": "p1", "repo_id": "r1"}]
    tbl = _chain(data=rows)
    mock_client.table.return_value = tbl

    result = db.get_chat_sessions_by_project("u1", "p1", repo_id="r1")
    assert len(result) == 1


# ── get_repo_fullname ─────────────────────────────────────────────────────────
def test_get_repo_fullname_found():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain(data={"full_name": "owner/repo"})
    mock_client.table.return_value = tbl

    result = db.get_repo_fullname("repo-id-1")
    assert result == "owner/repo"


def test_get_repo_fullname_none():
    from app.db.relational_db.postgresql import PostgreSQLDB
    db, mock_client = _make_db_with_mock_client()
    result = db.get_repo_fullname(None)
    assert result is None


def test_get_repo_fullname_all():
    db, mock_client = _make_db_with_mock_client()
    result = db.get_repo_fullname("all")
    assert result is None


def test_get_repo_fullname_not_found():
    db, mock_client = _make_db_with_mock_client()
    tbl = _chain(data=None)
    tbl.execute.return_value = MagicMock(data=None)
    mock_client.table.return_value = tbl

    result = db.get_repo_fullname("missing-id")
    assert result is None


# ── get_client error paths ────────────────────────────────────────────────────
def test_get_client_missing_url(monkeypatch):
    from app.db.relational_db.postgresql import PostgreSQLDB
    PostgreSQLDB._instance = None  # reset singleton

    monkeypatch.delenv("SUPABASE_POSTGRES_PROJECT_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)

    with pytest.raises(ValueError, match="SUPABASE_POSTGRES_PROJECT_URL"):
        PostgreSQLDB.get_client()


def test_get_client_missing_key(monkeypatch):
    from app.db.relational_db.postgresql import PostgreSQLDB
    PostgreSQLDB._instance = None  # reset singleton

    monkeypatch.setenv("SUPABASE_POSTGRES_PROJECT_URL", "https://test.supabase.co")
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)

    with pytest.raises(ValueError, match="SUPABASE_SERVICE_ROLE_KEY"):
        PostgreSQLDB.get_client()
