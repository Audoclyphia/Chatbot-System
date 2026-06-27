"""
Tests 1-4: Pure model / dataclass tests — no mocks needed.
"""
import pytest
from app.models.request import ChatRequest
from app.models.response import ChunkStream
from app.models.internal import NodeKind
from app.models.repository import Repository


# ── Test 1 ──────────────────────────────────────────────────────────────────
def test_chat_request_defaults():
    """ChatRequest: return_context defaults to True."""
    req = ChatRequest(
        query="What does login do?",
        user_id="u1",
        project_id="p1",
        think=False,
    )
    assert req.return_context is True
    assert req.session_id is None
    assert req.repo_id is None


# ── Test 2 ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("chunk_type", ["text", "context", "done", "error"])
def test_chunk_stream_serializes_all_types(chunk_type):
    """ChunkStream serializes text, context, done, and error types correctly."""
    chunk = ChunkStream(content="hello", type=chunk_type, session_id="s1")
    data = chunk.model_dump()
    assert data["type"] == chunk_type
    assert data["content"] == "hello"
    assert data["session_id"] == "s1"


def test_chunk_stream_optional_fields():
    """ChunkStream error and session_id are optional."""
    chunk = ChunkStream(content="", type="done")
    assert chunk.error is None
    assert chunk.session_id is None


# ── Test 3 ──────────────────────────────────────────────────────────────────
def test_node_kind_enum_values():
    """NodeKind has the expected string enum values."""
    assert NodeKind.REPOSITORY == "REPOSITORY"
    assert NodeKind.FILE == "FILE"
    assert NodeKind.CLASS == "CLASS"
    assert NodeKind.FUNCTION == "FUNCTION"
    assert NodeKind.ENDPOINT == "ENDPOINT"
    assert NodeKind.CLUSTER == "CLUSTER"
    assert NodeKind.MODULE == "MODULE"
    assert NodeKind.INTERFACE == "INTERFACE"


# ── Test 4 ──────────────────────────────────────────────────────────────────
def test_repository_from_dict():
    """Repository dataclass can be constructed from a dict and exposes identifier."""
    data = {
        "name": "chatbot",
        "owner": "acme",
        "full_name": "acme/chatbot",
        "clone_url": "https://github.com/acme/chatbot.git",
        "html_url": "https://github.com/acme/chatbot",
        "default_branch": "main",
    }
    repo = Repository(**data)
    assert repo.full_name == "acme/chatbot"
    assert repo.identifier == "acme/chatbot"
    assert repo.topics == []
    assert repo.is_private is False
