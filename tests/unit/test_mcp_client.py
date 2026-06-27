"""
Tests 27-28: services/mcp_client.py
"""
import json
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"

from app.core.exceptions import MCPConnectionError


# ── Test 27 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_call_tool_parses_json_result():
    """call_tool parses JSON result from a mock MCP session."""
    from app.services.mcp_client import MCPClient

    # Build a fake MCP session that returns a TextContent
    expected_data = {"status": "pass", "kg_context": "some context"}

    class _FakeTextContent:
        text = json.dumps(expected_data)

    class _FakeResult:
        content = [_FakeTextContent()]

    fake_session = MagicMock()
    fake_session.call_tool = AsyncMock(return_value=_FakeResult())

    client = MCPClient()
    client.session = fake_session

    result = await client.call_tool("format_kg_context", {"nodes": []})
    assert result == expected_data
    assert result["status"] == "pass"


# ── Test 28 ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_call_tool_connection_error_raises():
    """A failing session raises an exception that callers can handle."""
    from app.services.mcp_client import MCPClient

    fake_session = MagicMock()
    fake_session.call_tool = AsyncMock(side_effect=ConnectionError("refused"))

    client = MCPClient()
    client.session = fake_session

    with pytest.raises(Exception):
        await client.call_tool("some_tool", {})


@pytest.mark.asyncio
async def test_call_tool_empty_content_returns_error_dict():
    """call_tool with no content returns an error dict instead of raising."""
    from app.services.mcp_client import MCPClient

    class _FakeResult:
        content = []

    fake_session = MagicMock()
    fake_session.call_tool = AsyncMock(return_value=_FakeResult())

    client = MCPClient()
    client.session = fake_session

    result = await client.call_tool("empty_tool", {})
    assert result.get("status") == "fail"
    assert "error" in result
