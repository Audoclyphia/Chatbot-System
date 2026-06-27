"""
Tests 29-40: MCP tool functions called directly (no subprocess).
"""
import os
import json
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"


# ── Helpers ──────────────────────────────────────────────────────────────────
def _fake_llm_factory(response: str):
    """Return a mock settings object whose get_llm() returns a mock LLM."""
    llm = MagicMock()
    llm.call_json.return_value = response
    llm.call.return_value = response
    settings = MagicMock()
    settings.get_llm.return_value = llm
    return settings


# ── Test 29 ──────────────────────────────────────────────────────────────────
def test_format_kg_context_empty_nodes():
    """format_kg_context with empty nodes → fallback message."""
    from app.mcp.tools.context_format import register

    mcp = MagicMock()
    registered_fn = {}

    def _tool_decorator():
        def _inner(fn):
            registered_fn["format_kg_context"] = fn
            return fn
        return _inner

    mcp.tool = _tool_decorator
    register(mcp)

    result = registered_fn["format_kg_context"](nodes=[])
    assert "No relevant nodes" in result["kg_context"]


# ── Test 30 ──────────────────────────────────────────────────────────────────
def test_format_kg_context_node_with_all_fields():
    """format_kg_context with a complete node includes all important fields."""
    from app.mcp.tools.context_format import register

    mcp = MagicMock()
    registered_fn = {}

    def _tool_decorator():
        def _inner(fn):
            registered_fn["format_kg_context"] = fn
            return fn
        return _inner

    mcp.tool = _tool_decorator
    register(mcp)

    node = {
        "uri": "repo://proj/auth.py#login",
        "name": "login",
        "kind": "FUNCTION",
        "file_path": "src/auth.py",
        "score": 0.95,
        "summary_purpose": "Handles user authentication",
        "code_snippet": "def login(): pass",
    }

    result = registered_fn["format_kg_context"](nodes=[node])
    ctx = result["kg_context"]
    assert "login" in ctx
    assert "FUNCTION" in ctx
    assert "src/auth.py" in ctx
    assert "0.95" in ctx


# ── Test 31 ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_scope_check_llm_returns_allowed():
    """scope_check: LLM returns ALLOWED → dict with decision=ALLOWED."""
    with patch("app.mcp.tools.scope_check.get_settings") as mock_settings:
        mock_settings.return_value = _fake_llm_factory(
            json.dumps({"decision": "ALLOWED", "reason": "repo scoped"})
        )
        from app.mcp.tools.scope_check import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered["scope_check"] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = await registered["scope_check"]("What does login do?")
        assert result["decision"] == "ALLOWED"


# ── Test 32 ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_scope_check_llm_returns_rejected():
    """scope_check: LLM returns REJECTED → dict with decision=REJECTED."""
    with patch("app.mcp.tools.scope_check.get_settings") as mock_settings:
        mock_settings.return_value = _fake_llm_factory(
            json.dumps({"decision": "REJECTED", "reason": "off topic"})
        )
        from app.mcp.tools.scope_check import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered["scope_check"] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = await registered["scope_check"]("What is the weather?")
        assert result["decision"] == "REJECTED"


# ── Test 33 ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_query_reformulator_rewrites_with_history():
    """query_reformulator: rewrites query using history."""
    with patch("app.mcp.tools.query_reformulator.get_settings") as mock_settings:
        mock_settings.return_value = _fake_llm_factory(
            json.dumps({"rewritten_query": "What does the login function do in auth module?"})
        )
        from app.mcp.tools.query_reformulator import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered["query_reformulator"] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        history = [{"role": "user", "content": "Tell me about auth"}]
        result = await registered["query_reformulator"](
            query="What does it do?",
            history=history,
            max_turns=5,
        )
        assert "rewritten_query" in result
        assert result["status"] == "success"


# ── Test 34 ──────────────────────────────────────────────────────────────────
def test_vector_search_embed_and_kg_search():
    """vector_search: embeds query and calls KG search (both mocked)."""
    mock_embed = MagicMock()
    mock_embed.encode.return_value = [0.1, 0.2, 0.3]

    mock_kg = MagicMock()
    mock_kg.query.return_value = [
        {"uri": "u1", "name": "login", "kind": "FUNCTION", "file_path": "auth.py",
         "score": 0.9, "summary": "auth handler", "code_snippet": "def login(): pass"}
    ]

    mock_settings = MagicMock()
    mock_settings.get_embed_model.return_value = mock_embed
    mock_settings.get_knowledge_graph.return_value = mock_kg

    with patch("app.mcp.tools.semantic_search.get_settings", return_value=mock_settings):
        from app.mcp.tools.semantic_search import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered["vector_search"] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = registered["vector_search"]("login function", top_k=5, repo_id="r1", project_id="p1")
        assert result["status"] == "pass"
        assert len(result["results"]) == 1
        assert result["results"][0]["name"] == "login"


# ── Test 35 ──────────────────────────────────────────────────────────────────
def test_rerank_nodes_returns_top_n_by_score():
    """rerank_nodes: returns top-N by score (mock reranker)."""
    from app.models.internal import Node, NodeKind, SemanticSummary

    node1 = Node(uri="u1", name="login", kind=NodeKind.FUNCTION, repo_id="r1",
                 file_path="auth.py", summary=SemanticSummary(purpose="auth"))
    node2 = Node(uri="u2", name="logout", kind=NodeKind.FUNCTION, repo_id="r1",
                 file_path="auth.py", summary=SemanticSummary(purpose="logout"))

    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [(node1, 0.95), (node2, 0.7)]

    mock_kg = MagicMock()
    mock_kg.query.return_value = [
        {"uri": "u1", "name": "login", "kind": "FUNCTION", "file_path": "auth.py",
         "summary_purpose": "auth", "summary_feature_domain": "", "code_snippet": ""},
        {"uri": "u2", "name": "logout", "kind": "FUNCTION", "file_path": "auth.py",
         "summary_purpose": "logout", "summary_feature_domain": "", "code_snippet": ""},
    ]

    mock_settings = MagicMock()
    mock_settings.get_reranker.return_value = mock_reranker
    mock_settings.get_knowledge_graph.return_value = mock_kg

    with patch("app.mcp.tools.reranker.get_settings", return_value=mock_settings):
        from app.mcp.tools.reranker import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered["rerank_nodes"] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = registered["rerank_nodes"](
            query="login",
            candidate_uris=["u1", "u2"],
            top_n=2,
            repo_id="r1",
        )
        assert result["status"] == "pass"
        assert len(result["results"]) == 2
        assert result["results"][0]["score"] == 0.95


# ── Test 36 ──────────────────────────────────────────────────────────────────
def test_get_related_nodes_returns_neighbours():
    """get_related_nodes: returns neighbours (mock KG)."""
    from app.models.internal import Node, NodeKind, SemanticSummary

    related_node = Node(uri="u2", name="hash_password", kind=NodeKind.FUNCTION,
                        repo_id="r1", file_path="utils.py",
                        summary=SemanticSummary(purpose="hashes pw"))

    mock_kg = MagicMock()
    mock_kg.set_repo_id = MagicMock()
    mock_kg.get_related_nodes_batch.return_value = {"u1": [related_node]}

    with patch("app.mcp.tools.retrieval.get_settings") as mock_settings:
        mock_settings.return_value.get_knowledge_graph.return_value = mock_kg
        from app.mcp.tools.retrieval import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered[fn.__name__] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = registered["get_related_nodes"](
            node_uris=["u1"],
            repo_id="r1",
        )
        assert result["status"] == "pass"
        assert result["count"] == 1


# ── Test 37 ──────────────────────────────────────────────────────────────────
def test_get_cluster_summaries_returns_clusters():
    """get_cluster_summaries: returns cluster list (mock KG)."""
    mock_kg = MagicMock()
    mock_kg.set_repo_id = MagicMock()
    mock_kg.kg = MagicMock()
    mock_kg.kg.query.return_value = [
        {"summary": "Auth cluster handles all login/logout flows"},
    ]

    with patch("app.mcp.tools.retrieval.get_settings") as mock_settings:
        mock_settings.return_value.get_knowledge_graph.return_value = mock_kg
        from app.mcp.tools.retrieval import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered[fn.__name__] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = registered["get_cluster_summaries"](repo_id="r1", project_id="p1")
        assert result["status"] == "pass"
        assert len(result["clusters"]) == 1


# ── Test 38 ──────────────────────────────────────────────────────────────────
def test_system_prompt_template_renders_kg_context_and_query():
    """system_prompt template renders {kg_context} and {query} correctly."""
    from app.mcp.prompts.system_prompt import SYSTEM_PROMPT

    rendered = SYSTEM_PROMPT(kg_context="Node A does X", query="What does A do?")
    assert "Node A does X" in rendered
    assert "What does A do?" in rendered


# ── Test 39 ──────────────────────────────────────────────────────────────────
def test_guardrail_prompt_registered_and_non_empty():
    """guardrail_prompt string is non-empty and contains key instructions."""
    from app.mcp.prompts.guardrail_prompt import GUARDRAIL_PROMPT

    assert GUARDRAIL_PROMPT is not None
    assert len(GUARDRAIL_PROMPT) > 100
    assert "ALLOWED" in GUARDRAIL_PROMPT
    assert "REJECTED" in GUARDRAIL_PROMPT


# ── Test 40 ──────────────────────────────────────────────────────────────────
def test_encode_text_returns_embedding_list():
    """encode_text: returns embedding list (mock model)."""
    mock_model = MagicMock()
    mock_model.model_name = "all-MiniLM-L6-v2"
    mock_model.encode.return_value = [0.1] * 384

    mock_settings = MagicMock()
    mock_settings.get_embed_model.return_value = mock_model

    with patch("app.mcp.tools.embedding.get_settings", return_value=mock_settings):
        from app.mcp.tools.embedding import register

        mcp = MagicMock()
        registered = {}

        def _tool_decorator():
            def _inner(fn):
                registered[fn.__name__] = fn
                return fn
            return _inner

        mcp.tool = _tool_decorator
        register(mcp)

        result = registered["encode_text"]("hello world")
        assert result["status"] == "pass"
        assert result["dimensions"] == 384
        assert result["is_valid"] is True
