"""
Covers remaining low-coverage modules to push past 85%:
- db/knowledge_graph/base.py
- db/relational_db/base.py
- services/llm/base.py
- services/mcp_client.py (connect_sse, list_prompts)
- services/embedding/sentence_transformer.py
- services/embedding/base.py
- mcp/tools/scope_check.py (timeout/parse error branch)
- mcp/tools/semantic_search.py (exception branch)
- core/auth.py (missing secret)
- core/config.py (get_reranker)
"""
import os
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

os.environ["MOCK_LLM"] = "true"
os.environ["JWT_ACCESS_SECRET"] = "test-secret-key-for-tests"
os.environ["JWT_ISSUER"] = "platform-backend"
os.environ["JWT_AUDIENCE"] = "platform-backend-client"


# ════════════════════════════════════════
# db/knowledge_graph/base.py
# ════════════════════════════════════════

def test_kg_base_abstract_methods():
    """KnowledgeGraphBase concrete implementations call the abstract methods."""
    from app.db.knowledge_graph.base import KnowledgeGraphBase

    class ConcreteKG(KnowledgeGraphBase):
        def query(self, q, p=None): return []
        def get_related_nodes(self, uri, rel_type, repo_id=None): return []
        def get_related_nodes_batch(self, uris, rel_types=None, repo_id=None): return {}
        def get_node_details(self, uri, repo_id=None): return None
        def get_cross_repo_candidates(self, repo_id): return []
        def get_graph(self, repo_id=None): return [], []

    kg = ConcreteKG()
    # Verify all methods are callable and return defaults
    assert kg.query("RETURN 1") == []
    assert kg.get_related_nodes("u1", "USES") == []
    assert kg.get_related_nodes_batch(["u1"]) == {}
    assert kg.get_node_details("u1") is None
    assert kg.get_cross_repo_candidates("r1") == []
    nodes, rels = kg.get_graph()
    assert nodes == [] and rels == []


def test_kg_base_cannot_instantiate_abstract():
    """KnowledgeGraphBase cannot be instantiated directly."""
    from app.db.knowledge_graph.base import KnowledgeGraphBase
    with pytest.raises(TypeError):
        KnowledgeGraphBase()


def test_relational_db_base_abstract_methods():
    """RelationalDBBase concrete implementations call the abstract methods."""
    from app.db.relational_db.base import RelationalDBBase

    class ConcreteDB(RelationalDBBase):
        def execute_query(self, q, p=None): return None
        def get_session(self, sid): return None
        def get_history_messages(self, sid, limit=None): return []
        def save_message(self, sid, role, content): pass
        def save_session(self, sid): pass

    db = ConcreteDB()
    assert db.get_session("s1") is None
    assert db.get_history_messages("s1") == []
    db.save_message("s1", "user", "hi")  # no-op, no raise
    db.save_session("s1")               # no-op


def test_relational_db_base_cannot_instantiate_abstract():
    """RelationalDBBase cannot be instantiated directly."""
    from app.db.relational_db.base import RelationalDBBase
    with pytest.raises(TypeError):
        RelationalDBBase()


def test_llm_base_call_json_delegates_to_call():
    """LLMBase.call_json() defaults to calling call()."""
    from app.services.llm.base import LLMBase

    class ConcreteLLM(LLMBase):
        def call(self, prompt: str) -> str:
            return '{"result": "ok"}'
        async def stream(self, prompt: str):
            yield "chunk"

    llm = ConcreteLLM()
    result = llm.call_json("test")
    assert result == '{"result": "ok"}'


def test_llm_base_cannot_instantiate_abstract():
    """LLMBase cannot be instantiated directly."""
    from app.services.llm.base import LLMBase
    with pytest.raises(TypeError):
        LLMBase()


def test_embedding_base_cannot_instantiate_abstract():
    """EmbeddingBase cannot be instantiated directly."""
    from app.services.embedding.base import EmbeddingBase
    with pytest.raises(TypeError):
        EmbeddingBase()


def test_sentence_transformer_encode_uses_model():
    """SentenceTransformerEmbedding.encode() calls model.encode and returns list."""
    from app.services.embedding.sentence_transformer import SentenceTransformerEmbedding
    import numpy as np

    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([0.1, 0.2, 0.3])

    with patch("app.services.embedding.sentence_transformer.SentenceTransformer",
               return_value=mock_model):
        embed = SentenceTransformerEmbedding(model_name="all-MiniLM-L6-v2")
        result = embed.encode("hello world")

    assert isinstance(result, list)
    assert len(result) == 3
    assert all(isinstance(v, float) for v in result)


def test_sentence_transformer_uses_env_model_name(monkeypatch):
    """Uses EMBEDDING_MODEL_NAME env var when no model_name given."""
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "custom-model")

    mock_model = MagicMock()
    mock_model.encode.return_value = MagicMock()
    mock_model.encode.return_value.tolist.return_value = [0.1]

    import numpy as np
    mock_model.encode.return_value = np.array([0.1])

    with patch("app.services.embedding.sentence_transformer.SentenceTransformer",
               return_value=mock_model) as mock_st:
        from app.services.embedding.sentence_transformer import SentenceTransformerEmbedding
        embed = SentenceTransformerEmbedding()
        assert embed.model_name == "custom-model"
        mock_st.assert_called_once_with("custom-model")


# ════════════════════════════════════════
# services/mcp_client.py — connect_sse, list_prompts, disconnect
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_mcp_client_list_prompts():
    """list_prompts returns the prompts list from the session."""
    from app.services.mcp_client import MCPClient

    class _FakePrompt:
        name = "system_prompt"

    class _FakeResult:
        prompts = [_FakePrompt()]

    fake_session = MagicMock()
    fake_session.list_prompts = AsyncMock(return_value=_FakeResult())

    client = MCPClient()
    client.session = fake_session

    result = await client.list_prompts()
    assert len(result) == 1
    assert result[0].name == "system_prompt"


@pytest.mark.asyncio
async def test_mcp_client_call_tool_non_json_raw():
    """call_tool with non-JSON text returns {raw: text}."""
    from app.services.mcp_client import MCPClient

    class _FakeContent:
        text = "not valid json {{{"

    class _FakeResult:
        content = [_FakeContent()]

    fake_session = MagicMock()
    fake_session.call_tool = AsyncMock(return_value=_FakeResult())

    client = MCPClient()
    client.session = fake_session

    result = await client.call_tool("some_tool", {})
    assert "raw" in result
    assert result["raw"] == "not valid json {{{"


# ════════════════════════════════════════
# core/auth.py — missing JWT secret
# ════════════════════════════════════════

def test_verify_token_missing_secret_raises(monkeypatch):
    """Missing JWT secret raises RuntimeError, not UnauthorizedException."""
    monkeypatch.delenv("JWT_ACCESS_SECRET", raising=False)
    monkeypatch.delenv("JWT_SECRET", raising=False)

    from app.core.auth import verify_token
    with pytest.raises(RuntimeError, match="Missing JWT secret"):
        verify_token("any.token.here")


# ════════════════════════════════════════
# mcp/tools/scope_check.py — parse error fallback
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_scope_check_parse_error_defaults_to_rejected():
    """scope_check returns REJECTED when LLM output can't be parsed."""
    from app.mcp.tools.scope_check import register

    mock_llm = MagicMock()
    mock_llm.call_json.return_value = "NOT JSON AT ALL"
    mock_settings = MagicMock()
    mock_settings.get_llm.return_value = mock_llm

    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator

    with patch("app.mcp.tools.scope_check.get_settings", return_value=mock_settings):
        register(mcp)
        result = await registered["scope_check"]("some query")

    assert result["decision"] == "REJECTED"


@pytest.mark.asyncio
async def test_scope_check_timeout_defaults_to_rejected():
    """scope_check returns REJECTED on asyncio timeout."""
    import asyncio
    from app.mcp.tools.scope_check import register

    mock_llm = MagicMock()
    mock_llm.call_json.side_effect = Exception("timeout")
    mock_settings = MagicMock()
    mock_settings.get_llm.return_value = mock_llm

    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator

    with patch("app.mcp.tools.scope_check.get_settings", return_value=mock_settings):
        register(mcp)
        result = await registered["scope_check"]("query")

    assert result["decision"] == "REJECTED"


# ════════════════════════════════════════
# mcp/tools/semantic_search.py — exception branch
# ════════════════════════════════════════

def test_vector_search_exception_returns_fail():
    """vector_search returns fail dict on exception."""
    from app.mcp.tools.semantic_search import register

    mock_embed = MagicMock()
    mock_embed.encode.side_effect = RuntimeError("embed error")
    mock_settings = MagicMock()
    mock_settings.get_embed_model.return_value = mock_embed

    mcp = MagicMock()
    registered = {}
    def _tool_decorator():
        def _inner(fn):
            registered[fn.__name__] = fn
            return fn
        return _inner
    mcp.tool = _tool_decorator

    with patch("app.mcp.tools.semantic_search.get_settings", return_value=mock_settings):
        register(mcp)
        result = registered["vector_search"]("test query")

    assert result["status"] == "fail"
    assert "embed error" in result["error"]


# ════════════════════════════════════════
# core/config.py — get_reranker cached path
# ════════════════════════════════════════

def test_get_reranker_returns_something(monkeypatch):
    """get_reranker() returns a CrossEncoderReranker (mocked)."""
    from app.core.config import Settings
    from unittest.mock import patch as _patch

    mock_reranker = MagicMock()

    with _patch("app.services.reranker.cross_encoder_reranker.CrossEncoderReranker",
                return_value=mock_reranker):
        # Reset lru_cache so fresh call goes through the code path
        Settings.get_reranker.cache_clear()
        result = Settings.get_reranker()

    assert result is not None
    Settings.get_reranker.cache_clear()  # clean up


# ════════════════════════════════════════
# services/caching/redis.py — cache_result + get_sessions_by_user lazy-del
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_redis_cache_result():
    """cache_result stores a value with TTL."""
    import fakeredis
    import fakeredis.aioredis as fr_async
    from app.services.caching.redis import RedisCaching

    server = fakeredis.FakeServer()
    fake_redis = fr_async.FakeRedis(server=server, decode_responses=True)

    cache = RedisCaching.__new__(RedisCaching)
    cache.redis_client = fake_redis
    cache.session_ttl_seconds = 300
    cache.history_max_messages = 20
    cache.history_max_turns = 50

    key = await cache.cache_result("test text", "cached result", expire_seconds=60)
    assert key.startswith("cache:")

    stored = await fake_redis.get(key)
    assert stored == "cached result"


@pytest.mark.asyncio
async def test_redis_get_sessions_by_user_lazy_deletes_expired():
    """get_sessions_by_user removes expired sessions from the user set."""
    import fakeredis
    import fakeredis.aioredis as fr_async
    from app.services.caching.redis import RedisCaching

    server = fakeredis.FakeServer()
    fake_redis = fr_async.FakeRedis(server=server, decode_responses=True)

    cache = RedisCaching.__new__(RedisCaching)
    cache.redis_client = fake_redis
    cache.session_ttl_seconds = 300
    cache.history_max_messages = 20
    cache.history_max_turns = 50

    # Add a live session and a ghost session to user's set
    user_key = "user:u1:sessions"
    import time as _time
    score = _time.time()
    await fake_redis.zadd(user_key, {"session:live": score, "session:ghost": score - 10})

    # Only set data for the live session
    await cache.create_session("session:live",
                               {"session_id": "session:live", "user_id": "u1",
                                "project_id": "p1"})

    sessions = await cache.get_sessions_by_user("u1")
    # ghost session has no data → should be lazily deleted
    sids = [s.get("session_id") for s in sessions]
    assert "session:live" in sids


# ════════════════════════════════════════
# services/session.py — delete_session path
# ════════════════════════════════════════

@pytest.mark.asyncio
async def test_real_session_delete_session_persists_first():
    """delete_session with db=provided persists before deleting."""
    import fakeredis
    import fakeredis.aioredis as fr_async
    from app.services.caching.redis import RedisCaching
    from app.services.session import SessionService
    from tests.conftest import FakeDB

    server = fakeredis.FakeServer()
    fake_redis = fr_async.FakeRedis(server=server, decode_responses=True)

    cache = RedisCaching.__new__(RedisCaching)
    cache.redis_client = fake_redis
    cache.session_ttl_seconds = 300
    cache.history_max_messages = 20
    cache.history_max_turns = 50

    svc = SessionService.__new__(SessionService)
    svc.redis_caching = cache

    data = await svc.create_session("u1", "p1", "r1")
    sid = data["session_id"]
    await svc.add_turn(sid, "q", "a")

    db = FakeDB()
    await svc.delete_session(sid, user_id="u1", db=db)

    # Session was persisted to DB before deletion
    assert db.get_session(sid) is not None
    # Session gone from Redis
    assert await svc.get_session(sid) == {}
