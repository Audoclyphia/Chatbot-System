# Test Plan — Chatbot System

Minimal test suite targeting **≥ 85% line coverage** on `app/`.  
Excludes: middleware, load tests, RAGAS eval.

---

## Scope

| In scope | Out of scope |
|----------|--------------|
| Unit + integration + **E2E** tests for `app/` | `app/middleware/` |
| API route tests via `TestClient` | `tests/load/` |
| MCP tool logic + stdio roundtrip | `tests/ragas/` |
| Redis / Supabase / Neo4j with test containers or fakes | LLM provider live calls |
| Full-stack E2E with `MOCK_LLM=true` | OpenRouter / Gemini live calls |

---

## Layout

```
tests/
├── conftest.py              # fakes, JWT helper, pytest markers
├── fixtures/
│   ├── tokens.py            # valid / expired JWT
│   ├── kg_nodes.py          # sample node dicts
│   └── mcp_stubs.py         # canned tool responses
├── unit/
├── integration/
├── api/
└── e2e/                     # full stack, no dependency overrides
```

**Dependencies:** `pytest`, `pytest-asyncio`, `pytest-cov`, `pytest-mock`, `httpx`, `fakeredis`, `testcontainers` (Neo4j + Redis only).

**CI commands:**

```bash
# PR gate — unit, api, integration (fast)
pytest tests/unit tests/api tests/integration --cov=app --cov-branch --cov-fail-under=85 -m "not slow and not e2e"

# Merge / nightly — full stack smoke
pytest tests/e2e -m e2e
```

**E2E prerequisites:** docker-compose or testcontainers running Redis, Neo4j (seeded), Supabase test project (seeded user/project/repo rows), `MOCK_LLM=true`, valid `JWT_ACCESS_SECRET`. No `Depends` overrides — real app lifespan, MCP subprocess, and services.

---

## Shared Fakes (`conftest.py`)

Reuse across unit tests — one implementation, many suites.

| Fake | Purpose |
|------|---------|
| `FakeMCPClient` | Returns scripted `call_tool` / `get_prompt` responses |
| `FakeLLM` | Yields fixed stream chunks; `call_json` for title/guardrail |
| `FakeSessionService` | In-memory history + session dict |
| `FakeDB` | In-memory sessions/messages/projects/repos tables |
| `make_jwt(sub)` | HS256 token for API tests |

---

## Test Inventory (~65 tests)

### 1. Models — `tests/unit/test_models.py` (4 tests)

Pure Pydantic/dataclass; no mocks.

| # | Test | Covers |
|---|------|--------|
| 1 | `ChatRequest` defaults (`return_context=True`) | `models/request.py` |
| 2 | `ChunkStream` serializes all types (`text`, `context`, `done`, `error`) | `models/response.py` |
| 3 | `NodeKind` enum values | `models/internal.py` |
| 4 | `Repository` from dict | `models/repository.py` |

---

### 2. Core — `tests/unit/test_core.py` (10 tests)

| # | Test | Covers |
|---|------|--------|
| 5 | Valid JWT → payload with `sub` | `core/auth.py` |
| 6 | Expired / bad-signature JWT → 401 | `core/auth.py` |
| 7 | `validate_chat_request`: token sub matches user_id | `core/validators.py` |
| 8 | `validate_chat_request`: sub mismatch → 401 | `core/validators.py` |
| 9 | Project not owned → 403 | `core/validators.py` |
| 10 | Repo not in project → 403 | `core/validators.py` |
| 11 | `repo_id="all"` skips repo check | `core/validators.py` |
| 12 | `MOCK_LLM=true` returns MockLLM | `core/config.py` |
| 13 | Exception handler returns correct status + `error_code` (parametrize 5 exceptions) | `core/exceptions.py` |

---

### 3. ChatService — `tests/unit/test_chat_service.py` (8 tests)

Highest priority. All externals mocked via fakes.

| # | Test | Covers |
|---|------|--------|
| 14 | Happy path: guardrail ALLOWED → search → format → stream → `done` | `services/chat.py` pipeline |
| 15 | Guardrail REJECTED → error text, no search call | guardrail branch |
| 16 | `think=True` → calls `get_related_nodes` + `rerank_nodes` | graph expansion + rerank |
| 17 | `think=False` → skips rerank, uses raw search results | default path |
| 18 | `return_context=True` → yields `context` chunk | eval hook |
| 19 | Session user mismatch → `ForbiddenException` | ownership in pipeline |
| 20 | Empty search results → fallback kg_context string | empty retrieval |
| 21 | `_format_history` + `_extract_uris` + `_generate_title` helpers | static helpers |

---

### 4. Session & Cache — `tests/unit/test_session.py` (5 tests)

Use `fakeredis` for Redis layer.

| # | Test | Covers |
|---|------|--------|
| 22 | `add_turn` + `get_history` roundtrip | `services/session.py` |
| 23 | History trimmed to `HISTORY_MAX_TURNS` | session limits |
| 24 | Cache miss → `rehydrate_session` loads from FakeDB | rehydration |
| 25 | `persist_session` writes to FakeDB | cold storage |
| 26 | Redis session hash set/get/TTL refresh | `services/caching/redis.py` |

---

### 5. MCP Client — `tests/unit/test_mcp_client.py` (2 tests)

| # | Test | Covers |
|---|------|--------|
| 27 | `call_tool` parses JSON result (mock MCP session) | `services/mcp_client.py` |
| 28 | Connection error → `MCPConnectionError` | error path |

---

### 6. MCP Tools — `tests/unit/test_mcp_tools.py` (12 tests)

Call tool functions directly (no subprocess).

| # | Test | Covers |
|---|------|--------|
| 29 | `format_kg_context`: empty nodes | `mcp/tools/context_format.py` |
| 30 | `format_kg_context`: node with all fields | `mcp/tools/context_format.py` |
| 31 | `scope_check`: LLM returns ALLOWED | `mcp/tools/scope_check.py` |
| 32 | `scope_check`: LLM returns REJECTED | `mcp/tools/scope_check.py` |
| 33 | `query_reformulator`: rewrites with history | `mcp/tools/query_reformulator.py` |
| 34 | `vector_search`: embed + KG search (mock both) | `mcp/tools/semantic_search.py` |
| 35 | `rerank_nodes`: returns top-N by score (mock reranker) | `mcp/tools/reranker.py` |
| 36 | `get_related_nodes`: returns neighbours (mock KG) | `mcp/tools/retrieval.py` |
| 37 | `get_cluster_summaries`: returns clusters (mock KG) | `mcp/tools/retrieval.py` |
| 38 | `system_prompt` template renders `{kg_context}` + `{query}` | `mcp/prompts/system_prompt.py` |
| 39 | `guardrail_prompt` registered and non-empty | `mcp/prompts/guardrail_prompt.py` |
| 40 | `encode_text` returns embedding list (mock model) | `mcp/tools/embedding.py` |

---

### 7. LLM — `tests/unit/test_llm.py` (3 tests)

| # | Test | Covers |
|---|------|--------|
| 41 | `MockLLM.stream` yields chunks | `services/llm/mock.py` |
| 42 | `OpenRouterLLM.stream` parses SSE chunks (mock HTTP) | `services/llm/openrouter.py` |
| 43 | `OpenRouterLLM.call_json` extracts JSON object | `services/llm/openrouter.py` |

Gemini/HuggingFace: covered indirectly via `config.get_llm()` factory; no separate tests unless used in production.

---

### 8. Embedding & Reranker — `tests/unit/test_models_ml.py` (2 tests, `@slow`)

| # | Test | Covers |
|---|------|--------|
| 44 | SentenceTransformer output is 768-dim vector | `services/embedding/sentence_transformer.py` |
| 45 | CrossEncoder ranks relevant doc higher than irrelevant | `services/reranker/cross_encoder_reranker.py` |

---

### 9. API Routes — `tests/api/` (10 tests)

Use `httpx.AsyncClient` + dependency overrides. No real Redis/Neo4j.

#### `test_health.py` (1)

| # | Test | Covers |
|---|------|--------|
| 46 | `GET /health/` → 200 | `api/routes/health.py` |

#### `test_chat.py` (5)

| # | Test | Covers |
|---|------|--------|
| 47 | `POST /chat/stream` → NDJSON with `text` + `done` chunks | `api/routes/chat.py` |
| 48 | Missing JWT → 401 | auth on chat route |
| 49 | `GET /chat/session/{id}/history` → messages list | history endpoint |
| 50 | `DELETE /chat/history/{id}` → 204 | delete endpoint |
| 51 | Invalid body (missing fields) → 422 | Pydantic validation |

#### `test_sessions.py` (4)

| # | Test | Covers |
|---|------|--------|
| 52 | `POST /sessions/` creates session | `api/routes/sessions.py` |
| 53 | `GET /sessions/user` lists user sessions | list endpoint |
| 54 | `GET /sessions/{id}` returns metadata | get endpoint |
| 55 | Access another user's session → 403 | IDOR guard |

---

### 10. Integration — `tests/integration/` (7 tests)

Run with test containers or dedicated test instances. Mark `@pytest.mark.integration`.

| # | Test | Covers |
|---|------|--------|
| 56 | MCP stdio: start server → `format_kg_context` roundtrip | `mcp/server.py` + `mcp_client.py` |
| 57 | Neo4j: seed 3 nodes → vector search returns match | `db/knowledge_graph/neo4j.py` |
| 58 | Neo4j: `get_related_nodes` 1-hop traversal | `db/knowledge_graph/neo4j.py` |
| 59 | Supabase: save + fetch session | `db/relational_db/postgresql.py` |
| 60 | Supabase: save + fetch messages | `db/relational_db/postgresql.py` |
| 61 | Redis: session TTL expiry + key exists | `services/caching/redis.py` |
| 62 | App lifespan: starts and `/` returns 200 | `main.py` |

---

### 11. E2E — `tests/e2e/` (3 tests)

Full HTTP → auth → pipeline → persistence. Real app via `lifespan`, real MCP stdio subprocess, test Redis / Neo4j / Supabase. Mark `@pytest.mark.e2e`.

**Seed data required before run:**

| Table / store | Minimum seed |
|---------------|--------------|
| Supabase `projects` | 1 project owned by test user |
| Supabase `repositories` | 1 repo linked to project |
| Neo4j | 3+ `KGNode` nodes with embeddings matching test query |
| JWT | Token with `sub` = test user id |

| # | Test | Covers |
|---|------|--------|
| 63 | `POST /chat/stream` → NDJSON stream with `text` + `done`; guardrail + vector search + MCP + MockLLM | full chat pipeline |
| 64 | `POST /sessions/` → `POST /chat/stream` → `GET /chat/session/{id}/history` returns saved turn | session + Redis + Supabase |
| 65 | `POST /chat/stream` without `session_id` → auto-creates session; response includes valid session | `api/routes/chat.py` auto-create |

**Setup pattern:**

```python
# tests/e2e/conftest.py — shared fixture
@pytest.fixture
async def e2e_client():
    """Real FastAPI app with lifespan (MCP subprocess starts)."""
    async with LifespanManager(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client
```

---

## Coverage Map

| Module | Tests | Type |
|--------|-------|------|
| `services/chat.py` | 14–21 | unit |
| `core/auth.py`, `validators.py` | 5–11 | unit |
| `core/exceptions.py`, `config.py` | 12–13 | unit |
| `api/routes/chat.py` | 47–51 | api |
| `api/routes/sessions.py` | 52–55 | api |
| `api/routes/health.py` | 46 | api |
| `mcp/tools/*` | 29–40 | unit |
| `services/session.py`, `caching/redis.py` | 22–26, 61 | unit + integration |
| `services/mcp_client.py` | 27–28, 56 | unit + integration |
| `services/llm/*` | 41–43 | unit |
| `services/embedding/*`, `reranker/*` | 44–45 | unit (slow) |
| `db/neo4j.py` | 57–58 | integration |
| `db/postgresql.py` | 59–60 | integration |
| `models/*` | 1–4 | unit |
| `main.py` | 62 | integration |
| Full stack (chat + sessions) | 63–65 | e2e |

**Not tested (by design):** `middleware/`, `services/llm/gemini.py`, `services/llm/huggingface.py`, `services/caching/base.py`, ABC base classes, `mcp/tools/retrieval.get_all_nodes` (broken path).

---

## Implementation Order

1. `conftest.py` + fakes
2. `test_chat_service.py` — core pipeline
3. `test_core.py` — auth + validators
4. `test_api/` — HTTP contract
5. `test_mcp_tools.py` — tool logic
6. `test_session.py` — session/cache
7. `test_models.py`, `test_llm.py`, `test_models_ml.py` — quick wins
8. `tests/integration/` — containers
9. `tests/e2e/` — full-stack smoke last

---

## Notes

- All unit/API/E2E tests use `MOCK_LLM=true`; no OpenRouter calls in CI.
- Integration and E2E tests need env vars for test Neo4j, Redis, and Supabase instances.
- E2E tests run separately from the PR coverage gate (slower, require containers).
- Parametrize exception handler test (#13) to cover `GuardrailRejected`, `ForbiddenException`, `KGRetrievalException`, `LLMError`, `DatabaseError` in one test function.
- E2E test #65 covers session auto-create; no extension needed on API test #47.
