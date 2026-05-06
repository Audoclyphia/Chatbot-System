# Chat System — Implementation Plan

## Overview

This system is a **KG-backed code-investigation chatbot**. It exposes a FastAPI HTTP API that receives a user query, runs a **semantic retrieval pipeline** against a Neo4j Knowledge Graph, reranks context based on user intent (think mode), assembles a prompt, and streams back an LLM response via Server-Sent Events (SSE).

The MCP (Model Context Protocol) layer acts as the **retrieval & tool bus**: the FastAPI `ChatService` connects to the MCP server as a client, calls tools (semantic search, graph expansion, reranking), assembles context, and then calls the LLM directly.

---

## System Architecture — How It All Connects

```
User Request (HTTP POST /chat/stream)
        │
        ▼
┌──────────────────┐
│  FastAPI App     │  ← app/main.py (bootstrap)
│  /chat/stream    │  ← app/api/routes/chat.py
└────────┬─────────┘
         │ ChatRequest { query, user_id, project_id, session_id, think: bool }
         ▼
┌──────────────────────────────────────────────┐
│              ChatService                     │  ← app/services/chat.py
│                                              │
│  1. Guardrail check (LLM call)              │
│  2. MCP tool: semantic_search / cluster     │
│  3. MCP tool: get_related_nodes (graph exp) │
│  4. [if think=True] MCP tool: rerank_nodes │
│  5. Format context string                   │
│  6. MCP prompt: system_prompt               │
│  7. LLM.stream() → SSE chunks              │
└──────────────────────────────────────────────┘
         │                     │
         ▼                     ▼
┌─────────────────┐   ┌──────────────────────┐
│   MCP Server    │   │   LLM (OpenRouter)   │
│  (FastMCP)      │   │   llm.stream(prompt) │
│  tools:         │   └──────────────────────┘
│  - vector_search│
│  - get_related  │
│  - rerank_nodes │
│  prompts:       │
│  - system_prompt│
│  - guardrail    │
└─────────────────┘
         │
         ▼
┌──────────────────────────────┐
│  Neo4j Knowledge Graph       │
│  (Aura cloud instance)       │
│  Vector index: text_embedding│
└──────────────────────────────┘
```

---

## Complete Chat Pipeline (Step-by-Step Flow)

```
Step 1 │ API receives ChatRequest { query, user_id, project_id, session_id, think }
       │
Step 2 │ GUARDRAIL — call LLM with guardrail_prompt(query)
       │   → decision: ALLOWED / REJECTED
       │   → if REJECTED: return 400 with reason
       │
Step 3 │ SEMANTIC SEARCH — embed query + Neo4j vector search
       │   → top_k nodes (uri, name, score, summary)
       │   → tool: vector_search(query, top_k=10)
       │
Step 4 │ GRAPH EXPANSION — get related nodes for each top result
       │   → for each uri in top_k: get_related_nodes(uri)
       │   → merge + deduplicate → candidate pool
       │
Step 5 │ [CONDITIONAL] RERANKING — only if think=True in request
       │   → rerank_nodes(query, candidate_uris, top_n=5)
       │   → CrossEncoder scores candidates against query
       │   → returns re-ordered top_n nodes
       │   if think=False:
       │   → skip reranking, use raw semantic search top results
       │
Step 6 │ CONTEXT ASSEMBLY — build the kg_context string
       │   → format nodes into structured text: uri, name, kind,
       │     file_path, summary, (code_snippet if available)
       │
Step 7 │ SESSION HISTORY — prepend last N messages from session store
       │   → session.get_history(session_id)
       │
Step 8 │ PROMPT BUILD — use system_prompt(kg_context, query)
       │   → returns the full LLM prompt string
       │
Step 9 │ LLM STREAMING — llm.stream(prompt) → yield SSE chunks
       │   → FastAPI StreamingResponse / EventSourceResponse
       │
Step 10│ SESSION SAVE — append (query, response) to session store
        → session.save_turn(session_id, query, response)
```

---

## Placeholder Audit & Refactor Recommendations

### 🔴 Empty Files (Need Full Implementation)

| File | Status | Purpose |
|------|--------|---------|
| `app/main.py` | **EMPTY** | FastAPI app factory + startup |
| `app/services/session.py` | **EMPTY** | In-memory / Redis session store |
| `app/mcp/prompts/context_prompt.py` | **EMPTY** | Context formatting template |
| `app/core/exceptions.py` | **EMPTY** | Custom HTTP exception classes |
| `app/core/security.py` | **EMPTY** | API key / JWT auth |
| `app/db/queries/retrieval_queries.py` | **EMPTY** | Centralized Cypher constants |
| `app/db/queries/project_queries.py` | **EMPTY** | Project Cypher constants |
| `app/middleware/logging.py` | **EMPTY** | Request logging middleware |
| `app/middleware/rate_limit.py` | **EMPTY** | Rate limiting middleware |

### 🟡 Skeleton Routes (Need Request/Response Wiring)

| File | Status | What's Missing |
|------|--------|----------------|
| `app/api/routes/chat.py` | Skeleton | Body parsing, ChatService call, SSE stream |
| `app/api/routes/sessions.py` | Skeleton | Session service calls |
| `app/api/routes/projects.py` | Skeleton | Project KG queries |
| `app/api/routes/health.py` | Partial | Detailed health check (DB ping) |
| `app/api/router.py` | Partial | Wrong import path (`routes.chat` vs `app.api.routes.chat`) |

### 🟡 Partial Services (Logic Missing)

| File | Status | What's Missing |
|------|--------|----------------|
| `app/services/chat.py` | Skeleton | The entire pipeline (steps 2–10) |
| `app/mcp/prompts/prompts.py` | Partial | `context_prompt` returns `None` |
| `app/services/llm/openrouter.py` | Complete | Needs `stream()` method added |

### 🟢 Solid / Ready-to-Use

| File | Status |
|------|--------|
| `app/db/knowledge_graph/neo4j.py` | ✅ Complete |
| `app/db/knowledge_graph/base.py` | ✅ Complete |
| `app/services/embedding/sentence_transformer.py` | ✅ Complete |
| `app/services/reranker/cross_encoder_reranker.py` | ✅ Complete |
| `app/mcp/tools/retrieval.py` | ✅ Complete |
| `app/mcp/tools/reranker.py` | ✅ Complete |
| `app/mcp/tools/cluster.py` | ✅ Complete |
| `app/mcp/tools/embedding.py` | ✅ Complete |
| `app/mcp/server.py` | ✅ Complete |
| `app/mcp/prompts/system_prompt.py` | ✅ Complete |
| `app/mcp/prompts/guardrail_prompt.py` | ✅ Complete |
| `app/core/config.py` | ✅ Complete |
| `app/models/internal.py` | ✅ Complete |
| `app/models/request.py` | Needs `think` field |
| `app/models/response.py` | Needs streaming chunk model |
| `app/services/mcp_client.py` | ✅ Complete |

### ⚠️ Refactor Recommendations

1. **`app/api/router.py` import path bug** — Line 2 imports `from routes import chat...` which will fail. Must be `from app.api.routes import chat, health, projects, sessions`.

2. **`KG_tools` static method bug in `retrieval.py`** — Methods like `get_all_nodes()` use `Settings.get_knowledge_graph()` but `Settings` is a class, not singleton. Should call `get_settings().get_knowledge_graph()`. Same issue exists in `cluster.py` (`Settings.get_embedding_model()` — wrong method name, should be `get_embed_model()`).

3. **`semantic_search.py` is a duplicate** — `mcp/tools/semantic_search.py:vector_search` is identical to `mcp/tools/retrieval.py:kg_vector_search`. Recommend removing `semantic_search.py` tool file and using the one in `retrieval.py` to avoid confusion and double tool registration.

4. **`ChatRequest` model is missing the `think` field** — Must add `think: bool = False` to `app/models/request.py`.

5. **`LLMBase` has no `stream()` method** — For SSE streaming, add an abstract `stream(prompt)` to `LLMBase` and implement it in `OpenRouter` using `stream=True` with the OpenAI SDK.

6. **`app/mcp/prompts/prompts.py` — `context_prompt` returns `None`** — The function body is empty. Either implement or remove.

7. **Session management is fully missing** — `app/services/session.py` is empty. A simple in-memory dict is enough for Phase 1; Redis can replace it later.

8. **No `__init__.py` files** — Verify `__init__.py` exists in all packages (may cause import errors without them).

---

## Proposed Changes — Phase by Phase

---

### Phase 1 — Bootstrap & Wiring (Get the Server Running)

#### [MODIFY] [main.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/main.py)
- Create the FastAPI app with `lifespan` context manager
- Include the API router (`app.api.router`)
- Add CORS middleware
- Add logging and rate-limit middleware (stubs initially)

#### [MODIFY] [router.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/api/router.py)
- Fix import paths to use `app.api.routes.*`
- Add API prefix (e.g. `/api/v1`)

#### [MODIFY] [exceptions.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/core/exceptions.py)
- Add `GuardrailRejected`, `KGRetrievalError`, `LLMError`, `SessionNotFound`
- Register exception handlers in `main.py`

---

### Phase 2 — Models (Request/Response Schema)

#### [MODIFY] [request.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/models/request.py)
- Add `think: bool = False` field to `ChatRequest`
- Add `top_k: int = 10` optional field

#### [MODIFY] [response.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/models/response.py)
- Add `StreamChunk` model: `{ type: "token"|"done"|"error", content: str }`
- Add `ChatResponse` for non-streaming responses
- Add `GuardrailResponse` model

---

### Phase 3 — Session Service

#### [MODIFY] [session.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/services/session.py)
- Implement `SessionService` with in-memory dict (Phase 1) 
- Methods: `create_session()`, `get_history(session_id)`, `add_turn(session_id, user_msg, assistant_msg)`, `delete_session(session_id)`, `get_session(session_id)`
- Each session stores: `{ id, user_id, project_id, created_at, turns: [{query, response, timestamp}] }`

---

### Phase 4 — LLM Streaming

#### [MODIFY] [base.py — LLM](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/services/llm/base.py)
- Add abstract method `stream(prompt: str) -> Iterator[str]`

#### [MODIFY] [openrouter.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/services/llm/openrouter.py)
- Implement `stream(prompt)` using OpenAI SDK with `stream=True`
- Yield text delta chunks from `response.choices[0].delta.content`

---

### Phase 5 — Prompts (Context Formatting)

#### [MODIFY] [context_prompt.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/mcp/prompts/context_prompt.py)
- Implement `format_kg_context(nodes: list[dict]) -> str`
- Each node formatted as:
  ```
  [NodeKind] name (file_path)
  Summary: <purpose>
  Domain: <feature_domain>
  ---
  ```
- Used by `ChatService` to build `kg_context` string

#### [MODIFY] [prompts.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/mcp/prompts/prompts.py)
- Fix `context_prompt()` — implement or remove the empty stub
- Register `context_prompt` as `format_kg_context` with node list argument

#### [MODIFY] [system_prompt.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/mcp/prompts/system_prompt.py)
- Convert from f-string template to a proper callable `SYSTEM_PROMPT(kg_context, query)` 
  (already done — just verify the callable signature works correctly with MCP)

---

### Phase 6 — Core: ChatService Pipeline

#### [MODIFY] [chat.py — service](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/services/chat.py)
This is the **most critical file**. Implement the full pipeline:

```python
class ChatService:
    async def stream_chat(
        self,
        request: ChatRequest,
        mcp: MCPClient,
        session: SessionService,
    ) -> AsyncIterator[str]:

        # Step 1: Guardrail
        guardrail_result = await self._check_guardrail(mcp, request.query)
        if guardrail_result["decision"] == "REJECTED":
            yield format_sse("error", guardrail_result["reason"])
            return

        # Step 2: Semantic Search
        search_results = await mcp.call_tool("vector_search", {
            "query_text": request.query,
            "top_k": request.top_k or 10
        })

        # Step 3: Graph Expansion
        candidate_uris = self._extract_uris(search_results)
        expanded = await self._expand_graph(mcp, candidate_uris)
        all_uris = list(dict.fromkeys(candidate_uris + expanded))

        # Step 4: Conditional Reranking
        if request.think:
            ranked = await mcp.call_tool("rerank_nodes", {
                "query": request.query,
                "candidate_uris": all_uris,
                "top_n": 5
            })
            final_nodes = ranked["results"]
        else:
            final_nodes = search_results["results"][:5]

        # Step 5: Context Assembly
        kg_context = format_kg_context(final_nodes)

        # Step 6: Session History
        history = session.get_history(request.session_id)

        # Step 7: Prompt Build
        prompt = SYSTEM_PROMPT(kg_context=kg_context, query=request.query)

        # Step 8: Stream LLM Response
        full_response = ""
        async for chunk in self.llm_model.stream(prompt):
            full_response += chunk
            yield format_sse("token", chunk)

        # Step 9: Save to Session
        session.add_turn(request.session_id, request.query, full_response)
        yield format_sse("done", "")
```

---

### Phase 7 — API Routes

#### [MODIFY] [chat.py — route](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/api/routes/chat.py)
- `POST /chat/stream` accepts `ChatRequest` body
- Returns `StreamingResponse` with `text/event-stream` content type
- Injects `ChatService`, `MCPClient`, `SessionService` via FastAPI `Depends`
- `GET /chat/session/{session_id}/history` → returns session turns
- `DELETE /chat/session/{session_id}` → deletes session

#### [MODIFY] [sessions.py — route](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/api/routes/sessions.py)
- `POST /sessions/` → create a new session, return `session_id`
- `GET /sessions/{session_id}` → get session details
- `GET /sessions/user/{user_id}` → list sessions for user

#### [MODIFY] [projects.py — route](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/api/routes/projects.py)
- `GET /projects/` → list all projects from KG (`get_all_repo_ids`)
- `GET /projects/{project_id}` → get project detail

#### [MODIFY] [health.py — route](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/api/routes/health.py)
- `GET /health/detailed` → ping Neo4j + check LLM config → real status

---

### Phase 8 — Retrieval Queries Centralization

#### [MODIFY] [retrieval_queries.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/db/queries/retrieval_queries.py)
- Extract all inline Cypher strings from `mcp/tools/retrieval.py` and `cluster.py` into named constants:
  - `VECTOR_SEARCH_QUERY`
  - `GET_NODE_DETAILS_QUERY`
  - `GET_NODE_CODE_QUERY`
  - `GET_RELATED_NODES_QUERY`
  - `CLUSTER_SEARCH_QUERY`

#### [MODIFY] [project_queries.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/db/queries/project_queries.py)
- Add `GET_ALL_PROJECTS_QUERY`, `GET_PROJECT_REPOS_QUERY`

---

### Phase 9 — Fix Known Bugs

#### [MODIFY] [retrieval.py — tools](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/mcp/tools/retrieval.py)
- Replace `Settings.get_knowledge_graph()` → `get_settings().get_knowledge_graph()`
- Replace `Settings.get_embed_model()` → `get_settings().get_embed_model()`
- Import `get_settings` from `app.core.config`

#### [MODIFY] [cluster.py — tools](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/mcp/tools/cluster.py)
- Replace `Settings.get_embedding_model()` → `get_settings().get_embed_model()`
- Replace all `Settings.*` calls → `get_settings().*`

#### [MODIFY] [semantic_search.py — tools](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/mcp/tools/semantic_search.py)
- **Recommendation**: Remove this file entirely (duplicate of `retrieval.py:kg_vector_search`)
- Update `mcp/server.py` to remove the `register_semantic_search_tools` import

---

### Phase 10 — Middleware & Security

#### [MODIFY] [logging.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/middleware/logging.py)
- Add `RequestLoggingMiddleware` (log method, path, status, duration)

#### [MODIFY] [rate_limit.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/middleware/rate_limit.py)
- Add simple in-memory rate limiter (N requests per minute per IP)

#### [MODIFY] [security.py](file:///e:/FCAI/GP/ChatbotSystem/Chatbot-System/app/core/security.py)
- Add API key validation dependency `get_api_key()`
- Can be no-op for now; wire it into routes when ready

---

## How to Start the System

### Prerequisites
```powershell
# From the project root (already done by user):
.venv/scripts/activate
```

### Run the FastAPI API Server
```powershell
cd e:\FCAI\GP\ChatbotSystem\Chatbot-System
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Run the MCP Server (separate terminal, if using stdio mode)
```powershell
python -m app.mcp.server
```

### Connect MCP Client (SSE mode — both servers in one process)
When `ChatService` connects to MCP via SSE, the MCP server must be running as part of the FastAPI app or as a separate HTTP service. The cleanest approach for this system is:

**Option A (Recommended): Mount MCP over SSE inside FastAPI**
```python
# In main.py
from app.mcp.server import mcp
app = mcp.get_asgi_app()  # or mount on /mcp route
```

**Option B: Separate MCP process**
- Run `python -m app.mcp.server` on port 8001
- `MCPClient.connect_sse("http://localhost:8001/sse")`

---

## Task Checklist (Implementation Order)

- [ ] **T1** — Fix `app/api/router.py` import paths (5 min)
- [ ] **T2** — Implement `app/main.py` — FastAPI app factory with lifespan + router + CORS
- [ ] **T3** — Add `think: bool = False` to `app/models/request.py`
- [ ] **T4** — Add `StreamChunk` model to `app/models/response.py`
- [ ] **T5** — Implement `app/core/exceptions.py` — custom exception classes
- [ ] **T6** — Implement `app/services/session.py` — in-memory SessionService
- [ ] **T7** — Add `stream()` to `app/services/llm/base.py`
- [ ] **T8** — Implement `stream()` in `app/services/llm/openrouter.py`
- [ ] **T9** — Implement `app/mcp/prompts/context_prompt.py` — `format_kg_context()`
- [ ] **T10** — Fix `app/mcp/prompts/prompts.py` — remove empty `context_prompt` stub
- [ ] **T11** — Fix `Settings.*` calls in `mcp/tools/retrieval.py` (use `get_settings()`)
- [ ] **T12** — Fix `Settings.*` calls in `mcp/tools/cluster.py` (use `get_settings()`)
- [ ] **T13** — Remove duplicate `mcp/tools/semantic_search.py` + update `mcp/server.py`
- [ ] **T14** — Implement full `ChatService.stream_chat()` pipeline in `app/services/chat.py`
- [ ] **T15** — Wire `POST /chat/stream` route in `app/api/routes/chat.py` → SSE streaming
- [ ] **T16** — Wire `GET /chat/session/{id}/history` + `DELETE` routes
- [ ] **T17** — Wire `POST /sessions/` + GET routes in `app/api/routes/sessions.py`
- [ ] **T18** — Wire project routes in `app/api/routes/projects.py`
- [ ] **T19** — Implement detailed health check in `app/api/routes/health.py`
- [ ] **T20** — Populate `app/db/queries/retrieval_queries.py` with Cypher constants
- [ ] **T21** — Populate `app/db/queries/project_queries.py` with Cypher constants
- [ ] **T22** — Add `RequestLoggingMiddleware` in `app/middleware/logging.py`
- [ ] **T23** — Add `RateLimitMiddleware` in `app/middleware/rate_limit.py`
- [ ] **T24** — Add API key stub in `app/core/security.py`
- [ ] **T25** — End-to-end test: send a query, verify SSE stream returns KG-grounded answer

---

## Open Questions

> [!IMPORTANT]
> **MCP Transport Mode**: Do you want the MCP server running as a **separate process** (connected via SSE on a different port) or **embedded inside FastAPI** (same process, using `mcp.get_asgi_app()`)? This affects startup commands and deployment significantly.

> [!IMPORTANT]
> **Think Mode UX**: When `think=False`, reranking is skipped and raw semantic search top-5 is used. When `think=True`, the CrossEncoder reranker runs (slower, more accurate). Is this the intended behavior, or should `think` also change the LLM model (e.g., switch to a reasoning model)?

> [!IMPORTANT]
> **Session Storage**: Phase 1 uses an in-memory dict (lost on restart). Do you need persistence (Redis / Neo4j session nodes) for Phase 1, or is in-memory acceptable to start?

> [!WARNING]
> **`get_all_related_nodes` is called in `retrieval.py:get_related_nodes`** but this method does not exist on `KnowledgeGraphBase` (the abstract base only has `get_related_nodes`). This will crash at runtime. The call should be `kg.get_related_nodes(node_uri, relation_type)`.
