# Session + Performance Review (May 20, 2026)

This report reviews current session persistence, caching, and request latency behavior, and outlines recommended fixes and optimizations.

## 1) Session persistence and frontend loading

### Current behavior (observed)
- Session creation is Redis-only: [Chatbot-System/app/services/session.py](Chatbot-System/app/services/session.py)
- Session listing APIs read from PostgreSQL: [Chatbot-System/app/api/routes/sessions.py](Chatbot-System/app/api/routes/sessions.py)
- Session history endpoint rejects if the session key is missing in Redis, even if it exists in DB: [Chatbot-System/app/api/routes/chat.py](Chatbot-System/app/api/routes/chat.py)
- Session titles are stored in Redis only; DB update is commented out: [Chatbot-System/app/services/session.py](Chatbot-System/app/services/session.py)

### Issues that explain the frontend behavior
- Newly created sessions are not visible to `/sessions/user` because they are not written to DB at creation time.
- If Redis expires or is cleared, `/chat/session/{id}/history` returns 404 even if DB has the session and messages.
- Titles are not persisted to DB, so listings that read from DB show no title or stale title.

### Recommended fixes (priority order)
1. **Persist a session record on create**
   - Create the DB record as soon as a session is created (or on the first message). This makes `/sessions/user` immediately consistent with the UI.
   - If you want to avoid empty sessions in DB, persist on first message and include a `status = "pending" | "active"` or delete empty sessions on a short inactivity timer.
2. **Make history retrieval resilient to Redis expiry**
   - In `/chat/session/{id}/history`, if Redis has no session key, fall back to DB session lookup and rehydrate Redis if needed.
3. **Persist title updates**
   - Update the DB title when a title is set so frontend lists are consistent.

### Design decision recommendation
- Store the session in DB first (or at first message) and treat Redis as a cache, not the source of truth.
- Keep TTL in Redis for cache eviction, but do not gate DB reads on Redis existence.

## 2) Performance bottlenecks and scalability

### Current pipeline steps that add latency
- Query reformulation (LLM)
- Guardrail check (LLM)
- Semantic search
- Graph expansion
- Reranking when `think = true`

Main pipeline: [Chatbot-System/app/services/chat.py](Chatbot-System/app/services/chat.py)

### Practical optimizations
1. **Fuse LLM calls**
   - Combine guardrail + query reformulation into a single LLM call to reduce round-trips.
2. **Skip reformulation for simple queries**
   - Apply a cheap heuristic (length, punctuation, or regex) to skip reformulation for short/direct queries.
3. **Cache semantic search results**
   - Cache the vector search results per `(repo_id, project_id, retrieval_query)` for a short TTL (e.g., 5-15 minutes).
4. **Limit reranking cost**
   - Lower `top_k` before rerank, or only rerank when the vector score distribution is flat.
5. **Batch MCP calls**
   - If possible, allow the MCP server to accept a single “retrieve + expand + rerank” request to reduce network hops.

### Scalability considerations
- **Horizontal scale** the API; keep Redis shared to preserve sessions across instances.
- **Separate MCP server** from the API deployment to scale retrieval and reranking independently.
- **Use async worker queues** for heavy steps (rerank or expansion) if latency tolerance allows.
- **Rate limit and circuit breakers** for LLM calls to protect the system under load.

## 3) Session history caching and redundant writes

### Current behavior (observed)
- Redis history stores every turn with a unique ID and later persists to DB by deduping message IDs.
- `persist_session()` still loads full Redis history and does a DB comparison each time.

### Issues
- Persisting all Redis history for every flush is inefficient, even with ID dedupe.
- If older DB rows have no `metadata.id`, dedupe fails and causes duplicates.

### Recommended fixes
1. **Store only new messages**
   - Track `last_persisted_message_id` (or timestamp) in Redis session metadata and persist only messages after that.
2. **Dirty flag**
   - Maintain a boolean `dirty` flag in Redis; only flush to DB when it is set.
3. **Persist on each turn (optional)**
   - If DB write cost is acceptable, write the two new messages immediately and skip full-history flushes.

### TTL and “session ends quickly”
- Redis TTL is refreshed only on `add_turn()` and `set_session_title()`.
- If the client does not send messages for a while, the TTL expires at the configured limit even if the session should remain active.

Recommended approach:
- Update a `last_activity` timestamp on every read/write and extend TTL on reads (history fetch) if the session is active.
- If you prefer TTL-based eviction, ensure the client periodically “touches” the session during long-lived UI activity.

---

## Summary of required changes
- Persist session record to DB on create or on first turn.
- Do not require Redis session existence when reading history; fallback to DB and rehydrate.
- Persist session titles to DB.
- Add a lightweight persistence strategy: dirty flag + last persisted pointer.
- Introduce caching for semantic search and reduce LLM call count.

If you want, I can implement these changes directly and update the tests accordingly.
