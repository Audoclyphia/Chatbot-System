from typing import AsyncIterator, List, Dict, Any
import json
import asyncio

from app.services.mcp_client import MCPClient
from app.services.session import SessionService
from app.services.llm.base import LLMBase
from app.core.config import Settings, get_settings
from app.models.request import ChatRequest
from app.models.response import ChunkStream
from app.db.relational_db.postgresql import PostgreSQLDB
import logging
from app.core.exceptions import LLMError, KGRetrievalException, GuardrailRejected, ForbiddenException, DatabaseError

logger = logging.getLogger("chatbot.pipeline")

class ChatService:
    """Orchestrates the full chat pipeline.

    Pipeline (executed for every user message):
        1. Guardrail  — reject off-topic queries before spending any compute
        2. Semantic search  — embed query → Neo4j vector index top-K nodes
        3. Graph expansion  — widen candidate pool via KG relationships
        4. Conditional reranking  — CrossEncoder rerank when think=True
        5. Context assembly  — format nodes into an LLM-readable block
        6. Session history  — prepend prior turns to give the model memory
        7. Prompt build  — inject context + history into system_prompt template
        8. LLM stream  — yield token chunks as SSE-friendly ChunkStream objects
        9. Session save  — persist the completed turn for future history
    """
    def __init__(self, settings: Settings = None):
        self.settings = settings or get_settings()
        self.llm_model: LLMBase = self.settings.get_llm()

    async def chat(
        self,
        request: ChatRequest,
        mcp: MCPClient,
        session: SessionService,
        db: PostgreSQLDB
    ) -> AsyncIterator[ChunkStream]:
        """Run the full pipeline and yield streaming chunks.
        Args:
            request: Validated ChatRequest from the API layer.
                     Carries query, user_id, project_id, session_id,
                     and the ``think`` flag that controls reranking.
            mcp: A connected MCPClient instance used to call retrieval
                 and reranking tools on the MCP server.
            session: SessionService instance for reading / writing
                     conversation history.
            db: PostgreSQLDB instance for saving messages and sessions.
        Yields:
            ChunkStream objects with:
              - type="token"  — a partial LLM response chunk
              - type="done"   — signals end of stream (empty chunks field)
              - type="error"  — guardrail rejection or pipeline failure
        """
        full_response = ""

        # daily_usage = await usage_repo.get_daily_usage(request.user_id)
        # limit = 100
        # cost = 2 if request.think else 1
        # if daily_usage + cost > limit:
        #     yield ChunkStream(content="Daily quota exceeded.", type="error", error="Daily quota exceeded.")
        #     return

        is_first_turn = False

        try:
            # ── Step 0: Session History ────────────────────────────────────
            if request.session_id:
                session_data = await session.get_session(request.session_id)
                if session_data:
                    if session_data.get("user_id") != request.user_id:
                        raise ForbiddenException("Session does not belong to the authenticated user")
                else:
                    db_session = db.get_session(request.session_id)
                    if db_session and db_session.get("user_id") != request.user_id:
                        raise ForbiddenException("Session does not belong to the authenticated user")
                
                history: List[Dict[str, str]] = await session.get_history(
                    request.session_id,
                    limit_messages=self.settings.history_max_messages,
                )
                
                if not session_data or not history:
                    # Session expired or was deleted from Redis, rehydrate it
                    await session.rehydrate_session(
                        request.session_id,
                        request.user_id,
                        request.project_id,
                        db,
                        limit=self.settings.history_max_messages
                    )
                    try:
                        history = await session.get_history(
                            request.session_id,
                            limit_messages=self.settings.history_max_messages,
                        )
                    except Exception as e:
                        raise DatabaseError(f"Failed to rehydrate session history: {str(e)}")
            else:
                history = []
                logger.info("no_session_history", extra={"SessionId": request.session_id, "UserId": request.user_id})
            history_block: str = self._format_history(history)
            is_first_turn = not history

            retrieval_query = request.query

            # Get repo summary for guardrail context
            repo_context = ""
            if is_first_turn and request.repo_id and request.repo_id != "None":
                repo_summary = await mcp.call_tool(
                    "get_cluster_summaries",
                    {"repo_id": request.repo_id, "project_id": request.project_id}
                )
                if repo_summary.get("status") == "pass":
                    summaries = repo_summary.get("clusters", [])
                    repo_context = " ".join([s.get("summary", "")[:200] for s in summaries])
                    logger.info("repo_context_fetched", extra={"RepoId": request.repo_id, "Context_len": len(repo_context)})
                else:
                    logger.warning("failed_to_fetch_repo_context", extra={"RepoId": request.repo_id})

            # Run query reformulation and guardrail checks in parallel; they are independent.
            rewrite_result, guardrail = await asyncio.gather(
                mcp.call_tool(
                    "query_reformulator",
                    {
                        "query": request.query,
                        "history": history,
                        "max_turns": 5,
                    }
                ),
                mcp.call_tool(
                    "scope_check",
                    {
                        "query": request.query,
                        "repo_context": repo_context
                    }
                ),
            )

            retrieval_query = rewrite_result.get("rewritten_query", request.query)

            logger.info("guardrail_result", extra={"Decision": guardrail.get("decision")})

            if guardrail.get("decision") == "REJECTED":
                reason = guardrail.get("reason", "Query rejected.")
                yield ChunkStream(content=reason, type="text", error=reason)
                full_response = reason
                return
        
            # ── Step 3: Semantic Search ────────────────────────────────────
            try:
                search_result = await mcp.call_tool(
                    "vector_search",
                    {
                        "query_text": retrieval_query,
                        "top_k": 10,
                        "repo_id": request.repo_id,
                        "project_id": request.project_id
                    },
                )
            except Exception as e:
                raise KGRetrievalException(f"Knowledge graph retrieval failed: {str(e)}")

            logger.info("search_result_count", extra={"Count": len(search_result.get("results", []))})

            # ── Step 4: Graph Expansion ────────────────────────────────────
            candidate_uris: List[str] = self._extract_uris(search_result)

            # ── Step 5: Conditional Reranking ─────────────────────────────
            if request.think:
                expanded_uris:  List[str] = await self._expand_graph(mcp, candidate_uris, request)
                all_uris: List[str] = list(dict.fromkeys(candidate_uris + expanded_uris))
                
                rerank_result = await mcp.call_tool(
                    "rerank_nodes",
                    {
                        "query":          retrieval_query,
                        "candidate_uris": all_uris,
                        "top_n":          10,
                        "repo_id":        request.repo_id,
                    },
                )
                final_nodes: List[Dict[str, Any]] = rerank_result.get("results", [])
                logger.info("rerank_result_count", extra={"Count": len(final_nodes)})
            else:
                final_nodes = search_result.get("results", [])

            # ── Step 6: Context Assembly ───────────────────────────────────
            if not final_nodes:
                kg_context = "No relevant knowledge graph context was found."
            else:
                context_message = await mcp.call_tool("format_kg_context", {"nodes": final_nodes})
                kg_context: str = context_message.get("kg_context", "")

            # ── Step 6.5: Yield Intermediate Context for Evaluation ────────
            if getattr(request, 'return_context', False):
                context_data = {
                    "retrieved_nodes": search_result.get("results", []),
                    "reranked_nodes": final_nodes
                }
                yield ChunkStream(content=json.dumps(context_data), type="context", session_id=request.session_id)

            # ── Step 7: Prompt Build ───────────────────────────────────────
            full_query = f"{history_block}\n\n### CURRENT QUESTION:\n{request.query}" if history_block else retrieval_query
            prompt_messages = await mcp.get_prompt("system_prompt", {"kg_context": kg_context, "query": full_query})
            prompt: str = prompt_messages[0].content.text if prompt_messages else full_query

            # ── Step 8: LLM Streaming ─────────────────────────────────────
            try:
                async for chunk in self.llm_model.stream(prompt):
                    if chunk is None:
                        continue
                    full_response += chunk
                    yield ChunkStream(content=chunk, type="text", session_id=request.session_id)

                yield ChunkStream(content="", type="done", session_id=request.session_id)
                logger.info("chat_completed", extra={"Response_len": len(full_response), "SessionId": request.session_id, "UserId": request.user_id})
            except Exception as e:
                raise LLMError(f"LLM processing failed: {str(e)}")
        except Exception as e:
            err_msg = f"An error occurred while processing your request: {str(e)}"
            yield ChunkStream(content=err_msg, type="error", error=err_msg)

        finally:
            # ── Step 9: Save to Session ────────────────────────────────────
            async def save_task():
                await session.add_turn(request.session_id, request.query, full_response)
                if request.session_id:
                    try:
                        if is_first_turn:
                            title = await self._generate_title(request.query, full_response)
                            if title:
                                await session.set_session_title(request.session_id, title, db=db)
                        await session.persist_session(request.session_id, db)
                    except Exception:
                        logger.exception(
                            "failed_to_persist_session",
                            extra={"SessionId": request.session_id, "UserId": request.user_id},
                        )
            
            # Run the save task shielded from cancellation
            await asyncio.shield(save_task())
            
            # await usage_repo.increment_usage(request.user_id, cost)
            logger.info("session_updated", extra={"SessionId": request.session_id, "UserId": request.user_id})

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------

    @staticmethod
    async def _generate_title(query: str, answer: str, max_len: int = 80) -> str:
        prompt = (
            "Generate a concise chat title (3-7 words) based on the user's question and the assistant answer. "
            "Return JSON only: {\"title\": \"...\"}.\n\n"
            f"USER: {query}\nASSISTANT: {answer}"
        )
        try:
            llm = get_settings().get_llm()
            raw = await asyncio.to_thread(llm.call_json, prompt)
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise ValueError("No JSON object found")
            data = json.loads(raw[start : end + 1])
            title = str(data.get("title", "")).strip()
        except Exception:
            title = ""

        if not title:
            title = " ".join((query or "").split())

        title = " ".join(title.split())
        if len(title) <= max_len:
            return title
        return title[: max_len - 3].rstrip() + "..."

    @staticmethod
    def _extract_uris(search_result: Dict[str, Any]) -> List[str]:
        """
            Returns the uris of the extracted nodes
        """
        results = search_result.get("results", [])
        return [r["uri"] for r in results if r.get("uri")]

    async def _expand_graph(
        self,
        mcp: MCPClient,
        uris: List[str],
        request: ChatRequest,
    ) -> List[str]:
        """
            Fetch 1-hop neighbours for each URI and return a flat, deduplicated list.
        """
        seen = set(uris)
        expanded: List[str] = []

        try:
            result = await mcp.call_tool(
                "get_related_nodes",
                {"node_uris": uris, "repo_id": request.repo_id},
            )
            related_nodes = result.get("related_nodes", {})
            if isinstance(related_nodes, list):
                node_lists = [related_nodes]
            else:
                node_lists = related_nodes.values()

            for node_list in node_lists:
                for related in node_list:
                    related_uri = related.get("uri")
                    if related_uri and related_uri not in seen:
                        seen.add(related_uri)
                        expanded.append(related_uri)
        except Exception:
            pass

        return expanded

    @staticmethod
    def _format_history(history: List[Dict[str, str]]) -> str:
        """
            Render session history as a readable conversation block.
        """
        if not history:
            return ""

        lines = ["### CONVERSATION HISTORY:"]
        for turn in history:
            if "role" in turn and "content" in turn:
                role = turn.get("role", "").strip().lower()
                label = "User" if role == "user" else "Assistant" if role == "assistant" else role.title()
                lines.append(f"**{label}:** {turn.get('content', '')}")
            else:
                lines.append(f"**User:** {turn.get('query', '')}")
                lines.append(f"**Assistant:** {turn.get('response', '')}")
            lines.append("")
        return "\n".join(lines).rstrip()