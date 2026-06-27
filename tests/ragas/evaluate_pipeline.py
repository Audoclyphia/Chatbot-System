import asyncio
import pandas as pd
import json
import os
from pathlib import Path
from openai import OpenAI
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from ragas.llms import llm_factory
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings

from app.services.chat import ChatService
from app.models.request import ChatRequest
from app.services.mcp_client import MCPClient

# ── Evaluation-mode stubs ─────────────────────────────────────────────────────
# These replace the real SessionService and PostgreSQLDB so that evaluation
# focuses solely on retrieval quality and LLM response — no Redis/PostgreSQL
# connections are made, no messages are stored, and no title-generation LLM
# calls are triggered.

class _NoOpSessionService:
    """Satisfies ChatService's session interface without touching Redis."""
    async def get_session(self, *a, **kw):         return None
    async def get_history(self, *a, **kw):         return []
    async def rehydrate_session(self, *a, **kw):   pass
    async def add_turn(self, *a, **kw):            pass
    async def persist_session(self, *a, **kw):     pass
    async def set_session_title(self, *a, **kw):   pass

class _NoOpDB:
    """Satisfies ChatService's DB interface without touching PostgreSQL."""
    def get_session(self, *a, **kw):               return None
    def get_history_messages(self, *a, **kw):      return []
    def save_session(self, *a, **kw):              pass
    def save_message(self, *a, **kw):              pass

# ─────────────────────────────────────────────────────────────────────────────

# Per-node character budget.
_MAX_NODE_CHARS = 1200
# Max nodes per sample — richer context improves context_recall.
_MAX_CONTEXT_NODES = 8


async def evaluate_pipeline():
    print("Loading testset...")
    try:
        testset_df = pd.read_csv("testset.csv")
    except FileNotFoundError:
        print("testset.csv not found! Place the desired testset CSV at the project root named testset.csv.")
        return

    chat_service = ChatService()
    mcp_client = MCPClient()

    print("Connecting to MCP Server via Stdio...")
    await mcp_client.connect_stdio(
        command="python",
        args=["-m", "app.mcp.server"],
        env={**os.environ},
    )

    # No-op stubs: bypass Redis and PostgreSQL entirely during evaluation.
    # ChatService's session_id guard already skips title-generation and
    # persist_session when session_id is None — these stubs cover the remaining
    # add_turn / get_history calls so no connection errors bleed into output.
    session_service = _NoOpSessionService()
    db = _NoOpDB()

    results_data = {
        "user_input":         [],
        "response":           [],
        "retrieved_contexts": [],
        "reference":          [],
    }

    print(f"Evaluating {len(testset_df)} questions...")

    try:
        for index, row in testset_df.iterrows():
            question     = row["user_input"]
            ground_truth = row["reference"]

            print(f"\n[{index+1}/{len(testset_df)}] Q: {question}")

            request = ChatRequest(
                query=question,
                user_id="4f23a799-61e4-4c36-b295-5efa8d2b63ff",
                project_id="3e98aff8-18b8-4514-84d5-30dae5f1012a",
                repo_id="Marcelino-10/test",
                think=False,        # no reranking — evaluates raw semantic search only
                return_context=True,
                # session_id intentionally omitted → ChatService skips all
                # session history / title-generation / persist logic automatically
            )

            full_answer = ""
            contexts: list[str] = []

            try:
                async for chunk in chat_service.chat(request, mcp_client, session_service, db):
                    print(f"  CHUNK type={getattr(chunk, 'type', None)} | {str(getattr(chunk, 'content', ''))[:80]}")

                    if chunk.type == "context":
                        context_data = json.loads(chunk.content)

                        # Use only the semantic-search retrieved nodes (pre-reranking).
                        # so this evaluation targets retrieval quality in isolation.
                        raw_nodes = context_data.get("retrieved_nodes") or []

                        contexts = []
                        for node in raw_nodes[:_MAX_CONTEXT_NODES]:
                            if isinstance(node, dict):
                                # Combine summary + code so RAGAS has the full picture
                                # for both context_recall and context_precision.
                                parts = []
                                name    = node.get("name")
                                kind    = node.get("kind")
                                summary = node.get("summary_purpose")
                                code    = node.get("code_snippet")
                                text    = node.get("text")

                                if name and kind:
                                    parts.append(f"{kind}: {name}")
                                if summary:
                                    parts.append(summary)
                                if code:
                                    parts.append(code)
                                if not parts and text:
                                    parts.append(text)

                                combined = "\n".join(parts)
                                if combined:
                                    contexts.append(combined[:_MAX_NODE_CHARS])
                            else:
                                contexts.append(str(node)[:_MAX_NODE_CHARS])

                    elif chunk.type == "text":
                        full_answer += chunk.content

            except Exception as e:
                print(f"  ⚠️  Error during chat generation: {e}")
                full_answer = "Error generating answer"

            if not contexts:
                print("  ⚠️  Warning: No context retrieved — appending placeholder.")
                contexts = ["No code context was retrieved for this query."]

            results_data["user_input"].append(question)
            results_data["response"].append(full_answer)
            results_data["retrieved_contexts"].append(contexts)
            results_data["reference"].append(ground_truth)

    finally:
        print("\nSafely disconnecting MCP Client...")
        for _method_name in ["disconnect", "close"]:
            if hasattr(mcp_client, _method_name):
                _m = getattr(mcp_client, _method_name)
                if asyncio.iscoroutinefunction(_m):
                    await _m()
                    break

    # ── Pre-RAGAS data dump ───────────────────────────────────────────────────
    # Save collected answers + contexts BEFORE scoring so a RAGAS crash does not
    # lose the data you already spent credits generating.
    _script_dir   = Path(__file__).parent
    pre_eval_path = _script_dir / "pre_eval_dump.csv"
    pd.DataFrame({
        "user_input":         results_data["user_input"],
        "response":           results_data["response"],
        "retrieved_contexts": [str(c) for c in results_data["retrieved_contexts"]],
        "reference":          results_data["reference"],
    }).to_csv(pre_eval_path, index=False)
    print(f"Pre-RAGAS data dump saved → {pre_eval_path}")

    # ── RAGAS scoring ─────────────────────────────────────────────────────────
    print("\nRunning RAGAS Evaluation...")
    dataset = Dataset.from_dict(results_data)

    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    openrouter_model   = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")

    openrouter_client = OpenAI(
        api_key=openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    eval_llm = llm_factory(openrouter_model, client=openrouter_client)

    embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    lc_eval_embeddings   = HuggingFaceEmbeddings(model_name=embedding_model_name)
    eval_embeddings      = LangchainEmbeddingsWrapper(lc_eval_embeddings)

    result = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )

    print("\n================ Evaluation Results ================")
    print(result)
    print("====================================================")

    output_path = _script_dir / "ragas_evaluation_results.csv"
    result.to_pandas().to_csv(output_path, index=False)
    print(f"Saved detailed results → {output_path}")


if __name__ == "__main__":
    asyncio.run(evaluate_pipeline())