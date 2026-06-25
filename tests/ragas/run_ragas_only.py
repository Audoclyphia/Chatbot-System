"""
run_ragas_only.py
-----------------
Standalone RAGAS scorer that reads the pre_eval_dump.csv produced by
evaluate_pipeline.py -- no chat pipeline, no MCP server, no credits spent
on generating responses again.

Root cause of the previous "output is incomplete due to max_tokens" error:
  - The RAGAS judge LLM had max_tokens=200 000 (from OpenRouter class defaults),
    causing models to hit their hard internal cap (4096-8192 tokens) mid-JSON
    and return a truncated response that RAGAS cannot parse.
  - Fix: pass max_tokens=1500 directly to llm_factory so the judge is told
    to stop early -- enough for all claims/verdicts, never hits a model cap.

Additional safety measures:
  - Contexts re-truncated to 800 chars x 3 nodes before scoring.
  - Responses capped at 2 000 chars (faithfulness over-generates on long answers).
  - raise_exceptions=False  -> per-row failures return NaN, run never crashes.
  - batch_size=4            -> avoids rate-limit spikes on OpenRouter free tier.
"""

import ast
import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from datasets import Dataset
from openai import OpenAI

# Load .env before any os.getenv() call -- this script has no app imports
# that would otherwise trigger config.py's load_dotenv().
load_dotenv()

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings as RagasHFEmbeddings

_SCRIPT_DIR = Path(__file__).parent

# Context budget for the RAGAS judge
_MAX_NODE_CHARS     = 800   # chars per context chunk  (~200 tokens)
_MAX_CONTEXT_NODES  = 3     # chunks per sample        (3 x 200 = ~600 input tokens)
_MAX_RESPONSE_CHARS = 2000  # cap answer length        (~500 tokens)


def _parse_contexts(raw: str) -> list[str]:
    """
    Convert the string-repr of a Python list stored in CSV back to a real list,
    then apply the tighter budget caps.

    pre_eval_dump stores contexts as  str(['text1', 'text2', ...]).
    ast.literal_eval safely reconstructs the list without eval().
    """
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(c)[:_MAX_NODE_CHARS] for c in parsed[:_MAX_CONTEXT_NODES]]
    except Exception:
        pass
    return [str(raw)[:_MAX_NODE_CHARS]]


def main():
    dump_path = _SCRIPT_DIR / "pre_eval_dump.csv"
    if not dump_path.exists():
        print(f"[ERROR] {dump_path} not found.")
        print("Run evaluate_pipeline.py first to collect responses, then re-run this script.")
        return

    df = pd.read_csv(dump_path)
    print(f"Loaded {len(df)} rows from {dump_path.name}")

    # Rebuild RAGAS dataset from the dump
    dataset = Dataset.from_dict({
        "user_input":         df["user_input"].tolist(),
        "response":           [str(r)[:_MAX_RESPONSE_CHARS] for r in df["response"].tolist()],
        "retrieved_contexts": [_parse_contexts(c) for c in df["retrieved_contexts"].tolist()],
        "reference":          df["reference"].tolist(),
    })

    # Judge LLM
    # llm_factory is the recommended RAGAS 0.4.x API.
    # max_tokens=1500 caps the judge OUTPUT -- enough for all claims/verdicts
    # without hitting any model's hard output cap mid-JSON.
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    openrouter_model   = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")

    openrouter_client = OpenAI(
        api_key=openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    eval_llm = llm_factory(openrouter_model, client=openrouter_client, max_tokens=1500)

    # Embeddings (local, no API cost)
    # RagasHFEmbeddings is ragas.embeddings.HuggingFaceEmbeddings -- the native
    # RAGAS 0.4.x wrapper, replacing the deprecated LangchainEmbeddingsWrapper.
    embedding_model_name = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    eval_embeddings = RagasHFEmbeddings(model=embedding_model_name)

    # Score
    print(f"\nScoring {len(df)} samples with RAGAS (judge: {openrouter_model})...")
    print("raise_exceptions=False -> per-row failures return NaN, run continues.\n")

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
        raise_exceptions=False,  # never crash the full run on a single bad row
        batch_size=4,            # stay within OpenRouter rate limits
    )

    print("\n================ Evaluation Results ================")
    print(result)
    print("====================================================")

    output_path = _SCRIPT_DIR / "ragas_evaluation_results.csv"
    result.to_pandas().to_csv(output_path, index=False)
    print(f"Saved detailed results -> {output_path}")


if __name__ == "__main__":
    main()
