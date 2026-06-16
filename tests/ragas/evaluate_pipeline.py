import asyncio
import pandas as pd
import json
import os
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
from app.services.session import SessionService
from app.db.relational_db.postgresql import PostgreSQLDB

async def evaluate_pipeline():
    print("Loading testset...")
    try:
        testset_df = pd.read_csv("testset.csv")
    except FileNotFoundError:
        print("testset.csv not found! Please run generate_ragas_testset.py first.")
        return

    chat_service = ChatService()
    mcp_client = MCPClient()
    
    print("Connecting to MCP Server via Stdio...")
    await mcp_client.connect_stdio(
        command="python",
        args=["-m", "app.mcp.server"],
        env={**os.environ},
    )
    
    session_service = SessionService()
    db = PostgreSQLDB()

    results_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    print(f"Evaluating {len(testset_df)} questions...")

    try:
        for index, row in testset_df.iterrows():
            # Fix: Extract strings using Ragas' updated column headers
            question = row["user_input"]
            ground_truth = row["reference"]
            
            print(f"[{index+1}/{len(testset_df)}] Q: {question}")

            request = ChatRequest(
                query=question,
                user_id="4f23a799-61e4-4c36-b295-5efa8d2b63ff",
                project_id="3e98aff8-18b8-4514-84d5-30dae5f1012a",
                repo_id="Marcelino-10/test",
                think=True,
                return_context=True
            )

            full_answer = ""
            contexts = []

            # try:
            #     async for chunk in chat_service.chat(request, mcp_client, session_service, db):
            #         if chunk.type == "context":
            #             context_data = json.loads(chunk.content)
            #             reranked_nodes = context_data.get("reranked_nodes", [])
                        
            #             # Extract text snippets safely
            #             contexts = [
            #                 node.get("code_snippet") or node.get("summary_purpose") or str(node) 
            #                 for node in reranked_nodes
            #             ]
            #         elif chunk.type == "text":
            #             full_answer += chunk.content
            # except Exception as e:
            #     print(f"Error during chat generation: {e}")
            #     full_answer = "Error generating answer"

            try:
                async for chunk in chat_service.chat(request, mcp_client, session_service, db):
                    # DEBUG: Print chunk types and raw structures to your console
                    print(f"DEBUG CHUNK: type={getattr(chunk, 'type', None)} | content={getattr(chunk, 'content', '')[:100]}")

                    if chunk.type == "context":
                        context_data = json.loads(chunk.content)
                        
                        # Fallback key matching to safely intercept different naming schemas
                        reranked_nodes = (
                            context_data.get("reranked_nodes") or 
                            context_data.get("nodes") or 
                            context_data.get("context") or 
                            []
                        )
                        
                        # Extract string blocks defensively
                        contexts = []
                        for node in reranked_nodes:
                            if isinstance(node, dict):
                                text_snippet = node.get("code_snippet") or node.get("summary_purpose") or node.get("text")
                                if text_snippet:
                                    contexts.append(text_snippet)
                            else:
                                contexts.append(str(node))

                    elif chunk.type == "text":
                        full_answer += chunk.content
            except Exception as e:
                print(f"Error during chat generation: {e}")
                full_answer = "Error generating answer"

            # Fallback Validation Check: Prevents context metrics from absolute flatlining to 0
            if not contexts:
                print(f"  ⚠️ Warning: No context was extracted for this item. Appending structural fallback placeholder.")
                contexts = ["No code snippet context was successfully extracted from background system streams."]

            results_data["question"].append(question)
            results_data["answer"].append(full_answer)
            results_data["contexts"].append(contexts)
            results_data["ground_truth"].append(ground_truth)

    finally:
        # Fix: Ensure background tasks are cleanly disassembled to stop AnyIO panics on exit
        print("Safely disconnecting MCP Client channels...")
        for close_method in ["close", "disconnect"]:
            if hasattr(mcp_client, close_method):
                method = getattr(mcp_client, close_method)
                if asyncio.iscoroutinefunction(method):
                    await method()
                    break

    print("Running Ragas Evaluation Process...")
    dataset = Dataset.from_dict(results_data)
    
    # Judge LLM Setup
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    openrouter_model   = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")

    openrouter_client = OpenAI(
        api_key=openrouter_api_key,
        base_url="https://openrouter.ai/api/v1"
    )
    eval_llm = llm_factory(openrouter_model, client=openrouter_client)

    # Fix: Ensure judge embeddings cleanly possess the .embed_query function
    embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    lc_eval_embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    eval_embeddings = LangchainEmbeddingsWrapper(lc_eval_embeddings)

    result = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=eval_llm,
        embeddings=eval_embeddings
    )

    print("\n================ Evaluation Results ================")
    print(result)
    print("====================================================")
    
    df = result.to_pandas()
    df.to_csv("ragas_evaluation_results.csv", index=False)
    print("Saved detailed results to ragas_evaluation_results.csv")

if __name__ == "__main__":
    asyncio.run(evaluate_pipeline())