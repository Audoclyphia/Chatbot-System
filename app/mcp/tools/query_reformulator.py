import json
from typing import List, Dict, Any, Optional
from app.core.config import get_settings


# QUERY_REWRITE_PROMPT = """
# You are a query rewriting assistant for a retrieval-augmented generation system.

# Your task is to rewrite the user's current question into a clear, standalone search query.

# The rewritten query will be used for semantic search and knowledge graph retrieval.

# Rules:
# 1. Use the conversation history only to resolve references in the current question.
# 2. Replace vague references such as "it", "this", "that", "they", "them", "he", "she", "there", "the project", "the client", "the issue", "the company", or "the document" with the specific entity they refer to.
# 3. Preserve the user's original intent.
# 4. Do not answer the question.
# 5. Do not add facts that are not present in the conversation history or current question.
# 6. If the current question is already standalone, return it unchanged.
# 7. Keep the rewritten query concise.
# 8. Return valid JSON only.
# 9. Do not include markdown, code fences, or explanations.

# Return exactly this JSON structure:

# {{
#   "rewritten_query": "standalone retrieval query"
# }}

# Conversation history:
# {history}

# Current question:
# {query}
# """.strip()

QUERY_REWRITE_PROMPT = """
You are an expert Retrieval Engineer and Semantic Search Specialist.

Your task is to transform the user's input into an optimized search query.

### REFORMULATION STRATEGY:
1. **Reference Resolution:** Use the conversation history to replace all pronouns (it, they, that, the issue) with the specific entities they refer to.
2. **De-noising:** Strip away conversational filler ("can you tell me," "I was wondering," "please search for").
3. **Query Expansion:** If the query is short, add 2-3 relevant technical synonyms or related keywords to improve semantic overlap.
4. **Statement Transformation (HyDE):** Convert questions into descriptive statements. Semantic search often performs better when the query looks like the 'answer' or a 'documentation heading' rather than a question.
5. **Domain Grounding:** If the history indicates a specific technical domain (e.g., Java Spring Boot, React, Unit Testing), ensure the rewritten query includes these context markers.

### CONSTRAINTS:
- Do not answer the question.
- Do not invent facts—only use what is provided in the history or query.
- If no history is provided, focus on expansion and de-noising.
- Output valid JSON only.

### INPUT:
Conversation history:
{history}

Current question:
{query}

### OUTPUT FORMAT:
{{
  "rewritten_query": "The optimized standalone statement"
}}
""".strip()

def format_history(history: Optional[List[Dict[str, str]]] = None, max_turns: int = 5) -> str:
    """
    Format conversation history for the query rewrite prompt.
    """
    if not history:
        return "No previous conversation history."

    recent_history = history[-max_turns:]
    lines = []

    for turn in recent_history:
        if "role" in turn and "content" in turn:
            role = turn.get("role", "").strip().lower()
            label = "User" if role == "user" else "Assistant" if role == "assistant" else role.title()
            content = turn.get("content", "")
            if content:
                lines.append(f"{label}: {content}")
        else:
            user_message = turn.get("query", "")
            assistant_message = turn.get("response", "")

            if user_message:
                lines.append(f"User: {user_message}")
            if assistant_message:
                lines.append(f"Assistant: {assistant_message}")

    return "\n".join(lines)


def _extract_json_object(text: str) -> Dict[str, Any]:
    """
    Safely extract a JSON object from LLM output.
    Handles cases where the model accidentally adds extra text.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        json_text = text[start:end + 1]
        return json.loads(json_text)

    raise ValueError("No valid JSON object found in LLM response.")


def register(mcp):
    @mcp.tool()
    async def query_reformulator(
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_turns: int = 5,
    ) -> Dict[str, Any]:
        """
        Reformulate a user query into a standalone retrieval query.
        """
        try:
            settings = get_settings()
            llm = settings.get_llm()

            formatted_history = format_history(history, max_turns=max_turns)

            prompt = QUERY_REWRITE_PROMPT.format(
                history=formatted_history,
                query=query,
            )

            raw_output = llm.call(prompt)

            if not raw_output or not raw_output.strip():
                return {
                    "status": "success",
                    "rewritten_query": query,
                    "changed": False,
                    "reason": "LLM returned empty output. Falling back to original query.",
                }

            try:
                parsed = _extract_json_object(raw_output)
                rewritten_query = parsed.get("rewritten_query", "").strip()
            except Exception:
                rewritten_query = raw_output.strip()

            if not rewritten_query:
                rewritten_query = query

            return {
                "status": "success",
                "rewritten_query": rewritten_query,
                "changed": rewritten_query != query,
            }

        except Exception as e:
            return {
                "status": "fail",
                "rewritten_query": query,
                "error": str(e),
            }