import asyncio
import json
import os
from typing import Dict

from app.core.config import get_settings
from app.mcp.prompts.guardrail_prompt import GUARDRAIL_PROMPT

def register(mcp):
    @mcp.tool()
    async def scope_check(query: str, repo_context: str = "") -> Dict[str, str]:
        """Call the guardrail prompt on the MCP server and parse its JSON output.

        The guardrail prompt returns a plain-text JSON object like:
            { "decision": "ALLOWED" | "REJECTED", "reason": "..." }

        We call the LLM directly (not via MCP tool) because the guardrail
        prompt is registered as an MCP *prompt*, not a *tool*.  We use
        mcp.get_prompt() to retrieve the rendered prompt string, then
        call the LLM ourselves so we can parse the JSON.

        Args:
            mcp: Connected MCPClient.
            query: The raw user query to screen.

        Returns:
            Dict with keys ``decision`` (str) and ``reason`` (str).
            Falls back to REJECTED if the LLM output cannot be parsed,
            so guardrail failures do not allow off-scope queries through.
        """
        try:
            context_line = f"\n\nREPOSITORY CONTEXT (brief summary):\n{repo_context}" if repo_context else ""
            prompt_text = GUARDRAIL_PROMPT.format(query=query) + context_line

            llm = get_settings().get_llm()
            timeout_sec = float(os.getenv("GUARDRAIL_TIMEOUT_SEC", "8"))

            # Run the blocking LLM call off the event loop and enforce a timeout.
            raw: str = await asyncio.wait_for(
                asyncio.to_thread(llm.call_json, prompt_text),
                timeout=timeout_sec,
            )

            raw = raw.strip().removeprefix("```json").removesuffix("```").strip()

            # Extract the first JSON object to avoid extra text or analysis.
            start = raw.find("{")
            end = raw.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise json.JSONDecodeError("No JSON object found", raw, 0)

            return json.loads(raw[start : end + 1])

        except (asyncio.TimeoutError, json.JSONDecodeError, IndexError, Exception):
            return {"decision": "REJECTED", "reason": "Guardrail parse error — defaulting to REJECTED."}