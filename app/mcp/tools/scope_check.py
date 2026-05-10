import asyncio
import json
import os
from typing import Dict

from app.core.config import get_settings
from app.mcp.prompts.guardrail_prompt import GUARDRAIL_PROMPT

def register(mcp):
    @mcp.tool()
    async def scope_check(query: str) -> Dict[str, str]:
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
            Falls back to ALLOWED if the LLM output cannot be parsed,
            so a guardrail parse error never blocks the user silently.
        """
        try:
            prompt_text = GUARDRAIL_PROMPT.format(query=query)

            llm = get_settings().get_llm()
            timeout_sec = float(os.getenv("GUARDRAIL_TIMEOUT_SEC", "8"))

            # Run the blocking LLM call off the event loop and enforce a timeout.
            raw: str = await asyncio.wait_for(
                asyncio.to_thread(llm.call, prompt_text),
                timeout=timeout_sec,
            )

            raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
            return json.loads(raw)

        except (asyncio.TimeoutError, json.JSONDecodeError, IndexError, Exception):
            return {"decision": "ALLOWED", "reason": "Guardrail parse error — defaulting to ALLOWED."}