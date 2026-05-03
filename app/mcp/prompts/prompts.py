from app.mcp.prompts.guardrail_prompt import GUARDRAIL_PROMPT
from app.mcp.prompts.system_prompt import SYSTEM_PROMPT
from typing import List


def register(mcp):
    """Register all prompts on the MCP server instance."""
    @mcp.prompt()
    def guardrail_prompt(query: str) -> str:
        return GUARDRAIL_PROMPT(query=query)

    @mcp.prompt()
    def system_prompt(kg_context: str, query: str) -> str:
        return SYSTEM_PROMPT(kg_context=kg_context, query=query)

    @mcp.prompt()
    def context_prompt(nodes: List[dict]) -> str:
        return 