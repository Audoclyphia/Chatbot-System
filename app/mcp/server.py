from mcp.server.fastmcp import FastMCP
import os

mcp = FastMCP("Chatbot MCP")

# Pre-load expensive resources to avoid first-call timeout
if os.getenv("PRELOAD_EMBEDDING_MODEL", "1") == "1":
    from app.core.config import get_settings
    get_settings().get_embed_model()
    get_settings().get_reranker()

# Register tools
from app.mcp.tools.embedding import register as register_embedding_tools
from app.mcp.tools.retrieval import register as register_kg_tools
from app.mcp.tools.reranker import register as register_reranker_tools
from app.mcp.tools.semantic_search import register as register_semantic_search_tools
from app.mcp.tools.cluster import register as register_cluster_tools
from app.mcp.tools.scope_check import register as register_scope_check_tools
from app.mcp.tools.query_reformulator import register as register_query_reformulator_tools
from app.mcp.tools.context_format import register as register_context_format_tools

register_embedding_tools(mcp)
register_reranker_tools(mcp)
register_kg_tools(mcp)
register_semantic_search_tools(mcp)
register_cluster_tools(mcp)
register_scope_check_tools(mcp)
register_query_reformulator_tools(mcp)
register_context_format_tools(mcp)

# Register prompts
from app.mcp.prompts.prompts import register as register_prompts
register_prompts(mcp)

if __name__ == "__main__":
    mcp.run() 