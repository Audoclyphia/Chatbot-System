from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Chatbot MCP")

# Pre-load expensive resources to avoid first-call timeout
# from app.core.config import Settings
# Settings().get_embed_model()

# Register tools
from app.mcp.tools.embedding import register as register_embedding_tools
from app.mcp.tools.retrieval import register as register_kg_tools
from app.mcp.tools.reranker import register as register_reranker_tools
from app.mcp.tools.semantic_search import register as register_semantic_search_tools
from app.mcp.tools.cluster import register as register_cluster_tools

register_embedding_tools(mcp)
register_reranker_tools(mcp)
register_kg_tools(mcp)
register_semantic_search_tools(mcp)
register_cluster_tools(mcp)

# Register prompts
from app.mcp.prompts.prompts import register as register_prompts
register_prompts(mcp)

if __name__ == "__main__":
    mcp.run() 