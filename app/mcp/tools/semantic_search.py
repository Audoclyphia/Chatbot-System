from typing import Dict, Any
from app.core.config import Settings

def register(mcp):
    @mcp.tool()
    def vector_search(query_text: str, top_k: int = 5) -> Dict[str, Any]:
        try:
            model = Settings.get_embed_model()
            vector = model.encode(query_text) 
            kg = Settings.get_knowledge_graph()

            result = kg.kg.query( 
                """
                CALL db.index.vector.queryNodes('kg_text_embedding_vector_idx', $topK, $vec)
                YIELD node, score
                RETURN node.uri AS uri, node.name AS name, score, node.summary_purpose AS summary
                ORDER BY score DESC
                """,
                params={"topK": top_k, "vec": vector},
            )
            return {
                "status": "pass",
                "query": query_text,
                "count": len(result),
                "results": [
                    {"uri": r["uri"], "name": r["name"], "score": round(r["score"], 4), "summary": r["summary"]}
                    for r in result[:top_k]
                ],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}