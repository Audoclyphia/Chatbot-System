from typing import Dict, Any, Optional
from app.core.config import get_settings

def register(mcp):
    @mcp.tool()
    def vector_search(
        query_text: str,
        top_k: int = 5,
        repo_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            settings = get_settings()
            model = settings.get_embed_model()
            vector = model.encode(query_text)
            kg = settings.get_knowledge_graph()

            
            # target project/repo.  fetch_k = top_k * 5 (min 50) ensures we
            # still get top_k relevant nodes even in a dense multi-tenant KG.
            fetch_k = max(top_k * 5, 50)

            # Build the WHERE clause based on what filters are provided.
            # repo_id == "all" means "don't restrict by repo" (show all repos
            # in the project).
            if repo_id and repo_id != "all":
                where_clause = "node.project_id = $project_id AND node.repo_id = $repo_id"
            else:
                where_clause = "node.project_id = $project_id"

            result = kg.query(
                f"""
                CALL db.index.vector.queryNodes('kg_text_embedding_vector_idx', $fetchK, $vec)
                YIELD node, score
                WHERE {where_clause}
                RETURN node.uri       AS uri,
                       node.name      AS name,
                       node.kind      AS kind,
                       node.file_path AS file_path,
                       score,
                       node.summary_purpose AS summary,
                       node.code_snippet    AS code_snippet
                ORDER BY score DESC
                """,
                params={
                    "fetchK":     fetch_k,
                    "vec":        vector,
                    "repo_id":    repo_id,
                    "project_id": project_id,
                },
            )
            return {
                "status":  "pass",
                "query":   query_text,
                "count":   len(result[:top_k]),
                "results": [
                    {
                        "uri":             r["uri"],
                        "name":            r["name"],
                        "kind":            r["kind"],
                        "file_path":       r["file_path"],
                        "score":           round(r["score"], 4),
                        "summary_purpose": r["summary"],
                        "code_snippet":    r["code_snippet"],
                    }
                    for r in result[:top_k]
                ],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}