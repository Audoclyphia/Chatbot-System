from typing import List, Dict, Any
from app.models.internal import Node, NodeKind, SemanticSummary
from app.core.config import Settings, get_settings

def register(mcp):
    @mcp.tool()
    def rerank_nodes(query: str, candidate_uris: List[str], top_n: int = 5, repo_id: str = None) -> Dict[str, Any]:
        """Rerank a list of candidate nodes based on their relevance to the query using the CrossEncoderReranker.

        Args:
            query: The search query to rerank against.
            candidate_uris: List of node URIs to rerank.
            top_n: Number of top results to return (default 5).
            repo_id: Repository ID to restrict the search to.
        """
        try:
            reranker = get_settings().get_reranker()
            kg = get_settings().get_knowledge_graph()
            result = kg.query(
                    """
                    MATCH (n) WHERE n.uri IN $uris
                    RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                           n.file_path AS file_path,
                           n.summary_purpose AS summary_purpose,
                           n.summary_feature_domain AS summary_feature_domain,
                           n.code_snippet AS code_snippet
                    """,
                    params={"uris": candidate_uris, "repo_id": repo_id},
                )
            if not result:
                return {"status": "fail", "error": f"No nodes found for the provided URIs"}

            candidates = []
            skipped = []
            for r in result:
                # Skip nodes with missing required fields
                kind_val = r.get("kind") or r["kind"]
                if not kind_val or kind_val not in [e.value for e in NodeKind]:
                    skipped.append({"uri": r["uri"], "reason": f"invalid or missing kind: {kind_val}"})
                    continue

                summary = SemanticSummary(
                    purpose=r["summary_purpose"] or "",
                    feature_domain=r["summary_feature_domain"] or "",
                )
                node = Node(
                    uri=r["uri"],
                    name=r["name"],
                    kind=kind_val,
                    repo_id=repo_id,
                    file_path=r["file_path"] or "",
                    code_snippet=r["code_snippet"],
                    summary=summary,
                )
                candidates.append(node)

            if not candidates:
                return {"status": "fail", "error": "No valid candidates after filtering", "skipped": skipped}

            ranked = reranker.rerank(query, candidates, top_n=top_n)

            response = {
                "status": "pass",
                "query": query,
                "count": len(ranked),
                "results": [
                    {
                        "uri": node.uri,
                        "name": node.name,
                        "kind": node.kind.value if hasattr(node.kind, 'value') else str(node.kind),
                        "file_path": node.file_path,
                        "score": round(float(score), 4),
                        "summary_purpose": node.summary.purpose if node.summary else None,
                        "code_snippet": node.code_snippet,
                    }
                    for node, score in ranked
                ],
            }
            if skipped:
                response["skipped_nodes"] = skipped
            return response
        except Exception as e:
            return {"status": "fail", "error": str(e)}