from typing import Any, Dict, List
from app.core.config import get_settings

class ClusterTools:
    def get_all_clusters() -> Dict[str, Any]:
        """Fetch all cluster nodes and their members."""
        try:
            kg = get_settings().get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (c:KGNode {kind: 'CLUSTER'})
                OPTIONAL MATCH (m:KGNode)-[:BELONGS_TO]->(c)
                RETURN c.uri AS cluster_uri, c.name AS cluster_name,
                       c.summary_feature_domain AS feature_domain,
                       collect(m.uri) AS member_uris,
                       size(collect(m.uri)) AS member_count
                ORDER BY member_count DESC
                """
            )
            return {
                "status": "pass",
                "count": len(result),
                "clusters": [
                    {
                        "uri": r["cluster_uri"],
                        "name": r["cluster_name"],
                        "feature_domain": r["feature_domain"],
                        "member_count": r["member_count"],
                        "member_uris": r["member_uris"]
                    }
                    for r in result
                ]
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    def evaluate_cluster_coherence(cluster_uri: str) -> Dict[str, Any]:
        """
        Evaluate semantic coherence within a cluster by measuring
        average pairwise similarity of member embeddings.
        """
        try:
            kg = get_settings().get_knowledge_graph()
            members = kg.kg.query(
                """
                MATCH (m:KGNode)-[:BELONGS_TO]->(c:KGNode {uri: $uri})
                WHERE m.text_embedding IS NOT NULL
                RETURN m.uri AS uri, m.name AS name, m.text_embedding AS embedding
                """,
                params={"uri": cluster_uri}
            )
            
            if len(members) < 2:
                return {"status": "pass", "coherence_score": 1.0, "note": "Too few members"}
            
            import numpy as np
            embeddings = [np.array(m["embedding"]) for m in members]
            similarities = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = np.dot(embeddings[i], embeddings[j]) / (
                        np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                    )
                    similarities.append(sim)
            
            avg_similarity = np.mean(similarities)
            return {
                "status": "pass",
                "cluster_uri": cluster_uri,
                "member_count": len(members),
                "coherence_score": round(float(avg_similarity), 4),
                "interpretation": "high" if avg_similarity > 0.7 else "medium" if avg_similarity > 0.5 else "low"
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    def cluster_aware_search(query_text: str, top_k: int = 20) -> Dict[str, Any]:
        """
        Two-stage retrieval: find relevant clusters first, then search within them.
        Compare against flat search to measure cluster utility.
        """
        try:
            model = get_settings().get_embed_model()
            query_vec = model.encode(query_text)
            kg = get_settings().get_knowledge_graph()
            
            # Stage 1: Find relevant clusters (increased to 5 for better coverage)
            cluster_results = kg.kg.query(
                """
                MATCH (c:KGNode {kind: 'CLUSTER'})
                WHERE c.text_embedding IS NOT NULL
                WITH c, 
                     gds.similarity.cosine(c.text_embedding, $vec) AS score
                WHERE score > 0.3
                RETURN c.uri AS uri, c.name AS name, c.kind AS kind, score, c.summary_purpose AS summary
                ORDER BY score DESC LIMIT 5
                """,
                params={"vec": query_vec}
            )
            
            if not cluster_results:
                return {"status": "pass", "note": "No clusters found", "results": []}
            
            cluster_uris = [r["uri"] for r in cluster_results]
            
            # Stage 2: Search within top clusters + expand to related nodes
            member_results = kg.kg.query(
                """
                MATCH (m:KGNode)-[:BELONGS_TO]->(c:KGNode)
                WHERE c.uri IN $cluster_uris 
                  AND m.text_embedding IS NOT NULL
                  AND m.kind <> 'CLUSTER'
                WITH DISTINCT m, gds.similarity.cosine(m.text_embedding, $vec) AS score
                RETURN m.uri AS uri, m.name AS name, m.kind AS kind, score, m.summary_purpose AS summary
                ORDER BY score DESC
                """,
                params={"cluster_uris": cluster_uris, "vec": query_vec}
            )
            
            # Combine clusters + members, deduplicate, limit to top_k
            all_results = []
            seen = set()
            
            for r in cluster_results + member_results:
                if r["uri"] not in seen:
                    seen.add(r["uri"])
                    all_results.append({
                        "uri": r["uri"], 
                        "name": r["name"],
                        "kind": r["kind"],
                        "score": round(r["score"], 4), 
                        "summary": r["summary"]
                    })
            
            all_results.sort(key=lambda x: x["score"], reverse=True)
            
            return {
                "status": "pass",
                "query": query_text,
                "clusters_used": len(cluster_uris),
                "count": len(all_results[:top_k]),
                "results": all_results[:top_k]
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    def hybrid_cluster_search(query_text: str, top_k: int = 17, alpha: float = 0.7) -> Dict[str, Any]:
        """
        Hybrid search combining cluster-aware retrieval with graph expansion.
        Alpha controls cluster vs global search weight (0=global only, 1=cluster only).
        """
        try:
            model = get_settings().get_embed_model()
            query_vec = model.encode(query_text)
            kg = get_settings().get_knowledge_graph()
            
            # Find top clusters
            cluster_results = kg.kg.query(
                """
                MATCH (c:KGNode {kind: 'CLUSTER'})
                WHERE c.text_embedding IS NOT NULL
                WITH c, gds.similarity.cosine(c.text_embedding, $vec) AS score
                WHERE score > 0.25
                RETURN c.uri AS uri, score
                ORDER BY score DESC LIMIT 5
                """,
                params={"vec": query_vec}
            )
            
            cluster_uris = [r["uri"] for r in cluster_results]
            
            # Cluster-aware search
            cluster_members = kg.kg.query(
                """
                MATCH (m:KGNode)-[:BELONGS_TO]->(c:KGNode)
                WHERE c.uri IN $cluster_uris 
                  AND m.text_embedding IS NOT NULL
                  AND m.kind <> 'CLUSTER'
                WITH DISTINCT m, gds.similarity.cosine(m.text_embedding, $vec) AS cluster_score
                RETURN m.uri AS uri, m.name AS name, m.kind AS kind, 
                       cluster_score, m.summary_purpose AS summary
                """,
                params={"cluster_uris": cluster_uris, "vec": query_vec}
            ) if cluster_uris else []
            
            # Global search for comparison
            global_results = kg.kg.query(
                """
                MATCH (n:KGNode)
                WHERE n.text_embedding IS NOT NULL AND n.kind <> 'CLUSTER'
                WITH n, gds.similarity.cosine(n.text_embedding, $vec) AS global_score
                RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                       global_score, n.summary_purpose AS summary
                ORDER BY global_score DESC LIMIT $topK * 3
                """,
                params={"vec": query_vec, "topK": top_k}
            )
            
            # Merge and re-rank with hybrid scoring
            score_map = {}
            for r in cluster_members:
                score_map[r["uri"]] = {
                    "uri": r["uri"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "summary": r["summary"],
                    "cluster_score": r["cluster_score"],
                    "global_score": 0.0
                }
            
            for r in global_results:
                if r["uri"] in score_map:
                    score_map[r["uri"]]["global_score"] = r["global_score"]
                else:
                    score_map[r["uri"]] = {
                        "uri": r["uri"],
                        "name": r["name"],
                        "kind": r["kind"],
                        "summary": r["summary"],
                        "cluster_score": 0.0,
                        "global_score": r["global_score"]
                    }
            
            # Calculate hybrid score and sort
            results = []
            for uri, data in score_map.items():
                hybrid_score = alpha * data["cluster_score"] + (1 - alpha) * data["global_score"]
                results.append({
                    "uri": uri,
                    "name": data["name"],
                    "score": round(hybrid_score, 4),
                    "summary": data["summary"]
                })
            
            results.sort(key=lambda x: x["score"], reverse=True)
            
            return {
                "status": "pass",
                "query": query_text,
                "count": len(results[:top_k]),
                "results": results[:top_k]
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}



def register(mcp):
    
    @mcp.tool()
    def get_all_clusters() -> Dict[str, Any]:
        """Fetch all cluster nodes and their members."""
        return ClusterTools.get_all_clusters()

    @mcp.tool()
    def evaluate_cluster_coherence(cluster_uri: str) -> Dict[str, Any]:
        """
        Evaluate semantic coherence within a cluster by measuring
        average pairwise similarity of member embeddings.
        """
        return ClusterTools.evaluate_cluster_coherence(cluster_uri)

    @mcp.tool()
    def cluster_aware_search(query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Two-stage retrieval: find relevant clusters first, then search within them.
        Compare against flat search to measure cluster utility.
        """
        return ClusterTools.cluster_aware_search(query_text, top_k)

    @mcp.tool()
    def hybrid_cluster_search(query_text: str, top_k: int = 5, alpha: float = 0.7) -> Dict[str, Any]:
        """
        Hybrid search combining cluster-aware retrieval with global search.
        Alpha controls cluster vs global search weight (0=global only, 1=cluster only).
        """
        return ClusterTools.hybrid_cluster_search(query_text, top_k, alpha)