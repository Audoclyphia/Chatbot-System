import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from app.core.config import get_settings

class KG_tools:
    def get_all_nodes() -> Dict[str, Any]:
        try:
            kg = get_settings().get_knowledge_graph()
            nodes = kg.get_all_nodes_uri()
            return {
                "status": "pass",
                "count": len(nodes),
                "nodes": [{"uri": node} for node in nodes],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}    
    
    def get_node_details(node_uris: List[str], repo_id: Optional[str] = None) -> Dict[str, Any]:
        try:
            kg = get_settings().get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (n) WHERE n.repo_id = $repo_id AND n.uri IN $uris
                RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                       n.file_path AS file_path,
                       n.summary_purpose AS summary_purpose,
                       n.summary_feature_domain AS summary_feature_domain
                """,
                params={"uris": node_uris, "repo_id": repo_id},
            )
            if not result:
                return {"status": "fail", "error": f"No nodes found for: {node_uris}"}
            found_uris = {r["uri"] for r in result}
            missing_uris = [u for u in node_uris if u not in found_uris]
            nodes = [
                {
                    "uri": r["uri"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "file_path": r["file_path"],
                    "summary_purpose": r["summary_purpose"],
                    "summary_feature_domain": r["summary_feature_domain"],
                }
                for r in result
            ]
            response = {
                "status": "pass",
                "count": len(nodes),
                "nodes": nodes,
            }
            if missing_uris:
                response["missing_uris"] = missing_uris
            return response
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def get_node_code_details(node_uris: List[str], repo_id: Optional[str] = None) -> Dict[str, Any]:
        try:
            kg = get_settings().get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (n) WHERE n.repo_id = $repo_id AND n.uri IN $uris
                RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                       n.file_path AS file_path,
                       n.code_snippet AS code_snippet
                """,
                params={"uris": node_uris, "repo_id": repo_id},
            )
            if not result:
                return {"status": "fail", "error": f"No nodes found for: {node_uris}"}
            found_uris = {r["uri"] for r in result}
            missing_uris = [u for u in node_uris if u not in found_uris]
            nodes = [
                {
                    "uri": r["uri"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "file_path": r["file_path"],
                    "code_snippet": r["code_snippet"],
                }
                for r in result
            ]
            response = {
                "status": "pass",
                "count": len(nodes),
                "nodes": nodes,
            }
            if missing_uris:
                response["missing_uris"] = missing_uris
            return response
        except Exception as e:
            return {"status": "fail", "error": str(e)}
      
    def evaluate_retrieval(query: str, retrieved_uris: List[str], relevant_uris: List[str]) -> Dict[str, Any]:
        retrieved = set(retrieved_uris)
        relevant = set(relevant_uris)
        
        # Precision: how many retrieved are relevant
        true_positives = len(retrieved & relevant)
        precision = true_positives / len(retrieved) if retrieved else 0
        
        # Recall: how many relevant were retrieved
        recall = true_positives / len(relevant) if relevant else 0
        
        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # MRR: Mean Reciprocal Rank - position of first relevant result
        mrr = 0
        for i, uri in enumerate(retrieved_uris):
            if uri in relevant:
                mrr = 1 / (i + 1)
                break
        
        # Precision@k for different k values
        precision_at = {}
        for k in [1, 3, 5, 10]:
            if k <= len(retrieved_uris):
                top_k = set(retrieved_uris[:k])
                precision_at[f"P@{k}"] = len(top_k & relevant) / k
        
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mrr": round(mrr, 4),
            "precision_at_k": precision_at,
            "true_positives": true_positives,
            "retrieved_count": len(retrieved),
            "relevant_count": len(relevant),
        }
    
    def get_related_nodes(
        nodes_uri: Union[str, List[str]],
        relation_types: Optional[Union[str, List[str]]] = None,
        repo_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            kg = get_settings().get_knowledge_graph()
            if repo_id:
                kg.set_repo_id(repo_id)

            if isinstance(nodes_uri, str):
                nodes_uri = [nodes_uri]
            if isinstance(relation_types, str):
                relation_types = [relation_types]

            related = kg.get_related_nodes_batch(nodes_uri, relation_types)
            related_nodes = {
                uri: [
                    {
                        "uri": node.uri,
                        "name": node.name,
                        "kind": node.kind.value if hasattr(node.kind, "value") else str(node.kind),
                        "summary": node.summary.purpose if node.summary else None,
                    }
                    for node in nodes
                ]
                for uri, nodes in related.items()
            }
            total_related = sum(len(nodes) for nodes in related.values())
            
            return {
                "status": "pass",
                "source_uri": nodes_uri,
                "relation_type": relation_types or "ALL",
                "count": total_related,
                "related_nodes": related_nodes,
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
        
    def get_cluster_summaries(repo_id: str, project_id: str) -> Dict[str, Any]:
        try:
            kg = get_settings().get_knowledge_graph()
            if repo_id:
                kg.set_repo_id(repo_id)
            extra = ""
            if repo_id and repo_id != "all":
                extra = "AND c.repo_id = $repo_id"
            summaries = kg.kg.query(
                f"""
                MATCH (c)
                WHERE 
                    c.kind = 'CLUSTER' AND
                    c.project_id = $project_id
                    {extra}
                RETURN c.summary_purpose AS summary
                """,
                params={"repo_id": repo_id, "project_id": project_id},
            )
            return {
                "status": "pass",
                "clusters": summaries,
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}


def register(mcp):

    @mcp.tool()
    def get_all_nodes() -> Dict[str, Any]:
        """Fetch all nodes in the knowledge graph."""
        return KG_tools.get_all_nodes()

    @mcp.tool()
    def get_node_details(node_uris: List[str]) -> Dict[str, Any]:
        """
        Fetch full details of one or more nodes by their URIs.
        Returns each node's name, kind, file_path, summary (purpose + feature_domain).
        
        Args:
            node_uris: A list of URIs of the nodes to retrieve.
        """
        return KG_tools.get_node_details(node_uris)

    @mcp.tool()
    def get_node_code_details(node_uris: List[str]) -> Dict[str, Any]:
        """
        Fetch full details of one or more nodes by their URIs.
        Returns each node's name, kind, file_path, code snippet.
        
        Args:
            node_uris: A list of URIs of the nodes to retrieve.
        """
        return KG_tools.get_node_code_details(node_uris)
        
    @mcp.tool()
    def evaluate_retrieval(query: str, retrieved_uris: List[str], relevant_uris: List[str]) -> Dict[str, Any]:
        """
        Evaluate retrieval quality using precision, recall, and MRR.
        
        Args:
            query: The original query
            retrieved_uris: List of URIs returned by search (in order)
            relevant_uris: List of URIs that are actually relevant (ground truth)
        """
        return KG_tools.evaluate_retrieval(query, retrieved_uris, relevant_uris)

    @mcp.tool()
    def get_related_nodes(
        node_uris: Union[str, List[str]],
        relation_types: Optional[Union[str, List[str]]] = None,
        repo_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get nodes related to a given node via graph relationships.
        
        Args:
            node_uris: One URI or a list of URIs to find relations for
            relation_types: Optional relation types (CONTAINS, USES, DEPENDS, INHERITS, BELONGS_TO, IMPLEMENTS)
            repo_id: Optional repository ID to filter by
        """
        return KG_tools.get_related_nodes(node_uris, relation_types, repo_id)
    
    @mcp.tool()
    def get_cluster_summaries(repo_id: str, project_id: str) -> Dict[str, Any]:
        """
        Fetch summaries of all clusters in a given repository.
        Args:
            repo_id: The ID of the repository to fetch cluster summaries for.
            project_id: The ID of the project to filter clusters by.
        """
        return KG_tools.get_cluster_summaries(repo_id, project_id)