import os
from .base import KnowledgeGraphBase

# from langchain_community.graphs import Neo4jGraph 
from langchain_neo4j import Neo4jGraph

from app.models.internal import Node, NodeKind, SemanticSummary, Relation
from typing import List, Dict, Any, Optional
import json
import re

class Neo4jKnowledgeGraph(KnowledgeGraphBase):
    ALLOWED_REL_TYPES = {
        "CONTAINS",
        "USES",
        "DEPENDS",
        "INHERITS",
        "BELONGS_TO",
        "IMPLEMENTS",
    }

    _RELTYPE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

    def __init__(
        self,
        uri: str = None,
        username: str = None,
        password: str = None,
        database: str = None,
        repo_id: Optional[str] = None,
        ensure_schema: bool = True,
        embedding_dimensions: Optional[int] = 768,
        embedding_similarity: str = "cosine",
    ):
        self.uri = uri or os.getenv("NEO4J_URI")
        self.username = username or os.getenv("NEO4J_USERNAME")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE")
        self.repo_id = repo_id
        self.embedding_dimensions = embedding_dimensions
        self.embedding_similarity = embedding_similarity

        if not all([self.uri, self.username, self.password, self.database]):
            raise ValueError("Neo4j requires uri, username, password, and database to be set.")

        self.kg = Neo4jGraph(
            url=self.uri,
            username=self.username,
            password=self.password,
            database=self.database,
        )

        if ensure_schema:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        # Constraints / indexes (safe IF NOT EXISTS)
        self.kg.query(
            """
            CREATE CONSTRAINT kg_node_uri_unique IF NOT EXISTS
            FOR (n:KGNode)
            REQUIRE n.uri IS UNIQUE
            """
        )
        
        self.kg.query(
            """
            CREATE INDEX kg_node_uri IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.uri)
            """
        )

        self.kg.query(
            """
            CREATE INDEX kg_node_kind IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.kind)
            """
        )
        
        self.kg.query(
            """
            CREATE INDEX kg_node_repo_id IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.repo_id)
            """
        )
        
        self.kg.query(
            """
            CREATE INDEX kg_node_project_id IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.project_id)
            """
        )

        self.kg.query(
            """
            CREATE INDEX kg_node_file_path IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.file_path)
            """
        )

        self.kg.query(
            """
            CREATE INDEX kg_node_cross_repo IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.summary_is_cross_repo_candidate)
            """
        )


        if self.embedding_dimensions is not None:
            # text_embedding
            self._create_vector_index(
                index_name="kg_text_embedding_vector_idx",
                label="KGNode",
                property_name="text_embedding",
                dimensions=self.embedding_dimensions,
                similarity=self.embedding_similarity,
            )

    def _create_vector_index(
        self,
        index_name: str,
        label: str,
        property_name: str,
        dimensions: int,
        similarity: str = "cosine",
    ) -> None:
        # Note: indexConfig values generally can’t be parameterized reliably across versions.
        cypher = f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (n:{label})
        ON (n.{property_name})
        OPTIONS {{
          indexConfig: {{
            `vector.dimensions`: {int(dimensions)},
            `vector.similarity_function`: '{similarity}'
          }}
        }}
        """
        try:
            self.kg.query(cypher)
        except Exception:
            pass

    def _node_to_params(self, node: Node) -> Dict[str, Any]:
        summary = node.summary

        return {
            "uri": node.uri,
            "repo_id": node.repo_id,
            "project_id": node.project_id,
            "name": node.name,
            "kind": node.kind.value if isinstance(node.kind, NodeKind) else str(node.kind),
            "file_path": node.file_path,
            "language": node.language,
            "code_snippet": node.code_snippet,
            "code_hash": node.code_hash,

            # Flattened summary
            "summary_purpose": summary.purpose if summary else None,
            "summary_feature_domain": summary.feature_domain if summary else None,
            "summary_complexity_score": summary.complexity_score if summary else None,
            "summary_is_cross_repo_candidate": summary.is_cross_repo_candidate if summary else None,
            # "summary_side_effects": summary.side_effects if summary else None,
            # "summary_technical_tags": summary.technical_tags if summary else [],
            # "summary_extracted_claims": summary.extracted_claims if summary else [],

            # Embeddings
            "text_embedding": node.text_embedding,
            "centroid": node.centroid,

            # Metadata as JSON
            "metadata_json": json.dumps(node.metadata or {}, ensure_ascii=False),
        }

    def _props_to_node(self, props: Dict[str, Any]) -> Node:
        # props are neo4j node properties (flat)
        metadata = {}
        metadata_json = props.get("metadata_json")
        if isinstance(metadata_json, str) and metadata_json:
            try:
                metadata = json.loads(metadata_json)
            except Exception:
                metadata = {}

        summary_purpose = props.get("summary_purpose")
        summary = None
        if summary_purpose is not None:
            summary = SemanticSummary(
                purpose=summary_purpose,
                feature_domain=props.get("summary_feature_domain") or "",
                complexity_score=props.get("summary_complexity_score"),
                is_cross_repo_candidate=props.get("summary_is_cross_repo_candidate"),
                # side_effects=props.get("summary_side_effects"),
                # technical_tags=props.get("summary_technical_tags") or [],
                # extracted_claims=props.get("summary_extracted_claims") or [],
            )

        kind_val = props.get("kind")
        try:
            kind = NodeKind(kind_val) if kind_val is not None else NodeKind.MODULE
        except Exception:
            kind = NodeKind.MODULE

        return Node(
            uri=props["uri"],
            repo_id=props.get("repo_id"),
            project_id=props.get("project_id"),
            name=props.get("name") or "",
            kind=kind,
            file_path=props.get("file_path") or "",
            language=props.get("language"),
            code_snippet=props.get("code_snippet"),
            code_hash=props.get("code_hash"),
            summary=summary,
            text_embedding=props.get("text_embedding"),
            centroid=props.get("centroid"),
            metadata=metadata,
        )
    
    def _validate_rel_type(self, rel_type: str) -> str:
        if not rel_type or not isinstance(rel_type, str):
            raise ValueError("relation_type must be a non-empty string")

        rel_type = rel_type.strip().upper()

        if not self._RELTYPE_RE.match(rel_type):
            raise ValueError(f"Invalid relation type format: {rel_type}")

        if self.ALLOWED_REL_TYPES and rel_type not in self.ALLOWED_REL_TYPES:
            raise ValueError(f"Relation type not allowed: {rel_type}")

        return rel_type

    def _resolve_repo_id(self, repo_id: Optional[str]) -> Optional[str]:
        return self.repo_id if repo_id is None else repo_id

    def add_node(self, node: Node) -> None:
        params = self._node_to_params(node)

        cypher = """
        MERGE (n:KGNode {uri: $uri})
        ON CREATE SET
          n.created_at = datetime()
        SET
          n.updated_at = datetime(),
          n.repo_id = $repo_id,
          n.project_id = $project_id,
          n.name = $name,
          n.kind = $kind,
          n.file_path = $file_path,
          n.language = $language,
          n.code_snippet = $code_snippet,
          n.code_hash = $code_hash,

          n.summary_purpose = $summary_purpose,
          n.summary_feature_domain = $summary_feature_domain,
          n.summary_complexity_score = $summary_complexity_score,
          n.summary_is_cross_repo_candidate = $summary_is_cross_repo_candidate,

          n.text_embedding = $text_embedding,
          n.centroid = $centroid,

          n.metadata_json = $metadata_json
        RETURN n
        """
        self.kg.query(cypher, params)
    
    def get_related_nodes(self, node_uri, relation_type, repo_id: Optional[str] = None) -> List[Node]:
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND src.repo_id = $repo_id AND dst.repo_id = $repo_id" if resolved_repo_id else ""
        if relation_type:
            rel_type = self._validate_rel_type(relation_type)
            cypher = f"""
            MATCH (src:KGNode {{uri: $uri}})-[r:{rel_type}]->(dst:KGNode)
            WHERE true{repo_filter}
            RETURN properties(dst) AS dst_props
            """
        else:
            cypher = f"""
            MATCH (src:KGNode {{uri: $uri}})-[r]->(dst:KGNode)
            WHERE true{repo_filter}
            RETURN properties(dst) AS dst_props
            """
        rows = self.kg.query(cypher, {"uri": node_uri, "repo_id": resolved_repo_id}) or []
        return [self._props_to_node(row["dst_props"]) for row in rows]

    
    def get_related_nodes_batch(
        self,
        node_uris: List[str],
        relation_types: List[str] = None,
        repo_id: Optional[str] = None,
    ) -> Dict[str, List[Node]]:
        """Get related nodes for multiple URIs in a single query."""
        if not node_uris:
            return {}
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND src.repo_id = $repo_id AND dst.repo_id = $repo_id" if resolved_repo_id else ""
        if relation_types:
            validated = [self._validate_rel_type(rt) for rt in relation_types]
            rel_pattern = "|".join(validated)
            cypher = f"""
            UNWIND $uris AS uri
            MATCH (src:KGNode {{uri: uri}})-[r:{rel_pattern}]->(dst:KGNode)
            WHERE dst.uri <> uri{repo_filter}
            RETURN uri, properties(dst) AS dst_props
            """
        else:
            cypher = f"""
            UNWIND $uris AS uri
            MATCH (src:KGNode {{uri: uri}})-[r]-(dst:KGNode)
            WHERE dst.uri <> uri{repo_filter}
            RETURN uri, properties(dst) AS dst_props
            """

        rows = self.kg.query(cypher, {"uris": node_uris, "repo_id": resolved_repo_id}) or []
        
        result = {uri: [] for uri in node_uris}
        seen = {uri: set() for uri in node_uris}
        for row in rows:
            uri = row["uri"]
            dst_uri = row["dst_props"].get("uri")
            if dst_uri and dst_uri not in seen[uri]:
                seen[uri].add(dst_uri)
                result[uri].append(self._props_to_node(row["dst_props"]))
        
        return result
    
    def add_relation(self, relation: Relation):
        rel_type = self._validate_rel_type(relation.type)

        # Ensure relation.props is a dict of primitive/list values
        props = relation.props or {}

        cypher = f"""
        MATCH (a:KGNode {{uri: $src}})
        MATCH (b:KGNode {{uri: $dst}})
        MERGE (a)-[r:{rel_type}]->(b)
        ON CREATE SET r.created_at = datetime()
        SET
          r.updated_at = datetime(),
          r += $props
        RETURN properties(b) AS dst_props
        """
        rows = self.kg.query(cypher, {"src": relation.src, "dst": relation.dst, "props": props}) or []
    
    def build_graph(self, repository_node: Node):
        """
        Minimal implementation:
          - ensures schema (already done in __init__ unless ensure_schema=False)
          - upserts the repository node
        """
        self.add_node(repository_node)
    
    def delete_node(self, node_uri: str, repo_id: Optional[str] = None):
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (n:KGNode {{uri: $uri}})
        WHERE true{repo_filter}
        DETACH DELETE n
        """
        self.kg.query(cypher, {"uri": node_uri, "repo_id": resolved_repo_id})

    
    def delete_relation(self, relation: Relation):
        rel_type = self._validate_rel_type(relation.type)

        cypher = f"""
        MATCH (a:KGNode {{uri: $src}})-[r:{rel_type}]->(b:KGNode {{uri: $dst}})
        DELETE r
        """
        self.kg.query(cypher, {"src": relation.src, "dst": relation.dst})
    
    
    def get_all_nodes_uri(self, repo_name: str = None, repo_id: Optional[str] = None) -> List[str]:
        where_parts = []
        if repo_name:
            where_parts.append("n.uri CONTAINS $repo_name")
        resolved_repo_id = self._resolve_repo_id(repo_id)
        if resolved_repo_id:
            where_parts.append("n.repo_id = $repo_id")
        where_clause = " WHERE " + " AND ".join(where_parts) if where_parts else ""
        cypher = f"""
        MATCH (n:KGNode)
        {where_clause}
        RETURN n.uri
        """
        rows = self.kg.query(cypher, {"repo_name": repo_name, "repo_id": resolved_repo_id})
        return [row["n.uri"] for row in rows]

    def get_all_nodes(self, repo_name: str = None, repo_id: Optional[str] = None) -> List[Node]:
        where_parts = []
        if repo_name:
            where_parts.append("n.uri CONTAINS $repo_name")
        resolved_repo_id = self._resolve_repo_id(repo_id)
        if resolved_repo_id:
            where_parts.append("n.repo_id = $repo_id")
        where_clause = " WHERE " + " AND ".join(where_parts) if where_parts else ""
        cypher = f"""
        MATCH (n:KGNode)
        {where_clause}
        RETURN properties(n) as node
        """
        rows = self.kg.query(cypher, {"repo_name": repo_name, "repo_id": resolved_repo_id}) or []
        return [self._props_to_node(row["node"]) for row in rows]
    
    def delete_file_and_contents(self, file_uri: str, repo_id: Optional[str] = None):
        """Delete a file node and all nodes it contains (via CONTAINS relationship)."""
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND file.repo_id = $repo_id AND child.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (file:KGNode {{uri: $file_uri}})
        OPTIONAL MATCH (file)-[:CONTAINS*]->(child:KGNode)
        WHERE true{repo_filter}
        DETACH DELETE child, file
        """
        self.kg.query(cypher, {"file_uri": file_uri, "repo_id": resolved_repo_id})
    
    def delete_outgoing_relations(self, node_uris: List[str], repo_id: Optional[str] = None):
        """Delete all outgoing relationships from the given nodes."""
        if not node_uris:
            return

        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        UNWIND $uris AS uri
        MATCH (n:KGNode {{uri: uri}})-[r]->()
        WHERE true{repo_filter}
        DELETE r
        """
        self.kg.query(cypher, {"uris": node_uris, "repo_id": resolved_repo_id})

    def query(self, cypher: str, params: Dict[str, Any] = None):
        resolved_repo_id = self._resolve_repo_id(params.get("repo_id") if params else None)
        params["repo_id"] = resolved_repo_id
        return self.kg.query(cypher, params)

    def get_all_relations(self, repo_name = None, repo_id: Optional[str] = None) -> List[Relation]:
        where_parts = []
        if repo_name:
            where_parts.append("a.uri CONTAINS $repo_name AND b.uri CONTAINS $repo_name")
        resolved_repo_id = self._resolve_repo_id(repo_id)
        if resolved_repo_id:
            where_parts.append("a.repo_id = $repo_id AND b.repo_id = $repo_id")
        where_clause = " WHERE " + " AND ".join(where_parts) if where_parts else ""
        cypher = f"""
        MATCH (a:KGNode)-[r]->(b:KGNode)
        {where_clause}
        RETURN a.uri AS src, type(r) AS type, b.uri AS dst
        """
        rows = self.kg.query(cypher, {"repo_name": repo_name, "repo_id": resolved_repo_id}) or []
        return [Relation(src=row["src"], type=row["type"], dst=row["dst"]) for row in rows]

    def get_node_details(self, node_uri: str, repo_id: Optional[str] = None) -> Optional[Node]:
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (n:KGNode {{uri: $uri}})
        WHERE true{repo_filter}
        RETURN properties(n) AS node
        """
        rows = self.kg.query(cypher, {"uri": node_uri, "repo_id": resolved_repo_id}) or []
        if not rows:
            return None
        return self._props_to_node(rows[0]["node"])
    
    def get_subtree(self, root_uri: str, repo_id: Optional[str] = None) -> List[Node]:
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND root.repo_id = $repo_id AND descendant.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (root:KGNode {{uri: $root_uri}})
        OPTIONAL MATCH (root)-[*]->(descendant:KGNode)
        WHERE descendant.kind <> 'CLUSTER'
        AND descendant <> root{repo_filter}
        RETURN properties(root) AS root,
        collect(DISTINCT properties(descendant)) AS descendants
        """
        rows = self.kg.query(cypher, {"root_uri": root_uri, "repo_id": resolved_repo_id}) or []
        if not rows:
            return []
        
        root_node = self._props_to_node(rows[0]["root"])
        descendant_nodes = [self._props_to_node(row) for row in rows[0]["descendants"] if row]
        return [root_node] + descendant_nodes
    
    def get_subtree_batch(self, root_uris: List[str], repo_id: Optional[str] = None) -> Dict[str, List[Node]]:
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND root.repo_id = $repo_id AND descendant.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        UNWIND $root_uris AS root_uri
        MATCH (root:KGNode {{uri: root_uri}})
        OPTIONAL MATCH (root)-[*]->(descendant:KGNode)
        WHERE descendant.kind <> 'CLUSTER'
        AND descendant <> root{repo_filter}
        RETURN root_uri,
        properties(root) AS root,
        collect(DISTINCT properties(descendant)) AS descendants
        """
        rows = self.kg.query(cypher, {"root_uris": root_uris, "repo_id": resolved_repo_id}) or []
        
        result = {}
        for row in rows:
            root_uri = row["root_uri"]
            root_node = self._props_to_node(row["root"])
            descendant_nodes = [self._props_to_node(r) for r in row["descendants"] if r]
            result[root_uri] = [root_node] + descendant_nodes
        
        return result
    
    def get_file_nodes(self, file_path, repo_id: Optional[str] = None):
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (n:KGNode {{file_path: $file_path}})
        WHERE true{repo_filter}
        RETURN properties(n) AS node
        """
        rows = self.kg.query(cypher, {"file_path": file_path, "repo_id": resolved_repo_id}) or []
        return [self._props_to_node(row["node"]) for row in rows]
    
    def get_file_nodes_batch(self, file_paths: List[str], repo_id: Optional[str] = None) -> Dict[str, List[Node]]:
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        UNWIND $file_paths AS file_path
        MATCH (n:KGNode {{file_path: file_path}})
        WHERE true{repo_filter}
        RETURN file_path, collect(properties(n)) AS nodes
        """
        rows = self.kg.query(cypher, {"file_paths": file_paths, "repo_id": resolved_repo_id}) or []

        result = {}
        for row in rows:
            file_path = row["file_path"]
            result[file_path] = [self._props_to_node(node) for node in row["nodes"]]

        return result

    def get_summary_edges(self, repo_id: Optional[str] = None) -> List[Dict[str, str]]:
        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id AND m.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (n:KGNode)-[r]->(m:KGNode)
        WHERE n.summary_purpose IS NOT NULL
        AND m.summary_purpose IS NOT NULL{repo_filter}
        RETURN n.uri AS src, m.uri AS dst
        """
        return self.kg.query(cypher, {"repo_id": resolved_repo_id}) or []

    def get_node_display_details(self, uris: List[str], repo_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if not uris:
            return []

        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (n:KGNode)
        WHERE n.uri IN $uris{repo_filter}
        RETURN n.uri AS uri,
               n.name AS label,
               n.summary_purpose AS description,
               n.kind AS type
        """
        return self.kg.query(cypher, {"uris": uris, "repo_id": resolved_repo_id}) or []

    def get_node_embeddings(self, uris: List[str], repo_id: Optional[str] = None) -> List[List[float]]:
        if not uris:
            return []

        resolved_repo_id = self._resolve_repo_id(repo_id)
        repo_filter = " AND n.repo_id = $repo_id" if resolved_repo_id else ""
        cypher = f"""
        MATCH (n:KGNode)
        WHERE n.uri IN $uris
        AND n.text_embedding IS NOT NULL{repo_filter}
        RETURN n.text_embedding AS emb
        """
        rows = self.kg.query(cypher, {"uris": uris, "repo_id": resolved_repo_id}) or []
        return [row["emb"] for row in rows if row.get("emb") is not None]

    def get_cross_repo_candidates(self, repo_id: str) -> List[Node]:
        cypher = """
        MATCH (n:KGNode {repo_id: $repo_id})
        WHERE n.summary_is_cross_repo_candidate = T
        RETURN properties(n) AS node
        """
        rows = self.kg.query(cypher, {"repo_id": repo_id}) or []
        return [self._props_to_node(row["node"]) for row in rows]
    
    def get_all_repo_ids(self, project_id: str) -> List[str]:
        cypher = """
        Match(n:KGNode {project_id: $project_id})
        WHERE n.kind = 'REPOSITORY'
        RETURN DISTINCT n.repo_id AS repo_id
        """
        rows = self.kg.query(cypher, {"project_id": project_id}) or []
        return [row["repo_id"] for row in rows]

    def get_graph(self, repo_id = None):
        cypher = """
        MATCH (a:KGNode)-[r]->(b:KGNode)
        WHERE a.repo_id = $repo_id AND b.repo_id = $repo_id
        RETURN a.uri AS src, type(r) AS type, b.uri AS dst,
               properties(a) AS src_props, properties(b) AS dst_props
        """
        rows = self.kg.query(cypher, {"repo_id": repo_id}) or []

        relations = [Relation(src=row["src"], type=row["type"], dst=row["dst"]) for row in rows]
        nodes = [self._props_to_node(row["src_props"]) for row in rows] + [self._props_to_node(row["dst_props"]) for row in rows]
        return nodes, relations