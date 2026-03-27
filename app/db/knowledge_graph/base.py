from abc import ABC, abstractmethod
from app.models.internal import Node, Relation
from typing import List, Dict, Any, Optional, Tuple

class KnowledgeGraphBase(ABC):
    @abstractmethod
    def add_node(self, node: Node) -> None:
        pass
    
    @abstractmethod
    def get_related_nodes(self, node_uri: str, relation_type: str, repo_id: Optional[str] = None) -> List[Node]:
        pass
    
    @abstractmethod
    def get_related_nodes_batch(
        self, node_uris: List[str], relation_types: List[str], repo_id: Optional[str] = None
    ) -> Dict[str, List[Node]]:
        pass

    @abstractmethod
    def build_graph(self, repository_node: Node):
        pass

    @abstractmethod
    def add_relation(self, relation: Relation):
        pass

    @abstractmethod
    def delete_node(self, node_uri: str, repo_id: Optional[str] = None):
        pass

    @abstractmethod
    def delete_relation(self, relation: Relation):
        pass
    
    @abstractmethod
    def get_all_nodes_uri(self, repo_name: str = None, repo_id: Optional[str] = None) -> List[str]:
        pass
    
    @abstractmethod
    def delete_file_and_contents(self, file_uri: str, repo_id: Optional[str] = None):
        pass
    
    @abstractmethod
    def delete_outgoing_relations(self, node_uris: List[str], repo_id: Optional[str] = None):
        pass

    @abstractmethod
    def get_all_nodes(self, repo_name: str = None, repo_id: Optional[str] = None) -> List[Node]:
        pass
    
    @abstractmethod
    def get_all_relations(self, repo_name: str = None, repo_id: Optional[str] = None) -> List[Relation]:
        pass
    
    @abstractmethod
    def query(self, cypher: str, params: Dict[str, Any] = None):
        pass
    
    @abstractmethod
    def get_node_details(self, node_uri: str, repo_id: Optional[str] = None) -> Optional[Node]:
        pass
    
    @abstractmethod
    def get_subtree(self, root_uri: str, repo_id: Optional[str] = None) -> List[Node]:
        pass
    
    @abstractmethod
    def get_subtree_batch(self, root_uris: List[str], repo_id: Optional[str] = None) -> Dict[str, List[Node]]:
        pass
    
    @abstractmethod
    def get_file_nodes(self, file_path: str, repo_id: Optional[str] = None) -> List[Node]:
        pass
    
    @abstractmethod
    def get_file_nodes_batch(self, file_paths: List[str], repo_id: Optional[str] = None) -> Dict[str, List[Node]]:
        pass

    @abstractmethod
    def get_summary_edges(self, repo_id: Optional[str] = None) -> List[Dict[str, str]]:
        pass

    @abstractmethod
    def get_node_display_details(self, uris: List[str], repo_id: Optional[str] = None) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def get_node_embeddings(self, uris: List[str], repo_id: Optional[str] = None) -> List[List[float]]:
        pass
    
    @abstractmethod
    def get_cross_repo_candidates(self, repo_id: str) -> List[Node]:
        pass
    
    @abstractmethod
    def get_all_repo_ids(self, project_id: str) -> List[Node]:
        pass

    @abstractmethod
    def get_graph(self, repo_id: Optional[str] = None) -> Tuple[List[Node], List[Relation]]:
        pass