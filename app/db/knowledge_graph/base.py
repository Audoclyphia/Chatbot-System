from abc import ABC, abstractmethod
from app.models.internal import Node, Relation
from typing import List, Dict, Any, Optional, Tuple

class KnowledgeGraphBase(ABC):
    
    @abstractmethod
    def get_related_nodes(self, node_uri: str, relation_type: str, repo_id: Optional[str] = None) -> List[Node]:
        pass
    
    @abstractmethod
    def get_related_nodes_batch(
        self, node_uris: List[str], relation_types: List[str], repo_id: Optional[str] = None
    ) -> Dict[str, List[Node]]:
        pass

    
    @abstractmethod
    def query(self, cypher: str, params: Dict[str, Any] = None):
        pass
    
    @abstractmethod
    def get_node_details(self, node_uri: str, repo_id: Optional[str] = None) -> Optional[Node]:
        pass

    @abstractmethod
    def get_cross_repo_candidates(self, repo_id: str) -> List[Node]:
        pass
 
    @abstractmethod
    def get_graph(self, repo_id: Optional[str] = None) -> Tuple[List[Node], List[Relation]]:
        pass