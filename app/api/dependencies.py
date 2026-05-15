from app.services.chat import ChatService
from app.services.mcp_client import MCPClient
from app.services.session import SessionService
from app.db.relational_db.postgresql import PostgreSQLDB
from app.db.knowledge_graph.neo4j import Neo4jKnowledgeGraph

mcp_client = MCPClient()
postgresql_db = PostgreSQLDB()

def get_chat_service():
    return ChatService()

def get_mcp_client():
    return mcp_client

def get_postgresql_db():
    return postgresql_db

def get_session_service():
    return SessionService()

def get_knowledge_graph():
    return Neo4jKnowledgeGraph()