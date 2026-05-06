from fastapi import Depends
from app.services.chat import ChatService
from app.services.mcp_client import MCPClient
from app.services.session import SessionService

mcp_client = MCPClient()

def get_chat_service():
    return ChatService()

def get_mcp_client():
    return mcp_client

def get_session_service():
    return SessionService()