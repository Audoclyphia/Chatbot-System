from fastapi import Depends
from app.services.chat import ChatService
from app.main import mcp_client
from app.services.session import SessionService

def get_chat_service():
    return ChatService()

def get_mcp_client():
    return mcp_client

def get_session_service():
    return SessionService()