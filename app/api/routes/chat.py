import logging
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from app.models.request import ChatRequest, SessionRequest
from app.api.dependencies import get_chat_service, get_mcp_client, get_session_service, get_postgresql_db, get_knowledge_graph
from app.services.chat import ChatService
from app.services.mcp_client import MCPClient
from app.services.session import SessionService
from app.api.routes.sessions import create_session
from app.core.validators import validate_chat_request
from app.core.auth import get_current_user
from app.core.exceptions import SessionNotFound, ForbiddenException

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger("chatbot.http")

@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    _auth: dict = Depends(validate_chat_request),
    chat_service: ChatService = Depends(get_chat_service),
    mcp: MCPClient = Depends(get_mcp_client),
    session: SessionService = Depends(get_session_service),
    postgresql_db = Depends(get_postgresql_db),
    knowledge_graph = Depends(get_knowledge_graph)
):
    """Endpoint for streaming chat responses."""

    if _auth.get("sub") != request.user_id:
        raise ForbiddenException("Authenticated user does not match the user_id in the request")
    
    if request.repo_id == "all":
        request.repo_id = "None"

    if request.session_id and not request.session_id.startswith("session:"):
        request.session_id = f"session:{request.session_id}"

    if not request.session_id:
        session_request = SessionRequest(
            user_id=request.user_id,
            project_id=request.project_id,
            repo_id=request.repo_id
        )
        session_data = await session.create_session(session_request.user_id, session_request.project_id, session_request.repo_id)
        request.session_id = session_data.get("session_id")

    if request.repo_id != "None":
        repo_id = postgresql_db.get_repo_fullname(request.repo_id)  
        knowledge_graph.set_repo_id(request.repo_id)
        request.repo_id = repo_id

    knowledge_graph.set_project_id(request.project_id)

    async def event_generator():
        async for chunk in chat_service.chat(request, mcp, session, postgresql_db):
            yield chunk.model_dump_json() + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

@router.get("/session/{session_id}/history")
async def get_history(
    session_id: str,
    limit: int | None = None,
    session = Depends(get_session_service),
    postgresql_db = Depends(get_postgresql_db),
    token_payload = Depends(get_current_user),
):
    if session_id and not session_id.startswith("session:"):
        session_id = f"session:{session_id}"
        
    try:
        session_data = await session.get_session(session_id) # history messages + session_info
        if session_data:
            if session_data.get("user_id") != token_payload.get("sub"):
                raise ForbiddenException("Session does not belong to the authenticated user")
            history = await session.get_history(session_id, limit_messages=limit)
            if not history:
                raise SessionNotFound(f"Session not found {session_id}")
            return {"history": history}
        else:
            db_session = postgresql_db.get_session(session_id)
            if not db_session:
                raise SessionNotFound(f"Session not found {session_id}")
            if db_session.get("user_id") != token_payload.get("sub"):
                raise ForbiddenException("Session does not belong to the authenticated user")
            history = postgresql_db.get_history_messages(session_id, limit=limit)
            return {"history": history}     
    except ForbiddenException:
        raise SessionNotFound(f"Session not found {session_id}")
    except SessionNotFound:
        raise

@router.delete("/history/{session_id}")
async def delete_session(
    session_id: str,
    session = Depends(get_session_service),
    postgresql_db = Depends(get_postgresql_db),
    token_payload = Depends(get_current_user),
):
    if session_id and not session_id.startswith("session:"):
        session_id = f"session:{session_id}"
        
    try:
        session_data = await session.get_session(session_id)
        if session_data:
            if session_data.get("user_id") != token_payload.get("sub"):
                raise ForbiddenException("Session does not belong to the authenticated user")
            history = await session.get_history(session_id, limit_messages=0)
            if not history:
                history = postgresql_db.get_history_messages(session_id, limit=0)
                if not history:
                    raise SessionNotFound(f"Session not found {session_id}")
        else:
            db_session = postgresql_db.get_session(session_id)
            if not db_session:
                raise SessionNotFound(f"Session not found {session_id}")
            if db_session.get("user_id") != token_payload.get("sub"):
                raise ForbiddenException("Session does not belong to the authenticated user")
        
        await session.delete_chat(session_id, user_id=token_payload.get("sub"), db=postgresql_db)
    except (SessionNotFound, ForbiddenException):
        raise SessionNotFound(f"Session not found {session_id}")
    return {"message": f"Chat history for session {session_id} has been deleted."}