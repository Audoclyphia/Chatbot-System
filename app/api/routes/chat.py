from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from app.models.request import ChatRequest, SessionRequest
from app.api.dependencies import get_chat_service, get_mcp_client, get_session_service
from app.services.chat import ChatService
from app.services.mcp_client import MCPClient
from app.services.session import SessionService
from app.api.routes.sessions import create_session

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
    mcp: MCPClient = Depends(get_mcp_client),
    session: SessionService = Depends(get_session_service)):
    """Endpoint for streaming chat responses."""

    if not request.session_id:
        session_request = SessionRequest(
            user_id=request.user_id,
            project_id=request.project_id,
            repo_id=request.repo_id
        )
        session_data = await create_session(session_request, session)
        request.session_id = session_data.get("session_id")

    async def event_generator():
        async for chunk in chat_service.chat(request, mcp, session):
            yield chunk.model_dump_json() + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

@router.get("/session/{session_id}/history")
async def get_history(
    session_id: str,
    limit: int | None = None,
    session = Depends(get_session_service),
):
    history = await session.get_history(session_id, limit_messages=limit)
    return {"history": history}

@router.delete("/session/{session_id}")
async def delete_session(session_id: str, session = Depends(get_session_service)):
    await session.delete_session(session_id)
    return {"message": "Session deleted"}