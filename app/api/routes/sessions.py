from fastapi import APIRouter, Depends
from app.api.dependencies import get_session_service
from app.models.request import SessionRequest
from app.core.exceptions import SessionNotFound

router = APIRouter(prefix="/sessions", tags=["sessions"])

@router.post("/")
async def create_session(session_request: SessionRequest, session = Depends(get_session_service)):
    return await session.create_session(session_request.user_id, session_request.project_id)

@router.get("/{session_id}")
async def get_session(session_id: str, session = Depends(get_session_service)):
    try:
        return await session.get_session(session_id)
    except Exception:
        raise SessionNotFound(f"Session not found {session_id}")

@router.get("/user/{user_id}")
async def get_sessions_by_user(user_id: str, session = Depends(get_session_service)):
    return await session.get_sessions_by_user(user_id)