from fastapi import APIRouter, Depends
from app.api.dependencies import get_session_service, get_postgresql_db
from app.models.request import SessionRequest
from app.core.auth import get_current_user
from app.core.exceptions import SessionNotFound, ForbiddenException
from app.core.validators import validate_chat_request
from typing import Optional

router = APIRouter(prefix="/sessions", tags=["sessions"])

@router.post("/")
async def create_session(
    session_request: SessionRequest,
    session = Depends(get_session_service),
    _auth: dict = Depends(validate_chat_request),
):
    return await session.create_session(session_request.user_id, session_request.project_id, session_request.repo_id)

@router.get("/{session_id}")
async def get_session(
    session_id: str,
    session = Depends(get_session_service),
    token_payload: dict = Depends(get_current_user),
):
    try:
        session_data = await session.get_session(session_id)
        if not session_data:
            raise SessionNotFound(f"Session not found {session_id}")
        if session_data.get("user_id") != token_payload.get("sub"):
            raise ForbiddenException("Session does not belong to the authenticated user")
        return session_data
    except (SessionNotFound, ForbiddenException):
        raise SessionNotFound(f"Session not found {session_id}")

@router.get("/user")
async def get_sessions_by_user(
    db = Depends(get_postgresql_db),
    token_payload: dict = Depends(get_current_user),
):
    return db.get_chat_sessions(token_payload.get("sub"))

@router.get("/project/{project_id}")
async def get_sessions_by_project(
    project_id: str,
    repo_id: Optional[str] = None,
    db = Depends(get_postgresql_db),
    token_payload: dict = Depends(get_current_user),
):
    return db.get_chat_sessions_by_project(token_payload.get("sub"), project_id, repo_id)