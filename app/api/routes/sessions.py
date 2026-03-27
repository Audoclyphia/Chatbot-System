from fastapi import APIRouter

router = APIRouter(prefix="/sessions", tags=["sessions"])

@router.post("/")
async def create_session():
    return

@router.get("/{session_id}")
async def get_session(session_id: str):
    return

@router.get("/user/{user_id}")
async def get_sessions_by_user(user_id: str):
    return