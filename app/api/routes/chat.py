from fastapi import APIRouter

router = APIRouter(prefix="/chat", tags=["chat"])

@router.post("/stream")
async def chat_stream():
    return

@router.get("/session/{session_id}/history")
async def get_history(session_id: str):
    return

@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    return