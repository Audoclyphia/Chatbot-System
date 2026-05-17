from fastapi import APIRouter
from app.api.routes import chat, health, sessions

router = APIRouter()

router.include_router(chat.router)
router.include_router(health.router)
router.include_router(sessions.router)