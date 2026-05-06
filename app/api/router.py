from fastapi import APIRouter
from app.api.routes import chat, health, projects, sessions

router = APIRouter()

router.include_router(chat.router)
router.include_router(health.router)
router.include_router(projects.router)
router.include_router(sessions.router)