import os
import asyncio
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.router import router
from app.api.dependencies import mcp_client
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.services.session import SessionService
from app.middleware.logging import setup_logging, LoggingMiddleware
from app.core.exceptions import (
    ChatbotException,
    UnauthorizedException,
    ForbiddenException,
    chatbot_exception_handler,
    unhandled_exception_handler,
)
from app.middleware.rate_limit import RateLimitMiddleware
from fastapi.exceptions import RequestValidationError
from app.core.exceptions import validation_exception_handler

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    session_service = SessionService()
    postgresql_db = settings.get_db()
    setup_logging()

    async def sweep_loop():
        try:
            while True:
                sweep_interval_seconds = max(
                    1,
                    min(
                        settings.session_sweep_interval_seconds,
                        max(1, settings.session_ttl_seconds // 2),
                    ),
                )
                persist_before_expiry_seconds = max(
                    2,
                    min(
                        settings.session_ttl_seconds - 1,
                        sweep_interval_seconds * 2,
                    ),
                )
                await session_service.sweep_expiring_sessions(
                    postgresql_db,
                    persist_before_expiry_seconds=persist_before_expiry_seconds,
                )
                await asyncio.sleep(sweep_interval_seconds)
        except asyncio.CancelledError:
            return

    sweeper_task = asyncio.create_task(sweep_loop())

    await mcp_client.connect_stdio(
        command="python",
        args=["-m", "app.mcp.server"],
        env={**os.environ},)
    yield
    sweeper_task.cancel()
    await mcp_client.disconnect()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.add_middleware(LoggingMiddleware)  
app.add_middleware(RateLimitMiddleware, redis=None)  
app.include_router(router)

app.add_exception_handler(RequestValidationError, validation_exception_handler)
app.add_exception_handler(ChatbotException, chatbot_exception_handler)
app.add_exception_handler(UnauthorizedException, chatbot_exception_handler)
app.add_exception_handler(ForbiddenException, chatbot_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)

@app.get("/")
async def root():
    return {"status": "Chatbot API is running", "docs": "/docs"}