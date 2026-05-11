import os
import asyncio
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.router import router
from app.api.dependencies import mcp_client
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import get_settings
from app.services.session import SessionService
from app.db.relational_db.postgresql import PostgreSQLDB


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    session_service = SessionService()
    postgresql_db = settings.get_db()

    async def sweep_loop():
        try:
            while True:
                persist_before_expiry_seconds = max(
                    1,
                    min(10, settings.session_ttl_seconds // 5),
                )
                await session_service.sweep_expiring_sessions(
                    postgresql_db,
                    persist_before_expiry_seconds=persist_before_expiry_seconds,
                )
                await asyncio.sleep(settings.session_sweep_interval_seconds)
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
app.include_router(router)

@app.get("/")
async def root():
    return {"status": "Chatbot API is running", "docs": "/docs"}