import os
from fastapi import FastAPI
from app.api.router import router
from contextlib import asynccontextmanager
from app.services.mcp_client import MCPClient

mcp_client = MCPClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    await mcp_client.connect_stdio(
        command="python",
        args=["-m", "app.mcp.server"],
        env={**os.environ},)
    yield
    await mcp_client.disconnect()

app = FastAPI(lifespan=lifespan)
app.include_router(router)