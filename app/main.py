import os
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.router import router
from app.api.dependencies import mcp_client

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

@app.get("/")
async def root():
    return {"status": "Chatbot API is running", "docs": "/stream"}