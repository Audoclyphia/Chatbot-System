import os
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.router import router
from app.api.dependencies import mcp_client
from fastapi.middleware.cors import CORSMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    await mcp_client.connect_stdio(
        command="python",
        args=["-m", "app.mcp.server"],
        env={**os.environ},)
    yield
    await mcp_client.disconnect()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)

@app.get("/")
async def root():
    return {"status": "Chatbot API is running", "docs": "/docs"}