from fastapi import FastAPI
from app.api.router import router
from app.mcp.server import server
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(lifespan=lifespan)
app.add_middleware(server)