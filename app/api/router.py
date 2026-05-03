from fastapi import FastAPI
from app.api.routes import chat, health, projects, sessions

app = FastAPI()

app.include_router(chat.router)
app.include_router(health.router)
app.include_router(projects.router)
app.include_router(sessions.router)