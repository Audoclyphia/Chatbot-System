from fastapi import APIRouter

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/")
async def health_check():
    return {"status": "ok"}

@router.get("/detailed")
async def health_check_detailed():
    return {"status": "ok"}