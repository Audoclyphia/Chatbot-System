"""
JWT authentication dependency for the chatbot API.
Mirrors the Node.js backend (app/middleware/auth.js + app/utils/jwt.js):
  - Algorithm : HS256
  - Secret    : JWT_ACCESS_SECRET  (falls back to JWT_SECRET)
  - Issuer    : JWT_ISSUER         (default "platform-backend")
  - Audience  : JWT_AUDIENCE       (default "platform-backend-client")
"""
import os
import logging
from fastapi import Request
from jose import JWTError, jwt
from app.core.exceptions import UnauthorizedException
logger = logging.getLogger("chatbot.auth")
_ALGORITHM = "HS256"
def _get_secret() -> str:
    secret = os.getenv("JWT_ACCESS_SECRET") or os.getenv("JWT_SECRET")
    if not secret:
        raise RuntimeError(
            "Missing JWT secret: set JWT_ACCESS_SECRET or JWT_SECRET in environment"
        )
    return secret.strip()
def _get_verify_options() -> dict:
    issuer   = (os.getenv("JWT_ISSUER")   or "platform-backend").strip()
    audience = (os.getenv("JWT_AUDIENCE") or "platform-backend-client").strip()
    return {"algorithms": [_ALGORITHM], "issuer": issuer, "audience": audience}
def verify_token(token: str) -> dict:
    """Verify a JWT access token and return its payload.
    Raises UnauthorizedException on any failure so callers get a clean 401.
    """
    try:
        payload = jwt.decode(token, _get_secret(), **_get_verify_options())
        if not payload.get("sub"):
            raise UnauthorizedException("Invalid token payload: missing sub claim")
        return payload
    except JWTError as exc:
        logger.warning("JWT verification failed: %s", exc)
        raise UnauthorizedException("Invalid or expired token") from exc
def get_token_from_request(request: Request) -> str:
    """Extract the Bearer token from the Authorization header."""
    auth_header = request.headers.get("authorization") or request.headers.get("Authorization")
    if not auth_header:
        raise UnauthorizedException("Authorization token is required")
    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise UnauthorizedException(
            "Authorization header must be in the format: Bearer <token>"
        )
    return parts[1]
async def get_current_user(request: Request) -> dict:
    """FastAPI dependency — verifies the JWT and returns the decoded payload.
    Usage::
        @router.post("/chat/stream")
        async def chat_stream(
            ...
            token_payload: dict = Depends(get_current_user),
        ):
            user_id = token_payload["sub"]
    """
    token = get_token_from_request(request)
    return verify_token(token)