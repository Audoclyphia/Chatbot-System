import logging
from fastapi import requests
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

logger = logging.getLogger("chatbot.exceptions")

class ChatbotException(Exception):
    """Base exception for chatbot errors."""
    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, detail: str = None):
        self.message = message
        self.detail = detail
        super().__init__(message)

class SessionNotFound(ChatbotException):
    status_code = 404
    error_code = "session_not_found"

class GuardrailRejected(ChatbotException):
    status_code = 400
    error_code = "guardrail_rejected"

class RateLimitExceeded(ChatbotException):
    status_code = 429
    error_code = "rate_limit_exceeded"

class KGRetrievalException(ChatbotException):
    status_code = 503
    error_code = "kg_retrieval_failed"

class LLMError(ChatbotException):
    status_code = 503
    error_code = "llm_error"

class DatabaseError(ChatbotException):
    status_code = 503
    error_code = "database_error"

class MCPConnectionError(ChatbotException):
    status_code = 503
    error_code = "mcp_connection_error"

class UnauthorizedException(ChatbotException):
    status_code = 401
    error_code = "unauthorized"
    
class ForbiddenException(ChatbotException):
    status_code = 403
    error_code = "forbidden"

# Exception handler for FastAPI
def chatbot_exception_handler(request: requests.Request, exc: ChatbotException):
    logger.error(
        "chatbot_exception",
        extra={
            "error_code": exc.error_code,
            "error_message": exc.message,
            "path": request.url.path,
            "status_code": exc.status_code,
        },
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.error_code,
            "message": exc.message,
        },
    )

def unhandled_exception_handler(request: requests.Request, exc: Exception):
    logger.critical(
        "unhandled_exception",
        exc_info=exc,
        extra={"path": request.url.path},
    )
    return JSONResponse(
        status_code=500,
        content={"error": "internal_error", "message": "An unexpected error occurred."},
    )

def validation_exception_handler(request: requests.Request, exc: RequestValidationError):
    logger.error(f"422 Validation Error on {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )