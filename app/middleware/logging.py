import logging
from pythonjsonlogger import jsonlogger
import sys
import time
import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware

def setup_logging(level: str = "INFO"):
    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        fmt="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

logger = logging.getLogger("chatbot.http")

class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request_id = str(uuid.uuid4())[:8]
        start_time = time.perf_counter()

        user_id = (
            request.headers.get("X-User-ID")
            or request.headers.get("X-User-Id")
            or request.headers.get("user_id")
            or request.query_params.get("user_id")
            or request.client.host
            or "anonymous"
        )

        logger.info("request_started", extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "user_id": user_id,
        })

        response = await call_next(request)
        latency_ms = int(time.perf_counter() - start_time) * 1000

        logger.info("request_completed", extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
        })

        response.headers["X-Request-Id"] = request_id   
        return response
