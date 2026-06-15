import os
import time
from fastapi import Request, Response
from app.services.caching.redis import RedisCaching
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

RATE_LIMIT_REQUESTS = 10  # Max requests per time window
RATE_LIMIT_PERIOD = 60  # Time window in seconds

class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, redis: RedisCaching):
        super().__init__(app)
        self.cache = RedisCaching() or redis

    async def dispatch(self, request: Request, call_next):
        # Check if rate limiting is explicitly disabled
        if os.getenv("ENABLE_RATE_LIMIT", "true").lower() == "false":
            return await call_next(request)

        # rate limit the /chat endpoint only
        if not request.url.path.startswith("/chat"):
            return await call_next(request)
        
        user_id = (
            request.headers.get("X-User-ID")
            or request.headers.get("X-User-Id")
            or request.headers.get("user_id")
            or request.query_params.get("user_id")
            or request.client.host
        )
        
        key = f"rate_limit:{user_id}"
        count = await self.cache.redis_client.incr(key)

        if count == 1:
            await self.cache.redis_client.expire(key, RATE_LIMIT_PERIOD)

        if count > RATE_LIMIT_REQUESTS:
            retry_after = await self.cache.redis_client.ttl(key)
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limit_exceeded",
                    "message": f"Too many requests. Try again in {retry_after}s.",
                    "retry_after": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_REQUESTS)
        response.headers["X-RateLimit-Remaining"] = str(max(0, RATE_LIMIT_REQUESTS - count))
        return response

        
