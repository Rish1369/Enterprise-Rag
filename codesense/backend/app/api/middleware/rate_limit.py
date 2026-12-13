"""Sliding-window rate limiter middleware (per-tenant / per-user / per-IP)."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, Optional, Tuple

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.monitoring.structured_logger import get_logger

logger = get_logger(__name__)


class SlidingWindowRateLimiter:
    """Thread-safe exact sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, now: Optional[float] = None) -> Tuple[bool, int, int]:
        """
        Evaluate whether `key` is allowed.
        Returns `(allowed, remaining, retry_after_seconds)`.
        """
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds

        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self.window_seconds) - ts))
                return False, 0, retry_after

            bucket.append(ts)
            remaining = max(0, self.max_requests - len(bucket))
            return True, remaining, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforces sliding-window throttling with standard rate-limit headers and 429 responses."""

    EXEMPT_PATHS = frozenset({"/health", "/metrics", "/docs", "/openapi.json", "/redoc"})

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        container = getattr(request.app.state, "container", None)
        if container is None or not container.settings.rate_limit_enabled:
            return await call_next(request)

        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        limiter: SlidingWindowRateLimiter = container.rate_limiter
        bucket_key, tenant_id, user_id = self._derive_bucket_key(request, container)
        allowed, remaining, retry_after = limiter.check(bucket_key)

        if not allowed:
            client_ip = request.client.host if request.client else None
            container.audit_service.record(
                "rate_limit.exceeded",
                tenant_id=tenant_id,
                user_id=user_id,
                resource_type="http_endpoint",
                resource_id=request.url.path,
                status="blocked",
                ip_address=client_ip,
                details={
                    "bucket_key": bucket_key,
                    "limit": limiter.max_requests,
                    "window_seconds": limiter.window_seconds,
                    "retry_after": retry_after,
                },
            )
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please retry later.",
                    "retry_after_seconds": retry_after,
                },
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limiter.max_requests),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Window": str(limiter.window_seconds),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limiter.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Window"] = str(limiter.window_seconds)
        return response

    @staticmethod
    def _derive_bucket_key(request: Request, container) -> Tuple[str, Optional[str], Optional[str]]:
        """Scope rate limits by authenticated (tenant_id, user_id) when JWT is present, else IP."""
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
            try:
                claims = container.auth_service.decode_access_token(token)
                tenant_id = claims.get("tenant_id")
                user_id = claims.get("sub")
                return f"tenant:{tenant_id}:user:{user_id}", tenant_id, user_id
            except Exception:
                pass
        client_ip = request.client.host if request.client else "unknown"
        return f"ip:{client_ip}", None, None
