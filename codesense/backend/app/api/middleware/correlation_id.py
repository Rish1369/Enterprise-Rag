"""Correlation ID middleware propagating X-Correlation-ID on requests, responses, and JSON logs."""

from __future__ import annotations

import time
import uuid
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.monitoring.structured_logger import (
    correlation_id_ctx,
    get_logger,
    tenant_id_ctx,
    user_id_ctx,
)

logger = get_logger(__name__)

CORRELATION_HEADER = "X-Correlation-ID"


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Attaches or propagates `X-Correlation-ID` across every request lifecycle."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        incoming = request.headers.get(CORRELATION_HEADER)
        cid = incoming.strip() if incoming and incoming.strip() else str(uuid.uuid4())
        request.state.correlation_id = cid

        cid_token = correlation_id_ctx.set(cid)
        tenant_token = tenant_id_ctx.set(None)
        user_token = user_id_ctx.set(None)

        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_seconds = time.perf_counter() - start
            elapsed_ms = round(elapsed_seconds * 1000.0, 2)
            response.headers[CORRELATION_HEADER] = cid
            container = getattr(request.app.state, "container", None)
            if container is not None and getattr(container, "metrics", None) is not None:
                container.metrics.record_http_request(
                    request.method,
                    request.url.path,
                    response.status_code,
                    elapsed_seconds,
                )
            logger.info(
                "http_request_completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                },
            )
            return response
        finally:
            correlation_id_ctx.reset(cid_token)
            tenant_id_ctx.reset(tenant_token)
            user_id_ctx.reset(user_token)
