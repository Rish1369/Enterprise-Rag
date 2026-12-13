"""FastAPI application factory with lifespan DI container, CORS, and security middleware."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.middleware.correlation_id import CorrelationIdMiddleware
from app.api.middleware.rate_limit import RateLimitMiddleware
from app.api.routes import admin, auth, eval as eval_routes, graph, health, ingest, query, sessions, sources, tenants
from app.config import Settings, get_settings
from app.container import Container


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the CodeSense Enterprise v3.0 FastAPI application."""
    active_settings = settings or get_settings()
    container = Container(settings=active_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container.startup()
        app.state.container = container
        try:
            yield
        finally:
            container.shutdown()

    app = FastAPI(
        title=active_settings.app_name,
        description=(
            "Enterprise-grade, multi-tenant Agentic RAG platform powered by "
            "PostgreSQL + pgvector, Knowledge Graphs, and Pluggable Retrieval."
        ),
        version=active_settings.app_version,
        lifespan=lifespan,
    )
    app.state.container = container

    # Middleware order: last added executes outermost.
    # CorrelationIdMiddleware wraps RateLimitMiddleware so 429 responses also include X-Correlation-ID.
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Correlation-ID", "X-Tenant-ID"],
    )

    # Mount routes
    app.include_router(health.router)
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(tenants.router, prefix="/api/v1")
    app.include_router(admin.router, prefix="/api/v1")
    app.include_router(ingest.router, prefix="/api/v1")
    app.include_router(sources.router, prefix="/api/v1")
    app.include_router(graph.router, prefix="/api/v1")
    app.include_router(query.router, prefix="/api/v1")
    app.include_router(sessions.router, prefix="/api/v1")
    app.include_router(eval_routes.router, prefix="/api/v1")

    return app


app = create_app()
