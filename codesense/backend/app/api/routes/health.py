"""Health and readiness probe routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.middleware.auth import get_container
from app.api.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/",
    summary="Service banner",
    description="Returns basic CodeSense Enterprise v3.0 service metadata.",
)
def root(container=Depends(get_container)):
    return {
        "name": container.settings.app_name,
        "version": container.settings.app_version,
        "environment": container.settings.environment,
        "database_dialect": container.db.dialect,
        "vector_backend": container.settings.vector_backend,
        "graph_backend": container.settings.graph_backend,
        "docs_url": "/docs",
    }


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Liveness & component readiness probe",
    description="Checks PostgreSQL/pgvector connectivity, vector/keyword/graph plugin readiness, ingestion workers, and the active plugin registry.",
)
def health_check(container=Depends(get_container)) -> HealthResponse:
    db_health = container.db.health_check()
    vector_store = container.plugins.get("vector_store")
    vs_health = vector_store.health_check()
    components = {
        "keyword_search": container.plugins.get("keyword_search").health_check(),
        "graph_store": container.plugins.get("graph_store").health_check(),
        "llm_provider": container.plugins.get("llm_provider").health_check(),
        "ingestion": {
            "status": "healthy",
            "executor": container.settings.ingestion_executor,
            "max_workers": container.settings.ingestion_max_workers,
            "embedding_provider": container.settings.embedding_provider,
        },
    }

    overall = (
        "healthy"
        if db_health.get("status") == "healthy"
        and vs_health.get("status") == "healthy"
        and all(c.get("status") == "healthy" for c in components.values())
        else "degraded"
    )
    return HealthResponse(
        status=overall,
        app_name=container.settings.app_name,
        version=container.settings.app_version,
        environment=container.settings.environment,
        database=db_health,
        vector_store=vs_health,
        components=components,
        plugins=container.plugins.list_plugins(),
    )


@router.get(
    "/metrics",
    status_code=status.HTTP_200_OK,
    summary="Prometheus metrics exposition endpoint",
    description=(
        "Exports request counts, latency histograms, semantic cache hit ratio, LLM token/cost "
        "counters, circuit breaker states, and guardrail telemetry in Prometheus text format."
    ),
)
def prometheus_metrics(container=Depends(get_container)) -> Response:
    llm = container.plugins.get("llm_provider")
    circuit_snapshots = llm.get_circuit_snapshots() if hasattr(llm, "get_circuit_snapshots") else {}
    body = container.metrics.render_prometheus(circuit_snapshots=circuit_snapshots)
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")
