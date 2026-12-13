"""Admin observability routes: tenant-scoped audit logs and active plugin inspection."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, status

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.health import AuditLogListResponse, AuditLogResponse
from app.db.models import User, UserRole

router = APIRouter(prefix="/admin", tags=["Admin & Audit"])


@router.get(
    "/audit-logs",
    response_model=AuditLogListResponse,
    status_code=status.HTTP_200_OK,
    summary="List audit logs for the current workspace (Admin only)",
    description="Returns immutable audit trail records strictly scoped to the authenticated admin's tenant.",
)
def list_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    action: Optional[str] = Query(default=None, description="Optional action filter (e.g. 'auth.login')."),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
) -> AuditLogListResponse:
    logs = container.audit_service.list_for_tenant(
        tenant_id=tenant_ctx.tenant_id,
        limit=limit,
        action=action,
    )
    return AuditLogListResponse(
        tenant_id=tenant_ctx.tenant_id,
        logs=[
            AuditLogResponse(
                id=entry.id,
                tenant_id=entry.tenant_id,
                user_id=entry.user_id,
                action=entry.action,
                resource_type=entry.resource_type,
                resource_id=entry.resource_id,
                status=entry.status,
                correlation_id=entry.correlation_id,
                ip_address=entry.ip_address,
                details=entry.details,
                created_at=entry.created_at,
            )
            for entry in logs
        ],
        total=len(logs),
    )


@router.get(
    "/plugins",
    status_code=status.HTTP_200_OK,
    summary="Inspect active and registered backend plugins (Admin only)",
    description="Shows configured plugin providers (PostgreSQL pgvector, NetworkX, etc.).",
)
def list_plugins(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
):
    return {
        "tenant_id": tenant_ctx.tenant_id,
        "database_dialect": container.db.dialect,
        "pgvector_enabled": container.db.pgvector_enabled,
        "plugins": container.plugins.list_plugins(),
    }


@router.get(
    "/metrics-summary",
    status_code=status.HTTP_200_OK,
    summary="Tenant-scoped observability and RAG telemetry summary (Admin only)",
    description=(
        "Returns live Prometheus counters/ratios, circuit breaker states, guardrail counts, "
        "and recent tenant-scoped `query_metrics` records for observability dashboards."
    ),
)
def metrics_summary(
    limit: int = Query(default=50, ge=1, le=200),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _admin: User = Depends(require_roles(UserRole.ADMIN)),
    container=Depends(get_container),
):
    llm = container.plugins.get("llm_provider")
    circuits = llm.get_circuit_snapshots() if hasattr(llm, "get_circuit_snapshots") else {}
    live_snapshot = container.metrics.snapshot_json(circuit_snapshots=circuits)
    recent_queries = container.metric_repo.list_by_tenant(tenant_ctx.tenant_id, limit=limit)

    n = len(recent_queries)
    avg_query_latency = round(sum(m.latency_ms for m in recent_queries) / n, 2) if n else 0.0
    tenant_cache_hits = sum(1 for m in recent_queries if m.cache_hit)
    tenant_hit_ratio = round(tenant_cache_hits / n, 4) if n else 0.0
    grounding_vals = [m.grounding_score for m in recent_queries if m.grounding_score is not None]
    avg_grounding = round(sum(grounding_vals) / len(grounding_vals), 4) if grounding_vals else 0.0

    return {
        "tenant_id": tenant_ctx.tenant_id,
        "live_metrics": live_snapshot,
        "tenant_query_summary": {
            "total_queries": n,
            "avg_latency_ms": avg_query_latency,
            "cache_hit_ratio": tenant_hit_ratio,
            "avg_grounding_score": avg_grounding,
            "total_prompt_tokens": sum(m.prompt_tokens for m in recent_queries),
            "total_completion_tokens": sum(m.completion_tokens for m in recent_queries),
            "total_estimated_cost_usd": round(sum(m.estimated_cost_usd for m in recent_queries), 6),
        },
        "recent_queries": [
            {
                "id": m.id,
                "source_id": m.source_id,
                "intent": m.intent,
                "strategy": m.strategy,
                "provider": m.provider,
                "cache_hit": m.cache_hit,
                "grounding_score": m.grounding_score,
                "prompt_tokens": m.prompt_tokens,
                "completion_tokens": m.completion_tokens,
                "estimated_cost_usd": m.estimated_cost_usd,
                "latency_ms": m.latency_ms,
                "created_at": m.created_at.isoformat(),
            }
            for m in recent_queries
        ],
    }


@router.get(
    "/developer-check",
    status_code=status.HTTP_200_OK,
    summary="Verify developer-or-admin RBAC clearance",
    description="Endpoint gated to `developer` and `admin` roles (used to verify RBAC policy boundaries).",
)
def developer_clearance_check(
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.DEVELOPER, UserRole.ADMIN)),
):
    return {
        "status": "authorized",
        "tenant_id": tenant_ctx.tenant_id,
        "user_id": tenant_ctx.user_id,
        "role": tenant_ctx.role.value,
    }
