"""RAG Evaluation Harness routes (`/api/v1/eval/*`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.middleware.auth import get_container, require_roles
from app.api.middleware.tenant_context import TenantContext, get_tenant_context
from app.api.schemas.eval import (
    EvalReportListResponse,
    EvalReportResponse,
    EvalRunRequest,
)
from app.db.models import User, UserRole
from app.services.evaluation.rag_evaluator import EvalCase

router = APIRouter(prefix="/eval", tags=["RAG Evaluation"])


@router.post(
    "/run",
    response_model=EvalReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Run RAG benchmark evaluation",
    description=(
        "Evaluates the live Agentic RAG pipeline against a supplied golden dataset or an "
        "auto-generated source dataset, computing Context Recall@K, MRR, Citation Accuracy, "
        "Faithfulness/Grounding Score, and Avg Latency. Persists a tenant-scoped JSON report."
    ),
)
def run_evaluation(
    payload: EvalRunRequest,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> EvalReportResponse:
    source = container.source_repo.get_by_id(tenant_ctx.tenant_id, payload.source_id)
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Source '{payload.source_id}' not found in your workspace.",
        )

    cases = (
        [
            EvalCase(
                question=c.question,
                expected_files=c.expected_files,
                expected_keywords=c.expected_keywords,
                expected_symbols=c.expected_symbols,
                ground_truth_answer=c.ground_truth_answer,
            )
            for c in payload.cases
        ]
        if payload.cases
        else None
    )

    try:
        report = container.rag_evaluator.run(
            tenant_id=tenant_ctx.tenant_id,
            user_id=tenant_ctx.user_id,
            source_id=payload.source_id,
            cases=cases,
            top_k=payload.top_k,
            dataset_name=payload.dataset_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return EvalReportResponse(**report)


@router.get(
    "/reports",
    response_model=EvalReportListResponse,
    status_code=status.HTTP_200_OK,
    summary="List saved RAG evaluation reports",
    description="Returns tenant-scoped RAG evaluation benchmark reports sorted newest first.",
)
def list_eval_reports(
    limit: int = Query(default=50, ge=1, le=200),
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> EvalReportListResponse:
    reports = container.rag_evaluator.list_reports(tenant_ctx.tenant_id, limit=limit)
    return EvalReportListResponse(
        tenant_id=tenant_ctx.tenant_id,
        reports=reports,
        total=len(reports),
    )


@router.get(
    "/reports/{eval_id}",
    response_model=EvalReportResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a saved RAG evaluation report",
    description="Fetches a single benchmark report JSON scoped strictly to the caller's workspace.",
)
def get_eval_report(
    eval_id: str,
    tenant_ctx: TenantContext = Depends(get_tenant_context),
    _user: User = Depends(require_roles(UserRole.VIEWER, UserRole.DEVELOPER, UserRole.ADMIN)),
    container=Depends(get_container),
) -> EvalReportResponse:
    report = container.rag_evaluator.get_report(tenant_ctx.tenant_id, eval_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation report not found.")
    return EvalReportResponse(**report)
