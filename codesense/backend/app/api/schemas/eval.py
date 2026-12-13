"""Pydantic v2 schemas for RAG evaluation benchmarks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EvalCaseInput(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    expected_files: List[str] = Field(default_factory=list)
    expected_keywords: List[str] = Field(default_factory=list)
    expected_symbols: List[str] = Field(default_factory=list)
    ground_truth_answer: Optional[str] = None


class EvalRunRequest(BaseModel):
    source_id: str = Field(..., min_length=1, description="Target ingested source ID within caller's workspace.")
    dataset_name: Optional[str] = Field(default=None, max_length=120)
    top_k: int = Field(default=5, ge=1, le=20)
    cases: Optional[List[EvalCaseInput]] = Field(
        default=None,
        description="Optional golden Q&A cases. If omitted, auto-generates cases from the source's symbols and docs.",
    )


class EvalSummaryMetrics(BaseModel):
    total_cases: int
    top_k: int
    context_recall_at_k: float
    mrr: float
    citation_accuracy: float
    faithfulness_score: float
    grounding_score: float
    avg_latency_ms: float


class EvalReportResponse(BaseModel):
    eval_id: str
    tenant_id: str
    source_id: str
    source_name: str
    dataset_name: str
    created_by: str
    created_at: str
    summary: EvalSummaryMetrics
    cases: List[Dict[str, Any]]


class EvalReportListItem(BaseModel):
    eval_id: str
    source_id: str
    source_name: str
    dataset_name: str
    created_at: str
    summary: EvalSummaryMetrics


class EvalReportListResponse(BaseModel):
    tenant_id: str
    reports: List[EvalReportListItem]
    total: int
