"""Pydantic v2 request and response schemas for Agentic RAG querying."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

StrategyOverride = Literal["vector_only", "hybrid", "graph_first", "hybrid_plus_graph"]


class QueryRequest(BaseModel):
    source_id: str = Field(..., min_length=1, description="Target ingested source ID within caller's workspace.")
    question: str = Field(..., min_length=1, max_length=4000, description="User technical question.")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional existing chat session ID owned by caller. Auto-creates one if omitted.",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=30,
        description="Maximum number of retrieved context chunks.",
    )
    strategy_override: Optional[StrategyOverride] = Field(
        default=None,
        description="Optional explicit retrieval strategy override (`vector_only`, `hybrid`, `graph_first`, `hybrid_plus_graph`).",
    )


class CitationItem(BaseModel):
    id: int
    ref: str
    file_path: str
    start_line: int
    end_line: int
    scope: str = "module"
    language: str = "text"
    score: float = 0.0
    chunk_ids: List[str] = Field(default_factory=list)
    graph_path: Optional[str] = None
    preview: str = ""


class QueryResponse(BaseModel):
    answer: str
    citations: List[CitationItem]
    trace: Dict[str, Any]
    session_id: Optional[str] = None
    intent: Optional[str] = None
    strategy: Optional[str] = None
    provider: Optional[str] = None
    cache_hit: bool = False
    blocked: bool = False
    grounding_score: Optional[float] = None
    citation_accuracy: Optional[float] = None
    redaction_count: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
