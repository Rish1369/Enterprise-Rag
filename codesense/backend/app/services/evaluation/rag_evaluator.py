"""
Built-In RAG Evaluation Harness (`RAGEvaluator`).

Evaluates the live Agentic RAG pipeline against either:
- A custom/uploaded golden Q&A dataset, OR
- An automatically generated golden dataset derived from the source's ingested graph symbols
  and documents (so 1-click benchmarking works out-of-the-box on any repository).

Computes per-case and aggregate metrics:
- Context Recall@K
- MRR (Mean Reciprocal Rank)
- Citation Accuracy
- Faithfulness / Grounding Score
- Average Latency (ms)

Persists tenant-isolated JSON benchmark reports under `storage/tenants/{tenant_id}/evals/{eval_id}.json`.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.db.repositories import DataSourceRepository, DocumentRepository
from app.services.audit_service import AuditService
from app.services.guardrails.citation_verifier import CitationVerifier
from app.services.rag_agent.orchestrator import RAGOrchestrator
from app.services.retrieval.graph_retriever import GraphRetriever


@dataclass
class EvalCase:
    question: str
    expected_files: List[str] = field(default_factory=list)
    expected_keywords: List[str] = field(default_factory=list)
    expected_symbols: List[str] = field(default_factory=list)
    ground_truth_answer: Optional[str] = None


def _norm(path: str) -> str:
    return (path or "").strip().replace("\\", "/").lstrip("./").lower()


class RAGEvaluator:
    """Runs golden-dataset RAG benchmarks and persists tenant-scoped JSON reports."""

    def __init__(
        self,
        *,
        settings: Settings,
        orchestrator: RAGOrchestrator,
        source_repo: DataSourceRepository,
        document_repo: DocumentRepository,
        graph_retriever: GraphRetriever,
        citation_verifier: CitationVerifier,
        audit_service: Optional[AuditService] = None,
    ):
        self.settings = settings
        self.orchestrator = orchestrator
        self.source_repo = source_repo
        self.document_repo = document_repo
        self.graph_retriever = graph_retriever
        self.citation_verifier = citation_verifier
        self.audit = audit_service

    def _eval_dir(self, tenant_id: str) -> Path:
        d = self.settings.get_tenant_storage_dir(tenant_id) / "evals"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def generate_default_dataset(
        self,
        tenant_id: str,
        source_id: str,
        max_cases: int = 5,
    ) -> List[EvalCase]:
        """Auto-generate a realistic golden evaluation dataset from the source's symbols & docs."""
        cases: List[EvalCase] = []
        subgraph = self.graph_retriever.export(tenant_id, source_id, limit=120)
        nodes = subgraph.get("nodes") or []
        edges = subgraph.get("edges") or []

        # 1. Pick functions/classes for symbol lookup & explanation
        func_nodes = [n for n in nodes if n.get("type") == "Function" and n.get("file_path")]
        class_nodes = [n for n in nodes if n.get("type") == "Class" and n.get("file_path")]

        if func_nodes:
            fn = func_nodes[0]
            name = fn["name"]
            cases.append(
                EvalCase(
                    question=f"where is {name} defined",
                    expected_files=[fn["file_path"]],
                    expected_symbols=[name],
                    expected_keywords=[name],
                )
            )

        # 2. Pick a called function for architecture_dependency
        called_targets = {e["target"] for e in edges if e.get("type") == "CALLS"}
        node_by_id = {n["id"]: n for n in nodes}
        for target_id in sorted(called_targets):
            target_node = node_by_id.get(target_id)
            if not target_node or not target_node.get("name"):
                continue
            caller_files = sorted(
                {
                    node_by_id[e["source"]]["file_path"]
                    for e in edges
                    if e.get("type") == "CALLS"
                    and e.get("target") == target_id
                    and e["source"] in node_by_id
                    and node_by_id[e["source"]].get("file_path")
                }
            )
            if caller_files:
                cases.append(
                    EvalCase(
                        question=f"what calls {target_node['name']}",
                        expected_files=caller_files,
                        expected_symbols=[target_node["name"]],
                        expected_keywords=[target_node["name"]],
                    )
                )
                break

        # 3. Pick a class for code_explanation or comparison
        if len(class_nodes) >= 2:
            c1, c2 = class_nodes[0], class_nodes[1]
            cases.append(
                EvalCase(
                    question=f"compare {c1['name']} and {c2['name']}",
                    expected_files=sorted({c1["file_path"], c2["file_path"]}),
                    expected_symbols=[c1["name"], c2["name"]],
                    expected_keywords=[c1["name"], c2["name"]],
                )
            )
        elif class_nodes:
            c1 = class_nodes[0]
            cases.append(
                EvalCase(
                    question=f"explain how {c1['name']} works",
                    expected_files=[c1["file_path"]],
                    expected_symbols=[c1["name"]],
                    expected_keywords=[c1["name"]],
                )
            )

        # 4. Pick a README or markdown/document file for doc_qa
        docs = self.document_repo.list_by_source(tenant_id, source_id)
        for doc in docs:
            if doc.path.lower().endswith((".md", ".txt", ".pdf")):
                cases.append(
                    EvalCase(
                        question=f"what does {Path(doc.path).name} say about setup or usage",
                        expected_files=[doc.path],
                        expected_keywords=[Path(doc.path).stem],
                    )
                )
                break

        # Fallback if repo had very few symbols
        if not cases and docs:
            d0 = docs[0]
            cases.append(
                EvalCase(
                    question=f"explain what {d0.path} implements",
                    expected_files=[d0.path],
                    expected_keywords=[Path(d0.path).stem],
                )
            )

        return cases[:max_cases]

    def run(
        self,
        *,
        tenant_id: str,
        user_id: str,
        source_id: str,
        cases: Optional[List[EvalCase]] = None,
        top_k: int = 5,
        dataset_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute benchmark evaluation and persist report JSON under the tenant's evals folder."""
        source = self.source_repo.get_by_id(tenant_id, source_id)
        if source is None:
            raise ValueError(f"Source '{source_id}' not found in tenant '{tenant_id}'.")

        active_cases = list(cases) if cases else self.generate_default_dataset(tenant_id, source_id)
        if not active_cases:
            raise ValueError("No evaluation cases provided and source has no indexed documents.")

        eval_id = f"evl_{uuid.uuid4().hex[:14]}"
        created_at = datetime.now(timezone.utc).isoformat()
        results: List[Dict[str, Any]] = []

        for case in active_cases:
            res = self.orchestrator.query(
                tenant_id=tenant_id,
                user_id=user_id,
                source_id=source_id,
                question=case.question,
                top_k=top_k,
                bypass_cache=True,
                persist_memory=False,
            )
            citations = res.get("citations") or []
            answer = res.get("answer") or ""
            cit_ver = self.citation_verifier.verify(answer, citations)

            recall = self._compute_context_recall(case, citations)
            mrr = self._compute_mrr(case, citations)
            faithfulness = self._compute_faithfulness(case, answer, cit_ver.grounding_score)

            results.append(
                {
                    "question": case.question,
                    "intent": res.get("intent"),
                    "strategy": res.get("strategy"),
                    "provider": res.get("provider"),
                    "latency_ms": float(res.get("latency_ms", 0.0)),
                    "retrieved_files": [c.get("file_path") for c in citations],
                    "expected_files": list(case.expected_files),
                    "context_recall_at_k": round(recall, 4),
                    "mrr": round(mrr, 4),
                    "citation_accuracy": round(cit_ver.citation_accuracy, 4),
                    "grounding_score": round(cit_ver.grounding_score, 4),
                    "faithfulness_score": round(faithfulness, 4),
                    "verified_citations": cit_ver.verified_citations,
                    "unverified_citations": cit_ver.unverified_citations,
                    "answer_preview": answer[:300],
                }
            )

        n = len(results)
        summary = {
            "total_cases": n,
            "top_k": top_k,
            "context_recall_at_k": round(sum(r["context_recall_at_k"] for r in results) / n, 4),
            "mrr": round(sum(r["mrr"] for r in results) / n, 4),
            "citation_accuracy": round(sum(r["citation_accuracy"] for r in results) / n, 4),
            "faithfulness_score": round(sum(r["faithfulness_score"] for r in results) / n, 4),
            "grounding_score": round(sum(r["grounding_score"] for r in results) / n, 4),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / n, 2),
        }

        report: Dict[str, Any] = {
            "eval_id": eval_id,
            "tenant_id": tenant_id,
            "source_id": source_id,
            "source_name": source.name,
            "dataset_name": dataset_name or ("custom" if cases else "auto_generated"),
            "created_by": user_id,
            "created_at": created_at,
            "summary": summary,
            "cases": results,
        }

        report_path = self._eval_dir(tenant_id) / f"{eval_id}.json"
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        if self.audit is not None:
            self.audit.record(
                "eval.completed",
                tenant_id=tenant_id,
                user_id=user_id,
                resource_type="eval_report",
                resource_id=eval_id,
                details={"source_id": source_id, **summary},
            )

        return report

    def list_reports(self, tenant_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        eval_dir = self._eval_dir(tenant_id)
        files = sorted(eval_dir.glob("evl_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        summaries: List[Dict[str, Any]] = []
        for path in files[:limit]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                summaries.append(
                    {
                        "eval_id": data["eval_id"],
                        "source_id": data["source_id"],
                        "source_name": data.get("source_name", ""),
                        "dataset_name": data.get("dataset_name", ""),
                        "created_at": data["created_at"],
                        "summary": data["summary"],
                    }
                )
            except Exception:
                continue
        return summaries

    def get_report(self, tenant_id: str, eval_id: str) -> Optional[Dict[str, Any]]:
        # Guard against path traversal
        safe_id = Path(eval_id).name
        if safe_id != eval_id or not safe_id.startswith("evl_"):
            return None
        path = self._eval_dir(tenant_id) / f"{safe_id}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ metric calculators
    @staticmethod
    def _is_chunk_relevant(case: EvalCase, citation: Dict[str, Any]) -> bool:
        fp = _norm(str(citation.get("file_path") or ""))
        preview = (str(citation.get("preview") or "") + " " + str(citation.get("scope") or "")).lower()

        if case.expected_files:
            for ef in case.expected_files:
                nef = _norm(ef)
                if fp == nef or fp.endswith("/" + nef):
                    return True

        for sym in case.expected_symbols:
            if sym.lower() in preview:
                return True

        for kw in case.expected_keywords:
            if kw.lower() in preview or kw.lower() in fp:
                return True

        return False

    @classmethod
    def _compute_context_recall(cls, case: EvalCase, citations: List[Dict[str, Any]]) -> float:
        if not citations:
            return 0.0

        targets: List[str] = []
        matched = 0

        if case.expected_files:
            retrieved_fps = {_norm(str(c.get("file_path") or "")) for c in citations}
            for ef in case.expected_files:
                nef = _norm(ef)
                targets.append(nef)
                if any(rfp == nef or rfp.endswith("/" + nef) for rfp in retrieved_fps):
                    matched += 1
            return matched / len(targets) if targets else 0.0

        haystack = " ".join(
            f"{c.get('file_path', '')} {c.get('scope', '')} {c.get('preview', '')}".lower()
            for c in citations
        )
        terms = list(case.expected_symbols) + list(case.expected_keywords)
        if not terms:
            return 1.0
        matched = sum(1 for t in terms if t.lower() in haystack)
        return matched / len(terms)

    @classmethod
    def _compute_mrr(cls, case: EvalCase, citations: List[Dict[str, Any]]) -> float:
        for rank, cit in enumerate(citations, start=1):
            if cls._is_chunk_relevant(case, cit):
                return 1.0 / rank
        return 0.0

    @staticmethod
    def _compute_faithfulness(case: EvalCase, answer: str, grounding_score: float) -> float:
        if not answer.strip():
            return 0.0
        terms = list(case.expected_symbols) + list(case.expected_keywords)
        if not terms:
            return grounding_score
        lower_ans = answer.lower()
        term_hits = sum(1 for t in terms if t.lower() in lower_ans) / len(terms)
        return min(1.0, 0.7 * grounding_score + 0.3 * term_hits)
