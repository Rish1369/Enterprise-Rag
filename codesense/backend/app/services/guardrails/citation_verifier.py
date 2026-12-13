"""
Groundedness Guardrail: `CitationVerifier` validates every `[file_path:start-end]` citation
emitted in an answer against the retrieved context chunks and computes `grounding_score` (0.0–1.0).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from app.plugins.keyword_search.tokenizer import code_tokenize

_CITATION_RE = re.compile(r"\[([^\[\]:\n]+):(\d+)(?:-(\d+))?\]")


@dataclass
class CitationVerificationResult:
    grounding_score: float
    citation_accuracy: float
    total_cited: int
    verified_citations: List[str] = field(default_factory=list)
    unverified_citations: List[str] = field(default_factory=list)
    lexical_support: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "grounding_score": round(self.grounding_score, 4),
            "citation_accuracy": round(self.citation_accuracy, 4),
            "total_cited": self.total_cited,
            "verified_citations": list(self.verified_citations),
            "unverified_citations": list(self.unverified_citations),
            "lexical_support": round(self.lexical_support, 4),
        }


def _normalize_path(path: str) -> str:
    return (path or "").strip().replace("\\", "/").lstrip("./")


def _extract_spans(retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, List[Tuple[int, int]]]:
    """Build `{normalized_file_path: [(start_line, end_line), ...]}` from chunks or citations."""
    spans: Dict[str, List[Tuple[int, int]]] = {}
    for ch in retrieved_chunks:
        meta = ch.get("metadata") or {}
        fp = _normalize_path(str(ch.get("file_path") or meta.get("file_path") or ""))
        if not fp:
            continue
        start = int(ch.get("start_line") or meta.get("start_line") or 1)
        end = int(ch.get("end_line") or meta.get("end_line") or start)
        spans.setdefault(fp, []).append((min(start, end), max(start, end)))
    return spans


class CitationVerifier:
    """Verifies answer citations against retrieved context and computes grounding_score (0.0–1.0)."""

    def verify(
        self,
        answer: str,
        retrieved_chunks: List[Dict[str, Any]],
    ) -> CitationVerificationResult:
        if not (answer or "").strip():
            return CitationVerificationResult(
                grounding_score=0.0,
                citation_accuracy=0.0,
                total_cited=0,
            )

        spans = _extract_spans(retrieved_chunks)
        verified: List[str] = []
        unverified: List[str] = []
        seen = set()

        for match in _CITATION_RE.finditer(answer):
            raw_path = _normalize_path(match.group(1))
            start_line = int(match.group(2))
            end_line = int(match.group(3)) if match.group(3) else start_line
            ref = f"[{raw_path}:{start_line}-{end_line}]"
            if ref in seen:
                continue
            seen.add(ref)

            if self._matches_span(raw_path, start_line, end_line, spans):
                verified.append(ref)
            else:
                unverified.append(ref)

        total_cited = len(verified) + len(unverified)
        lexical_support = self._compute_lexical_support(answer, retrieved_chunks)

        if total_cited > 0:
            citation_accuracy = len(verified) / total_cited
            # Blend citation verification (75%) with lexical grounding (25%)
            grounding_score = 0.75 * citation_accuracy + 0.25 * lexical_support
        else:
            # No explicit [file:start-end] citations in prose: rely on lexical support capped at 0.75
            citation_accuracy = 1.0 if not retrieved_chunks else 0.0
            grounding_score = min(0.75, lexical_support) if retrieved_chunks else 0.0

        return CitationVerificationResult(
            grounding_score=round(max(0.0, min(1.0, grounding_score)), 4),
            citation_accuracy=round(max(0.0, min(1.0, citation_accuracy)), 4),
            total_cited=total_cited,
            verified_citations=verified,
            unverified_citations=unverified,
            lexical_support=round(lexical_support, 4),
        )

    @staticmethod
    def _matches_span(
        path: str,
        start_line: int,
        end_line: int,
        spans: Dict[str, List[Tuple[int, int]]],
    ) -> bool:
        file_spans = spans.get(path)
        if not file_spans:
            # Also allow suffix match if answer omitted a leading directory only when unique
            suffix_matches = [s for fp, s in spans.items() if fp.endswith("/" + path)]
            if len(suffix_matches) == 1:
                file_spans = suffix_matches[0]
            else:
                return False

        lo, hi = min(start_line, end_line), max(start_line, end_line)
        return any(s_lo <= hi and s_hi >= lo for s_lo, s_hi in file_spans)

    @staticmethod
    def _compute_lexical_support(answer: str, retrieved_chunks: List[Dict[str, Any]]) -> float:
        if not retrieved_chunks:
            return 0.0
        # Strip markdown fences & boilerplate before measuring overlap
        ans_tokens = set(code_tokenize(answer))
        if not ans_tokens:
            return 0.0
        ctx_tokens = set()
        for ch in retrieved_chunks:
            text = (
                str(ch.get("content") or "")
                + " "
                + str(ch.get("preview") or "")
                + " "
                + str(ch.get("file_path") or (ch.get("metadata") or {}).get("file_path") or "")
            )
            ctx_tokens.update(code_tokenize(text))
        if not ctx_tokens:
            return 0.0
        overlap = len(ans_tokens & ctx_tokens)
        # Normalizing by min(len(ans_tokens), 20) prevents concise grounded answers from being penalized
        denom = max(1, min(len(ans_tokens), 20))
        return min(1.0, overlap / denom)
