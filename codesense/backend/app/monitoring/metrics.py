"""
Thread-safe Prometheus text exposition metrics registry (`GET /metrics`) and JSON dashboard snapshot.

Tracks:
- HTTP request counts & duration histograms
- RAG query counts (intent, strategy, provider, cache_hit)
- Semantic cache hit / miss counts and hit ratio gauge
- LLM token consumption (prompt / completion) and estimated USD cost per provider
- LLM circuit breaker states (0=CLOSED, 1=HALF_OPEN, 2=OPEN)
- Guardrail events (injection blocks, PII/secret redactions, citation verification)
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple

HISTOGRAM_BUCKETS: Tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)

CIRCUIT_STATE_NUMERIC: Dict[str, int] = {
    "CLOSED": 0,
    "HALF_OPEN": 1,
    "OPEN": 2,
}


def _escape_label(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _format_labels(labels: Dict[str, Any]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items())]
    return "{" + ",".join(parts) + "}"


class MetricsRegistry:
    """In-process Prometheus-compatible telemetry registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: Dict[Tuple[str, str, str], int] = defaultdict(int)
        self._http_duration_buckets: Dict[float, int] = {b: 0 for b in HISTOGRAM_BUCKETS}
        self._http_duration_count: int = 0
        self._http_duration_sum: float = 0.0

        self._rag_queries: Dict[Tuple[str, str, str, str], int] = defaultdict(int)
        self._cache_hits: int = 0
        self._cache_misses: int = 0

        self._llm_tokens: Dict[Tuple[str, str], int] = defaultdict(int)
        self._llm_cost_usd: Dict[str, float] = defaultdict(float)
        self._circuit_states: Dict[str, int] = {}

        self._guardrail_events: Dict[Tuple[str, str], int] = defaultdict(int)

    # ------------------------------------------------------------------ recorders
    def record_http_request(self, method: str, path: str, status_code: int, duration_seconds: float) -> None:
        normalized_path = self._normalize_path(path)
        with self._lock:
            self._http_requests[(method.upper(), normalized_path, str(status_code))] += 1
            self._http_duration_count += 1
            self._http_duration_sum += max(0.0, float(duration_seconds))
            for bound in HISTOGRAM_BUCKETS:
                if duration_seconds <= bound:
                    self._http_duration_buckets[bound] += 1

    def record_rag_query(
        self,
        *,
        intent: str,
        strategy: str,
        provider: str,
        cache_hit: bool,
    ) -> None:
        with self._lock:
            self._rag_queries[(intent or "unknown", strategy or "unknown", provider or "unknown", str(bool(cache_hit)).lower())] += 1
            if cache_hit:
                self._cache_hits += 1
            else:
                self._cache_misses += 1

    def record_llm_usage(
        self,
        *,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        prov = provider or "unknown"
        with self._lock:
            self._llm_tokens[(prov, "prompt")] += max(0, int(prompt_tokens))
            self._llm_tokens[(prov, "completion")] += max(0, int(completion_tokens))
            self._llm_cost_usd[prov] += max(0.0, float(estimated_cost_usd))

    def set_circuit_breaker_state(self, provider: str, state: str) -> None:
        numeric = CIRCUIT_STATE_NUMERIC.get(state.upper(), 0)
        with self._lock:
            self._circuit_states[provider] = numeric

    def record_guardrail_event(self, guardrail_type: str, action: str) -> None:
        with self._lock:
            self._guardrail_events[(guardrail_type, action)] += 1

    # ------------------------------------------------------------------ rendering
    def render_prometheus(self, circuit_snapshots: Dict[str, Dict[str, Any]] | None = None) -> str:
        """Render all registered metrics in standard Prometheus text exposition format (0.0.4)."""
        if circuit_snapshots:
            for prov, info in circuit_snapshots.items():
                self.set_circuit_breaker_state(prov, str(info.get("state", "CLOSED")))

        lines: List[str] = []
        with self._lock:
            # HTTP requests counter
            lines.append("# HELP codesense_http_requests_total Total HTTP requests handled by CodeSense.")
            lines.append("# TYPE codesense_http_requests_total counter")
            for (method, path, status), count in sorted(self._http_requests.items()):
                lbl = _format_labels({"method": method, "path": path, "status": status})
                lines.append(f"codesense_http_requests_total{lbl} {count}")

            # HTTP request duration histogram
            lines.append("# HELP codesense_http_request_duration_seconds HTTP request latency histogram in seconds.")
            lines.append("# TYPE codesense_http_request_duration_seconds histogram")
            for bound in HISTOGRAM_BUCKETS:
                lines.append(
                    f'codesense_http_request_duration_seconds_bucket{{le="{bound}"}} {self._http_duration_buckets[bound]}'
                )
            lines.append(f'codesense_http_request_duration_seconds_bucket{{le="+Inf"}} {self._http_duration_count}')
            lines.append(f"codesense_http_request_duration_seconds_sum {self._http_duration_sum:.6f}")
            lines.append(f"codesense_http_request_duration_seconds_count {self._http_duration_count}")

            # RAG queries
            lines.append("# HELP codesense_rag_queries_total Total Agentic RAG queries processed.")
            lines.append("# TYPE codesense_rag_queries_total counter")
            for (intent, strategy, provider, cache_hit), count in sorted(self._rag_queries.items()):
                lbl = _format_labels(
                    {"intent": intent, "strategy": strategy, "provider": provider, "cache_hit": cache_hit}
                )
                lines.append(f"codesense_rag_queries_total{lbl} {count}")

            # Semantic cache hits, misses, ratio
            total_cache = self._cache_hits + self._cache_misses
            hit_ratio = (self._cache_hits / total_cache) if total_cache > 0 else 0.0
            lines.append("# HELP codesense_rag_cache_hits_total Semantic cache hits.")
            lines.append("# TYPE codesense_rag_cache_hits_total counter")
            lines.append(f"codesense_rag_cache_hits_total {self._cache_hits}")
            lines.append("# HELP codesense_rag_cache_misses_total Semantic cache misses.")
            lines.append("# TYPE codesense_rag_cache_misses_total counter")
            lines.append(f"codesense_rag_cache_misses_total {self._cache_misses}")
            lines.append("# HELP codesense_rag_cache_hit_ratio Semantic cache hit rate (0.0 to 1.0).")
            lines.append("# TYPE codesense_rag_cache_hit_ratio gauge")
            lines.append(f"codesense_rag_cache_hit_ratio {hit_ratio:.6f}")

            # LLM token usage & cost
            lines.append("# HELP codesense_llm_tokens_total Total LLM prompt and completion tokens.")
            lines.append("# TYPE codesense_llm_tokens_total counter")
            for (provider, ttype), count in sorted(self._llm_tokens.items()):
                lbl = _format_labels({"provider": provider, "type": ttype})
                lines.append(f"codesense_llm_tokens_total{lbl} {count}")

            lines.append("# HELP codesense_llm_cost_usd_total Estimated cumulative LLM API cost in USD.")
            lines.append("# TYPE codesense_llm_cost_usd_total counter")
            for provider, cost in sorted(self._llm_cost_usd.items()):
                lbl = _format_labels({"provider": provider})
                lines.append(f"codesense_llm_cost_usd_total{lbl} {cost:.6f}")

            # Circuit breaker states
            lines.append("# HELP codesense_llm_circuit_breaker_state Circuit breaker state (0=CLOSED, 1=HALF_OPEN, 2=OPEN).")
            lines.append("# TYPE codesense_llm_circuit_breaker_state gauge")
            for provider, state_num in sorted(self._circuit_states.items()):
                lbl = _format_labels({"provider": provider})
                lines.append(f"codesense_llm_circuit_breaker_state{lbl} {state_num}")

            # Guardrails
            lines.append("# HELP codesense_guardrail_events_total Total input/output/citation guardrail events.")
            lines.append("# TYPE codesense_guardrail_events_total counter")
            for (gtype, action), count in sorted(self._guardrail_events.items()):
                lbl = _format_labels({"type": gtype, "action": action})
                lines.append(f"codesense_guardrail_events_total{lbl} {count}")

        return "\n".join(lines) + "\n"

    def snapshot_json(self, circuit_snapshots: Dict[str, Dict[str, Any]] | None = None) -> Dict[str, Any]:
        """Return structured JSON telemetry summary for admin dashboards."""
        if circuit_snapshots:
            for prov, info in circuit_snapshots.items():
                self.set_circuit_breaker_state(prov, str(info.get("state", "CLOSED")))

        with self._lock:
            total_cache = self._cache_hits + self._cache_misses
            hit_ratio = round((self._cache_hits / total_cache), 4) if total_cache > 0 else 0.0
            avg_http_ms = (
                round((self._http_duration_sum / self._http_duration_count) * 1000.0, 2)
                if self._http_duration_count > 0
                else 0.0
            )
            tokens_by_provider: Dict[str, Dict[str, int]] = {}
            for (prov, ttype), count in self._llm_tokens.items():
                tokens_by_provider.setdefault(prov, {"prompt": 0, "completion": 0})[ttype] = count
            guardrails: Dict[str, int] = {
                f"{gtype}:{action}": count for (gtype, action), count in sorted(self._guardrail_events.items())
            }
            return {
                "http_requests_total": sum(self._http_requests.values()),
                "avg_http_latency_ms": avg_http_ms,
                "rag_queries_total": sum(self._rag_queries.values()),
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_hit_ratio": hit_ratio,
                "llm_tokens_by_provider": tokens_by_provider,
                "llm_cost_usd_by_provider": {k: round(v, 6) for k, v in self._llm_cost_usd.items()},
                "total_estimated_cost_usd": round(sum(self._llm_cost_usd.values()), 6),
                "circuit_breakers": circuit_snapshots or {},
                "guardrail_events": guardrails,
            }

    @staticmethod
    def _normalize_path(path: str) -> str:
        """Collapse dynamic resource IDs in paths to prevent high-cardinality Prometheus labels."""
        segments = []
        for seg in (path or "/").split("/"):
            if seg.startswith(("src_", "job_", "ses_", "usr_", "ten_", "ltm_", "evl_", "chk_", "doc_")):
                segments.append(":id")
            else:
                segments.append(seg)
        return "/".join(segments) or "/"
