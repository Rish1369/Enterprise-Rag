"""Typed HTTP + SSE client for the CodeSense Enterprise v3.0 FastAPI backend.

Every network call made by the Streamlit console goes through `CodeSenseAPIClient`, so views never
touch raw HTTP. Errors are normalised into `APIError` with a human-readable message and a `kind`
(`auth`, `forbidden`, `conflict`, `rate_limited`, `not_found`, `validation`, `unavailable`, `server`)
that the UI maps onto clean banners instead of Python tracebacks.

The client is built on `httpx`, so tests can inject FastAPI's `TestClient` (an `httpx.Client`
subclass) as the transport and exercise the real backend in-process.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import httpx

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
API_PREFIX = "/api/v1"

TERMINAL_JOB_STATES = frozenset({"COMPLETED", "FAILED"})
JOB_STAGES: Tuple[str, ...] = (
    "QUEUED",
    "FETCHING",
    "PARSING",
    "INDEXING_VECTOR",
    "INDEXING_GRAPH",
    "COMPLETED",
)


# --------------------------------------------------------------------------- errors
class APIError(Exception):
    """A backend call that failed, normalised for display."""

    def __init__(
        self,
        message: str,
        status_code: int = 0,
        kind: str = "server",
        retry_after: Optional[int] = None,
        detail: Any = None,
        correlation_id: Optional[str] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.kind = kind
        self.retry_after = retry_after
        self.detail = detail
        self.correlation_id = correlation_id

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


_KIND_BY_STATUS = {
    400: "validation",
    401: "auth",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "validation",
    422: "validation",
    429: "rate_limited",
}


def _detail_to_message(detail: Any) -> str:
    """Flatten FastAPI `detail` payloads (str, dict, or pydantic error list) into one line."""
    if detail is None:
        return ""
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict):
        return str(detail.get("message") or detail.get("detail") or json.dumps(detail))
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = ".".join(str(p) for p in item.get("loc", []) if p not in ("body", "query"))
                msg = item.get("msg", "invalid value")
                parts.append(f"{loc}: {msg}" if loc else msg)
            else:
                parts.append(str(item))
        return "; ".join(parts)
    return str(detail)


def error_from_response(resp: httpx.Response) -> APIError:
    """Build an `APIError` from a non-2xx response."""
    status = resp.status_code
    kind = _KIND_BY_STATUS.get(status, "server" if status >= 500 else "validation")
    detail: Any = None
    try:
        body = resp.json()
        detail = body.get("detail", body) if isinstance(body, dict) else body
    except Exception:
        detail = (resp.text or "").strip()[:300] or None

    retry_after: Optional[int] = None
    if status == 429:
        raw = resp.headers.get("Retry-After")
        try:
            retry_after = int(float(raw)) if raw else None
        except ValueError:
            retry_after = None

    base = _detail_to_message(detail)
    defaults = {
        "auth": "Your session has expired or the credentials are invalid. Please sign in again.",
        "forbidden": "Your role is not permitted to perform this action.",
        "rate_limited": "Rate limit reached.",
        "not_found": "The requested resource was not found.",
        "server": f"Backend error (HTTP {status}).",
    }
    message = base or defaults.get(kind, f"Request failed (HTTP {status}).")
    if kind == "rate_limited" and retry_after:
        message = f"{message} Retry in {retry_after}s."
    return APIError(
        message,
        status_code=status,
        kind=kind,
        retry_after=retry_after,
        detail=detail,
        correlation_id=resp.headers.get("X-Correlation-ID"),
    )


# --------------------------------------------------------------------------- SSE parsing
@dataclass
class SSEEvent:
    event: str
    data: Any
    raw: str = ""


def iter_sse_events(lines: Iterable[Union[str, bytes]]) -> Iterator[SSEEvent]:
    """Incrementally parse Server-Sent Events from an iterable of lines.

    Handles `event:` / `data:` (multi-line data is joined with newlines), ignores `:` comments
    and `id:`/`retry:` fields, tolerates CRLF, and JSON-decodes each payload when possible.
    A trailing event without a terminating blank line is still emitted.
    """
    event_name: Optional[str] = None
    data_lines: List[str] = []

    def _flush() -> Optional[SSEEvent]:
        if event_name is None and not data_lines:
            return None
        raw = "\n".join(data_lines)
        try:
            parsed: Any = json.loads(raw) if raw else {}
        except (ValueError, TypeError):
            parsed = raw
        return SSEEvent(event=event_name or "message", data=parsed, raw=raw)

    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        # Some transports hand us whole chunks; split defensively.
        for sub in line.splitlines() or [""]:
            sub = sub.rstrip("\r")
            if sub == "":
                evt = _flush()
                if evt is not None:
                    yield evt
                event_name, data_lines = None, []
                continue
            if sub.startswith(":"):
                continue
            fname, _, value = sub.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if fname == "event":
                event_name = value.strip()
            elif fname == "data":
                data_lines.append(value)
    evt = _flush()
    if evt is not None:
        yield evt


@dataclass
class StreamResult:
    """Accumulated view of a finished `/query/stream` run."""

    answer: str = ""
    intent: Dict[str, Any] = field(default_factory=dict)
    plan: Dict[str, Any] = field(default_factory=dict)
    retrieval: Dict[str, Any] = field(default_factory=dict)
    cache: Dict[str, Any] = field(default_factory=dict)
    guardrail: Dict[str, Any] = field(default_factory=dict)
    citations: Dict[str, Any] = field(default_factory=dict)
    done: Dict[str, Any] = field(default_factory=dict)
    events: List[str] = field(default_factory=list)

    def apply(self, evt: SSEEvent) -> None:
        self.events.append(evt.event)
        data = evt.data if isinstance(evt.data, dict) else {"value": evt.data}
        if evt.event == "token":
            self.answer += str(data.get("token", ""))
        elif evt.event in ("intent", "plan", "retrieval", "cache", "guardrail", "citations", "done"):
            setattr(self, evt.event, data)

    def as_message(self) -> Dict[str, Any]:
        """Shape used by the chat workspace to render an assistant turn."""
        return {
            "role": "assistant",
            "content": self.answer,
            "citations": self.citations.get("citations", []),
            "trace": {
                "intent": self.intent,
                "plan": self.plan,
                "retrieval": self.retrieval,
                "cache": self.cache,
                "guardrail": self.guardrail,
                "citations_meta": {k: v for k, v in self.citations.items() if k != "citations"},
            },
            "telemetry": dict(self.done),
        }


# --------------------------------------------------------------------------- client
class CodeSenseAPIClient:
    """Thin, typed wrapper around every backend endpoint the console uses."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        token: Optional[str] = None,
        tenant_id: Optional[str] = None,
        http: Optional[httpx.Client] = None,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.tenant_id = tenant_id
        self.timeout = timeout
        self._http = http or httpx.Client(timeout=timeout)
        self.last_correlation_id: Optional[str] = None

    # ------------------------------------------------------------------ plumbing
    def with_auth(self, token: Optional[str], tenant_id: Optional[str] = None) -> "CodeSenseAPIClient":
        self.token = token
        self.tenant_id = tenant_id
        return self

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        cid = uuid.uuid4().hex
        self.last_correlation_id = cid
        headers = {"X-Correlation-ID": cid, "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.tenant_id:
            headers["X-Tenant-ID"] = self.tenant_id
        if extra:
            headers.update(extra)
        return headers

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Any = None,
        files: Any = None,
        data: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        expect_json: bool = True,
    ) -> Any:
        clean_params = None
        if params:
            clean_params = {k: v for k, v in params.items() if v is not None and v != "" and v != []}
        try:
            resp = self._http.request(
                method,
                self._url(path),
                params=clean_params,
                json=json_body,
                files=files,
                data=data,
                headers=self._headers(),
                timeout=timeout or self.timeout,
            )
        except httpx.TimeoutException as exc:
            raise APIError(
                f"The backend at {self.base_url} did not respond in time.", kind="unavailable"
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(
                f"Cannot reach the backend at {self.base_url}. Is the API server running?",
                kind="unavailable",
            ) from exc
        if resp.status_code >= 400:
            raise error_from_response(resp)
        if not expect_json:
            return resp.text
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError:
            return {"raw": resp.text}

    def _get(self, path: str, **kw: Any) -> Any:
        return self._request("GET", path, **kw)

    def _post(self, path: str, body: Any = None, **kw: Any) -> Any:
        return self._request("POST", path, json_body=body, **kw)

    def _delete(self, path: str, **kw: Any) -> Any:
        return self._request("DELETE", path, **kw)

    # ------------------------------------------------------------------ health
    def health(self) -> Dict[str, Any]:
        return self._get("/health", timeout=5.0)

    def prometheus_metrics(self) -> str:
        return self._get("/metrics", expect_json=False, timeout=10.0)

    # ------------------------------------------------------------------ auth & tenants
    def login(self, email: str, password: str) -> Dict[str, Any]:
        result = self._post(f"{API_PREFIX}/auth/login", {"email": email, "password": password})
        self.with_auth(result.get("access_token"), (result.get("tenant") or {}).get("id"))
        return result

    def register(
        self,
        email: str,
        password: str,
        full_name: str,
        tenant_slug: Optional[str] = None,
        tenant_name: Optional[str] = None,
        role: Optional[str] = None,
    ) -> Dict[str, Any]:
        body = {
            "email": email,
            "password": password,
            "full_name": full_name,
            "tenant_slug": tenant_slug or None,
            "tenant_name": tenant_name or None,
            "role": role or None,
        }
        result = self._post(f"{API_PREFIX}/auth/register", {k: v for k, v in body.items() if v is not None})
        self.with_auth(result.get("access_token"), (result.get("tenant") or {}).get("id"))
        return result

    def me(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/auth/me")

    def my_tenant(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/tenants/me")

    def create_tenant(self, name: str, slug: Optional[str] = None) -> Dict[str, Any]:
        return self._post(f"{API_PREFIX}/tenants", {"name": name, "slug": slug or None})

    def list_tenant_users(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/tenants/users")

    def update_user_role(self, user_id: str, role: str) -> Dict[str, Any]:
        return self._request("PATCH", f"{API_PREFIX}/tenants/users/{user_id}/role", json_body={"role": role})

    # ------------------------------------------------------------------ ingestion
    def ingest_repo(self, repo_url: str, branch: Optional[str] = None, name: Optional[str] = None) -> Dict[str, Any]:
        body = {"repo_url": repo_url.strip(), "branch": (branch or "").strip() or None, "name": (name or "").strip() or None}
        return self._post(f"{API_PREFIX}/ingest/repo", {k: v for k, v in body.items() if v is not None})

    def ingest_upload(
        self,
        files: Sequence[Tuple[str, bytes, Optional[str]]],
        source_id: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """`files` is a sequence of `(filename, content_bytes, mime_type)`."""
        multipart = [("files", (fname, content, mime or "application/octet-stream")) for fname, content, mime in files]
        form = {k: v for k, v in {"source_id": source_id, "name": name}.items() if v}
        return self._request(
            "POST", f"{API_PREFIX}/ingest/upload", files=multipart, data=form or None, timeout=120.0
        )

    def list_jobs(self, limit: int = 50, source_id: Optional[str] = None) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/ingest/jobs", params={"limit": limit, "source_id": source_id})

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/ingest/jobs/{job_id}")

    def retry_job(self, job_id: str) -> Dict[str, Any]:
        return self._post(f"{API_PREFIX}/ingest/jobs/{job_id}/retry")

    # ------------------------------------------------------------------ sources
    def list_sources(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/sources")

    def get_source(self, source_id: str) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/sources/{source_id}")

    def list_documents(self, source_id: str) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/sources/{source_id}/documents")

    def delete_source(self, source_id: str) -> Dict[str, Any]:
        return self._delete(f"{API_PREFIX}/sources/{source_id}", timeout=60.0)

    # ------------------------------------------------------------------ query
    @staticmethod
    def _query_body(
        source_id: str,
        question: str,
        session_id: Optional[str],
        top_k: Optional[int],
        strategy_override: Optional[str],
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"source_id": source_id, "question": question}
        if session_id:
            body["session_id"] = session_id
        if top_k:
            body["top_k"] = int(top_k)
        if strategy_override:
            body["strategy_override"] = strategy_override
        return body

    def query(
        self,
        source_id: str,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        strategy_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        body = self._query_body(source_id, question, session_id, top_k, strategy_override)
        return self._post(f"{API_PREFIX}/query", body, timeout=180.0)

    def stream_query(
        self,
        source_id: str,
        question: str,
        session_id: Optional[str] = None,
        top_k: Optional[int] = None,
        strategy_override: Optional[str] = None,
    ) -> Iterator[SSEEvent]:
        """Yield typed `SSEEvent`s from `POST /api/v1/query/stream` as they arrive."""
        body = self._query_body(source_id, question, session_id, top_k, strategy_override)
        headers = self._headers({"Accept": "text/event-stream"})
        try:
            with self._http.stream(
                "POST",
                self._url(f"{API_PREFIX}/query/stream"),
                json=body,
                headers=headers,
                timeout=httpx.Timeout(300.0, connect=10.0),
            ) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    raise error_from_response(resp)
                yield from iter_sse_events(resp.iter_lines())
        except httpx.TimeoutException as exc:
            raise APIError("The streaming query timed out.", kind="unavailable") from exc
        except httpx.HTTPError as exc:
            raise APIError(
                f"Lost connection to the backend at {self.base_url} while streaming.", kind="unavailable"
            ) from exc

    def run_stream(self, *args: Any, **kwargs: Any) -> StreamResult:
        """Consume a full stream and return the aggregated result (useful for tests/scripts)."""
        result = StreamResult()
        for evt in self.stream_query(*args, **kwargs):
            result.apply(evt)
        return result

    # ------------------------------------------------------------------ sessions & memory
    def create_session(self, source_id: Optional[str] = None, title: str = "New Chat") -> Dict[str, Any]:
        return self._post(f"{API_PREFIX}/sessions", {"source_id": source_id, "title": title or "New Chat"})

    def list_sessions(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/sessions")

    def get_session(self, session_id: str) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/sessions/{session_id}")

    def delete_session(self, session_id: str) -> Dict[str, Any]:
        return self._delete(f"{API_PREFIX}/sessions/{session_id}")

    def list_memories(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/memory")

    def delete_memory(self, memory_id: str) -> Dict[str, Any]:
        return self._delete(f"{API_PREFIX}/memory/{memory_id}")

    def clear_memories(self) -> Dict[str, Any]:
        return self._delete(f"{API_PREFIX}/memory")

    # ------------------------------------------------------------------ graph
    def get_graph(self, source_id: str, limit: int = 200, node_types: Optional[List[str]] = None) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/graph/{source_id}", params={"limit": limit, "node_types": node_types or None})

    def search_graph(
        self, source_id: str, q: str, node_types: Optional[List[str]] = None, limit: int = 20
    ) -> Dict[str, Any]:
        return self._get(
            f"{API_PREFIX}/graph/{source_id}/search",
            params={"q": q, "node_types": node_types or None, "limit": limit},
        )

    def graph_neighbors(self, source_id: str, node_id: str, hops: int = 1, direction: str = "both") -> Dict[str, Any]:
        return self._get(
            f"{API_PREFIX}/graph/{source_id}/neighbors",
            params={"node_id": node_id, "hops": hops, "direction": direction},
        )

    def graph_callers(self, source_id: str, symbol: str, depth: int = 1) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/graph/{source_id}/callers", params={"symbol": symbol, "depth": depth})

    def graph_dependents(self, source_id: str, module: str, depth: int = 1) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/graph/{source_id}/dependents", params={"module": module, "depth": depth})

    # ------------------------------------------------------------------ admin & eval
    def metrics_summary(self, limit: int = 50) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/admin/metrics-summary", params={"limit": limit})

    def audit_logs(self, limit: int = 100, action: Optional[str] = None) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/admin/audit-logs", params={"limit": limit, "action": action})

    def admin_plugins(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/admin/plugins")

    def run_eval(
        self,
        source_id: str,
        dataset_name: Optional[str] = None,
        top_k: int = 5,
        cases: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {"source_id": source_id, "top_k": int(top_k)}
        if dataset_name:
            body["dataset_name"] = dataset_name
        if cases:
            body["cases"] = cases
        return self._post(f"{API_PREFIX}/eval/run", body, timeout=600.0)

    def list_eval_reports(self) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/eval/reports")

    def get_eval_report(self, eval_id: str) -> Dict[str, Any]:
        return self._get(f"{API_PREFIX}/eval/reports/{eval_id}")


def parse_eval_cases(raw: str) -> List[Dict[str, Any]]:
    """Validate a custom golden dataset (JSON list, or `{"cases": [...]}`) before sending it."""
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if isinstance(payload, dict):
        payload = payload.get("cases")
    if not isinstance(payload, list) or not payload:
        raise ValueError("Dataset must be a non-empty JSON list of cases (or an object with a 'cases' list).")
    cases: List[Dict[str, Any]] = []
    for i, item in enumerate(payload, start=1):
        if not isinstance(item, dict) or not str(item.get("question", "")).strip():
            raise ValueError(f"Case #{i} must be an object with a non-empty 'question'.")
        case = {
            "question": str(item["question"]).strip(),
            "expected_files": list(item.get("expected_files") or []),
            "expected_keywords": list(item.get("expected_keywords") or []),
            "expected_symbols": list(item.get("expected_symbols") or []),
        }
        if item.get("ground_truth_answer"):
            case["ground_truth_answer"] = str(item["ground_truth_answer"])
        cases.append(case)
    return cases
